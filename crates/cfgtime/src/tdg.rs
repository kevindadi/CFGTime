//! `PrioritizedTPN` Timed Dependency Graph (TDG) JSON export and back-annotation.
//!
//! Translates analyzed `cfgtime` functions, dual `[bcet, wcet]` bounds, and
//! `2k + 1` lock-span segments into `PrioritizedTPN` TDG JSON documents, or
//! populates `"wcet_kind": "pending"` tasks inside an existing TDG template.

use std::collections::{BTreeMap, BTreeSet};

use cfgtime_schema::FunctionId;
use serde_json::{Map, Value, json};

use crate::analysis::is_timing_model_certifiable;
use crate::board_profile::{BoardProfile, SystemBlockingModel, SystemTaskProfile};
use crate::cfg::{
    CFG_SCHEMA_VERSION, CfgFunction, CfgRootKind, CfgWcetRoot, CfgWcetStatus, ProgramCfg,
};
use crate::lock_slices::{LockResourceSpec, TaskSegmentTiming, slice_function_by_locks};
use crate::rules::normalize_crate_hashes;
use crate::wcet::frequency_hz;

/// Integer time unit used when emitting `PrioritizedTPN` `time` intervals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeUnit {
    /// Raw CPU cycles.
    Cycles,
    /// Nanoseconds (`floor`/`ceil` from cycles using core frequency).
    Ns,
    /// Microseconds (`floor`/`ceil` from cycles using core frequency).
    Us,
    /// Milliseconds (`floor`/`ceil` from cycles using core frequency).
    Ms,
}

impl TimeUnit {
    /// Returns the lowercase CLI / metadata name for this time unit.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cycles => "cycles",
            Self::Ns => "ns",
            Self::Us => "us",
            Self::Ms => "ms",
        }
    }

    const fn scale_num(self) -> u128 {
        match self {
            Self::Cycles => 1,
            Self::Ns => 1_000_000_000,
            Self::Us => 1_000_000,
            Self::Ms => 1_000,
        }
    }
}

/// Options controlling `PrioritizedTPN` TDG export and back-annotation.
#[derive(Clone, Debug, Default)]
pub struct TdgExportOptions {
    /// Requested integer time unit. When `None`, picks `Ns` if a core clock
    /// frequency is known and `Cycles` otherwise.
    pub time_unit: Option<TimeUnit>,
    /// Optional human-readable artifact label recorded in `wcet_artifact`.
    pub artifact_label: Option<String>,
    /// Expand multi-state `async` / Embassy `Future::poll` tasks into sequential
    /// non-preemptible TDG step nodes (`<task>__step_<N>`).
    pub expand_async_steps: bool,
}

/// Resolves the effective core clock frequency in Hz from `program.timing`, if
/// available.
#[must_use]
pub fn program_frequency_hz(program: &ProgramCfg) -> Option<u64> {
    frequency_hz(program)
}

/// Resolves the effective [`TimeUnit`] given an optional user preference and
/// an optional core clock frequency in Hz.
///
/// # Errors
///
/// Returns an error when a wall-clock unit (`ns`, `us`, `ms`) is requested
/// without a known core clock frequency.
pub fn resolve_time_unit(
    requested: Option<TimeUnit>,
    freq_hz: Option<u64>,
) -> Result<TimeUnit, String> {
    match requested {
        Some(TimeUnit::Cycles) => Ok(TimeUnit::Cycles),
        Some(unit @ (TimeUnit::Ns | TimeUnit::Us | TimeUnit::Ms)) => {
            if freq_hz.is_some_and(|hz| hz > 0) {
                Ok(unit)
            } else {
                Err(format!(
                    "time unit '{}' requires a positive core clock frequency (--freq or [clocks.core])",
                    unit.as_str()
                ))
            }
        }
        None => Ok(if freq_hz.is_some_and(|hz| hz > 0) {
            TimeUnit::Ns
        } else {
            TimeUnit::Cycles
        }),
    }
}

/// Converts a `[bcet_cycles, wcet_cycles]` pair into sound integer bounds in
/// `unit`, rounding `bcet` down (`floor`) and `wcet` up (`ceil`).
///
/// # Errors
///
/// Returns an error when `wcet_cycles` is non-finite/negative, when a
/// wall-clock unit is requested without a positive frequency, or when the
/// quantized upper bound exceeds `PrioritizedTPN`'s signed 32-bit integer
/// range.
pub fn quantize_interval(
    bcet_cycles: f64,
    wcet_cycles: f64,
    freq_hz: Option<u64>,
    unit: TimeUnit,
) -> Result<(u64, u64), String> {
    if !wcet_cycles.is_finite() || wcet_cycles < 0.0 {
        return Err(format!(
            "invalid non-finite or negative WCET bound: {wcet_cycles}"
        ));
    }
    let den: u128 = match unit {
        TimeUnit::Cycles => 1,
        TimeUnit::Ns | TimeUnit::Us | TimeUnit::Ms => {
            let hz = freq_hz.filter(|&hz| hz > 0).ok_or_else(|| {
                format!(
                    "time unit '{}' requires a positive core clock frequency",
                    unit.as_str()
                )
            })?;
            u128::from(hz)
        }
    };
    let num = unit.scale_num();

    let clean_bcet = if bcet_cycles.is_finite() && bcet_cycles > 0.0 {
        bcet_cycles.min(wcet_cycles)
    } else {
        0.0
    };

    let lo = quantize_scalar_floor(clean_bcet, num, den);
    let hi = quantize_scalar_ceil(wcet_cycles, num, den).max(lo);

    if hi > i32::MAX as u64 {
        return Err(format!(
            "quantized upper bound {hi} {} exceeds PrioritizedTPN 32-bit signed integer limit; try a coarser --time-unit (us or ms)",
            unit.as_str()
        ));
    }
    Ok((lo, hi))
}

/// Converts a cycle count (such as CRPD preemption recovery cost) into integer
/// `unit` using ceiling rounding, ensuring the result fits `PrioritizedTPN`'s
/// signed 32-bit integer bounds.
///
/// # Errors
///
/// Returns an error if a wall-clock unit is requested without a positive core
/// frequency, or if the quantized value exceeds `i32::MAX`.
pub fn quantize_recovery_cost(
    cycles: u64,
    freq_hz: Option<u64>,
    unit: TimeUnit,
) -> Result<u64, String> {
    if cycles == 0 {
        return Ok(0);
    }
    let den: u128 = match unit {
        TimeUnit::Cycles => 1,
        TimeUnit::Ns | TimeUnit::Us | TimeUnit::Ms => {
            let hz = freq_hz.filter(|&hz| hz > 0).ok_or_else(|| {
                format!(
                    "time unit '{}' requires a positive core clock frequency",
                    unit.as_str()
                )
            })?;
            u128::from(hz)
        }
    };
    let scaled = u128::from(cycles)
        .saturating_mul(unit.scale_num())
        .div_ceil(den);
    let value = u64::try_from(scaled).unwrap_or(u64::MAX);
    if value > i32::MAX as u64 {
        return Err(format!(
            "quantized recovery cost {value} {} exceeds PrioritizedTPN 32-bit signed integer limit; try a coarser --time-unit (us or ms)",
            unit.as_str()
        ));
    }
    Ok(value)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn quantize_scalar_floor(cycles: f64, num: u128, den: u128) -> u64 {
    if !cycles.is_finite() || cycles <= 0.0 {
        return 0;
    }
    if (cycles - cycles.round()).abs() < 1e-9 && cycles <= u64::MAX as f64 {
        let c = cycles.round() as u128;
        let scaled = c.saturating_mul(num) / den;
        return u64::try_from(scaled).unwrap_or(u64::MAX);
    }
    let val = ((cycles * (num as f64)) / (den as f64)).floor();
    if !val.is_finite() || val <= 0.0 {
        0
    } else if val >= u64::MAX as f64 {
        u64::MAX
    } else {
        val as u64
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn quantize_scalar_ceil(cycles: f64, num: u128, den: u128) -> u64 {
    if !cycles.is_finite() || cycles <= 0.0 {
        return 0;
    }
    if (cycles - cycles.round()).abs() < 1e-9 && cycles <= u64::MAX as f64 {
        let c = cycles.round() as u128;
        let scaled = c.saturating_mul(num).div_ceil(den);
        return u64::try_from(scaled).unwrap_or(u64::MAX);
    }
    let val = ((cycles * (num as f64)) / (den as f64)).ceil();
    if !val.is_finite() || val <= 0.0 {
        0
    } else if val >= u64::MAX as f64 {
        u64::MAX
    } else {
        val as u64
    }
}

/// Converts a nanosecond scheduling parameter (`period_ns`, `deadline_ns`,
/// `release_offset_ns`, `release_jitter_ns`) into `unit`.
fn quantize_ns_value(
    ns: u64,
    freq_hz: Option<u64>,
    unit: TimeUnit,
    round_up: bool,
) -> Result<u64, String> {
    let raw = u128::from(ns);
    let converted = match unit {
        TimeUnit::Ns => raw,
        TimeUnit::Us => {
            if round_up {
                raw.div_ceil(1_000)
            } else {
                raw / 1_000
            }
        }
        TimeUnit::Ms => {
            if round_up {
                raw.div_ceil(1_000_000)
            } else {
                raw / 1_000_000
            }
        }
        TimeUnit::Cycles => {
            let hz = freq_hz.filter(|&hz| hz > 0).ok_or_else(|| {
                "converting nanosecond [system] timing fields to 'cycles' requires a core clock frequency"
                    .to_owned()
            })?;
            let product = raw.saturating_mul(u128::from(hz));
            if round_up {
                product.div_ceil(1_000_000_000)
            } else {
                product / 1_000_000_000
            }
        }
    };
    let val = u64::try_from(converted).unwrap_or(u64::MAX);
    if val > i32::MAX as u64 {
        return Err(format!(
            "converted scheduling parameter {val} {} exceeds PrioritizedTPN 32-bit signed integer limit; try a coarser --time-unit",
            unit.as_str()
        ));
    }
    Ok(val)
}

fn determine_wcet_kind(
    program: &ProgramCfg,
    segments: &[TaskSegmentTiming],
    caveats: &[String],
) -> &'static str {
    let all_finite_and_closed = !segments.is_empty()
        && segments.iter().all(|seg| {
            matches!(seg.status, CfgWcetStatus::Bounded | CfgWcetStatus::Partial)
                && seg.bcet_cycles.is_some_and(|v| v.is_finite() && v >= 0.0)
                && seg.wcet_cycles.is_some_and(|v| v.is_finite() && v >= 0.0)
        });
    if !all_finite_and_closed {
        return "pending";
    }
    let all_bounded = segments
        .iter()
        .all(|seg| seg.status == CfgWcetStatus::Bounded);
    if all_bounded && caveats.is_empty() && is_timing_model_certifiable(program) {
        return "certified";
    }
    let model_name = program.wcet.as_ref().map_or("", |w| w.model.as_str());
    if matches!(model_name, "cfg-ipet" | "cfg-longest-path") {
        "model"
    } else {
        "estimated"
    }
}

fn format_artifact_ref(options: &TdgExportOptions, function: &CfgFunction) -> String {
    if let Some(label) = options.artifact_label.as_deref() {
        format!("{label}#{}", function.id.as_str())
    } else {
        format!("cfgtime:{CFG_SCHEMA_VERSION}#{}", function.id.as_str())
    }
}

fn sanitize_task_base_id(raw: &str) -> String {
    let normalized = normalize_crate_hashes(raw);
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return "task".to_owned();
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_control() || ch.is_whitespace() {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    out
}

fn assign_unique_task_id(candidate: &str, used: &mut BTreeSet<String>) -> String {
    let base = sanitize_task_base_id(candidate);
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2_usize;
    loop {
        let next = format!("{base}_{suffix}");
        if used.insert(next.clone()) {
            return next;
        }
        suffix += 1;
    }
}

fn select_tdg_roots(program: &ProgramCfg) -> Result<Vec<&CfgWcetRoot>, String> {
    let Some(wcet) = program.wcet.as_ref() else {
        return Err("TDG export requires a board profile with a [wcet] section".to_owned());
    };
    let concurrent: Vec<&CfgWcetRoot> = wcet
        .roots
        .iter()
        .filter(|root| !matches!(root.kind, CfgRootKind::Startup | CfgRootKind::Main))
        .collect();
    if !concurrent.is_empty() {
        return Ok(concurrent);
    }
    if !wcet.roots.is_empty() {
        return Ok(wcet.roots.iter().collect());
    }
    Err("no execution roots available for TDG export".to_owned())
}

fn find_system_task<'a>(
    tasks: &'a [SystemTaskProfile],
    function: &CfgFunction,
    root: &CfgWcetRoot,
    program: &ProgramCfg,
) -> Option<&'a SystemTaskProfile> {
    let normalized_primary = normalize_crate_hashes(&function.primary_name);
    let normalized_root = root.name.as_deref().map(normalize_crate_hashes);
    let alias_names: Vec<&str> = program
        .aliases
        .iter()
        .filter(|alias| alias.function == function.id)
        .map(|alias| alias.name.as_str())
        .collect();

    tasks.iter().find(|task| {
        let target = task.target();
        let norm_target = normalize_crate_hashes(target);
        target == function.id.as_str()
            || target == function.primary_name
            || norm_target == normalized_primary
            || function
                .demangled_name
                .as_deref()
                .is_some_and(|d| d == target || normalize_crate_hashes(d) == norm_target)
            || root.name.as_deref() == Some(target)
            || normalized_root.as_deref() == Some(norm_target.as_str())
            || alias_names.contains(&target)
    })
}

fn serialize_segments(
    segments: &[TaskSegmentTiming],
    wcet_kind: &str,
    freq_hz: Option<u64>,
    unit: TimeUnit,
) -> Result<Vec<Value>, String> {
    if wcet_kind == "pending" {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        let bcet = seg
            .bcet_cycles
            .ok_or_else(|| "missing BCET cycle bound for non-pending segment".to_owned())?;
        let wcet = seg
            .wcet_cycles
            .ok_or_else(|| "missing WCET cycle bound for non-pending segment".to_owned())?;
        let (lo, hi) = quantize_interval(bcet, wcet, freq_hz, unit)?;
        let item = match seg.preemptible {
            Some(preemptible) => json!([lo, hi, preemptible]),
            None => json!([lo, hi]),
        };
        out.push(item);
    }
    Ok(out)
}

const fn ptpn_policy_name(blocking_model: Option<SystemBlockingModel>) -> &'static str {
    match blocking_model {
        Some(SystemBlockingModel::PriorityCeiling) => "pcp",
        None => "fixed",
    }
}

/// Exports analyzed execution roots and paired `2k + 1` lock segments as a
/// `PrioritizedTPN` Timed Dependency Graph (TDG) JSON document.
///
/// # Errors
///
/// Returns an error if `[wcet]` analysis was not run, no execution roots exist,
/// a requested wall-clock unit lacks a core clock frequency, or any quantized
/// value exceeds `PrioritizedTPN`'s integer bounds.
#[allow(clippy::too_many_lines)]
pub fn export_tdg_json(
    program: &ProgramCfg,
    board: Option<&BoardProfile>,
    options: &TdgExportOptions,
) -> Result<String, String> {
    let roots = select_tdg_roots(program)?;
    let freq_hz = frequency_hz(program);
    let unit = resolve_time_unit(options.time_unit, freq_hz)?;
    let system = board.and_then(BoardProfile::system);
    let wcet_method = program
        .wcet
        .as_ref()
        .map_or_else(|| "cfgtime".to_owned(), |w| w.model.clone());
    let num_cpus = program.multicore.as_ref().map_or(1_u32, |m| m.cores.max(1));
    let default_core = program.multicore.as_ref().map_or(0_u32, |m| m.core_id);

    let rtic_meta = crate::runtime::extract_rtic_task_metadata(program);
    let task_place_capacity = rtic_meta
        .values()
        .filter_map(|meta| meta.capacity)
        .max()
        .unwrap_or(1)
        .max(1);
    let async_by_fn: BTreeMap<&FunctionId, &crate::cfg::CfgAsyncPollFunction> = program
        .async_poll
        .as_ref()
        .map_or_else(BTreeMap::new, |info| {
            info.functions.iter().map(|f| (&f.function, f)).collect()
        });

    let mut used_ids = BTreeSet::new();
    let mut resources_by_id: BTreeMap<String, LockResourceSpec> = BTreeMap::new();
    let mut nodes = Vec::with_capacity(roots.len());
    let mut task_ids_in_order = Vec::with_capacity(roots.len());
    let mut root_id_by_selector: BTreeMap<String, String> = BTreeMap::new();
    let mut root_exit_by_selector: BTreeMap<String, String> = BTreeMap::new();
    let mut expanded_edges: Vec<Value> = Vec::new();
    let mut expanded_has_incoming = BTreeSet::new();
    let mut expanded_has_outgoing = BTreeSet::new();
    let mut periodic_specs = Vec::new();

    for (idx, root) in roots.iter().enumerate() {
        let function = program.function(&root.function).ok_or_else(|| {
            format!(
                "missing function {} referenced by execution root",
                root.function.as_str()
            )
        })?;
        let candidate_name = root
            .name
            .as_deref()
            .or(function.demangled_name.as_deref())
            .unwrap_or(&function.primary_name);
        let task_id = assign_unique_task_id(candidate_name, &mut used_ids);

        let sys_task = system.and_then(|s| find_system_task(s.tasks(), function, root, program));
        let profile = slice_function_by_locks(program, function);
        for spec in &profile.locks {
            resources_by_id
                .entry(spec.id.clone())
                .or_insert_with(|| spec.clone());
        }
        let wcet_kind = determine_wcet_kind(program, &profile.segments, &profile.caveats);
        let time_values = serialize_segments(&profile.segments, wcet_kind, freq_hz, unit)?;

        let priority = sys_task
            .and_then(SystemTaskProfile::priority)
            .or_else(|| rtic_meta.get(&function.id).and_then(|m| m.priority))
            .unwrap_or_else(|| {
                let base = if root.kind == CfgRootKind::Isr {
                    150_u32
                } else {
                    100_u32
                };
                base.saturating_sub(u32::try_from(idx).unwrap_or(0))
            });

        let expanded = options
            .expand_async_steps
            .then(|| {
                async_by_fn.get(&function.id).copied().and_then(|poll_fn| {
                    try_build_async_step_nodes(
                        poll_fn,
                        function,
                        &task_id,
                        default_core,
                        priority,
                        sys_task,
                        &wcet_method,
                        options,
                        freq_hz,
                        unit,
                    )
                })
            })
            .flatten()
            .transpose()?;

        let (entry_node_id, exit_node_id) = if let Some(exp) = expanded {
            for sid in &exp.step_ids {
                task_ids_in_order.push(sid.clone());
            }
            nodes.extend(exp.nodes);
            for (src, dst, label) in exp.edges {
                expanded_has_outgoing.insert(src.clone());
                expanded_has_incoming.insert(dst.clone());
                expanded_edges.push(json!({
                    "source": src,
                    "target": dst,
                    "label": label,
                }));
            }
            (exp.first_id, exp.last_id)
        } else {
            task_ids_in_order.push(task_id.clone());
            let lock_ids: Vec<String> = profile.locks.iter().map(|spec| spec.id.clone()).collect();
            let mut node_obj = Map::new();
            node_obj.insert("id".to_owned(), json!(task_id));
            node_obj.insert("type".to_owned(), json!("task"));
            node_obj.insert("core".to_owned(), json!(default_core));
            node_obj.insert("priority".to_owned(), json!(priority));
            if let Some(deadline_ns) = sys_task.and_then(SystemTaskProfile::deadline_ns) {
                let deadline = quantize_ns_value(deadline_ns, freq_hz, unit, false)?;
                node_obj.insert("deadline".to_owned(), json!(deadline));
            }
            node_obj.insert("locks".to_owned(), json!(lock_ids));
            node_obj.insert("time".to_owned(), Value::Array(time_values));
            node_obj.insert("wcet_kind".to_owned(), json!(wcet_kind));
            node_obj.insert("wcet_method".to_owned(), json!(wcet_method));
            node_obj.insert(
                "wcet_artifact".to_owned(),
                json!(format_artifact_ref(options, function)),
            );
            nodes.push(Value::Object(node_obj));
            (task_id.clone(), task_id.clone())
        };

        register_root_selectors(
            &mut root_id_by_selector,
            &mut root_exit_by_selector,
            function,
            root,
            &task_id,
            &entry_node_id,
            &exit_node_id,
        );

        if let Some(period_ns) = sys_task.and_then(SystemTaskProfile::period_ns) {
            let period = quantize_ns_value(period_ns, freq_hz, unit, false)?.max(1);
            let offset = sys_task
                .and_then(SystemTaskProfile::release_offset_ns)
                .map(|ns| quantize_ns_value(ns, freq_hz, unit, true))
                .transpose()?
                .unwrap_or(0);
            let jitter = sys_task
                .and_then(SystemTaskProfile::release_jitter_ns)
                .map(|ns| quantize_ns_value(ns, freq_hz, unit, true))
                .transpose()?
                .unwrap_or(0);
            periodic_specs.push(json!({
                "task": entry_node_id,
                "period": period,
                "offset": offset,
                "jitter": jitter,
            }));
        }
    }

    let mut edges = expanded_edges;
    let mut has_incoming = expanded_has_incoming;
    let mut has_outgoing = expanded_has_outgoing;
    let mut seen_edges: BTreeSet<(String, String)> = edges
        .iter()
        .filter_map(|e| {
            Some((
                e.get("source")?.as_str()?.to_owned(),
                e.get("target")?.as_str()?.to_owned(),
            ))
        })
        .collect();
    if let Some(sys) = system {
        for link in sys.links() {
            let from_key = normalize_crate_hashes(link.from());
            let to_key = normalize_crate_hashes(link.to());
            let Some(src) = root_exit_by_selector
                .get(link.from())
                .or_else(|| root_exit_by_selector.get(&from_key))
            else {
                continue;
            };
            let Some(dst) = root_id_by_selector
                .get(link.to())
                .or_else(|| root_id_by_selector.get(&to_key))
            else {
                continue;
            };
            if seen_edges.insert((src.clone(), dst.clone())) {
                has_outgoing.insert(src.clone());
                has_incoming.insert(dst.clone());
                edges.push(json!({
                    "source": src,
                    "target": dst,
                    "label": link.count().max(1).to_string(),
                }));
            }
        }
    }
    append_spawn_precedence_edges(
        program,
        &root_exit_by_selector,
        &root_id_by_selector,
        &mut seen_edges,
        &mut has_incoming,
        &mut has_outgoing,
        &mut edges,
    );

    let start: Vec<String> = task_ids_in_order
        .iter()
        .filter(|id| !has_incoming.contains(*id))
        .cloned()
        .collect();
    let end: Vec<String> = task_ids_in_order
        .iter()
        .filter(|id| !has_outgoing.contains(*id))
        .cloned()
        .collect();

    let resources: Vec<Value> = resources_by_id
        .values()
        .map(|spec| {
            json!({
                "id": spec.id,
                "kind": spec.kind.ptpn_resource_kind(),
            })
        })
        .collect();

    let graph_name = board
        .and_then(|b| b.name().or(Some(b.id())))
        .unwrap_or("cfgtime_export");

    let mut config = Map::new();
    config.insert("num_cpus".to_owned(), json!(num_cpus));
    config.insert("cores_per_cpu".to_owned(), json!(1));
    config.insert("task_place_capacity".to_owned(), json!(task_place_capacity));
    config.insert(
        "policy".to_owned(),
        json!(ptpn_policy_name(
            system.and_then(SystemProfileAlias::blocking_model)
        )),
    );
    config.insert("resources".to_owned(), Value::Array(resources));
    config.insert("start".to_owned(), json!(start));
    config.insert("end".to_owned(), json!(end));
    if !periodic_specs.is_empty() {
        config.insert("periodic".to_owned(), Value::Array(periodic_specs));
    }

    let root_doc = json!({
        "graph": {
            "name": graph_name,
            "time_unit": unit.as_str(),
            "generator": "cfgtime",
            "cfg_schema_version": CFG_SCHEMA_VERSION,
        },
        "configuration": Value::Object(config),
        "nodes": Value::Array(nodes),
        "edges": Value::Array(edges),
    });

    serde_json::to_string_pretty(&root_doc)
        .map_err(|err| format!("failed to serialize TDG JSON: {err}"))
}

// Helper trait alias avoidance via direct inherent call in export_tdg_json:
use crate::board_profile::SystemProfile as SystemProfileAlias;

struct ExpandedAsyncTask {
    step_ids: Vec<String>,
    first_id: String,
    last_id: String,
    nodes: Vec<Value>,
    edges: Vec<(String, String, String)>,
}

fn register_root_selectors(
    entry_map: &mut BTreeMap<String, String>,
    exit_map: &mut BTreeMap<String, String>,
    function: &CfgFunction,
    root: &CfgWcetRoot,
    task_id: &str,
    entry_id: &str,
    exit_id: &str,
) {
    let mut keys = vec![
        task_id.to_owned(),
        function.id.as_str().to_owned(),
        function.primary_name.clone(),
        normalize_crate_hashes(&function.primary_name),
    ];
    if let Some(name) = root.name.as_deref() {
        keys.push(name.to_owned());
        keys.push(normalize_crate_hashes(name));
    }
    if let Some(demangled) = function.demangled_name.as_deref() {
        keys.push(demangled.to_owned());
        keys.push(normalize_crate_hashes(demangled));
    }
    for key in keys {
        entry_map.insert(key.clone(), entry_id.to_owned());
        exit_map.insert(key, exit_id.to_owned());
    }
}

#[allow(clippy::too_many_arguments)]
fn try_build_async_step_nodes(
    poll_fn: &crate::cfg::CfgAsyncPollFunction,
    function: &CfgFunction,
    task_id: &str,
    default_core: u32,
    priority: u32,
    sys_task: Option<&SystemTaskProfile>,
    wcet_method: &str,
    options: &TdgExportOptions,
    freq_hz: Option<u64>,
    unit: TimeUnit,
) -> Option<Result<ExpandedAsyncTask, String>> {
    let active_steps: Vec<&crate::cfg::CfgAsyncPollStep> = poll_fn
        .steps
        .iter()
        .filter(|step| !step.is_panic_arm)
        .collect();
    if active_steps.len() < 2 {
        return None;
    }

    let mut step_ids = Vec::with_capacity(active_steps.len());
    let mut nodes = Vec::with_capacity(active_steps.len());
    let deadline = match sys_task.and_then(SystemTaskProfile::deadline_ns) {
        Some(ns) => match quantize_ns_value(ns, freq_hz, unit, false) {
            Ok(v) => Some(v),
            Err(err) => return Some(Err(err)),
        },
        None => None,
    };

    for step in &active_steps {
        let step_id = format!("{task_id}__step_{}", step.step_index);
        step_ids.push(step_id.clone());
        let (wcet_kind, time_values) = match (step.bcet_cycles, step.wcet_cycles) {
            (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() => {
                match quantize_interval(lo, hi, freq_hz, unit) {
                    Ok((qmin, qmax)) => ("model", vec![json!([qmin, qmax, false])]),
                    Err(err) => return Some(Err(err)),
                }
            }
            _ => ("pending", Vec::new()),
        };
        let mut obj = Map::new();
        obj.insert("id".to_owned(), json!(step_id));
        obj.insert("type".to_owned(), json!("task"));
        obj.insert("core".to_owned(), json!(default_core));
        obj.insert("priority".to_owned(), json!(priority));
        obj.insert("preemptible".to_owned(), json!(false));
        if let Some(d) = deadline {
            obj.insert("deadline".to_owned(), json!(d));
        }
        obj.insert("locks".to_owned(), json!(Vec::<String>::new()));
        obj.insert("time".to_owned(), Value::Array(time_values));
        obj.insert("wcet_kind".to_owned(), json!(wcet_kind));
        obj.insert("wcet_method".to_owned(), json!(wcet_method));
        obj.insert(
            "wcet_artifact".to_owned(),
            json!(format!(
                "{}#step_{}",
                format_artifact_ref(options, function),
                step.step_index
            )),
        );
        nodes.push(Value::Object(obj));
    }

    let (edges, first_id, last_id) =
        build_async_step_edges_and_endpoints(poll_fn, &active_steps, &step_ids);

    Some(Ok(ExpandedAsyncTask {
        step_ids,
        first_id,
        last_id,
        nodes,
        edges,
    }))
}

fn build_async_step_edges_and_endpoints(
    poll_fn: &crate::cfg::CfgAsyncPollFunction,
    active_steps: &[&crate::cfg::CfgAsyncPollStep],
    step_ids: &[String],
) -> (Vec<(String, String, String)>, String, String) {
    let mut id_by_step: BTreeMap<u32, String> = BTreeMap::new();
    let mut step_by_idx: BTreeMap<u32, &crate::cfg::CfgAsyncPollStep> = BTreeMap::new();
    for (step, step_id) in active_steps.iter().zip(step_ids.iter()) {
        id_by_step.insert(step.step_index, step_id.clone());
        step_by_idx.insert(step.step_index, step);
    }

    let mut edges: Vec<(String, String, String)> = Vec::new();
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut in_deg: BTreeMap<u32, usize> = active_steps.iter().map(|s| (s.step_index, 0)).collect();
    let mut out_deg: BTreeMap<u32, usize> =
        active_steps.iter().map(|s| (s.step_index, 0)).collect();

    for tr in &poll_fn.transitions {
        if tr.is_back_edge || tr.from_step == tr.to_step {
            continue;
        }
        let (Some(src_id), Some(dst_id)) =
            (id_by_step.get(&tr.from_step), id_by_step.get(&tr.to_step))
        else {
            continue;
        };
        if adj
            .get(&tr.from_step)
            .is_some_and(|targets| targets.contains(&tr.to_step))
            || step_reachable(&adj, tr.to_step, tr.from_step)
        {
            continue;
        }
        adj.entry(tr.from_step).or_default().push(tr.to_step);
        *out_deg.entry(tr.from_step).or_insert(0) += 1;
        *in_deg.entry(tr.to_step).or_insert(0) += 1;
        let has_timer = step_by_idx[&tr.from_step].callees.iter().any(|callee| {
            let lower = callee.to_ascii_lowercase();
            lower.contains("timer::after") || lower.contains("embassy_time")
        });
        let label = if has_timer { "[1, 1]" } else { "1" };
        edges.push((src_id.clone(), dst_id.clone(), label.to_owned()));
    }

    if edges.is_empty() {
        for idx in 0..active_steps.len().saturating_sub(1) {
            let has_timer = active_steps[idx].callees.iter().any(|callee| {
                let lower = callee.to_ascii_lowercase();
                lower.contains("timer::after") || lower.contains("embassy_time")
            });
            let label = if has_timer { "[1, 1]" } else { "1" };
            edges.push((
                step_ids[idx].clone(),
                step_ids[idx + 1].clone(),
                label.to_owned(),
            ));
        }
        return (
            edges,
            step_ids[0].clone(),
            step_ids[step_ids.len() - 1].clone(),
        );
    }

    let first_step = active_steps
        .iter()
        .copied()
        .filter(|s| in_deg.get(&s.step_index).copied().unwrap_or(0) == 0)
        .min_by_key(|s| (u8::from(s.discriminant != Some(0)), s.step_index))
        .unwrap_or(active_steps[0]);
    let last_step = active_steps
        .iter()
        .copied()
        .filter(|s| out_deg.get(&s.step_index).copied().unwrap_or(0) == 0)
        .max_by_key(|s| s.step_index)
        .unwrap_or(active_steps[active_steps.len() - 1]);
    (
        edges,
        id_by_step[&first_step.step_index].clone(),
        id_by_step[&last_step.step_index].clone(),
    )
}

fn step_reachable(adj: &BTreeMap<u32, Vec<u32>>, start: u32, goal: u32) -> bool {
    if start == goal {
        return true;
    }
    let mut seen = BTreeSet::from([start]);
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some(node) = queue.pop_front() {
        if let Some(nexts) = adj.get(&node) {
            for &n in nexts {
                if n == goal {
                    return true;
                }
                if seen.insert(n) {
                    queue.push_back(n);
                }
            }
        }
    }
    false
}

fn append_spawn_precedence_edges(
    program: &ProgramCfg,
    root_exit_by_selector: &BTreeMap<String, String>,
    root_id_by_selector: &BTreeMap<String, String>,
    seen_edges: &mut BTreeSet<(String, String)>,
    has_incoming: &mut BTreeSet<String>,
    has_outgoing: &mut BTreeSet<String>,
    edges: &mut Vec<Value>,
) {
    for site in &program.concurrency {
        let crate::cfg::CfgConcurrencyKind::Spawn {
            entry: Some(target),
            ..
        } = &site.operation
        else {
            continue;
        };
        let Some(src) = root_exit_by_selector.get(site.function.as_str()) else {
            continue;
        };
        let Some(dst) = root_id_by_selector.get(target.as_str()) else {
            continue;
        };
        if src != dst && seen_edges.insert((src.clone(), dst.clone())) {
            has_outgoing.insert(src.clone());
            has_incoming.insert(dst.clone());
            edges.push(json!({
                "source": src,
                "target": dst,
                "label": "1",
            }));
        }
    }
}

fn resolve_template_task<'a>(
    program: &'a ProgramCfg,
    node: &Map<String, Value>,
    node_id: &str,
) -> Result<&'a CfgFunction, String> {
    let selector = node
        .get("cfgtime_symbol")
        .and_then(Value::as_str)
        .or_else(|| node.get("symbol").and_then(Value::as_str))
        .unwrap_or(node_id);

    if let Ok(matches) = program.select(Some(selector)) {
        if matches.len() == 1 {
            return Ok(matches[0]);
        }
        if matches.len() > 1 {
            return Err(format!(
                "TDG task '{node_id}' (selector '{selector}') matches {} functions; set cfgtime_symbol to disambiguate",
                matches.len()
            ));
        }
    }

    let normalized_selector = normalize_crate_hashes(selector);
    let mut fallback: Vec<&CfgFunction> = program
        .functions
        .iter()
        .filter(|function| {
            function.id.as_str() == selector
                || function.primary_name == selector
                || normalize_crate_hashes(&function.primary_name) == normalized_selector
                || function.demangled_name.as_deref().is_some_and(|d| {
                    d == selector || normalize_crate_hashes(d) == normalized_selector
                })
                || program.roots.iter().any(|root| {
                    root.function == function.id
                        && root.name.as_deref().is_some_and(|name| {
                            name == selector || normalize_crate_hashes(name) == normalized_selector
                        })
                })
        })
        .collect();
    fallback.dedup_by(|a, b| a.id == b.id);
    match fallback.len() {
        1 => Ok(fallback[0]),
        0 => Err(format!(
            "TDG task '{node_id}' (selector '{selector}') did not match any analyzed function"
        )),
        n => Err(format!(
            "TDG task '{node_id}' (selector '{selector}') matched {n} functions; set cfgtime_symbol to disambiguate"
        )),
    }
}

/// Back-annotates an existing `PrioritizedTPN` TDG JSON document (for example one
/// containing `"wcet_kind": "pending"` tasks) with `[bcet, wcet]` bounds and
/// `2k + 1` lock segments computed by `cfgtime`.
///
/// # Errors
///
/// Returns an error when the template JSON is invalid, `[wcet]` analysis was not
/// run, any task node cannot be uniquely matched to an analyzed function, or a
/// task's declared `locks.len()` does not match the recovered sequential locks.
#[allow(clippy::too_many_lines)]
pub fn populate_tdg_json(
    template_json: &str,
    program: &ProgramCfg,
    options: &TdgExportOptions,
) -> Result<String, String> {
    if program.wcet.is_none() {
        return Err("TDG population requires a board profile with a [wcet] section".to_owned());
    }
    let mut doc: Value = serde_json::from_str(template_json)
        .map_err(|err| format!("failed to parse template TDG JSON: {err}"))?;
    let freq_hz = frequency_hz(program);
    let unit = resolve_time_unit(options.time_unit, freq_hz)?;
    let wcet_method = program
        .wcet
        .as_ref()
        .map_or_else(|| "cfgtime".to_owned(), |w| w.model.clone());

    let Some(nodes) = doc.get_mut("nodes").and_then(Value::as_array_mut) else {
        return Err("template TDG JSON is missing a 'nodes' array".to_owned());
    };

    for node in nodes.iter_mut() {
        let Some(obj) = node.as_object_mut() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) != Some("task") {
            continue;
        }
        let node_id = obj
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "template TDG task node is missing string 'id'".to_owned())?
            .to_owned();
        let function = resolve_template_task(program, obj, &node_id)?;
        let declared_locks = match obj.get("locks") {
            None => 0_usize,
            Some(Value::Array(items)) => items.len(),
            Some(_) => {
                return Err(format!("TDG task '{node_id}' has non-array 'locks' field"));
            }
        };

        let (segments, caveats) = if declared_locks == 0 {
            let whole = whole_task_segment_for_function(function);
            (vec![whole], Vec::new())
        } else {
            let profile = slice_function_by_locks(program, function);
            if profile.locks.len() != declared_locks {
                return Err(format!(
                    "TDG task '{node_id}' declares {declared_locks} lock(s), but cfgtime recovered {} paired lock span(s)",
                    profile.locks.len()
                ));
            }
            (profile.segments, profile.caveats)
        };

        let wcet_kind = determine_wcet_kind(program, &segments, &caveats);
        let time_values = serialize_segments(&segments, wcet_kind, freq_hz, unit)?;

        obj.insert("time".to_owned(), Value::Array(time_values));
        obj.insert("wcet_kind".to_owned(), json!(wcet_kind));
        obj.insert("wcet_method".to_owned(), json!(wcet_method));
        obj.insert(
            "wcet_artifact".to_owned(),
            json!(format_artifact_ref(options, function)),
        );
    }

    serde_json::to_string_pretty(&doc)
        .map_err(|err| format!("failed to serialize populated TDG JSON: {err}"))
}

fn whole_task_segment_for_function(function: &CfgFunction) -> TaskSegmentTiming {
    let wcet = function.wcet.as_ref();
    let wcet_cycles = wcet.and_then(|w| w.cycles);
    let bcet_cycles = wcet
        .and_then(|w| w.bcet_cycles)
        .or_else(|| wcet_cycles.map(|_| 0.0))
        .map(|bcet| wcet_cycles.map_or(bcet, |w| bcet.min(w)));
    TaskSegmentTiming {
        kind: crate::lock_slices::SegmentKind::WholeTask,
        lock: None,
        preemptible: None,
        status: wcet.map_or(CfgWcetStatus::Unknown, |w| w.status),
        bcet_cycles,
        wcet_cycles,
        bcet_time_ns: wcet.and_then(|w| w.bcet_time_ns),
        wcet_time_ns: wcet.and_then(|w| w.time_ns),
    }
}

#[cfg(test)]
mod tests {
    use cfgtime_schema::{
        Addr, Confidence, CostRange, Determinism, FrequencyDomain, FrequencyDomainId,
        FrequencySource, FunctionId, FunctionKind, Language, LockKind, LockOperation, RuntimeId,
        TimingInfo, TimingModelId, TimingModelInfo, TimingParams,
    };
    use serde_json::Value;

    use super::{
        TdgExportOptions, TimeUnit, export_tdg_json, populate_tdg_json, quantize_interval,
    };
    use crate::cfg::{
        CfgBlockDraft, CfgDataMemoryInfo, CfgEdgeDraft, CfgEdgeKind, CfgFlowFactsInfo, CfgFunction,
        CfgFunctionWcet, CfgInstruction, CfgLockEvent, CfgRoot, CfgRootKind, CfgTerminator,
        CfgWcetInfo, CfgWcetRoot, CfgWcetStatus, FunctionCfg, ProgramCfg,
    };

    fn nop_block(address: u64, terminator: CfgTerminator, cycles: f64) -> CfgBlockDraft {
        CfgBlockDraft {
            address,
            size: 4,
            instructions: vec![CfgInstruction {
                address,
                size: 4,
                bytes: vec![0; 4],
                mnemonic: "nop".to_owned(),
                operands: String::new(),
                text: "nop".to_owned(),
                is_call: terminator == CfgTerminator::Call,
                is_jump: false,
                is_return: terminator == CfgTerminator::Return,
                is_conditional: false,
                direct_target: None,
                indirect: None,
                memory_accesses: Vec::new(),
                cycles: Some(CostRange::exact(cycles)),
                source: None,
            }],
            calls: Vec::new(),
            cycles: Some(CostRange::exact(cycles)),
            terminator,
        }
    }

    fn edge(from: u64, to: u64, kind: CfgEdgeKind) -> CfgEdgeDraft {
        CfgEdgeDraft {
            from,
            to,
            kind,
            site: from,
            conditional: false,
        }
    }

    fn lock_event(site: u64, op: LockOperation) -> CfgLockEvent {
        CfgLockEvent {
            function: FunctionId::new("fn:0x1000"),
            site: Addr::from(site),
            extent: None,
            call_site: None,
            runtime: RuntimeId::new("rust-critical-section"),
            api: "critical_section::acquire".to_owned(),
            lock_kind: LockKind::Other,
            operation: op,
            inlined: false,
            inline_depth: None,
            confidence: Confidence::High,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn sample_program(certifiable: bool, with_lock: bool) -> ProgramCfg {
        let blocks = vec![
            nop_block(0x1000, CfgTerminator::Fallthrough, 10.0),
            nop_block(0x1004, CfgTerminator::Fallthrough, 20.0),
            nop_block(0x1008, CfgTerminator::Return, 5.0),
        ];
        let edges = vec![
            edge(0x1000, 0x1004, CfgEdgeKind::Fallthrough),
            edge(0x1004, 0x1008, CfgEdgeKind::Fallthrough),
        ];
        let cfg = FunctionCfg::build(blocks, edges, Some(0x1000));
        let func = CfgFunction {
            id: FunctionId::new("fn:0x1000"),
            primary_name: "app::control_task".to_owned(),
            demangled_name: None,
            symbols: Vec::new(),
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: 0x1000,
            size: 0x10,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg,
            wcet: Some(CfgFunctionWcet {
                status: CfgWcetStatus::Bounded,
                cycles: Some(35.0),
                bcet_cycles: Some(35.0),
                time_ns: Some(350.0),
                bcet_time_ns: Some(350.0),
                path: Vec::new(),
                reason: None,
                unresolved_calls: 0,
                external_calls: 0,
                ipet: None,
            }),
        };

        let mut program = ProgramCfg::new(vec![func]);
        program.roots.push(CfgRoot {
            function: FunctionId::new("fn:0x1000"),
            kind: CfgRootKind::Task,
            name: Some("control_task".to_owned()),
            vector: None,
            irq: None,
            confidence: Confidence::High,
        });
        if with_lock {
            program.locks = vec![
                lock_event(0x1004, LockOperation::Acquire),
                lock_event(0x1004, LockOperation::Release),
            ];
        }
        program.timing = Some(TimingInfo {
            models: vec![TimingModelInfo {
                id: TimingModelId::new(if certifiable {
                    "riscv64-bounded"
                } else {
                    "aarch64"
                }),
                arch: if certifiable {
                    "riscv64".to_owned()
                } else {
                    "aarch64".to_owned()
                },
                core: None,
                determinism: if certifiable {
                    Determinism::Bounded
                } else {
                    Determinism::Statistical
                },
                table_version: "1".to_owned(),
                params: TimingParams::default(),
                caveats: Vec::new(),
            }],
            frequency_domains: vec![FrequencyDomain {
                id: FrequencyDomainId::new("clk:core"),
                name: "core".to_owned(),
                hz: 100_000_000,
                source: FrequencySource::BoardProfile,
                confidence: Confidence::High,
            }],
            default_frequency_domain: Some(FrequencyDomainId::new("clk:core")),
            caveats: Vec::new(),
        });
        program.data_memory = Some(CfgDataMemoryInfo {
            model: "region-latency".to_owned(),
            functions_analyzed: 1,
            blocks_analyzed: 3,
            accesses: 2,
            resolved_accesses: 2,
            unresolved_accesses: 0,
            mapped_accesses: 2,
            unmapped_accesses: 0,
            read_wait_cycles: 0,
            write_wait_cycles: 0,
            wait_cycles: 0,
            caveats: Vec::new(),
        });
        program.wcet = Some(CfgWcetInfo {
            model: if certifiable {
                "cfg-ipet".to_owned()
            } else {
                "cfg-longest-path".to_owned()
            },
            default_loop_bound: Some(4),
            max_states: 1024,
            frequency_hz: Some(100_000_000),
            solver: Some("microlp".to_owned()),
            flow_facts: Some(CfgFlowFactsInfo {
                source: "test".to_owned(),
                default_loop_bound: Some(4),
                bound_nonterminating_loops: false,
                loops: Vec::new(),
                branches: Vec::new(),
                calls: Vec::new(),
                conflicts: Vec::new(),
            }),
            functions_analyzed: 1,
            functions_partial: 0,
            functions_unbounded: 0,
            functions_unknown: 0,
            roots: vec![CfgWcetRoot {
                function: FunctionId::new("fn:0x1000"),
                kind: CfgRootKind::Task,
                name: Some("control_task".to_owned()),
                status: CfgWcetStatus::Bounded,
                cycles: Some(35.0),
                bcet_cycles: Some(35.0),
                time_ns: Some(350.0),
                bcet_time_ns: Some(350.0),
                path: Vec::new(),
            }],
            caveats: Vec::new(),
        });
        program
    }

    #[test]
    fn quantize_interval_rounds_outward_soundly() {
        assert_eq!(
            quantize_interval(12.8, 19.2, None, TimeUnit::Cycles).unwrap(),
            (12, 20)
        );
        // 100 MHz => 10 ns/cycle: exact integer conversion stays tight
        assert_eq!(
            quantize_interval(20.0, 35.0, Some(100_000_000), TimeUnit::Ns).unwrap(),
            (200, 350)
        );
        // 300 MHz => 3.333 ns/cycle: floor(1 * 1000 / 300) = 3, ceil(1 * 1000 / 300) = 4
        assert_eq!(
            quantize_interval(1.0, 1.0, Some(300_000_000), TimeUnit::Ns).unwrap(),
            (3, 4)
        );
        // Microseconds: 25 ns = 0.025 us -> [0, 1]
        assert_eq!(
            quantize_interval(1.0, 2.5, Some(100_000_000), TimeUnit::Us).unwrap(),
            (0, 1)
        );
    }

    #[test]
    fn export_tdg_json_emits_valid_graph_and_certified_provenance() {
        let certified_program = sample_program(true, true);
        let rendered = export_tdg_json(&certified_program, None, &TdgExportOptions::default())
            .expect("TDG export should succeed");
        let parsed: Value = serde_json::from_str(&rendered).expect("valid JSON");
        assert_eq!(parsed["configuration"]["resources"][0]["kind"], "mutex");
        assert_eq!(parsed["nodes"][0]["id"], "control_task");
        assert_eq!(parsed["nodes"][0]["wcet_kind"], "certified");
        assert_eq!(parsed["nodes"][0]["locks"].as_array().unwrap().len(), 1);
        let time = parsed["nodes"][0]["time"].as_array().unwrap();
        assert_eq!(time.len(), 3);
        assert_eq!(time[0], serde_json::json!([100, 100]));
        assert_eq!(time[1], serde_json::json!([200, 200, false]));
        assert_eq!(time[2], serde_json::json!([50, 50]));

        let model_program = sample_program(false, false);
        let rendered_model = export_tdg_json(
            &model_program,
            None,
            &TdgExportOptions {
                time_unit: Some(TimeUnit::Cycles),
                artifact_label: None,
                expand_async_steps: false,
            },
        )
        .expect("model TDG export should succeed");
        let parsed_model: Value = serde_json::from_str(&rendered_model).expect("valid JSON");
        assert_eq!(parsed_model["nodes"][0]["wcet_kind"], "model");
        assert_eq!(
            parsed_model["nodes"][0]["time"],
            serde_json::json!([[35, 35]])
        );
    }

    #[test]
    fn populate_tdg_json_fills_pending_tasks_and_preserves_metadata() {
        let program = sample_program(true, true);
        let template = serde_json::json!({
            "graph": { "name": "DemoSystem" },
            "configuration": {
                "num_cpus": 1,
                "cores_per_cpu": 1,
                "task_place_capacity": 1,
                "policy": "fixed",
                "resources": [{ "id": "mutex_cs", "kind": "mutex" }],
                "start": ["control_task"],
                "end": ["control_task"],
                "periodic": [{ "task": "control_task", "period": 1000 }]
            },
            "nodes": [
                {
                    "id": "control_task",
                    "type": "task",
                    "core": 0,
                    "priority": 120,
                    "locks": ["mutex_cs"],
                    "time": [],
                    "wcet_kind": "pending"
                }
            ],
            "edges": []
        })
        .to_string();

        let populated = populate_tdg_json(
            &template,
            &program,
            &TdgExportOptions {
                time_unit: Some(TimeUnit::Ns),
                artifact_label: Some("fw.elf".to_owned()),
                expand_async_steps: false,
            },
        )
        .expect("populate should succeed");
        let doc: Value = serde_json::from_str(&populated).expect("valid JSON");
        assert_eq!(doc["configuration"]["periodic"][0]["period"], 1000);
        assert_eq!(doc["nodes"][0]["priority"], 120);
        assert_eq!(doc["nodes"][0]["wcet_kind"], "certified");
        assert_eq!(doc["nodes"][0]["wcet_method"], "cfg-ipet");
        assert_eq!(doc["nodes"][0]["wcet_artifact"], "fw.elf#fn:0x1000");
        assert_eq!(
            doc["nodes"][0]["time"],
            serde_json::json!([[100, 100], [200, 200, false], [50, 50]])
        );

        let mismatched = template.replace("[\"mutex_cs\"]", "[]");
        // With 0 declared locks vs whole task: succeeds with 1 interval.
        let ok_zero = populate_tdg_json(&mismatched, &program, &TdgExportOptions::default())
            .expect("0 declared locks uses whole task");
        let ok_doc: Value = serde_json::from_str(&ok_zero).unwrap();
        assert_eq!(ok_doc["nodes"][0]["time"].as_array().unwrap().len(), 1);

        let too_many = template.replace("[\"mutex_cs\"]", "[\"mutex_a\", \"mutex_b\"]");
        let err = populate_tdg_json(&too_many, &program, &TdgExportOptions::default())
            .expect_err("lock mismatch must fail");
        assert!(err.contains("declares 2 lock(s)"));
    }
}
