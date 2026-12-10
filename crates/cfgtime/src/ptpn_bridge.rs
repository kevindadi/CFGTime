//! Cross-process `PrioritizedTPN` verification bridge and source-level witness
//! attribution.
//!
//! Invokes the external `ptpn` binary (`check` + `analyze --export-metrics`)
//! on a TDG JSON model, parses the resulting response-time metrics and
//! diagnostics JSON, and maps counterexample/worst-case trace steps back to
//! `CFGTime` function symbols, binary addresses, lock resources, and DWARF
//! `file:line` source locations.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cfg::{CfgFunction, ProgramCfg};
use crate::rules::normalize_crate_hashes;
use crate::tdg::TimeUnit;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Options passed to `verify_tdg_with_ptpn`.
#[derive(Clone, Debug)]
pub struct PtpnVerifyOptions {
    /// Path to the `PrioritizedTPN` `ptpn` CLI executable.
    pub ptpn_bin: PathBuf,
    /// Preemption recovery cost passed via `--recovery-cost` (in `time_unit`).
    pub recovery_cost: u64,
    /// Optional state-space ceiling passed via `--max-states`.
    pub max_states: Option<usize>,
    /// Integer time unit matching the TDG document and `recovery_cost`.
    pub time_unit: TimeUnit,
}

/// One step in a `PrioritizedTPN` worst-case witness trace attributed back to
/// ELF symbols, addresses, locks, and DWARF source lines.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WitnessStepAttribution {
    /// Transition name emitted by `PrioritizedTPN`.
    pub transition: String,
    /// Dwell / segment duration reported by `worst_case_trace`, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<i64>,
    /// Attributed TDG task identifier, if matched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Attributed ELF function name, if matched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_name: Option<String>,
    /// Entry address (`0x...`) of the attributed ELF function, if matched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// DWARF `file:line` source location of the attributed function, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Lock resource name associated with the step, if matched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock: Option<String>,
}

/// Breakdown of worst-case response time components reported by `PrioritizedTPN`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WcrtDecomposition {
    /// Whether `PrioritizedTPN` emitted a response-time decomposition.
    #[serde(default)]
    pub available: bool,
    /// Whether the observed worst-case trace reached completion.
    #[serde(default)]
    pub completed: bool,
    /// `--recovery-cost` parameter used during exploration.
    #[serde(default)]
    pub recovery_cost_param: i64,
    /// Total observed response time.
    #[serde(default)]
    pub total_response: i64,
    /// Initial queueing delay before first dispatch.
    #[serde(default)]
    pub initial_queue: i64,
    /// Direct execution service time.
    #[serde(default)]
    pub service_time: i64,
    /// Higher-priority preemption/interruption delay.
    #[serde(default)]
    pub interruption_time: i64,
    /// Total CRPD/preemption recovery delay.
    #[serde(default)]
    pub recovery_time: i64,
    /// Spin-lock wait delay.
    #[serde(default)]
    pub spin_wait: i64,
    /// Lock/blocking delay.
    #[serde(default)]
    pub lock_wait: i64,
    /// Inter-segment delay.
    #[serde(default)]
    pub inter_segment_wait: i64,
    /// Other wait delay.
    #[serde(default)]
    pub other_wait: i64,
    /// Count of true preemption resumptions along the witness.
    #[serde(default)]
    pub true_resumptions: u64,
}

/// Per-task verification result with `CFGTime` symbol/DWARF attribution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AttributedTaskResult {
    /// TDG task identifier.
    pub task_id: String,
    /// Source `wcet_symbol` recorded on the TDG task, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    /// Matched `CFGTime` `FunctionId`, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_id: Option<String>,
    /// Entry address (`0x...`) of the matched ELF function, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// DWARF `file:line` source location of the matched ELF function, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// TDG `wcet_kind` (`"certified"`, `"model"`, `"pending"`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcet_kind: Option<String>,
    /// Best-case execution time input from metrics JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bcet: Option<i64>,
    /// Worst-case execution time input from metrics JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcet: Option<i64>,
    /// Task activation period, if periodic.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub period: Option<i64>,
    /// Task relative deadline, if configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadline: Option<i64>,
    /// Whether this task was observed during state-space exploration.
    pub observed: bool,
    /// Upper bound on worst-case response time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcrt: Option<i64>,
    /// Lower bound on worst-case response time, if reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcrt_lb: Option<i64>,
    /// Best-case response time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bcrt: Option<i64>,
    /// Worst interference delay.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_interference: Option<i64>,
    /// Worst blocking delay.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_blocking: Option<i64>,
    /// Worst spin-wait delay.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_spin_wait: Option<i64>,
    /// Maximum preemption count.
    pub max_preemptions: u64,
    /// Deadline slack (`deadline - wcrt`), if a deadline is present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slack: Option<i64>,
    /// Whether this task missed its deadline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadline_missed: Option<bool>,
    /// Deadline verdict (`"meets"`, `"misses"`, `"unknown"`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    /// Response-time witness decomposition, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcrt_decomposition: Option<WcrtDecomposition>,
    /// Attributed worst-case trace steps.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub witness: Vec<WitnessStepAttribution>,
}

/// End-to-end `CFGTime` + `PrioritizedTPN` verification report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SystemVerificationReport {
    /// Whether `PrioritizedTPN` diagnostics and checks succeeded cleanly.
    pub ok: bool,
    /// Whether all tasks met their deadlines without deadlocks.
    pub schedulable: bool,
    /// Whether the state-space exploration was exact.
    pub exact: bool,
    /// Effective integer time unit (`"cycles"`, `"ns"`, `"us"`, `"ms"`).
    pub time_unit: String,
    /// Recovery cost passed to `ptpn analyze --recovery-cost`.
    pub recovery_cost: u64,
    /// Provenance of `recovery_cost`: `"crpd"`, `"cli"`, or `"none"`.
    pub recovery_cost_source: String,
    /// State-class count explored by `PrioritizedTPN`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub states: Option<u64>,
    /// Count of reachable deadlock states.
    pub deadlock_states: u64,
    /// Count of tasks with deadline misses.
    pub deadline_misses: u64,
    /// Per-task attributed timing and response-time results.
    pub tasks: Vec<AttributedTaskResult>,
    /// Raw diagnostic entries emitted by `PrioritizedTPN`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Value>,
}

#[derive(Clone, Debug, Default)]
struct TdgTaskMeta {
    id: String,
    wcet_symbol: Option<String>,
    wcet_kind: Option<String>,
    locks: Vec<String>,
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create() -> Result<Self, String> {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("cfgtime_ptpn_{}_{}", std::process::id(), seq));
        std::fs::create_dir_all(&dir).map_err(|error| {
            format!(
                "failed to create temporary verification directory {}: {error}",
                dir.display()
            )
        })?;
        Ok(Self { path: dir })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Locates the `PrioritizedTPN` `ptpn` executable from `--ptpn-bin`, `PTPN_BIN`,
/// or `PATH`.
///
/// # Errors
///
/// Returns an error if an explicit path does not exist or no `ptpn` binary can
/// be found in `PTPN_BIN` or `PATH`.
pub fn resolve_ptpn_binary(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(format!(
            "specified --ptpn-bin path does not exist or is not a file: {}",
            path.display()
        ));
    }

    if let Some(env_bin) = std::env::var_os("PTPN_BIN").filter(|value| !value.is_empty()) {
        let path = PathBuf::from(env_bin);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!(
            "PTPN_BIN does not point to an existing file: {}",
            path.display()
        ));
    }

    if let Some(path_env) = std::env::var_os("PATH") {
        let candidates = if cfg!(windows) {
            ["ptpn.exe", "ptpn"]
        } else {
            ["ptpn", "ptpn.exe"]
        };
        for dir in std::env::split_paths(&path_env) {
            for name in candidates {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(
        "could not locate PrioritizedTPN `ptpn` executable; pass --ptpn-bin <PATH> or set PTPN_BIN"
            .to_owned(),
    )
}

/// Runs `ptpn check` and `ptpn analyze` on `tdg_json`, then attributes the
/// resulting metrics and witness traces back to `program`.
///
/// # Errors
///
/// Returns an error if temporary files cannot be written, `ptpn check` rejects
/// the TDG model, `ptpn analyze` fails without producing metrics JSON, or any
/// JSON payload fails to parse.
pub fn verify_tdg_with_ptpn(
    tdg_json: &str,
    program: &ProgramCfg,
    options: &PtpnVerifyOptions,
    recovery_cost_source: &str,
) -> Result<SystemVerificationReport, String> {
    let temp = TempDirGuard::create()?;
    let tdg_path = temp.path.join("model.tdg.json");
    let metrics_path = temp.path.join("metrics.json");

    std::fs::write(&tdg_path, tdg_json.as_bytes()).map_err(|error| {
        format!(
            "failed to write temporary TDG model {}: {error}",
            tdg_path.display()
        )
    })?;

    let check_output = Command::new(&options.ptpn_bin)
        .arg("check")
        .arg("-f")
        .arg(&tdg_path)
        .arg("--diagnostics")
        .arg("json")
        .output()
        .map_err(|error| {
            format!(
                "failed to execute {} check: {error}",
                options.ptpn_bin.display()
            )
        })?;

    if !check_output.status.success() {
        let stdout = String::from_utf8_lossy(&check_output.stdout);
        let stderr = String::from_utf8_lossy(&check_output.stderr);
        let summary = summarize_ptpn_failure(&stdout, &stderr);
        return Err(format!(
            "`ptpn check` failed (exit {:?}): {summary}",
            check_output.status.code()
        ));
    }

    let mut cmd = Command::new(&options.ptpn_bin);
    cmd.arg("analyze")
        .arg("-f")
        .arg(&tdg_path)
        .arg("--export-metrics")
        .arg(&metrics_path)
        .arg("--diagnostics")
        .arg("json");
    if options.recovery_cost > 0 {
        cmd.arg("--recovery-cost")
            .arg(options.recovery_cost.to_string());
    }
    if let Some(max_states) = options.max_states {
        cmd.arg("--max-states").arg(max_states.to_string());
    }

    let analyze_output = cmd.output().map_err(|error| {
        format!(
            "failed to execute {} analyze: {error}",
            options.ptpn_bin.display()
        )
    })?;

    let stdout_str = String::from_utf8_lossy(&analyze_output.stdout).into_owned();
    let stderr_str = String::from_utf8_lossy(&analyze_output.stderr).into_owned();
    let diagnostics_json = if stdout_str.trim().is_empty() {
        None
    } else {
        Some(stdout_str.as_str())
    };

    if !metrics_path.is_file() {
        let summary = summarize_ptpn_failure(&stdout_str, &stderr_str);
        return Err(format!(
            "`ptpn analyze` exited ({:?}) without writing metrics JSON: {summary}",
            analyze_output.status.code()
        ));
    }

    let metrics_json = std::fs::read_to_string(&metrics_path).map_err(|error| {
        format!(
            "failed to read `ptpn analyze` metrics JSON {}: {error}",
            metrics_path.display()
        )
    })?;

    build_verification_report(
        tdg_json,
        &metrics_json,
        diagnostics_json,
        program,
        options.time_unit,
        options.recovery_cost,
        recovery_cost_source,
    )
}

fn summarize_ptpn_failure(stdout: &str, stderr: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(stdout)
        && let Some(diags) = value.get("diagnostics").and_then(Value::as_array)
        && !diags.is_empty()
    {
        let msgs: Vec<String> = diags
            .iter()
            .filter_map(|diag| {
                let code = diag.get("code").and_then(Value::as_str)?;
                let message = diag.get("message").and_then(Value::as_str)?;
                Some(format!("{code}: {message}"))
            })
            .collect();
        if !msgs.is_empty() {
            return msgs.join("; ");
        }
    }
    let stderr_trim = stderr.trim();
    if !stderr_trim.is_empty() {
        return stderr_trim.to_owned();
    }
    stdout.trim().to_owned()
}

/// Attributes `PrioritizedTPN` metrics and optional diagnostics JSON against a
/// TDG document and `CFGTime` [`ProgramCfg`].
///
/// # Errors
///
/// Returns an error if `tdg_json`, `metrics_json`, or non-empty
/// `diagnostics_json` fails JSON parsing.
#[allow(clippy::too_many_lines)]
pub fn build_verification_report(
    tdg_json: &str,
    metrics_json: &str,
    diagnostics_json: Option<&str>,
    program: &ProgramCfg,
    time_unit: TimeUnit,
    recovery_cost: u64,
    recovery_cost_source: &str,
) -> Result<SystemVerificationReport, String> {
    let tdg: Value =
        serde_json::from_str(tdg_json).map_err(|error| format!("invalid TDG JSON: {error}"))?;
    let metrics: Value = serde_json::from_str(metrics_json)
        .map_err(|error| format!("invalid metrics JSON: {error}"))?;
    let diag_env: Option<Value> = diagnostics_json
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| {
            serde_json::from_str(text).map_err(|error| format!("invalid diagnostics JSON: {error}"))
        })
        .transpose()?;

    let tdg_tasks = extract_tdg_tasks(&tdg);
    let mut function_by_task: BTreeMap<String, Option<&CfgFunction>> = BTreeMap::new();
    for (task_id, meta) in &tdg_tasks {
        let matched = match_function_for_task(meta, program);
        function_by_task.insert(task_id.clone(), matched);
    }

    let metrics_tasks = metrics
        .get("tasks")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);

    let mut attributed_tasks = Vec::with_capacity(metrics_tasks.len());
    for task_val in metrics_tasks {
        let task_id = task_val
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let meta = tdg_tasks.get(&task_id);
        let symbol = meta.and_then(|item| item.wcet_symbol.clone());
        let wcet_kind = meta.and_then(|item| item.wcet_kind.clone());
        let matched_fn = function_by_task
            .get(&task_id)
            .copied()
            .flatten()
            .or_else(|| find_function_by_name(&task_id, program));

        let wcrt_decomposition = task_val
            .get("wcrt_decomposition")
            .and_then(|value| serde_json::from_value::<WcrtDecomposition>(value.clone()).ok());

        let witness = build_witness_attribution(task_val, &tdg_tasks, &function_by_task, program);

        attributed_tasks.push(AttributedTaskResult {
            task_id,
            symbol,
            function_id: matched_fn.map(|func| func.id.as_str().to_owned()),
            address: matched_fn.map(|func| format!("0x{:x}", func.address)),
            source: matched_fn.and_then(format_function_source),
            wcet_kind,
            bcet: task_val.get("bcet").and_then(Value::as_i64),
            wcet: task_val.get("wcet").and_then(Value::as_i64),
            period: task_val.get("period").and_then(Value::as_i64),
            deadline: task_val.get("deadline").and_then(Value::as_i64),
            observed: task_val
                .get("observed")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            wcrt: task_val.get("wcrt").and_then(Value::as_i64),
            wcrt_lb: task_val.get("wcrt_lb").and_then(Value::as_i64),
            bcrt: task_val.get("bcrt").and_then(Value::as_i64),
            worst_interference: task_val.get("worst_interference").and_then(Value::as_i64),
            worst_blocking: task_val.get("worst_blocking").and_then(Value::as_i64),
            worst_spin_wait: task_val.get("worst_spin_wait").and_then(Value::as_i64),
            max_preemptions: task_val
                .get("max_preemptions")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            slack: task_val.get("slack").and_then(Value::as_i64),
            deadline_missed: task_val.get("deadline_missed").and_then(Value::as_bool),
            verdict: task_val
                .get("verdict")
                .and_then(Value::as_str)
                .map(str::to_owned),
            wcrt_decomposition,
            witness,
        });
    }

    let diag_analysis = diag_env
        .as_ref()
        .and_then(|env| env.get("result"))
        .and_then(|res| res.get("analysis"));

    let states = metrics.get("states").and_then(Value::as_u64).or_else(|| {
        diag_analysis
            .and_then(|analysis| analysis.get("states"))
            .and_then(Value::as_u64)
    });
    let deadlock_states = metrics
        .get("deadlock_states")
        .and_then(Value::as_array)
        .map(|items| u64::try_from(items.len()).unwrap_or(u64::MAX))
        .or_else(|| {
            diag_analysis
                .and_then(|analysis| analysis.get("deadlock_states"))
                .and_then(Value::as_u64)
        })
        .unwrap_or(0);
    let exact = metrics
        .get("exact")
        .and_then(Value::as_bool)
        .or_else(|| {
            diag_analysis
                .and_then(|analysis| analysis.get("exact"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false);
    let deadline_misses = u64::try_from(
        attributed_tasks
            .iter()
            .filter(|task| task.deadline_missed == Some(true))
            .count(),
    )
    .unwrap_or(u64::MAX);
    let schedulable = diag_analysis
        .and_then(|analysis| analysis.get("schedulable"))
        .and_then(Value::as_bool)
        .or_else(|| metrics.get("schedulable").and_then(Value::as_bool))
        .unwrap_or(deadlock_states == 0 && deadline_misses == 0);
    let diagnostics = diag_env
        .as_ref()
        .and_then(|env| env.get("diagnostics"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let ok = diag_env
        .as_ref()
        .and_then(|env| env.get("ok"))
        .and_then(Value::as_bool)
        .unwrap_or(schedulable && deadlock_states == 0);

    Ok(SystemVerificationReport {
        ok,
        schedulable,
        exact,
        time_unit: time_unit.as_str().to_owned(),
        recovery_cost,
        recovery_cost_source: recovery_cost_source.to_owned(),
        states,
        deadlock_states,
        deadline_misses,
        tasks: attributed_tasks,
        diagnostics,
    })
}

fn extract_tdg_tasks(tdg: &Value) -> BTreeMap<String, TdgTaskMeta> {
    let mut map = BTreeMap::new();
    let nodes = tdg
        .get("nodes")
        .and_then(Value::as_array)
        .or_else(|| tdg.get("tasks").and_then(Value::as_array));
    let Some(nodes) = nodes else {
        return map;
    };
    for node in nodes {
        let is_task = node
            .get("type")
            .and_then(Value::as_str)
            .is_none_or(|kind| kind == "task");
        if !is_task {
            continue;
        }
        let Some(id) = node.get("id").and_then(Value::as_str) else {
            continue;
        };
        let locks = node
            .get("locks")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        map.insert(
            id.to_owned(),
            TdgTaskMeta {
                id: id.to_owned(),
                wcet_symbol: node
                    .get("wcet_symbol")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                wcet_kind: node
                    .get("wcet_kind")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                locks,
            },
        );
    }
    map
}

fn match_function_for_task<'a>(
    meta: &TdgTaskMeta,
    program: &'a ProgramCfg,
) -> Option<&'a CfgFunction> {
    if let Some(symbol) = meta.wcet_symbol.as_deref()
        && let Some(matched) = find_function_by_name(symbol, program)
    {
        return Some(matched);
    }
    find_function_by_name(&meta.id, program)
}

fn find_function_by_name<'a>(query: &str, program: &'a ProgramCfg) -> Option<&'a CfgFunction> {
    if query.is_empty() {
        return None;
    }
    let normalized = normalize_crate_hashes(query);
    if let Some(func) = program.functions.iter().find(|func| {
        func.id.as_str() == query
            || func.primary_name == query
            || normalize_crate_hashes(&func.primary_name) == normalized
            || func
                .demangled_name
                .as_deref()
                .is_some_and(|name| name == query || normalize_crate_hashes(name) == normalized)
            || func
                .symbols
                .iter()
                .any(|sym| sym == query || normalize_crate_hashes(sym) == normalized)
    }) {
        return Some(func);
    }

    if let Some(root) = program.roots.iter().find(|root| {
        root.name
            .as_deref()
            .is_some_and(|name| sanitize_identifier(name) == query || name == query)
    }) && let Some(func) = program
        .functions
        .iter()
        .find(|func| func.id == root.function)
    {
        return Some(func);
    }

    program
        .functions
        .iter()
        .find(|func| sanitize_identifier(&func.primary_name) == query)
}

fn sanitize_identifier(name: &str) -> String {
    let sanitized: String = name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    sanitized.trim_matches('_').to_owned()
}

fn format_function_source(func: &CfgFunction) -> Option<String> {
    func.source.as_ref().map(|src| {
        if src.line > 0 {
            format!("{}:{}", src.file, src.line)
        } else {
            src.file.clone()
        }
    })
}

fn build_witness_attribution(
    task_val: &Value,
    tdg_tasks: &BTreeMap<String, TdgTaskMeta>,
    function_by_task: &BTreeMap<String, Option<&CfgFunction>>,
    program: &ProgramCfg,
) -> Vec<WitnessStepAttribution> {
    if let Some(trace) = task_val.get("worst_case_trace").and_then(Value::as_array) {
        return trace
            .iter()
            .filter_map(|step| {
                let transition = step.get("transition").and_then(Value::as_str)?;
                let duration = step.get("duration").and_then(Value::as_i64);
                Some(attribute_transition_step(
                    transition,
                    duration,
                    tdg_tasks,
                    function_by_task,
                    program,
                ))
            })
            .collect();
    }

    if let Some(path) = task_val.get("worst_case_path").and_then(Value::as_array) {
        return path
            .iter()
            .filter_map(|step| {
                let transition = step.as_str()?;
                Some(attribute_transition_step(
                    transition,
                    None,
                    tdg_tasks,
                    function_by_task,
                    program,
                ))
            })
            .collect();
    }

    Vec::new()
}

fn attribute_transition_step(
    transition: &str,
    duration: Option<i64>,
    tdg_tasks: &BTreeMap<String, TdgTaskMeta>,
    function_by_task: &BTreeMap<String, Option<&CfgFunction>>,
    program: &ProgramCfg,
) -> WitnessStepAttribution {
    let matched_task = match_task_in_transition(transition, tdg_tasks);
    let func = matched_task
        .as_deref()
        .and_then(|task_id| function_by_task.get(task_id).copied().flatten())
        .or_else(|| {
            matched_task
                .as_deref()
                .and_then(|task_id| find_function_by_name(task_id, program))
        });
    let lock = matched_task
        .as_deref()
        .and_then(|task_id| tdg_tasks.get(task_id))
        .and_then(|meta| {
            meta.locks
                .iter()
                .filter(|lock_name| transition.contains(lock_name.as_str()))
                .max_by_key(|lock_name| lock_name.len())
                .cloned()
        });

    WitnessStepAttribution {
        transition: transition.to_owned(),
        duration,
        task_id: matched_task,
        function_name: func.map(|f| f.primary_name.clone()),
        address: func.map(|f| format!("0x{:x}", f.address)),
        source: func.and_then(format_function_source),
        lock,
    }
}

fn match_task_in_transition(
    transition: &str,
    tdg_tasks: &BTreeMap<String, TdgTaskMeta>,
) -> Option<String> {
    // Prefer exact `T_<task_id>_...` or `<task_id>_...` prefix matches, picking
    // the longest identifier to avoid short task IDs shadowing longer prefixes.
    let prefixed = tdg_tasks
        .keys()
        .filter(|id| {
            let t_pref = format!("T_{id}_");
            let plain_pref = format!("{id}_");
            transition.starts_with(&t_pref)
                || transition.starts_with(&plain_pref)
                || transition == id.as_str()
        })
        .max_by_key(|id| id.len());
    if let Some(id) = prefixed {
        return Some(id.clone());
    }

    tdg_tasks
        .keys()
        .filter(|id| transition.contains(id.as_str()))
        .max_by_key(|id| id.len())
        .cloned()
}

/// Renders [`SystemVerificationReport`] as pretty-printed JSON.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn render_json(report: &SystemVerificationReport) -> Result<String, String> {
    serde_json::to_string_pretty(report).map_err(|error| error.to_string())
}

/// Renders [`SystemVerificationReport`] as a concise human-readable report.
#[must_use]
pub fn render_text(report: &SystemVerificationReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== cfgtime + PrioritizedTPN System Verification ===");
    let _ = writeln!(out, "ok: {}", report.ok);
    let _ = writeln!(out, "schedulable: {}", report.schedulable);
    let _ = writeln!(out, "exact: {}", report.exact);
    let _ = writeln!(out, "time_unit: {}", report.time_unit);
    let _ = writeln!(
        out,
        "recovery_cost: {} {} (source: {})",
        report.recovery_cost, report.time_unit, report.recovery_cost_source
    );
    if let Some(states) = report.states {
        let _ = writeln!(out, "states: {states}");
    }
    let _ = writeln!(
        out,
        "deadlock_states: {}, deadline_misses: {}",
        report.deadlock_states, report.deadline_misses
    );

    if !report.tasks.is_empty() {
        let _ = writeln!(out, "\n-- Tasks --");
        for task in &report.tasks {
            let fn_loc = match (&task.function_id, &task.address, &task.source) {
                (Some(fid), Some(addr), Some(src)) => format!("{fid} @ {addr} ({src})"),
                (Some(fid), Some(addr), None) => format!("{fid} @ {addr}"),
                _ => task
                    .symbol
                    .clone()
                    .unwrap_or_else(|| "(unmapped)".to_owned()),
            };
            let _ = writeln!(
                out,
                "* {} [{}] -> {} (kind={})",
                task.task_id,
                task.verdict.as_deref().unwrap_or("unassessed"),
                fn_loc,
                task.wcet_kind.as_deref().unwrap_or("unknown")
            );
            let _ = writeln!(
                out,
                "    bcet={:?}, wcet={:?}, wcrt={:?}, bcrt={:?}, slack={:?}, preemptions={}",
                task.bcet, task.wcet, task.wcrt, task.bcrt, task.slack, task.max_preemptions
            );
            if let Some(dec) = &task.wcrt_decomposition
                && dec.available
            {
                let _ = writeln!(
                    out,
                    "    decomposition: total={}, service={}, interrupt={}, recovery={}, lock={}, spin={}, resumptions={}",
                    dec.total_response,
                    dec.service_time,
                    dec.interruption_time,
                    dec.recovery_time,
                    dec.lock_wait,
                    dec.spin_wait,
                    dec.true_resumptions
                );
            }
            if !task.witness.is_empty() {
                let _ = writeln!(out, "    witness ({} step(s)):", task.witness.len());
                for step in task.witness.iter().take(12) {
                    let dur = step
                        .duration
                        .map_or_else(String::new, |d| format!(" (+{d})"));
                    let src = step
                        .source
                        .as_deref()
                        .map_or_else(String::new, |s| format!(" @ {s}"));
                    let lock = step
                        .lock
                        .as_deref()
                        .map_or_else(String::new, |l| format!(" [lock={l}]"));
                    let _ = writeln!(out, "      - {}{dur}{src}{lock}", step.transition);
                }
                if task.witness.len() > 12 {
                    let _ = writeln!(
                        out,
                        "      ... {} more witness step(s)",
                        task.witness.len() - 12
                    );
                }
            }
        }
    }

    if !report.diagnostics.is_empty() {
        let _ = writeln!(out, "\n-- PrioritizedTPN Diagnostics --");
        for diag in &report.diagnostics {
            let code = diag.get("code").and_then(Value::as_str).unwrap_or("?");
            let sev = diag.get("severity").and_then(Value::as_str).unwrap_or("?");
            let msg = diag.get("message").and_then(Value::as_str).unwrap_or("");
            let _ = writeln!(out, "  [{sev}] {code}: {msg}");
        }
    }

    out
}
