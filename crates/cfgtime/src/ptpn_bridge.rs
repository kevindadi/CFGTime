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

/// Actionable scheduling or code-refactoring advisory derived from a verification
/// counterexample / witness decomposition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VerificationAdvisory {
    /// Target task identifier.
    pub task_id: String,
    /// Bottleneck category (`"queueing-or-cooperative-blocking"`,
    /// `"preemption-crpd"`, `"lock-contention"`, `"spin-contention"`,
    /// `"execution-wcet"`).
    pub category: String,
    /// Severity level (`"critical"` or `"warning"`).
    pub severity: String,
    /// Quantified bottleneck observation.
    pub summary: String,
    /// Concrete remediation guidance.
    pub recommendation: String,
    /// DWARF `file:line` source location associated with the task, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Optimization objective passed to `ptpn allocate --objective`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationObjective {
    /// Minimize worst-case response time across all tasks.
    MaxWcrt,
    /// Minimize peak single-core CPU utilization.
    MaxUtilization,
    /// Minimize peak single-core load.
    MaxLoad,
}

impl AllocationObjective {
    /// Returns the CLI / JSON name expected by `PrioritizedTPN`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxWcrt => "max-wcrt",
            Self::MaxUtilization => "max-utilization",
            Self::MaxLoad => "max-load",
        }
    }
}

/// Options passed to `plan_tdg_with_ptpn`.
#[derive(Clone, Debug)]
pub struct PtpnPlanOptions {
    /// Path to the `PrioritizedTPN` `ptpn` CLI executable.
    pub ptpn_bin: PathBuf,
    /// Pareto search objective.
    pub objective: AllocationObjective,
    /// Optional evaluation cap passed via `--max-candidates`.
    pub max_candidates: Option<usize>,
    /// Require all tasks to carry `"wcet_kind": "certified"`.
    pub require_certified_wcet: bool,
    /// Optional core-count override applied cleanly to TDG before `allocate`.
    pub num_cpus: Option<u32>,
    /// Integer time unit matching the TDG document.
    pub time_unit: TimeUnit,
}

/// One task-to-core assignment annotated with `CFGTime` ELF & DWARF metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AttributedCoreAssignment {
    /// TDG task identifier.
    pub task_id: String,
    /// Assigned CPU core index.
    pub core: u32,
    /// Matched `CFGTime` `FunctionId`, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_id: Option<String>,
    /// Entry address (`0x...`) of the matched ELF function, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// DWARF `file:line` source location of the matched ELF function, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// TDG `wcet_kind` provenance (`"certified"`, `"model"`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcet_kind: Option<String>,
}

/// One evaluated Pareto or best allocation candidate from `ptpn allocate`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AllocationCandidateView {
    /// Per-task core assignment.
    pub assignment: Vec<AttributedCoreAssignment>,
    /// Whether this candidate is schedulable without deadlocks or misses.
    pub feasible: bool,
    /// Whether `PrioritizedTPN` reachability was exact for this candidate.
    pub analysis_exact: bool,
    /// Maximum worst-case response time across tasks (`None` if unbounded).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_wcrt: Option<i64>,
    /// Maximum single-core utilization ratio across cores.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_utilization: Option<f64>,
    /// Maximum core load metric across cores.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_core_load: Option<f64>,
    /// Explored state-class count.
    pub states: u64,
    /// Deadlock state count.
    pub deadlock_states: u64,
    /// Deadline miss count.
    pub deadline_misses: u64,
}

/// End-to-end `CFGTime` + `PrioritizedTPN allocate` multi-core Pareto planning report.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SystemPlanReport {
    /// Whether `ptpn check` and `ptpn allocate` completed cleanly.
    pub ok: bool,
    /// Whether a feasible core allocation was found.
    pub feasible: bool,
    /// Whether all TDG tasks carry `"wcet_kind": "certified"`.
    pub all_certified: bool,
    /// Allocation search objective (`"max-wcrt"`, `"max-utilization"`, `"max-load"`).
    pub objective: String,
    /// Search strategy reported by `PrioritizedTPN` (`"exhaustive"` / `"heuristic"`).
    pub strategy: String,
    /// Whether the search space was completely explored without truncation.
    pub complete: bool,
    /// Number of candidate allocations evaluated.
    pub evaluated: u64,
    /// Number of feasible candidate allocations found.
    pub feasible_count: u64,
    /// CPU core count configured in the TDG (`configuration.num_cpus`).
    pub num_cpus: u32,
    /// Effective integer time unit (`"cycles"`, `"ns"`, `"us"`, `"ms"`).
    pub time_unit: String,
    /// Search termination / infeasibility explanation reported by `ptpn allocate`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Best feasible candidate selected for `objective`, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best: Option<AllocationCandidateView>,
    /// Non-dominated Pareto frontier candidates.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pareto: Vec<AllocationCandidateView>,
    /// Raw diagnostic entries emitted by `PrioritizedTPN`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Value>,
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
    /// Actionable bottleneck advisories synthesized from `wcrt_decomposition`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub advisories: Vec<VerificationAdvisory>,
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
    let advisories = synthesize_advisories(&attributed_tasks);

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
        advisories,
        diagnostics,
    })
}

fn synthesize_advisories(tasks: &[AttributedTaskResult]) -> Vec<VerificationAdvisory> {
    let mut advisories = Vec::new();
    for task in tasks {
        let missed = task.deadline_missed == Some(true);
        let severity = if missed { "critical" } else { "warning" };
        let Some(dec) = &task.wcrt_decomposition else {
            continue;
        };
        if !dec.available {
            continue;
        }
        let mut emitted_for_task = false;
        if dec.initial_queue > 0 && (missed || dec.initial_queue >= dec.service_time) {
            emitted_for_task = true;
            advisories.push(VerificationAdvisory {
                task_id: task.task_id.clone(),
                category: "queueing-or-cooperative-blocking".to_owned(),
                severity: severity.to_owned(),
                summary: format!(
                    "initial_queue delay is {} out of total_response {}",
                    dec.initial_queue, dec.total_response
                ),
                recommendation: "Promote this task to a higher-priority InterruptExecutor / preemptive core or insert `embassy_futures::yield_now().await` in long blocking poll steps."
                    .to_owned(),
                source: task.source.clone(),
            });
        }
        if dec.recovery_time > 0
            && (dec.recovery_time.saturating_mul(4) >= dec.total_response || missed)
        {
            emitted_for_task = true;
            advisories.push(VerificationAdvisory {
                task_id: task.task_id.clone(),
                category: "preemption-crpd".to_owned(),
                severity: severity.to_owned(),
                summary: format!(
                    "CRPD cache recovery overhead adds {} ({} preemption resumption(s))",
                    dec.recovery_time, dec.true_resumptions
                ),
                recommendation: "Reduce cross-task cache eviction by co-locating or isolating preempting ISRs across cores via `--plan-system` or adjusting task priorities."
                    .to_owned(),
                source: task.source.clone(),
            });
        }
        if dec.spin_wait > 0 {
            emitted_for_task = true;
            let lock_note = first_lock_label(&task.witness);
            advisories.push(VerificationAdvisory {
                task_id: task.task_id.clone(),
                category: "spin-contention".to_owned(),
                severity: severity.to_owned(),
                summary: format!("spin_wait busy-waiting adds {}{lock_note}", dec.spin_wait),
                recommendation: "Shorten cross-core spin::Mutex critical sections or co-allocate contending tasks onto the same core using `--plan-system`."
                    .to_owned(),
                source: task.source.clone(),
            });
        }
        if dec.lock_wait > 0 {
            emitted_for_task = true;
            let lock_note = first_lock_label(&task.witness);
            advisories.push(VerificationAdvisory {
                task_id: task.task_id.clone(),
                category: "lock-contention".to_owned(),
                severity: severity.to_owned(),
                summary: format!("blocking lock_wait adds {}{lock_note}", dec.lock_wait),
                recommendation: "Consider SRP/PCP ceiling tuning or trimming the critical-section duration holding the shared mutex."
                    .to_owned(),
                source: task.source.clone(),
            });
        }
        if missed && !emitted_for_task {
            let category = if dec.interruption_time > dec.service_time {
                "preemption-crpd"
            } else {
                "execution-wcet"
            };
            advisories.push(VerificationAdvisory {
                task_id: task.task_id.clone(),
                category: category.to_owned(),
                severity: "critical".to_owned(),
                summary: format!(
                    "task missed deadline {} with wcrt {:?} (service={}, interrupt={})",
                    task.deadline.unwrap_or_default(),
                    task.wcrt,
                    dec.service_time,
                    dec.interruption_time
                ),
                recommendation: "Optimize hot basic blocks on the WCET path or redistribute workload across cores via `--plan-system`."
                    .to_owned(),
                source: task.source.clone(),
            });
        }
    }
    advisories
}

fn first_lock_label(witness: &[WitnessStepAttribution]) -> String {
    witness
        .iter()
        .find_map(|step| step.lock.as_deref())
        .map_or_else(String::new, |lock| format!(" on lock `{lock}`"))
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
        render_attributed_tasks(&mut out, &report.tasks);
    }

    if !report.advisories.is_empty() {
        let _ = writeln!(out, "\n-- Advisories --");
        for advisory in &report.advisories {
            let src = advisory
                .source
                .as_deref()
                .map_or_else(String::new, |s| format!(" @ {s}"));
            let _ = writeln!(
                out,
                "  [{}] {} ({}){src}: {} -> {}",
                advisory.severity,
                advisory.task_id,
                advisory.category,
                advisory.summary,
                advisory.recommendation
            );
        }
    }

    render_ptpn_diagnostics(&mut out, &report.diagnostics);
    out
}

fn render_attributed_tasks(out: &mut String, tasks: &[AttributedTaskResult]) {
    let _ = writeln!(out, "\n-- Tasks --");
    for task in tasks {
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

fn render_ptpn_diagnostics(out: &mut String, diagnostics: &[Value]) {
    if diagnostics.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n-- PrioritizedTPN Diagnostics --");
    for diag in diagnostics {
        let code = diag.get("code").and_then(Value::as_str).unwrap_or("?");
        let sev = diag.get("severity").and_then(Value::as_str).unwrap_or("?");
        let msg = diag.get("message").and_then(Value::as_str).unwrap_or("");
        let _ = writeln!(out, "  [{sev}] {code}: {msg}");
    }
}

/// Overrides `configuration.num_cpus` and expands task `allowed_cores` domains
/// so `ptpn allocate` can search across `0..num_cpus`.
///
/// # Errors
///
/// Returns an error if `num_cpus == 0` or `tdg_json` fails JSON parsing.
pub fn apply_num_cpus_to_tdg(tdg_json: &str, num_cpus: u32) -> Result<String, String> {
    if num_cpus == 0 {
        return Err("--num-cpus must be at least 1".to_owned());
    }
    let mut doc: Value = serde_json::from_str(tdg_json)
        .map_err(|error| format!("invalid TDG JSON while setting num_cpus: {error}"))?;
    let all_cores: Vec<Value> = (0..num_cpus).map(Value::from).collect();

    if let Some(root_obj) = doc.as_object_mut() {
        let config = root_obj
            .entry("configuration")
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        if let Some(cfg_obj) = config.as_object_mut() {
            cfg_obj.insert("num_cpus".to_owned(), Value::from(num_cpus));
        }

        let nodes_val = if root_obj.contains_key("nodes") {
            root_obj.get_mut("nodes")
        } else {
            root_obj.get_mut("tasks")
        };
        if let Some(Value::Array(nodes)) = nodes_val {
            for node in nodes {
                let Some(obj) = node.as_object_mut() else {
                    continue;
                };
                let is_task = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .is_none_or(|kind| kind == "task");
                if !is_task {
                    continue;
                }
                let current_core = obj.get("core").and_then(Value::as_u64).unwrap_or(0);
                if current_core >= u64::from(num_cpus) {
                    obj.insert("core".to_owned(), Value::from(0_u32));
                }
                let valid_existing_allowed = obj
                    .get("allowed_cores")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        !arr.is_empty()
                            && arr
                                .iter()
                                .all(|v| v.as_u64().is_some_and(|c| c < u64::from(num_cpus)))
                    });
                if !valid_existing_allowed {
                    obj.insert("allowed_cores".to_owned(), Value::Array(all_cores.clone()));
                } else if let Some(allowed) = obj.get("allowed_cores").and_then(Value::as_array)
                    && !allowed
                        .iter()
                        .any(|v| v.as_u64() == Some(current_core.min(u64::from(num_cpus) - 1)))
                    && let Some(first_allowed) = allowed.first().cloned()
                {
                    obj.insert("core".to_owned(), first_allowed);
                }
            }
        }
    }

    serde_json::to_string_pretty(&doc).map_err(|error| error.to_string())
}

/// Runs `ptpn check` and `ptpn allocate` on `tdg_json`, then attributes the
/// resulting Pareto core assignments back to `program`.
///
/// # Errors
///
/// Returns an error if temporary files cannot be written, `ptpn check` rejects
/// the TDG model, `ptpn allocate` fails without writing an allocation report,
/// or JSON parsing fails.
pub fn plan_tdg_with_ptpn(
    tdg_json: &str,
    program: &ProgramCfg,
    options: &PtpnPlanOptions,
) -> Result<SystemPlanReport, String> {
    let effective_tdg = if let Some(num_cpus) = options.num_cpus {
        apply_num_cpus_to_tdg(tdg_json, num_cpus)?
    } else {
        tdg_json.to_owned()
    };

    let temp = TempDirGuard::create()?;
    let tdg_path = temp.path.join("model.tdg.json");
    let alloc_path = temp.path.join("allocation.json");

    std::fs::write(&tdg_path, effective_tdg.as_bytes()).map_err(|error| {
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
    cmd.arg("allocate")
        .arg("-f")
        .arg(&tdg_path)
        .arg("-o")
        .arg(&alloc_path)
        .arg("--objective")
        .arg(options.objective.as_str())
        .arg("--diagnostics")
        .arg("json");
    if let Some(max_candidates) = options.max_candidates {
        cmd.arg("--max-candidates").arg(max_candidates.to_string());
    }
    if options.require_certified_wcet {
        cmd.arg("--require-certified-wcet");
    }

    let alloc_output = cmd.output().map_err(|error| {
        format!(
            "failed to execute {} allocate: {error}",
            options.ptpn_bin.display()
        )
    })?;

    let stdout_str = String::from_utf8_lossy(&alloc_output.stdout).into_owned();
    let stderr_str = String::from_utf8_lossy(&alloc_output.stderr).into_owned();
    let diagnostics_json = if stdout_str.trim().is_empty() {
        None
    } else {
        Some(stdout_str.as_str())
    };

    if !alloc_path.is_file() {
        let summary = summarize_ptpn_failure(&stdout_str, &stderr_str);
        return Err(format!(
            "`ptpn allocate` exited ({:?}) without writing allocation report JSON: {summary}",
            alloc_output.status.code()
        ));
    }

    let allocation_json = std::fs::read_to_string(&alloc_path).map_err(|error| {
        format!(
            "failed to read `ptpn allocate` JSON {}: {error}",
            alloc_path.display()
        )
    })?;

    build_plan_report(
        &effective_tdg,
        &allocation_json,
        diagnostics_json,
        program,
        options.time_unit,
    )
}

/// Attributes a `PrioritizedTPN` `allocate` JSON report against `tdg_json` and
/// `CFGTime` [`ProgramCfg`].
///
/// # Errors
///
/// Returns an error if `tdg_json`, `allocation_json`, or non-empty
/// `diagnostics_json` fails JSON parsing.
pub fn build_plan_report(
    tdg_json: &str,
    allocation_json: &str,
    diagnostics_json: Option<&str>,
    program: &ProgramCfg,
    time_unit: TimeUnit,
) -> Result<SystemPlanReport, String> {
    let tdg: Value =
        serde_json::from_str(tdg_json).map_err(|error| format!("invalid TDG JSON: {error}"))?;
    let alloc: Value = serde_json::from_str(allocation_json)
        .map_err(|error| format!("invalid allocation JSON: {error}"))?;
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
        function_by_task.insert(task_id.clone(), match_function_for_task(meta, program));
    }

    let search = alloc.get("search");
    let objective = search
        .and_then(|s| s.get("objective"))
        .and_then(Value::as_str)
        .unwrap_or("max-wcrt")
        .to_owned();
    let strategy = search
        .and_then(|s| s.get("strategy"))
        .and_then(Value::as_str)
        .unwrap_or("exhaustive")
        .to_owned();
    let complete = search
        .and_then(|s| s.get("complete"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let evaluated = search
        .and_then(|s| s.get("evaluated"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let feasible_count = search
        .and_then(|s| s.get("feasible_count"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reason = search
        .and_then(|s| s.get("reason"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let all_certified = alloc
        .get("timing_model")
        .and_then(|t| t.get("all_certified"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let num_cpus = tdg
        .get("configuration")
        .and_then(|c| c.get("num_cpus"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(1);

    let best = alloc
        .get("best")
        .filter(|v| !v.is_null())
        .map(|v| parse_candidate_view(v, &tdg_tasks, &function_by_task, program));
    let pareto = alloc
        .get("pareto")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |items| {
            items
                .iter()
                .map(|v| parse_candidate_view(v, &tdg_tasks, &function_by_task, program))
                .collect()
        });

    let feasible = best.as_ref().is_some_and(|candidate| candidate.feasible);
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
        .unwrap_or(feasible);

    Ok(SystemPlanReport {
        ok,
        feasible,
        all_certified,
        objective,
        strategy,
        complete,
        evaluated,
        feasible_count,
        num_cpus,
        time_unit: time_unit.as_str().to_owned(),
        reason,
        best,
        pareto,
        diagnostics,
    })
}

fn parse_candidate_view(
    val: &Value,
    tdg_tasks: &BTreeMap<String, TdgTaskMeta>,
    function_by_task: &BTreeMap<String, Option<&CfgFunction>>,
    program: &ProgramCfg,
) -> AllocationCandidateView {
    let assignment =
        val.get("assignment")
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |items| {
                items
                    .iter()
                    .filter_map(|item| {
                        let task_id = item.get("task").and_then(Value::as_str)?.to_owned();
                        let core = item
                            .get("core")
                            .and_then(Value::as_u64)
                            .and_then(|c| u32::try_from(c).ok())?;
                        let meta = tdg_tasks.get(&task_id);
                        let func = function_by_task
                            .get(&task_id)
                            .copied()
                            .flatten()
                            .or_else(|| find_function_by_name(&task_id, program));
                        Some(AttributedCoreAssignment {
                            task_id,
                            core,
                            function_id: func.map(|f| f.id.as_str().to_owned()),
                            address: func.map(|f| format!("0x{:x}", f.address)),
                            source: func.and_then(format_function_source),
                            wcet_kind: meta.and_then(|m| m.wcet_kind.clone()),
                        })
                    })
                    .collect()
            });

    AllocationCandidateView {
        assignment,
        feasible: val
            .get("feasible")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        analysis_exact: val
            .get("analysis_exact")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        max_wcrt: val.get("max_wcrt").and_then(Value::as_i64),
        max_utilization: val.get("max_utilization").and_then(Value::as_f64),
        max_core_load: val.get("max_core_load").and_then(Value::as_f64),
        states: val.get("states").and_then(Value::as_u64).unwrap_or(0),
        deadlock_states: val
            .get("deadlock_states")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        deadline_misses: val
            .get("deadline_misses")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

/// Renders [`SystemPlanReport`] as pretty-printed JSON.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn render_plan_json(report: &SystemPlanReport) -> Result<String, String> {
    serde_json::to_string_pretty(report).map_err(|error| error.to_string())
}

/// Renders [`SystemPlanReport`] as a concise human-readable multi-core mapping
/// report.
#[must_use]
pub fn render_plan_text(report: &SystemPlanReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== cfgtime + PrioritizedTPN Multi-Core Plan ===");
    let _ = writeln!(out, "ok: {}", report.ok);
    let _ = writeln!(out, "feasible: {}", report.feasible);
    let _ = writeln!(out, "all_certified: {}", report.all_certified);
    let _ = writeln!(
        out,
        "objective: {}, strategy: {} (complete={}), evaluated: {}, feasible: {}, num_cpus: {}, time_unit: {}",
        report.objective,
        report.strategy,
        report.complete,
        report.evaluated,
        report.feasible_count,
        report.num_cpus,
        report.time_unit
    );
    if let Some(reason) = &report.reason {
        let _ = writeln!(out, "reason: {reason}");
    }

    if let Some(best) = &report.best {
        let _ = writeln!(
            out,
            "\n-- Best Allocation (max_wcrt={:?} {}, max_util={:?}, states={}) --",
            best.max_wcrt, report.time_unit, best.max_utilization, best.states
        );
        for item in &best.assignment {
            let fn_loc = match (&item.function_id, &item.address, &item.source) {
                (Some(fid), Some(addr), Some(src)) => format!("{fid} @ {addr} ({src})"),
                (Some(fid), Some(addr), None) => format!("{fid} @ {addr}"),
                _ => "(unmapped)".to_owned(),
            };
            let _ = writeln!(
                out,
                "  * {} -> core {}  [{} | kind={}]",
                item.task_id,
                item.core,
                fn_loc,
                item.wcet_kind.as_deref().unwrap_or("unknown")
            );
        }
    }

    if !report.pareto.is_empty() {
        let _ = writeln!(
            out,
            "\n-- Pareto Frontier ({} candidate(s)) --",
            report.pareto.len()
        );
        for (idx, cand) in report.pareto.iter().enumerate() {
            let mapping: Vec<String> = cand
                .assignment
                .iter()
                .map(|a| format!("{}=c{}", a.task_id, a.core))
                .collect();
            let _ = writeln!(
                out,
                "  #{}: [{}] max_wcrt={:?}, max_util={:?}, feasible={}",
                idx + 1,
                mapping.join(", "),
                cand.max_wcrt,
                cand.max_utilization,
                cand.feasible
            );
        }
    }

    render_ptpn_diagnostics(&mut out, &report.diagnostics);

    out
}
