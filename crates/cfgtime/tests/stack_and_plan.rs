//! Integration tests for M1.3 worst-case call-stack depth (`stack_usage`),
//! scheduling bottleneck advisories, and M4.2 multi-core Pareto planning
//! (`--plan-system` via `PrioritizedTPN allocate`).

mod support;

use std::path::{Path, PathBuf};
use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgWcetStatus, FunctionCfg, ProgramCfg};
use cfgtime::loader;
use cfgtime::ptpn_bridge::{
    build_plan_report, build_verification_report, render_plan_json, render_plan_text, render_text,
};
use cfgtime::tdg::TimeUnit;
use cfgtime_schema::{FunctionId, FunctionKind, Language, SourceLoc};
use serde_json::Value;
use support::TargetTriple;

#[test]
fn computes_bounded_call_stack_depth_across_riscv64_aarch64_and_x86_64() {
    for target in [
        TargetTriple::Riscv64,
        TargetTriple::Aarch64,
        TargetTriple::X86_64,
    ] {
        let dir = support::temp_dir(&format!("stack-usage-{}", target.arch_name()));
        let source = format!(
            r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn helper_leaf(seed: u64) -> u64 {{
    let mut local_arr = [seed; 8];
    local_arr[0] = local_arr[0].wrapping_add(11);
    black_box(&mut local_arr);
    local_arr[0].wrapping_add(local_arr[7])
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {{
    let mut outer_arr = [1_u64; 6];
    outer_arr[2] = helper_leaf(black_box(outer_arr[0]));
    black_box(&mut outer_arr);
    outer_arr[2]
}}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
            target.startup_asm()
        );

        let elf = support::compile_no_std_elf(&dir, "stack_depth", target, &source, "1", true, &[]);
        let image = loader::load(&elf).expect("load compiled ELF");
        let analysis = analyze_with_cfg(&image, &AnalysisOptions::default())
            .expect("analysis with stack_usage must succeed");

        let stack = analysis
            .cfg
            .stack_usage
            .as_ref()
            .expect("stack_usage summary expected");
        let helper = stack
            .functions
            .iter()
            .find(|f| f.name == "helper_leaf")
            .expect("helper_leaf stack entry");
        let main_fn = stack
            .functions
            .iter()
            .find(|f| f.name == "main")
            .expect("main stack entry");

        assert_eq!(
            helper.status,
            CfgWcetStatus::Bounded,
            "{}: expected helper_leaf Bounded stack, got {:?}",
            target.arch_name(),
            helper
        );
        assert_eq!(
            main_fn.status,
            CfgWcetStatus::Bounded,
            "{}: expected main Bounded stack, got {:?}",
            target.arch_name(),
            main_fn
        );
        assert!(
            helper.local_bytes >= 64,
            "{}: expected helper_leaf local_bytes >= 64 (8xu64), got {}",
            target.arch_name(),
            helper.local_bytes
        );
        let main_wc = main_fn.worst_case_bytes.expect("main worst_case_bytes");
        let helper_wc = helper.worst_case_bytes.expect("helper worst_case_bytes");
        assert!(
            main_wc > helper_wc,
            "{}: expected main inclusive stack ({main_wc}) > helper_leaf ({helper_wc})",
            target.arch_name()
        );
        assert!(
            main_fn.call_chain.contains(&"main".to_owned())
                && main_fn.call_chain.contains(&"helper_leaf".to_owned()),
            "{}: expected main -> helper_leaf call_chain, got {:?}",
            target.arch_name(),
            main_fn.call_chain
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn detects_recursive_stack_usage_as_unbounded() {
    let dir = support::temp_dir("stack-usage-recursive");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn factorial(n: u64) -> u64 {{
    if black_box(n) <= 1 {{
        return 1;
    }}
    let acc = [n; 4];
    black_box(acc[0]).wrapping_mul(factorial(n - 1))
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {{
    factorial(black_box(4))
}}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        TargetTriple::Riscv64.startup_asm()
    );

    let elf = support::compile_no_std_elf(
        &dir,
        "stack_recursive",
        TargetTriple::Riscv64,
        &source,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load compiled ELF");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("recursive analysis runs");

    let stack = analysis
        .cfg
        .stack_usage
        .as_ref()
        .expect("stack_usage expected");
    assert_eq!(stack.status, CfgWcetStatus::Unbounded);
    let fact = stack
        .functions
        .iter()
        .find(|f| f.name == "factorial")
        .expect("factorial entry");
    assert_eq!(fact.status, CfgWcetStatus::Unbounded);
    assert_eq!(fact.worst_case_bytes, None);
    assert!(
        fact.reason
            .as_deref()
            .is_some_and(|r| r.contains("recursive")),
        "expected recursive reason, got {:?}",
        fact.reason
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn ptpn_bridge_plan_report_and_bottleneck_advisories() {
    let program = ProgramCfg::new(vec![
        cfgtime::cfg::CfgFunction {
            id: FunctionId::new("fn:motor_ctrl"),
            primary_name: "app::motor_ctrl".to_owned(),
            demangled_name: None,
            symbols: vec!["motor_ctrl".to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: 0x2000_2000,
            size: 64,
            section: ".text".to_owned(),
            source: Some(SourceLoc {
                file: "src/motor.rs".to_owned(),
                line: 88,
                column: Some(1),
            }),
            inline_frames: Vec::new(),
            noreturn: None,
            cfg: FunctionCfg::default(),
            wcet: None,
        },
        cfgtime::cfg::CfgFunction {
            id: FunctionId::new("fn:telemetry_tx"),
            primary_name: "app::telemetry_tx".to_owned(),
            demangled_name: None,
            symbols: vec!["telemetry_tx".to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: 0x2000_2200,
            size: 48,
            section: ".text".to_owned(),
            source: Some(SourceLoc {
                file: "src/telemetry.rs".to_owned(),
                line: 29,
                column: Some(1),
            }),
            inline_frames: Vec::new(),
            noreturn: None,
            cfg: FunctionCfg::default(),
            wcet: None,
        },
    ]);

    let tdg_json = r#"{
  "configuration": { "num_cpus": 2 },
  "nodes": [
    {
      "id": "motor_ctrl",
      "type": "task",
      "wcet_symbol": "app::motor_ctrl",
      "wcet_kind": "certified",
      "locks": ["can_bus"]
    },
    {
      "id": "telemetry_tx",
      "type": "task",
      "wcet_symbol": "app::telemetry_tx",
      "wcet_kind": "certified"
    }
  ]
}"#;

    let alloc_json = r#"{
  "search": {
    "strategy": "exhaustive",
    "complete": true,
    "domain_size": 4,
    "evaluated": 4,
    "feasible_count": 2,
    "truncated": false,
    "pareto_truncated": false,
    "utilization_complete": true,
    "objective": "max-wcrt",
    "task_count": 2,
    "reason": ""
  },
  "timing_model": {
    "all_certified": true,
    "kinds": [
      { "task": "motor_ctrl", "kind": "certified" },
      { "task": "telemetry_tx", "kind": "certified" }
    ]
  },
  "assignment": [
    { "task": "motor_ctrl", "core": 0 },
    { "task": "telemetry_tx", "core": 1 }
  ],
  "best": {
    "assignment": [
      { "task": "motor_ctrl", "core": 0 },
      { "task": "telemetry_tx", "core": 1 }
    ],
    "feasible": true,
    "analysis_exact": true,
    "utilization_complete": true,
    "max_wcrt_infinite": false,
    "max_wcrt": 420,
    "max_utilization": 0.35,
    "max_core_load": 0.35,
    "states": 18,
    "deadlock_states": 0,
    "deadline_misses": 0
  },
  "pareto": [
    {
      "assignment": [
        { "task": "motor_ctrl", "core": 0 },
        { "task": "telemetry_tx", "core": 1 }
      ],
      "feasible": true,
      "analysis_exact": true,
      "utilization_complete": true,
      "max_wcrt_infinite": false,
      "max_wcrt": 420,
      "max_utilization": 0.35,
      "max_core_load": 0.35,
      "states": 18,
      "deadlock_states": 0,
      "deadline_misses": 0
    }
  ]
}"#;

    let plan =
        build_plan_report(tdg_json, alloc_json, None, &program, TimeUnit::Ns).expect("plan report");
    assert!(plan.feasible);
    assert!(plan.all_certified);
    assert_eq!(plan.num_cpus, 2);
    assert_eq!(plan.objective, "max-wcrt");
    let best = plan.best.as_ref().expect("best allocation");
    assert_eq!(best.max_wcrt, Some(420));
    assert_eq!(best.assignment[0].task_id, "motor_ctrl");
    assert_eq!(best.assignment[0].core, 0);
    assert_eq!(
        best.assignment[0].source.as_deref(),
        Some("src/motor.rs:88")
    );
    assert_eq!(
        best.assignment[1].source.as_deref(),
        Some("src/telemetry.rs:29")
    );
    let plan_text = render_plan_text(&plan);
    assert!(plan_text.contains("motor_ctrl -> core 0"));
    assert!(plan_text.contains("src/motor.rs:88"));
    let plan_json = render_plan_json(&plan).expect("serialize plan json");
    let parsed_plan: Value = serde_json::from_str(&plan_json).expect("valid plan json");
    assert_eq!(parsed_plan["best"]["max_wcrt"], 420);

    // Also test bottleneck advisories when a task misses its deadline due to queue + spin_wait.
    let miss_metrics_json = r#"{
  "exact": true,
  "schedulable": false,
  "states": 64,
  "deadlock_states": [],
  "tasks": [
    {
      "name": "motor_ctrl",
      "bcet": 100,
      "wcet": 200,
      "period": 1000,
      "deadline": 500,
      "observed": true,
      "wcrt": 720,
      "slack": -220,
      "deadline_missed": true,
      "verdict": "misses",
      "worst_case_trace": [
        { "transition": "T_motor_ctrl_can_bus_spin", "duration": 180 }
      ],
      "wcrt_decomposition": {
        "available": true,
        "completed": true,
        "recovery_cost_param": 0,
        "total_response": 720,
        "initial_queue": 340,
        "service_time": 200,
        "interruption_time": 0,
        "recovery_time": 0,
        "spin_wait": 180,
        "lock_wait": 0,
        "inter_segment_wait": 0,
        "other_wait": 0,
        "true_resumptions": 0
      }
    }
  ]
}"#;

    let report = build_verification_report(
        tdg_json,
        miss_metrics_json,
        None,
        &program,
        TimeUnit::Ns,
        0,
        "none",
    )
    .expect("miss verification report");
    assert!(!report.schedulable);
    assert!(report.advisories.iter().any(|a| {
        a.category == "queueing-or-cooperative-blocking"
            && a.source.as_deref() == Some("src/motor.rs:88")
    }));
    assert!(
        report
            .advisories
            .iter()
            .any(|a| { a.category == "spin-contention" && a.summary.contains("can_bus") })
    );
    let ver_text = render_text(&report);
    assert!(ver_text.contains("-- Advisories --"));
    assert!(ver_text.contains("queueing-or-cooperative-blocking"));
}

fn find_local_ptpn_bin() -> Option<PathBuf> {
    if let Some(env_bin) = std::env::var_os("PTPN_BIN").filter(|val| !val.is_empty()) {
        let path = PathBuf::from(env_bin);
        if path.is_file() {
            return Some(path);
        }
    }
    let default_win = Path::new(r"E:\local-repos\PrioritizedTPN\build-vs\Release\ptpn.exe");
    if default_win.is_file() {
        return Some(default_win.to_path_buf());
    }
    None
}

#[test]
#[allow(clippy::too_many_lines)]
fn live_ptpn_plan_system_multicore_allocation() {
    let Some(ptpn_bin) = find_local_ptpn_bin() else {
        eprintln!(
            "skipping live_ptpn_plan_system_multicore_allocation: PrioritizedTPN ptpn executable not found"
        );
        return;
    };

    let dir = support::temp_dir("live-ptpn-plan-system");
    let source = r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    j main",
    ".section .trap, \"ax\"",
    ".balign 4",
    ".globl _trap_vectors",
    "_trap_vectors:",
    "    j isr_timer",
    "    j isr_uart",
);

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn isr_timer() -> u64 {
    let mut sum = 0_u64;
    let mut i = 0_u32;
    while i < 4 {
        sum = sum.wrapping_add(u64::from(i) * 2);
        i += 1;
    }
    black_box(sum)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn isr_uart() -> u64 {
    let mut acc = 1_u64;
    let mut i = 0_u32;
    while i < 3 {
        acc = acc.wrapping_add(u64::from(i) * 5);
        i += 1;
    }
    black_box(acc)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    black_box(42)
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

    let elf = support::compile_no_std_elf(
        &dir,
        "live_plan",
        TargetTriple::Riscv64,
        source,
        "1",
        true,
        &[],
    );
    let board_path = dir.join("board.toml");
    std::fs::write(
        &board_path,
        r#"
schema_version = 2
id = "board:live-ptpn-plan"
name = "Live PTPN Plan Board"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "flash"
start = 0x20000000
size = 0x00080000
kind = "flash"
executable = true
fetch_wait_states = 1

[[memory]]
name = "sram"
start = 0x80000000
size = 0x00020000
kind = "ram"
executable = false
data_width_bytes = 8
data_read_wait_states = 1
data_write_wait_states = 1

[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#,
    )
    .expect("write board profile");

    let cfgtime_bin = env!("CARGO_BIN_EXE_cfgtime");
    let output = Command::new(cfgtime_bin)
        .arg(&elf)
        .arg("--board-profile")
        .arg(&board_path)
        .arg("--path-analysis")
        .arg("ipet")
        .arg("--require-safe")
        .arg("--plan-system")
        .arg("--num-cpus")
        .arg("2")
        .arg("--objective")
        .arg("max-wcrt")
        .arg("--ptpn-bin")
        .arg(&ptpn_bin)
        .arg("--time-unit")
        .arg("ns")
        .arg("--format")
        .arg("json")
        .output()
        .expect("execute cfgtime --plan-system");

    assert!(
        output.status.success(),
        "cfgtime --plan-system failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let report: Value = serde_json::from_slice(&output.stdout).expect("valid plan report JSON");
    assert_eq!(report["ok"], true);
    assert_eq!(report["feasible"], true);
    assert_eq!(report["all_certified"], true);
    assert_eq!(report["num_cpus"], 2);
    assert_eq!(report["objective"], "max-wcrt");
    let assignment = report["best"]["assignment"]
        .as_array()
        .expect("best.assignment array");
    assert!(
        assignment.len() >= 2,
        "expected >= 2 assigned tasks, got {assignment:?}"
    );
    assert!(
        assignment
            .iter()
            .any(|item| item["source"].as_str().is_some_and(|s| s.contains(".rs:"))),
        "expected DWARF file:line source attribution on assigned tasks: {assignment:?}"
    );
    assert!(
        BoardProfile::load(&board_path).is_ok(),
        "board profile remains valid"
    );
    // Keep unused import check clean:
    let _ = PathAnalysis::Ipet;

    let _ = std::fs::remove_dir_all(&dir);
}
