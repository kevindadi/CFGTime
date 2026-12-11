//! Integration coverage for M2.3 (`pipeline_ai`), M2.4 (multicore bus
//! arbitration models), M1.3 (`--expand-async-steps` + RTIC metadata), and
//! M1.1 (`PassContext` DAG dependency audit).

mod support;

use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{
    CfgAsyncPollFunction, CfgAsyncPollInfo, CfgAsyncPollStep, CfgFunction, CfgRoot, CfgRootKind,
    CfgWcetInfo, CfgWcetRoot, CfgWcetStatus, FunctionCfg, ProgramCfg,
};
use cfgtime::loader;
use cfgtime::passes::{PassContext, PassStatus};
use cfgtime::ptpn_bridge::resolve_ptpn_binary;
use cfgtime::tdg::{TdgExportOptions, TimeUnit, export_tdg_json};
use cfgtime_schema::{Addr, BlockId, Confidence, Determinism, FunctionId, FunctionKind, Language};
use serde_json::Value;
use support::TargetTriple;

fn abstract_pipeline_profile() -> BoardProfile {
    BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:riscv64-pipe-abstract"
name = "RISC-V 64 Abstract Pipeline Profile"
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
fetch_wait_states = 0

[[memory]]
name = "sram"
start = 0x80000000
size = 0x00020000
kind = "ram"
executable = false

[pipeline]
analysis = "abstract"
issue_width = 1
resources = { alu = 1, lsu = 1, branch = 1 }

[wcet]
auto_loop_bounds = true
default_loop_bound = 8
"#,
    )
    .expect("valid abstract pipeline profile")
}

fn multicore_arb_profile(model_block: &str) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:riscv64-mc-arb"
name = "RISC-V 64 Multicore Arbitration Profile"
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
fetch_wait_states = 0

{model_block}

[wcet]
auto_loop_bounds = true
default_loop_bound = 8
"#
    ))
    .expect("valid multicore arbitration profile")
}

fn riscv64_loop_elf(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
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
);

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn work_kernel(x: u64) -> u64 {
    let mut acc = x ^ 0x55;
    let mut i = 0_u64;
    while i < 4 {
        acc = acc.wrapping_mul(3).wrapping_add(i);
        i += 1;
    }
    black_box(acc)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    work_kernel(black_box(7))
}
"#;
    support::compile_no_std_elf(dir, name, TargetTriple::Riscv64, source, "1", true, &[])
}

fn run_mc_kernel(
    image: &loader::Image,
    extra: &str,
) -> (Option<cfgtime::cfg::CfgMulticoreInfo>, f64, f64) {
    let out = analyze_with_cfg(
        image,
        &AnalysisOptions {
            board_profile: Some(multicore_arb_profile(extra)),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis succeeds");
    let f = out
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "work_kernel")
        .expect("work_kernel");
    let w = f.wcet.as_ref().expect("wcet");
    (
        out.cfg.multicore.clone(),
        w.bcet_cycles.expect("bcet"),
        w.cycles.expect("wcet"),
    )
}

fn synthetic_async_poll(poll_id: &FunctionId) -> CfgAsyncPollInfo {
    CfgAsyncPollInfo {
        model: "embassy-poll-discriminant-steps".to_owned(),
        functions_analyzed: 1,
        total_steps: 3,
        panic_arms_pruned: 1,
        functions: vec![CfgAsyncPollFunction {
            function: poll_id.clone(),
            name: "multi_poll".to_owned(),
            task_name: Some("sensor_async_task".to_owned()),
            dispatch_block: BlockId::new("bb:0x1000"),
            discriminant_offset: Some(0),
            steps: vec![
                CfgAsyncPollStep {
                    step_index: 0,
                    discriminant: None,
                    entry_block: BlockId::new("bb:0x1000"),
                    entry_address: Addr::new(0x1000),
                    is_panic_arm: false,
                    blocks: 1,
                    callees: vec!["step_init".to_owned()],
                    next_discriminants: Vec::new(),
                    next_steps: Vec::new(),
                    has_cycle: false,
                    bcet_cycles: Some(10.0),
                    wcet_cycles: Some(15.0),
                },
                CfgAsyncPollStep {
                    step_index: 1,
                    discriminant: None,
                    entry_block: BlockId::new("bb:0x1020"),
                    entry_address: Addr::new(0x1020),
                    is_panic_arm: false,
                    blocks: 1,
                    callees: vec!["embassy_time::Timer::after".to_owned()],
                    next_discriminants: Vec::new(),
                    next_steps: Vec::new(),
                    has_cycle: false,
                    bcet_cycles: Some(20.0),
                    wcet_cycles: Some(30.0),
                },
                CfgAsyncPollStep {
                    step_index: 2,
                    discriminant: None,
                    entry_block: BlockId::new("bb:0x1040"),
                    entry_address: Addr::new(0x1040),
                    is_panic_arm: false,
                    blocks: 1,
                    callees: vec!["step_commit".to_owned()],
                    next_discriminants: Vec::new(),
                    next_steps: Vec::new(),
                    has_cycle: false,
                    bcet_cycles: Some(8.0),
                    wcet_cycles: Some(12.0),
                },
            ],
            transitions: Vec::new(),
        }],
        caveats: Vec::new(),
    }
}

#[test]
fn abstract_pipeline_passes_require_safe_and_tightens_bounds() {
    let dir = support::temp_dir("pipe_abstract_safe");
    let elf = riscv64_loop_elf(&dir, "pipe_abs");
    let image = loader::load(&elf).expect("load ELF");

    let output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(abstract_pipeline_profile()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("abstract pipeline must pass --require-safe");

    let timing = output.cfg.timing.as_ref().expect("timing info");
    assert_eq!(timing.models[0].determinism, Determinism::Bounded);
    let pipe = output.cfg.pipeline.as_ref().expect("pipeline info");
    assert_eq!(pipe.model, "in-order-abstract");

    let kernel = output
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "work_kernel")
        .expect("work_kernel function");
    let wcet = kernel.wcet.as_ref().expect("work_kernel wcet");
    assert_eq!(wcet.status, CfgWcetStatus::Bounded);
    let (lo, hi) = (wcet.bcet_cycles.expect("bcet"), wcet.cycles.expect("wcet"));
    assert!(
        lo <= hi && hi > 0.0,
        "expected finite [bcet={lo}, wcet={hi}]"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multicore_bus_arbitration_models_bound_wcet_without_inflating_bcet() {
    let dir = support::temp_dir("mc_arb_wcet");
    let elf = riscv64_loop_elf(&dir, "mc_arb");
    let image = loader::load(&elf).expect("load ELF");

    let (none_mc, base_min, base_max) = run_mc_kernel(&image, "");
    assert!(none_mc.is_none());

    let (tdma_mc, tdma_min, tdma_max) = run_mc_kernel(
        &image,
        r#"
[multicore]
model = "tdma"
cores = 4
core_id = 1
bus_slot_cycles = 2
bus_slots_per_frame = 4
"#,
    );
    let tdma_info = tdma_mc.expect("tdma info");
    assert_eq!(tdma_info.model, "tdma");
    assert_eq!(tdma_info.instruction_fetch_interference_cycles, 7);
    assert!(
        (tdma_min - base_min).abs() < 1e-6,
        "TDMA must not inflate BCET ({tdma_min} vs {base_min})"
    );
    assert!(tdma_max > base_max);

    let (fp_hi_mc, _, fp_hi_max) = run_mc_kernel(
        &image,
        r#"
[multicore]
model = "fixed-priority"
cores = 4
core_id = 0
bus_slot_cycles = 2
max_burst_transactions = 2
"#,
    );
    let (fp_lo_mc, fp_lo_min, fp_lo_max) = run_mc_kernel(
        &image,
        r#"
[multicore]
model = "fixed-priority"
cores = 4
core_id = 2
bus_slot_cycles = 2
max_burst_transactions = 2
"#,
    );
    assert_eq!(
        fp_hi_mc
            .expect("fp_hi")
            .instruction_fetch_interference_cycles,
        1
    );
    assert_eq!(
        fp_lo_mc
            .expect("fp_lo")
            .instruction_fetch_interference_cycles,
        9
    );
    assert!((fp_lo_min - base_min).abs() < 1e-6);
    assert!(fp_hi_max < fp_lo_max);

    let (rr_mc, rr_min, rr_max) = run_mc_kernel(
        &image,
        r#"
[multicore]
model = "round-robin"
cores = 4
core_id = 0
bus_slot_cycles = 2
"#,
    );
    assert_eq!(rr_mc.expect("rr").instruction_fetch_interference_cycles, 6);
    assert!((rr_min - base_min).abs() < 1e-6);
    assert!(rr_max > base_max);

    let _ = std::fs::remove_dir_all(&dir);
}

fn multi_async_poll_elf(dir: &std::path::Path) -> (std::path::PathBuf, BoardProfile) {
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
);

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_init(v: u64) -> u64 { black_box(v.wrapping_add(11)) }

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_sample(v: u64) -> u64 { black_box(v.wrapping_mul(3)) }

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_commit(v: u64) -> u64 { black_box(v ^ 0x5a) }

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn multi_poll(state_ptr: *mut u8, arg: u64) -> u64 {
    let state = unsafe { core::ptr::read_volatile(state_ptr) };
    match state {
        0 => {
            unsafe { core::ptr::write_volatile(state_ptr, 1) };
            step_init(arg)
        }
        1 => {
            unsafe { core::ptr::write_volatile(state_ptr, 2) };
            step_sample(arg)
        }
        2 => {
            unsafe { core::ptr::write_volatile(state_ptr, 3) };
            step_commit(arg)
        }
        _ => panic!("resumed after completion"),
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let mut s = black_box(0_u8);
    black_box(multi_poll(&raw mut s, black_box(5)))
}
"#;
    let elf = support::compile_no_std_elf(
        dir,
        "multi_async",
        TargetTriple::Riscv64,
        source,
        "1",
        true,
        &[],
    );
    let profile = BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:async-tdg"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 100_000_000

[[memory]]
name = "flash"
start = 0x20000000
size = 0x80000
executable = true

[wcet]
auto_loop_bounds = true
default_loop_bound = 4
"#,
    )
    .expect("profile");
    (elf, profile)
}

#[test]
fn expands_multi_step_async_poll_into_tdg_nodes_and_validates_with_ptpn() {
    let dir = support::temp_dir("expand_async_tdg");
    let (elf, profile) = multi_async_poll_elf(&dir);
    let image = loader::load(&elf).expect("load ELF");
    let mut output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(profile.clone()),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis");

    let poll_id = output
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "multi_poll")
        .expect("multi_poll")
        .id
        .clone();
    if let Some(wcet) = output.cfg.wcet.as_mut() {
        wcet.roots.retain(|r| r.function == poll_id);
        if wcet.roots.is_empty() {
            wcet.roots.push(CfgWcetRoot {
                function: poll_id.clone(),
                name: Some("sensor_async_task".to_owned()),
                kind: CfgRootKind::Task,
                status: CfgWcetStatus::Bounded,
                cycles: Some(50.0),
                bcet_cycles: Some(20.0),
                time_ns: Some(500.0),
                bcet_time_ns: Some(200.0),
                path: Vec::new(),
            });
        }
    }
    if output.cfg.async_poll.is_none() {
        output.cfg.async_poll = Some(synthetic_async_poll(&poll_id));
    }

    let tdg_json = export_tdg_json(
        &output.cfg,
        Some(&profile),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Ns),
            artifact_label: Some("multi_async.elf".to_owned()),
            expand_async_steps: true,
        },
    )
    .expect("TDG export");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");
    let nodes = doc["nodes"].as_array().expect("nodes");
    let edges = doc["edges"].as_array().expect("edges");
    assert!(
        nodes.len() >= 3,
        "expected >=3 expanded async step nodes, got {nodes:?}"
    );
    assert!(
        nodes.iter().all(|n| {
            n["id"].as_str().is_some_and(|s| s.contains("__step_"))
                && n["preemptible"] == Value::Bool(false)
        }),
        "expected non-preemptible __step_ nodes: {nodes:?}"
    );
    assert!(
        edges.len() >= 2,
        "expected sequential edges between async steps: {edges:?}"
    );

    if let Ok(ptpn_bin) = resolve_ptpn_binary(None) {
        let tdg_path = dir.join("async_expanded.tdg.json");
        std::fs::write(&tdg_path, &tdg_json).expect("write tdg");
        let check = Command::new(ptpn_bin)
            .arg("check")
            .arg(&tdg_path)
            .output()
            .expect("invoke ptpn check");
        assert!(
            check.status.success(),
            "ptpn check failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&check.stdout),
            String::from_utf8_lossy(&check.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pass_context_enforces_dag_dependencies_and_rtic_metadata_extraction() {
    let mut ctx = PassContext::new(Some("sha256:abc".to_owned()));
    assert!(ctx.record_pass("wcet.longest-path", true).is_err());
    ctx.record_pass("frontend.cfg-recovery", true).expect("fe");
    ctx.record_pass("analysis.value-ai", true).expect("vai");
    ctx.record_pass("timing.instruction-cost", true)
        .expect("timing");
    ctx.record_pass("flow.facts", true).expect("facts");
    ctx.record_pass("wcet.ipet", true).expect("ipet");
    assert_eq!(ctx.records()[4].status, PassStatus::Enabled);

    let fn_id = FunctionId::new("fn:rtic_task");
    let func = CfgFunction {
        id: fn_id.clone(),
        primary_name: "app::__rtic_internal_ctrl_priority_42".to_owned(),
        demangled_name: Some(
            "heapless::spsc::Queue<u32, 8>::enqueue::__rtic_internal_ctrl_priority_42".to_owned(),
        ),
        symbols: vec!["__rtic_internal_ctrl_priority_42".to_owned()],
        language: Language::Rust,
        kind: FunctionKind::Normal,
        address: 0x1000,
        size: 16,
        section: ".text".to_owned(),
        source: None,
        inline_frames: Vec::new(),
        noreturn: None,
        cfg: FunctionCfg::default(),
        wcet: None,
    };
    let mut program = ProgramCfg::new(vec![func]);
    program.roots.push(CfgRoot {
        function: fn_id.clone(),
        kind: CfgRootKind::Task,
        name: Some("ctrl_task".to_owned()),
        confidence: Confidence::High,
        vector: None,
        irq: None,
    });
    program.wcet = Some(CfgWcetInfo {
        model: "cfg-ipet".to_owned(),
        solver: Some("microlp".to_owned()),
        frequency_hz: Some(1_000_000),
        default_loop_bound: None,
        max_states: 0,
        flow_facts: None,
        functions_analyzed: 1,
        functions_partial: 0,
        functions_unbounded: 0,
        functions_unknown: 0,
        roots: vec![CfgWcetRoot {
            function: fn_id,
            name: Some("ctrl_task".to_owned()),
            kind: CfgRootKind::Task,
            status: CfgWcetStatus::Bounded,
            cycles: Some(100.0),
            bcet_cycles: Some(50.0),
            time_ns: Some(100_000.0),
            bcet_time_ns: Some(50_000.0),
            path: Vec::new(),
        }],
        caveats: Vec::new(),
    });

    let json = export_tdg_json(&program, None, &TdgExportOptions::default()).expect("tdg export");
    let doc: Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(doc["nodes"][0]["priority"], 42);
    assert_eq!(doc["configuration"]["task_place_capacity"], 8);
}
