//! Multi-ISA integration tests for Optimization #4:
//! 1. Hardware interrupt-disable/enable critical-section detection and `2k + 1`
//!    lock-slice / TDG export across `riscv64`, `aarch64`, and `x86-64`.
//! 2. ISA shift / bitfield abstract-value tracking and dead-branch pruning across
//!    `riscv64`, `aarch64`, and `x86-64`.

mod support;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::CfgFunction;
use cfgtime::loader;
use cfgtime::lock_slices::{LockSpanKind, SegmentKind, slice_function_by_locks};
use cfgtime::tdg::{TdgExportOptions, TimeUnit, export_tdg_json};
use serde_json::Value;
use support::TargetTriple;

fn profile_for(target: TargetTriple) -> BoardProfile {
    let (arch, cpu, flash_start, ram_start) = match target {
        TargetTriple::Riscv64 => ("riscv64", "riscv64-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Riscv32 => ("riscv32", "riscv32-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Aarch64 => ("aarch64", "aarch64-bounded", "0x00100000", "0x20000000"),
        TargetTriple::X86_64 => ("x86-64", "x86-64", "0x00400000", "0x00800000"),
    };
    let toml = format!(
        r#"
schema_version = 2
id = "board:{arch}-opt4-test"
name = "{arch} Opt4 test profile"
arch = "{arch}"
cpu = "{cpu}"

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "flash"
start = {flash_start}
size = 0x00080000
kind = "flash"
executable = true
fetch_wait_states = 1

[[memory]]
name = "sram"
start = {ram_start}
size = 0x00020000
kind = "ram"
executable = false

[wcet]
auto_loop_bounds = true
default_loop_bound = 16
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid opt4 test profile")
}

fn hw_irq_asm_pair(target: TargetTriple) -> (&'static str, &'static str) {
    match target {
        TargetTriple::Riscv64 | TargetTriple::Riscv32 => (
            r#"core::arch::asm!("csrrci zero, mstatus, 8", options(nomem, nostack));"#,
            r#"core::arch::asm!("csrrsi zero, mstatus, 8", options(nomem, nostack));"#,
        ),
        TargetTriple::Aarch64 => (
            r#"core::arch::asm!("msr daifset, #2", options(nomem, nostack));"#,
            r#"core::arch::asm!("msr daifclr, #2", options(nomem, nostack));"#,
        ),
        TargetTriple::X86_64 => (
            r#"core::arch::asm!("cli", options(nomem, nostack));"#,
            r#"core::arch::asm!("sti", options(nomem, nostack));"#,
        ),
    }
}

fn find_main_function(program: &cfgtime::cfg::ProgramCfg) -> &CfgFunction {
    program
        .select(Some("main"))
        .ok()
        .and_then(|list| list.into_iter().next())
        .expect("main function must exist in analyzed ELF")
}

fn verify_hw_irq_target(target: TargetTriple) {
    let dir = support::temp_dir("opt4-hw-irq");
    let (irq_disable, irq_enable) = hw_irq_asm_pair(target);
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {{
    let mut acc = black_box(1_u64);
    acc = acc.wrapping_add(black_box(2));
    unsafe {{
        {irq_disable}
    }}
    acc = acc.wrapping_mul(3).wrapping_add(black_box(4));
    acc = acc.wrapping_mul(5).wrapping_add(black_box(6));
    unsafe {{
        {irq_enable}
    }}
    acc = acc.wrapping_add(black_box(7));
    black_box(acc)
}}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        target.startup_asm()
    );

    let elf = support::compile_no_std_elf(&dir, "hw_irq_task", target, &source, "0", true, &[]);
    let board = profile_for(target);
    let image = loader::load(&elf).expect("ELF must load");
    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board.clone()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis must succeed");

    let hw_events: Vec<_> = analysis
        .cfg
        .locks
        .iter()
        .filter(|ev| ev.runtime.as_str() == "hw-interrupt-mask")
        .collect();
    assert!(
        hw_events
            .iter()
            .any(|ev| format!("{:?}", ev.operation) == "Acquire")
            && hw_events
                .iter()
                .any(|ev| format!("{:?}", ev.operation) == "Release"),
        "expected paired hw-interrupt-mask acquire/release events for {target:?}, got {:?}",
        analysis.cfg.locks
    );

    let main_fn = find_main_function(&analysis.cfg);
    let profile = slice_function_by_locks(&analysis.cfg, main_fn);
    assert_eq!(
        profile.locks.len(),
        1,
        "expected 1 lock spec on main for {target:?}: {profile:?}"
    );
    assert_eq!(profile.locks[0].kind, LockSpanKind::CriticalSection);
    assert_eq!(profile.segments.len(), 3);
    assert_eq!(profile.segments[0].kind, SegmentKind::PreCriticalSection);
    assert_eq!(profile.segments[1].kind, SegmentKind::CriticalSection);
    assert_eq!(profile.segments[1].preemptible, Some(false));
    assert!(profile.segments[1].wcet_cycles.is_some_and(|w| w > 0.0));
    assert_eq!(profile.segments[2].kind, SegmentKind::PostCriticalSection);

    assert_tdg_hw_irq_segments(&analysis.cfg, &board);

    let _ = std::fs::remove_dir_all(&dir);
}

fn assert_tdg_hw_irq_segments(program: &cfgtime::cfg::ProgramCfg, board: &BoardProfile) {
    let tdg_json = export_tdg_json(
        program,
        Some(board),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Cycles),
            artifact_label: Some("hw_irq_task.elf".to_owned()),
            ..TdgExportOptions::default()
        },
    )
    .expect("TDG export must succeed");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");
    let resources = doc["configuration"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0]["kind"], "mutex");

    let task = doc["nodes"]
        .as_array()
        .expect("nodes array")
        .iter()
        .find(|n| n["id"] == "main")
        .expect("main node missing in TDG");
    assert_eq!(task["locks"].as_array().map(Vec::len), Some(1));
    let segments = task["time"].as_array().expect("time segments");
    assert_eq!(segments.len(), 3);
    let cs = segments[1].as_array().expect("CS segment array");
    assert_eq!(cs.get(2), Some(&Value::Bool(false)));
}

fn verify_shift_dead_branch_target(target: TargetTriple) {
    let dir = support::temp_dir("opt4-shift-value-ai");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn heavy_dead_work() -> u64 {{
    let mut sum = black_box(1_u64);
    sum = sum.wrapping_mul(3).wrapping_add(black_box(2));
    sum = sum.wrapping_mul(5).wrapping_add(black_box(3));
    sum = sum.wrapping_mul(7).wrapping_add(black_box(4));
    sum = sum.wrapping_mul(11).wrapping_add(black_box(5));
    sum = sum.wrapping_mul(13).wrapping_add(black_box(6));
    sum = sum.wrapping_mul(17).wrapping_add(black_box(7));
    sum = sum.wrapping_mul(19).wrapping_add(black_box(8));
    sum = sum.wrapping_mul(23).wrapping_add(black_box(9));
    sum
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn shift_dispatch(x: u64) -> u64 {{
    let bucket = x >> 61;
    if bucket >= 8 {{
        heavy_dead_work()
    }} else {{
        bucket.wrapping_add(1)
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {{
    shift_dispatch(black_box(0xFFFF_FFFF_FFFF_FFFF))
}}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        target.startup_asm()
    );

    let elf =
        support::compile_no_std_elf(&dir, "shift_dead_branch", target, &source, "0", true, &[]);
    let board = profile_for(target);
    let image = loader::load(&elf).expect("ELF loads");
    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis succeeds");

    let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata");
    let flow_facts = wcet.flow_facts.as_ref().expect("flow facts");
    let dispatch_fn = analysis.cfg.select(Some("shift_dispatch")).unwrap()[0];
    let dead_fn = analysis.cfg.select(Some("heavy_dead_work")).unwrap()[0];

    let has_dead_branch_fact = flow_facts
        .branches
        .iter()
        .any(|b| b.function == dispatch_fn.id && b.max_count == 0 && b.source.contains("value-ai"));
    assert!(
        has_dead_branch_fact,
        "expected value-ai dead-branch fact on shift_dispatch for {target:?}, got {:?}\ninsns: {:?}",
        flow_facts.branches,
        dispatch_fn
            .cfg
            .graph
            .node_weights()
            .flat_map(|b| b.instructions.iter().map(|i| i.text.clone()))
            .collect::<Vec<_>>()
    );

    let dispatch_cycles = dispatch_fn.wcet.as_ref().unwrap().cycles.unwrap();
    let dead_cycles = dead_fn.wcet.as_ref().unwrap().cycles.unwrap();
    assert!(
        dispatch_cycles < dead_cycles,
        "pruned shift_dispatch WCET ({dispatch_cycles}) should stay below heavy_dead_work ({dead_cycles}) on {target:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recovers_hw_interrupt_disable_lock_slices_across_riscv64_aarch64_and_x86_64() {
    for target in [
        TargetTriple::Riscv64,
        TargetTriple::Aarch64,
        TargetTriple::X86_64,
    ] {
        verify_hw_irq_target(target);
    }
}

#[test]
fn isa_shift_and_bitfield_value_ai_prunes_dead_branches_across_riscv64_aarch64_and_x86_64() {
    for target in [
        TargetTriple::Riscv64,
        TargetTriple::Aarch64,
        TargetTriple::X86_64,
    ] {
        verify_shift_dead_branch_target(target);
    }
}
