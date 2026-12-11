//! Multi-ISA integration tests for Optimization #5:
//! 1. Branching/cyclic `async_steps` state-transition graph recovery, bounded-loop
//!    step IPET bounds, and acyclic TDG DAG expansion across `riscv64`, `aarch64`,
//!    and `x86-64`.
//! 2. Interprocedural lock lifting from shared helpers into callers' `2k + 1`
//!    segments and shared `PrioritizedTPN` resource IDs across `riscv64`,
//!    `aarch64`, and `x86-64`.

mod support;

use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgRoot, CfgRootKind};
use cfgtime::loader;
use cfgtime::lock_slices::{LockSpanKind, SegmentKind, slice_function_by_locks};
use cfgtime::ptpn_bridge::resolve_ptpn_binary;
use cfgtime::tdg::{TdgExportOptions, TimeUnit, export_tdg_json};
use serde_json::Value;
use support::TargetTriple;

fn opt5_profile(target: TargetTriple) -> BoardProfile {
    let (arch, cpu, flash_start, ram_start) = match target {
        TargetTriple::Riscv64 => ("riscv64", "riscv64-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Riscv32 => ("riscv32", "riscv32-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Aarch64 => ("aarch64", "aarch64-bounded", "0x00100000", "0x20000000"),
        TargetTriple::X86_64 => ("x86-64", "x86-64", "0x00400000", "0x00800000"),
    };
    let toml = format!(
        r#"
schema_version = 2
id = "board:{arch}-opt5-test"
name = "{arch} Opt5 test profile"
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
default_loop_bound = 128
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid opt5 test profile")
}

fn run_ptpn_check(dir: &std::path::Path, name: &str, tdg_json: &str, target: TargetTriple) {
    if let Ok(ptpn_bin) = resolve_ptpn_binary(None) {
        let tdg_path = dir.join(name);
        std::fs::write(&tdg_path, tdg_json).expect("write tdg");
        let check = Command::new(ptpn_bin)
            .arg("check")
            .arg(&tdg_path)
            .output()
            .expect("invoke ptpn check");
        assert!(
            check.status.success(),
            "ptpn check failed on {target:?}:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&check.stdout),
            String::from_utf8_lossy(&check.stderr)
        );
    }
}

fn verify_async_tdg_export(
    dir: &std::path::Path,
    target: TargetTriple,
    analysis: &mut cfgtime::analysis::AnalysisOutput,
    board: &BoardProfile,
    poll_info: &cfgtime::cfg::CfgAsyncPollFunction,
    step_indices: (u32, u32, u32),
) {
    let conf = analysis.cfg.roots[0].confidence;
    let poll_wcet_root = analysis
        .cfg
        .wcet
        .as_ref()
        .and_then(|w| {
            w.roots
                .iter()
                .find(|r| r.function == poll_info.function)
                .cloned()
        })
        .unwrap_or_else(|| cfgtime::cfg::CfgWcetRoot {
            function: poll_info.function.clone(),
            kind: CfgRootKind::Task,
            name: Some("state_loop".to_owned()),
            status: cfgtime::cfg::CfgWcetStatus::Bounded,
            cycles: None,
            bcet_cycles: None,
            time_ns: None,
            bcet_time_ns: None,
            path: Vec::new(),
        });
    analysis.cfg.roots = vec![CfgRoot {
        function: poll_info.function.clone(),
        kind: CfgRootKind::Task,
        name: Some("state_loop".to_owned()),
        confidence: conf,
        vector: None,
        irq: None,
    }];
    if let Some(wcet) = analysis.cfg.wcet.as_mut() {
        wcet.roots = vec![poll_wcet_root];
    }

    let tdg_json = export_tdg_json(
        &analysis.cfg,
        Some(board),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Cycles),
            artifact_label: Some("state_loop_poll.elf".to_owned()),
            expand_async_steps: true,
        },
    )
    .expect("TDG export must succeed");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");
    assert_eq!(doc["nodes"].as_array().map(Vec::len), Some(3));
    assert!(
        !doc["configuration"]["start"].as_array().unwrap().is_empty()
            && !doc["configuration"]["end"].as_array().unwrap().is_empty(),
        "expected non-empty configuration.start/end in acyclic TDG: {doc:#}"
    );
    let s0_id = format!("state_loop__step_{}", step_indices.0);
    let s1_id = format!("state_loop__step_{}", step_indices.1);
    let s2_id = format!("state_loop__step_{}", step_indices.2);
    let s0_node = doc["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["id"] == s0_id)
        .expect("step 0 TDG node");
    assert_eq!(s0_node["wcet_kind"], "model");

    let edges = doc["edges"].as_array().expect("edges array");
    let has_edge = |src: &str, dst: &str| {
        edges
            .iter()
            .any(|e| e["source"] == src && e["target"] == dst)
    };
    assert!(has_edge(&s0_id, &s1_id));
    assert!(has_edge(&s0_id, &s2_id));
    assert!(has_edge(&s1_id, &s2_id));
    assert!(!has_edge(&s2_id, &s0_id));

    run_ptpn_check(dir, "state_loop.tdg.json", &tdg_json, target);
}

fn build_state_loop_poll_elf(dir: &std::path::Path, target: TargetTriple) -> std::path::PathBuf {
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[repr(C)]
pub struct StateLoopFuture {{
    pub state: u8,
    pub flag: u8,
    pub acc: u64,
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_work(v: u64) -> u64 {{
    v.wrapping_mul(3).wrapping_add(7)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_branch_a(v: u64) -> u64 {{
    v.wrapping_add(19)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_branch_b(v: u64) -> u64 {{
    v.wrapping_add(29)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_mid(v: u64) -> u64 {{
    v ^ 0x33
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_reset(v: u64) -> u64 {{
    v.wrapping_add(1)
}}

#[unsafe(export_name = "app::state_loop::poll")]
#[inline(never)]
pub extern "C" fn state_loop_poll(fut: &mut StateLoopFuture) -> u64 {{
    match fut.state {{
        0 => {{
            let mut acc = fut.acc;
            let mut i = 0_u32;
            while i < 64_u32 {{
                acc = step_work(acc.wrapping_add(u64::from(black_box(i))));
                i += 1;
            }}
            if black_box(fut.flag) != 0 {{
                fut.acc = step_branch_a(acc);
                fut.state = 1;
            }} else {{
                fut.acc = step_branch_b(acc);
                fut.state = 2;
            }}
            fut.acc
        }}
        1 => {{
            fut.acc = step_mid(fut.acc);
            fut.state = 2;
            fut.acc
        }}
        2 => {{
            fut.acc = step_reset(fut.acc);
            fut.state = 0;
            fut.acc
        }}
        _ => panic!("invalid state"),
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {{
    let mut fut = StateLoopFuture {{
        state: 0,
        flag: 1,
        acc: 1,
    }};
    let r = state_loop_poll(black_box(&mut fut));
    black_box(r)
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
    support::compile_no_std_elf(dir, "state_loop_poll", target, &source, "1", true, &[])
}

fn verify_async_state_machine_target(target: TargetTriple) {
    let dir = support::temp_dir("opt5-async-graph");
    let elf = build_state_loop_poll_elf(&dir, target);
    let board = opt5_profile(target);
    let image = loader::load(&elf).expect("ELF must load");
    let mut analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board.clone()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis must succeed");

    let poll_info = analysis
        .cfg
        .async_poll
        .as_ref()
        .expect("async_poll metadata expected")
        .functions
        .iter()
        .find(|f| f.name.ends_with("app::state_loop::poll"))
        .expect("app::state_loop::poll entry missing")
        .clone();

    let step_by_disc = |d: u64| {
        poll_info
            .steps
            .iter()
            .find(|s| !s.is_panic_arm && s.discriminant == Some(d))
            .unwrap_or_else(|| {
                panic!(
                    "expected active step for disc={d} on {target:?}, got steps={:?}",
                    poll_info.steps
                )
            })
    };
    let s0 = step_by_disc(0);
    let s1 = step_by_disc(1);
    let s2 = step_by_disc(2);

    assert!(s0.has_cycle);
    let (Some(lo0), Some(hi0)) = (s0.bcet_cycles, s0.wcet_cycles) else {
        panic!("expected finite loop IPET bounds for state 0 on {target:?}: {s0:?}");
    };
    assert!(0.0 < lo0 && lo0 <= hi0);

    let has_tr = |from: u32, to: u32, back: bool| {
        poll_info
            .transitions
            .iter()
            .any(|t| t.from_step == from && t.to_step == to && t.is_back_edge == back)
    };
    assert!(has_tr(s0.step_index, s1.step_index, false));
    assert!(has_tr(s0.step_index, s2.step_index, false));
    assert!(has_tr(s1.step_index, s2.step_index, false));
    assert!(has_tr(s2.step_index, s0.step_index, true));

    let s_indices = (s0.step_index, s1.step_index, s2.step_index);
    verify_async_tdg_export(&dir, target, &mut analysis, &board, &poll_info, s_indices);

    let _ = std::fs::remove_dir_all(&dir);
}

fn build_interproc_locks_elf(dir: &std::path::Path, target: TargetTriple) -> std::path::PathBuf {
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn _critical_section_1_0_acquire() -> u8 {{
    black_box(1)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn _critical_section_1_0_release(state: u8) {{
    black_box(state);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn update_shared_ring(x: u64) -> u64 {{
    let mut val = x.wrapping_add(black_box(2));
    let token = _critical_section_1_0_acquire();
    val = val.wrapping_mul(3).wrapping_add(black_box(5));
    val = val.wrapping_mul(7).wrapping_add(black_box(11));
    _critical_section_1_0_release(token);
    val.wrapping_add(black_box(13))
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn task_producer(x: u64) -> u64 {{
    let pre = x.wrapping_add(black_box(100));
    let mid = update_shared_ring(pre);
    mid.wrapping_add(black_box(200))
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn task_consumer(x: u64) -> u64 {{
    let pre = x.wrapping_add(black_box(300));
    let mid = update_shared_ring(pre);
    mid.wrapping_add(black_box(400))
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {{
    let a = task_producer(black_box(1));
    let b = task_consumer(black_box(2));
    black_box(a.wrapping_add(b))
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
    support::compile_no_std_elf(dir, "interproc_locks", target, &source, "1", true, &[])
}

fn verify_interproc_lock_lifting_target(target: TargetTriple) {
    let dir = support::temp_dir("opt5-interproc-locks");
    let elf = build_interproc_locks_elf(&dir, target);
    let board = opt5_profile(target);
    let image = loader::load(&elf).expect("ELF must load");
    let mut analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board.clone()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis must succeed");

    let producer = analysis
        .cfg
        .select(Some("task_producer"))
        .unwrap()
        .into_iter()
        .next()
        .expect("task_producer missing")
        .clone();
    let consumer = analysis
        .cfg
        .select(Some("task_consumer"))
        .unwrap()
        .into_iter()
        .next()
        .expect("task_consumer missing")
        .clone();

    let prod_slice = slice_function_by_locks(&analysis.cfg, &producer);
    let cons_slice = slice_function_by_locks(&analysis.cfg, &consumer);

    assert_eq!(prod_slice.locks.len(), 1);
    assert_eq!(cons_slice.locks.len(), 1);
    assert_eq!(prod_slice.locks[0].kind, LockSpanKind::CriticalSection);
    assert_eq!(prod_slice.locks[0].id, cons_slice.locks[0].id);
    assert_eq!(prod_slice.segments.len(), 3);
    assert_eq!(prod_slice.segments[0].kind, SegmentKind::PreCriticalSection);
    assert_eq!(prod_slice.segments[1].kind, SegmentKind::CriticalSection);
    assert_eq!(prod_slice.segments[1].preemptible, Some(false));
    assert!(prod_slice.segments[1].wcet_cycles.is_some_and(|w| w > 0.0));
    assert_eq!(
        prod_slice.segments[2].kind,
        SegmentKind::PostCriticalSection
    );

    verify_shared_lock_tdg(&dir, target, &mut analysis, &board, &producer, &consumer);

    let _ = std::fs::remove_dir_all(&dir);
}

fn task_wcet_root(func: &cfgtime::cfg::CfgFunction, name: &str) -> cfgtime::cfg::CfgWcetRoot {
    cfgtime::cfg::CfgWcetRoot {
        function: func.id.clone(),
        kind: CfgRootKind::Task,
        name: Some(name.to_owned()),
        status: func
            .wcet
            .as_ref()
            .map_or(cfgtime::cfg::CfgWcetStatus::Bounded, |w| w.status),
        cycles: func.wcet.as_ref().and_then(|w| w.cycles),
        bcet_cycles: func.wcet.as_ref().and_then(|w| w.bcet_cycles),
        time_ns: func.wcet.as_ref().and_then(|w| w.time_ns),
        bcet_time_ns: func.wcet.as_ref().and_then(|w| w.bcet_time_ns),
        path: Vec::new(),
    }
}

fn verify_shared_lock_tdg(
    dir: &std::path::Path,
    target: TargetTriple,
    analysis: &mut cfgtime::analysis::AnalysisOutput,
    board: &BoardProfile,
    producer: &cfgtime::cfg::CfgFunction,
    consumer: &cfgtime::cfg::CfgFunction,
) {
    let conf = analysis.cfg.roots[0].confidence;
    analysis.cfg.roots = vec![
        CfgRoot {
            function: producer.id.clone(),
            kind: CfgRootKind::Task,
            name: Some("task_producer".to_owned()),
            confidence: conf,
            vector: None,
            irq: None,
        },
        CfgRoot {
            function: consumer.id.clone(),
            kind: CfgRootKind::Task,
            name: Some("task_consumer".to_owned()),
            confidence: conf,
            vector: None,
            irq: None,
        },
    ];
    if let Some(wcet) = analysis.cfg.wcet.as_mut() {
        wcet.roots = vec![
            task_wcet_root(producer, "task_producer"),
            task_wcet_root(consumer, "task_consumer"),
        ];
    }

    let tdg_json = export_tdg_json(
        &analysis.cfg,
        Some(board),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Cycles),
            artifact_label: Some("interproc_locks.elf".to_owned()),
            expand_async_steps: false,
        },
    )
    .expect("TDG export must succeed");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");
    let resources = doc["configuration"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0]["kind"], "mutex");
    let shared_lock_id = resources[0]["id"].as_str().unwrap();

    for task_name in ["task_producer", "task_consumer"] {
        let node = doc["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["id"] == task_name)
            .expect("task node missing");
        assert_eq!(node["locks"], serde_json::json!([shared_lock_id]));
        let times = node["time"].as_array().unwrap();
        assert_eq!(times.len(), 3);
        assert_eq!(times[1][2], Value::Bool(false));
    }

    run_ptpn_check(dir, "interproc_locks.tdg.json", &tdg_json, target);
}

#[test]
fn recovers_branching_and_cyclic_async_state_machine_with_ipet_step_bounds() {
    for target in [
        TargetTriple::Riscv64,
        TargetTriple::Aarch64,
        TargetTriple::X86_64,
    ] {
        verify_async_state_machine_target(target);
    }
}

#[test]
fn lifts_interprocedural_locks_across_helper_calls_and_shares_tdg_resource() {
    for target in [
        TargetTriple::Riscv64,
        TargetTriple::Aarch64,
        TargetTriple::X86_64,
    ] {
        verify_interproc_lock_lifting_target(target);
    }
}
