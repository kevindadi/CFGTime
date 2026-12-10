//! Integration tests for M2.2 Must/May/Persistence abstract LRU cache
//! interpretation (`cache_ai`) and M1.3 Rust `async` / Embassy `poll`
//! state-machine step decomposition (`async_steps`).

mod support;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgCacheLineClass, CfgWcetStatus};
use cfgtime::loader;
use support::TargetTriple;

fn riscv64_cache_profile(analysis_mode: &str) -> BoardProfile {
    let toml = format!(
        r#"
schema_version = 2
id = "board:riscv64-cache-{analysis_mode}"
name = "RISC-V 64 Cache {analysis_mode} profile"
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

[instruction_cache]
size = 1024
line_bytes = 32
ways = 2
miss_penalty = 10
invalidate_on_call = true
max_states = 1
analysis = "{analysis_mode}"

[data_cache]
size = 1024
line_bytes = 32
ways = 2
miss_penalty = 12
invalidate_on_call = true
max_states = 1
analysis = "{analysis_mode}"

[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid cache profile")
}

#[test]
#[allow(clippy::too_many_lines)]
fn abstract_icache_and_dcache_avoid_fallback_and_preserve_disjoint_sets_across_calls() {
    let dir = support::temp_dir("cache-ai-disjoint");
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

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn helper_compute(x: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(7)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let mut sum = 0_u64;
    let mut buf = [5_u64, 9];
    let mut i = 0_u32;
    while i < 16 {
        if black_box(i) & 1 == 0 {
            buf[0] = helper_compute(buf[0].wrapping_add(1));
        } else {
            buf[1] = buf[1].wrapping_add(2);
        }
        sum = sum.wrapping_add(buf[0]).wrapping_add(buf[1]);
        i += 1;
    }
    black_box(sum)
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
        "cache_ai",
        TargetTriple::Riscv64,
        source,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load compiled ELF");

    let concrete = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(riscv64_cache_profile("concrete")),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("concrete analysis succeeds");

    let abstract_out = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(riscv64_cache_profile("abstract")),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("abstract cache analysis passes --require-safe");

    let ic = abstract_out
        .cfg
        .cache
        .as_ref()
        .expect("icache metadata expected");
    assert_eq!(ic.model, "instruction-lru-abstract");
    assert_eq!(
        ic.functions_fallback, 0,
        "abstract mode must not fall back under max_states=1"
    );
    let dc = abstract_out
        .cfg
        .data_cache
        .as_ref()
        .expect("dcache metadata expected");
    assert_eq!(dc.model, "data-lru-abstract");
    assert_eq!(dc.functions_fallback, 0);

    // Concrete mode with max_states=1 forced all-miss fallback in functions with branches/loops.
    let concrete_ic = concrete.cfg.cache.as_ref().expect("concrete icache");
    assert!(
        concrete_ic.functions_fallback > 0,
        "concrete mode with max_states=1 should hit fallback on branching ELF"
    );

    let main_abs = abstract_out
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "main")
        .expect("main in abstract output");
    let main_con = concrete
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "main")
        .expect("main in concrete output");

    let mut saw_always_hit = false;
    let mut saw_may_miss_bound = false;
    for block in main_abs.cfg.graph.node_weights() {
        if let Some(c) = &block.cache {
            assert!(!c.fallback);
            if c.misses_min > 0 && c.lines.iter().any(|line| line.misses_min > 0) {
                saw_may_miss_bound = true;
            }
            for line in &c.lines {
                if line.classification == CfgCacheLineClass::AlwaysHit {
                    saw_always_hit = true;
                }
            }
        }
    }
    assert!(
        saw_always_hit,
        "expected Must-domain to prove AlwaysHit instruction lines"
    );
    assert!(
        saw_may_miss_bound,
        "expected May-domain to prove guaranteed cold misses (`misses_min > 0`)"
    );

    let abs_wcet = main_abs
        .wcet
        .as_ref()
        .and_then(|w| w.cycles)
        .expect("abstract main WCET");
    let con_wcet = main_con
        .wcet
        .as_ref()
        .and_then(|w| w.cycles)
        .expect("concrete main WCET");
    assert!(
        abs_wcet < con_wcet,
        "abstract Must/May/Persistence WCET ({abs_wcet}) must beat max_states=1 fallback ({con_wcet})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recovers_embassy_poll_discriminant_steps_and_prunes_panic_arm() {
    let elf =
        support::repo_file("examples/rust-concurrency/artifacts/rust-concurrency-analysis.elf");
    let profile_path = support::repo_file("examples/profiles/riscv32-icache.toml");
    let image = loader::load(&elf).expect("load rust-concurrency ELF");
    let board = BoardProfile::load(&profile_path).expect("load riscv32 icache profile");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            ..AnalysisOptions::default()
        },
    )
    .expect("Embassy ELF analysis succeeds");

    let async_poll = analysis
        .cfg
        .async_poll
        .as_ref()
        .expect("async_poll decomposition expected for Embassy ELF");
    assert_eq!(async_poll.model, "embassy-poll-discriminant-steps");
    assert!(
        async_poll.functions_analyzed >= 3,
        "expected app_main, sensor_task, monitor_task poll functions, got {}",
        async_poll.functions_analyzed
    );
    assert!(
        async_poll.panic_arms_pruned >= 3,
        "expected >= 3 panic_const_async_fn_resumed arms pruned, got {}",
        async_poll.panic_arms_pruned
    );

    let sensor = async_poll
        .functions
        .iter()
        .find(|f| {
            f.task_name
                .as_deref()
                .is_some_and(|t| t.contains("sensor_task"))
                || f.name.contains("sensor_task")
        })
        .expect("sensor_task async poll entry");
    assert_eq!(
        sensor.discriminant_offset,
        Some(0x14),
        "expected discriminant load offset +0x14 for sensor_task"
    );
    let active_steps: Vec<_> = sensor.steps.iter().filter(|s| !s.is_panic_arm).collect();
    let panic_steps: Vec<_> = sensor.steps.iter().filter(|s| s.is_panic_arm).collect();
    assert_eq!(active_steps.len(), 1);
    assert_eq!(panic_steps.len(), 1);
    assert!(
        active_steps[0]
            .callees
            .iter()
            .any(|c| c.contains("sensor_sample"))
            && active_steps[0]
                .callees
                .iter()
                .any(|c| c.contains("process")),
        "expected sensor_sample and process callees in active step, got {:?}",
        active_steps[0].callees
    );
    assert!(
        panic_steps[0]
            .callees
            .iter()
            .any(|c| c.contains("panic_const_async_fn_resumed")),
        "expected panic arm callee, got {:?}",
        panic_steps[0].callees
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn decomposes_multi_state_async_poll_machine_with_step_bounds() {
    let dir = support::temp_dir("async-multi-state");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[repr(C)]
pub struct WorkerFuture {{
    pub state: u8,
    pub acc: u64,
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_init(val: u64) -> u64 {{
    val.wrapping_add(11)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_sample(val: u64) -> u64 {{
    val.wrapping_mul(3).wrapping_add(5)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn step_commit(val: u64) -> u64 {{
    val ^ 0x55
}}

#[unsafe(export_name = "app::worker::poll")]
#[inline(never)]
pub extern "C" fn worker_poll(fut: &mut WorkerFuture) -> u64 {{
    match fut.state {{
        0 => {{
            fut.acc = step_init(fut.acc);
            fut.state = 1;
            fut.acc
        }}
        1 => {{
            fut.acc = step_sample(fut.acc);
            fut.state = 2;
            fut.acc
        }}
        2 => {{
            fut.acc = step_commit(fut.acc);
            fut.state = 3;
            fut.acc
        }}
        _ => panic!("invalid state"),
    }}
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {{
    let mut fut = WorkerFuture {{ state: 0, acc: 1 }};
    let a = worker_poll(black_box(&mut fut));
    black_box(a)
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
        "multi_state_poll",
        TargetTriple::Riscv64,
        &source,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load multi-state ELF");
    let board = BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:rv64-async-steps"
arch = "riscv64"
cpu = "riscv64-bounded"

[wcet]
auto_loop_bounds = true
default_loop_bound = 16
max_states = 10000
"#,
    )
    .expect("valid board profile");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis with multi-state poll succeeds");

    let async_poll = analysis
        .cfg
        .async_poll
        .as_ref()
        .expect("async_poll metadata expected");
    let worker = async_poll
        .functions
        .iter()
        .find(|f| f.name.ends_with("app::worker::poll"))
        .expect("app::worker::poll entry in async_poll");

    let active_steps: Vec<_> = worker.steps.iter().filter(|s| !s.is_panic_arm).collect();
    assert!(
        active_steps.len() >= 3,
        "expected >= 3 active poll steps (states 0, 1, 2), got {:?}",
        worker.steps
    );
    let all_callees: Vec<&str> = active_steps
        .iter()
        .flat_map(|s| s.callees.iter().map(String::as_str))
        .collect();
    for expected in ["step_init", "step_sample", "step_commit"] {
        assert!(
            all_callees.iter().any(|c| c.contains(expected)),
            "missing `{expected}` across active step callees: {all_callees:?}"
        );
    }
    for step in &active_steps {
        let (Some(lo), Some(hi)) = (step.bcet_cycles, step.wcet_cycles) else {
            panic!("expected finite acyclic [bcet, wcet] cycles for step {step:?}");
        };
        assert!(lo <= hi && hi > 0.0, "invalid step bounds [{lo}, {hi}]");
    }
    assert!(
        worker.steps.iter().any(|s| s.is_panic_arm),
        "expected invalid-state panic arm to be separated: {:?}",
        worker.steps
    );
    assert_eq!(
        analysis
            .cfg
            .functions
            .iter()
            .find(|f| f.primary_name == "step_init")
            .and_then(|f| f.wcet.as_ref())
            .map(|w| w.status),
        Some(CfgWcetStatus::Bounded)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
