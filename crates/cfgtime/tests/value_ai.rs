//! End-to-end integration tests for M1.2 binary value & stack-frame abstract
//! interpretation, dead-branch pruning, and counted-loop `[min_bound, max_bound]`
//! tightening across `riscv64`, `aarch64`, and `x86-64`.

mod support;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgMemoryResolution, CfgWcetStatus};
use cfgtime::loader;
use cfgtime::tdg::{TdgExportOptions, TimeUnit, export_tdg_json};
use serde_json::Value;
use support::TargetTriple;

fn riscv64_bounded_dcache_profile(with_dcache: bool) -> BoardProfile {
    let dcache = if with_dcache {
        r"
[data_cache]
size = 4096
line_bytes = 32
ways = 2
miss_penalty = 10
invalidate_on_call = true
"
    } else {
        ""
    };
    let toml = format!(
        r#"
schema_version = 2
id = "board:riscv64-value-ai-test"
name = "RISC-V 64 Value-AI D-Cache profile"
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
{dcache}
[wcet]
auto_loop_bounds = true
default_loop_bound = 16
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid riscv64 test profile")
}

fn bounded_profile_for(target: TargetTriple) -> BoardProfile {
    let (arch, cpu, flash_start, ram_start) = match target {
        TargetTriple::Riscv64 => ("riscv64", "riscv64-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Riscv32 => ("riscv32", "riscv32-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Aarch64 => ("aarch64", "aarch64-bounded", "0x00100000", "0x20000000"),
        TargetTriple::X86_64 => ("x86-64", "x86-64", "0x00400000", "0x00800000"),
    };
    let toml = format!(
        r#"
schema_version = 2
id = "board:{arch}-loop-bcet"
name = "{arch} loop BCET profile"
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
default_loop_bound = 64
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid profile")
}

#[test]
#[allow(clippy::too_many_lines)]
fn resolves_stack_accesses_for_dcache_and_passes_require_safe() {
    let dir = support::temp_dir("value-ai-stack-dcache");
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

#[inline(never)]
fn leaf_accumulate(a: u64, b: u64) -> u64 {
    let mut scratch = [a, b];
    scratch[0] = scratch[0].wrapping_add(3);
    scratch[1] = scratch[1].wrapping_add(7);
    black_box(scratch[0].wrapping_add(scratch[1]))
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {
    let mut buf = [10_u64; 4];
    for i in 0..4_usize {
        buf[i] = black_box(i as u64).wrapping_mul(2);
    }
    let partial = leaf_accumulate(buf[1], buf[2]);
    partial.wrapping_add(buf[3])
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;
    let elf = support::compile_no_std_elf(
        &dir,
        "stack_dcache",
        TargetTriple::Riscv64,
        source,
        "2",
        true,
        &[],
    );
    let board = riscv64_bounded_dcache_profile(true);
    let image = loader::load(&elf).expect("compiled ELF must load");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board.clone()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect(
        "value_ai stack resolution must clear unresolved D-cache accesses and pass --require-safe",
    );

    let dcache = analysis
        .cfg
        .data_cache
        .as_ref()
        .expect("data cache metadata expected");
    assert!(dcache.memory_accesses > 0, "expected stack memory accesses");
    assert_eq!(
        dcache.unresolved_memory_accesses, 0,
        "expected 0 unresolved D-cache accesses, got {}",
        dcache.unresolved_memory_accesses
    );

    let dmem = analysis
        .cfg
        .data_memory
        .as_ref()
        .expect("data memory metadata expected");
    assert_eq!(dmem.unresolved_accesses, 0);

    let has_stack_resolution = analysis.cfg.functions.iter().any(|func| {
        func.cfg.blocks_by_address.values().any(|node| {
            func.cfg.graph[*node].instructions.iter().any(|insn| {
                insn.memory_accesses
                    .iter()
                    .any(|acc| acc.resolution == CfgMemoryResolution::Stack)
            })
        })
    });
    assert!(
        has_stack_resolution,
        "expected at least one CfgMemoryResolution::Stack access"
    );

    let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata");
    let main_root = wcet
        .roots
        .iter()
        .find(|r| r.name.as_deref() == Some("main"))
        .expect("main root");
    assert_eq!(main_root.status, CfgWcetStatus::Bounded);

    let tdg_json = export_tdg_json(
        &analysis.cfg,
        Some(&board),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Ns),
            artifact_label: Some("stack_dcache.elf".to_owned()),
            ..TdgExportOptions::default()
        },
    )
    .expect("TDG export should succeed");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");
    assert_eq!(doc["nodes"][0]["wcet_kind"], "certified");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn tightens_counted_loop_bcet_across_riscv64_aarch64_and_x86_64() {
    for target in [
        TargetTriple::Riscv64,
        TargetTriple::Aarch64,
        TargetTriple::X86_64,
    ] {
        let dir = support::temp_dir(&format!("value-ai-loop-{}", target.arch_name()));
        let source = format!(
            r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn counted_sum() -> u64 {{
    let mut acc = 0_u64;
    for i in 0..32_u64 {{
        acc = acc.wrapping_add(black_box(i));
    }}
    acc
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {{
    counted_sum()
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
        let elf = support::compile_no_std_elf(&dir, "loop_bcet", target, &source, "1", true, &[]);
        let board = bounded_profile_for(target);
        let board_no_auto = BoardProfile::parse_toml(&format!(
            r#"
schema_version = 2
id = "board:{arch}-no-auto"
arch = "{arch}"
cpu = "{cpu}"
[wcet]
auto_loop_bounds = false
default_loop_bound = 64
max_states = 20000
"#,
            arch = if target == TargetTriple::X86_64 {
                "x86-64"
            } else {
                target.arch_name()
            },
            cpu = match target {
                TargetTriple::Riscv64 => "riscv64-bounded",
                TargetTriple::Aarch64 => "aarch64-bounded",
                TargetTriple::X86_64 => "x86-64",
                TargetTriple::Riscv32 => "riscv32-bounded",
            }
        ))
        .expect("valid no-auto profile");
        let image = loader::load(&elf).expect("ELF loads");
        let baseline = analyze_with_cfg(
            &image,
            &AnalysisOptions {
                board_profile: Some(board_no_auto),
                path_analysis: PathAnalysis::Ipet,
                ..AnalysisOptions::default()
            },
        )
        .expect("baseline analysis succeeds");
        let analysis = analyze_with_cfg(
            &image,
            &AnalysisOptions {
                board_profile: Some(board),
                path_analysis: PathAnalysis::Ipet,
                ..AnalysisOptions::default()
            },
        )
        .expect("analysis succeeds");

        let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata");
        let flow_facts = wcet.flow_facts.as_ref().expect("flow facts");
        assert!(
            flow_facts
                .loops
                .iter()
                .any(|entry| entry.min_bound.is_some_and(|min_b| min_b >= 32)),
            "{}: expected inferred min_bound >= 32, got {:?}",
            target.triple(),
            flow_facts.loops
        );

        let base_func = baseline
            .cfg
            .select(Some("counted_sum"))
            .expect("counted_sum selected")
            .into_iter()
            .next()
            .expect("counted_sum function");
        let base_bcet = base_func.wcet.as_ref().unwrap().bcet_cycles.unwrap();

        let func = analysis
            .cfg
            .select(Some("counted_sum"))
            .expect("counted_sum selected")
            .into_iter()
            .next()
            .expect("counted_sum function");
        let func_wcet = func.wcet.as_ref().expect("counted_sum wcet");
        let cycles = func_wcet.cycles.expect("wcet cycles");
        let bcet = func_wcet.bcet_cycles.expect("bcet cycles");
        assert!(
            bcet <= cycles && bcet > base_bcet * 10.0,
            "{}: expected min_bound to tighten BCET (>10x baseline {base_bcet}), got bcet={bcet} wcet={cycles}",
            target.triple()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn prunes_unreachable_branch_via_value_ai() {
    let dir = support::temp_dir("value-ai-dead-branch");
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
pub extern "C" fn masked_dispatch(x: u64) -> u64 {{
    let idx = x & 3;
    if idx >= 8 {{
        heavy_dead_work()
    }} else {{
        1
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {{
    masked_dispatch(black_box(42))
}}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        TargetTriple::Riscv64.startup_asm()
    );
    // Compile at -O0 so LLVM keeps the masked branch `if (x & 3) >= 8` in machine code
    // while spilling `idx` to a stack slot; value_ai tracks `andi` + stack spill/reload.
    let elf = support::compile_no_std_elf(
        &dir,
        "dead_branch",
        TargetTriple::Riscv64,
        &source,
        "0",
        true,
        &[],
    );
    let board = bounded_profile_for(TargetTriple::Riscv64);
    let image = loader::load(&elf).expect("ELF loads");
    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis succeeds");

    let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata");
    let flow_facts = wcet.flow_facts.as_ref().expect("flow facts");
    let dispatch_fn = analysis.cfg.select(Some("masked_dispatch")).unwrap()[0];
    let dead_fn = analysis.cfg.select(Some("heavy_dead_work")).unwrap()[0];

    let has_dead_branch_fact = flow_facts
        .branches
        .iter()
        .any(|b| b.function == dispatch_fn.id && b.max_count == 0 && b.source.contains("value-ai"));
    assert!(
        has_dead_branch_fact,
        "expected value-ai dead-branch fact on masked_dispatch, got {:?}",
        flow_facts.branches
    );

    let dispatch_cycles = dispatch_fn.wcet.as_ref().unwrap().cycles.unwrap();
    let dead_cycles = dead_fn.wcet.as_ref().unwrap().cycles.unwrap();
    assert!(
        dispatch_cycles < dead_cycles,
        "expected dead branch to be excluded by IPET: dispatch={dispatch_cycles} >= heavy_dead_work={dead_cycles}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
