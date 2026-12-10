//! Multi-ISA integration tests for Optimization #2:
//! interprocedural stack-pointer and pointer/constant argument propagation
//! enabling precise D-Cache resolution for reference-passed stack buffers
//! (`&T` / `&mut T`), interprocedural dead-branch pruning in internal callees,
//! and conservative soundness when call sites pass distinct pointer arguments.

mod support;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgFunction, CfgMemoryResolution, CfgWcetStatus, ProgramCfg};
use cfgtime::loader;
use support::TargetTriple;

fn find_fn<'a>(cfg: &'a ProgramCfg, substr: &str) -> &'a CfgFunction {
    cfg.functions
        .iter()
        .find(|f| {
            f.primary_name.contains(substr)
                || f.demangled_name
                    .as_deref()
                    .is_some_and(|n| n.contains(substr))
        })
        .unwrap_or_else(|| panic!("expected function matching {substr}"))
}

fn dcache_profile_for(target: TargetTriple, abstract_dcache: bool) -> BoardProfile {
    let (arch, cpu, flash_start, ram_start) = match target {
        TargetTriple::Riscv64 => ("riscv64", "riscv64-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Riscv32 => ("riscv32", "riscv32-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Aarch64 => ("aarch64", "aarch64-bounded", "0x00100000", "0x20000000"),
        TargetTriple::X86_64 => ("x86-64", "x86-64", "0x00400000", "0x00800000"),
    };
    let analysis_line = if abstract_dcache {
        "analysis = \"abstract\"\n"
    } else {
        ""
    };
    let toml = format!(
        r#"
schema_version = 2
id = "board:{arch}-opt2-dcache"
name = "{arch} Opt2 Interproc D-Cache profile"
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
data_width_bytes = 8
data_read_wait_states = 1
data_write_wait_states = 1

[data_cache]
{analysis_line}size = 4096
line_bytes = 32
ways = 2
miss_penalty = 10
invalidate_on_call = true

[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid opt2 dcache test profile")
}

#[test]
#[allow(clippy::too_many_lines)]
fn resolves_multilevel_stack_reference_params_for_dcache_under_require_safe() {
    let dir = support::temp_dir("opt2-rv64-multilevel-ref-dcache");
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
fn leaf_accum(buf: &mut [u64; 2], bias: u64) -> u64 {
    let a = buf[0].wrapping_add(bias);
    let b = buf[1].wrapping_add(bias ^ 0x55);
    buf[0] = a;
    buf[1] = b;
    a.wrapping_add(b)
}

#[inline(never)]
fn mid_update(buf: &mut [u64; 2], delta: u64) -> u64 {
    buf[0] = buf[0].wrapping_add(delta);
    buf[1] = buf[1].wrapping_add(delta.wrapping_mul(3));
    leaf_accum(buf, delta.wrapping_add(1))
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {
    let mut buf = [black_box(11_u64), black_box(22_u64)];
    let total = mid_update(&mut buf, 4);
    total.wrapping_add(buf[0]).wrapping_add(buf[1])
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
        "rv64_multilevel_ref",
        TargetTriple::Riscv64,
        source,
        "2",
        true,
        &[],
    );
    let board = dcache_profile_for(TargetTriple::Riscv64, true);
    let image = loader::load(&elf).expect("compiled ELF must load");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("two-level stack reference parameters must resolve cleanly under --require-safe");

    let dcache = analysis
        .cfg
        .data_cache
        .as_ref()
        .expect("data cache metadata expected");
    assert!(dcache.memory_accesses > 0, "expected D-cache accesses");
    assert_eq!(
        dcache.unresolved_memory_accesses, 0,
        "expected 0 unresolved D-cache accesses across main -> mid_update -> leaf_accum, got {}",
        dcache.unresolved_memory_accesses
    );

    let dmem = analysis
        .cfg
        .data_memory
        .as_ref()
        .expect("data memory metadata expected");
    assert_eq!(dmem.unresolved_accesses, 0);

    for fn_substr in ["mid_update", "leaf_accum"] {
        let func = find_fn(&analysis.cfg, fn_substr);
        let stack_resolved = func
            .cfg
            .blocks_by_address
            .values()
            .flat_map(|node| func.cfg.graph[*node].instructions.iter())
            .flat_map(|insn| insn.memory_accesses.iter())
            .filter(|acc| acc.resolution == CfgMemoryResolution::Stack && acc.address.is_some())
            .count();
        assert!(
            stack_resolved > 0,
            "expected resolved stack accesses inside {fn_substr} via propagated caller pointer"
        );
    }

    let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata");
    let main_root = wcet
        .roots
        .iter()
        .find(|r| r.name.as_deref() == Some("main"))
        .expect("main root");
    assert_eq!(main_root.status, CfgWcetStatus::Bounded);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn aarch64_resolves_reference_passed_stack_struct_for_dcache() {
    let dir = support::temp_dir("opt2-aarch64-ref-dcache");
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
    "    adrp x0, _stack_top",
    "    add  x0, x0, :lo12:_stack_top",
    "    mov  sp, x0",
    "    b main",
);

#[repr(C)]
struct Pair {
    lo: u64,
    hi: u64,
}

#[inline(never)]
fn update_pair(pair: &mut Pair, addend: u64) -> u64 {
    pair.lo = pair.lo.wrapping_add(addend);
    pair.hi = pair.hi.wrapping_add(addend.wrapping_mul(5));
    pair.lo.wrapping_add(pair.hi)
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {
    let mut pair = Pair {
        lo: black_box(7),
        hi: black_box(13),
    };
    let sum = update_pair(&mut pair, 9);
    sum.wrapping_add(pair.lo)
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
        "aarch64_ref_pair",
        TargetTriple::Aarch64,
        source,
        "2",
        true,
        &[],
    );
    let board = dcache_profile_for(TargetTriple::Aarch64, true);
    let image = loader::load(&elf).expect("compiled AArch64 ELF must load");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("AArch64 reference-passed stack struct must resolve under --require-safe");

    let dcache = analysis
        .cfg
        .data_cache
        .as_ref()
        .expect("data cache metadata expected");
    assert!(dcache.memory_accesses > 0);
    assert_eq!(
        dcache.unresolved_memory_accesses, 0,
        "expected 0 unresolved D-cache accesses on AArch64, got {}",
        dcache.unresolved_memory_accesses
    );

    let update_fn = find_fn(&analysis.cfg, "update_pair");
    let update_stack_hits = update_fn
        .cfg
        .blocks_by_address
        .values()
        .flat_map(|node| update_fn.cfg.graph[*node].instructions.iter())
        .flat_map(|insn| insn.memory_accesses.iter())
        .filter(|acc| acc.resolution == CfgMemoryResolution::Stack && acc.address.is_some())
        .count();
    assert!(
        update_stack_hits > 0,
        "expected resolved stack accesses inside AArch64 update_pair"
    );

    let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata");
    let main_root = wcet
        .roots
        .iter()
        .find(|r| r.name.as_deref() == Some("main"))
        .expect("main root");
    assert_eq!(main_root.status, CfgWcetStatus::Bounded);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn interproc_const_arg_prunes_dead_callee_branch_and_stays_sound_on_ambiguous_callers() {
    // Part A: single-value constant argument propagated to an internal callee
    // must prune an infeasible heavy branch inside that callee.
    let dir_prune = support::temp_dir("opt2-rv64-const-arg-prune");
    let source_prune = r#"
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
fn heavy_unreachable(mut x: u64) -> u64 {
    x = x.wrapping_mul(3).wrapping_add(black_box(1));
    x = x.wrapping_mul(5).wrapping_add(black_box(2));
    x = x.wrapping_mul(7).wrapping_add(black_box(3));
    x = x.wrapping_mul(11).wrapping_add(black_box(4));
    x = x.wrapping_mul(13).wrapping_add(black_box(5));
    x = x.wrapping_mul(17).wrapping_add(black_box(6));
    x = x.wrapping_mul(19).wrapping_add(black_box(7));
    x = x.wrapping_mul(23).wrapping_add(black_box(8));
    x = x.wrapping_mul(29).wrapping_add(black_box(9));
    x = x.wrapping_mul(31).wrapping_add(black_box(10));
    x
}

#[inline(never)]
fn dispatch_mode(mode: u64, x: u64) -> u64 {
    if mode >= 8 {
        heavy_unreachable(x)
    } else {
        x.wrapping_add(mode)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {
    let input = black_box(42_u64);
    dispatch_mode(2, input)
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

    let elf_prune = support::compile_no_std_elf(
        &dir_prune,
        "rv64_const_arg_prune",
        TargetTriple::Riscv64,
        source_prune,
        "0",
        true,
        &[],
    );
    let image_prune = loader::load(&elf_prune).expect("compiled ELF must load");
    let analysis_prune = analyze_with_cfg(
        &image_prune,
        &AnalysisOptions {
            board_profile: Some(dcache_profile_for(TargetTriple::Riscv64, false)),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("const-arg pruning analysis should succeed");

    let wcet = analysis_prune.cfg.wcet.as_ref().expect("wcet metadata");
    let flow_facts = wcet.flow_facts.as_ref().expect("flow facts");
    let heavy_fn = find_fn(&analysis_prune.cfg, "heavy_unreachable");
    let dispatch_fn = find_fn(&analysis_prune.cfg, "dispatch_mode");
    let main_fn = find_fn(&analysis_prune.cfg, "main");
    assert!(
        flow_facts.branches.iter().any(|b| {
            b.function == dispatch_fn.id && b.max_count == 0 && b.source.contains("value-ai")
        }),
        "expected value-ai interproc dead-branch fact on dispatch_mode, got {:?}",
        flow_facts.branches
    );
    let heavy_wcet = heavy_fn
        .wcet
        .as_ref()
        .and_then(|w| w.cycles)
        .expect("heavy_unreachable wcet");
    let dispatch_wcet = dispatch_fn
        .wcet
        .as_ref()
        .and_then(|w| w.cycles)
        .expect("dispatch_mode wcet");
    let main_wcet = main_fn
        .wcet
        .as_ref()
        .and_then(|w| w.cycles)
        .expect("main wcet");
    assert!(
        dispatch_wcet < heavy_wcet,
        "interprocedural const-arg propagation should prune heavy_unreachable from dispatch_mode: dispatch={dispatch_wcet}, heavy={heavy_wcet}"
    );
    assert!(
        main_wcet < heavy_wcet,
        "main WCET should exclude pruned heavy_unreachable: main={main_wcet}, heavy={heavy_wcet}"
    );
    let _ = std::fs::remove_dir_all(&dir_prune);

    // Part B: two distinct call sites passing different stack variable pointers
    // must join conservatively instead of falsely pinning the parameter to one address.
    let dir_ambig = support::temp_dir("opt2-rv64-ambiguous-ptr");
    let source_ambig = r#"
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
fn read_ambiguous(p: &u64) -> u64 {
    (*p).wrapping_add(1)
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u64 {
    let a = black_box(10_u64);
    let b = black_box(20_u64);
    let first = read_ambiguous(&a);
    let second = read_ambiguous(&b);
    first.wrapping_add(second)
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

    let elf_ambig = support::compile_no_std_elf(
        &dir_ambig,
        "rv64_ambiguous_ptr",
        TargetTriple::Riscv64,
        source_ambig,
        "2",
        true,
        &[],
    );
    let image_ambig = loader::load(&elf_ambig).expect("compiled ELF must load");
    let analysis_ambig = analyze_with_cfg(
        &image_ambig,
        &AnalysisOptions {
            board_profile: Some(dcache_profile_for(TargetTriple::Riscv64, true)),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("ambiguous pointer analysis should succeed conservatively");

    let read_fn = find_fn(&analysis_ambig.cfg, "read_ambiguous");
    let unresolved_in_callee = read_fn
        .cfg
        .blocks_by_address
        .values()
        .flat_map(|node| read_fn.cfg.graph[*node].instructions.iter())
        .flat_map(|insn| insn.memory_accesses.iter())
        .filter(|acc| acc.address.is_none())
        .count();
    assert!(
        unresolved_in_callee > 0,
        "ambiguous pointer parameter across two call sites must stay conservatively unresolved"
    );

    let _ = std::fs::remove_dir_all(&dir_ambig);
}
