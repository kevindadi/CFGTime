//! End-to-end integration tests for Optimization #1:
//! - Edge-sensitive branch refinement + threshold widening/narrowing in `value_ai`
//! - Parameter-rooted & `.rev()` two-pointer Rust slice iterators without `default_loop_bound`
//! - Callee-saved induction variables surviving calls inside loops (RISC-V 64 & `AArch64`)

mod support;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::CfgWcetStatus;
use cfgtime::loader;
use support::TargetTriple;

fn no_default_bound_profile(arch: &str, cpu: &str) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:{arch}-auto-loop"
name = "{arch} Strict Auto-Loop Profile"
arch = "{arch}"
cpu = "{cpu}"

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

[wcet]
auto_loop_bounds = true
"#
    ))
    .expect("valid profile without default_loop_bound")
}

const RV64_SLICE_AND_CALL_SOURCE: &str = r#"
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
pub extern "C" fn transform(x: u32) -> u32 {
    black_box(x.wrapping_mul(5).wrapping_add(3))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn sum_slice_param(arr: &[u32; 8]) -> u32 {
    let mut acc = 0_u32;
    for &x in arr.iter() {
        acc = acc.wrapping_add(x);
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn sum_slice_rev(arr: &[u32; 8]) -> u32 {
    let mut acc = 0_u32;
    for &x in arr.iter().rev() {
        acc = acc.wrapping_add(x);
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn loop_with_helper_call(arr: &[u32; 8]) -> u32 {
    let mut acc = 0_u32;
    for &x in arr.iter() {
        acc = acc.wrapping_add(transform(x));
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let data = black_box([1_u32, 2, 3, 4, 5, 6, 7, 8]);
    let a = sum_slice_param(&data) as u64;
    let b = sum_slice_rev(&data) as u64;
    let c = loop_with_helper_call(&data) as u64;
    black_box(a + b + c)
}
"#;

const AARCH64_SLICE_AND_CALL_SOURCE: &str = r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    ldr x0, =_stack_top",
    "    mov sp, x0",
    "    b main",
);

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn transform(x: u32) -> u32 {
    black_box(x.wrapping_mul(5).wrapping_add(3))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn loop_with_helper_call(arr: &[u32; 8]) -> u32 {
    let mut acc = 0_u32;
    for &x in arr.iter() {
        acc = acc.wrapping_add(transform(x));
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let data = black_box([1_u32, 2, 3, 4, 5, 6, 7, 8]);
    black_box(loop_with_helper_call(&data) as u64)
}
"#;

const EDGE_REFINE_SOURCE: &str = r#"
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
pub extern "C" fn heavy_unreachable_fallback(x: u64) -> u64 {
    let mut acc = x;
    let mut i = 0_u64;
    while i < 64 {
        acc = acc.wrapping_mul(7).wrapping_add(i);
        i += 1;
    }
    black_box(acc)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn guarded_dispatch(idx: u64) -> u64 {
    if idx < 8 {
        // After edge refinement, `idx in [0, 7]`; checking `idx >= 16` is
        // statically impossible even though `idx` arrived as an unknown parameter.
        let v = idx.wrapping_add(2);
        if black_box(false) {
            return 0;
        }
        if v >= 16 {
            return heavy_unreachable_fallback(v);
        }
        v.wrapping_mul(3)
    } else {
        1
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    guarded_dispatch(black_box(3))
}
"#;

#[test]
fn auto_bounds_rust_slice_iter_and_callee_saved_call_loops_without_default_bound() {
    let dir = support::temp_dir("opt1_rv64_slices");
    let elf = support::compile_no_std_elf(
        &dir,
        "rv64_slices",
        TargetTriple::Riscv64,
        RV64_SLICE_AND_CALL_SOURCE,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load ELF");
    let output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(no_default_bound_profile("riscv64", "riscv64-bounded")),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("slice iterators & call loops must pass --require-safe without default_loop_bound");

    for name in [
        "sum_slice_param",
        "sum_slice_rev",
        "loop_with_helper_call",
        "main",
    ] {
        let func = output
            .cfg
            .functions
            .iter()
            .find(|f| f.primary_name == name)
            .unwrap_or_else(|| panic!("missing function `{name}`"));
        let wcet = func.wcet.as_ref().expect("wcet");
        assert_eq!(
            wcet.status,
            CfgWcetStatus::Bounded,
            "expected `{name}` to be auto-bounded without default_loop_bound"
        );
        let lo = wcet.bcet_cycles.expect("bcet");
        let hi = wcet.cycles.expect("wcet");
        assert!(lo > 0.0 && lo <= hi, "invalid [{lo}, {hi}] for `{name}`");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_callee_saved_call_and_slice_loops_pass_require_safe() {
    let dir = support::temp_dir("opt1_aarch64_slices");
    let elf = support::compile_no_std_elf(
        &dir,
        "a64_slices",
        TargetTriple::Aarch64,
        AARCH64_SLICE_AND_CALL_SOURCE,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load AArch64 ELF");
    let output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(no_default_bound_profile("aarch64", "aarch64-bounded")),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("AArch64 slice call loop must pass --require-safe without default_loop_bound");

    let func = output
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "loop_with_helper_call")
        .expect("loop_with_helper_call");
    let wcet = func.wcet.as_ref().expect("wcet");
    assert_eq!(wcet.status, CfgWcetStatus::Bounded);
    assert!(wcet.bcet_cycles.expect("bcet") <= wcet.cycles.expect("wcet"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn edge_refinement_prunes_redundant_bounds_guard_after_range_check() {
    let dir = support::temp_dir("opt1_edge_refine");
    let elf = support::compile_no_std_elf(
        &dir,
        "edge_refine",
        TargetTriple::Riscv64,
        EDGE_REFINE_SOURCE,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load ELF");
    let output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(no_default_bound_profile("riscv64", "riscv64-bounded")),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("guarded_dispatch must pass --require-safe");

    let dispatch = output
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "guarded_dispatch")
        .expect("guarded_dispatch");
    let dispatch_hi = dispatch.wcet.as_ref().expect("wcet").cycles.expect("wcet");
    let fallback_hi = output
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "heavy_unreachable_fallback")
        .and_then(|f| f.wcet.as_ref())
        .and_then(|w| w.cycles)
        .unwrap_or(100.0);
    // Because `v = idx + 2` with `idx < 8` cannot reach `>= 16`, `guarded_dispatch`
    // must exclude the 64-iteration `heavy_unreachable_fallback` from its WCET!
    assert!(
        dispatch_hi < fallback_hi,
        "expected edge refinement to prune heavy fallback (dispatch={dispatch_hi} vs fallback={fallback_hi})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
