//! Interprocedural function-pointer, Rust trait-object vtable, dense jump-table,
//! and exception-vector resolution tests across RISC-V 32/64, `AArch64`, and x86-64.

mod support;

use std::fmt::Write as _;
use std::path::Path;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::cfg::CfgEdgeKind;
use cfgtime::loader;
use petgraph::visit::IntoEdgeReferences;
use support::TargetTriple;

fn switch_source(target: TargetTriple, cases: usize) -> String {
    let mut body = String::new();
    for index in 0..cases {
        let _ = writeln!(body, "        {index} => black_box({}),", index * 3 + 7);
    }
    format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

static mut CASE_INDEX: usize = 0;

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn dispatch_switch(value: usize) -> usize {{
    match value {{
{body}
        _ => 1,
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    // SAFETY: Static switch index for jump-table recovery test.
    let v = unsafe {{ core::ptr::read_volatile(&raw const CASE_INDEX) }};
    black_box(dispatch_switch(v));
    loop {{
        core::hint::spin_loop();
    }}
}}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        target.startup_asm()
    )
}

fn assert_jump_table_resolved(binary: &Path, minimum_edges: usize) {
    let image = loader::load(binary).expect("fixture must load");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");

    let dispatch = analysis
        .cfg
        .functions
        .iter()
        .find(|function| function.primary_name == "dispatch_switch")
        .expect("dispatch_switch function");
    assert!(
        !analysis.cfg.diagnostics.iter().any(|diagnostic| {
            (diagnostic.code == "unresolved-indirect-call"
                || diagnostic.code == "unresolved-indirect-jump")
                && diagnostic.function.as_ref() == Some(&dispatch.id)
        }),
        "jump table in dispatch_switch must not remain unresolved: {:?}",
        analysis.cfg.diagnostics
    );

    let indirect_edges = dispatch
        .cfg
        .graph
        .edge_references()
        .filter(|edge| matches!(edge.weight().kind, CfgEdgeKind::Branch | CfgEdgeKind::Jump))
        .count();
    assert!(
        indirect_edges >= minimum_edges,
        "expected >= {minimum_edges} CFG branch/jump edges in dispatch_switch, got {indirect_edges}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn resolves_function_pointer_forwarding_and_vtable_dispatch() {
    for target in [
        TargetTriple::X86_64,
        TargetTriple::Aarch64,
        TargetTriple::Riscv64,
        TargetTriple::Riscv32,
    ] {
        for opt in ["0", "2"] {
            let dir = support::temp_dir(&format!("vtable-{}-O{opt}", target.arch_name()));
            let source = format!(
                r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

trait Worker: Sync {{
    fn work(&self) -> u32;
}}

struct Alpha;
impl Worker for Alpha {{
    #[inline(never)]
    fn work(&self) -> u32 {{
        black_box(101)
    }}
}}

struct Beta;
impl Worker for Beta {{
    #[inline(never)]
    fn work(&self) -> u32 {{
        black_box(202)
    }}
}}

static WORKERS: [&'static dyn Worker; 2] = [&Alpha, &Beta];

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn fn_target() {{
    black_box(42u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn call_fp(f: extern "C" fn()) {{
    f();
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn call_trait(w: &dyn Worker) -> u32 {{
    w.work()
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    call_fp(fn_target);
    let idx = black_box(0usize) & 1;
    black_box(call_trait(WORKERS[idx]));
    loop {{
        core::hint::spin_loop();
    }}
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
            let elf = support::compile_no_std_elf(
                &dir,
                "vtable_dispatch",
                target,
                &source,
                opt,
                true,
                &[],
            );
            let image = loader::load(&elf).expect("fixture must load");
            let analysis = analyze_with_cfg(&image, &AnalysisOptions::default())
                .expect("analysis must succeed");
            analysis.cfg.ensure_valid().expect("CFG must validate");

            let call_fp_fn = analysis
                .cfg
                .functions
                .iter()
                .find(|function| function.primary_name == "call_fp")
                .expect("call_fp");
            let call_trait_fn = analysis
                .cfg
                .functions
                .iter()
                .find(|function| function.primary_name == "call_trait")
                .expect("call_trait");
            assert!(
                !analysis.cfg.diagnostics.iter().any(|d| {
                    (d.code == "unresolved-indirect-call" || d.code == "unresolved-indirect-jump")
                        && (d.function.as_ref() == Some(&call_fp_fn.id)
                            || d.function.as_ref() == Some(&call_trait_fn.id))
                }),
                "unresolved indirect call in call_fp/call_trait on {} -O{opt}: {:?}",
                target.triple(),
                analysis.cfg.diagnostics
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[test]
fn resolves_dense_match_jump_tables_across_architectures() {
    for target in [
        TargetTriple::X86_64,
        TargetTriple::Aarch64,
        TargetTriple::Riscv64,
        TargetTriple::Riscv32,
    ] {
        for cases in [8usize, 20usize] {
            let dir = support::temp_dir(&format!("switch-{}-{cases}", target.arch_name()));
            let source = switch_source(target, cases);
            let elf =
                support::compile_no_std_elf(&dir, "switch_table", target, &source, "2", true, &[]);
            assert_jump_table_resolved(&elf, 4);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn recovers_aarch64_exception_vector_and_riscv_trap_roots() {
    // AArch64 .vectors
    {
        let dir = support::temp_dir("vec-aarch64");
        let source = r#"
#![no_std]
#![no_main]

use core::arch::global_asm;
use core::panic::PanicInfo;

global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    "_start:",
    "    adrp x0, _stack_top",
    "    add x0, x0, :lo12:_stack_top",
    "    mov sp, x0",
    "    bl main",
    "1: wfi",
    "   b 1b",
    ".section .vectors, \"ax\"",
    ".balign 2048",
    ".globl _vectors",
    "_vectors:",
    "    b sync_handler",
    "    .balign 128",
    "    b irq_handler",
    "    .balign 128",
);

#[unsafe(no_mangle)]
pub extern "C" fn sync_handler() -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn irq_handler() -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    loop {
        core::hint::spin_loop();
    }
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
            "vectors_aarch64",
            TargetTriple::Aarch64,
            source,
            "1",
            true,
            &[],
        );
        let image = loader::load(&elf).expect("load AArch64 vectors ELF");
        let analysis =
            analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
        let root_names: Vec<&str> = analysis
            .cfg
            .roots
            .iter()
            .filter_map(|root| root.name.as_deref())
            .collect();
        assert!(root_names.contains(&"sync_handler"));
        assert!(root_names.contains(&"irq_handler"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // RISC-V .trap
    {
        let dir = support::temp_dir("vec-riscv64");
        let source = r#"
#![no_std]
#![no_main]

use core::arch::global_asm;
use core::panic::PanicInfo;

global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    "_start:",
    "    la sp, _stack_top",
    "    call main",
    "1: wfi",
    "   j 1b",
    ".section .trap, \"ax\"",
    ".balign 4",
    ".globl _trap",
    "_trap:",
    "    j riscv_trap_handler",
);

#[unsafe(no_mangle)]
pub extern "C" fn riscv_trap_handler() -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    loop {
        core::hint::spin_loop();
    }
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
            "vectors_riscv64",
            TargetTriple::Riscv64,
            source,
            "1",
            true,
            &[],
        );
        let image = loader::load(&elf).expect("load RISC-V trap ELF");
        let analysis =
            analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
        let root_names: Vec<&str> = analysis
            .cfg
            .roots
            .iter()
            .filter_map(|root| root.name.as_deref())
            .collect();
        assert!(root_names.contains(&"riscv_trap_handler"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
