//! Stripped-image prologue heuristics for bare-metal Rust binaries.

mod support;

use std::path::PathBuf;

use cfgtime::analysis::{AnalysisOptions, analyze};
use cfgtime::loader;
use support::TargetTriple;

fn build_fixture() -> (PathBuf, PathBuf, PathBuf) {
    let dir = support::temp_dir("stripped");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn worker(x: u64) -> u64 {{
    let y = black_box(x).wrapping_mul(3);
    black_box(y)
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    let res = worker(black_box(7));
    black_box(res);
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
        TargetTriple::X86_64.startup_asm()
    );
    let full = support::compile_no_std_elf(
        &dir,
        "full",
        TargetTriple::X86_64,
        &source,
        "0",
        true,
        &["-C", "force-frame-pointers=yes"],
    );
    let stripped = dir.join("stripped.elf");
    let _ = support::objcopy_transform(&full, &stripped, &["--strip-all"]);
    (dir, full, stripped)
}

#[test]
fn recovers_prologues_in_stripped_bare_metal_rust_binary() {
    let (dir, full, stripped) = build_fixture();
    let full_image = loader::load(&full).expect("full fixture must load");
    let worker_address = full_image
        .symbols
        .iter()
        .find(|symbol| symbol.name == "worker")
        .expect("worker symbol")
        .canonical_address;
    let main_address = full_image
        .symbols
        .iter()
        .find(|symbol| symbol.name == "main")
        .expect("main symbol")
        .canonical_address;

    let stripped_image = loader::load(&stripped).expect("stripped fixture must load");
    assert!(
        !stripped_image
            .symbols
            .iter()
            .any(|symbol| matches!(symbol.name.as_str(), "worker" | "main")),
        "fixture still has local function symbols"
    );
    let program = analyze(&stripped_image, &AnalysisOptions::default())
        .expect("stripped analysis must succeed");
    program.ensure_valid().expect("CFG must validate");

    assert!(
        program
            .functions
            .iter()
            .any(|function| function.address == worker_address),
        "worker prologue was not discovered"
    );
    assert!(
        program
            .functions
            .iter()
            .any(|function| function.address == main_address),
        "main prologue was not discovered"
    );
    assert!(
        program
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "stripped-heuristic-seeds"),
        "missing stripped-image heuristic diagnostic"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
