//! Dynamic PLT/GOT import resolution in bare-metal Rust binaries.

mod support;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::cfg;
use cfgtime::loader;
use cfgtime_schema::FunctionKind;
use support::TargetTriple;

fn build_import_fixture() -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir("imports");
    let stub_src = r"
#![no_std]
#[unsafe(no_mangle)]
pub extern 'C' fn malloc(_size: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub extern 'C' fn realloc(_ptr: *mut u8, _size: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub extern 'C' fn free(_ptr: *mut u8) {}
";
    let stub_src = stub_src.replace('\'', "\"");
    let stub_obj = support::compile_no_std_obj(
        &dir,
        "stub",
        TargetTriple::X86_64,
        &stub_src,
        "1",
        false,
        &["-C", "relocation-model=pic"],
    );
    let stub_so = dir.join("liballocatorstub.so");
    support::run_lld_gnu(&[
        "-shared",
        "-soname=liballocatorstub.so",
        "-o",
        stub_so.to_str().unwrap(),
        stub_obj.to_str().unwrap(),
    ]);

    let main_src = r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn realloc(ptr: *mut u8, size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    // SAFETY: Linked against the local stub shared library for ELF import inspection.
    unsafe {
        let first = black_box(malloc(black_box(16)));
        let second = black_box(realloc(first, black_box(32)));
        free(black_box(second));
    }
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
    let main_obj = support::compile_no_std_obj(
        &dir,
        "imports_main",
        TargetTriple::X86_64,
        main_src,
        "1",
        true,
        &["-C", "relocation-model=pic"],
    );
    let shared = dir.join("imports.so");
    support::run_lld_gnu(&[
        "-shared",
        "-z",
        "now",
        "-e",
        "main",
        "-o",
        shared.to_str().unwrap(),
        main_obj.to_str().unwrap(),
        stub_so.to_str().unwrap(),
    ]);
    (dir, shared)
}

#[test]
fn resolves_dynamic_imports_as_external_functions() {
    let (dir, binary) = build_import_fixture();
    let image = loader::load(&binary).expect("fixture must load");
    let has_import = |name: &str| {
        image.imported_slots.values().any(|n| n == name)
            || image.sections.iter().any(|s| s.name == ".plt")
                && image.symbols.iter().any(|sym| sym.name == name)
    };
    assert!(
        has_import("malloc"),
        "malloc must be an imported slot or PLT"
    );
    assert!(has_import("free"), "free must be an imported slot or PLT");

    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");
    let main = analysis
        .cfg
        .functions
        .iter()
        .find(|function| function.primary_name == "main")
        .expect("main function");

    for import in ["malloc", "realloc", "free"] {
        let external = analysis
            .cfg
            .functions
            .iter()
            .find(|function| {
                function.kind == FunctionKind::External && function.primary_name == import
            })
            .unwrap_or_else(|| panic!("missing external function for {import}"));
        let called = analysis
            .cfg
            .calls
            .iter()
            .any(|call| call.caller == main.id && call.callee.as_ref() == Some(&external.id));
        assert!(called, "main should call external {import}");
    }
    assert!(
        !analysis.cfg.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "unresolved-indirect-call"
                && diagnostic.function.as_ref() == Some(&main.id)
        }),
        "dynamic import calls in main must be resolved"
    );

    let json = cfg::render_json(&analysis.cfg, None, false).expect("CFG JSON");
    assert!(json.contains("\"kind\": \"external\""));

    let _ = std::fs::remove_dir_all(&dir);
}
