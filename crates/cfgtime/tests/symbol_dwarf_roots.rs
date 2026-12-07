//! Symbol and DWARF function root recovery in stripped bare-metal Rust ELFs.

mod support;

use std::path::PathBuf;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::loader;
use cfgtime_schema::FunctionKind;
use support::TargetTriple;

fn build_fixture() -> (PathBuf, PathBuf, PathBuf) {
    let dir = support::temp_dir("symbol-roots");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn dwell_symbol_only() -> i32 {{
    11
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn dwell_dwarf_only(value: i32) -> i32 {{
    value.wrapping_mul(3).wrapping_add(1)
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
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
    let binary = support::compile_no_std_elf(
        &dir,
        "roots",
        TargetTriple::X86_64,
        &source,
        "0",
        true,
        &[
            "-C",
            "link-arg=--undefined=dwell_symbol_only",
            "-C",
            "link-arg=--undefined=dwell_dwarf_only",
        ],
    );
    let stripped = dir.join("roots-stripped.elf");
    let _ = support::objcopy_transform(&binary, &stripped, &["--strip-symbol=dwell_dwarf_only"]);
    (dir, binary, stripped)
}

fn cfg_function<'a>(
    program: &'a cfgtime::cfg::ProgramCfg,
    name: &str,
) -> &'a cfgtime::cfg::CfgFunction {
    program
        .functions
        .iter()
        .find(|function| function.primary_name == name)
        .unwrap_or_else(|| panic!("missing CFG function {name}"))
}

#[test]
#[allow(clippy::too_many_lines)]
fn recovers_symbol_and_dwarf_function_roots() {
    let (dir, binary, stripped) = build_fixture();
    let image = loader::load(&binary).expect("fixture must load");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");

    let symbol_function = cfg_function(&analysis.cfg, "dwell_symbol_only");
    let dwarf_function = cfg_function(&analysis.cfg, "dwell_dwarf_only");
    assert_eq!(symbol_function.kind, FunctionKind::Normal);
    assert_eq!(dwarf_function.kind, FunctionKind::Normal);

    let stripped_image = loader::load(&stripped).expect("stripped fixture must load");
    assert!(
        stripped_image
            .symbols
            .iter()
            .all(|symbol| symbol.name != "dwell_dwarf_only"),
        "rust-objcopy must remove the DWARF-only function symbol"
    );
    let dwarf = stripped_image
        .dwarf
        .as_ref()
        .expect("the fixture must retain DWARF");
    let dwarf_entry = dwarf
        .functions
        .iter()
        .find(|function| function.display_name().as_deref() == Some("dwell_dwarf_only"))
        .expect("DWARF subprogram for the stripped function");
    let (low, high) = dwarf_entry
        .primary_range()
        .expect("DWARF subprogram must have a concrete range");

    let stripped_analysis = analyze_with_cfg(&stripped_image, &AnalysisOptions::default())
        .expect("stripped analysis must succeed");
    stripped_analysis
        .cfg
        .ensure_valid()
        .expect("stripped CFG must validate");
    let stripped_symbol = cfg_function(&stripped_analysis.cfg, "dwell_symbol_only");
    let stripped_dwarf = cfg_function(&stripped_analysis.cfg, "dwell_dwarf_only");
    assert_eq!(
        stripped_dwarf.address,
        stripped_image.canonical_address(low)
    );
    assert_eq!(stripped_dwarf.size, high - low);
    assert_eq!(stripped_dwarf.kind, FunctionKind::Normal);

    for function in [stripped_symbol, stripped_dwarf] {
        assert!(
            !stripped_analysis
                .cfg
                .pointer_roots
                .contains(&function.address)
        );
        assert!(!stripped_analysis.cfg.calls.iter().any(|call| {
            call.callee.as_ref() == Some(&function.id) || call.candidates.contains(&function.id)
        }));
    }
    let roots = stripped_analysis.cfg.system_roots(&stripped_image);
    for function in [stripped_symbol, stripped_dwarf] {
        assert!(roots.contains(&function.id));
    }
    let reachable = stripped_analysis
        .cfg
        .reachable_from_system(&stripped_image, false);
    for function in [stripped_symbol, stripped_dwarf] {
        assert!(
            reachable
                .iter()
                .any(|candidate| candidate.id == function.id)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
