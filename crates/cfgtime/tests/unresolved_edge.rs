//! Explicit unresolved-call edges from a volatile non-code data value.

mod support;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::cfg;
use cfgtime::loader;
use cfgtime_schema::Confidence;
use support::TargetTriple;

fn build_fixture() -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir("unresolved-edge");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::panic::PanicInfo;

{}

static mut RAW_TARGET: usize = 0x1234;

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    // SAFETY: Non-executed synthetic address for static CFG inspection only.
    let target = unsafe {{ core::ptr::read_volatile(&raw const RAW_TARGET) }};
    let callee: extern "C" fn() = unsafe {{ core::mem::transmute(target) }};
    callee();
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
        TargetTriple::Riscv64.startup_asm()
    );
    let elf = support::compile_no_std_elf(
        &dir,
        "unresolved",
        TargetTriple::Riscv64,
        &source,
        "0",
        true,
        &[],
    );
    (dir, elf)
}

#[test]
fn emits_explicit_unresolved_call_edges() {
    let (dir, binary) = build_fixture();
    let image = loader::load(&binary).expect("fixture must load");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");

    let diagnostic = analysis
        .cfg
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "unresolved-indirect-call")
        .expect("unresolved indirect call diagnostic");
    let site = diagnostic.site.expect("unresolved call site");
    let caller = diagnostic.function.clone().expect("unresolved caller");

    let unresolved: Vec<_> = analysis
        .cfg
        .calls
        .iter()
        .filter(|call| call.caller == caller && call.site == site && call.unresolved)
        .collect();
    assert_eq!(unresolved.len(), 1, "exactly one unresolved edge");
    let call = unresolved[0];
    assert_eq!(call.caller, caller);
    assert_eq!(call.site, site);
    assert!(!call.tail);
    assert_eq!(call.candidates.as_slice(), &[]);
    assert_eq!(call.confidence, Confidence::Unknown);
    assert_eq!(call.callee, None);
    assert!(
        !analysis
            .cfg
            .calls
            .iter()
            .any(|call| call.site == site && !call.unresolved),
        "unresolved site must not also have a resolved call edge"
    );

    let json = cfg::render_json(&analysis.cfg, None, false).expect("CFG JSON");
    assert!(json.contains("\"unresolved\": true"));

    let _ = std::fs::remove_dir_all(&dir);
}
