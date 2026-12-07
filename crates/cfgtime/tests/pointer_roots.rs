//! Global function-pointer table root recovery in bare-metal Rust.

mod support;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::loader;
use cfgtime_schema::FunctionId;
use support::TargetTriple;

fn function_id(program: &cfgtime::cfg::ProgramCfg, name: &str) -> FunctionId {
    program
        .functions
        .iter()
        .find(|function| function.primary_name == name)
        .unwrap_or_else(|| panic!("missing function {name}"))
        .id
        .clone()
}

fn build_fixture(target: TargetTriple) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir(&format!("pointer-roots-{}", target.arch_name()));
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn table_entry_a() {{
    black_box(11u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn table_entry_b() {{
    black_box(22u32);
}}

static CALLBACK_TABLE: [Option<extern "C" fn()>; 3] =
    [Some(table_entry_a), Some(table_entry_b), None];

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn touch_callback_table() {{
    black_box(&CALLBACK_TABLE);
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    touch_callback_table();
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
    let elf = support::compile_no_std_elf(&dir, "pointer_roots", target, &source, "0", true, &[]);
    (dir, elf)
}

#[test]
fn recovers_global_function_pointer_roots() {
    for target in [TargetTriple::Riscv64, TargetTriple::Aarch64] {
        let (dir, binary) = build_fixture(target);
        let image = loader::load(&binary).expect("fixture must load");
        let analysis =
            analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
        analysis.cfg.ensure_valid().expect("CFG must validate");

        assert!(
            analysis
                .cfg
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "pointer-roots"),
            "global pointer roots should be reported on {}",
            target.triple()
        );

        let table_entries = ["table_entry_a", "table_entry_b"];
        for entry in table_entries {
            let function = analysis
                .cfg
                .functions
                .iter()
                .find(|function| function.primary_name == entry)
                .expect("table entry function");
            assert!(
                analysis.cfg.pointer_roots.contains(&function.address),
                "missing pointer root for {entry}"
            );
            assert!(
                !analysis.cfg.calls.iter().any(|call| {
                    call.callee.as_ref() == Some(&function.id)
                        || call.candidates.contains(&function.id)
                }),
                "{entry} must only be reachable through the pointer table"
            );
        }

        let roots = analysis.cfg.system_roots(&image);
        for name in table_entries {
            let id = function_id(&analysis.cfg, name);
            assert!(roots.contains(&id), "missing system root for {name}");
        }
        let reachable = analysis.cfg.reachable_from_system(&image, false);
        for name in table_entries {
            let id = function_id(&analysis.cfg, name);
            assert!(
                reachable.iter().any(|function| function.id == id),
                "system reachability must keep pointer root {name}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
