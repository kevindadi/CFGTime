//! Computed indirect-call targets: indexed dispatch tables, returned function
//! pointers, global struct fields, and stack-slot function pointers in `no_std` Rust.

mod support;

use std::collections::BTreeSet;
use std::path::Path;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::cfg::{CfgCallSite, ProgramCfg};
use cfgtime::loader;
use cfgtime_schema::FunctionId;
use support::TargetTriple;

fn build_fixture(target: TargetTriple) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir(&format!("computed-indirect-{}", target.arch_name()));
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

static mut SELECTOR: usize = 0;

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_a() {{
    black_box(1u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_b() {{
    black_box(2u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_c() {{
    black_box(3u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_d() {{
    black_box(4u32);
}}

#[unsafe(no_mangle)]
static COMMANDS: [extern "C" fn(); 4] = [cmd_a, cmd_b, cmd_c, cmd_d];

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn ret_a() {{
    black_box(10u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn ret_b() {{
    black_box(20u32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn get_one() -> extern "C" fn() {{
    ret_a
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn pick(value: usize) -> extern "C" fn() {{
    if value != 0 {{ ret_a }} else {{ ret_b }}
}}

#[repr(C)]
pub struct Ops {{
    pub run: extern "C" fn(),
    pub value: i32,
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn field_run() {{
    black_box(30u32);
}}

#[unsafe(no_mangle)]
static mut GLOBAL_OPS: Ops = Ops {{ run: field_run, value: 1 }};

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    // SAFETY: Read-only static dispatch targets for CFG analysis.
    let sel = unsafe {{ core::ptr::read_volatile(&raw const SELECTOR) }};
    COMMANDS[sel & 3]();
    get_one()();
    pick(sel)();
    let ops_ptr = unsafe {{ core::ptr::read_volatile(&raw const GLOBAL_OPS.run) }};
    ops_ptr();
    let mut local: extern "C" fn() = field_run;
    if sel == usize::MAX {{
        local = field_run;
    }}
    local();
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
    let elf =
        support::compile_no_std_elf(&dir, "computed_indirect", target, &source, "0", true, &[]);
    (dir, elf)
}

fn function_id(cfg: &ProgramCfg, name: &str) -> FunctionId {
    cfg.functions
        .iter()
        .find(|function| function.primary_name == name)
        .unwrap_or_else(|| panic!("missing function {name}"))
        .id
        .clone()
}

fn call_target_names(cfg: &ProgramCfg, call: &CfgCallSite) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    if let Some(target) = &call.target_function
        && let Some(function) = cfg.function(target)
    {
        names.insert(function.primary_name.clone());
    }
    for candidate in &call.candidates {
        if let Some(target) = &candidate.target_function
            && let Some(function) = cfg.function(target)
        {
            names.insert(function.primary_name.clone());
        }
    }
    names
}

fn indirect_calls<'a>(cfg: &'a ProgramCfg, caller: &str) -> Vec<&'a CfgCallSite> {
    let function = cfg
        .functions
        .iter()
        .find(|function| function.primary_name == caller)
        .unwrap_or_else(|| panic!("missing caller {caller}"));
    function
        .cfg
        .blocks_by_address
        .values()
        .flat_map(|node| function.cfg.graph[*node].calls.iter())
        .chain(function.cfg.recovered_calls.iter())
        .filter(|call| !call.direct)
        .collect()
}

fn assert_computed_calls(dir: &Path, binary: &Path) {
    let image = loader::load(binary).expect("fixture must load");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");
    let calls = indirect_calls(&analysis.cfg, "main");

    let table: BTreeSet<String> = ["cmd_a", "cmd_b", "cmd_c", "cmd_d"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert!(
        calls
            .iter()
            .any(|call| !call.unresolved && call_target_names(&analysis.cfg, call) == table),
        "missing indexed call-table candidates: {calls:#?}"
    );

    let ret_a = function_id(&analysis.cfg, "ret_a");
    let ret_a_address = analysis
        .cfg
        .function(&ret_a)
        .expect("ret_a function")
        .address;
    assert!(
        calls.iter().any(|call| {
            !call.unresolved && call.candidates.is_empty() && call.target == Some(ret_a_address)
        }),
        "missing single returned function pointer"
    );
    assert!(
        calls.iter().any(|call| {
            !call.unresolved
                && call_target_names(&analysis.cfg, call)
                    == BTreeSet::from(["ret_a".to_owned(), "ret_b".to_owned()])
        }),
        "missing returned candidate set"
    );

    let field_run = function_id(&analysis.cfg, "field_run");
    let field_run_address = analysis
        .cfg
        .function(&field_run)
        .expect("field_run function")
        .address;
    let field_calls = calls
        .iter()
        .filter(|call| call.target == Some(field_run_address) && !call.unresolved)
        .count();
    assert!(
        field_calls >= 2,
        "global and local field calls must resolve, got {field_calls}"
    );

    assert!(
        calls.iter().all(|call| !call.unresolved),
        "main still has unresolved indirect calls: {calls:#?}"
    );
    for code in ["resolved-call-table", "resolved-returned-indirect-call"] {
        assert!(
            analysis
                .cfg
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == code),
            "missing {code} diagnostic"
        );
    }

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn resolves_computed_indirect_calls_on_x86_64() {
    let (dir, binary) = build_fixture(TargetTriple::X86_64);
    assert_computed_calls(&dir, &binary);
}

#[test]
fn resolves_computed_indirect_calls_on_aarch64() {
    let (dir, binary) = build_fixture(TargetTriple::Aarch64);
    assert_computed_calls(&dir, &binary);
}

#[test]
fn resolves_computed_indirect_calls_on_riscv64() {
    let (dir, binary) = build_fixture(TargetTriple::Riscv64);
    assert_computed_calls(&dir, &binary);
}

#[test]
fn resolves_computed_indirect_calls_on_riscv32() {
    let (dir, binary) = build_fixture(TargetTriple::Riscv32);
    assert_computed_calls(&dir, &binary);
}
