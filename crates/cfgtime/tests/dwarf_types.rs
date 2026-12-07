//! DWARF type/variable recovery and typed points-to in bare-metal Rust.

mod support;

use std::collections::BTreeSet;
use std::path::Path;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::cfg::{CfgCallSite, ProgramCfg};
use cfgtime::dwarf::DwarfInfo;
use cfgtime::loader;
use support::TargetTriple;

fn build_fixture(target: TargetTriple) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir(&format!("dwarf-types-{}", target.arch_name()));
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ops {{
    pub run: extern "C" fn(),
    pub value: i32,
}}

static mut selector: usize = 0;

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_a() {{ black_box(1u32); }}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_b() {{ black_box(2u32); }}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_c() {{ black_box(3u32); }}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cmd_d() {{ black_box(4u32); }}

#[unsafe(no_mangle)]
static commands: [extern "C" fn(); 4] = [cmd_a, cmd_b, cmd_c, cmd_d];

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn handler_a() {{ black_box(10u32); }}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn handler_b() {{ black_box(20u32); }}

#[unsafe(no_mangle)]
static op_array: [ops; 2] = [
    ops {{ run: handler_a, value: 1 }},
    ops {{ run: handler_b, value: 2 }},
];

#[unsafe(no_mangle)]
static ptr_a: &ops = &op_array[0];
#[unsafe(no_mangle)]
static ptr_b: &ops = &op_array[1];

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn dispatch(ops: &ops) {{
    (ops.run)();
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    // SAFETY: Static dispatch table fixture.
    let sel = unsafe {{ core::ptr::read_volatile(&raw const selector) }};
    commands[sel & 3]();
    let pa = unsafe {{ core::ptr::read_volatile(&raw const ptr_a) }};
    let pb = unsafe {{ core::ptr::read_volatile(&raw const ptr_b) }};
    dispatch(pa);
    dispatch(pb);
    let local: extern "C" fn() = handler_a;
    black_box(local)();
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
    let elf = support::compile_no_std_elf(&dir, "dwarf_types", target, &source, "0", true, &[]);
    (dir, elf)
}

fn variable<'a>(dwarf: &'a DwarfInfo, name: &str) -> &'a cfgtime::dwarf::DwarfVariable {
    dwarf
        .variables
        .iter()
        .find(|variable| variable.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing DWARF variable {name}"))
}

fn field_member<'a>(
    dwarf: &'a DwarfInfo,
    aggregate_index: usize,
    name: &str,
) -> &'a cfgtime::dwarf::DwarfMember {
    dwarf.aggregates[aggregate_index]
        .members
        .iter()
        .find(|member| member.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing DWARF field {name}"))
}

fn candidate_names(cfg: &ProgramCfg, call: &CfgCallSite) -> BTreeSet<String> {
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

fn assert_type_metadata(image: &loader::Image) {
    let dwarf = image.dwarf.as_ref().expect("fixture must retain DWARF");
    let pointer_size = image.pointer_size() as u64;

    let commands = variable(dwarf, "commands");
    assert_eq!(commands.byte_size, Some(4 * pointer_size));
    assert_eq!(commands.array_count, Some(4));
    assert!(commands.function_pointer_array);
    let commands_address = commands.address.expect("commands address");
    assert_eq!(
        dwarf.object_end_at(commands_address),
        Some(commands_address + 4 * pointer_size)
    );
    assert!(dwarf.variable_at(commands_address).is_some());

    let ptr_a = variable(dwarf, "ptr_a");
    let aggregate_index = ptr_a
        .pointee_aggregate_index
        .expect("ptr_a pointee aggregate");
    let aggregate = &dwarf.aggregates[aggregate_index];
    assert!(
        aggregate.name.as_deref().is_some_and(|n| n == "ops"),
        "unexpected aggregate name: {:?}",
        aggregate.name
    );
    let run = field_member(dwarf, aggregate_index, "run");
    assert_eq!(run.offset, 0);
    assert!(run.function_pointer);
    assert!(dwarf.function_pointer_field_at(0).is_some());
    let ptr_b = variable(dwarf, "ptr_b");
    assert_eq!(ptr_b.pointee_aggregate_index, Some(aggregate_index));

    let op_array = variable(dwarf, "op_array");
    assert_eq!(op_array.array_count, Some(2));
    assert_eq!(
        op_array.byte_size,
        Some(2 * aggregate.byte_size.expect("ops size"))
    );
    let op_array_address = op_array.address.expect("op_array address");
    assert!(!op_array.function_pointer_array);
    assert_eq!(
        dwarf.object_end_at(op_array_address),
        Some(op_array_address + op_array.byte_size.expect("op_array size"))
    );

    let local = variable(dwarf, "local");
    assert!(local.function_pointer);
    assert!(local.address.is_none());
    assert!(local.frame_offset.is_some() || local.call_frame_offset.is_some());

    let parameter = dwarf
        .variables
        .iter()
        .find(|variable| variable.name.as_deref() == Some("ops") && variable.is_parameter)
        .expect("dispatch parameter");
    assert!(parameter.pointee_aggregate_index.is_some());
}

fn assert_typed_dispatch(binary: &Path) {
    let image = loader::load(binary).expect("fixture must load");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");
    assert_type_metadata(&image);

    let calls = indirect_calls(&analysis.cfg, "dispatch");
    assert_eq!(calls.len(), 1, "dispatch has one indirect call site");
    let call = calls[0];
    assert!(!call.unresolved);
    assert_eq!(
        candidate_names(&analysis.cfg, call),
        BTreeSet::from(["handler_a".to_owned(), "handler_b".to_owned()])
    );

    let table = indirect_calls(&analysis.cfg, "main")
        .into_iter()
        .find(|call| candidate_names(&analysis.cfg, call).contains("cmd_a"))
        .expect("indexed command table call");
    assert_eq!(
        candidate_names(&analysis.cfg, table),
        BTreeSet::from([
            "cmd_a".to_owned(),
            "cmd_b".to_owned(),
            "cmd_c".to_owned(),
            "cmd_d".to_owned()
        ])
    );
}

#[test]
fn recovers_types_variables_and_typed_field_targets_on_x86_64() {
    let (dir, binary) = build_fixture(TargetTriple::X86_64);
    assert_typed_dispatch(&binary);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recovers_types_variables_and_typed_field_targets_on_riscv64() {
    let (dir, binary) = build_fixture(TargetTriple::Riscv64);
    assert_typed_dispatch(&binary);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recovers_types_variables_and_typed_field_targets_on_aarch64() {
    let (dir, binary) = build_fixture(TargetTriple::Aarch64);
    assert_typed_dispatch(&binary);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bounds_tables_with_dwarf_variables_after_symbol_strip() {
    let (dir, binary) = build_fixture(TargetTriple::X86_64);
    let stripped = dir.join("dwarf_types_stripped.elf");
    let _ = support::objcopy_transform(&binary, &stripped, &["--strip-symbol=commands"]);
    let image = loader::load(&stripped).expect("stripped fixture must load");
    assert!(
        image.symbols.iter().all(|symbol| symbol.name != "commands"),
        "commands symbol must be removed before testing DWARF bounds"
    );
    assert_typed_dispatch(&stripped);
    let _ = std::fs::remove_dir_all(&dir);
}
