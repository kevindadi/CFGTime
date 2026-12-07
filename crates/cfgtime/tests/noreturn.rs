//! Noreturn classification and call-continuation semantics in bare-metal Rust.

mod support;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::cfg::{self, CfgEdgeKind, CfgNoreturnReason, CfgTerminator, FunctionCfg};
use cfgtime::loader;
use petgraph::visit::IntoEdgeReferences;
use support::TargetTriple;

fn build_fixture() -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir("noreturn");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn abort() {{
    black_box(1i32);
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn halt_forever() -> ! {{
    loop {{
        unsafe {{
            core::arch::asm!("nop", options(nomem, nostack));
        }}
    }}
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn call_through_pointer(callee: extern "C" fn()) -> i32 {{
    callee();
    3
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn indirect_exit() -> i32 {{
    call_through_pointer(abort)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn direct_exit(_code: i32) -> i32 {{
    abort();
    9
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn halt_if(x: i32) -> i32 {{
    if black_box(x) != 0 {{
        halt_forever();
    }}
    x.wrapping_add(1)
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    let mut x = halt_if(black_box(0));
    x = x.wrapping_add(indirect_exit());
    x = x.wrapping_add(direct_exit(black_box(x)));
    black_box(x);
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
    let elf = support::compile_no_std_elf(
        &dir,
        "noreturn",
        TargetTriple::X86_64,
        &source,
        "0",
        true,
        &[],
    );
    (dir, elf)
}

fn function<'a>(program: &'a cfg::ProgramCfg, name: &str) -> &'a cfg::CfgFunction {
    program
        .functions
        .iter()
        .find(|function| function.primary_name == name)
        .unwrap_or_else(|| panic!("missing CFG function {name}"))
}

fn call_to(program: &cfg::ProgramCfg, cfg: &FunctionCfg, target_name: &str) -> cfg::CfgCallSite {
    cfg.blocks_by_address
        .values()
        .flat_map(|node| cfg.graph[*node].calls.iter())
        .find(|call| {
            call.target_function
                .as_ref()
                .and_then(|id| program.function(id))
                .is_some_and(|function| function.primary_name == target_name)
        })
        .unwrap_or_else(|| panic!("missing call to {target_name}"))
        .clone()
}

fn call_block(cfg: &FunctionCfg, site: u64) -> &cfg::CfgBlock {
    cfg.blocks_by_address
        .values()
        .map(|node| &cfg.graph[*node])
        .find(|block| block.calls.iter().any(|call| call.site == site))
        .unwrap_or_else(|| panic!("missing call block for 0x{site:x}"))
}

#[test]
fn suppresses_noreturn_continuations_and_keeps_shared_returns() {
    let (dir, binary) = build_fixture();
    let image = loader::load(&binary).expect("fixture must load");
    let analysis =
        analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
    analysis.cfg.ensure_valid().expect("CFG must validate");

    let exit = function(&analysis.cfg, "abort");
    assert_eq!(exit.noreturn, Some(CfgNoreturnReason::Api));

    let halt = function(&analysis.cfg, "halt_forever");
    assert_eq!(halt.noreturn, Some(CfgNoreturnReason::ControlFlow));
    assert!(
        halt.cfg
            .blocks_by_address
            .values()
            .any(|node| halt.cfg.graph[*node].terminator == CfgTerminator::Jump)
    );

    let indirect = function(&analysis.cfg, "call_through_pointer");
    assert_eq!(indirect.noreturn, Some(CfgNoreturnReason::ControlFlow));
    let call = call_to(&analysis.cfg, &indirect.cfg, "abort");
    assert!(call.noreturn);
    assert!(!call.direct && !call.unresolved && !call.null_target);
    let indirect_site = call.site;
    assert_eq!(
        call_block(&indirect.cfg, indirect_site).terminator,
        CfgTerminator::NoreturnCall
    );
    assert_eq!(indirect.cfg.blocks_by_address.len(), 1);
    assert_eq!(indirect.cfg.graph.edge_count(), 0);

    let direct = function(&analysis.cfg, "direct_exit");
    assert_eq!(direct.noreturn, Some(CfgNoreturnReason::ControlFlow));
    let call = call_to(&analysis.cfg, &direct.cfg, "abort");
    let direct_site = call.site;
    assert!(call.direct && call.noreturn && !call.unresolved);
    assert_eq!(
        call_block(&direct.cfg, direct_site).terminator,
        CfgTerminator::NoreturnCall
    );
    assert_eq!(direct.cfg.blocks_by_address.len(), 1);
    assert_eq!(direct.cfg.graph.edge_count(), 0);

    let halt_if = function(&analysis.cfg, "halt_if");
    assert_eq!(halt_if.noreturn, None);
    let call = call_to(&analysis.cfg, &halt_if.cfg, "halt_forever");
    let halt_site = call.site;
    assert!(call.noreturn && call.direct);
    assert_eq!(
        call_block(&halt_if.cfg, halt_site).terminator,
        CfgTerminator::NoreturnCall
    );
    assert!(
        !halt_if.cfg.graph.edge_references().any(|edge| {
            edge.weight().kind == CfgEdgeKind::CallReturn && edge.weight().site == halt_site
        }),
        "noreturn call must not have a call-return edge"
    );
    assert!(
        halt_if
            .cfg
            .blocks_by_address
            .values()
            .any(|node| halt_if.cfg.graph[*node].terminator == CfgTerminator::Return),
        "non-halting branch should still return"
    );

    let json = cfg::render_json(&analysis.cfg, None, false).expect("CFG JSON");
    assert!(json.contains("\"noreturn\": \"control-flow\""));
    assert!(json.contains("\"noreturn\": \"api\""));
    assert!(json.contains("noreturn-call"));

    let _ = std::fs::remove_dir_all(&dir);
}
