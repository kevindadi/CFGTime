//! F4 and FFX flow-fact import coverage on bare-metal RISC-V 64 Rust.

mod support;

use std::path::{Path, PathBuf};
use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, AnalysisOutput, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{self, CfgEdgeKind, CfgTerminator};
use cfgtime::loader;
use cfgtime::text_report;
use petgraph::visit::EdgeRef;
use support::TargetTriple;

const SOURCE: &str = r#"
#![no_std]
#![no_main]

use core::arch::global_asm;
use core::hint::black_box;
use core::panic::PanicInfo;

global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    la t0, _trap_vectors",
    "    csrw mtvec, t0",
    "    call main",
    "1:",
    "    wfi",
    "    j 1b",
    ".section .trap, \"ax\"",
    ".balign 4",
    ".globl _trap_vectors",
    "_trap_vectors:",
    "    j trap_handler",
);

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn delay(ticks: u64) -> u64 {
    let mut acc = 0u64;
    let mut i = 0u64;
    while i < black_box(ticks) {
        if (black_box(i) & 1) == 0 {
            acc = acc.wrapping_add(3);
        } else {
            acc = acc.wrapping_add(1);
        }
        i = i.wrapping_add(1);
    }
    let mut j = 0u64;
    while j < black_box(ticks) {
        acc = acc.wrapping_add(j);
        j = j.wrapping_add(1);
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn sensor_task(flag: u64) -> u64 {
    let base = if black_box(flag) != 0 {
        black_box(11u64)
    } else {
        black_box(22u64)
    };
    base.wrapping_add(delay(2))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn trap_handler() {
    black_box(1u64);
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    let v = sensor_task(black_box(1));
    if black_box(v) != 0 {
        black_box(delay(v));
    }
    loop {
        unsafe {
            core::arch::asm!("wfi", options(nomem, nostack));
        }
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

struct FixtureMeta {
    elf: PathBuf,
    delay_addr: u64,
    main_addr: u64,
    sensor_addr: u64,
    loop1_header: u64,
    loop2_header: u64,
    loop1_offset: u64,
    loop1_line: u32,
    branch_site: u64,
    main_to_delay_site: u64,
    main_to_delay_block: u64,
    main_to_delay_cont: u64,
    main_entry_block: u64,
    sensor_first_block: u64,
    sensor_later_block: u64,
}

#[allow(clippy::too_many_lines)]
fn build_fixture(name: &str) -> (PathBuf, FixtureMeta) {
    let dir = support::temp_dir(&format!("flow-facts-{name}"));
    let elf = support::compile_no_std_elf(
        &dir,
        "flow_facts",
        TargetTriple::Riscv64,
        SOURCE,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load flow-facts ELF");
    let prof = BoardProfile::parse_toml(&profile_text("")).expect("valid base profile");
    let output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(prof),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("baseline analysis");

    let delay_fn = output.cfg.select(Some("delay")).expect("delay")[0];
    let main_fn = output.cfg.select(Some("main")).expect("main")[0];
    let sensor_fn = output.cfg.select(Some("sensor_task")).expect("sensor_task")[0];

    let delay_graph = delay_fn.cfg.analyze_graph();
    let loop_header_ids: std::collections::BTreeSet<cfgtime_schema::BlockId> =
        delay_graph.loops.iter().map(|l| l.header.clone()).collect();
    let mut loop_headers: Vec<u64> = delay_fn
        .cfg
        .blocks_by_address
        .values()
        .map(|node| &delay_fn.cfg.graph[*node])
        .filter(|block| loop_header_ids.contains(&block.id))
        .map(|block| block.address)
        .collect();
    loop_headers.sort_unstable();
    loop_headers.dedup();
    assert!(
        loop_headers.len() >= 2,
        "expected at least 2 loop headers in delay, got {loop_headers:x?}"
    );
    let loop1_header = loop_headers[0];
    let loop2_header = loop_headers[1];
    let loop1_offset = loop1_header - delay_fn.address;

    let loop1_node = delay_fn.cfg.blocks_by_address[&loop1_header];
    let loop1_line = delay_fn.cfg.graph[loop1_node]
        .instructions
        .iter()
        .find_map(|insn| {
            insn.source
                .as_ref()
                .filter(|s| s.file.ends_with("flow_facts.rs"))
                .map(|s| s.line)
        })
        .expect("DWARF source line on loop1 header");

    let branch_site = delay_fn
        .cfg
        .blocks_by_address
        .values()
        .map(|node| &delay_fn.cfg.graph[*node])
        .find(|block| block.terminator == CfgTerminator::Branch)
        .and_then(|block| block.instructions.last())
        .expect("conditional branch in delay")
        .address;

    let mut main_call_block = None;
    let mut main_call_site = None;
    let mut main_cont_block = None;
    for node in main_fn.cfg.blocks_by_address.values() {
        let block = &main_fn.cfg.graph[*node];
        for call in &block.calls {
            if call.target_function.as_ref() == Some(&delay_fn.id) {
                main_call_block = Some(block.address);
                main_call_site = Some(call.site);
                for edge in main_fn.cfg.graph.edges(*node) {
                    if edge.weight().kind == CfgEdgeKind::CallReturn {
                        main_cont_block = Some(main_fn.cfg.graph[edge.target()].address);
                    }
                }
            }
        }
    }

    let sensor_blocks: Vec<u64> = sensor_fn.cfg.blocks_by_address.keys().copied().collect();
    assert!(sensor_blocks.len() >= 2);
    let sensor_first_block = sensor_blocks[0];
    let sensor_later_block = sensor_blocks[sensor_blocks.len() - 1];
    assert_ne!(sensor_first_block, sensor_later_block);

    let meta = FixtureMeta {
        elf,
        delay_addr: delay_fn.address,
        main_addr: main_fn.address,
        sensor_addr: sensor_fn.address,
        loop1_header,
        loop2_header,
        loop1_offset,
        loop1_line,
        branch_site,
        main_to_delay_site: main_call_site.expect("main -> delay call site"),
        main_to_delay_block: main_call_block.expect("main -> delay call block"),
        main_to_delay_cont: main_cont_block.expect("main -> delay continuation block"),
        main_entry_block: main_fn.address,
        sensor_first_block,
        sensor_later_block,
    };
    (dir, meta)
}

fn profile_text(extra: &str) -> String {
    format!(
        r#"
schema_version = 2
id = "board:flow-import-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 200_000_000

[wcet]
default_loop_bound = 4
bound_nonterminating_loops = true
{extra}
"#
    )
}

fn profile(extra: &str) -> BoardProfile {
    BoardProfile::parse_toml(&profile_text(extra)).expect("valid profile")
}

fn analyze_fixture(
    elf: &Path,
    flow_fact_paths: Vec<PathBuf>,
    profile: BoardProfile,
    path_analysis: PathAnalysis,
) -> AnalysisOutput {
    let image = loader::load(elf).expect("load ELF");
    analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(profile),
            path_analysis,
            flow_fact_paths,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis")
}

fn write_fact_file(dir: &Path, name: &str, content: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, content).expect("write flow-fact file");
    path
}

fn assert_loop(output: &AnalysisOutput, header: u64, bound: u32, source_fragment: &str) {
    let info = output.cfg.wcet.as_ref().expect("WCET info");
    let facts = info.flow_facts.as_ref().expect("flow facts");
    assert!(facts.source.contains(source_fragment), "{:?}", facts.source);
    let loop_ = facts
        .loops
        .iter()
        .find(|loop_| loop_.header.get() == header)
        .expect("imported loop bound");
    assert_eq!(loop_.bound, bound);
    assert!(loop_.source.contains(source_fragment), "{:?}", loop_.source);
}

fn function_cycles(output: &AnalysisOutput, name: &str) -> f64 {
    output
        .cfg
        .functions
        .iter()
        .find(|function| function.primary_name == name)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .unwrap_or_else(|| panic!("{name} WCET"))
}

fn root_cycles(output: &AnalysisOutput, kind: cfg::CfgRootKind) -> f64 {
    output
        .cfg
        .wcet
        .as_ref()
        .expect("WCET")
        .roots
        .iter()
        .find(|root| root.kind == kind)
        .and_then(|root| root.cycles)
        .expect("root cycles")
}

fn context_loops_xml(meta: &FixtureMeta) -> String {
    format!(
        r#"
<flowfacts>
  <function name="main">
    <call name="delay">
      <loop address="0x{:x}" maxcount="1"/>
      <loop address="0x{:x}" maxcount="1"/>
    </call>
  </function>
  <function name="sensor_task">
    <call name="delay">
      <loop address="0x{:x}" maxcount="8"/>
      <loop address="0x{:x}" maxcount="8"/>
    </call>
  </function>
</flowfacts>
"#,
        meta.loop1_header, meta.loop2_header, meta.loop1_header, meta.loop2_header
    )
}

fn global_loops_xml(meta: &FixtureMeta) -> String {
    format!(
        r#"
<flowfacts>
  <loop address="0x{:x}" maxcount="8"/>
  <loop address="0x{:x}" maxcount="8"/>
</flowfacts>
"#,
        meta.loop1_header, meta.loop2_header
    )
}

#[test]
fn imports_f4_address_function_offset_and_source_line() {
    let (dir, meta) = build_fixture("f4");

    let address = write_fact_file(
        &dir,
        "address.ff",
        &format!("loop 0x{:x} 7;\n", meta.loop1_header),
    );
    let output = analyze_fixture(&meta.elf, vec![address], profile(""), PathAnalysis::Ipet);
    assert_loop(&output, meta.loop1_header, 7, "address.ff");

    let offset = write_fact_file(
        &dir,
        "offset.ff",
        &format!(
            "loop \"delay\" + 0x{:x} max 9 total 9;\n",
            meta.loop1_offset
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![offset], profile(""), PathAnalysis::Ipet);
    assert_loop(&output, meta.loop1_header, 9, "offset.ff");

    let source = write_fact_file(
        &dir,
        "source.ff",
        &format!(
            "loop \"flow_facts.rs\":{} max 3 total 3 in \"delay\";\n",
            meta.loop1_line
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![source], profile(""), PathAnalysis::Ipet);
    assert_loop(&output, meta.loop1_header, 3, "source.ff");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn imports_ffx_source_and_offsets() {
    let (dir, meta) = build_fixture("ffx");
    let ffx = write_fact_file(
        &dir,
        "source.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="delay">
    <loop source="flow_facts.rs" line="{}" maxcount="3" totalcount="3"/>
  </function>
</flowfacts>
"#,
            meta.loop1_line
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::Ipet);
    assert_loop(&output, meta.loop1_header, 3, "source.ffx");

    let offset = write_fact_file(
        &dir,
        "offset.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="delay">
    <loop offset="0x{:x}" max="5"/>
  </function>
</flowfacts>
"#,
            meta.loop1_offset
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![offset], profile(""), PathAnalysis::Ipet);
    assert_loop(&output, meta.loop1_header, 5, "offset.ffx");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn imported_bounds_merge_conservatively_and_apply_to_longest_path() {
    let (dir, meta) = build_fixture("merge");
    let lower = write_fact_file(
        &dir,
        "lower.ff",
        &format!("loop 0x{:x} 5;\n", meta.loop1_header),
    );
    let output = analyze_fixture(
        &meta.elf,
        vec![lower.clone()],
        profile(&format!(
            "\n[[wcet.loop_bounds]]\nheader = 0x{:x}\nbound = 10\n",
            meta.loop1_header
        )),
        PathAnalysis::Ipet,
    );
    assert_loop(&output, meta.loop1_header, 10, "board-profile [wcet]");
    assert!(
        output
            .cfg
            .wcet
            .as_ref()
            .expect("WCET")
            .caveats
            .iter()
            .any(|caveat| caveat.contains("keeping the larger bound"))
    );

    let longest_path = analyze_fixture(
        &meta.elf,
        vec![lower],
        profile(""),
        PathAnalysis::LongestPath,
    );
    assert_eq!(
        longest_path.cfg.wcet.as_ref().expect("WCET").model,
        "cfg-longest-path"
    );
    assert_loop(&longest_path, meta.loop1_header, 5, "lower.ff");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn records_context_sensitive_loop_bounds() {
    let (dir, meta) = build_fixture("ctx-record");
    let ffx = write_fact_file(&dir, "context.ffx", &context_loops_xml(&meta));
    let output = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::Ipet);
    let info = output.cfg.wcet.as_ref().expect("WCET");
    let facts = info.flow_facts.as_ref().expect("flow facts");
    let main_delay = facts
        .loops
        .iter()
        .find(|fact| fact.header.get() == meta.loop1_header && fact.context == ["main"])
        .expect("main context loop bound");
    assert_eq!(main_delay.bound, 1);
    let sensor_delay = facts
        .loops
        .iter()
        .find(|fact| fact.header.get() == meta.loop1_header && fact.context == ["sensor_task"])
        .expect("sensor_task context loop bound");
    assert_eq!(sensor_delay.bound, 8);
    let json = cfg::render_json(&output.cfg, None, false).expect("CFG JSON");
    assert!(json.contains("\"context\""));
    let text = text_report::render_text(&output.cfg, None, false).expect("text report");
    assert!(
        text.contains("context: main"),
        "missing context in:\n{text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn context_sensitive_loop_bounds_tighten_both_backends() {
    let (dir, meta) = build_fixture("ctx-tighten");
    let context = write_fact_file(&dir, "tighten-context.ffx", &context_loops_xml(&meta));
    let global = write_fact_file(&dir, "tighten-global.ffx", &global_loops_xml(&meta));
    for backend in [PathAnalysis::Ipet, PathAnalysis::LongestPath] {
        let contextual = analyze_fixture(&meta.elf, vec![context.clone()], profile(""), backend);
        let insensitive = analyze_fixture(&meta.elf, vec![global.clone()], profile(""), backend);
        let contextual_main = function_cycles(&contextual, "main");
        let insensitive_main = function_cycles(&insensitive, "main");
        assert!(
            contextual_main < insensitive_main,
            "{backend:?}: context-sensitive main {contextual_main} must be below global {insensitive_main}"
        );
        assert_eq!(
            function_cycles(&contextual, "delay"),
            function_cycles(&insensitive, "delay"),
            "{backend:?}: the expensive sensor context bounds delay"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn f4_contexts_match_ffx_contexts() {
    let (dir, meta) = build_fixture("f4-match");
    let ffx = write_fact_file(&dir, "f4-context.ffx", &context_loops_xml(&meta));
    let f4 = write_fact_file(
        &dir,
        "context.ff",
        &format!(
            "loop 0x{:x} 1 in \"main\";\nloop 0x{:x} 1 in \"main\";\nloop 0x{:x} 8 in \"sensor_task\";\nloop 0x{:x} 8 in \"sensor_task\";\n",
            meta.loop1_header, meta.loop2_header, meta.loop1_header, meta.loop2_header
        ),
    );
    let ffx_output = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::Ipet);
    let f4_output = analyze_fixture(&meta.elf, vec![f4], profile(""), PathAnalysis::Ipet);
    assert_eq!(
        function_cycles(&ffx_output, "main"),
        function_cycles(&f4_output, "main")
    );
    let f4_addresses = write_fact_file(
        &dir,
        "context-addresses.ff",
        &format!(
            "loop 0x{:x} 1 in 0x{:x};\nloop 0x{:x} 1 in 0x{:x};\nloop 0x{:x} 8 in 0x{:x};\nloop 0x{:x} 8 in 0x{:x};\n",
            meta.loop1_header,
            meta.main_addr,
            meta.loop2_header,
            meta.main_addr,
            meta.loop1_header,
            meta.sensor_addr,
            meta.loop2_header,
            meta.sensor_addr,
        ),
    );
    let address_output = analyze_fixture(
        &meta.elf,
        vec![f4_addresses],
        profile(""),
        PathAnalysis::Ipet,
    );
    assert_eq!(
        function_cycles(&ffx_output, "main"),
        function_cycles(&address_output, "main")
    );
    let facts = f4_output
        .cfg
        .wcet
        .as_ref()
        .expect("WCET")
        .flow_facts
        .as_ref()
        .expect("flow facts");
    assert!(
        facts
            .loops
            .iter()
            .any(|fact| fact.context == ["sensor_task"] && fact.bound == 8)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[allow(clippy::too_many_lines)]
#[test]
fn imports_ffx_branch_and_call_facts() {
    let (dir, meta) = build_fixture("branch-call");
    let baseline = analyze_fixture(&meta.elf, Vec::new(), profile(""), PathAnalysis::Ipet);
    let baseline_delay = function_cycles(&baseline, "delay");
    let baseline_main = function_cycles(&baseline, "main");

    let branch = write_fact_file(
        &dir,
        "branch.ffx",
        &format!(
            r#"
<flowfacts>
  <conditional>
    <condition address="0x{:x}"/>
    <case cond="1" executed="false"/>
  </conditional>
</flowfacts>
"#,
            meta.branch_site
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![branch], profile(""), PathAnalysis::Ipet);
    let facts = output
        .cfg
        .wcet
        .as_ref()
        .expect("WCET")
        .flow_facts
        .as_ref()
        .expect("flow facts");
    let branch_fact = facts
        .branches
        .iter()
        .find(|fact| fact.site.get() == meta.branch_site)
        .expect("imported branch fact");
    assert_eq!(branch_fact.outcome, "taken");
    assert_eq!(branch_fact.max_count, 0);
    assert!(branch_fact.source.contains("branch.ffx"));
    let tightened_delay = function_cycles(&output, "delay");
    assert!(
        tightened_delay <= baseline_delay,
        "branch fact must not loosen WCET: {tightened_delay} <= {baseline_delay}"
    );
    let json = cfg::render_json(&output.cfg, None, false).expect("CFG JSON");
    let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(
        value["wcet"]["flow_facts"]["branches"][0]["outcome"],
        "taken"
    );
    let text = text_report::render_text(&output.cfg, None, false).expect("text report");
    assert!(text.contains("branch fact"));

    let call = write_fact_file(
        &dir,
        "call.ffx",
        &format!(
            r#"
<flowfacts>
  <call name="delay" address="0x{:x}" numcall="0"/>
</flowfacts>
"#,
            meta.main_to_delay_site
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![call], profile(""), PathAnalysis::Ipet);
    let facts = output
        .cfg
        .wcet
        .as_ref()
        .expect("WCET")
        .flow_facts
        .as_ref()
        .expect("flow facts");
    let call_fact = facts
        .calls
        .iter()
        .find(|fact| fact.site.get() == meta.main_to_delay_site)
        .expect("imported call fact");
    assert_eq!(call_fact.max_count, 0);
    assert!(call_fact.source.contains("call.ffx"));
    let tightened_main = function_cycles(&output, "main");
    assert!(
        tightened_main < baseline_main,
        "call fact must tighten WCET: {tightened_main} < {baseline_main}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deeper_context_bounds_only_the_matching_root_path() {
    let (dir, meta) = build_fixture("deeper-ctx");
    let ffx = write_fact_file(
        &dir,
        "deeper-context.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="_start">
    <call name="main">
      <call name="delay">
        <loop address="0x{:x}" maxcount="1"/>
        <loop address="0x{:x}" maxcount="1"/>
      </call>
    </call>
  </function>
</flowfacts>
"#,
            meta.loop1_header, meta.loop2_header
        ),
    );
    let baseline = analyze_fixture(&meta.elf, Vec::new(), profile(""), PathAnalysis::Ipet);
    let constrained = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::Ipet);
    assert!(
        root_cycles(&constrained, cfg::CfgRootKind::Startup)
            < root_cycles(&baseline, cfg::CfgRootKind::Startup),
        "the two-step context must bound the startup path"
    );
    assert_eq!(
        root_cycles(&constrained, cfg::CfgRootKind::Main),
        root_cycles(&baseline, cfg::CfgRootKind::Main),
        "the standalone main root has no _start caller"
    );
    let facts = constrained
        .cfg
        .wcet
        .as_ref()
        .expect("WCET")
        .flow_facts
        .as_ref()
        .expect("flow facts");
    assert!(
        facts
            .loops
            .iter()
            .any(|fact| fact.context == ["main", "_start"])
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn context_specific_call_facts_apply_only_in_their_context() {
    let (dir, meta) = build_fixture("ctx-call");
    let loops = write_fact_file(&dir, "call-loops.ffx", &context_loops_xml(&meta));
    let call = write_fact_file(
        &dir,
        "context-call.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="_start">
    <call name="main">
      <call name="delay" address="0x{:x}" numcall="0"/>
    </call>
  </function>
</flowfacts>
"#,
            meta.main_to_delay_site
        ),
    );
    let base = analyze_fixture(
        &meta.elf,
        vec![loops.clone()],
        profile(""),
        PathAnalysis::Ipet,
    );
    let constrained = analyze_fixture(
        &meta.elf,
        vec![loops, call],
        profile(""),
        PathAnalysis::Ipet,
    );
    assert!(
        root_cycles(&constrained, cfg::CfgRootKind::Startup)
            < root_cycles(&base, cfg::CfgRootKind::Startup),
        "the call fact must constrain the startup invocation of main"
    );
    assert_eq!(
        root_cycles(&constrained, cfg::CfgRootKind::Main),
        root_cycles(&base, cfg::CfgRootKind::Main),
        "the standalone main root must keep the unconstrained call count"
    );
    let facts = constrained
        .cfg
        .wcet
        .as_ref()
        .expect("WCET")
        .flow_facts
        .as_ref()
        .expect("flow facts");
    let call_fact = facts
        .calls
        .iter()
        .find(|fact| fact.site.get() == meta.main_to_delay_site)
        .expect("contextual call fact");
    assert_eq!(call_fact.context, ["_start"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unmatched_context_facts_do_not_change_results() {
    let (dir, meta) = build_fixture("unmatched-ctx");
    let loops = write_fact_file(&dir, "branch-loops.ffx", &context_loops_xml(&meta));
    let branch = write_fact_file(
        &dir,
        "unmatched-context.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="trap_handler">
    <call name="delay">
      <conditional address="0x{:x}">
        <case cond="1" executed="false"/>
      </conditional>
    </call>
  </function>
</flowfacts>
"#,
            meta.branch_site
        ),
    );
    let base = analyze_fixture(
        &meta.elf,
        vec![loops.clone()],
        profile(""),
        PathAnalysis::Ipet,
    );
    let unmatched = analyze_fixture(
        &meta.elf,
        vec![loops, branch],
        profile(""),
        PathAnalysis::Ipet,
    );
    for function in ["delay", "main", "sensor_task"] {
        assert_eq!(
            function_cycles(&unmatched, function),
            function_cycles(&base, function),
            "unmatched context must not constrain {function}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn infeasible_path_conflicts_are_recorded_and_reported() {
    let (dir, meta) = build_fixture("ordered-conflict");
    let ffx = write_fact_file(
        &dir,
        "ordered-conflict.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="sensor_task">
    <conflict ordered="yes">
      <block address="0x{:x}"/>
      <block address="0x{:x}"/>
    </conflict>
  </function>
</flowfacts>
"#,
            meta.sensor_later_block, meta.sensor_first_block
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::Ipet);
    let wcet = output.cfg.wcet.as_ref().expect("WCET");
    let facts = wcet.flow_facts.as_ref().expect("flow facts");
    let conflict = facts.conflicts.first().expect("conflict record");
    assert!(conflict.ordered);
    assert!(!conflict.applied);
    assert!(
        conflict
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("structurally impossible"))
    );
    assert_eq!(conflict.elements.len(), 2);
    assert!(
        wcet.caveats
            .iter()
            .any(|caveat| caveat.contains("Infeasible-path conflicts"))
    );
    let json = cfg::render_json(&output.cfg, None, false).expect("CFG JSON");
    let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(
        value["wcet"]["flow_facts"]["conflicts"][0]["applied"],
        false
    );
    let text = text_report::render_text(&output.cfg, None, false).expect("text report");
    assert!(text.contains("infeasible path"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cross_function_ordered_conflicts_are_recorded_and_reported() {
    let (dir, meta) = build_fixture("cross-conflict");
    let ffx = write_fact_file(
        &dir,
        "cross-function-conflict.ffx",
        &format!(
            r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x{:x}"/>
      <call name="delay">
        <block address="0x{:x}"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
            meta.main_entry_block, meta.delay_addr
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::Ipet);
    let wcet = output.cfg.wcet.as_ref().expect("WCET");
    let facts = wcet.flow_facts.as_ref().expect("flow facts");
    let conflict = facts.conflicts.first().expect("conflict record");
    assert!(conflict.ordered);
    assert!(conflict.applied);
    assert_eq!(conflict.scope.as_deref(), Some("cross-function"));
    assert_eq!(conflict.mode.as_deref(), Some("automaton"));
    assert_eq!(conflict.elements.len(), 2);
    assert_eq!(
        conflict.elements[0]
            .function
            .as_ref()
            .expect("caller function")
            .as_str(),
        format!("fn:0x{:x}", meta.main_addr)
    );
    assert_eq!(
        conflict.elements[1]
            .function
            .as_ref()
            .expect("callee function")
            .as_str(),
        format!("fn:0x{:x}", meta.delay_addr)
    );
    let call = conflict.call.as_ref().expect("call boundary");
    assert_eq!(call.callee.as_str(), format!("fn:0x{:x}", meta.delay_addr));
    assert_eq!(
        call.block.as_str(),
        format!("bb:0x{:x}", meta.main_to_delay_block)
    );
    assert_eq!(
        call.continuation.as_str(),
        format!("bb:0x{:x}", meta.main_to_delay_cont)
    );
    let json = cfg::render_json(&output.cfg, None, false).expect("CFG JSON");
    let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(
        value["wcet"]["flow_facts"]["conflicts"][0]["scope"],
        "cross-function"
    );
    assert_eq!(
        value["wcet"]["flow_facts"]["conflicts"][0]["call"]["callee"],
        format!("fn:0x{:x}", meta.delay_addr)
    );
    let text = text_report::render_text(&output.cfg, None, false).expect("text report");
    assert!(text.contains("scope cross-function"));
    assert!(text.contains(&format!("call fn:0x{:x}", meta.delay_addr)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn longest_path_reports_ignored_non_loop_facts() {
    let (dir, meta) = build_fixture("longest-branch");
    let ffx = write_fact_file(
        &dir,
        "longest-branch.ffx",
        &format!(
            r#"
<flowfacts>
  <conditional address="0x{:x}">
    <case cond="1" executed="false"/>
  </conditional>
</flowfacts>
"#,
            meta.branch_site
        ),
    );
    let output = analyze_fixture(&meta.elf, vec![ffx], profile(""), PathAnalysis::LongestPath);
    let wcet = output.cfg.wcet.as_ref().expect("WCET");
    assert!(
        wcet.caveats
            .iter()
            .any(|caveat| caveat.contains("enforced only by the IPET"))
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn flowfacts_require_a_wcet_profile() {
    let (dir, meta) = build_fixture("no-wcet");
    let board = BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:no-wcet"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 200_000_000
"#,
    )
    .expect("valid profile");
    let flowfacts = write_fact_file(
        &dir,
        "no-wcet.ff",
        &format!("loop 0x{:x} 3;\n", meta.loop1_header),
    );
    let image = loader::load(&meta.elf).expect("load ELF");
    let error = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            flow_fact_paths: vec![flowfacts],
            ..AnalysisOptions::default()
        },
    )
    .expect_err("flow facts without [wcet] must fail");
    assert!(error.to_string().contains("flow-fact files require"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_accepts_flowfacts_files() {
    let (dir, meta) = build_fixture("cli");
    let profile_path = write_fact_file(&dir, "cli.toml", &profile_text(""));
    let flowfacts = write_fact_file(
        &dir,
        "cli.ff",
        &format!("loop 0x{:x} 6;\n", meta.loop1_header),
    );
    let output_path = dir.join("cli.json");
    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&meta.elf)
        .arg("--board-profile")
        .arg(&profile_path)
        .arg("--flowfacts")
        .arg(&flowfacts)
        .args(["--path-analysis", "ipet", "--format", "json", "--output"])
        .arg(&output_path)
        .status()
        .expect("run flow-fact CLI");
    assert!(status.success());
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&output_path).expect("JSON output"))
            .expect("valid JSON");
    assert!(
        document["wcet"]["flow_facts"]["source"]
            .as_str()
            .is_some_and(|source| source.contains("cli.ff"))
    );
    assert_eq!(
        document["wcet"]["flow_facts"]["loops"][0]["bound"],
        serde_json::json!(6)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
