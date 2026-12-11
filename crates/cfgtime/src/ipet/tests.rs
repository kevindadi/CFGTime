use super::{
    analyze_program, analyze_program_with_branch_prediction, build_cache_ipet_models, build_loops,
    pipeline_edge_stalls, solve_function_with_state_products, solve_simple_ipet,
};
use crate::board_profile::BoardProfile;
use crate::cfg::{
    CfgBlockDraft, CfgCallSite, CfgEdgeDraft, CfgEdgeKind, CfgFunction, CfgInstruction,
    CfgIpetSolution, CfgMemoryAccess, CfgMemoryAccessKind, CfgMemoryResolution,
    CfgPipelineEdgeInfo, CfgPipelineInfo, CfgTerminator, CfgWcetStatus, FunctionCfg, ProgramCfg,
};
use crate::flow_facts::{
    FactScope, FlowFactDocument, FlowFacts, InfeasibleEnforcement, InfeasibleScope, OrderedReset,
    SpecificIteration,
};
use cfgtime_schema::{Addr, BlockId, CostRange, FunctionId, FunctionKind, Language};
use petgraph::stable_graph::NodeIndex;
use std::collections::{BTreeMap, BTreeSet};

fn profile() -> BoardProfile {
    BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:ipet-conflict-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#,
    )
    .expect("valid profile")
}

fn facts() -> FlowFacts {
    let board = profile();
    FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"))
}

fn instruction(address: u64, terminator: CfgTerminator, cycles: f64) -> CfgInstruction {
    CfgInstruction {
        address,
        size: 2,
        bytes: vec![0; 2],
        mnemonic: "nop".to_owned(),
        operands: String::new(),
        text: "nop".to_owned(),
        is_call: false,
        is_jump: matches!(terminator, CfgTerminator::Branch | CfgTerminator::Jump),
        is_return: terminator == CfgTerminator::Return,
        is_conditional: terminator == CfgTerminator::Branch,
        direct_target: None,
        indirect: None,
        memory_accesses: Vec::new(),
        cycles: Some(CostRange::exact(cycles)),
        source: None,
    }
}

fn block(address: u64, terminator: CfgTerminator, cycles: f64) -> CfgBlockDraft {
    CfgBlockDraft {
        address,
        size: 2,
        instructions: vec![instruction(address, terminator, cycles)],
        calls: Vec::new(),
        cycles: Some(CostRange::exact(cycles)),
        terminator,
    }
}

fn edge(from: u64, to: u64, kind: CfgEdgeKind) -> CfgEdgeDraft {
    CfgEdgeDraft {
        from,
        to,
        kind,
        site: from,
        conditional: kind == CfgEdgeKind::Branch,
    }
}

fn function(address: u64, cfg: FunctionCfg) -> CfgFunction {
    CfgFunction {
        id: FunctionId::new(format!("fn:0x{address:x}")),
        primary_name: "main".to_owned(),
        demangled_name: None,
        symbols: Vec::new(),
        language: Language::Rust,
        kind: FunctionKind::Normal,
        address,
        size: 0x40,
        section: ".text".to_owned(),
        source: None,
        inline_frames: Vec::new(),
        noreturn: None,
        cfg,
        wcet: None,
    }
}

fn analyze_with(program: &ProgramCfg, text: &str) -> (f64, FlowFacts) {
    let mut constrained = program.clone();
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(text, "conflict.ffx").expect("parse");
    facts
        .apply_document(document, program)
        .expect("apply conflict");
    let _ = analyze_program(&mut constrained, &facts);
    let cycles = constrained.functions[0]
        .wcet
        .as_ref()
        .expect("function WCET")
        .cycles
        .expect("finite cycles");
    (cycles, facts)
}

fn analyze_with_for(program: &ProgramCfg, text: &str, address: u64) -> (f64, FlowFacts) {
    let mut constrained = program.clone();
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(text, "conflict.ffx").expect("parse");
    facts
        .apply_document(document, program)
        .expect("apply conflict");
    let _ = analyze_program(&mut constrained, &facts);
    let cycles = constrained
        .functions
        .iter()
        .find(|function| function.address == address)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite function cycles");
    (cycles, facts)
}

fn analyze_baseline_for(program: &ProgramCfg, address: u64) -> f64 {
    let mut program = program.clone();
    let _ = analyze_program(&mut program, &facts());
    program
        .functions
        .iter()
        .find(|function| function.address == address)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite function cycles")
}

fn analyze_baseline(program: &ProgramCfg) -> f64 {
    let mut program = program.clone();
    let _ = analyze_program(&mut program, &facts());
    program.functions[0]
        .wcet
        .as_ref()
        .expect("function WCET")
        .cycles
        .expect("finite cycles")
}

fn diamond_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![
                block(0x1000, CfgTerminator::Branch, 1.0),
                block(0x1002, CfgTerminator::Fallthrough, 10.0),
                block(0x1004, CfgTerminator::Fallthrough, 20.0),
                block(0x1006, CfgTerminator::Return, 1.0),
                block(0x1008, CfgTerminator::Fallthrough, 5.0),
            ],
            vec![
                edge(0x1000, 0x1002, CfgEdgeKind::Branch),
                edge(0x1000, 0x1008, CfgEdgeKind::Fallthrough),
                edge(0x1002, 0x1004, CfgEdgeKind::Fallthrough),
                edge(0x1004, 0x1006, CfgEdgeKind::Fallthrough),
                edge(0x1008, 0x1006, CfgEdgeKind::Fallthrough),
            ],
            Some(0x1000),
        ),
    )])
}

fn loop_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x2000,
        FunctionCfg::build(
            vec![
                block(0x2000, CfgTerminator::Fallthrough, 1.0),
                block(0x2002, CfgTerminator::Branch, 1.0),
                block(0x2004, CfgTerminator::Fallthrough, 10.0),
                block(0x2006, CfgTerminator::Fallthrough, 20.0),
                block(0x2008, CfgTerminator::Fallthrough, 5.0),
                block(0x200a, CfgTerminator::Branch, 1.0),
                block(0x200c, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x2000, 0x2002, CfgEdgeKind::Fallthrough),
                edge(0x2002, 0x2004, CfgEdgeKind::Branch),
                edge(0x2002, 0x2008, CfgEdgeKind::Fallthrough),
                edge(0x2004, 0x2006, CfgEdgeKind::Fallthrough),
                edge(0x2006, 0x200a, CfgEdgeKind::Fallthrough),
                edge(0x2008, 0x200a, CfgEdgeKind::Fallthrough),
                edge(0x200a, 0x2002, CfgEdgeKind::Branch),
                edge(0x200a, 0x200c, CfgEdgeKind::Fallthrough),
            ],
            Some(0x2000),
        ),
    )])
}

fn mixed_unordered_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x9000,
        FunctionCfg::build(
            vec![
                block(0x9000, CfgTerminator::Fallthrough, 1.0),
                block(0x9002, CfgTerminator::Branch, 1.0),
                block(0x9004, CfgTerminator::Fallthrough, 100.0),
                block(0x9006, CfgTerminator::Fallthrough, 20.0),
                block(0x9008, CfgTerminator::Fallthrough, 5.0),
                block(0x900a, CfgTerminator::Branch, 1.0),
                block(0x900c, CfgTerminator::Branch, 1.0),
                block(0x900e, CfgTerminator::Fallthrough, 1.0),
                block(0x9010, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x9000, 0x9002, CfgEdgeKind::Fallthrough),
                edge(0x9002, 0x9004, CfgEdgeKind::Branch),
                edge(0x9002, 0x9008, CfgEdgeKind::Fallthrough),
                edge(0x9004, 0x9006, CfgEdgeKind::Fallthrough),
                edge(0x9006, 0x900a, CfgEdgeKind::Fallthrough),
                edge(0x9008, 0x900a, CfgEdgeKind::Fallthrough),
                edge(0x900a, 0x9002, CfgEdgeKind::Branch),
                edge(0x900a, 0x900c, CfgEdgeKind::Fallthrough),
                edge(0x900c, 0x900e, CfgEdgeKind::Branch),
                edge(0x900c, 0x9010, CfgEdgeKind::Fallthrough),
                edge(0x900e, 0x9010, CfgEdgeKind::Fallthrough),
            ],
            Some(0x9000),
        ),
    )])
}

fn mixed_specific_cross_program() -> ProgramCfg {
    let caller = FunctionCfg::build(
        vec![
            block(0x7600, CfgTerminator::Fallthrough, 1.0),
            block(0x7602, CfgTerminator::Branch, 1.0),
            block(0x7604, CfgTerminator::Fallthrough, 50.0),
            block(0x7606, CfgTerminator::Branch, 1.0),
            call_block(0x7608, 1.0, 0x9000),
            block(0x760a, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x7600, 0x7602, CfgEdgeKind::Fallthrough),
            edge(0x7602, 0x7604, CfgEdgeKind::Branch),
            edge(0x7602, 0x7608, CfgEdgeKind::Fallthrough),
            edge(0x7604, 0x7606, CfgEdgeKind::Fallthrough),
            edge(0x7606, 0x7602, CfgEdgeKind::Branch),
            edge(0x7606, 0x7608, CfgEdgeKind::Fallthrough),
            edge(0x7608, 0x760a, CfgEdgeKind::CallReturn),
        ],
        Some(0x7600),
    );
    let helper = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Fallthrough, 1.0),
            block(0x9002, CfgTerminator::Return, 1.0),
        ],
        vec![edge(0x9000, 0x9002, CfgEdgeKind::Fallthrough)],
        Some(0x9000),
    );
    ProgramCfg::new(vec![
        named_function(0x7600, "main", caller),
        named_function(0x9000, "helper", helper),
    ])
}

fn top_tested_loop_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x7400,
        FunctionCfg::build(
            vec![
                block(0x7400, CfgTerminator::Fallthrough, 1.0),
                block(0x7402, CfgTerminator::Branch, 1.0),
                block(0x7404, CfgTerminator::Fallthrough, 100.0),
                block(0x7406, CfgTerminator::Branch, 1.0),
                block(0x7408, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x7400, 0x7402, CfgEdgeKind::Fallthrough),
                edge(0x7402, 0x7404, CfgEdgeKind::Branch),
                edge(0x7402, 0x7408, CfgEdgeKind::Fallthrough),
                edge(0x7404, 0x7406, CfgEdgeKind::Fallthrough),
                edge(0x7406, 0x7402, CfgEdgeKind::Branch),
            ],
            Some(0x7400),
        ),
    )])
}

fn disjoint_loop_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x7100,
        FunctionCfg::build(
            vec![
                block(0x7100, CfgTerminator::Fallthrough, 1.0),
                block(0x7102, CfgTerminator::Branch, 1.0),
                block(0x7104, CfgTerminator::Fallthrough, 100.0),
                block(0x7106, CfgTerminator::Branch, 1.0),
                block(0x7108, CfgTerminator::Branch, 1.0),
                block(0x710a, CfgTerminator::Fallthrough, 200.0),
                block(0x710c, CfgTerminator::Branch, 1.0),
                block(0x710e, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x7100, 0x7102, CfgEdgeKind::Fallthrough),
                edge(0x7102, 0x7104, CfgEdgeKind::Branch),
                edge(0x7102, 0x7108, CfgEdgeKind::Fallthrough),
                edge(0x7104, 0x7106, CfgEdgeKind::Fallthrough),
                edge(0x7106, 0x7102, CfgEdgeKind::Branch),
                edge(0x7106, 0x7108, CfgEdgeKind::Fallthrough),
                edge(0x7108, 0x710a, CfgEdgeKind::Branch),
                edge(0x7108, 0x710e, CfgEdgeKind::Fallthrough),
                edge(0x710a, 0x710c, CfgEdgeKind::Fallthrough),
                edge(0x710c, 0x7108, CfgEdgeKind::Branch),
                edge(0x710c, 0x710e, CfgEdgeKind::Fallthrough),
            ],
            Some(0x7100),
        ),
    )])
}

fn named_function(address: u64, name: &str, cfg: FunctionCfg) -> CfgFunction {
    let mut function = function(address, cfg);
    function.primary_name = name.to_owned();
    function
}

fn partition_diamond_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x5000,
        FunctionCfg::build(
            vec![
                block(0x5000, CfgTerminator::Fallthrough, 1.0),
                block(0x5002, CfgTerminator::Branch, 1.0),
                block(0x5004, CfgTerminator::Fallthrough, 2.0),
                block(0x5006, CfgTerminator::Fallthrough, 5.0),
                block(0x5008, CfgTerminator::Fallthrough, 1.0),
                block(0x500a, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x5000, 0x5002, CfgEdgeKind::Fallthrough),
                edge(0x5002, 0x5004, CfgEdgeKind::Branch),
                edge(0x5002, 0x5006, CfgEdgeKind::Fallthrough),
                edge(0x5004, 0x5008, CfgEdgeKind::Fallthrough),
                edge(0x5006, 0x5008, CfgEdgeKind::Fallthrough),
                edge(0x5008, 0x500a, CfgEdgeKind::Fallthrough),
            ],
            Some(0x5000),
        ),
    )])
}

fn fact_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x6000,
        FunctionCfg::build(
            vec![
                block(0x6000, CfgTerminator::Branch, 1.0),
                block(0x6002, CfgTerminator::Branch, 1.0),
                block(0x6004, CfgTerminator::Fallthrough, 10.0),
                block(0x6006, CfgTerminator::Fallthrough, 1.0),
                block(0x6008, CfgTerminator::Fallthrough, 1.0),
                block(0x600a, CfgTerminator::Return, 1.0),
                block(0x600b, CfgTerminator::Fallthrough, 50.0),
            ],
            vec![
                edge(0x6000, 0x6002, CfgEdgeKind::Branch),
                edge(0x6000, 0x600b, CfgEdgeKind::Fallthrough),
                edge(0x6002, 0x6004, CfgEdgeKind::Branch),
                edge(0x6002, 0x6006, CfgEdgeKind::Fallthrough),
                edge(0x6004, 0x6008, CfgEdgeKind::Fallthrough),
                edge(0x6006, 0x6008, CfgEdgeKind::Fallthrough),
                edge(0x6008, 0x600a, CfgEdgeKind::Fallthrough),
                edge(0x600b, 0x600a, CfgEdgeKind::Fallthrough),
            ],
            Some(0x6000),
        ),
    )])
}

fn ordered_fact_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x7000,
        FunctionCfg::build(
            vec![
                block(0x7000, CfgTerminator::Fallthrough, 1.0),
                block(0x7002, CfgTerminator::Branch, 1.0),
                block(0x7004, CfgTerminator::Branch, 1.0),
                block(0x7006, CfgTerminator::Fallthrough, 10.0),
                block(0x7008, CfgTerminator::Fallthrough, 1.0),
                block(0x700a, CfgTerminator::Fallthrough, 1.0),
                block(0x7010, CfgTerminator::Branch, 1.0),
                block(0x7012, CfgTerminator::Fallthrough, 10.0),
                block(0x7014, CfgTerminator::Fallthrough, 1.0),
                block(0x7016, CfgTerminator::Fallthrough, 1.0),
                block(0x701c, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x7000, 0x7002, CfgEdgeKind::Fallthrough),
                edge(0x7002, 0x7004, CfgEdgeKind::Branch),
                edge(0x7002, 0x7010, CfgEdgeKind::Fallthrough),
                edge(0x7004, 0x7006, CfgEdgeKind::Branch),
                edge(0x7004, 0x7008, CfgEdgeKind::Fallthrough),
                edge(0x7006, 0x700a, CfgEdgeKind::Fallthrough),
                edge(0x7008, 0x700a, CfgEdgeKind::Fallthrough),
                edge(0x700a, 0x701c, CfgEdgeKind::Fallthrough),
                edge(0x7010, 0x7012, CfgEdgeKind::Branch),
                edge(0x7010, 0x7016, CfgEdgeKind::Fallthrough),
                edge(0x7012, 0x7014, CfgEdgeKind::Fallthrough),
                edge(0x7014, 0x7010, CfgEdgeKind::Branch),
                edge(0x7016, 0x701c, CfgEdgeKind::Fallthrough),
            ],
            Some(0x7000),
        ),
    )])
}

fn cross_partition_program() -> ProgramCfg {
    let caller_cfg = FunctionCfg::build(
        vec![
            block(0x8000, CfgTerminator::Fallthrough, 1.0),
            block(0x8002, CfgTerminator::Branch, 1.0),
            block(0x8004, CfgTerminator::Branch, 1.0),
            block(0x8006, CfgTerminator::Fallthrough, 1.0),
            block(0x8008, CfgTerminator::Fallthrough, 1.0),
            block(0x800a, CfgTerminator::Fallthrough, 1.0),
            block(0x8010, CfgTerminator::Fallthrough, 50.0),
            call_block(0x8012, 1.0, 0x9000),
            block(0x8014, CfgTerminator::Fallthrough, 1.0),
            block(0x801c, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x8000, 0x8002, CfgEdgeKind::Fallthrough),
            edge(0x8002, 0x8004, CfgEdgeKind::Branch),
            edge(0x8002, 0x8010, CfgEdgeKind::Fallthrough),
            edge(0x8004, 0x8006, CfgEdgeKind::Branch),
            edge(0x8004, 0x8008, CfgEdgeKind::Fallthrough),
            edge(0x8006, 0x800a, CfgEdgeKind::Fallthrough),
            edge(0x8008, 0x800a, CfgEdgeKind::Fallthrough),
            edge(0x800a, 0x801c, CfgEdgeKind::Fallthrough),
            edge(0x8010, 0x8012, CfgEdgeKind::Fallthrough),
            edge(0x8012, 0x8014, CfgEdgeKind::CallReturn),
            edge(0x8014, 0x801c, CfgEdgeKind::Fallthrough),
        ],
        Some(0x8000),
    );
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Fallthrough, 1.0),
            block(0x9002, CfgTerminator::Fallthrough, 1.0),
            block(0x9004, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x9000, 0x9002, CfgEdgeKind::Fallthrough),
            edge(0x9002, 0x9004, CfgEdgeKind::Fallthrough),
        ],
        Some(0x9000),
    );
    ProgramCfg::new(vec![
        named_function(0x8000, "main", caller_cfg),
        named_function(0x9000, "helper", helper_cfg),
    ])
}

fn multi_group_cross_program() -> ProgramCfg {
    let caller_cfg = FunctionCfg::build(
        vec![
            block(0xa000, CfgTerminator::Fallthrough, 1.0),
            block(0xa002, CfgTerminator::Branch, 1.0),
            block(0xa004, CfgTerminator::Branch, 1.0),
            block(0xa006, CfgTerminator::Fallthrough, 1.0),
            block(0xa008, CfgTerminator::Fallthrough, 1.0),
            block(0xa00a, CfgTerminator::Fallthrough, 1.0),
            block(0xa010, CfgTerminator::Fallthrough, 50.0),
            call_block(0xa012, 1.0, 0xb000),
            block(0xa014, CfgTerminator::Fallthrough, 1.0),
            call_block(0xa016, 1.0, 0xb000),
            block(0xa018, CfgTerminator::Fallthrough, 1.0),
            block(0xa01c, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0xa000, 0xa002, CfgEdgeKind::Fallthrough),
            edge(0xa002, 0xa004, CfgEdgeKind::Branch),
            edge(0xa002, 0xa010, CfgEdgeKind::Fallthrough),
            edge(0xa004, 0xa006, CfgEdgeKind::Branch),
            edge(0xa004, 0xa008, CfgEdgeKind::Fallthrough),
            edge(0xa006, 0xa00a, CfgEdgeKind::Fallthrough),
            edge(0xa008, 0xa00a, CfgEdgeKind::Fallthrough),
            edge(0xa00a, 0xa01c, CfgEdgeKind::Fallthrough),
            edge(0xa010, 0xa012, CfgEdgeKind::Fallthrough),
            edge(0xa012, 0xa014, CfgEdgeKind::CallReturn),
            edge(0xa014, 0xa016, CfgEdgeKind::Fallthrough),
            edge(0xa016, 0xa018, CfgEdgeKind::CallReturn),
            edge(0xa018, 0xa01c, CfgEdgeKind::Fallthrough),
        ],
        Some(0xa000),
    );
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0xb000, CfgTerminator::Fallthrough, 1.0),
            block(0xb002, CfgTerminator::Fallthrough, 1.0),
            block(0xb004, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0xb000, 0xb002, CfgEdgeKind::Fallthrough),
            edge(0xb002, 0xb004, CfgEdgeKind::Fallthrough),
        ],
        Some(0xb000),
    );
    ProgramCfg::new(vec![
        named_function(0xa000, "main", caller_cfg),
        named_function(0xb000, "helper", helper_cfg),
    ])
}

fn loop_cross_partition_program() -> ProgramCfg {
    let caller_cfg = FunctionCfg::build(
        vec![
            block(0xc000, CfgTerminator::Fallthrough, 1.0),
            block(0xc002, CfgTerminator::Branch, 1.0),
            block(0xc004, CfgTerminator::Branch, 1.0),
            block(0xc006, CfgTerminator::Fallthrough, 1.0),
            block(0xc008, CfgTerminator::Fallthrough, 1.0),
            block(0xc00a, CfgTerminator::Fallthrough, 1.0),
            block(0xc010, CfgTerminator::Branch, 1.0),
            call_block(0xc012, 1.0, 0x9000),
            block(0xc014, CfgTerminator::Branch, 1.0),
            block(0xc016, CfgTerminator::Fallthrough, 1.0),
            block(0xc01c, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0xc000, 0xc002, CfgEdgeKind::Fallthrough),
            edge(0xc002, 0xc004, CfgEdgeKind::Branch),
            edge(0xc002, 0xc010, CfgEdgeKind::Fallthrough),
            edge(0xc004, 0xc006, CfgEdgeKind::Branch),
            edge(0xc004, 0xc008, CfgEdgeKind::Fallthrough),
            edge(0xc006, 0xc00a, CfgEdgeKind::Fallthrough),
            edge(0xc008, 0xc00a, CfgEdgeKind::Fallthrough),
            edge(0xc00a, 0xc01c, CfgEdgeKind::Fallthrough),
            edge(0xc010, 0xc012, CfgEdgeKind::Branch),
            edge(0xc010, 0xc016, CfgEdgeKind::Fallthrough),
            edge(0xc012, 0xc014, CfgEdgeKind::CallReturn),
            edge(0xc014, 0xc010, CfgEdgeKind::Branch),
            edge(0xc016, 0xc01c, CfgEdgeKind::Fallthrough),
        ],
        Some(0xc000),
    );
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Branch, 1.0),
            block(0x9002, CfgTerminator::Fallthrough, 50.0),
            block(0x9004, CfgTerminator::Fallthrough, 1.0),
            block(0x9006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x9000, 0x9002, CfgEdgeKind::Branch),
            edge(0x9000, 0x9004, CfgEdgeKind::Fallthrough),
            edge(0x9002, 0x9006, CfgEdgeKind::Fallthrough),
            edge(0x9004, 0x9006, CfgEdgeKind::Fallthrough),
        ],
        Some(0x9000),
    );
    ProgramCfg::new(vec![
        named_function(0xc000, "main", caller_cfg),
        named_function(0x9000, "helper", helper_cfg),
    ])
}

fn specific_iteration_cross_program() -> ProgramCfg {
    let caller_cfg = FunctionCfg::build(
        vec![
            block(0xd000, CfgTerminator::Fallthrough, 1.0),
            block(0xd002, CfgTerminator::Branch, 1.0),
            block(0xd004, CfgTerminator::Branch, 1.0),
            block(0xd006, CfgTerminator::Fallthrough, 1.0),
            block(0xd008, CfgTerminator::Fallthrough, 1.0),
            block(0xd00a, CfgTerminator::Fallthrough, 1.0),
            block(0xd010, CfgTerminator::Fallthrough, 1.0),
            call_block(0xd012, 1.0, 0x9000),
            block(0xd014, CfgTerminator::Branch, 1.0),
            block(0xd016, CfgTerminator::Fallthrough, 1.0),
            block(0xd01c, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0xd000, 0xd002, CfgEdgeKind::Fallthrough),
            edge(0xd002, 0xd004, CfgEdgeKind::Branch),
            edge(0xd002, 0xd010, CfgEdgeKind::Fallthrough),
            edge(0xd004, 0xd006, CfgEdgeKind::Branch),
            edge(0xd004, 0xd008, CfgEdgeKind::Fallthrough),
            edge(0xd006, 0xd00a, CfgEdgeKind::Fallthrough),
            edge(0xd008, 0xd00a, CfgEdgeKind::Fallthrough),
            edge(0xd00a, 0xd01c, CfgEdgeKind::Fallthrough),
            edge(0xd010, 0xd012, CfgEdgeKind::Fallthrough),
            edge(0xd012, 0xd014, CfgEdgeKind::CallReturn),
            edge(0xd014, 0xd010, CfgEdgeKind::Branch),
            edge(0xd014, 0xd016, CfgEdgeKind::Fallthrough),
            edge(0xd016, 0xd01c, CfgEdgeKind::Fallthrough),
        ],
        Some(0xd000),
    );
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Branch, 1.0),
            block(0x9002, CfgTerminator::Fallthrough, 50.0),
            block(0x9004, CfgTerminator::Fallthrough, 1.0),
            block(0x9006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x9000, 0x9002, CfgEdgeKind::Branch),
            edge(0x9000, 0x9004, CfgEdgeKind::Fallthrough),
            edge(0x9002, 0x9006, CfgEdgeKind::Fallthrough),
            edge(0x9004, 0x9006, CfgEdgeKind::Fallthrough),
        ],
        Some(0x9000),
    );
    ProgramCfg::new(vec![
        named_function(0xd000, "main", caller_cfg),
        named_function(0x9000, "helper", helper_cfg),
    ])
}

fn monolithic_top_tested_cross_program() -> ProgramCfg {
    let caller_cfg = FunctionCfg::build(
        vec![
            block(0xe000, CfgTerminator::Fallthrough, 1.0),
            block(0xe002, CfgTerminator::Branch, 1.0),
            call_block(0xe004, 1.0, 0x9000),
            block(0xe006, CfgTerminator::Fallthrough, 1.0),
            block(0xe00a, CfgTerminator::Fallthrough, 1.0),
            block(0xe00c, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0xe000, 0xe002, CfgEdgeKind::Fallthrough),
            edge(0xe002, 0xe004, CfgEdgeKind::Branch),
            edge(0xe002, 0xe00a, CfgEdgeKind::Fallthrough),
            edge(0xe004, 0xe006, CfgEdgeKind::CallReturn),
            edge(0xe006, 0xe002, CfgEdgeKind::Branch),
            edge(0xe00a, 0xe00c, CfgEdgeKind::Fallthrough),
        ],
        Some(0xe000),
    );
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Branch, 1.0),
            block(0x9002, CfgTerminator::Fallthrough, 50.0),
            block(0x9004, CfgTerminator::Fallthrough, 1.0),
            block(0x9006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x9000, 0x9002, CfgEdgeKind::Branch),
            edge(0x9000, 0x9004, CfgEdgeKind::Fallthrough),
            edge(0x9002, 0x9006, CfgEdgeKind::Fallthrough),
            edge(0x9004, 0x9006, CfgEdgeKind::Fallthrough),
        ],
        Some(0x9000),
    );
    ProgramCfg::new(vec![
        named_function(0xe000, "main", caller_cfg),
        named_function(0x9000, "helper", helper_cfg),
    ])
}

fn analyze_nested_program(program: &ProgramCfg, conflict: &str) -> (f64, FlowFacts) {
    let text = format!(
        r#"
<flowfacts>
  <function name="main">
    {conflict}
  </function>
</flowfacts>
"#
    );
    let mut facts = facts();
    let document =
        FlowFactDocument::parse_text(&text, "nested-loop.ffx").expect("parse nested loop conflict");
    facts
        .apply_document(document, program)
        .expect("apply nested loop conflict");
    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let cycles = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xf000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite caller cycles");
    (cycles, facts)
}

fn nested_loop_ordered_program() -> ProgramCfg {
    let caller_cfg = FunctionCfg::build(
        vec![
            block(0xf000, CfgTerminator::Fallthrough, 1.0),
            block(0xf002, CfgTerminator::Branch, 1.0),
            block(0xf004, CfgTerminator::Fallthrough, 10.0),
            block(0xf006, CfgTerminator::Branch, 1.0),
            call_block(0xf008, 1.0, 0x9000),
            block(0xf00a, CfgTerminator::Branch, 1.0),
            block(0xf00c, CfgTerminator::Fallthrough, 1.0),
            block(0xf020, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0xf000, 0xf002, CfgEdgeKind::Fallthrough),
            edge(0xf002, 0xf004, CfgEdgeKind::Branch),
            edge(0xf002, 0xf020, CfgEdgeKind::Fallthrough),
            edge(0xf004, 0xf006, CfgEdgeKind::Fallthrough),
            edge(0xf006, 0xf008, CfgEdgeKind::Branch),
            edge(0xf006, 0xf00a, CfgEdgeKind::Fallthrough),
            edge(0xf008, 0xf00c, CfgEdgeKind::CallReturn),
            edge(0xf00c, 0xf006, CfgEdgeKind::Branch),
            edge(0xf00a, 0xf002, CfgEdgeKind::Branch),
            edge(0xf00a, 0xf020, CfgEdgeKind::Fallthrough),
        ],
        Some(0xf000),
    );
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Branch, 1.0),
            block(0x9002, CfgTerminator::Fallthrough, 50.0),
            block(0x9004, CfgTerminator::Fallthrough, 1.0),
            block(0x9006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x9000, 0x9002, CfgEdgeKind::Branch),
            edge(0x9000, 0x9004, CfgEdgeKind::Fallthrough),
            edge(0x9002, 0x9006, CfgEdgeKind::Fallthrough),
            edge(0x9004, 0x9006, CfgEdgeKind::Fallthrough),
        ],
        Some(0x9000),
    );
    ProgramCfg::new(vec![
        named_function(0xf000, "main", caller_cfg),
        named_function(0x9000, "helper", helper_cfg),
    ])
}

fn nested_partition_diamond_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x6000,
        FunctionCfg::build(
            vec![
                block(0x6000, CfgTerminator::Fallthrough, 1.0),
                block(0x6002, CfgTerminator::Branch, 1.0),
                block(0x6004, CfgTerminator::Branch, 1.0),
                block(0x6006, CfgTerminator::Fallthrough, 5.0),
                block(0x6008, CfgTerminator::Fallthrough, 2.0),
                block(0x600a, CfgTerminator::Fallthrough, 7.0),
                block(0x600c, CfgTerminator::Fallthrough, 1.0),
                block(0x600e, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x6000, 0x6002, CfgEdgeKind::Fallthrough),
                edge(0x6002, 0x6004, CfgEdgeKind::Branch),
                edge(0x6002, 0x6006, CfgEdgeKind::Fallthrough),
                edge(0x6004, 0x6008, CfgEdgeKind::Branch),
                edge(0x6004, 0x600a, CfgEdgeKind::Fallthrough),
                edge(0x6008, 0x600c, CfgEdgeKind::Fallthrough),
                edge(0x600a, 0x600c, CfgEdgeKind::Fallthrough),
                edge(0x6006, 0x600c, CfgEdgeKind::Fallthrough),
                edge(0x600c, 0x600e, CfgEdgeKind::Fallthrough),
            ],
            Some(0x6000),
        ),
    )])
}

fn loop_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x7000,
        FunctionCfg::build(
            vec![
                block(0x7000, CfgTerminator::Fallthrough, 1.0),
                block(0x7002, CfgTerminator::Branch, 1.0),
                block(0x7004, CfgTerminator::Branch, 1.0),
                block(0x7006, CfgTerminator::Fallthrough, 2.0),
                block(0x7008, CfgTerminator::Fallthrough, 7.0),
                block(0x700a, CfgTerminator::Fallthrough, 1.0),
                block(0x700c, CfgTerminator::Fallthrough, 1.0),
                block(0x700e, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x7000, 0x7002, CfgEdgeKind::Fallthrough),
                edge(0x7002, 0x7004, CfgEdgeKind::Branch),
                edge(0x7002, 0x700e, CfgEdgeKind::Fallthrough),
                edge(0x7004, 0x7006, CfgEdgeKind::Branch),
                edge(0x7004, 0x7008, CfgEdgeKind::Fallthrough),
                edge(0x7006, 0x700a, CfgEdgeKind::Fallthrough),
                edge(0x7008, 0x700a, CfgEdgeKind::Fallthrough),
                edge(0x700a, 0x700c, CfgEdgeKind::Fallthrough),
                edge(0x700c, 0x7002, CfgEdgeKind::Branch),
            ],
            Some(0x7000),
        ),
    )])
}

fn root_loop_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x8000,
        FunctionCfg::build(
            vec![
                block(0x8000, CfgTerminator::Branch, 1.0),
                block(0x8002, CfgTerminator::Fallthrough, 1.0),
                block(0x8004, CfgTerminator::Fallthrough, 1.0),
                block(0x8006, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x8000, 0x8002, CfgEdgeKind::Branch),
                edge(0x8000, 0x8006, CfgEdgeKind::Fallthrough),
                edge(0x8002, 0x8004, CfgEdgeKind::Fallthrough),
                edge(0x8004, 0x8000, CfgEdgeKind::Branch),
            ],
            Some(0x8000),
        ),
    )])
}

fn call_partition_program() -> ProgramCfg {
    let caller = FunctionCfg::build(
        vec![
            block(0x9000, CfgTerminator::Fallthrough, 1.0),
            block(0x9002, CfgTerminator::Branch, 1.0),
            call_block(0x9004, 2.0, 0x2000),
            block(0x9006, CfgTerminator::Fallthrough, 1.0),
            block(0x9008, CfgTerminator::Return, 1.0),
            block(0x900a, CfgTerminator::Fallthrough, 5.0),
        ],
        vec![
            edge(0x9000, 0x9002, CfgEdgeKind::Fallthrough),
            edge(0x9002, 0x9004, CfgEdgeKind::Branch),
            edge(0x9002, 0x900a, CfgEdgeKind::Fallthrough),
            edge(0x9004, 0x9006, CfgEdgeKind::CallReturn),
            edge(0x9006, 0x9008, CfgEdgeKind::Fallthrough),
            edge(0x900a, 0x9008, CfgEdgeKind::Fallthrough),
        ],
        Some(0x9000),
    );
    straight_callee_program(caller)
}

fn simple_partition_objective(program: &ProgramCfg, facts: &FlowFacts) -> f64 {
    simple_partition_objective_with_calls(program, facts, &BTreeMap::new())
}

fn simple_partition_objective_with_calls(
    program: &ProgramCfg,
    facts: &FlowFacts,
    call_cycles: &BTreeMap<BlockId, f64>,
) -> f64 {
    let function = &program.functions[0];
    let entry = function.cfg.entry.expect("entry");
    solve_simple_ipet(
        &function.cfg,
        entry,
        call_cycles,
        facts,
        &function.id,
        FactScope::Insensitive,
    )
    .expect("simple IPET")
    .objective
}

fn partitioned_solution(program: &ProgramCfg, facts: &FlowFacts) -> CfgIpetSolution {
    let mut program = program.clone();
    let _ = analyze_program(&mut program, facts);
    let wcet = program.functions[0].wcet.as_ref().expect("function WCET");
    assert_ne!(wcet.status, CfgWcetStatus::Unbounded);
    wcet.ipet.clone().expect("IPET solution")
}

fn state_partition_solution(
    program: &ProgramCfg,
    board: &BoardProfile,
    allow_partition: bool,
) -> CfgIpetSolution {
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    state_partition_solution_with_facts(program, &facts, allow_partition)
}

fn state_partition_solution_with_facts(
    program: &ProgramCfg,
    facts: &FlowFacts,
    allow_partition: bool,
) -> CfgIpetSolution {
    let function = &program.functions[0];
    let entry = function.cfg.entry.expect("entry");
    let analysis = crate::cfg_graph::analyze(&function.cfg);
    let reachable: BTreeSet<NodeIndex> = function
        .cfg
        .blocks_by_address
        .values()
        .copied()
        .filter(|node| analysis.reachable.contains(&function.cfg.graph[*node].id))
        .collect();
    let loops = build_loops(
        &function.cfg,
        entry,
        &analysis,
        facts,
        FactScope::Insensitive,
    )
    .expect("loops");
    let models = build_cache_ipet_models(program, &function.cfg, &reachable);
    let persistence = super::CachePersistenceModels::default();
    let stalls = pipeline_edge_stalls(program, &function.cfg);
    solve_function_with_state_products(
        &function.cfg,
        entry,
        &reachable,
        &BTreeMap::new(),
        facts,
        &function.id,
        FactScope::Insensitive,
        &loops,
        &models,
        &persistence,
        None,
        &stalls,
        None,
        None,
        None,
        None,
        None,
        allow_partition,
    )
    .expect("state-product IPET")
    .expect("state product available")
    .solution
}

fn cache_partition_diamond_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![
                block(0x1000, CfgTerminator::Fallthrough, 1.0),
                block(0x1002, CfgTerminator::Branch, 1.0),
                block(0x1004, CfgTerminator::Fallthrough, 2.0),
                block(0x1006, CfgTerminator::Fallthrough, 3.0),
                block(0x1008, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
                edge(0x1002, 0x1004, CfgEdgeKind::Branch),
                edge(0x1002, 0x1006, CfgEdgeKind::Fallthrough),
                edge(0x1004, 0x1008, CfgEdgeKind::Fallthrough),
                edge(0x1006, 0x1008, CfgEdgeKind::Fallthrough),
            ],
            Some(0x1000),
        ),
    )])
}

fn cache_loop_body_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x3000,
        FunctionCfg::build(
            vec![
                block(0x3000, CfgTerminator::Fallthrough, 1.0),
                block(0x3002, CfgTerminator::Branch, 1.0),
                block(0x3004, CfgTerminator::Branch, 1.0),
                block(0x3006, CfgTerminator::Fallthrough, 2.0),
                block(0x3008, CfgTerminator::Fallthrough, 3.0),
                block(0x300a, CfgTerminator::Fallthrough, 1.0),
                block(0x3010, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x3000, 0x3002, CfgEdgeKind::Fallthrough),
                edge(0x3002, 0x3004, CfgEdgeKind::Branch),
                edge(0x3002, 0x3010, CfgEdgeKind::Fallthrough),
                edge(0x3004, 0x3006, CfgEdgeKind::Branch),
                edge(0x3004, 0x3008, CfgEdgeKind::Fallthrough),
                edge(0x3006, 0x300a, CfgEdgeKind::Fallthrough),
                edge(0x3008, 0x300a, CfgEdgeKind::Fallthrough),
                edge(0x300a, 0x3002, CfgEdgeKind::Branch),
            ],
            Some(0x3000),
        ),
    )])
}

fn nested_state_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x4000,
        FunctionCfg::build(
            vec![
                block(0x4000, CfgTerminator::Fallthrough, 1.0),
                block(0x4002, CfgTerminator::Branch, 1.0),
                block(0x4004, CfgTerminator::Branch, 1.0),
                block(0x4006, CfgTerminator::Fallthrough, 4.0),
                block(0x4008, CfgTerminator::Fallthrough, 2.0),
                block(0x400a, CfgTerminator::Fallthrough, 1.0),
                block(0x400c, CfgTerminator::Fallthrough, 0.5),
                block(0x4010, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x4000, 0x4002, CfgEdgeKind::Fallthrough),
                edge(0x4002, 0x4004, CfgEdgeKind::Branch),
                edge(0x4002, 0x400c, CfgEdgeKind::Fallthrough),
                edge(0x4004, 0x4006, CfgEdgeKind::Branch),
                edge(0x4004, 0x4008, CfgEdgeKind::Fallthrough),
                edge(0x4006, 0x400a, CfgEdgeKind::Fallthrough),
                edge(0x4008, 0x400a, CfgEdgeKind::Fallthrough),
                edge(0x400a, 0x4010, CfgEdgeKind::Fallthrough),
                edge(0x400c, 0x4010, CfgEdgeKind::Fallthrough),
            ],
            Some(0x4000),
        ),
    )])
}

fn deeply_nested_state_partition_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x5000,
        FunctionCfg::build(
            vec![
                block(0x5000, CfgTerminator::Fallthrough, 1.0),
                block(0x5002, CfgTerminator::Branch, 1.0),
                block(0x5004, CfgTerminator::Branch, 1.0),
                block(0x5006, CfgTerminator::Branch, 1.0),
                block(0x5008, CfgTerminator::Fallthrough, 5.0),
                block(0x500a, CfgTerminator::Fallthrough, 1.0),
                block(0x500c, CfgTerminator::Fallthrough, 1.0),
                block(0x5010, CfgTerminator::Fallthrough, 1.0),
                block(0x5014, CfgTerminator::Fallthrough, 0.5),
                block(0x5020, CfgTerminator::Fallthrough, 0.5),
                block(0x5028, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x5000, 0x5002, CfgEdgeKind::Fallthrough),
                edge(0x5002, 0x5004, CfgEdgeKind::Branch),
                edge(0x5002, 0x5020, CfgEdgeKind::Fallthrough),
                edge(0x5004, 0x5006, CfgEdgeKind::Branch),
                edge(0x5004, 0x5014, CfgEdgeKind::Fallthrough),
                edge(0x5006, 0x5008, CfgEdgeKind::Branch),
                edge(0x5006, 0x500a, CfgEdgeKind::Fallthrough),
                edge(0x5008, 0x500c, CfgEdgeKind::Fallthrough),
                edge(0x500a, 0x500c, CfgEdgeKind::Fallthrough),
                edge(0x500c, 0x5010, CfgEdgeKind::Fallthrough),
                edge(0x5014, 0x5010, CfgEdgeKind::Fallthrough),
                edge(0x5010, 0x5028, CfgEdgeKind::Fallthrough),
                edge(0x5020, 0x5028, CfgEdgeKind::Fallthrough),
            ],
            Some(0x5000),
        ),
    )])
}

fn block_counts(solution: &CfgIpetSolution) -> BTreeMap<&str, u64> {
    solution
        .blocks
        .iter()
        .map(|block| (block.block.as_str(), block.executions))
        .collect()
}

fn call_site(site: u64, target: u64) -> CfgCallSite {
    CfgCallSite {
        site,
        target: Some(target),
        target_function: Some(FunctionId::new(format!("fn:0x{target:x}"))),
        direct: true,
        tail: false,
        conditional: false,
        heuristic: false,
        unresolved: false,
        null_target: false,
        noreturn: false,
        candidates: Vec::new(),
    }
}

fn recovered_call_site(site: u64) -> CfgCallSite {
    CfgCallSite {
        site,
        target: None,
        target_function: None,
        direct: false,
        tail: false,
        conditional: false,
        heuristic: true,
        unresolved: true,
        null_target: false,
        noreturn: false,
        candidates: Vec::new(),
    }
}

fn call_block(address: u64, cycles: f64, target: u64) -> CfgBlockDraft {
    let mut instruction = instruction(address, CfgTerminator::Call, cycles);
    instruction.is_call = true;
    CfgBlockDraft {
        address,
        size: 2,
        instructions: vec![instruction],
        calls: vec![call_site(address, target)],
        cycles: Some(CostRange::exact(cycles)),
        terminator: CfgTerminator::Call,
    }
}

fn straight_callee_program(caller: FunctionCfg) -> ProgramCfg {
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x2000, CfgTerminator::Fallthrough, 1.0),
            block(0x2002, CfgTerminator::Fallthrough, 1.0),
            block(0x2004, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x2000, 0x2002, CfgEdgeKind::Fallthrough),
            edge(0x2002, 0x2004, CfgEdgeKind::Fallthrough),
        ],
        Some(0x2000),
    );
    ProgramCfg::new(vec![
        named_function(0x1000, "main", caller),
        named_function(0x2000, "helper", helper_cfg),
    ])
}

fn branching_callee_program(caller: FunctionCfg) -> ProgramCfg {
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x2000, CfgTerminator::Fallthrough, 1.0),
            block(0x2002, CfgTerminator::Branch, 1.0),
            block(0x2004, CfgTerminator::Fallthrough, 1.0),
            block(0x2006, CfgTerminator::Fallthrough, 1.0),
            block(0x2008, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x2000, 0x2002, CfgEdgeKind::Fallthrough),
            edge(0x2002, 0x2004, CfgEdgeKind::Branch),
            edge(0x2002, 0x2006, CfgEdgeKind::Fallthrough),
            edge(0x2004, 0x2008, CfgEdgeKind::Fallthrough),
            edge(0x2006, 0x2008, CfgEdgeKind::Fallthrough),
        ],
        Some(0x2000),
    );
    ProgramCfg::new(vec![
        named_function(0x1000, "main", caller),
        named_function(0x2000, "helper", helper_cfg),
    ])
}

fn branch_caller_program() -> ProgramCfg {
    let caller = FunctionCfg::build(
        vec![
            block(0x1000, CfgTerminator::Fallthrough, 1.0),
            block(0x1002, CfgTerminator::Branch, 1.0),
            block(0x1004, CfgTerminator::Fallthrough, 50.0),
            call_block(0x1006, 2.0, 0x2000),
            block(0x1008, CfgTerminator::Fallthrough, 5.0),
            block(0x100a, CfgTerminator::Return, 1.0),
            block(0x100c, CfgTerminator::Fallthrough, 1.0),
            block(0x100e, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
            edge(0x1002, 0x1004, CfgEdgeKind::Branch),
            edge(0x1002, 0x100c, CfgEdgeKind::Fallthrough),
            edge(0x1004, 0x1006, CfgEdgeKind::Fallthrough),
            edge(0x1006, 0x1008, CfgEdgeKind::CallReturn),
            edge(0x1008, 0x100a, CfgEdgeKind::Fallthrough),
            edge(0x100c, 0x100e, CfgEdgeKind::Fallthrough),
        ],
        Some(0x1000),
    );
    straight_callee_program(caller)
}

fn loop_caller_program(branching: bool) -> ProgramCfg {
    let caller = FunctionCfg::build(
        vec![
            block(0x3000, CfgTerminator::Fallthrough, 1.0),
            block(0x3002, CfgTerminator::Branch, 1.0),
            call_block(0x3004, 1.0, 0x2000),
            block(0x3006, CfgTerminator::Fallthrough, 1.0),
            block(0x3008, CfgTerminator::Branch, 1.0),
            block(0x300a, CfgTerminator::Fallthrough, 50.0),
            block(0x300c, CfgTerminator::Fallthrough, 1.0),
            block(0x300e, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x3000, 0x3002, CfgEdgeKind::Fallthrough),
            edge(0x3002, 0x3004, CfgEdgeKind::Branch),
            edge(0x3002, 0x3008, CfgEdgeKind::Fallthrough),
            edge(0x3004, 0x3006, CfgEdgeKind::CallReturn),
            edge(0x3006, 0x3002, CfgEdgeKind::Branch),
            edge(0x3008, 0x300a, CfgEdgeKind::Branch),
            edge(0x3008, 0x300c, CfgEdgeKind::Fallthrough),
            edge(0x300a, 0x300e, CfgEdgeKind::Fallthrough),
            edge(0x300c, 0x300e, CfgEdgeKind::Fallthrough),
        ],
        Some(0x3000),
    );
    if branching {
        branching_callee_program(caller)
    } else {
        let helper_cfg = FunctionCfg::build(
            vec![
                block(0x2000, CfgTerminator::Fallthrough, 1.0),
                block(0x2002, CfgTerminator::Fallthrough, 1.0),
                block(0x2004, CfgTerminator::Fallthrough, 1.0),
                block(0x2006, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x2000, 0x2002, CfgEdgeKind::Fallthrough),
                edge(0x2002, 0x2004, CfgEdgeKind::Fallthrough),
                edge(0x2004, 0x2006, CfgEdgeKind::Fallthrough),
            ],
            Some(0x2000),
        );
        ProgramCfg::new(vec![
            named_function(0x1000, "main", caller),
            named_function(0x2000, "helper", helper_cfg),
        ])
    }
}

fn dominating_caller_cfg() -> FunctionCfg {
    FunctionCfg::build(
        vec![
            block(0x5000, CfgTerminator::Fallthrough, 1.0),
            call_block(0x5002, 1.0, 0x2000),
            block(0x5004, CfgTerminator::Branch, 1.0),
            block(0x5006, CfgTerminator::Fallthrough, 50.0),
            block(0x5008, CfgTerminator::Fallthrough, 1.0),
            block(0x500a, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x5000, 0x5002, CfgEdgeKind::Fallthrough),
            edge(0x5002, 0x5004, CfgEdgeKind::CallReturn),
            edge(0x5004, 0x5006, CfgEdgeKind::Branch),
            edge(0x5004, 0x5008, CfgEdgeKind::Fallthrough),
            edge(0x5006, 0x500a, CfgEdgeKind::Fallthrough),
            edge(0x5008, 0x500a, CfgEdgeKind::Fallthrough),
        ],
        Some(0x5000),
    )
}

fn dominating_call_program() -> ProgramCfg {
    let caller = dominating_caller_cfg();
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x2000, CfgTerminator::Fallthrough, 1.0),
            block(0x2002, CfgTerminator::Fallthrough, 1.0),
            block(0x2004, CfgTerminator::Fallthrough, 1.0),
            block(0x2006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x2000, 0x2002, CfgEdgeKind::Fallthrough),
            edge(0x2002, 0x2004, CfgEdgeKind::Fallthrough),
            edge(0x2004, 0x2006, CfgEdgeKind::Fallthrough),
        ],
        Some(0x2000),
    );
    ProgramCfg::new(vec![
        named_function(0x1000, "main", caller),
        named_function(0x2000, "helper", helper_cfg),
    ])
}

fn loop_callee_program() -> ProgramCfg {
    let caller = dominating_caller_cfg();
    let helper_cfg = FunctionCfg::build(
        vec![
            block(0x2000, CfgTerminator::Branch, 1.0),
            block(0x2002, CfgTerminator::Fallthrough, 1.0),
            block(0x2004, CfgTerminator::Fallthrough, 1.0),
            block(0x2006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x2000, 0x2002, CfgEdgeKind::Branch),
            edge(0x2000, 0x2006, CfgEdgeKind::Fallthrough),
            edge(0x2002, 0x2004, CfgEdgeKind::Fallthrough),
            edge(0x2004, 0x2000, CfgEdgeKind::Branch),
        ],
        Some(0x2000),
    );
    ProgramCfg::new(vec![
        named_function(0x1000, "main", caller),
        named_function(0x2000, "helper", helper_cfg),
    ])
}

#[test]
fn sese_partition_summarizes_diamond_exactly() {
    let program = partition_diamond_program();
    let facts = facts();
    let baseline = simple_partition_objective(&program, &facts);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution.partitioning.as_ref().expect("partitioning");
    assert_eq!(partitioning.regions, 1);
    assert_eq!(partitioning.summarized_blocks, 3);
    assert_eq!(partitioning.model, "sese-branch-regions");
    let counts = block_counts(&solution);
    assert_eq!(counts.get("bb:0x5002"), Some(&1));
    assert_eq!(counts.get("bb:0x5006"), Some(&1));
    assert!(!counts.contains_key("bb:0x5004"));
    assert!(
        solution
            .blocks
            .iter()
            .all(|block| !block.block.as_str().starts_with("bb:partition:"))
    );
}

#[test]
fn sese_partition_summarizes_nested_regions_exactly() {
    let program = nested_partition_diamond_program();
    let facts = facts();
    let baseline = simple_partition_objective(&program, &facts);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution.partitioning.as_ref().expect("partitioning");
    assert_eq!(partitioning.regions, 2);
    assert_eq!(partitioning.summarized_blocks, 5);
    let counts = block_counts(&solution);
    assert_eq!(counts.get("bb:0x600a"), Some(&1));
    assert!(!counts.contains_key("bb:0x6006"));
    assert!(!counts.contains_key("bb:0x6008"));
}

#[test]
fn sese_partition_handles_a_region_inside_a_loop() {
    let program = loop_partition_program();
    let facts = facts();
    let baseline = simple_partition_objective(&program, &facts);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution.partitioning.as_ref().expect("partitioning");
    assert!(partitioning.regions >= 1);
    assert!(partitioning.summarized_blocks >= 3);
    assert!(
        solution
            .blocks
            .iter()
            .all(|block| !block.block.as_str().starts_with("bb:partition:"))
    );
}

#[test]
fn sese_partition_summarizes_function_entry_region_exactly() {
    let program = diamond_program();
    let facts = facts();
    let baseline = simple_partition_objective(&program, &facts);
    assert_eq!(baseline, 32.0);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution.partitioning.as_ref().expect("partitioning");
    assert_eq!(partitioning.regions, 1);
    assert_eq!(partitioning.summarized_blocks, 4);
    let counts = block_counts(&solution);
    assert_eq!(counts.get("bb:0x1000"), Some(&1));
    assert_eq!(counts.get("bb:0x1002"), Some(&1));
    assert_eq!(counts.get("bb:0x1004"), Some(&1));
    assert!(!counts.contains_key("bb:0x1008"));
    assert_eq!(counts.get("bb:0x1006"), Some(&1));
}

#[test]
fn sese_partition_handles_a_root_loop_region() {
    let program = root_loop_partition_program();
    let facts = facts();
    let baseline = simple_partition_objective(&program, &facts);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution.partitioning.as_ref().expect("partitioning");
    assert_eq!(partitioning.regions, 1);
    assert_eq!(partitioning.summarized_blocks, 3);
    assert!(
        solution
            .blocks
            .iter()
            .all(|block| !block.block.as_str().starts_with("bb:partition:"))
    );
}

#[test]
fn sese_partition_handles_calls() {
    let program = call_partition_program();
    let facts = facts();
    let call_cycles = BTreeMap::from([(BlockId::new("bb:0x9004"), 3.0)]);
    let baseline = simple_partition_objective_with_calls(&program, &facts, &call_cycles);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution.partitioning.as_ref().expect("partitioning");
    assert_eq!(partitioning.regions, 1);
    assert_eq!(partitioning.summarized_blocks, 4);
    let counts = block_counts(&solution);
    assert_eq!(counts.get("bb:0x9004"), Some(&1));
    assert_eq!(counts.get("bb:0x9006"), Some(&1));
    assert!(!counts.contains_key("bb:0x900a"));
    assert!(
        solution
            .blocks
            .iter()
            .all(|block| !block.block.as_str().starts_with("bb:partition:"))
    );
}

#[test]
fn state_partition_summarizes_cache_region_conservatively() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = cache_partition_diamond_program();
    prepare_cache_program(&mut program, &board);

    let monolithic = state_partition_solution(&program, &board, false);
    assert!(monolithic.partitioning.is_none());
    assert_eq!(monolithic.cache_model.as_deref(), Some("state-product"));

    let partitioned = state_partition_solution(&program, &board, true);
    let partitioning = partitioned
        .partitioning
        .as_ref()
        .expect("state-product partitioning");
    assert_eq!(partitioning.model, "sese-state-product-regions");
    assert!(partitioning.regions >= 1);
    assert!(partitioning.summarized_blocks >= 1);
    assert_eq!(partitioned.cache_model, monolithic.cache_model);
    assert!(
        partitioned.objective + 1e-6 >= monolithic.objective,
        "state partition {} must not undercut monolithic {}",
        partitioned.objective,
        monolithic.objective
    );
    assert!(
        partitioned
            .blocks
            .iter()
            .any(|block| block.block.as_str() == "bb:0x1006"),
        "internal region block counts must be reconstructed"
    );
}

#[test]
fn state_partition_leaves_loop_header_regions_monolithic() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = cache_loop_header_program();
    prepare_cache_program(&mut program, &board);

    let monolithic = state_partition_solution(&program, &board, false);
    let partitioned = state_partition_solution(&program, &board, true);
    assert!(partitioned.partitioning.is_none());
    assert_eq!(partitioned.objective, monolithic.objective);
    assert_eq!(partitioned.cache_model, monolithic.cache_model);
}

#[test]
fn state_partition_summarizes_a_region_inside_a_loop() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = cache_loop_body_partition_program();
    prepare_cache_program(&mut program, &board);

    let monolithic = state_partition_solution(&program, &board, false);
    let partitioned = state_partition_solution(&program, &board, true);
    let partitioning = partitioned
        .partitioning
        .as_ref()
        .expect("loop-body state partitioning");
    assert_eq!(partitioning.model, "sese-state-product-regions");
    assert!(partitioning.regions >= 1);
    assert!(
        partitioned.objective + 1e-6 >= monolithic.objective,
        "loop-body state partition {} must not undercut monolithic {}",
        partitioned.objective,
        monolithic.objective
    );
}

#[test]
fn state_partition_summarizes_nested_regions() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = nested_state_partition_program();
    prepare_cache_program(&mut program, &board);

    let monolithic = state_partition_solution(&program, &board, false);
    let partitioned = state_partition_solution(&program, &board, true);
    let partitioning = partitioned
        .partitioning
        .as_ref()
        .expect("nested state partitioning");
    assert_eq!(partitioning.model, "sese-state-product-regions");
    assert_eq!(partitioning.regions, 2);
    assert!(partitioning.summarized_blocks >= 5);
    assert!(
        partitioned.objective + 1e-6 >= monolithic.objective,
        "nested state partition {} must not undercut monolithic {}",
        partitioned.objective,
        monolithic.objective
    );
    assert!(
        partitioned
            .blocks
            .iter()
            .any(|block| block.block.as_str() == "bb:0x4006"),
        "nested summary counts must be composed into the outer region"
    );
}

#[test]
fn state_partition_composes_deeply_nested_summaries() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = deeply_nested_state_partition_program();
    prepare_cache_program(&mut program, &board);

    let monolithic = state_partition_solution(&program, &board, false);
    let partitioned = state_partition_solution(&program, &board, true);
    let partitioning = partitioned
        .partitioning
        .as_ref()
        .expect("deeply nested state partitioning");
    assert_eq!(partitioning.regions, 3);
    assert!(partitioning.summarized_blocks >= 6);
    assert!(
        partitioned.objective + 1e-6 >= monolithic.objective,
        "deeply nested state partition {} must not undercut monolithic {}",
        partitioned.objective,
        monolithic.objective
    );
    assert!(
        partitioned
            .blocks
            .iter()
            .any(|block| block.block.as_str() == "bb:0x5008"),
        "deepest summary counts must survive two enclosing summaries"
    );
}

#[test]
fn branch_fact_inside_region_keeps_region_monolithic() {
    let program = partition_diamond_program();
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conditional address="0x5002">
      <case cond="1" executed="false"/>
    </conditional>
  </function>
</flowfacts>
"#,
        "partition-branch.ffx",
    )
    .expect("branch fact");
    facts
        .apply_document(document, &program)
        .expect("apply branch fact");
    let solution = partitioned_solution(&program, &facts);
    assert!(solution.partitioning.is_none());
}

#[test]
fn branch_fact_outside_region_is_enforced_by_partition_parent() {
    let program = fact_partition_program();
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conditional address="0x6000">
      <case cond="0" executed="false"/>
    </conditional>
  </function>
</flowfacts>
"#,
        "outside-region-branch.ffx",
    )
    .expect("branch fact");
    facts
        .apply_document(document, &program)
        .expect("apply branch fact");

    let baseline = simple_partition_objective(&program, &facts);
    assert_eq!(baseline, 14.0);
    let solution = partitioned_solution(&program, &facts);
    assert_eq!(solution.objective, baseline);
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("fact-free inner region is partitioned");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert_eq!(partitioning.regions, 1);
}

#[test]
fn state_partition_enforces_branch_fact_outside_region() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = fact_partition_program();
    prepare_cache_program(&mut program, &board);
    let mut facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conditional address="0x6000">
      <case cond="0" executed="false"/>
    </conditional>
  </function>
</flowfacts>
"#,
        "outside-region-branch.ffx",
    )
    .expect("branch fact");
    facts
        .apply_document(document, &program)
        .expect("apply branch fact");

    let no_fact = state_partition_solution(&program, &board, false);
    let monolithic = state_partition_solution_with_facts(&program, &facts, false);
    let partitioned = state_partition_solution_with_facts(&program, &facts, true);
    assert!(
        monolithic.objective < no_fact.objective,
        "the branch fact must remove the expensive fallthrough path"
    );
    assert!(
        partitioned.objective + 1e-6 >= monolithic.objective,
        "state partition {} must not undercut fact-enforcing monolithic {}",
        partitioned.objective,
        monolithic.objective
    );
    let partitioning = partitioned
        .partitioning
        .as_ref()
        .expect("fact-free state region is partitioned");
    assert_eq!(partitioning.model, "sese-state-product-regions");
    assert!(partitioning.regions >= 1);
}

#[test]
fn ordered_automaton_fact_allows_fact_free_region_partitioning() {
    let program = ordered_fact_partition_program();
    let baseline = analyze_baseline(&program);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x7012"/>
      <block address="0x7014"/>
    </conflict>
  </function>
</flowfacts>
"#,
        "ordered-partition.ffx",
    )
    .expect("ordered conflict");
    facts
        .apply_document(document, &program)
        .expect("apply ordered conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::Function
        }
    ));

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let wcet = analyzed.functions[0].wcet.as_ref().expect("function WCET");
    let constrained = wcet.cycles.expect("finite cycles");
    assert!(
        constrained < baseline,
        "ordered automaton must reduce the objective: {constrained} < {baseline}"
    );
    let solution = wcet.ipet.as_ref().expect("IPET solution");
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("fact-free diamond region uses ordered partition");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert!(partitioning.regions >= 1);
    assert!(
        partitioning
            .caveats
            .iter()
            .any(|caveat| caveat.contains("ordered automata"))
    );
}

#[test]
fn cross_function_ordered_fact_allows_fact_free_region_partitioning() {
    let program = cross_partition_program();
    let baseline = analyze_baseline(&program);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x8010"/>
      <call name="helper">
        <block address="0x9002"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
        "cross-partition.ffx",
    )
    .expect("cross-function conflict");
    facts
        .apply_document(document, &program)
        .expect("apply cross-function conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossFunctionAutomaton
    );

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let caller = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0x8000)
        .and_then(|function| function.wcet.as_ref())
        .expect("caller WCET");
    let constrained = caller.cycles.expect("finite cycles");
    assert!(
        constrained < baseline,
        "cross-function automaton must reduce the objective: {constrained} < {baseline}"
    );
    let solution = caller.ipet.as_ref().expect("IPET solution");
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("fact-free diamond region uses cross-function partition");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert!(partitioning.regions >= 1);
    assert!(
        partitioning
            .caveats
            .iter()
            .any(|caveat| caveat.contains("cross-function"))
    );
}

#[test]
fn multi_group_cross_function_fact_allows_region_partitioning() {
    let program = multi_group_cross_program();
    let baseline = analyze_baseline(&program);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0xa010"/>
      <call name="helper" address="0xa012">
        <block address="0xb002"/>
      </call>
      <block address="0xa014"/>
      <call name="helper" address="0xa016">
        <block address="0xb004"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
        "multi-group-cross.ffx",
    )
    .expect("multi-group cross-function conflict");
    facts
        .apply_document(document, &program)
        .expect("apply multi-group conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossFunctionAutomaton
    );
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(cross.groups.len(), 2);
    assert_eq!(cross.groups[0].slot_start, 1);
    assert_eq!(cross.groups[1].slot_start, 3);
    let info = facts.info();
    assert_eq!(info.conflicts[0].calls.len(), 2);
    assert_eq!(
        info.conflicts[0].call.as_ref().expect("first call").site,
        Addr::new(0xa012)
    );
    assert_eq!(info.conflicts[0].calls[1].site, Addr::new(0xa016));

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let caller = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xa000)
        .and_then(|function| function.wcet.as_ref())
        .expect("caller WCET");
    let constrained = caller.cycles.expect("finite cycles");
    assert!(
        constrained < baseline,
        "multi-group cross-function automaton must reduce the objective: {constrained} < {baseline}"
    );
    let solution = caller.ipet.as_ref().expect("IPET solution");
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("fact-free diamond region uses multi-group cross partition");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert!(partitioning.regions >= 1);
}

#[test]
fn loop_scoped_cross_function_fact_applies_loop_entry_reset() {
    let program = loop_caller_program(true);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x3002">
      <conflict ordered="yes">
        <block address="0x3002"/>
        <call name="helper">
          <block address="0x2004"/>
        </call>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
        "loop-cross.ffx",
    )
    .expect("loop cross-function conflict");
    facts
        .apply_document(document, &program)
        .expect("apply loop cross conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(
        conflict.scope,
        Some(InfeasibleScope::Loop {
            header: BlockId::new("bb:0x3002")
        })
    );
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopEntry {
            header: BlockId::new("bb:0x3002")
        }
    );
    let info = facts.info();
    assert_eq!(info.conflicts[0].scope.as_deref(), Some("loop"));
    assert_eq!(
        info.conflicts[0].loop_header.as_ref().map(BlockId::as_str),
        Some("bb:0x3002")
    );
    let call = info.conflicts[0].call.as_ref().expect("call boundary");
    assert_eq!(call.callee.as_str(), "fn:0x2000");
    assert_eq!(call.block.as_str(), "bb:0x3004");
    assert_eq!(call.continuation.as_str(), "bb:0x3006");
    assert_eq!(
        info.conflicts[0].elements[0]
            .function
            .as_ref()
            .map(FunctionId::as_str),
        Some("fn:0x1000")
    );
    assert_eq!(
        info.conflicts[0].elements[1]
            .function
            .as_ref()
            .map(FunctionId::as_str),
        Some("fn:0x2000")
    );
}

#[test]
fn loop_scoped_cross_function_fact_allows_region_partitioning() {
    let program = loop_cross_partition_program();
    let mut baseline_program = program.clone();
    let _ = analyze_program(&mut baseline_program, &facts());
    let baseline = baseline_program
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("baseline caller cycles");
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <conflict ordered="yes">
        <block address="0xc010"/>
        <call name="helper">
          <block address="0x9000"/>
        </call>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
        "loop-cross-partition.ffx",
    )
    .expect("loop cross-function conflict");
    facts
        .apply_document(document, &program)
        .expect("apply loop cross conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopEntry {
            header: BlockId::new("bb:0xc010")
        }
    );

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let caller = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .expect("caller WCET");
    let constrained = caller.cycles.expect("finite cycles");
    assert!(
        constrained < baseline,
        "loop-scoped cross automaton must reduce the objective: {constrained} < {baseline}"
    );
    let solution = caller.ipet.as_ref().expect("IPET solution");
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("fact-free diamond region uses loop-cross partition");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert!(partitioning.regions >= 1);
}

#[test]
fn loop_scoped_cross_function_sequence_spans_iterations() {
    let program = loop_cross_partition_program();
    let mut baseline_program = program.clone();
    let _ = analyze_program(&mut baseline_program, &facts());
    let baseline = baseline_program
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("baseline caller cycles");
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <conflict ordered="yes">
        <block address="0xc014"/>
        <block address="0xc010"/>
        <call name="helper">
          <block address="0x9000"/>
        </call>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
        "loop-cross-span.ffx",
    )
    .expect("loop cross-function conflict");
    facts
        .apply_document(document, &program)
        .expect("apply loop cross conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopEntry {
            header: BlockId::new("bb:0xc010")
        }
    );

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let constrained = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite caller cycles");
    assert!(
        constrained < baseline,
        "loop-entry reset must allow a sequence across iterations: \
             {constrained} < {baseline}"
    );
}

#[test]
fn iteration_scoped_cross_function_sequence_resets_at_backedges() {
    let program = loop_cross_partition_program();
    let mut baseline_program = program.clone();
    let _ = analyze_program(&mut baseline_program, &facts());
    let baseline = baseline_program
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("baseline caller cycles");
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="*">
        <conflict ordered="yes">
          <block address="0xc014"/>
          <block address="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        "iteration-cross-span.ffx",
    )
    .expect("iteration cross-function conflict");
    facts
        .apply_document(document, &program)
        .expect("apply iteration cross conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopIteration {
            header: BlockId::new("bb:0xc010")
        }
    );

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let constrained = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite caller cycles");
    assert_eq!(
        constrained, baseline,
        "iteration reset must prevent the sequence from spanning iterations"
    );
}

#[test]
fn invalid_loop_scoped_cross_function_shapes_are_ignored() {
    let program = loop_cross_partition_program();
    let (cycles, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="*">
        <conflict ordered="yes">
          <edge src="0xc014" dst="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(cycles.is_finite());
    let conflict = &facts.infeasible_paths()[0];
    assert!(!conflict.applied);
    assert!(
        conflict
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("loop-backedge element"))
    );
}

#[test]
fn specific_iteration_cross_function_facts_select_the_target_iteration() {
    let program = specific_iteration_cross_program();
    let analyze = |iteration: Option<&str>| -> (f64, FlowFacts, Option<(String, u32)>) {
        let conflict = iteration.map_or_else(String::new, |number| {
            format!(
                r#"
      <iteration number="{number}">
        <conflict ordered="yes">
          <block address="0xd010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
"#
            )
        });
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="0xd010" maxcount="1">{conflict}
    </loop>
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "specific-iteration.ffx")
            .expect("parse specific iteration conflict");
        facts
            .apply_document(document, &program)
            .expect("apply specific iteration conflict");
        let mut analyzed = program.clone();
        let _ = analyze_program(&mut analyzed, &facts);
        let caller = analyzed
            .functions
            .iter()
            .find(|function| function.address == 0xd000)
            .and_then(|function| function.wcet.as_ref())
            .expect("caller WCET");
        let cycles = caller.cycles.expect("finite caller cycles");
        let partitioning = caller
            .ipet
            .as_ref()
            .and_then(|ipet| ipet.partitioning.as_ref())
            .map(|partitioning| (partitioning.model.clone(), partitioning.regions));
        (cycles, facts, partitioning)
    };

    let (baseline, _, _) = analyze(None);
    let (first, first_facts, first_partitioning) = analyze(Some("1"));
    let (second, second_facts, _) = analyze(Some("2"));
    let (last, last_facts, last_partitioning) = analyze(Some("-1"));
    assert!(
        first < baseline,
        "iteration 1 must remove the expensive loop path: {first} < {baseline}"
    );
    assert_eq!(
        second, baseline,
        "iteration 2 must be vacuous when the loop bound is one"
    );
    assert!(
        last < baseline,
        "last iteration must remove the expensive loop path: {last} < {baseline}"
    );
    let (model, regions) = first_partitioning.expect("iteration 1 partition");
    assert_eq!(model, "sese-branch-regions");
    assert!(regions >= 1);
    let (model, regions) = last_partitioning.expect("last-iteration partition");
    assert_eq!(model, "sese-branch-regions");
    assert!(regions >= 1);

    let cross = first_facts.infeasible_paths()[0]
        .cross_function
        .as_ref()
        .expect("first cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopIteration {
            header: BlockId::new("bb:0xd010")
        }
    );
    assert_eq!(cross.specific_iteration, Some(SpecificIteration::Number(1)));
    assert_eq!(first_facts.info().conflicts[0].iteration, Some(1));

    let cross = second_facts.infeasible_paths()[0]
        .cross_function
        .as_ref()
        .expect("second cross constraint");
    assert_eq!(cross.specific_iteration, Some(SpecificIteration::Number(2)));
    assert_eq!(second_facts.info().conflicts[0].iteration, Some(2));

    let cross = last_facts.infeasible_paths()[0]
        .cross_function
        .as_ref()
        .expect("last cross constraint");
    assert_eq!(cross.specific_iteration, Some(SpecificIteration::Last));
    assert_eq!(last_facts.info().conflicts[0].iteration, Some(-1));
}

fn cross_automaton_for(
    program: ProgramCfg,
    caller_address: u64,
    header: &str,
    block: &str,
    callee_block: &str,
    number: &str,
) -> (
    ProgramCfg,
    FunctionCfg,
    super::ModelGraph,
    super::CrossAutomatonModel,
) {
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        &format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="{header}" maxcount="4">
      <iteration number="{number}">
        <conflict ordered="yes">
          <block address="{block}"/>
          <call name="helper">
            <block address="{callee_block}"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
        ),
        "specific-iteration.ffx",
    )
    .expect("parse specific iteration conflict");
    facts
        .apply_document(document, &program)
        .expect("apply specific iteration conflict");
    let caller = program
        .functions
        .iter()
        .find(|function| function.address == caller_address)
        .expect("caller");
    let analysis = crate::cfg_graph::analyze(&caller.cfg);
    let reachable: BTreeSet<_> = caller
        .cfg
        .blocks_by_address
        .values()
        .copied()
        .filter(|node| analysis.reachable.contains(&caller.cfg.graph[*node].id))
        .collect();
    let scope = crate::flow_facts::FactScope::Insensitive;
    let cross = super::cross_function_constraints(&facts, &caller.id, scope);
    let model = super::build_cross_model(
        &program,
        &caller.cfg,
        caller.cfg.entry.expect("entry"),
        &reachable,
        &BTreeMap::new(),
        &facts,
        &caller.id,
        scope,
        &cross,
        &[],
    )
    .expect("cross model");
    let automaton = super::cross_automaton_models(&model, &caller.cfg, &cross)
        .expect("automata")
        .remove(0);
    let cfg = caller.cfg.clone();
    (program, cfg, model, automaton)
}

#[test]
#[allow(clippy::too_many_lines)]
fn specific_iteration_cross_automaton_tracks_iterations_and_last_exit() {
    let build = |number: &str| {
        cross_automaton_for(
            specific_iteration_cross_program(),
            0xd000,
            "0xd010",
            "0xd010",
            "0x9000",
            number,
        )
    };

    let find_edge = |model: &super::ModelGraph, predicate: &dyn Fn(&super::ModelEdge) -> bool| {
        model.edges.iter().position(predicate).expect("model edge")
    };
    let caller = |model: &super::ModelGraph, edge: &super::ModelEdge| -> (String, String) {
        (
            model.nodes[edge.source].block.to_string(),
            model.nodes[edge.target].block.to_string(),
        )
    };

    let (program, cfg, model, automaton) = build("2");
    let entry = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xd002".to_owned(), "bb:0xd010".to_owned())
    });
    let backedge = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xd014".to_owned(), "bb:0xd010".to_owned())
    });
    let enter = find_edge(&model, &|edge| edge.kind == super::ModelEdgeKind::EnterCall);
    let ret = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::ReturnCall
    });
    let mut state = super::initial_cross_state(&automaton, &model.nodes[model.entry].block)
        .expect("initial state");
    let advance = |state: super::CrossState, edge: usize| {
        super::advance_cross_state(
            &model,
            &program,
            &cfg,
            &automaton,
            state,
            &model.edges[edge],
        )
    };
    state = advance(state, entry).expect("entry");
    assert_eq!(state.iteration, 1);
    assert_eq!(state.slot, 0, "iteration 1 is not active for number 2");
    state = advance(state, enter).expect("inactive enter");
    state = advance(state, ret).expect("inactive return");
    assert_eq!(state.sub, 0);
    state = advance(state, backedge).expect("backedge to iteration 2");
    assert_eq!(state.iteration, 2);
    assert_eq!(state.slot, 1, "header starts the target iteration");
    state = advance(state, enter).expect("enter target iteration");
    assert_eq!(state.sub, 1);
    assert!(
        advance(state, ret).is_none(),
        "the target iteration must reject the completed sequence"
    );

    let (program, cfg, model, automaton) = build("-1");
    let entry = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xd002".to_owned(), "bb:0xd010".to_owned())
    });
    let backedge = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xd014".to_owned(), "bb:0xd010".to_owned())
    });
    let exit = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xd014".to_owned(), "bb:0xd016".to_owned())
    });
    let enter = find_edge(&model, &|edge| edge.kind == super::ModelEdgeKind::EnterCall);
    let ret = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::ReturnCall
    });
    let mut state = super::initial_cross_state(&automaton, &model.nodes[model.entry].block)
        .expect("initial state");
    let advance = |state: super::CrossState, edge: usize| {
        super::advance_cross_state(
            &model,
            &program,
            &cfg,
            &automaton,
            state,
            &model.edges[edge],
        )
    };
    state = advance(state, entry).expect("entry");
    state = advance(state, enter).expect("enter");
    state = advance(state, ret).expect("return completes the sequence");
    assert!(state.pending, "last iteration keeps a pending violation");
    state = advance(state, backedge).expect("a backedge clears the pending violation");
    assert!(!state.pending);
    assert_eq!(state.slot, 1, "the next iteration starts at the header");
    state = advance(state, enter).expect("enter last candidate iteration");
    state = advance(state, ret).expect("return completes the sequence again");
    assert!(state.pending);
    assert!(
        advance(state, exit).is_none(),
        "exiting the loop in the violated iteration must reject the path"
    );
}

#[test]
fn last_iteration_cross_function_fact_prunes_a_top_tested_loop() {
    let program = loop_cross_partition_program();
    let analyze = |iteration: Option<&str>| -> (f64, FlowFacts) {
        let conflict = iteration.map_or_else(String::new, |number| {
            format!(
                r#"
      <iteration number="{number}">
        <conflict ordered="yes">
          <block address="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
"#
            )
        });
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">{conflict}
    </loop>
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "last-iteration.ffx")
            .expect("parse last iteration conflict");
        facts
            .apply_document(document, &program)
            .expect("apply last iteration conflict");
        let mut analyzed = program.clone();
        let _ = analyze_program(&mut analyzed, &facts);
        let cycles = analyzed
            .functions
            .iter()
            .find(|function| function.address == 0xc000)
            .and_then(|function| function.wcet.as_ref())
            .and_then(|wcet| wcet.cycles)
            .expect("finite caller cycles");
        (cycles, facts)
    };

    let (baseline, _) = analyze(None);
    let (constrained, facts) = analyze(Some("-1"));
    assert!(
        constrained < baseline,
        "the final body iteration must lose its expensive call: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(facts.info().conflicts[0].iteration, Some(-1));

    let (above_bound, _) = analyze(Some("5"));
    assert_eq!(
        above_bound, baseline,
        "an iteration beyond the configured loop bound is vacuous"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn last_iteration_cross_function_pending_survives_a_header_exit() {
    let (program, cfg, model, automaton) = cross_automaton_for(
        loop_cross_partition_program(),
        0xc000,
        "0xc010",
        "0xc010",
        "0x9000",
        "-1",
    );
    let find_edge = |model: &super::ModelGraph, predicate: &dyn Fn(&super::ModelEdge) -> bool| {
        model.edges.iter().position(predicate).expect("model edge")
    };
    let caller = |model: &super::ModelGraph, edge: &super::ModelEdge| -> (String, String) {
        (
            model.nodes[edge.source].block.to_string(),
            model.nodes[edge.target].block.to_string(),
        )
    };
    let entry = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xc002".to_owned(), "bb:0xc010".to_owned())
    });
    let body = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xc010".to_owned(), "bb:0xc012".to_owned())
    });
    let backedge = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xc014".to_owned(), "bb:0xc010".to_owned())
    });
    let exit = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::Caller
            && caller(&model, edge) == ("bb:0xc010".to_owned(), "bb:0xc016".to_owned())
    });
    let enter = find_edge(&model, &|edge| edge.kind == super::ModelEdgeKind::EnterCall);
    let ret = find_edge(&model, &|edge| {
        edge.kind == super::ModelEdgeKind::ReturnCall
    });
    let advance = |state: super::CrossState, edge: usize| {
        super::advance_cross_state(
            &model,
            &program,
            &cfg,
            &automaton,
            state,
            &model.edges[edge],
        )
    };
    let completed = |advance: &dyn Fn(super::CrossState, usize) -> Option<super::CrossState>| {
        let mut state = super::initial_cross_state(&automaton, &model.nodes[model.entry].block)
            .expect("initial state");
        for (edge, name) in [(entry, "entry"), (enter, "enter"), (ret, "return")] {
            state = advance(state, edge).expect(name);
        }
        state
    };

    let state = completed(&advance);
    assert!(state.pending);
    let state = advance(state, backedge).expect("header backedge");
    assert!(
        !state.pending && state.last_pending,
        "the completed iteration must survive a backedge to a header that can exit"
    );
    assert_eq!(
        state.slot, 1,
        "the next header still starts a new candidate sequence"
    );
    assert!(
        advance(state, exit).is_none(),
        "exiting at the header must reject the last completed body"
    );

    let state = completed(&advance);
    let state = advance(state, backedge).expect("header backedge");
    let state = advance(state, body).expect("next body entry");
    assert!(
        !state.pending && !state.last_pending,
        "entering another body clears the previous iteration's completion"
    );
    assert_eq!(state.slot, 1, "header progress carries into the new body");
    let state = advance(state, enter).expect("enter a later iteration");
    assert_eq!(state.sub, 1);
    let state = advance(state, ret).expect("complete the later iteration");
    assert!(state.pending);
    let state = advance(state, backedge).expect("backedge after completion");
    assert!(state.last_pending);
    assert!(
        advance(state, exit).is_none(),
        "the later completed body is the last iteration"
    );
}

#[test]
fn last_iteration_cross_function_fact_prunes_a_monolithic_top_tested_loop() {
    let program = monolithic_top_tested_cross_program();
    let analyze = |iteration: Option<&str>| -> (f64, FlowFacts) {
        let conflict = iteration.map_or_else(String::new, |number| {
            format!(
                r#"
      <iteration number="{number}">
        <conflict ordered="yes">
          <block address="0xe002"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
"#
            )
        });
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="0xe002">{conflict}
    </loop>
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "last.ffx").expect("parse");
        facts.apply_document(document, &program).expect("apply");
        let mut analyzed = program.clone();
        let _ = analyze_program(&mut analyzed, &facts);
        let cycles = analyzed
            .functions
            .iter()
            .find(|function| function.address == 0xe000)
            .and_then(|function| function.wcet.as_ref())
            .and_then(|wcet| wcet.cycles)
            .expect("finite caller cycles");
        (cycles, facts)
    };
    let (baseline, _) = analyze(None);
    let (last, facts) = analyze(Some("-1"));
    assert!(
        last < baseline,
        "the last iteration must prune the monolithic loop: {last} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(facts.info().conflicts[0].iteration, Some(-1));
}

#[test]
#[allow(clippy::too_many_lines)]
fn specific_iteration_same_function_facts_select_the_target_iteration() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let analyze = |number: &str, ordered: bool| -> (f64, FlowFacts) {
        let ordered = if ordered { "yes" } else { "no" };
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="{number}">
        <conflict ordered="{ordered}">
          <block address="0x2004"/>
          <block address="0x2006"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "specific-same.ffx")
            .expect("parse specific same-function conflict");
        facts
            .apply_document(document, &program)
            .expect("apply specific same-function conflict");
        let mut analyzed = program.clone();
        let _ = analyze_program(&mut analyzed, &facts);
        let cycles = analyzed.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.cycles)
            .expect("finite cycles");
        (cycles, facts)
    };

    let (first, first_facts) = analyze("1", true);
    assert!(
        first < baseline,
        "iteration 1 must remove the expensive body path: {first} < {baseline}"
    );
    let conflict = &first_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopSpecific {
                iteration: SpecificIteration::Number(1),
                ..
            }
        }
    ));
    assert_eq!(first_facts.info().conflicts[0].iteration, Some(1));
    assert_eq!(
        first_facts.info().conflicts[0].scope.as_deref(),
        Some("loop")
    );

    let (last, last_facts) = analyze("-1", true);
    assert!(
        last < baseline,
        "the last iteration must remove the expensive body path: {last} < {baseline}"
    );
    assert!(matches!(
        last_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopSpecific {
                iteration: SpecificIteration::Last,
                ..
            }
        }
    ));
    assert_eq!(last_facts.info().conflicts[0].iteration, Some(-1));

    let (above_bound, _) = analyze("5", true);
    assert_eq!(
        above_bound, baseline,
        "an iteration beyond the loop bound is vacuous"
    );

    let (unordered, unordered_facts) = analyze("1", false);
    assert!(
        unordered < baseline,
        "iteration 1 unordered presence must remove the body path: \
             {unordered} < {baseline}"
    );
    let conflict = &unordered_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Number(1)),
            ref header,
        } if header.as_str() == "bb:0x2002"
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0x2002"
    ));
    assert_eq!(unordered_facts.info().conflicts[0].iteration, Some(1));
    assert_eq!(
        unordered_facts.info().conflicts[0].mode.as_deref(),
        Some("automaton")
    );

    let (unordered_last, unordered_last_facts) = analyze("-1", false);
    assert!(
        unordered_last < baseline,
        "last-iteration unordered presence must remove the body path: \
             {unordered_last} < {baseline}"
    );
    assert!(matches!(
        unordered_last_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Last),
            ..
        }
    ));
    assert_eq!(unordered_last_facts.info().conflicts[0].iteration, Some(-1));

    let (unordered_above_bound, _) = analyze("5", false);
    assert_eq!(
        unordered_above_bound, baseline,
        "an unordered iteration beyond the loop bound is vacuous"
    );
}

#[test]
fn specific_iteration_same_function_fact_allows_region_partitioning() {
    let program = ordered_fact_partition_program();
    let baseline = analyze_baseline(&program);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x7010">
      <iteration number="1">
        <conflict ordered="yes">
          <block address="0x7012"/>
          <block address="0x7014"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        "specific-ordered-partition.ffx",
    )
    .expect("specific ordered conflict");
    facts
        .apply_document(document, &program)
        .expect("apply specific ordered conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopSpecific {
                iteration: SpecificIteration::Number(1),
                ..
            }
        }
    ));

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let wcet = analyzed.functions[0].wcet.as_ref().expect("function WCET");
    let constrained = wcet.cycles.expect("finite cycles");
    assert!(
        constrained < baseline,
        "specific ordered automaton must reduce the objective: \
             {constrained} < {baseline}"
    );
    let partitioning = wcet
        .ipet
        .as_ref()
        .and_then(|ipet| ipet.partitioning.as_ref())
        .expect("fact-free diamond region uses specific ordered partition");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert!(partitioning.regions >= 1);
}

#[test]
fn invalid_cross_iteration_facts_are_ignored() {
    let program = specific_iteration_cross_program();
    for (number, expected) in [
        ("0", "iteration number 0 is unsupported"),
        ("257", "exceeds the analysis limit"),
    ] {
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="0xd010">
      <iteration number="{number}">
        <conflict ordered="yes">
          <block address="0xd010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "invalid-iteration.ffx").expect("parse");
        facts
            .apply_document(document, &program)
            .expect("apply invalid iteration");
        let conflict = &facts.infeasible_paths()[0];
        assert!(!conflict.applied);
        assert!(
            conflict
                .reason
                .as_deref()
                .is_some_and(|reason| reason.contains(expected)),
            "unexpected reason: {:?}",
            conflict.reason
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn nested_loop_ordered_conflicts_select_the_containing_scope() {
    let program = nested_loop_ordered_program();
    let analyze = |conflict: &str| -> (f64, FlowFacts) {
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    {conflict}
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "nested-loop.ffx")
            .expect("parse nested loop conflict");
        facts
            .apply_document(document, &program)
            .expect("apply nested loop conflict");
        let mut analyzed = program.clone();
        let _ = analyze_program(&mut analyzed, &facts);
        let cycles = analyzed
            .functions
            .iter()
            .find(|function| function.address == 0xf000)
            .and_then(|function| function.wcet.as_ref())
            .and_then(|wcet| wcet.cycles)
            .expect("finite caller cycles");
        (cycles, facts)
    };
    let (baseline, _) = analyze("");

    let (outer, outer_facts) = analyze(
        r#"
    <loop address="0xf002">
      <loop address="0xf006">
        <conflict ordered="yes">
          <block address="0xf004"/>
          <block address="0xf008"/>
        </conflict>
      </loop>
    </loop>
"#,
    );
    assert!(
        outer < baseline,
        "elements spanning the inner loop lift to the outer scope: {outer} < {baseline}"
    );
    let conflict = &outer_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopEntry { ref header }
        } if header.as_str() == "bb:0xf002"
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xf002"
    ));

    let (inner, inner_facts) = analyze(
        r#"
    <loop address="0xf002">
      <loop address="0xf006">
        <conflict ordered="yes">
          <block address="0xf008"/>
          <block address="0xf00c"/>
        </conflict>
      </loop>
    </loop>
"#,
    );
    assert!(
        inner < baseline,
        "inner-only elements use the innermost scope: {inner} < {baseline}"
    );
    assert!(matches!(
        inner_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopEntry { ref header }
        } if header.as_str() == "bb:0xf006"
    ));

    let (specific, specific_facts) = analyze(
        r#"
    <loop address="0xf002">
      <loop address="0xf006">
        <iteration number="1">
          <conflict ordered="yes">
            <block address="0xf008"/>
            <block address="0xf00c"/>
          </conflict>
        </iteration>
      </loop>
    </loop>
"#,
    );
    assert!(
        specific < baseline,
        "inner iteration context selects the inner scope: {specific} < {baseline}"
    );
    assert!(matches!(
        specific_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopSpecific {
                ref header,
                iteration: SpecificIteration::Number(1)
            }
        } if header.as_str() == "bb:0xf006"
    ));

    let (all, applied_facts) = analyze(
        r#"
    <loop address="0xf002">
      <loop address="0xf006">
        <iteration number="*">
          <conflict ordered="yes">
            <block address="0xf004"/>
            <block address="0xf008"/>
          </conflict>
        </iteration>
      </loop>
    </loop>
"#,
    );
    assert!(
        all < baseline,
        "nested all-iteration mixed ordering must prune the loop: {all} < {baseline}"
    );
    assert!(applied_facts.infeasible_paths()[0].applied);
    assert!(matches!(
        applied_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopIteration { ref header }
        } if header.as_str() == "bb:0xf006"
    ));
}

#[test]
fn nested_loop_unordered_conflicts_use_invocation_presence() {
    let program = nested_loop_ordered_program();
    let baseline = analyze_baseline_for(&program, 0xf000);
    let (constrained, facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0xf004"/>
      <block address="0xf008"/>
    </conflict>
  </function>
</flowfacts>
"#,
        0xf000,
    );
    assert!(
        constrained < baseline,
        "nested-loop unordered presence must prune the inner path: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(conflict.presence);
    assert_eq!(conflict.scope, Some(InfeasibleScope::Function));
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Aggregate
    ));
    assert_eq!(facts.info().conflicts[0].scope.as_deref(), Some("function"));
    assert_eq!(facts.info().conflicts[0].mode.as_deref(), Some("aggregate"));
}

#[test]
fn all_iteration_unordered_conflicts_track_nested_loops() {
    let program = nested_loop_ordered_program();
    let baseline = analyze_baseline_for(&program, 0xf000);
    let (constrained, facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xf002">
      <iteration number="*">
        <conflict>
          <block address="0xf004"/>
          <block address="0xf008"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        0xf000,
    );
    assert!(
        constrained < baseline,
        "all-iteration presence must prune the inner call in every iteration: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: None,
            ref header,
        } if header.as_str() == "bb:0xf002"
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xf002"
    ));
    assert_eq!(facts.info().conflicts[0].iteration, None);

    let (inner_under_outer, inner_facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xf002">
      <iteration number="*">
        <conflict>
          <block address="0xf008"/>
          <block address="0xf00c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        0xf000,
    );
    assert!(
        inner_under_outer < baseline,
        "the declared outer loop must drive nested all-iteration presence: \
             {inner_under_outer} < {baseline}"
    );
    assert!(matches!(
        inner_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: None,
            ref header,
        } if header.as_str() == "bb:0xf002"
    ));
}

#[test]
fn disjoint_loop_unordered_conflicts_use_invocation_presence() {
    let program = disjoint_loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x7104"/>
      <block address="0x710a"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < baseline,
        "disjoint-loop unordered presence must prune one loop body: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(conflict.presence);
    assert_eq!(conflict.scope, Some(InfeasibleScope::Function));
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Aggregate
    ));
}

#[test]
fn specific_iteration_unordered_prunes_top_tested_loops() {
    let program = top_tested_loop_program();
    let baseline = analyze_baseline(&program);
    let analyze = |number: &str| -> (f64, FlowFacts) {
        analyze_with(
            &program,
            &format!(
                r#"
<flowfacts>
  <function name="main">
    <loop address="0x7402">
      <iteration number="{number}">
        <conflict>
          <block address="0x7404"/>
          <block address="0x7406"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
            ),
        )
    };

    let (last, last_facts) = analyze("-1");
    assert!(
        last < baseline,
        "last-iteration unordered presence must forbid the final body: \
             {last} < {baseline}"
    );
    assert!(matches!(
        last_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Last),
            ..
        }
    ));

    let (second, second_facts) = analyze("2");
    assert!(
        second < baseline && second > last,
        "iteration 2 only forbids the second body: {second} < {baseline}"
    );
    assert!(matches!(
        second_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Number(2)),
            ..
        }
    ));
}

#[test]
fn specific_iteration_unordered_tracks_nested_inner_iterations() {
    let program = nested_loop_ordered_program();
    let baseline = analyze_baseline_for(&program, 0xf000);
    let (constrained, conflict_facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xf002">
      <loop address="0xf006">
        <iteration number="1">
          <conflict>
            <block address="0xf008"/>
            <block address="0xf00c"/>
          </conflict>
        </iteration>
      </loop>
    </loop>
  </function>
</flowfacts>
"#,
        0xf000,
    );
    assert!(
        constrained < baseline,
        "inner iteration presence must prune each entry's call: \
             {constrained} < {baseline}"
    );
    let conflict = &conflict_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Number(1)),
            ref header,
        } if header.as_str() == "bb:0xf006"
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xf006"
    ));
}

#[test]
fn specific_iteration_unordered_applies_with_branch_state_models() {
    let board = branch_board(16);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));

    let mut baseline = top_tested_loop_program();
    let _ = crate::branch_prediction::analyze_program(&mut baseline, prediction);
    let _ = analyze_program_with_branch_prediction(&mut baseline, &facts, Some(prediction));
    let baseline_cycles = baseline.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.cycles)
        .expect("baseline cycles");

    let mut constrained = top_tested_loop_program();
    let _ = crate::branch_prediction::analyze_program(&mut constrained, prediction);
    let mut constrained_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x7402">
      <iteration number="-1">
        <conflict>
          <block address="0x7404"/>
          <block address="0x7406"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        "specific-presence-state.ffx",
    )
    .expect("parse specific presence state conflict");
    constrained_facts
        .apply_document(document, &constrained)
        .expect("apply specific presence state conflict");
    let _ = analyze_program_with_branch_prediction(
        &mut constrained,
        &constrained_facts,
        Some(prediction),
    );
    let wcet = constrained.functions[0]
        .wcet
        .as_ref()
        .expect("constraint WCET");
    let cycles = wcet.cycles.expect("finite cycles");
    assert!(
        cycles < baseline_cycles,
        "specific presence must apply with branch models: {cycles} < {baseline_cycles}"
    );
    assert!(constrained_facts.infeasible_paths()[0].applied);
}

#[test]
fn mixed_specific_iteration_unordered_conflicts_track_outside_presence() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let analyze = |number: &str, outside: &str| -> (f64, FlowFacts) {
        analyze_with(
            &program,
            &format!(
                r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="{number}">
        <conflict>
          <block address="0x2004"/>
          <block address="{outside}"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
            ),
        )
    };

    let (first, first_facts) = analyze("1", "0x200c");
    assert!(
        first < baseline,
        "a present outside block must suppress the selected body: \
             {first} < {baseline}"
    );
    let conflict = &first_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Number(1)),
            ref header,
        } if header.as_str() == "bb:0x2002"
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0x2002"
    ));

    let (before, before_facts) = analyze("1", "0x2000");
    assert!(
        before < baseline,
        "a present pre-loop block must suppress the selected body: \
             {before} < {baseline}"
    );
    assert!(before_facts.infeasible_paths()[0].applied);

    let (last, last_facts) = analyze("-1", "0x200c");
    assert!(
        last < baseline,
        "last-iteration presence must include outside blocks: {last} < {baseline}"
    );
    assert!(matches!(
        last_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Last),
            ..
        }
    ));
}

#[test]
fn mixed_specific_iteration_unordered_requires_outside_presence() {
    let program = mixed_unordered_program();
    let baseline = analyze_baseline(&program);
    assert_eq!(baseline, 492.0);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x9002">
      <iteration number="1">
        <conflict>
          <block address="0x9004"/>
          <block address="0x900e"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(
        constrained, 491.0,
        "the optional outside block must stay absent; the selected body may repeat"
    );
    assert!(matches!(
        facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: Some(SpecificIteration::Number(1)),
            ..
        }
    ));
}

#[test]
fn nested_loop_cross_function_conflict_selects_the_containing_scope() {
    let program = nested_loop_ordered_program();
    let (baseline, _) = analyze_nested_program(&program, "");
    let (constrained, facts) = analyze_nested_program(
        &program,
        r#"
    <loop address="0xf002">
      <loop address="0xf006">
        <conflict ordered="yes">
          <block address="0xf004"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </loop>
    </loop>
"#,
    );
    assert!(
        constrained < baseline,
        "nested cross-function conflict must use the outer scope: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossFunctionAutomaton
    );
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopEntry {
            header: BlockId::new("bb:0xf002")
        }
    );
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xf002"
    ));
}

#[test]
fn mixed_loop_ordered_conflicts_use_function_scope() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <conflict ordered="yes">
        <block address="0x2004"/>
        <block address="0x200c"/>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < baseline,
        "mixed loop/non-loop order must be enforced: {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(conflict.scope, Some(InfeasibleScope::Function));
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::Function
        }
    ));
    assert_eq!(facts.info().conflicts[0].scope.as_deref(), Some("function"));

    let (all, all_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="*">
        <conflict ordered="yes">
          <block address="0x2004"/>
          <block address="0x200c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(
        all < baseline,
        "all-iteration mixed ordering must prune the loop: {all} < {baseline}"
    );
    assert!(matches!(
        all_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopIteration { ref header }
        } if header.as_str() == "bb:0x2002"
    ));
    assert!(matches!(
        all_facts.infeasible_paths()[0].scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0x2002"
    ));
}

#[test]
fn mixed_loop_unordered_conflicts_use_presence_indicators() {
    let program = mixed_unordered_program();
    let baseline = analyze_baseline(&program);
    let (optional, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x9004"/>
      <block address="0x900e"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(baseline, 492.0);
    assert_eq!(
        optional, 491.0,
        "the loop may repeat when the optional outside block is absent"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(conflict.presence);
    assert_eq!(conflict.scope, Some(InfeasibleScope::Function));
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Aggregate
    ));
    assert_eq!(facts.info().conflicts[0].scope.as_deref(), Some("function"));
    assert_eq!(facts.info().conflicts[0].mode.as_deref(), Some("aggregate"));
    assert_eq!(facts.info().conflicts[0].iteration, None);

    let (mandatory, mandatory_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x9004"/>
      <block address="0x9010"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(
        mandatory, 32.0,
        "a present outside element must suppress the loop element"
    );
    assert!(mandatory_facts.infeasible_paths()[0].presence);

    let (all_iterations, all_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x9002">
      <iteration number="*">
        <conflict>
          <block address="0x9004"/>
          <block address="0x900e"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(
        all_iterations, 491.0,
        "all-iteration presence must keep the optional outside block absent"
    );
    let conflict = &all_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: None,
            ref header,
        } if header.as_str() == "bb:0x9002"
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0x9002"
    ));
    assert_eq!(all_facts.info().conflicts[0].iteration, None);
    assert_eq!(
        all_facts.info().conflicts[0].mode.as_deref(),
        Some("automaton")
    );
}

#[test]
fn mixed_loop_unordered_conflicts_apply_with_ordered_automata() {
    let program = mixed_unordered_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x9004"/>
      <block address="0x9010"/>
    </conflict>
    <conflict>
      <block address="0x9004"/>
      <block address="0x900e"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < baseline,
        "mixed unordered presence must apply beside ordered automata: \
             {constrained} < {baseline}"
    );
    assert_eq!(facts.infeasible_paths().len(), 2);
    assert!(matches!(
        facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton { .. }
    ));
    let mixed = &facts.infeasible_paths()[1];
    assert!(mixed.applied);
    assert!(mixed.presence);
    assert_eq!(mixed.scope, Some(InfeasibleScope::Function));
    assert!(matches!(
        mixed.enforcement,
        InfeasibleEnforcement::Aggregate
    ));
}

#[test]
fn mixed_loop_unordered_conflicts_apply_in_branch_state_products() {
    let board = branch_board(256);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));

    let mut baseline_program = mixed_unordered_program();
    let _ = crate::branch_prediction::analyze_program(&mut baseline_program, prediction);
    let _ = analyze_program_with_branch_prediction(&mut baseline_program, &facts, Some(prediction));
    let baseline = baseline_program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.cycles)
        .expect("baseline cycles");

    let mut constrained_program = mixed_unordered_program();
    let _ = crate::branch_prediction::analyze_program(&mut constrained_program, prediction);
    let mut constrained_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x9004"/>
      <block address="0x900e"/>
    </conflict>
  </function>
</flowfacts>
"#,
        "mixed-state-product.ffx",
    )
    .expect("parse mixed state-product conflict");
    constrained_facts
        .apply_document(document, &constrained_program)
        .expect("apply mixed state-product conflict");
    let _ = analyze_program_with_branch_prediction(
        &mut constrained_program,
        &constrained_facts,
        Some(prediction),
    );
    let wcet = constrained_program.functions[0]
        .wcet
        .as_ref()
        .expect("constraint WCET");
    let constrained = wcet.cycles.expect("finite cycles");
    assert!(
        constrained < baseline,
        "mixed presence must apply in branch state products: {constrained} < {baseline}"
    );
    assert_eq!(
        wcet.ipet
            .as_ref()
            .and_then(|ipet| ipet.branch_model.as_deref()),
        Some("state-product")
    );
    assert!(constrained_facts.infeasible_paths()[0].presence);
}

#[test]
fn mixed_loop_cross_function_conflict_uses_function_scope() {
    let program = loop_cross_partition_program();
    let baseline = analyze_baseline_for(&program, 0xc000);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <conflict ordered="yes">
        <call name="helper">
          <block address="0x9000"/>
        </call>
        <block address="0xc01c"/>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
        "mixed-cross.ffx",
    )
    .expect("mixed cross conflict");
    facts
        .apply_document(document, &program)
        .expect("apply mixed cross conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossFunctionAutomaton
    );
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(cross.reset, OrderedReset::Function);
    assert_eq!(conflict.scope, Some(InfeasibleScope::CrossFunction));

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let constrained = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite caller cycles");
    assert!(
        constrained < baseline,
        "mixed cross-function order must be enforced: {constrained} < {baseline}"
    );
}

#[test]
fn mixed_loop_unordered_conflicts_apply_with_cross_function_automata() {
    let program = loop_cross_partition_program();
    let baseline = analyze_baseline_for(&program, 0xc000);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <conflict ordered="yes">
        <call name="helper">
          <block address="0x9000"/>
        </call>
        <block address="0xc01c"/>
      </conflict>
    </loop>
    <conflict>
      <block address="0xc012"/>
      <block address="0xc016"/>
    </conflict>
  </function>
</flowfacts>
"#,
        "mixed-cross-state.ffx",
    )
    .expect("parse mixed cross state conflict");
    facts
        .apply_document(document, &program)
        .expect("apply mixed cross state conflict");
    assert_eq!(facts.infeasible_paths().len(), 2);
    assert!(facts.infeasible_paths().iter().any(|conflict| matches!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossFunctionAutomaton
    )));
    let mixed = facts
        .infeasible_paths()
        .iter()
        .find(|conflict| conflict.presence)
        .expect("mixed presence constraint");
    assert!(mixed.applied);
    assert_eq!(mixed.scope, Some(InfeasibleScope::Function));
    assert!(matches!(
        mixed.enforcement,
        InfeasibleEnforcement::Aggregate
    ));

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let constrained = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite cycles");
    assert!(
        constrained < baseline,
        "mixed presence must apply beside cross-function automata: \
             {constrained} < {baseline}"
    );
}

#[test]
fn specific_iteration_unordered_applies_with_cross_function_automata() {
    let program = loop_cross_partition_program();
    let baseline = analyze_baseline_for(&program, 0xc000);
    let cross_text = r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="2">
        <conflict ordered="yes">
          <block address="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#;
    let (cross, _) = analyze_with_for(&program, cross_text, 0xc000);
    assert!(cross < baseline, "cross order must prune an iteration path");

    let both_text = r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="2">
        <conflict ordered="yes">
          <block address="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
      <iteration number="1">
        <conflict>
          <block address="0xc012"/>
          <block address="0xc014"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#;
    let (both, facts) = analyze_with_for(&program, both_text, 0xc000);
    assert!(
        both < cross,
        "specific unordered presence must combine with cross automata: \
             {both} < {cross}"
    );
    let presence = facts
        .infeasible_paths()
        .iter()
        .find(|conflict| {
            matches!(
                conflict.enforcement,
                InfeasibleEnforcement::PresenceAutomaton { .. }
            )
        })
        .expect("presence automaton");
    assert!(presence.applied);

    let mixed_text = r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="2">
        <conflict ordered="yes">
          <block address="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
      <iteration number="1">
        <conflict>
          <block address="0xc012"/>
          <block address="0xc01c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#;
    let (mixed, mixed_facts) = analyze_with_for(&program, mixed_text, 0xc000);
    assert!(
        mixed < cross,
        "outside-block presence must combine with cross automata: {mixed} < {cross}"
    );
    assert!(mixed_facts.infeasible_paths().iter().any(|conflict| {
        matches!(
            conflict.enforcement,
            InfeasibleEnforcement::PresenceAutomaton {
                iteration: Some(SpecificIteration::Number(1)),
                ..
            }
        )
    }));
}

#[test]
#[allow(clippy::too_many_lines)]
fn specific_iteration_mixed_loop_ordered_conflicts_use_the_selected_iteration() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let analyze = |text: &str| -> (f64, FlowFacts) { analyze_with(&program, text) };

    let (first, first_facts) = analyze(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="1">
        <conflict ordered="yes">
          <block address="0x2004"/>
          <block address="0x200c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(
        first < baseline,
        "mixed iteration 1 ordering must prune the loop path: {first} < {baseline}"
    );
    let conflict = &first_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopSpecific {
                ref header,
                iteration: SpecificIteration::Number(1)
            }
        } if header.as_str() == "bb:0x2002"
    ));
    assert_eq!(first_facts.info().conflicts[0].iteration, Some(1));

    let (last, last_facts) = analyze(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="-1">
        <conflict ordered="yes">
          <block address="0x2004"/>
          <block address="0x200c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(
        last < baseline,
        "mixed last-iteration ordering must prune the loop path: {last} < {baseline}"
    );
    assert_eq!(last_facts.info().conflicts[0].iteration, Some(-1));

    let (before, _) = analyze(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="1">
        <conflict ordered="yes">
          <block address="0x2000"/>
          <block address="0x2004"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(
        before < baseline,
        "outside-before progress must survive loop entry: {before} < {baseline}"
    );

    let (all, all_facts) = analyze(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="*">
        <conflict ordered="yes">
          <block address="0x2004"/>
          <block address="0x200c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(
        all < baseline,
        "all-iteration mixed ordering must prune the loop: {all} < {baseline}"
    );
    assert!(all_facts.infeasible_paths()[0].applied);
    assert!(matches!(
        all_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopIteration { ref header }
        } if header.as_str() == "bb:0x2002"
    ));
}

#[test]
fn specific_iteration_mixed_loop_cross_function_conflict_uses_the_selected_iteration() {
    let program = loop_cross_partition_program();
    let baseline = analyze_baseline_for(&program, 0xc000);
    let analyze = |number: &str| -> (f64, FlowFacts) {
        let text = format!(
            r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="{number}">
        <conflict ordered="yes">
          <call name="helper">
            <block address="0x9000"/>
          </call>
          <block address="0xc01c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
        );
        let mut facts = facts();
        let document = FlowFactDocument::parse_text(&text, "mixed-specific-cross.ffx")
            .expect("parse mixed specific cross conflict");
        facts
            .apply_document(document, &program)
            .expect("apply mixed specific cross conflict");
        let mut analyzed = program.clone();
        let _ = analyze_program(&mut analyzed, &facts);
        let cycles = analyzed
            .functions
            .iter()
            .find(|function| function.address == 0xc000)
            .and_then(|function| function.wcet.as_ref())
            .and_then(|wcet| wcet.cycles)
            .expect("finite caller cycles");
        (cycles, facts)
    };

    let (first, first_facts) = analyze("1");
    assert!(
        first < baseline,
        "mixed specific cross ordering must prune the loop path: {first} < {baseline}"
    );
    let conflict = &first_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopIteration {
            header: BlockId::new("bb:0xc010")
        }
    );
    assert_eq!(cross.specific_iteration, Some(SpecificIteration::Number(1)));
    assert_eq!(first_facts.info().conflicts[0].iteration, Some(1));

    let (last, last_facts) = analyze("-1");
    assert!(
        last < baseline,
        "mixed last-iteration cross ordering must prune the loop: {last} < {baseline}"
    );
    assert_eq!(last_facts.info().conflicts[0].iteration, Some(-1));

    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="1">
        <conflict ordered="yes">
          <block address="0xc000"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        "mixed-specific-before.ffx",
    )
    .expect("parse mixed specific outside-before conflict");
    facts
        .apply_document(document, &program)
        .expect("apply mixed specific outside-before conflict");
    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let before = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite caller cycles");
    assert!(
        before < baseline,
        "outside-before cross progress must survive loop entry: {before} < {baseline}"
    );
}

#[test]
fn all_iteration_mixed_loop_cross_function_conflict_uses_the_iteration_scope() {
    let program = loop_cross_partition_program();
    let baseline = analyze_baseline_for(&program, 0xc000);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="*">
        <conflict ordered="yes">
          <call name="helper">
            <block address="0x9000"/>
          </call>
          <block address="0xc01c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        "all-mixed-cross.ffx",
    )
    .expect("all-iteration mixed cross conflict");
    facts
        .apply_document(document, &program)
        .expect("apply all-iteration mixed cross conflict");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    let cross = conflict.cross_function.as_ref().expect("cross constraint");
    assert_eq!(
        cross.reset,
        OrderedReset::LoopIteration {
            header: BlockId::new("bb:0xc010")
        }
    );
    assert_eq!(cross.specific_iteration, None);
    assert_eq!(facts.info().conflicts[0].iteration, None);
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xc010"
    ));

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let constrained = analyzed
        .functions
        .iter()
        .find(|function| function.address == 0xc000)
        .and_then(|function| function.wcet.as_ref())
        .and_then(|wcet| wcet.cycles)
        .expect("finite caller cycles");
    assert!(
        constrained < baseline,
        "all-iteration mixed cross ordering must prune the loop: \
             {constrained} < {baseline}"
    );
}

#[test]
fn recovered_calls_stay_partial_with_exact_partitioning() {
    let mut program = partition_diamond_program();
    program.functions[0]
        .cfg
        .recovered_calls
        .push(recovered_call_site(0x5fff));
    let facts = facts();
    let baseline = simple_partition_objective(&program, &facts);

    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let wcet = analyzed.functions[0].wcet.as_ref().expect("function WCET");
    assert_eq!(wcet.status, CfgWcetStatus::Partial);
    assert_eq!(wcet.unresolved_calls, 1);
    let solution = wcet.ipet.clone().expect("partitioned IPET solution");
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("exact partitioning despite recovered call");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert_eq!(solution.objective, baseline);
    assert!(
        partitioning
            .caveats
            .iter()
            .any(|caveat| caveat.contains("recovered call site"))
    );
}

#[test]
fn recovered_calls_stay_partial_with_state_partitioning() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = cache_partition_diamond_program();
    prepare_cache_program(&mut program, &board);
    program.functions[0]
        .cfg
        .recovered_calls
        .push(recovered_call_site(0x1fff));

    let monolithic = state_partition_solution(&program, &board, false);
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &facts);
    let wcet = analyzed.functions[0].wcet.as_ref().expect("function WCET");
    assert_eq!(wcet.status, CfgWcetStatus::Partial);
    assert_eq!(wcet.unresolved_calls, 1);
    let solution = wcet.ipet.clone().expect("partitioned IPET solution");
    let partitioning = solution
        .partitioning
        .as_ref()
        .expect("state partitioning despite recovered call");
    assert_eq!(partitioning.model, "sese-state-product-regions");
    assert!(
        solution.objective + 1e-6 >= monolithic.objective,
        "state partition {} must not undercut monolithic {}",
        solution.objective,
        monolithic.objective
    );
    assert!(
        partitioning
            .caveats
            .iter()
            .any(|caveat| caveat.contains("recovered call site"))
    );
}

#[test]
fn call_site_sensitive_partition_uses_per_site_loop_bounds() {
    let mut root_function = function(
        0x1000,
        FunctionCfg::build(
            vec![
                call_block(0x1000, 1.0, 0x4000),
                call_block(0x1002, 1.0, 0x4000),
                block(0x1004, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x1000, 0x1002, CfgEdgeKind::CallReturn),
                edge(0x1002, 0x1004, CfgEdgeKind::CallReturn),
            ],
            Some(0x1000),
        ),
    );
    root_function.primary_name = "caller".to_owned();
    root_function.demangled_name = None;
    let mut helper_function = function(
        0x4000,
        FunctionCfg::build(
            vec![
                block(0x4000, CfgTerminator::Branch, 1.0),
                block(0x4002, CfgTerminator::Jump, 10.0),
                block(0x4004, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x4000, 0x4002, CfgEdgeKind::Branch),
                edge(0x4000, 0x4004, CfgEdgeKind::Fallthrough),
                edge(0x4002, 0x4000, CfgEdgeKind::Jump),
            ],
            Some(0x4000),
        ),
    );
    helper_function.primary_name = "helper".to_owned();
    helper_function.demangled_name = None;

    let program = ProgramCfg::new(vec![root_function, helper_function]);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="caller">
    <call name="helper" address="0x1000">
      <loop address="0x4000" maxcount="2"/>
    </call>
    <call name="helper" address="0x1002">
      <loop address="0x4000" maxcount="5"/>
    </call>
  </function>
</flowfacts>
"#,
        "call-site.ffx",
    )
    .expect("call-site flow facts");
    facts
        .apply_document(document, &program)
        .expect("apply call-site facts");
    assert!(facts.has_call_site_contexts());

    let mut program = program;
    let _ = analyze_program(&mut program, &facts);
    let root_wcet = program
        .functions
        .iter()
        .find(|function| function.address == 0x1000)
        .and_then(|function| function.wcet.as_ref())
        .expect("caller WCET");
    let helper_wcet = program
        .functions
        .iter()
        .find(|function| function.address == 0x4000)
        .and_then(|function| function.wcet.as_ref())
        .expect("callee WCET");
    assert_eq!(root_wcet.cycles, Some(62.0));
    assert_eq!(helper_wcet.cycles, Some(46.0));
    let partitioning = helper_wcet
        .ipet
        .as_ref()
        .and_then(|ipet| ipet.partitioning.as_ref())
        .expect("call-site-sensitive callee partition");
    assert_eq!(partitioning.model, "sese-branch-regions");
    assert!(
        partitioning
            .caveats
            .iter()
            .any(|caveat| caveat.contains("call-site-sensitive"))
    );
}

#[test]
fn edge_conflict_removes_a_feasible_high_cost_path() {
    let program = diamond_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <edge src="0x1002" dst="0x1004"/>
      <edge src="0x1004" dst="0x1006"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(baseline, 32.0);
    assert_eq!(constrained, 7.0);
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(conflict.scope, Some(InfeasibleScope::Function));
    assert_eq!(conflict.elements.len(), 2);
}

#[test]
fn loop_conflict_uses_the_header_iteration_budget() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, applied_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="*">
        <conflict>
          <block address="0x2004"/>
          <block address="0x2006"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(constrained < baseline, "{constrained} < {baseline}");
    assert!(constrained > 0.0);
    let conflict = &applied_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(!conflict.presence);
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0x2002"
    ));

    let mut exit_facts = facts();
    let exit_document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="*">
        <conflict>
          <block address="0x2004"/>
          <edge src="0x200a" dst="0x200c"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        "exit-conflict.ffx",
    )
    .expect("parse");
    exit_facts
        .apply_document(exit_document, &program)
        .expect("apply conflict");
    let conflict = &exit_facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::PresenceAutomaton {
            iteration: None,
            ref header,
        } if header.as_str() == "bb:0x2002"
    ));
    let mut analyzed = program.clone();
    let _ = analyze_program(&mut analyzed, &exit_facts);
    let cycles = analyzed.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.cycles)
        .expect("finite cycles");
    assert!(
        cycles < baseline,
        "a loop-exit edge participates in all-iteration presence: {cycles} < {baseline}"
    );
}

#[test]
fn structurally_forced_ordered_conflicts_are_applied() {
    let program = diamond_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <edge src="0x1002" dst="0x1004"/>
      <edge src="0x1004" dst="0x1006"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(baseline, 32.0);
    assert_eq!(constrained, 7.0);
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(conflict.ordered);
    assert_eq!(facts.info().conflicts[0].mode.as_deref(), Some("aggregate"));
}

#[test]
fn structurally_impossible_ordered_conflicts_add_no_constraint() {
    let program = diamond_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <edge src="0x1004" dst="0x1006"/>
      <edge src="0x1002" dst="0x1004"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(constrained, baseline);
    let conflict = &facts.infeasible_paths()[0];
    assert!(!conflict.applied);
    assert!(conflict.ordered);
    assert!(
        conflict
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("structurally impossible"))
    );
}

#[test]
fn ordered_iteration_conflicts_use_forced_in_iteration_order() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <iteration number="*">
        <conflict ordered="yes">
          <block address="0x2004"/>
          <block address="0x2006"/>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(constrained < baseline, "{constrained} < {baseline}");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0x2002"
    ));
}

#[test]
fn whole_loop_ordered_conflicts_use_the_automaton_product() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <conflict ordered="yes">
        <block address="0x2004"/>
        <block address="0x2006"/>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
    );
    assert!(constrained < baseline, "{constrained} < {baseline}");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::LoopEntry { .. }
        }
    ));
    assert_eq!(facts.info().conflicts[0].mode.as_deref(), Some("automaton"));
}

#[test]
fn cross_iteration_sequence_forbids_the_loop_backedge() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x200a"/>
      <block address="0x2002"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < baseline,
        "latch-then-header must exclude later iterations: {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::Function
        }
    ));
}

#[test]
fn automaton_product_applies_branch_facts() {
    let program = loop_program();
    let (automaton_only, _) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x200a"/>
      <block address="0x2002"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    let (constrained, _) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x200a"/>
      <block address="0x2002"/>
    </conflict>
    <conditional address="0x2002">
      <case cond="1" executed="false"/>
    </conditional>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < automaton_only,
        "branch fact must apply in the automaton product: {constrained} < {automaton_only}"
    );
}

#[test]
fn multiple_ordered_automata_combine_states() {
    let program = loop_program();
    let (single, _) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x200a"/>
      <block address="0x2002"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    let (combined, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x200a"/>
      <block address="0x2002"/>
    </conflict>
    <conflict ordered="yes">
      <block address="0x2004"/>
      <block address="0x2006"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        combined < single,
        "a second automaton must further constrain the product: {combined} < {single}"
    );
    assert_eq!(facts.infeasible_paths().len(), 2);
    assert!(
        facts
            .infeasible_paths()
            .iter()
            .all(|conflict| conflict.applied)
    );
}

#[test]
fn function_order_across_iterations_uses_the_automaton_product() {
    let program = loop_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x2004"/>
      <block address="0x2006"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(constrained < baseline, "{constrained} < {baseline}");
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::Automaton {
            reset: OrderedReset::Function
        }
    ));
}

#[test]
fn cross_function_conflict_prunes_a_caller_branch() {
    let program = branch_caller_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x1004"/>
      <call name="helper">
        <block address="0x2002"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(baseline, 63.0);
    assert_eq!(constrained, 4.0);
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(conflict.scope, Some(InfeasibleScope::CrossFunction));
    assert_eq!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossFunctionAutomaton
    );
    assert_eq!(conflict.elements.len(), 2);
    let info = facts.info();
    assert_eq!(info.conflicts[0].scope.as_deref(), Some("cross-function"));
    assert_eq!(info.conflicts[0].mode.as_deref(), Some("automaton"));
    let call = info.conflicts[0].call.as_ref().expect("call boundary");
    assert_eq!(call.callee.as_str(), "fn:0x2000");
    assert_eq!(call.block.as_str(), "bb:0x1006");
    assert_eq!(call.continuation.as_str(), "bb:0x1008");
    assert_eq!(
        info.conflicts[0].elements[0]
            .function
            .as_ref()
            .unwrap()
            .as_str(),
        "fn:0x1000"
    );
    assert_eq!(
        info.conflicts[0].elements[1]
            .function
            .as_ref()
            .unwrap()
            .as_str(),
        "fn:0x2000"
    );
}

#[test]
fn cross_function_group_completes_within_one_call() {
    let program = dominating_call_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <call name="helper">
        <block address="0x2002"/>
        <block address="0x2004"/>
      </call>
      <block address="0x5006"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(baseline, 58.0);
    assert_eq!(constrained, 9.0);
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(conflict.scope, Some(InfeasibleScope::CrossFunction));
}

#[test]
fn cross_function_callee_loops_stay_bounded() {
    let program = loop_callee_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <call name="helper">
        <block address="0x2002"/>
      </call>
      <block address="0x5006"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(baseline.is_finite());
    assert!(constrained.is_finite());
    assert!(
        constrained <= baseline,
        "the inlined callee must not add caller paths: {constrained} <= {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert_eq!(conflict.scope, Some(InfeasibleScope::CrossFunction));
}

#[test]
fn cross_function_group_does_not_span_call_invocations() {
    let program = loop_caller_program(true);
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <call name="helper">
        <block address="0x2004"/>
        <block address="0x2006"/>
      </call>
      <block address="0x300a"/>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(baseline, 75.0);
    assert_eq!(constrained, baseline);
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cross_function_group_progress_rolls_back_at_return() {
    let program = loop_caller_program(true);
    let mut facts = facts();
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <call name="helper">
        <block address="0x2004"/>
        <block address="0x2006"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
        "rollback.ffx",
    )
    .expect("parse");
    facts
        .apply_document(document, &program)
        .expect("apply conflict");
    let caller = &program.functions[0];
    let analysis = crate::cfg_graph::analyze(&caller.cfg);
    let reachable: std::collections::BTreeSet<_> = caller
        .cfg
        .blocks_by_address
        .values()
        .copied()
        .filter(|node| analysis.reachable.contains(&caller.cfg.graph[*node].id))
        .collect();
    let scope = crate::flow_facts::FactScope::Insensitive;
    let cross = super::cross_function_constraints(&facts, &caller.id, scope);
    let model = super::build_cross_model(
        &program,
        &caller.cfg,
        caller.cfg.entry.expect("entry"),
        &reachable,
        &std::collections::BTreeMap::new(),
        &facts,
        &caller.id,
        scope,
        &cross,
        &[],
    )
    .expect("cross model");
    let automata = super::cross_automaton_models(&model, &caller.cfg, &cross).expect("automata");
    let automaton = &automata[0];
    let find_edge = |predicate: &dyn Fn(&super::ModelEdge) -> bool| {
        model.edges.iter().position(predicate).expect("model edge")
    };
    let enter = find_edge(&|edge| edge.kind == super::ModelEdgeKind::EnterCall);
    let b_edge = find_edge(&|edge| {
        edge.kind == super::ModelEdgeKind::CalleeEdge
            && model.nodes[edge.target].block.as_str() == "bb:0x2004"
    });
    let c_edge = find_edge(&|edge| {
        edge.kind == super::ModelEdgeKind::CalleeEdge
            && model.nodes[edge.target].block.as_str() == "bb:0x2006"
    });
    let return_edge = find_edge(&|edge| edge.kind == super::ModelEdgeKind::ReturnCall);
    let mut state = super::initial_cross_state(automaton, &model.nodes[model.entry].block)
        .expect("initial state");
    state = super::advance_cross_state(
        &model,
        &program,
        &caller.cfg,
        automaton,
        state,
        &model.edges[enter],
    )
    .expect("enter");
    state = super::advance_cross_state(
        &model,
        &program,
        &caller.cfg,
        automaton,
        state,
        &model.edges[b_edge],
    )
    .expect("first group element");
    assert_eq!(state.sub, 1);
    state = super::advance_cross_state(
        &model,
        &program,
        &caller.cfg,
        automaton,
        state,
        &model.edges[return_edge],
    )
    .expect("return");
    assert_eq!(state.slot, automaton.groups[0].start);
    assert_eq!(state.sub, 0);
    state = super::advance_cross_state(
        &model,
        &program,
        &caller.cfg,
        automaton,
        state,
        &model.edges[enter],
    )
    .expect("re-enter");
    state = super::advance_cross_state(
        &model,
        &program,
        &caller.cfg,
        automaton,
        state,
        &model.edges[c_edge],
    )
    .expect("second invocation");
    assert_eq!(
        state.sub, 0,
        "the group must not continue across call invocations"
    );
}

#[test]
fn ambiguous_cross_function_call_sites_are_ignored() {
    let caller = FunctionCfg::build(
        vec![
            block(0x4000, CfgTerminator::Fallthrough, 1.0),
            call_block(0x4002, 1.0, 0x2000),
            call_block(0x4004, 1.0, 0x2000),
            block(0x4006, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x4000, 0x4002, CfgEdgeKind::Fallthrough),
            edge(0x4002, 0x4004, CfgEdgeKind::CallReturn),
            edge(0x4004, 0x4006, CfgEdgeKind::CallReturn),
        ],
        Some(0x4000),
    );
    let program = straight_callee_program(caller);
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <block address="0x4000"/>
      <call name="helper">
        <block address="0x2002"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(constrained, baseline);
    let conflict = &facts.infeasible_paths()[0];
    assert!(!conflict.applied);
    assert!(
        conflict
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("no unique call site"))
    );
}

#[test]
fn unsupported_cross_function_shapes_are_ignored() {
    let program = branch_caller_program();
    let (multi_group, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict ordered="yes">
      <call name="helper">
        <block address="0x2002"/>
      </call>
      <call name="helper">
        <block address="0x2004"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(multi_group, 63.0);
    let conflict = &facts.infeasible_paths()[0];
    assert!(!conflict.applied);
    assert!(
        conflict
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("repeats call site"))
    );
}

fn cache_board(extra: &str) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:ipet-cache-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

{extra}

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
bound_nonterminating_loops = true
"#
    ))
    .expect("valid cache profile")
}

fn cache_loop_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![block(0x1000, CfgTerminator::Jump, 1.0)],
            vec![edge(0x1000, 0x1000, CfgEdgeKind::Jump)],
            Some(0x1000),
        ),
    )])
}

fn cache_conflict_program() -> ProgramCfg {
    let a_instructions = (0..8)
        .map(|index| instruction(0x4010 + 2 * index, CfgTerminator::Fallthrough, 1.0))
        .collect();
    ProgramCfg::new(vec![function(
        0x4000,
        FunctionCfg::build(
            vec![
                block(0x4000, CfgTerminator::Fallthrough, 1.0),
                CfgBlockDraft {
                    address: 0x4010,
                    size: 16,
                    instructions: a_instructions,
                    calls: Vec::new(),
                    cycles: Some(CostRange::exact(8.0)),
                    terminator: CfgTerminator::Fallthrough,
                },
                block(0x4030, CfgTerminator::Branch, 1.0),
                block(0x4050, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x4000, 0x4010, CfgEdgeKind::Fallthrough),
                edge(0x4010, 0x4030, CfgEdgeKind::Fallthrough),
                edge(0x4030, 0x4000, CfgEdgeKind::Branch),
                edge(0x4030, 0x4050, CfgEdgeKind::Fallthrough),
            ],
            Some(0x4000),
        ),
    )])
}

fn cache_line_split_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x3000,
        FunctionCfg::build(
            vec![
                block(0x3000, CfgTerminator::Fallthrough, 1.0),
                block(0x3010, CfgTerminator::Branch, 1.0),
                block(0x3030, CfgTerminator::Jump, 1.0),
                block(0x3050, CfgTerminator::Jump, 1.0),
            ],
            vec![
                edge(0x3000, 0x3010, CfgEdgeKind::Fallthrough),
                edge(0x3010, 0x3030, CfgEdgeKind::Fallthrough),
                edge(0x3010, 0x3050, CfgEdgeKind::Branch),
                edge(0x3030, 0x3000, CfgEdgeKind::Jump),
                edge(0x3050, 0x3000, CfgEdgeKind::Jump),
            ],
            Some(0x3000),
        ),
    )])
}

fn cache_loop_header_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x2000,
        FunctionCfg::build(
            vec![
                block(0x2002, CfgTerminator::Branch, 1.0),
                block(0x2004, CfgTerminator::Fallthrough, 10.0),
                block(0x2006, CfgTerminator::Fallthrough, 20.0),
                block(0x2008, CfgTerminator::Fallthrough, 5.0),
                block(0x200a, CfgTerminator::Branch, 1.0),
                block(0x200c, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x2002, 0x2004, CfgEdgeKind::Branch),
                edge(0x2002, 0x2008, CfgEdgeKind::Fallthrough),
                edge(0x2004, 0x2006, CfgEdgeKind::Fallthrough),
                edge(0x2006, 0x200a, CfgEdgeKind::Fallthrough),
                edge(0x2008, 0x200a, CfgEdgeKind::Fallthrough),
                edge(0x200a, 0x2002, CfgEdgeKind::Branch),
                edge(0x200a, 0x200c, CfgEdgeKind::Fallthrough),
            ],
            Some(0x2002),
        ),
    )])
}

fn data_cache_loop_program() -> ProgramCfg {
    let mut instruction = instruction(0x1000, CfgTerminator::Jump, 1.0);
    instruction.memory_accesses = vec![CfgMemoryAccess {
        kind: CfgMemoryAccessKind::Read,
        address: Some(Addr::new(0x2000)),
        width: 4,
        resolution: CfgMemoryResolution::Direct,
        base: None,
        index: None,
        disp: 0,
        cacheable: None,
    }];
    let block = CfgBlockDraft {
        address: 0x1000,
        size: 2,
        instructions: vec![instruction],
        calls: Vec::new(),
        cycles: Some(CostRange::exact(1.0)),
        terminator: CfgTerminator::Jump,
    };
    ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![block],
            vec![edge(0x1000, 0x1000, CfgEdgeKind::Jump)],
            Some(0x1000),
        ),
    )])
}

fn data_cache_write_loop_program() -> ProgramCfg {
    let mut instruction = instruction(0x1000, CfgTerminator::Jump, 1.0);
    instruction.memory_accesses = vec![
        CfgMemoryAccess {
            kind: CfgMemoryAccessKind::Read,
            address: Some(Addr::new(0x2000)),
            width: 4,
            resolution: CfgMemoryResolution::Direct,
            base: None,
            index: None,
            disp: 0,
            cacheable: None,
        },
        CfgMemoryAccess {
            kind: CfgMemoryAccessKind::Write,
            address: Some(Addr::new(0x2000)),
            width: 4,
            resolution: CfgMemoryResolution::Direct,
            base: None,
            index: None,
            disp: 0,
            cacheable: None,
        },
    ];
    let block = CfgBlockDraft {
        address: 0x1000,
        size: 2,
        instructions: vec![instruction],
        calls: Vec::new(),
        cycles: Some(CostRange::exact(1.0)),
        terminator: CfgTerminator::Jump,
    };
    ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![block],
            vec![edge(0x1000, 0x1000, CfgEdgeKind::Jump)],
            Some(0x1000),
        ),
    )])
}

fn prepare_cache_program(program: &mut ProgramCfg, board: &BoardProfile) {
    if let Some(cache) = board.instruction_cache() {
        let info = crate::icache::analyze_program(program, cache);
        program.cache = Some(info);
    }
    if let Some(cache) = board.data_cache() {
        let info = crate::dcache::analyze_program(program, cache, board.data_memory_regions());
        program.data_cache = Some(info);
    }
}

fn disable_cache_state_ipet(program: &mut ProgramCfg) {
    if let Some(cache) = &mut program.cache {
        cache.invalidate_on_call = false;
    }
    if let Some(cache) = &mut program.data_cache {
        cache.invalidate_on_call = false;
    }
}

fn run_ipet(program: &mut ProgramCfg, board: &BoardProfile) -> (f64, Option<String>) {
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let _ = analyze_program(program, &facts);
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("IPET solution");
    (ipet.objective, ipet.cache_model.clone())
}

#[test]
fn instruction_cache_state_product_avoids_repeated_misses() {
    let board = cache_board(
        r"
[instruction_cache]
size = 32
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = cache_loop_program();
    prepare_cache_program(&mut program, &board);

    let mut block_bounds = program.clone();
    disable_cache_state_ipet(&mut block_bounds);
    let (block_objective, block_model) = run_ipet(&mut block_bounds, &board);
    assert_eq!(block_objective, 44.0);
    assert_eq!(block_model.as_deref(), Some("block-bounds"));

    let (objective, model) = run_ipet(&mut program, &board);
    assert_eq!(objective, 14.0);
    assert_eq!(model.as_deref(), Some("state-product"));
}

#[test]
fn data_cache_state_product_avoids_repeated_misses() {
    let board = cache_board(
        r"
[data_cache]
size = 64
line_bytes = 32
ways = 2
miss_penalty = 10
write_allocate = true
max_states = 16
",
    );
    let mut program = data_cache_loop_program();
    prepare_cache_program(&mut program, &board);

    let mut block_bounds = program.clone();
    disable_cache_state_ipet(&mut block_bounds);
    let (block_objective, _) = run_ipet(&mut block_bounds, &board);
    assert_eq!(block_objective, 44.0);

    let (objective, model) = run_ipet(&mut program, &board);
    assert_eq!(objective, 14.0);
    assert_eq!(model.as_deref(), Some("state-product"));
}

#[test]
fn cache_persistence_constraints_apply_in_the_automaton_product() {
    let board = cache_board(
        r"
[instruction_cache]
size = 32
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16
",
    );
    let mut program = cache_loop_header_program();
    prepare_cache_program(&mut program, &board);
    let conflict = r#"
<flowfacts>
  <function name="main">
    <loop address="0x2002">
      <conflict ordered="yes">
        <block address="0x2004"/>
        <block address="0x2006"/>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#;
    let mut bounded = program.clone();
    bounded
        .cache
        .as_mut()
        .expect("cache info")
        .invalidate_on_call = false;
    let mut bounded_facts = facts();
    let document = FlowFactDocument::parse_text(conflict, "cache-persistence.ffx").expect("parse");
    bounded_facts
        .apply_document(document, &bounded)
        .expect("apply conflict");
    let _ = analyze_program(&mut bounded, &bounded_facts);
    let bounded_ipet = bounded.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("bounded IPET");
    assert_eq!(bounded_ipet.cache_model.as_deref(), Some("block-bounds"));

    let mut constrained = program.clone();
    let mut constrained_facts = facts();
    let document = FlowFactDocument::parse_text(conflict, "cache-persistence.ffx").expect("parse");
    constrained_facts
        .apply_document(document, &constrained)
        .expect("apply conflict");
    let _ = analyze_program(&mut constrained, &constrained_facts);
    let ipet = constrained.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("persistence IPET");
    assert_eq!(ipet.cache_model.as_deref(), Some("ccg"));
    assert!(
        ipet.objective < bounded_ipet.objective,
        "CCG flow must cap repeated loop misses: {} < {}",
        ipet.objective,
        bounded_ipet.objective
    );
}

#[test]
fn line_split_tracks_a_persistent_line_inside_a_conflicting_set() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 64
",
    );
    let mut program = cache_line_split_program();
    prepare_cache_program(&mut program, &board);
    let persistence = &program.cache.as_ref().expect("cache info").persistence;
    assert!(
        persistence
            .regions
            .iter()
            .any(|region| region.lines.iter().any(|line| line.get() == 0x3010)),
        "the shared branch line must be persistent even though the set has three lines"
    );
    let conflict = r#"
<flowfacts>
  <function name="main">
    <loop address="0x3000">
      <conflict ordered="yes">
        <block address="0x3010"/>
        <block address="0x3030"/>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#;
    let mut bounded = program.clone();
    bounded
        .cache
        .as_mut()
        .expect("cache info")
        .invalidate_on_call = false;
    let mut bounded_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let document = FlowFactDocument::parse_text(conflict, "line-split.ffx").expect("parse");
    bounded_facts
        .apply_document(document, &bounded)
        .expect("apply conflict");
    let _ = analyze_program(&mut bounded, &bounded_facts);
    let bounded_ipet = bounded.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("bounded IPET");

    let mut constrained = program.clone();
    let mut constrained_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let document = FlowFactDocument::parse_text(conflict, "line-split.ffx").expect("parse");
    constrained_facts
        .apply_document(document, &constrained)
        .expect("apply conflict");
    let _ = analyze_program(&mut constrained, &constrained_facts);
    let ipet = constrained.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("conflict-graph IPET");
    assert_eq!(ipet.cache_model.as_deref(), Some("conflict-graph"));
    assert!(
        ipet.objective < bounded_ipet.objective,
        "conflict-graph constraints must cap the persistent line: {} < {}",
        ipet.objective,
        bounded_ipet.objective
    );
}

#[test]
fn conflict_graph_applies_when_the_concrete_cache_analysis_falls_back() {
    let board = cache_board(
        r"
[instruction_cache]
size = 32
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 1
",
    );
    let mut program = cache_loop_header_program();
    prepare_cache_program(&mut program, &board);
    let cache_info = program.cache.as_ref().expect("cache info");
    assert!(
        cache_info.functions_fallback > 0,
        "max_states = 1 must force the concrete analysis fallback"
    );
    assert!(cache_info.persistence.regions.is_empty());

    let mut bounded = program.clone();
    bounded
        .cache
        .as_mut()
        .expect("cache info")
        .invalidate_on_call = false;
    let bounded_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let _ = analyze_program(&mut bounded, &bounded_facts);
    let bounded_ipet = bounded.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("bounded IPET");

    let mut constrained = program.clone();
    let constrained_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let _ = analyze_program(&mut constrained, &constrained_facts);
    let ipet = constrained.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("conflict-graph IPET");
    assert_eq!(ipet.cache_model.as_deref(), Some("ccg"));
    assert!(
        ipet.objective < bounded_ipet.objective,
        "CCG flow must work without concrete state persistence: {} < {}",
        ipet.objective,
        bounded_ipet.objective
    );
    let ccg = ipet.cache_ccg.as_ref().expect("CCG summary");
    assert!(ccg.nodes > 0 && ccg.edges > 0 && ccg.constraints > 0);
    let json = serde_json::to_value(ipet).expect("IPET JSON");
    assert_eq!(json["cache_ccg"]["model"], "instruction-ccg-lru");
    assert!(
        json["cache_ccg"]["nodes"]
            .as_u64()
            .is_some_and(|nodes| nodes > 0)
    );
}

#[test]
fn conflict_graph_caps_repeated_line_misses_across_blocks() {
    let board = cache_board(
        r"
[instruction_cache]
size = 64
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 1
",
    );
    let mut program = cache_conflict_program();
    prepare_cache_program(&mut program, &board);
    assert!(
        program
            .cache
            .as_ref()
            .expect("cache info")
            .functions_fallback
            > 0,
        "max_states = 1 must force fallback"
    );

    let mut bounded = program.clone();
    bounded
        .cache
        .as_mut()
        .expect("cache info")
        .invalidate_on_call = false;
    let bounded_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let _ = analyze_program(&mut bounded, &bounded_facts);
    let bounded_ipet = bounded.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("bounded IPET");

    let mut constrained = program.clone();
    let constrained_facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let _ = analyze_program(&mut constrained, &constrained_facts);
    let ipet = constrained.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("conflict-graph IPET");
    assert_eq!(ipet.cache_model.as_deref(), Some("ccg"));
    assert!(
        ipet.objective < bounded_ipet.objective,
        "CCG flow must cap repeated line misses: {} < {}",
        ipet.objective,
        bounded_ipet.objective
    );
}

#[test]
fn conflict_graph_does_not_cap_nonallocating_store_misses() {
    let board = cache_board(
        r"
[data_cache]
size = 64
line_bytes = 32
ways = 2
miss_penalty = 10
write_allocate = false
max_states = 1
",
    );
    let mut program = data_cache_write_loop_program();
    prepare_cache_program(&mut program, &board);
    let (objective, model) = run_ipet(&mut program, &board);
    assert_eq!(objective, 84.0);
    assert_eq!(model.as_deref(), Some("block-bounds"));
}

#[test]
fn combined_cache_state_product_models_both_caches() {
    let board = cache_board(
        r"
[instruction_cache]
size = 32
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16

[data_cache]
size = 64
line_bytes = 32
ways = 2
miss_penalty = 10
write_allocate = true
max_states = 16
",
    );
    let mut program = data_cache_loop_program();
    prepare_cache_program(&mut program, &board);

    let mut block_bounds = program.clone();
    disable_cache_state_ipet(&mut block_bounds);
    let (block_objective, _) = run_ipet(&mut block_bounds, &board);
    assert_eq!(block_objective, 84.0);

    let (objective, model) = run_ipet(&mut program, &board);
    assert_eq!(objective, 24.0);
    assert_eq!(model.as_deref(), Some("state-product"));
}

fn branch_loop_program() -> ProgramCfg {
    ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![
                block(0x1000, CfgTerminator::Branch, 1.0),
                block(0x1002, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x1000, 0x1000, CfgEdgeKind::Branch),
                edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
            ],
            Some(0x1000),
        ),
    )])
}

fn branch_board(max_states: usize) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:ipet-branch-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[branch_prediction]
model = "bimodal"
mispredict_penalty = 3
initial_state = "weakly-not-taken"
max_states = {max_states}

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#
    ))
    .expect("valid branch profile")
}

fn two_call_branching_program() -> ProgramCfg {
    let caller = FunctionCfg::build(
        vec![
            block(0x1000, CfgTerminator::Fallthrough, 1.0),
            call_block(0x1002, 1.0, 0x2000),
            block(0x1004, CfgTerminator::Fallthrough, 1.0),
            call_block(0x1006, 1.0, 0x2000),
            block(0x1008, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
            edge(0x1002, 0x1004, CfgEdgeKind::CallReturn),
            edge(0x1004, 0x1006, CfgEdgeKind::Fallthrough),
            edge(0x1006, 0x1008, CfgEdgeKind::CallReturn),
        ],
        Some(0x1000),
    );
    branching_callee_program(caller)
}

fn global_history_board(model: &str, max_states: usize) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:ipet-global-history-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[branch_prediction]
model = "{model}"
mispredict_penalty = 3
initial_state = "weakly-not-taken"
history_bits = 3
initial_history = 0
max_states = {max_states}

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#
    ))
    .expect("valid global-history branch profile")
}

fn two_level_board(level1: &str, level2: &str, max_states: usize) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:ipet-two-level-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[branch_prediction]
model = "two-level"
mispredict_penalty = 3
initial_state = "weakly-not-taken"
history_bits = 3
initial_history = 0
level1_history = "{level1}"
level2_table = "{level2}"
max_states = {max_states}

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#
    ))
    .expect("valid two-level branch profile")
}

fn tournament_board(max_states: usize) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:ipet-tournament-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[branch_prediction]
model = "tournament"
mispredict_penalty = 3
initial_state = "weakly-not-taken"
history_bits = 3
initial_history = 0
choice_initial_state = "weakly-not-taken"
max_states = {max_states}

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#
    ))
    .expect("valid tournament branch profile")
}

fn unknown_first_branch_board(max_states: usize) -> BoardProfile {
    BoardProfile::parse_toml(&format!(
        r#"
schema_version = 2
id = "board:ipet-unknown-first-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[branch_prediction]
model = "bimodal"
mispredict_penalty = 3
initial_state = "weakly-not-taken"
first_execution = "unknown"
max_states = {max_states}

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#
    ))
    .expect("valid unknown-first branch profile")
}

#[test]
fn btb_state_product_models_cold_and_repeated_transfers() {
    let board = BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:ipet-btb-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[branch_target_buffer]
entries = 2
ways = 1
miss_penalty = 2
max_states = 16

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#,
    )
    .expect("valid BTB profile");
    let btb_profile = board.branch_target_buffer().expect("BTB profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = diamond_program();
    let info = crate::btb::analyze_program(&mut program, btb_profile);
    program.btb = Some(info);
    let _ = analyze_program(&mut program, &facts);
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("BTB IPET");
    assert_eq!(ipet.btb_model.as_deref(), Some("state-product"));
    assert!(ipet.objective > 0.0);
}

#[test]
fn ras_state_product_models_return_after_entry_eviction() {
    let board = BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:ipet-ras-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 1_000_000

[return_address_stack]
entries = 1
miss_penalty = 2
max_states = 16

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
"#,
    )
    .expect("valid RAS profile");
    let ras_profile = board.return_address_stack().expect("RAS profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let cfg = FunctionCfg::build(
        vec![
            block(0x1000, CfgTerminator::Fallthrough, 1.0),
            block(0x1002, CfgTerminator::Call, 1.0),
            block(0x1004, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
            edge(0x1002, 0x1004, CfgEdgeKind::CallReturn),
        ],
        Some(0x1000),
    );
    let mut program = ProgramCfg::new(vec![function(0x1000, cfg)]);
    let info = crate::ras::analyze_program(&mut program, ras_profile);
    program.ras = Some(info);
    let _ = analyze_program(&mut program, &facts);
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("RAS IPET");
    assert_eq!(ipet.ras_model.as_deref(), Some("state-product"));
    assert!(ipet.objective > 0.0);
    let return_block =
        &program.functions[0].cfg.graph[program.functions[0].cfg.blocks_by_address[&0x1004]];
    let ras = return_block.ras.as_ref().expect("RAS metadata");
    assert_eq!(ras.misses_max, 1);
}

#[test]
fn branch_state_product_models_loop_warmup() {
    let board = branch_board(16);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = branch_loop_program();
    let _ = crate::branch_prediction::analyze_program(&mut program, prediction);

    let mut block_bounds = program.clone();
    let _ = analyze_program(&mut block_bounds, &facts);
    let block_ipet = block_bounds.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("block-bounds IPET");
    assert_eq!(block_ipet.objective, 17.0);

    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let state_ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("state-product IPET");
    assert_eq!(state_ipet.objective, 11.0);
    assert_eq!(state_ipet.branch_model.as_deref(), Some("state-product"));
    assert_eq!(state_ipet.cache_model, None);
}

#[test]
fn branch_state_product_models_unknown_first_execution() {
    let board = unknown_first_branch_board(16);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = branch_loop_program();
    let info = crate::branch_prediction::analyze_program(&mut program, prediction);
    assert_eq!(info.first_execution.as_deref(), Some("unknown"));
    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("unknown-first IPET");
    assert_eq!(ipet.branch_model.as_deref(), Some("state-product"));
    assert!(ipet.objective > 11.0);
}

#[test]
fn branch_state_product_models_global_history() {
    for model in ["global-history", "gshare", "local-history"] {
        let board = global_history_board(model, 128);
        let prediction = board.branch_prediction().expect("branch profile");
        let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
        let mut program = branch_loop_program();
        let info = crate::branch_prediction::analyze_program(&mut program, prediction);
        assert_eq!(info.model, model);
        assert_eq!(info.history_bits, Some(3));
        assert_eq!(info.initial_history, Some(0));
        let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
        let ipet = program.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.ipet.as_ref())
            .expect("global-history IPET");
        assert_eq!(ipet.branch_model.as_deref(), Some("state-product"));
        assert!(ipet.objective > 0.0);
    }
}

#[test]
fn branch_state_product_models_two_level_history() {
    for (level1, level2) in [("local", "global"), ("global", "per-address")] {
        let board = two_level_board(level1, level2, 32);
        let prediction = board.branch_prediction().expect("branch profile");
        let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
        let mut program = branch_loop_program();
        let info = crate::branch_prediction::analyze_program(&mut program, prediction);
        assert_eq!(info.model, "two-level");
        assert_eq!(info.level1_history.as_deref(), Some(level1));
        assert_eq!(info.level2_table.as_deref(), Some(level2));
        let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
        let ipet = program.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.ipet.as_ref())
            .expect("two-level IPET");
        assert_eq!(ipet.branch_model.as_deref(), Some("state-product"));
        assert!(ipet.objective > 0.0);
    }
}

#[test]
fn interprocedural_state_product_models_two_level_history() {
    for (level1, level2) in [("local", "global"), ("global", "per-address")] {
        let board = two_level_board(level1, level2, 128);
        let prediction = board.branch_prediction().expect("branch profile");
        let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
        let mut program = two_call_branching_program();
        let _ = crate::branch_prediction::analyze_program(&mut program, prediction);
        let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
        let ipet = program.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.ipet.as_ref())
            .expect("two-level interprocedural IPET");
        assert_eq!(
            ipet.branch_model.as_deref(),
            Some("interprocedural-state-product")
        );
        assert!(ipet.objective > 0.0);
    }
}

#[test]
fn branch_state_product_models_tournament_history() {
    let board = tournament_board(32);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = branch_loop_program();
    let info = crate::branch_prediction::analyze_program(&mut program, prediction);
    assert_eq!(info.model, "tournament");
    assert_eq!(
        info.choice_initial_state.as_deref(),
        Some("weakly-not-taken")
    );
    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("tournament IPET");
    assert_eq!(ipet.branch_model.as_deref(), Some("state-product"));
    assert!(ipet.objective > 0.0);
}

#[test]
fn interprocedural_state_product_models_tournament_history() {
    let board = tournament_board(128);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = two_call_branching_program();
    let _ = crate::branch_prediction::analyze_program(&mut program, prediction);
    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("tournament interprocedural IPET");
    assert_eq!(
        ipet.branch_model.as_deref(),
        Some("interprocedural-state-product")
    );
    assert!(ipet.objective > 0.0);
}

#[test]
fn interprocedural_branch_state_models_callee_warmup() {
    let board = branch_board(16);
    let prediction = board.branch_prediction().expect("branch profile");
    let mut facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let caller = FunctionCfg::build(
        vec![
            block(0x1000, CfgTerminator::Fallthrough, 1.0),
            call_block(0x1002, 1.0, 0x2000),
            block(0x1004, CfgTerminator::Fallthrough, 1.0),
            call_block(0x1006, 1.0, 0x2000),
            block(0x1008, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
            edge(0x1002, 0x1004, CfgEdgeKind::CallReturn),
            edge(0x1004, 0x1006, CfgEdgeKind::Fallthrough),
            edge(0x1006, 0x1008, CfgEdgeKind::CallReturn),
        ],
        Some(0x1000),
    );
    let mut program = branching_callee_program(caller);
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <conditional>
    <condition address="0x2002"/>
    <case cond="0" executed="false"/>
  </conditional>
</flowfacts>
"#,
        "force-taken.ffx",
    )
    .expect("branch fact");
    facts
        .apply_document(document, &program)
        .expect("apply branch fact");
    let _ = crate::branch_prediction::analyze_program(&mut program, prediction);
    let mut baseline = program.clone();
    let _ = super::analyze_program_impl(&mut baseline, &facts, Some(prediction), None);
    let baseline_ipet = baseline.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("baseline IPET");
    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("interprocedural IPET");
    assert_eq!(
        ipet.branch_model.as_deref(),
        Some("interprocedural-state-product")
    );
    let json = serde_json::to_value(ipet).expect("IPET JSON");
    assert_eq!(json["branch_model"], "interprocedural-state-product");
    assert!(ipet.objective < baseline_ipet.objective);
    assert!(ipet.objective > 0.0);
}

#[test]
fn interprocedural_state_product_models_global_history() {
    for model in ["global-history", "gshare", "local-history"] {
        let board = global_history_board(model, 128);
        let prediction = board.branch_prediction().expect("branch profile");
        let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
        let mut program = two_call_branching_program();
        let _ = crate::branch_prediction::analyze_program(&mut program, prediction);
        let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
        let ipet = program.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.ipet.as_ref())
            .expect("history-model interprocedural IPET");
        assert_eq!(
            ipet.branch_model.as_deref(),
            Some("interprocedural-state-product"),
            "model {model} should use interprocedural state"
        );
        assert!(ipet.objective > 0.0);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn interprocedural_branch_state_tracks_unknown_first_execution() {
    let board = unknown_first_branch_board(16);
    let prediction = board.branch_prediction().expect("branch profile");
    let mut facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let caller = FunctionCfg::build(
        vec![
            block(0x1000, CfgTerminator::Fallthrough, 1.0),
            call_block(0x1002, 1.0, 0x2000),
            block(0x1004, CfgTerminator::Fallthrough, 1.0),
            call_block(0x1006, 1.0, 0x2000),
            block(0x1008, CfgTerminator::Return, 1.0),
        ],
        vec![
            edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
            edge(0x1002, 0x1004, CfgEdgeKind::CallReturn),
            edge(0x1004, 0x1006, CfgEdgeKind::Fallthrough),
            edge(0x1006, 0x1008, CfgEdgeKind::CallReturn),
        ],
        Some(0x1000),
    );
    let mut program = branching_callee_program(caller);
    let document = FlowFactDocument::parse_text(
        r#"
<flowfacts>
  <conditional>
    <condition address="0x2002"/>
    <case cond="0" executed="false"/>
  </conditional>
</flowfacts>
"#,
        "force-taken.ffx",
    )
    .expect("branch fact");
    facts
        .apply_document(document, &program)
        .expect("apply branch fact");
    let _ = crate::branch_prediction::analyze_program(&mut program, prediction);
    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("unknown-first interprocedural IPET");
    assert_eq!(
        ipet.branch_model.as_deref(),
        Some("interprocedural-state-product")
    );
    assert!(ipet.objective > 0.0);
}

#[test]
fn branch_state_ipet_falls_back_when_analysis_falls_back() {
    let board = branch_board(1);
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = branch_loop_program();
    let _ = crate::branch_prediction::analyze_program(&mut program, prediction);
    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("fallback IPET");
    assert_eq!(ipet.objective, 17.0);
    assert_eq!(ipet.branch_model.as_deref(), Some("block-bounds"));
}

#[test]
fn cache_and_branch_state_products_combine() {
    let board = BoardProfile::parse_toml(
        r"
schema_version = 2
id = 'board:ipet-cache-branch-test'
arch = 'riscv64'
cpu = 'riscv64-bounded'

[clocks.core]
hz = 1_000_000

[instruction_cache]
size = 32
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 16

[branch_prediction]
model = 'bimodal'
mispredict_penalty = 3
initial_state = 'weakly-not-taken'
max_states = 16

[wcet]
default_loop_bound = 4
auto_loop_bounds = false
",
    )
    .expect("valid combined profile");
    let cache = board.instruction_cache().expect("cache profile");
    let prediction = board.branch_prediction().expect("branch profile");
    let facts = FlowFacts::from_wcet_profile(board.wcet().expect("wcet section"));
    let mut program = branch_loop_program();
    let info = crate::icache::analyze_program(&mut program, cache);
    program.cache = Some(info);
    let _ = crate::branch_prediction::analyze_program(&mut program, prediction);

    let mut block_bounds = program.clone();
    let _ = analyze_program(&mut block_bounds, &facts);
    let block_objective = block_bounds.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("block IPET")
        .objective;

    let _ = analyze_program_with_branch_prediction(&mut program, &facts, Some(prediction));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("combined IPET");
    assert_eq!(ipet.cache_model.as_deref(), Some("state-product"));
    assert_eq!(ipet.branch_model.as_deref(), Some("state-product"));
    assert!(ipet.objective > 0.0 && ipet.objective <= block_objective);
}

#[test]
fn pipeline_edge_stalls_add_to_ipet_objective() {
    let mut program = ProgramCfg::new(vec![function(
        0x1000,
        FunctionCfg::build(
            vec![
                block(0x1000, CfgTerminator::Fallthrough, 1.0),
                block(0x1002, CfgTerminator::Fallthrough, 1.0),
                block(0x1004, CfgTerminator::Return, 1.0),
            ],
            vec![
                edge(0x1000, 0x1002, CfgEdgeKind::Fallthrough),
                edge(0x1002, 0x1004, CfgEdgeKind::Fallthrough),
            ],
            Some(0x1000),
        ),
    )]);
    let facts = facts();
    let mut baseline = program.clone();
    let _ = analyze_program(&mut baseline, &facts);
    assert_eq!(
        baseline.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.ipet.as_ref())
            .expect("baseline IPET")
            .objective,
        3.0
    );

    program.pipeline = Some(CfgPipelineInfo {
        model: "test-edge-context".to_owned(),
        edges: vec![CfgPipelineEdgeInfo {
            function: FunctionId::new("fn:0x1000"),
            source: Addr::new(0x1000),
            target: Addr::new(0x1002),
            site: Addr::new(0x1000),
            stall_cycles: 5.0,
        }],
        caveats: Vec::new(),
    });
    let _ = analyze_program(&mut program, &facts);
    assert_eq!(
        program.functions[0]
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.ipet.as_ref())
            .expect("pipeline IPET")
            .objective,
        8.0
    );
}

#[test]
fn conflict_graph_applies_when_cache_analysis_falls_back() {
    let board = cache_board(
        r"
[instruction_cache]
size = 32
line_bytes = 16
ways = 2
miss_penalty = 10
max_states = 1
",
    );
    let mut program = cache_loop_program();
    prepare_cache_program(&mut program, &board);
    let (objective, model) = run_ipet(&mut program, &board);
    assert_eq!(objective, 14.0);
    assert_eq!(model.as_deref(), Some("conflict-graph"));
    let ipet = program.functions[0]
        .wcet
        .as_ref()
        .and_then(|wcet| wcet.ipet.as_ref())
        .expect("IPET solution");
    let conflicts = ipet.cache_conflicts.as_ref().expect("conflict graph");
    assert_eq!(conflicts.model, "line-conflict-graph");
    assert!(conflicts.constraints > 0);
    let json = serde_json::to_value(ipet).expect("IPET JSON");
    assert_eq!(json["cache_conflicts"]["model"], "line-conflict-graph");
    assert!(
        json["cache_conflicts"]["constraints"]
            .as_u64()
            .is_some_and(|constraints| constraints > 0)
    );
}

#[test]
fn cross_function_unordered_group_must_match_one_invocation() {
    let program = two_call_branching_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x1000"/>
      <call name="helper" address="0x1002">
        <block address="0x2004"/>
        <block address="0x2006"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert_eq!(
        constrained, baseline,
        "callee elements in alternative branches cannot complete one invocation"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
}

#[test]
fn cross_function_unordered_multiple_groups_require_all_calls() {
    let program = multi_group_cross_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <call name="helper" address="0xa012">
        <block address="0xb002"/>
      </call>
      <call name="helper" address="0xa016">
        <block address="0xb002"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < baseline,
        "both call groups together must be infeasible: {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert_eq!(
        conflict
            .cross_function
            .as_ref()
            .map(|cross| cross.groups.len()),
        Some(2)
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn loop_scoped_cross_function_unordered_presence_prunes_body() {
    let program = loop_cross_partition_program();
    let baseline = analyze_baseline_for(&program, 0xc000);
    let (constrained, facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <conflict>
        <block address="0xc010"/>
        <call name="helper">
          <block address="0x9000"/>
        </call>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
        0xc000,
    );
    assert!(
        constrained < baseline,
        "loop-scoped caller and call presence must prune the body: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert!(matches!(
        conflict.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xc010"
    ));
    assert_eq!(facts.info().conflicts[0].scope.as_deref(), Some("loop"));

    let (outside, outside_facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <conflict>
        <block address="0xc016"/>
        <call name="helper">
          <block address="0x9000"/>
        </call>
      </conflict>
    </loop>
  </function>
</flowfacts>
"#,
        0xc000,
    );
    assert_eq!(outside, baseline);
    assert!(!outside_facts.infeasible_paths()[0].applied);
    assert!(
        outside_facts.infeasible_paths()[0]
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("outside the selected loop"))
    );

    let analyze_iteration = |number: &str| -> (f64, FlowFacts) {
        analyze_with_for(
            &program,
            &format!(
                r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="{number}">
        <conflict>
          <block address="0xc010"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#
            ),
            0xc000,
        )
    };

    let (first, first_facts) = analyze_iteration("1");
    assert!(
        first < baseline,
        "iteration 1 cross-function presence must prune the body: \
             {first} < {baseline}"
    );
    assert!(matches!(
        first_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert_eq!(first_facts.info().conflicts[0].iteration, Some(1));

    let (second, second_facts) = analyze_iteration("2");
    assert!(
        second < baseline && second > first,
        "iteration 2 only forbids the second body: {second} < {baseline}"
    );
    assert_eq!(second_facts.info().conflicts[0].iteration, Some(2));

    let (last, last_facts) = analyze_iteration("-1");
    assert!(
        last < baseline,
        "last-iteration cross-function presence must prune the body: \
             {last} < {baseline}"
    );
    assert_eq!(last_facts.info().conflicts[0].iteration, Some(-1));

    let (above_bound, _) = analyze_iteration("5");
    assert_eq!(
        above_bound, baseline,
        "a cross-function iteration above the loop bound is vacuous"
    );

    let (all_iterations, all_facts) = analyze_iteration("*");
    assert!(
        all_iterations < baseline,
        "all-iteration cross-function presence must prune the body: \
             {all_iterations} < {baseline}"
    );
    assert!(all_facts.infeasible_paths()[0].applied);
    assert!(matches!(
        all_facts.infeasible_paths()[0].enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert_eq!(all_facts.info().conflicts[0].iteration, None);

    let (mixed_all, mixed_all_facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="*">
        <conflict>
          <block address="0xc016"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        0xc000,
    );
    assert!(
        mixed_all < baseline,
        "all-iteration mixed presence must include outside blocks: \
             {mixed_all} < {baseline}"
    );
    assert!(mixed_all_facts.infeasible_paths()[0].applied);
    assert_eq!(mixed_all_facts.info().conflicts[0].iteration, None);

    let (mixed_iteration, mixed_facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="1">
        <conflict>
          <block address="0xc016"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        0xc000,
    );
    assert!(
        mixed_iteration < baseline,
        "outside caller presence must combine with selected-iteration groups: \
             {mixed_iteration} < {baseline}"
    );
    let mixed = &mixed_facts.infeasible_paths()[0];
    assert!(mixed.applied);
    assert!(matches!(
        mixed.enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert!(matches!(
        mixed.scope,
        Some(InfeasibleScope::Loop { ref header }) if header.as_str() == "bb:0xc010"
    ));
    assert_eq!(mixed_facts.info().conflicts[0].iteration, Some(1));

    let (mixed_last, mixed_last_facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0xc010">
      <iteration number="-1">
        <conflict>
          <block address="0xc016"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        0xc000,
    );
    assert!(
        mixed_last < baseline,
        "last-iteration mixed presence must include outside blocks: \
             {mixed_last} < {baseline}"
    );
    assert_eq!(mixed_last_facts.info().conflicts[0].iteration, Some(-1));
}

#[test]
fn mixed_specific_cross_unordered_tracks_outside_call_groups() {
    let program = mixed_specific_cross_program();
    let baseline = analyze_baseline_for(&program, 0x7600);
    let (constrained, facts) = analyze_with_for(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <loop address="0x7602">
      <iteration number="1">
        <conflict>
          <block address="0x7604"/>
          <call name="helper">
            <block address="0x9000"/>
          </call>
        </conflict>
      </iteration>
    </loop>
  </function>
</flowfacts>
"#,
        0x7600,
    );
    assert!(
        constrained < baseline,
        "an outside call group must complete the selected-iteration conflict: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert_eq!(facts.info().conflicts[0].iteration, Some(1));
}

#[test]
fn cross_function_unordered_presence_prunes_caller_paths() {
    let program = branch_caller_program();
    let baseline = analyze_baseline(&program);
    let (constrained, facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x1004"/>
      <call name="helper">
        <block address="0x2002"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        constrained < baseline,
        "caller presence and a matching callee group must be exclusive: \
             {constrained} < {baseline}"
    );
    let conflict = &facts.infeasible_paths()[0];
    assert!(conflict.applied);
    assert!(matches!(
        conflict.enforcement,
        InfeasibleEnforcement::CrossUnorderedPresence
    ));
    assert_eq!(conflict.scope, Some(InfeasibleScope::CrossFunction));
    assert_eq!(
        facts.info().conflicts[0].scope.as_deref(),
        Some("cross-function")
    );
    assert_eq!(facts.info().conflicts[0].mode.as_deref(), Some("automaton"));
    assert_eq!(facts.info().conflicts[0].iteration, None);

    let (after_call, after_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x1008"/>
      <call name="helper">
        <block address="0x2002"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        after_call < baseline,
        "the call continuation must join the caller presence set: \
             {after_call} < {baseline}"
    );
    assert!(after_facts.infeasible_paths()[0].applied);

    let (entry, entry_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conflict>
      <block address="0x1004"/>
      <call name="helper">
        <block address="0x2000"/>
      </call>
    </conflict>
  </function>
</flowfacts>
"#,
    );
    assert!(
        entry < baseline,
        "a callee entry block must count as group presence: {entry} < {baseline}"
    );
    assert!(entry_facts.infeasible_paths()[0].applied);
}

#[test]
fn computes_sound_bcet_and_respects_branch_facts() {
    let cfg = FunctionCfg::build(
        vec![
            block(0x7000, CfgTerminator::Branch, 2.0),
            block(0x7002, CfgTerminator::Jump, 3.0),
            block(0x7004, CfgTerminator::Jump, 12.0),
            block(0x7006, CfgTerminator::Return, 4.0),
        ],
        vec![
            edge(0x7000, 0x7002, CfgEdgeKind::Branch),
            edge(0x7000, 0x7004, CfgEdgeKind::Fallthrough),
            edge(0x7002, 0x7006, CfgEdgeKind::Jump),
            edge(0x7004, 0x7006, CfgEdgeKind::Jump),
        ],
        Some(0x7000),
    );
    let program = ProgramCfg::new(vec![function(0x7000, cfg)]);
    let mut unconstrained = program.clone();
    let _ = analyze_program(&mut unconstrained, &facts());
    let wcet = unconstrained.functions[0].wcet.as_ref().expect("WCET");
    assert_eq!(wcet.cycles, Some(18.0));
    assert_eq!(wcet.bcet_cycles, Some(9.0));

    let (_, disabled_short_facts) = analyze_with(
        &program,
        r#"
<flowfacts>
  <function name="main">
    <conditional address="0x7000">
      <case cond="1" executed="false"/>
    </conditional>
  </function>
</flowfacts>
"#,
    );
    let mut constrained = program;
    let _ = analyze_program(&mut constrained, &disabled_short_facts);
    let constrained_wcet = constrained.functions[0].wcet.as_ref().expect("WCET");
    assert_eq!(constrained_wcet.bcet_cycles, Some(18.0));
    assert_eq!(constrained_wcet.cycles, Some(18.0));
}
