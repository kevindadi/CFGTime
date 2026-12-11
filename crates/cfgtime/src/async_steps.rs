//! Rust `async fn` / Embassy `Future::poll` state-machine step decomposition.
//!
//! Identifies async task `::poll` entry functions, locates the state
//! discriminant load and dispatcher block, separates panic/re-poll guard arms
//! from active execution steps, recovers per-arm discriminant labels and
//! inter-step state transitions (including back-edges), and computes step
//! `[bcet, wcet]` cycle intervals via DAG bounds or bounded-subgraph IPET.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use capstone::RegId;
use cfgtime_schema::{Addr, BlockId, FunctionId};
use good_lp::{
    Expression, ProblemVariables, Solution, SolutionStatus, SolverModel, Variable, constraint,
};
use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::{EdgeRef, IntoEdgeReferences};

use crate::arch::{
    DecodedInsn, IndirectTarget, MemoryAccessKind, MemoryWriteSource, ValueSource,
    argument_register, normalize_register, x86_64_subreg_parent_and_width,
};
use crate::cfg::{
    CfgAsyncPollFunction, CfgAsyncPollInfo, CfgAsyncPollStep, CfgAsyncPollTransition, CfgEdgeKind,
    CfgFunction, CfgMemoryAccessKind, CfgRootKind, CfgTerminator, FunctionCfg, ProgramCfg,
};
use crate::cfg_graph::{self, CfgGraphAnalysis};
use crate::loader::{ArchKind, Image};
use crate::origin;
use crate::rules::normalize_crate_hashes;
use crate::value_ai::{is_preserved_across_call, sp_register, zero_register};

const MAX_STEP_IPET_VARS: usize = 50_000;
const MAX_SYM_CONSTS: usize = 8;

/// Decomposes async `::poll` state machines across `program`.
///
/// Returns `None` when no matching async `::poll` functions with multi-arm
/// state dispatchers are found.
#[must_use]
pub(crate) fn analyze_program(
    program: &ProgramCfg,
    image: &Image,
    decoded_by_function: &BTreeMap<u64, Vec<DecodedInsn>>,
) -> Option<CfgAsyncPollInfo> {
    let task_names: BTreeMap<FunctionId, String> = program
        .roots
        .iter()
        .filter(|root| root.kind == CfgRootKind::Task)
        .filter_map(|root| {
            root.name
                .as_ref()
                .map(|name| (root.function.clone(), name.clone()))
        })
        .collect();
    let functions_by_id: BTreeMap<&FunctionId, &CfgFunction> = program
        .functions
        .iter()
        .map(|func| (&func.id, func))
        .collect();

    let mut decomposed = Vec::new();
    let mut total_steps = 0_u32;
    let mut panic_arms_pruned = 0_u32;

    for func in &program.functions {
        if !is_async_poll_candidate(func, &task_names) || func.cfg.blocks_by_address.is_empty() {
            continue;
        }
        let decoded = decoded_by_function
            .get(&func.address)
            .map_or(&[][..], Vec::as_slice);
        let ctx = PollAnalyzeContext {
            program,
            functions_by_id: &functions_by_id,
            image,
            decoded,
        };
        let Some(entry_info) = analyze_poll_function(&ctx, func, task_names.get(&func.id).cloned())
        else {
            continue;
        };
        for step in &entry_info.steps {
            if step.is_panic_arm {
                panic_arms_pruned = panic_arms_pruned.saturating_add(1);
            } else {
                total_steps = total_steps.saturating_add(1);
            }
        }
        decomposed.push(entry_info);
    }

    if decomposed.is_empty() {
        return None;
    }

    let functions_analyzed = u32::try_from(decomposed.len()).unwrap_or(u32::MAX);
    Some(CfgAsyncPollInfo {
        model: "embassy-poll-discriminant-steps".to_owned(),
        functions_analyzed,
        total_steps,
        panic_arms_pruned,
        functions: decomposed,
        caveats: vec![
            "Async poll steps follow compiler discriminant branches or switch jump tables from the function entry prefix."
                .to_owned(),
            "Steps containing loops are bounded via subgraph IPET when flow-fact or default loop bounds are available; unbounded loops leave step `[bcet_cycles, wcet_cycles]` as `null`."
                .to_owned(),
            "Shared epilogue blocks reachable from multiple state arms are included in each arm's step cost."
                .to_owned(),
        ],
    })
}

struct PollAnalyzeContext<'a> {
    program: &'a ProgramCfg,
    functions_by_id: &'a BTreeMap<&'a FunctionId, &'a CfgFunction>,
    image: &'a Image,
    decoded: &'a [DecodedInsn],
}

fn is_async_poll_candidate(func: &CfgFunction, task_names: &BTreeMap<FunctionId, String>) -> bool {
    if task_names.contains_key(&func.id) {
        return true;
    }
    let normalized = normalize_crate_hashes(&func.primary_name);
    if normalized.ends_with("poll_exited") {
        return false;
    }
    if normalized.ends_with("::poll") {
        return true;
    }
    func.demangled_name.as_deref().is_some_and(|name| {
        let norm = normalize_crate_hashes(name);
        !norm.ends_with("poll_exited") && norm.ends_with("::poll")
    })
}

fn analyze_poll_function(
    ctx: &PollAnalyzeContext<'_>,
    func: &CfgFunction,
    task_name: Option<String>,
) -> Option<CfgAsyncPollFunction> {
    let cfg = &func.cfg;
    let entry = cfg.entry?;
    let (prefix_nodes, dispatch_node) = find_dispatch_block(cfg, entry)?;
    let insn_map = index_decoded_insns(ctx.decoded);
    let arm_entries = collect_arm_entries_with_paths(cfg, dispatch_node, ctx.image, ctx.decoded);
    if arm_entries.len() < 2 {
        return None;
    }

    let disc_loc =
        locate_discriminant_load(cfg, &prefix_nodes, dispatch_node, ctx.image.arch, &insn_map);
    let discriminant_offset = disc_loc
        .map(|loc| loc.disc_offset)
        .or_else(|| find_discriminant_offset(cfg, &prefix_nodes, dispatch_node));

    let arm_discriminants = recover_arm_discriminants(
        cfg,
        &prefix_nodes,
        dispatch_node,
        &arm_entries,
        disc_loc,
        ctx.image,
        ctx.decoded,
        &insn_map,
    );

    let graph_analysis = cfg_graph::analyze(cfg);
    let mut steps = Vec::with_capacity(arm_entries.len());
    for (idx, (arm_node, decision_path)) in arm_entries.iter().enumerate() {
        let arm_nodes = reachable_subgraph(cfg, *arm_node, dispatch_node);
        let is_panic_arm = classify_panic_arm(cfg, *arm_node, &arm_nodes, ctx.functions_by_id);
        let callees = collect_callees(cfg, &arm_nodes, ctx.functions_by_id);

        let mut step_nodes: BTreeSet<NodeIndex> = prefix_nodes.iter().copied().collect();
        step_nodes.extend(decision_path.iter().copied());
        step_nodes.extend(arm_nodes.iter().copied());

        let (has_cycle, bcet_cycles, wcet_cycles) =
            compute_step_bounds(ctx, func, &graph_analysis, entry, &step_nodes);

        let discriminant = arm_discriminants.get(arm_node).copied();
        let next_discriminants = if is_panic_arm {
            Vec::new()
        } else if let Some(disc_off) = discriminant_offset {
            recover_arm_next_discriminants(
                cfg,
                entry,
                *arm_node,
                &step_nodes,
                disc_off,
                ctx.image.arch,
                &insn_map,
            )
        } else {
            Vec::new()
        };

        let entry_block = &cfg.graph[*arm_node];
        steps.push(CfgAsyncPollStep {
            step_index: u32::try_from(idx).unwrap_or(u32::MAX),
            discriminant,
            entry_block: entry_block.id.clone(),
            entry_address: Addr::new(entry_block.address),
            is_panic_arm,
            blocks: u32::try_from(arm_nodes.len()).unwrap_or(u32::MAX),
            callees,
            next_discriminants,
            next_steps: Vec::new(),
            has_cycle,
            bcet_cycles,
            wcet_cycles,
        });
    }

    let transitions = link_step_transitions(&mut steps);

    Some(CfgAsyncPollFunction {
        function: func.id.clone(),
        name: normalize_crate_hashes(&func.primary_name),
        task_name,
        dispatch_block: cfg.graph[dispatch_node].id.clone(),
        discriminant_offset,
        steps,
        transitions,
    })
}

fn index_decoded_insns(decoded: &[DecodedInsn]) -> BTreeMap<u64, &DecodedInsn> {
    decoded.iter().map(|insn| (insn.address, insn)).collect()
}

fn find_dispatch_block(cfg: &FunctionCfg, entry: NodeIndex) -> Option<(Vec<NodeIndex>, NodeIndex)> {
    let mut prefix = Vec::new();
    let mut current = entry;
    let mut seen = BTreeSet::new();
    for _ in 0..4 {
        if !seen.insert(current) {
            return None;
        }
        let outgoing: Vec<_> = cfg
            .graph
            .edges_directed(current, Direction::Outgoing)
            .map(|edge| edge.target())
            .collect();
        if outgoing.len() >= 2 {
            return Some((prefix, current));
        }
        let [next] = outgoing.as_slice() else {
            return None;
        };
        prefix.push(current);
        current = *next;
    }
    None
}

#[allow(clippy::cast_possible_truncation)]
fn parse_riscv_reg_operand(operands: &str) -> Option<RegId> {
    use capstone::arch::riscv::RiscVReg;
    let tok = operands.split(',').next()?.trim().to_ascii_lowercase();
    let id = match tok.as_str() {
        "zero" | "x0" => RiscVReg::RISCV_REG_ZERO,
        "ra" | "x1" => RiscVReg::RISCV_REG_RA,
        "sp" | "x2" => RiscVReg::RISCV_REG_SP,
        "gp" | "x3" => RiscVReg::RISCV_REG_GP,
        "tp" | "x4" => RiscVReg::RISCV_REG_TP,
        "t0" | "x5" => RiscVReg::RISCV_REG_T0,
        "t1" | "x6" => RiscVReg::RISCV_REG_T1,
        "t2" | "x7" => RiscVReg::RISCV_REG_T2,
        "s0" | "fp" | "x8" => RiscVReg::RISCV_REG_S0,
        "s1" | "x9" => RiscVReg::RISCV_REG_S1,
        "a0" | "x10" => RiscVReg::RISCV_REG_A0,
        "a1" | "x11" => RiscVReg::RISCV_REG_A1,
        "a2" | "x12" => RiscVReg::RISCV_REG_A2,
        "a3" | "x13" => RiscVReg::RISCV_REG_A3,
        "a4" | "x14" => RiscVReg::RISCV_REG_A4,
        "a5" | "x15" => RiscVReg::RISCV_REG_A5,
        "a6" | "x16" => RiscVReg::RISCV_REG_A6,
        "a7" | "x17" => RiscVReg::RISCV_REG_A7,
        "s2" | "x18" => RiscVReg::RISCV_REG_S2,
        "s3" | "x19" => RiscVReg::RISCV_REG_S3,
        "s4" | "x20" => RiscVReg::RISCV_REG_S4,
        "s5" | "x21" => RiscVReg::RISCV_REG_S5,
        "s6" | "x22" => RiscVReg::RISCV_REG_S6,
        "s7" | "x23" => RiscVReg::RISCV_REG_S7,
        "s8" | "x24" => RiscVReg::RISCV_REG_S8,
        "s9" | "x25" => RiscVReg::RISCV_REG_S9,
        "s10" | "x26" => RiscVReg::RISCV_REG_S10,
        "s11" | "x27" => RiscVReg::RISCV_REG_S11,
        "t3" | "x28" => RiscVReg::RISCV_REG_T3,
        "t4" | "x29" => RiscVReg::RISCV_REG_T4,
        "t5" | "x30" => RiscVReg::RISCV_REG_T5,
        "t6" | "x31" => RiscVReg::RISCV_REG_T6,
        _ => return None,
    };
    Some(RegId(id as u16))
}

fn normalize_async_reg(arch: ArchKind, reg: RegId) -> RegId {
    if arch == ArchKind::X86_64
        && let Some((parent, _)) = x86_64_subreg_parent_and_width(reg)
    {
        return parent;
    }
    normalize_register(arch, reg)
}

#[allow(clippy::cast_possible_truncation)]
fn parse_aarch64_reg_operand(operands: &str) -> Option<RegId> {
    use capstone::arch::arm64::Arm64Reg;
    let tok = operands.split(',').next()?.trim().to_ascii_lowercase();
    let id = match tok.as_str() {
        "x0" | "w0" => Arm64Reg::ARM64_REG_X0,
        "x1" | "w1" => Arm64Reg::ARM64_REG_X1,
        "x2" | "w2" => Arm64Reg::ARM64_REG_X2,
        "x3" | "w3" => Arm64Reg::ARM64_REG_X3,
        "x4" | "w4" => Arm64Reg::ARM64_REG_X4,
        "x5" | "w5" => Arm64Reg::ARM64_REG_X5,
        "x6" | "w6" => Arm64Reg::ARM64_REG_X6,
        "x7" | "w7" => Arm64Reg::ARM64_REG_X7,
        "x8" | "w8" => Arm64Reg::ARM64_REG_X8,
        "x9" | "w9" => Arm64Reg::ARM64_REG_X9,
        "x10" | "w10" => Arm64Reg::ARM64_REG_X10,
        "x11" | "w11" => Arm64Reg::ARM64_REG_X11,
        "x12" | "w12" => Arm64Reg::ARM64_REG_X12,
        "x13" | "w13" => Arm64Reg::ARM64_REG_X13,
        "x14" | "w14" => Arm64Reg::ARM64_REG_X14,
        "x15" | "w15" => Arm64Reg::ARM64_REG_X15,
        "x16" | "w16" => Arm64Reg::ARM64_REG_X16,
        "x17" | "w17" => Arm64Reg::ARM64_REG_X17,
        "x18" | "w18" => Arm64Reg::ARM64_REG_X18,
        "x19" | "w19" => Arm64Reg::ARM64_REG_X19,
        "x20" | "w20" => Arm64Reg::ARM64_REG_X20,
        "x21" | "w21" => Arm64Reg::ARM64_REG_X21,
        "x22" | "w22" => Arm64Reg::ARM64_REG_X22,
        "x23" | "w23" => Arm64Reg::ARM64_REG_X23,
        "x24" | "w24" => Arm64Reg::ARM64_REG_X24,
        "x25" | "w25" => Arm64Reg::ARM64_REG_X25,
        "x26" | "w26" => Arm64Reg::ARM64_REG_X26,
        "x27" | "w27" => Arm64Reg::ARM64_REG_X27,
        "x28" | "w28" => Arm64Reg::ARM64_REG_X28,
        "x29" | "w29" | "fp" => Arm64Reg::ARM64_REG_X29,
        "x30" | "w30" | "lr" => Arm64Reg::ARM64_REG_X30,
        "xzr" | "wzr" => Arm64Reg::ARM64_REG_XZR,
        _ => return None,
    };
    Some(RegId(id as u16))
}

fn load_dest_register(arch: ArchKind, dec: &DecodedInsn) -> Option<RegId> {
    dec.value
        .map(|eff| normalize_async_reg(arch, eff.dest))
        .or_else(|| {
            dec.regs_write
                .first()
                .map(|r| normalize_async_reg(arch, *r))
        })
        .or_else(|| match arch {
            ArchKind::Riscv32 | ArchKind::Riscv64 => {
                parse_riscv_reg_operand(&dec.operands).map(|r| normalize_async_reg(arch, r))
            }
            ArchKind::Aarch64 => {
                parse_aarch64_reg_operand(&dec.operands).map(|r| normalize_async_reg(arch, r))
            }
            ArchKind::X86_64 => None,
        })
}

#[derive(Clone, Copy)]
struct DiscriminantLoad {
    disc_offset: i64,
    load_addr: u64,
    dest_reg: Option<RegId>,
}

fn locate_discriminant_load(
    cfg: &FunctionCfg,
    prefix: &[NodeIndex],
    dispatch: NodeIndex,
    arch: ArchKind,
    insn_map: &BTreeMap<u64, &DecodedInsn>,
) -> Option<DiscriminantLoad> {
    // First pass: trace `arg0` (`SelfPtr(0)`) forward through prefix/dispatch stack
    // spills & copies so `-O0` scratch reloads are resolved precisely.
    let mut state = SymState::seed_entry(arch);
    let mut nodes = Vec::with_capacity(prefix.len() + 1);
    nodes.extend_from_slice(prefix);
    nodes.push(dispatch);

    for &node in &nodes {
        let block = &cfg.graph[node];
        for cfg_insn in &block.instructions {
            let Some(&dec) = insn_map.get(&cfg_insn.address) else {
                continue;
            };
            for access in &dec.memory_accesses {
                if access.kind != MemoryAccessKind::Read || access.width > 4 {
                    continue;
                }
                if let Some(base) = access.base
                    && let SymVal::SelfPtr(off) = state.reg(arch, base)
                    && let Some(disc_off) = off.checked_add(access.disp)
                {
                    let dest_reg = load_dest_register(arch, dec);
                    return Some(DiscriminantLoad {
                        disc_offset: disc_off,
                        load_addr: dec.address,
                        dest_reg,
                    });
                }
            }
            step_sym_state(arch, dec, &mut state, None, &mut BTreeSet::new());
        }
    }

    // Second pass: fall back to heuristic scan for callee-saved / direct compare patterns.
    for node in nodes.into_iter().rev() {
        let block = &cfg.graph[node];
        for cfg_insn in block.instructions.iter().rev() {
            for access in &cfg_insn.memory_accesses {
                if access.kind != CfgMemoryAccessKind::Read || access.width > 4 {
                    continue;
                }
                let is_self_reg = access.base.as_deref().is_some_and(|base| {
                    matches!(
                        base.to_ascii_lowercase().as_str(),
                        "a0" | "s0" | "s1" | "x0" | "x19" | "x20" | "rdi" | "rbx" | "rcx"
                    )
                });
                if is_self_reg {
                    let dest_reg = insn_map
                        .get(&cfg_insn.address)
                        .and_then(|dec| load_dest_register(arch, dec));
                    return Some(DiscriminantLoad {
                        disc_offset: access.disp,
                        load_addr: cfg_insn.address,
                        dest_reg,
                    });
                }
            }
        }
    }
    None
}

fn find_discriminant_offset(
    cfg: &FunctionCfg,
    prefix: &[NodeIndex],
    dispatch: NodeIndex,
) -> Option<i64> {
    let mut candidates = Vec::with_capacity(prefix.len() + 1);
    candidates.extend_from_slice(prefix);
    candidates.push(dispatch);

    for node in candidates.into_iter().rev() {
        let block = &cfg.graph[node];
        for insn in block.instructions.iter().rev() {
            for access in &insn.memory_accesses {
                if access.kind != CfgMemoryAccessKind::Read || access.width > 4 {
                    continue;
                }
                let is_self_reg = access.base.as_deref().is_some_and(|base| {
                    matches!(
                        base.to_ascii_lowercase().as_str(),
                        "a0" | "s0" | "s1" | "x0" | "x19" | "x20" | "rdi" | "rbx" | "rcx"
                    )
                });
                if is_self_reg {
                    return Some(access.disp);
                }
            }
        }
    }
    None
}

fn resolve_block_jump_table(
    cfg: &FunctionCfg,
    node: NodeIndex,
    image: &Image,
    decoded: &[DecodedInsn],
) -> Option<(Option<RegId>, Vec<u64>)> {
    let block = &cfg.graph[node];
    if block.terminator != CfgTerminator::Jump || !block.calls.is_empty() || decoded.is_empty() {
        return None;
    }
    let last_addr = block.instructions.last()?.address;
    let dec = decoded.iter().find(|d| d.address == last_addr)?;
    let target = dec.indirect?;
    match target {
        IndirectTarget::IndexedMemory { index, .. } => {
            let targets = origin::resolve_jump_table(image, decoded, last_addr, target)?;
            Some((Some(normalize_async_reg(image.arch, index)), targets))
        }
        IndirectTarget::Register(reg) => {
            let targets = origin::resolve_offset_jump_table(image, decoded, last_addr, reg)
                .or_else(|| origin::resolve_riscv_jump_table(image, decoded, last_addr, reg))
                .or_else(|| {
                    origin::resolve_indexed_pointer_table(image, decoded, last_addr, reg)
                })?;
            Some((None, targets))
        }
        _ => None,
    }
}

fn is_decision_block(
    cfg: &FunctionCfg,
    node: NodeIndex,
    image: &Image,
    decoded: &[DecodedInsn],
) -> bool {
    let block = &cfg.graph[node];
    let outgoing_count = cfg.graph.edges_directed(node, Direction::Outgoing).count();
    if !block.calls.is_empty() || outgoing_count < 2 {
        return false;
    }
    if outgoing_count == 2
        && block.instructions.len() <= 6
        && matches!(
            block.terminator,
            CfgTerminator::Branch | CfgTerminator::Jump
        )
    {
        return true;
    }
    block.instructions.len() <= 12
        && block.terminator == CfgTerminator::Jump
        && resolve_block_jump_table(cfg, node, image, decoded).is_some()
}

fn collect_arm_entries_with_paths(
    cfg: &FunctionCfg,
    dispatch: NodeIndex,
    image: &Image,
    decoded: &[DecodedInsn],
) -> Vec<(NodeIndex, BTreeSet<NodeIndex>)> {
    let mut arms: BTreeMap<NodeIndex, BTreeSet<NodeIndex>> = BTreeMap::new();
    let mut visited_decisions = BTreeSet::new();
    let mut stack: Vec<(NodeIndex, usize, BTreeSet<NodeIndex>)> = Vec::new();

    visited_decisions.insert(dispatch);
    let mut root_path = BTreeSet::new();
    root_path.insert(dispatch);
    for edge in cfg.graph.edges_directed(dispatch, Direction::Outgoing) {
        stack.push((edge.target(), 0_usize, root_path.clone()));
    }

    while let Some((node, depth, path)) = stack.pop() {
        if depth < 8
            && is_decision_block(cfg, node, image, decoded)
            && visited_decisions.insert(node)
        {
            let mut next_path = path;
            next_path.insert(node);
            for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
                stack.push((edge.target(), depth + 1, next_path.clone()));
            }
        } else {
            arms.entry(node)
                .and_modify(|existing| existing.extend(path.iter().copied()))
                .or_insert(path);
        }
    }

    let mut ordered: Vec<(NodeIndex, BTreeSet<NodeIndex>)> = arms.into_iter().collect();
    ordered.sort_by_key(|(node, _)| cfg.graph[*node].address);
    ordered
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CmpTarget {
    /// Condition compares `(discriminant + offset)` on LHS with constant `imm` on RHS.
    DiscVsImm { offset: i64, imm: u64 },
    /// Condition compares constant `imm` on LHS with `(discriminant + offset)` on RHS.
    ImmVsDisc { imm: u64, offset: i64 },
}

#[derive(Clone, Default)]
struct DecisionEnv {
    reg_disc_offset: BTreeMap<u16, i64>,
    reg_const: BTreeMap<u16, u64>,
    reg_stack: BTreeMap<u16, i64>,
    stack_disc_offset: BTreeMap<i64, i64>,
    last_cmp: Option<CmpTarget>,
    excluded: BTreeSet<u64>,
    upper_bound: Option<u64>,
    pinned_disc: Option<u64>,
}

impl DecisionEnv {
    fn set_const(&mut self, arch: ArchKind, reg: RegId, val: u64) {
        let norm = normalize_async_reg(arch, reg).0;
        self.reg_const.insert(norm, val);
        self.reg_disc_offset.remove(&norm);
        self.reg_stack.remove(&norm);
    }

    fn set_disc(&mut self, arch: ArchKind, reg: RegId, offset: i64) {
        let norm = normalize_async_reg(arch, reg).0;
        self.reg_disc_offset.insert(norm, offset);
        self.reg_const.remove(&norm);
        self.reg_stack.remove(&norm);
    }

    fn clear_reg(&mut self, arch: ArchKind, reg: RegId) {
        let norm = normalize_async_reg(arch, reg).0;
        self.reg_disc_offset.remove(&norm);
        self.reg_const.remove(&norm);
        self.reg_stack.remove(&norm);
    }

    fn disc_of(&self, arch: ArchKind, reg: RegId) -> Option<i64> {
        self.reg_disc_offset
            .get(&normalize_async_reg(arch, reg).0)
            .copied()
    }

    fn const_of(&self, arch: ArchKind, reg: RegId) -> Option<u64> {
        self.reg_const
            .get(&normalize_async_reg(arch, reg).0)
            .copied()
    }
}

fn adjust_disc_value(imm: u64, offset: i64) -> Option<u64> {
    u64::try_from(i128::from(imm).checked_sub(i128::from(offset))?).ok()
}

fn parse_mem_cmp_imm(operands: &str) -> Option<u64> {
    let raw = operands.rsplit(',').next()?.trim().trim_start_matches('#');
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        raw.parse::<u64>().ok()
    }
}

fn step_decision_insn(
    arch: ArchKind,
    dec: &DecodedInsn,
    disc_loc: Option<DiscriminantLoad>,
    env: &mut DecisionEnv,
) {
    if let Some(loc) = disc_loc
        && dec.address == loc.load_addr
    {
        if let Some(dest) = loc.dest_reg {
            env.set_disc(arch, dest, 0);
        }
        return;
    }

    // Track stack spills / reloads for `-O0` decision chains.
    if let Some(write) = dec.memory_write
        && let Some(&sp_off) = env.reg_stack.get(&normalize_async_reg(arch, write.base).0)
        && let Some(slot) = sp_off.checked_add(write.disp)
    {
        if let MemoryWriteSource::Register(src) = write.source {
            if let Some(off) = env.disc_of(arch, src) {
                env.stack_disc_offset.insert(slot, off);
            } else {
                env.stack_disc_offset.remove(&slot);
            }
        } else {
            env.stack_disc_offset.remove(&slot);
        }
    }

    // Record pre-effect comparison for AArch64 `subs xd, xn, #imm`.
    let mut pre_cmp = None;
    if arch == ArchKind::Aarch64
        && dec.mnemonic == "subs"
        && let Some(eff) = dec.value
        && let ValueSource::AddImmediate { base, imm } = eff.source
        && imm <= 0
        && let Some(off) = env.disc_of(arch, base)
    {
        pre_cmp = Some(CmpTarget::DiscVsImm {
            offset: off,
            imm: imm.unsigned_abs(),
        });
    }

    if let Some(eff) = dec.value {
        apply_decision_value_effect(arch, eff, env);
    }

    if dec.value.is_none() && arch == ArchKind::X86_64 && dec.mnemonic.starts_with("xor") {
        let parts: Vec<&str> = dec.operands.split(',').map(str::trim).collect();
        let flags_id = capstone::arch::x86::X86Reg::X86_REG_EFLAGS;
        if parts.len() == 2
            && parts[0] == parts[1]
            && let Some(&dest) = dec.regs_write.iter().find(|r| u32::from(r.0) != flags_id)
        {
            env.set_const(arch, dest, 0);
        }
    }

    if let Some(cmp) = pre_cmp {
        env.last_cmp = Some(cmp);
    } else if let Some((reg, imm)) = dec.compare {
        env.last_cmp = env
            .disc_of(arch, reg)
            .map(|offset| CmpTarget::DiscVsImm { offset, imm });
    } else if let Some((lhs, rhs)) = dec.compare_registers {
        env.last_cmp = match (env.disc_of(arch, lhs), env.disc_of(arch, rhs)) {
            (Some(offset), None) => env
                .const_of(arch, rhs)
                .map(|imm| CmpTarget::DiscVsImm { offset, imm }),
            (None, Some(offset)) => env
                .const_of(arch, lhs)
                .map(|imm| CmpTarget::ImmVsDisc { imm, offset }),
            _ => None,
        };
    } else if arch == ArchKind::X86_64
        && dec.mnemonic.starts_with("cmp")
        && let Some(loc) = disc_loc
        && dec.memory_accesses.iter().any(|acc| {
            acc.kind == MemoryAccessKind::Read
                && acc.width <= 4
                && acc.disp == loc.disc_offset
                && acc.base.is_some()
        })
        && let Some(imm) = parse_mem_cmp_imm(&dec.operands)
    {
        env.last_cmp = Some(CmpTarget::DiscVsImm { offset: 0, imm });
    } else if dec.mnemonic.starts_with("sub") && arch == ArchKind::X86_64 {
        // x86 `sub reg, imm` in a decision chain may act like `cmp` against `imm`.
        if let Some(eff) = dec.value
            && let ValueSource::AddImmediate { imm, .. } = eff.source
            && imm <= 0
            && let Some(off) = env.disc_of(arch, eff.dest)
        {
            env.last_cmp = Some(CmpTarget::DiscVsImm {
                offset: off,
                imm: imm.unsigned_abs(),
            });
        }
    }
}

fn refine_branch_envs(
    arch: ArchKind,
    dec: &DecodedInsn,
    env: &DecisionEnv,
) -> (DecisionEnv, DecisionEnv) {
    let mut taken = env.clone();
    let mut fall = env.clone();
    let lower = dec.mnemonic.to_ascii_lowercase();
    let zero_reg = zero_register(arch).map(|r| normalize_async_reg(arch, r));

    if matches!(arch, ArchKind::Riscv32 | ArchKind::Riscv64) {
        let m = lower.strip_prefix("c.").unwrap_or(&lower);
        let cmp = match dec.branch_registers {
            Some((lhs, rhs)) => match (env.disc_of(arch, lhs), env.disc_of(arch, rhs)) {
                (Some(offset), None) => {
                    let rhs_imm = if Some(normalize_async_reg(arch, rhs)) == zero_reg {
                        Some(0)
                    } else {
                        env.const_of(arch, rhs)
                    };
                    rhs_imm.map(|imm| CmpTarget::DiscVsImm { offset, imm })
                }
                (None, Some(offset)) => {
                    let lhs_imm = if Some(normalize_async_reg(arch, lhs)) == zero_reg {
                        Some(0)
                    } else {
                        env.const_of(arch, lhs)
                    };
                    lhs_imm.map(|imm| CmpTarget::ImmVsDisc { imm, offset })
                }
                _ => None,
            },
            None => parse_riscv_reg_operand(&dec.operands)
                .or_else(|| dec.regs_read.first().copied())
                .and_then(|r| env.disc_of(arch, r))
                .map(|offset| CmpTarget::DiscVsImm { offset, imm: 0 }),
        };
        if let Some(cmp) = cmp {
            apply_cmp_refinement(m, cmp, &mut taken, &mut fall);
        }
        return (taken, fall);
    }

    if arch == ArchKind::Aarch64 && matches!(lower.as_str(), "cbz" | "cbnz") {
        if let Some(reg) =
            parse_aarch64_reg_operand(&dec.operands).or_else(|| dec.regs_read.first().copied())
            && let Some(offset) = env.disc_of(arch, reg)
        {
            let cmp = CmpTarget::DiscVsImm { offset, imm: 0 };
            let m = if lower == "cbz" { "eq" } else { "ne" };
            apply_cmp_refinement(m, cmp, &mut taken, &mut fall);
        }
        return (taken, fall);
    }

    if let Some(cmp) = env.last_cmp {
        let cond = lower.strip_prefix("b.").unwrap_or(lower.as_str());
        apply_cmp_refinement(cond, cmp, &mut taken, &mut fall);
    }
    (taken, fall)
}

fn tighten_upper(target: &mut Option<u64>, bound: u64) {
    *target = Some(target.map_or(bound, |cur| cur.min(bound)));
}

fn apply_cmp_refinement(
    cond: &str,
    cmp: CmpTarget,
    taken: &mut DecisionEnv,
    fall: &mut DecisionEnv,
) {
    let val = match cmp {
        CmpTarget::DiscVsImm { offset, imm } | CmpTarget::ImmVsDisc { imm, offset } => {
            adjust_disc_value(imm, offset)
        }
    };
    let is_disc_lhs = matches!(cmp, CmpTarget::DiscVsImm { .. });

    match cond {
        "beq" | "beqz" | "eq" | "je" | "jz" => {
            if let Some(v) = val {
                taken.pinned_disc = Some(v);
                fall.excluded.insert(v);
            }
        }
        "bne" | "bnez" | "ne" | "jne" | "jnz" => {
            if let Some(v) = val {
                taken.excluded.insert(v);
                fall.pinned_disc = Some(v);
            }
        }
        "hi" | "ja" | "jnbe" => {
            if is_disc_lhs && let Some(v) = val {
                tighten_upper(&mut fall.upper_bound, v);
            }
        }
        "ls" | "jbe" | "jna" => {
            if is_disc_lhs && let Some(v) = val {
                tighten_upper(&mut taken.upper_bound, v);
            }
        }
        "lo" | "cc" | "bltu" | "jb" | "jnae" | "jc" => {
            if is_disc_lhs {
                if let Some(v) = val.and_then(|v| v.checked_sub(1)) {
                    tighten_upper(&mut taken.upper_bound, v);
                }
            } else if let Some(v) = val {
                // e.g. `bltu limit, disc`: if fallthrough, `disc <= limit`
                tighten_upper(&mut fall.upper_bound, v);
            }
        }
        "hs" | "cs" | "bgeu" | "jae" | "jnb" | "jnc" => {
            if is_disc_lhs {
                if let Some(v) = val.and_then(|v| v.checked_sub(1)) {
                    tighten_upper(&mut fall.upper_bound, v);
                }
            } else if let Some(v) = val {
                // `bgeu limit, disc`: if taken, `disc <= limit`
                tighten_upper(&mut taken.upper_bound, v);
            }
        }
        _ => {}
    }
}

fn unique_remaining_discriminant(env: &DecisionEnv) -> Option<u64> {
    if let Some(d) = env.pinned_disc {
        return Some(d);
    }
    let ub = env.upper_bound?;
    if ub > 64 {
        return None;
    }
    let mut candidate = None;
    for v in 0..=ub {
        if !env.excluded.contains(&v) {
            if candidate.is_some() {
                return None;
            }
            candidate = Some(v);
        }
    }
    candidate
}

#[allow(clippy::too_many_arguments)]
fn recover_arm_discriminants(
    cfg: &FunctionCfg,
    prefix_nodes: &[NodeIndex],
    dispatch_node: NodeIndex,
    arm_entries: &[(NodeIndex, BTreeSet<NodeIndex>)],
    disc_loc: Option<DiscriminantLoad>,
    image: &Image,
    decoded: &[DecodedInsn],
    insn_map: &BTreeMap<u64, &DecodedInsn>,
) -> BTreeMap<NodeIndex, u64> {
    let arch = image.arch;
    let arm_set: BTreeSet<NodeIndex> = arm_entries.iter().map(|(n, _)| *n).collect();
    let decision_set: BTreeSet<NodeIndex> = arm_entries
        .iter()
        .flat_map(|(_, path)| path.iter().copied())
        .collect();

    let mut init_env = DecisionEnv::default();
    let sp_norm = normalize_async_reg(arch, sp_register(arch)).0;
    init_env.reg_stack.insert(sp_norm, 0);
    for &node in prefix_nodes {
        for cfg_insn in &cfg.graph[node].instructions {
            if let Some(&dec) = insn_map.get(&cfg_insn.address) {
                step_decision_insn(arch, dec, disc_loc, &mut init_env);
            }
        }
    }

    let mut resolved = BTreeMap::new();
    let mut queue = VecDeque::new();
    let mut seen_nodes = BTreeSet::new();
    queue.push_back((dispatch_node, init_env));

    while let Some((node, mut env)) = queue.pop_front() {
        if !seen_nodes.insert(node) {
            continue;
        }
        let block = &cfg.graph[node];
        for cfg_insn in &block.instructions {
            if let Some(&dec) = insn_map.get(&cfg_insn.address) {
                step_decision_insn(arch, dec, disc_loc, &mut env);
            }
        }

        if let Some((idx_reg, targets)) = resolve_block_jump_table(cfg, node, image, decoded) {
            let jt_offset = idx_reg.and_then(|reg| env.disc_of(arch, reg)).unwrap_or(0);
            for (slot, target_addr) in targets.into_iter().enumerate() {
                if let Some(&target_node) = cfg.blocks_by_address.get(&target_addr)
                    && arm_set.contains(&target_node)
                    && let Some(disc) = adjust_disc_value(slot as u64, jt_offset)
                {
                    resolved.entry(target_node).or_insert(disc);
                }
            }
            continue;
        }

        let last_dec = block
            .instructions
            .last()
            .and_then(|insn| insn_map.get(&insn.address).copied());
        let outgoing: Vec<_> = cfg
            .graph
            .edges_directed(node, Direction::Outgoing)
            .collect();
        if outgoing.len() == 2
            && let Some(dec) = last_dec
        {
            let (taken_env, fall_env) = refine_branch_envs(arch, dec, &env);
            for edge in outgoing {
                let target = edge.target();
                let next_env = match edge.weight().kind {
                    CfgEdgeKind::Branch => taken_env.clone(),
                    _ => fall_env.clone(),
                };
                if arm_set.contains(&target) {
                    if let Some(disc) = unique_remaining_discriminant(&next_env) {
                        resolved.entry(target).or_insert(disc);
                    }
                } else if decision_set.contains(&target) {
                    queue.push_back((target, next_env));
                }
            }
        } else {
            for edge in outgoing {
                let target = edge.target();
                if arm_set.contains(&target) {
                    if let Some(disc) = unique_remaining_discriminant(&env) {
                        resolved.entry(target).or_insert(disc);
                    }
                } else if decision_set.contains(&target) {
                    queue.push_back((target, env.clone()));
                }
            }
        }
    }

    resolved
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SymVal {
    Unknown,
    SelfPtr(i64),
    StackPtr(i64),
    Consts(BTreeSet<u64>),
}

impl SymVal {
    fn single_const(v: u64) -> Self {
        Self::Consts(BTreeSet::from([v]))
    }

    fn join(&self, other: &Self) -> Self {
        if self == other {
            return self.clone();
        }
        match (self, other) {
            (Self::Consts(a), Self::Consts(b)) => {
                let merged: BTreeSet<u64> = a.union(b).copied().collect();
                if merged.len() <= MAX_SYM_CONSTS {
                    Self::Consts(merged)
                } else {
                    Self::Unknown
                }
            }
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct SymState {
    regs: BTreeMap<u16, SymVal>,
    stack: BTreeMap<i64, SymVal>,
}

impl SymState {
    fn seed_entry(arch: ArchKind) -> Self {
        let mut state = Self::default();
        if let Some(arg0) = argument_register(arch, 0) {
            state.set_reg(arch, arg0, SymVal::SelfPtr(0));
        }
        state.set_reg(arch, sp_register(arch), SymVal::StackPtr(0));
        if let Some(zero) = zero_register(arch) {
            state.set_reg(arch, zero, SymVal::single_const(0));
        }
        state
    }

    fn reg(&self, arch: ArchKind, reg: RegId) -> SymVal {
        if zero_register(arch)
            .is_some_and(|zero| normalize_async_reg(arch, reg) == normalize_async_reg(arch, zero))
        {
            return SymVal::single_const(0);
        }
        let norm = normalize_async_reg(arch, reg).0;
        self.regs.get(&norm).cloned().unwrap_or(SymVal::Unknown)
    }

    fn set_reg(&mut self, arch: ArchKind, reg: RegId, val: SymVal) {
        if zero_register(arch)
            .is_some_and(|zero| normalize_async_reg(arch, reg) == normalize_async_reg(arch, zero))
        {
            return;
        }
        let norm = normalize_async_reg(arch, reg).0;
        if val == SymVal::Unknown {
            self.regs.remove(&norm);
        } else {
            self.regs.insert(norm, val);
        }
    }

    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let all_regs: BTreeSet<u16> = self.regs.keys().chain(other.regs.keys()).copied().collect();
        for r in all_regs {
            let cur = self.regs.get(&r).cloned().unwrap_or(SymVal::Unknown);
            let inc = other.regs.get(&r).cloned().unwrap_or(SymVal::Unknown);
            let joined = cur.join(&inc);
            if joined != cur {
                changed = true;
                if joined == SymVal::Unknown {
                    self.regs.remove(&r);
                } else {
                    self.regs.insert(r, joined);
                }
            }
        }
        let all_slots: BTreeSet<i64> = self
            .stack
            .keys()
            .chain(other.stack.keys())
            .copied()
            .collect();
        for s in all_slots {
            let cur = self.stack.get(&s).cloned().unwrap_or(SymVal::Unknown);
            let inc = other.stack.get(&s).cloned().unwrap_or(SymVal::Unknown);
            let joined = cur.join(&inc);
            if joined != cur {
                changed = true;
                if joined == SymVal::Unknown {
                    self.stack.remove(&s);
                } else {
                    self.stack.insert(s, joined);
                }
            }
        }
        changed
    }
}

fn apply_decision_value_effect(
    arch: ArchKind,
    eff: crate::arch::ValueEffect,
    env: &mut DecisionEnv,
) {
    match eff.source {
        ValueSource::Immediate(val) => env.set_const(arch, eff.dest, val),
        ValueSource::Copy(src) => {
            if let Some(off) = env.disc_of(arch, src) {
                env.set_disc(arch, eff.dest, off);
            } else if let Some(val) = env.const_of(arch, src) {
                env.set_const(arch, eff.dest, val);
            } else if let Some(&sp_off) = env.reg_stack.get(&normalize_async_reg(arch, src).0) {
                let norm = normalize_async_reg(arch, eff.dest).0;
                env.clear_reg(arch, eff.dest);
                env.reg_stack.insert(norm, sp_off);
            } else {
                env.clear_reg(arch, eff.dest);
            }
        }
        ValueSource::AddImmediate { base, imm } => {
            if let Some(off) = env.disc_of(arch, base)
                && let Some(next_off) = off.checked_add(imm)
            {
                env.set_disc(arch, eff.dest, next_off);
            } else if let Some(val) = env.const_of(arch, base) {
                env.set_const(arch, eff.dest, val.wrapping_add_signed(imm));
            } else if let Some(&sp_off) = env.reg_stack.get(&normalize_async_reg(arch, base).0)
                && let Some(next_sp) = sp_off.checked_add(imm)
            {
                let norm = normalize_async_reg(arch, eff.dest).0;
                env.clear_reg(arch, eff.dest);
                env.reg_stack.insert(norm, next_sp);
            } else {
                env.clear_reg(arch, eff.dest);
            }
        }
        ValueSource::AndImmediate { base, imm } if matches!(imm, 0xff | 0xffff | 0xffff_ffff) => {
            if let Some(off) = env.disc_of(arch, base) {
                env.set_disc(arch, eff.dest, off);
            } else if let Some(val) = env.const_of(arch, base) {
                env.set_const(arch, eff.dest, val & imm);
            } else {
                env.clear_reg(arch, eff.dest);
            }
        }
        ValueSource::BitfieldExtract {
            base,
            lsb: 0,
            width,
            signed: false,
        } if width >= 8 => {
            if let Some(off) = env.disc_of(arch, base) {
                env.set_disc(arch, eff.dest, off);
            } else {
                env.clear_reg(arch, eff.dest);
            }
        }
        ValueSource::LoadFromRegister { base, disp } => {
            if let Some(&sp_off) = env.reg_stack.get(&normalize_async_reg(arch, base).0)
                && let Some(slot) = sp_off.checked_add(disp)
                && let Some(&off) = env.stack_disc_offset.get(&slot)
            {
                env.set_disc(arch, eff.dest, off);
            } else {
                env.clear_reg(arch, eff.dest);
            }
        }
        _ => env.clear_reg(arch, eff.dest),
    }
}

fn step_sym_state(
    arch: ArchKind,
    dec: &DecodedInsn,
    state: &mut SymState,
    record_disc_offset: Option<i64>,
    written_discs: &mut BTreeSet<u64>,
) {
    if dec.is_call {
        state
            .regs
            .retain(|&raw, _| is_preserved_across_call(arch, RegId(raw)));
        if let Some(zero) = zero_register(arch) {
            state.set_reg(arch, zero, SymVal::single_const(0));
        }
        return;
    }

    // Track stack push/pop and AArch64 pre/post SP writebacks minimally.
    if arch == ArchKind::X86_64 && dec.mnemonic.starts_with("push") {
        if let SymVal::StackPtr(off) = state.reg(arch, sp_register(arch)) {
            state.set_reg(arch, sp_register(arch), SymVal::StackPtr(off - 8));
        }
        return;
    }
    if arch == ArchKind::X86_64 && dec.mnemonic.starts_with("pop") {
        let sp_norm = normalize_async_reg(arch, sp_register(arch));
        for &written in &dec.regs_write {
            if normalize_async_reg(arch, written) != sp_norm {
                state.set_reg(arch, written, SymVal::Unknown);
            }
        }
        if let SymVal::StackPtr(off) = state.reg(arch, sp_register(arch)) {
            state.set_reg(arch, sp_register(arch), SymVal::StackPtr(off + 8));
        }
        return;
    }

    let mut post_sp = None;
    let mut pre_sp_done = false;
    if arch == ArchKind::Aarch64
        && let Some((imm, pre_index)) =
            crate::value_ai::parse_aarch64_sp_writeback(&dec.mnemonic, &dec.operands)
    {
        let next = match state.reg(arch, sp_register(arch)) {
            SymVal::StackPtr(off) => SymVal::StackPtr(off.saturating_add(imm)),
            _ => SymVal::Unknown,
        };
        if pre_index {
            state.set_reg(arch, sp_register(arch), next);
            pre_sp_done = true;
        } else {
            post_sp = Some(next);
        }
    }

    let mut eff_dest = None;
    if let Some(eff) = dec.value {
        let val = match eff.source {
            ValueSource::Immediate(v) | ValueSource::Address(v) => SymVal::single_const(v),
            ValueSource::Copy(src) => state.reg(arch, src),
            ValueSource::AddImmediate { base, imm } => match state.reg(arch, base) {
                SymVal::SelfPtr(off) => SymVal::SelfPtr(off.saturating_add(imm)),
                SymVal::StackPtr(off) => SymVal::StackPtr(off.saturating_add(imm)),
                SymVal::Consts(vals) => SymVal::Consts(
                    vals.into_iter()
                        .map(|v| v.wrapping_add_signed(imm))
                        .collect(),
                ),
                SymVal::Unknown => SymVal::Unknown,
            },
            ValueSource::LoadFromRegister { base, disp } => match state.reg(arch, base) {
                SymVal::StackPtr(off) => off
                    .checked_add(disp)
                    .and_then(|slot| state.stack.get(&slot).cloned())
                    .unwrap_or(SymVal::Unknown),
                _ => SymVal::Unknown,
            },
            _ => SymVal::Unknown,
        };
        eff_dest = Some(normalize_async_reg(arch, eff.dest));
        state.set_reg(arch, eff.dest, val);
    }

    if dec.value.is_none() && arch == ArchKind::X86_64 && dec.mnemonic.starts_with("xor") {
        let parts: Vec<&str> = dec.operands.split(',').map(str::trim).collect();
        let flags_id = capstone::arch::x86::X86Reg::X86_REG_EFLAGS;
        if parts.len() == 2
            && parts[0] == parts[1]
            && let Some(&dest) = dec.regs_write.iter().find(|r| u32::from(r.0) != flags_id)
        {
            eff_dest = Some(normalize_async_reg(arch, dest));
            state.set_reg(arch, dest, SymVal::single_const(0));
        }
    }

    record_sym_memory_write(arch, dec, state, record_disc_offset, written_discs);

    if let Some(next_sp) = post_sp {
        state.set_reg(arch, sp_register(arch), next_sp);
        pre_sp_done = true;
    }

    let sp_norm = normalize_async_reg(arch, sp_register(arch));
    for &written in &dec.regs_write {
        let norm = normalize_async_reg(arch, written);
        if Some(norm) == eff_dest || (pre_sp_done && norm == sp_norm) {
            continue;
        }
        state.set_reg(arch, norm, SymVal::Unknown);
    }
}

fn record_sym_memory_write(
    arch: ArchKind,
    dec: &DecodedInsn,
    state: &mut SymState,
    record_disc_offset: Option<i64>,
    written_discs: &mut BTreeSet<u64>,
) {
    if let Some(write) = dec.memory_write {
        let stored = match write.source {
            MemoryWriteSource::Register(src) => state.reg(arch, src),
            MemoryWriteSource::Immediate(v) => SymVal::single_const(v),
        };
        match state.reg(arch, write.base) {
            SymVal::StackPtr(off) => {
                if let Some(slot) = off.checked_add(write.disp) {
                    if stored == SymVal::Unknown {
                        state.stack.remove(&slot);
                    } else {
                        state.stack.insert(slot, stored);
                    }
                }
            }
            SymVal::SelfPtr(off) => {
                let narrow_write = dec
                    .memory_accesses
                    .iter()
                    .all(|acc| acc.kind != MemoryAccessKind::Write || acc.width <= 4);
                if let Some(target_disc_off) = record_disc_offset
                    && narrow_write
                    && off.checked_add(write.disp) == Some(target_disc_off)
                    && let SymVal::Consts(vals) = stored
                {
                    written_discs.extend(vals);
                }
            }
            _ => {}
        }
    } else if let Some(target_disc_off) = record_disc_offset {
        // Fallback when `memory_write` is unset (e.g. direct immediate store on x86).
        for acc in &dec.memory_accesses {
            if acc.kind == MemoryAccessKind::Write
                && acc.width <= 4
                && let Some(base) = acc.base
                && let SymVal::SelfPtr(off) = state.reg(arch, base)
                && off.checked_add(acc.disp) == Some(target_disc_off)
                && let Some(imm) = parse_mem_cmp_imm(&dec.operands)
            {
                written_discs.insert(imm);
            }
        }
    }
}

fn recover_arm_next_discriminants(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    arm_node: NodeIndex,
    step_nodes: &BTreeSet<NodeIndex>,
    disc_offset: i64,
    arch: ArchKind,
    insn_map: &BTreeMap<u64, &DecodedInsn>,
) -> Vec<u64> {
    let mut in_states: BTreeMap<NodeIndex, SymState> = BTreeMap::new();
    let mut queue = VecDeque::new();
    let mut visit_counts: BTreeMap<NodeIndex, u32> = BTreeMap::new();
    let mut arm_reachable_from_arm: BTreeSet<NodeIndex> = BTreeSet::new();
    arm_reachable_from_arm.insert(arm_node);
    let mut q_arm = VecDeque::from([arm_node]);
    while let Some(n) = q_arm.pop_front() {
        for edge in cfg.graph.edges_directed(n, Direction::Outgoing) {
            let t = edge.target();
            if step_nodes.contains(&t) && arm_reachable_from_arm.insert(t) {
                q_arm.push_back(t);
            }
        }
    }

    in_states.insert(entry, SymState::seed_entry(arch));
    queue.push_back(entry);

    let mut written_discs = BTreeSet::new();
    while let Some(node) = queue.pop_front() {
        let count = visit_counts.entry(node).or_insert(0);
        if *count >= 4 {
            continue;
        }
        *count += 1;

        let mut state = in_states[&node].clone();
        let record_offset = arm_reachable_from_arm
            .contains(&node)
            .then_some(disc_offset);
        for cfg_insn in &cfg.graph[node].instructions {
            if let Some(&dec) = insn_map.get(&cfg_insn.address) {
                step_sym_state(arch, dec, &mut state, record_offset, &mut written_discs);
            }
        }

        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            let target = edge.target();
            if !step_nodes.contains(&target) {
                continue;
            }
            let changed = if let Some(existing) = in_states.get_mut(&target) {
                existing.join_from(&state)
            } else {
                in_states.insert(target, state.clone());
                true
            };
            if changed {
                queue.push_back(target);
            }
        }
    }

    written_discs.into_iter().collect()
}

fn link_step_transitions(steps: &mut [CfgAsyncPollStep]) -> Vec<CfgAsyncPollTransition> {
    let mut disc_to_step: BTreeMap<u64, u32> = BTreeMap::new();
    for step in steps.iter() {
        if !step.is_panic_arm
            && let Some(disc) = step.discriminant
        {
            disc_to_step.entry(disc).or_insert(step.step_index);
        }
    }

    let mut adj: BTreeMap<u32, Vec<(u32, Option<u64>)>> = BTreeMap::new();
    let mut active_indices = Vec::new();
    for step in steps.iter_mut() {
        if step.is_panic_arm {
            continue;
        }
        active_indices.push(step.step_index);
        let mut target_steps = BTreeSet::new();
        for &next_disc in &step.next_discriminants {
            if let Some(&target_step) = disc_to_step.get(&next_disc) {
                target_steps.insert(target_step);
                adj.entry(step.step_index)
                    .or_default()
                    .push((target_step, Some(next_disc)));
            }
        }
        step.next_steps = target_steps.into_iter().collect();
    }

    // Order DFS starting at discriminant 0 (initial future state) so back-edges
    // are deterministic and respect logical state progression.
    let mut dfs_roots = Vec::new();
    if let Some(&start) = disc_to_step.get(&0) {
        dfs_roots.push(start);
    }
    for &idx in &active_indices {
        if !dfs_roots.contains(&idx) {
            dfs_roots.push(idx);
        }
    }

    let mut visited = BTreeSet::new();
    let mut on_stack = BTreeSet::new();
    let mut back_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    for root in dfs_roots {
        if !visited.contains(&root) {
            dfs_mark_back_edges(root, &adj, &mut visited, &mut on_stack, &mut back_edges);
        }
    }

    let mut transitions = Vec::new();
    let mut seen_pairs = BTreeSet::new();
    for &from_step in &active_indices {
        if let Some(targets) = adj.get(&from_step) {
            for &(to_step, to_disc) in targets {
                if !seen_pairs.insert((from_step, to_step, to_disc)) {
                    continue;
                }
                transitions.push(CfgAsyncPollTransition {
                    from_step,
                    to_step,
                    to_discriminant: to_disc,
                    is_back_edge: back_edges.contains(&(from_step, to_step)),
                });
            }
        }
    }
    transitions
}

fn dfs_mark_back_edges(
    node: u32,
    adj: &BTreeMap<u32, Vec<(u32, Option<u64>)>>,
    visited: &mut BTreeSet<u32>,
    on_stack: &mut BTreeSet<u32>,
    back_edges: &mut BTreeSet<(u32, u32)>,
) {
    visited.insert(node);
    on_stack.insert(node);
    if let Some(targets) = adj.get(&node) {
        for &(next, _) in targets {
            if on_stack.contains(&next) {
                back_edges.insert((node, next));
            } else if !visited.contains(&next) {
                dfs_mark_back_edges(next, adj, visited, on_stack, back_edges);
            }
        }
    }
    on_stack.remove(&node);
}

fn reachable_subgraph(
    cfg: &FunctionCfg,
    start: NodeIndex,
    dispatch: NodeIndex,
) -> BTreeSet<NodeIndex> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(start);
    queue.push_back(start);
    while let Some(node) = queue.pop_front() {
        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            let target = edge.target();
            if target != dispatch && visited.insert(target) {
                queue.push_back(target);
            }
        }
    }
    visited
}

fn is_panic_symbol(name: &str) -> bool {
    let norm = normalize_crate_hashes(name);
    norm.contains("core::panicking::")
        || norm.contains("rust_begin_unwind")
        || norm.contains("panic_const_async_fn_resumed")
}

fn classify_panic_arm(
    cfg: &FunctionCfg,
    arm_entry: NodeIndex,
    arm_nodes: &BTreeSet<NodeIndex>,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> bool {
    let entry_block = &cfg.graph[arm_entry];
    let entry_panics = entry_block.calls.iter().any(|call| {
        call.noreturn
            && call
                .target_function
                .as_ref()
                .and_then(|id| functions_by_id.get(id))
                .is_some_and(|func| is_panic_symbol(&func.primary_name))
    });
    if entry_panics {
        return true;
    }

    let mut exit_count = 0_usize;
    let mut all_exits_noreturn = true;
    for &node in arm_nodes {
        let has_internal_out = cfg
            .graph
            .edges_directed(node, Direction::Outgoing)
            .any(|edge| arm_nodes.contains(&edge.target()));
        if !has_internal_out {
            exit_count += 1;
            if cfg.graph[node].terminator != CfgTerminator::NoreturnCall {
                all_exits_noreturn = false;
            }
        }
    }
    exit_count > 0 && all_exits_noreturn
}

fn collect_callees(
    cfg: &FunctionCfg,
    arm_nodes: &BTreeSet<NodeIndex>,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut callees = Vec::new();
    for &node in arm_nodes {
        for call in &cfg.graph[node].calls {
            let mut ids = Vec::new();
            if let Some(id) = &call.target_function {
                ids.push(id);
            }
            for cand in &call.candidates {
                if let Some(id) = &cand.target_function {
                    ids.push(id);
                }
            }
            for id in ids {
                if let Some(func) = functions_by_id.get(id) {
                    let norm = normalize_crate_hashes(&func.primary_name);
                    if seen.insert(norm.clone()) {
                        callees.push(norm);
                    }
                }
            }
        }
    }
    callees
}

fn block_step_cost(
    block: &crate::cfg::CfgBlock,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> Option<(f64, f64)> {
    let cycles = block.cycles?;
    let mut lo = cycles.min.max(0.0);
    let mut hi = cycles.max.max(lo);
    for call in &block.calls {
        let Some(target_id) = &call.target_function else {
            continue;
        };
        let Some(callee) = functions_by_id.get(target_id) else {
            continue;
        };
        if let Some(wcet) = &callee.wcet
            && let (Some(c_lo), Some(c_hi)) = (wcet.bcet_cycles, wcet.cycles)
        {
            lo += c_lo.max(0.0);
            hi += c_hi.max(0.0);
        }
    }
    Some((lo, hi))
}

fn compute_step_bounds(
    ctx: &PollAnalyzeContext<'_>,
    func: &CfgFunction,
    graph_analysis: &CfgGraphAnalysis,
    entry: NodeIndex,
    step_nodes: &BTreeSet<NodeIndex>,
) -> (bool, Option<f64>, Option<f64>) {
    if let Some((lo, hi)) =
        compute_dag_step_bounds(&func.cfg, entry, step_nodes, ctx.functions_by_id)
    {
        return (false, Some(lo), Some(hi));
    }
    if has_cycle_in_subgraph(&func.cfg, step_nodes) {
        let (lo, hi) = compute_ipet_step_bounds(
            ctx.program,
            func,
            graph_analysis,
            entry,
            step_nodes,
            ctx.functions_by_id,
        );
        return (true, lo, hi);
    }
    (false, None, None)
}

fn has_cycle_in_subgraph(cfg: &FunctionCfg, nodes: &BTreeSet<NodeIndex>) -> bool {
    let mut indegree: BTreeMap<NodeIndex, usize> = nodes.iter().map(|&n| (n, 0)).collect();
    let mut succs: BTreeMap<NodeIndex, Vec<NodeIndex>> = BTreeMap::new();
    for &node in nodes {
        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            let t = edge.target();
            if nodes.contains(&t) {
                succs.entry(node).or_default().push(t);
                *indegree.entry(t).or_insert(0) += 1;
            }
        }
    }
    let mut ready: VecDeque<NodeIndex> = indegree
        .iter()
        .filter_map(|(&n, &d)| (d == 0).then_some(n))
        .collect();
    let mut visited = 0_usize;
    while let Some(node) = ready.pop_front() {
        visited += 1;
        if let Some(targets) = succs.get(&node) {
            for &t in targets {
                if let Some(deg) = indegree.get_mut(&t) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.push_back(t);
                    }
                }
            }
        }
    }
    visited != nodes.len()
}

fn compute_dag_step_bounds(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    step_nodes: &BTreeSet<NodeIndex>,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> Option<(f64, f64)> {
    if !step_nodes.contains(&entry) {
        return None;
    }

    let mut indegree: BTreeMap<NodeIndex, usize> =
        step_nodes.iter().map(|&n| (n, 0_usize)).collect();
    let mut succs: BTreeMap<NodeIndex, Vec<NodeIndex>> = BTreeMap::new();
    for &node in step_nodes {
        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            let target = edge.target();
            if step_nodes.contains(&target) {
                succs.entry(node).or_default().push(target);
                *indegree.entry(target).or_insert(0) += 1;
            }
        }
    }

    let mut ready = VecDeque::new();
    for (&node, &deg) in &indegree {
        if deg == 0 {
            ready.push_back(node);
        }
    }

    let mut order = Vec::with_capacity(step_nodes.len());
    while let Some(node) = ready.pop_front() {
        order.push(node);
        if let Some(targets) = succs.get(&node) {
            for &target in targets {
                if let Some(deg) = indegree.get_mut(&target) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.push_back(target);
                    }
                }
            }
        }
    }

    if order.len() != step_nodes.len() {
        return None;
    }

    let mut min_to: BTreeMap<NodeIndex, f64> = BTreeMap::new();
    let mut max_to: BTreeMap<NodeIndex, f64> = BTreeMap::new();
    let (e_min, e_max) = block_step_cost(&cfg.graph[entry], functions_by_id)?;
    min_to.insert(entry, e_min);
    max_to.insert(entry, e_max);

    let mut best_exit_min = None::<f64>;
    let mut best_exit_max = None::<f64>;

    for node in order {
        let Some(&cur_min) = min_to.get(&node) else {
            continue;
        };
        let Some(&cur_max) = max_to.get(&node) else {
            continue;
        };
        let outgoing = succs.get(&node).map_or(&[][..], Vec::as_slice);
        if outgoing.is_empty() {
            best_exit_min = Some(best_exit_min.map_or(cur_min, |v| v.min(cur_min)));
            best_exit_max = Some(best_exit_max.map_or(cur_max, |v| v.max(cur_max)));
            continue;
        }
        for &target in outgoing {
            let (t_min, t_max) = block_step_cost(&cfg.graph[target], functions_by_id)?;
            let cand_min = cur_min + t_min;
            let cand_max = cur_max + t_max;
            min_to
                .entry(target)
                .and_modify(|v| *v = v.min(cand_min))
                .or_insert(cand_min);
            max_to
                .entry(target)
                .and_modify(|v| *v = v.max(cand_max))
                .or_insert(cand_max);
        }
    }

    Some((best_exit_min?, best_exit_max?))
}

#[allow(clippy::too_many_lines)]
fn compute_ipet_step_bounds(
    program: &ProgramCfg,
    func: &CfgFunction,
    graph_analysis: &CfgGraphAnalysis,
    entry: NodeIndex,
    step_nodes: &BTreeSet<NodeIndex>,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> (Option<f64>, Option<f64>) {
    let cfg = &func.cfg;
    if !step_nodes.contains(&entry) {
        return (None, None);
    }

    let mut weights = BTreeMap::new();
    for &node in step_nodes {
        let Some((lo, hi)) = block_step_cost(&cfg.graph[node], functions_by_id) else {
            return (None, None);
        };
        weights.insert(node, (lo, hi));
    }

    let all_exits: BTreeSet<NodeIndex> = step_nodes
        .iter()
        .copied()
        .filter(|&node| {
            cfg.graph
                .edges_directed(node, Direction::Outgoing)
                .all(|edge| !step_nodes.contains(&edge.target()))
        })
        .collect();
    if all_exits.is_empty() {
        return (None, None);
    }
    let normal_exits: BTreeSet<NodeIndex> = all_exits
        .iter()
        .copied()
        .filter(|&n| cfg.graph[n].terminator != CfgTerminator::NoreturnCall)
        .collect();
    let exit_nodes = if normal_exits.is_empty() {
        all_exits
    } else {
        normal_exits
    };

    let mut vars = ProblemVariables::new();
    let mut block_vars: BTreeMap<NodeIndex, Variable> = BTreeMap::new();
    for &node in step_nodes {
        block_vars.insert(node, vars.add(good_lp::variable().integer().min(0.0)));
    }
    let mut edge_vars: BTreeMap<petgraph::stable_graph::EdgeIndex, Variable> = BTreeMap::new();
    for edge in cfg.graph.edge_references() {
        if step_nodes.contains(&edge.source())
            && step_nodes.contains(&edge.target())
            && !exit_nodes.contains(&edge.source())
        {
            edge_vars.insert(edge.id(), vars.add(good_lp::variable().integer().min(0.0)));
        }
    }
    if block_vars.len().saturating_add(edge_vars.len()) > MAX_STEP_IPET_VARS {
        return (None, None);
    }

    let mut exit_vars: BTreeMap<NodeIndex, Variable> = BTreeMap::new();
    for &exit in &exit_nodes {
        exit_vars.insert(exit, vars.add(good_lp::variable().integer().min(0.0)));
    }

    let mut constraints = Vec::new();
    let mut total_exit = Expression::from(0.0);
    for &var in exit_vars.values() {
        total_exit += var;
    }
    constraints.push(constraint::eq(total_exit, 1.0));

    for (&node, &var) in &block_vars {
        let mut incoming = Expression::from(if node == entry { 1.0 } else { 0.0 });
        for edge in cfg.graph.edges_directed(node, Direction::Incoming) {
            if let Some(&e_var) = edge_vars.get(&edge.id()) {
                incoming += e_var;
            }
        }
        constraints.push(constraint::eq(Expression::from(var) - incoming, 0.0));

        let mut outgoing = Expression::from(0.0);
        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            if let Some(&e_var) = edge_vars.get(&edge.id()) {
                outgoing += e_var;
            }
        }
        if let Some(&e_var) = exit_vars.get(&node) {
            outgoing += e_var;
        }
        constraints.push(constraint::eq(Expression::from(var) - outgoing, 0.0));
    }

    let flow_facts = extract_step_flow_facts(program, func);
    let default_loop_bound = program.wcet.as_ref().and_then(|w| w.default_loop_bound);

    let node_by_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|&n| (cfg.graph[n].id.clone(), n))
        .collect();

    for loop_ in &graph_analysis.loops {
        let Some(&header) = node_by_id.get(&loop_.header) else {
            continue;
        };
        if !step_nodes.contains(&header) || !block_vars.contains_key(&header) {
            continue;
        }
        let header_addr = cfg.graph[header].address;
        let Some(bound) = flow_facts
            .loop_bounds
            .get(&header_addr)
            .copied()
            .or(default_loop_bound)
        else {
            return (None, None);
        };
        let loop_set: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
        let mut entry_flow = Expression::from(if header == entry { 1.0 } else { 0.0 });
        for edge in cfg.graph.edges_directed(header, Direction::Incoming) {
            if !loop_set.contains(&cfg.graph[edge.source()].id)
                && let Some(&e_var) = edge_vars.get(&edge.id())
            {
                entry_flow += e_var;
            }
        }
        let header_var = block_vars[&header];
        constraints.push(constraint::leq(
            Expression::from(header_var) - entry_flow.clone() * f64::from(bound),
            0.0,
        ));
        if let Some(&min_bound) = flow_facts.loop_min_bounds.get(&header_addr)
            && min_bound > 0
            && loop_set
                .iter()
                .all(|b_id| node_by_id.get(b_id).is_some_and(|n| step_nodes.contains(n)))
        {
            constraints.push(constraint::geq(
                Expression::from(header_var) - entry_flow * f64::from(min_bound),
                0.0,
            ));
        }
    }

    for edge in cfg.graph.edge_references() {
        let Some(&e_var) = edge_vars.get(&edge.id()) else {
            continue;
        };
        let is_taken = edge.weight().kind == CfgEdgeKind::Branch;
        if flow_facts
            .dead_edges
            .contains(&(edge.weight().site, is_taken))
        {
            constraints.push(constraint::eq(Expression::from(e_var), 0.0));
        }
    }

    let mut min_obj = Expression::from(0.0);
    let mut max_obj = Expression::from(0.0);
    for (&node, &var) in &block_vars {
        let (w_min, w_max) = weights[&node];
        if w_min > 0.0 {
            min_obj += var * w_min;
        }
        if w_max > 0.0 {
            max_obj += var * w_max;
        }
    }

    let Ok(max_sol) = vars
        .clone()
        .maximise(max_obj.clone())
        .using(good_lp::microlp)
        .with_all(constraints.clone())
        .solve()
    else {
        return (None, None);
    };
    if !matches!(max_sol.status(), SolutionStatus::Optimal) {
        return (None, None);
    }
    let wcet = max_sol.eval(&max_obj).max(0.0);

    let Ok(min_sol) = vars
        .minimise(min_obj.clone())
        .using(good_lp::microlp)
        .with_all(constraints)
        .solve()
    else {
        return (None, None);
    };
    if !matches!(min_sol.status(), SolutionStatus::Optimal) {
        return (None, None);
    }
    let bcet = min_sol.eval(&min_obj).max(0.0).min(wcet);

    (Some(bcet), Some(wcet))
}

struct StepFlowFacts {
    loop_bounds: BTreeMap<u64, u32>,
    loop_min_bounds: BTreeMap<u64, u32>,
    dead_edges: BTreeSet<(u64, bool)>,
}

fn extract_step_flow_facts(program: &ProgramCfg, func: &CfgFunction) -> StepFlowFacts {
    let mut loop_bounds = BTreeMap::new();
    let mut loop_min_bounds = BTreeMap::new();
    let mut dead_edges = BTreeSet::new();

    if let Some(facts) = program.wcet.as_ref().and_then(|w| w.flow_facts.as_ref()) {
        for entry in &facts.loops {
            if entry.context.is_empty() {
                loop_bounds
                    .entry(entry.header.get())
                    .and_modify(|cur: &mut u32| *cur = (*cur).max(entry.bound))
                    .or_insert(entry.bound);
                if let Some(min_b) = entry.min_bound {
                    loop_min_bounds
                        .entry(entry.header.get())
                        .and_modify(|cur: &mut u32| *cur = (*cur).min(min_b))
                        .or_insert(min_b);
                }
            }
        }
        for branch in &facts.branches {
            if branch.function == func.id && branch.max_count == 0 {
                let is_taken = branch.outcome == "taken";
                dead_edges.insert((branch.site.get(), is_taken));
            }
        }
    }

    StepFlowFacts {
        loop_bounds,
        loop_min_bounds,
        dead_edges,
    }
}
