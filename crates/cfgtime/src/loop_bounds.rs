//! Conservative automatic loop-bound inference.
//!
//! The inference recognizes canonical counted loops only. It never guesses a
//! bound from source names or heuristics: it requires a constant initialization
//! that dominates the loop, exactly one constant self-update, one conditional
//! exit, and no calls or other writes to the induction register on the relevant
//! paths. Any missing or ambiguous fact leaves the loop unbounded.
//!
//! The inferred value bounds loop-header visits, not the exact backedge count,
//! and includes a conservative margin.

use std::collections::{BTreeMap, BTreeSet};

use capstone::RegId;
use capstone::arch::{arm64, riscv, x86};
use cfgtime_schema::{BlockId, FunctionId};
use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::{EdgeRef, IntoEdgeReferences};

use crate::arch::{DecodedInsn, ValueSource, normalize_register};
use crate::cfg::{CfgEdgeKind, CfgTerminator, FunctionCfg, ProgramCfg};
use crate::cfg_graph::{self, CfgGraphAnalysis, CfgLoop};
use crate::loader::ArchKind;

/// One automatically inferred loop bound.
#[derive(Clone, Debug)]
pub(crate) struct InferredLoopBound {
    /// Owning function.
    pub(crate) function: FunctionId,
    /// Loop header block address.
    pub(crate) header: u64,
    /// Maximum loop-header visits per external entry.
    pub(crate) bound: u32,
    /// Minimum loop-header visits per external entry, when deterministic.
    pub(crate) min_bound: Option<u32>,
    /// Human-readable derivation.
    pub(crate) detail: String,
}

/// Infers loop bounds for every function in `program`.
pub(crate) fn infer_program(
    program: &ProgramCfg,
    decoded_by_function: &BTreeMap<u64, Vec<DecodedInsn>>,
    arch: ArchKind,
) -> Vec<InferredLoopBound> {
    let per_fn = crate::parallel::map_slice(&program.functions, |function| {
        let mut local = Vec::new();
        let Some(decoded) = decoded_by_function.get(&function.address) else {
            return local;
        };
        let instructions: BTreeMap<u64, &DecodedInsn> =
            decoded.iter().map(|insn| (insn.address, insn)).collect();
        let analysis = cfg_graph::analyze(&function.cfg);
        if analysis.blocked_by_unresolved || analysis.loops.is_empty() {
            return local;
        }
        let context = LoopAnalysis::new(&function.cfg, &analysis, &instructions, arch);
        if !context.all_instructions_decoded() {
            return local;
        }
        for loop_ in &analysis.loops {
            if let Some((header, bound, min_bound, detail)) = context.infer_loop(loop_) {
                local.push(InferredLoopBound {
                    function: function.id.clone(),
                    header,
                    bound,
                    min_bound,
                    detail,
                });
            }
        }
        local
    });
    per_fn.into_iter().flatten().collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Relation {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Relation {
    const fn negate(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }

    const fn reverse(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvalOrder {
    /// The exit test runs before the induction update in each iteration.
    BranchFirst,
    /// The induction update runs before the exit test.
    UpdateFirst,
}

struct InductionUpdate {
    node: NodeIndex,
    address: u64,
    counter: RegId,
    compare_alias: Option<RegId>,
    step: i64,
}

impl InductionUpdate {
    fn matches_reg(&self, reg: RegId) -> bool {
        reg == self.counter || self.compare_alias == Some(reg)
    }
}

struct LoopAnalysis<'a> {
    cfg: &'a FunctionCfg,
    analysis: &'a CfgGraphAnalysis,
    instructions: &'a BTreeMap<u64, &'a DecodedInsn>,
    arch: ArchKind,
    node_by_id: BTreeMap<BlockId, NodeIndex>,
    predecessors: BTreeMap<NodeIndex, Vec<NodeIndex>>,
    successors: BTreeMap<NodeIndex, Vec<NodeIndex>>,
}

impl<'a> LoopAnalysis<'a> {
    fn new(
        cfg: &'a FunctionCfg,
        analysis: &'a CfgGraphAnalysis,
        instructions: &'a BTreeMap<u64, &'a DecodedInsn>,
        arch: ArchKind,
    ) -> Self {
        let node_by_id = cfg
            .blocks_by_address
            .values()
            .map(|node| (cfg.graph[*node].id.clone(), *node))
            .collect();
        let mut predecessors: BTreeMap<NodeIndex, Vec<NodeIndex>> = BTreeMap::new();
        let mut successors: BTreeMap<NodeIndex, Vec<NodeIndex>> = BTreeMap::new();
        for edge in cfg.graph.edge_references() {
            predecessors
                .entry(edge.target())
                .or_default()
                .push(edge.source());
            successors
                .entry(edge.source())
                .or_default()
                .push(edge.target());
        }
        Self {
            cfg,
            analysis,
            instructions,
            arch,
            node_by_id,
            predecessors,
            successors,
        }
    }

    fn all_instructions_decoded(&self) -> bool {
        self.cfg.graph.node_indices().all(|node| {
            self.cfg.graph[node]
                .instructions
                .iter()
                .all(|insn| self.instructions.contains_key(&insn.address))
        })
    }

    #[allow(clippy::too_many_lines)]
    fn infer_loop(&self, loop_: &CfgLoop) -> Option<(u64, u32, Option<u32>, String)> {
        if loop_.backedges.len() != 1 {
            return None;
        }
        let header_node = *self.node_by_id.get(&loop_.header)?;
        let header_address = self.cfg.graph[header_node].address;
        let latch_id = &loop_.backedges[0].from;
        let latch_node = *self.node_by_id.get(latch_id)?;
        let loop_nodes: BTreeSet<NodeIndex> = loop_
            .blocks
            .iter()
            .filter_map(|block| self.node_by_id.get(block))
            .copied()
            .collect();
        if loop_nodes.len() != loop_.blocks.len() || !loop_nodes.contains(&latch_node) {
            return None;
        }

        let (branch_node, exit_kind) = self.single_exit(&loop_nodes)?;
        let branch_block = &self.cfg.graph[branch_node];
        if branch_block.terminator != CfgTerminator::Branch {
            return None;
        }
        let mut inside_edges = self
            .cfg
            .graph
            .edges_directed(branch_node, Direction::Outgoing)
            .filter(|edge| loop_nodes.contains(&edge.target()))
            .map(|edge| (edge.target(), edge.weight().kind))
            .collect::<Vec<_>>();
        if inside_edges.len() != 1 {
            return None;
        }
        let (continue_node, continue_kind) = inside_edges.pop()?;
        if continue_kind == exit_kind
            || !matches!(
                continue_kind,
                CfgEdgeKind::Branch | CfgEdgeKind::Fallthrough
            )
            || !loop_nodes.contains(&continue_node)
        {
            return None;
        }

        let branch_insn = branch_block.instructions.last()?;
        let branch = *self.instructions.get(&branch_insn.address)?;
        if !branch.is_conditional || !branch.is_jump {
            return None;
        }
        let branch_relation = relation_for_branch(self.arch, &branch.mnemonic)?;
        let exit_taken = exit_kind == CfgEdgeKind::Branch;

        let loop_has_calls = self.loop_contains_call(&loop_nodes);
        let mut matched: Option<(u64, u32, Option<u32>, String)> = None;
        for upd in self.updates(&loop_nodes, loop_has_calls)? {
            let Some(order) = self.loop_order(latch_id, upd.node, branch_node) else {
                continue;
            };

            let immediate_cmp = self.comparison(branch_node, branch, branch_relation, &upd);
            let reg_limit_cmp = if immediate_cmp.is_some() {
                None
            } else {
                self.register_comparison(branch_node, branch, branch_relation, &upd)
                    .and_then(|(limit_reg, cmp_rel)| {
                        if loop_has_calls && !is_callee_saved_reg(self.arch, limit_reg) {
                            return None;
                        }
                        if self.register_written_in_loop(&loop_nodes, limit_reg) {
                            return None;
                        }
                        let limit = match self.dominating_single_def(
                            header_node,
                            &loop_nodes,
                            limit_reg,
                        )? {
                            ValueSource::Immediate(v) => v,
                            ValueSource::Copy(src) if self.is_zero_copy(src) => 0,
                            _ => return None,
                        };
                        Some((limit, cmp_rel))
                    })
            };

            let candidate = if let Some((limit, comparison_relation)) =
                immediate_cmp.or(reg_limit_cmp)
            {
                let continue_relation = if exit_taken {
                    comparison_relation.negate()
                } else {
                    comparison_relation
                };
                self.initializer(header_node, &loop_nodes, upd.counter)
                    .and_then(|initial| {
                        trip_bound(initial, limit, upd.step, continue_relation, order).map(|bound| {
                            let detail = format!(
                                "auto counted loop: init={initial} limit={limit} step={} continue={} bound={bound}",
                                upd.step,
                                continue_relation.name()
                            );
                            (header_address, bound, Some(bound), detail)
                        })
                    })
            } else {
                // Fall back to two-pointer slice-iterator recognition (`ptr += stride`
                // until `ptr == end` where `end == base + total_bytes`, including
                // reverse `.rev()` iterators and parameter-rooted slice pointers).
                self.infer_slice_pointer_loop(
                    header_node,
                    &loop_nodes,
                    loop_has_calls,
                    branch_node,
                    branch,
                    branch_relation,
                    exit_taken,
                    &upd,
                    order,
                )
                .map(|(bound, detail)| (header_address, bound, Some(bound), detail))
            };

            if let Some(found) = candidate {
                if matched.is_some() {
                    return None;
                }
                matched = Some(found);
            }
        }
        matched
    }

    fn single_exit(&self, loop_nodes: &BTreeSet<NodeIndex>) -> Option<(NodeIndex, CfgEdgeKind)> {
        let mut exits = Vec::new();
        for &node in loop_nodes {
            for edge in self.cfg.graph.edges_directed(node, Direction::Outgoing) {
                if !loop_nodes.contains(&edge.target()) {
                    exits.push((node, edge.weight().kind));
                }
            }
        }
        if exits.len() != 1 {
            return None;
        }
        let (node, kind) = exits[0];
        matches!(kind, CfgEdgeKind::Branch | CfgEdgeKind::Fallthrough).then_some((node, kind))
    }

    fn loop_contains_call(&self, loop_nodes: &BTreeSet<NodeIndex>) -> bool {
        loop_nodes.iter().any(|&node| {
            self.cfg.graph[node].instructions.iter().any(|insn| {
                self.instructions
                    .get(&insn.address)
                    .is_some_and(|decoded| decoded.is_call)
            })
        })
    }

    fn updates(
        &self,
        loop_nodes: &BTreeSet<NodeIndex>,
        loop_has_calls: bool,
    ) -> Option<Vec<InductionUpdate>> {
        let mut updates = Vec::new();
        for &node in loop_nodes {
            let block_insns = &self.cfg.graph[node].instructions;
            for (idx, insn) in block_insns.iter().enumerate() {
                let decoded = self.instructions.get(&insn.address)?;
                if decoded.is_call {
                    continue;
                }
                let Some(effect) = decoded.value else {
                    continue;
                };
                let dest = normalize_register(self.arch, effect.dest);
                if let ValueSource::AddImmediate { base, imm } = effect.source
                    && imm != 0
                    && !has_shifted_operand(&decoded.operands)
                {
                    let base_norm = normalize_register(self.arch, base);
                    if base_norm == dest {
                        if loop_has_calls && !is_callee_saved_reg(self.arch, dest) {
                            continue;
                        }
                        if self.count_reg_writes_in_loop(loop_nodes, dest) == Some(1) {
                            updates.push(InductionUpdate {
                                node,
                                address: insn.address,
                                counter: dest,
                                compare_alias: None,
                                step: imm,
                            });
                        }
                    } else if let Some(copy_insn) = block_insns[idx + 1..].iter().find(|later| {
                        self.instructions
                            .get(&later.address)
                            .and_then(|d| d.value)
                            .is_some_and(|e| {
                                normalize_register(self.arch, e.dest) == base_norm
                                    && matches!(e.source, ValueSource::Copy(src) if normalize_register(self.arch, src) == dest)
                            })
                    }) {
                        // Two-instruction SSA update (`tmp = ctr + imm; ...; ctr = tmp`).
                        if loop_has_calls
                            && (!is_callee_saved_reg(self.arch, base_norm)
                                || !is_callee_saved_reg(self.arch, dest))
                        {
                            continue;
                        }
                        if self.count_reg_writes_in_loop(loop_nodes, base_norm) == Some(1)
                            && self.count_reg_writes_in_loop(loop_nodes, dest) == Some(1)
                        {
                            updates.push(InductionUpdate {
                                node,
                                address: copy_insn.address,
                                counter: base_norm,
                                compare_alias: Some(dest),
                                step: imm,
                            });
                        }
                    }
                }
            }
        }
        (!updates.is_empty()).then_some(updates)
    }

    fn instruction_writes_reg(&self, decoded: &DecodedInsn, norm_reg: RegId) -> bool {
        if is_pure_compare_mnemonic(self.arch, &decoded.mnemonic) {
            return false;
        }
        decoded
            .regs_write
            .iter()
            .any(|r| normalize_register(self.arch, *r) == norm_reg)
            || decoded
                .value
                .is_some_and(|e| normalize_register(self.arch, e.dest) == norm_reg)
    }

    fn count_reg_writes_in_loop(
        &self,
        loop_nodes: &BTreeSet<NodeIndex>,
        reg: RegId,
    ) -> Option<usize> {
        let norm = normalize_register(self.arch, reg);
        let mut count = 0_usize;
        for &loop_node in loop_nodes {
            for insn in &self.cfg.graph[loop_node].instructions {
                let decoded = self.instructions.get(&insn.address)?;
                if self.instruction_writes_reg(decoded, norm) {
                    count += 1;
                }
            }
        }
        Some(count)
    }

    fn loop_order(
        &self,
        latch_id: &BlockId,
        update_node: NodeIndex,
        branch_node: NodeIndex,
    ) -> Option<EvalOrder> {
        let latch_dominators = self.analysis.dominators.get(latch_id)?;
        let branch_id = &self.cfg.graph[branch_node].id;
        let update_id = &self.cfg.graph[update_node].id;
        if !latch_dominators.contains(branch_id) || !latch_dominators.contains(update_id) {
            return None;
        }
        if branch_id == update_id || self.dominates(update_id, branch_id) {
            Some(EvalOrder::UpdateFirst)
        } else if self.dominates(branch_id, update_id) {
            Some(EvalOrder::BranchFirst)
        } else {
            None
        }
    }

    fn dominates(&self, dominator: &BlockId, dominated: &BlockId) -> bool {
        self.analysis
            .dominators
            .get(dominated)
            .is_some_and(|set| set.contains(dominator))
    }

    fn find_flag_producer(
        &self,
        branch_block: &crate::cfg::CfgBlock,
        branch_index: usize,
    ) -> Option<&'a DecodedInsn> {
        for index in (0..branch_index).rev() {
            let candidate = &branch_block.instructions[index];
            let decoded = *self.instructions.get(&candidate.address)?;
            if modifies_condition_flags(self.arch, decoded) {
                return Some(decoded);
            }
        }
        None
    }

    fn comparison(
        &self,
        branch_node: NodeIndex,
        branch: &DecodedInsn,
        branch_relation: Relation,
        upd: &InductionUpdate,
    ) -> Option<(u64, Relation)> {
        let branch_block = &self.cfg.graph[branch_node];
        let branch_index = branch_block.instructions.len().checked_sub(1)?;
        match self.arch {
            ArchKind::Aarch64 => {
                let lower = branch.mnemonic.to_ascii_lowercase();
                if matches!(lower.as_str(), "cbz" | "cbnz") {
                    let reg = normalize_register(self.arch, *branch.regs_read.first()?);
                    return upd.matches_reg(reg).then_some((0, branch_relation));
                }
                let decoded = self.find_flag_producer(branch_block, branch_index)?;
                if decoded.compare.is_some() && has_shifted_operand(&decoded.operands) {
                    return None;
                }
                if let Some((register, limit)) = decoded.compare
                    && upd.matches_reg(normalize_register(self.arch, register))
                {
                    return Some((limit, branch_relation));
                }
                if decoded.address == upd.address && is_flag_setting_add_or_sub(&decoded.mnemonic) {
                    if !matches!(branch_relation, Relation::Eq | Relation::Ne) {
                        return None;
                    }
                    return Some((0, branch_relation));
                }
                None
            }
            ArchKind::Riscv32 | ArchKind::Riscv64 => {
                let zero = RegId(u16::try_from(riscv::RiscVReg::RISCV_REG_ZERO).ok()?);
                if let Some((left, right)) = branch.branch_registers {
                    let left = normalize_register(self.arch, left);
                    let right = normalize_register(self.arch, right);
                    if upd.matches_reg(left) && right == zero {
                        Some((0, branch_relation))
                    } else if upd.matches_reg(right) && left == zero {
                        Some((0, branch_relation.reverse()))
                    } else {
                        None
                    }
                } else {
                    let mut registers = branch
                        .regs_read
                        .iter()
                        .map(|register| normalize_register(self.arch, *register));
                    let register = registers.next()?;
                    if registers.next().is_some() || !upd.matches_reg(register) {
                        return None;
                    }
                    Some((0, branch_relation))
                }
            }
            ArchKind::X86_64 => {
                let decoded = self.find_flag_producer(branch_block, branch_index)?;
                if decoded.compare.is_some() && has_shifted_operand(&decoded.operands) {
                    return None;
                }
                if let Some((register, limit)) = decoded.compare
                    && upd.matches_reg(normalize_register(self.arch, register))
                {
                    return Some((limit, branch_relation));
                }
                if decoded.address == upd.address
                    && is_x86_flag_setting_inc_dec_add_sub(&decoded.mnemonic)
                {
                    if !matches!(branch_relation, Relation::Eq | Relation::Ne) {
                        return None;
                    }
                    return Some((0, branch_relation));
                }
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_slice_pointer_loop(
        &self,
        header_node: NodeIndex,
        loop_nodes: &BTreeSet<NodeIndex>,
        loop_has_calls: bool,
        branch_node: NodeIndex,
        branch: &DecodedInsn,
        branch_relation: Relation,
        exit_taken: bool,
        upd: &InductionUpdate,
        order: EvalOrder,
    ) -> Option<(u32, String)> {
        if upd.step == 0 {
            return None;
        }
        let (limit_reg, cmp_rel) =
            self.register_comparison(branch_node, branch, branch_relation, upd)?;
        if loop_has_calls && !is_callee_saved_reg(self.arch, limit_reg) {
            return None;
        }
        if self.register_written_in_loop(loop_nodes, limit_reg) {
            return None;
        }
        let ptr_init = self.dominating_single_def(header_node, loop_nodes, upd.counter);
        let limit_init = self.dominating_single_def(header_node, loop_nodes, limit_reg);

        let signed_span = self.compute_slice_pointer_span(
            header_node,
            loop_nodes,
            upd.counter,
            limit_reg,
            ptr_init,
            limit_init,
        )?;

        let continue_relation = if exit_taken {
            cmp_rel.negate()
        } else {
            cmp_rel
        };
        let (init_u64, limit_u64, abs_span) = if upd.step > 0 {
            if signed_span < 0 || signed_span > i64::from(i32::MAX) || signed_span % upd.step != 0 {
                return None;
            }
            (0_u64, u64::try_from(signed_span).ok()?, signed_span)
        } else {
            // Reverse pointer traversal (`ptr` starts at `span` above `limit`, steps down to `0`).
            let span = signed_span.checked_neg()?;
            let abs_step = upd.step.checked_neg()?;
            if span < 0 || span > i64::from(i32::MAX) || span % abs_step != 0 {
                return None;
            }
            (u64::try_from(span).ok()?, 0_u64, span)
        };
        let bound = trip_bound(init_u64, limit_u64, upd.step, continue_relation, order)?;
        let detail = format!(
            "auto slice-pointer loop: span={abs_span}B step={}B continue={} bound={bound}",
            upd.step,
            continue_relation.name()
        );
        Some((bound, detail))
    }

    fn compute_slice_pointer_span(
        &self,
        header_node: NodeIndex,
        loop_nodes: &BTreeSet<NodeIndex>,
        counter: RegId,
        limit_reg: RegId,
        ptr_init: Option<ValueSource>,
        limit_init: Option<ValueSource>,
    ) -> Option<i64> {
        match (ptr_init, limit_init) {
            (
                Some(ValueSource::Immediate(a) | ValueSource::Address(a)),
                Some(ValueSource::Immediate(b) | ValueSource::Address(b)),
            ) => i64::try_from(i128::from(b) - i128::from(a)).ok(),
            (
                Some(ValueSource::Copy(base_ptr)),
                Some(ValueSource::AddImmediate {
                    base: limit_base,
                    imm,
                }),
            ) if normalize_register(self.arch, base_ptr)
                == normalize_register(self.arch, limit_base) =>
            {
                Some(imm)
            }
            (
                Some(ValueSource::AddImmediate {
                    base: ptr_base,
                    imm,
                }),
                Some(ValueSource::Copy(base_lim)),
            ) if normalize_register(self.arch, ptr_base)
                == normalize_register(self.arch, base_lim) =>
            {
                imm.checked_neg()
            }
            (
                Some(ValueSource::AddImmediate {
                    base: ptr_base,
                    imm: ptr_off,
                }),
                Some(ValueSource::AddImmediate {
                    base: limit_base,
                    imm: limit_off,
                }),
            ) if normalize_register(self.arch, ptr_base)
                == normalize_register(self.arch, limit_base) =>
            {
                limit_off.checked_sub(ptr_off)
            }
            (
                None,
                Some(ValueSource::AddImmediate {
                    base: limit_base,
                    imm,
                }),
            ) if normalize_register(self.arch, limit_base) == counter
                && !self.register_written_before_header(header_node, loop_nodes, counter) =>
            {
                Some(imm)
            }
            (
                Some(ValueSource::AddImmediate {
                    base: ptr_base,
                    imm,
                }),
                None,
            ) if normalize_register(self.arch, ptr_base)
                == normalize_register(self.arch, limit_reg)
                && !self.register_written_before_header(header_node, loop_nodes, limit_reg) =>
            {
                imm.checked_neg()
            }
            (
                Some(_),
                Some(ValueSource::AddImmediate {
                    base: limit_base,
                    imm,
                }),
            ) if normalize_register(self.arch, limit_base) == counter => Some(imm),
            _ => None,
        }
    }

    fn register_comparison(
        &self,
        branch_node: NodeIndex,
        branch: &DecodedInsn,
        branch_relation: Relation,
        upd: &InductionUpdate,
    ) -> Option<(RegId, Relation)> {
        let pair = match self.arch {
            ArchKind::Riscv32 | ArchKind::Riscv64 => branch.branch_registers,
            ArchKind::Aarch64 | ArchKind::X86_64 => {
                let branch_block = &self.cfg.graph[branch_node];
                let branch_index = branch_block.instructions.len().checked_sub(1)?;
                self.find_flag_producer(branch_block, branch_index)?
                    .compare_registers
            }
        }?;
        let lhs = normalize_register(self.arch, pair.0);
        let rhs = normalize_register(self.arch, pair.1);
        if upd.matches_reg(lhs) && !upd.matches_reg(rhs) {
            Some((rhs, branch_relation))
        } else if upd.matches_reg(rhs) && !upd.matches_reg(lhs) {
            Some((lhs, branch_relation.reverse()))
        } else {
            None
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn is_zero_copy(&self, src: RegId) -> bool {
        let norm = normalize_register(self.arch, src).0;
        match self.arch {
            ArchKind::Aarch64 => norm == arm64::Arm64Reg::ARM64_REG_XZR as u16,
            ArchKind::Riscv32 | ArchKind::Riscv64 => norm == riscv::RiscVReg::RISCV_REG_ZERO as u16,
            ArchKind::X86_64 => false,
        }
    }

    fn register_written_in_loop(&self, loop_nodes: &BTreeSet<NodeIndex>, reg: RegId) -> bool {
        let norm = normalize_register(self.arch, reg);
        loop_nodes.iter().any(|&node| {
            self.cfg.graph[node].instructions.iter().any(|insn| {
                self.instructions
                    .get(&insn.address)
                    .is_some_and(|decoded| self.instruction_writes_reg(decoded, norm))
            })
        })
    }

    fn register_written_before_header(
        &self,
        header_node: NodeIndex,
        loop_nodes: &BTreeSet<NodeIndex>,
        target: RegId,
    ) -> bool {
        let norm_target = normalize_register(self.arch, target);
        let ancestors = reachable(header_node, &self.predecessors);
        for &node in &ancestors {
            if loop_nodes.contains(&node) {
                continue;
            }
            for insn in &self.cfg.graph[node].instructions {
                let Some(decoded) = self.instructions.get(&insn.address).copied() else {
                    return true;
                };
                if decoded.is_call && !is_callee_saved_reg(self.arch, norm_target) {
                    return true;
                }
                if self.instruction_writes_reg(decoded, norm_target) {
                    return true;
                }
            }
        }
        false
    }

    fn dominating_single_def(
        &self,
        header_node: NodeIndex,
        loop_nodes: &BTreeSet<NodeIndex>,
        target: RegId,
    ) -> Option<ValueSource> {
        let norm_target = normalize_register(self.arch, target);
        let header_id = &self.cfg.graph[header_node].id;
        let ancestors = reachable(header_node, &self.predecessors);
        let mut defs = Vec::new();
        for &node in &ancestors {
            if loop_nodes.contains(&node) {
                continue;
            }
            for insn in &self.cfg.graph[node].instructions {
                let decoded = *self.instructions.get(&insn.address)?;
                if !self.instruction_writes_reg(decoded, norm_target) {
                    continue;
                }
                let effect = decoded.value?;
                if normalize_register(self.arch, effect.dest) != norm_target
                    || has_shifted_operand(&decoded.operands)
                {
                    return None;
                }
                defs.push((node, effect.source));
            }
        }
        if defs.len() != 1 {
            return None;
        }
        let (def_node, source) = defs[0];
        if !self.dominates(&self.cfg.graph[def_node].id, header_id) {
            return None;
        }
        if !is_callee_saved_reg(self.arch, norm_target) {
            let descendants = reachable(def_node, &self.successors);
            for node in descendants.intersection(&ancestors).copied() {
                for insn in &self.cfg.graph[node].instructions {
                    let decoded = *self.instructions.get(&insn.address)?;
                    if decoded.is_call {
                        return None;
                    }
                }
            }
        }
        Some(source)
    }

    fn initializer(
        &self,
        header_node: NodeIndex,
        loop_nodes: &BTreeSet<NodeIndex>,
        counter: RegId,
    ) -> Option<u64> {
        let header_id = &self.cfg.graph[header_node].id;
        let ancestors = reachable(header_node, &self.predecessors);
        let mut initializers = Vec::new();
        for &node in &ancestors {
            if loop_nodes.contains(&node) {
                continue;
            }
            for insn in &self.cfg.graph[node].instructions {
                let decoded = *self.instructions.get(&insn.address)?;
                if !self.instruction_writes_reg(decoded, counter) {
                    continue;
                }
                let effect = decoded.value?;
                if normalize_register(self.arch, effect.dest) != counter {
                    return None;
                }
                let value = match effect.source {
                    ValueSource::Immediate(value) => value,
                    ValueSource::Copy(src) if self.is_zero_copy(src) => 0,
                    _ => return None,
                };
                if has_shifted_operand(&decoded.operands) {
                    return None;
                }
                initializers.push((node, value));
            }
        }
        if initializers.len() != 1 {
            return None;
        }
        let (init_node, value) = initializers[0];
        if !self.dominates(&self.cfg.graph[init_node].id, header_id) {
            return None;
        }
        if !is_callee_saved_reg(self.arch, counter) {
            let descendants = reachable(init_node, &self.successors);
            for node in descendants.intersection(&ancestors).copied() {
                for insn in &self.cfg.graph[node].instructions {
                    let decoded = *self.instructions.get(&insn.address)?;
                    if decoded.is_call {
                        return None;
                    }
                }
            }
        }
        Some(value)
    }
}

fn reachable(start: NodeIndex, edges: &BTreeMap<NodeIndex, Vec<NodeIndex>>) -> BTreeSet<NodeIndex> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Some(next) = edges.get(&node) {
            stack.extend(next.iter().copied());
        }
    }
    seen
}

fn has_shifted_operand(operands: &str) -> bool {
    let operands = operands.to_ascii_lowercase();
    ["lsl", "lsr", "asr", "ror", "rrx"]
        .iter()
        .any(|shift| operands.contains(shift))
}

fn is_flag_setting_add_or_sub(mnemonic: &str) -> bool {
    matches!(mnemonic, "subs" | "adds")
}

fn is_pure_compare_mnemonic(arch: ArchKind, mnemonic: &str) -> bool {
    let m = mnemonic.to_ascii_lowercase();
    match arch {
        ArchKind::Aarch64 => matches!(m.as_str(), "cmp" | "cmn" | "tst" | "ccmp" | "ccmn"),
        ArchKind::X86_64 => m.starts_with("cmp") || m.starts_with("test"),
        ArchKind::Riscv32 | ArchKind::Riscv64 => false,
    }
}

fn is_x86_flag_setting_inc_dec_add_sub(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "add"
            | "addl"
            | "addq"
            | "sub"
            | "subl"
            | "subq"
            | "inc"
            | "incl"
            | "incq"
            | "dec"
            | "decl"
            | "decq"
    )
}

fn modifies_condition_flags(arch: ArchKind, decoded: &DecodedInsn) -> bool {
    match arch {
        ArchKind::Aarch64 => {
            decoded
                .regs_write
                .iter()
                .any(|reg| u32::from(reg.0) == arm64::Arm64Reg::ARM64_REG_NZCV)
                || matches!(
                    decoded.mnemonic.as_str(),
                    "cmp"
                        | "cmn"
                        | "tst"
                        | "ccmp"
                        | "ccmn"
                        | "adds"
                        | "subs"
                        | "ands"
                        | "bics"
                        | "adcs"
                        | "sbcs"
                )
        }
        ArchKind::X86_64 => {
            decoded
                .regs_write
                .iter()
                .any(|reg| u32::from(reg.0) == x86::X86Reg::X86_REG_EFLAGS)
                || is_x86_flag_setting_inc_dec_add_sub(&decoded.mnemonic)
                || matches!(
                    decoded.mnemonic.as_str(),
                    "cmp"
                        | "cmpl"
                        | "cmpq"
                        | "cmpw"
                        | "cmpb"
                        | "test"
                        | "testl"
                        | "testq"
                        | "testw"
                        | "testb"
                )
        }
        ArchKind::Riscv32 | ArchKind::Riscv64 => false,
    }
}

fn is_callee_saved_reg(arch: ArchKind, reg: RegId) -> bool {
    let norm = u32::from(normalize_register(arch, reg).0);
    match arch {
        ArchKind::Riscv32 | ArchKind::Riscv64 => matches!(
            norm,
            riscv::RiscVReg::RISCV_REG_X8
                | riscv::RiscVReg::RISCV_REG_X9
                | riscv::RiscVReg::RISCV_REG_X18
                | riscv::RiscVReg::RISCV_REG_X19
                | riscv::RiscVReg::RISCV_REG_X20
                | riscv::RiscVReg::RISCV_REG_X21
                | riscv::RiscVReg::RISCV_REG_X22
                | riscv::RiscVReg::RISCV_REG_X23
                | riscv::RiscVReg::RISCV_REG_X24
                | riscv::RiscVReg::RISCV_REG_X25
                | riscv::RiscVReg::RISCV_REG_X26
                | riscv::RiscVReg::RISCV_REG_X27
        ),
        ArchKind::Aarch64 => matches!(
            norm,
            arm64::Arm64Reg::ARM64_REG_X19
                | arm64::Arm64Reg::ARM64_REG_X20
                | arm64::Arm64Reg::ARM64_REG_X21
                | arm64::Arm64Reg::ARM64_REG_X22
                | arm64::Arm64Reg::ARM64_REG_X23
                | arm64::Arm64Reg::ARM64_REG_X24
                | arm64::Arm64Reg::ARM64_REG_X25
                | arm64::Arm64Reg::ARM64_REG_X26
                | arm64::Arm64Reg::ARM64_REG_X27
                | arm64::Arm64Reg::ARM64_REG_X28
        ),
        ArchKind::X86_64 => matches!(
            norm,
            x86::X86Reg::X86_REG_RBX
                | x86::X86Reg::X86_REG_RBP
                | x86::X86Reg::X86_REG_R12
                | x86::X86Reg::X86_REG_R13
                | x86::X86Reg::X86_REG_R14
                | x86::X86Reg::X86_REG_R15
        ),
    }
}

fn relation_for_branch(arch: ArchKind, mnemonic: &str) -> Option<Relation> {
    let mnemonic = mnemonic.to_ascii_lowercase();
    match arch {
        ArchKind::Aarch64 => {
            if mnemonic == "cbz" {
                return Some(Relation::Eq);
            }
            if mnemonic == "cbnz" {
                return Some(Relation::Ne);
            }
            let condition = mnemonic.strip_prefix("b.")?;
            match condition {
                "eq" => Some(Relation::Eq),
                "ne" => Some(Relation::Ne),
                "lt" | "lo" => Some(Relation::Lt),
                "le" | "ls" => Some(Relation::Le),
                "gt" | "hi" => Some(Relation::Gt),
                "ge" | "hs" => Some(Relation::Ge),
                _ => None,
            }
        }
        ArchKind::Riscv32 | ArchKind::Riscv64 => {
            let mnemonic = mnemonic.strip_prefix("c.").unwrap_or(&mnemonic);
            match mnemonic {
                "beq" | "beqz" => Some(Relation::Eq),
                "bne" | "bnez" => Some(Relation::Ne),
                "blt" | "bltu" | "bltz" => Some(Relation::Lt),
                "ble" | "bleu" | "blez" => Some(Relation::Le),
                "bgt" | "bgtu" | "bgtz" => Some(Relation::Gt),
                "bge" | "bgeu" | "bgez" => Some(Relation::Ge),
                _ => None,
            }
        }
        ArchKind::X86_64 => match mnemonic.as_str() {
            "je" | "jz" => Some(Relation::Eq),
            "jne" | "jnz" => Some(Relation::Ne),
            "jl" | "jnge" | "jb" | "jnae" | "jc" => Some(Relation::Lt),
            "jle" | "jng" | "jbe" | "jna" => Some(Relation::Le),
            "jg" | "jnle" | "ja" | "jnbe" => Some(Relation::Gt),
            "jge" | "jnl" | "jae" | "jnb" | "jnc" => Some(Relation::Ge),
            _ => None,
        },
    }
}

fn trip_bound(
    initial: u64,
    limit: u64,
    step: i64,
    continue_relation: Relation,
    order: EvalOrder,
) -> Option<u32> {
    // Keep the induction variable inside a positive signed-32-bit range. This
    // rules out 32-bit wrap semantics that the arithmetic model does not see.
    if initial > i32::MAX as u64
        || limit > i32::MAX as u64
        || step == 0
        || step.unsigned_abs() > i32::MAX as u64
    {
        return None;
    }
    let initial = i128::from(initial);
    let limit = i128::from(limit);
    let step = i128::from(step);
    let (tested_value, leading_updates) = match order {
        EvalOrder::BranchFirst => (initial, 0_i128),
        EvalOrder::UpdateFirst => (initial.checked_add(step)?, 1_i128),
    };
    if !(0..=i128::from(i32::MAX)).contains(&tested_value) {
        return None;
    }
    let updates_after_test = trip_updates(tested_value, limit, step, continue_relation)?;
    let updates = leading_updates.checked_add(updates_after_test)?;
    let final_value = initial + updates.checked_mul(step)?;
    if !(0..=i128::from(i32::MAX)).contains(&final_value) {
        return None;
    }
    let bound = updates.checked_add(1)?;
    u32::try_from(bound).ok()
}

fn trip_updates(
    initial: i128,
    limit: i128,
    step: i128,
    continue_relation: Relation,
) -> Option<i128> {
    match continue_relation {
        Relation::Eq => {
            if initial == limit {
                Some(1)
            } else {
                Some(0)
            }
        }
        Relation::Ne => {
            if initial == limit {
                Some(0)
            } else {
                let delta = limit - initial;
                if delta % step != 0 || delta / step < 0 {
                    return None;
                }
                Some(delta / step)
            }
        }
        Relation::Lt => {
            if limit <= initial {
                Some(0)
            } else if step <= 0 {
                None
            } else {
                Some((limit - initial + step - 1) / step)
            }
        }
        Relation::Le => {
            if limit < initial {
                Some(0)
            } else if step <= 0 {
                None
            } else {
                Some((limit - initial) / step + 1)
            }
        }
        Relation::Gt => {
            if limit >= initial {
                Some(0)
            } else if step >= 0 {
                None
            } else {
                let stride = -step;
                Some((initial - limit + stride - 1) / stride)
            }
        }
        Relation::Ge => {
            if limit > initial {
                Some(0)
            } else if step >= 0 {
                None
            } else {
                let stride = -step;
                Some((initial - limit) / stride + 1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use capstone::RegId;
    use capstone::arch::riscv;
    use cfgtime_schema::{CostRange, FunctionId};

    use super::{EvalOrder, LoopAnalysis, Relation, infer_program, trip_bound};
    use crate::arch::{DecodedInsn, ValueEffect, ValueSource};
    use crate::cfg::{
        CfgBlockDraft, CfgEdgeDraft, CfgEdgeKind, CfgInstruction, CfgTerminator, FunctionCfg,
        ProgramCfg,
    };
    use crate::cfg_graph;
    use crate::loader::ArchKind;

    const R0: RegId = RegId(1);
    const R1: RegId = RegId(2);

    fn decoded(address: u64, mnemonic: &str) -> DecodedInsn {
        DecodedInsn {
            address,
            size: 2,
            mnemonic: mnemonic.to_owned(),
            operands: String::new(),
            is_call: false,
            is_jump: false,
            is_return: false,
            is_conditional: false,
            direct_target: None,
            value: None,
            memory_write: None,
            memory_accesses: Vec::new(),
            indirect: None,
            regs_read: Vec::new(),
            regs_write: Vec::new(),
            compare: None,
            branch_registers: None,
            compare_registers: None,
        }
    }

    fn cfg_insn(address: u64, mnemonic: &str) -> CfgInstruction {
        CfgInstruction {
            address,
            size: 2,
            bytes: vec![0; 2],
            mnemonic: mnemonic.to_owned(),
            operands: String::new(),
            text: mnemonic.to_owned(),
            is_call: false,
            is_jump: false,
            is_return: false,
            is_conditional: false,
            direct_target: None,
            indirect: None,
            memory_accesses: Vec::new(),
            cycles: Some(CostRange::exact(1.0)),
            source: None,
        }
    }

    fn block(
        address: u64,
        instructions: Vec<CfgInstruction>,
        terminator: CfgTerminator,
    ) -> CfgBlockDraft {
        CfgBlockDraft {
            address,
            size: 4,
            instructions,
            calls: Vec::new(),
            cycles: Some(CostRange::exact(1.0)),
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

    fn check_inferred(
        cfg: &FunctionCfg,
        decoded_instructions: &[DecodedInsn],
        arch: ArchKind,
    ) -> Option<u32> {
        let analysis = cfg_graph::analyze(cfg);
        let instructions: BTreeMap<u64, &DecodedInsn> = decoded_instructions
            .iter()
            .map(|insn| (insn.address, insn))
            .collect();
        let context = LoopAnalysis::new(cfg, &analysis, &instructions, arch);
        let loop_ = analysis.loops.first()?;
        context.infer_loop(loop_).map(|(_, bound, _, _)| bound)
    }

    fn check_inferred_min_max(
        cfg: &FunctionCfg,
        decoded_instructions: &[DecodedInsn],
        arch: ArchKind,
    ) -> Option<(u32, Option<u32>)> {
        let analysis = cfg_graph::analyze(cfg);
        let instructions: BTreeMap<u64, &DecodedInsn> = decoded_instructions
            .iter()
            .map(|insn| (insn.address, insn))
            .collect();
        let context = LoopAnalysis::new(cfg, &analysis, &instructions, arch);
        let loop_ = analysis.loops.first()?;
        context
            .infer_loop(loop_)
            .map(|(_, bound, min_bound, _)| (bound, min_bound))
    }

    #[test]
    fn infers_incrementing_compare_loop() {
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x1000,
                    vec![cfg_insn(0x1000, "mov")],
                    CfgTerminator::Fallthrough,
                ),
                block(
                    0x1004,
                    vec![cfg_insn(0x1004, "cmp"), cfg_insn(0x1008, "b.ne")],
                    CfgTerminator::Branch,
                ),
                block(
                    0x100c,
                    vec![cfg_insn(0x100c, "add"), cfg_insn(0x1010, "b")],
                    CfgTerminator::Jump,
                ),
                block(0x1014, vec![cfg_insn(0x1014, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x1000, 0x1004, CfgEdgeKind::Fallthrough),
                edge(0x1004, 0x100c, CfgEdgeKind::Branch),
                edge(0x1004, 0x1014, CfgEdgeKind::Fallthrough),
                edge(0x100c, 0x1004, CfgEdgeKind::Jump),
            ],
            Some(0x1000),
        );

        let mut init = decoded(0x1000, "mov");
        init.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::Immediate(0),
        });
        init.regs_write = vec![R0];

        let mut cmp = decoded(0x1004, "cmp");
        cmp.regs_read = vec![R0];
        cmp.compare = Some((R0, 4));

        let mut branch = decoded(0x1008, "b.ne");
        branch.is_jump = true;
        branch.is_conditional = true;
        branch.direct_target = Some(0x100c);

        let mut update = decoded(0x100c, "add");
        update.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::AddImmediate { base: R0, imm: 1 },
        });
        update.regs_write = vec![R0];

        let mut jump = decoded(0x1010, "b");
        jump.is_jump = true;
        jump.direct_target = Some(0x1004);

        assert_eq!(
            check_inferred(&cfg, &[init, cmp, branch, update, jump], ArchKind::Aarch64),
            Some(5)
        );
    }

    #[test]
    fn infers_flag_setting_countdown_loop() {
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x2000,
                    vec![cfg_insn(0x2000, "mov")],
                    CfgTerminator::Fallthrough,
                ),
                block(
                    0x2004,
                    vec![cfg_insn(0x2004, "subs"), cfg_insn(0x2008, "b.ne")],
                    CfgTerminator::Branch,
                ),
                block(0x200c, vec![cfg_insn(0x200c, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x2000, 0x2004, CfgEdgeKind::Fallthrough),
                edge(0x2004, 0x2004, CfgEdgeKind::Branch),
                edge(0x2004, 0x200c, CfgEdgeKind::Fallthrough),
            ],
            Some(0x2000),
        );

        let mut init = decoded(0x2000, "mov");
        init.value = Some(ValueEffect {
            dest: R1,
            source: ValueSource::Immediate(4),
        });
        init.regs_write = vec![R1];

        let mut update = decoded(0x2004, "subs");
        update.value = Some(ValueEffect {
            dest: R1,
            source: ValueSource::AddImmediate { base: R1, imm: -1 },
        });
        update.regs_write = vec![R1];

        let mut branch = decoded(0x2008, "b.ne");
        branch.is_jump = true;
        branch.is_conditional = true;
        branch.direct_target = Some(0x2004);

        assert_eq!(
            check_inferred(&cfg, &[init, update, branch], ArchKind::Aarch64),
            Some(5)
        );
    }

    #[test]
    fn infers_riscv_zero_compare_countdown() {
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x4000,
                    vec![cfg_insn(0x4000, "li")],
                    CfgTerminator::Fallthrough,
                ),
                block(
                    0x4002,
                    vec![cfg_insn(0x4002, "addi"), cfg_insn(0x4004, "bne")],
                    CfgTerminator::Branch,
                ),
                block(0x4006, vec![cfg_insn(0x4006, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x4000, 0x4002, CfgEdgeKind::Fallthrough),
                edge(0x4002, 0x4002, CfgEdgeKind::Branch),
                edge(0x4002, 0x4006, CfgEdgeKind::Fallthrough),
            ],
            Some(0x4000),
        );

        let mut init = decoded(0x4000, "li");
        init.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::Immediate(3),
        });
        init.regs_write = vec![R0];

        let mut update = decoded(0x4002, "addi");
        update.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::AddImmediate { base: R0, imm: -1 },
        });
        update.regs_write = vec![R0];

        let zero = RegId(u16::try_from(riscv::RiscVReg::RISCV_REG_ZERO).unwrap());
        let mut branch = decoded(0x4004, "bne");
        branch.is_jump = true;
        branch.is_conditional = true;
        branch.direct_target = Some(0x4002);
        branch.branch_registers = Some((R0, zero));

        assert_eq!(
            check_inferred(&cfg, &[init, update, branch], ArchKind::Riscv64),
            Some(4)
        );
    }

    #[test]
    fn rejects_loop_without_constant_initializer() {
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x3000,
                    vec![cfg_insn(0x3000, "cmp"), cfg_insn(0x3004, "b.ne")],
                    CfgTerminator::Branch,
                ),
                block(
                    0x3008,
                    vec![cfg_insn(0x3008, "add"), cfg_insn(0x300c, "b")],
                    CfgTerminator::Jump,
                ),
                block(0x3010, vec![cfg_insn(0x3010, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x3000, 0x3008, CfgEdgeKind::Branch),
                edge(0x3000, 0x3010, CfgEdgeKind::Fallthrough),
                edge(0x3008, 0x3000, CfgEdgeKind::Jump),
            ],
            Some(0x3000),
        );
        let mut cmp = decoded(0x3000, "cmp");
        cmp.compare = Some((R0, 4));
        let mut branch = decoded(0x3004, "b.ne");
        branch.is_jump = true;
        branch.is_conditional = true;
        branch.direct_target = Some(0x3008);
        let mut update = decoded(0x3008, "add");
        update.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::AddImmediate { base: R0, imm: 1 },
        });
        update.regs_write = vec![R0];
        let mut jump = decoded(0x300c, "b");
        jump.is_jump = true;
        jump.direct_target = Some(0x3000);
        assert_eq!(
            check_inferred(&cfg, &[cmp, branch, update, jump], ArchKind::Aarch64),
            None
        );
    }

    #[test]
    fn trip_bound_handles_relation_margins() {
        let first = EvalOrder::BranchFirst;
        assert_eq!(trip_bound(0, 10, 1, Relation::Lt, first), Some(11));
        assert_eq!(trip_bound(0, 10, 1, Relation::Le, first), Some(12));
        assert_eq!(trip_bound(0, 10, 1, Relation::Ne, first), Some(11));
        assert_eq!(trip_bound(10, 0, -1, Relation::Gt, first), Some(11));
        // Crossing below zero is not modeled because the register width and
        // signedness are not visible here.
        assert_eq!(trip_bound(10, 0, -1, Relation::Ge, first), None);
        assert_eq!(trip_bound(10, 0, 1, Relation::Lt, first), Some(1));
        assert_eq!(trip_bound(0, 10, -1, Relation::Lt, first), None);
        assert_eq!(trip_bound(0, 10, 0, Relation::Lt, first), None);

        let update_first = EvalOrder::UpdateFirst;
        // The equality test sees the post-update value, so this exits after the
        // second update rather than before the loop body.
        assert_eq!(trip_bound(0, 1, 1, Relation::Eq, update_first), Some(3));
        assert_eq!(trip_bound(4, 0, -1, Relation::Ne, update_first), Some(5));
    }

    #[test]
    fn infer_program_requires_function_metadata() {
        let program = ProgramCfg::new(Vec::new());
        assert!(infer_program(&program, &BTreeMap::new(), ArchKind::Aarch64).is_empty());
        let _ = FunctionId::new("fn:0x0");
    }

    #[test]
    fn infers_x86_counted_loop_and_min_bound() {
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x2000,
                    vec![cfg_insn(0x2000, "mov")],
                    CfgTerminator::Fallthrough,
                ),
                block(
                    0x2004,
                    vec![
                        cfg_insn(0x2004, "add"),
                        cfg_insn(0x2008, "cmp"),
                        cfg_insn(0x200c, "jb"),
                    ],
                    CfgTerminator::Branch,
                ),
                block(0x2010, vec![cfg_insn(0x2010, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x2000, 0x2004, CfgEdgeKind::Fallthrough),
                edge(0x2004, 0x2004, CfgEdgeKind::Branch),
                edge(0x2004, 0x2010, CfgEdgeKind::Fallthrough),
            ],
            Some(0x2000),
        );

        let mut init = decoded(0x2000, "mov");
        init.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::Immediate(0),
        });
        init.regs_write = vec![R0];

        let mut add = decoded(0x2004, "add");
        add.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::AddImmediate { base: R0, imm: 1 },
        });
        add.regs_write = vec![R0];

        let mut cmp = decoded(0x2008, "cmp");
        cmp.regs_read = vec![R0];
        cmp.compare = Some((R0, 5));

        let mut jb = decoded(0x200c, "jb");
        jb.is_jump = true;
        jb.is_conditional = true;
        jb.direct_target = Some(0x2004);

        assert_eq!(
            check_inferred_min_max(&cfg, &[init, add, cmp, jb], ArchKind::X86_64),
            Some((6, Some(6)))
        );
    }

    #[test]
    fn infers_slice_pointer_loop_bounds() {
        const R2: RegId = RegId(12);
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x4000,
                    vec![cfg_insn(0x4000, "mv"), cfg_insn(0x4004, "addi")],
                    CfgTerminator::Fallthrough,
                ),
                block(
                    0x4008,
                    vec![cfg_insn(0x4008, "addi"), cfg_insn(0x400c, "bne")],
                    CfgTerminator::Branch,
                ),
                block(0x4010, vec![cfg_insn(0x4010, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x4000, 0x4008, CfgEdgeKind::Fallthrough),
                edge(0x4008, 0x4008, CfgEdgeKind::Branch),
                edge(0x4008, 0x4010, CfgEdgeKind::Fallthrough),
            ],
            Some(0x4000),
        );

        // `ptr = mv base (R2)` and `end = addi base, 16` -> 4 elements of 4 bytes.
        let mut init_ptr = decoded(0x4000, "mv");
        init_ptr.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::Copy(R2),
        });
        init_ptr.regs_write = vec![R0];

        let mut init_end = decoded(0x4004, "addi");
        init_end.value = Some(ValueEffect {
            dest: R1,
            source: ValueSource::AddImmediate { base: R2, imm: 16 },
        });
        init_end.regs_write = vec![R1];

        let mut step_ptr = decoded(0x4008, "addi");
        step_ptr.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::AddImmediate { base: R0, imm: 4 },
        });
        step_ptr.regs_write = vec![R0];

        let mut bne = decoded(0x400c, "bne");
        bne.is_jump = true;
        bne.is_conditional = true;
        bne.direct_target = Some(0x4008);
        bne.branch_registers = Some((R0, R1));

        assert_eq!(
            check_inferred_min_max(
                &cfg,
                &[init_ptr, init_end, step_ptr, bne],
                ArchKind::Riscv64
            ),
            Some((5, Some(5)))
        );
    }

    #[test]
    fn infers_riscv_upward_register_bound_loop() {
        let cfg = FunctionCfg::build(
            vec![
                block(
                    0x5000,
                    vec![cfg_insn(0x5000, "li"), cfg_insn(0x5004, "li")],
                    CfgTerminator::Fallthrough,
                ),
                block(
                    0x5008,
                    vec![cfg_insn(0x5008, "addi"), cfg_insn(0x500c, "bne")],
                    CfgTerminator::Branch,
                ),
                block(0x5010, vec![cfg_insn(0x5010, "ret")], CfgTerminator::Return),
            ],
            vec![
                edge(0x5000, 0x5008, CfgEdgeKind::Fallthrough),
                edge(0x5008, 0x5008, CfgEdgeKind::Branch),
                edge(0x5008, 0x5010, CfgEdgeKind::Fallthrough),
            ],
            Some(0x5000),
        );

        let mut init_ctr = decoded(0x5000, "li");
        init_ctr.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::Immediate(0),
        });
        init_ctr.regs_write = vec![R0];

        let mut init_limit = decoded(0x5004, "li");
        init_limit.value = Some(ValueEffect {
            dest: R1,
            source: ValueSource::Immediate(32),
        });
        init_limit.regs_write = vec![R1];

        let mut step = decoded(0x5008, "addi");
        step.value = Some(ValueEffect {
            dest: R0,
            source: ValueSource::AddImmediate { base: R0, imm: 1 },
        });
        step.regs_write = vec![R0];

        let mut bne = decoded(0x500c, "bne");
        bne.is_jump = true;
        bne.is_conditional = true;
        bne.direct_target = Some(0x5008);
        bne.branch_registers = Some((R0, R1));

        assert_eq!(
            check_inferred_min_max(&cfg, &[init_ctr, init_limit, step, bne], ArchKind::Riscv64),
            Some((33, Some(33)))
        );
    }
}
