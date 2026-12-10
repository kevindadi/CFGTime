//! SESE CFG partitioning and region summarization for IPET.

use super::{
    BTreeMap, BTreeSet, BlockId, BranchOutcome, BranchPredictionProfile, CachePersistenceModels,
    CcgModel, CfgBlock, CfgEdge, CfgEdgeKind, CfgIpetBlockCount, CfgIpetPartitioningInfo,
    CfgIpetSolution, CfgTerminator, CostRange, CrossFunctionSlot, DiGraph, EdgeIndex, EdgeRef,
    Expression, FactScope, FlowFacts, FunctionCfg, FunctionId, InfeasibleElement,
    InfeasibleEnforcement, InfeasibleScope, IntoEdgeReferences, IpetError, IpetOutcome,
    MAX_MODEL_VARIABLES, MAX_PARTITION_BLOCKS, MAX_PARTITION_REGIONS, MAX_PARTITION_SCAN_STEPS,
    NodeIndex, OrderedReset, PipelineFunctionModel, ProblemVariables, ProgramCfg, SOLVER_NAME,
    Solution, SolutionStatus, SolverModel, StableDiGraph, Variable, cache_persistence_base_cost,
    constraint, cross_function_constraints, infeasible_path_constraints, ipet_solver,
    non_loop_constraints, ordered_automata, ordered_automaton_possible,
    solve_function_with_automata, solve_function_with_cross_function_automata,
    specific_iteration_possible,
};

pub(super) const PARTITION_MODEL: &str = "sese-branch-regions";
pub(super) const STATE_PARTITION_MODEL: &str = "sese-state-product-regions";
pub(super) const MAX_STATE_PARTITION_ENTRY_STATES: usize = 128;

pub(super) fn recovered_call_partition_caveat(cfg: &FunctionCfg) -> Option<String> {
    (!cfg.recovered_calls.is_empty()).then(|| {
        format!(
            "{} recovered call site(s) have no containing basic block. They stay function-level, are not assigned to a region, and keep the result partial.",
            cfg.recovered_calls.len()
        )
    })
}

pub(super) fn call_site_partition_caveat(scope: FactScope<'_>) -> Option<String> {
    let FactScope::Context(context) = scope else {
        return None;
    };
    context
        .iter()
        .any(|frame| frame.site.is_some())
        .then(|| {
            "This partition summary belongs to one call-site-sensitive function version; call-site-specific loop/fact bounds and callee costs are selected by the caller frame chain."
                .to_owned()
        })
}
pub(super) const MAX_STATE_PARTITION_EXIT_STATES: usize = 256;
pub(super) const MAX_STATE_PARTITION_LOCAL_NODES: usize = 20_000;

#[derive(Clone, Debug)]
pub(super) struct SimpleIpetResult {
    pub(super) objective: f64,
    pub(super) status: String,
    pub(super) partial: bool,
    pub(super) block_counts: BTreeMap<BlockId, u64>,
}

#[derive(Clone, Debug)]
pub(super) struct PartitionSummary {
    pub(super) counts_per_entry: BTreeMap<BlockId, u64>,
}

pub(super) struct PartitionRegion {
    pub(super) entry: NodeIndex,
    pub(super) exit: NodeIndex,
    pub(super) blocks: BTreeSet<NodeIndex>,
}

pub(super) fn partition_facts_supported(
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    allow_ordered_automata: bool,
    allow_cross_function: bool,
) -> bool {
    facts.infeasible_paths().iter().all(|conflict| {
        if !conflict.applied
            || conflict.function.as_ref() != Some(function_id)
            || !scope.matches(&conflict.context)
        {
            return true;
        }
        match conflict.enforcement {
            InfeasibleEnforcement::Aggregate => {
                conflict.cross_function.is_none()
                    && !matches!(conflict.scope, Some(InfeasibleScope::CrossFunction))
            }
            InfeasibleEnforcement::PresenceAutomaton { .. }
            | InfeasibleEnforcement::CrossUnorderedPresence => false,
            InfeasibleEnforcement::Automaton { .. } => {
                allow_ordered_automata
                    && conflict.ordered
                    && conflict.cross_function.is_none()
                    && !matches!(conflict.scope, Some(InfeasibleScope::CrossFunction))
            }
            InfeasibleEnforcement::CrossFunctionAutomaton => {
                allow_cross_function
                    && conflict.ordered
                    && conflict.cross_function.is_some()
                    && matches!(
                        conflict.scope,
                        Some(InfeasibleScope::CrossFunction | InfeasibleScope::Loop { .. })
                    )
            }
        }
    })
}

pub(super) fn insert_infeasible_element_blocks(
    element: &InfeasibleElement,
    blocks: &mut BTreeSet<BlockId>,
) {
    match element {
        InfeasibleElement::Block { block } => {
            blocks.insert(block.clone());
        }
        InfeasibleElement::Edge { source, target, .. } => {
            blocks.insert(source.clone());
            blocks.insert(target.clone());
        }
    }
}

/// Blocks referenced by supported non-loop flow facts for one function version.
///
/// A region may be summarized only when none of its blocks or boundary edges
/// participate in a non-loop fact. Facts then remain enforceable in the final
/// model instead of disappearing with the region nodes. An edge is covered by
/// recording both endpoint blocks.
pub(super) fn non_loop_fact_blocks(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> BTreeSet<BlockId> {
    let node_by_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let mut loop_analysis = None;
    let mut blocks = BTreeSet::new();
    for branch in facts
        .branches()
        .iter()
        .filter(|branch| &branch.function == function_id && scope.matches(&branch.context))
    {
        blocks.insert(branch.block.clone());
        if branch.outcome == BranchOutcome::Both {
            continue;
        }
        let Some(&node) = node_by_id.get(&branch.block) else {
            continue;
        };
        let kind = if branch.outcome == BranchOutcome::Taken {
            crate::cfg::CfgEdgeKind::Branch
        } else {
            crate::cfg::CfgEdgeKind::Fallthrough
        };
        if let Some(edge) = cfg
            .graph
            .edges_directed(node, petgraph::Direction::Outgoing)
            .find(|edge| edge.weight().site == branch.site && edge.weight().kind == kind)
        {
            blocks.insert(cfg.graph[edge.target()].id.clone());
        }
    }
    for call in facts
        .calls()
        .iter()
        .filter(|call| &call.function == function_id && scope.matches(&call.context))
    {
        blocks.insert(call.block.clone());
    }
    for conflict in facts.infeasible_paths().iter().filter(|conflict| {
        conflict.applied
            && conflict.function.as_ref() == Some(function_id)
            && scope.matches(&conflict.context)
    }) {
        for element in &conflict.elements {
            insert_infeasible_element_blocks(element, &mut blocks);
        }
        if let Some(cross) = &conflict.cross_function {
            for group in &cross.groups {
                blocks.insert(group.call_block.clone());
                blocks.insert(group.continuation.clone());
                insert_infeasible_element_blocks(&group.call_return, &mut blocks);
            }
            for slot in &cross.pattern {
                if let CrossFunctionSlot::Caller(element) = slot {
                    insert_infeasible_element_blocks(element, &mut blocks);
                }
            }
        }
        if let Some(InfeasibleScope::Loop { header }) = &conflict.scope {
            blocks.insert(header.clone());
        }
        let reset = match &conflict.enforcement {
            InfeasibleEnforcement::Automaton { reset } => Some(reset),
            InfeasibleEnforcement::CrossFunctionAutomaton => {
                conflict.cross_function.as_ref().map(|cross| &cross.reset)
            }
            InfeasibleEnforcement::PresenceAutomaton { .. }
            | InfeasibleEnforcement::CrossUnorderedPresence
            | InfeasibleEnforcement::Aggregate => None,
        };
        if let Some(
            OrderedReset::LoopEntry { header }
            | OrderedReset::LoopIteration { header }
            | OrderedReset::LoopSpecific { header, .. },
        ) = reset
            && let Some(loop_) = loop_analysis
                .get_or_insert_with(|| cfg.analyze_graph())
                .loops
                .iter()
                .find(|loop_| loop_.header == *header)
        {
            blocks.extend(loop_.blocks.iter().cloned());
            for backedge in &loop_.backedges {
                blocks.insert(backedge.from.clone());
                blocks.insert(backedge.to.clone());
            }
        }
    }
    blocks
}

#[allow(clippy::too_many_arguments)]
pub(super) fn partition_eligible(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    branch_prediction: Option<&BranchPredictionProfile>,
    pipeline_model: Option<&PipelineFunctionModel>,
) -> bool {
    if cfg.graph.node_count() > MAX_PARTITION_BLOCKS
        || analysis.blocked_by_unresolved
        || branch_prediction.is_some()
        || pipeline_model.is_some()
        || program.cache.is_some()
        || program.data_cache.is_some()
        || program.branch_prediction.is_some()
        || program.btb.is_some()
        || program.ras.is_some()
        || program.pipeline.is_some()
    {
        return false;
    }
    partition_facts_supported(facts, function_id, scope, true, true)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn try_solve_partitioned(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    branch_prediction: Option<&BranchPredictionProfile>,
    pipeline_model: Option<&PipelineFunctionModel>,
) -> Option<IpetOutcome> {
    if !partition_eligible(
        program,
        cfg,
        analysis,
        facts,
        function_id,
        scope,
        branch_prediction,
        pipeline_model,
    ) {
        return None;
    }
    let call_cycles_by_id: BTreeMap<BlockId, f64> = call_cycles
        .iter()
        .map(|(node, cycles)| (cfg.graph[*node].id.clone(), *cycles))
        .collect();
    let mut working = cfg.clone();
    let mut summaries: BTreeMap<BlockId, PartitionSummary> = BTreeMap::new();
    let mut regions = 0_u32;
    let mut summarized_blocks = 0_u32;
    let mut partial = false;
    let mut counter = 0_usize;
    let mut scan_steps = 0_usize;
    let fact_blocks = non_loop_fact_blocks(cfg, facts, function_id, scope);
    while regions < MAX_PARTITION_REGIONS {
        let Some(function_entry) = working.entry else {
            break;
        };
        let working_analysis = working.analyze_graph();
        let Some(region) = select_partition_region(
            &working,
            &working_analysis,
            function_entry,
            &fact_blocks,
            &mut scan_steps,
        ) else {
            break;
        };
        let local = solve_partition_region(
            &working,
            &region,
            &call_cycles_by_id,
            facts,
            function_id,
            scope,
            counter,
        )?;
        partial |= local.partial;
        let counts_per_entry = expand_partition_counts(&local.block_counts, &summaries);
        let hidden_originals = region
            .blocks
            .iter()
            .filter(|node| !summaries.contains_key(&working.graph[**node].id))
            .count();
        summarized_blocks =
            summarized_blocks.saturating_add(u32::try_from(hidden_originals).unwrap_or(u32::MAX));
        let macro_id = BlockId::new(format!("bb:partition:{counter}"));
        let cost_per_entry = local.objective;
        if !replace_region(&mut working, &region, &macro_id, cost_per_entry, counter) {
            return None;
        }
        summaries.insert(macro_id, PartitionSummary { counts_per_entry });
        regions = regions.saturating_add(1);
        counter = counter.saturating_add(1);
    }
    if regions == 0 {
        return None;
    }
    let final_entry = working.entry?;
    let automata: Vec<_> = ordered_automata(facts, function_id, scope)
        .into_iter()
        .filter(|automaton| ordered_automaton_possible(cfg, facts, scope, automaton))
        .collect();
    let cross: Vec<_> = cross_function_constraints(facts, function_id, scope)
        .into_iter()
        .filter(|cross| specific_iteration_possible(cfg, facts, scope, cross))
        .collect();
    let (final_status, final_objective, final_counts, final_partial) = if automata.is_empty()
        && cross.is_empty()
    {
        let result = solve_simple_ipet(
            &working,
            final_entry,
            &call_cycles_by_id,
            facts,
            function_id,
            scope,
        )
        .ok()?;
        (
            result.status,
            result.objective,
            result.block_counts,
            result.partial,
        )
    } else {
        let final_analysis = working.analyze_graph();
        let final_reachable: BTreeSet<NodeIndex> = working
            .blocks_by_address
            .values()
            .copied()
            .filter(|node| final_analysis.reachable.contains(&working.graph[*node].id))
            .collect();
        if final_reachable.is_empty() {
            return None;
        }
        let final_loops = build_loops(&working, final_entry, &final_analysis, facts, scope).ok()?;
        let final_call_cycles: BTreeMap<NodeIndex, f64> = working
            .blocks_by_address
            .values()
            .filter_map(|node| {
                call_cycles_by_id
                    .get(&working.graph[*node].id)
                    .map(|cycles| (*node, *cycles))
            })
            .collect();
        let outcome = if cross.is_empty() {
            solve_function_with_automata(
                &working,
                final_entry,
                &final_reachable,
                &final_call_cycles,
                facts,
                function_id,
                scope,
                &final_loops,
                &automata,
                &[],
                &BTreeMap::new(),
                &CachePersistenceModels::default(),
                None,
            )
        } else {
            solve_function_with_cross_function_automata(
                program,
                &working,
                final_entry,
                &final_reachable,
                &final_call_cycles,
                facts,
                function_id,
                scope,
                &final_loops,
                &automata,
                &[],
                &cross,
                &[],
                &BTreeMap::new(),
                &CachePersistenceModels::default(),
                None,
            )
        }
        .ok()?;
        let block_counts = outcome
            .solution
            .blocks
            .iter()
            .map(|block| (block.block.clone(), block.executions))
            .collect();
        (
            outcome.solution.status,
            outcome.solution.objective,
            block_counts,
            outcome.partial,
        )
    };
    partial |= final_partial;
    let counts = expand_partition_counts(&final_counts, &summaries);
    let mut address_by_id: BTreeMap<BlockId, u64> = BTreeMap::new();
    for (address, node) in &cfg.blocks_by_address {
        address_by_id.insert(cfg.graph[*node].id.clone(), *address);
    }
    let mut ordered_counts: Vec<(BlockId, u64)> =
        counts.into_iter().filter(|(_, count)| *count > 0).collect();
    ordered_counts.sort_by_key(|(id, _)| address_by_id.get(id).copied().unwrap_or(u64::MAX));
    let blocks = ordered_counts
        .into_iter()
        .map(|(block, executions)| CfgIpetBlockCount { block, executions })
        .collect();
    let mut caveats = vec![
        "Branch-entry SESE regions are solved locally with an entry count of one, replaced bottom-up by a per-entry cost block, and expanded when the parent model assigns executions to that block. Block execution counts are reconstructed from the per-entry region solutions.".to_owned(),
        "Partitioning is used only for functions without instruction/data-cache, pipeline, branch-prediction, BTB or RAS state models. Supported branch/call facts and infeasible-path constraints are enforced by the final model; ordered automata with loop resets also keep their reset loop monolithic, and cross-function constraints keep all call-group boundaries and caller-side pattern blocks monolithic. Regions that touch any referenced block are left monolithic.".to_owned(),
    ];
    if let Some(caveat) = call_site_partition_caveat(scope) {
        caveats.push(caveat);
    }
    if let Some(caveat) = recovered_call_partition_caveat(cfg) {
        caveats.push(caveat);
    }
    let partitioning = CfgIpetPartitioningInfo {
        model: PARTITION_MODEL.to_owned(),
        regions,
        summarized_blocks,
        caveats,
    };
    Some(IpetOutcome {
        solution: CfgIpetSolution {
            solver: SOLVER_NAME.to_owned(),
            status: final_status,
            objective: final_objective,
            partitioning: Some(partitioning),
            cache_model: None,
            cache_conflicts: None,
            cache_ccg: None,
            pipeline_model: None,
            branch_model: None,
            btb_model: None,
            ras_model: None,
            blocks,
        },
        partial,
        prediction_exit_costs: BTreeMap::new(),
    })
}

pub(super) fn select_partition_region(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    function_entry: NodeIndex,
    fact_blocks: &BTreeSet<BlockId>,
    scan_steps: &mut usize,
) -> Option<PartitionRegion> {
    let node_by_id = partition_nodes_by_id(cfg);
    let mut candidates = Vec::new();
    for entry in partition_branch_nodes(cfg, analysis, &node_by_id) {
        if let Some(region) = partition_region_for_entry(
            cfg,
            analysis,
            &node_by_id,
            entry,
            function_entry,
            fact_blocks,
            scan_steps,
        ) {
            candidates.push(region);
        }
    }
    candidates.sort_by_key(|region| {
        (
            region.blocks.len(),
            cfg.graph[region.entry].address,
            region.entry.index(),
        )
    });
    candidates.into_iter().next()
}

pub(super) fn partition_nodes_by_id(cfg: &FunctionCfg) -> BTreeMap<BlockId, NodeIndex> {
    cfg.blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect()
}

pub(super) fn partition_branch_nodes(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    node_by_id: &BTreeMap<BlockId, NodeIndex>,
) -> Vec<NodeIndex> {
    let mut branch_nodes: Vec<NodeIndex> = analysis
        .reachable
        .iter()
        .filter_map(|id| node_by_id.get(id).copied())
        .collect();
    branch_nodes.sort_by_key(|node| (cfg.graph[*node].address, node.index()));
    branch_nodes
}

pub(super) fn partition_region_for_entry(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    node_by_id: &BTreeMap<BlockId, NodeIndex>,
    entry: NodeIndex,
    function_entry: NodeIndex,
    fact_blocks: &BTreeSet<BlockId>,
    scan_steps: &mut usize,
) -> Option<PartitionRegion> {
    *scan_steps = scan_steps.saturating_add(1);
    if *scan_steps > MAX_PARTITION_SCAN_STEPS {
        return None;
    }
    let targets: BTreeSet<NodeIndex> = cfg
        .graph
        .edges_directed(entry, petgraph::Direction::Outgoing)
        .map(|edge| edge.target())
        .collect();
    if targets.len() < 2 {
        return None;
    }
    let entry_id = &cfg.graph[entry].id;
    let exit_id = analysis.immediate_post_dominators.get(entry_id)?;
    let exit = *node_by_id.get(exit_id)?;
    if exit == entry || exit == function_entry || exit_id == entry_id {
        return None;
    }
    let mut blocks = BTreeSet::new();
    for id in &analysis.reachable {
        *scan_steps = scan_steps.saturating_add(1);
        if *scan_steps > MAX_PARTITION_SCAN_STEPS {
            return None;
        }
        if id == exit_id {
            continue;
        }
        let Some(&node) = node_by_id.get(id) else {
            continue;
        };
        let dominated = analysis
            .dominators
            .get(id)
            .is_some_and(|set| set.contains(entry_id));
        let postdominated = analysis
            .post_dominators
            .get(id)
            .is_some_and(|set| set.contains(exit_id));
        if dominated && postdominated {
            blocks.insert(node);
        }
    }
    if blocks.len() < 2 || !blocks.contains(&entry) {
        return None;
    }
    *scan_steps = scan_steps.saturating_add(blocks.len().saturating_mul(4));
    if *scan_steps > MAX_PARTITION_SCAN_STEPS {
        return None;
    }
    if !valid_partition_region(cfg, analysis, &blocks, entry, exit, function_entry) {
        return None;
    }
    if blocks
        .iter()
        .any(|node| fact_blocks.contains(&cfg.graph[*node].id))
    {
        return None;
    }
    Some(PartitionRegion {
        entry,
        exit,
        blocks,
    })
}

pub(super) fn collect_state_partition_candidates(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    function_entry: NodeIndex,
    fact_blocks: &BTreeSet<BlockId>,
    scan_steps: &mut usize,
) -> Vec<PartitionRegion> {
    let node_by_id = partition_nodes_by_id(cfg);
    let mut candidates = Vec::new();
    for entry in partition_branch_nodes(cfg, analysis, &node_by_id) {
        if let Some(region) = partition_region_for_entry(
            cfg,
            analysis,
            &node_by_id,
            entry,
            function_entry,
            fact_blocks,
            scan_steps,
        ) && state_partition_region_allowed(cfg, analysis, &region)
        {
            candidates.push(region);
        }
    }
    candidates.sort_by(|left, right| {
        right
            .blocks
            .len()
            .cmp(&left.blocks.len())
            .then_with(|| {
                cfg.graph[left.entry]
                    .address
                    .cmp(&cfg.graph[right.entry].address)
            })
            .then_with(|| left.entry.index().cmp(&right.entry.index()))
    });
    candidates
}

pub(super) fn state_partition_region_allowed(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    region: &PartitionRegion,
) -> bool {
    let block_ids: BTreeSet<BlockId> = region
        .blocks
        .iter()
        .map(|node| cfg.graph[*node].id.clone())
        .collect();
    if analysis.loops.iter().any(|loop_| {
        block_ids.contains(&loop_.header)
            || loop_.latches.iter().any(|latch| block_ids.contains(latch))
    }) {
        return false;
    }
    let exit_id = &cfg.graph[region.exit].id;
    !analysis.loops.iter().any(|loop_| &loop_.header == exit_id)
}

pub(super) fn valid_partition_region(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    blocks: &BTreeSet<NodeIndex>,
    entry: NodeIndex,
    exit: NodeIndex,
    function_entry: NodeIndex,
) -> bool {
    let block_ids: BTreeSet<BlockId> = blocks
        .iter()
        .map(|node| cfg.graph[*node].id.clone())
        .collect();
    let mut external_incoming = 0_u32;
    let mut boundary_exits = 0_u32;
    for node in blocks {
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Incoming)
        {
            if !blocks.contains(&edge.source()) {
                if *node != entry || edge.source() == exit {
                    return false;
                }
                external_incoming = external_incoming.saturating_add(1);
            }
        }
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Outgoing)
        {
            if !blocks.contains(&edge.target()) {
                if edge.target() != exit {
                    return false;
                }
                boundary_exits = boundary_exits.saturating_add(1);
            }
        }
    }
    if (external_incoming == 0 && entry != function_entry) || boundary_exits == 0 {
        return false;
    }
    for loop_ in &analysis.loops {
        if !loop_.blocks.iter().any(|block| block_ids.contains(block)) {
            continue;
        }
        let controls_loop = block_ids.contains(&loop_.header)
            || loop_.latches.iter().any(|latch| block_ids.contains(latch));
        if controls_loop && !loop_.blocks.iter().all(|block| block_ids.contains(block)) {
            return false;
        }
    }
    true
}

pub(super) fn solve_partition_region(
    cfg: &FunctionCfg,
    region: &PartitionRegion,
    call_cycles: &BTreeMap<BlockId, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    counter: usize,
) -> Option<SimpleIpetResult> {
    let mut nodes: Vec<NodeIndex> = region.blocks.iter().copied().collect();
    nodes.sort_by_key(|node| (cfg.graph[*node].address, node.index()));
    let mut graph = StableDiGraph::new();
    let mut node_map: BTreeMap<NodeIndex, NodeIndex> = BTreeMap::new();
    let mut blocks_by_address: BTreeMap<u64, NodeIndex> = BTreeMap::new();
    for node in &nodes {
        let block = cfg.graph[*node].clone();
        let address = block.address;
        let new_node = graph.add_node(block);
        node_map.insert(*node, new_node);
        blocks_by_address.insert(address, new_node);
    }
    let dummy_address = unique_address(&blocks_by_address, u64::MAX, counter);
    let dummy_id = BlockId::new(format!("bb:partition-exit:{counter}"));
    let dummy = CfgBlock {
        id: dummy_id.clone(),
        address: dummy_address,
        size: 0,
        instructions: Vec::new(),
        calls: Vec::new(),
        cycles: Some(CostRange::exact(0.0)),
        cache: None,
        data_cache: None,
        branch_prediction: None,
        btb: None,
        ras: None,
        data_memory: None,
        multicore: None,
        terminator: CfgTerminator::Return,
    };
    let dummy_node = graph.add_node(dummy);
    blocks_by_address.insert(dummy_address, dummy_node);
    for node in &nodes {
        let source = *node_map.get(node)?;
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Outgoing)
        {
            let target = if region.blocks.contains(&edge.target()) {
                *node_map.get(&edge.target())?
            } else if edge.target() == region.exit {
                dummy_node
            } else {
                return None;
            };
            graph.add_edge(source, target, edge.weight().clone());
        }
    }
    let entry = *node_map.get(&region.entry)?;
    let region_cfg = FunctionCfg {
        entry: Some(entry),
        graph,
        blocks_by_address,
        recovered_calls: Vec::new(),
        referenced_addresses: Vec::new(),
    };
    let mut result =
        solve_simple_ipet(&region_cfg, entry, call_cycles, facts, function_id, scope).ok()?;
    result.block_counts.remove(&dummy_id);
    Some(result)
}

pub(super) fn replace_region(
    cfg: &mut FunctionCfg,
    region: &PartitionRegion,
    macro_id: &BlockId,
    cost_per_entry: f64,
    counter: usize,
) -> bool {
    let mut incoming: Vec<(NodeIndex, CfgEdge)> = Vec::new();
    let mut boundary_exits = 0_u32;
    for node in &region.blocks {
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Incoming)
        {
            if !region.blocks.contains(&edge.source()) {
                incoming.push((edge.source(), edge.weight().clone()));
            }
        }
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Outgoing)
        {
            if !region.blocks.contains(&edge.target()) {
                if edge.target() != region.exit {
                    return false;
                }
                boundary_exits = boundary_exits.saturating_add(1);
            }
        }
    }
    let is_function_entry = cfg.entry == Some(region.entry);
    if (incoming.is_empty() && !is_function_entry) || boundary_exits == 0 {
        return false;
    }
    let removed_addresses: Vec<u64> = region
        .blocks
        .iter()
        .map(|node| cfg.graph[*node].address)
        .collect();
    for node in &region.blocks {
        cfg.graph.remove_node(*node);
    }
    for address in removed_addresses {
        cfg.blocks_by_address.remove(&address);
    }
    let address = unique_address(&cfg.blocks_by_address, u64::MAX, counter);
    let macro_block = CfgBlock {
        id: macro_id.clone(),
        address,
        size: 0,
        instructions: Vec::new(),
        calls: Vec::new(),
        cycles: Some(CostRange::exact(cost_per_entry)),
        cache: None,
        data_cache: None,
        branch_prediction: None,
        btb: None,
        ras: None,
        data_memory: None,
        multicore: None,
        terminator: CfgTerminator::Fallthrough,
    };
    let node = cfg.graph.add_node(macro_block);
    cfg.blocks_by_address.insert(address, node);
    if is_function_entry {
        cfg.entry = Some(node);
    }
    for (source, weight) in incoming {
        cfg.graph.add_edge(source, node, weight);
    }
    cfg.graph.add_edge(
        node,
        region.exit,
        CfgEdge {
            kind: CfgEdgeKind::Fallthrough,
            site: address,
            conditional: false,
        },
    );
    true
}

pub(super) fn unique_address(
    blocks_by_address: &BTreeMap<u64, NodeIndex>,
    start: u64,
    offset: usize,
) -> u64 {
    let mut candidate = start.saturating_sub(u64::try_from(offset).unwrap_or(u64::MAX));
    while blocks_by_address.contains_key(&candidate) {
        candidate = candidate.saturating_sub(1);
    }
    candidate
}

pub(super) fn expand_partition_counts(
    counts: &BTreeMap<BlockId, u64>,
    summaries: &BTreeMap<BlockId, PartitionSummary>,
) -> BTreeMap<BlockId, u64> {
    let mut expanded: BTreeMap<BlockId, u64> = BTreeMap::new();
    for (block, count) in counts {
        if let Some(summary) = summaries.get(block) {
            for (original, per_entry) in &summary.counts_per_entry {
                let scaled = per_entry.saturating_mul(*count);
                let total = expanded.entry(original.clone()).or_default();
                *total = total.saturating_add(scaled);
            }
        } else {
            let total = expanded.entry(block.clone()).or_default();
            *total = total.saturating_add(*count);
        }
    }
    expanded
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub(super) fn solve_simple_ipet(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    call_cycles: &BTreeMap<BlockId, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Result<SimpleIpetResult, IpetError> {
    let analysis = cfg.analyze_graph();
    let reachable_nodes: BTreeSet<NodeIndex> = cfg
        .blocks_by_address
        .values()
        .copied()
        .filter(|node| analysis.reachable.contains(&cfg.graph[*node].id))
        .collect();
    if reachable_nodes.is_empty() {
        return Err(IpetError::Unknown("no-reachable-blocks".to_owned()));
    }
    if reachable_nodes
        .iter()
        .any(|node| cfg.graph[*node].cycles.is_none())
    {
        return Err(IpetError::Unknown("missing-block-timing".to_owned()));
    }
    let loops = build_loops(cfg, entry, &analysis, facts, scope)?;
    let mut nodes: Vec<NodeIndex> = reachable_nodes.iter().copied().collect();
    nodes.sort_by_key(|node| (cfg.graph[*node].address, node.index()));
    let mut vars = ProblemVariables::new();
    let mut block_vars: BTreeMap<NodeIndex, Variable> = BTreeMap::new();
    for node in &nodes {
        block_vars.insert(*node, vars.add(good_lp::variable().integer().min(0.0)));
    }
    let mut edges: Vec<(EdgeIndex, NodeIndex, NodeIndex, u64)> = cfg
        .graph
        .edge_references()
        .filter(|edge| {
            reachable_nodes.contains(&edge.source()) && reachable_nodes.contains(&edge.target())
        })
        .map(|edge| (edge.id(), edge.source(), edge.target(), edge.weight().site))
        .collect();
    edges.sort_by_key(|(_, source, target, site)| {
        (
            cfg.graph[*source].address,
            cfg.graph[*target].address,
            *site,
        )
    });
    let mut edge_vars: BTreeMap<EdgeIndex, Variable> = BTreeMap::new();
    for (id, _, _, _) in &edges {
        edge_vars.insert(*id, vars.add(good_lp::variable().integer().min(0.0)));
    }
    let mut loop_exit_vars: BTreeMap<NodeIndex, Variable> = BTreeMap::new();
    for loop_ in &loops {
        if !loop_.has_exit && !loop_exit_vars.contains_key(&loop_.header) {
            loop_exit_vars.insert(
                loop_.header,
                vars.add(good_lp::variable().integer().min(0.0)),
            );
        }
    }
    if block_vars
        .len()
        .saturating_add(edge_vars.len())
        .saturating_add(loop_exit_vars.len())
        > MAX_MODEL_VARIABLES
    {
        return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
    }
    if !block_vars.contains_key(&entry) {
        return Err(IpetError::Unknown("entry-unreachable".to_owned()));
    }
    let mut objective = Expression::from(0.0);
    for (node, variable) in &block_vars {
        let block = &cfg.graph[*node];
        let cycles = block.cycles.expect("checked block timing");
        let call_cycles = call_cycles.get(&block.id).copied().unwrap_or(0.0);
        objective += *variable * (cycles.max + call_cycles);
    }
    let mut model_constraints =
        constraints(cfg, entry, &loops, &block_vars, &edge_vars, &loop_exit_vars);
    for loop_ in &loops {
        if loop_.has_exit
            && let Some(min_bound) = loop_.min_bound
            && min_bound > 0
            && let Some(&header_var) = block_vars.get(&loop_.header)
        {
            let mut entry_flow = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
            for edge_id in &loop_.entry_edges {
                if let Some(&edge_var) = edge_vars.get(edge_id) {
                    entry_flow += edge_var;
                }
            }
            model_constraints.push(constraint::geq(
                Expression::from(header_var) - entry_flow * f64::from(min_bound),
                0.0,
            ));
        }
    }
    model_constraints.extend(non_loop_constraints(
        cfg,
        &block_vars,
        &edge_vars,
        facts,
        function_id,
        scope,
    ));
    model_constraints.extend(infeasible_path_constraints(
        cfg,
        &block_vars,
        &edge_vars,
        facts,
        function_id,
        scope,
        &mut vars,
    ));
    let model = vars.maximise(objective.clone()).using(ipet_solver);
    let solution = model
        .with_all(model_constraints)
        .solve()
        .map_err(|error| match error {
            good_lp::ResolutionError::Unbounded => {
                IpetError::Unbounded("ipet-unbounded".to_owned())
            }
            other => IpetError::Unknown(format!("ipet-solver: {other}")),
        })?;
    let status = match solution.status() {
        SolutionStatus::Optimal => "optimal",
        SolutionStatus::TimeLimit => "time-limit",
        SolutionStatus::GapLimit => "gap-limit",
    };
    let mut partial = status != "optimal" || loops.iter().any(|loop_| !loop_.has_exit);
    let mut block_counts = BTreeMap::new();
    for (node, variable) in &block_vars {
        let value = solution.value(*variable);
        let rounded = value.round();
        if (value - rounded).abs() > 1e-4 {
            partial = true;
        }
        if rounded >= f64::from(i32::MAX) {
            return Err(IpetError::Unbounded(
                "ipet-solver-bound-saturated".to_owned(),
            ));
        }
        if rounded > 0.0 {
            block_counts.insert(cfg.graph[*node].id.clone(), rounded as u64);
        }
    }
    let objective = solution.eval(&objective);
    if !objective.is_finite() || objective < 0.0 {
        return Err(IpetError::Unknown("ipet-objective-not-finite".to_owned()));
    }
    Ok(SimpleIpetResult {
        objective,
        status: status.to_owned(),
        partial,
        block_counts,
    })
}

pub(super) fn objective(
    cfg: &FunctionCfg,
    block_vars: &BTreeMap<NodeIndex, Variable>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    cache_persistence: &CachePersistenceModels,
    cache_ccg: Option<&CcgModel>,
) -> Expression {
    let mut objective = Expression::from(0.0);
    for (node, var) in block_vars {
        let base = cache_persistence_base_cost(
            &cfg.graph[*node],
            *node,
            call_cycles,
            cache_persistence,
            cache_ccg,
        );
        objective += *var * base;
    }
    objective
}

pub(super) struct LoopModel {
    pub(super) header: NodeIndex,
    pub(super) blocks: Vec<NodeIndex>,
    pub(super) bound: u32,
    pub(super) min_bound: Option<u32>,
    pub(super) has_exit: bool,
    pub(super) is_entry: bool,
    pub(super) entry_edges: Vec<EdgeIndex>,
}

pub(super) fn build_loops(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    facts: &FlowFacts,
    scope: FactScope<'_>,
) -> Result<Vec<LoopModel>, IpetError> {
    let loop_blocks: BTreeSet<BlockId> = analysis
        .loops
        .iter()
        .flat_map(|loop_| loop_.blocks.iter().cloned())
        .collect();
    for scc in &analysis.sccs {
        if scc.cyclic
            && scc.reachable
            && !scc.blocks.iter().all(|block| loop_blocks.contains(block))
        {
            return Err(IpetError::Unbounded("unsupported-cycle".to_owned()));
        }
    }
    if has_irreducible_cycle(cfg, analysis) {
        return Err(IpetError::Unbounded(
            "unsupported-irreducible-cycle".to_owned(),
        ));
    }

    let node_by_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let mut loops = Vec::new();
    for loop_ in &analysis.loops {
        if !analysis.reachable.contains(&loop_.header) {
            continue;
        }
        let Some(&header) = node_by_id.get(&loop_.header) else {
            return Err(IpetError::Unknown("loop-header-missing".to_owned()));
        };
        let header_address = cfg.graph[header].address;
        let bound = match scope {
            FactScope::Context(context) => facts.bound_for_context(header_address, context),
            FactScope::Insensitive => facts.bound_for(header_address),
        };
        let Some(bound) = bound else {
            return Err(IpetError::Unbounded(format!(
                "loop-unbounded:0x{header_address:x}"
            )));
        };
        let min_bound = facts.loop_min_bound(header_address, scope);
        let loop_set: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
        let has_exit = cfg.graph.edge_references().any(|edge| {
            loop_set.contains(&cfg.graph[edge.source()].id)
                && !loop_set.contains(&cfg.graph[edge.target()].id)
                && analysis.reachable.contains(&cfg.graph[edge.target()].id)
        });
        if !has_exit && !facts.bound_nonterminating_loops() {
            return Err(IpetError::Unbounded(format!(
                "non-terminating-loop:0x{header_address:x}"
            )));
        }
        let entry_edges: Vec<EdgeIndex> = cfg
            .graph
            .edges_directed(header, petgraph::Direction::Incoming)
            .filter(|edge| !loop_set.contains(&cfg.graph[edge.source()].id))
            .map(|edge| edge.id())
            .collect();
        let blocks: Vec<NodeIndex> = loop_
            .blocks
            .iter()
            .filter_map(|block| node_by_id.get(block).copied())
            .collect();
        loops.push(LoopModel {
            header,
            blocks,
            bound,
            min_bound,
            has_exit,
            is_entry: header == entry,
            entry_edges,
        });
    }
    Ok(loops)
}

/// Returns `true` when removing every natural-loop backedge still leaves a
/// cycle. Such a cycle is not covered by a loop-bound constraint, so IPET
/// cannot derive a finite bound from the configured flow facts.
pub(super) fn has_irreducible_cycle(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
) -> bool {
    let mut graph = DiGraph::<(), ()>::new();
    let mut nodes: BTreeMap<BlockId, NodeIndex> = BTreeMap::new();
    for block in &analysis.reachable {
        nodes.insert(block.clone(), graph.add_node(()));
    }
    let backedges: BTreeSet<(BlockId, BlockId)> = analysis
        .loops
        .iter()
        .flat_map(|loop_| {
            loop_
                .backedges
                .iter()
                .map(|edge| (edge.from.clone(), edge.to.clone()))
        })
        .collect();
    for edge in cfg.graph.edge_references() {
        let source = &cfg.graph[edge.source()].id;
        let target = &cfg.graph[edge.target()].id;
        let (Some(&source_node), Some(&target_node)) = (nodes.get(source), nodes.get(target))
        else {
            continue;
        };
        if backedges.contains(&(source.clone(), target.clone())) {
            continue;
        }
        graph.add_edge(source_node, target_node, ());
    }
    petgraph::algo::is_cyclic_directed(&graph)
}

pub(super) fn constraints(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    loops: &[LoopModel],
    block_vars: &BTreeMap<NodeIndex, Variable>,
    edge_vars: &BTreeMap<EdgeIndex, Variable>,
    loop_exit_vars: &BTreeMap<NodeIndex, Variable>,
) -> Vec<good_lp::Constraint> {
    let mut constraints = Vec::new();
    for (node, var) in block_vars {
        let x = Expression::from(*var);
        let mut incoming = Expression::from(0.0);
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Incoming)
        {
            if let Some(edge_var) = edge_vars.get(&edge.id()) {
                incoming += *edge_var;
            }
        }
        if *node == entry {
            constraints.push(constraint::eq(x.clone() - incoming, 1.0));
        } else {
            constraints.push(constraint::eq(x.clone() - incoming, 0.0));
        }
        let mut outgoing = Expression::from(0.0);
        let mut has_outgoing = false;
        for edge in cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Outgoing)
        {
            if let Some(edge_var) = edge_vars.get(&edge.id()) {
                outgoing += *edge_var;
                has_outgoing = true;
            }
        }
        if let Some(exit_var) = loop_exit_vars.get(node) {
            outgoing += *exit_var;
            has_outgoing = true;
        }
        if has_outgoing {
            constraints.push(constraint::eq(x - outgoing, 0.0));
        }
    }

    for loop_ in loops {
        let Some(&header_var) = block_vars.get(&loop_.header) else {
            continue;
        };
        let mut entry_flow = Expression::from(0.0);
        if loop_.is_entry {
            entry_flow += 1.0;
        }
        for edge_id in &loop_.entry_edges {
            if let Some(edge_var) = edge_vars.get(edge_id) {
                entry_flow += *edge_var;
            }
        }
        let lhs = Expression::from(header_var) - entry_flow * f64::from(loop_.bound);
        constraints.push(constraint::leq(lhs, 0.0));
    }
    constraints
}
