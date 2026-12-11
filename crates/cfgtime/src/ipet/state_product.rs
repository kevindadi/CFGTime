//! Microarchitectural state-product ILP models (cache, pipeline, branch, BTB, RAS).

use super::{
    BTreeMap, BTreeSet, BlockId, BranchOutcome, BranchPredictionProfile, BtbGeometry, BtbState,
    CacheGeometry, CacheState, CcgApplication, CcgModel, Cell, CfgBlock, CfgCacheCcgInfo,
    CfgCacheConflictGraphInfo, CfgCachePersistenceInfo, CfgIpetBlockCount, CfgIpetPartitioningInfo,
    CfgIpetSolution, CostRange, EdgeIndex, EdgeRef, Expression, FactScope, FlowFacts, FunctionCfg,
    FunctionId, IntoEdgeReferences, IpetError, IpetOutcome, LoopModel, MAX_AUTOMATON_EDGES,
    MAX_AUTOMATON_NODES, MAX_MODEL_VARIABLES, MAX_PARTITION_BLOCKS, MAX_PARTITION_REGIONS,
    MAX_STATE_PARTITION_ENTRY_STATES, MAX_STATE_PARTITION_EXIT_STATES,
    MAX_STATE_PARTITION_LOCAL_NODES, NodeIndex, PartitionRegion, PersistenceAnalysis,
    PersistenceRegion, PipelineFunctionModel, PipelineState, PredictorModel, PredictorState,
    ProblemVariables, ProgramCfg, RasState, RefCell, SOLVER_NAME, STATE_PARTITION_MODEL, Solution,
    SolutionStatus, SolverModel, Variable, VecDeque, aggregate_conflict_constraints, build_loops,
    cache_persistence, call_site_partition_caveat, collect_state_partition_candidates,
    conditional_branch, constraint, data_accesses, instruction_accesses, ipet_solver,
    non_loop_fact_blocks, partition_facts_supported, probes_btb, recovered_call_partition_caveat,
    simulate,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct CacheIpetModel {
    pub(super) geometry: CacheGeometry,
    pub(super) write_allocate: bool,
    pub(super) miss_penalty: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CacheIpetModels {
    pub(super) instruction: Option<CacheIpetModel>,
    pub(super) data: Option<CacheIpetModel>,
}

impl CacheIpetModels {
    pub(super) fn is_empty(&self) -> bool {
        self.instruction.is_none() && self.data.is_none()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PersistenceCacheKind {
    Instruction,
    Data,
}

#[derive(Clone)]
pub(super) struct CachePersistenceIpetModel {
    pub(super) kind: PersistenceCacheKind,
    pub(super) geometry: CacheGeometry,
    pub(super) write_allocate: bool,
    pub(super) miss_penalty: u32,
    pub(super) analysis: cache_persistence::PersistenceAnalysis,
}

#[derive(Clone, Default)]
pub(super) struct CachePersistenceModels {
    pub(super) instruction: Option<CachePersistenceIpetModel>,
    pub(super) data: Option<CachePersistenceIpetModel>,
}

impl CachePersistenceModels {
    pub(super) fn is_empty(&self) -> bool {
        self.instruction.is_none() && self.data.is_none()
    }

    pub(super) fn has_regions(&self) -> bool {
        self.instruction
            .as_ref()
            .is_some_and(|model| !model.analysis.is_empty())
            || self
                .data
                .as_ref()
                .is_some_and(|model| !model.analysis.is_empty())
    }
}

pub(super) fn cache_model_name(
    ccg: bool,
    conflicts: usize,
    models: &CachePersistenceModels,
) -> Option<String> {
    if ccg {
        Some("ccg".to_owned())
    } else if conflicts > 0 {
        Some("conflict-graph".to_owned())
    } else if models.has_regions() {
        Some("line-split".to_owned())
    } else {
        None
    }
}

pub(super) fn cache_ccg_info(application: &CcgApplication) -> CfgCacheCcgInfo {
    CfgCacheCcgInfo {
        model: "instruction-ccg-lru".to_owned(),
        sets: u32::try_from(application.sets).unwrap_or(u32::MAX),
        nodes: u32::try_from(application.nodes).unwrap_or(u32::MAX),
        edges: u32::try_from(application.edges).unwrap_or(u32::MAX),
        constraints: u32::try_from(application.constraints).unwrap_or(u32::MAX),
        caveats: vec![
            "CCG flow guarantees a hit only when the immediate previous access in the same cache set is the same line; hits from other ways, call boundaries and unresolved control flow are not modeled."
                .to_owned(),
        ],
    }
}

pub(super) fn cache_conflict_info(
    sets: usize,
    lines: usize,
    constraints: usize,
) -> Option<CfgCacheConflictGraphInfo> {
    (constraints > 0).then(|| CfgCacheConflictGraphInfo {
        model: "line-conflict-graph".to_owned(),
        sets: u32::try_from(sets).unwrap_or(u32::MAX),
        lines: u32::try_from(lines).unwrap_or(u32::MAX),
        constraints: u32::try_from(constraints).unwrap_or(u32::MAX),
        caveats: vec![
            "Conflict bounds allow one miss per loop entry plus one potential eviction per access to another line in the same cache set; associativity and access ordering are over-approximated."
                .to_owned(),
        ],
    })
}

pub(super) struct BranchIpetModel {
    pub(super) predictor: PredictorModel,
}

impl BranchIpetModel {
    pub(super) fn penalty(&self) -> f64 {
        f64::from(self.predictor.mispredict_penalty())
    }
}

/// Branch cost and possible predictor exit states for one callee invocation.
#[derive(Clone, Debug)]
pub(super) struct BranchEffect {
    pub(super) exits: BTreeMap<PredictorState, f64>,
}

pub(super) const MAX_BRANCH_EFFECTS: usize = 4_096;
pub(super) const MAX_BRANCH_EXIT_STATES: usize = 256;

/// Interprocedural predictor-state summaries.
///
/// Each summary is computed lazily for a concrete entry predictor state. It
/// runs the callee's branch-only IPET model (zero base costs) and recursively
/// applies callee summaries at nested call sites. Each possible exit state
/// keeps the maximum branch cost of the callee paths that reach it.
pub(super) struct BranchInterprocModel {
    pub(super) program: ProgramCfg,
    pub(super) facts: FlowFacts,
    pub(super) profile: BranchPredictionProfile,
    pub(super) index_by_id: BTreeMap<FunctionId, usize>,
    pub(super) cache: RefCell<BTreeMap<(FunctionId, PredictorState), Option<BranchEffect>>>,
    pub(super) visiting: RefCell<BTreeSet<FunctionId>>,
    pub(super) effects: Cell<usize>,
}

impl BranchInterprocModel {
    pub(super) fn new(
        program: &ProgramCfg,
        facts: &FlowFacts,
        profile: &BranchPredictionProfile,
    ) -> Self {
        let index_by_id = program
            .functions
            .iter()
            .enumerate()
            .map(|(index, function)| (function.id.clone(), index))
            .collect();
        Self {
            program: program.clone(),
            facts: facts.clone(),
            profile: profile.clone(),
            index_by_id,
            cache: RefCell::new(BTreeMap::new()),
            visiting: RefCell::new(BTreeSet::new()),
            effects: Cell::new(0),
        }
    }

    pub(super) fn effect(
        &self,
        function: &FunctionId,
        state: &PredictorState,
    ) -> Option<BranchEffect> {
        let key = (function.clone(), state.clone());
        if let Some(cached) = self.cache.borrow().get(&key) {
            return cached.clone();
        }
        if self.effects.get() >= MAX_BRANCH_EFFECTS
            || !self.visiting.borrow_mut().insert(function.clone())
        {
            return None;
        }
        let effect = self.compute_effect(function, state);
        self.visiting.borrow_mut().remove(function);
        if effect.is_some() {
            self.effects.set(self.effects.get().saturating_add(1));
        }
        self.cache.borrow_mut().insert(key, effect.clone());
        effect
    }

    pub(super) fn compute_effect(
        &self,
        function_id: &FunctionId,
        state: &PredictorState,
    ) -> Option<BranchEffect> {
        let index = *self.index_by_id.get(function_id)?;
        let function = self.program.functions.get(index)?;
        let entry = function.cfg.entry?;
        let analysis = crate::cfg_graph::analyze(&function.cfg);
        let reachable_nodes: BTreeSet<NodeIndex> = function
            .cfg
            .blocks_by_address
            .values()
            .copied()
            .filter(|node| analysis.reachable.contains(&function.cfg.graph[*node].id))
            .collect();
        if reachable_nodes.is_empty() {
            return None;
        }
        let loops = build_loops(
            &function.cfg,
            entry,
            &analysis,
            &self.facts,
            FactScope::Insensitive,
        )
        .ok()?;
        let branch =
            build_branch_ipet_model(Some(&self.profile), &function.cfg, &reachable_nodes, true)?;
        let mut branch_cfg = function.cfg.clone();
        for block in branch_cfg.graph.node_weights_mut() {
            block.cycles = Some(CostRange::exact(0.0));
        }
        let outcome = solve_function_with_state_products(
            &branch_cfg,
            entry,
            &reachable_nodes,
            &BTreeMap::new(),
            &self.facts,
            &function.id,
            FactScope::Insensitive,
            &loops,
            &CacheIpetModels::default(),
            &CachePersistenceModels::default(),
            Some(&branch),
            &BTreeMap::new(),
            None,
            Some(self),
            Some(state),
            None,
            None,
            false,
        )
        .ok()??;
        if outcome.partial || outcome.prediction_exit_costs.is_empty() {
            return None;
        }
        Some(BranchEffect {
            exits: outcome.prediction_exit_costs,
        })
    }
}

pub(super) struct BtbIpetModel {
    pub(super) geometry: BtbGeometry,
}

impl BtbIpetModel {
    pub(super) fn penalty(&self) -> f64 {
        f64::from(self.geometry.miss_penalty)
    }
}

pub(super) fn build_btb_ipet_model(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
) -> Option<BtbIpetModel> {
    let info = program.btb.as_ref()?;
    let mut has_transfer = false;
    for node in reachable_nodes {
        let transfers = cfg
            .graph
            .edges_directed(*node, petgraph::Direction::Outgoing)
            .any(|edge| probes_btb(edge.weight().kind));
        if !transfers {
            continue;
        }
        has_transfer = true;
        let metadata = cfg.graph[*node].btb.as_ref()?;
        if metadata.fallback {
            return None;
        }
    }
    has_transfer.then(|| BtbIpetModel {
        geometry: BtbGeometry {
            sets: info.sets,
            ways: usize::try_from(info.ways).unwrap_or(usize::MAX),
            miss_penalty: info.miss_penalty,
        },
    })
}

pub(super) struct RasIpetModel {
    pub(super) entries: usize,
    pub(super) miss_penalty: u32,
}

impl RasIpetModel {
    pub(super) fn penalty(&self) -> f64 {
        f64::from(self.miss_penalty)
    }
}

pub(super) fn build_ras_ipet_model(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
) -> Option<RasIpetModel> {
    let info = program.ras.as_ref()?;
    let mut has_return = false;
    for node in reachable_nodes {
        if cfg.graph[*node].terminator != crate::cfg::CfgTerminator::Return {
            continue;
        }
        has_return = true;
        let metadata = cfg.graph[*node].ras.as_ref()?;
        if metadata.fallback {
            return None;
        }
    }
    has_return.then(|| RasIpetModel {
        entries: usize::try_from(info.entries).unwrap_or(usize::MAX),
        miss_penalty: info.miss_penalty,
    })
}

pub(super) fn branch_fallback_model(profile: Option<&BranchPredictionProfile>) -> Option<String> {
    profile.map(|_| "block-bounds".to_owned())
}

pub(super) fn build_branch_ipet_model(
    profile: Option<&BranchPredictionProfile>,
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
    allow_empty: bool,
) -> Option<BranchIpetModel> {
    let profile = profile?;
    let mut has_branch = false;
    for node in reachable_nodes {
        if conditional_branch(cfg, *node).is_some() {
            has_branch = true;
            let prediction = cfg.graph[*node].branch_prediction.as_ref()?;
            if prediction.fallback {
                return None;
            }
        }
    }
    (has_branch || allow_empty).then(|| BranchIpetModel {
        predictor: PredictorModel::from_profile(profile),
    })
}

pub(super) fn cache_fallback_model(program: &ProgramCfg) -> Option<String> {
    (program.cache.is_some() || program.data_cache.is_some()).then(|| "block-bounds".to_owned())
}

pub(super) fn pipeline_edge_stalls(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
) -> BTreeMap<EdgeIndex, f64> {
    let Some(pipeline) = &program.pipeline else {
        return BTreeMap::new();
    };
    let mut by_address = BTreeMap::new();
    for edge in &pipeline.edges {
        by_address
            .entry((edge.source.get(), edge.target.get(), edge.site.get()))
            .and_modify(|current: &mut f64| *current = current.max(edge.stall_cycles))
            .or_insert(edge.stall_cycles);
    }
    let mut stalls = BTreeMap::new();
    for edge in cfg.graph.edge_references() {
        let source = cfg.graph[edge.source()].address;
        let target = cfg.graph[edge.target()].address;
        if let Some(&stall) = by_address.get(&(source, target, edge.weight().site))
            && stall > 0.0
        {
            stalls.insert(edge.id(), stall);
        }
    }
    stalls
}

pub(super) fn build_cache_ipet_models(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
) -> CacheIpetModels {
    let mut models = CacheIpetModels::default();
    if let Some(info) = &program.cache
        && info.invalidate_on_call
        && !info.model.ends_with("-abstract")
        && info.model.contains("lru")
        && info.sets > 0
        && info.line_bytes > 0
        && let Ok(ways) = usize::try_from(info.ways)
        && ways > 0
        && reachable_nodes.iter().all(|node| {
            cfg.graph[*node]
                .cache
                .as_ref()
                .is_some_and(|cache| !cache.fallback)
        })
    {
        models.instruction = Some(CacheIpetModel {
            geometry: CacheGeometry {
                line_bytes: u64::from(info.line_bytes),
                sets: info.sets,
                ways,
            },
            write_allocate: true,
            miss_penalty: info.miss_penalty,
        });
    }
    if let Some(info) = &program.data_cache
        && info.invalidate_on_call
        && !info.model.ends_with("-abstract")
        && info.model.contains("lru")
        && info.sets > 0
        && info.line_bytes > 0
        && let Ok(ways) = usize::try_from(info.ways)
        && ways > 0
        && reachable_nodes.iter().all(|node| {
            cfg.graph[*node]
                .data_cache
                .as_ref()
                .is_some_and(|cache| !cache.fallback && cache.unresolved_memory_accesses == 0)
        })
    {
        models.data = Some(CacheIpetModel {
            geometry: CacheGeometry {
                line_bytes: u64::from(info.line_bytes),
                sets: info.sets,
                ways,
            },
            write_allocate: info.write_allocate,
            miss_penalty: info.miss_penalty,
        });
    }
    models
}

pub(super) fn build_cache_persistence_models(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
    function_id: &FunctionId,
    ccg_active: bool,
) -> CachePersistenceModels {
    let mut models = CachePersistenceModels::default();
    if !ccg_active
        && let Some(info) = &program.cache
        && info.invalidate_on_call
        && info.sets > 0
        && info.line_bytes > 0
        && let Ok(ways) = usize::try_from(info.ways)
        && ways > 0
        && reachable_nodes
            .iter()
            .all(|node| cfg.graph[*node].cache.is_some())
    {
        let geometry = CacheGeometry {
            line_bytes: u64::from(info.line_bytes),
            sets: info.sets,
            ways,
        };
        let analysis = persistence_from_info(&info.persistence, function_id, cfg);
        if !analysis.is_empty() || has_loop_lines(cfg, geometry, PersistenceCacheKind::Instruction)
        {
            models.instruction = Some(CachePersistenceIpetModel {
                kind: PersistenceCacheKind::Instruction,
                geometry,
                write_allocate: true,
                miss_penalty: info.miss_penalty,
                analysis,
            });
        }
    }
    if let Some(info) = &program.data_cache
        && info.invalidate_on_call
        && info.sets > 0
        && info.line_bytes > 0
        && let Ok(ways) = usize::try_from(info.ways)
        && ways > 0
        && reachable_nodes.iter().all(|node| {
            cfg.graph[*node]
                .data_cache
                .as_ref()
                .is_some_and(|cache| cache.unresolved_memory_accesses == 0)
        })
    {
        let geometry = CacheGeometry {
            line_bytes: u64::from(info.line_bytes),
            sets: info.sets,
            ways,
        };
        let analysis = persistence_from_info(&info.persistence, function_id, cfg);
        if !analysis.is_empty() || has_loop_lines(cfg, geometry, PersistenceCacheKind::Data) {
            models.data = Some(CachePersistenceIpetModel {
                kind: PersistenceCacheKind::Data,
                geometry,
                write_allocate: info.write_allocate,
                miss_penalty: info.miss_penalty,
                analysis,
            });
        }
    }
    models
}

pub(super) fn has_loop_lines(
    cfg: &FunctionCfg,
    geometry: CacheGeometry,
    kind: PersistenceCacheKind,
) -> bool {
    if geometry.line_bytes == 0 || geometry.sets == 0 {
        return false;
    }
    let graph = crate::cfg_graph::analyze(cfg);
    let node_by_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    graph.loops.iter().any(|loop_| {
        loop_.blocks.iter().any(|block| {
            node_by_id.get(block).is_some_and(|node| {
                cache_block_line_data(&cfg.graph[*node], kind).is_some_and(|(lines, _)| {
                    lines
                        .iter()
                        .any(|line| line.accesses > 0 && line.misses_max > 0)
                })
            })
        })
    })
}

pub(super) fn persistence_from_info(
    info: &CfgCachePersistenceInfo,
    function_id: &FunctionId,
    cfg: &FunctionCfg,
) -> PersistenceAnalysis {
    if info.regions.is_empty() || cfg.blocks_by_address.is_empty() {
        return PersistenceAnalysis::default();
    }
    let graph = crate::cfg_graph::analyze(cfg);
    let node_by_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let mut regions = Vec::new();
    for region in &info.regions {
        if &region.function != function_id || region.lines.is_empty() {
            continue;
        }
        let Some(loop_) = graph
            .loops
            .iter()
            .find(|candidate| candidate.header == region.header)
        else {
            continue;
        };
        let blocks: Vec<NodeIndex> = loop_
            .blocks
            .iter()
            .filter_map(|block| node_by_id.get(block).copied())
            .collect();
        if blocks.is_empty() {
            continue;
        }
        regions.push(PersistenceRegion {
            header: region.header.clone(),
            blocks,
            lines: region.lines.iter().map(|line| line.get()).collect(),
        });
    }
    if regions.is_empty() {
        return PersistenceAnalysis::default();
    }
    PersistenceAnalysis {
        loops_analyzed: u32::try_from(graph.loops.len()).unwrap_or(u32::MAX),
        loops_persistent: u32::try_from(regions.len()).unwrap_or(u32::MAX),
        regions,
    }
}

pub(super) fn cache_persistence_base_cost(
    block: &CfgBlock,
    node: NodeIndex,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    models: &CachePersistenceModels,
    ccg: Option<&CcgModel>,
) -> f64 {
    let mut cost = block.cycles.map_or(0.0, |cycles| cycles.max)
        + call_cycles.get(&node).copied().unwrap_or(0.0);
    if let Some(model) = &models.instruction
        && let Some(cache) = &block.cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty);
    } else if let Some(model) = ccg
        && let Some(cache) = &block.cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty());
    }
    if let Some(model) = &models.data
        && let Some(cache) = &block.data_cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty);
    }
    cost.max(0.0)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CacheLineData {
    pub(super) line: u64,
    pub(super) accesses: u32,
    pub(super) misses_max: u32,
    pub(super) writes: u32,
}

pub(super) type BlockCacheLineData = (Vec<CacheLineData>, u32);

pub(super) fn cache_block_line_data(
    block: &CfgBlock,
    kind: PersistenceCacheKind,
) -> Option<BlockCacheLineData> {
    match kind {
        PersistenceCacheKind::Instruction => {
            let cache = block.cache.as_ref()?;
            Some((
                cache
                    .lines
                    .iter()
                    .map(|line| CacheLineData {
                        line: line.line.get(),
                        accesses: line.accesses,
                        misses_max: line.misses_max,
                        writes: 0,
                    })
                    .collect(),
                cache.misses_max,
            ))
        }
        PersistenceCacheKind::Data => {
            let cache = block.data_cache.as_ref()?;
            Some((
                cache
                    .lines
                    .iter()
                    .map(|line| CacheLineData {
                        line: line.line.get(),
                        accesses: line.accesses,
                        misses_max: line.misses_max,
                        writes: line.writes,
                    })
                    .collect(),
                cache.misses_max,
            ))
        }
    }
}

pub(super) struct CachePersistenceApplication {
    pub(super) variables: usize,
    pub(super) conflict_sets: usize,
    pub(super) conflict_lines: usize,
    pub(super) conflicts: usize,
}

#[derive(Default)]
pub(super) struct ConflictGraphUse {
    pub(super) sets: usize,
    pub(super) lines: usize,
    pub(super) constraints: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn add_cache_persistence_model(
    vars: &mut ProblemVariables,
    model: &CachePersistenceIpetModel,
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
    loops: &[LoopModel],
    block_execution: &dyn Fn(NodeIndex) -> Expression,
    loop_entries: &dyn Fn(&LoopModel) -> Expression,
    constraints: &mut Vec<good_lp::Constraint>,
    objective: &mut Expression,
) -> CachePersistenceApplication {
    let mut added = 0_usize;
    let mut line_variables: BTreeMap<(NodeIndex, u64), Variable> = BTreeMap::new();
    let mut block_lines: BTreeMap<NodeIndex, Vec<CacheLineData>> = BTreeMap::new();
    for node in reachable_nodes {
        let Some((lines, total_misses)) = cache_block_line_data(&cfg.graph[*node], model.kind)
        else {
            continue;
        };
        let execution = block_execution(*node);
        let mut block_sum = Expression::from(0.0);
        let mut all_lines = Vec::new();
        for line in lines {
            if line.accesses == 0 {
                continue;
            }
            all_lines.push(line);
            if line.misses_max == 0 {
                continue;
            }
            let variable = vars.add(good_lp::variable().integer().min(0.0));
            added = added.saturating_add(1);
            constraints.push(constraint::leq(
                Expression::from(variable) - execution.clone() * f64::from(line.accesses),
                0.0,
            ));
            constraints.push(constraint::leq(
                Expression::from(variable) - execution.clone() * f64::from(line.misses_max),
                0.0,
            ));
            block_sum += variable;
            *objective += variable * f64::from(model.miss_penalty);
            line_variables.insert((*node, line.line), variable);
        }
        if !all_lines.is_empty() {
            block_lines.insert(*node, all_lines);
        }
        if total_misses > 0 {
            constraints.push(constraint::leq(
                block_sum - execution * f64::from(total_misses),
                0.0,
            ));
        }
    }
    let node_by_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    for region in &model.analysis.regions {
        let Some(&header) = node_by_id.get(&region.header) else {
            continue;
        };
        let Some(loop_model) = loops.iter().find(|candidate| candidate.header == header) else {
            continue;
        };
        let entries = loop_entries(loop_model);
        for line in &region.lines {
            let mut sum = Expression::from(0.0);
            let mut any = false;
            for block in &region.blocks {
                if let Some(variable) = line_variables.get(&(*block, *line)) {
                    sum += *variable;
                    any = true;
                }
            }
            if any {
                constraints.push(constraint::leq(sum - entries.clone(), 0.0));
            }
        }
    }
    let conflict_use = add_conflict_graph_constraints(
        model,
        cfg,
        loops,
        &block_lines,
        &line_variables,
        block_execution,
        loop_entries,
        constraints,
    );
    CachePersistenceApplication {
        variables: added,
        conflict_sets: conflict_use.sets,
        conflict_lines: conflict_use.lines,
        conflicts: conflict_use.constraints,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn add_conflict_graph_constraints(
    model: &CachePersistenceIpetModel,
    cfg: &FunctionCfg,
    loops: &[LoopModel],
    block_lines: &BTreeMap<NodeIndex, Vec<CacheLineData>>,
    line_variables: &BTreeMap<(NodeIndex, u64), Variable>,
    block_execution: &dyn Fn(NodeIndex) -> Expression,
    loop_entries: &dyn Fn(&LoopModel) -> Expression,
    constraints: &mut Vec<good_lp::Constraint>,
) -> ConflictGraphUse {
    let mut use_ = ConflictGraphUse::default();
    for loop_ in loops {
        if loop_.blocks.is_empty() {
            continue;
        }
        let node_set: BTreeSet<NodeIndex> = loop_.blocks.iter().copied().collect();
        if cfg.graph.edge_references().any(|edge| {
            let source_in = node_set.contains(&edge.source());
            let target_in = node_set.contains(&edge.target());
            (edge.weight().kind == crate::cfg::CfgEdgeKind::CallReturn && source_in)
                || (target_in && !source_in && edge.target() != loop_.header)
        }) {
            continue;
        }
        let mut by_set: BTreeMap<u64, BTreeMap<u64, (Expression, bool)>> = BTreeMap::new();
        for block in &loop_.blocks {
            let Some(lines) = block_lines.get(block) else {
                continue;
            };
            for line in lines {
                let set = (line.line / model.geometry.line_bytes) % model.geometry.sets;
                let entry = by_set
                    .entry(set)
                    .or_default()
                    .entry(line.line)
                    .or_insert_with(|| (Expression::from(0.0), false));
                entry.0 += block_execution(*block) * f64::from(line.accesses);
                entry.1 |= line.writes > 0;
            }
        }
        let entries = loop_entries(loop_);
        for lines in by_set.values() {
            let mut set_lines = 0_usize;
            for (line, (_, writes)) in lines {
                if !model.write_allocate && *writes {
                    // Non-allocating stores can miss repeatedly without an
                    // intervening access to another line.
                    continue;
                }
                let mut miss_sum = Expression::from(0.0);
                let mut any = false;
                for block in &loop_.blocks {
                    if let Some(variable) = line_variables.get(&(*block, *line)) {
                        miss_sum += *variable;
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                let mut conflict_sum = Expression::from(0.0);
                for (other, (accesses, _)) in lines {
                    if other != line {
                        conflict_sum += accesses.clone();
                    }
                }
                constraints.push(constraint::leq(
                    miss_sum - conflict_sum - entries.clone(),
                    0.0,
                ));
                set_lines = set_lines.saturating_add(1);
            }
            if set_lines > 0 {
                use_.sets = use_.sets.saturating_add(1);
                use_.lines = use_.lines.saturating_add(set_lines);
                use_.constraints = use_.constraints.saturating_add(set_lines);
            }
        }
    }
    use_
}

#[allow(clippy::too_many_arguments)]
pub(super) fn state_base_cost(
    block: &CfgBlock,
    node: NodeIndex,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    models: &CacheIpetModels,
    persistence_overlay: &CachePersistenceModels,
    branch: Option<&BranchIpetModel>,
    pipeline_cost: Option<(f64, f64)>,
    btb_model: Option<&BtbIpetModel>,
    ras_model: Option<&RasIpetModel>,
) -> f64 {
    let mut cost = block.cycles.map_or(0.0, |cycles| cycles.max)
        + call_cycles.get(&node).copied().unwrap_or(0.0);
    if let Some(model) = &models.instruction
        && let Some(cache) = &block.cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty);
    } else if let Some(model) = &persistence_overlay.instruction
        && let Some(cache) = &block.cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty);
    }
    if let Some(model) = &models.data
        && let Some(cache) = &block.data_cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty);
    } else if let Some(model) = &persistence_overlay.data
        && let Some(cache) = &block.data_cache
    {
        cost -= f64::from(cache.misses_max) * f64::from(model.miss_penalty);
    }
    if let Some(branch) = branch
        && let Some(prediction) = &block.branch_prediction
    {
        cost -= f64::from(prediction.mispredicts_max) * branch.penalty();
    }
    if let Some((default, state_cost)) = pipeline_cost {
        cost -= default;
        cost += state_cost;
    }
    if let Some(model) = btb_model
        && let Some(btb) = &block.btb
    {
        cost -= f64::from(btb.misses_max) * model.penalty();
    }
    if let Some(model) = ras_model
        && let Some(ras) = &block.ras
    {
        cost -= f64::from(ras.misses_max) * model.penalty();
    }
    cost.max(0.0)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct StateProductKey {
    pub(super) node: NodeIndex,
    pub(super) instruction: Option<CacheState>,
    pub(super) data: Option<CacheState>,
    pub(super) prediction: Option<PredictorState>,
    pub(super) pipeline: Option<PipelineState>,
    pub(super) btb: Option<BtbState>,
    pub(super) ras: Option<RasState>,
}

#[derive(Clone)]
pub(super) struct StateProductNode {
    pub(super) key: StateProductKey,
    pub(super) cost: f64,
    pub(super) exit_instruction: Option<CacheState>,
    pub(super) exit_data: Option<CacheState>,
    pub(super) exit_pipeline: Option<PipelineState>,
}

#[derive(Clone)]
pub(super) struct StateProductEdge {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) original: Option<EdgeIndex>,
    pub(super) branch_cost: f64,
    pub(super) summary_counts: Option<BTreeMap<BlockId, u64>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn state_product_node(
    cfg: &FunctionCfg,
    key: StateProductKey,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    models: &CacheIpetModels,
    persistence_overlay: &CachePersistenceModels,
    branch: Option<&BranchIpetModel>,
    pipeline_model: Option<&PipelineFunctionModel>,
    btb_model: Option<&BtbIpetModel>,
    ras_model: Option<&RasIpetModel>,
) -> Option<StateProductNode> {
    debug_assert_eq!(
        models.instruction.is_some(),
        key.instruction.is_some(),
        "instruction-cache state/model mismatch"
    );
    debug_assert_eq!(
        models.data.is_some(),
        key.data.is_some(),
        "data-cache state/model mismatch"
    );
    debug_assert_eq!(
        branch.is_some(),
        key.prediction.is_some(),
        "branch-prediction state/model mismatch"
    );
    debug_assert_eq!(
        pipeline_model.is_some(),
        key.pipeline.is_some(),
        "pipeline state/model mismatch"
    );
    debug_assert_eq!(
        btb_model.is_some(),
        key.btb.is_some(),
        "BTB state/model mismatch"
    );
    debug_assert_eq!(
        ras_model.is_some(),
        key.ras.is_some(),
        "RAS state/model mismatch"
    );
    let block = &cfg.graph[key.node];
    let (pipeline_cost, exit_pipeline) = if let Some(model) = pipeline_model {
        let state = key.pipeline.as_ref()?;
        let (state_cost, exit) = model.transition(block.address, state)?;
        let default = model.default_cost(block.address)?;
        (Some((default, state_cost)), Some(exit))
    } else {
        (None, None)
    };
    let mut cost = state_base_cost(
        block,
        key.node,
        call_cycles,
        models,
        persistence_overlay,
        branch,
        pipeline_cost,
        btb_model,
        ras_model,
    );
    let mut exit_instruction = key.instruction.clone();
    let mut exit_data = key.data.clone();
    if let Some(model) = &models.instruction
        && let Some(state) = key.instruction.as_ref()
    {
        let accesses = instruction_accesses(block, model.geometry);
        let simulation = simulate(&accesses, state, model.geometry, true);
        cost += f64::from(simulation.misses) * f64::from(model.miss_penalty);
        exit_instruction = Some(simulation.state);
    }
    if let Some(model) = &models.data
        && let Some(state) = key.data.as_ref()
    {
        let accesses = data_accesses(block, model.geometry);
        let simulation = simulate(&accesses, state, model.geometry, model.write_allocate);
        cost += f64::from(simulation.misses) * f64::from(model.miss_penalty);
        exit_data = Some(simulation.state);
    }
    if let Some(model) = ras_model
        && block.terminator == crate::cfg::CfgTerminator::Return
        && let Some(state) = key.ras.as_ref()
        && state.return_miss()
    {
        cost += model.penalty();
    }
    Some(StateProductNode {
        key,
        cost,
        exit_instruction,
        exit_data,
        exit_pipeline,
    })
}

pub(super) fn branch_edge_transition(
    cfg: &FunctionCfg,
    node: NodeIndex,
    state: &PredictorState,
    model: &BranchIpetModel,
    kind: crate::cfg::CfgEdgeKind,
) -> Vec<(PredictorState, f64)> {
    let Some(branch) = conditional_branch(cfg, node) else {
        return vec![(state.clone(), 0.0)];
    };
    let actual = match kind {
        crate::cfg::CfgEdgeKind::Branch => crate::cfg::CfgBranchDirection::Taken,
        crate::cfg::CfgEdgeKind::Fallthrough => crate::cfg::CfgBranchDirection::NotTaken,
        crate::cfg::CfgEdgeKind::Jump | crate::cfg::CfgEdgeKind::CallReturn => {
            return vec![(state.clone(), 0.0)];
        }
    };
    let mut transitions: BTreeMap<PredictorState, f64> = BTreeMap::new();
    for counter in model.predictor.possible_counters(state, branch.site) {
        let predicted =
            model
                .predictor
                .predict_with_counter(branch.site, branch.taken_is_backward, counter);
        let cost = if predicted == actual {
            0.0
        } else {
            model.penalty()
        };
        let next = model
            .predictor
            .next_state_for_counter(state, branch.site, counter, actual);
        transitions
            .entry(next)
            .and_modify(|current| *current = current.max(cost))
            .or_insert(cost);
    }
    transitions.into_iter().collect()
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn build_state_product_graph(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    models: &CacheIpetModels,
    persistence_overlay: &CachePersistenceModels,
    branch: Option<&BranchIpetModel>,
    pipeline_model: Option<&PipelineFunctionModel>,
    branch_interproc: Option<&BranchInterprocModel>,
    entry_prediction: Option<&PredictorState>,
    btb_model: Option<&BtbIpetModel>,
    ras_model: Option<&RasIpetModel>,
) -> Option<(Vec<StateProductNode>, Vec<StateProductEdge>)> {
    let start_key = StateProductKey {
        node: entry,
        instruction: models.instruction.map(|model| model.geometry.cold()),
        data: models.data.map(|model| model.geometry.cold()),
        prediction: branch.map(|model| {
            entry_prediction
                .cloned()
                .unwrap_or_else(|| model.predictor.entry_state())
        }),
        pipeline: pipeline_model.map(|model| model.entry_state().clone()),
        btb: btb_model.map(|_| BtbState::default()),
        ras: ras_model.map(|_| RasState::entry()),
    };
    let mut index_by_key: BTreeMap<StateProductKey, usize> = BTreeMap::new();
    index_by_key.insert(start_key.clone(), 0);
    let mut nodes = vec![state_product_node(
        cfg,
        start_key,
        call_cycles,
        models,
        persistence_overlay,
        branch,
        pipeline_model,
        btb_model,
        ras_model,
    )?];
    let mut edges = Vec::new();
    let mut queue = VecDeque::from([0_usize]);
    while let Some(from) = queue.pop_front() {
        let key = nodes[from].key.clone();
        let exit_instruction = nodes[from].exit_instruction.clone();
        let exit_data = nodes[from].exit_data.clone();
        let exit_pipeline = nodes[from].exit_pipeline.clone();
        for edge in cfg
            .graph
            .edges_directed(key.node, petgraph::Direction::Outgoing)
        {
            let target = edge.target();
            if !reachable_nodes.contains(&target) {
                continue;
            }
            let reset = edge.weight().kind == crate::cfg::CfgEdgeKind::CallReturn;
            let transitions: Vec<(PredictorState, f64)> =
                if let (Some(branch), Some(state)) = (branch, key.prediction.as_ref()) {
                    if reset && let Some(interproc) = branch_interproc {
                        interproc_call_effect(cfg, key.node, state, interproc)?
                    } else {
                        branch_edge_transition(cfg, key.node, state, branch, edge.weight().kind)
                    }
                } else {
                    vec![(PredictorState::default(), 0.0)]
                };
            let (btb_cost, next_btb) = if let Some(model) = btb_model {
                let state = key.btb.as_ref()?;
                if probes_btb(edge.weight().kind) {
                    let (miss, next) =
                        model
                            .geometry
                            .access(state, edge.weight().site, cfg.graph[target].address);
                    (if miss { model.penalty() } else { 0.0 }, Some(next))
                } else {
                    (0.0, Some(state.clone()))
                }
            } else {
                (0.0, None)
            };
            let next_ras = if let Some(model) = ras_model {
                let state = key.ras.as_ref()?;
                if edge.weight().kind == crate::cfg::CfgEdgeKind::CallReturn {
                    Some(state.call_return(cfg.graph[target].address, model.entries))
                } else {
                    Some(state.clone())
                }
            } else {
                None
            };
            for (prediction, branch_cost) in transitions {
                let next_key = StateProductKey {
                    node: target,
                    instruction: if reset {
                        models.instruction.map(|model| model.geometry.cold())
                    } else {
                        exit_instruction.clone()
                    },
                    data: if reset {
                        models.data.map(|model| model.geometry.cold())
                    } else {
                        exit_data.clone()
                    },
                    prediction: branch.map(|_| prediction),
                    pipeline: match pipeline_model {
                        Some(model) if reset => Some(model.entry_state().clone()),
                        Some(_) => Some(exit_pipeline.clone()?),
                        None => None,
                    },
                    btb: next_btb.clone(),
                    ras: next_ras.clone(),
                };
                let to = if let Some(&index) = index_by_key.get(&next_key) {
                    index
                } else {
                    if nodes.len() >= MAX_AUTOMATON_NODES {
                        return None;
                    }
                    let index = nodes.len();
                    index_by_key.insert(next_key.clone(), index);
                    nodes.push(state_product_node(
                        cfg,
                        next_key,
                        call_cycles,
                        models,
                        persistence_overlay,
                        branch,
                        pipeline_model,
                        btb_model,
                        ras_model,
                    )?);
                    queue.push_back(index);
                    index
                };
                if edges.len() >= MAX_AUTOMATON_EDGES {
                    return None;
                }
                edges.push(StateProductEdge {
                    from,
                    to,
                    original: Some(edge.id()),
                    branch_cost: branch_cost + btb_cost,
                    summary_counts: None,
                });
            }
        }
    }
    Some((nodes, edges))
}

pub(super) struct StatePartitionPlan {
    pub(super) region: PartitionRegion,
    pub(super) summaries: Vec<StateSummaryEdge>,
}

pub(super) struct StateSummaryEdge {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) cost: f64,
    pub(super) counts: BTreeMap<BlockId, u64>,
}

pub(super) struct StateProductPartition {
    pub(super) nodes: Vec<StateProductNode>,
    pub(super) edges: Vec<StateProductEdge>,
    pub(super) regions: u32,
    pub(super) summarized_blocks: u32,
}

pub(super) fn state_partition_eligible(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> bool {
    if cfg.graph.node_count() > MAX_PARTITION_BLOCKS || analysis.blocked_by_unresolved {
        return false;
    }
    partition_facts_supported(facts, function_id, scope, false, false)
}

pub(super) struct StateProductView {
    pub(super) nodes_by_block: BTreeMap<NodeIndex, Vec<usize>>,
    pub(super) incoming: Vec<Vec<usize>>,
    pub(super) outgoing: Vec<Vec<usize>>,
}

pub(super) fn state_product_view(
    nodes: &[StateProductNode],
    edges: &[StateProductEdge],
) -> StateProductView {
    let mut nodes_by_block: BTreeMap<NodeIndex, Vec<usize>> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        nodes_by_block.entry(node.key.node).or_default().push(index);
    }
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (index, edge) in edges.iter().enumerate() {
        incoming[edge.to].push(index);
        outgoing[edge.from].push(index);
    }
    StateProductView {
        nodes_by_block,
        incoming,
        outgoing,
    }
}

pub(super) fn select_state_partition_regions(
    mut candidates: Vec<PartitionRegion>,
) -> Vec<PartitionRegion> {
    candidates.sort_by(|left, right| {
        right
            .blocks
            .len()
            .cmp(&left.blocks.len())
            .then_with(|| left.entry.index().cmp(&right.entry.index()))
            .then_with(|| left.exit.index().cmp(&right.exit.index()))
    });
    let mut selected: Vec<PartitionRegion> = Vec::new();
    for region in candidates.drain(..) {
        if selected.len() >= usize::try_from(MAX_PARTITION_REGIONS).unwrap_or(usize::MAX) {
            break;
        }
        if selected
            .iter()
            .all(|other| state_partition_regions_compatible(&region, other))
        {
            selected.push(region);
        }
    }
    selected.sort_by(|left, right| {
        left.blocks
            .len()
            .cmp(&right.blocks.len())
            .then_with(|| left.entry.index().cmp(&right.entry.index()))
            .then_with(|| left.exit.index().cmp(&right.exit.index()))
    });
    selected
}

pub(super) fn state_partition_regions_compatible(
    left: &PartitionRegion,
    right: &PartitionRegion,
) -> bool {
    if left.blocks == right.blocks {
        return false;
    }
    if left.blocks.is_subset(&right.blocks) {
        return state_partition_region_contains(right, left);
    }
    if right.blocks.is_subset(&left.blocks) {
        return state_partition_region_contains(left, right);
    }
    if left.blocks.is_disjoint(&right.blocks) {
        return state_partition_regions_disjoint_safe(left, right);
    }
    false
}

pub(super) fn state_partition_region_contains(
    outer: &PartitionRegion,
    inner: &PartitionRegion,
) -> bool {
    let entry_kept = inner.entry == outer.entry || !inner.blocks.contains(&outer.entry);
    let exit_kept = inner.exit == outer.exit || outer.blocks.contains(&inner.exit);
    entry_kept && exit_kept && inner.exit != outer.entry
}

pub(super) fn state_partition_regions_disjoint_safe(
    left: &PartitionRegion,
    right: &PartitionRegion,
) -> bool {
    let left_keeps_right_exit = !left.blocks.contains(&right.exit) || left.entry == right.exit;
    let right_keeps_left_exit = !right.blocks.contains(&left.exit) || right.entry == left.exit;
    left_keeps_right_exit && right_keeps_left_exit
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn partition_state_product_graph(
    cfg: &FunctionCfg,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    function_entry: NodeIndex,
    fact_blocks: &BTreeSet<BlockId>,
    nodes: &[StateProductNode],
    edges: &[StateProductEdge],
    pipeline_model: Option<&PipelineFunctionModel>,
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
) -> Option<StateProductPartition> {
    let mut scan_steps = 0_usize;
    let candidates = collect_state_partition_candidates(
        cfg,
        analysis,
        function_entry,
        fact_blocks,
        &mut scan_steps,
    );
    if candidates.is_empty() {
        return None;
    }
    let regions = select_state_partition_regions(candidates);
    if regions.is_empty() {
        return None;
    }
    let mut working_nodes = nodes.to_vec();
    let mut working_edges = edges.to_vec();
    let mut view: Option<StateProductView> = None;
    let mut hidden_blocks: BTreeSet<NodeIndex> = BTreeSet::new();
    let mut summarized = 0_u32;
    for region in regions {
        let summaries = {
            let current =
                view.get_or_insert_with(|| state_product_view(&working_nodes, &working_edges));
            summarize_state_region(
                cfg,
                &region,
                &working_nodes,
                &current.nodes_by_block,
                &current.incoming,
                &current.outgoing,
                &working_edges,
                pipeline_model,
                pipeline_stalls,
            )
        };
        let Some(summaries) = summaries else {
            continue;
        };
        if summaries.is_empty() {
            continue;
        }
        let plan = StatePartitionPlan { region, summaries };
        let hidden: BTreeSet<NodeIndex> = working_nodes
            .iter()
            .filter(|node| {
                plan.region.blocks.contains(&node.key.node) && node.key.node != plan.region.entry
            })
            .map(|node| node.key.node)
            .collect();
        let Some((new_nodes, new_edges)) =
            apply_state_partition_plan(&working_nodes, &working_edges, &plan)
        else {
            continue;
        };
        working_nodes = new_nodes;
        working_edges = new_edges;
        view = None;
        hidden_blocks.extend(hidden);
        summarized = summarized.saturating_add(1);
    }
    if summarized == 0 {
        return None;
    }
    Some(StateProductPartition {
        nodes: working_nodes,
        edges: working_edges,
        regions: summarized,
        summarized_blocks: u32::try_from(hidden_blocks.len()).unwrap_or(u32::MAX),
    })
}

pub(super) fn apply_state_partition_plan(
    nodes: &[StateProductNode],
    edges: &[StateProductEdge],
    plan: &StatePartitionPlan,
) -> Option<(Vec<StateProductNode>, Vec<StateProductEdge>)> {
    let mut removed_nodes: BTreeSet<usize> = BTreeSet::new();
    let mut entry_sources: BTreeSet<usize> = BTreeSet::new();
    for (index, node) in nodes.iter().enumerate() {
        if node.key.node == plan.region.entry {
            entry_sources.insert(index);
        } else if plan.region.blocks.contains(&node.key.node) {
            removed_nodes.insert(index);
        }
    }
    let kept: Vec<usize> = (0..nodes.len())
        .filter(|index| !removed_nodes.contains(index))
        .collect();
    if kept.first().copied() != Some(0) {
        return None;
    }
    let old_to_new: BTreeMap<usize, usize> = kept
        .iter()
        .enumerate()
        .map(|(new, old)| (*old, new))
        .collect();
    let new_nodes: Vec<StateProductNode> = kept.iter().map(|index| nodes[*index].clone()).collect();
    let mut new_edges: Vec<StateProductEdge> = Vec::new();
    for edge in edges {
        if removed_nodes.contains(&edge.from)
            || removed_nodes.contains(&edge.to)
            || entry_sources.contains(&edge.from)
        {
            continue;
        }
        let from = *old_to_new.get(&edge.from)?;
        let to = *old_to_new.get(&edge.to)?;
        new_edges.push(StateProductEdge {
            from,
            to,
            original: edge.original,
            branch_cost: edge.branch_cost,
            summary_counts: None,
        });
    }
    for summary in &plan.summaries {
        let from = *old_to_new.get(&summary.from)?;
        let to = *old_to_new.get(&summary.to)?;
        new_edges.push(StateProductEdge {
            from,
            to,
            original: None,
            branch_cost: summary.cost,
            summary_counts: Some(summary.counts.clone()),
        });
    }
    Some((new_nodes, new_edges))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn summarize_state_region(
    cfg: &FunctionCfg,
    region: &PartitionRegion,
    nodes: &[StateProductNode],
    nodes_by_block: &BTreeMap<NodeIndex, Vec<usize>>,
    incoming: &[Vec<usize>],
    outgoing: &[Vec<usize>],
    edges: &[StateProductEdge],
    pipeline_model: Option<&PipelineFunctionModel>,
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
) -> Option<Vec<StateSummaryEdge>> {
    let mut inside: BTreeSet<usize> = BTreeSet::new();
    for block in &region.blocks {
        if let Some(indices) = nodes_by_block.get(block) {
            inside.extend(indices.iter().copied());
        }
    }
    if inside.is_empty() {
        return None;
    }
    let entry_nodes: Vec<usize> = inside
        .iter()
        .copied()
        .filter(|index| nodes[*index].key.node == region.entry)
        .collect();
    if entry_nodes.is_empty() || entry_nodes.len() > MAX_STATE_PARTITION_ENTRY_STATES {
        return None;
    }
    let entry_set: BTreeSet<usize> = entry_nodes.iter().copied().collect();
    let internal_nodes: Vec<usize> = inside
        .iter()
        .copied()
        .filter(|index| !entry_set.contains(index))
        .collect();
    let exit_nodes: Vec<usize> = nodes_by_block
        .get(&region.exit)
        .into_iter()
        .flatten()
        .copied()
        .filter(|index| {
            incoming[*index]
                .iter()
                .any(|edge| inside.contains(&edges[*edge].from))
        })
        .collect();
    if exit_nodes.is_empty() || exit_nodes.len() > MAX_STATE_PARTITION_EXIT_STATES {
        return None;
    }
    let exit_set: BTreeSet<usize> = exit_nodes.iter().copied().collect();
    for &from in &inside {
        for &edge_index in &outgoing[from] {
            let target = edges[edge_index].to;
            if entry_set.contains(&target) {
                return None;
            }
            if !inside.contains(&target) && !exit_set.contains(&target) {
                return None;
            }
        }
    }
    for &to in &inside {
        for &edge_index in &incoming[to] {
            if !inside.contains(&edges[edge_index].from) && nodes[to].key.node != region.entry {
                return None;
            }
        }
    }

    let mut local_old: Vec<usize> = Vec::new();
    local_old.extend(entry_nodes.iter().copied());
    local_old.extend(internal_nodes.iter().copied());
    local_old.extend(exit_nodes.iter().copied());
    if local_old.len() > MAX_STATE_PARTITION_LOCAL_NODES {
        return None;
    }
    let mut local_index: BTreeMap<usize, usize> = BTreeMap::new();
    for (index, old) in local_old.iter().enumerate() {
        local_index.insert(*old, index);
    }
    let local_count = local_old.len();
    let mut is_entry = vec![false; local_count];
    let mut is_internal = vec![false; local_count];
    let mut is_exit = vec![false; local_count];
    for (index, old) in local_old.iter().enumerate() {
        if entry_set.contains(old) {
            is_entry[index] = true;
        } else if exit_set.contains(old) {
            is_exit[index] = true;
        } else {
            is_internal[index] = true;
        }
    }
    let mut local_outgoing: Vec<Vec<(usize, usize)>> = vec![Vec::new(); local_count];
    for (source, &old) in local_old.iter().enumerate() {
        if is_exit[source] {
            continue;
        }
        for &edge_index in &outgoing[old] {
            let target = edges[edge_index].to;
            let &target_local = local_index.get(&target)?;
            if is_entry[target_local] {
                return None;
            }
            local_outgoing[source].push((target_local, edge_index));
        }
    }
    let mut indegree = vec![0_usize; local_count];
    for list in &local_outgoing {
        for &(target, _) in list {
            indegree[target] = indegree[target].saturating_add(1);
        }
    }
    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(index, _)| index)
        .collect();
    let mut topological = Vec::with_capacity(local_count);
    while let Some(source) = queue.pop_front() {
        topological.push(source);
        for &(target, _) in &local_outgoing[source] {
            indegree[target] = indegree[target].saturating_sub(1);
            if indegree[target] == 0 {
                queue.push_back(target);
            }
        }
    }
    if topological.len() != local_count {
        return None;
    }
    let mut reverse: Vec<Vec<usize>> = vec![Vec::new(); local_count];
    for (source, list) in local_outgoing.iter().enumerate() {
        for &(target, _) in list {
            reverse[target].push(source);
        }
    }
    let mut can_reach_exit = vec![false; local_count];
    let mut exit_queue: VecDeque<usize> =
        (0..local_count).filter(|index| is_exit[*index]).collect();
    for &index in &exit_queue {
        can_reach_exit[index] = true;
    }
    while let Some(target) = exit_queue.pop_front() {
        for &source in &reverse[target] {
            if !can_reach_exit[source] {
                can_reach_exit[source] = true;
                exit_queue.push_back(source);
            }
        }
    }

    let mut summaries = Vec::new();
    for &entry_old in &entry_nodes {
        let entry_local = *local_index.get(&entry_old)?;
        let mut best = vec![f64::NEG_INFINITY; local_count];
        let mut predecessor: Vec<Option<(usize, usize)>> = vec![None; local_count];
        best[entry_local] = 0.0;
        for &source in &topological {
            if !best[source].is_finite() {
                continue;
            }
            for &(target, edge_index) in &local_outgoing[source] {
                let mut candidate = best[source]
                    + state_product_edge_cost(&edges[edge_index], pipeline_model, pipeline_stalls);
                if is_internal[target] {
                    candidate += nodes[local_old[target]].cost;
                }
                if candidate.is_finite() && candidate > best[target] + 1e-9 {
                    best[target] = candidate;
                    predecessor[target] = Some((source, edge_index));
                }
            }
        }
        for (index, is_internal_node) in is_internal.iter().enumerate() {
            if *is_internal_node && best[index].is_finite() && !can_reach_exit[index] {
                return None;
            }
        }
        let mut saw_exit = false;
        for &exit_old in &exit_nodes {
            let exit_local = *local_index.get(&exit_old)?;
            if !best[exit_local].is_finite() {
                continue;
            }
            saw_exit = true;
            let mut counts: BTreeMap<BlockId, u64> = BTreeMap::new();
            let mut current = exit_local;
            while let Some((previous, edge_index)) = predecessor[current] {
                if is_internal[current] {
                    let block = &cfg.graph[nodes[local_old[current]].key.node].id;
                    let count = counts.entry(block.clone()).or_default();
                    *count = count.saturating_add(1);
                }
                if let Some(nested) = &edges[edge_index].summary_counts {
                    for (block, count) in nested {
                        let entry = counts.entry(block.clone()).or_default();
                        *entry = entry.saturating_add(*count);
                    }
                }
                current = previous;
            }
            if current != entry_local {
                return None;
            }
            summaries.push(StateSummaryEdge {
                from: entry_old,
                to: exit_old,
                cost: best[exit_local],
                counts,
            });
        }
        if !saw_exit {
            return None;
        }
    }
    Some(summaries)
}

pub(super) fn state_product_edge_stall(
    edge: &StateProductEdge,
    pipeline_model: Option<&PipelineFunctionModel>,
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
) -> f64 {
    if pipeline_model.is_some() {
        return 0.0;
    }
    edge.original
        .and_then(|original| pipeline_stalls.get(&original).copied())
        .unwrap_or(0.0)
}

pub(super) fn state_product_edge_cost(
    edge: &StateProductEdge,
    pipeline_model: Option<&PipelineFunctionModel>,
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
) -> f64 {
    edge.branch_cost + state_product_edge_stall(edge, pipeline_model, pipeline_stalls)
}

/// Conservatively combines the branch effects of every call in a block.
///
/// A block with several calls applies them in address order. Each possible
/// callee exit state keeps the branch cost of the callee path that reaches it.
pub(super) fn interproc_call_effect(
    cfg: &FunctionCfg,
    node: NodeIndex,
    state: &PredictorState,
    interproc: &BranchInterprocModel,
) -> Option<Vec<(PredictorState, f64)>> {
    let block = &cfg.graph[node];
    let mut states = vec![(state.clone(), 0.0_f64)];
    let mut saw_call = false;
    for call in &block.calls {
        if call.null_target {
            continue;
        }
        saw_call = true;
        if call.unresolved || call.heuristic || !call.candidates.is_empty() {
            return None;
        }
        let target = call.target_function.as_ref()?;
        let mut next: BTreeMap<PredictorState, f64> = BTreeMap::new();
        for (state, accumulated) in &states {
            let effect = interproc.effect(target, state)?;
            for (exit, cost) in effect.exits {
                let total = accumulated + cost;
                next.entry(exit)
                    .and_modify(|current| *current = current.max(total))
                    .or_insert(total);
            }
        }
        if next.is_empty() {
            return None;
        }
        states = next.into_iter().collect();
    }
    if !saw_call {
        return Some(states);
    }
    Some(states)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub(super) fn solve_function_with_state_products(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    loops: &[LoopModel],
    models: &CacheIpetModels,
    cache_persistence: &CachePersistenceModels,
    branch: Option<&BranchIpetModel>,
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
    pipeline_model: Option<&PipelineFunctionModel>,
    branch_interproc: Option<&BranchInterprocModel>,
    entry_prediction: Option<&PredictorState>,
    btb_model: Option<&BtbIpetModel>,
    ras_model: Option<&RasIpetModel>,
    allow_partition: bool,
) -> Result<Option<IpetOutcome>, IpetError> {
    let persistence_overlay = CachePersistenceModels {
        instruction: if models.instruction.is_none() {
            cache_persistence.instruction.clone()
        } else {
            None
        },
        data: if models.data.is_none() {
            cache_persistence.data.clone()
        } else {
            None
        },
    };
    let Some((mut product_nodes, mut product_edges)) = build_state_product_graph(
        cfg,
        entry,
        reachable_nodes,
        call_cycles,
        models,
        &persistence_overlay,
        branch,
        pipeline_model,
        branch_interproc,
        entry_prediction,
        btb_model,
        ras_model,
    ) else {
        return Ok(None);
    };

    let mut partitioning = None;
    if allow_partition && persistence_overlay.is_empty() {
        let analysis = cfg.analyze_graph();
        let fact_blocks = non_loop_fact_blocks(cfg, facts, function_id, scope);
        if state_partition_eligible(cfg, &analysis, facts, function_id, scope)
            && let Some(partition) = partition_state_product_graph(
                cfg,
                &analysis,
                entry,
                &fact_blocks,
                &product_nodes,
                &product_edges,
                pipeline_model,
                pipeline_stalls,
            )
        {
            let mut caveats = vec![
                "State-product SESE regions are summarized by the worst local path from each entry cache/prediction/pipeline/BTB/RAS state to each exit state; entry and exit states remain explicit in the final product graph. Nested regions are summarized innermost first, and their costs and block counts are folded into enclosing summaries.".to_owned(),
                "A region entry state that can reach several exit states may use those exits more freely in the final IPET than in a concrete execution. This over-approximates the monolithic state-product model, so the result remains a safe upper bound but can be larger.".to_owned(),
                "Regions containing loop headers or latches, or ending at a loop header, are left monolithic. Supported branch/call facts and unordered aggregate or presence infeasible-path constraints are applied by the final product model; a region that touches any referenced block is left monolithic. Ordered, cross-function and automaton constraints, or unresolved control flow, disable state-aware partitioning. Block counts inside a summarized region describe one worst-cost local path per entry/exit state and are diagnostic.".to_owned(),
            ];
            if let Some(caveat) = call_site_partition_caveat(scope) {
                caveats.push(caveat);
            }
            if let Some(caveat) = recovered_call_partition_caveat(cfg) {
                caveats.push(caveat);
            }
            partitioning = Some(CfgIpetPartitioningInfo {
                model: STATE_PARTITION_MODEL.to_owned(),
                regions: partition.regions,
                summarized_blocks: partition.summarized_blocks,
                caveats,
            });
            product_nodes = partition.nodes;
            product_edges = partition.edges;
        }
    }

    let blocks_with_outgoing: BTreeSet<NodeIndex> = reachable_nodes
        .iter()
        .copied()
        .filter(|node| {
            cfg.graph
                .edges_directed(*node, petgraph::Direction::Outgoing)
                .any(|edge| reachable_nodes.contains(&edge.target()))
        })
        .collect();
    let mut exit_nodes_by_prediction: BTreeMap<PredictorState, Vec<usize>> = BTreeMap::new();
    for (index, node) in product_nodes.iter().enumerate() {
        if let Some(prediction) = &node.key.prediction
            && !blocks_with_outgoing.contains(&node.key.node)
        {
            exit_nodes_by_prediction
                .entry(prediction.clone())
                .or_default()
                .push(index);
        }
    }
    let nonexit_headers: BTreeSet<NodeIndex> = loops
        .iter()
        .filter(|loop_| !loop_.has_exit)
        .map(|loop_| loop_.header)
        .collect();
    let mut vars = ProblemVariables::new();
    let node_variables: Vec<Variable> = product_nodes
        .iter()
        .map(|_| vars.add(good_lp::variable().integer().min(0.0)))
        .collect();
    let edge_variables: Vec<Variable> = product_edges
        .iter()
        .map(|_| vars.add(good_lp::variable().integer().min(0.0)))
        .collect();
    let mut exit_variables: BTreeMap<usize, Variable> = BTreeMap::new();
    for (index, node) in product_nodes.iter().enumerate() {
        if nonexit_headers.contains(&node.key.node) {
            exit_variables.insert(index, vars.add(good_lp::variable().integer().min(0.0)));
        }
    }
    if node_variables
        .len()
        .saturating_add(edge_variables.len())
        .saturating_add(exit_variables.len())
        > MAX_MODEL_VARIABLES
    {
        return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
    }

    let node_by_block_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let mut nodes_by_block: BTreeMap<NodeIndex, Vec<usize>> = BTreeMap::new();
    for (index, node) in product_nodes.iter().enumerate() {
        nodes_by_block.entry(node.key.node).or_default().push(index);
    }
    let mut edges_by_original: BTreeMap<EdgeIndex, Vec<usize>> = BTreeMap::new();
    for (index, edge) in product_edges.iter().enumerate() {
        if let Some(original) = edge.original {
            edges_by_original.entry(original).or_default().push(index);
        }
    }
    let mut incoming = vec![Vec::new(); product_nodes.len()];
    let mut outgoing = vec![Vec::new(); product_nodes.len()];
    for (index, edge) in product_edges.iter().enumerate() {
        incoming[edge.to].push(index);
        outgoing[edge.from].push(index);
    }

    let block_expression = |block: &BlockId| -> Expression {
        let Some(&node) = node_by_block_id.get(block) else {
            return Expression::from(0.0);
        };
        let Some(indices) = nodes_by_block.get(&node) else {
            return Expression::from(0.0);
        };
        let mut expression = Expression::from(0.0);
        for index in indices {
            expression += node_variables[*index];
        }
        expression
    };
    let edge_expression = |edge: EdgeIndex| -> Expression {
        let Some(indices) = edges_by_original.get(&edge) else {
            return Expression::from(0.0);
        };
        let mut expression = Expression::from(0.0);
        for index in indices {
            expression += edge_variables[*index];
        }
        expression
    };

    let mut constraints = Vec::new();
    for (index, node) in product_nodes.iter().enumerate() {
        let variable = node_variables[index];
        let mut incoming_flow = Expression::from(0.0);
        for edge in &incoming[index] {
            incoming_flow += edge_variables[*edge];
        }
        constraints.push(constraint::eq(
            Expression::from(variable) - incoming_flow,
            if index == 0 { 1.0 } else { 0.0 },
        ));
        let mut outgoing_flow = Expression::from(0.0);
        let mut has_outgoing = false;
        for edge in &outgoing[index] {
            outgoing_flow += edge_variables[*edge];
            has_outgoing = true;
        }
        if let Some(exit) = exit_variables.get(&index) {
            outgoing_flow += *exit;
            has_outgoing = true;
        }
        if has_outgoing {
            constraints.push(constraint::eq(
                Expression::from(variable) - outgoing_flow,
                0.0,
            ));
        } else if blocks_with_outgoing.contains(&node.key.node) {
            constraints.push(constraint::leq(Expression::from(variable), 0.0));
        }
    }

    for loop_ in loops {
        let Some(header_nodes) = nodes_by_block.get(&loop_.header) else {
            continue;
        };
        let mut header = Expression::from(0.0);
        for index in header_nodes {
            header += node_variables[*index];
        }
        let mut entries = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
        for edge in &loop_.entry_edges {
            if let Some(indices) = edges_by_original.get(edge) {
                for index in indices {
                    entries += edge_variables[*index];
                }
            }
        }
        constraints.push(constraint::leq(
            header - entries * f64::from(loop_.bound),
            0.0,
        ));
    }

    for branch in facts
        .branches()
        .iter()
        .filter(|branch| &branch.function == function_id && scope.matches(&branch.context))
    {
        match branch.outcome {
            BranchOutcome::Both => {
                constraints.push(constraint::leq(block_expression(&branch.block), 0.0));
            }
            BranchOutcome::Taken | BranchOutcome::NotTaken => {
                let Some(&node) = node_by_block_id.get(&branch.block) else {
                    continue;
                };
                let kind = if branch.outcome == BranchOutcome::Taken {
                    crate::cfg::CfgEdgeKind::Branch
                } else {
                    crate::cfg::CfgEdgeKind::Fallthrough
                };
                let edge = cfg
                    .graph
                    .edges_directed(node, petgraph::Direction::Outgoing)
                    .find(|edge| edge.weight().site == branch.site && edge.weight().kind == kind);
                if let Some(edge) = edge {
                    constraints.push(constraint::leq(
                        edge_expression(edge.id()),
                        f64::from(branch.max_count),
                    ));
                }
            }
        }
    }
    for call in facts
        .calls()
        .iter()
        .filter(|call| &call.function == function_id && scope.matches(&call.context))
    {
        constraints.push(constraint::leq(
            block_expression(&call.block),
            f64::from(call.max_count),
        ));
    }
    constraints.extend(aggregate_conflict_constraints(
        cfg,
        &node_by_block_id,
        &block_expression,
        &edge_expression,
        facts,
        function_id,
        scope,
        &mut vars,
    ));

    let mut objective = Expression::from(0.0);
    for (index, node) in product_nodes.iter().enumerate() {
        if node.cost != 0.0 {
            objective += node_variables[index] * node.cost;
        }
    }
    for (index, edge) in product_edges.iter().enumerate() {
        let stall = state_product_edge_stall(edge, pipeline_model, pipeline_stalls);
        if stall != 0.0 || edge.branch_cost != 0.0 {
            objective += edge_variables[index] * (stall + edge.branch_cost);
        }
    }

    let mut cache_variables = 0_usize;
    let mut cache_conflicts = 0_usize;
    let mut cache_conflict_sets = 0_usize;
    let mut cache_conflict_lines = 0_usize;
    if !persistence_overlay.is_empty() {
        let block_execution = |node: NodeIndex| -> Expression {
            let Some(indices) = nodes_by_block.get(&node) else {
                return Expression::from(0.0);
            };
            let mut expression = Expression::from(0.0);
            for index in indices {
                expression += node_variables[*index];
            }
            expression
        };
        let loop_entries = |loop_: &LoopModel| -> Expression {
            let mut expression = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
            for edge in &loop_.entry_edges {
                expression += edge_expression(*edge);
            }
            expression
        };
        for model in [&persistence_overlay.instruction, &persistence_overlay.data]
            .into_iter()
            .flatten()
        {
            let application = add_cache_persistence_model(
                &mut vars,
                model,
                cfg,
                reachable_nodes,
                loops,
                &block_execution,
                &loop_entries,
                &mut constraints,
                &mut objective,
            );
            cache_variables = cache_variables.saturating_add(application.variables);
            cache_conflicts = cache_conflicts.saturating_add(application.conflicts);
            cache_conflict_sets = cache_conflict_sets.saturating_add(application.conflict_sets);
            cache_conflict_lines = cache_conflict_lines.saturating_add(application.conflict_lines);
        }
        if node_variables
            .len()
            .saturating_add(edge_variables.len())
            .saturating_add(exit_variables.len())
            .saturating_add(cache_variables)
            > MAX_MODEL_VARIABLES
        {
            return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
        }
    }

    let exit_solve = branch_interproc.is_some() && entry_prediction.is_some();
    let exit_vars = exit_solve.then(|| vars.clone());
    let exit_constraints = exit_solve.then(|| constraints.clone());
    let problem = vars.maximise(objective.clone()).using(ipet_solver);
    let solution = problem
        .with_all(constraints)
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
    let mut prediction_exit_costs = BTreeMap::new();
    if let (Some(exit_vars), Some(exit_constraints)) = (exit_vars, exit_constraints) {
        if exit_nodes_by_prediction.len() > MAX_BRANCH_EXIT_STATES {
            return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
        }
        for prediction in exit_nodes_by_prediction.keys() {
            let mut constraints = exit_constraints.clone();
            for (other, other_nodes) in &exit_nodes_by_prediction {
                if other == prediction {
                    continue;
                }
                for index in other_nodes {
                    constraints.push(constraint::eq(
                        Expression::from(node_variables[*index]),
                        0.0,
                    ));
                }
            }
            let solution = match exit_vars
                .clone()
                .maximise(objective.clone())
                .using(ipet_solver)
                .with_all(constraints)
                .solve()
            {
                Ok(solution) => solution,
                Err(good_lp::ResolutionError::Infeasible) => continue,
                Err(good_lp::ResolutionError::Unbounded) => {
                    return Err(IpetError::Unbounded("ipet-unbounded".to_owned()));
                }
                Err(error) => {
                    return Err(IpetError::Unknown(format!("ipet-solver: {error}")));
                }
            };
            if !matches!(solution.status(), SolutionStatus::Optimal) {
                return Err(IpetError::Unknown("ipet-branch-effect-timeout".to_owned()));
            }
            let cost = solution.eval(&objective);
            if !cost.is_finite() || cost < 0.0 {
                return Err(IpetError::Unknown("ipet-objective-not-finite".to_owned()));
            }
            prediction_exit_costs.insert(prediction.clone(), cost);
        }
    }
    let mut partial = status != "optimal" || loops.iter().any(|loop_| !loop_.has_exit);
    let mut counts: BTreeMap<NodeIndex, u64> = BTreeMap::new();
    for (index, node) in product_nodes.iter().enumerate() {
        let value = solution.value(node_variables[index]);
        let rounded = value.round();
        if (value - rounded).abs() > 1e-4 {
            partial = true;
        }
        if rounded < 0.0 {
            partial = true;
            continue;
        }
        let count = rounded as u64;
        if count >= u64::from(i32::MAX as u32) {
            return Err(IpetError::Unbounded(
                "ipet-solver-bound-saturated".to_owned(),
            ));
        }
        let entry = counts.entry(node.key.node).or_default();
        *entry = entry
            .checked_add(count)
            .ok_or_else(|| IpetError::Unbounded("ipet-solver-bound-saturated".to_owned()))?;
        if *entry >= u64::from(i32::MAX as u32) {
            return Err(IpetError::Unbounded(
                "ipet-solver-bound-saturated".to_owned(),
            ));
        }
    }
    for (index, edge) in product_edges.iter().enumerate() {
        let Some(summary_counts) = &edge.summary_counts else {
            continue;
        };
        let value = solution.value(edge_variables[index]);
        let rounded = value.round();
        if (value - rounded).abs() > 1e-4 {
            partial = true;
        }
        if rounded < 0.0 {
            partial = true;
            continue;
        }
        let executions = rounded as u64;
        if executions == 0 {
            continue;
        }
        for (block, per_entry) in summary_counts {
            let Some(&node) = node_by_block_id.get(block) else {
                continue;
            };
            let scaled = per_entry.saturating_mul(executions);
            let entry = counts.entry(node).or_default();
            *entry = entry
                .checked_add(scaled)
                .ok_or_else(|| IpetError::Unbounded("ipet-solver-bound-saturated".to_owned()))?;
            if *entry >= u64::from(i32::MAX as u32) {
                return Err(IpetError::Unbounded(
                    "ipet-solver-bound-saturated".to_owned(),
                ));
            }
        }
    }
    let objective = solution.eval(&objective);
    if !objective.is_finite() || objective < 0.0 {
        return Err(IpetError::Unknown("ipet-objective-not-finite".to_owned()));
    }
    let blocks = counts
        .into_iter()
        .filter(|(_, executions)| *executions > 0)
        .map(|(node, executions)| CfgIpetBlockCount {
            block: cfg.graph[node].id.clone(),
            executions,
        })
        .collect();
    Ok(Some(IpetOutcome {
        solution: CfgIpetSolution {
            solver: SOLVER_NAME.to_owned(),
            status: status.to_owned(),
            objective,
            partitioning,
            cache_model: if models.is_empty() {
                cache_model_name(false, cache_conflicts, &persistence_overlay)
            } else {
                Some("state-product".to_owned())
            },
            cache_conflicts: cache_conflict_info(
                cache_conflict_sets,
                cache_conflict_lines,
                cache_conflicts,
            ),
            cache_ccg: None,
            pipeline_model: pipeline_model.map(|model| {
                if model.is_abstract() {
                    "in-order-abstract"
                } else {
                    "state-product"
                }
                .to_owned()
            }),
            branch_model: branch.map(|_| {
                if branch_interproc.is_some() {
                    "interprocedural-state-product"
                } else {
                    "state-product"
                }
                .to_owned()
            }),
            btb_model: btb_model.map(|_| "state-product".to_owned()),
            ras_model: ras_model.map(|_| "state-product".to_owned()),
            blocks,
        },
        partial,
        prediction_exit_costs,
    }))
}
