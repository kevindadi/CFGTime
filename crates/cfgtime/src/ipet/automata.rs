//! Ordered, presence, and cross-function conflict automata for IPET.

use super::{
    BTreeMap, BTreeSet, BlockId, BranchOutcome, CachePersistenceModels, CcgApplication, CcgModel,
    CfgIpetBlockCount, CfgIpetSolution, CrossFunctionConstraint, CrossFunctionSlot, EdgeIndex,
    EdgeRef, Expression, FactScope, FlowFacts, FunctionCfg, FunctionId, InfeasibleElement,
    InfeasibleEnforcement, InfeasibleScope, IntoEdgeReferences, IpetError, IpetOutcome, LoopModel,
    MAX_MODEL_VARIABLES, NodeIndex, OrderedReset, ProblemVariables, ProgramCfg, SOLVER_NAME,
    Solution, SolutionStatus, SolverModel, SpecificIteration, Variable, VecDeque,
    add_cache_persistence_model, build_loops, cache_ccg_info, cache_conflict_info,
    cache_model_name, cache_persistence_base_cost, callee_context, ccg, constraint, ipet_solver,
};

pub(super) const MAX_PRESENCE_COUNT: f64 = 1e15;

pub(super) fn presence_element_bound(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    scope: FactScope<'_>,
    element: &InfeasibleElement,
) -> Option<f64> {
    let analysis = cfg.analyze_graph();
    let blocks: Vec<&BlockId> = match element {
        InfeasibleElement::Block { block } => vec![block],
        InfeasibleElement::Edge { source, target, .. } => vec![source, target],
    };
    let mut bound = 1.0_f64;
    for loop_ in &analysis.loops {
        if !analysis.reachable.contains(&loop_.header) {
            continue;
        }
        let contains_element = blocks
            .iter()
            .any(|block| loop_.blocks.iter().any(|candidate| candidate == *block));
        if !contains_element {
            continue;
        }
        let header = cfg
            .blocks_by_address
            .values()
            .find(|node| cfg.graph[**node].id == loop_.header)?;
        let address = cfg.graph[*header].address;
        let loop_bound = match scope {
            FactScope::Context(context) => facts.bound_for_context(address, context),
            FactScope::Insensitive => facts.bound_for(address),
        }?;
        let block_set: BTreeSet<&BlockId> = loop_.blocks.iter().collect();
        let entries = cfg
            .graph
            .edges_directed(*header, petgraph::Direction::Incoming)
            .filter(|edge| !block_set.contains(&cfg.graph[edge.source()].id))
            .count()
            .max(1);
        let entries = u32::try_from(entries).unwrap_or(u32::MAX);
        bound *= f64::from(loop_bound) * f64::from(entries);
        if !bound.is_finite() || bound > MAX_PRESENCE_COUNT {
            return None;
        }
    }
    Some(bound)
}

/// Enforce an unordered conflict through exact presence indicators at function
/// scope. This covers mixed loop/non-loop elements, nested loops and disjoint
/// loops. Binary presence variables make `not all elements present` expressible
/// without excluding feasible paths that execute one element several times.
pub(super) fn presence_constraints(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    scope: FactScope<'_>,
    conflict: &crate::flow_facts::InfeasiblePathConstraint,
    element_expression: &dyn Fn(&InfeasibleElement) -> Option<Expression>,
    vars: &mut ProblemVariables,
) -> Vec<good_lp::Constraint> {
    let Some(count) = u32::try_from(conflict.elements.len()).ok() else {
        return Vec::new();
    };
    if count < 2 {
        return Vec::new();
    }
    let mut expressions = Vec::with_capacity(conflict.elements.len());
    let mut bounds = Vec::with_capacity(conflict.elements.len());
    for element in &conflict.elements {
        let Some(expression) = element_expression(element) else {
            return Vec::new();
        };
        let Some(bound) = presence_element_bound(cfg, facts, scope, element) else {
            return Vec::new();
        };
        expressions.push(expression);
        bounds.push(bound);
    }
    let mut presence = Vec::with_capacity(expressions.len());
    let mut constraints = Vec::with_capacity(expressions.len() * 2 + 1);
    for (expression, bound) in expressions.into_iter().zip(bounds) {
        let variable = vars.add(good_lp::variable().integer().min(0.0).max(1.0));
        constraints.push(constraint::leq(
            expression.clone() - Expression::from(variable) * bound,
            0.0,
        ));
        constraints.push(constraint::leq(
            Expression::from(variable) - expression,
            0.0,
        ));
        presence.push(variable);
    }
    let mut sum = Expression::from(0.0);
    for variable in &presence {
        sum += *variable;
    }
    constraints.push(constraint::leq(sum, f64::from(count - 1)));
    constraints
}

#[allow(clippy::too_many_arguments)]
pub(super) fn aggregate_conflict_constraints(
    cfg: &FunctionCfg,
    node_by_block_id: &BTreeMap<BlockId, NodeIndex>,
    block_expression: &dyn Fn(&BlockId) -> Expression,
    edge_expression: &dyn Fn(EdgeIndex) -> Expression,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    vars: &mut ProblemVariables,
) -> Vec<good_lp::Constraint> {
    let element_expression = |element: &InfeasibleElement| -> Option<Expression> {
        match element {
            InfeasibleElement::Block { block } => {
                node_by_block_id.get(block)?;
                Some(block_expression(block))
            }
            InfeasibleElement::Edge {
                source,
                target,
                site,
            } => {
                let source = node_by_block_id.get(source)?;
                let target = node_by_block_id.get(target)?;
                let edge = cfg
                    .graph
                    .edges_directed(*source, petgraph::Direction::Outgoing)
                    .find(|edge| edge.target() == *target && edge.weight().site == *site)?;
                Some(edge_expression(edge.id()))
            }
        }
    };
    let mut constraints = Vec::new();
    for conflict in facts.infeasible_paths().iter().filter(|conflict| {
        conflict.applied
            && matches!(conflict.enforcement, InfeasibleEnforcement::Aggregate)
            && conflict
                .function
                .as_ref()
                .is_some_and(|function| function == function_id)
            && scope.matches(&conflict.context)
    }) {
        if conflict.presence {
            constraints.extend(presence_constraints(
                cfg,
                facts,
                scope,
                conflict,
                &element_expression,
                vars,
            ));
            continue;
        }
        let mut sum = Expression::from(0.0);
        let mut resolved = true;
        for element in &conflict.elements {
            if let Some(expression) = element_expression(element) {
                sum += expression;
            } else {
                resolved = false;
                break;
            }
        }
        if !resolved {
            continue;
        }
        let Ok(count) = u32::try_from(conflict.elements.len()) else {
            continue;
        };
        let bound = f64::from(count.saturating_sub(1));
        match conflict.scope.as_ref() {
            Some(InfeasibleScope::Function) => {
                constraints.push(constraint::leq(sum, bound));
            }
            Some(InfeasibleScope::Loop { header }) => {
                if !node_by_block_id.contains_key(header) {
                    continue;
                }
                let header_expression = block_expression(header);
                constraints.push(constraint::leq(sum - header_expression * bound, 0.0));
            }
            Some(InfeasibleScope::CrossFunction) | None => {}
        }
    }
    constraints
}

pub(super) fn infeasible_path_constraints(
    cfg: &FunctionCfg,
    block_vars: &BTreeMap<NodeIndex, Variable>,
    edge_vars: &BTreeMap<EdgeIndex, Variable>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    vars: &mut ProblemVariables,
) -> Vec<good_lp::Constraint> {
    let node_by_id: BTreeMap<_, _> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let element_expression = |element: &InfeasibleElement| -> Option<Expression> {
        match element {
            InfeasibleElement::Block { block } => {
                let node = node_by_id.get(block)?;
                Some(Expression::from(*block_vars.get(node)?))
            }
            InfeasibleElement::Edge {
                source,
                target,
                site,
            } => {
                let source = node_by_id.get(source)?;
                let target = node_by_id.get(target)?;
                let edge = cfg
                    .graph
                    .edges_directed(*source, petgraph::Direction::Outgoing)
                    .find(|edge| edge.target() == *target && edge.weight().site == *site)?;
                Some(Expression::from(*edge_vars.get(&edge.id())?))
            }
        }
    };
    let mut constraints = Vec::new();
    for conflict in facts.infeasible_paths().iter().filter(|conflict| {
        conflict.applied
            && matches!(conflict.enforcement, InfeasibleEnforcement::Aggregate)
            && conflict
                .function
                .as_ref()
                .is_some_and(|function| function == function_id)
            && scope.matches(&conflict.context)
    }) {
        if conflict.presence {
            constraints.extend(presence_constraints(
                cfg,
                facts,
                scope,
                conflict,
                &element_expression,
                vars,
            ));
            continue;
        }
        let mut lhs = Expression::from(0.0);
        let mut resolved = true;
        for element in &conflict.elements {
            if let Some(expression) = element_expression(element) {
                lhs += expression;
            } else {
                resolved = false;
                break;
            }
        }
        if !resolved {
            continue;
        }
        let Some(count) = u32::try_from(conflict.elements.len()).ok() else {
            continue;
        };
        let bound = f64::from(count.saturating_sub(1));
        match conflict.scope.as_ref() {
            Some(InfeasibleScope::Function) => {
                constraints.push(constraint::leq(lhs, bound));
            }
            Some(InfeasibleScope::Loop { header }) => {
                let Some(node) = node_by_id.get(header) else {
                    continue;
                };
                let Some(header) = block_vars.get(node) else {
                    continue;
                };
                let rhs = Expression::from(*header) * bound;
                constraints.push(constraint::leq(lhs - rhs, 0.0));
            }
            Some(InfeasibleScope::CrossFunction) | None => {}
        }
    }
    constraints
}

pub(super) const MAX_AUTOMATON_NODES: usize = 100_000;
pub(super) const MAX_AUTOMATON_EDGES: usize = 200_000;

#[derive(Clone, Debug)]
pub(super) struct OrderedAutomaton {
    pub(super) pattern: Vec<InfeasibleElement>,
    pub(super) reset: OrderedReset,
}

pub(super) fn ordered_automata(
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Vec<OrderedAutomaton> {
    facts
        .infeasible_paths()
        .iter()
        .filter_map(|conflict| {
            if !conflict.applied
                || !conflict.ordered
                || conflict.function.as_ref() != Some(function_id)
                || !scope.matches(&conflict.context)
                || conflict.elements.is_empty()
            {
                return None;
            }
            let InfeasibleEnforcement::Automaton { reset } = &conflict.enforcement else {
                return None;
            };
            Some(OrderedAutomaton {
                pattern: conflict.elements.clone(),
                reset: reset.clone(),
            })
        })
        .collect()
}

#[derive(Clone, Debug)]
pub(super) struct PresenceAutomaton {
    pub(super) elements: Vec<InfeasibleElement>,
    pub(super) header: BlockId,
    /// `None` applies the presence check to every loop iteration.
    pub(super) iteration: Option<SpecificIteration>,
}

pub(super) fn presence_automata(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Vec<PresenceAutomaton> {
    facts
        .infeasible_paths()
        .iter()
        .filter_map(|conflict| {
            if !conflict.applied
                || conflict.ordered
                || conflict.function.as_ref() != Some(function_id)
                || !scope.matches(&conflict.context)
                || conflict.elements.is_empty()
            {
                return None;
            }
            let InfeasibleEnforcement::PresenceAutomaton { header, iteration } =
                &conflict.enforcement
            else {
                return None;
            };
            if let Some(SpecificIteration::Number(number)) = iteration
                && !specific_iteration_within_loop_bound(cfg, facts, scope, header, *number)
            {
                return None;
            }
            Some(PresenceAutomaton {
                elements: conflict.elements.clone(),
                header: header.clone(),
                iteration: *iteration,
            })
        })
        .collect()
}

pub(super) fn cross_function_constraints<'a>(
    facts: &'a FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Vec<&'a CrossFunctionConstraint> {
    facts
        .infeasible_paths()
        .iter()
        .filter_map(|conflict| {
            if !conflict.applied
                || !conflict.ordered
                || !matches!(
                    conflict.enforcement,
                    InfeasibleEnforcement::CrossFunctionAutomaton
                )
                || conflict.function.as_ref() != Some(function_id)
                || !scope.matches(&conflict.context)
            {
                return None;
            }
            conflict.cross_function.as_ref()
        })
        .collect()
}

pub(super) fn cross_unordered_function_constraints<'a>(
    cfg: &FunctionCfg,
    facts: &'a FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Vec<&'a CrossFunctionConstraint> {
    facts
        .infeasible_paths()
        .iter()
        .filter_map(|conflict| {
            if !conflict.applied
                || conflict.ordered
                || !matches!(
                    conflict.enforcement,
                    InfeasibleEnforcement::CrossUnorderedPresence
                )
                || conflict.function.as_ref() != Some(function_id)
                || !scope.matches(&conflict.context)
            {
                return None;
            }
            let cross = conflict.cross_function.as_ref()?;
            if let OrderedReset::LoopSpecific {
                header,
                iteration: SpecificIteration::Number(number),
            } = &cross.reset
                && !specific_iteration_within_loop_bound(cfg, facts, scope, header, *number)
            {
                return None;
            }
            Some(cross)
        })
        .collect()
}

pub(super) fn specific_iteration_within_loop_bound(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    scope: FactScope<'_>,
    header: &BlockId,
    iteration: u32,
) -> bool {
    let Some(node) = cfg
        .blocks_by_address
        .values()
        .find(|node| &cfg.graph[**node].id == header)
    else {
        return true;
    };
    let address = cfg.graph[*node].address;
    let bound = match scope {
        FactScope::Context(context) => facts.bound_for_context(address, context),
        FactScope::Insensitive => facts.bound_for(address),
    };
    bound.is_none_or(|bound| iteration <= bound)
}

/// A numeric iteration beyond the configured per-entry loop bound can never
/// execute. Dropping the constraint is exact and avoids unrolling the
/// iteration counter up to an unreachable target.
pub(super) fn specific_iteration_possible(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    scope: FactScope<'_>,
    cross: &CrossFunctionConstraint,
) -> bool {
    let Some(SpecificIteration::Number(iteration)) = cross.specific_iteration else {
        return true;
    };
    let OrderedReset::LoopIteration { header } = &cross.reset else {
        return true;
    };
    specific_iteration_within_loop_bound(cfg, facts, scope, header, iteration)
}

pub(super) fn ordered_automaton_possible(
    cfg: &FunctionCfg,
    facts: &FlowFacts,
    scope: FactScope<'_>,
    automaton: &OrderedAutomaton,
) -> bool {
    match &automaton.reset {
        OrderedReset::LoopSpecific {
            header,
            iteration: SpecificIteration::Number(iteration),
        } => specific_iteration_within_loop_bound(cfg, facts, scope, header, *iteration),
        _ => true,
    }
}

pub(super) struct AutomatonRuntime {
    pub(super) pattern: Vec<InfeasibleElement>,
    pub(super) reset: OrderedReset,
    pub(super) iteration_guard: Option<SpecificIteration>,
    pub(super) all_mixed: bool,
    pub(super) loop_blocks: Option<BTreeSet<BlockId>>,
    pub(super) backedges: BTreeSet<(BlockId, BlockId)>,
    pub(super) loop_header: Option<BlockId>,
    pub(super) header_has_exit: bool,
    /// A specific-iteration conflict with events on both sides of its loop.
    pub(super) mixed: bool,
    pub(super) slot_outside: Vec<bool>,
    /// Number of leading pattern slots outside the reset loop.
    pub(super) outside_prefix: usize,
}

impl AutomatonRuntime {
    pub(super) fn reset_on(&self, source: &BlockId, target: &BlockId) -> bool {
        sequence_resets(
            &self.reset,
            self.loop_blocks.as_ref(),
            &self.backedges,
            source,
            target,
        )
    }

    pub(super) fn initial_iteration(&self, entry_block: &BlockId) -> u32 {
        if self.iteration_guard.is_none() {
            return 0;
        }
        u32::from(
            self.loop_blocks
                .as_ref()
                .is_some_and(|blocks| blocks.contains(entry_block)),
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct PresenceRuntime {
    pub(super) elements: Vec<InfeasibleElement>,
    pub(super) inside_element: Vec<bool>,
    pub(super) blocks: BTreeSet<BlockId>,
    pub(super) backedges: BTreeSet<(BlockId, BlockId)>,
    pub(super) header: BlockId,
    pub(super) header_has_exit: bool,
    pub(super) selected: Option<SpecificIteration>,
    pub(super) inside_full: Vec<u64>,
    pub(super) outside_full: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PresenceState {
    /// 0 outside the loop, 1-based iteration inside. Numeric selectors cap the
    /// value at `selected + 1` once the target iteration has passed.
    pub(super) iteration: u32,
    /// Elements inside the selected loop that occurred in the tracked iteration.
    pub(super) inside: Vec<u64>,
    /// Elements outside the selected loop that occurred anywhere in the
    /// invocation. This mask is not reset at loop iteration boundaries.
    pub(super) outside: Vec<u64>,
    /// Last-iteration only: the iteration that just ended at a backedge had
    /// every inside element, and a header exit would make it the last iteration.
    pub(super) candidate_inside_full: bool,
    /// Numeric selectors: the selected iteration already contained every inside
    /// element. Outside elements may still appear later in the invocation.
    pub(super) selected_inside_full: bool,
    /// Last selectors: the last completed loop iteration already contained every
    /// inside element. Outside elements may still appear after the loop.
    pub(super) last_inside_full: bool,
}

impl PresenceRuntime {
    pub(super) fn zero_mask(&self) -> Vec<u64> {
        vec![0; self.elements.len().div_ceil(64)]
    }

    pub(super) fn inside_complete(&self, mask: &[u64]) -> bool {
        mask == self.inside_full.as_slice()
    }

    pub(super) fn outside_complete(&self, mask: &[u64]) -> bool {
        mask == self.outside_full.as_slice()
    }

    pub(super) fn tracking(&self, iteration: u32) -> bool {
        match self.selected {
            None | Some(SpecificIteration::Last) => iteration > 0,
            Some(SpecificIteration::Number(number)) => iteration == number,
        }
    }

    pub(super) fn uses_selected_iteration(&self) -> bool {
        !matches!(self.selected, Some(SpecificIteration::Last))
    }

    pub(super) fn apply(
        &self,
        element: &InfeasibleElement,
        track_inside: bool,
        inside: &mut [u64],
        outside: &mut [u64],
    ) {
        let Some(index) = self
            .elements
            .iter()
            .position(|candidate| candidate == element)
        else {
            return;
        };
        if self.inside_element[index] {
            if track_inside {
                inside[index / 64] |= 1_u64 << (index % 64);
            }
        } else {
            outside[index / 64] |= 1_u64 << (index % 64);
        }
    }
}

pub(super) fn presence_runtimes(
    cfg: &FunctionCfg,
    automata: &[PresenceAutomaton],
) -> Result<Vec<PresenceRuntime>, IpetError> {
    let analysis = cfg.analyze_graph();
    automata
        .iter()
        .map(|automaton| {
            let Some(loop_) = analysis
                .loops
                .iter()
                .find(|loop_| loop_.header == automaton.header)
            else {
                return Err(IpetError::Unknown("presence-loop-missing".to_owned()));
            };
            let blocks: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
            let backedges = loop_
                .backedges
                .iter()
                .map(|edge| (edge.from.clone(), edge.to.clone()))
                .collect();
            let header_has_exit = loop_header_has_exit(cfg, &automaton.header, &blocks);
            let inside_element: Vec<bool> = automaton
                .elements
                .iter()
                .map(|element| element_within_blocks(element, &blocks))
                .collect();
            let mut inside_full = vec![0_u64; automaton.elements.len().div_ceil(64)];
            let mut outside_full = inside_full.clone();
            for (index, inside) in inside_element.iter().enumerate() {
                let full = if *inside {
                    &mut inside_full
                } else {
                    &mut outside_full
                };
                full[index / 64] |= 1_u64 << (index % 64);
            }
            Ok(PresenceRuntime {
                elements: automaton.elements.clone(),
                inside_element,
                blocks,
                backedges,
                header: automaton.header.clone(),
                header_has_exit,
                selected: automaton.iteration,
                inside_full,
                outside_full,
            })
        })
        .collect()
}

pub(super) fn initial_presence_progress(
    runtimes: &[PresenceRuntime],
    entry_block: &BlockId,
) -> Option<Vec<PresenceState>> {
    let mut progress = Vec::with_capacity(runtimes.len());
    for runtime in runtimes {
        let iteration = u32::from(runtime.blocks.contains(entry_block));
        let mut state = PresenceState {
            iteration,
            inside: runtime.zero_mask(),
            outside: runtime.zero_mask(),
            candidate_inside_full: false,
            selected_inside_full: false,
            last_inside_full: false,
        };
        let track_inside = iteration > 0 && runtime.tracking(iteration);
        runtime.apply(
            &InfeasibleElement::Block {
                block: entry_block.clone(),
            },
            track_inside,
            &mut state.inside,
            &mut state.outside,
        );
        if track_inside
            && runtime.uses_selected_iteration()
            && runtime.inside_complete(&state.inside)
        {
            state.selected_inside_full = true;
        }
        if state.selected_inside_full && runtime.outside_complete(&state.outside) {
            return None;
        }
        progress.push(state);
    }
    Some(progress)
}

#[allow(clippy::too_many_lines)]
pub(super) fn advance_presence_progress(
    runtimes: &[PresenceRuntime],
    progress: &[PresenceState],
    source: &BlockId,
    target: &BlockId,
    edge_element: &InfeasibleElement,
    block: &InfeasibleElement,
) -> Option<Vec<PresenceState>> {
    let mut next = Vec::with_capacity(runtimes.len());
    for (index, runtime) in runtimes.iter().enumerate() {
        let mut state = progress[index].clone();
        let source_inside = runtime.blocks.contains(source);
        let target_inside = runtime.blocks.contains(target);
        let backedge = runtime
            .backedges
            .contains(&(source.clone(), target.clone()));
        let track_inside = if source_inside && !target_inside {
            match runtime.selected {
                None => {
                    if runtime.inside_complete(&state.inside) {
                        state.selected_inside_full = true;
                    }
                }
                Some(SpecificIteration::Number(number)) => {
                    if state.iteration == number && runtime.inside_complete(&state.inside) {
                        state.selected_inside_full = true;
                    }
                }
                Some(SpecificIteration::Last) => {
                    let current_full = runtime.inside_complete(&state.inside);
                    let last_full = if runtime.header == *source {
                        state.candidate_inside_full
                    } else {
                        current_full
                    };
                    if last_full && runtime.outside_complete(&state.outside) {
                        return None;
                    }
                    state.last_inside_full |= last_full;
                }
            }
            state.iteration = 0;
            state.inside = runtime.zero_mask();
            state.candidate_inside_full = false;
            false
        } else if !source_inside && target_inside {
            state.iteration = 1;
            state.inside = runtime.zero_mask();
            state.candidate_inside_full = false;
            runtime.tracking(1)
        } else if source_inside && target_inside && backedge {
            match runtime.selected {
                None => {
                    if runtime.inside_complete(&state.inside) {
                        state.selected_inside_full = true;
                    }
                    // Every iteration runs the same check, so the exact count
                    // need not be part of the product state.
                    state.iteration = 1;
                    state.candidate_inside_full = false;
                }
                Some(SpecificIteration::Number(number)) => {
                    if state.iteration == number && runtime.inside_complete(&state.inside) {
                        state.selected_inside_full = true;
                    }
                    state.iteration = state
                        .iteration
                        .saturating_add(1)
                        .min(number.saturating_add(1));
                    state.candidate_inside_full = false;
                }
                Some(SpecificIteration::Last) => {
                    state.candidate_inside_full =
                        runtime.header_has_exit && runtime.inside_complete(&state.inside);
                    state.iteration = 1;
                }
            }
            state.inside = runtime.zero_mask();
            runtime.tracking(state.iteration)
        } else if source_inside && target_inside {
            if matches!(runtime.selected, Some(SpecificIteration::Last))
                && runtime.header == *source
            {
                state.candidate_inside_full = false;
            }
            runtime.tracking(state.iteration)
        } else {
            false
        };
        runtime.apply(
            edge_element,
            track_inside,
            &mut state.inside,
            &mut state.outside,
        );
        runtime.apply(block, track_inside, &mut state.inside, &mut state.outside);
        if track_inside
            && runtime.uses_selected_iteration()
            && runtime.inside_complete(&state.inside)
        {
            state.selected_inside_full = true;
        }
        let violated = match runtime.selected {
            None | Some(SpecificIteration::Number(_)) => {
                state.selected_inside_full && runtime.outside_complete(&state.outside)
            }
            Some(SpecificIteration::Last) => {
                state.last_inside_full && runtime.outside_complete(&state.outside)
            }
        };
        if violated {
            return None;
        }
        next.push(state);
    }
    Some(next)
}

pub(super) fn sequence_resets(
    reset: &OrderedReset,
    loop_blocks: Option<&BTreeSet<BlockId>>,
    backedges: &BTreeSet<(BlockId, BlockId)>,
    source: &BlockId,
    target: &BlockId,
) -> bool {
    match reset {
        OrderedReset::Function => false,
        OrderedReset::LoopEntry { .. } => {
            loop_blocks.is_some_and(|blocks| !blocks.contains(source) && blocks.contains(target))
        }
        OrderedReset::LoopIteration { .. } | OrderedReset::LoopSpecific { .. } => {
            let entry = loop_blocks
                .is_some_and(|blocks| !blocks.contains(source) && blocks.contains(target));
            entry || backedges.contains(&(source.clone(), target.clone()))
        }
    }
}

pub(super) fn element_within_blocks(
    element: &InfeasibleElement,
    blocks: &BTreeSet<BlockId>,
) -> bool {
    match element {
        InfeasibleElement::Block { block } => blocks.contains(block),
        InfeasibleElement::Edge { source, target, .. } => {
            blocks.contains(source) && blocks.contains(target)
        }
    }
}

pub(super) fn loop_header_has_exit(
    cfg: &FunctionCfg,
    header: &BlockId,
    blocks: &BTreeSet<BlockId>,
) -> bool {
    cfg.blocks_by_address
        .values()
        .find(|node| cfg.graph[**node].id == *header)
        .is_some_and(|node| {
            cfg.graph
                .edges_directed(*node, petgraph::Direction::Outgoing)
                .any(|edge| !blocks.contains(&cfg.graph[edge.target()].id))
        })
}

pub(super) fn automaton_runtimes(
    cfg: &FunctionCfg,
    automata: &[OrderedAutomaton],
) -> Result<Vec<AutomatonRuntime>, IpetError> {
    let analysis = crate::cfg_graph::analyze(cfg);
    automata
        .iter()
        .map(|automaton| match &automaton.reset {
            OrderedReset::Function => Ok(AutomatonRuntime {
                pattern: automaton.pattern.clone(),
                reset: OrderedReset::Function,
                iteration_guard: None,
                all_mixed: false,
                loop_blocks: None,
                backedges: BTreeSet::new(),
                loop_header: None,
                header_has_exit: false,
                mixed: false,
                slot_outside: Vec::new(),
                outside_prefix: 0,
            }),
            OrderedReset::LoopEntry { header }
            | OrderedReset::LoopIteration { header }
            | OrderedReset::LoopSpecific { header, .. } => {
                let Some(loop_) = analysis.loops.iter().find(|loop_| loop_.header == *header)
                else {
                    return Err(IpetError::Unknown("ordered-loop-missing".to_owned()));
                };
                let backedges = if matches!(
                    automaton.reset,
                    OrderedReset::LoopIteration { .. } | OrderedReset::LoopSpecific { .. }
                ) {
                    loop_
                        .backedges
                        .iter()
                        .map(|edge| (edge.from.clone(), edge.to.clone()))
                        .collect()
                } else {
                    BTreeSet::new()
                };
                let blocks: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
                let header_has_exit = loop_header_has_exit(cfg, header, &blocks);
                let raw_specific = match &automaton.reset {
                    OrderedReset::LoopSpecific { iteration, .. } => Some(*iteration),
                    _ => None,
                };
                let slot_outside: Vec<bool> = automaton
                    .pattern
                    .iter()
                    .map(|element| !element_within_blocks(element, &blocks))
                    .collect();
                let has_inside = slot_outside.iter().any(|outside| !outside);
                let has_outside = slot_outside.iter().any(|outside| *outside);
                let iteration_scope = matches!(
                    automaton.reset,
                    OrderedReset::LoopIteration { .. } | OrderedReset::LoopSpecific { .. }
                );
                let mixed = iteration_scope && has_inside && has_outside;
                let all_mixed = mixed && raw_specific.is_none();
                let iteration_guard = raw_specific.or(all_mixed.then_some(SpecificIteration::Last));
                let outside_prefix = slot_outside.iter().take_while(|outside| **outside).count();
                Ok(AutomatonRuntime {
                    pattern: automaton.pattern.clone(),
                    reset: automaton.reset.clone(),
                    iteration_guard,
                    all_mixed,
                    loop_blocks: Some(blocks),
                    backedges,
                    loop_header: Some(header.clone()),
                    header_has_exit,
                    mixed,
                    slot_outside,
                    outside_prefix,
                })
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct AutomatonProgress {
    pub(super) slot: usize,
    pub(super) iteration: u32,
    pub(super) pending: bool,
    pub(super) last_pending: bool,
    /// Slot of the most recently completed iteration for mixed last-iteration
    /// matching; `usize::MAX` when no candidate is pending.
    pub(super) candidate_slot: usize,
}

impl AutomatonProgress {
    pub(super) const fn scoped(slot: usize, iteration: u32) -> Self {
        Self {
            slot,
            iteration,
            pending: false,
            last_pending: false,
            candidate_slot: usize::MAX,
        }
    }
}

pub(super) fn pattern_completed_progress(
    runtime: &AutomatonRuntime,
    state: &mut AutomatonProgress,
) -> bool {
    if runtime.all_mixed {
        return false;
    }
    if matches!(runtime.iteration_guard, Some(SpecificIteration::Last)) {
        if runtime.mixed && state.iteration == 0 {
            return false;
        }
        state.pending = true;
        true
    } else {
        false
    }
}

pub(super) fn automaton_slot_allowed(
    runtime: &AutomatonRuntime,
    state: AutomatonProgress,
    slot: usize,
) -> bool {
    if state.pending {
        return false;
    }
    if runtime.mixed && runtime.slot_outside.get(slot).copied().unwrap_or(false) {
        return true;
    }
    iteration_active(runtime.iteration_guard, state.iteration)
}

pub(super) fn advance_automaton_pattern(
    runtime: &AutomatonRuntime,
    state: &mut AutomatonProgress,
    edge_element: &InfeasibleElement,
    block: &InfeasibleElement,
) -> bool {
    if runtime.pattern.get(state.slot) == Some(edge_element)
        && automaton_slot_allowed(runtime, *state, state.slot)
    {
        state.slot += 1;
        if state.slot >= runtime.pattern.len() {
            return pattern_completed_progress(runtime, state);
        }
    }
    if runtime.pattern.get(state.slot) == Some(block)
        && automaton_slot_allowed(runtime, *state, state.slot)
    {
        state.slot += 1;
        if state.slot >= runtime.pattern.len() {
            return pattern_completed_progress(runtime, state);
        }
    }
    true
}

pub(super) fn initial_progress(
    runtimes: &[AutomatonRuntime],
    entry_block: &BlockId,
) -> Option<Vec<AutomatonProgress>> {
    let block = InfeasibleElement::Block {
        block: entry_block.clone(),
    };
    let mut progress = Vec::with_capacity(runtimes.len());
    for runtime in runtimes {
        let iteration = runtime.initial_iteration(entry_block);
        let mut state = AutomatonProgress::scoped(0, iteration);
        if runtime.pattern.first() == Some(&block) && automaton_slot_allowed(runtime, state, 0) {
            state.slot = 1;
            if state.slot >= runtime.pattern.len()
                && !pattern_completed_progress(runtime, &mut state)
            {
                return None;
            }
        }
        progress.push(state);
    }
    Some(progress)
}

pub(super) fn advance_progress(
    runtimes: &[AutomatonRuntime],
    progress: &[AutomatonProgress],
    source: &BlockId,
    target: &BlockId,
    edge_element: &InfeasibleElement,
) -> Option<Vec<AutomatonProgress>> {
    let block = InfeasibleElement::Block {
        block: target.clone(),
    };
    let mut next = Vec::with_capacity(runtimes.len());
    for (index, runtime) in runtimes.iter().enumerate() {
        let mut state = progress[index];
        let mut active = true;
        if let Some(specific) = runtime.iteration_guard {
            let old_iteration = state.iteration;
            let step = advance_specific_iteration(
                specific,
                runtime.loop_blocks.as_ref(),
                &runtime.backedges,
                runtime.loop_header.as_ref(),
                runtime.header_has_exit,
                state.iteration,
                state.pending,
                state.last_pending,
                source,
                target,
            )?;
            if runtime.mixed {
                match specific {
                    SpecificIteration::Number(target_iteration) => {
                        if matches!(step.action, IterationAction::Boundary)
                            && old_iteration < target_iteration
                        {
                            state.slot = runtime.outside_prefix;
                        }
                    }
                    SpecificIteration::Last => match step.action {
                        IterationAction::Boundary if old_iteration == 0 => {
                            state.slot = runtime.outside_prefix;
                            state.candidate_slot = usize::MAX;
                        }
                        IterationAction::Boundary => {
                            state.candidate_slot =
                                if !state.pending && state.slot > runtime.outside_prefix {
                                    state.slot
                                } else {
                                    usize::MAX
                                };
                            state.slot = runtime.outside_prefix;
                        }
                        IterationAction::Exit => {
                            if state.candidate_slot != usize::MAX {
                                state.slot = state.candidate_slot;
                            }
                            state.candidate_slot = usize::MAX;
                        }
                        IterationAction::None => {
                            if state.candidate_slot != usize::MAX
                                && runtime.loop_header.as_ref() == Some(source)
                                && runtime
                                    .loop_blocks
                                    .as_ref()
                                    .is_some_and(|blocks| blocks.contains(target))
                            {
                                state.candidate_slot = usize::MAX;
                            }
                        }
                    },
                }
                active = true;
            } else {
                if step.resets() {
                    state.slot = 0;
                }
                active = step.active(specific);
            }
            state.iteration = step.iteration;
            state.pending = step.pending;
            state.last_pending = step.last_pending;
        } else if runtime.reset_on(source, target) {
            state.slot = 0;
        }
        if active && !advance_automaton_pattern(runtime, &mut state, edge_element, &block) {
            return None;
        }
        next.push(state);
    }
    Some(next)
}

pub(super) struct ProductNode {
    pub(super) original: NodeIndex,
    pub(super) progress: Vec<AutomatonProgress>,
    pub(super) presence: Vec<PresenceState>,
}

pub(super) struct ProductEdge {
    pub(super) original: EdgeIndex,
    pub(super) from: usize,
    pub(super) to: usize,
}

pub(super) fn build_product_graph(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    reachable_nodes: &BTreeSet<NodeIndex>,
    runtimes: &[AutomatonRuntime],
    presence_runtimes: &[PresenceRuntime],
) -> Result<(Vec<ProductNode>, Vec<ProductEdge>), IpetError> {
    let entry_block = cfg.graph[entry].id.clone();
    let Some(start_progress) = initial_progress(runtimes, &entry_block) else {
        return Err(IpetError::Unknown("infeasible-ordered-entry".to_owned()));
    };
    let Some(start_presence) = initial_presence_progress(presence_runtimes, &entry_block) else {
        return Err(IpetError::Unknown("infeasible-presence-entry".to_owned()));
    };
    let mut index_by_key: BTreeMap<(NodeIndex, Vec<AutomatonProgress>, Vec<PresenceState>), usize> =
        BTreeMap::new();
    let mut nodes = vec![ProductNode {
        original: entry,
        progress: start_progress.clone(),
        presence: start_presence.clone(),
    }];
    index_by_key.insert((entry, start_progress, start_presence), 0);
    let mut edges = Vec::new();
    let mut queue = VecDeque::from([0usize]);
    while let Some(from) = queue.pop_front() {
        let node = &nodes[from];
        let source = node.original;
        let source_id = cfg.graph[source].id.clone();
        let progress = node.progress.clone();
        let presence = node.presence.clone();
        for edge in cfg
            .graph
            .edges_directed(source, petgraph::Direction::Outgoing)
        {
            let target = edge.target();
            if !reachable_nodes.contains(&target) {
                continue;
            }
            let target_id = cfg.graph[target].id.clone();
            let edge_element = InfeasibleElement::Edge {
                source: source_id.clone(),
                target: target_id.clone(),
                site: edge.weight().site,
            };
            let Some(next_progress) =
                advance_progress(runtimes, &progress, &source_id, &target_id, &edge_element)
            else {
                continue;
            };
            let Some(next_presence) = advance_presence_progress(
                presence_runtimes,
                &presence,
                &source_id,
                &target_id,
                &edge_element,
                &InfeasibleElement::Block {
                    block: target_id.clone(),
                },
            ) else {
                continue;
            };
            let key = (target, next_progress.clone(), next_presence.clone());
            let to = if let Some(index) = index_by_key.get(&key) {
                *index
            } else {
                if nodes.len() >= MAX_AUTOMATON_NODES {
                    return Err(IpetError::Unknown("ipet-automaton-too-large".to_owned()));
                }
                let index = nodes.len();
                nodes.push(ProductNode {
                    original: target,
                    progress: next_progress,
                    presence: next_presence,
                });
                index_by_key.insert(key, index);
                queue.push_back(index);
                index
            };
            if edges.len() >= MAX_AUTOMATON_EDGES {
                return Err(IpetError::Unknown("ipet-automaton-too-large".to_owned()));
            }
            edges.push(ProductEdge {
                original: edge.id(),
                from,
                to,
            });
        }
    }
    Ok((nodes, edges))
}

/// Remove product states that cannot reach a function exit. IPET flow
/// conservation alone permits circulations in such dead states.
pub(super) fn prune_dead_product_nodes(
    cfg: &FunctionCfg,
    reachable_nodes: &BTreeSet<NodeIndex>,
    nonexit_headers: &BTreeSet<NodeIndex>,
    nodes: Vec<ProductNode>,
    edges: Vec<ProductEdge>,
) -> Result<(Vec<ProductNode>, Vec<ProductEdge>), IpetError> {
    let has_reachable_outgoing = |node: NodeIndex| {
        cfg.graph
            .edges_directed(node, petgraph::Direction::Outgoing)
            .any(|edge| reachable_nodes.contains(&edge.target()))
    };
    let mut reverse = vec![Vec::new(); nodes.len()];
    for edge in &edges {
        reverse[edge.to].push(edge.from);
    }
    let mut live = vec![false; nodes.len()];
    let mut queue = VecDeque::new();
    for (index, node) in nodes.iter().enumerate() {
        if !has_reachable_outgoing(node.original) || nonexit_headers.contains(&node.original) {
            live[index] = true;
            queue.push_back(index);
        }
    }
    while let Some(index) = queue.pop_front() {
        for &source in &reverse[index] {
            if !live[source] {
                live[source] = true;
                queue.push_back(source);
            }
        }
    }
    if !live[0] {
        return Err(IpetError::Unknown("ordered-product-no-exit".to_owned()));
    }
    let mut index_by_old = vec![usize::MAX; nodes.len()];
    let mut pruned_nodes = Vec::new();
    for (old, node) in nodes.into_iter().enumerate() {
        if live[old] {
            index_by_old[old] = pruned_nodes.len();
            pruned_nodes.push(node);
        }
    }
    let mut pruned_edges = Vec::new();
    for edge in edges {
        let from = index_by_old[edge.from];
        let to = index_by_old[edge.to];
        if from != usize::MAX && to != usize::MAX {
            pruned_edges.push(ProductEdge {
                original: edge.original,
                from,
                to,
            });
        }
    }
    Ok((pruned_nodes, pruned_edges))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub(super) fn solve_function_with_automata(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    loops: &[LoopModel],
    automata: &[OrderedAutomaton],
    presence: &[PresenceAutomaton],
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
    cache_persistence: &CachePersistenceModels,
    cache_ccg: Option<&CcgModel>,
) -> Result<IpetOutcome, IpetError> {
    let runtimes = automaton_runtimes(cfg, automata)?;
    let presence_runtimes = presence_runtimes(cfg, presence)?;
    let nonexit_headers: BTreeSet<NodeIndex> = loops
        .iter()
        .filter(|loop_| !loop_.has_exit)
        .map(|loop_| loop_.header)
        .collect();
    let (nodes, edges) =
        build_product_graph(cfg, entry, reachable_nodes, &runtimes, &presence_runtimes)?;
    let (nodes, edges) =
        prune_dead_product_nodes(cfg, reachable_nodes, &nonexit_headers, nodes, edges)?;
    let node_by_block_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let mut vars = ProblemVariables::new();
    let node_variables: Vec<Variable> = nodes
        .iter()
        .map(|_| vars.add(good_lp::variable().integer().min(0.0)))
        .collect();
    let edge_variables: Vec<Variable> = edges
        .iter()
        .map(|_| vars.add(good_lp::variable().integer().min(0.0)))
        .collect();
    let mut exit_variables: BTreeMap<usize, Variable> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        if nonexit_headers.contains(&node.original) {
            exit_variables.insert(index, vars.add(good_lp::variable().integer().min(0.0)));
        }
    }
    if nodes
        .len()
        .saturating_add(edges.len())
        .saturating_add(exit_variables.len())
        > MAX_MODEL_VARIABLES
    {
        return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
    }

    let mut nodes_by_original: BTreeMap<NodeIndex, Vec<usize>> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        nodes_by_original
            .entry(node.original)
            .or_default()
            .push(index);
    }
    let mut edges_by_original: BTreeMap<EdgeIndex, Vec<usize>> = BTreeMap::new();
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (index, edge) in edges.iter().enumerate() {
        edges_by_original
            .entry(edge.original)
            .or_default()
            .push(index);
        incoming[edge.to].push(index);
        outgoing[edge.from].push(index);
    }

    let mut objective = Expression::from(0.0);
    for (index, node) in nodes.iter().enumerate() {
        let base = cache_persistence_base_cost(
            &cfg.graph[node.original],
            node.original,
            call_cycles,
            cache_persistence,
            cache_ccg,
        );
        objective += node_variables[index] * base;
    }
    for (index, edge) in edges.iter().enumerate() {
        if let Some(stall) = pipeline_stalls.get(&edge.original) {
            objective += edge_variables[index] * *stall;
        }
    }

    let block_expression = |block: &BlockId| -> Expression {
        let Some(node) = node_by_block_id.get(block) else {
            return Expression::from(0.0);
        };
        let Some(indices) = nodes_by_original.get(node) else {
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
    let has_reachable_outgoing: BTreeSet<NodeIndex> = reachable_nodes
        .iter()
        .copied()
        .filter(|node| {
            cfg.graph
                .edges_directed(*node, petgraph::Direction::Outgoing)
                .any(|edge| reachable_nodes.contains(&edge.target()))
        })
        .collect();
    for (index, node) in nodes.iter().enumerate() {
        let variable = node_variables[index];
        let mut incoming_flow = Expression::from(0.0);
        for edge in &incoming[index] {
            incoming_flow += edge_variables[*edge];
        }
        let entry_flow = if index == 0 { 1.0 } else { 0.0 };
        constraints.push(constraint::eq(
            Expression::from(variable) - incoming_flow,
            entry_flow,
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
        } else if has_reachable_outgoing.contains(&node.original) {
            constraints.push(constraint::leq(Expression::from(variable), 0.0));
        }
    }

    for loop_ in loops {
        let Some(header_indices) = nodes_by_original.get(&loop_.header) else {
            continue;
        };
        let mut header = Expression::from(0.0);
        for index in header_indices {
            header += node_variables[*index];
        }
        let mut entries = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
        for entry_edge in &loop_.entry_edges {
            if let Some(indices) = edges_by_original.get(entry_edge) {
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

    let mut cache_variables = 0_usize;
    let mut cache_conflicts = 0_usize;
    let mut cache_conflict_sets = 0_usize;
    let mut cache_conflict_lines = 0_usize;
    let block_execution = |node: NodeIndex| -> Expression {
        let mut expression = Expression::from(0.0);
        if let Some(indices) = nodes_by_original.get(&node) {
            for index in indices {
                expression += node_variables[*index];
            }
        }
        expression
    };
    let loop_entries = |loop_: &LoopModel| -> Expression {
        let mut expression = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
        for edge in &loop_.entry_edges {
            if let Some(indices) = edges_by_original.get(edge) {
                for index in indices {
                    expression += edge_variables[*index];
                }
            }
        }
        expression
    };
    let mut ccg_application: Option<CcgApplication> = None;
    if let Some(ccg_model) = cache_ccg {
        let application = ccg::add_constraints(
            &mut vars,
            ccg_model,
            &block_execution,
            &mut constraints,
            &mut objective,
        );
        cache_variables = cache_variables.saturating_add(application.variables);
        ccg_application = Some(application);
    }
    if !cache_persistence.is_empty() {
        for model in [&cache_persistence.instruction, &cache_persistence.data]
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
    }
    if nodes
        .len()
        .saturating_add(edges.len())
        .saturating_add(exit_variables.len())
        .saturating_add(cache_variables)
        > MAX_MODEL_VARIABLES
    {
        return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
    }

    let model = vars.maximise(objective.clone()).using(ipet_solver);
    let solution = model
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
    let mut partial = status != "optimal" || loops.iter().any(|loop_| !loop_.has_exit);
    let mut counts: BTreeMap<NodeIndex, u64> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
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
        let entry = counts.entry(node.original).or_default();
        *entry = entry
            .checked_add(count)
            .ok_or_else(|| IpetError::Unbounded("ipet-solver-bound-saturated".to_owned()))?;
        if *entry >= u64::from(i32::MAX as u32) {
            return Err(IpetError::Unbounded(
                "ipet-solver-bound-saturated".to_owned(),
            ));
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
    Ok(IpetOutcome {
        solution: CfgIpetSolution {
            solver: SOLVER_NAME.to_owned(),
            status: status.to_owned(),
            objective,
            partitioning: None,
            cache_model: cache_model_name(cache_ccg.is_some(), cache_conflicts, cache_persistence),
            cache_conflicts: cache_conflict_info(
                cache_conflict_sets,
                cache_conflict_lines,
                cache_conflicts,
            ),
            cache_ccg: ccg_application.as_ref().map(cache_ccg_info),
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelEdgeKind {
    Caller,
    EnterCall,
    CalleeEdge,
    ReturnCall,
}

pub(super) struct ModelNode {
    pub(super) block: BlockId,
    pub(super) caller: Option<NodeIndex>,
    pub(super) cost: f64,
}

pub(super) struct ModelEdge {
    pub(super) source: usize,
    pub(super) target: usize,
    pub(super) kind: ModelEdgeKind,
    /// Caller edge for `Caller`/`ReturnCall`, callee edge for `CalleeEdge`, and
    /// the replaced call-return edge for `EnterCall`.
    pub(super) original: EdgeIndex,
    pub(super) call: Option<usize>,
}

pub(super) struct InlineCallSpec {
    pub(super) id: usize,
    pub(super) caller_block: NodeIndex,
    pub(super) continuation: NodeIndex,
    pub(super) call_return_edge: EdgeIndex,
    pub(super) callee_index: usize,
    pub(super) callee_entry: NodeIndex,
    pub(super) callee_reachable: BTreeSet<NodeIndex>,
    pub(super) callee_loops: Vec<LoopModel>,
}

pub(super) struct ModelGraph {
    pub(super) nodes: Vec<ModelNode>,
    pub(super) edges: Vec<ModelEdge>,
    pub(super) entry: usize,
    pub(super) specs: Vec<InlineCallSpec>,
    pub(super) caller_nodes: BTreeMap<NodeIndex, usize>,
    pub(super) callee_nodes: Vec<BTreeMap<NodeIndex, usize>>,
    pub(super) caller_edge_models: BTreeMap<EdgeIndex, Vec<usize>>,
    pub(super) callee_edge_models: Vec<BTreeMap<EdgeIndex, Vec<usize>>>,
    pub(super) enter_edges: Vec<usize>,
    /// One spec id per `<call>` group, in pattern order.
    pub(super) constraint_groups: Vec<Vec<usize>>,
    /// One spec id per unordered cross-function group, in constraint order.
    pub(super) unordered_groups: Vec<Vec<usize>>,
    pub(super) outgoing: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CrossState {
    pub(super) slot: usize,
    pub(super) sub: usize,
    /// 1-based loop iteration while inside the reset loop; 0 outside. Unused
    /// for constraints without a specific iteration.
    pub(super) iteration: u32,
    /// The requested sequence completed in the current iteration of a
    /// last-iteration constraint. A loop exit rejects the path; a following
    /// body entry clears it because the completed iteration was not last.
    pub(super) pending: bool,
    /// The iteration that just ended at a backedge completed the sequence and
    /// the loop header can exit. Exiting at the header rejects the path; a
    /// following body entry clears the flag because the loop continues.
    pub(super) last_pending: bool,
    /// Slot of the most recently completed mixed-iteration prefix;
    /// `usize::MAX` when no candidate is pending.
    pub(super) candidate_slot: usize,
}

impl CrossState {
    pub(super) const fn unscoped(slot: usize, sub: usize) -> Self {
        Self {
            slot,
            sub,
            iteration: 0,
            pending: false,
            last_pending: false,
            candidate_slot: usize::MAX,
        }
    }

    pub(super) const fn scoped(slot: usize, sub: usize, iteration: u32) -> Self {
        Self {
            slot,
            sub,
            iteration,
            pending: false,
            last_pending: false,
            candidate_slot: usize::MAX,
        }
    }

    pub(super) const fn with_slot(self, slot: usize) -> Self {
        Self {
            slot,
            sub: 0,
            ..self
        }
    }

    pub(super) const fn with_pending(self) -> Self {
        Self {
            sub: 0,
            pending: true,
            ..self
        }
    }
}

pub(super) struct CrossGroupModel {
    pub(super) call: usize,
    pub(super) start: usize,
    pub(super) len: usize,
}

#[derive(Clone, Debug)]
pub(super) struct CrossUnorderedGroupModel {
    pub(super) spec: usize,
    pub(super) elements: Vec<InfeasibleElement>,
    pub(super) full: Vec<u64>,
    /// Group boundaries are inside the selected loop.
    pub(super) inside: bool,
}

impl CrossUnorderedGroupModel {
    pub(super) fn zero_mask(&self) -> Vec<u64> {
        vec![0; self.elements.len().div_ceil(64)]
    }

    pub(super) fn mask_full(&self, mask: &[u64]) -> bool {
        mask == self.full.as_slice()
    }

    pub(super) fn apply(&self, element: &InfeasibleElement, mask: &mut [u64]) {
        if let Some(index) = self
            .elements
            .iter()
            .position(|candidate| candidate == element)
        {
            mask[index / 64] |= 1_u64 << (index % 64);
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct CrossUnorderedModel {
    pub(super) caller_inside_elements: Vec<InfeasibleElement>,
    pub(super) caller_inside_full: Vec<u64>,
    pub(super) caller_outside_elements: Vec<InfeasibleElement>,
    pub(super) caller_outside_full: Vec<u64>,
    pub(super) groups: Vec<CrossUnorderedGroupModel>,
    /// Reset and enforce presence inside this loop; `None` is function
    /// invocation scope.
    pub(super) loop_blocks: Option<BTreeSet<BlockId>>,
    pub(super) backedges: BTreeSet<(BlockId, BlockId)>,
    /// `Some` limits presence to one selected loop iteration. `None` with
    /// `loop_blocks` spans all iterations of one loop entry or checks every
    /// iteration when `all_iterations` is set.
    pub(super) specific_iteration: Option<SpecificIteration>,
    pub(super) all_iterations: bool,
    pub(super) header: Option<BlockId>,
    pub(super) header_has_exit: bool,
}

impl CrossUnorderedModel {
    pub(super) fn zero_inside_caller_mask(&self) -> Vec<u64> {
        vec![0; self.caller_inside_elements.len().div_ceil(64)]
    }

    pub(super) fn zero_outside_caller_mask(&self) -> Vec<u64> {
        vec![0; self.caller_outside_elements.len().div_ceil(64)]
    }

    pub(super) fn mask_complete(mask: &[u64], full: &[u64]) -> bool {
        mask == full
    }

    pub(super) fn caller_apply(
        elements: &[InfeasibleElement],
        element: &InfeasibleElement,
        mask: &mut [u64],
    ) {
        if let Some(index) = elements.iter().position(|candidate| candidate == element) {
            mask[index / 64] |= 1_u64 << (index % 64);
        }
    }

    pub(super) fn clear_inside(&self, state: &mut CrossUnorderedState) {
        state.caller_inside = self.zero_inside_caller_mask();
        for (index, group) in self.groups.iter().enumerate() {
            if group.inside {
                state.group_masks[index] = group.zero_mask();
                state.group_present[index] = false;
            }
        }
    }

    pub(super) fn inside_complete(&self, state: &CrossUnorderedState) -> bool {
        Self::mask_complete(&state.caller_inside, &self.caller_inside_full)
            && self
                .groups
                .iter()
                .enumerate()
                .all(|(index, group)| !group.inside || state.group_present[index])
    }

    pub(super) fn outside_complete(&self, state: &CrossUnorderedState) -> bool {
        Self::mask_complete(&state.caller_outside, &self.caller_outside_full)
            && self
                .groups
                .iter()
                .enumerate()
                .all(|(index, group)| group.inside || state.group_present[index])
    }

    pub(super) fn tracking(&self, iteration: u32) -> bool {
        match self.specific_iteration {
            None => true,
            Some(SpecificIteration::Number(number)) => iteration == number,
            Some(SpecificIteration::Last) => iteration > 0,
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CrossUnorderedState {
    pub(super) active: bool,
    /// 1-based iteration while inside a loop; 0 outside. Kept at 1 for
    /// entry-scoped conflicts because they span all iterations.
    pub(super) iteration: u32,
    pub(super) caller_inside: Vec<u64>,
    pub(super) caller_outside: Vec<u64>,
    pub(super) group_masks: Vec<Vec<u64>>,
    pub(super) group_present: Vec<bool>,
    /// Last-iteration conflict: the iteration ending at a backedge completed
    /// all inside items, and a header exit would make it the last iteration.
    pub(super) candidate_inside_full: bool,
    /// Numeric selectors: the selected iteration completed all inside items.
    pub(super) selected_inside_full: bool,
    /// Last selectors: the last completed iteration completed all inside
    /// items. Outside items may still appear after the loop.
    pub(super) last_inside_full: bool,
    /// All-iteration selectors: some iteration completed all inside items.
    pub(super) any_inside_full: bool,
}

pub(super) struct CrossAutomatonModel {
    pub(super) slots: Vec<CrossFunctionSlot>,
    pub(super) groups: Vec<CrossGroupModel>,
    pub(super) reset: OrderedReset,
    pub(super) iteration_guard: Option<SpecificIteration>,
    pub(super) all_mixed: bool,
    pub(super) loop_blocks: Option<BTreeSet<BlockId>>,
    pub(super) backedges: BTreeSet<(BlockId, BlockId)>,
    /// The reset loop header.
    pub(super) loop_header: Option<BlockId>,
    /// The reset loop header has an outgoing edge that leaves the loop.
    pub(super) header_has_exit: bool,
    /// A specific-iteration conflict with slots on both sides of the loop.
    pub(super) mixed: bool,
    pub(super) slot_outside: Vec<bool>,
    /// Number of leading pattern slots outside the reset loop.
    pub(super) outside_prefix: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoopTransition {
    None,
    Entry,
    Backedge,
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IterationAction {
    /// Continue the current iteration.
    None,
    /// Enter a new iteration and reset pattern progress.
    Boundary,
    /// Leave the loop and reset pattern progress.
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IterationStep {
    pub(super) iteration: u32,
    pub(super) pending: bool,
    pub(super) last_pending: bool,
    pub(super) action: IterationAction,
}

impl IterationStep {
    pub(super) fn active(self, specific: SpecificIteration) -> bool {
        !self.pending && iteration_active(Some(specific), self.iteration)
    }

    pub(super) fn resets(self) -> bool {
        !matches!(self.action, IterationAction::None)
    }

    pub(super) fn boundary(self) -> bool {
        matches!(self.action, IterationAction::Boundary)
    }
}

pub(super) fn iteration_active(specific: Option<SpecificIteration>, iteration: u32) -> bool {
    match specific {
        None => true,
        Some(SpecificIteration::Number(number)) => iteration == number,
        Some(SpecificIteration::Last) => iteration > 0,
    }
}

pub(super) fn sequence_loop_transition(
    loop_blocks: Option<&BTreeSet<BlockId>>,
    backedges: &BTreeSet<(BlockId, BlockId)>,
    source: &BlockId,
    target: &BlockId,
) -> LoopTransition {
    let Some(blocks) = loop_blocks else {
        return LoopTransition::None;
    };
    match (blocks.contains(source), blocks.contains(target)) {
        (false, true) => LoopTransition::Entry,
        (true, false) => LoopTransition::Exit,
        (true, true) if backedges.contains(&(source.clone(), target.clone())) => {
            LoopTransition::Backedge
        }
        _ => LoopTransition::None,
    }
}

/// Advance the iteration counter and last-iteration state for a numeric or
/// last-iteration sequence.
#[allow(clippy::too_many_arguments)]
pub(super) fn advance_specific_iteration(
    specific: SpecificIteration,
    loop_blocks: Option<&BTreeSet<BlockId>>,
    backedges: &BTreeSet<(BlockId, BlockId)>,
    loop_header: Option<&BlockId>,
    header_has_exit: bool,
    iteration: u32,
    pending: bool,
    last_pending: bool,
    source: &BlockId,
    target: &BlockId,
) -> Option<IterationStep> {
    let transition = sequence_loop_transition(loop_blocks, backedges, source, target);
    match transition {
        LoopTransition::Entry => Some(IterationStep {
            iteration: 1,
            pending: false,
            last_pending: false,
            action: IterationAction::Boundary,
        }),
        LoopTransition::Backedge => {
            let iteration = match specific {
                SpecificIteration::Number(number) => {
                    iteration.saturating_add(1).min(number.saturating_add(1))
                }
                SpecificIteration::Last => 1,
            };
            let last_pending = matches!(specific, SpecificIteration::Last)
                && (pending || last_pending)
                && header_has_exit;
            Some(IterationStep {
                iteration,
                pending: false,
                last_pending,
                action: IterationAction::Boundary,
            })
        }
        LoopTransition::Exit => {
            let violated = if loop_header == Some(source) {
                last_pending
            } else {
                pending
            };
            if violated {
                None
            } else {
                Some(IterationStep {
                    iteration: 0,
                    pending: false,
                    last_pending: false,
                    action: IterationAction::Exit,
                })
            }
        }
        LoopTransition::None => {
            let last_pending = !(last_pending
                && loop_header == Some(source)
                && loop_blocks.is_some_and(|blocks| blocks.contains(target)));
            Some(IterationStep {
                iteration,
                pending,
                last_pending,
                action: IterationAction::None,
            })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CrossIterationStep {
    pub(super) state: CrossState,
    /// Pattern and group progress may advance in this state.
    pub(super) active: bool,
    /// The edge entered or left the loop iteration boundary.
    pub(super) boundary: bool,
}

impl CrossAutomatonModel {
    pub(super) fn reset_on(&self, source: &BlockId, target: &BlockId) -> bool {
        sequence_resets(
            &self.reset,
            self.loop_blocks.as_ref(),
            &self.backedges,
            source,
            target,
        )
    }

    pub(super) fn slot_allowed(&self, state: CrossState, slot: usize) -> bool {
        if state.pending {
            return false;
        }
        if self.mixed && self.slot_outside.get(slot).copied().unwrap_or(false) {
            return true;
        }
        iteration_active(self.iteration_guard, state.iteration)
    }

    pub(super) fn initial_iteration(&self, entry_block: &BlockId) -> u32 {
        if self.iteration_guard.is_none() {
            return 0;
        }
        u32::from(
            self.loop_blocks
                .as_ref()
                .is_some_and(|blocks| blocks.contains(entry_block)),
        )
    }

    pub(super) fn advance_iteration(
        &self,
        state: CrossState,
        source: &BlockId,
        target: &BlockId,
    ) -> Option<CrossIterationStep> {
        let Some(specific) = self.iteration_guard else {
            if self.reset_on(source, target) {
                return Some(CrossIterationStep {
                    state: CrossState::unscoped(0, 0),
                    active: true,
                    boundary: true,
                });
            }
            return Some(CrossIterationStep {
                state,
                active: true,
                boundary: false,
            });
        };
        let step = advance_specific_iteration(
            specific,
            self.loop_blocks.as_ref(),
            &self.backedges,
            self.loop_header.as_ref(),
            self.header_has_exit,
            state.iteration,
            state.pending,
            state.last_pending,
            source,
            target,
        )?;
        let mut next = state;
        if self.mixed {
            match specific {
                SpecificIteration::Number(target_iteration) => {
                    if matches!(step.action, IterationAction::Boundary)
                        && state.iteration < target_iteration
                    {
                        next.slot = self.outside_prefix;
                    }
                    if matches!(
                        step.action,
                        IterationAction::Boundary | IterationAction::Exit
                    ) {
                        next.sub = 0;
                    }
                }
                SpecificIteration::Last => match step.action {
                    IterationAction::Boundary if state.iteration == 0 => {
                        next.slot = self.outside_prefix;
                        next.sub = 0;
                        next.candidate_slot = usize::MAX;
                    }
                    IterationAction::Boundary => {
                        next.candidate_slot = if !state.pending && state.slot > self.outside_prefix
                        {
                            state.slot
                        } else {
                            usize::MAX
                        };
                        next.slot = self.outside_prefix;
                        next.sub = 0;
                    }
                    IterationAction::Exit => {
                        if next.candidate_slot != usize::MAX {
                            next.slot = next.candidate_slot;
                        }
                        next.candidate_slot = usize::MAX;
                        next.sub = 0;
                    }
                    IterationAction::None => {
                        if next.candidate_slot != usize::MAX
                            && self.loop_header.as_ref() == Some(source)
                            && self
                                .loop_blocks
                                .as_ref()
                                .is_some_and(|blocks| blocks.contains(target))
                        {
                            next.candidate_slot = usize::MAX;
                        }
                    }
                },
            }
        } else if step.resets() {
            next.slot = 0;
            next.sub = 0;
        }
        next.iteration = step.iteration;
        next.pending = step.pending;
        next.last_pending = step.last_pending;
        Some(CrossIterationStep {
            state: next,
            active: step.active(specific),
            boundary: step.boundary(),
        })
    }
}

pub(super) fn caller_node_by_block(cfg: &FunctionCfg, block: &BlockId) -> Option<NodeIndex> {
    cfg.blocks_by_address
        .values()
        .copied()
        .find(|node| &cfg.graph[*node].id == block)
}

pub(super) fn inline_call_return(
    cfg: &FunctionCfg,
    caller_block: NodeIndex,
    call_return: &InfeasibleElement,
) -> Result<(EdgeIndex, NodeIndex), IpetError> {
    let InfeasibleElement::Edge { target, site, .. } = call_return else {
        return Err(IpetError::Unknown("cross-function-call-return".to_owned()));
    };
    let mut candidates = cfg
        .graph
        .edges_directed(caller_block, petgraph::Direction::Outgoing)
        .filter(|edge| {
            edge.weight().kind == crate::cfg::CfgEdgeKind::CallReturn
                && cfg.graph[edge.target()].id == *target
                && edge.weight().site == *site
        });
    let edge = candidates
        .next()
        .ok_or_else(|| IpetError::Unknown("cross-function-call-return-missing".to_owned()))?;
    if candidates.next().is_some() {
        return Err(IpetError::Unknown(
            "cross-function-call-return-ambiguous".to_owned(),
        ));
    }
    Ok((edge.id(), edge.target()))
}

#[allow(
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub(super) fn build_cross_model(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    entry: NodeIndex,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    cross: &[&CrossFunctionConstraint],
    unordered: &[&CrossFunctionConstraint],
) -> Result<ModelGraph, IpetError> {
    let mut specs: Vec<InlineCallSpec> = Vec::new();
    let mut spec_by_key: BTreeMap<(NodeIndex, EdgeIndex, FunctionId), usize> = BTreeMap::new();
    let mut constraint_groups: Vec<Vec<usize>> = Vec::with_capacity(cross.len());
    let mut unordered_groups: Vec<Vec<usize>> = Vec::with_capacity(unordered.len());
    let all_constraints: Vec<(&CrossFunctionConstraint, bool)> = cross
        .iter()
        .map(|constraint| (*constraint, true))
        .chain(unordered.iter().map(|constraint| (*constraint, false)))
        .collect();
    for (constraint, ordered) in all_constraints {
        let mut group_specs = Vec::with_capacity(constraint.groups.len());
        for group in &constraint.groups {
            let caller_block = caller_node_by_block(cfg, &group.call_block).ok_or_else(|| {
                IpetError::Unknown("cross-function-call-block-missing".to_owned())
            })?;
            let callee_index = program
                .functions
                .iter()
                .position(|function| function.id == group.callee)
                .ok_or_else(|| IpetError::Unknown("cross-function-callee-missing".to_owned()))?;
            let callee = &program.functions[callee_index];
            let callee_entry = callee
                .cfg
                .entry
                .ok_or_else(|| IpetError::Unknown("cross-function-callee-entry".to_owned()))?;
            let analysis = crate::cfg_graph::analyze(&callee.cfg);
            let reachable_ids: BTreeSet<BlockId> = analysis.reachable.iter().cloned().collect();
            let callee_reachable: BTreeSet<NodeIndex> = callee
                .cfg
                .blocks_by_address
                .values()
                .copied()
                .filter(|node| reachable_ids.contains(&callee.cfg.graph[*node].id))
                .collect();
            if callee_reachable.is_empty() {
                return Err(IpetError::Unknown(
                    "cross-function-callee-unreachable".to_owned(),
                ));
            }
            let callee_chain = match scope {
                FactScope::Context(context) => {
                    Some(callee_context(function_id, context, Some(group.call_site)))
                }
                FactScope::Insensitive => None,
            };
            let callee_scope = callee_chain
                .as_ref()
                .map_or(FactScope::Insensitive, |chain| FactScope::Context(chain));
            let callee_loops =
                build_loops(&callee.cfg, callee_entry, &analysis, facts, callee_scope).map_err(
                    |error| match error {
                        IpetError::Unbounded(reason) | IpetError::Unknown(reason) => {
                            IpetError::Unknown(format!("cross-function-callee-{reason}"))
                        }
                    },
                )?;
            let (call_return_edge, continuation) =
                inline_call_return(cfg, caller_block, &group.call_return)?;
            let key = (caller_block, call_return_edge, callee.id.clone());
            let spec_id = if let Some(&id) = spec_by_key.get(&key) {
                id
            } else {
                let id = specs.len();
                specs.push(InlineCallSpec {
                    id,
                    caller_block,
                    continuation,
                    call_return_edge,
                    callee_index,
                    callee_entry,
                    callee_reachable,
                    callee_loops,
                });
                spec_by_key.insert(key, id);
                id
            };
            group_specs.push(spec_id);
        }
        if group_specs.is_empty() {
            return Err(IpetError::Unknown(
                "cross-function-groups-missing".to_owned(),
            ));
        }
        if ordered {
            constraint_groups.push(group_specs);
        } else {
            unordered_groups.push(group_specs);
        }
    }

    let mut nodes = Vec::new();
    let mut caller_nodes = BTreeMap::new();
    let mut caller_order: Vec<NodeIndex> = reachable_nodes.iter().copied().collect();
    caller_order.sort_by_key(|node| (cfg.graph[*node].address, node.index()));
    for node in caller_order {
        let block = &cfg.graph[node];
        let base = block.cycles.map_or(0.0, |cycles| cycles.max);
        let call = call_cycles.get(&node).copied().unwrap_or(0.0);
        let index = nodes.len();
        nodes.push(ModelNode {
            block: block.id.clone(),
            caller: Some(node),
            cost: base + call,
        });
        caller_nodes.insert(node, index);
    }
    let entry_model = *caller_nodes
        .get(&entry)
        .ok_or_else(|| IpetError::Unknown("entry-unreachable".to_owned()))?;

    let mut callee_nodes = Vec::with_capacity(specs.len());
    for spec in &specs {
        let callee = &program.functions[spec.callee_index];
        let mut order: Vec<NodeIndex> = spec.callee_reachable.iter().copied().collect();
        order.sort_by_key(|node| (callee.cfg.graph[*node].address, node.index()));
        let mut map = BTreeMap::new();
        for node in order {
            let index = nodes.len();
            nodes.push(ModelNode {
                block: callee.cfg.graph[node].id.clone(),
                caller: None,
                cost: 0.0,
            });
            map.insert(node, index);
        }
        callee_nodes.push(map);
    }

    let removed: BTreeSet<EdgeIndex> = specs.iter().map(|spec| spec.call_return_edge).collect();
    let mut edges = Vec::new();
    let mut caller_edge_models: BTreeMap<EdgeIndex, Vec<usize>> = BTreeMap::new();
    let mut caller_edges: Vec<(EdgeIndex, NodeIndex, NodeIndex, u64)> = cfg
        .graph
        .edge_references()
        .filter(|edge| {
            reachable_nodes.contains(&edge.source())
                && reachable_nodes.contains(&edge.target())
                && !removed.contains(&edge.id())
        })
        .map(|edge| (edge.id(), edge.source(), edge.target(), edge.weight().site))
        .collect();
    caller_edges.sort_by_key(|(_, source, target, site)| {
        (
            cfg.graph[*source].address,
            cfg.graph[*target].address,
            *site,
            source.index(),
            target.index(),
        )
    });
    for (id, source, target, _) in caller_edges {
        let index = edges.len();
        edges.push(ModelEdge {
            source: caller_nodes[&source],
            target: caller_nodes[&target],
            kind: ModelEdgeKind::Caller,
            original: id,
            call: None,
        });
        caller_edge_models.entry(id).or_default().push(index);
    }

    let mut callee_edge_models: Vec<BTreeMap<EdgeIndex, Vec<usize>>> =
        vec![BTreeMap::new(); specs.len()];
    let mut enter_edges = vec![0; specs.len()];
    for spec in &specs {
        let callee = &program.functions[spec.callee_index];
        let enter_index = edges.len();
        edges.push(ModelEdge {
            source: caller_nodes[&spec.caller_block],
            target: callee_nodes[spec.id][&spec.callee_entry],
            kind: ModelEdgeKind::EnterCall,
            original: spec.call_return_edge,
            call: Some(spec.id),
        });
        enter_edges[spec.id] = enter_index;

        let mut callee_edges: Vec<(EdgeIndex, NodeIndex, NodeIndex, u64)> = callee
            .cfg
            .graph
            .edge_references()
            .filter(|edge| {
                spec.callee_reachable.contains(&edge.source())
                    && spec.callee_reachable.contains(&edge.target())
            })
            .map(|edge| (edge.id(), edge.source(), edge.target(), edge.weight().site))
            .collect();
        callee_edges.sort_by_key(|(_, source, target, site)| {
            (
                callee.cfg.graph[*source].address,
                callee.cfg.graph[*target].address,
                *site,
                source.index(),
                target.index(),
            )
        });
        for (id, source, target, _) in callee_edges {
            let index = edges.len();
            edges.push(ModelEdge {
                source: callee_nodes[spec.id][&source],
                target: callee_nodes[spec.id][&target],
                kind: ModelEdgeKind::CalleeEdge,
                original: id,
                call: Some(spec.id),
            });
            callee_edge_models[spec.id]
                .entry(id)
                .or_default()
                .push(index);
        }

        let mut exit_nodes: BTreeSet<NodeIndex> = spec
            .callee_reachable
            .iter()
            .copied()
            .filter(|node| {
                !callee
                    .cfg
                    .graph
                    .edges_directed(*node, petgraph::Direction::Outgoing)
                    .any(|edge| spec.callee_reachable.contains(&edge.target()))
            })
            .collect();
        for loop_ in &spec.callee_loops {
            if !loop_.has_exit && spec.callee_reachable.contains(&loop_.header) {
                exit_nodes.insert(loop_.header);
            }
        }
        let mut exit_nodes: Vec<NodeIndex> = exit_nodes.into_iter().collect();
        exit_nodes.sort_by_key(|node| (callee.cfg.graph[*node].address, node.index()));
        for node in exit_nodes {
            edges.push(ModelEdge {
                source: callee_nodes[spec.id][&node],
                target: caller_nodes[&spec.continuation],
                kind: ModelEdgeKind::ReturnCall,
                original: spec.call_return_edge,
                call: Some(spec.id),
            });
        }
    }

    let mut outgoing = vec![Vec::new(); nodes.len()];
    for (index, edge) in edges.iter().enumerate() {
        outgoing[edge.source].push(index);
    }

    Ok(ModelGraph {
        nodes,
        edges,
        entry: entry_model,
        specs,
        caller_nodes,
        callee_nodes,
        caller_edge_models,
        callee_edge_models,
        enter_edges,
        constraint_groups,
        unordered_groups,
        outgoing,
    })
}

pub(super) fn cross_slot_classification(
    slots: &[CrossFunctionSlot],
    groups: &[CrossGroupModel],
    constraint: &CrossFunctionConstraint,
    blocks: &BTreeSet<BlockId>,
    specific: bool,
) -> (bool, Vec<bool>, usize) {
    let slot_outside: Vec<bool> = slots
        .iter()
        .enumerate()
        .map(|(index, slot)| match slot {
            CrossFunctionSlot::Caller(element) => !element_within_blocks(element, blocks),
            CrossFunctionSlot::Callee(_) => groups
                .iter()
                .find(|group| index >= group.start && index < group.start + group.len)
                .is_none_or(|group| {
                    !blocks.contains(&constraint.groups[group.call].call_block)
                        || !blocks.contains(&constraint.groups[group.call].continuation)
                }),
        })
        .collect();
    let has_inside = slot_outside.iter().any(|outside| !outside);
    let has_outside = slot_outside.iter().any(|outside| *outside);
    let outside_prefix = slot_outside.iter().take_while(|outside| **outside).count();
    (
        specific && has_inside && has_outside,
        slot_outside,
        outside_prefix,
    )
}

#[allow(clippy::too_many_lines)]
pub(super) fn cross_automaton_models(
    model: &ModelGraph,
    cfg: &FunctionCfg,
    cross: &[&CrossFunctionConstraint],
) -> Result<Vec<CrossAutomatonModel>, IpetError> {
    let analysis = crate::cfg_graph::analyze(cfg);
    if model.constraint_groups.len() != cross.len() {
        return Err(IpetError::Unknown("cross-function-model".to_owned()));
    }
    cross
        .iter()
        .zip(&model.constraint_groups)
        .map(|(constraint, specs)| {
            if specs.len() != constraint.groups.len() {
                return Err(IpetError::Unknown("cross-function-groups".to_owned()));
            }
            let slots = constraint.pattern.clone();
            let mut groups = Vec::with_capacity(constraint.groups.len());
            let mut covered = BTreeSet::new();
            let mut previous_end = 0_usize;
            for (group, &call) in constraint.groups.iter().zip(specs) {
                let start = group.slot_start;
                let len = group.slot_len;
                let end = start.saturating_add(len);
                if len == 0
                    || end > slots.len()
                    || start < previous_end
                    || slots[start..end]
                        .iter()
                        .any(|slot| matches!(slot, CrossFunctionSlot::Caller(_)))
                {
                    return Err(IpetError::Unknown(
                        "cross-function-pattern-order".to_owned(),
                    ));
                }
                for index in start..end {
                    if !covered.insert(index) {
                        return Err(IpetError::Unknown(
                            "cross-function-pattern-order".to_owned(),
                        ));
                    }
                }
                groups.push(CrossGroupModel { call, start, len });
                previous_end = end;
            }
            if slots.iter().enumerate().any(|(index, slot)| {
                matches!(slot, CrossFunctionSlot::Callee(_)) && !covered.contains(&index)
            }) {
                return Err(IpetError::Unknown(
                    "cross-function-pattern-order".to_owned(),
                ));
            }
            let (loop_blocks, backedges, loop_header, header_has_exit) = match &constraint.reset {
                OrderedReset::Function => (None, BTreeSet::new(), None, false),
                OrderedReset::LoopEntry { header }
                | OrderedReset::LoopIteration { header }
                | OrderedReset::LoopSpecific { header, .. } => {
                    let Some(loop_) = analysis.loops.iter().find(|loop_| loop_.header == *header)
                    else {
                        return Err(IpetError::Unknown("ordered-loop-missing".to_owned()));
                    };
                    let backedges = if matches!(
                        constraint.reset,
                        OrderedReset::LoopIteration { .. } | OrderedReset::LoopSpecific { .. }
                    ) {
                        loop_
                            .backedges
                            .iter()
                            .map(|edge| (edge.from.clone(), edge.to.clone()))
                            .collect()
                    } else {
                        BTreeSet::new()
                    };
                    let blocks: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
                    let header_has_exit = loop_header_has_exit(cfg, header, &blocks);
                    (
                        Some(blocks),
                        backedges,
                        Some(header.clone()),
                        header_has_exit,
                    )
                }
            };
            if constraint.specific_iteration.is_some()
                && !matches!(
                    constraint.reset,
                    OrderedReset::LoopIteration { .. } | OrderedReset::LoopSpecific { .. }
                )
            {
                return Err(IpetError::Unknown("specific-iteration-scope".to_owned()));
            }
            let (mixed, slot_outside, outside_prefix) = loop_blocks.as_ref().map_or_else(
                || (false, vec![false; slots.len()], 0),
                |blocks| {
                    cross_slot_classification(
                        &slots,
                        &groups,
                        constraint,
                        blocks,
                        matches!(
                            constraint.reset,
                            OrderedReset::LoopIteration { .. } | OrderedReset::LoopSpecific { .. }
                        ),
                    )
                },
            );
            let all_mixed = mixed && constraint.specific_iteration.is_none();
            let iteration_guard = constraint
                .specific_iteration
                .or(all_mixed.then_some(SpecificIteration::Last));
            Ok(CrossAutomatonModel {
                slots,
                groups,
                reset: constraint.reset.clone(),
                iteration_guard,
                all_mixed,
                loop_blocks,
                backedges,
                loop_header,
                header_has_exit,
                mixed,
                slot_outside,
                outside_prefix,
            })
        })
        .collect()
}

pub(super) fn caller_edge_element(cfg: &FunctionCfg, edge: EdgeIndex) -> InfeasibleElement {
    let (source, target) = cfg
        .graph
        .edge_endpoints(edge)
        .expect("model graph edge endpoint");
    InfeasibleElement::Edge {
        source: cfg.graph[source].id.clone(),
        target: cfg.graph[target].id.clone(),
        site: cfg.graph[edge].site,
    }
}

pub(super) fn callee_edge_element(cfg: &FunctionCfg, edge: EdgeIndex) -> InfeasibleElement {
    caller_edge_element(cfg, edge)
}

pub(super) fn slot_matches_callee_edge(slot: &CrossFunctionSlot, edge: &InfeasibleElement) -> bool {
    matches!(slot, CrossFunctionSlot::Callee(candidate) if candidate == edge)
}

pub(super) fn slot_matches_callee_block(slot: &CrossFunctionSlot, block: &BlockId) -> bool {
    matches!(
        slot,
        CrossFunctionSlot::Callee(InfeasibleElement::Block { block: candidate })
            if candidate == block
    )
}

pub(super) fn pattern_completed(
    automaton: &CrossAutomatonModel,
    state: CrossState,
) -> Option<CrossState> {
    if automaton.all_mixed {
        return None;
    }
    if matches!(automaton.iteration_guard, Some(SpecificIteration::Last)) {
        if automaton.mixed && state.iteration == 0 {
            return None;
        }
        Some(state.with_pending())
    } else {
        None
    }
}

pub(super) fn advance_cross_caller(
    automaton: &CrossAutomatonModel,
    state: CrossState,
    edge: &InfeasibleElement,
    target: &BlockId,
) -> Option<CrossState> {
    let mut slot = state.slot;
    if slot < automaton.slots.len()
        && automaton.slot_allowed(state, slot)
        && matches!(&automaton.slots[slot], CrossFunctionSlot::Caller(candidate) if candidate == edge)
    {
        slot += 1;
        if slot == automaton.slots.len() {
            return pattern_completed(automaton, state);
        }
    }
    let block = InfeasibleElement::Block {
        block: target.clone(),
    };
    if slot < automaton.slots.len()
        && automaton.slot_allowed(state, slot)
        && matches!(&automaton.slots[slot], CrossFunctionSlot::Caller(candidate) if candidate == &block)
    {
        slot += 1;
        if slot == automaton.slots.len() {
            return pattern_completed(automaton, state);
        }
    }
    Some(state.with_slot(slot))
}

pub(super) fn initial_cross_state(
    automaton: &CrossAutomatonModel,
    entry_block: &BlockId,
) -> Option<CrossState> {
    let iteration = automaton.initial_iteration(entry_block);
    let state = CrossState::scoped(0, 0, iteration);
    if let Some(CrossFunctionSlot::Caller(InfeasibleElement::Block { block })) =
        automaton.slots.first()
        && block == entry_block
        && automaton.slot_allowed(state, 0)
    {
        let slot = 1;
        if slot == automaton.slots.len() {
            return pattern_completed(automaton, state);
        }
        return Some(state.with_slot(slot));
    }
    Some(state)
}

pub(super) fn cross_group_for_call(
    automaton: &CrossAutomatonModel,
    call: Option<usize>,
    slot: usize,
) -> Option<&CrossGroupModel> {
    let call = call?;
    automaton
        .groups
        .iter()
        .find(|group| group.call == call && group.start == slot)
}

pub(super) fn advance_cross_state(
    model: &ModelGraph,
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    automaton: &CrossAutomatonModel,
    state: CrossState,
    edge: &ModelEdge,
) -> Option<CrossState> {
    match edge.kind {
        ModelEdgeKind::Caller => {
            let (source, target_node) = cfg
                .graph
                .edge_endpoints(edge.original)
                .expect("model graph caller edge endpoint");
            let step = automaton.advance_iteration(
                state,
                &cfg.graph[source].id,
                &cfg.graph[target_node].id,
            )?;
            if !step.active && !automaton.mixed {
                return Some(step.state);
            }
            let element = caller_edge_element(cfg, edge.original);
            let target = &model.nodes[edge.target].block;
            advance_cross_caller(automaton, step.state, &element, target)
        }
        ModelEdgeKind::EnterCall => {
            let Some(group) = cross_group_for_call(automaton, edge.call, state.slot) else {
                return Some(state);
            };
            if !automaton.slot_allowed(state, group.start) {
                return Some(state);
            }
            let mut sub = 0;
            if slot_matches_callee_block(
                &automaton.slots[group.start],
                &model.nodes[edge.target].block,
            ) {
                sub = 1;
            }
            Some(CrossState { sub, ..state })
        }
        ModelEdgeKind::CalleeEdge => {
            let Some(group) = cross_group_for_call(automaton, edge.call, state.slot) else {
                return Some(state);
            };
            if !automaton.slot_allowed(state, group.start) {
                return Some(state);
            }
            let spec = &model.specs[group.call];
            let callee = &program.functions[spec.callee_index];
            let element = callee_edge_element(&callee.cfg, edge.original);
            let target = &model.nodes[edge.target].block;
            let mut sub = state.sub;
            if sub < group.len {
                if slot_matches_callee_edge(&automaton.slots[group.start + sub], &element) {
                    sub += 1;
                }
                if sub < group.len
                    && slot_matches_callee_block(&automaton.slots[group.start + sub], target)
                {
                    sub += 1;
                }
            }
            Some(CrossState { sub, ..state })
        }
        ModelEdgeKind::ReturnCall => {
            let (source, target_node) = cfg
                .graph
                .edge_endpoints(edge.original)
                .expect("model graph caller edge endpoint");
            let step = automaton.advance_iteration(
                state,
                &cfg.graph[source].id,
                &cfg.graph[target_node].id,
            )?;
            if !step.active && !automaton.mixed {
                return Some(step.state);
            }
            let mut slot = step.state.slot;
            if !step.boundary
                && automaton.slot_allowed(step.state, step.state.slot)
                && let Some(group) = cross_group_for_call(automaton, edge.call, step.state.slot)
                && step.state.sub == group.len
            {
                slot = group.start + group.len;
                if slot == automaton.slots.len() {
                    return pattern_completed(automaton, step.state);
                }
            }
            let element = caller_edge_element(cfg, edge.original);
            let target = &model.nodes[edge.target].block;
            advance_cross_caller(automaton, step.state.with_slot(slot), &element, target)
        }
    }
}

pub(super) fn advance_existing_on_model(
    cfg: &FunctionCfg,
    runtimes: &[AutomatonRuntime],
    progress: &[AutomatonProgress],
    edge: &ModelEdge,
) -> Option<Vec<AutomatonProgress>> {
    match edge.kind {
        ModelEdgeKind::Caller | ModelEdgeKind::ReturnCall => {
            let (source, target) = cfg
                .graph
                .edge_endpoints(edge.original)
                .expect("model graph caller edge endpoint");
            let element = caller_edge_element(cfg, edge.original);
            advance_progress(
                runtimes,
                progress,
                &cfg.graph[source].id,
                &cfg.graph[target].id,
                &element,
            )
        }
        ModelEdgeKind::EnterCall | ModelEdgeKind::CalleeEdge => Some(progress.to_vec()),
    }
}

pub(super) fn advance_presence_on_model(
    cfg: &FunctionCfg,
    runtimes: &[PresenceRuntime],
    progress: &[PresenceState],
    edge: &ModelEdge,
) -> Option<Vec<PresenceState>> {
    match edge.kind {
        ModelEdgeKind::Caller | ModelEdgeKind::ReturnCall => {
            let (source, target) = cfg
                .graph
                .edge_endpoints(edge.original)
                .expect("model graph caller edge endpoint");
            let source_id = cfg.graph[source].id.clone();
            let target_id = cfg.graph[target].id.clone();
            advance_presence_progress(
                runtimes,
                progress,
                &source_id,
                &target_id,
                &InfeasibleElement::Edge {
                    source: source_id.clone(),
                    target: target_id.clone(),
                    site: cfg.graph[edge.original].site,
                },
                &InfeasibleElement::Block {
                    block: target_id.clone(),
                },
            )
        }
        ModelEdgeKind::EnterCall | ModelEdgeKind::CalleeEdge => Some(progress.to_vec()),
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn cross_unordered_models(
    model: &ModelGraph,
    cfg: &FunctionCfg,
    constraints: &[&CrossFunctionConstraint],
) -> Result<Vec<CrossUnorderedModel>, IpetError> {
    if model.unordered_groups.len() != constraints.len() {
        return Err(IpetError::Unknown("cross-unordered-model".to_owned()));
    }
    let analysis = crate::cfg_graph::analyze(cfg);
    constraints
        .iter()
        .zip(&model.unordered_groups)
        .map(|(constraint, specs)| {
            if specs.len() != constraint.groups.len() {
                return Err(IpetError::Unknown("cross-unordered-groups".to_owned()));
            }
            let (
                loop_blocks,
                backedges,
                header,
                header_has_exit,
                specific_iteration,
                all_iterations,
            ) = match &constraint.reset {
                OrderedReset::Function => (None, BTreeSet::new(), None, false, None, false),
                OrderedReset::LoopEntry { header }
                | OrderedReset::LoopIteration { header }
                | OrderedReset::LoopSpecific { header, .. } => {
                    let Some(loop_) = analysis.loops.iter().find(|loop_| loop_.header == *header)
                    else {
                        return Err(IpetError::Unknown(
                            "cross-unordered-loop-missing".to_owned(),
                        ));
                    };
                    let blocks: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
                    let specific = match &constraint.reset {
                        OrderedReset::LoopSpecific { iteration, .. } => Some(*iteration),
                        _ => None,
                    };
                    (
                        Some(blocks.clone()),
                        loop_
                            .backedges
                            .iter()
                            .map(|edge| (edge.from.clone(), edge.to.clone()))
                            .collect(),
                        Some(header.clone()),
                        loop_header_has_exit(cfg, header, &blocks),
                        specific,
                        matches!(constraint.reset, OrderedReset::LoopIteration { .. }),
                    )
                }
            };
            let full_mask = |len: usize| {
                let mut full = vec![0_u64; len.div_ceil(64)];
                for index in 0..len {
                    full[index / 64] |= 1_u64 << (index % 64);
                }
                full
            };
            let inside_blocks = if specific_iteration.is_some() || all_iterations {
                loop_blocks.as_ref()
            } else {
                None
            };
            let mut caller_inside = Vec::new();
            let mut caller_outside = Vec::new();
            for element in constraint.pattern.iter().filter_map(|slot| match slot {
                CrossFunctionSlot::Caller(element) => Some(element),
                CrossFunctionSlot::Callee(_) => None,
            }) {
                let inside =
                    inside_blocks.is_none_or(|blocks| element_within_blocks(element, blocks));
                if inside {
                    caller_inside.push(element.clone());
                } else {
                    caller_outside.push(element.clone());
                }
            }
            let caller_inside_full = full_mask(caller_inside.len());
            let caller_outside_full = full_mask(caller_outside.len());
            let mut groups = Vec::with_capacity(constraint.groups.len());
            for (group, &spec) in constraint.groups.iter().zip(specs) {
                let start = group.slot_start;
                let end = start.saturating_add(group.slot_len);
                if group.slot_len == 0 || end > constraint.pattern.len() {
                    return Err(IpetError::Unknown(
                        "cross-unordered-pattern-order".to_owned(),
                    ));
                }
                let elements: Vec<InfeasibleElement> = constraint.pattern[start..end]
                    .iter()
                    .filter_map(|slot| match slot {
                        CrossFunctionSlot::Callee(element) => Some(element.clone()),
                        CrossFunctionSlot::Caller(_) => None,
                    })
                    .collect();
                if elements.is_empty() {
                    return Err(IpetError::Unknown(
                        "cross-unordered-pattern-order".to_owned(),
                    ));
                }
                let inside = inside_blocks.is_none_or(|blocks| {
                    let call_block = blocks.contains(&group.call_block);
                    let continuation = blocks.contains(&group.continuation);
                    let call_return = element_within_blocks(&group.call_return, blocks);
                    let count = usize::from(call_block)
                        + usize::from(continuation)
                        + usize::from(call_return);
                    if count != 0 && count != 3 {
                        // The resolver rejects straddling groups; keep the
                        // product conservative if one slips through.
                        false
                    } else {
                        count == 3
                    }
                });
                let full = full_mask(elements.len());
                groups.push(CrossUnorderedGroupModel {
                    spec,
                    elements,
                    full,
                    inside,
                });
            }
            Ok(CrossUnorderedModel {
                caller_inside_elements: caller_inside,
                caller_inside_full,
                caller_outside_elements: caller_outside,
                caller_outside_full,
                groups,
                loop_blocks,
                backedges,
                specific_iteration,
                all_iterations,
                header,
                header_has_exit,
            })
        })
        .collect()
}

pub(super) fn initial_cross_unordered_progress(
    models: &[CrossUnorderedModel],
    entry_block: &BlockId,
) -> Vec<CrossUnorderedState> {
    models
        .iter()
        .map(|model| {
            let inside = model
                .loop_blocks
                .as_ref()
                .is_some_and(|blocks| blocks.contains(entry_block));
            let active = model.loop_blocks.is_none() || inside;
            let iteration = u32::from(inside);
            let block = InfeasibleElement::Block {
                block: entry_block.clone(),
            };
            let mut caller_inside = model.zero_inside_caller_mask();
            let mut caller_outside = model.zero_outside_caller_mask();
            CrossUnorderedModel::caller_apply(
                &model.caller_outside_elements,
                &block,
                &mut caller_outside,
            );
            if active && model.tracking(iteration) {
                CrossUnorderedModel::caller_apply(
                    &model.caller_inside_elements,
                    &block,
                    &mut caller_inside,
                );
            }
            CrossUnorderedState {
                active,
                iteration,
                caller_inside,
                caller_outside,
                group_masks: model
                    .groups
                    .iter()
                    .map(CrossUnorderedGroupModel::zero_mask)
                    .collect(),
                group_present: vec![false; model.groups.len()],
                candidate_inside_full: false,
                selected_inside_full: false,
                last_inside_full: false,
                any_inside_full: false,
            }
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
pub(super) fn advance_cross_unordered(
    model: &ModelGraph,
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    runtimes: &[CrossUnorderedModel],
    states: &[CrossUnorderedState],
    edge: &ModelEdge,
) -> Option<Vec<CrossUnorderedState>> {
    let mut next = Vec::with_capacity(runtimes.len());
    for (index, runtime) in runtimes.iter().enumerate() {
        let mut state = states[index].clone();
        let caller_transition =
            if matches!(edge.kind, ModelEdgeKind::Caller | ModelEdgeKind::ReturnCall) {
                let (source, target) = cfg
                    .graph
                    .edge_endpoints(edge.original)
                    .expect("model graph caller edge endpoint");
                Some((cfg.graph[source].id.clone(), cfg.graph[target].id.clone()))
            } else {
                None
            };
        if let Some(blocks) = &runtime.loop_blocks
            && let Some((source, target)) = &caller_transition
        {
            let source_inside = blocks.contains(source);
            let target_inside = blocks.contains(target);
            if !source_inside && target_inside {
                state.active = true;
                state.iteration = 1;
                state.candidate_inside_full = false;
                runtime.clear_inside(&mut state);
            } else if source_inside && !target_inside {
                let complete = if state.active {
                    match runtime.specific_iteration {
                        Some(SpecificIteration::Number(number)) => {
                            if state.iteration == number && runtime.inside_complete(&state) {
                                state.selected_inside_full = true;
                            }
                            false
                        }
                        Some(SpecificIteration::Last) => {
                            let last_full = if runtime.header.as_ref() == Some(source) {
                                state.candidate_inside_full
                            } else {
                                runtime.inside_complete(&state)
                            };
                            state.last_inside_full |= last_full;
                            false
                        }
                        None => {
                            if runtime.all_iterations {
                                if state.active && runtime.inside_complete(&state) {
                                    state.any_inside_full = true;
                                }
                                false
                            } else {
                                runtime.inside_complete(&state)
                            }
                        }
                    }
                } else {
                    false
                };
                if complete && runtime.outside_complete(&state) {
                    return None;
                }
                state.active = false;
                state.iteration = 0;
                state.candidate_inside_full = false;
                runtime.clear_inside(&mut state);
            } else if !source_inside && !target_inside {
                state.active = false;
                state.iteration = 0;
                state.candidate_inside_full = false;
                runtime.clear_inside(&mut state);
            } else if source_inside && target_inside {
                let backedge = runtime
                    .backedges
                    .contains(&(source.clone(), target.clone()));
                if backedge {
                    match runtime.specific_iteration {
                        Some(SpecificIteration::Number(number)) => {
                            if state.iteration == number && runtime.inside_complete(&state) {
                                state.selected_inside_full = true;
                            }
                            state.iteration = state
                                .iteration
                                .saturating_add(1)
                                .min(number.saturating_add(1));
                            state.candidate_inside_full = false;
                            runtime.clear_inside(&mut state);
                        }
                        Some(SpecificIteration::Last) => {
                            state.candidate_inside_full =
                                runtime.header_has_exit && runtime.inside_complete(&state);
                            state.iteration = 1;
                            runtime.clear_inside(&mut state);
                        }
                        None => {
                            if runtime.all_iterations {
                                if runtime.inside_complete(&state) {
                                    state.any_inside_full = true;
                                }
                                state.iteration = 1;
                                state.candidate_inside_full = false;
                                runtime.clear_inside(&mut state);
                            }
                        }
                    }
                } else if matches!(runtime.specific_iteration, Some(SpecificIteration::Last))
                    && runtime.header.as_ref() == Some(source)
                {
                    state.candidate_inside_full = false;
                }
            }
        }
        let track_inside = state.active && runtime.tracking(state.iteration);
        if let Some((_, target)) = &caller_transition {
            CrossUnorderedModel::caller_apply(
                &runtime.caller_outside_elements,
                &caller_edge_element(cfg, edge.original),
                &mut state.caller_outside,
            );
            CrossUnorderedModel::caller_apply(
                &runtime.caller_outside_elements,
                &InfeasibleElement::Block {
                    block: target.clone(),
                },
                &mut state.caller_outside,
            );
            if track_inside {
                CrossUnorderedModel::caller_apply(
                    &runtime.caller_inside_elements,
                    &caller_edge_element(cfg, edge.original),
                    &mut state.caller_inside,
                );
                CrossUnorderedModel::caller_apply(
                    &runtime.caller_inside_elements,
                    &InfeasibleElement::Block {
                        block: target.clone(),
                    },
                    &mut state.caller_inside,
                );
            }
        }
        if let Some(spec) = edge.call {
            for (group_index, group) in runtime.groups.iter().enumerate() {
                if group.spec != spec {
                    continue;
                }
                let group_active = !group.inside || track_inside;
                match edge.kind {
                    ModelEdgeKind::EnterCall => {
                        state.group_masks[group_index] = group.zero_mask();
                        if group_active {
                            group.apply(
                                &InfeasibleElement::Block {
                                    block: model.nodes[edge.target].block.clone(),
                                },
                                &mut state.group_masks[group_index],
                            );
                        }
                    }
                    ModelEdgeKind::CalleeEdge => {
                        if group_active {
                            let call = model.specs.get(spec)?;
                            let callee = program.functions.get(call.callee_index)?;
                            let (_, target) = callee
                                .cfg
                                .graph
                                .edge_endpoints(edge.original)
                                .expect("model graph callee edge endpoint");
                            group.apply(
                                &callee_edge_element(&callee.cfg, edge.original),
                                &mut state.group_masks[group_index],
                            );
                            group.apply(
                                &InfeasibleElement::Block {
                                    block: callee.cfg.graph[target].id.clone(),
                                },
                                &mut state.group_masks[group_index],
                            );
                        }
                    }
                    ModelEdgeKind::ReturnCall => {
                        if group_active && group.mask_full(&state.group_masks[group_index]) {
                            state.group_present[group_index] = true;
                        }
                        state.group_masks[group_index] = group.zero_mask();
                    }
                    ModelEdgeKind::Caller => {}
                }
            }
        }
        if track_inside
            && matches!(
                runtime.specific_iteration,
                Some(SpecificIteration::Number(_))
            )
            && runtime.inside_complete(&state)
        {
            state.selected_inside_full = true;
        }
        if track_inside && runtime.all_iterations && runtime.inside_complete(&state) {
            state.any_inside_full = true;
        }
        let violated = match runtime.specific_iteration {
            Some(SpecificIteration::Number(_)) => {
                state.selected_inside_full && runtime.outside_complete(&state)
            }
            Some(SpecificIteration::Last) => {
                state.last_inside_full && runtime.outside_complete(&state)
            }
            None => {
                if runtime.all_iterations {
                    state.any_inside_full && runtime.outside_complete(&state)
                } else {
                    state.active
                        && track_inside
                        && runtime.inside_complete(&state)
                        && runtime.outside_complete(&state)
                }
            }
        };
        if violated {
            return None;
        }
        next.push(state);
    }
    Some(next)
}

pub(super) type CrossProductKey = (
    usize,
    Vec<AutomatonProgress>,
    Vec<PresenceState>,
    Vec<CrossUnorderedState>,
    Vec<CrossState>,
);

pub(super) struct CrossProductNode {
    pub(super) model: usize,
    pub(super) existing: Vec<AutomatonProgress>,
    pub(super) presence: Vec<PresenceState>,
    pub(super) unordered: Vec<CrossUnorderedState>,
    pub(super) cross: Vec<CrossState>,
}

pub(super) struct CrossProductEdge {
    pub(super) model_edge: usize,
    pub(super) from: usize,
    pub(super) to: usize,
}

#[allow(clippy::too_many_lines)]
pub(super) fn build_cross_product_graph(
    model: &ModelGraph,
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    runtimes: &[AutomatonRuntime],
    presence_runtimes: &[PresenceRuntime],
    unordered_models: &[CrossUnorderedModel],
    automata: &[CrossAutomatonModel],
) -> Result<(Vec<CrossProductNode>, Vec<CrossProductEdge>), IpetError> {
    let entry_block = model.nodes[model.entry].block.clone();
    let Some(start_existing) = initial_progress(runtimes, &entry_block) else {
        return Err(IpetError::Unknown("infeasible-ordered-entry".to_owned()));
    };
    let Some(start_presence) = initial_presence_progress(presence_runtimes, &entry_block) else {
        return Err(IpetError::Unknown("infeasible-presence-entry".to_owned()));
    };
    let start_unordered = initial_cross_unordered_progress(unordered_models, &entry_block);
    let mut start_cross = Vec::with_capacity(automata.len());
    for automaton in automata {
        let Some(state) = initial_cross_state(automaton, &entry_block) else {
            return Err(IpetError::Unknown("infeasible-ordered-entry".to_owned()));
        };
        start_cross.push(state);
    }
    let mut index_by_key: BTreeMap<CrossProductKey, usize> = BTreeMap::new();
    let mut nodes = vec![CrossProductNode {
        model: model.entry,
        existing: start_existing.clone(),
        presence: start_presence.clone(),
        unordered: start_unordered.clone(),
        cross: start_cross.clone(),
    }];
    index_by_key.insert(
        (
            model.entry,
            start_existing,
            start_presence,
            start_unordered,
            start_cross,
        ),
        0,
    );
    let mut edges = Vec::new();
    let mut queue = VecDeque::from([0usize]);
    while let Some(from) = queue.pop_front() {
        let source_model = nodes[from].model;
        let existing = nodes[from].existing.clone();
        let presence = nodes[from].presence.clone();
        let unordered = nodes[from].unordered.clone();
        let cross = nodes[from].cross.clone();
        for &model_edge in &model.outgoing[source_model] {
            let edge = &model.edges[model_edge];
            let Some(next_existing) = advance_existing_on_model(cfg, runtimes, &existing, edge)
            else {
                continue;
            };
            let Some(next_presence) =
                advance_presence_on_model(cfg, presence_runtimes, &presence, edge)
            else {
                continue;
            };
            let Some(next_unordered) =
                advance_cross_unordered(model, program, cfg, unordered_models, &unordered, edge)
            else {
                continue;
            };
            let mut next_cross = Vec::with_capacity(automata.len());
            let mut allowed = true;
            for (index, automaton) in automata.iter().enumerate() {
                let Some(state) =
                    advance_cross_state(model, program, cfg, automaton, cross[index], edge)
                else {
                    allowed = false;
                    break;
                };
                next_cross.push(state);
            }
            if !allowed {
                continue;
            }
            let key = (
                edge.target,
                next_existing.clone(),
                next_presence.clone(),
                next_unordered.clone(),
                next_cross.clone(),
            );
            let to = if let Some(&index) = index_by_key.get(&key) {
                index
            } else {
                if nodes.len() >= MAX_AUTOMATON_NODES {
                    return Err(IpetError::Unknown("ipet-automaton-too-large".to_owned()));
                }
                let index = nodes.len();
                nodes.push(CrossProductNode {
                    model: edge.target,
                    existing: next_existing,
                    presence: next_presence,
                    unordered: next_unordered,
                    cross: next_cross,
                });
                index_by_key.insert(key, index);
                queue.push_back(index);
                index
            };
            if edges.len() >= MAX_AUTOMATON_EDGES {
                return Err(IpetError::Unknown("ipet-automaton-too-large".to_owned()));
            }
            edges.push(CrossProductEdge {
                model_edge,
                from,
                to,
            });
        }
    }
    Ok((nodes, edges))
}

/// Remove product states that cannot reach a function exit. Flow conservation
/// alone permits circulations in such dead states, which would count
/// executions that no complete path can perform.
pub(super) fn prune_dead_cross_product_nodes(
    model: &ModelGraph,
    nonexit_headers: &BTreeSet<usize>,
    nodes: Vec<CrossProductNode>,
    edges: Vec<CrossProductEdge>,
) -> Result<(Vec<CrossProductNode>, Vec<CrossProductEdge>), IpetError> {
    let mut reverse = vec![Vec::new(); nodes.len()];
    for edge in &edges {
        reverse[edge.to].push(edge.from);
    }
    let mut live = vec![false; nodes.len()];
    let mut queue = VecDeque::new();
    for (index, node) in nodes.iter().enumerate() {
        if model.outgoing[node.model].is_empty() || nonexit_headers.contains(&node.model) {
            live[index] = true;
            queue.push_back(index);
        }
    }
    while let Some(index) = queue.pop_front() {
        for &source in &reverse[index] {
            if !live[source] {
                live[source] = true;
                queue.push_back(source);
            }
        }
    }
    if !live[0] {
        return Err(IpetError::Unknown("cross-function-no-exit".to_owned()));
    }
    let mut index_by_old = vec![usize::MAX; nodes.len()];
    let mut pruned_nodes = Vec::new();
    for (old, node) in nodes.into_iter().enumerate() {
        if live[old] {
            index_by_old[old] = pruned_nodes.len();
            pruned_nodes.push(node);
        }
    }
    let mut pruned_edges = Vec::new();
    for edge in edges {
        let (Some(&from), Some(&to)) = (index_by_old.get(edge.from), index_by_old.get(edge.to))
        else {
            continue;
        };
        if from != usize::MAX && to != usize::MAX {
            pruned_edges.push(CrossProductEdge {
                from,
                to,
                model_edge: edge.model_edge,
            });
        }
    }
    Ok((pruned_nodes, pruned_edges))
}

pub(super) struct ModelLoop {
    pub(super) header: usize,
    pub(super) bound: u32,
    pub(super) constant_entry: f64,
    pub(super) entry_edges: Vec<usize>,
}

pub(super) fn build_model_loops(model: &ModelGraph, caller_loops: &[LoopModel]) -> Vec<ModelLoop> {
    let mut loops = Vec::with_capacity(caller_loops.len());
    for loop_ in caller_loops {
        let Some(&header) = model.caller_nodes.get(&loop_.header) else {
            continue;
        };
        let mut entry_edges = Vec::new();
        for edge in &loop_.entry_edges {
            if let Some(indices) = model.caller_edge_models.get(edge) {
                entry_edges.extend(indices.iter().copied());
            }
        }
        entry_edges.sort_unstable();
        entry_edges.dedup();
        loops.push(ModelLoop {
            header,
            bound: loop_.bound,
            constant_entry: if loop_.is_entry { 1.0 } else { 0.0 },
            entry_edges,
        });
    }
    for spec in &model.specs {
        let callee_nodes = &model.callee_nodes[spec.id];
        for loop_ in &spec.callee_loops {
            let Some(&header) = callee_nodes.get(&loop_.header) else {
                continue;
            };
            let mut entry_edges = Vec::new();
            for edge in &loop_.entry_edges {
                if let Some(indices) = model.callee_edge_models[spec.id].get(edge) {
                    entry_edges.extend(indices.iter().copied());
                }
            }
            if loop_.header == spec.callee_entry {
                entry_edges.push(model.enter_edges[spec.id]);
            }
            entry_edges.sort_unstable();
            entry_edges.dedup();
            loops.push(ModelLoop {
                header,
                bound: loop_.bound,
                constant_entry: 0.0,
                entry_edges,
            });
        }
    }
    loops
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub(super) fn solve_function_with_cross_function_automata(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    entry: NodeIndex,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    loops: &[LoopModel],
    automata: &[OrderedAutomaton],
    presence: &[PresenceAutomaton],
    cross: &[&CrossFunctionConstraint],
    unordered: &[&CrossFunctionConstraint],
    pipeline_stalls: &BTreeMap<EdgeIndex, f64>,
    cache_persistence: &CachePersistenceModels,
    cache_ccg: Option<&CcgModel>,
) -> Result<IpetOutcome, IpetError> {
    let model = build_cross_model(
        program,
        cfg,
        entry,
        reachable_nodes,
        call_cycles,
        facts,
        function_id,
        scope,
        cross,
        unordered,
    )?;
    let runtimes = automaton_runtimes(cfg, automata)?;
    let presence_runtimes = presence_runtimes(cfg, presence)?;
    let cross_automata = cross_automaton_models(&model, cfg, cross)?;
    let unordered_models = cross_unordered_models(&model, cfg, unordered)?;
    let model_loops = build_model_loops(&model, loops);
    let nonexit_headers: BTreeSet<usize> = loops
        .iter()
        .filter(|loop_| !loop_.has_exit)
        .filter_map(|loop_| model.caller_nodes.get(&loop_.header).copied())
        .collect();
    let (product_nodes, product_edges) = build_cross_product_graph(
        &model,
        program,
        cfg,
        &runtimes,
        &presence_runtimes,
        &unordered_models,
        &cross_automata,
    )?;
    let (product_nodes, product_edges) =
        prune_dead_cross_product_nodes(&model, &nonexit_headers, product_nodes, product_edges)?;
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
        if nonexit_headers.contains(&node.model) {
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

    let mut nodes_by_caller: BTreeMap<NodeIndex, Vec<usize>> = BTreeMap::new();
    let mut product_nodes_by_model: Vec<Vec<usize>> = vec![Vec::new(); model.nodes.len()];
    for (index, node) in product_nodes.iter().enumerate() {
        product_nodes_by_model[node.model].push(index);
        if let Some(caller) = model.nodes[node.model].caller {
            nodes_by_caller.entry(caller).or_default().push(index);
        }
    }
    let mut edges_by_caller: BTreeMap<EdgeIndex, Vec<usize>> = BTreeMap::new();
    let mut product_edges_by_model: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, edge) in product_edges.iter().enumerate() {
        product_edges_by_model
            .entry(edge.model_edge)
            .or_default()
            .push(index);
        let model_edge = &model.edges[edge.model_edge];
        if matches!(
            model_edge.kind,
            ModelEdgeKind::Caller | ModelEdgeKind::ReturnCall
        ) {
            edges_by_caller
                .entry(model_edge.original)
                .or_default()
                .push(index);
        }
    }
    let mut incoming = vec![Vec::new(); product_nodes.len()];
    let mut outgoing = vec![Vec::new(); product_nodes.len()];
    for (index, edge) in product_edges.iter().enumerate() {
        incoming[edge.to].push(index);
        outgoing[edge.from].push(index);
    }

    let block_expression = |block: &BlockId| -> Expression {
        let mut expression = Expression::from(0.0);
        for candidate in cfg.blocks_by_address.values() {
            if cfg.graph[*candidate].id == *block {
                if let Some(indices) = nodes_by_caller.get(candidate) {
                    for index in indices {
                        expression += node_variables[*index];
                    }
                }
                break;
            }
        }
        expression
    };
    let edge_expression = |edge: EdgeIndex| -> Expression {
        let mut expression = Expression::from(0.0);
        if let Some(indices) = edges_by_caller.get(&edge) {
            for index in indices {
                expression += edge_variables[*index];
            }
        }
        expression
    };
    let node_by_block_id: BTreeMap<BlockId, NodeIndex> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();

    let mut constraints = Vec::new();
    let structural_outgoing: Vec<bool> = model
        .outgoing
        .iter()
        .map(|edges| !edges.is_empty())
        .collect();
    for (index, product) in product_nodes.iter().enumerate() {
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
        } else if structural_outgoing[product.model] {
            constraints.push(constraint::leq(Expression::from(variable), 0.0));
        }
    }

    for loop_ in &model_loops {
        let header_nodes = &product_nodes_by_model[loop_.header];
        if header_nodes.is_empty() {
            continue;
        }
        let mut header = Expression::from(0.0);
        for index in header_nodes {
            header += node_variables[*index];
        }
        let mut entries = Expression::from(loop_.constant_entry);
        for model_edge in &loop_.entry_edges {
            if let Some(indices) = product_edges_by_model.get(model_edge) {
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
    for (index, product) in product_nodes.iter().enumerate() {
        let cost = if let Some(caller) = model.nodes[product.model].caller {
            cache_persistence_base_cost(
                &cfg.graph[caller],
                caller,
                call_cycles,
                cache_persistence,
                cache_ccg,
            )
        } else {
            model.nodes[product.model].cost
        };
        if cost != 0.0 {
            objective += node_variables[index] * cost;
        }
    }
    for (index, edge) in product_edges.iter().enumerate() {
        let model_edge = &model.edges[edge.model_edge];
        if matches!(
            model_edge.kind,
            ModelEdgeKind::Caller | ModelEdgeKind::ReturnCall
        ) && let Some(stall) = pipeline_stalls.get(&model_edge.original)
        {
            objective += edge_variables[index] * *stall;
        }
    }

    let mut cache_variables = 0_usize;
    let mut cache_conflicts = 0_usize;
    let mut cache_conflict_sets = 0_usize;
    let mut cache_conflict_lines = 0_usize;
    let block_execution = |node: NodeIndex| -> Expression {
        let mut expression = Expression::from(0.0);
        if let Some(indices) = nodes_by_caller.get(&node) {
            for index in indices {
                expression += node_variables[*index];
            }
        }
        expression
    };
    let loop_entries = |loop_: &LoopModel| -> Expression {
        let mut expression = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
        for edge in &loop_.entry_edges {
            if let Some(indices) = edges_by_caller.get(edge) {
                for index in indices {
                    expression += edge_variables[*index];
                }
            }
        }
        expression
    };
    let mut ccg_application: Option<CcgApplication> = None;
    if let Some(ccg_model) = cache_ccg {
        let application = ccg::add_constraints(
            &mut vars,
            ccg_model,
            &block_execution,
            &mut constraints,
            &mut objective,
        );
        cache_variables = cache_variables.saturating_add(application.variables);
        ccg_application = Some(application);
    }
    if !cache_persistence.is_empty() {
        for model in [&cache_persistence.instruction, &cache_persistence.data]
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
    }
    if product_nodes
        .len()
        .saturating_add(product_edges.len())
        .saturating_add(exit_variables.len())
        .saturating_add(cache_variables)
        > MAX_MODEL_VARIABLES
    {
        return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
    }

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
    let mut partial = status != "optimal" || loops.iter().any(|loop_| !loop_.has_exit);
    for spec in &model.specs {
        partial |= spec.callee_loops.iter().any(|loop_| !loop_.has_exit);
    }
    let mut counts: BTreeMap<NodeIndex, u64> = BTreeMap::new();
    for (index, product) in product_nodes.iter().enumerate() {
        let Some(caller) = model.nodes[product.model].caller else {
            continue;
        };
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
        let entry = counts.entry(caller).or_default();
        *entry = entry
            .checked_add(count)
            .ok_or_else(|| IpetError::Unbounded("ipet-solver-bound-saturated".to_owned()))?;
        if *entry >= u64::from(i32::MAX as u32) {
            return Err(IpetError::Unbounded(
                "ipet-solver-bound-saturated".to_owned(),
            ));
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
    Ok(IpetOutcome {
        solution: CfgIpetSolution {
            solver: SOLVER_NAME.to_owned(),
            status: status.to_owned(),
            objective,
            partitioning: None,
            cache_model: cache_model_name(cache_ccg.is_some(), cache_conflicts, cache_persistence),
            cache_conflicts: cache_conflict_info(
                cache_conflict_sets,
                cache_conflict_lines,
                cache_conflicts,
            ),
            cache_ccg: ccg_application.as_ref().map(cache_ccg_info),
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
