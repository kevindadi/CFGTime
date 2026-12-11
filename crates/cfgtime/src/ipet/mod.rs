//! IPET (Implicit Path Enumeration Technique) WCET analysis.
//!
//! Each function is modeled as an integer linear program over basic-block and
//! edge execution counts. Flow conservation links blocks to edges, natural
//! loops are bounded by `FlowFacts`, and the objective maximizes the sum of
//! block upper bounds plus resolved callee summaries. The pure-Rust `microlp`
//! backend solves the model.
//!
//! The analysis is modular: callee summaries are computed bottom-up over
//! call-graph SCCs. When contextual flow facts are present, each function is
//! analyzed once per caller chain and callee summaries are selected by the
//! caller context; otherwise a single context-insensitive summary is used.
//! Recursive SCCs are unbounded. Unresolved calls, unresolved control flow and
//! incomplete callee summaries mark the result `partial`; a partial numeric
//! objective is not a safe bound.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use good_lp::{
    Expression, ProblemVariables, Solution, SolutionStatus, SolverModel, Variable, constraint,
};
use petgraph::algo::tarjan_scc;
use petgraph::graph::DiGraph;
use petgraph::stable_graph::{EdgeIndex, NodeIndex, StableDiGraph};
use petgraph::visit::{EdgeRef, IntoEdgeReferences};

use cfgtime_schema::{BlockId, CostRange, FunctionId};

use crate::board_profile::BranchPredictionProfile;
use crate::branch_prediction::{PredictorModel, PredictorState, conditional_branch};
use crate::btb::{BtbGeometry, BtbState, probes_btb};
use crate::cache_persistence::{self, PersistenceAnalysis, PersistenceRegion};
use crate::cache_state::{
    CacheGeometry, CacheState, data_accesses, instruction_accesses, simulate,
};
use crate::ccg::{self, CcgApplication, CcgModel};
use crate::cfg::{
    CfgBlock, CfgCacheCcgInfo, CfgCacheConflictGraphInfo, CfgCachePersistenceInfo, CfgEdge,
    CfgEdgeKind, CfgFunction, CfgFunctionWcet, CfgIpetBlockCount, CfgIpetPartitioningInfo,
    CfgIpetSolution, CfgTerminator, CfgWcetInfo, CfgWcetStatus, FunctionCfg, ProgramCfg,
};
use crate::flow_facts::{
    BranchOutcome, CrossFunctionConstraint, CrossFunctionSlot, FactScope, FlowFacts,
    InfeasibleElement, InfeasibleEnforcement, InfeasibleScope, OrderedReset, SpecificIteration,
};
use crate::ras::RasState;
use crate::timing::{PipelineFunctionModel, PipelineState};
use crate::wcet::{
    CallContext, VersionSummaries, aggregate_context_summaries, build_call_info_with,
    callee_context, frequency_hz, function_call_targets, plan_contexts_with_sites, root_results,
    shortest_path_bcet, time_ns, unbounded_summary, unknown_summary,
};

pub(crate) const MODEL_NAME: &str = "cfg-ipet";
#[cfg(feature = "highs")]
const SOLVER_NAME: &str = "highs";
#[cfg(not(feature = "highs"))]
const SOLVER_NAME: &str = "microlp";

#[cfg(feature = "highs")]
use good_lp::highs as ipet_solver;
#[cfg(not(feature = "highs"))]
use good_lp::microlp as ipet_solver;
const MAX_MODEL_VARIABLES: usize = 500_000;
const MAX_PARTITION_BLOCKS: usize = 4096;
const MAX_PARTITION_REGIONS: u32 = 512;
const MAX_PARTITION_SCAN_STEPS: usize = 10_000_000;

/// Runs IPET without a branch-prediction profile.
#[cfg(test)]
#[must_use]
pub(crate) fn analyze_program(program: &mut ProgramCfg, facts: &FlowFacts) -> CfgWcetInfo {
    analyze_program_with_branch_prediction(program, facts, None)
}

/// Runs IPET with the selected branch-prediction profile.
#[must_use]
pub(crate) fn analyze_program_with_branch_prediction(
    program: &mut ProgramCfg,
    facts: &FlowFacts,
    branch_prediction: Option<&BranchPredictionProfile>,
) -> CfgWcetInfo {
    let interproc = branch_prediction
        .filter(|profile| {
            (profile.model() == crate::board_profile::BranchPredictionModel::Bimodal
                || profile.is_history_model())
                && !facts.has_contextual_facts()
        })
        .and_then(|profile| build_interproc_context(program, facts, profile));
    analyze_program_impl(program, facts, branch_prediction, interproc.as_ref())
}

/// Per-function branch-excluded costs plus lazy predictor-state summaries.
struct InterprocContext {
    base: BTreeMap<FunctionId, CfgFunctionWcet>,
    model: BranchInterprocModel,
}

fn build_interproc_context(
    program: &ProgramCfg,
    facts: &FlowFacts,
    profile: &BranchPredictionProfile,
) -> Option<InterprocContext> {
    if !program
        .functions
        .iter()
        .any(|function| !function_call_targets(&function.cfg).is_empty())
    {
        return None;
    }
    let effect_program = program.clone();
    let mut base_program = program.clone();
    strip_branch_penalties(&mut base_program, profile.mispredict_penalty());
    let _ = analyze_program_impl(&mut base_program, facts, None, None);
    let base: BTreeMap<FunctionId, CfgFunctionWcet> = base_program
        .functions
        .iter()
        .filter_map(|function| {
            function
                .wcet
                .clone()
                .map(|wcet| (function.id.clone(), wcet))
        })
        .collect();
    if base.is_empty() {
        return None;
    }
    Some(InterprocContext {
        base,
        model: BranchInterprocModel::new(&effect_program, facts, profile),
    })
}

fn strip_branch_penalties(program: &mut ProgramCfg, penalty: u32) {
    let penalty = f64::from(penalty);
    for function in &mut program.functions {
        for block in function.cfg.graph.node_weights_mut() {
            let Some(prediction) = block.branch_prediction.take() else {
                continue;
            };
            if let Some(cycles) = &mut block.cycles {
                cycles.min =
                    (cycles.min - f64::from(prediction.mispredicts_min) * penalty).max(0.0);
                cycles.max =
                    (cycles.max - f64::from(prediction.mispredicts_max) * penalty).max(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn analyze_program_impl(
    program: &mut ProgramCfg,
    facts: &FlowFacts,
    branch_prediction: Option<&BranchPredictionProfile>,
    interproc: Option<&InterprocContext>,
) -> CfgWcetInfo {
    let frequency_hz = frequency_hz(program);
    let mut function_indices = Vec::new();
    let mut index_by_id: BTreeMap<FunctionId, usize> = BTreeMap::new();
    for (index, function) in program.functions.iter().enumerate() {
        if !function.cfg.blocks_by_address.is_empty() {
            index_by_id.insert(function.id.clone(), index);
            function_indices.push(index);
        }
    }
    let mut call_graph = DiGraph::<usize, ()>::new();
    let mut node_by_function: BTreeMap<FunctionId, NodeIndex> = BTreeMap::new();
    for &index in &function_indices {
        let node = call_graph.add_node(index);
        node_by_function.insert(program.functions[index].id.clone(), node);
    }
    for &index in &function_indices {
        let caller = &program.functions[index];
        let Some(&caller_node) = node_by_function.get(&caller.id) else {
            continue;
        };
        for target in function_call_targets(&caller.cfg) {
            let Some(&callee_index) = index_by_id.get(&target) else {
                continue;
            };
            let Some(&target_node) = node_by_function.get(&program.functions[callee_index].id)
            else {
                continue;
            };
            call_graph.add_edge(caller_node, target_node, ());
        }
    }

    let components = tarjan_scc(&call_graph);
    let mut recursive_functions = BTreeSet::new();
    for component in &components {
        let recursive = component.len() > 1
            || component
                .first()
                .is_some_and(|node| call_graph.find_edge(*node, *node).is_some());
        if recursive {
            for node in component {
                recursive_functions.insert(program.functions[call_graph[*node]].id.clone());
            }
        }
    }

    let context_requested = facts.has_contextual_facts();
    let site_sensitive = facts.has_call_site_contexts();
    let context_plan = context_requested
        .then(|| plan_contexts_with_sites(program, &recursive_functions, site_sensitive));
    let use_contexts = context_plan.as_ref().is_some_and(|plan| !plan.overflowed);
    let fallback_partial = context_requested && !use_contexts;
    let mut summaries: Vec<Option<CfgFunctionWcet>> = vec![None; program.functions.len()];
    let mut aggregates: BTreeMap<FunctionId, CfgFunctionWcet> = BTreeMap::new();
    let mut versions: BTreeMap<(FunctionId, CallContext), CfgFunctionWcet> = BTreeMap::new();
    let mut recursive_summaries: BTreeMap<FunctionId, CfgFunctionWcet> = BTreeMap::new();

    let flush_wave = |wave: &mut Vec<usize>,
                      wave_nodes: &mut BTreeSet<NodeIndex>,
                      summaries: &mut Vec<Option<CfgFunctionWcet>>| {
        if wave.is_empty() {
            return;
        }
        let solved = crate::parallel::map_slice(wave, |&index| {
            let function = &program.functions[index];
            let summary = analyze_function(
                program,
                function,
                |target, _site| {
                    index_by_id
                        .get(target)
                        .and_then(|idx| summaries.get(*idx))
                        .and_then(Option::as_ref)
                },
                facts,
                FactScope::Insensitive,
                frequency_hz,
                branch_prediction,
                None,
            );
            (index, summary)
        });
        for (index, summary) in solved {
            summaries[index] = Some(summary);
        }
        wave.clear();
        wave_nodes.clear();
    };

    let mut ready_wave: Vec<usize> = Vec::new();
    let mut wave_nodes: BTreeSet<NodeIndex> = BTreeSet::new();

    for component in &components {
        let recursive = component.len() > 1
            || component
                .first()
                .is_some_and(|node| call_graph.find_edge(*node, *node).is_some());
        if recursive {
            flush_wave(&mut ready_wave, &mut wave_nodes, &mut summaries);
            for node in component {
                let index = call_graph[*node];
                let summary = unbounded_summary("recursive-call-cycle", 0, 0);
                recursive_summaries.insert(program.functions[index].id.clone(), summary.clone());
                aggregates.insert(program.functions[index].id.clone(), summary.clone());
                summaries[index] = Some(summary);
            }
            continue;
        }
        let Some(&node) = component.first() else {
            continue;
        };
        let index = call_graph[node];
        let function = &program.functions[index];
        if use_contexts {
            flush_wave(&mut ready_wave, &mut wave_nodes, &mut summaries);
            let empty = BTreeSet::from([CallContext::new()]);
            let contexts = context_plan
                .as_ref()
                .and_then(|plan| plan.versions.get(&function.id))
                .filter(|contexts| !contexts.is_empty())
                .unwrap_or(&empty)
                .clone();
            let mut context_summaries = Vec::new();
            for context in &contexts {
                let resolver = VersionSummaries {
                    versions: &versions,
                    recursive: &recursive_summaries,
                    caller: &function.id,
                    caller_context: context,
                    site_sensitive,
                };
                let summary = analyze_function(
                    program,
                    function,
                    |target, site| resolver.summary(target, site),
                    facts,
                    FactScope::Context(context),
                    frequency_hz,
                    branch_prediction,
                    None,
                );
                versions.insert((function.id.clone(), context.clone()), summary.clone());
                context_summaries.push(summary);
            }
            if let Some(summary) = aggregate_context_summaries(&context_summaries) {
                aggregates.insert(function.id.clone(), summary);
            }
        } else if interproc.is_some() {
            flush_wave(&mut ready_wave, &mut wave_nodes, &mut summaries);
            summaries[index] = Some(analyze_function(
                program,
                function,
                |target, _site| {
                    index_by_id
                        .get(target)
                        .and_then(|index| summaries.get(*index))
                        .and_then(Option::as_ref)
                },
                facts,
                FactScope::Insensitive,
                frequency_hz,
                branch_prediction,
                interproc,
            ));
        } else {
            let depends_on_wave = call_graph
                .neighbors_directed(node, petgraph::Direction::Outgoing)
                .any(|callee| wave_nodes.contains(&callee));
            if depends_on_wave {
                flush_wave(&mut ready_wave, &mut wave_nodes, &mut summaries);
            }
            ready_wave.push(index);
            wave_nodes.insert(node);
        }
    }
    flush_wave(&mut ready_wave, &mut wave_nodes, &mut summaries);

    if use_contexts {
        for (index, function) in program.functions.iter().enumerate() {
            summaries[index] = aggregates.get(&function.id).cloned();
        }
    } else if fallback_partial {
        for summary in summaries.iter_mut().flatten() {
            if summary.status == CfgWcetStatus::Bounded {
                summary.status = CfgWcetStatus::Partial;
                summary.reason = Some("context-limit".to_owned());
            } else if summary.status == CfgWcetStatus::Partial && summary.reason.is_none() {
                summary.reason = Some("context-limit".to_owned());
            }
        }
    }

    let roots = if use_contexts {
        let mut root_summaries: Vec<Option<CfgFunctionWcet>> = vec![None; program.functions.len()];
        for root in &program.roots {
            if let Some(&index) = index_by_id.get(&root.function) {
                root_summaries[index] = versions
                    .get(&(root.function.clone(), Vec::new()))
                    .cloned()
                    .or_else(|| aggregates.get(&root.function).cloned());
            }
        }
        root_results(&program.roots, &index_by_id, &root_summaries)
    } else {
        root_results(&program.roots, &index_by_id, &summaries)
    };
    let mut info = CfgWcetInfo {
        model: MODEL_NAME.to_owned(),
        default_loop_bound: facts.default_loop_bound(),
        max_states: 0,
        frequency_hz,
        solver: Some(SOLVER_NAME.to_owned()),
        flow_facts: Some(facts.info()),
        functions_analyzed: 0,
        functions_partial: 0,
        functions_unbounded: 0,
        functions_unknown: 0,
        roots,
        caveats: vec![
            "IPET maximizes block execution counts under flow conservation and configured loop bounds; it is a static estimate, not a hardware proof."
                .to_owned(),
            "Loop bounds come from the board profile, imported flow-fact files or conservative counted-loop inference; inferred patterns are not a general proof of loop termination."
                .to_owned(),
            "Branch and call flow facts constrain IPET edge/block counts in their matching caller contexts; conditional/multi-target call sites and blocks with multiple calls are skipped with warnings."
                .to_owned(),
            "Callee summaries are computed bottom-up; when contextual facts are present they are computed per caller context."
                .to_owned(),
            "Block execution counts describe one optimal solution; alternate optima may distribute counts differently while producing the same objective."
                .to_owned(),
            "Recursive call-graph SCCs are reported as unbounded."
                .to_owned(),
            "Unresolved calls, missing callee summaries, unresolved control flow or missing block timing produce partial results; a partial objective is not a safe upper bound."
                .to_owned(),
            "Branch-prediction and data-memory results are local and not path-sensitive; cache penalties are block-local unless the cache-state IPET model is selected."
                .to_owned(),
            "Interrupts, DMA, bus contention, multi-core interference and concurrency are not modeled."
                .to_owned(),
        ],
    };
    if program.cache.is_some() || program.data_cache.is_some() {
        info.caveats.push(
            "Cache-state IPET simulates the configured LRU caches with cold per-function entry and call-return invalidation when the cache analysis completes and invalidate_on_call is enabled. When the cache-state product is unavailable (ordered/cross-function automata or product overflow), a line-split model charges each persistent cache line at most once per loop entry and otherwise keeps per-line block bounds; cache-analysis fallback, unresolved data addresses, loops with calls or non-persistent lines keep per-block miss bounds."
                .to_owned(),
        );
    }
    if program.pipeline.is_some() {
        info.caveats.push(
            "Pipeline state IPET propagates resource and register readiness through the CFG when a full state table is available; otherwise first-order edge stalls are used. Call-return edges reset the modeled pipeline state because callee pipeline state is not part of the caller summary. The pipeline timing model remains statistical and is rejected by --require-safe."
                .to_owned(),
        );
    }
    if program.branch_prediction.is_some() {
        info.caveats.push(
            "Branch-prediction state IPET follows concrete predictor states from the configured initial state when the branch analysis completes. For bimodal, global-history, gshare, local-history, two-level and tournament it builds per-function branch-cost/exit-state summaries and carries predictor state through direct, statically resolved calls, including nested calls; indirect, unresolved or recursive calls, contextual facts, ordered/cross-function automata, callee analysis fallback and state/summary caps keep the per-function or per-block model."
                .to_owned(),
        );
    }
    if use_contexts {
        info.caveats.push(
            "Context-sensitive facts are analyzed per caller chain; function-level WCET is the maximum over analyzed contexts."
                .to_owned(),
        );
    } else if fallback_partial {
        info.caveats.push(
            "Context enumeration exceeded the analysis limit; contextual loop bounds were merged conservatively and contextual branch/call facts were not applied to the fallback model. Affected results are partial."
                .to_owned(),
        );
    }
    if facts.has_infeasible_paths() {
        info.caveats.push(
            "Infeasible-path conflicts use aggregate constraints when their scope is unordered and structurally enforceable; same-function unordered conflicts without a linear structural form (mixed loop/non-loop, nested or disjoint loops) use binary presence indicators at function scope so a repeated loop element counts as one present element. A same-function unordered conflict with a numeric or last iteration scope uses a loop product that tracks inside elements in the selected iteration and outside elements across the invocation; last-iteration paths defer a completed iteration at a backedge until the loop exits and outside elements may complete the conflict afterwards. An all-iteration unordered conflict keeps the common-loop aggregate when available, otherwise a presence product resets inside elements per iteration and retains outside elements across the invocation. Cross-function unordered conflicts use presence for caller elements and non-empty call groups; a group is present only when all its callee elements occur in one callee invocation. A loop-scoped conflict resets presence at each loop entry and spans its iterations; numeric/last iteration scopes track inside items only in the selected iteration, all-iteration scopes reset them every iteration, and outside items span the invocation. Ordered conflicts use aggregate reduction when reachability forces the order, otherwise a product sequence-progress automaton for function, loop or per-iteration scope. A numeric iteration scope selects one 1-based iteration, and -1 selects the last iteration. Nested loop contexts select the innermost declared loop containing all caller events; mixed loop/non-loop ordering uses function scope unless a numeric, last or all-iteration scope keeps the selected loop. Cross-function ordered conflicts with one or more direct call groups inline the selected callees in the product and require each group's elements to match within one invocation; loop-scoped sequences reset on loop entry, or on every backedge for iteration scope. The callee summary remains the cost bound. Nested-group, duplicate-edge and ambiguous call-site conflicts are skipped with warnings, and automaton state-cap overflow makes the function unknown."
                .to_owned(),
        );
    }
    info.caveats.extend(facts.warnings().iter().cloned());
    if summaries.iter().flatten().any(|summary| {
        summary
            .ipet
            .as_ref()
            .is_some_and(|ipet| ipet.partitioning.is_some())
    }) {
        info.caveats.push(
            "IPET CFG partitioning summarizes SESE branch regions with an exact per-entry local model and expands their block counts into the final solution. Fixed per-call-block callee costs are included in both local and final models. Supported branch/call facts and infeasible-path constraints are enforced by the final model; regions touching referenced blocks stay monolithic. Exact state-free partitioning supports ordered and cross-function automata, including loop-scoped resets; state-product partitioning keeps ordered and cross-function automata monolithic. Other shapes use monolithic IPET."
                .to_owned(),
        );
    }
    for (index, summary) in summaries.into_iter().enumerate() {
        let Some(summary) = summary else {
            continue;
        };
        match summary.status {
            CfgWcetStatus::Bounded => {
                info.functions_analyzed = info.functions_analyzed.saturating_add(1);
            }
            CfgWcetStatus::Partial => {
                info.functions_partial = info.functions_partial.saturating_add(1);
            }
            CfgWcetStatus::Unbounded => {
                info.functions_unbounded = info.functions_unbounded.saturating_add(1);
            }
            CfgWcetStatus::Unknown => {
                info.functions_unknown = info.functions_unknown.saturating_add(1);
            }
        }
        program.functions[index].wcet = Some(summary);
    }
    info
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn analyze_function<'a, F>(
    program: &ProgramCfg,
    function: &CfgFunction,
    summary_for: F,
    facts: &FlowFacts,
    scope: FactScope<'_>,
    frequency_hz: Option<u64>,
    branch_prediction: Option<&BranchPredictionProfile>,
    interproc: Option<&InterprocContext>,
) -> CfgFunctionWcet
where
    F: FnMut(&FunctionId, u64) -> Option<&'a CfgFunctionWcet>,
{
    let Some(entry) = function.cfg.entry else {
        return unknown_summary("no-entry", 0, 0);
    };
    let analysis = crate::cfg_graph::analyze(&function.cfg);
    let reachable: BTreeSet<BlockId> = analysis.reachable.iter().cloned().collect();
    let reachable_nodes: BTreeSet<NodeIndex> = function
        .cfg
        .blocks_by_address
        .values()
        .copied()
        .filter(|node| reachable.contains(&function.cfg.graph[*node].id))
        .collect();
    if reachable_nodes.is_empty() {
        return unknown_summary("no-reachable-blocks", 0, 0);
    }
    let call_info = match build_call_info_with(&function.cfg, &reachable_nodes, summary_for) {
        Ok(info) => info,
        Err(reason) => return unbounded_summary(&reason, 0, 0),
    };
    let base_call_cycles = interproc.and_then(|context| {
        build_call_info_with(&function.cfg, &reachable_nodes, |target, _site| {
            context.base.get(target)
        })
        .ok()
        .filter(|info| info.external_calls == 0 && info.unresolved_calls == 0 && !info.partial)
        .map(|info| info.block_cycles)
    });
    if reachable_nodes
        .iter()
        .any(|node| function.cfg.graph[*node].cycles.is_none())
    {
        return unknown_summary(
            "missing-block-timing",
            call_info.unresolved_calls,
            call_info.external_calls,
        );
    }
    let mut partial = analysis.blocked_by_unresolved
        || call_info.partial
        || !function.cfg.recovered_calls.is_empty();
    let outcome = match solve_function(
        program,
        &function.cfg,
        entry,
        &analysis,
        &reachable_nodes,
        &call_info.block_cycles,
        base_call_cycles.as_ref(),
        facts,
        &function.id,
        scope,
        branch_prediction,
        program.pipeline_states.get(&function.address),
        interproc.map(|context| &context.model),
    ) {
        Ok(outcome) => outcome,
        Err(IpetError::Unbounded(reason)) => {
            return unbounded_summary(
                &reason,
                call_info.unresolved_calls,
                call_info.external_calls,
            );
        }
        Err(IpetError::Unknown(reason)) => {
            return unknown_summary(
                &reason,
                call_info.unresolved_calls,
                call_info.external_calls,
            );
        }
    };
    partial |= outcome.partial;
    let cycles = outcome.solution.objective;
    let time_ns_val = time_ns(cycles, frequency_hz);
    let loops = build_loops(&function.cfg, entry, &analysis, facts, scope).ok();
    let nonterminating_headers: BTreeSet<NodeIndex> = loops
        .as_ref()
        .map(|items| {
            items
                .iter()
                .filter(|item| !item.has_exit)
                .map(|item| item.header)
                .collect()
        })
        .unwrap_or_default();
    let bcet_cycles = solve_bcet_ipet(
        &function.cfg,
        entry,
        &analysis,
        &reachable_nodes,
        &call_info.block_bcet_cycles,
        facts,
        &function.id,
        scope,
    )
    .or_else(|| {
        shortest_path_bcet(
            &function.cfg,
            entry,
            &reachable_nodes,
            &call_info.block_bcet_cycles,
            &nonterminating_headers,
        )
    })
    .map(|bcet| bcet.min(cycles));
    let bcet_time_ns = bcet_cycles.and_then(|bcet| time_ns(bcet, frequency_hz));
    CfgFunctionWcet {
        status: if partial {
            CfgWcetStatus::Partial
        } else {
            CfgWcetStatus::Bounded
        },
        cycles: Some(cycles),
        bcet_cycles,
        time_ns: time_ns_val,
        bcet_time_ns,
        path: Vec::new(),
        reason: partial.then(|| "incomplete-call-or-control-flow-model".to_owned()),
        unresolved_calls: call_info.unresolved_calls,
        external_calls: call_info.external_calls,
        ipet: Some(outcome.solution),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_bcet_ipet(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_bcet_cycles: &BTreeMap<NodeIndex, f64>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Option<f64> {
    let loops = build_loops(cfg, entry, analysis, facts, scope).ok()?;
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
        return None;
    }
    if !block_vars.contains_key(&entry) {
        return None;
    }
    let mut min_objective = Expression::from(0.0);
    for (node, var) in &block_vars {
        let local_min = cfg.graph[*node]
            .cycles
            .map_or(0.0, |range| range.min.max(0.0));
        let call_min = call_bcet_cycles.get(node).copied().unwrap_or(0.0).max(0.0);
        let weight = local_min + call_min;
        if weight > 0.0 {
            min_objective += *var * weight;
        }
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
    let solution = vars
        .minimise(min_objective.clone())
        .using(ipet_solver)
        .with_all(model_constraints)
        .solve()
        .ok()?;
    if !matches!(solution.status(), SolutionStatus::Optimal) {
        return None;
    }
    let value = solution.eval(&min_objective);
    value.is_finite().then(|| value.max(0.0))
}

#[derive(Debug)]
enum IpetError {
    Unbounded(String),
    Unknown(String),
}

struct IpetOutcome {
    solution: CfgIpetSolution,
    partial: bool,
    prediction_exit_costs: BTreeMap<PredictorState, f64>,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn solve_function(
    program: &ProgramCfg,
    cfg: &FunctionCfg,
    entry: NodeIndex,
    analysis: &crate::cfg_graph::CfgGraphAnalysis,
    reachable_nodes: &BTreeSet<NodeIndex>,
    call_cycles: &BTreeMap<NodeIndex, f64>,
    base_call_cycles: Option<&BTreeMap<NodeIndex, f64>>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
    branch_prediction: Option<&BranchPredictionProfile>,
    pipeline_model: Option<&PipelineFunctionModel>,
    branch_interproc: Option<&BranchInterprocModel>,
) -> Result<IpetOutcome, IpetError> {
    if let Some(outcome) = try_solve_partitioned(
        program,
        cfg,
        analysis,
        call_cycles,
        facts,
        function_id,
        scope,
        branch_prediction,
        pipeline_model,
    ) {
        return Ok(outcome);
    }
    let loops = build_loops(cfg, entry, analysis, facts, scope)?;
    let automata: Vec<_> = ordered_automata(facts, function_id, scope)
        .into_iter()
        .filter(|automaton| ordered_automaton_possible(cfg, facts, scope, automaton))
        .collect();
    let cross: Vec<_> = cross_function_constraints(facts, function_id, scope)
        .into_iter()
        .filter(|cross| specific_iteration_possible(cfg, facts, scope, cross))
        .collect();
    let presence = presence_automata(cfg, facts, function_id, scope);
    let cross_unordered = cross_unordered_function_constraints(cfg, facts, function_id, scope);
    let pipeline_stalls = pipeline_edge_stalls(program, cfg);
    let cache_ccg = ccg::build(program, cfg, reachable_nodes)
        .filter(|model| model.variable_count() <= MAX_MODEL_VARIABLES / 2);
    let cache_persistence = build_cache_persistence_models(
        program,
        cfg,
        reachable_nodes,
        function_id,
        cache_ccg.is_some(),
    );
    let has_btb = reachable_nodes.iter().any(|node| {
        cfg.graph
            .edges_directed(*node, petgraph::Direction::Outgoing)
            .any(|edge| probes_btb(edge.weight().kind))
    });
    let btb_model = build_btb_ipet_model(program, cfg, reachable_nodes);
    let has_ras = reachable_nodes
        .iter()
        .any(|node| cfg.graph[*node].terminator == crate::cfg::CfgTerminator::Return);
    let ras_model = build_ras_ipet_model(program, cfg, reachable_nodes);
    if !cross.is_empty() || !cross_unordered.is_empty() {
        let mut outcome = solve_function_with_cross_function_automata(
            program,
            cfg,
            entry,
            reachable_nodes,
            call_cycles,
            facts,
            function_id,
            scope,
            &loops,
            &automata,
            &presence,
            &cross,
            &cross_unordered,
            &pipeline_stalls,
            &cache_persistence,
            cache_ccg.as_ref(),
        )?;
        if outcome.solution.cache_model.is_none() {
            outcome.solution.cache_model = cache_fallback_model(program);
        }
        outcome.solution.branch_model = branch_fallback_model(branch_prediction);
        apply_pipeline_fallback(&mut outcome, program);
        apply_btb_fallback(&mut outcome, program, has_btb);
        apply_ras_fallback(&mut outcome, program, has_ras);
        return Ok(outcome);
    }
    if !automata.is_empty() || !presence.is_empty() {
        let mut outcome = solve_function_with_automata(
            cfg,
            entry,
            reachable_nodes,
            call_cycles,
            facts,
            function_id,
            scope,
            &loops,
            &automata,
            &presence,
            &pipeline_stalls,
            &cache_persistence,
            cache_ccg.as_ref(),
        )?;
        if outcome.solution.cache_model.is_none() {
            outcome.solution.cache_model = cache_fallback_model(program);
        }
        outcome.solution.branch_model = branch_fallback_model(branch_prediction);
        apply_pipeline_fallback(&mut outcome, program);
        apply_btb_fallback(&mut outcome, program, has_btb);
        apply_ras_fallback(&mut outcome, program, has_ras);
        return Ok(outcome);
    }
    let cache_models = build_cache_ipet_models(program, cfg, reachable_nodes);
    let has_calls = reachable_nodes
        .iter()
        .any(|node| !cfg.graph[*node].calls.is_empty());
    let active_interproc = branch_interproc.filter(|_| base_call_cycles.is_some() && has_calls);
    let mut branch_model = build_branch_ipet_model(
        branch_prediction,
        cfg,
        reachable_nodes,
        active_interproc.is_some(),
    );
    if !cache_models.is_empty()
        || branch_model.is_some()
        || pipeline_model.is_some()
        || btb_model.is_some()
        || ras_model.is_some()
    {
        let state_call_cycles = if active_interproc.is_some() {
            base_call_cycles.unwrap_or(call_cycles)
        } else {
            call_cycles
        };
        let state_outcome = match solve_function_with_state_products(
            cfg,
            entry,
            reachable_nodes,
            state_call_cycles,
            facts,
            function_id,
            scope,
            &loops,
            &cache_models,
            &cache_persistence,
            branch_model.as_ref(),
            &pipeline_stalls,
            pipeline_model,
            active_interproc,
            None,
            btb_model.as_ref(),
            ras_model.as_ref(),
            true,
        ) {
            Ok(outcome) => outcome,
            Err(IpetError::Unknown(reason)) if reason == "ipet-model-too-large" => None,
            Err(error) => return Err(error),
        };
        if let Some(mut outcome) = state_outcome {
            if outcome.solution.cache_model.is_none() {
                outcome.solution.cache_model = cache_fallback_model(program);
            }
            if outcome.solution.branch_model.is_none() {
                outcome.solution.branch_model = branch_fallback_model(branch_prediction);
            }
            apply_pipeline_fallback(&mut outcome, program);
            apply_btb_fallback(&mut outcome, program, has_btb);
            apply_ras_fallback(&mut outcome, program, has_ras);
            return Ok(outcome);
        }
    }
    branch_model = build_branch_ipet_model(branch_prediction, cfg, reachable_nodes, false);
    if !cache_models.is_empty()
        || branch_model.is_some()
        || pipeline_model.is_some()
        || btb_model.is_some()
        || ras_model.is_some()
    {
        let state_outcome = match solve_function_with_state_products(
            cfg,
            entry,
            reachable_nodes,
            call_cycles,
            facts,
            function_id,
            scope,
            &loops,
            &cache_models,
            &cache_persistence,
            branch_model.as_ref(),
            &pipeline_stalls,
            pipeline_model,
            None,
            None,
            btb_model.as_ref(),
            ras_model.as_ref(),
            true,
        ) {
            Ok(outcome) => outcome,
            Err(IpetError::Unknown(reason)) if reason == "ipet-model-too-large" => None,
            Err(error) => return Err(error),
        };
        if let Some(mut outcome) = state_outcome {
            if outcome.solution.cache_model.is_none() {
                outcome.solution.cache_model = cache_fallback_model(program);
            }
            if outcome.solution.branch_model.is_none() {
                outcome.solution.branch_model = branch_fallback_model(branch_prediction);
            }
            apply_pipeline_fallback(&mut outcome, program);
            apply_btb_fallback(&mut outcome, program, has_btb);
            apply_ras_fallback(&mut outcome, program, has_ras);
            return Ok(outcome);
        }
    }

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

    let mut objective = objective(
        cfg,
        &block_vars,
        call_cycles,
        &cache_persistence,
        cache_ccg.as_ref(),
    );
    for (edge, variable) in &edge_vars {
        if let Some(stall) = pipeline_stalls.get(edge) {
            objective += *variable * *stall;
        }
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
    let mut cache_variables = 0_usize;
    let mut cache_conflicts = 0_usize;
    let mut cache_conflict_sets = 0_usize;
    let mut cache_conflict_lines = 0_usize;
    let block_execution = |node: NodeIndex| -> Expression {
        block_vars
            .get(&node)
            .copied()
            .map_or(Expression::from(0.0), Expression::from)
    };
    let loop_entries = |loop_: &LoopModel| -> Expression {
        let mut expression = Expression::from(if loop_.is_entry { 1.0 } else { 0.0 });
        for edge in &loop_.entry_edges {
            if let Some(variable) = edge_vars.get(edge) {
                expression += *variable;
            }
        }
        expression
    };
    let mut ccg_application: Option<CcgApplication> = None;
    if let Some(ccg_model) = cache_ccg.as_ref() {
        let application = ccg::add_constraints(
            &mut vars,
            ccg_model,
            &block_execution,
            &mut model_constraints,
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
                &loops,
                &block_execution,
                &loop_entries,
                &mut model_constraints,
                &mut objective,
            );
            cache_variables = cache_variables.saturating_add(application.variables);
            cache_conflicts = cache_conflicts.saturating_add(application.conflicts);
            cache_conflict_sets = cache_conflict_sets.saturating_add(application.conflict_sets);
            cache_conflict_lines = cache_conflict_lines.saturating_add(application.conflict_lines);
        }
    }
    if block_vars
        .len()
        .saturating_add(edge_vars.len())
        .saturating_add(loop_exit_vars.len())
        .saturating_add(cache_variables)
        > MAX_MODEL_VARIABLES
    {
        return Err(IpetError::Unknown("ipet-model-too-large".to_owned()));
    }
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
    let mut blocks = Vec::new();
    for (node, var) in &block_vars {
        let value = solution.value(*var);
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
            blocks.push(CfgIpetBlockCount {
                block: cfg.graph[*node].id.clone(),
                executions: rounded as u64,
            });
        }
    }
    let objective = solution.eval(&objective);
    if !objective.is_finite() || objective < 0.0 {
        return Err(IpetError::Unknown("ipet-objective-not-finite".to_owned()));
    }
    let mut outcome = IpetOutcome {
        solution: CfgIpetSolution {
            solver: SOLVER_NAME.to_owned(),
            status: status.to_owned(),
            objective,
            partitioning: None,
            cache_model: cache_model_name(cache_ccg.is_some(), cache_conflicts, &cache_persistence)
                .or_else(|| cache_fallback_model(program)),
            cache_conflicts: cache_conflict_info(
                cache_conflict_sets,
                cache_conflict_lines,
                cache_conflicts,
            ),
            cache_ccg: ccg_application.as_ref().map(cache_ccg_info),
            pipeline_model: None,
            branch_model: branch_fallback_model(branch_prediction),
            btb_model: None,
            ras_model: None,
            blocks,
        },
        partial,
        prediction_exit_costs: BTreeMap::new(),
    };
    apply_pipeline_fallback(&mut outcome, program);
    apply_btb_fallback(&mut outcome, program, has_btb);
    apply_ras_fallback(&mut outcome, program, has_ras);
    Ok(outcome)
}

fn apply_pipeline_fallback(outcome: &mut IpetOutcome, program: &ProgramCfg) {
    if outcome.solution.pipeline_model.is_none()
        && let Some(pipeline) = &program.pipeline
    {
        outcome.solution.pipeline_model = Some(if pipeline.model == "in-order-abstract" {
            "in-order-abstract".to_owned()
        } else {
            "edge-context".to_owned()
        });
    }
}

fn apply_btb_fallback(outcome: &mut IpetOutcome, program: &ProgramCfg, has_btb: bool) {
    if outcome.solution.btb_model.is_none() && has_btb && program.btb.is_some() {
        outcome.solution.btb_model = Some("block-bounds".to_owned());
    }
}

fn apply_ras_fallback(outcome: &mut IpetOutcome, program: &ProgramCfg, has_ras: bool) {
    if outcome.solution.ras_model.is_none() && has_ras && program.ras.is_some() {
        outcome.solution.ras_model = Some("block-bounds".to_owned());
    }
}

mod automata;
mod partition;
mod state_product;
#[cfg(test)]
mod tests;

use self::automata::{
    MAX_AUTOMATON_EDGES, MAX_AUTOMATON_NODES, aggregate_conflict_constraints,
    cross_function_constraints, cross_unordered_function_constraints, infeasible_path_constraints,
    ordered_automata, ordered_automaton_possible, presence_automata, solve_function_with_automata,
    solve_function_with_cross_function_automata, specific_iteration_possible,
};
use self::partition::{
    LoopModel, MAX_STATE_PARTITION_ENTRY_STATES, MAX_STATE_PARTITION_EXIT_STATES,
    MAX_STATE_PARTITION_LOCAL_NODES, PartitionRegion, STATE_PARTITION_MODEL, build_loops,
    call_site_partition_caveat, collect_state_partition_candidates, constraints,
    non_loop_fact_blocks, objective, partition_facts_supported, recovered_call_partition_caveat,
    try_solve_partitioned,
};
use self::state_product::{
    BranchInterprocModel, CachePersistenceModels, add_cache_persistence_model,
    branch_fallback_model, build_branch_ipet_model, build_btb_ipet_model, build_cache_ipet_models,
    build_cache_persistence_models, build_ras_ipet_model, cache_ccg_info, cache_conflict_info,
    cache_fallback_model, cache_model_name, cache_persistence_base_cost, pipeline_edge_stalls,
    solve_function_with_state_products,
};

#[cfg(test)]
use self::automata::{
    CrossAutomatonModel, CrossState, ModelEdge, ModelEdgeKind, ModelGraph, advance_cross_state,
    build_cross_model, cross_automaton_models, initial_cross_state,
};
#[cfg(test)]
use self::partition::solve_simple_ipet;

fn non_loop_constraints(
    cfg: &FunctionCfg,
    block_vars: &BTreeMap<NodeIndex, Variable>,
    edge_vars: &BTreeMap<EdgeIndex, Variable>,
    facts: &FlowFacts,
    function_id: &FunctionId,
    scope: FactScope<'_>,
) -> Vec<good_lp::Constraint> {
    let node_by_id: BTreeMap<_, _> = cfg
        .blocks_by_address
        .values()
        .map(|node| (cfg.graph[*node].id.clone(), *node))
        .collect();
    let mut constraints = Vec::new();
    for branch in facts
        .branches()
        .iter()
        .filter(|branch| &branch.function == function_id && scope.matches(&branch.context))
    {
        let Some(&node) = node_by_id.get(&branch.block) else {
            continue;
        };
        let Some(&block_var) = block_vars.get(&node) else {
            continue;
        };
        match branch.outcome {
            BranchOutcome::Both => {
                constraints.push(constraint::leq(Expression::from(block_var), 0.0));
            }
            BranchOutcome::Taken | BranchOutcome::NotTaken => {
                let kind = if branch.outcome == BranchOutcome::Taken {
                    crate::cfg::CfgEdgeKind::Branch
                } else {
                    crate::cfg::CfgEdgeKind::Fallthrough
                };
                let edge = cfg
                    .graph
                    .edges_directed(node, petgraph::Direction::Outgoing)
                    .find(|edge| edge.weight().site == branch.site && edge.weight().kind == kind);
                if let Some(edge_var) = edge.and_then(|edge| edge_vars.get(&edge.id())) {
                    constraints.push(constraint::leq(
                        Expression::from(*edge_var),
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
        let Some(&node) = node_by_id.get(&call.block) else {
            continue;
        };
        let Some(&block_var) = block_vars.get(&node) else {
            continue;
        };
        constraints.push(constraint::leq(
            Expression::from(block_var),
            f64::from(call.max_count),
        ));
    }
    constraints
}
