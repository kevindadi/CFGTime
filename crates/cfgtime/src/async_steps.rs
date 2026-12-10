//! Rust `async fn` / Embassy `Future::poll` state-machine step decomposition.
//!
//! Identifies async task `::poll` entry functions, locates the state
//! discriminant load and dispatcher block, separates panic/re-poll guard arms
//! from active execution steps, and computes acyclic `[bcet, wcet]` cycle
//! intervals per state step.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cfgtime_schema::{Addr, FunctionId};
use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::EdgeRef;

use crate::cfg::{
    CfgAsyncPollFunction, CfgAsyncPollInfo, CfgAsyncPollStep, CfgFunction, CfgMemoryAccessKind,
    CfgRootKind, CfgTerminator, FunctionCfg, ProgramCfg,
};
use crate::rules::normalize_crate_hashes;

/// Decomposes async `::poll` state machines across `program`.
///
/// Returns `None` when no matching async `::poll` functions with multi-arm
/// state dispatchers are found.
#[must_use]
pub(crate) fn analyze_program(program: &ProgramCfg) -> Option<CfgAsyncPollInfo> {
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
        let Some(entry_info) =
            analyze_poll_function(func, task_names.get(&func.id).cloned(), &functions_by_id)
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
            "Steps containing loops or indirect non-switch cycles leave per-step `[bcet_cycles, wcet_cycles]` as `null`."
                .to_owned(),
            "Shared epilogue blocks reachable from multiple state arms are included in each arm's step cost."
                .to_owned(),
        ],
    })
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
    func: &CfgFunction,
    task_name: Option<String>,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> Option<CfgAsyncPollFunction> {
    let cfg = &func.cfg;
    let entry = cfg.entry?;
    let (prefix_nodes, dispatch_node) = find_dispatch_block(cfg, entry)?;
    let discriminant_offset = find_discriminant_offset(cfg, &prefix_nodes, dispatch_node);
    let arm_entries = collect_arm_entries(cfg, dispatch_node);
    if arm_entries.len() < 2 {
        return None;
    }

    let mut steps = Vec::with_capacity(arm_entries.len());
    for (idx, &arm_node) in arm_entries.iter().enumerate() {
        let arm_nodes = reachable_subgraph(cfg, arm_node, dispatch_node);
        let is_panic_arm = classify_panic_arm(cfg, arm_node, &arm_nodes, functions_by_id);
        let callees = collect_callees(cfg, &arm_nodes, functions_by_id);

        let mut step_nodes: BTreeSet<NodeIndex> = prefix_nodes.iter().copied().collect();
        step_nodes.insert(dispatch_node);
        step_nodes.extend(arm_nodes.iter().copied());
        let (bcet_cycles, wcet_cycles) =
            compute_dag_step_bounds(cfg, entry, &step_nodes, functions_by_id);

        let entry_block = &cfg.graph[arm_node];
        steps.push(CfgAsyncPollStep {
            step_index: u32::try_from(idx).unwrap_or(u32::MAX),
            entry_block: entry_block.id.clone(),
            entry_address: Addr::new(entry_block.address),
            is_panic_arm,
            blocks: u32::try_from(arm_nodes.len()).unwrap_or(u32::MAX),
            callees,
            bcet_cycles,
            wcet_cycles,
        });
    }

    Some(CfgAsyncPollFunction {
        function: func.id.clone(),
        name: normalize_crate_hashes(&func.primary_name),
        task_name,
        dispatch_block: cfg.graph[dispatch_node].id.clone(),
        discriminant_offset,
        steps,
    })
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

fn is_small_decision_block(cfg: &FunctionCfg, node: NodeIndex) -> bool {
    let block = &cfg.graph[node];
    let outgoing_count = cfg.graph.edges_directed(node, Direction::Outgoing).count();
    outgoing_count == 2
        && block.calls.is_empty()
        && block.instructions.len() <= 5
        && matches!(
            block.terminator,
            CfgTerminator::Branch | CfgTerminator::Jump
        )
}

fn collect_arm_entries(cfg: &FunctionCfg, dispatch: NodeIndex) -> Vec<NodeIndex> {
    let mut arms = BTreeSet::new();
    let mut visited_decisions = BTreeSet::new();
    let mut stack = Vec::new();

    visited_decisions.insert(dispatch);
    for edge in cfg.graph.edges_directed(dispatch, Direction::Outgoing) {
        stack.push((edge.target(), 0_usize));
    }

    while let Some((node, depth)) = stack.pop() {
        if depth < 8 && is_small_decision_block(cfg, node) && visited_decisions.insert(node) {
            for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
                stack.push((edge.target(), depth + 1));
            }
        } else {
            arms.insert(node);
        }
    }

    let mut ordered: Vec<NodeIndex> = arms.into_iter().collect();
    ordered.sort_by_key(|&node| cfg.graph[node].address);
    ordered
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
    let mut lo = cycles.min;
    let mut hi = cycles.max;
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
            lo += c_lo;
            hi += c_hi;
        }
    }
    Some((lo, hi))
}

fn compute_dag_step_bounds(
    cfg: &FunctionCfg,
    entry: NodeIndex,
    step_nodes: &BTreeSet<NodeIndex>,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
) -> (Option<f64>, Option<f64>) {
    if !step_nodes.contains(&entry) {
        return (None, None);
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
        return (None, None);
    }

    let mut min_to: BTreeMap<NodeIndex, f64> = BTreeMap::new();
    let mut max_to: BTreeMap<NodeIndex, f64> = BTreeMap::new();
    let entry_cost = block_step_cost(&cfg.graph[entry], functions_by_id);
    let Some((e_min, e_max)) = entry_cost else {
        return (None, None);
    };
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
            let Some((t_min, t_max)) = block_step_cost(&cfg.graph[target], functions_by_id) else {
                return (None, None);
            };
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

    (best_exit_min, best_exit_max)
}
