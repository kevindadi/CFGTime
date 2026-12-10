//! Interprocedural Ferdinand & Wilhelm Must/May/Persistence abstract LRU
//! cache analysis.
//!
//! Tracks two complementary abstract domains per cache set:
//! - **Must domain** (max possible age `< ways`): proves `AlwaysHit` lines to
//!   tighten `WCET` upper bounds without concrete state explosion.
//! - **May domain** (min possible age `< ways`): proves `AlwaysMiss` lines to
//!   tighten `BCET` lower bounds.
//!
//! Call-return edges apply per-function [`CalleeEvictionSummary`] effects so
//! disjoint cache sets remain cached across deterministic calls instead of
//! flushing the entire cache on every call return.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cfgtime_schema::FunctionId;
use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::EdgeRef;

use crate::cache_persistence::{PersistenceAnalysis, PersistenceRegion};
use crate::cache_state::{
    CacheAccess, CacheAccessKind, CacheGeometry, data_accesses, instruction_accesses,
};
use crate::cfg::{CfgBlock, CfgCallEdge, CfgEdgeKind, CfgFunction, FunctionCfg, ProgramCfg};

/// Per-set eviction and footprint summary for one callee function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CalleeEvictionSummary {
    /// True when the callee (or a transitive callee) is external, recursive,
    /// unresolved, or contains unresolved memory addresses (for D-Cache).
    pub(crate) full_invalidation: bool,
    /// Upper bound on distinct allocating lines touched per cache set (`<= ways`).
    pub(crate) max_evictions: Vec<usize>,
    /// Set of lines touched per cache set along any callee path.
    pub(crate) may_lines: Vec<BTreeSet<u64>>,
}

impl CalleeEvictionSummary {
    fn empty(sets: usize) -> Self {
        Self {
            full_invalidation: false,
            max_evictions: vec![0; sets],
            may_lines: vec![BTreeSet::new(); sets],
        }
    }

    fn invalidated(sets: usize) -> Self {
        Self {
            full_invalidation: true,
            max_evictions: vec![0; sets],
            may_lines: vec![BTreeSet::new(); sets],
        }
    }

    fn merge_from(&mut self, other: &Self, ways: usize) {
        if other.full_invalidation {
            self.full_invalidation = true;
            return;
        }
        for (set_idx, other_lines) in other.may_lines.iter().enumerate() {
            if let Some(lines) = self.may_lines.get_mut(set_idx) {
                lines.extend(other_lines.iter().copied());
                self.max_evictions[set_idx] = lines.len().min(ways);
            }
        }
    }
}

/// Abstract Must-cache state: maps each guaranteed-resident line to an upper
/// bound on its LRU age (`0..ways`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MustCacheState {
    sets: Vec<BTreeMap<u64, usize>>,
}

impl MustCacheState {
    pub(crate) fn cold(sets: usize) -> Self {
        Self {
            sets: vec![BTreeMap::new(); sets],
        }
    }

    #[must_use]
    pub(crate) fn join(&self, other: &Self) -> Self {
        let sets = self
            .sets
            .iter()
            .zip(&other.sets)
            .map(|(a, b)| {
                let mut joined = BTreeMap::new();
                for (line, &age_a) in a {
                    if let Some(&age_b) = b.get(line) {
                        joined.insert(*line, age_a.max(age_b));
                    }
                }
                joined
            })
            .collect();
        Self { sets }
    }

    pub(crate) fn access(&mut self, line: u64, geometry: CacheGeometry, allocate: bool) -> bool {
        if geometry.ways == 0 || self.sets.is_empty() {
            return false;
        }
        let set_idx = usize::try_from(line % geometry.sets.max(1)).unwrap_or(0);
        let Some(set) = self.sets.get_mut(set_idx) else {
            return false;
        };
        let old_age = set.get(&line).copied();
        let must_hit = old_age.is_some();
        if !allocate && !must_hit {
            return false;
        }
        let limit = old_age.unwrap_or(geometry.ways);
        let mut next = BTreeMap::new();
        for (&existing_line, &age) in set.iter() {
            if existing_line == line {
                continue;
            }
            let new_age = if age < limit { age + 1 } else { age };
            if new_age < geometry.ways {
                next.insert(existing_line, new_age);
            }
        }
        next.insert(line, 0);
        *set = next;
        must_hit
    }

    pub(crate) fn apply_callee_eviction(&mut self, eviction: &CalleeEvictionSummary, ways: usize) {
        if eviction.full_invalidation {
            for set in &mut self.sets {
                set.clear();
            }
            return;
        }
        for (set_idx, set) in self.sets.iter_mut().enumerate() {
            let delta = eviction.max_evictions.get(set_idx).copied().unwrap_or(0);
            if delta == 0 {
                continue;
            }
            set.retain(|_, age| {
                *age = age.saturating_add(delta);
                *age < ways
            });
        }
    }
}

/// Abstract May-cache state: maps each potentially-resident line to a lower
/// bound on its LRU age (`0..ways`), or `top = true` when any line might reside.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MayCacheState {
    sets: Vec<BTreeMap<u64, usize>>,
    top: bool,
}

impl MayCacheState {
    pub(crate) fn cold(sets: usize) -> Self {
        Self {
            sets: vec![BTreeMap::new(); sets],
            top: false,
        }
    }

    #[must_use]
    pub(crate) fn join(&self, other: &Self) -> Self {
        if self.top || other.top {
            return Self {
                sets: vec![BTreeMap::new(); self.sets.len()],
                top: true,
            };
        }
        let sets = self
            .sets
            .iter()
            .zip(&other.sets)
            .map(|(a, b)| {
                let mut joined = a.clone();
                for (line, &age_b) in b {
                    joined
                        .entry(*line)
                        .and_modify(|age_a| *age_a = (*age_a).min(age_b))
                        .or_insert(age_b);
                }
                joined
            })
            .collect();
        Self { sets, top: false }
    }

    pub(crate) fn access(&mut self, line: u64, geometry: CacheGeometry, allocate: bool) -> bool {
        if self.top {
            return true;
        }
        if geometry.ways == 0 || self.sets.is_empty() {
            return false;
        }
        let set_idx = usize::try_from(line % geometry.sets.max(1)).unwrap_or(0);
        let Some(set) = self.sets.get_mut(set_idx) else {
            return false;
        };
        let old_age = set.get(&line).copied();
        let may_hit = old_age.is_some();
        if !allocate && !may_hit {
            return false;
        }
        let limit = old_age.unwrap_or(geometry.ways);
        let mut next = BTreeMap::new();
        for (&existing_line, &age) in set.iter() {
            if existing_line == line {
                continue;
            }
            let new_age = if age < limit { age + 1 } else { age };
            if new_age < geometry.ways {
                next.insert(existing_line, new_age);
            }
        }
        next.insert(line, 0);
        *set = next;
        may_hit
    }

    pub(crate) fn apply_callee_eviction(&mut self, eviction: &CalleeEvictionSummary, ways: usize) {
        if eviction.full_invalidation {
            self.top = true;
            for set in &mut self.sets {
                set.clear();
            }
            return;
        }
        if self.top || ways == 0 {
            return;
        }
        for (set_idx, set) in self.sets.iter_mut().enumerate() {
            if let Some(callee_lines) = eviction.may_lines.get(set_idx) {
                for &line in callee_lines {
                    set.insert(line, 0);
                }
            }
        }
    }
}

/// Abstract Must/May per-block miss and per-line hit-range results.
#[derive(Clone, Debug, Default)]
pub(crate) struct AbstractCacheBlockResult {
    pub(crate) misses_min: u32,
    pub(crate) misses_max: u32,
    pub(crate) hits_by_line: BTreeMap<u64, (u32, u32)>,
}

/// Builds per-function `I-Cache` callee eviction summaries across `program.calls`.
#[must_use]
pub(crate) fn build_icache_callee_summaries(
    program: &ProgramCfg,
    geometry: CacheGeometry,
) -> BTreeMap<FunctionId, CalleeEvictionSummary> {
    build_callee_summaries(program, geometry, false, false)
}

/// Builds per-function `D-Cache` callee eviction summaries across `program.calls`.
#[must_use]
pub(crate) fn build_dcache_callee_summaries(
    program: &ProgramCfg,
    geometry: CacheGeometry,
    write_allocate: bool,
) -> BTreeMap<FunctionId, CalleeEvictionSummary> {
    build_callee_summaries(program, geometry, true, write_allocate)
}

fn build_callee_summaries(
    program: &ProgramCfg,
    geometry: CacheGeometry,
    is_data: bool,
    write_allocate: bool,
) -> BTreeMap<FunctionId, CalleeEvictionSummary> {
    let sets = usize::try_from(geometry.sets.max(1)).unwrap_or(1);
    let functions: BTreeMap<&FunctionId, &CfgFunction> = program
        .functions
        .iter()
        .map(|func| (&func.id, func))
        .collect();
    let mut calls_by_caller: BTreeMap<&FunctionId, Vec<&CfgCallEdge>> = BTreeMap::new();
    for edge in &program.calls {
        calls_by_caller.entry(&edge.caller).or_default().push(edge);
    }

    let mut memo: BTreeMap<FunctionId, CalleeEvictionSummary> = BTreeMap::new();
    let mut visiting: BTreeSet<FunctionId> = BTreeSet::new();

    for func in &program.functions {
        summarize_callee(
            &func.id,
            &functions,
            &calls_by_caller,
            geometry,
            sets,
            is_data,
            write_allocate,
            &mut visiting,
            &mut memo,
        );
    }
    memo
}

#[allow(clippy::too_many_arguments)]
fn summarize_callee(
    id: &FunctionId,
    functions: &BTreeMap<&FunctionId, &CfgFunction>,
    calls_by_caller: &BTreeMap<&FunctionId, Vec<&CfgCallEdge>>,
    geometry: CacheGeometry,
    sets: usize,
    is_data: bool,
    write_allocate: bool,
    visiting: &mut BTreeSet<FunctionId>,
    memo: &mut BTreeMap<FunctionId, CalleeEvictionSummary>,
) -> CalleeEvictionSummary {
    if let Some(cached) = memo.get(id) {
        return cached.clone();
    }
    if !visiting.insert(id.clone()) {
        return CalleeEvictionSummary::invalidated(sets);
    }

    let Some(&func) = functions.get(id) else {
        visiting.remove(id);
        return CalleeEvictionSummary::invalidated(sets);
    };

    if func.kind == cfgtime_schema::FunctionKind::External || func.cfg.blocks_by_address.is_empty()
    {
        visiting.remove(id);
        let summary = CalleeEvictionSummary::invalidated(sets);
        memo.insert(id.clone(), summary.clone());
        return summary;
    }

    let mut summary = CalleeEvictionSummary::empty(sets);
    let set_count = geometry.sets.max(1);
    for block in func.cfg.graph.node_weights() {
        let accesses = if is_data {
            let has_unresolved = block
                .instructions
                .iter()
                .any(|insn| insn.memory_accesses.iter().any(|acc| acc.address.is_none()));
            if has_unresolved {
                visiting.remove(id);
                let inv = CalleeEvictionSummary::invalidated(sets);
                memo.insert(id.clone(), inv.clone());
                return inv;
            }
            data_accesses(block, geometry)
        } else {
            instruction_accesses(block, geometry)
        };

        for access in accesses {
            let allocates = !is_data || access.kind != CacheAccessKind::Write || write_allocate;
            if !allocates {
                continue;
            }
            let set_idx = usize::try_from(access.line % set_count).unwrap_or(0);
            if let Some(lines) = summary.may_lines.get_mut(set_idx) {
                lines.insert(access.line);
                summary.max_evictions[set_idx] = lines.len().min(geometry.ways);
            }
        }
    }

    if let Some(edges) = calls_by_caller.get(id) {
        for edge in edges {
            if edge.unresolved {
                summary.full_invalidation = true;
                break;
            }
            let mut targets = Vec::new();
            if let Some(callee) = &edge.callee {
                targets.push(callee.clone());
            } else {
                targets.extend(edge.candidates.iter().cloned());
            }
            if targets.is_empty() {
                summary.full_invalidation = true;
                break;
            }
            for target in targets {
                let sub = summarize_callee(
                    &target,
                    functions,
                    calls_by_caller,
                    geometry,
                    sets,
                    is_data,
                    write_allocate,
                    visiting,
                    memo,
                );
                summary.merge_from(&sub, geometry.ways);
                if summary.full_invalidation {
                    break;
                }
            }
            if summary.full_invalidation {
                break;
            }
        }
    }

    visiting.remove(id);
    memo.insert(id.clone(), summary.clone());
    summary
}

fn call_return_eviction(
    block: &CfgBlock,
    site: u64,
    summaries: &BTreeMap<FunctionId, CalleeEvictionSummary>,
    sets: usize,
    ways: usize,
) -> CalleeEvictionSummary {
    let Some(call) = block.calls.iter().find(|call| call.site == site) else {
        return CalleeEvictionSummary::invalidated(sets);
    };
    if call.unresolved || call.null_target {
        return if call.null_target {
            CalleeEvictionSummary::empty(sets)
        } else {
            CalleeEvictionSummary::invalidated(sets)
        };
    }

    let mut targets = Vec::new();
    if let Some(target_fn) = &call.target_function {
        targets.push(target_fn);
    }
    for candidate in &call.candidates {
        if let Some(target_fn) = &candidate.target_function {
            targets.push(target_fn);
        }
    }
    if targets.is_empty() {
        return CalleeEvictionSummary::invalidated(sets);
    }

    let mut merged = CalleeEvictionSummary::empty(sets);
    for target in targets {
        if let Some(sub) = summaries.get(target) {
            merged.merge_from(sub, ways);
        } else {
            merged.full_invalidation = true;
        }
        if merged.full_invalidation {
            break;
        }
    }
    merged
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AbstractDomainState {
    must: MustCacheState,
    may: MayCacheState,
}

impl AbstractDomainState {
    fn cold(sets: usize) -> Self {
        Self {
            must: MustCacheState::cold(sets),
            may: MayCacheState::cold(sets),
        }
    }

    fn join(&self, other: &Self) -> Self {
        Self {
            must: self.must.join(&other.must),
            may: self.may.join(&other.may),
        }
    }
}

fn access_allocates(kind: CacheAccessKind, write_allocate: bool) -> bool {
    kind != CacheAccessKind::Write || write_allocate
}

/// Runs Must/May/Persistence abstract LRU cache analysis over `cfg` using
/// interprocedural callee eviction summaries.
pub(crate) fn analyze_function_abstract(
    cfg: &FunctionCfg,
    accesses: &BTreeMap<NodeIndex, Vec<CacheAccess>>,
    geometry: CacheGeometry,
    write_allocate: bool,
    invalidate_on_call: bool,
    callee_summaries: &BTreeMap<FunctionId, CalleeEvictionSummary>,
) -> (
    BTreeMap<NodeIndex, AbstractCacheBlockResult>,
    PersistenceAnalysis,
) {
    let Some(entry) = cfg.entry else {
        return (BTreeMap::new(), PersistenceAnalysis::default());
    };
    let sets = usize::try_from(geometry.sets.max(1)).unwrap_or(1);
    let mut entry_states: BTreeMap<NodeIndex, AbstractDomainState> = BTreeMap::new();
    let mut queue = VecDeque::new();
    let mut queued = BTreeSet::new();

    entry_states.insert(entry, AbstractDomainState::cold(sets));
    queue.push_back(entry);
    queued.insert(entry);

    let max_visits = cfg.blocks_by_address.len().saturating_mul(64).max(1024);
    let mut visits = 0_usize;

    while let Some(node) = queue.pop_front() {
        queued.remove(&node);
        visits += 1;
        if visits > max_visits {
            break;
        }
        let Some(mut exit_state) = entry_states.get(&node).cloned() else {
            continue;
        };
        let block_accesses = accesses.get(&node).map_or(&[][..], Vec::as_slice);
        for access in block_accesses {
            let allocate = access_allocates(access.kind, write_allocate);
            let _ = exit_state.must.access(access.line, geometry, allocate);
            let _ = exit_state.may.access(access.line, geometry, allocate);
        }

        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            let target = edge.target();
            let mut next = exit_state.clone();
            if edge.weight().kind == CfgEdgeKind::CallReturn && invalidate_on_call {
                let eviction = call_return_eviction(
                    &cfg.graph[node],
                    edge.weight().site,
                    callee_summaries,
                    sets,
                    geometry.ways,
                );
                next.must.apply_callee_eviction(&eviction, geometry.ways);
                next.may.apply_callee_eviction(&eviction, geometry.ways);
            }

            let changed = match entry_states.get(&target) {
                None => {
                    entry_states.insert(target, next);
                    true
                }
                Some(prev) => {
                    let joined = prev.join(&next);
                    if &joined == prev {
                        false
                    } else {
                        entry_states.insert(target, joined);
                        true
                    }
                }
            };
            if changed && queued.insert(target) {
                queue.push_back(target);
            }
        }
    }

    let mut block_results = BTreeMap::new();
    for &node in cfg.blocks_by_address.values() {
        let Some(mut state) = entry_states.get(&node).cloned() else {
            continue;
        };
        let block_accesses = accesses.get(&node).map_or(&[][..], Vec::as_slice);
        let mut res = AbstractCacheBlockResult::default();
        for access in block_accesses {
            let allocate = access_allocates(access.kind, write_allocate);
            let must_hit = state.must.access(access.line, geometry, allocate);
            let may_hit = state.may.access(access.line, geometry, allocate);
            let counts = res.hits_by_line.entry(access.line).or_insert((0, 0));
            if must_hit {
                counts.0 = counts.0.saturating_add(1);
                counts.1 = counts.1.saturating_add(1);
            } else if !may_hit {
                res.misses_min = res.misses_min.saturating_add(1);
                res.misses_max = res.misses_max.saturating_add(1);
            } else {
                counts.1 = counts.1.saturating_add(1);
                res.misses_max = res.misses_max.saturating_add(1);
            }
        }
        block_results.insert(node, res);
    }

    let persistence = analyze_abstract_loop_persistence(
        cfg,
        accesses,
        geometry,
        write_allocate,
        invalidate_on_call,
        callee_summaries,
    );
    (block_results, persistence)
}

fn analyze_abstract_loop_persistence(
    cfg: &FunctionCfg,
    accesses: &BTreeMap<NodeIndex, Vec<CacheAccess>>,
    geometry: CacheGeometry,
    write_allocate: bool,
    invalidate_on_call: bool,
    callee_summaries: &BTreeMap<FunctionId, CalleeEvictionSummary>,
) -> PersistenceAnalysis {
    let graph_analysis = crate::cfg_graph::analyze(cfg);
    let mut persistence = PersistenceAnalysis::default();
    let sets = usize::try_from(geometry.sets.max(1)).unwrap_or(1);

    for loop_info in &graph_analysis.loops {
        let Some(&header_node) = cfg
            .blocks_by_address
            .values()
            .find(|&&node| cfg.graph[node].id == loop_info.header)
        else {
            continue;
        };
        persistence.loops_analyzed = persistence.loops_analyzed.saturating_add(1);

        let loop_nodes: Vec<NodeIndex> = loop_info
            .blocks
            .iter()
            .filter_map(|id| {
                cfg.blocks_by_address
                    .values()
                    .copied()
                    .find(|&node| cfg.graph[node].id == *id)
            })
            .collect();
        let node_set: BTreeSet<NodeIndex> = loop_nodes.iter().copied().collect();

        let mut set_lines: Vec<BTreeSet<u64>> = vec![BTreeSet::new(); sets];
        let mut loop_alloc_lines: BTreeMap<usize, BTreeSet<u64>> = BTreeMap::new();
        let mut full_invalidation = false;

        for &node in &loop_nodes {
            if let Some(block_accesses) = accesses.get(&node) {
                for access in block_accesses {
                    let set_idx = usize::try_from(access.line % geometry.sets.max(1)).unwrap_or(0);
                    if access_allocates(access.kind, write_allocate) {
                        if let Some(set) = set_lines.get_mut(set_idx) {
                            set.insert(access.line);
                        }
                        loop_alloc_lines
                            .entry(set_idx)
                            .or_default()
                            .insert(access.line);
                    }
                }
            }

            if invalidate_on_call {
                for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
                    if edge.weight().kind == CfgEdgeKind::CallReturn
                        && node_set.contains(&edge.target())
                    {
                        let eviction = call_return_eviction(
                            &cfg.graph[node],
                            edge.weight().site,
                            callee_summaries,
                            sets,
                            geometry.ways,
                        );
                        if eviction.full_invalidation {
                            full_invalidation = true;
                            break;
                        }
                        for (set_idx, callee_set) in eviction.may_lines.iter().enumerate() {
                            if let Some(lines) = set_lines.get_mut(set_idx) {
                                lines.extend(callee_set.iter().copied());
                            }
                        }
                    }
                }
            }
            if full_invalidation {
                break;
            }
        }

        if full_invalidation {
            continue;
        }

        let mut persistent = BTreeSet::new();
        for (set_idx, total_lines) in set_lines.iter().enumerate() {
            if total_lines.len() <= geometry.ways
                && let Some(alloc_lines) = loop_alloc_lines.get(&set_idx)
            {
                for &line in alloc_lines {
                    persistent.insert(geometry.line_address(line));
                }
            }
        }
        if !persistent.is_empty() {
            persistence.loops_persistent = persistence.loops_persistent.saturating_add(1);
            persistence.regions.push(PersistenceRegion {
                header: cfg.graph[header_node].id.clone(),
                blocks: loop_nodes,
                lines: persistent,
            });
        }
    }

    persistence
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cfgtime_schema::{CostRange, FunctionId, FunctionKind, Language};

    use super::{
        MayCacheState, MustCacheState, analyze_function_abstract, build_icache_callee_summaries,
    };
    use crate::cache_state::{CacheAccess, CacheAccessKind, CacheGeometry};
    use crate::cfg::{
        CfgBlockDraft, CfgCallEdge, CfgCallSite, CfgEdgeDraft, CfgEdgeKind, CfgInstruction,
        CfgTerminator, FunctionCfg, ProgramCfg,
    };

    #[test]
    fn must_and_may_domains_prove_always_hit_and_always_miss() {
        let geom = CacheGeometry {
            line_bytes: 32,
            sets: 2,
            ways: 2,
        };
        let mut s1 = (MustCacheState::cold(2), MayCacheState::cold(2));
        // Branch 1 touches set-0 lines 0 and 2.
        assert!(!s1.0.access(0, geom, true));
        assert!(!s1.1.access(0, geom, true));
        assert!(!s1.0.access(2, geom, true));
        assert!(!s1.1.access(2, geom, true));

        let mut s2 = (MustCacheState::cold(2), MayCacheState::cold(2));
        // Branch 2 touches set-0 lines 4 and 0 (so line 0 survives both branches in Must!).
        assert!(!s2.0.access(4, geom, true));
        assert!(!s2.1.access(4, geom, true));
        assert!(!s2.0.access(0, geom, true));
        assert!(!s2.1.access(0, geom, true));

        let must_joined = s1.0.join(&s2.0);
        let may_joined = s1.1.join(&s2.1);

        let mut after_must = must_joined;
        let mut after_may = may_joined;
        // Line 0 must hit (present in both, max age = 1 < ways=2)!
        assert!(after_must.access(0, geom, true));
        assert!(after_may.access(0, geom, true));
        // Line 2 is only in Branch 1: not Must-hit, still May-hit.
        assert!(!after_must.access(2, geom, true));
        assert!(after_may.access(2, geom, true));
        // Line 6 (set 0) was never touched in either branch: May proves AlwaysMiss!
        assert!(!after_must.access(6, geom, true));
        assert!(!after_may.access(6, geom, true));
    }

    fn test_insn(
        address: u64,
        mnemonic: &str,
        is_call: bool,
        is_jump: bool,
        is_return: bool,
        direct_target: Option<u64>,
    ) -> CfgInstruction {
        CfgInstruction {
            address,
            size: 4,
            bytes: vec![0; 4],
            mnemonic: mnemonic.to_owned(),
            operands: String::new(),
            text: mnemonic.to_owned(),
            is_call,
            is_jump,
            is_return,
            is_conditional: false,
            direct_target,
            indirect: None,
            memory_accesses: Vec::new(),
            cycles: Some(CostRange::exact(1.0)),
            source: None,
        }
    }

    fn test_cfg_function(
        id: &str,
        name: &str,
        address: u64,
        size: u64,
        cfg: FunctionCfg,
    ) -> crate::cfg::CfgFunction {
        crate::cfg::CfgFunction {
            id: FunctionId::new(id),
            primary_name: name.to_owned(),
            demangled_name: None,
            symbols: vec![name.to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address,
            size,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg,
            wcet: None,
        }
    }

    fn build_caller_callee_loop_program() -> (ProgramCfg, FunctionCfg) {
        let call_site = CfgCallSite {
            site: 0x1000,
            target: Some(0x1020),
            target_function: Some(FunctionId::new("fn:helper")),
            direct: true,
            tail: false,
            conditional: false,
            heuristic: false,
            unresolved: false,
            null_target: false,
            noreturn: false,
            candidates: Vec::new(),
        };
        let loop_cfg = FunctionCfg::build(
            vec![
                CfgBlockDraft {
                    address: 0x1000,
                    size: 4,
                    instructions: vec![test_insn(0x1000, "jal", true, false, false, Some(0x1020))],
                    calls: vec![call_site],
                    cycles: Some(CostRange::exact(1.0)),
                    terminator: CfgTerminator::Call,
                },
                CfgBlockDraft {
                    address: 0x1004,
                    size: 4,
                    instructions: vec![test_insn(0x1004, "j", false, true, false, Some(0x1000))],
                    calls: Vec::new(),
                    cycles: Some(CostRange::exact(1.0)),
                    terminator: CfgTerminator::Jump,
                },
            ],
            vec![
                CfgEdgeDraft {
                    from: 0x1000,
                    to: 0x1004,
                    kind: CfgEdgeKind::CallReturn,
                    site: 0x1000,
                    conditional: false,
                },
                CfgEdgeDraft {
                    from: 0x1004,
                    to: 0x1000,
                    kind: CfgEdgeKind::Jump,
                    site: 0x1004,
                    conditional: false,
                },
            ],
            Some(0x1000),
        );
        let helper_cfg = FunctionCfg::build(
            vec![CfgBlockDraft {
                address: 0x1020,
                size: 4,
                instructions: vec![test_insn(0x1020, "ret", false, false, true, None)],
                calls: Vec::new(),
                cycles: Some(CostRange::exact(1.0)),
                terminator: CfgTerminator::Return,
            }],
            Vec::new(),
            Some(0x1020),
        );
        let mut program = ProgramCfg::new(vec![
            test_cfg_function("fn:caller", "caller", 0x1000, 8, loop_cfg.clone()),
            test_cfg_function("fn:helper", "helper", 0x1020, 4, helper_cfg),
        ]);
        program.calls.push(CfgCallEdge {
            caller: FunctionId::new("fn:caller"),
            callee: Some(FunctionId::new("fn:helper")),
            candidates: Vec::new(),
            site: cfgtime_schema::Addr::new(0x1000),
            direct: true,
            tail: false,
            conditional: false,
            heuristic: false,
            unresolved: false,
            confidence: cfgtime_schema::Confidence::High,
        });
        (program, loop_cfg)
    }

    #[test]
    fn callee_summary_preserves_disjoint_sets_and_proves_loop_persistence() {
        let geom = CacheGeometry {
            line_bytes: 32,
            sets: 2,
            ways: 2,
        };
        let (program, loop_cfg) = build_caller_callee_loop_program();
        let summaries = build_icache_callee_summaries(&program, geom);
        let helper_sum = &summaries[&FunctionId::new("fn:helper")];
        assert!(!helper_sum.full_invalidation);
        // Helper only touches set 1 (`line = 0x81`), leaving set 0 eviction = 0!
        assert_eq!(helper_sum.max_evictions, vec![0, 1]);

        let accesses: BTreeMap<_, _> = loop_cfg
            .blocks_by_address
            .values()
            .map(|&node| {
                (
                    node,
                    vec![CacheAccess {
                        line: 0x80,
                        kind: CacheAccessKind::Fetch,
                    }],
                )
            })
            .collect();
        let (results, persistence) =
            analyze_function_abstract(&loop_cfg, &accesses, geom, true, true, &summaries);
        // Set-0 line 0x80 survives helper's call return and becomes a Must-hit on block 0x1004!
        assert_eq!(results[&loop_cfg.blocks_by_address[&0x1004]].misses_max, 0);
        // And the loop containing the call is still proven persistent in set 0!
        assert_eq!(persistence.loops_persistent, 1);
    }
}
