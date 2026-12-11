//! Data-cache analysis.
//!
//! The analysis simulates the modeled LRU data cache along each function CFG.
//! Each function starts from a cold cache. Distinct concrete cache states
//! reaching a block are tracked up to a configured limit; if the limit is
//! exceeded, the function falls back to an all-miss bound for the resolved
//! accesses.
//!
//! Only accesses whose addresses are statically resolved are modeled. Stack,
//! indexed and otherwise unknown accesses are counted in the metadata but do
//! not contribute miss penalties. Call-return edges can conservatively clear
//! the modeled state because callee data accesses are outside this local
//! analysis.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::EdgeRef;

use cfgtime_schema::{Addr, CostRange, FunctionId};

use crate::board_profile::{
    CacheAnalysisMode, CacheReplacement, DataCacheProfile, MemoryRegion, is_address_cacheable,
};
use crate::cache_ai::{self, CalleeEvictionSummary};
use crate::cache_persistence;
use crate::cache_state::{
    CacheAccess, CacheAccessKind, CacheGeometry, CacheSimulation, CacheState, simulate,
};
use crate::cfg::{
    CfgBlockDataCache, CfgBlockDataCacheLine, CfgCacheLineClass, CfgCachePersistenceInfo,
    CfgDataCacheInfo, CfgEdgeKind, FunctionCfg, ProgramCfg,
};

struct CacheModel {
    sets: u64,
    ways: usize,
    line_bytes: u64,
    replacement: CacheReplacement,
    miss_penalty: u32,
    write_allocate: bool,
    invalidate_on_call: bool,
    max_states: usize,
}

impl CacheModel {
    fn from_profile(profile: &DataCacheProfile) -> Self {
        Self {
            sets: profile.sets(),
            ways: usize::try_from(profile.ways()).unwrap_or(usize::MAX),
            line_bytes: u64::from(profile.line_bytes()),
            replacement: profile.replacement(),
            miss_penalty: profile.miss_penalty(),
            write_allocate: profile.write_allocate(),
            invalidate_on_call: profile.invalidate_on_call(),
            max_states: profile.max_states(),
        }
    }

    fn geometry(&self) -> CacheGeometry {
        CacheGeometry {
            line_bytes: self.line_bytes,
            sets: self.sets,
            ways: self.ways,
        }
    }

    fn line_address(&self, line: u64) -> u64 {
        self.geometry().line_address(line)
    }

    fn cold_state(&self) -> CacheState {
        self.geometry().cold()
    }
}

struct AccessTrace {
    lines: Vec<CacheAccess>,
    memory_accesses: u32,
    resolved_memory_accesses: u32,
    unresolved_memory_accesses: u32,
    non_cacheable_memory_accesses: u32,
}

impl AccessTrace {
    fn new() -> Self {
        Self {
            lines: Vec::new(),
            memory_accesses: 0,
            resolved_memory_accesses: 0,
            unresolved_memory_accesses: 0,
            non_cacheable_memory_accesses: 0,
        }
    }

    fn add(&mut self, access: &crate::cfg::CfgMemoryAccess, geometry: CacheGeometry) {
        self.memory_accesses = self.memory_accesses.saturating_add(1);
        let Some(address) = access.address else {
            self.unresolved_memory_accesses = self.unresolved_memory_accesses.saturating_add(1);
            return;
        };
        self.resolved_memory_accesses = self.resolved_memory_accesses.saturating_add(1);
        if access.cacheable == Some(false) {
            self.non_cacheable_memory_accesses =
                self.non_cacheable_memory_accesses.saturating_add(1);
            return;
        }
        let width = u64::from(access.width.max(1));
        let first = geometry.line_of(address.get());
        let last = geometry.line_of(address.get().saturating_add(width.saturating_sub(1)));
        for line in first..=last {
            self.lines.push(CacheAccess {
                line,
                kind: access.kind.into(),
            });
        }
    }

    fn line_accesses(&self) -> u32 {
        u32::try_from(self.lines.len()).unwrap_or(u32::MAX)
    }
}

fn block_accesses(block: &crate::cfg::CfgBlock, geometry: CacheGeometry) -> AccessTrace {
    let mut trace = AccessTrace::new();
    for instruction in &block.instructions {
        for access in &instruction.memory_accesses {
            trace.add(access, geometry);
        }
    }
    trace
}

fn annotate_region_cacheability(program: &mut ProgramCfg, memory_regions: &[MemoryRegion]) {
    if memory_regions.is_empty() {
        return;
    }
    for function in &mut program.functions {
        for block in function.cfg.graph.node_weights_mut() {
            for instruction in &mut block.instructions {
                for access in &mut instruction.memory_accesses {
                    if let Some(address) = access.address {
                        access.cacheable =
                            (!is_address_cacheable(memory_regions, address.get(), access.width))
                                .then_some(false);
                    }
                }
            }
        }
    }
}

/// Runs data-cache analysis over every function in `program`.
///
/// The analysis mutates block cycle ranges by adding modeled miss penalties and
/// attaches per-block data-cache metadata. It returns program-level metadata.
#[must_use]
pub(crate) fn analyze_program(
    program: &mut ProgramCfg,
    profile: &DataCacheProfile,
    memory_regions: &[MemoryRegion],
) -> CfgDataCacheInfo {
    annotate_region_cacheability(program, memory_regions);
    let model = CacheModel::from_profile(profile);
    let abstract_mode = profile.analysis_mode() == CacheAnalysisMode::Abstract;
    let callee_summaries = abstract_mode.then(|| {
        cache_ai::build_dcache_callee_summaries(program, model.geometry(), model.write_allocate)
    });
    let mut info = build_program_dcache_info(profile, memory_regions, abstract_mode);
    let results = crate::parallel::map_slice_mut(&mut program.functions, |function| {
        if function.cfg.blocks_by_address.is_empty() {
            return None;
        }
        let result = if let Some(summaries) = callee_summaries.as_ref() {
            analyze_function_abstract_mode(&mut function.cfg, &model, summaries)
        } else {
            analyze_function(&mut function.cfg, &model)
        };
        Some((function.id.clone(), result))
    });
    let mut persistent_lines = BTreeSet::new();
    for (function_id, result) in results.into_iter().flatten() {
        accumulate_program_result(&mut info, &function_id, &result, &mut persistent_lines);
    }
    info.persistence.persistent_lines = u32::try_from(persistent_lines.len()).unwrap_or(u32::MAX);
    info
}

fn build_program_dcache_info(
    profile: &DataCacheProfile,
    memory_regions: &[MemoryRegion],
    abstract_mode: bool,
) -> CfgDataCacheInfo {
    let region_caveat = if memory_regions.is_empty() {
        "All resolved addresses are treated as cacheable; no board memory regions were configured."
            .to_owned()
    } else {
        "Non-cacheable and MMIO memory regions bypass the data cache without miss penalties or line evictions; unmapped resolved addresses default to cacheable."
            .to_owned()
    };
    let mut caveats = vec![
        if abstract_mode {
            "Data-cache analysis uses Ferdinand-Wilhelm Must/May/Persistence abstract interpretation starting from a cold cache at each function entry."
                .to_owned()
        } else {
            "Data-cache analysis assumes a cold cache at each function entry.".to_owned()
        },
        "Only statically resolved data addresses are modeled; unresolved stack, indexed and register-dependent accesses are counted but excluded from miss penalties and state propagation, so modeled hits remain optimistic."
            .to_owned(),
        "Base-register address recovery is bounded and not path-sensitive.".to_owned(),
        region_caveat,
    ];
    if abstract_mode {
        caveats.push(
            "Call-return edges apply per-function callee eviction summaries unless an unresolved access forces conservative full invalidation."
                .to_owned(),
        );
    } else {
        caveats.push(
            "Dirty-line writeback, store buffers, prefetch and inter-function data-cache state are not modeled."
                .to_owned(),
        );
    }
    caveats.push(
        "Miss penalties are added to the base block cost; configured fetch wait states are not replaced."
            .to_owned(),
    );
    CfgDataCacheInfo {
        model: if abstract_mode {
            format!("data-{}-abstract", profile.replacement_name())
        } else {
            format!("data-{}", profile.replacement_name())
        },
        size: profile.size(),
        line_bytes: profile.line_bytes(),
        ways: profile.ways(),
        sets: profile.sets(),
        miss_penalty: profile.miss_penalty(),
        write_allocate: profile.write_allocate(),
        entry_state: "cold-per-function".to_owned(),
        invalidate_on_call: profile.invalidate_on_call(),
        max_states: profile.max_states(),
        memory_accesses: 0,
        resolved_memory_accesses: 0,
        unresolved_memory_accesses: 0,
        non_cacheable_memory_accesses: 0,
        line_accesses: 0,
        functions_analyzed: 0,
        functions_fallback: 0,
        blocks_analyzed: 0,
        blocks_fallback: 0,
        persistence: CfgCachePersistenceInfo::new(
            if abstract_mode {
                "data-abstract-persistence"
            } else {
                "data-line-split-lru"
            },
            cache_persistence::caveats(true),
        ),
        caveats,
    }
}

fn accumulate_program_result(
    info: &mut CfgDataCacheInfo,
    function_id: &FunctionId,
    result: &FunctionResult,
    persistent_lines: &mut BTreeSet<u64>,
) {
    info.memory_accesses = info.memory_accesses.saturating_add(result.memory_accesses);
    info.resolved_memory_accesses = info
        .resolved_memory_accesses
        .saturating_add(result.resolved_memory_accesses);
    info.unresolved_memory_accesses = info
        .unresolved_memory_accesses
        .saturating_add(result.unresolved_memory_accesses);
    info.non_cacheable_memory_accesses = info
        .non_cacheable_memory_accesses
        .saturating_add(result.non_cacheable_memory_accesses);
    info.line_accesses = info.line_accesses.saturating_add(result.line_accesses);
    if result.fallback {
        info.functions_fallback = info.functions_fallback.saturating_add(1);
        info.blocks_fallback = info.blocks_fallback.saturating_add(result.blocks);
    } else {
        info.functions_analyzed = info.functions_analyzed.saturating_add(1);
        info.blocks_analyzed = info.blocks_analyzed.saturating_add(result.blocks);
    }
    info.persistence.loops_analyzed = info
        .persistence
        .loops_analyzed
        .saturating_add(result.persistence.loops_analyzed);
    info.persistence.loops_persistent = info
        .persistence
        .loops_persistent
        .saturating_add(result.persistence.loops_persistent);
    for region in &result.persistence.regions {
        persistent_lines.extend(region.lines.iter().copied());
        info.persistence
            .regions
            .push(cache_persistence::region_info(function_id, region));
    }
}

fn analyze_function_abstract_mode(
    cfg: &mut FunctionCfg,
    model: &CacheModel,
    callee_summaries: &BTreeMap<cfgtime_schema::FunctionId, CalleeEvictionSummary>,
) -> FunctionResult {
    let Some(_entry) = cfg.entry else {
        return FunctionResult::empty();
    };
    let nodes: Vec<NodeIndex> = cfg.blocks_by_address.values().copied().collect();
    let geometry = model.geometry();
    let traces: BTreeMap<NodeIndex, AccessTrace> = nodes
        .iter()
        .map(|node| (*node, block_accesses(&cfg.graph[*node], geometry)))
        .collect();
    let state_accesses: BTreeMap<NodeIndex, Vec<CacheAccess>> = traces
        .iter()
        .map(|(node, trace)| (*node, trace.lines.clone()))
        .collect();
    let (block_results, persistence) = cache_ai::analyze_function_abstract(
        cfg,
        &state_accesses,
        geometry,
        model.write_allocate,
        model.invalidate_on_call,
        true,
        model.replacement,
        callee_summaries,
    );
    let persistent_block_lines = cache_ai::persistent_block_lines(&persistence);
    let mut summary = FunctionResult::empty();
    for node in nodes {
        let Some(abs_res) = block_results.get(&node) else {
            continue;
        };
        let Some(trace) = traces.get(&node) else {
            continue;
        };
        let (access_counts, read_counts, write_counts) = line_counts(trace);
        let lines = access_counts
            .iter()
            .map(|(line, accesses)| {
                let (hits_min, hits_max) =
                    abs_res.hits_by_line.get(line).copied().unwrap_or((0, 0));
                let line_addr = model.line_address(*line);
                CfgBlockDataCacheLine {
                    line: Addr::new(line_addr),
                    accesses: *accesses,
                    reads: read_counts.get(line).copied().unwrap_or(0),
                    writes: write_counts.get(line).copied().unwrap_or(0),
                    classification: if hits_min == *accesses {
                        CfgCacheLineClass::AlwaysHit
                    } else if persistent_block_lines.contains(&(node, line_addr)) {
                        CfgCacheLineClass::FirstMiss
                    } else if hits_max == 0 {
                        CfgCacheLineClass::AlwaysMiss
                    } else {
                        CfgCacheLineClass::MayHit
                    },
                    hits_min,
                    hits_max,
                    misses_min: accesses.saturating_sub(hits_max),
                    misses_max: accesses.saturating_sub(hits_min),
                }
            })
            .collect();
        let line_accesses = trace.line_accesses();
        let block = &mut cfg.graph[node];
        block.data_cache = Some(CfgBlockDataCache {
            memory_accesses: trace.memory_accesses,
            resolved_memory_accesses: trace.resolved_memory_accesses,
            unresolved_memory_accesses: trace.unresolved_memory_accesses,
            non_cacheable_memory_accesses: trace.non_cacheable_memory_accesses,
            line_accesses,
            misses_min: abs_res.misses_min,
            misses_max: abs_res.misses_max,
            entry_states: 1,
            fallback: false,
            lines,
        });
        add_penalty(
            &mut block.cycles,
            abs_res.misses_min,
            abs_res.misses_max,
            model.miss_penalty,
        );
        summary.blocks = summary.blocks.saturating_add(1);
        summary.memory_accesses = summary
            .memory_accesses
            .saturating_add(trace.memory_accesses);
        summary.resolved_memory_accesses = summary
            .resolved_memory_accesses
            .saturating_add(trace.resolved_memory_accesses);
        summary.unresolved_memory_accesses = summary
            .unresolved_memory_accesses
            .saturating_add(trace.unresolved_memory_accesses);
        summary.non_cacheable_memory_accesses = summary
            .non_cacheable_memory_accesses
            .saturating_add(trace.non_cacheable_memory_accesses);
        summary.line_accesses = summary.line_accesses.saturating_add(line_accesses);
    }
    summary.persistence = persistence;
    summary
}

struct FunctionResult {
    fallback: bool,
    blocks: u32,
    memory_accesses: u32,
    resolved_memory_accesses: u32,
    unresolved_memory_accesses: u32,
    non_cacheable_memory_accesses: u32,
    line_accesses: u32,
    persistence: cache_persistence::PersistenceAnalysis,
}

impl FunctionResult {
    fn empty() -> Self {
        Self {
            fallback: false,
            blocks: 0,
            memory_accesses: 0,
            resolved_memory_accesses: 0,
            unresolved_memory_accesses: 0,
            non_cacheable_memory_accesses: 0,
            line_accesses: 0,
            persistence: cache_persistence::PersistenceAnalysis::default(),
        }
    }
}

#[allow(clippy::too_many_lines)]
fn analyze_function(cfg: &mut FunctionCfg, model: &CacheModel) -> FunctionResult {
    let Some(entry) = cfg.entry else {
        return FunctionResult::empty();
    };
    let nodes: Vec<NodeIndex> = cfg.blocks_by_address.values().copied().collect();
    let geometry = model.geometry();
    let traces: BTreeMap<NodeIndex, AccessTrace> = nodes
        .iter()
        .map(|node| (*node, block_accesses(&cfg.graph[*node], geometry)))
        .collect();
    let mut entry_states: BTreeMap<NodeIndex, BTreeSet<CacheState>> = BTreeMap::new();
    let mut results: BTreeMap<NodeIndex, Vec<CacheSimulation>> = BTreeMap::new();
    let mut processed: BTreeSet<(NodeIndex, CacheState)> = BTreeSet::new();
    let mut queue: VecDeque<(NodeIndex, CacheState)> = VecDeque::new();
    let cold = model.cold_state();
    entry_states.entry(entry).or_default().insert(cold.clone());
    queue.push_back((entry, cold));

    while let Some((node, state)) = queue.pop_front() {
        if !processed.insert((node, state.clone())) {
            continue;
        }
        let trace = traces.get(&node).expect("trace for CFG node");
        let result = simulate(&trace.lines, &state, geometry, model.write_allocate);
        results.entry(node).or_default().push(result.clone());
        for edge in cfg.graph.edges_directed(node, Direction::Outgoing) {
            let target = edge.target();
            let next = if edge.weight().kind == CfgEdgeKind::CallReturn && model.invalidate_on_call
            {
                model.cold_state()
            } else {
                result.state.clone()
            };
            let target_states = entry_states.entry(target).or_default();
            if target_states.len() >= model.max_states && !target_states.contains(&next) {
                return fallback_function(cfg, &traces, model);
            }
            if target_states.insert(next.clone()) {
                queue.push_back((target, next));
            }
        }
    }

    let mut summary = FunctionResult::empty();
    for node in nodes {
        let Some(node_results) = results.get(&node) else {
            continue;
        };
        let Some(trace) = traces.get(&node) else {
            continue;
        };
        let misses_min = node_results
            .iter()
            .map(|result| result.misses)
            .min()
            .unwrap_or(0);
        let misses_max = node_results
            .iter()
            .map(|result| result.misses)
            .max()
            .unwrap_or(0);
        let (access_counts, read_counts, write_counts) = line_counts(trace);
        let lines = line_metadata(
            node_results,
            &access_counts,
            &read_counts,
            &write_counts,
            model,
            false,
        );
        let line_accesses = trace.line_accesses();
        let block = &mut cfg.graph[node];
        block.data_cache = Some(CfgBlockDataCache {
            memory_accesses: trace.memory_accesses,
            resolved_memory_accesses: trace.resolved_memory_accesses,
            unresolved_memory_accesses: trace.unresolved_memory_accesses,
            non_cacheable_memory_accesses: trace.non_cacheable_memory_accesses,
            line_accesses,
            misses_min,
            misses_max,
            entry_states: u32::try_from(node_results.len()).unwrap_or(u32::MAX),
            fallback: false,
            lines,
        });
        add_penalty(
            &mut block.cycles,
            misses_min,
            misses_max,
            model.miss_penalty,
        );
        summary.blocks = summary.blocks.saturating_add(1);
        summary.memory_accesses = summary
            .memory_accesses
            .saturating_add(trace.memory_accesses);
        summary.resolved_memory_accesses = summary
            .resolved_memory_accesses
            .saturating_add(trace.resolved_memory_accesses);
        summary.unresolved_memory_accesses = summary
            .unresolved_memory_accesses
            .saturating_add(trace.unresolved_memory_accesses);
        summary.non_cacheable_memory_accesses = summary
            .non_cacheable_memory_accesses
            .saturating_add(trace.non_cacheable_memory_accesses);
        summary.line_accesses = summary.line_accesses.saturating_add(line_accesses);
    }
    let state_accesses: BTreeMap<NodeIndex, Vec<CacheAccess>> = traces
        .iter()
        .map(|(node, trace)| (*node, trace.lines.clone()))
        .collect();
    summary.persistence = cache_persistence::data_from_states(
        cfg,
        &entry_states,
        &state_accesses,
        geometry,
        model.write_allocate,
        model.max_states,
    );
    summary
}

fn line_counts(
    trace: &AccessTrace,
) -> (BTreeMap<u64, u32>, BTreeMap<u64, u32>, BTreeMap<u64, u32>) {
    let mut accesses = BTreeMap::new();
    let mut reads = BTreeMap::new();
    let mut writes = BTreeMap::new();
    for access in &trace.lines {
        *accesses.entry(access.line).or_insert(0) += 1;
        match access.kind {
            CacheAccessKind::Read => {
                *reads.entry(access.line).or_insert(0) += 1;
            }
            CacheAccessKind::Write => {
                *writes.entry(access.line).or_insert(0) += 1;
            }
            CacheAccessKind::ReadWrite => {
                *reads.entry(access.line).or_insert(0) += 1;
                *writes.entry(access.line).or_insert(0) += 1;
            }
            CacheAccessKind::Fetch => {}
        }
    }
    (accesses, reads, writes)
}

fn line_metadata(
    results: &[CacheSimulation],
    access_counts: &BTreeMap<u64, u32>,
    read_counts: &BTreeMap<u64, u32>,
    write_counts: &BTreeMap<u64, u32>,
    model: &CacheModel,
    fallback: bool,
) -> Vec<CfgBlockDataCacheLine> {
    if fallback {
        return access_counts
            .iter()
            .map(|(line, accesses)| CfgBlockDataCacheLine {
                line: Addr::new(model.line_address(*line)),
                accesses: *accesses,
                reads: read_counts.get(line).copied().unwrap_or(0),
                writes: write_counts.get(line).copied().unwrap_or(0),
                classification: CfgCacheLineClass::AlwaysMiss,
                hits_min: 0,
                hits_max: 0,
                misses_min: *accesses,
                misses_max: *accesses,
            })
            .collect();
    }
    let mut hits: BTreeMap<u64, (u32, u32)> = BTreeMap::new();
    for result in results {
        for line in access_counts.keys() {
            let value = result.hits_by_line.get(line).copied().unwrap_or(0);
            let entry = hits.entry(*line).or_insert((u32::MAX, 0));
            entry.0 = entry.0.min(value);
            entry.1 = entry.1.max(value);
        }
    }
    access_counts
        .iter()
        .map(|(line, accesses)| {
            let (hits_min, hits_max) = hits.get(line).copied().unwrap_or((0, 0));
            CfgBlockDataCacheLine {
                line: Addr::new(model.line_address(*line)),
                accesses: *accesses,
                reads: read_counts.get(line).copied().unwrap_or(0),
                writes: write_counts.get(line).copied().unwrap_or(0),
                classification: if hits_min == *accesses {
                    CfgCacheLineClass::AlwaysHit
                } else if hits_max == 0 {
                    CfgCacheLineClass::AlwaysMiss
                } else {
                    CfgCacheLineClass::MayHit
                },
                hits_min,
                hits_max,
                misses_min: accesses.saturating_sub(hits_max),
                misses_max: accesses.saturating_sub(hits_min),
            }
        })
        .collect()
}

fn fallback_function(
    cfg: &mut FunctionCfg,
    traces: &BTreeMap<NodeIndex, AccessTrace>,
    model: &CacheModel,
) -> FunctionResult {
    let reachable_ids: BTreeSet<_> = crate::cfg_graph::analyze(cfg)
        .reachable
        .into_iter()
        .collect();
    let reachable: Vec<NodeIndex> = cfg
        .blocks_by_address
        .values()
        .copied()
        .filter(|node| reachable_ids.contains(&cfg.graph[*node].id))
        .collect();
    let mut summary = FunctionResult {
        fallback: true,
        ..FunctionResult::empty()
    };
    for node in reachable {
        let Some(trace) = traces.get(&node) else {
            continue;
        };
        let (access_counts, read_counts, write_counts) = line_counts(trace);
        let lines = line_metadata(
            &[],
            &access_counts,
            &read_counts,
            &write_counts,
            model,
            true,
        );
        let line_accesses = trace.line_accesses();
        let block = &mut cfg.graph[node];
        block.data_cache = Some(CfgBlockDataCache {
            memory_accesses: trace.memory_accesses,
            resolved_memory_accesses: trace.resolved_memory_accesses,
            unresolved_memory_accesses: trace.unresolved_memory_accesses,
            non_cacheable_memory_accesses: trace.non_cacheable_memory_accesses,
            line_accesses,
            misses_min: line_accesses,
            misses_max: line_accesses,
            entry_states: 0,
            fallback: true,
            lines,
        });
        add_penalty(
            &mut block.cycles,
            line_accesses,
            line_accesses,
            model.miss_penalty,
        );
        summary.blocks = summary.blocks.saturating_add(1);
        summary.memory_accesses = summary
            .memory_accesses
            .saturating_add(trace.memory_accesses);
        summary.resolved_memory_accesses = summary
            .resolved_memory_accesses
            .saturating_add(trace.resolved_memory_accesses);
        summary.unresolved_memory_accesses = summary
            .unresolved_memory_accesses
            .saturating_add(trace.unresolved_memory_accesses);
        summary.non_cacheable_memory_accesses = summary
            .non_cacheable_memory_accesses
            .saturating_add(trace.non_cacheable_memory_accesses);
        summary.line_accesses = summary.line_accesses.saturating_add(line_accesses);
    }
    summary
}

#[allow(clippy::cast_precision_loss)]
fn add_penalty(
    cycles: &mut Option<CostRange>,
    misses_min: u32,
    misses_max: u32,
    miss_penalty: u32,
) {
    let Some(cycles) = cycles else {
        return;
    };
    cycles.min += f64::from(misses_min.saturating_mul(miss_penalty));
    cycles.max += f64::from(misses_max.saturating_mul(miss_penalty));
}

#[cfg(test)]
mod tests {
    use super::{CacheModel, analyze_function};
    use crate::board_profile::BoardProfile;
    use crate::cfg::{
        CfgBlockDraft, CfgEdgeDraft, CfgEdgeKind, CfgInstruction, CfgMemoryAccess,
        CfgMemoryAccessKind, CfgMemoryResolution, CfgTerminator, FunctionCfg,
    };
    use cfgtime_schema::{Addr, CostRange};

    fn model(write_allocate: bool) -> CacheModel {
        let profile = BoardProfile::parse_toml(&format!(
            r#"
schema_version = 2
id = "board:dcache-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[data_cache]
size = 64
line_bytes = 32
ways = 2
miss_penalty = 10
write_allocate = {write_allocate}
max_states = 16
"#
        ))
        .expect("valid data-cache profile");
        CacheModel::from_profile(profile.data_cache().expect("data-cache profile"))
    }

    fn access(kind: CfgMemoryAccessKind, address: Option<u64>) -> CfgMemoryAccess {
        CfgMemoryAccess {
            kind,
            address: address.map(Addr::new),
            width: 4,
            resolution: if address.is_some() {
                CfgMemoryResolution::Direct
            } else {
                CfgMemoryResolution::Unresolved
            },
            base: None,
            index: None,
            disp: 0,
            cacheable: None,
        }
    }

    fn instruction(address: u64, accesses: Vec<CfgMemoryAccess>) -> CfgInstruction {
        CfgInstruction {
            address,
            size: 2,
            bytes: vec![0; 2],
            mnemonic: "ldr".to_owned(),
            operands: String::new(),
            text: "ldr".to_owned(),
            is_call: false,
            is_jump: false,
            is_return: false,
            is_conditional: false,
            direct_target: None,
            indirect: None,
            memory_accesses: accesses,
            cycles: Some(CostRange::exact(1.0)),
            source: None,
        }
    }

    fn loop_cfg(accesses: Vec<CfgMemoryAccess>) -> FunctionCfg {
        FunctionCfg::build(
            vec![CfgBlockDraft {
                address: 0x1000,
                size: 2,
                instructions: vec![instruction(0x1000, accesses)],
                calls: Vec::new(),
                cycles: Some(CostRange::exact(1.0)),
                terminator: CfgTerminator::Jump,
            }],
            vec![CfgEdgeDraft {
                from: 0x1000,
                to: 0x1000,
                kind: CfgEdgeKind::Jump,
                site: 0x1000,
                conditional: false,
            }],
            Some(0x1000),
        )
    }

    #[test]
    fn classifies_cold_and_warm_loop_accesses() {
        let model = model(true);
        let mut cfg = loop_cfg(vec![access(CfgMemoryAccessKind::Read, Some(0x1000))]);
        let result = analyze_function(&mut cfg, &model);
        assert!(!result.fallback);
        let block = cfg
            .blocks_by_address
            .values()
            .map(|node| &cfg.graph[*node])
            .next()
            .expect("block");
        let cache = block.data_cache.as_ref().expect("data-cache result");
        assert_eq!(cache.memory_accesses, 1);
        assert_eq!(cache.resolved_memory_accesses, 1);
        assert_eq!(cache.unresolved_memory_accesses, 0);
        assert_eq!(cache.entry_states, 2);
        assert_eq!(cache.misses_min, 0);
        assert_eq!(cache.misses_max, 1);
        assert_eq!(
            cache.lines[0].classification,
            crate::cfg::CfgCacheLineClass::MayHit
        );
        let cycles = block.cycles.expect("block cycles");
        assert_eq!(cycles.min, 1.0);
        assert_eq!(cycles.max, 11.0);
    }

    #[test]
    fn write_miss_allocation_changes_later_read_cost() {
        let mut allocating = loop_cfg(vec![
            access(CfgMemoryAccessKind::Write, Some(0x1000)),
            access(CfgMemoryAccessKind::Read, Some(0x1000)),
        ]);
        let result = analyze_function(&mut allocating, &model(true));
        assert!(!result.fallback);
        let block = allocating
            .blocks_by_address
            .values()
            .map(|node| &allocating.graph[*node])
            .next()
            .expect("block");
        assert_eq!(block.data_cache.as_ref().expect("cache").misses_max, 1);
        assert_eq!(block.data_cache.as_ref().expect("cache").lines[0].reads, 1);
        assert_eq!(block.data_cache.as_ref().expect("cache").lines[0].writes, 1);

        let mut non_allocating = loop_cfg(vec![
            access(CfgMemoryAccessKind::Write, Some(0x1000)),
            access(CfgMemoryAccessKind::Read, Some(0x1000)),
        ]);
        analyze_function(&mut non_allocating, &model(false));
        let block = non_allocating
            .blocks_by_address
            .values()
            .map(|node| &non_allocating.graph[*node])
            .next()
            .expect("block");
        assert_eq!(block.data_cache.as_ref().expect("cache").misses_max, 2);
    }

    #[test]
    fn reports_unresolved_accesses_without_penalizing_them() {
        let mut cfg = loop_cfg(vec![access(CfgMemoryAccessKind::Read, None)]);
        let result = analyze_function(&mut cfg, &model(true));
        assert!(!result.fallback);
        let block = cfg
            .blocks_by_address
            .values()
            .map(|node| &cfg.graph[*node])
            .next()
            .expect("block");
        let cache = block.data_cache.as_ref().expect("cache");
        assert_eq!(cache.memory_accesses, 1);
        assert_eq!(cache.resolved_memory_accesses, 0);
        assert_eq!(cache.unresolved_memory_accesses, 1);
        assert_eq!(cache.misses_max, 0);
        assert_eq!(block.cycles.expect("cycles").max, 1.0);
    }

    #[test]
    fn non_cacheable_mmio_accesses_bypass_dcache_without_evictions() {
        let profile = BoardProfile::parse_toml(
            r#"
schema_version = 2
id = "board:pma-dcache"
arch = "riscv64"
cpu = "riscv64-bounded"

[[memory]]
name = "ram"
start = 0x20000000
size = 0x10000
kind = "ram"

[[memory]]
name = "mmio"
start = 0x40000000
size = 0x1000
mmio = true

[data_cache]
size = 32
line_bytes = 32
ways = 1
miss_penalty = 10
max_states = 16
"#,
        )
        .expect("valid PMA D-cache profile");
        let mut program = crate::cfg::ProgramCfg::new(vec![crate::cfg::CfgFunction {
            id: cfgtime_schema::FunctionId::new("fn:test"),
            primary_name: "test".to_owned(),
            demangled_name: None,
            symbols: vec!["test".to_owned()],
            language: cfgtime_schema::Language::Rust,
            kind: cfgtime_schema::FunctionKind::Normal,
            address: 0x1000,
            size: 2,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg: loop_cfg(vec![
                access(CfgMemoryAccessKind::Read, Some(0x2000_0000)),
                access(CfgMemoryAccessKind::Read, Some(0x4000_0000)),
            ]),
            wcet: None,
        }]);
        let info = super::analyze_program(
            &mut program,
            profile.data_cache().expect("dcache"),
            profile.data_memory_regions(),
        );
        assert_eq!(info.memory_accesses, 2);
        assert_eq!(info.resolved_memory_accesses, 2);
        assert_eq!(info.non_cacheable_memory_accesses, 1);
        assert_eq!(info.line_accesses, 1);
        let cfg = &program.functions[0].cfg;
        let block = &cfg.graph[cfg.entry.expect("entry")];
        let bdc = block.data_cache.as_ref().expect("block dcache");
        assert_eq!(bdc.non_cacheable_memory_accesses, 1);
        assert_eq!(bdc.misses_min, 0);
        assert_eq!(bdc.misses_max, 1);
        // MMIO access is tagged cacheable = Some(false) and never evicts RAM line on loop backedge.
        assert_eq!(block.instructions[0].memory_accesses[0].cacheable, None);
        assert_eq!(
            block.instructions[0].memory_accesses[1].cacheable,
            Some(false)
        );
    }
}
