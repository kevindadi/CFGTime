//! Cache-Related Preemption Delay (CRPD) analysis using ECB/UCB set intersection.
//!
//! For every execution root in `ProgramCfg`, this pass derives:
//! - Evicting Cache Blocks (`ECB`): distinct cache lines touched across the
//!   root's transitive call graph (`I-Cache` and cacheable `D-Cache`).
//! - Useful Cache Blocks (`UCB`): cache lines that are reused within the root
//!   (classified `always-hit`/`may-hit`, marked persistent in loop analysis,
//!   or accessed multiple times across reachable blocks), capped per cache set
//!   at the set associativity.
//!
//! Pairwise preemption refill cost (`max_recovery_cost_cycles`) maximizes
//! `I-Cache` + `D-Cache` set-intersection refill delay over all ordered
//! `(preempted, preempting)` root pairs, feeding `PrioritizedTPN`'s
//! `--recovery-cost` preemption overhead parameter.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cfgtime_schema::{FunctionId, FunctionKind};

use crate::cache_state::{CacheGeometry, data_accesses, instruction_accesses};
use crate::cfg::{CfgCacheLineClass, CfgCrpdInfo, CfgCrpdRootInfo, CfgFunction, ProgramCfg};

struct CacheModelParams {
    geometry: CacheGeometry,
    miss_penalty: u64,
}

#[derive(Default)]
struct RootFootprint {
    icache_ecb_sets: BTreeMap<u64, BTreeSet<u64>>,
    icache_ucb_sets: BTreeMap<u64, BTreeSet<u64>>,
    dcache_ecb_sets: BTreeMap<u64, BTreeSet<u64>>,
    dcache_ucb_sets: BTreeMap<u64, BTreeSet<u64>>,
    dcache_unresolved_accesses: u32,
}

impl RootFootprint {
    fn icache_ecb_count(&self) -> u32 {
        let total: usize = self.icache_ecb_sets.values().map(BTreeSet::len).sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    fn icache_ucb_count(&self, ways: usize) -> u32 {
        let total: usize = self
            .icache_ucb_sets
            .values()
            .map(|set| set.len().min(ways))
            .sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    fn dcache_ecb_count(&self) -> u32 {
        let total: usize = self.dcache_ecb_sets.values().map(BTreeSet::len).sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    fn dcache_ucb_count(&self, ways: usize) -> u32 {
        let total: usize = self
            .dcache_ucb_sets
            .values()
            .map(|set| set.len().min(ways))
            .sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }
}

/// Computes per-root `ECB`/`UCB` cache footprints and maximum pairwise `CRPD`
/// recovery cost in CPU cycles.
///
/// Returns `None` when neither an `I-Cache` nor a `D-Cache` model is active.
#[must_use]
pub(crate) fn analyze_program(program: &ProgramCfg) -> Option<CfgCrpdInfo> {
    let ic_params = program.cache.as_ref().map(|ic| CacheModelParams {
        geometry: CacheGeometry {
            line_bytes: u64::from(ic.line_bytes.max(1)),
            sets: ic.sets.max(1),
            ways: usize::try_from(ic.ways).unwrap_or(usize::MAX).max(1),
        },
        miss_penalty: u64::from(ic.miss_penalty),
    });
    let dc_params = program.data_cache.as_ref().map(|dc| CacheModelParams {
        geometry: CacheGeometry {
            line_bytes: u64::from(dc.line_bytes.max(1)),
            sets: dc.sets.max(1),
            ways: usize::try_from(dc.ways).unwrap_or(usize::MAX).max(1),
        },
        miss_penalty: u64::from(dc.miss_penalty),
    });

    if ic_params.is_none() && dc_params.is_none() {
        return None;
    }

    let functions: BTreeMap<&FunctionId, &CfgFunction> = program
        .functions
        .iter()
        .map(|function| (&function.id, function))
        .collect();
    let call_graph = build_call_graph(program);
    let root_targets = collect_root_targets(program);
    let ic_persistence = build_persistence_index(
        program
            .cache
            .as_ref()
            .map(|cache| cache.persistence.regions.as_slice()),
        ic_params.as_ref().map(|params| params.geometry),
    );
    let dc_persistence = build_persistence_index(
        program
            .data_cache
            .as_ref()
            .map(|cache| cache.persistence.regions.as_slice()),
        dc_params.as_ref().map(|params| params.geometry),
    );

    let (footprints, root_infos) = collect_all_root_infos(
        root_targets,
        &functions,
        &call_graph,
        ic_params.as_ref(),
        dc_params.as_ref(),
        &ic_persistence,
        &dc_persistence,
    );

    let max_recovery_cost_cycles =
        compute_max_pairwise_crpd(&footprints, ic_params.as_ref(), dc_params.as_ref());

    let mut caveats = vec![
        "Pairwise preemption recovery cost uses set-level UCB-vs-ECB intersection bounds across execution roots."
            .to_owned(),
        "Dirty-line writeback eviction penalties are not modeled separately from line-refill miss penalties."
            .to_owned(),
    ];
    if footprints
        .iter()
        .any(|footprint| footprint.dcache_unresolved_accesses > 0)
    {
        caveats.push(
            "When a preempting root has unresolved D-Cache accesses, its eviction footprint conservatively saturates every D-Cache set."
                .to_owned(),
        );
    }

    Some(CfgCrpdInfo {
        model: "ecb-ucb-set-intersection".to_owned(),
        icache_enabled: ic_params.is_some(),
        dcache_enabled: dc_params.is_some(),
        max_recovery_cost_cycles,
        roots: root_infos,
        caveats,
    })
}

fn collect_all_root_infos(
    root_targets: Vec<(FunctionId, String)>,
    functions: &BTreeMap<&FunctionId, &CfgFunction>,
    call_graph: &BTreeMap<FunctionId, BTreeSet<FunctionId>>,
    ic_params: Option<&CacheModelParams>,
    dc_params: Option<&CacheModelParams>,
    ic_persistence: &BTreeMap<FunctionId, BTreeSet<u64>>,
    dc_persistence: &BTreeMap<FunctionId, BTreeSet<u64>>,
) -> (Vec<RootFootprint>, Vec<CfgCrpdRootInfo>) {
    let mut footprints = Vec::with_capacity(root_targets.len());
    let mut root_infos = Vec::with_capacity(root_targets.len());

    for (root_id, root_name) in root_targets {
        let reachable = reachable_functions(&root_id, call_graph);
        let footprint = collect_root_footprint(
            &reachable,
            functions,
            ic_params,
            dc_params,
            ic_persistence,
            dc_persistence,
        );

        let icache_ucb_lines =
            ic_params.map_or(0, |params| footprint.icache_ucb_count(params.geometry.ways));
        let dcache_ucb_lines =
            dc_params.map_or(0, |params| footprint.dcache_ucb_count(params.geometry.ways));
        let icache_self_cycles = ic_params.map_or(0, |params| {
            u64::from(icache_ucb_lines).saturating_mul(params.miss_penalty)
        });
        let dcache_self_cycles = dc_params.map_or(0, |params| {
            u64::from(dcache_ucb_lines).saturating_mul(params.miss_penalty)
        });

        root_infos.push(CfgCrpdRootInfo {
            root_function: root_id,
            name: root_name,
            icache_ecb_lines: footprint.icache_ecb_count(),
            icache_ucb_lines,
            dcache_ecb_lines: footprint.dcache_ecb_count(),
            dcache_ucb_lines,
            dcache_unresolved_accesses: footprint.dcache_unresolved_accesses,
            max_self_ucb_refill_cycles: icache_self_cycles.saturating_add(dcache_self_cycles),
        });
        footprints.push(footprint);
    }

    (footprints, root_infos)
}

fn build_call_graph(program: &ProgramCfg) -> BTreeMap<FunctionId, BTreeSet<FunctionId>> {
    let mut graph: BTreeMap<FunctionId, BTreeSet<FunctionId>> = BTreeMap::new();
    for call in &program.calls {
        if let Some(callee) = &call.callee {
            graph
                .entry(call.caller.clone())
                .or_default()
                .insert(callee.clone());
        }
        for candidate in &call.candidates {
            graph
                .entry(call.caller.clone())
                .or_default()
                .insert(candidate.clone());
        }
    }
    graph
}

fn collect_root_targets(program: &ProgramCfg) -> Vec<(FunctionId, String)> {
    let mut seen = BTreeSet::new();
    let mut targets = Vec::new();
    if !program.roots.is_empty() {
        for root in &program.roots {
            if seen.insert(root.function.clone()) {
                let name = root.name.clone().unwrap_or_else(|| {
                    program
                        .functions
                        .iter()
                        .find(|function| function.id == root.function)
                        .map_or_else(
                            || root.function.as_str().to_owned(),
                            |function| function.primary_name.clone(),
                        )
                });
                targets.push((root.function.clone(), name));
            }
        }
        return targets;
    }

    for function in &program.functions {
        if function.kind != FunctionKind::External
            && !function.cfg.blocks_by_address.is_empty()
            && seen.insert(function.id.clone())
        {
            targets.push((function.id.clone(), function.primary_name.clone()));
        }
    }
    targets
}

fn build_persistence_index(
    regions: Option<&[crate::cfg::CfgCachePersistenceRegion]>,
    geometry: Option<CacheGeometry>,
) -> BTreeMap<FunctionId, BTreeSet<u64>> {
    let mut index: BTreeMap<FunctionId, BTreeSet<u64>> = BTreeMap::new();
    let (Some(regions), Some(geometry)) = (regions, geometry) else {
        return index;
    };
    for region in regions {
        let entry = index.entry(region.function.clone()).or_default();
        for addr in &region.lines {
            entry.insert(geometry.line_of(addr.get()));
        }
    }
    index
}

fn reachable_functions(
    root: &FunctionId,
    call_graph: &BTreeMap<FunctionId, BTreeSet<FunctionId>>,
) -> BTreeSet<FunctionId> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root.clone());
    queue.push_back(root.clone());
    while let Some(current) = queue.pop_front() {
        if let Some(callees) = call_graph.get(&current) {
            for callee in callees {
                if visited.insert(callee.clone()) {
                    queue.push_back(callee.clone());
                }
            }
        }
    }
    visited
}

fn collect_root_footprint(
    reachable: &BTreeSet<FunctionId>,
    functions: &BTreeMap<&FunctionId, &CfgFunction>,
    ic_params: Option<&CacheModelParams>,
    dc_params: Option<&CacheModelParams>,
    ic_persistence: &BTreeMap<FunctionId, BTreeSet<u64>>,
    dc_persistence: &BTreeMap<FunctionId, BTreeSet<u64>>,
) -> RootFootprint {
    let mut footprint = RootFootprint::default();
    let mut ic_access_counts: BTreeMap<u64, u32> = BTreeMap::new();
    let mut ic_reused_lines: BTreeSet<u64> = BTreeSet::new();
    let mut dc_access_counts: BTreeMap<u64, u32> = BTreeMap::new();
    let mut dc_reused_lines: BTreeSet<u64> = BTreeSet::new();

    for function_id in reachable {
        if let Some(lines) = ic_persistence.get(function_id) {
            ic_reused_lines.extend(lines.iter().copied());
        }
        if let Some(lines) = dc_persistence.get(function_id) {
            dc_reused_lines.extend(lines.iter().copied());
        }
        let Some(function) = functions.get(function_id) else {
            continue;
        };
        for block in function.cfg.graph.node_weights() {
            if let Some(ic) = ic_params {
                for access in instruction_accesses(block, ic.geometry) {
                    let set = access.line % ic.geometry.sets;
                    footprint
                        .icache_ecb_sets
                        .entry(set)
                        .or_default()
                        .insert(access.line);
                    *ic_access_counts.entry(access.line).or_insert(0) += 1;
                }
                if let Some(block_ic) = &block.cache {
                    for line in &block_ic.lines {
                        if matches!(
                            line.classification,
                            CfgCacheLineClass::AlwaysHit | CfgCacheLineClass::MayHit
                        ) {
                            ic_reused_lines.insert(ic.geometry.line_of(line.line.get()));
                        }
                    }
                }
            }

            if let Some(dc) = dc_params {
                for access in data_accesses(block, dc.geometry) {
                    let set = access.line % dc.geometry.sets;
                    footprint
                        .dcache_ecb_sets
                        .entry(set)
                        .or_default()
                        .insert(access.line);
                    *dc_access_counts.entry(access.line).or_insert(0) += 1;
                }
                if let Some(block_dc) = &block.data_cache {
                    footprint.dcache_unresolved_accesses = footprint
                        .dcache_unresolved_accesses
                        .saturating_add(block_dc.unresolved_memory_accesses);
                    for line in &block_dc.lines {
                        if matches!(
                            line.classification,
                            CfgCacheLineClass::AlwaysHit | CfgCacheLineClass::MayHit
                        ) {
                            dc_reused_lines.insert(dc.geometry.line_of(line.line.get()));
                        }
                    }
                }
            }
        }
    }

    if let Some(ic) = ic_params {
        for (line, count) in ic_access_counts {
            if count >= 2 || ic_reused_lines.contains(&line) {
                footprint
                    .icache_ucb_sets
                    .entry(line % ic.geometry.sets)
                    .or_default()
                    .insert(line);
            }
        }
        for line in ic_reused_lines {
            footprint
                .icache_ucb_sets
                .entry(line % ic.geometry.sets)
                .or_default()
                .insert(line);
        }
    }

    if let Some(dc) = dc_params {
        for (line, count) in dc_access_counts {
            if count >= 2 || dc_reused_lines.contains(&line) {
                footprint
                    .dcache_ucb_sets
                    .entry(line % dc.geometry.sets)
                    .or_default()
                    .insert(line);
            }
        }
        for line in dc_reused_lines {
            footprint
                .dcache_ucb_sets
                .entry(line % dc.geometry.sets)
                .or_default()
                .insert(line);
        }
    }

    footprint
}

fn compute_max_pairwise_crpd(
    footprints: &[RootFootprint],
    ic_params: Option<&CacheModelParams>,
    dc_params: Option<&CacheModelParams>,
) -> u64 {
    if footprints.len() < 2 {
        return 0;
    }
    let mut worst = 0_u64;
    for (i, preempted) in footprints.iter().enumerate() {
        for (j, preempting) in footprints.iter().enumerate() {
            if i == j {
                continue;
            }
            let ic_cost = ic_params.map_or(0, |params| {
                pairwise_set_intersection_cycles(
                    &preempted.icache_ucb_sets,
                    &preempting.icache_ecb_sets,
                    params.geometry.ways,
                    params.miss_penalty,
                    false,
                )
            });
            let dc_cost = dc_params.map_or(0, |params| {
                pairwise_set_intersection_cycles(
                    &preempted.dcache_ucb_sets,
                    &preempting.dcache_ecb_sets,
                    params.geometry.ways,
                    params.miss_penalty,
                    preempting.dcache_unresolved_accesses > 0,
                )
            });
            worst = worst.max(ic_cost.saturating_add(dc_cost));
        }
    }
    worst
}

fn pairwise_set_intersection_cycles(
    ucb_sets: &BTreeMap<u64, BTreeSet<u64>>,
    ecb_sets: &BTreeMap<u64, BTreeSet<u64>>,
    ways: usize,
    miss_penalty: u64,
    preemptor_saturates_sets: bool,
) -> u64 {
    let mut evicted_ucbs = 0_u64;
    for (set, ucbs) in ucb_sets {
        let ucb_count = ucbs.len().min(ways);
        let ecb_count = if preemptor_saturates_sets {
            ways
        } else {
            ecb_sets.get(set).map_or(0, |ecbs| ecbs.len().min(ways))
        };
        let evicted_in_set = u64::try_from(ucb_count.min(ecb_count)).unwrap_or(u64::MAX);
        evicted_ucbs = evicted_ucbs.saturating_add(evicted_in_set);
    }
    evicted_ucbs.saturating_mul(miss_penalty)
}

#[cfg(test)]
mod tests {
    use cfgtime_schema::{Addr, Confidence, CostRange, FunctionId, FunctionKind, Language};

    use super::analyze_program;
    use crate::board_profile::BoardProfile;
    use crate::cfg::{
        CfgBlockDraft, CfgEdgeDraft, CfgEdgeKind, CfgInstruction, CfgMemoryAccess,
        CfgMemoryAccessKind, CfgMemoryResolution, CfgRoot, CfgRootKind, CfgTerminator, FunctionCfg,
        ProgramCfg,
    };

    fn make_fn(
        id: &str,
        name: &str,
        code_addr: u64,
        data_addr: Option<u64>,
        loop_self: bool,
    ) -> crate::cfg::CfgFunction {
        let mem = data_addr.map(|addr| CfgMemoryAccess {
            kind: CfgMemoryAccessKind::Read,
            address: Some(Addr::new(addr)),
            width: 4,
            resolution: CfgMemoryResolution::Direct,
            base: None,
            index: None,
            disp: 0,
            cacheable: None,
        });
        let insn = CfgInstruction {
            address: code_addr,
            size: 4,
            bytes: vec![0; 4],
            mnemonic: "lw".to_owned(),
            operands: String::new(),
            text: "lw".to_owned(),
            is_call: false,
            is_jump: loop_self,
            is_return: !loop_self,
            is_conditional: false,
            direct_target: None,
            indirect: None,
            memory_accesses: mem.into_iter().collect(),
            cycles: Some(CostRange::exact(1.0)),
            source: None,
        };
        let block = CfgBlockDraft {
            address: code_addr,
            size: 4,
            instructions: vec![insn],
            calls: Vec::new(),
            cycles: Some(CostRange::exact(1.0)),
            terminator: if loop_self {
                CfgTerminator::Jump
            } else {
                CfgTerminator::Return
            },
        };
        let edges = if loop_self {
            vec![CfgEdgeDraft {
                from: code_addr,
                to: code_addr,
                kind: CfgEdgeKind::Jump,
                site: code_addr,
                conditional: false,
            }]
        } else {
            Vec::new()
        };
        crate::cfg::CfgFunction {
            id: FunctionId::new(id),
            primary_name: name.to_owned(),
            demangled_name: None,
            symbols: vec![name.to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: code_addr,
            size: 4,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg: FunctionCfg::build(vec![block], edges, Some(code_addr)),
            wcet: None,
        }
    }

    #[test]
    fn pairwise_crpd_intersects_ucb_and_ecb_across_roots() {
        let board = BoardProfile::parse_toml(
            r#"
schema_version = 2
id = "board:crpd-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[instruction_cache]
size = 64
line_bytes = 32
ways = 1
miss_penalty = 8
max_states = 16

[data_cache]
size = 64
line_bytes = 32
ways = 1
miss_penalty = 12
max_states = 16
"#,
        )
        .expect("valid CRPD board");

        // Task A (low): code at 0x1000 (set 0) looping + reading data at 0x2000 (set 0) -> 1 I-UCB + 1 D-UCB
        // Task B (high): code at 0x1040 (set 0, maps to same direct-mapped set!) + reading data at 0x2040 (set 0) -> evicts both!
        let f_a = make_fn("fn:task_a", "task_a", 0x1000, Some(0x2000), true);
        let f_b = make_fn("fn:task_b", "task_b", 0x1040, Some(0x2040), false);
        let mut program = ProgramCfg::new(vec![f_a, f_b]);
        program.roots = vec![
            CfgRoot {
                function: FunctionId::new("fn:task_a"),
                kind: CfgRootKind::Task,
                name: Some("task_a".to_owned()),
                vector: None,
                irq: None,
                confidence: Confidence::High,
            },
            CfgRoot {
                function: FunctionId::new("fn:task_b"),
                kind: CfgRootKind::Isr,
                name: Some("task_b".to_owned()),
                vector: Some(1),
                irq: Some(1),
                confidence: Confidence::High,
            },
        ];
        program.cache = Some(crate::icache::analyze_program(
            &mut program,
            board.instruction_cache().expect("icache"),
        ));
        program.data_cache = Some(crate::dcache::analyze_program(
            &mut program,
            board.data_cache().expect("dcache"),
            board.data_memory_regions(),
        ));

        let crpd = analyze_program(&program).expect("CRPD info");
        assert!(crpd.icache_enabled);
        assert!(crpd.dcache_enabled);
        assert_eq!(crpd.roots.len(), 2);
        // Task A has UCB in set 0 for both I-Cache (8) and D-Cache (12) -> 20 cycles evicted by Task B.
        assert_eq!(crpd.roots[0].icache_ucb_lines, 1);
        assert_eq!(crpd.roots[0].dcache_ucb_lines, 1);
        assert_eq!(crpd.max_recovery_cost_cycles, 20);
    }
}
