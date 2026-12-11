//! Multicore shared-resource interference and bus arbitration analysis (`M2.4`).
//!
//! Supports fixed per-access interference budgets (`access-budget`) as well as
//! analytical worst-case shared-bus arbitration delays for `tdma`, `round-robin`,
//! and `fixed-priority` arbiters. Arbitration modes add contention strictly to
//! block `cycles.max` (leaving `cycles.min` untouched because best-case bus
//! contention is 0 cycles), keeping both BCET and WCET sound.

use std::collections::BTreeSet;

use cfgtime_schema::CostRange;

use crate::board_profile::{MemoryRegion, MulticoreProfile, is_address_private};
use crate::cfg::{
    CfgBlock, CfgBlockMulticore, CfgCacheLineClass, CfgMemoryAccessKind, CfgMulticoreInfo,
    ProgramCfg,
};

/// Analytical per-transaction worst-case arbitration delay in cycles.
#[must_use]
pub(crate) fn arbitration_wait_cycles(profile: &MulticoreProfile) -> Option<u32> {
    let slot = profile.bus_slot_cycles()?;
    match profile.model() {
        "tdma" => {
            let slots = profile.bus_slots_per_frame().unwrap_or(profile.cores());
            Some(slots.saturating_mul(slot).saturating_sub(1))
        }
        "round-robin" => Some(profile.cores().saturating_sub(1).saturating_mul(slot)),
        "fixed-priority" => {
            let higher = profile.higher_priority_cores().unwrap_or(profile.core_id());
            let burst = profile.max_burst_transactions().unwrap_or(1);
            Some(
                higher
                    .saturating_mul(burst)
                    .saturating_mul(slot)
                    .saturating_add(slot.saturating_sub(1)),
            )
        }
        _ => None,
    }
}

/// Runs the access-budget or shared-bus arbitration interference analysis over every function,
/// filtering proven L1 `AlwaysHit` instruction fetches / cacheable data reads and core-private
/// TCM accesses from shared-bus contention.
#[must_use]
pub(crate) fn analyze_program(
    program: &mut ProgramCfg,
    profile: &MulticoreProfile,
    memory_regions: &[MemoryRegion],
) -> CfgMulticoreInfo {
    let arb_wait = arbitration_wait_cycles(profile);
    let extra_wait = arb_wait.unwrap_or(0);
    let wcet_only = arb_wait.is_some();
    let icache_active = program.cache.is_some();
    let dcache_line_bytes = program
        .data_cache
        .as_ref()
        .map(|cache| u64::from(cache.line_bytes))
        .filter(|&bytes| bytes > 0);
    let read_budget = profile
        .data_read_interference_cycles()
        .saturating_add(extra_wait);
    let write_budget = profile
        .data_write_interference_cycles()
        .saturating_add(extra_wait);
    let fetch_budget = profile
        .instruction_fetch_interference_cycles()
        .saturating_add(extra_wait);
    let mut info = CfgMulticoreInfo {
        model: profile.model().to_owned(),
        cores: profile.cores(),
        core_id: profile.core_id(),
        confidence: profile.confidence(),
        data_read_interference_cycles: read_budget,
        data_write_interference_cycles: write_budget,
        instruction_fetch_interference_cycles: fetch_budget,
        functions_analyzed: 0,
        blocks_analyzed: 0,
        data_read_accesses: 0,
        data_write_accesses: 0,
        instruction_fetches: 0,
        interference_cycles: 0,
        caveats: build_multicore_caveats(profile, arb_wait),
    };

    for function in &mut program.functions {
        let nodes: Vec<_> = function.cfg.blocks_by_address.values().copied().collect();
        let mut function_analyzed = false;
        for node in nodes {
            let block = &mut function.cfg.graph[node];
            if block.instructions.is_empty() {
                continue;
            }
            let (reads, writes, fetches) =
                block_bus_transactions(block, memory_regions, icache_active, dcache_line_bytes);
            let interference = reads
                .saturating_mul(read_budget)
                .saturating_add(writes.saturating_mul(write_budget))
                .saturating_add(fetches.saturating_mul(fetch_budget));
            if wcet_only {
                add_wcet_penalty(&mut block.cycles, interference);
            } else {
                add_penalty(&mut block.cycles, interference);
            }
            block.multicore = Some(CfgBlockMulticore {
                data_read_accesses: reads,
                data_write_accesses: writes,
                instruction_fetches: fetches,
                interference_cycles: interference,
            });
            function_analyzed = true;
            info.blocks_analyzed = info.blocks_analyzed.saturating_add(1);
            info.data_read_accesses = info.data_read_accesses.saturating_add(reads);
            info.data_write_accesses = info.data_write_accesses.saturating_add(writes);
            info.instruction_fetches = info.instruction_fetches.saturating_add(fetches);
            info.interference_cycles = info.interference_cycles.saturating_add(interference);
        }
        if function_analyzed {
            info.functions_analyzed = info.functions_analyzed.saturating_add(1);
        }
    }
    info
}

fn block_bus_transactions(
    block: &CfgBlock,
    memory_regions: &[MemoryRegion],
    icache_active: bool,
    dcache_line_bytes: Option<u64>,
) -> (u32, u32, u32) {
    let mut non_private_fetches = 0_u32;
    for insn in &block.instructions {
        if !is_address_private(memory_regions, insn.address, u32::from(insn.size.max(1))) {
            non_private_fetches = non_private_fetches.saturating_add(1);
        }
    }
    let fetches = if icache_active
        && let Some(ic) = block.cache.as_ref()
        && !ic.fallback
    {
        if non_private_fetches == 0 {
            0
        } else if ic.lines.is_empty() {
            ic.misses_max.min(non_private_fetches)
        } else {
            let line_misses: u32 = ic
                .lines
                .iter()
                .filter(|line| {
                    line.classification != CfgCacheLineClass::AlwaysHit
                        && !is_address_private(
                            memory_regions,
                            line.first_address.get(),
                            line.size.max(1),
                        )
                })
                .fold(0_u32, |acc, line| acc.saturating_add(line.misses_max));
            line_misses.min(ic.misses_max).min(non_private_fetches)
        }
    } else {
        non_private_fetches
    };

    let always_hit_dlines: BTreeSet<u64> = match (dcache_line_bytes, block.data_cache.as_ref()) {
        (Some(_), Some(dc)) if !dc.fallback => dc
            .lines
            .iter()
            .filter(|line| {
                line.classification == CfgCacheLineClass::AlwaysHit && line.misses_max == 0
            })
            .map(|line| line.line.get())
            .collect(),
        _ => BTreeSet::new(),
    };

    let mut reads = 0_u32;
    let mut writes = 0_u32;
    for insn in &block.instructions {
        for access in &insn.memory_accesses {
            if let Some(addr) = access.address
                && is_address_private(memory_regions, addr.get(), access.width)
            {
                continue;
            }
            let dcache_read_hit =
                access_is_dcache_hit(access, dcache_line_bytes, &always_hit_dlines);
            match access.kind {
                CfgMemoryAccessKind::Read => {
                    if !dcache_read_hit {
                        reads = reads.saturating_add(1);
                    }
                }
                CfgMemoryAccessKind::Write => {
                    writes = writes.saturating_add(1);
                }
                CfgMemoryAccessKind::ReadWrite => {
                    if !dcache_read_hit {
                        reads = reads.saturating_add(1);
                    }
                    writes = writes.saturating_add(1);
                }
            }
        }
    }
    (reads, writes, fetches)
}

fn access_is_dcache_hit(
    access: &crate::cfg::CfgMemoryAccess,
    dcache_line_bytes: Option<u64>,
    always_hit_dlines: &BTreeSet<u64>,
) -> bool {
    let (Some(addr), Some(line_bytes)) = (access.address, dcache_line_bytes) else {
        return false;
    };
    if access.cacheable == Some(false) || always_hit_dlines.is_empty() || line_bytes == 0 {
        return false;
    }
    let first = (addr.get() / line_bytes) * line_bytes;
    let end_byte = addr
        .get()
        .saturating_add(u64::from(access.width.max(1)).saturating_sub(1));
    let last = (end_byte / line_bytes) * line_bytes;
    let mut cur = first;
    loop {
        if !always_hit_dlines.contains(&cur) {
            return false;
        }
        if cur >= last {
            return true;
        }
        cur = cur.saturating_add(line_bytes);
    }
}

fn build_multicore_caveats(profile: &MulticoreProfile, arb_wait: Option<u32>) -> Vec<String> {
    let mut caveats = if let Some(wait) = arb_wait {
        vec![
            format!(
                "Multicore shared-bus arbitration uses the {} analytical bound ({wait} worst-case wait cycles per bus transaction added to cycles.max only; BCET remains unpenalized).",
                profile.model()
            ),
            "Core-private TCM accesses and proven L1 AlwaysHit instruction fetches or cacheable data reads are excluded from shared-bus contention; cacheable writes and unresolved or uncached accesses remain conservatively charged."
                .to_owned(),
        ]
    } else {
        vec![
            "Multicore interference is modeled as a per-access and per-fetch budget supplied by [multicore]; arbitration schedules, shared caches, DMA, memory-controller queues and the other cores' actual workloads are not modeled."
                .to_owned(),
            "Core-private TCM accesses and proven L1 AlwaysHit instruction fetches or cacheable data reads are excluded when L1 caches are active; cacheable writes, non-cacheable regions, and unresolved accesses remain charged."
                .to_owned(),
        ]
    };
    caveats.extend(profile.caveats().iter().cloned());
    caveats
}

fn add_penalty(cycles: &mut Option<CostRange>, added: u32) {
    if added == 0 {
        return;
    }
    let added = f64::from(added);
    if let Some(cycles) = cycles {
        cycles.min += added;
        cycles.max += added;
    }
}

fn add_wcet_penalty(cycles: &mut Option<CostRange>, added: u32) {
    if added == 0 {
        return;
    }
    let added = f64::from(added);
    if let Some(cycles) = cycles {
        cycles.max += added;
    }
}

#[cfg(test)]
mod tests {
    use super::{analyze_program, arbitration_wait_cycles};
    use crate::board_profile::BoardProfile;
    use crate::cfg::{
        CfgBlockCache, CfgBlockCacheLine, CfgBlockDataCache, CfgBlockDataCacheLine, CfgBlockDraft,
        CfgCacheInfo, CfgCacheLineClass, CfgCachePersistenceInfo, CfgDataCacheInfo, CfgFunction,
        CfgInstruction, CfgMemoryAccess, CfgMemoryAccessKind, CfgMemoryResolution, CfgTerminator,
        FunctionCfg, ProgramCfg,
    };
    use cfgtime_schema::{Addr, CostRange, FunctionId, FunctionKind, Language};

    fn parse_mc(extra: &str) -> BoardProfile {
        BoardProfile::parse_toml(&format!(
            r#"
schema_version = 2
id = "board:mc-arb-unit"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 10_000_000

[multicore]
{extra}
"#
        ))
        .expect("valid multicore profile")
    }

    #[test]
    fn analytical_bus_arbitration_formulas_match_specs() {
        let tdma = parse_mc(
            r#"
model = "tdma"
cores = 4
core_id = 0
bus_slot_cycles = 3
bus_slots_per_frame = 5
"#,
        );
        assert_eq!(
            arbitration_wait_cycles(tdma.multicore().expect("mc")),
            Some(5 * 3 - 1)
        );

        let rr = parse_mc(
            r#"
model = "round-robin"
cores = 4
core_id = 2
bus_slot_cycles = 4
"#,
        );
        assert_eq!(
            arbitration_wait_cycles(rr.multicore().expect("mc")),
            Some(3 * 4)
        );

        let fp_hi = parse_mc(
            r#"
model = "fixed-priority"
cores = 4
core_id = 0
bus_slot_cycles = 3
max_burst_transactions = 2
"#,
        );
        let fp_lo = parse_mc(
            r#"
model = "fixed-priority"
cores = 4
core_id = 2
bus_slot_cycles = 3
max_burst_transactions = 2
"#,
        );
        assert_eq!(
            arbitration_wait_cycles(fp_hi.multicore().expect("mc")),
            Some(2)
        );
        assert_eq!(
            arbitration_wait_cycles(fp_lo.multicore().expect("mc")),
            Some(2 * 2 * 3 + 2)
        );
    }

    fn make_single_block_program(insns: Vec<CfgInstruction>) -> ProgramCfg {
        let cfg = FunctionCfg::build(
            vec![CfgBlockDraft {
                address: 0x2000_0000,
                size: 8,
                instructions: insns,
                calls: Vec::new(),
                cycles: Some(CostRange::exact(4.0)),
                terminator: CfgTerminator::Return,
            }],
            Vec::new(),
            Some(0x2000_0000),
        );
        ProgramCfg::new(vec![CfgFunction {
            id: FunctionId::new("fn:worker"),
            primary_name: "worker".to_owned(),
            demangled_name: None,
            symbols: vec!["worker".to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: 0x2000_0000,
            size: 8,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg,
            wcet: None,
        }])
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn filters_private_tcm_and_l1_always_hit_reads_from_shared_bus() {
        let tcm_board = BoardProfile::parse_toml(
            r#"
schema_version = 2
id = "board:mc-tcm-filter"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 10_000_000

[[memory]]
name = "itcm"
start = 0x20000000
size = 0x1000
kind = "tcm"
executable = true

[[memory]]
name = "dtcm"
start = 0x80000000
size = 0x1000
kind = "tcm"

[multicore]
model = "tdma"
cores = 4
core_id = 0
bus_slot_cycles = 2
"#,
        )
        .expect("valid TCM multicore board");
        let tcm_insns = vec![CfgInstruction {
            address: 0x2000_0000,
            size: 4,
            bytes: vec![0; 4],
            mnemonic: "ld".to_owned(),
            operands: String::new(),
            text: "ld".to_owned(),
            is_call: false,
            is_jump: false,
            is_return: false,
            is_conditional: false,
            direct_target: None,
            indirect: None,
            memory_accesses: vec![
                CfgMemoryAccess {
                    kind: CfgMemoryAccessKind::Read,
                    address: Some(Addr::new(0x8000_0100)),
                    width: 8,
                    resolution: CfgMemoryResolution::Register,
                    base: None,
                    index: None,
                    disp: 0,
                    cacheable: Some(false),
                },
                CfgMemoryAccess {
                    kind: CfgMemoryAccessKind::Write,
                    address: Some(Addr::new(0x8000_0108)),
                    width: 8,
                    resolution: CfgMemoryResolution::Register,
                    base: None,
                    index: None,
                    disp: 0,
                    cacheable: Some(false),
                },
            ],
            cycles: Some(CostRange::exact(2.0)),
            source: None,
        }];
        let mut tcm_prog = make_single_block_program(tcm_insns);
        let tcm_info = analyze_program(
            &mut tcm_prog,
            tcm_board.multicore().expect("mc"),
            tcm_board.data_memory_regions(),
        );
        assert_eq!(tcm_info.instruction_fetches, 0);
        assert_eq!(tcm_info.data_read_accesses, 0);
        assert_eq!(tcm_info.data_write_accesses, 0);
        assert_eq!(tcm_info.interference_cycles, 0);

        // Now test shared Flash/SRAM + L1 AlwaysHit I-Cache & D-Cache filtering vs writes/MMIO.
        let l1_board = BoardProfile::parse_toml(
            r#"
schema_version = 2
id = "board:mc-l1-filter"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 10_000_000

[multicore]
cores = 2
core_id = 0
data_read_interference_cycles = 5
data_write_interference_cycles = 7
instruction_fetch_interference_cycles = 3
"#,
        )
        .expect("valid L1 filter board");
        let l1_insns = vec![
            CfgInstruction {
                address: 0x2000_0000,
                size: 4,
                bytes: vec![0; 4],
                mnemonic: "ld".to_owned(),
                operands: String::new(),
                text: "ld".to_owned(),
                is_call: false,
                is_jump: false,
                is_return: false,
                is_conditional: false,
                direct_target: None,
                indirect: None,
                memory_accesses: vec![
                    // Cacheable AlwaysHit read -> filtered!
                    CfgMemoryAccess {
                        kind: CfgMemoryAccessKind::Read,
                        address: Some(Addr::new(0x8000_0000)),
                        width: 8,
                        resolution: CfgMemoryResolution::Direct,
                        base: None,
                        index: None,
                        disp: 0,
                        cacheable: None,
                    },
                    // Uncacheable MMIO read -> NOT filtered!
                    CfgMemoryAccess {
                        kind: CfgMemoryAccessKind::Read,
                        address: Some(Addr::new(0x4000_0000)),
                        width: 4,
                        resolution: CfgMemoryResolution::Direct,
                        base: None,
                        index: None,
                        disp: 0,
                        cacheable: Some(false),
                    },
                    // Cacheable write -> conservatively remains on shared bus!
                    CfgMemoryAccess {
                        kind: CfgMemoryAccessKind::Write,
                        address: Some(Addr::new(0x8000_0008)),
                        width: 8,
                        resolution: CfgMemoryResolution::Direct,
                        base: None,
                        index: None,
                        disp: 0,
                        cacheable: None,
                    },
                    // Unresolved read -> NOT filtered!
                    CfgMemoryAccess {
                        kind: CfgMemoryAccessKind::Read,
                        address: None,
                        width: 8,
                        resolution: CfgMemoryResolution::Unresolved,
                        base: None,
                        index: None,
                        disp: 0,
                        cacheable: None,
                    },
                ],
                cycles: Some(CostRange::exact(4.0)),
                source: None,
            },
            CfgInstruction {
                address: 0x2000_0004,
                size: 4,
                bytes: vec![0; 4],
                mnemonic: "ret".to_owned(),
                operands: String::new(),
                text: "ret".to_owned(),
                is_call: false,
                is_jump: false,
                is_return: true,
                is_conditional: false,
                direct_target: None,
                indirect: None,
                memory_accesses: Vec::new(),
                cycles: Some(CostRange::exact(1.0)),
                source: None,
            },
        ];
        let mut l1_prog = make_single_block_program(l1_insns);
        l1_prog.cache = Some(CfgCacheInfo {
            model: "instruction-lru-abstract".to_owned(),
            size: 1024,
            line_bytes: 32,
            ways: 2,
            sets: 16,
            miss_penalty: 10,
            entry_state: "cold".to_owned(),
            invalidate_on_call: true,
            max_states: 16,
            functions_analyzed: 1,
            functions_fallback: 0,
            blocks_analyzed: 1,
            blocks_fallback: 0,
            persistence: CfgCachePersistenceInfo::new("instruction-abstract-persistence", vec![]),
            caveats: Vec::new(),
        });
        l1_prog.data_cache = Some(CfgDataCacheInfo {
            model: "data-lru-abstract".to_owned(),
            size: 1024,
            line_bytes: 32,
            ways: 2,
            sets: 16,
            miss_penalty: 10,
            write_allocate: true,
            entry_state: "cold-per-function".to_owned(),
            invalidate_on_call: true,
            max_states: 16,
            memory_accesses: 4,
            resolved_memory_accesses: 3,
            unresolved_memory_accesses: 1,
            non_cacheable_memory_accesses: 1,
            line_accesses: 2,
            functions_analyzed: 1,
            functions_fallback: 0,
            blocks_analyzed: 1,
            blocks_fallback: 0,
            persistence: CfgCachePersistenceInfo::new("data-abstract-persistence", vec![]),
            caveats: Vec::new(),
        });
        let node = l1_prog.functions[0].cfg.blocks_by_address[&0x2000_0000];
        let blk = &mut l1_prog.functions[0].cfg.graph[node];
        blk.cache = Some(CfgBlockCache {
            fetches: 2,
            misses_min: 0,
            misses_max: 0,
            entry_states: 1,
            fallback: false,
            lines: vec![CfgBlockCacheLine {
                line: Addr::new(0x2000_0000),
                first_address: Addr::new(0x2000_0000),
                size: 8,
                instructions: 2,
                accesses: 2,
                classification: CfgCacheLineClass::AlwaysHit,
                hits_min: 2,
                hits_max: 2,
                misses_min: 0,
                misses_max: 0,
            }],
        });
        blk.data_cache = Some(CfgBlockDataCache {
            memory_accesses: 4,
            resolved_memory_accesses: 3,
            unresolved_memory_accesses: 1,
            non_cacheable_memory_accesses: 1,
            line_accesses: 2,
            misses_min: 0,
            misses_max: 0,
            entry_states: 1,
            fallback: false,
            lines: vec![CfgBlockDataCacheLine {
                line: Addr::new(0x8000_0000),
                accesses: 2,
                reads: 1,
                writes: 1,
                classification: CfgCacheLineClass::AlwaysHit,
                hits_min: 2,
                hits_max: 2,
                misses_min: 0,
                misses_max: 0,
            }],
        });

        let l1_info = analyze_program(
            &mut l1_prog,
            l1_board.multicore().expect("mc"),
            l1_board.data_memory_regions(),
        );
        // Fetch: AlwaysHit I-Cache -> 0; Reads: MMIO + unresolved = 2 (AlwaysHit filtered); Write: 1.
        assert_eq!(l1_info.instruction_fetches, 0);
        assert_eq!(l1_info.data_read_accesses, 2);
        assert_eq!(l1_info.data_write_accesses, 1);
        assert_eq!(l1_info.interference_cycles, 2 * 5 + 7);
    }
}
