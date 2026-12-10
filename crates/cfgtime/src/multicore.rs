//! Multicore shared-resource interference and bus arbitration analysis (`M2.4`).
//!
//! Supports fixed per-access interference budgets (`access-budget`) as well as
//! analytical worst-case shared-bus arbitration delays for `tdma`, `round-robin`,
//! and `fixed-priority` arbiters. Arbitration modes add contention strictly to
//! block `cycles.max` (leaving `cycles.min` untouched because best-case bus
//! contention is 0 cycles), keeping both BCET and WCET sound.

use cfgtime_schema::CostRange;

use crate::board_profile::MulticoreProfile;
use crate::cfg::{CfgBlockMulticore, CfgMemoryAccessKind, CfgMulticoreInfo, ProgramCfg};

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

/// Runs the access-budget or shared-bus arbitration interference analysis over every function.
#[must_use]
pub(crate) fn analyze_program(
    program: &mut ProgramCfg,
    profile: &MulticoreProfile,
) -> CfgMulticoreInfo {
    let arb_wait = arbitration_wait_cycles(profile);
    let extra_wait = arb_wait.unwrap_or(0);
    let wcet_only = arb_wait.is_some();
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
            let mut reads = 0_u32;
            let mut writes = 0_u32;
            let mut fetches = 0_u32;
            for instruction in &block.instructions {
                fetches = fetches.saturating_add(1);
                for access in &instruction.memory_accesses {
                    match access.kind {
                        CfgMemoryAccessKind::Read => {
                            reads = reads.saturating_add(1);
                        }
                        CfgMemoryAccessKind::Write => {
                            writes = writes.saturating_add(1);
                        }
                        CfgMemoryAccessKind::ReadWrite => {
                            reads = reads.saturating_add(1);
                            writes = writes.saturating_add(1);
                        }
                    }
                }
            }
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

fn build_multicore_caveats(profile: &MulticoreProfile, arb_wait: Option<u32>) -> Vec<String> {
    let mut caveats = if let Some(wait) = arb_wait {
        vec![
            format!(
                "Multicore shared-bus arbitration uses the {} analytical bound ({wait} worst-case wait cycles per bus transaction added to cycles.max only; BCET remains unpenalized).",
                profile.model()
            ),
            "Every decoded data access and instruction fetch incurs the bounded arbitration delay unless cached or filtered; bus pipelining and split transactions are conservatively unmodeled."
                .to_owned(),
        ]
    } else {
        vec![
            "Multicore interference is modeled as a per-access and per-fetch budget supplied by [multicore]; arbitration schedules, shared caches, DMA, memory-controller queues and the other cores' actual workloads are not modeled."
                .to_owned(),
            "Every decoded data access is charged, including unresolved stack/register accesses; the budget must cover the worst-case access mix."
                .to_owned(),
            "Instruction fetches are charged once per decoded instruction.".to_owned(),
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
    use super::arbitration_wait_cycles;
    use crate::board_profile::BoardProfile;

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
}
