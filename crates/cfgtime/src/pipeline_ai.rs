//! Sound in-order pipeline abstract envelope domain (`M2.3`).
//!
//! Instead of enumerating all concrete `(resource_free, register_ready)` pipeline
//! states per block up to an arbitrary cutoff, this module computes a monotonic
//! fixed-point over `(lower, upper)` ready-time envelopes across each function
//! CFG. Every register/resource readiness cycle is bounded by
//! `MAX_ABSTRACT_READY`, guaranteeing fast termination without state-explosion
//! fallbacks and preserving `Determinism::Bounded` for `--require-safe`.

use std::collections::{BTreeMap, VecDeque};

use cfgtime_schema::CostRange;

use crate::arch::DecodedInsn;
use crate::board_profile::{BoardProfile, PipelineProfile};
use crate::cfg::{CfgBlockDraft, CfgEdgeDraft, CfgEdgeKind};
use crate::timing::{
    PipelineBlockModel, PipelineFunctionModel, PipelineState, PipelineStateTransition, TimingModel,
    pipeline_schedule_block,
};

/// Finite lattice height cap for abstract register/resource ready times.
const MAX_ABSTRACT_READY: u32 = 128;

/// Monotonic lower/upper pipeline envelope at a block entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AbstractPipelineEnvelope {
    pub(crate) lower: PipelineState,
    pub(crate) upper: PipelineState,
}

/// Converged abstract pipeline model and per-block cost envelopes.
pub(crate) struct AbstractPipelineResult {
    pub(crate) model: PipelineFunctionModel,
    pub(crate) block_costs: BTreeMap<u64, CostRange>,
}

/// Computes the monotonic in-order abstract pipeline fixed point for one function.
#[must_use]
pub(crate) fn analyze_function_abstract(
    profile: &BoardProfile,
    model: TimingModel,
    pipeline: &PipelineProfile,
    decoded: &[DecodedInsn],
    blocks: &[CfgBlockDraft],
    edges: &[CfgEdgeDraft],
    entry: u64,
) -> AbstractPipelineResult {
    let instructions_by_block: BTreeMap<u64, Vec<&DecodedInsn>> = blocks
        .iter()
        .map(|block| {
            let end = block.address.saturating_add(block.size);
            (
                block.address,
                decoded
                    .iter()
                    .filter(|insn| insn.address >= block.address && insn.address < end)
                    .collect(),
            )
        })
        .collect();
    let mut outgoing: BTreeMap<u64, Vec<&CfgEdgeDraft>> = BTreeMap::new();
    for edge in edges {
        if instructions_by_block.contains_key(&edge.from)
            && instructions_by_block.contains_key(&edge.to)
        {
            outgoing.entry(edge.from).or_default().push(edge);
        }
    }

    let mut entry_envelopes: BTreeMap<u64, AbstractPipelineEnvelope> = BTreeMap::new();
    entry_envelopes.insert(entry, AbstractPipelineEnvelope::default());
    let mut worklist = VecDeque::from([entry]);

    while let Some(addr) = worklist.pop_front() {
        let Some(envelope) = entry_envelopes.get(&addr).cloned() else {
            continue;
        };
        let instructions = instructions_by_block
            .get(&addr)
            .map_or(&[][..], Vec::as_slice);
        let lower_sched =
            pipeline_schedule_block(profile, model, pipeline, instructions, &envelope.lower);
        let upper_sched =
            pipeline_schedule_block(profile, model, pipeline, instructions, &envelope.upper);
        let exit_env = AbstractPipelineEnvelope {
            lower: clamp_state(&lower_sched.exit_state),
            upper: clamp_state(&upper_sched.exit_state),
        };
        if let Some(next_edges) = outgoing.get(&addr) {
            for edge in next_edges {
                let propagated = if edge.kind == CfgEdgeKind::CallReturn {
                    AbstractPipelineEnvelope::default()
                } else {
                    exit_env.clone()
                };
                let changed = match entry_envelopes.get_mut(&edge.to) {
                    None => {
                        entry_envelopes.insert(edge.to, propagated);
                        true
                    }
                    Some(existing) => join_envelope(existing, &propagated, pipeline),
                };
                if changed {
                    worklist.push_back(edge.to);
                }
            }
        }
    }

    let mut block_models = BTreeMap::new();
    let mut block_costs = BTreeMap::new();
    for block in blocks {
        let instructions = instructions_by_block
            .get(&block.address)
            .map_or(&[][..], Vec::as_slice);
        let envelope = entry_envelopes
            .get(&block.address)
            .cloned()
            .unwrap_or_default();
        let lower_sched =
            pipeline_schedule_block(profile, model, pipeline, instructions, &envelope.lower);
        let upper_sched =
            pipeline_schedule_block(profile, model, pipeline, instructions, &envelope.upper);
        let min_cost = lower_sched.cost.min.min(upper_sched.cost.min);
        let max_cost = upper_sched.cost.max.max(min_cost);
        block_costs.insert(block.address, CostRange::new(min_cost, max_cost));

        let mut states = BTreeMap::new();
        states.insert(
            PipelineState::default(),
            PipelineStateTransition {
                cost_max: max_cost,
                exit: PipelineState::default(),
            },
        );
        block_models.insert(
            block.address,
            PipelineBlockModel {
                default_cost: max_cost,
                states,
            },
        );
    }

    AbstractPipelineResult {
        model: PipelineFunctionModel {
            entry_state: PipelineState::default(),
            abstract_joined: true,
            blocks: block_models,
        },
        block_costs,
    }
}

fn clamp_state(state: &PipelineState) -> PipelineState {
    let mut out = state.clone();
    for times in out.resource_free.values_mut() {
        for t in times.iter_mut() {
            *t = (*t).min(MAX_ABSTRACT_READY);
        }
    }
    for t in out.register_ready.values_mut() {
        *t = (*t).min(MAX_ABSTRACT_READY);
    }
    out
}

fn join_envelope(
    dst: &mut AbstractPipelineEnvelope,
    src: &AbstractPipelineEnvelope,
    pipeline: &PipelineProfile,
) -> bool {
    let changed_lower = join_lower(&mut dst.lower, &src.lower);
    let changed_upper = join_upper(&mut dst.upper, &src.upper, pipeline);
    changed_lower || changed_upper
}

fn join_upper(dst: &mut PipelineState, src: &PipelineState, pipeline: &PipelineProfile) -> bool {
    let before = dst.clone();
    for (&reg, &ready) in &src.register_ready {
        let clamped = ready.min(MAX_ABSTRACT_READY);
        let slot = dst.register_ready.entry(reg).or_insert(0);
        *slot = (*slot).max(clamped);
    }
    for (res, src_times) in &src.resource_free {
        let capacity = pipeline.resource_units(res);
        let dst_times = dst.resource_free.entry(res.clone()).or_default();
        let mut combined = dst_times.clone();
        combined.extend(src_times.iter().map(|&t| t.min(MAX_ABSTRACT_READY)));
        // Keep the `capacity` largest distinct busy ready times, then pointwise max.
        let mut merged = Vec::with_capacity(capacity);
        let mut a = dst_times.clone();
        let mut b: Vec<u32> = src_times
            .iter()
            .map(|&t| t.min(MAX_ABSTRACT_READY))
            .collect();
        a.sort_unstable();
        b.sort_unstable();
        while a.len() < capacity {
            a.insert(0, 0);
        }
        while b.len() < capacity {
            b.insert(0, 0);
        }
        let a_tail = &a[a.len() - capacity..];
        let b_tail = &b[b.len() - capacity..];
        for (va, vb) in a_tail.iter().zip(b_tail.iter()) {
            let m = (*va).max(*vb);
            if m > 0 {
                merged.push(m);
            }
        }
        if merged.is_empty() {
            dst.resource_free.remove(res);
        } else {
            *dst_times = merged;
        }
        let _ = combined;
    }
    *dst != before
}

fn join_lower(dst: &mut PipelineState, src: &PipelineState) -> bool {
    let before = dst.clone();
    dst.register_ready.retain(|reg, dst_ready| {
        let Some(&src_ready) = src.register_ready.get(reg) else {
            return false;
        };
        *dst_ready = (*dst_ready).min(src_ready);
        *dst_ready > 0
    });
    dst.resource_free.retain(|res, dst_times| {
        let Some(src_times) = src.resource_free.get(res) else {
            return false;
        };
        let common = dst_times.len().min(src_times.len());
        let dst_start = dst_times.len() - common;
        let src_start = src_times.len() - common;
        let mut next = Vec::with_capacity(common);
        for (&a, &b) in dst_times[dst_start..]
            .iter()
            .zip(src_times[src_start..].iter())
        {
            let m = a.min(b);
            if m > 0 {
                next.push(m);
            }
        }
        *dst_times = next;
        !dst_times.is_empty()
    });
    *dst != before
}

#[cfg(test)]
mod tests {
    use capstone::arch::riscv::RiscVReg;

    use super::{AbstractPipelineEnvelope, PipelineState, join_envelope};
    use crate::board_profile::BoardProfile;

    fn test_pipeline_profile() -> BoardProfile {
        BoardProfile::parse_toml(
            r#"
schema_version = 2
id = "board:pipe-ai-test"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 10_000_000

[[memory]]
name = "flash"
start = 0x1000
size = 0x10000
executable = true
fetch_wait_states = 0

[pipeline]
analysis = "abstract"
issue_width = 1
resources = { alu = 1, lsu = 1 }
"#,
        )
        .expect("valid profile")
    }

    #[test]
    fn monotonic_envelope_join_converges_upper_and_intersects_lower() {
        let profile = test_pipeline_profile();
        let pipeline = profile.pipeline().expect("pipeline");
        let reg_a = capstone::RegId(u16::try_from(RiscVReg::RISCV_REG_A0).expect("reg"));
        let reg_b = capstone::RegId(u16::try_from(RiscVReg::RISCV_REG_A1).expect("reg"));

        let mut env_a = AbstractPipelineEnvelope {
            lower: PipelineState {
                resource_free: [("alu".to_owned(), vec![2])].into_iter().collect(),
                register_ready: [(reg_a, 3), (reg_b, 4)].into_iter().collect(),
            },
            upper: PipelineState {
                resource_free: [("alu".to_owned(), vec![2])].into_iter().collect(),
                register_ready: [(reg_a, 3), (reg_b, 4)].into_iter().collect(),
            },
        };
        let env_b = AbstractPipelineEnvelope {
            lower: PipelineState {
                resource_free: [("alu".to_owned(), vec![1])].into_iter().collect(),
                register_ready: [(reg_a, 1)].into_iter().collect(),
            },
            upper: PipelineState {
                resource_free: [("alu".to_owned(), vec![5])].into_iter().collect(),
                register_ready: [(reg_a, 200)].into_iter().collect(),
            },
        };

        assert!(join_envelope(&mut env_a, &env_b, pipeline));
        // Upper takes max clamped to MAX_ABSTRACT_READY (128).
        assert_eq!(env_a.upper.register_ready[&reg_a], 128);
        assert_eq!(env_a.upper.register_ready[&reg_b], 4);
        assert_eq!(env_a.upper.resource_free["alu"], vec![5]);
        // Lower takes intersection min.
        assert_eq!(env_a.lower.register_ready.get(&reg_a), Some(&1));
        assert_eq!(env_a.lower.register_ready.get(&reg_b), None);
        assert_eq!(env_a.lower.resource_free["alu"], vec![1]);
        // Second join with same source is a fixed point.
        assert!(!join_envelope(&mut env_a, &env_b, pipeline));
    }
}
