//! `2k + 1` lock-span CFG slicing for `PrioritizedTPN` timing segments.
//!
//! `PrioritizedTPN` requires every task node declaring `k` shared locks to
//! provide `2 * k + 1` sequential execution-time intervals:
//! `Pre-CS`, `CS_1`, `Inter-CS_1`, ..., `CS_k`, `Post-CS`, with optional
//! per-segment preemptibility overrides.
//!
//! This module pairs sequential `Acquire`/`TryAcquire` and `Release`
//! [`CfgLockEvent`] sites on a function's [`FunctionCfg`], partitions the CFG
//! into those `2 * k + 1` sub-regions (splitting individual blocks when an
//! acquire and release lie in the same basic block), and computes sound
//! `[bcet, wcet]` cycle/time bounds per segment via flow-conservation ILP.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cfgtime_schema::{
    Addr, BlockId, Confidence, FunctionId, LockEvent, LockEventId, LockKind, LockOperation,
    RuntimeId,
};
use good_lp::{
    Expression, ProblemVariables, Solution, SolutionStatus, SolverModel, Variable, constraint,
};
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::{EdgeRef, IntoEdgeReferences};

use crate::cfg::{
    CfgCallSite, CfgFunction, CfgFunctionWcet, CfgLockEvent, CfgWcetStatus, FunctionCfg, ProgramCfg,
};
use crate::cfg_graph::{self, CfgGraphAnalysis};
use crate::loader::ArchKind;
use crate::wcet::{frequency_hz, time_ns};

const MAX_SEGMENT_LP_VARS: usize = 50_000;
const MAX_LOCK_LIFT_DEPTH: usize = 8;

/// Normalized lock resource category matching `PrioritizedTPN` `LockKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockSpanKind {
    /// Interrupt-masking single-core critical section (`critical_section`).
    CriticalSection,
    /// Multicore busy-waiting spinlock (`spin::Mutex`).
    SpinLock,
    /// Suspendable mutex (`embassy_sync::Mutex`, blocking mutex).
    Mutex,
    /// Counting or binary semaphore (`embassy_sync::Semaphore`).
    Semaphore,
}

impl LockSpanKind {
    /// Returns the `PrioritizedTPN` `resources[].kind` string (`"spin"` or `"mutex"`).
    #[must_use]
    pub const fn ptpn_resource_kind(self) -> &'static str {
        match self {
            Self::SpinLock => "spin",
            Self::CriticalSection | Self::Mutex | Self::Semaphore => "mutex",
        }
    }

    /// Returns whether holding this lock prevents same-core preemption by default.
    #[must_use]
    pub const fn default_cs_preemptible(self) -> Option<bool> {
        match self {
            Self::CriticalSection | Self::SpinLock => Some(false),
            Self::Mutex | Self::Semaphore => None,
        }
    }
}

/// Role of one execution segment in a `2k + 1` lock-segmented task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// Whole unsegmented function (`k == 0`).
    WholeTask,
    /// Execution before the first lock acquisition.
    PreCriticalSection,
    /// Execution while holding the named lock.
    CriticalSection,
    /// Execution between releasing lock `j` and acquiring lock `j + 1`.
    InterCriticalSection,
    /// Execution after releasing the final lock.
    PostCriticalSection,
}

/// One paired lock acquisition-to-release span discovered in a task function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockResourceSpec {
    /// Deterministic `PrioritizedTPN`-compatible identifier (`spin_*` or `mutex_*`).
    pub id: String,
    /// Normalized lock primitive category.
    pub kind: LockSpanKind,
    /// API symbol or name recorded on the acquire event.
    pub api: String,
    /// Address of the acquire instruction / inline low PC.
    pub acquire_site: u64,
    /// Address of the release instruction / inline low PC.
    pub release_site: u64,
}

/// Timing bounds and scheduling metadata for one of the `2k + 1` task segments.
#[derive(Clone, Debug)]
pub struct TaskSegmentTiming {
    /// Segment role.
    pub kind: SegmentKind,
    /// Associated lock ID when `kind == SegmentKind::CriticalSection`.
    pub lock: Option<String>,
    /// Optional `preemptible` flag override (`Some(false)` for CS / spinlock).
    pub preemptible: Option<bool>,
    /// Segment soundness status.
    pub status: CfgWcetStatus,
    /// Best-case execution cycles (sound lower bound).
    pub bcet_cycles: Option<f64>,
    /// Worst-case execution cycles (sound upper bound).
    pub wcet_cycles: Option<f64>,
    /// Best-case execution time in nanoseconds when core frequency is known.
    pub bcet_time_ns: Option<f64>,
    /// Worst-case execution time in nanoseconds when core frequency is known.
    pub wcet_time_ns: Option<f64>,
}

/// Result of slicing a function along its sequential lock spans (`len == 2 * locks.len() + 1`).
#[derive(Clone, Debug)]
pub struct TaskLockProfile {
    /// Target function ID.
    pub function: FunctionId,
    /// Ordered sequence of paired locks (`k` elements).
    pub locks: Vec<LockResourceSpec>,
    /// Ordered execution segments (`2 * k + 1` elements).
    pub segments: Vec<TaskSegmentTiming>,
    /// Human-readable caveats when lock pairing was ambiguous or incomplete.
    pub caveats: Vec<String>,
}

/// Slices `function` into `2 * k + 1` sequential execution segments across its
/// paired direct and interprocedurally lifted callee lock spans, computing
/// `[bcet, wcet]` per segment.
#[must_use]
pub fn slice_function_by_locks(program: &ProgramCfg, function: &CfgFunction) -> TaskLockProfile {
    let mut visiting = BTreeSet::from([function.id.clone()]);
    slice_function_by_locks_inner(program, function, 0, &mut visiting)
}

#[allow(clippy::too_many_lines)]
fn slice_function_by_locks_inner(
    program: &ProgramCfg,
    function: &CfgFunction,
    depth: usize,
    visiting: &mut BTreeSet<FunctionId>,
) -> TaskLockProfile {
    let freq_hz = frequency_hz(program);
    let analysis = cfg_graph::analyze(&function.cfg);
    let (direct_spans, mut caveats) = collect_paired_lock_spans(program, function, &analysis);
    let lifted_spans = collect_lifted_callee_spans(
        program,
        function,
        &analysis,
        &direct_spans,
        depth,
        visiting,
        &mut caveats,
    );
    let items =
        merge_and_validate_slice_items(&function.cfg, direct_spans, lifted_spans, &mut caveats);
    if items.is_empty() {
        return TaskLockProfile {
            function: function.id.clone(),
            locks: Vec::new(),
            segments: vec![whole_task_segment(function.wcet.as_ref(), &caveats)],
            caveats,
        };
    }

    let function_summaries: BTreeMap<FunctionId, &CfgFunctionWcet> = program
        .functions
        .iter()
        .filter_map(|item| item.wcet.as_ref().map(|wcet| (item.id.clone(), wcet)))
        .collect();
    let (loop_bounds, loop_min_bounds) = collect_loop_fact_maps(program);
    let locks = collect_item_lock_specs(&items);
    let Some(entry) = function.cfg.entry else {
        caveats.push("function has no entry block; lock segments are unavailable".to_owned());
        let segments = placeholder_segments(&locks, &caveats);
        return TaskLockProfile {
            function: function.id.clone(),
            locks,
            segments,
            caveats,
        };
    };

    let ctx = SegmentSliceContext {
        cfg: &function.cfg,
        analysis: &analysis,
        summaries: &function_summaries,
        loop_bounds: &loop_bounds,
        loop_min_bounds: &loop_min_bounds,
        default_loop_bound: program
            .wcet
            .as_ref()
            .and_then(|wcet| wcet.default_loop_bound),
        freq_hz,
        base_status: function
            .wcet
            .as_ref()
            .map_or(CfgWcetStatus::Unknown, |w| w.status),
    };

    let segments = build_merged_item_segments(&ctx, entry, &items, &caveats);

    TaskLockProfile {
        function: function.id.clone(),
        locks,
        segments,
        caveats,
    }
}

struct LiftedCalleeSpan {
    dist: usize,
    call_point: LockPoint,
    callee_profile: TaskLockProfile,
}

enum SliceItem {
    Direct(usize, PairedLockSpan),
    Lifted(LiftedCalleeSpan),
}

impl SliceItem {
    fn sort_key(&self) -> (usize, u64) {
        match self {
            Self::Direct(dist, span) => (*dist, span.acquire.site),
            Self::Lifted(lifted) => (lifted.dist, lifted.call_point.site),
        }
    }

    const fn start_point(&self) -> LockPoint {
        match self {
            Self::Direct(_, span) => span.acquire,
            Self::Lifted(lifted) => lifted.call_point,
        }
    }

    const fn end_point(&self) -> LockPoint {
        match self {
            Self::Direct(_, span) => span.release,
            Self::Lifted(lifted) => lifted.call_point,
        }
    }
}

fn collect_loop_fact_maps(program: &ProgramCfg) -> (BTreeMap<u64, u32>, BTreeMap<u64, u32>) {
    let mut loop_bounds = BTreeMap::new();
    let mut loop_min_bounds = BTreeMap::new();
    if let Some(facts) = program.wcet.as_ref().and_then(|w| w.flow_facts.as_ref()) {
        for entry in &facts.loops {
            if entry.context.is_empty() {
                loop_bounds
                    .entry(entry.header.get())
                    .and_modify(|current: &mut u32| *current = (*current).max(entry.bound))
                    .or_insert(entry.bound);
                if let Some(min_b) = entry.min_bound {
                    loop_min_bounds
                        .entry(entry.header.get())
                        .and_modify(|current: &mut u32| *current = (*current).min(min_b))
                        .or_insert(min_b);
                }
            }
        }
    }
    (loop_bounds, loop_min_bounds)
}

fn is_inside_direct_span(
    cfg: &FunctionCfg,
    direct_spans: &[PairedLockSpan],
    node: NodeIndex,
    site: u64,
) -> bool {
    for span in direct_spans {
        if span.acquire.node == span.release.node {
            if node == span.acquire.node && site > span.acquire.site && site < span.release.site {
                return true;
            }
            continue;
        }
        if node == span.acquire.node && site > span.acquire.site {
            return true;
        }
        if node == span.release.node && site < span.release.site {
            return true;
        }
        if node != span.acquire.node
            && node != span.release.node
            && is_reachable_from(cfg, span.acquire.node, node)
            && is_reachable_from(cfg, node, span.release.node)
        {
            return true;
        }
    }
    false
}

fn collect_lifted_callee_spans(
    program: &ProgramCfg,
    function: &CfgFunction,
    analysis: &CfgGraphAnalysis,
    direct_spans: &[PairedLockSpan],
    depth: usize,
    visiting: &mut BTreeSet<FunctionId>,
    caveats: &mut Vec<String>,
) -> Vec<LiftedCalleeSpan> {
    let mut out = Vec::new();
    if depth >= MAX_LOCK_LIFT_DEPTH {
        return out;
    }

    let direct_sites: BTreeSet<(NodeIndex, u64)> = direct_spans
        .iter()
        .flat_map(|s| {
            [
                (s.acquire.node, s.acquire.site),
                (s.release.node, s.release.site),
            ]
        })
        .collect();
    let reachable: BTreeSet<BlockId> = analysis.reachable.iter().cloned().collect();
    let loop_blocks: BTreeSet<BlockId> = analysis
        .loops
        .iter()
        .flat_map(|l| l.blocks.iter().cloned())
        .collect();
    let distances = block_bfs_distances(&function.cfg);
    let functions_by_id: BTreeMap<&FunctionId, &CfgFunction> =
        program.functions.iter().map(|f| (&f.id, f)).collect();

    for &node in function.cfg.blocks_by_address.values() {
        let block = &function.cfg.graph[node];
        if !reachable.contains(&block.id) {
            continue;
        }
        let dist = distances.get(&node).copied().unwrap_or(usize::MAX);
        for call in &block.calls {
            if call.null_target || direct_sites.contains(&(node, call.site)) {
                continue;
            }
            if call.unresolved || call.conditional || !call.candidates.is_empty() {
                if call_targets_have_locks(program, call, &functions_by_id, depth, visiting) {
                    caveats.push(format!(
                        "conditional or multi-target callee lock at 0x{:x} in {} was not lifted",
                        call.site, function.primary_name
                    ));
                }
                continue;
            }
            let Some(target_id) = call.target_function.as_ref() else {
                continue;
            };
            let Some(callee_fn) = functions_by_id.get(target_id).copied() else {
                continue;
            };
            if visiting.contains(&callee_fn.id) {
                caveats.push(format!(
                    "recursive call to {} at 0x{:x} prevented lock lifting",
                    callee_fn.primary_name, call.site
                ));
                continue;
            }
            visiting.insert(callee_fn.id.clone());
            let callee_profile =
                slice_function_by_locks_inner(program, callee_fn, depth + 1, visiting);
            visiting.remove(&callee_fn.id);
            if callee_profile.locks.is_empty() {
                continue;
            }
            if is_inside_direct_span(&function.cfg, direct_spans, node, call.site) {
                caveats.push(format!(
                    "nested callee lock(s) in {} at 0x{:x} inside direct caller lock span; lock lifting skipped",
                    callee_fn.primary_name, call.site
                ));
                continue;
            }
            if loop_blocks.contains(&block.id) {
                caveats.push(format!(
                    "callee {} acquires locks inside a loop at 0x{:x}; lock lifting skipped",
                    callee_fn.primary_name, call.site
                ));
                continue;
            }
            for c in &callee_profile.caveats {
                if !caveats.contains(c) {
                    caveats.push(c.clone());
                }
            }
            out.push(LiftedCalleeSpan {
                dist,
                call_point: LockPoint {
                    node,
                    site: call.site,
                    end: call.site,
                },
                callee_profile,
            });
        }
    }
    out
}

fn call_targets_have_locks(
    program: &ProgramCfg,
    call: &CfgCallSite,
    functions_by_id: &BTreeMap<&FunctionId, &CfgFunction>,
    depth: usize,
    visiting: &mut BTreeSet<FunctionId>,
) -> bool {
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
        if let Some(callee) = functions_by_id.get(id).copied()
            && !visiting.contains(&callee.id)
        {
            visiting.insert(callee.id.clone());
            let sub = slice_function_by_locks_inner(program, callee, depth + 1, visiting);
            visiting.remove(&callee.id);
            if !sub.locks.is_empty() {
                return true;
            }
        }
    }
    false
}

fn merge_and_validate_slice_items(
    cfg: &FunctionCfg,
    direct_spans: Vec<PairedLockSpan>,
    lifted_spans: Vec<LiftedCalleeSpan>,
    caveats: &mut Vec<String>,
) -> Vec<SliceItem> {
    let distances = block_bfs_distances(cfg);
    let mut raw = Vec::with_capacity(direct_spans.len() + lifted_spans.len());
    for span in direct_spans {
        let dist = distances
            .get(&span.acquire.node)
            .copied()
            .unwrap_or(usize::MAX);
        raw.push(SliceItem::Direct(dist, span));
    }
    for lifted in lifted_spans {
        raw.push(SliceItem::Lifted(lifted));
    }
    raw.sort_by_key(SliceItem::sort_key);

    let mut ordered: Vec<SliceItem> = Vec::with_capacity(raw.len());
    for item in raw {
        if let Some(prev) = ordered.last() {
            let prev_end = prev.end_point();
            let next_start = item.start_point();
            let seq_ok = is_reachable_from(cfg, prev_end.node, next_start.node)
                && !(prev_end.node == next_start.node && next_start.site <= prev_end.site);
            if !seq_ok {
                caveats.push(format!(
                    "mutually exclusive or overlapping lock span at 0x{:x}; lock item skipped",
                    next_start.site
                ));
                continue;
            }
        }
        ordered.push(item);
    }
    ordered
}

fn collect_item_lock_specs(items: &[SliceItem]) -> Vec<LockResourceSpec> {
    let mut locks = Vec::new();
    for item in items {
        match item {
            SliceItem::Direct(_, span) => locks.push(span.spec.clone()),
            SliceItem::Lifted(lifted) => locks.extend(lifted.callee_profile.locks.iter().cloned()),
        }
    }
    locks
}

fn build_merged_item_segments(
    ctx: &SegmentSliceContext<'_>,
    entry: NodeIndex,
    items: &[SliceItem],
    caveats: &[String],
) -> Vec<TaskSegmentTiming> {
    let mut segments = Vec::new();
    let mut prev_rel: Option<LockPoint> = None;
    let mut pending_post: Option<TaskSegmentTiming> = None;
    let mut emitted_any_lock = false;

    for item in items {
        let seg_kind = if emitted_any_lock {
            SegmentKind::InterCriticalSection
        } else {
            SegmentKind::PreCriticalSection
        };
        let gap_boundary = SegmentBoundary {
            start: prev_rel.map_or(BoundaryStart::Entry(entry), BoundaryStart::AfterPoint),
            end: BoundaryEnd::BeforePoint(item.start_point()),
            kind: seg_kind,
            lock: None,
            preemptible: None,
        };
        let caller_gap = solve_segment(ctx, &gap_boundary, caveats);

        match item {
            SliceItem::Direct(_, span) => {
                let merged_gap = match pending_post.take() {
                    Some(post) => {
                        combine_serial_segments(&[&post, &caller_gap], seg_kind, ctx.freq_hz)
                    }
                    None => caller_gap,
                };
                segments.push(merged_gap);

                let cs_boundary = SegmentBoundary {
                    start: BoundaryStart::AtPoint(span.acquire),
                    end: BoundaryEnd::ThroughPoint(span.release),
                    kind: SegmentKind::CriticalSection,
                    lock: Some(span.spec.id.clone()),
                    preemptible: span.spec.kind.default_cs_preemptible(),
                };
                segments.push(solve_segment(ctx, &cs_boundary, caveats));
                prev_rel = Some(span.release);
                emitted_any_lock = true;
            }
            SliceItem::Lifted(lifted) => {
                let call_site_cost =
                    call_insn_local_cost(ctx.cfg, lifted.call_point, ctx.freq_hz, caveats);
                let callee_segs = &lifted.callee_profile.segments;
                let pre_callee = &callee_segs[0];
                let merged_gap = match pending_post.take() {
                    Some(post) => combine_serial_segments(
                        &[&post, &caller_gap, &call_site_cost, pre_callee],
                        seg_kind,
                        ctx.freq_hz,
                    ),
                    None => combine_serial_segments(
                        &[&caller_gap, &call_site_cost, pre_callee],
                        seg_kind,
                        ctx.freq_hz,
                    ),
                };
                segments.push(merged_gap);

                let k = lifted.callee_profile.locks.len();
                for j in 0..k {
                    segments.push(callee_segs[2 * j + 1].clone());
                    if j + 1 < k {
                        segments.push(callee_segs[2 * j + 2].clone());
                    }
                }
                pending_post = Some(callee_segs[2 * k].clone());
                prev_rel = Some(lifted.call_point);
                emitted_any_lock = true;
            }
        }
    }

    let tail_boundary = SegmentBoundary {
        start: prev_rel.map_or(BoundaryStart::Entry(entry), BoundaryStart::AfterPoint),
        end: BoundaryEnd::FunctionExits,
        kind: SegmentKind::PostCriticalSection,
        lock: None,
        preemptible: None,
    };
    let tail_gap = solve_segment(ctx, &tail_boundary, caveats);
    let final_post = match pending_post.take() {
        Some(post) => combine_serial_segments(
            &[&post, &tail_gap],
            SegmentKind::PostCriticalSection,
            ctx.freq_hz,
        ),
        None => tail_gap,
    };
    segments.push(final_post);
    segments
}

fn call_insn_local_cost(
    cfg: &FunctionCfg,
    call_point: LockPoint,
    freq_hz: Option<u64>,
    caveats: &[String],
) -> TaskSegmentTiming {
    let block = &cfg.graph[call_point.node];
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    let mut found = false;
    let mut partial = !caveats.is_empty();
    for insn in &block.instructions {
        if insn.address == call_point.site {
            found = true;
            if let Some(cycles) = insn.cycles {
                lo += cycles.min.max(0.0);
                hi += cycles.max.max(0.0);
            } else {
                partial = true;
            }
        }
    }
    if !found {
        partial = true;
    }
    let status = if partial {
        CfgWcetStatus::Partial
    } else {
        CfgWcetStatus::Bounded
    };
    TaskSegmentTiming {
        kind: SegmentKind::InterCriticalSection,
        lock: None,
        preemptible: None,
        status,
        bcet_cycles: Some(lo),
        wcet_cycles: Some(hi.max(lo)),
        bcet_time_ns: time_ns(lo, freq_hz),
        wcet_time_ns: time_ns(hi.max(lo), freq_hz),
    }
}

fn combine_serial_segments(
    parts: &[&TaskSegmentTiming],
    kind: SegmentKind,
    freq_hz: Option<u64>,
) -> TaskSegmentTiming {
    let mut status = CfgWcetStatus::Bounded;
    let mut bcet_sum = 0.0_f64;
    let mut wcet_sum = 0.0_f64;
    let mut has_bounds = true;

    for part in parts {
        match part.status {
            CfgWcetStatus::Unbounded => {
                return TaskSegmentTiming {
                    kind,
                    lock: None,
                    preemptible: None,
                    status: CfgWcetStatus::Unbounded,
                    bcet_cycles: None,
                    wcet_cycles: None,
                    bcet_time_ns: None,
                    wcet_time_ns: None,
                };
            }
            CfgWcetStatus::Unknown => status = CfgWcetStatus::Unknown,
            CfgWcetStatus::Partial if status == CfgWcetStatus::Bounded => {
                status = CfgWcetStatus::Partial;
            }
            _ => {}
        }
        if let (Some(lo), Some(hi)) = (part.bcet_cycles, part.wcet_cycles) {
            bcet_sum += lo.max(0.0);
            wcet_sum += hi.max(lo.max(0.0));
        } else {
            has_bounds = false;
        }
    }

    if !has_bounds {
        return TaskSegmentTiming {
            kind,
            lock: None,
            preemptible: None,
            status,
            bcet_cycles: None,
            wcet_cycles: None,
            bcet_time_ns: None,
            wcet_time_ns: None,
        };
    }

    TaskSegmentTiming {
        kind,
        lock: None,
        preemptible: None,
        status,
        bcet_cycles: Some(bcet_sum),
        wcet_cycles: Some(wcet_sum.max(bcet_sum)),
        bcet_time_ns: time_ns(bcet_sum, freq_hz),
        wcet_time_ns: time_ns(wcet_sum.max(bcet_sum), freq_hz),
    }
}

fn whole_task_segment(wcet: Option<&CfgFunctionWcet>, caveats: &[String]) -> TaskSegmentTiming {
    let status = match wcet {
        Some(w) if caveats.is_empty() => w.status,
        Some(w) if w.status == CfgWcetStatus::Bounded => CfgWcetStatus::Partial,
        Some(w) => w.status,
        None => CfgWcetStatus::Unknown,
    };
    let wcet_cycles = wcet.and_then(|w| w.cycles);
    let bcet_cycles = wcet
        .and_then(|w| w.bcet_cycles)
        .or_else(|| wcet_cycles.map(|_| 0.0))
        .map(|bcet| wcet_cycles.map_or(bcet, |w| bcet.min(w)));
    let wcet_time_ns = wcet.and_then(|w| w.time_ns);
    let bcet_time_ns = wcet
        .and_then(|w| w.bcet_time_ns)
        .map(|bcet| wcet_time_ns.map_or(bcet, |w| bcet.min(w)));
    TaskSegmentTiming {
        kind: SegmentKind::WholeTask,
        lock: None,
        preemptible: None,
        status,
        bcet_cycles,
        wcet_cycles,
        bcet_time_ns,
        wcet_time_ns,
    }
}

fn placeholder_segments(locks: &[LockResourceSpec], _caveats: &[String]) -> Vec<TaskSegmentTiming> {
    let mut out = Vec::with_capacity(2 * locks.len() + 1);
    for (idx, lock) in locks.iter().enumerate() {
        out.push(TaskSegmentTiming {
            kind: if idx == 0 {
                SegmentKind::PreCriticalSection
            } else {
                SegmentKind::InterCriticalSection
            },
            lock: None,
            preemptible: None,
            status: CfgWcetStatus::Unknown,
            bcet_cycles: None,
            wcet_cycles: None,
            bcet_time_ns: None,
            wcet_time_ns: None,
        });
        out.push(TaskSegmentTiming {
            kind: SegmentKind::CriticalSection,
            lock: Some(lock.id.clone()),
            preemptible: lock.kind.default_cs_preemptible(),
            status: CfgWcetStatus::Unknown,
            bcet_cycles: None,
            wcet_cycles: None,
            bcet_time_ns: None,
            wcet_time_ns: None,
        });
    }
    out.push(TaskSegmentTiming {
        kind: SegmentKind::PostCriticalSection,
        lock: None,
        preemptible: None,
        status: CfgWcetStatus::Unknown,
        bcet_cycles: None,
        wcet_cycles: None,
        bcet_time_ns: None,
        wcet_time_ns: None,
    });
    out
}

/// Detects paired hardware interrupt-disable/enable instructions across
/// RISC-V (`csrrc`/`csrrs` on `mstatus`/`sstatus`), `AArch64` (`msr daifset`/`daifclr`/`daif`),
/// and `x86-64` (`cli`/`sti`), emitting `LockEvent`s for functions that are not already
/// annotated by `rust-critical-section`.
#[must_use]
pub(crate) fn collect_hw_interrupt_lock_events(
    program: &ProgramCfg,
    arch: ArchKind,
    existing_locks: &[LockEvent],
) -> Vec<LockEvent> {
    let functions_with_cs: BTreeSet<FunctionId> = existing_locks
        .iter()
        .filter(|lock| {
            lock.runtime.as_str() == "rust-critical-section"
                || lock.api.contains("critical_section")
        })
        .map(|lock| lock.function.clone())
        .collect();

    let mut out = Vec::new();
    let mut used_ids = BTreeSet::new();
    for func in &program.functions {
        if functions_with_cs.contains(&func.id) || func.cfg.blocks_by_address.is_empty() {
            continue;
        }
        let mut by_mech: BTreeMap<HwIrqMechanism, Vec<(u64, LockOperation, &'static str)>> =
            BTreeMap::new();
        for &node in func.cfg.blocks_by_address.values() {
            for insn in &func.cfg.graph[node].instructions {
                if let Some((mech, op, api)) =
                    classify_hw_interrupt_insn(arch, &insn.mnemonic, &insn.operands)
                {
                    by_mech
                        .entry(mech)
                        .or_default()
                        .push((insn.address, op, api));
                }
            }
        }
        for (_, mut items) in by_mech {
            let has_acq = items
                .iter()
                .any(|(_, op, _)| matches!(op, LockOperation::Acquire | LockOperation::TryAcquire));
            let has_rel = items
                .iter()
                .any(|(_, op, _)| matches!(op, LockOperation::Release));
            if !has_acq || !has_rel {
                continue;
            }
            items.sort_by_key(|(addr, _, _)| *addr);
            for (site, op, api) in items {
                let op_str = match op {
                    LockOperation::Acquire => "acquire",
                    LockOperation::TryAcquire => "try-acquire",
                    LockOperation::Release => "release",
                };
                let base = format!("lock:0x{site:x}:{op_str}:{api}");
                let mut id = base.clone();
                let mut suffix = 1_u32;
                while !used_ids.insert(id.clone()) {
                    suffix = suffix.saturating_add(1);
                    id = format!("{base}:{suffix}");
                }
                out.push(LockEvent {
                    id: LockEventId::new(id),
                    function: func.id.clone(),
                    context: None,
                    site: Addr::new(site),
                    extent: None,
                    call_site: None,
                    runtime: RuntimeId::new("hw-interrupt-mask"),
                    api: api.to_owned(),
                    lock_kind: LockKind::Mutex,
                    operation: op,
                    inlined: false,
                    inline_depth: None,
                    confidence: Confidence::High,
                });
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum HwIrqMechanism {
    RiscvMstatus,
    RiscvSstatus,
    Aarch64Daif,
    X86InterruptFlag,
}

fn parse_u64_imm(tok: &str) -> Option<u64> {
    let trimmed = tok.trim().trim_start_matches('#');
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

fn classify_hw_interrupt_insn(
    arch: ArchKind,
    mnemonic: &str,
    operands: &str,
) -> Option<(HwIrqMechanism, LockOperation, &'static str)> {
    let lower_m = mnemonic.trim().to_ascii_lowercase();
    let lower_ops = operands.to_ascii_lowercase();
    let tokens: Vec<&str> = lower_ops
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    match arch {
        ArchKind::Riscv32 | ArchKind::Riscv64 => classify_riscv_irq_insn(&lower_m, &tokens),
        ArchKind::Aarch64 => classify_aarch64_irq_insn(&lower_m, &tokens),
        ArchKind::X86_64 => match lower_m.as_str() {
            "cli" => Some((
                HwIrqMechanism::X86InterruptFlag,
                LockOperation::Acquire,
                "x86_64::cli",
            )),
            "sti" => Some((
                HwIrqMechanism::X86InterruptFlag,
                LockOperation::Release,
                "x86_64::sti",
            )),
            _ => None,
        },
    }
}

fn classify_riscv_irq_insn(
    mnemonic: &str,
    tokens: &[&str],
) -> Option<(HwIrqMechanism, LockOperation, &'static str)> {
    if mnemonic == "csrr" {
        return None;
    }
    let (mech, csr_is_m) = if tokens.iter().any(|t| matches!(*t, "mstatus" | "0x300")) {
        (HwIrqMechanism::RiscvMstatus, true)
    } else if tokens.iter().any(|t| matches!(*t, "sstatus" | "0x100")) {
        (HwIrqMechanism::RiscvSstatus, false)
    } else {
        return None;
    };
    let src = tokens.last().copied().unwrap_or("");
    let is_zero_src = matches!(src, "zero" | "x0");
    match mnemonic {
        "csrrc" | "csrc" if !is_zero_src => Some((
            mech,
            LockOperation::Acquire,
            if csr_is_m {
                "riscv::csrrc(mstatus)"
            } else {
                "riscv::csrrc(sstatus)"
            },
        )),
        "csrrci" | "csrci" if parse_u64_imm(src).is_some_and(|v| (v & 0xa) != 0) => Some((
            mech,
            LockOperation::Acquire,
            if csr_is_m {
                "riscv::csrrc(mstatus)"
            } else {
                "riscv::csrrc(sstatus)"
            },
        )),
        "csrrs" | "csrs" if !is_zero_src => Some((
            mech,
            LockOperation::Release,
            if csr_is_m {
                "riscv::csrrs(mstatus)"
            } else {
                "riscv::csrrs(sstatus)"
            },
        )),
        "csrrsi" | "csrsi" if parse_u64_imm(src).is_some_and(|v| (v & 0xa) != 0) => Some((
            mech,
            LockOperation::Release,
            if csr_is_m {
                "riscv::csrrs(mstatus)"
            } else {
                "riscv::csrrs(sstatus)"
            },
        )),
        "csrrw" | "csrw" if !is_zero_src => Some((
            mech,
            LockOperation::Release,
            if csr_is_m {
                "riscv::csrrw(mstatus)"
            } else {
                "riscv::csrrw(sstatus)"
            },
        )),
        _ => None,
    }
}

fn classify_aarch64_irq_insn(
    mnemonic: &str,
    tokens: &[&str],
) -> Option<(HwIrqMechanism, LockOperation, &'static str)> {
    if mnemonic != "msr" || tokens.len() < 2 {
        return None;
    }
    match tokens[0] {
        "daifset" if parse_u64_imm(tokens[1]).is_some_and(|v| (v & 0x3) != 0) => Some((
            HwIrqMechanism::Aarch64Daif,
            LockOperation::Acquire,
            "aarch64::msr(daifset)",
        )),
        "daifclr" if parse_u64_imm(tokens[1]).is_some_and(|v| (v & 0x3) != 0) => Some((
            HwIrqMechanism::Aarch64Daif,
            LockOperation::Release,
            "aarch64::msr(daifclr)",
        )),
        "daif" if !matches!(tokens[1], "xzr" | "wzr") => Some((
            HwIrqMechanism::Aarch64Daif,
            LockOperation::Release,
            "aarch64::msr(daif)",
        )),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct LockPoint {
    node: NodeIndex,
    site: u64,
    end: u64,
}

#[derive(Clone, Debug)]
struct PairedLockSpan {
    spec: LockResourceSpec,
    acquire: LockPoint,
    release: LockPoint,
}

fn classify_lock_kind(event: &CfgLockEvent) -> LockSpanKind {
    if event.runtime.as_str() == "rust-critical-section"
        || event.runtime.as_str() == "hw-interrupt-mask"
        || event.api.contains("critical_section")
    {
        LockSpanKind::CriticalSection
    } else if event.lock_kind == LockKind::SpinLock
        || event.runtime.as_str() == "rust-spin"
        || event.api.contains("spin::")
    {
        LockSpanKind::SpinLock
    } else if event.lock_kind == LockKind::Semaphore {
        LockSpanKind::Semaphore
    } else {
        LockSpanKind::Mutex
    }
}

fn kinds_compatible(acquire: LockSpanKind, release: LockSpanKind) -> bool {
    acquire == release
        || matches!(
            (acquire, release),
            (LockSpanKind::Mutex, LockSpanKind::Semaphore)
                | (LockSpanKind::Semaphore, LockSpanKind::Mutex)
        )
}

fn sanitize_slug(raw: &str) -> String {
    let mut slug = String::new();
    let mut prev_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
        if slug.len() >= 28 {
            break;
        }
    }
    slug.trim_matches('_').to_owned()
}

fn lock_resource_id(function: &CfgFunction, kind: LockSpanKind, ordinal: usize) -> String {
    let tail = function
        .primary_name
        .rsplit("::")
        .next()
        .unwrap_or(&function.primary_name);
    let slug = sanitize_slug(tail);
    let fn_tag = if slug.is_empty() {
        format!("{:x}", function.address)
    } else {
        slug
    };
    let prefix = match kind {
        LockSpanKind::SpinLock => "spin",
        LockSpanKind::CriticalSection => "mutex_cs",
        LockSpanKind::Mutex => "mutex",
        LockSpanKind::Semaphore => "mutex_sem",
    };
    format!("{prefix}_{fn_tag}_{ordinal}")
}

fn block_bfs_distances(cfg: &FunctionCfg) -> BTreeMap<NodeIndex, usize> {
    let mut dist = BTreeMap::new();
    let Some(entry) = cfg.entry else {
        return dist;
    };
    let mut queue = VecDeque::new();
    dist.insert(entry, 0);
    queue.push_back(entry);
    while let Some(node) = queue.pop_front() {
        let next_d = dist[&node] + 1;
        for edge in cfg
            .graph
            .edges_directed(node, petgraph::Direction::Outgoing)
        {
            let target = edge.target();
            if let std::collections::btree_map::Entry::Vacant(entry) = dist.entry(target) {
                entry.insert(next_d);
                queue.push_back(target);
            }
        }
    }
    dist
}

fn find_containing_node(cfg: &FunctionCfg, site: u64) -> Option<NodeIndex> {
    for &node in cfg.blocks_by_address.values() {
        let block = &cfg.graph[node];
        let block_end = block.address.saturating_add(block.size);
        if (site >= block.address && site < block_end)
            || block.instructions.iter().any(|insn| insn.address == site)
        {
            return Some(node);
        }
    }
    None
}

fn collect_paired_lock_spans(
    program: &ProgramCfg,
    function: &CfgFunction,
    analysis: &CfgGraphAnalysis,
) -> (Vec<PairedLockSpan>, Vec<String>) {
    let mut caveats = Vec::new();
    let reachable: BTreeSet<BlockId> = analysis.reachable.iter().cloned().collect();
    let distances = block_bfs_distances(&function.cfg);

    let mut events: Vec<(usize, u64, &CfgLockEvent, NodeIndex)> = Vec::new();
    for event in &program.locks {
        if event.function != function.id || event.confidence == Confidence::Low {
            continue;
        }
        let Some(node) = find_containing_node(&function.cfg, event.site.get()) else {
            caveats.push(format!(
                "lock event {} at 0x{:x} has no containing basic block",
                event.api,
                event.site.get()
            ));
            continue;
        };
        if !reachable.contains(&function.cfg.graph[node].id) {
            continue;
        }
        let dist = distances.get(&node).copied().unwrap_or(usize::MAX);
        events.push((dist, event.site.get(), event, node));
    }
    events.sort_by_key(|(dist, site, event, _)| {
        let op_order = match event.operation {
            LockOperation::Acquire | LockOperation::TryAcquire => 0_u8,
            LockOperation::Release => 1_u8,
        };
        (*dist, *site, op_order, event.api.clone())
    });

    let mut spans = Vec::new();
    let mut active: Option<(LockSpanKind, &CfgLockEvent, LockPoint)> = None;
    for (_, site, event, node) in events {
        let kind = classify_lock_kind(event);
        let end = event
            .extent
            .map_or(site, cfgtime_schema::Addr::get)
            .max(site);
        let point = LockPoint { node, site, end };
        match event.operation {
            LockOperation::Acquire | LockOperation::TryAcquire => {
                if let Some((prev_kind, prev_ev, _)) = active {
                    caveats.push(format!(
                        "nested or overlapping lock acquisition ({:?} {}) inside {:?} {} at 0x{site:x}",
                        kind, event.api, prev_kind, prev_ev.api
                    ));
                } else {
                    active = Some((kind, event, point));
                }
            }
            LockOperation::Release => {
                let Some((acq_kind, acq_ev, acq_point)) = active else {
                    caveats.push(format!("unpaired lock release {} at 0x{site:x}", event.api));
                    continue;
                };
                if !kinds_compatible(acq_kind, kind) {
                    caveats.push(format!(
                        "mismatched lock release {} ({:?}) for acquisition {} ({:?})",
                        event.api, kind, acq_ev.api, acq_kind
                    ));
                    continue;
                }
                if !is_reachable_from(&function.cfg, acq_point.node, point.node)
                    || (acq_point.node == point.node && point.site < acq_point.site)
                {
                    caveats.push(format!(
                        "lock release {} at 0x{site:x} does not follow acquire at 0x{:x}",
                        event.api, acq_point.site
                    ));
                    active = None;
                    continue;
                }
                let ordinal = spans.len() + 1;
                spans.push(PairedLockSpan {
                    spec: LockResourceSpec {
                        id: lock_resource_id(function, acq_kind, ordinal),
                        kind: acq_kind,
                        api: acq_ev.api.clone(),
                        acquire_site: acq_point.site,
                        release_site: point.site,
                    },
                    acquire: acq_point,
                    release: point,
                });
                active = None;
            }
        }
    }
    if let Some((kind, event, point)) = active {
        caveats.push(format!(
            "unclosed lock acquisition {:?} ({}) at 0x{:x}",
            kind, event.api, point.site
        ));
    }
    (spans, caveats)
}

#[derive(Clone, Copy)]
enum BoundaryStart {
    Entry(NodeIndex),
    AtPoint(LockPoint),
    AfterPoint(LockPoint),
}

impl BoundaryStart {
    const fn node(self) -> NodeIndex {
        match self {
            Self::Entry(node) => node,
            Self::AtPoint(point) | Self::AfterPoint(point) => point.node,
        }
    }
}

#[derive(Clone, Copy)]
enum BoundaryEnd {
    BeforePoint(LockPoint),
    ThroughPoint(LockPoint),
    FunctionExits,
}

struct SegmentBoundary {
    start: BoundaryStart,
    end: BoundaryEnd,
    kind: SegmentKind,
    lock: Option<String>,
    preemptible: Option<bool>,
}

struct SegmentSliceContext<'a> {
    cfg: &'a FunctionCfg,
    analysis: &'a CfgGraphAnalysis,
    summaries: &'a BTreeMap<FunctionId, &'a CfgFunctionWcet>,
    loop_bounds: &'a BTreeMap<u64, u32>,
    loop_min_bounds: &'a BTreeMap<u64, u32>,
    default_loop_bound: Option<u32>,
    freq_hz: Option<u64>,
    base_status: CfgWcetStatus,
}

#[derive(Clone, Copy, Default)]
struct NodeSliceWeight {
    min: f64,
    max: f64,
}

#[allow(clippy::too_many_lines)]
fn solve_segment(
    ctx: &SegmentSliceContext<'_>,
    boundary: &SegmentBoundary,
    caveats: &[String],
) -> TaskSegmentTiming {
    let start_node = boundary.start.node();
    let end_point_node = match boundary.end {
        BoundaryEnd::BeforePoint(p) | BoundaryEnd::ThroughPoint(p) => Some(p.node),
        BoundaryEnd::FunctionExits => None,
    };

    // Collect candidate nodes reachable from start_node without traversing *past* end_point_node
    // into unrelated later regions, unless start == end.
    let forward = reachable_until(ctx.cfg, start_node, end_point_node);
    let active_nodes: BTreeSet<NodeIndex> = match boundary.end {
        BoundaryEnd::BeforePoint(p) | BoundaryEnd::ThroughPoint(p) => {
            if forward.contains(&p.node) {
                backward_to(&forward, ctx.cfg, start_node, p.node)
            } else {
                forward
            }
        }
        BoundaryEnd::FunctionExits => forward,
    };

    if active_nodes.is_empty() {
        return TaskSegmentTiming {
            kind: boundary.kind,
            lock: boundary.lock.clone(),
            preemptible: boundary.preemptible,
            status: CfgWcetStatus::Unknown,
            bcet_cycles: None,
            wcet_cycles: None,
            bcet_time_ns: None,
            wcet_time_ns: None,
        };
    }

    let mut weights: BTreeMap<NodeIndex, NodeSliceWeight> = BTreeMap::new();
    let mut partial = ctx.base_status == CfgWcetStatus::Partial || !caveats.is_empty();
    let mut unbounded = ctx.base_status == CfgWcetStatus::Unbounded;

    for &node in &active_nodes {
        let block = &ctx.cfg.graph[node];
        let (min_c, max_c, node_partial, node_unbounded) =
            node_cost_for_slice(ctx, node, block.address, boundary);
        partial |= node_partial;
        unbounded |= node_unbounded;
        weights.insert(
            node,
            NodeSliceWeight {
                min: min_c,
                max: max_c,
            },
        );
    }

    if unbounded {
        return TaskSegmentTiming {
            kind: boundary.kind,
            lock: boundary.lock.clone(),
            preemptible: boundary.preemptible,
            status: CfgWcetStatus::Unbounded,
            bcet_cycles: None,
            wcet_cycles: None,
            bcet_time_ns: None,
            wcet_time_ns: None,
        };
    }

    let exit_nodes: BTreeSet<NodeIndex> = match boundary.end {
        BoundaryEnd::BeforePoint(p) | BoundaryEnd::ThroughPoint(p) => {
            if active_nodes.contains(&p.node) {
                BTreeSet::from([p.node])
            } else {
                BTreeSet::from([start_node])
            }
        }
        BoundaryEnd::FunctionExits => active_nodes
            .iter()
            .copied()
            .filter(|node| {
                ctx.cfg
                    .graph
                    .edges_directed(*node, petgraph::Direction::Outgoing)
                    .all(|edge| !active_nodes.contains(&edge.target()))
            })
            .collect(),
    };

    let Some((bcet, wcet)) =
        solve_segment_ilp(ctx, &active_nodes, start_node, &exit_nodes, &weights)
    else {
        return TaskSegmentTiming {
            kind: boundary.kind,
            lock: boundary.lock.clone(),
            preemptible: boundary.preemptible,
            status: CfgWcetStatus::Unknown,
            bcet_cycles: None,
            wcet_cycles: None,
            bcet_time_ns: None,
            wcet_time_ns: None,
        };
    };
    let wcet_cycles = wcet.max(0.0);
    let bcet_cycles = bcet.max(0.0).min(wcet_cycles);
    let status = if partial {
        CfgWcetStatus::Partial
    } else if ctx.base_status == CfgWcetStatus::Unknown {
        CfgWcetStatus::Unknown
    } else {
        CfgWcetStatus::Bounded
    };

    TaskSegmentTiming {
        kind: boundary.kind,
        lock: boundary.lock.clone(),
        preemptible: boundary.preemptible,
        status,
        bcet_cycles: Some(bcet_cycles),
        wcet_cycles: Some(wcet_cycles),
        bcet_time_ns: time_ns(bcet_cycles, ctx.freq_hz),
        wcet_time_ns: time_ns(wcet_cycles, ctx.freq_hz),
    }
}

fn node_cost_for_slice(
    ctx: &SegmentSliceContext<'_>,
    node: NodeIndex,
    _block_addr: u64,
    boundary: &SegmentBoundary,
) -> (f64, f64, bool, bool) {
    let block = &ctx.cfg.graph[node];
    let lower_cutoff = match boundary.start {
        BoundaryStart::AtPoint(p) if p.node == node => Some((true, p.site)),
        BoundaryStart::AfterPoint(p) if p.node == node => Some((false, p.end)),
        _ => None,
    };
    let upper_cutoff = match boundary.end {
        BoundaryEnd::BeforePoint(p) if p.node == node => Some((false, p.site)),
        BoundaryEnd::ThroughPoint(p) if p.node == node => Some((true, p.end)),
        _ => None,
    };

    let full_block = lower_cutoff.is_none() && upper_cutoff.is_none();
    let addr_in_slice = |addr: u64| -> bool {
        let low_ok = match lower_cutoff {
            None => true,
            Some((true, low)) => addr >= low,
            Some((false, after)) => addr > after,
        };
        let high_ok = match upper_cutoff {
            None => true,
            Some((true, through)) => addr <= through,
            Some((false, before)) => addr < before,
        };
        low_ok && high_ok
    };

    let mut local_min = 0.0_f64;
    let mut local_max = 0.0_f64;
    let mut partial = false;
    if full_block {
        if let Some(cycles) = block.cycles {
            local_min = cycles.min.max(0.0);
            local_max = cycles.max.max(local_min);
        } else {
            partial = true;
        }
    } else {
        for insn in &block.instructions {
            if !addr_in_slice(insn.address) {
                continue;
            }
            if let Some(cycles) = insn.cycles {
                local_min += cycles.min.max(0.0);
                local_max += cycles.max.max(0.0);
            } else {
                partial = true;
            }
        }
    }

    let mut call_min = 0.0_f64;
    let mut call_max = 0.0_f64;
    let mut unbounded = false;
    for call in &block.calls {
        if call.null_target || !addr_in_slice(call.site) {
            continue;
        }
        let (c_min, c_max, c_partial, c_unbounded) = call_cost(ctx.summaries, call);
        call_min += c_min;
        call_max += c_max;
        partial |= c_partial;
        unbounded |= c_unbounded;
    }

    (
        local_min + call_min,
        local_max + call_max,
        partial,
        unbounded,
    )
}

fn call_cost(
    summaries: &BTreeMap<FunctionId, &CfgFunctionWcet>,
    call: &CfgCallSite,
) -> (f64, f64, bool, bool) {
    let mut targets = BTreeSet::new();
    if let Some(target) = &call.target_function {
        targets.insert(target.clone());
    }
    for candidate in &call.candidates {
        if let Some(target) = &candidate.target_function {
            targets.insert(target.clone());
        }
    }
    if targets.is_empty() {
        return (0.0, 0.0, true, false);
    }
    let mut partial = call.unresolved || call.heuristic;
    let mut min_cost: Option<f64> = None;
    let mut max_cost = 0.0_f64;
    for target in &targets {
        let Some(summary) = summaries.get(target) else {
            partial = true;
            continue;
        };
        match summary.status {
            CfgWcetStatus::Unbounded => return (0.0, 0.0, true, true),
            CfgWcetStatus::Unknown => {
                partial = true;
            }
            CfgWcetStatus::Bounded | CfgWcetStatus::Partial => {
                if summary.status == CfgWcetStatus::Partial {
                    partial = true;
                }
                if let Some(wcet) = summary.cycles {
                    max_cost = max_cost.max(wcet);
                }
                let bcet = summary.bcet_cycles.unwrap_or(0.0).max(0.0);
                min_cost = Some(min_cost.map_or(bcet, |cur| cur.min(bcet)));
            }
        }
    }
    let eff_min = if call.conditional || partial {
        0.0
    } else {
        min_cost.unwrap_or(0.0)
    };
    (eff_min, max_cost, partial, false)
}

#[allow(clippy::too_many_lines)]
fn solve_segment_ilp(
    ctx: &SegmentSliceContext<'_>,
    active_nodes: &BTreeSet<NodeIndex>,
    entry: NodeIndex,
    exit_nodes: &BTreeSet<NodeIndex>,
    weights: &BTreeMap<NodeIndex, NodeSliceWeight>,
) -> Option<(f64, f64)> {
    let mut vars = ProblemVariables::new();
    let mut block_vars: BTreeMap<NodeIndex, Variable> = BTreeMap::new();
    for &node in active_nodes {
        block_vars.insert(node, vars.add(good_lp::variable().integer().min(0.0)));
    }
    let mut edge_vars: BTreeMap<petgraph::stable_graph::EdgeIndex, Variable> = BTreeMap::new();
    for edge in ctx.cfg.graph.edge_references() {
        if active_nodes.contains(&edge.source())
            && active_nodes.contains(&edge.target())
            && !exit_nodes.contains(&edge.source())
        {
            edge_vars.insert(edge.id(), vars.add(good_lp::variable().integer().min(0.0)));
        }
    }
    if block_vars.len().saturating_add(edge_vars.len()) > MAX_SEGMENT_LP_VARS {
        return None;
    }

    let mut exit_vars: BTreeMap<NodeIndex, Variable> = BTreeMap::new();
    for &exit in exit_nodes {
        if active_nodes.contains(&exit) {
            exit_vars.insert(exit, vars.add(good_lp::variable().integer().min(0.0)));
        }
    }
    if exit_vars.is_empty() {
        exit_vars.insert(entry, vars.add(good_lp::variable().integer().min(0.0)));
    }

    let mut constraints = Vec::new();
    let mut total_exit = Expression::from(0.0);
    for exit_var in exit_vars.values() {
        total_exit += *exit_var;
    }
    constraints.push(constraint::eq(total_exit, 1.0));

    for (&node, &var) in &block_vars {
        let mut incoming = Expression::from(if node == entry { 1.0 } else { 0.0 });
        for edge in ctx
            .cfg
            .graph
            .edges_directed(node, petgraph::Direction::Incoming)
        {
            if let Some(&e_var) = edge_vars.get(&edge.id()) {
                incoming += e_var;
            }
        }
        constraints.push(constraint::eq(Expression::from(var) - incoming, 0.0));

        let mut outgoing = Expression::from(0.0);
        for edge in ctx
            .cfg
            .graph
            .edges_directed(node, petgraph::Direction::Outgoing)
        {
            if let Some(&e_var) = edge_vars.get(&edge.id()) {
                outgoing += e_var;
            }
        }
        if let Some(&exit_var) = exit_vars.get(&node) {
            outgoing += exit_var;
        }
        constraints.push(constraint::eq(Expression::from(var) - outgoing, 0.0));
    }

    let node_by_id: BTreeMap<BlockId, NodeIndex> = ctx
        .cfg
        .blocks_by_address
        .values()
        .map(|node| (ctx.cfg.graph[*node].id.clone(), *node))
        .collect();
    for loop_ in &ctx.analysis.loops {
        let Some(&header) = node_by_id.get(&loop_.header) else {
            continue;
        };
        if !active_nodes.contains(&header) || !block_vars.contains_key(&header) {
            continue;
        }
        let header_addr = ctx.cfg.graph[header].address;
        let bound = ctx
            .loop_bounds
            .get(&header_addr)
            .copied()
            .or(ctx.default_loop_bound)?;
        let loop_set: BTreeSet<BlockId> = loop_.blocks.iter().cloned().collect();
        let mut entry_flow = Expression::from(if header == entry { 1.0 } else { 0.0 });
        for edge in ctx
            .cfg
            .graph
            .edges_directed(header, petgraph::Direction::Incoming)
        {
            if !loop_set.contains(&ctx.cfg.graph[edge.source()].id)
                && let Some(&e_var) = edge_vars.get(&edge.id())
            {
                entry_flow += e_var;
            }
        }
        let header_var = block_vars[&header];
        constraints.push(constraint::leq(
            Expression::from(header_var) - entry_flow.clone() * f64::from(bound),
            0.0,
        ));
        if let Some(&min_bound) = ctx.loop_min_bounds.get(&header_addr)
            && min_bound > 0
            && loop_set.iter().all(|b_id| {
                node_by_id
                    .get(b_id)
                    .is_some_and(|n| active_nodes.contains(n))
            })
        {
            constraints.push(constraint::geq(
                Expression::from(header_var) - entry_flow * f64::from(min_bound),
                0.0,
            ));
        }
    }

    let mut min_obj = Expression::from(0.0);
    let mut max_obj = Expression::from(0.0);
    for (&node, &var) in &block_vars {
        let w = weights.get(&node).copied().unwrap_or_default();
        if w.min > 0.0 {
            min_obj += var * w.min;
        }
        if w.max > 0.0 {
            max_obj += var * w.max;
        }
    }

    let max_sol = vars
        .clone()
        .maximise(max_obj.clone())
        .using(good_lp::microlp)
        .with_all(constraints.clone())
        .solve()
        .ok()?;
    if !matches!(max_sol.status(), SolutionStatus::Optimal) {
        return None;
    }
    let wcet = max_sol.eval(&max_obj).max(0.0);

    let min_sol = vars
        .minimise(min_obj.clone())
        .using(good_lp::microlp)
        .with_all(constraints)
        .solve()
        .ok()?;
    if !matches!(min_sol.status(), SolutionStatus::Optimal) {
        return None;
    }
    let bcet = min_sol.eval(&min_obj).max(0.0);

    Some((bcet.min(wcet), wcet))
}

fn is_reachable_from(cfg: &FunctionCfg, from: NodeIndex, to: NodeIndex) -> bool {
    if from == to {
        return true;
    }
    let mut seen = BTreeSet::from([from]);
    let mut queue = VecDeque::from([from]);
    while let Some(node) = queue.pop_front() {
        for edge in cfg
            .graph
            .edges_directed(node, petgraph::Direction::Outgoing)
        {
            let target = edge.target();
            if target == to {
                return true;
            }
            if seen.insert(target) {
                queue.push_back(target);
            }
        }
    }
    false
}

fn reachable_until(
    cfg: &FunctionCfg,
    start: NodeIndex,
    stop_at: Option<NodeIndex>,
) -> BTreeSet<NodeIndex> {
    let mut seen = BTreeSet::from([start]);
    let mut queue = VecDeque::from([start]);
    while let Some(node) = queue.pop_front() {
        if stop_at == Some(node) && node != start {
            continue;
        }
        for edge in cfg
            .graph
            .edges_directed(node, petgraph::Direction::Outgoing)
        {
            let target = edge.target();
            if seen.insert(target) {
                queue.push_back(target);
            }
        }
    }
    seen
}

fn backward_to(
    forward: &BTreeSet<NodeIndex>,
    cfg: &FunctionCfg,
    start: NodeIndex,
    end: NodeIndex,
) -> BTreeSet<NodeIndex> {
    if !forward.contains(&end) {
        return forward.clone();
    }
    let mut seen = BTreeSet::from([end]);
    let mut queue = VecDeque::from([end]);
    while let Some(node) = queue.pop_front() {
        if node == start {
            continue;
        }
        for edge in cfg
            .graph
            .edges_directed(node, petgraph::Direction::Incoming)
        {
            let src = edge.source();
            if forward.contains(&src) && seen.insert(src) {
                queue.push_back(src);
            }
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use cfgtime_schema::{
        Addr, Confidence, CostRange, FunctionId, FunctionKind, Language, LockEvent, LockEventId,
        LockKind, LockOperation, RuntimeId,
    };

    use super::{
        LockSpanKind, SegmentKind, collect_hw_interrupt_lock_events, slice_function_by_locks,
    };
    use crate::cfg::{
        CfgBlockDraft, CfgEdgeDraft, CfgEdgeKind, CfgFlowFactsInfo, CfgFunction, CfgFunctionWcet,
        CfgInstruction, CfgLockEvent, CfgLoopBoundInfo, CfgTerminator, CfgWcetInfo, CfgWcetStatus,
        FunctionCfg, ProgramCfg,
    };
    use crate::loader::ArchKind;

    fn insn(address: u64, terminator: CfgTerminator, cycles: f64) -> CfgInstruction {
        CfgInstruction {
            address,
            size: 4,
            bytes: vec![0; 4],
            mnemonic: "nop".to_owned(),
            operands: String::new(),
            text: "nop".to_owned(),
            is_call: terminator == CfgTerminator::Call,
            is_jump: false,
            is_return: terminator == CfgTerminator::Return,
            is_conditional: false,
            direct_target: None,
            indirect: None,
            memory_accesses: Vec::new(),
            cycles: Some(CostRange::exact(cycles)),
            source: None,
        }
    }

    fn single_insn_block(address: u64, terminator: CfgTerminator, cycles: f64) -> CfgBlockDraft {
        CfgBlockDraft {
            address,
            size: 4,
            instructions: vec![insn(address, terminator, cycles)],
            calls: Vec::new(),
            cycles: Some(CostRange::exact(cycles)),
            terminator,
        }
    }

    fn edge(from: u64, to: u64, kind: CfgEdgeKind) -> CfgEdgeDraft {
        CfgEdgeDraft {
            from,
            to,
            kind,
            site: from,
            conditional: false,
        }
    }

    fn make_program(
        blocks: Vec<CfgBlockDraft>,
        edges: Vec<CfgEdgeDraft>,
        locks: Vec<CfgLockEvent>,
    ) -> ProgramCfg {
        let cfg = FunctionCfg::build(blocks, edges, Some(0x1000));
        let mut fn_item = CfgFunction {
            id: FunctionId::new("fn:0x1000"),
            primary_name: "app::sensor_task".to_owned(),
            demangled_name: None,
            symbols: Vec::new(),
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: 0x1000,
            size: 0x40,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg,
            wcet: Some(CfgFunctionWcet {
                status: CfgWcetStatus::Bounded,
                cycles: Some(25.0),
                bcet_cycles: Some(20.0),
                time_ns: Some(250.0),
                bcet_time_ns: Some(200.0),
                path: Vec::new(),
                reason: None,
                unresolved_calls: 0,
                external_calls: 0,
                ipet: None,
            }),
        };
        fn_item.cfg.entry = fn_item.cfg.blocks_by_address.get(&0x1000).copied();
        let mut program = ProgramCfg::new(vec![fn_item]);
        program.locks = locks;
        program.wcet = Some(CfgWcetInfo {
            model: "cfg-ipet".to_owned(),
            default_loop_bound: Some(4),
            max_states: 128,
            frequency_hz: Some(100_000_000),
            solver: Some("microlp".to_owned()),
            flow_facts: Some(CfgFlowFactsInfo {
                source: "test".to_owned(),
                default_loop_bound: Some(4),
                bound_nonterminating_loops: false,
                loops: Vec::<CfgLoopBoundInfo>::new(),
                branches: Vec::new(),
                calls: Vec::new(),
                conflicts: Vec::new(),
            }),
            functions_analyzed: 1,
            functions_partial: 0,
            functions_unbounded: 0,
            functions_unknown: 0,
            roots: Vec::new(),
            caveats: Vec::new(),
        });
        program
    }

    fn lock_event(
        site: u64,
        runtime: &str,
        api: &str,
        kind: LockKind,
        op: LockOperation,
    ) -> CfgLockEvent {
        CfgLockEvent {
            function: FunctionId::new("fn:0x1000"),
            site: Addr::from(site),
            extent: None,
            call_site: None,
            runtime: RuntimeId::new(runtime),
            api: api.to_owned(),
            lock_kind: kind,
            operation: op,
            inlined: false,
            inline_depth: None,
            confidence: Confidence::High,
        }
    }

    #[test]
    fn unsegmented_task_emits_single_whole_segment() {
        let program = make_program(
            vec![single_insn_block(0x1000, CfgTerminator::Return, 20.0)],
            Vec::new(),
            Vec::new(),
        );
        let profile = slice_function_by_locks(&program, &program.functions[0]);
        assert_eq!(profile.locks, Vec::new());
        assert_eq!(profile.segments.len(), 1);
        assert_eq!(profile.segments[0].kind, SegmentKind::WholeTask);
        assert_eq!(profile.segments[0].bcet_cycles, Some(20.0));
        assert_eq!(profile.segments[0].wcet_cycles, Some(25.0));
    }

    #[test]
    fn single_critical_section_emits_three_segments_with_nonpreemptible_cs() {
        let program = make_program(
            vec![
                single_insn_block(0x1000, CfgTerminator::Fallthrough, 3.0),
                single_insn_block(0x1004, CfgTerminator::Fallthrough, 2.0), // acq
                single_insn_block(0x1008, CfgTerminator::Fallthrough, 7.0), // body
                single_insn_block(0x100c, CfgTerminator::Fallthrough, 2.0), // rel
                single_insn_block(0x1010, CfgTerminator::Return, 6.0),
            ],
            vec![
                edge(0x1000, 0x1004, CfgEdgeKind::Fallthrough),
                edge(0x1004, 0x1008, CfgEdgeKind::Fallthrough),
                edge(0x1008, 0x100c, CfgEdgeKind::Fallthrough),
                edge(0x100c, 0x1010, CfgEdgeKind::Fallthrough),
            ],
            vec![
                lock_event(
                    0x1004,
                    "rust-critical-section",
                    "critical_section::acquire",
                    LockKind::Other,
                    LockOperation::Acquire,
                ),
                lock_event(
                    0x100c,
                    "rust-critical-section",
                    "critical_section::release",
                    LockKind::Other,
                    LockOperation::Release,
                ),
            ],
        );
        let profile = slice_function_by_locks(&program, &program.functions[0]);
        assert_eq!(profile.locks.len(), 1);
        assert_eq!(profile.locks[0].kind, LockSpanKind::CriticalSection);
        assert_eq!(profile.segments.len(), 3);
        assert_eq!(profile.segments[0].kind, SegmentKind::PreCriticalSection);
        assert_eq!(profile.segments[0].wcet_cycles, Some(3.0));
        assert_eq!(profile.segments[0].preemptible, None);
        assert_eq!(profile.segments[1].kind, SegmentKind::CriticalSection);
        assert_eq!(profile.segments[1].wcet_cycles, Some(11.0));
        assert_eq!(profile.segments[1].preemptible, Some(false));
        assert_eq!(profile.segments[2].kind, SegmentKind::PostCriticalSection);
        assert_eq!(profile.segments[2].wcet_cycles, Some(6.0));
    }

    #[test]
    fn intra_block_spinlock_splits_block_instructions_into_three_segments() {
        let block = CfgBlockDraft {
            address: 0x1000,
            size: 16,
            instructions: vec![
                insn(0x1000, CfgTerminator::Fallthrough, 4.0),
                insn(0x1004, CfgTerminator::Call, 2.0), // acq
                insn(0x1008, CfgTerminator::Call, 5.0), // rel
                insn(0x100c, CfgTerminator::Return, 3.0),
            ],
            calls: Vec::new(),
            cycles: Some(CostRange::exact(14.0)),
            terminator: CfgTerminator::Return,
        };
        let program = make_program(
            vec![block],
            Vec::new(),
            vec![
                lock_event(
                    0x1004,
                    "rust-spin",
                    "spin::Mutex::lock",
                    LockKind::SpinLock,
                    LockOperation::Acquire,
                ),
                lock_event(
                    0x1008,
                    "rust-spin",
                    "spin::MutexGuard::drop",
                    LockKind::SpinLock,
                    LockOperation::Release,
                ),
            ],
        );
        let profile = slice_function_by_locks(&program, &program.functions[0]);
        assert_eq!(profile.locks.len(), 1);
        assert_eq!(profile.locks[0].kind, LockSpanKind::SpinLock);
        assert!(profile.locks[0].id.starts_with("spin_"));
        assert_eq!(profile.segments.len(), 3);
        assert_eq!(profile.segments[0].wcet_cycles, Some(4.0));
        assert_eq!(profile.segments[1].wcet_cycles, Some(7.0));
        assert_eq!(profile.segments[1].preemptible, Some(false));
        assert_eq!(profile.segments[2].wcet_cycles, Some(3.0));
    }

    #[test]
    fn two_sequential_locks_produce_five_segments() {
        let program = make_program(
            vec![
                single_insn_block(0x1000, CfgTerminator::Fallthrough, 2.0),
                single_insn_block(0x1004, CfgTerminator::Fallthrough, 5.0), // lock1
                single_insn_block(0x1008, CfgTerminator::Fallthrough, 4.0),
                single_insn_block(0x100c, CfgTerminator::Fallthrough, 6.0), // lock2
                single_insn_block(0x1010, CfgTerminator::Return, 3.0),
            ],
            vec![
                edge(0x1000, 0x1004, CfgEdgeKind::Fallthrough),
                edge(0x1004, 0x1008, CfgEdgeKind::Fallthrough),
                edge(0x1008, 0x100c, CfgEdgeKind::Fallthrough),
                edge(0x100c, 0x1010, CfgEdgeKind::Fallthrough),
            ],
            vec![
                lock_event(
                    0x1004,
                    "rust-embassy-sync",
                    "embassy_sync::Mutex::lock",
                    LockKind::Mutex,
                    LockOperation::Acquire,
                ),
                lock_event(
                    0x1004,
                    "rust-embassy-sync",
                    "embassy_sync::MutexGuard::drop",
                    LockKind::Mutex,
                    LockOperation::Release,
                ),
                lock_event(
                    0x100c,
                    "rust-spin",
                    "spin::Mutex::lock",
                    LockKind::SpinLock,
                    LockOperation::Acquire,
                ),
                lock_event(
                    0x100c,
                    "rust-spin",
                    "spin::MutexGuard::drop",
                    LockKind::SpinLock,
                    LockOperation::Release,
                ),
            ],
        );
        let profile = slice_function_by_locks(&program, &program.functions[0]);
        assert_eq!(profile.locks.len(), 2);
        assert_eq!(profile.segments.len(), 5);
        assert_eq!(profile.segments[0].kind, SegmentKind::PreCriticalSection);
        assert_eq!(profile.segments[1].kind, SegmentKind::CriticalSection);
        assert_eq!(profile.segments[2].kind, SegmentKind::InterCriticalSection);
        assert_eq!(profile.segments[3].kind, SegmentKind::CriticalSection);
        assert_eq!(profile.segments[4].kind, SegmentKind::PostCriticalSection);
        assert_eq!(profile.segments[1].wcet_cycles, Some(5.0));
        assert_eq!(profile.segments[1].preemptible, None);
        assert_eq!(profile.segments[3].wcet_cycles, Some(6.0));
        assert_eq!(profile.segments[3].preemptible, Some(false));
    }

    fn hw_insn(address: u64, mnemonic: &str, operands: &str, cycles: f64) -> CfgInstruction {
        CfgInstruction {
            address,
            size: 4,
            bytes: vec![0; 4],
            mnemonic: mnemonic.to_owned(),
            operands: operands.to_owned(),
            text: format!("{mnemonic} {operands}"),
            is_call: false,
            is_jump: false,
            is_return: false,
            is_conditional: false,
            direct_target: None,
            indirect: None,
            memory_accesses: Vec::new(),
            cycles: Some(CostRange::exact(cycles)),
            source: None,
        }
    }

    #[test]
    fn collects_and_slices_paired_hw_interrupt_disable_enable_instructions() {
        // RISC-V paired csrrci/csrrsi (with csrr & csrrs zero ignored) -> 3 segments.
        let mut rv_prog = make_program(
            vec![CfgBlockDraft {
                address: 0x1000,
                size: 20,
                instructions: vec![
                    hw_insn(0x1000, "csrr", "t0, mstatus", 1.0),
                    hw_insn(0x1004, "csrrci", "t0, mstatus, 8", 2.0),
                    hw_insn(0x1008, "addi", "a0, a0, 1", 5.0),
                    hw_insn(0x100c, "csrrs", "t1, mstatus, zero", 1.0),
                    hw_insn(0x1010, "csrrsi", "zero, mstatus, 8", 2.0),
                    insn(0x1014, CfgTerminator::Return, 3.0),
                ],
                calls: Vec::new(),
                cycles: Some(CostRange::exact(14.0)),
                terminator: CfgTerminator::Return,
            }],
            Vec::new(),
            Vec::new(),
        );
        let rv_locks = collect_hw_interrupt_lock_events(&rv_prog, ArchKind::Riscv64, &[]);
        assert_eq!(rv_locks.len(), 2);
        rv_prog.locks = rv_locks
            .iter()
            .map(|l| {
                lock_event(
                    l.site.get(),
                    l.runtime.as_str(),
                    &l.api,
                    l.lock_kind,
                    l.operation,
                )
            })
            .collect();
        let rv_slice = slice_function_by_locks(&rv_prog, &rv_prog.functions[0]);
        assert_eq!(rv_slice.locks.len(), 1);
        assert_eq!(rv_slice.locks[0].kind, LockSpanKind::CriticalSection);
        assert_eq!(rv_slice.segments.len(), 3);
        assert_eq!(rv_slice.segments[0].wcet_cycles, Some(1.0));
        assert_eq!(rv_slice.segments[1].preemptible, Some(false));
        assert_eq!(rv_slice.segments[1].wcet_cycles, Some(10.0));
        assert_eq!(rv_slice.segments[2].wcet_cycles, Some(3.0));

        // AArch64 paired msr daifset #2 / msr daifclr #2.
        let aa_prog = make_program(
            vec![CfgBlockDraft {
                address: 0x1000,
                size: 12,
                instructions: vec![
                    hw_insn(0x1000, "msr", "daifset, #2", 2.0),
                    hw_insn(0x1004, "add", "x0, x0, #1", 4.0),
                    hw_insn(0x1008, "msr", "daifclr, #2", 2.0),
                ],
                calls: Vec::new(),
                cycles: Some(CostRange::exact(8.0)),
                terminator: CfgTerminator::Return,
            }],
            Vec::new(),
            Vec::new(),
        );
        let aa_locks = collect_hw_interrupt_lock_events(&aa_prog, ArchKind::Aarch64, &[]);
        assert_eq!(aa_locks.len(), 2);

        // x86-64 unpaired `cli` emits 0; duplicate rust-critical-section skips hw detection.
        let x86_unpaired = make_program(
            vec![CfgBlockDraft {
                address: 0x1000,
                size: 4,
                instructions: vec![hw_insn(0x1000, "cli", "", 1.0)],
                calls: Vec::new(),
                cycles: Some(CostRange::exact(1.0)),
                terminator: CfgTerminator::Return,
            }],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            collect_hw_interrupt_lock_events(&x86_unpaired, ArchKind::X86_64, &[]),
            Vec::new()
        );
        assert_eq!(
            collect_hw_interrupt_lock_events(
                &rv_prog,
                ArchKind::Riscv64,
                &[LockEvent {
                    id: LockEventId::new("lock:cs"),
                    function: FunctionId::new("fn:0x1000"),
                    context: None,
                    site: Addr::new(0x1004),
                    extent: None,
                    call_site: None,
                    runtime: RuntimeId::new("rust-critical-section"),
                    api: "critical_section::acquire".to_owned(),
                    lock_kind: LockKind::Other,
                    operation: LockOperation::Acquire,
                    inlined: false,
                    inline_depth: None,
                    confidence: Confidence::High,
                }],
            ),
            Vec::new()
        );
    }

    fn make_fn_with_blocks(
        id: &str,
        name: &str,
        addr: u64,
        blocks: Vec<CfgBlockDraft>,
        edges: Vec<CfgEdgeDraft>,
        wcet_cycles: f64,
    ) -> CfgFunction {
        let mut cfg = FunctionCfg::build(blocks, edges, Some(addr));
        cfg.entry = cfg.blocks_by_address.get(&addr).copied();
        CfgFunction {
            id: FunctionId::new(id),
            primary_name: name.to_owned(),
            demangled_name: None,
            symbols: Vec::new(),
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: addr,
            size: 0x40,
            section: ".text".to_owned(),
            source: None,
            inline_frames: Vec::new(),
            noreturn: None,
            cfg,
            wcet: Some(CfgFunctionWcet {
                status: CfgWcetStatus::Bounded,
                cycles: Some(wcet_cycles),
                bcet_cycles: Some(wcet_cycles),
                time_ns: None,
                bcet_time_ns: None,
                path: Vec::new(),
                reason: None,
                unresolved_calls: 0,
                external_calls: 0,
                ipet: None,
            }),
        }
    }

    fn call_site(site: u64, target_addr: u64, target_id: &str) -> crate::cfg::CfgCallSite {
        crate::cfg::CfgCallSite {
            site,
            target: Some(target_addr),
            target_function: Some(FunctionId::new(target_id)),
            direct: true,
            tail: false,
            conditional: false,
            heuristic: false,
            unresolved: false,
            null_target: false,
            noreturn: false,
            candidates: Vec::new(),
        }
    }

    fn cs_lock_pair(fn_id: &str, acq_site: u64, rel_site: u64) -> Vec<CfgLockEvent> {
        vec![
            CfgLockEvent {
                function: FunctionId::new(fn_id),
                ..lock_event(
                    acq_site,
                    "rust-critical-section",
                    "critical_section::acquire",
                    LockKind::Other,
                    LockOperation::Acquire,
                )
            },
            CfgLockEvent {
                function: FunctionId::new(fn_id),
                ..lock_event(
                    rel_site,
                    "rust-critical-section",
                    "critical_section::release",
                    LockKind::Other,
                    LockOperation::Release,
                )
            },
        ]
    }

    fn linear_caller_fn(
        id: &str,
        name: &str,
        base: u64,
        pre: f64,
        target: (u64, &str),
        post: f64,
        total_wcet: f64,
    ) -> CfgFunction {
        let mut mid = single_insn_block(base + 4, CfgTerminator::Call, 1.0);
        mid.calls.push(call_site(base + 4, target.0, target.1));
        make_fn_with_blocks(
            id,
            name,
            base,
            vec![
                single_insn_block(base, CfgTerminator::Fallthrough, pre),
                mid,
                single_insn_block(base + 8, CfgTerminator::Return, post),
            ],
            vec![
                edge(base, base + 4, CfgEdgeKind::Fallthrough),
                edge(base + 4, base + 8, CfgEdgeKind::Fallthrough),
            ],
            total_wcet,
        )
    }

    #[test]
    fn lifts_interprocedural_locks_two_levels_and_shares_resource_id_without_double_counting() {
        let helper_leaf = make_fn_with_blocks(
            "fn:leaf",
            "app::ring_push",
            0x3000,
            vec![
                single_insn_block(0x3000, CfgTerminator::Fallthrough, 2.0),
                single_insn_block(0x3004, CfgTerminator::Fallthrough, 1.0),
                single_insn_block(0x3008, CfgTerminator::Fallthrough, 4.0),
                single_insn_block(0x300c, CfgTerminator::Fallthrough, 1.0),
                single_insn_block(0x3010, CfgTerminator::Return, 3.0),
            ],
            vec![
                edge(0x3000, 0x3004, CfgEdgeKind::Fallthrough),
                edge(0x3004, 0x3008, CfgEdgeKind::Fallthrough),
                edge(0x3008, 0x300c, CfgEdgeKind::Fallthrough),
                edge(0x300c, 0x3010, CfgEdgeKind::Fallthrough),
            ],
            11.0,
        );
        let helper_mid = linear_caller_fn(
            "fn:mid",
            "app::mid_wrapper",
            0x2000,
            5.0,
            (0x3000, "fn:leaf"),
            7.0,
            24.0,
        );
        let task_producer = linear_caller_fn(
            "fn:producer",
            "app::task_producer",
            0x1000,
            3.0,
            (0x2000, "fn:mid"),
            4.0,
            32.0,
        );
        let task_consumer = linear_caller_fn(
            "fn:consumer",
            "app::task_consumer",
            0x4000,
            6.0,
            (0x3000, "fn:leaf"),
            8.0,
            26.0,
        );

        let mut program =
            ProgramCfg::new(vec![task_producer, task_consumer, helper_mid, helper_leaf]);
        program.locks = cs_lock_pair("fn:leaf", 0x3004, 0x300c);

        let prod_fn = program
            .functions
            .iter()
            .find(|f| f.id.as_str() == "fn:producer")
            .unwrap();
        let cons_fn = program
            .functions
            .iter()
            .find(|f| f.id.as_str() == "fn:consumer")
            .unwrap();
        let prod_slice = slice_function_by_locks(&program, prod_fn);
        let cons_slice = slice_function_by_locks(&program, cons_fn);
        assert_eq!(prod_slice.locks.len(), 1);
        assert_eq!(cons_slice.locks.len(), 1);
        assert_eq!(prod_slice.locks[0].id, cons_slice.locks[0].id);

        assert_eq!(prod_slice.segments.len(), 3);
        assert_eq!(prod_slice.segments[0].wcet_cycles, Some(12.0));
        assert_eq!(prod_slice.segments[1].kind, SegmentKind::CriticalSection);
        assert_eq!(prod_slice.segments[1].preemptible, Some(false));
        assert_eq!(prod_slice.segments[1].wcet_cycles, Some(6.0));
        assert_eq!(prod_slice.segments[2].wcet_cycles, Some(14.0));
    }

    #[test]
    fn skips_lifted_callee_locks_in_loops_and_mutually_exclusive_branches_with_caveats() {
        let leaf = make_fn_with_blocks(
            "fn:leaf",
            "app::lock_helper",
            0x3000,
            vec![
                single_insn_block(0x3000, CfgTerminator::Fallthrough, 1.0),
                single_insn_block(0x3004, CfgTerminator::Return, 1.0),
            ],
            vec![edge(0x3000, 0x3004, CfgEdgeKind::Fallthrough)],
            2.0,
        );
        let mut loop_call = single_insn_block(0x1004, CfgTerminator::Branch, 1.0);
        loop_call.calls.push(call_site(0x1004, 0x3000, "fn:leaf"));
        let loop_caller = make_fn_with_blocks(
            "fn:loop_caller",
            "app::loop_caller",
            0x1000,
            vec![
                single_insn_block(0x1000, CfgTerminator::Fallthrough, 1.0),
                loop_call,
                single_insn_block(0x1008, CfgTerminator::Return, 2.0),
            ],
            vec![
                edge(0x1000, 0x1004, CfgEdgeKind::Fallthrough),
                edge(0x1004, 0x1004, CfgEdgeKind::Branch),
                edge(0x1004, 0x1008, CfgEdgeKind::Fallthrough),
            ],
            10.0,
        );

        let mut left_arm = single_insn_block(0x5004, CfgTerminator::Call, 1.0);
        left_arm.calls.push(call_site(0x5004, 0x3000, "fn:leaf"));
        let mut right_arm = single_insn_block(0x5008, CfgTerminator::Call, 1.0);
        right_arm.calls.push(call_site(0x5008, 0x3000, "fn:leaf"));
        let branch_caller = make_fn_with_blocks(
            "fn:branch_caller",
            "app::branch_caller",
            0x5000,
            vec![
                single_insn_block(0x5000, CfgTerminator::Branch, 1.0),
                left_arm,
                right_arm,
                single_insn_block(0x500c, CfgTerminator::Return, 2.0),
            ],
            vec![
                edge(0x5000, 0x5004, CfgEdgeKind::Fallthrough),
                edge(0x5000, 0x5008, CfgEdgeKind::Branch),
                edge(0x5004, 0x500c, CfgEdgeKind::Jump),
                edge(0x5008, 0x500c, CfgEdgeKind::Fallthrough),
            ],
            6.0,
        );

        let mut program = ProgramCfg::new(vec![loop_caller, branch_caller, leaf]);
        program.locks = cs_lock_pair("fn:leaf", 0x3000, 0x3004);

        let loop_profile = slice_function_by_locks(&program, &program.functions[0]);
        assert_eq!(loop_profile.locks, Vec::new());
        assert_eq!(loop_profile.segments.len(), 1);
        assert!(
            loop_profile
                .caveats
                .iter()
                .any(|c| c.contains("inside a loop")),
            "expected loop caveat, got {:?}",
            loop_profile.caveats
        );

        let branch_fn = program
            .functions
            .iter()
            .find(|f| f.id.as_str() == "fn:branch_caller")
            .unwrap();
        let branch_profile = slice_function_by_locks(&program, branch_fn);
        assert_eq!(branch_profile.locks.len(), 1);
        assert!(
            branch_profile
                .caveats
                .iter()
                .any(|c| c.contains("mutually exclusive")),
            "expected mutually exclusive branch caveat, got {:?}",
            branch_profile.caveats
        );
    }
}
