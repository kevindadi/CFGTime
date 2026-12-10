//! Worst-case call-stack depth analysis over `value_ai` frame profiles and the
//! interprocedural call graph.

use std::collections::{BTreeMap, BTreeSet};

use cfgtime_schema::{FunctionId, FunctionKind};

use crate::arch::DecodedInsn;
use crate::cfg::{
    CfgCallEdge, CfgFunction, CfgFunctionStackUsage, CfgRootKind, CfgRootStackUsage,
    CfgStackUsageInfo, CfgWcetStatus, ProgramCfg,
};
use crate::loader::{ArchKind, Image};
use crate::value_ai::{self, FunctionStackProfile};

#[derive(Clone, Debug)]
struct SolvedDepth {
    status: CfgWcetStatus,
    worst_case_bytes: Option<u64>,
    call_chain: Vec<String>,
    reason: Option<String>,
}

struct StackSolver<'a> {
    arch: ArchKind,
    functions: BTreeMap<&'a FunctionId, &'a CfgFunction>,
    calls_by_caller: BTreeMap<&'a FunctionId, Vec<&'a CfgCallEdge>>,
    profiles: &'a BTreeMap<FunctionId, FunctionStackProfile>,
    memo: BTreeMap<FunctionId, SolvedDepth>,
    visiting: BTreeSet<FunctionId>,
}

impl<'a> StackSolver<'a> {
    fn new(
        program: &'a ProgramCfg,
        arch: ArchKind,
        profiles: &'a BTreeMap<FunctionId, FunctionStackProfile>,
    ) -> Self {
        let functions = program
            .functions
            .iter()
            .map(|func| (&func.id, func))
            .collect();
        let mut calls_by_caller: BTreeMap<&'a FunctionId, Vec<&'a CfgCallEdge>> = BTreeMap::new();
        for edge in &program.calls {
            calls_by_caller.entry(&edge.caller).or_default().push(edge);
        }
        Self {
            arch,
            functions,
            calls_by_caller,
            profiles,
            memo: BTreeMap::new(),
            visiting: BTreeSet::new(),
        }
    }

    fn solve(&mut self, id: &FunctionId) -> SolvedDepth {
        if let Some(cached) = self.memo.get(id) {
            return cached.clone();
        }
        if !self.visiting.insert(id.clone()) {
            let name = self
                .functions
                .get(id)
                .map_or_else(|| id.as_str().to_owned(), |func| func.primary_name.clone());
            return SolvedDepth {
                status: CfgWcetStatus::Unbounded,
                worst_case_bytes: None,
                call_chain: vec![name],
                reason: Some("recursive call cycle".to_owned()),
            };
        }

        let solved = self.solve_uncached(id);
        self.visiting.remove(id);
        if solved.status != CfgWcetStatus::Unbounded
            || solved.reason.as_deref() != Some("recursive call cycle")
        {
            self.memo.insert(id.clone(), solved.clone());
        }
        solved
    }

    fn solve_uncached(&mut self, id: &FunctionId) -> SolvedDepth {
        let Some(&func) = self.functions.get(id) else {
            return SolvedDepth {
                status: CfgWcetStatus::Partial,
                worst_case_bytes: Some(0),
                call_chain: vec![id.as_str().to_owned()],
                reason: Some("missing function record".to_owned()),
            };
        };

        if func.kind == FunctionKind::External || func.cfg.blocks_by_address.is_empty() {
            return SolvedDepth {
                status: CfgWcetStatus::Partial,
                worst_case_bytes: Some(0),
                call_chain: vec![func.primary_name.clone()],
                reason: Some("external or bodyless callee".to_owned()),
            };
        }

        let Some(profile) = self.profiles.get(id) else {
            return SolvedDepth {
                status: CfgWcetStatus::Partial,
                worst_case_bytes: Some(0),
                call_chain: vec![func.primary_name.clone()],
                reason: Some("unavailable stack profile".to_owned()),
            };
        };

        if profile.sp_unbounded {
            return SolvedDepth {
                status: CfgWcetStatus::Unbounded,
                worst_case_bytes: None,
                call_chain: vec![func.primary_name.clone()],
                reason: Some("dynamic or unresolvable stack-pointer adjustment".to_owned()),
            };
        }

        let mut best_depth = profile.local_max_bytes;
        let mut best_chain = vec![func.primary_name.clone()];
        let mut partial_reasons = Vec::new();

        let edges = self.calls_by_caller.get(id).cloned().unwrap_or_default();
        for edge in edges {
            if let Some(unbounded) = self.evaluate_outgoing_edge(
                &func.primary_name,
                profile,
                edge,
                &mut best_depth,
                &mut best_chain,
                &mut partial_reasons,
            ) {
                return unbounded;
            }
        }

        let (status, reason) = if partial_reasons.is_empty() {
            (CfgWcetStatus::Bounded, None)
        } else {
            (CfgWcetStatus::Partial, Some(partial_reasons.join("; ")))
        };

        SolvedDepth {
            status,
            worst_case_bytes: Some(best_depth),
            call_chain: best_chain,
            reason,
        }
    }

    fn evaluate_outgoing_edge(
        &mut self,
        caller_name: &str,
        profile: &FunctionStackProfile,
        edge: &CfgCallEdge,
        best_depth: &mut u64,
        best_chain: &mut Vec<String>,
        partial_reasons: &mut Vec<String>,
    ) -> Option<SolvedDepth> {
        if edge.unresolved {
            partial_reasons.push(format!("unresolved call at 0x{:x}", edge.site.get()));
            return None;
        }
        let call_push = match (edge.tail, self.arch) {
            (false, ArchKind::X86_64) => 8_u64,
            _ => 0_u64,
        };
        let pre_call_depth = match profile.call_site_depths.get(&edge.site.get()).copied() {
            Some(Some(depth)) => depth,
            Some(None) => {
                return Some(SolvedDepth {
                    status: CfgWcetStatus::Unbounded,
                    worst_case_bytes: None,
                    call_chain: vec![caller_name.to_owned()],
                    reason: Some(format!(
                        "unbounded stack pointer at call site 0x{:x}",
                        edge.site.get()
                    )),
                });
            }
            None => profile.local_max_bytes,
        };

        let mut targets = Vec::new();
        if let Some(callee) = &edge.callee {
            targets.push(callee.clone());
        } else {
            targets.extend(edge.candidates.iter().cloned());
        }
        if targets.is_empty() {
            partial_reasons.push(format!("call without target at 0x{:x}", edge.site.get()));
            return None;
        }

        for target in targets {
            let sub = self.solve(&target);
            if sub.status == CfgWcetStatus::Unbounded {
                let mut chain = vec![caller_name.to_owned()];
                chain.extend(sub.call_chain);
                return Some(SolvedDepth {
                    status: CfgWcetStatus::Unbounded,
                    worst_case_bytes: None,
                    call_chain: chain,
                    reason: sub.reason,
                });
            }
            if sub.status != CfgWcetStatus::Bounded
                && let Some(reason) = sub.reason
                && !partial_reasons.contains(&reason)
            {
                partial_reasons.push(reason);
            }
            if let Some(sub_bytes) = sub.worst_case_bytes {
                let candidate = pre_call_depth
                    .saturating_add(call_push)
                    .saturating_add(sub_bytes);
                if candidate >= *best_depth {
                    *best_depth = candidate;
                    let mut chain = vec![caller_name.to_owned()];
                    chain.extend(sub.call_chain);
                    *best_chain = chain;
                }
            }
        }
        None
    }
}

/// Computes worst-case call-stack depth bounds per function and per execution
/// root using `value_ai` SP profiles and interprocedural call edges.
#[must_use]
pub(crate) fn analyze_program(
    program: &ProgramCfg,
    image: &Image,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
) -> CfgStackUsageInfo {
    let profiles = value_ai::collect_function_stack_profiles(program, image, decoded_by_fn);
    let mut solver = StackSolver::new(program, image.arch, &profiles);

    let mut function_usages = Vec::new();
    for func in &program.functions {
        if func.kind == FunctionKind::External || func.cfg.blocks_by_address.is_empty() {
            continue;
        }
        let local_bytes = profiles
            .get(&func.id)
            .map_or(0, |profile| profile.local_max_bytes);
        let depth = solver.solve(&func.id);
        function_usages.push(CfgFunctionStackUsage {
            function: func.id.clone(),
            name: func.primary_name.clone(),
            status: depth.status,
            local_bytes,
            worst_case_bytes: depth.worst_case_bytes,
            call_chain: depth.call_chain,
            reason: depth.reason,
        });
    }

    let mut seen_roots = BTreeSet::new();
    let mut root_usages = Vec::new();
    for root in &program.roots {
        if !seen_roots.insert(root.function.clone()) {
            continue;
        }
        let depth = solver.solve(&root.function);
        let name = root.name.clone().unwrap_or_else(|| {
            program
                .functions
                .iter()
                .find(|func| func.id == root.function)
                .map_or_else(
                    || root.function.as_str().to_owned(),
                    |func| func.primary_name.clone(),
                )
        });
        root_usages.push(CfgRootStackUsage {
            root_function: root.function.clone(),
            kind: root.kind,
            name,
            status: depth.status,
            worst_case_bytes: depth.worst_case_bytes,
            call_chain: depth.call_chain,
            reason: depth.reason,
        });
    }

    let max_root_bytes = root_usages
        .iter()
        .filter_map(|root| root.worst_case_bytes)
        .max();

    let max_non_isr = root_usages
        .iter()
        .filter(|root| root.kind != CfgRootKind::Isr)
        .filter_map(|root| root.worst_case_bytes)
        .max()
        .unwrap_or(0);
    let has_unbounded_isr = root_usages
        .iter()
        .any(|root| root.kind == CfgRootKind::Isr && root.worst_case_bytes.is_none());
    let has_unbounded_non_isr = root_usages
        .iter()
        .any(|root| root.kind != CfgRootKind::Isr && root.worst_case_bytes.is_none());
    let worst_case_isr_nested_bytes = if has_unbounded_isr || has_unbounded_non_isr {
        None
    } else {
        let isr_sum = root_usages
            .iter()
            .filter(|root| root.kind == CfgRootKind::Isr)
            .filter_map(|root| root.worst_case_bytes)
            .fold(0_u64, u64::saturating_add);
        if root_usages.is_empty() {
            function_usages
                .iter()
                .filter_map(|func| func.worst_case_bytes)
                .max()
        } else {
            Some(max_non_isr.saturating_add(isr_sum))
        }
    };

    let status = aggregate_root_status(&root_usages, &function_usages);

    let caveats = vec![
        "Call-stack depth bounds reflect compiler stack adjustments observed along statically resolved call chains."
            .to_owned(),
        "Hardware exception-entry stacking frames not saved explicitly by an ISR prologue are not added automatically."
            .to_owned(),
        "Recursive cycles and dynamic stack-pointer adjustments are marked `unbounded`; unresolved or external callees mark callers `partial`."
            .to_owned(),
    ];

    CfgStackUsageInfo {
        model: "value-ai-callgraph-stack".to_owned(),
        status,
        max_root_bytes,
        worst_case_isr_nested_bytes,
        roots: root_usages,
        functions: function_usages,
        caveats,
    }
}

fn aggregate_root_status(
    roots: &[CfgRootStackUsage],
    functions: &[CfgFunctionStackUsage],
) -> CfgWcetStatus {
    let statuses: Vec<CfgWcetStatus> = if roots.is_empty() {
        functions.iter().map(|func| func.status).collect()
    } else {
        roots.iter().map(|root| root.status).collect()
    };
    if statuses.is_empty() {
        return CfgWcetStatus::Unknown;
    }
    if statuses.contains(&CfgWcetStatus::Unbounded) {
        CfgWcetStatus::Unbounded
    } else if statuses.contains(&CfgWcetStatus::Partial) {
        CfgWcetStatus::Partial
    } else if statuses.contains(&CfgWcetStatus::Unknown) {
        CfgWcetStatus::Unknown
    } else {
        CfgWcetStatus::Bounded
    }
}
