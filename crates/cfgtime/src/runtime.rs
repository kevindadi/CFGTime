//! Runtime API rule application.
//!
//! This pass turns resolved call edges into concurrency-control edges. Rust
//! closure types are recovered from monomorphized symbols so that resolved
//! `spawn` calls can point at the actual closure body and produce async task
//! contexts. APIs whose entry cannot be recovered are still emitted as opaque
//! spawn edges at the call site.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cfgtime_schema::{
    Addr, AwaitTarget, Confidence, Context, ContextId, ContextKind, Diagnostic, Edge, EdgeId,
    FrequencyDomainId, Function, FunctionId, LockEvent, LockEventId, LockOperation, RuntimeId,
    Scheduling, Severity, SourceLoc, SpawnKind, SpawnTarget,
};

use crate::loader::Image;
use crate::rules::{self, Rule, RuleOp};

/// Applies runtime rules to an otherwise complete function/call graph.
///
/// New contexts, edges, lock events, and diagnostics are appended in place.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::single_match_else
)]
pub fn apply(
    functions: &[Function],
    contexts: &mut Vec<Context>,
    edges: &mut Vec<Edge>,
    locks: &mut Vec<LockEvent>,
    diagnostics: &mut Vec<Diagnostic>,
    max_diagnostics: usize,
    frequency_domain: Option<&FrequencyDomainId>,
    image: &Image,
) -> Vec<Function> {
    let function_by_id: BTreeMap<&FunctionId, &Function> = functions
        .iter()
        .map(|function| (&function.id, function))
        .collect();
    let normalized_index = build_normalized_index(functions);
    let adjacency = build_adjacency(edges);
    let mut hits = collect_hits(edges, &function_by_id);
    hits.extend(collect_inline_hits(image, functions));
    dedup_closure_hits(&mut hits);
    hits.sort_by(|left, right| {
        (left.site, left.rule.api, left.caller.as_str()).cmp(&(
            right.site,
            right.rule.api,
            right.caller.as_str(),
        ))
    });
    hits.dedup_by(|left, right| {
        left.site == right.site && left.rule.api == right.rule.api && left.caller == right.caller
    });
    let mut sink = DiagnosticSink {
        diagnostics,
        keys: BTreeSet::new(),
        max: max_diagnostics,
    };

    let mut spawn_by_caller: BTreeMap<FunctionId, Vec<(ContextId, Addr)>> = BTreeMap::new();
    let mut pending_parents: Vec<(ContextId, FunctionId)> = Vec::new();
    let mut used_edge_ids: BTreeSet<String> = BTreeSet::new();
    let mut new_contexts: Vec<Context> = Vec::new();
    let mut logical_functions: Vec<Function> = Vec::new();

    for hit in hits.iter().filter(|hit| hit.rule.op == RuleOp::Spawn) {
        let mut resolution = hit
            .generic
            .as_deref()
            .map_or_else(Resolution::default, |candidate| {
                resolve_candidate(candidate, &normalized_index)
            });
        let mut entry_heuristic = false;
        if resolution.chosen.is_none()
            && hit.rule.runtime == "rust-embassy"
            && let Some(candidate) = hit.generic.as_deref()
            && let Some(entry) = resolve_embassy_task(candidate, &normalized_index)
        {
            resolution.chosen = Some(entry);
            resolution.candidates = vec![entry];
            entry_heuristic = true;
        }
        let mut confidence = if resolution.chosen.is_some() {
            if entry_heuristic {
                Confidence::Medium
            } else {
                hit.rule.confidence
            }
        } else {
            Confidence::Medium
        };
        if hit.heuristic {
            confidence = Confidence::Low;
        }
        let edge_id = unique_edge_id(
            format!("e:spawn:0x{:x}", hit.site.get()),
            &mut used_edge_ids,
        );
        let task_label = hit.generic.clone().or_else(|| {
            resolution
                .chosen
                .map(|entry| rules::normalize_crate_hashes(&entry.primary_name))
        });
        let context_label = task_label
            .as_deref()
            .filter(|_| hit.rule.runtime == "rust-embassy")
            .map(embassy_task_display_name)
            .or_else(|| task_label.clone());
        match resolution.chosen {
            Some(entry) => {
                let context_id = ContextId::new(format!(
                    "ctx:{}:0x{:x}",
                    context_tag(hit.rule.spawn_kind),
                    hit.site.get()
                ));
                if new_contexts.iter().any(|context| context.id == context_id)
                    || contexts.iter().any(|context| context.id == context_id)
                {
                    continue;
                }
                let name = context_label
                    .clone()
                    .unwrap_or_else(|| rules::normalize_crate_hashes(&entry.primary_name));
                let context = Context {
                    id: context_id.clone(),
                    name,
                    kind: context_kind(hit.rule.spawn_kind),
                    entry: entry.id.clone(),
                    parent: None,
                    scheduling: context_scheduling(hit.rule.spawn_kind),
                    priority: None,
                    core: None,
                    frequency_domain: frequency_domain.cloned(),
                    spawn_edge: Some(edge_id.clone()),
                    ext: BTreeMap::new(),
                };
                new_contexts.push(context);
                spawn_by_caller
                    .entry(hit.caller.clone())
                    .or_default()
                    .push((context_id.clone(), hit.site));
                pending_parents.push((context_id.clone(), hit.caller.clone()));
                edges.push(Edge::Spawn {
                    id: edge_id,
                    from_function: hit.caller.clone(),
                    target: SpawnTarget::Context {
                        context: context_id,
                        entry: entry.id.clone(),
                    },
                    site: hit.site,
                    runtime: cfgtime_schema::RuntimeId::new(hit.rule.runtime),
                    api: hit.rule.api.to_owned(),
                    name: context_label.clone(),
                    spawn_kind: hit.rule.spawn_kind,
                    priority: None,
                    confidence,
                });
            }
            None => {
                if let Some(label) = task_label.clone() {
                    let function_id = FunctionId::new(format!("fn:task:0x{:x}", hit.site.get()));
                    let context_id = ContextId::new(format!(
                        "ctx:{}:0x{:x}",
                        context_tag(hit.rule.spawn_kind),
                        hit.site.get()
                    ));
                    if !logical_functions
                        .iter()
                        .any(|function| function.id == function_id)
                        && !new_contexts.iter().any(|context| context.id == context_id)
                        && !contexts.iter().any(|context| context.id == context_id)
                    {
                        let mut ext = BTreeMap::new();
                        ext.insert(
                            "cfgtime.logical_task".to_owned(),
                            serde_json::Value::Bool(true),
                        );
                        let context_ext = ext.clone();
                        logical_functions.push(Function {
                            id: function_id.clone(),
                            primary_name: label.clone(),
                            demangled_name: Some(label.clone()),
                            symbols: Vec::new(),
                            language: cfgtime_schema::Language::Rust,
                            address: hit.site,
                            size: 0,
                            section: None,
                            kind: cfgtime_schema::FunctionKind::TaskEntry,
                            blocks: Vec::new(),
                            timing: None,
                            source: None,
                            inline_sites: Vec::new(),
                            ext,
                        });
                        new_contexts.push(Context {
                            id: context_id.clone(),
                            name: label.clone(),
                            kind: context_kind(hit.rule.spawn_kind),
                            entry: function_id.clone(),
                            parent: None,
                            scheduling: context_scheduling(hit.rule.spawn_kind),
                            priority: None,
                            core: None,
                            frequency_domain: frequency_domain.cloned(),
                            spawn_edge: Some(edge_id.clone()),
                            ext: context_ext,
                        });
                        spawn_by_caller
                            .entry(hit.caller.clone())
                            .or_default()
                            .push((context_id.clone(), hit.site));
                        pending_parents.push((context_id.clone(), hit.caller.clone()));
                        sink.push(
                            Severity::Info,
                            "logical-task-context",
                            format!(
                                "{} at 0x{:x} has no concrete entry function; created a logical task context for {}",
                                hit.rule.api,
                                hit.site.get(),
                                label
                            ),
                            Some(&hit.caller),
                            Some(hit.site),
                        );
                        edges.push(Edge::Spawn {
                            id: edge_id,
                            from_function: hit.caller.clone(),
                            target: SpawnTarget::Context {
                                context: context_id,
                                entry: function_id,
                            },
                            site: hit.site,
                            runtime: cfgtime_schema::RuntimeId::new(hit.rule.runtime),
                            api: hit.rule.api.to_owned(),
                            name: Some(label),
                            spawn_kind: hit.rule.spawn_kind,
                            priority: None,
                            confidence: if hit.heuristic {
                                Confidence::Low
                            } else {
                                Confidence::Medium
                            },
                        });
                        continue;
                    }
                }
                let candidates = resolution
                    .candidates
                    .iter()
                    .map(|function| function.id.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                sink.push(
                    Severity::Info,
                    "opaque-spawn-target",
                    format!(
                        "{} spawn at 0x{:x} has no resolved entry function; recorded as opaque",
                        hit.rule.api,
                        hit.site.get()
                    ),
                    Some(&hit.caller),
                    Some(hit.site),
                );
                edges.push(Edge::Spawn {
                    id: edge_id,
                    from_function: hit.caller.clone(),
                    target: SpawnTarget::Opaque { candidates },
                    site: hit.site,
                    runtime: cfgtime_schema::RuntimeId::new(hit.rule.runtime),
                    api: hit.rule.api.to_owned(),
                    name: task_label,
                    spawn_kind: hit.rule.spawn_kind,
                    priority: None,
                    confidence,
                });
            }
        }
    }
    add_orphan_spawn_contexts(
        functions,
        contexts,
        &mut new_contexts,
        &hits,
        &normalized_index,
        frequency_domain,
        &mut sink,
    );
    contexts.extend(new_contexts);

    let membership = compute_membership(functions, contexts, &adjacency);

    for (context_id, caller) in pending_parents {
        let Some(parent) = membership.get(&caller).cloned() else {
            continue;
        };
        if parent == context_id {
            continue;
        }
        if let Some(context) = contexts.iter_mut().find(|context| context.id == context_id) {
            context.parent = Some(parent);
        }
    }
    break_parent_cycles(contexts, &mut sink);

    for hit in hits.iter().filter(|hit| hit.rule.op == RuleOp::Await) {
        let Some(from_context) = membership.get(&hit.caller).cloned() else {
            sink.push(
                Severity::Info,
                "await-context-unresolved",
                format!(
                    "{} await at 0x{:x} is not reachable from a known context",
                    hit.rule.api,
                    hit.site.get()
                ),
                Some(&hit.caller),
                Some(hit.site),
            );
            continue;
        };
        let spawned = spawn_by_caller
            .get(&hit.caller)
            .cloned()
            .unwrap_or_default();
        let preceding: Vec<(ContextId, Addr)> = spawned
            .iter()
            .filter(|(_, site)| *site <= hit.site)
            .cloned()
            .collect();
        let spawned = if preceding.is_empty() {
            spawned
        } else {
            preceding
        };
        let (target, confidence) = if spawned.len() == 1 {
            (
                AwaitTarget::Context {
                    context: spawned[0].0.clone(),
                },
                Confidence::Medium,
            )
        } else {
            let candidate_functions = spawned
                .iter()
                .filter_map(|(context_id, _)| {
                    contexts
                        .iter()
                        .find(|context| &context.id == context_id)
                        .map(|context| context.entry.clone())
                })
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            (
                AwaitTarget::Opaque {
                    candidates: candidate_functions,
                },
                hit.rule.confidence,
            )
        };
        let confidence = if hit.heuristic {
            Confidence::Low
        } else {
            confidence
        };
        let id = unique_edge_id(
            format!("e:await:0x{:x}", hit.site.get()),
            &mut used_edge_ids,
        );
        edges.push(Edge::Await {
            id,
            from_context,
            target,
            site: hit.site,
            await_kind: hit.rule.await_kind,
            confidence,
        });
    }

    collect_lock_events(&hits, &membership, locks);
    logical_functions
}

fn collect_lock_events(
    hits: &[Hit],
    membership: &BTreeMap<FunctionId, ContextId>,
    locks: &mut Vec<LockEvent>,
) {
    let mut used_ids = BTreeSet::new();
    for hit in hits.iter().filter(|hit| hit.rule.op == RuleOp::Lock) {
        let Some(spec) = hit.rule.lock else {
            continue;
        };
        let operation = match spec.operation {
            LockOperation::Acquire => "acquire",
            LockOperation::TryAcquire => "try-acquire",
            LockOperation::Release => "release",
        };
        let base = format!("lock:0x{:x}:{operation}:{}", hit.site.get(), hit.rule.api);
        let mut candidate = base.clone();
        let mut suffix = 1_u32;
        while !used_ids.insert(candidate.clone()) {
            suffix = suffix.saturating_add(1);
            candidate = format!("{base}:{suffix}");
        }
        locks.push(LockEvent {
            id: LockEventId::new(candidate),
            function: hit.caller.clone(),
            context: membership.get(&hit.caller).cloned(),
            site: hit.site,
            extent: hit.inline_end.map(Addr::new),
            call_site: hit.call_site.clone(),
            runtime: RuntimeId::new(hit.rule.runtime),
            api: hit.rule.api.to_owned(),
            lock_kind: spec.kind,
            operation: spec.operation,
            inlined: hit.inlined,
            inline_depth: hit.inlined.then_some(hit.inline_depth),
            confidence: if hit.heuristic {
                Confidence::Low
            } else {
                hit.rule.confidence
            },
        });
    }
}

#[derive(Clone)]
struct Hit {
    rule: &'static Rule,
    caller: FunctionId,
    callee: Option<FunctionId>,
    site: Addr,
    generic: Option<String>,
    call_site: Option<SourceLoc>,
    inline_depth: u32,
    inline_end: Option<u64>,
    inlined: bool,
    heuristic: bool,
}

fn collect_hits(edges: &[Edge], functions: &BTreeMap<&FunctionId, &Function>) -> Vec<Hit> {
    let mut hits = Vec::new();
    for edge in edges {
        let Edge::Call {
            caller,
            callee,
            site,
            confidence,
            ..
        } = edge
        else {
            continue;
        };
        let (Some(caller_node), Some(target_node)) = (functions.get(caller), functions.get(callee))
        else {
            continue;
        };
        let Some(rule) = rules::match_function(target_node) else {
            continue;
        };
        if rule.filter_runtime_caller && rules::is_runtime_internal(&caller_node.primary_name) {
            continue;
        }
        let generic = if rule.closure_generic {
            rules::extract_first_generic_arg(&target_node.primary_name)
        } else {
            None
        };
        if rule.closure_generic && generic.as_deref().is_some_and(rules::is_runtime_internal) {
            continue;
        }
        hits.push(Hit {
            rule,
            caller: caller.clone(),
            callee: Some(callee.clone()),
            site: *site,
            generic,
            call_site: None,
            inline_depth: 0,
            inline_end: None,
            inlined: false,
            heuristic: *confidence == Confidence::Low,
        });
    }
    hits.sort_by(|left, right| {
        (left.site, left.rule.api, left.caller.as_str()).cmp(&(
            right.site,
            right.rule.api,
            right.caller.as_str(),
        ))
    });
    hits.dedup_by(|left, right| {
        left.site == right.site && left.rule.api == right.rule.api && left.caller == right.caller
    });
    hits
}

fn collect_inline_hits(image: &Image, functions: &[Function]) -> Vec<Hit> {
    let Some(dwarf) = &image.dwarf else {
        return Vec::new();
    };
    let mut sorted: Vec<&Function> = functions
        .iter()
        .filter(|function| function.size > 0)
        .collect();
    sorted.sort_by_key(|function| function.address.get());
    let mut hits = Vec::new();
    let mut lock_hits = Vec::new();
    let mut grouped: BTreeMap<(FunctionId, String), (u32, u8, Hit)> = BTreeMap::new();
    let mut simple_groups: BTreeMap<(FunctionId, &'static str), Vec<Hit>> = BTreeMap::new();
    for call in &dwarf.inlined_calls {
        let Some(demangled) = call.display_name.as_deref() else {
            continue;
        };
        let Some(rule) = rules::match_inline_names(demangled, call.linkage_name.as_deref()) else {
            continue;
        };
        let Some(caller) = function_containing_sorted(&sorted, call.low_pc) else {
            continue;
        };
        let generic = if rule.closure_generic {
            rules::extract_first_generic_arg(demangled)
        } else {
            None
        };
        // DWARF describes every inlined implementation layer too. For rules
        // that request caller filtering, keep only instantiations in
        // non-runtime code. Embassy opts out because user spawn sites are
        // often inlined into a `TaskStorage::poll` runtime function; the
        // generic task type is still checked below.
        if rule.filter_runtime_caller && rules::is_runtime_internal(&caller.primary_name) {
            continue;
        }
        if rule.closure_generic && generic.as_deref().is_some_and(rules::is_runtime_internal) {
            continue;
        }
        let call_site = match (call.call_file.clone(), call.call_line) {
            (Some(file), Some(line)) => Some(SourceLoc {
                file,
                line,
                column: call.call_column,
            }),
            _ => None,
        };
        let hit = Hit {
            rule,
            caller: caller.id.clone(),
            callee: None,
            site: Addr::new(call.low_pc),
            generic,
            call_site,
            inline_depth: call.depth,
            inline_end: (call.high_pc > call.low_pc).then_some(call.high_pc),
            inlined: true,
            heuristic: false,
        };
        if rule.op == RuleOp::Lock {
            // Every lock operation matters, though nested inline lock helpers
            // inside an enclosing public lock wrapper are deduplicated below.
            lock_hits.push(hit);
        } else if rule.closure_generic {
            let key = (
                hit.caller.clone(),
                hit.generic
                    .clone()
                    .unwrap_or_else(|| format!("{}@{:x}", rule.api, call.low_pc)),
            );
            let rank = confidence_rank(rule.confidence);
            match grouped.get(&key) {
                Some((depth, existing_rank, _))
                    if (*depth < hit.inline_depth)
                        || (*depth == hit.inline_depth && *existing_rank >= rank) => {}
                _ => {
                    grouped.insert(key, (hit.inline_depth, rank, hit));
                }
            }
        } else {
            simple_groups
                .entry((hit.caller.clone(), rule.api))
                .or_default()
                .push(hit);
        }
    }
    hits.extend(dedup_nested_inline_locks(lock_hits));
    hits.extend(grouped.into_values().map(|(_, _, hit)| hit));
    for group in simple_groups.into_values() {
        let Some(min_depth) = group.iter().map(|hit| hit.inline_depth).min() else {
            continue;
        };
        if let Some(hit) = group
            .into_iter()
            .filter(|hit| hit.inline_depth == min_depth)
            .min_by_key(|hit| hit.site)
        {
            hits.push(hit);
        }
    }
    hits
}

/// Strips the generated future-closure suffix from an Embassy task label.
fn embassy_task_display_name(label: &str) -> String {
    let normalized = rules::normalize_crate_hashes(label);
    if let Some((prefix, _)) = normalized.split_once("::{closure") {
        prefix.to_owned()
    } else {
        normalized
    }
}

fn confidence_rank(confidence: Confidence) -> u8 {
    match confidence {
        Confidence::High => 3,
        Confidence::Medium => 2,
        Confidence::Low => 1,
        Confidence::Unknown => 0,
    }
}

fn function_containing_sorted<'a>(sorted: &[&'a Function], address: u64) -> Option<&'a Function> {
    let index = sorted
        .partition_point(|function| function.address.get() <= address)
        .checked_sub(1)?;
    let function = sorted[index];
    (address < function.address.get().saturating_add(function.size)).then_some(function)
}

#[allow(clippy::too_many_arguments)]
fn add_orphan_spawn_contexts(
    functions: &[Function],
    contexts: &[Context],
    new_contexts: &mut Vec<Context>,
    hits: &[Hit],
    normalized_index: &BTreeMap<String, Vec<&Function>>,
    frequency_domain: Option<&FrequencyDomainId>,
    sink: &mut DiagnosticSink<'_>,
) {
    let hit_callees: BTreeSet<FunctionId> = hits
        .iter()
        .filter(|hit| hit.rule.op == RuleOp::Spawn)
        .filter_map(|hit| hit.callee.clone())
        .collect();
    let mut existing_entries: BTreeSet<FunctionId> = contexts
        .iter()
        .map(|context| context.entry.clone())
        .chain(new_contexts.iter().map(|context| context.entry.clone()))
        .collect();
    let mut existing_names: BTreeSet<String> = contexts
        .iter()
        .chain(new_contexts.iter())
        .map(|context| rules::normalize_crate_hashes(&context.name))
        .collect();
    for function in functions {
        if hit_callees.contains(&function.id) {
            continue;
        }
        let Some(rule) = rules::match_function(function) else {
            continue;
        };
        if rule.op != RuleOp::Spawn || !rule.closure_generic {
            continue;
        }
        let Some(candidate) = rules::extract_first_generic_arg(&function.primary_name) else {
            continue;
        };
        let entry = if rule.runtime == "rust-embassy" {
            resolve_embassy_task(&candidate, normalized_index)
                .or_else(|| resolve_candidate(&candidate, normalized_index).chosen)
        } else {
            resolve_candidate(&candidate, normalized_index).chosen
        };
        let Some(entry) = entry else {
            continue;
        };
        if rules::is_runtime_internal(&entry.primary_name) {
            continue;
        }
        let normalized_entry = rules::normalize_crate_hashes(&entry.primary_name);
        if !existing_entries.insert(entry.id.clone()) || existing_names.contains(&normalized_entry)
        {
            continue;
        }
        existing_names.insert(normalized_entry.clone());
        let context_id = ContextId::new(format!(
            "ctx:{}:orphan:0x{:x}",
            context_tag(rule.spawn_kind),
            entry.address.get()
        ));
        let mut ext = BTreeMap::new();
        ext.insert(
            "cfgtime.orphan_spawn_api".to_owned(),
            serde_json::Value::String(rule.api.to_owned()),
        );
        new_contexts.push(Context {
            id: context_id,
            name: normalized_entry,
            kind: context_kind(rule.spawn_kind),
            entry: entry.id.clone(),
            parent: None,
            scheduling: context_scheduling(rule.spawn_kind),
            priority: None,
            core: None,
            frequency_domain: frequency_domain.cloned(),
            spawn_edge: None,
            ext,
        });
        sink.push(
            Severity::Info,
            "orphan-spawn-context",
            format!(
                "found {} instantiation for {} but no direct call site (spawn likely inlined); created an orphan context",
                rule.api,
                rules::normalize_crate_hashes(&entry.primary_name)
            ),
            Some(&function.id),
            None,
        );
    }
}

fn dedup_closure_hits(hits: &mut Vec<Hit>) {
    let mut grouped: BTreeMap<(RuleOp, FunctionId, String), Hit> = BTreeMap::new();
    let mut rest = Vec::new();
    for hit in hits.drain(..) {
        if hit.rule.closure_generic
            && let Some(generic) = hit.generic.clone()
        {
            let key = (hit.rule.op, hit.caller.clone(), generic);
            match grouped.get(&key) {
                Some(existing) if !hit_is_better(&hit, existing) => {}
                _ => {
                    grouped.insert(key, hit);
                }
            }
        } else {
            rest.push(hit);
        }
    }
    rest.extend(grouped.into_values());
    *hits = rest;
}

fn hit_is_better(candidate: &Hit, existing: &Hit) -> bool {
    let candidate_rank = confidence_rank(candidate.rule.confidence);
    let existing_rank = confidence_rank(existing.rule.confidence);
    if candidate_rank != existing_rank {
        return candidate_rank > existing_rank;
    }
    if candidate.heuristic != existing.heuristic {
        return !candidate.heuristic;
    }
    if candidate.inline_depth != existing.inline_depth {
        return candidate.inline_depth < existing.inline_depth;
    }
    candidate.site < existing.site
}

fn build_normalized_index(functions: &[Function]) -> BTreeMap<String, Vec<&Function>> {
    let mut index: BTreeMap<String, Vec<&Function>> = BTreeMap::new();
    for function in functions {
        if function.primary_name.is_empty() {
            continue;
        }
        let key = rules::normalize_crate_hashes(&function.primary_name);
        index.entry(key).or_default().push(function);
    }
    index
}

#[derive(Default)]
struct Resolution<'a> {
    chosen: Option<&'a Function>,
    candidates: Vec<&'a Function>,
}

/// Resolves the user task named by an Embassy `Spawner::spawn::<T>` generic.
///
/// Embassy's task macro turns `app::worker` into a future whose poll body is
/// stored in `<...TaskStorage<app::__worker_task...>>::poll`. The spawn
/// generic names the future type, not that function, so an exact lookup
/// normally fails inside optimized images.
fn resolve_embassy_task<'a>(
    candidate: &str,
    index: &BTreeMap<String, Vec<&'a Function>>,
) -> Option<&'a Function> {
    let key = rules::normalize_crate_hashes(candidate);
    let base = key.split("::{closure").next()?;
    let task = base.rsplit("::").next()?;
    if task.is_empty() {
        return None;
    }
    let marker = format!("::__{task}_task");
    let mut candidates: Vec<&Function> = index
        .values()
        .flatten()
        .copied()
        .filter(|function| {
            let name = rules::normalize_crate_hashes(&function.primary_name);
            name.contains(&marker) && name.contains("TaskStorage<") && name.ends_with("::poll")
        })
        .collect();
    candidates.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));
    candidates.dedup_by(|left, right| left.id == right.id);
    if candidates.len() == 1 {
        candidates.first().copied()
    } else {
        None
    }
}

fn resolve_candidate<'a>(
    candidate: &str,
    index: &BTreeMap<String, Vec<&'a Function>>,
) -> Resolution<'a> {
    let key = rules::normalize_crate_hashes(candidate);
    let exact = index.get(&key).cloned().unwrap_or_default();
    if exact.len() == 1 {
        return Resolution {
            chosen: Some(exact[0]),
            candidates: exact,
        };
    }
    if !exact.is_empty() {
        return Resolution {
            chosen: None,
            candidates: exact,
        };
    }

    // Async spawns carry the future type; the generated poll body commonly
    // appears as `...::poll` or `...>::poll`. Only accept a unique match.
    let mut fallback = Vec::new();
    for functions in index.values() {
        for function in functions {
            let name = rules::normalize_crate_hashes(&function.primary_name);
            if name.contains(&key) && (name.ends_with("::poll") || name.contains(">::poll")) {
                fallback.push(*function);
            }
        }
    }
    fallback.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));
    fallback.dedup_by(|left, right| left.id == right.id);
    let chosen = if fallback.len() == 1 {
        fallback.first().copied()
    } else {
        None
    };
    Resolution {
        chosen,
        candidates: fallback,
    }
}

fn dedup_nested_inline_locks(mut lock_hits: Vec<Hit>) -> Vec<Hit> {
    lock_hits.sort_by_key(|hit| {
        (
            hit.caller.clone(),
            hit.site.get(),
            Reverse(hit.inline_end.unwrap_or(hit.site.get())),
            hit.inline_depth,
        )
    });
    let mut kept: Vec<Hit> = Vec::new();
    for hit in lock_hits {
        let Some(spec) = hit.rule.lock else {
            continue;
        };
        let hit_start = hit.site.get();
        let hit_end = hit.inline_end.unwrap_or(hit_start);
        let nested_under_outer = kept.iter().any(|outer| {
            let Some(outer_spec) = outer.rule.lock else {
                return false;
            };
            let outer_start = outer.site.get();
            let outer_end = outer.inline_end.unwrap_or(outer_start);
            outer.caller == hit.caller
                && outer.rule.runtime == hit.rule.runtime
                && outer_spec.kind == spec.kind
                && outer_spec.operation == spec.operation
                && hit.inline_depth > outer.inline_depth
                && outer_start <= hit_start
                && hit_end <= outer_end
        });
        if !nested_under_outer {
            kept.push(hit);
        }
    }
    kept
}

fn build_adjacency(edges: &[Edge]) -> BTreeMap<FunctionId, BTreeSet<FunctionId>> {
    let mut adjacency: BTreeMap<FunctionId, BTreeSet<FunctionId>> = BTreeMap::new();
    for edge in edges {
        if let Edge::Call { caller, callee, .. } = edge {
            adjacency
                .entry(caller.clone())
                .or_default()
                .insert(callee.clone());
        }
    }
    adjacency
}

fn compute_membership(
    functions: &[Function],
    contexts: &[Context],
    adjacency: &BTreeMap<FunctionId, BTreeSet<FunctionId>>,
) -> BTreeMap<FunctionId, ContextId> {
    let function_ids: BTreeSet<&FunctionId> =
        functions.iter().map(|function| &function.id).collect();
    let mut best: BTreeMap<FunctionId, (u8, ContextId)> = BTreeMap::new();
    for context in contexts {
        let priority = context_priority(context.kind);
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(context.entry.clone());
        while let Some(function) = queue.pop_front() {
            if !function_ids.contains(&function) {
                continue;
            }
            if !visited.insert(function.clone()) {
                continue;
            }
            match best.get(&function) {
                Some((current, _)) if *current <= priority => {}
                _ => {
                    best.insert(function.clone(), (priority, context.id.clone()));
                }
            }
            if let Some(callees) = adjacency.get(&function) {
                for callee in callees {
                    queue.push_back(callee.clone());
                }
            }
        }
    }
    best.into_iter()
        .map(|(function, (_, context))| (function, context))
        .collect()
}

fn context_priority(kind: ContextKind) -> u8 {
    match kind {
        ContextKind::AsyncTask | ContextKind::Executor => 0,
        ContextKind::Main => 1,
        ContextKind::Startup => 2,
        ContextKind::Isr => 3,
        ContextKind::Unknown => 4,
    }
}

fn break_parent_cycles(contexts: &mut [Context], sink: &mut DiagnosticSink<'_>) {
    let parents: BTreeMap<ContextId, ContextId> = contexts
        .iter()
        .filter_map(|context| {
            context
                .parent
                .as_ref()
                .map(|parent| (context.id.clone(), parent.clone()))
        })
        .collect();
    let mut to_clear = BTreeSet::new();
    for context in &mut *contexts {
        let mut seen = BTreeSet::new();
        let mut current = Some(context.id.clone());
        while let Some(id) = current {
            if !seen.insert(id.clone()) {
                to_clear.insert(id);
                break;
            }
            current = parents.get(&id).cloned();
        }
    }
    for id in &to_clear {
        sink.push(
            Severity::Warning,
            "context-parent-cycle",
            format!("cleared cyclic parent link on context {id}"),
            None,
            None,
        );
    }
    for context in contexts {
        if to_clear.contains(&context.id) {
            context.parent = None;
        }
    }
}

fn context_tag(kind: SpawnKind) -> &'static str {
    match kind {
        SpawnKind::AsyncTask | SpawnKind::ExecutorTask => "async",
        SpawnKind::Unknown => "task",
    }
}

fn context_kind(kind: SpawnKind) -> ContextKind {
    match kind {
        SpawnKind::AsyncTask | SpawnKind::ExecutorTask => ContextKind::AsyncTask,
        SpawnKind::Unknown => ContextKind::Unknown,
    }
}

fn context_scheduling(kind: SpawnKind) -> Scheduling {
    match kind {
        SpawnKind::AsyncTask | SpawnKind::ExecutorTask => Scheduling::Cooperative,
        SpawnKind::Unknown => Scheduling::Unknown,
    }
}

fn unique_edge_id(base: String, used: &mut BTreeSet<String>) -> EdgeId {
    if used.insert(base.clone()) {
        return EdgeId::new(base);
    }
    let mut suffix = 1u32;
    loop {
        let candidate = format!("{base}:{suffix}");
        if used.insert(candidate.clone()) {
            return EdgeId::new(candidate);
        }
        suffix = suffix.saturating_add(1);
    }
}

struct DiagnosticSink<'a> {
    diagnostics: &'a mut Vec<Diagnostic>,
    keys: BTreeSet<(String, Option<Addr>)>,
    max: usize,
}

impl DiagnosticSink<'_> {
    fn push(
        &mut self,
        severity: Severity,
        code: &str,
        message: impl Into<String>,
        function: Option<&FunctionId>,
        site: Option<Addr>,
    ) {
        let key = (code.to_owned(), site);
        if !self.keys.insert(key) {
            return;
        }
        if self.diagnostics.len() >= self.max {
            return;
        }
        self.diagnostics.push(Diagnostic {
            code: code.to_owned(),
            severity,
            message: message.into(),
            function: function.cloned(),
            context: None,
            site,
            details: BTreeMap::new(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_normalized_index, embassy_task_display_name, resolve_candidate, resolve_embassy_task,
    };
    use cfgtime_schema::{Addr, Function, FunctionId, FunctionKind, Language};
    use std::collections::BTreeMap;

    fn function(id: &str, name: &str, address: u64) -> Function {
        Function {
            id: FunctionId::new(id),
            primary_name: name.to_owned(),
            demangled_name: Some(name.to_owned()),
            symbols: Vec::new(),
            language: Language::Rust,
            address: Addr::new(address),
            size: 8,
            section: Some(".text".to_owned()),
            kind: FunctionKind::Normal,
            blocks: Vec::new(),
            timing: None,
            source: None,
            inline_sites: Vec::new(),
            ext: BTreeMap::new(),
        }
    }

    #[test]
    fn unresolved_candidate_is_empty_not_a_panic() {
        let index = BTreeMap::new();
        let resolution = resolve_candidate("app::main::{{closure}}", &index);
        assert!(resolution.chosen.is_none());
        assert_eq!(resolution.candidates.len(), 0);
    }

    #[test]
    fn embassy_task_labels_drop_the_future_closure_suffix() {
        assert_eq!(
            embassy_task_display_name("app[0123456789abcdef]::sensor_task::{closure#0}"),
            "app::sensor_task"
        );
        assert_eq!(
            embassy_task_display_name("app::monitor_task"),
            "app::monitor_task"
        );
    }

    #[test]
    fn embassy_spawn_generic_resolves_to_the_task_poll_function() {
        let poll = function(
            "fn:0x2000",
            "<embassy_executor::raw::TaskStorage<app::__sensor_task_task::__sensor_task_task_inner_function::{closure#0}>>::poll",
            0x2000,
        );
        let unrelated = function(
            "fn:0x3000",
            "<embassy_executor::raw::TaskStorage<app::__monitor_task_task::__monitor_task_task_inner_function::{closure#0}>>::poll",
            0x3000,
        );
        let functions = vec![poll.clone(), unrelated];
        let index = build_normalized_index(&functions);
        let entry = resolve_embassy_task("app::sensor_task::{closure#0}", &index)
            .expect("task poll function");
        assert_eq!(entry.id, poll.id);
    }

    #[test]
    fn extracts_rtic_priority_and_queue_capacity_from_symbols() {
        let meta = super::parse_rtic_symbol_metadata("__rtic_internal_sensor_priority_12");
        assert_eq!(meta.priority, Some(12));
        let cap_meta = super::parse_rtic_symbol_metadata(
            "heapless::spsc::Queue<u32, 16>::enqueue::__rtic_internal_worker_task",
        );
        assert_eq!(cap_meta.capacity, Some(16));
    }
}

/// Extracted RTIC static task attributes recovered from ELF/DWARF symbols.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RticTaskMetadata {
    /// Static hardware/software task priority when present in symbol names.
    pub priority: Option<u32>,
    /// Static message-queue capacity mapped to `configuration.task_place_capacity`.
    pub capacity: Option<u32>,
}

/// Extracts RTIC task priority and capacity hints across all program functions.
#[must_use]
pub(crate) fn extract_rtic_task_metadata(
    program: &crate::cfg::ProgramCfg,
) -> BTreeMap<FunctionId, RticTaskMetadata> {
    let mut out = BTreeMap::new();
    for func in &program.functions {
        let mut meta = RticTaskMetadata::default();
        for name in std::iter::once(func.primary_name.as_str())
            .chain(func.demangled_name.as_deref())
            .chain(func.symbols.iter().map(String::as_str))
        {
            let parsed = parse_rtic_symbol_metadata(name);
            if meta.priority.is_none() {
                meta.priority = parsed.priority;
            }
            if let Some(cap) = parsed.capacity {
                meta.capacity = Some(meta.capacity.map_or(cap, |cur| cur.max(cap)));
            }
        }
        if meta.priority.is_some() || meta.capacity.is_some() {
            out.insert(func.id.clone(), meta);
        }
    }
    out
}

fn parse_rtic_symbol_metadata(raw: &str) -> RticTaskMetadata {
    let norm = rules::normalize_crate_hashes(raw);
    let lower = norm.to_ascii_lowercase();
    let is_rtic = lower.contains("rtic");
    if !is_rtic {
        return RticTaskMetadata::default();
    }
    let priority = parse_trailing_u32(&lower, "_priority_")
        .or_else(|| parse_trailing_u32(&lower, "::priority_"))
        .or_else(|| parse_trailing_u32(&lower, "priority="));
    let capacity = parse_queue_const_generic(&norm)
        .or_else(|| parse_trailing_u32(&lower, "_capacity_"))
        .or_else(|| parse_trailing_u32(&lower, "capacity="));
    RticTaskMetadata { priority, capacity }
}

fn parse_trailing_u32(text: &str, marker: &str) -> Option<u32> {
    let pos = text.find(marker)?;
    let rest = &text[pos + marker.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
}

fn parse_queue_const_generic(text: &str) -> Option<u32> {
    let queue_pos = text.find("Queue<")?;
    let slice = &text[queue_pos + "Queue<".len()..];
    let close = slice.find('>')?;
    let inner = &slice[..close];
    let last_arg = inner.rsplit(',').next()?.trim();
    last_arg.parse::<u32>().ok().filter(|&n| n > 0)
}
