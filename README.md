# CFGTime

CFG-first static analysis for **Rust `#![no_std]` embedded real-time ELF
images** (`https://github.com/kevindadi/CFGTime`).

> [!NOTE]
> **Focused scope:** CFGTime prioritizes linked **Rust `#![no_std]` ELF
> binaries** (bare-metal firmware and `no_std` embedded concurrency frameworks
> such as `embassy-executor`, `embassy-sync`, `rtic`, `critical-section`, and
> `spin`) across **RISC-V 32/64 (`riscv32`, `riscv64`)**, **AArch64
> (`aarch64`)**, and **x86-64 (`x86-64`)**. C/C++ ELF support is not actively
> advanced unless contributed via community PRs.

The analyzer keeps an explicit per-function **control-flow graph** (`FunctionCfg`,
backed by `petgraph::StableDiGraph`) between the ELF and the CFG. Basic blocks,
raw instruction bytes, typed edges, call sites, timing and source locations are
preserved for the CLI and downstream tools. Program-level metadata extends this
CFG with execution roots, an interprocedural call graph, concurrency
annotations and the optional performance models below.

## Status

CFG recovery, program metadata, timing models and optional pipeline, cache,
memory, branch-prediction and WCET analyses are implemented.

Implemented:

- ELF loading via `object`: sections, symbols, entry point, exception/trap
  vector tables, relocation/debug-info flags.
- Capstone decoding for RISC-V 32/64, AArch64, and x86-64.
- Symbol, DWARF-subprogram, entry, vector/trap, init/fini and pointer-seeded
  function discovery, plus recursive-descent basic blocks represented as
  `FunctionCfg` values in a petgraph `StableDiGraph`. AArch64 exception
  vectors and RISC-V trap vectors provide roots even without calls. Typed
  intra-function edges, call sites, raw instruction bytes and terminators are
  retained for the CFG view and downstream consumers.
- CFG-first analysis metadata: `ProgramCfg` owns execution roots, the
  interprocedural call graph, concurrency call-site annotations
  (spawn/join/await/callback/scope), lock events, diagnostics, image and timing
  metadata. CFG JSON is self-contained and is the primary analysis document.
- Execution roots for startup, main, ISR, task, callback and pointer entries;
  ISR roots retain vector numbers when available.
- Timing models for generic in-order RV32/RV64, opt-in bounded abstract models
  for AArch64/RISC-V (`--cpu aarch64-bounded`, `--cpu riscv32-bounded`,
  `--cpu riscv64-bounded`), and statistical throughput models for generic
  AArch64/x86-64 (`--cpu aarch64`, `--cpu x86-64`). Statistical models are not
  enabled silently. See [docs/timing-models.md](docs/timing-models.md).
- Optional TOML/JSON board profiles (`--board-profile`, schema v2) supply clock
  domains, memory regions, instruction-cost overrides and optional performance
  models:
  - generic/bounded AArch64 and RISC-V in-order resource/dependency pipeline
    scheduling with configurable issue width, per-resource unit counts, optional
    register-file read/write port budgets, data forwarding and block-local
    store-to-load forwarding, branch penalties, full inter-block pipeline state
    propagation in the IPET state product and first-order edge-context stalls as
    fallback;
  - LRU instruction and data caches with per-block hit/miss ranges and
    line-split logical blocks, an optional per-function cache-state product in
    IPET, a full instruction-cache CCG flow model, plus per-line first-miss and
    aggregate conflict constraints when the concrete product is unavailable;
  - static, BTFN, bimodal, global-history (GAg), gshare, local-history,
    configurable two-level or global/local tournament branch prediction, with
    concrete predictor-state IPET for per-edge misprediction costs, optional
    unknown first-execution history and cross-call predictor-state and
    branch-cost propagation;
  - optional set-associative LRU branch-target buffers with per-block miss
    bounds and a concrete BTB state product in IPET;
  - optional bounded return-address stacks with per-function call/return
    push/pop, return-miss bounds and an IPET stack product;
  - per-region data-memory bus widths and read/write wait states;
  - explicit multicore access-budget interference (`[multicore]`) with
    per-block read/write/fetch attribution;
  - loop-bounded per-function and per-root WCET estimates, from either a CFG
    longest-path backend or an IPET/ILP backend solved with pure-Rust `microlp`;
  - IPET SESE CFG partitioning: functions with statically modeled call blocks
    use bottom-up exact per-entry region summaries, including function-entry
    regions, with per-call-block callee costs and block counts preserved in the
    final CFG. Supported branch/call facts and infeasible-path constraints stay
    enforced by the parent model, and regions touching referenced blocks stay
    monolithic. Ordered automata, including cross-function conflicts, are also
    supported by the exact partitioner, with automaton reset-loop blocks,
    loop-scoped and specific-iteration resets, call boundaries and caller-side
    pattern elements kept monolithic, and the automaton or
    cross-function product run on the reduced CFG. State-product
    ordered and cross-function automata stay monolithic. When
    cache/pipeline/branch/BTB/RAS state products are active,
    a laminar family of regions without loop headers/latches or loop-header
    exits is summarized innermost first per entry/exit product state, with
    nested costs and block counts folded into enclosing summaries; this keeps
    state explicit and is a safe upper bound that may exceed monolithic
    state-product IPET. Recovered call sites without a containing block remain
    function-level and partial but do not disable partitioning;
  - conservative automatic loop-bound inference for canonical counted loops
    (`auto_loop_bounds`, enabled by default);
  - external F4 `.ff` and FFX `.ffx` flow-fact files (`--flowfacts`) that add
    or override loop bounds by address, function + offset, or source line;
  - context-sensitive loop and non-loop facts: F4 `in ...` chains select
    function-level caller versions, while FFX `<call address="...">` nesting
    selects call-site-specific versions that feed callee summaries and
    partitioned IPET costs independently per site;
  - FFX non-loop facts: conditional branch outcomes (`<conditional>/<case>`)
    and call counts (`<call numcall=...>` / `executed=false`), enforced by IPET;
  - FFX infeasible-path conflicts (`<conflict>` over edges/blocks) and OTAWA
    `<not-all seq="true">`; IPET enforces unordered constraints, structurally
    forced ordered conflicts, cross-iteration ordered sequences through a
    product sequence-progress automaton, cross-function ordered sequences
    with one or more direct `<call>` groups by inlining the selected callees,
    same-function unordered conflicts that mix loop and non-loop elements,
    span nested loops, or touch disjoint loops through invocation-scope
    presence indicators, numeric/last-iteration unordered conflicts through a
    loop product that tracks inside elements in the selected iteration and
    outside elements across the invocation, all-iteration unordered conflicts
    through a per-iteration presence product (or the existing loop aggregate
    for one common non-nested loop), and cross-function unordered conflicts by
    inlining call groups and tracking per-invocation group presence, with
    per-loop-entry, numeric/last or all-iteration presence and mixed
    inside/outside items.
    Sequences may be loop-scoped; caller elements and call boundaries must stay
    in the declaring function's loop, and progress resets on loop entry or, for
    iteration scope, every backedge. Nested loop contexts select the innermost
    containing scope, while mixed loop/non-loop ordering uses function scope
    unless a numeric, last or all-iteration scope anchors it to the selected
    loop. A numeric `<iteration number="N">` checks
    one 1-based iteration, while `-1` selects the last iteration; this applies
    to same-function and cross-function ordered conflicts.
  Profiles are strictly validated, and timing metadata records the profile ID,
  SHA-256 and source. See [docs/board-profile.md](docs/board-profile.md) and
  [docs/flow-facts.md](docs/flow-facts.md).
- Layered system model (`system_model`): per-root local WCET becomes tasks,
  Petri-net-shaped places/transitions, concurrency dependencies, optional
  `[system]` activation, periodic-release, resource and explicit fork/join
  link constraints plus a state-equation ILP relaxation, work-conserving or
  fixed-priority per-task response bounds, priority-ceiling blocking and
  priority-inversion analysis, and optional discrete-time-expanded
  feasibility.
  See
  [docs/layered-model.md](docs/layered-model.md). The OTAWA capability roadmap
  and confirmed exclusions are recorded in
  [docs/otawa-parity.md](docs/otawa-parity.md).
- Versioned CFG JSON plus readable text, DOT and Mermaid renderers.
- Reproducible benchmark harness (`cfgtime-bench`) over a declarative ELF/profile
  suite: longest-path and IPET comparison, cycle results, model/fallback
  selection, wall-clock timing and optional external reference cycles such as
  OTAWA. See [docs/benchmarks.md](docs/benchmarks.md).
- Compile-time analysis pass plan (`--list-passes`) with explicit pass
  dependencies and soundness labels; no runtime dynamic-library ABI.
- Runtime rule engine for spawn/join/await on Rust `#![no_std]` runtimes:
  - Embassy (`embassy_executor::Spawner::spawn`, task poll, await), RTIC,
    `critical-section`, `embassy-sync`, and `spin`;
  - `std::thread`, Rayon, crossbeam, Tokio, async-std, smol, POSIX pthread,
    OpenMP, and host C++ standard-library runtimes are outside the supported
    Rust `#![no_std]` profile; C/C++ RTOS rules are not actively advanced
    without community PRs.
- Dynamic-ELF PLT synthesis: imported functions get named `plt` nodes and
  direct call edges instead of folding several PLT stubs into one anonymous
  function. GLOB_DAT-only imports without a local PLT stub (`malloc`, `free`,
  `syscall`, ...) become zero-size `external` function nodes, so GOT-indirect
  calls resolve instead of remaining unresolved.
- Rust monomorphized future/task types are recovered from symbols, so resolved
  Embassy spawns produce real async-task roots and entries. A task generic
  such as `app::sensor_task` is mapped to the generated
  `TaskStorage<...>::poll` machine function.
- DWARF parsing recovers inlined subroutine call sites. Embassy
  `Spawner::spawn` calls that disappear from the machine call graph at
  `-O1`/`-O2` are reconstructed from inline DIEs, including source-level
  call-site ranges and task future types. CFG functions expose the unique
  `DW_TAG_inlined_subroutine` ranges as `inline_frames`, with demangled/raw
  linkage names, source call sites, concrete `low`/`high` addresses and depth.
- Direct and DWARF-inlined lock operations produce typed CFG `locks` events:
  acquire/try-acquire/release, lock/semaphore kind, concrete inline ranges,
  source call sites and containing context. Supported rules cover Rust `#![no_std]`
  primitives (`critical-section`, `embassy-sync`, `spin`). POSIX pthread, C++
  standard-library locks and Rust `std`/`parking_lot` locks are outside the
  supported `no_std` profile. Lock identity/order is not guessed.
- When an inlined spawn entry cannot be mapped to a callable symbol, the
  analyzer emits a synthetic zero-size `task-entry` function and a task root,
  so the task stays visible without inventing an address.
- If a Rust spawn API has no call-site or DWARF evidence at all, the fallback
  recovers the task/future type from the instantiated spawn symbol and emits an
  orphan task annotation.
- After an unresolved indirect jump, a bounded heuristic scan of the undecoded
  gap recovers direct calls to known function entries. These edges are
  `low`-confidence and reported with a `heuristic-direct-calls` diagnostic,
  without treating the scan as ground truth.
- Join annotations stay conservative in the `no_std` profile; structured Rust
  `std` thread scopes and host runtime scopes remain out of scope.
- Bounded entry-pointer recovery for RISC-V, AArch64, and x86-64:
  RIP-relative `lea`/memory loads, `adr`/`adrp` + `add`, `auipc` + `addi`,
  `lui` + `addi`, register copies, immediate adds, and simple `movz`/`movk`
  chains.
- Helper-wrapper forwarding: when a runtime or spawn API receives an entry
  register that came from the wrapper's own argument, call sites of that wrapper
  are inspected and a unique entry is resolved. Stack spill/reload pairs are
  followed, covering function pointers stored through stack slots.
- Embassy executor task-poll dispatch is expanded into bounded multi-target
  call edges. The analyzer reads the task-header field load and collects
  concrete `TaskStorage<...>::poll`/`poll_exited` values stored to the same
  field across the image; multiple `Call` edges share the call site.
- Bounded trait-object points-to: valid Rust vtable layouts in read-only data
  are matched against pointer constants from related caller/callee functions.
  DWARF fat-pointer layouts (`&dyn`, `Box<dyn>`) also supply vtable bases from
  static fat pointers, arrays/registries and nested aggregate fields when code
  constants do not. Method calls become low-confidence candidate call or
  tail-call edges; `GlobalAlloc`/allocator calls remain direct edges.
- Indirect-call and tail-call recovery for register-held function pointers,
  static pointer chains, vtable slots, relocated GOT entries and
  caller-argument expressions. Import GOT slots resolve to synthesized PLT
  stubs when one exists. Switch jump tables are expanded into CFG case edges,
  bounded by a preceding comparison when available: x86-64 absolute,
  base-less indexed and PIE-relative tables, common AArch64 byte/halfword/word-offset
  and absolute-pointer tables, and RISC-V absolute-pointer and table-relative
  offset tables. Guarded tables may span up to 4096 entries; unguarded scans
  stay conservative. Indirect jumps that stay in the function become CFG edges;
  jumps that leave it become `tail: true` call edges. Caller-argument
  propagation resolves dispatch helpers when every known caller agrees on one
  target. These edges carry `direct: false` and medium confidence; ambiguous or
  dynamic targets remain unresolved with diagnostics.
- Indexed function-pointer call tables are expanded into bounded candidate
  sets, covering `call [table + index*scale]`, register loads from an indexed
  table, and RISC-V table-relative call sequences. Table scans use a recovered
  comparison bound plus allocated data-symbol or DWARF variable sizes.
- Direct callee return values feed indirect calls: getters/factories such as
  `get_handler()()` resolve through branch-sensitive return-register
  summaries. Local stack slots initialized with immediate or register function
  pointers are also followed, including branchy assignments. These produce
  `resolved-call-table` and `resolved-returned-indirect-call` diagnostics.
- DWARF-typed function-pointer fields resolve dynamic calls such as
  `ops->run()` when aggregate member metadata identifies the loaded field and
  typed global objects or global pointers provide concrete candidates. The
  result is a bounded `resolved-typed-field-candidates` call set.
- Embassy task-handle poll await rule in addition to spawn detection.
- DWARF line-program extraction: functions receive source file/line/column
  information when debug info is present.
- DWARF type and variable extraction: aggregate layouts and member offsets,
  pointer/subroutine/array types, global variable addresses and sizes, and
  frame-relative locals/parameters. Function-pointer fields validate dynamic
  field calls, typed global objects and pointers-to-objects provide bounded
  candidate sets, and variable bounds keep indexed table scans from crossing
  into adjacent data when symbols are stripped.
- Stripped-image fallback: when no local code symbols exist, entry/vector
  seeds are supplemented by architecture-aware prologue scanning
  (`endbr64`/`push rbp; mov rbp,rsp`, `stp x29,x30`, RISC-V stack adjustment),
  with a `stripped-heuristic-seeds` diagnostic.
- DWARF `DW_TAG_subprogram` entries seed functions whose symbol was stripped
  and provide a display name and concrete range. All named code symbols and
  DWARF subprogram entries are system roots, so uncalled static functions and
  local library helpers remain in the default CFG scope even without a call,
  callback or pointer-table reference.
- Statically null indirect call targets (for example an empty vtable drop slot)
  are marked `null_target` instead of being reported as unresolved; when the
  call is unconditional, its dead continuation is removed as well.
- Noreturn classification covers API terminators (`abort`, `_exit`, panic
  entry points, rust/core termination helpers) and CFG-derived halt loops. Calls to
  noreturn functions get a `noreturn-call` terminator and no `call-return`
  continuation; unreachable continuation blocks are removed, while shared
  return blocks stay reachable from their other predecessors.
- Callback registration rules emit `callback-bind` CFG edges when a registered
  callback argument resolves to a concrete function; callbacks become system
  roots.
- Global pointer roots are recovered from init/fini arrays, writable data, GOT
  slots and read-only pointer tables. They seed the default CFG system scope
  and appear in CFG JSON as `pointer_roots`. Code that references a data table
  also follows a bounded run of function pointers, so callback/dispatch tables
  remain in a single-root CFG slice.
- CFG root semantics separate execution roots (startup/main/task/ISR contexts,
  callbacks, architecture entries and pointer roots) from discovery roots
  (uncalled code symbols and DWARF subprograms). `ProgramCfg::execution_roots`
  and `reachable_from_execution_roots` are the conservative base for
  reachability and dead-code passes; the default export still includes all
  discovered functions.
- Unresolved indirect call and tail-jump sites are explicit `unresolved-call`
  CFG edges with `confidence: unknown`, so graph passes do not mistake an
  unknown call for the absence of a call.
- External imports and zero-size logical task entries remain selectable CFG
  functions. Their JSON view carries a `no_code` reason and empty block list;
  DOT/Mermaid render an explicit dashed no-code note instead of an empty graph.
- CFG task-name mapping: `--function sensor_task` and `--reachable-from
  sensor_task` resolve an execution-context alias to its entry function, so
  async task names select their real `TaskStorage<...>::poll` CFG rather than a
  helper symbol that merely contains the name.
- CFG structural validation checks entry/map/node consistency, block and
  instruction ranges, call-site ownership and flag combinations, terminator
  semantics, edge kinds/sites and cross-function target references.
  `ProgramCfg`, `CfgFunction` and `FunctionCfg` expose
  `validate`/`validate_with_limit`/`ensure_valid`; analysis refuses to publish
  an invalid CFG.
- CFG graph analysis: `FunctionCfg::analyze_graph` reports reachable and
  unreachable blocks, SCCs, natural loops, dominator/post-dominator sets and
  immediate dominators. `FunctionCfg::normalize` removes proven-unreachable
  blocks and merges contiguous fallthrough-only blocks. Unreachable removal is
  skipped when a reachable unresolved control transfer could target unknown
  code.
- CFG CLI view: the default `--view cfg` exports lossless per-function JSON,
  DOT/Mermaid graphs or a human-readable text report, with function selection
  (`--function`), typed control-flow edges, call/return blocks, noreturn
  continuation pruning, call targets, indirect-target expressions, raw
  instruction bytes and source locations. CFG JSON also carries execution
  roots, the interprocedural call graph, concurrency annotations and lock
  events. Concrete instructions can be omitted from JSON, text and graph labels
  with `--no-cfg-instructions`. `--list-passes` prints the compile-time
  analysis plan, including which optional models the board profile enables. By
  default the CFG
  is a multi-root system slice: main/startup, every valid vector-table ISR,
  AArch64 exception vectors, RISC-V trap vectors, ELF init/fini entry
  points, task/async contexts, callback registrations, global function-pointer
  roots, and every function represented by a code symbol or DWARF subprogram.
  Default-handler stubs shared by unused vectors are excluded.
  `--reachable-from ROOT` narrows the export to one root, and `--all-functions`
  exports the complete image.
- Loader/ELF view: `--view elf` renders the loaded ELF directly as a Mermaid
  layout diagram, without running CFG analysis. It shows `PT_LOAD`
  segments, allocated sections, file/memory sizes, entry point, permissions and
  a color-coded linear disassembly. Segment colors distinguish RX/RW/R/RWX and
  instruction colors distinguish calls, branches, returns, stack, memory,
  arithmetic, system and other instructions. `--elf-max-insns N` caps the
  disassembly per executable section (default 256; 0 means unlimited).
- DOT/Mermaid render the selected function CFGs, call targets, no-code
  functions and control-flow edges. Program-level roots and concurrency
  annotations are carried in CFG JSON.
- Typed errors, recoverable diagnostics, resource limits, and fixture tests.
- Worked, reproducible examples with checked-in ELF, JSON, DOT and SVG output:
  a RISC-V 32 `no_std` Embassy task image, plus an AArch64 bare-metal ISR image.

Still deferred:

- Fully computed pointer targets beyond the bounded patterns above, such as
  values transformed through arbitrary arithmetic, indirect callees, or
  pointer state that crosses more than a few call levels.
- Tightening the layered Petri-net model: timed-state response analysis,
  automatic fork/join derivation and ordering, priority inheritance, chained
  blocking, spinlock/bus-hold and arbitration semantics, and bounded
  reachability. The current system model supports static activation bounds,
  periodic release counts, cumulative resource budgets, explicit fork/join
  count links, work-conserving and fixed-priority per-task response bounds,
  priority-ceiling blocking and priority-inversion records, and a slot-based
  deadline feasibility check.
- General `.await` lowering beyond recognized runtime handle poll functions.
- Full DWARF type/location coverage beyond the bounded extraction above:
  location lists, split-DWARF cross-unit references, and nested anonymous
  aggregates.
- Name-aware stripped-image recovery beyond prologue and DWARF-subprogram
  seeding.
- Wrapper forwarding through multiple user levels and through values that are
  transformed before the runtime call.

The analyzer produces WCET estimates when a board profile enables `[wcet]`.
`--path-analysis longest-path` is the default; `--path-analysis ipet` builds a
per-function integer linear program with flow conservation, loop bounds and
bottom-up callee summaries, solved by the pure-Rust `microlp` backend. Loop
bounds come from the profile, imported F4/FFX files, and conservative
counted-loop inference; conflicting global bounds keep the larger value.
Context-specific loop bounds are analyzed per caller chain by both backends, and
function-level results are the maximum over analyzed contexts. FFX branch and
call facts are resolved into IPET edge/block constraints and applied only in
matching caller contexts; longest-path records but does not enforce them.
Unordered FFX infeasible-path conflicts are enforced by IPET when all elements
share one function and are outside loops, within one non-nested loop, or span
mixed loop/non-loop elements, nested loops or disjoint loops. The last form
uses binary presence indicators at function-invocation scope; a repeated loop
body still counts as one present element, and at most `n - 1` elements may be
present. A same-function unordered conflict with a numeric or last iteration
scope uses a loop product that tracks inside elements in the selected iteration
and outside elements anywhere in the invocation; last iteration tracks a
completed iteration across a backedge until the loop exits, and outside
elements may complete the conflict after the loop. All-iteration unordered
conflicts keep the loop aggregate for one common non-nested loop and otherwise
check element presence in every iteration, resetting inside elements per
iteration while outside elements persist. Cross-function unordered conflicts
use presence for caller elements and each non-empty call group; a group is
present only when all its callee elements occur in one callee invocation. A
`<loop>`-scoped conflict resets presence at each loop entry and spans its
iterations; numeric/last iteration scopes track inside items only in the
selected iteration, while all-iteration scopes reset them every iteration;
outside items span the invocation. Ordered
conflicts with nested `<loop>` contexts select the innermost declared loop
containing every event, lifting to an enclosing declared loop when events span
child loops; an `<iteration>` context pins its declaring loop. An ordered
conflict with no containing declared loop but events on both sides of a loop
boundary is enforced at function scope; numeric, last and all-iteration
(`*`) scopes instead keep their selected loop and allow outside events before
and after it. Ordered conflicts
are reduced to the same constraints when CFG reachability (or per-iteration
reachability with loop backedges removed) forces the declared order. Other
ordered conflicts use a product IPET with a sequence-progress
automaton: function scope spans the invocation, loop scope resets on entry and
iteration scope resets per iteration. Structurally impossible sequences add no
constraint; the product is capped and exceeding it makes the function
`unknown`. Cross-function ordered conflicts with one or more direct `<call>`
groups inline the selected callees in the product; each group's callee elements
must match within one invocation, and the callee summary remains the cost bound.
A conflict may be loop-scoped: caller-side pattern elements and call boundaries
must stay inside the declaring function's loop, and progress resets on loop
entry or, for iteration scope, every backedge. Numeric iteration scopes check
only the selected 1-based iteration; `-1` tracks the last iteration and is
rejected when the loop exits after the conflict sequence. Iterations above the
configured bound are vacuously satisfied. Numeric iteration scopes apply to
same-function and cross-function ordered conflicts. A multi-group automaton
preserves the
declared caller/callee group order. Nested call groups and ambiguous call sites
are recorded but ignored. Context
enumeration has bounded depth and counts; exceeding a limit
falls back to a conservative context-insensitive model and marks affected
results `partial`.
Irreducible cycles and recursive call cycles are unbounded, while unresolved
calls/control flow or non-terminating loops bounded by assumption mark a result
`partial`; a partial objective is not a safe upper bound. Results are static
estimates, not hardware proofs: loops outside the recognized counted-loop
patterns need explicit bounds, cache results are per-function with cold entry
and call-return invalidation, branch/data-memory results remain block-local,
and interrupts, DMA, bus contention and concurrency are not modeled.
Cache-state IPET is used only when the cache analysis completes; functions
with ordered/cross-function automata use the instruction CCG flow, line-split
and aggregate conflict models instead. The CCG links consecutive accesses per
cache set with source/sink flow, counts immediate same-line flow as a hit and
conservatively treats other flow as misses; it is not built for functions with
call-return edges or unresolved control flow. Line splitting proves per-line
first-miss from the concrete cache states, so a line may persist even when its
loop's total set working set is larger than the associativity. Aggregate
conflict bounds additionally allow one miss per loop entry plus accesses to
other lines in the same set and remain valid when cache analysis falls back.
Inter-function cache state is not modeled. Pipeline block costs remain
statistical for generic/bounded AArch64 and RISC-V when `[pipeline]` is enabled.
IPET precomputes per-function reachable pipeline entry states and charges the
state-dependent block cost through its state product, including loop-carried
resource/register state. Multiple issue slots, per-resource unit counts,
optional register-file read/write port budgets, data forwarding and a
block-local store buffer with store-to-load forwarding are modeled within each
block; out-of-order execution and cross-block co-issue are not. Instructions
that exceed one cycle's register ports take consecutive exclusive issue cycles;
forwarding uses configured bypass latencies but does not cross basic blocks
because block boundaries use full completion. Store forwarding matches exact
symbolic addresses and widths and does not suppress cache or data-memory miss
penalties.
Call-return edges reset the modeled state, and first-order edge-context
stalls remain the fallback when the state table is unavailable. The pipeline
timing model is rejected by `--require-safe`, and enabling it on a bounded
AArch64/RISC-V model replaces the additive bounded table for block costs.
Branch-prediction state IPET starts from the configured predictor state. For
counter-based models (bimodal, global-history, gshare, local-history, two-level
and tournament) it computes branch-only callee summaries from the caller's concrete state, charges the
state-specific callee branch cost at direct calls and continues from the callee
exit state, including nested calls. The caller uses a branch-excluded callee
base cost; indirect, unresolved or recursive calls, contextual facts and
summary caps fall back to per-function or per-block bounds. With
`first_execution = "unknown"`, each pattern-table entry's first access
considers all four possible two-bit counters and keeps the worst modeled
outcome before the entry becomes concrete. `global-history` keeps one branch
history register and a shared pattern table; `gshare` XORs history with
branch-PC bits; `local-history` keeps a history register per branch site;
`two-level` selects global/local level-1 history and a global/per-address
level-2 table; `tournament` selects between global-history and local-history
components with per-branch choice counters. Other tournament component pairs
are not modeled. The optional BTB models intra-function taken branch/jump
targets; call/return and indirect-call targets are not modeled. The optional
RAS models per-function call-return pushes/pops and return blocks, not
recursive nesting or cross-function stack occupancy. Context
sensitivity applies to flow facts and WCET composition, not to the
microarchitectural cache/branch models. Multicore interference is an explicit
per-access/per-fetch budget, not a reconstructed arbitration schedule.
Without `[wcet]`, static cycle counts remain per-block costs, not execution-time
bounds.

## Build and test

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

The normal test suite includes deterministic malformed-ELF and CFG-invariant
smoke coverage. The libFuzzer harness under [`fuzz/`](fuzz/) requires a nightly
toolchain and `cargo-fuzz`:

```sh
make fuzz-seed
make fuzz
```

The bare-metal firmware fixtures and examples are built as pure Rust `#![no_std]`
images with `cargo` + bundled `rust-lld`:

```sh
make fixture              # tests/fixtures/rust_baremetal (riscv64gc-unknown-none-elf)
make alloc-fixture        # tests/fixtures/rust_alloc_trait (aarch64-unknown-none)
make static-trait-fixture # tests/fixtures/rust_static_trait (riscv64gc-unknown-none-elf)
```

Required Rust `no_std` targets for rebuilding fixtures, examples, and running
the full integration test suite:

```sh
rustup target add \
  riscv32imac-unknown-none-elf \
  riscv64gc-unknown-none-elf \
  aarch64-unknown-none \
  x86_64-unknown-none
```

All integration tests compile `#![no_std]` Rust fixtures cleanly using `rustc`
and bundled `rust-lld` without requiring a C/C++ compiler.

## Usage

```sh
# Loader-backed ELF layout: colored segments, sections and disassembly
cargo run -p cfgtime -- firmware.elf --view elf --output elf-layout.mmd

# Lossless function CFG for one function
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --function main --output main-cfg.json

# Human-readable CFG/WCET report (sections, blocks, edges, calls, WCET)
cargo run -p cfgtime -- firmware.elf --view cfg --format text \
    --function main --output main-report.txt

# The same report with a WCET profile: per-function and per-root cycles
cargo run -p cfgtime -- firmware.elf --view cfg --format text \
    --board-profile board.toml --function sensor_task --output sensor-task.txt

# IPET backend: solver status, objective and block execution counts
cargo run -p cfgtime -- firmware.elf --view cfg --format text \
    --board-profile board.toml --path-analysis ipet \
    --function sensor_task --output sensor-task-ipet.txt

# External F4 or FFX flow facts (repeat --flowfacts for multiple files)
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --board-profile board.toml --flowfacts loops.ff --flowfacts extra.ffx \
    --path-analysis ipet --output wcet.json

# Readable graph and compact CFG JSON
cargo run -p cfgtime -- firmware.elf --view cfg --format dot \
    --function main --output main.dot
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --function main --no-cfg-instructions --output main-blocks.json

# List the compile-time analysis pass plan; add --board-profile to see what it enables
cargo run -p cfgtime -- --list-passes
cargo run -p cfgtime -- --list-passes --board-profile board.toml

# Run the local benchmark corpus and write a machine-readable report
cargo run --bin cfgtime-bench -- --suite benchmarks/suite.toml \
    --json target/benchmarks/report.json --markdown target/benchmarks/report.md

# Generate a complete safe-default board profile template (no input ELF needed)
cargo run -p cfgtime -- --print-default-profile --cpu riscv64-bounded > board.toml

# Default CFG: all async roots (main, startup, ISR vectors, tasks, callbacks)
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --output system-cfg.json

# Single-root slice for focused analysis
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --reachable-from main --output main-cfg.json
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --reachable-from sensor_task --output sensor-task-cfg.json

# Complete image CFG, including functions unreachable from any root
cargo run -p cfgtime -- firmware.elf --view cfg --format json \
    --all-functions --output full-cfg.json
```

The CFG JSON format is documented in [docs/cfg-format.md](docs/cfg-format.md).
The human-readable report is documented in
[docs/text-report.md](docs/text-report.md). CFG diagnostics are scoped to the
selected/reachable functions, with the number of omitted image-wide diagnostics
reported as `diagnostics_omitted`. For the recommended `opt-level=1` +
full-debug-info firmware profile, see
[docs/analysis-profile.md](docs/analysis-profile.md).

Useful flags:

| Flag | Meaning |
|---|---|
| `--cpu riscv64-bounded` | explicit timing model; generic RV32/RV64 is auto-detected when omitted. `aarch64`/`x86-64` select statistical generic models; `riscv32-bounded`/`riscv64-bounded`/`aarch64-bounded` select explicit additive bounded models |
| `--board-profile PATH` | board timing profile in TOML (or JSON with a `.json` extension); supplies CPU, clocks, memory timing, pipeline/cache/branch models and WCET bounds |
| `--path-analysis longest-path|ipet` | WCET backend when `[wcet]` is enabled; `ipet` uses the pure-Rust `microlp` solver |
| `--flowfacts PATH` | external F4 `.ff` or FFX flow-fact file; may be repeated and requires a `[wcet]` profile |
| `--require-safe` | certification gate: requires the IPET backend, a deterministic/bounded timing model, complete instruction and cache/memory coverage, a board memory profile for bounded AArch64/RISC-V models and bounded results for every execution root |
| `--freq 168MHz` | core clock; enables `time_ns` in blocks and overrides the profile's core clock |
| `--format json|text|dot|mermaid` | output format; defaults to `json`, or `mermaid` for `--view elf` |
| `--view cfg|elf` | program CFG (default) or loader-backed ELF layout |
| `--elf-max-insns N` | maximum disassembly instructions per executable section in `--view elf` (default 256; 0 = unlimited) |
| `--function NAME|CONTEXT|0xADDR` | select one function or task alias for CFG output; task names map to their poll entry |
| `--reachable-from NAME|CONTEXT|0xADDR` | narrow the CFG to one function or task root |
| `--no-prune-runtime` | expand panic/format/compiler-builtins/drop-glue boundaries during CFG reachability |
| `--all-functions` | export CFGs for every function, including unreachable code |
| `--no-cfg-instructions` | omit concrete instructions from CFG JSON, text and DOT/Mermaid labels |
| `--list-passes` | print the compile-time analysis pass plan and exit; a board profile marks optional passes enabled |
| `--output PATH` | write to a file instead of stdout |
| `--max-diagnostics N` | cap retained diagnostics (default 500) |
| `--verbose` | print a summary to stderr |

Generic RISC-V throughput tables are auto-detected (`riscv32`/`riscv64`);
use `riscv32-bounded`, `riscv64-bounded`, or `aarch64-bounded` together with
board memory regions when you need an explicit upper bound. Generic AArch64/x86-64
cycle tables are opt-in because their results are statistical throughput
estimates, not bounds for a specific core.

`--board-profile` is opt-in and never enabled by auto-detection. The profile's
CPU model must match the ELF architecture and any explicit `--cpu`; `--freq`
overrides its core clock while keeping its source visible in the CFG timing
metadata. Without a profile, timing output is unchanged.
Example profiles:
[AArch64 ISR](examples/profiles/aarch64-baremetal-isr.toml),
[RISC-V 32 pipeline](examples/profiles/riscv32-pipeline.toml),
[I-cache](examples/profiles/riscv32-icache.toml),
[D-cache](examples/profiles/riscv32-dcache.toml),
[branch prediction](examples/profiles/riscv32-branch-prediction.toml),
[data memory](examples/profiles/riscv32-data-memory.toml),
[WCET](examples/profiles/riscv32-wcet.toml),
[RV32 full-stack](examples/profiles/riscv32-full-stack.toml),
[RV64 full-stack](examples/profiles/riscv64-full-stack.toml) and
[RISC-V multicore](examples/profiles/riscv64-multicore.toml) examples.
`tests/full_stack_profile.rs` verifies that the combined model costs compose
block by block.

`--function`, `--reachable-from`, `--no-prune-runtime`,
`--all-functions` and `--no-cfg-instructions` apply only to `--view cfg`.
With no CFG selector, the export is a multi-root system slice: call, spawn,
callback, join and await edges are followed from main/startup, vector-table
ISRs, task roots and callbacks, plus code addresses that escape through
literal/function pointers. Recursion stops at panic/format/compiler-builtins
and drop-glue boundaries by default; use `--no-prune-runtime` to expand them.
Use `--reachable-from ROOT` for one root or `--all-functions` for the complete
image. CFG output includes instructions and raw bytes by default; DOT and
Mermaid labels show the first eight instructions per block. Without them,
blocks still retain addresses, terminators, timing and call sites.

`--view elf` reads only the loader data and exits before analysis; it currently
emits Mermaid only (the default format for that view). See
[docs/elf-view.md](docs/elf-view.md) for the diagram semantics and color
legend.

## Example

`tests/fixtures/rust_baremetal/main.rs` defines `_start`, a `.trap` table with
`trap_handler`, `main`, `sensor_task`, and a bounded loop `delay` targeting
`riscv64gc-unknown-none-elf`. The analyzer recovers:

- function nodes and basic blocks for all functions;
- direct calls `main -> sensor_task`, `sensor_task -> delay`, `main -> delay`;
- `startup`, `main`, and `.trap` ISR roots;
- `riscv64-bounded` cycle ranges and nanosecond estimates when given `--cpu` or
  a board profile.

`examples/rust-concurrency/` is a `#![no_std]` RISC-V 32 (`riscv32imac-unknown-none-elf`)
Embassy image. It starts the executor, runs an `app_main` async task, and spawns
`sensor_task` and `monitor_task`. The analyzer recovers execution roots, three
`rust-embassy` spawn edges, and resolves each task to its `TaskStorage<...>::poll`
entry. The executor's dynamic poll dispatch is expanded into bounded candidate
call edges, and inlined `Spawner::spawn` call sites are recovered from DWARF.

## Worked examples

The [`examples/`](examples/) directory contains complete, reproducible examples
with source, ELF, JSON, DOT and rendered SVG:

- [`examples/rust-concurrency/`](examples/rust-concurrency/README.md) builds the
  `no_std` RISC-V 32 Embassy image with the recommended `analysis` profile (`-O1`,
  full DWARF, ThinLTO, `panic=abort`). It shows async task roots,
  DWARF-recovered inline spawns and realistic `TaskStorage::poll` entries, plus
  per-`start_tasks` CFG JSON/SVG/Mermaid artifacts.
- [`examples/aarch64-baremetal-isr/`](examples/aarch64-baremetal-isr/README.md)
  is a bare-metal AArch64 (`aarch64-unknown-none`) image with a 2048-byte
  aligned `.vectors` exception table, `irq_handler`, `sync_exception_handler`,
  bounded `sensor_step`, and `aarch64-bounded` timing/WCET estimates.

See [docs/cfg-format.md](docs/cfg-format.md) for the program CFG document and
[docs/board-profile.md](docs/board-profile.md) for timing profiles. Each
example's `make` target regenerates its artifacts.

## Layout

```
crates/cfgtime-schema/    shared IDs, diagnostics, timing and runtime records
crates/cfgtime/           loader, decoders, CFG/call graph, timing, runtime rules,
                          origin tracking, emitters, CLI
docs/cfg-format.md        program CFG, roots, calls, concurrency and timing
docs/text-report.md       readable CFG/WCET report sections and semantics
docs/flow-facts.md        F4/FFX import, contexts, conflicts and merge rules
docs/timing-models.md     timing-model classes, bounded assumptions and --cpu names
docs/analysis-architecture.md  pass model, soundness contract and precision roadmap
docs/roadmap.md           next-generation Binary AI + PrioritizedTPN scheduling roadmap
docs/layered-model.md     local WCET -> layered system model and coarse bound
docs/board-profile.md     board clocks, memory fetch costs and cycle overrides
docs/analysis-profile.md  recommended firmware build flags and inline DWARF
docs/elf-view.md          loader-backed ELF layout, colors and disassembly limits
docs/benchmarks.md        benchmark suite format, report fields and OTAWA reference workflow
benchmarks/               local benchmark corpus, suite and conservative profiles
examples/                 worked RISC-V 32 Embassy and AArch64 ISR examples plus artifacts
tests/fixtures/           Rust no_std bare-metal and allocator/static-trait fixtures
fuzz/                     cargo-fuzz ELF/CFG validation harness
```

See [docs/cfg-format.md](docs/cfg-format.md) for the CFG model,
[docs/text-report.md](docs/text-report.md) for the readable report,
[docs/flow-facts.md](docs/flow-facts.md) for F4/FFX import,
[docs/timing-models.md](docs/timing-models.md) for timing-model classes and
bounded assumptions, [docs/analysis-architecture.md](docs/analysis-architecture.md)
for the pass model and precision roadmap,
[docs/roadmap.md](docs/roadmap.md) for the next-generation binary abstract-interpretation and [PrioritizedTPN](https://github.com/kevindadi/PrioritizedTPN) scheduling roadmap,
[docs/layered-model.md](docs/layered-model.md) for the layered system model,
[docs/analysis-profile.md](docs/analysis-profile.md)
for the recommended firmware build profile,
[docs/benchmarks.md](docs/benchmarks.md) for the benchmark harness and OTAWA
reference workflow, and
[docs/elf-view.md](docs/elf-view.md) for the loader-backed ELF layout view.
