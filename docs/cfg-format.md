# Program CFG format

The analyzer has one primary analysis model:

```text
ELF
  -> Image (sections, symbols, imports, DWARF)
  -> ProgramCfg (one StableDiGraph per function plus program metadata)
```

## Why a function CFG layer

The CFG is the lossless intermediate representation. It keeps:

- every decoded instruction, including raw bytes;
- basic-block boundaries and typed control-flow edges;
- direct and indirect call expressions;
- call sites inside the block that performs them;
- timing cost, source file/line, function metadata and diagnostics.

`ProgramCfg` is the primary analysis IR. It owns execution roots, the
interprocedural call graph, concurrency annotations, locks, diagnostics, image
and timing metadata.

## CLI

The CFG is the primary analysis and default view:

```sh
cfgtime firmware.elf --format json
```

```sh
# Complete CFG JSON for one function
cfgtime firmware.elf --view cfg --format json \
    --function main --output main.cfg.json

# Default system export: main + startup + trap/exception vectors + tasks +
# callbacks + pointer roots + symbol/DWARF function roots
cfgtime firmware.elf --view cfg --format json --output system.cfg.json

# Single-root slice for focused analysis
cfgtime firmware.elf --view cfg --format json \
    --reachable-from main --output main.cfg.json
cfgtime firmware.elf --view cfg --format json \
    --reachable-from sensor_task --output sensor-task.cfg.json

# Complete image export (can be very large)
cfgtime firmware.elf --view cfg --format json \
    --all-functions --output program.cfg.json

# Graphviz and Mermaid
cfgtime firmware.elf --view cfg --format dot --function main --output main.dot
cfgtime firmware.elf --view cfg --format mermaid --function main --output main.mmd

# Block/call skeleton without instruction arrays
cfgtime firmware.elf --view cfg --format json --function main \
    --no-cfg-instructions --output main-blocks.json
```

`--function` accepts an exact function name or symbol, a unique substring, a
task alias, or a `0x` address. Task names map to the task entry function, so `--function sensor_task` or
`--function app::sensor_task` selects the real `TaskStorage<...>::poll` body
instead of an initialization helper whose symbol happens to contain the task
name. `--reachable-from` accepts the same selectors. Without a selector, CFG
output uses a multi-root system scope:
functions reachable from main/startup, all valid vector-table ISRs, task/async
roots, callback registrations, function pointers recovered from global data, every named code symbol or DWARF subprogram entry, and code addresses
recovered from literal/function-pointer escapes. `--reachable-from ROOT`
narrows this to one root, and `--all-functions` exports the complete image.

Plain function symbols and DWARF `DW_TAG_subprogram` entries are roots even
when no call, callback registration or data pointer reaches them. This keeps
uncalled static functions, cold fragments and local library helpers visible,
and lets a debug build recover function entries whose ELF symbols were stripped
but whose DWARF subprogram DIE and concrete range remain. A symbol name takes
precedence over a DWARF name; DWARF supplies the display name only when the
symbol was removed. PLT stubs, external imports and default-handler stubs are
not added through this rule.

These symbol/DWARF entries are **discovery roots**, not **execution roots**.
`ProgramCfg::system_roots` combines both for the lossless default export;
`ProgramCfg::execution_roots` and `reachable_from_execution_roots` omit
discovery-only functions and are the appropriate base for reachability or
dead-code decisions. Graph passes must also preserve unresolved call sites:
`ProgramCfg.calls` retains them with `unresolved: true` and
`confidence: unknown`, rather than pretending the caller has no outbound call.

Vector-table and trap roots are read from `.trap`, `.vectors`,
`.vector_table`, `.isr_vector`, and similar allocated sections. Direct branch
targets (`b`, `jal`, `j`) inside vector entries become ISR roots, while shared
default handlers are excluded when aliased across unused entries.

Pointer roots are recovered from pointer-aligned words in allocated data:
`.init_array`/`.fini_array`/`.preinit_array`/`.ctors`/`.dtors`, writable data
and GOT sections, and read-only `.rodata`/`.srodata`/`.data.rel.ro` tables. A
value is accepted when it already names a discovered function or when the slot
is strong evidence (a resolved relocation, an init/fini array, or a plausible
function prologue). They are listed as `pointer_roots` in CFG JSON and seed the
default system export, so a callback
table or global function-pointer variable can keep a function visible without
a call edge. The analyzer emits an informational `pointer-roots` diagnostic.

Reachability follows CFG call edges and spawn/callback/join/await annotations,
plus CFG code-reference edges. It also resolves pointer-sized dynamic relocations (for
example `R_X86_64_RELATIVE` GOT slots), so function pointers stored in
`.got`/`.data.rel.ro` can become call or escape edges instead of remaining
unresolved. When a function references a data address, the analyzer follows a
bounded run of pointer-aligned executable values (stopping at null, data or a
section end), so callback/dispatch tables reachable from a single root remain
in that root's CFG slice.

By default, recursion stops at known runtime noise boundaries
(`core::panicking`, `std::panicking`, `core::fmt`, `alloc::fmt`,
`compiler_builtins`, `drop_glue`/`drop_in_place`). Boundary functions remain
visible but their callees are not expanded. `--no-prune-runtime` disables this
stop-at-boundary rule; use it when investigating panic formatting, allocation
or destructor behavior.

Filtering happens after analysis, so it reduces export size and layout time but
does not change ELF decoding or analysis time.

AArch64 exception-vector sections and RISC-V `.trap`/vector sections
contribute their base address and direct branch targets (`b`/`jal`), so
vector/trap dispatch becomes reachable without a call edge. Executable symbols
with recognizable `vector`, `trap` or `exception` names (such as `vectors`,
`__vector_table`, `trap_entry` or `exception_handler`) are also retained. `_init`/`_fini` and startup symbols are architecture-level roots
as well. Every remaining named code symbol and DWARF subprogram entry is
a general function root rather than an architecture-specific one.
Computed trap dispatch through `auipc`+`jalr` or a value written to `mtvec`/
`VBAR` still needs `--reachable-from` or `--all-functions`.

CFG output includes concrete instructions by default: JSON carries the full
`instructions` arrays with raw bytes, and DOT/Mermaid block labels print the
first eight decoded instructions. `--no-cfg-instructions` omits the arrays and
the label text while retaining addresses, sizes, cycle costs, terminators and
call sites.

## Graph analysis and normalization

`FunctionCfg::analyze_graph()` (also available as
`cfg_graph::analyze`) is a non-destructive structural pass:

- `reachable`/`unreachable` classify blocks from the function entry;
- `sccs` contains strongly connected components and marks cyclic components;
- `loops` contains natural loops derived from dominator backedges, with the
  header, latches and backedges;
- `dominators` and `post_dominators` contain full block sets, and
  `immediate_dominators`/`immediate_post_dominators` contain the unique real
  immediate block where one exists;
- `blocked_by_unresolved` is true when a reachable block has an unresolved
  control transfer.

Results use stable `BlockId` values, so they can be correlated with CFG JSON
and DOT/Mermaid output. Post-dominators use a virtual exit; when no real exit
exists, the post-dominator maps are empty.

`FunctionCfg::normalize()` (also `cfg_graph::normalize`) mutates a function CFG
and returns a `CfgNormalization` report:

- blocks unreachable from the entry are removed when the function has an entry
  and no reachable unresolved control transfer;
- contiguous blocks connected by a single fallthrough edge are merged,
  including instructions, calls, block cost and outgoing edges;
- `skip_reason` records `NoEntry` or `UnresolvedControlFlow` when unreachable
  removal was intentionally skipped.

Normalization is conservative: unresolved jumps are unknown frontiers, so
unreachable blocks are retained when they could be a target. It is not applied
automatically to the lossless default CFG export; callers opt in when building
an optimized view.

## Unresolved call and jump sites

A block has exactly one call record per call instruction. When a bounded
indirect target set is known, that record has `target: null`, `unresolved:
false` and a non-empty `candidates` array. Each candidate has its own `target`,
`target_function` and `target_name`; the block's call count therefore stays one.
This is used for Embassy's task-poll dispatch, where stores to a task-header
field identify the concrete `TaskStorage<...>::poll` functions plus
`poll_exited`.

A `null_target: true` call record has a statically null function pointer and no
call edge. It is not unresolved: the diagnostic `null-indirect-call-target`
records the dead call site, and DOT/Mermaid render a `null target` note. When
the instruction is unconditional it also cannot return, so its path has no
`call-return` continuation; the call record carries `"noreturn": true`.

A multi-target call record looks like:

```json
{
  "site": "0x80005da",
  "target": null,
  "target_function": null,
  "direct": false,
  "tail": false,
  "heuristic": true,
  "unresolved": false,
  "candidates": [
    { "target": "0x800082a", "target_function": "fn:0x800082a", "target_name": "..." },
    { "target": "0x800085c", "target_function": "fn:0x800085c", "target_name": "..." }
  ]
}
```

`unresolved: true` in a block's `calls` entry means an indirect call or an
indirect tail jump had no static target. A `tail: true` entry records a jump
that leaves the function; unresolved tail jumps are retained as candidates so
the information is not lost. Common causes in Rust images are:

- calls through a register (`call rax`) where the value came from a closure,
  vtable or other runtime computation;
- calls through a GOT/`.data.rel.ro` slot whose dynamic relocation could not be
  applied;
- imported functions reached through an unresolved GOT slot;
- calls through opaque async state machines or trait objects that cannot be
  associated with a plausible vtable candidate.

Relative relocations for the supported architectures are applied when reading
pointer-sized slots, which resolves many `R_*_RELATIVE` GOT entries. Import
GOT slots (`GLOB_DAT`/`JUMP_SLOT`) resolve to synthesized PLT stubs when the
binary has one; imports without a local stub remain unresolved.

Indirect calls and jumps are also resolved through:

- static pointer chains ending in a vtable or function-pointer slot;
- direct memory slots and vtable entries whose bases are statically known;
- ABI arguments of the containing function, evaluated at direct caller sites
  (for example a function-pointer dispatch helper or a C++ virtual call on a
  static object);
- indexed function-pointer call tables, both direct operands such as
  `call [table + index*scale]` and a register loaded from an indexed table
  immediately before the call. The scan is bounded by a recovered comparison
  and by the allocated data symbol or DWARF variable at the table base when
  one exists; matches produce `resolved-call-table` candidate sets. RISC-V
  table-relative
  `slli`/`add`/`load`/`jalr` sequences are included;
- return values of direct callees. A getter or factory such as
  `get_handler()()` is summarized by walking back from each reachable return
  to the ABI return-register definition, including copies, AArch64 `csel` and
  branch-selected returns. A unique target becomes a direct-target call
  record; multiple targets become a bounded candidate set with a
  `resolved-returned-indirect-call` diagnostic;
- local stack slots containing function pointers, including immediate stores
  and branchy assignments. Frame-relative loads are resolved from every
  modeled store to the same slot, so `void (*fn)(void) = handler; fn()` works
  even when the compiler materializes the value through a stack slot;
- DWARF-typed function-pointer fields. A dynamic load such as `ops->run()` is
  checked against aggregate member types; concrete values are read from typed
  global objects and from global pointers to typed objects. The result is a
  bounded `resolved-typed-field-candidates` call set. The field type and the
  object's declared size keep the candidate scan conservative;
- Rust trait-object method slots. Candidate vtable bases come first from
  validated vtable-shaped read-only tables referenced by pointer constants in
  the caller/callee neighborhood. When that produces no method candidate,
  DWARF fat-pointer layouts (`&dyn Trait`, `Box<dyn Trait>`) supply vtable
  pointers from static fat-pointer variables, arrays/registries and nested
  aggregate fields. These produce low-confidence candidate call or tail-call
  edges and a `resolved-trait-object-candidates` diagnostic; a DWARF vtable
  method name is included when available.

A resolved jump whose target lies inside the same function becomes a `branch`
or `jump` CFG edge. A resolved jump to another function is emitted as a call
site with `tail: true`. Unresolved indirect jumps produce
`unresolved-indirect-jump` diagnostics and, when they leave the function, an
unresolved tail-call candidate in `calls`.

### Jump tables

Switch tables are recognized in these layouts:

- x86-64 direct indexed memory: `jmp qword ptr [table + index*8]`;
- x86-64 PIE-relative:
  `lea table(%rip), %rdx; movslq (%rdx,%rdi,4), %rax; add %rdx,%rax; jmp *%rax`;
- x86-64 absolute pointer and offset tables whose indexed load has no base
  register, such as `mov table(,%rdi,8), %rax; jmp *%rax`, or
  `lea table(%rip), %rdx; movslq table(,%rdi,4), %rax;
  add %rdx,%rax; jmp *%rax`;
- AArch64 relative byte and halfword tables such as
  `adr base; ldrb wN, [table, xM]; add base, base, wN, lsl #2; br base`;
- AArch64 signed word-offset tables such as
  `adr base; adr table; ldrsw xN, [table, xM, sxtw #2];
  add base, base, xN; br base`;
- AArch64 absolute-pointer tables such as
  `adrp/add table; ldr xN, [table, xM, lsl #3]; br xN`;
- RISC-V absolute-pointer tables such as
  `slli index, index, 2; ...; add index, index, table; lw target, 0(index); jr target`;
- RISC-V table-relative offset tables used by PIC/PIE code, such as
  `slli index, index, 2; auipc/addi table; add index, index, table;
  lw target, 0(index); add target, target, table; jr target`, where each
  signed 32-bit entry is an offset from the table base.

Entries are read until the first non-executable target, the end of the
containing section, or the bound implied by a preceding guard: `cmp index, N`
or a materialized bound such as `movw; cmp index, bound` on ARM/AArch64/x86,
or `li bound, N` followed by `bltu`/`bgeu` on RISC-V. Guarded tables may span
up to 4096 entries, including inverted guards where the conditional branch
targets the table path and an unconditional jump reaches the default block.
Without a recoverable guard the scan falls back to a 256-entry safety limit.
Each valid entry becomes a CFG successor; entries outside the function become
tail-call candidates. x86 indexed instructions report `indirect` as
`indexed-memory` with `base`, `index`, `scale` and `disp`.

Caller-argument propagation accepts only a unique executable target across the
known callers and marks the resulting call as indirect/medium confidence. If
any known caller cannot be evaluated, the call stays unresolved.
A target that depends on a heap object outside the bounded vtable/field
analysis, on a field with no DWARF function-pointer type, on an unresolved
function return, or on disagreeing callers stays `unresolved` with an
`unresolved-indirect-call` diagnostic rather than being guessed. The CFG JSON
still records the raw instruction, call site and indirect target expression for
each of them.

### DWARF types and variables

The DWARF reader derives a compact type/variable database alongside
subprograms and line ranges:

- `DwarfInfo::aggregates` contains structure/class/union layouts with member
  names, byte offsets, sizes and resolved type names;
- `DwarfInfo::variables` contains globals with `DW_OP_addr`/`DW_OP_addrx`
  locations and frame-relative locals/parameters from `DW_OP_fbreg` or the
  CFA expression, plus their type size and function-pointer classification;
- pointer, reference, typedef, qualifier, subroutine and array types are
  followed through bounded type chains; arrays expose their element count and
  aggregate element type;
- aggregate layouts named `&dyn ...`/`Box<dyn ...>` with `pointer` and
  `vtable` members become trait-object layouts with data/vtable offsets;
- Rust vtable variables and vtable-shaped aggregate types expose vtable
  addresses, header entries and method names;
- `function_pointer_field_at(offset)`, `variable_at(address)`,
  `object_end_at(address)`, `local_variable_at`, `trait_object_layout`,
  `vtable_at` and `vtable_method_at` query the derived data.

Points-to uses this metadata in three places. Function-pointer field offsets
validate dynamic field calls and gather values from typed global objects or
global pointers to those objects. The field-offset search is object-insensitive:
several aggregate types may share an offset, so the result is a bounded set of
low-confidence alternatives rather than a proof of the object's dynamic type.
Trait-object layouts are walked from global fat pointers, including arrays and
nested aggregate fields, to collect vtable bases; these are a fallback after
code-referenced vtable bases, so existing precise candidates keep precedence.
Allocated data-symbol sizes and DWARF variable extents bound indexed call/jump
table scans, including images where a data symbol was stripped but its debug
information survived. Bitfields, anonymous member flattening, location lists
and cross-unit split-DWARF type references are intentionally not reconstructed;
missing metadata falls back to the existing bounded heuristics.

## JSON document

`cfg_schema_version` is `2.50`.
Every document contains image metadata, diagnostics, and the selected
functions. Version 2.50 adds `async_poll` (Rust `async fn` / Embassy `::poll`
discriminant step decomposition with panic-arm pruning) and
`analysis = "abstract"` mode on `[instruction_cache]` / `[data_cache]` (Ferdinand
& Wilhelm Must/May/Persistence abstract LRU interpretation with interprocedural
callee eviction summaries). Version 2.49 adds `stack_usage` (interprocedural worst-case
call-stack depth bounds per function and execution root plus nested ISR
bounds). Version 2.48 adds Physical Memory Attribute (PMA) `cacheable`/`mmio`
region handling (`instructions[].memory_accesses[].cacheable`,
`data_cache.non_cacheable_memory_accesses`) and top-level `crpd` (ECB/UCB
Cache-Related Preemption Delay recovery costs). Version 2.47 adds `CfgMemoryResolution::Stack` (`"stack"`),
`min_bound` on `wcet.flow_facts.loops[]`, and `value-ai` dead-branch
constraints (`max_count = 0` in `wcet.flow_facts.branches[]`). Version 2.46 adds `bcet_cycles` and `bcet_time_ns` (sound best-case
execution-time lower bounds) to per-function `wcet` and top-level
`wcet.roots[]` summaries to pair directly with `PrioritizedTPN` TDG intervals.
Version 2.45 adds the specific loop `iteration` field to
infeasible-path conflict records. Version 2.44 adds `calls` listing every group
of a multi-group cross-function conflict; `call` remains the first group. Version 2.43 adds per-frame call-site addresses to contextual flow-fact metadata. Version 2.42 adds IPET `partitioning` metadata for SESE
region summaries. Version 2.41 adds store-to-load forwarding metadata
(`board_profile_pipeline_store_forwarding`, latency and entry count). Version
2.40 adds data-forwarding metadata
(`board_profile_pipeline_forwarding`, default latency and override count).
Version 2.39 adds register-file port metadata
(`board_profile_pipeline_read_ports` and `write_ports`). Version 2.38 adds
multi-issue pipeline timing metadata, including
the configured issue width and per-resource unit counts. Version 2.37 extends
the pipeline metadata names and deterministic classification to
generic/bounded AArch64 and RISC-V timing models. Version
2.36 adds `return_address_stack` metadata, per-block RAS misses and
`ipet.ras_model`. Version 2.35 adds the `branch_target_buffer`
metadata, per-block BTB misses and `ipet.btb_model`. Version 2.34 adds the `tournament` branch
model and its `choice_initial_state` metadata. Version 2.33 adds the configurable `two-level`
branch model and its `level1_history`/`level2_table` metadata. Version 2.32 adds
the
`local-history` branch model. Version 2.31 adds the
`global-history`/`gshare` branch models and their
`history_bits`/`initial_history` metadata. Version 2.30 adds the
branch-prediction `first_execution` policy and the option to model an unknown
first-execution counter. Version 2.29 adds
the `interprocedural-state-product` branch model and predictor-state
propagation through direct calls. Version 2.28 adds the IPET `pipeline_model`
field and full inter-block pipeline state propagation.
Version 2.27 adds the `ccg` IPET cache flow model and `cache_ccg`
summary. Version 2.26 adds the `conflict-graph` aggregate cache model and
`cache_conflicts` summary. Version 2.25 adds line-split logical-block fields to
instruction cache lines and the `line-split` IPET cache model. Version 2.24
adds cache-line persistence metadata. Version 2.23 adds the IPET
`branch_model` field. Version 2.22 adds
program-level `pipeline` edge-stall metadata. Version 2.21 adds the IPET
`cache_model` field. Version 2.20 adds the
cross-function conflict `call` boundary and per-element `function` fields.
Version 2.19 adds the conflict enforcement `mode` (`aggregate` or `automaton`).
Version 2.18 adds infeasible-path conflict records. Version 2.17
adds optional caller `context` fields to resolved loop, branch and call
flow-fact records. Version 2.16 adds those records.
Version 2.15 adds priority-ceiling blocking, per-task lock hold times and
direct priority-inversion records. Version 2.14 adds per-task
priorities and fixed-priority response-time bounds. Version 2.13 adds per-task
work-conserving response-time bounds. Version 2.12 adds the
discrete-time-expanded feasibility result.
Version 2.11 adds explicit fork/join link constraints. Version 2.10 adds
periodic release bounds (`horizon_ns`, `period_ns`, release offset/jitter).
Version 2.9 adds the Petri state-equation solution,
task activation bounds, cumulative resource budgets and `max_activations`.
Version 2.8 adds the layered `system_model` and its coarse system bound.
Version 2.7 adds multicore
access-budget interference metadata at program and block level. Version 2.6 records the source of each explicit loop
bound, including bounds imported from F4/FFX files. Version 2.5 adds IPET solver results, the
backend name and the flow facts used by the model. Version 2.4 adds per-function
and per-root WCET metadata. Version 2.3 adds region-based data-memory latency metadata. Version
2.2 adds branch-prediction analysis metadata. Version 2.1 adds data-cache
analysis and decoded memory-access metadata. Version 2.0 adds instruction-cache
analysis metadata. Version 1.9 added runtime/API provenance to callback
annotations.
Version 1.8 made the CFG document self-contained: it adds top-level
`timing`, `roots`, `calls`, `concurrency` and `locks`, all sourced from
`ProgramCfg`. `roots` records startup/main/ISR/task/callback/
pointer entries, `calls` is the interprocedural call graph derived from block
call sites, and `concurrency` annotates spawn/join/await/callback/scope call
sites. These arrays are omitted when empty. `pointer_roots` (version 1.7) lists
executable addresses recovered from global pointer-sized data and is omitted
when empty. Version 1.1 adds an optional per-function `inline_frames` list
recovered from DWARF. Version 1.2 scopes diagnostics to the selected functions
and adds `diagnostics_omitted` when other image diagnostics were filtered out.
Version 1.3 adds an optional `no_code` descriptor for functions that have no
machine code in the image. Version 1.4 adds `null_target` to CFG call records
whose target expression is a statically null function pointer. Version 1.5
represents a bounded indirect target set as one call site with a `candidates`
array instead of duplicate call records. Version 1.6 adds function and call
`noreturn` classification and the `noreturn-call` terminator. Version 1.7 adds
a top-level `pointer_roots` array with executable addresses recovered from
global data.

```json
{
  "cfg_schema_version": "2.50",
  "image": { "arch": "riscv32", "...": "..." },
  "timing": { "models": [], "frequency_domains": [] },
  "wcet": {
    "model": "cfg-ipet", "solver": "microlp", "max_states": 0,
    "default_loop_bound": 4, "frequency_hz": 168000000,
    "flow_facts": {
      "source": "board-profile [wcet] + loops.ff",
      "default_loop_bound": 4,
      "bound_nonterminating_loops": true,
      "loops": [
        { "header": "0x800013e", "bound": 7, "min_bound": 7, "source": "loops.ff" },
        { "header": "0x80000d8", "bound": 2, "context": ["main"],
          "source": "context.ffx" }
      ],
      "conflicts": [
        { "function": "fn:0x8000120", "ordered": false, "applied": true,
          "mode": "aggregate", "scope": "function",
          "elements": [
            { "kind": "block", "source": "bb:0x8000120" },
            { "kind": "edge", "source": "bb:0x8000124",
              "target": "bb:0x8000128", "site": "0x8000126" }
          ],
          "source": "conflicts.ffx" },
        { "function": "fn:0x8000138", "ordered": true, "applied": true,
          "mode": "automaton", "scope": "cross-function",
          "call": { "callee": "fn:0x80000d8", "block": "bb:0x800013e",
                    "site": "0x8000140",
                    "continuation": "bb:0x8000144" },
          "elements": [
            { "kind": "block", "function": "fn:0x8000138",
              "source": "bb:0x8000138" },
            { "kind": "block", "function": "fn:0x80000d8",
              "source": "bb:0x80000d8" }
          ],
          "source": "cross.ffx" }
      ]
    },
    "functions_analyzed": 8, "functions_partial": 8,
    "functions_unbounded": 4, "functions_unknown": 0,
    "roots": [
      { "function": "fn:0x800085c", "kind": "task", "name": "sensor_task",
        "status": "partial", "cycles": 87.0, "bcet_cycles": 24.0,
        "time_ns": 517.86, "bcet_time_ns": 142.86 }
    ],
    "caveats": []
  },
  "data_memory": {
    "model": "region-data-wait-states", "functions_analyzed": 20,
    "blocks_analyzed": 72, "accesses": 129, "resolved_accesses": 57,
    "unresolved_accesses": 72, "mapped_accesses": 47,
    "unmapped_accesses": 10, "read_wait_cycles": 21,
    "write_wait_cycles": 34, "wait_cycles": 55, "caveats": []
  },
  "branch_prediction": {
    "model": "btfn", "mispredict_penalty": 3, "max_states": 128,
    "functions_analyzed": 7, "functions_fallback": 0,
    "branches_analyzed": 59, "branches_fallback": 0, "caveats": []
  },
  "multicore": {
    "model": "access-budget", "cores": 4, "core_id": 0,
    "data_read_interference_cycles": 6,
    "data_write_interference_cycles": 6,
    "instruction_fetch_interference_cycles": 2,
    "functions_analyzed": 19, "blocks_analyzed": 156,
    "data_read_accesses": 129, "data_write_accesses": 80,
    "instruction_fetches": 812, "interference_cycles": 3256,
    "caveats": []
  },
  "data_cache": {
    "model": "data-lru", "size": 32768, "line_bytes": 32, "ways": 4, "sets": 256,
    "miss_penalty": 20, "write_allocate": true,
    "entry_state": "cold-per-function", "invalidate_on_call": true,
    "max_states": 128, "memory_accesses": 97, "resolved_memory_accesses": 57,
    "unresolved_memory_accesses": 40, "line_accesses": 57,
    "functions_analyzed": 20, "functions_fallback": 0,
    "blocks_analyzed": 158, "blocks_fallback": 0,
    "persistence": {
      "model": "data-line-split-lru", "loops_analyzed": 3,
      "loops_persistent": 1, "persistent_lines": 2,
      "regions": [
        { "function": "fn:0x8000138", "header": "bb:0x8000200",
          "blocks": 4, "lines": ["0x8000200", "0x8000220"] }
      ],
      "caveats": []
    },
    "caveats": []
  },
  "pipeline": {
    "model": "riscv32-bounded-edge-context",
    "edges": [
      { "function": "fn:0x80000d8", "source": "0x80000e6",
        "target": "0x80000e8", "site": "0x80000e6", "stall_cycles": 3.0 }
    ],
    "caveats": [
      "Pipeline edge stalls are a fallback for IPET functions where the full inter-block state product is unavailable. IPET propagates the full resource/register pipeline state from function entry through the CFG when a state table is available; call-return edges reset the modeled state and memory dependencies are not propagated."
    ]
  },
  "pointer_roots": ["0x8000120", "0x800013c"],
  "roots": [
    { "function": "fn:0x8000138", "kind": "main", "name": "main", "confidence": "high" }
  ],
  "calls": [
    { "caller": "fn:0x8000138", "callee": "fn:0x800014c", "site": "0x800013a",
      "direct": true, "tail": false, "conditional": false, "heuristic": false,
      "unresolved": false, "confidence": "high" }
  ],
  "functions": [
    {
      "id": "fn:0x8000138",
      "primary_name": "main",
      "address": "0x8000138",
      "size": 16,
      "entry": "bb:0x8000138",
      "blocks": [
        {
          "id": "bb:0x8000138",
          "address": "0x8000138",
          "size": 4,
          "terminator": "call",
          "instructions": [
            {
              "address": "0x8000138",
              "size": 2,
              "bytes": "10b5",
              "mnemonic": "push",
              "operands": "{r4, lr}",
              "text": "push {r4, lr}",
              "is_call": false,
              "is_jump": false,
              "is_return": false,
              "is_conditional": false,
              "direct_target": null,
              "indirect": null,
              "memory_accesses": [
                {
                  "kind": "write",
                  "width": 4,
                  "resolution": "unresolved",
                  "base": "sp",
                  "disp": 0
                }
              ],
              "source": { "file": "main.c", "line": 38 }
            },
            {
              "address": "0x800013a",
              "size": 2,
              "bytes": "fff7f1ff",
              "mnemonic": "bl",
              "operands": "#0x8000120",
              "text": "bl #0x8000120",
              "is_call": true,
              "is_jump": false,
              "is_return": false,
              "is_conditional": false,
              "direct_target": "0x8000120",
              "indirect": null,
              "memory_accesses": [],
              "source": { "file": "main.c", "line": 39 }
            }
          ],
          "calls": [
            {
              "site": "0x800013a",
              "target": "0x8000120",
              "target_function": "fn:0x8000120",
              "target_name": "sensor_task",
              "direct": true,
              "tail": false,
              "conditional": false,
              "heuristic": false,
              "unresolved": false
            }
          ],
          "cycles": { "min": 2.0, "max": 4.0 }
        }
      ],
      "edges": [
        {
          "from": "bb:0x8000138",
          "to": "bb:0x800013c",
          "kind": "call-return",
          "site": "0x800013a",
          "conditional": false
        }
      ],
      "recovered_calls": []
    }
  ],
  "diagnostics": [],
  "diagnostics_omitted": 0
}
```

Function selection is also applied to diagnostics: a diagnostic whose related
`function` is outside the selected CFG set is omitted, while global diagnostics
without a function remain. The omitted count is reported as
`diagnostics_omitted` (absent when zero). This keeps a `--reachable-from`
slice from being dominated by unrelated runtime diagnostics.

When `--path-analysis ipet` is selected, each analyzed function also carries
the solver result. `blocks` lists only positive execution counts, ordered by
block address:

```json
"wcet": {
  "status": "partial",
  "cycles": 87.0,
  "bcet_cycles": 24.0,
  "time_ns": 517.86,
  "bcet_time_ns": 142.86,
  "reason": "incomplete-call-or-control-flow-model",
  "unresolved_calls": 0,
  "external_calls": 0,
  "ipet": {
    "solver": "microlp",
    "status": "optimal",
    "objective": 87.0,
    "cache_model": "ccg",
    "cache_ccg": {
      "model": "instruction-ccg-lru", "sets": 4, "nodes": 12,
      "edges": 18, "constraints": 38, "caveats": []
    },
    "cache_conflicts": {
      "model": "line-conflict-graph", "sets": 2, "lines": 5,
      "constraints": 5, "caveats": []
    },
    "branch_model": "state-product",
    "pipeline_model": "state-product",
    "blocks": [
      { "block": "bb:0x800085c", "executions": 1 },
      { "block": "bb:0x800086a", "executions": 1 }
    ]
  }
}
```

A `partial` IPET objective is an estimate over the resolved inputs, not a safe
upper bound. When a cache profile is active, `ipet.cache_model` is
`state-product` for the per-function cache-state product, `ccg` when the
instruction-cache conflict-graph flow model is used, `conflict-graph` when
aggregate per-line conflict bounds are used, `line-split` when only the
per-line first-miss regions apply, or `block-bounds` for the remaining
fallbacks. The full CCG flow models per-set access sequences, per-line first
access misses and same-line hits; it is not built for functions with
call-return edges or unresolved control flow. `cache_ccg` summarizes its
sets/nodes/edges/constraints. Aggregate conflict bounds can still apply after
the concrete cache analysis falls back. `cache_conflicts` summarizes those
bounds. When
a branch-prediction profile is active, `ipet.branch_model` is
`state-product` for the concrete per-function predictor-state product,
`interprocedural-state-product` when the bimodal/global-history/gshare/
local-history/two-level/tournament predictor state and callee branch costs are
propagated through direct calls, and `block-bounds` when the
function falls back to per-block misprediction bounds (unsupported branches,
analysis state-limit fallback, indirect/unresolved/recursive calls, contextual
facts, ordered/cross-function automata or product-size overflow). When a BTB
profile is active, `ipet.btb_model` is `state-product` for the concrete
set-associative LRU BTB state product or `block-bounds` when the function falls
back to per-block miss bounds. When a RAS profile is active,
`ipet.ras_model` is `state-product` for the bounded LIFO stack product or
`block-bounds` when the function falls back to per-return-block bounds. When a
pipeline profile is active,
`ipet.pipeline_model` is `state-product` when IPET propagated the full
per-function pipeline state table through the CFG, or `edge-context` when only
first-order edge stalls were available. The top-level `pipeline.model` names
the selected timing model, for example `riscv32-bounded-edge-context` or
`aarch64-bounded-edge-context`. The state product starts with ready
registers and resources at function entry, carries the exit state across
edges, and resets on call-return edges; it falls back to edge stalls when the
table exceeds its per-function state cap or the ordered/cross-function
automata are selected. When IPET summarizes CFG partitions, `ipet.partitioning` records `model`, the
number of summarized regions, the number of original blocks hidden in region
summaries and model caveats. `sese-branch-regions` is the exact state-free
model: branch-entry SESE regions are solved bottom-up with an entry count of
one, replaced by a per-entry cost block, and expanded when the parent assigns
executions to that block. A summarized region whose entry is the function
entry becomes the new function entry. Fixed per-call-block callee costs are
included in local region models and the final model. A function version
analyzed for a call-site-sensitive FFX context has its own partition summary;
the caveats identify that summary as per-call-site. Recovered call sites
without a containing basic block do not block either partition model; they
stay function-level, are not assigned to a region, and keep the result
`partial` with their count in `unresolved_calls`. Both partition models enforce
supported branch/call facts and infeasible-path constraints in the final parent
model; a region that touches a referenced block stays monolithic. The exact
`sese-branch-regions` model also supports ordered automata, including
cross-function conflicts: regions avoid every automaton element, loop-reset
block (including loop-scoped cross-function resets), all cross-function
call-group boundaries and caller-side pattern elements; the final
automaton or cross-function product enforces the order. `sese-state-product-regions`
keeps ordered and cross-function automata monolithic. Unresolved control-flow
gaps disable partitioning. `sese-state-product-regions`
is used when a cache, pipeline, branch-prediction, BTB or RAS state product is
active. It selects a laminar (nested or disjoint) family of branch-entry
regions that contain no loop header or latch and do not end at a loop header.
Regions are summarized innermost first: every reachable entry product state
gets its worst-cost local path to each reachable exit product state, the entry
and exit states are preserved in the final product graph, and the interior
product nodes are replaced with state-to-state summary edges. Costs and block
counts of a nested region are folded into its enclosing summary. A region
entry state that can reach several exit states may use those exits more freely
in the final IPET than in a concrete execution; the result is therefore a safe
upper bound but can exceed the monolithic state-product objective. Regions
containing loop headers or latches, or ending at a loop header, remain
monolithic.
Block execution counts in `ipet.blocks` are expanded back to original block
IDs; counts inside a state-summarized region describe one worst-cost local path
per entry/exit state and are diagnostic. Partitioning is capped at 4096 blocks,
512 regions, 128 entry states and 256 exit states per region, 20,000 local
product nodes and a bounded scan-work budget; functions outside the eligible
shape use the monolithic IPET model. The top-level `wcet.flow_facts` object records the loop bounds and
defaults used by the model, including bounds imported from F4/FFX files and
conservatively inferred counted-loop bounds; each loop bound carries a
`source` such as `board-profile [wcet]`, an imported file, or
`inferred counted loop`. Resolved non-loop FFX facts appear as
`wcet.flow_facts.branches` (`function`, `site`, `outcome`, `max_count`) and
`wcet.flow_facts.calls` (`function`, `site`, `max_count`). Contextual entries
also carry `context_sites` when at least one caller frame selects a call
instruction; the array is aligned with `context`, with `null` for a
function-level frame. The IPET backend
enforces branch edges and call blocks; the longest-path backend records but does
not enforce non-loop facts and remains a conservative overestimate. Irreducible
cycles that are not covered by natural loop bounds are reported as `unbounded`
instead of producing an unsound model. `blocks` is one optimal solution; alternate optima may distribute
execution counts differently while producing the same objective. See
[flow-facts.md](flow-facts.md) for F4/FFX resolution and merge rules.

When full debug information is present, each function can also carry the unique
inlined subroutine ranges found inside it:

```json
"inline_frames": [
  {
    "name": "<embassy_executor::spawner::Spawner>::spawn::<rust_concurrency::sensor_task::{closure#0}>",
    "linkage_name": "_ZN...",
    "call_site": { "file": "main.rs", "line": 43, "column": 17 },
    "low": "0x800061c",
    "high": "0x80006c2",
    "depth": 4
  }
]
```

Frames are ordered by address and depth; lower `depth` values are outer inline
calls. `low`/`high` are the concrete addresses of that inline instance.
`call_site` is recovered from `DW_AT_call_file`/`DW_AT_call_line` and points at
the source call that was inlined. An instruction belongs to a frame when its
address lies in `[low, high)`, so the list stays compact even for heavily
inlined Rust functions. It is independent of `--no-cfg-instructions`. See
[analysis-profile.md](analysis-profile.md) for the recommended build flags.

### Program metadata

| Field | Meaning |
|---|---|
| `image` | architecture, entry, ELF type and available metadata |
| `timing` | timing models and frequency domains used by block costs |
| `cache` | instruction-cache model parameters, analysis counts, line-split first-miss regions and caveats |
| `data_cache` | data-cache model parameters, access coverage (`non_cacheable_memory_accesses` when non-zero), analysis counts, line-split first-miss regions and caveats |
| `crpd` | Cache-Related Preemption Delay (`ecb-ucb-set-intersection`), per-root I-Cache/D-Cache ECB/UCB counts, self UCB refill bounds and pairwise `max_recovery_cost_cycles` |
| `stack_usage` | worst-case call-stack depth (`value-ai-callgraph-stack`), per-function local and inclusive stack bounds, deepest call chains, and `worst_case_isr_nested_bytes` |
| `async_poll` | Rust `async fn` / Embassy `::poll` discriminant-selected state steps (`step_index`, `is_panic_arm`, `callees`, `[bcet_cycles, wcet_cycles]`) |
| `branch_prediction` | branch-prediction model parameters, branch counts and caveats |
| `branch_target_buffer` | BTB geometry, miss penalty, transfer/function coverage and caveats |
| `return_address_stack` | RAS geometry, miss penalty, return/function coverage and caveats |
| `data_memory` | region-based data-memory latency model, access coverage, wait cycles and caveats |
| `pipeline` | pipeline model parameters and fallback edge stalls: model name, per-edge `source`/`target`/`site` and `stall_cycles`, caveats |
| `multicore` | access-budget interference model, core topology, charged events, total cycles and caveats |
| `wcet` | WCET model (`cfg-longest-path` or `cfg-ipet`), backend/solver, flow facts, per-root results and caveats |
| `system_model` | layered task/place/transition model, concurrency dependencies, activation/periodic/resource budgets, explicit fork/join links, coarse system bound and optional timed feasibility |
| `system_model.timed` | discrete-time-expanded slot model: status, horizon slots, activation/execution-slot counts and caveats |
| `system_model.blocking` | priority-ceiling blocking bounds, direct priority inversions and caveats |
| `system_model.response` | per-task work-conserving or fixed-priority busy-window response bound, included blocking time, deadline/miss flags and caveats |
| `pointer_roots` | function-pointer addresses recovered from data |
| `roots` | startup/main/ISR/task/callback/pointer roots with ISR vector and IRQ |
| `calls` | program call graph: caller, resolved callee or `candidates`, call-site flags and confidence |
| `concurrency` | spawn/join/await/callback-bind/scope annotations attached to call sites |
| `locks` | lock acquire/try-acquire/release events with runtime API and primitive kind |

When an instruction-cache profile is active, each block can carry a `cache`
object with the number of fetch-line accesses, minimum/maximum modeled misses,
the number of cache states reaching the block, and per-line logical-block
records. Each line record has `line` (the cache-line start), `first_address`,
`size` and `instructions` for the split instruction fragment, `accesses`, and
a `classification`: `always-hit`, `always-miss` or `may-hit` across the modeled
entry states. The model assumes a cold cache at each function entry and can
conservatively invalidate state across call-return edges.

When a data-cache profile is active, each block can carry a `data_cache`
object with decoded, resolved and unresolved memory-access counts, modeled
line accesses, minimum/maximum misses, the number of cache states reaching the
block, and per-line read/write and hit/miss ranges. Every line has the same
`always-hit`, `always-miss` or `may-hit` classification used by the
instruction cache. The model assumes a cold cache at each function entry and
can conservatively clear state across call-return edges.

Every instruction with a decoded data-memory access carries a
`memory_accesses` array, including implicit `push`/`pop` stack traffic. Each
entry has a `kind` (`read`, `write` or
`read-write`), an optional resolved `address`, a byte `width`, a `resolution`
(`direct`, `register`, `stack` or `unresolved`), an optional `cacheable` boolean
(set to `false` when overlapping a board `[[memory]]` region configured with
`mmio = true`, `kind = "peripheral"`, or `cacheable = false`, omitted otherwise),
and the original `base`, `index` and
`disp`. Non-cacheable and MMIO accesses bypass D-Cache line allocation and miss
penalties while retaining `data_memory` bus wait states. Stack, indexed and
register-dependent addresses that remain
`unresolved` are counted but excluded from data-cache miss penalties and
state propagation, so modeled hits are optimistic.

When a branch-prediction profile is active, each modeled conditional-branch
block carries a `branch_prediction` object with the branch `site`, minimum and
maximum mispredictions, the number of predictor states reaching the block, a
fallback flag, and one outcome per successor. Each outcome records its actual
direction (`taken` or `not-taken`), the branch-level predicted direction
(`taken`, `not-taken` or `mixed`), and its own misprediction range. An outcome's
`predicted` value is the direction the predictor chose, not whether that
particular successor was selected. The `global-history` model indexes one
shared two-bit pattern table from a global branch-history register; `gshare`
XORs the history with branch-PC bits; `local-history` keeps a local history
register per branch site and indexes the table by branch and local history.
`two-level` selects a global or local level-1 history register and a global or
per-address level-2 table. `tournament` combines global-history and
local-history component predictions with per-branch choice counters.
Program-level metadata records `history_bits` and `initial_history` for history
models, `level1_history`/`level2_table` for `two-level`, and
`choice_initial_state` for `tournament`. `first_execution =
"unknown"` applies to unexecuted pattern-table entries; the history register
still starts from `initial_history`. For counter-based models, IPET may replace
the per-call callee branch bound with an interprocedural summary: each callee is
analyzed branch-only from the caller's concrete predictor state, and every
feasible exit state keeps the maximum branch cost of the callee paths ending
there. The caller product applies that cost at the call edge and continues from
the resulting predictor state. When `first_execution = "unknown"` is selected,
the program-level branch metadata carries `first_execution: "unknown"`; each
unexecuted branch site is evaluated against all four possible two-bit counters,
the worst modeled misprediction is kept, and every resulting counter remains a
possible successor state until that site's first execution makes it concrete.

When a BTB profile is active, a block ending in a modeled taken conditional
branch or jump carries a `btb` object with minimum/maximum misses, the number
of BTB states reaching the block and a fallback flag. Fallthrough fetches,
calls and returns do not probe the BTB. The block `cycles` range includes the
BTB miss penalty.

When a return-address-stack profile is active, function return blocks carry a
`ras` object with minimum/maximum RAS misses, the number of stack states
reaching the block and a fallback flag. The block `cycles` range includes the
RAS return miss penalty.

When per-region data-memory timing is active, each block with data accesses
can carry a `data_memory` object. It records resolved, unresolved, mapped and
unmapped access counts, read and write wait cycles, and a per-region breakdown
with region name, kind, access count, bytes, and read/write wait cycles. An
access spanning multiple regions is split at boundaries and can appear in more
than one region. Wait cycles are included in block `cycles`.

When an in-order pipeline profile is active, the document carries a
`pipeline` object with one entry for each CFG edge that has a positive
inter-block stall. The stall is computed by scheduling the target block with
the source block's local pipeline exit state and subtracting the target's
ready-entry local cost. These edge entries are a fallback: for `ipet`, the
analyzer precomputes a per-function table of reachable pipeline entry states
and their block cost/exit state. IPET's state product then carries the actual
resource/register readiness across CFG edges, including loop-carried state,
and charges the state-dependent pipeline cost instead of the edge stall.
Call-return edges reset the modeled state because the callee's pipeline state
is not part of the caller summary. The table is capped per function; when the
cap is exceeded, or a non-state-product solver is selected, IPET falls back to
the first-order edge stalls. Memory dependencies, exception entry and
cross-function pipeline history are not modeled. The pipeline timing model
remains `statistical`; `longest-path` does not apply inter-block pipeline
state.

When a WCET profile is active, every analyzed function carries a `wcet`
object with a `status` (`bounded`, `partial`, `unbounded` or `unknown`),
optional `cycles` and `time_ns`, the worst-case local block `path`, an
optional reason, and unresolved/external call counts. The top-level `wcet`
object records the model configuration, aggregate function counts and one
result per execution root. A partial result has a finite estimate but
incomplete inputs; an unbounded result has no finite estimate. Paths contain
local block IDs, including repeated blocks for loop iterations.

When a WCET profile is active, the document also carries a layered
`system_model`. It converts each concurrent execution root into a task, emits
one analyzed-core place plus ready/done places and one `execute` transition per
task, records spawn/join/await/callback dependencies, and reports a coarse
`analyzed-core-activation-bounds` bound. It solves the state-equation ILP
relaxation with `microlp`; the total-work bound is separate from
`system_model.response`, which carries per-task work-conserving or
fixed-priority response bounds. Configured `[system]` locks add
`system_model.blocking` with priority-ceiling bounds and direct
priority-inversion records; response entries then include `blocking_ns`.
Exact reachability and a full timed state-class model are not solved yet. With
`[system]`, task activation bounds and cumulative resource-budget constraints
are included. See [layered-model.md](layered-model.md) for the model and
assumptions.

These fields are CFG-native. They are populated from function CFGs and runtime
analysis facts; serializing the CFG JSON is self-contained. `calls`,
`concurrency` and `locks` are scoped to the selected functions; `roots`,
`image`, `timing` and `pointer_roots` describe the program.

### Node semantics

| Field | Meaning |
|---|---|
| `id` | stable `bb:0x...` block ID; CFG node indices are internal |
| `address`, `size` | linked virtual address and byte size |
| `instructions` | full instruction list with raw bytes and control-flow flags |
| `calls` | call sites owned by this block |
| `cycles` | static instruction-cost sum, or local resource/dependency pipeline schedule when an in-order pipeline profile is active; includes profile fetch wait states, instruction-/data-cache miss penalties, data-memory wait cycles, branch misprediction penalties and multicore interference budgets |
| `terminator` | `fallthrough`, `call`, `noreturn-call`, `return`, `branch`, `jump`, `unresolved` |
| `noreturn` | `api` or `control-flow` when the function cannot return; absent otherwise |
| `instructions[].source` | per-instruction file/line/column when DWARF provides it |
| `inline_frames` | unique `DW_TAG_inlined_subroutine` ranges inside the function |
| `wcet` | per-function status, cycles, time, worst-case local path and call coverage |
| `cache` | per-block fetch-line accesses, hit/miss ranges and classification, entry-state count and fallback flag |
| `data_cache` | per-block resolved/unresolved access counts, data-line hit/miss ranges, entry-state count and fallback flag |
| `branch_prediction` | conditional-branch site, per-successor prediction outcomes, misprediction range, entry-state count and fallback flag |
| `data_memory` | per-block access coverage, read/write wait cycles and per-region breakdown |
| `multicore` | per-block charged reads/writes/fetches and added interference cycles |
| `instructions[].memory_accesses` | explicit data-memory operands with kind, address resolution, width and addressing fields |

Functions that have no machine code in the image are still selectable and
renderable. Their `blocks` array is empty and the function carries:

```json
"no_code": {
  "reason": "external",
  "message": "declared external symbol; no machine code in this image"
}
```

`reason` is `external` for PLT/GOT imports and other undefined symbols,
`logical` for zero-size logical task entries created by a runtime spawn rule,
and `unavailable` when no basic blocks could be recovered for another reason.
DOT and Mermaid render a dashed note inside the function cluster instead of an
empty graph. External GOT pseudo-addresses and logical spawn-site addresses are
metadata addresses, not instruction addresses.

`indirect` is retained when known: `register`, `register-memory`, `memory`,
`register-offset`, `indexed-memory`, `table-branch`, `table-load`, or
`branch-table`, with register names, displacement, address, index, scale and
halfword mode. Unresolved indirect
calls and jumps remain explicit rather than being guessed. GOT-only dynamic
imports are represented as zero-size `external` functions; a call `target` may
therefore be the GOT slot pseudo-address of that external node rather than an
executable code address.

### Edge semantics

| `kind` | Meaning |
|---|---|
| `fallthrough` | sequential control flow, including the not-taken side of a conditional |
| `call-return` | continuation after a call that can return; noreturn calls do not create this edge |
| `branch` | taken conditional branch within the function |
| `jump` | direct or statically resolved indirect unconditional jump, including a self-loop |

Calls are not control-flow edges. They are retained on blocks and are rendered
as dashed call-target edges in DOT/Mermaid.

### Noreturn calls and continuation semantics

A call record with `"noreturn": true` cannot return to the instruction after
the call. Its block terminates with `noreturn-call`, has no `call-return`
successor, and is labelled `noreturn` in DOT/Mermaid. Conditional calls are
never marked noreturn because the not-taken path still reaches the
continuation. A call is marked only when every possible target is classified
noreturn; mixed candidate sets retain the continuation. A statically null
target is treated as terminating because executing the call cannot return.

Functions are classified in two ways:

- `api` — a recognized noreturn symbol or ABI entry point, including C
  `abort`/`_exit`/`exit`, `longjmp`, assertion and stack-check failures, C++
  ABI termination/unwind helpers (`__cxa_throw`, `_Unwind_Resume`), Rust
  `core::panicking::*` entry points, allocation failure handlers, and embedded
  system-reset/fatal APIs;
- `control-flow` — the recovered CFG has no path back to the caller. This
  covers halt loops such as `DefaultHandler`, fault stubs, panic handlers, and
  callers that only reach other noreturn functions.

Control-flow classification is a monotone fixed point over the call graph.
Tentative functions are reconsidered after their callees are classified, so a
caller of a user panic handler or a `loop {}` helper becomes noreturn without
an explicit annotation. Unresolved calls and unresolved jumps are treated as
possibly returning; the classifier never guesses noreturn from incomplete
control flow. Once a call site is noreturn, blocks that were reachable only
through its continuation are removed. A shared block that is also reachable
from another branch remains.

The classification is exposed as `CfgFunction.noreturn`
(`api` or `control-flow`). The program call edge is retained in
`ProgramCfg.calls`; only the intra-function continuation and its `call-return`
edge are removed. This preserves call-graph reachability and
call-site cost attribution while preventing impossible post-call paths from
being counted as executable.

`calls` may contain tail calls recovered from indirect jumps (`tail: true`,
usually `direct: false`). `recovered_calls` carries call sites found by the
bounded gap scan after an unresolved indirect jump. They have no proven
containing basic block, so they are kept at function level with
`heuristic: true`; they are not silently dropped from `ProgramCfg.calls`.

## CFG validation

Every analysis validates the complete `ProgramCfg` before returning. The same
checker is available directly:

- `ProgramCfg::validate()`, `validate_with_limit(n)` and `ensure_valid()`;
- `CfgFunction::validate()` and `ensure_valid()`;
- `FunctionCfg::validate()` and `ensure_valid()`.

Validation checks entry and address-map/node consistency, block and
instruction ranges, one call record per call instruction, call-site ownership,
target/candidate/unresolved/null flag combinations, terminator semantics,
edge kinds and sites, duplicate edges, pointer-root duplicates and
cross-function target references. It returns structured
`CfgValidationIssue { code, path, message }` values and a
`CfgValidationError` from `ensure_valid()`.

Reachability is deliberately not required: retained orphan blocks and
intra-function call targets are valid. An invalid CFG produced during analysis
is reported as a fatal validation error rather than being exported.

Deterministic malformed-ELF and CFG-invariant tests run in the normal test
suite. A libFuzzer harness is provided under [`fuzz/`](../fuzz/); it loads
arbitrary bytes through `loader::load_from_bytes`, runs a bounded analysis and
asserts that the CFG validates.

## Current limits

- Calls end their basic block; returning calls continue in a new block, while
  noreturn calls have no continuation. Call targets remain metadata, not
  intra-function CFG edges.
- Recognized jump-table forms on x86-64 (including base-less absolute pointer
  and offset tables), common AArch64 relative
  byte/halfword/word and absolute-pointer layouts, and RISC-V absolute-pointer
  and table-relative offset layouts are expanded. Guarded tables larger than
  256 entries are supported; unguarded scans stay conservative.
  Computed/indirect tables remain unresolved; heap/stack trait-object vtable
  calls use bounded candidate resolution, not full field-sensitive points-to.
- AArch64 exception vectors and RISC-V trap vectors
  need a recognizable vector/trap/exception section or symbol; a bare table
  installed at run time through `VBAR`/`mtvec` is not recovered.
- Pointer roots require a direct pointer-shaped function address in an
  allocated data section. Nested pointer tables, computed function pointers,
  encoded jump tables and pointers built at run time are not chased.
- CFG node IDs are stable within an analysis but are not persisted across
  relinking or address changes.
- Function selection by name requires symbols, unless DWARF provided the name;
  stripped images can still be selected by address.
- IPET remains per-function, but contextual flow facts select caller-chain
  function versions: callee summaries are selected per call chain and
  function-level WCET is the maximum over analyzed contexts. Context enumeration
  is bounded (depth 16, 64 contexts per function, 4096 per program); overflow
  falls back to a conservative context-insensitive model and marks affected
  results `partial`. Flow facts come from `[wcet]`, imported F4/FFX files or
  conservative counted-loop inference. FFX branch/call facts are enforced as
  edge/block constraints in matching contexts. Unordered infeasible-path
  conflicts are enforced when their elements share one function and are either
  outside loops, within one non-nested loop, or span mixed loop/non-loop,
  nested or disjoint loops at invocation scope (binary presence indicators with
  a `sum <= n - 1` cap). A numeric or last iteration scope uses a product
  presence automaton over the selected loop iteration; inside elements are
  tracked only there while outside elements are tracked across the invocation.
  An all-iteration scope uses the common-loop aggregate when available,
  otherwise a presence automaton resetting inside elements per iteration and
  retaining outside elements across the invocation. Cross-function unordered
  conflicts use presence for caller elements and non-empty call groups; a group
  must match within one callee invocation. A loop-scoped conflict resets
  presence at each loop entry and spans its iterations; numeric/last iterations
  track inside items in the selected iteration, all-iteration scopes reset them
  every iteration, and outside items span the invocation. Ordered conflicts use
  aggregate
  constraints when reachability forces the declared order (function-scope
  acyclic order or per-iteration loop-body order); structurally impossible
  sequences add no constraint. Cross-iteration ordered conflicts use a product
  IPET with a sequence-progress automaton: function scope spans the whole
  invocation, loop scope resets on entry, and iteration scope resets on entry
  and each backedge. Cross-function ordered conflicts with one or more direct
  `<call>` groups use a product that inlines each selected callee; each group's
  callee elements must match within one invocation, the callee summary remains
  the cost bound, and a multi-group automaton preserves group order. A
  loop-scoped cross-function conflict uses `scope: "loop"` with `loop_header`;
  its caller-side elements and call boundaries must stay in the declaring
  function's loop, and progress resets on loop entry or, for iteration scope,
  every backedge. Ordered conflicts may use nested `<loop>` contexts: the
  innermost declared loop containing every caller event is selected, lifting to
  an enclosing declared loop when events span child loops, and an iteration
  context pins its declaring loop. If no declared loop contains all caller
  events but some touch a declared loop, a no-iteration ordered conflict uses
  function scope. Numeric, last and all-iteration scopes keep their selected
  loop and let outside events match before/after it. A numeric
  `<iteration number="N">`
  cross-function conflict
  additionally records `iteration: N` and checks only the selected 1-based
  iteration; `iteration: -1` is the last iteration. Numeric iteration scopes
  apply to same-function and cross-function ordered conflicts. The `calls`
  array records every group, with `call` retaining the first group. Product
  states that cannot reach a function exit are pruned so dead circulations
  cannot inflate the objective. The product is capped; exceeding the cap makes
  the function `unknown`.
  Nested-group, repeated-call-site, ambiguous-call-site and duplicate-edge
  conflicts are ignored with warnings; numeric iterations above 256 are also
  ignored conservatively.
  When LRU instruction/data-cache profiles are active, the IPET backend builds
  a per-function product with the concrete cache states, replaces the per-block
  worst-case miss penalty with the modeled misses on each product state, and
  records `ipet.cache_model = "state-product"`. The model assumes a cold cache
  at function entry and resets it on call-return edges; it requires
  `invalidate_on_call = true`, a complete cache analysis and, for the data
  cache, no unresolved memory accesses. When the cache-state product is
  unavailable (ordered/cross-function automata or product overflow), IPET
  builds a full instruction-cache CCG when the function has no call-return
  edges or unresolved control flow. Each cache set gets a source, a sink, and
  one node per `(basic block, cache line)` access. Edges connect consecutive
  accesses in CFG order, including across blocks that do not touch the set;
  loops recirculate flow. Node throughput equals IPET block executions times
  line accesses, and source/sink flow is one. Incoming flow from the same line
  is a guaranteed hit; other incoming flow is conservatively a miss. The
  resulting per-node miss terms replace the block-level cache penalty.
  `ccg` records this model and `cache_ccg` reports the applied set/node/edge
  and constraint counts.

  For data cache, functions with call-return edges, or when CCG results are
  unavailable, IPET splits each block's cache cost into per-cache-line logical
  blocks. A per-line conflict bound limits a line to one miss per loop entry
  plus one potential eviction per access to another line in the same cache
  set: `line-misses <= entries + conflicting-line-accesses`. This bound remains
  valid when the concrete cache analysis falls back. Separately, the concrete
  state graph can prove per-line first-miss when the modeled loop never evicts
  a line after it is loaded; that permits the tighter
  `line-misses <= entries` even when the loop's total set working set exceeds
  the associativity. Non-persistent lines keep per-line block bounds.
  `conflict-graph` records aggregate conflict constraints, `line-split` a
  first-miss-only model, and `block-bounds` the fallback when no eligible loop
  exists, data accesses are unresolved or the model is too large.
  `cache_conflicts` reports the aggregate set/line/constraint counts.
  Branch-prediction
  state IPET follows concrete predictor states from the configured initial
  state when the branch analysis completes, charging the
  actual predicted/actual edge outcome instead of the per-block maximum;
  unsupported branches, analysis fallback, ordered/cross-function automata or
  product-size overflow keep `branch_model = "block-bounds"`. For counter-based
  branch models, direct, statically resolved calls use branch-only callee
  summaries to carry predictor state and callee branch costs through call
  edges, including nested calls; indirect, unresolved or recursive calls,
  contextual facts and summary/state caps fall back to the per-function or
  per-block model.
  With `first_execution = "unknown"`, the first access to each pattern-table
  entry considers all four possible counters and keeps the worst outcome; later
  accesses use the resulting concrete counter. `global-history` (GAg) and
  `gshare` track a global history register and shared pattern table, including
  across direct calls; local-history, two-level and tournament predictors are
  also modeled. The BTB is a separate set-associative state product for
  intra-function taken branches and jumps; call/return targets, indirect call
  targets and cross-function replacement are not modeled. The RAS models a
  per-function bounded LIFO with one symbolic caller entry, push/pop call-return
  edges and return-block hits; recursive nesting and cross-function stack
  occupancy are not modeled. Full inter-block
  pipeline state is integrated into the IPET state product when the
  per-function state table is available, with first-order edge stalls as the
  fallback for ordered/cross-function automata, state-cap overflow or
  non-state-product solvers. The pipeline timing model remains `statistical`
  and is rejected by `--require-safe`.
  Conditional or multi-target call sites and F4 non-loop
  directives are ignored conservatively. Irreducible
  cycles are unbounded, non-terminating bounded loops are `partial`, and a
  `partial` objective is not a safe upper bound. Multicore interference uses an explicit access budget; arbitration
  schedules, shared caches, DMA and concurrency are not modeled. The layered
  `system_model` is an activation/resource-budget state-equation relaxation
  plus response, blocking and slot-based feasibility analyses, not a
  scheduler or exact-reachability analysis.

## PrioritizedTPN TDG Export

In addition to CFG JSON, `cfgtime` exports `PrioritizedTPN` Timed Dependency
Graph (TDG) JSON directly from analyzed Rust `no_std` ELFs:

- `--view tdg`: exports recovered execution roots as TDG `task` nodes with
  outward-rounded integer `[min, max]` intervals (`floor(bcet)`, `ceil(wcet)`),
  `2k + 1` lock-span segments (`[min, max, false]` on critical-section /
  spinlock spans), `configuration.resources`, RTIC priority/`task_place_capacity`
  hints, and strict `wcet_kind` provenance (`"certified"`, `"model"`,
  `"estimated"`, or `"pending"`).
- `--expand-async-steps`: expands multi-state `async fn` / Embassy
  `Future::poll` machines into sequential non-preemptible TDG step nodes
  (`<task>__step_<N>`, `"preemptible": false`) connected by precedence or timer
  delay edges.
- `--features highs`: optional Cargo feature on crate `cfgtime` switching
  IPET ILP solving from default pure-Rust `microlp` to `good_lp/highs`
  (`solver = "highs"`).
- `--populate-tdg <PATH>`: reads an existing `PrioritizedTPN` TDG template
  containing `"wcet_kind": "pending"` tasks and back-annotates `"time"`,
  `"wcet_kind"`, `"wcet_method"`, and `"wcet_artifact"` in place while
  preserving scheduling topology, periods, deadlines, and priorities.
- `--time-unit <cycles|ns|us|ms>`: selects the integer output time unit
  (defaults to `ns` when core clock frequency is known, or `cycles`
  otherwise).
- `--verify-system`: exports or populates the TDG model, invokes `PrioritizedTPN`
  (`ptpn check` and `ptpn analyze --export-metrics`), passes the computed
  `CRPD` `max_recovery_cost_cycles` (quantized to `--time-unit`) via
  `--recovery-cost`, synthesizes bottleneck `advisories` from
  `wcrt_decomposition`, and emits an attributed verification report (`--format
  json` or `--format text`) mapping witness steps and tasks back to ELF
  symbols, addresses, lock names, and DWARF `file:line` source locations.
- `--plan-system`: exports or populates the TDG model and invokes
  `PrioritizedTPN allocate` to search Pareto-optimal multi-core task-to-core
  allocations, attributing the selected core mapping and Pareto frontier back to
  ELF symbols and DWARF source lines (`--require-safe` enforces
  `--require-certified-wcet`).
- `--objective <max-wcrt|max-utilization|max-load>`: allocation objective for
  `--plan-system` (default `max-wcrt`).
- `--max-candidates <N>`: candidate evaluation cap passed to `ptpn allocate`
  (requires `--plan-system`).
- `--num-cpus <N>`: overrides `configuration.num_cpus` and expands task
  `allowed_cores` to `0..N` for `--plan-system`.
- `--ptpn-bin <PATH>`: explicit path to the `PrioritizedTPN` `ptpn` binary
  (requires `--verify-system` or `--plan-system`; defaults to `PTPN_BIN` env
  var or `PATH`).
- `--recovery-cost <N>`: explicit `--recovery-cost` override in `--time-unit`
  (requires `--verify-system`).
