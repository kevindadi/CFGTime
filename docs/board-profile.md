# Board timing profiles

A board profile is an optional, versioned description of the timing facts for a
concrete board. It lets the same ELF be analyzed with board-specific clocks,
memory fetch costs and instruction-cycle overrides without recompiling the
analyzer or hard-coding board constants into the CFG document.

Profiles are disabled by default. Passing `--board-profile PATH` is the only way
to enable one. Profiles apply to CFG analysis; `--view elf` reads only
loader data and rejects the option.

```bash
cfgtime firmware.elf \
  --board-profile examples/profiles/aarch64-baremetal-isr.toml \
  --output cfg.json
```

The file is parsed as TOML unless its extension is `.json`. Schema version 1
profiles remain valid; version 2 adds the optional pipeline, cache,
branch-prediction, branch-target-buffer, return-address-stack, data-memory
timing, multicore, WCET and layered system models. The profile is strictly
validated before analysis:
unknown fields, duplicate selectors, overlapping memory regions, zero
frequencies and invalid cycle ranges are errors.
[`examples/profiles/riscv32-pipeline.toml`](../examples/profiles/riscv32-pipeline.toml)
shows the RISC-V pipeline model,
[`examples/profiles/riscv32-icache.toml`](../examples/profiles/riscv32-icache.toml)
shows an instruction-cache profile,
[`examples/profiles/riscv32-dcache.toml`](../examples/profiles/riscv32-dcache.toml)
shows a data-cache profile,
[`examples/profiles/riscv32-branch-prediction.toml`](../examples/profiles/riscv32-branch-prediction.toml)
shows a branch-prediction profile,
[`examples/profiles/riscv32-data-memory.toml`](../examples/profiles/riscv32-data-memory.toml)
shows per-region data-memory timing,
[`examples/profiles/riscv32-wcet.toml`](../examples/profiles/riscv32-wcet.toml)
shows a WCET profile, and
[`examples/profiles/riscv32-full-stack.toml`](../examples/profiles/riscv32-full-stack.toml)
combines the RISC-V pipeline with fetch/data memory timing, both caches,
branch prediction and WCET.

## Resolution order

1. `--freq` overrides the profile's `clocks.core`.
2. Missing identity fields are filled first: `schema_version` defaults to `2`,
   `id` to `board:default`, and `arch` from the selected `cpu`.
3. The board profile supplies the CPU model, other clock domains, memory
   regions and instruction-cost overrides.
4. Built-in architecture/core tables fill every instruction the profile does
   not override; omitted optional models stay disabled.
5. No profile means the pre-profile behavior: built-in tables and `--freq`
   only.

The profile pins its CPU model. An explicit `--cpu` must name the same model;
a conflict is a configuration error. The profile architecture must match both
the CPU model and the loaded ELF. See [timing-models.md](timing-models.md) for
the available model classes, including bounded AArch64/RISC-V models.

## Default profile template

`--print-default-profile` emits a complete profile for the selected CPU
without requiring an input ELF:

```sh
cfgtime --print-default-profile --cpu riscv64-bounded > board.toml
```

Only `schema_version`, `id`, `arch` and `cpu` are active. `schema_version`
defaults to `2`, `id` defaults to `board:default`, and `arch` is inferred from
`cpu` when omitted, so the minimum valid profile is:

```toml
cpu = "riscv64-bounded"
```

The template lists every supported hardware attribute as a commented example:
clocks, memory regions, instruction costs, pipeline resources, caches, branch
prediction, multicore budget and WCET loop bounds. Omitted sections are
**disabled**. Board-specific values are never guessed: uncomment a section and
replace the example values with verified board data. This keeps the safe
default a disabled model rather than an optimistic one.

## File format

```toml
schema_version = 2
id = "board:rv32-demo"
name = "RV32IMAC Board at 100 MHz"
arch = "riscv32"
cpu = "riscv32-bounded"
confidence = "medium"
unknown_instructions = "warn"
caveats = [
  "Values measured on the target board; instrumentation overhead is removed.",
]

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "flash"
start = 0x0800_0000
size = 0x0010_0000
kind = "flash"
executable = true
fetch_wait_states = 2
fetch_width_bytes = 4

[[memory]]
name = "sram"
start = 0x2000_0000
size = 0x0002_0000
kind = "ram"

[[instruction_costs]]
mnemonic = "ldr"
cycles = { min = 2, max = 3 }

[[instruction_costs]]
class = "divide"
cycles = { min = 2, max = 12 }

[pipeline]
issue_width = 1
branch_penalty = { min = 1, max = 3 }

[[pipeline.instructions]]
mnemonic = "ldr"
resources = ["load_store"]
latency = 2
occupancy = 2
```

### Top-level fields

| Field | Required | Meaning |
|---|---|---|
| `schema_version` | no | Defaults to `2`. Use `1` for board-cost-only profiles, `2` for profiles that use `[pipeline]`, `[instruction_cache]`, `[data_cache]`, `[branch_prediction]`, `[multicore]`, `[wcet]`, `[system]` or per-region data-memory timing. |
| `id` | no | Stable profile identifier recorded in the CFG timing metadata; defaults to `board:default`. |
| `name` | no | Human-readable board name. |
| `arch` | no | `riscv32`, `riscv64`, `aarch64` or `x86-64`; defaults from `cpu`. Architecture-family spellings such as `riscv32imac`, `aarch64-elf` and `x86_64` are normalized. |
| `cpu` | yes | Built-in timing-model name: `riscv32`, `riscv32-bounded`, `riscv64`, `riscv64-bounded`, `aarch64`, `aarch64-bounded`, or `x86-64`. |
| `confidence` | no | Overrides block-timing confidence (`high`, `medium`, `low`, `unknown`); otherwise the base model's confidence is used. |
| `unknown_instructions` | no | `warn` (default) emits a `timing-unknown-instruction` diagnostic; `ignore` suppresses it. The fallback cost still applies. |
| `caveats` | no | Extra caveats copied into the CFG timing metadata and block timing. |
| `[pipeline]` | no | Enables the in-order resource/dependency model for AArch64/RISC-V; see below. |
| `[instruction_cache]` | no | Enables LRU instruction-cache analysis; see below. |
| `[data_cache]` | no | Enables LRU data-cache analysis; see below. |
| `[branch_prediction]` | no | Enables conditional-branch prediction analysis; see below. |
| `[multicore]` | no | Enables access-budget multicore interference; see below. |
| `[wcet]` | no | Enables WCET analysis and selects its flow-bound configuration; see below. |
| `[system]` | no | Supplies task activation bounds and cumulative resource budgets for the layered system model; requires `[wcet]`. |

### Clocks

`[clocks.NAME]` declares a frequency domain `clk:NAME`. `core` is special: it is
used for block `time_ns`, context timing and the default frequency domain.
Other domains are exported in `timing.frequency_domains` for consumers, but
blocks currently reference only `clk:core`.

| Field | Required | Meaning |
|---|---|---|
| `hz` | yes | Clock frequency in hertz; must be positive. |
| `confidence` | no | Frequency confidence; defaults to `medium`. |

When `--freq` is present it replaces the `clk:core` value and source with
`cli`/`high`, while other profile clocks remain `board-profile`. Fetch wait
states are not rescaled: the profile values remain unchanged, and the CFG timing metadata adds a
caveat when the CLI frequency differs from the profile core clock.

### Memory regions

Memory regions must not overlap and must fit in the 64-bit address space.
Executable regions contribute instruction-fetch costs; regions with `data_*`
fields also contribute data-memory wait cycles.

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Unique region name. |
| `start` | yes | First address, inclusive. |
| `size` | yes | Region size in bytes; must be non-zero. |
| `kind` | no | `flash`, `ram`, `peripheral` or `other`; defaults to `other`. |
| `executable` | no | Enables fetch costing for instructions in this region; defaults to `false`. |
| `fetch_wait_states` | no | Wait states added per fetch transaction; defaults to `0`. |
| `fetch_width_bytes` | no | Bytes per instruction-fetch transaction; defaults to `4`. |
| `data_width_bytes` | no | Bytes per data transaction; defaults to `4`; must be positive. |
| `data_read_wait_states` | no | Extra core cycles per data-read transaction; defaults to `0`. |
| `data_write_wait_states` | no | Extra core cycles per data-write transaction; defaults to `0`. |

For each instruction whose address is inside an executable region, the profile
adds:

```text
fetch_cycles = ceil(instruction_size / fetch_width_bytes) * fetch_wait_states
```

This is a deliberately simple first-order model. It does not model prefetch,
bus contention, flash accelerator behavior or exception entry. Data-access
timing, instruction-cache effects and data-cache effects are modeled separately
when the corresponding region fields or profile sections are enabled below.
The generated caveat says so in the CFG metadata. Use a measured
`fetch_wait_states`/`fetch_width_bytes` pair or leave fetch costing disabled
when those effects dominate.

### Data-memory latency

Data-access timing is declared per memory region. The analysis is enabled when
any region declares at least one `data_*` field; it requires
`schema_version = 2`.

```toml
[[memory]]
name = "sram"
start = 0x2000_0000
size = 0x0001_0000
kind = "ram"
data_width_bytes = 4
data_read_wait_states = 1
data_write_wait_states = 1
```

For each statically resolved data access, the analyzer splits the address range
at region boundaries and charges:

```text
wait_cycles = ceil(fragment_bytes / data_width_bytes) * wait_states
```

Reads use `data_read_wait_states`; writes use `data_write_wait_states`; a
read-modify-write access charges both. Wait cycles are added to block `cycles`.
Per-block metadata records resolved, unresolved, mapped and unmapped access
counts, total read/write wait cycles, and a per-region breakdown. Unresolved
stack/indexed accesses and addresses outside every configured region are
counted but add no cycles. Register-derived addresses use the same bounded
backward recovery as data-cache analysis and are not path-sensitive.

This is a standalone bus-timing model. When `[data_cache]` is also enabled,
data-cache miss penalties and data-memory wait cycles are both added, which can
double-count memory latency. Bus contention, arbitration, outstanding requests,
write buffers, prefetch and per-region cacheability are not modeled.

### Pipeline / resource model

The optional `[pipeline]` table switches block costing from independent
instruction sums to an in-order, multiple-issue resource/dependency schedule. It
requires `schema_version = 2`. It is supported for the generic and bounded
AArch64/RISC-V timing models (`riscv32`, `riscv64`, `riscv32-bounded`,
`riscv64-bounded`, `aarch64`, `aarch64-bounded`). Other cores are rejected. Issue is in program order; out-of-order and speculative
issue are not modeled.

| Field | Required | Meaning |
|---|---|---|
| `analysis` | no | Pipeline analysis domain: `"concrete"` (default state enumeration, statistical) or `"abstract"` (monotonic Lower/Upper envelope fixed point, `in-order-abstract`, preserves `Determinism::Bounded` for `--require-safe`). |
| `issue_width` | no | Maximum instructions issued per cycle, `1..8`; defaults to `1`. |
| `resources` | no | Optional table of resource unit counts; unlisted resources have one unit. |
| `register_file` | no | Optional register-file read/write port budgets, applied per issue cycle. |
| `forwarding` | no | Optional data-forwarding/bypass model; disabled when omitted. |
| `store_forwarding` | no | Optional block-local store-to-load forwarding through a store buffer. |
| `branch_penalty` | no | Extra cycles for the block's final branch/call/return, exact or `{ min, max }`; default `1..3`. |

`[pipeline.resources]` maps a resource name used by an instruction to the
number of parallel units (`1..64`). It is required only when a resource has
more than one unit; each name not listed defaults to one unit. Resource
multiplicity is never inferred from `issue_width`.

```toml
[pipeline]
issue_width = 2

[pipeline.resources]
alu = 2
load_store = 1
branch = 1
```

With `issue_width > 1` and no `[pipeline.resources]` table, only instructions
whose resource names differ can co-issue; two ALU operations still serialize on
the default single `alu` unit.

`[pipeline.register_file]` optionally limits register-file ports per issue
cycle:

| Field | Required | Meaning |
|---|---|---|
| `read_ports` | yes | Maximum register reads per issue cycle, `1..64`. |
| `write_ports` | yes | Maximum register writes per issue cycle, `1..64`. |

```toml
[pipeline.register_file]
read_ports = 4
write_ports = 2
```

The scheduler counts Capstone's explicit and implicit register read/write sets.
An instruction joins the current issue cycle only when the cycle has enough
read and write ports; otherwise it starts in the next cycle. An instruction
that needs more accesses than one cycle's ports (for example a multi-register
load) occupies `max(ceil(reads / read_ports), ceil(writes / write_ports))`
consecutive exclusive issue cycles. Ports are budgeted at issue; port cycles
are not added to the instruction's execution latency. Writeback-cycle
contention, banked/FP/vector register-file distinctions and cross-block port
state are not modeled. Omitting the table disables port limits.

`[pipeline.forwarding]` optionally enables data forwarding. The section
presence enables the model; the built-in per-class bypass latencies are used
unless a uniform default or an instruction override is configured.

| Field | Required | Meaning |
|---|---|---|
| `default_latency` | no | Uniform bypass latency for instructions without an override; clamped to the instruction latency. |

```toml
[pipeline.forwarding]
# default_latency = 1

[[pipeline.instructions]]
mnemonic = "mul"
resources = ["mul"]
latency = 3
forwarding_latency = 2
```

`forwarding_latency` on an instruction overrides both the uniform default and
the class preset; it must be between `1` and that instruction's `latency`.
Built-in class bypass latencies:

| Class | RISC-V | AArch64 |
|---|---:|---:|
| load | 2 | 3 |
| store | 1 | 1 |
| push/pop | 2 | 3 |
| ldm/stm | 2 | 3 |
| branch/call/return | 1 | 1 |
| multiply | 2 | 2 |
| divide | 20 | 12 |
| alu/nop/barrier/other | 1 | 1 |

A value equal to the class latency means the result is not readable before
register-file writeback; this is the default for loads and divides, so the
classic load-use interlock remains unless the profile overrides it. Class
presets and a uniform `default_latency` are clamped to the instruction's
configured `latency`; an explicit `forwarding_latency` is validated against it.

Forwarding makes a producer's written registers readable after the bypass
latency, but the producer still completes at its full `latency`: block cost and
basic-block boundaries use full completion. Forwarding therefore does not cross
basic-block boundaries. Multi-cycle register-port access also delays the
earliest forwarding time. Forwarding-network arbitration, partial bypass paths
and writeback-ordering/WAW effects are not modeled. Omitting the section
disables forwarding and consumers wait for full result latency.

`[pipeline.store_forwarding]` optionally enables store-to-load forwarding
within one basic block through a bounded store buffer.

| Field | Required | Meaning |
|---|---|---|
| `latency` | yes | Effective load latency on a forwarding hit, `1..64`; clamped to the load's normal latency. |
| `entries` | yes | Number of tracked store-buffer entries, `1..64`. |

```toml
[pipeline.store_forwarding]
latency = 1
entries = 8
```

A load is forwarded only when it has one read access at the same symbolic
address and width as a tracked store:

- an absolute address, or the same base register and displacement, with no
  index register;
- equal access widths; a newer store that overlaps the load range blocks
  forwarding from an older exact match, and partial-overlap forwarding itself
  is not modeled;
- the newest overlapping store must be an exact match, older than the load's
  issue cycle, and still present in the store buffer.

A simple store is pushed to the buffer after it issues; the oldest entry is
evicted when the buffer is full. A barrier, an unknown/indexed/multi-access
store or any other unrepresentable memory write clears the buffer. A write to
a register used as a tracked base invalidates the affected entries. The
buffer is block-local: it is not carried across CFG edges, and loads in another
basic block are not forwarded. Store-buffer drain/age, aliasing between
distinct symbolic addresses, cross-block forwarding and suppression of
cache/data-memory miss penalties are not modeled. A forwarded load uses
`latency` as its effective result latency; resource occupancy is unchanged.

Each `[[pipeline.instructions]]` entry overrides the built-in class mapping:

| Field | Required | Meaning |
|---|---|---|
| `class` | one selector | Same class names as `[[instruction_costs]]`. |
| `mnemonic` | one selector | Canonical, case-insensitive mnemonic. |
| `resources` | yes | Resource names occupied while issuing, for example `load_store`, `alu`, `mul`, `div`, `branch` or `fpu`. |
| `latency` | yes | Cycles from issue until execution completes and the register-file result is available; must be positive. |
| `forwarding_latency` | no | Cycles from issue until a written result is readable through forwarding; `1..latency`; requires `[pipeline.forwarding]`. |
| `occupancy` | no | Cycles the resources stay busy; defaults to `1`. |

Built-in defaults when no override matches. These are **generic in-order
presets**, not verified timings for a particular board or core; use
`[[pipeline.instructions]]` to record the target core's values.

RISC-V (all RV32/RV64 generic and bounded models):

| Class | Resources | Latency | Occupancy |
|---|---|---|---|
| load | `load_store` | 2 | 1 |
| store | `load_store` | 1 | 1 |
| push/pop | `load_store` | 2 | 1 |
| ldm/stm | `load_store` | 2 | 2 |
| branch/call/return | `branch` | 1 | 1 |
| multiply | `mul` | 3 | 1 |
| divide | `div` | 20 | 1 |
| alu/nop/barrier/other | `alu` | 1 | 1 |

AArch64 (generic and bounded models):

| Class | Resources | Latency | Occupancy |
|---|---|---|---|
| load | `load_store` | 3 | 1 |
| store | `load_store` | 1 | 1 |
| push/pop | `load_store` | 3 | 1 |
| ldm/stm | `load_store` | 3 | 2 |
| branch/call/return | `branch` | 1 | 1 |
| multiply | `mul` | 3 | 1 |
| divide | `div` | 12 | 1 |
| alu/nop/barrier/other | `alu` | 1 | 1 |

The scheduler consumes Capstone's explicit and implicit register read/write
sets. Within a basic block it issues instructions in program order, at most
`issue_width` per cycle. An instruction is eligible when its source registers
are ready, one unit of each required resource is free, the cycle has a free
issue slot, and (when `[pipeline.register_file]` is present) the cycle has
enough read and write ports. When `[pipeline.forwarding]` is present, a source
register becomes readable after the producer's forwarding latency; otherwise
it is readable after full result latency. When
`[pipeline.store_forwarding]` is present, a load matching an older tracked
store uses the configured forwarded-load latency. Each resource has the
configured number of units; instructions sharing a single-unit resource
serialize. Block boundaries are issue boundaries: co-issue across a CFG edge
is not modeled. `branch_penalty` is added when the block's last instruction is
a branch, call or return; conditional transfers use the worst case. Fetch wait
states are charged per instruction and are not reduced by co-issue; fetch
bandwidth is not modeled.

Register readiness is assumed ready at block entry for block-local costing.
For `--path-analysis ipet`, the analyzer builds a per-function table of
pipeline entry states reachable from function entry, starting with ready
registers and resources, and the IPET state product carries the actual
resource/register readiness across CFG edges. The state records the sorted
free times of every busy resource unit, so multiple units remain distinct
across a block boundary. This includes loop-carried accumulation. Call-return
edges reset the modeled state because the callee's pipeline state is not part
of the caller summary. Memory dependencies, exception entry,
speculative/out-of-order execution, cross-block co-issue and cross-function
pipeline state are not modeled. Register-file ports are modeled only when
`[pipeline.register_file]` is present; writeback-cycle contention,
banked/FP/vector register-file distinctions and cross-block port state are not
modeled. Data forwarding is modeled only when `[pipeline.forwarding]` is
present; forwarding-network arbitration, partial bypass paths, writeback
ordering/WAW effects and cross-block forwarding are not modeled.
Store-to-load forwarding is modeled only when
`[pipeline.store_forwarding]` is present; store-buffer drain/age,
partial-overlap and distinct-symbolic-alias forwarding, cross-block forwarding
and suppression of cache/data-memory miss penalties are not modeled. Caches and
branch prediction are modeled separately when their profile sections are
enabled.
Block-local costs are therefore pipeline-aware estimates, not WCET bounds.
While the pipeline model is active the CFG marks the timing model
`statistical`, and a generated caveat records the limitation. This also applies
to the bounded AArch64/RISC-V timing models: enabling `[pipeline]` replaces
their additive base table, so `--require-safe` rejects the run. The generated
metadata records `bounded_cost_table = "replaced-by-pipeline"` and
`pipeline_overlap = "profile-pipeline-schedule"` for those models.

The built-in class presets are labeled as generic in-order estimates in the
model caveats. For a certifiable performance study, override every class used
by the application with values from the target core's manual or measurement.
The pipeline model only affects block-cycle estimates; the bounded base table
remains available when `[pipeline]` is omitted.

For `--path-analysis ipet`, the full state product is the primary pipeline
model. When the per-function state table exceeds its cap, or an
ordered/cross-function automaton solver is selected, IPET falls back to a
**first-order edge-context stall** for every CFG edge: it schedules the target
block using the source block's local exit resource/register state and adds the
difference over the target's ready-entry cost to the objective for that edge.
The result remains a statistical estimate, not a safe WCET bound. The
`longest-path` backend uses block-local pipeline costs and does not apply
inter-block pipeline state.

When `[pipeline]` is active, block `cycles` come from this schedule, including
profile fetch wait states. `[[instruction_costs]]` remains the fallback for
non-pipeline analysis and per-instruction detail; it is not added to the
pipeline schedule.

### Instruction cache

The optional `[instruction_cache]` table enables intra-function instruction-cache
analysis. It requires `schema_version = 2`.

| Field | Required | Meaning |
|---|---|---|
| `size` | yes | Total cache size in bytes; must be divisible by `line_bytes * ways`. |
| `line_bytes` | yes | Line size in bytes; must be a positive power of two. |
| `ways` | yes | Associativity; must be positive. |
| `replacement` | no | `lru` (the only supported policy). |
| `miss_penalty` | yes | Extra core cycles charged for each modeled miss; must be positive. |
| `invalidate_on_call` | no | Clear modeled state across call-return edges; defaults to `true`. |
| `max_states` | no | Maximum concrete cache states per block; defaults to `128`. |

```toml
[instruction_cache]
size = 16_384
line_bytes = 32
ways = 4
replacement = "lru"
miss_penalty = 20
invalidate_on_call = true
max_states = 128
```

Each function is analyzed from a **cold** cache at its entry. The analyzer
propagates concrete LRU states along intra-function CFG edges, classifies line
hits and misses, and adds `misses * miss_penalty` to block cycles. Multiple
states reaching a block produce a min/max cost range; each line is classified
as `always-hit`, `always-miss` or `may-hit` across those states. Each line entry
is a **line-split logical block**: `first_address`, `size` and `instructions`
identify the instruction fragment in that cache line, and `accesses` counts its
fetch line accesses. If a block exceeds `max_states`, the function falls back to
an all-miss upper bound.

The analysis is local: it does not model inter-function cache state, prefetch,
data-cache effects, bus contention or execution-count/loop bounds. With
`invalidate_on_call = true`, call-return edges conservatively clear the state.

With `--path-analysis ipet`, a completed instruction-cache analysis and
`invalidate_on_call = true` enable a per-function cache-state product: IPET
replaces the per-block worst-case miss penalty with the misses modeled on each
cache-state transition, so loop reuse is not charged a miss on every iteration.
If the concrete product is unavailable, for example with ordered/cross-function
automata or product-size overflow, IPET builds a full instruction-cache
**cache conflict graph (CCG)** when the function has no call-return edges and
no unresolved control flow. For each cache set the graph has a source, a sink,
and one node per `(basic block, cache line)` access. Edges connect consecutive
accesses in CFG order, including across blocks that do not access the set;
loops recirculate flow. Node throughput equals IPET block executions times
line accesses, and source/sink flow is one. Incoming flow from the same line is
a guaranteed hit; incoming flow from a different line is conservatively a
miss. The resulting per-node miss terms replace the block-level cache penalty.
`ipet.cache_model = "ccg"` records this model and `ipet.cache_ccg` reports the
sets, nodes, edges and constraints.

When CCG is unavailable, IPET falls back to **line splitting**. Each block's
instruction-fetch cost is split into per-cache-line logical blocks;
`cache.lines` records the line, first instruction address, covered bytes,
instruction count, accesses and hit/miss range. First-miss is proved per line
from the concrete state graph: a line qualifies when the modeled loop never
evicts it after it is loaded. This is more precise than a whole-loop working-set
check, because a line can persist even when the loop's total set working set is
larger than the associativity. IPET permits at most one miss per persistent
line per loop entry; non-persistent lines retain per-line block bounds. The
line-split regions are recorded in `cache.persistence`.

When per-line block bounds are still active, IPET also builds an **aggregate
cache conflict graph** per loop and cache set and adds:

```text
line-misses <= loop-entries + sum(accesses to other lines in the same set)
```

Every miss after the first one in a loop entry must follow an access to a
different line that can evict the line, so this is a sound upper bound. It is
independent of the concrete cache categories and therefore also applies when
the cache analysis falls back to all-miss block bounds. It skips loops with
call-return invalidation or non-header entries. `ipet.cache_model` records
`state-product`, `ccg`, `conflict-graph`, `line-split` or `block-bounds`, and
`ipet.cache_conflicts` reports the applied aggregate sets, lines and
constraints. Cache-analysis fallback alone no longer forces `block-bounds`;
unresolved data addresses, loops with calls, multi-entry loops, no eligible
loop or model-size overflow do. `--require-safe` rejects
`invalidate_on_call = false` because inter-function cache state is not modeled.

### Data cache

The optional `[data_cache]` table enables intra-function data-cache analysis.
It requires `schema_version = 2`.

| Field | Required | Meaning |
|---|---|---|
| `size` | yes | Total cache size in bytes; must be divisible by `line_bytes * ways`. |
| `line_bytes` | yes | Line size in bytes; must be a positive power of two. |
| `ways` | yes | Associativity; must be positive. |
| `replacement` | no | `lru` (the only supported policy). |
| `miss_penalty` | yes | Extra core cycles charged for each modeled miss; must be positive. |
| `write_allocate` | no | Allocate a line on a store miss; defaults to `true`. |
| `invalidate_on_call` | no | Clear modeled state across call-return edges; defaults to `true`. |
| `max_states` | no | Maximum concrete cache states per block; defaults to `128`. |

```toml
[data_cache]
size = 32_768
line_bytes = 32
ways = 4
replacement = "lru"
miss_penalty = 20
write_allocate = true
invalidate_on_call = true
max_states = 128
```

The analyzer consumes explicit data-memory operands decoded by Capstone plus
implicit `push`/`pop` stack traffic. A PC-relative or absolute operand is used
directly. A base register is resolved
with the same bounded backward value recovery used for pointer roots; stack,
indexed and otherwise unknown addresses are counted in the metadata but are
not simulated. Each function starts from a **cold** cache. The analyzer
propagates concrete LRU states along intra-function CFG edges, adds
`misses * miss_penalty` to block cycles, and reports min/max ranges and
per-line `always-hit`, `always-miss` or `may-hit` classifications. With
`write_allocate = false`, a store miss does not install a line. If a block
exceeds `max_states`, the function falls back to an all-miss bound for its
resolved accesses.

The data-cache model is local and partial: it treats every resolved address
as cacheable, and does not model dirty-line writeback, store buffers, prefetch,
stack addresses, inter-function cache state, execution counts or bus
contention. Base-register recovery is not path-sensitive. Unresolved accesses are reported as
`unresolved_memory_accesses`; they are excluded from miss penalties and cache
state propagation, so modeled hits are optimistic. With
`invalidate_on_call = true`, call-return edges conservatively clear the state.

IPET uses the same cache-state product as the instruction cache when the
data-cache analysis completes, `invalidate_on_call = true`, and every reachable
block has zero unresolved accesses. When the product is unavailable, data-cache
line splitting and conflict-graph bounds apply. The conflict bound counts all
accesses to other lines in the same set, which over-approximates evictions when
`write_allocate = false`; this remains sound. First-miss regions are recorded
in `data_cache.persistence`. With `write_allocate = false`, lines with any
store are excluded from the first-miss claim because a store miss does not
install a line; purely written lines also do not occupy a set. Unresolved data
accesses disable the concrete model and keep per-block cache bounds
(`ipet.cache_model = "block-bounds"`); they are still rejected by
`--require-safe`, as is `invalidate_on_call = false`.

### Branch prediction

The optional `[branch_prediction]` table enables conditional-branch direction
analysis. It requires `schema_version = 2`.

| Field | Required | Meaning |
|---|---|---|
| `model` | yes | `static-not-taken`, `static-taken`, `btfn` (backward-taken/forward-not-taken), `bimodal`, `global-history` (GAg), `gshare`, `local-history`, `two-level` or `tournament`. |
| `mispredict_penalty` | yes | Extra core cycles charged for each modeled misprediction; must be positive. |
| `initial_state` | no | Initial two-bit pattern-table counter: `strongly-not-taken`, `weakly-not-taken` (default), `weakly-taken` or `strongly-taken`. Used by counter-based models and ignored for `first_execution = "unknown"` first accesses. |
| `first_execution` | no | `initial` (default) starts each table entry at `initial_state`; `unknown` treats an unexecuted table entry's counter as unknown and considers all four two-bit values, charging the worst modeled outcome. Used by `bimodal`, `global-history` and `gshare`. |
| `history_bits` | history models | Width of the global or per-branch local history register, `1..=16`. Required for `global-history`/`gshare`/`local-history`/`two-level`; the history/pattern table has `2^history_bits` entries. |
| `initial_history` | history models | Initial history-register value; must fit in `history_bits`. Required for `global-history`/`gshare`/`local-history`/`two-level`. |
| `level1_history` | `two-level` | `global` or `local`: whether the level-1 history register is shared or per branch site. Required for `two-level`. |
| `level2_table` | `two-level` | `global` or `per-address`: whether the pattern table is shared or indexed by branch address. Required for `two-level`. |
| `choice_initial_state` | no | Initial two-bit choice counter for `tournament`: the same four state names as `initial_state`; defaults to `weakly-not-taken`. |
| `max_states` | no | Maximum concrete predictor states per block; defaults to `128`. |

```toml
[branch_prediction]
model = "btfn"
mispredict_penalty = 3
max_states = 128
```

Static policies predict every conditional branch in one direction. `btfn`
predicts taken when the taken target lies below the branch instruction, and
not-taken when it lies forward. `bimodal` keeps a two-bit local
saturating counter per branch site, starts each branch site from `initial_state`
under the default policy, and updates the counter with each modeled
taken/not-taken outcome. `global-history` keeps one global branch-history
register and indexes one shared two-bit pattern table by that register (GAg);
`gshare` indexes the table by the history XOR branch-PC bits. `local-history`
keeps one local history register per branch site and indexes the pattern table
by the branch site and that local history. `two-level` makes the two levels
explicit:
- `level1_history = "global"` uses one shared history register (GAg/GAs);
  `"local"` uses one register per branch site (PAg/PAs).
- `level2_table = "global"` shares one pattern table (GAg/PAg);
  `"per-address"` indexes it by branch address (GAs/PAs).
`tournament` runs both a global-history component and a local-history
component. A per-branch two-bit choice counter selects between their
predictions; it moves toward the component that predicted correctly and away
from the one that predicted incorrectly. Both component histories and counters,
and the choice counter, survive loops and direct calls. All history models
update their history with every modeled conditional outcome. The pattern table
has `2^history_bits` entries per index, so only the low history/PC bits select a
counter.

With `first_execution = "unknown"`, a table entry that has not executed yet is
evaluated against all four possible two-bit counters; each actual edge keeps
the maximum modeled misprediction and all possible resulting counters. After
that first access the entry has concrete history, and the `seen` marker
survives calls and loops. The global history register still starts from
`initial_history`; `first_execution` controls pattern-table entries, not the
register's reset value. Only conditional branches with exactly one taken edge
and one fallthrough edge are modeled. Indirect/table target prediction,
return-address stacks and tournament component pairs other than global+local
are not modeled by the direction predictor; target caching is modeled
separately by `[branch_target_buffer]`.

The analyzer propagates concrete predictor states over each function CFG and
adds `mispredicts * mispredict_penalty` to block cycle ranges. Because a block
can branch to either successor, its cost range includes the minimum and
maximum misprediction count across both outcomes and all modeled entry states;
path-specific branch/predictor correlation is not modeled. If a block exceeds
`max_states`, the function falls back to an all-mispredict bound. The
standalone block-range analysis starts each function from the configured
predictor state and does not model callee branches; the IPET summary below
extends predictor state across direct calls.

With `--path-analysis ipet`, a completed branch analysis without fallback
enables a per-function predictor-state product. IPET tracks the concrete
predictor state through the product, charges the modeled prediction for the
actual edge rather than the block-level maximum, and records
`ipet.branch_model = "state-product"`. This can remove repeated loop
mispredictions after predictor warm-up.

For counter-based models (`bimodal`, `global-history`, `gshare`,
`local-history`, `two-level`, `tournament`), IPET also builds branch-only
callee summaries. A summary maps one concrete caller
predictor state to the feasible callee exit states and the maximum branch cost
of the callee paths reaching each exit. At
a direct, statically resolved call edge, IPET charges that branch cost and
continues from the callee exit state, so predictor counters survive into
later calls and nested callees. This records
`ipet.branch_model = "interprocedural-state-product"`. The caller uses a
branch-excluded callee WCET (computed by a separate pass) plus the
state-specific branch cost. Indirect, unresolved or recursive calls,
contextual flow facts, branch-analysis fallback, ordered/cross-function
automata and the branch-effect (4096 states) and exit-state (256 per summary)
caps fall back to the per-function `state-product` or `block-bounds` model.
Global-, local-, two-level and global/local tournament predictors are modeled;
other component pairs are not.

### Branch target buffer

The optional `[branch_target_buffer]` table enables a set-associative LRU BTB
for intra-function taken conditional branches and jump edges. It requires
`schema_version = 2`.

| Field | Required | Meaning |
|---|---|---|
| `entries` | yes | Total BTB entries; must be positive and divisible by `ways`. |
| `ways` | yes | Associativity; `entries / ways` sets. |
| `miss_penalty` | yes | Cycles charged for a cold, target-change or replacement miss; must be positive. |
| `max_states` | no | Maximum distinct BTB states per block; defaults to `128`. |

```toml
[branch_target_buffer]
entries = 64
ways = 2
miss_penalty = 2
max_states = 128
```

The BTB is indexed by branch PC and stores a target address in each way; a
matching site and target is a hit, a changed target or cold set access is a
miss, and the least-recently-used entry is replaced. A taken conditional branch
and a jump probe the BTB; fallthrough fetches do not. Calls, returns, indirect
call targets and cross-function BTB replacement are not modeled. BTB state
starts cold at function entry and is preserved across modeled call-return
edges. `--path-analysis ipet` uses a concrete BTB state product when the
analysis completes and records `ipet.btb_model = "state-product"`; fallback
functions use `block-bounds`. The BTB timing model is `statistical` and is
rejected by `--require-safe`.

### Return address stack

The optional `[return_address_stack]` table enables a bounded LIFO return
address stack. It requires `schema_version = 2`.

| Field | Required | Meaning |
|---|---|---|
| `entries` | yes | Number of modeled return-address entries; must be positive. |
| `miss_penalty` | yes | Cycles charged for a return-target miss; must be positive. |
| `max_states` | no | Maximum distinct RAS states per block; defaults to `128`. |

```toml
[return_address_stack]
entries = 8
miss_penalty = 2
max_states = 128
```

Each function starts with one symbolic caller-return entry. A call-return edge
models the callee return as a push of the continuation address followed by a
pop; a full stack evicts the oldest entry. A function return is a hit only when
the symbolic entry is still on top. Recursive nesting, indirect return-target
prediction and cross-function stack occupancy are not modeled. The RAS timing
model is `statistical` and rejected by `--require-safe`; with
`--path-analysis ipet` it uses `ipet.ras_model = "state-product"` or
`block-bounds` when the state product is unavailable.

### Multicore interference

The optional `[multicore]` table enables an explicit **access-budget**
interference model for one core in a multicore system. It requires
`schema_version = 2`.

| Field | Required | Meaning |
|---|---|---|
| `model` | no | `"access-budget"` (default), `"tdma"`, `"round-robin"`, or `"fixed-priority"`. |
| `cores` | yes | Total cores in the system; must be at least 2. |
| `core_id` | no | Core analyzed by this run, zero-based; defaults to `0` and must be `< cores`. |
| `bus_slot_cycles` | conditional | Bus slot duration in cycles (`>= 1`); required for `"tdma"`, `"round-robin"`, and `"fixed-priority"`. |
| `bus_slots_per_frame` | no | Slots per TDMA frame (`>= cores`, defaults to `cores`). |
| `higher_priority_cores` | no | Number of higher-priority cores (`< cores`, defaults to `core_id`) for `"fixed-priority"`. |
| `max_burst_transactions` | no | Maximum consecutive transactions (`>= 1`, defaults to `1`) for `"fixed-priority"`. |
| `data_read_interference_cycles` | no | Additional worst-case interference cycles charged per decoded data read; defaults to `0`. |
| `data_write_interference_cycles` | no | Worst-case interference cycles charged per decoded data write; defaults to `0`. |
| `instruction_fetch_interference_cycles` | no | Worst-case interference cycles charged per decoded instruction fetch; defaults to `0`. |
| `confidence` | no | Confidence in the budget. |
| `caveats` | no | Profile-specific caveats copied into the CFG. |

```toml
[multicore]
model = "access-budget"
cores = 4
core_id = 0
data_read_interference_cycles = 6
data_write_interference_cycles = 6
instruction_fetch_interference_cycles = 2
confidence = "low"

caveats = [
  "Budget derived from the shared-bus worst-case request analysis.",
]
```

The analysis charges every decoded data access, including unresolved
stack/register accesses, and one fetch per decoded instruction. A read-modify-write
access is charged both the read and write budget. The total is added to each
block's cycle range before WCET/IPET analysis, so the resulting bound includes the
interference budget. Per-block attribution and program totals are recorded in
CFG JSON and text output.

This model is a budget, not a reconstructed schedule. It does not model TDMA or
round-robin arbitration, shared caches, DMA, memory-controller queues or the
other cores' actual workloads. A multicore safety claim needs a `[multicore]`
section with budgets that are justified for the target; without it the bound is
single-core. See [timing-models.md](timing-models.md) for the base core model.

### WCET

The optional `[wcet]` table enables worst-case execution-time analysis. It
requires `schema_version = 2`. The backend is selected on the command line:

- `--path-analysis longest-path` (default): CFG longest path with bounded loop
  visits and bottom-up callee summaries.
- `--path-analysis ipet`: IPET integer-linear program over block and edge
  execution counts, solved with the pure-Rust `microlp` backend.

Both backends consume the same loop bounds. Bounds can also be imported from
F4 `.ff` or FFX files with `--flowfacts`; imported explicit bounds merge with
profile bounds conservatively (larger wins), and an imported bound overrides
the profile's default bound. See [flow-facts.md](flow-facts.md).

| Field | Required | Meaning |
|---|---|---|
| `auto_loop_bounds` | no | Enable conservative counted-loop inference; defaults to `true`. Explicit profile/F4/FFX bounds always win unless the inferred bound is larger, which is kept conservatively with a warning. |
| `default_loop_bound` | no | Maximum iterations for natural loops without a specific bound. If omitted, unbounded loops make the containing function unbounded. |
| `bound_nonterminating_loops` | no | Apply loop bounds to natural loops with no static exit and mark the result `partial`; defaults to `false`. |
| `max_states` | no | Maximum unrolled predictor-free CFG states per function for `longest-path`; defaults to `100000`. Ignored by IPET. |
| `[[wcet.loop_bounds]]` | no | Per-loop overrides with `header` (block address) and `bound` (positive maximum iterations). |

```toml
[wcet]
auto_loop_bounds = true
default_loop_bound = 4
bound_nonterminating_loops = true
max_states = 20_000

[[wcet.loop_bounds]]
header = 0x0800_0100
bound = 100
```

Automatic inference recognizes canonical counted loops only:

- one natural loop with one latch and one exit edge;
- a constant induction-register initialization that dominates the header;
- exactly one constant self-update (`add`/`sub` immediate) on every path to
  the latch;
- an adjacent `cmp` + conditional branch, a flag-setting `subs`/`adds` +
  branch, or a RISC-V branch against the zero register;
- no calls or other writes to the induction register on the initialization
  path or in the loop;
- a positive signed-32-bit counter range that does not wrap.

Anything else remains unbounded and requires an explicit fact. Inferred bounds
are recorded in `flow_facts.loops` with an `inferred counted loop` source.

The longest-path backend takes each block's upper cycle bound, computes the
longest path through the function CFG, and adds callee WCET summaries at call
sites. Loop visit counts are bounded; nested inner-loop counters reset when an
outer backedge is taken.

The IPET backend maximizes `sum(block_upper_bound * executions)` subject to
flow conservation, loop bounds and callee summaries. The solver result includes
the positive block execution counts (`functions[].wcet.ipet.blocks`). A cycle
that remains after removing all natural-loop backedges is irreducible and is
reported as `unbounded` instead of producing an unsound constraint set.
Non-terminating natural loops use a synthetic exit to make the bounded model
feasible and are marked `partial`.

Both backends mark functions with unresolved calls, external calls, unresolved
control flow or missing block timing as `partial`. Functions in recursive
call-graph SCCs are unbounded. A `partial` result is an estimate over the
resolved inputs, not a safe upper bound.

Use `--require-safe` for a certification-style run. The gate requires the IPET
backend, a timing model whose determinism is `deterministic` or `bounded`,
complete instruction classification (no fallback-mnemonic costs), complete
data-cache/data-memory address coverage (no unresolved or unmapped accesses),
and a `bounded` result for every execution root. Bounded abstract
AArch64/RISC-V models also require a board profile with at least one memory
region. The analyzer fails before emitting the CFG if any of these conditions
is not met:

```sh
cfgtime firmware.elf --board-profile board.toml \
  --path-analysis ipet --require-safe --format json --output wcet.json
```

When a core frequency is known, per-function and per-root `time_ns` values are
emitted. Results are per execution root from `ProgramCfg.roots`; they are not a
system-level WCET across preempting interrupts or concurrent tasks. The model is
a static estimate, not a hardware proof: cache/branch/data-memory results are
local, loops outside the recognized counted-loop patterns need explicit
bounds, and interrupts, DMA, bus contention and concurrency are outside the
analysis.

### Layered system model

The optional `[system]` table supplies activation bounds and cumulative resource
budgets for the `system_model`. It requires `schema_version = 2` and a `[wcet]`
section. Without `[system]`, each concurrent execution root has activation
bound 1 and no shared resource budgets.

```toml
[system]
horizon_ns = 5_000_000       # required when any task has period_ns
slot_ns = 100_000            # enables the discrete-time-expanded model
blocking_model = "priority-ceiling"  # enables blocking/priority-inversion analysis

[[system.tasks]]
target = "sensor_task"       # function name, symbol, task name or 0x address
priority = 3                 # larger values run first; enables fixed-priority response
period_ns = 1_000_000        # derives a release upper bound
release_offset_ns = 0        # default: 0
release_jitter_ns = 0        # default: 0
deadline_ns = 2_000_000      # relative deadline for timed and response analysis
resources = { bus = 1 }      # units consumed per activation
locks = { uart = 800 }       # max hold time per critical section, in ns

[[system.resources]]
name = "bus"
capacity = 4                 # units available in the bound window

[[system.locks]]
name = "uart"                # mutex-like lock used by blocking analysis

[[system.links]]
from = "app_main"
to = "sensor_task"
kind = "fork"                # fork or join
count = 2                    # default: 1
```

| Field | Required | Meaning |
|---|---|---|
| `[system].horizon_ns` | with period | Bound window in nanoseconds; required when any task has `period_ns` or `slot_ns`. |
| `[system].slot_ns` | no | Positive time-slot width; enables discrete-time-expanded feasibility analysis and requires `horizon_ns`. |
| `[system].blocking_model` | with locks | `priority-ceiling` enables blocking and direct priority-inversion analysis. It requires a distinct priority for every contributing task. |
| `[[system.tasks]].target` | yes | Function/task selector: full name, last `::` segment, symbol, or `0x` address. It must resolve to exactly one concurrent execution root. |
| `[[system.tasks]].priority` | no | Fixed scheduling priority; larger values run first. All contributing tasks need a priority to enable fixed-priority response analysis. |
| `[[system.tasks]].activations` | no | Explicit activation upper bound; positive. Ignored for the default only when a period is supplied. |
| `[[system.tasks]].period_ns` | no | Release period in nanoseconds; positive. Derives the activation bound from `horizon_ns`. |
| `[[system.tasks]].release_offset_ns` | no | First-release offset from the window start; default `0`; requires `period_ns`. |
| `[[system.tasks]].release_jitter_ns` | no | Conservative first-release jitter; default `0`; requires `period_ns`. |
| `[[system.tasks]].deadline_ns` | no | Relative deadline from each release for timed feasibility and the response-time deadline check; positive. |
| `[[system.tasks]].resources` | no | Inline map of resource name to units consumed per activation. |
| `[[system.tasks]].locks` | no | Inline map of lock name to the maximum hold time in nanoseconds for one critical section. Requires `blocking_model`. |
| `[[system.resources]].name` | yes | Resource budget name. |
| `[[system.resources]].capacity` | yes | Positive units available in the bound window. |
| `[[system.locks]].name` | yes | Mutex-like lock name used by blocking analysis. |
| `[[system.links]].from` | yes | Source task selector; must resolve to a concurrent task. |
| `[[system.links]].to` | yes | Target task selector; must resolve to a distinct concurrent task. |
| `[[system.links]].kind` | yes | `fork` or `join`. |
| `[[system.links]].count` | no | Maximum relation count per source/target activation; positive, default `1`. |

With `period_ns`, the release bound is:

```text
earliest = max(0, release_offset_ns - release_jitter_ns)
releases = floor((horizon_ns - earliest) / period_ns) + 1
```

If both `activations` and `period_ns` are present, the smaller bound is used.
Periodic releases constrain the **number** of activations. When `slot_ns` is
set, a discrete-time-expanded Petri-net model also checks release/deadline
feasibility over `horizon_ns`. It rounds local WCET up to whole slots, allows
preemption only at slot boundaries, excludes releases at or after the horizon,
and does not yet include fork/join links or resource budgets. It is a
model-dependent feasibility check, not a per-task response-time bound. Offset or
jitter without a period is a configuration error, and a period or slot without
`horizon_ns` is rejected.

The separate per-task response layer also uses `period_ns`,
`release_jitter_ns` and `deadline_ns`. It evaluates periodic release counts for
the full busy window rather than capping them at the horizon-derived activation
bound; such a cap would undercount interference once the response window
extends past `horizon_ns`. Non-periodic `activations` bounds are treated as
total budgets. See [layered-model.md](layered-model.md).

If every contributing task has a `priority`, the response model is
`fixed-priority-busy-period`: larger numeric priorities run first, tasks with
priority greater than or equal to the target interfere, and lower-priority
tasks are excluded. Equal-priority tasks are conservatively included because
tie-breaking is not modeled. If only some contributing tasks have priorities,
the analysis falls back to `work-conserving-busy-period` and records a caveat;
it does not mix the two models silently. A fixed-priority result normally
assumes preemptive fixed-priority scheduling with no blocking or priority
inversion.

Setting `blocking_model = "priority-ceiling"` enables a blocking-time layer.
Locks are declared under `[system.locks]`; each task lists its maximum hold
time per critical section under `locks`:

```toml
[system]
blocking_model = "priority-ceiling"

[[system.locks]]
name = "uart"

[[system.tasks]]
target = "monitor_task"
priority = 2
locks = { uart = 900 }       # ns, including nested critical sections
```

The lock ceiling is the maximum priority of modeled tasks that use the lock. A
task can be blocked by at most one lower-priority critical section whose lock
ceiling is at least the target's priority; `B_i` is the largest such hold time.
Response time includes `B_i` once. The report also lists direct priority
inversions: every lock shared by a higher- and a lower-priority task, with the
lower task's hold time. Blocking analysis requires a distinct priority for every
contributing task and every lock user to be in the modeled task set. It assumes
the immediate priority ceiling protocol; priority inheritance, chained blocking,
spinlocks and non-preemptive sections are not modeled.

The state-equation ILP treats each task's activation bound as an upper bound
and adds:

```text
sum(units(task, resource) * fires(task)) <= capacity(resource)
fork: fires(to)   <= count * fires(from)
join: fires(from) <= count * fires(to)
```

Fork/join links constrain firing counts only; they do not establish temporal
order or deadlines. A fork link means each source activation enables at most
`count` target activations. A join link means each target activation can satisfy
at most `count` source joins. Discovered CFG concurrency annotations remain
metadata; only explicit links become ILP constraints.

`[system.resources]` places are **cumulative per-window budgets**, not lock or
bus-hold semantics. An over-committed budget reduces the modeled firing counts
rather than adding waiting or arbitration time. `[system.locks]` is the separate
mutex/blocking model. Unknown/ambiguous task targets, undeclared resources or
locks, zero capacities/units/hold times and duplicate declarations are
configuration errors. See [layered-model.md](layered-model.md).

### Instruction-cost overrides

Each `[[instruction_costs]]` entry must select by `class`, `mnemonic`, or both.

| Field | Required | Meaning |
|---|---|---|
| `class` | one selector | `load`, `store`, `push-pop`, `ldm-stm`, `branch`, `call`, `return`, `multiply`, `divide`, `barrier`, `nop`, `alu` or `other`. |
| `mnemonic` | one selector | Canonical mnemonic, for example `ldr`, `ldrex`, `csel`; matching is case-insensitive. A trailing `.w`/`.n` and a `c.` conditional prefix are removed before matching. |
| `cycles` | yes | Exact number, for example `2`, or `{ min = 2, max = 3 }`. Bounds must be finite, non-negative and ordered. |
| `note` | no | Reserved for profile documentation; currently validated but not emitted per instruction. |

Selection precedence is deterministic: a selector naming both fields beats a
mnemonic-only selector, which beats a class-only selector. Duplicate selectors
are rejected. Overrides are applied before fetch wait states.

A mnemonic that matches neither a built-in class nor an override uses the
fallback `other` class. With the default `warn` policy the analyzer emits one
`timing-unknown-instruction` diagnostic per mnemonic and adds a caveat to the
timing metadata. Built-in models use the same fallback and warning behavior;
a profile only adds overrides and can set `ignore`.

## What is recorded in the CFG

`timing.models[].params.extras` records:

- `board_profile_id`
- `board_profile_sha256` (SHA-256 of the exact file bytes)
- `board_profile_source`
- `board_profile_schema_version`
- `board_profile_clocks`
- `board_profile_memory_regions`
- `board_profile_max_fetch_wait_states`
- `board_profile_instruction_cost_overrides`
- `board_profile_pipeline`
- `board_profile_pipeline_issue_width`
- `board_profile_pipeline_instruction_overrides`
- `board_profile_pipeline_resources` (configured `name=units` entries only)
- `board_profile_pipeline_read_ports` (when `[pipeline.register_file]` is present)
- `board_profile_pipeline_write_ports` (when `[pipeline.register_file]` is present)
- `board_profile_pipeline_forwarding` (`isa-class-presets` or `uniform-default`)
- `board_profile_pipeline_forwarding_default_latency` (uniform mode only)
- `board_profile_pipeline_forwarding_overrides`
- `board_profile_pipeline_store_forwarding` (`enabled` when configured)
- `board_profile_pipeline_store_forwarding_latency`
- `board_profile_pipeline_store_forwarding_entries`
- `board_profile_pipeline_branch_penalty`
- `bounded_cost_table` (`replaced-by-pipeline` when a bounded model has `[pipeline]`)
- `pipeline_overlap` (`profile-pipeline-schedule` when a bounded model has `[pipeline]`)
- `board_profile_instruction_cache`
- `board_profile_instruction_cache_miss_penalty`
- `board_profile_data_cache`
- `board_profile_data_cache_miss_penalty`
- `board_profile_data_cache_write_allocate`
- `board_profile_branch_prediction`
- `board_profile_branch_mispredict_penalty`
- `board_profile_branch_initial_state` (bimodal only)
- `board_profile_branch_max_states`
- `board_profile_data_memory`
- `board_profile_data_memory_regions`
- `board_profile_multicore_model`
- `board_profile_multicore_cores`
- `board_profile_multicore_core_id`
- `board_profile_multicore_data_read_cycles`
- `board_profile_multicore_data_write_cycles`
- `board_profile_multicore_fetch_cycles`
- `board_profile_wcet` (`configured` when `[wcet]` is present; the selected
  backend is recorded in `wcet.model`)
- `board_profile_wcet_default_loop_bound`
- `board_profile_wcet_bound_nonterminating_loops`
- `board_profile_wcet_max_states`
- `board_profile_wcet_loop_bounds`
- `unknown_instruction_mnemonics`, the count of distinct fallback mnemonics,
  when at least one fallback was used

The model's `params.flash_wait_states` is set from the largest executable
`flash` region. Explicit profile caveats and the generated fetch/unknown caveats
are attached to the model and to block timing. Frequency domains supplied by the
profile use `source: "board-profile"`; a CLI override uses `source: "cli"`.

## Semantics and limits

- Without `[pipeline]`, a block's `cycles` is the sum of static instruction
  costs. With `[pipeline]`, it is the local in-order resource/dependency
  schedule. Neither is an execution path time, a loop cost or a WCET bound.
- Cost values are issue/resource estimates, not per-instruction wall-clock
  latency.
- Instruction caches are simulated only when `[instruction_cache]` is present;
  data caches only when `[data_cache]` is present, and branch prediction only
  when `[branch_prediction]` is present. Dual issue and out-of-order behavior
  are not modeled. For such cores the profile can refine table values, but the
  result remains statistical.
- Branch prediction covers conditional direction only. Indirect/table target
  prediction, return prediction and tournament component pairs other than
  global+local are not modeled. A separate optional `[branch_target_buffer]`
  models intra-function taken-branch/jump targets; call/return targets and
  cross-function replacement are not modeled. Counter-based IPET summaries can
  carry predictor state
  through direct calls when all branch effects and base callee costs are
  available; the `first_execution = "unknown"` entry history is carried with
  the same state, while unresolved/indirect/recursive boundaries and summary
  caps fall back to per-function bounds. History/tournament models share the
  per-function pattern/choice state; other tournament component pairs are not
  modeled. The optional BTB models intra-function branch/jump targets only;
  the optional RAS models per-function call-return pushes/pops and return
  blocks, not recursive or cross-function stack occupancy.
- Data-memory latency is region-based. Only statically resolved accesses with
  addresses inside configured regions contribute wait cycles. If data-cache
  analysis is enabled too, its miss penalties and the wait cycles are additive.
- WCET is a CFG longest-path estimate. Loops need configured bounds; recursive
  calls are unbounded; unresolved calls and missing timing make results
  partial. It is not a hardware proof or a system-level bound across
  interrupts and concurrent roots.
- Data-cache results cover only statically resolved addresses. Stack, indexed
  and unresolved accesses are counted but do not contribute miss penalties.
  Dirty writeback, store buffers, prefetch and inter-function cache state are
  not modeled.
- Block-local pipeline schedules assume source registers are ready at block
  entry. IPET propagates reachable pipeline entry states through the CFG and
  charges state-dependent block costs, with edge-context stalls as a fallback
  when the state table is unavailable. Call-return edges reset the state;
  cross-function pipeline state, memory dependencies and exception entry are
  not propagated.
- Interrupt entry, exception return, wait-for-interrupt and peripheral
  interaction are outside this model.
- The same ELF can be analyzed repeatedly with different profiles; the CFG
  names the profile hash used for each result.
