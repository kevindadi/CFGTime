//! Board-specific timing profiles.
//!
//! A profile is a declarative, versioned description of a concrete board:
//! clock domains, executable memory regions and their fetch costs, and
//! instruction-cost overrides on top of a built-in core timing table. Loading a
//! profile never changes the default analysis; the caller opts in explicitly.
//!
//! Profiles are written as TOML (the default) or JSON. Every profile records
//! the SHA-256 of the loaded file so the CFG can name the exact timing input that
//! produced its cycle estimates.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use cfgtime_schema::{Confidence, CostRange, FrequencyDomain, FrequencyDomainId, FrequencySource};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::timing::{InstructionClass, TimingModel};

/// Current board-profile schema version.
pub const BOARD_PROFILE_SCHEMA_VERSION: u32 = 2;

/// Oldest board-profile schema version still accepted.
pub const MIN_BOARD_PROFILE_SCHEMA_VERSION: u32 = 1;

const DEFAULT_FETCH_WIDTH_BYTES: u32 = 4;

/// Maximum accepted pipeline issue width.
pub(crate) const MAX_PIPELINE_ISSUE_WIDTH: u32 = 8;

/// Maximum accepted units for one pipeline resource.
pub(crate) const MAX_PIPELINE_RESOURCE_UNITS: u32 = 64;

/// Maximum accepted read or write ports in a pipeline register file.
pub(crate) const MAX_PIPELINE_REGISTER_PORTS: u32 = 64;

/// Maximum accepted effective load latency after store forwarding.
pub(crate) const MAX_STORE_FORWARDING_LATENCY: u32 = 64;

/// Maximum accepted store-buffer entry count.
pub(crate) const MAX_STORE_BUFFER_ENTRIES: u32 = 64;

const fn default_profile_schema_version() -> u32 {
    BOARD_PROFILE_SCHEMA_VERSION
}

fn default_profile_id() -> String {
    "board:default".to_owned()
}

const fn default_fetch_width() -> u32 {
    DEFAULT_FETCH_WIDTH_BYTES
}

const fn default_issue_width() -> u32 {
    1
}

const fn default_occupancy() -> u32 {
    1
}

const fn default_true() -> bool {
    true
}

const fn default_max_cache_states() -> usize {
    128
}

const fn default_max_branch_states() -> usize {
    128
}

const fn default_wcet_max_states() -> usize {
    100_000
}

const fn default_auto_loop_bounds() -> bool {
    true
}

const fn default_link_count() -> u32 {
    1
}

fn default_multicore_model() -> String {
    "access-budget".to_owned()
}

const DEFAULT_PROFILE_TEMPLATE: &str = r#"# cfgtime board profile template for __CPU__ (__ARCH__).
#
# Only `cpu` is required. Omitted optional models are disabled by default.
# Board-specific clock, memory, cache and pipeline values are never guessed:
# uncomment a section and replace the example values with verified board data.
# See docs/board-profile.md for field semantics and safety notes.
schema_version = 2
id = "board:__ID__"
name = "Default profile for __CPU__"
arch = "__ARCH__"
cpu = "__CPU__"
# confidence = "medium"
# unknown_instructions = "warn"
# caveats = ["Replace example values with verified board data."]

# Clock domains. Required for wall-clock nanoseconds and frequency metadata.
# [clocks.core]
# hz = 100_000_000
# confidence = "high"

# Memory regions. Required to charge fetch and data wait states.
# [[memory]]
# name = "flash"
# start = 0x2000_0000
# size = 0x0010_0000
# kind = "flash"                     # flash, ram, peripheral or other
# executable = true
# fetch_wait_states = 0
# fetch_width_bytes = 4
# data_width_bytes = 4
# data_read_wait_states = 0
# data_write_wait_states = 0

# Per-instruction timing overrides on top of the built-in CPU table.
# [[instruction_costs]]
# class = "load"                     # class and/or mnemonic
# mnemonic = "lw"
# cycles = { min = 2, max = 3 }      # or a single number
# note = "measured on target"

# In-order resource/dependency pipeline. Supported for RISC-V and AArch64
# timing models. Values below are generic presets, not verified target-core
# timings.
# [pipeline]
# issue_width = 1                    # 1..8; raise only for a verified multi-issue core
# branch_penalty = { min = 1, max = 3 }
#
# Optional per-resource unit counts. Unlisted resources have one unit.
# [pipeline.resources]
# alu = 2
# load_store = 1
#
# Optional register-file port budgets, applied per issue cycle.
# [pipeline.register_file]
# read_ports = 4                   # 1..64
# write_ports = 2                  # 1..64
#
# Optional data forwarding. The section enables forwarding; without
# default_latency, built-in per-class bypass latencies are used.
# [pipeline.forwarding]
# default_latency = 1              # optional uniform default, clamped to latency
#
# Optional store-to-load forwarding within one basic block.
# [pipeline.store_forwarding]
# latency = 1                      # 1..64, effective load latency on a hit
# entries = 8                      # 1..64 tracked store-buffer entries
#
# [[pipeline.instructions]]
# mnemonic = "lw"
# resources = ["load_store"]
# latency = 2
# forwarding_latency = 2           # optional; 1..latency, requires [pipeline.forwarding]
# occupancy = 2

# Instruction cache.
# [instruction_cache]
# size = 32768
# line_bytes = 32
# ways = 4
# replacement = "lru"
# miss_penalty = 10
# invalidate_on_call = true
# max_states = 128

# Data cache.
# [data_cache]
# size = 32768
# line_bytes = 32
# ways = 4
# replacement = "lru"
# miss_penalty = 10
# write_allocate = true
# invalidate_on_call = true
# max_states = 128

# Branch prediction.
# [branch_prediction]
# model = "bimodal"                  # static-not-taken, static-taken, btfn, bimodal
# mispredict_penalty = 3
# initial_state = "weakly-not-taken"
# max_states = 128

# Branch target buffer.
# [branch_target_buffer]
# entries = 64
# ways = 2
# miss_penalty = 2
# max_states = 128

# Return address stack.
# [return_address_stack]
# entries = 8
# miss_penalty = 2
# max_states = 128

# Multicore contention budget.
# [multicore]
# model = "access-budget"
# cores = 2
# core_id = 0
# data_read_interference_cycles = 0
# data_write_interference_cycles = 0
# instruction_fetch_interference_cycles = 0
# confidence = "medium"
# caveats = []

# WCET analysis configuration.
# [wcet]
# auto_loop_bounds = true
# default_loop_bound = 4
# max_states = 100_000
# bound_nonterminating_loops = false
# [[wcet.loop_bounds]]
# header = 0x2000_0100
# bound = 4

# Scheduler/system model sections ([system]) are documented in
# docs/board-profile.md and docs/layered-model.md.
"#;

/// Multicore interference budget for one core.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MulticoreProfile {
    #[serde(default = "default_multicore_model")]
    model: String,
    cores: u32,
    #[serde(default)]
    core_id: u32,
    #[serde(default)]
    data_read_interference_cycles: u32,
    #[serde(default)]
    data_write_interference_cycles: u32,
    #[serde(default)]
    instruction_fetch_interference_cycles: u32,
    #[serde(default)]
    bus_slot_cycles: Option<u32>,
    #[serde(default)]
    bus_slots_per_frame: Option<u32>,
    #[serde(default)]
    higher_priority_cores: Option<u32>,
    #[serde(default)]
    max_burst_transactions: Option<u32>,
    #[serde(default)]
    confidence: Option<Confidence>,
    #[serde(default)]
    caveats: Vec<String>,
}

impl MulticoreProfile {
    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    pub(crate) fn cores(&self) -> u32 {
        self.cores
    }

    pub(crate) fn core_id(&self) -> u32 {
        self.core_id
    }

    pub(crate) fn data_read_interference_cycles(&self) -> u32 {
        self.data_read_interference_cycles
    }

    pub(crate) fn data_write_interference_cycles(&self) -> u32 {
        self.data_write_interference_cycles
    }

    pub(crate) fn instruction_fetch_interference_cycles(&self) -> u32 {
        self.instruction_fetch_interference_cycles
    }

    pub(crate) fn bus_slot_cycles(&self) -> Option<u32> {
        self.bus_slot_cycles
    }

    pub(crate) fn bus_slots_per_frame(&self) -> Option<u32> {
        self.bus_slots_per_frame
    }

    pub(crate) fn higher_priority_cores(&self) -> Option<u32> {
        self.higher_priority_cores
    }

    pub(crate) fn max_burst_transactions(&self) -> Option<u32> {
        self.max_burst_transactions
    }

    pub(crate) fn confidence(&self) -> Option<Confidence> {
        self.confidence
    }

    pub(crate) fn caveats(&self) -> &[String] {
        &self.caveats
    }
}

/// Task activation bounds and cumulative resource budgets for the layered
/// system model.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SystemProfile {
    #[serde(default)]
    tasks: Vec<SystemTaskProfile>,
    #[serde(default)]
    resources: Vec<SystemResourceProfile>,
    #[serde(default)]
    locks: Vec<SystemLockProfile>,
    #[serde(default)]
    links: Vec<SystemLinkProfile>,
    #[serde(default)]
    blocking_model: Option<SystemBlockingModel>,
    #[serde(default)]
    horizon_ns: Option<u64>,
    #[serde(default)]
    slot_ns: Option<u64>,
}

impl SystemProfile {
    pub(crate) fn tasks(&self) -> &[SystemTaskProfile] {
        &self.tasks
    }

    pub(crate) fn resources(&self) -> &[SystemResourceProfile] {
        &self.resources
    }

    pub(crate) fn locks(&self) -> &[SystemLockProfile] {
        &self.locks
    }

    pub(crate) fn blocking_model(&self) -> Option<SystemBlockingModel> {
        self.blocking_model
    }

    pub(crate) fn links(&self) -> &[SystemLinkProfile] {
        &self.links
    }

    pub(crate) fn horizon_ns(&self) -> Option<u64> {
        self.horizon_ns
    }

    pub(crate) fn slot_ns(&self) -> Option<u64> {
        self.slot_ns
    }
}

/// One execution root in a `[system]` profile.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SystemTaskProfile {
    target: String,
    #[serde(default)]
    priority: Option<u32>,
    #[serde(default)]
    activations: Option<u32>,
    #[serde(default)]
    period_ns: Option<u64>,
    #[serde(default)]
    release_offset_ns: Option<u64>,
    #[serde(default)]
    release_jitter_ns: Option<u64>,
    #[serde(default)]
    deadline_ns: Option<u64>,
    #[serde(default)]
    resources: BTreeMap<String, u32>,
    #[serde(default)]
    locks: BTreeMap<String, u64>,
}

impl SystemTaskProfile {
    pub(crate) fn target(&self) -> &str {
        &self.target
    }

    pub(crate) fn priority(&self) -> Option<u32> {
        self.priority
    }

    pub(crate) fn activations(&self) -> Option<u32> {
        self.activations
    }

    pub(crate) fn period_ns(&self) -> Option<u64> {
        self.period_ns
    }

    pub(crate) fn release_offset_ns(&self) -> Option<u64> {
        self.release_offset_ns
    }

    pub(crate) fn release_jitter_ns(&self) -> Option<u64> {
        self.release_jitter_ns
    }

    pub(crate) fn deadline_ns(&self) -> Option<u64> {
        self.deadline_ns
    }

    pub(crate) fn resources(&self) -> &BTreeMap<String, u32> {
        &self.resources
    }

    pub(crate) fn locks(&self) -> &BTreeMap<String, u64> {
        &self.locks
    }
}

/// Fork/join relation kind in a `[system]` profile.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum SystemLinkKind {
    Fork,
    Join,
}

impl SystemLinkKind {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Fork => "fork",
            Self::Join => "join",
        }
    }
}

/// One explicit fork/join link between two system tasks.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SystemLinkProfile {
    from: String,
    to: String,
    kind: SystemLinkKind,
    #[serde(default = "default_link_count")]
    count: u32,
}

impl SystemLinkProfile {
    pub(crate) fn from(&self) -> &str {
        &self.from
    }

    pub(crate) fn to(&self) -> &str {
        &self.to
    }

    pub(crate) fn kind(&self) -> SystemLinkKind {
        self.kind
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }
}

/// One cumulative resource budget for the layered system model.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SystemResourceProfile {
    name: String,
    capacity: u32,
}

impl SystemResourceProfile {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn capacity(&self) -> u32 {
        self.capacity
    }
}

/// A mutex-like lock whose critical sections participate in blocking analysis.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SystemLockProfile {
    name: String,
}

impl SystemLockProfile {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

/// Supported blocking and priority-inversion protocols.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum SystemBlockingModel {
    /// Immediate priority ceiling: at most one lower-priority critical section
    /// can block a task.
    PriorityCeiling,
}

impl SystemBlockingModel {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::PriorityCeiling => "priority-ceiling",
        }
    }
}

/// A versioned description of one board's timing-relevant configuration.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoardProfile {
    #[serde(default = "default_profile_schema_version")]
    schema_version: u32,
    #[serde(default = "default_profile_id")]
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arch: String,
    cpu: String,
    #[serde(default)]
    clocks: std::collections::BTreeMap<String, BoardClock>,
    #[serde(default)]
    memory: Vec<MemoryRegion>,
    #[serde(default)]
    instruction_costs: Vec<InstructionCostOverride>,
    #[serde(default)]
    pipeline: Option<PipelineProfile>,
    #[serde(default)]
    instruction_cache: Option<InstructionCacheProfile>,
    #[serde(default)]
    data_cache: Option<DataCacheProfile>,
    #[serde(default)]
    branch_prediction: Option<BranchPredictionProfile>,
    #[serde(default)]
    branch_target_buffer: Option<BtbProfile>,
    #[serde(default)]
    return_address_stack: Option<RasProfile>,
    #[serde(default)]
    multicore: Option<MulticoreProfile>,
    #[serde(default)]
    wcet: Option<WcetProfile>,
    #[serde(default)]
    system: Option<SystemProfile>,
    #[serde(default)]
    caveats: Vec<String>,
    #[serde(default)]
    unknown_instructions: UnknownInstructionPolicy,
    #[serde(default)]
    confidence: Option<Confidence>,
    #[serde(skip)]
    source: Option<PathBuf>,
    #[serde(skip)]
    sha256: Option<String>,
}

/// Behavior when an instruction has no recognized timing class.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum UnknownInstructionPolicy {
    /// Emit a CFG diagnostic and use the fallback cost class.
    #[default]
    Warn,
    /// Use the fallback cost class without a warning.
    Ignore,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BoardClock {
    hz: u64,
    #[serde(default)]
    confidence: Option<Confidence>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum MemoryKind {
    Flash,
    Ram,
    Tcm,
    Peripheral,
    #[default]
    Other,
}

impl MemoryKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Flash => "flash",
            Self::Ram => "ram",
            Self::Tcm => "tcm",
            Self::Peripheral => "peripheral",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemoryRegion {
    name: String,
    start: u64,
    size: u64,
    #[serde(default)]
    kind: MemoryKind,
    #[serde(default)]
    executable: bool,
    #[serde(default)]
    fetch_wait_states: u32,
    #[serde(default = "default_fetch_width")]
    fetch_width_bytes: u32,
    #[serde(default)]
    data_width_bytes: Option<u32>,
    #[serde(default)]
    data_read_wait_states: Option<u32>,
    #[serde(default)]
    data_write_wait_states: Option<u32>,
    #[serde(default)]
    cacheable: Option<bool>,
    #[serde(default)]
    mmio: bool,
    #[serde(default)]
    #[allow(dead_code)]
    private: bool,
}

impl MemoryRegion {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn kind_name(&self) -> &'static str {
        self.kind.name()
    }

    pub(crate) fn end(&self) -> Option<u64> {
        self.start.checked_add(self.size)
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        address
            .checked_sub(self.start)
            .is_some_and(|offset| offset < self.size)
    }

    pub(crate) fn has_data_timing(&self) -> bool {
        self.data_width_bytes.is_some()
            || self.data_read_wait_states.is_some()
            || self.data_write_wait_states.is_some()
    }

    pub(crate) fn data_width_bytes(&self) -> u32 {
        self.data_width_bytes
            .unwrap_or(DEFAULT_FETCH_WIDTH_BYTES)
            .max(1)
    }

    pub(crate) fn data_read_wait_states(&self) -> u32 {
        self.data_read_wait_states.unwrap_or(0)
    }

    pub(crate) fn data_write_wait_states(&self) -> u32 {
        self.data_write_wait_states.unwrap_or(0)
    }

    /// Returns whether this memory region represents memory-mapped I/O.
    pub(crate) fn is_mmio(&self) -> bool {
        self.mmio || self.kind == MemoryKind::Peripheral
    }

    /// Returns whether this memory region represents core-private memory (e.g. TCM).
    #[allow(dead_code)]
    pub(crate) fn is_private(&self) -> bool {
        self.private || self.kind == MemoryKind::Tcm
    }

    /// Returns whether accesses to this memory region are cacheable in D-Cache.
    pub(crate) fn is_cacheable(&self) -> bool {
        self.cacheable
            .unwrap_or_else(|| !self.is_mmio() && self.kind != MemoryKind::Tcm)
    }

    fn fetch_cycles(&self, size: u8) -> u32 {
        if !self.executable || self.fetch_wait_states == 0 || size == 0 {
            return 0;
        }
        let width = u64::from(self.fetch_width_bytes.max(1));
        let transactions = u64::from(size).div_ceil(width);
        let cycles = transactions.saturating_mul(u64::from(self.fetch_wait_states));
        u32::try_from(cycles).unwrap_or(u32::MAX)
    }
}

/// Returns whether `[address, address + width)` is cacheable across configured
/// memory regions. If any overlapping region is marked non-cacheable or MMIO,
/// returns `false`; unmapped ranges default to `true`.
#[must_use]
pub(crate) fn is_address_cacheable(regions: &[MemoryRegion], address: u64, width: u32) -> bool {
    let end = address.saturating_add(u64::from(width.max(1)));
    for region in regions {
        let region_end = region.end().unwrap_or(u64::MAX);
        if address < region_end && region.start < end && !region.is_cacheable() {
            return false;
        }
    }
    true
}

/// Returns whether `[address, address + width)` lies completely within a
/// configured core-private memory region (such as ITCM/DTCM).
#[allow(dead_code)]
#[must_use]
pub(crate) fn is_address_private(regions: &[MemoryRegion], address: u64, width: u32) -> bool {
    let last = address.saturating_add(u64::from(width.max(1)).saturating_sub(1));
    regions
        .iter()
        .any(|region| region.is_private() && region.contains(address) && region.contains(last))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstructionCostOverride {
    #[serde(default)]
    class: Option<InstructionClass>,
    #[serde(default)]
    mnemonic: Option<String>,
    cycles: CostSpec,
    #[serde(default)]
    note: Option<String>,
}

impl InstructionCostOverride {
    fn matches(&self, class: InstructionClass, mnemonic: &str) -> bool {
        let class_matches = self.class.is_none_or(|candidate| candidate == class);
        let mnemonic_matches = self.mnemonic.as_deref().is_none_or(|candidate| {
            crate::timing::canonical_mnemonic(candidate).eq_ignore_ascii_case(mnemonic)
        });
        class_matches && mnemonic_matches
    }

    fn specificity(&self) -> u8 {
        // A mnemonic is more specific than a class, and a selector that names
        // both is more specific than either alone.
        2 * u8::from(self.mnemonic.is_some()) + u8::from(self.class.is_some())
    }

    fn cost_range(&self) -> CostRange {
        self.cycles.cost_range()
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum CacheReplacement {
    #[default]
    Lru,
    Plru,
    Fifo,
}

impl CacheReplacement {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Plru => "plru",
            Self::Fifo => "fifo",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum CacheAnalysisMode {
    #[default]
    Concrete,
    Abstract,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct InstructionCacheProfile {
    size: u64,
    line_bytes: u32,
    ways: u32,
    #[serde(default)]
    replacement: CacheReplacement,
    miss_penalty: u32,
    #[serde(default = "default_true")]
    invalidate_on_call: bool,
    #[serde(default = "default_max_cache_states")]
    max_states: usize,
    #[serde(default)]
    analysis: Option<CacheAnalysisMode>,
}

impl InstructionCacheProfile {
    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn line_bytes(&self) -> u32 {
        self.line_bytes
    }

    pub(crate) fn ways(&self) -> u32 {
        self.ways
    }

    #[allow(dead_code)]
    pub(crate) fn replacement(&self) -> CacheReplacement {
        self.replacement
    }

    pub(crate) fn replacement_name(&self) -> &'static str {
        self.replacement.name()
    }

    pub(crate) fn miss_penalty(&self) -> u32 {
        self.miss_penalty
    }

    pub(crate) fn invalidate_on_call(&self) -> bool {
        self.invalidate_on_call
    }

    pub(crate) fn max_states(&self) -> usize {
        self.max_states
    }

    pub(crate) fn sets(&self) -> u64 {
        self.size / (u64::from(self.line_bytes) * u64::from(self.ways))
    }

    pub(crate) fn analysis_mode(&self) -> CacheAnalysisMode {
        self.analysis.unwrap_or(match self.replacement {
            CacheReplacement::Lru => CacheAnalysisMode::Concrete,
            CacheReplacement::Plru | CacheReplacement::Fifo => CacheAnalysisMode::Abstract,
        })
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DataCacheProfile {
    size: u64,
    line_bytes: u32,
    ways: u32,
    #[serde(default)]
    replacement: CacheReplacement,
    miss_penalty: u32,
    #[serde(default = "default_true")]
    write_allocate: bool,
    #[serde(default = "default_true")]
    invalidate_on_call: bool,
    #[serde(default = "default_max_cache_states")]
    max_states: usize,
    #[serde(default)]
    analysis: Option<CacheAnalysisMode>,
}

impl DataCacheProfile {
    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn line_bytes(&self) -> u32 {
        self.line_bytes
    }

    pub(crate) fn ways(&self) -> u32 {
        self.ways
    }

    #[allow(dead_code)]
    pub(crate) fn replacement(&self) -> CacheReplacement {
        self.replacement
    }

    pub(crate) fn replacement_name(&self) -> &'static str {
        self.replacement.name()
    }

    pub(crate) fn miss_penalty(&self) -> u32 {
        self.miss_penalty
    }

    pub(crate) fn write_allocate(&self) -> bool {
        self.write_allocate
    }

    pub(crate) fn invalidate_on_call(&self) -> bool {
        self.invalidate_on_call
    }

    pub(crate) fn max_states(&self) -> usize {
        self.max_states
    }

    pub(crate) fn sets(&self) -> u64 {
        self.size / (u64::from(self.line_bytes) * u64::from(self.ways))
    }

    pub(crate) fn analysis_mode(&self) -> CacheAnalysisMode {
        self.analysis.unwrap_or(match self.replacement {
            CacheReplacement::Lru => CacheAnalysisMode::Concrete,
            CacheReplacement::Plru | CacheReplacement::Fifo => CacheAnalysisMode::Abstract,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum BranchPredictionModel {
    /// Predict every conditional branch as not taken.
    #[default]
    StaticNotTaken,
    /// Predict every conditional branch as taken.
    StaticTaken,
    /// Predict backward branches taken and forward branches not taken.
    #[serde(alias = "backward-taken-forward-not-taken")]
    Btfn,
    /// Two-bit local saturating counter per branch site.
    #[serde(alias = "two-bit")]
    Bimodal,
    /// Two-bit counters indexed by a global branch history register (`GAg`).
    #[serde(rename = "global-history", alias = "gag")]
    GlobalHistory,
    /// Two-bit counters indexed by the global history XOR branch-PC bits.
    Gshare,
    /// Per-branch local history registers indexing two-bit counters.
    LocalHistory,
    /// Configurable two-level adaptive predictor: a level-1 global or local
    /// history register and a level-2 global or per-address pattern table.
    #[serde(rename = "two-level", alias = "two-level-history")]
    TwoLevel,
    /// Global/local component predictors selected by a per-branch choice table.
    #[serde(alias = "hybrid")]
    Tournament,
}

impl BranchPredictionModel {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::StaticNotTaken => "static-not-taken",
            Self::StaticTaken => "static-taken",
            Self::Btfn => "btfn",
            Self::Bimodal => "bimodal",
            Self::GlobalHistory => "global-history",
            Self::Gshare => "gshare",
            Self::LocalHistory => "local-history",
            Self::TwoLevel => "two-level",
            Self::Tournament => "tournament",
        }
    }
}

/// Level-1 branch-history source for the two-level model.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum HistorySource {
    /// One global branch-history register.
    #[default]
    Global,
    /// One local history register per branch site.
    Local,
}

impl HistorySource {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Local => "local",
        }
    }
}

/// Level-2 pattern-table indexing for the two-level model.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum PatternTableScope {
    /// One table shared by all branches.
    #[default]
    Global,
    /// One table index per branch address.
    PerAddress,
}

impl PatternTableScope {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::PerAddress => "per-address",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
#[allow(clippy::enum_variant_names)]
pub(crate) enum BranchPredictionState {
    /// Two-bit counter value 0.
    StronglyNotTaken,
    /// Two-bit counter value 1.
    #[default]
    WeaklyNotTaken,
    /// Two-bit counter value 2.
    WeaklyTaken,
    /// Two-bit counter value 3.
    StronglyTaken,
}

/// Predictor history assumed before a branch site first executes.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum FirstExecutionHistory {
    /// Start from the configured initial two-bit counter.
    #[default]
    Initial,
    /// Treat the first-execution counter as unknown; IPET considers all four
    /// possible two-bit values and charges the worst modeled outcome.
    Unknown,
}

impl FirstExecutionHistory {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::Unknown => "unknown",
        }
    }
}

impl BranchPredictionState {
    pub(crate) const fn counter(self) -> u8 {
        match self {
            Self::StronglyNotTaken => 0,
            Self::WeaklyNotTaken => 1,
            Self::WeaklyTaken => 2,
            Self::StronglyTaken => 3,
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::StronglyNotTaken => "strongly-not-taken",
            Self::WeaklyNotTaken => "weakly-not-taken",
            Self::WeaklyTaken => "weakly-taken",
            Self::StronglyTaken => "strongly-taken",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BranchPredictionProfile {
    model: BranchPredictionModel,
    mispredict_penalty: u32,
    #[serde(default)]
    initial_state: BranchPredictionState,
    #[serde(default)]
    first_execution: FirstExecutionHistory,
    #[serde(default)]
    history_bits: Option<u8>,
    #[serde(default)]
    initial_history: Option<u64>,
    #[serde(default)]
    level1_history: Option<HistorySource>,
    #[serde(default)]
    level2_table: Option<PatternTableScope>,
    #[serde(default)]
    choice_initial_state: Option<BranchPredictionState>,
    #[serde(default = "default_max_branch_states")]
    max_states: usize,
}

/// Optional set-associative LRU branch-target buffer.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BtbProfile {
    entries: u64,
    ways: u32,
    miss_penalty: u32,
    #[serde(default = "default_max_branch_states")]
    max_states: usize,
}

impl BtbProfile {
    pub(crate) fn entries(&self) -> u64 {
        self.entries
    }

    pub(crate) fn ways(&self) -> u32 {
        self.ways
    }

    pub(crate) fn sets(&self) -> u64 {
        self.entries / u64::from(self.ways)
    }

    pub(crate) fn miss_penalty(&self) -> u32 {
        self.miss_penalty
    }

    pub(crate) fn max_states(&self) -> usize {
        self.max_states
    }
}

/// Optional return-address stack.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RasProfile {
    entries: u32,
    miss_penalty: u32,
    #[serde(default = "default_max_branch_states")]
    max_states: usize,
}

impl RasProfile {
    pub(crate) fn entries(&self) -> u32 {
        self.entries
    }

    pub(crate) fn miss_penalty(&self) -> u32 {
        self.miss_penalty
    }

    pub(crate) fn max_states(&self) -> usize {
        self.max_states
    }
}

impl BranchPredictionProfile {
    pub(crate) fn model(&self) -> BranchPredictionModel {
        self.model
    }

    pub(crate) fn model_name(&self) -> &'static str {
        self.model.name()
    }

    pub(crate) fn mispredict_penalty(&self) -> u32 {
        self.mispredict_penalty
    }

    pub(crate) fn initial_state_name(&self) -> &'static str {
        self.initial_state.name()
    }

    pub(crate) fn initial_counter(&self) -> u8 {
        self.initial_state.counter()
    }

    pub(crate) fn first_execution(&self) -> FirstExecutionHistory {
        self.first_execution
    }

    pub(crate) fn first_execution_name(&self) -> &'static str {
        self.first_execution.name()
    }

    pub(crate) fn history_bits(&self) -> Option<u8> {
        self.history_bits
    }

    pub(crate) fn initial_history(&self) -> Option<u64> {
        self.initial_history
    }

    pub(crate) fn is_global_history(&self) -> bool {
        matches!(
            self.model,
            BranchPredictionModel::GlobalHistory | BranchPredictionModel::Gshare
        )
    }

    pub(crate) fn is_two_level(&self) -> bool {
        self.model == BranchPredictionModel::TwoLevel
    }

    pub(crate) fn is_tournament(&self) -> bool {
        self.model == BranchPredictionModel::Tournament
    }

    pub(crate) fn is_history_model(&self) -> bool {
        self.is_global_history()
            || matches!(
                self.model,
                BranchPredictionModel::LocalHistory
                    | BranchPredictionModel::TwoLevel
                    | BranchPredictionModel::Tournament
            )
    }

    pub(crate) fn level1_history(&self) -> Option<HistorySource> {
        self.level1_history
    }

    pub(crate) fn level2_table(&self) -> Option<PatternTableScope> {
        self.level2_table
    }

    pub(crate) fn choice_initial_state(&self) -> Option<BranchPredictionState> {
        self.choice_initial_state
    }

    pub(crate) fn max_states(&self) -> usize {
        self.max_states
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WcetProfile {
    #[serde(default)]
    default_loop_bound: Option<u32>,
    #[serde(default = "default_auto_loop_bounds")]
    auto_loop_bounds: bool,
    #[serde(default = "default_wcet_max_states")]
    max_states: usize,
    #[serde(default)]
    bound_nonterminating_loops: bool,
    #[serde(default)]
    loop_bounds: Vec<WcetLoopBound>,
}

impl WcetProfile {
    pub(crate) fn default_loop_bound(&self) -> Option<u32> {
        self.default_loop_bound
    }

    pub(crate) fn auto_loop_bounds(&self) -> bool {
        self.auto_loop_bounds
    }

    pub(crate) fn max_states(&self) -> usize {
        self.max_states
    }

    pub(crate) fn loop_bounds(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.loop_bounds
            .iter()
            .map(|entry| (entry.header, entry.bound))
    }

    pub(crate) fn loop_bound_count(&self) -> usize {
        self.loop_bounds.len()
    }

    pub(crate) fn bound_nonterminating_loops(&self) -> bool {
        self.bound_nonterminating_loops
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WcetLoopBound {
    header: u64,
    bound: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum PipelineAnalysisMode {
    #[default]
    Concrete,
    Abstract,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PipelineProfile {
    #[serde(default)]
    analysis: PipelineAnalysisMode,
    #[serde(default = "default_issue_width")]
    issue_width: u32,
    #[serde(default)]
    resources: BTreeMap<String, u32>,
    #[serde(default)]
    register_file: Option<PipelineRegisterFileProfile>,
    #[serde(default)]
    forwarding: Option<PipelineForwardingProfile>,
    #[serde(default)]
    store_forwarding: Option<PipelineStoreForwardingProfile>,
    #[serde(default)]
    branch_penalty: Option<CostSpec>,
    #[serde(default)]
    instructions: Vec<PipelineInstruction>,
}

impl PipelineProfile {
    pub(crate) fn analysis_mode(&self) -> PipelineAnalysisMode {
        self.analysis
    }

    pub(crate) fn issue_width(&self) -> u32 {
        self.issue_width
    }

    /// Number of units for a resource. Unlisted resources have one unit.
    pub(crate) fn resource_units(&self, resource: &str) -> usize {
        self.resources
            .get(resource)
            .copied()
            .and_then(|units| usize::try_from(units).ok())
            .unwrap_or(1)
            .max(1)
    }

    pub(crate) fn resources(&self) -> &BTreeMap<String, u32> {
        &self.resources
    }

    pub(crate) fn register_file(&self) -> Option<&PipelineRegisterFileProfile> {
        self.register_file.as_ref()
    }

    pub(crate) fn forwarding(&self) -> Option<&PipelineForwardingProfile> {
        self.forwarding.as_ref()
    }

    pub(crate) fn store_forwarding(&self) -> Option<&PipelineStoreForwardingProfile> {
        self.store_forwarding.as_ref()
    }

    pub(crate) fn forwarding_override_count(&self) -> usize {
        self.instructions
            .iter()
            .filter(|instruction| instruction.forwarding_latency.is_some())
            .count()
    }

    pub(crate) fn resource_summary(&self) -> String {
        self.resources
            .iter()
            .map(|(resource, units)| format!("{resource}={units}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    pub(crate) fn branch_penalty(&self) -> CostRange {
        self.branch_penalty
            .as_ref()
            .map_or_else(|| CostRange::new(1.0, 3.0), CostSpec::cost_range)
    }

    pub(crate) fn instruction_for(
        &self,
        class: InstructionClass,
        mnemonic: &str,
    ) -> Option<&PipelineInstruction> {
        let mut best: Option<(&PipelineInstruction, u8)> = None;
        for instruction in &self.instructions {
            if !instruction.matches(class, mnemonic) {
                continue;
            }
            let specificity = instruction.specificity();
            if best.is_none_or(|(_, current)| specificity > current) {
                best = Some((instruction, specificity));
            }
        }
        best.map(|(instruction, _)| instruction)
    }

    pub(crate) fn instruction_override_count(&self) -> usize {
        self.instructions.len()
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PipelineRegisterFileProfile {
    read_ports: u32,
    write_ports: u32,
}

impl PipelineRegisterFileProfile {
    pub(crate) fn read_ports(&self) -> u32 {
        self.read_ports
    }

    pub(crate) fn write_ports(&self) -> u32 {
        self.write_ports
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PipelineForwardingProfile {
    #[serde(default)]
    default_latency: Option<u32>,
}

impl PipelineForwardingProfile {
    pub(crate) fn default_latency(&self) -> Option<u32> {
        self.default_latency
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PipelineStoreForwardingProfile {
    latency: u32,
    entries: u32,
}

impl PipelineStoreForwardingProfile {
    pub(crate) fn latency(&self) -> u32 {
        self.latency
    }

    pub(crate) fn entries(&self) -> u32 {
        self.entries
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PipelineInstruction {
    #[serde(default)]
    class: Option<InstructionClass>,
    #[serde(default)]
    mnemonic: Option<String>,
    resources: Vec<String>,
    latency: u32,
    #[serde(default)]
    forwarding_latency: Option<u32>,
    #[serde(default = "default_occupancy")]
    occupancy: u32,
}

impl PipelineInstruction {
    fn matches(&self, class: InstructionClass, mnemonic: &str) -> bool {
        let class_matches = self.class.is_none_or(|candidate| candidate == class);
        let mnemonic_matches = self.mnemonic.as_deref().is_none_or(|candidate| {
            crate::timing::canonical_mnemonic(candidate).eq_ignore_ascii_case(mnemonic)
        });
        class_matches && mnemonic_matches
    }

    fn specificity(&self) -> u8 {
        2 * u8::from(self.mnemonic.is_some()) + u8::from(self.class.is_some())
    }

    pub(crate) fn latency(&self) -> u32 {
        self.latency
    }

    pub(crate) fn forwarding_latency(&self) -> Option<u32> {
        self.forwarding_latency
    }

    pub(crate) fn occupancy(&self) -> u32 {
        self.occupancy
    }

    pub(crate) fn resources(&self) -> &[String] {
        &self.resources
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum CostSpec {
    Exact(f64),
    Range(CostRangeSpec),
}

impl CostSpec {
    fn cost_range(&self) -> CostRange {
        match self {
            Self::Exact(value) => CostRange::exact(*value),
            Self::Range(range) => CostRange::new(range.min, range.max),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CostRangeSpec {
    min: f64,
    max: f64,
}

/// The effective instruction-cost override selected for one instruction.
pub(crate) struct MatchedCost {
    pub cycles: CostRange,
}

impl BoardProfile {
    /// Loads and validates a TOML or JSON profile from `path`.
    ///
    /// Files ending in `.json` are parsed as JSON; every other extension is
    /// parsed as TOML.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadFile`] for I/O failures and [`Error::Config`] for
    /// invalid syntax, unknown fields or inconsistent profile data.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::ReadFile {
            path: path.to_path_buf(),
            source,
        })?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|error| Error::Config(format!("board profile is not UTF-8: {error}")))?;
        let is_json = path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
        let mut profile = if is_json {
            Self::parse_json(text)?
        } else {
            Self::parse_toml(text)?
        };
        profile.source = Some(path.to_path_buf());
        profile.sha256 = Some(sha256_hex(&bytes));
        Ok(profile)
    }

    /// Returns a complete, safe-default TOML profile template for `cpu`.
    ///
    /// Only `cpu` is active. Board-specific models are included as commented
    /// examples because guessing them would make a WCET bound unsound.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] when `cpu` is not a known timing model.
    pub fn default_profile_template(cpu: &str) -> Result<String> {
        let model = TimingModel::from_name(cpu).ok_or_else(|| {
            Error::Config(format!(
                "board profile CPU {cpu:?} is not a known timing model"
            ))
        })?;
        Ok(DEFAULT_PROFILE_TEMPLATE
            .replace("__CPU__", model.id())
            .replace("__ARCH__", model.arch())
            .replace("__ID__", model.id()))
    }

    /// Parses and validates a TOML profile.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] for invalid syntax or inconsistent data.
    pub fn parse_toml(text: &str) -> Result<Self> {
        let mut profile: Self = toml::from_str(text)
            .map_err(|error| Error::Config(format!("invalid board profile TOML: {error}")))?;
        profile.resolve_defaults()?;
        profile.sha256 = Some(sha256_hex(text.as_bytes()));
        profile.validate()?;
        Ok(profile)
    }

    /// Parses and validates a JSON profile.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] for invalid syntax or inconsistent data.
    pub fn parse_json(text: &str) -> Result<Self> {
        let mut profile: Self = serde_json::from_str(text)
            .map_err(|error| Error::Config(format!("invalid board profile JSON: {error}")))?;
        profile.resolve_defaults()?;
        profile.sha256 = Some(sha256_hex(text.as_bytes()));
        profile.validate()?;
        Ok(profile)
    }

    fn resolve_defaults(&mut self) -> Result<()> {
        if self.arch.trim().is_empty() {
            let Some(model) = TimingModel::from_name(&self.cpu) else {
                return Err(Error::Config(format!(
                    "board profile CPU {:?} is not a known timing model",
                    self.cpu
                )));
            };
            model.arch().clone_into(&mut self.arch);
        }
        Ok(())
    }

    /// Validates profile structure and cross-field invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] describing the first invalid field or
    /// relationship.
    pub fn validate(&self) -> Result<()> {
        self.validate_identity()?;
        self.validate_clocks()?;
        self.validate_memory()?;
        self.validate_instruction_costs()?;
        self.validate_pipeline()?;
        self.validate_instruction_cache()?;
        self.validate_data_cache()?;
        self.validate_branch_prediction()?;
        self.validate_branch_target_buffer()?;
        self.validate_return_address_stack()?;
        self.validate_multicore()?;
        self.validate_wcet()?;
        self.validate_system()?;
        for caveat in &self.caveats {
            validate_text("caveats", caveat)?;
        }
        Ok(())
    }

    fn validate_identity(&self) -> Result<()> {
        if !(MIN_BOARD_PROFILE_SCHEMA_VERSION..=BOARD_PROFILE_SCHEMA_VERSION)
            .contains(&self.schema_version)
        {
            return Err(Error::Config(format!(
                "unsupported board profile schema_version {}; expected {}..={}",
                self.schema_version, MIN_BOARD_PROFILE_SCHEMA_VERSION, BOARD_PROFILE_SCHEMA_VERSION
            )));
        }
        validate_text("id", &self.id)?;
        if let Some(name) = &self.name {
            validate_text("name", name)?;
        }
        validate_text("arch", &self.arch)?;
        validate_text("cpu", &self.cpu)?;
        let Some(model) = TimingModel::from_name(&self.cpu) else {
            return Err(Error::Config(format!(
                "board profile CPU {:?} is not a known timing model",
                self.cpu
            )));
        };
        if !arch_matches(&self.arch, model.arch()) {
            return Err(Error::Config(format!(
                "board profile arch {:?} does not match CPU model {} ({})",
                self.arch,
                model.id(),
                model.arch()
            )));
        }
        Ok(())
    }

    fn validate_clocks(&self) -> Result<()> {
        for (name, clock) in &self.clocks {
            if !valid_domain_name(name) {
                return Err(Error::Config(format!(
                    "board profile clock name {name:?} must contain only ASCII letters, digits, '_' or '-'"
                )));
            }
            if clock.hz == 0 {
                return Err(Error::Config(format!(
                    "board profile clock {name:?} must have a positive frequency"
                )));
            }
        }
        Ok(())
    }

    fn validate_memory(&self) -> Result<()> {
        let mut region_names = BTreeSet::new();
        for region in &self.memory {
            validate_text("memory.name", &region.name)?;
            if !region_names.insert(region.name.as_str()) {
                return Err(Error::Config(format!(
                    "board profile memory region {:?} is declared twice",
                    region.name
                )));
            }
            if region.size == 0 {
                return Err(Error::Config(format!(
                    "board profile memory region {:?} must have a non-zero size",
                    region.name
                )));
            }
            if region.end().is_none() {
                return Err(Error::Config(format!(
                    "board profile memory region {:?} overflows the address space",
                    region.name
                )));
            }
            if region.fetch_width_bytes == 0 {
                return Err(Error::Config(format!(
                    "board profile memory region {:?} fetch_width_bytes must be positive",
                    region.name
                )));
            }
            if region.data_width_bytes == Some(0) {
                return Err(Error::Config(format!(
                    "board profile memory region {:?} data_width_bytes must be positive",
                    region.name
                )));
            }
            if region.has_data_timing() && self.schema_version < 2 {
                return Err(Error::Config(
                    "board profile data-memory timing requires schema_version 2".to_owned(),
                ));
            }
            if region.mmio && region.cacheable == Some(true) {
                return Err(Error::Config(format!(
                    "memory region '{}' cannot set both mmio = true and cacheable = true",
                    region.name
                )));
            }
        }
        let mut sorted: Vec<&MemoryRegion> = self.memory.iter().collect();
        sorted.sort_by_key(|region| region.start);
        for pair in sorted.windows(2) {
            let [left, right] = pair else {
                continue;
            };
            if left.end().is_some_and(|end| end > right.start) {
                return Err(Error::Config(format!(
                    "board profile memory regions {:?} and {:?} overlap",
                    left.name, right.name
                )));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn validate_pipeline(&self) -> Result<()> {
        let Some(pipeline) = &self.pipeline else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile pipeline requires schema_version 2".to_owned(),
            ));
        }
        let Some(model) = TimingModel::from_name(&self.cpu) else {
            return Err(Error::Config(format!(
                "board profile CPU {:?} is not a known timing model",
                self.cpu
            )));
        };
        if !model.supports_pipeline_model() {
            return Err(Error::Config(format!(
                "board profile [pipeline] supports RISC-V and AArch64 models, not {}",
                model.id()
            )));
        }
        if pipeline.issue_width == 0 || pipeline.issue_width > MAX_PIPELINE_ISSUE_WIDTH {
            return Err(Error::Config(format!(
                "board profile pipeline.issue_width must be between 1 and {MAX_PIPELINE_ISSUE_WIDTH}, not {}",
                pipeline.issue_width
            )));
        }
        for (resource, units) in &pipeline.resources {
            if !valid_pipeline_resource_name(resource) {
                return Err(Error::Config(format!(
                    "board profile pipeline.resources has invalid resource {resource:?}"
                )));
            }
            if *units == 0 || *units > MAX_PIPELINE_RESOURCE_UNITS {
                return Err(Error::Config(format!(
                    "board profile pipeline.resources[{resource:?}] must be between 1 and {MAX_PIPELINE_RESOURCE_UNITS} units, not {units}"
                )));
            }
        }
        if let Some(register_file) = &pipeline.register_file {
            for (name, ports) in [
                ("read_ports", register_file.read_ports),
                ("write_ports", register_file.write_ports),
            ] {
                if ports == 0 || ports > MAX_PIPELINE_REGISTER_PORTS {
                    return Err(Error::Config(format!(
                        "board profile pipeline.register_file.{name} must be between 1 and {MAX_PIPELINE_REGISTER_PORTS}, not {ports}"
                    )));
                }
            }
        }
        if let Some(forwarding) = &pipeline.forwarding
            && forwarding.default_latency == Some(0)
        {
            return Err(Error::Config(
                "board profile pipeline.forwarding.default_latency must be positive".to_owned(),
            ));
        }
        if let Some(store_forwarding) = &pipeline.store_forwarding {
            if store_forwarding.latency == 0
                || store_forwarding.latency > MAX_STORE_FORWARDING_LATENCY
            {
                return Err(Error::Config(format!(
                    "board profile pipeline.store_forwarding.latency must be between 1 and {MAX_STORE_FORWARDING_LATENCY}, not {}",
                    store_forwarding.latency
                )));
            }
            if store_forwarding.entries == 0 || store_forwarding.entries > MAX_STORE_BUFFER_ENTRIES
            {
                return Err(Error::Config(format!(
                    "board profile pipeline.store_forwarding.entries must be between 1 and {MAX_STORE_BUFFER_ENTRIES}, not {}",
                    store_forwarding.entries
                )));
            }
        }
        if let Some(branch_penalty) = &pipeline.branch_penalty
            && !branch_penalty.cost_range().is_valid()
        {
            return Err(Error::Config(
                "board profile pipeline.branch_penalty has an invalid cycle range".to_owned(),
            ));
        }
        let mut selectors = BTreeSet::new();
        for (index, instruction) in pipeline.instructions.iter().enumerate() {
            if instruction.class.is_none() && instruction.mnemonic.is_none() {
                return Err(Error::Config(format!(
                    "board profile pipeline.instructions[{index}] needs class or mnemonic"
                )));
            }
            let mnemonic = instruction.mnemonic.as_deref().map(|value| {
                let canonical = crate::timing::canonical_mnemonic(value);
                if canonical.is_empty()
                    || canonical
                        .chars()
                        .any(|character| character.is_whitespace() || character.is_control())
                {
                    return Err(Error::Config(format!(
                        "board profile pipeline.instructions[{index}] has invalid mnemonic {value:?}"
                    )));
                }
                Ok(canonical.to_ascii_lowercase())
            });
            let mnemonic = mnemonic.transpose()?;
            if instruction.resources.is_empty() {
                return Err(Error::Config(format!(
                    "board profile pipeline.instructions[{index}] needs at least one resource"
                )));
            }
            let mut resources = BTreeSet::new();
            for resource in &instruction.resources {
                if !valid_pipeline_resource_name(resource) {
                    return Err(Error::Config(format!(
                        "board profile pipeline.instructions[{index}] has invalid resource {resource:?}"
                    )));
                }
                if !resources.insert(resource.as_str()) {
                    return Err(Error::Config(format!(
                        "board profile pipeline.instructions[{index}] repeats resource {resource:?}"
                    )));
                }
            }
            if instruction.latency == 0 || instruction.occupancy == 0 {
                return Err(Error::Config(format!(
                    "board profile pipeline.instructions[{index}] latency and occupancy must be positive"
                )));
            }
            if let Some(forwarding_latency) = instruction.forwarding_latency {
                if pipeline.forwarding.is_none() {
                    return Err(Error::Config(format!(
                        "board profile pipeline.instructions[{index}].forwarding_latency requires [pipeline.forwarding]"
                    )));
                }
                if forwarding_latency == 0 || forwarding_latency > instruction.latency {
                    return Err(Error::Config(format!(
                        "board profile pipeline.instructions[{index}].forwarding_latency must be between 1 and its latency ({}), not {forwarding_latency}",
                        instruction.latency
                    )));
                }
            }
            if !selectors.insert((instruction.class, mnemonic)) {
                return Err(Error::Config(format!(
                    "board profile pipeline.instructions[{index}] duplicates an earlier selector"
                )));
            }
        }
        Ok(())
    }

    fn validate_instruction_cache(&self) -> Result<()> {
        let Some(cache) = &self.instruction_cache else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile instruction_cache requires schema_version 2".to_owned(),
            ));
        }
        if cache.size == 0 {
            return Err(Error::Config(
                "board profile instruction_cache.size must be positive".to_owned(),
            ));
        }
        if cache.line_bytes == 0 || !cache.line_bytes.is_power_of_two() {
            return Err(Error::Config(
                "board profile instruction_cache.line_bytes must be a positive power of two"
                    .to_owned(),
            ));
        }
        if cache.ways == 0 {
            return Err(Error::Config(
                "board profile instruction_cache.ways must be positive".to_owned(),
            ));
        }
        let line_total = u64::from(cache.line_bytes) * u64::from(cache.ways);
        if cache.size % line_total != 0 {
            return Err(Error::Config(
                "board profile instruction_cache.size must be divisible by line_bytes * ways"
                    .to_owned(),
            ));
        }
        if cache.miss_penalty == 0 {
            return Err(Error::Config(
                "board profile instruction_cache.miss_penalty must be positive".to_owned(),
            ));
        }
        if cache.max_states == 0 {
            return Err(Error::Config(
                "board profile instruction_cache.max_states must be positive".to_owned(),
            ));
        }
        if cache.replacement == CacheReplacement::Plru && !cache.ways.is_power_of_two() {
            return Err(Error::Config(
                "board profile instruction_cache tree-PLRU replacement requires ways to be a power of two"
                    .to_owned(),
            ));
        }
        if cache.replacement != CacheReplacement::Lru
            && cache.analysis == Some(CacheAnalysisMode::Concrete)
        {
            return Err(Error::Config(
                "board profile instruction_cache plru/fifo replacement requires analysis = \"abstract\""
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_data_cache(&self) -> Result<()> {
        let Some(cache) = &self.data_cache else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile data_cache requires schema_version 2".to_owned(),
            ));
        }
        if cache.size == 0 {
            return Err(Error::Config(
                "board profile data_cache.size must be positive".to_owned(),
            ));
        }
        if cache.line_bytes == 0 || !cache.line_bytes.is_power_of_two() {
            return Err(Error::Config(
                "board profile data_cache.line_bytes must be a positive power of two".to_owned(),
            ));
        }
        if cache.ways == 0 {
            return Err(Error::Config(
                "board profile data_cache.ways must be positive".to_owned(),
            ));
        }
        let line_total = u64::from(cache.line_bytes) * u64::from(cache.ways);
        if cache.size % line_total != 0 {
            return Err(Error::Config(
                "board profile data_cache.size must be divisible by line_bytes * ways".to_owned(),
            ));
        }
        if cache.miss_penalty == 0 {
            return Err(Error::Config(
                "board profile data_cache.miss_penalty must be positive".to_owned(),
            ));
        }
        if cache.max_states == 0 {
            return Err(Error::Config(
                "board profile data_cache.max_states must be positive".to_owned(),
            ));
        }
        if cache.replacement == CacheReplacement::Plru && !cache.ways.is_power_of_two() {
            return Err(Error::Config(
                "board profile data_cache tree-PLRU replacement requires ways to be a power of two"
                    .to_owned(),
            ));
        }
        if cache.replacement != CacheReplacement::Lru
            && cache.analysis == Some(CacheAnalysisMode::Concrete)
        {
            return Err(Error::Config(
                "board profile data_cache plru/fifo replacement requires analysis = \"abstract\""
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_branch_prediction(&self) -> Result<()> {
        let Some(prediction) = &self.branch_prediction else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile branch_prediction requires schema_version 2".to_owned(),
            ));
        }
        if prediction.mispredict_penalty == 0 {
            return Err(Error::Config(
                "board profile branch_prediction.mispredict_penalty must be positive".to_owned(),
            ));
        }
        if prediction.max_states == 0 {
            return Err(Error::Config(
                "board profile branch_prediction.max_states must be positive".to_owned(),
            ));
        }
        if prediction.is_history_model() {
            let Some(bits) = prediction.history_bits else {
                return Err(Error::Config(
                    "board profile branch_prediction.history_bits is required for history-based models"
                        .to_owned(),
                ));
            };
            if !(1..=16).contains(&bits) {
                return Err(Error::Config(
                    "board profile branch_prediction.history_bits must be in 1..=16".to_owned(),
                ));
            }
            let Some(history) = prediction.initial_history else {
                return Err(Error::Config(
                    "board profile branch_prediction.initial_history is required for history-based models"
                        .to_owned(),
                ));
            };
            if prediction.is_two_level()
                && (prediction.level1_history.is_none() || prediction.level2_table.is_none())
            {
                return Err(Error::Config(
                    "board profile branch_prediction.level1_history and level2_table are required for two-level"
                        .to_owned(),
                ));
            }
            if history >= (1_u64 << bits) {
                return Err(Error::Config(format!(
                    "board profile branch_prediction.initial_history must fit in {bits} bit(s)"
                )));
            }
        } else if prediction.history_bits.is_some() || prediction.initial_history.is_some() {
            return Err(Error::Config(
                "board profile branch_prediction.history_bits/initial_history require a history-based model"
                    .to_owned(),
            ));
        }
        if !prediction.is_two_level()
            && (prediction.level1_history.is_some() || prediction.level2_table.is_some())
        {
            return Err(Error::Config(
                "board profile branch_prediction.level1_history/level2_table require two-level"
                    .to_owned(),
            ));
        }
        if !prediction.is_tournament() && prediction.choice_initial_state.is_some() {
            return Err(Error::Config(
                "board profile branch_prediction.choice_initial_state requires tournament"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_branch_target_buffer(&self) -> Result<()> {
        let Some(btb) = &self.branch_target_buffer else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile branch_target_buffer requires schema_version 2".to_owned(),
            ));
        }
        if btb.entries == 0 {
            return Err(Error::Config(
                "board profile branch_target_buffer.entries must be positive".to_owned(),
            ));
        }
        if btb.ways == 0 {
            return Err(Error::Config(
                "board profile branch_target_buffer.ways must be positive".to_owned(),
            ));
        }
        if btb.entries % u64::from(btb.ways) != 0 {
            return Err(Error::Config(
                "board profile branch_target_buffer.entries must be divisible by ways".to_owned(),
            ));
        }
        if btb.miss_penalty == 0 {
            return Err(Error::Config(
                "board profile branch_target_buffer.miss_penalty must be positive".to_owned(),
            ));
        }
        if btb.max_states == 0 {
            return Err(Error::Config(
                "board profile branch_target_buffer.max_states must be positive".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_return_address_stack(&self) -> Result<()> {
        let Some(ras) = &self.return_address_stack else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile return_address_stack requires schema_version 2".to_owned(),
            ));
        }
        if ras.entries == 0 {
            return Err(Error::Config(
                "board profile return_address_stack.entries must be positive".to_owned(),
            ));
        }
        if ras.miss_penalty == 0 {
            return Err(Error::Config(
                "board profile return_address_stack.miss_penalty must be positive".to_owned(),
            ));
        }
        if ras.max_states == 0 {
            return Err(Error::Config(
                "board profile return_address_stack.max_states must be positive".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_multicore(&self) -> Result<()> {
        let Some(multicore) = &self.multicore else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile multicore requires schema_version 2".to_owned(),
            ));
        }
        if !matches!(
            multicore.model.as_str(),
            "access-budget" | "tdma" | "round-robin" | "fixed-priority"
        ) {
            return Err(Error::Config(format!(
                "board profile multicore.model must be \"access-budget\", \"tdma\", \"round-robin\", or \"fixed-priority\", not {:?}",
                multicore.model
            )));
        }
        if multicore.cores < 2 {
            return Err(Error::Config(
                "board profile multicore.cores must be at least 2".to_owned(),
            ));
        }
        if multicore.core_id >= multicore.cores {
            return Err(Error::Config(format!(
                "board profile multicore.core_id {} is outside 0..{}",
                multicore.core_id, multicore.cores
            )));
        }
        if matches!(
            multicore.model.as_str(),
            "tdma" | "round-robin" | "fixed-priority"
        ) {
            let slot = multicore.bus_slot_cycles.ok_or_else(|| {
                Error::Config(format!(
                    "board profile multicore.model {:?} requires bus_slot_cycles >= 1",
                    multicore.model
                ))
            })?;
            if slot == 0 {
                return Err(Error::Config(
                    "board profile multicore.bus_slot_cycles must be at least 1".to_owned(),
                ));
            }
        }
        if multicore.model == "tdma"
            && let Some(slots) = multicore.bus_slots_per_frame
            && slots < multicore.cores
        {
            return Err(Error::Config(format!(
                "board profile multicore.bus_slots_per_frame ({slots}) must be >= cores ({})",
                multicore.cores
            )));
        }
        if multicore.model == "fixed-priority" {
            if let Some(higher) = multicore.higher_priority_cores
                && higher >= multicore.cores
            {
                return Err(Error::Config(format!(
                    "board profile multicore.higher_priority_cores ({higher}) must be < cores ({})",
                    multicore.cores
                )));
            }
            if let Some(burst) = multicore.max_burst_transactions
                && burst == 0
            {
                return Err(Error::Config(
                    "board profile multicore.max_burst_transactions must be at least 1".to_owned(),
                ));
            }
        }
        for caveat in &multicore.caveats {
            validate_text("multicore.caveats", caveat)?;
        }
        Ok(())
    }

    fn validate_wcet(&self) -> Result<()> {
        let Some(wcet) = &self.wcet else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile wcet requires schema_version 2".to_owned(),
            ));
        }
        if wcet.default_loop_bound == Some(0) {
            return Err(Error::Config(
                "board profile wcet.default_loop_bound must be positive".to_owned(),
            ));
        }
        if wcet.max_states == 0 {
            return Err(Error::Config(
                "board profile wcet.max_states must be positive".to_owned(),
            ));
        }
        let mut headers = BTreeSet::new();
        for (index, entry) in wcet.loop_bounds.iter().enumerate() {
            if entry.bound == 0 {
                return Err(Error::Config(format!(
                    "board profile wcet.loop_bounds[{index}].bound must be positive"
                )));
            }
            if !headers.insert(entry.header) {
                return Err(Error::Config(format!(
                    "board profile wcet loop header 0x{:x} is declared twice",
                    entry.header
                )));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn validate_system(&self) -> Result<()> {
        let Some(system) = &self.system else {
            return Ok(());
        };
        if self.schema_version < 2 {
            return Err(Error::Config(
                "board profile system requires schema_version 2".to_owned(),
            ));
        }
        if self.wcet.is_none() {
            return Err(Error::Config(
                "board profile system requires a [wcet] section".to_owned(),
            ));
        }
        let mut resources = BTreeMap::new();
        for (index, resource) in system.resources.iter().enumerate() {
            validate_text("system.resources.name", &resource.name)?;
            if resource.capacity == 0 {
                return Err(Error::Config(format!(
                    "board profile system.resources[{index}].capacity must be positive"
                )));
            }
            if resources
                .insert(resource.name.as_str(), resource.capacity)
                .is_some()
            {
                return Err(Error::Config(format!(
                    "board profile system resource {:?} is declared twice",
                    resource.name
                )));
            }
        }
        let mut locks = BTreeSet::new();
        for lock in &system.locks {
            validate_text("system.locks.name", &lock.name)?;
            if !locks.insert(lock.name.as_str()) {
                return Err(Error::Config(format!(
                    "board profile system lock {:?} is declared twice",
                    lock.name
                )));
            }
        }
        let has_task_locks = system.tasks.iter().any(|task| !task.locks.is_empty());
        if system.blocking_model.is_none() && (!system.locks.is_empty() || has_task_locks) {
            return Err(Error::Config(
                "board profile system locks require blocking_model = \"priority-ceiling\""
                    .to_owned(),
            ));
        }
        if system.horizon_ns == Some(0) {
            return Err(Error::Config(
                "board profile system.horizon_ns must be positive".to_owned(),
            ));
        }
        if system.slot_ns == Some(0) {
            return Err(Error::Config(
                "board profile system.slot_ns must be positive".to_owned(),
            ));
        }
        if system.slot_ns.is_some() && system.horizon_ns.is_none() {
            return Err(Error::Config(
                "board profile system.slot_ns requires system.horizon_ns".to_owned(),
            ));
        }
        let mut has_period = false;
        let mut targets = BTreeSet::new();
        for (index, task) in system.tasks.iter().enumerate() {
            validate_text("system.tasks.target", &task.target)?;
            if task.activations == Some(0) {
                return Err(Error::Config(format!(
                    "board profile system.tasks[{index}].activations must be positive"
                )));
            }
            if task.deadline_ns == Some(0) {
                return Err(Error::Config(format!(
                    "board profile system.tasks[{index}].deadline_ns must be positive"
                )));
            }
            if let Some(period) = task.period_ns {
                if period == 0 {
                    return Err(Error::Config(format!(
                        "board profile system.tasks[{index}].period_ns must be positive"
                    )));
                }
                has_period = true;
            } else if task.release_offset_ns.is_some() || task.release_jitter_ns.is_some() {
                return Err(Error::Config(format!(
                    "board profile system.tasks[{index}] sets release offset/jitter without period_ns"
                )));
            }
            if !targets.insert(task.target.as_str()) {
                return Err(Error::Config(format!(
                    "board profile system task target {:?} is declared twice",
                    task.target
                )));
            }
            for (resource, units) in &task.resources {
                let Some(capacity) = resources.get(resource.as_str()) else {
                    return Err(Error::Config(format!(
                        "board profile system task {:?} uses undeclared resource {:?}",
                        task.target, resource
                    )));
                };
                if *units == 0 {
                    return Err(Error::Config(format!(
                        "board profile system task {:?} resource {:?} units must be positive",
                        task.target, resource
                    )));
                }
                if units > capacity {
                    return Err(Error::Config(format!(
                        "board profile system task {:?} needs {units} unit(s) of resource {:?}, capacity is {capacity}",
                        task.target, resource
                    )));
                }
            }
            for (lock, hold_ns) in &task.locks {
                if !locks.contains(lock.as_str()) {
                    return Err(Error::Config(format!(
                        "board profile system task {:?} uses undeclared lock {:?}",
                        task.target, lock
                    )));
                }
                if *hold_ns == 0 {
                    return Err(Error::Config(format!(
                        "board profile system task {:?} lock {:?} hold_ns must be positive",
                        task.target, lock
                    )));
                }
            }
        }
        if has_period && system.horizon_ns.is_none() {
            return Err(Error::Config(
                "board profile system tasks with period_ns require system.horizon_ns".to_owned(),
            ));
        }
        let mut links = BTreeSet::new();
        for (index, link) in system.links.iter().enumerate() {
            validate_text("system.links.from", &link.from)?;
            validate_text("system.links.to", &link.to)?;
            if link.from == link.to {
                return Err(Error::Config(format!(
                    "board profile system.links[{index}] cannot link a task to itself"
                )));
            }
            if link.count == 0 {
                return Err(Error::Config(format!(
                    "board profile system.links[{index}].count must be positive"
                )));
            }
            if !links.insert((link.from.as_str(), link.to.as_str(), link.kind)) {
                return Err(Error::Config(format!(
                    "board profile system link {:?} -> {:?} ({}) is declared twice",
                    link.from,
                    link.to,
                    link.kind.name()
                )));
            }
        }
        Ok(())
    }

    fn validate_instruction_costs(&self) -> Result<()> {
        let mut selectors = BTreeSet::new();
        for (index, override_) in self.instruction_costs.iter().enumerate() {
            if override_.class.is_none() && override_.mnemonic.is_none() {
                return Err(Error::Config(format!(
                    "board profile instruction_costs[{index}] needs class or mnemonic"
                )));
            }
            let mnemonic = override_.mnemonic.as_deref().map(|value| {
                let canonical = crate::timing::canonical_mnemonic(value);
                if canonical.is_empty()
                    || canonical
                        .chars()
                        .any(|character| character.is_whitespace() || character.is_control())
                {
                    return Err(Error::Config(format!(
                        "board profile instruction_costs[{index}] has invalid mnemonic {value:?}"
                    )));
                }
                Ok(canonical.to_ascii_lowercase())
            });
            let mnemonic = mnemonic.transpose()?;
            if !override_.cost_range().is_valid() {
                return Err(Error::Config(format!(
                    "board profile instruction_costs[{index}] has an invalid cycle range"
                )));
            }
            if let Some(note) = &override_.note {
                validate_text("instruction_costs.note", note)?;
            }
            if !selectors.insert((override_.class, mnemonic)) {
                return Err(Error::Config(format!(
                    "board profile instruction_costs[{index}] duplicates an earlier selector"
                )));
            }
        }
        Ok(())
    }

    /// Profile schema version.
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Stable profile ID.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Human-readable profile name.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Architecture string from the profile.
    #[must_use]
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// CPU/timing-model name from the profile.
    #[must_use]
    pub fn cpu(&self) -> &str {
        &self.cpu
    }

    /// Path the profile was loaded from, when it was loaded from a file.
    #[must_use]
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// SHA-256 of the loaded profile file or parsed text.
    #[must_use]
    pub fn sha256(&self) -> Option<&str> {
        self.sha256.as_deref()
    }

    /// Extra caveats supplied by the profile author.
    #[must_use]
    pub fn caveats(&self) -> &[String] {
        &self.caveats
    }

    /// Profile-wide confidence override for block timing.
    #[must_use]
    pub fn confidence(&self) -> Option<Confidence> {
        self.confidence
    }

    /// Unknown-instruction diagnostic policy.
    #[must_use]
    pub fn unknown_instruction_policy(&self) -> UnknownInstructionPolicy {
        self.unknown_instructions
    }

    /// Core clock frequency from the profile.
    #[must_use]
    pub fn core_clock_hz(&self) -> Option<u64> {
        self.clocks.get("core").map(|clock| clock.hz)
    }

    /// Number of clock domains declared by the profile.
    #[must_use]
    pub fn clock_count(&self) -> usize {
        self.clocks.len()
    }

    /// Number of memory regions declared by the profile.
    #[must_use]
    pub fn memory_region_count(&self) -> usize {
        self.memory.len()
    }

    /// Memory regions used for data-memory latency analysis.
    #[must_use]
    pub(crate) fn data_memory_regions(&self) -> &[MemoryRegion] {
        &self.memory
    }

    /// Whether any memory region declares data-access timing.
    #[must_use]
    pub(crate) fn data_memory_enabled(&self) -> bool {
        self.memory.iter().any(MemoryRegion::has_data_timing)
    }

    /// Returns whether `[address, address + width)` is cacheable according to configured regions.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_data_address_cacheable(&self, address: u64, width: u32) -> bool {
        is_address_cacheable(&self.memory, address, width)
    }

    /// Number of instruction-cost overrides declared by the profile.
    #[must_use]
    pub fn instruction_cost_override_count(&self) -> usize {
        self.instruction_costs.len()
    }

    /// Optional in-order pipeline/resource model.
    #[must_use]
    pub(crate) fn pipeline(&self) -> Option<&PipelineProfile> {
        self.pipeline.as_ref()
    }

    /// Optional instruction-cache model.
    #[must_use]
    pub(crate) fn instruction_cache(&self) -> Option<&InstructionCacheProfile> {
        self.instruction_cache.as_ref()
    }

    /// Optional data-cache model.
    #[must_use]
    pub(crate) fn data_cache(&self) -> Option<&DataCacheProfile> {
        self.data_cache.as_ref()
    }

    /// Optional branch-prediction model.
    #[must_use]
    pub(crate) fn branch_prediction(&self) -> Option<&BranchPredictionProfile> {
        self.branch_prediction.as_ref()
    }

    pub(crate) fn branch_target_buffer(&self) -> Option<&BtbProfile> {
        self.branch_target_buffer.as_ref()
    }

    pub(crate) fn return_address_stack(&self) -> Option<&RasProfile> {
        self.return_address_stack.as_ref()
    }

    /// Optional WCET analysis configuration.
    #[must_use]
    pub(crate) fn multicore(&self) -> Option<&MulticoreProfile> {
        self.multicore.as_ref()
    }

    pub(crate) fn wcet(&self) -> Option<&WcetProfile> {
        self.wcet.as_ref()
    }

    /// Optional layered system-model activation and resource configuration.
    pub(crate) fn system(&self) -> Option<&SystemProfile> {
        self.system.as_ref()
    }

    /// Largest fetch wait-state count on an executable Flash region.
    #[must_use]
    pub fn max_flash_wait_states(&self) -> Option<u32> {
        self.memory
            .iter()
            .filter(|region| region.executable && region.kind == MemoryKind::Flash)
            .map(|region| region.fetch_wait_states)
            .max()
    }

    /// Largest fetch wait-state count on any executable region.
    #[must_use]
    pub fn max_fetch_wait_states(&self) -> Option<u32> {
        self.memory
            .iter()
            .filter(|region| region.executable)
            .map(|region| region.fetch_wait_states)
            .max()
    }

    /// Builds schema frequency domains for every profile clock.
    #[must_use]
    pub fn frequency_domains(&self) -> Vec<FrequencyDomain> {
        self.clocks
            .iter()
            .map(|(name, clock)| FrequencyDomain {
                id: FrequencyDomainId::new(format!("clk:{name}")),
                name: name.clone(),
                hz: clock.hz,
                source: FrequencySource::BoardProfile,
                confidence: clock.confidence.unwrap_or(Confidence::Medium),
            })
            .collect()
    }

    /// Selects the most specific override matching `class` and `mnemonic`.
    #[must_use]
    pub(crate) fn override_for(
        &self,
        class: InstructionClass,
        mnemonic: &str,
    ) -> Option<MatchedCost> {
        let mut best: Option<(&InstructionCostOverride, u8)> = None;
        for override_ in &self.instruction_costs {
            if !override_.matches(class, mnemonic) {
                continue;
            }
            let specificity = override_.specificity();
            if best.is_none_or(|(_, current)| specificity > current) {
                best = Some((override_, specificity));
            }
        }
        best.map(|(override_, _)| MatchedCost {
            cycles: override_.cost_range(),
        })
    }

    /// Extra fetch cycles for an instruction at `address`.
    #[must_use]
    pub(crate) fn fetch_wait_cycles(&self, address: u64, size: u8) -> u32 {
        self.memory
            .iter()
            .find(|region| region.executable && region.contains(address))
            .map_or(0, |region| region.fetch_cycles(size))
    }
}

fn validate_text(field: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(Error::Config(format!(
            "board profile {field} must not be empty"
        )));
    }
    if value != value.trim() {
        return Err(Error::Config(format!(
            "board profile {field} must not have leading or trailing whitespace"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(Error::Config(format!(
            "board profile {field} must not contain control characters"
        )));
    }
    Ok(())
}

fn valid_domain_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
}

fn valid_pipeline_resource_name(resource: &str) -> bool {
    !resource.is_empty()
        && resource.len() <= 64
        && !resource
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
}

fn arch_matches(profile: &str, model: &str) -> bool {
    let profile = profile.trim().to_ascii_lowercase().replace('_', "-");
    let model = model.trim().to_ascii_lowercase().replace('_', "-");
    if profile == model {
        return true;
    }
    match model.as_str() {
        "aarch64" => profile == "arm64",
        "riscv32" => profile == "rv32" || profile.starts_with("riscv32"),
        "riscv64" => profile == "rv64" || profile.starts_with("riscv64"),
        "x86-64" => profile.starts_with("x86-64"),
        _ => false,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(64);
    for byte in digest {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::{
        BOARD_PROFILE_SCHEMA_VERSION, BoardProfile, BranchPredictionState, HistorySource,
        PatternTableScope, SystemBlockingModel, UnknownInstructionPolicy,
    };

    const VALID: &str = r#"
schema_version = 1
id = "board:test"
name = "Test board"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 48_000_000
confidence = "high"

[[memory]]
name = "flash"
start = 0x2000_0000
size = 0x2000
kind = "flash"
executable = true
fetch_wait_states = 1
fetch_width_bytes = 4

[[instruction_costs]]
mnemonic = "ld"
cycles = { min = 2, max = 3 }
note = "board errata"
"#;

    #[test]
    fn parses_and_hashes_a_profile() {
        let profile = BoardProfile::parse_toml(VALID).expect("valid profile");
        assert_eq!(profile.id(), "board:test");
        assert_eq!(profile.core_clock_hz(), Some(48_000_000));
        assert_eq!(profile.confidence(), None);
        assert_eq!(profile.clock_count(), 1);
        assert_eq!(profile.memory_region_count(), 1);
        assert_eq!(profile.instruction_cost_override_count(), 1);
        assert!(profile.sha256().is_some_and(|hash| hash.len() == 64));
        assert_eq!(
            profile.frequency_domains()[0].source,
            cfgtime_schema::FrequencySource::BoardProfile
        );
        assert_eq!(profile.max_flash_wait_states(), Some(1));
    }

    #[test]
    fn loads_toml_and_json_from_files() {
        let directory =
            std::env::temp_dir().join(format!("cfgtime-board-profile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("temp directory");
        let toml_path = directory.join("profile.toml");
        std::fs::write(&toml_path, VALID).expect("write TOML profile");
        let toml = BoardProfile::load(&toml_path).expect("load TOML profile");
        assert_eq!(toml.source(), Some(toml_path.as_path()));
        assert_eq!(toml.sha256().map(str::len), Some(64));

        let json_path = directory.join("profile.json");
        std::fs::write(
            &json_path,
            r#"{"schema_version":1,"id":"board:file","arch":"riscv32","cpu":"riscv32"}"#,
        )
        .expect("write JSON profile");
        let json = BoardProfile::load(&json_path).expect("load JSON profile");
        assert_eq!(json.id(), "board:file");
        assert_eq!(json.source(), Some(json_path.as_path()));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn rejects_unknown_fields_and_duplicate_selectors() {
        let unknown = VALID.replace("id = \"board:test\"", "id = \"board:test\"\nbogus = 1");
        assert!(BoardProfile::parse_toml(&unknown).is_err());

        let duplicate = format!("{VALID}\n[[instruction_costs]]\nmnemonic = \"LD\"\ncycles = 3\n");
        assert!(BoardProfile::parse_toml(&duplicate).is_err());
    }

    #[test]
    fn rejects_overlapping_memory_and_bad_costs() {
        let overlap = VALID.replace(
            "size = 0x2000",
            "size = 0x2000\n\n[[memory]]\nname = \"alias\"\nstart = 0x2000_1000\nsize = 0x10",
        );
        assert!(BoardProfile::parse_toml(&overlap).is_err());

        let negative = VALID.replace(
            "cycles = { min = 2, max = 3 }",
            "cycles = { min = 3, max = 2 }",
        );
        assert!(BoardProfile::parse_toml(&negative).is_err());
    }

    #[test]
    fn validates_data_memory_timing() {
        let valid = VALID
            .replace("schema_version = 1", "schema_version = 2")
            .replace(
                "fetch_width_bytes = 4",
                "fetch_width_bytes = 4\ndata_width_bytes = 8\ndata_read_wait_states = 2\ndata_write_wait_states = 1",
            );
        let profile = BoardProfile::parse_toml(&valid).expect("valid data-memory profile");
        assert!(profile.data_memory_enabled());
        let region = &profile.data_memory_regions()[0];
        assert_eq!(region.data_width_bytes(), 8);
        assert_eq!(region.data_read_wait_states(), 2);
        assert_eq!(region.data_write_wait_states(), 1);

        let old_schema = valid.replace("schema_version = 2", "schema_version = 1");
        assert!(BoardProfile::parse_toml(&old_schema).is_err());
        let zero_width = valid.replace("data_width_bytes = 8", "data_width_bytes = 0");
        assert!(BoardProfile::parse_toml(&zero_width).is_err());
    }

    #[test]
    fn validates_multicore_profiles() {
        let valid = format!(
            r#"{}
[multicore]
cores = 4
core_id = 1
data_read_interference_cycles = 8
data_write_interference_cycles = 9
instruction_fetch_interference_cycles = 2
confidence = "low"
"#,
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid multicore profile");
        let multicore = profile.multicore().expect("multicore profile");
        assert_eq!(multicore.model(), "access-budget");
        assert_eq!(multicore.cores(), 4);
        assert_eq!(multicore.core_id(), 1);
        assert_eq!(multicore.data_read_interference_cycles(), 8);
        assert_eq!(multicore.data_write_interference_cycles(), 9);
        assert_eq!(multicore.instruction_fetch_interference_cycles(), 2);

        let old_schema = valid.replace("schema_version = 2", "schema_version = 1");
        assert!(BoardProfile::parse_toml(&old_schema).is_err());
        let one_core = valid.replace("cores = 4", "cores = 1");
        assert!(BoardProfile::parse_toml(&one_core).is_err());
        let bad_core = valid.replace("core_id = 1", "core_id = 4");
        assert!(BoardProfile::parse_toml(&bad_core).is_err());
        let bad_model = valid.replace("[multicore]", "[multicore]\nmodel = \"round-robin\"");
        assert!(BoardProfile::parse_toml(&bad_model).is_err());
    }

    #[test]
    fn defaults_identity_and_emits_safe_profile_template() {
        let minimal = BoardProfile::parse_toml(r#"cpu = "aarch64""#).expect("minimal profile");
        assert_eq!(minimal.schema_version(), BOARD_PROFILE_SCHEMA_VERSION);
        assert_eq!(minimal.id(), "board:default");
        assert_eq!(minimal.arch(), "aarch64");
        assert_eq!(minimal.cpu(), "aarch64");

        let template =
            BoardProfile::default_profile_template("riscv64-bounded").expect("profile template");
        for marker in [
            "# [clocks.core]",
            "# [[memory]]",
            "# [[instruction_costs]]",
            "# [pipeline]",
            "# [instruction_cache]",
            "# [data_cache]",
            "# [branch_prediction]",
            "# [multicore]",
            "# [wcet]",
        ] {
            assert!(template.contains(marker), "template lacks {marker}");
        }
        let parsed = BoardProfile::parse_toml(&template).expect("template must parse");
        assert_eq!(parsed.cpu(), "riscv64-bounded");
        assert_eq!(parsed.arch(), "riscv64");
        assert_eq!(parsed.id(), "board:riscv64-bounded");
        assert!(parsed.pipeline().is_none());
        assert!(parsed.instruction_cache().is_none());
        assert!(parsed.data_cache().is_none());
        assert!(parsed.branch_prediction().is_none());
        assert!(parsed.multicore().is_none());
        assert!(parsed.wcet().is_none());

        assert!(BoardProfile::default_profile_template("unknown-cpu").is_err());
        assert!(BoardProfile::default_profile_template("cortex-m4").is_err());
    }

    #[test]
    fn validates_system_activation_and_resource_profiles() {
        let valid = VALID.replace("schema_version = 1", "schema_version = 2")
            + r#"
[wcet]
default_loop_bound = 4

[system]

[[system.tasks]]
target = "sensor_task"
priority = 3
activations = 3
resources = { bus = 1 }

[[system.resources]]
name = "bus"
capacity = 4
"#;
        let profile = BoardProfile::parse_toml(&valid).expect("valid system profile");
        let system = profile.system().expect("system profile");
        assert_eq!(system.tasks().len(), 1);
        assert_eq!(system.tasks()[0].target(), "sensor_task");
        assert_eq!(system.tasks()[0].priority(), Some(3));
        assert_eq!(system.tasks()[0].activations(), Some(3));
        assert_eq!(system.tasks()[0].resources().get("bus"), Some(&1));
        assert_eq!(system.resources().len(), 1);
        assert_eq!(system.resources()[0].name(), "bus");
        assert_eq!(system.resources()[0].capacity(), 4);

        let with_links = valid.clone()
            + r#"
[[system.links]]
from = "app_main"
to = "sensor_task"
kind = "fork"
count = 2
"#;
        let profile = BoardProfile::parse_toml(&with_links).expect("valid fork link");
        let system = profile.system().expect("system profile");
        assert_eq!(system.links().len(), 1);
        assert_eq!(system.links()[0].from(), "app_main");
        assert_eq!(system.links()[0].to(), "sensor_task");
        assert_eq!(system.links()[0].kind().name(), "fork");
        assert_eq!(system.links()[0].count(), 2);
        let self_link = with_links.replace("to = \"sensor_task\"", "to = \"app_main\"");
        assert!(BoardProfile::parse_toml(&self_link).is_err());
        let zero_count = with_links.replace("count = 2", "count = 0");
        assert!(BoardProfile::parse_toml(&zero_count).is_err());
        let duplicate_link = format!(
            "{with_links}\n[[system.links]]\nfrom = \"app_main\"\nto = \"sensor_task\"\nkind = \"fork\"\n"
        );
        assert!(BoardProfile::parse_toml(&duplicate_link).is_err());
        let bad_kind = with_links.replace("kind = \"fork\"", "kind = \"barrier\"");
        assert!(BoardProfile::parse_toml(&bad_kind).is_err());

        let periodic = valid
            .replace(
                "[system]",
                "[system]\nhorizon_ns = 5_000_000\nslot_ns = 100_000",
            )
            .replace(
                "activations = 3",
                "period_ns = 1_000_000\nrelease_offset_ns = 0\nrelease_jitter_ns = 100\ndeadline_ns = 2_000_000",
            );
        let profile = BoardProfile::parse_toml(&periodic).expect("valid periodic profile");
        let system = profile.system().expect("system profile");
        assert_eq!(system.horizon_ns(), Some(5_000_000));
        assert_eq!(system.slot_ns(), Some(100_000));
        assert_eq!(system.tasks()[0].period_ns(), Some(1_000_000));
        assert_eq!(system.tasks()[0].deadline_ns(), Some(2_000_000));
        assert_eq!(system.tasks()[0].release_offset_ns(), Some(0));
        assert_eq!(system.tasks()[0].release_jitter_ns(), Some(100));
        assert_eq!(system.tasks()[0].activations(), None);
        let no_horizon = periodic.replace("horizon_ns = 5_000_000\n", "");
        assert!(BoardProfile::parse_toml(&no_horizon).is_err());
        let zero_period = periodic.replace("period_ns = 1_000_000", "period_ns = 0");
        assert!(BoardProfile::parse_toml(&zero_period).is_err());
        let zero_horizon = periodic.replace("horizon_ns = 5_000_000", "horizon_ns = 0");
        assert!(BoardProfile::parse_toml(&zero_horizon).is_err());
        let zero_slot = periodic.replace("slot_ns = 100_000", "slot_ns = 0");
        assert!(BoardProfile::parse_toml(&zero_slot).is_err());
        let slot_without_horizon = periodic.replace("horizon_ns = 5_000_000\n", "");
        assert!(BoardProfile::parse_toml(&slot_without_horizon).is_err());
        let zero_deadline = periodic.replace("deadline_ns = 2_000_000", "deadline_ns = 0");
        assert!(BoardProfile::parse_toml(&zero_deadline).is_err());
        let offset_without_period = valid.replace("activations = 3", "release_offset_ns = 10");
        assert!(BoardProfile::parse_toml(&offset_without_period).is_err());

        let no_wcet = valid.replace("[wcet]\ndefault_loop_bound = 4\n", "");
        assert!(BoardProfile::parse_toml(&no_wcet).is_err());
        let duplicate_resource = valid.replace(
            "[[system.resources]]\nname = \"bus\"",
            "[[system.resources]]\nname = \"bus\"\ncapacity = 2\n\n[[system.resources]]\nname = \"bus\"",
        );
        assert!(BoardProfile::parse_toml(&duplicate_resource).is_err());
        let unknown_resource = valid.replace("resources = { bus = 1 }", "resources = { dma = 1 }");
        assert!(BoardProfile::parse_toml(&unknown_resource).is_err());
        let zero_activation = valid.replace("activations = 3", "activations = 0");
        assert!(BoardProfile::parse_toml(&zero_activation).is_err());
        let too_many_units = valid.replace("resources = { bus = 1 }", "resources = { bus = 5 }");
        assert!(BoardProfile::parse_toml(&too_many_units).is_err());
        let duplicate_target = valid.replace(
            "[[system.resources]]",
            "[[system.tasks]]\ntarget = \"sensor_task\"\nactivations = 2\n\n[[system.resources]]",
        );
        assert!(BoardProfile::parse_toml(&duplicate_target).is_err());
    }

    #[test]
    fn validates_system_lock_and_blocking_profiles() {
        let valid = VALID.replace("schema_version = 1", "schema_version = 2")
            + r#"
[wcet]
default_loop_bound = 4

[system]
blocking_model = "priority-ceiling"

[[system.locks]]
name = "uart"

[[system.tasks]]
target = "sensor_task"
priority = 3
locks = { uart = 500 }
"#;
        let profile = BoardProfile::parse_toml(&valid).expect("valid blocking profile");
        let system = profile.system().expect("system profile");
        assert_eq!(system.tasks()[0].locks().get("uart"), Some(&500));
        assert_eq!(system.locks().len(), 1);
        assert_eq!(system.locks()[0].name(), "uart");
        assert_eq!(
            system.blocking_model().map(SystemBlockingModel::name),
            Some("priority-ceiling")
        );

        let locks_without_model = valid.replace("blocking_model = \"priority-ceiling\"\n", "");
        assert!(BoardProfile::parse_toml(&locks_without_model).is_err());
        let undeclared_lock = valid.replace("locks = { uart = 500 }", "locks = { spi = 500 }");
        assert!(BoardProfile::parse_toml(&undeclared_lock).is_err());
        let zero_hold = valid.replace("uart = 500", "uart = 0");
        assert!(BoardProfile::parse_toml(&zero_hold).is_err());
        let duplicate_lock = valid.replace(
            "[[system.locks]]\nname = \"uart\"",
            "[[system.locks]]\nname = \"uart\"\n\n[[system.locks]]\nname = \"uart\"",
        );
        assert!(BoardProfile::parse_toml(&duplicate_lock).is_err());
        let unsupported_protocol = valid.replace("priority-ceiling", "priority-inheritance");
        assert!(BoardProfile::parse_toml(&unsupported_protocol).is_err());
    }

    #[test]
    fn parses_json_profiles() {
        let profile = BoardProfile::parse_json(
            r#"{
                "schema_version": 1,
                "id": "board:json",
                "arch": "rv32",
                "cpu": "riscv32-bounded",
                "clocks": {"core": {"hz": 1000000, "confidence": "high"}},
                "instruction_costs": [{"mnemonic": "lw", "cycles": 2}]
            }"#,
        )
        .expect("valid JSON profile");
        assert_eq!(profile.id(), "board:json");
        assert_eq!(profile.core_clock_hz(), Some(1_000_000));
        assert_eq!(profile.instruction_cost_override_count(), 1);
        assert!(profile.sha256().is_some());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn validates_pipeline_profiles() {
        let valid = VALID.replace("schema_version = 1", "schema_version = 2")
            + r#"
[pipeline]
issue_width = 1
branch_penalty = { min = 1, max = 3 }

[pipeline.resources]
alu = 2
load_store = 1

[pipeline.register_file]
read_ports = 4
write_ports = 2

[pipeline.forwarding]
default_latency = 2

[pipeline.store_forwarding]
latency = 1
entries = 4

[[pipeline.instructions]]
class = "load"
resources = ["load_store"]
latency = 2
forwarding_latency = 1
occupancy = 1
"#;
        let profile = BoardProfile::parse_toml(&valid).expect("valid pipeline profile");
        let pipeline = profile.pipeline().expect("pipeline");
        assert_eq!(pipeline.issue_width(), 1);
        assert_eq!(pipeline.resource_units("alu"), 2);
        assert_eq!(pipeline.resource_units("load_store"), 1);
        assert_eq!(pipeline.resource_units("branch"), 1);
        assert_eq!(pipeline.resource_summary(), "alu=2,load_store=1");
        let register_file = pipeline.register_file().expect("register file");
        assert_eq!(register_file.read_ports(), 4);
        assert_eq!(register_file.write_ports(), 2);
        let forwarding = pipeline.forwarding().expect("forwarding");
        assert_eq!(forwarding.default_latency(), Some(2));
        assert_eq!(pipeline.forwarding_override_count(), 1);
        let store_forwarding = pipeline.store_forwarding().expect("store forwarding");
        assert_eq!(store_forwarding.latency(), 1);
        assert_eq!(store_forwarding.entries(), 4);

        let legacy = valid.replace("schema_version = 2", "schema_version = 1");
        assert!(BoardProfile::parse_toml(&legacy).is_err());

        for (cpu, arch) in [
            ("aarch64-bounded", "aarch64"),
            ("riscv32-bounded", "riscv32"),
            ("riscv64-bounded", "riscv64"),
            ("aarch64-generic", "aarch64"),
            ("riscv64-generic", "riscv64"),
        ] {
            let targeted = valid
                .replace("arch = \"riscv64\"", &format!("arch = \"{arch}\""))
                .replace("cpu = \"riscv64-bounded\"", &format!("cpu = \"{cpu}\""));
            let profile = BoardProfile::parse_toml(&targeted)
                .unwrap_or_else(|error| panic!("{cpu} pipeline rejected: {error}"));
            assert!(profile.pipeline().is_some(), "{cpu}");
        }

        let x86 = valid
            .replace("arch = \"riscv64\"", "arch = \"x86-64\"")
            .replace("cpu = \"riscv64-bounded\"", "cpu = \"x86-64\"");
        assert!(BoardProfile::parse_toml(&x86).is_err());

        let multi_issue = valid.replace("issue_width = 1", "issue_width = 2");
        let profile = BoardProfile::parse_toml(&multi_issue).expect("multi-issue profile");
        assert_eq!(profile.pipeline().expect("pipeline").issue_width(), 2);

        let zero_width = valid.replace("issue_width = 1", "issue_width = 0");
        assert!(BoardProfile::parse_toml(&zero_width).is_err());

        let too_wide = valid.replace("issue_width = 1", "issue_width = 9");
        assert!(BoardProfile::parse_toml(&too_wide).is_err());

        let zero_units = valid.replace("alu = 2", "alu = 0");
        assert!(BoardProfile::parse_toml(&zero_units).is_err());

        let too_many_units = valid.replace("alu = 2", "alu = 65");
        assert!(BoardProfile::parse_toml(&too_many_units).is_err());

        let bad_resource_name = valid.replace("alu = 2", "\"bad name\" = 2");
        assert!(BoardProfile::parse_toml(&bad_resource_name).is_err());

        for (field, current, value) in [
            ("read_ports", 4, 0),
            ("write_ports", 2, 0),
            ("read_ports", 4, 65),
            ("write_ports", 2, 65),
        ] {
            let invalid = valid.replace(
                &format!("{field} = {current}"),
                &format!("{field} = {value}"),
            );
            assert!(
                BoardProfile::parse_toml(&invalid).is_err(),
                "{field} = {value}"
            );
        }

        let missing_write_ports = valid.replace("write_ports = 2\n", "");
        assert!(BoardProfile::parse_toml(&missing_write_ports).is_err());

        let zero_forwarding_default = valid.replace("default_latency = 2", "default_latency = 0");
        assert!(BoardProfile::parse_toml(&zero_forwarding_default).is_err());

        let zero_forwarding_latency =
            valid.replace("forwarding_latency = 1", "forwarding_latency = 0");
        assert!(BoardProfile::parse_toml(&zero_forwarding_latency).is_err());

        let excessive_forwarding_latency =
            valid.replace("forwarding_latency = 1", "forwarding_latency = 3");
        assert!(BoardProfile::parse_toml(&excessive_forwarding_latency).is_err());

        let forwarding_without_section =
            valid.replace("[pipeline.forwarding]\ndefault_latency = 2\n\n", "");
        assert!(BoardProfile::parse_toml(&forwarding_without_section).is_err());

        let empty_forwarding = valid.replace(
            "[pipeline.forwarding]\ndefault_latency = 2",
            "[pipeline.forwarding]",
        );
        let profile =
            BoardProfile::parse_toml(&empty_forwarding).expect("empty forwarding section");
        assert_eq!(
            profile
                .pipeline()
                .expect("pipeline")
                .forwarding()
                .expect("forwarding")
                .default_latency(),
            None
        );

        for (old, new, label) in [
            (
                "[pipeline.store_forwarding]\nlatency = 1",
                "[pipeline.store_forwarding]\nlatency = 0",
                "latency = 0",
            ),
            ("entries = 4", "entries = 0", "entries = 0"),
            (
                "[pipeline.store_forwarding]\nlatency = 1",
                "[pipeline.store_forwarding]\nlatency = 65",
                "latency = 65",
            ),
            ("entries = 4", "entries = 65", "entries = 65"),
        ] {
            let invalid = valid.replace(old, new);
            assert!(
                BoardProfile::parse_toml(&invalid).is_err(),
                "store_forwarding {label}"
            );
        }

        let missing_store_entries = valid.replace("entries = 4\n", "");
        assert!(BoardProfile::parse_toml(&missing_store_entries).is_err());

        let missing_store_latency = valid.replace(
            "[pipeline.store_forwarding]\nlatency = 1\n",
            "[pipeline.store_forwarding]\n",
        );
        assert!(BoardProfile::parse_toml(&missing_store_latency).is_err());

        let no_resources = valid.replace("resources = [\"load_store\"]", "resources = []");
        assert!(BoardProfile::parse_toml(&no_resources).is_err());
    }

    #[test]
    fn validates_instruction_cache_profiles() {
        let valid = format!(
            "{}\n[instruction_cache]\nsize = 4096\nline_bytes = 32\nways = 4\nmiss_penalty = 10\n",
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid cache profile");
        let cache = profile.instruction_cache().expect("cache profile");
        assert_eq!(cache.sets(), 32);
        assert!(
            BoardProfile::parse_toml(&valid.replace("schema_version = 2", "schema_version = 1"))
                .is_err()
        );
        assert_eq!(cache.replacement_name(), "lru");
        assert!(cache.invalidate_on_call());

        let bad_size = valid.replace("size = 4096", "size = 4097");
        assert!(BoardProfile::parse_toml(&bad_size).is_err());
        let zero_ways = valid.replace("ways = 4", "ways = 0");
        assert!(BoardProfile::parse_toml(&zero_ways).is_err());
        let zero_penalty = valid.replace("miss_penalty = 10", "miss_penalty = 0");
        assert!(BoardProfile::parse_toml(&zero_penalty).is_err());
    }

    #[test]
    fn validates_branch_target_buffer_profiles() {
        let valid = format!(
            "{}\n[branch_target_buffer]\nentries = 64\nways = 2\nmiss_penalty = 2\nmax_states = 32\n",
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid BTB profile");
        let btb = profile.branch_target_buffer().expect("BTB profile");
        assert_eq!(btb.entries(), 64);
        assert_eq!(btb.ways(), 2);
        assert_eq!(btb.sets(), 32);
        assert_eq!(btb.miss_penalty(), 2);
        assert_eq!(btb.max_states(), 32);
        assert!(
            BoardProfile::parse_toml(&valid.replace("schema_version = 2", "schema_version = 1"))
                .is_err()
        );
        for bad in [
            valid.replace("entries = 64", "entries = 0"),
            valid.replace("ways = 2", "ways = 0"),
            valid.replace("entries = 64", "entries = 65"),
            valid.replace("miss_penalty = 2", "miss_penalty = 0"),
            valid.replace("max_states = 32", "max_states = 0"),
        ] {
            assert!(BoardProfile::parse_toml(&bad).is_err());
        }
    }

    #[test]
    fn validates_return_address_stack_profiles() {
        let valid = format!(
            "{}\n[return_address_stack]\nentries = 8\nmiss_penalty = 2\nmax_states = 32\n",
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid RAS profile");
        let ras = profile.return_address_stack().expect("RAS profile");
        assert_eq!(ras.entries(), 8);
        assert_eq!(ras.miss_penalty(), 2);
        assert_eq!(ras.max_states(), 32);
        assert!(
            BoardProfile::parse_toml(&valid.replace("schema_version = 2", "schema_version = 1"))
                .is_err()
        );
        for bad in [
            valid.replace("entries = 8", "entries = 0"),
            valid.replace("miss_penalty = 2", "miss_penalty = 0"),
            valid.replace("max_states = 32", "max_states = 0"),
        ] {
            assert!(BoardProfile::parse_toml(&bad).is_err());
        }
    }

    #[test]
    fn validates_data_cache_profiles() {
        let valid = format!(
            "{}\n[data_cache]\nsize = 8192\nline_bytes = 32\nways = 4\nmiss_penalty = 12\nwrite_allocate = false\n",
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid data-cache profile");
        let cache = profile.data_cache().expect("data-cache profile");
        assert_eq!(cache.sets(), 64);
        assert!(!cache.write_allocate());
        assert!(cache.invalidate_on_call());
        assert!(
            BoardProfile::parse_toml(&valid.replace("schema_version = 2", "schema_version = 1"))
                .is_err()
        );

        let bad_size = valid.replace("size = 8192", "size = 8193");
        assert!(BoardProfile::parse_toml(&bad_size).is_err());
        let zero_ways = valid.replace("ways = 4", "ways = 0");
        assert!(BoardProfile::parse_toml(&zero_ways).is_err());
        let zero_penalty = valid.replace("miss_penalty = 12", "miss_penalty = 0");
        assert!(BoardProfile::parse_toml(&zero_penalty).is_err());
    }

    #[test]
    fn validates_plru_fifo_policies_and_private_tcm_regions() {
        let base = VALID.replace("schema_version = 1", "schema_version = 2");
        let plru = format!(
            "{base}\n[instruction_cache]\nsize = 4096\nline_bytes = 32\nways = 4\nreplacement = \"plru\"\nmiss_penalty = 10\n"
        );
        let profile = BoardProfile::parse_toml(&plru).expect("valid PLRU profile");
        let ic = profile.instruction_cache().expect("icache");
        assert_eq!(ic.replacement_name(), "plru");
        assert_eq!(ic.analysis_mode(), super::CacheAnalysisMode::Abstract);

        let non_pow2_plru = plru
            .replace("ways = 4", "ways = 3")
            .replace("size = 4096", "size = 3072");
        assert!(BoardProfile::parse_toml(&non_pow2_plru).is_err());

        let concrete_plru = format!("{plru}analysis = \"concrete\"\n");
        assert!(BoardProfile::parse_toml(&concrete_plru).is_err());

        let fifo = format!(
            "{base}\n[data_cache]\nsize = 4096\nline_bytes = 32\nways = 3\nreplacement = \"fifo\"\nmiss_penalty = 8\n"
        );
        assert!(BoardProfile::parse_toml(&format!("{fifo}size = 3072\n")).is_err());
        let valid_fifo = format!(
            "{base}\n[data_cache]\nsize = 3072\nline_bytes = 32\nways = 3\nreplacement = \"fifo\"\nmiss_penalty = 8\n"
        );
        let fifo_prof = BoardProfile::parse_toml(&valid_fifo).expect("valid FIFO profile");
        let dc = fifo_prof.data_cache().expect("dcache");
        assert_eq!(dc.replacement_name(), "fifo");
        assert_eq!(dc.analysis_mode(), super::CacheAnalysisMode::Abstract);

        let concrete_fifo = format!("{valid_fifo}analysis = \"concrete\"\n");
        assert!(BoardProfile::parse_toml(&concrete_fifo).is_err());

        let tcm_toml = format!(
            "{base}\n[[memory]]\nname = \"dtcm\"\nstart = 0x40000000\nsize = 0x4000\nkind = \"tcm\"\n[[memory]]\nname = \"priv_sram\"\nstart = 0x40010000\nsize = 0x4000\nkind = \"ram\"\nprivate = true\n"
        );
        let tcm_prof = BoardProfile::parse_toml(&tcm_toml).expect("valid TCM profile");
        let regions = tcm_prof.data_memory_regions();
        let dtcm = regions.iter().find(|r| r.name() == "dtcm").expect("dtcm");
        let priv_sram = regions
            .iter()
            .find(|r| r.name() == "priv_sram")
            .expect("priv_sram");
        assert!(dtcm.is_private());
        assert!(!dtcm.is_cacheable());
        assert!(priv_sram.is_private());
        assert!(priv_sram.is_cacheable());
        assert!(super::is_address_private(regions, 0x4000_0000, 4));
        assert!(!super::is_address_private(regions, 0x4000_3ffe, 4));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn validates_branch_prediction_profiles() {
        let valid = format!(
            r#"{}
[branch_prediction]
model = "bimodal"
mispredict_penalty = 3
initial_state = "weakly-taken"
max_states = 32
"#,
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid branch-prediction profile");
        let prediction = profile
            .branch_prediction()
            .expect("branch-prediction profile");
        assert_eq!(prediction.model_name(), "bimodal");
        assert_eq!(prediction.initial_state_name(), "weakly-taken");
        assert_eq!(prediction.initial_counter(), 2);
        assert_eq!(prediction.max_states(), 32);
        assert!(
            BoardProfile::parse_toml(&valid.replace("schema_version = 2", "schema_version = 1"))
                .is_err()
        );

        let zero_penalty = valid.replace("mispredict_penalty = 3", "mispredict_penalty = 0");
        assert!(BoardProfile::parse_toml(&zero_penalty).is_err());
        let zero_states = valid.replace("max_states = 32", "max_states = 0");
        assert!(BoardProfile::parse_toml(&zero_states).is_err());
        let bad_model = valid.replace("model = \"bimodal\"", "model = \"unknown\"");
        assert!(BoardProfile::parse_toml(&bad_model).is_err());

        let global = format!(
            "{}\nhistory_bits = 4\ninitial_history = 5\n",
            valid.replace("model = \"bimodal\"", "model = \"global-history\"")
        );
        let profile = BoardProfile::parse_toml(&global).expect("valid global-history profile");
        let prediction = profile.branch_prediction().expect("global-history profile");
        assert_eq!(prediction.model_name(), "global-history");
        assert_eq!(prediction.history_bits(), Some(4));
        assert_eq!(prediction.initial_history(), Some(5));

        let gshare = global.replace("model = \"global-history\"", "model = \"gshare\"");
        let profile = BoardProfile::parse_toml(&gshare).expect("valid gshare profile");
        assert_eq!(
            profile
                .branch_prediction()
                .expect("gshare profile")
                .model_name(),
            "gshare"
        );
        let local = global.replace("model = \"global-history\"", "model = \"local-history\"");
        let profile = BoardProfile::parse_toml(&local).expect("valid local-history profile");
        assert_eq!(
            profile
                .branch_prediction()
                .expect("local-history profile")
                .model_name(),
            "local-history"
        );

        assert!(BoardProfile::parse_toml(&global.replace("history_bits = 4\n", "")).is_err());
        assert!(
            BoardProfile::parse_toml(&global.replace("history_bits = 4", "history_bits = 0"))
                .is_err()
        );
        assert!(
            BoardProfile::parse_toml(
                &global.replace("initial_history = 5", "initial_history = 16")
            )
            .is_err()
        );
        assert!(BoardProfile::parse_toml(&format!("{valid}\nhistory_bits = 4\n")).is_err());

        let two_level = format!(
            "{}\nhistory_bits = 4\ninitial_history = 1\nlevel1_history = \"local\"\nlevel2_table = \"global\"\n",
            valid.replace("model = \"bimodal\"", "model = \"two-level\"")
        );
        let profile = BoardProfile::parse_toml(&two_level).expect("valid two-level profile");
        let prediction = profile.branch_prediction().expect("two-level profile");
        assert_eq!(prediction.model_name(), "two-level");
        assert_eq!(prediction.level1_history(), Some(HistorySource::Local));
        assert_eq!(prediction.level2_table(), Some(PatternTableScope::Global));

        let gas = two_level
            .replace("level1_history = \"local\"", "level1_history = \"global\"")
            .replace(
                "level2_table = \"global\"",
                "level2_table = \"per-address\"",
            );
        let profile = BoardProfile::parse_toml(&gas).expect("valid GAs profile");
        assert_eq!(
            profile
                .branch_prediction()
                .expect("GAs profile")
                .level2_table(),
            Some(PatternTableScope::PerAddress)
        );

        assert!(
            BoardProfile::parse_toml(&two_level.replace("level1_history = \"local\"\n", ""))
                .is_err()
        );
        assert!(
            BoardProfile::parse_toml(
                &two_level.replace("level2_table = \"global\"", "level2_table = \"unknown\"")
            )
            .is_err()
        );
        assert!(
            BoardProfile::parse_toml(&format!("{valid}\nlevel1_history = \"global\"\n")).is_err()
        );

        let tournament = format!(
            "{}\nhistory_bits = 4\ninitial_history = 0\nchoice_initial_state = \"weakly-taken\"\n",
            valid.replace("model = \"bimodal\"", "model = \"tournament\"")
        );
        let profile = BoardProfile::parse_toml(&tournament).expect("valid tournament profile");
        let prediction = profile.branch_prediction().expect("tournament profile");
        assert_eq!(prediction.model_name(), "tournament");
        assert_eq!(
            prediction.choice_initial_state(),
            Some(BranchPredictionState::WeaklyTaken)
        );
        assert!(
            BoardProfile::parse_toml(&format!(
                "{valid}\nchoice_initial_state = \"weakly-taken\"\n"
            ))
            .is_err()
        );
    }

    #[test]
    fn validates_wcet_profiles() {
        let valid = format!(
            r"{}
[wcet]
default_loop_bound = 4
bound_nonterminating_loops = true
max_states = 1024

[[wcet.loop_bounds]]
header = 0x800_0100
bound = 12
",
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid WCET profile");
        let wcet = profile.wcet().expect("WCET profile");
        assert_eq!(wcet.default_loop_bound(), Some(4));
        assert_eq!(wcet.max_states(), 1024);
        assert!(wcet.auto_loop_bounds());
        assert!(wcet.bound_nonterminating_loops());
        let disabled = BoardProfile::parse_toml(&valid.replace(
            "[wcet]\ndefault_loop_bound = 4",
            "[wcet]\nauto_loop_bounds = false\ndefault_loop_bound = 4",
        ))
        .expect("valid profile with inference disabled");
        assert!(!disabled.wcet().expect("WCET profile").auto_loop_bounds());
        assert_eq!(
            wcet.loop_bounds().collect::<Vec<_>>(),
            vec![(0x800_0100, 12)]
        );
        assert_eq!(wcet.loop_bound_count(), 1);
        assert!(
            BoardProfile::parse_toml(&valid.replace("schema_version = 2", "schema_version = 1"))
                .is_err()
        );
        assert!(
            BoardProfile::parse_toml(
                &valid.replace("default_loop_bound = 4", "default_loop_bound = 0")
            )
            .is_err()
        );
        assert!(BoardProfile::parse_toml(&valid.replace("bound = 12", "bound = 0")).is_err());
        assert!(
            BoardProfile::parse_toml(&valid.replace("max_states = 1024", "max_states = 0"))
                .is_err()
        );
        let duplicate = format!("{valid}\n[[wcet.loop_bounds]]\nheader = 0x8000100\nbound = 2\n");
        assert!(BoardProfile::parse_toml(&duplicate).is_err());
    }

    #[test]
    fn rejects_arch_cpu_mismatch() {
        let profile = VALID.replace("arch = \"riscv64\"", "arch = \"riscv32\"");
        assert!(BoardProfile::parse_toml(&profile).is_err());
    }

    #[test]
    fn unknown_instruction_policy_defaults_to_warn() {
        let profile = BoardProfile::parse_toml(VALID).expect("valid profile");
        assert_eq!(
            profile.unknown_instruction_policy(),
            UnknownInstructionPolicy::Warn
        );
        let ignored = VALID.replace(
            "cpu = \"riscv64-bounded\"",
            "cpu = \"riscv64-bounded\"\nunknown_instructions = \"ignore\"",
        );
        let profile = BoardProfile::parse_toml(&ignored).expect("valid profile");
        assert_eq!(
            profile.unknown_instruction_policy(),
            UnknownInstructionPolicy::Ignore
        );
        assert_eq!(profile.confidence(), None);
    }

    #[test]
    fn pma_cacheable_and_mmio_region_attributes() {
        let valid = format!(
            r#"{}
[[memory]]
name = "sram"
start = 0x30000000
size = 0x10000
kind = "ram"

[[memory]]
name = "nocache_ram"
start = 0x30010000
size = 0x1000
kind = "ram"
cacheable = false

[[memory]]
name = "uart_periph"
start = 0x40000000
size = 0x1000
kind = "peripheral"

[[memory]]
name = "timer_mmio"
start = 0x40001000
size = 0x1000
kind = "other"
mmio = true
"#,
            VALID.replace("schema_version = 1", "schema_version = 2")
        );
        let profile = BoardProfile::parse_toml(&valid).expect("valid PMA profile");
        assert!(profile.is_data_address_cacheable(0x2000_0000, 4));
        assert!(profile.is_data_address_cacheable(0x3000_0000, 4));
        assert!(!profile.is_data_address_cacheable(0x3001_0000, 4));
        assert!(!profile.is_data_address_cacheable(0x4000_0000, 4));
        assert!(!profile.is_data_address_cacheable(0x4000_1000, 4));
        // Unmapped address defaults to cacheable for backward compatibility.
        assert!(profile.is_data_address_cacheable(0x5000_0000, 4));
        // Overlapping a non-cacheable byte returns false.
        assert!(!profile.is_data_address_cacheable(0x3000_fffc, 8));

        let invalid = format!(
            "{valid}\n[[memory]]\nname = \"bad_mmio\"\nstart = 0x40002000\nsize = 0x1000\nmmio = true\ncacheable = true\n"
        );
        let err = BoardProfile::parse_toml(&invalid)
            .expect_err("mmio = true + cacheable = true should fail");
        assert!(
            err.to_string()
                .contains("cannot set both mmio = true and cacheable = true")
        );
    }
}
