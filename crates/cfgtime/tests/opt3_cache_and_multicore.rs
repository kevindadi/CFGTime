//! Multi-ISA integration tests for Optimization #3:
//! 1. Abstract Must/May/`FirstMiss` cache analysis for `lru`, tree-`plru`, and
//!    `fifo` replacement policies wired into IPET persistence + conflict constraints.
//! 2. Multicore shared-bus arbitration filtering proven L1 `AlwaysHit` fetches/reads
//!    and core-private TCM (`kind = "tcm"`) instruction/data accesses.

mod support;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgCacheLineClass, CfgWcetStatus};
use cfgtime::loader;
use support::TargetTriple;

fn cache_policy_profile(
    target: TargetTriple,
    replacement: &str,
    abstract_mode: bool,
    max_states: usize,
) -> BoardProfile {
    let (arch, cpu, flash_start, ram_start) = match target {
        TargetTriple::Riscv64 => ("riscv64", "riscv64-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Riscv32 => ("riscv32", "riscv32-bounded", "0x20000000", "0x80000000"),
        TargetTriple::Aarch64 => ("aarch64", "aarch64-bounded", "0x00100000", "0x20000000"),
        TargetTriple::X86_64 => ("x86-64", "x86-64", "0x00400000", "0x00800000"),
    };
    let mode_line = if abstract_mode {
        "analysis = \"abstract\"\n"
    } else {
        "analysis = \"concrete\"\n"
    };
    let toml = format!(
        r#"
schema_version = 2
id = "board:{arch}-opt3-{replacement}-{abstract_mode}"
name = "{arch} Opt3 {replacement} profile"
arch = "{arch}"
cpu = "{cpu}"

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "flash"
start = {flash_start}
size = 0x00080000
kind = "flash"
executable = true
fetch_wait_states = 1

[[memory]]
name = "sram"
start = {ram_start}
size = 0x00020000
kind = "ram"
executable = false
data_width_bytes = 8
data_read_wait_states = 1
data_write_wait_states = 1

[instruction_cache]
size = 4096
line_bytes = 32
ways = 4
replacement = "{replacement}"
miss_penalty = 12
invalidate_on_call = true
max_states = {max_states}
{mode_line}
[data_cache]
size = 4096
line_bytes = 32
ways = 4
replacement = "{replacement}"
miss_penalty = 12
invalidate_on_call = true
max_states = {max_states}
{mode_line}
[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#
    );
    BoardProfile::parse_toml(&toml).expect("valid opt3 cache profile")
}

fn startup_tail_asm(target: TargetTriple) -> &'static str {
    match target {
        TargetTriple::Riscv64 => {
            r#"
core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    j main",
);
"#
        }
        TargetTriple::Aarch64 => {
            r#"
core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    adrp x0, _stack_top",
    "    add  x0, x0, :lo12:_stack_top",
    "    mov  sp, x0",
    "    b main",
);
"#
        }
        TargetTriple::Riscv32 | TargetTriple::X86_64 => unreachable!(),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn abstract_first_miss_persistence_tightens_ipet_loop_wcet_across_lru_plru_and_fifo() {
    let rv_source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn helper_step(v: u64) -> u64 {{
    v.wrapping_mul(5).wrapping_add(11)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {{
    let mut acc = 0_u64;
    let mut scratch = [black_box(3_u64), black_box(7_u64)];
    let mut i = 0_u64;
    while i < 16 {{
        let next = if (black_box(i) & 1) == 0 {{
            helper_step(scratch[0].wrapping_add(i))
        }} else {{
            scratch[1].wrapping_add(i)
        }};
        scratch[0] = scratch[1];
        scratch[1] = next;
        acc = acc.wrapping_add(next);
        i += 1;
    }}
    black_box(acc)
}}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        startup_tail_asm(TargetTriple::Riscv64)
    );

    let rv_dir = support::temp_dir("opt3-rv64-first-miss");
    let rv_elf = support::compile_no_std_elf(
        &rv_dir,
        "rv64_first_miss",
        TargetTriple::Riscv64,
        &rv_source,
        "1",
        true,
        &[],
    );
    let rv_image = loader::load(&rv_elf).expect("load RV64 ELF");

    let concrete_fallback = analyze_with_cfg(
        &rv_image,
        &AnalysisOptions {
            board_profile: Some(cache_policy_profile(TargetTriple::Riscv64, "lru", false, 1)),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("concrete fallback analysis succeeds");
    let concrete_main_wcet = concrete_fallback
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "main")
        .and_then(|f| f.wcet.as_ref()?.cycles)
        .expect("concrete main WCET");

    let mut wcet_by_policy = std::collections::BTreeMap::new();
    for replacement in ["lru", "plru", "fifo"] {
        let out = analyze_with_cfg(
            &rv_image,
            &AnalysisOptions {
                board_profile: Some(cache_policy_profile(
                    TargetTriple::Riscv64,
                    replacement,
                    true,
                    1,
                )),
                path_analysis: PathAnalysis::Ipet,
                require_safe: true,
                ..AnalysisOptions::default()
            },
        )
        .unwrap_or_else(|e| {
            panic!("abstract {replacement} analysis must pass --require-safe: {e}")
        });

        let ic = out.cfg.cache.as_ref().expect("icache metadata");
        let dc = out.cfg.data_cache.as_ref().expect("dcache metadata");
        assert_eq!(ic.model, format!("instruction-{replacement}-abstract"));
        assert_eq!(dc.model, format!("data-{replacement}-abstract"));
        assert_eq!(ic.functions_fallback, 0);
        assert_eq!(dc.functions_fallback, 0);
        assert!(
            ic.persistence.loops_persistent > 0,
            "expected persistent loop lines under {replacement}, got ic={:?}, dc={:?}",
            ic.persistence,
            dc.persistence
        );

        let main_fn = out
            .cfg
            .functions
            .iter()
            .find(|f| f.primary_name == "main")
            .expect("main function");
        let saw_first_miss = main_fn.cfg.graph.node_weights().any(|blk| {
            blk.cache.as_ref().is_some_and(|c| {
                c.lines
                    .iter()
                    .any(|line| line.classification == CfgCacheLineClass::FirstMiss)
            }) || blk.data_cache.as_ref().is_some_and(|c| {
                c.lines
                    .iter()
                    .any(|line| line.classification == CfgCacheLineClass::FirstMiss)
            })
        });
        assert!(
            saw_first_miss,
            "expected at least one CfgCacheLineClass::FirstMiss classification under {replacement}"
        );

        let main_wcet = main_fn.wcet.as_ref().expect("main wcet");
        assert_eq!(main_wcet.status, CfgWcetStatus::Bounded);
        let cycles = main_wcet.cycles.expect("main WCET cycles");
        assert!(
            cycles < concrete_main_wcet,
            "{replacement} abstract FirstMiss WCET ({cycles}) must improve on concrete max_states=1 fallback ({concrete_main_wcet})"
        );
        wcet_by_policy.insert(replacement, cycles);
    }
    assert!(
        wcet_by_policy["plru"] >= wcet_by_policy["lru"],
        "sound 4-way PLRU bound ({}) cannot undercut 4-way LRU ({})",
        wcet_by_policy["plru"],
        wcet_by_policy["lru"]
    );
    let _ = std::fs::remove_dir_all(&rv_dir);

    // Also verify AArch64 abstract PLRU + FirstMiss end-to-end.
    let aa_dir = support::temp_dir("opt3-aarch64-plru");
    let aa_source = rv_source.replace(
        startup_tail_asm(TargetTriple::Riscv64),
        startup_tail_asm(TargetTriple::Aarch64),
    );
    let aa_elf = support::compile_no_std_elf(
        &aa_dir,
        "aarch64_plru",
        TargetTriple::Aarch64,
        &aa_source,
        "1",
        true,
        &[],
    );
    let aa_image = loader::load(&aa_elf).expect("load AArch64 ELF");
    let aa_out = analyze_with_cfg(
        &aa_image,
        &AnalysisOptions {
            board_profile: Some(cache_policy_profile(TargetTriple::Aarch64, "plru", true, 1)),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("AArch64 abstract PLRU analysis passes --require-safe");
    let aa_ic = aa_out.cfg.cache.as_ref().expect("AArch64 icache");
    assert_eq!(aa_ic.model, "instruction-plru-abstract");
    assert_eq!(aa_ic.functions_fallback, 0);
    let aa_main = aa_out
        .cfg
        .functions
        .iter()
        .find(|f| f.primary_name == "main")
        .and_then(|f| f.wcet.as_ref())
        .expect("AArch64 main WCET");
    assert_eq!(aa_main.status, CfgWcetStatus::Bounded);
    let _ = std::fs::remove_dir_all(&aa_dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn multicore_filters_private_tcm_and_l1_always_hit_from_bus_arbitration() {
    let dir = support::temp_dir("opt3-multicore-tcm-l1");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

static DATA_TABLE: [u64; 4] = [11, 22, 33, 44];

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {{
    let mut sum = 0_u64;
    for i in 0..8_u64 {{
        let v = DATA_TABLE[0].wrapping_add(DATA_TABLE[1]);
        sum = sum.wrapping_add(v ^ i);
    }}
    black_box(sum)
}}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        TargetTriple::Riscv64.startup_asm()
    );
    let elf = support::compile_no_std_elf(
        &dir,
        "mc_filter",
        TargetTriple::Riscv64,
        &source,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load RV64 multicore ELF");

    let build_board = |with_l1: bool, private_tcm: bool| -> BoardProfile {
        let code_kind = if private_tcm { "tcm" } else { "flash" };
        let data_kind = if private_tcm { "tcm" } else { "ram" };
        let caches = if with_l1 {
            r#"
[instruction_cache]
size = 4096
line_bytes = 32
ways = 2
miss_penalty = 8
invalidate_on_call = true
analysis = "abstract"

[data_cache]
size = 4096
line_bytes = 32
ways = 2
miss_penalty = 8
invalidate_on_call = true
analysis = "abstract"
"#
        } else {
            ""
        };
        let toml = format!(
            r#"
schema_version = 2
id = "board:rv64-mc-{with_l1}-{private_tcm}"
name = "RV64 Multicore Filtering"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "code_mem"
start = 0x20000000
size = 0x00080000
kind = "{code_kind}"
executable = true

[[memory]]
name = "data_mem"
start = 0x80000000
size = 0x00020000
kind = "{data_kind}"
executable = false
data_width_bytes = 8
data_read_wait_states = 1
data_write_wait_states = 1
{caches}
[multicore]
model = "tdma"
cores = 4
core_id = 0
bus_slot_cycles = 3

[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#
        );
        BoardProfile::parse_toml(&toml).expect("valid multicore filter board")
    };

    let base = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(build_board(false, false)),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("baseline multicore analysis");

    let cached = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(build_board(true, false)),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("L1 cached multicore analysis");

    let tcm = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(build_board(false, true)),
            path_analysis: PathAnalysis::Ipet,
            ..AnalysisOptions::default()
        },
    )
    .expect("private TCM multicore analysis");

    let base_mc = base.cfg.multicore.as_ref().expect("base multicore");
    let cached_mc = cached.cfg.multicore.as_ref().expect("cached multicore");
    let tcm_mc = tcm.cfg.multicore.as_ref().expect("tcm multicore");

    assert!(
        cached_mc.instruction_fetches < base_mc.instruction_fetches,
        "L1 AlwaysHit fetches must reduce shared-bus fetches: {} < {}",
        cached_mc.instruction_fetches,
        base_mc.instruction_fetches
    );
    assert!(
        cached_mc.data_read_accesses <= base_mc.data_read_accesses,
        "L1 D-Cache must never increase shared-bus reads"
    );
    assert!(
        cached_mc.interference_cycles < base_mc.interference_cycles,
        "L1 AlwaysHit filtering must reduce shared-bus interference cycles: {} < {}",
        cached_mc.interference_cycles,
        base_mc.interference_cycles
    );

    assert_eq!(tcm_mc.instruction_fetches, 0);
    assert_eq!(tcm_mc.data_read_accesses, 0);
    assert_eq!(tcm_mc.data_write_accesses, 0);
    assert_eq!(tcm_mc.interference_cycles, 0);

    let main_wcet = |out: &cfgtime::analysis::AnalysisOutput| -> f64 {
        out.cfg
            .functions
            .iter()
            .find(|f| f.primary_name == "main")
            .and_then(|f| f.wcet.as_ref()?.cycles)
            .expect("main wcet")
    };
    assert!(
        main_wcet(&tcm) < main_wcet(&base),
        "private TCM zero bus contention WCET ({}) must be strictly smaller than shared SRAM/Flash ({})",
        main_wcet(&tcm),
        main_wcet(&base)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
