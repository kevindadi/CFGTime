//! Integration tests for M2.2 PMA `cacheable`/`mmio` regions, M2.4 CRPD
//! ECB/UCB `recovery_cost`, and M4.1 `PrioritizedTPN` cross-process
//! verification + DWARF source-line witness attribution.

mod support;

use std::path::{Path, PathBuf};
use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgWcetStatus, FunctionCfg, ProgramCfg};
use cfgtime::loader;
use cfgtime::ptpn_bridge::{build_verification_report, render_json, render_text};
use cfgtime::tdg::{TimeUnit, quantize_recovery_cost};
use cfgtime_schema::{FunctionId, FunctionKind, Language, SourceLoc};
use serde_json::Value;
use support::TargetTriple;

fn riscv64_pma_crpd_profile() -> BoardProfile {
    BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:riscv64-pma-crpd-test"
name = "RISC-V 64 PMA + CRPD test profile"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "flash"
start = 0x20000000
size = 0x00080000
kind = "flash"
executable = true
fetch_wait_states = 1

[[memory]]
name = "sram"
start = 0x80000000
size = 0x00020000
kind = "ram"
executable = false
data_width_bytes = 8
data_read_wait_states = 1
data_write_wait_states = 1

[[memory]]
name = "mmio"
start = 0x40000000
size = 0x00001000
mmio = true
data_width_bytes = 4
data_read_wait_states = 5
data_write_wait_states = 4

[instruction_cache]
size = 512
line_bytes = 32
ways = 2
miss_penalty = 8
invalidate_on_call = true
max_states = 32

[data_cache]
size = 512
line_bytes = 32
ways = 2
miss_penalty = 10
invalidate_on_call = true
max_states = 32

[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#,
    )
    .expect("valid PMA + CRPD profile")
}

#[test]
#[allow(clippy::too_many_lines)]
fn pma_mmio_bypasses_dcache_but_keeps_data_memory_wait_states() {
    let dir = support::temp_dir("pma-mmio-dcache");
    let source = r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    j main",
);

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let mmio_reg = 0x4000_0000_usize as *mut u32;
    let mut acc = 0_u64;
    unsafe {
        mmio_reg.write_volatile(0x1234_u32);
        let status = mmio_reg.read_volatile();
        acc = acc.wrapping_add(u64::from(status));
    }
    let mut buf = [acc, 7];
    buf[0] = buf[0].wrapping_add(1);
    black_box(buf[0].wrapping_add(buf[1]))
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

    let elf = support::compile_no_std_elf(
        &dir,
        "pma_mmio",
        TargetTriple::Riscv64,
        source,
        "2",
        true,
        &[],
    );
    let board = riscv64_pma_crpd_profile();
    let image = loader::load(&elf).expect("load compiled ELF");
    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("PMA + D-Cache analysis with --require-safe must succeed");

    let dcache = analysis
        .cfg
        .data_cache
        .as_ref()
        .expect("data_cache metadata expected");
    assert!(
        dcache.non_cacheable_memory_accesses >= 2,
        "expected MMIO read and write to be counted as non-cacheable, got {dcache:?}",
    );

    let data_mem = analysis
        .cfg
        .data_memory
        .as_ref()
        .expect("data_memory metadata expected");
    assert!(
        data_mem.wait_cycles >= 9,
        "expected MMIO read (5) + write (4) data_memory wait cycles >= 9, got {}",
        data_mem.wait_cycles
    );

    let main_fn = analysis
        .cfg
        .functions
        .iter()
        .find(|func| func.primary_name == "main")
        .expect("main function");
    let mut saw_mmio_access = false;
    let mut mmio_wait_seen = false;
    for block in main_fn.cfg.graph.node_weights() {
        for insn in &block.instructions {
            for access in &insn.memory_accesses {
                if let Some(addr) = access.address
                    && (0x4000_0000..0x4000_1000).contains(&addr.get())
                {
                    assert_eq!(
                        access.cacheable,
                        Some(false),
                        "MMIO access at 0x{:x} must be marked cacheable=false",
                        addr.get()
                    );
                    saw_mmio_access = true;
                }
            }
        }
        if let Some(bdc) = &block.data_cache {
            for line in &bdc.lines {
                assert!(
                    !(0x4000_0000..0x4000_1000).contains(&line.line.get()),
                    "MMIO cache line 0x{:x} must not enter D-Cache state/miss lines",
                    line.line.get()
                );
            }
        }
        if let Some(dm) = &block.data_memory
            && dm.regions.iter().any(|region| region.region == "mmio")
        {
            mmio_wait_seen = true;
        }
    }
    assert!(saw_mmio_access, "expected resolved MMIO memory access");
    assert!(
        mmio_wait_seen,
        "expected `mmio` region attribution in block data_memory"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn crpd_computes_ecb_ucb_recovery_cost_across_roots() {
    let dir = support::temp_dir("crpd-multi-root");
    let source = r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    j main",
    ".section .trap, \"ax\"",
    ".balign 4",
    ".globl _trap_vectors",
    "_trap_vectors:",
    "    j isr_tick",
);

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn helper_work(mut acc: u64) -> u64 {
    let mut i = 0_u32;
    while i < 8 {
        acc = acc.wrapping_add(u64::from(i));
        i += 1;
    }
    black_box(acc)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn isr_tick() -> u64 {
    let mut sum = 0_u64;
    let mut i = 0_u32;
    while i < 4 {
        sum = sum.wrapping_add(u64::from(i) * 3);
        i += 1;
    }
    black_box(sum)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let mut total = 1_u64;
    let mut buf = [2_u64, 4, 6, 8];
    let mut i = 0_usize;
    while i < 4 {
        buf[i] = helper_work(buf[i].wrapping_add(total));
        total = total.wrapping_add(buf[i]);
        i += 1;
    }
    black_box(total)
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

    let elf = support::compile_no_std_elf(
        &dir,
        "crpd_roots",
        TargetTriple::Riscv64,
        source,
        "1",
        true,
        &[],
    );
    let board = riscv64_pma_crpd_profile();
    let image = loader::load(&elf).expect("load compiled ELF");
    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("CRPD analysis with --require-safe must succeed");

    let crpd = analysis.cfg.crpd.as_ref().expect("CRPD summary expected");
    assert_eq!(crpd.model, "ecb-ucb-set-intersection");
    assert!(crpd.icache_enabled);
    assert!(crpd.dcache_enabled);
    assert!(
        crpd.roots.len() >= 2,
        "expected >= 2 execution roots for pairwise CRPD, got {}",
        crpd.roots.len()
    );
    assert!(
        crpd.roots
            .iter()
            .any(|root| root.icache_ecb_lines > 0 && root.icache_ucb_lines > 0),
        "expected non-zero I-Cache ECB and UCB counts across roots: {:?}",
        crpd.roots
    );
    assert!(
        crpd.max_recovery_cost_cycles > 0,
        "expected positive max_recovery_cost_cycles across competing roots: {crpd:?}",
    );

    let ns = quantize_recovery_cost(
        crpd.max_recovery_cost_cycles,
        Some(100_000_000),
        TimeUnit::Ns,
    )
    .expect("quantize recovery cost to ns");
    assert_eq!(ns, crpd.max_recovery_cost_cycles * 10);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn ptpn_bridge_attributes_witness_steps_to_dwarf_source_and_locks() {
    let mut prog = ProgramCfg::new(vec![
        cfgtime::cfg::CfgFunction {
            id: FunctionId::new("fn:sensor_task"),
            primary_name: "app::sensor_task".to_owned(),
            demangled_name: None,
            symbols: vec!["sensor_task".to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Normal,
            address: 0x2000_1200,
            size: 64,
            section: ".text".to_owned(),
            source: Some(SourceLoc {
                file: "src/tasks.rs".to_owned(),
                line: 42,
                column: Some(5),
            }),
            inline_frames: Vec::new(),
            noreturn: None,
            cfg: FunctionCfg::default(),
            wcet: None,
        },
        cfgtime::cfg::CfgFunction {
            id: FunctionId::new("fn:isr_dma"),
            primary_name: "isr_dma".to_owned(),
            demangled_name: None,
            symbols: vec!["isr_dma".to_owned()],
            language: Language::Rust,
            kind: FunctionKind::Isr,
            address: 0x2000_1400,
            size: 32,
            section: ".text".to_owned(),
            source: Some(SourceLoc {
                file: "src/isr.rs".to_owned(),
                line: 17,
                column: None,
            }),
            inline_frames: Vec::new(),
            noreturn: None,
            cfg: FunctionCfg::default(),
            wcet: None,
        },
    ]);
    prog.wcet = None;

    let tdg_json = r#"{
  "nodes": [
    {
      "id": "sensor_task",
      "type": "task",
      "wcet_symbol": "app::sensor_task",
      "wcet_kind": "certified",
      "locks": ["spi_bus"]
    },
    {
      "id": "isr_dma",
      "type": "task",
      "wcet_symbol": "isr_dma",
      "wcet_kind": "certified"
    }
  ]
}"#;

    let metrics_json = r#"{
  "exact": true,
  "schedulable": true,
  "states": 48,
  "deadlock_states": [],
  "tasks": [
    {
      "name": "sensor_task",
      "core": 0,
      "priority": 1,
      "bcet": 100,
      "wcet": 240,
      "period": 1000,
      "deadline": 500,
      "observed": true,
      "wcrt": 320,
      "wcrt_lb": 320,
      "bcrt": 100,
      "worst_interference": 60,
      "worst_blocking": 0,
      "worst_spin_wait": 0,
      "max_preemptions": 1,
      "slack": 180,
      "deadline_missed": false,
      "verdict": "meets",
      "worst_case_trace": [
        { "transition": "T_sensor_task_seg0_finish", "duration": 80 },
        { "transition": "T_isr_dma_seg0_finish", "duration": 60 },
        { "transition": "T_sensor_task_spi_bus_acquire", "duration": 20 },
        { "transition": "T_sensor_task_seg1_finish", "duration": 160 }
      ],
      "wcrt_decomposition": {
        "available": true,
        "completed": true,
        "recovery_cost_param": 20,
        "total_response": 320,
        "initial_queue": 0,
        "service_time": 240,
        "interruption_time": 60,
        "recovery_time": 20,
        "spin_wait": 0,
        "lock_wait": 0,
        "inter_segment_wait": 0,
        "other_wait": 0,
        "true_resumptions": 1
      }
    }
  ]
}"#;

    let diagnostics_json = r#"{
  "protocol": "ptpn-diagnostics",
  "version": "1",
  "ok": true,
  "exit_code": 0,
  "diagnostics": [],
  "result": {
    "analysis": {
      "exact": true,
      "states": 48,
      "deadlock_states": 0,
      "schedulable": true
    }
  }
}"#;

    let report = build_verification_report(
        tdg_json,
        metrics_json,
        Some(diagnostics_json),
        &prog,
        TimeUnit::Ns,
        20,
        "crpd",
    )
    .expect("attribution report");

    assert!(report.ok);
    assert!(report.schedulable);
    assert!(report.exact);
    assert_eq!(report.recovery_cost, 20);
    assert_eq!(report.recovery_cost_source, "crpd");
    assert_eq!(report.tasks.len(), 1);
    let task = &report.tasks[0];
    assert_eq!(task.task_id, "sensor_task");
    assert_eq!(task.address.as_deref(), Some("0x20001200"));
    assert_eq!(task.source.as_deref(), Some("src/tasks.rs:42"));
    assert_eq!(task.wcrt, Some(320));
    assert_eq!(
        task.wcrt_decomposition
            .as_ref()
            .expect("decomposition")
            .recovery_time,
        20
    );
    assert_eq!(task.witness.len(), 4);
    assert_eq!(task.witness[1].task_id.as_deref(), Some("isr_dma"));
    assert_eq!(task.witness[1].source.as_deref(), Some("src/isr.rs:17"));
    assert_eq!(task.witness[2].lock.as_deref(), Some("spi_bus"));
    assert_eq!(task.witness[2].duration, Some(20));

    let text = render_text(&report);
    assert!(text.contains("src/tasks.rs:42"));
    assert!(text.contains("[lock=spi_bus]"));
    let json_out = render_json(&report).expect("json serialize");
    let parsed: Value = serde_json::from_str(&json_out).expect("valid report JSON");
    assert_eq!(parsed["tasks"][0]["source"], "src/tasks.rs:42");
}

fn find_local_ptpn_bin() -> Option<PathBuf> {
    if let Some(env_bin) = std::env::var_os("PTPN_BIN").filter(|val| !val.is_empty()) {
        let path = PathBuf::from(env_bin);
        if path.is_file() {
            return Some(path);
        }
    }
    let default_win = Path::new(r"E:\local-repos\PrioritizedTPN\build-vs\Release\ptpn.exe");
    if default_win.is_file() {
        return Some(default_win.to_path_buf());
    }
    None
}

#[test]
#[allow(clippy::too_many_lines)]
fn live_ptpn_verify_system_with_crpd() {
    let Some(ptpn_bin) = find_local_ptpn_bin() else {
        eprintln!(
            "skipping live_ptpn_verify_system_with_crpd: PrioritizedTPN ptpn executable not found"
        );
        return;
    };

    let dir = support::temp_dir("live-ptpn-verify-system");
    let source = r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    j main",
    ".section .trap, \"ax\"",
    ".balign 4",
    ".globl _trap_vectors",
    "_trap_vectors:",
    "    j isr_timer",
    "    j isr_uart",
);

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn isr_timer() -> u64 {
    let mmio_reg = 0x4000_0000_usize as *const u32;
    let val = unsafe { mmio_reg.read_volatile() };
    let mut sum = u64::from(val);
    let mut i = 0_u32;
    while i < 4 {
        sum = sum.wrapping_add(u64::from(i));
        i += 1;
    }
    black_box(sum)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn isr_uart() -> u64 {
    let mmio_reg = 0x4000_0004_usize as *const u32;
    let val = unsafe { mmio_reg.read_volatile() };
    let mut acc = u64::from(val);
    let mut i = 0_u32;
    while i < 3 {
        acc = acc.wrapping_add(u64::from(i) * 5);
        i += 1;
    }
    black_box(acc)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let mut acc = 1_u64;
    let mut i = 0_u32;
    while i < 6 {
        acc = acc.wrapping_add(u64::from(i) * 2);
        i += 1;
    }
    black_box(acc)
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
"#;

    let elf = support::compile_no_std_elf(
        &dir,
        "live_ptpn",
        TargetTriple::Riscv64,
        source,
        "1",
        true,
        &[],
    );
    let board_path = dir.join("board.toml");
    std::fs::write(
        &board_path,
        r#"
schema_version = 2
id = "board:live-ptpn-crpd"
name = "Live PTPN CRPD Board"
arch = "riscv64"
cpu = "riscv64-bounded"

[clocks.core]
hz = 100_000_000
confidence = "high"

[[memory]]
name = "flash"
start = 0x20000000
size = 0x00080000
kind = "flash"
executable = true
fetch_wait_states = 1

[[memory]]
name = "sram"
start = 0x80000000
size = 0x00020000
kind = "ram"
executable = false
data_width_bytes = 8
data_read_wait_states = 1
data_write_wait_states = 1

[[memory]]
name = "mmio"
start = 0x40000000
size = 0x00001000
mmio = true
data_width_bytes = 4
data_read_wait_states = 5
data_write_wait_states = 4

[instruction_cache]
size = 512
line_bytes = 32
ways = 2
miss_penalty = 8
invalidate_on_call = true
max_states = 32

[data_cache]
size = 512
line_bytes = 32
ways = 2
miss_penalty = 10
invalidate_on_call = true
max_states = 32

[wcet]
auto_loop_bounds = true
default_loop_bound = 32
max_states = 20000
"#,
    )
    .expect("write board profile");

    let cfgtime_bin = env!("CARGO_BIN_EXE_cfgtime");
    let output = Command::new(cfgtime_bin)
        .arg(&elf)
        .arg("--board-profile")
        .arg(&board_path)
        .arg("--path-analysis")
        .arg("ipet")
        .arg("--require-safe")
        .arg("--verify-system")
        .arg("--ptpn-bin")
        .arg(&ptpn_bin)
        .arg("--time-unit")
        .arg("ns")
        .arg("--format")
        .arg("json")
        .output()
        .expect("execute cfgtime --verify-system");

    assert!(
        output.status.success(),
        "cfgtime --verify-system failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let report: Value = serde_json::from_slice(&output.stdout).expect("valid report JSON");
    assert_eq!(report["ok"], true);
    assert_eq!(report["schedulable"], true);
    assert_eq!(report["time_unit"], "ns");
    assert_eq!(report["recovery_cost_source"], "crpd");
    assert!(
        report["recovery_cost"].as_u64().unwrap_or(0) > 0,
        "expected quantized CRPD recovery_cost > 0, got {}",
        report["recovery_cost"]
    );
    let tasks = report["tasks"].as_array().expect("tasks array");
    assert!(tasks.len() >= 2, "expected >= 2 verified tasks");
    assert!(
        tasks
            .iter()
            .any(|t| t["source"].as_str().is_some_and(|s| s.contains(".rs:"))),
        "expected DWARF file:line source attribution on verified tasks: {tasks:?}"
    );
    assert_eq!(
        analysis_wcet_status_check(&elf, &board_path),
        CfgWcetStatus::Bounded
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn analysis_wcet_status_check(elf: &Path, board_path: &Path) -> CfgWcetStatus {
    let image = loader::load(elf).expect("load elf");
    let board = BoardProfile::load(board_path).expect("load board");
    let out = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis");
    out.cfg
        .wcet
        .expect("wcet")
        .roots
        .into_iter()
        .next()
        .expect("root")
        .status
}
