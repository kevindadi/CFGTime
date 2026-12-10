//! End-to-end integration tests for `PrioritizedTPN` TDG export, `2k + 1`
//! lock-span slicing, and CLI `--populate-tdg` back-annotation.

mod support;

use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::loader;
use cfgtime::tdg::{TdgExportOptions, TimeUnit, export_tdg_json};
use serde_json::Value;
use support::TargetTriple;

fn build_riscv64_lock_task_fixture() -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir("tdg-lock-riscv64");
    let source = format!(
        r#"
#![no_std]
#![no_main]

use core::hint::black_box;
use core::panic::PanicInfo;

{}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn _critical_section_1_0_acquire() -> u8 {{
    black_box(1)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn _critical_section_1_0_release(state: u8) {{
    black_box(state);
}}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> u32 {{
    let mut acc = black_box(1_u32);
    if acc > 0 {{
        acc = acc.wrapping_add(2);
    }} else {{
        acc = acc.wrapping_add(10);
    }}
    let token = _critical_section_1_0_acquire();
    for i in 0..3_u32 {{
        acc = acc.wrapping_add(black_box(i));
    }}
    _critical_section_1_0_release(token);
    black_box(acc)
}}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        TargetTriple::Riscv64.startup_asm()
    );
    let elf = support::compile_no_std_elf(
        &dir,
        "tdg_locks",
        TargetTriple::Riscv64,
        &source,
        "0",
        true,
        &[],
    );
    (dir, elf)
}

#[test]
fn exports_aarch64_baremetal_isr_tdg_with_certified_and_model_bounds() {
    let elf =
        support::repo_file("examples/aarch64-baremetal-isr/artifacts/aarch64-baremetal-isr.elf");
    let profile_path = support::repo_file("examples/profiles/aarch64-baremetal-isr.toml");
    let board = BoardProfile::load(&profile_path).expect("board profile must load");
    let image = loader::load(&elf).expect("example ELF must load");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board.clone()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis must succeed");

    let wcet = analysis.cfg.wcet.as_ref().expect("wcet metadata expected");
    for root in &wcet.roots {
        if let (Some(bcet), Some(wcet_cycles)) = (root.bcet_cycles, root.cycles) {
            assert!(
                bcet <= wcet_cycles,
                "root {:?} has bcet {bcet} > wcet {wcet_cycles}",
                root.name
            );
        }
    }

    let tdg_json = export_tdg_json(
        &analysis.cfg,
        Some(&board),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Ns),
            artifact_label: Some("aarch64-baremetal-isr.elf".to_owned()),
            ..TdgExportOptions::default()
        },
    )
    .expect("TDG export must succeed");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");
    assert_eq!(doc["graph"]["time_unit"], "ns");
    assert_eq!(doc["graph"]["cfg_schema_version"], "2.50");
    assert_eq!(doc["configuration"]["num_cpus"], 1);

    let nodes = doc["nodes"].as_array().expect("nodes array");
    let irq = nodes
        .iter()
        .find(|n| n["id"] == "irq_handler")
        .expect("irq_handler task missing");
    assert_eq!(irq["wcet_kind"], "certified");
    assert_eq!(irq["wcet_method"], "cfg-ipet");
    assert_eq!(irq["time"], serde_json::json!([[27, 98]]));

    let sync_exc = nodes
        .iter()
        .find(|n| n["id"] == "sync_exception_handler")
        .expect("sync_exception_handler task missing");
    assert_eq!(sync_exc["wcet_kind"], "model");
    let sync_seg = sync_exc["time"][0].as_array().expect("interval");
    assert!(sync_seg[0].as_u64().unwrap() <= sync_seg[1].as_u64().unwrap());
}

#[test]
fn exports_2k_plus_1_lock_segments_from_no_std_riscv64_elf() {
    let (dir, elf) = build_riscv64_lock_task_fixture();
    let profile_toml = r#"
schema_version = 2
id = "board:riscv64-tdg-test"
name = "RISC-V 64 lock TDG test"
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

[wcet]
auto_loop_bounds = true
default_loop_bound = 8
max_states = 10000
bound_nonterminating_loops = true
"#;
    let board = BoardProfile::parse_toml(profile_toml).expect("valid test profile");
    let image = loader::load(&elf).expect("compiled fixture must load");

    let analysis = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(board.clone()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: false,
            ..AnalysisOptions::default()
        },
    )
    .expect("analysis must succeed");

    let tdg_json = export_tdg_json(
        &analysis.cfg,
        Some(&board),
        &TdgExportOptions {
            time_unit: Some(TimeUnit::Cycles),
            artifact_label: Some("tdg_locks.elf".to_owned()),
            ..TdgExportOptions::default()
        },
    )
    .expect("TDG export must succeed");
    let doc: Value = serde_json::from_str(&tdg_json).expect("valid TDG JSON");

    let resources = doc["configuration"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(resources.len(), 1, "expected 1 lock resource: {doc:#}");
    assert_eq!(resources[0]["kind"], "mutex");

    let task = doc["nodes"]
        .as_array()
        .expect("nodes")
        .iter()
        .find(|n| n["id"] == "main")
        .expect("main root node missing");
    assert_eq!(task["locks"].as_array().unwrap().len(), 1);
    let segments = task["time"].as_array().expect("time segments");
    assert_eq!(segments.len(), 3, "expected 2*1 + 1 = 3 segments: {task:#}");

    // Critical section segment must carry explicit `preemptible = false`.
    let cs = segments[1].as_array().expect("CS segment array");
    assert_eq!(cs.len(), 3);
    assert_eq!(cs[2], Value::Bool(false));

    for seg in segments {
        let arr = seg.as_array().unwrap();
        let lo = arr[0].as_u64().unwrap();
        let hi = arr[1].as_u64().unwrap();
        assert!(lo <= hi, "invalid interval [{lo}, {hi}]");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn populates_pending_tdg_template_via_cli() {
    let dir = support::temp_dir("tdg-populate-cli");
    let template_path = dir.join("pending.tdg.json");
    let out_path = dir.join("populated.tdg.json");

    let template = serde_json::json!({
        "graph": { "name": "PendingIrqSystem" },
        "configuration": {
            "num_cpus": 1,
            "cores_per_cpu": 1,
            "task_place_capacity": 1,
            "policy": "fixed",
            "resources": [],
            "start": ["irq_handler"],
            "end": ["irq_handler"],
            "periodic": [{ "task": "irq_handler", "period": 500 }]
        },
        "nodes": [
            {
                "id": "irq_handler",
                "type": "task",
                "core": 0,
                "priority": 120,
                "locks": [],
                "time": [],
                "wcet_kind": "pending"
            }
        ],
        "edges": []
    });
    std::fs::write(
        &template_path,
        serde_json::to_string_pretty(&template).unwrap(),
    )
    .expect("write template");

    let elf =
        support::repo_file("examples/aarch64-baremetal-isr/artifacts/aarch64-baremetal-isr.elf");
    let profile = support::repo_file("examples/profiles/aarch64-baremetal-isr.toml");

    let output = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&elf)
        .arg("--board-profile")
        .arg(&profile)
        .arg("--path-analysis")
        .arg("ipet")
        .arg("--populate-tdg")
        .arg(&template_path)
        .arg("--time-unit")
        .arg("ns")
        .arg("--output")
        .arg(&out_path)
        .output()
        .expect("run cfgtime CLI");
    assert!(
        output.status.success(),
        "CLI failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let populated_text = std::fs::read_to_string(&out_path).expect("read populated TDG");
    let doc: Value = serde_json::from_str(&populated_text).expect("parse populated TDG");
    assert_eq!(doc["configuration"]["periodic"][0]["period"], 500);
    assert_eq!(doc["nodes"][0]["priority"], 120);
    assert_eq!(doc["nodes"][0]["wcet_kind"], "certified");
    assert_eq!(doc["nodes"][0]["wcet_method"], "cfg-ipet");
    assert_eq!(doc["nodes"][0]["time"], serde_json::json!([[27, 98]]));

    let _ = std::fs::remove_dir_all(&dir);
}
