//! CLI coverage for the CFG view.

mod support;

use std::path::Path;
use std::process::{Command, ExitStatus};

fn run_cfg(fixture: &Path, format: &str, output: &Path, no_instructions: bool) -> ExitStatus {
    let mut command = Command::new(env!("CARGO_BIN_EXE_cfgtime"));
    command
        .arg(fixture)
        .args(["--view", "cfg", "--format", format, "--function", "main"]);
    if no_instructions {
        command.arg("--no-cfg-instructions");
    }
    command
        .arg("--output")
        .arg(output)
        .status()
        .expect("run CFG command")
}

#[test]
fn cli_exports_cfg_json_and_dot_with_instructions() {
    let fixture = support::repo_file("tests/fixtures/rust_baremetal/firmware.elf");
    let directory = support::temp_dir("cfg-cli-full");
    let json_path = directory.join("main.json");
    assert!(run_cfg(&fixture, "json", &json_path, false).success());
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("CFG JSON"))
            .expect("parse CFG JSON");
    assert_eq!(json["cfg_schema_version"], cfgtime::cfg::CFG_SCHEMA_VERSION);
    assert_eq!(json["functions"][0]["primary_name"], "main");
    assert!(json["functions"][0]["blocks"][0]["instructions"][0]["bytes"].is_string());

    let dot_path = directory.join("main.dot");
    assert!(run_cfg(&fixture, "dot", &dot_path, false).success());
    let dot = std::fs::read_to_string(&dot_path).expect("CFG DOT");
    assert!(dot.contains("digraph cfg"));
    assert!(dot.contains("bb:"));
    assert!(
        dot.contains("addi") || dot.contains("jalr") || dot.contains("sd"),
        "DOT labels should carry RISC-V assembly by default:\n{dot}"
    );

    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args(["--view", "cfg", "--format", "json"])
        .output()
        .expect("run CFG without selector");
    assert!(
        status.status.success(),
        "CFG should default to functions reachable from system roots"
    );

    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn cli_defaults_to_system_reachability_and_all_functions_is_opt_in() {
    let fixture = support::repo_file("tests/fixtures/rust_baremetal/firmware.elf");
    let directory = support::temp_dir("cfg-cli-reachable");
    let default_path = directory.join("reachable.json");
    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args(["--view", "cfg", "--format", "json", "--output"])
        .arg(&default_path)
        .status()
        .expect("run default CFG");
    assert!(status.success());
    let default: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&default_path).expect("reachable CFG"))
            .expect("parse reachable CFG");
    let default_names: Vec<&str> = default["functions"]
        .as_array()
        .expect("functions")
        .iter()
        .map(|function| function["primary_name"].as_str().expect("name"))
        .collect();
    assert!(default_names.contains(&"main"));
    assert!(
        default_names
            .iter()
            .any(|name| name.ends_with("::sensor_task"))
    );
    assert!(default_names.contains(&"trap_handler"));
    assert!(default_names.contains(&"_start"));
    assert!(!default_names.contains(&"Default_Handler"));

    let all_path = directory.join("all.json");
    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args([
            "--view",
            "cfg",
            "--format",
            "json",
            "--all-functions",
            "--output",
        ])
        .arg(&all_path)
        .status()
        .expect("run full CFG");
    assert!(status.success());
    let all: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&all_path).expect("full CFG"))
            .expect("parse full CFG");
    let all_names: Vec<&str> = all["functions"]
        .as_array()
        .expect("functions")
        .iter()
        .map(|function| function["primary_name"].as_str().expect("name"))
        .collect();
    assert!(all_names.contains(&"trap_handler"));
    assert!(all_names.contains(&"Default_Handler"));
    assert!(all_names.len() > default_names.len());

    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn cli_reachable_from_selects_a_custom_root() {
    let fixture = support::repo_file("tests/fixtures/rust_baremetal/firmware.elf");
    let directory = support::temp_dir("cfg-cli-custom-root");
    let json_path = directory.join("sensor-task.json");
    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args([
            "--view",
            "cfg",
            "--format",
            "json",
            "--reachable-from",
            "sensor_task",
            "--output",
        ])
        .arg(&json_path)
        .status()
        .expect("run reachable CFG");
    assert!(status.success());
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("reachable CFG JSON"))
            .expect("parse reachable CFG JSON");
    let names: Vec<&str> = value["functions"]
        .as_array()
        .expect("functions")
        .iter()
        .map(|function| function["primary_name"].as_str().expect("name"))
        .collect();
    assert!(names.iter().any(|name| name.ends_with("::sensor_task")));
    assert!(names.iter().any(|name| name.ends_with("::delay")));
    assert!(!names.contains(&"main"));

    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn cli_can_omit_cfg_instructions_from_json_and_dot() {
    let fixture = support::repo_file("tests/fixtures/rust_baremetal/firmware.elf");
    let directory = support::temp_dir("cfg-cli-compact");
    let json_path = directory.join("main-compact.json");
    assert!(run_cfg(&fixture, "json", &json_path, true).success());
    let compact: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("compact CFG JSON"))
            .expect("parse compact CFG JSON");
    assert!(
        compact["functions"][0]["blocks"][0]
            .get("instructions")
            .is_none(),
        "instructions should be omitted"
    );

    let dot_path = directory.join("main-compact.dot");
    assert!(run_cfg(&fixture, "dot", &dot_path, true).success());
    let compact_dot = std::fs::read_to_string(&dot_path).expect("compact CFG DOT");
    assert!(compact_dot.contains(" insn"));
    assert!(
        !compact_dot.contains("addi\t") && !compact_dot.contains("jalr"),
        "DOT labels should omit assembly when requested:\n{compact_dot}"
    );

    let _ = std::fs::remove_dir_all(&directory);
}
