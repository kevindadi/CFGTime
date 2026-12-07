//! CLI coverage for board-profile loading and error reporting.

mod support;

use std::process::Command;

#[test]
fn cli_prints_safe_default_profile_template() {
    let output = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .args(["--print-default-profile", "--cpu", "riscv64-bounded"])
        .output()
        .expect("print default profile");
    assert!(
        output.status.success(),
        "template CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let template = String::from_utf8(output.stdout).expect("template UTF-8");
    assert!(template.contains("schema_version = 2"));
    assert!(template.contains("cpu = \"riscv64-bounded\""));
    assert!(template.contains("# [pipeline]"));
    assert!(template.contains("# [instruction_cache]"));
    assert!(template.contains("# [multicore]"));

    let missing_cpu = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg("--print-default-profile")
        .output()
        .expect("print default profile without CPU");
    assert!(!missing_cpu.status.success());
    assert!(
        String::from_utf8_lossy(&missing_cpu.stderr).contains("requires --cpu"),
        "missing-CPU stderr: {}",
        String::from_utf8_lossy(&missing_cpu.stderr)
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_applies_board_profile_and_rejects_cpu_conflict() {
    let elf =
        support::repo_file("examples/aarch64-baremetal-isr/artifacts/aarch64-baremetal-isr.elf");
    let profile = support::repo_file("examples/profiles/aarch64-baremetal-isr.toml");
    let directory = support::temp_dir("board-profile-cli");
    let output = directory.join("applied.json");
    let output_result = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&elf)
        .arg("--board-profile")
        .arg(&profile)
        .arg("--output")
        .arg(&output)
        .output()
        .expect("run profiled analysis");
    assert!(
        output_result.status.success(),
        "profiled CLI failed: {}",
        String::from_utf8_lossy(&output_result.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&output).expect("CFG JSON"))
            .expect("parse CFG JSON");
    let extras = &document["timing"]["models"][0]["params"]["extras"];
    assert_eq!(extras["board_profile_id"], "board:aarch64-baremetal-isr");
    assert!(
        extras["board_profile_sha256"]
            .as_str()
            .is_some_and(|h| h.len() == 64)
    );
    assert_eq!(
        document["timing"]["frequency_domains"][0]["source"],
        "board-profile"
    );

    let conflict_output = directory.join("conflict.json");
    let conflict = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&elf)
        .arg("--board-profile")
        .arg(&profile)
        .args(["--cpu", "riscv64-bounded", "--output"])
        .arg(&conflict_output)
        .output()
        .expect("run conflicting analysis");
    assert!(!conflict.status.success());
    assert!(
        String::from_utf8_lossy(&conflict.stderr).contains("conflicts with board profile"),
        "conflict stderr: {}",
        String::from_utf8_lossy(&conflict.stderr)
    );

    let elf_view = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&elf)
        .args(["--view", "elf", "--board-profile"])
        .arg(&profile)
        .output()
        .expect("run ELF view with profile");
    assert!(!elf_view.status.success());
    assert!(
        String::from_utf8_lossy(&elf_view.stderr).contains("only supported for CFG analysis"),
        "ELF-view stderr: {}",
        String::from_utf8_lossy(&elf_view.stderr)
    );

    let _ = std::fs::remove_dir_all(&directory);
}
