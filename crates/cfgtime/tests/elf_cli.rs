//! CLI coverage for the loader-backed ELF Mermaid view.

mod support;

use std::process::Command;

#[test]
fn cli_renders_elf_layout_as_mermaid_by_default() {
    let fixture = support::repo_file("tests/fixtures/rust_baremetal/firmware.elf");
    let directory = support::temp_dir("elf-cli");
    let output = directory.join("layout.mmd");

    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args(["--view", "elf", "--output"])
        .arg(&output)
        .status()
        .expect("run ELF view");
    assert!(status.success());
    let mermaid = std::fs::read_to_string(&output).expect("ELF Mermaid output");
    assert!(mermaid.contains("flowchart TB"));
    assert!(mermaid.contains("classDef segmentRx"));
    assert!(mermaid.contains("LOAD (PT_LOAD)"));
    assert!(mermaid.contains(".trap"));
    assert!(mermaid.contains(".text"));
    assert!(mermaid.contains("insnCall"));
    assert!(mermaid.contains("Legend"));

    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn cli_limits_elf_instructions_and_rejects_non_mermaid_formats() {
    let fixture = support::repo_file("tests/fixtures/rust_baremetal/firmware.elf");
    let directory = support::temp_dir("elf-limit");
    let output = directory.join("layout.mmd");

    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args(["--view", "elf", "--elf-max-insns", "1", "--output"])
        .arg(&output)
        .status()
        .expect("run limited ELF view");
    assert!(status.success());
    let mermaid = std::fs::read_to_string(&output).expect("limited ELF Mermaid");
    assert!(mermaid.contains("truncated after 1 instruction"));

    let status = Command::new(env!("CARGO_BIN_EXE_cfgtime"))
        .arg(&fixture)
        .args(["--view", "elf", "--format", "json"])
        .output()
        .expect("run unsupported ELF format");
    assert!(!status.status.success());
    let stderr = String::from_utf8_lossy(&status.stderr);
    assert!(stderr.contains("only --format mermaid"), "{stderr}");

    let _ = std::fs::remove_dir_all(&directory);
}
