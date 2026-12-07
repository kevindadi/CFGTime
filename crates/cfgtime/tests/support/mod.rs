#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetTriple {
    Riscv32,
    Riscv64,
    Aarch64,
    X86_64,
}

impl TargetTriple {
    #[must_use]
    pub const fn triple(self) -> &'static str {
        match self {
            Self::Riscv32 => "riscv32imac-unknown-none-elf",
            Self::Riscv64 => "riscv64gc-unknown-none-elf",
            Self::Aarch64 => "aarch64-unknown-none",
            Self::X86_64 => "x86_64-unknown-none",
        }
    }

    #[must_use]
    pub const fn arch_name(self) -> &'static str {
        match self {
            Self::Riscv32 => "riscv32",
            Self::Riscv64 => "riscv64",
            Self::Aarch64 => "aarch64",
            Self::X86_64 => "x86-64",
        }
    }

    #[must_use]
    pub const fn linker_script(self) -> &'static str {
        match self {
            Self::Riscv32 | Self::Riscv64 => {
                r"
MEMORY
{
  FLASH (rx) : ORIGIN = 0x20000000, LENGTH = 512K
  RAM (rwx)  : ORIGIN = 0x80000000, LENGTH = 128K
}
ENTRY(_start)
SECTIONS
{
  .init : ALIGN(8) { KEEP(*(.init .init.*)) } > FLASH
  .trap : ALIGN(4) { KEEP(*(.trap .trap.*)) } > FLASH
  .text : ALIGN(4) { *(.text .text.*) } > FLASH
  .rodata : ALIGN(8) { *(.rodata .rodata.*) } > FLASH
  .data : ALIGN(8) { _sdata = .; *(.data .data.*) *(.sdata .sdata.*) _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : ALIGN(8) { _sbss = .; *(.bss .bss.*) *(.sbss .sbss.*) *(COMMON) _ebss = .; } > RAM
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
  /DISCARD/ : { *(.eh_frame) *(.eh_frame_hdr) }
}
"
            }
            Self::Aarch64 => {
                r"
MEMORY
{
  FLASH (rx) : ORIGIN = 0x00100000, LENGTH = 512K
  RAM (rwx)  : ORIGIN = 0x20000000, LENGTH = 128K
}
ENTRY(_start)
SECTIONS
{
  .init : ALIGN(16) { KEEP(*(.init .init.*)) } > FLASH
  .vectors : ALIGN(2048) { KEEP(*(.vectors .vectors.*)) } > FLASH
  .text : ALIGN(4) { *(.text .text.*) } > FLASH
  .rodata : ALIGN(8) { *(.rodata .rodata.*) } > FLASH
  .data : ALIGN(8) { _sdata = .; *(.data .data.*) _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : ALIGN(8) { _sbss = .; *(.bss .bss.*) *(COMMON) _ebss = .; } > RAM
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
  /DISCARD/ : { *(.eh_frame) *(.eh_frame_hdr) }
}
"
            }
            Self::X86_64 => {
                r"
MEMORY
{
  FLASH (rx) : ORIGIN = 0x00400000, LENGTH = 512K
  RAM (rwx)  : ORIGIN = 0x00800000, LENGTH = 128K
}
ENTRY(_start)
SECTIONS
{
  .init : ALIGN(16) { KEEP(*(.init .init.*)) } > FLASH
  .text : ALIGN(16) { *(.text .text.*) } > FLASH
  .rodata : ALIGN(16) { *(.rodata .rodata.*) } > FLASH
  .data : ALIGN(16) { _sdata = .; *(.data .data.*) _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : ALIGN(16) { _sbss = .; *(.bss .bss.*) *(COMMON) _ebss = .; } > RAM
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
  /DISCARD/ : { *(.eh_frame) *(.eh_frame_hdr) }
}
"
            }
        }
    }

    #[must_use]
    pub const fn startup_asm(self) -> &'static str {
        match self {
            Self::Riscv32 | Self::Riscv64 => {
                r#"
core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    call main",
    "1:",
    "    wfi",
    "    j 1b",
);
"#
            }
            Self::Aarch64 => {
                r#"
core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    adrp x0, _stack_top",
    "    add x0, x0, :lo12:_stack_top",
    "    mov sp, x0",
    "    bl main",
    "1:",
    "    wfi",
    "    b 1b",
);
"#
            }
            Self::X86_64 => {
                r#"
core::arch::global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    lea rsp, [rip + _stack_top]",
    "    and rsp, -16",
    "    call main",
    "1:",
    "    hlt",
    "    jmp 1b",
);
"#
            }
        }
    }
}

#[must_use]
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root must resolve")
}

#[must_use]
pub fn repo_file(relative: &str) -> PathBuf {
    let path = workspace_root().join(relative);
    assert!(
        path.exists(),
        "missing expected repository artifact: {}",
        path.display()
    );
    path
}

#[must_use]
pub fn temp_dir(name: &str) -> PathBuf {
    static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("cfgtime-test-{}-{seq}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn rust_host_bin(tool: &str) -> PathBuf {
    let vv = Command::new("rustc")
        .arg("-vV")
        .output()
        .expect("rustc -vV must succeed");
    assert!(vv.status.success(), "rustc -vV failed");
    let vv_text = String::from_utf8_lossy(&vv.stdout);
    let host = vv_text
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .map(str::trim)
        .expect("rustc -vV must print host triple");

    let sysroot_out = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .expect("rustc --print sysroot must succeed");
    assert!(sysroot_out.status.success(), "rustc --print sysroot failed");
    let sysroot = String::from_utf8_lossy(&sysroot_out.stdout)
        .trim()
        .to_owned();

    let exe_name = if cfg!(windows) {
        format!("{tool}.exe")
    } else {
        tool.to_owned()
    };
    let path = Path::new(&sysroot)
        .join("lib/rustlib")
        .join(host)
        .join("bin")
        .join(&exe_name);
    assert!(
        path.exists(),
        "missing bundled rustup tool {tool} at {}; install llvm-tools if needed",
        path.display()
    );
    path
}

#[must_use]
pub fn find_rust_lld() -> PathBuf {
    rust_host_bin("rust-lld")
}

#[must_use]
pub fn find_rust_objcopy() -> PathBuf {
    rust_host_bin("rust-objcopy")
}

#[must_use]
pub fn compile_no_std_elf(
    dir: &Path,
    name: &str,
    target: TargetTriple,
    source: &str,
    opt_level: &str,
    debug: bool,
    extra_args: &[&str],
) -> PathBuf {
    let src_path = dir.join(format!("{name}.rs"));
    let ld_path = dir.join(format!("{name}.ld"));
    let out_path = dir.join(format!("{name}.elf"));
    std::fs::write(&src_path, source).expect("write Rust fixture source");
    std::fs::write(&ld_path, target.linker_script()).expect("write linker script");

    let lld = find_rust_lld();
    let mut cmd = Command::new("rustc");
    cmd.arg("--edition")
        .arg("2024")
        .arg("--target")
        .arg(target.triple())
        .arg("--crate-type")
        .arg("bin")
        .arg("-C")
        .arg(format!("opt-level={opt_level}"))
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg(format!("linker={}", lld.display()))
        .arg("-C")
        .arg(format!("link-arg=-T{}", ld_path.display()));
    if debug {
        cmd.arg("-C").arg("debuginfo=2");
    }
    if target == TargetTriple::X86_64
        && !extra_args
            .iter()
            .any(|arg| arg.contains("relocation-model"))
    {
        cmd.args(["-C", "relocation-model=static", "-C", "code-model=small"]);
    }
    cmd.args(extra_args).arg("-o").arg(&out_path).arg(&src_path);

    let output = cmd.output().expect("spawn rustc");
    assert!(
        output.status.success() && out_path.exists(),
        "rustc failed for {name} ({}):\nstdout:\n{}\nstderr:\n{}",
        target.triple(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    out_path
}

#[must_use]
pub fn compile_no_std_obj(
    dir: &Path,
    name: &str,
    target: TargetTriple,
    source: &str,
    opt_level: &str,
    debug: bool,
    extra_args: &[&str],
) -> PathBuf {
    let src_path = dir.join(format!("{name}.rs"));
    let obj_path = dir.join(format!("{name}.o"));
    std::fs::write(&src_path, source).expect("write Rust object source");

    let mut cmd = Command::new("rustc");
    cmd.arg("--edition")
        .arg("2024")
        .arg("--target")
        .arg(target.triple())
        .arg("--crate-type")
        .arg("lib")
        .arg("--emit=obj")
        .arg("-C")
        .arg(format!("opt-level={opt_level}"))
        .arg("-C")
        .arg("panic=abort");
    if debug {
        cmd.arg("-C").arg("debuginfo=2");
    }
    cmd.args(extra_args).arg("-o").arg(&obj_path).arg(&src_path);

    let output = cmd.output().expect("spawn rustc --emit=obj");
    assert!(
        output.status.success() && obj_path.exists(),
        "rustc --emit=obj failed for {name} ({}):\n{}",
        target.triple(),
        String::from_utf8_lossy(&output.stderr)
    );
    obj_path
}

pub fn run_lld_gnu(args: &[&str]) {
    let lld = find_rust_lld();
    let output = Command::new(&lld)
        .args(["-flavor", "gnu"])
        .args(args)
        .output()
        .expect("spawn rust-lld");
    assert!(
        output.status.success(),
        "rust-lld -flavor gnu failed ({args:?}):\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[must_use]
pub fn objcopy_transform(src: &Path, dst: &Path, args: &[&str]) -> PathBuf {
    let objcopy = find_rust_objcopy();
    let output = Command::new(&objcopy)
        .args(args)
        .arg(src)
        .arg(dst)
        .output()
        .expect("spawn rust-objcopy");
    assert!(
        output.status.success() && dst.exists(),
        "rust-objcopy failed ({args:?}):\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    dst.to_path_buf()
}
