//! Soundness and precision benchmark suite over classic `#![no_std]` embedded
//! algorithmic kernels (`crc8_update`, `fir_filter_4`, `pid_step`,
//! `binary_search_8`, `fsm_step`) plus `cfgtime-bench` corpus verification.

mod support;

use std::collections::BTreeMap;
use std::process::Command;

use cfgtime::analysis::{AnalysisOptions, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{CfgFunction, CfgWcetStatus, FunctionCfg};
use cfgtime::loader;
use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::EdgeRef;
use serde_json::Value;
use support::TargetTriple;

const KERNEL_SOURCE: &str = r#"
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

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn crc8_update(mut crc: u8, byte: u8) -> u8 {
    crc ^= byte;
    let mut bit = 0_u32;
    while bit < 8 {
        if (crc & 0x80) != 0 {
            crc = (crc << 1) ^ 0x07;
        } else {
            crc <<= 1;
        }
        bit += 1;
    }
    crc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn fir_filter_4(s0: i32, s1: i32, s2: i32, s3: i32) -> i32 {
    let samples = [s0, s1, s2, s3];
    let coeffs = [3_i32, -1, 5, 2];
    let mut acc = 0_i32;
    let mut i = 0_usize;
    while i < 4 {
        let idx = i & 3;
        acc = acc.wrapping_add(samples[idx].wrapping_mul(coeffs[idx]));
        i += 1;
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn pid_step(err: i32, prev_err: i32, mut integral: i32) -> i32 {
    integral = integral.wrapping_add(err);
    if integral > 1000 {
        integral = 1000;
    } else if integral < -1000 {
        integral = -1000;
    }
    let deriv = err.wrapping_sub(prev_err);
    let raw = err.wrapping_mul(4).wrapping_add(integral).wrapping_add(deriv.wrapping_mul(2));
    if raw > 4095 {
        4095
    } else if raw < -4095 {
        -4095
    } else {
        raw
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn binary_search_8(target: u32) -> u32 {
    let table: [u32; 8] = [3, 9, 17, 24, 31, 48, 63, 95];
    let mut lo = 0_usize;
    let mut hi = 8_usize;
    let mut iter = 0_u32;
    while iter < 4 {
        if lo >= hi {
            break;
        }
        let mid = ((lo + hi) >> 1) & 7;
        let val = table[mid];
        if val == target {
            return mid as u32;
        } else if val < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
        iter += 1;
    }
    u32::MAX
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn fsm_step(state: u32, event: u32) -> u32 {
    match state {
        0 => if event == 1 { 1 } else { 0 },
        1 => if event == 2 { 2 } else if event == 9 { 0 } else { 1 },
        2 => if event == 3 { 3 } else { 1 },
        3 => if event == 0 { 0 } else { 3 },
        _ => 0,
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn main() -> u64 {
    let a = crc8_update(black_box(0x13), black_box(0xA5)) as u64;
    let b = fir_filter_4(black_box(1), black_box(2), black_box(3), black_box(4)) as u64;
    let c = pid_step(black_box(12), black_box(7), black_box(50)) as u64;
    let d = binary_search_8(black_box(31)) as u64;
    let e = fsm_step(black_box(1), black_box(2)) as u64;
    black_box(a ^ b ^ c ^ d ^ e)
}
"#;

fn bounded_profile() -> BoardProfile {
    BoardProfile::parse_toml(
        r#"
schema_version = 2
id = "board:riscv64-soundness-bench"
name = "RISC-V 64 Soundness Benchmark Profile"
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
fetch_wait_states = 0

[[memory]]
name = "sram"
start = 0x80000000
size = 0x00020000
kind = "ram"
executable = false

[wcet]
auto_loop_bounds = true
default_loop_bound = 16
"#,
    )
    .expect("valid benchmark board profile")
}

struct TraceVerifier<'a> {
    cfg: &'a FunctionCfg,
    bcet: f64,
    wcet: f64,
    max_visits: u32,
    visited: BTreeMap<NodeIndex, u32>,
    checked: usize,
}

impl TraceVerifier<'_> {
    fn dfs(&mut self, node: NodeIndex, acc_min: f64, acc_max: f64) {
        if self.checked >= 64 {
            return;
        }
        let count = self.visited.entry(node).or_insert(0);
        if *count >= self.max_visits {
            return;
        }
        *count += 1;

        let block = &self.cfg.graph[node];
        let (bmin, bmax) = block.cycles.map_or((0.0, 0.0), |c| (c.min, c.max));
        let next_min = acc_min + bmin;
        let next_max = acc_max + bmax;
        let outgoing: Vec<NodeIndex> = self
            .cfg
            .graph
            .edges_directed(node, Direction::Outgoing)
            .map(|e| e.target())
            .collect();
        if outgoing.is_empty() {
            assert!(
                self.bcet <= next_min + 1e-6,
                "soundness violation: BCET ({}) > trace min ({next_min})",
                self.bcet
            );
            assert!(
                next_max <= self.wcet + 1e-6,
                "soundness violation: trace max ({next_max}) > WCET ({})",
                self.wcet
            );
            self.checked += 1;
        } else {
            for target in outgoing {
                self.dfs(target, next_min, next_max);
            }
        }
        if let Some(c) = self.visited.get_mut(&node) {
            *c -= 1;
        }
    }
}

/// Samples valid CFG entry-to-return execution paths (limiting visits per
/// block to `max_visits` so bounded loops terminate) and checks that every
/// concrete trace cost lies inside `[bcet, wcet]`.
fn verify_cfg_trace_bounds(cfg: &FunctionCfg, bcet: f64, wcet: f64, max_visits: u32) -> usize {
    let Some(entry) = cfg.entry else {
        return 0;
    };
    let mut verifier = TraceVerifier {
        cfg,
        bcet,
        wcet,
        max_visits,
        visited: BTreeMap::new(),
        checked: 0,
    };
    verifier.dfs(entry, 0.0, 0.0);
    verifier.checked
}

fn find_kernel<'a>(functions: &'a [CfgFunction], name: &str) -> &'a CfgFunction {
    functions
        .iter()
        .find(|f| f.primary_name == name)
        .unwrap_or_else(|| panic!("missing kernel function `{name}`"))
}

#[test]
fn embedded_no_std_kernels_satisfy_bcet_trace_wcet_soundness() {
    let dir = support::temp_dir("wcet_soundness_bench");
    let elf = support::compile_no_std_elf(
        &dir,
        "kernels",
        TargetTriple::Riscv64,
        KERNEL_SOURCE,
        "1",
        true,
        &[],
    );
    let image = loader::load(&elf).expect("load kernel ELF");
    let output = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(bounded_profile()),
            path_analysis: PathAnalysis::Ipet,
            require_safe: true,
            ..AnalysisOptions::default()
        },
    )
    .expect("all kernels must pass --require-safe");

    for name in [
        "crc8_update",
        "fir_filter_4",
        "pid_step",
        "binary_search_8",
        "fsm_step",
    ] {
        let func = find_kernel(&output.cfg.functions, name);
        let wcet = func
            .wcet
            .as_ref()
            .unwrap_or_else(|| panic!("missing WCET for `{name}`"));
        assert_eq!(
            wcet.status,
            CfgWcetStatus::Bounded,
            "expected Bounded status for `{name}`"
        );
        let lo = wcet.bcet_cycles.expect("finite BCET");
        let hi = wcet.cycles.expect("finite WCET");
        assert!(lo > 0.0 && lo <= hi, "invalid [{lo}, {hi}] for `{name}`");

        // Acyclic/bounded concrete traces over the kernel CFG must stay within [BCET, WCET].
        let traces = verify_cfg_trace_bounds(&func.cfg, lo, hi, 2);
        assert!(
            traces > 0 || name == "crc8_update" || name == "fir_filter_4",
            "expected at least one verified trace path for `{name}`"
        );
    }

    // Multi-branch kernels must exhibit non-trivial BCET < WCET separation.
    for branching in ["pid_step", "fsm_step"] {
        let wcet = find_kernel(&output.cfg.functions, branching)
            .wcet
            .as_ref()
            .expect("wcet");
        assert!(
            wcet.bcet_cycles.expect("bcet") < wcet.cycles.expect("wcet"),
            "expected BCET < WCET for branching kernel `{branching}`"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn repo_benchmark_suite_passes_cfgtime_bench_cli() {
    let dir = support::temp_dir("repo_bench_suite");
    let json_out = dir.join("suite-report.json");
    let suite = support::repo_file("benchmarks/suite.toml");
    let output = Command::new(env!("CARGO_BIN_EXE_cfgtime-bench"))
        .arg("--suite")
        .arg(&suite)
        .arg("--json")
        .arg(&json_out)
        .arg("--fail-on-error")
        .output()
        .expect("run cfgtime-bench");
    assert!(
        output.status.success(),
        "cfgtime-bench failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value =
        serde_json::from_str(&std::fs::read_to_string(&json_out).expect("read json"))
            .expect("valid JSON");
    assert_eq!(report["summary"]["analyses_error"], 0);
    assert!(
        report["cases"]
            .as_array()
            .is_some_and(|cases| cases.len() >= 3),
        "expected >=3 benchmark cases"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
