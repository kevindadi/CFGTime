//! Direct lock recovery from Rust `no_std` concurrency primitives (`critical-section`,
//! `embassy-sync`, and `spin`).

mod support;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::loader;
use cfgtime_schema::{LockKind, LockOperation};
use support::TargetTriple;

fn build_locks_fixture(target: TargetTriple) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = support::temp_dir(&format!("locks-{}", target.arch_name()));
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

pub mod embassy_sync {{
    pub mod blocking_mutex {{
        pub struct BlockingMutex<T>(pub T);
        impl<T> BlockingMutex<T> {{
            #[inline(never)]
            pub fn lock(&self, f: impl FnOnce(&T)) {{
                f(core::hint::black_box(&self.0));
            }}
        }}
    }}
}}

pub mod spin {{
    pub mod mutex {{
        pub struct Mutex<T>(pub T);
        impl<T> Mutex<T> {{
            #[inline(never)]
            pub fn lock(&self) -> u32 {{
                core::hint::black_box(1)
            }}

            #[inline(never)]
            pub fn try_lock(&self) -> Option<u32> {{
                Some(core::hint::black_box(2))
            }}
        }}
    }}
}}

static EMBASSY_LOCK: embassy_sync::blocking_mutex::BlockingMutex<u32> =
    embassy_sync::blocking_mutex::BlockingMutex(0);
static SPIN_LOCK: spin::mutex::Mutex<u32> = spin::mutex::Mutex(0);

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {{
    let token = _critical_section_1_0_acquire();
    _critical_section_1_0_release(token);
    EMBASSY_LOCK.lock(|v| {{
        black_box(*v);
    }});
    black_box(SPIN_LOCK.lock());
    black_box(SPIN_LOCK.try_lock());
    loop {{
        core::hint::spin_loop();
    }}
}}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {{
    loop {{
        core::hint::spin_loop();
    }}
}}
"#,
        target.startup_asm()
    );
    let elf = support::compile_no_std_elf(&dir, "locks", target, &source, "0", true, &[]);
    (dir, elf)
}

#[test]
fn recovers_rust_no_std_lock_events_across_architectures() {
    for target in [TargetTriple::Riscv64, TargetTriple::Aarch64] {
        let (dir, binary) = build_locks_fixture(target);
        let image = loader::load(&binary).expect("fixture must load");
        let analysis =
            analyze_with_cfg(&image, &AnalysisOptions::default()).expect("analysis must succeed");
        analysis.cfg.ensure_valid().expect("CFG must validate");

        for (fragment, operation, kind) in [
            (
                "critical_section::acquire",
                LockOperation::Acquire,
                LockKind::Other,
            ),
            (
                "critical_section::release",
                LockOperation::Release,
                LockKind::Other,
            ),
            (
                "embassy_sync::BlockingMutex::lock",
                LockOperation::Acquire,
                LockKind::Mutex,
            ),
            (
                "spin::Mutex::lock",
                LockOperation::Acquire,
                LockKind::SpinLock,
            ),
            (
                "spin::Mutex::try_lock",
                LockOperation::TryAcquire,
                LockKind::SpinLock,
            ),
        ] {
            let event = analysis
                .cfg
                .locks
                .iter()
                .find(|event| event.api.contains(fragment))
                .unwrap_or_else(|| {
                    panic!(
                        "missing lock event {fragment} on {}; found: {:?}",
                        target.triple(),
                        analysis.cfg.locks
                    )
                });
            assert_eq!(event.operation, operation, "{fragment}");
            assert_eq!(event.lock_kind, kind, "{fragment}");
            assert!(!event.inlined, "{fragment} is a direct call");
        }

        let json = cfgtime::cfg::render_json(&analysis.cfg, None, false).expect("CFG JSON");
        assert!(json.contains("\"locks\""));
        assert!(json.contains("critical_section"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
