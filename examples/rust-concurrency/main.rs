#![no_std]
#![no_main]

use core::arch::global_asm;
use core::cell::Cell;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicU32, Ordering};
use embassy_executor::{Executor, Spawner};
use static_cell::StaticCell;

static EXECUTOR: StaticCell<Executor> = StaticCell::new();
static LAST_PROCESSED: AtomicU32 = AtomicU32::new(0);

global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    la t0, trap_handler",
    "    csrw mtvec, t0",
    "    call main",
    "1:",
    "    wfi",
    "    j 1b",
);

struct RiscvCriticalSection;
critical_section::set_impl!(RiscvCriticalSection);

unsafe impl critical_section::Impl for RiscvCriticalSection {
    #[inline(never)]
    unsafe fn acquire() -> critical_section::RawRestoreState {
        // SAFETY: Disables machine-mode global interrupts while inside the critical section.
        unsafe { core::arch::asm!("csrci mstatus, 8", options(nomem, nostack)) };
    }

    #[inline(never)]
    unsafe fn release(_restore_state: critical_section::RawRestoreState) {
        // SAFETY: Re-enables machine-mode global interrupts after leaving the critical section.
        unsafe { core::arch::asm!("csrsi mstatus, 8", options(nomem, nostack)) };
    }
}

#[unsafe(link_section = ".trap")]
#[unsafe(no_mangle)]
pub extern "C" fn trap_handler() -> ! {
    loop {
        unsafe {
            core::arch::asm!("wfi", options(nomem, nostack));
        }
    }
}

#[inline(never)]
fn sensor_sample(seed: u32) -> u32 {
    let mut acc = seed;
    for step in 0..4u32 {
        acc = acc.wrapping_mul(17).wrapping_add(step + 3);
    }
    acc ^ 0x55AA
}

#[inline(never)]
fn process(raw: u32) -> u32 {
    critical_section::with(|_| {
        let filtered = if raw & 1 == 0 {
            raw.wrapping_add(11)
        } else {
            raw.wrapping_mul(3)
        };
        let prev = LAST_PROCESSED.load(Ordering::Relaxed);
        let merged = filtered ^ (prev >> 1);
        LAST_PROCESSED.store(merged, Ordering::Relaxed);
        merged
    })
}

#[embassy_executor::task]
async fn sensor_task(seed: u32) {
    let sample = sensor_sample(seed);
    let _out = process(sample);
}

#[embassy_executor::task]
async fn monitor_task(limit: u32) {
    let cell = Cell::new(0u32);
    for idx in 0..limit {
        let v = cell.get().wrapping_add(idx);
        cell.set(v);
    }
}

#[inline(never)]
fn start_tasks(spawner: Spawner) {
    if let Ok(token) = sensor_task(7) {
        let _ = spawner.spawn(token);
    }
    if let Ok(token) = monitor_task(4) {
        let _ = spawner.spawn(token);
    }
}

#[embassy_executor::task]
async fn app_main(spawner: Spawner) {
    start_tasks(spawner);
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    let executor = EXECUTOR.init(Executor::new());
    executor.run(|spawner| {
        if let Ok(token) = app_main(spawner) {
            let _ = spawner.spawn(token);
        }
    })
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        unsafe {
            core::arch::asm!("wfi", options(nomem, nostack));
        }
    }
}
