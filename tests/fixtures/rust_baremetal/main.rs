#![no_std]
#![no_main]

use core::arch::global_asm;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicU64, Ordering};

static RING_BUFFER: [AtomicU64; 4] = [
    AtomicU64::new(1),
    AtomicU64::new(2),
    AtomicU64::new(3),
    AtomicU64::new(4),
];

global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    la sp, _stack_top",
    "    la t0, _trap_vectors",
    "    csrw mtvec, t0",
    "    call main",
    "1:",
    "    wfi",
    "    j 1b",
    ".section .trap, \"ax\"",
    ".balign 4",
    ".globl _trap_vectors",
    "_trap_vectors:",
    "    j trap_handler",
);

#[inline(never)]
fn delay(ticks: u64) {
    for _ in 0..ticks {
        core::hint::spin_loop();
    }
}

#[inline(never)]
fn sensor_task(seed: u64) -> u64 {
    let mut acc = seed;
    for slot in &RING_BUFFER {
        let prev = slot.load(Ordering::Relaxed);
        let next = if (prev ^ acc) & 1 == 0 {
            prev.wrapping_add(acc).wrapping_add(7)
        } else {
            prev.wrapping_mul(3).wrapping_add(1)
        };
        slot.store(next, Ordering::Relaxed);
        acc = acc.wrapping_add(next);
    }
    delay(2);
    acc
}

#[unsafe(no_mangle)]
pub extern "C" fn trap_handler() {
    let _ = sensor_task(0x11);
}

#[unsafe(no_mangle)]
pub extern "C" fn Default_Handler() -> ! {
    loop {
        unsafe {
            core::arch::asm!("wfi", options(nomem, nostack));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    let mut sample = 5u64;
    loop {
        sample = sensor_task(sample);
        delay(8);
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        unsafe {
            core::arch::asm!("wfi", options(nomem, nostack));
        }
    }
}
