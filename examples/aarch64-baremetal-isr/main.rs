#![no_std]
#![no_main]

use core::arch::global_asm;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicU32, Ordering};

static IRQ_COUNTER: AtomicU32 = AtomicU32::new(0);
static LAST_SENSOR: AtomicU32 = AtomicU32::new(0);

global_asm!(
    ".section .init, \"ax\"",
    ".globl _start",
    ".type _start, @function",
    "_start:",
    "    adrp x0, _stack_top",
    "    add x0, x0, :lo12:_stack_top",
    "    mov sp, x0",
    "    adrp x1, _vectors",
    "    add x1, x1, :lo12:_vectors",
    "    msr vbar_el1, x1",
    "    isb",
    "    bl main",
    "1:",
    "    wfi",
    "    b 1b",
    ".section .vectors, \"ax\"",
    ".balign 2048",
    ".globl _vectors",
    "_vectors:",
    "    b sync_exception_handler",
    "    .balign 128",
    "    b irq_handler",
    "    .balign 128",
    "    b sync_exception_handler",
    "    .balign 128",
    "    b sync_exception_handler",
    "    .balign 128",
);

#[inline(never)]
fn delay(ticks: u32) {
    for _ in 0..ticks {
        core::hint::spin_loop();
    }
}

#[inline(never)]
fn sensor_step(input: u32) -> u32 {
    let mut acc = input;
    for step in 0..4u32 {
        acc = if acc & 1 == 0 {
            acc.wrapping_add(step + 5)
        } else {
            acc.wrapping_mul(3).wrapping_add(1)
        };
    }
    LAST_SENSOR.store(acc, Ordering::Relaxed);
    acc
}

#[unsafe(no_mangle)]
pub extern "C" fn irq_handler() {
    let count = IRQ_COUNTER.load(Ordering::Relaxed).wrapping_add(1);
    IRQ_COUNTER.store(count, Ordering::Relaxed);
    let _ = sensor_step(count);
}

#[unsafe(no_mangle)]
pub extern "C" fn sync_exception_handler() -> ! {
    loop {
        unsafe {
            core::arch::asm!("wfi", options(nomem, nostack));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    let mut seed = 1u32;
    loop {
        seed = sensor_step(seed);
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
