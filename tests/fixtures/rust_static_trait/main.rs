#![no_std]
#![no_main]

use core::arch::global_asm;
use core::hint::black_box;

global_asm!(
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

trait Handler: Sync {
    fn handle(&self) -> u32;
}

struct A;
impl Handler for A {
    #[inline(never)]
    fn handle(&self) -> u32 {
        1
    }
}

struct B;
impl Handler for B {
    #[inline(never)]
    fn handle(&self) -> u32 {
        2
    }
}

static HANDLERS: [&'static dyn Handler; 2] = [&A, &B];

#[inline(never)]
fn dispatch(index: usize) -> u32 {
    HANDLERS[index].handle()
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> ! {
    black_box(dispatch(black_box(1)));
    loop {
        core::hint::spin_loop();
    }
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
