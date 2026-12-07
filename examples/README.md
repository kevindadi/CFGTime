# CFGTime examples

Each example is self-contained and generates a linked Rust `#![no_std]` ELF,
program CFG JSON, Graphviz DOT/SVG, Mermaid output and a colored loader-backed
ELF layout under its `artifacts/` directory. The AArch64 example also includes a
multi-root system CFG that retains the exception vectors and main path.

## Rust concurrency (RISC-V 32)

[`rust-concurrency/`](rust-concurrency/README.md) is a `#![no_std]`
RISC-V 32 (`riscv32imac-unknown-none-elf`) Embassy image. It exercises
`embassy_executor::Spawner::spawn`, async task roots, inline DWARF recovery,
and `.trap` vector-table trap-handler roots. It uses the recommended `analysis`
Cargo profile (`-O1`, full DWARF, ThinLTO, `panic=abort`). Rust `std`, Tokio,
Rayon, crossbeam, async-std and smol are outside the supported `no_std` profile.

- [Executor CFG](rust-concurrency/artifacts/cfg-analysis-executor.svg)
- [Sensor-task CFG](rust-concurrency/artifacts/cfg-analysis-sensor.svg)

## AArch64 bare-metal interrupt and timing

[`aarch64-baremetal-isr/`](aarch64-baremetal-isr/README.md) is a freestanding
AArch64 (`aarch64-unknown-none`) image with a 2048-byte aligned `.vectors`
exception table, `sync_exception_handler`, `irq_handler`, bounded loop
`sensor_step`, and `aarch64-bounded` cycle/time estimates.

- [ISR CFG](aarch64-baremetal-isr/artifacts/cfg-isr.svg)
- [ELF Layout](aarch64-baremetal-isr/artifacts/elf-layout.mmd)

## Regenerate everything

```sh
make -C examples/rust-concurrency CARGO_FLAGS=--offline
make -C examples/aarch64-baremetal-isr CARGO_FLAGS=--offline
```

See [`docs/cfg-format.md`](../docs/cfg-format.md) for the program CFG document.
