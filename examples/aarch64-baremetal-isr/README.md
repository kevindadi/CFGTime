# AArch64 Bare-Metal ISR Example (`no_std`)

Minimal bare-metal AArch64 (`aarch64-unknown-none`) Rust binary with a 2048-byte aligned `.vectors` exception table (`128`-byte entries), `irq_handler`, `sync_exception_handler`, bounded loop `sensor_step`, and `delay`.

## Build & Analyze

Requires the `aarch64-unknown-none` target (`rustup target add aarch64-unknown-none`):

```sh
make all
```

Or run directly with `cfgtime`:

```sh
cargo run -p cfgtime -- examples/aarch64-baremetal-isr/artifacts/aarch64-baremetal-isr.elf --board-profile examples/profiles/aarch64-baremetal-isr.toml --format text
```
