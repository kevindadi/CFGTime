CARGO ?= cargo
TARGET ?= riscv64gc-unknown-none-elf

.PHONY: all clean

all:
	$(CARGO) build --profile analysis --target $(TARGET)
	cp target/$(TARGET)/analysis/rust-static-trait firmware.elf

clean:
	rm -rf target
