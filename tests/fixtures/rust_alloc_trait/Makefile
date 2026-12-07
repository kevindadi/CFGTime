CARGO ?= cargo
TARGET ?= aarch64-unknown-none

.PHONY: all clean

all:
	$(CARGO) build --profile analysis --target $(TARGET)
	cp target/$(TARGET)/analysis/rust-alloc-trait firmware.elf

clean:
	rm -rf target
