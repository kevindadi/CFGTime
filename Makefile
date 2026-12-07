CARGO ?= cargo
FIXTURE_DIR := tests/fixtures/rust_baremetal
FIXTURE_ELF := $(FIXTURE_DIR)/firmware.elf
ALLOC_FIXTURE_DIR := tests/fixtures/rust_alloc_trait
STATIC_TRAIT_FIXTURE_DIR := tests/fixtures/rust_static_trait

.PHONY: test lint fuzz fuzz-seed fixture alloc-fixture static-trait-fixture examples analyze-fixture analyze-cfg-fixture analyze-elf-fixture clean

test:
	$(CARGO) test --workspace

lint:
	$(CARGO) fmt --all --check
	$(CARGO) fmt --manifest-path fuzz/Cargo.toml -- --check
	$(CARGO) clippy --workspace --all-targets -- -D warnings

fuzz-seed:
	mkdir -p fuzz/corpus/elf_analysis
	cp examples/rust-concurrency/artifacts/rust-concurrency-analysis.elf \
		fuzz/corpus/elf_analysis/rust-concurrency.elf
	cp examples/aarch64-baremetal-isr/artifacts/aarch64-baremetal-isr.elf \
		fuzz/corpus/elf_analysis/aarch64-baremetal-isr.elf
	cp tests/fixtures/rust_alloc_trait/firmware.elf \
		fuzz/corpus/elf_analysis/rust-alloc-trait.elf
	cp tests/fixtures/rust_static_trait/firmware.elf \
		fuzz/corpus/elf_analysis/rust-static-trait.elf
	cp $(FIXTURE_ELF) \
		fuzz/corpus/elf_analysis/rust-baremetal.elf

fuzz: fuzz-seed
	cargo +nightly fuzz run elf_analysis -- -max_len=2097152

fixture:
	$(MAKE) -C $(FIXTURE_DIR)

alloc-fixture:
	$(MAKE) -C $(ALLOC_FIXTURE_DIR)

static-trait-fixture:
	$(MAKE) -C $(STATIC_TRAIT_FIXTURE_DIR)

examples:
	$(MAKE) -C examples/rust-concurrency
	$(MAKE) -C examples/aarch64-baremetal-isr

analyze-fixture: $(FIXTURE_ELF)
	$(CARGO) run -p cfgtime --bin cfgtime -- $(FIXTURE_ELF) --cpu riscv64-bounded --freq 100MHz --format json \
		--output /tmp/cfgtime-rust-baremetal.json --verbose

analyze-cfg-fixture: $(FIXTURE_ELF)
	$(CARGO) run -p cfgtime --bin cfgtime -- $(FIXTURE_ELF) --view cfg --format json \
		--function main --output /tmp/cfgtime-rust-baremetal-main.cfg.json --verbose
	$(CARGO) run -p cfgtime --bin cfgtime -- $(FIXTURE_ELF) --view cfg --format dot \
		--function main --output /tmp/cfgtime-rust-baremetal-main.dot --verbose

analyze-elf-fixture: $(FIXTURE_ELF)
	$(CARGO) run -p cfgtime --bin cfgtime -- $(FIXTURE_ELF) --view elf \
		--output /tmp/cfgtime-rust-baremetal-layout.mmd --verbose

$(FIXTURE_ELF):
	$(MAKE) -C $(FIXTURE_DIR)

clean:
	$(CARGO) clean
	rm -rf fuzz/target
	$(MAKE) -C $(FIXTURE_DIR) clean
	$(MAKE) -C $(ALLOC_FIXTURE_DIR) clean
	$(MAKE) -C $(STATIC_TRAIT_FIXTURE_DIR) clean
	$(MAKE) -C examples/rust-concurrency clean
	$(MAKE) -C examples/aarch64-baremetal-isr clean
