ROOT ?= ../..
CARGO ?= cargo
DOT ?= dot
TARGET ?= aarch64-unknown-none
CPU ?= aarch64-bounded
FREQ ?= 400MHz

ANALYSIS_ELF := target/$(TARGET)/analysis/aarch64-baremetal-isr
ARTIFACT_ELF := artifacts/aarch64-baremetal-isr.elf

.PHONY: all elf artifacts check clean

all: elf artifacts

elf:
	$(CARGO) build --profile analysis --target $(TARGET)
	mkdir -p artifacts
	cp $(ANALYSIS_ELF) $(ARTIFACT_ELF)

artifacts: $(ARTIFACT_ELF)
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --format json -o artifacts/cfg-isr.json
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --format dot -o artifacts/cfg-isr.dot
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --format mermaid -o artifacts/cfg-isr.mmd
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --view elf --elf-max-insns 128 --format mermaid -o artifacts/elf-layout.mmd
	@if command -v $(DOT) >/dev/null 2>&1; then \
		$(DOT) -Tsvg artifacts/cfg-isr.dot -o artifacts/cfg-isr.svg; \
	fi

check: $(ARTIFACT_ELF)
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --format text

clean:
	rm -rf target
