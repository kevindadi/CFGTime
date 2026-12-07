ROOT ?= ../..
CARGO ?= cargo
DOT ?= dot
TARGET ?= riscv32imac-unknown-none-elf
CPU ?= riscv32-bounded
FREQ ?= 160MHz

ANALYSIS_ELF := target/$(TARGET)/analysis/rust-concurrency
ARTIFACT_ELF := artifacts/rust-concurrency-analysis.elf

.PHONY: all elf artifacts check clean

all: elf artifacts

elf:
	$(CARGO) build --profile analysis --target $(TARGET)
	mkdir -p artifacts
	cp $(ANALYSIS_ELF) $(ARTIFACT_ELF)

artifacts: $(ARTIFACT_ELF)
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from rust_concurrency::start_tasks --format json -o artifacts/cfg-analysis-main.json
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from rust_concurrency::start_tasks --format dot -o artifacts/cfg-analysis-main.dot
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from rust_concurrency::start_tasks --format mermaid -o artifacts/cfg-analysis-main.mmd
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from 'Executor>::run' --format json -o artifacts/cfg-analysis-executor.json
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from 'Executor>::run' --format dot -o artifacts/cfg-analysis-executor.dot
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from 'Executor>::run' --format mermaid -o artifacts/cfg-analysis-executor.mmd
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from sensor_task --format json -o artifacts/cfg-analysis-sensor.json
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from sensor_task --format dot -o artifacts/cfg-analysis-sensor.dot
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --view cfg --reachable-from sensor_task --format mermaid -o artifacts/cfg-analysis-sensor.mmd
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --view elf --elf-max-insns 128 --format mermaid -o artifacts/elf-layout-analysis.mmd
	@if command -v $(DOT) >/dev/null 2>&1; then \
		$(DOT) -Tsvg artifacts/cfg-analysis-main.dot -o artifacts/cfg-analysis-main.svg; \
		$(DOT) -Tsvg artifacts/cfg-analysis-executor.dot -o artifacts/cfg-analysis-executor.svg; \
		$(DOT) -Tsvg artifacts/cfg-analysis-sensor.dot -o artifacts/cfg-analysis-sensor.svg; \
	fi

check: $(ARTIFACT_ELF)
	$(CARGO) run --quiet --manifest-path $(ROOT)/Cargo.toml -p cfgtime -- $(ARTIFACT_ELF) --cpu $(CPU) --freq $(FREQ) --format text

clean:
	rm -rf target
