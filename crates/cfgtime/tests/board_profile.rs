//! Board-profile integration coverage on the `AArch64` bare-metal ISR example image.

mod support;

use std::collections::BTreeMap;

use cfgtime::analysis::{AnalysisOptions, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::ProgramCfg;
use cfgtime::loader;
use cfgtime_schema::{BlockId, FrequencySource};

#[test]
#[allow(clippy::too_many_lines)]
fn applies_board_profile_timing_and_provenance() {
    let elf =
        support::repo_file("examples/aarch64-baremetal-isr/artifacts/aarch64-baremetal-isr.elf");
    let profile_path = support::repo_file("examples/profiles/aarch64-baremetal-isr.toml");
    let image = loader::load(&elf).expect("example ELF must load");
    let profile = BoardProfile::load(&profile_path).expect("example profile must load");
    let base = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            cpu: Some("aarch64-bounded".to_owned()),
            ..AnalysisOptions::default()
        },
    )
    .expect("default analysis must succeed");
    let profiled = analyze_with_cfg(
        &image,
        &AnalysisOptions {
            board_profile: Some(profile.clone()),
            ..AnalysisOptions::default()
        },
    )
    .expect("profiled analysis must succeed");
    profiled
        .cfg
        .ensure_valid()
        .expect("profiled CFG must validate");
    base.cfg.ensure_valid().expect("default CFG must validate");

    let timing = profiled.cfg.timing.as_ref().expect("CFG timing metadata");
    let model = timing.models.first().expect("timing model");
    assert_eq!(
        model
            .params
            .extras
            .get("board_profile_id")
            .map(String::as_str),
        Some(profile.id())
    );
    assert_eq!(
        model
            .params
            .extras
            .get("board_profile_sha256")
            .map(String::as_str),
        profile.sha256()
    );
    assert_eq!(model.params.flash_wait_states, Some(1));
    assert_eq!(
        model
            .params
            .extras
            .get("board_profile_instruction_cost_overrides")
            .map(String::as_str),
        Some("1")
    );

    let core = timing
        .frequency_domains
        .iter()
        .find(|domain| domain.id.as_str() == "clk:core")
        .expect("core frequency domain");
    assert_eq!(core.hz, 400_000_000);
    assert_eq!(core.source, FrequencySource::BoardProfile);
    assert_eq!(
        timing
            .default_frequency_domain
            .as_ref()
            .map(cfgtime_schema::FrequencyDomainId::as_str),
        Some("clk:core")
    );

    assert!(
        profiled
            .cfg
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "timing-board-profile"),
        "profile provenance diagnostic"
    );
    assert!(
        profiled
            .cfg
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "frequency-from-board-profile"),
        "frequency provenance diagnostic"
    );
    assert!(
        !profiled
            .cfg
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "timing-unknown-instruction"),
        "example instructions are all recognized"
    );

    let base_costs = block_costs(&base.cfg);
    let mut saw_higher_cost = false;
    let mut saw_cycles = false;
    for function in &profiled.cfg.functions {
        for node in function.cfg.blocks_by_address.values() {
            let block = &function.cfg.graph[*node];
            let Some(cycles) = block.cycles else {
                continue;
            };
            saw_cycles = true;
            if let Some(base_cycles) = base_costs.get(&block.id) {
                assert!(
                    cycles.min >= *base_cycles,
                    "profile fetch costs must not lower block {}",
                    block.id
                );
                saw_higher_cost |= cycles.min > *base_cycles;
            }
        }
    }
    assert!(
        saw_higher_cost,
        "profile fetch costs must change at least one block"
    );
    assert!(saw_cycles, "profile clock must produce block cycle costs");
    let core = timing
        .frequency_domains
        .iter()
        .find(|domain| domain.id.as_str() == "clk:core")
        .expect("core frequency domain");
    assert_eq!(core.hz, 400_000_000);
}

fn block_costs(program: &ProgramCfg) -> BTreeMap<BlockId, f64> {
    let mut costs = BTreeMap::new();
    for function in &program.functions {
        for node in function.cfg.blocks_by_address.values() {
            let block = &function.cfg.graph[*node];
            if let Some(cycles) = block.cycles {
                costs.insert(block.id.clone(), cycles.min);
            }
        }
    }
    costs
}
