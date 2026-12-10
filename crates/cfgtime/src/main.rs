#![allow(missing_docs)]

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use cfgtime::analysis::{AnalysisOptions, AnalysisOutput, PathAnalysis, analyze_with_cfg};
use cfgtime::board_profile::BoardProfile;
use cfgtime::cfg::{self, CfgFunction, ProgramCfg};
use cfgtime::elf_view;
use cfgtime::loader::{self, Image};
use cfgtime::passes;
use cfgtime::ptpn_bridge::{self, AllocationObjective, PtpnPlanOptions, PtpnVerifyOptions};
use cfgtime::tdg::{self, TdgExportOptions, TimeUnit};
use cfgtime::text_report;
use cfgtime::timing::parse_frequency;
use clap::{Parser, ValueEnum};

#[derive(Debug, Parser)]
#[allow(clippy::struct_excessive_bools)]
#[command(
    name = "cfgtime",
    version,
    about = "CFG-first static timing and WCET analysis for Rust no_std ELF images"
)]
struct Cli {
    /// Input ELF image (keep symbols in the analysis build). Required unless
    /// --list-passes is used.
    input: Option<PathBuf>,

    /// CPU/timing model, e.g. riscv32, riscv64, riscv32-bounded,
    /// riscv64-bounded, aarch64, aarch64-bounded or x86-64. Generic RISC-V is
    /// auto-detected; statistical AArch64/x86-64 and bounded AArch64/RISC-V
    /// models must be requested explicitly.
    #[arg(long)]
    cpu: Option<String>,

    /// Board timing profile (TOML or JSON). Supplies the CPU model, clocks,
    /// memory fetch costs and instruction-cost overrides.
    #[arg(long, value_name = "PATH")]
    board_profile: Option<PathBuf>,

    /// External F4 `.ff` or FFX flow-fact file; may be repeated. Requires a
    /// board profile with a [wcet] section.
    #[arg(long, value_name = "PATH", action = clap::ArgAction::Append)]
    flowfacts: Vec<PathBuf>,

    /// List the compile-time analysis pass plan and exit. If --board-profile is
    /// supplied, optional passes enabled by that profile are marked as such.
    #[arg(long, conflicts_with = "print_default_profile")]
    list_passes: bool,

    /// Print a complete, safe-default TOML board profile for --cpu and exit.
    /// Board-specific sections are commented examples and stay disabled unless
    /// enabled explicitly.
    #[arg(long, conflicts_with = "list_passes")]
    print_default_profile: bool,

    /// Core frequency, e.g. 168MHz or 168000000. Enables wall-clock times and
    /// overrides the board profile's core clock.
    #[arg(long)]
    freq: Option<String>,

    /// WCET path-analysis backend when the board profile enables [wcet].
    #[arg(long, value_enum, default_value = "longest-path")]
    path_analysis: PathAnalysisArg,

    /// Fail unless every execution root has a bounded WCET result. Use this
    /// for certification-style runs; partial and unbounded results are rejected.
    #[arg(long)]
    require_safe: bool,

    /// Output format. Defaults to json; --view elf defaults to mermaid.
    #[arg(long, value_enum)]
    format: Option<OutputFormat>,

    /// Graph view: the program CFG, the loaded ELF layout, or a
    /// `PrioritizedTPN` Timed Dependency Graph (`tdg`).
    #[arg(long, value_enum, default_value_t = View::Cfg)]
    view: View,

    /// Populate `"wcet_kind": "pending"` task nodes in an existing
    /// `PrioritizedTPN` TDG JSON template using analyzed ELF timing bounds.
    #[arg(long, value_name = "PATH")]
    populate_tdg: Option<PathBuf>,

    /// Expand multi-state `async fn` / Embassy `Future::poll` machines into
    /// sequential per-step TDG task nodes when exporting or verifying TDG JSON.
    #[arg(long)]
    expand_async_steps: bool,

    /// Run end-to-end `CFGTime -> TDG -> PrioritizedTPN` schedulability and
    /// response-time verification and print an attributed verification report.
    #[arg(long)]
    verify_system: bool,

    /// Run `CFGTime -> TDG -> PrioritizedTPN allocate` multi-core Pareto
    /// allocation search and print an attributed core mapping report.
    #[arg(long, conflicts_with = "verify_system")]
    plan_system: bool,

    /// Pareto allocation objective passed to `ptpn allocate` (requires
    /// `--plan-system`).
    #[arg(long, value_enum, requires = "plan_system")]
    objective: Option<AllocationObjectiveArg>,

    /// Maximum candidate allocations evaluated by `ptpn allocate` (requires
    /// `--plan-system`).
    #[arg(long, value_name = "N", requires = "plan_system")]
    max_candidates: Option<usize>,

    /// Override CPU core count for multi-core `--plan-system` allocation
    /// search, expanding task `allowed_cores` to `0..N` (requires
    /// `--plan-system`).
    #[arg(long, value_name = "N", requires = "plan_system")]
    num_cpus: Option<u32>,

    /// Explicit path to the `PrioritizedTPN` `ptpn` executable (requires
    /// `--verify-system` or `--plan-system`). Falls back to `PTPN_BIN` and
    /// `PATH`.
    #[arg(long, value_name = "PATH")]
    ptpn_bin: Option<PathBuf>,

    /// Override preemption recovery cost (in `--time-unit`) passed to
    /// `ptpn analyze --recovery-cost` (requires `--verify-system`). Defaults to
    /// quantized `CRPD` `max_recovery_cost_cycles` when available.
    #[arg(long, value_name = "N", requires = "verify_system")]
    recovery_cost: Option<u64>,

    /// Integer time unit for `PrioritizedTPN` TDG export/population (`cycles`,
    /// `ns`, `us`, or `ms`). Defaults to `ns` when frequency is known, else
    /// `cycles`.
    #[arg(long, value_enum)]
    time_unit: Option<TimeUnitArg>,

    /// Select one function for CFG output by name, symbol, task alias, or 0x
    /// address. Task names map to their task entry function.
    #[arg(long, conflicts_with = "all_functions")]
    function: Option<String>,

    /// Export CFGs for every analyzed function, including functions not
    /// reachable from any execution root.
    #[arg(long, conflicts_with = "function")]
    all_functions: bool,

    /// Export only functions reachable from ROOT through calls and spawn
    /// annotations. ROOT may be a function name, task alias, symbol, or 0x
    /// address. Without this flag the CFG uses all asynchronous execution
    /// roots: main, startup, ISR vectors, tasks and callbacks.
    #[arg(
        long,
        value_name = "NAME|0xADDR",
        conflicts_with_all = ["function", "all_functions"]
    )]
    reachable_from: Option<String>,

    /// Do not stop call-graph expansion at panic/format/compiler-builtins and
    /// drop-glue boundaries in CFG reachability.
    #[arg(long)]
    no_prune_runtime: bool,

    /// Omit concrete instructions from CFG JSON, text and DOT/Mermaid labels.
    #[arg(long)]
    no_cfg_instructions: bool,

    /// Output file. Use '-' or omit for stdout.
    #[arg(long, short)]
    output: Option<PathBuf>,

    /// Maximum diagnostics retained in the CFG (default 500).
    #[arg(long, default_value_t = 500)]
    max_diagnostics: usize,

    /// Maximum instructions rendered per executable section by --view elf
    /// (0 = unlimited).
    #[arg(
        long,
        value_name = "N",
        default_value_t = elf_view::DEFAULT_MAX_INSTRUCTIONS_PER_SECTION
    )]
    elf_max_insns: usize,

    /// Print a summary and diagnostics count to stderr.
    #[arg(long)]
    verbose: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Json,
    Text,
    Dot,
    Mermaid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PathAnalysisArg {
    LongestPath,
    Ipet,
}

impl From<PathAnalysisArg> for PathAnalysis {
    fn from(value: PathAnalysisArg) -> Self {
        match value {
            PathAnalysisArg::LongestPath => Self::LongestPath,
            PathAnalysisArg::Ipet => Self::Ipet,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum TimeUnitArg {
    Cycles,
    Ns,
    Us,
    Ms,
}

impl From<TimeUnitArg> for TimeUnit {
    fn from(value: TimeUnitArg) -> Self {
        match value {
            TimeUnitArg::Cycles => Self::Cycles,
            TimeUnitArg::Ns => Self::Ns,
            TimeUnitArg::Us => Self::Us,
            TimeUnitArg::Ms => Self::Ms,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum AllocationObjectiveArg {
    #[value(name = "max-wcrt")]
    Wcrt,
    #[value(name = "max-utilization")]
    Utilization,
    #[value(name = "max-load")]
    Load,
}

impl From<AllocationObjectiveArg> for AllocationObjective {
    fn from(value: AllocationObjectiveArg) -> Self {
        match value {
            AllocationObjectiveArg::Wcrt => Self::MaxWcrt,
            AllocationObjectiveArg::Utilization => Self::MaxUtilization,
            AllocationObjectiveArg::Load => Self::MaxLoad,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum View {
    Cfg,
    #[value(alias = "loader")]
    Elf,
    Tdg,
}

fn select_cfg_functions<'a>(
    cli: &Cli,
    program: &'a ProgramCfg,
    image: &Image,
) -> std::result::Result<Vec<&'a CfgFunction>, String> {
    if let Some(selector) = cli.function.as_deref() {
        program.select(Some(selector))
    } else if cli.all_functions {
        Ok(program.functions.iter().collect())
    } else if let Some(root) = cli.reachable_from.as_deref() {
        program.reachable_from_with_pruning(root, !cli.no_prune_runtime)
    } else {
        Ok(program.reachable_from_system(image, !cli.no_prune_runtime))
    }
}

fn render_view(
    cli: &Cli,
    analysis: &AnalysisOutput,
    cfg_functions: &[&CfgFunction],
    format: OutputFormat,
) -> Result<String> {
    let include_cfg_instructions = !cli.no_cfg_instructions;
    let rendered = match cli.view {
        View::Cfg => match format {
            OutputFormat::Json => {
                cfg::render_json_selected(&analysis.cfg, cfg_functions, include_cfg_instructions)
                    .map_err(anyhow::Error::msg)?
            }
            OutputFormat::Text => text_report::render_text_selected(
                &analysis.cfg,
                cfg_functions,
                include_cfg_instructions,
            ),
            OutputFormat::Dot => {
                cfg::render_dot_selected(&analysis.cfg, cfg_functions, include_cfg_instructions)
            }
            OutputFormat::Mermaid => {
                cfg::render_mermaid_selected(&analysis.cfg, cfg_functions, include_cfg_instructions)
            }
        },
        View::Elf => unreachable!("ELF view is rendered before analysis"),
        View::Tdg => unreachable!("TDG view is rendered directly after analysis"),
    };
    Ok(rendered)
}

fn write_rendered(cli: &Cli, rendered: &str) -> Result<()> {
    let to_stdout = cli
        .output
        .as_deref()
        .is_none_or(|path| path == Path::new("-"));
    if to_stdout {
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(rendered.as_bytes())
            .context("failed to write stdout")?;
        if !rendered.ends_with('\n') {
            stdout.write_all(b"\n").context("failed to write stdout")?;
        }
    } else if let Some(path) = &cli.output {
        std::fs::write(path, rendered.as_bytes())
            .with_context(|| format!("failed to write {}", path.display()))?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.print_default_profile {
        let Some(cpu) = cli.cpu.as_deref() else {
            anyhow::bail!("--print-default-profile requires --cpu");
        };
        let rendered = BoardProfile::default_profile_template(cpu)
            .map_err(|error| anyhow::Error::msg(error.to_string()))?;
        write_rendered(&cli, &rendered)?;
        return Ok(());
    }

    let board_profile = cli
        .board_profile
        .as_deref()
        .map(BoardProfile::load)
        .transpose()
        .context("failed to load board profile")?;

    let path_analysis: PathAnalysis = cli.path_analysis.into();
    if cli.list_passes {
        let rendered = passes::render_plan(&passes::plan(board_profile.as_ref(), path_analysis));
        write_rendered(&cli, &rendered)?;
        return Ok(());
    }

    let Some(input) = cli.input.as_deref() else {
        anyhow::bail!("an input ELF is required unless --list-passes is used");
    };
    let frequency_hz = cli
        .freq
        .as_deref()
        .map(parse_frequency)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let format = cli.format.unwrap_or(match cli.view {
        View::Elf => OutputFormat::Mermaid,
        View::Cfg | View::Tdg => OutputFormat::Json,
    });
    let tdg_mode = cli.populate_tdg.is_some() || cli.view == View::Tdg;
    let verify_mode = cli.verify_system;
    let plan_mode = cli.plan_system;
    if cli.ptpn_bin.is_some() && !verify_mode && !plan_mode {
        anyhow::bail!("--ptpn-bin requires --verify-system or --plan-system");
    }
    if (verify_mode || plan_mode) && cli.view == View::Elf {
        anyhow::bail!("--verify-system and --plan-system cannot be combined with --view elf");
    }
    if cli.populate_tdg.is_some() && cli.view == View::Elf {
        anyhow::bail!("--populate-tdg cannot be combined with --view elf");
    }
    if cli.view == View::Elf
        && (cli.function.is_some()
            || cli.all_functions
            || cli.reachable_from.is_some()
            || cli.no_prune_runtime
            || cli.no_cfg_instructions
            || cli.require_safe
            || !cli.flowfacts.is_empty()
            || cli.time_unit.is_some())
    {
        anyhow::bail!(
            "--function, --all-functions, --reachable-from, --no-prune-runtime, --no-cfg-instructions, --require-safe, --flowfacts and --time-unit are not supported with --view elf"
        );
    }
    if (tdg_mode || verify_mode || plan_mode)
        && (cli.function.is_some()
            || cli.all_functions
            || cli.reachable_from.is_some()
            || cli.no_prune_runtime
            || cli.no_cfg_instructions)
    {
        anyhow::bail!(
            "--function, --all-functions, --reachable-from, --no-prune-runtime and --no-cfg-instructions are only supported with --view cfg"
        );
    }
    if (verify_mode || plan_mode) && !matches!(format, OutputFormat::Json | OutputFormat::Text) {
        anyhow::bail!(
            "--verify-system and --plan-system only support --format json or --format text"
        );
    }
    if tdg_mode && !verify_mode && !plan_mode && format != OutputFormat::Json {
        anyhow::bail!("TDG export and --populate-tdg only support --format json");
    }
    if cli.time_unit.is_some() && !tdg_mode && !verify_mode && !plan_mode {
        anyhow::bail!(
            "--time-unit is only supported with --view tdg, --populate-tdg, --verify-system, or --plan-system"
        );
    }
    let image =
        loader::load(input).with_context(|| format!("failed to load {}", input.display()))?;
    if cli.view == View::Elf {
        if board_profile.is_some() {
            anyhow::bail!("--board-profile is only supported for CFG analysis");
        }
        if format != OutputFormat::Mermaid {
            anyhow::bail!("--view elf currently supports only --format mermaid");
        }
        let rendered =
            elf_view::render_mermaid(&image, cli.elf_max_insns).map_err(anyhow::Error::msg)?;
        write_rendered(&cli, &rendered)?;
        if cli.verbose {
            let destination = cli
                .output
                .as_ref()
                .map_or_else(|| "stdout".to_owned(), |path| path.display().to_string());
            eprintln!(
                "{} segments, {} sections, {} symbols -> {destination}",
                image.segments.len(),
                image
                    .sections
                    .iter()
                    .filter(|section| section.alloc)
                    .count(),
                image.symbols.len()
            );
        }
        return Ok(());
    }
    let options = AnalysisOptions {
        cpu: cli.cpu.clone(),
        board_profile: board_profile.clone(),
        frequency_hz,
        max_diagnostics: cli.max_diagnostics,
        path_analysis,
        require_safe: cli.require_safe,
        flow_fact_paths: cli.flowfacts.clone(),
        ..AnalysisOptions::default()
    };
    let analysis = analyze_with_cfg(&image, &options).context("analysis failed")?;
    if verify_mode {
        let tdg_json = build_tdg_json_for_cli(&cli, input, &analysis.cfg, board_profile.as_ref())?;
        let freq_hz = tdg::program_frequency_hz(&analysis.cfg);
        let unit = tdg::resolve_time_unit(cli.time_unit.map(Into::into), freq_hz)
            .map_err(anyhow::Error::msg)?;
        let (recovery_cost, recovery_cost_source) = if let Some(explicit) = cli.recovery_cost {
            (explicit, "cli")
        } else if let Some(crpd) = &analysis.cfg.crpd
            && crpd.max_recovery_cost_cycles > 0
        {
            (
                tdg::quantize_recovery_cost(crpd.max_recovery_cost_cycles, freq_hz, unit)
                    .map_err(anyhow::Error::msg)?,
                "crpd",
            )
        } else {
            (0, "none")
        };

        let ptpn_bin = ptpn_bridge::resolve_ptpn_binary(cli.ptpn_bin.as_deref())
            .map_err(anyhow::Error::msg)?;
        let report = ptpn_bridge::verify_tdg_with_ptpn(
            &tdg_json,
            &analysis.cfg,
            &PtpnVerifyOptions {
                ptpn_bin,
                recovery_cost,
                max_states: None,
                time_unit: unit,
            },
            recovery_cost_source,
        )
        .map_err(anyhow::Error::msg)?;

        let rendered = match format {
            OutputFormat::Json => ptpn_bridge::render_json(&report).map_err(anyhow::Error::msg)?,
            OutputFormat::Text => ptpn_bridge::render_text(&report),
            OutputFormat::Dot | OutputFormat::Mermaid => {
                unreachable!("validated --verify-system format")
            }
        };
        write_rendered(&cli, &rendered)?;
        if !report.schedulable {
            anyhow::bail!(
                "system verification reported unschedulable TDG (deadline_misses={}, deadlock_states={})",
                report.deadline_misses,
                report.deadlock_states
            );
        }
        return Ok(());
    }
    if plan_mode {
        let tdg_json = build_tdg_json_for_cli(&cli, input, &analysis.cfg, board_profile.as_ref())?;
        let freq_hz = tdg::program_frequency_hz(&analysis.cfg);
        let unit = tdg::resolve_time_unit(cli.time_unit.map(Into::into), freq_hz)
            .map_err(anyhow::Error::msg)?;
        let ptpn_bin = ptpn_bridge::resolve_ptpn_binary(cli.ptpn_bin.as_deref())
            .map_err(anyhow::Error::msg)?;
        let report = ptpn_bridge::plan_tdg_with_ptpn(
            &tdg_json,
            &analysis.cfg,
            &PtpnPlanOptions {
                ptpn_bin,
                objective: cli
                    .objective
                    .map_or(AllocationObjective::MaxWcrt, Into::into),
                max_candidates: cli.max_candidates,
                require_certified_wcet: cli.require_safe,
                num_cpus: cli.num_cpus,
                time_unit: unit,
            },
        )
        .map_err(anyhow::Error::msg)?;

        let rendered = match format {
            OutputFormat::Json => {
                ptpn_bridge::render_plan_json(&report).map_err(anyhow::Error::msg)?
            }
            OutputFormat::Text => ptpn_bridge::render_plan_text(&report),
            OutputFormat::Dot | OutputFormat::Mermaid => {
                unreachable!("validated --plan-system format")
            }
        };
        write_rendered(&cli, &rendered)?;
        if !report.feasible {
            anyhow::bail!(
                "multi-core allocation planning found no feasible assignment (reason={})",
                report.reason.as_deref().unwrap_or("infeasible")
            );
        }
        return Ok(());
    }
    if tdg_mode {
        let rendered = build_tdg_json_for_cli(&cli, input, &analysis.cfg, board_profile.as_ref())?;
        write_rendered(&cli, &rendered)?;
        return Ok(());
    }
    let cfg_functions =
        select_cfg_functions(&cli, &analysis.cfg, &image).map_err(anyhow::Error::msg)?;

    let rendered = render_view(&cli, &analysis, &cfg_functions, format)?;
    write_rendered(&cli, &rendered)?;

    if cli.verbose {
        let destination = cli
            .output
            .as_ref()
            .map_or_else(|| "stdout".to_owned(), |path| path.display().to_string());
        let blocks: usize = cfg_functions
            .iter()
            .map(|function| function.cfg.blocks_by_address.len())
            .sum();
        let selected: std::collections::BTreeSet<_> =
            cfg_functions.iter().map(|function| &function.id).collect();
        let scoped_diagnostics = analysis
            .cfg
            .diagnostics
            .iter()
            .filter(|diagnostic| {
                diagnostic
                    .function
                    .as_ref()
                    .is_none_or(|function| selected.contains(function))
            })
            .count();
        let omitted = analysis
            .cfg
            .diagnostics
            .len()
            .saturating_sub(scoped_diagnostics);
        eprintln!(
            "{} functions, {} CFG blocks, {} diagnostics ({} image-wide diagnostics omitted) -> {destination}",
            cfg_functions.len(),
            blocks,
            scoped_diagnostics,
            omitted
        );
    }
    Ok(())
}

fn build_tdg_json_for_cli(
    cli: &Cli,
    input: &Path,
    program: &ProgramCfg,
    board_profile: Option<&BoardProfile>,
) -> Result<String> {
    let artifact_label = input
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_owned);
    let tdg_options = TdgExportOptions {
        time_unit: cli.time_unit.map(Into::into),
        artifact_label,
        expand_async_steps: cli.expand_async_steps,
    };
    if let Some(template_path) = cli.populate_tdg.as_deref() {
        let template_json = std::fs::read_to_string(template_path)
            .with_context(|| format!("failed to read TDG template {}", template_path.display()))?;
        tdg::populate_tdg_json(&template_json, program, &tdg_options).map_err(anyhow::Error::msg)
    } else {
        tdg::export_tdg_json(program, board_profile, &tdg_options).map_err(anyhow::Error::msg)
    }
}
