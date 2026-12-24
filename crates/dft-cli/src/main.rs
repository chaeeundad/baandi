#[path = "crpa.rs"]
mod crpa;
#[path = "dielectric.rs"]
mod dielectric;
#[path = "nscf.rs"]
mod nscf;
mod refscf_check;
mod refscf_map;
#[path = "rpa.rs"]
mod rpa;
#[path = "subspace.rs"]
mod subspace;
mod transport;
#[path = "wannier.rs"]
mod wannier;
pub(crate) use dft_cli::{bands, checkpoint_io, dos};
#[path = "pseudo.rs"]
mod pseudo;
use clap::{Parser, Subcommand};
use dft_cli::{config::Config, grid_report};
use std::{path::PathBuf, process::ExitCode};

const ABOUT: &str = "BAANDI plane-wave Kohn-Sham DFT engine";
const LONG_ABOUT: &str = "BAANDI plane-wave Kohn-Sham DFT engine.

One program, VASP-style: run `baandi` in a directory that holds `input.toml`,
`baandi FILE.toml`, or `baandi -i FILE` and it runs the job selected by the
input's [task] table:

  [task]
  type = \"scf\"         # scf (default) | relax | cell-relax | md | phonon | bands | dos | nscf | workflow | negf-poisson-3d-model | negf
  # resume = true        # relax / cell-relax / md: continue from restart.json
  # checkpoint_dir = \"ck\" # nscf / rpa: per-k or per-q checkpoint units

Every job writes a live progress stream (progress.jsonl) and a lock
(baandi.lock) in its output directory ([output] directory, default results).
Running `baandi` again where a job is running, or `baandi watch [DIR]`, shows
its live state (SCF convergence, relaxation trajectory, timings, warnings) in
a terminal UI; `--plain` or a non-terminal stdout gives a text view.

The subcommands below remain as aliases of the same jobs (run = scf, relax,
bands, dos, nscf, workflow) and as utilities (validate, grid, convert, explain,
status, inspect-upf, pseudo, checkpoint, restart). See docs/cli.md, \"Running
and monitoring\".";

#[derive(Parser)]
#[command(name = "baandi", version, about = ABOUT, long_about = LONG_ABOUT)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Positional input TOML file alias (`baandi FILE.toml`, identical to `baandi -i FILE.toml`).
    #[arg(value_name = "INPUT_TOML")]
    input_file: Option<PathBuf>,
    /// Input file of the single entry (default: input.toml in the working directory).
    #[arg(short = 'i', long = "input")]
    input: Option<PathBuf>,
    /// Monitor: plain text view instead of the terminal UI.
    #[arg(long)]
    plain: bool,
    /// Do not write progress.jsonl / baandi.lock for this job.
    #[arg(long, global = true)]
    no_progress: bool,
}
#[derive(Subcommand)]
enum Command {
    /// Show the live (or final) state of a job from its progress.jsonl.
    Watch {
        /// Output directory of the job, or a directory holding input.toml (default: .).
        dir: Option<PathBuf>,
        /// Plain text view (also used when stdout is not a terminal).
        #[arg(long)]
        plain: bool,
        /// Print the current view once and exit.
        #[arg(long)]
        once: bool,
    },
    /// Compare fixed-potential output densities from QE's own input trajectory.
    RefscfMap(refscf_map::Arguments),
    /// Replay independent Broyden mixing against a QE density trajectory.
    RefscfCheck {
        input: PathBuf,
        #[arg(
            long,
            required_unless_present = "stop_to_verified",
            conflicts_with = "stop_to_verified"
        )]
        qe: Option<PathBuf>,
        /// Read a completed reference-driver results.json; no SCF or QE replay.
        #[arg(long)]
        stop_to_verified: bool,
        #[arg(long, default_value_t = 6)]
        steps: usize,
        #[arg(long, default_value_t = 1e-12)]
        atol: f64,
        #[arg(long, default_value_t = 1e-9)]
        rtol: f64,
    },
    /// Relax atomic positions (and optionally the cell) with forces from verified SCF states.
    Relax {
        input: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        resume: bool,
    },
    /// Run fixed-cell native Born-Oppenheimer molecular dynamics ([md.bomd], Phase 1A NVE).
    Md {
        input: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        resume: bool,
    },
    /// Compute harmonic phonons ([phonon]): central finite differences (default) or opt-in DFPT.
    Phonon {
        input: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        /// Opt-in: write supplemental observation-only `phonon_timings.json` to a newly created file after primary outputs (refuses existing paths without overwriting).
        #[arg(long)]
        timings: bool,
    },
    /// Validate a proposal and record an explicit review; never edits the input.
    PreflightReview {
        input: PathBuf,
        proposal: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        #[arg(long, value_enum, requires_all = ["output_dir", "actor", "reason"])]
        decision: Option<dft_cli::config::preflight::proposal::Decision>,
        #[arg(long, requires = "decision")]
        actor: Option<String>,
        #[arg(long, requires = "decision")]
        reason: Option<String>,
    },
    /// Save an iteration boundary or an evaluated result in checkpoint v1 format.
    Checkpoint {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 3)]
        iteration: usize,
        #[arg(long, value_enum, default_value_t = checkpoint_io::Kind::Exact)]
        kind: checkpoint_io::Kind,
    },
    /// Resume an exact checkpoint, or explicitly consume a warm-start artifact.
    Restart {
        input: PathBuf,
        checkpoint: PathBuf,
        output: PathBuf,
        #[arg(long)]
        warm: bool,
    },

    /// SCF followed by a fixed-density band path and portable plotting files.
    Bands {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// SCF followed by a many-band fixed-density solve ([nscf] table; R1):
    /// dense, Chebyshev or Davidson bands with certified residuals.
    Nscf {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Per-k nscf_bands_v1 checkpoint units; existing matching units are
        /// resumed (re-certified), mismatching units reject.
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
    },
    /// SCF followed by the optical-limit dielectric tensor ([response]
    /// table; R2): chi0 by the sum over states, eps_M with and without
    /// local fields on the imaginary axis.
    Dielectric {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// SCF followed by the RPA correlation energy ([response] and [rpa]
    /// tables; R3): ACFDT log det over the q mesh, q -> 0 direction
    /// average, cutoff-series extrapolation.
    Rpa {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Per-q E_c records (rpa_q_v1); matching records are resumed,
        /// mismatching records reject.
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
    },
    /// SCF followed by atomic-orbital subspace projection ([subspace] table;
    /// R4a): Loewdin orthonormalization, populations, subspace weights p_nk
    /// and Wigner-Seitz real-space hoppings H(R).
    Subspace {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// SCF followed by the constrained RPA tensors ([subspace] and [crpa]
    /// tables; R4B-CRPA): bare V and screened U on-site four-index tensors,
    /// Kanamori U, U', J and Hubbard averages (static or on the imaginary axis).
    Crpa {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// SCF followed by Wannier90 file export ([subspace] table; R4b): writes
    /// <seedname>.win, .eig, .amn and .mmn with automatic B1 neighbor shells
    /// or an optional external .nnkp file.
    WannierExport {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Wannier90 seedname (overrides [subspace].seedname; default "baandi").
        #[arg(long)]
        seedname: Option<String>,
        /// Optional external <seedname>.nnkp neighbor list from `wannier90.x -pp`.
        #[arg(long)]
        nnkp: Option<PathBuf>,
    },
    /// SCF followed by a weighted fixed-density Gaussian density of states.
    Dos {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Bulk CRTA transport from SCF or an explicit MgO O 2p subspace export
    /// ([transport] table). Outputs sigma/tau, Seebeck S, and
    /// kappa_e/tau 3x3 tensors as CSV and JSON. Default quadrature is
    /// tricubic_hermite (qualified for tested 3D non-magnetic NC pure-PW fixed-mu
    /// bcc Na and n-type MgO only); direct is diagnostic/unconverged opt-in only.
    Transport {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Evaluation temperature(s) in Kelvin (repeatable; overrides [transport].temperatures_k).
        #[arg(long = "temperature", value_delimiter = ',')]
        temperatures_k: Vec<f64>,
        /// Chemical potential(s) in eV relative to mu_reference (repeatable; overrides [transport].mu_ev).
        #[arg(long = "mu", value_delimiter = ',', allow_hyphen_values = true)]
        mu_ev: Vec<f64>,
        /// Energy reference for --mu / [transport].mu_ev: "fermi" (uniquely resolved mu_0(T) under the selected quadrature; rejects wide-gap plateaus), "absolute", or "vbm".
        #[arg(long)]
        mu_reference: Option<String>,
        /// Optional JSON export of per-k NSCF eigenvalues and group velocities.
        #[arg(long)]
        export_bands: Option<PathBuf>,
        /// Use wannier_subspace with transport.hr for fixed 300 K p-type MgO.
        /// Brillouin-zone quadrature: "tricubic_hermite" (default; qualified route for tested 3D non-magnetic NC pure-PW fixed-mu bcc Na and n-type MgO only) or "direct" (diagnostic/unconverged uninterpolated sum; formula/same-grid reference only, NOT supported production accuracy).
        #[arg(long)]
        quadrature: Option<String>,
        /// Per-axis sub-cell subdivisions for tricubic_hermite quadrature (default 12; disallowed with direct).
        #[arg(long)]
        subgrid: Option<usize>,
    },
    /// Run or plan a shared typed multi-stage TOML workflow (demonstrator v1: SCF -> Bands and DOS).
    Workflow {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Comma-separated stage kinds (e.g. `scf,bands,dos`) when the input has no `[workflow]` table.
        #[arg(long, value_delimiter = ',')]
        stages: Option<Vec<String>>,
        /// Override certified SCF cache policy: `reuse` (default) or `off`.
        #[arg(long)]
        cache: Option<String>,
        /// Override immutable certified SCF artifact cache directory.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Validate and emit the normalized workflow plan without running SCF or NSCF.
        #[arg(long)]
        plan_only: bool,
        /// Emit the normalized workflow plan or final workflow result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run or plan a strictly model-only 3D self-consistent open-boundary Poisson-NEGF calculation (`[negf_poisson_3d_model]`).
    #[command(name = "negf-poisson-3d-model")]
    NegfPoisson3dModel {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Override zero-bias reference density cache policy: `off` (default) or `reuse`.
        #[arg(long)]
        cache: Option<String>,
        /// Override zero-bias reference density cache directory.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Validate and emit the normalized plan without running any solver.
        #[arg(long)]
        plan_only: bool,
        /// Emit the normalized plan or final result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Describe every input key (type, unit, default, allowed values, rules):
    /// a table, `--json` (JSON Schema draft 2020-12 with x-baandi annotations)
    /// or `--markdown` (docs/reference/input-keys.md).
    Schema {
        #[arg(long, conflicts_with = "markdown")]
        json: bool,
        #[arg(long)]
        markdown: bool,
        /// Only this top-level table (e.g. scf); not with --markdown.
        #[arg(long, conflicts_with = "markdown")]
        section: Option<String>,
    },
    /// Evaluate a unitless expression (15 significant digits).
    Eval {
        #[arg(allow_hyphen_values = true)]
        expression: String,
    },
    /// Convert energy, length or pressure (15 significant digits).
    Convert {
        #[arg(allow_hyphen_values = true)]
        value: String,
        from: String,
        to: String,
    },
    /// Run SCF and write reproducible output files (Classic by default).
    Run {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        #[arg(long, conflicts_with = "agent")]
        observe: bool,
        #[arg(long, conflicts_with = "observe")]
        agent: bool,
        /// JSONL mirror: '-' for stdout, or 'unix:/path' for a Unix datagram socket.
        #[arg(long)]
        events: Option<String>,
        /// Local proposal socket; defaults to OUTPUT/control/control.sock in agent mode.
        #[arg(long, requires = "agent")]
        control_socket: Option<PathBuf>,
    },
    /// Inspect the last durable event or the final results of a calculation.
    Status { calc: PathBuf },
    /// Explain a TOML configuration/preflight, or recorded calculation evidence.
    Explain { source: PathBuf },
    /// Inspect a UPF v2 NC pseudopotential and report strict support validation.
    InspectUpf {
        file: PathBuf,
        /// Hash-matched dataset provenance; never authorizes a calculation.
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Offline pseudopotential registry and verified cache.
    Pseudo {
        #[arg(long)]
        registry: Option<PathBuf>,
        #[command(subcommand)]
        command: pseudo::Command,
    },
    /// Full preflight including UPF identity and SCF controls; no SCF execution.
    #[command(alias = "check")]
    Validate {
        input: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        explain: bool,
    },
    /// Print cell, cutoff, basis counts and FFT dimensions.
    Grid { input: PathBuf },
    /// Run mean-field DFT-CES / DFT-CES2 QM<->MD coupling via runtime-loaded `liblammps` (ADR 0068).
    Ces {
        input: PathBuf,
        /// Optional external TOML config file declaring `[md.lammps].library_path` or `[lammps].library_path`.
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Prepare or verify pinned external shared libraries outside calculation runs (ADR 0068).
    Setup {
        #[command(subcommand)]
        command: dft_cli::setup::Command,
    },
    /// Compute zero-bias bulk NEGF transmission from a Wannier90 `*_hr.dat` Hamiltonian (Issue #222, P2a).
    NegfBulk(dft_cli::negf::NegfBulkArgs),
    /// Compute two-terminal device-junction NEGF transmission from separate lead & supercell `*_hr.dat` files (Issue #222, P2b).
    NegfDevice(Box<dft_cli::negf::NegfDeviceArgs>),
    /// Compute fixed-H (non-self-consistent) Landauer–Büttiker finite-bias I–V & dI/dV from verified P2b `*_hr.dat` files (Issue #222, P3).
    NegfIv(Box<dft_cli::negf::NegfIvArgs>),
    /// Internal single-entry dispatch target for `[task] type = "negf"` TOML workflows.
    #[command(hide = true)]
    NegfWorkflow { input: PathBuf },
    /// [Experimental] Run native KKR-ASA / single-site CPA fixed-potential DOS or experimental SCF (Issue #221).
    Kkr {
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        /// Validate input TOML and potential files without executing or writing output artifacts.
        #[arg(long)]
        validate_only: bool,
    },
    /// [Experimental] Fail-closed compatibility preflight audit for KKR/KKR-CPA decks and stock potentials (Issue #221).
    KkrPreflight {
        /// Directory containing `i_new`, `position.dat`, and optional stock potential files.
        deck_dir: PathBuf,
        /// Optional path to write the machine-readable JSON audit report (stdout if omitted).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Stock nspin=2 spin-channel projection policy: reject_split (default) | explicit_average | spin_up | spin_down.
        #[arg(long, default_value = "reject_split")]
        spin_policy: String,
        /// Stock radial grid resampling policy: reject_deficit (default) | explicit_constant_extension.
        #[arg(long, default_value = "reject_deficit")]
        resampling_policy: String,
        /// Explicit VWN variant declaration when deck specifies Exch-Corr. LDA Type = 1: vwn5 | vwn_rpa.
        #[arg(long)]
        vwn_variant: Option<String>,
    },
    /// [Experimental] Clean-room MuST ASA ASCII potential converter to native BAANDI CSV + receipt (Issue #221).
    KkrImportMust {
        /// One or more MuST ASA ASCII potential files (e.g., `Al_mt_v`, or `Cu_mt_v Ni_mt_v`).
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output directory for native BAANDI potential CSV(s) and `kkr_must_import_receipt.json`.
        #[arg(long)]
        output_dir: PathBuf,
        /// Optional validated MuST deck directory (`i_new` + `position.dat`) to bind and cross-check.
        #[arg(long)]
        deck: Option<PathBuf>,
        /// Explicit source energy unit (only `rydberg` is supported; fails closed on unknown values).
        #[arg(long, default_value = "rydberg")]
        source_unit: String,
        /// Explicit source potential quantity/gauge (only `r_times_v_total_ry` is supported).
        #[arg(long, default_value = "r_times_v_total_ry")]
        source_quantity: String,
        /// Opt-in flag allowing `nspin = 2` files ONLY when spin channels are strictly identical (`<= 1e-12 Ha`). Split magnetic files always fail closed.
        #[arg(long)]
        allow_identical_nspin2: bool,
    },
    /// [Experimental] Start a conversational BAANDI session or connect Claude/Gemini/Codex (CLI, Desktop, or Web).
    Hi(dft_cli::hi::HiArgs),
    /// [Experimental] Run the unified BAANDI MCP server (stdio or localhost Streamable HTTP).
    Mcp(dft_cli::hi::McpArgs),
    /// Internal detached background job worker spawned by `baandi mcp` (`start_job`).
    #[command(name = "_hi-worker", hide = true)]
    HiWorker(dft_cli::hi::WorkerArgs),
}
fn run(command: Command) -> Result<(), Box<dyn std::error::Error>> {
    match &command {
        Command::Watch { dir, plain, once } => {
            return dft_cli::monitor::watch(
                dir.as_deref().unwrap_or(std::path::Path::new(".")),
                *plain,
                *once,
            )
            .map_err(Into::into);
        }
        Command::RefscfMap(args) => return refscf_map::execute(args).map_err(Into::into),
        Command::RefscfCheck {
            input,
            qe,
            stop_to_verified,
            steps,
            atol,
            rtol,
        } => {
            if *stop_to_verified {
                return refscf_check::stop_to_verified(input).map_err(Into::into);
            }
            return refscf_check::execute(
                input,
                qe.as_deref().expect("clap requires --qe for replay"),
                *steps,
                refscf_check::Tolerance {
                    absolute: *atol,
                    relative: *rtol,
                },
            )
            .map_err(Into::into);
        }
        Command::Validate {
            input,
            json,
            explain,
        } => {
            if dft_cli::negf_poisson_3d::is_negf_poisson_3d_input(input) {
                return dft_cli::negf_poisson_3d::cli_validate(input, *json, *explain);
            }
            if let Ok(text) = std::fs::read_to_string(input)
                && matches!(
                    dft_cli::negf_workflow::parse_task_type(&text),
                    Ok(Some(ref t)) if t == dft_cli::negf_workflow::NEGF_TASK_TYPE
                )
            {
                let validated = dft_cli::negf_workflow::validate_workflow_file(input)?;
                if *json {
                    let (mode, run_names): (&str, Vec<&str>) = match &validated.document.negf {
                        dft_cli::negf_workflow::NegfSpec::Run(s) => {
                            ("run", s.runs.iter().map(|r| r.name()).collect())
                        }
                        dft_cli::negf_workflow::NegfSpec::Reuse(s) => {
                            ("reuse", s.runs.iter().map(|r| r.name()).collect())
                        }
                    };
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "valid": true,
                            "task": dft_cli::negf_workflow::NEGF_TASK_TYPE,
                            "mode": mode,
                            "scope": dft_cli::negf_workflow::WORKFLOW_SCOPE_TAG,
                            "work_dir": validated.work_dir,
                            "runs": run_names,
                        }))?
                    );
                } else {
                    println!("NEGF workflow valid: {}", input.display());
                }
                return Ok(());
            }
            return dft_cli::config::preflight::cli_check(input, *json, *explain);
        }
        Command::PreflightReview {
            input,
            proposal,
            output_dir,
            decision,
            actor,
            reason,
        } => {
            if let Some(decision) = decision {
                let path = dft_cli::config::preflight::proposal::record(
                    input,
                    proposal,
                    output_dir.as_deref().expect("clap requires output"),
                    *decision,
                    actor.as_deref().expect("clap requires actor"),
                    reason.as_deref().expect("clap requires reason"),
                )?;
                println!("Recorded {}; input unchanged", path.display());
                return Ok(());
            }
            return dft_cli::config::preflight::proposal::preview(input, proposal);
        }
        Command::Status { calc } => return dft_cli::inspect::status(calc),
        Command::Explain { source } => return dft_cli::inspect::explain(source),
        Command::Checkpoint {
            input,
            output,
            iteration,
            kind,
        } => return checkpoint_io::create(input, output, *iteration, *kind),
        Command::Restart {
            input,
            checkpoint,
            output,
            warm,
        } => return checkpoint_io::restart(input, checkpoint, output, *warm),
        Command::Ces {
            input,
            config,
            output_dir,
        } => {
            let result = dft_cli::ces::execute(&dft_cli::ces::CesRunOptions {
                input,
                external_config: config.as_deref(),
                output_dir_override: output_dir.as_deref(),
                user_config_override: None,
                cache_dir_override: None,
                exchange_mode_override: None,
                session_mode_override: None,
            });
            let summary = result?;
            if summary.mpi_rank == 0 {
                println!(
                    "DFT-CES ({}) finished: converged={} iterations={} mpi_ranks={} E_total={:.8} Ha output={}",
                    summary.mode.name(),
                    summary.converged,
                    summary.iterations,
                    summary.mpi_ranks,
                    summary.final_energies.e_ces_total_ha,
                    summary.output_dir.display()
                );
            }
            return Ok(());
        }
        Command::Setup { command } => return dft_cli::setup::execute(command),
        Command::NegfBulk(args) => return dft_cli::negf::execute_bulk(args).map_err(Into::into),
        Command::NegfDevice(args) => {
            return dft_cli::negf::execute_device(args).map_err(Into::into);
        }
        Command::NegfIv(args) => {
            return dft_cli::negf::execute_iv(args).map_err(Into::into);
        }
        _ => {}
    }
    if let Command::Pseudo { command, registry } = &command {
        return pseudo::execute(command, registry.as_deref());
    }
    if let Command::InspectUpf {
        file,
        json,
        manifest,
    } = &command
    {
        if *json {
            return pseudo::inspect_json(file, manifest.as_deref());
        }
        let report = pseudo::inspection_report(file, manifest.as_deref())?;
        println!(
            "SHA-256: {}\nHeader facts: {}\nLicense reference: {}\nQualification: {}",
            report["sha256"],
            report["header_facts"],
            report["license_reference"],
            report["qualification_status"]
        );
        for blocker in report["blockers"].as_array().into_iter().flatten() {
            println!(
                "Blocker: {}",
                blocker.as_str().unwrap_or("invalid metadata")
            );
        }
        let p = dft_upf::from_file(file)
            .map_err(|e| format!("{}: UNSUPPORTED or INVALID: {e}", file.display()))?;
        println!(
            "Element: {}\nz_valence: {}\nFunctional: {}\nType: NC",
            p.element(),
            p.z_valence(),
            p.functional()
        );
        println!(
            "Mesh: {} points, r = {} .. {} Bohr",
            p.mesh().r().len(),
            p.mesh().r()[0],
            p.mesh().r().last().unwrap()
        );
        println!("Projectors: {}", p.projectors().len());
        for (i, b) in p.projectors().iter().enumerate() {
            println!(
                "  {}: l={}, cutoff index={}",
                i + 1,
                b.l(),
                b.cutoff_index()
            );
        }
        println!(
            "D matrix: {} x {}, Ha, row-major {:?}",
            p.projectors().len(),
            p.projectors().len(),
            p.dij_hartree()
        );
        println!("Support: SUPPORTED (functional compatibility is decided by the engine)");
        return Ok(());
    }
    let input = match &command {
        Command::Validate { input, .. } | Command::Grid { input } => input,
        Command::Watch { .. }
        | Command::Status { .. }
        | Command::PreflightReview { .. }
        | Command::Explain { .. }
        | Command::Checkpoint { .. }
        | Command::Restart { .. }
        | Command::Ces { .. }
        | Command::Setup { .. }
        | Command::NegfBulk(_)
        | Command::NegfDevice(_)
        | Command::NegfIv(_)
        | Command::NegfWorkflow { .. }
        | Command::Eval { .. }
        | Command::Schema { .. }
        | Command::Pseudo { .. }
        | Command::InspectUpf { .. }
        | Command::Bands { .. }
        | Command::Nscf { .. }
        | Command::Dielectric { .. }
        | Command::Rpa { .. }
        | Command::Subspace { .. }
        | Command::Crpa { .. }
        | Command::WannierExport { .. }
        | Command::Dos { .. }
        | Command::Transport { .. }
        | Command::Workflow { .. }
        | Command::NegfPoisson3dModel { .. }
        | Command::Run { .. }
        | Command::Relax { .. }
        | Command::Md { .. }
        | Command::Phonon { .. }
        | Command::RefscfCheck { .. }
        | Command::RefscfMap(_)
        | Command::Convert { .. }
        | Command::Kkr { .. }
        | Command::KkrPreflight { .. }
        | Command::KkrImportMust { .. }
        | Command::Hi(_)
        | Command::Mcp(_)
        | Command::HiWorker(_) => {
            unreachable!()
        }
    };
    let text = std::fs::read_to_string(input)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", input.display())))?;
    let config = Config::parse_at(&text, input)?;
    let prepared = config.prepare()?;
    match command {
        Command::Validate { .. } => unreachable!(),
        Command::Watch { .. }
        | Command::Status { .. }
        | Command::PreflightReview { .. }
        | Command::Explain { .. }
        | Command::Checkpoint { .. }
        | Command::Restart { .. }
        | Command::Ces { .. }
        | Command::Setup { .. }
        | Command::NegfBulk(_)
        | Command::NegfDevice(_)
        | Command::NegfIv(_)
        | Command::NegfWorkflow { .. }
        | Command::Eval { .. }
        | Command::Schema { .. }
        | Command::Pseudo { .. }
        | Command::InspectUpf { .. }
        | Command::Bands { .. }
        | Command::Nscf { .. }
        | Command::Dielectric { .. }
        | Command::Rpa { .. }
        | Command::Subspace { .. }
        | Command::Crpa { .. }
        | Command::WannierExport { .. }
        | Command::Dos { .. }
        | Command::Transport { .. }
        | Command::Workflow { .. }
        | Command::NegfPoisson3dModel { .. }
        | Command::Run { .. }
        | Command::Relax { .. }
        | Command::Md { .. }
        | Command::Phonon { .. }
        | Command::RefscfCheck { .. }
        | Command::RefscfMap(_)
        | Command::Convert { .. }
        | Command::Kkr { .. }
        | Command::KkrPreflight { .. }
        | Command::KkrImportMust { .. }
        | Command::Hi(_)
        | Command::Mcp(_)
        | Command::HiWorker(_) => {
            unreachable!()
        }
        Command::Grid { .. } => print!("{}", grid_report(&config, &prepared)),
    }
    Ok(())
}
fn main() -> ExitCode {
    use dft_cli::run_config::launch;
    let main_entry = std::time::Instant::now();
    // MPI lives for the whole process; without feature `mpi` this is a one-rank stand-in.
    let universe = match dft_mpi::Universe::init() {
        Ok(u) => u,
        Err(e) => {
            eprintln!("error: MPI initialisation: {e}");
            return ExitCode::from(5);
        }
    };
    let mpi_ready = std::time::Instant::now();
    let world = universe.world();
    let cli = Cli::parse();
    // UX1 single entry: a bare invocation becomes the alias subcommand of the
    // input's [task] (or `watch` when a job is running there), so every later
    // step is the same as for the alias.
    let cli = match single_entry(cli, world.size() > 1) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let args_ready = std::time::Instant::now();
    // RUN-CONFIG: resolve the input file's [performance]/[profile] tables with
    // the environment (environment > input > default) and install them as the
    // process configuration before the first switch is read.
    if let Err(e) = dft_cli::run_config::install_for_input(input_of(cli.command())) {
        eprintln!("error: {e}");
        return ExitCode::from(1);
    }
    let config_ready = std::time::Instant::now();
    dft_cli::run::reference_launch_begin(main_entry, mpi_ready, args_ready, config_ready);
    launch::begin(main_entry, mpi_ready, args_ready, config_ready);
    match dft_numerics::switches::choice(dft_numerics::switches::Id::MPI_TREE) {
        "rd" => dft_mpi::set_tree_sum(dft_mpi::TreeSum::RecursiveDoubling),
        "rhd" => dft_mpi::set_tree_sum(dft_mpi::TreeSum::HalvingDoubling),
        _ => {}
    }
    dft_cli::parallel::set(world.rank(), world.size());
    if world.size() > 1 {
        // Every rank must resolve the same switch values before any optional
        // collective; a mismatch is the same error on every rank.
        if let Err(e) = launch::timed("switch_agreement", || {
            dft_cli::run_config::agree(&world, dft_numerics::switches::RunConfig::current())
        }) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
        dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(world)));
    }
    let code = real_main(cli);
    launch::mark("main_dispatch_return");
    if dft_numerics::switches::present(dft_numerics::switches::Id::DGEMM_TIMERS) {
        for (site, calls, nanos, flops) in dft_numerics::dgemm_site_report() {
            eprintln!(
                "dgemm-timer {site} calls {calls} seconds {:.6} gflops_total {:.3}",
                nanos as f64 * 1e-9,
                flops as f64 * 1e-9
            );
        }
    }
    // Complete all engine work and console output before MPI_Finalize. Retain
    // ordinary Rust destruction; no process::exit bypass of MPI or I/O drops.
    launch::timed("communicator_drop", || {
        dft_engine::parallel::set_communicator(None)
    });
    // The feature-off Universe is a zero-sized stand-in without a Drop impl.
    #[allow(clippy::drop_non_drop)]
    launch::timed("mpi_finalize", || {
        drop(universe);
        // If the CLI owns MPI, its Universe finalized it and the runtime-loaded
        // adapter observes MPI_Finalized and does nothing. Otherwise LAMMPS owns
        // initialization and finalizes here, after engine communicator teardown.
        dft_lammps::finalize_mpi_if_initialized();
    });
    if let Err(e) = launch::finish() {
        eprintln!("error: launch profile output: {e}");
        return ExitCode::from(5);
    }
    code
}
/// A parsed command line whose command is resolved (`single_entry`).
struct Resolved {
    command: Command,
    no_progress: bool,
}
impl Resolved {
    fn command(&self) -> &Command {
        &self.command
    }
}

/// UX1 (ADR 0053): resolve a bare `baandi` / `baandi FILE.toml` / `baandi -i FILE`.
fn single_entry(cli: Cli, mpi: bool) -> Result<Resolved, String> {
    use dft_cli::{monitor, progress, task};
    let no_progress = cli.no_progress;
    if let Some(command) = cli.command {
        if cli.input.is_some() || cli.input_file.is_some() || cli.plain {
            return Err(
                "positional INPUT_TOML, -i/--input and --plain belong to the bare `baandi` entry; a subcommand takes its own arguments"
                    .into(),
            );
        }
        return Ok(Resolved {
            command,
            no_progress,
        });
    }
    if cli.input.is_some() && cli.input_file.is_some() {
        return Err(
            "cannot supply both a positional INPUT_TOML and -i/--input; pass only one input path"
                .into(),
        );
    }
    if let Some(ref positional) = cli.input_file {
        let is_toml_ext = positional
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
        if !is_toml_ext && !positional.is_file() {
            return Err(format!(
                "unrecognized subcommand or non-TOML argument {:?}; pass a .toml input file (e.g. `baandi input.toml`), use `baandi -i FILE`, or see `baandi --help`",
                positional.display()
            ));
        }
    }
    let explicit = cli.input.is_some() || cli.input_file.is_some();
    let input = cli
        .input
        .or(cli.input_file)
        .unwrap_or_else(|| PathBuf::from(task::DEFAULT_INPUT));
    let watch = |dir: PathBuf| Resolved {
        command: Command::Watch {
            dir: Some(dir),
            plain: cli.plain,
            once: false,
        },
        no_progress,
    };
    if !explicit && !input.exists() {
        let here = std::path::Path::new(".");
        if here.join(progress::FILE).is_file() || here.join(progress::LOCK).is_file() {
            return Ok(watch(here.to_owned()));
        }
        return Err(format!(
            "no {} in the working directory: run `baandi hi` to start a guided session, write an input, use `baandi FILE.toml` or `baandi -i FILE`, or see `baandi --help`",
            task::DEFAULT_INPUT
        ));
    }
    let resolved = task::resolve(&input)?;
    let is_negf = matches!(
        resolved.task,
        task::TaskType::NegfPoisson3dModel | task::TaskType::Negf
    );
    let no_progress = no_progress || is_negf;
    if !mpi && !is_negf && monitor::live_job(&resolved.output_dir) {
        eprintln!(
            "A job is running in {}; showing its progress (q quits; the job continues).",
            resolved.output_dir.display()
        );
        return Ok(watch(resolved.output_dir));
    }
    let input = resolved.input;
    let command = match resolved.task {
        task::TaskType::Scf => Command::Run {
            input,
            output_dir: None,
            observe: false,
            agent: false,
            events: None,
            control_socket: None,
        },
        task::TaskType::Relax | task::TaskType::CellRelax => Command::Relax {
            input,
            output_dir: resolved.output_dir,
            resume: resolved.resume,
        },
        task::TaskType::Md => Command::Md {
            input,
            output_dir: resolved.output_dir,
            resume: resolved.resume,
        },
        task::TaskType::Phonon => Command::Phonon {
            input,
            output_dir: resolved.output_dir,
            timings: false,
        },
        task::TaskType::Bands => Command::Bands {
            input,
            output_dir: None,
        },
        task::TaskType::Dos => Command::Dos {
            input,
            output_dir: None,
        },
        task::TaskType::Nscf => Command::Nscf {
            input,
            output_dir: None,
            checkpoint_dir: resolved.checkpoint_dir,
        },
        task::TaskType::Dielectric => Command::Dielectric {
            input,
            output_dir: None,
        },
        task::TaskType::Rpa => Command::Rpa {
            input,
            output_dir: None,
            checkpoint_dir: resolved.checkpoint_dir,
        },
        task::TaskType::Subspace => Command::Subspace {
            input,
            output_dir: None,
        },
        task::TaskType::Crpa => Command::Crpa {
            input,
            output_dir: None,
        },
        task::TaskType::WannierExport => Command::WannierExport {
            input,
            output_dir: None,
            seedname: None,
            nnkp: None,
        },
        task::TaskType::Transport => Command::Transport {
            input,
            output_dir: None,
            temperatures_k: Vec::new(),
            mu_ev: Vec::new(),
            mu_reference: None,
            export_bands: None,
            quadrature: None,
            subgrid: None,
        },
        task::TaskType::Workflow => Command::Workflow {
            input,
            output_dir: None,
            stages: None,
            cache: None,
            cache_dir: None,
            plan_only: false,
            json: false,
        },
        task::TaskType::NegfPoisson3dModel => Command::NegfPoisson3dModel {
            input,
            output_dir: None,
            cache: None,
            cache_dir: None,
            plan_only: false,
            json: false,
        },
        task::TaskType::Negf => Command::NegfWorkflow { input },
    };
    Ok(Resolved {
        command,
        no_progress,
    })
}

/// The progress session of a job command (UX1): lock + `progress.jsonl` in
/// the job's output directory. Utilities and `--no-progress` get none.
fn progress_session(
    command: &Command,
    no_progress: bool,
) -> Result<Option<dft_cli::progress::Session>, String> {
    use dft_cli::{config::Config, progress, task};
    let (input, output_dir, name) = match command {
        Command::Run {
            input, output_dir, ..
        } => (input, output_dir.as_ref(), "scf"),
        Command::Relax {
            input, output_dir, ..
        } => (input, Some(output_dir), "relax"),
        Command::Md {
            input, output_dir, ..
        } => (input, Some(output_dir), "md"),
        Command::Phonon {
            input, output_dir, ..
        } => (input, Some(output_dir), "phonon"),
        Command::Bands { input, output_dir } => (input, output_dir.as_ref(), "bands"),
        Command::Dos { input, output_dir } => (input, output_dir.as_ref(), "dos"),
        Command::Nscf {
            input, output_dir, ..
        } => (input, output_dir.as_ref(), "nscf"),
        Command::Dielectric { input, output_dir } => (input, output_dir.as_ref(), "dielectric"),
        Command::Rpa {
            input, output_dir, ..
        } => (input, output_dir.as_ref(), "rpa"),
        Command::Subspace { input, output_dir } => (input, output_dir.as_ref(), "subspace"),
        Command::Crpa { input, output_dir } => (input, output_dir.as_ref(), "crpa"),
        Command::WannierExport {
            input, output_dir, ..
        } => (input, output_dir.as_ref(), "wannier-export"),
        Command::Transport {
            input, output_dir, ..
        } => (input, output_dir.as_ref(), "transport"),
        Command::Workflow {
            input,
            output_dir,
            plan_only: false,
            ..
        } => (input, output_dir.as_ref(), "workflow"),
        _ => return Ok(None),
    };
    if no_progress || dft_cli::parallel::rank() > 0 {
        return Ok(None);
    }
    dft_cli::run_config::launch::timed("progress_start", || {
        let text = std::fs::read_to_string(input).unwrap_or_default();
        let value: toml::Value = toml::from_str(&text).unwrap_or(toml::Value::Integer(0));
        let out = output_dir
            .cloned()
            .unwrap_or_else(|| task::output_dir(&value));
        let config = Config::parse_at(&text, input).ok();
        let name = match (name, config.as_ref().and_then(|c| c.relax.as_ref())) {
            ("relax", Some(r)) if format!("{:?}", r.mode) != "Ions" => "cell-relax",
            _ => name,
        };
        let system = config
            .as_ref()
            .map_or(serde_json::Value::Null, progress::summary);
        progress::Session::begin(&out, name, input, system).map(Some)
    })
}

/// The input file of a command that reads one (RUN-CONFIG).
fn input_of(command: &Command) -> Option<&std::path::Path> {
    match command {
        Command::Watch { .. } => None,
        Command::RefscfMap(args) => Some(&args.input),
        Command::RefscfCheck {
            stop_to_verified: true,
            ..
        } => None,
        Command::Validate { input, .. }
            if dft_cli::negf_poisson_3d::is_negf_poisson_3d_input(input) =>
        {
            None
        }
        Command::Relax { input, .. }
        | Command::Md { input, .. }
        | Command::Phonon { input, .. }
        | Command::Checkpoint { input, .. }
        | Command::Restart { input, .. }
        | Command::Bands { input, .. }
        | Command::Nscf { input, .. }
        | Command::Dielectric { input, .. }
        | Command::Rpa { input, .. }
        | Command::Subspace { input, .. }
        | Command::Crpa { input, .. }
        | Command::WannierExport { input, .. }
        | Command::Dos { input, .. }
        | Command::Transport { input, .. }
        | Command::Workflow { input, .. }
        | Command::Run { input, .. }
        | Command::Validate { input, .. }
        | Command::Grid { input }
        | Command::Ces { input, .. }
        | Command::RefscfCheck { input, .. } => Some(input),
        Command::PreflightReview { .. }
        | Command::Eval { .. }
        | Command::Schema { .. }
        | Command::Convert { .. }
        | Command::Status { .. }
        | Command::Explain { .. }
        | Command::InspectUpf { .. }
        | Command::Setup { .. }
        | Command::NegfBulk(_)
        | Command::NegfDevice(_)
        | Command::NegfIv(_)
        | Command::NegfPoisson3dModel { .. }
        | Command::NegfWorkflow { .. }
        | Command::Pseudo { .. }
        | Command::Kkr { .. }
        | Command::KkrPreflight { .. }
        | Command::KkrImportMust { .. }
        | Command::Hi(_)
        | Command::Mcp(_)
        | Command::HiWorker(_) => None,
    }
}
fn real_main(cli: Resolved) -> ExitCode {
    let session = match progress_session(&cli.command, cli.no_progress) {
        Ok(session) => session,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(5);
        }
    };
    let (mut code, mut message) = dispatch(cli.command);
    if dft_cli::progress::was_cancelled() {
        code = dft_cli::progress::EXIT_CANCELLED;
        message = Some("cancelled by steering control at safe point".into());
    }
    if let Some(session) = session {
        let status = match code {
            0 => "completed",
            3 => "not_converged",
            dft_cli::progress::EXIT_CANCELLED => "cancelled",
            _ => "failed",
        };
        session.finish(status, code, message.as_deref());
    }
    ExitCode::from(code)
}

/// Run one command; returns the exit code and the error message (also
/// printed to stderr) for the progress record.
fn dispatch(command: Command) -> (u8, Option<String>) {
    let fail = |code: u8, message: String| {
        eprintln!("error: {message}");
        (code, Some(message))
    };
    match &command {
        Command::Kkr {
            input,
            output_dir,
            validate_only,
        } => {
            return match dft_cli::kkr::cli_execute(input, output_dir.as_deref(), *validate_only) {
                Ok(summary) => {
                    if summary.validated_only {
                        println!(
                            "KKR input valid (mode={}, scope={}, verification_status={})",
                            summary.mode.as_str(),
                            summary.scope,
                            summary.verification_status
                        );
                    } else if let Some(idos) = summary.integrated_dos {
                        println!(
                            "KKR finished (mode={}, scope={}, points={}, integrated_dos={:.8}, output={})",
                            summary.mode.as_str(),
                            summary.scope,
                            summary.energy_points,
                            idos,
                            summary.output_dir.display()
                        );
                    } else {
                        println!(
                            "KKR finished (mode={}, scope={}, iterations={:?}, E_total={:?} Ha, output={})",
                            summary.mode.as_str(),
                            summary.scope,
                            summary.scf_iterations,
                            summary.total_energy_ha,
                            summary.output_dir.display()
                        );
                    }
                    (0, None)
                }
                Err(e) => fail(e.exit_code(), e.to_string()),
            };
        }
        Command::KkrPreflight {
            deck_dir,
            output,
            spin_policy,
            resampling_policy,
            vwn_variant,
        } => {
            let opts = dft_cli::kkr::KkrPreflightOptions {
                deck_dir: deck_dir.clone(),
                output: output.clone(),
                spin_policy: spin_policy.clone(),
                resampling_policy: resampling_policy.clone(),
                vwn_variant: vwn_variant.clone(),
            };
            return match dft_cli::kkr::cli_preflight(&opts) {
                Ok(report) => {
                    if let Some(out) = output {
                        println!(
                            "KKR deck preflight compatible=true (system={}, report={})",
                            report.system_id,
                            out.display()
                        );
                    }
                    (0, None)
                }
                Err(e) => fail(e.exit_code(), e.to_string()),
            };
        }
        Command::KkrImportMust {
            inputs,
            output_dir,
            deck,
            source_unit,
            source_quantity,
            allow_identical_nspin2,
        } => {
            let req = dft_cli::kkr_must_potential::MustImportRequest {
                inputs: inputs
                    .iter()
                    .map(dft_cli::kkr_must_potential::MustPotentialInputSpec::from_path)
                    .collect(),
                output_dir: output_dir.clone(),
                deck_dir: deck.clone(),
                parse_options: dft_cli::kkr_must_potential::MustParseOptions {
                    source_unit: source_unit.clone(),
                    source_quantity: source_quantity.clone(),
                    allow_identical_nspin2: *allow_identical_nspin2,
                },
            };
            return match dft_cli::kkr_must_potential::import_must_potentials(&req) {
                Ok(summary) => {
                    println!(
                        "MuST ASCII import succeeded (components={}, verification_status={}, receipt={})",
                        summary.receipt.components.len(),
                        summary.receipt.verification_status,
                        summary.receipt_path.display()
                    );
                    (0, None)
                }
                Err(e) => fail(e.exit_code(), e.to_string()),
            };
        }
        Command::Hi(args) => {
            return match dft_cli::hi::launcher::run_hi(args) {
                Ok(code) => (code, None),
                Err(e) => fail(1, e),
            };
        }
        Command::Mcp(args) => {
            return match dft_cli::hi::launcher::run_mcp(args) {
                Ok(code) => (code, None),
                Err(e) => fail(1, e),
            };
        }
        Command::HiWorker(args) => {
            return match dft_cli::hi::launcher::run_detached_worker(&args.workspace, &args.job_id) {
                Ok(code) => (code, None),
                Err(e) => fail(1, e),
            };
        }
        Command::NegfWorkflow { input } => {
            let mut provider = subspace::InProcessNegfSubspaceProvider;
            return match dft_cli::negf_workflow::execute_from_toml(input, &mut provider) {
                Ok(report) => {
                    println!(
                        "negf workflow ({}) status={:?} dft_invoked={} cache_hit={} cache_key={} runs={}",
                        report.mode,
                        report.status,
                        report.dft_invoked,
                        report.cache_hit,
                        report.cache_key,
                        report.runs.len()
                    );
                    for r in &report.runs {
                        if let Some(err) = &r.error {
                            eprintln!("error: run {} failed: {err}", r.name);
                        }
                    }
                    if report.is_ok() {
                        (0, None)
                    } else {
                        (
                            report.exit_code(),
                            Some(format!(
                                "negf workflow finished with status {:?}",
                                report.status
                            )),
                        )
                    }
                }
                Err(e) => fail(1, e.to_string()),
            };
        }
        _ => {}
    }
    let post = match &command {
        Command::RefscfMap(args) => Some(refscf_map::execute(args)),
        Command::Relax {
            input,
            output_dir,
            resume,
        } => Some(dft_cli::relax::execute(input, output_dir, *resume)),
        Command::Md {
            input,
            output_dir,
            resume,
        } => Some(dft_cli::md::execute(input, output_dir, *resume)),
        Command::Phonon {
            input,
            output_dir,
            timings,
        } => Some(if *timings {
            dft_cli::phonon::execute_with_timings(input, output_dir)
        } else {
            dft_cli::phonon::execute(input, output_dir)
        }),
        Command::Bands { input, output_dir } => Some(bands::execute(input, output_dir.as_deref())),
        Command::Dos { input, output_dir } => Some(dos::execute(input, output_dir.as_deref())),
        Command::Workflow {
            input,
            output_dir,
            stages,
            cache,
            cache_dir,
            plan_only,
            json,
        } => {
            let parsed_stages = match stages {
                Some(list) => match list
                    .iter()
                    .map(|s| dft_cli::workflow::WorkflowStageKind::parse(s))
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(v) => Some(v),
                    Err(e) => return fail(1, e),
                },
                None => None,
            };
            let parsed_cache = match cache {
                Some(c) => match dft_cli::workflow::WorkflowCacheMode::parse(c) {
                    Ok(v) => Some(v),
                    Err(e) => return fail(1, e),
                },
                None => None,
            };
            let opts = dft_cli::workflow::CliWorkflowOptions {
                output_dir: output_dir.clone(),
                stages: parsed_stages,
                cache: parsed_cache,
                cache_dir: cache_dir.clone(),
                plan_only: *plan_only,
                json: *json,
            };
            Some(dft_cli::workflow::execute(input, &opts).map(|_| ()))
        }
        Command::NegfPoisson3dModel {
            input,
            output_dir,
            cache,
            cache_dir,
            plan_only,
            json,
        } => {
            let parsed_cache = match cache {
                Some(c) => match dft_cli::workflow::WorkflowCacheMode::parse(c) {
                    Ok(v) => Some(v),
                    Err(e) => return fail(1, e),
                },
                None => None,
            };
            let opts = dft_cli::negf_poisson_3d::CliOptions {
                output_dir: output_dir.clone(),
                cache: parsed_cache,
                cache_dir: cache_dir.clone(),
                plan_only: *plan_only,
                json: *json,
            };
            Some(dft_cli::negf_poisson_3d::execute(input, &opts).map(|_| ()))
        }
        Command::Dielectric { input, output_dir } => {
            Some(dielectric::execute(input, output_dir.as_deref()))
        }
        Command::Rpa {
            input,
            output_dir,
            checkpoint_dir,
        } => Some(rpa::execute(
            input,
            output_dir.as_deref(),
            checkpoint_dir.as_deref(),
        )),
        Command::Subspace { input, output_dir } => {
            Some(subspace::execute(input, output_dir.as_deref()))
        }
        Command::Crpa { input, output_dir } => Some(crpa::execute(input, output_dir.as_deref())),
        Command::WannierExport {
            input,
            output_dir,
            seedname,
            nnkp,
        } => Some(wannier::execute(
            input,
            output_dir.as_deref(),
            seedname.as_deref(),
            nnkp.as_deref(),
        )),
        Command::Nscf {
            input,
            output_dir,
            checkpoint_dir,
        } => Some(nscf::execute(
            input,
            output_dir.as_deref(),
            checkpoint_dir.as_deref(),
        )),
        Command::Transport {
            input,
            output_dir,
            temperatures_k,
            mu_ev,
            mu_reference,
            export_bands,
            quadrature,
            subgrid,
        } => Some(transport::execute(
            input,
            output_dir.as_deref(),
            &transport::CliOverrides {
                temperatures_k: temperatures_k.clone(),
                mu_ev: mu_ev.clone(),
                mu_reference: mu_reference.clone(),
                export_bands: export_bands.clone(),
                quadrature: quadrature.clone(),
                subgrid: *subgrid,
            },
        )),
        _ => None,
    };
    if let Some(result) = post {
        return match result {
            Ok(()) => (0, None),
            Err(e) => fail(e.code, e.to_string()),
        };
    }
    if let Command::Schema {
        json,
        markdown,
        section,
    } = &command
    {
        use dft_cli::config::schema;
        let out = if *markdown {
            schema::markdown()
        } else if *json {
            schema::json_schema(section.as_deref())
                .and_then(|v| serde_json::to_string_pretty(&v).map_err(|e| e.to_string()))
                .map(|t| t + "\n")
        } else {
            schema::text(section.as_deref())
        };
        return match out {
            Ok(text) => {
                print!("{text}");
                (0, None)
            }
            Err(e) => fail(2, e),
        };
    }
    let evaluation = match &command {
        Command::Convert { value, from, to } => Some(convert(value, from, to)),
        Command::Eval { expression } => {
            Some(dft_units::eval_expr(expression).map_err(|e| e.to_string()))
        }
        _ => None,
    };
    if let Some(result) = evaluation {
        return match result {
            Ok(v) => {
                println!("{v:.14e}");
                (0, None)
            }
            Err(e) => fail(2, e),
        };
    }
    if let Command::Run {
        input,
        output_dir,
        observe,
        agent,
        events,
        control_socket,
    } = &command
    {
        let mode = dft_cli::telemetry::RunMode {
            observe: *observe,
            agent: *agent,
            events: events.clone(),
            control_socket: control_socket.clone(),
        };
        return match dft_cli::run::execute_mode(input, output_dir.as_deref(), &mode) {
            Ok(report) => {
                use std::io::Write;
                let console_result = dft_cli::run_config::launch::timed("console_write", || {
                    if mode.events.as_deref() == Some("-") {
                        std::io::stderr()
                            .lock()
                            .write_all(report.console.as_bytes())
                    } else {
                        std::io::stdout()
                            .lock()
                            .write_all(report.console.as_bytes())
                    }
                });
                if let Err(e) = console_result {
                    return fail(5, format!("console I/O: {e}"));
                }
                if report.converged {
                    (0, None)
                } else {
                    fail(3, "NOT CONVERGED: see the SCF stop reason above".into())
                }
            }
            Err(e) => {
                // Drain source-only diagnostics even when SCF fails, so the
                // failed iteration/root remains available to external oracles.
                let _ = dft_engine::work_accounting::take();
                fail(e.code, e.to_string())
            }
        };
    }
    match run(command) {
        Ok(()) => (0, None),
        Err(error) => fail(1, error.to_string()),
    }
}

fn convert(value: &str, from: &str, to: &str) -> Result<f64, String> {
    use dft_units::*;
    let text = format!("{value} {from}");
    // Parsing the value separately prevents a unit embedded in the value argument.
    let v = eval_expr(value).map_err(|e| e.to_string())?;
    let result = if let Ok(unit) = from.parse::<EnergyUnit>() {
        convert_energy(v, unit, to.parse().map_err(|e: UnitError| e.to_string())?)
    } else if let Ok(unit) = from.parse::<LengthUnit>() {
        convert_length(v, unit, to.parse().map_err(|e: UnitError| e.to_string())?)
    } else if let Ok(unit) = from.parse::<PressureUnit>() {
        convert_pressure(v, unit, to.parse().map_err(|e: UnitError| e.to_string())?)
    } else {
        return Err(format!("unknown unit in {text:?}"));
    };
    if result.is_finite() {
        Ok(result)
    } else {
        Err(format!("nonfinite conversion of {text:?} to {to:?}"))
    }
}
