//! First-class TOML-driven NEGF workflow (`[task] type = "negf"` + `[negf]`,
//! Issue #222, `docs/research/negf-toml-workflow-design.md`, ADR 0017 & ADR 0072).
//!
//! # Scientific Honesty Scope
//! This driver orchestrates **only** BAANDI's qualified orthonormal fixed-Hamiltonian
//! NEGF stack (Phases 2a, 2b, and 3):
//! - Certified in-process plane-wave SCF + atomic-orbital Löwdin `subspace` projection
//!   into an immutable content-addressed cache `<work_dir>/cache/<cache_key>/`;
//! - Separate-supercell two-terminal junction alignment & verification (Phase 2b);
//! - Explicit named postprocessing runs (`[[negf.runs]]`) computing zero-bias coherent
//!   Caroli transmission (`kind = "transmission"`) or fixed-Hamiltonian Landauer–Büttiker
//!   finite-bias current & differential conductance (`kind = "iv"`,
//!   `model = "fixed_h_landauer_non_self_consistent"`).
//!
//! It does **not** perform self-consistent 1D/3D Poisson–NEGF electrostatics,
//! non-orthogonal overlap (`S(R) != I`), spin-orbit coupling, or Boltzmann transport
//! (flat `[transport]` is reserved for Boltzmann and rejected here).

use crate::config::Config;
use crate::run::sha256;
use dft_negf::device_junction::{
    AlignmentMode, DeviceAlignmentReport, DeviceJunctionSpec, DeviceMapping, EnergyFrame,
    InterfaceTolerances, LeadGauge, WrapAroundPolicy, device_transmission,
};
use dft_negf::landauer_iv::{
    DEFAULT_ABS_TOL, DEFAULT_MAX_EVALUATIONS, DEFAULT_REL_TOL, DEFAULT_TAIL_MULTIPLIER,
    LandauerIvConfig, MODEL_TAG as IV_MODEL_TAG, device_landauer_iv,
};
use dft_negf::principal_layer::{
    HoppingBlock, PackingPolicy, RealSpaceHamiltonian, TransportAxis, TransverseMesh,
    build_principal_layer,
};
use dft_negf::two_terminal::SolverSettings;
use dft_units::dynamics::{ELEMENTARY_CHARGE_C, PLANCK_H_J_S, kelvin_to_ha};
use dft_units::{EnergyUnit, HARTREE_IN_EV, from_hartree, to_hartree};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

/// Immutable cache schema discriminator bound into every `cache_key`,
/// `bundle.json`, and `active.json`.
pub const CACHE_SCHEMA_VERSION: &str = "baandi_negf_cache_v2";

/// Schema version for [`ProducerIdentity`] (1:1 with PR #244 shared TOML workflows).
pub const PRODUCER_IDENTITY_SCHEMA_VERSION: u32 = 1;

/// Expected explicit `[task].type` discriminator for NEGF workflows.
pub const NEGF_TASK_TYPE: &str = "negf";

/// Honest scope tag recorded in invocation and run summaries.
pub const WORKFLOW_SCOPE_TAG: &str = "orthonormal_fixed_h_negf";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Typed Fail-Closed Error Surface
// ============================================================================

/// Typed fail-closed errors for NEGF TOML workflow parsing, validation, caching,
/// and execution.
#[derive(Debug, Error)]
pub enum WorkflowError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("TOML parse error: {0}")]
    Parse(String),
    #[error("workflow validation error: {0}")]
    Validation(String),
    #[error("cache lock busy at {0}: another BAANDI NEGF workflow holds the lock")]
    LockBusy(PathBuf),
    #[error("cache verification error: {0}")]
    Cache(String),
    #[error("upstream DFT/subspace provider error: {0}")]
    Provider(String),
    #[error("NEGF transport solver error: {0}")]
    Solver(String),
}

// ============================================================================
// Strictly Typed Disjoint TOML Schema (§2)
// ============================================================================

/// Top-level NEGF workflow TOML document (`[task] type = "negf"` + `[negf]`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegfWorkflowDocument {
    pub task: NegfTaskHeader,
    pub negf: NegfSpec,
}

/// Explicit `[task]` header; `type` must be `"negf"`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegfTaskHeader {
    #[serde(rename = "type")]
    pub task_type: String,
}

/// Disjoint workflow mode: `mode = "run"` (DFT-backed) vs `mode = "reuse"` (DFT-free).
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum NegfSpec {
    Run(NegfRunSpec),
    Reuse(NegfReuseSpec),
}

/// `[negf]` configuration for `mode = "run"` (DFT-backed + cache-producing).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegfRunSpec {
    pub work_dir: PathBuf,
    pub dft: NegfDftSpec,
    pub junction: JunctionConfig,
    pub runs: Vec<NamedTransportRun>,
}

/// `[negf]` configuration for `mode = "reuse"` (strictly DFT-free; `[negf.dft]` forbidden).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegfReuseSpec {
    pub work_dir: PathBuf,
    pub cache_key: Option<String>,
    pub junction: JunctionConfig,
    pub runs: Vec<NamedTransportRun>,
}

/// `[negf.dft]` inputs (present ONLY in `mode = "run"`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegfDftSpec {
    pub left: PathBuf,
    pub right: Option<PathBuf>,
    pub symmetric_leads: bool,
    pub device: PathBuf,
}

/// Primitive lattice transport axis selector.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AxisSpec {
    A0,
    A1,
    A2,
}

impl AxisSpec {
    fn to_transport_axis(self) -> TransportAxis {
        match self {
            Self::A0 => TransportAxis::A0,
            Self::A1 => TransportAxis::A1,
            Self::A2 => TransportAxis::A2,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::A0 => "a0",
            Self::A1 => "a1",
            Self::A2 => "a2",
        }
    }
}

/// Inter-supercell wrap-around policy selector.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WrapAroundSpec {
    CutPeriodicBoundary,
    ZeroAllInterSupercell,
}

impl WrapAroundSpec {
    fn to_policy(self) -> WrapAroundPolicy {
        match self {
            Self::CutPeriodicBoundary => WrapAroundPolicy::CutPeriodicBoundary,
            Self::ZeroAllInterSupercell => WrapAroundPolicy::ZeroAllInterSupercell,
        }
    }
}

/// Scalar potential alignment policy selector.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentSpec {
    ShiftDeviceToLeads,
    None,
}

/// Energy reference frame selector.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnergyFrameSpec {
    LeftLead,
    Device,
}

impl EnergyFrameSpec {
    fn to_energy_frame(self) -> EnergyFrame {
        match self {
            Self::LeftLead => EnergyFrame::LeftLead,
            Self::Device => EnergyFrame::DeviceSupercell,
        }
    }
}

/// Opt-in principal-layer truncation policy (`[negf.junction.packing]`).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PackingSpec {
    pub max_layer_cells: usize,
    pub max_dropped_norm_ha: f64,
}

/// Explicit 0-based 5-block orbital partition (`[negf.junction.mapping]`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MappingSpec {
    pub left_outer: Vec<usize>,
    pub left_inner: Vec<usize>,
    pub central: Vec<usize>,
    pub right_inner: Vec<usize>,
    pub right_outer: Vec<usize>,
}

/// Interface tolerance preset selector.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TolerancePresetSpec {
    Dft,
    Exact,
}

/// Optional interface tolerance overrides (`[negf.junction.tolerances]`).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct TolerancesSpec {
    pub preset: Option<TolerancePresetSpec>,
    pub tol_h00: Option<f64>,
    pub tol_h01: Option<f64>,
    pub tol_range: Option<f64>,
    pub tol_wrap: Option<f64>,
    pub hermiticity_tol: Option<f64>,
}

/// `[negf.junction]` configuration.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JunctionConfig {
    pub axis: AxisSpec,
    pub wrap_around: WrapAroundSpec,
    pub alignment: AlignmentSpec,
    pub energy_frame: EnergyFrameSpec,
    pub require_symmetric_shift_ha: Option<f64>,
    pub packing: Option<PackingSpec>,
    pub mapping: Option<MappingSpec>,
    pub tolerances: Option<TolerancesSpec>,
}

/// Explicit energy unit selector for a `[[negf.runs]]` entry.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunEnergyUnit {
    Ev,
    Ha,
}

impl RunEnergyUnit {
    fn to_ha(self, v: f64) -> f64 {
        match self {
            Self::Ev => to_hartree(v, EnergyUnit::ElectronVolt),
            Self::Ha => v,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Ev => "ev",
            Self::Ha => "ha",
        }
    }
}

/// Uniform linear grid specification (`energy_grid` or `bias_grid`).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LinearGridSpec {
    pub min: f64,
    pub max: f64,
    pub count: usize,
}

impl LinearGridSpec {
    fn expand(self, label: &str) -> Result<Vec<f64>, WorkflowError> {
        if !self.min.is_finite() || !self.max.is_finite() {
            return Err(WorkflowError::Validation(format!(
                "{label}: min and max must be finite"
            )));
        }
        if self.count == 0 {
            return Err(WorkflowError::Validation(format!(
                "{label}: count must be >= 1"
            )));
        }
        if self.min > self.max {
            return Err(WorkflowError::Validation(format!(
                "{label}: min ({}) must be <= max ({})",
                self.min, self.max
            )));
        }
        if self.count == 1 {
            return Ok(vec![self.min]);
        }
        let step = (self.max - self.min) / ((self.count - 1) as f64);
        let mut pts = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let val = if i + 1 == self.count {
                self.max
            } else {
                self.min + (i as f64) * step
            };
            pts.push(val);
        }
        Ok(pts)
    }
}

/// Explicit named postprocessing run (`[[negf.runs]]`).
///
/// Both variants declare the required common fields explicitly so
/// `#[serde(deny_unknown_fields)]` enforces strict rejection of unknown keys
/// without `#[serde(flatten)]` compatibility pitfalls.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NamedTransportRun {
    Transmission(TransmissionRunSpec),
    Iv(IvRunSpec),
}

impl NamedTransportRun {
    pub fn name(&self) -> &str {
        match self {
            Self::Transmission(r) => &r.name,
            Self::Iv(r) => &r.name,
        }
    }

    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::Transmission(_) => "transmission",
            Self::Iv(_) => "iv",
        }
    }
}

/// Zero-bias coherent Caroli transmission run (`kind = "transmission"`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransmissionRunSpec {
    pub name: String,
    pub energy_unit: RunEnergyUnit,
    pub eta: f64,
    pub k_perp: [usize; 2],
    pub spin_degeneracy: u8,
    pub energies: Option<Vec<f64>>,
    pub energy_grid: Option<LinearGridSpec>,
}

/// Fixed-Hamiltonian Landauer–Büttiker finite-bias I–V run (`kind = "iv"`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IvRunSpec {
    pub name: String,
    pub energy_unit: RunEnergyUnit,
    pub eta: f64,
    pub k_perp: [usize; 2],
    pub spin_degeneracy: u8,
    pub fermi_energy: f64,
    pub temperature_k: Option<f64>,
    pub temperature_left_k: Option<f64>,
    pub temperature_right_k: Option<f64>,
    pub biases: Option<Vec<f64>>,
    pub bias_grid: Option<LinearGridSpec>,
    pub bias_split: f64,
    pub abs_tol: Option<f64>,
    pub rel_tol: Option<f64>,
    pub tail_multiplier: Option<f64>,
    pub max_evaluations: Option<usize>,
    pub breakpoints: Option<Vec<f64>>,
}

// ============================================================================
// Upstream Subspace Provider Trait & Metadata Records
// ============================================================================

/// Converged SCF provenance summary stored in `bundle.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ScfSummaryRecord {
    pub converged: bool,
    pub iterations: usize,
    pub total_energy_ha: f64,
    pub verification_status: String,
    pub scf_path: Value,
}

/// Cell/axis-independent projected orbital basis metadata stored in `bundle.json`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct OrbitalMetadataRecord {
    pub index: usize,
    pub atom_index: usize,
    pub species: String,
    pub position_fractional: [f64; 3],
    pub orbital_name: String,
    pub l_values: Vec<usize>,
    pub channel_labels: Vec<String>,
}

/// Output of one native in-process SCF + atomic-orbital `subspace` projection.
#[derive(Clone, Debug)]
pub struct SubspaceComponentOutput {
    pub certified_scf: bool,
    pub scf_summary: ScfSummaryRecord,
    pub projector_fingerprint: String,
    pub gauge_kind: String,
    pub reference_kind: String,
    pub reference_energy_ha: f64,
    pub lattice_vectors_bohr: [[f64; 3]; 3],
    pub orbitals: Vec<OrbitalMetadataRecord>,
    pub wigner_seitz_points: usize,
    pub hr_hermiticity_defect_ha: f64,
    pub hamiltonian: RealSpaceHamiltonian,
}

/// Abstraction for computing one component's certified SCF + `subspace` `H(R)`.
///
/// Production invokes BAANDI's native in-process `dft-engine` runner (zero
/// recursive shell-out); unit tests can supply a counting or synthetic provider.
pub trait SubspaceProvider {
    fn compute_component(
        &mut self,
        dft_toml_path: &Path,
    ) -> Result<SubspaceComponentOutput, WorkflowError>;
}

// ============================================================================
// Validated Workflow, Cache Bundle & Invocation Report Types
// ============================================================================

/// Validated workflow ready for inspection or execution.
#[derive(Clone, Debug)]
pub struct ValidatedWorkflow {
    pub source_path: PathBuf,
    pub base_dir: PathBuf,
    pub document: NegfWorkflowDocument,
    pub work_dir: PathBuf,
}

/// Overall invocation outcome status.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InvocationStatus {
    Ok,
    PartialFailure,
    Failed,
}

/// Per-run outcome status.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunOutcomeStatus {
    Ok,
    Failed,
}

/// Outcome record for a single named entry in `[[negf.runs]]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunOutcomeReport {
    pub name: String,
    pub kind: String,
    pub case_id: String,
    pub status: RunOutcomeStatus,
    pub output_dir: PathBuf,
    pub error: Option<String>,
    pub output_files: Vec<String>,
}

/// Top-level structured report returned by [`execute_from_toml`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkflowInvocationReport {
    pub scope: String,
    pub mode: String,
    pub status: InvocationStatus,
    pub dft_invoked: bool,
    pub cache_hit: bool,
    pub cache_key: String,
    pub bundle_sha256: String,
    pub work_dir: PathBuf,
    pub runs: Vec<RunOutcomeReport>,
}

impl WorkflowInvocationReport {
    /// Returns `true` iff every declared run succeeded (`status == InvocationStatus::Ok`).
    pub fn is_ok(&self) -> bool {
        self.status == InvocationStatus::Ok
    }

    /// Exit code convention: `0` when all runs succeed, `1` on `partial_failure` or `failed`.
    pub fn exit_code(&self) -> u8 {
        if self.is_ok() { 0 } else { 1 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PseudopotentialRecord {
    species: String,
    path: String,
    sha256: String,
}

#[derive(Clone, Debug)]
struct DftComponentProvenance {
    resolved_toml_path: PathBuf,
    raw_toml_sha256: String,
    canonical_toml_sha256: String,
    pseudopotentials: Vec<PseudopotentialRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BundleComponentRecord {
    certified_scf: bool,
    scf_summary: ScfSummaryRecord,
    projector_fingerprint: String,
    gauge_kind: String,
    reference_kind: String,
    reference_energy_ha: f64,
    lattice_vectors_bohr: [[f64; 3]; 3],
    orbitals: Vec<OrbitalMetadataRecord>,
    wigner_seitz_points: usize,
    hr_hermiticity_defect_ha: f64,
    source_toml_path: String,
    source_toml_sha256: String,
    canonical_toml_sha256: String,
    pseudopotentials: Vec<PseudopotentialRecord>,
    hr_json_file: String,
    hr_json_sha256: String,
    hr_dat_file: String,
    hr_dat_sha256: String,
}

/// Build-time git working-tree state embedded into [`ProducerIdentity`]
/// (1:1 with PR #244 shared TOML workflow provenance).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SourceTreeState {
    /// Clean git commit checkout (no tracked modifications or untracked workspace sources).
    Clean,
    /// Git checkout with local modifications; cross-run cache is strictly isolated to
    /// the exact compiled binary (`executable_sha256`) and never shareable with clean builds.
    Dirty,
    /// Built outside a git working tree or git metadata unavailable; persistent cross-run
    /// cache (`mode = "run"` and `mode = "reuse"`) fails closed.
    Unknown,
}

impl SourceTreeState {
    pub fn name(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Dirty => "dirty",
            Self::Unknown => "unknown",
        }
    }

    pub fn parse_build_state(raw: &str) -> Self {
        match raw.trim() {
            "clean" => Self::Clean,
            "dirty" => Self::Dirty,
            _ => Self::Unknown,
        }
    }
}

/// Strictly typed exact-byte producer identity bound into every `baandi_negf_cache_v2`
/// `cache_key`, `bundle.json`, `active.json`, and `run_summary.json` (1:1 schema
/// compatibility with PR #244 shared TOML workflows).
///
/// Every build — clean or dirty — unconditionally binds the live streaming SHA-256 of
/// the executing binary (`executable_sha256`). Builds with `source_tree_state == Unknown`
/// or invalid `git_commit`/`executable_sha256` fail closed for persistent cache.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProducerIdentity {
    pub producer_schema_version: u32,
    pub package_name: String,
    pub package_version: String,
    pub git_commit: String,
    pub source_tree_state: SourceTreeState,
    pub features: Vec<String>,
    pub backend: String,
    pub target: String,
    pub profile: String,
    pub rustc_version: String,
    pub executable_sha256: String,
}

fn is_lowercase_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_valid_feature_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn hash_executable_streaming(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let n = match file.read(&mut buffer) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn current_executable_sha256() -> Result<String, String> {
    static EXE_SHA: OnceLock<Result<String, String>> = OnceLock::new();
    EXE_SHA
        .get_or_init(|| {
            let exe = std::env::current_exe().map_err(|e| {
                format!("unable to locate running executable for producer identity: {e}")
            })?;
            let digest = hash_executable_streaming(&exe).map_err(|e| {
                format!(
                    "unable to hash running executable {} for producer identity: {e}",
                    exe.display()
                )
            })?;
            if !is_lowercase_hex(&digest, 64) {
                return Err("internal error: invalid executable SHA-256 digest".into());
            }
            Ok(digest)
        })
        .clone()
}

impl ProducerIdentity {
    /// Construct the [`ProducerIdentity`] of the currently executing binary
    /// with unconditional streaming `executable_sha256`.
    pub fn current() -> Result<Self, WorkflowError> {
        let executable_sha256 = current_executable_sha256().map_err(WorkflowError::Cache)?;
        let mut features: Vec<String> = env!("DFT_CARGO_FEATURES")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        // Reflect transitive / workspace-unified optional dynamic runtimes too
        // (e.g. `--features dft-mpi/mpi` or `--features dft-numerics/mkl`).
        if dft_numerics::MKL_BACKEND {
            features.push("mkl".to_owned());
        }
        if dft_mpi::MPI_ENABLED {
            features.push("mpi".to_owned());
        }
        features.sort();
        features.dedup();
        Ok(Self {
            producer_schema_version: PRODUCER_IDENTITY_SCHEMA_VERSION,
            package_name: env!("CARGO_PKG_NAME").to_owned(),
            package_version: env!("CARGO_PKG_VERSION").to_owned(),
            git_commit: env!("DFT_GIT_COMMIT").to_ascii_lowercase(),
            source_tree_state: SourceTreeState::parse_build_state(env!("DFT_GIT_STATE")),
            features,
            backend: if dft_numerics::MKL_BACKEND {
                "mkl".to_owned()
            } else {
                "faer".to_owned()
            },
            target: env!("DFT_TARGET").to_owned(),
            profile: env!("DFT_PROFILE").to_owned(),
            rustc_version: env!("DFT_RUSTC_VERSION").to_owned(),
            executable_sha256,
        })
    }

    /// Deterministic SHA-256 fingerprint of this canonical producer identity record.
    pub fn fingerprint_sha256(&self) -> Result<String, WorkflowError> {
        let bytes = serde_json::to_vec(self)
            .map_err(|e| WorkflowError::Cache(format!("serialize producer identity: {e}")))?;
        Ok(sha256(&bytes))
    }

    /// Relevant external dynamic numerical/parallel runtimes linked into this build
    /// whose loaded shared-library bytes are not verified by `executable_sha256`.
    ///
    /// - `"mkl"`: dynamic Intel MKL (`libmkl_*`, linked by features `mkl` or
    ///   `dgemm-timers` via `dft-mkl/build.rs`).
    /// - `"mpi"`: dynamic Open MPI (`libmpi`, linked by feature `mpi` via `dft-mpi/build.rs`).
    ///
    /// Minimal conservative gate matching merged PR `#244` (`8be2b3a9`); does not
    /// claim to fingerprint the entire OS/libc/libm/dynamic-loader graph.
    pub fn unverified_external_runtimes(&self) -> Vec<&'static str> {
        let mut runtimes = Vec::new();
        if self.backend == "mkl"
            || self
                .features
                .iter()
                .any(|f| f == "mkl" || f == "dgemm-timers")
        {
            runtimes.push("mkl");
        }
        if self.features.iter().any(|f| f == "mpi") {
            runtimes.push("mpi");
        }
        runtimes
    }

    /// Explicit diagnostic explaining why cross-invocation persistent caching is
    /// disabled for this producer, or `None` when using only the verified pure-Rust
    /// `faer` numerical path (no dynamically linked `mkl` or `mpi` runtime).
    pub fn persistent_cache_runtime_block_reason(&self) -> Option<String> {
        let runtimes = self.unverified_external_runtimes();
        if runtimes.is_empty() {
            None
        } else {
            Some(format!(
                "cross-invocation persistent NEGF cache is disabled because this build links unverified external dynamic numerical/parallel runtime(s) [{}]; persistent caching requires the verified pure-Rust faer runtime",
                runtimes.join(", ")
            ))
        }
    }

    /// Validate static build-provenance fields (commit, tree state, features, backend,
    /// target, profile, rustc, executable SHA-256) independently of the external-runtime gate.
    pub fn validate_provenance_fields(&self) -> Result<(), WorkflowError> {
        if self.producer_schema_version != PRODUCER_IDENTITY_SCHEMA_VERSION {
            return Err(WorkflowError::Cache(format!(
                "unsupported producer_schema_version {} (expected {})",
                self.producer_schema_version, PRODUCER_IDENTITY_SCHEMA_VERSION
            )));
        }
        if self.package_name.is_empty() || self.package_name == "unknown" {
            return Err(WorkflowError::Cache(format!(
                "invalid package_name {:?}",
                self.package_name
            )));
        }
        if self.package_version.is_empty() || self.package_version == "unknown" {
            return Err(WorkflowError::Cache(format!(
                "invalid package_version {:?}",
                self.package_version
            )));
        }
        if !is_lowercase_hex(&self.git_commit, 40) {
            return Err(WorkflowError::Cache(format!(
                "unknown or invalid git_commit {:?} (expected 40 lowercase hex characters)",
                self.git_commit
            )));
        }
        if self.source_tree_state == SourceTreeState::Unknown {
            return Err(WorkflowError::Cache(
                "unknown source_tree_state (persistent cache requires a known clean or dirty git checkout)"
                    .to_string(),
            ));
        }
        for feat in &self.features {
            if !is_valid_feature_name(feat) {
                return Err(WorkflowError::Cache(format!(
                    "invalid cargo feature name {feat:?}"
                )));
            }
        }
        if self.features.windows(2).any(|w| w[0] >= w[1]) {
            return Err(WorkflowError::Cache(
                "non-canonical producer feature list (must be strictly sorted and deduplicated)"
                    .to_string(),
            ));
        }
        if !matches!(self.backend.as_str(), "mkl" | "faer") {
            return Err(WorkflowError::Cache(format!(
                "unknown numerical backend {:?} (expected \"mkl\" or \"faer\")",
                self.backend
            )));
        }
        if self.target.is_empty() || self.target == "unknown" {
            return Err(WorkflowError::Cache(format!(
                "unknown target triple {:?}",
                self.target
            )));
        }
        if self.profile.is_empty() || self.profile == "unknown" {
            return Err(WorkflowError::Cache(format!(
                "unknown build profile {:?}",
                self.profile
            )));
        }
        if self.rustc_version.is_empty() || self.rustc_version == "unknown" {
            return Err(WorkflowError::Cache(format!(
                "unknown rustc_version {:?}",
                self.rustc_version
            )));
        }
        if !is_lowercase_hex(&self.executable_sha256, 64) {
            return Err(WorkflowError::Cache(format!(
                "unknown or invalid executable_sha256 {:?} (expected 64 lowercase hex characters)",
                self.executable_sha256
            )));
        }
        Ok(())
    }

    /// Fail-closed validation that this producer identity carries complete, known,
    /// non-tampered build provenance AND no unverified external dynamic numerical/parallel
    /// runtime, making it eligible for persistent cross-run caching.
    pub fn validate_for_persistent_cache(&self) -> Result<(), WorkflowError> {
        self.validate_provenance_fields()?;
        if let Some(reason) = self.persistent_cache_runtime_block_reason() {
            return Err(WorkflowError::Cache(reason));
        }
        Ok(())
    }
}

/// Fail-closed check that `candidate` carries qualified build provenance and matches
/// `expected` on every field, reporting exact field-by-field differences on mismatch.
pub fn validate_same_producer(
    expected: &ProducerIdentity,
    candidate: &ProducerIdentity,
) -> Result<(), WorkflowError> {
    expected.validate_for_persistent_cache().map_err(|e| {
        WorkflowError::Cache(format!(
            "running binary producer identity is not cache-qualified: {e}"
        ))
    })?;
    candidate.validate_for_persistent_cache().map_err(|e| {
        WorkflowError::Cache(format!(
            "cached artifact producer identity is invalid/unknown: {e}"
        ))
    })?;

    let mut diffs = Vec::new();
    if expected.package_name != candidate.package_name {
        diffs.push(format!(
            "package_name ({:?} != {:?})",
            candidate.package_name, expected.package_name
        ));
    }
    if expected.package_version != candidate.package_version {
        diffs.push(format!(
            "package_version ({:?} != {:?})",
            candidate.package_version, expected.package_version
        ));
    }
    if expected.git_commit != candidate.git_commit {
        diffs.push(format!(
            "git_commit ({} != {})",
            candidate.git_commit, expected.git_commit
        ));
    }
    if expected.source_tree_state != candidate.source_tree_state {
        diffs.push(format!(
            "source_tree_state ({} != {})",
            candidate.source_tree_state.name(),
            expected.source_tree_state.name()
        ));
    }
    if expected.features != candidate.features {
        diffs.push(format!(
            "features ({:?} != {:?})",
            candidate.features, expected.features
        ));
    }
    if expected.backend != candidate.backend {
        diffs.push(format!(
            "backend ({:?} != {:?})",
            candidate.backend, expected.backend
        ));
    }
    if expected.target != candidate.target {
        diffs.push(format!(
            "target ({:?} != {:?})",
            candidate.target, expected.target
        ));
    }
    if expected.profile != candidate.profile {
        diffs.push(format!(
            "profile ({:?} != {:?})",
            candidate.profile, expected.profile
        ));
    }
    if expected.rustc_version != candidate.rustc_version {
        diffs.push(format!(
            "rustc_version ({:?} != {:?})",
            candidate.rustc_version, expected.rustc_version
        ));
    }
    if expected.executable_sha256 != candidate.executable_sha256 {
        diffs.push(format!(
            "executable_sha256 ({} != {})",
            candidate.executable_sha256, expected.executable_sha256
        ));
    }
    if !diffs.is_empty() {
        return Err(WorkflowError::Cache(format!(
            "producer identity mismatch (same-build reuse required): {}",
            diffs.join(", ")
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheBundleRecord {
    cache_schema_version: String,
    engine_version: String,
    producer_identity: ProducerIdentity,
    producer_fingerprint_sha256: String,
    scope: String,
    cache_key: String,
    symmetric_leads: bool,
    left: BundleComponentRecord,
    right: BundleComponentRecord,
    device: BundleComponentRecord,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActiveCachePointer {
    cache_schema_version: String,
    engine_version: String,
    producer_identity: ProducerIdentity,
    producer_fingerprint_sha256: String,
    cache_key: String,
    bundle_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedHrBlockJson {
    r: [i32; 3],
    degeneracy: usize,
    col_major: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedHrJson {
    format: String,
    num_wann: usize,
    energy_unit: String,
    blocks: Vec<CachedHrBlockJson>,
}

struct LoadedCacheBundle {
    cache_key: String,
    bundle_sha256: String,
    bundle: CacheBundleRecord,
    left_hr: RealSpaceHamiltonian,
    right_hr: RealSpaceHamiltonian,
    device_hr: RealSpaceHamiltonian,
    left_hr_dat_path: PathBuf,
    right_hr_dat_path: PathBuf,
    device_hr_dat_path: PathBuf,
}

// ============================================================================
// Narrow Adapter API for Shared Dispatcher Integration (§1.3)
// ============================================================================

/// Inspect **only** explicit `[task].type` in a TOML document.
///
/// Never guesses task type from table presence (e.g., a file containing `[negf]`
/// without `[task] type = "negf"` returns `Ok(None)`).
pub fn parse_task_type(toml_text: &str) -> Result<Option<String>, WorkflowError> {
    let value: toml::Value = toml::from_str(toml_text)
        .map_err(|e| WorkflowError::Parse(format!("invalid TOML syntax: {e}")))?;
    let Some(task) = value.get("task") else {
        return Ok(None);
    };
    let table = task
        .as_table()
        .ok_or_else(|| WorkflowError::Validation("[task] must be a TOML table".to_string()))?;
    let Some(ty) = table.get("type") else {
        return Ok(None);
    };
    let ty_str = ty
        .as_str()
        .ok_or_else(|| WorkflowError::Validation("[task].type must be a string".to_string()))?;
    Ok(Some(ty_str.to_string()))
}

/// Parse and strictly validate a `[task] type = "negf"` workflow TOML file without
/// executing DFT or transport.
pub fn validate_workflow_file(path: &Path) -> Result<ValidatedWorkflow, WorkflowError> {
    let text = fs::read_to_string(path).map_err(|source| WorkflowError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let doc: NegfWorkflowDocument = toml::from_str(&text)
        .map_err(|e| WorkflowError::Parse(format!("invalid NEGF workflow TOML: {e}")))?;
    if doc.task.task_type != NEGF_TASK_TYPE {
        return Err(WorkflowError::Validation(format!(
            "[task].type must be \"{NEGF_TASK_TYPE}\", found {:?}",
            doc.task.task_type
        )));
    }

    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let (work_dir_raw, junction, runs) = match &doc.negf {
        NegfSpec::Run(spec) => {
            if !spec.dft.symmetric_leads && spec.dft.right.is_none() {
                return Err(WorkflowError::Validation(
                    "[negf.dft]: `right` is required when `symmetric_leads = false`".to_string(),
                ));
            }
            (&spec.work_dir, &spec.junction, &spec.runs)
        }
        NegfSpec::Reuse(spec) => {
            if let Some(key) = &spec.cache_key {
                validate_sha256_hex("negf.cache_key", key)?;
            }
            (&spec.work_dir, &spec.junction, &spec.runs)
        }
    };

    if work_dir_raw.as_os_str().is_empty() {
        return Err(WorkflowError::Validation(
            "negf.work_dir must be non-empty".to_string(),
        ));
    }
    validate_junction(junction)?;
    validate_runs(runs)?;

    let work_dir = resolve_rel(&base_dir, work_dir_raw);
    Ok(ValidatedWorkflow {
        source_path: path.to_path_buf(),
        base_dir,
        document: doc,
        work_dir,
    })
}

/// Execute a validated `[task] type = "negf"` workflow TOML file using the given
/// [`SubspaceProvider`] and the current binary's [`ProducerIdentity`].
pub fn execute_from_toml(
    path: &Path,
    provider: &mut dyn SubspaceProvider,
) -> Result<WorkflowInvocationReport, WorkflowError> {
    let producer = ProducerIdentity::current()?;
    execute_from_toml_with_producer(path, provider, &producer)
}

/// Execute a validated `[task] type = "negf"` workflow TOML file under an
/// explicit [`ProducerIdentity`] (used directly by cross-build cache isolation
/// tests and by [`execute_from_toml`]).
pub fn execute_from_toml_with_producer(
    path: &Path,
    provider: &mut dyn SubspaceProvider,
    producer: &ProducerIdentity,
) -> Result<WorkflowInvocationReport, WorkflowError> {
    let validated = validate_workflow_file(path)?;
    producer.validate_for_persistent_cache()?;
    match &validated.document.negf {
        NegfSpec::Run(run_spec) => execute_run_mode(&validated, run_spec, provider, producer),
        NegfSpec::Reuse(reuse_spec) => execute_reuse_mode(&validated, reuse_spec, producer),
    }
}

/// Emit the JSON Schema (Draft 2020-12) describing the `[task] type = "negf"` +
/// `[negf]` TOML workflow document.
pub fn negf_workflow_json_schema() -> Value {
    let linear_grid = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["min", "max", "count"],
        "properties": {
            "min": { "type": "number" },
            "max": { "type": "number" },
            "count": { "type": "integer", "minimum": 1 }
        }
    });
    let junction_schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["axis", "wrap_around", "alignment", "energy_frame"],
        "properties": {
            "axis": { "type": "string", "enum": ["a0", "a1", "a2"] },
            "wrap_around": {
                "type": "string",
                "enum": ["cut_periodic_boundary", "zero_all_inter_supercell"]
            },
            "alignment": { "type": "string", "enum": ["shift_device_to_leads", "none"] },
            "energy_frame": { "type": "string", "enum": ["left_lead", "device"] },
            "require_symmetric_shift_ha": { "type": "number", "minimum": 0.0 },
            "packing": {
                "type": "object",
                "additionalProperties": false,
                "required": ["max_layer_cells", "max_dropped_norm_ha"],
                "properties": {
                    "max_layer_cells": { "type": "integer", "minimum": 1 },
                    "max_dropped_norm_ha": { "type": "number", "minimum": 0.0 }
                }
            },
            "mapping": {
                "type": "object",
                "additionalProperties": false,
                "required": ["left_outer", "left_inner", "central", "right_inner", "right_outer"],
                "properties": {
                    "left_outer": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                    "left_inner": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                    "central": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                    "right_inner": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                    "right_outer": { "type": "array", "items": { "type": "integer", "minimum": 0 } }
                }
            },
            "tolerances": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "preset": { "type": "string", "enum": ["dft", "exact"] },
                    "tol_h00": { "type": "number", "minimum": 0.0 },
                    "tol_h01": { "type": "number", "minimum": 0.0 },
                    "tol_range": { "type": "number", "minimum": 0.0 },
                    "tol_wrap": { "type": "number", "minimum": 0.0 },
                    "hermiticity_tol": { "type": "number", "minimum": 0.0 }
                }
            }
        }
    });
    let transmission_run = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["name", "kind", "energy_unit", "eta", "k_perp", "spin_degeneracy"],
        "properties": {
            "name": { "type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]*$" },
            "kind": { "const": "transmission" },
            "energy_unit": { "type": "string", "enum": ["ev", "ha"] },
            "eta": { "type": "number", "exclusiveMinimum": 0.0 },
            "k_perp": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "integer", "minimum": 1 }
            },
            "spin_degeneracy": { "type": "integer", "enum": [1, 2] },
            "energies": { "type": "array", "minItems": 1, "items": { "type": "number" } },
            "energy_grid": linear_grid
        },
        "oneOf": [
            { "required": ["energies"] },
            { "required": ["energy_grid"] }
        ]
    });
    let iv_run = json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "name",
            "kind",
            "energy_unit",
            "eta",
            "k_perp",
            "spin_degeneracy",
            "fermi_energy",
            "bias_split"
        ],
        "properties": {
            "name": { "type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]*$" },
            "kind": { "const": "iv" },
            "energy_unit": { "type": "string", "enum": ["ev", "ha"] },
            "eta": { "type": "number", "exclusiveMinimum": 0.0 },
            "k_perp": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "integer", "minimum": 1 }
            },
            "spin_degeneracy": { "type": "integer", "enum": [1, 2] },
            "fermi_energy": { "type": "number" },
            "temperature_k": { "type": "number", "minimum": 0.0 },
            "temperature_left_k": { "type": "number", "minimum": 0.0 },
            "temperature_right_k": { "type": "number", "minimum": 0.0 },
            "biases": { "type": "array", "minItems": 1, "items": { "type": "number" } },
            "bias_grid": linear_grid,
            "bias_split": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
            "abs_tol": { "type": "number", "exclusiveMinimum": 0.0 },
            "rel_tol": { "type": "number", "exclusiveMinimum": 0.0 },
            "tail_multiplier": { "type": "number", "minimum": 10.0 },
            "max_evaluations": { "type": "integer", "minimum": 15 },
            "breakpoints": { "type": "array", "items": { "type": "number" } }
        },
        "allOf": [
            {
                "oneOf": [
                    { "required": ["temperature_k"] },
                    { "required": ["temperature_left_k", "temperature_right_k"] }
                ]
            },
            {
                "oneOf": [
                    { "required": ["biases"] },
                    { "required": ["bias_grid"] }
                ]
            }
        ]
    });
    let runs_array = json!({
        "type": "array",
        "minItems": 1,
        "items": { "oneOf": [transmission_run, iv_run] }
    });
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://baandi.dev/schemas/negf-workflow-v1.json",
        "title": "BAANDI NEGF Workflow Configuration",
        "description": "Orthonormal fixed-Hamiltonian NEGF transport workflow ([task] type = \"negf\" + [negf]).",
        "type": "object",
        "additionalProperties": false,
        "required": ["task", "negf"],
        "properties": {
            "task": {
                "type": "object",
                "additionalProperties": false,
                "required": ["type"],
                "properties": {
                    "type": { "const": NEGF_TASK_TYPE }
                }
            },
            "negf": {
                "oneOf": [
                    {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["mode", "work_dir", "dft", "junction", "runs"],
                        "properties": {
                            "mode": { "const": "run" },
                            "work_dir": { "type": "string", "minLength": 1 },
                            "dft": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["left", "symmetric_leads", "device"],
                                "properties": {
                                    "left": { "type": "string", "minLength": 1 },
                                    "right": { "type": "string", "minLength": 1 },
                                    "symmetric_leads": { "type": "boolean" },
                                    "device": { "type": "string", "minLength": 1 }
                                },
                                "if": {
                                    "properties": {
                                        "symmetric_leads": { "const": false }
                                    }
                                },
                                "then": {
                                    "required": ["right"]
                                }
                            },
                            "junction": junction_schema,
                            "runs": runs_array
                        }
                    },
                    {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["mode", "work_dir", "junction", "runs"],
                        "properties": {
                            "mode": { "const": "reuse" },
                            "work_dir": { "type": "string", "minLength": 1 },
                            "cache_key": { "type": "string", "pattern": "^[0-9a-f]{64}$" },
                            "junction": junction_schema,
                            "runs": runs_array
                        }
                    }
                ]
            }
        }
    })
}

// ============================================================================
// Validation Helpers
// ============================================================================

fn resolve_rel(base_dir: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn validate_safe_run_name(name: &str) -> Result<(), WorkflowError> {
    if name.is_empty() || name == "." || name == ".." {
        return Err(WorkflowError::Validation(format!(
            "invalid run name {name:?}: must be a non-empty safe single path segment"
        )));
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphanumeric() {
        return Err(WorkflowError::Validation(format!(
            "invalid run name {name:?}: must start with an ASCII alphanumeric character"
        )));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-') {
        return Err(WorkflowError::Validation(format!(
            "invalid run name {name:?}: allowed characters are [A-Za-z0-9._-]"
        )));
    }
    Ok(())
}

fn validate_sha256_hex(what: &str, hex: &str) -> Result<(), WorkflowError> {
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(WorkflowError::Validation(format!(
            "{what} must be a 64-character lowercase hexadecimal SHA-256 digest, found {hex:?}"
        )));
    }
    Ok(())
}

fn validate_junction(j: &JunctionConfig) -> Result<(), WorkflowError> {
    if let Some(tol) = j.require_symmetric_shift_ha {
        if j.alignment != AlignmentSpec::ShiftDeviceToLeads {
            return Err(WorkflowError::Validation(
                "negf.junction.require_symmetric_shift_ha is only valid with alignment = \"shift_device_to_leads\"".to_string(),
            ));
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(WorkflowError::Validation(format!(
                "negf.junction.require_symmetric_shift_ha must be finite and >= 0, found {tol}"
            )));
        }
    }
    if let Some(pack) = j.packing {
        if pack.max_layer_cells == 0 {
            return Err(WorkflowError::Validation(
                "negf.junction.packing.max_layer_cells must be >= 1".to_string(),
            ));
        }
        if !pack.max_dropped_norm_ha.is_finite() || pack.max_dropped_norm_ha < 0.0 {
            return Err(WorkflowError::Validation(format!(
                "negf.junction.packing.max_dropped_norm_ha must be finite and >= 0, found {}",
                pack.max_dropped_norm_ha
            )));
        }
    }
    resolve_interface_tolerances(j.tolerances)?;
    Ok(())
}

fn resolve_interface_tolerances(
    spec: Option<TolerancesSpec>,
) -> Result<InterfaceTolerances, WorkflowError> {
    let s = spec.unwrap_or_default();
    let mut tol = match s.preset.unwrap_or(TolerancePresetSpec::Dft) {
        TolerancePresetSpec::Dft => InterfaceTolerances::dft_default(),
        TolerancePresetSpec::Exact => InterfaceTolerances::exact(),
    };
    if let Some(v) = s.tol_h00 {
        tol.tol_h00 = v;
    }
    if let Some(v) = s.tol_h01 {
        tol.tol_h01 = v;
    }
    if let Some(v) = s.tol_range {
        tol.tol_range = v;
    }
    if let Some(v) = s.tol_wrap {
        tol.tol_wrap = v;
    }
    if let Some(v) = s.hermiticity_tol {
        tol.hermiticity_tol = v;
    }
    tol.validate()
        .map_err(|e| WorkflowError::Validation(format!("negf.junction.tolerances: {e}")))?;
    Ok(tol)
}

fn validate_runs(runs: &[NamedTransportRun]) -> Result<(), WorkflowError> {
    if runs.is_empty() {
        return Err(WorkflowError::Validation(
            "negf.runs must contain at least one explicit named run".to_string(),
        ));
    }
    let mut seen = BTreeSet::new();
    for run in runs {
        validate_safe_run_name(run.name())?;
        if !seen.insert(run.name().to_string()) {
            return Err(WorkflowError::Validation(format!(
                "duplicate run name {:?} in [[negf.runs]]",
                run.name()
            )));
        }
        match run {
            NamedTransportRun::Transmission(r) => validate_transmission_run(r)?,
            NamedTransportRun::Iv(r) => validate_iv_run(r)?,
        }
    }
    Ok(())
}

fn validate_common_run_fields(
    name: &str,
    eta: f64,
    k_perp: [usize; 2],
    spin_degeneracy: u8,
) -> Result<(), WorkflowError> {
    if !eta.is_finite() || eta <= 0.0 {
        return Err(WorkflowError::Validation(format!(
            "run {name:?}: eta must be finite and > 0, found {eta}"
        )));
    }
    if k_perp[0] == 0 || k_perp[1] == 0 {
        return Err(WorkflowError::Validation(format!(
            "run {name:?}: k_perp dimensions must be >= 1, found {k_perp:?}"
        )));
    }
    if spin_degeneracy != 1 && spin_degeneracy != 2 {
        return Err(WorkflowError::Validation(format!(
            "run {name:?}: spin_degeneracy must be 1 or 2, found {spin_degeneracy}"
        )));
    }
    Ok(())
}

fn validate_transmission_run(r: &TransmissionRunSpec) -> Result<(), WorkflowError> {
    validate_common_run_fields(&r.name, r.eta, r.k_perp, r.spin_degeneracy)?;
    match (&r.energies, r.energy_grid) {
        (Some(e), None) => {
            if e.is_empty() {
                return Err(WorkflowError::Validation(format!(
                    "run {:?}: energies must be non-empty",
                    r.name
                )));
            }
            if !e.iter().all(|v| v.is_finite()) {
                return Err(WorkflowError::Validation(format!(
                    "run {:?}: all energies must be finite",
                    r.name
                )));
            }
        }
        (None, Some(g)) => {
            g.expand(&format!("run {:?} energy_grid", r.name))?;
        }
        (Some(_), Some(_)) => {
            return Err(WorkflowError::Validation(format!(
                "run {:?}: specify either `energies` or `energy_grid`, not both",
                r.name
            )));
        }
        (None, None) => {
            return Err(WorkflowError::Validation(format!(
                "run {:?}: transmission run requires either `energies` or `energy_grid`",
                r.name
            )));
        }
    }
    Ok(())
}

fn resolve_iv_temperatures(r: &IvRunSpec) -> Result<(f64, f64), WorkflowError> {
    match (r.temperature_k, r.temperature_left_k, r.temperature_right_k) {
        (Some(t), None, None) => {
            if !t.is_finite() || t < 0.0 {
                return Err(WorkflowError::Validation(format!(
                    "run {:?}: temperature_k must be finite and >= 0, found {t}",
                    r.name
                )));
            }
            Ok((t, t))
        }
        (None, Some(tl), Some(tr)) => {
            if !tl.is_finite() || tl < 0.0 || !tr.is_finite() || tr < 0.0 {
                return Err(WorkflowError::Validation(format!(
                    "run {:?}: temperature_left_k and temperature_right_k must be finite and >= 0",
                    r.name
                )));
            }
            Ok((tl, tr))
        }
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => Err(WorkflowError::Validation(format!(
            "run {:?}: specify either `temperature_k` or (`temperature_left_k` + `temperature_right_k`), not both",
            r.name
        ))),
        _ => Err(WorkflowError::Validation(format!(
            "run {:?}: iv run requires `temperature_k` or both `temperature_left_k` and `temperature_right_k`",
            r.name
        ))),
    }
}

fn validate_iv_run(r: &IvRunSpec) -> Result<(), WorkflowError> {
    validate_common_run_fields(&r.name, r.eta, r.k_perp, r.spin_degeneracy)?;
    if !r.fermi_energy.is_finite() {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: fermi_energy must be finite",
            r.name
        )));
    }
    resolve_iv_temperatures(r)?;
    if !r.bias_split.is_finite() || !(0.0..=1.0).contains(&r.bias_split) {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: bias_split must lie in [0, 1], found {}",
            r.name, r.bias_split
        )));
    }
    match (&r.biases, r.bias_grid) {
        (Some(b), None) => {
            if b.is_empty() {
                return Err(WorkflowError::Validation(format!(
                    "run {:?}: biases must be non-empty",
                    r.name
                )));
            }
            if !b.iter().all(|v| v.is_finite()) {
                return Err(WorkflowError::Validation(format!(
                    "run {:?}: all biases must be finite",
                    r.name
                )));
            }
        }
        (None, Some(g)) => {
            g.expand(&format!("run {:?} bias_grid", r.name))?;
        }
        (Some(_), Some(_)) => {
            return Err(WorkflowError::Validation(format!(
                "run {:?}: specify either `biases` or `bias_grid`, not both",
                r.name
            )));
        }
        (None, None) => {
            return Err(WorkflowError::Validation(format!(
                "run {:?}: iv run requires either `biases` or `bias_grid`",
                r.name
            )));
        }
    }
    if let Some(v) = r.abs_tol
        && (!v.is_finite() || v <= 0.0)
    {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: abs_tol must be finite and > 0",
            r.name
        )));
    }
    if let Some(v) = r.rel_tol
        && (!v.is_finite() || v <= 0.0)
    {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: rel_tol must be finite and > 0",
            r.name
        )));
    }
    if let Some(v) = r.tail_multiplier
        && (!v.is_finite() || v < 10.0)
    {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: tail_multiplier must be finite and >= 10.0",
            r.name
        )));
    }
    if let Some(v) = r.max_evaluations
        && v < 15
    {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: max_evaluations must be >= 15",
            r.name
        )));
    }
    if let Some(bps) = &r.breakpoints
        && !bps.iter().all(|v| v.is_finite())
    {
        return Err(WorkflowError::Validation(format!(
            "run {:?}: all breakpoints must be finite",
            r.name
        )));
    }
    Ok(())
}

// ============================================================================
// Atomic Lock & Staging Utilities (§3.5)
// ============================================================================

struct WorkDirLock {
    lock_path: PathBuf,
}

impl WorkDirLock {
    fn acquire(work_dir: &Path) -> Result<Self, WorkflowError> {
        fs::create_dir_all(work_dir).map_err(|source| WorkflowError::Io {
            path: work_dir.to_path_buf(),
            source,
        })?;
        let lock_path = work_dir.join(".negf.lock");
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    WorkflowError::LockBusy(lock_path.clone())
                } else {
                    WorkflowError::Io {
                        path: lock_path.clone(),
                        source: e,
                    }
                }
            })?;
        let info = format!(
            "pid={}\nengine_version={}\nschema={}\n",
            std::process::id(),
            env!("CARGO_PKG_VERSION"),
            CACHE_SCHEMA_VERSION
        );
        let _ = file.write_all(info.as_bytes());
        let _ = file.sync_all();
        Ok(Self { lock_path })
    }
}

impl Drop for WorkDirLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn next_tmp_suffix() -> String {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{}-{seq}", std::process::id())
}

fn write_synced_file(path: &Path, bytes: &[u8]) -> Result<(), WorkflowError> {
    let mut f = File::create(path).map_err(|source| WorkflowError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    f.write_all(bytes).map_err(|source| WorkflowError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    f.sync_all().map_err(|source| WorkflowError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn write_file_atomic(target: &Path, bytes: &[u8]) -> Result<(), WorkflowError> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| WorkflowError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = parent.join(format!(".tmp-{name}-{}", next_tmp_suffix()));
    if let Err(e) = write_synced_file(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(source) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(WorkflowError::Io {
            path: target.to_path_buf(),
            source,
        });
    }
    Ok(())
}

// ============================================================================
// Provenance Hashing & Canonicalization (§3.2)
// ============================================================================

fn canonicalize_toml_value(v: &toml::Value) -> Value {
    match v {
        toml::Value::String(s) => Value::String(s.clone()),
        toml::Value::Integer(i) => json!(*i),
        toml::Value::Float(f) => json!(f.to_bits()),
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(d) => Value::String(d.to_string()),
        toml::Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_toml_value).collect()),
        toml::Value::Table(map) => {
            let mut out = serde_json::Map::new();
            let mut sorted: BTreeMap<&str, &toml::Value> = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k.as_str(), val);
            }
            for (k, val) in sorted {
                out.insert(k.to_string(), canonicalize_toml_value(val));
            }
            Value::Object(out)
        }
    }
}

fn inspect_dft_component(path: &Path) -> Result<DftComponentProvenance, WorkflowError> {
    let bytes = fs::read(path).map_err(|source| WorkflowError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let text = std::str::from_utf8(&bytes).map_err(|e| {
        WorkflowError::Validation(format!(
            "DFT input {} is not valid UTF-8: {e}",
            path.display()
        ))
    })?;
    let raw_toml_sha256 = sha256(&bytes);

    let parsed_toml: toml::Value = toml::from_str(text)
        .map_err(|e| WorkflowError::Parse(format!("invalid DFT TOML {}: {e}", path.display())))?;
    let canonical_json = canonicalize_toml_value(&parsed_toml);
    let canonical_toml_sha256 = sha256(
        serde_json::to_string(&canonical_json)
            .expect("canonical json")
            .as_bytes(),
    );

    let cfg = Config::parse_at(text, path).map_err(|e| {
        WorkflowError::Validation(format!("invalid BAANDI DFT config {}: {e}", path.display()))
    })?;
    if cfg.subspace.is_none() {
        return Err(WorkflowError::Validation(format!(
            "DFT input {} must declare a [subspace] table for NEGF H(R) projection",
            path.display()
        )));
    }
    let resolved_toml_path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let toml_parent = resolved_toml_path
        .parent()
        .unwrap_or_else(|| Path::new("."));

    let mut pp_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (species, rel_path) in &cfg.pseudopotentials {
        pp_map.insert(species.clone(), resolve_rel(toml_parent, rel_path));
    }
    let mut pseudopotentials = Vec::with_capacity(pp_map.len());
    for (species, pp_path) in pp_map {
        let upf_bytes = fs::read(&pp_path).map_err(|source| WorkflowError::Io {
            path: pp_path.clone(),
            source,
        })?;
        let upf_text = std::str::from_utf8(&upf_bytes).map_err(|e| {
            WorkflowError::Validation(format!(
                "UPF {} for species {species} is not valid UTF-8: {e}",
                pp_path.display()
            ))
        })?;
        dft_upf::parse_upf(upf_text).map_err(|e| {
            WorkflowError::Validation(format!(
                "invalid UPF {} for species {species}: {e}",
                pp_path.display()
            ))
        })?;
        let canon_pp = fs::canonicalize(&pp_path).unwrap_or(pp_path);
        pseudopotentials.push(PseudopotentialRecord {
            species,
            path: canon_pp.display().to_string(),
            sha256: sha256(&upf_bytes),
        });
    }

    Ok(DftComponentProvenance {
        resolved_toml_path,
        raw_toml_sha256,
        canonical_toml_sha256,
        pseudopotentials,
    })
}

fn component_identity_matches(a: &DftComponentProvenance, b: &DftComponentProvenance) -> bool {
    if a.canonical_toml_sha256 != b.canonical_toml_sha256 {
        return false;
    }
    if a.pseudopotentials.len() != b.pseudopotentials.len() {
        return false;
    }
    a.pseudopotentials
        .iter()
        .zip(&b.pseudopotentials)
        .all(|(x, y)| x.species == y.species && x.sha256 == y.sha256)
}

fn component_cache_payload(p: &DftComponentProvenance) -> Value {
    let pps: Vec<Value> = p
        .pseudopotentials
        .iter()
        .map(|pp| {
            json!({
                "species": pp.species,
                "sha256": pp.sha256,
            })
        })
        .collect();
    json!({
        "raw_toml_sha256": p.raw_toml_sha256,
        "canonical_toml_sha256": p.canonical_toml_sha256,
        "pseudopotentials": pps,
    })
}

fn bundle_component_cache_payload(rec: &BundleComponentRecord) -> Value {
    let mut pps: Vec<(&str, &str)> = rec
        .pseudopotentials
        .iter()
        .map(|pp| (pp.species.as_str(), pp.sha256.as_str()))
        .collect();
    pps.sort_unstable();
    let pps_json: Vec<Value> = pps
        .into_iter()
        .map(|(species, hash)| {
            json!({
                "species": species,
                "sha256": hash,
            })
        })
        .collect();
    json!({
        "raw_toml_sha256": rec.source_toml_sha256,
        "canonical_toml_sha256": rec.canonical_toml_sha256,
        "pseudopotentials": pps_json,
    })
}

fn recompute_bundle_cache_key(bundle: &CacheBundleRecord) -> String {
    let payload = json!({
        "cache_schema_version": bundle.cache_schema_version,
        "producer_identity": bundle.producer_identity,
        "producer_fingerprint_sha256": bundle.producer_fingerprint_sha256,
        "symmetric_leads": bundle.symmetric_leads,
        "left": bundle_component_cache_payload(&bundle.left),
        "right": bundle_component_cache_payload(&bundle.right),
        "device": bundle_component_cache_payload(&bundle.device),
    });
    sha256(
        serde_json::to_string(&payload)
            .expect("bundle cache key json")
            .as_bytes(),
    )
}

fn compute_cache_key(
    producer: &ProducerIdentity,
    producer_fingerprint_sha256: &str,
    symmetric_leads: bool,
    left: &DftComponentProvenance,
    right: &DftComponentProvenance,
    device: &DftComponentProvenance,
) -> String {
    let payload = json!({
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "producer_identity": producer,
        "producer_fingerprint_sha256": producer_fingerprint_sha256,
        "symmetric_leads": symmetric_leads,
        "left": component_cache_payload(left),
        "right": component_cache_payload(right),
        "device": component_cache_payload(device),
    });
    sha256(
        serde_json::to_string(&payload)
            .expect("cache key json")
            .as_bytes(),
    )
}

fn compute_case_id(cache_key: &str, junction: &JunctionConfig, run: &NamedTransportRun) -> String {
    let payload = json!({
        "cache_key": cache_key,
        "junction": junction,
        "name": run.name(),
        "transport": run,
    });
    sha256(
        serde_json::to_string(&payload)
            .expect("case id json")
            .as_bytes(),
    )
}

// ============================================================================
// Exact-Precision *_hr.json and Wannier90 *_hr.dat Serialization
// ============================================================================

fn serialize_hr_json(hr: &RealSpaceHamiltonian) -> Result<Vec<u8>, WorkflowError> {
    let nw = hr.num_wann;
    let mut blocks = Vec::with_capacity(hr.blocks.len());
    for blk in &hr.blocks {
        let mut col_major = Vec::with_capacity(nw * nw);
        for j in 0..nw {
            for i in 0..nw {
                let z = blk.matrix[(i, j)];
                col_major.push([z.re, z.im]);
            }
        }
        blocks.push(CachedHrBlockJson {
            r: blk.r,
            degeneracy: blk.degeneracy,
            col_major,
        });
    }
    let record = CachedHrJson {
        format: "baandi_negf_hr_json_v1".to_string(),
        num_wann: nw,
        energy_unit: hr.energy_unit.clone(),
        blocks,
    };
    let mut bytes = serde_json::to_vec_pretty(&record)
        .map_err(|e| WorkflowError::Cache(format!("failed to serialize hr.json: {e}")))?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn deserialize_hr_json(bytes: &[u8]) -> Result<RealSpaceHamiltonian, WorkflowError> {
    let rec: CachedHrJson = serde_json::from_slice(bytes)
        .map_err(|e| WorkflowError::Cache(format!("invalid cached hr.json: {e}")))?;
    if rec.format != "baandi_negf_hr_json_v1" {
        return Err(WorkflowError::Cache(format!(
            "unsupported cached hr.json format {:?}",
            rec.format
        )));
    }
    let nw = rec.num_wann;
    let mut blocks = Vec::with_capacity(rec.blocks.len());
    for b in rec.blocks {
        let pairs: Vec<(f64, f64)> = b.col_major.into_iter().map(|[re, im]| (re, im)).collect();
        let blk = HoppingBlock::from_col_major(b.r, b.degeneracy, nw, &pairs)
            .map_err(|e| WorkflowError::Cache(format!("corrupt hr.json block {:?}: {e}", b.r)))?;
        blocks.push(blk);
    }
    Ok(RealSpaceHamiltonian::new(nw, blocks, rec.energy_unit))
}

/// Format a [`RealSpaceHamiltonian`] (Hartree a.u.) into standard Wannier90
/// `*_hr.dat` text (energies in eV, 14 decimals) for direct compatibility with
/// `baandi negf-device` and `baandi negf-iv`.
pub fn format_hr_dat_ev(hr: &RealSpaceHamiltonian, label: &str) -> String {
    let nw = hr.num_wann;
    let nrpts = hr.blocks.len();
    let mut out = String::new();
    writeln!(
        out,
        "written by BAANDI negf_workflow ({label}); energies in eV"
    )
    .unwrap();
    writeln!(out, "{nw:>12}").unwrap();
    writeln!(out, "{nrpts:>12}").unwrap();
    for (idx, blk) in hr.blocks.iter().enumerate() {
        write!(out, "{:>5}", blk.degeneracy).unwrap();
        if (idx + 1) % 15 == 0 || idx + 1 == nrpts {
            out.push('\n');
        }
    }
    for blk in &hr.blocks {
        for j in 0..nw {
            for i in 0..nw {
                let z = blk.matrix[(i, j)];
                let re_ev = from_hartree(z.re, EnergyUnit::ElectronVolt);
                let im_ev = from_hartree(z.im, EnergyUnit::ElectronVolt);
                writeln!(
                    out,
                    "{:>5}{:>5}{:>5}{:>5}{:>5}{:>22.14}{:>22.14}",
                    blk.r[0],
                    blk.r[1],
                    blk.r[2],
                    i + 1,
                    j + 1,
                    re_ev,
                    im_ev
                )
                .unwrap();
            }
        }
    }
    out
}

// ============================================================================
// Strict Cache Write & Fail-Closed Cache Verification (§3.3–§3.5)
// ============================================================================

fn build_component_files(
    prefix: &str,
    prov: &DftComponentProvenance,
    out: &SubspaceComponentOutput,
) -> Result<(BundleComponentRecord, Vec<u8>, Vec<u8>), WorkflowError> {
    if !out.certified_scf {
        return Err(WorkflowError::Provider(format!(
            "component {prefix} ({}) has certified_scf = false; refusing to cache uncertified SCF state",
            prov.resolved_toml_path.display()
        )));
    }
    let hr_json_bytes = serialize_hr_json(&out.hamiltonian)?;
    let hr_dat_bytes = format_hr_dat_ev(&out.hamiltonian, prefix).into_bytes();
    let hr_json_file = format!("{prefix}_hr.json");
    let hr_dat_file = format!("{prefix}_hr.dat");
    let rec = BundleComponentRecord {
        certified_scf: out.certified_scf,
        scf_summary: out.scf_summary.clone(),
        projector_fingerprint: out.projector_fingerprint.clone(),
        gauge_kind: out.gauge_kind.clone(),
        reference_kind: out.reference_kind.clone(),
        reference_energy_ha: out.reference_energy_ha,
        lattice_vectors_bohr: out.lattice_vectors_bohr,
        orbitals: out.orbitals.clone(),
        wigner_seitz_points: out.wigner_seitz_points,
        hr_hermiticity_defect_ha: out.hr_hermiticity_defect_ha,
        source_toml_path: prov.resolved_toml_path.display().to_string(),
        source_toml_sha256: prov.raw_toml_sha256.clone(),
        canonical_toml_sha256: prov.canonical_toml_sha256.clone(),
        pseudopotentials: prov.pseudopotentials.clone(),
        hr_json_file,
        hr_json_sha256: sha256(&hr_json_bytes),
        hr_dat_file,
        hr_dat_sha256: sha256(&hr_dat_bytes),
    };
    Ok((rec, hr_json_bytes, hr_dat_bytes))
}

struct PreparedCacheWrite<'a> {
    work_dir: &'a Path,
    cache_key: &'a str,
    producer: &'a ProducerIdentity,
    producer_fingerprint_sha256: &'a str,
    symmetric_leads: bool,
    left_prov: &'a DftComponentProvenance,
    right_prov: &'a DftComponentProvenance,
    device_prov: &'a DftComponentProvenance,
    left_out: &'a SubspaceComponentOutput,
    right_out: &'a SubspaceComponentOutput,
    device_out: &'a SubspaceComponentOutput,
}

fn commit_cache_bundle(req: PreparedCacheWrite<'_>) -> Result<String, WorkflowError> {
    let cache_root = req.work_dir.join("cache");
    fs::create_dir_all(&cache_root).map_err(|source| WorkflowError::Io {
        path: cache_root.clone(),
        source,
    })?;
    let target_dir = cache_root.join(req.cache_key);
    let tmp_dir = cache_root.join(format!(".tmp-cache-{}", next_tmp_suffix()));
    fs::create_dir_all(&tmp_dir).map_err(|source| WorkflowError::Io {
        path: tmp_dir.clone(),
        source,
    })?;

    let stage_result = (|| -> Result<String, WorkflowError> {
        let (left_rec, left_json, left_dat) =
            build_component_files("left", req.left_prov, req.left_out)?;
        let (right_rec, right_json, right_dat) =
            build_component_files("right", req.right_prov, req.right_out)?;
        let (dev_rec, dev_json, dev_dat) =
            build_component_files("device", req.device_prov, req.device_out)?;

        write_synced_file(&tmp_dir.join(&left_rec.hr_json_file), &left_json)?;
        write_synced_file(&tmp_dir.join(&left_rec.hr_dat_file), &left_dat)?;
        write_synced_file(&tmp_dir.join(&right_rec.hr_json_file), &right_json)?;
        write_synced_file(&tmp_dir.join(&right_rec.hr_dat_file), &right_dat)?;
        write_synced_file(&tmp_dir.join(&dev_rec.hr_json_file), &dev_json)?;
        write_synced_file(&tmp_dir.join(&dev_rec.hr_dat_file), &dev_dat)?;

        let bundle = CacheBundleRecord {
            cache_schema_version: CACHE_SCHEMA_VERSION.to_string(),
            engine_version: req.producer.package_version.clone(),
            producer_identity: req.producer.clone(),
            producer_fingerprint_sha256: req.producer_fingerprint_sha256.to_string(),
            scope: WORKFLOW_SCOPE_TAG.to_string(),
            cache_key: req.cache_key.to_string(),
            symmetric_leads: req.symmetric_leads,
            left: left_rec,
            right: right_rec,
            device: dev_rec,
        };
        let mut bundle_bytes = serde_json::to_vec_pretty(&bundle)
            .map_err(|e| WorkflowError::Cache(format!("failed to serialize bundle.json: {e}")))?;
        bundle_bytes.push(b'\n');
        let bundle_sha256 = sha256(&bundle_bytes);
        write_synced_file(&tmp_dir.join("bundle.json"), &bundle_bytes)?;
        Ok(bundle_sha256)
    })();

    let bundle_sha256 = match stage_result {
        Ok(sha) => sha,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }
    };

    if target_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(WorkflowError::Cache(format!(
            "cache directory {} appeared concurrently",
            target_dir.display()
        )));
    }
    if let Err(source) = fs::rename(&tmp_dir, &target_dir) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(WorkflowError::Io {
            path: target_dir,
            source,
        });
    }

    let active = ActiveCachePointer {
        cache_schema_version: CACHE_SCHEMA_VERSION.to_string(),
        engine_version: req.producer.package_version.clone(),
        producer_identity: req.producer.clone(),
        producer_fingerprint_sha256: req.producer_fingerprint_sha256.to_string(),
        cache_key: req.cache_key.to_string(),
        bundle_sha256: bundle_sha256.clone(),
    };
    let mut active_bytes = serde_json::to_vec_pretty(&active)
        .map_err(|e| WorkflowError::Cache(format!("failed to serialize active.json: {e}")))?;
    active_bytes.push(b'\n');
    write_file_atomic(&cache_root.join("active.json"), &active_bytes)?;
    Ok(bundle_sha256)
}

fn verify_component_on_disk(
    label: &str,
    cache_dir: &Path,
    rec: &BundleComponentRecord,
) -> Result<(RealSpaceHamiltonian, PathBuf), WorkflowError> {
    if !rec.certified_scf {
        return Err(WorkflowError::Cache(format!(
            "cached component {label} has certified_scf = false; refusing uncertified state"
        )));
    }
    if !rec.scf_summary.converged {
        return Err(WorkflowError::Cache(format!(
            "cached component {label} records converged = false"
        )));
    }

    // Verify cached exact hr.json and Wannier90 hr.dat digests.
    let hr_json_path = cache_dir.join(&rec.hr_json_file);
    let hr_json_bytes = fs::read(&hr_json_path).map_err(|e| {
        WorkflowError::Cache(format!(
            "missing or unreadable cached {} ({}): {e}",
            rec.hr_json_file,
            hr_json_path.display()
        ))
    })?;
    let actual_json_sha = sha256(&hr_json_bytes);
    if actual_json_sha != rec.hr_json_sha256 {
        return Err(WorkflowError::Cache(format!(
            "tampered cached {}: SHA-256 mismatch (expected {}, found {actual_json_sha})",
            rec.hr_json_file, rec.hr_json_sha256
        )));
    }

    let hr_dat_path = cache_dir.join(&rec.hr_dat_file);
    let hr_dat_bytes = fs::read(&hr_dat_path).map_err(|e| {
        WorkflowError::Cache(format!(
            "missing or unreadable cached {} ({}): {e}",
            rec.hr_dat_file,
            hr_dat_path.display()
        ))
    })?;
    let actual_dat_sha = sha256(&hr_dat_bytes);
    if actual_dat_sha != rec.hr_dat_sha256 {
        return Err(WorkflowError::Cache(format!(
            "tampered cached {}: SHA-256 mismatch (expected {}, found {actual_dat_sha})",
            rec.hr_dat_file, rec.hr_dat_sha256
        )));
    }

    // Verify source DFT TOML still exists and matches its recorded SHA-256.
    let src_toml_path = Path::new(&rec.source_toml_path);
    let src_toml_bytes = fs::read(src_toml_path).map_err(|e| {
        WorkflowError::Cache(format!(
            "source DFT TOML for {label} missing or unreadable ({}): {e}",
            src_toml_path.display()
        ))
    })?;
    let actual_toml_sha = sha256(&src_toml_bytes);
    if actual_toml_sha != rec.source_toml_sha256 {
        return Err(WorkflowError::Cache(format!(
            "source DFT TOML for {label} ({}) changed since cache creation (expected {}, found {actual_toml_sha}); stale cache rejected",
            src_toml_path.display(),
            rec.source_toml_sha256
        )));
    }

    // Verify every referenced UPF file still exists and matches its recorded SHA-256.
    for pp in &rec.pseudopotentials {
        let pp_path = Path::new(&pp.path);
        let pp_bytes = fs::read(pp_path).map_err(|e| {
            WorkflowError::Cache(format!(
                "source UPF for {label} species {} missing or unreadable ({}): {e}",
                pp.species,
                pp_path.display()
            ))
        })?;
        let actual_pp_sha = sha256(&pp_bytes);
        if actual_pp_sha != pp.sha256 {
            return Err(WorkflowError::Cache(format!(
                "source UPF for {label} species {} ({}) changed since cache creation (expected {}, found {actual_pp_sha}); stale cache rejected",
                pp.species,
                pp_path.display(),
                pp.sha256
            )));
        }
    }

    let hr = deserialize_hr_json(&hr_json_bytes)?;
    Ok((hr, hr_dat_path))
}

fn inspect_cache_json_header(what: &str, path: &Path, bytes: &[u8]) -> Result<(), WorkflowError> {
    let raw: Value = serde_json::from_slice(bytes)
        .map_err(|e| WorkflowError::Cache(format!("corrupt {what} at {}: {e}", path.display())))?;
    let Some(obj) = raw.as_object() else {
        return Err(WorkflowError::Cache(format!(
            "corrupt {what} at {}: expected JSON object",
            path.display()
        )));
    };
    let schema = obj.get("cache_schema_version").and_then(Value::as_str);
    if schema != Some(CACHE_SCHEMA_VERSION) {
        return Err(WorkflowError::Cache(format!(
            "legacy or incompatible {what} schema version {schema:?} at {} (expected {CACHE_SCHEMA_VERSION:?}); re-run mode = \"run\" to rebuild cache",
            path.display()
        )));
    }
    if !matches!(obj.get("producer_identity"), Some(Value::Object(_))) {
        return Err(WorkflowError::Cache(format!(
            "legacy or incomplete {what} at {}: missing required producer_identity object (expected {CACHE_SCHEMA_VERSION:?}); re-run mode = \"run\" to rebuild cache",
            path.display()
        )));
    }
    if !matches!(
        obj.get("producer_fingerprint_sha256"),
        Some(Value::String(_))
    ) {
        return Err(WorkflowError::Cache(format!(
            "legacy or incomplete {what} at {}: missing required producer_fingerprint_sha256 (expected {CACHE_SCHEMA_VERSION:?}); re-run mode = \"run\" to rebuild cache",
            path.display()
        )));
    }
    Ok(())
}

fn load_and_verify_cache_bundle(
    work_dir: &Path,
    cache_key: &str,
    expected_bundle_sha256: Option<&str>,
    expected_producer: &ProducerIdentity,
) -> Result<LoadedCacheBundle, WorkflowError> {
    expected_producer.validate_for_persistent_cache()?;
    validate_sha256_hex("cache_key", cache_key)?;
    let cache_dir = work_dir.join("cache").join(cache_key);
    let bundle_path = cache_dir.join("bundle.json");
    let bundle_bytes = fs::read(&bundle_path).map_err(|e| {
        WorkflowError::Cache(format!(
            "cache bundle missing at {}: {e}",
            bundle_path.display()
        ))
    })?;
    let actual_bundle_sha = sha256(&bundle_bytes);
    if let Some(expected) = expected_bundle_sha256
        && actual_bundle_sha != expected
    {
        return Err(WorkflowError::Cache(format!(
            "bundle.json SHA-256 mismatch against active.json (expected {expected}, found {actual_bundle_sha})"
        )));
    }
    inspect_cache_json_header("bundle.json", &bundle_path, &bundle_bytes)?;
    let bundle: CacheBundleRecord = serde_json::from_slice(&bundle_bytes).map_err(|e| {
        WorkflowError::Cache(format!(
            "corrupt bundle.json at {}: {e}",
            bundle_path.display()
        ))
    })?;
    if bundle.cache_schema_version != CACHE_SCHEMA_VERSION {
        return Err(WorkflowError::Cache(format!(
            "cache schema mismatch: expected {CACHE_SCHEMA_VERSION:?}, found {:?}",
            bundle.cache_schema_version
        )));
    }
    if bundle.engine_version != bundle.producer_identity.package_version {
        return Err(WorkflowError::Cache(format!(
            "bundle.json engine_version {:?} disagrees with producer_identity.package_version {:?}",
            bundle.engine_version, bundle.producer_identity.package_version
        )));
    }
    let recomputed_fp = bundle.producer_identity.fingerprint_sha256()?;
    if bundle.producer_fingerprint_sha256 != recomputed_fp {
        return Err(WorkflowError::Cache(format!(
            "tampered producer_fingerprint_sha256 in bundle.json at {}: recorded {:?} != recomputed {recomputed_fp:?}",
            bundle_path.display(),
            bundle.producer_fingerprint_sha256
        )));
    }
    validate_same_producer(expected_producer, &bundle.producer_identity)?;
    if bundle.cache_key != cache_key {
        return Err(WorkflowError::Cache(format!(
            "bundle.json cache_key {:?} does not match directory key {cache_key:?}",
            bundle.cache_key
        )));
    }
    let recomputed_key = recompute_bundle_cache_key(&bundle);
    if recomputed_key != cache_key {
        return Err(WorkflowError::Cache(format!(
            "bundle.json provenance digest mismatch: recomputed cache_key {recomputed_key:?} != {cache_key:?}"
        )));
    }

    let (left_hr, left_hr_dat_path) = verify_component_on_disk("left", &cache_dir, &bundle.left)?;
    let (right_hr, right_hr_dat_path) =
        verify_component_on_disk("right", &cache_dir, &bundle.right)?;
    let (device_hr, device_hr_dat_path) =
        verify_component_on_disk("device", &cache_dir, &bundle.device)?;

    Ok(LoadedCacheBundle {
        cache_key: cache_key.to_string(),
        bundle_sha256: actual_bundle_sha,
        bundle,
        left_hr,
        right_hr,
        device_hr,
        left_hr_dat_path,
        right_hr_dat_path,
        device_hr_dat_path,
    })
}

fn read_active_pointer(
    work_dir: &Path,
    expected_producer: &ProducerIdentity,
) -> Result<ActiveCachePointer, WorkflowError> {
    expected_producer.validate_for_persistent_cache()?;
    let active_path = work_dir.join("cache").join("active.json");
    let bytes = fs::read(&active_path).map_err(|e| {
        WorkflowError::Cache(format!(
            "cannot resolve active cache at {} (run mode = \"run\" first or supply negf.cache_key): {e}",
            active_path.display()
        ))
    })?;
    inspect_cache_json_header("active.json", &active_path, &bytes)?;
    let ptr: ActiveCachePointer = serde_json::from_slice(&bytes).map_err(|e| {
        WorkflowError::Cache(format!(
            "corrupt active.json at {}: {e}",
            active_path.display()
        ))
    })?;
    if ptr.cache_schema_version != CACHE_SCHEMA_VERSION {
        return Err(WorkflowError::Cache(format!(
            "active.json schema mismatch: expected {CACHE_SCHEMA_VERSION:?}, found {:?}",
            ptr.cache_schema_version
        )));
    }
    if ptr.engine_version != ptr.producer_identity.package_version {
        return Err(WorkflowError::Cache(format!(
            "active.json engine_version {:?} disagrees with producer_identity.package_version {:?}",
            ptr.engine_version, ptr.producer_identity.package_version
        )));
    }
    let recomputed_fp = ptr.producer_identity.fingerprint_sha256()?;
    if ptr.producer_fingerprint_sha256 != recomputed_fp {
        return Err(WorkflowError::Cache(format!(
            "tampered producer_fingerprint_sha256 in active.json at {}: recorded {:?} != recomputed {recomputed_fp:?}",
            active_path.display(),
            ptr.producer_fingerprint_sha256
        )));
    }
    validate_same_producer(expected_producer, &ptr.producer_identity)?;
    validate_sha256_hex("active.json cache_key", &ptr.cache_key)?;
    validate_sha256_hex("active.json bundle_sha256", &ptr.bundle_sha256)?;
    Ok(ptr)
}

// ============================================================================
// Mode Execution: Run vs Reuse
// ============================================================================

fn execute_run_mode(
    validated: &ValidatedWorkflow,
    spec: &NegfRunSpec,
    provider: &mut dyn SubspaceProvider,
    producer: &ProducerIdentity,
) -> Result<WorkflowInvocationReport, WorkflowError> {
    let _lock = WorkDirLock::acquire(&validated.work_dir)?;

    let left_path = resolve_rel(&validated.base_dir, &spec.dft.left);
    let device_path = resolve_rel(&validated.base_dir, &spec.dft.device);
    let left_prov = inspect_dft_component(&left_path)?;
    let device_prov = inspect_dft_component(&device_path)?;

    let (right_prov, reuse_left_for_right) = if spec.dft.symmetric_leads {
        if let Some(r_raw) = &spec.dft.right {
            let right_path = resolve_rel(&validated.base_dir, r_raw);
            let rp = inspect_dft_component(&right_path)?;
            if !component_identity_matches(&left_prov, &rp) {
                return Err(WorkflowError::Validation(format!(
                    "[negf.dft]: symmetric_leads = true but right ({}) differs from left ({}) in canonical DFT TOML or UPF content hashes",
                    right_path.display(),
                    left_path.display()
                )));
            }
            (rp, true)
        } else {
            (left_prov.clone(), true)
        }
    } else {
        let r_raw = spec.dft.right.as_ref().ok_or_else(|| {
            WorkflowError::Validation(
                "[negf.dft]: `right` is required when `symmetric_leads = false`".to_string(),
            )
        })?;
        let right_path = resolve_rel(&validated.base_dir, r_raw);
        let rp = inspect_dft_component(&right_path)?;
        let identical = component_identity_matches(&left_prov, &rp);
        (rp, identical)
    };

    let producer_fp = producer.fingerprint_sha256()?;
    let cache_key = compute_cache_key(
        producer,
        &producer_fp,
        spec.dft.symmetric_leads,
        &left_prov,
        &right_prov,
        &device_prov,
    );
    let cache_dir = validated.work_dir.join("cache").join(&cache_key);

    let (loaded, dft_invoked, cache_hit) = if cache_dir.exists() {
        let loaded = load_and_verify_cache_bundle(&validated.work_dir, &cache_key, None, producer)?;
        // Refresh active.json to point to this verified cache key.
        let active = ActiveCachePointer {
            cache_schema_version: CACHE_SCHEMA_VERSION.to_string(),
            engine_version: producer.package_version.clone(),
            producer_identity: producer.clone(),
            producer_fingerprint_sha256: producer_fp.clone(),
            cache_key: loaded.cache_key.clone(),
            bundle_sha256: loaded.bundle_sha256.clone(),
        };
        let mut active_bytes = serde_json::to_vec_pretty(&active)
            .map_err(|e| WorkflowError::Cache(format!("failed to serialize active.json: {e}")))?;
        active_bytes.push(b'\n');
        write_file_atomic(
            &validated.work_dir.join("cache").join("active.json"),
            &active_bytes,
        )?;
        (loaded, false, true)
    } else {
        let left_out = provider.compute_component(&left_prov.resolved_toml_path)?;
        let right_out = if reuse_left_for_right {
            left_out.clone()
        } else {
            provider.compute_component(&right_prov.resolved_toml_path)?
        };
        let device_out = provider.compute_component(&device_prov.resolved_toml_path)?;
        let bundle_sha = commit_cache_bundle(PreparedCacheWrite {
            work_dir: &validated.work_dir,
            cache_key: &cache_key,
            producer,
            producer_fingerprint_sha256: &producer_fp,
            symmetric_leads: spec.dft.symmetric_leads,
            left_prov: &left_prov,
            right_prov: &right_prov,
            device_prov: &device_prov,
            left_out: &left_out,
            right_out: &right_out,
            device_out: &device_out,
        })?;
        let loaded = load_and_verify_cache_bundle(
            &validated.work_dir,
            &cache_key,
            Some(&bundle_sha),
            producer,
        )?;
        (loaded, true, false)
    };

    execute_named_runs(
        &validated.work_dir,
        "run",
        dft_invoked,
        cache_hit,
        &loaded,
        &spec.junction,
        &spec.runs,
    )
}

fn execute_reuse_mode(
    validated: &ValidatedWorkflow,
    spec: &NegfReuseSpec,
    producer: &ProducerIdentity,
) -> Result<WorkflowInvocationReport, WorkflowError> {
    if !validated.work_dir.is_dir() {
        return Err(WorkflowError::Cache(format!(
            "work_dir {} does not exist in mode = \"reuse\"",
            validated.work_dir.display()
        )));
    }
    let _lock = WorkDirLock::acquire(&validated.work_dir)?;

    let (cache_key, expected_bundle_sha) = match &spec.cache_key {
        Some(key) => (key.clone(), None),
        None => {
            let ptr = read_active_pointer(&validated.work_dir, producer)?;
            (ptr.cache_key, Some(ptr.bundle_sha256))
        }
    };
    let loaded = load_and_verify_cache_bundle(
        &validated.work_dir,
        &cache_key,
        expected_bundle_sha.as_deref(),
        producer,
    )?;

    execute_named_runs(
        &validated.work_dir,
        "reuse",
        false,
        true,
        &loaded,
        &spec.junction,
        &spec.runs,
    )
}

// ============================================================================
// Named Run Execution, Atomic Output Staging & Partial-Failure Accounting
// ============================================================================

fn build_device_mapping(
    junction: &JunctionConfig,
    loaded: &LoadedCacheBundle,
    packing: PackingPolicy,
    hermiticity_tol: f64,
) -> Result<DeviceMapping, WorkflowError> {
    if let Some(m) = &junction.mapping {
        return Ok(DeviceMapping {
            left_outer_pl: m.left_outer.clone(),
            left_inner_pl: m.left_inner.clone(),
            central_region: m.central.clone(),
            right_inner_pl: m.right_inner.clone(),
            right_outer_pl: m.right_outer.clone(),
        });
    }
    let axis = junction.axis.to_transport_axis();
    let pl_l = build_principal_layer(&loaded.left_hr, axis, [0.0, 0.0], packing, hermiticity_tol)
        .map_err(|e| WorkflowError::Solver(format!("left principal layer: {e}")))?;
    let pl_r = build_principal_layer(&loaded.right_hr, axis, [0.0, 0.0], packing, hermiticity_tol)
        .map_err(|e| WorkflowError::Solver(format!("right principal layer: {e}")))?;
    DeviceMapping::contiguous(
        pl_l.layer_dim(),
        pl_r.layer_dim(),
        loaded.device_hr.num_wann,
    )
    .map_err(|e| WorkflowError::Solver(format!("contiguous device mapping: {e}")))
}

fn build_junction_spec<'a>(
    junction: &JunctionConfig,
    loaded: &'a LoadedCacheBundle,
) -> Result<DeviceJunctionSpec<'a>, WorkflowError> {
    let tolerances = resolve_interface_tolerances(junction.tolerances)?;
    let packing = match junction.packing {
        Some(p) => PackingPolicy::Truncated {
            max_layer_cells: p.max_layer_cells,
            max_dropped_norm: p.max_dropped_norm_ha,
        },
        None => PackingPolicy::default(),
    };
    let mapping = build_device_mapping(junction, loaded, packing, tolerances.hermiticity_tol)?;
    let alignment = match junction.alignment {
        AlignmentSpec::ShiftDeviceToLeads => AlignmentMode::AutoScalar {
            require_symmetric_shift: junction.require_symmetric_shift_ha,
        },
        AlignmentSpec::None => AlignmentMode::FixedScalar {
            delta_e_left: 0.0,
            delta_e_right: 0.0,
        },
    };
    Ok(DeviceJunctionSpec {
        left_lead: &loaded.left_hr,
        right_lead: &loaded.right_hr,
        device_supercell: &loaded.device_hr,
        axis: junction.axis.to_transport_axis(),
        mapping,
        left_packing: packing,
        right_packing: packing,
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment,
        wrap_policy: junction.wrap_around.to_policy(),
        energy_frame: junction.energy_frame.to_energy_frame(),
        tolerances,
    })
}

fn alignment_report_json(rpt: &DeviceAlignmentReport) -> Value {
    json!({
        "delta_e_left_ha": rpt.delta_e_left,
        "delta_e_right_ha": rpt.delta_e_right,
        "delta_e_left_ev": from_hartree(rpt.delta_e_left, EnergyUnit::ElectronVolt),
        "delta_e_right_ev": from_hartree(rpt.delta_e_right, EnergyUnit::ElectronVolt),
        "n_pl_left": rpt.n_pl_left,
        "n_pl_right": rpt.n_pl_right,
        "layer_dim_left": rpt.layer_dim_left,
        "layer_dim_right": rpt.layer_dim_right,
        "device_dim": rpt.device_dim,
        "max_delta_h00_left": rpt.max_delta_h00_left,
        "max_delta_h01_left": rpt.max_delta_h01_left,
        "max_delta_h00_right": rpt.max_delta_h00_right,
        "max_delta_h01_right": rpt.max_delta_h01_right,
        "max_delta_range_left": rpt.max_delta_range_left,
        "max_delta_range_right": rpt.max_delta_range_right,
        "max_delta_wrap": rpt.max_delta_wrap,
        "exact_packing": rpt.exact_packing_left && rpt.exact_packing_right,
    })
}

fn execute_single_run(
    runs_root: &Path,
    mode: &str,
    dft_invoked: bool,
    loaded: &LoadedCacheBundle,
    junction: &JunctionConfig,
    run: &NamedTransportRun,
    case_id: &str,
) -> Result<Vec<String>, WorkflowError> {
    let target_dir = runs_root.join(run.name());
    if target_dir.exists() {
        return Err(WorkflowError::Validation(format!(
            "output directory {} already exists; refusing to overwrite existing run",
            target_dir.display()
        )));
    }

    let spec = build_junction_spec(junction, loaded)?;
    let (staged_files, alignment_json): (Vec<(String, Vec<u8>)>, Value) = match run {
        NamedTransportRun::Transmission(r) => {
            let energies_user = match (&r.energies, r.energy_grid) {
                (Some(e), None) => e.clone(),
                (None, Some(g)) => g.expand("energy_grid")?,
                _ => unreachable!("validated upfront"),
            };
            let energies_ha: Vec<f64> = energies_user
                .iter()
                .map(|&e| r.energy_unit.to_ha(e))
                .collect();
            let eta_ha = r.energy_unit.to_ha(r.eta);
            let k_mesh = TransverseMesh::uniform(r.k_perp, [0.0, 0.0])
                .map_err(|e| WorkflowError::Solver(e.to_string()))?;
            let solver_settings = SolverSettings {
                eta: eta_ha,
                hermiticity_tol: spec.tolerances.hermiticity_tol,
                ..SolverSettings::default()
            };
            let res = device_transmission(&spec, &k_mesh, &energies_ha, &solver_settings)
                .map_err(|e| WorkflowError::Solver(format!("device_transmission failed: {e}")))?;

            let mut csv = String::from(
                "energy_ha,energy_ev,transmission,transmission_reverse,max_reverse_diff,max_transmission_imag,max_ward_relative_error,min_eig_gamma,max_im_trace_surface\n",
            );
            let mut pts_json = Vec::with_capacity(res.points.len());
            let gs = f64::from(r.spin_degeneracy);
            for p in &res.points {
                let e_ev = from_hartree(p.energy, EnergyUnit::ElectronVolt);
                writeln!(
                    csv,
                    "{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
                    p.energy,
                    e_ev,
                    p.transmission,
                    p.transmission_reverse,
                    p.max_reverse_diff,
                    p.max_transmission_imag,
                    p.max_ward_relative_error,
                    p.min_eig_gamma,
                    p.max_im_trace_surface,
                )
                .unwrap();
                pts_json.push(json!({
                    "energy_ha": p.energy,
                    "energy_ev": e_ev,
                    "transmission": p.transmission,
                    "transmission_reverse": p.transmission_reverse,
                    "conductance_e2_over_h": gs * p.transmission,
                    "max_reverse_diff": p.max_reverse_diff,
                    "max_transmission_imag": p.max_transmission_imag,
                    "max_ward_relative_error": p.max_ward_relative_error,
                    "min_eig_gamma": p.min_eig_gamma,
                    "max_im_trace_surface": p.max_im_trace_surface,
                }));
            }
            let align_json = alignment_report_json(&res.alignment_report);
            let report = json!({
                "kind": "baandi_negf_device_p2b",
                "scope": WORKFLOW_SCOPE_TAG,
                "case_id": case_id,
                "run_name": r.name,
                "cache_key": loaded.cache_key,
                "left_hr_dat": loaded.left_hr_dat_path.display().to_string(),
                "right_hr_dat": loaded.right_hr_dat_path.display().to_string(),
                "device_hr_dat": loaded.device_hr_dat_path.display().to_string(),
                "energy_unit": r.energy_unit.as_str(),
                "eta_ha": eta_ha,
                "k_perp_dims": r.k_perp,
                "k_perp_count": res.k_mesh.len(),
                "spin_degeneracy": r.spin_degeneracy,
                "axis": junction.axis.as_str(),
                "alignment": align_json,
                "points": pts_json,
            });
            let mut report_bytes = serde_json::to_vec_pretty(&report)
                .map_err(|e| WorkflowError::Solver(format!("json encode: {e}")))?;
            report_bytes.push(b'\n');
            (
                vec![
                    ("negf_device.json".to_string(), report_bytes),
                    ("negf_device_transmission.csv".to_string(), csv.into_bytes()),
                ],
                align_json,
            )
        }
        NamedTransportRun::Iv(r) => {
            let biases_user = match (&r.biases, r.bias_grid) {
                (Some(b), None) => b.clone(),
                (None, Some(g)) => g.expand("bias_grid")?,
                _ => unreachable!("validated upfront"),
            };
            let biases_ha: Vec<f64> = biases_user
                .iter()
                .map(|&b| r.energy_unit.to_ha(b))
                .collect();
            let eta_ha = r.energy_unit.to_ha(r.eta);
            let ef_ha = r.energy_unit.to_ha(r.fermi_energy);
            let (tl_k, tr_k) = resolve_iv_temperatures(r)?;
            let kt_l = kelvin_to_ha(tl_k);
            let kt_r = kelvin_to_ha(tr_k);
            let abs_tol_ha = r
                .abs_tol
                .map(|v| r.energy_unit.to_ha(v))
                .unwrap_or(DEFAULT_ABS_TOL);
            let breakpoints_ha: Vec<f64> = r
                .breakpoints
                .as_ref()
                .map(|bps| bps.iter().map(|&v| r.energy_unit.to_ha(v)).collect())
                .unwrap_or_default();

            let iv_cfg = LandauerIvConfig {
                fermi_energy: ef_ha,
                kt_left: kt_l,
                kt_right: kt_r,
                bias_split: r.bias_split,
                spin_degeneracy: r.spin_degeneracy,
                tail_multiplier: r.tail_multiplier.unwrap_or(DEFAULT_TAIL_MULTIPLIER),
                abs_tol: abs_tol_ha,
                rel_tol: r.rel_tol.unwrap_or(DEFAULT_REL_TOL),
                max_evaluations: r.max_evaluations.unwrap_or(DEFAULT_MAX_EVALUATIONS),
                breakpoints: breakpoints_ha,
            };
            let k_mesh = TransverseMesh::uniform(r.k_perp, [0.0, 0.0])
                .map_err(|e| WorkflowError::Solver(e.to_string()))?;
            let solver_settings = SolverSettings {
                eta: eta_ha,
                hermiticity_tol: spec.tolerances.hermiticity_tol,
                ..SolverSettings::default()
            };
            let res = device_landauer_iv(&spec, &k_mesh, &biases_ha, &iv_cfg, &solver_settings)
                .map_err(|e| WorkflowError::Solver(format!("device_landauer_iv failed: {e}")))?;

            let g0_siemens = (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C) / PLANCK_H_J_S;
            let mut csv = String::from(
                "bias_ev,bias_ha,current_e_over_h_ev,current_e_over_h_ha,current_au,current_amps,conductance_e2_over_h,conductance_au,conductance_siemens,current_err_ha,conductance_err,current_evals,conductance_evals\n",
            );
            let mut pts_json = Vec::with_capacity(res.points.len());
            for p in &res.points {
                let bias_ev = from_hartree(p.bias, EnergyUnit::ElectronVolt);
                let i_ev = p.current_e_over_h * HARTREE_IN_EV;
                let i_amps = i_ev * g0_siemens;
                let g_siemens = p.conductance_e2_over_h * g0_siemens;
                writeln!(
                    csv,
                    "{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{},{}",
                    bias_ev,
                    p.bias,
                    i_ev,
                    p.current_e_over_h,
                    p.current_au,
                    i_amps,
                    p.conductance_e2_over_h,
                    p.conductance_au,
                    g_siemens,
                    p.current_error_estimate,
                    p.conductance_error_estimate,
                    p.current_evaluations,
                    p.conductance_evaluations,
                )
                .unwrap();
                pts_json.push(json!({
                    "bias_ev": bias_ev,
                    "bias_ha": p.bias,
                    "mu_left_ev": from_hartree(p.mu_left, EnergyUnit::ElectronVolt),
                    "mu_right_ev": from_hartree(p.mu_right, EnergyUnit::ElectronVolt),
                    "current_e_over_h_ev": i_ev,
                    "current_e_over_h_ha": p.current_e_over_h,
                    "current_au": p.current_au,
                    "current_amps": i_amps,
                    "conductance_e2_over_h": p.conductance_e2_over_h,
                    "conductance_au": p.conductance_au,
                    "conductance_siemens": g_siemens,
                    "current_error_estimate_ha": p.current_error_estimate,
                    "conductance_error_estimate": p.conductance_error_estimate,
                    "current_evaluations": p.current_evaluations,
                    "conductance_evaluations": p.conductance_evaluations,
                }));
            }
            let lin_json = res.linear_conductance.as_ref().map(|lc| {
                json!({
                    "fermi_energy_ev": from_hartree(lc.fermi_energy, EnergyUnit::ElectronVolt),
                    "kt_ha": lc.kt,
                    "conductance_e2_over_h": lc.conductance_e2_over_h,
                    "conductance_au": lc.conductance_au,
                    "conductance_siemens": lc.conductance_e2_over_h * g0_siemens,
                    "error_estimate": lc.error_estimate,
                    "evaluations": lc.evaluations,
                })
            });
            let align_json = alignment_report_json(&res.alignment_report);
            let report = json!({
                "kind": "baandi_negf_iv_p3",
                "model": IV_MODEL_TAG,
                "scope": WORKFLOW_SCOPE_TAG,
                "case_id": case_id,
                "run_name": r.name,
                "cache_key": loaded.cache_key,
                "left_hr_dat": loaded.left_hr_dat_path.display().to_string(),
                "right_hr_dat": loaded.right_hr_dat_path.display().to_string(),
                "device_hr_dat": loaded.device_hr_dat_path.display().to_string(),
                "energy_unit": r.energy_unit.as_str(),
                "fermi_energy_ha": ef_ha,
                "fermi_energy_ev": from_hartree(ef_ha, EnergyUnit::ElectronVolt),
                "temperature_left_k": tl_k,
                "temperature_right_k": tr_k,
                "bias_split": r.bias_split,
                "spin_degeneracy": r.spin_degeneracy,
                "eta_ha": eta_ha,
                "k_perp_dims": r.k_perp,
                "k_perp_count": res.k_mesh.len(),
                "axis": junction.axis.as_str(),
                "alignment": align_json,
                "linear_conductance": lin_json,
                "points": pts_json,
            });
            let mut report_bytes = serde_json::to_vec_pretty(&report)
                .map_err(|e| WorkflowError::Solver(format!("json encode: {e}")))?;
            report_bytes.push(b'\n');
            (
                vec![
                    ("negf_iv.json".to_string(), report_bytes),
                    ("negf_iv.csv".to_string(), csv.into_bytes()),
                ],
                align_json,
            )
        }
    };

    let mut file_names: Vec<String> = staged_files.iter().map(|(n, _)| n.clone()).collect();
    file_names.push("run_summary.json".to_string());

    let summary = json!({
        "scope": WORKFLOW_SCOPE_TAG,
        "mode": mode,
        "name": run.name(),
        "kind": run.kind_str(),
        "case_id": case_id,
        "status": "ok",
        "dft_invoked": dft_invoked,
        "cache_key": loaded.cache_key,
        "bundle_sha256": loaded.bundle_sha256,
        "producer_identity": &loaded.bundle.producer_identity,
        "producer_fingerprint_sha256": &loaded.bundle.producer_fingerprint_sha256,
        "symmetric_leads": loaded.bundle.symmetric_leads,
        "alignment": alignment_json,
        "outputs": file_names,
    });
    let mut summary_bytes = serde_json::to_vec_pretty(&summary)
        .map_err(|e| WorkflowError::Solver(format!("summary json encode: {e}")))?;
    summary_bytes.push(b'\n');

    // Stage atomically into runs/.tmp-<name>-<id>/ -> sync_all -> rename to runs/<name>/.
    fs::create_dir_all(runs_root).map_err(|source| WorkflowError::Io {
        path: runs_root.to_path_buf(),
        source,
    })?;
    let tmp_dir = runs_root.join(format!(".tmp-{}-{}", run.name(), next_tmp_suffix()));
    fs::create_dir_all(&tmp_dir).map_err(|source| WorkflowError::Io {
        path: tmp_dir.clone(),
        source,
    })?;

    let write_res = (|| -> Result<(), WorkflowError> {
        for (fname, bytes) in &staged_files {
            write_synced_file(&tmp_dir.join(fname), bytes)?;
        }
        write_synced_file(&tmp_dir.join("run_summary.json"), &summary_bytes)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(e);
    }
    if target_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(WorkflowError::Validation(format!(
            "output directory {} appeared concurrently; refusing overwrite",
            target_dir.display()
        )));
    }
    if let Err(source) = fs::rename(&tmp_dir, &target_dir) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(WorkflowError::Io {
            path: target_dir,
            source,
        });
    }

    Ok(file_names)
}

fn execute_named_runs(
    work_dir: &Path,
    mode: &str,
    dft_invoked: bool,
    cache_hit: bool,
    loaded: &LoadedCacheBundle,
    junction: &JunctionConfig,
    runs: &[NamedTransportRun],
) -> Result<WorkflowInvocationReport, WorkflowError> {
    let runs_root = work_dir.join("runs");
    let mut outcomes = Vec::with_capacity(runs.len());
    let mut ok_count = 0usize;
    let mut fail_count = 0usize;

    for run in runs {
        let case_id = compute_case_id(&loaded.cache_key, junction, run);
        let output_dir = runs_root.join(run.name());
        match execute_single_run(
            &runs_root,
            mode,
            dft_invoked,
            loaded,
            junction,
            run,
            &case_id,
        ) {
            Ok(output_files) => {
                ok_count += 1;
                outcomes.push(RunOutcomeReport {
                    name: run.name().to_string(),
                    kind: run.kind_str().to_string(),
                    case_id,
                    status: RunOutcomeStatus::Ok,
                    output_dir,
                    error: None,
                    output_files,
                });
            }
            Err(e) => {
                fail_count += 1;
                outcomes.push(RunOutcomeReport {
                    name: run.name().to_string(),
                    kind: run.kind_str().to_string(),
                    case_id,
                    status: RunOutcomeStatus::Failed,
                    output_dir,
                    error: Some(e.to_string()),
                    output_files: Vec::new(),
                });
            }
        }
    }

    let status = match (ok_count, fail_count) {
        (_, 0) => InvocationStatus::Ok,
        (0, _) => InvocationStatus::Failed,
        (_, _) => InvocationStatus::PartialFailure,
    };

    Ok(WorkflowInvocationReport {
        scope: WORKFLOW_SCOPE_TAG.to_string(),
        mode: mode.to_string(),
        status,
        dft_invoked,
        cache_hit,
        cache_key: loaded.cache_key.clone(),
        bundle_sha256: loaded.bundle_sha256.clone(),
        work_dir: work_dir.to_path_buf(),
        runs: outcomes,
    })
}
