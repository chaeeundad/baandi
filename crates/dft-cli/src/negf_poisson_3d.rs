//! Strictly model-only 3D self-consistent open-boundary Poisson-NEGF CLI & TOML driver
//! (`[task] type = "negf-poisson-3d-model"` + `[negf_poisson_3d_model]`).
//!
//! # Scientific honesty & isolation boundary
//! - Strictly isolated from plane-wave Kohn-Sham DFT (`Config`): rejects all
//!   production DFT, workflow, and `[negf]` tables before struct deserialization
//!   and enforces `#[serde(deny_unknown_fields)]` on every TOML and JSON struct.
//! - Supports ONLY orthonormal (`S = I`) Hartree-unit (`"Ha"` / `"hartree"`)
//!   tight-binding `TwoTerminalSystem` and `WideBandSystem` models coupled to
//!   `dft_engine::negf_poisson_3d::solve_poisson_negf_3d` (`MODEL_TAG =
//!   "tight_binding_poisson_negf_3d_model"`).
//! - Shares zero-bias equilibrium `rho_ref` in memory across samples and (when
//!   `cache = "reuse"`) persists verified entries gated by strict
//!   `workflow::ProducerIdentity` checks.

use crate::{
    bands::err,
    run::{RunError, sha256},
    task::{self, TaskTable, TaskType},
    workflow::{
        ProducerIdentity, WorkflowCacheMode, current_producer_identity, validate_same_producer,
    },
};
use dft_engine::negf_poisson_3d::{
    BasisGridMap, MODEL_TAG, NegfPoisson3dConfig, NegfPoisson3dError, NegfPoisson3dResult,
    ReferenceDensityMatrix, solve_poisson_negf_3d,
};
use dft_negf::{
    greens::{DecimationSettings, hermiticity_deviation},
    keldysh_scf::{
        ContourAnchor, DEFAULT_ANCHOR_TOL, DEFAULT_ANDERSON_DEPTH, DEFAULT_CONTOUR_TOL,
        DEFAULT_IMAG_AXIS_SCALE, DEFAULT_MAX_OZAKI_POLES, DEFAULT_MAX_QUAD_EVALS,
        DEFAULT_OZAKI_POLES, DEFAULT_QUAD_ABS_TOL, DEFAULT_QUAD_REL_TOL, DEFAULT_SCF_MAX_ITER,
        DEFAULT_SCF_MIXING, DEFAULT_SCF_TOL, DEFAULT_TAIL_MULTIPLIER, KeldyshConfig, KeldyshSystem,
        MIN_TAIL_MULTIPLIER, WideBandSystem, keldysh_density_matrix,
    },
    two_terminal::{self, Lead, SolverSettings, SurfaceMethod, TwoTerminalSystem},
};
use dft_physics::mixed_poisson::MixedPoissonGrid;
use dft_units::Bohr;
use faer::Mat;
use ndarray::Array3;
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    io::Write as _,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

pub const PLAN_SCHEMA_VERSION: u32 = 1;
pub const RESULT_SCHEMA_VERSION: u32 = 1;
pub const SAMPLE_SCHEMA_VERSION: u32 = 1;
pub const MODEL_FILE_SCHEMA_VERSION: u32 = 1;
pub const RHO_REF_CACHE_SCHEMA_VERSION: u32 = 1;
pub const RHO_REF_CACHE_KIND: &str = "baandi_negf_poisson_3d_rho_ref_v1";

static TMP_SERIAL: AtomicUsize = AtomicUsize::new(0);

/// Explicit scientific-honesty scope limitations stamped into every plan and result.
pub const LIMITATIONS: &[&str] = &[
    "Strictly model-only orthonormal (S = I) tight-binding 3D Poisson-NEGF coupling in Hartree atomic units (model_tag = tight_binding_poisson_negf_3d_model).",
    "Does NOT perform full 3D plane-wave Kohn-Sham DFT (no V_xc[n(r)], no ionic cores, no pseudopotentials, no k-point sampling).",
    "Non-orthogonal overlap matrices (S != I), non-Hartree units, collinear/non-collinear spin polarization, spatially varying permittivity eps(r), interior gate Dirichlet masks, and multi-rank MPI are unsupported and rejected fail-closed.",
    "Constant relative permittivity eps_r >= 1 on an orthorhombic grid with periodic (x, y) and Dirichlet electrode planes at z_0 = 0 and z_{nz - 1} = L_z.",
    "For TwoTerminalSystem, signed-terminal Meir-Wingreen bias-window continuity includes explicit O(eta) numerical broadening leakage (vanishes as eta -> 0).",
];

/// Forbidden production-DFT, post-SCF, workflow, and colliding top-level TOML tables.
const FORBIDDEN_TOP_LEVEL_TABLES: &[&str] = &[
    "system",
    "structure",
    "lattice",
    "atoms",
    "pseudopotentials",
    "basis",
    "kpoints",
    "scf",
    "xc",
    "spin",
    "occupations",
    "symmetry",
    "compat",
    "pseudo",
    "hubbard",
    "mixed_basis",
    "solvation",
    "embedding",
    "dispersion",
    "ces",
    "relax",
    "md",
    "phonon",
    "bands",
    "dos",
    "nscf",
    "response",
    "rpa",
    "subspace",
    "crpa",
    "workflow",
    "negf",
    "preflight",
    "performance",
    "profile",
];

/// Forbidden non-orthogonal basis keys rejected anywhere in TOML or model_file JSON.
const FORBIDDEN_NON_ORTHOGONAL_KEYS: &[&str] =
    &["overlap_matrix", "overlap", "s_matrix", "non_orthogonal"];

/// CLI options for `baandi negf-poisson-3d-model`.
#[derive(Clone, Debug, Default)]
pub struct CliOptions {
    pub output_dir: Option<PathBuf>,
    pub cache: Option<WorkflowCacheMode>,
    pub cache_dir: Option<PathBuf>,
    pub plan_only: bool,
    pub json: bool,
}

// ---------------------------------------------------------------------------
// TOML & JSON input schemas (strict #[serde(deny_unknown_fields)])
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NegfPoisson3dModelDoc {
    task: TaskTable,
    negf_poisson_3d_model: NegfPoisson3dModelSection,
    #[serde(default)]
    output: ModelOutputConfig,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ModelOutputConfig {
    directory: Option<PathBuf>,
}

fn default_orthogonality() -> String {
    "orthonormal".to_owned()
}
fn default_bias_split() -> f64 {
    0.5
}
fn default_spin_degeneracy() -> u8 {
    2
}
fn default_eta_ha() -> f64 {
    1.0e-11
}
fn default_cache_mode() -> WorkflowCacheMode {
    WorkflowCacheMode::Off
}
fn default_relative_permittivity() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NegfPoisson3dModelSection {
    model_tag: String,
    units: String,
    #[serde(default = "default_orthogonality")]
    orthogonality: String,
    model_file: PathBuf,
    fermi_energy_ha: f64,
    #[serde(default)]
    bias_ha: Option<f64>,
    #[serde(default = "default_bias_split")]
    bias_split: f64,
    kt_left_ha: f64,
    #[serde(default)]
    kt_right_ha: Option<f64>,
    #[serde(default = "default_spin_degeneracy")]
    spin_degeneracy: u8,
    #[serde(default = "default_eta_ha")]
    eta_ha: f64,
    #[serde(default = "default_cache_mode")]
    cache: WorkflowCacheMode,
    #[serde(default)]
    cache_dir: Option<PathBuf>,
    grid: GridSection,
    #[serde(default)]
    poisson: PoissonSection,
    basis: BasisSection,
    #[serde(default)]
    solver: SolverSection,
    #[serde(default)]
    samples: Vec<SampleSpec>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GridSection {
    dims: [usize; 3],
    #[serde(default)]
    lengths_bohr: Option<[f64; 3]>,
    #[serde(default)]
    spacing_bohr: Option<[f64; 3]>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct PoissonSection {
    #[serde(default = "default_relative_permittivity")]
    relative_permittivity: f64,
    #[serde(default)]
    external_charge_file: Option<PathBuf>,
}

impl Default for PoissonSection {
    fn default() -> Self {
        Self {
            relative_permittivity: default_relative_permittivity(),
            external_charge_file: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BasisKindSpec {
    SiteWeights,
    OrthonormalOrbitals,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BasisConstructionSpec {
    UniformPlanarSites,
    LocalizedGaussianSiteWeights,
    LowdinGaussianOrbitals,
    ExplicitFromModelFile,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BasisSection {
    kind: BasisKindSpec,
    construction: BasisConstructionSpec,
    #[serde(default)]
    centers_bohr: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    sigmas_bohr: Option<Vec<f64>>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceDensityMode {
    #[default]
    EquilibriumZeroBias,
    ExplicitFromModelFile,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceMethodSpec {
    #[default]
    Auto,
    Modes,
    Decimation,
}

impl SurfaceMethodSpec {
    fn to_engine(self) -> SurfaceMethod {
        match self {
            Self::Auto => SurfaceMethod::Auto,
            Self::Modes => SurfaceMethod::Modes,
            Self::Decimation => SurfaceMethod::Decimation,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Modes => "modes",
            Self::Decimation => "decimation",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SolverSection {
    reference_density: ReferenceDensityMode,
    tol_scf_ha: f64,
    max_iterations: usize,
    mixing: f64,
    anderson_depth: usize,
    ozaki_poles: usize,
    max_ozaki_poles: usize,
    contour_tol: f64,
    tail_multiplier: f64,
    quad_abs_tol: f64,
    quad_rel_tol: f64,
    max_quad_evals: usize,
    anchor_tol: f64,
    surface_method: SurfaceMethodSpec,
    hermiticity_tol: f64,
    dyson_tol: f64,
    decimation_tol: f64,
    decimation_max_steps: usize,
    solve_residual_tol: f64,
}

impl Default for SolverSection {
    fn default() -> Self {
        let s = SolverSettings::default();
        Self {
            reference_density: ReferenceDensityMode::EquilibriumZeroBias,
            tol_scf_ha: DEFAULT_SCF_TOL,
            max_iterations: DEFAULT_SCF_MAX_ITER,
            mixing: DEFAULT_SCF_MIXING,
            anderson_depth: DEFAULT_ANDERSON_DEPTH,
            ozaki_poles: DEFAULT_OZAKI_POLES,
            max_ozaki_poles: DEFAULT_MAX_OZAKI_POLES,
            contour_tol: DEFAULT_CONTOUR_TOL,
            tail_multiplier: DEFAULT_TAIL_MULTIPLIER,
            quad_abs_tol: DEFAULT_QUAD_ABS_TOL,
            quad_rel_tol: DEFAULT_QUAD_REL_TOL,
            max_quad_evals: DEFAULT_MAX_QUAD_EVALS,
            anchor_tol: DEFAULT_ANCHOR_TOL,
            surface_method: SurfaceMethodSpec::Auto,
            hermiticity_tol: s.hermiticity_tol,
            dyson_tol: s.dyson_tol,
            decimation_tol: s.decimation.tol,
            decimation_max_steps: s.decimation.max_steps,
            solve_residual_tol: s.decimation.solve_residual_tol,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SampleSpec {
    name: String,
    bias_ha: f64,
    #[serde(default)]
    bias_split: Option<f64>,
    #[serde(default)]
    eta_ha: Option<f64>,
    #[serde(default)]
    kt_left_ha: Option<f64>,
    #[serde(default)]
    kt_right_ha: Option<f64>,
}

type ComplexMatrixJson = Vec<Vec<[f64; 2]>>;
type Grid3dJson = Vec<Vec<Vec<f64>>>;
type BasisGrid4dJson = Vec<Grid3dJson>;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    TwoTerminal,
    WideBand,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NegfPoisson3dModelFile {
    schema_version: u32,
    model_tag: String,
    energy_unit: String,
    orthogonality: String,
    model_kind: ModelKind,
    device: ComplexMatrixJson,
    #[serde(default)]
    left_h00: Option<ComplexMatrixJson>,
    #[serde(default)]
    left_h01: Option<ComplexMatrixJson>,
    #[serde(default)]
    v_left_device: Option<ComplexMatrixJson>,
    #[serde(default)]
    right_h00: Option<ComplexMatrixJson>,
    #[serde(default)]
    right_h01: Option<ComplexMatrixJson>,
    #[serde(default)]
    v_device_right: Option<ComplexMatrixJson>,
    #[serde(default)]
    gamma_left: Option<ComplexMatrixJson>,
    #[serde(default)]
    gamma_right: Option<ComplexMatrixJson>,
    #[serde(default)]
    reference_rho: Option<ComplexMatrixJson>,
    #[serde(default)]
    external_charge_e_per_bohr3: Option<Grid3dJson>,
    #[serde(default)]
    basis_site_weights: Option<BasisGrid4dJson>,
    #[serde(default)]
    basis_orthonormal_orbitals: Option<BasisGrid4dJson>,
}

// ---------------------------------------------------------------------------
// Public normalized plan, cache manifest & result schemas
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NormalizedSamplePlan {
    pub name: String,
    pub bias_ha: f64,
    pub bias_split: f64,
    pub eta_ha: f64,
    pub kt_left_ha: f64,
    pub kt_right_ha: f64,
    pub rho_ref_id: Option<String>,
    pub rho_ref_fingerprint_sha256: Option<String>,
    pub output_rel: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NormalizedPlan {
    pub schema_version: u32,
    pub kind: String,
    pub model_tag: String,
    pub plan_id: String,
    pub plan_sha256: String,
    pub producer: ProducerIdentity,
    pub producer_fingerprint_sha256: String,
    pub cache_mode: WorkflowCacheMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_cache_disabled_reason: Option<String>,
    pub cache_dir: String,
    pub output_dir: String,
    pub model_file: String,
    pub model_file_sha256: String,
    pub model_kind: ModelKind,
    pub energy_unit: String,
    pub orthogonality: String,
    pub device_dim: usize,
    pub spin_degeneracy: u8,
    pub fermi_energy_ha: f64,
    pub grid_dims: [usize; 3],
    pub grid_lengths_bohr: [f64; 3],
    pub grid_spacing_bohr: [f64; 3],
    pub relative_permittivity: f64,
    pub basis_kind: BasisKindSpec,
    pub basis_construction: BasisConstructionSpec,
    pub reference_density: ReferenceDensityMode,
    pub unique_rho_ref_ids: Vec<String>,
    pub samples: Vec<NormalizedSamplePlan>,
    pub limitations: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RhoRefCacheStatus {
    Computed,
    ReusedInRun,
    ReusedFromCache,
    ExplicitFromModelFile,
}

#[derive(Clone, Debug, Serialize)]
pub struct SampleSummary {
    pub name: String,
    pub bias_ha: f64,
    pub bias_split: f64,
    pub eta_ha: f64,
    pub kt_left_ha: f64,
    pub kt_right_ha: f64,
    pub rho_ref_id: Option<String>,
    pub rho_ref_cache_status: RhoRefCacheStatus,
    pub current_au: f64,
    pub current_e_over_h: f64,
    pub iterations: usize,
    pub converged: bool,
    pub final_dh_residual_ha: f64,
    pub charge_deposition_error_e: f64,
    pub gauss_flux_balance_error: f64,
    pub max_poisson_residual: f64,
    pub transmission_reciprocity_error_au: f64,
    pub signed_terminal_window_left_au: f64,
    pub signed_terminal_window_right_au: f64,
    pub signed_terminal_window_continuity_error_au: f64,
    pub max_interior_bond_divergence_au: Option<f64>,
    pub sample_result_rel: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunResult {
    pub schema_version: u32,
    pub kind: String,
    pub model_tag: String,
    pub model: String,
    pub plan_id: String,
    pub plan_sha256: String,
    pub producer: ProducerIdentity,
    pub producer_fingerprint_sha256: String,
    pub cache_mode: WorkflowCacheMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persistent_cache_disabled_reason: Option<String>,
    pub cache_dir: String,
    pub output_dir: String,
    pub rho_ref_computations: usize,
    pub rho_ref_in_memory_reuses: usize,
    pub rho_ref_disk_cache_hits: usize,
    pub unique_rho_ref_ids: Vec<String>,
    pub converged: bool,
    pub samples: Vec<SampleSummary>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RhoRefCacheManifest {
    schema_version: u32,
    kind: String,
    rho_ref_id: String,
    rho_ref_fingerprint_sha256: String,
    model_file_sha256: String,
    producer: ProducerIdentity,
    producer_fingerprint_sha256: String,
    device_dim: usize,
    payload_sha256: String,
    payload_byte_len: usize,
}

// ---------------------------------------------------------------------------
// Internal prepared state
// ---------------------------------------------------------------------------

enum BaseSystem {
    TwoTerminal(Box<TwoTerminalSystem>),
    WideBand(WideBandSystem),
}

impl BaseSystem {
    fn as_keldysh(&self) -> KeldyshSystem<'_> {
        match self {
            Self::TwoTerminal(tt) => KeldyshSystem::TwoTerminal(tt),
            Self::WideBand(wb) => KeldyshSystem::WideBand(wb),
        }
    }

    fn device_dim(&self) -> usize {
        self.as_keldysh().device_dim()
    }
}

struct PreparedSample {
    plan: NormalizedSamplePlan,
    solver_settings: SolverSettings,
}

struct PreparedRun {
    plan: NormalizedPlan,
    producer: ProducerIdentity,
    output_dir: PathBuf,
    cache_dir: PathBuf,
    base_system: BaseSystem,
    basis_map: BasisGridMap,
    external_charge: Option<Array3<f64>>,
    explicit_reference_rho: Option<Mat<C64>>,
    fermi_energy_ha: f64,
    spin_degeneracy: u8,
    relative_permittivity: f64,
    solver: SolverSection,
    samples: Vec<PreparedSample>,
}

// ---------------------------------------------------------------------------
// Detection & pre-deserialization fail-closed scanners
// ---------------------------------------------------------------------------

/// Return `true` when `input` declares `task.type = "negf-poisson-3d-model"`
/// or contains a `[negf_poisson_3d_model]` table.
pub fn is_negf_poisson_3d_input(input: &Path) -> bool {
    let Ok(text) = fs::read_to_string(input) else {
        return false;
    };
    let Ok(value) = toml::from_str::<toml::Value>(&text) else {
        return false;
    };
    let is_task = value
        .get("task")
        .and_then(|t| t.get("type"))
        .and_then(toml::Value::as_str)
        == Some("negf-poisson-3d-model");
    is_task || value.get("negf_poisson_3d_model").is_some()
}

fn is_hartree_unit(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "ha" | "hartree")
}

fn scan_raw_toml(input: &Path, value: &toml::Value) -> Result<(), RunError> {
    let Some(root) = value.as_table() else {
        return Err(err(
            1,
            format!("{}: root TOML document must be a table", input.display()),
        ));
    };

    for key in root.keys() {
        if FORBIDDEN_TOP_LEVEL_TABLES.contains(&key.as_str()) {
            return Err(err(
                1,
                format!(
                    "{}: forbidden top-level table [{key}] in negf-poisson-3d-model input: this command is strictly model-only tight-binding 3D Poisson-NEGF ({MODEL_TAG}), not plane-wave Kohn-Sham DFT or [workflow]/[negf]",
                    input.display()
                ),
            ));
        }
        if !matches!(key.as_str(), "task" | "negf_poisson_3d_model" | "output") {
            return Err(err(
                1,
                format!(
                    "{}: unsupported top-level table [{key}] in negf-poisson-3d-model input (allowed top-level tables: [task], [negf_poisson_3d_model], optional [output])",
                    input.display()
                ),
            ));
        }
    }

    scan_toml_non_orthogonal(value, "", input)?;

    if let Some(section) = root
        .get("negf_poisson_3d_model")
        .and_then(toml::Value::as_table)
    {
        if let Some(tag) = section.get("model_tag").and_then(toml::Value::as_str)
            && tag != MODEL_TAG
        {
            return Err(err(
                1,
                format!(
                    "{}: negf_poisson_3d_model.model_tag = {tag:?} is unsupported (must be {MODEL_TAG:?})",
                    input.display()
                ),
            ));
        }
        if let Some(units) = section.get("units").and_then(toml::Value::as_str)
            && !is_hartree_unit(units)
        {
            return Err(err(
                1,
                format!(
                    "{}: negf_poisson_3d_model.units = {units:?} is unsupported: strictly Hartree units (\"Ha\" or \"hartree\") are required",
                    input.display()
                ),
            ));
        }
        if let Some(ortho) = section.get("orthogonality").and_then(toml::Value::as_str)
            && ortho != "orthonormal"
        {
            return Err(err(
                1,
                format!(
                    "{}: negf_poisson_3d_model.orthogonality = {ortho:?} is unsupported: strictly orthonormal basis (S = I, \"orthonormal\") is required",
                    input.display()
                ),
            ));
        }
    }

    Ok(())
}

fn scan_toml_non_orthogonal(
    value: &toml::Value,
    prefix: &str,
    input: &Path,
) -> Result<(), RunError> {
    match value {
        toml::Value::Table(map) => {
            for (k, v) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                if FORBIDDEN_NON_ORTHOGONAL_KEYS.contains(&k.as_str()) {
                    return Err(err(
                        1,
                        format!(
                            "{}: forbidden non-orthogonal key `{path}`: negf-poisson-3d-model supports strictly orthonormal (S = I) tight-binding models only",
                            input.display()
                        ),
                    ));
                }
                scan_toml_non_orthogonal(v, &path, input)?;
            }
        }
        toml::Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                let path = format!("{prefix}[{idx}]");
                scan_toml_non_orthogonal(item, &path, input)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn scan_raw_model_json(path: &Path, value: &Value) -> Result<(), RunError> {
    let Some(obj) = value.as_object() else {
        return Err(err(
            1,
            format!("{}: model_file root must be a JSON object", path.display()),
        ));
    };

    scan_json_non_orthogonal(value, "", path)?;

    if let Some(tag) = obj.get("model_tag").and_then(Value::as_str)
        && tag != MODEL_TAG
    {
        return Err(err(
            1,
            format!(
                "{}: model_file model_tag = {tag:?} is unsupported (must be {MODEL_TAG:?})",
                path.display()
            ),
        ));
    }
    if let Some(unit) = obj.get("energy_unit").and_then(Value::as_str)
        && !is_hartree_unit(unit)
    {
        return Err(err(
            1,
            format!(
                "{}: model_file energy_unit = {unit:?} is unsupported: strictly Hartree units (\"Ha\" or \"hartree\") are required",
                path.display()
            ),
        ));
    }
    if let Some(ortho) = obj.get("orthogonality").and_then(Value::as_str)
        && ortho != "orthonormal"
    {
        return Err(err(
            1,
            format!(
                "{}: model_file orthogonality = {ortho:?} is unsupported: strictly orthonormal basis (S = I, \"orthonormal\") is required",
                path.display()
            ),
        ));
    }

    Ok(())
}

fn scan_json_non_orthogonal(value: &Value, prefix: &str, path: &Path) -> Result<(), RunError> {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let key_path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                if FORBIDDEN_NON_ORTHOGONAL_KEYS.contains(&k.as_str()) {
                    return Err(err(
                        1,
                        format!(
                            "{}: forbidden non-orthogonal key `{key_path}` in model_file: orthonormal (S = I) models only",
                            path.display()
                        ),
                    ));
                }
                scan_json_non_orthogonal(v, &key_path, path)?;
            }
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                let key_path = format!("{prefix}[{idx}]");
                scan_json_non_orthogonal(item, &key_path, path)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Conversion & validation helpers
// ---------------------------------------------------------------------------

fn f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn is_valid_sample_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn check_regular_input_file(path: &Path, label: &str) -> Result<(), RunError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        err(
            1,
            format!("unable to inspect {label} {}: {e}", path.display()),
        )
    })?;
    if !meta.file_type().is_file() {
        return Err(err(
            1,
            format!("refusing non-regular or symlink {label} {}", path.display()),
        ));
    }
    Ok(())
}

fn json_to_mat(name: &str, rows: &ComplexMatrixJson) -> Result<Mat<C64>, RunError> {
    let nrows = rows.len();
    if nrows == 0 {
        return Err(err(1, format!("{name}: matrix must be non-empty")));
    }
    let ncols = rows[0].len();
    if ncols == 0 {
        return Err(err(1, format!("{name}: matrix rows must be non-empty")));
    }
    for (r, row) in rows.iter().enumerate() {
        if row.len() != ncols {
            return Err(err(
                1,
                format!(
                    "{name}: ragged matrix at row {r} (expected {ncols} columns, found {})",
                    row.len()
                ),
            ));
        }
        for (c, &[re, im]) in row.iter().enumerate() {
            if !re.is_finite() || !im.is_finite() {
                return Err(err(
                    1,
                    format!("{name}: non-finite complex entry at ({r}, {c})"),
                ));
            }
        }
    }
    Ok(Mat::from_fn(nrows, ncols, |r, c| {
        C64::new(rows[r][c][0], rows[r][c][1])
    }))
}

fn mat_to_json(m: &Mat<C64>) -> ComplexMatrixJson {
    let mut out = Vec::with_capacity(m.nrows());
    for r in 0..m.nrows() {
        let mut row = Vec::with_capacity(m.ncols());
        for c in 0..m.ncols() {
            let v = m[(r, c)];
            row.push([v.re, v.im]);
        }
        out.push(row);
    }
    out
}

fn json_to_array3(
    name: &str,
    data: &Grid3dJson,
    dims: [usize; 3],
) -> Result<Array3<f64>, RunError> {
    let [nx, ny, nz] = dims;
    if data.len() != nx {
        return Err(err(
            1,
            format!("{name}: expected nx={nx}, found {}", data.len()),
        ));
    }
    let mut arr = Array3::<f64>::zeros((nx, ny, nz));
    for (i, plane_yz) in data.iter().enumerate() {
        if plane_yz.len() != ny {
            return Err(err(
                1,
                format!(
                    "{name}: at x={i} expected ny={ny}, found {}",
                    plane_yz.len()
                ),
            ));
        }
        for (j, line_z) in plane_yz.iter().enumerate() {
            if line_z.len() != nz {
                return Err(err(
                    1,
                    format!(
                        "{name}: at ({i}, {j}) expected nz={nz}, found {}",
                        line_z.len()
                    ),
                ));
            }
            for (k, &val) in line_z.iter().enumerate() {
                if !val.is_finite() {
                    return Err(err(
                        1,
                        format!("{name}: non-finite value at ({i}, {j}, {k})"),
                    ));
                }
                arr[[i, j, k]] = val;
            }
        }
    }
    Ok(arr)
}

fn array3_to_json(arr: &Array3<f64>) -> Grid3dJson {
    let shape = arr.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    let mut out = Vec::with_capacity(nx);
    for i in 0..nx {
        let mut plane = Vec::with_capacity(ny);
        for j in 0..ny {
            let mut line = Vec::with_capacity(nz);
            for k in 0..nz {
                line.push(arr[[i, j, k]]);
            }
            plane.push(line);
        }
        out.push(plane);
    }
    out
}

fn array3_to_le_bytes(arr: &Array3<f64>) -> Vec<u8> {
    let shape = arr.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    let mut out = Vec::with_capacity(nx * ny * nz * 8);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                out.extend_from_slice(&arr[[i, j, k]].to_le_bytes());
            }
        }
    }
    out
}

fn mat_to_le_bytes(m: &Mat<C64>) -> Vec<u8> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols() * 16);
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            let v = m[(r, c)];
            out.extend_from_slice(&v.re.to_le_bytes());
            out.extend_from_slice(&v.im.to_le_bytes());
        }
    }
    out
}

fn mat_from_le_bytes(bytes: &[u8], dim: usize) -> Result<Mat<C64>, RunError> {
    let expected = dim
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| err(5, "corrupted rho_ref cache: matrix dimension overflow"))?;
    if bytes.len() != expected {
        return Err(err(
            5,
            format!(
                "corrupted rho_ref cache payload: expected {expected} bytes, found {}",
                bytes.len()
            ),
        ));
    }
    let mut mat = Mat::<C64>::zeros(dim, dim);
    let mut offset = 0_usize;
    for r in 0..dim {
        for c in 0..dim {
            let re = f64::from_le_bytes(
                bytes[offset..offset + 8]
                    .try_into()
                    .expect("8-byte f64 slice"),
            );
            let im = f64::from_le_bytes(
                bytes[offset + 8..offset + 16]
                    .try_into()
                    .expect("8-byte f64 slice"),
            );
            if !re.is_finite() || !im.is_finite() {
                return Err(err(
                    5,
                    format!("corrupted rho_ref cache payload: non-finite entry at ({r}, {c})"),
                ));
            }
            mat[(r, c)] = C64::new(re, im);
            offset += 16;
        }
    }
    Ok(mat)
}

fn normalize_path(path: &Path) -> Result<PathBuf, RunError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| err(5, format!("resolve current_dir: {e}")))?
            .join(path)
    };
    let mut stack: Vec<std::ffi::OsString> = Vec::new();
    let mut prefix: Option<std::ffi::OsString> = None;
    let mut has_root = false;
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => prefix = Some(p.as_os_str().to_os_string()),
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                stack.pop();
            }
            Component::Normal(s) => stack.push(s.to_os_string()),
        }
    }
    let mut out = PathBuf::new();
    if let Some(p) = prefix {
        out.push(p);
    }
    if has_root {
        out.push(Path::new("/"));
    }
    for s in stack {
        out.push(s);
    }
    Ok(out)
}

fn check_path_aliasing(
    input: &Path,
    model_file: &Path,
    ext_charge_file: Option<&Path>,
    output_dir: &Path,
    cache_dir: &Path,
) -> Result<(), RunError> {
    let norm_out = normalize_path(output_dir)?;
    let norm_cache = normalize_path(cache_dir)?;
    let norm_samples = norm_out.join("samples");

    for (label, p) in [("input TOML", input), ("model_file", model_file)]
        .into_iter()
        .chain(ext_charge_file.map(|p| ("external_charge_file", p)))
    {
        let norm_in = normalize_path(p)?;
        if norm_out == norm_in {
            return Err(err(
                1,
                format!(
                    "output_dir {} aliases {label} {}",
                    output_dir.display(),
                    p.display()
                ),
            ));
        }
        if norm_cache == norm_in {
            return Err(err(
                1,
                format!(
                    "cache_dir {} aliases {label} {}",
                    cache_dir.display(),
                    p.display()
                ),
            ));
        }
        if norm_in.starts_with(&norm_samples) {
            return Err(err(
                1,
                format!(
                    "{label} {} lies inside sample output tree {}",
                    p.display(),
                    norm_samples.display()
                ),
            ));
        }
    }

    if norm_cache == norm_out {
        return Err(err(
            1,
            format!(
                "cache_dir {} must not equal output_dir {}",
                cache_dir.display(),
                output_dir.display()
            ),
        ));
    }
    if norm_cache.starts_with(&norm_samples) || norm_samples.starts_with(&norm_cache) {
        return Err(err(
            1,
            format!(
                "cache_dir {} overlaps sample output tree {}",
                cache_dir.display(),
                norm_samples.display()
            ),
        ));
    }

    if let Ok(meta) = fs::symlink_metadata(output_dir)
        && (meta.file_type().is_symlink() || !meta.file_type().is_dir())
    {
        return Err(err(
            5,
            format!(
                "refusing non-directory or symlink output_dir {}",
                output_dir.display()
            ),
        ));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Preparation & validation (zero compute, zero filesystem writes)
// ---------------------------------------------------------------------------

fn validate_solver_section(s: &SolverSection) -> Result<(), RunError> {
    for (name, val) in [
        ("solver.tol_scf_ha", s.tol_scf_ha),
        ("solver.mixing", s.mixing),
        ("solver.contour_tol", s.contour_tol),
        ("solver.tail_multiplier", s.tail_multiplier),
        ("solver.quad_abs_tol", s.quad_abs_tol),
        ("solver.quad_rel_tol", s.quad_rel_tol),
        ("solver.anchor_tol", s.anchor_tol),
        ("solver.hermiticity_tol", s.hermiticity_tol),
        ("solver.dyson_tol", s.dyson_tol),
        ("solver.decimation_tol", s.decimation_tol),
        ("solver.solve_residual_tol", s.solve_residual_tol),
    ] {
        if !val.is_finite() {
            return Err(err(1, format!("{name} must be finite, found {val}")));
        }
    }
    if s.tol_scf_ha <= 0.0 {
        return Err(err(1, "solver.tol_scf_ha must be > 0"));
    }
    if s.max_iterations == 0 {
        return Err(err(1, "solver.max_iterations must be >= 1"));
    }
    if s.mixing <= 0.0 || s.mixing > 1.0 {
        return Err(err(1, "solver.mixing must lie in (0, 1]"));
    }
    if s.ozaki_poles == 0 || s.max_ozaki_poles < s.ozaki_poles {
        return Err(err(
            1,
            "solver.ozaki_poles must be >= 1 and <= solver.max_ozaki_poles",
        ));
    }
    if s.contour_tol <= 0.0 {
        return Err(err(1, "solver.contour_tol must be > 0"));
    }
    if s.tail_multiplier < MIN_TAIL_MULTIPLIER {
        return Err(err(
            1,
            format!("solver.tail_multiplier must be >= {MIN_TAIL_MULTIPLIER}"),
        ));
    }
    if s.quad_abs_tol <= 0.0 || s.quad_rel_tol <= 0.0 || s.max_quad_evals < 15 {
        return Err(err(
            1,
            "solver quadrature tolerances must be > 0 and max_quad_evals >= 15",
        ));
    }
    if s.anchor_tol <= 0.0 {
        return Err(err(
            1,
            "solver.anchor_tol must be strictly > 0 (fail-closed dual-anchor check is mandatory)",
        ));
    }
    if s.hermiticity_tol <= 0.0
        || s.dyson_tol <= 0.0
        || s.decimation_tol <= 0.0
        || s.decimation_max_steps == 0
        || s.solve_residual_tol <= 0.0
    {
        return Err(err(
            1,
            "solver surface/decimation/hermiticity tolerances must be > 0 and decimation_max_steps >= 1",
        ));
    }
    Ok(())
}

fn solver_settings_for_eta(solver: &SolverSection, eta_ha: f64) -> SolverSettings {
    SolverSettings {
        eta: eta_ha,
        decimation: DecimationSettings {
            tol: solver.decimation_tol,
            max_steps: solver.decimation_max_steps,
            solve_residual_tol: solver.solve_residual_tol,
        },
        hermiticity_tol: solver.hermiticity_tol,
        surface_method: solver.surface_method.to_engine(),
        dyson_tol: solver.dyson_tol,
    }
}

fn rho_ref_fingerprint(
    model_file_sha256: &str,
    fermi_energy_ha: f64,
    kt_left_ha: f64,
    eta_ha: f64,
    solver: &SolverSection,
    producer_fingerprint_sha256: &str,
) -> Result<(String, String), RunError> {
    let payload = json!({
        "schema_version": RHO_REF_CACHE_SCHEMA_VERSION,
        "kind": RHO_REF_CACHE_KIND,
        "model_file_sha256": model_file_sha256,
        "fermi_energy_ha_bits": f64_bits(fermi_energy_ha),
        "kt_left_ha_bits": f64_bits(kt_left_ha),
        "eta_ha_bits": f64_bits(eta_ha),
        "ozaki_poles": solver.ozaki_poles,
        "max_ozaki_poles": solver.max_ozaki_poles,
        "contour_tol_bits": f64_bits(solver.contour_tol),
        "tail_multiplier_bits": f64_bits(solver.tail_multiplier),
        "quad_abs_tol_bits": f64_bits(solver.quad_abs_tol),
        "quad_rel_tol_bits": f64_bits(solver.quad_rel_tol),
        "max_quad_evals": solver.max_quad_evals,
        "surface_method": solver.surface_method.as_str(),
        "hermiticity_tol_bits": f64_bits(solver.hermiticity_tol),
        "dyson_tol_bits": f64_bits(solver.dyson_tol),
        "decimation_tol_bits": f64_bits(solver.decimation_tol),
        "decimation_max_steps": solver.decimation_max_steps,
        "solve_residual_tol_bits": f64_bits(solver.solve_residual_tol),
        "producer_fingerprint_sha256": producer_fingerprint_sha256,
    });
    let bytes =
        serde_json::to_vec(&payload).map_err(|e| err(5, format!("serialize rho_ref key: {e}")))?;
    let fp = sha256(&bytes);
    let id = format!("rhoref_{}", &fp[..16]);
    Ok((id, fp))
}

fn prepare_validated(input: &Path, opts: &CliOptions) -> Result<PreparedRun, RunError> {
    let text =
        fs::read_to_string(input).map_err(|e| err(1, format!("read {}: {e}", input.display())))?;
    let raw_toml: toml::Value = toml::from_str(&text)
        .map_err(|e| err(1, format!("{}: TOML parse error: {e}", input.display())))?;

    // 1. Pre-deserialization scanner rejecting DFT/workflow/[negf]/non-orthogonal/wrong units.
    scan_raw_toml(input, &raw_toml)?;

    // 2. Enforce [task] selector rules (including rejecting resume/checkpoint_dir).
    let resolved_task = task::resolve_text(input, &text).map_err(|e| err(1, e))?;
    if resolved_task.task != TaskType::NegfPoisson3dModel {
        return Err(err(
            1,
            format!(
                "{}: expected [task] type = \"negf-poisson-3d-model\", found {:?}",
                input.display(),
                resolved_task.task.name()
            ),
        ));
    }

    // 3. Strict struct deserialization (`#[serde(deny_unknown_fields)]`).
    let doc: NegfPoisson3dModelDoc = toml::from_str(&text)
        .map_err(|e| err(1, format!("{}: invalid schema: {e}", input.display())))?;
    if doc.task.kind != TaskType::NegfPoisson3dModel {
        return Err(err(
            1,
            format!(
                "{}: [task].type must be \"negf-poisson-3d-model\"",
                input.display()
            ),
        ));
    }

    let sec = &doc.negf_poisson_3d_model;
    if sec.model_tag != MODEL_TAG {
        return Err(err(
            1,
            format!(
                "negf_poisson_3d_model.model_tag must be {MODEL_TAG:?}, found {:?}",
                sec.model_tag
            ),
        ));
    }
    if !is_hartree_unit(&sec.units) {
        return Err(err(
            1,
            format!(
                "negf_poisson_3d_model.units must be Hartree (\"Ha\" or \"hartree\"), found {:?}",
                sec.units
            ),
        ));
    }
    if sec.orthogonality != "orthonormal" {
        return Err(err(
            1,
            format!(
                "negf_poisson_3d_model.orthogonality must be \"orthonormal\", found {:?}",
                sec.orthogonality
            ),
        ));
    }
    if !sec.fermi_energy_ha.is_finite() {
        return Err(err(1, "fermi_energy_ha must be finite"));
    }
    if let Some(b) = sec.bias_ha
        && !b.is_finite()
    {
        return Err(err(1, "bias_ha must be finite"));
    }
    if !sec.bias_split.is_finite() || !(0.0..=1.0).contains(&sec.bias_split) {
        return Err(err(1, "bias_split must be finite and in [0.0, 1.0]"));
    }
    if !sec.kt_left_ha.is_finite() || sec.kt_left_ha < 0.0 {
        return Err(err(1, "kt_left_ha must be finite and >= 0.0"));
    }
    if let Some(ktr) = sec.kt_right_ha
        && (!ktr.is_finite() || ktr < 0.0)
    {
        return Err(err(1, "kt_right_ha must be finite and >= 0.0"));
    }
    if sec.spin_degeneracy != 1 && sec.spin_degeneracy != 2 {
        return Err(err(1, "spin_degeneracy must be 1 or 2"));
    }
    if !sec.eta_ha.is_finite() || sec.eta_ha <= 0.0 {
        return Err(err(1, "eta_ha must be finite and > 0.0"));
    }
    if !sec.poisson.relative_permittivity.is_finite() || sec.poisson.relative_permittivity < 1.0 {
        return Err(err(
            1,
            "poisson.relative_permittivity must be finite and >= 1.0",
        ));
    }
    validate_solver_section(&sec.solver)?;

    // 4. Construct & validate 3D mixed-boundary Poisson grid.
    let grid = match (sec.grid.lengths_bohr, sec.grid.spacing_bohr) {
        (Some(lengths), None) => MixedPoissonGrid::new(
            [Bohr(lengths[0]), Bohr(lengths[1]), Bohr(lengths[2])],
            sec.grid.dims,
        )
        .map_err(|e| err(1, format!("grid: {e}")))?,
        (None, Some(spacing)) => MixedPoissonGrid::from_spacing_bohr(
            [Bohr(spacing[0]), Bohr(spacing[1]), Bohr(spacing[2])],
            sec.grid.dims,
        )
        .map_err(|e| err(1, format!("grid: {e}")))?,
        (Some(_), Some(_)) => {
            return Err(err(
                1,
                "negf_poisson_3d_model.grid: specify either lengths_bohr or spacing_bohr, not both",
            ));
        }
        (None, None) => {
            return Err(err(
                1,
                "negf_poisson_3d_model.grid: must specify either lengths_bohr or spacing_bohr",
            ));
        }
    };

    // 5. Resolve paths & load JSON model_file (and optional external_charge_file).
    let input_dir = input.parent().unwrap_or_else(|| Path::new("."));
    let model_file_path = if sec.model_file.is_absolute() {
        sec.model_file.clone()
    } else {
        input_dir.join(&sec.model_file)
    };
    check_regular_input_file(&model_file_path, "model_file")?;
    let model_bytes = fs::read(&model_file_path).map_err(|e| {
        err(
            1,
            format!("read model_file {}: {e}", model_file_path.display()),
        )
    })?;
    let model_file_sha256 = sha256(&model_bytes);
    let raw_model_json: Value = serde_json::from_slice(&model_bytes).map_err(|e| {
        err(
            1,
            format!("parse model_file {}: {e}", model_file_path.display()),
        )
    })?;
    scan_raw_model_json(&model_file_path, &raw_model_json)?;
    let model_file: NegfPoisson3dModelFile = serde_json::from_slice(&model_bytes).map_err(|e| {
        err(
            1,
            format!(
                "invalid model_file schema {}: {e}",
                model_file_path.display()
            ),
        )
    })?;

    if model_file.schema_version != MODEL_FILE_SCHEMA_VERSION {
        return Err(err(
            1,
            format!(
                "model_file schema_version must be {}, found {}",
                MODEL_FILE_SCHEMA_VERSION, model_file.schema_version
            ),
        ));
    }
    if model_file.model_tag != MODEL_TAG {
        return Err(err(
            1,
            format!(
                "model_file model_tag must be {MODEL_TAG:?}, found {:?}",
                model_file.model_tag
            ),
        ));
    }
    if !is_hartree_unit(&model_file.energy_unit) {
        return Err(err(
            1,
            format!(
                "model_file energy_unit must be Hartree (\"Ha\" or \"hartree\"), found {:?}",
                model_file.energy_unit
            ),
        ));
    }
    if model_file.orthogonality != "orthonormal" {
        return Err(err(
            1,
            format!(
                "model_file orthogonality must be \"orthonormal\", found {:?}",
                model_file.orthogonality
            ),
        ));
    }

    let device_mat = json_to_mat("model_file.device", &model_file.device)?;
    let base_system = match model_file.model_kind {
        ModelKind::TwoTerminal => {
            if model_file.gamma_left.is_some() || model_file.gamma_right.is_some() {
                return Err(err(
                    1,
                    "model_file with model_kind = \"two_terminal\" forbids gamma_left and gamma_right",
                ));
            }
            let left_h00 = json_to_mat(
                "model_file.left_h00",
                model_file
                    .left_h00
                    .as_ref()
                    .ok_or_else(|| err(1, "two_terminal model_file requires left_h00"))?,
            )?;
            let left_h01 = json_to_mat(
                "model_file.left_h01",
                model_file
                    .left_h01
                    .as_ref()
                    .ok_or_else(|| err(1, "two_terminal model_file requires left_h01"))?,
            )?;
            let v_left_device = json_to_mat(
                "model_file.v_left_device",
                model_file
                    .v_left_device
                    .as_ref()
                    .ok_or_else(|| err(1, "two_terminal model_file requires v_left_device"))?,
            )?;
            let right_h00 = json_to_mat(
                "model_file.right_h00",
                model_file
                    .right_h00
                    .as_ref()
                    .ok_or_else(|| err(1, "two_terminal model_file requires right_h00"))?,
            )?;
            let right_h01 = json_to_mat(
                "model_file.right_h01",
                model_file
                    .right_h01
                    .as_ref()
                    .ok_or_else(|| err(1, "two_terminal model_file requires right_h01"))?,
            )?;
            let v_device_right = json_to_mat(
                "model_file.v_device_right",
                model_file
                    .v_device_right
                    .as_ref()
                    .ok_or_else(|| err(1, "two_terminal model_file requires v_device_right"))?,
            )?;
            BaseSystem::TwoTerminal(Box::new(TwoTerminalSystem {
                device: device_mat,
                left: Lead {
                    h00: left_h00,
                    h01: left_h01,
                },
                v_left_device,
                right: Lead {
                    h00: right_h00,
                    h01: right_h01,
                },
                v_device_right,
                energy_unit: "Ha".to_owned(),
            }))
        }
        ModelKind::WideBand => {
            if model_file.left_h00.is_some()
                || model_file.left_h01.is_some()
                || model_file.v_left_device.is_some()
                || model_file.right_h00.is_some()
                || model_file.right_h01.is_some()
                || model_file.v_device_right.is_some()
            {
                return Err(err(
                    1,
                    "model_file with model_kind = \"wide_band\" forbids two-terminal lead/coupling matrices",
                ));
            }
            let gamma_left = json_to_mat(
                "model_file.gamma_left",
                model_file
                    .gamma_left
                    .as_ref()
                    .ok_or_else(|| err(1, "wide_band model_file requires gamma_left"))?,
            )?;
            let gamma_right = json_to_mat(
                "model_file.gamma_right",
                model_file
                    .gamma_right
                    .as_ref()
                    .ok_or_else(|| err(1, "wide_band model_file requires gamma_right"))?,
            )?;
            BaseSystem::WideBand(WideBandSystem {
                device: device_mat,
                gamma_left,
                gamma_right,
                energy_unit: "Ha".to_owned(),
            })
        }
    };

    let device_dim = base_system.device_dim();

    // 6. Validate explicit reference_rho contract.
    let explicit_reference_rho = match sec.solver.reference_density {
        ReferenceDensityMode::EquilibriumZeroBias => {
            if model_file.reference_rho.is_some() {
                return Err(err(
                    1,
                    "model_file.reference_rho is only allowed when solver.reference_density = \"explicit_from_model_file\"",
                ));
            }
            None
        }
        ReferenceDensityMode::ExplicitFromModelFile => {
            let raw = model_file.reference_rho.as_ref().ok_or_else(|| {
                err(
                    1,
                    "solver.reference_density = \"explicit_from_model_file\" requires model_file.reference_rho",
                )
            })?;
            Some(json_to_mat("model_file.reference_rho", raw)?)
        }
    };

    // 7. Resolve optional external charge (mutually exclusive between TOML file and model_file).
    let ext_charge_file_path = sec.poisson.external_charge_file.as_ref().map(|p| {
        if p.is_absolute() {
            p.clone()
        } else {
            input_dir.join(p)
        }
    });
    if ext_charge_file_path.is_some() && model_file.external_charge_e_per_bohr3.is_some() {
        return Err(err(
            1,
            "external charge density cannot be provided in both poisson.external_charge_file and model_file.external_charge_e_per_bohr3",
        ));
    }
    let external_charge = if let Some(ref ext_path) = ext_charge_file_path {
        check_regular_input_file(ext_path, "external_charge_file")?;
        let bytes = fs::read(ext_path).map_err(|e| {
            err(
                1,
                format!("read external_charge_file {}: {e}", ext_path.display()),
            )
        })?;
        let parsed: Grid3dJson = serde_json::from_slice(&bytes).map_err(|e| {
            err(
                1,
                format!("parse external_charge_file {}: {e}", ext_path.display()),
            )
        })?;
        Some(json_to_array3(
            "external_charge_file",
            &parsed,
            grid.dims(),
        )?)
    } else if let Some(ref raw_ext) = model_file.external_charge_e_per_bohr3 {
        Some(json_to_array3(
            "model_file.external_charge_e_per_bohr3",
            raw_ext,
            grid.dims(),
        )?)
    } else {
        None
    };

    // 8. Construct & validate basis-to-grid map.
    let basis_map = build_basis_map(grid, device_dim, &sec.basis, &model_file)?;

    // 9. Resolve output_dir, cache_mode, cache_dir, and check path aliasing.
    let output_dir = opts
        .output_dir
        .clone()
        .or_else(|| doc.output.directory.clone())
        .unwrap_or_else(|| PathBuf::from("results"));
    let cache_mode = opts.cache.unwrap_or(sec.cache);
    let cache_dir = opts
        .cache_dir
        .clone()
        .or_else(|| sec.cache_dir.clone())
        .unwrap_or_else(|| output_dir.join(".negf3d-rho-ref-cache"));

    check_path_aliasing(
        input,
        &model_file_path,
        ext_charge_file_path.as_deref(),
        &output_dir,
        &cache_dir,
    )?;

    // 10. Resolve producer identity & runtime cache gate.
    let producer = current_producer_identity().map_err(|e| err(5, e))?;
    let producer_fingerprint_sha256 = producer.fingerprint_sha256().map_err(|e| err(5, e))?;
    let persistent_cache_disabled_reason = if cache_mode == WorkflowCacheMode::Reuse {
        producer.persistent_cache_runtime_block_reason()
    } else {
        None
    };

    // 11. Resolve explicit named samples (or single default sample) & validate each config.
    let raw_samples: Vec<SampleSpec> = if sec.samples.is_empty() {
        let bias_ha = sec.bias_ha.ok_or_else(|| {
            err(
                1,
                "negf_poisson_3d_model.bias_ha is required when [[negf_poisson_3d_model.samples]] is empty",
            )
        })?;
        vec![SampleSpec {
            name: "default".to_owned(),
            bias_ha,
            bias_split: Some(sec.bias_split),
            eta_ha: Some(sec.eta_ha),
            kt_left_ha: Some(sec.kt_left_ha),
            kt_right_ha: Some(sec.kt_right_ha.unwrap_or(sec.kt_left_ha)),
        }]
    } else {
        sec.samples.clone()
    };

    let mut seen_names = BTreeSet::new();
    let mut unique_rho_ref_set = BTreeSet::new();
    let mut prepared_samples = Vec::with_capacity(raw_samples.len());

    for s in raw_samples {
        if !is_valid_sample_name(&s.name) {
            return Err(err(
                1,
                format!(
                    "invalid sample name {:?}: expected 1..=64 ASCII [A-Za-z0-9_-] characters",
                    s.name
                ),
            ));
        }
        if !seen_names.insert(s.name.clone()) {
            return Err(err(1, format!("duplicate sample name {:?}", s.name)));
        }
        if !s.bias_ha.is_finite() {
            return Err(err(1, format!("sample {}: bias_ha must be finite", s.name)));
        }
        let bias_split = s.bias_split.unwrap_or(sec.bias_split);
        let eta_ha = s.eta_ha.unwrap_or(sec.eta_ha);
        let kt_left_ha = s.kt_left_ha.unwrap_or(sec.kt_left_ha);
        let kt_right_ha = s
            .kt_right_ha
            .unwrap_or_else(|| sec.kt_right_ha.unwrap_or(kt_left_ha));

        if !eta_ha.is_finite() || eta_ha <= 0.0 {
            return Err(err(
                1,
                format!("sample {}: eta_ha must be finite and > 0", s.name),
            ));
        }
        let solver_settings = solver_settings_for_eta(&sec.solver, eta_ha);

        // Validate base Hamiltonian & full NegfPoisson3dConfig upfront (zero compute).
        match base_system.as_keldysh() {
            KeldyshSystem::TwoTerminal(tt) => {
                two_terminal::validate(tt, &solver_settings).map_err(|e| err(1, e))?;
            }
            KeldyshSystem::WideBand(wb) => {
                wb.validate(solver_settings.hermiticity_tol)
                    .map_err(|e| err(1, e))?;
            }
        }
        let ref_density = match &explicit_reference_rho {
            Some(r) => ReferenceDensityMatrix::ExplicitSingleSpin(r.clone()),
            None => ReferenceDensityMatrix::EquilibriumZeroBias,
        };
        let cfg = build_engine_config(
            sec.fermi_energy_ha,
            s.bias_ha,
            bias_split,
            kt_left_ha,
            kt_right_ha,
            sec.spin_degeneracy,
            sec.poisson.relative_permittivity,
            external_charge.clone(),
            ref_density,
            &sec.solver,
        );
        cfg.validate(device_dim, grid.dims(), solver_settings.hermiticity_tol)
            .map_err(map_engine_error)?;

        let (rho_ref_id, rho_ref_fp) = match sec.solver.reference_density {
            ReferenceDensityMode::EquilibriumZeroBias => {
                let (id, fp) = rho_ref_fingerprint(
                    &model_file_sha256,
                    sec.fermi_energy_ha,
                    kt_left_ha,
                    eta_ha,
                    &sec.solver,
                    &producer_fingerprint_sha256,
                )?;
                unique_rho_ref_set.insert(id.clone());
                (Some(id), Some(fp))
            }
            ReferenceDensityMode::ExplicitFromModelFile => (None, None),
        };

        let plan = NormalizedSamplePlan {
            output_rel: format!("samples/{}", s.name),
            name: s.name,
            bias_ha: s.bias_ha,
            bias_split,
            eta_ha,
            kt_left_ha,
            kt_right_ha,
            rho_ref_id,
            rho_ref_fingerprint_sha256: rho_ref_fp,
        };
        prepared_samples.push(PreparedSample {
            plan,
            solver_settings,
        });
    }

    let unique_rho_ref_ids: Vec<String> = unique_rho_ref_set.into_iter().collect();
    let sample_plans: Vec<NormalizedSamplePlan> =
        prepared_samples.iter().map(|s| s.plan.clone()).collect();
    let spacing = grid.spacing_bohr();
    let transverse = grid.periodic_transverse_lengths_bohr();
    let lengths = [
        transverse[0].0,
        transverse[1].0,
        grid.dirichlet_span_z_bohr().0,
    ];
    let spacings = [spacing[0].0, spacing[1].0, spacing[2].0];

    let plan_payload = json!({
        "schema_version": PLAN_SCHEMA_VERSION,
        "kind": "baandi_negf_poisson_3d_model_plan_v1",
        "model_tag": MODEL_TAG,
        "model_file_sha256": model_file_sha256,
        "model_kind": model_file.model_kind,
        "device_dim": device_dim,
        "spin_degeneracy": sec.spin_degeneracy,
        "fermi_energy_ha_bits": f64_bits(sec.fermi_energy_ha),
        "grid_dims": grid.dims(),
        "grid_lengths_bits": lengths.map(f64_bits),
        "relative_permittivity_bits": f64_bits(sec.poisson.relative_permittivity),
        "basis_kind": sec.basis.kind,
        "basis_construction": sec.basis.construction,
        "reference_density": sec.solver.reference_density,
        "cache_mode": cache_mode,
        "producer_fingerprint_sha256": producer_fingerprint_sha256,
        "samples": sample_plans,
    });
    let plan_bytes =
        serde_json::to_vec(&plan_payload).map_err(|e| err(5, format!("serialize plan: {e}")))?;
    let plan_sha256 = sha256(&plan_bytes);
    let plan_id = format!("negf3d_{}", &plan_sha256[..16]);

    let plan = NormalizedPlan {
        schema_version: PLAN_SCHEMA_VERSION,
        kind: "baandi_negf_poisson_3d_model_plan_v1".to_owned(),
        model_tag: MODEL_TAG.to_owned(),
        plan_id,
        plan_sha256,
        producer: producer.clone(),
        producer_fingerprint_sha256,
        cache_mode,
        persistent_cache_disabled_reason,
        cache_dir: cache_dir.display().to_string(),
        output_dir: output_dir.display().to_string(),
        model_file: sec.model_file.display().to_string(),
        model_file_sha256,
        model_kind: model_file.model_kind,
        energy_unit: "Ha".to_owned(),
        orthogonality: "orthonormal".to_owned(),
        device_dim,
        spin_degeneracy: sec.spin_degeneracy,
        fermi_energy_ha: sec.fermi_energy_ha,
        grid_dims: grid.dims(),
        grid_lengths_bohr: lengths,
        grid_spacing_bohr: spacings,
        relative_permittivity: sec.poisson.relative_permittivity,
        basis_kind: sec.basis.kind,
        basis_construction: sec.basis.construction,
        reference_density: sec.solver.reference_density,
        unique_rho_ref_ids,
        samples: sample_plans,
        limitations: LIMITATIONS.iter().map(|s| (*s).to_owned()).collect(),
    };

    Ok(PreparedRun {
        plan,
        producer,
        output_dir,
        cache_dir,
        base_system,
        basis_map,
        external_charge,
        explicit_reference_rho,
        fermi_energy_ha: sec.fermi_energy_ha,
        spin_degeneracy: sec.spin_degeneracy,
        relative_permittivity: sec.poisson.relative_permittivity,
        solver: sec.solver.clone(),
        samples: prepared_samples,
    })
}

fn build_basis_map(
    grid: MixedPoissonGrid,
    device_dim: usize,
    basis: &BasisSection,
    model_file: &NegfPoisson3dModelFile,
) -> Result<BasisGridMap, RunError> {
    let has_explicit_weights = model_file.basis_site_weights.is_some();
    let has_explicit_orbitals = model_file.basis_orthonormal_orbitals.is_some();

    if basis.construction != BasisConstructionSpec::ExplicitFromModelFile
        && (has_explicit_weights || has_explicit_orbitals)
    {
        return Err(err(
            1,
            "model_file basis_site_weights / basis_orthonormal_orbitals are only allowed when basis.construction = \"explicit_from_model_file\"",
        ));
    }

    let map = match basis.construction {
        BasisConstructionSpec::UniformPlanarSites => {
            if basis.kind != BasisKindSpec::SiteWeights {
                return Err(err(
                    1,
                    "basis.construction = \"uniform_planar_sites\" requires basis.kind = \"site_weights\"",
                ));
            }
            if basis.centers_bohr.is_some() || basis.sigmas_bohr.is_some() {
                return Err(err(
                    1,
                    "basis.construction = \"uniform_planar_sites\" forbids centers_bohr and sigmas_bohr",
                ));
            }
            BasisGridMap::uniform_planar_sites(grid, device_dim).map_err(map_engine_error)?
        }
        BasisConstructionSpec::LocalizedGaussianSiteWeights => {
            if basis.kind != BasisKindSpec::SiteWeights {
                return Err(err(
                    1,
                    "basis.construction = \"localized_gaussian_site_weights\" requires basis.kind = \"site_weights\"",
                ));
            }
            let centers = basis.centers_bohr.as_deref().ok_or_else(|| {
                err(
                    1,
                    "basis.construction = \"localized_gaussian_site_weights\" requires centers_bohr",
                )
            })?;
            let sigmas = basis.sigmas_bohr.as_deref().ok_or_else(|| {
                err(
                    1,
                    "basis.construction = \"localized_gaussian_site_weights\" requires sigmas_bohr",
                )
            })?;
            if centers.len() != device_dim || sigmas.len() != device_dim {
                return Err(err(
                    1,
                    format!(
                        "basis centers_bohr ({}) and sigmas_bohr ({}) must match device dimension {device_dim}",
                        centers.len(),
                        sigmas.len()
                    ),
                ));
            }
            BasisGridMap::localized_gaussian_site_weights(grid, centers, sigmas)
                .map_err(map_engine_error)?
        }
        BasisConstructionSpec::LowdinGaussianOrbitals => {
            if basis.kind != BasisKindSpec::OrthonormalOrbitals {
                return Err(err(
                    1,
                    "basis.construction = \"lowdin_gaussian_orbitals\" requires basis.kind = \"orthonormal_orbitals\"",
                ));
            }
            let centers = basis.centers_bohr.as_deref().ok_or_else(|| {
                err(
                    1,
                    "basis.construction = \"lowdin_gaussian_orbitals\" requires centers_bohr",
                )
            })?;
            let sigmas = basis.sigmas_bohr.as_deref().ok_or_else(|| {
                err(
                    1,
                    "basis.construction = \"lowdin_gaussian_orbitals\" requires sigmas_bohr",
                )
            })?;
            if centers.len() != device_dim || sigmas.len() != device_dim {
                return Err(err(
                    1,
                    format!(
                        "basis centers_bohr ({}) and sigmas_bohr ({}) must match device dimension {device_dim}",
                        centers.len(),
                        sigmas.len()
                    ),
                ));
            }
            BasisGridMap::lowdin_gaussian_orbitals(grid, centers, sigmas)
                .map_err(map_engine_error)?
        }
        BasisConstructionSpec::ExplicitFromModelFile => {
            if basis.centers_bohr.is_some() || basis.sigmas_bohr.is_some() {
                return Err(err(
                    1,
                    "basis.construction = \"explicit_from_model_file\" forbids centers_bohr and sigmas_bohr",
                ));
            }
            match basis.kind {
                BasisKindSpec::SiteWeights => {
                    if has_explicit_orbitals {
                        return Err(err(
                            1,
                            "basis.kind = \"site_weights\" forbids model_file.basis_orthonormal_orbitals",
                        ));
                    }
                    let raw = model_file.basis_site_weights.as_ref().ok_or_else(|| {
                        err(
                            1,
                            "basis.kind = \"site_weights\" with construction = \"explicit_from_model_file\" requires model_file.basis_site_weights",
                        )
                    })?;
                    if raw.len() != device_dim {
                        return Err(err(
                            1,
                            format!(
                                "model_file.basis_site_weights count ({}) does not match device dimension {device_dim}",
                                raw.len()
                            ),
                        ));
                    }
                    let mut arrs = Vec::with_capacity(device_dim);
                    for (orb, g) in raw.iter().enumerate() {
                        arrs.push(json_to_array3(
                            &format!("model_file.basis_site_weights[{orb}]"),
                            g,
                            grid.dims(),
                        )?);
                    }
                    BasisGridMap::from_site_weights(grid, arrs).map_err(map_engine_error)?
                }
                BasisKindSpec::OrthonormalOrbitals => {
                    if has_explicit_weights {
                        return Err(err(
                            1,
                            "basis.kind = \"orthonormal_orbitals\" forbids model_file.basis_site_weights",
                        ));
                    }
                    let raw = model_file
                        .basis_orthonormal_orbitals
                        .as_ref()
                        .ok_or_else(|| {
                            err(
                                1,
                                "basis.kind = \"orthonormal_orbitals\" with construction = \"explicit_from_model_file\" requires model_file.basis_orthonormal_orbitals",
                            )
                        })?;
                    if raw.len() != device_dim {
                        return Err(err(
                            1,
                            format!(
                                "model_file.basis_orthonormal_orbitals count ({}) does not match device dimension {device_dim}",
                                raw.len()
                            ),
                        ));
                    }
                    let mut arrs = Vec::with_capacity(device_dim);
                    for (orb, g) in raw.iter().enumerate() {
                        arrs.push(json_to_array3(
                            &format!("model_file.basis_orthonormal_orbitals[{orb}]"),
                            g,
                            grid.dims(),
                        )?);
                    }
                    BasisGridMap::from_orthonormal_real_orbitals(grid, arrs)
                        .map_err(map_engine_error)?
                }
            }
        }
    };
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
fn build_engine_config(
    fermi_energy_ha: f64,
    bias_ha: f64,
    bias_split: f64,
    kt_left_ha: f64,
    kt_right_ha: f64,
    spin_degeneracy: u8,
    relative_permittivity: f64,
    external_charge_e_per_bohr3: Option<Array3<f64>>,
    reference_density: ReferenceDensityMatrix,
    solver: &SolverSection,
) -> NegfPoisson3dConfig {
    NegfPoisson3dConfig {
        fermi_energy_ha,
        bias_ha,
        bias_split,
        kt_left_ha,
        kt_right_ha,
        spin_degeneracy,
        relative_permittivity,
        external_charge_e_per_bohr3,
        reference_density,
        tol_scf_ha: solver.tol_scf_ha,
        max_iterations: solver.max_iterations,
        mixing: solver.mixing,
        anderson_depth: solver.anderson_depth,
        ozaki_poles: solver.ozaki_poles,
        max_ozaki_poles: solver.max_ozaki_poles,
        contour_tol: solver.contour_tol,
        tail_multiplier: solver.tail_multiplier,
        quad_abs_tol: solver.quad_abs_tol,
        quad_rel_tol: solver.quad_rel_tol,
        max_quad_evals: solver.max_quad_evals,
        anchor_tol: Some(solver.anchor_tol),
    }
}

fn map_engine_error(e: NegfPoisson3dError) -> RunError {
    match &e {
        NegfPoisson3dError::ScfNotConverged { .. } => err(3, e),
        NegfPoisson3dError::UnsupportedEnergyUnit { .. }
        | NegfPoisson3dError::InvalidParameter { .. }
        | NegfPoisson3dError::BasisDimensionMismatch { .. }
        | NegfPoisson3dError::BasisGridMismatch { .. }
        | NegfPoisson3dError::NonFiniteBasis { .. }
        | NegfPoisson3dError::NegativeSiteWeight { .. }
        | NegfPoisson3dError::BoundarySupportViolation { .. }
        | NegfPoisson3dError::BasisNormalization { .. }
        | NegfPoisson3dError::BasisNonOrthogonal { .. }
        | NegfPoisson3dError::SingularBasisOverlap { .. }
        | NegfPoisson3dError::ExternalChargeShapeMismatch { .. }
        | NegfPoisson3dError::NonFiniteExternalCharge
        | NegfPoisson3dError::ReferenceShapeMismatch { .. }
        | NegfPoisson3dError::NonHermitianReference { .. } => err(1, e),
        NegfPoisson3dError::NonHermitianProjectedPotential { .. }
        | NegfPoisson3dError::SignedTerminalQuadratureNotConverged { .. }
        | NegfPoisson3dError::Poisson(_)
        | NegfPoisson3dError::Keldysh(_)
        | NegfPoisson3dError::Landauer(_)
        | NegfPoisson3dError::Greens(_) => err(4, e),
    }
}

// ---------------------------------------------------------------------------
// Atomic file I/O & fail-closed rho_ref cache
// ---------------------------------------------------------------------------

fn check_regular_non_symlink_cache_file(path: &Path) -> Result<(), RunError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| err(5, format!("cache I/O error for {}: {e}", path.display())))?;
    if !meta.file_type().is_file() {
        return Err(err(
            5,
            format!(
                "refusing non-regular or symlink cache file {}",
                path.display()
            ),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(err(
                5,
                format!("refusing hard-linked cache file {}", path.display()),
            ));
        }
    }
    Ok(())
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), RunError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            return Err(err(
                5,
                format!("refusing non-regular destination {}", path.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() > 1 {
                return Err(err(
                    5,
                    format!("refusing hard-linked destination {}", path.display()),
                ));
            }
        }
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let serial = TMP_SERIAL.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".{}.tmp.{}.{serial}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact"),
        std::process::id(),
    ));
    {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        err(5, format!("atomic commit {}: {e}", path.display()))
    })?;
    Ok(())
}

fn atomic_write_immutable(path: &Path, bytes: &[u8]) -> Result<(), RunError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            return Err(err(
                5,
                format!("refusing non-regular cache destination {}", path.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() > 1 {
                return Err(err(
                    5,
                    format!("refusing hard-linked cache destination {}", path.display()),
                ));
            }
        }
        let existing = fs::read(path)?;
        if existing == bytes {
            return Ok(());
        }
        return Err(err(
            5,
            format!(
                "immutable cache conflict at {}: existing bytes differ from newly computed payload",
                path.display()
            ),
        ));
    }
    atomic_write_file(path, bytes)
}

fn check_no_preexisting_cache_entries_for_unverified_runtime(
    cache_dir: &Path,
    rho_ref_ids: &[String],
    reason: &str,
) -> Result<(), RunError> {
    for id in rho_ref_ids {
        let entry_dir = cache_dir.join(id);
        match fs::symlink_metadata(&entry_dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(err(
                    5,
                    format!("rho_ref cache I/O error at {}: {e}", entry_dir.display()),
                ));
            }
            Ok(_) => {
                return Err(err(
                    5,
                    format!(
                        "refusing pre-existing rho_ref cache entry {} under unverified external runtime: {reason}; remove or switch cache_dir, or set cache = \"off\"",
                        entry_dir.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn load_verified_rho_ref_cache(
    cache_dir: &Path,
    expected_id: &str,
    expected_fingerprint: &str,
    expected_model_sha: &str,
    device_dim: usize,
    hermiticity_tol: f64,
    current_producer: &ProducerIdentity,
) -> Result<Option<Mat<C64>>, RunError> {
    current_producer
        .validate_for_persistent_cache()
        .map_err(|e| {
            err(
                5,
                format!(
                    "refusing persistent rho_ref cache reuse with unqualified producer identity: {e}; set cache = \"off\""
                ),
            )
        })?;

    let entry_dir = cache_dir.join(expected_id);
    match fs::symlink_metadata(&entry_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(err(
                5,
                format!("rho_ref cache I/O error at {}: {e}", entry_dir.display()),
            ));
        }
        Ok(meta) => {
            if !meta.file_type().is_dir() {
                return Err(err(
                    5,
                    format!(
                        "refusing non-directory or symlink rho_ref cache entry {}",
                        entry_dir.display()
                    ),
                ));
            }
        }
    }

    let state_path = entry_dir.join("rho_ref_state.json");
    let bin_path = entry_dir.join("rho_ref.bin");
    if !state_path.exists() || !bin_path.exists() {
        return Err(err(
            5,
            format!(
                "corrupted rho_ref cache entry {}: missing rho_ref_state.json or rho_ref.bin",
                entry_dir.display()
            ),
        ));
    }
    check_regular_non_symlink_cache_file(&state_path)?;
    check_regular_non_symlink_cache_file(&bin_path)?;

    let state_bytes = fs::read(&state_path)?;
    let manifest: RhoRefCacheManifest = serde_json::from_slice(&state_bytes).map_err(|e| {
        err(
            5,
            format!(
                "corrupted or unknown-field rho_ref cache manifest {}: {e}",
                state_path.display()
            ),
        )
    })?;
    if manifest.schema_version != RHO_REF_CACHE_SCHEMA_VERSION
        || manifest.kind != RHO_REF_CACHE_KIND
    {
        return Err(err(
            5,
            format!(
                "incompatible rho_ref cache schema in {} (version {}, kind {:?})",
                state_path.display(),
                manifest.schema_version,
                manifest.kind
            ),
        ));
    }
    let recomputed_producer_fp = manifest
        .producer
        .fingerprint_sha256()
        .map_err(|e| err(5, e))?;
    if recomputed_producer_fp != manifest.producer_fingerprint_sha256 {
        return Err(err(
            5,
            format!(
                "tampered rho_ref cache producer_fingerprint_sha256 in {}: expected {}, manifest declared {}",
                state_path.display(),
                recomputed_producer_fp,
                manifest.producer_fingerprint_sha256
            ),
        ));
    }
    validate_same_producer(current_producer, &manifest.producer).map_err(|e| {
        err(
            5,
            format!("refusing rho_ref cache entry {}: {e}", state_path.display()),
        )
    })?;
    if manifest.rho_ref_id != expected_id
        || manifest.rho_ref_fingerprint_sha256 != expected_fingerprint
        || manifest.model_file_sha256 != expected_model_sha
    {
        return Err(err(
            5,
            format!(
                "rho_ref cache fingerprint mismatch in {}",
                state_path.display()
            ),
        ));
    }
    if manifest.device_dim != device_dim {
        return Err(err(
            5,
            format!(
                "rho_ref cache device_dim mismatch in {}: expected {device_dim}, found {}",
                state_path.display(),
                manifest.device_dim
            ),
        ));
    }

    let raw_bin = fs::read(&bin_path)?;
    let expected_bytes = device_dim
        .checked_mul(device_dim)
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| err(5, "rho_ref cache byte-length overflow"))?;
    if raw_bin.len() != expected_bytes || manifest.payload_byte_len != expected_bytes {
        return Err(err(
            5,
            format!(
                "corrupted rho_ref cache payload {}: expected {expected_bytes} bytes, found {} (manifest declared {})",
                bin_path.display(),
                raw_bin.len(),
                manifest.payload_byte_len
            ),
        ));
    }
    let actual_sha = sha256(&raw_bin);
    if actual_sha != manifest.payload_sha256 {
        return Err(err(
            5,
            format!(
                "tampered rho_ref cache payload {}: SHA-256 mismatch (expected {}, got {actual_sha})",
                bin_path.display(),
                manifest.payload_sha256
            ),
        ));
    }

    let mat = mat_from_le_bytes(&raw_bin, device_dim)?;
    let herm_dev = hermiticity_deviation(&mat);
    if !herm_dev.is_finite() || herm_dev > hermiticity_tol {
        return Err(err(
            5,
            format!(
                "corrupted rho_ref cache payload {}: matrix is not Hermitian (deviation {herm_dev:.3e})",
                bin_path.display()
            ),
        ));
    }
    Ok(Some(mat))
}

#[allow(clippy::too_many_arguments)]
fn store_verified_rho_ref_cache(
    cache_dir: &Path,
    rho_ref_id: &str,
    rho_ref_fingerprint_sha256: &str,
    model_file_sha256: &str,
    producer: &ProducerIdentity,
    producer_fingerprint_sha256: &str,
    mat: &Mat<C64>,
) -> Result<(), RunError> {
    if let Ok(meta) = fs::symlink_metadata(cache_dir)
        && (meta.file_type().is_symlink() || !meta.file_type().is_dir())
    {
        return Err(err(
            5,
            format!(
                "refusing non-directory or symlink cache_dir {}",
                cache_dir.display()
            ),
        ));
    }
    let entry_dir = cache_dir.join(rho_ref_id);
    if let Ok(meta) = fs::symlink_metadata(&entry_dir)
        && (meta.file_type().is_symlink() || !meta.file_type().is_dir())
    {
        return Err(err(
            5,
            format!(
                "refusing non-directory or symlink rho_ref cache entry {}",
                entry_dir.display()
            ),
        ));
    }
    fs::create_dir_all(&entry_dir)?;

    let raw_bin = mat_to_le_bytes(mat);
    let payload_sha256 = sha256(&raw_bin);
    let manifest = RhoRefCacheManifest {
        schema_version: RHO_REF_CACHE_SCHEMA_VERSION,
        kind: RHO_REF_CACHE_KIND.to_owned(),
        rho_ref_id: rho_ref_id.to_owned(),
        rho_ref_fingerprint_sha256: rho_ref_fingerprint_sha256.to_owned(),
        model_file_sha256: model_file_sha256.to_owned(),
        producer: producer.clone(),
        producer_fingerprint_sha256: producer_fingerprint_sha256.to_owned(),
        device_dim: mat.nrows(),
        payload_sha256,
        payload_byte_len: raw_bin.len(),
    };
    let mut state_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| err(5, format!("serialize rho_ref manifest: {e}")))?;
    state_bytes.push(b'\n');

    // Payload-first atomic commit so a crash never leaves a manifest without its payload.
    atomic_write_immutable(&entry_dir.join("rho_ref.bin"), &raw_bin)?;
    atomic_write_immutable(&entry_dir.join("rho_ref_state.json"), &state_bytes)?;
    Ok(())
}

fn compute_equilibrium_rho_ref(
    base_system: KeldyshSystem<'_>,
    fermi_energy_ha: f64,
    kt_left_ha: f64,
    solver: &SolverSection,
    solver_settings: &SolverSettings,
) -> Result<Mat<C64>, RunError> {
    let eq_cfg = KeldyshConfig {
        mu_left: fermi_energy_ha,
        mu_right: fermi_energy_ha,
        kt_left: kt_left_ha,
        kt_right: kt_left_ha,
        anchor: ContourAnchor::RightLead,
        ozaki_poles: solver.ozaki_poles,
        max_ozaki_poles: solver.max_ozaki_poles,
        contour_tol: solver.contour_tol,
        imag_axis_scale: DEFAULT_IMAG_AXIS_SCALE,
        tail_multiplier: solver.tail_multiplier,
        quad_abs_tol: solver.quad_abs_tol,
        quad_rel_tol: solver.quad_rel_tol,
        max_quad_evals: solver.max_quad_evals,
        audit_dual_anchor: false,
        anchor_tol: None,
    };
    let dens = keldysh_density_matrix(base_system, &eq_cfg, solver_settings)
        .map_err(|e| map_engine_error(NegfPoisson3dError::Keldysh(e)))?;
    Ok(dens.rho)
}

fn write_sample_outputs(
    sample_dir: &Path,
    sample: &NormalizedSamplePlan,
    cache_status: RhoRefCacheStatus,
    res: &NegfPoisson3dResult,
) -> Result<(), RunError> {
    fs::create_dir_all(sample_dir)?;
    atomic_write_file(
        &sample_dir.join("u_el_ha.bin"),
        &array3_to_le_bytes(&res.electron_potential_energy_ha),
    )?;
    atomic_write_file(
        &sample_dir.join("phi_ha_per_e.bin"),
        &array3_to_le_bytes(&res.electrostatic_potential_ha_per_e),
    )?;
    atomic_write_file(
        &sample_dir.join("delta_ne_per_bohr3.bin"),
        &array3_to_le_bytes(&res.excess_electron_density_per_bohr3),
    )?;
    atomic_write_file(
        &sample_dir.join("net_charge_e_per_bohr3.bin"),
        &array3_to_le_bytes(&res.net_charge_density_e_per_bohr3),
    )?;

    let pdiag = res.poisson_diagnostics;
    let spacing = res.grid.spacing_bohr();
    let transverse = res.grid.periodic_transverse_lengths_bohr();
    let mut sample_map = serde_json::Map::new();
    let mut insert_all = |obj: serde_json::Value| {
        if let serde_json::Value::Object(entries) = obj {
            sample_map.extend(entries);
        }
    };
    insert_all(json!({
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "kind": "baandi_negf_poisson_3d_model_sample_v1",
        "model_tag": res.model,
        "model": res.model,
        "name": sample.name,
        "energy_unit": res.energy_unit,
        "orthogonality": "orthonormal",
        "bias_ha": res.bias_ha,
        "bias_split": res.bias_split,
        "mu_left_ha": res.mu_left_ha,
        "mu_right_ha": res.mu_right_ha,
        "v_left_ha": res.v_left_ha.0,
        "v_right_ha": res.v_right_ha.0,
        "kt_left_ha": sample.kt_left_ha,
        "kt_right_ha": sample.kt_right_ha,
        "eta_ha": sample.eta_ha,
        "spin_degeneracy": res.spin_degeneracy,
        "relative_permittivity": res.relative_permittivity,
        "grid_dims": res.grid.dims(),
        "grid_lengths_bohr": [
            transverse[0].0,
            transverse[1].0,
            res.grid.dirichlet_span_z_bohr().0,
        ],
        "grid_spacing_bohr": [spacing[0].0, spacing[1].0, spacing[2].0],
        "rho_ref_id": sample.rho_ref_id,
        "rho_ref_cache_status": cache_status,
    }));
    insert_all(json!({
        "current_au": res.current_au,
        "current_e_over_h": res.current_e_over_h,
        "current_reverse_au": res.current_reverse_au,
        "iterations": res.iterations,
        "converged": true,
        "final_dh_residual_ha": res.scf_delta_h_residual_ha,
        "last_grid_potential_step_ha": res.last_grid_potential_step_ha,
        "delta_h_hermiticity_error_ha": res.delta_h_hermiticity_error_ha,
        "anchor_diff_frob": res.anchor_diff_frob,
        "ozaki_poles_used": res.ozaki_poles_used,
        "occupations": res.occupations,
        "reference_occupations": res.reference_occupations,
        "excess_occupations": res.excess_occupations,
        "total_excess_electrons": res.total_excess_electrons,
        "interior_external_charge_e": res.interior_external_charge_e,
        "charge_deposition_error_e": res.charge_deposition_error_e,
        "gauss_flux_balance_error": pdiag.gauss_flux_balance_error,
        "max_poisson_residual": pdiag.max_discrete_residual_ha_per_e_bohr2,
        "poisson_diagnostics": {
            "max_discrete_residual_ha_per_e_bohr2": pdiag.max_discrete_residual_ha_per_e_bohr2,
            "max_boundary_error_ha_per_e": pdiag.max_boundary_error_ha_per_e,
            "max_fft_imaginary_residual_ha_per_e": pdiag.max_fft_imaginary_residual_ha_per_e,
            "left_boundary_flux_ha_bohr_per_e": pdiag.left_boundary_flux_ha_bohr_per_e,
            "right_boundary_flux_ha_bohr_per_e": pdiag.right_boundary_flux_ha_bohr_per_e,
            "interior_charge_e": pdiag.interior_charge_e,
            "gauss_flux_balance_error": pdiag.gauss_flux_balance_error,
        },
        "transmission_reciprocity_error_au": res.transmission_reciprocity_error_au,
        "signed_terminal_window_left_au": res.signed_terminal_window_left_au,
        "signed_terminal_window_right_au": res.signed_terminal_window_right_au,
        "signed_terminal_window_continuity_error_au": res.signed_terminal_window_continuity_error_au,
        "max_interior_bond_divergence_au": res.max_interior_bond_divergence_au,
        "projected_delta_h_ha": mat_to_json(&res.projected_delta_h_ha),
        "rho": mat_to_json(&res.rho),
        "reference_rho": mat_to_json(&res.reference_rho),
        "u_el_ha": array3_to_json(&res.electron_potential_energy_ha),
        "phi_ha_per_e": array3_to_json(&res.electrostatic_potential_ha_per_e),
        "binary_fields": {
            "u_el_ha": "u_el_ha.bin",
            "phi_ha_per_e": "phi_ha_per_e.bin",
            "delta_ne_per_bohr3": "delta_ne_per_bohr3.bin",
            "net_charge_e_per_bohr3": "net_charge_e_per_bohr3.bin",
        },
        "limitations": LIMITATIONS,
    }));
    let sample_doc = serde_json::Value::Object(sample_map);
    let mut json_bytes = serde_json::to_vec_pretty(&sample_doc)
        .map_err(|e| err(5, format!("serialize sample_result.json: {e}")))?;
    json_bytes.push(b'\n');
    atomic_write_file(&sample_dir.join("sample_result.json"), &json_bytes)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Public entry points: validate_file, cli_validate, execute
// ---------------------------------------------------------------------------

/// Validate a `negf-poisson-3d-model` TOML input with zero solver compute and
/// zero filesystem writes, returning the normalized execution plan.
pub fn validate_file(input: &Path) -> Result<NormalizedPlan, RunError> {
    let prepared = prepare_validated(input, &CliOptions::default())?;
    Ok(prepared.plan)
}

/// CLI handler for `baandi validate FILE.toml [--json] [--explain]` when the
/// input selects `negf-poisson-3d-model` or declares `[negf_poisson_3d_model]`.
pub fn cli_validate(
    input: &Path,
    json_out: bool,
    explain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    match validate_file(input) {
        Ok(plan) => {
            if json_out {
                let report = json!({
                    "schema_version": 1,
                    "valid": true,
                    "task": "negf-poisson-3d-model",
                    "model": MODEL_TAG,
                    "overrides": [],
                    "findings": [],
                    "plan": plan,
                });
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Valid negf-poisson-3d-model input ({MODEL_TAG}): plan={} device_dim={} grid={:?} samples={} unique_rho_ref={} (zero compute performed)",
                    plan.plan_id,
                    plan.device_dim,
                    plan.grid_dims,
                    plan.samples.len(),
                    plan.unique_rho_ref_ids.len(),
                );
                if explain {
                    for note in LIMITATIONS {
                        println!("  scope: {note}");
                    }
                }
            }
            Ok(())
        }
        Err(e) => {
            if json_out {
                let report = json!({
                    "schema_version": 1,
                    "valid": false,
                    "task": "negf-poisson-3d-model",
                    "model": MODEL_TAG,
                    "overrides": [],
                    "findings": [{
                        "severity": "error",
                        "code": "NEGF3D_INPUT_INVALID",
                        "message": e.cause,
                    }],
                    "plan": Value::Null,
                });
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                eprintln!("error: {e}");
            }
            Err(e.to_string().into())
        }
    }
}

/// Execute (or `--plan-only` plan) a `negf-poisson-3d-model` TOML input.
pub fn execute(input: &Path, opts: &CliOptions) -> Result<Option<RunResult>, RunError> {
    if crate::parallel::size() > 1 {
        return Err(err(
            1,
            "negf-poisson-3d-model supports single-rank serial execution only (multi-rank MPI is unsupported and rejected fail-closed)",
        ));
    }

    let prepared = prepare_validated(input, opts)?;

    if opts.plan_only {
        if opts.json {
            let text = serde_json::to_string_pretty(&prepared.plan)
                .map_err(|e| err(5, format!("serialize plan JSON: {e}")))?;
            println!("{text}");
        } else {
            println!(
                "Plan {}: model={} device_dim={} grid={:?} samples={} unique_rho_ref={} cache={} (plan-only; no compute or output writes performed)",
                prepared.plan.plan_id,
                prepared.plan.model_tag,
                prepared.plan.device_dim,
                prepared.plan.grid_dims,
                prepared.plan.samples.len(),
                prepared.plan.unique_rho_ref_ids.len(),
                prepared.plan.cache_mode.name(),
            );
        }
        return Ok(None);
    }

    let disk_cache_active = match prepared.plan.cache_mode {
        WorkflowCacheMode::Off => false,
        WorkflowCacheMode::Reuse => {
            if let Some(ref reason) = prepared.plan.persistent_cache_disabled_reason {
                eprintln!("warning: {reason}");
                check_no_preexisting_cache_entries_for_unverified_runtime(
                    &prepared.cache_dir,
                    &prepared.plan.unique_rho_ref_ids,
                    reason,
                )?;
                false
            } else {
                prepared
                    .producer
                    .validate_for_persistent_cache()
                    .map_err(|e| {
                        err(
                            5,
                            format!(
                                "refusing persistent rho_ref cache reuse with unqualified producer identity: {e}; set cache = \"off\""
                            ),
                        )
                    })?;
                true
            }
        }
    };

    fs::create_dir_all(&prepared.output_dir)?;
    let mut plan_bytes = serde_json::to_vec_pretty(&prepared.plan)
        .map_err(|e| err(5, format!("serialize plan.json: {e}")))?;
    plan_bytes.push(b'\n');
    atomic_write_file(&prepared.output_dir.join("plan.json"), &plan_bytes)?;

    let mut in_memory_rho_ref: HashMap<String, Mat<C64>> = HashMap::new();
    let mut rho_ref_computations = 0_usize;
    let mut rho_ref_in_memory_reuses = 0_usize;
    let mut rho_ref_disk_cache_hits = 0_usize;
    let mut summaries = Vec::with_capacity(prepared.samples.len());

    for sample in &prepared.samples {
        let (rho_ref, cache_status) = match prepared.solver.reference_density {
            ReferenceDensityMode::ExplicitFromModelFile => (
                prepared
                    .explicit_reference_rho
                    .clone()
                    .expect("validated explicit reference_rho"),
                RhoRefCacheStatus::ExplicitFromModelFile,
            ),
            ReferenceDensityMode::EquilibriumZeroBias => {
                let id = sample
                    .plan
                    .rho_ref_id
                    .as_deref()
                    .expect("validated rho_ref_id");
                let fp = sample
                    .plan
                    .rho_ref_fingerprint_sha256
                    .as_deref()
                    .expect("validated rho_ref_fingerprint");
                if let Some(cached) = in_memory_rho_ref.get(id) {
                    rho_ref_in_memory_reuses += 1;
                    (cached.clone(), RhoRefCacheStatus::ReusedInRun)
                } else if disk_cache_active {
                    if let Some(disk_mat) = load_verified_rho_ref_cache(
                        &prepared.cache_dir,
                        id,
                        fp,
                        &prepared.plan.model_file_sha256,
                        prepared.base_system.device_dim(),
                        prepared.solver.hermiticity_tol,
                        &prepared.producer,
                    )? {
                        in_memory_rho_ref.insert(id.to_owned(), disk_mat.clone());
                        rho_ref_disk_cache_hits += 1;
                        (disk_mat, RhoRefCacheStatus::ReusedFromCache)
                    } else {
                        let computed = compute_equilibrium_rho_ref(
                            prepared.base_system.as_keldysh(),
                            prepared.fermi_energy_ha,
                            sample.plan.kt_left_ha,
                            &prepared.solver,
                            &sample.solver_settings,
                        )?;
                        store_verified_rho_ref_cache(
                            &prepared.cache_dir,
                            id,
                            fp,
                            &prepared.plan.model_file_sha256,
                            &prepared.producer,
                            &prepared.plan.producer_fingerprint_sha256,
                            &computed,
                        )?;
                        in_memory_rho_ref.insert(id.to_owned(), computed.clone());
                        rho_ref_computations += 1;
                        (computed, RhoRefCacheStatus::Computed)
                    }
                } else {
                    let computed = compute_equilibrium_rho_ref(
                        prepared.base_system.as_keldysh(),
                        prepared.fermi_energy_ha,
                        sample.plan.kt_left_ha,
                        &prepared.solver,
                        &sample.solver_settings,
                    )?;
                    in_memory_rho_ref.insert(id.to_owned(), computed.clone());
                    rho_ref_computations += 1;
                    (computed, RhoRefCacheStatus::Computed)
                }
            }
        };

        let cfg = build_engine_config(
            prepared.fermi_energy_ha,
            sample.plan.bias_ha,
            sample.plan.bias_split,
            sample.plan.kt_left_ha,
            sample.plan.kt_right_ha,
            prepared.spin_degeneracy,
            prepared.relative_permittivity,
            prepared.external_charge.clone(),
            ReferenceDensityMatrix::ExplicitSingleSpin(rho_ref),
            &prepared.solver,
        );
        let res = solve_poisson_negf_3d(
            prepared.base_system.as_keldysh(),
            &prepared.basis_map,
            &cfg,
            &sample.solver_settings,
        )
        .map_err(map_engine_error)?;

        let sample_dir = prepared.output_dir.join(&sample.plan.output_rel);
        write_sample_outputs(&sample_dir, &sample.plan, cache_status, &res)?;

        let pdiag = res.poisson_diagnostics;
        summaries.push(SampleSummary {
            name: sample.plan.name.clone(),
            bias_ha: res.bias_ha,
            bias_split: res.bias_split,
            eta_ha: sample.plan.eta_ha,
            kt_left_ha: sample.plan.kt_left_ha,
            kt_right_ha: sample.plan.kt_right_ha,
            rho_ref_id: sample.plan.rho_ref_id.clone(),
            rho_ref_cache_status: cache_status,
            current_au: res.current_au,
            current_e_over_h: res.current_e_over_h,
            iterations: res.iterations,
            converged: true,
            final_dh_residual_ha: res.scf_delta_h_residual_ha,
            charge_deposition_error_e: res.charge_deposition_error_e,
            gauss_flux_balance_error: pdiag.gauss_flux_balance_error,
            max_poisson_residual: pdiag.max_discrete_residual_ha_per_e_bohr2,
            transmission_reciprocity_error_au: res.transmission_reciprocity_error_au,
            signed_terminal_window_left_au: res.signed_terminal_window_left_au,
            signed_terminal_window_right_au: res.signed_terminal_window_right_au,
            signed_terminal_window_continuity_error_au: res
                .signed_terminal_window_continuity_error_au,
            max_interior_bond_divergence_au: res.max_interior_bond_divergence_au,
            sample_result_rel: format!("{}/sample_result.json", sample.plan.output_rel),
        });
    }

    let result = RunResult {
        schema_version: RESULT_SCHEMA_VERSION,
        kind: "baandi_negf_poisson_3d_model_result_v1".to_owned(),
        model_tag: MODEL_TAG.to_owned(),
        model: MODEL_TAG.to_owned(),
        plan_id: prepared.plan.plan_id,
        plan_sha256: prepared.plan.plan_sha256,
        producer: prepared.plan.producer,
        producer_fingerprint_sha256: prepared.plan.producer_fingerprint_sha256,
        cache_mode: prepared.plan.cache_mode,
        persistent_cache_disabled_reason: prepared.plan.persistent_cache_disabled_reason,
        cache_dir: prepared.plan.cache_dir,
        output_dir: prepared.plan.output_dir,
        rho_ref_computations,
        rho_ref_in_memory_reuses,
        rho_ref_disk_cache_hits,
        unique_rho_ref_ids: prepared.plan.unique_rho_ref_ids,
        converged: true,
        samples: summaries,
        limitations: prepared.plan.limitations,
    };

    let mut res_bytes = serde_json::to_vec_pretty(&result)
        .map_err(|e| err(5, format!("serialize results.json: {e}")))?;
    res_bytes.push(b'\n');
    atomic_write_file(&prepared.output_dir.join("results.json"), &res_bytes)?;

    if opts.json {
        let text = serde_json::to_string_pretty(&result)
            .map_err(|e| err(5, format!("serialize results JSON: {e}")))?;
        println!("{text}");
    } else {
        println!(
            "negf-poisson-3d-model ({MODEL_TAG}) completed: {} sample(s), rho_ref computed={} in_memory={} disk_hits={} output={}",
            result.samples.len(),
            result.rho_ref_computations,
            result.rho_ref_in_memory_reuses,
            result.rho_ref_disk_cache_hits,
            result.output_dir,
        );
        for s in &result.samples {
            println!(
                "  sample {}: V={:+.6} Ha alpha={:.3} I={:+.12e} a.u. iters={} dh_res={:.3e} Ha",
                s.name, s.bias_ha, s.bias_split, s.current_au, s.iterations, s.final_dh_residual_ha
            );
        }
    }

    Ok(Some(result))
}
