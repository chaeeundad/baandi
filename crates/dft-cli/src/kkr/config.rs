//! Strict versioned TOML configuration parser and validator for `baandi kkr`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use dft_geometry::Cell;
use dft_geometry::kpoints::{KPoint, monkhorst_pack};
use dft_physics::kkr::conventions::{KkrConventions, SpinNormalization, ry_to_ha};
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::cpa_electrostatics::{CpaElectrostaticsModel, DEFAULT_NEUTRALITY_TOL};
use dft_physics::kkr::dirac_core::{
    C_LIGHT_AU as CORE_C_LIGHT_AU, DiracCoreSolverConfig, DiracCoreStateSpec,
};
use dft_physics::kkr::scalar_rel::{C_LIGHT_AU as VALENCE_C_LIGHT_AU, ValenceRelativityMode};
use dft_physics::kkr::scattering::{
    CommonMuffinTinPotential, MAX_SCATTERING_LMAX, R_MT_MATCH_TOL_BOHR,
};
use dft_physics::kkr::scf_contract::{
    KKR_SCF_STATE_SCHEMA_VERSION, KkrContourConfig, KkrDampingRetryConfig, KkrScfAcceptedState,
    KkrScfAnomalyConfig, KkrScfComponentState, KkrScfMixing, KkrScfResiduals, KkrScfTolerances,
};
use dft_physics::kkr::tau_dos::fcc_cubic_ibz_kpoints;
use dft_physics::kkr::vwn::KkrXcFunctional;
use dft_physics::kkr::w2_contract::{KkrCoreUpdateMode, KkrWeek2PhysicsOptions};
use dft_units::{LengthUnit, to_bohr};
use serde::{Deserialize, Serialize};

use super::KkrCliError;
use super::output::sha256_hex;

/// Supported input TOML schema version for `baandi kkr`.
pub const KKR_INPUT_SCHEMA_VERSION: u32 = 1;

const CONCENTRATION_SUM_TOL: f64 = 1e-12;
const V_MTZ_MATCH_TOL_HA: f64 = 1e-12;
const LATTICE_MATCH_TOL_BOHR: f64 = 1e-9;

/// Calculation mode for `baandi kkr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KkrMode {
    FixedPotentialDos,
    ExperimentalScf,
    PostScfDos,
}

impl KkrMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FixedPotentialDos => "fixed_potential_dos",
            Self::ExperimentalScf => "experimental_scf",
            Self::PostScfDos => "post_scf_dos",
        }
    }
}

/// Explicit length unit declared in `[units]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnitInput {
    Bohr,
    Angstrom,
}

impl LengthUnitInput {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bohr => "bohr",
            Self::Angstrom => "angstrom",
        }
    }

    pub fn to_bohr(self, val: f64) -> f64 {
        match self {
            Self::Bohr => val,
            Self::Angstrom => to_bohr(val, LengthUnit::Angstrom),
        }
    }
}

/// Explicit energy unit declared in `[units]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyUnitInput {
    Hartree,
    Rydberg,
}

impl EnergyUnitInput {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hartree => "hartree",
            Self::Rydberg => "rydberg",
        }
    }

    pub fn to_ha(self, val: f64) -> f64 {
        match self {
            Self::Hartree => val,
            Self::Rydberg => ry_to_ha(val),
        }
    }
}

/// Supported primitive cubic Bravais lattice shorthands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BravaisLattice {
    Fcc,
    Bcc,
    Sc,
}

impl BravaisLattice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fcc => "fcc",
            Self::Bcc => "bcc",
            Self::Sc => "sc",
        }
    }

    pub fn primitive_rows_bohr(self, a_bohr: f64) -> [[f64; 3]; 3] {
        let half = 0.5 * a_bohr;
        match self {
            Self::Fcc => [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
            Self::Bcc => [
                [-half, half, half],
                [half, -half, half],
                [half, half, -half],
            ],
            Self::Sc => [[a_bohr, 0.0, 0.0], [0.0, a_bohr, 0.0], [0.0, 0.0, a_bohr]],
        }
    }
}

/// Brillouin-zone symmetry reduction mode for `[k_mesh]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KMeshSymmetry {
    #[default]
    Off,
    FccOh,
}

impl KMeshSymmetry {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::FccOh => "fcc_oh",
        }
    }
}

/// Mixing specification in `[scf.mixing]`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "scheme", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScfMixingToml {
    Linear { beta: f64 },
    Anderson { beta: f64, history: usize },
}

impl ScfMixingToml {
    pub fn to_contract(self) -> KkrScfMixing {
        match self {
            Self::Linear { beta } => KkrScfMixing::Linear { beta },
            Self::Anderson { beta, history } => KkrScfMixing::Anderson { beta, history },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrInputToml {
    schema_version: u32,
    mode: KkrMode,
    units: UnitsToml,
    lattice: LatticeToml,
    kkr: KkrSectionToml,
    k_mesh: KMeshToml,
    energy_grid: Option<EnergyGridToml>,
    components: Vec<ComponentToml>,
    cpa: Option<CpaSectionToml>,
    scf: Option<ScfSectionToml>,
    post_scf_dos: Option<PostScfDosSectionToml>,
    output: Option<OutputSectionToml>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnitsToml {
    length: LengthUnitInput,
    energy: EnergyUnitInput,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LatticeToml {
    vectors: Option<[[f64; 3]; 3]>,
    bravais: Option<BravaisLattice>,
    a: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrSectionToml {
    lmax: usize,
    v_mtz: Option<f64>,
    eta: f64,
    spin: String,
    #[serde(default)]
    full_potential: bool,
    #[serde(default)]
    soc: bool,
    potential_shape: Option<String>,
    valence_relativity: Option<String>,
    speed_of_light_au: Option<f64>,
    xc_functional: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KMeshToml {
    grid: [usize; 3],
    #[serde(default)]
    shift: [f64; 3],
    #[serde(default)]
    symmetry: KMeshSymmetry,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnergyGridToml {
    e_min: f64,
    e_max: f64,
    n_points: usize,
    e_fermi: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentToml {
    label: String,
    concentration: f64,
    potential_csv: Option<PathBuf>,
    atomic_number: Option<f64>,
    core_electrons: Option<f64>,
    core_density_csv: Option<PathBuf>,
    core_shells: Option<Vec<String>>,
}

fn default_cpa_max_iterations() -> usize {
    200
}

fn default_cpa_tolerance() -> f64 {
    1e-10
}

fn default_cpa_mixing_alpha() -> f64 {
    0.5
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CpaSectionToml {
    #[serde(default)]
    allow_experimental: bool,
    #[serde(default = "default_cpa_max_iterations")]
    max_iterations: usize,
    #[serde(default = "default_cpa_tolerance")]
    tolerance: f64,
    #[serde(default = "default_cpa_mixing_alpha")]
    mixing_alpha: f64,
    #[serde(default = "default_true")]
    enforce_causality: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScfElectrostaticsToml {
    model: String,
    beta_scr: Option<f64>,
    alpha_onsite: Option<f64>,
}

fn default_contour_workers() -> usize {
    1
}

fn default_damping_retry_factor() -> f64 {
    0.5
}

fn default_min_mixing_beta() -> f64 {
    1e-3
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScfSectionToml {
    #[serde(default)]
    allow_experimental: bool,
    max_iterations: usize,
    energy_tol: f64,
    charge_tol: f64,
    potential_rms_tol: f64,
    cpa_tol: f64,
    mixing: ScfMixingToml,
    contour_e_bot: f64,
    contour_points: usize,
    contour_min_imag: f64,
    #[serde(default = "default_contour_workers")]
    contour_workers: usize,
    checkpoint_file: Option<PathBuf>,
    #[serde(default)]
    resume: bool,
    resume_checkpoint: Option<PathBuf>,
    continuation_checkpoint: Option<PathBuf>,
    #[serde(default)]
    allow_legacy_continuation_metadata: bool,
    #[serde(default)]
    cpa_dual_start_check: bool,
    #[serde(default)]
    max_damping_retries: usize,
    #[serde(default = "default_damping_retry_factor")]
    damping_retry_factor: f64,
    #[serde(default = "default_min_mixing_beta")]
    min_mixing_beta: f64,
    max_e_fermi_step_ha: Option<f64>,
    min_species_valence_electrons: Option<f64>,
    max_species_valence_jump: Option<f64>,
    core_mode: Option<String>,
    core_speed_of_light_au: Option<f64>,
    electrostatics: Option<ScfElectrostaticsToml>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PostScfDosSectionToml {
    #[serde(default)]
    allow_experimental: bool,
    checkpoint_file: PathBuf,
    core_mode: Option<String>,
    core_speed_of_light_au: Option<f64>,
    electrostatics: Option<ScfElectrostaticsToml>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputSectionToml {
    directory: Option<PathBuf>,
}

/// Validated, Hartree/Bohr-normalized energy grid.
#[derive(Clone, Debug)]
pub struct PreparedEnergyGrid {
    pub e_min_ha: f64,
    pub e_max_ha: f64,
    pub n_points: usize,
    pub e_fermi_ha: Option<f64>,
    pub energies_ha: Vec<f64>,
}

/// Validated component potential (and optional SCF core metadata).
#[derive(Clone, Debug)]
pub struct PreparedComponent {
    pub label: String,
    pub concentration: f64,
    pub potential_path: Option<PathBuf>,
    pub potential_sha256: Option<String>,
    pub common: Option<CommonMuffinTinPotential>,
    pub atomic_number: Option<f64>,
    pub core_electrons: Option<f64>,
    pub core_density_path: Option<PathBuf>,
    pub core_density_sha256: Option<String>,
    pub n_core_r: Option<Vec<f64>>,
    pub core_shells: Vec<DiracCoreStateSpec>,
}

/// Validated SCF configuration mapped to `scf_contract` domain types.
#[derive(Clone, Debug)]
pub struct PreparedScfConfig {
    pub tolerances: KkrScfTolerances,
    pub mixing: KkrScfMixing,
    pub contour: KkrContourConfig,
    pub contour_workers: usize,
    pub checkpoint_file: Option<PathBuf>,
    pub resume: bool,
    pub continuation_checkpoint: Option<PathBuf>,
    pub allow_legacy_continuation_metadata: bool,
    pub cpa_dual_start_check: bool,
    pub anomaly_config: KkrScfAnomalyConfig,
    pub damping_retry: KkrDampingRetryConfig,
}

/// Validated `mode = "post_scf_dos"` checkpoint source configuration.
#[derive(Clone, Debug)]
pub struct PreparedPostScfDosConfig {
    pub checkpoint_file: PathBuf,
}

/// Explicit spherical potential convention from the input deck.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PotentialShape {
    Asa,
    MuffinTin,
}

/// Fully validated, Hartree/Bohr-normalized KKR calculation input.
#[derive(Clone, Debug)]
pub struct PreparedKkrInput {
    pub schema_version: u32,
    pub mode: KkrMode,
    pub input_path: PathBuf,
    pub input_sha256: String,
    pub output_dir: PathBuf,
    pub input_length_unit: LengthUnitInput,
    pub input_energy_unit: EnergyUnitInput,
    pub bravais: Option<BravaisLattice>,
    pub lattice_a_bohr: Option<f64>,
    pub lattice_rows_bohr: [[f64; 3]; 3],
    pub cell: Cell,
    pub conventions: KkrConventions,
    pub eta_ha: f64,
    pub k_grid: [usize; 3],
    pub k_shift: [f64; 3],
    pub k_symmetry: KMeshSymmetry,
    pub kpoints: Vec<KPoint>,
    pub energy_grid: Option<PreparedEnergyGrid>,
    pub components: Vec<PreparedComponent>,
    pub cpa: Option<CpaConfig>,
    pub scf: Option<PreparedScfConfig>,
    pub post_scf_dos: Option<PreparedPostScfDosConfig>,
    pub potential_shape: Option<PotentialShape>,
    pub week2_options: KkrWeek2PhysicsOptions,
}

impl PreparedKkrInput {
    /// Machine-readable scope identifier recorded in provenance and CSV headers.
    pub fn scope_tag(&self) -> &'static str {
        match self.mode {
            KkrMode::FixedPotentialDos => {
                if self.components.len() == 1 {
                    "experimental_fixed_potential_pure_metal_dos"
                } else {
                    "experimental_fixed_potential_cpa_dos"
                }
            }
            KkrMode::ExperimentalScf => "experimental_asa_scf",
            KkrMode::PostScfDos => {
                if self.components.len() == 1 {
                    "experimental_post_scf_pure_metal_dos"
                } else {
                    "experimental_post_scf_alloy_cpa_dos"
                }
            }
        }
    }

    /// Explicit honesty-first verification status recorded in provenance.
    ///
    /// Never claims unverified release support or physical parity.
    pub fn verification_status_tag(&self) -> &'static str {
        match self.mode {
            KkrMode::PostScfDos if self.components.len() >= 2 => {
                "experimental_unverified_physical_validation_pending"
            }
            _ => "experimental_unvalidated",
        }
    }

    /// Build a validated iteration-0 [`KkrScfAcceptedState`] from prepared SCF components.
    pub fn build_initial_scf_state(&self) -> Result<KkrScfAcceptedState, KkrCliError> {
        let scf = self.scf.as_ref().ok_or_else(|| {
            KkrCliError::InvalidInput("cannot build initial SCF state without [scf] section".into())
        })?;
        let mut comp_states = Vec::with_capacity(self.components.len());
        for comp in &self.components {
            let common = comp.common.as_ref().ok_or_else(|| {
                KkrCliError::InvalidInput(format!(
                    "component '{}' requires potential_csv for experimental_scf",
                    comp.label
                ))
            })?;
            let z_atom = comp.atomic_number.ok_or_else(|| {
                KkrCliError::InvalidInput(format!(
                    "component '{}' requires atomic_number for experimental_scf",
                    comp.label
                ))
            })?;
            let core_e = comp.core_electrons.ok_or_else(|| {
                KkrCliError::InvalidInput(format!(
                    "component '{}' requires core_electrons for experimental_scf",
                    comp.label
                ))
            })?;
            let n_core = comp.n_core_r.clone().ok_or_else(|| {
                KkrCliError::InvalidInput(format!(
                    "component '{}' requires core_density_csv for experimental_scf",
                    comp.label
                ))
            })?;
            let r_bohr = common.potential().r_bohr().to_vec();
            let v_in_ha = common.potential().v_ha().to_vec();
            let n_pts = r_bohr.len();
            let state = KkrScfComponentState {
                label: comp.label.clone(),
                concentration: comp.concentration,
                atomic_number_z: z_atom,
                core_electrons: core_e,
                r_bohr,
                v_out_ha: v_in_ha.clone(),
                v_in_ha,
                n_val_r: vec![0.0; n_pts],
                n_core_r: n_core,
                valence_electrons: (z_atom - core_e).max(0.0),
            };
            state.validate()?;
            comp_states.push(state);
        }

        let initial_ef_ha = self
            .energy_grid
            .as_ref()
            .and_then(|g| g.e_fermi_ha)
            .or_else(|| {
                self.components[0]
                    .common
                    .as_ref()
                    .and_then(|c| c.e_fermi_pot_ha())
                    .map(|ef_abs| ef_abs - self.conventions.v_mtz_ha)
            })
            .unwrap_or(scf.contour.e_bot_ha + 0.5);

        let initial_state = KkrScfAcceptedState {
            schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
            iteration: 0,
            e_fermi_ha: initial_ef_ha,
            v_mtz_ha: self.conventions.v_mtz_ha,
            total_energy_ha: 0.0,
            residuals: KkrScfResiduals {
                energy_diff_ha: None,
                charge_neutrality_err: 0.0,
                density_rms: 0.0,
                potential_rms_ha: 0.0,
                max_cpa_t_residual: 0.0,
                max_cpa_tau_residual: 0.0,
            },
            components: comp_states,
            converged: false,
            lmax: Some(self.conventions.lmax),
            k_mesh: Some(self.k_grid),
        };
        initial_state.validate()?;
        Ok(initial_state)
    }
}

/// Read, parse, and strictly validate a `baandi kkr` TOML input and all referenced files.
pub fn load_and_validate(
    input_path: &Path,
    output_dir_override: Option<&Path>,
) -> Result<PreparedKkrInput, KkrCliError> {
    let raw_bytes = fs::read(input_path).map_err(|e| {
        KkrCliError::Io(format!(
            "failed to read input '{}': {e}",
            input_path.display()
        ))
    })?;
    let input_sha256 = sha256_hex(&raw_bytes);
    let raw_text = String::from_utf8(raw_bytes).map_err(|e| {
        KkrCliError::InvalidInput(format!(
            "input '{}' is not valid UTF-8: {e}",
            input_path.display()
        ))
    })?;

    let parsed: KkrInputToml = toml::from_str(&raw_text).map_err(|e| {
        KkrCliError::InvalidInput(format!(
            "TOML parse error in '{}': {e}",
            input_path.display()
        ))
    })?;

    if parsed.schema_version != KKR_INPUT_SCHEMA_VERSION {
        return Err(KkrCliError::InvalidInput(format!(
            "unsupported schema_version={}, expected {}",
            parsed.schema_version, KKR_INPUT_SCHEMA_VERSION
        )));
    }

    let base_dir = input_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Validate [kkr] physics and explicit scope guards.
    let potential_shape = validate_kkr_section(&parsed.kkr)?;
    let lmax = parsed.kkr.lmax;
    if lmax > MAX_SCATTERING_LMAX {
        return Err(KkrCliError::InvalidInput(format!(
            "kkr.lmax={lmax} exceeds MAX_SCATTERING_LMAX={MAX_SCATTERING_LMAX}"
        )));
    }
    let v_mtz_raw = match (parsed.mode, parsed.kkr.v_mtz) {
        (KkrMode::PostScfDos, opt) => opt.unwrap_or(0.0),
        (_, Some(v)) => v,
        (_, None) => {
            return Err(KkrCliError::InvalidInput(format!(
                "kkr.v_mtz is required when mode = \"{}\"",
                parsed.mode.as_str()
            )));
        }
    };
    if !v_mtz_raw.is_finite() {
        return Err(KkrCliError::InvalidInput("kkr.v_mtz must be finite".into()));
    }
    if !parsed.kkr.eta.is_finite() || parsed.kkr.eta <= 0.0 {
        return Err(KkrCliError::InvalidInput(format!(
            "kkr.eta must be finite and > 0, got {}",
            parsed.kkr.eta
        )));
    }
    let v_mtz_ha = parsed.units.energy.to_ha(v_mtz_raw);
    let eta_ha = parsed.units.energy.to_ha(parsed.kkr.eta);
    let conventions =
        KkrConventions::new(lmax, v_mtz_ha, SpinNormalization::NonmagneticSpinSummed)?;

    // Validate [lattice].
    let ParsedLattice {
        bravais,
        a_bohr: lattice_a_bohr,
        rows_bohr: lattice_rows_bohr,
    } = parse_lattice(&parsed.lattice, parsed.units.length)?;
    let cell = Cell::from_user_rows_bohr(lattice_rows_bohr)
        .map_err(|e| KkrCliError::InvalidInput(format!("invalid lattice: {e}")))?;

    // Validate [k_mesh].
    let kpoints = build_kpoints(&parsed.k_mesh, bravais, lattice_rows_bohr)?;

    // Validate [energy_grid].
    let energy_grid = match (&parsed.mode, &parsed.energy_grid) {
        (KkrMode::FixedPotentialDos, None) => {
            return Err(KkrCliError::InvalidInput(
                "[energy_grid] is required when mode = \"fixed_potential_dos\"".into(),
            ));
        }
        (KkrMode::PostScfDos, None) => {
            return Err(KkrCliError::InvalidInput(
                "[energy_grid] is required when mode = \"post_scf_dos\"".into(),
            ));
        }
        (_, Some(eg)) => Some(prepare_energy_grid(eg, parsed.units.energy)?),
        (KkrMode::ExperimentalScf, None) => None,
    };

    // Validate [[components]].
    if parsed.components.is_empty() {
        return Err(KkrCliError::InvalidInput(
            "at least one [[components]] entry is required".into(),
        ));
    }
    let mut seen_labels = BTreeSet::new();
    let mut c_sum = 0.0_f64;
    let mut components = Vec::with_capacity(parsed.components.len());
    for comp in &parsed.components {
        let label = comp.label.trim();
        if label.is_empty() {
            return Err(KkrCliError::InvalidInput(
                "component label must be non-empty".into(),
            ));
        }
        if !seen_labels.insert(label.to_string()) {
            return Err(KkrCliError::InvalidInput(format!(
                "duplicate component label '{label}'"
            )));
        }
        if !comp.concentration.is_finite() || comp.concentration <= 0.0 || comp.concentration > 1.0
        {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{label}' concentration must be finite in (0, 1], got {}",
                comp.concentration
            )));
        }
        c_sum += comp.concentration;

        let (potential_path, potential_sha256, common) = match (parsed.mode, &comp.potential_csv) {
            (KkrMode::PostScfDos, Some(_)) => {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' must not specify potential_csv when mode = \"post_scf_dos\" (converged potential is loaded strictly from post_scf_dos.checkpoint_file)"
                )));
            }
            (KkrMode::PostScfDos, None) => (None, None, None),
            (_, None) => {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' must specify potential_csv when mode = \"{}\"",
                    parsed.mode.as_str()
                )));
            }
            (_, Some(pot_rel)) => {
                let pot_path = resolve_relative(base_dir, pot_rel);
                let pot_bytes = fs::read(&pot_path).map_err(|e| {
                    KkrCliError::Io(format!(
                        "failed to read potential CSV '{}' for component '{label}': {e}",
                        pot_path.display()
                    ))
                })?;
                let pot_sha256 = sha256_hex(&pot_bytes);
                let pot_text = String::from_utf8(pot_bytes).map_err(|e| {
                    KkrCliError::InvalidInput(format!(
                        "potential CSV '{}' is not valid UTF-8: {e}",
                        pot_path.display()
                    ))
                })?;
                let common =
                    CommonMuffinTinPotential::from_csv_str(&pot_text, lmax).map_err(|e| {
                        KkrCliError::InvalidInput(format!(
                            "failed to parse potential CSV '{}' for component '{label}': {e}",
                            pot_path.display()
                        ))
                    })?;

                if (common.v_mtz_ha() - v_mtz_ha).abs() > V_MTZ_MATCH_TOL_HA {
                    return Err(KkrCliError::InvalidInput(format!(
                        "component '{label}' potential CSV v_mtz_ha={:.12} does not match [kkr].v_mtz ({v_mtz_ha:.12} Ha); refusing silent energy-zero shift",
                        common.v_mtz_ha()
                    )));
                }
                (Some(pot_path), Some(pot_sha256), Some(common))
            }
        };

        // Validate optional or required SCF metadata.
        if let Some(z) = comp.atomic_number
            && (!z.is_finite() || z < 0.0)
        {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{label}' atomic_number must be finite and >= 0, got {z}"
            )));
        }
        if let Some(ce) = comp.core_electrons {
            if !ce.is_finite() || ce < 0.0 {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' core_electrons must be finite and >= 0, got {ce}"
                )));
            }
            if let Some(z) = comp.atomic_number
                && ce > z + 1e-12
            {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' core_electrons={ce} exceeds atomic_number={z}"
                )));
            }
        }

        let (core_density_path, core_density_sha256, n_core_r) = if let Some(core_rel) =
            &comp.core_density_csv
        {
            if parsed.mode == KkrMode::PostScfDos {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' must not specify core_density_csv when mode = \"post_scf_dos\""
                )));
            }
            let expected_r = common
                .as_ref()
                .expect("common potential loaded for non-post_scf_dos")
                .potential()
                .r_bohr();
            let core_path = resolve_relative(base_dir, core_rel);
            let core_bytes = fs::read(&core_path).map_err(|e| {
                KkrCliError::Io(format!(
                    "failed to read core_density_csv '{}' for component '{label}': {e}",
                    core_path.display()
                ))
            })?;
            let core_sha = sha256_hex(&core_bytes);
            let core_text = String::from_utf8(core_bytes).map_err(|e| {
                KkrCliError::InvalidInput(format!(
                    "core_density_csv '{}' is not valid UTF-8: {e}",
                    core_path.display()
                ))
            })?;
            let n_core = parse_core_density_csv(&core_text, expected_r, label)?;
            (Some(core_path), Some(core_sha), Some(n_core))
        } else {
            (None, None, None)
        };

        if parsed.mode == KkrMode::ExperimentalScf {
            if comp.atomic_number.is_none() {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' must specify atomic_number when mode = \"experimental_scf\""
                )));
            }
            if comp.core_electrons.is_none() {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' must specify core_electrons when mode = \"experimental_scf\""
                )));
            }
            if n_core_r.is_none() {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' must specify core_density_csv when mode = \"experimental_scf\""
                )));
            }
        }

        let core_shells = match &comp.core_shells {
            Some(raw_shells) => parse_component_core_shells(raw_shells, label)?,
            None => Vec::new(),
        };

        components.push(PreparedComponent {
            label: label.to_string(),
            concentration: comp.concentration,
            potential_path,
            potential_sha256,
            common,
            atomic_number: comp.atomic_number,
            core_electrons: comp.core_electrons,
            core_density_path,
            core_density_sha256,
            n_core_r,
            core_shells,
        });
    }

    if (c_sum - 1.0).abs() > CONCENTRATION_SUM_TOL {
        return Err(KkrCliError::InvalidInput(format!(
            "component concentrations must sum to 1.0 within {CONCENTRATION_SUM_TOL:.1e}, got {c_sum:.15}"
        )));
    }

    // Validate [cpa] gating.
    let cpa = if components.len() >= 2 {
        let section = parsed.cpa.as_ref().ok_or_else(|| {
            KkrCliError::Unsupported(
                "multi-component CPA requires an explicit [cpa] table with allow_experimental = true"
                    .into(),
            )
        })?;
        if !section.allow_experimental {
            return Err(KkrCliError::Unsupported(
                "multi-component CPA is experimental/unvalidated and requires [cpa].allow_experimental = true"
                    .into(),
            ));
        }
        validate_cpa_section(section)?
    } else {
        if parsed.cpa.is_some() {
            return Err(KkrCliError::InvalidInput(
                "[cpa] table is only valid when at least 2 [[components]] are specified".into(),
            ));
        }
        None
    };

    // Resolve output directory (never created during load/validation!).
    let output_dir = match output_dir_override {
        Some(dir) => dir.to_path_buf(),
        None => parsed
            .output
            .as_ref()
            .and_then(|o| o.directory.as_ref())
            .map(|d| resolve_relative(base_dir, d))
            .unwrap_or_else(|| base_dir.join("results")),
    };

    // Validate [scf] gating.
    let scf = match (parsed.mode, &parsed.scf) {
        (KkrMode::FixedPotentialDos, Some(_)) => {
            return Err(KkrCliError::InvalidInput(
                "[scf] table is not allowed when mode = \"fixed_potential_dos\"".into(),
            ));
        }
        (KkrMode::PostScfDos, Some(_)) => {
            return Err(KkrCliError::InvalidInput(
                "[scf] table is not allowed when mode = \"post_scf_dos\"".into(),
            ));
        }
        (KkrMode::FixedPotentialDos | KkrMode::PostScfDos, None) => None,
        (KkrMode::ExperimentalScf, None) => {
            return Err(KkrCliError::InvalidInput(
                "[scf] table is required when mode = \"experimental_scf\"".into(),
            ));
        }
        (KkrMode::ExperimentalScf, Some(section)) => {
            if !section.allow_experimental {
                return Err(KkrCliError::Unsupported(
                    "mode = \"experimental_scf\" is experimental/unvalidated and requires [scf].allow_experimental = true"
                        .into(),
                ));
            }
            Some(prepare_scf_config(
                section,
                parsed.units.energy,
                base_dir,
                &output_dir,
            )?)
        }
    };

    // Validate [post_scf_dos] gating.
    let post_scf_dos = match (parsed.mode, &parsed.post_scf_dos) {
        (KkrMode::PostScfDos, None) => {
            return Err(KkrCliError::InvalidInput(
                "[post_scf_dos] table is required when mode = \"post_scf_dos\"".into(),
            ));
        }
        (KkrMode::PostScfDos, Some(section)) => {
            if !section.allow_experimental {
                return Err(KkrCliError::Unsupported(
                    "mode = \"post_scf_dos\" is experimental/unvalidated and requires [post_scf_dos].allow_experimental = true"
                        .into(),
                ));
            }
            if section.checkpoint_file.as_os_str().is_empty() {
                return Err(KkrCliError::InvalidInput(
                    "post_scf_dos.checkpoint_file must be non-empty".into(),
                ));
            }
            Some(PreparedPostScfDosConfig {
                checkpoint_file: resolve_relative(base_dir, &section.checkpoint_file),
            })
        }
        (_, Some(_)) => {
            return Err(KkrCliError::InvalidInput(format!(
                "[post_scf_dos] table is not allowed when mode = \"{}\"",
                parsed.mode.as_str()
            )));
        }
        (_, None) => None,
    };

    let week2_options = build_week2_physics_options(
        &parsed.kkr,
        parsed.scf.as_ref(),
        parsed.post_scf_dos.as_ref(),
        &parsed.components,
        &components,
    )?;

    let prepared = PreparedKkrInput {
        schema_version: parsed.schema_version,
        mode: parsed.mode,
        input_path: input_path.to_path_buf(),
        input_sha256,
        output_dir,
        input_length_unit: parsed.units.length,
        input_energy_unit: parsed.units.energy,
        bravais,
        lattice_a_bohr,
        lattice_rows_bohr,
        cell,
        conventions,
        eta_ha,
        k_grid: parsed.k_mesh.grid,
        k_shift: parsed.k_mesh.shift,
        k_symmetry: parsed.k_mesh.symmetry,
        kpoints,
        energy_grid,
        components,
        cpa,
        scf,
        post_scf_dos,
        potential_shape,
        week2_options,
    };

    if prepared.mode == KkrMode::ExperimentalScf {
        // Validate initial SCF state contract eagerly so bad state fails even in --validate-only.
        let _ = prepared.build_initial_scf_state()?;
    }

    Ok(prepared)
}

fn validate_kkr_section(kkr: &KkrSectionToml) -> Result<Option<PotentialShape>, KkrCliError> {
    let spin_norm = kkr.spin.trim().to_ascii_lowercase();
    match spin_norm.as_str() {
        "nonmagnetic" => {}
        "collinear" | "noncollinear" | "soc" | "spin_orbit" | "magnetic" => {
            return Err(KkrCliError::Unsupported(format!(
                "kkr.spin = \"{}\" is not supported; only spin = \"nonmagnetic\" is implemented",
                kkr.spin
            )));
        }
        _ => {
            return Err(KkrCliError::InvalidInput(format!(
                "unknown kkr.spin = \"{}\"; expected \"nonmagnetic\"",
                kkr.spin
            )));
        }
    }

    if kkr.soc {
        return Err(KkrCliError::Unsupported(
            "spin-orbit coupling (kkr.soc = true) is not supported".into(),
        ));
    }
    if kkr.full_potential {
        return Err(KkrCliError::Unsupported(
            "full-potential KKR (kkr.full_potential = true) is not supported; only spherical ASA/muffin-tin potentials are supported"
                .into(),
        ));
    }
    if let Some(shape) = &kkr.potential_shape {
        match shape.trim().to_ascii_lowercase().as_str() {
            "asa" => return Ok(Some(PotentialShape::Asa)),
            "muffin_tin" => return Ok(Some(PotentialShape::MuffinTin)),
            "full_potential" | "fp" => {
                return Err(KkrCliError::Unsupported(format!(
                    "kkr.potential_shape = \"{shape}\" is not supported; only \"asa\" or \"muffin_tin\" is supported"
                )));
            }
            _ => {
                return Err(KkrCliError::InvalidInput(format!(
                    "unknown kkr.potential_shape = \"{shape}\"; expected \"asa\" or \"muffin_tin\""
                )));
            }
        }
    }
    Ok(None)
}

struct ParsedLattice {
    bravais: Option<BravaisLattice>,
    a_bohr: Option<f64>,
    rows_bohr: [[f64; 3]; 3],
}

fn parse_lattice(
    lattice: &LatticeToml,
    unit: LengthUnitInput,
) -> Result<ParsedLattice, KkrCliError> {
    match (&lattice.vectors, lattice.bravais, lattice.a) {
        (Some(vecs), None, None) => {
            let mut rows = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let v = vecs[i][j];
                    if !v.is_finite() {
                        return Err(KkrCliError::InvalidInput(
                            "lattice.vectors contains non-finite entry".into(),
                        ));
                    }
                    rows[i][j] = unit.to_bohr(v);
                }
            }
            Ok(ParsedLattice {
                bravais: None,
                a_bohr: None,
                rows_bohr: rows,
            })
        }
        (None, Some(bravais), Some(a)) => {
            if !a.is_finite() || a <= 0.0 {
                return Err(KkrCliError::InvalidInput(format!(
                    "lattice.a must be finite and > 0, got {a}"
                )));
            }
            let a_bohr = unit.to_bohr(a);
            Ok(ParsedLattice {
                bravais: Some(bravais),
                a_bohr: Some(a_bohr),
                rows_bohr: bravais.primitive_rows_bohr(a_bohr),
            })
        }
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => Err(KkrCliError::InvalidInput(
            "[lattice] must specify either `vectors` OR (`bravais` + `a`), not both".into(),
        )),
        (None, Some(_), None) => Err(KkrCliError::InvalidInput(
            "[lattice] with `bravais` requires `a`".into(),
        )),
        (None, None, Some(_)) => Err(KkrCliError::InvalidInput(
            "[lattice] with `a` requires `bravais`".into(),
        )),
        (None, None, None) => Err(KkrCliError::InvalidInput(
            "[lattice] must specify either `vectors` or (`bravais` + `a`)".into(),
        )),
    }
}

fn build_kpoints(
    mesh: &KMeshToml,
    bravais: Option<BravaisLattice>,
    rows_bohr: [[f64; 3]; 3],
) -> Result<Vec<KPoint>, KkrCliError> {
    if mesh.grid.contains(&0) {
        return Err(KkrCliError::InvalidInput(format!(
            "k_mesh.grid entries must all be >= 1, got {:?}",
            mesh.grid
        )));
    }
    if mesh.shift.iter().any(|s| !s.is_finite()) {
        return Err(KkrCliError::InvalidInput(
            "k_mesh.shift contains non-finite value".into(),
        ));
    }

    match mesh.symmetry {
        KMeshSymmetry::Off => monkhorst_pack(mesh.grid, mesh.shift)
            .map_err(|e| KkrCliError::InvalidInput(format!("invalid k_mesh: {e}"))),
        KMeshSymmetry::FccOh => {
            if mesh.grid[0] != mesh.grid[1] || mesh.grid[1] != mesh.grid[2] {
                return Err(KkrCliError::InvalidInput(format!(
                    "k_mesh.symmetry = \"fcc_oh\" requires uniform grid [n, n, n], got {:?}",
                    mesh.grid
                )));
            }
            if mesh.shift.iter().any(|&s| s.abs() > 1e-12) {
                return Err(KkrCliError::InvalidInput(format!(
                    "k_mesh.symmetry = \"fcc_oh\" requires unshifted grid [0, 0, 0], got {:?}",
                    mesh.shift
                )));
            }
            let is_fcc = match bravais {
                Some(BravaisLattice::Fcc) => true,
                Some(_) => false,
                None => is_primitive_fcc_rows(rows_bohr),
            };
            if !is_fcc {
                return Err(KkrCliError::InvalidInput(
                    "k_mesh.symmetry = \"fcc_oh\" requires a primitive cubic fcc lattice ([0,a/2,a/2], [a/2,0,a/2], [a/2,a/2,0])"
                        .into(),
                ));
            }
            Ok(fcc_cubic_ibz_kpoints(mesh.grid[0])?)
        }
    }
}

fn is_primitive_fcc_rows(rows: [[f64; 3]; 3]) -> bool {
    let half = rows[0][1];
    if !half.is_finite() || half <= 0.0 {
        return false;
    }
    let expected = BravaisLattice::Fcc.primitive_rows_bohr(2.0 * half);
    for i in 0..3 {
        for j in 0..3 {
            if (rows[i][j] - expected[i][j]).abs() > LATTICE_MATCH_TOL_BOHR * (1.0 + half.abs()) {
                return false;
            }
        }
    }
    true
}

fn prepare_energy_grid(
    eg: &EnergyGridToml,
    unit: EnergyUnitInput,
) -> Result<PreparedEnergyGrid, KkrCliError> {
    if eg.n_points == 0 {
        return Err(KkrCliError::InvalidInput(
            "energy_grid.n_points must be >= 1".into(),
        ));
    }
    if !eg.e_min.is_finite() || !eg.e_max.is_finite() {
        return Err(KkrCliError::InvalidInput(
            "energy_grid e_min and e_max must be finite".into(),
        ));
    }
    if let Some(ef) = eg.e_fermi
        && !ef.is_finite()
    {
        return Err(KkrCliError::InvalidInput(
            "energy_grid.e_fermi must be finite".into(),
        ));
    }
    let e_min_ha = unit.to_ha(eg.e_min);
    let e_max_ha = unit.to_ha(eg.e_max);
    if eg.n_points == 1 {
        if (e_max_ha - e_min_ha).abs() > 1e-12 && e_max_ha < e_min_ha {
            return Err(KkrCliError::InvalidInput(format!(
                "energy_grid.e_max ({}) < e_min ({})",
                eg.e_max, eg.e_min
            )));
        }
        return Ok(PreparedEnergyGrid {
            e_min_ha,
            e_max_ha: e_min_ha,
            n_points: 1,
            e_fermi_ha: eg.e_fermi.map(|v| unit.to_ha(v)),
            energies_ha: vec![e_min_ha],
        });
    }
    if e_max_ha <= e_min_ha {
        return Err(KkrCliError::InvalidInput(format!(
            "energy_grid requires e_max > e_min when n_points > 1, got [{}, {}]",
            eg.e_min, eg.e_max
        )));
    }
    let step = (e_max_ha - e_min_ha) / (eg.n_points - 1) as f64;
    let energies_ha: Vec<f64> = (0..eg.n_points)
        .map(|i| {
            if i + 1 == eg.n_points {
                e_max_ha
            } else {
                e_min_ha + (i as f64) * step
            }
        })
        .collect();
    Ok(PreparedEnergyGrid {
        e_min_ha,
        e_max_ha,
        n_points: eg.n_points,
        e_fermi_ha: eg.e_fermi.map(|v| unit.to_ha(v)),
        energies_ha,
    })
}

fn validate_cpa_section(section: &CpaSectionToml) -> Result<Option<CpaConfig>, KkrCliError> {
    if section.max_iterations == 0 {
        return Err(KkrCliError::InvalidInput(
            "cpa.max_iterations must be >= 1".into(),
        ));
    }
    if !section.tolerance.is_finite() || section.tolerance <= 0.0 {
        return Err(KkrCliError::InvalidInput(format!(
            "cpa.tolerance must be finite and > 0, got {}",
            section.tolerance
        )));
    }
    if !section.mixing_alpha.is_finite()
        || section.mixing_alpha <= 0.0
        || section.mixing_alpha > 1.0
    {
        return Err(KkrCliError::InvalidInput(format!(
            "cpa.mixing_alpha must be finite in (0, 1], got {}",
            section.mixing_alpha
        )));
    }
    Ok(Some(CpaConfig {
        max_iterations: section.max_iterations,
        tolerance: section.tolerance,
        mixing_alpha: section.mixing_alpha,
        check_causality: section.enforce_causality,
    }))
}

fn prepare_scf_config(
    section: &ScfSectionToml,
    energy_unit: EnergyUnitInput,
    base_dir: &Path,
    output_dir: &Path,
) -> Result<PreparedScfConfig, KkrCliError> {
    let tolerances = KkrScfTolerances {
        max_iterations: section.max_iterations,
        energy_tol_ha: energy_unit.to_ha(section.energy_tol),
        charge_tol: section.charge_tol,
        potential_rms_tol_ha: energy_unit.to_ha(section.potential_rms_tol),
        cpa_tol: section.cpa_tol,
    };
    tolerances.validate()?;

    let mixing = section.mixing.to_contract();
    mixing.validate()?;

    let contour = KkrContourConfig {
        e_bot_ha: energy_unit.to_ha(section.contour_e_bot),
        n_points: section.contour_points,
        min_imag_ha: energy_unit.to_ha(section.contour_min_imag),
    };
    contour.validate()?;

    if section.contour_workers == 0 {
        return Err(KkrCliError::InvalidInput(
            "scf.contour_workers must be >= 1, got 0".into(),
        ));
    }

    let wants_resume = section.resume || section.resume_checkpoint.is_some();
    if wants_resume && section.continuation_checkpoint.is_some() {
        return Err(KkrCliError::InvalidInput(
            "cannot specify both scf.resume/scf.resume_checkpoint and scf.continuation_checkpoint simultaneously"
                .into(),
        ));
    }
    if section.resume_checkpoint.is_some() && section.checkpoint_file.is_some() {
        return Err(KkrCliError::InvalidInput(
            "cannot specify both scf.checkpoint_file and scf.resume_checkpoint; use scf.checkpoint_file with resume = true or scf.resume_checkpoint alone"
                .into(),
        ));
    }

    let checkpoint_file = if let Some(ref rc) = section.resume_checkpoint {
        if rc.as_os_str().is_empty() {
            return Err(KkrCliError::InvalidInput(
                "scf.resume_checkpoint must be non-empty".into(),
            ));
        }
        Some(resolve_relative(base_dir, rc))
    } else {
        if section.resume && section.checkpoint_file.is_none() {
            return Err(KkrCliError::InvalidInput(
                "scf.resume = true requires scf.checkpoint_file".into(),
            ));
        }
        section
            .checkpoint_file
            .as_ref()
            .map(|p| resolve_relative(output_dir, p))
    };

    let continuation_checkpoint = match &section.continuation_checkpoint {
        Some(p) if p.as_os_str().is_empty() => {
            return Err(KkrCliError::InvalidInput(
                "scf.continuation_checkpoint must be non-empty".into(),
            ));
        }
        Some(p) => Some(resolve_relative(base_dir, p)),
        None => None,
    };

    let damping_retry = KkrDampingRetryConfig {
        max_retries_per_step: section.max_damping_retries,
        damping_factor: section.damping_retry_factor,
        min_mixing_beta: section.min_mixing_beta,
    };
    damping_retry.validate()?;

    let mut anomaly_config = KkrScfAnomalyConfig::default();
    if let Some(limit) = section.max_e_fermi_step_ha {
        if !limit.is_finite() || limit <= 0.0 {
            return Err(KkrCliError::InvalidInput(format!(
                "scf.max_e_fermi_step_ha must be finite and > 0, got {limit}"
            )));
        }
        anomaly_config.max_e_fermi_step_ha = Some(limit);
    }
    if let Some(min_val) = section.min_species_valence_electrons {
        if !min_val.is_finite() || min_val < 0.0 {
            return Err(KkrCliError::InvalidInput(format!(
                "scf.min_species_valence_electrons must be finite and >= 0, got {min_val}"
            )));
        }
        anomaly_config.min_species_valence_electrons = min_val;
    }
    if let Some(max_jump) = section.max_species_valence_jump {
        if !max_jump.is_finite() || max_jump <= 0.0 {
            return Err(KkrCliError::InvalidInput(format!(
                "scf.max_species_valence_jump must be finite and > 0, got {max_jump}"
            )));
        }
        anomaly_config.max_species_valence_jump = Some(max_jump);
    }
    anomaly_config.validate()?;

    Ok(PreparedScfConfig {
        tolerances,
        mixing,
        contour,
        contour_workers: section.contour_workers,
        checkpoint_file,
        resume: wants_resume,
        continuation_checkpoint,
        allow_legacy_continuation_metadata: section.allow_legacy_continuation_metadata,
        cpa_dual_start_check: section.cpa_dual_start_check,
        anomaly_config,
        damping_retry,
    })
}

fn parse_core_density_csv(
    csv: &str,
    expected_r_bohr: &[f64],
    label: &str,
) -> Result<Vec<f64>, KkrCliError> {
    let mut header_seen = false;
    let mut r_vals = Vec::new();
    let mut n_vals = Vec::new();
    for (idx, raw) in csv.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !header_seen {
            let cols: Vec<String> = line
                .split(',')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            let refs: Vec<&str> = cols.iter().map(String::as_str).collect();
            if !matches!(
                refs.as_slice(),
                ["r_bohr", "n_core" | "n_core_bohr_inv3" | "n_core_r"]
            ) {
                return Err(KkrCliError::InvalidInput(format!(
                    "component '{label}' core_density_csv has unsupported header '{line}' on line {}; expected 'r_bohr,n_core'",
                    idx + 1
                )));
            }
            header_seen = true;
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() != 2 {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{label}' core_density_csv line {} must have 2 columns, got {}",
                idx + 1,
                fields.len()
            )));
        }
        let r: f64 = fields[0].parse().map_err(|_| {
            KkrCliError::InvalidInput(format!(
                "component '{label}' core_density_csv invalid r_bohr on line {}",
                idx + 1
            ))
        })?;
        let n: f64 = fields[1].parse().map_err(|_| {
            KkrCliError::InvalidInput(format!(
                "component '{label}' core_density_csv invalid n_core on line {}",
                idx + 1
            ))
        })?;
        if !r.is_finite() || r < 0.0 || !n.is_finite() || n < 0.0 {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{label}' core_density_csv requires finite non-negative r_bohr and n_core on line {}",
                idx + 1
            )));
        }
        r_vals.push(r);
        n_vals.push(n);
    }

    if !header_seen || r_vals.is_empty() {
        return Err(KkrCliError::InvalidInput(format!(
            "component '{label}' core_density_csv contains no data rows"
        )));
    }

    // Align with CommonMuffinTinPotential grids that dropped r = 0 for Z > 0.
    let (r_slice, n_slice) = if r_vals.len() == expected_r_bohr.len() + 1
        && r_vals[0] == 0.0
        && expected_r_bohr.first().is_some_and(|&r0| r0 > 0.0)
    {
        (&r_vals[1..], &n_vals[1..])
    } else {
        (&r_vals[..], &n_vals[..])
    };

    if r_slice.len() != expected_r_bohr.len() {
        return Err(KkrCliError::InvalidInput(format!(
            "component '{label}' core_density_csv radial grid length {} does not match potential radial grid length {}",
            r_slice.len(),
            expected_r_bohr.len()
        )));
    }
    for (i, (&rc, &rp)) in r_slice.iter().zip(expected_r_bohr.iter()).enumerate() {
        if (rc - rp).abs() > R_MT_MATCH_TOL_BOHR * (1.0 + rp.abs()) {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{label}' core_density_csv r_bohr[{i}]={rc} does not match potential r_bohr[{i}]={rp}"
            )));
        }
    }

    Ok(n_slice.to_vec())
}

fn parse_core_shell_label(raw: &str, comp_label: &str) -> Result<DiracCoreStateSpec, KkrCliError> {
    let s = raw.trim().to_ascii_lowercase();
    let bytes = s.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == 0 || idx >= bytes.len() {
        return Err(KkrCliError::InvalidInput(format!(
            "component '{comp_label}' invalid core shell '{raw}': expected format like '1s1/2', '2p1/2', '2p3/2'"
        )));
    }
    let n: usize = s[..idx].parse().map_err(|_| {
        KkrCliError::InvalidInput(format!(
            "component '{comp_label}' invalid principal quantum number in core shell '{raw}'"
        ))
    })?;
    let l: usize = match bytes[idx] as char {
        's' => 0,
        'p' => 1,
        'd' => 2,
        'f' => 3,
        'g' => 4,
        'h' => 5,
        _ => {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{comp_label}' unknown orbital letter in core shell '{raw}'"
            )));
        }
    };
    let rest = &s[idx + 1..];
    let num_str = rest.strip_suffix("/2").ok_or_else(|| {
        KkrCliError::InvalidInput(format!(
            "component '{comp_label}' core shell '{raw}' must specify half-integer j as '<2j>/2' (e.g. '1s1/2', '2p3/2')"
        ))
    })?;
    let two_j: usize = num_str.parse().map_err(|_| {
        KkrCliError::InvalidInput(format!(
            "component '{comp_label}' invalid total angular momentum in core shell '{raw}'"
        ))
    })?;
    let kappa: isize = if two_j == 2 * l + 1 {
        -((l + 1) as isize)
    } else if l > 0 && two_j == 2 * l - 1 {
        l as isize
    } else {
        return Err(KkrCliError::InvalidInput(format!(
            "component '{comp_label}' inconsistent j={two_j}/2 for orbital l={l} in core shell '{raw}'"
        )));
    };
    DiracCoreStateSpec::new(n, kappa).map_err(|e| {
        KkrCliError::InvalidInput(format!(
            "component '{comp_label}' invalid core shell '{raw}': {e}"
        ))
    })
}

fn parse_component_core_shells(
    raw_shells: &[String],
    comp_label: &str,
) -> Result<Vec<DiracCoreStateSpec>, KkrCliError> {
    let mut seen = BTreeSet::new();
    let mut specs = Vec::with_capacity(raw_shells.len());
    for raw in raw_shells {
        let spec = parse_core_shell_label(raw, comp_label)?;
        if !seen.insert((spec.n, spec.kappa)) {
            return Err(KkrCliError::InvalidInput(format!(
                "component '{comp_label}' duplicate core shell '{raw}' (n={}, kappa={})",
                spec.n, spec.kappa
            )));
        }
        specs.push(spec);
    }
    Ok(specs)
}

fn build_week2_physics_options(
    kkr: &KkrSectionToml,
    scf: Option<&ScfSectionToml>,
    post_scf_dos: Option<&PostScfDosSectionToml>,
    raw_components: &[ComponentToml],
    prepared_components: &[PreparedComponent],
) -> Result<KkrWeek2PhysicsOptions, KkrCliError> {
    // 1. Valence relativity + speed_of_light_au
    let val_rel_raw = kkr
        .valence_relativity
        .as_deref()
        .unwrap_or("non_relativistic")
        .trim()
        .to_ascii_lowercase();
    let valence_relativity = match val_rel_raw.as_str() {
        "non_relativistic" => {
            if kkr.speed_of_light_au.is_some() {
                return Err(KkrCliError::InvalidInput(
                    "kkr.speed_of_light_au is only valid when kkr.valence_relativity = \"scalar_relativistic\""
                        .into(),
                ));
            }
            ValenceRelativityMode::NonRelativistic
        }
        "scalar_relativistic" => {
            let c = kkr.speed_of_light_au.unwrap_or(VALENCE_C_LIGHT_AU);
            if !c.is_finite() || c <= 0.0 {
                return Err(KkrCliError::InvalidInput(format!(
                    "kkr.speed_of_light_au must be finite and > 0, got {c}"
                )));
            }
            ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: c,
            }
        }
        "fully_relativistic" => {
            return Err(KkrCliError::Unsupported(
                "kkr.valence_relativity = \"fully_relativistic\" is not supported; use \"non_relativistic\" or \"scalar_relativistic\""
                    .into(),
            ));
        }
        other => {
            return Err(KkrCliError::InvalidInput(format!(
                "unknown kkr.valence_relativity = \"{other}\"; expected \"non_relativistic\" or \"scalar_relativistic\""
            )));
        }
    };

    // 2. Explicit LDA XC functional (NEVER guess VWN5 vs VWN-RPA!)
    let xc_raw = kkr
        .xc_functional
        .as_deref()
        .unwrap_or("lda_pz81")
        .trim()
        .to_ascii_lowercase();
    let xc_functional = match xc_raw.as_str() {
        "lda_pz81" => KkrXcFunctional::LdaPz81,
        "lda_vwn5" => KkrXcFunctional::LdaVwn5,
        "lda_vwn_rpa" => KkrXcFunctional::LdaVwnRpa,
        "vwn" | "lda_vwn" => {
            return Err(KkrCliError::Unsupported(format!(
                "kkr.xc_functional = \"{xc_raw}\" is ambiguous between VWN5 and VWN-RPA; specify \"lda_vwn5\" or \"lda_vwn_rpa\" explicitly"
            )));
        }
        "pbe" | "lda_hl" | "lda_pw" | "gga" => {
            return Err(KkrCliError::Unsupported(format!(
                "kkr.xc_functional = \"{xc_raw}\" is not supported in KKR-ASA; supported values: \"lda_pz81\", \"lda_vwn5\", \"lda_vwn_rpa\""
            )));
        }
        other => {
            return Err(KkrCliError::InvalidInput(format!(
                "unknown kkr.xc_functional = \"{other}\"; expected \"lda_pz81\", \"lda_vwn5\", or \"lda_vwn_rpa\""
            )));
        }
    };

    // 3. Core update mode + core_shells + core_speed_of_light_au
    let core_mode_raw = scf
        .and_then(|s| s.core_mode.as_deref())
        .or_else(|| post_scf_dos.and_then(|p| p.core_mode.as_deref()))
        .unwrap_or("frozen")
        .trim()
        .to_ascii_lowercase();
    let core_c_opt = scf
        .and_then(|s| s.core_speed_of_light_au)
        .or_else(|| post_scf_dos.and_then(|p| p.core_speed_of_light_au));

    let core_update = match core_mode_raw.as_str() {
        "frozen" => {
            if core_c_opt.is_some() {
                return Err(KkrCliError::InvalidInput(
                    "scf.core_speed_of_light_au is only valid when scf.core_mode = \"dirac_live\""
                        .into(),
                ));
            }
            for (raw, prep) in raw_components.iter().zip(prepared_components.iter()) {
                if raw.core_shells.is_some() {
                    return Err(KkrCliError::InvalidInput(format!(
                        "component '{}' specifies core_shells, which is not allowed when core_mode = \"frozen\"",
                        prep.label
                    )));
                }
            }
            KkrCoreUpdateMode::FrozenCore
        }
        "non_relativistic_live" => {
            if core_c_opt.is_some() {
                return Err(KkrCliError::InvalidInput(
                    "scf.core_speed_of_light_au is only valid when scf.core_mode = \"dirac_live\""
                        .into(),
                ));
            }
            let mut component_shells = Vec::with_capacity(prepared_components.len());
            for (raw, prep) in raw_components.iter().zip(prepared_components.iter()) {
                if raw.core_shells.is_none() {
                    return Err(KkrCliError::InvalidInput(format!(
                        "component '{}' must specify core_shells when scf.core_mode = \"non_relativistic_live\"",
                        prep.label
                    )));
                }
                component_shells.push(prep.core_shells.clone());
            }
            KkrCoreUpdateMode::LiveCore {
                solver: DiracCoreSolverConfig::non_relativistic(),
                component_shells,
            }
        }
        "dirac_live" => {
            let c = core_c_opt.unwrap_or(CORE_C_LIGHT_AU);
            if !c.is_finite() || c <= 0.0 {
                return Err(KkrCliError::InvalidInput(format!(
                    "scf.core_speed_of_light_au must be finite and > 0, got {c}"
                )));
            }
            let mut component_shells = Vec::with_capacity(prepared_components.len());
            for (raw, prep) in raw_components.iter().zip(prepared_components.iter()) {
                if raw.core_shells.is_none() {
                    return Err(KkrCliError::InvalidInput(format!(
                        "component '{}' must specify core_shells when scf.core_mode = \"dirac_live\"",
                        prep.label
                    )));
                }
                component_shells.push(prep.core_shells.clone());
            }
            KkrCoreUpdateMode::LiveCore {
                solver: DiracCoreSolverConfig::fully_relativistic_with_c(c),
                component_shells,
            }
        }
        other => {
            return Err(KkrCliError::InvalidInput(format!(
                "unknown scf.core_mode = \"{other}\"; expected \"frozen\", \"non_relativistic_live\", or \"dirac_live\""
            )));
        }
    };

    // 4. [scf.electrostatics] / [post_scf_dos.electrostatics] (NEVER guess/default beta_scr or alpha_onsite!)
    let electrostatics = match scf
        .and_then(|s| s.electrostatics.as_ref())
        .or_else(|| post_scf_dos.and_then(|p| p.electrostatics.as_ref()))
    {
        None => CpaElectrostaticsModel::None,
        Some(el) => match el.model.trim().to_ascii_lowercase().as_str() {
            "none" => {
                if el.beta_scr.is_some() || el.alpha_onsite.is_some() {
                    return Err(KkrCliError::InvalidInput(
                        "scf.electrostatics beta_scr/alpha_onsite are not allowed when model = \"none\""
                            .into(),
                    ));
                }
                CpaElectrostaticsModel::None
            }
            "screened_impurity_asa" => {
                let beta_scr = el.beta_scr.ok_or_else(|| {
                    KkrCliError::InvalidInput(
                        "scf.electrostatics.beta_scr is required when model = \"screened_impurity_asa\" (refusing to guess default beta_scr)"
                            .into(),
                    )
                })?;
                if el.alpha_onsite.is_some() {
                    return Err(KkrCliError::InvalidInput(
                        "scf.electrostatics.alpha_onsite is only valid when model = \"screened_impurity_with_onsite\""
                            .into(),
                    ));
                }
                CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr }
            }
            "screened_impurity_with_onsite" => {
                let beta_scr = el.beta_scr.ok_or_else(|| {
                    KkrCliError::InvalidInput(
                        "scf.electrostatics.beta_scr is required when model = \"screened_impurity_with_onsite\""
                            .into(),
                    )
                })?;
                let alpha_onsite = el.alpha_onsite.ok_or_else(|| {
                    KkrCliError::InvalidInput(
                        "scf.electrostatics.alpha_onsite is required when model = \"screened_impurity_with_onsite\""
                            .into(),
                    )
                })?;
                CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
                    beta_scr,
                    alpha_onsite,
                }
            }
            other => {
                return Err(KkrCliError::Unsupported(format!(
                    "unknown scf.electrostatics.model = \"{other}\"; expected \"none\", \"screened_impurity_asa\", or \"screened_impurity_with_onsite\""
                )));
            }
        },
    };

    let options = KkrWeek2PhysicsOptions {
        valence_relativity,
        xc_functional,
        core_update,
        electrostatics,
        neutrality_tol: DEFAULT_NEUTRALITY_TOL,
    };

    let z_atoms: Vec<f64> = prepared_components
        .iter()
        .map(|c| {
            c.atomic_number
                .or_else(|| c.common.as_ref().map(|p| p.z_atom()))
                .unwrap_or(0.0)
        })
        .collect();
    let core_electrons: Vec<f64> = prepared_components
        .iter()
        .map(|c| c.core_electrons.unwrap_or(0.0))
        .collect();
    options.validate(&z_atoms, &core_electrons)?;

    Ok(options)
}

fn resolve_relative(base_dir: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    }
}
