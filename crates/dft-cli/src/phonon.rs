//! Standalone CLI driver for native phonons:
//! - Default (`method = "finite_difference"`, Phase 1B / #210): central
//!   finite-difference phonons via `dft_engine::phonon::run_fd_phonons` on
//!   BAANDI's NC pure-PW reference SCF and analytic force path.
//! - Opt-in (`method = "dfpt"`, Phase 1 / #228): native DFPT linear-response
//!   phonons via `dft_engine::dfpt::run_dfpt_phonons` directly on the primitive
//!   cell for NC pure-PW LDA insulators (`symmetry = "off"`).
//!
//! Writes deterministic JSON and CSV outputs (`results.json`,
//! `force_constants.json` or `dynamical_matrices.json`, `phonon_gamma.csv`,
//! `phonon_bands.csv`) while preserving all negative eigenvalues (`omega^2 < 0`)
//! verbatim as imaginary modes (negative signed frequencies +
//! `is_imaginary = true`) and always reporting raw diagnostics before any ASR
//! projection. For `method = "finite_difference"`, opt-in timing runs
//! (`execute_with_timings` / `baandi phonon --timings`) additionally emit an
//! advisory `phonon_timings.json` via atomic exclusive creation strictly after
//! all primary outputs succeed, refusing any pre-existing destination path
//! without truncating or overwriting it.

use crate::{
    config::{Config, SymmetryMode},
    driver_select::{Driver, Selection, Source},
    run::{RunError, engine_error, options_for, reference_profile, sha256},
};
use dft_engine::{
    Functional, Pw92Prefactor, SpeciesPotential, StandardProfile,
    dfpt::{
        DfptPhononResult, DfptSettings, QPointDfptResult, dynmat::mass_weight_dynamical_matrix,
        is_time_reversal_symmetric, run_dfpt_phonons, validate_dfpt_scope,
    },
    ionic::{EvaluationTimings, NcPurePwConfig, NcPurePwEvaluator},
    phonon::{
        AsrMode, DEFAULT_ASR_MAX_ITERATIONS, DEFAULT_ASR_TOLERANCE_HA_BOHR2,
        DEFAULT_DISPLACEMENT_BOHR, PhononModeSet, PhononResult, PhononSettings, PhononTimingReport,
        apply_asr_detailed,
        build_dynamical_matrix, diagonalize_dynamical_matrix, is_gamma_modulo_reciprocal,
        run_fd_phonons, run_fd_phonons_with_timings, symmetrize_force_constants,
    },
    refscf::profile::Profile,
};
use dft_geometry::{
    Atom, Cell,
    kpath::{PathLabel, Vertex, generate as generate_qpath},
};
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::Complex64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const TIMINGS_SIDECAR_NAME: &str = "phonon_timings.json";
static NEXT_SIDECAR_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Phonon calculation method selector for `[phonon]`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PhononMethod {
    /// Central finite-displacement phonons on the supercell (default; #210).
    #[default]
    FiniteDifference,
    /// Native DFPT linear-response phonons on the primitive cell (opt-in; #228).
    Dfpt,
}

/// Acoustic sum rule selector for `[phonon]` TOML configuration.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AsrConfig {
    /// Disable acoustic sum rule enforcement.
    None,
    /// Single symmetric row/column double-centering projection (default).
    #[default]
    Simple,
    /// Alternating symmetrization + translational projection until residual < tolerance.
    Iterative,
}

/// High-symmetry vertex specification for `phonon.q_path`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct QPathVertexConfig {
    pub label: String,
    pub fractional: [f64; 3],
    #[serde(default)]
    pub break_before: bool,
}

/// TOML `[phonon]` configuration table for native phonons (`finite_difference`
/// default, or opt-in `dfpt`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PhononConfig {
    /// Phonon method (`finite_difference` default #210 FD, or opt-in `dfpt` #228).
    pub method: PhononMethod,
    /// Cartesian finite-difference displacement amplitude in Bohr (default `0.01`).
    pub displacement_bohr: f64,
    /// Supercell replication factors `[N1, N2, N3]` along primitive lattice vectors (`>= 1`).
    ///
    /// For `method = "finite_difference"`, `[basis] kgrid` / `kpoints` are interpreted in
    /// the **supercell reciprocal basis** (`supercell_reciprocal`, `B_sc = 2 pi A_sc^-T`)
    /// for every supercell SCF evaluation; `[1, 1, 1]` supports only Gamma modulo integer
    /// reciprocal vectors (`q in Z^3`).
    /// For `method = "dfpt"`, `supercell` must be `[1, 1, 1]` because DFPT solves
    /// arbitrary wavevectors directly on the primitive cell.
    pub supercell: [usize; 3],
    /// Acoustic sum rule enforcement mode (`none`, `simple`, or `iterative`).
    pub asr: AsrConfig,
    /// Maximum iterations when `asr = "iterative"` (default `200`).
    pub asr_max_iterations: usize,
    /// Residual tolerance in `Ha / Bohr^2` when `asr = "iterative"` (default `1e-12`).
    pub asr_tolerance: f64,
    /// Symmetrize force constants `0.5 * (Phi + Phi^T)` before dynamical-matrix assembly.
    /// Raw asymmetry is always recorded before symmetrization.
    pub symmetrize_force_constants: bool,
    /// Explicit fractional wavevectors in the primitive reciprocal lattice.
    /// Ignored when `q_path` or `q_grid` is provided.
    pub q_points: Vec<[f64; 3]>,
    /// Optional uniform Gamma-centered primitive fractional `q`-mesh `[nq1, nq2, nq3]`
    /// (each `>= 1`; DFPT only, mutually exclusive with `q_path`).
    pub q_grid: Option<[usize; 3]>,
    /// Optional piecewise high-symmetry reciprocal path in primitive fractional coordinates.
    pub q_path: Option<Vec<QPathVertexConfig>>,
    /// Number of subdivisions per connected segment when `q_path` is provided (default `20`).
    pub q_path_intervals: usize,
    /// Optional maximum reciprocal spacing in `Bohr^-1` when `q_path` is provided.
    pub q_path_spacing: Option<f64>,
    /// Reuse the equilibrium `IonicSeed` for every `+-delta` displacement without
    /// cross-contaminating displacements (default `true`).
    pub warm_start: bool,
    /// Evaluate equilibrium forces/energy at `delta = 0` before displacements (default `true`).
    pub evaluate_equilibrium: bool,
    /// Explicit per-species atomic mass overrides in unified atomic mass units (`u` / amu).
    pub mass_overrides_amu: BTreeMap<String, f64>,
    /// Optional DFPT Sternheimer preconditioned CG projected-residual tolerance in Hartree
    /// (DFPT only; defaults to `DfptSettings::default().sternheimer_tolerance_ha`).
    pub dfpt_sternheimer_tol: Option<f64>,
    /// Optional DFPT self-consistent induced-potential tolerance in Hartree
    /// (DFPT only; defaults to `DfptSettings::default().scf_tolerance`).
    pub dfpt_scf_tol: Option<f64>,
    /// Optional maximum self-consistent DFPT iterations per `(q, kappa, alpha)` mode
    /// (DFPT only; defaults to `DfptSettings::default().max_iterations`).
    pub dfpt_max_iterations: Option<usize>,
    /// Optional DFPT Anderson/Broyden mixing damping parameter `beta in (0, 1]`
    /// (DFPT only; defaults to `DfptSettings::default().mixing_beta`).
    pub dfpt_mixing_beta: Option<f64>,
    /// Optional maximum preconditioned CG iterations per DFPT Sternheimer solve
    /// (DFPT only; defaults to `DfptSettings::default().sternheimer_max_iterations`).
    pub dfpt_max_cg_iterations: Option<usize>,
}

impl Default for PhononConfig {
    fn default() -> Self {
        Self {
            method: PhononMethod::FiniteDifference,
            displacement_bohr: DEFAULT_DISPLACEMENT_BOHR,
            supercell: [1, 1, 1],
            asr: AsrConfig::Simple,
            asr_max_iterations: DEFAULT_ASR_MAX_ITERATIONS,
            asr_tolerance: DEFAULT_ASR_TOLERANCE_HA_BOHR2,
            symmetrize_force_constants: true,
            q_points: vec![[0.0; 3]],
            q_grid: None,
            q_path: None,
            q_path_intervals: 20,
            q_path_spacing: None,
            warm_start: true,
            evaluate_equilibrium: true,
            mass_overrides_amu: BTreeMap::new(),
            dfpt_sternheimer_tol: None,
            dfpt_scf_tol: None,
            dfpt_max_iterations: None,
            dfpt_mixing_beta: None,
            dfpt_max_cg_iterations: None,
        }
    }
}

impl PhononConfig {
    fn asr_mode(&self) -> AsrMode {
        match self.asr {
            AsrConfig::None => AsrMode::None,
            AsrConfig::Simple => AsrMode::Simple,
            AsrConfig::Iterative => AsrMode::Iterative {
                max_iterations: self.asr_max_iterations,
                tolerance: self.asr_tolerance,
            },
        }
    }

    /// Reject DFPT-only keys fail-closed when `method = "finite_difference"`.
    pub fn reject_dfpt_only_keys(&self) -> Result<(), RunError> {
        let mut bad = Vec::new();
        if self.q_grid.is_some() {
            bad.push("phonon.q_grid");
        }
        if self.dfpt_sternheimer_tol.is_some() {
            bad.push("phonon.dfpt_sternheimer_tol");
        }
        if self.dfpt_scf_tol.is_some() {
            bad.push("phonon.dfpt_scf_tol");
        }
        if self.dfpt_max_iterations.is_some() {
            bad.push("phonon.dfpt_max_iterations");
        }
        if self.dfpt_mixing_beta.is_some() {
            bad.push("phonon.dfpt_mixing_beta");
        }
        if self.dfpt_max_cg_iterations.is_some() {
            bad.push("phonon.dfpt_max_cg_iterations");
        }
        if !bad.is_empty() {
            return Err(error(
                1,
                format!(
                    "phonon (finite_difference): DFPT-only key(s) {} require [phonon] method = \"dfpt\"",
                    bad.join(", ")
                ),
            ));
        }
        Ok(())
    }

    /// Validate `[phonon]` against the parsed [`Config`] and primitive [`Cell`]
    /// for both `baandi validate` and `baandi phonon` / `baandi -i`.
    pub fn validate_config(&self, config: &Config, prim_cell: &Cell) -> Result<(), RunError> {
        match self.method {
            PhononMethod::FiniteDifference => {
                self.reject_dfpt_only_keys()?;
                self.to_engine_settings(prim_cell)?;
                Ok(())
            }
            PhononMethod::Dfpt => {
                validate_dfpt_config_scope(config, self)?;
                let _ = self.to_dfpt_settings(prim_cell, DfptSettings::default().scf_profile)?;
                let k_points = config.basis.unreduced_kpoints().map_err(|e| error(1, e))?;
                if !is_time_reversal_symmetric(&k_points) {
                    return Err(error(
                        1,
                        "phonon (DFPT): k-point mesh must be time-reversal symmetric (for every k, -k mod Z^3 must be present with equal weight)",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Convert TOML settings to validated FD engine [`PhononSettings`], plus
    /// cumulative reciprocal-space path distances (`Bohr^-1`) and optional labels.
    pub fn to_engine_settings(
        &self,
        prim_cell: &Cell,
    ) -> Result<(PhononSettings, Vec<f64>, Vec<PathLabel>), RunError> {
        self.reject_dfpt_only_keys()?;
        let asr = self.asr_mode();

        let (q_points, q_distances, q_labels) = if let Some(vertices_cfg) = &self.q_path {
            let vertices: Vec<Vertex> = vertices_cfg
                .iter()
                .map(|v| Vertex {
                    label: v.label.clone(),
                    fractional: v.fractional,
                    break_before: v.break_before,
                })
                .collect();
            let path = generate_qpath(
                prim_cell,
                &vertices,
                self.q_path_intervals,
                self.q_path_spacing,
            )
            .map_err(|e| error(1, format!("phonon.q_path: {e}")))?;
            (path.fractional, path.distances, path.labels)
        } else {
            let distances = reciprocal_distances(prim_cell, &self.q_points);
            (self.q_points.clone(), distances, Vec::new())
        };

        let settings = PhononSettings {
            displacement_bohr: self.displacement_bohr,
            supercell: self.supercell,
            asr,
            symmetrize_force_constants: self.symmetrize_force_constants,
            q_points,
            warm_start: self.warm_start,
            mass_overrides_amu: self.mass_overrides_amu.clone(),
            evaluate_equilibrium: self.evaluate_equilibrium,
        };
        settings.validate().map_err(|e| error(1, e))?;
        Ok((settings, q_distances, q_labels))
    }

    /// Convert TOML settings to validated DFPT engine [`DfptSettings`], plus
    /// cumulative reciprocal-space distances (`Bohr^-1`) and optional path labels.
    pub fn to_dfpt_settings(
        &self,
        prim_cell: &Cell,
        scf_profile: Profile,
    ) -> Result<(DfptSettings, Vec<f64>, Vec<PathLabel>), RunError> {
        if self.supercell != [1, 1, 1] {
            return Err(error(
                1,
                format!(
                    "phonon (DFPT): supercell = {:?} is not supported; DFPT computes arbitrary q-points directly on the primitive cell (require supercell = [1, 1, 1])",
                    self.supercell
                ),
            ));
        }
        if self.q_grid.is_some() && self.q_path.is_some() {
            return Err(error(
                1,
                "phonon (DFPT): phonon.q_grid and phonon.q_path are mutually exclusive; specify at most one",
            ));
        }

        let (q_points, q_distances, q_labels) = if let Some(grid) = self.q_grid {
            let pts = generate_q_grid(grid)?;
            let distances = reciprocal_distances(prim_cell, &pts);
            (pts, distances, Vec::new())
        } else if let Some(vertices_cfg) = &self.q_path {
            let vertices: Vec<Vertex> = vertices_cfg
                .iter()
                .map(|v| Vertex {
                    label: v.label.clone(),
                    fractional: v.fractional,
                    break_before: v.break_before,
                })
                .collect();
            let path = generate_qpath(
                prim_cell,
                &vertices,
                self.q_path_intervals,
                self.q_path_spacing,
            )
            .map_err(|e| error(1, format!("phonon.q_path: {e}")))?;
            (path.fractional, path.distances, path.labels)
        } else {
            let distances = reciprocal_distances(prim_cell, &self.q_points);
            (self.q_points.clone(), distances, Vec::new())
        };

        let defaults = DfptSettings::default();
        let settings = DfptSettings {
            q_points,
            scf_profile,
            scf_tolerance: self.dfpt_scf_tol.unwrap_or(defaults.scf_tolerance),
            max_iterations: self.dfpt_max_iterations.unwrap_or(defaults.max_iterations),
            sternheimer_tolerance_ha: self
                .dfpt_sternheimer_tol
                .unwrap_or(defaults.sternheimer_tolerance_ha),
            sternheimer_max_iterations: self
                .dfpt_max_cg_iterations
                .unwrap_or(defaults.sternheimer_max_iterations),
            mixing_beta: self.dfpt_mixing_beta.unwrap_or(defaults.mixing_beta),
            asr: self.asr_mode(),
            mass_overrides_amu: self.mass_overrides_amu.clone(),
            ..defaults
        };
        settings.validate().map_err(engine_error)?;
        Ok((settings, q_distances, q_labels))
    }
}

fn generate_q_grid(grid: [usize; 3]) -> Result<Vec<[f64; 3]>, RunError> {
    if grid.contains(&0) {
        return Err(error(
            1,
            "phonon.q_grid: every mesh dimension [nq1, nq2, nq3] must be >= 1",
        ));
    }
    let total = grid[0]
        .checked_mul(grid[1])
        .and_then(|n| n.checked_mul(grid[2]))
        .ok_or_else(|| error(1, "phonon.q_grid: grid size overflow"))?;
    let mut points = Vec::with_capacity(total);
    for i0 in 0..grid[0] {
        for i1 in 0..grid[1] {
            for i2 in 0..grid[2] {
                points.push([
                    i0 as f64 / grid[0] as f64,
                    i1 as f64 / grid[1] as f64,
                    i2 as f64 / grid[2] as f64,
                ]);
            }
        }
    }
    Ok(points)
}

fn validate_dfpt_config_scope(config: &Config, phonon_cfg: &PhononConfig) -> Result<(), RunError> {
    if config.compat.reference() {
        return Err(error(1, crate::config::REFERENCE_SCOPE));
    }
    if phonon_cfg.supercell != [1, 1, 1] {
        return Err(error(
            1,
            format!(
                "phonon (DFPT): supercell = {:?} is not supported; DFPT computes arbitrary q-points directly on the primitive cell (require supercell = [1, 1, 1])",
                phonon_cfg.supercell
            ),
        ));
    }
    if config.symmetry.mode != SymmetryMode::Off {
        return Err(error(
            1,
            "phonon (DFPT): symmetry.mode must be \"off\" in Phase 1 DFPT",
        ));
    }
    if config
        .finite_temperature()
        .map_err(|e| error(1, e))?
        .is_some()
        || config.collinear()
    {
        return Err(error(
            1,
            "phonon (DFPT): finite-temperature smearing and collinear spin are out of Phase 1 DFPT scope; use unpolarized fixed insulating occupations",
        ));
    }
    if !matches!(
        config.xc.functional.engine(),
        Functional::LdaPz | Functional::LdaPw
    ) {
        return Err(error(
            1,
            "phonon (DFPT): only LDA-PZ and LDA-PW exchange-correlation functionals are supported in Phase 1 DFPT (non-LDA functionals such as PBE are out of scope)",
        ));
    }
    if config.xc.prefactor().map_err(|e| error(1, e))? != Pw92Prefactor::Modified {
        return Err(error(
            1,
            "phonon (DFPT): original PW92 prefactor is unsupported in Phase 1 LDA DFPT",
        ));
    }
    if config.dispersion.is_some()
        || config.hubbard.is_some()
        || config.solvation.is_some()
        || config.embedding.is_some()
        || config.mixed_basis.is_some()
        || config.basis.dual_density_grid()
    {
        return Err(error(
            1,
            "phonon (DFPT): dispersion, DFT+U, solvation, embedding, mixed-basis, and dual density grids are out of Phase 1 DFPT scope; use NC pure-PW LDA DFT",
        ));
    }
    if crate::run_config::effective_xc_negative(config, |n| std::env::var_os(n))
        .map_err(|e| error(1, e))?
        == "abs"
    {
        return Err(error(
            1,
            "phonon (DFPT): xc.negative_density = \"abs\" is incompatible with Phase 1 LDA DFPT; use default XC screening",
        ));
    }
    if config.pseudo.local_mesh().map_err(|e| error(1, e))? != dft_engine::LocalMesh::Baandi
        || config.pseudo.radial_even_rule().map_err(|e| error(1, e))?
            != dft_engine::RadialEvenRule::Simpson3_8
    {
        return Err(error(
            1,
            "phonon (DFPT): research pseudopotential conventions (pseudo.local_mesh / pseudo.radial_even_rule) are out of Phase 1 DFPT scope; use default BAANDI NC conventions",
        ));
    }
    Ok(())
}

fn error(code: u8, cause: impl std::fmt::Display) -> RunError {
    RunError {
        code,
        cause: cause.to_string(),
    }
}

fn reciprocal_distances(cell: &Cell, q_points: &[[f64; 3]]) -> Vec<f64> {
    if q_points.is_empty() {
        return Vec::new();
    }
    let b = cell.reciprocal_columns_inverse_bohr();
    let mut distances = Vec::with_capacity(q_points.len());
    distances.push(0.0);
    let mut acc = 0.0;
    for pair in q_points.windows(2) {
        let dq = [
            pair[1][0] - pair[0][0],
            pair[1][1] - pair[0][1],
            pair[1][2] - pair[0][2],
        ];
        let mut norm_sq = 0.0;
        for row in &b {
            let comp = row[0] * dq[0] + row[1] * dq[1] + row[2] * dq[2];
            norm_sq += comp * comp;
        }
        acc += norm_sq.sqrt();
        distances.push(acc);
    }
    distances
}

fn extract_phonon_config(toml_text: &str) -> Result<PhononConfig, RunError> {
    let table: toml::Table =
        toml::from_str(toml_text).map_err(|e| error(1, format!("invalid TOML input: {e}")))?;
    match table.get("phonon") {
        Some(value) => value
            .clone()
            .try_into::<PhononConfig>()
            .map_err(|e| error(1, format!("invalid [phonon] configuration: {e}"))),
        None => Ok(PhononConfig::default()),
    }
}

/// Execute a Phase 1B central finite-difference phonon job from `input` TOML,
/// writing `results.json`, `force_constants.json`, `phonon_gamma.csv`, and
/// `phonon_bands.csv` inside `out`.
pub fn execute(input: &Path, out: &Path) -> Result<(), RunError> {
    let bytes = fs::read(input)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| error(1, e))?;
    let phonon_cfg = extract_phonon_config(text)?;
    execute_loaded(input, out, text, &bytes, &phonon_cfg, false)
}

/// Opt-in wrapper around [`execute`] that additionally writes the supplemental
/// `phonon_timings.json` breakdown to a newly created file strictly after all
/// primary outputs succeed.
///
/// The sidecar is published via atomic exclusive creation (never truncating or
/// overwriting an existing file, symlink, directory, input, or primary output).
/// Any path collision or write failure on `phonon_timings.json` emits a warning
/// on stderr and the progress stream, preserves both the primary outputs and
/// any pre-existing path untouched, and still returns `Ok(())`.
///
/// **Compatibility tradeoff:** Unlike the four primary outputs (which preserve
/// the existing Phase 1B in-place overwrite flow), re-running
/// `baandi phonon --timings` into an output directory that already contains
/// `phonon_timings.json` will refuse to overwrite the sidecar and warn instead.
/// Use a fresh `--output-dir` (or remove the previous sidecar explicitly) to
/// capture a new timing report.
pub fn execute_with_timings(input: &Path, out: &Path) -> Result<(), RunError> {
    let bytes = fs::read(input)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| error(1, e))?;
    let phonon_cfg = extract_phonon_config(text)?;
    execute_loaded(input, out, text, &bytes, &phonon_cfg, true)
}

/// Execute a Phase 1B central finite-difference phonon job with an explicit
/// [`PhononConfig`] (for callers that already deserialized `[phonon]`).
pub fn execute_with(input: &Path, out: &Path, phonon_cfg: &PhononConfig) -> Result<(), RunError> {
    let bytes = fs::read(input)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| error(1, e))?;
    execute_loaded(input, out, text, &bytes, phonon_cfg, false)
}

fn execute_loaded(
    input: &Path,
    out: &Path,
    text: &str,
    bytes: &[u8],
    phonon_cfg: &PhononConfig,
    write_timings: bool,
) -> Result<(), RunError> {
    let config = Config::parse_at(text, input).map_err(|e| error(1, e))?;
    match phonon_cfg.method {
        PhononMethod::FiniteDifference => {
            execute_fd(input, out, bytes, &config, phonon_cfg, write_timings)
        }
        PhononMethod::Dfpt => {
            if write_timings {
                return Err(error(
                    1,
                    "phonon (DFPT): --timings sidecar (phonon_timings.json) is supported only for method = \"finite_difference\" (#217); omit --timings for method = \"dfpt\"",
                ));
            }
            execute_dfpt(input, out, bytes, &config, phonon_cfg)
        }
    }
}

fn execute_fd(
    input: &Path,
    out: &Path,
    bytes: &[u8],
    config: &Config,
    phonon_cfg: &PhononConfig,
    write_timings: bool,
) -> Result<(), RunError> {
    phonon_cfg.reject_dfpt_only_keys()?;
    if config.compat.reference() {
        return Err(error(1, crate::config::REFERENCE_SCOPE));
    }
    if config.symmetry.mode != SymmetryMode::Off {
        return Err(error(
            1,
            "phonon (Phase 1B): symmetry.mode must be \"off\" for central finite-difference phonons",
        ));
    }
    if config
        .finite_temperature()
        .map_err(|e| error(1, e))?
        .is_some()
        || config.collinear()
    {
        return Err(error(
            1,
            "phonon (Phase 1B): requires unpolarized fixed occupations (insulators/molecules)",
        ));
    }
    if config.dispersion.is_some()
        || config.hubbard.is_some()
        || config.solvation.is_some()
        || config.embedding.is_some()
        || config.mixed_basis.is_some()
        || config.basis.dual_density_grid()
    {
        return Err(error(
            1,
            "phonon (Phase 1B): dispersion, DFT+U, solvation, embedding, mixed-basis, and dual density grids are out of Phase 1B scope; use NC pure-PW DFT",
        ));
    }
    if crate::run_config::effective_xc_negative(config, |n| std::env::var_os(n))
        .map_err(|e| error(1, e))?
        == "abs"
    {
        return Err(error(
            1,
            "phonon (Phase 1B): xc.negative_density = \"abs\" is incompatible with verified central finite-difference forces; use default XC screening",
        ));
    }
    if config.pseudo.local_mesh().map_err(|e| error(1, e))? != dft_engine::LocalMesh::Baandi
        || config.pseudo.radial_even_rule().map_err(|e| error(1, e))?
            != dft_engine::RadialEvenRule::Simpson3_8
    {
        return Err(error(
            1,
            "phonon (Phase 1B): research pseudopotential conventions (pseudo.local_mesh / pseudo.radial_even_rule) are out of Phase 1B scope; use default BAANDI NC conventions",
        ));
    }

    let prim_cell = config.cell().map_err(|e| error(1, e))?;
    let prim_atoms: Vec<Atom> = config
        .system
        .atoms
        .iter()
        .map(|a| Atom::new(&a.species, a.fractional))
        .collect();
    let (settings, q_distances, q_labels) = phonon_cfg.to_engine_settings(&prim_cell)?;

    let mut potentials = Vec::new();
    let mut pp_hashes = serde_json::Map::new();
    let mut inputs: Vec<PathBuf> = vec![fs::canonicalize(input)?];
    for (label, rel_path) in &config.pseudopotentials {
        let pp_path = input.parent().unwrap_or(Path::new(".")).join(rel_path);
        let pp_bytes = fs::read(&pp_path)?;
        let digest = sha256(&pp_bytes);
        pp_hashes.insert(label.clone(), json!(digest));
        inputs.push(fs::canonicalize(&pp_path)?);
        let pp = crate::config::preflight::scf_upf(
            std::str::from_utf8(&pp_bytes).map_err(|e| error(2, e))?,
        )
        .map_err(|e| error(2, e))?;
        if pp.class() != dft_upf::PseudopotentialClass::NormConserving {
            return Err(error(
                1,
                "phonon (Phase 1B): USPP/PAW pseudopotentials are out of Phase 1B scope; use norm-conserving pseudopotentials",
            ));
        }
        potentials.push((label.clone(), pp));
    }

    let species: Vec<SpeciesPotential<'_>> = potentials
        .iter()
        .map(|(label, potential)| SpeciesPotential { label, potential })
        .collect();

    let selection = Selection {
        driver: Driver::Reference,
        reason: None,
        source: Source::Default,
    };
    let options = options_for(config, selection)?;
    if options.verification != dft_engine::model::Verification::FixedPoint {
        return Err(error(
            1,
            "phonon (Phase 1B): fixed-point SCF verification is required for central finite-difference forces; remove scf.verify = \"off\"",
        ));
    }
    let profile = reference_profile(config)?;
    let k_points = config.resolved_points().map_err(|e| error(1, e))?;

    let mut evaluator = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options,
            profile,
            k_points: k_points.clone(),
            save_ionic_seed: settings.warm_start,
        },
    )
    .map_err(engine_error)?;

    let (result, timing_report) = if write_timings {
        let run = run_fd_phonons_with_timings(
            &mut evaluator,
            &prim_cell,
            &prim_atoms,
            &species,
            &settings,
        )
        .map_err(engine_error)?;
        (run.result, Some(run.timings))
    } else {
        let result = run_fd_phonons(&mut evaluator, &prim_cell, &prim_atoms, &species, &settings)
            .map_err(engine_error)?;
        (result, None)
    };

    fs::create_dir_all(out)?;
    protect_outputs(
        out,
        &inputs,
        &[
            "results.json",
            "force_constants.json",
            "phonon_gamma.csv",
            "phonon_bands.csv",
        ],
    )?;

    let gamma_modes = resolve_gamma_modes(&result).map_err(engine_error)?;
    let input_sha256 = sha256(bytes);

    let results_json = build_results_json(
        config,
        &result,
        &gamma_modes,
        &q_distances,
        &q_labels,
        k_points.len(),
        &input_sha256,
        pp_hashes,
    );
    let force_constants_json = build_force_constants_json(&result);
    let gamma_csv = format_gamma_csv(&gamma_modes.0, &gamma_modes.1);
    let bands_csv = format_bands_csv(&result, &q_distances);

    write_json(&out.join("results.json"), &results_json)?;
    write_json(&out.join("force_constants.json"), &force_constants_json)?;
    fs::write(out.join("phonon_gamma.csv"), gamma_csv)?;
    fs::write(out.join("phonon_bands.csv"), bands_csv)?;

    if let Some(report) = timing_report.as_ref() {
        write_supplemental_timings(out, &inputs, report);
    }
    Ok(())
}

/// Write the opt-in supplemental `phonon_timings.json` strictly after all
/// primary phonon outputs succeed, creating a brand-new destination only.
/// Any input-path collision, pre-existing destination path, or write failure
/// warns and leaves both the primary outputs and any existing path untouched.
fn write_supplemental_timings(out: &Path, inputs: &[PathBuf], report: &PhononTimingReport) {
    let warn = |msg: &str| {
        crate::progress::warning("phonon", msg);
        eprintln!("warning: {msg}");
    };
    if let Err(err) = protect_outputs(out, inputs, &[TIMINGS_SIDECAR_NAME]) {
        warn(&format!(
            "skipping supplemental {TIMINGS_SIDECAR_NAME}: {}",
            err.cause
        ));
        return;
    }
    let timings_json = build_timings_json(report);
    let dest = out.join(TIMINGS_SIDECAR_NAME);
    match write_json_exclusive_new(&dest, &timings_json) {
        Ok(()) => {}
        Err(ExclusiveWriteError::AlreadyExists(path)) => {
            warn(&format!(
                "skipping supplemental {TIMINGS_SIDECAR_NAME}: path collision: destination {} already exists; existing path left unchanged",
                path.display()
            ));
        }
        Err(ExclusiveWriteError::Serialize(err)) => {
            warn(&format!(
                "failed to serialize supplemental {TIMINGS_SIDECAR_NAME}: {err}"
            ));
        }
        Err(ExclusiveWriteError::Io(err)) => {
            warn(&format!(
                "failed to write supplemental {TIMINGS_SIDECAR_NAME}: {err}"
            ));
        }
    }
}

#[derive(Debug)]
enum ExclusiveWriteError {
    AlreadyExists(PathBuf),
    Serialize(serde_json::Error),
    Io(io::Error),
}

/// Serialize `value` and publish it exclusively to a newly created `dest` path.
///
/// Prefers staging into a private sibling temp file (`create_new`) followed by
/// atomic exclusive `hard_link` publication and temp cleanup so `dest` never
/// appears half-written and no pre-existing file, symlink, directory, or hard
/// link at `dest` is ever truncated or overwritten. Falls back to direct
/// kernel-atomic `OpenOptions::create_new(true)` only when the filesystem
/// disallows hard links.
fn write_json_exclusive_new(dest: &Path, value: &Value) -> Result<(), ExclusiveWriteError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(ExclusiveWriteError::Serialize)?;
    write_bytes_exclusive_new(dest, &bytes)
}

fn write_bytes_exclusive_new(dest: &Path, bytes: &[u8]) -> Result<(), ExclusiveWriteError> {
    // Fast-path collision check without following symlinks (detects regular
    // files, directories, symlinks including dangling symlinks, and hard links
    // before touching the directory with any staging file).
    match fs::symlink_metadata(dest) {
        Ok(_) => return Err(ExclusiveWriteError::AlreadyExists(dest.to_path_buf())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(ExclusiveWriteError::Io(err)),
    }

    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();
    let mut tmp_path = None;
    let mut tmp_file = None;
    for _ in 0..64 {
        let seq = NEXT_SIDECAR_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{TIMINGS_SIDECAR_NAME}.tmp.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                tmp_path = Some(candidate);
                tmp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(ExclusiveWriteError::Io(err)),
        }
    }
    let (tmp_path, mut tmp_file) = match (tmp_path, tmp_file) {
        (Some(path), Some(file)) => (path, file),
        _ => {
            return Err(ExclusiveWriteError::Io(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "failed to allocate unique staging file for supplemental timings",
            )));
        }
    };

    let stage_result = (|| -> io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()
    })();
    drop(tmp_file);
    if let Err(err) = stage_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(ExclusiveWriteError::Io(err));
    }

    match fs::hard_link(&tmp_path, dest) {
        Ok(()) => {
            let _ = fs::remove_file(&tmp_path);
            if let Ok(dir) = fs::File::open(parent) {
                let _ = dir.sync_all();
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&tmp_path);
            Err(ExclusiveWriteError::AlreadyExists(dest.to_path_buf()))
        }
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
            ) =>
        {
            let _ = fs::remove_file(&tmp_path);
            write_bytes_create_new(dest, bytes)
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(ExclusiveWriteError::Io(err))
        }
    }
}

fn write_bytes_create_new(dest: &Path, bytes: &[u8]) -> Result<(), ExclusiveWriteError> {
    let mut file = match OpenOptions::new().write(true).create_new(true).open(dest) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            return Err(ExclusiveWriteError::AlreadyExists(dest.to_path_buf()));
        }
        Err(err) => return Err(ExclusiveWriteError::Io(err)),
    };
    let write_result = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()
    })();
    drop(file);
    if let Err(err) = write_result {
        let _ = fs::remove_file(dest);
        return Err(ExclusiveWriteError::Io(err));
    }
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(dir) = fs::File::open(parent)
    {
        let _ = dir.sync_all();
    }
    Ok(())
}

fn execute_dfpt(
    input: &Path,
    out: &Path,
    bytes: &[u8],
    config: &Config,
    phonon_cfg: &PhononConfig,
) -> Result<(), RunError> {
    if crate::parallel::size() > 1 {
        return Err(error(
            1,
            "phonon (DFPT): multi-rank MPI (ranks > 1) is out of Phase 1 DFPT scope; run serial single-rank CPU",
        ));
    }

    let prim_cell = config.cell().map_err(|e| error(1, e))?;
    phonon_cfg.validate_config(config, &prim_cell)?;

    let prim_atoms: Vec<Atom> = config
        .system
        .atoms
        .iter()
        .map(|a| Atom::new(&a.species, a.fractional))
        .collect();

    let mut potentials = Vec::new();
    let mut pp_hashes = serde_json::Map::new();
    let mut inputs: Vec<PathBuf> = vec![fs::canonicalize(input)?];
    for (label, rel_path) in &config.pseudopotentials {
        let pp_path = input.parent().unwrap_or(Path::new(".")).join(rel_path);
        let pp_bytes = fs::read(&pp_path)?;
        let digest = sha256(&pp_bytes);
        pp_hashes.insert(label.clone(), json!(digest));
        inputs.push(fs::canonicalize(&pp_path)?);
        let pp = crate::config::preflight::scf_upf(
            std::str::from_utf8(&pp_bytes).map_err(|e| error(2, e))?,
        )
        .map_err(|e| error(2, e))?;
        if pp.class() != dft_upf::PseudopotentialClass::NormConserving {
            return Err(error(
                1,
                "phonon (DFPT): USPP/PAW pseudopotentials are out of Phase 1 DFPT scope; use norm-conserving pseudopotentials",
            ));
        }
        if pp.core_density().is_some() {
            return Err(error(
                1,
                "phonon (DFPT): nonlinear core correction (NLCC) is out of Phase 1 DFPT scope",
            ));
        }
        potentials.push((label.clone(), pp));
    }

    let species: Vec<SpeciesPotential<'_>> = potentials
        .iter()
        .map(|(label, potential)| SpeciesPotential { label, potential })
        .collect();

    let selection = Selection {
        driver: Driver::Reference,
        reason: None,
        source: Source::Default,
    };
    let mut options = options_for(config, selection)?;
    if options.verification != dft_engine::model::Verification::FixedPoint {
        return Err(error(
            1,
            "phonon (DFPT): fixed-point SCF verification is required for DFPT ground states; remove scf.verify = \"off\"",
        ));
    }
    let mut scf_profile = reference_profile(config)?;
    if config
        .scf
        .as_ref()
        .and_then(|s| s.standard_threshold_ha)
        .is_none()
    {
        let dfpt_default_ry = DfptSettings::default().scf_profile.threshold_ry;
        if scf_profile.threshold_ry > dfpt_default_ry {
            scf_profile.threshold_ry = dfpt_default_ry;
            options.standard = Some(StandardProfile {
                threshold_ha: 0.5 * scf_profile.threshold_ry,
            });
        }
    }

    // Use unreduced k-points so uniform Monkhorst-Pack `kgrid` inputs automatically
    // supply the full time-reversal-symmetric mesh required by Phase 1 DFPT, while
    // asymmetric explicit `kpoints` lists are rejected fail-closed below.
    let k_points = config.basis.unreduced_kpoints().map_err(|e| error(1, e))?;
    let (dfpt_settings, q_distances, q_labels) =
        phonon_cfg.to_dfpt_settings(&prim_cell, scf_profile)?;

    validate_dfpt_scope(
        &prim_cell,
        &prim_atoms,
        &species,
        &options,
        &k_points,
        &dfpt_settings.q_points,
    )
    .map_err(engine_error)?;

    let result = run_dfpt_phonons(
        &prim_cell,
        &prim_atoms,
        &species,
        &options,
        &k_points,
        &dfpt_settings,
    )
    .map_err(engine_error)?;

    let gamma_q = result.q_results.iter().find(|qr| qr.is_gamma);
    let mut out_names = vec![
        "results.json",
        "dynamical_matrices.json",
        "phonon_bands.csv",
    ];
    if gamma_q.is_some() {
        out_names.push("phonon_gamma.csv");
    }

    fs::create_dir_all(out)?;
    protect_outputs(out, &inputs, &out_names)?;

    let input_sha256 = sha256(bytes);
    let results_json = build_dfpt_results_json(
        config,
        phonon_cfg,
        &prim_cell,
        &result,
        gamma_q,
        &q_distances,
        &q_labels,
        k_points.len(),
        &input_sha256,
        pp_hashes,
    );
    let dynmat_json = build_dfpt_dynamical_matrices_json(&prim_cell, &result)?;
    let bands_csv = format_dfpt_bands_csv(&result, &q_distances);

    write_json(&out.join("results.json"), &results_json)?;
    write_json(&out.join("dynamical_matrices.json"), &dynmat_json)?;
    fs::write(out.join("phonon_bands.csv"), bands_csv)?;
    if let Some(gq) = gamma_q {
        let gamma_csv = format_gamma_csv(&gq.raw, &gq.asr);
        fs::write(out.join("phonon_gamma.csv"), gamma_csv)?;
    }
    Ok(())
}

fn protect_outputs(dir: &Path, inputs: &[PathBuf], names: &[&str]) -> Result<(), RunError> {
    let dir_canon = fs::canonicalize(dir)?;
    for name in names {
        let candidate = dir_canon.join(name);
        if inputs.iter().any(|p| p == &candidate) {
            return Err(error(
                1,
                format!(
                    "output file {} collides with an input path",
                    candidate.display()
                ),
            ));
        }
    }
    Ok(())
}

fn write_json(path: &Path, value: &Value) -> Result<(), RunError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| error(5, e))?;
    fs::write(path, bytes)?;
    Ok(())
}

fn is_gamma(q: [f64; 3]) -> bool {
    is_gamma_modulo_reciprocal(q)
}

fn q_kind(is_commensurate: bool) -> &'static str {
    if is_commensurate {
        "commensurate"
    } else {
        "wigner_seitz_interpolated"
    }
}

fn asr_status(result: &PhononResult) -> &'static str {
    match result.settings.asr {
        AsrMode::None => "disabled",
        AsrMode::Simple => "applied",
        AsrMode::Iterative { .. } => {
            if result.asr_converged {
                "converged"
            } else {
                "not_converged"
            }
        }
    }
}

fn asr_warning(result: &PhononResult) -> Option<String> {
    match result.settings.asr {
        AsrMode::Iterative {
            max_iterations,
            tolerance,
        } if !result.asr_converged => Some(format!(
            "iterative ASR did not converge within {max_iterations} iterations (residual_after={:.3e} Ha/Bohr^2, asymmetry_after={:.3e} Ha/Bohr^2, tolerance={:.3e} Ha/Bohr^2)",
            result.asr_residual_after_ha_bohr2, result.asr_asymmetry_after_ha_bohr2, tolerance
        )),
        _ => None,
    }
}

fn resolve_gamma_modes(
    result: &PhononResult,
) -> Result<(PhononModeSet, PhononModeSet), dft_engine::model::ScfError> {
    if let Some(q_gamma) = result.q_results.iter().find(|q| is_gamma(q.q_fractional)) {
        return Ok((q_gamma.raw.clone(), q_gamma.asr.clone()));
    }
    let phi_pre_asr = if result.settings.symmetrize_force_constants {
        symmetrize_force_constants(&result.raw_force_constants_ha_bohr2)
    } else {
        result.raw_force_constants_ha_bohr2.clone()
    };
    let d_raw = build_dynamical_matrix(
        &result.supercell_map,
        &phi_pre_asr,
        &result.prim_masses_me,
        [0.0; 3],
    )?;
    let raw = diagonalize_dynamical_matrix(&d_raw)?;
    let d_asr = build_dynamical_matrix(
        &result.supercell_map,
        &result.asr_force_constants_ha_bohr2,
        &result.prim_masses_me,
        [0.0; 3],
    )?;
    let asr = diagonalize_dynamical_matrix(&d_asr)?;
    Ok((raw, asr))
}

fn evaluation_timings_json(t: &EvaluationTimings) -> Value {
    json!({
        "total_s": t.total_s,
        "setup_s": t.setup_s,
        "setup_phases_s": t.setup_phases_s,
        "scf_maps_s": t.scf_maps_s,
        "scf_solve_s": t.scf_solve_s,
        "scf_density_s": t.scf_density_s,
        "scf_potential_s": t.scf_potential_s,
        "scf_mixing_s": t.scf_mixing_s,
        "scf_energy_s": t.scf_energy_s,
        "verification_s": t.verification_s,
        "verification_calls": t.verification_calls,
        "davidson_iterations": t.davidson_iterations,
        "h_columns": t.h_columns,
        "delivery_s": t.delivery_s,
        "prepare_derivatives_s": t.prepare_derivatives_s,
        "forces_s": t.forces_s,
        "force_stages_s": t.force_stages_s,
        "seed_export_s": t.seed_export_s,
        "peak_payload_bytes": t.peak_payload_bytes,
    })
}

fn sum_evaluation_timings<'a>(iter: impl Iterator<Item = &'a EvaluationTimings>) -> Option<Value> {
    let mut count = 0usize;
    let mut sum = EvaluationTimings::default();
    let mut max_payload: Option<usize> = None;
    for t in iter {
        count += 1;
        sum.total_s += t.total_s;
        sum.setup_s += t.setup_s;
        for (k, &v) in &t.setup_phases_s {
            *sum.setup_phases_s.entry(k.clone()).or_insert(0.0) += v;
        }
        sum.scf_maps_s += t.scf_maps_s;
        sum.scf_solve_s += t.scf_solve_s;
        sum.scf_density_s += t.scf_density_s;
        sum.scf_potential_s += t.scf_potential_s;
        sum.scf_mixing_s += t.scf_mixing_s;
        sum.scf_energy_s += t.scf_energy_s;
        sum.verification_s += t.verification_s;
        sum.verification_calls += t.verification_calls;
        sum.davidson_iterations += t.davidson_iterations;
        sum.h_columns += t.h_columns;
        sum.delivery_s += t.delivery_s;
        sum.prepare_derivatives_s += t.prepare_derivatives_s;
        sum.forces_s += t.forces_s;
        for (k, &v) in &t.force_stages_s {
            *sum.force_stages_s.entry(k.clone()).or_insert(0.0) += v;
        }
        sum.seed_export_s += t.seed_export_s;
        if let Some(p) = t.peak_payload_bytes {
            max_payload = Some(max_payload.map_or(p, |cur| cur.max(p)));
        }
    }
    if count == 0 {
        return None;
    }
    sum.peak_payload_bytes = max_payload;
    let mut obj = evaluation_timings_json(&sum);
    if let Some(map) = obj.as_object_mut() {
        map.insert("evaluation_count".to_string(), json!(count));
    }
    Some(obj)
}

fn build_timings_json(report: &PhononTimingReport) -> Value {
    let eq_json = report.equilibrium.as_ref().map(evaluation_timings_json);
    let disp_entries: Vec<Value> = report
        .displacements
        .iter()
        .map(|d| {
            json!({
                "displaced_atom_index": d.displaced_atom_index,
                "axis": d.axis,
                "sign": d.sign,
                "scf_iterations": d.scf_iterations,
                "verified": d.verified,
                "timings": d.timings.as_ref().map(evaluation_timings_json),
            })
        })
        .collect();
    let disp_sum_json = sum_evaluation_timings(
        report
            .displacements
            .iter()
            .filter_map(|d| d.timings.as_ref()),
    );
    let all_sum_json = sum_evaluation_timings(
        report.equilibrium.iter().chain(
            report
                .displacements
                .iter()
                .filter_map(|d| d.timings.as_ref()),
        ),
    );
    json!({
        "schema": "baandi-phonon-timings-1",
        "phonon_engine_s": report.timings.total_s,
        "supercell_setup_s": report.timings.supercell_setup_s,
        "equilibrium_eval_s": report.timings.equilibrium_eval_s,
        "displacements_eval_s": report.timings.displacements_eval_s,
        "force_constants_s": report.timings.force_constants_s,
        "dynamical_and_evd_s": report.timings.dynamical_and_evd_s,
        "equilibrium": eq_json,
        "displacements": disp_entries,
        "displacements_sum": disp_sum_json,
        "all_evaluations_sum": all_sum_json,
    })
}

fn mode_set_json(modes: &PhononModeSet) -> Value {
    let imaginary_count = modes.is_imaginary.iter().filter(|&&b| b).count();
    let eigenvectors: Vec<Vec<[[f64; 2]; 3]>> = modes
        .eigenvectors
        .iter()
        .map(|mode| {
            mode.iter()
                .map(|atom| {
                    [
                        [atom[0].re, atom[0].im],
                        [atom[1].re, atom[1].im],
                        [atom[2].re, atom[2].im],
                    ]
                })
                .collect()
        })
        .collect();
    json!({
        "eigenvalues_au2": modes.eigenvalues_au2,
        "angular_frequencies_au": modes.angular_frequencies_au,
        "frequencies_thz": modes.frequencies_thz,
        "frequencies_cm_inv": modes.frequencies_cm_inv,
        "frequencies_mev": modes.frequencies_mev,
        "is_imaginary": modes.is_imaginary,
        "imaginary_mode_count": imaginary_count,
        "hermiticity_defect": modes.hermiticity_defect,
        "eigenvectors": eigenvectors,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_results_json(
    config: &Config,
    result: &PhononResult,
    gamma_modes: &(PhononModeSet, PhononModeSet),
    q_distances: &[f64],
    q_labels: &[PathLabel],
    scf_k_points_count: usize,
    input_sha256: &str,
    pp_hashes: serde_json::Map<String, Value>,
) -> Value {
    let asr_label = match result.settings.asr {
        AsrMode::None => json!({"mode": "none"}),
        AsrMode::Simple => json!({"mode": "simple"}),
        AsrMode::Iterative {
            max_iterations,
            tolerance,
        } => json!({
            "mode": "iterative",
            "max_iterations": max_iterations,
            "tolerance_ha_bohr2": tolerance,
        }),
    };
    let commensurate_q_count = result
        .q_results
        .iter()
        .filter(|qr| qr.is_commensurate)
        .count();
    let interpolated_q_count = result.q_results.len() - commensurate_q_count;
    let q_results_json: Vec<Value> = result
        .q_results
        .iter()
        .enumerate()
        .map(|(idx, qr)| {
            json!({
                "q_index": idx,
                "q_fractional": qr.q_fractional,
                "q_distance_inv_bohr": q_distances.get(idx).copied().unwrap_or(0.0),
                "is_commensurate": qr.is_commensurate,
                "q_kind": q_kind(qr.is_commensurate),
                "raw": mode_set_json(&qr.raw),
                "asr": mode_set_json(&qr.asr),
            })
        })
        .collect();
    let labels_json: Vec<Value> = q_labels
        .iter()
        .map(|l| {
            json!({
                "label": l.label,
                "q_index": l.index,
                "distance_inv_bohr": l.distance,
            })
        })
        .collect();
    let displacements_json: Vec<Value> = result
        .displacements
        .iter()
        .map(|d| {
            json!({
                "displaced_atom_index": d.displaced_atom_index,
                "axis": d.axis,
                "sign": d.sign,
                "displacement_bohr": d.displacement_bohr,
                "potential_energy_ha": d.potential_energy_ha,
                "max_force_ha_bohr": d.max_force_ha_bohr,
                "scf_iterations": d.scf_iterations,
                "verified": d.verified,
            })
        })
        .collect();

    json!({
        "task": "phonon",
        "method": "central_finite_difference_nc_pure_pw",
        "system": {
            "name": config.system.name,
            "n_prim_atoms": result.supercell_map.n_prim(),
            "n_supercell_atoms": result.supercell_map.n_supercell(),
            "supercell": result.settings.supercell,
            "prim_masses_amu": result.prim_masses_amu,
            "prim_masses_me": result.prim_masses_me,
            "prim_lattice_columns_bohr": result.supercell_map.prim_cell.lattice_columns_bohr(),
            "supercell_lattice_columns_bohr": result.supercell_map.supercell_cell.lattice_columns_bohr(),
        },
        "conventions": {
            "force_constant_units": "Ha/Bohr^2",
            "force_constant_sign": "Phi_{(i,a),(j,b)} = -(F_{j,b}(+delta_{i,a}) - F_{j,b}(-delta_{i,a})) / (2 delta)",
            "eigenvalue_units": "(E_h / hbar)^2",
            "dynamical_matrix_convention": "C-type: exp(i * 2pi * q . R_prim_ws) with Wigner-Seitz multiplicity weights 1/n_ws",
            "imaginary_mode_policy": "negative eigenvalues preserved verbatim as negative signed frequencies with is_imaginary=true; never clamped",
            "electronic_k_mesh_basis": "supercell_reciprocal",
        },
        "settings": {
            "displacement_bohr": result.settings.displacement_bohr,
            "supercell": result.settings.supercell,
            "asr": asr_label,
            "symmetrize_force_constants": result.settings.symmetrize_force_constants,
            "warm_start": result.settings.warm_start,
            "evaluate_equilibrium": result.settings.evaluate_equilibrium,
            "scf_k_points_count": scf_k_points_count,
            "electronic_k_mesh_basis": "supercell_reciprocal",
        },
        "summary": {
            "equilibrium_energy_ha": result.equilibrium_energy_ha,
            "equilibrium_max_force_ha_bohr": result.equilibrium_max_force_ha_bohr,
            "equilibrium_scf_iterations": result.equilibrium_scf_iterations,
            "total_evaluations": result.total_evaluations,
            "commensurate_q_count": commensurate_q_count,
            "interpolated_q_count": interpolated_q_count,
            "asymmetry_max_ha_bohr2": result.asymmetry_max_ha_bohr2,
            "asr_residual_before_ha_bohr2": result.asr_residual_before_ha_bohr2,
            "asr_residual_after_ha_bohr2": result.asr_residual_after_ha_bohr2,
            "asr_asymmetry_after_ha_bohr2": result.asr_asymmetry_after_ha_bohr2,
            "asr_iterations": result.asr_iterations,
            "asr_converged": result.asr_converged,
            "asr_status": asr_status(result),
            "asr_warning": asr_warning(result),
        },
        "gamma": {
            "raw": mode_set_json(&gamma_modes.0),
            "asr": mode_set_json(&gamma_modes.1),
        },
        "q_path_labels": labels_json,
        "q_results": q_results_json,
        "displacements": displacements_json,
        "provenance": {
            "input_sha256": input_sha256,
            "pseudopotentials_sha256": pp_hashes,
        },
    })
}

fn build_force_constants_json(result: &PhononResult) -> Value {
    let atom_map: Vec<Value> = result
        .supercell_map
        .atom_map
        .iter()
        .map(|a| {
            json!({
                "supercell_index": a.supercell_index,
                "prim_index": a.prim_index,
                "cell_shift": a.cell_shift,
                "species": a.species,
                "supercell_fractional": a.supercell_fractional,
            })
        })
        .collect();
    json!({
        "units": "Ha/Bohr^2",
        "supercell": result.settings.supercell,
        "n_prim_atoms": result.supercell_map.n_prim(),
        "n_supercell_atoms": result.supercell_map.n_supercell(),
        "displacement_bohr": result.settings.displacement_bohr,
        "asymmetry_max_ha_bohr2": result.asymmetry_max_ha_bohr2,
        "asr_residual_before_ha_bohr2": result.asr_residual_before_ha_bohr2,
        "asr_residual_after_ha_bohr2": result.asr_residual_after_ha_bohr2,
        "asr_asymmetry_after_ha_bohr2": result.asr_asymmetry_after_ha_bohr2,
        "asr_iterations": result.asr_iterations,
        "asr_converged": result.asr_converged,
        "asr_status": asr_status(result),
        "asr_warning": asr_warning(result),
        "prim_lattice_columns_bohr": result.supercell_map.prim_cell.lattice_columns_bohr(),
        "supercell_lattice_columns_bohr": result.supercell_map.supercell_cell.lattice_columns_bohr(),
        "atom_map": atom_map,
        "raw_force_constants_ha_bohr2": result.raw_force_constants_ha_bohr2,
        "asr_force_constants_ha_bohr2": result.asr_force_constants_ha_bohr2,
    })
}

fn format_gamma_csv(raw: &PhononModeSet, asr: &PhononModeSet) -> String {
    let mut csv = String::from(
        "mode,raw_eigenvalue_au2,raw_freq_thz,raw_freq_cm_inv,raw_freq_mev,raw_is_imaginary,asr_eigenvalue_au2,asr_freq_thz,asr_freq_cm_inv,asr_freq_mev,asr_is_imaginary\n",
    );
    for m in 0..raw.eigenvalues_au2.len() {
        let _ = writeln!(
            csv,
            "{m},{:.16e},{:.12},{:.12},{:.12},{},{:.16e},{:.12},{:.12},{:.12},{}",
            raw.eigenvalues_au2[m],
            raw.frequencies_thz[m],
            raw.frequencies_cm_inv[m],
            raw.frequencies_mev[m],
            raw.is_imaginary[m],
            asr.eigenvalues_au2[m],
            asr.frequencies_thz[m],
            asr.frequencies_cm_inv[m],
            asr.frequencies_mev[m],
            asr.is_imaginary[m],
        );
    }
    csv
}

fn format_bands_csv(result: &PhononResult, q_distances: &[f64]) -> String {
    let mut csv = String::from(
        "q_index,qx,qy,qz,q_distance_inv_bohr,is_commensurate,q_kind,mode,raw_eigenvalue_au2,raw_freq_thz,raw_freq_cm_inv,raw_freq_mev,raw_is_imaginary,asr_eigenvalue_au2,asr_freq_thz,asr_freq_cm_inv,asr_freq_mev,asr_is_imaginary\n",
    );
    for (qi, qr) in result.q_results.iter().enumerate() {
        let dist = q_distances.get(qi).copied().unwrap_or(0.0);
        let q = qr.q_fractional;
        let kind = q_kind(qr.is_commensurate);
        for m in 0..qr.raw.eigenvalues_au2.len() {
            let _ = writeln!(
                csv,
                "{qi},{:.12},{:.12},{:.12},{:.12},{},{kind},{m},{:.16e},{:.12},{:.12},{:.12},{},{:.16e},{:.12},{:.12},{:.12},{}",
                q[0],
                q[1],
                q[2],
                dist,
                qr.is_commensurate,
                qr.raw.eigenvalues_au2[m],
                qr.raw.frequencies_thz[m],
                qr.raw.frequencies_cm_inv[m],
                qr.raw.frequencies_mev[m],
                qr.raw.is_imaginary[m],
                qr.asr.eigenvalues_au2[m],
                qr.asr.frequencies_thz[m],
                qr.asr.frequencies_cm_inv[m],
                qr.asr.frequencies_mev[m],
                qr.asr.is_imaginary[m],
            );
        }
    }
    csv
}

fn asr_mode_json(asr: AsrMode) -> Value {
    match asr {
        AsrMode::None => json!({"mode": "none"}),
        AsrMode::Simple => json!({"mode": "simple"}),
        AsrMode::Iterative {
            max_iterations,
            tolerance,
        } => json!({
            "mode": "iterative",
            "max_iterations": max_iterations,
            "tolerance_ha_bohr2": tolerance,
        }),
    }
}

fn dfpt_asr_status(asr: AsrMode, gamma_q: Option<&QPointDfptResult>) -> &'static str {
    let Some(gq) = gamma_q else {
        return "not_applicable";
    };
    match asr {
        AsrMode::None => "disabled",
        AsrMode::Simple => "applied",
        AsrMode::Iterative { .. } => {
            if gq.asr_converged {
                "converged"
            } else {
                "not_converged"
            }
        }
    }
}

fn dfpt_asr_warning(asr: AsrMode, gamma_q: Option<&QPointDfptResult>) -> Option<String> {
    let gq = gamma_q?;
    match asr {
        AsrMode::Iterative {
            max_iterations,
            tolerance,
        } if !gq.asr_converged => Some(format!(
            "iterative ASR at Gamma did not converge within {max_iterations} iterations (residual_after={:.3e} Ha/Bohr^2, tolerance={:.3e} Ha/Bohr^2)",
            gq.asr_residual_after_ha_bohr2.unwrap_or(f64::NAN),
            tolerance
        )),
        _ => None,
    }
}

fn complex_rows_to_json(mat: &[Vec<Complex64>]) -> Vec<Vec<[f64; 2]>> {
    mat.iter()
        .map(|row| row.iter().map(|z| [z.re, z.im]).collect())
        .collect()
}

fn complex_matrix_to_json(mat: &ComplexMatrix) -> Vec<Vec<[f64; 2]>> {
    let rows = mat.rows();
    let cols = mat.cols();
    (0..rows)
        .map(|r| {
            (0..cols)
                .map(|c| {
                    let z = mat[(r, c)];
                    [z.re, z.im]
                })
                .collect()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_dfpt_results_json(
    config: &Config,
    phonon_cfg: &PhononConfig,
    prim_cell: &Cell,
    result: &DfptPhononResult,
    gamma_q: Option<&QPointDfptResult>,
    q_distances: &[f64],
    q_labels: &[PathLabel],
    scf_k_points_count: usize,
    input_sha256: &str,
    pp_hashes: serde_json::Map<String, Value>,
) -> Value {
    let raw_hermiticity_max = result
        .q_results
        .iter()
        .map(|qr| qr.raw_hermiticity_max_ha_bohr2)
        .fold(0.0_f64, f64::max);
    let max_scf_residual_l2 = result
        .q_results
        .iter()
        .map(|qr| qr.max_scf_residual_l2)
        .fold(0.0_f64, f64::max);
    let max_sternheimer_residual_ha = result
        .q_results
        .iter()
        .map(|qr| qr.max_sternheimer_residual_ha)
        .fold(0.0_f64, f64::max);
    let max_occupied_leakage = result
        .q_results
        .iter()
        .map(|qr| qr.max_occupied_leakage)
        .fold(0.0_f64, f64::max);

    let q_results_json: Vec<Value> = result
        .q_results
        .iter()
        .enumerate()
        .map(|(idx, qr)| {
            json!({
                "q_index": idx,
                "q_fractional": qr.q_fractional,
                "q_wrapped": qr.q_wrapped,
                "q_distance_inv_bohr": q_distances.get(idx).copied().unwrap_or(0.0),
                "is_gamma": qr.is_gamma,
                "is_commensurate": true,
                "q_kind": "dfpt_direct",
                "reused_kq_count": qr.reused_kq_count,
                "extra_kq_count": qr.extra_kq_count,
                "combined_indirect_gap_ha": qr.combined_indirect_gap_ha,
                "mode_iterations": qr.mode_iterations,
                "max_scf_residual_l2": qr.max_scf_residual_l2,
                "max_sternheimer_residual_ha": qr.max_sternheimer_residual_ha,
                "max_occupied_leakage": qr.max_occupied_leakage,
                "raw_hermiticity_max_ha_bohr2": qr.raw_hermiticity_max_ha_bohr2,
                "raw_asr_residual_ha_bohr2": qr.raw_asr_residual_ha_bohr2,
                "raw_gamma_imag_max_ha_bohr2": qr.raw_gamma_imag_max_ha_bohr2,
                "asr_residual_after_ha_bohr2": qr.asr_residual_after_ha_bohr2,
                "asr_iterations": qr.asr_iterations,
                "asr_converged": qr.asr_converged,
                "q_minus_q_max_diff_ha_bohr2": qr.q_minus_q_max_diff_ha_bohr2,
                "q_minus_q_dynmat_max_diff_au2": qr.q_minus_q_dynmat_max_diff_au2,
                "raw": mode_set_json(&qr.raw),
                "asr": mode_set_json(&qr.asr),
            })
        })
        .collect();
    let labels_json: Vec<Value> = q_labels
        .iter()
        .map(|l| {
            json!({
                "label": l.label,
                "q_index": l.index,
                "distance_inv_bohr": l.distance,
            })
        })
        .collect();
    let gamma_json = gamma_q.map(|gq| {
        json!({
            "raw": mode_set_json(&gq.raw),
            "asr": mode_set_json(&gq.asr),
        })
    });

    json!({
        "task": "phonon",
        "method": "dfpt",
        "system": {
            "name": config.system.name,
            "n_prim_atoms": result.prim_masses_amu.len(),
            "prim_masses_amu": result.prim_masses_amu,
            "prim_masses_me": result.prim_masses_me,
            "prim_lattice_columns_bohr": prim_cell.lattice_columns_bohr(),
            "grid_dims": result.grid_dims,
        },
        "conventions": {
            "force_constant_units": "Ha/Bohr^2",
            "eigenvalue_units": "(E_h / hbar)^2",
            "dynamical_matrix_convention": "C-type: C_{ka,k'b}(q) = sum_R Phi_{ka,k'b}(0, R) exp(i * 2pi * q . R_prim)",
            "imaginary_mode_policy": "negative eigenvalues preserved verbatim as negative signed frequencies with is_imaginary=true; never clamped",
            "electronic_k_mesh_basis": "primitive_reciprocal_unreduced_tr_symmetric",
            "nonpolar_scope": "Phase 1 harmonic nonpolar DFPT (no macroscopic LO-TO Born-charge/dielectric splitting at q -> 0)",
        },
        "settings": {
            "method": "dfpt",
            "asr": asr_mode_json(result.settings.asr),
            "q_grid": phonon_cfg.q_grid,
            "scf_k_points_count": scf_k_points_count,
            "scf_threshold_ry": result.settings.scf_profile.threshold_ry,
            "dfpt_sternheimer_tol_ha": result.settings.sternheimer_tolerance_ha,
            "dfpt_scf_tol": result.settings.scf_tolerance,
            "dfpt_max_iterations": result.settings.max_iterations,
            "dfpt_mixing_beta": result.settings.mixing_beta,
            "dfpt_mixing_history": result.settings.mixing_history,
            "dfpt_max_cg_iterations": result.settings.sternheimer_max_iterations,
        },
        "summary": {
            "scf_energy_ha": result.scf_energy_ha,
            "scf_iterations": result.scf_iterations,
            "band_gap_ha": result.indirect_gap_ha,
            "q_point_count": result.q_results.len(),
            "raw_hermiticity_max_ha_bohr2": raw_hermiticity_max,
            "raw_asr_residual_ha_bohr2": gamma_q.and_then(|gq| gq.raw_asr_residual_ha_bohr2),
            "raw_gamma_imag_max_ha_bohr2": gamma_q.and_then(|gq| gq.raw_gamma_imag_max_ha_bohr2),
            "asr_residual_after_ha_bohr2": gamma_q.and_then(|gq| gq.asr_residual_after_ha_bohr2),
            "asr_iterations": gamma_q.map(|gq| gq.asr_iterations),
            "asr_converged": gamma_q.map(|gq| gq.asr_converged),
            "asr_status": dfpt_asr_status(result.settings.asr, gamma_q),
            "asr_warning": dfpt_asr_warning(result.settings.asr, gamma_q),
            "q_minus_q_max_diff_ha_bohr2": result.q_minus_q_max_diff_ha_bohr2,
            "q_minus_q_dynmat_max_diff_au2": result.q_minus_q_dynmat_max_diff_au2,
            "max_scf_residual_l2": max_scf_residual_l2,
            "max_sternheimer_residual_ha": max_sternheimer_residual_ha,
            "max_occupied_leakage": max_occupied_leakage,
        },
        "gamma": gamma_json,
        "q_path_labels": labels_json,
        "q_results": q_results_json,
        "provenance": {
            "input_sha256": input_sha256,
            "pseudopotentials_sha256": pp_hashes,
        },
    })
}

fn build_dfpt_dynamical_matrices_json(
    prim_cell: &Cell,
    result: &DfptPhononResult,
) -> Result<Value, RunError> {
    let mut q_entries = Vec::with_capacity(result.q_results.len());
    for (idx, qr) in result.q_results.iter().enumerate() {
        let (asr_fc_json, asr_dm_json) = if qr.is_gamma {
            let phi_real: Vec<Vec<f64>> = qr
                .raw_force_constants_ha_bohr2
                .iter()
                .map(|row| row.iter().map(|z| z.re).collect())
                .collect();
            let asr_app =
                apply_asr_detailed(&phi_real, result.settings.asr, true).map_err(engine_error)?;
            let asr_complex: Vec<Vec<Complex64>> = asr_app
                .force_constants_ha_bohr2
                .iter()
                .map(|row| row.iter().map(|&v| Complex64::new(v, 0.0)).collect())
                .collect();
            let d_asr = mass_weight_dynamical_matrix(&asr_complex, &result.prim_masses_me)
                .map_err(engine_error)?;
            (
                Some(complex_rows_to_json(&asr_complex)),
                Some(complex_matrix_to_json(&d_asr)),
            )
        } else {
            (None, None)
        };

        q_entries.push(json!({
            "q_index": idx,
            "q_fractional": qr.q_fractional,
            "q_wrapped": qr.q_wrapped,
            "is_gamma": qr.is_gamma,
            "raw_hermiticity_max_ha_bohr2": qr.raw_hermiticity_max_ha_bohr2,
            "raw_asr_residual_ha_bohr2": qr.raw_asr_residual_ha_bohr2,
            "raw_gamma_imag_max_ha_bohr2": qr.raw_gamma_imag_max_ha_bohr2,
            "asr_residual_after_ha_bohr2": qr.asr_residual_after_ha_bohr2,
            "q_minus_q_max_diff_ha_bohr2": qr.q_minus_q_max_diff_ha_bohr2,
            "q_minus_q_dynmat_max_diff_au2": qr.q_minus_q_dynmat_max_diff_au2,
            "electronic_response_ha_bohr2": complex_rows_to_json(&qr.electronic_response_ha_bohr2),
            "ewald_ha_bohr2": complex_rows_to_json(&qr.ewald_ha_bohr2),
            "raw_force_constants_ha_bohr2": complex_rows_to_json(&qr.raw_force_constants_ha_bohr2),
            "raw_dynamical_matrix_au2": complex_matrix_to_json(&qr.raw_dynamical_matrix_au2),
            "asr_force_constants_ha_bohr2": asr_fc_json,
            "asr_dynamical_matrix_au2": asr_dm_json,
        }));
    }

    Ok(json!({
        "method": "dfpt",
        "units": {
            "force_constants": "Ha/Bohr^2",
            "dynamical_matrix": "(E_h / hbar)^2",
            "complex_entry": "[re, im]",
        },
        "convention": "C-type: C_{ka,k'b}(q) = sum_R Phi_{ka,k'b}(0, R) exp(i * 2pi * q . R_prim)",
        "n_prim_atoms": result.prim_masses_amu.len(),
        "prim_masses_amu": result.prim_masses_amu,
        "prim_masses_me": result.prim_masses_me,
        "prim_lattice_columns_bohr": prim_cell.lattice_columns_bohr(),
        "onsite_local_ha_bohr2": result.onsite_local_ha_bohr2,
        "onsite_nonlocal_ha_bohr2": result.onsite_nonlocal_ha_bohr2,
        "q_minus_q_max_diff_ha_bohr2": result.q_minus_q_max_diff_ha_bohr2,
        "q_minus_q_dynmat_max_diff_au2": result.q_minus_q_dynmat_max_diff_au2,
        "q_points": q_entries,
    }))
}

fn format_dfpt_bands_csv(result: &DfptPhononResult, q_distances: &[f64]) -> String {
    let mut csv = String::from(
        "q_index,qx,qy,qz,q_distance_inv_bohr,is_commensurate,q_kind,mode,raw_eigenvalue_au2,raw_freq_thz,raw_freq_cm_inv,raw_freq_mev,raw_is_imaginary,asr_eigenvalue_au2,asr_freq_thz,asr_freq_cm_inv,asr_freq_mev,asr_is_imaginary\n",
    );
    for (qi, qr) in result.q_results.iter().enumerate() {
        let dist = q_distances.get(qi).copied().unwrap_or(0.0);
        let q = qr.q_fractional;
        for m in 0..qr.raw.eigenvalues_au2.len() {
            let _ = writeln!(
                csv,
                "{qi},{:.12},{:.12},{:.12},{:.12},true,dfpt_direct,{m},{:.16e},{:.12},{:.12},{:.12},{},{:.16e},{:.12},{:.12},{:.12},{}",
                q[0],
                q[1],
                q[2],
                dist,
                qr.raw.eigenvalues_au2[m],
                qr.raw.frequencies_thz[m],
                qr.raw.frequencies_cm_inv[m],
                qr.raw.frequencies_mev[m],
                qr.raw.is_imaginary[m],
                qr.asr.eigenvalues_au2[m],
                qr.asr.frequencies_thz[m],
                qr.asr.frequencies_cm_inv[m],
                qr.asr.frequencies_mev[m],
                qr.asr.is_imaginary[m],
            );
        }
    }
    csv
}

#[cfg(test)]
mod tests {
    use super::*;
    use dft_engine::phonon::SupercellMap;

    fn dummy_result(asr: AsrMode, asr_converged: bool, asr_iterations: usize) -> PhononResult {
        let cell =
            Cell::from_user_rows_bohr([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
        let atoms = vec![Atom::new("Si", [0.0; 3])];
        let map = SupercellMap::build(&cell, &atoms, [1, 1, 1]).unwrap();
        let settings = PhononSettings {
            asr,
            ..PhononSettings::default()
        };
        PhononResult {
            settings,
            supercell_map: map,
            prim_masses_amu: vec![28.085],
            prim_masses_me: vec![51_195.0],
            equilibrium_energy_ha: Some(0.0),
            equilibrium_max_force_ha_bohr: Some(0.0),
            equilibrium_scf_iterations: Some(1),
            total_evaluations: 7,
            displacements: Vec::new(),
            raw_force_constants_ha_bohr2: vec![vec![0.0; 3]; 3],
            asr_force_constants_ha_bohr2: vec![vec![0.0; 3]; 3],
            asymmetry_max_ha_bohr2: 0.0,
            asr_residual_before_ha_bohr2: 1.0e-3,
            asr_residual_after_ha_bohr2: if asr_converged { 0.0 } else { 2.5e-10 },
            asr_asymmetry_after_ha_bohr2: 0.0,
            asr_iterations,
            asr_converged,
            q_results: Vec::new(),
        }
    }

    #[test]
    fn asr_status_and_warning_cover_all_modes_including_non_convergence() {
        let r_none = dummy_result(AsrMode::None, true, 0);
        assert_eq!(asr_status(&r_none), "disabled");
        assert!(asr_warning(&r_none).is_none());

        let r_simple = dummy_result(AsrMode::Simple, true, 1);
        assert_eq!(asr_status(&r_simple), "applied");
        assert!(asr_warning(&r_simple).is_none());

        let r_conv = dummy_result(
            AsrMode::Iterative {
                max_iterations: 20,
                tolerance: 1.0e-12,
            },
            true,
            2,
        );
        assert_eq!(asr_status(&r_conv), "converged");
        assert!(asr_warning(&r_conv).is_none());

        let r_fail = dummy_result(
            AsrMode::Iterative {
                max_iterations: 1,
                tolerance: 1.0e-12,
            },
            false,
            1,
        );
        assert_eq!(asr_status(&r_fail), "not_converged");
        let warn = asr_warning(&r_fail).expect("expected explicit warning on ASR non-convergence");
        assert!(warn.contains("did not converge"));
        assert!(warn.contains("1 iterations"));

        let fc = build_force_constants_json(&r_fail);
        assert_eq!(fc["asr_converged"], false);
        assert_eq!(fc["asr_status"], "not_converged");
        assert_eq!(fc["asr_warning"].as_str(), Some(warn.as_str()));
        assert!(fc["asr_asymmetry_after_ha_bohr2"].is_number());
    }

    fn sidecar_test_dir(label: &str) -> PathBuf {
        let seq = NEXT_SIDECAR_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "baandi_phonon_sidecar_unit_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn has_temp_sidecar_files(dir: &Path) -> bool {
        fs::read_dir(dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&format!(".{TIMINGS_SIDECAR_NAME}.tmp."))
            })
    }

    #[test]
    fn exclusive_sidecar_creates_new_file_atomically_without_temp_residue() {
        let dir = sidecar_test_dir("new_file");
        let dest = dir.join(TIMINGS_SIDECAR_NAME);
        let payload = json!({
            "schema": "baandi-phonon-timings-1",
            "phonon_engine_s": 0.25,
        });

        write_json_exclusive_new(&dest, &payload).expect("fresh sidecar destination must succeed");
        let parsed: Value = serde_json::from_slice(&fs::read(&dest).unwrap()).unwrap();
        assert_eq!(parsed, payload);
        assert!(
            !has_temp_sidecar_files(&dir),
            "no staging temp files may remain after sidecar creation"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exclusive_sidecar_refuses_existing_file_dir_and_symlinks_without_truncation() {
        let dir = sidecar_test_dir("collisions");
        let payload = json!({"schema": "baandi-phonon-timings-1"});

        // 1. Pre-existing regular file must never be truncated or modified.
        let existing_file = dir.join("existing.json");
        let sentinel = b"{\"sentinel\":\"preserve-me\"}\n";
        fs::write(&existing_file, sentinel).unwrap();
        assert!(matches!(
            write_json_exclusive_new(&existing_file, &payload),
            Err(ExclusiveWriteError::AlreadyExists(_))
        ));
        assert_eq!(fs::read(&existing_file).unwrap(), sentinel);

        // 2. Pre-existing directory must be refused without modification.
        let existing_dir = dir.join("existing_dir");
        fs::create_dir_all(&existing_dir).unwrap();
        assert!(matches!(
            write_json_exclusive_new(&existing_dir, &payload),
            Err(ExclusiveWriteError::AlreadyExists(_))
        ));
        assert!(existing_dir.is_dir());

        // 3. Pre-existing symlinks (live and dangling) must never be followed or truncated.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let target = dir.join("primary_results.json");
            let target_sentinel = b"{\"primary\":true}\n";
            fs::write(&target, target_sentinel).unwrap();
            let live_link = dir.join("link_to_primary.json");
            symlink(&target, &live_link).unwrap();
            assert!(matches!(
                write_json_exclusive_new(&live_link, &payload),
                Err(ExclusiveWriteError::AlreadyExists(_))
            ));
            assert!(
                fs::symlink_metadata(&live_link)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            assert_eq!(fs::read(&target).unwrap(), target_sentinel);

            let dangling_target = dir.join("never_created.json");
            let dangling_link = dir.join("dangling_link.json");
            symlink(&dangling_target, &dangling_link).unwrap();
            assert!(matches!(
                write_json_exclusive_new(&dangling_link, &payload),
                Err(ExclusiveWriteError::AlreadyExists(_))
            ));
            assert!(
                fs::symlink_metadata(&dangling_link)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            assert!(!dangling_target.exists());
        }

        assert!(!has_temp_sidecar_files(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exclusive_sidecar_atomic_race_allows_single_winner() {
        use std::sync::{Arc, Barrier};

        let dir = sidecar_test_dir("atomic_race");
        let dest = Arc::new(dir.join(TIMINGS_SIDECAR_NAME));
        let n_threads = 4usize;
        let barrier = Arc::new(Barrier::new(n_threads));

        let mut handles = Vec::with_capacity(n_threads);
        for id in 0..n_threads {
            let dest = Arc::clone(&dest);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let payload = json!({
                    "schema": "baandi-phonon-timings-1",
                    "winner": id,
                });
                barrier.wait();
                (id, write_json_exclusive_new(&dest, &payload))
            }));
        }

        let mut winners = Vec::new();
        let mut collisions = 0usize;
        for handle in handles {
            let (id, res) = handle.join().unwrap();
            match res {
                Ok(()) => winners.push(id),
                Err(ExclusiveWriteError::AlreadyExists(_)) => collisions += 1,
                Err(other) => panic!("unexpected exclusive write error in race test: {other:?}"),
            }
        }
        assert_eq!(winners.len(), 1, "exactly one racer may create the sidecar");
        assert_eq!(collisions, n_threads - 1);

        let parsed: Value = serde_json::from_slice(&fs::read(dest.as_ref()).unwrap()).unwrap();
        assert_eq!(parsed["winner"], json!(winners[0]));
        assert!(!has_temp_sidecar_files(&dir));

        let _ = fs::remove_dir_all(&dir);
    }
}
