//! Standalone CLI driver for Phase 1B native central finite-difference phonons.
//!
//! Couples strictly to BAANDI's norm-conserving pure plane-wave reference SCF
//! and analytic force path (`dft_engine::ionic::NcPurePwEvaluator`,
//! `symmetry.mode = "off"`) via `dft_engine::phonon::run_fd_phonons`.
//!
//! Writes deterministic JSON and CSV outputs (`results.json`,
//! `force_constants.json`, `phonon_gamma.csv`, `phonon_bands.csv`) plus the
//! observation-only timing breakdown (`phonon_timings.json`) while
//! preserving all negative eigenvalues (`omega^2 < 0`) verbatim as imaginary
//! modes (negative signed frequencies + `is_imaginary = true`).

use crate::{
    config::{Config, SymmetryMode},
    driver_select::{Driver, Selection, Source},
    run::{RunError, engine_error, options_for, reference_profile, sha256},
};
use dft_engine::{
    SpeciesPotential,
    ionic::{
        EvaluationTimings, ForceEvaluator, IonicEvaluation, NcPurePwConfig, NcPurePwEvaluator,
    },
    model::ScfError,
    phonon::{
        AsrMode, DEFAULT_ASR_MAX_ITERATIONS, DEFAULT_ASR_TOLERANCE_HA_BOHR2,
        DEFAULT_DISPLACEMENT_BOHR, PhononModeSet, PhononResult, PhononSettings,
        build_dynamical_matrix, diagonalize_dynamical_matrix, is_gamma_modulo_reciprocal,
        run_fd_phonons, symmetrize_force_constants,
    },
    refscf::delivered::IonicSeed,
};
use dft_geometry::{
    Atom, Cell,
    kpath::{PathLabel, Vertex, generate as generate_qpath},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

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

/// TOML `[phonon]` configuration table for native central FD phonons.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PhononConfig {
    /// Cartesian finite-difference displacement amplitude in Bohr (default `0.01`).
    pub displacement_bohr: f64,
    /// Supercell replication factors `[N1, N2, N3]` along primitive lattice vectors (`>= 1`).
    ///
    /// `[basis] kgrid` / `kpoints` are interpreted in the **supercell reciprocal
    /// basis** (`supercell_reciprocal`, `B_sc = 2 pi A_sc^-T`) for every supercell
    /// SCF evaluation; they are not automatically folded from the primitive cell.
    /// `[1, 1, 1]` supports only Gamma modulo integer reciprocal vectors (`q in Z^3`).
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
    /// Ignored when `q_path` is provided.
    pub q_points: Vec<[f64; 3]>,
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
}

impl Default for PhononConfig {
    fn default() -> Self {
        Self {
            displacement_bohr: DEFAULT_DISPLACEMENT_BOHR,
            supercell: [1, 1, 1],
            asr: AsrConfig::Simple,
            asr_max_iterations: DEFAULT_ASR_MAX_ITERATIONS,
            asr_tolerance: DEFAULT_ASR_TOLERANCE_HA_BOHR2,
            symmetrize_force_constants: true,
            q_points: vec![[0.0; 3]],
            q_path: None,
            q_path_intervals: 20,
            q_path_spacing: None,
            warm_start: true,
            evaluate_equilibrium: true,
            mass_overrides_amu: BTreeMap::new(),
        }
    }
}

impl PhononConfig {
    /// Convert TOML settings to validated engine [`PhononSettings`], plus
    /// cumulative reciprocal-space path distances (`Bohr^-1`) and optional labels.
    pub fn to_engine_settings(
        &self,
        prim_cell: &Cell,
    ) -> Result<(PhononSettings, Vec<f64>, Vec<PathLabel>), RunError> {
        let asr = match self.asr {
            AsrConfig::None => AsrMode::None,
            AsrConfig::Simple => AsrMode::Simple,
            AsrConfig::Iterative => AsrMode::Iterative {
                max_iterations: self.asr_max_iterations,
                tolerance: self.asr_tolerance,
            },
        };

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
    execute_loaded(input, out, text, &bytes, &phonon_cfg)
}

/// Execute a Phase 1B central finite-difference phonon job with an explicit
/// [`PhononConfig`] (for callers that already deserialized `[phonon]`).
pub fn execute_with(input: &Path, out: &Path, phonon_cfg: &PhononConfig) -> Result<(), RunError> {
    let bytes = fs::read(input)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| error(1, e))?;
    execute_loaded(input, out, text, &bytes, phonon_cfg)
}

fn execute_loaded(
    input: &Path,
    out: &Path,
    text: &str,
    bytes: &[u8],
    phonon_cfg: &PhononConfig,
) -> Result<(), RunError> {
    let config = Config::parse_at(text, input).map_err(|e| error(1, e))?;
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
    if crate::run_config::effective_xc_negative(&config, |n| std::env::var_os(n))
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
    let options = options_for(&config, selection)?;
    if options.verification != dft_engine::model::Verification::FixedPoint {
        return Err(error(
            1,
            "phonon (Phase 1B): fixed-point SCF verification is required for central finite-difference forces; remove scf.verify = \"off\"",
        ));
    }
    let profile = reference_profile(&config)?;
    let k_points = config.resolved_points().map_err(|e| error(1, e))?;

    let evaluator = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options,
            profile,
            k_points: k_points.clone(),
            save_ionic_seed: settings.warm_start,
        },
    )
    .map_err(engine_error)?;

    let has_equilibrium = settings.evaluate_equilibrium || settings.warm_start;
    let expected_evaluations = usize::from(has_equilibrium) + 6 * prim_atoms.len();
    let mut progress_eval =
        ProgressForceEvaluator::new(evaluator, has_equilibrium, expected_evaluations);

    crate::progress::phase("phonon");
    let result = run_fd_phonons(
        &mut progress_eval,
        &prim_cell,
        &prim_atoms,
        &species,
        &settings,
    )
    .map_err(engine_error)?;

    crate::progress::phase("output");
    fs::create_dir_all(out)?;
    protect_outputs(
        out,
        &inputs,
        &[
            "results.json",
            "force_constants.json",
            "phonon_timings.json",
            "phonon_gamma.csv",
            "phonon_bands.csv",
        ],
    )?;

    let gamma_modes = resolve_gamma_modes(&result).map_err(engine_error)?;
    let input_sha256 = sha256(bytes);

    let results_json = build_results_json(
        &config,
        &result,
        &gamma_modes,
        &q_distances,
        &q_labels,
        k_points.len(),
        &input_sha256,
        pp_hashes,
    );
    let force_constants_json = build_force_constants_json(&result);
    let timings_json = build_timings_json(&result);
    let gamma_csv = format_gamma_csv(&gamma_modes.0, &gamma_modes.1);
    let bands_csv = format_bands_csv(&result, &q_distances);

    write_json(&out.join("results.json"), &results_json)?;
    write_json(&out.join("force_constants.json"), &force_constants_json)?;
    write_json(&out.join("phonon_timings.json"), &timings_json)?;
    fs::write(out.join("phonon_gamma.csv"), gamma_csv)?;
    fs::write(out.join("phonon_bands.csv"), bands_csv)?;
    Ok(())
}

/// CLI boundary wrapper emitting one `progress.jsonl` record per completed
/// phonon force evaluation without adding any I/O inside `dft-engine`.
struct ProgressForceEvaluator<E> {
    inner: E,
    has_equilibrium: bool,
    expected_total: usize,
    completed: usize,
}

impl<E> ProgressForceEvaluator<E> {
    fn new(inner: E, has_equilibrium: bool, expected_total: usize) -> Self {
        Self {
            inner,
            has_equilibrium,
            expected_total,
            completed: 0,
        }
    }
}

impl<E: ForceEvaluator> ForceEvaluator for ProgressForceEvaluator<E> {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let clock = Instant::now();
        let eval = self.inner.evaluate(cell, atoms, seed)?;
        let wall_s = clock.elapsed().as_secs_f64();
        let index = self.completed;
        self.completed += 1;
        let kind = if self.has_equilibrium && index == 0 {
            "equilibrium"
        } else {
            "displacement"
        };
        if crate::progress::active() {
            let t = eval.timings.as_ref();
            crate::progress::emit(
                "phonon_eval",
                json!({
                    "index": index + 1,
                    "total": self.expected_total,
                    "kind": kind,
                    "scf_iterations": eval.scf_iterations,
                    "verified": eval.verified,
                    "wall_s": wall_s,
                    "setup_s": t.map(|x| x.setup_s),
                    "scf_maps_s": t.map(|x| x.scf_maps_s),
                    "verification_s": t.map(|x| x.verification_s),
                    "forces_s": t.map(|x| x.forces_s),
                    "seed_export_s": t.map(|x| x.seed_export_s),
                }),
            );
        }
        Ok(eval)
    }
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

fn build_timings_json(result: &PhononResult) -> Value {
    let eq_json = result
        .equilibrium_timings
        .as_ref()
        .map(evaluation_timings_json);
    let disp_entries: Vec<Value> = result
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
        result
            .displacements
            .iter()
            .filter_map(|d| d.timings.as_ref()),
    );
    let all_sum_json = sum_evaluation_timings(
        result.equilibrium_timings.iter().chain(
            result
                .displacements
                .iter()
                .filter_map(|d| d.timings.as_ref()),
        ),
    );
    json!({
        "schema": "baandi-phonon-timings-1",
        "phonon_engine_s": result.timings.total_s,
        "supercell_setup_s": result.timings.supercell_setup_s,
        "equilibrium_eval_s": result.timings.equilibrium_eval_s,
        "displacements_eval_s": result.timings.displacements_eval_s,
        "force_constants_s": result.timings.force_constants_s,
        "dynamical_and_evd_s": result.timings.dynamical_and_evd_s,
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

#[cfg(test)]
mod tests {
    use super::*;
    use dft_engine::phonon::{PhononTimings, SupercellMap};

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
            equilibrium_timings: None,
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
            timings: PhononTimings::default(),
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
}
