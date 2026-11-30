//! Owned Python boundary objects; no Python callbacks enter numerical kernels.
//! PyO3 owns generated FFI and reference lifetimes. No handwritten unsafe code.
//! Enable `python-extension` through maturin to build the Python module.
//! Interpreter-dependent tests run against the installed wheel, not a Rust harness.
#![cfg(all(feature = "python-extension", not(test)))]

use dft_engine::{
    CompletionMode, ExecutionConfig, Mixing, ScfOptions, ScfProblem, ScfSession, SpeciesPotential,
    StepStatus,
    input::{Atom, Cell, kpoints, parse_upf},
    refscf::{api, profile::Profile, runtime, stepper::StepReport},
    refstart::StartInput,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::{collections::BTreeMap, sync::mpsc};

type MmChargeTuple = (f64, [f64; 3], f64);
type GridTuple = ([usize; 3], Vec<f64>);

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn runtime_error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_functional(name: &str) -> PyResult<dft_engine::Functional> {
    match name.to_ascii_lowercase().as_str() {
        "lda-pz" => Ok(dft_engine::Functional::LdaPz),
        "lda-pw" => Ok(dft_engine::Functional::LdaPw),
        "pbe" => Ok(dft_engine::Functional::Pbe),
        _ => Err(value_error(format!(
            "unknown functional {name:?}; expected 'lda-pz', 'lda-pw', or 'pbe'"
        ))),
    }
}

fn build_embedding_config(
    mm_charges: Option<&[MmChargeTuple]>,
    rho_mm_grid: Option<&GridTuple>,
    v_pauli_grid: Option<&GridTuple>,
    ewald_eta: Option<f64>,
) -> PyResult<Option<Box<dft_engine::EmbeddingConfig>>> {
    if let Some(eta) = ewald_eta
        && (!eta.is_finite() || eta <= 0.0)
    {
        return Err(value_error("ewald_eta must be finite and > 0.0"));
    }
    let mm_charges_vec: Vec<dft_engine::MmCharge> = mm_charges
        .unwrap_or(&[])
        .iter()
        .map(
            |&(charge_e, fractional_position, sigma_bohr)| dft_engine::MmCharge {
                charge_e,
                fractional_position,
                sigma_bohr,
            },
        )
        .collect();
    let ces_grid = match (rho_mm_grid, v_pauli_grid) {
        (Some((r_dims, rho)), Some((v_dims, vp))) => {
            if r_dims != v_dims {
                return Err(value_error(format!(
                    "v_pauli_grid dims {v_dims:?} do not match rho_mm_grid dims {r_dims:?}"
                )));
            }
            Some(dft_engine::CesGridInput {
                dims: *r_dims,
                rho_mm_e_per_bohr3: rho.clone(),
                v_pauli_ha: Some(vp.clone()),
            })
        }
        (Some((r_dims, rho)), None) => Some(dft_engine::CesGridInput {
            dims: *r_dims,
            rho_mm_e_per_bohr3: rho.clone(),
            v_pauli_ha: None,
        }),
        (None, Some((v_dims, vp))) => {
            if v_dims.contains(&0) {
                return Err(value_error("v_pauli_grid dims must be nonzero"));
            }
            let expected = v_dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| value_error("v_pauli_grid dims overflow"))?;
            Some(dft_engine::CesGridInput {
                dims: *v_dims,
                rho_mm_e_per_bohr3: vec![0.0; expected],
                v_pauli_ha: Some(vp.clone()),
            })
        }
        (None, None) => None,
    };
    if mm_charges_vec.is_empty() && ces_grid.is_none() {
        return Ok(None);
    }
    let cfg = dft_engine::EmbeddingConfig {
        mm_charges: mm_charges_vec,
        ces_grid,
        ewald_eta,
        ..dft_engine::EmbeddingConfig::default()
    };
    cfg.validate_parameters().map_err(value_error)?;
    Ok(Some(Box::new(cfg)))
}

/// Zero-mean QM electrostatic potential `phi_QM = -(V_H + V_ion^loc - mean(V_ion^loc))`
/// in Ha / (+1e), strictly excluding `V_xc` and any external embedding potential.
fn compute_electrostatic_potential_ha_per_e(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    result: &dft_engine::ScfResult,
) -> PyResult<Vec<f64>> {
    let density = &result.density;
    let shape = density.shape();
    if shape.len() != 3 || shape.contains(&0) {
        return Err(runtime_error("invalid density grid shape"));
    }
    let dims = [shape[0], shape[1], shape[2]];
    let clamped = density.mapv(|v| if (-1e-10..0.0).contains(&v) { 0.0 } else { v });
    let mut electrons = 0.0;
    for atom in atoms {
        let pot = potentials
            .iter()
            .find(|p| p.label == atom.species)
            .ok_or_else(|| runtime_error("unknown species"))?;
        electrons += pot.potential.z_valence();
    }
    let occupied = (electrons.round() as usize) / 2;
    let mut ep_options = options.clone();
    ep_options.embedding = None;
    ep_options.solvation = None;
    ep_options.strain_reference = None;
    ep_options.grid_override = Some(dims);
    ep_options.bands = Some(occupied + 4);
    let gamma = [kpoints::KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let serial = dft_engine::refscf::metric::Serial;
    let (mut fields, ionic_planes, density_g) =
        match dft_engine::refstart::start_kpoints_from_density(
            StartInput {
                cell,
                atoms,
                potentials,
                options: &ep_options,
            },
            std::slice::from_ref(&clamped),
            &gamma,
            &serial,
        ) {
            Ok((kstate, _)) => (
                kstate.common.fields,
                kstate.common.ionic,
                kstate.common.density_g,
            ),
            Err(_) => {
                ep_options.bands = options.bands.or(Some(occupied.max(1)));
                let mut state = dft_engine::refstart::start(
                    StartInput {
                        cell,
                        atoms,
                        potentials,
                        options: &ep_options,
                    },
                    &serial,
                )
                .map_err(runtime_error)?;
                let offsets = state.fields.plane_offsets();
                let full_clamped: Vec<f64> = clamped.iter().copied().collect();
                let planes: Vec<f64> = offsets.iter().map(|&i| full_clamped[i]).collect();
                let density_g = state
                    .fields
                    .forward(&serial, &planes)
                    .map_err(runtime_error)?;
                (state.fields, state.ionic, density_g)
            }
        };
    let b = cell.reciprocal_columns_inverse_bohr();
    let vh_hat: Vec<_> = density_g
        .iter()
        .zip(fields.reciprocal_indices())
        .map(|(&z, &g)| {
            if g == 0 {
                z * 0.0
            } else {
                let ijk = [
                    g / (dims[1] * dims[2]),
                    (g / dims[2]) % dims[1],
                    g % dims[2],
                ];
                let m: [f64; 3] = std::array::from_fn(|a| {
                    if ijk[a] <= (dims[a] - 1) / 2 {
                        ijk[a] as f64
                    } else {
                        ijk[a] as f64 - dims[a] as f64
                    }
                });
                let cart: [f64; 3] = std::array::from_fn(|a| (0..3).map(|k| b[a][k] * m[k]).sum());
                let g2: f64 = cart.iter().map(|v| v * v).sum();
                z * (4.0 * std::f64::consts::PI / g2)
            }
        })
        .collect();
    let vh_planes = fields.inverse(&serial, &vh_hat).map_err(runtime_error)?;
    let vh_full = fields.gather(&serial, &vh_planes).map_err(runtime_error)?;
    let ionic_full = fields
        .gather(&serial, &ionic_planes)
        .map_err(runtime_error)?;
    let n_tot = dims[0] * dims[1] * dims[2];
    let mean_vh = vh_full.iter().sum::<f64>() / n_tot as f64;
    let mean_ionic = ionic_full.iter().sum::<f64>() / n_tot as f64;
    let mut phi = Vec::with_capacity(n_tot);
    for (&vh, &vi) in vh_full.iter().zip(ionic_full.iter()) {
        let val = dft_units::ElectronPotentialEnergyHa((vh - mean_vh) + (vi - mean_ionic))
            .to_electrostatic_potential()
            .0;
        if !val.is_finite() {
            return Err(runtime_error(
                "electrostatic potential contains non-finite value",
            ));
        }
        phi.push(val);
    }
    Ok(phi)
}

/// SCF and embedding settings. Reference runs use atomic starts, Broyden beta 0.7,
/// history 8 and fixed-point verification. Explicit legacy sessions retain
/// their former Pulay defaults and legacy step status strings.
#[pyclass(name = "Options")]
#[derive(Clone)]
struct Options {
    #[pyo3(get, set)]
    driver: String,
    /// Unshifted mesh, reduced by time reversal as in the CLI.
    #[pyo3(get, set)]
    kgrid: [usize; 3],
    #[pyo3(get, set)]
    reference_strict: bool,
    #[pyo3(get, set)]
    standard_threshold_ha: f64,
    #[pyo3(get, set)]
    verify: bool,
    #[pyo3(get, set)]
    cutoff_hartree: f64,
    #[pyo3(get, set)]
    bands: Option<usize>,
    #[pyo3(get, set)]
    extra_bands: usize,
    #[pyo3(get, set)]
    max_iterations: usize,
    #[pyo3(get, set)]
    density_tolerance: f64,
    #[pyo3(get, set)]
    energy_tolerance: f64,
    #[pyo3(get, set)]
    eigen_tolerance: f64,
    #[pyo3(get, set)]
    seed: u64,
    mixing_beta: Option<f64>,
    mixing_history: Option<usize>,
    /// Exchange-correlation functional: `"lda-pz"` (default), `"lda-pw"`, or `"pbe"`.
    #[pyo3(get, set)]
    functional: String,
    /// Classical MM charge sites as `(charge_e, fractional, sigma_bohr)`.
    #[pyo3(get, set)]
    mm_charges: Option<Vec<MmChargeTuple>>,
    /// DFT-CES MM electric charge density `(dims, flat_c_order_e_per_bohr3)`.
    #[pyo3(get, set)]
    rho_mm_grid: Option<GridTuple>,
    /// DFT-CES2 Pauli/external potential `(dims, flat_c_order_ha)`.
    #[pyo3(get, set)]
    v_pauli_grid: Option<GridTuple>,
    /// Optional explicit Ewald splitting parameter `eta` (Bohr^-1) for QM-MM cross-sum.
    #[pyo3(get, set)]
    ewald_eta: Option<f64>,
    /// Optional explicit FFT grid override `[nx, ny, nz]`.
    #[pyo3(get, set)]
    grid_override: Option<[usize; 3]>,
}
#[pymethods]
impl Options {
    #[new]
    #[pyo3(signature = (
        *,
        functional = None,
        mm_charges = None,
        rho_mm_grid = None,
        v_pauli_grid = None,
        ewald_eta = None,
        grid_override = None,
    ))]
    fn new(
        functional: Option<&str>,
        mm_charges: Option<Vec<MmChargeTuple>>,
        rho_mm_grid: Option<GridTuple>,
        v_pauli_grid: Option<GridTuple>,
        ewald_eta: Option<f64>,
        grid_override: Option<[usize; 3]>,
    ) -> Self {
        let o = ScfOptions::from_reference_switch();
        Self {
            driver: "reference".into(),
            kgrid: [1; 3],
            reference_strict: o.is_strict_reference(),
            standard_threshold_ha: dft_engine::StandardProfile::default().threshold_ha,
            verify: true,
            cutoff_hartree: o.cutoff_hartree,
            bands: o.bands,
            extra_bands: o.extra_bands,
            max_iterations: o.max_iterations,
            density_tolerance: o.density_tolerance,
            energy_tolerance: o.energy_tolerance,
            eigen_tolerance: o.eigen_tolerance,
            seed: o.seed,
            mixing_beta: None,
            mixing_history: None,
            functional: functional.unwrap_or("lda-pz").into(),
            mm_charges,
            rho_mm_grid,
            v_pauli_grid,
            ewald_eta,
            grid_override,
        }
    }
    #[getter(mixing_beta)]
    fn beta(&self) -> f64 {
        self.mixing_beta
            .unwrap_or(if !self.reference_strict { 0.7 } else { 0.3 })
    }
    #[setter(mixing_beta)]
    fn set_beta(&mut self, beta: f64) {
        self.mixing_beta = Some(beta);
    }
    #[getter(mixing_history)]
    fn history(&self) -> usize {
        self.mixing_history
            .unwrap_or(if !self.reference_strict { 8 } else { 6 })
    }
    #[setter(mixing_history)]
    fn set_history(&mut self, history: usize) {
        self.mixing_history = Some(history);
    }
}
impl Options {
    fn default_options() -> Self {
        Self::new(None, None, None, None, None, None)
    }
    fn engine(&self) -> PyResult<ScfOptions> {
        if !matches!(self.driver.as_str(), "reference") {
            return Err(value_error("unknown driver value; expected 'reference'"));
        }
        if self.reference_strict && self.kgrid != [1; 3] {
            return Err(value_error("non-Gamma kgrid requires the reference driver"));
        }
        let functional = parse_functional(&self.functional)?;
        let embedding = build_embedding_config(
            self.mm_charges.as_deref(),
            self.rho_mm_grid.as_ref(),
            self.v_pauli_grid.as_ref(),
            self.ewald_eta,
        )?;
        if self.reference_strict && embedding.is_some() {
            return Err(value_error(
                "embedding requires the reference driver (reference_strict = False)",
            ));
        }
        if let Some(dims) = self.grid_override
            && dims.contains(&0)
        {
            return Err(value_error("grid_override dimensions must be nonzero"));
        }
        if !self.reference_strict {
            self.profile()?;
        }
        if self.max_iterations == 0
            || [
                self.cutoff_hartree,
                self.density_tolerance,
                self.energy_tolerance,
                self.eigen_tolerance,
                self.standard_threshold_ha,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(value_error(
                "cutoff, tolerances, standard_threshold_ha and max_iterations must be positive and finite",
            ));
        }
        let base = if self.reference_strict {
            ScfOptions::strict_reference()
        } else {
            ScfOptions {
                standard: Some(dft_engine::StandardProfile {
                    threshold_ha: self.standard_threshold_ha,
                }),
                verification: if self.verify {
                    dft_engine::Verification::FixedPoint
                } else {
                    dft_engine::Verification::Off
                },
                ..ScfOptions::default()
            }
        };
        let mut options = ScfOptions {
            functional,
            cutoff_hartree: self.cutoff_hartree,
            bands: self.bands,
            extra_bands: self.extra_bands,
            grid_override: self.grid_override,
            max_iterations: self.max_iterations,
            density_tolerance: self.density_tolerance,
            energy_tolerance: self.energy_tolerance,
            eigen_tolerance: self.eigen_tolerance,
            seed: self.seed,
            mixing: Mixing::Pulay {
                beta: self.beta(),
                history: self.history(),
            },
            embedding,
            ..base
        };
        if !self.reference_strict {
            options.start_density = dft_engine::StartDensity::Atomic;
            options.start_wavefunctions = dft_engine::StartWavefunctions::Atomic;
            options.gamma_real = if self.kgrid == [1; 3] {
                dft_engine::GammaReal::On
            } else {
                dft_engine::GammaReal::Off
            };
        }
        Ok(options)
    }
    fn profile(&self) -> PyResult<Profile> {
        Profile {
            beta: self.beta(),
            history: self.history(),
            ..Profile::from_standard_ha(self.standard_threshold_ha).map_err(value_error)?
        }
        .validate()
        .map_err(value_error)
    }
}

/// Copied terminal output, independent of the session's lifetime.
#[pyclass(name = "Result", frozen, get_all)]
struct ResultView {
    converged: bool,
    energy_hartree: f64,
    eigenvalues_hartree: Vec<f64>,
    charge_electrons: f64,
    iterations: usize,
    /// FFT grid dimensions `[nx, ny, nz]`.
    grid_dims: [usize; 3],
    /// Electron density `n_e(r)` in `e / Bohr^3`, flat C-order (z-fastest).
    density: Vec<f64>,
    /// Analytic forces on classical MM charge sites (Ha/Bohr), or `None` when
    /// no MM charges are active or forces have not been requested.
    mm_forces: Option<Vec<[f64; 3]>>,
    /// Embedding energy breakdown `(el_mm_ha, ion_mm_ha, pauli_ha, total_ha)`, or `None`.
    embedding_energy: Option<(f64, f64, f64, f64)>,
    /// Zero-mean QM electrostatic potential `phi_QM = -(V_H + V_ion^loc - mean(V_ion^loc))`
    /// in Ha / (+1e), strictly excluding `V_xc`, flat C-order (z-fastest), when requested.
    electrostatic_potential_ha_per_e: Option<Vec<f64>>,
}
#[pymethods]
impl ResultView {
    #[getter]
    fn embedding_el_mm_ha(&self) -> Option<f64> {
        self.embedding_energy.map(|e| e.0)
    }
    #[getter]
    fn embedding_ion_mm_ha(&self) -> Option<f64> {
        self.embedding_energy.map(|e| e.1)
    }
    #[getter]
    fn embedding_pauli_ha(&self) -> Option<f64> {
        self.embedding_energy.map(|e| e.2)
    }
    #[getter]
    fn embedding_total_ha(&self) -> Option<f64> {
        self.embedding_energy.map(|e| e.3)
    }
    #[getter]
    fn embedding_energy_ha(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let Some((el_mm_ha, ion_mm_ha, pauli_ha, total_ha)) = self.embedding_energy else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("el_mm_ha", el_mm_ha)?;
        dict.set_item("ion_mm_ha", ion_mm_ha)?;
        dict.set_item("pauli_ha", pauli_ha)?;
        dict.set_item("total_ha", total_ha)?;
        Ok(Some(dict.unbind()))
    }
}

/// One reference map, including verification and retry maps.
#[pyclass(name = "StepReport", frozen, get_all)]
struct StepView {
    iteration: usize,
    kind: String,
    stage: String,
    estimator_ha: f64,
    dr2_ry: f64,
    energy_ha: Option<f64>,
    ethr_ry: f64,
    h_columns: usize,
    reused: bool,
    safe_point: bool,
}
impl From<StepReport> for StepView {
    fn from(r: StepReport) -> Self {
        Self {
            iteration: r.iteration,
            kind: format!("{:?}", r.kind),
            stage: r.stage.into(),
            estimator_ha: r.estimator_ha,
            dr2_ry: r.dr2_ry,
            energy_ha: r.energy_ha,
            ethr_ry: r.ethr_ry,
            h_columns: r.h_columns,
            reused: r.reused,
            safe_point: r.safe_point,
        }
    }
}

// The engine's mixer trait is not Send. Construct and retain the entire session
// on one worker; only owned boundary values cross channels. This also avoids
// unsafe Send implementations and releases the GIL while waiting for SCF work.
enum Worker<'a> {
    Legacy(Box<ScfSession>),
    Reference(Box<ReferenceSession<'a>>),
}

struct ReferenceSession<'a> {
    input: StartInput<'a>,
    runtime: Option<runtime::Runtime<'a, api::Delivered>>,
    snapshot: runtime::Snapshot,
    delivered: Option<api::Delivered>,
    electrostatic_potential: Option<Vec<f64>>,
}
impl ReferenceSession<'_> {
    fn initialize(&mut self) -> PyResult<()> {
        let runtime = self
            .runtime
            .as_mut()
            .ok_or_else(|| runtime_error("already completed"))?;
        let result = runtime.initialize().map_err(runtime_error);
        self.snapshot = runtime.snapshot();
        result
    }
    fn step(&mut self) -> PyResult<StepView> {
        let runtime = self
            .runtime
            .as_mut()
            .ok_or_else(|| runtime_error("already completed"))?;
        let result = runtime.step().map_err(runtime_error);
        self.snapshot = runtime.snapshot();
        let report = result?;
        if runtime.result().is_some() {
            self.delivered = Some(
                self.runtime
                    .take()
                    .expect("live runtime")
                    .finish()
                    .map_err(runtime_error)?,
            );
        }
        Ok(report.into())
    }
    fn run(&mut self) -> PyResult<()> {
        use dft_engine::runtime::RuntimeState;
        if self.snapshot.state == RuntimeState::Created {
            self.initialize()?;
        }
        while self.snapshot.state == RuntimeState::Initialized {
            self.step()?;
        }
        if self.snapshot.state == RuntimeState::Failed {
            return Err(runtime_error("SCF failed"));
        }
        Ok(())
    }
    fn outcome(&self) -> PyResult<&dft_engine::ScfOutcome> {
        match &self
            .delivered
            .as_ref()
            .ok_or_else(|| runtime_error("terminal result not available; run first"))?
            .run
        {
            api::Run::Scalar(run) => Ok(&run.outcome),
            api::Run::Electronic(_) => Err(runtime_error("expected scalar reference result")),
        }
    }
    fn electrostatic_potential(&mut self) -> PyResult<([usize; 3], Vec<f64>)> {
        let result = &self.outcome()?.result;
        let shape = result.density.shape();
        if shape.len() != 3 {
            return Err(runtime_error("invalid density grid shape"));
        }
        let dims = [shape[0], shape[1], shape[2]];
        if let Some(cached) = &self.electrostatic_potential {
            return Ok((dims, cached.clone()));
        }
        let phi = compute_electrostatic_potential_ha_per_e(
            self.input.cell,
            self.input.atoms,
            self.input.potentials,
            self.input.options,
            result,
        )?;
        self.electrostatic_potential = Some(phi.clone());
        Ok((dims, phi))
    }
    fn derivatives(
        &mut self,
        stress: Option<dft_engine::PulayAssessmentMode>,
    ) -> PyResult<&api::Observables> {
        let input = || StartInput {
            cell: self.input.cell,
            atoms: self.input.atoms,
            potentials: self.input.potentials,
            options: self.input.options,
        };
        let delivered = self
            .delivered
            .as_mut()
            .ok_or_else(|| runtime_error("derivatives require a converged result"))?;
        let api::Run::Scalar(run) = &mut delivered.run else {
            return Err(runtime_error("expected scalar reference result"));
        };
        let derivatives = &mut delivered.derivatives;
        derivatives
            .prepare(input(), &mut run.outcome)
            .map_err(runtime_error)?;
        derivatives
            .evaluate_forces(input(), &run.outcome.result)
            .map_err(runtime_error)?;
        if let Some(mode) = stress {
            derivatives
                .set_pulay_assessment(mode)
                .map_err(runtime_error)?;
            derivatives
                .evaluate_stress(input(), &run.outcome.result)
                .map_err(runtime_error)?;
        }
        Ok(derivatives)
    }
}

fn build_worker<'a>(
    cell: &'a Cell,
    atoms: &'a [Atom],
    refs: &'a [SpeciesPotential<'a>],
    options: &'a ScfOptions,
    profile: Option<Profile>,
    points: &[kpoints::KPoint],
) -> PyResult<Worker<'a>> {
    if let Some(profile) = profile {
        let input = || StartInput {
            cell,
            atoms,
            potentials: refs,
            options,
        };
        let mut request = api::Request::new(profile, points.to_vec());
        request.derivatives = api::Derivatives {
            forces: true,
            stress: options.embedding.is_none(),
            deferred: true,
            // Selected per call by `stress(pulay_assessment=...)`.
            pulay_assessment: dft_engine::PulayAssessmentMode::Off,
        };
        let runtime = runtime::Runtime::new(api::stepper(input(), request));
        let snapshot = runtime.snapshot();
        return Ok(Worker::Reference(Box::new(ReferenceSession {
            input: input(),
            runtime: Some(runtime),
            snapshot,
            delivered: None,
            electrostatic_potential: None,
        })));
    }
    let problem = ScfProblem::new(cell, atoms, refs, options.clone()).map_err(value_error)?;
    let session = ScfSession::new(
        problem,
        CompletionMode::RetainLast,
        ExecutionConfig::default(),
    )
    .map_err(value_error)?;
    Ok(Worker::Legacy(Box::new(session)))
}

type Job = Box<dyn FnOnce(&mut Worker<'_>) + Send>;
enum Command {
    Call(Job),
    SetEmbedding {
        embedding: Option<Box<dft_engine::EmbeddingConfig>>,
        reply: mpsc::Sender<PyResult<()>>,
    },
}

#[pyclass(name = "Session")]
struct Session {
    cell_rows_bohr: [[f64; 3]; 3],
    species: Vec<String>,
    positions_fractional: Vec<[f64; 3]>,
    pseudopotentials: BTreeMap<String, String>,
    force_options: ScfOptions,
    jobs: mpsc::Sender<Command>,
    volume: f64,
    reference: bool,
}
impl Session {
    fn worker_call<T: Send + 'static>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Worker) -> PyResult<T> + Send + 'static,
    ) -> PyResult<T> {
        py.detach(|| {
            let (tx, rx) = mpsc::channel();
            self.jobs
                .send(Command::Call(Box::new(move |s| {
                    let _ = tx.send(f(s));
                })))
                .map_err(|_| runtime_error("session worker stopped"))?;
            rx.recv()
                .map_err(|_| runtime_error("session worker failed"))?
        })
    }
    fn call<T: Send + 'static>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut ScfSession) -> PyResult<T> + Send + 'static,
    ) -> PyResult<T> {
        self.worker_call(py, move |s| match s {
            Worker::Legacy(s) => f(s),
            Worker::Reference(_) => unreachable!("driver fixed at construction"),
        })
    }
    fn reference_call<T: Send + 'static>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut ReferenceSession) -> PyResult<T> + Send + 'static,
    ) -> PyResult<T> {
        self.worker_call(py, move |s| match s {
            Worker::Reference(s) => f(s),
            Worker::Legacy(_) => unreachable!("driver fixed at construction"),
        })
    }
}
#[pymethods]
impl Session {
    #[new]
    #[pyo3(signature = (cell_rows_bohr, species, positions_fractional, pseudopotentials, options=None))]
    fn new(
        py: Python<'_>,
        cell_rows_bohr: [[f64; 3]; 3],
        species: Vec<String>,
        positions_fractional: Vec<[f64; 3]>,
        pseudopotentials: BTreeMap<String, String>,
        options: Option<&Options>,
    ) -> PyResult<Self> {
        if species.len() != positions_fractional.len() || species.is_empty() {
            return Err(value_error(
                "species and positions must have the same nonzero length",
            ));
        }
        let settings = options.cloned().unwrap_or_else(Options::default_options);
        let reference = !settings.reference_strict;
        let options = settings.engine()?;
        let points = kpoints::reduce_time_reversal(
            &kpoints::monkhorst_pack(settings.kgrid, [0.; 3]).map_err(value_error)?,
        )
        .map_err(value_error)?;
        let profile = if reference {
            Some(settings.profile()?)
        } else {
            None
        };
        let retained = (
            species.clone(),
            positions_fractional.clone(),
            pseudopotentials.clone(),
            options.clone(),
        );
        py.detach(move || {
            let (jobs, requests) = mpsc::channel::<Command>();
            let (ready, response) = mpsc::channel();
            std::thread::Builder::new()
                .name("baandi-session".into())
                .spawn(move || {
                    let setup = || -> PyResult<_> {
                        let cell =
                            Cell::from_user_rows_bohr(cell_rows_bohr).map_err(value_error)?;
                        let volume = cell.volume_bohr3();
                        let atoms: Vec<_> = species
                            .into_iter()
                            .zip(positions_fractional)
                            .map(|(s, p)| Atom::new(s, p))
                            .collect();
                        let potentials: Vec<_> = pseudopotentials
                            .iter()
                            .map(|(s, text)| {
                                parse_upf(text).map(|p| (s.clone(), p)).map_err(value_error)
                            })
                            .collect::<PyResult<_>>()?;
                        Ok((cell, volume, atoms, potentials))
                    };
                    let (cell, volume, atoms, potentials) = match setup() {
                        Ok(inputs) => inputs,
                        Err(e) => {
                            let _ = ready.send(Err(e));
                            return;
                        }
                    };
                    let refs: Vec<_> = potentials
                        .iter()
                        .map(|(s, p)| SpeciesPotential {
                            label: s,
                            potential: p,
                        })
                        .collect();
                    let mut options = options;
                    let mut init_reply = Some(ready);
                    let mut set_reply: Option<mpsc::Sender<PyResult<()>>> = None;
                    let mut prev_embedding: Option<Option<Box<dft_engine::EmbeddingConfig>>> = None;
                    'outer: loop {
                        let next_update =
                            match build_worker(&cell, &atoms, &refs, &options, profile, &points) {
                                Ok(mut session) => {
                                    let _ = prev_embedding.take();
                                    if let Some(tx) = init_reply.take()
                                        && tx.send(Ok(volume)).is_err()
                                    {
                                        break 'outer;
                                    }
                                    if let Some(tx) = set_reply.take() {
                                        let _ = tx.send(Ok(()));
                                    }
                                    let mut update = None;
                                    while let Ok(cmd) = requests.recv() {
                                        match cmd {
                                            Command::Call(job) => job(&mut session),
                                            Command::SetEmbedding { embedding, reply } => {
                                                update = Some((embedding, reply));
                                                break;
                                            }
                                        }
                                    }
                                    Ok(update)
                                }
                                Err(e) => Err(e),
                            };
                        match next_update {
                            Ok(Some((embedding, reply))) => {
                                prev_embedding =
                                    Some(std::mem::replace(&mut options.embedding, embedding));
                                set_reply = Some(reply);
                                continue 'outer;
                            }
                            Ok(None) => break 'outer,
                            Err(err) => {
                                if let Some(tx) = init_reply.take() {
                                    let _ = tx.send(Err(err));
                                    break 'outer;
                                }
                                if let Some(tx) = set_reply.take() {
                                    let _ = tx.send(Err(err));
                                }
                                if let Some(prev) = prev_embedding.take() {
                                    options.embedding = prev;
                                    continue 'outer;
                                }
                                break 'outer;
                            }
                        }
                    }
                })
                .map_err(runtime_error)?;
            let volume = response
                .recv()
                .map_err(|_| runtime_error("session setup worker failed"))??;
            Ok(Self {
                jobs,
                volume,
                reference,
                cell_rows_bohr,
                species: retained.0,
                positions_fractional: retained.1,
                pseudopotentials: retained.2,
                force_options: retained.3,
            })
        })
    }
    /// Update MM charges and/or DFT-CES(2) 3D grids in-process without re-parsing
    /// pseudopotentials, resetting the session to `Created` for the next SCF run.
    #[pyo3(signature = (mm_charges=None, rho_mm_grid=None, v_pauli_grid=None, ewald_eta=None))]
    fn set_embedding(
        &mut self,
        py: Python<'_>,
        mm_charges: Option<Vec<MmChargeTuple>>,
        rho_mm_grid: Option<GridTuple>,
        v_pauli_grid: Option<GridTuple>,
        ewald_eta: Option<f64>,
    ) -> PyResult<()> {
        let embedding = build_embedding_config(
            mm_charges.as_deref(),
            rho_mm_grid.as_ref(),
            v_pauli_grid.as_ref(),
            ewald_eta,
        )?;
        if !self.reference && embedding.is_some() {
            return Err(value_error(
                "embedding requires the reference driver (reference_strict = False)",
            ));
        }
        let retained_embedding = embedding.clone();
        py.detach(|| {
            let (tx, rx) = mpsc::channel();
            self.jobs
                .send(Command::SetEmbedding {
                    embedding,
                    reply: tx,
                })
                .map_err(|_| runtime_error("session worker stopped"))?;
            rx.recv()
                .map_err(|_| runtime_error("session worker failed"))?
        })?;
        self.force_options.embedding = retained_embedding;
        Ok(())
    }
    /// Convenience wrapper around `set_embedding` for updating classical MM charge sites.
    #[pyo3(signature = (mm_charges=None, ewald_eta=None))]
    fn set_mm_charges(
        &mut self,
        py: Python<'_>,
        mm_charges: Option<Vec<MmChargeTuple>>,
        ewald_eta: Option<f64>,
    ) -> PyResult<()> {
        self.set_embedding(py, mm_charges, None, None, ewald_eta)
    }
    fn initialize(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.reference {
            return self.reference_call(py, |s| s.initialize());
        }
        self.call(py, |s| s.initialize().map_err(runtime_error))
    }
    /// Perform one reference map (ordinary, verification or retry); legacy
    /// sessions perform one legacy iteration. Never changes solver policy.
    fn step(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.reference {
            return Ok(Py::new(py, self.reference_call(py, |s| s.step())?)?.into_any());
        }
        let status = self.call(py, |s| {
            s.step()
                .map(|r| format!("{:?}", r.status))
                .map_err(runtime_error)
        })?;
        Ok(status.into_pyobject(py)?.unbind().into_any())
    }
    fn run(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.reference {
            return self.reference_call(py, |s| s.run());
        }
        self.call(py, |s| {
            if s.snapshot().status == StepStatus::Created {
                s.initialize().map_err(runtime_error)?;
            }
            while s.snapshot().status == StepStatus::Ready {
                s.step().map_err(runtime_error)?;
            }
            if s.snapshot().status == StepStatus::Failed {
                return Err(runtime_error("SCF failed"));
            }
            Ok(())
        })
    }
    #[getter]
    fn status(&self, py: Python<'_>) -> PyResult<String> {
        if self.reference {
            return self.reference_call(py, |s| Ok(format!("{:?}", s.snapshot.state)));
        }
        self.call(py, |s| Ok(format!("{:?}", s.snapshot().status)))
    }
    #[getter]
    fn iteration(&self, py: Python<'_>) -> PyResult<usize> {
        if self.reference {
            return self
                .reference_call(py, |s| Ok(s.snapshot.last_step.map_or(0, |r| r.iteration)));
        }
        self.call(py, |s| Ok(s.snapshot().iteration))
    }
    #[pyo3(signature = (include_electrostatic_potential=false, include_forces=false))]
    fn result(
        &self,
        py: Python<'_>,
        include_electrostatic_potential: bool,
        include_forces: bool,
    ) -> PyResult<ResultView> {
        if self.reference {
            return self.reference_call(py, move |s| {
                let mm_forces = if include_forces {
                    s.derivatives(None)?
                        .forces
                        .as_ref()
                        .and_then(|f| f.mm_forces.clone())
                } else {
                    s.delivered
                        .as_ref()
                        .and_then(|d| d.derivatives.forces.as_ref())
                        .and_then(|f| f.mm_forces.clone())
                };
                let (
                    converged,
                    energy_hartree,
                    eigenvalues_hartree,
                    charge_electrons,
                    iterations,
                    grid_dims,
                    density,
                    embedding_energy,
                    has_ces_grid,
                ) = {
                    let o = s.outcome()?;
                    let shape = o.result.density.shape();
                    if shape.len() != 3 {
                        return Err(runtime_error("invalid density grid shape"));
                    }
                    let grid_dims = [shape[0], shape[1], shape[2]];
                    let density = o.result.density.iter().copied().collect();
                    let embedding_energy = o
                        .result
                        .energy
                        .embedding
                        .map(|e| (e.el_mm_ha, e.ion_mm_ha, e.pauli_ha, e.total_ha));
                    let has_ces_grid = s
                        .input
                        .options
                        .embedding
                        .as_ref()
                        .is_some_and(|e| e.ces_grid.is_some());
                    (
                        o.converged,
                        o.result.total_hartree(),
                        o.result.eigenvalues.clone(),
                        o.result.charge,
                        o.result.history.len(),
                        grid_dims,
                        density,
                        embedding_energy,
                        has_ces_grid,
                    )
                };
                let electrostatic_potential_ha_per_e =
                    if include_electrostatic_potential || (has_ces_grid && converged) {
                        Some(s.electrostatic_potential()?.1)
                    } else {
                        s.electrostatic_potential.clone()
                    };
                Ok(ResultView {
                    converged,
                    energy_hartree,
                    eigenvalues_hartree,
                    charge_electrons,
                    iterations,
                    grid_dims,
                    density,
                    mm_forces,
                    embedding_energy,
                    electrostatic_potential_ha_per_e,
                })
            });
        }
        let rows = self.cell_rows_bohr;
        let species = self.species.clone();
        let positions = self.positions_fractional.clone();
        let potentials = self.pseudopotentials.clone();
        let options = self.force_options.clone();
        self.call(py, move |s| {
            let o = s.result().ok_or_else(|| {
                runtime_error("terminal result not available; initialize and step or run first")
            })?;
            let shape = o.result.density.shape();
            if shape.len() != 3 {
                return Err(runtime_error("invalid density grid shape"));
            }
            let grid_dims = [shape[0], shape[1], shape[2]];
            let density = o.result.density.iter().copied().collect();
            let embedding_energy = o
                .result
                .energy
                .embedding
                .map(|e| (e.el_mm_ha, e.ion_mm_ha, e.pauli_ha, e.total_ha));
            let electrostatic_potential_ha_per_e = if include_electrostatic_potential {
                let cell = Cell::from_user_rows_bohr(rows).map_err(value_error)?;
                let atoms: Vec<_> = species
                    .into_iter()
                    .zip(positions)
                    .map(|(sp, p)| Atom::new(sp, p))
                    .collect();
                let parsed: Vec<_> = potentials
                    .iter()
                    .map(|(sp, t)| parse_upf(t).map(|p| (sp, p)).map_err(value_error))
                    .collect::<PyResult<_>>()?;
                let refs: Vec<_> = parsed
                    .iter()
                    .map(|(sp, p)| SpeciesPotential {
                        label: sp,
                        potential: p,
                    })
                    .collect();
                Some(compute_electrostatic_potential_ha_per_e(
                    &cell, &atoms, &refs, &options, &o.result,
                )?)
            } else {
                None
            };
            Ok(ResultView {
                converged: o.converged,
                energy_hartree: o.result.total_hartree(),
                eigenvalues_hartree: o.result.eigenvalues.clone(),
                charge_electrons: o.result.charge,
                iterations: s.snapshot().iteration,
                grid_dims,
                density,
                mm_forces: None,
                embedding_energy,
                electrostatic_potential_ha_per_e,
            })
        })
    }
    /// Zero-mean QM electrostatic potential `phi_QM = -(V_H + V_ion^loc - mean(V_ion^loc))`
    /// in Ha / (+1e), strictly excluding `V_xc`, returned as `(grid_dims, flat_c_order)`.
    fn electrostatic_potential(&self, py: Python<'_>) -> PyResult<([usize; 3], Vec<f64>)> {
        if self.reference {
            return self.reference_call(py, |s| s.electrostatic_potential());
        }
        let rows = self.cell_rows_bohr;
        let species = self.species.clone();
        let positions = self.positions_fractional.clone();
        let potentials = self.pseudopotentials.clone();
        let options = self.force_options.clone();
        self.call(py, move |s| {
            let outcome = s.result().ok_or_else(|| {
                runtime_error("electrostatic potential requires a terminal result; run first")
            })?;
            let shape = outcome.result.density.shape();
            if shape.len() != 3 {
                return Err(runtime_error("invalid density grid shape"));
            }
            let dims = [shape[0], shape[1], shape[2]];
            let cell = Cell::from_user_rows_bohr(rows).map_err(value_error)?;
            let atoms: Vec<_> = species
                .into_iter()
                .zip(positions)
                .map(|(sp, p)| Atom::new(sp, p))
                .collect();
            let parsed: Vec<_> = potentials
                .iter()
                .map(|(sp, t)| parse_upf(t).map(|p| (sp, p)).map_err(value_error))
                .collect::<PyResult<_>>()?;
            let refs: Vec<_> = parsed
                .iter()
                .map(|(sp, p)| SpeciesPotential {
                    label: sp,
                    potential: p,
                })
                .collect();
            let phi = compute_electrostatic_potential_ha_per_e(
                &cell,
                &atoms,
                &refs,
                &options,
                &outcome.result,
            )?;
            Ok((dims, phi))
        })
    }
    /// Analytic Cartesian forces on classical MM charge sites (Ha/Bohr), or `None`
    /// when no MM charges are active. Reuses deferred force evaluation with `forces()`.
    fn mm_forces(&self, py: Python<'_>) -> PyResult<Option<Vec<[f64; 3]>>> {
        if self.reference {
            return self.reference_call(py, |s| {
                Ok(s.derivatives(None)?
                    .forces
                    .as_ref()
                    .and_then(|f| f.mm_forces.clone()))
            });
        }
        Ok(None)
    }
    /// Cartesian forces in input atom order, Ha/Bohr. Reference delivery uses
    /// the facade verification contract, including explicit verify=False opt-out.
    /// Legacy delivery requires its strict certificate or passed verification.
    fn forces(&self, py: Python<'_>) -> PyResult<Vec<[f64; 3]>> {
        if self.reference {
            return self.reference_call(py, |s| {
                Ok(s.derivatives(None)?
                    .forces
                    .as_ref()
                    .expect("requested forces")
                    .values
                    .clone())
            });
        }
        let rows = self.cell_rows_bohr;
        let species = self.species.clone();
        let positions = self.positions_fractional.clone();
        let potentials = self.pseudopotentials.clone();
        let options = self.force_options.clone();
        self.call(py, move |s| {
            let outcome = s
                .result()
                .ok_or_else(|| runtime_error("forces require a converged result"))?;
            let cell = Cell::from_user_rows_bohr(rows).map_err(value_error)?;
            let atoms: Vec<_> = species
                .into_iter()
                .zip(positions)
                .map(|(s, p)| Atom::new(s, p))
                .collect();
            let parsed: Vec<_> = potentials
                .iter()
                .map(|(s, t)| parse_upf(t).map(|p| (s, p)).map_err(value_error))
                .collect::<PyResult<_>>()?;
            let refs: Vec<_> = parsed
                .iter()
                .map(|(s, p)| SpeciesPotential {
                    label: s,
                    potential: p,
                })
                .collect();
            dft_engine::forces::forces(&dft_engine::forces::ForceState {
                cell: &cell,
                atoms: &atoms,
                potentials: &refs,
                options: &options,
                electronic: dft_engine::forces::ElectronicState::Fixed(&outcome.result),
                density_floor: None,
                symmetry: &[],
            })
            .map(|r| r.values)
            .map_err(runtime_error)
        })
    }
    /// Tensile-positive Cartesian stress, Ha/Bohr^3; frozen Miller set. Uses
    /// the same delivery contract as forces, at a threshold of at most
    /// `StandardProfile::STRESS_THRESHOLD_HA` (5e-11 Ha, the stress class; the
    /// CLI default for stress inputs, ADR 0043 ONEPATH-2/4).
    /// `pulay_assessment=True` also runs the isotropic cutoff-derivative Pulay
    /// assessment (three extra SCFs, warning only; the tensor is identical),
    /// default False (PULAY-OPTIN, 2026-11-26). A reference session evaluates
    /// its stress once; a later call with the other setting raises.
    #[pyo3(signature = (pulay_assessment=false))]
    fn stress(&self, py: Python<'_>, pulay_assessment: bool) -> PyResult<[[f64; 3]; 3]> {
        if self.force_options.embedding.is_some() {
            return Err(value_error(
                "stress is unavailable when embedding is active (ADR 0064)",
            ));
        }
        let mode = if pulay_assessment {
            dft_engine::PulayAssessmentMode::CutoffScan
        } else {
            dft_engine::PulayAssessmentMode::Off
        };
        if let Some(p) = self.force_options.standard
            && p.threshold_ha > dft_engine::StandardProfile::STRESS_THRESHOLD_HA
        {
            return Err(value_error(format!(
                "stress needs Options.standard_threshold_ha <= {:e} Ha (the stress class, ADR 0043 ONEPATH-2); this session ran at {:e} Ha; set it before creating the session",
                dft_engine::StandardProfile::STRESS_THRESHOLD_HA,
                p.threshold_ha
            )));
        }
        if self.reference {
            let (values, pulay) = self.reference_call(py, move |s| {
                let r = s
                    .derivatives(Some(mode))?
                    .stress
                    .as_ref()
                    .expect("requested stress");
                Ok((
                    r.values,
                    r.pulay
                        .as_ref()
                        .map(|p| (p.correction, p.uncertainty, p.warning)),
                ))
            })?;
            warn_pulay(py, pulay)?;
            return Ok(values);
        }
        let rows = self.cell_rows_bohr;
        let species = self.species.clone();
        let positions = self.positions_fractional.clone();
        let potentials = self.pseudopotentials.clone();
        let options = self.force_options.clone();
        let (values, pulay) = self.call(py, move |s| {
            let outcome = s
                .result()
                .ok_or_else(|| runtime_error("stress requires a converged result"))?;
            let cell = Cell::from_user_rows_bohr(rows).map_err(value_error)?;
            let atoms: Vec<_> = species
                .into_iter()
                .zip(positions)
                .map(|(s, p)| Atom::new(s, p))
                .collect();
            let parsed: Vec<_> = potentials
                .iter()
                .map(|(s, t)| parse_upf(t).map(|p| (s, p)).map_err(value_error))
                .collect::<PyResult<_>>()?;
            let refs: Vec<_> = parsed
                .iter()
                .map(|(s, p)| SpeciesPotential {
                    label: s,
                    potential: p,
                })
                .collect();
            dft_engine::stress::stress_with(
                &dft_engine::forces::ForceState {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &refs,
                    options: &options,
                    electronic: dft_engine::forces::ElectronicState::Fixed(&outcome.result),
                    density_floor: None,
                    symmetry: &[],
                },
                None,
                mode,
            )
            .map(|r| {
                (
                    r.values,
                    r.pulay.map(|p| (p.correction, p.uncertainty, p.warning)),
                )
            })
            .map_err(runtime_error)
        })?;
        warn_pulay(py, pulay)?;
        Ok(values)
    }
    /// Owned density values in ndarray iteration order, Bohr^-3, with grid shape.
    /// Copying is explicit and outside SCF maps. Reference requires delivery.
    fn density(&self, py: Python<'_>) -> PyResult<(Vec<usize>, Vec<f64>)> {
        if self.reference {
            return self.reference_call(py, |s| {
                let d = &s.outcome()?.result.density;
                Ok((d.shape().to_vec(), d.iter().copied().collect()))
            });
        }
        self.call(py, |s| {
            let d = s
                .density()
                .ok_or_else(|| runtime_error("density unavailable before initialization"))?;
            Ok((d.shape().to_vec(), d.iter().copied().collect()))
        })
    }
    /// (shape, minimum, maximum, mean [Bohr^-3], integrated electrons).
    fn density_summary(&self, py: Python<'_>) -> PyResult<(Vec<usize>, f64, f64, f64, f64)> {
        let volume = self.volume;
        if self.reference {
            return self.reference_call(py, move |s| {
                let d = &s.outcome()?.result.density;
                let mean = d.iter().sum::<f64>() / d.len() as f64;
                Ok((
                    d.shape().to_vec(),
                    d.iter().copied().fold(f64::INFINITY, f64::min),
                    d.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    mean,
                    mean * volume,
                ))
            });
        }
        self.call(py, move |s| {
            let d = s
                .density()
                .ok_or_else(|| runtime_error("density unavailable before initialization"))?;
            let mean = d.iter().sum::<f64>() / d.len() as f64;
            Ok((
                d.shape().to_vec(),
                d.iter().copied().fold(f64::INFINITY, f64::min),
                d.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                mean,
                mean * volume,
            ))
        })
    }
}

fn warn_pulay(py: Python<'_>, pulay: Option<(f64, f64, bool)>) -> PyResult<()> {
    if let Some((correction, uncertainty, true)) = pulay {
        py.import("warnings")?.call_method1("warn", (format!("Frozen-Miller stress is not cutoff converged: isotropic Pulay estimate {correction:e} +/- {uncertainty:e} Ha/Bohr^3 exceeds 1e-5 or sampled shells are unresolved; increase cutoff"),))?;
    }
    Ok(())
}

/// Use precisely the CLI's conversion operation, not ASE's CODATA constants.
#[pyfunction]
fn hartree_to_ev(value: f64) -> f64 {
    dft_units::from_hartree(value, dft_units::EnergyUnit::ElectronVolt)
}

#[pyfunction]
fn angstrom_to_bohr(value: f64) -> f64 {
    dft_units::Bohr::from(dft_units::Angstrom(value)).0
}

#[pymodule]
fn _baandi(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hartree_to_ev, m)?)?;
    m.add_function(wrap_pyfunction!(angstrom_to_bohr, m)?)?;
    m.add_class::<Options>()?;
    m.add_class::<Session>()?;
    m.add_class::<ResultView>()?;
    m.add_class::<StepView>()?;
    Ok(())
}
