//! Fixed-cell native Born-Oppenheimer molecular dynamics CLI driver (Phase 1A: NVE).
//!
//! File I/O, restart persistence, CSV/extxyz/JSON trajectory output, and input
//! parsing live strictly here; numerical integration stays pure in `dft_engine::md`.

use crate::{
    config::{Config, SymmetryMode},
    run::{RunError, sha256},
};
use dft_engine::{
    ionic::{NcPurePwConfig, NcPurePwEvaluator},
    md::{
        InitialVelocities, MD_RESTART_VERSION, MdDriver, MdEnsemble, MdFrame, MdRestart,
        MdSettings, MdState, MdSummary,
    },
    model::{SpeciesPotential, Verification},
};
use dft_geometry::{Atom, Cell};
use dft_units::{
    BOHR_IN_ANGSTROM, HARTREE_IN_EV,
    dynamics::{au_to_fs, bohr_per_au_to_ang_per_fs, ha_per_bohr_to_ev_per_ang},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write as _, fs, io::Write as _, path::Path};

/// Thermodynamic ensemble selector for `[bomd]` / native `[md]`.
///
/// Phase 1A supports microcanonical `nve` only; unknown variants fail closed at parse time.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Ensemble {
    #[default]
    Nve,
}

impl Ensemble {
    pub fn to_engine(self) -> MdEnsemble {
        match self {
            Self::Nve => MdEnsemble::Nve,
        }
    }
}

/// Initial nuclear velocity mode for `[bomd]` / native `[md]`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InitialVelocityMode {
    #[default]
    Zero,
    MaxwellBoltzmann,
    ExplicitBohrPerAu,
    ExplicitAngPerFs,
}

/// User-facing TOML configuration for `[md.bomd]` native fixed-cell Born-Oppenheimer MD.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BomdConfig {
    /// Thermodynamic ensemble (`"nve"` in Phase 1A).
    pub ensemble: Ensemble,
    /// Integration time step in femtoseconds (must be finite and `> 0`).
    pub dt_fs: f64,
    /// Number of Velocity Verlet propagation steps (total frames = `steps + 1`).
    pub steps: usize,
    /// Initial velocity preparation mode.
    pub initial_velocities: InitialVelocityMode,
    /// Target temperature in Kelvin (required for `initial_velocities = "maxwell_boltzmann"`).
    pub temperature_k: Option<f64>,
    /// Deterministic PRNG seed for `maxwell_boltzmann` initialization (default `0`).
    pub seed: Option<u64>,
    /// Explicit per-atom Cartesian velocities for `explicit_bohr_per_au` or `explicit_ang_per_fs`.
    pub velocities: Option<Vec<[f64; 3]>>,
    /// Remove net center-of-mass linear momentum at initialization (for `N > 1`)
    /// and use `dof = 3N - 3` for instantaneous kinetic temperature.
    pub remove_com_momentum: bool,
    /// Reuse the previous step's electronic [`IonicSeed`] to warm-start the next SCF.
    pub warm_start: bool,
    /// Explicit per-species atomic mass overrides in unified atomic mass units (`u` / amu).
    pub mass_overrides_amu: BTreeMap<String, f64>,
}

impl Default for BomdConfig {
    fn default() -> Self {
        Self {
            ensemble: Ensemble::Nve,
            dt_fs: 1.0,
            steps: 100,
            initial_velocities: InitialVelocityMode::Zero,
            temperature_k: None,
            seed: None,
            velocities: None,
            remove_com_momentum: true,
            warm_start: true,
            mass_overrides_amu: BTreeMap::new(),
        }
    }
}

impl BomdConfig {
    /// Validate and lower CLI settings into pure engine [`MdSettings`].
    pub fn to_engine_settings(&self, n_atoms: usize) -> Result<MdSettings, RunError> {
        let initial_velocities = match self.initial_velocities {
            InitialVelocityMode::Zero => {
                if self.temperature_k.is_some() || self.velocities.is_some() {
                    return Err(error(
                        1,
                        "md: initial_velocities = \"zero\" cannot be combined with temperature_k or velocities",
                    ));
                }
                InitialVelocities::Zero
            }
            InitialVelocityMode::MaxwellBoltzmann => {
                if self.velocities.is_some() {
                    return Err(error(
                        1,
                        "md: initial_velocities = \"maxwell_boltzmann\" cannot specify explicit velocities",
                    ));
                }
                let temperature_k = self.temperature_k.ok_or_else(|| {
                    error(
                        1,
                        "md: initial_velocities = \"maxwell_boltzmann\" requires temperature_k",
                    )
                })?;
                InitialVelocities::MaxwellBoltzmann {
                    temperature_k,
                    seed: self.seed.unwrap_or(0),
                    remove_com_momentum: self.remove_com_momentum,
                }
            }
            InitialVelocityMode::ExplicitBohrPerAu => {
                if self.temperature_k.is_some() {
                    return Err(error(
                        1,
                        "md: explicit velocities cannot be combined with temperature_k",
                    ));
                }
                let v = self.velocities.clone().ok_or_else(|| {
                    error(
                        1,
                        "md: initial_velocities = \"explicit_bohr_per_au\" requires velocities",
                    )
                })?;
                InitialVelocities::ExplicitBohrPerAu(v)
            }
            InitialVelocityMode::ExplicitAngPerFs => {
                if self.temperature_k.is_some() {
                    return Err(error(
                        1,
                        "md: explicit velocities cannot be combined with temperature_k",
                    ));
                }
                let v = self.velocities.clone().ok_or_else(|| {
                    error(
                        1,
                        "md: initial_velocities = \"explicit_ang_per_fs\" requires velocities",
                    )
                })?;
                InitialVelocities::ExplicitAngPerFs(v)
            }
        };
        let settings = MdSettings {
            dt_fs: self.dt_fs,
            steps: self.steps,
            ensemble: self.ensemble.to_engine(),
            initial_velocities,
            remove_com_momentum: self.remove_com_momentum,
            warm_start: self.warm_start,
            mass_overrides_amu: self.mass_overrides_amu.clone(),
        };
        settings
            .validate(n_atoms)
            .map_err(crate::run::engine_error)?;
        Ok(settings)
    }
}

fn error(code: u8, cause: impl std::fmt::Display) -> RunError {
    RunError {
        code,
        cause: cause.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Bit-exact JSON persistence DTOs (matching relax.rs conventions)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MdStateRecord {
    step: usize,
    time_au: f64,
    unwrapped_positions_bohr: Vec<[f64; 3]>,
    fractional_positions: Vec<[f64; 3]>,
    velocities_bohr_per_au: Vec<[f64; 3]>,
    forces_ha_bohr: Vec<[f64; 3]>,
    masses_amu: Vec<f64>,
    potential_energy_ha: f64,
    kinetic_energy_ha: f64,
    total_energy_ha: f64,
    temperature_k: f64,
    com_momentum_au: [f64; 3],
    scf_iterations: usize,
    verified: bool,
    verification_coulomb_error_ha: Option<f64>,
}

impl From<&MdState> for MdStateRecord {
    fn from(s: &MdState) -> Self {
        Self {
            step: s.step,
            time_au: s.time_au,
            unwrapped_positions_bohr: s.unwrapped_positions_bohr.clone(),
            fractional_positions: s.fractional_positions.clone(),
            velocities_bohr_per_au: s.velocities_bohr_per_au.clone(),
            forces_ha_bohr: s.forces_ha_bohr.clone(),
            masses_amu: s.masses_amu.clone(),
            potential_energy_ha: s.potential_energy_ha,
            kinetic_energy_ha: s.kinetic_energy_ha,
            total_energy_ha: s.total_energy_ha,
            temperature_k: s.temperature_k,
            com_momentum_au: s.com_momentum_au,
            scf_iterations: s.scf_iterations,
            verified: s.verified,
            verification_coulomb_error_ha: s.verification_coulomb_error_ha,
        }
    }
}

impl From<MdStateRecord> for MdState {
    fn from(s: MdStateRecord) -> Self {
        Self {
            step: s.step,
            time_au: s.time_au,
            unwrapped_positions_bohr: s.unwrapped_positions_bohr,
            fractional_positions: s.fractional_positions,
            velocities_bohr_per_au: s.velocities_bohr_per_au,
            forces_ha_bohr: s.forces_ha_bohr,
            masses_amu: s.masses_amu,
            potential_energy_ha: s.potential_energy_ha,
            kinetic_energy_ha: s.kinetic_energy_ha,
            total_energy_ha: s.total_energy_ha,
            temperature_k: s.temperature_k,
            com_momentum_au: s.com_momentum_au,
            scf_iterations: s.scf_iterations,
            verified: s.verified,
            verification_coulomb_error_ha: s.verification_coulomb_error_ha,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MdFrameRecord {
    step: usize,
    time_au: f64,
    time_fs: f64,
    unwrapped_positions_bohr: Vec<[f64; 3]>,
    fractional_positions: Vec<[f64; 3]>,
    velocities_bohr_per_au: Vec<[f64; 3]>,
    forces_ha_bohr: Vec<[f64; 3]>,
    potential_energy_ha: f64,
    kinetic_energy_ha: f64,
    total_energy_ha: f64,
    energy_drift_ha: f64,
    temperature_k: f64,
    com_momentum_au: [f64; 3],
    scf_iterations: usize,
    verified: bool,
    verification_coulomb_error_ha: Option<f64>,
}

impl From<&MdFrame> for MdFrameRecord {
    fn from(f: &MdFrame) -> Self {
        Self {
            step: f.step,
            time_au: f.time_au,
            time_fs: f.time_fs,
            unwrapped_positions_bohr: f.unwrapped_positions_bohr.clone(),
            fractional_positions: f.fractional_positions.clone(),
            velocities_bohr_per_au: f.velocities_bohr_per_au.clone(),
            forces_ha_bohr: f.forces_ha_bohr.clone(),
            potential_energy_ha: f.potential_energy_ha,
            kinetic_energy_ha: f.kinetic_energy_ha,
            total_energy_ha: f.total_energy_ha,
            energy_drift_ha: f.energy_drift_ha,
            temperature_k: f.temperature_k,
            com_momentum_au: f.com_momentum_au,
            scf_iterations: f.scf_iterations,
            verified: f.verified,
            verification_coulomb_error_ha: f.verification_coulomb_error_ha,
        }
    }
}

impl From<&MdFrameRecord> for MdFrame {
    fn from(f: &MdFrameRecord) -> Self {
        Self {
            step: f.step,
            time_au: f.time_au,
            time_fs: f.time_fs,
            unwrapped_positions_bohr: f.unwrapped_positions_bohr.clone(),
            fractional_positions: f.fractional_positions.clone(),
            velocities_bohr_per_au: f.velocities_bohr_per_au.clone(),
            forces_ha_bohr: f.forces_ha_bohr.clone(),
            potential_energy_ha: f.potential_energy_ha,
            kinetic_energy_ha: f.kinetic_energy_ha,
            total_energy_ha: f.total_energy_ha,
            energy_drift_ha: f.energy_drift_ha,
            temperature_k: f.temperature_k,
            com_momentum_au: f.com_momentum_au,
            scf_iterations: f.scf_iterations,
            verified: f.verified,
            verification_coulomb_error_ha: f.verification_coulomb_error_ha,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RestartRecord {
    version: u32,
    identity_sha256: String,
    dt_au: f64,
    state: MdStateRecord,
    initial_total_energy_ha: f64,
    frames_completed: usize,
    frames: Vec<MdFrameRecord>,
    status: String,
}

impl RestartRecord {
    fn to_engine(&self) -> MdRestart {
        MdRestart {
            version: self.version,
            identity_sha256: self.identity_sha256.clone(),
            dt_au: self.dt_au,
            state: self.state.clone().into(),
            initial_total_energy_ha: self.initial_total_energy_ha,
            frames_completed: self.frames_completed,
        }
    }
}

// Decimal JSON parsing need not preserve binary64. Encode every floating state
// member as integer bits, matching `crates/dft-cli/src/relax.rs`.
fn bits(value: &mut Value, encode: bool) -> Result<(), RunError> {
    match value {
        Value::Number(n) if encode && n.is_f64() => {
            *value = json!({"f64_bits": n.as_f64().unwrap().to_bits()});
        }
        Value::Object(m) if !encode && m.contains_key("f64_bits") => {
            if m.len() != 1 {
                return Err(error(1, "md restart: invalid encoded float"));
            }
            let f = f64::from_bits(
                m["f64_bits"]
                    .as_u64()
                    .ok_or_else(|| error(1, "md restart: invalid float bits"))?,
            );
            if !f.is_finite() {
                return Err(error(1, "md restart: non-finite float"));
            }
            *value = json!(f);
        }
        Value::Object(m) => {
            for v in m.values_mut() {
                bits(v, encode)?;
            }
        }
        Value::Array(a) => {
            for v in a {
                bits(v, encode)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), RunError> {
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let write: std::io::Result<()> = (|| {
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::File::open(parent)?.sync_all()?;
        }
        Ok(())
    })();
    if write.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write.map_err(Into::into)
}

fn save_restart(path: &Path, record: &RestartRecord) -> Result<(), RunError> {
    let mut value = serde_json::to_value(record).map_err(|e| error(5, e))?;
    bits(&mut value, true)?;
    let payload = serde_json::to_string(&value).map_err(|e| error(5, e))?;
    let envelope = json!({
        "sha256": sha256(payload.as_bytes()),
        "payload": payload,
    });
    atomic_write(
        path,
        &serde_json::to_vec(&envelope).map_err(|e| error(5, e))?,
    )
}

fn load_restart(path: &Path) -> Result<RestartRecord, RunError> {
    if fs::metadata(path)?.len() > 512 * 1024 * 1024 {
        return Err(error(1, "md restart: file exceeds 512 MiB limit"));
    }
    let envelope: Value = serde_json::from_slice(&fs::read(path)?).map_err(|e| error(1, e))?;
    let payload = envelope["payload"]
        .as_str()
        .ok_or_else(|| error(1, "md restart: payload missing"))?;
    if envelope["sha256"].as_str() != Some(&sha256(payload.as_bytes())) {
        return Err(error(1, "md restart: checksum mismatch"));
    }
    let mut value: Value = serde_json::from_str(payload).map_err(|e| error(1, e))?;
    bits(&mut value, false)?;
    let record: RestartRecord = serde_json::from_value(value).map_err(|e| error(1, e))?;
    if record.version != MD_RESTART_VERSION
        || record.frames.is_empty()
        || record.frames.len() != record.frames_completed
    {
        return Err(error(1, "md restart: version or frame count mismatch"));
    }
    Ok(record)
}

// ---------------------------------------------------------------------------
// Output formatters (`md.csv` and `trajectory.extxyz`)
// ---------------------------------------------------------------------------

/// Format recorded trajectory frames as an Extended XYZ trajectory file.
///
/// Units:
/// - `Lattice` and `pos`: Angstrom
/// - `vel`: Angstrom / fs
/// - `forces`: eV / Angstrom
/// - `energy` (potential), `kinetic_energy`, `total_energy`: eV
/// - `temperature`: K
/// - `time`: fs
#[allow(clippy::needless_range_loop)]
pub fn format_extxyz(cell: &Cell, elements: &[&str], frames: &[MdFrame]) -> String {
    let lattice = cell.lattice_columns_bohr();
    let mut lat_entries = Vec::with_capacity(9);
    for j in 0..3 {
        for i in 0..3 {
            lat_entries.push(format!("{:.17e}", lattice[i][j] * BOHR_IN_ANGSTROM));
        }
    }
    let lattice_str = lat_entries.join(" ");
    let mut out = String::new();
    for frame in frames {
        writeln!(out, "{}", elements.len()).unwrap();
        writeln!(
            out,
            "Lattice=\"{lattice_str}\" Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3 energy={:.17e} kinetic_energy={:.17e} total_energy={:.17e} temperature={:.17e} time={:.17e} step={} pbc=\"T T T\"",
            frame.potential_energy_ha * HARTREE_IN_EV,
            frame.kinetic_energy_ha * HARTREE_IN_EV,
            frame.total_energy_ha * HARTREE_IN_EV,
            frame.temperature_k,
            frame.time_fs,
            frame.step,
        )
        .unwrap();
        for (((&el, pos), vel), force) in elements
            .iter()
            .zip(frame.unwrapped_positions_bohr.iter())
            .zip(frame.velocities_bohr_per_au.iter())
            .zip(frame.forces_ha_bohr.iter())
        {
            writeln!(
                out,
                "{el} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
                pos[0] * BOHR_IN_ANGSTROM,
                pos[1] * BOHR_IN_ANGSTROM,
                pos[2] * BOHR_IN_ANGSTROM,
                bohr_per_au_to_ang_per_fs(vel[0]),
                bohr_per_au_to_ang_per_fs(vel[1]),
                bohr_per_au_to_ang_per_fs(vel[2]),
                ha_per_bohr_to_ev_per_ang(force[0]),
                ha_per_bohr_to_ev_per_ang(force[1]),
                ha_per_bohr_to_ev_per_ang(force[2]),
            )
            .unwrap();
        }
    }
    out
}

/// Format recorded trajectory observables as a CSV table with explicit unit headers.
pub fn format_md_csv(frames: &[MdFrame]) -> String {
    let mut out = String::from(
        "step,time_fs,time_au,potential_energy_ha,kinetic_energy_ha,total_energy_ha,energy_drift_ha,potential_energy_ev,kinetic_energy_ev,total_energy_ev,temperature_k,com_px_au,com_py_au,com_pz_au,com_p_norm_au,scf_iterations,verified\n",
    );
    for f in frames {
        let p_norm = (f.com_momentum_au[0].powi(2)
            + f.com_momentum_au[1].powi(2)
            + f.com_momentum_au[2].powi(2))
        .sqrt();
        writeln!(
            out,
            "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{},{}",
            f.step,
            f.time_fs,
            f.time_au,
            f.potential_energy_ha,
            f.kinetic_energy_ha,
            f.total_energy_ha,
            f.energy_drift_ha,
            f.potential_energy_ha * HARTREE_IN_EV,
            f.kinetic_energy_ha * HARTREE_IN_EV,
            f.total_energy_ha * HARTREE_IN_EV,
            f.temperature_k,
            f.com_momentum_au[0],
            f.com_momentum_au[1],
            f.com_momentum_au[2],
            p_norm,
            f.scf_iterations,
            f.verified,
        )
        .unwrap();
    }
    out
}

// ---------------------------------------------------------------------------
// Standalone CLI entry points
// ---------------------------------------------------------------------------

fn extract_bomd_config_from_toml(text: &str) -> Result<BomdConfig, RunError> {
    let raw: toml::Value = toml::from_str(text).map_err(|e| error(1, e))?;
    if let Some(bomd) = raw.get("md").and_then(|m| m.get("bomd")) {
        return bomd
            .clone()
            .try_into::<BomdConfig>()
            .map_err(|e| error(1, format!("[md.bomd]: {e}")));
    }
    Ok(BomdConfig::default())
}

/// Run fixed-cell native Born-Oppenheimer MD from a BAANDI TOML input file.
///
/// Reads `[md.bomd]` (or defaults when omitted) and writes `restart.json`,
/// `results.json`, `md.csv`, and `trajectory.extxyz` atomically into `out`.
/// When `resume` is true, validates and continues from `out/restart.json`.
pub fn execute(input: &Path, out: &Path, resume: bool) -> Result<(), RunError> {
    let bytes = fs::read(input)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| error(1, e))?;
    let bomd_config = extract_bomd_config_from_toml(text)?;
    let config = Config::parse_at(text, input).map_err(|e| error(1, e))?;
    execute_parsed(input, &bytes, config, &bomd_config, out, resume)
}

/// Run fixed-cell native Born-Oppenheimer MD with an explicitly provided [`BomdConfig`].
pub fn execute_with_config(
    input: &Path,
    out: &Path,
    resume: bool,
    bomd_config: &BomdConfig,
) -> Result<(), RunError> {
    let bytes = fs::read(input)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| error(1, e))?;
    let config = Config::parse_at(text, input).map_err(|e| error(1, e))?;
    execute_parsed(input, &bytes, config, bomd_config, out, resume)
}

fn execute_parsed(
    input: &Path,
    input_bytes: &[u8],
    config: Config,
    md_config: &BomdConfig,
    out: &Path,
    resume: bool,
) -> Result<(), RunError> {
    if config.compat.reference() {
        return Err(error(1, crate::config::REFERENCE_SCOPE));
    }
    if config.symmetry.mode != SymmetryMode::Off {
        return Err(error(
            1,
            "md (Phase 1A): symmetry.mode must be \"off\" for native Born-Oppenheimer MD",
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
            "md (Phase 1A): unpolarized fixed occupations are required",
        ));
    }
    if config.dispersion.is_some()
        || config.solvation.is_some()
        || config.embedding.is_some()
        || config.mixed_basis.is_some()
        || config.hubbard.is_some()
        || config.dual_density_grid()
    {
        return Err(error(
            1,
            "md (Phase 1A): dispersion, solvation, embedding, mixed_basis, hubbard, and dual density grids are out of Phase 1 scope",
        ));
    }
    if crate::run_config::effective_xc_negative(&config, |n| std::env::var_os(n))
        .map_err(|e| error(1, e))?
        == "abs"
    {
        return Err(error(
            1,
            "md (Phase 1A): xc.negative_density = \"abs\" is unsupported for forces and native Born-Oppenheimer MD",
        ));
    }
    if config.pseudo.local_mesh().map_err(|e| error(1, e))? != dft_engine::LocalMesh::Baandi
        || config.pseudo.radial_even_rule().map_err(|e| error(1, e))?
            != dft_engine::RadialEvenRule::Simpson3_8
    {
        return Err(error(
            1,
            "md (Phase 1A): research pseudopotential conventions (pseudo.local_mesh / pseudo.radial_even_rule) are unsupported for forces and native Born-Oppenheimer MD",
        ));
    }

    let cell = config.cell().map_err(|e| error(1, e))?;
    let atoms: Vec<Atom> = config
        .system
        .atoms
        .iter()
        .map(|a| Atom::new(&a.species, a.fractional))
        .collect();
    let engine_settings = md_config.to_engine_settings(atoms.len())?;

    let mut identity_bytes = input_bytes.to_vec();
    let build_sha256 = sha256(&fs::read(std::env::current_exe()?)?);
    identity_bytes.extend(build_sha256.as_bytes());
    identity_bytes.extend(std::env::consts::ARCH.as_bytes());
    identity_bytes.extend(std::env::consts::OS.as_bytes());
    let md_cfg_bytes = serde_json::to_vec(md_config).map_err(|e| error(5, e))?;
    identity_bytes.extend(md_cfg_bytes);

    let mut potentials = Vec::new();
    let mut pp_hashes = serde_json::Map::new();
    let mut inputs = vec![fs::canonicalize(input)?];
    for (label, path) in &config.pseudopotentials {
        let resolved = input.parent().unwrap_or(Path::new(".")).join(path);
        let pp_bytes = fs::read(&resolved)?;
        let digest = sha256(&pp_bytes);
        identity_bytes.extend(digest.as_bytes());
        pp_hashes.insert(label.clone(), json!(digest));
        inputs.push(fs::canonicalize(&resolved)?);
        let pp = crate::config::preflight::scf_upf(
            std::str::from_utf8(&pp_bytes).map_err(|e| error(2, e))?,
        )
        .map_err(|e| error(2, e))?;
        if pp.class() != dft_upf::PseudopotentialClass::NormConserving {
            return Err(error(
                1,
                "md (Phase 1A): USPP/PAW pseudopotentials are out of Phase 1 scope; use norm-conserving pseudopotentials",
            ));
        }
        potentials.push((label.clone(), pp));
    }

    let upfs: Vec<_> = potentials.iter().map(|(_, p)| p).collect();
    let selection = crate::driver_select::select(
        &config,
        crate::driver_select::Mode::Classic,
        crate::driver_select::Command::Relax,
        &upfs,
    );
    if !selection.reference() {
        return Err(error(
            1,
            "md (Phase 1A): native Born-Oppenheimer MD requires the reference NC pure-PW SCF driver",
        ));
    }
    let opts = crate::run::options_for(&config, selection)?;
    if opts.verification != Verification::FixedPoint {
        return Err(error(
            1,
            "md (Phase 1A): fixed-point SCF verification must remain enabled (remove scf.verify = \"off\")",
        ));
    }
    let profile = crate::run::reference_profile(&config)?;
    let k_points = config.resolved_points().map_err(|e| error(1, e))?;

    let species_refs: Vec<SpeciesPotential<'_>> = potentials
        .iter()
        .map(|(label, potential)| SpeciesPotential { label, potential })
        .collect();
    let mut evaluator = NcPurePwEvaluator::new(
        &species_refs,
        NcPurePwConfig {
            options: opts,
            profile,
            k_points,
            save_ionic_seed: engine_settings.warm_start,
        },
    )
    .map_err(crate::run::engine_error)?;

    let identity = sha256(&identity_bytes);
    fs::create_dir_all(out)?;
    let output_names = [
        "restart.json",
        "results.json",
        "md.csv",
        "trajectory.extxyz",
    ];
    for name in output_names {
        let path = out.join(name);
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if !meta.is_file()
                || meta.file_type().is_symlink()
                || inputs.contains(&fs::canonicalize(&path)?)
            {
                return Err(error(5, "refusing nonregular output or input overwrite"));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(error(5, "refusing hard-linked output"));
                }
            }
            if !resume {
                return Err(error(
                    5,
                    "md outputs already exist; use a new directory or --resume",
                ));
            }
        }
    }

    let elements: Vec<&str> = atoms
        .iter()
        .map(|atom| {
            potentials
                .iter()
                .find(|(label, _)| label == &atom.species)
                .map_or(atom.species.as_str(), |(_, pp)| pp.element())
        })
        .collect();
    let provenance = json!({
        "input_sha256": sha256(input_bytes),
        "executable_sha256": build_sha256,
        "pseudopotentials_sha256": pp_hashes,
        "platform": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
    });

    let restart_path = out.join("restart.json");
    let (mut driver, mut frames): (MdDriver, Vec<MdFrame>) = if resume {
        let record = load_restart(&restart_path)?;
        let loaded_frames: Vec<MdFrame> = record.frames.iter().map(MdFrame::from).collect();
        let driver = MdDriver::from_restart(
            cell.clone(),
            &atoms,
            engine_settings.clone(),
            &identity,
            record.to_engine(),
        )
        .map_err(crate::run::engine_error)?;
        (driver, loaded_frames)
    } else {
        let driver = MdDriver::new(
            cell.clone(),
            &atoms,
            &species_refs,
            engine_settings.clone(),
            &mut evaluator,
            identity.clone(),
        )
        .map_err(crate::run::engine_error)?;
        let frame0 = driver.current_frame();
        (driver, vec![frame0])
    };

    let target_steps = engine_settings.steps;
    let initial_status = if driver.state().step >= target_steps {
        "completed"
    } else {
        "running"
    };
    publish_outputs(
        out,
        &restart_path,
        &driver,
        &frames,
        &elements,
        md_config,
        &provenance,
        initial_status,
    )?;

    while driver.state().step < target_steps {
        match driver.step_nve(&mut evaluator) {
            Ok(frame) => {
                frames.push(frame);
                let status = if driver.state().step >= target_steps {
                    "completed"
                } else {
                    "running"
                };
                publish_outputs(
                    out,
                    &restart_path,
                    &driver,
                    &frames,
                    &elements,
                    md_config,
                    &provenance,
                    status,
                )?;
            }
            Err(scf_err) => {
                // Transactional guarantee: `driver.state()` and `frames` remain at the
                // last good accepted step; re-publish `results.json` with status "failed"
                // while keeping `restart.json` intact for inspection or resumption.
                publish_outputs(
                    out,
                    &restart_path,
                    &driver,
                    &frames,
                    &elements,
                    md_config,
                    &provenance,
                    "failed",
                )?;
                return Err(crate::run::engine_error(scf_err));
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn publish_outputs(
    out: &Path,
    restart_path: &Path,
    driver: &MdDriver,
    frames: &[MdFrame],
    elements: &[&str],
    md_config: &BomdConfig,
    provenance: &Value,
    status: &str,
) -> Result<(), RunError> {
    let snap = driver.restart_snapshot();
    let frame_records: Vec<MdFrameRecord> = frames.iter().map(MdFrameRecord::from).collect();
    let restart_record = RestartRecord {
        version: snap.version,
        identity_sha256: snap.identity_sha256,
        dt_au: snap.dt_au,
        state: MdStateRecord::from(&snap.state),
        initial_total_energy_ha: snap.initial_total_energy_ha,
        frames_completed: snap.frames_completed,
        frames: frame_records.clone(),
        status: status.to_string(),
    };
    save_restart(restart_path, &restart_record)?;

    let csv = format_md_csv(frames);
    let extxyz = format_extxyz(driver.cell(), elements, frames);
    let summary = MdSummary::from_frames(frames).map_err(crate::run::engine_error)?;

    let results = json!({
        "schema_version": 1,
        "calculation_type": "bomd",
        "provenance": provenance,
        "md": {
            "status": status,
            "ensemble": driver.settings().ensemble.as_str(),
            "integrator": "velocity_verlet",
            "dt_fs": driver.settings().dt_fs,
            "dt_au": driver.dt_au(),
            "steps_requested": driver.settings().steps,
            "steps_completed": driver.state().step,
            "frames_completed": driver.frames_completed(),
            "elapsed_time_fs": au_to_fs(driver.state().time_au),
            "masses_amu": driver.state().masses_amu,
            "species": driver.species(),
            "elements": elements,
            "summary": {
                "initial_total_energy_ha": summary.initial_total_energy_ha,
                "final_total_energy_ha": summary.final_total_energy_ha,
                "max_abs_energy_drift_ha": summary.max_abs_energy_drift_ha,
                "rms_energy_drift_ha": summary.rms_energy_drift_ha,
                "mean_temperature_k": summary.mean_temperature_k,
                "max_com_momentum_norm_au": summary.max_com_momentum_norm_au,
            },
            "frames": frame_records,
            "settings": md_config,
        }
    });

    atomic_write(&out.join("md.csv"), csv.as_bytes())?;
    atomic_write(&out.join("trajectory.extxyz"), extxyz.as_bytes())?;
    atomic_write(
        &out.join("results.json"),
        &serde_json::to_vec_pretty(&results).map_err(|e| error(5, e))?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bomd_config_defaults_and_validation() {
        let cfg = BomdConfig::default();
        assert_eq!(cfg.ensemble, Ensemble::Nve);
        assert_eq!(cfg.initial_velocities, InitialVelocityMode::Zero);
        assert!(cfg.to_engine_settings(2).is_ok());

        // Reject unsupported ensemble at TOML parse time (fail closed).
        assert!(toml::from_str::<BomdConfig>("ensemble = \"nvt\"").is_err());
        assert!(toml::from_str::<BomdConfig>("unknown_key = 1").is_err());

        // Maxwell-Boltzmann requires temperature_k.
        let mb_missing: BomdConfig =
            toml::from_str("initial_velocities = \"maxwell_boltzmann\"").unwrap();
        assert!(mb_missing.to_engine_settings(2).is_err());

        let mb_ok: BomdConfig = toml::from_str(
            "dt_fs = 0.5\nsteps = 10\ninitial_velocities = \"maxwell_boltzmann\"\ntemperature_k = 300.0\nseed = 7",
        )
        .unwrap();
        assert!(mb_ok.to_engine_settings(2).is_ok());
    }

    #[test]
    fn formatters_emit_expected_headers_and_units() {
        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let frame = MdFrame {
            step: 0,
            time_au: 0.0,
            time_fs: 0.0,
            unwrapped_positions_bohr: vec![[1.0, 2.0, 3.0]],
            fractional_positions: vec![[0.1, 0.2, 0.3]],
            velocities_bohr_per_au: vec![[0.01, -0.02, 0.03]],
            forces_ha_bohr: vec![[0.1, -0.1, 0.2]],
            potential_energy_ha: -1.5,
            kinetic_energy_ha: 0.25,
            total_energy_ha: -1.25,
            energy_drift_ha: 0.0,
            temperature_k: 300.0,
            com_momentum_au: [0.0, 0.0, 0.0],
            scf_iterations: 5,
            verified: true,
            verification_coulomb_error_ha: Some(1.0e-13),
        };
        let xyz = format_extxyz(&cell, &["Si"], std::slice::from_ref(&frame));
        let lines: Vec<&str> = xyz.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "1");
        assert!(lines[1].contains("Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3"));
        assert!(lines[1].contains("energy="));
        assert!(lines[1].contains("pbc=\"T T T\""));
        assert!(lines[2].starts_with("Si "));

        let csv = format_md_csv(&[frame]);
        assert_eq!(csv.lines().count(), 2);
        assert!(csv.starts_with("step,time_fs,time_au,"));
    }

    #[test]
    fn execute_rejects_omitted_bomd_table_out_of_scope_guards() {
        let dir = std::env::temp_dir().join(format!("baandi-md-guards-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let base = r#"
[system]
name = "guard-test"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
[[system.atoms]]
species = "Si"
fractional = [0.0, 0.0, 0.0]
[pseudopotentials]
Si = "missing.upf"
[basis]
ecutwfc_ry = 8.0
kpoints = [[0.0, 0.0, 0.0]]
"#;
        let cases = [
            (
                "xc_neg_abs",
                "[xc]\nfunctional = \"pbe\"\nnegative_density = \"abs\"\n",
                "negative_density",
            ),
            (
                "pseudo_local_mesh_qe_like",
                "[xc]\nfunctional = \"lda-pz\"\n[pseudo]\nlocal_mesh = \"qe_like\"\n",
                "pseudopotential conventions",
            ),
            (
                "pseudo_radial_rule",
                "[xc]\nfunctional = \"lda-pz\"\n[pseudo]\nradial_even_rule = \"simpson_quadratic_end\"\n",
                "pseudopotential conventions",
            ),
        ];
        for (name, extra, needle) in cases {
            let input_path = dir.join(format!("{name}.toml"));
            let out_dir = dir.join(format!("out-{name}"));
            fs::write(&input_path, format!("{base}{extra}")).unwrap();
            let err = execute(&input_path, &out_dir, false).unwrap_err();
            assert_eq!(err.code, 1, "{name}: expected exit code 1, got {err:?}");
            assert!(
                err.cause.contains(needle),
                "{name}: unexpected error message: {}",
                err.cause
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
