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
    /// Reuse the previous step's in-memory electronic [`IonicSeed`] to warm-start the next SCF.
    ///
    /// **Phase 1A nuclear-only restart contract:** `restart.json` persists nuclear state only
    /// (`IonicSeed` is not persisted across process restarts). With default `warm_start = true`,
    /// resuming via `--resume` runs a fresh (cold) SCF on the first resumed step and then reuses
    /// the electronic seed on subsequent steps. Bit-exact split-resume continuity is reserved
    /// strictly for qualified `warm_start = false` fixtures.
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

/// Maximum serialized byte size of the Phase 1A `restart.json` envelope (`512 MiB`).
///
/// Enforced symmetrically by both writer (before atomic replacement, preserving
/// the previous readable checkpoint on overflow) and reader (fail-closed before
/// JSON DOM deserialization).
pub const MAX_RESTART_BYTES: u64 = 512 * 1024 * 1024;

fn save_restart_with_limit(
    path: &Path,
    record: &RestartRecord,
    max_bytes: u64,
) -> Result<(), RunError> {
    let mut value = serde_json::to_value(record).map_err(|e| error(5, e))?;
    bits(&mut value, true)?;
    let payload = serde_json::to_string(&value).map_err(|e| error(5, e))?;
    let envelope = json!({
        "sha256": sha256(payload.as_bytes()),
        "payload": payload,
    });
    let encoded = serde_json::to_vec(&envelope).map_err(|e| error(5, e))?;
    let serialized_len = encoded.len() as u64;
    if serialized_len > max_bytes {
        return Err(error(
            5,
            format!(
                "md restart: serialized envelope is {serialized_len} bytes, exceeding the {max_bytes} byte limit; previous checkpoint preserved"
            ),
        ));
    }
    atomic_write(path, &encoded)
}

fn load_restart(path: &Path) -> Result<RestartRecord, RunError> {
    load_restart_with_limit(path, MAX_RESTART_BYTES)
}

fn load_restart_with_limit(path: &Path, max_bytes: u64) -> Result<RestartRecord, RunError> {
    let meta_len = fs::metadata(path)?.len();
    if meta_len > max_bytes {
        return Err(error(
            1,
            format!("md restart: file size {meta_len} bytes exceeds the {max_bytes} byte limit"),
        ));
    }
    let raw = fs::read(path)?;
    let raw_len = raw.len() as u64;
    if raw_len > max_bytes {
        return Err(error(
            1,
            format!("md restart: file size {raw_len} bytes exceeds the {max_bytes} byte limit"),
        ));
    }
    let envelope: Value = serde_json::from_slice(&raw).map_err(|e| error(1, e))?;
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
///
/// **Phase 1A nuclear-only restart contract:** When `resume` is true, validates
/// and continues from `out/restart.json`, which persists nuclear state only
/// (`IonicSeed` is not persisted across process restarts). With default
/// `warm_start = true`, the first resumed step runs a fresh (cold) SCF and then
/// reuses the electronic seed on subsequent steps; bit-exact split-resume
/// continuity is reserved strictly for qualified `warm_start = false` fixtures.
/// Both writer and reader enforce [`MAX_RESTART_BYTES`] (`512 MiB`) before atomic
/// replacement so an oversized checkpoint preserves the previous readable state.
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
    if config.hubbard.is_some() {
        return Err(error(
            1,
            "md: molecular dynamics with [hubbard] is unsupported (forces are DFTU-2)",
        ));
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
    publish_outputs_with_limit(
        out,
        restart_path,
        driver,
        frames,
        elements,
        md_config,
        provenance,
        status,
        MAX_RESTART_BYTES,
    )
}

#[allow(clippy::too_many_arguments)]
fn publish_outputs_with_limit(
    out: &Path,
    restart_path: &Path,
    driver: &MdDriver,
    frames: &[MdFrame],
    elements: &[&str],
    md_config: &BomdConfig,
    provenance: &Value,
    status: &str,
    max_restart_bytes: u64,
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
    save_restart_with_limit(restart_path, &restart_record, max_restart_bytes)?;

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

    struct HarmonicTestEvaluator;

    impl dft_engine::ionic::ForceEvaluator for HarmonicTestEvaluator {
        fn evaluate(
            &mut self,
            cell: &Cell,
            atoms: &[Atom],
            _seed: Option<&dft_engine::refscf::delivered::IonicSeed>,
        ) -> Result<dft_engine::ionic::IonicEvaluation, dft_engine::model::ScfError> {
            let center = [5.0, 5.0, 5.0];
            let k = 0.05;
            let mut energy = 0.0;
            let mut forces = Vec::with_capacity(atoms.len());
            for atom in atoms {
                let r = cell.fractional_to_cartesian_bohr(atom.fractional_position);
                let dr = [r[0] - center[0], r[1] - center[1], r[2] - center[2]];
                energy += 0.5 * k * (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
                forces.push([-k * dr[0], -k * dr[1], -k * dr[2]]);
            }
            Ok(dft_engine::ionic::IonicEvaluation {
                potential_energy_ha: energy,
                forces_ha_bohr: forces,
                scf_iterations: 3,
                verified: true,
                verification_coulomb_error_ha: Some(1.0e-13),
                density_residual: 0.0,
                seed: None,
            })
        }
    }

    fn serialized_envelope_len(record: &RestartRecord) -> u64 {
        let mut value = serde_json::to_value(record).unwrap();
        bits(&mut value, true).unwrap();
        let payload = serde_json::to_string(&value).unwrap();
        let envelope = json!({
            "sha256": sha256(payload.as_bytes()),
            "payload": payload,
        });
        serde_json::to_vec(&envelope).unwrap().len() as u64
    }

    fn assert_no_tmp_files(dir: &Path) {
        for entry in fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp-"),
                "unexpected temporary file left behind: {name}"
            );
        }
    }

    fn assert_state_record_bit_identical(a: &MdStateRecord, b: &MdStateRecord) {
        assert_eq!(a.step, b.step);
        assert_eq!(a.time_au.to_bits(), b.time_au.to_bits());
        assert_eq!(
            a.unwrapped_positions_bohr.len(),
            b.unwrapped_positions_bohr.len()
        );
        for (pa, pb) in a
            .unwrapped_positions_bohr
            .iter()
            .zip(&b.unwrapped_positions_bohr)
        {
            for k in 0..3 {
                assert_eq!(pa[k].to_bits(), pb[k].to_bits());
            }
        }
        for (fa, fb) in a.fractional_positions.iter().zip(&b.fractional_positions) {
            for k in 0..3 {
                assert_eq!(fa[k].to_bits(), fb[k].to_bits());
            }
        }
        for (va, vb) in a
            .velocities_bohr_per_au
            .iter()
            .zip(&b.velocities_bohr_per_au)
        {
            for k in 0..3 {
                assert_eq!(va[k].to_bits(), vb[k].to_bits());
            }
        }
        for (fa, fb) in a.forces_ha_bohr.iter().zip(&b.forces_ha_bohr) {
            for k in 0..3 {
                assert_eq!(fa[k].to_bits(), fb[k].to_bits());
            }
        }
        for (ma, mb) in a.masses_amu.iter().zip(&b.masses_amu) {
            assert_eq!(ma.to_bits(), mb.to_bits());
        }
        assert_eq!(
            a.potential_energy_ha.to_bits(),
            b.potential_energy_ha.to_bits()
        );
        assert_eq!(a.kinetic_energy_ha.to_bits(), b.kinetic_energy_ha.to_bits());
        assert_eq!(a.total_energy_ha.to_bits(), b.total_energy_ha.to_bits());
        assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits());
        for k in 0..3 {
            assert_eq!(
                a.com_momentum_au[k].to_bits(),
                b.com_momentum_au[k].to_bits()
            );
        }
        assert_eq!(a.scf_iterations, b.scf_iterations);
        assert_eq!(a.verified, b.verified);
        assert_eq!(
            a.verification_coulomb_error_ha.map(f64::to_bits),
            b.verification_coulomb_error_ha.map(f64::to_bits)
        );
    }

    fn assert_restart_record_bit_identical(a: &RestartRecord, b: &RestartRecord) {
        assert_eq!(a.version, b.version);
        assert_eq!(a.identity_sha256, b.identity_sha256);
        assert_eq!(a.dt_au.to_bits(), b.dt_au.to_bits());
        assert_eq!(
            a.initial_total_energy_ha.to_bits(),
            b.initial_total_energy_ha.to_bits()
        );
        assert_eq!(a.frames_completed, b.frames_completed);
        assert_eq!(a.status, b.status);
        assert_state_record_bit_identical(&a.state, &b.state);
        assert_eq!(a.frames.len(), b.frames.len());
        for (fa, fb) in a.frames.iter().zip(&b.frames) {
            assert_eq!(fa.step, fb.step);
            assert_eq!(fa.time_au.to_bits(), fb.time_au.to_bits());
            assert_eq!(fa.time_fs.to_bits(), fb.time_fs.to_bits());
            assert_eq!(
                fa.potential_energy_ha.to_bits(),
                fb.potential_energy_ha.to_bits()
            );
            assert_eq!(
                fa.kinetic_energy_ha.to_bits(),
                fb.kinetic_energy_ha.to_bits()
            );
            assert_eq!(fa.total_energy_ha.to_bits(), fb.total_energy_ha.to_bits());
            assert_eq!(fa.energy_drift_ha.to_bits(), fb.energy_drift_ha.to_bits());
            assert_eq!(fa.temperature_k.to_bits(), fb.temperature_k.to_bits());
            assert_eq!(fa.scf_iterations, fb.scf_iterations);
            assert_eq!(fa.verified, fb.verified);
            assert_eq!(
                fa.verification_coulomb_error_ha.map(f64::to_bits),
                fb.verification_coulomb_error_ha.map(f64::to_bits)
            );
        }
    }

    fn make_driver_and_steps() -> (MdDriver, MdFrame, MdDriver, Vec<MdFrame>) {
        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let settings = MdSettings {
            dt_fs: 0.5,
            steps: 2,
            ensemble: MdEnsemble::Nve,
            initial_velocities: InitialVelocities::ExplicitBohrPerAu(vec![[0.001, -0.0005, 0.0]]),
            remove_com_momentum: false,
            warm_start: false,
            mass_overrides_amu: BTreeMap::new(),
        };
        let mut eval0 = HarmonicTestEvaluator;
        let driver0 = MdDriver::new(
            cell.clone(),
            &atoms,
            &[],
            settings.clone(),
            &mut eval0,
            "limit-test-id".to_string(),
        )
        .unwrap();
        let frame0 = driver0.current_frame();

        let mut eval1 = HarmonicTestEvaluator;
        let mut driver1 = MdDriver::new(
            cell,
            &atoms,
            &[],
            settings,
            &mut eval1,
            "limit-test-id".to_string(),
        )
        .unwrap();
        let frame1 = driver1.step_nve(&mut eval1).unwrap();
        let frames1 = vec![frame0.clone(), frame1];
        (driver0, frame0, driver1, frames1)
    }

    fn make_restart_record(driver: &MdDriver, frames: &[MdFrame], status: &str) -> RestartRecord {
        let snap = driver.restart_snapshot();
        RestartRecord {
            version: snap.version,
            identity_sha256: snap.identity_sha256,
            dt_au: snap.dt_au,
            state: MdStateRecord::from(&snap.state),
            initial_total_energy_ha: snap.initial_total_energy_ha,
            frames_completed: snap.frames_completed,
            frames: frames.iter().map(MdFrameRecord::from).collect(),
            status: status.to_string(),
        }
    }

    #[test]
    fn restart_limit_exact_boundary_and_reader_off_by_one() {
        assert_eq!(MAX_RESTART_BYTES, 512 * 1024 * 1024);
        let dir =
            std::env::temp_dir().join(format!("baandi-md-limit-exact-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.json");

        let (driver0, frame0, _, _) = make_driver_and_steps();
        let record0 = make_restart_record(&driver0, std::slice::from_ref(&frame0), "running");
        let exact_len = serialized_envelope_len(&record0);

        // (a) Exact boundary: write succeeds and reopens bit-identically.
        save_restart_with_limit(&path, &record0, exact_len).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), exact_len);
        assert_no_tmp_files(&dir);
        let reopened = load_restart_with_limit(&path, exact_len).unwrap();
        assert_restart_record_bit_identical(&record0, &reopened);

        // (c) Reader off-by-one fails closed.
        let err = load_restart_with_limit(&path, exact_len - 1).unwrap_err();
        assert_eq!(err.code, 1);
        assert!(
            err.cause.contains(&exact_len.to_string())
                && err.cause.contains(&(exact_len - 1).to_string()),
            "unexpected reader error: {}",
            err.cause
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn restart_limit_oversized_write_preserves_previous_checkpoint() {
        let dir =
            std::env::temp_dir().join(format!("baandi-md-limit-preserve-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.json");

        let (driver0, frame0, driver1, frames1) = make_driver_and_steps();
        let record0 = make_restart_record(&driver0, std::slice::from_ref(&frame0), "running");
        let record1 = make_restart_record(&driver1, &frames1, "running");
        let len0 = serialized_envelope_len(&record0);
        let len1 = serialized_envelope_len(&record1);
        assert!(len1 > len0, "expected step-1 checkpoint to exceed step-0");

        // Write smaller valid step-0 checkpoint first.
        save_restart_with_limit(&path, &record0, len1 - 1).unwrap();
        let bytes0 = fs::read(&path).unwrap();

        // (b) Off-by-one oversized write fails BEFORE atomic replacement.
        let err = save_restart_with_limit(&path, &record1, len1 - 1).unwrap_err();
        assert_eq!(err.code, 5);
        assert!(
            err.cause.contains(&len1.to_string())
                && err.cause.contains(&(len1 - 1).to_string())
                && err.cause.contains("previous checkpoint preserved"),
            "unexpected writer error: {}",
            err.cause
        );
        assert_no_tmp_files(&dir);
        assert_eq!(
            fs::read(&path).unwrap(),
            bytes0,
            "previous step-0 restart.json must be preserved bit-for-bit"
        );
        let reopened = load_restart_with_limit(&path, len1 - 1).unwrap();
        assert_restart_record_bit_identical(&record0, &reopened);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn publish_outputs_with_limit_preserves_all_step_k_outputs_on_oversize() {
        let dir =
            std::env::temp_dir().join(format!("baandi-md-publish-limit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let restart_path = dir.join("restart.json");

        let (driver0, frame0, driver1, frames1) = make_driver_and_steps();
        let record1 = make_restart_record(&driver1, &frames1, "running");
        let len1 = serialized_envelope_len(&record1);
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 2,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": true});

        // Publish valid step-0 outputs first.
        publish_outputs_with_limit(
            &dir,
            &restart_path,
            &driver0,
            std::slice::from_ref(&frame0),
            &["H"],
            &md_cfg,
            &provenance,
            "running",
            len1 - 1,
        )
        .unwrap();

        let files = [
            "restart.json",
            "md.csv",
            "trajectory.extxyz",
            "results.json",
        ];
        let step0_snapshots: Vec<(&str, Vec<u8>)> = files
            .iter()
            .map(|&name| (name, fs::read(dir.join(name)).unwrap()))
            .collect();

        // (d) Attempt to publish oversized step-1 outputs: must fail closed and
        // preserve step-0's restart.json, md.csv, trajectory.extxyz, and results.json.
        let err = publish_outputs_with_limit(
            &dir,
            &restart_path,
            &driver1,
            &frames1,
            &["H"],
            &md_cfg,
            &provenance,
            "running",
            len1 - 1,
        )
        .unwrap_err();
        assert_eq!(err.code, 5);
        assert!(
            err.cause.contains(&len1.to_string())
                && err.cause.contains(&(len1 - 1).to_string())
                && err.cause.contains("previous checkpoint preserved"),
            "unexpected publish_outputs error: {}",
            err.cause
        );
        assert_no_tmp_files(&dir);

        for (name, expected_bytes) in step0_snapshots {
            assert_eq!(
                fs::read(dir.join(name)).unwrap(),
                expected_bytes,
                "{name} was partially overwritten on oversized restart"
            );
        }
        let reopened = load_restart_with_limit(&restart_path, len1 - 1).unwrap();
        assert_eq!(reopened.state.step, 0);
        assert_eq!(reopened.frames_completed, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
