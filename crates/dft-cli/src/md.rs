//! Fixed-cell native Born-Oppenheimer molecular dynamics CLI driver (Stage A/B: NVE
//! and fixed-cell NVT Bussi-Donadio-Parrinello CSVR with bounded `O(N_atoms)` `v3`
//! checkpointing and crash-safe append-only streaming; NO NPT / barostats).
//!
//! File I/O, restart persistence, CSV/extxyz/JSON trajectory output, and input
//! parsing live strictly here; numerical integration stays pure in `dft_engine::md`.
//!
//! **Checkpoint contract (`MD_CLI_RESTART_VERSION = 3`):**
//! - `restart.json` stores only the latest accepted nuclear state (`MdState`,
//!   including NVT-CSVR `thermostat_rng_state`, `thermostat_heat_ha`, and
//!   `conserved_quantity_ha`), incremental `MdSummaryAccumulator` running
//!   statistics, and byte/SHA-256 watermarks for 19-column `md.csv` and
//!   `trajectory.extxyz` (`O(N_atoms)` size, no embedded `frames` array).
//! - Legacy `version 1` (full-history) and `version 2` (17-column NVE CSV /
//!   pre-NVT payload) `restart.json` files are rejected fail-closed before strict
//!   payload decoding with an actionable diagnostic and are never silently
//!   mutated, auto-migrated, mixed-width appended, or converted to NVT. In-flight
//!   `v2` runs must retain their original `v2` binary and input; any future
//!   migration requires a new output segment and separate approval.
//! - Nuclear-only restart contract: `IonicSeed` is not persisted across process
//!   restarts; with default `warm_start = true`, resuming via `--resume` executes a
//!   fresh (cold) SCF on the first resumed step and re-acquires the electronic seed
//!   on subsequent steps. Bit-exact split-resume continuity is reserved for
//!   `warm_start = false` fixtures.

use crate::{
    config::{Config, SymmetryMode},
    run::{RunError, sha256},
};
use dft_engine::{
    ionic::{ForceEvaluator, NcPurePwConfig, NcPurePwEvaluator},
    md::{
        InitialVelocities, MD_RESTART_VERSION, MdDriver, MdEnsemble, MdFrame, MdRestart,
        MdSettings, MdState, MdSummaryAccumulator,
    },
    model::{SpeciesPotential, Verification},
};
use dft_geometry::{Atom, Cell};
use dft_units::{
    BOHR_IN_ANGSTROM, HARTREE_IN_EV,
    dynamics::{au_to_fs, bohr_per_au_to_ang_per_fs, fs_to_au, ha_per_bohr_to_ev_per_ang},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    io::{Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
};

/// CLI checkpoint schema version (`v3`: bounded `O(N_atoms)` NVE/NVT-CSVR state + running stats + 19-column CSV / extxyz watermarks).
///
/// Legacy `version 1` (full-history) and `version 2` (17-column NVE CSV / pre-NVT)
/// `restart.json` checkpoints are rejected fail-closed before strict payload decoding
/// without mutation. In-flight `v2` runs must retain their original `v2` binary and
/// input; any future migration requires a new output segment and separate approval.
pub const MD_CLI_RESTART_VERSION: u32 = 3;

/// Maximum serialized byte size of the `restart.json` envelope (`512 MiB`).
///
/// Enforced symmetrically by both writer (before atomic replacement, preserving
/// the previous readable checkpoint and stream watermarks on overflow) and reader
/// (fail-closed before deserialization).
pub const MAX_RESTART_BYTES: u64 = 512 * 1024 * 1024;

/// Fixed chunk size (`64 KiB`) used for streaming `O(1)`-RAM prefix SHA-256 verification on resume.
const STREAM_HASH_CHUNK_BYTES: usize = 64 * 1024;

/// Advisory kernel-backed exclusive writer lock file inside each resolved MD output directory.
///
/// Acquired before inspecting or mutating any MD artifacts (independent of progress UI /
/// `--no-progress`) and held through all stream appends and checkpoint commits. Never unlinked
/// on drop: OS kernel release on exit or crash avoids both stale locks and unlink races.
pub const MD_LOCK_FILE: &str = ".baandi-md.lock";

/// Thermodynamic ensemble selector for `[bomd]` / native `[md]`.
///
/// Supports fixed-cell microcanonical `nve` and canonical Bussi-Donadio-Parrinello
/// CSVR `nvt_csvr`; NPT / barostats and unknown variants fail closed at parse time.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Ensemble {
    #[default]
    Nve,
    NvtCsvr,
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
    /// Thermodynamic ensemble (`"nve"` or fixed-cell `"nvt_csvr"`; NPT is unsupported).
    pub ensemble: Ensemble,
    /// Integration time step in femtoseconds (must be finite and `> 0`).
    pub dt_fs: f64,
    /// Number of propagation steps (total frames = `steps + 1`).
    pub steps: usize,
    /// Initial velocity preparation mode.
    pub initial_velocities: InitialVelocityMode,
    /// Target temperature in Kelvin (required for `initial_velocities = "maxwell_boltzmann"`).
    pub temperature_k: Option<f64>,
    /// Deterministic PRNG seed for `maxwell_boltzmann` initialization (default `0`,
    /// domain-separated from `thermostat_seed`).
    pub seed: Option<u64>,
    /// Explicit per-atom Cartesian velocities for `explicit_bohr_per_au` or `explicit_ang_per_fs`.
    pub velocities: Option<Vec<[f64; 3]>>,
    /// Remove net center-of-mass linear momentum at initialization (for `N > 1`)
    /// and use `dof = 3N - 3` for instantaneous kinetic temperature and CSVR active DOF.
    pub remove_com_momentum: bool,
    /// Target bath temperature in Kelvin (required & finite `> 0` for `ensemble = "nvt_csvr"`,
    /// rejected for `"nve"`).
    pub thermostat_temperature_k: Option<f64>,
    /// CSVR thermostat relaxation time constant in femtoseconds (required & finite `> 0`
    /// with `exp(-dt/(2*tau)) < 1` in `f64` for `ensemble = "nvt_csvr"`, rejected for `"nve"`).
    pub thermostat_tau_fs: Option<f64>,
    /// Deterministic PRNG seed for `ensemble = "nvt_csvr"` (defaults to `0`,
    /// domain-separated from `seed`, rejected for `"nve"`).
    pub thermostat_seed: Option<u64>,
    /// Reuse the previous step's in-memory electronic [`IonicSeed`] to warm-start the next SCF.
    ///
    /// **Nuclear-only restart contract:** `restart.json` (`v3`) persists nuclear state only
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
            thermostat_temperature_k: None,
            thermostat_tau_fs: None,
            thermostat_seed: None,
            warm_start: true,
            mass_overrides_amu: BTreeMap::new(),
        }
    }
}

impl BomdConfig {
    /// Validate and lower CLI settings into pure engine [`MdSettings`].
    pub fn to_engine_settings(&self, n_atoms: usize) -> Result<MdSettings, RunError> {
        let ensemble = match self.ensemble {
            Ensemble::Nve => {
                if self.thermostat_temperature_k.is_some()
                    || self.thermostat_tau_fs.is_some()
                    || self.thermostat_seed.is_some()
                {
                    return Err(error(
                        1,
                        "md: thermostat_temperature_k, thermostat_tau_fs, and thermostat_seed are not allowed with ensemble = \"nve\"",
                    ));
                }
                MdEnsemble::Nve
            }
            Ensemble::NvtCsvr => {
                let temperature_k = self.thermostat_temperature_k.ok_or_else(|| {
                    error(
                        1,
                        "md: ensemble = \"nvt_csvr\" requires thermostat_temperature_k",
                    )
                })?;
                let tau_fs = self.thermostat_tau_fs.ok_or_else(|| {
                    error(1, "md: ensemble = \"nvt_csvr\" requires thermostat_tau_fs")
                })?;
                MdEnsemble::NvtCsvr {
                    temperature_k,
                    tau_fs,
                    seed: self.thermostat_seed.unwrap_or(0),
                }
            }
        };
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
            ensemble,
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
// Lossless binary64 fixed-width hex wrapper (zero serde_json::Value DOM)
// ---------------------------------------------------------------------------

/// Lossless IEEE-754 binary64 value serialized directly as a fixed-width
/// 16-character lowercase hex string (`"3ff0000000000000"`).
///
/// Preserves exact bit identity without decimal rounding, avoids
/// `serde_json::Value` DOM allocation, and keeps serialized `restart.json`
/// byte size strictly flat across sign/magnitude transitions.
#[derive(Clone, Copy, Debug)]
struct F64Bits(f64);

impl F64Bits {
    fn from_finite(val: f64) -> Result<Self, RunError> {
        if !val.is_finite() {
            return Err(error(5, "md restart: non-finite float"));
        }
        Ok(Self(val))
    }

    #[inline]
    fn get(self) -> f64 {
        self.0
    }

    #[cfg(test)]
    #[inline]
    fn to_bits(self) -> u64 {
        self.0.to_bits()
    }
}

impl PartialEq for F64Bits {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for F64Bits {}

impl Serialize for F64Bits {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.0.is_finite() {
            return Err(serde::ser::Error::custom("md restart: non-finite float"));
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let bits = self.0.to_bits();
        let mut buf = [0u8; 16];
        for i in 0..16 {
            buf[15 - i] = HEX[((bits >> (4 * i)) & 0xf) as usize];
        }
        let s = std::str::from_utf8(&buf).expect("ascii hex");
        serializer.serialize_str(s)
    }
}

impl<'de> Deserialize<'de> for F64Bits {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HexVisitor;
        impl<'de> serde::de::Visitor<'de> for HexVisitor {
            type Value = F64Bits;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a 16-character lowercase hex IEEE-754 binary64 string")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.len() != 16 || !v.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                    return Err(E::custom("md restart: invalid float bits encoding"));
                }
                let bits = u64::from_str_radix(v, 16)
                    .map_err(|_| E::custom("md restart: invalid float bits hex"))?;
                let val = f64::from_bits(bits);
                if !val.is_finite() {
                    return Err(E::custom("md restart: non-finite float"));
                }
                Ok(F64Bits(val))
            }
        }
        deserializer.deserialize_str(HexVisitor)
    }
}

fn encode_vec3(v: [f64; 3]) -> Result<[F64Bits; 3], RunError> {
    Ok([
        F64Bits::from_finite(v[0])?,
        F64Bits::from_finite(v[1])?,
        F64Bits::from_finite(v[2])?,
    ])
}

fn encode_vec3_list(list: &[[f64; 3]]) -> Result<Vec<[F64Bits; 3]>, RunError> {
    list.iter().map(|&v| encode_vec3(v)).collect()
}

fn decode_vec3(v: [F64Bits; 3]) -> [f64; 3] {
    [v[0].get(), v[1].get(), v[2].get()]
}

fn decode_vec3_list(list: &[[F64Bits; 3]]) -> Vec<[f64; 3]> {
    list.iter().map(|&v| decode_vec3(v)).collect()
}

// ---------------------------------------------------------------------------
// Bounded O(N_atoms) v3 checkpoint DTOs & results.json DTO
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MdStateRecord {
    step: usize,
    time_au: F64Bits,
    unwrapped_positions_bohr: Vec<[F64Bits; 3]>,
    fractional_positions: Vec<[F64Bits; 3]>,
    velocities_bohr_per_au: Vec<[F64Bits; 3]>,
    forces_ha_bohr: Vec<[F64Bits; 3]>,
    masses_amu: Vec<F64Bits>,
    potential_energy_ha: F64Bits,
    kinetic_energy_ha: F64Bits,
    total_energy_ha: F64Bits,
    thermostat_heat_ha: F64Bits,
    conserved_quantity_ha: F64Bits,
    thermostat_rng_state: Option<u64>,
    temperature_k: F64Bits,
    com_momentum_au: [F64Bits; 3],
    scf_iterations: usize,
    verified: bool,
    verification_coulomb_error_ha: Option<F64Bits>,
}

impl MdStateRecord {
    fn try_from_engine(s: &MdState) -> Result<Self, RunError> {
        Ok(Self {
            step: s.step,
            time_au: F64Bits::from_finite(s.time_au)?,
            unwrapped_positions_bohr: encode_vec3_list(&s.unwrapped_positions_bohr)?,
            fractional_positions: encode_vec3_list(&s.fractional_positions)?,
            velocities_bohr_per_au: encode_vec3_list(&s.velocities_bohr_per_au)?,
            forces_ha_bohr: encode_vec3_list(&s.forces_ha_bohr)?,
            masses_amu: s
                .masses_amu
                .iter()
                .map(|&m| F64Bits::from_finite(m))
                .collect::<Result<Vec<_>, _>>()?,
            potential_energy_ha: F64Bits::from_finite(s.potential_energy_ha)?,
            kinetic_energy_ha: F64Bits::from_finite(s.kinetic_energy_ha)?,
            total_energy_ha: F64Bits::from_finite(s.total_energy_ha)?,
            thermostat_heat_ha: F64Bits::from_finite(s.thermostat_heat_ha)?,
            conserved_quantity_ha: F64Bits::from_finite(s.conserved_quantity_ha)?,
            thermostat_rng_state: s.thermostat_rng_state,
            temperature_k: F64Bits::from_finite(s.temperature_k)?,
            com_momentum_au: encode_vec3(s.com_momentum_au)?,
            scf_iterations: s.scf_iterations,
            verified: s.verified,
            verification_coulomb_error_ha: match s.verification_coulomb_error_ha {
                Some(v) => Some(F64Bits::from_finite(v)?),
                None => None,
            },
        })
    }

    fn to_engine(&self) -> MdState {
        MdState {
            step: self.step,
            time_au: self.time_au.get(),
            unwrapped_positions_bohr: decode_vec3_list(&self.unwrapped_positions_bohr),
            fractional_positions: decode_vec3_list(&self.fractional_positions),
            velocities_bohr_per_au: decode_vec3_list(&self.velocities_bohr_per_au),
            forces_ha_bohr: decode_vec3_list(&self.forces_ha_bohr),
            masses_amu: self.masses_amu.iter().map(|m| m.get()).collect(),
            potential_energy_ha: self.potential_energy_ha.get(),
            kinetic_energy_ha: self.kinetic_energy_ha.get(),
            total_energy_ha: self.total_energy_ha.get(),
            thermostat_heat_ha: self.thermostat_heat_ha.get(),
            conserved_quantity_ha: self.conserved_quantity_ha.get(),
            thermostat_rng_state: self.thermostat_rng_state,
            temperature_k: self.temperature_k.get(),
            com_momentum_au: decode_vec3(self.com_momentum_au),
            scf_iterations: self.scf_iterations,
            verified: self.verified,
            verification_coulomb_error_ha: self.verification_coulomb_error_ha.map(F64Bits::get),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MdRunningStatsRecord {
    count: usize,
    initial_total_energy_ha: F64Bits,
    final_total_energy_ha: F64Bits,
    max_abs_energy_drift_ha: F64Bits,
    sum_sq_energy_drift_ha: F64Bits,
    sum_temperature_k: F64Bits,
    max_com_momentum_norm_au: F64Bits,
    thermostat_heat_ha: F64Bits,
    initial_conserved_quantity_ha: F64Bits,
    final_conserved_quantity_ha: F64Bits,
    max_abs_conserved_drift_ha: F64Bits,
    sum_sq_conserved_drift_ha: F64Bits,
}

impl MdRunningStatsRecord {
    fn try_from_engine(acc: &MdSummaryAccumulator) -> Result<Self, RunError> {
        acc.validate().map_err(crate::run::engine_error)?;
        Ok(Self {
            count: acc.count,
            initial_total_energy_ha: F64Bits::from_finite(acc.initial_total_energy_ha)?,
            final_total_energy_ha: F64Bits::from_finite(acc.final_total_energy_ha)?,
            max_abs_energy_drift_ha: F64Bits::from_finite(acc.max_abs_energy_drift_ha)?,
            sum_sq_energy_drift_ha: F64Bits::from_finite(acc.sum_sq_energy_drift_ha)?,
            sum_temperature_k: F64Bits::from_finite(acc.sum_temperature_k)?,
            max_com_momentum_norm_au: F64Bits::from_finite(acc.max_com_momentum_norm_au)?,
            thermostat_heat_ha: F64Bits::from_finite(acc.thermostat_heat_ha)?,
            initial_conserved_quantity_ha: F64Bits::from_finite(acc.initial_conserved_quantity_ha)?,
            final_conserved_quantity_ha: F64Bits::from_finite(acc.final_conserved_quantity_ha)?,
            max_abs_conserved_drift_ha: F64Bits::from_finite(acc.max_abs_conserved_drift_ha)?,
            sum_sq_conserved_drift_ha: F64Bits::from_finite(acc.sum_sq_conserved_drift_ha)?,
        })
    }

    fn to_engine(&self) -> MdSummaryAccumulator {
        MdSummaryAccumulator {
            count: self.count,
            initial_total_energy_ha: self.initial_total_energy_ha.get(),
            final_total_energy_ha: self.final_total_energy_ha.get(),
            max_abs_energy_drift_ha: self.max_abs_energy_drift_ha.get(),
            sum_sq_energy_drift_ha: self.sum_sq_energy_drift_ha.get(),
            sum_temperature_k: self.sum_temperature_k.get(),
            max_com_momentum_norm_au: self.max_com_momentum_norm_au.get(),
            thermostat_heat_ha: self.thermostat_heat_ha.get(),
            initial_conserved_quantity_ha: self.initial_conserved_quantity_ha.get(),
            final_conserved_quantity_ha: self.final_conserved_quantity_ha.get(),
            max_abs_conserved_drift_ha: self.max_abs_conserved_drift_ha.get(),
            sum_sq_conserved_drift_ha: self.sum_sq_conserved_drift_ha.get(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamWatermarks {
    md_csv_bytes: u64,
    md_csv_sha256: String,
    extxyz_bytes: u64,
    extxyz_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RestartRecordV3 {
    version: u32,
    identity_sha256: String,
    dt_au: F64Bits,
    state: MdStateRecord,
    initial_total_energy_ha: F64Bits,
    frames_completed: usize,
    running_stats: MdRunningStatsRecord,
    streams: StreamWatermarks,
    status: String,
}

impl RestartRecordV3 {
    fn to_engine(&self) -> MdRestart {
        MdRestart {
            version: MD_RESTART_VERSION,
            identity_sha256: self.identity_sha256.clone(),
            dt_au: self.dt_au.get(),
            state: self.state.to_engine(),
            initial_total_energy_ha: self.initial_total_energy_ha.get(),
            frames_completed: self.frames_completed,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RestartEnvelope {
    sha256: String,
    payload: String,
}

#[derive(Deserialize)]
struct RestartVersionPeek {
    version: u32,
}

/// Human-readable single-frame record embedded as `latest_frame` in `results.json`.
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
    thermostat_heat_ha: f64,
    conserved_quantity_ha: f64,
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
            thermostat_heat_ha: f.thermostat_heat_ha,
            conserved_quantity_ha: f.conserved_quantity_ha,
            temperature_k: f.temperature_k,
            com_momentum_au: f.com_momentum_au,
            scf_iterations: f.scf_iterations,
            verified: f.verified,
            verification_coulomb_error_ha: f.verification_coulomb_error_ha,
        }
    }
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Debug)]
enum AtomicWriteError {
    /// Failed strictly before `fs::rename` was attempted (e.g. serialization,
    /// envelope size-limit check, temporary file creation/write/sync). The target
    /// path is guaranteed untouched, so destructive stream rollback/cleanup is safe.
    NotPublished(RunError),
    /// `fs::rename` failed with uncertain visibility or succeeded before a
    /// subsequent parent-directory open/sync failure left crash durability uncertain.
    /// Callers MUST NOT delete or roll back streams that the newly visible
    /// checkpoint may reference.
    PublishedOrUncertain(RunError),
}

impl AtomicWriteError {
    fn into_run_error(self) -> RunError {
        match self {
            Self::NotPublished(err) | Self::PublishedOrUncertain(err) => err,
        }
    }
}

fn sync_parent_dir_os(_target: &Path, parent: &Path) -> std::io::Result<()> {
    fs::File::open(parent)?.sync_all()
}

fn atomic_write_with_sync_hook<F>(
    path: &Path,
    bytes: &[u8],
    sync: bool,
    sync_parent: &mut F,
) -> Result<(), AtomicWriteError>
where
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| AtomicWriteError::NotPublished(e.into()))?;
    let pre_rename: std::io::Result<()> = (|| {
        f.write_all(bytes)?;
        if sync {
            f.sync_all()?;
        }
        Ok(())
    })();
    if let Err(err) = pre_rename {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(AtomicWriteError::NotPublished(err.into()));
    }
    drop(f);

    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(AtomicWriteError::PublishedOrUncertain(error(
            5,
            format!(
                "md checkpoint: failed to rename temporary file into {} (publication state uncertain; streams preserved intact): {err}",
                path.display()
            ),
        )));
    }

    if sync
        && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && let Err(err) = sync_parent(path, parent)
    {
        return Err(AtomicWriteError::PublishedOrUncertain(error(
            5,
            format!(
                "md checkpoint: renamed {} but failed to sync parent directory {} (crash durability uncertain; streams preserved intact for --resume): {err}",
                path.display(),
                parent.display()
            ),
        )));
    }
    Ok(())
}

fn encode_restart_envelope(record: &RestartRecordV3) -> Result<Vec<u8>, RunError> {
    let payload = serde_json::to_string(record).map_err(|e| error(5, e))?;
    let envelope = RestartEnvelope {
        sha256: sha256(payload.as_bytes()),
        payload,
    };
    serde_json::to_vec(&envelope).map_err(|e| error(5, e))
}

fn save_restart_with_limit_sync_hook<F>(
    path: &Path,
    record: &RestartRecordV3,
    max_bytes: u64,
    sync: bool,
    sync_parent: &mut F,
) -> Result<(), AtomicWriteError>
where
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let encoded = encode_restart_envelope(record).map_err(AtomicWriteError::NotPublished)?;
    let serialized_len = encoded.len() as u64;
    if serialized_len > max_bytes {
        return Err(AtomicWriteError::NotPublished(error(
            5,
            format!(
                "md restart: serialized envelope is {serialized_len} bytes, exceeding the {max_bytes} byte limit; previous checkpoint preserved"
            ),
        )));
    }
    atomic_write_with_sync_hook(path, &encoded, sync, sync_parent)
}

#[cfg(test)]
fn save_restart_with_limit(
    path: &Path,
    record: &RestartRecordV3,
    max_bytes: u64,
) -> Result<(), RunError> {
    save_restart_with_limit_sync_hook(path, record, max_bytes, true, &mut sync_parent_dir_os)
        .map_err(AtomicWriteError::into_run_error)
}

fn load_restart_with_limit(path: &Path, max_bytes: u64) -> Result<RestartRecordV3, RunError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        error(
            1,
            format!("md restart: unable to read {}: {e}", path.display()),
        )
    })?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return Err(error(1, "md restart: restart.json is not a regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(error(1, "md restart: refusing hard-linked restart.json"));
        }
    }
    let meta_len = meta.len();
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
    let envelope: RestartEnvelope = serde_json::from_slice(&raw).map_err(|e| error(1, e))?;
    if envelope.sha256 != sha256(envelope.payload.as_bytes()) {
        return Err(error(1, "md restart: checksum mismatch"));
    }
    let header: RestartVersionPeek =
        serde_json::from_str(&envelope.payload).map_err(|e| error(1, e))?;
    if header.version == 1 {
        return Err(error(
            1,
            "md restart: legacy version 1 full-history restart.json is incompatible with bounded checkpoint version 3; legacy version 1 files are not auto-migrated or modified — start a fresh output directory",
        ));
    }
    if header.version == 2 {
        return Err(error(
            1,
            "md restart: version 2 restart.json (17-column NVE md.csv / pre-NVT payload) is incompatible with version 3 (19-column md.csv with thermostat_heat_ha and conserved_quantity_ha); version 2 files are not auto-migrated, mixed-width appended, or converted to NVT — retain the original version 2 binary and input to continue an in-flight v2 trajectory, or start a fresh output directory (any future migration requires a new output segment and separate approval)",
        ));
    }
    if header.version != MD_CLI_RESTART_VERSION {
        return Err(error(
            1,
            format!(
                "md restart: unsupported restart schema version {} (expected version {MD_CLI_RESTART_VERSION})",
                header.version
            ),
        ));
    }
    let record: RestartRecordV3 =
        serde_json::from_str(&envelope.payload).map_err(|e| error(1, e))?;
    validate_restart_record_v3(&record)?;
    Ok(record)
}

fn validate_restart_record_v3(record: &RestartRecordV3) -> Result<(), RunError> {
    if record.version != MD_CLI_RESTART_VERSION {
        return Err(error(
            1,
            format!(
                "md restart: unsupported restart schema version {} (expected version {MD_CLI_RESTART_VERSION})",
                record.version
            ),
        ));
    }
    if record.frames_completed == 0
        || record.state.step.checked_add(1) != Some(record.frames_completed)
    {
        return Err(error(
            1,
            "md restart: frames_completed is inconsistent with state.step",
        ));
    }
    if record.running_stats.count != record.frames_completed {
        return Err(error(
            1,
            "md restart: running_stats.count does not match frames_completed",
        ));
    }
    if record.running_stats.initial_total_energy_ha != record.initial_total_energy_ha {
        return Err(error(
            1,
            "md restart: running_stats.initial_total_energy_ha does not match initial_total_energy_ha",
        ));
    }
    if record.running_stats.final_total_energy_ha != record.state.total_energy_ha {
        return Err(error(
            1,
            "md restart: running_stats.final_total_energy_ha does not match state.total_energy_ha",
        ));
    }
    if record.running_stats.thermostat_heat_ha != record.state.thermostat_heat_ha {
        return Err(error(
            1,
            "md restart: running_stats.thermostat_heat_ha does not match state.thermostat_heat_ha",
        ));
    }
    if record.running_stats.final_conserved_quantity_ha != record.state.conserved_quantity_ha {
        return Err(error(
            1,
            "md restart: running_stats.final_conserved_quantity_ha does not match state.conserved_quantity_ha",
        ));
    }
    record
        .running_stats
        .to_engine()
        .validate()
        .map_err(|e| error(1, format!("md restart: invalid running_stats: {e}")))?;
    if record.streams.md_csv_bytes == 0 || record.streams.extxyz_bytes == 0 {
        return Err(error(
            1,
            "md restart: stream byte watermarks must be strictly positive",
        ));
    }
    if !is_valid_sha256_hex(&record.streams.md_csv_sha256)
        || !is_valid_sha256_hex(&record.streams.extxyz_sha256)
    {
        return Err(error(
            1,
            "md restart: stream SHA-256 watermarks must be 64-character lowercase hex digests",
        ));
    }
    if !matches!(record.status.as_str(), "running" | "completed" | "failed") {
        return Err(error(1, "md restart: invalid status field"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Output formatters (`md.csv` and `trajectory.extxyz`)
// ---------------------------------------------------------------------------

#[allow(clippy::needless_range_loop)]
fn format_extxyz_lattice(cell: &Cell) -> String {
    let lattice = cell.lattice_columns_bohr();
    let mut lat_entries = Vec::with_capacity(9);
    for j in 0..3 {
        for i in 0..3 {
            lat_entries.push(format!("{:.17e}", lattice[i][j] * BOHR_IN_ANGSTROM));
        }
    }
    lat_entries.join(" ")
}

fn write_extxyz_frame_with_lattice(
    out: &mut String,
    lattice_str: &str,
    elements: &[&str],
    frame: &MdFrame,
) {
    writeln!(out, "{}", elements.len()).unwrap();
    writeln!(
        out,
        "Lattice=\"{lattice_str}\" Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3 energy={:.17e} kinetic_energy={:.17e} total_energy={:.17e} thermostat_heat={:.17e} conserved_quantity={:.17e} temperature={:.17e} time={:.17e} step={} pbc=\"T T T\"",
        frame.potential_energy_ha * HARTREE_IN_EV,
        frame.kinetic_energy_ha * HARTREE_IN_EV,
        frame.total_energy_ha * HARTREE_IN_EV,
        frame.thermostat_heat_ha * HARTREE_IN_EV,
        frame.conserved_quantity_ha * HARTREE_IN_EV,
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

/// Format a single trajectory frame as an Extended XYZ block.
///
/// Units:
/// - `Lattice` and `pos`: Angstrom
/// - `vel`: Angstrom / fs
/// - `forces`: eV / Angstrom
/// - `energy` (potential), `kinetic_energy`, `total_energy`, `thermostat_heat`, `conserved_quantity`: eV
/// - `temperature`: K
/// - `time`: fs
pub fn format_extxyz_frame(cell: &Cell, elements: &[&str], frame: &MdFrame) -> String {
    let lattice_str = format_extxyz_lattice(cell);
    let mut out = String::with_capacity(256 + elements.len() * 240);
    write_extxyz_frame_with_lattice(&mut out, &lattice_str, elements, frame);
    out
}

/// Format recorded trajectory frames as an Extended XYZ trajectory file.
///
/// Byte-identical to concatenating [`format_extxyz_frame`] for each frame.
pub fn format_extxyz(cell: &Cell, elements: &[&str], frames: &[MdFrame]) -> String {
    let mut out = String::new();
    for frame in frames {
        out.push_str(&format_extxyz_frame(cell, elements, frame));
    }
    out
}

/// Header row for `md.csv` including trailing newline.
pub fn format_md_csv_header() -> &'static str {
    "step,time_fs,time_au,potential_energy_ha,kinetic_energy_ha,total_energy_ha,energy_drift_ha,potential_energy_ev,kinetic_energy_ev,total_energy_ev,temperature_k,com_px_au,com_py_au,com_pz_au,com_p_norm_au,scf_iterations,verified,thermostat_heat_ha,conserved_quantity_ha\n"
}

fn write_md_csv_row(out: &mut String, f: &MdFrame) {
    let p_norm = (f.com_momentum_au[0].powi(2)
        + f.com_momentum_au[1].powi(2)
        + f.com_momentum_au[2].powi(2))
    .sqrt();
    writeln!(
        out,
        "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{},{},{:.17e},{:.17e}",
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
        f.thermostat_heat_ha,
        f.conserved_quantity_ha,
    )
    .unwrap();
}

/// Format a single trajectory frame as a `md.csv` data row (including trailing newline).
pub fn format_md_csv_row(frame: &MdFrame) -> String {
    let mut out = String::with_capacity(320);
    write_md_csv_row(&mut out, frame);
    out
}

/// Format recorded trajectory observables as a CSV table with explicit unit headers.
///
/// Byte-identical to [`format_md_csv_header`] followed by [`format_md_csv_row`] for each frame.
pub fn format_md_csv(frames: &[MdFrame]) -> String {
    let mut out = String::from(format_md_csv_header());
    for f in frames {
        out.push_str(&format_md_csv_row(f));
    }
    out
}

// ---------------------------------------------------------------------------
// Crash-safe append-only streaming state (`md.csv` & `trajectory.extxyz`)
// ---------------------------------------------------------------------------

struct SingleStream {
    file: fs::File,
    bytes: u64,
    hasher: Sha256,
}

impl SingleStream {
    fn digest_hex(&self) -> String {
        format!("{:x}", self.hasher.clone().finalize())
    }

    fn append_bytes(&mut self, data: &[u8], sync: bool) -> Result<(), RunError> {
        self.file.write_all(data)?;
        self.file.flush()?;
        if sync {
            self.file.sync_data()?;
        }
        self.hasher.update(data);
        self.bytes = self
            .bytes
            .checked_add(data.len() as u64)
            .ok_or_else(|| error(5, "md stream: byte offset overflow"))?;
        Ok(())
    }

    fn rollback_to(&mut self, bytes: u64, hasher: Sha256, sync: bool) -> Result<(), RunError> {
        self.file.set_len(bytes)?;
        self.file.seek(SeekFrom::End(0))?;
        if sync {
            self.file.sync_all()?;
        }
        self.bytes = bytes;
        self.hasher = hasher;
        Ok(())
    }
}

struct StreamRollback {
    csv_bytes: u64,
    csv_hasher: Sha256,
    xyz_bytes: u64,
    xyz_hasher: Sha256,
}

struct StreamState {
    csv: SingleStream,
    xyz: SingleStream,
    lattice_str: String,
    csv_buf: String,
    xyz_buf: String,
}

fn validate_existing_regular_file(
    path: &Path,
    protected_inputs: &[PathBuf],
) -> Result<(), RunError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        error(
            1,
            format!(
                "md stream: missing or unreadable file {}: {e}",
                path.display()
            ),
        )
    })?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return Err(error(
            5,
            format!("refusing nonregular output {}", path.display()),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(error(
                5,
                format!("refusing hard-linked output {}", path.display()),
            ));
        }
    }
    if !protected_inputs.is_empty() && protected_inputs.contains(&fs::canonicalize(path)?) {
        return Err(error(5, "refusing nonregular output or input overwrite"));
    }
    Ok(())
}

fn open_and_verify_prefix(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
    label: &str,
) -> Result<(fs::File, u64, Sha256), RunError> {
    let mut file = fs::OpenOptions::new().read(true).write(true).open(path)?;
    let actual_len = file.metadata()?.len();
    if actual_len < expected_bytes {
        return Err(error(
            1,
            format!(
                "md resume: {label} is truncated ({actual_len} bytes < watermark {expected_bytes} bytes); refusing to resume or mutate streams"
            ),
        ));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; STREAM_HASH_CHUNK_BYTES];
    let mut remaining = expected_bytes;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = file.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(error(
                1,
                format!(
                    "md resume: unexpected EOF while hashing {label} prefix at {} / {expected_bytes} bytes",
                    expected_bytes - remaining
                ),
            ));
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    let actual_sha256 = format!("{:x}", hasher.clone().finalize());
    if actual_sha256 != expected_sha256 {
        return Err(error(
            1,
            format!(
                "md resume: {label} prefix SHA-256 mismatch over [0..{expected_bytes}] (expected {expected_sha256}, got {actual_sha256}); refusing to truncate or mutate streams"
            ),
        ));
    }
    Ok((file, actual_len, hasher))
}

impl StreamState {
    fn create_fresh(out_dir: &Path, cell: &Cell, n_atoms: usize) -> Result<Self, RunError> {
        let csv_path = out_dir.join("md.csv");
        let xyz_path = out_dir.join("trajectory.extxyz");
        let csv_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&csv_path)?;
        let xyz_file = match fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&xyz_path)
        {
            Ok(file) => file,
            Err(err) => {
                // Remove ONLY the freshly created `md.csv` owned by this failed pre-commit attempt;
                // never touch `trajectory.extxyz` (which may be prior user output).
                drop(csv_file);
                let _ = fs::remove_file(&csv_path);
                return Err(err.into());
            }
        };
        Ok(Self {
            csv: SingleStream {
                file: csv_file,
                bytes: 0,
                hasher: Sha256::new(),
            },
            xyz: SingleStream {
                file: xyz_file,
                bytes: 0,
                hasher: Sha256::new(),
            },
            lattice_str: format_extxyz_lattice(cell),
            csv_buf: String::with_capacity(512),
            xyz_buf: String::with_capacity(256 + n_atoms * 240),
        })
    }

    /// Fail-closed crash recovery for `--resume`:
    /// 1. Verify BOTH `md.csv` and `trajectory.extxyz` exist as regular non-symlink,
    ///    non-hardlinked files.
    /// 2. Verify `actual_len >= watermark_bytes` for BOTH files.
    /// 3. Stream-hash `[0..watermark_bytes]` in `64 KiB` chunks (`O(1)` RAM) for BOTH
    ///    files and verify BOTH digests match `watermarks` BEFORE mutating anything.
    /// 4. Only after BOTH streams pass prefix-hash verification, truncate any torn
    ///    trailing bytes (`actual_len > watermark_bytes`) strictly to `watermark_bytes`
    ///    (`set_len` + `sync_all`) and seek both handles to EOF.
    fn recover_for_resume(
        out_dir: &Path,
        cell: &Cell,
        n_atoms: usize,
        watermarks: &StreamWatermarks,
        protected_inputs: &[PathBuf],
    ) -> Result<Self, RunError> {
        let csv_path = out_dir.join("md.csv");
        let xyz_path = out_dir.join("trajectory.extxyz");
        validate_existing_regular_file(&csv_path, protected_inputs)?;
        validate_existing_regular_file(&xyz_path, protected_inputs)?;

        let (mut csv_file, csv_actual_len, csv_hasher) = open_and_verify_prefix(
            &csv_path,
            watermarks.md_csv_bytes,
            &watermarks.md_csv_sha256,
            "md.csv",
        )?;
        let (mut xyz_file, xyz_actual_len, xyz_hasher) = open_and_verify_prefix(
            &xyz_path,
            watermarks.extxyz_bytes,
            &watermarks.extxyz_sha256,
            "trajectory.extxyz",
        )?;

        // Both prefix hashes verified: safe to truncate any uncommitted torn trailing bytes.
        if csv_actual_len > watermarks.md_csv_bytes {
            csv_file.set_len(watermarks.md_csv_bytes)?;
            csv_file.sync_all()?;
        }
        if xyz_actual_len > watermarks.extxyz_bytes {
            xyz_file.set_len(watermarks.extxyz_bytes)?;
            xyz_file.sync_all()?;
        }
        csv_file.seek(SeekFrom::End(0))?;
        xyz_file.seek(SeekFrom::End(0))?;

        Ok(Self {
            csv: SingleStream {
                file: csv_file,
                bytes: watermarks.md_csv_bytes,
                hasher: csv_hasher,
            },
            xyz: SingleStream {
                file: xyz_file,
                bytes: watermarks.extxyz_bytes,
                hasher: xyz_hasher,
            },
            lattice_str: format_extxyz_lattice(cell),
            csv_buf: String::with_capacity(512),
            xyz_buf: String::with_capacity(256 + n_atoms * 240),
        })
    }

    fn snapshot_rollback(&self) -> StreamRollback {
        StreamRollback {
            csv_bytes: self.csv.bytes,
            csv_hasher: self.csv.hasher.clone(),
            xyz_bytes: self.xyz.bytes,
            xyz_hasher: self.xyz.hasher.clone(),
        }
    }

    fn append_frame(
        &mut self,
        include_csv_header: bool,
        frame: &MdFrame,
        elements: &[&str],
        sync: bool,
    ) -> Result<StreamRollback, RunError> {
        let prev = self.snapshot_rollback();

        self.csv_buf.clear();
        if include_csv_header {
            self.csv_buf.push_str(format_md_csv_header());
        }
        write_md_csv_row(&mut self.csv_buf, frame);

        self.xyz_buf.clear();
        write_extxyz_frame_with_lattice(&mut self.xyz_buf, &self.lattice_str, elements, frame);

        if let Err(err) = self.csv.append_bytes(self.csv_buf.as_bytes(), sync) {
            let _ = self.csv.rollback_to(prev.csv_bytes, prev.csv_hasher, sync);
            return Err(err);
        }
        if let Err(err) = self.xyz.append_bytes(self.xyz_buf.as_bytes(), sync) {
            let _ = self.csv.rollback_to(prev.csv_bytes, prev.csv_hasher, sync);
            let _ = self.xyz.rollback_to(prev.xyz_bytes, prev.xyz_hasher, sync);
            return Err(err);
        }
        Ok(prev)
    }

    fn rollback(&mut self, prev: StreamRollback, sync: bool) -> Result<(), RunError> {
        self.csv
            .rollback_to(prev.csv_bytes, prev.csv_hasher, sync)?;
        self.xyz
            .rollback_to(prev.xyz_bytes, prev.xyz_hasher, sync)?;
        Ok(())
    }

    fn watermarks(&self) -> StreamWatermarks {
        StreamWatermarks {
            md_csv_bytes: self.csv.bytes,
            md_csv_sha256: self.csv.digest_hex(),
            extxyz_bytes: self.xyz.bytes,
            extxyz_sha256: self.xyz.digest_hex(),
        }
    }

    fn sync_all(&self) -> Result<(), RunError> {
        self.csv.file.sync_all()?;
        self.xyz.file.sync_all()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Checkpoint + lightweight results.json v2 writers
// ---------------------------------------------------------------------------

fn build_restart_record_v3(
    snap: &MdRestart,
    accumulator: &MdSummaryAccumulator,
    streams: StreamWatermarks,
    status: &str,
) -> Result<RestartRecordV3, RunError> {
    let record = RestartRecordV3 {
        version: MD_CLI_RESTART_VERSION,
        identity_sha256: snap.identity_sha256.clone(),
        dt_au: F64Bits::from_finite(snap.dt_au)?,
        state: MdStateRecord::try_from_engine(&snap.state)?,
        initial_total_energy_ha: F64Bits::from_finite(snap.initial_total_energy_ha)?,
        frames_completed: snap.frames_completed,
        running_stats: MdRunningStatsRecord::try_from_engine(accumulator)?,
        streams,
        status: status.to_string(),
    };
    validate_restart_record_v3(&record)?;
    Ok(record)
}

#[allow(clippy::too_many_arguments)]
fn write_results_v2_with_hook<F>(
    out_dir: &Path,
    driver: &MdDriver,
    accumulator: &MdSummaryAccumulator,
    latest_frame: &MdFrame,
    watermarks: &StreamWatermarks,
    elements: &[&str],
    md_config: &BomdConfig,
    provenance: &Value,
    status: &str,
    sync: bool,
    sync_parent: &mut F,
) -> Result<(), RunError>
where
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let summary = accumulator.summary().map_err(crate::run::engine_error)?;
    let latest_frame_record = MdFrameRecord::from(latest_frame);
    let integrator = match driver.settings().ensemble {
        MdEnsemble::Nve => "velocity_verlet",
        MdEnsemble::NvtCsvr { .. } => "obabo_csvr",
    };
    let mut md_obj = serde_json::Map::new();
    md_obj.insert("status".to_string(), json!(status));
    md_obj.insert(
        "ensemble".to_string(),
        json!(driver.settings().ensemble.as_str()),
    );
    md_obj.insert("integrator".to_string(), json!(integrator));
    md_obj.insert("dt_fs".to_string(), json!(driver.settings().dt_fs));
    md_obj.insert("dt_au".to_string(), json!(driver.dt_au()));
    md_obj.insert(
        "steps_requested".to_string(),
        json!(driver.settings().steps),
    );
    md_obj.insert("steps_completed".to_string(), json!(driver.state().step));
    md_obj.insert(
        "frames_completed".to_string(),
        json!(driver.frames_completed()),
    );
    md_obj.insert(
        "elapsed_time_fs".to_string(),
        json!(au_to_fs(driver.state().time_au)),
    );
    md_obj.insert("masses_amu".to_string(), json!(driver.state().masses_amu));
    md_obj.insert("species".to_string(), json!(driver.species()));
    md_obj.insert("elements".to_string(), json!(elements));
    if let MdEnsemble::NvtCsvr {
        temperature_k,
        tau_fs,
        seed,
    } = driver.settings().ensemble
    {
        md_obj.insert(
            "thermostat".to_string(),
            json!({
                "kind": "csvr",
                "splitting": "obabo",
                "temperature_k": temperature_k,
                "tau_fs": tau_fs,
                "tau_au": fs_to_au(tau_fs),
                "seed": seed,
                "rng_state": driver.state().thermostat_rng_state,
            }),
        );
    }
    md_obj.insert(
        "summary".to_string(),
        json!({
            "initial_total_energy_ha": summary.initial_total_energy_ha,
            "final_total_energy_ha": summary.final_total_energy_ha,
            "max_abs_energy_drift_ha": summary.max_abs_energy_drift_ha,
            "rms_energy_drift_ha": summary.rms_energy_drift_ha,
            "mean_temperature_k": summary.mean_temperature_k,
            "max_com_momentum_norm_au": summary.max_com_momentum_norm_au,
            "thermostat_heat_ha": summary.thermostat_heat_ha,
            "initial_conserved_quantity_ha": summary.initial_conserved_quantity_ha,
            "final_conserved_quantity_ha": summary.final_conserved_quantity_ha,
            "max_abs_conserved_drift_ha": summary.max_abs_conserved_drift_ha,
            "rms_conserved_drift_ha": summary.rms_conserved_drift_ha,
        }),
    );
    md_obj.insert("latest_frame".to_string(), json!(latest_frame_record));
    md_obj.insert(
        "streams".to_string(),
        json!({
            "md_csv": "md.csv",
            "trajectory_extxyz": "trajectory.extxyz",
            "md_csv_bytes": watermarks.md_csv_bytes,
            "md_csv_sha256": watermarks.md_csv_sha256,
            "extxyz_bytes": watermarks.extxyz_bytes,
            "extxyz_sha256": watermarks.extxyz_sha256,
        }),
    );
    md_obj.insert("settings".to_string(), json!(md_config));
    let results = json!({
        "schema_version": 2,
        "calculation_type": "bomd",
        "provenance": provenance,
        "md": Value::Object(md_obj),
    });
    let bytes = serde_json::to_vec_pretty(&results).map_err(|e| error(5, e))?;
    atomic_write_with_sync_hook(&out_dir.join("results.json"), &bytes, sync, sync_parent)
        .map_err(AtomicWriteError::into_run_error)
}

#[allow(clippy::too_many_arguments)]
fn write_checkpoint_and_results_with_hook<F>(
    out_dir: &Path,
    restart_path: &Path,
    driver: &MdDriver,
    accumulator: &MdSummaryAccumulator,
    latest_frame: &MdFrame,
    watermarks: &StreamWatermarks,
    elements: &[&str],
    md_config: &BomdConfig,
    provenance: &Value,
    status: &str,
    max_restart_bytes: u64,
    sync: bool,
    sync_parent: &mut F,
) -> Result<(), RunError>
where
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let snap = driver.restart_snapshot();
    let restart_record = build_restart_record_v3(&snap, accumulator, watermarks.clone(), status)?;
    save_restart_with_limit_sync_hook(
        restart_path,
        &restart_record,
        max_restart_bytes,
        sync,
        sync_parent,
    )
    .map_err(AtomicWriteError::into_run_error)?;
    write_results_v2_with_hook(
        out_dir,
        driver,
        accumulator,
        latest_frame,
        watermarks,
        elements,
        md_config,
        provenance,
        status,
        sync,
        sync_parent,
    )
}

// ---------------------------------------------------------------------------
// Output directory writer lock, safety checks & core execution engine
// ---------------------------------------------------------------------------

/// Per-resolved-output-directory exclusive writer lock held across MD inspection,
/// stream appends, and checkpoint commits (independent of progress UI / `--no-progress`).
///
/// Backed by the OS kernel advisory exclusive file lock (`File::try_lock`), so:
/// - A second concurrent writer targeting the same canonical directory (including via
///   symlinks or relative paths) fails closed immediately without mutating artifacts.
/// - Process crash (`SIGKILL`) or power loss automatically releases the kernel lock.
/// - The lock file is intentionally left on disk (never unlinked on drop) to prevent
///   both stale-lock errors after crashes and Unix unlink-and-recreate lock races.
struct OutputDirLock {
    _file: fs::File,
}

impl OutputDirLock {
    fn acquire(
        out_dir: &Path,
        resume: bool,
        protected_inputs: &[PathBuf],
    ) -> Result<(PathBuf, Self), RunError> {
        if resume {
            if !out_dir.exists() {
                return Err(error(
                    1,
                    format!(
                        "md restart: unable to read {}: output directory does not exist",
                        out_dir.join("restart.json").display()
                    ),
                ));
            }
        } else {
            fs::create_dir_all(out_dir)?;
        }
        let resolved_dir = fs::canonicalize(out_dir)?;
        if !resolved_dir.is_dir() {
            return Err(error(
                5,
                format!(
                    "md lock: output path {} is not a directory",
                    resolved_dir.display()
                ),
            ));
        }
        let lock_path = resolved_dir.join(MD_LOCK_FILE);
        if let Ok(meta) = fs::symlink_metadata(&lock_path) {
            if !meta.is_file()
                || meta.file_type().is_symlink()
                || (!protected_inputs.is_empty()
                    && protected_inputs.contains(&fs::canonicalize(&lock_path)?))
            {
                return Err(error(
                    5,
                    "refusing nonregular md lock file or input overwrite",
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(error(5, "refusing hard-linked md lock file"));
                }
            }
        }
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| {
                error(
                    5,
                    format!("md lock: unable to open {}: {e}", lock_path.display()),
                )
            })?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(error(5, "refusing nonregular md lock file"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let link_meta = fs::symlink_metadata(&lock_path)?;
            if link_meta.file_type().is_symlink()
                || !link_meta.is_file()
                || link_meta.nlink() > 1
                || meta.nlink() > 1
                || meta.dev() != link_meta.dev()
                || meta.ino() != link_meta.ino()
            {
                return Err(error(
                    5,
                    "refusing nonregular, symlinked, or hard-linked md lock file",
                ));
            }
        }
        match file.try_lock() {
            Ok(()) => {
                let _ = file.set_len(0);
                let _ = file.seek(SeekFrom::Start(0));
                let _ = writeln!(file, "pid={}", std::process::id());
                let _ = file.flush();
                Ok((resolved_dir, Self { _file: file }))
            }
            Err(fs::TryLockError::WouldBlock) => Err(error(
                5,
                format!(
                    "md lock: output directory {} is already locked by another active writer ({}); wait for the active run to finish or choose a different output directory",
                    resolved_dir.display(),
                    lock_path.display()
                ),
            )),
            Err(fs::TryLockError::Error(err)) => Err(error(
                5,
                format!(
                    "md lock: failed to acquire exclusive lock on {}: {err}",
                    lock_path.display()
                ),
            )),
        }
    }
}

fn validate_output_dir(
    out_dir: &Path,
    resume: bool,
    protected_inputs: &[PathBuf],
) -> Result<(), RunError> {
    let output_names = [
        "restart.json",
        "results.json",
        "md.csv",
        "trajectory.extxyz",
    ];
    let has_restart = fs::symlink_metadata(out_dir.join("restart.json")).is_ok();
    for name in output_names {
        let path = out_dir.join(name);
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if !meta.is_file()
                || meta.file_type().is_symlink()
                || (!protected_inputs.is_empty()
                    && protected_inputs.contains(&fs::canonicalize(&path)?))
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
                if has_restart {
                    return Err(error(
                        5,
                        "md outputs already exist; use a new directory or --resume",
                    ));
                }
                return Err(error(
                    5,
                    "md outputs already exist without restart.json (incomplete initial run or prior user files); refusing to overwrite or delete — inspect/clean manually or use a new directory",
                ));
            }
        }
    }
    Ok(())
}

/// Core bounded-checkpoint (`v3`) and append-only streamed MD execution driver.
///
/// Used directly by both the production `baandi md` CLI (`execute`) and integration
/// tests with analytic or mock [`ForceEvaluator`] implementations.
///
/// - Enforces two-phase commit per step: stream append -> bounded atomic `restart.json`
///   (`version = 3`) -> lightweight `results.json` (`schema_version = 2`).
/// - On pre-rename checkpoint failure (definitely not published, e.g. oversized envelope
///   or temp write/sync error), rolls back both stream files to their previous watermarks
///   and preserves the previous readable `restart.json` and `results.json`.
/// - If `restart.json` has already been renamed (or publication state is uncertain, e.g.
///   parent-directory sync failure after rename), preserves both stream files intact and
///   returns a durability error so `--resume` can verify prefixes and recover cleanly.
/// - On `--resume`, fails closed on `v1`/`v2` checkpoints before strict payload decoding,
///   checksum/identity mismatches, truncated streams, or corrupted prefix bytes before
///   any truncation occurs.
#[allow(clippy::too_many_arguments)]
pub fn execute_with_evaluator<E: ForceEvaluator>(
    cell: Cell,
    atoms: &[Atom],
    elements: &[&str],
    species: &[SpeciesPotential<'_>],
    md_config: &BomdConfig,
    evaluator: &mut E,
    out_dir: &Path,
    identity: &str,
    provenance: &Value,
    resume: bool,
    max_steps_this_run: Option<usize>,
    max_restart_bytes: u64,
    sync_every_step: bool,
) -> Result<(), RunError> {
    execute_with_evaluator_checked(
        cell,
        atoms,
        elements,
        species,
        md_config,
        evaluator,
        out_dir,
        identity,
        provenance,
        &[],
        resume,
        max_steps_this_run,
        max_restart_bytes,
        sync_every_step,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_with_evaluator_checked<E: ForceEvaluator>(
    cell: Cell,
    atoms: &[Atom],
    elements: &[&str],
    species: &[SpeciesPotential<'_>],
    md_config: &BomdConfig,
    evaluator: &mut E,
    out_dir: &Path,
    identity: &str,
    provenance: &Value,
    protected_inputs: &[PathBuf],
    resume: bool,
    max_steps_this_run: Option<usize>,
    max_restart_bytes: u64,
    sync_every_step: bool,
) -> Result<(), RunError> {
    execute_with_evaluator_with_dir_sync(
        cell,
        atoms,
        elements,
        species,
        md_config,
        evaluator,
        out_dir,
        identity,
        provenance,
        protected_inputs,
        resume,
        max_steps_this_run,
        max_restart_bytes,
        sync_every_step,
        sync_parent_dir_os,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_with_evaluator_with_dir_sync<E, F>(
    cell: Cell,
    atoms: &[Atom],
    elements: &[&str],
    species: &[SpeciesPotential<'_>],
    md_config: &BomdConfig,
    evaluator: &mut E,
    out_dir: &Path,
    identity: &str,
    provenance: &Value,
    protected_inputs: &[PathBuf],
    resume: bool,
    max_steps_this_run: Option<usize>,
    max_restart_bytes: u64,
    sync_every_step: bool,
    sync_parent: F,
) -> Result<(), RunError>
where
    E: ForceEvaluator,
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    if elements.len() != atoms.len() {
        return Err(error(1, "md: elements length must match atom count"));
    }
    let engine_settings = md_config.to_engine_settings(atoms.len())?;
    // Acquire the exclusive per-resolved-directory writer lock BEFORE inspecting or
    // mutating any artifacts, and hold `_dir_lock` through all stream/checkpoint commits.
    let (resolved_out_dir, _dir_lock) = OutputDirLock::acquire(out_dir, resume, protected_inputs)?;
    execute_with_evaluator_locked_body(
        cell,
        atoms,
        elements,
        species,
        md_config,
        engine_settings,
        evaluator,
        resolved_out_dir.as_path(),
        identity,
        provenance,
        protected_inputs,
        resume,
        max_steps_this_run,
        max_restart_bytes,
        sync_every_step,
        sync_parent,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_with_evaluator_locked_body<E, F>(
    cell: Cell,
    atoms: &[Atom],
    elements: &[&str],
    species: &[SpeciesPotential<'_>],
    md_config: &BomdConfig,
    engine_settings: MdSettings,
    evaluator: &mut E,
    out_dir: &Path,
    identity: &str,
    provenance: &Value,
    protected_inputs: &[PathBuf],
    resume: bool,
    max_steps_this_run: Option<usize>,
    max_restart_bytes: u64,
    sync_every_step: bool,
    mut sync_parent: F,
) -> Result<(), RunError>
where
    E: ForceEvaluator,
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    validate_output_dir(out_dir, resume, protected_inputs)?;

    let restart_path = out_dir.join("restart.json");
    let target_steps = engine_settings.steps;

    let (mut driver, mut accumulator, mut streams) = if resume {
        let record = load_restart_with_limit(&restart_path, max_restart_bytes)?;
        let driver = MdDriver::from_restart(
            cell.clone(),
            atoms,
            engine_settings.clone(),
            identity,
            record.to_engine(),
        )
        .map_err(crate::run::engine_error)?;
        let accumulator = record.running_stats.to_engine();
        accumulator.validate().map_err(crate::run::engine_error)?;
        let streams = StreamState::recover_for_resume(
            out_dir,
            &cell,
            atoms.len(),
            &record.streams,
            protected_inputs,
        )?;
        (driver, accumulator, streams)
    } else {
        let driver = MdDriver::new(
            cell.clone(),
            atoms,
            species,
            engine_settings.clone(),
            evaluator,
            identity.to_string(),
        )
        .map_err(crate::run::engine_error)?;
        let frame0 = driver.current_frame();
        let accumulator = MdSummaryAccumulator::new_from_frame(&frame0);
        accumulator.validate().map_err(crate::run::engine_error)?;

        let mut streams = StreamState::create_fresh(out_dir, &cell, atoms.len())?;
        let initial_status = if driver.state().step >= target_steps {
            "completed"
        } else {
            "running"
        };

        // Two-phase commit for step 0: stream header+frame0 -> restart.json -> results.json.
        let prev0 = match streams.append_frame(true, &frame0, elements, sync_every_step) {
            Ok(prev) => prev,
            Err(err) => {
                drop(streams);
                let _ = fs::remove_file(out_dir.join("md.csv"));
                let _ = fs::remove_file(out_dir.join("trajectory.extxyz"));
                return Err(err);
            }
        };
        let snap0 = driver.restart_snapshot();
        let watermarks0 = streams.watermarks();
        let restart0 = match build_restart_record_v3(
            &snap0,
            &accumulator,
            watermarks0.clone(),
            initial_status,
        ) {
            Ok(rec) => rec,
            Err(err) => {
                let _ = streams.rollback(prev0, sync_every_step);
                drop(streams);
                let _ = fs::remove_file(out_dir.join("md.csv"));
                let _ = fs::remove_file(out_dir.join("trajectory.extxyz"));
                return Err(err);
            }
        };
        if let Err(err) = save_restart_with_limit_sync_hook(
            &restart_path,
            &restart0,
            max_restart_bytes,
            sync_every_step,
            &mut sync_parent,
        ) {
            match err {
                AtomicWriteError::NotPublished(run_err) => {
                    let _ = streams.rollback(prev0, sync_every_step);
                    drop(streams);
                    let _ = fs::remove_file(out_dir.join("md.csv"));
                    let _ = fs::remove_file(out_dir.join("trajectory.extxyz"));
                    return Err(run_err);
                }
                AtomicWriteError::PublishedOrUncertain(run_err) => {
                    // `restart.json` may already be visible on disk referencing step 0's
                    // stream watermarks; preserve both streams intact for `--resume`.
                    return Err(run_err);
                }
            }
        }
        write_results_v2_with_hook(
            out_dir,
            &driver,
            &accumulator,
            &frame0,
            &watermarks0,
            elements,
            md_config,
            provenance,
            initial_status,
            sync_every_step,
            &mut sync_parent,
        )?;
        (driver, accumulator, streams)
    };

    // If resuming a run that already completed (or regenerating results.json with no new steps).
    if resume && driver.state().step >= target_steps {
        let latest_frame = driver.current_frame();
        let watermarks = streams.watermarks();
        write_checkpoint_and_results_with_hook(
            out_dir,
            &restart_path,
            &driver,
            &accumulator,
            &latest_frame,
            &watermarks,
            elements,
            md_config,
            provenance,
            "completed",
            max_restart_bytes,
            sync_every_step,
            &mut sync_parent,
        )?;
        if !sync_every_step {
            streams.sync_all()?;
        }
        return Ok(());
    }

    let mut steps_taken_this_run = 0usize;
    while driver.state().step < target_steps {
        if max_steps_this_run.is_some_and(|limit| steps_taken_this_run >= limit) {
            break;
        }
        match driver.step(evaluator) {
            Ok(frame) => {
                steps_taken_this_run += 1;
                let mut next_accumulator = accumulator.clone();
                next_accumulator.record(&frame);
                next_accumulator
                    .validate()
                    .map_err(crate::run::engine_error)?;
                let status = if driver.state().step >= target_steps {
                    "completed"
                } else {
                    "running"
                };

                // Phase 1: append single frame to md.csv and trajectory.extxyz.
                let prev_streams =
                    streams.append_frame(false, &frame, elements, sync_every_step)?;

                // Phase 2: atomically write bounded restart.json (size-checked BEFORE rename).
                let snap = driver.restart_snapshot();
                let watermarks = streams.watermarks();
                let restart_record =
                    build_restart_record_v3(&snap, &next_accumulator, watermarks.clone(), status)?;
                if let Err(err) = save_restart_with_limit_sync_hook(
                    &restart_path,
                    &restart_record,
                    max_restart_bytes,
                    sync_every_step,
                    &mut sync_parent,
                ) {
                    match err {
                        AtomicWriteError::NotPublished(run_err) => {
                            streams.rollback(prev_streams, sync_every_step)?;
                            return Err(run_err);
                        }
                        AtomicWriteError::PublishedOrUncertain(run_err) => {
                            // `restart.json` may already be visible on disk referencing this
                            // step's stream watermarks; preserve both streams intact for `--resume`.
                            return Err(run_err);
                        }
                    }
                }
                accumulator = next_accumulator;

                // Phase 3: atomically write lightweight results.json (schema_version = 2).
                write_results_v2_with_hook(
                    out_dir,
                    &driver,
                    &accumulator,
                    &frame,
                    &watermarks,
                    elements,
                    md_config,
                    provenance,
                    status,
                    sync_every_step,
                    &mut sync_parent,
                )?;
            }
            Err(scf_err) => {
                // Transactional guarantee: `driver.state()` is untouched and nothing was
                // appended to the streams. Record status = "failed" with the unchanged
                // watermarks in restart.json and results.json.
                let latest_frame = driver.current_frame();
                let watermarks = streams.watermarks();
                write_checkpoint_and_results_with_hook(
                    out_dir,
                    &restart_path,
                    &driver,
                    &accumulator,
                    &latest_frame,
                    &watermarks,
                    elements,
                    md_config,
                    provenance,
                    "failed",
                    max_restart_bytes,
                    sync_every_step,
                    &mut sync_parent,
                )?;
                if !sync_every_step {
                    streams.sync_all()?;
                }
                return Err(crate::run::engine_error(scf_err));
            }
        }
    }

    if !sync_every_step {
        streams.sync_all()?;
    }

    Ok(())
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
/// Reads `[md.bomd]` (or defaults when omitted) and writes bounded `v3`
/// `restart.json`, lightweight `results.json` (`schema_version = 2`), and
/// crash-safe append-only 19-column `md.csv` and `trajectory.extxyz` into `out`.
///
/// **Nuclear-only restart contract (`v3`):** When `resume` is true, validates
/// `out/restart.json` (`version = 3`, failing closed before strict payload
/// decoding without mutation on legacy `version 1` full-history or `version 2`
/// 17-column NVE CSV checkpoints; in-flight `v2` runs retain their original
/// `v2` binary/input, and any future migration requires a new output segment
/// and separate approval), verifies `[0..watermark]` SHA-256 prefixes of both
/// stream files before truncating any torn trailing bytes, and continues from
/// the latest accepted nuclear state (`IonicSeed` is not persisted across
/// process restarts). With default `warm_start = true`, the first resumed step
/// runs a fresh (cold) SCF and then reuses the electronic seed on subsequent
/// steps; bit-exact split-resume continuity is reserved strictly for qualified
/// `warm_start = false` fixtures. Both writer and reader enforce
/// [`MAX_RESTART_BYTES`] (`512 MiB`) before atomic replacement so an oversized
/// checkpoint preserves the previous readable state and stream watermarks.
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

    execute_with_evaluator_checked(
        cell,
        &atoms,
        &elements,
        &species_refs,
        md_config,
        &mut evaluator,
        out,
        &identity,
        &provenance,
        &inputs,
        resume,
        None,
        MAX_RESTART_BYTES,
        true,
    )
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

        // Reject unsupported ensembles at TOML parse time (fail closed, no NPT).
        assert!(toml::from_str::<BomdConfig>("ensemble = \"nvt\"").is_err());
        assert!(toml::from_str::<BomdConfig>("ensemble = \"npt\"").is_err());
        assert!(toml::from_str::<BomdConfig>("unknown_key = 1").is_err());

        // Reject thermostat bath params under NVE.
        for bad_nve in [
            "thermostat_temperature_k = 300.0",
            "thermostat_tau_fs = 10.0",
            "thermostat_seed = 42",
        ] {
            let parsed: BomdConfig = toml::from_str(bad_nve).unwrap();
            assert!(
                parsed.to_engine_settings(2).is_err(),
                "expected error for {bad_nve}"
            );
        }

        // NVT CSVR requires positive finite temperature and tau; seed defaults to 0.
        let nvt_missing_temp: BomdConfig =
            toml::from_str("ensemble = \"nvt_csvr\"\nthermostat_tau_fs = 10.0").unwrap();
        assert!(nvt_missing_temp.to_engine_settings(2).is_err());

        let nvt_missing_tau: BomdConfig =
            toml::from_str("ensemble = \"nvt_csvr\"\nthermostat_temperature_k = 300.0").unwrap();
        assert!(nvt_missing_tau.to_engine_settings(2).is_err());

        let nvt_bad_tau: BomdConfig = toml::from_str(
            "ensemble = \"nvt_csvr\"\nthermostat_temperature_k = 300.0\nthermostat_tau_fs = 0.0",
        )
        .unwrap();
        assert!(nvt_bad_tau.to_engine_settings(2).is_err());

        let nvt_bad_temp: BomdConfig = toml::from_str(
            "ensemble = \"nvt_csvr\"\nthermostat_temperature_k = -5.0\nthermostat_tau_fs = 10.0",
        )
        .unwrap();
        assert!(nvt_bad_temp.to_engine_settings(2).is_err());

        let nvt_ok: BomdConfig = toml::from_str(
            "ensemble = \"nvt_csvr\"\ndt_fs = 0.5\nsteps = 10\nthermostat_temperature_k = 300.0\nthermostat_tau_fs = 10.0",
        )
        .unwrap();
        let nvt_settings = nvt_ok.to_engine_settings(2).unwrap();
        assert_eq!(
            nvt_settings.ensemble,
            MdEnsemble::NvtCsvr {
                temperature_k: 300.0,
                tau_fs: 10.0,
                seed: 0,
            }
        );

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
    fn formatters_emit_expected_headers_and_units_and_single_frame_delegation() {
        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let frame0 = MdFrame {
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
            thermostat_heat_ha: 0.0,
            conserved_quantity_ha: -1.25,
            temperature_k: 300.0,
            com_momentum_au: [0.0, 0.0, 0.0],
            scf_iterations: 5,
            verified: true,
            verification_coulomb_error_ha: Some(1.0e-13),
        };
        let mut frame1 = frame0.clone();
        frame1.step = 1;
        frame1.time_au = 20.67068667282055;
        frame1.time_fs = 0.5;
        frame1.energy_drift_ha = 1.0e-8;

        let frames = [frame0.clone(), frame1.clone()];
        let xyz_batch = format_extxyz(&cell, &["Si"], &frames);
        let xyz_stream = format!(
            "{}{}",
            format_extxyz_frame(&cell, &["Si"], &frame0),
            format_extxyz_frame(&cell, &["Si"], &frame1)
        );
        assert_eq!(xyz_batch, xyz_stream);

        let single_xyz = format_extxyz_frame(&cell, &["Si"], &frame0);
        let xyz_lines: Vec<&str> = single_xyz.lines().collect();
        assert_eq!(xyz_lines.len(), 3);
        assert_eq!(xyz_lines[0], "1");
        assert!(xyz_lines[1].contains("Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3"));
        assert!(xyz_lines[1].contains("energy="));
        assert!(xyz_lines[1].contains("thermostat_heat="));
        assert!(xyz_lines[1].contains("conserved_quantity="));
        assert!(xyz_lines[1].contains("pbc=\"T T T\""));
        assert!(xyz_lines[2].starts_with("Si "));

        let csv_batch = format_md_csv(&frames);
        let csv_stream = format!(
            "{}{}{}",
            format_md_csv_header(),
            format_md_csv_row(&frame0),
            format_md_csv_row(&frame1)
        );
        assert_eq!(csv_batch, csv_stream);
        assert_eq!(csv_batch.lines().count(), 3);
        assert!(csv_batch.starts_with("step,time_fs,time_au,"));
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

    impl ForceEvaluator for HarmonicTestEvaluator {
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

    fn serialized_envelope_len(record: &RestartRecordV3) -> u64 {
        encode_restart_envelope(record).unwrap().len() as u64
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
        assert_eq!(
            a.thermostat_heat_ha.to_bits(),
            b.thermostat_heat_ha.to_bits()
        );
        assert_eq!(
            a.conserved_quantity_ha.to_bits(),
            b.conserved_quantity_ha.to_bits()
        );
        assert_eq!(a.thermostat_rng_state, b.thermostat_rng_state);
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
            a.verification_coulomb_error_ha.map(F64Bits::to_bits),
            b.verification_coulomb_error_ha.map(F64Bits::to_bits)
        );
    }

    fn assert_restart_record_bit_identical(a: &RestartRecordV3, b: &RestartRecordV3) {
        assert_eq!(a.version, b.version);
        assert_eq!(a.identity_sha256, b.identity_sha256);
        assert_eq!(a.dt_au.to_bits(), b.dt_au.to_bits());
        assert_eq!(
            a.initial_total_energy_ha.to_bits(),
            b.initial_total_energy_ha.to_bits()
        );
        assert_eq!(a.frames_completed, b.frames_completed);
        assert_eq!(a.running_stats, b.running_stats);
        assert_eq!(a.streams, b.streams);
        assert_eq!(a.status, b.status);
        assert_state_record_bit_identical(&a.state, &b.state);
    }

    fn make_driver_and_steps() -> (
        MdDriver,
        MdSummaryAccumulator,
        MdDriver,
        MdSummaryAccumulator,
    ) {
        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let settings = MdSettings {
            dt_fs: 0.5,
            steps: 1,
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
        let acc0 = MdSummaryAccumulator::new_from_frame(&frame0);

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
        let mut acc1 = MdSummaryAccumulator::new_from_frame(&driver1.current_frame());
        let frame1 = driver1.step_nve(&mut eval1).unwrap();
        acc1.record(&frame1);
        (driver0, acc0, driver1, acc1)
    }

    fn make_restart_record_v3(
        driver: &MdDriver,
        acc: &MdSummaryAccumulator,
        bytes: u64,
        status: &str,
    ) -> RestartRecordV3 {
        let snap = driver.restart_snapshot();
        let watermarks = StreamWatermarks {
            md_csv_bytes: bytes,
            md_csv_sha256: sha256(b"csv-prefix"),
            extxyz_bytes: bytes,
            extxyz_sha256: sha256(b"xyz-prefix"),
        };
        build_restart_record_v3(&snap, acc, watermarks, status).unwrap()
    }

    #[test]
    fn restart_limit_exact_boundary_and_reader_off_by_one() {
        assert_eq!(MAX_RESTART_BYTES, 512 * 1024 * 1024);
        assert_eq!(MD_CLI_RESTART_VERSION, 3);
        let dir =
            std::env::temp_dir().join(format!("baandi-md-limit-exact-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.json");

        let (driver0, acc0, _, _) = make_driver_and_steps();
        let record0 = make_restart_record_v3(&driver0, &acc0, 420, "running");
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

        let (driver0, acc0, driver1, acc1) = make_driver_and_steps();
        let record0 = make_restart_record_v3(&driver0, &acc0, 420, "running");
        let record1 = make_restart_record_v3(&driver1, &acc1, 1420, "completed");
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
    fn oversized_step_rolls_back_streams_and_preserves_all_step_k_outputs() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-oversize-rollback-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 1,
            initial_velocities: InitialVelocityMode::ExplicitBohrPerAu,
            velocities: Some(vec![[0.001, -0.0005, 0.0]]),
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": true});

        // First run to completion in a reference dir to measure exact step-1 restart.json size.
        let ref_dir = dir.join("ref");
        let mut ref_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut ref_eval,
            &ref_dir,
            "oversize-id",
            &provenance,
            false,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();
        let step1_len = fs::metadata(ref_dir.join("restart.json")).unwrap().len();

        // Now run step 0 only to capture step-0 reference files.
        let step0_dir = dir.join("step0");
        let mut step0_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut step0_eval,
            &step0_dir,
            "oversize-id",
            &provenance,
            false,
            Some(0),
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();
        let step0_len = fs::metadata(step0_dir.join("restart.json")).unwrap().len();
        assert!(
            step1_len > step0_len,
            "expected step1_len ({step1_len}) > step0_len ({step0_len})"
        );

        // Run full 1-step trajectory with limit = step1_len - 1:
        // step 0 succeeds, step 1 exceeds limit -> MUST roll back md.csv & trajectory.extxyz
        // and preserve step 0's restart.json, results.json, md.csv, trajectory.extxyz bit-for-bit!
        let capped_dir = dir.join("capped");
        let mut capped_eval = HarmonicTestEvaluator;
        let err = execute_with_evaluator(
            cell,
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut capped_eval,
            &capped_dir,
            "oversize-id",
            &provenance,
            false,
            None,
            step1_len - 1,
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, 5);
        assert!(
            err.cause.contains(&step1_len.to_string())
                && err.cause.contains(&(step1_len - 1).to_string())
                && err.cause.contains("previous checkpoint preserved"),
            "unexpected error: {}",
            err.cause
        );
        assert_no_tmp_files(&capped_dir);

        for name in [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ] {
            assert_eq!(
                fs::read(capped_dir.join(name)).unwrap(),
                fs::read(step0_dir.join(name)).unwrap(),
                "{name} was not preserved bit-for-bit after step-1 oversize rollback"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_v1_restart_is_rejected_fail_closed_without_mutation() {
        let dir =
            std::env::temp_dir().join(format!("baandi-md-legacy-v1-reject-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.json");

        let legacy_payload = json!({
            "version": 1,
            "identity_sha256": "legacy-id",
            "dt_au": {"f64_bits": 4626520105397321728u64},
            "state": {},
            "initial_total_energy_ha": {"f64_bits": 0u64},
            "frames_completed": 1,
            "frames": [{}],
            "status": "running",
        })
        .to_string();
        let envelope = json!({
            "sha256": sha256(legacy_payload.as_bytes()),
            "payload": legacy_payload,
        });
        let raw = serde_json::to_vec(&envelope).unwrap();
        fs::write(&path, &raw).unwrap();

        let err = load_restart_with_limit(&path, MAX_RESTART_BYTES).unwrap_err();
        assert_eq!(err.code, 1);
        assert!(
            err.cause.contains("version 1") && err.cause.contains("version 3"),
            "expected explicit version 1 vs version 3 migration error, got: {}",
            err.cause
        );
        assert_eq!(
            fs::read(&path).unwrap(),
            raw,
            "legacy v1 restart.json must not be mutated"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_v2_restart_is_rejected_before_strict_decode_without_mutation() {
        let dir =
            std::env::temp_dir().join(format!("baandi-md-legacy-v2-reject-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.json");

        // Authentic Stage A (#212) v2 payload shape: omits v3 NVT/conserved fields
        // (`thermostat_heat_ha`, `conserved_quantity_ha`, `thermostat_rng_state`,
        // `initial_conserved_quantity_ha`, etc.), so strict RestartRecordV3 decoding
        // would fail with a raw serde missing-field error unless version is checked first.
        let v2_payload = json!({
            "version": 2,
            "identity_sha256": "stage-a-v2-id",
            "dt_au": "4034abb245f8c398",
            "state": {
                "step": 1,
                "time_au": "4034abb245f8c398",
                "unwrapped_positions_bohr": [["4014000000000000", "4014000000000000", "4014000000000000"]],
                "fractional_positions": [["3fe0000000000000", "3fe0000000000000", "3fe0000000000000"]],
                "velocities_bohr_per_au": [["0000000000000000", "0000000000000000", "0000000000000000"]],
                "forces_ha_bohr": [["0000000000000000", "0000000000000000", "0000000000000000"]],
                "masses_amu": ["3ff020c49ba5e354"],
                "potential_energy_ha": "bff8000000000000",
                "kinetic_energy_ha": "0000000000000000",
                "total_energy_ha": "bff8000000000000",
                "temperature_k": "0000000000000000",
                "com_momentum_au": ["0000000000000000", "0000000000000000", "0000000000000000"],
                "scf_iterations": 4,
                "verified": true,
                "verification_coulomb_error_ha": "3d3c25c268497682"
            },
            "initial_total_energy_ha": "bff8000000000000",
            "frames_completed": 2,
            "running_stats": {
                "count": 2,
                "initial_total_energy_ha": "bff8000000000000",
                "final_total_energy_ha": "bff8000000000000",
                "max_abs_energy_drift_ha": "0000000000000000",
                "sum_sq_energy_drift_ha": "0000000000000000",
                "sum_temperature_k": "0000000000000000",
                "max_com_momentum_norm_au": "0000000000000000"
            },
            "streams": {
                "md_csv_bytes": 420,
                "md_csv_sha256": sha256(b"v2-csv-prefix"),
                "extxyz_bytes": 420,
                "extxyz_sha256": sha256(b"v2-xyz-prefix")
            },
            "status": "running"
        })
        .to_string();
        let envelope = json!({
            "sha256": sha256(v2_payload.as_bytes()),
            "payload": v2_payload,
        });
        let raw = serde_json::to_vec(&envelope).unwrap();
        fs::write(&path, &raw).unwrap();

        let err = load_restart_with_limit(&path, MAX_RESTART_BYTES).unwrap_err();
        assert_eq!(err.code, 1);
        assert!(
            err.cause.contains("version 2")
                && err.cause.contains("version 3")
                && err.cause.contains("17-column")
                && err.cause.contains("19-column")
                && err.cause.contains("original version 2 binary"),
            "expected actionable version 2 vs version 3 diagnostic (not raw serde error), got: {}",
            err.cause
        );
        assert_eq!(
            fs::read(&path).unwrap(),
            raw,
            "v2 restart.json must not be mutated"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_distinguishes_not_published_from_post_rename_dir_sync_failure() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-atomic-write-variants-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.json");

        let (driver0, acc0, _, _) = make_driver_and_steps();
        let record0 = make_restart_record_v3(&driver0, &acc0, 420, "running");
        let len0 = serialized_envelope_len(&record0);

        // (a) Pre-rename size-limit rejection -> Definitely NotPublished.
        let mut sync_called = false;
        let err = save_restart_with_limit_sync_hook(
            &path,
            &record0,
            len0 - 1,
            true,
            &mut |_target, _parent| {
                sync_called = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            !sync_called,
            "parent dir sync must not be called on pre-rename oversize failure"
        );
        match err {
            AtomicWriteError::NotPublished(run_err) => {
                assert_eq!(run_err.code, 5);
                assert!(run_err.cause.contains("previous checkpoint preserved"));
            }
            AtomicWriteError::PublishedOrUncertain(run_err) => {
                panic!("expected NotPublished for oversize rejection, got: {run_err:?}");
            }
        }
        assert!(!path.exists());
        assert_no_tmp_files(&dir);

        // (b) Post-rename parent-directory sync failure -> PublishedOrUncertain, file visible.
        let err = save_restart_with_limit_sync_hook(
            &path,
            &record0,
            MAX_RESTART_BYTES,
            true,
            &mut |_target, _parent| {
                Err(std::io::Error::other(
                    "injected parent directory sync failure",
                ))
            },
        )
        .unwrap_err();
        match err {
            AtomicWriteError::PublishedOrUncertain(run_err) => {
                assert_eq!(run_err.code, 5);
                assert!(
                    run_err.cause.contains("renamed")
                        && run_err.cause.contains("parent directory")
                        && run_err.cause.contains("durability uncertain")
                        && run_err.cause.contains("streams preserved")
                        && run_err
                            .cause
                            .contains("injected parent directory sync failure"),
                    "unexpected durability error: {}",
                    run_err.cause
                );
            }
            AtomicWriteError::NotPublished(run_err) => {
                panic!("expected PublishedOrUncertain after rename, got: {run_err:?}");
            }
        }
        assert!(
            path.exists(),
            "renamed restart.json must remain visible after parent dir sync failure"
        );
        assert_no_tmp_files(&dir);
        let reopened = load_restart_with_limit(&path, MAX_RESTART_BYTES).unwrap();
        assert_restart_record_bit_identical(&record0, &reopened);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_step0_cleans_up_streams_before_rename() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-step0-oversize-cleanup-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 2,
            initial_velocities: InitialVelocityMode::ExplicitBohrPerAu,
            velocities: Some(vec![[0.001, -0.0005, 0.0]]),
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": true});

        let ref_dir = dir.join("ref-step0");
        let mut ref_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut ref_eval,
            &ref_dir,
            "step0-oversize-id",
            &provenance,
            false,
            Some(0),
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();
        let step0_len = fs::metadata(ref_dir.join("restart.json")).unwrap().len();

        let capped_dir = dir.join("capped-step0");
        let mut capped_eval = HarmonicTestEvaluator;
        let err = execute_with_evaluator(
            cell,
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut capped_eval,
            &capped_dir,
            "step0-oversize-id",
            &provenance,
            false,
            None,
            step0_len - 1,
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, 5);
        assert!(err.cause.contains("previous checkpoint preserved"));
        assert_no_tmp_files(&capped_dir);
        for name in [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ] {
            assert!(
                !capped_dir.join(name).exists(),
                "pre-rename step-0 failure should leave no {name}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn step0_post_rename_dir_sync_failure_preserves_streams_and_resumes_bit_identically() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-step0-dir-sync-fail-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 5,
            initial_velocities: InitialVelocityMode::ExplicitBohrPerAu,
            velocities: Some(vec![[0.001, -0.0005, 0.0]]),
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": "step0-dir-sync"});

        // Reference uninterrupted 5-step run.
        let ref_dir = dir.join("ref");
        let mut ref_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut ref_eval,
            &ref_dir,
            "dir-sync-step0-id",
            &provenance,
            false,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();

        // Inject parent-directory sync failure on step 0's restart.json AFTER rename succeeds.
        let run_dir = dir.join("run");
        let mut run_eval = HarmonicTestEvaluator;
        let mut restart_sync_calls = 0usize;
        let err = execute_with_evaluator_with_dir_sync(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut run_eval,
            &run_dir,
            "dir-sync-step0-id",
            &provenance,
            &[],
            false,
            None,
            MAX_RESTART_BYTES,
            true,
            |target, parent| {
                if target.file_name().and_then(|n| n.to_str()) == Some("restart.json") {
                    restart_sync_calls += 1;
                    if restart_sync_calls == 1 {
                        return Err(std::io::Error::other("injected step-0 dir sync failure"));
                    }
                }
                sync_parent_dir_os(target, parent)
            },
        )
        .unwrap_err();
        assert_eq!(restart_sync_calls, 1);
        assert_eq!(err.code, 5);
        assert!(
            err.cause.contains("renamed")
                && err.cause.contains("parent directory")
                && err.cause.contains("durability uncertain")
                && err.cause.contains("streams preserved")
                && err.cause.contains("injected step-0 dir sync failure"),
            "unexpected step-0 durability error: {}",
            err.cause
        );
        assert_no_tmp_files(&run_dir);

        // Step-0 restart.json is visible and BOTH streams remain intact with matching prefixes.
        let checkpoint =
            load_restart_with_limit(&run_dir.join("restart.json"), MAX_RESTART_BYTES).unwrap();
        assert_eq!(checkpoint.state.step, 0);
        assert_eq!(checkpoint.frames_completed, 1);
        assert_eq!(checkpoint.status, "running");
        assert!(
            !run_dir.join("results.json").exists(),
            "results.json should not be written after step-0 durability error"
        );
        let csv_bytes = fs::read(run_dir.join("md.csv")).unwrap();
        let xyz_bytes = fs::read(run_dir.join("trajectory.extxyz")).unwrap();
        assert_eq!(csv_bytes.len() as u64, checkpoint.streams.md_csv_bytes);
        assert_eq!(sha256(&csv_bytes), checkpoint.streams.md_csv_sha256);
        assert_eq!(xyz_bytes.len() as u64, checkpoint.streams.extxyz_bytes);
        assert_eq!(sha256(&xyz_bytes), checkpoint.streams.extxyz_sha256);

        // Resuming with healthy parent-directory sync recovers cleanly and matches reference bit-for-bit.
        let mut resume_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell,
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut resume_eval,
            &run_dir,
            "dir-sync-step0-id",
            &provenance,
            true,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();
        assert_no_tmp_files(&run_dir);
        for name in [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ] {
            assert_eq!(
                fs::read(run_dir.join(name)).unwrap(),
                fs::read(ref_dir.join(name)).unwrap(),
                "{name} mismatch after resuming from step-0 post-rename dir-sync failure"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn later_step_post_rename_dir_sync_failure_preserves_streams_and_resumes_bit_identically() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-later-step-dir-sync-fail-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 5,
            initial_velocities: InitialVelocityMode::ExplicitBohrPerAu,
            velocities: Some(vec![[0.001, -0.0005, 0.0]]),
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": "later-step-dir-sync"});

        // Reference uninterrupted 5-step run.
        let ref_dir = dir.join("ref");
        let mut ref_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut ref_eval,
            &ref_dir,
            "dir-sync-later-id",
            &provenance,
            false,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();

        // Test both an intermediate step (step 2 -> 3rd restart sync) and the final step (step 5 -> 6th restart sync).
        for (label, fail_step, expected_status) in [
            ("mid-step-2", 2usize, "running"),
            ("final-step-5", 5usize, "completed"),
        ] {
            let run_dir = dir.join(label);
            let mut run_eval = HarmonicTestEvaluator;
            let mut restart_sync_calls = 0usize;
            let target_call = fail_step + 1; // step 0 is call #1, step k is call #(k+1)
            let err = execute_with_evaluator_with_dir_sync(
                cell.clone(),
                &atoms,
                &["H"],
                &[],
                &md_cfg,
                &mut run_eval,
                &run_dir,
                "dir-sync-later-id",
                &provenance,
                &[],
                false,
                None,
                MAX_RESTART_BYTES,
                true,
                |target, parent| {
                    if target.file_name().and_then(|n| n.to_str()) == Some("restart.json") {
                        restart_sync_calls += 1;
                        if restart_sync_calls == target_call {
                            return Err(std::io::Error::other(format!(
                                "injected {label} dir sync failure"
                            )));
                        }
                    }
                    sync_parent_dir_os(target, parent)
                },
            )
            .unwrap_err();
            assert_eq!(restart_sync_calls, target_call);
            assert_eq!(err.code, 5);
            assert!(
                err.cause.contains("renamed")
                    && err.cause.contains("parent directory")
                    && err.cause.contains("durability uncertain")
                    && err.cause.contains("streams preserved")
                    && err
                        .cause
                        .contains(&format!("injected {label} dir sync failure")),
                "{label}: unexpected durability error: {}",
                err.cause
            );
            assert_no_tmp_files(&run_dir);

            // Visible restart.json has advanced to `fail_step`, and both streams were NOT rolled back.
            let checkpoint =
                load_restart_with_limit(&run_dir.join("restart.json"), MAX_RESTART_BYTES).unwrap();
            assert_eq!(checkpoint.state.step, fail_step);
            assert_eq!(checkpoint.frames_completed, fail_step + 1);
            assert_eq!(checkpoint.status, expected_status);
            let csv_bytes = fs::read(run_dir.join("md.csv")).unwrap();
            let xyz_bytes = fs::read(run_dir.join("trajectory.extxyz")).unwrap();
            assert_eq!(csv_bytes.len() as u64, checkpoint.streams.md_csv_bytes);
            assert_eq!(sha256(&csv_bytes), checkpoint.streams.md_csv_sha256);
            assert_eq!(xyz_bytes.len() as u64, checkpoint.streams.extxyz_bytes);
            assert_eq!(sha256(&xyz_bytes), checkpoint.streams.extxyz_sha256);

            // results.json is still cleanly readable from the previous step (fail_step - 1).
            let stale_results: Value =
                serde_json::from_slice(&fs::read(run_dir.join("results.json")).unwrap()).unwrap();
            assert_eq!(
                stale_results["md"]["steps_completed"].as_u64(),
                Some((fail_step - 1) as u64)
            );

            // Resuming with healthy parent-directory sync verifies intact prefixes and matches ref bit-for-bit.
            let mut resume_eval = HarmonicTestEvaluator;
            execute_with_evaluator(
                cell.clone(),
                &atoms,
                &["H"],
                &[],
                &md_cfg,
                &mut resume_eval,
                &run_dir,
                "dir-sync-later-id",
                &provenance,
                true,
                None,
                MAX_RESTART_BYTES,
                true,
            )
            .unwrap();
            assert_no_tmp_files(&run_dir);
            for name in [
                "restart.json",
                "results.json",
                "md.csv",
                "trajectory.extxyz",
            ] {
                assert_eq!(
                    fs::read(run_dir.join(name)).unwrap(),
                    fs::read(ref_dir.join(name)).unwrap(),
                    "{label}: {name} mismatch after resuming from post-rename dir-sync failure"
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partial_initial_stream_creation_cleans_owned_csv_without_deleting_prior_xyz() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-partial-stream-init-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();

        // Pre-populate a prior user trajectory.extxyz without md.csv.
        let prior_xyz = b"PRIOR USER TRAJECTORY DATA - DO NOT DELETE\n";
        fs::write(dir.join("trajectory.extxyz"), prior_xyz).unwrap();

        let err = StreamState::create_fresh(&dir, &cell, 1)
            .err()
            .expect("create_fresh must fail when trajectory.extxyz already exists");
        assert_eq!(err.code, 5);
        assert!(
            !dir.join("md.csv").exists(),
            "freshly created md.csv owned by the failed pre-commit attempt must be cleaned up"
        );
        assert_eq!(
            fs::read(dir.join("trajectory.extxyz")).unwrap(),
            prior_xyz,
            "prior user trajectory.extxyz must never be deleted or modified"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_stream_without_restart_refuses_fresh_and_resume_without_deleting_user_output() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-orphan-stream-guard-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 2,
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": "orphan-stream-guard"});

        for (case_name, orphan_file, sentinel) in [
            (
                "orphan_csv",
                "md.csv",
                b"prior user csv content\n".as_slice(),
            ),
            (
                "orphan_xyz",
                "trajectory.extxyz",
                b"prior user extxyz content\n".as_slice(),
            ),
        ] {
            let run_dir = dir.join(case_name);
            fs::create_dir_all(&run_dir).unwrap();
            fs::write(run_dir.join(orphan_file), sentinel).unwrap();

            // Fresh run must fail closed with explicit safe recovery guidance and never delete the file.
            let mut eval_fresh = HarmonicTestEvaluator;
            let err_fresh = execute_with_evaluator(
                cell.clone(),
                &atoms,
                &["H"],
                &[],
                &md_cfg,
                &mut eval_fresh,
                &run_dir,
                "orphan-guard-id",
                &provenance,
                false,
                None,
                MAX_RESTART_BYTES,
                true,
            )
            .unwrap_err();
            assert_eq!(err_fresh.code, 5, "{case_name}: expected exit code 5");
            assert!(
                err_fresh.cause.contains("without restart.json")
                    && err_fresh.cause.contains("refusing to overwrite or delete"),
                "{case_name}: unexpected orphan guidance: {}",
                err_fresh.cause
            );
            assert_eq!(
                fs::read(run_dir.join(orphan_file)).unwrap(),
                sentinel,
                "{case_name}: fresh run must not delete or modify prior user file"
            );
            assert!(!run_dir.join("restart.json").exists());

            // Resume on the same orphan directory must also fail closed without mutating the orphan.
            let mut eval_resume = HarmonicTestEvaluator;
            let err_resume = execute_with_evaluator(
                cell.clone(),
                &atoms,
                &["H"],
                &[],
                &md_cfg,
                &mut eval_resume,
                &run_dir,
                "orphan-guard-id",
                &provenance,
                true,
                None,
                MAX_RESTART_BYTES,
                true,
            )
            .unwrap_err();
            assert_eq!(err_resume.code, 1, "{case_name}: expected exit code 1");
            assert_eq!(
                fs::read(run_dir.join(orphan_file)).unwrap(),
                sentinel,
                "{case_name}: resume must not delete or modify prior user file"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn output_dir_lock_blocks_concurrent_writer_and_symlink_alias_and_recovers_after_drop() {
        let dir =
            std::env::temp_dir().join(format!("baandi-md-output-dir-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let real_dir = dir.join("real_run");
        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 3,
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": "output-dir-lock"});

        // Establish a step-1 checkpoint first.
        let mut init_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut init_eval,
            &real_dir,
            "lock-test-id",
            &provenance,
            false,
            Some(1),
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();

        #[cfg(unix)]
        let alias_dir = {
            let alias = dir.join("alias_run");
            std::os::unix::fs::symlink(&real_dir, &alias).unwrap();
            alias
        };

        let snapshot_before: Vec<(&str, Vec<u8>)> = [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ]
        .iter()
        .map(|&name| (name, fs::read(real_dir.join(name)).unwrap()))
        .collect();

        // Hold the lock directly and confirm concurrent fresh & resume attempts fail closed.
        let (_resolved, lock) = OutputDirLock::acquire(&real_dir, true, &[]).unwrap();
        for (label, target_dir, resume) in [
            ("direct_fresh", real_dir.as_path(), false),
            ("direct_resume", real_dir.as_path(), true),
            #[cfg(unix)]
            ("symlink_resume", alias_dir.as_path(), true),
        ] {
            let mut eval = HarmonicTestEvaluator;
            let err = execute_with_evaluator(
                cell.clone(),
                &atoms,
                &["H"],
                &[],
                &md_cfg,
                &mut eval,
                target_dir,
                "lock-test-id",
                &provenance,
                resume,
                None,
                MAX_RESTART_BYTES,
                true,
            )
            .unwrap_err();
            assert_eq!(err.code, 5, "{label}: expected exit code 5");
            assert!(
                err.cause
                    .contains("already locked by another active writer"),
                "{label}: unexpected lock error: {}",
                err.cause
            );
            for (name, bytes) in &snapshot_before {
                assert_eq!(
                    &fs::read(real_dir.join(name)).unwrap(),
                    bytes,
                    "{label}: {name} was mutated despite lock rejection"
                );
            }
        }

        // Releasing the lock (leaving `.baandi-md.lock` on disk) allows immediate resume.
        drop(lock);
        assert!(real_dir.join(MD_LOCK_FILE).exists());
        let mut resume_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell,
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut resume_eval,
            &real_dir,
            "lock-test-id",
            &provenance,
            true,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();
        let final_cp =
            load_restart_with_limit(&real_dir.join("restart.json"), MAX_RESTART_BYTES).unwrap();
        assert_eq!(final_cp.state.step, 3);
        assert_eq!(final_cp.status, "completed");

        let _ = fs::remove_dir_all(&dir);
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_with_evaluator_without_lock_for_negative_control<E: ForceEvaluator>(
        cell: Cell,
        atoms: &[Atom],
        elements: &[&str],
        species: &[SpeciesPotential<'_>],
        md_config: &BomdConfig,
        evaluator: &mut E,
        out_dir: &Path,
        identity: &str,
        provenance: &Value,
        resume: bool,
        max_steps_this_run: Option<usize>,
        max_restart_bytes: u64,
        sync_every_step: bool,
    ) -> Result<(), RunError> {
        if elements.len() != atoms.len() {
            return Err(error(1, "md: elements length must match atom count"));
        }
        let engine_settings = md_config.to_engine_settings(atoms.len())?;
        if !resume {
            fs::create_dir_all(out_dir)?;
        }
        let resolved_out_dir = fs::canonicalize(out_dir)?;
        execute_with_evaluator_locked_body(
            cell,
            atoms,
            elements,
            species,
            md_config,
            engine_settings,
            evaluator,
            resolved_out_dir.as_path(),
            identity,
            provenance,
            &[],
            resume,
            max_steps_this_run,
            max_restart_bytes,
            sync_every_step,
            sync_parent_dir_os,
        )
    }

    #[test]
    fn missing_lock_negative_control_allows_concurrent_resume_to_mutate_streams() {
        let dir = std::env::temp_dir().join(format!(
            "baandi-md-missing-lock-neg-ctrl-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let real_dir = dir.join("real_run");
        let cell =
            Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        let atoms = [Atom::new("H", [0.52, 0.5, 0.5])];
        let md_cfg = BomdConfig {
            dt_fs: 0.5,
            steps: 3,
            remove_com_momentum: false,
            warm_start: false,
            ..BomdConfig::default()
        };
        let provenance = json!({"test": "missing-lock-negative-control"});

        // Establish a step-1 checkpoint (header + steps 0, 1 in md.csv).
        let mut init_eval = HarmonicTestEvaluator;
        execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut init_eval,
            &real_dir,
            "neg-ctrl-lock-id",
            &provenance,
            false,
            Some(1),
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();

        // Append an uncommitted torn tail to md.csv so mutation/truncation is unambiguously observable.
        {
            let mut csv = fs::OpenOptions::new()
                .append(true)
                .open(real_dir.join("md.csv"))
                .unwrap();
            csv.write_all(b"2,uncommitted-torn-tail-negative-control")
                .unwrap();
            csv.sync_all().unwrap();
        }
        assert_eq!(
            fs::read_to_string(real_dir.join("md.csv"))
                .unwrap()
                .lines()
                .count(),
            4,
            "expected header + step 0 + step 1 + torn tail (4 lines)"
        );

        let snapshot_before: Vec<(&str, Vec<u8>)> = [
            "restart.json",
            "results.json",
            "md.csv",
            "trajectory.extxyz",
        ]
        .iter()
        .map(|&name| (name, fs::read(real_dir.join(name)).unwrap()))
        .collect();

        // Hold the kernel exclusive lock on `real_dir/.baandi-md.lock`.
        let (_resolved, held_lock) = OutputDirLock::acquire(&real_dir, true, &[]).unwrap();

        // Positive control (WITH lock): production `execute_with_evaluator` fails closed with exit 5
        // and leaves every artifact byte-for-byte untouched (including the torn tail).
        let mut locked_eval = HarmonicTestEvaluator;
        let err = execute_with_evaluator(
            cell.clone(),
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut locked_eval,
            &real_dir,
            "neg-ctrl-lock-id",
            &provenance,
            true,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, 5, "expected exit code 5 while lock is held");
        assert!(
            err.cause
                .contains("already locked by another active writer"),
            "unexpected lock error: {}",
            err.cause
        );
        for (name, expected) in &snapshot_before {
            assert_eq!(
                &fs::read(real_dir.join(name)).unwrap(),
                expected,
                "WITH lock: {name} must not be mutated"
            );
        }

        // Negative control (WITHOUT lock, while `held_lock` is STILL held): bypassing
        // `OutputDirLock::acquire` succeeds, truncates the torn tail, and advances `restart.json`
        // to step 3 — proving the no-mutation invariant fails immediately without the lock.
        let mut unlocked_eval = HarmonicTestEvaluator;
        execute_with_evaluator_without_lock_for_negative_control(
            cell,
            &atoms,
            &["H"],
            &[],
            &md_cfg,
            &mut unlocked_eval,
            &real_dir,
            "neg-ctrl-lock-id",
            &provenance,
            true,
            None,
            MAX_RESTART_BYTES,
            true,
        )
        .unwrap();

        let csv_before = snapshot_before
            .iter()
            .find(|(name, _)| *name == "md.csv")
            .map(|(_, bytes)| bytes.as_slice())
            .unwrap();
        let csv_after = fs::read(real_dir.join("md.csv")).unwrap();
        assert_ne!(
            csv_after.as_slice(),
            csv_before,
            "WITHOUT lock: md.csv must be mutated (torn tail truncated + new steps appended)"
        );
        let csv_after_text = String::from_utf8(csv_after).unwrap();
        assert!(
            !csv_after_text.contains("uncommitted-torn-tail-negative-control"),
            "WITHOUT lock: torn tail should have been truncated:\n{csv_after_text}"
        );
        assert_eq!(
            csv_after_text.lines().count(),
            5,
            "WITHOUT lock: expected header + steps 0..=3 (5 lines), got:\n{csv_after_text}"
        );
        let final_cp =
            load_restart_with_limit(&real_dir.join("restart.json"), MAX_RESTART_BYTES).unwrap();
        assert_eq!(final_cp.state.step, 3);
        assert_eq!(final_cp.status, "completed");

        drop(held_lock);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn output_dir_lock_rejects_symlink_and_hardlink_lock_file() {
        let dir =
            std::env::temp_dir().join(format!("baandi-md-lock-link-guards-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Symlinked `.baandi-md.lock` pointing to an existing regular file must fail closed
        //    without truncating or mutating the target file.
        let sym_dir = dir.join("symlink_case");
        fs::create_dir_all(&sym_dir).unwrap();
        let sym_target = dir.join("symlink_target.txt");
        let sym_sentinel = b"SYMLINK-TARGET-MUST-NOT-BE-TOUCHED\n";
        fs::write(&sym_target, sym_sentinel).unwrap();
        std::os::unix::fs::symlink(&sym_target, sym_dir.join(MD_LOCK_FILE)).unwrap();

        let err = OutputDirLock::acquire(&sym_dir, false, &[])
            .err()
            .expect("symlinked .baandi-md.lock must be rejected");
        assert_eq!(err.code, 5, "symlink lock rejection must use exit code 5");
        assert!(
            err.cause.contains("nonregular"),
            "unexpected symlink lock error: {}",
            err.cause
        );
        assert_eq!(
            fs::read(&sym_target).unwrap(),
            sym_sentinel,
            "symlink target must not be truncated or overwritten"
        );

        // 2. Dangling symlink `.baandi-md.lock` must fail closed without creating the target.
        let dangling_dir = dir.join("dangling_symlink_case");
        fs::create_dir_all(&dangling_dir).unwrap();
        let dangling_target = dir.join("dangling_target_must_not_exist.txt");
        std::os::unix::fs::symlink(&dangling_target, dangling_dir.join(MD_LOCK_FILE)).unwrap();

        let err = OutputDirLock::acquire(&dangling_dir, false, &[])
            .err()
            .expect("dangling symlink .baandi-md.lock must be rejected");
        assert_eq!(
            err.code, 5,
            "dangling symlink lock rejection must use exit code 5"
        );
        assert!(
            err.cause.contains("nonregular"),
            "unexpected dangling symlink lock error: {}",
            err.cause
        );
        assert!(
            !dangling_target.exists(),
            "dangling symlink target must not be created"
        );

        // 3. Hard-linked `.baandi-md.lock` must fail closed without touching the linked file.
        let hard_dir = dir.join("hardlink_case");
        fs::create_dir_all(&hard_dir).unwrap();
        let hard_target = dir.join("hardlink_target.txt");
        let hard_sentinel = b"HARDLINK-TARGET-MUST-NOT-BE-TOUCHED\n";
        fs::write(&hard_target, hard_sentinel).unwrap();
        fs::hard_link(&hard_target, hard_dir.join(MD_LOCK_FILE)).unwrap();

        let err = OutputDirLock::acquire(&hard_dir, false, &[])
            .err()
            .expect("hard-linked .baandi-md.lock must be rejected");
        assert_eq!(err.code, 5, "hardlink lock rejection must use exit code 5");
        assert!(
            err.cause.contains("hard-linked"),
            "unexpected hardlink lock error: {}",
            err.cause
        );
        assert_eq!(
            fs::read(&hard_target).unwrap(),
            hard_sentinel,
            "hardlink target must not be truncated or overwritten"
        );

        // 4. Directory at `.baandi-md.lock` (non-regular) must also fail closed.
        let dir_case = dir.join("directory_lock_case");
        fs::create_dir_all(dir_case.join(MD_LOCK_FILE)).unwrap();
        let err = OutputDirLock::acquire(&dir_case, false, &[])
            .err()
            .expect("directory .baandi-md.lock must be rejected");
        assert_eq!(err.code, 5, "directory lock rejection must use exit code 5");
        assert!(
            err.cause.contains("nonregular"),
            "unexpected directory lock error: {}",
            err.cause
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
