//! Transactional file-backed checkpoint persistence and atomic artifact writer
//! for experimental KKR-ASA / single-site CPA SCF (Workstream C, Issue #221).
//!
//! All file I/O, JSON serialization, and SHA-256 integrity checks live in
//! `dft-cli` (ADR 0017 / `ownership.toml`), implementing the pure domain trait
//! [`dft_physics::kkr::scf_contract::KkrScfCheckpointStore`].

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dft_physics::kkr::scf_contract::{
    KKR_SCF_STATE_SCHEMA_VERSION, KkrScfAcceptedState, KkrScfCheckpointStore, KkrScfComponentState,
    KkrScfError, KkrScfResiduals,
};
use dft_physics::kkr::w2_contract::KkrCheckpointPhysicsFingerprint;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compute lowercase 64-character hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Atomically write `bytes` to `path` via a unique sibling temporary file,
/// `File::sync_all()`, and `std::fs::rename()`.
///
/// On any I/O failure the temporary file is removed and any pre-existing file
/// at `path` remains completely intact.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), KkrScfError> {
    let file_name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        KkrScfError::CheckpointIo(format!(
            "atomic write target '{}' has no valid file name",
            path.display()
        ))
    })?;

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p).map_err(|e| {
                KkrScfError::CheckpointIo(format!(
                    "failed to create parent directory '{}': {e}",
                    p.display()
                ))
            })?;
            p
        }
        _ => Path::new("."),
    };

    let pid = std::process::id();
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

    let write_result = (|| -> Result<(), KkrScfError> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| {
                KkrScfError::CheckpointIo(format!(
                    "failed to create temporary file '{}': {e}",
                    tmp_path.display()
                ))
            })?;
        file.write_all(bytes).map_err(|e| {
            KkrScfError::CheckpointIo(format!(
                "failed to write temporary file '{}': {e}",
                tmp_path.display()
            ))
        })?;
        file.sync_all().map_err(|e| {
            KkrScfError::CheckpointIo(format!(
                "failed to sync temporary file '{}': {e}",
                tmp_path.display()
            ))
        })?;
        drop(file);

        fs::rename(&tmp_path, path).map_err(|e| {
            KkrScfError::CheckpointIo(format!(
                "failed to atomically rename '{}' -> '{}': {e}",
                tmp_path.display(),
                path.display()
            ))
        })?;

        #[cfg(unix)]
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrCheckpointPhysicsFingerprintDto {
    valence_relativity: String,
    valence_speed_of_light_au: Option<f64>,
    xc_functional: String,
    core_mode: String,
    core_speed_of_light_au: Option<f64>,
    core_shell_specs: Vec<Vec<(usize, isize)>>,
    electrostatics_model: String,
    beta_scr: Option<f64>,
    alpha_onsite: Option<f64>,
}

impl From<&KkrCheckpointPhysicsFingerprint> for KkrCheckpointPhysicsFingerprintDto {
    fn from(fp: &KkrCheckpointPhysicsFingerprint) -> Self {
        Self {
            valence_relativity: fp.valence_relativity.clone(),
            valence_speed_of_light_au: fp.valence_speed_of_light_au,
            xc_functional: fp.xc_functional.clone(),
            core_mode: fp.core_mode.clone(),
            core_speed_of_light_au: fp.core_speed_of_light_au,
            core_shell_specs: fp.core_shell_specs.clone(),
            electrostatics_model: fp.electrostatics_model.clone(),
            beta_scr: fp.beta_scr,
            alpha_onsite: fp.alpha_onsite,
        }
    }
}

impl From<KkrCheckpointPhysicsFingerprintDto> for KkrCheckpointPhysicsFingerprint {
    fn from(dto: KkrCheckpointPhysicsFingerprintDto) -> Self {
        Self {
            valence_relativity: dto.valence_relativity,
            valence_speed_of_light_au: dto.valence_speed_of_light_au,
            xc_functional: dto.xc_functional,
            core_mode: dto.core_mode,
            core_speed_of_light_au: dto.core_speed_of_light_au,
            core_shell_specs: dto.core_shell_specs,
            electrostatics_model: dto.electrostatics_model,
            beta_scr: dto.beta_scr,
            alpha_onsite: dto.alpha_onsite,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrCheckpointEnvelope {
    schema_version: u32,
    payload_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    physics_fingerprint: Option<KkrCheckpointPhysicsFingerprintDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    physics_fingerprint_sha256: Option<String>,
    state: KkrScfStateDto,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrScfResidualsDto {
    energy_diff_ha: Option<f64>,
    charge_neutrality_err: f64,
    density_rms: f64,
    potential_rms_ha: f64,
    max_cpa_t_residual: f64,
    max_cpa_tau_residual: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrScfComponentStateDto {
    label: String,
    concentration: f64,
    atomic_number_z: f64,
    core_electrons: f64,
    r_bohr: Vec<f64>,
    v_in_ha: Vec<f64>,
    v_out_ha: Vec<f64>,
    n_val_r: Vec<f64>,
    n_core_r: Vec<f64>,
    valence_electrons: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KkrScfStateDto {
    schema_version: u32,
    iteration: usize,
    e_fermi_ha: f64,
    v_mtz_ha: f64,
    total_energy_ha: f64,
    residuals: KkrScfResidualsDto,
    components: Vec<KkrScfComponentStateDto>,
    converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lmax: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    k_mesh: Option<[usize; 3]>,
}

impl From<&KkrScfAcceptedState> for KkrScfStateDto {
    fn from(s: &KkrScfAcceptedState) -> Self {
        Self {
            schema_version: s.schema_version,
            iteration: s.iteration,
            e_fermi_ha: s.e_fermi_ha,
            v_mtz_ha: s.v_mtz_ha,
            total_energy_ha: s.total_energy_ha,
            residuals: KkrScfResidualsDto {
                energy_diff_ha: s.residuals.energy_diff_ha,
                charge_neutrality_err: s.residuals.charge_neutrality_err,
                density_rms: s.residuals.density_rms,
                potential_rms_ha: s.residuals.potential_rms_ha,
                max_cpa_t_residual: s.residuals.max_cpa_t_residual,
                max_cpa_tau_residual: s.residuals.max_cpa_tau_residual,
            },
            components: s
                .components
                .iter()
                .map(|c| KkrScfComponentStateDto {
                    label: c.label.clone(),
                    concentration: c.concentration,
                    atomic_number_z: c.atomic_number_z,
                    core_electrons: c.core_electrons,
                    r_bohr: c.r_bohr.clone(),
                    v_in_ha: c.v_in_ha.clone(),
                    v_out_ha: c.v_out_ha.clone(),
                    n_val_r: c.n_val_r.clone(),
                    n_core_r: c.n_core_r.clone(),
                    valence_electrons: c.valence_electrons,
                })
                .collect(),
            converged: s.converged,
            lmax: s.lmax,
            k_mesh: s.k_mesh,
        }
    }
}

impl From<KkrScfStateDto> for KkrScfAcceptedState {
    fn from(dto: KkrScfStateDto) -> Self {
        Self {
            schema_version: dto.schema_version,
            iteration: dto.iteration,
            e_fermi_ha: dto.e_fermi_ha,
            v_mtz_ha: dto.v_mtz_ha,
            total_energy_ha: dto.total_energy_ha,
            residuals: KkrScfResiduals {
                energy_diff_ha: dto.residuals.energy_diff_ha,
                charge_neutrality_err: dto.residuals.charge_neutrality_err,
                density_rms: dto.residuals.density_rms,
                potential_rms_ha: dto.residuals.potential_rms_ha,
                max_cpa_t_residual: dto.residuals.max_cpa_t_residual,
                max_cpa_tau_residual: dto.residuals.max_cpa_tau_residual,
            },
            components: dto
                .components
                .into_iter()
                .map(|c| KkrScfComponentState {
                    label: c.label,
                    concentration: c.concentration,
                    atomic_number_z: c.atomic_number_z,
                    core_electrons: c.core_electrons,
                    r_bohr: c.r_bohr,
                    v_in_ha: c.v_in_ha,
                    v_out_ha: c.v_out_ha,
                    n_val_r: c.n_val_r,
                    n_core_r: c.n_core_r,
                    valence_electrons: c.valence_electrons,
                })
                .collect(),
            converged: dto.converged,
            lmax: dto.lmax,
            k_mesh: dto.k_mesh,
        }
    }
}

/// File-backed transactional KKR SCF checkpoint store using versioned JSON
/// (`schema_version = 1`), SHA-256 payload and physics-fingerprint integrity
/// verification, and atomic sibling temp-file + `sync_all` + `rename` commits.
#[derive(Clone, Debug)]
pub struct FileTransactionalKkrStore {
    path: PathBuf,
    expected_fingerprint: KkrCheckpointPhysicsFingerprint,
    fail_commit_on_iteration: Option<usize>,
}

impl FileTransactionalKkrStore {
    /// Construct a transactional checkpoint store targeting `path` with the
    /// Week-1 default physics compatibility fingerprint.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self::with_expected_fingerprint(path, KkrCheckpointPhysicsFingerprint::week1_default())
    }

    /// Construct a transactional checkpoint store enforcing an explicit expected
    /// [`KkrCheckpointPhysicsFingerprint`] on both commits and loads.
    pub fn with_expected_fingerprint(
        path: impl Into<PathBuf>,
        expected_fingerprint: KkrCheckpointPhysicsFingerprint,
    ) -> Self {
        Self {
            path: path.into(),
            expected_fingerprint,
            fail_commit_on_iteration: None,
        }
    }

    /// Builder method overriding the expected physics compatibility fingerprint.
    pub fn with_physics_fingerprint(
        mut self,
        expected_fingerprint: KkrCheckpointPhysicsFingerprint,
    ) -> Self {
        self.expected_fingerprint = expected_fingerprint;
        self
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn expected_fingerprint(&self) -> &KkrCheckpointPhysicsFingerprint {
        &self.expected_fingerprint
    }

    /// Inject a simulated I/O failure when attempting to commit `iteration`,
    /// leaving any previously committed file on disk intact (for fault-injection tests).
    pub fn with_fail_on_iteration(mut self, iteration: usize) -> Self {
        self.fail_commit_on_iteration = Some(iteration);
        self
    }

    /// Update or clear the failure-injection iteration trigger.
    pub fn set_fail_on_iteration(&mut self, iteration: Option<usize>) {
        self.fail_commit_on_iteration = iteration;
    }

    /// Read and verify the checkpoint file, returning its verified `payload_sha256`
    /// digest if present (or `Ok(None)` when no checkpoint file exists yet).
    pub fn read_verified_payload_sha256(&self) -> Result<Option<String>, KkrScfError> {
        let Some((envelope, _, _)) = self.read_and_verify_envelope()? else {
            return Ok(None);
        };
        Ok(Some(envelope.payload_sha256))
    }

    /// Read and verify the checkpoint file, returning its resolved physics
    /// fingerprint if present (legacy Week-1 files without the field resolve to
    /// [`KkrCheckpointPhysicsFingerprint::week1_default`]).
    pub fn read_verified_physics_fingerprint(
        &self,
    ) -> Result<Option<KkrCheckpointPhysicsFingerprint>, KkrScfError> {
        let Some((_, _, fp)) = self.read_and_verify_envelope()? else {
            return Ok(None);
        };
        Ok(Some(fp))
    }

    fn read_and_verify_envelope(
        &self,
    ) -> Result<
        Option<(
            KkrCheckpointEnvelope,
            KkrScfAcceptedState,
            KkrCheckpointPhysicsFingerprint,
        )>,
        KkrScfError,
    > {
        if !self.path.exists() {
            return Ok(None);
        }
        let raw = fs::read(&self.path).map_err(|e| {
            KkrScfError::CheckpointIo(format!(
                "failed to read checkpoint '{}': {e}",
                self.path.display()
            ))
        })?;
        let envelope: KkrCheckpointEnvelope = serde_json::from_slice(&raw).map_err(|e| {
            KkrScfError::CheckpointCorrupt(format!(
                "failed to parse checkpoint JSON '{}': {e}",
                self.path.display()
            ))
        })?;
        if envelope.schema_version != KKR_SCF_STATE_SCHEMA_VERSION {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "unsupported checkpoint envelope schema_version={}, expected {}",
                envelope.schema_version, KKR_SCF_STATE_SCHEMA_VERSION
            )));
        }
        validate_sha256_hex_format(&envelope.payload_sha256, "payload_sha256")?;

        let canonical = serde_json::to_vec(&envelope.state).map_err(|e| {
            KkrScfError::CheckpointCorrupt(format!(
                "failed to canonicalize checkpoint payload for digest verification: {e}"
            ))
        })?;
        let actual_sha256 = sha256_hex(&canonical);
        if actual_sha256 != envelope.payload_sha256 {
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "checkpoint payload SHA-256 mismatch: header={}, computed={actual_sha256}",
                envelope.payload_sha256
            )));
        }

        // Resolve and verify tamper-evident physics fingerprint (legacy Week-1
        // checkpoints omitting both fields resolve to `week1_default()`).
        let loaded_fp = match (
            &envelope.physics_fingerprint,
            &envelope.physics_fingerprint_sha256,
        ) {
            (None, None) => KkrCheckpointPhysicsFingerprint::week1_default(),
            (Some(_), None) => {
                return Err(KkrScfError::CheckpointCorrupt(
                    "checkpoint contains physics_fingerprint without physics_fingerprint_sha256"
                        .into(),
                ));
            }
            (None, Some(_)) => {
                return Err(KkrScfError::CheckpointCorrupt(
                    "checkpoint contains physics_fingerprint_sha256 without physics_fingerprint"
                        .into(),
                ));
            }
            (Some(fp_dto), Some(fp_sha)) => {
                validate_sha256_hex_format(fp_sha, "physics_fingerprint_sha256")?;
                let canonical_fp = serde_json::to_vec(fp_dto).map_err(|e| {
                    KkrScfError::CheckpointCorrupt(format!(
                        "failed to canonicalize checkpoint physics_fingerprint: {e}"
                    ))
                })?;
                let actual_fp_sha = sha256_hex(&canonical_fp);
                if actual_fp_sha != *fp_sha {
                    return Err(KkrScfError::CheckpointCorrupt(format!(
                        "checkpoint physics_fingerprint SHA-256 mismatch: header={fp_sha}, computed={actual_fp_sha}"
                    )));
                }
                KkrCheckpointPhysicsFingerprint::from(fp_dto.clone())
            }
        };

        if !loaded_fp.matches(&self.expected_fingerprint) {
            let diffs = describe_fingerprint_mismatches(&loaded_fp, &self.expected_fingerprint);
            return Err(KkrScfError::CheckpointCorrupt(format!(
                "checkpoint physics fingerprint incompatible with current run ({})",
                diffs.join("; ")
            )));
        }

        let state = KkrScfAcceptedState::from(envelope.state.clone());
        state.validate().map_err(|e| match e {
            KkrScfError::CheckpointCorrupt(msg) => KkrScfError::CheckpointCorrupt(msg),
            other => KkrScfError::CheckpointCorrupt(format!("invalid checkpoint state: {other}")),
        })?;
        Ok(Some((envelope, state, loaded_fp)))
    }
}

fn validate_sha256_hex_format(digest: &str, field_name: &str) -> Result<(), KkrScfError> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(KkrScfError::CheckpointCorrupt(format!(
            "invalid {field_name} format '{digest}'"
        )));
    }
    Ok(())
}

fn validate_fingerprint_finiteness(
    fp: &KkrCheckpointPhysicsFingerprint,
) -> Result<(), KkrScfError> {
    for (name, val) in [
        ("valence_speed_of_light_au", fp.valence_speed_of_light_au),
        ("core_speed_of_light_au", fp.core_speed_of_light_au),
        ("beta_scr", fp.beta_scr),
        ("alpha_onsite", fp.alpha_onsite),
    ] {
        if let Some(v) = val
            && !v.is_finite()
        {
            return Err(KkrScfError::InvalidConfig(format!(
                "checkpoint physics_fingerprint field {name} is non-finite"
            )));
        }
    }
    Ok(())
}

fn describe_fingerprint_mismatches(
    loaded: &KkrCheckpointPhysicsFingerprint,
    expected: &KkrCheckpointPhysicsFingerprint,
) -> Vec<String> {
    fn opt_f64_eq(a: Option<f64>, b: Option<f64>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-12 * (1.0 + x.abs())
            }
            _ => false,
        }
    }

    let mut diffs = Vec::new();
    if loaded.valence_relativity != expected.valence_relativity {
        diffs.push(format!(
            "valence_relativity: loaded='{}' expected='{}'",
            loaded.valence_relativity, expected.valence_relativity
        ));
    }
    if !opt_f64_eq(
        loaded.valence_speed_of_light_au,
        expected.valence_speed_of_light_au,
    ) {
        diffs.push(format!(
            "valence_speed_of_light_au: loaded={:?} expected={:?}",
            loaded.valence_speed_of_light_au, expected.valence_speed_of_light_au
        ));
    }
    if loaded.xc_functional != expected.xc_functional {
        diffs.push(format!(
            "xc_functional: loaded='{}' expected='{}'",
            loaded.xc_functional, expected.xc_functional
        ));
    }
    if loaded.core_mode != expected.core_mode {
        diffs.push(format!(
            "core_mode: loaded='{}' expected='{}'",
            loaded.core_mode, expected.core_mode
        ));
    }
    if !opt_f64_eq(
        loaded.core_speed_of_light_au,
        expected.core_speed_of_light_au,
    ) {
        diffs.push(format!(
            "core_speed_of_light_au: loaded={:?} expected={:?}",
            loaded.core_speed_of_light_au, expected.core_speed_of_light_au
        ));
    }
    if loaded.core_shell_specs != expected.core_shell_specs {
        diffs.push(format!(
            "core_shell_specs: loaded={:?} expected={:?}",
            loaded.core_shell_specs, expected.core_shell_specs
        ));
    }
    if loaded.electrostatics_model != expected.electrostatics_model {
        diffs.push(format!(
            "electrostatics_model: loaded='{}' expected='{}'",
            loaded.electrostatics_model, expected.electrostatics_model
        ));
    }
    if !opt_f64_eq(loaded.beta_scr, expected.beta_scr) {
        diffs.push(format!(
            "beta_scr: loaded={:?} expected={:?}",
            loaded.beta_scr, expected.beta_scr
        ));
    }
    if !opt_f64_eq(loaded.alpha_onsite, expected.alpha_onsite) {
        diffs.push(format!(
            "alpha_onsite: loaded={:?} expected={:?}",
            loaded.alpha_onsite, expected.alpha_onsite
        ));
    }
    if diffs.is_empty() {
        diffs.push("unspecified physics_fingerprint mismatch".into());
    }
    diffs
}

impl KkrScfCheckpointStore for FileTransactionalKkrStore {
    fn load_last_accepted(&self) -> Result<Option<KkrScfAcceptedState>, KkrScfError> {
        Ok(self.read_and_verify_envelope()?.map(|(_, state, _)| state))
    }

    fn commit_accepted(&mut self, state: &KkrScfAcceptedState) -> Result<(), KkrScfError> {
        if self.fail_commit_on_iteration == Some(state.iteration) {
            return Err(KkrScfError::CheckpointIo(format!(
                "injected file checkpoint commit failure at iteration {}",
                state.iteration
            )));
        }
        state.validate()?;
        validate_fingerprint_finiteness(&self.expected_fingerprint)?;

        let dto = KkrScfStateDto::from(state);
        let canonical = serde_json::to_vec(&dto).map_err(|e| {
            KkrScfError::CheckpointIo(format!(
                "failed to serialize canonical checkpoint state: {e}"
            ))
        })?;
        let payload_sha256 = sha256_hex(&canonical);

        let fp_dto = KkrCheckpointPhysicsFingerprintDto::from(&self.expected_fingerprint);
        let canonical_fp = serde_json::to_vec(&fp_dto).map_err(|e| {
            KkrScfError::CheckpointIo(format!(
                "failed to serialize canonical physics_fingerprint: {e}"
            ))
        })?;
        let physics_fingerprint_sha256 = sha256_hex(&canonical_fp);

        let envelope = KkrCheckpointEnvelope {
            schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
            payload_sha256,
            physics_fingerprint: Some(fp_dto),
            physics_fingerprint_sha256: Some(physics_fingerprint_sha256),
            state: dto,
        };
        let mut pretty = serde_json::to_vec_pretty(&envelope).map_err(|e| {
            KkrScfError::CheckpointIo(format!("failed to serialize checkpoint envelope: {e}"))
        })?;
        pretty.push(b'\n');
        write_file_atomic(&self.path, &pretty)
    }
}
