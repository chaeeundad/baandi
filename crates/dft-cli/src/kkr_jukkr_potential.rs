//! Clean-room, reversible, fail-closed interchange adapter between BAANDI native
//! converged pure-metal KKR-ASA checkpoints and pinned JuKKR ASA `potential` ASCII
//! cards (Issue #221).
//!
//! Independently derived from BAANDI's internal Hartree conventions
//! (`crates/dft-physics/src/kkr/{conventions,scattering,dirac_core,scf_physics}.rs`)
//! and read-only header/format inspection of pinned JuKKR `v3.6` ASA `out_potential`
//! cards (`docs/validation/kkr_native_nonzero_transfer_contract.md`). Zero JuKKR
//! source code is read, copied, or linked.
//!
//! ## Scope & Fail-Closed Contract
//! - Pure-metal (`components.len() == 1`), converged (`state.converged == true`),
//!   nonzero nuclear charge (`z_atom > 0.0`, blocking Week-1 `C0` empty-lattice
//!   misuse), strictly positive radial mesh (`r_bohr[0] > 0.0`), non-empty core
//!   shell roster, verified `-Z/r` nuclear Coulomb cusp, and finite monotone grids.
//! - Converts BAANDI smooth screening potential `v_scr_ha(r) = v_in_ha(r) + Z / r`
//!   onto JuKKR's exponential mesh `r(i) = B * (exp(A * (i - 1)) - 1)` (`i = 1..IRWS`,
//!   including `r(1) = 0`) using linear origin extrapolation for `r < r_bohr[0]` and
//!   4-point cubic Lagrange interpolation in `ln(r)` for `r >= r_bohr[0]`, scaled to
//!   Rydberg `v_scr_ry(i) = 2.0 * (v_scr_ha(r_i) + v_gauge_shift_ha)` and emitted in
//!   canonical `4D20.12` Fortran ASCII.
//! - Collapses BAANDI `dirac_live` `(n, kappa)` core subshells to degeneracy-weighted
//!   non-spin-orbit `(LCORE, ECORE_ry)` cards, rejecting incomplete spin-orbit pairs.
//! - Records an immutable SHA-256 provenance receipt including both `4D20.12` ASCII
//!   round-trip error and inverse resampling error against the source mesh.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use dft_physics::kkr::conventions::{KkrError, ha_to_ry, ry_to_ha};
use dft_physics::kkr::dirac_core::{
    DiracCoreSolverConfig, DiracCoreStateSpec, solve_dirac_core_shells,
};
use dft_physics::kkr::scf_contract::{
    KKR_SCF_STATE_SCHEMA_VERSION, KkrScfAcceptedState, KkrScfComponentState, KkrScfError,
    KkrScfResiduals,
};
use dft_physics::kkr::w2_contract::{CoreEigenvalueAudit, KkrCheckpointPhysicsFingerprint};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kkr::output::sha256_hex;

/// Frozen clean-room JuKKR ASA potential interchange format identifier.
pub const JUKKR_INTERCHANGE_FORMAT_VERSION: &str = "jukkr_asa_potential_v1";
/// Provenance receipt schema version.
pub const JUKKR_RECEIPT_SCHEMA_VERSION: u32 = 1;
/// Honest scope label (NEVER claims physical JuKKR cross-validation).
pub const JUKKR_EXPORT_VERIFICATION_STATUS: &str =
    "interchange_format_and_roundtrip_only_no_physical_validation";
/// Default JuKKR ASA radial grid size `IRWS` (including `r(1) = 0`).
pub const DEFAULT_JUKKR_IRWS: usize = 349;
/// Default JuKKR exponential radial mesh spacing parameter `A`.
pub const DEFAULT_JUKKR_MESH_A: f64 = 0.025;

const CUSP_TOL_HA_BOHR: f64 = 1e-3;
const R_MATCH_TOL_BOHR: f64 = 1e-6;
const MIN_JUKKR_IRWS: usize = 10;

/// Fail-closed error hierarchy for JuKKR ASA potential export, parsing, and reconstruction.
#[derive(Debug, Error)]
pub enum JukkrPotentialError {
    #[error("JuKKR potential export rejected BAANDI checkpoint: {0}")]
    InvalidCheckpoint(String),
    #[error("JuKKR potential export invalid options: {0}")]
    InvalidOptions(String),
    #[error("JuKKR ASA potential invalid ASCII format: {0}")]
    InvalidFormat(String),
    #[error("KKR physics error during JuKKR potential interchange: {0}")]
    Physics(#[from] KkrError),
    #[error("KKR SCF contract error during JuKKR potential interchange: {0}")]
    Scf(#[from] KkrScfError),
    #[error("JuKKR potential I/O error: {0}")]
    Io(String),
}

/// Single non-spin-orbit JuKKR core card `(LCORE, ECORE)` in Rydberg.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JukkrCoreCard {
    pub lcore: usize,
    pub ecore_ry: f64,
}

/// Parsed or exported header of a pinned JuKKR `v3.6` spherical ASA `potential` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JukkrAsaPotentialHeader {
    pub title: String,
    pub rmt_touch_bohr: f64,
    pub alat_bohr: f64,
    pub rmt_mesh_bohr: f64,
    pub z_atom: f64,
    pub rws_bohr: f64,
    pub efermi_ry: f64,
    pub vbc_ry: f64,
    pub irws: usize,
    pub mesh_a: f64,
    pub mesh_b: f64,
    pub ncore: usize,
    pub inew: usize,
    pub core_cards: Vec<JukkrCoreCard>,
}

/// Complete spherical ASA JuKKR `potential` record (`v_scr_ry(i) = V_eff_ry(r_i) + 2*Z/r_i`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JukkrAsaPotential {
    pub header: JukkrAsaPotentialHeader,
    pub v_scr_ry: Vec<f64>,
}

impl JukkrAsaPotential {
    /// Construct the exact JuKKR exponential radial mesh `r(i) = B * (exp(A * i) - 1)`
    /// for `i = 0..irws` (`r[0] = 0.0`, `r[irws - 1] = B * (exp(A * (irws - 1)) - 1) == R_WS`
    /// to `D20.12` precision).
    pub fn radial_mesh_bohr(&self) -> Vec<f64> {
        build_jukkr_radial_mesh(self.header.irws, self.header.mesh_a, self.header.mesh_b)
    }

    /// Validate all header invariants, core cards, and `v_scr_ry` values fail-closed.
    pub fn validate(&self) -> Result<(), JukkrPotentialError> {
        validate_header(&self.header)?;
        if self.v_scr_ry.len() != self.header.irws {
            return Err(JukkrPotentialError::InvalidFormat(format!(
                "potential table length {} does not match header IRWS {}",
                self.v_scr_ry.len(),
                self.header.irws
            )));
        }
        if let Some((idx, &val)) = self
            .v_scr_ry
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(JukkrPotentialError::InvalidFormat(format!(
                "non-finite v_scr_ry value {val} at radial index {idx}"
            )));
        }
        Ok(())
    }

    /// Serialize into canonical pinned JuKKR `v3.6` ASA ASCII (`4D20.12` Fortran table).
    pub fn to_ascii(&self) -> Result<String, JukkrPotentialError> {
        self.validate()?;
        let h = &self.header;
        if h.title.contains('\n') || h.title.contains('\r') || h.title.trim().is_empty() {
            return Err(JukkrPotentialError::InvalidFormat(
                "JuKKR potential title must be a single non-empty line".into(),
            ));
        }

        let mut out = String::with_capacity(self.v_scr_ry.len() * 22 + 512);
        let _ = writeln!(out, "{}", h.title.trim());
        let _ = writeln!(
            out,
            "{:18.12} {:18.12} {:18.12}",
            h.rmt_touch_bohr, h.alat_bohr, h.rmt_mesh_bohr
        );
        let _ = writeln!(out, "{:10.5}", h.z_atom);
        let _ = writeln!(
            out,
            "{:18.12} {:22.15} {:22.15}",
            h.rws_bohr, h.efermi_ry, h.vbc_ry
        );
        let _ = writeln!(out, "{:5}", h.irws);
        let _ = writeln!(
            out,
            "{} {}",
            format_fortran_d20_12(h.mesh_a),
            format_fortran_d20_12(h.mesh_b)
        );
        let _ = writeln!(out, "{:4} {:4}", h.ncore, h.inew);
        for card in &h.core_cards {
            let _ = writeln!(
                out,
                "{:4} {}",
                card.lcore,
                format_fortran_d20_12(card.ecore_ry)
            );
        }
        for chunk in self.v_scr_ry.chunks(4) {
            for &val in chunk {
                out.push_str(&format_fortran_d20_12(val));
            }
            out.push('\n');
        }
        Ok(out)
    }
}

/// Explicit, fail-closed options for exporting a BAANDI converged pure-metal checkpoint
/// to a JuKKR ASA `potential` card.
#[derive(Clone, Debug)]
pub struct JukkrAsaExportOptions {
    /// Conventional cubic lattice constant `ALAT` in Bohr (must be finite and `> 0`).
    pub alat_bohr: f64,
    /// Optional touching muffin-tin radius `RMT_touch` in Bohr (defaults to fcc `a / (2 sqrt(2))`).
    pub rmt_touch_bohr: Option<f64>,
    /// Number of JuKKR radial mesh points `IRWS` (including `r(1) = 0`; default `349`).
    pub irws: usize,
    /// Exponential mesh parameter `A` (default `0.025`).
    pub mesh_a: f64,
    /// Explicit additive energy gauge shift in Hartree applied uniformly to `v_scr_ry`,
    /// `efermi_ry`, `ecore_ry`, and `vbc_ry` (default `0.0`; NEVER silent).
    pub v_gauge_shift_ha: f64,
    /// Optional single-line ASCII title override.
    pub title: Option<String>,
    /// Optional explicit BAANDI `dirac_live` core eigenvalues (`abs_ha`, e.g. from `kkr_scf_summary.json`).
    /// When `None`, solves the checkpoint's `physics_fingerprint.core_shell_specs` directly via
    /// [`solve_dirac_core_shells`].
    pub core_eigenvalues_abs_ha: Option<Vec<CoreEigenvalueAudit>>,
    /// Optional source checkpoint file SHA-256 (auto-populated by file-level exporter).
    pub source_checkpoint_sha256: Option<String>,
    /// Optional verified checkpoint `payload_sha256` (auto-populated by file-level exporter).
    pub source_payload_sha256: Option<String>,
    /// Optional verified checkpoint `physics_fingerprint_sha256` (auto-populated by file-level exporter).
    pub source_physics_fingerprint_sha256: Option<String>,
}

impl JukkrAsaExportOptions {
    /// Construct default fcc export options for lattice parameter `alat_bohr` (Bohr).
    pub fn for_fcc_alat(alat_bohr: f64) -> Self {
        Self {
            alat_bohr,
            rmt_touch_bohr: None,
            irws: DEFAULT_JUKKR_IRWS,
            mesh_a: DEFAULT_JUKKR_MESH_A,
            v_gauge_shift_ha: 0.0,
            title: None,
            core_eigenvalues_abs_ha: None,
            source_checkpoint_sha256: None,
            source_payload_sha256: None,
            source_physics_fingerprint_sha256: None,
        }
    }

    /// Validate all user-supplied export options fail-closed.
    pub fn validate(&self, rws_bohr: f64) -> Result<f64, JukkrPotentialError> {
        if !self.alat_bohr.is_finite() || self.alat_bohr <= 0.0 {
            return Err(JukkrPotentialError::InvalidOptions(format!(
                "alat_bohr must be finite and > 0, got {}",
                self.alat_bohr
            )));
        }
        if self.irws < MIN_JUKKR_IRWS {
            return Err(JukkrPotentialError::InvalidOptions(format!(
                "irws must be >= {MIN_JUKKR_IRWS}, got {}",
                self.irws
            )));
        }
        if !self.mesh_a.is_finite() || self.mesh_a <= 0.0 || self.mesh_a >= 1.0 {
            return Err(JukkrPotentialError::InvalidOptions(format!(
                "mesh_a must be finite in (0, 1), got {}",
                self.mesh_a
            )));
        }
        if !self.v_gauge_shift_ha.is_finite() {
            return Err(JukkrPotentialError::InvalidOptions(format!(
                "v_gauge_shift_ha must be finite, got {}",
                self.v_gauge_shift_ha
            )));
        }
        let rmt_touch = self
            .rmt_touch_bohr
            .unwrap_or(self.alat_bohr / (2.0 * std::f64::consts::SQRT_2));
        if !rmt_touch.is_finite() || rmt_touch <= 0.0 || rmt_touch > rws_bohr + R_MATCH_TOL_BOHR {
            return Err(JukkrPotentialError::InvalidOptions(format!(
                "rmt_touch_bohr={rmt_touch} must be finite in (0, rws_bohr={rws_bohr}]"
            )));
        }
        if let Some(title) = &self.title
            && (title.trim().is_empty() || title.contains('\n') || title.contains('\r'))
        {
            return Err(JukkrPotentialError::InvalidOptions(
                "title override must be a single non-empty ASCII line".into(),
            ));
        }
        Ok(rmt_touch)
    }
}

/// Immutable provenance and round-trip audit receipt for a JuKKR ASA potential export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JukkrAsaExportReceipt {
    pub schema_version: u32,
    pub format_version: String,
    pub verification_status: String,
    pub species_label: String,
    pub z_atom: f64,
    pub core_electrons: f64,
    pub valence_electrons: f64,
    pub source_iteration: usize,
    pub source_converged: bool,
    pub source_checkpoint_sha256: Option<String>,
    pub source_payload_sha256: Option<String>,
    pub source_physics_fingerprint_sha256: Option<String>,
    pub source_v_mtz_ha: f64,
    pub source_e_fermi_rel_ha: f64,
    pub v_gauge_shift_ha: f64,
    pub vbc_ry: f64,
    pub efermi_ry: f64,
    pub source_mesh_points: usize,
    pub source_r_min_bohr: f64,
    pub source_r_ws_bohr: f64,
    pub measured_nuclear_cusp_ha_bohr: f64,
    pub exported_irws: usize,
    pub exported_mesh_a: f64,
    pub exported_mesh_b: f64,
    pub exported_rmt_touch_bohr: f64,
    pub exported_rmt_mesh_bohr: f64,
    pub exported_ncore: usize,
    pub exported_potential_sha256: String,
    /// Exact max `|v_rec - v_target|` (Ha) across all `r_jk[1..]` after `4D20.12` serialize -> parse -> reconstruct.
    pub roundtrip_ascii_max_abs_err_ha: f64,
    /// Max `|v_rec_resampled - v_in_ha|` (Ha) across source mesh points `r_src >= r_jk[1]`.
    pub roundtrip_resample_max_abs_err_ha: f64,
    /// RMS `|v_rec_resampled - v_in_ha|` (Ha) across source mesh points `r_src >= r_jk[1]`.
    pub roundtrip_resample_rms_err_ha: f64,
}

/// Complete output bundle returned by [`export_baandi_checkpoint_to_jukkr_asa`].
#[derive(Clone, Debug)]
pub struct JukkrAsaExportBundle {
    pub potential: JukkrAsaPotential,
    pub ascii: String,
    pub receipt: JukkrAsaExportReceipt,
}

/// Reconstructed BAANDI strictly positive radial potential (`r > 0`, Hartree) recovered
/// from a parsed [`JukkrAsaPotential`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReconstructedBaandiPotential {
    pub r_bohr: Vec<f64>,
    pub v_total_ha: Vec<f64>,
    pub v_scr_ha: Vec<f64>,
    pub z_atom: f64,
    pub r_ws_bohr: f64,
    pub measured_nuclear_cusp_ha_bohr: f64,
    /// Max `|v_rec_resampled - v_source|` (Ha) on overlapping source mesh (`r >= r_bohr[0]`), if source supplied.
    pub max_abs_err_vs_source_ha: Option<f64>,
    /// RMS `|v_rec_resampled - v_source|` (Ha) on overlapping source mesh (`r >= r_bohr[0]`), if source supplied.
    pub rms_err_vs_source_ha: Option<f64>,
}

/// Verified BAANDI checkpoint loaded from disk for read-only export.
#[derive(Clone, Debug)]
pub struct VerifiedBaandiCheckpoint {
    pub file_sha256: String,
    pub payload_sha256: String,
    pub physics_fingerprint_sha256: Option<String>,
    pub state: KkrScfAcceptedState,
    pub physics_fingerprint: KkrCheckpointPhysicsFingerprint,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointFingerprintDto {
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

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointResidualsDto {
    energy_diff_ha: Option<f64>,
    charge_neutrality_err: f64,
    density_rms: f64,
    potential_rms_ha: f64,
    max_cpa_t_residual: f64,
    max_cpa_tau_residual: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointComponentDto {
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
struct CheckpointStateDto {
    schema_version: u32,
    iteration: usize,
    e_fermi_ha: f64,
    v_mtz_ha: f64,
    total_energy_ha: f64,
    residuals: CheckpointResidualsDto,
    components: Vec<CheckpointComponentDto>,
    converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lmax: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    k_mesh: Option<[usize; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointEnvelopeDto {
    schema_version: u32,
    payload_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    physics_fingerprint: Option<CheckpointFingerprintDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    physics_fingerprint_sha256: Option<String>,
    state: CheckpointStateDto,
}

/// Read and cryptographically verify a BAANDI checkpoint JSON file (`payload_sha256`
/// and `physics_fingerprint_sha256`) fail-closed without mutating the file.
pub fn load_verified_baandi_checkpoint(
    path: &Path,
) -> Result<VerifiedBaandiCheckpoint, JukkrPotentialError> {
    let raw = fs::read(path).map_err(|e| {
        JukkrPotentialError::Io(format!(
            "failed to read BAANDI checkpoint '{}': {e}",
            path.display()
        ))
    })?;
    let file_sha256 = sha256_hex(&raw);
    let env: CheckpointEnvelopeDto = serde_json::from_slice(&raw).map_err(|e| {
        JukkrPotentialError::InvalidCheckpoint(format!(
            "failed to parse checkpoint JSON '{}': {e}",
            path.display()
        ))
    })?;
    if env.schema_version != KKR_SCF_STATE_SCHEMA_VERSION {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "unsupported checkpoint schema_version={}, expected {KKR_SCF_STATE_SCHEMA_VERSION}",
            env.schema_version
        )));
    }
    let canonical_state = serde_json::to_vec(&env.state).map_err(|e| {
        JukkrPotentialError::InvalidCheckpoint(format!(
            "failed to canonicalize checkpoint state: {e}"
        ))
    })?;
    let actual_payload_sha = sha256_hex(&canonical_state);
    if actual_payload_sha != env.payload_sha256 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "checkpoint payload_sha256 mismatch: header={}, computed={actual_payload_sha}",
            env.payload_sha256
        )));
    }

    let (physics_fingerprint, physics_fingerprint_sha256) = match (
        &env.physics_fingerprint,
        &env.physics_fingerprint_sha256,
    ) {
        (None, None) => (KkrCheckpointPhysicsFingerprint::week1_default(), None),
        (Some(_), None) | (None, Some(_)) => {
            return Err(JukkrPotentialError::InvalidCheckpoint(
                    "checkpoint physics_fingerprint and physics_fingerprint_sha256 must both be present or both absent".into(),
                ));
        }
        (Some(fp_dto), Some(fp_sha)) => {
            let canonical_fp = serde_json::to_vec(fp_dto).map_err(|e| {
                JukkrPotentialError::InvalidCheckpoint(format!(
                    "failed to canonicalize physics_fingerprint: {e}"
                ))
            })?;
            let actual_fp_sha = sha256_hex(&canonical_fp);
            if actual_fp_sha != *fp_sha {
                return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                    "checkpoint physics_fingerprint_sha256 mismatch: header={fp_sha}, computed={actual_fp_sha}"
                )));
            }
            (
                KkrCheckpointPhysicsFingerprint {
                    valence_relativity: fp_dto.valence_relativity.clone(),
                    valence_speed_of_light_au: fp_dto.valence_speed_of_light_au,
                    xc_functional: fp_dto.xc_functional.clone(),
                    core_mode: fp_dto.core_mode.clone(),
                    core_speed_of_light_au: fp_dto.core_speed_of_light_au,
                    core_shell_specs: fp_dto.core_shell_specs.clone(),
                    electrostatics_model: fp_dto.electrostatics_model.clone(),
                    beta_scr: fp_dto.beta_scr,
                    alpha_onsite: fp_dto.alpha_onsite,
                },
                Some(fp_sha.clone()),
            )
        }
    };

    let state = KkrScfAcceptedState {
        schema_version: env.state.schema_version,
        iteration: env.state.iteration,
        e_fermi_ha: env.state.e_fermi_ha,
        v_mtz_ha: env.state.v_mtz_ha,
        total_energy_ha: env.state.total_energy_ha,
        residuals: KkrScfResiduals {
            energy_diff_ha: env.state.residuals.energy_diff_ha,
            charge_neutrality_err: env.state.residuals.charge_neutrality_err,
            density_rms: env.state.residuals.density_rms,
            potential_rms_ha: env.state.residuals.potential_rms_ha,
            max_cpa_t_residual: env.state.residuals.max_cpa_t_residual,
            max_cpa_tau_residual: env.state.residuals.max_cpa_tau_residual,
        },
        components: env
            .state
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
        converged: env.state.converged,
        lmax: env.state.lmax,
        k_mesh: env.state.k_mesh,
    };
    state.validate()?;

    Ok(VerifiedBaandiCheckpoint {
        file_sha256,
        payload_sha256: env.payload_sha256,
        physics_fingerprint_sha256,
        state,
        physics_fingerprint,
    })
}

/// Export a verified BAANDI checkpoint file on disk directly to a [`JukkrAsaExportBundle`].
pub fn export_baandi_checkpoint_file_to_jukkr_asa(
    checkpoint_path: &Path,
    mut options: JukkrAsaExportOptions,
) -> Result<JukkrAsaExportBundle, JukkrPotentialError> {
    let loaded = load_verified_baandi_checkpoint(checkpoint_path)?;
    options.source_checkpoint_sha256 = Some(loaded.file_sha256);
    options.source_payload_sha256 = Some(loaded.payload_sha256);
    options.source_physics_fingerprint_sha256 = loaded.physics_fingerprint_sha256;
    export_baandi_checkpoint_to_jukkr_asa(&loaded.state, &loaded.physics_fingerprint, &options)
}

/// Export a converged pure-metal BAANDI [`KkrScfAcceptedState`] to a pinned JuKKR `v3.6`
/// spherical ASA `potential` card with embedded round-trip verification and SHA-256 receipt.
pub fn export_baandi_checkpoint_to_jukkr_asa(
    state: &KkrScfAcceptedState,
    fingerprint: &KkrCheckpointPhysicsFingerprint,
    options: &JukkrAsaExportOptions,
) -> Result<JukkrAsaExportBundle, JukkrPotentialError> {
    state.validate()?;

    // 1. Fail-closed pure-metal, converged, nonzero-Z gate.
    if state.components.len() != 1 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "JuKKR ASA interchange currently supports single-species pure metals only; got {} components (CPA alloy export blocked fail-closed)",
            state.components.len()
        )));
    }
    if !state.converged {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "refusing to export unconverged BAANDI checkpoint (iteration={}, converged=false)",
            state.iteration
        )));
    }
    let comp = &state.components[0];
    if (comp.concentration - 1.0).abs() > 1e-12 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "pure-metal component '{}' must have concentration == 1.0, got {}",
            comp.label, comp.concentration
        )));
    }
    if !comp.atomic_number_z.is_finite() || comp.atomic_number_z <= 0.0 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "component '{}' has z_atom={} <= 0 (empty-lattice / zero-potential fixture export blocked fail-closed)",
            comp.label, comp.atomic_number_z
        )));
    }
    if comp.r_bohr.len() < 4 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "radial mesh requires >= 4 points for cubic Lagrange resampling, got {}",
            comp.r_bohr.len()
        )));
    }
    if !comp.r_bohr[0].is_finite() || comp.r_bohr[0] <= 0.0 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "source radial mesh must start strictly positive (r_bohr[0] > 0), got {}",
            comp.r_bohr[0]
        )));
    }
    for (idx, pair) in comp.r_bohr.windows(2).enumerate() {
        if !pair[1].is_finite() || pair[1] <= pair[0] {
            return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                "source radial mesh is not strictly increasing at index {}",
                idx + 1
            )));
        }
    }
    if comp.v_in_ha.iter().any(|v| !v.is_finite()) {
        return Err(JukkrPotentialError::InvalidCheckpoint(
            "source v_in_ha contains non-finite value".into(),
        ));
    }

    let rws_bohr = *comp.r_bohr.last().ok_or_else(|| {
        JukkrPotentialError::InvalidCheckpoint("source radial mesh is empty".into())
    })?;
    let rmt_touch_bohr = options.validate(rws_bohr)?;

    // 2. Verify nuclear Coulomb cusp lim_{r->0+} r * v_in_ha(r) == -Z.
    let f0 = comp.r_bohr[0] * comp.v_in_ha[0];
    let f1 = comp.r_bohr[1] * comp.v_in_ha[1];
    let measured_cusp =
        (comp.r_bohr[1] * f0 - comp.r_bohr[0] * f1) / (comp.r_bohr[1] - comp.r_bohr[0]);
    let expected_cusp = -comp.atomic_number_z;
    if !measured_cusp.is_finite() || (measured_cusp - expected_cusp).abs() > CUSP_TOL_HA_BOHR {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "nuclear Coulomb cusp mismatch for '{}': measured={measured_cusp:.6}, expected={expected_cusp:.6} (tol={CUSP_TOL_HA_BOHR})",
            comp.label
        )));
    }

    // 3. Resolve and collapse core shells (n, kappa) -> non-SO (LCORE, ECORE_ry).
    let dirac_eigs = resolve_core_eigenvalues(state, fingerprint, options)?;
    let core_cards = collapse_dirac_core_shells_to_jukkr_cards(
        &dirac_eigs,
        comp.core_electrons,
        state.v_mtz_ha,
        options.v_gauge_shift_ha,
    )?;

    // 4. Construct JuKKR exponential radial mesh r(i) = B * (exp(A * i) - 1), i = 0..irws.
    let exp_span = (options.mesh_a * ((options.irws - 1) as f64)).exp() - 1.0;
    if !exp_span.is_finite() || exp_span <= 0.0 {
        return Err(JukkrPotentialError::InvalidOptions(
            "invalid JuKKR exponential mesh parameters (exp(A*(IRWS-1)) - 1 non-positive)".into(),
        ));
    }
    let mesh_b = rws_bohr / exp_span;
    let r_jk = build_jukkr_radial_mesh(options.irws, options.mesh_a, mesh_b);

    // Closest radial mesh point to RMT_touch (matches pinned JuKKR header L2 RMT_mesh).
    let rmt_mesh_bohr = r_jk
        .iter()
        .copied()
        .min_by(|a, b| {
            (a - rmt_touch_bohr)
                .abs()
                .total_cmp(&(b - rmt_touch_bohr).abs())
        })
        .unwrap_or(rmt_touch_bohr);

    // 5. Compute smooth screening potential v_scr_ha = v_in_ha + Z / r and resample onto r_jk.
    let v_scr_src_ha: Vec<f64> = comp
        .r_bohr
        .iter()
        .zip(comp.v_in_ha.iter())
        .map(|(&r, &v)| v + comp.atomic_number_z / r)
        .collect();
    let ln_r_src: Vec<f64> = comp.r_bohr.iter().map(|&r| r.ln()).collect();

    let mut v_scr_target_ha = Vec::with_capacity(options.irws);
    let mut v_scr_ry = Vec::with_capacity(options.irws);
    for &rk in &r_jk {
        let v_scr_h = eval_screening_ha(&comp.r_bohr, &ln_r_src, &v_scr_src_ha, rk);
        if !v_scr_h.is_finite() {
            return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                "non-finite resampled screening potential at r={rk}"
            )));
        }
        v_scr_target_ha.push(v_scr_h);
        v_scr_ry.push(ha_to_ry(v_scr_h + options.v_gauge_shift_ha));
    }

    let efermi_ry = ha_to_ry(state.e_fermi_ha + options.v_gauge_shift_ha);
    let vbc_ry = ha_to_ry(-state.v_mtz_ha + options.v_gauge_shift_ha);
    let title = options.title.clone().unwrap_or_else(|| {
        format!(
            "{}{} POTENTIAL exc: {} (BAANDI native ASA export)",
            comp.label,
            comp.atomic_number_z.round() as u32,
            fingerprint.xc_functional
        )
    });

    let potential = JukkrAsaPotential {
        header: JukkrAsaPotentialHeader {
            title,
            rmt_touch_bohr,
            alat_bohr: options.alat_bohr,
            rmt_mesh_bohr,
            z_atom: comp.atomic_number_z,
            rws_bohr,
            efermi_ry,
            vbc_ry,
            irws: options.irws,
            mesh_a: options.mesh_a,
            mesh_b,
            ncore: core_cards.len(),
            inew: 1,
            core_cards,
        },
        v_scr_ry,
    };

    // 6. Serialize -> parse -> reconstruct round-trip self-verification before returning.
    let ascii = potential.to_ascii()?;
    let exported_potential_sha256 = sha256_hex(ascii.as_bytes());
    let parsed_rt = parse_jukkr_asa_potential(&ascii)?;
    let recon = reconstruct_baandi_potential(
        &parsed_rt,
        options.v_gauge_shift_ha,
        Some((&comp.r_bohr, &comp.v_in_ha)),
    )?;

    let roundtrip_ascii_max_abs_err_ha = recon
        .v_scr_ha
        .iter()
        .zip(v_scr_target_ha.iter().skip(1))
        .map(|(&got, &exp)| (got - exp).abs())
        .fold(0.0_f64, f64::max);

    let receipt = JukkrAsaExportReceipt {
        schema_version: JUKKR_RECEIPT_SCHEMA_VERSION,
        format_version: JUKKR_INTERCHANGE_FORMAT_VERSION.to_string(),
        verification_status: JUKKR_EXPORT_VERIFICATION_STATUS.to_string(),
        species_label: comp.label.clone(),
        z_atom: comp.atomic_number_z,
        core_electrons: comp.core_electrons,
        valence_electrons: comp.valence_electrons,
        source_iteration: state.iteration,
        source_converged: state.converged,
        source_checkpoint_sha256: options.source_checkpoint_sha256.clone(),
        source_payload_sha256: options.source_payload_sha256.clone(),
        source_physics_fingerprint_sha256: options.source_physics_fingerprint_sha256.clone(),
        source_v_mtz_ha: state.v_mtz_ha,
        source_e_fermi_rel_ha: state.e_fermi_ha,
        v_gauge_shift_ha: options.v_gauge_shift_ha,
        vbc_ry,
        efermi_ry,
        source_mesh_points: comp.r_bohr.len(),
        source_r_min_bohr: comp.r_bohr[0],
        source_r_ws_bohr: rws_bohr,
        measured_nuclear_cusp_ha_bohr: measured_cusp,
        exported_irws: potential.header.irws,
        exported_mesh_a: potential.header.mesh_a,
        exported_mesh_b: potential.header.mesh_b,
        exported_rmt_touch_bohr: rmt_touch_bohr,
        exported_rmt_mesh_bohr: rmt_mesh_bohr,
        exported_ncore: potential.header.ncore,
        exported_potential_sha256,
        roundtrip_ascii_max_abs_err_ha,
        roundtrip_resample_max_abs_err_ha: recon.max_abs_err_vs_source_ha.unwrap_or(0.0),
        roundtrip_resample_rms_err_ha: recon.rms_err_vs_source_ha.unwrap_or(0.0),
    };

    Ok(JukkrAsaExportBundle {
        potential,
        ascii,
        receipt,
    })
}

/// Strictly parse a pinned JuKKR `v3.6` spherical ASA `potential` ASCII card,
/// supporting Fortran `D`/`d` exponents and failing closed on any truncation,
/// trailing data, malformed exponent, non-finite value, or `NCORE`/`IRWS`/`RWS` mismatch.
pub fn parse_jukkr_asa_potential(ascii: &str) -> Result<JukkrAsaPotential, JukkrPotentialError> {
    let lines: Vec<&str> = ascii.lines().collect();
    if lines.len() < 8 {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "JuKKR ASA potential requires at least 8 lines, got {}",
            lines.len()
        )));
    }

    let title = lines[0].trim().to_string();
    if title.is_empty() {
        return Err(JukkrPotentialError::InvalidFormat(
            "line 1 title must not be empty".into(),
        ));
    }

    // Line 2: RMT_touch, ALAT, RMT_mesh
    let l2 = parse_f64_tokens(lines[1], 3, "line 2 (RMT_touch, ALAT, RMT_mesh)")?;
    let (rmt_touch_bohr, alat_bohr, rmt_mesh_bohr) = (l2[0], l2[1], l2[2]);

    // Line 3: ZATOM
    let l3 = parse_f64_tokens(lines[2], 1, "line 3 (ZATOM)")?;
    let z_atom = l3[0];

    // Line 4: RWS, EFERMI, VBC
    let l4 = parse_f64_tokens(lines[3], 3, "line 4 (RWS, EFERMI, VBC)")?;
    let (rws_bohr, efermi_ry, vbc_ry) = (l4[0], l4[1], l4[2]);

    // Line 5: IRWS
    let irws_toks: Vec<&str> = lines[4].split_whitespace().collect();
    if irws_toks.len() != 1 {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "line 5 (IRWS) expects 1 integer token, got {}",
            irws_toks.len()
        )));
    }
    let irws: usize = irws_toks[0].parse().map_err(|_| {
        JukkrPotentialError::InvalidFormat(format!("invalid IRWS integer '{}'", irws_toks[0]))
    })?;

    // Line 6: A, B
    let l6 = parse_f64_tokens(lines[5], 2, "line 6 (A, B)")?;
    let (mesh_a, mesh_b) = (l6[0], l6[1]);

    // Line 7: NCORE, INEW
    let l7_toks: Vec<&str> = lines[6].split_whitespace().collect();
    if l7_toks.len() != 2 {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "line 7 (NCORE, INEW) expects 2 integer tokens, got {}",
            l7_toks.len()
        )));
    }
    let ncore: usize = l7_toks[0].parse().map_err(|_| {
        JukkrPotentialError::InvalidFormat(format!("invalid NCORE integer '{}'", l7_toks[0]))
    })?;
    let inew: usize = l7_toks[1].parse().map_err(|_| {
        JukkrPotentialError::InvalidFormat(format!("invalid INEW integer '{}'", l7_toks[1]))
    })?;

    let table_start = 7usize
        .checked_add(ncore)
        .ok_or_else(|| JukkrPotentialError::InvalidFormat("NCORE overflowed line index".into()))?;
    if lines.len() <= table_start {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "truncated potential: NCORE={ncore} requires at least {} lines, got {}",
            table_start + 1,
            lines.len()
        )));
    }

    // Lines 8 .. 7 + NCORE: (LCORE, ECORE)
    let mut core_cards = Vec::with_capacity(ncore);
    for (idx, &line) in lines[7..table_start].iter().enumerate() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() != 2 {
            return Err(JukkrPotentialError::InvalidFormat(format!(
                "core card line {} expects 2 tokens (LCORE ECORE), got {}",
                8 + idx,
                toks.len()
            )));
        }
        let lcore: usize = toks[0].parse().map_err(|_| {
            JukkrPotentialError::InvalidFormat(format!(
                "invalid LCORE integer '{}' on line {}",
                toks[0],
                8 + idx
            ))
        })?;
        let ecore_ry = parse_fortran_f64(toks[1]).map_err(|msg| {
            JukkrPotentialError::InvalidFormat(format!(
                "invalid ECORE value '{}' on line {}: {msg}",
                toks[1],
                8 + idx
            ))
        })?;
        core_cards.push(JukkrCoreCard { lcore, ecore_ry });
    }

    // Remaining lines: 4D20.12 potential table (v_scr_ry, length == IRWS).
    let mut v_scr_ry = Vec::with_capacity(irws);
    for (rel_idx, &line) in lines[table_start..].iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        for tok in split_fortran_d20_tokens(line) {
            let val = parse_fortran_f64(&tok).map_err(|msg| {
                JukkrPotentialError::InvalidFormat(format!(
                    "invalid potential value '{tok}' on line {}: {msg}",
                    table_start + rel_idx + 1
                ))
            })?;
            v_scr_ry.push(val);
        }
    }

    if v_scr_ry.len() != irws {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "potential table count mismatch: parsed {} values, header IRWS={irws}",
            v_scr_ry.len()
        )));
    }

    let potential = JukkrAsaPotential {
        header: JukkrAsaPotentialHeader {
            title,
            rmt_touch_bohr,
            alat_bohr,
            rmt_mesh_bohr,
            z_atom,
            rws_bohr,
            efermi_ry,
            vbc_ry,
            irws,
            mesh_a,
            mesh_b,
            ncore,
            inew,
            core_cards,
        },
        v_scr_ry,
    };
    potential.validate()?;
    Ok(potential)
}

/// Reconstruct a strictly positive BAANDI Hartree radial potential (`r > 0`, stripping `r(1) = 0`)
/// from a parsed [`JukkrAsaPotential`], optionally measuring inverse resampling round-trip error
/// against a source BAANDI `(r_bohr, v_in_ha)` potential.
pub fn reconstruct_baandi_potential(
    potential: &JukkrAsaPotential,
    v_gauge_shift_ha: f64,
    source_for_err: Option<(&[f64], &[f64])>,
) -> Result<ReconstructedBaandiPotential, JukkrPotentialError> {
    potential.validate()?;
    if !v_gauge_shift_ha.is_finite() {
        return Err(JukkrPotentialError::InvalidOptions(format!(
            "v_gauge_shift_ha must be finite, got {v_gauge_shift_ha}"
        )));
    }

    let z = potential.header.z_atom;
    let r_full = potential.radial_mesh_bohr();
    let n_pos = r_full.len() - 1;
    let mut r_bohr = Vec::with_capacity(n_pos);
    let mut v_scr_ha = Vec::with_capacity(n_pos);
    let mut v_total_ha = Vec::with_capacity(n_pos);

    for (&r, &v_ry) in r_full.iter().zip(potential.v_scr_ry.iter()).skip(1) {
        let v_scr_h = ry_to_ha(v_ry) - v_gauge_shift_ha;
        let v_tot_h = v_scr_h - z / r;
        if !v_scr_h.is_finite() || !v_tot_h.is_finite() {
            return Err(JukkrPotentialError::InvalidFormat(format!(
                "non-finite reconstructed potential at r={r}"
            )));
        }
        r_bohr.push(r);
        v_scr_ha.push(v_scr_h);
        v_total_ha.push(v_tot_h);
    }

    let f0 = r_bohr[0] * v_total_ha[0];
    let f1 = r_bohr[1] * v_total_ha[1];
    let measured_cusp = (r_bohr[1] * f0 - r_bohr[0] * f1) / (r_bohr[1] - r_bohr[0]);
    if (measured_cusp + z).abs() > CUSP_TOL_HA_BOHR {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "reconstructed nuclear cusp mismatch: measured={measured_cusp:.6}, expected={:.6}",
            -z
        )));
    }

    let (max_abs_err_vs_source_ha, rms_err_vs_source_ha) =
        if let Some((src_r, src_v)) = source_for_err {
            if src_r.len() != src_v.len() || src_r.is_empty() {
                return Err(JukkrPotentialError::InvalidCheckpoint(
                    "source_for_err arrays must be non-empty and equal length".into(),
                ));
            }
            let ln_rec: Vec<f64> = r_bohr.iter().map(|&r| r.ln()).collect();
            let mut max_err = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let mut count = 0usize;
            for (&rs, &vs) in src_r.iter().zip(src_v.iter()) {
                if rs < r_bohr[0] {
                    continue;
                }
                let vs_scr = vs + z / rs;
                let rec_scr = lagrange_k_1d(&ln_rec, &v_scr_ha, rs.ln(), 6);
                let err = (rec_scr - vs_scr).abs();
                max_err = max_err.max(err);
                sum_sq += err * err;
                count += 1;
            }
            if count == 0 {
                (None, None)
            } else {
                (Some(max_err), Some((sum_sq / (count as f64)).sqrt()))
            }
        } else {
            (None, None)
        };

    Ok(ReconstructedBaandiPotential {
        r_bohr,
        v_total_ha,
        v_scr_ha,
        z_atom: z,
        r_ws_bohr: potential.header.rws_bohr,
        measured_nuclear_cusp_ha_bohr: measured_cusp,
        max_abs_err_vs_source_ha,
        rms_err_vs_source_ha,
    })
}

/// Collapse BAANDI relativistic `(n, kappa)` core eigenvalues (`abs_ha`) into canonical
/// degeneracy-weighted non-spin-orbit JuKKR `(LCORE, ECORE_ry)` cards.
///
/// Fails closed if `core_eigs` is empty, contains invalid `(n, kappa)`, misses a spin-orbit
/// partner (incomplete `2(2l+1)` subshell), or disagrees with `expected_core_electrons`.
pub fn collapse_dirac_core_shells_to_jukkr_cards(
    core_eigs: &[CoreEigenvalueAudit],
    expected_core_electrons: f64,
    v_mtz_ha: f64,
    v_gauge_shift_ha: f64,
) -> Result<Vec<JukkrCoreCard>, JukkrPotentialError> {
    if core_eigs.is_empty() {
        return Err(JukkrPotentialError::InvalidCheckpoint(
            "missing core shell eigenvalues for nonzero-Z JuKKR ASA export".into(),
        ));
    }
    if !v_mtz_ha.is_finite() || !v_gauge_shift_ha.is_finite() {
        return Err(JukkrPotentialError::InvalidOptions(
            "v_mtz_ha and v_gauge_shift_ha must be finite".into(),
        ));
    }

    // Group by (n, l) in ascending canonical shell order.
    let mut grouped: BTreeMap<(usize, usize), (usize, f64)> = BTreeMap::new();
    let mut total_deg = 0usize;
    for audit in core_eigs {
        let spec = DiracCoreStateSpec::new(audit.n, audit.kappa)?;
        let expected_deg = spec.degeneracy();
        if audit.degeneracy != expected_deg {
            return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                "core subshell (n={}, kappa={}) degeneracy mismatch: got {}, expected {expected_deg}",
                audit.n, audit.kappa, audit.degeneracy
            )));
        }
        if !audit.eigenvalue_ha.is_finite() {
            return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                "non-finite core eigenvalue for (n={}, kappa={})",
                audit.n, audit.kappa
            )));
        }
        let l = spec.l();
        let entry = grouped.entry((audit.n, l)).or_insert((0, 0.0));
        entry.0 += expected_deg;
        entry.1 += (expected_deg as f64) * audit.eigenvalue_ha;
        total_deg += expected_deg;
    }

    if ((total_deg as f64) - expected_core_electrons).abs() > 1e-6 {
        return Err(JukkrPotentialError::InvalidCheckpoint(format!(
            "core shell capacity sum ({total_deg}) does not match checkpoint core_electrons ({expected_core_electrons})"
        )));
    }

    let mut cards = Vec::with_capacity(grouped.len());
    for ((n, l), (deg_sum, weighted_e_abs_ha)) in grouped {
        let full_shell_deg = 2 * (2 * l + 1);
        if deg_sum != full_shell_deg {
            return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                "incomplete spin-orbit core shell (n={n}, l={l}): got degeneracy {deg_sum}, expected full shell {full_shell_deg}"
            )));
        }
        let e_avg_abs_ha = weighted_e_abs_ha / (deg_sum as f64);
        let e_rel_ha = e_avg_abs_ha - v_mtz_ha;
        let ecore_ry = ha_to_ry(e_rel_ha + v_gauge_shift_ha);
        cards.push(JukkrCoreCard { lcore: l, ecore_ry });
    }
    Ok(cards)
}

fn resolve_core_eigenvalues(
    state: &KkrScfAcceptedState,
    fingerprint: &KkrCheckpointPhysicsFingerprint,
    options: &JukkrAsaExportOptions,
) -> Result<Vec<CoreEigenvalueAudit>, JukkrPotentialError> {
    if let Some(eigs) = &options.core_eigenvalues_abs_ha {
        return Ok(eigs.clone());
    }
    let comp = &state.components[0];
    let raw_specs = fingerprint.core_shell_specs.first().ok_or_else(|| {
        JukkrPotentialError::InvalidCheckpoint(
            "checkpoint physics_fingerprint contains no core_shell_specs and no core_eigenvalues_abs_ha were provided".into(),
        )
    })?;
    if raw_specs.is_empty() {
        return Err(JukkrPotentialError::InvalidCheckpoint(
            "checkpoint core_shell_specs is empty; JuKKR nonzero export requires explicit core shells".into(),
        ));
    }
    let specs: Vec<DiracCoreStateSpec> = raw_specs
        .iter()
        .map(|&(n, kappa)| DiracCoreStateSpec::new(n, kappa))
        .collect::<Result<Vec<_>, _>>()?;

    let solver_cfg = match fingerprint.core_mode.as_str() {
        "dirac_live" => {
            if let Some(c) = fingerprint.core_speed_of_light_au {
                DiracCoreSolverConfig::fully_relativistic_with_c(c)
            } else {
                DiracCoreSolverConfig::fully_relativistic()
            }
        }
        "non_relativistic_live" => DiracCoreSolverConfig::non_relativistic(),
        other => {
            return Err(JukkrPotentialError::InvalidCheckpoint(format!(
                "checkpoint core_mode='{other}' requires explicit options.core_eigenvalues_abs_ha"
            )));
        }
    };

    let v_core_abs_ha: Vec<f64> = comp.v_in_ha.iter().map(|&v| v + state.v_mtz_ha).collect();
    let sol = solve_dirac_core_shells(
        &comp.r_bohr,
        &v_core_abs_ha,
        comp.atomic_number_z,
        &specs,
        solver_cfg,
    )?;

    Ok(sol
        .states
        .into_iter()
        .map(|s| CoreEigenvalueAudit {
            n: s.spec.n,
            kappa: s.spec.kappa,
            degeneracy: s.spec.degeneracy(),
            eigenvalue_ha: s.epsilon_ha,
        })
        .collect())
}

fn validate_header(h: &JukkrAsaPotentialHeader) -> Result<(), JukkrPotentialError> {
    if h.title.trim().is_empty() {
        return Err(JukkrPotentialError::InvalidFormat(
            "JuKKR potential title is empty".into(),
        ));
    }
    for (name, val) in [
        ("rmt_touch_bohr", h.rmt_touch_bohr),
        ("alat_bohr", h.alat_bohr),
        ("rmt_mesh_bohr", h.rmt_mesh_bohr),
        ("z_atom", h.z_atom),
        ("rws_bohr", h.rws_bohr),
        ("efermi_ry", h.efermi_ry),
        ("vbc_ry", h.vbc_ry),
        ("mesh_a", h.mesh_a),
        ("mesh_b", h.mesh_b),
    ] {
        if !val.is_finite() {
            return Err(JukkrPotentialError::InvalidFormat(format!(
                "non-finite header field {name}={val}"
            )));
        }
    }
    if h.z_atom <= 0.0 {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "ZATOM must be > 0 for nonzero JuKKR ASA interchange, got {}",
            h.z_atom
        )));
    }
    if h.alat_bohr <= 0.0 || h.rws_bohr <= 0.0 || h.rmt_touch_bohr <= 0.0 || h.rmt_mesh_bohr <= 0.0
    {
        return Err(JukkrPotentialError::InvalidFormat(
            "ALAT, RWS, RMT_touch, and RMT_mesh must all be > 0".into(),
        ));
    }
    if h.rmt_touch_bohr > h.rws_bohr + R_MATCH_TOL_BOHR
        || h.rmt_mesh_bohr > h.rws_bohr + R_MATCH_TOL_BOHR
    {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "RMT ({}, {}) exceeds RWS ({})",
            h.rmt_touch_bohr, h.rmt_mesh_bohr, h.rws_bohr
        )));
    }
    if h.irws < MIN_JUKKR_IRWS {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "IRWS={} must be >= {MIN_JUKKR_IRWS}",
            h.irws
        )));
    }
    if h.mesh_a <= 0.0 || h.mesh_b <= 0.0 {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "mesh parameters A={}, B={} must be > 0",
            h.mesh_a, h.mesh_b
        )));
    }
    let implied_rws = h.mesh_b * ((h.mesh_a * ((h.irws - 1) as f64)).exp() - 1.0);
    if !implied_rws.is_finite() || (implied_rws - h.rws_bohr).abs() > R_MATCH_TOL_BOHR {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "RWS mismatch: header RWS={}, implied B*(exp(A*(IRWS-1))-1)={implied_rws:.9} (tol={R_MATCH_TOL_BOHR})",
            h.rws_bohr
        )));
    }
    if h.ncore != h.core_cards.len() {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "NCORE={} does not match parsed core_cards.len()={}",
            h.ncore,
            h.core_cards.len()
        )));
    }
    if h.ncore == 0 {
        return Err(JukkrPotentialError::InvalidFormat(
            "NCORE=0 is invalid for nonzero-Z JuKKR ASA interchange".into(),
        ));
    }
    if h.inew != 1 {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "unsupported JuKKR INEW={}, expected 1",
            h.inew
        )));
    }
    for (idx, card) in h.core_cards.iter().enumerate() {
        if card.lcore > 4 || !card.ecore_ry.is_finite() {
            return Err(JukkrPotentialError::InvalidFormat(format!(
                "invalid core card #{idx}: lcore={}, ecore_ry={}",
                card.lcore, card.ecore_ry
            )));
        }
    }
    Ok(())
}

fn build_jukkr_radial_mesh(irws: usize, mesh_a: f64, mesh_b: f64) -> Vec<f64> {
    let mut r = Vec::with_capacity(irws);
    for i in 0..irws {
        if i == 0 {
            r.push(0.0);
        } else {
            r.push(mesh_b * ((mesh_a * (i as f64)).exp() - 1.0));
        }
    }
    r
}

fn eval_screening_ha(r_src: &[f64], ln_r_src: &[f64], v_scr_src: &[f64], r_eval: f64) -> f64 {
    if r_eval <= r_src[0] {
        // Linear origin extrapolation avoids Runge blowup across the 40x r_0/dr_0 gap.
        let slope = (v_scr_src[1] - v_scr_src[0]) / (r_src[1] - r_src[0]);
        return v_scr_src[0] + slope * (r_eval - r_src[0]);
    }
    lagrange4_1d(ln_r_src, v_scr_src, r_eval.ln())
}

fn lagrange_k_1d(xs: &[f64], ys: &[f64], x: f64, order: usize) -> f64 {
    let n = xs.len();
    let k = order.clamp(2, n);
    let idx = xs.partition_point(|&v| v <= x).saturating_sub(1);
    let start = idx.saturating_sub(k / 2 - 1).min(n - k);
    let x_win = &xs[start..start + k];
    let y_win = &ys[start..start + k];
    let mut sum = 0.0_f64;
    for (a, (&xa, &ya)) in x_win.iter().zip(y_win.iter()).enumerate() {
        let mut num = 1.0_f64;
        let mut den = 1.0_f64;
        for (b, &xb) in x_win.iter().enumerate() {
            if b != a {
                num *= x - xb;
                den *= xa - xb;
            }
        }
        sum += ya * (num / den);
    }
    sum
}

fn lagrange4_1d(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    lagrange_k_1d(xs, ys, x, 4)
}

/// Format an `f64` as a strict 20-character Fortran `D20.12` field (`±d.ddddddddddddD±dd`).
pub fn format_fortran_d20_12(val: f64) -> String {
    let raw = format!("{val:.12E}");
    let (mantissa, exp_str) = raw.split_once('E').unwrap_or((&raw, "0"));
    let exp_num: i32 = exp_str.parse().unwrap_or(0);
    let formatted = if exp_num >= 0 {
        format!("{mantissa}D+{exp_num:02}")
    } else {
        format!("{mantissa}D-{:02}", -exp_num)
    };
    format!("{formatted:>20}")
}

/// Parse a Fortran floating-point token supporting `D`/`d` and `E`/`e` exponents fail-closed.
pub fn parse_fortran_f64(token: &str) -> Result<f64, String> {
    let t = token.trim();
    if t.is_empty() {
        return Err("empty token".into());
    }
    let lower = t.to_ascii_lowercase();
    if matches!(lower.as_str(), "nan" | "inf" | "+inf" | "-inf" | "infinity") {
        return Err(format!("non-finite literal '{t}'"));
    }
    let d_count = t.chars().filter(|&c| c == 'D' || c == 'd').count();
    let e_count = t.chars().filter(|&c| c == 'E' || c == 'e').count();
    if d_count + e_count > 1 {
        return Err(format!("multiple exponent markers in '{t}'"));
    }
    let normalized = if d_count == 1 {
        t.replacen(['D', 'd'], "E", 1)
    } else {
        t.to_string()
    };
    let val: f64 = normalized
        .parse()
        .map_err(|_| format!("unparseable Fortran float '{t}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite value parsed from '{t}'"));
    }
    Ok(val)
}

fn parse_f64_tokens(
    line: &str,
    expected: usize,
    ctx: &str,
) -> Result<Vec<f64>, JukkrPotentialError> {
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() != expected {
        return Err(JukkrPotentialError::InvalidFormat(format!(
            "{ctx} expects {expected} tokens, got {}",
            toks.len()
        )));
    }
    let mut vals = Vec::with_capacity(expected);
    for tok in toks {
        let v = parse_fortran_f64(tok).map_err(|msg| {
            JukkrPotentialError::InvalidFormat(format!("{ctx} token '{tok}': {msg}"))
        })?;
        vals.push(v);
    }
    Ok(vals)
}

/// Split a Fortran `4D20.12` data line safely even when negative numbers abut adjacent columns
/// (e.g. ` 1.000000000000D+00-2.000000000000D+00`).
fn split_fortran_d20_tokens(line: &str) -> Vec<String> {
    if line.is_ascii() && !line.is_empty() && line.len() <= 80 && line.len().is_multiple_of(20) {
        let ncols = line.len() / 20;
        let chunks: Vec<String> = (0..ncols)
            .map(|c| line[c * 20..(c + 1) * 20].trim().to_string())
            .collect();
        if chunks
            .iter()
            .all(|c| !c.is_empty() && !c.contains(char::is_whitespace))
        {
            return chunks;
        }
    }
    line.split_whitespace().map(ToString::to_string).collect()
}
