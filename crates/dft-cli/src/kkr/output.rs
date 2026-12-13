//! Transactional atomic output writers, CSV formatting, and SHA-256 provenance for `baandi kkr`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dft_physics::kkr::conventions::{dos_per_ha_to_per_ry, ha_to_ry};
use dft_physics::kkr::cpa::{AsaCpaDosPoint, CpaDosPoint};
use dft_physics::kkr::cpa_electrostatics::CpaElectrostaticsModel;
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scf_contract::KkrScfOutcome;
use dft_physics::kkr::tau_dos::AsaDosPoint;
use dft_physics::kkr::vwn::{KkrXcFunctional, VwnVariant};
use dft_physics::kkr::w2_contract::{
    CoreEigenvalueAudit, KkrCheckpointPhysicsFingerprint, KkrEnergyBreakdownAudit,
    KkrPhysicsExecutionAudit,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::KkrCliError;
use super::config::{KKR_INPUT_SCHEMA_VERSION, PreparedKkrInput};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Machine-readable provenance document written to `kkr_provenance.json`.
#[derive(Clone, Debug, Serialize)]
pub struct KkrProvenance {
    pub schema_version: u32,
    pub mode: String,
    pub scope: String,
    pub verification_status: String,
    pub verification_note: String,
    pub input_path: String,
    pub input_sha256: String,
    pub potential_sha256s: Vec<PotentialProvenance>,
    pub output_sha256s: BTreeMap<String, String>,
    pub units: UnitsProvenance,
    pub v_mtz_ha: f64,
    pub lmax: usize,
    pub lmmax: usize,
    pub eta_ha: f64,
    pub spin: String,
    pub spin_normalization: String,
    pub lattice: LatticeProvenance,
    pub k_mesh: KMeshProvenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_grid: Option<EnergyGridProvenance>,
    pub convergence: ConvergenceProvenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub physics_execution_audit: Option<PhysicsExecutionAuditDto>,
}

/// Serializable DTO mirroring `w2_contract::CoreEigenvalueAudit`.
#[derive(Clone, Debug, Serialize)]
pub struct CoreEigenvalueAuditDto {
    pub n: usize,
    pub kappa: isize,
    pub degeneracy: usize,
    pub eigenvalue_ha: f64,
}

/// Serializable DTO mirroring `w2_contract::KkrEnergyBreakdownAudit`.
#[derive(Clone, Debug, Serialize)]
pub struct EnergyBreakdownAuditDto {
    pub band_energy_rel_ha: f64,
    pub potential_expectation_ha: f64,
    pub kinetic_valence_ha: f64,
    pub nuclear_energy_ha: f64,
    pub hartree_energy_ha: f64,
    pub xc_energy_ha: f64,
    pub madelung_energy_ha: f64,
    pub total_energy_ha: f64,
    pub core_band_energy_rel_ha: Option<f64>,
    pub core_kinetic_energy_ha: Option<f64>,
    pub total_energy_all_electron_ha: Option<f64>,
}

/// Serializable DTO mirroring `w2_contract::KkrPhysicsExecutionAudit`.
#[derive(Clone, Debug, Serialize)]
pub struct PhysicsExecutionAuditDto {
    pub valence_relativity_executed: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed_of_light_au: Option<f64>,
    pub xc_functional_executed: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vwn_variant_executed: Option<String>,
    pub core_mode_executed: String,
    pub core_shells_solved: usize,
    pub component_core_eigenvalues: Vec<Vec<CoreEigenvalueAuditDto>>,
    pub electrostatics_executed: String,
    pub madelung_energy_ha: f64,
    pub component_madelung_shifts_ha: Vec<f64>,
    pub component_delta_q: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_energy_breakdown_ha: Option<EnergyBreakdownAuditDto>,
}

impl From<&KkrPhysicsExecutionAudit> for PhysicsExecutionAuditDto {
    fn from(a: &KkrPhysicsExecutionAudit) -> Self {
        let vwn_variant_executed = a.vwn_variant_executed.map(|v| match v {
            VwnVariant::Vwn5 => "vwn5".to_string(),
            VwnVariant::VwnRpa => "vwn_rpa".to_string(),
        });
        let component_core_eigenvalues = a
            .component_core_eigenvalues
            .iter()
            .map(|list| {
                list.iter()
                    .map(|e: &CoreEigenvalueAudit| CoreEigenvalueAuditDto {
                        n: e.n,
                        kappa: e.kappa,
                        degeneracy: e.degeneracy,
                        eigenvalue_ha: e.eigenvalue_ha,
                    })
                    .collect()
            })
            .collect();
        let total_energy_breakdown_ha =
            a.total_energy_breakdown_ha
                .map(|b: KkrEnergyBreakdownAudit| EnergyBreakdownAuditDto {
                    band_energy_rel_ha: b.band_energy_rel_ha,
                    potential_expectation_ha: b.potential_expectation_ha,
                    kinetic_valence_ha: b.kinetic_valence_ha,
                    nuclear_energy_ha: b.nuclear_energy_ha,
                    hartree_energy_ha: b.hartree_energy_ha,
                    xc_energy_ha: b.xc_energy_ha,
                    madelung_energy_ha: b.madelung_energy_ha,
                    total_energy_ha: b.total_energy_ha,
                    core_band_energy_rel_ha: b.core_band_energy_rel_ha,
                    core_kinetic_energy_ha: b.core_kinetic_energy_ha,
                    total_energy_all_electron_ha: b.total_energy_all_electron_ha,
                });
        Self {
            valence_relativity_executed: a.valence_relativity_executed.clone(),
            speed_of_light_au: a.speed_of_light_au,
            xc_functional_executed: a.xc_functional_executed.clone(),
            vwn_variant_executed,
            core_mode_executed: a.core_mode_executed.clone(),
            core_shells_solved: a.core_shells_solved,
            component_core_eigenvalues,
            electrostatics_executed: a.electrostatics_executed.clone(),
            madelung_energy_ha: a.madelung_energy_ha,
            component_madelung_shifts_ha: a.component_madelung_shifts_ha.clone(),
            component_delta_q: a.component_delta_q.clone(),
            total_energy_breakdown_ha,
        }
    }
}

/// Build a baseline runtime physics execution audit from validated options (used when a
/// Week-1 DOS/SCF backend does not emit a specialized Week-2 audit).
pub fn baseline_execution_audit(prepared: &PreparedKkrInput) -> KkrPhysicsExecutionAudit {
    let n_comp = prepared.components.len();
    let (valence_relativity_executed, speed_of_light_au) =
        match prepared.week2_options.valence_relativity {
            ValenceRelativityMode::NonRelativistic => ("non_relativistic".to_string(), None),
            ValenceRelativityMode::ScalarRelativistic { speed_of_light_au } => {
                ("scalar_relativistic".to_string(), Some(speed_of_light_au))
            }
            ValenceRelativityMode::FullyRelativistic => ("fully_relativistic".to_string(), None),
        };
    let (xc_functional_executed, vwn_variant_executed) = match prepared.week2_options.xc_functional
    {
        KkrXcFunctional::LdaPz81 => ("lda_pz81".to_string(), None),
        KkrXcFunctional::LdaVwn5 => ("lda_vwn5".to_string(), Some(VwnVariant::Vwn5)),
        KkrXcFunctional::LdaVwnRpa => ("lda_vwn_rpa".to_string(), Some(VwnVariant::VwnRpa)),
    };
    let electrostatics_executed = match prepared.week2_options.electrostatics {
        CpaElectrostaticsModel::None => "none",
        CpaElectrostaticsModel::ScreenedImpurityAsa { .. } => "screened_impurity_asa",
        CpaElectrostaticsModel::ScreenedImpurityWithOnSite { .. } => {
            "screened_impurity_with_onsite"
        }
    }
    .to_string();
    KkrPhysicsExecutionAudit {
        valence_relativity_executed,
        speed_of_light_au,
        xc_functional_executed,
        vwn_variant_executed,
        core_mode_executed: prepared.week2_options.core_update.as_str().to_string(),
        core_shells_solved: 0,
        component_core_eigenvalues: vec![Vec::new(); n_comp],
        electrostatics_executed,
        madelung_energy_ha: 0.0,
        component_madelung_shifts_ha: vec![0.0; n_comp],
        component_delta_q: vec![0.0; n_comp],
        total_energy_breakdown_ha: None,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PotentialProvenance {
    pub label: String,
    pub concentration: f64,
    pub path: String,
    pub sha256: String,
    pub z_atom: f64,
    pub r_mt_bohr: f64,
    pub v_mtz_ha: f64,
    pub n_radial_points: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub core_density_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub core_density_sha256: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct UnitsProvenance {
    pub internal_length: String,
    pub internal_energy: String,
    pub input_length: String,
    pub input_energy: String,
    pub energy_reference: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct LatticeProvenance {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bravais: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub a_bohr: Option<f64>,
    pub vectors_bohr: [[f64; 3]; 3],
    pub volume_bohr3: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct KMeshProvenance {
    pub grid: [usize; 3],
    pub shift: [f64; 3],
    pub symmetry: String,
    pub n_kpoints: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct EnergyGridProvenance {
    pub e_min_ha: f64,
    pub e_max_ha: f64,
    pub n_points: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_fermi_ha: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConvergenceProvenance {
    PureMetalDos {
        converged: bool,
        energy_points: usize,
        integrated_dos_states_per_cell: f64,
    },
    CpaDos {
        converged: bool,
        energy_points: usize,
        integrated_dos_states_per_cell: f64,
        max_cpa_iterations: usize,
        max_cpa_t_residual: f64,
        max_cpa_tau_residual: f64,
        cpa_tolerance: f64,
        enforce_causality: bool,
    },
    ExperimentalScf {
        converged: bool,
        iterations: usize,
        resumed_from_iteration: Option<usize>,
        contour_workers: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        contour_workers_executed: Option<usize>,
        cpa_dual_start_check: bool,
        total_damping_retries: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        continued_from_checkpoint_path: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        continued_from_checkpoint_sha256: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        continued_from_concentrations: Option<BTreeMap<String, f64>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        legacy_continuation_grid_metadata_bypassed: Option<bool>,
        e_fermi_ha: f64,
        total_energy_ha: f64,
        energy_diff_ha: Option<f64>,
        charge_neutrality_err: f64,
        density_rms: f64,
        potential_rms_ha: f64,
        max_cpa_t_residual: f64,
        max_cpa_tau_residual: f64,
    },
    PostScfDos {
        converged: bool,
        energy_points: usize,
        integrated_dos_states_per_cell: f64,
        integrated_dos_at_ef: f64,
        source_checkpoint_path: String,
        source_checkpoint_sha256: String,
        source_scf_iteration: usize,
        source_e_fermi_ha: f64,
        source_v_mtz_ha: f64,
        source_potential_rms_ha: f64,
    },
}

/// Optional checkpoint-sourced potential override when building `kkr_provenance.json`
/// for `mode = "post_scf_dos"`.
#[derive(Clone, Debug)]
pub struct PostScfProvenanceOverride {
    pub potentials: Vec<PotentialProvenance>,
    pub v_mtz_ha: f64,
    pub e_fermi_ha: f64,
}

impl KkrProvenance {
    pub fn build(
        prepared: &PreparedKkrInput,
        outputs: Vec<(String, String)>,
        convergence: ConvergenceProvenance,
        execution_audit: Option<&KkrPhysicsExecutionAudit>,
    ) -> Self {
        Self::build_with_override(prepared, outputs, convergence, execution_audit, None)
    }

    pub fn build_with_override(
        prepared: &PreparedKkrInput,
        outputs: Vec<(String, String)>,
        convergence: ConvergenceProvenance,
        execution_audit: Option<&KkrPhysicsExecutionAudit>,
        post_scf_override: Option<PostScfProvenanceOverride>,
    ) -> Self {
        let mut output_sha256s = BTreeMap::new();
        for (name, sha) in outputs {
            output_sha256s.insert(name, sha);
        }
        let (v_mtz_ha, e_fermi_override, potential_sha256s) = match post_scf_override {
            Some(ov) => (ov.v_mtz_ha, Some(ov.e_fermi_ha), ov.potentials),
            None => {
                let pots = prepared
                    .components
                    .iter()
                    .filter_map(|c| {
                        let common = c.common.as_ref()?;
                        Some(PotentialProvenance {
                            label: c.label.clone(),
                            concentration: c.concentration,
                            path: c
                                .potential_path
                                .as_ref()
                                .map(|p| p.display().to_string())
                                .unwrap_or_default(),
                            sha256: c.potential_sha256.clone().unwrap_or_default(),
                            z_atom: common.z_atom(),
                            r_mt_bohr: common.r_mt_bohr(),
                            v_mtz_ha: common.v_mtz_ha(),
                            n_radial_points: common.potential().r_bohr().len(),
                            core_density_path: c
                                .core_density_path
                                .as_ref()
                                .map(|p| p.display().to_string()),
                            core_density_sha256: c.core_density_sha256.clone(),
                        })
                    })
                    .collect();
                (prepared.conventions.v_mtz_ha, None, pots)
            }
        };

        Self {
            schema_version: KKR_INPUT_SCHEMA_VERSION,
            mode: prepared.mode.as_str().to_string(),
            scope: prepared.scope_tag().to_string(),
            verification_status: prepared.verification_status_tag().to_string(),
            verification_note: "Experimental KKR-ASA / single-site CPA feature (Issue #221). Only the separate fixed-potential fcc Al Pathway A fixture has been cross-checked against JuKKR; arbitrary systems, CPA, and SCF outputs are unvalidated."
                .to_string(),
            input_path: prepared.input_path.display().to_string(),
            input_sha256: prepared.input_sha256.clone(),
            potential_sha256s,
            output_sha256s,
            units: UnitsProvenance {
                internal_length: "bohr".to_string(),
                internal_energy: "hartree".to_string(),
                input_length: prepared.input_length_unit.as_str().to_string(),
                input_energy: prepared.input_energy_unit.as_str().to_string(),
                energy_reference: "relative_to_v_mtz_ha".to_string(),
            },
            v_mtz_ha,
            lmax: prepared.conventions.lmax,
            lmmax: prepared.conventions.lmmax(),
            eta_ha: prepared.eta_ha,
            spin: "nonmagnetic".to_string(),
            spin_normalization: "nonmagnetic_spin_summed".to_string(),
            lattice: LatticeProvenance {
                bravais: prepared.bravais.map(|b| b.as_str().to_string()),
                a_bohr: prepared.lattice_a_bohr,
                vectors_bohr: prepared.lattice_rows_bohr,
                volume_bohr3: prepared.cell.volume_bohr3(),
            },
            k_mesh: KMeshProvenance {
                grid: prepared.k_grid,
                shift: prepared.k_shift,
                symmetry: prepared.k_symmetry.as_str().to_string(),
                n_kpoints: prepared.kpoints.len(),
            },
            energy_grid: prepared.energy_grid.as_ref().map(|eg| EnergyGridProvenance {
                e_min_ha: eg.e_min_ha,
                e_max_ha: eg.e_max_ha,
                n_points: eg.n_points,
                e_fermi_ha: e_fermi_override.or(eg.e_fermi_ha),
            }),
            convergence,
            physics_execution_audit: execution_audit.map(PhysicsExecutionAuditDto::from),
        }
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>, KkrCliError> {
        let mut s = serde_json::to_string_pretty(self).map_err(|e| {
            KkrCliError::Io(format!("failed to serialize kkr_provenance.json: {e}"))
        })?;
        s.push('\n');
        Ok(s.into_bytes())
    }
}

/// Format pure-metal ASA on-site sphere DOS (`kkr_dos.csv`) in memory.
pub fn format_pure_asa_dos_csv(prepared: &PreparedKkrInput, points: &[AsaDosPoint]) -> String {
    format_pure_asa_dos_csv_with_anchor(prepared, prepared.conventions.v_mtz_ha, points, None)
}

/// Format pure-metal ASA on-site sphere DOS (`kkr_dos.csv`) with an explicit muffin-tin
/// energy zero `v_mtz_ha` and optional post-SCF checkpoint header annotations.
pub fn format_pure_asa_dos_csv_with_anchor(
    prepared: &PreparedKkrInput,
    v_mtz_ha: f64,
    points: &[AsaDosPoint],
    post_scf_meta: Option<(&str, usize, f64)>,
) -> String {
    let mut out = String::new();
    let v_mtz = v_mtz_ha;
    let lmax = prepared.conventions.lmax;
    let _ = writeln!(out, "# schema_version={}", prepared.schema_version);
    let _ = writeln!(out, "# mode={}", prepared.mode.as_str());
    let _ = writeln!(out, "# scope={}", prepared.scope_tag());
    let _ = writeln!(
        out,
        "# verification_status={}",
        prepared.verification_status_tag()
    );
    let _ = writeln!(out, "# v_mtz_ha={v_mtz:.17e}");
    let _ = writeln!(out, "# eta_ha={:.17e}", prepared.eta_ha);
    let _ = writeln!(out, "# lmax={lmax}");
    let _ = writeln!(out, "# spin=nonmagnetic_spin_summed");
    if let Some((ckpt_sha, scf_iter, ef_ha)) = post_scf_meta {
        let _ = writeln!(out, "# source_checkpoint_sha256={ckpt_sha}");
        let _ = writeln!(out, "# source_scf_iteration={scf_iter}");
        let _ = writeln!(out, "# source_e_fermi_ha={ef_ha:.17e}");
    }
    let _ = write!(
        out,
        "energy_ha,energy_abs_ha,energy_ry,total_dos_per_ha,total_dos_per_ry"
    );
    for l in 0..=lmax {
        let _ = write!(out, ",dos_l{l}_per_ha");
    }
    out.push('\n');

    for pt in points {
        let e_abs = pt.energy_ha + v_mtz;
        let _ = write!(
            out,
            "{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
            pt.energy_ha,
            e_abs,
            ha_to_ry(pt.energy_ha),
            pt.total_dos_per_ha,
            dos_per_ha_to_per_ry(pt.total_dos_per_ha),
        );
        for &dl in &pt.dos_l_per_ha {
            let _ = write!(out, ",{dl:.17e}");
        }
        out.push('\n');
    }
    out
}

/// Format fixed-potential single-site CPA DOS & spectral weights (`kkr_dos.csv`) in memory.
pub fn format_cpa_dos_csv(prepared: &PreparedKkrInput, points: &[CpaDosPoint]) -> String {
    let mut out = String::new();
    let v_mtz = prepared.conventions.v_mtz_ha;
    let _ = writeln!(out, "# schema_version={}", prepared.schema_version);
    let _ = writeln!(out, "# mode={}", prepared.mode.as_str());
    let _ = writeln!(out, "# scope={}", prepared.scope_tag());
    let _ = writeln!(
        out,
        "# verification_status={}",
        prepared.verification_status_tag()
    );
    let _ = writeln!(out, "# v_mtz_ha={v_mtz:.17e}");
    let _ = writeln!(out, "# eta_ha={:.17e}", prepared.eta_ha);
    let _ = writeln!(out, "# lmax={}", prepared.conventions.lmax);
    let _ = writeln!(out, "# spin=nonmagnetic_spin_summed");
    let _ = write!(
        out,
        "energy_ha,energy_abs_ha,energy_ry,total_dos_per_ha,total_dos_per_ry,free_dos_per_ha,delta_dos_per_ha,total_spectral_weight_per_ha,cpa_iterations,t_residual_inf,tau_residual_inf"
    );
    for comp in &prepared.components {
        let _ = write!(out, ",weight_{}_per_ha", sanitize_csv_col(&comp.label));
    }
    out.push('\n');

    for pt in points {
        let e_abs = pt.energy_ha + v_mtz;
        let _ = write!(
            out,
            "{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{},{:.17e},{:.17e}",
            pt.energy_ha,
            e_abs,
            ha_to_ry(pt.energy_ha),
            pt.total_dos_per_ha,
            dos_per_ha_to_per_ry(pt.total_dos_per_ha),
            pt.free_dos_per_ha,
            pt.delta_dos_per_ha,
            pt.total_spectral_weight,
            pt.solution.iterations,
            pt.solution.t_residual_inf,
            pt.solution.tau_residual_inf,
        );
        for &w in &pt.component_spectral_weights {
            let _ = write!(out, ",{w:.17e}");
        }
        out.push('\n');
    }
    out
}

/// Format component- and `l`-resolved ASA sphere CPA DOS (`kkr_dos.csv`) in memory
/// (supports both NR and SR fixed-potential and `post_scf_dos` alloy runs).
pub fn format_asa_cpa_dos_csv_with_anchor(
    prepared: &PreparedKkrInput,
    v_mtz_ha: f64,
    points: &[AsaCpaDosPoint],
    post_scf_meta: Option<(&str, usize, f64)>,
) -> String {
    let mut out = String::new();
    let v_mtz = v_mtz_ha;
    let lmax = prepared.conventions.lmax;
    let _ = writeln!(out, "# schema_version={}", prepared.schema_version);
    let _ = writeln!(out, "# mode={}", prepared.mode.as_str());
    let _ = writeln!(out, "# scope={}", prepared.scope_tag());
    let _ = writeln!(
        out,
        "# verification_status={}",
        prepared.verification_status_tag()
    );
    let _ = writeln!(out, "# v_mtz_ha={v_mtz:.17e}");
    let _ = writeln!(out, "# eta_ha={:.17e}", prepared.eta_ha);
    let _ = writeln!(out, "# lmax={lmax}");
    let _ = writeln!(out, "# spin=nonmagnetic_spin_summed");
    if let Some((ckpt_sha, scf_iter, ef_ha)) = post_scf_meta {
        let _ = writeln!(out, "# source_checkpoint_sha256={ckpt_sha}");
        let _ = writeln!(out, "# source_scf_iteration={scf_iter}");
        let _ = writeln!(out, "# source_e_fermi_ha={ef_ha:.17e}");
    }
    let _ = write!(
        out,
        "energy_ha,energy_abs_ha,energy_ry,total_dos_per_ha,total_dos_per_ry"
    );
    for l in 0..=lmax {
        let _ = write!(out, ",dos_l{l}_per_ha");
    }
    for comp in &prepared.components {
        let col = sanitize_csv_col(&comp.label);
        let _ = write!(out, ",dos_{col}_total_per_ha");
        for l in 0..=lmax {
            let _ = write!(out, ",dos_{col}_l{l}_per_ha");
        }
    }
    let _ = writeln!(out, ",cpa_iterations,cpa_t_residual,cpa_tau_residual");

    for pt in points {
        let e_abs = pt.energy_ha + v_mtz;
        let _ = write!(
            out,
            "{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
            pt.energy_ha,
            e_abs,
            ha_to_ry(pt.energy_ha),
            pt.total_dos_per_ha,
            dos_per_ha_to_per_ry(pt.total_dos_per_ha),
        );
        for &dl in &pt.dos_by_l_per_ha {
            let _ = write!(out, ",{dl:.17e}");
        }
        for comp in &pt.components {
            let _ = write!(out, ",{:.17e}", comp.total_dos_per_ha);
            for &dl in &comp.dos_by_l_per_ha {
                let _ = write!(out, ",{dl:.17e}");
            }
        }
        let _ = writeln!(
            out,
            ",{},{:.17e},{:.17e}",
            pt.cpa_iterations, pt.cpa_t_residual, pt.cpa_tau_residual
        );
    }
    out
}

/// Format converged SCF summary (`kkr_scf_summary.json`) in memory.
pub fn format_scf_summary_json(
    prepared: &PreparedKkrInput,
    outcome: &KkrScfOutcome,
    execution_audit: Option<&KkrPhysicsExecutionAudit>,
    contour_workers_executed: Option<usize>,
) -> Result<Vec<u8>, KkrCliError> {
    #[derive(Serialize)]
    struct ComponentSummary<'a> {
        label: &'a str,
        concentration: f64,
        atomic_number_z: f64,
        core_electrons: f64,
        valence_electrons: f64,
    }

    #[derive(Serialize)]
    struct HistoryRecord {
        iteration: usize,
        e_fermi_ha: f64,
        total_energy_ha: f64,
        energy_diff_ha: Option<f64>,
        charge_neutrality_err: f64,
        density_rms: f64,
        potential_rms_ha: f64,
        max_cpa_t_residual: f64,
        max_cpa_tau_residual: f64,
        cpa_points_evaluated: usize,
        cpa_max_iterations: usize,
        damping_retries: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        effective_mixing_beta: Option<f64>,
    }

    #[derive(Serialize)]
    struct ScfSummaryDoc<'a> {
        schema_version: u32,
        mode: &'a str,
        scope: &'a str,
        verification_status: &'a str,
        converged: bool,
        iteration: usize,
        resumed_from_iteration: Option<usize>,
        contour_workers: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        contour_workers_executed: Option<usize>,
        total_damping_retries: usize,
        e_fermi_ha: f64,
        v_mtz_ha: f64,
        total_energy_ha: f64,
        components: Vec<ComponentSummary<'a>>,
        history: Vec<HistoryRecord>,
        #[serde(skip_serializing_if = "Option::is_none")]
        physics_execution_audit: Option<PhysicsExecutionAuditDto>,
    }

    let doc = ScfSummaryDoc {
        schema_version: KKR_INPUT_SCHEMA_VERSION,
        mode: prepared.mode.as_str(),
        scope: prepared.scope_tag(),
        verification_status: prepared.verification_status_tag(),
        converged: outcome.final_state.converged,
        iteration: outcome.final_state.iteration,
        resumed_from_iteration: outcome.resumed_from_iteration,
        contour_workers: prepared.scf.as_ref().map_or(1, |s| s.contour_workers),
        contour_workers_executed,
        total_damping_retries: outcome.total_damping_retries,
        e_fermi_ha: outcome.final_state.e_fermi_ha,
        v_mtz_ha: outcome.final_state.v_mtz_ha,
        total_energy_ha: outcome.final_state.total_energy_ha,
        components: outcome
            .final_state
            .components
            .iter()
            .map(|c| ComponentSummary {
                label: &c.label,
                concentration: c.concentration,
                atomic_number_z: c.atomic_number_z,
                core_electrons: c.core_electrons,
                valence_electrons: c.valence_electrons,
            })
            .collect(),
        history: outcome
            .history
            .iter()
            .map(|h| HistoryRecord {
                iteration: h.iteration,
                e_fermi_ha: h.e_fermi_ha,
                total_energy_ha: h.total_energy_ha,
                energy_diff_ha: h.residuals.energy_diff_ha,
                charge_neutrality_err: h.residuals.charge_neutrality_err,
                density_rms: h.residuals.density_rms,
                potential_rms_ha: h.residuals.potential_rms_ha,
                max_cpa_t_residual: h.residuals.max_cpa_t_residual,
                max_cpa_tau_residual: h.residuals.max_cpa_tau_residual,
                cpa_points_evaluated: h.cpa_summary.points_evaluated,
                cpa_max_iterations: h.cpa_summary.max_cpa_iterations,
                damping_retries: h.damping_retries,
                effective_mixing_beta: h.effective_mixing_beta,
            })
            .collect(),
        physics_execution_audit: execution_audit.map(PhysicsExecutionAuditDto::from),
    };

    let mut s = serde_json::to_string_pretty(&doc)
        .map_err(|e| KkrCliError::Io(format!("failed to serialize kkr_scf_summary.json: {e}")))?;
    s.push('\n');
    Ok(s.into_bytes())
}

/// Format converged SCF O1–O6 final-state export (`kkr_scf_final_state.json`) in memory.
pub fn format_scf_final_state_json(
    prepared: &PreparedKkrInput,
    outcome: &KkrScfOutcome,
    execution_audit: &KkrPhysicsExecutionAudit,
    checkpoint_sha256: Option<String>,
) -> Result<Vec<u8>, KkrCliError> {
    #[derive(Serialize)]
    struct FinalStateUnitsDto {
        length: &'static str,
        energy: &'static str,
        density: &'static str,
    }

    #[derive(Serialize)]
    struct PhysicsFingerprintExportDto {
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

    impl From<KkrCheckpointPhysicsFingerprint> for PhysicsFingerprintExportDto {
        fn from(fp: KkrCheckpointPhysicsFingerprint) -> Self {
            Self {
                valence_relativity: fp.valence_relativity,
                valence_speed_of_light_au: fp.valence_speed_of_light_au,
                xc_functional: fp.xc_functional,
                core_mode: fp.core_mode,
                core_speed_of_light_au: fp.core_speed_of_light_au,
                core_shell_specs: fp.core_shell_specs,
                electrostatics_model: fp.electrostatics_model,
                beta_scr: fp.beta_scr,
                alpha_onsite: fp.alpha_onsite,
            }
        }
    }

    #[derive(Serialize)]
    struct FinalStateResidualsDto {
        energy_diff_ha: Option<f64>,
        charge_neutrality_err: f64,
        density_rms: f64,
        potential_rms_ha: f64,
        max_cpa_t_residual: f64,
        max_cpa_tau_residual: f64,
    }

    #[derive(Serialize)]
    struct O1FermiAndGaugeDto {
        e_fermi_ha: f64,
        v_mtz_ha: f64,
        v_eff_at_rws_ha: f64,
        e_fermi_minus_v_rws_ha: f64,
    }

    #[derive(Serialize)]
    struct O2RadialPotentialComponentDto<'a> {
        label: &'a str,
        concentration: f64,
        r_bohr: &'a [f64],
        v_in_rel_ha: &'a [f64],
        v_out_rel_ha: &'a [f64],
        v_eff_minus_v_rws_ha: Vec<f64>,
    }

    #[derive(Serialize)]
    struct O3RadialDensityComponentDto<'a> {
        label: &'a str,
        concentration: f64,
        atomic_number_z: f64,
        core_electrons: f64,
        valence_electrons: f64,
        r_bohr: &'a [f64],
        n_val_r: &'a [f64],
        n_core_r: &'a [f64],
    }

    #[derive(Serialize)]
    struct O4CoreEigenvalueDto {
        n: usize,
        kappa: isize,
        degeneracy: usize,
        eigenvalue_ha: f64,
        eigenvalue_minus_v_rws_ha: f64,
    }

    #[derive(Serialize)]
    struct ScfFinalStateDoc<'a> {
        schema_version: u32,
        units: FinalStateUnitsDto,
        converged: bool,
        iteration: usize,
        input_sha256: &'a str,
        checkpoint_sha256: Option<String>,
        physics_fingerprint: PhysicsFingerprintExportDto,
        residuals: FinalStateResidualsDto,
        o1_fermi_and_gauge: O1FermiAndGaugeDto,
        o2_radial_potentials: Vec<O2RadialPotentialComponentDto<'a>>,
        o3_radial_densities: Vec<O3RadialDensityComponentDto<'a>>,
        o4_core_eigenvalues: Vec<Vec<O4CoreEigenvalueDto>>,
        o6_energies_ha: Option<EnergyBreakdownAuditDto>,
    }

    let state = &outcome.final_state;
    let v_mtz_ha = state.v_mtz_ha;
    let v_in_edge_weighted: f64 = state
        .components
        .iter()
        .map(|c| {
            let edge = c.v_in_ha.last().copied().unwrap_or(0.0);
            c.concentration * edge
        })
        .sum();
    let v_eff_at_rws_ha = v_mtz_ha + v_in_edge_weighted;
    let e_fermi_minus_v_rws_ha = state.e_fermi_ha - (v_eff_at_rws_ha - v_mtz_ha);

    let o2_radial_potentials: Vec<O2RadialPotentialComponentDto<'_>> = state
        .components
        .iter()
        .map(|c| {
            let v_rws_rel = c.v_in_ha.last().copied().unwrap_or(0.0);
            let v_eff_minus_v_rws_ha: Vec<f64> = c.v_in_ha.iter().map(|&v| v - v_rws_rel).collect();
            O2RadialPotentialComponentDto {
                label: &c.label,
                concentration: c.concentration,
                r_bohr: &c.r_bohr,
                v_in_rel_ha: &c.v_in_ha,
                v_out_rel_ha: &c.v_out_ha,
                v_eff_minus_v_rws_ha,
            }
        })
        .collect();

    let o3_radial_densities: Vec<O3RadialDensityComponentDto<'_>> = state
        .components
        .iter()
        .map(|c| O3RadialDensityComponentDto {
            label: &c.label,
            concentration: c.concentration,
            atomic_number_z: c.atomic_number_z,
            core_electrons: c.core_electrons,
            valence_electrons: c.valence_electrons,
            r_bohr: &c.r_bohr,
            n_val_r: &c.n_val_r,
            n_core_r: &c.n_core_r,
        })
        .collect();

    let o4_core_eigenvalues: Vec<Vec<O4CoreEigenvalueDto>> = state
        .components
        .iter()
        .enumerate()
        .map(|(alpha, comp)| {
            let v_comp_rws_ha = comp.v_in_ha.last().copied().unwrap_or(0.0) + v_mtz_ha;
            execution_audit
                .component_core_eigenvalues
                .get(alpha)
                .map(|list| {
                    list.iter()
                        .map(|e| O4CoreEigenvalueDto {
                            n: e.n,
                            kappa: e.kappa,
                            degeneracy: e.degeneracy,
                            eigenvalue_ha: e.eigenvalue_ha,
                            eigenvalue_minus_v_rws_ha: e.eigenvalue_ha - v_comp_rws_ha,
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();

    let o6_energies_ha =
        execution_audit
            .total_energy_breakdown_ha
            .map(|b| EnergyBreakdownAuditDto {
                band_energy_rel_ha: b.band_energy_rel_ha,
                potential_expectation_ha: b.potential_expectation_ha,
                kinetic_valence_ha: b.kinetic_valence_ha,
                nuclear_energy_ha: b.nuclear_energy_ha,
                hartree_energy_ha: b.hartree_energy_ha,
                xc_energy_ha: b.xc_energy_ha,
                madelung_energy_ha: b.madelung_energy_ha,
                total_energy_ha: b.total_energy_ha,
                core_band_energy_rel_ha: b.core_band_energy_rel_ha,
                core_kinetic_energy_ha: b.core_kinetic_energy_ha,
                total_energy_all_electron_ha: b.total_energy_all_electron_ha,
            });

    let doc = ScfFinalStateDoc {
        schema_version: KKR_INPUT_SCHEMA_VERSION,
        units: FinalStateUnitsDto {
            length: "bohr",
            energy: "hartree",
            density: "bohr^-3",
        },
        converged: state.converged,
        iteration: state.iteration,
        input_sha256: &prepared.input_sha256,
        checkpoint_sha256,
        physics_fingerprint: PhysicsFingerprintExportDto::from(
            prepared.week2_options.checkpoint_fingerprint(),
        ),
        residuals: FinalStateResidualsDto {
            energy_diff_ha: state.residuals.energy_diff_ha,
            charge_neutrality_err: state.residuals.charge_neutrality_err,
            density_rms: state.residuals.density_rms,
            potential_rms_ha: state.residuals.potential_rms_ha,
            max_cpa_t_residual: state.residuals.max_cpa_t_residual,
            max_cpa_tau_residual: state.residuals.max_cpa_tau_residual,
        },
        o1_fermi_and_gauge: O1FermiAndGaugeDto {
            e_fermi_ha: state.e_fermi_ha,
            v_mtz_ha,
            v_eff_at_rws_ha,
            e_fermi_minus_v_rws_ha,
        },
        o2_radial_potentials,
        o3_radial_densities,
        o4_core_eigenvalues,
        o6_energies_ha,
    };

    let mut s = serde_json::to_string_pretty(&doc).map_err(|e| {
        KkrCliError::Io(format!("failed to serialize kkr_scf_final_state.json: {e}"))
    })?;
    s.push('\n');
    Ok(s.into_bytes())
}

/// Write a batch of files transactionally into `output_dir`:
/// every payload is written and `sync_all()`ed to a sibling temporary file first,
/// then atomically renamed to its destination. On any failure, all temporary files
/// are cleaned up so no partial/corrupt artifacts are left behind.
pub fn write_files_transactional(
    output_dir: &Path,
    files: &[(&str, &[u8])],
) -> Result<Vec<PathBuf>, KkrCliError> {
    fs::create_dir_all(output_dir).map_err(|e| {
        KkrCliError::Io(format!(
            "failed to create output directory '{}': {e}",
            output_dir.display()
        ))
    })?;

    let pid = std::process::id();
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(files.len());

    // Stage 1: write + fsync all temporary files.
    for &(name, bytes) in files {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = output_dir.join(format!(".kkr_tmp.{pid}.{seq}.{name}"));
        let final_path = output_dir.join(name);

        let write_res = (|| -> Result<(), std::io::Error> {
            let mut f = File::create(&tmp_path)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            Ok(())
        })();

        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            for (prev_tmp, _) in &staged {
                let _ = fs::remove_file(prev_tmp);
            }
            return Err(KkrCliError::Io(format!(
                "failed to stage temporary output '{}': {e}",
                tmp_path.display()
            )));
        }
        staged.push((tmp_path, final_path));
    }

    // Stage 2: atomic renames in order (kkr_provenance.json is placed last by caller).
    let mut committed = Vec::with_capacity(staged.len());
    for (idx, (tmp_path, final_path)) in staged.iter().enumerate() {
        if let Err(e) = fs::rename(tmp_path, final_path) {
            for (rem_tmp, _) in &staged[idx..] {
                let _ = fs::remove_file(rem_tmp);
            }
            return Err(KkrCliError::Io(format!(
                "failed to commit output '{}': {e}",
                final_path.display()
            )));
        }
        committed.push(final_path.clone());
    }

    Ok(committed)
}

fn sanitize_csv_col(label: &str) -> String {
    label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
