//! Frozen cross-workstream opt-in physics, execution-audit, and checkpoint-fingerprint
//! contract for Week-2 KKR-ASA / single-site CPA wiring (Issue #221).
//!
//! Pure domain types only (zero `serde` or file I/O per ADR 0017 / `ownership.toml`).
//! Default values reproduce the Week-1 non-relativistic / LDA-PZ81 / frozen-core /
//! no-electrostatics route bit-for-bit.

use crate::kkr::cpa_electrostatics::{CpaElectrostaticsModel, DEFAULT_NEUTRALITY_TOL};
use crate::kkr::dirac_core::{CoreRelativityMode, DiracCoreSolverConfig, DiracCoreStateSpec};
use crate::kkr::scalar_rel::ValenceRelativityMode;
use crate::kkr::scf_contract::KkrScfError;
use crate::kkr::vwn::{KkrXcFunctional, VwnVariant};

/// Opt-in core charge density treatment during ASA SCF.
#[derive(Clone, Debug, PartialEq)]
pub enum KkrCoreUpdateMode {
    /// Week-1 default: keep the supplied `n_core_r` fixed across SCF iterations.
    FrozenCore,
    /// Re-solve bound core shells on each SCF step using `dirac_core::solve_dirac_core_shells`
    /// (supports both `CoreRelativityMode::NonRelativistic` and `CoreRelativityMode::FullyRelativistic`).
    ///
    /// `component_shells` has length `n_components`; each component's shell degeneracy sum
    /// `sum_s 2 |kappa_s|` must exactly equal `component.core_electrons`.
    LiveCore {
        solver: DiracCoreSolverConfig,
        component_shells: Vec<Vec<DiracCoreStateSpec>>,
    },
}

impl KkrCoreUpdateMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FrozenCore => "frozen",
            Self::LiveCore { solver, .. } => match solver.mode {
                CoreRelativityMode::NonRelativistic => "non_relativistic_live",
                CoreRelativityMode::FullyRelativistic => "dirac_live",
            },
        }
    }

    pub fn validate(&self, n_components: usize, core_electrons: &[f64]) -> Result<(), KkrScfError> {
        if core_electrons.len() != n_components {
            return Err(KkrScfError::InvalidConfig(format!(
                "core_electrons length {} != n_components {n_components}",
                core_electrons.len()
            )));
        }
        match self {
            Self::FrozenCore => Ok(()),
            Self::LiveCore {
                solver,
                component_shells,
            } => {
                solver.validate()?;
                if component_shells.len() != n_components {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "live core component_shells length {} != n_components {n_components}",
                        component_shells.len()
                    )));
                }
                for (idx, (shells, &expected_core)) in component_shells
                    .iter()
                    .zip(core_electrons.iter())
                    .enumerate()
                {
                    let mut shell_elec = 0.0_f64;
                    for spec in shells {
                        spec.validate()?;
                        shell_elec += spec.degeneracy() as f64;
                    }
                    if (shell_elec - expected_core).abs() > 1e-9 {
                        return Err(KkrScfError::InvalidConfig(format!(
                            "component {idx} live core shell occupancy {shell_elec} != core_electrons {expected_core}"
                        )));
                    }
                }
                Ok(())
            }
        }
    }
}

/// Explicit opt-in Week-2 physical compatibility options for `AsaKkrScfEvaluator`.
///
/// [`KkrWeek2PhysicsOptions::week1_default`] reproduces the Week-1 route bit-for-bit.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrWeek2PhysicsOptions {
    /// Valence scattering and radial density relativity mode (default: `NonRelativistic`).
    pub valence_relativity: ValenceRelativityMode,
    /// Explicit LDA XC functional (`LdaPz81`, `LdaVwn5`, or `LdaVwnRpa`; default: `LdaPz81`).
    pub xc_functional: KkrXcFunctional,
    /// Core charge density treatment (`FrozenCore` or `LiveCore`; default: `FrozenCore`).
    pub core_update: KkrCoreUpdateMode,
    /// ASA CPA charge-transfer electrostatics model (default: `CpaElectrostaticsModel::None`).
    pub electrostatics: CpaElectrostaticsModel,
    /// Global neutrality ceiling passed to `cpa_electrostatics::evaluate_cpa_madelung`.
    pub neutrality_tol: f64,
}

impl KkrWeek2PhysicsOptions {
    /// Exact Week-1 baseline options (non-relativistic, LDA-PZ81, frozen core, no electrostatics).
    pub const fn week1_default() -> Self {
        Self {
            valence_relativity: ValenceRelativityMode::NonRelativistic,
            xc_functional: KkrXcFunctional::LdaPz81,
            core_update: KkrCoreUpdateMode::FrozenCore,
            electrostatics: CpaElectrostaticsModel::None,
            neutrality_tol: DEFAULT_NEUTRALITY_TOL,
        }
    }

    /// True if all options match the Week-1 default route.
    pub fn is_week1_default(&self) -> bool {
        matches!(
            self.valence_relativity,
            ValenceRelativityMode::NonRelativistic
        ) && matches!(self.xc_functional, KkrXcFunctional::LdaPz81)
            && matches!(self.core_update, KkrCoreUpdateMode::FrozenCore)
            && matches!(self.electrostatics, CpaElectrostaticsModel::None)
    }

    /// Validate all opt-in physics parameters fail-closed before executing SCF.
    pub fn validate(&self, z_atoms: &[f64], core_electrons: &[f64]) -> Result<(), KkrScfError> {
        if z_atoms.is_empty() || z_atoms.len() != core_electrons.len() {
            return Err(KkrScfError::InvalidConfig(
                "z_atoms and core_electrons must be non-empty and equal length".into(),
            ));
        }
        for &z in z_atoms {
            self.valence_relativity.validate(z)?;
        }
        self.core_update.validate(z_atoms.len(), core_electrons)?;
        self.electrostatics.validate()?;
        if !self.neutrality_tol.is_finite() || self.neutrality_tol <= 0.0 {
            return Err(KkrScfError::InvalidConfig(format!(
                "neutrality_tol must be finite and > 0, got {}",
                self.neutrality_tol
            )));
        }
        Ok(())
    }

    /// Compute the deterministic checkpoint compatibility fingerprint for this option set.
    pub fn checkpoint_fingerprint(&self) -> KkrCheckpointPhysicsFingerprint {
        let (valence_relativity, valence_speed_of_light_au) = match self.valence_relativity {
            ValenceRelativityMode::NonRelativistic => ("non_relativistic".to_string(), None),
            ValenceRelativityMode::ScalarRelativistic { speed_of_light_au } => {
                ("scalar_relativistic".to_string(), Some(speed_of_light_au))
            }
            ValenceRelativityMode::FullyRelativistic => ("fully_relativistic".to_string(), None),
        };
        let xc_functional = match self.xc_functional {
            KkrXcFunctional::LdaPz81 => "lda_pz81",
            KkrXcFunctional::LdaVwn5 => "lda_vwn5",
            KkrXcFunctional::LdaVwnRpa => "lda_vwn_rpa",
        }
        .to_string();
        let (core_mode, core_speed_of_light_au, core_shell_specs) = match &self.core_update {
            KkrCoreUpdateMode::FrozenCore => ("frozen".to_string(), None, Vec::new()),
            KkrCoreUpdateMode::LiveCore {
                solver,
                component_shells,
            } => (
                self.core_update.as_str().to_string(),
                match solver.mode {
                    CoreRelativityMode::NonRelativistic => None,
                    CoreRelativityMode::FullyRelativistic => Some(solver.speed_of_light_au),
                },
                component_shells
                    .iter()
                    .map(|shells| shells.iter().map(|s| (s.n, s.kappa)).collect())
                    .collect(),
            ),
        };
        let (electrostatics_model, beta_scr, alpha_onsite) = match self.electrostatics {
            CpaElectrostaticsModel::None => ("none".to_string(), None, None),
            CpaElectrostaticsModel::ScreenedImpurityAsa { beta_scr } => {
                ("screened_impurity_asa".to_string(), Some(beta_scr), None)
            }
            CpaElectrostaticsModel::ScreenedImpurityWithOnSite {
                beta_scr,
                alpha_onsite,
            } => (
                "screened_impurity_with_onsite".to_string(),
                Some(beta_scr),
                Some(alpha_onsite),
            ),
        };
        KkrCheckpointPhysicsFingerprint {
            valence_relativity,
            valence_speed_of_light_au,
            xc_functional,
            core_mode,
            core_speed_of_light_au,
            core_shell_specs,
            electrostatics_model,
            beta_scr,
            alpha_onsite,
        }
    }
}

impl Default for KkrWeek2PhysicsOptions {
    fn default() -> Self {
        Self::week1_default()
    }
}

/// Deterministic physics-configuration fingerprint persisted inside checkpoints so
/// resuming under incompatible Week-2 opt-in settings fails closed.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrCheckpointPhysicsFingerprint {
    pub valence_relativity: String,
    pub valence_speed_of_light_au: Option<f64>,
    pub xc_functional: String,
    pub core_mode: String,
    pub core_speed_of_light_au: Option<f64>,
    /// Per-component `(n, kappa)` shell lists (empty for `frozen` core).
    pub core_shell_specs: Vec<Vec<(usize, isize)>>,
    pub electrostatics_model: String,
    pub beta_scr: Option<f64>,
    pub alpha_onsite: Option<f64>,
}

impl KkrCheckpointPhysicsFingerprint {
    /// Legacy Week-1 checkpoint fingerprint (used when older v1 checkpoints omit the field).
    pub fn week1_default() -> Self {
        KkrWeek2PhysicsOptions::week1_default().checkpoint_fingerprint()
    }

    /// Compare two fingerprints within tight floating-point tolerance (`1e-12`).
    pub fn matches(&self, other: &Self) -> bool {
        fn opt_f64_eq(a: Option<f64>, b: Option<f64>) -> bool {
            match (a, b) {
                (None, None) => true,
                (Some(x), Some(y)) => {
                    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-12 * (1.0 + x.abs())
                }
                _ => false,
            }
        }
        self.valence_relativity == other.valence_relativity
            && opt_f64_eq(
                self.valence_speed_of_light_au,
                other.valence_speed_of_light_au,
            )
            && self.xc_functional == other.xc_functional
            && self.core_mode == other.core_mode
            && opt_f64_eq(self.core_speed_of_light_au, other.core_speed_of_light_au)
            && self.core_shell_specs == other.core_shell_specs
            && self.electrostatics_model == other.electrostatics_model
            && opt_f64_eq(self.beta_scr, other.beta_scr)
            && opt_f64_eq(self.alpha_onsite, other.alpha_onsite)
    }
}

/// Live core bound-state eigenvalue recorded by `AsaKkrScfEvaluator` when `LiveCore` executes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreEigenvalueAudit {
    pub n: usize,
    pub kappa: isize,
    pub degeneracy: usize,
    pub eigenvalue_ha: f64,
}

/// Runtime execution audit proving which physical code paths actually executed.
#[derive(Clone, Debug, PartialEq)]
pub struct KkrPhysicsExecutionAudit {
    pub valence_relativity_executed: String,
    pub speed_of_light_au: Option<f64>,
    pub xc_functional_executed: String,
    pub vwn_variant_executed: Option<VwnVariant>,
    pub core_mode_executed: String,
    pub core_shells_solved: usize,
    pub component_core_eigenvalues: Vec<Vec<CoreEigenvalueAudit>>,
    pub electrostatics_executed: String,
    pub madelung_energy_ha: f64,
    pub component_madelung_shifts_ha: Vec<f64>,
    pub component_delta_q: Vec<f64>,
    pub total_energy_breakdown_ha: Option<KkrEnergyBreakdownAudit>,
}

/// Site-averaged ASA total energy decomposition recorded in provenance/summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KkrEnergyBreakdownAudit {
    pub band_energy_rel_ha: f64,
    pub potential_expectation_ha: f64,
    pub kinetic_valence_ha: f64,
    pub nuclear_energy_ha: f64,
    pub hartree_energy_ha: f64,
    pub xc_energy_ha: f64,
    pub madelung_energy_ha: f64,
    pub total_energy_ha: f64,
    /// Concentration-weighted core eigenvalue sum relative to `v_mtz_ha` (present only for live core).
    pub core_band_energy_rel_ha: Option<f64>,
    /// Shift-invariant live core kinetic energy `sum_s g_s (eps_s - v_mtz) - int 4 pi r^2 n_core V_in dr`
    /// (present only for live core; `None` for `FrozenCore`, never faked).
    pub core_kinetic_energy_ha: Option<f64>,
    /// All-electron ASA total energy `total_energy_ha + core_kinetic_energy_ha` (present only for live core).
    pub total_energy_all_electron_ha: Option<f64>,
}
