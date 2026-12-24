//! ASA single-site CPA charge-transfer electrostatics (Screened Impurity Model,
//! Workstream W2-4, Issue #221).
//!
//! Independently derived from published ASA-CPA electrostatics theory:
//! - D. D. Johnson and F. J. Pinski, *Phys. Rev. B* **48**, 11553 (1993)
//! - A. V. Ruban and H. L. Skriver, *Comput. Mater. Sci.* **15**, 119 (1999)
//! - A. V. Ruban, S. I. Simak, P. A. Korzhavyi, and H. L. Skriver,
//!   *Phys. Rev. B* **66**, 024202 (2002)
//!
//! ## Physics & Sign Conventions (Hartree Atomic Units, `e^2 = 1`)
//!
//! All quantities use Hartree atomic units (`Bohr`, `Hartree`, `1 Ha = 2 Ry`,
//! elementary electron charge `-1`, nuclear charge `+Z_alpha`).
//!
//! For a random substitutional alloy on a fixed Bravais lattice with ASA
//! Wigner-Seitz radius `R_WS`:
//! - Each species `alpha` has concentration `c_alpha in [0, 1]` (`sum_alpha c_alpha = 1`),
//!   nuclear charge `Z_alpha >= 0`, and sphere-integrated total electron count
//!   `Q_elec,alpha = N_core,alpha + N_val,alpha >= 0`.
//! - The excess electron charge transferred into ASA sphere `alpha` is
//!   ```text
//!   Delta q_alpha = Q_elec,alpha - Z_alpha,
//!   ```
//!   so `Delta q_alpha > 0` means excess electrons (net negative monopole charge
//!   `q_net,alpha = Z_alpha - Q_elec,alpha = -Delta q_alpha < 0`), and global alloy
//!   neutrality requires
//!   ```text
//!   sum_alpha c_alpha * Delta q_alpha = 0.
//!   ```
//! - In the Screened Impurity Model (SIM), the net monopole charge `q_net,alpha` on
//!   site `alpha` is screened by a neutralizing surrounding shell of charge
//!   `-q_net,alpha = +Delta q_alpha` at effective radius `R_scr = R_WS / beta_eff`
//!   (`beta_eff >= 0` dimensionless; `beta_eff = beta_scr` for
//!   [`CpaElectrostaticsModel::ScreenedImpurityAsa`], and
//!   `beta_eff = beta_scr + alpha_onsite` for
//!   [`CpaElectrostaticsModel::ScreenedImpurityWithOnSite`]).
//! - The electrostatic potential energy acting on an **electron** (charge `-1`)
//!   inside sphere `alpha` due to the surrounding screening shell (`+Delta q_alpha`) is
//!   uniform across the sphere:
//!   ```text
//!   V_M,alpha = -(beta_eff / R_WS) * Delta q_alpha   [Hartree].
//!   ```
//!   Check sign: a sphere with excess electrons (`Delta q_alpha > 0`, net negative)
//!   is surrounded by a net positive screening shell (`+Delta q_alpha`), which is
//!   attractive to electrons (`V_M,alpha < 0`), matching the Hartree/nuclear sign
//!   convention in [`super::scf_physics`] (`V_nuc = -Z / r < 0`).
//! - The stabilizing electrostatic Madelung / screening energy per alloy site is
//!   ```text
//!   E_M = (1 / 2) sum_alpha c_alpha * Delta q_alpha * V_M,alpha
//!       = -(1 / 2) sum_alpha c_alpha * (beta_eff / R_WS) * (Delta q_alpha)^2 <= 0   [Hartree].
//!   ```
//! - **Exact variational Kohn-Sham consistency:** Since
//!   `Delta q_alpha = int_0^{R_WS} 4 pi r^2 n_tot,alpha(r) dr - Z_alpha`,
//!   ```text
//!   (1 / c_alpha) * delta E_M / delta n_tot,alpha(r) = V_M,alpha,
//!   ```
//!   and for any neutral charge-transfer variation `(Delta q_A + eps/c_A, Delta q_B - eps/c_B)`,
//!   `d E_M / d eps = V_M,A - V_M,B`.
//! - **Exact `V_MTZ` invariance:** Global neutrality `sum_alpha c_alpha Delta q_alpha = 0`
//!   guarantees `sum_alpha c_alpha V_M,alpha = 0`, so the concentration-weighted average
//!   ASA sphere boundary potential `v_mtz_ha` is unchanged.
//! - **Energy accounting with `scf_physics`:** Because `T_val,alpha` in
//!   [`super::scf_physics`] subtracts `int n_val,alpha(r) V_in,alpha(r) dr` from the
//!   contour band energy, adding `V_M,alpha` uniformly to `V_out,alpha(r)` and adding
//!   `+E_M` to the site-averaged ASA total energy yields the stationary Kohn-Sham
//!   ASA+SIM energy functional.

use std::f64::consts::SQRT_2;

use crate::kkr::conventions::RY_PER_HA;
use crate::kkr::scf_contract::{KkrScfComponentState, KkrScfError};

/// Tolerance for verifying that component concentrations sum to `1.0`.
pub const CONCENTRATION_SUM_TOL: f64 = 1e-12;

/// Default global charge-neutrality tolerance (`|sum_alpha c_alpha Delta q_alpha|`, electrons).
pub const DEFAULT_NEUTRALITY_TOL: f64 = 1e-8;

/// Reference dimensionless SIM screening parameter for random fcc alloys
/// (Ruban & Skriver, *Comput. Mater. Sci.* **15**, 119 (1999)); documented as a
/// named constant only — callers must choose the model and parameter explicitly.
pub const RUBAN_SKRIVER_FCC_BETA_SCR: f64 = 0.7;

/// Explicit ASA single-site CPA charge-transfer electrostatics model
/// (Hartree atomic units, `e^2 = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpaElectrostaticsModel {
    /// Charge-transfer electrostatics explicitly disabled: returns zero shifts
    /// and zero Madelung energy while still enforcing concentration and
    /// global charge-neutrality validation.
    None,
    /// Single-site Screened Impurity Model (SIM) in ASA:
    /// `V_M,alpha = -(beta_scr / R_WS) * Delta q_alpha`,
    /// `E_M = -(1 / 2) sum_alpha c_alpha (beta_scr / R_WS) (Delta q_alpha)^2`.
    ScreenedImpurityAsa {
        /// Dimensionless screening parameter (`>= 0.0`, finite).
        beta_scr: f64,
    },
    /// Variationally consistent SIM combining an inter-site screening factor
    /// `beta_scr >= 0.0` with an explicit on-site / short-range screening factor
    /// `alpha_onsite >= 0.0` (`beta_eff = beta_scr + alpha_onsite`):
    /// `V_M,alpha = -(beta_eff / R_WS) * Delta q_alpha`,
    /// `E_M = -(1 / 2) sum_alpha c_alpha (beta_eff / R_WS) (Delta q_alpha)^2`.
    ///
    /// Reduces identically to [`Self::ScreenedImpurityAsa`] when `alpha_onsite == 0.0`.
    ScreenedImpurityWithOnSite {
        /// Dimensionless inter-site screening parameter (`>= 0.0`, finite).
        beta_scr: f64,
        /// Dimensionless on-site / short-range screening parameter (`>= 0.0`, finite).
        alpha_onsite: f64,
    },
}

impl CpaElectrostaticsModel {
    /// Validate model parameters, failing closed on negative or non-finite values.
    pub fn validate(&self) -> Result<(), KkrScfError> {
        let _ = self.effective_beta()?;
        Ok(())
    }

    /// Return the combined dimensionless screening factor `beta_eff >= 0.0`.
    pub fn effective_beta(&self) -> Result<f64, KkrScfError> {
        match *self {
            Self::None => Ok(0.0),
            Self::ScreenedImpurityAsa { beta_scr } => {
                if !beta_scr.is_finite() || beta_scr < 0.0 {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "CPA electrostatics beta_scr must be finite and >= 0, got {beta_scr}"
                    )));
                }
                Ok(beta_scr)
            }
            Self::ScreenedImpurityWithOnSite {
                beta_scr,
                alpha_onsite,
            } => {
                if !beta_scr.is_finite() || beta_scr < 0.0 {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "CPA electrostatics beta_scr must be finite and >= 0, got {beta_scr}"
                    )));
                }
                if !alpha_onsite.is_finite() || alpha_onsite < 0.0 {
                    return Err(KkrScfError::InvalidConfig(format!(
                        "CPA electrostatics alpha_onsite must be finite and >= 0, got {alpha_onsite}"
                    )));
                }
                let beta_eff = beta_scr + alpha_onsite;
                if !beta_eff.is_finite() {
                    return Err(KkrScfError::InvalidConfig(
                        "CPA electrostatics effective screening factor overflowed".into(),
                    ));
                }
                Ok(beta_eff)
            }
        }
    }
}

/// Per-component ASA sphere charge accounting entering CPA charge-transfer electrostatics.
#[derive(Clone, Debug, PartialEq)]
pub struct CpaSiteCharge {
    /// Human-readable species identifier (e.g., `"A"`, `"B"`).
    pub label: String,
    /// Atomic site concentration `c_alpha in [0, 1]`; sum across components equals `1.0`.
    pub concentration: f64,
    /// Nuclear charge `Z_alpha >= 0.0` (elementary charge units).
    pub atomic_number_z: f64,
    /// Total sphere-integrated electron count `Q_elec,alpha = N_core,alpha + N_val,alpha >= 0.0`.
    pub total_electrons: f64,
}

impl CpaSiteCharge {
    /// Construct a validated per-component ASA charge record.
    pub fn new(
        label: impl Into<String>,
        concentration: f64,
        atomic_number_z: f64,
        total_electrons: f64,
    ) -> Result<Self, KkrScfError> {
        let record = Self {
            label: label.into(),
            concentration,
            atomic_number_z,
            total_electrons,
        };
        record.validate()?;
        Ok(record)
    }

    /// Build a validated charge record from a [`KkrScfComponentState`] using
    /// `total_electrons = core_electrons + valence_electrons`.
    pub fn from_component_state(comp: &KkrScfComponentState) -> Result<Self, KkrScfError> {
        Self::new(
            comp.label.clone(),
            comp.concentration,
            comp.atomic_number_z,
            comp.core_electrons + comp.valence_electrons,
        )
    }

    /// Validate finiteness and physical bounds of all fields.
    pub fn validate(&self) -> Result<(), KkrScfError> {
        if !self.concentration.is_finite()
            || !self.atomic_number_z.is_finite()
            || !self.total_electrons.is_finite()
        {
            return Err(KkrScfError::NonFiniteState(format!(
                "component '{}' contains non-finite charge or concentration",
                self.label
            )));
        }
        if !(0.0..=1.0).contains(&self.concentration) {
            return Err(KkrScfError::InvalidState(format!(
                "component '{}' concentration must be in [0, 1], got {}",
                self.label, self.concentration
            )));
        }
        if self.atomic_number_z < 0.0 {
            return Err(KkrScfError::InvalidState(format!(
                "component '{}' atomic_number_z must be >= 0, got {}",
                self.label, self.atomic_number_z
            )));
        }
        if self.total_electrons < 0.0 {
            return Err(KkrScfError::InvalidState(format!(
                "component '{}' total_electrons must be >= 0, got {}",
                self.label, self.total_electrons
            )));
        }
        Ok(())
    }

    /// Excess electron charge `Delta q_alpha = Q_elec,alpha - Z_alpha` (electrons).
    #[inline]
    pub fn excess_electrons(&self) -> f64 {
        self.total_electrons - self.atomic_number_z
    }
}

/// Output of ASA CPA charge-transfer electrostatics evaluation (Hartree atomic units).
#[derive(Clone, Debug, PartialEq)]
pub struct CpaMadelungResult {
    /// Per-component excess electron charge `Delta q_alpha = Q_elec,alpha - Z_alpha` (electrons).
    pub delta_q: Vec<f64>,
    /// Per-component uniform electron potential shift `V_M,alpha` in Hartree.
    pub potential_shift_ha: Vec<f64>,
    /// Electrostatic Madelung / screening energy `E_M` per alloy site in Hartree (`<= 0`).
    pub madelung_energy_ha: f64,
    /// Concentration-weighted mean potential shift `sum_alpha c_alpha V_M,alpha` in Hartree.
    pub weighted_mean_shift_ha: f64,
    /// Absolute global charge neutrality error `|sum_alpha c_alpha Delta q_alpha|` (electrons).
    pub global_neutrality_err: f64,
}

/// Evaluate ASA single-site CPA Madelung potential shifts `V_M,alpha` and electrostatic
/// energy `E_M` in Hartree atomic units.
///
/// Fails closed (never silently neutralizes or rescales) if:
/// - `model` parameters are negative or non-finite,
/// - `r_ws_bohr <= 0` or non-finite,
/// - `neutrality_tol < 0` or non-finite,
/// - `charges` is empty, has any invalid/non-finite entry, or `|sum c_alpha - 1| > 1e-12`,
/// - global neutrality fails (`|sum_alpha c_alpha (Q_elec,alpha - Z_alpha)| > neutrality_tol`).
pub fn evaluate_cpa_madelung(
    model: CpaElectrostaticsModel,
    r_ws_bohr: f64,
    charges: &[CpaSiteCharge],
    neutrality_tol: f64,
) -> Result<CpaMadelungResult, KkrScfError> {
    let beta_eff = model.effective_beta()?;

    if !r_ws_bohr.is_finite() || r_ws_bohr <= 0.0 {
        return Err(KkrScfError::InvalidConfig(format!(
            "ASA Wigner-Seitz radius r_ws_bohr must be finite and > 0, got {r_ws_bohr}"
        )));
    }
    if !neutrality_tol.is_finite() || neutrality_tol < 0.0 {
        return Err(KkrScfError::InvalidConfig(format!(
            "neutrality_tol must be finite and >= 0, got {neutrality_tol}"
        )));
    }
    if charges.is_empty() {
        return Err(KkrScfError::InvalidState(
            "CPA electrostatics requires at least one component".into(),
        ));
    }

    let mut c_sum = 0.0_f64;
    let mut delta_q = Vec::with_capacity(charges.len());
    let mut weighted_dq = 0.0_f64;

    for comp in charges {
        comp.validate()?;
        c_sum += comp.concentration;
        let dq = comp.excess_electrons();
        if !dq.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "component '{}' excess electron charge is non-finite",
                comp.label
            )));
        }
        delta_q.push(dq);
        if comp.concentration > 0.0 {
            weighted_dq += comp.concentration * dq;
        }
    }

    if (c_sum - 1.0).abs() > CONCENTRATION_SUM_TOL {
        return Err(KkrScfError::InvalidState(format!(
            "component concentrations must sum to 1.0 within {CONCENTRATION_SUM_TOL:.1e}, got {c_sum:.15}"
        )));
    }

    let global_neutrality_err = weighted_dq.abs();
    if !global_neutrality_err.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "global charge neutrality residual is non-finite".into(),
        ));
    }
    if global_neutrality_err > neutrality_tol {
        return Err(KkrScfError::InvalidState(format!(
            "global charge neutrality violated: |sum_alpha c_alpha Delta q_alpha| = {global_neutrality_err:.6e} > tol = {neutrality_tol:.6e}"
        )));
    }

    let inv_r_ws = beta_eff / r_ws_bohr;
    let mut potential_shift_ha = Vec::with_capacity(charges.len());
    let mut weighted_mean_shift_ha = 0.0_f64;
    let mut madelung_energy_ha = 0.0_f64;

    for (comp, &dq) in charges.iter().zip(delta_q.iter()) {
        let shift = if inv_r_ws == 0.0 || dq == 0.0 {
            0.0
        } else {
            -inv_r_ws * dq
        };
        potential_shift_ha.push(shift);
        if comp.concentration > 0.0 && shift != 0.0 {
            weighted_mean_shift_ha += comp.concentration * shift;
            madelung_energy_ha += 0.5 * comp.concentration * dq * shift;
        }
    }

    if potential_shift_ha.iter().any(|v| !v.is_finite())
        || !weighted_mean_shift_ha.is_finite()
        || !madelung_energy_ha.is_finite()
    {
        return Err(KkrScfError::NonFiniteState(
            "CPA electrostatics produced non-finite potential shift or Madelung energy".into(),
        ));
    }

    Ok(CpaMadelungResult {
        delta_q,
        potential_shift_ha,
        madelung_energy_ha,
        weighted_mean_shift_ha,
        global_neutrality_err,
    })
}

/// Pure helper returning shifted radial output potentials
/// `V_shifted,alpha(r) = V_out,alpha(r) + madelung.potential_shift_ha[alpha]`
/// without mutating the input slices.
pub fn apply_madelung_potential_shifts(
    v_out_per_component: &[Vec<f64>],
    madelung: &CpaMadelungResult,
) -> Result<Vec<Vec<f64>>, KkrScfError> {
    if v_out_per_component.is_empty() {
        return Err(KkrScfError::InvalidState(
            "apply_madelung_potential_shifts requires at least one component".into(),
        ));
    }
    if v_out_per_component.len() != madelung.potential_shift_ha.len() {
        return Err(KkrScfError::InvalidState(format!(
            "component potential count ({}) does not match Madelung shift count ({})",
            v_out_per_component.len(),
            madelung.potential_shift_ha.len()
        )));
    }

    let mut out = Vec::with_capacity(v_out_per_component.len());
    for (idx, (v_in, &shift)) in v_out_per_component
        .iter()
        .zip(madelung.potential_shift_ha.iter())
        .enumerate()
    {
        if !shift.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite Madelung shift at component index {idx}"
            )));
        }
        let mut shifted = Vec::with_capacity(v_in.len());
        for (r_idx, &v) in v_in.iter().enumerate() {
            let val = v + shift;
            if !v.is_finite() || !val.is_finite() {
                return Err(KkrScfError::NonFiniteState(format!(
                    "non-finite potential at component {idx}, radial index {r_idx}"
                )));
            }
            shifted.push(val);
        }
        out.push(shifted);
    }

    Ok(out)
}

/// Output of the published-physics one-site fcc nearest-neighbor off-linear ASA
/// electrostatics helper (independent published-physics model only; MuST parity is
/// NOT claimed because MuST's effective branch and `q_old`/`q_new` evaluation timing
/// are unverified).
///
/// Uses the net sphere charge convention `q_alpha = Z_alpha - N_alpha = -Delta q_alpha`,
/// fcc nearest-neighbor distance `R_1 = a / sqrt(2)`, and split-state evaluation:
/// - `V_alpha = +q_old,alpha / R_1` Ha (`+2 * q_old,alpha / R_1` Ry), depending ONLY on `q_old`
/// - `E = -(1 / 2) * sum_alpha (c_alpha * q_new,alpha^2) / R_1` Ha/site
///   (`-sum_alpha (c_alpha * q_new,alpha^2) / R_1` Ry/site), depending ONLY on `q_new`
#[derive(Clone, Debug, PartialEq)]
pub struct FccOffLinearAsaResult {
    /// One-site fcc nearest-neighbor distance `R_1 = a / sqrt(2)` in Bohr.
    pub r1_bohr: f64,
    /// Per-component off-linear potential shift `V_alpha = +q_old,alpha / R_1` in Hartree.
    pub potential_shift_ha: Vec<f64>,
    /// Per-component off-linear potential shift `V_alpha = +2 * q_old,alpha / R_1` in Rydberg.
    pub potential_shift_ry: Vec<f64>,
    /// Electrostatic energy per site `E = -(1/2) sum_alpha c_alpha q_new,alpha^2 / R_1` in Hartree/site.
    pub energy_ha: f64,
    /// Electrostatic energy per site `E = -sum_alpha c_alpha q_new,alpha^2 / R_1` in Rydberg/site.
    pub energy_ry: f64,
    /// Global neutrality residual `|sum_alpha c_alpha q_old,alpha|` (electrons).
    pub q_old_neutrality_err: f64,
    /// Global neutrality residual `|sum_alpha c_alpha q_new,alpha|` (electrons).
    pub q_new_neutrality_err: f64,
}

/// Evaluate the published-physics one-site fcc nearest-neighbor off-linear ASA
/// electrostatics model with explicit split-state `q_old` / `q_new` inputs
/// (`q = Z - N`, net ion+electron sphere charge).
///
/// Independent published-physics carry-forward helper ONLY; does NOT claim MuST
/// parity (MuST's effective branch and `q_old`/`q_new` evaluation timing are unverified).
///
/// Fails closed if `a_bohr <= 0` or non-finite, `neutrality_tol < 0` or non-finite,
/// slice lengths differ or are empty, any entry is non-finite, concentrations are
/// outside `[0, 1]` or do not sum to `1.0`, or either `q_old` or `q_new` violates
/// global neutrality `|sum_alpha c_alpha q_alpha| <= neutrality_tol`.
pub fn evaluate_fcc_nn_offlinear_asa(
    a_bohr: f64,
    concentrations: &[f64],
    q_old: &[f64],
    q_new: &[f64],
    neutrality_tol: f64,
) -> Result<FccOffLinearAsaResult, KkrScfError> {
    if !a_bohr.is_finite() || a_bohr <= 0.0 {
        return Err(KkrScfError::InvalidConfig(format!(
            "fcc lattice constant a_bohr must be finite and > 0, got {a_bohr}"
        )));
    }
    if !neutrality_tol.is_finite() || neutrality_tol < 0.0 {
        return Err(KkrScfError::InvalidConfig(format!(
            "neutrality_tol must be finite and >= 0, got {neutrality_tol}"
        )));
    }
    if concentrations.is_empty() {
        return Err(KkrScfError::InvalidState(
            "fcc off-linear ASA electrostatics requires at least one component".into(),
        ));
    }
    if concentrations.len() != q_old.len() || concentrations.len() != q_new.len() {
        return Err(KkrScfError::InvalidState(format!(
            "slice length mismatch: concentrations={}, q_old={}, q_new={}",
            concentrations.len(),
            q_old.len(),
            q_new.len()
        )));
    }

    let mut c_sum = 0.0_f64;
    let mut weighted_q_old = 0.0_f64;
    let mut weighted_q_new = 0.0_f64;

    for (idx, ((&c, &qo), &qn)) in concentrations
        .iter()
        .zip(q_old.iter())
        .zip(q_new.iter())
        .enumerate()
    {
        if !c.is_finite() || !qo.is_finite() || !qn.is_finite() {
            return Err(KkrScfError::NonFiniteState(format!(
                "non-finite concentration or sphere charge at component index {idx}"
            )));
        }
        if !(0.0..=1.0).contains(&c) {
            return Err(KkrScfError::InvalidState(format!(
                "component {idx} concentration must be in [0, 1], got {c}"
            )));
        }
        c_sum += c;
        if c > 0.0 {
            weighted_q_old += c * qo;
            weighted_q_new += c * qn;
        }
    }

    if (c_sum - 1.0).abs() > CONCENTRATION_SUM_TOL {
        return Err(KkrScfError::InvalidState(format!(
            "component concentrations must sum to 1.0 within {CONCENTRATION_SUM_TOL:.1e}, got {c_sum:.15}"
        )));
    }

    let q_old_neutrality_err = weighted_q_old.abs();
    let q_new_neutrality_err = weighted_q_new.abs();
    if !q_old_neutrality_err.is_finite() || !q_new_neutrality_err.is_finite() {
        return Err(KkrScfError::NonFiniteState(
            "non-finite neutrality residual in fcc off-linear ASA evaluation".into(),
        ));
    }
    if q_old_neutrality_err > neutrality_tol {
        return Err(KkrScfError::InvalidState(format!(
            "q_old global neutrality violated: |sum c_a q_old,a| = {q_old_neutrality_err:.6e} > tol = {neutrality_tol:.6e}"
        )));
    }
    if q_new_neutrality_err > neutrality_tol {
        return Err(KkrScfError::InvalidState(format!(
            "q_new global neutrality violated: |sum c_a q_new,a| = {q_new_neutrality_err:.6e} > tol = {neutrality_tol:.6e}"
        )));
    }

    let r1_bohr = a_bohr / SQRT_2;
    let mut potential_shift_ha = Vec::with_capacity(concentrations.len());
    let mut potential_shift_ry = Vec::with_capacity(concentrations.len());
    let mut energy_ha = 0.0_f64;

    for ((&c, &qo), &qn) in concentrations.iter().zip(q_old.iter()).zip(q_new.iter()) {
        let v_ha = if qo == 0.0 { 0.0 } else { qo / r1_bohr };
        let v_ry = RY_PER_HA * v_ha;
        potential_shift_ha.push(v_ha);
        potential_shift_ry.push(v_ry);
        if c > 0.0 && qn != 0.0 {
            energy_ha -= 0.5 * c * qn * qn / r1_bohr;
        }
    }
    let energy_ry = RY_PER_HA * energy_ha;

    if potential_shift_ha.iter().any(|v| !v.is_finite())
        || potential_shift_ry.iter().any(|v| !v.is_finite())
        || !energy_ha.is_finite()
        || !energy_ry.is_finite()
    {
        return Err(KkrScfError::NonFiniteState(
            "non-finite output in fcc off-linear ASA evaluation".into(),
        ));
    }

    Ok(FccOffLinearAsaResult {
        r1_bohr,
        potential_shift_ha,
        potential_shift_ry,
        energy_ha,
        energy_ry,
        q_old_neutrality_err,
        q_new_neutrality_err,
    })
}
