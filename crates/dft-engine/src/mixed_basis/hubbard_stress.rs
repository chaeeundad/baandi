//! PW+AO DFT+U frozen-Miller analytic stress wiring and qualification gate (#200 §§2, 3.2, 3.3, 4).
//!
//! Public `api::solve(..., stress=true)`, `dft_engine::stress::frozen_stress`, and
//! `baandi relax` admit ONLY the qualified nonmagnetic norm-conserving Fermi-Dirac
//! `symmetry=off` `lda-pw`/`pbe` `Verification::FixedPoint` PW+AO active-`U`
//! (`Atomic` / `OrthoAtomic`) scope (`PulayAssessmentMode::Off`). `Functional::LdaPz`,
//! `PulayAssessmentMode::CutoffScan`, pure-PW active-`U` derivatives (pending `#78/#208`),
//! collinear spin, USPP/PAW, `symmetry != off`, and `Verification::Off` remain strictly
//! fail-closed.

use crate::{
    ElectronicState, ForceState, ScfError,
    forces::{DerivativeBlock, DerivativeEntry},
    refscf::hubbard::HubbardModel,
    stress::StressResult,
};
use dft_basis::PlaneWaveBasis;
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{
    data::Complex64,
    hubbard::{
        self as phys_hubbard, AoChannel, HubbardOperator, Occupations as HubbardOccupations,
        PlaneWaveProjectors, ProjectorKind, Site as HubbardSite, projectors as hubbard_projectors,
    },
    mixed_basis_hubbard::{
        SpinChannelOrbitals, hubbard_projector_stress_at_k,
        hubbard_projector_stress_at_k_distributed,
    },
};

/// Result of the staged Stage-4b PW+AO DFT+U frozen-Miller stress qualification path.
///
/// **NOT FOR PRODUCTION USE**: exposed strictly for Stage 4b qualification and
/// finite-difference verification while public `stress`, `frozen_stress`, and
/// `vc-relax` remain fail-closed for active `U`.
#[derive(Debug)]
pub struct StagedHubbardStressResult {
    /// Complete frozen-Miller stress result (includes `"pulay"` with single-pass
    /// `V_U |psi>` residual and `"hubbard"` projector strain term when active).
    pub stress: StressResult,
    /// Maximum occupied-band gauge residual `max_{k, n: f_n > 0} ||chi^dag r_n^comp||_2`
    /// (#200 §3.3). Driven to SCF eigen-residual tolerance by including `V_U |psi>`
    /// in the Pulay complement residual.
    pub gauge_max_chi_dag_r_comp_norm: f64,
    /// Symmetrized Hubbard projector strain stress tensor (Term A = A1 + A2), Ha/Bohr^3.
    pub hubbard_projector_stress: [[f64; 3]; 3],
    /// Whether an active Hubbard model (`U_eff != 0`) was evaluated.
    pub hubbard_active: bool,
}

/// Returns true when the state carries an active Hubbard model (`U_eff != 0`),
/// checking both `state.options.hubbard` and delivered `ElectronicState::Reference`
/// Hubbard metadata for defense-in-depth.
pub(crate) fn is_active_hubbard_state(state: &ForceState<'_>) -> bool {
    let opts_active = state
        .options
        .hubbard
        .as_deref()
        .is_some_and(HubbardModel::active);
    let delivered_active = matches!(
        &state.electronic,
        ElectronicState::Reference(r) if r.hubbard.as_ref().is_some_and(|h| h.active)
    );
    opts_active || delivered_active
}

/// Explicit direct-call active-U rejection guard for unqualified `mixed_basis::stress`
/// calls (preserving `#218` fail-closed coverage for any state outside the Lane B
/// verified nonmagnetic NC FD `symmetry=off` PW+AO scope).
pub(crate) fn reject_active_hubbard_public_stress(state: &ForceState<'_>) -> Result<(), ScfError> {
    if !is_active_hubbard_state(state) {
        return Ok(());
    }
    let mut ledger = crate::forces::derivative_ledger_with_hubbard(true);
    for entry in &mut ledger {
        entry.stress_available = entry.term_id != "solvation"
            && entry.term_id != "embedding"
            && entry.term_id != "chemical_potential"
            && entry.term_id != "hubbard";
    }
    let missing: Vec<_> = ledger
        .iter()
        .filter(|e| e.active && !e.stress_available)
        .map(|e| e.term_id)
        .collect();
    debug_assert!(!missing.is_empty(), "hubbard stress must remain gated");
    Err(ScfError::Numerical(format!(
        "observables.stress: incomplete derivative coverage: {}",
        missing.join(", ")
    )))
}

/// Strict fail-closed qualification gate for public PW+AO active-`U` forces and
/// frozen-Miller stress (Lane C3 / #200).
///
/// Admits ONLY the Lane-B-verified scope:
/// - `mixed_basis.is_some()` (pure-PW remains gated pending `#78/#208`),
/// - `options.functional` is `Functional::LdaPw` or `Functional::Pbe` (`Functional::LdaPz` rejected),
/// - norm-conserving pseudopotentials only (USPP/PAW rejected),
/// - nonmagnetic unpolarized `ElectronicState::Reference` with `Policy::FermiDirac`
///   (collinear spin, grand-canonical, charged FD, and legacy fixed states rejected),
/// - `symmetry.is_empty()` (`symmetry.mode = "off"`),
/// - no `solvation`, `embedding`, `starting_magnetization`, or `used_radial_cache`,
/// - `options.standard.is_some()` and `options.verification == Verification::FixedPoint`,
/// - BOTH `r.converged && r.verification.passed()` AND `r.hubbard.verification.passed()`,
/// - `options.hubbard` present, active, valid, and `Atomic` or `OrthoAtomic`.
pub(crate) fn validate_qualified_pwao_hubbard_derivatives(
    state: &ForceState<'_>,
) -> Result<(), ScfError> {
    let Some(mb_cfg) = state.options.mixed_basis.as_deref() else {
        return reject_active_hubbard_public_stress(state);
    };
    mb_cfg
        .validate(state.options.cutoff_hartree)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis + hubbard: {e}")))?;

    let Some(hub) = state.options.hubbard.as_deref() else {
        // Defense-in-depth: delivered state has active Hubbard while options.hubbard was stripped.
        return reject_active_hubbard_public_stress(state);
    };
    if !hub.active() {
        return reject_active_hubbard_public_stress(state);
    }
    hub.validate(state.potentials)?;
    if !matches!(
        state.options.functional,
        crate::Functional::LdaPw | crate::Functional::Pbe
    ) {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives support lda-pw and pbe only (lda-pz rejected)",
        ));
    }
    if !matches!(
        hub.projector,
        ProjectorKind::Atomic | ProjectorKind::OrthoAtomic
    ) {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives support Atomic and OrthoAtomic projectors only",
        ));
    }
    if crate::refscf::uspp::active(state.potentials)? {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives support norm-conserving pseudopotentials only (USPP/PAW rejected)",
        ));
    }
    if !state.symmetry.is_empty() || state.options.crystal_density_group {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require symmetry.mode = \"off\"",
        ));
    }
    if state.options.solvation.is_some()
        || state.options.embedding.is_some()
        || state.options.starting_magnetization.is_some()
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives do not support solvation, embedding, or starting_magnetization",
        ));
    }
    if state.options.standard.is_none()
        || state.options.verification != crate::Verification::FixedPoint
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require standard profile with Verification::FixedPoint",
        ));
    }
    let ElectronicState::Reference(r) = &state.electronic else {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require a verified Reference FermiDirac electronic state",
        ));
    };
    if r.density.len() != 1 || r.blocks.len() != 1 {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives support nonmagnetic unpolarized states only (collinear spin rejected)",
        ));
    }
    if !matches!(
        r.policy,
        crate::refscf::electronic::Policy::FermiDirac { .. }
    ) {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives support unpolarized FermiDirac occupations only",
        ));
    }
    if r.mixed_basis
        .as_deref()
        .is_some_and(|m| m.used_radial_cache)
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require direct-quadrature SCF (radial cache unsupported)",
        ));
    }
    if !r.converged || !r.verification.as_ref().is_some_and(|v| v.passed()) {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require a converged SCF state with passed FixedPoint verification",
        ));
    }
    let Some(h_del) = r.hubbard.as_ref() else {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require delivered Hubbard state",
        ));
    };
    if !h_del.active || !h_del.verification.as_ref().is_some_and(|v| v.passed()) {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard derivatives require passed Hubbard fixed-point verification",
        ));
    }
    Ok(())
}

/// Ledger entry appended for qualified PW+AO DFT+U analytic derivatives (Lane C3 / #200).
pub(crate) fn qualified_hubbard_ledger_entry(energy_ha: Option<f64>) -> DerivativeEntry {
    DerivativeEntry {
        active: true,
        energy_ha,
        included_in: "E",
        dependencies: Vec::new(),
        term_id: "hubbard",
        owner: "physics::mixed_basis_hubbard",
        force_available: true,
        stress_available: true,
        reason: "qualified nonmagnetic NC PW+AO DFT+U analytic projector force, Pulay V_U residual, and frozen-Miller strain derivative (#200)",
    }
}

/// Ledger entry appended ONLY on the explicit staged Stage-4b qualification path.
pub(crate) fn staged_hubbard_ledger_entry() -> DerivativeEntry {
    qualified_hubbard_ledger_entry(None)
}

/// Precomputed per-run Hubbard state for staged PW+AO frozen-Miller stress evaluation.
pub(crate) struct HubbardStressContext<'a> {
    projector: ProjectorKind,
    channels: Vec<AoChannel<'a>>,
    hubbard_columns: Vec<usize>,
    v: HubbardOccupations,
    ops_per_k: Vec<HubbardOperator<PlaneWaveProjectors>>,
}

impl<'a> HubbardStressContext<'a> {
    /// Build Hubbard channels, validate against delivered state, reconstruct `n_out`
    /// and `V^{Is} = U_eff (I/2 - n_out^{Is})`, and prepare per-k `V_U` augmentation
    /// operators for the single-pass Pulay residual (#200 §3.3).
    pub(crate) fn build(
        state: &'a ForceState<'a>,
        blocks: &[DerivativeBlock<'_>],
        bases_aug: &[PlaneWaveBasis],
    ) -> Result<Self, ScfError> {
        let hub_err = |e: phys_hubbard::HubbardError| ScfError::Numerical(e.to_string());
        let model = state
            .options
            .hubbard
            .as_deref()
            .filter(|m| m.active())
            .ok_or(ScfError::InvalidInput(
                "mixed_basis hubbard stress: active HubbardModel missing from ScfOptions",
            ))?
            .clone();
        model.validate(state.potentials)?;

        if !state.symmetry.is_empty() {
            return Err(ScfError::InvalidInput(
                "mixed_basis + hubbard requires symmetry.mode = \"off\" (DFTU-1)",
            ));
        }

        if let ElectronicState::Reference(r) = &state.electronic
            && let Some(delivered) = r.hubbard.as_ref()
            && (!delivered.active || delivered.model != model)
        {
            return Err(ScfError::InvalidInput(
                "mixed_basis hubbard stress: delivered HubbardDelivery does not match ScfOptions::hubbard",
            ));
        }

        let pp_of = |label: &str| {
            state
                .potentials
                .iter()
                .find(|p| p.label == label)
                .map(|p| p.potential)
                .ok_or(ScfError::InvalidInput(
                    "hubbard: atom species without potential",
                ))
        };

        let mut channels = Vec::new();
        let mut hubbard_columns = Vec::new();
        let mut sites = Vec::new();
        let mut column = 0usize;
        for (a, atom) in state.atoms.iter().enumerate() {
            let pp = pp_of(&atom.species)?;
            let wfcs = pp.atomic_wavefunctions().unwrap_or(&[]);
            for (c, w) in wfcs.iter().enumerate() {
                if w.l > phys_hubbard::MAX_L {
                    continue;
                }
                // Match MixedBasisHubbard::new position convention identically (no wrapping).
                channels.push(AoChannel {
                    atom: a,
                    position_cartesian_bohr: state
                        .cell
                        .fractional_to_cartesian_bohr(atom.fractional_position),
                    potential: pp,
                    channel: c,
                    l: w.l,
                });
                if let Some(shell) = model
                    .shells
                    .iter()
                    .find(|s| s.species == atom.species && s.channel == c)
                {
                    hubbard_columns.extend(column..column + 2 * w.l + 1);
                    sites.push(HubbardSite {
                        atom: a,
                        l: w.l,
                        u_eff_ha: shell.u_eff_ha(),
                    });
                }
                column += 2 * w.l + 1;
            }
        }
        if sites.is_empty() {
            return Err(ScfError::InvalidInput(
                "hubbard: no atom carries a [[hubbard.site]] shell",
            ));
        }

        let site_dims: Vec<usize> = sites.iter().map(HubbardSite::dim).collect();
        let volume = state.cell.volume_bohr3();
        let rule = state.options.radial_even_rule;

        let mut n_out = HubbardOccupations::for_sites(1, &sites).map_err(hub_err)?;
        let mut proj_cols_per_k = Vec::with_capacity(bases_aug.len());

        for (ik, (&(point, psi_aug, occupations), basis_aug)) in
            blocks.iter().zip(bases_aug).enumerate()
        {
            let ao = hubbard_projectors::atomic_orbital_columns(basis_aug, volume, &channels, rule)
                .map_err(hub_err)?;
            let cols =
                hubbard_projectors::hubbard_columns(&ao, &hubbard_columns, model.projector, ik)
                    .map_err(hub_err)?;
            if model.projector == ProjectorKind::OrthoAtomic && cols.orthonormality_defect > 1e-12 {
                return Err(ScfError::Numerical(format!(
                    "hubbard: ortho-atomic orthonormality defect {:e} > 1e-12 at k index {ik}",
                    cols.orthonormality_defect
                )));
            }
            let n_hub = cols.columns.cols();
            let mut p_col = vec![Complex64::default(); n_hub];
            for (b, &occ_b) in occupations.iter().enumerate() {
                if occ_b == 0.0 {
                    continue;
                }
                let psi_col = psi_aug.column(b);
                for (j, slot) in p_col.iter_mut().enumerate() {
                    let mut sum = Complex64::default();
                    for (a, u) in cols.columns.column(j).iter().zip(psi_col) {
                        sum += a.conj() * u;
                    }
                    *slot = sum;
                }
                n_out.add_band(0, &p_col, point.weight * occ_b * 0.5);
            }
            proj_cols_per_k.push(cols.columns);
        }
        n_out.hermitize();

        if let ElectronicState::Reference(r) = &state.electronic
            && let Some(delivered) = r.hubbard.as_ref()
        {
            let diff = n_out
                .max_abs_difference(&delivered.n_out)
                .map_err(hub_err)?;
            if !diff.is_finite() || diff > 1e-8 {
                return Err(ScfError::Numerical(format!(
                    "mixed_basis hubbard stress: reconstructed n_out differs from delivered HubbardDelivery.n_out by {diff:e} > 1e-8"
                )));
            }
        }

        let mut v = HubbardOccupations::for_sites(1, &sites).map_err(hub_err)?;
        phys_hubbard::potential(&n_out, &sites, &mut v).map_err(hub_err)?;

        let mut ops_per_k = Vec::with_capacity(proj_cols_per_k.len());
        for (cols, &(_, psi_aug, _)) in proj_cols_per_k.into_iter().zip(blocks) {
            let cap = psi_aug.cols().max(1);
            let mut op = HubbardOperator::new(
                PlaneWaveProjectors::new(cols).map_err(hub_err)?,
                &site_dims,
                cap,
            )
            .map_err(hub_err)?;
            op.set_coupling(&v, 0).map_err(hub_err)?;
            ops_per_k.push(op);
        }

        Ok(Self {
            projector: model.projector,
            channels,
            hubbard_columns,
            v,
            ops_per_k,
        })
    }

    /// Apply $\hat{V}_U(\mathbf{k}) |\psi\rangle$ in $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$
    /// for a block of lifted orbitals `psi` (`n_aug x nb`).
    pub(crate) fn apply_v_u_aug(
        &mut self,
        ik: usize,
        psi: &ComplexMatrix,
    ) -> Result<ComplexMatrix, ScfError> {
        let hub_err = |e: phys_hubbard::HubbardError| ScfError::Numerical(e.to_string());
        let mut out = ComplexMatrix::zeros(psi.rows(), psi.cols())
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
        if psi.cols() == 0 {
            return Ok(out);
        }
        let op = &mut self.ops_per_k[ik];
        op.ensure_capacity(psi.cols()).map_err(hub_err)?;
        op.apply_into(psi, &mut out).map_err(hub_err)?;
        Ok(out)
    }

    /// Evaluate the serial frozen-Miller Hubbard projector strain stress tensor
    /// (Term A = A1 + A2, $\sigma = +\frac{1}{\Omega}\partial E_U / \partial \varepsilon$,
    /// Ha/Bohr$^3$) at k-point `ik`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn projector_strain_stress_at_k(
        &self,
        ik: usize,
        basis_aug: &PlaneWaveBasis,
        volume: f64,
        psi_aug: &ComplexMatrix,
        occupations: &[f64],
        weight_k: f64,
        rule: crate::RadialEvenRule,
    ) -> Result<[[f64; 3]; 3], ScfError> {
        // Unpolarized occupations are in [0, 2]; dft_physics::mixed_basis_hubbard expects
        // per-spin occupations f_{nks} without weight_k and without multiplicity (v.multiplicity() == 2).
        let per_spin_occ: Vec<f64> = occupations.iter().map(|&f| f * 0.5).collect();
        let spin_channels = [SpinChannelOrbitals {
            spin: 0,
            orbitals: psi_aug,
            per_spin_occupations: &per_spin_occ,
        }];
        hubbard_projector_stress_at_k(
            basis_aug,
            volume,
            &self.channels,
            &self.hubbard_columns,
            self.projector,
            rule,
            &self.v,
            &spin_channels,
            weight_k,
            ik,
        )
        .map_err(|e| ScfError::Numerical(e.to_string()))
    }

    /// Evaluate the MPI-distributed frozen-Miller Hubbard projector strain stress tensor
    /// (Term A = A1 + A2, $\sigma = +\frac{1}{\Omega}\partial E_U / \partial \varepsilon$,
    /// Ha/Bohr$^3$) at k-point `ik`, returning the globally reduced tensor on every rank.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn projector_strain_stress_at_k_distributed<K: Collective>(
        &self,
        comm: &K,
        ik: usize,
        basis_aug: &PlaneWaveBasis,
        aug_range: std::ops::Range<usize>,
        volume: f64,
        psi_aug: &ComplexMatrix,
        occupations: &[f64],
        weight_k: f64,
        rule: crate::RadialEvenRule,
    ) -> Result<[[f64; 3]; 3], ScfError> {
        let per_spin_occ: Vec<f64> = occupations.iter().map(|&f| f * 0.5).collect();
        let spin_channels = [SpinChannelOrbitals {
            spin: 0,
            orbitals: psi_aug,
            per_spin_occupations: &per_spin_occ,
        }];
        hubbard_projector_stress_at_k_distributed(
            comm,
            basis_aug,
            aug_range,
            volume,
            &self.channels,
            &self.hubbard_columns,
            self.projector,
            rule,
            &self.v,
            &spin_channels,
            weight_k,
            ik,
        )
        .map_err(|e| ScfError::Numerical(e.to_string()))
    }
}
