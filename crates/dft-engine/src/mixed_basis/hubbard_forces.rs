//! PW+AO DFT+U analytic force wiring and qualification diagnostics (#200 §§3.3, 4, 5).
//!
//! # Scope & Gate Policy
//!
//! This module implements the PW+AO active-`U` analytic force evaluator —
//! combining Hellmann–Feynman KS terms, exact PW+AO Pulay residual injection
//! with $\hat{V}_U|\psi\rangle$ (preserving $\chi^\dagger r^{\mathrm{comp}} = 0$
//! and skew-Hermitian gauge invariance), and the atomic / Löwdin Hubbard
//! projector derivative forces — exposed both through the qualified public
//! `dft_engine::forces` / `api::solve` gate (nonmagnetic norm-conserving
//! Fermi-Dirac `symmetry=off` `lda-pw`/`pbe` `Verification::FixedPoint` PW+AO
//! active-`U`) and through the diagnostic qualification API
//! ([`staged_hubbard_forces_for_qualification`]).
//!
//! Every configuration outside that qualified slice — including `Functional::LdaPz`,
//! pure-PW active-`U` derivatives (pending `#78/#208`), collinear spin, USPP/PAW,
//! `symmetry != off`, and `Verification::Off` — remains **fail-closed**.

use super::{
    DistFieldState, PreparedAtoms, agree_local_result, basis_at_cutoff,
    build_species_and_positions, grouped_species_and_map, mb_err, unpermute_forces,
};
use crate::{
    ElectronicState, ForceState, ScfError,
    refscf::hubbard::{HubbardDelivery, HubbardModel},
};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::kpoints::KPoint;
use dft_mpi::Collective;
use dft_numerics::{
    linalg::{ComplexMatrix, MatrixOp, gemm},
    pool::WorkerPool,
};
use dft_physics::{
    data::{Array3, Complex64, Fft3d, FftPlan3d},
    density,
    ewald::{self, EwaldOptions},
    forces as force_terms,
    hamiltonian::{Hamiltonian, NonlocalOperator, ionic_local},
    hartree,
    hubbard::{
        self as phys_hubbard, AoChannel, Occupations as HubbardOccupations, ProjectorKind,
        Site as HubbardSite, projectors as hubbard_projectors,
    },
    mixed_basis::{
        MixedBasisSpace, PulayGaugeDiagnostic, chi_projection_from_owned_comp_residual_distributed,
        pulay_forces_from_owned_comp_residual_distributed,
        pulay_gauge_diagnostic_from_chi_projection,
    },
    mixed_basis_distributed::{nonlocal_and_pulay_forces_at_k_distributed, owned_aug_rows_range},
    mixed_basis_hubbard::{
        SpinChannelOrbitals, hubbard_projector_forces_at_k,
        hubbard_projector_forces_at_k_distributed,
    },
};
use std::time::{Duration, Instant};

/// Options for [`staged_hubbard_forces_for_qualification_with_options`].
///
/// Defaults enable both the $\hat{V}_U|\psi\rangle$ Pulay residual injection
/// and the skew-Hermitian gauge-invariance diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedHubbardForceOptions {
    /// Include the $\hat{V}_U|\psi\rangle$ Hubbard–Pulay residual contribution in
    /// the total force (`true` for exact variational forces; `false` is strictly
    /// for diagnostic ablation tests proving the Pulay term is required for FD
    /// agreement).
    pub include_hubbard_pulay: bool,
    /// Evaluate the per-k and aggregate skew-Hermitian gauge diagnostics
    /// ($\chi^\dagger r^{\mathrm{comp}}$ and $\|y u_{\mathrm{AO}}^\dagger - u_{\mathrm{AO}} y^\dagger\|_F$)
    /// for both the full residual $(\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon)\psi^{\mathrm{comp}}$
    /// and the KS-only residual $(\hat{H}_{\mathrm{KS}} - \varepsilon)\psi^{\mathrm{comp}}$.
    pub evaluate_gauge_diagnostic: bool,
}

impl Default for StagedHubbardForceOptions {
    fn default() -> Self {
        Self {
            include_hubbard_pulay: true,
            evaluate_gauge_diagnostic: true,
        }
    }
}

/// Per-$\mathbf{k}$ skew-Hermitian gauge diagnostic comparing the full
/// $(\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon)\psi^{\mathrm{comp}}$ residual
/// against the KS-only $(\hat{H}_{\mathrm{KS}} - \varepsilon)\psi^{\mathrm{comp}}$ residual.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StagedHubbardKGaugeDiagnostic {
    pub k_fractional: [f64; 3],
    pub total_residual: PulayGaugeDiagnostic,
    pub ks_only_residual: PulayGaugeDiagnostic,
}

/// Aggregate skew-Hermitian gauge-invariance summary across all $\mathbf{k}$-points.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StagedHubbardGaugeSummary {
    pub per_k: Vec<StagedHubbardKGaugeDiagnostic>,
    pub total_residual: PulayGaugeDiagnostic,
    pub ks_only_residual: PulayGaugeDiagnostic,
}

impl StagedHubbardGaugeSummary {
    fn push_k(
        &mut self,
        k_fractional: [f64; 3],
        total: PulayGaugeDiagnostic,
        ks_only: PulayGaugeDiagnostic,
    ) {
        self.total_residual.max_chi_dag_r_norm = self
            .total_residual
            .max_chi_dag_r_norm
            .max(total.max_chi_dag_r_norm);
        self.total_residual.max_skew_gauge_leakage = self
            .total_residual
            .max_skew_gauge_leakage
            .max(total.max_skew_gauge_leakage);
        self.total_residual.weighted_skew_gauge_leakage += total.weighted_skew_gauge_leakage;

        self.ks_only_residual.max_chi_dag_r_norm = self
            .ks_only_residual
            .max_chi_dag_r_norm
            .max(ks_only.max_chi_dag_r_norm);
        self.ks_only_residual.max_skew_gauge_leakage = self
            .ks_only_residual
            .max_skew_gauge_leakage
            .max(ks_only.max_skew_gauge_leakage);
        self.ks_only_residual.weighted_skew_gauge_leakage += ks_only.weighted_skew_gauge_leakage;

        self.per_k.push(StagedHubbardKGaugeDiagnostic {
            k_fractional,
            total_residual: total,
            ks_only_residual: ks_only,
        });
    }
}

/// Explicit staged qualification output for PW+AO DFT+U analytic forces (Ha/Bohr).
///
/// Returned only by [`staged_hubbard_forces_for_qualification`] and
/// [`staged_hubbard_forces_for_qualification_with_options`].
#[derive(Clone, Debug)]
pub struct StagedHubbardForceResult {
    /// Total atomic forces `ewald + local + nonlocal + core + pulay + hubbard_projector` (Ha/Bohr).
    pub values: Vec<[f64; 3]>,
    pub ewald: Vec<[f64; 3]>,
    pub local: Vec<[f64; 3]>,
    pub nonlocal: Vec<[f64; 3]>,
    pub core: Vec<[f64; 3]>,
    /// KS-only Pulay force from $(\hat{H}_{\mathrm{KS}} - \varepsilon)\psi^{\mathrm{comp}}$.
    pub pulay_ks: Vec<[f64; 3]>,
    /// Hubbard–Pulay residual force from $(\hat{V}_U \psi)^{\mathrm{comp}}$.
    pub pulay_hubbard: Vec<[f64; 3]>,
    /// Combined Pulay force (`pulay_ks + pulay_hubbard` when `include_hubbard_pulay` is `true`).
    pub pulay: Vec<[f64; 3]>,
    /// Hubbard projector derivative force (direct atomic + Löwdin overlap response, Term A).
    pub hubbard_projector: Vec<[f64; 3]>,
    /// Combined Hubbard force (`hubbard_projector + pulay_hubbard` when `include_hubbard_pulay` is `true`).
    pub hubbard_total: Vec<[f64; 3]>,
    pub net_force: [f64; 3],
    pub maximum_absolute_component: f64,
    pub hubbard_active: bool,
    pub include_hubbard_pulay: bool,
    pub gauge: StagedHubbardGaugeSummary,
    pub min_overlap_eigenvalue: Vec<f64>,
    pub band_passes: usize,
    pub elapsed: Duration,
}

/// Explicitly-named staged qualification entry point for PW+AO active-`U` analytic forces.
///
/// **NOT a production API**: public `refscf::api::solve(..., forces = true)` and
/// direct `dft_engine::forces(&ForceState)` remain fail-closed pending `#78/#208`
/// pure-PW DFT+U derivative qualification and Stage 4a approval.
pub fn staged_hubbard_forces_for_qualification(
    state: &ForceState<'_>,
) -> Result<StagedHubbardForceResult, ScfError> {
    staged_hubbard_forces_for_qualification_with_options(
        state,
        StagedHubbardForceOptions::default(),
    )
}

/// Configurable variant of [`staged_hubbard_forces_for_qualification`] supporting
/// explicit diagnostic ablation (e.g., `include_hubbard_pulay = false` to verify
/// that removing $\hat{V}_U|\psi\rangle$ from the Pulay residual breaks central FD).
pub fn staged_hubbard_forces_for_qualification_with_options(
    state: &ForceState<'_>,
    opts: StagedHubbardForceOptions,
) -> Result<StagedHubbardForceResult, ScfError> {
    let start = Instant::now();
    let hub_opt = state.options.hubbard.as_deref();
    let is_active = hub_opt.is_some_and(HubbardModel::active);

    // Inactive-U (U_eff == 0 or no [hubbard]): take the exact baseline mixed_basis::forces path.
    if !is_active {
        let base = super::forces(state)?;
        let natoms = base.values.len();
        let pulay = base.pulay.unwrap_or_else(|| vec![[0.0; 3]; natoms]);
        return Ok(StagedHubbardForceResult {
            values: base.values,
            ewald: base.ewald,
            local: base.local,
            nonlocal: base.nonlocal,
            core: base.core,
            pulay_ks: pulay.clone(),
            pulay_hubbard: vec![[0.0; 3]; natoms],
            pulay,
            hubbard_projector: vec![[0.0; 3]; natoms],
            hubbard_total: vec![[0.0; 3]; natoms],
            net_force: base.net_force,
            maximum_absolute_component: base.maximum_absolute_component,
            hubbard_active: false,
            include_hubbard_pulay: opts.include_hubbard_pulay,
            gauge: StagedHubbardGaugeSummary::default(),
            min_overlap_eigenvalue: Vec::new(),
            band_passes: base.band_passes,
            elapsed: start.elapsed(),
        });
    }

    let hub_model = hub_opt.expect("checked active");
    let _validated = crate::forces::validate(state)?;
    hub_model.validate(state.potentials)?;
    if !state.symmetry.is_empty() {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard forces require symmetry.mode = \"off\" (DFTU-1)",
        ));
    }

    let mb_cfg = state
        .options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis configuration missing"))?;
    mb_cfg
        .validate(state.options.cutoff_hartree)
        .map_err(mb_err)?;

    type ForceStateParts<'a> = (
        &'a Array3<f64>,
        Vec<&'a [f64]>,
        Vec<(KPoint, &'a ComplexMatrix, &'a [f64])>,
        Option<&'a [ComplexMatrix]>,
        Option<&'a HubbardDelivery>,
    );
    let active_comm = crate::parallel::SharedComm::active();
    let local_state = (|| -> Result<ForceStateParts<'_>, ScfError> {
        let parts: ForceStateParts<'_> = match &state.electronic {
            ElectronicState::Fixed(r) => {
                if r.mixed_basis
                    .as_deref()
                    .is_some_and(|m| m.used_radial_cache)
                {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis forces require direct-quadrature SCF; energy-only radial-table states cannot be reused for derivatives",
                    ));
                }
                (
                    &r.density,
                    r.k_points
                        .iter()
                        .map(|k| k.solution.eigenvalues.as_slice())
                        .collect(),
                    r.k_points
                        .iter()
                        .map(|k| (k.point, &k.solution.eigenvectors, r.occupations.as_slice()))
                        .collect(),
                    r.mixed_basis
                        .as_deref()
                        .map(|m| m.orbitals_mixed.unpolarized())
                        .transpose()?,
                    None,
                )
            }
            ElectronicState::Reference(r) => {
                if r.density.len() != 1 || r.blocks.len() != 1 {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis hubbard forces require unpolarized electronic state",
                    ));
                }
                if r.mixed_basis
                    .as_deref()
                    .is_some_and(|m| m.used_radial_cache)
                {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis forces require direct-quadrature SCF; energy-only radial-table states cannot be reused for derivatives",
                    ));
                }
                (
                    &r.density[0],
                    r.blocks[0]
                        .iter()
                        .map(|b| b.eigenvalues_ha.as_slice())
                        .collect(),
                    r.blocks[0]
                        .iter()
                        .map(|b| (b.point, &b.orbitals, b.occupations.as_slice()))
                        .collect(),
                    r.mixed_basis
                        .as_deref()
                        .map(|m| m.orbitals_mixed.unpolarized())
                        .transpose()?,
                    r.hubbard.as_ref(),
                )
            }
            ElectronicState::Collinear(_) | ElectronicState::FiniteTemperature(_) => {
                return Err(ScfError::InvalidInput(
                    "mixed_basis hubbard forces support Fixed and Reference FermiDirac states only",
                ));
            }
        };
        if parts.3.is_some_and(|blocks| blocks.len() != parts.1.len()) {
            return Err(ScfError::InvalidInput(
                "mixed_basis forces: native orbital k-point count does not match delivered state",
            ));
        }
        if matches!(&state.electronic, ElectronicState::Reference(_)) && parts.4.is_none() {
            return Err(ScfError::InvalidInput(
                "mixed_basis hubbard forces: Reference state missing delivered HubbardDelivery for active [hubbard]",
            ));
        }
        if let Some(delivery) = parts.4
            && (!delivery.active || delivery.model != *hub_model)
        {
            return Err(ScfError::InvalidInput(
                "mixed_basis hubbard forces: delivered Hubbard state does not match options.hubbard",
            ));
        }
        Ok(parts)
    })();
    let (density, k_evals, blocks, stored_mixed, delivered_hubbard) =
        if let Some(comm) = active_comm.as_ref() {
            agree_local_result(comm, local_state, "mixed_basis hubbard force state")?
        } else {
            local_state?
        };

    let cell = state.cell;
    let volume = cell.volume_bohr3();
    let dims: [usize; 3] = density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("mixed_basis forces: invalid density shape"))?;

    let PreparedAtoms {
        positions,
        mb_species,
        ions,
        electrons,
    } = build_species_and_positions(cell, state.atoms, state.potentials)?;
    let grouped_data = grouped_species_and_map(state.atoms, &positions, state.potentials)?;
    let species = grouped_data.as_species();
    let natoms = state.atoms.len();

    let density_basis_aug =
        basis_at_cutoff(state.options, cell, [0.0; 3], 4.0 * mb_cfg.ecut_aug_ha)?;
    let dg = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims))?;

    let mut fft = FftPlan3d::new(dims)?;
    let mut reciprocal = Array3::zeros(dims);
    fft.to_reciprocal(&density.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
    let density_g = dg.gather(&reciprocal)?;

    // 1. Local ionic force.
    let local_grouped =
        force_terms::local_or_core(&density_basis_aug, volume, &species, &density_g, false)?;
    let local = unpermute_forces(&local_grouped, &grouped_data.grouped_to_atom, natoms);

    // 2. Effective local potential + NLCC core force.
    let (v_eff, core) = if let Some(comm) = active_comm.as_ref() {
        let (mut df, _) = DistFieldState::new_distributed_initial(
            comm,
            cell,
            dims,
            mb_cfg.ecut_aug_ha,
            state.options,
            &density_basis_aug,
            &dg,
            &species,
            electrons,
            false,
        )?;
        let n_planes = df.slice_planes(density)?;
        let f_eval = df.evaluate_fields(comm, cell, state.options, &n_planes, electrons)?;
        let v_eff_planes: Vec<f64> = df
            .ionic_planes
            .iter()
            .zip(&f_eval.vh_planes)
            .zip(&f_eval.vxc_planes)
            .map(|((&vi, &vh), &vx)| vi + vh + vx)
            .collect();
        let v_eff = df.fields.gather(comm, &v_eff_planes)?;
        let core = if df.core_planes.is_some() {
            let vxc_full = df.fields.gather(comm, &f_eval.vxc_planes)?;
            fft.to_reciprocal(&vxc_full.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
            let core_grouped = force_terms::local_or_core(
                &density_basis_aug,
                volume,
                &species,
                &dg.gather(&reciprocal)?,
                true,
            )?;
            unpermute_forces(&core_grouped, &grouped_data.grouped_to_atom, natoms)
        } else {
            vec![[0.0; 3]; natoms]
        };
        (v_eff, core)
    } else {
        let ionic_g_vec = ionic_local(&density_basis_aug, volume, &species)?;
        let mut ionic_real_c = Array3::zeros(dims);
        fft.to_real(&dg.scatter(&ionic_g_vec)?, &mut ionic_real_c)?;
        let ionic_real = ionic_real_c.mapv(|z| z.re);

        let core_density =
            density::core_density(&density_basis_aug, &dg, volume, &species, &mut fft)?;
        let h_grid = hartree::evaluate_compensated(density, cell, &mut fft)?;
        let mut xc_scratch = Array3::zeros(dims);
        let xc_grid = state.options.evaluate_xc(
            density,
            core_density.as_ref(),
            &mut xc_scratch,
            cell,
            &mut fft,
            state.density_floor,
        )?;

        let core = if core_density.is_some() {
            fft.to_reciprocal(
                &xc_grid.potential.mapv(|x| Complex64::new(x, 0.0)),
                &mut reciprocal,
            )?;
            let core_grouped = force_terms::local_or_core(
                &density_basis_aug,
                volume,
                &species,
                &dg.gather(&reciprocal)?,
                true,
            )?;
            unpermute_forces(&core_grouped, &grouped_data.grouped_to_atom, natoms)
        } else {
            vec![[0.0; 3]; natoms]
        };
        let mut v_eff = Array3::zeros(dims);
        for (((dst, &v_ion), &v_h), &v_xc) in v_eff
            .iter_mut()
            .zip(&ionic_real)
            .zip(&h_grid.potential)
            .zip(&xc_grid.potential)
        {
            *dst = v_ion + v_h.re + v_xc;
        }
        (v_eff, core)
    };

    // 3. Ewald ionic force.
    let ewald = ewald::forces(cell, &ions, EwaldOptions::default())?;

    // 4. Build Hubbard AO channels, column map, and site descriptors (exact match with MixedBasisHubbard::new).
    let hub_err = |e: phys_hubbard::HubbardError| ScfError::Numerical(e.to_string());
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
            channels.push(AoChannel {
                atom: a,
                position_cartesian_bohr: cell
                    .fractional_to_cartesian_bohr(atom.fractional_position),
                potential: pp,
                channel: c,
                l: w.l,
            });
            if let Some(shell) = hub_model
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
    let (site_offsets, n_hub) = phys_hubbard::site_offsets(&sites);

    // Pass 1 across k-points: construct mixed-basis spaces, Hubbard projectors on G_aug,
    // and accumulate the k-summed occupation matrix n_out so V(n_out) is exact across all k.
    let rule = state.options.radial_even_rule;
    struct PreparedK {
        basis_aug: PlaneWaveBasis,
        space: MixedBasisSpace,
        u_k: ComplexMatrix,
        psi_lifted: ComplexMatrix,
        phi_hub: ComplexMatrix,
        c_hub: ComplexMatrix,
    }
    let mut prepared_k = Vec::with_capacity(blocks.len());
    let mut min_overlap_eigenvalue = Vec::with_capacity(blocks.len());
    let mut n_out = HubbardOccupations::for_sites(1, &sites).map_err(hub_err)?;

    for (ik, &(point, psi_aug, occupations)) in blocks.iter().enumerate() {
        let basis_pw = basis_at_cutoff(
            state.options,
            cell,
            point.fractional,
            state.options.cutoff_hartree,
        )?;
        let basis_aug = basis_at_cutoff(state.options, cell, point.fractional, mb_cfg.ecut_aug_ha)?;
        let space = if let Some(comm) = active_comm.as_ref() {
            MixedBasisSpace::new_distributed(
                comm,
                cell,
                &basis_pw,
                &basis_aug,
                state.atoms,
                &mb_species,
                mb_cfg,
            )
            .map_err(mb_err)?
        } else {
            MixedBasisSpace::new(
                cell,
                &basis_pw,
                &basis_aug,
                state.atoms,
                &mb_species,
                mb_cfg,
            )
            .map_err(mb_err)?
        };

        let (u_k, psi_lifted) = if let Some(u) = stored_mixed.and_then(|s| s.get(ik)) {
            (u.clone(), psi_aug.clone())
        } else {
            let u = space.project_block(psi_aug).map_err(mb_err)?;
            let psi = space.lift_block(&u).map_err(mb_err)?;
            (u, psi)
        };

        let phi_ao =
            hubbard_projectors::atomic_orbital_columns(&basis_aug, volume, &channels, rule)
                .map_err(hub_err)?;
        let cols =
            hubbard_projectors::hubbard_columns(&phi_ao, &hubbard_columns, hub_model.projector, ik)
                .map_err(hub_err)?;
        if hub_model.projector == ProjectorKind::OrthoAtomic && cols.orthonormality_defect > 1e-12 {
            return Err(ScfError::Numerical(format!(
                "hubbard: ortho-atomic orthonormality defect {:e} > 1e-12 at k index {ik}",
                cols.orthonormality_defect
            )));
        }
        min_overlap_eigenvalue.push(cols.min_overlap_eigenvalue);

        // Compute c_hub = phi_hub^dag * psi_lifted (distributed over aug_range when MPI active).
        let c_hub = if let Some(comm) = active_comm.as_ref() {
            let aug_range =
                owned_aug_rows_range(basis_aug.vectors().len(), comm.rank(), comm.size());
            project_rows_distributed(comm, &cols.columns, &psi_lifted, aug_range)?
        } else {
            gemm(
                &cols.columns,
                MatrixOp::Adjoint,
                &psi_lifted,
                MatrixOp::Identity,
            )
            .map_err(|e| ScfError::Numerical(format!("hubbard c_hub gemm: {e}")))?
        };
        for (b, &occ_b) in occupations.iter().enumerate() {
            if occ_b == 0.0 {
                continue;
            }
            n_out.add_band(0, c_hub.column(b), point.weight * occ_b * 0.5);
        }

        prepared_k.push(PreparedK {
            basis_aug,
            space,
            u_k,
            psi_lifted,
            phi_hub: cols.columns,
            c_hub,
        });
    }
    let _ = n_out.hermitize();
    if let Some(delivery) = delivered_hubbard {
        let diff = n_out.max_abs_difference(&delivery.n_out).map_err(hub_err)?;
        if diff > 1e-8 {
            return Err(ScfError::Numerical(format!(
                "mixed_basis hubbard forces: recomputed occupation matrix differs from delivered HubbardDelivery by {diff:e} > 1e-8"
            )));
        }
    }

    let mut v_hub = HubbardOccupations::for_sites(1, &sites).map_err(hub_err)?;
    phys_hubbard::potential(&n_out, &sites, &mut v_hub).map_err(hub_err)?;

    // Pass 2 across k-points: nonlocal + KS Pulay + Hubbard Pulay + gauge diagnostic +
    // Hubbard projector derivative force.
    let threads = state.options.threads.max(1);
    let pool = WorkerPool::new(threads)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis forces worker pool: {e}")))?;
    let mut nonlocal = vec![[0.0; 3]; natoms];
    let mut pulay_ks = vec![[0.0; 3]; natoms];
    let mut pulay_hubbard = vec![[0.0; 3]; natoms];
    let mut hubbard_projector = vec![[0.0; 3]; natoms];
    let mut gauge = StagedHubbardGaugeSummary::default();
    let mut band_passes = 0usize;

    for (ik, (&(point, psi_aug, occupations), pk)) in blocks.iter().zip(&prepared_k).enumerate() {
        let grid_aug = FftGridSpec::new(&pk.basis_aug, &density_basis_aug, Some(dims))?;
        let u_k_ref = stored_mixed.and_then(|s| s.get(ik));
        let psi_matches_u = u_k_ref.is_some();
        let force_radial_rule = dft_upf::radial::RadialEvenRule::Simpson3_8;

        // Build owned NonlocalOperator and aug_range matching mixed_basis::forces.
        let (nl_aug, aug_range) = if let Some(comm) = active_comm.as_ref() {
            agree_local_result(
                comm,
                (|| -> Result<_, ScfError> {
                    let aug_range = owned_aug_rows_range(
                        pk.basis_aug.vectors().len(),
                        comm.rank(),
                        comm.size(),
                    );
                    let my_aug_rows: Vec<usize> = aug_range.clone().collect();
                    let nl_aug = NonlocalOperator::new_owned_rows_only_with_rule(
                        &pk.basis_aug,
                        volume,
                        &species,
                        force_radial_rule,
                        &my_aug_rows,
                    )?;
                    Ok((nl_aug, aug_range))
                })(),
                "mixed_basis hubbard forces owned nonlocal setup",
            )?
        } else {
            let n_aug = pk.basis_aug.vectors().len();
            let aug_range = 0..n_aug;
            let my_aug_rows: Vec<usize> = aug_range.clone().collect();
            let nl_aug = NonlocalOperator::new_owned_rows_only_with_rule(
                &pk.basis_aug,
                volume,
                &species,
                force_radial_rule,
                &my_aug_rows,
            )?;
            (nl_aug, aug_range)
        };

        let (nl_grouped, pulay_ks_k) = if let Some(comm) = active_comm.as_ref() {
            nonlocal_and_pulay_forces_at_k_distributed(
                comm,
                &pk.space,
                &pk.basis_aug,
                grid_aug.clone(),
                v_eff.clone(),
                &nl_aug,
                aug_range.clone(),
                psi_aug,
                u_k_ref,
                psi_matches_u,
                k_evals[ik],
                occupations,
                point.weight,
                mb_cfg.truncation_force_policy,
                threads,
                pool.clone(),
            )
            .map_err(mb_err)?
        } else {
            nonlocal_and_pulay_forces_at_k_distributed(
                &crate::refscf::metric::Serial,
                &pk.space,
                &pk.basis_aug,
                grid_aug.clone(),
                v_eff.clone(),
                &nl_aug,
                aug_range.clone(),
                psi_aug,
                u_k_ref,
                psi_matches_u,
                k_evals[ik],
                occupations,
                point.weight,
                mb_cfg.truncation_force_policy,
                threads,
                pool.clone(),
            )
            .map_err(mb_err)?
        };

        let nl_k = unpermute_forces(&nl_grouped, &grouped_data.grouped_to_atom, natoms);
        accumulate_forces(&mut nonlocal, &nl_k);
        accumulate_forces(&mut pulay_ks, &pulay_ks_k);

        // Hubbard potential action on owned complement rows: eta_U^comp = (V_U psi)^comp.
        let nb = pk.u_k.cols();
        let q_hub = apply_hubbard_coupling(&pk.c_hub, &v_hub, &sites, &site_offsets, n_hub)?;
        let mut comp_hit_ics = Vec::new();
        let mut comp_hit_aug = Vec::new();
        for (ic, &iaug) in pk.space.comp_to_aug().iter().enumerate() {
            if iaug >= aug_range.start && iaug < aug_range.end {
                comp_hit_ics.push(ic);
                comp_hit_aug.push(iaug);
            }
        }
        let eta_u_owned = if comp_hit_aug.is_empty() || n_hub == 0 || nb == 0 {
            ComplexMatrix::zeros(comp_hit_aug.len(), nb)
                .map_err(|e| ScfError::Numerical(format!("hubbard eta_u zeros: {e}")))?
        } else {
            let mut phi_hub_comp = ComplexMatrix::zeros(comp_hit_aug.len(), n_hub)
                .map_err(|e| ScfError::Numerical(format!("hubbard phi_hub_comp: {e}")))?;
            for col in 0..n_hub {
                let src = pk.phi_hub.column(col);
                let dst = phi_hub_comp.column_mut(col);
                for (r, &iaug) in comp_hit_aug.iter().enumerate() {
                    dst[r] = src[iaug];
                }
            }
            gemm(
                &phi_hub_comp,
                MatrixOp::Identity,
                &q_hub,
                MatrixOp::Identity,
            )
            .map_err(|e| ScfError::Numerical(format!("hubbard eta_u gemm: {e}")))?
        };

        let pulay_hub_k = if let Some(comm) = active_comm.as_ref() {
            pulay_forces_from_owned_comp_residual_distributed(
                comm,
                &pk.space,
                &comp_hit_ics,
                &pk.u_k,
                &eta_u_owned,
                occupations,
                point.weight,
                mb_cfg.truncation_force_policy,
            )
            .map_err(mb_err)?
        } else {
            pulay_forces_from_owned_comp_residual_distributed(
                &crate::refscf::metric::Serial,
                &pk.space,
                &comp_hit_ics,
                &pk.u_k,
                &eta_u_owned,
                occupations,
                point.weight,
                mb_cfg.truncation_force_policy,
            )
            .map_err(mb_err)?
        };
        accumulate_forces(&mut pulay_hubbard, &pulay_hub_k);

        // Skew-Hermitian gauge diagnostic (chi^dag r^comp = 0 check, no false converse).
        if opts.evaluate_gauge_diagnostic {
            let (gauge_tot, gauge_ks) = if let Some(comm) = active_comm.as_ref() {
                evaluate_k_gauge_diagnostic(
                    comm,
                    &pk.space,
                    &pk.basis_aug,
                    grid_aug,
                    v_eff.clone(),
                    &nl_aug,
                    aug_range.clone(),
                    &comp_hit_ics,
                    &comp_hit_aug,
                    &pk.u_k,
                    &pk.psi_lifted,
                    &eta_u_owned,
                    k_evals[ik],
                    occupations,
                    point.weight,
                    threads,
                    pool.clone(),
                )?
            } else {
                evaluate_k_gauge_diagnostic(
                    &crate::refscf::metric::Serial,
                    &pk.space,
                    &pk.basis_aug,
                    grid_aug,
                    v_eff.clone(),
                    &nl_aug,
                    aug_range.clone(),
                    &comp_hit_ics,
                    &comp_hit_aug,
                    &pk.u_k,
                    &pk.psi_lifted,
                    &eta_u_owned,
                    k_evals[ik],
                    occupations,
                    point.weight,
                    threads,
                    pool.clone(),
                )?
            };
            gauge.push_k(point.fractional, gauge_tot, gauge_ks);
        }

        // Term (A): Hubbard projector derivative force (atomic + Lowdin overlap response).
        // Unpolarized occupations have capacity 2 (sigma_s = 2); `SpinChannelOrbitals`
        // expects per-spin occupations f_{nks} without multiplicity or k-weight.
        let per_spin_occ: Vec<f64> = occupations.iter().map(|&f| 0.5 * f).collect();
        let spin_channels = [SpinChannelOrbitals {
            spin: 0,
            orbitals: &pk.psi_lifted,
            per_spin_occupations: &per_spin_occ,
        }];
        let hub_proj_k = if let Some(comm) = active_comm.as_ref() {
            hubbard_projector_forces_at_k_distributed(
                comm,
                &pk.basis_aug,
                aug_range,
                volume,
                &channels,
                &hubbard_columns,
                hub_model.projector,
                rule,
                &v_hub,
                &spin_channels,
                natoms,
                point.weight,
                ik,
            )
            .map_err(hub_err)?
        } else {
            hubbard_projector_forces_at_k(
                &pk.basis_aug,
                volume,
                &channels,
                &hubbard_columns,
                hub_model.projector,
                rule,
                &v_hub,
                &spin_channels,
                natoms,
                point.weight,
                ik,
            )
            .map_err(hub_err)?
        };
        accumulate_forces(&mut hubbard_projector, &hub_proj_k);
        band_passes += occupations.len();
    }

    let pulay: Vec<[f64; 3]> = (0..natoms)
        .map(|i| {
            std::array::from_fn(|a| {
                if opts.include_hubbard_pulay {
                    pulay_ks[i][a] + pulay_hubbard[i][a]
                } else {
                    pulay_ks[i][a]
                }
            })
        })
        .collect();
    let hubbard_total: Vec<[f64; 3]> = (0..natoms)
        .map(|i| {
            std::array::from_fn(|a| {
                if opts.include_hubbard_pulay {
                    hubbard_projector[i][a] + pulay_hubbard[i][a]
                } else {
                    hubbard_projector[i][a]
                }
            })
        })
        .collect();
    let values: Vec<[f64; 3]> = (0..natoms)
        .map(|i| {
            std::array::from_fn(|a| {
                ewald[i][a]
                    + local[i][a]
                    + nonlocal[i][a]
                    + core[i][a]
                    + pulay[i][a]
                    + hubbard_projector[i][a]
            })
        })
        .collect();
    if values.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    let net_force: [f64; 3] = std::array::from_fn(|a| values.iter().map(|f| f[a]).sum());
    if net_force.iter().any(|v| !v.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    let maximum_absolute_component = values.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);

    Ok(StagedHubbardForceResult {
        values,
        ewald,
        local,
        nonlocal,
        core,
        pulay_ks,
        pulay_hubbard,
        pulay,
        hubbard_projector,
        hubbard_total,
        net_force,
        maximum_absolute_component,
        hubbard_active: true,
        include_hubbard_pulay: opts.include_hubbard_pulay,
        gauge,
        min_overlap_eigenvalue,
        band_passes,
        elapsed: start.elapsed(),
    })
}

fn accumulate_forces(acc: &mut [[f64; 3]], add: &[[f64; 3]]) {
    for (dst, src) in acc.iter_mut().zip(add) {
        for a in 0..3 {
            dst[a] += src[a];
        }
    }
}

fn apply_hubbard_coupling(
    c_hub: &ComplexMatrix,
    v_hub: &HubbardOccupations,
    sites: &[HubbardSite],
    site_offsets: &[usize],
    n_hub: usize,
) -> Result<ComplexMatrix, ScfError> {
    let nb = c_hub.cols();
    let mut q_hub = ComplexMatrix::zeros(n_hub, nb)
        .map_err(|e| ScfError::Numerical(format!("hubbard q_hub alloc: {e}")))?;
    for (site_idx, (site, &off)) in sites.iter().zip(site_offsets).enumerate() {
        let d = site.dim();
        let v_blk = v_hub.block(0, site_idx);
        for b in 0..nb {
            let c_col = c_hub.column(b);
            let q_col = q_hub.column_mut(b);
            for m in 0..d {
                let mut sum = Complex64::default();
                for mp in 0..d {
                    sum += v_blk[m * d + mp] * c_col[off + mp];
                }
                q_col[off + m] = sum;
            }
        }
    }
    Ok(q_hub)
}

fn project_rows_distributed<K: Collective>(
    comm: &K,
    proj: &ComplexMatrix,
    psi: &ComplexMatrix,
    aug_range: std::ops::Range<usize>,
) -> Result<ComplexMatrix, ScfError> {
    let n_cols = proj.cols();
    let nb = psi.cols();
    let local_rows = aug_range.len();
    let local = agree_local_result(
        comm,
        (|| -> Result<ComplexMatrix, ScfError> {
            if local_rows == 0 || n_cols == 0 || nb == 0 {
                return ComplexMatrix::zeros(n_cols, nb)
                    .map_err(|e| ScfError::Numerical(format!("project_rows zeros: {e}")));
            }
            let mut p_sub = ComplexMatrix::zeros(local_rows, n_cols)
                .map_err(|e| ScfError::Numerical(format!("project_rows p_sub: {e}")))?;
            for c in 0..n_cols {
                p_sub
                    .column_mut(c)
                    .copy_from_slice(&proj.column(c)[aug_range.clone()]);
            }
            let mut x_sub = ComplexMatrix::zeros(local_rows, nb)
                .map_err(|e| ScfError::Numerical(format!("project_rows x_sub: {e}")))?;
            for b in 0..nb {
                x_sub
                    .column_mut(b)
                    .copy_from_slice(&psi.column(b)[aug_range.clone()]);
            }
            gemm(&p_sub, MatrixOp::Adjoint, &x_sub, MatrixOp::Identity)
                .map_err(|e| ScfError::Numerical(format!("project_rows gemm: {e}")))
        })(),
        "mixed_basis hubbard project_rows",
    )?;
    if comm.size() <= 1 {
        return Ok(local);
    }
    let send_f: Vec<f64> = local.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
    let mut recv_f = vec![0.0_f64; send_f.len()];
    comm.tree_sum_f64(&send_f, &mut recv_f)
        .map_err(|e| ScfError::Numerical(format!("project_rows tree_sum: {e}")))?;
    let data: Vec<Complex64> = recv_f
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex64::new(pair[0], pair[1]))
        .collect();
    ComplexMatrix::new(n_cols, nb, data)
        .map_err(|e| ScfError::Numerical(format!("project_rows recv mat: {e}")))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_k_gauge_diagnostic<K: Collective>(
    comm: &K,
    space: &MixedBasisSpace,
    basis_aug: &PlaneWaveBasis,
    grid_aug: FftGridSpec,
    v_eff: Array3<f64>,
    nl_aug_owned: &NonlocalOperator,
    aug_range: std::ops::Range<usize>,
    comp_hit_ics: &[usize],
    comp_hit_aug: &[usize],
    u_k: &ComplexMatrix,
    psi_lifted: &ComplexMatrix,
    eta_u_owned: &ComplexMatrix,
    eigenvalues: &[f64],
    occupations: &[f64],
    weight_k: f64,
    threads: usize,
    pool: std::sync::Arc<WorkerPool>,
) -> Result<(PulayGaugeDiagnostic, PulayGaugeDiagnostic), ScfError> {
    let nb = u_k.cols();
    if space.n_ao_kept() == 0 || space.comp_to_aug().is_empty() || nb == 0 {
        return Ok((
            PulayGaugeDiagnostic::default(),
            PulayGaugeDiagnostic::default(),
        ));
    }
    let active: Vec<usize> = occupations
        .iter()
        .enumerate()
        .filter_map(|(b, &f)| (f > 0.0).then_some(b))
        .collect();
    if active.is_empty() {
        return Ok((
            PulayGaugeDiagnostic::default(),
            PulayGaugeDiagnostic::default(),
        ));
    }

    // 1. chi^dag * eta_U^comp (MPI-reduced over owned comp_hits).
    let chi_dag_eta_u =
        chi_projection_from_owned_comp_residual_distributed(comm, space, comp_hit_ics, eta_u_owned)
            .map_err(mb_err)?;

    // 2. chi^dag * ((T + V_loc - eps) psi)^comp on active bands.
    let m = active.len();
    let mut psi_active = ComplexMatrix::zeros(psi_lifted.rows(), m)
        .map_err(|e| ScfError::Numerical(format!("gauge psi_active: {e}")))?;
    for (j, &b) in active.iter().enumerate() {
        psi_active
            .column_mut(j)
            .copy_from_slice(psi_lifted.column(b));
    }
    let empty_nl = NonlocalOperator::new(basis_aug, 1.0, &[])?;
    let ham_local = Hamiltonian::new_with_grid(basis_aug, grid_aug, v_eff, empty_nl)?
        .with_band_pool(threads, pool)?;
    let mut h_loc = ComplexMatrix::zeros(psi_lifted.rows(), m)
        .map_err(|e| ScfError::Numerical(format!("gauge h_loc: {e}")))?;
    ham_local
        .apply_local_block(&psi_active, &mut h_loc)
        .map_err(|e| ScfError::Numerical(format!("gauge apply_local_block: {e}")))?;

    let n_comp = space.comp_to_aug().len();
    let mut r_loc_comp = ComplexMatrix::zeros(n_comp, m)
        .map_err(|e| ScfError::Numerical(format!("gauge r_loc_comp: {e}")))?;
    for (j, &b) in active.iter().enumerate() {
        let eps = eigenvalues[b];
        let p_col = psi_active.column(j);
        let h_col = h_loc.column(j);
        let dst = r_loc_comp.column_mut(j);
        for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
            dst[ic] = h_col[iaug] - eps * p_col[iaug];
        }
    }
    let chi_dag_loc = gemm(
        space.chi(),
        MatrixOp::Adjoint,
        &r_loc_comp,
        MatrixOp::Identity,
    )
    .map_err(|e| ScfError::Numerical(format!("gauge chi_dag_loc: {e}")))?;

    // 3. chi^dag * (V_nl psi)^comp (MPI-reduced over owned comp_hits).
    let p = nl_aug_owned.projector_count();
    let chi_dag_nl = if p > 0 {
        let local_n_aug = aug_range.len();
        let (beta_opt, y_loc) = agree_local_result(
            comm,
            (|| -> Result<(Option<ComplexMatrix>, ComplexMatrix), ScfError> {
                if local_n_aug == 0 {
                    return Ok((
                        None,
                        ComplexMatrix::zeros(p, m)
                            .map_err(|e| ScfError::Numerical(format!("gauge nl zeros: {e}")))?,
                    ));
                }
                let my_rows: Vec<usize> = aug_range.clone().collect();
                let beta_data = nl_aug_owned.projector_rows(&my_rows)?;
                let beta = ComplexMatrix::new(local_n_aug, p, beta_data)
                    .map_err(|e| ScfError::Numerical(format!("gauge beta: {e}")))?;
                let mut x_loc = ComplexMatrix::zeros(local_n_aug, m)
                    .map_err(|e| ScfError::Numerical(format!("gauge x_loc: {e}")))?;
                for j in 0..m {
                    x_loc
                        .column_mut(j)
                        .copy_from_slice(&psi_active.column(j)[aug_range.clone()]);
                }
                let y = gemm(&beta, MatrixOp::Adjoint, &x_loc, MatrixOp::Identity)
                    .map_err(|e| ScfError::Numerical(format!("gauge nl proj: {e}")))?;
                Ok((Some(beta), y))
            })(),
            "mixed_basis hubbard gauge nl proj",
        )?;
        let y_global = if comm.size() > 1 {
            let send_f: Vec<f64> = y_loc.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
            let mut recv_f = vec![0.0_f64; send_f.len()];
            comm.tree_sum_f64(&send_f, &mut recv_f)
                .map_err(|e| ScfError::Numerical(format!("gauge nl tree_sum: {e}")))?;
            recv_f
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Complex64::new(pair[0], pair[1]))
                .collect::<Vec<_>>()
        } else {
            y_loc.as_slice().to_vec()
        };
        let mut coupled = vec![Complex64::default(); p * m];
        nl_aug_owned.couple_projections(&y_global, &mut coupled)?;
        let coupled_mat = ComplexMatrix::new(p, m, coupled)
            .map_err(|e| ScfError::Numerical(format!("gauge coupled_mat: {e}")))?;
        let h_nl_owned = if comp_hit_aug.is_empty() {
            ComplexMatrix::zeros(0, m)
                .map_err(|e| ScfError::Numerical(format!("gauge h_nl_owned zeros: {e}")))?
        } else {
            let beta = beta_opt.as_ref().ok_or_else(|| {
                ScfError::Numerical("gauge missing owned beta for non-empty comp_hit_aug".into())
            })?;
            let mut beta_comp = ComplexMatrix::zeros(comp_hit_aug.len(), p)
                .map_err(|e| ScfError::Numerical(format!("gauge beta_comp: {e}")))?;
            for col in 0..p {
                let src = beta.column(col);
                let dst = beta_comp.column_mut(col);
                for (r, &iaug) in comp_hit_aug.iter().enumerate() {
                    dst[r] = src[iaug - aug_range.start];
                }
            }
            gemm(
                &beta_comp,
                MatrixOp::Identity,
                &coupled_mat,
                MatrixOp::Identity,
            )
            .map_err(|e| ScfError::Numerical(format!("gauge h_nl_owned gemm: {e}")))?
        };
        Some(
            chi_projection_from_owned_comp_residual_distributed(
                comm,
                space,
                comp_hit_ics,
                &h_nl_owned,
            )
            .map_err(mb_err)?,
        )
    } else {
        None
    };

    // Assemble full-band chi^dag r_KS and chi^dag (r_KS + eta_U).
    let n_ao_kept = space.n_ao_kept();
    let mut chi_dag_r_ks = ComplexMatrix::zeros(n_ao_kept, nb)
        .map_err(|e| ScfError::Numerical(format!("gauge chi_dag_r_ks: {e}")))?;
    let mut chi_dag_r_total = ComplexMatrix::zeros(n_ao_kept, nb)
        .map_err(|e| ScfError::Numerical(format!("gauge chi_dag_r_total: {e}")))?;
    for (j, &b) in active.iter().enumerate() {
        let loc_col = chi_dag_loc.column(j);
        let eta_col = chi_dag_eta_u.column(b);
        let ks_dst = chi_dag_r_ks.column_mut(b);
        let tot_dst = chi_dag_r_total.column_mut(b);
        for a in 0..n_ao_kept {
            let nl_val = chi_dag_nl
                .as_ref()
                .map_or(Complex64::default(), |mat| mat[(a, j)]);
            let ks_val = loc_col[a] + nl_val;
            ks_dst[a] = ks_val;
            tot_dst[a] = ks_val + eta_col[a];
        }
    }

    let diag_tot = pulay_gauge_diagnostic_from_chi_projection(
        space,
        u_k,
        &chi_dag_r_total,
        occupations,
        weight_k,
    )
    .map_err(mb_err)?;
    let diag_ks = pulay_gauge_diagnostic_from_chi_projection(
        space,
        u_k,
        &chi_dag_r_ks,
        occupations,
        weight_k,
    )
    .map_err(mb_err)?;
    Ok((diag_tot, diag_ks))
}
