//! S4a: Fixed-density PW+AO mixed-basis NSCF solver for `bands`, `dos`, and `nscf`.
//!
//! Solves $H_{\mathrm{mixed}}(\mathbf{k}) u_{n\mathbf{k}} = \varepsilon_{n\mathbf{k}} u_{n\mathbf{k}}$
//! at arbitrary $\mathbf{k}$ points using the fixed SCF density on the `4 * ecut_aug`
//! augmentation grid, with an independent fresh residual certificate
//! $\|H_{\mathrm{mixed}}(\mathbf{k}) u_{n\mathbf{k}} - \varepsilon_{n\mathbf{k}} u_{n\mathbf{k}}\|_2 \le \text{tol}$
//! on every returned band (and on every band resumed from a [`BandStore`]).
use crate::{
    model::{ScfError, SpeciesPotential},
    refscf::{
        frozen_hubbard::{
            FrozenHubbard, FrozenHubbardNscfResult, FrozenHubbardSpin, FrozenHubbardSpinNscfResult,
            build_hubbard_geometry,
        },
        hubbard::HubbardModel,
        nscf::{BandOptions, BandSolver, BandStats, BandStore, Bands, NscfResult},
    },
    refstart::StartInput,
};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::kpoints::KPoint;
use dft_mpi::Collective;
use dft_numerics::{
    Fft3d, FftPlan3d,
    linalg::{ComplexMatrix, hermitian_eigh},
    pool::WorkerPool,
};
use dft_physics::{
    data::{Array3, Complex64, Hartree},
    density,
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local},
    hartree,
    hubbard::{
        self as phys_hubbard, ProjectorKind, Site as HubbardSite, projectors as hubbard_projectors,
    },
    mixed_basis::{MixedBasisError, MixedBasisHamiltonian, MixedBasisSpace, MixedBasisSpecies},
    spin::{SpinFunctional, SpinXc, SpinXcResponse},
};
use std::collections::BTreeMap;

fn mb_err(e: MixedBasisError) -> ScfError {
    match e {
        MixedBasisError::InvalidConfig(_) => ScfError::InvalidInput("invalid mixed_basis config"),
        other => ScfError::Numerical(other.to_string()),
    }
}

fn wrap_k(k: [f64; 3]) -> [f64; 3] {
    k.map(|v| {
        let mut x = v - v.floor();
        if x >= 0.5 {
            x -= 1.0;
        }
        if x == -0.0 { 0.0 } else { x }
    })
}

fn certify_mixed(
    ham: &MixedBasisHamiltonian,
    eigenvectors: &ComplexMatrix,
    eigenvalues: &[f64],
) -> Result<Vec<f64>, ScfError> {
    let hu = ham.apply_block(eigenvectors).map_err(mb_err)?;
    let nb = eigenvectors.cols();
    let n = eigenvectors.rows();
    let mut residuals = Vec::with_capacity(nb);
    for (b, &eps) in eigenvalues.iter().enumerate().take(nb) {
        let u_col = eigenvectors.column(b);
        let hu_col = hu.column(b);
        let mut r2 = 0.0_f64;
        for i in 0..n {
            let diff = hu_col[i] - u_col[i] * eps;
            r2 += diff.norm_sqr();
        }
        let r = r2.sqrt();
        if !r.is_finite() {
            return Err(ScfError::NonFinite);
        }
        residuals.push(r);
    }
    Ok(residuals)
}

struct FrozenPayload<'a> {
    model: &'a HubbardModel,
    active: bool,
    v_frozen: &'a phys_hubbard::Occupations,
}

/// Fixed-density PW+AO mixed-basis band solve (`bands`, `dos`, `nscf`).
/// Public/direct non-staged entry point: strictly rejects `[hubbard]`.
pub(crate) fn nscf_bands_with<K: Collective, S: BandStore<K>>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    band_options: BandOptions,
    comm: &K,
    store: &mut S,
) -> Result<NscfResult, ScfError> {
    if input.options.hubbard.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF cannot be combined with hubbard, solvation, embedding, or strain_reference",
        ));
    }
    let (nscf, _, _, _) =
        nscf_bands_inner(input, density, points, band_options, None, comm, store)?;
    Ok(nscf)
}

/// Staged unpolarized frozen-`V_U` PW+AO mixed-basis NSCF / bands / DOS solve.
///
/// Rebuilds `Atomic` or full-AO Loewdin `OrthoAtomic` projectors fresh on the
/// `ecut_aug` sphere at every NSCF k-point `k'` and projects them into the
/// orthonormal mixed basis via `P_mixed(k') = Q_{k'}^dag Phi_aug(k')`.
/// Never updates `V_U` and never reuses SCF k-index projector caches.
pub(crate) fn nscf_bands_frozen_hubbard_staged<K: Collective, S: BandStore<K>>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    band_options: BandOptions,
    frozen: &FrozenHubbard,
    comm: &K,
    store: &mut S,
) -> Result<FrozenHubbardNscfResult, ScfError> {
    if !frozen.is_mixed_basis() || input.options.mixed_basis.is_none() {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF frozen-V_U: expected mixed_basis input",
        ));
    }
    if density.len() != 1 {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF frozen-V_U (unpolarized): expected 1-channel density",
        ));
    }
    let payload = FrozenPayload {
        model: frozen.model(),
        active: frozen.active(),
        v_frozen: frozen.v_frozen(),
    };
    let (nscf, min_overlap_eigenvalue, orthonormality_defect, mut hubbard_projections) =
        nscf_bands_inner(
            input,
            density,
            points,
            band_options,
            Some(payload),
            comm,
            store,
        )?;
    let proj_ch0 = hubbard_projections.drain(..1).next().unwrap_or_default();
    Ok(FrozenHubbardNscfResult::new(
        nscf,
        frozen,
        min_overlap_eigenvalue,
        orthonormality_defect,
        proj_ch0,
    ))
}

/// Staged collinear 2-spin frozen-`V_U` PW+AO mixed-basis NSCF / bands / DOS solve.
///
/// Threads both spin channels (`0 = up`, `1 = down`) with spin-resolved `SpinXc`
/// potentials and per-spin frozen `V_U^sigma`, rebuilding `Atomic` or full-AO
/// Loewdin `OrthoAtomic` projectors fresh at every NSCF k-point `k'`.
pub(crate) fn nscf_bands_frozen_hubbard_spin_staged<K: Collective, S: BandStore<K>>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    band_options: BandOptions,
    frozen: &FrozenHubbardSpin,
    comm: &K,
    store: &mut S,
) -> Result<FrozenHubbardSpinNscfResult, ScfError> {
    if !frozen.is_mixed_basis() || input.options.mixed_basis.is_none() {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF frozen-V_U (collinear): expected mixed_basis input",
        ));
    }
    if density.len() != 2 {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF frozen-V_U (collinear): expected 2-channel spin density",
        ));
    }
    let payload = FrozenPayload {
        model: frozen.model(),
        active: frozen.active(),
        v_frozen: frozen.v_frozen(),
    };
    let (nscf, min_overlap_eigenvalue, orthonormality_defect, mut hubbard_projections) =
        nscf_bands_inner(
            input,
            density,
            points,
            band_options,
            Some(payload),
            comm,
            store,
        )?;
    let mut it = hubbard_projections.drain(..);
    let up = it.next().unwrap_or_default();
    let dn = it.next().unwrap_or_default();
    Ok(FrozenHubbardSpinNscfResult::new(
        nscf,
        frozen,
        min_overlap_eigenvalue,
        orthonormality_defect,
        [up, dn],
    ))
}

#[allow(clippy::type_complexity)]
fn nscf_bands_inner<K: Collective, S: BandStore<K>>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    band_options: BandOptions,
    frozen: Option<FrozenPayload<'_>>,
    comm: &K,
    store: &mut S,
) -> Result<(NscfResult, Vec<f64>, f64, Vec<Vec<ComplexMatrix>>), ScfError> {
    let BandOptions {
        bands,
        tolerance: eigen_tolerance,
        solver,
        ..
    } = band_options;
    let options = input.options;
    let mb_cfg = options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis configuration missing"))?;
    mb_cfg.validate(options.cutoff_hartree).map_err(mb_err)?;

    let n_spins = density.len();
    if n_spins != 1 && n_spins != 2 {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF supports 1 (unpolarized) or 2 (collinear spin) density channels only",
        ));
    }
    if n_spins == 2 && comm.size() > 1 {
        return Err(ScfError::InvalidInput(
            "mixed_basis collinear spin NSCF supports single-rank execution only",
        ));
    }
    if n_spins == 2 {
        if !matches!(
            options.functional,
            crate::Functional::LdaPw | crate::Functional::Pbe
        ) {
            return Err(ScfError::InvalidInput(
                "mixed_basis collinear spin NSCF supports LDA-PW and PBE only",
            ));
        }
        if options.pw92_prefactor != crate::Pw92Prefactor::Modified {
            return Err(ScfError::InvalidInput(
                "mixed_basis collinear spin NSCF requires Pw92Prefactor::Modified",
            ));
        }
    }
    if points.is_empty() {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF requires at least one k point",
        ));
    }
    if solver == BandSolver::Chebyshev {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF supports band_solver = \"davidson\" and \"dense\"; chebyshev is not yet supported with [mixed_basis]",
        ));
    }
    if crate::refscf::uspp::active(input.potentials)? {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF supports norm-conserving pseudopotentials only",
        ));
    }
    if (frozen.is_none() && options.hubbard.is_some())
        || options.solvation.is_some()
        || options.embedding.is_some()
        || options.strain_reference.is_some()
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF cannot be combined with hubbard, solvation, embedding, or strain_reference",
        ));
    }
    if options.local_mesh != crate::LocalMesh::Baandi
        || options.radial_even_rule != crate::RadialEvenRule::Simpson3_8
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF requires default Baandi/Simpson3_8 radial conventions",
        ));
    }
    if !options.allow_functional_override {
        for sp in input.potentials {
            if !options.functional.matches_upf(sp.potential.functional()) {
                return Err(ScfError::InvalidInput(
                    "pseudopotential functional does not match requested xc functional",
                ));
            }
        }
    }
    if input.atoms.is_empty() {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF: at least one atom required",
        ));
    }

    let cell = input.cell;
    let atoms = input.atoms;
    let potentials: &[SpeciesPotential<'_>] = input.potentials;
    let mut pot_by_label: BTreeMap<&str, &dft_upf::Pseudopotential> = BTreeMap::new();
    for sp in potentials {
        pot_by_label.insert(sp.label, sp.potential);
    }

    let mut positions = Vec::with_capacity(atoms.len());
    let mut electrons = 0.0_f64;
    for a in atoms {
        let pp = pot_by_label
            .get(a.species.as_str())
            .copied()
            .ok_or(ScfError::InvalidInput("mixed_basis NSCF: unknown species"))?;
        electrons += pp.z_valence();
        positions.push(cell.fractional_to_cartesian_bohr(a.fractional_position));
    }
    if !electrons.is_finite() || electrons <= 0.0 {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF: total valence electrons must be positive and finite",
        ));
    }
    let species: Vec<Species<'_>> = atoms
        .iter()
        .zip(&positions)
        .map(|(a, p)| Species {
            potential: pot_by_label[a.species.as_str()],
            positions_bohr: std::slice::from_ref(p),
        })
        .collect();
    let mb_species: Vec<MixedBasisSpecies<'_>> = potentials
        .iter()
        .map(|sp| MixedBasisSpecies {
            label: sp.label,
            potential: sp.potential,
        })
        .collect();

    // Augmentation density grid and fixed effective potential v_eff(r).
    // Accept the supplied density's actual grid (for example a larger 4 * ecut_aug grid
    // promoted by `symmetry.mode = "auto"`), while verifying it is non-empty, matches any
    // explicit `options.grid_override`, and satisfies the 4 * ecut_aug FFT aliasing bound
    // (mirroring pure-PW `refstart::start_kpoints_from_density`).
    let dims: [usize; 3] = density[0]
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("mixed_basis NSCF: invalid supplied density rank"))?;
    if dims.contains(&0) {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF: supplied density grid must be non-empty",
        ));
    }
    for ch in density {
        if ch.shape() != dims {
            return Err(ScfError::InvalidInput(
                "mixed_basis NSCF: spin channel density grids must match",
            ));
        }
        if ch.iter().any(|v| !v.is_finite()) {
            return Err(ScfError::NonFinite);
        }
    }
    if let Some(expected) = options.grid_override
        && dims != expected
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF: supplied density grid does not match explicit fft_grid",
        ));
    }
    let density_basis_aug = PlaneWaveBasis::new(cell, Hartree(4.0 * mb_cfg.ecut_aug_ha))?;
    let density_grid_aug = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims))?;
    let volume = cell.volume_bohr3();

    // Smooth 4 * ecut_pw density sphere for alias-free exact H_{PW,PW} evaluation.
    let density_basis_smooth =
        PlaneWaveBasis::new(cell, Hartree(4.0 * options.cutoff_hartree * (1.0 + 1e-10)))?;
    let smooth_dims = if options.grid_override.is_none() {
        match FftGridSpec::new(&density_basis_smooth, &density_basis_smooth, None) {
            Ok(g) if (0..3).all(|a| g.dims()[a] <= dims[a]) => g.dims(),
            _ => dims,
        }
    } else {
        dims
    };

    let mut fft = FftPlan3d::new(dims)?;
    let ionic_g_vec = ionic_local(&density_basis_aug, volume, &species)?;
    let ionic_g = density_grid_aug.scatter(&ionic_g_vec)?;
    let mut ionic_real_c = Array3::zeros(dims);
    fft.to_real(&ionic_g, &mut ionic_real_c)?;
    let ionic_real = ionic_real_c.mapv(|z| z.re);

    let core_density = density::core_density(
        &density_basis_aug,
        &density_grid_aug,
        volume,
        &species,
        &mut fft,
    )?;
    let g2_aug = hartree::squared_frequencies(cell, dims)?;
    let v_eff_channels: Vec<Array3<f64>> = if n_spins == 1 {
        let supplied_density = &density[0];
        let h_fixed = hartree::evaluate_signed_compensated_with_g2(
            supplied_density,
            &g2_aug,
            volume,
            &mut fft,
        )?;
        let mut xc_scratch = Array3::zeros(dims);
        let _xc_scope = dft_physics::xc::screening_scope("nscf", false, Some(electrons));
        let xc_fixed = options.evaluate_xc(
            supplied_density,
            core_density.as_ref(),
            &mut xc_scratch,
            cell,
            &mut fft,
            None,
        )?;
        let v_eff = Array3::from_shape_fn(dims, |idx| {
            ionic_real[idx] + h_fixed.potential[idx].re + xc_fixed.potential[idx]
        });
        if v_eff.iter().any(|v| !v.is_finite()) {
            return Err(ScfError::NonFinite);
        }
        vec![v_eff]
    } else {
        let total_density = &density[0] + &density[1];
        let h_fixed = hartree::evaluate_signed_compensated_with_g2(
            &total_density,
            &g2_aug,
            volume,
            &mut fft,
        )?;
        let spin_func = match options.functional {
            crate::Functional::LdaPw => SpinFunctional::LdaPw,
            crate::Functional::Pbe => SpinFunctional::Pbe,
            _ => unreachable!("validated above"),
        };
        let _xc_scope = dft_physics::xc::screening_scope("nscf", true, Some(electrons));
        let mut spin_xc = SpinXc::new(spin_func, cell, dims)?;
        let mut xc_out = SpinXcResponse::new(dims);
        let pair = [density[0].clone(), density[1].clone()];
        spin_xc.evaluate_with_core(&pair, core_density.as_ref(), &mut xc_out)?;
        let mut channels = Vec::with_capacity(2);
        for xc_pot in &xc_out.potentials {
            let v_s = Array3::from_shape_fn(dims, |idx| {
                ionic_real[idx] + h_fixed.potential[idx].re + xc_pot[idx]
            });
            if v_s.iter().any(|v| !v.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            channels.push(v_s);
        }
        channels
    };

    let threads = options.threads.max(1);
    let pool = WorkerPool::new(threads)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis NSCF worker pool: {e}")))?;

    let mut spectra: Vec<Vec<Bands>> = (0..n_spins)
        .map(|_| Vec::with_capacity(points.len()))
        .collect();
    let mut channel_stats: Vec<Vec<BandStats>> = (0..n_spins)
        .map(|_| Vec::with_capacity(points.len()))
        .collect();
    let mut bases_aug = Vec::with_capacity(points.len());
    let mut min_overlap_eigenvalue = Vec::with_capacity(points.len());
    let mut orthonormality_defect = 0.0_f64;
    let mut hubbard_projections: Vec<Vec<ComplexMatrix>> = (0..n_spins)
        .map(|_| Vec::with_capacity(points.len()))
        .collect();

    let hub_geom = frozen
        .as_ref()
        .map(|f| build_hubbard_geometry(f.model, cell, atoms, potentials))
        .transpose()?;
    let hub_site_dims: Vec<usize> = hub_geom
        .as_ref()
        .map(|g| g.sites.iter().map(HubbardSite::dim).collect())
        .unwrap_or_default();
    let hub_err = |e: phys_hubbard::HubbardError| ScfError::Numerical(e.to_string());

    let max_iter = options.davidson_max_iterations.max(200);

    for (k_idx, point) in points.iter().enumerate() {
        let k_frac = wrap_k(point.fractional);
        let basis_pw = PlaneWaveBasis::at_k(cell, Hartree(options.cutoff_hartree), k_frac)?;
        let basis_aug = PlaneWaveBasis::at_k(cell, Hartree(mb_cfg.ecut_aug_ha), k_frac)?;
        let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims))?;
        let space = MixedBasisSpace::new(cell, &basis_pw, &basis_aug, atoms, &mb_species, mb_cfg)
            .map_err(mb_err)?;
        let n_mixed = space.n_mixed();
        if bands > n_mixed {
            return Err(ScfError::InvalidInput(
                "mixed_basis NSCF: requested bands exceed mixed-basis dimension",
            ));
        }

        let nl_aug = NonlocalOperator::new(&basis_aug, volume, &species)?;
        let ham_aug =
            Hamiltonian::new_with_grid(&basis_aug, grid_aug, Array3::zeros(dims), nl_aug)?
                .with_band_pool(threads, pool.clone())?;

        let use_smooth = smooth_dims != dims
            && FftGridSpec::new(&basis_pw, &density_basis_smooth, Some(smooth_dims)).is_ok()
            && dft_basis::GridTransfer::new(&density_basis_smooth, smooth_dims, dims).is_ok()
            && {
                let mut min_m = [i32::MAX; 3];
                let mut max_m = [i32::MIN; 3];
                for g in basis_pw.momenta() {
                    for a in 0..3 {
                        min_m[a] = min_m[a].min(g.miller[a]);
                        max_m[a] = max_m[a].max(g.miller[a]);
                    }
                }
                basis_pw.momenta().is_empty()
                    || (0..3).all(|a| {
                        let span = (i64::from(max_m[a]) - i64::from(min_m[a])) as usize;
                        2 * span < smooth_dims[a]
                    })
            };
        let (pw_dims, pw_density_basis) = if use_smooth {
            (smooth_dims, &density_basis_smooth)
        } else {
            (dims, &density_basis_aug)
        };
        let grid_pw = FftGridSpec::new(&basis_pw, pw_density_basis, Some(pw_dims))?;
        let nl_pw = NonlocalOperator::new(&basis_pw, volume, &species)?;
        let ham_pw = Hamiltonian::new_with_grid(&basis_pw, grid_pw, Array3::zeros(pw_dims), nl_pw)?
            .with_band_pool(threads, pool.clone())?;

        // Force dense when BandSolver::Dense or when bands == n_mixed (Davidson needs
        // subspace headroom); otherwise honor mb_cfg.dense_solver_max_dim.
        let dense_limit = match solver {
            BandSolver::Dense => n_mixed,
            BandSolver::Davidson => {
                if bands == n_mixed {
                    n_mixed
                } else {
                    mb_cfg.dense_solver_max_dim
                }
            }
            BandSolver::Chebyshev => unreachable!("validated above"),
        };
        let mut ham = MixedBasisHamiltonian::new_block_decomposed(
            ham_aug,
            ham_pw,
            pw_density_basis,
            space,
            dense_limit,
        )
        .map_err(mb_err)?;

        // Fresh k'-point Hubbard projectors on the `ecut_aug` sphere, projected
        // into the orthonormal mixed basis: P_mixed(k') = Q_{k'}^dag Phi_aug(k').
        let proj_mixed_k = if let (Some(f), Some(geom)) = (frozen.as_ref(), hub_geom.as_ref()) {
            let ao = hubbard_projectors::atomic_orbital_columns(
                &basis_aug,
                volume,
                &geom.channels,
                options.radial_even_rule,
            )
            .map_err(hub_err)?;
            let cols = hubbard_projectors::hubbard_columns(
                &ao,
                &geom.hubbard_columns,
                f.model.projector,
                k_idx,
            )
            .map_err(hub_err)?;
            if f.model.projector == ProjectorKind::OrthoAtomic && cols.orthonormality_defect > 1e-12
            {
                return Err(ScfError::Numerical(format!(
                    "hubbard: ortho-atomic orthonormality defect {:e} > 1e-12 at k index {k_idx}",
                    cols.orthonormality_defect
                )));
            }
            orthonormality_defect = orthonormality_defect.max(cols.orthonormality_defect);
            min_overlap_eigenvalue.push(cols.min_overlap_eigenvalue);
            let proj_mixed = ham.space().project_block(&cols.columns).map_err(mb_err)?;
            if f.active {
                ham.set_hubbard_projectors(proj_mixed.clone(), &hub_site_dims)
                    .map_err(mb_err)?;
            }
            Some(proj_mixed)
        } else {
            None
        };

        // Rank 0 owns rows 0..n_mixed for BandStore persistence; other ranks hold empty slices
        // so partitioned BandStore files remain disjoint and cover 0..n_mixed exactly.
        let owned_rows: Vec<usize> = if comm.rank() == 0 {
            (0..n_mixed).collect()
        } else {
            Vec::new()
        };

        for spin in 0..n_spins {
            ham.set_local_potential(v_eff_channels[spin].clone())
                .map_err(mb_err)?;
            if let Some(f) = frozen.as_ref()
                && f.active
            {
                ham.set_hubbard_coupling(f.v_frozen, spin).map_err(mb_err)?;
            }
            let context = |e: ScfError| {
                ScfError::Numerical(format!(
                    "mixed_basis NSCF spin {spin}, k index {k_idx}: {e}"
                ))
            };
            let loaded = store
                .load(comm, spin, k_idx, &owned_rows, bands)
                .and_then(|l| {
                    let ok = l.as_ref().is_none_or(|(values, vectors)| {
                        values.len() == bands
                            && values.iter().all(|v| v.is_finite())
                            && vectors.rows() == owned_rows.len()
                            && vectors.cols() == bands
                    });
                    let mut flags = [0.0; 2];
                    comm.tree_sum_f64(&[f64::from(l.is_some()), f64::from(!ok)], &mut flags)
                        .map_err(crate::refscf::numerical)?;
                    if flags[1] != 0.0 || (flags[0] != 0.0 && flags[0] != comm.size() as f64) {
                        return Err(ScfError::InvalidInput(
                            "mixed_basis NSCF: stored bands disagree with this run",
                        ));
                    }
                    Ok(l)
                })
                .map_err(context)?;

            let (bands_k, stat_k) = if let Some((eigenvalues, eigenvectors)) = loaded {
                // Re-certify loaded bands on rank 0 and agree across ranks.
                let residuals = if comm.rank() == 0 {
                    certify_mixed(&ham, &eigenvectors, &eigenvalues).map_err(context)?
                } else {
                    vec![0.0; bands]
                };
                let mut res_agreed = vec![0.0; bands];
                comm.tree_sum_f64(&residuals, &mut res_agreed)
                    .map_err(crate::refscf::numerical)?;
                if let Some(r) = res_agreed
                    .iter()
                    .find(|r| r.is_nan() || **r > eigen_tolerance)
                {
                    return Err(context(ScfError::Numerical(format!(
                        "stored bands fail the residual certificate: {r:e} Ha > {eigen_tolerance:e} Ha"
                    ))));
                }
                (
                    Bands {
                        eigenvalues,
                        residuals: res_agreed,
                        eigenvectors,
                        rows: owned_rows.clone(),
                    },
                    BandStats {
                        basis_size: n_mixed,
                        resumed: true,
                        iterations: 0,
                        h_columns: 0,
                    },
                )
            } else {
                let (eigenvalues, full_u, iterations, h_columns) = match solver {
                    BandSolver::Dense => {
                        let h_mat = ham.assemble_dense_hamiltonian().map_err(mb_err)?;
                        let (mut evals, evecs) = hermitian_eigh(&h_mat)
                            .map_err(|e| ScfError::Numerical(e.to_string()))?;
                        evals.truncate(bands);
                        let mut u = ComplexMatrix::zeros(n_mixed, bands)
                            .map_err(|e| ScfError::Numerical(e.to_string()))?;
                        for b in 0..bands {
                            u.column_mut(b).copy_from_slice(evecs.column(b));
                        }
                        (evals, u, 1usize, 0u64)
                    }
                    BandSolver::Davidson => {
                        let (start_basis, _) = ham
                            .space()
                            .build_atomic_start_basis(cell, &basis_pw, atoms, &mb_species, bands)
                            .map_err(mb_err)?;
                        let solved = ham
                            .solve_eigenpairs(bands, eigen_tolerance, max_iter, Some(&start_basis))
                            .map_err(mb_err)?;
                        (
                            solved.eigenvalues,
                            solved.eigenvectors,
                            solved.iterations,
                            solved.h_columns as u64,
                        )
                    }
                    BandSolver::Chebyshev => unreachable!("validated above"),
                };

                let residuals = certify_mixed(&ham, &full_u, &eigenvalues).map_err(context)?;
                if let Some(r) = residuals
                    .iter()
                    .find(|r| r.is_nan() || **r > eigen_tolerance)
                {
                    return Err(context(ScfError::Numerical(format!(
                        "band residual {r:e} Ha exceeds tolerance {eigen_tolerance:e} Ha"
                    ))));
                }

                let eigenvectors = if comm.rank() == 0 {
                    full_u
                } else {
                    ComplexMatrix::zeros(0, bands)
                        .map_err(|e| ScfError::Numerical(e.to_string()))?
                };
                let bands_out = Bands {
                    eigenvalues,
                    residuals,
                    eigenvectors,
                    rows: owned_rows.clone(),
                };
                store
                    .save(comm, spin, k_idx, n_mixed, &bands_out)
                    .map_err(context)?;
                (
                    bands_out,
                    BandStats {
                        basis_size: n_mixed,
                        resumed: false,
                        iterations,
                        h_columns,
                    },
                )
            };

            if let Some(proj_mixed) = proj_mixed_k.as_ref() {
                let n_hub = proj_mixed.cols();
                let mut local_flat = vec![0.0_f64; 2 * n_hub * bands];
                if comm.rank() == 0 {
                    for b in 0..bands {
                        let u_col = bands_k.eigenvectors.column(b);
                        for j in 0..n_hub {
                            let mut sum = Complex64::default();
                            for (a, u) in proj_mixed.column(j).iter().zip(u_col) {
                                sum += a.conj() * u;
                            }
                            let idx = 2 * (b * n_hub + j);
                            local_flat[idx] = sum.re;
                            local_flat[idx + 1] = sum.im;
                        }
                    }
                }
                let mut global_flat = vec![0.0_f64; local_flat.len()];
                comm.tree_sum_f64(&local_flat, &mut global_flat)
                    .map_err(crate::refscf::numerical)?;
                let mut p_mat = ComplexMatrix::zeros(n_hub, bands)
                    .map_err(|e| ScfError::Numerical(e.to_string()))?;
                for b in 0..bands {
                    for j in 0..n_hub {
                        let idx = 2 * (b * n_hub + j);
                        p_mat[(j, b)] = Complex64::new(global_flat[idx], global_flat[idx + 1]);
                    }
                }
                hubbard_projections[spin].push(p_mat);
            }

            spectra[spin].push(bands_k);
            channel_stats[spin].push(stat_k);
        }
        bases_aug.push(basis_aug);
    }

    Ok((
        NscfResult {
            points: points.to_vec(),
            channels: spectra,
            electrons,
            tolerance_hartree: eigen_tolerance,
            solver,
            stats: channel_stats,
            bases: bases_aug,
            grid_dims: dims,
            augmented: None,
        },
        min_overlap_eigenvalue,
        orthonormality_defect,
        hubbard_projections,
    ))
}
