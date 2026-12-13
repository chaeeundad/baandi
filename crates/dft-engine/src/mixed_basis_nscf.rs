//! S4a: Fixed-density PW+AO mixed-basis NSCF solver for `bands`, `dos`, and `nscf`.
//!
//! Solves $H_{\mathrm{mixed}}(\mathbf{k}) u_{n\mathbf{k}} = \varepsilon_{n\mathbf{k}} u_{n\mathbf{k}}$
//! at arbitrary $\mathbf{k}$ points using the fixed SCF density on the `4 * ecut_aug`
//! augmentation grid, with an independent fresh residual certificate
//! $\|H_{\mathrm{mixed}}(\mathbf{k}) u_{n\mathbf{k}} - \varepsilon_{n\mathbf{k}} u_{n\mathbf{k}}\|_2 \le \text{tol}$
//! on every returned band (and on every band resumed from a [`BandStore`]).
use crate::{
    model::{ScfError, SpeciesPotential},
    refscf::nscf::{BandOptions, BandSolver, BandStats, BandStore, Bands, NscfResult},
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
    data::{Array3, Hartree},
    density,
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local},
    hartree,
    mixed_basis::{MixedBasisError, MixedBasisHamiltonian, MixedBasisSpace, MixedBasisSpecies},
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

/// Fixed-density PW+AO mixed-basis band solve (`bands`, `dos`, `nscf`).
pub(crate) fn nscf_bands_with<K: Collective, S: BandStore<K>>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    band_options: BandOptions,
    comm: &K,
    store: &mut S,
) -> Result<NscfResult, ScfError> {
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

    if density.len() != 1 {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF supports spin-unpolarized densities only",
        ));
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
    if options.hubbard.is_some()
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
    let supplied_density = &density[0];
    let dims: [usize; 3] = supplied_density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("mixed_basis NSCF: invalid supplied density rank"))?;
    if dims.contains(&0) {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF: supplied density grid must be non-empty",
        ));
    }
    if let Some(expected) = options.grid_override
        && dims != expected
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis NSCF: supplied density grid does not match explicit fft_grid",
        ));
    }
    if supplied_density.iter().any(|v| !v.is_finite()) {
        return Err(ScfError::NonFinite);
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
    let h_fixed =
        hartree::evaluate_signed_compensated_with_g2(supplied_density, &g2_aug, volume, &mut fft)?;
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

    let threads = options.threads.max(1);
    let pool = WorkerPool::new(threads)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis NSCF worker pool: {e}")))?;

    let mut spectra = Vec::with_capacity(points.len());
    let mut channel_stats = Vec::with_capacity(points.len());
    let mut bases_aug = Vec::with_capacity(points.len());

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
        ham.set_local_potential(v_eff.clone()).map_err(mb_err)?;

        let context =
            |e: ScfError| ScfError::Numerical(format!("mixed_basis NSCF k index {k_idx}: {e}"));

        // Rank 0 owns rows 0..n_mixed for BandStore persistence; other ranks hold empty slices
        // so partitioned BandStore files remain disjoint and cover 0..n_mixed exactly.
        let owned_rows: Vec<usize> = if comm.rank() == 0 {
            (0..n_mixed).collect()
        } else {
            Vec::new()
        };
        let loaded = store
            .load(comm, 0, k_idx, &owned_rows, bands)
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
                    rows: owned_rows,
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
                    let (mut evals, evecs) =
                        hermitian_eigh(&h_mat).map_err(|e| ScfError::Numerical(e.to_string()))?;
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
                ComplexMatrix::zeros(0, bands).map_err(|e| ScfError::Numerical(e.to_string()))?
            };
            let bands_out = Bands {
                eigenvalues,
                residuals,
                eigenvectors,
                rows: owned_rows,
            };
            store
                .save(comm, 0, k_idx, n_mixed, &bands_out)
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

        spectra.push(bands_k);
        channel_stats.push(stat_k);
        bases_aug.push(basis_aug);
    }

    Ok(NscfResult {
        points: points.to_vec(),
        channels: vec![spectra],
        electrons,
        tolerance_hartree: eigen_tolerance,
        solver,
        stats: vec![channel_stats],
        bases: bases_aug,
        grid_dims: dims,
        augmented: None,
    })
}
