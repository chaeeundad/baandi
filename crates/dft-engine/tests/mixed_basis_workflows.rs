//! S4a engine tests: PW+AO mixed-basis fixed-density NSCF (`bands`, `dos`, `nscf`)
//! eigenvalue invariance (SCF vs Davidson NSCF vs Dense NSCF), BandStore round-trip
//! re-certification, and fail-closed scope guards.
#[allow(dead_code)]
mod common;

use dft_engine::{
    Functional, GammaReal, MixedBasisConfig, ScfOptions, SpeciesPotential, StartDensity,
    StartWavefunctions,
    refscf::{
        api::{Request, solve},
        metric::Serial,
        nscf::{BandOptions, BandSolver, BandStore, Bands, NoStore, nscf_bands_with},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::Complex64;
use std::collections::BTreeMap;

fn skewed_cell() -> Cell {
    Cell::from_user_rows_bohr([[6.8, 0.0, 0.0], [0.3, 7.1, 0.0], [0.0, 0.2, 7.4]]).unwrap()
}

fn two_atoms() -> [Atom; 2] {
    [
        Atom::new("Xx", [0.14, 0.21, 0.33]),
        Atom::new("Xx", [0.59, 0.52, 0.68]),
    ]
}

fn mb_options() -> ScfOptions {
    let mut cfg = MixedBasisConfig::new(4.5);
    cfg.dense_solver_max_dim = 0; // force Davidson in SCF & Davidson NSCF
    ScfOptions {
        functional: Functional::Pbe,
        cutoff_hartree: 2.0,
        bands: Some(6),
        gamma_real: GammaReal::Off,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        standard: Some(dft_engine::StandardProfile {
            threshold_ha: 5e-11,
        }),
        max_iterations: 200,
        mixed_basis: Some(Box::new(cfg)),
        ..ScfOptions::default()
    }
}

#[test]
fn pwao_nscf_matches_scf_eigenvalues_across_davidson_and_dense() {
    let pp = common::potential_with_nlcc(true, "SLA PW PBX PBC");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let cell = skewed_cell();
    let atoms = two_atoms();
    let opts = mb_options();
    let scf_points = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.4,
        },
        KPoint {
            fractional: [0.25, -0.125, 0.1],
            weight: 0.6,
        },
    ];
    let profile = Profile::from_standard_ha(5e-11).unwrap();
    let delivered = solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        Request::new(profile, scf_points.clone()),
    )
    .unwrap();
    let scf_res = delivered.run.into_scalar().unwrap().outcome.result;
    assert!(scf_res.verification.as_ref().unwrap().passed());

    // NSCF on both SCF k-points plus an extra off-mesh k-point.
    let nscf_points = vec![
        scf_points[0],
        scf_points[1],
        KPoint {
            fractional: [0.1, 0.2, 0.3],
            weight: 1.0,
        },
    ];
    let tol = 1e-10;
    let dav = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&scf_res.density),
        &nscf_points,
        BandOptions::new(6, tol, BandSolver::Davidson),
        &Serial,
        &mut NoStore,
    )
    .unwrap();
    let dense = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&scf_res.density),
        &nscf_points,
        BandOptions::new(6, tol, BandSolver::Dense),
        &Serial,
        &mut NoStore,
    )
    .unwrap();

    assert_eq!(dav.channels.len(), 1);
    assert_eq!(dense.channels.len(), 1);
    assert_eq!(dav.channels[0].len(), 3);
    assert_eq!(dense.channels[0].len(), 3);

    // 1. Both Davidson and Dense NSCF match SCF eigenvalues on shared k-points.
    let mut max_scf_dav = 0.0_f64;
    let mut max_scf_dense = 0.0_f64;
    for k in 0..2 {
        let scf_eigs = &scf_res.k_points[k].solution.eigenvalues;
        for (b, &scf_e) in scf_eigs.iter().enumerate().take(6) {
            max_scf_dav = max_scf_dav.max((dav.channels[0][k].eigenvalues[b] - scf_e).abs());
            max_scf_dense = max_scf_dense.max((dense.channels[0][k].eigenvalues[b] - scf_e).abs());
        }
    }
    // 2. Davidson and Dense NSCF match across all 3 k-points (including off-mesh k).
    let mut max_dav_dense = 0.0_f64;
    let mut max_res = 0.0_f64;
    for k in 0..3 {
        for b in 0..6 {
            max_dav_dense = max_dav_dense.max(
                (dav.channels[0][k].eigenvalues[b] - dense.channels[0][k].eigenvalues[b]).abs(),
            );
            max_res = max_res
                .max(dav.channels[0][k].residuals[b])
                .max(dense.channels[0][k].residuals[b]);
        }
    }
    println!(
        "PW+AO NSCF invariance: max|SCF-Dav|={max_scf_dav:.3e} Ha max|SCF-Dense|={max_scf_dense:.3e} Ha max|Dav-Dense|={max_dav_dense:.3e} Ha max_res={max_res:.3e} Ha"
    );
    assert!(
        max_scf_dav < 1e-8,
        "SCF vs Davidson mismatch: {max_scf_dav:e}"
    );
    assert!(
        max_scf_dense < 1e-8,
        "SCF vs Dense mismatch: {max_scf_dense:e}"
    );
    assert!(
        max_dav_dense < 1e-10,
        "Davidson vs Dense mismatch: {max_dav_dense:e}"
    );
    assert!(max_res <= tol, "residual exceeded tolerance: {max_res:e}");
}

#[derive(Default)]
struct MemoryStore {
    units: BTreeMap<(usize, usize), (Vec<f64>, ComplexMatrix)>,
}

impl BandStore<Serial> for MemoryStore {
    fn load(
        &mut self,
        _: &Serial,
        channel: usize,
        k: usize,
        rows: &[usize],
        bands: usize,
    ) -> Result<Option<(Vec<f64>, ComplexMatrix)>, dft_engine::ScfError> {
        let Some((eigs, vecs)) = self.units.get(&(channel, k)) else {
            return Ok(None);
        };
        assert_eq!(vecs.rows(), rows.len());
        assert_eq!(vecs.cols(), bands);
        Ok(Some((eigs.clone(), vecs.clone())))
    }

    fn save(
        &mut self,
        _: &Serial,
        channel: usize,
        k: usize,
        global_len: usize,
        bands: &Bands,
    ) -> Result<(), dft_engine::ScfError> {
        assert_eq!(bands.eigenvectors.rows(), global_len);
        self.units.insert(
            (channel, k),
            (bands.eigenvalues.clone(), bands.eigenvectors.clone()),
        );
        Ok(())
    }
}

#[test]
fn pwao_nscf_band_store_round_trip_and_recertification() {
    let pp = common::potential_with_nlcc(true, "SLA PW PBX PBC");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let cell = skewed_cell();
    let atoms = two_atoms();
    let opts = mb_options();
    let points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let profile = Profile::from_standard_ha(5e-10).unwrap();
    let scf_res = solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        Request::new(profile, points.clone()),
    )
    .unwrap()
    .run
    .into_scalar()
    .unwrap()
    .outcome
    .result;

    let mut store = MemoryStore::default();
    let first = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&scf_res.density),
        &points,
        BandOptions::new(6, 1e-10, BandSolver::Dense),
        &Serial,
        &mut store,
    )
    .unwrap();
    assert!(!first.stats[0][0].resumed);

    // Resumed pass uses stored bands and re-certifies them freshly.
    let second = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&scf_res.density),
        &points,
        BandOptions::new(6, 1e-10, BandSolver::Dense),
        &Serial,
        &mut store,
    )
    .unwrap();
    assert!(second.stats[0][0].resumed);
    assert_eq!(
        first.channels[0][0].eigenvalues,
        second.channels[0][0].eigenvalues
    );
    assert!(second.channels[0][0].residuals.iter().all(|&r| r <= 1e-10));

    // Corrupt a stored eigenvector and verify fresh re-certification rejects it.
    let (_, vecs) = store.units.get_mut(&(0, 0)).unwrap();
    vecs[(0, 0)] += Complex64::new(0.1, 0.0);
    let err = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&scf_res.density),
        &points,
        BandOptions::new(6, 1e-10, BandSolver::Dense),
        &Serial,
        &mut store,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("residual certificate"), "{err}");
}

#[test]
fn pwao_nscf_rejects_chebyshev_spin_and_excess_bands() {
    let pp = common::potential_with_nlcc(false, "SLA PW PBX PBC");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let cell = skewed_cell();
    let atoms = two_atoms();
    let opts = mb_options();
    let points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let dummy_density = dft_physics::data::Array3::from_elem([1, 1, 1], 0.1);

    let err_cheb = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&dummy_density),
        &points,
        BandOptions::new(4, 1e-8, BandSolver::Chebyshev),
        &Serial,
        &mut NoStore,
    )
    .unwrap_err()
    .to_string();
    assert!(err_cheb.contains("chebyshev"), "{err_cheb}");

    // Invalid/noncollinear spin channel counts (0 or 4 channels) must fail closed
    // (1 = unpolarized and 2 = collinear spin are supported).
    let err_noncollinear = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        &[
            dummy_density.clone(),
            dummy_density.clone(),
            dummy_density.clone(),
            dummy_density.clone(),
        ],
        &points,
        BandOptions::new(4, 1e-8, BandSolver::Dense),
        &Serial,
        &mut NoStore,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_noncollinear.contains("1 (unpolarized) or 2 (collinear spin)"),
        "{err_noncollinear}"
    );

    let err_empty_spin = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        &[],
        &points,
        BandOptions::new(4, 1e-8, BandSolver::Dense),
        &Serial,
        &mut NoStore,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_empty_spin.contains("1 (unpolarized) or 2 (collinear spin)"),
        "{err_empty_spin}"
    );

    // Non-staged public nscf_bands_with must reject 2-spin [hubbard] inputs.
    let mut hub_opts = opts.clone();
    hub_opts.hubbard = Some(Box::new(dft_engine::refscf::hubbard::HubbardModel {
        projector: dft_physics::hubbard::ProjectorKind::Atomic,
        mixing: dft_engine::refscf::hubbard::HubbardMixing::Joint,
        shells: vec![dft_engine::refscf::hubbard::HubbardShell {
            species: "Xx".to_owned(),
            channel: 0,
            u_ha: 0.1,
            j_ha: 0.0,
        }],
    }));
    let err_hub = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &hub_opts,
        },
        &[dummy_density.clone(), dummy_density.clone()],
        &points,
        BandOptions::new(4, 1e-8, BandSolver::Dense),
        &Serial,
        &mut NoStore,
    )
    .unwrap_err()
    .to_string();
    assert!(err_hub.contains("hubbard"), "{err_hub}");

    // Undersized density grid must still be rejected by FftGridSpec::new.
    let err_small = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        std::slice::from_ref(&dummy_density),
        &points,
        BandOptions::new(4, 1e-8, BandSolver::Dense),
        &Serial,
        &mut NoStore,
    );
    assert!(
        err_small.is_err(),
        "undersized [1,1,1] density grid must fail closed"
    );
}

#[test]
fn pwao_nscf_accepts_promoted_larger_density_grid_without_grid_override() {
    let pp = common::potential_with_nlcc(true, "SLA PW PBX PBC");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let cell = skewed_cell();
    let atoms = two_atoms();
    let base_opts = mb_options();
    let mb_cfg = base_opts.mixed_basis.as_ref().unwrap();

    // Compute default unpromoted 4 * ecut_aug grid, then promote every axis by +3
    // (as `symmetry.mode = "auto"` does when enforcing space-group grid compatibility).
    let density_basis_aug =
        dft_basis::PlaneWaveBasis::new(&cell, dft_physics::data::Hartree(4.0 * mb_cfg.ecut_aug_ha))
            .unwrap();
    let raw_dims = dft_basis::FftGridSpec::new(&density_basis_aug, &density_basis_aug, None)
        .unwrap()
        .dims();
    let promoted_dims = [raw_dims[0] + 3, raw_dims[1] + 3, raw_dims[2] + 3];

    let mut scf_opts = base_opts.clone();
    scf_opts.grid_override = Some(promoted_dims);
    let points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let profile = Profile::from_standard_ha(5e-11).unwrap();
    let delivered = solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &scf_opts,
        },
        Request::new(profile, points.clone()),
    )
    .unwrap();
    let scf_res = delivered.run.into_scalar().unwrap().outcome.result;
    assert_eq!(scf_res.density.shape(), &promoted_dims);

    // Call NSCF with `grid_override = None` (matching `symmetry.mode = "auto"` where
    // `basis.fft_grid` is omitted) and verify exact parity on the promoted grid.
    assert!(base_opts.grid_override.is_none());
    let nscf = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &base_opts,
        },
        std::slice::from_ref(&scf_res.density),
        &points,
        BandOptions::new(6, 1e-10, BandSolver::Davidson),
        &Serial,
        &mut NoStore,
    )
    .expect("mixed_basis NSCF must accept a symmetry-promoted larger 4 * ecut_aug density grid");
    assert_eq!(nscf.grid_dims, promoted_dims);
    let scf_evals = &scf_res.k_points[0].solution.eigenvalues;
    let nscf_evals = &nscf.channels[0][0].eigenvalues;
    let max_diff = scf_evals
        .iter()
        .zip(nscf_evals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-8,
        "promoted-grid NSCF eigenvalues must match SCF: max_diff={max_diff:.3e}"
    );
}
