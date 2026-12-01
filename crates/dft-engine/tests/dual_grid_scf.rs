//! USPP-S2a: the dual density grid on the NC reference k path (ADR 0067
//! owner decision 1: one `ecutrho` with the same meaning for every class).
//!
//! - An explicit density cutoff of exactly 4 * ecutwfc is the legacy single
//!   grid: every delivered bit equals the run without the key.
//! - ecutrho = 8 * ecutwfc runs the dual grid (density/Hartree/XC/local on the
//!   dense grid, H on the smooth grid), converges, delivers the density on the
//!   dense grid, and its total energy differs from 4x only by the
//!   density-cutoff effect (XC and NLCC sampled on the finer grid; reported).
//! - Results are independent of the thread count (bitwise) and of the
//!   simulated rank count (reported; dev08 runs the MPI gate).
//! - Unsupported combinations fail closed with named errors.
//!
//! Synthetic pseudopotentials, never QE evidence.
#[allow(dead_code)]
mod common;
use dft_engine::{
    ScfOptions, SpeciesPotential,
    refscf::{driver::Run, k_driver, profile::Profile},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn run_k<K: dft_mpi::Collective>(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    points: &[KPoint],
    comm: &K,
) -> Result<Run, dft_engine::ScfError> {
    k_driver::run_with(
        StartInput {
            cell,
            atoms,
            potentials,
            options,
        },
        Profile::default(),
        points,
        comm,
    )
}

fn points() -> Vec<KPoint> {
    vec![
        KPoint {
            fractional: [0.; 3],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.25, -0.125, 0.0],
            weight: 0.75,
        },
    ]
}

fn assert_identical(a: &Run, b: &Run, label: &str) {
    let (ar, br) = (&a.outcome.result, &b.outcome.result);
    assert_eq!(a.outcome.converged, b.outcome.converged, "{label}");
    assert_eq!(
        ar.energy.total_hartree().to_bits(),
        br.energy.total_hartree().to_bits(),
        "{label}"
    );
    for (x, y) in [
        (ar.energy.hartree, br.energy.hartree),
        (ar.energy.xc, br.energy.xc),
        (ar.energy.local, br.energy.local),
        (ar.energy.kinetic, br.energy.kinetic),
        (ar.energy.band_sum, br.energy.band_sum),
    ] {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}");
    }
    assert_eq!(ar.density.shape(), br.density.shape(), "{label}");
    assert_eq!(
        bits(ar.density.as_slice().unwrap()),
        bits(br.density.as_slice().unwrap()),
        "{label} density"
    );
    for (x, y) in ar.k_points.iter().zip(&br.k_points) {
        assert_eq!(bits(&x.solution.eigenvalues), bits(&y.solution.eigenvalues));
        assert_eq!(x.solution.eigenvectors, y.solution.eigenvectors, "{label}");
    }
    assert_eq!(a.records.len(), b.records.len(), "{label}");
}

/// Two cells (skewed, elongated), two atoms with NLCC (so the XC sampling
/// matters), two k points.
fn cases() -> Vec<(&'static str, Cell)> {
    vec![
        (
            "skewed",
            Cell::from_user_rows_bohr([[6.5, 0., 0.], [0.4, 6.8, 0.], [0., 0.3, 7.1]]).unwrap(),
        ),
        (
            "elongated",
            Cell::from_user_rows_bohr([[5., 0., 0.], [0., 5.2, 0.], [0., 0., 10.5]]).unwrap(),
        ),
    ]
}

#[test]
fn explicit_four_x_is_bit_identical_to_absent() {
    let pp = common::potential_with_atomic_start(2., 1.8, true, 161, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let atoms = [
        Atom::new("Xx", [0.13, 0.21, 0.32]),
        Atom::new("Xx", [0.61, 0.55, 0.71]),
    ];
    for (name, cell) in cases() {
        let base = ScfOptions {
            cutoff_hartree: 1.5,
            bands: Some(4),
            max_iterations: 60,
            ..Default::default()
        };
        let explicit = ScfOptions {
            density_cutoff_hartree: Some(6.0),
            ..base.clone()
        };
        assert!(!explicit.dual_grid_active());
        let serial = dft_engine::refscf::metric::Serial;
        let a = run_k(&cell, &atoms, &potentials, &base, &points(), &serial).unwrap();
        let b = run_k(&cell, &atoms, &potentials, &explicit, &points(), &serial).unwrap();
        assert!(a.outcome.converged, "{name}");
        assert_identical(&a, &b, name);
        println!(
            "S2a identity {name}: E(4x absent) = E(4x explicit) = {:.15} Ha, grid {:?}",
            a.outcome.result.total_hartree(),
            a.outcome.result.density.shape()
        );
    }
}

#[test]
fn eight_x_dual_grid_converges_and_is_thread_independent() {
    let pp = common::potential_with_nlcc(true, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let atoms = [
        Atom::new("Xx", [0.13, 0.21, 0.32]),
        Atom::new("Xx", [0.61, 0.55, 0.71]),
    ];
    for (name, cell) in cases() {
        let single = ScfOptions {
            cutoff_hartree: 1.5,
            bands: Some(6),
            max_iterations: 80,
            ..Default::default()
        };
        let dual = ScfOptions {
            density_cutoff_hartree: Some(12.0),
            ..single.clone()
        };
        assert!(dual.dual_grid_active());
        let serial = dft_engine::refscf::metric::Serial;
        let s = run_k(&cell, &atoms, &potentials, &single, &points(), &serial).unwrap();
        let d = run_k(&cell, &atoms, &potentials, &dual, &points(), &serial).unwrap();
        assert!(
            s.outcome.converged && d.outcome.converged,
            "{name}: {}",
            d.exit_reason
        );
        let (sr, dr) = (&s.outcome.result, &d.outcome.result);
        // The delivered density lives on the dense grid and holds the charge.
        let (ns, nd) = (sr.density.len(), dr.density.len());
        assert!(
            nd > ns,
            "{name}: dense grid {:?} vs {:?}",
            dr.density.shape(),
            sr.density.shape()
        );
        assert!(
            (dr.charge - sr.charge).abs() <= 1e-10 * sr.charge,
            "{name}: charge {} vs {}",
            dr.charge,
            sr.charge
        );
        // Verification (fixed point) passes on the dual grid.
        if let Some(v) = &dr.verification {
            assert!(v.passed(), "{name}: dual-grid verification");
        }
        let de = dr.total_hartree() - sr.total_hartree();
        println!(
            "S2a {name}: E(4x) = {:.12} Ha grid {:?}; E(8x dual) = {:.12} Ha dense {:?}; dE = {de:.3e} Ha (XC {:.3e}, Hartree {:.3e}, local {:.3e}); maps {} / {}",
            sr.total_hartree(),
            sr.density.shape(),
            dr.total_hartree(),
            dr.density.shape(),
            dr.energy.xc - sr.energy.xc,
            dr.energy.hartree - sr.energy.hartree,
            dr.energy.local - sr.energy.local,
            s.records.len(),
            d.records.len()
        );
        // Density-cutoff effect only: small against the total (synthetic
        // NLCC fixture; the number is reported, the bound is loose).
        assert!(
            de.abs() < 1e-2 * sr.total_hartree().abs(),
            "{name}: dE {de}"
        );
        // Eigenvalues move only by the density-cutoff effect as well.
        let shift = sr.k_points[0].solution.eigenvalues[0] - dr.k_points[0].solution.eigenvalues[0];
        println!("S2a {name}: lowest eigenvalue shift {shift:.3e} Ha");
        // Thread-count independence (bitwise).
        let threaded = ScfOptions {
            threads: 2,
            ..dual.clone()
        };
        let t = run_k(&cell, &atoms, &potentials, &threaded, &points(), &serial).unwrap();
        assert_identical(&d, &t, &format!("{name} threads 1 vs 2"));
        // Simulated ranks: same problem on 2 ranks (reported; the MPI gate
        // with bit identity per fixed rank count runs on dev08).
        let parallel = dft_mpi::simulate(2, |comm| {
            run_k(&cell, &atoms, &potentials, &dual, &points(), comm)
                .map(|r| (r.outcome.converged, r.outcome.result.total_hartree()))
                .unwrap()
        });
        let diff = (parallel[0].1 - dr.total_hartree()).abs();
        println!("S2a {name}: P=2 simulated E diff vs serial {diff:.3e} Ha");
        assert!(
            parallel
                .iter()
                .all(|p| p.0 && p.1.to_bits() == parallel[0].1.to_bits())
        );
        assert!(diff <= 1e-9, "{name}: P=2 vs serial {diff:e}");
    }
}

#[test]
fn dual_grid_fails_closed_where_unsupported() {
    let pp = common::potential_with_atomic_start(2., 1.8, true, 161, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let atoms = [Atom::new("Xx", [0.13, 0.21, 0.32])];
    let cell = Cell::from_user_rows_bohr([[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]).unwrap();
    let serial = dft_engine::refscf::metric::Serial;
    let base = ScfOptions {
        cutoff_hartree: 1.5,
        bands: Some(2),
        max_iterations: 5,
        ..Default::default()
    };
    let message =
        |options: ScfOptions| match run_k(&cell, &atoms, &potentials, &options, &points(), &serial)
        {
            Err(e) => e.to_string(),
            Ok(_) => "accepted".into(),
        };
    // Below 4x: named error.
    let low = message(ScfOptions {
        density_cutoff_hartree: Some(5.9),
        ..base.clone()
    });
    assert!(
        low.contains("ecutrho_ry must be >= 4 * basis.ecutwfc_ry"),
        "{low}"
    );
    // Strict reference path: rejected.
    let strict = message(ScfOptions {
        density_cutoff_hartree: Some(12.0),
        cutoff_hartree: 1.5,
        bands: Some(2),
        ..ScfOptions::strict_reference()
    });
    assert!(strict.contains("dual density grid"), "{strict}");
    // Smooth grid above the dense grid: named error.
    let big = message(ScfOptions {
        density_cutoff_hartree: Some(12.0),
        smooth_grid_override: Some([40, 40, 40]),
        ..base.clone()
    });
    assert!(big.contains("smooth_fft_grid"), "{big}");
    // Real Gamma start: complex k path only.
    let gamma = dft_engine::refstart::start(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &ScfOptions {
                density_cutoff_hartree: Some(12.0),
                ..base.clone()
            },
        },
        &serial,
    );
    assert!(
        gamma
            .err()
            .is_some_and(|e| e.to_string().contains("complex k path")),
    );
}

/// The spin/FD (electronic) driver on the dual grid: Fermi-Dirac and a fixed
/// collinear spin sector, explicit 4x bit-identical to absent, 8x converged,
/// and P = 2 with k pools (pooled potential gather and density exchange on
/// the smooth layout) within the standard class of P = 1.
#[test]
fn electronic_driver_dual_grid() {
    use dft_engine::{
        Functional, GammaReal, StandardProfile, Verification,
        collinear::SpinSector,
        refscf::electronic::{self, Policy},
    };
    use dft_numerics::switches::RunConfig;
    let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [0.2, 5., 0.], [0., 0.1, 5.]]).unwrap();
    let atoms = [Atom::new("Xx", [0.13, 0.21, 0.32])];
    let points = dft_geometry::kpoints::monkhorst_pack([2, 1, 1], [0.5, 0., 0.]).unwrap();
    for spin in [false, true] {
        let pp = common::potential_with_atomic_start(
            1.,
            1.8,
            true,
            161,
            if spin { "SLA PW" } else { "SLA PZ" },
        );
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let base = ScfOptions {
            cutoff_hartree: 4.,
            functional: if spin {
                Functional::LdaPw
            } else {
                Functional::LdaPz
            },
            bands: Some(4),
            max_iterations: 100,
            verification: Verification::Off,
            gamma_real: GammaReal::Off,
            standard: Some(StandardProfile { threshold_ha: 5e-9 }),
            ..ScfOptions::strict_reference()
        };
        let policy = if spin {
            Policy::FixedSpin(SpinSector {
                n_up: 1,
                n_down: 0,
                axis_cartesian: [0., 0., 1.],
                initial_moment_seed: Some(0.3),
            })
        } else {
            Policy::FermiDirac {
                theta_ha: 0.01,
                band_cap: 4,
            }
        };
        let run = |p: usize, density: Option<f64>| {
            let options = ScfOptions {
                density_cutoff_hartree: density,
                ..base.clone()
            };
            dft_mpi::simulate(p, |comm| {
                let pools = if p == 1 { "off" } else { "on" };
                let config = RunConfig::from_pairs(&[("refscf_k_pools", pools)]).unwrap();
                let _scope = config.enter();
                let r = electronic::run_with(
                    StartInput {
                        cell: &cell,
                        atoms: &atoms,
                        potentials: &potentials,
                        options: &options,
                    },
                    Profile::default(),
                    &points,
                    policy.clone(),
                    comm,
                )
                .unwrap();
                let bits: Vec<u64> = r
                    .density
                    .iter()
                    .flat_map(|d| bits(d.as_slice().unwrap()))
                    .collect();
                (
                    r.converged,
                    r.thermodynamics.free_energy_ha,
                    r.density[0].shape().to_vec(),
                    bits,
                )
            })
            .swap_remove(0)
        };
        let absent = run(1, None);
        let explicit = run(1, Some(16.));
        assert_eq!(
            absent.1.to_bits(),
            explicit.1.to_bits(),
            "spin {spin}: 4x explicit"
        );
        assert_eq!(absent.3, explicit.3, "spin {spin}: 4x density bits");
        let dual = run(1, Some(32.));
        let pooled = run(2, Some(32.));
        assert!(absent.0 && dual.0 && pooled.0, "spin {spin}");
        println!(
            "S2a electronic spin={spin}: F(4x) = {:.12} Ha grid {:?}; F(8x dual) = {:.12} Ha dense {:?}; dF = {:.3e}; P=2 pooled diff {:.3e} Ha",
            absent.1,
            absent.2,
            dual.1,
            dual.2,
            dual.1 - absent.1,
            (pooled.1 - dual.1).abs()
        );
        assert!(dual.2.iter().product::<usize>() > absent.2.iter().product::<usize>());
        assert!((pooled.1 - dual.1).abs() <= 5e-9, "spin {spin}: pooled P=2");
    }
}
