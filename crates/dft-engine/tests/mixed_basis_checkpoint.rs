//! S4b engine tests: bit-identical exact-continuation checkpoint v2 save/restore
//! for PW+AO mixed-basis SCF (fixed-occupation, Fermi-Dirac, simulated multi-rank
//! MPI, and integrity/config-mismatch rejection).
#[allow(dead_code)]
mod common;

use dft_engine::{
    Functional, GammaReal, MixedBasisConfig, ScfOptions, SpeciesPotential, StartDensity,
    StartWavefunctions,
    refscf::{
        api::{Request, solve, stepper},
        checkpoint::Identity,
        electronic::Policy,
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::Collective;
use std::sync::Arc;

fn test_identity(ranks: usize) -> Identity {
    Identity {
        input_sha256: "a".repeat(64),
        upf_sha256: vec!["b".repeat(64)],
        binary_sha256: "c".repeat(64),
        platform: "test-host".into(),
        threads: 1,
        ranks,
    }
}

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
    cfg.dense_solver_max_dim = 0; // force Davidson path
    ScfOptions {
        functional: Functional::Pbe,
        cutoff_hartree: 2.0,
        bands: Some(6),
        gamma_real: GammaReal::Off,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        standard: Some(dft_engine::StandardProfile { threshold_ha: 5e-9 }),
        max_iterations: 100,
        mixed_basis: Some(Box::new(cfg)),
        ..ScfOptions::default()
    }
}

#[test]
fn pwao_fixed_occupation_checkpoint_restart_is_bit_identical() {
    let pp = common::potential_with_nlcc(true, "SLA PW PBX PBC");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let cell = skewed_cell();
    let atoms = two_atoms();
    let opts = mb_options();
    let points = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.4,
        },
        KPoint {
            fractional: [0.25, -0.125, 0.1],
            weight: 0.6,
        },
    ];
    let profile = Profile::from_standard_ha(5e-9).unwrap();
    let mk_input = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
    };

    // Uninterrupted reference run.
    let direct = solve(mk_input(), Request::new(profile, points.clone()))
        .unwrap()
        .run
        .into_scalar()
        .unwrap()
        .outcome
        .result;
    assert!(direct.verification.as_ref().unwrap().passed());
    assert!(
        direct.history.len() > 3,
        "need > 3 iterations to test mid-SCF checkpoint"
    );

    // Step to iteration 3, save v2 checkpoint, restore into a fresh stepper, finish.
    let id = test_identity(1);
    let mut s1 = stepper(mk_input(), Request::new(profile, points.clone()));
    s1.initialize().unwrap();
    for expected_iter in 1..=3 {
        let rep = s1.step().unwrap();
        assert_eq!(rep.iteration, expected_iter);
        assert!(rep.safe_point);
        assert!(!s1.is_done());
    }
    let cp = s1.checkpoint(id.clone(), 0).unwrap();
    assert_eq!(cp.iteration, 3);
    drop(s1);

    let mut s2 = stepper(mk_input(), Request::new(profile, points.clone()));
    s2.restore(&cp, &id, 0).unwrap();
    let resumed = s2
        .run_to_end()
        .unwrap()
        .run
        .into_scalar()
        .unwrap()
        .outcome
        .result;

    assert_eq!(
        direct.total_hartree().to_bits(),
        resumed.total_hartree().to_bits(),
        "total energy bits must match exactly"
    );
    assert_eq!(direct.history.len(), resumed.history.len());
    assert_eq!(
        direct.density.as_slice().unwrap(),
        resumed.density.as_slice().unwrap()
    );

    // Negative check: mismatched ecut_aug_ha must be rejected on restore.
    let mut wrong_opts = opts.clone();
    wrong_opts.mixed_basis.as_deref_mut().unwrap().ecut_aug_ha = 5.0;
    let mut s_bad = stepper(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &wrong_opts,
        },
        Request::new(profile, points),
    );
    assert!(
        s_bad.restore(&cp, &id, 0).is_err(),
        "mismatched ecut_aug_ha must fail checkpoint restore"
    );
}

#[test]
fn pwao_fermi_dirac_checkpoint_restart_is_bit_identical() {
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
    let profile = Profile::from_standard_ha(5e-9).unwrap();
    let mk_req = || {
        let mut r = Request::new(profile, points.clone());
        r.policy = Some(Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 8,
        });
        r
    };
    let mk_input = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
    };

    let direct = solve(mk_input(), mk_req())
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
    assert!(direct.converged && direct.verification.as_ref().unwrap().passed());
    assert!(direct.history.len() > 2);

    let id = test_identity(1);
    let mut s1 = stepper(mk_input(), mk_req());
    s1.initialize().unwrap();
    for _ in 0..2 {
        let rep = s1.step().unwrap();
        assert!(rep.safe_point);
        assert!(!s1.is_done());
    }
    let cp = s1.checkpoint(id.clone(), 0).unwrap();
    drop(s1);

    let mut s2 = stepper(mk_input(), mk_req());
    s2.restore(&cp, &id, 0).unwrap();
    let resumed = s2.run_to_end().unwrap().run.into_electronic().unwrap();

    assert_eq!(
        direct.energy.total_hartree().to_bits(),
        resumed.energy.total_hartree().to_bits()
    );
    assert_eq!(
        direct.thermodynamics.free_energy_ha.to_bits(),
        resumed.thermodynamics.free_energy_ha.to_bits()
    );
    assert_eq!(direct.history.len(), resumed.history.len());
    assert_eq!(
        direct.density[0].as_slice().unwrap(),
        resumed.density[0].as_slice().unwrap()
    );
}

#[test]
fn pwao_simulated_mpi_two_rank_checkpoint_restart_is_bit_identical() {
    let pp = common::potential_with_nlcc(true, "SLA PW PBX PBC");
    let cell = skewed_cell();
    let atoms = two_atoms();
    let opts = mb_options();
    let points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let profile = Profile::from_standard_ha(5e-9).unwrap();

    let results = dft_mpi::simulate(2, |comm| {
        let rank = comm.rank();
        dft_engine::parallel::set_communicator(Some(Arc::new(comm.clone())));
        let species = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let mk_input = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        };
        let direct = solve(mk_input(), Request::new(profile, points.clone()))
            .unwrap()
            .run
            .into_scalar()
            .unwrap()
            .outcome
            .result;

        let id = test_identity(2);
        let mut s1 = stepper(mk_input(), Request::new(profile, points.clone()));
        s1.initialize().unwrap();
        for _ in 0..2 {
            let rep = s1.step().unwrap();
            assert!(!s1.is_done() && rep.safe_point);
        }
        let cp = s1.checkpoint(id.clone(), rank).unwrap();
        drop(s1);

        let mut s2 = stepper(mk_input(), Request::new(profile, points.clone()));
        s2.restore(&cp, &id, rank).unwrap();
        let resumed = s2
            .run_to_end()
            .unwrap()
            .run
            .into_scalar()
            .unwrap()
            .outcome
            .result;
        dft_engine::parallel::set_communicator(None);

        assert_eq!(
            direct.total_hartree().to_bits(),
            resumed.total_hartree().to_bits(),
            "rank {rank}: energy bits must match"
        );
        assert_eq!(direct.history.len(), resumed.history.len());
        for (i, (hd, hr)) in direct.history.iter().zip(&resumed.history).enumerate() {
            assert_eq!(
                hd.energy.total_hartree().to_bits(),
                hr.energy.total_hartree().to_bits(),
                "rank {rank} iter {i}: history energy bits mismatch"
            );
            assert_eq!(
                hd.density_residual.to_bits(),
                hr.density_residual.to_bits(),
                "rank {rank} iter {i}: history density residual bits mismatch"
            );
        }
        assert_eq!(
            direct.density.as_slice().unwrap(),
            resumed.density.as_slice().unwrap()
        );
        for (ik, (kd, kr)) in direct.k_points.iter().zip(&resumed.k_points).enumerate() {
            assert_eq!(
                kd.solution.eigenvectors.as_slice(),
                kr.solution.eigenvectors.as_slice(),
                "rank {rank} k={ik}: orbital bits mismatch"
            );
        }
        direct.total_hartree().to_bits()
    });
    assert_eq!(results[0], results[1]);
}

#[test]
#[ignore = "run under real Open MPI with: mpirun -np 2 <bin> --ignored --test-threads=1 pwao_real_openmpi_two_rank_checkpoint_restart_history_and_hashes -- --nocapture"]
fn pwao_real_openmpi_two_rank_checkpoint_restart_history_and_hashes() {
    let universe = dft_mpi::Universe::init().expect("MPI_Init");
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();
    assert_eq!(size, 2, "this real Open MPI test requires exactly 2 ranks");

    let pp = common::potential_with_nlcc(true, "SLA PW PBX PBC");
    let cell = skewed_cell();
    let atoms = two_atoms();
    let opts = mb_options();
    let points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let profile = Profile::from_standard_ha(5e-9).unwrap();

    dft_engine::parallel::set_communicator(Some(Arc::new(world)));
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let mk_input = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
    };

    let direct = solve(mk_input(), Request::new(profile, points.clone()))
        .unwrap()
        .run
        .into_scalar()
        .unwrap()
        .outcome
        .result;

    let id = test_identity(size);
    let mut s1 = stepper(mk_input(), Request::new(profile, points.clone()));
    s1.initialize().unwrap();
    for _ in 0..3 {
        let rep = s1.step().unwrap();
        assert!(!s1.is_done() && rep.safe_point);
    }
    let cp = s1.checkpoint(id.clone(), rank).unwrap();
    drop(s1);

    let mut s2 = stepper(mk_input(), Request::new(profile, points.clone()));
    s2.restore(&cp, &id, rank).unwrap();
    let resumed = s2
        .run_to_end()
        .unwrap()
        .run
        .into_scalar()
        .unwrap()
        .outcome
        .result;
    dft_engine::parallel::set_communicator(None);

    assert_eq!(
        direct.total_hartree().to_bits(),
        resumed.total_hartree().to_bits()
    );
    assert_eq!(direct.history.len(), resumed.history.len());
    for (i, (hd, hr)) in direct.history.iter().zip(&resumed.history).enumerate() {
        assert_eq!(
            hd.energy.total_hartree().to_bits(),
            hr.energy.total_hartree().to_bits(),
            "rank {rank} iter {i}: energy bits mismatch"
        );
        assert_eq!(
            hd.density_residual.to_bits(),
            hr.density_residual.to_bits(),
            "rank {rank} iter {i}: density residual bits mismatch"
        );
    }
    assert_eq!(
        direct.density.as_slice().unwrap(),
        resumed.density.as_slice().unwrap()
    );
    for (ik, (kd, kr)) in direct.k_points.iter().zip(&resumed.k_points).enumerate() {
        assert_eq!(
            kd.solution.eigenvectors.as_slice(),
            kr.solution.eigenvectors.as_slice(),
            "rank {rank} k={ik}: orbitals mismatch"
        );
    }
    if rank == 0 {
        eprintln!(
            "PR172-OPENMPI-ENGINE np=2: energy_ha_bits={:#018x} iters={} exact_history_and_orbitals=PASS",
            direct.total_hartree().to_bits(),
            direct.history.len()
        );
    }
}
