//! S5 End-to-End PW + AO Analytic Stress & Frozen-Miller Strain Verification Suite (ADR 0065).
//!
//! Validates self-consistent frozen-Miller analytic stress (`sigma_total = sigma_HF + sigma_Pulay`)
//! against central finite differences of the total energy (and Fermi-Dirac free energy `F = E - TS`)
//! on skewed triclinic cells with non-Gamma k-points, PBE+NLCC, all three AO enrichment modes
//! (`Pswfc`, `PswfcRadialDeriv`, `ContractedGaussian`), Daleckii-Krein truncation correction vs
//! `FailClosed`, zero-AO pure-PW equivalence, and 2-rank simulated MPI parity.

#[allow(dead_code)]
mod common;

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    AoEnrichmentMode, Functional, GaussianShellSpec, MixedBasisConfig, TruncationForcePolicy,
    model::{
        GammaReal, ScfOptions, SpeciesPotential, StandardProfile, StartDensity, StartWavefunctions,
        Verification,
    },
    parallel,
    refscf::{
        api::{Derivatives, Request, Run, solve},
        electronic::Policy,
        profile::{Preconditioning, Profile},
    },
    refstart::StartInput,
    stress::StressResult,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::simulate;
use dft_numerics::switches::RunConfig;
use dft_physics::data::Hartree;
use dft_upf::Pseudopotential;
use std::sync::Arc;

struct SkewedPbeNlccDimer {
    cell: Cell,
    atoms: Vec<Atom>,
    pp_a: Pseudopotential,
    pp_b: Pseudopotential,
}

impl SkewedPbeNlccDimer {
    fn new() -> Self {
        let cell =
            Cell::from_user_rows_bohr([[6.4, 0.42, -0.18], [0.26, 6.7, 0.31], [-0.15, 0.22, 6.2]])
                .unwrap();
        let atoms = vec![
            Atom::new("Xa", [0.16, 0.24, 0.29]),
            Atom::new("Xb", [0.53, 0.58, 0.61]),
        ];
        // Synthetic NC potentials with PBE functional, NLCC core charge, and PP_PSWFC channels.
        let pp_a = common::potential_with_atomic_start(2.0, 0.70, true, 201, "SLA PW PBX PBC");
        let pp_b = common::potential_with_atomic_start(2.0, 0.90, true, 201, "SLA PW PBX PBC");
        Self {
            cell,
            atoms,
            pp_a,
            pp_b,
        }
    }

    fn species(&self) -> [SpeciesPotential<'_>; 2] {
        [
            SpeciesPotential {
                label: "Xa",
                potential: &self.pp_a,
            },
            SpeciesPotential {
                label: "Xb",
                potential: &self.pp_b,
            },
        ]
    }
}

fn test_run_config() -> RunConfig {
    RunConfig::from_pairs(&[("xc_screen_negative", "off")]).unwrap()
}

fn scf_profile(threshold_ha: f64) -> Profile {
    Profile {
        beta: 0.4,
        history: 8,
        threshold_ry: 2.0 * threshold_ha,
        preconditioning: Preconditioning::Plain,
    }
    .validate()
    .unwrap()
}

fn aug_grid_dims(cell: &Cell, ecut_aug_ha: f64) -> [usize; 3] {
    let db = PlaneWaveBasis::new(cell, Hartree(4.0 * ecut_aug_ha)).unwrap();
    FftGridSpec::new(&db, &db, None).unwrap().dims()
}

fn strain_cell(cell: &Cell, alpha: usize, beta: usize, eps: f64) -> Cell {
    let a = cell.lattice_columns_bohr();
    let mut strained = a;
    for col in 0..3 {
        strained[alpha][col] += eps * a[beta][col];
    }
    Cell::from_matrix_columns_bohr(strained).unwrap()
}

fn make_options(
    cutoff_hartree: f64,
    bands: usize,
    threshold_ha: f64,
    functional: Functional,
    grid_override: Option<[usize; 3]>,
    strain_reference: Option<&Cell>,
    mixed_basis: Option<MixedBasisConfig>,
) -> ScfOptions {
    ScfOptions {
        standard: Some(StandardProfile { threshold_ha }),
        verification: Verification::FixedPoint,
        cutoff_hartree,
        bands: Some(bands),
        gamma_real: GammaReal::Off,
        functional,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        grid_override,
        strain_reference: strain_reference.map(|c| Box::new(c.clone())),
        mixed_basis: mixed_basis.map(Box::new),
        max_iterations: 80,
        energy_tolerance: threshold_ha,
        density_tolerance: threshold_ha,
        eigen_tolerance: threshold_ha,
        ..ScfOptions::default()
    }
}

fn run_with_stress(
    cell: &Cell,
    atoms: &[Atom],
    species: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    points: Vec<KPoint>,
    policy: Option<Policy>,
    threshold_ha: f64,
) -> (f64, StressResult) {
    let _guard = test_run_config().enter();
    let input = StartInput {
        cell,
        atoms,
        potentials: species,
        options,
    };
    let mut req = Request::new(scf_profile(threshold_ha), points);
    req.policy = policy;
    req.derivatives = Derivatives {
        forces: false,
        stress: true,
        pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
        ..Derivatives::default()
    };
    let delivered = solve(input, req).expect("SCF + stress run must converge");
    let stress = delivered
        .derivatives
        .stress
        .expect("delivered stress missing");
    match delivered.run {
        Run::Scalar(s) => {
            assert!(s.outcome.converged, "scalar SCF did not converge");
            (s.outcome.result.total_hartree(), stress)
        }
        Run::Electronic(e) => {
            assert!(e.converged, "electronic SCF did not converge");
            (e.thermodynamics.free_energy_ha, stress)
        }
    }
}

fn run_energy_only(
    cell: &Cell,
    atoms: &[Atom],
    species: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    points: Vec<KPoint>,
    policy: Option<Policy>,
    threshold_ha: f64,
) -> f64 {
    let _guard = test_run_config().enter();
    let input = StartInput {
        cell,
        atoms,
        potentials: species,
        options,
    };
    let mut req = Request::new(scf_profile(threshold_ha), points);
    req.policy = policy;
    let delivered = solve(input, req).expect("strained SCF run must converge");
    match delivered.run {
        Run::Scalar(s) => {
            assert!(s.outcome.converged, "strained scalar SCF did not converge");
            s.outcome.result.total_hartree()
        }
        Run::Electronic(e) => {
            assert!(e.converged, "strained electronic SCF did not converge");
            e.thermodynamics.free_energy_ha
        }
    }
}

#[test]
fn s5_1_full_scf_analytic_stress_vs_central_fd_all_enrichments_pbe_nlcc() {
    let fix = SkewedPbeNlccDimer::new();
    let species = fix.species();
    let k_points = vec![KPoint {
        fractional: [0.15, -0.22, 0.31],
        weight: 1.0,
    }];
    let ecut_pw = 1.6;
    let ecut_aug = 3.2;
    let thresh = 1e-11;
    let eps = 1e-4;
    let dims = aug_grid_dims(&fix.cell, ecut_aug);
    let vol = fix.cell.volume_bohr3();

    let cases = [
        ("pswfc", MixedBasisConfig::new(ecut_aug)),
        (
            "pswfc_radial_deriv",
            MixedBasisConfig {
                enrichment: AoEnrichmentMode::PswfcRadialDeriv,
                ..MixedBasisConfig::new(ecut_aug)
            },
        ),
        (
            "contracted_gaussian",
            MixedBasisConfig {
                enrichment: AoEnrichmentMode::ContractedGaussian(vec![
                    GaussianShellSpec {
                        species: "Xa".into(),
                        l: 0,
                        alpha_bohr_inv2: 0.75,
                    },
                    GaussianShellSpec {
                        species: "Xa".into(),
                        l: 1,
                        alpha_bohr_inv2: 1.05,
                    },
                    GaussianShellSpec {
                        species: "Xb".into(),
                        l: 0,
                        alpha_bohr_inv2: 0.65,
                    },
                    GaussianShellSpec {
                        species: "Xb".into(),
                        l: 1,
                        alpha_bohr_inv2: 0.90,
                    },
                ]),
                ..MixedBasisConfig::new(ecut_aug)
            },
        ),
    ];

    for (label, mb_cfg) in &cases {
        let opts = make_options(
            ecut_pw,
            4,
            thresh,
            Functional::Pbe,
            Some(dims),
            None,
            Some(mb_cfg.clone()),
        );
        let (_, stress) = run_with_stress(
            &fix.cell,
            &fix.atoms,
            &species,
            &opts,
            k_points.clone(),
            None,
            thresh,
        );

        assert!(
            stress.antisymmetric_norm < 1e-11,
            "{label}: antisymmetric_norm = {:e}",
            stress.antisymmetric_norm
        );
        let pulay_tensor = stress
            .terms
            .iter()
            .find(|(name, _)| *name == "pulay")
            .expect("pulay stress term missing")
            .1;
        let pulay_norm = pulay_tensor
            .iter()
            .flatten()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!(
            pulay_norm > 1e-5,
            "{label}: expected non-trivial Pulay stress, got {pulay_norm:e}"
        );
        assert!(
            stress
                .ledger
                .iter()
                .any(|e| e.term_id == "pulay" && e.active && e.stress_available),
            "{label}: stress ledger must report pulay available"
        );

        // Verify all 6 independent strain components (3 diagonal + 3 shear) via frozen-Miller FD.
        let mut max_err = 0.0_f64;
        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let cp = strain_cell(&fix.cell, a, b, eps);
            let cm = strain_cell(&fix.cell, a, b, -eps);
            let opts_s = make_options(
                ecut_pw,
                4,
                thresh,
                Functional::Pbe,
                Some(dims),
                Some(&fix.cell),
                Some(mb_cfg.clone()),
            );
            let ep = run_energy_only(
                &cp,
                &fix.atoms,
                &species,
                &opts_s,
                k_points.clone(),
                None,
                thresh,
            );
            let em = run_energy_only(
                &cm,
                &fix.atoms,
                &species,
                &opts_s,
                k_points.clone(),
                None,
                thresh,
            );
            let fd = (ep - em) / (2.0 * eps * vol);
            let err = (stress.values[a][b] - fd).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-7,
                "{label} ({a},{b}): analytic={:.10e} fd={:.10e} err={err:e} (pulay={:.6e})",
                stress.values[a][b],
                fd,
                pulay_tensor[a][b]
            );
        }
        eprintln!(
            "PR175-S5_1 {label} (non-Gamma k=[0.1,-0.2,0.15]): max_fd_err={max_err:.3e} Ha/Bohr^3, pulay_norm={pulay_norm:.3e}, antisym={:.3e}",
            stress.antisymmetric_norm
        );
    }
}

#[test]
fn s5_2_fermi_dirac_free_energy_stress_vs_central_fd() {
    let fix = SkewedPbeNlccDimer::new();
    let species = fix.species();
    let k_points = vec![KPoint {
        fractional: [0.1, 0.2, -0.15],
        weight: 1.0,
    }];
    let ecut_pw = 1.6;
    let ecut_aug = 3.2;
    let thresh = 1e-11;
    let eps = 1e-4;
    let dims = aug_grid_dims(&fix.cell, ecut_aug);
    let vol = fix.cell.volume_bohr3();

    let mb_cfg = MixedBasisConfig {
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let policy = Some(Policy::FermiDirac {
        theta_ha: 0.02,
        band_cap: 6,
    });
    let opts = make_options(
        ecut_pw,
        6,
        thresh,
        Functional::Pbe,
        Some(dims),
        None,
        Some(mb_cfg.clone()),
    );
    let (_, stress) = run_with_stress(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts,
        k_points.clone(),
        policy.clone(),
        thresh,
    );
    assert!(
        stress.antisymmetric_norm < 1e-11,
        "Fermi-Dirac antisymmetric_norm = {:e}",
        stress.antisymmetric_norm
    );

    let opts_s = make_options(
        ecut_pw,
        6,
        thresh,
        Functional::Pbe,
        Some(dims),
        Some(&fix.cell),
        Some(mb_cfg),
    );
    let mut max_fd_err = 0.0_f64;
    for (a, b) in [(0, 0), (1, 2)] {
        let cp = strain_cell(&fix.cell, a, b, eps);
        let cm = strain_cell(&fix.cell, a, b, -eps);
        let fp = run_energy_only(
            &cp,
            &fix.atoms,
            &species,
            &opts_s,
            k_points.clone(),
            policy.clone(),
            thresh,
        );
        let fm = run_energy_only(
            &cm,
            &fix.atoms,
            &species,
            &opts_s,
            k_points.clone(),
            policy.clone(),
            thresh,
        );
        let fd = (fp - fm) / (2.0 * eps * vol);
        let err = (stress.values[a][b] - fd).abs();
        max_fd_err = max_fd_err.max(err);
        assert!(
            err < 1e-7,
            "Fermi-Dirac stress ({a},{b}): analytic={:.10e} fd={:.10e} err={err:e}",
            stress.values[a][b],
            fd
        );
    }
    eprintln!(
        "PR175-S5_2 Fermi-Dirac (non-Gamma k=[0.1,0.2,-0.15]): max_fd_err={max_fd_err:.3e} Ha/Bohr^3, antisym={:.3e}",
        stress.antisymmetric_norm
    );
}

#[test]
fn s5_3_daleckii_krein_truncated_scf_stress_vs_central_fd_and_fail_closed() {
    let fix = SkewedPbeNlccDimer::new();
    let species = fix.species();
    let k_points = vec![KPoint {
        fractional: [0.12, -0.19, 0.25],
        weight: 1.0,
    }];
    let ecut_pw = 1.6;
    let ecut_aug = 3.2;
    let thresh = 1e-11;
    let eps = 1e-4;
    let dims = aug_grid_dims(&fix.cell, ecut_aug);
    let vol = fix.cell.volume_bohr3();

    // Probe the Gram spectrum to pick a clean gap that drops >= 1 non-null AO complement mode.
    let basis_pw =
        PlaneWaveBasis::at_k(&fix.cell, Hartree(ecut_pw), k_points[0].fractional).unwrap();
    let basis_aug =
        PlaneWaveBasis::at_k(&fix.cell, Hartree(ecut_aug), k_points[0].fractional).unwrap();
    let mb_sp: Vec<_> = species
        .iter()
        .map(|s| dft_physics::mixed_basis::MixedBasisSpecies {
            label: s.label,
            potential: s.potential,
        })
        .collect();
    let probe_cfg = MixedBasisConfig {
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        overlap_threshold: 1e-12,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let probe_space = dft_physics::mixed_basis::MixedBasisSpace::new(
        &fix.cell, &basis_pw, &basis_aug, &fix.atoms, &mb_sp, &probe_cfg,
    )
    .unwrap();
    let eigs = probe_space.eigs_all();
    let split = (1..eigs.len() - 1)
        .max_by(|&i, &j| {
            let gi = (eigs[i] - eigs[i - 1]) / eigs[i].max(1e-16);
            let gj = (eigs[j] - eigs[j - 1]) / eigs[j].max(1e-16);
            gi.partial_cmp(&gj).unwrap()
        })
        .unwrap();
    let overlap_threshold = 0.5 * (eigs[split - 1] + eigs[split]);

    // 1. FailClosed must reject truncated stress cleanly.
    let cfg_fail = MixedBasisConfig {
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        overlap_threshold,
        truncation_force_policy: TruncationForcePolicy::FailClosed,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let opts_fail = make_options(
        ecut_pw,
        4,
        thresh,
        Functional::Pbe,
        Some(dims),
        None,
        Some(cfg_fail),
    );
    {
        let _guard = test_run_config().enter();
        let input = StartInput {
            cell: &fix.cell,
            atoms: &fix.atoms,
            potentials: &species,
            options: &opts_fail,
        };
        let mut req = Request::new(scf_profile(thresh), k_points.clone());
        req.derivatives.stress = true;
        let err = solve(input, req)
            .err()
            .expect("FailClosed must reject truncated mixed_basis stress")
            .to_string();
        assert!(
            err.contains("fail_closed") || err.contains("truncated"),
            "unexpected FailClosed error: {err}"
        );
    }

    // 2. ExactDaleckiiKrein must match full-SCF frozen-Miller central FD.
    let cfg_dk = MixedBasisConfig {
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        overlap_threshold,
        truncation_force_policy: TruncationForcePolicy::ExactDaleckiiKrein,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let opts_dk = make_options(
        ecut_pw,
        4,
        thresh,
        Functional::Pbe,
        Some(dims),
        None,
        Some(cfg_dk.clone()),
    );
    let (_, stress) = run_with_stress(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_dk,
        k_points.clone(),
        None,
        thresh,
    );
    assert!(
        stress.antisymmetric_norm < 1e-11,
        "Daleckii-Krein antisymmetric_norm = {:e}",
        stress.antisymmetric_norm
    );

    let opts_dk_s = make_options(
        ecut_pw,
        4,
        thresh,
        Functional::Pbe,
        Some(dims),
        Some(&fix.cell),
        Some(cfg_dk),
    );
    for (a, b) in [(0, 0), (0, 1)] {
        let cp = strain_cell(&fix.cell, a, b, eps);
        let cm = strain_cell(&fix.cell, a, b, -eps);
        let ep = run_energy_only(
            &cp,
            &fix.atoms,
            &species,
            &opts_dk_s,
            k_points.clone(),
            None,
            thresh,
        );
        let em = run_energy_only(
            &cm,
            &fix.atoms,
            &species,
            &opts_dk_s,
            k_points.clone(),
            None,
            thresh,
        );
        let fd = (ep - em) / (2.0 * eps * vol);
        let err = (stress.values[a][b] - fd).abs();
        assert!(
            err < 1e-7,
            "Daleckii-Krein full-SCF stress ({a},{b}): analytic={:.10e} fd={:.10e} err={err:e}",
            stress.values[a][b],
            fd
        );
    }
}

#[test]
fn s5_4_zero_ao_matches_pure_pw_and_mpi_parity() {
    let fix = SkewedPbeNlccDimer::new();
    let species = fix.species();
    let k_points = vec![KPoint {
        fractional: [0.1, -0.15, 0.2],
        weight: 1.0,
    }];
    let ecut_pw = 1.6;
    let ecut_aug = 3.2;
    let thresh = 1e-11;
    let dims = aug_grid_dims(&fix.cell, ecut_aug);

    // Part A: Zero-AO mixed_basis stress == pure-PW stress (same density sphere) with exact zero Pulay term.
    let pp_smooth_a = common::potential_with_atomic_start(2.0, 1.15, true, 201, "SLA PZ");
    let pp_smooth_b = common::potential_with_atomic_start(2.0, 1.25, true, 201, "SLA PZ");
    let sp_smooth = [
        SpeciesPotential {
            label: "Xa",
            potential: &pp_smooth_a,
        },
        SpeciesPotential {
            label: "Xb",
            potential: &pp_smooth_b,
        },
    ];
    let ecut_zero_pw = 2.4;
    let ecut_zero_aug = 2.40001;
    let thresh_zero = 1e-16;
    let dims_zero = aug_grid_dims(&fix.cell, ecut_zero_aug);
    let opts_pw = make_options(
        ecut_zero_pw,
        4,
        thresh_zero,
        Functional::LdaPz,
        Some(dims_zero),
        None,
        None,
    );
    let (e_pw, s_pw) = run_with_stress(
        &fix.cell,
        &fix.atoms,
        &sp_smooth,
        &opts_pw,
        k_points.clone(),
        None,
        thresh_zero,
    );
    let mb_zero = MixedBasisConfig {
        species_filter: Some(vec![]),
        ..MixedBasisConfig::new(ecut_zero_aug)
    };
    let opts_zero = make_options(
        ecut_zero_pw,
        4,
        thresh_zero,
        Functional::LdaPz,
        Some(dims_zero),
        None,
        Some(mb_zero),
    );
    let (e_zero, s_zero) = run_with_stress(
        &fix.cell,
        &fix.atoms,
        &sp_smooth,
        &opts_zero,
        k_points.clone(),
        None,
        thresh_zero,
    );
    assert!(
        (e_pw - e_zero).abs() < 1e-11,
        "zero-AO vs pure-PW energy mismatch: {:e}",
        (e_pw - e_zero).abs()
    );
    let pulay_zero = s_zero
        .terms
        .iter()
        .find(|(name, _)| *name == "pulay")
        .unwrap()
        .1;
    for (a, row) in pulay_zero.iter().enumerate() {
        for (b, &p_ab) in row.iter().enumerate() {
            assert_eq!(p_ab, 0.0, "zero-AO Pulay stress must be 0");
            assert!(
                (s_pw.values[a][b] - s_zero.values[a][b]).abs() < 1e-10,
                "zero-AO vs pure-PW stress ({a},{b}) mismatch: pw={} zero={}",
                s_pw.values[a][b],
                s_zero.values[a][b]
            );
        }
    }

    // Part B: 2-rank simulated MPI parity with serial for active PW+AO stress.
    let mb_active = MixedBasisConfig {
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let opts_active = make_options(
        ecut_pw,
        4,
        thresh,
        Functional::Pbe,
        Some(dims),
        None,
        Some(mb_active),
    );
    let (e_ser, s_ser) = run_with_stress(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_active,
        k_points.clone(),
        None,
        thresh,
    );
    let pulay_ser = s_ser
        .terms
        .iter()
        .find(|(name, _)| *name == "pulay")
        .unwrap()
        .1;

    let mpi_results = simulate(2, |comm| {
        parallel::set_communicator(Some(Arc::new(comm.clone())));
        let (e_mpi, s_mpi) = run_with_stress(
            &fix.cell,
            &fix.atoms,
            &species,
            &opts_active,
            k_points.clone(),
            None,
            thresh,
        );
        parallel::set_communicator(None);
        let p_mpi = s_mpi
            .terms
            .iter()
            .find(|(name, _)| *name == "pulay")
            .unwrap()
            .1;
        (e_mpi, s_mpi.values, p_mpi)
    });
    for (rank, (e_mpi, v_mpi, p_mpi)) in mpi_results.into_iter().enumerate() {
        assert!(
            (e_ser - e_mpi).abs() < 1e-12,
            "rank {rank} energy mismatch: {:e}",
            (e_ser - e_mpi).abs()
        );
        for (a, row) in s_ser.values.iter().enumerate() {
            for (b, &s_ab) in row.iter().enumerate() {
                assert!(
                    (s_ab - v_mpi[a][b]).abs() < 1e-11,
                    "rank {rank} total stress ({a},{b}) mismatch"
                );
                assert!(
                    (pulay_ser[a][b] - p_mpi[a][b]).abs() < 1e-11,
                    "rank {rank} pulay stress ({a},{b}) mismatch"
                );
            }
        }
    }
}

#[test]
fn s5_5_auto_symmetry_hydrostatic_strain_fd_and_ibz_parity() {
    // Diamond-FCC primitive cell (Fd-3m, 48 ops): symmetry=auto promotes 15^3 -> 16^3
    // and reduces 2x2x2 Gamma-centered mesh 8 -> 3 IBZ k-points.
    let half_a = 5.13;
    let cell = Cell::from_user_rows_bohr([
        [0.0, half_a, half_a],
        [half_a, 0.0, half_a],
        [half_a, half_a, 0.0],
    ])
    .unwrap();
    let atoms = vec![
        Atom::new("He", [0.0, 0.0, 0.0]),
        Atom::new("He", [0.25, 0.25, 0.25]),
    ];
    let pp = {
        let fmt_arr = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let points = 161usize;
        let z = 2.0_f64;
        let rc = 0.75_f64;
        let end = 12.0_f64;
        let r0 = 0.02_f64;
        let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
        let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
        let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
        let local: Vec<f64> = r
            .iter()
            .map(|&rv| {
                if rv == 0.0 {
                    -4.0 * z / (rc * std::f64::consts::PI.sqrt())
                } else {
                    -2.0 * z * dft_physics::data::erf(rv / rc) / rv
                }
            })
            .collect();
        let beta_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.4 * rv * rv).exp()).collect();
        let beta_p: Vec<f64> = r
            .iter()
            .map(|&rv| rv * rv * (-1.1 * rv * rv).exp())
            .collect();
        let chi_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.2 * rv * rv).exp()).collect();
        let chi_p: Vec<f64> = r
            .iter()
            .map(|&rv| rv * rv * (-0.9 * rv * rv).exp())
            .collect();
        let rhoatom: Vec<f64> = r
            .iter()
            .map(|&rv| 4.0 * std::f64::consts::PI * rv * rv * 0.25 * (-1.1 * rv * rv).exp())
            .collect();
        let nlcc: Vec<f64> = r.iter().map(|&rv| 0.08 * (-1.6 * rv * rv).exp()).collect();
        let xml = format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC S5 SYMMETRY STRESS TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="T" functional="PBE"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_NLCC>{}</PP_NLCC>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>1.8 0.0 0.0 2.4</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>
<PP_PSWFC>
<PP_CHI.1 l="0" label="1s" occupation="2">{}</PP_CHI.1>
<PP_CHI.2 l="1" label="2p" occupation="0">{}</PP_CHI.2>
</PP_PSWFC>
</UPF>"#,
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&nlcc),
            fmt_arr(&local),
            fmt_arr(&beta_s),
            fmt_arr(&beta_p),
            fmt_arr(&rhoatom),
            fmt_arr(&chi_s),
            fmt_arr(&chi_p),
        );
        dft_upf::parse_upf(&xml).unwrap()
    };
    let species = [SpeciesPotential {
        label: "He",
        potential: &pp,
    }];
    let full_k = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0]).unwrap();
    assert_eq!(full_k.len(), 8);

    let ecut_pw = 2.0;
    let ecut_aug = 4.5;
    let thresh = 1e-11;
    let mb_cfg = MixedBasisConfig {
        enrichment: AoEnrichmentMode::Pswfc,
        dense_solver_max_dim: 0,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let prepared =
        dft_engine::refscf::symmetry::Prepared::new(&cell, &atoms, &full_k, 1e-6, true).unwrap();
    assert_eq!(prepared.points().len(), 3);
    assert_eq!(prepared.operations(false).len(), 48);

    // 1. Auto-symmetry SCF + stress (automatic 15^3 -> 16^3 promotion).
    let mut opts_auto = make_options(
        ecut_pw,
        6,
        thresh,
        Functional::Pbe,
        None,
        None,
        Some(mb_cfg.clone()),
    );
    opts_auto.start_density = StartDensity::Uniform;
    let (e_auto, dims_auto, s_auto) = {
        let _guard = test_run_config().enter();
        let input = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_auto,
        };
        let mut req = Request::new(scf_profile(thresh), prepared.points().to_vec());
        req.symmetry = Some(prepared);
        req.derivatives = Derivatives {
            forces: false,
            stress: true,
            pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
            ..Derivatives::default()
        };
        let delivered = solve(input, req).expect("diamond-FCC auto-sym stress must succeed");
        let stress = delivered.derivatives.stress.expect("stress missing");
        let run = delivered.run.into_scalar().unwrap();
        assert!(run.outcome.converged);
        let dims: [usize; 3] = run.outcome.result.density.shape().try_into().unwrap();
        (run.outcome.result.total_hartree(), dims, stress)
    };
    assert_eq!(dims_auto, [16, 16, 16]);
    assert!(s_auto.antisymmetric_norm < 1e-11);

    // 2. Full-BZ control on matched 16^3 grid -> verify all 9 stress components agree.
    let mut opts_off16 = make_options(
        ecut_pw,
        6,
        thresh,
        Functional::Pbe,
        Some(dims_auto),
        None,
        Some(mb_cfg.clone()),
    );
    opts_off16.start_density = StartDensity::Uniform;
    let (e_off16, s_off16) = run_with_stress(
        &cell,
        &atoms,
        &species,
        &opts_off16,
        full_k.clone(),
        None,
        thresh,
    );
    assert!(
        (e_auto - e_off16).abs() < 1e-10,
        "e_auto={e_auto:.15e} e_off16={e_off16:.15e} diff={:e}",
        e_auto - e_off16
    );
    let mut max_sym_stress_diff = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            max_sym_stress_diff =
                max_sym_stress_diff.max((s_auto.values[a][b] - s_off16.values[a][b]).abs());
        }
    }
    assert!(
        max_sym_stress_diff < 1e-9,
        "diamond-FCC auto-sym vs full-BZ(16^3) stress mismatch: {max_sym_stress_diff:e}"
    );
    // Cubic isotropy check.
    assert!((s_auto.values[0][0] - s_auto.values[1][1]).abs() < 1e-12);
    assert!((s_auto.values[0][0] - s_auto.values[2][2]).abs() < 1e-12);
    assert!(s_auto.values[0][1].abs() < 1e-12);

    // 3. Symmetry-preserving hydrostatic strain A(eps) = (1 + eps) A frozen-Miller FD check:
    // dE/deps / Omega = tr(sigma) = sigma_xx + sigma_yy + sigma_zz.
    let eps = 1e-4;
    let scale_cell = |factor: f64| -> Cell {
        let a = cell.lattice_columns_bohr();
        let scaled = std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] * factor));
        Cell::from_matrix_columns_bohr(scaled).unwrap()
    };
    let cp = scale_cell(1.0 + eps);
    let cm = scale_cell(1.0 - eps);
    let run_sym_energy = |c_strained: &Cell| -> f64 {
        let _guard = test_run_config().enter();
        let prep_s =
            dft_engine::refscf::symmetry::Prepared::new(c_strained, &atoms, &full_k, 1e-6, true)
                .unwrap();
        let mut opts_s = make_options(
            ecut_pw,
            6,
            thresh,
            Functional::Pbe,
            Some(dims_auto),
            Some(&cell),
            Some(mb_cfg.clone()),
        );
        opts_s.start_density = StartDensity::Uniform;
        let input = StartInput {
            cell: c_strained,
            atoms: &atoms,
            potentials: &species,
            options: &opts_s,
        };
        let mut req = Request::new(scf_profile(thresh), prep_s.points().to_vec());
        req.symmetry = Some(prep_s);
        let del = solve(input, req).expect("strained symmetry SCF must converge");
        let run = del.run.into_scalar().unwrap();
        assert!(run.outcome.converged);
        run.outcome.result.total_hartree()
    };
    let ep = run_sym_energy(&cp);
    let em = run_sym_energy(&cm);
    let fd_trace = (ep - em) / (2.0 * eps * cell.volume_bohr3());
    let analytic_trace = s_auto.values[0][0] + s_auto.values[1][1] + s_auto.values[2][2];
    let trace_err = (analytic_trace - fd_trace).abs();
    assert!(
        trace_err < 1e-7,
        "diamond-FCC auto-sym hydrostatic stress trace mismatch: analytic={analytic_trace:.10e} fd={fd_trace:.10e} err={trace_err:e}"
    );
    eprintln!(
        "PR175-SYM-STRESS diamond-FCC 16^3 (3 IBZ k, 48 ops): max|S_auto-S_off16|={max_sym_stress_diff:.3e} Ha/Bohr^3, \
         hydrostatic_trace_analytic={analytic_trace:.10e} fd={fd_trace:.10e} |err|={trace_err:.3e} Ha/Bohr^3"
    );
}

#[test]
fn s5_6_radial_table_energy_only_gate_and_direct_quadrature_derivatives() {
    let fix = SkewedPbeNlccDimer::new();
    let species = fix.species();
    let ecut_pw = 1.6_f64;
    let ecut_aug = 3.2_f64;
    let thresh = 1e-11_f64;
    let dims = aug_grid_dims(&fix.cell, ecut_aug);
    let points = vec![
        KPoint {
            fractional: [0.1, -0.2, 0.15],
            weight: 0.5,
        },
        KPoint {
            fractional: [-0.25, 0.15, -0.1],
            weight: 0.5,
        },
    ];
    let mb_cfg = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::Pswfc,
        ..MixedBasisConfig::new(ecut_aug)
    };

    // 1. Multi-k energy-only request enables radial-table cache and matches direct quadrature energy.
    let opts_energy = make_options(
        ecut_pw,
        5,
        thresh,
        Functional::Pbe,
        Some(dims),
        None,
        Some(mb_cfg.clone()),
    );
    let del_energy = {
        let _guard = test_run_config().enter();
        solve(
            StartInput {
                cell: &fix.cell,
                atoms: &fix.atoms,
                potentials: &species,
                options: &opts_energy,
            },
            Request::new(scf_profile(thresh), points.clone()),
        )
        .expect("multi-k energy-only SCF must converge")
    };
    let mut run_energy = del_energy.run.into_scalar().unwrap();
    assert!(run_energy.outcome.converged);
    assert!(
        run_energy
            .outcome
            .result
            .mixed_basis
            .as_deref()
            .expect("mixed_basis result")
            .used_radial_cache,
        "multi-k Pswfc energy-only run must use radial_cache"
    );
    let e_table = run_energy.outcome.result.total_hartree();

    // Reusing an energy-only radial-table SCF state for forces or stress must fail closed.
    let stale_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_energy,
        electronic: dft_engine::ElectronicState::Fixed(&run_energy.outcome.result),
        density_floor: None,
        symmetry: &[],
    };
    let f_err = dft_engine::forces::forces(&stale_state)
        .expect_err("forces on energy-only radial-table SCF state must fail closed");
    assert!(
        f_err.to_string().contains("direct-quadrature SCF"),
        "unexpected force rejection: {f_err}"
    );
    let s_err = dft_engine::stress::frozen_stress(&stale_state)
        .expect_err("stress on energy-only radial-table SCF state must fail closed");
    assert!(
        s_err.to_string().contains("direct-quadrature SCF"),
        "unexpected stress rejection: {s_err}"
    );

    // 2. Forces / stress / strain_reference requests keep direct quadrature for both SCF and derivatives.
    let opts_deriv = make_options(
        ecut_pw,
        5,
        thresh,
        Functional::Pbe,
        Some(dims),
        Some(&fix.cell),
        Some(mb_cfg.clone()),
    );
    let mut req_deriv = Request::new(scf_profile(thresh), points.clone());
    req_deriv.derivatives = Derivatives {
        forces: true,
        stress: true,
        pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
        ..Derivatives::default()
    };
    let del_deriv = {
        let _guard = test_run_config().enter();
        solve(
            StartInput {
                cell: &fix.cell,
                atoms: &fix.atoms,
                potentials: &species,
                options: &opts_deriv,
            },
            req_deriv,
        )
        .expect("multi-k SCF+forces+stress must converge")
    };
    let s0 = del_deriv.derivatives.stress.expect("analytic stress");
    let mut run_deriv = del_deriv.run.into_scalar().unwrap();
    assert!(run_deriv.outcome.converged);
    assert!(
        !run_deriv
            .outcome
            .result
            .mixed_basis
            .as_deref()
            .expect("mixed_basis result")
            .used_radial_cache,
        "derivative request must use direct quadrature (used_radial_cache == false)"
    );
    assert!(
        s0.antisymmetric_norm < 1e-11,
        "direct-quadrature stress antisymmetry {:.3e} >= 1e-11",
        s0.antisymmetric_norm
    );
    let e_direct = run_deriv.outcome.result.total_hartree();
    assert!(
        (e_table - e_direct).abs() < 1e-11,
        "energy-only radial table must match direct quadrature: |dE|={:.3e}",
        (e_table - e_direct).abs()
    );

    // 3. Also verify forces-only (no strain_reference) disables radial_cache.
    let mut req_f = Request::new(scf_profile(thresh), points.clone());
    req_f.derivatives.forces = true;
    let del_f = {
        let _guard = test_run_config().enter();
        solve(
            StartInput {
                cell: &fix.cell,
                atoms: &fix.atoms,
                potentials: &species,
                options: &opts_energy,
            },
            req_f,
        )
        .expect("multi-k forces-only must converge")
    };
    assert!(
        !del_f
            .run
            .into_scalar()
            .unwrap()
            .outcome
            .result
            .mixed_basis
            .as_deref()
            .unwrap()
            .used_radial_cache,
        "forces-only request must keep direct quadrature"
    );

    // 4. Also verify strain_reference-only (no derivatives) disables radial_cache.
    let del_sr = {
        let _guard = test_run_config().enter();
        solve(
            StartInput {
                cell: &fix.cell,
                atoms: &fix.atoms,
                potentials: &species,
                options: &opts_deriv,
            },
            Request::new(scf_profile(thresh), points.clone()),
        )
        .expect("multi-k strain_reference SCF must converge")
    };
    assert!(
        !del_sr
            .run
            .into_scalar()
            .unwrap()
            .outcome
            .result
            .mixed_basis
            .as_deref()
            .unwrap()
            .used_radial_cache,
        "strain_reference request must keep direct quadrature"
    );

    // 5. Cached Fixed state with collinear native orbitals must reject on used_radial_cache
    //    BEFORE orbital extraction (unpolarized()).
    let unpol_blocks = run_energy
        .outcome
        .result
        .mixed_basis
        .as_deref()
        .unwrap()
        .orbitals_mixed
        .unpolarized()
        .unwrap()
        .to_vec();
    let collinear_orbitals = dft_engine::mixed_basis::MixedBasisOrbitals::from_collinear(
        unpol_blocks.clone(),
        unpol_blocks,
    )
    .unwrap();
    run_energy
        .outcome
        .result
        .mixed_basis
        .as_deref_mut()
        .unwrap()
        .orbitals_mixed = collinear_orbitals.clone();
    let stale_collinear_fixed = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_energy,
        electronic: dft_engine::ElectronicState::Fixed(&run_energy.outcome.result),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces::forces(&stale_collinear_fixed)
            .expect_err("cached Fixed forces must fail closed before orbital extraction")
            .to_string()
            .contains("direct-quadrature SCF")
    );
    assert!(
        dft_engine::stress::frozen_stress(&stale_collinear_fixed)
            .expect_err("cached Fixed stress must fail closed before orbital extraction")
            .to_string()
            .contains("direct-quadrature SCF")
    );

    // 6. Direct Fixed state succeeds for scalar forces & stress; mutating its native orbitals
    //    to collinear (with used_radial_cache == false) must reject on unpolarized().
    let direct_fixed_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_deriv,
        electronic: dft_engine::ElectronicState::Fixed(&run_deriv.outcome.result),
        density_floor: None,
        symmetry: &[],
    };
    dft_engine::forces::forces(&direct_fixed_state)
        .expect("direct Fixed forces must succeed on unpolarized state");
    let direct_fixed_stress = dft_engine::stress::frozen_stress(&direct_fixed_state)
        .expect("direct Fixed stress must succeed on unpolarized state");
    assert!(direct_fixed_stress.antisymmetric_norm < 1e-11);

    run_deriv
        .outcome
        .result
        .mixed_basis
        .as_deref_mut()
        .unwrap()
        .orbitals_mixed = collinear_orbitals.clone();
    let direct_collinear_fixed_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_deriv,
        electronic: dft_engine::ElectronicState::Fixed(&run_deriv.outcome.result),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces::forces(&direct_collinear_fixed_state)
            .expect_err("collinear Fixed orbitals must be rejected by scalar forces")
            .to_string()
            .contains("collinear native orbitals")
    );
    assert!(
        dft_engine::stress::frozen_stress(&direct_collinear_fixed_state)
            .expect_err("collinear Fixed orbitals must be rejected by scalar stress")
            .to_string()
            .contains("collinear native orbitals")
    );

    // 7. Reference (Fermi-Dirac) path: energy-only enables cache and rejects forces/stress
    //    before orbital extraction; direct Reference forces/stress succeed; collinear & 2-spin
    //    Reference states are rejected in the preserved guard order.
    let fd_policy = Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 5,
    };
    let mut req_fd_energy = Request::new(scf_profile(thresh), points.clone());
    req_fd_energy.policy = Some(fd_policy.clone());
    let del_fd_energy = {
        let _guard = test_run_config().enter();
        solve(
            StartInput {
                cell: &fix.cell,
                atoms: &fix.atoms,
                potentials: &species,
                options: &opts_energy,
            },
            req_fd_energy,
        )
        .expect("multi-k FD energy-only SCF must converge")
    };
    let mut ref_energy = del_fd_energy.run.into_electronic().unwrap();
    assert!(ref_energy.converged);
    assert!(
        ref_energy
            .mixed_basis
            .as_deref()
            .expect("FD mixed_basis result")
            .used_radial_cache,
        "multi-k Pswfc FD energy-only run must use radial_cache"
    );
    let ref_stale_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_energy,
        electronic: dft_engine::ElectronicState::Reference(&ref_energy),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces::forces(&ref_stale_state)
            .expect_err("cached Reference forces must fail closed")
            .to_string()
            .contains("direct-quadrature SCF")
    );
    assert!(
        dft_engine::stress::frozen_stress(&ref_stale_state)
            .expect_err("cached Reference stress must fail closed")
            .to_string()
            .contains("direct-quadrature SCF")
    );

    // Cached Reference state with collinear native orbitals still rejects on used_radial_cache
    // BEFORE orbital extraction (unpolarized()).
    ref_energy
        .mixed_basis
        .as_deref_mut()
        .unwrap()
        .orbitals_mixed = collinear_orbitals.clone();
    let ref_cached_collinear_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_energy,
        electronic: dft_engine::ElectronicState::Reference(&ref_energy),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces::forces(&ref_cached_collinear_state)
            .expect_err("cached Reference collinear forces must fail on cache check first")
            .to_string()
            .contains("direct-quadrature SCF")
    );
    assert!(
        dft_engine::stress::frozen_stress(&ref_cached_collinear_state)
            .expect_err("cached Reference collinear stress must fail on cache check first")
            .to_string()
            .contains("direct-quadrature SCF")
    );

    // Direct Reference (Fermi-Dirac) forces & stress succeed; collinear orbitals rejected on scalar path.
    let mut req_fd_deriv = Request::new(scf_profile(thresh), points);
    req_fd_deriv.policy = Some(fd_policy);
    req_fd_deriv.derivatives = Derivatives {
        forces: true,
        stress: true,
        pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
        ..Derivatives::default()
    };
    let del_fd_deriv = {
        let _guard = test_run_config().enter();
        solve(
            StartInput {
                cell: &fix.cell,
                atoms: &fix.atoms,
                potentials: &species,
                options: &opts_deriv,
            },
            req_fd_deriv,
        )
        .expect("multi-k FD SCF+forces+stress must converge")
    };
    assert!(del_fd_deriv.derivatives.forces.is_some());
    let s_fd = del_fd_deriv.derivatives.stress.expect("FD analytic stress");
    assert!(s_fd.antisymmetric_norm < 1e-11);
    let mut ref_deriv = del_fd_deriv.run.into_electronic().unwrap();
    assert!(
        !ref_deriv.mixed_basis.as_deref().unwrap().used_radial_cache,
        "FD derivative request must keep direct quadrature"
    );
    let direct_ref_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_deriv,
        electronic: dft_engine::ElectronicState::Reference(&ref_deriv),
        density_floor: None,
        symmetry: &[],
    };
    dft_engine::forces::forces(&direct_ref_state)
        .expect("direct Reference forces must succeed on unpolarized state");
    let direct_ref_stress = dft_engine::stress::frozen_stress(&direct_ref_state)
        .expect("direct Reference stress must succeed on unpolarized state");
    assert!(direct_ref_stress.antisymmetric_norm < 1e-11);

    ref_deriv.mixed_basis.as_deref_mut().unwrap().orbitals_mixed = collinear_orbitals;
    let ref_direct_collinear_state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_deriv,
        electronic: dft_engine::ElectronicState::Reference(&ref_deriv),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces::forces(&ref_direct_collinear_state)
            .expect_err("collinear Reference orbitals must be rejected by scalar forces")
            .to_string()
            .contains("collinear native orbitals")
    );
    assert!(
        dft_engine::stress::frozen_stress(&ref_direct_collinear_state)
            .expect_err("collinear Reference orbitals must be rejected by scalar stress")
            .to_string()
            .contains("collinear native orbitals")
    );
}

/// PR #203 verification on exact multi-k displaced MgO (`mgo_ao_90_180.toml`, 14 TR k-pts):
/// confirms energy-only multi-k Pswfc activates `radial_cache` (`|dE| < 1e-12 Ha` vs direct),
/// while force/stress/strain_reference requests keep direct quadrature for both SCF and derivatives
/// and satisfy two-step central FD for forces (`< 1e-6 Ha/Bohr`) and frozen-Miller stress
/// (`< 1e-7 Ha/Bohr^3`, `antisym < 1e-11`).
///
/// Run on H200/dev08 in release mode with:
/// `BAANDI_MGO_UPF_DIR=/home/work/test/baandi-141-gemini/pseudo BAANDI_FD_THREADS=8 \
///  cargo test --release -p dft-engine --test mixed_basis_stress \
///  pr203_mgo_multik_radial_table_two_step_force_and_stress_fd -- --ignored --nocapture`
#[test]
#[ignore = "requires external Mg.upf/O.upf (BAANDI_MGO_UPF_DIR); run in --release"]
fn pr203_mgo_multik_radial_table_two_step_force_and_stress_fd() {
    let upf_dir = std::env::var("BAANDI_MGO_UPF_DIR")
        .expect("set BAANDI_MGO_UPF_DIR to directory containing Mg.upf and O.upf");
    let threads: usize = std::env::var("BAANDI_FD_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let thresh: f64 = std::env::var("BAANDI_FD_THRESH_HA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1e-11);

    let mg_xml = std::fs::read_to_string(format!("{upf_dir}/Mg.upf")).expect("read Mg.upf");
    let o_xml = std::fs::read_to_string(format!("{upf_dir}/O.upf")).expect("read O.upf");
    let pp_mg = dft_upf::parse_upf(&mg_xml).expect("parse Mg.upf");
    let pp_o = dft_upf::parse_upf(&o_xml).expect("parse O.upf");
    let species = [
        SpeciesPotential {
            label: "Mg",
            potential: &pp_mg,
        },
        SpeciesPotential {
            label: "O",
            potential: &pp_o,
        },
    ];

    // Exact mgo_ao_90_180.toml cell, displaced atoms, cutoffs, k-mesh (14 TR k-pts), PBE.
    let cell = Cell::from_user_rows_bohr([
        [0.0, 3.975, 3.975],
        [3.975, 0.0, 3.975],
        [3.975, 3.975, 0.0],
    ])
    .unwrap();
    let atoms = vec![
        Atom::new("Mg", [0.02, 0.0, 0.0]),
        Atom::new("O", [0.5, 0.5, 0.5]),
    ];
    let full_k = dft_geometry::kpoints::monkhorst_pack([3, 3, 3], [0.5, 0.5, 0.5]).unwrap();
    let points = dft_geometry::kpoints::reduce_time_reversal(&full_k).unwrap();
    assert_eq!(
        points.len(),
        14,
        "expected 14 TR k-points for 3x3x3 shifted"
    );

    let ecut_pw = 45.0_f64; // 90 Ry
    let ecut_aug = 90.0_f64; // 180 Ry
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mb_cfg = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::Pswfc,
        ..MixedBasisConfig::new(ecut_aug)
    };

    let build_opts = |strain_ref: Option<&Cell>| -> ScfOptions {
        let mut opts = make_options(
            ecut_pw,
            12,
            thresh,
            Functional::Pbe,
            Some(dims),
            strain_ref,
            Some(mb_cfg.clone()),
        );
        opts.threads = threads;
        opts.max_iterations = 200;
        opts
    };

    // 1. Unperturbed SCF + analytic forces + frozen-Miller analytic stress.
    let opts0 = build_opts(Some(&cell));
    let mut req0 = Request::new(scf_profile(thresh), points.clone());
    req0.derivatives = Derivatives {
        forces: true,
        stress: true,
        pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
        ..Derivatives::default()
    };
    let del0 = solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts0,
        },
        req0,
    )
    .expect("unperturbed MgO SCF+forces+stress must converge");
    let f0 = del0.derivatives.forces.expect("analytic forces");
    let s0 = del0.derivatives.stress.expect("analytic stress");
    let run0 = del0.run.into_scalar().unwrap();
    assert!(run0.outcome.converged, "unperturbed MgO did not converge");
    let e0 = run0.outcome.result.total_hartree();
    let last0 = run0.outcome.result.history.last().unwrap();
    eprintln!(
        "PR203-MGO-BASE threads={threads} thresh={thresh:.1e} nk={} dims={dims:?} vol={:.8} \
         E0={e0:.12} iters={} dr2_ha={:.3e} density_l2={:.3e} antisym={:.3e}",
        points.len(),
        cell.volume_bohr3(),
        run0.outcome.result.history.len(),
        last0.standard_error_ha.unwrap_or(0.0),
        last0.density_residual,
        s0.antisymmetric_norm
    );
    eprintln!(
        "PR203-MGO-ANALYTIC-F Mg={:?} O={:?} net={:?}",
        f0.values[0], f0.values[1], f0.net_force
    );
    eprintln!(
        "PR203-MGO-ANALYTIC-S xx={:.10e} yy={:.10e} zz={:.10e} yz={:.10e} xy={:.10e}",
        s0.values[0][0], s0.values[1][1], s0.values[2][2], s0.values[1][2], s0.values[0][1]
    );

    let run_energy = |c: &Cell, at: &[Atom], strain_ref: Option<&Cell>| -> (f64, f64, usize) {
        let opts = build_opts(strain_ref);
        let req = Request::new(scf_profile(thresh), points.clone());
        let del = solve(
            StartInput {
                cell: c,
                atoms: at,
                potentials: &species,
                options: &opts,
            },
            req,
        )
        .expect("perturbed MgO SCF must converge");
        let run = del.run.into_scalar().unwrap();
        assert!(run.outcome.converged, "perturbed MgO SCF did not converge");
        let last = run.outcome.result.history.last().unwrap();
        (
            run.outcome.result.total_hartree(),
            last.standard_error_ha.unwrap_or(0.0),
            run.outcome.result.history.len(),
        )
    };

    // 2. Two-step central FD for atomic displacement (Mg y: non-zero force; Mg x: zero plane).
    let force_tol = 1e-6_f64; // pre-registered force FD criterion (matches l3_5)
    let force_steps = [5e-4_f64, 1e-3_f64];
    let mut force_fail = false;
    for &(atom_i, axis, label) in &[(0usize, 1usize, "Mg_y"), (0usize, 0usize, "Mg_x")] {
        let mut errs = Vec::new();
        for &h in &force_steps {
            let mut cart = [0.0; 3];
            cart[axis] = h;
            let df = cell.cartesian_bohr_to_fractional(cart);
            let mut at_p = atoms.clone();
            let mut at_m = atoms.clone();
            for (a, &d) in df.iter().enumerate() {
                at_p[atom_i].fractional_position[a] += d;
                at_m[atom_i].fractional_position[a] -= d;
            }
            let (ep, drp, itp) = run_energy(&cell, &at_p, Some(&cell));
            let (em, drm, itm) = run_energy(&cell, &at_m, Some(&cell));
            let f_fd = -(ep - em) / (2.0 * h);
            let err = (f0.values[atom_i][axis] - f_fd).abs();
            errs.push(err);
            eprintln!(
                "PR203-MGO-FORCE-FD {label} h={h:.1e} analytic={:.10e} fd={f_fd:.10e} \
                 |err|={err:.3e} Ha/Bohr (tol={force_tol:.1e}) dr2=({drp:.2e},{drm:.2e}) it=({itp},{itm})",
                f0.values[atom_i][axis]
            );
        }
        let ratio = if errs[0] > 0.0 {
            errs[1] / errs[0]
        } else {
            f64::NAN
        };
        eprintln!(
            "PR203-MGO-FORCE-STEP {label} err(h1={:.1e})={:.3e} err(h2={:.1e})={:.3e} ratio(h2/h1)={ratio:.2}",
            force_steps[0], errs[0], force_steps[1], errs[1]
        );
        if errs[0] >= force_tol {
            force_fail = true;
        }
    }

    // 3. Two-step central FD for frozen-Miller cell strain (xx, yy, yz).
    let stress_tol = 1e-7_f64; // pre-registered #175 stress FD criterion
    let strain_steps = [1e-4_f64, 2e-4_f64];
    let vol = cell.volume_bohr3();
    let mut stress_fail = false;
    for &(a, b, label) in &[
        (0usize, 0usize, "xx"),
        (1usize, 1usize, "yy"),
        (1usize, 2usize, "yz"),
    ] {
        let mut errs = Vec::new();
        for &eps in &strain_steps {
            let cp = strain_cell(&cell, a, b, eps);
            let cm = strain_cell(&cell, a, b, -eps);
            let (ep, drp, itp) = run_energy(&cp, &atoms, Some(&cell));
            let (em, drm, itm) = run_energy(&cm, &atoms, Some(&cell));
            let s_fd = (ep - em) / (2.0 * eps * vol);
            let err = (s0.values[a][b] - s_fd).abs();
            errs.push(err);
            eprintln!(
                "PR203-MGO-STRESS-FD {label} eps={eps:.1e} analytic={:.10e} fd={s_fd:.10e} \
                 |err|={err:.3e} Ha/Bohr^3 (tol={stress_tol:.1e}) dr2=({drp:.2e},{drm:.2e}) it=({itp},{itm})",
                s0.values[a][b]
            );
        }
        let ratio = if errs[0] > 0.0 {
            errs[1] / errs[0]
        } else {
            f64::NAN
        };
        eprintln!(
            "PR203-MGO-STRESS-STEP {label} err(e1={:.1e})={:.3e} err(e2={:.1e})={:.3e} ratio(e2/e1)={ratio:.2}",
            strain_steps[0], errs[0], strain_steps[1], errs[1]
        );
        if errs[0] >= stress_tol {
            stress_fail = true;
        }
    }

    assert!(
        s0.antisymmetric_norm < 1e-11,
        "antisymmetric_norm={:.3e} >= 1e-11",
        s0.antisymmetric_norm
    );
    assert!(
        !force_fail,
        "PR #203 force FD failed pre-registered tolerance {force_tol:.1e} Ha/Bohr"
    );
    assert!(
        !stress_fail,
        "PR #203 stress FD failed pre-registered #175 tolerance {stress_tol:.1e} Ha/Bohr^3"
    );
}
