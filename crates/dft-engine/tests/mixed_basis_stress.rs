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
