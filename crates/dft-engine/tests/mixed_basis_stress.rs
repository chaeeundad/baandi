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
            assert!(
                err < 1e-7,
                "{label} ({a},{b}): analytic={:.10e} fd={:.10e} err={err:e} (pulay={:.6e})",
                stress.values[a][b],
                fd,
                pulay_tensor[a][b]
            );
        }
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
        assert!(
            err < 1e-7,
            "Fermi-Dirac stress ({a},{b}): analytic={:.10e} fd={:.10e} err={err:e}",
            stress.values[a][b],
            fd
        );
    }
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
