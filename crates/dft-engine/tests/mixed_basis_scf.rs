//! Track A Level-3 End-to-End SCF & Analytic Force Verification Suite (`L3-1`–`L3-7`, ADR 0065).
//!
//! Exercises self-consistent PW + AO mixed-basis Kohn-Sham DFT and exact analytic
//! Hellmann-Feynman + Pulay forces across Gamma, non-Gamma k-points, Monkhorst-Pack
//! k-meshes, Fixed and Fermi-Dirac occupations, LDA-PZ and PBE+NLCC functionals,
//! dense vs iterative block Davidson eigensolvers, and 4-rank simulated MPI.

#[allow(dead_code)]
mod common;

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    AoEnrichmentMode, EmbeddingConfig, Functional, GaussianShellSpec, MixedBasisConfig, MmCharge,
    TruncationForcePolicy,
    model::{
        GammaReal, ScfOptions, SolvationConfig, SpeciesPotential, SpinSector, StandardProfile,
        StartDensity, StartWavefunctions, Verification,
    },
    parallel,
    refscf::{
        api::{Derivatives, Request, solve},
        electronic::Policy,
        profile::{Preconditioning, Profile},
        symmetry,
    },
    refstart::StartInput,
};
use dft_geometry::{
    Atom, Cell,
    kpoints::{KPoint, monkhorst_pack},
};
use dft_mpi::simulate;
use dft_numerics::switches::RunConfig;
use dft_physics::data::Hartree;
use dft_upf::Pseudopotential;
use std::sync::Arc;

struct HeteroDimer {
    cell: Cell,
    atoms: Vec<Atom>,
    pp_a: Pseudopotential,
    pp_b: Pseudopotential,
}

impl HeteroDimer {
    fn skewed() -> Self {
        let cell =
            Cell::from_user_rows_bohr([[7.4, 0.35, 0.0], [0.2, 7.7, 0.25], [0.0, 0.15, 7.9]])
                .unwrap();
        let atoms = vec![
            Atom::new("Xa", [0.18, 0.27, 0.31]),
            Atom::new("Xb", [0.47, 0.51, 0.49]),
        ];
        // Moderately hard synthetic NC potentials with non-trivial high-G content and PP_PSWFC.
        let pp_a = common::potential_with_atomic_start(2.0, 0.65, true, 201, "SLA PZ");
        let pp_b = common::potential_with_atomic_start(2.0, 0.85, true, 201, "SLA PZ");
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

fn gamma_kpoints() -> Vec<KPoint> {
    vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }]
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

fn make_options(
    cutoff_hartree: f64,
    bands: usize,
    threshold_ha: f64,
    grid_override: Option<[usize; 3]>,
    mixed_basis: Option<MixedBasisConfig>,
) -> ScfOptions {
    ScfOptions {
        standard: Some(StandardProfile { threshold_ha }),
        verification: Verification::FixedPoint,
        cutoff_hartree,
        bands: Some(bands),
        gamma_real: GammaReal::Off,
        functional: Functional::LdaPz,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 150,
        grid_override,
        mixed_basis: mixed_basis.map(Box::new),
        ..ScfOptions::default()
    }
}

fn run_scalar_with_forces(
    cell: &Cell,
    atoms: &[Atom],
    species: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    points: Vec<KPoint>,
    threshold_ha: f64,
) -> (
    dft_engine::refscf::driver::Run,
    dft_engine::forces::ForceResult,
) {
    let input = StartInput {
        cell,
        atoms,
        potentials: species,
        options,
    };
    let mut req = Request::new(scf_profile(threshold_ha), points);
    req.derivatives = Derivatives {
        forces: true,
        stress: false,
        ..Derivatives::default()
    };
    let _scope = test_run_config().enter();
    let delivered = solve(input, req).expect("scalar SCF + forces must succeed");
    let run = delivered.run.into_scalar().expect("expected scalar run");
    let force = delivered.derivatives.forces.expect("expected forces");
    assert!(run.outcome.converged, "SCF did not converge");
    (run, force)
}

#[test]
fn l3_1_off_path_bit_identity() {
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let thresh = 1e-10;
    let opts = make_options(2.0, 5, thresh, None, None);

    let (run1, f1) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts,
        gamma_kpoints(),
        thresh,
    );
    let (run2, f2) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts,
        gamma_kpoints(),
        thresh,
    );

    assert!(run1.outcome.result.mixed_basis.is_none());
    assert!(f1.pulay.is_none());
    assert!(f1.ledger.iter().all(|e| e.term_id != "pulay"));
    assert_eq!(
        run1.outcome.result.total_hartree().to_bits(),
        run2.outcome.result.total_hartree().to_bits()
    );
    assert_eq!(f1.values, f2.values);
}

#[test]
fn l3_2_zero_ao_exact_reduction() {
    let cell =
        Cell::from_user_rows_bohr([[8.0, 0.35, 0.0], [0.2, 8.2, 0.25], [0.0, 0.15, 8.4]]).unwrap();
    let atoms = vec![
        Atom::new("Xa", [0.18, 0.27, 0.31]),
        Atom::new("Xb", [0.47, 0.51, 0.49]),
    ];
    let pp_a = common::potential_with_atomic_start_dij(
        2.0,
        1.15,
        true,
        201,
        "SLA PZ",
        "1.0 0.1 0 0.1 1.5 0 0 0 2.0",
    );
    let pp_b = common::potential_with_atomic_start_dij(
        2.0,
        1.35,
        true,
        201,
        "SLA PZ",
        "1.0 0.1 0 0.1 1.5 0 0 0 2.0",
    );
    let species = [
        SpeciesPotential {
            label: "Xa",
            potential: &pp_a,
        },
        SpeciesPotential {
            label: "Xb",
            potential: &pp_b,
        },
    ];
    let ecut_pw = 2.0;
    let ecut_aug = 3.5;
    let dims = aug_grid_dims(&cell, ecut_aug);

    // Pure PW at ecut_pw evaluated on the augmentation FFT grid.
    let pw_thresh = 1e-23;
    let mut opts_pw = make_options(ecut_pw, 5, pw_thresh, Some(dims), None);
    opts_pw.verification = Verification::Off;
    opts_pw.max_iterations = 200;
    let (run_pw, f_pw) = {
        let input = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_pw,
        };
        let mut req = Request::new(
            Profile::from_standard_ha(pw_thresh).unwrap(),
            gamma_kpoints(),
        );
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            ..Derivatives::default()
        };
        let _scope = test_run_config().enter();
        let delivered = solve(input, req).expect("pure-PW SCF + forces must succeed");
        let run = delivered.run.into_scalar().unwrap();
        let force = delivered.derivatives.forces.unwrap();
        assert!(run.outcome.converged);
        (run, force)
    };

    // Mixed basis with empty Gaussian AO list (N_AO = 0) on the exact same grid.
    let mb_thresh = 1e-14;
    let mb_zero = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::ContractedGaussian(vec![]),
        overlap_threshold: 1e-10,
        truncation_force_policy: TruncationForcePolicy::FailClosed,
        dense_solver_max_dim: 1024,
        species_filter: None,
    };
    let opts_mb = make_options(ecut_pw, 5, mb_thresh, Some(dims), Some(mb_zero));
    let (run_mb, f_mb) = run_scalar_with_forces(
        &cell,
        &atoms,
        &species,
        &opts_mb,
        gamma_kpoints(),
        mb_thresh,
    );

    let mb_res = run_mb
        .outcome
        .result
        .mixed_basis
        .as_ref()
        .expect("mixed_basis telemetry present");
    assert_eq!(mb_res.report.n_ao_raw, 0);
    assert_eq!(mb_res.report.n_ao_kept_per_k, vec![0]);

    let de = (run_pw.outcome.result.total_hartree() - run_mb.outcome.result.total_hartree()).abs();
    assert!(
        de < 1e-12,
        "zero-AO energy mismatch: |dE| = {de:e} Ha >= 1e-12"
    );

    let pulay = f_mb.pulay.as_ref().expect("pulay force field present");
    let max_pulay = pulay
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert_eq!(max_pulay, 0.0, "zero-AO Pulay force must be identically 0");

    let max_df = f_pw
        .values
        .iter()
        .zip(&f_mb.values)
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_df < 1e-11,
        "zero-AO force mismatch: max|dF| = {max_df:e} Ha/Bohr >= 1e-11"
    );
}

#[test]
fn l3_3_strict_scf_variational_monotonicity() {
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let ecut_pw = 1.6;
    let ecut_aug = 4.0;
    let thresh = 1e-10;
    let dims = aug_grid_dims(&fix.cell, ecut_aug);

    // Pure PW at ecut_pw on common aug grid.
    let (run_pw, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, Some(dims), None),
        gamma_kpoints(),
        thresh,
    );
    let e_pw = run_pw.outcome.result.total_hartree();

    // Full pure PW at ecut_aug on common aug grid.
    let (run_aug, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_aug, 5, thresh, Some(dims), None),
        gamma_kpoints(),
        thresh,
    );
    let e_aug = run_aug.outcome.result.total_hartree();
    assert!(
        e_aug < e_pw - 1e-3,
        "expected significant cutoff gap between ecut_pw and ecut_aug: e_pw={e_pw}, e_aug={e_aug}"
    );

    // 1) Synthetic Gaussian nested enrichment: s-only -> s+p.
    let g1 = vec![
        GaussianShellSpec {
            species: "Xa".into(),
            l: 0,
            alpha_bohr_inv2: 1.4,
        },
        GaussianShellSpec {
            species: "Xb".into(),
            l: 0,
            alpha_bohr_inv2: 1.1,
        },
    ];
    let mut g2 = g1.clone();
    g2.push(GaussianShellSpec {
        species: "Xa".into(),
        l: 1,
        alpha_bohr_inv2: 1.2,
    });
    g2.push(GaussianShellSpec {
        species: "Xb".into(),
        l: 1,
        alpha_bohr_inv2: 0.9,
    });

    let cfg_g1 = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::ContractedGaussian(g1),
        ..MixedBasisConfig::new(ecut_aug)
    };
    let cfg_g2 = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::ContractedGaussian(g2),
        ..MixedBasisConfig::new(ecut_aug)
    };
    let (run_g1, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, Some(dims), Some(cfg_g1)),
        gamma_kpoints(),
        thresh,
    );
    let (run_g2, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, Some(dims), Some(cfg_g2)),
        gamma_kpoints(),
        thresh,
    );
    let e_g1 = run_g1.outcome.result.total_hartree();
    let e_g2 = run_g2.outcome.result.total_hartree();
    assert!(
        e_aug <= e_g2 + 1e-9 && e_g2 < e_g1 && e_g1 < e_pw,
        "Gaussian variational monotonicity violated: e_aug={e_aug:.10}, e_g2={e_g2:.10}, e_g1={e_g1:.10}, e_pw={e_pw:.10}"
    );

    // 2) UPF PP_PSWFC nested enrichment: Pswfc -> PswfcRadialDeriv.
    let cfg_pswfc = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::Pswfc,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let cfg_deriv = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let (run_pswfc, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, Some(dims), Some(cfg_pswfc)),
        gamma_kpoints(),
        thresh,
    );
    let (run_deriv, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, Some(dims), Some(cfg_deriv)),
        gamma_kpoints(),
        thresh,
    );
    let e_pswfc = run_pswfc.outcome.result.total_hartree();
    let e_deriv = run_deriv.outcome.result.total_hartree();
    assert!(
        e_aug <= e_deriv + 1e-9 && e_deriv < e_pswfc && e_pswfc < e_pw,
        "PSWFC variational monotonicity violated: e_aug={e_aug:.10}, e_deriv={e_deriv:.10}, e_pswfc={e_pswfc:.10}, e_pw={e_pw:.10}"
    );
}

#[test]
fn l3_4_electron_conservation_and_bregman_audit() {
    // Test PBE + NLCC + mixed basis on a 2-atom cell.
    let cell =
        Cell::from_user_rows_bohr([[7.5, 0.2, 0.0], [0.0, 7.6, 0.15], [0.1, 0.0, 7.8]]).unwrap();
    let atoms = vec![
        Atom::new("Xx", [0.15, 0.25, 0.30]),
        Atom::new("Xx", [0.55, 0.50, 0.58]),
    ];
    let pp = common::potential_with_nlcc(true, "PBE");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let ecut_pw = 2.0;
    let ecut_aug = 4.0;
    let thresh = 1e-10;
    let mb_cfg = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let mut opts = make_options(ecut_pw, 5, thresh, None, Some(mb_cfg));
    opts.functional = Functional::Pbe;

    let (run, force) =
        run_scalar_with_forces(&cell, &atoms, &species, &opts, gamma_kpoints(), thresh);
    let res = &run.outcome.result;
    let audit = &res.energy;

    let ne_expected = 4.0_f64;
    let charge_err = (res.charge - ne_expected).abs();
    assert!(
        charge_err < 1e-11,
        "electron conservation error {charge_err:e} >= 1e-11"
    );

    let e_direct = audit.total_hartree();
    let d_band = (e_direct - audit.band_form).abs();
    let d_hf = (e_direct - audit.harris_foulkes).abs();
    assert!(
        d_band < 1e-9,
        "|E_direct - E_band_form| = {d_band:e} Ha >= 1e-9"
    );
    assert!(d_hf < 1e-9, "|E_direct - E_HF| = {d_hf:e} Ha >= 1e-9");
    assert!(audit.nlcc.is_some(), "NLCC core ledger must be populated");
    assert!(
        force
            .ledger
            .iter()
            .any(|e| e.term_id == "pulay" && e.active && e.force_available && !e.stress_available),
        "force ledger must include active pulay entry"
    );
}

#[test]
fn l3_5_full_scf_analytic_forces_vs_central_fd_and_newton3() {
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let ecut_pw = 1.6;
    let ecut_aug = 3.5;
    let thresh = 1e-11;
    let h = 1e-4_f64; // Bohr

    // Part A: Gamma fixed occupations with PswfcRadialDeriv.
    let mb_cfg = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let opts = make_options(ecut_pw, 5, thresh, None, Some(mb_cfg.clone()));

    let (_, f0) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts,
        gamma_kpoints(),
        thresh,
    );
    let pulay = f0.pulay.as_ref().expect("pulay force must be present");
    let max_pulay = pulay
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_pulay > 1e-4,
        "expected non-trivial Pulay force > 1e-4 Ha/Bohr, got {max_pulay:e}"
    );

    // Global Newton's 3rd law: |sum_I F_total| << |sum_I F_HF| and < 1e-5 Ha/Bohr.
    let net_total = f0.net_force.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let net_hf = (0..3)
        .map(|a| {
            (0..fix.atoms.len())
                .map(|i| f0.ewald[i][a] + f0.local[i][a] + f0.nonlocal[i][a] + f0.core[i][a])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        net_total < 1e-5,
        "Newton's 3rd law violation: max|sum F_total| = {net_total:e} Ha/Bohr >= 1e-5 (HF-only net={net_hf:e})"
    );
    assert!(
        net_total < net_hf,
        "Pulay force must cancel HF net force bias: net_total={net_total:e}, net_hf={net_hf:e}"
    );

    // Central finite differences on all 6 coordinates of the heteronuclear dimer.
    let mut max_fd_err_gamma = 0.0_f64;
    for atom_i in 0..fix.atoms.len() {
        for axis in 0..3 {
            let mut cart = [0.0; 3];
            cart[axis] = h;
            let df = fix.cell.cartesian_bohr_to_fractional(cart);
            let mut atoms_p = fix.atoms.clone();
            let mut atoms_m = fix.atoms.clone();
            for (a, &delta) in df.iter().enumerate() {
                atoms_p[atom_i].fractional_position[a] += delta;
                atoms_m[atom_i].fractional_position[a] -= delta;
            }
            let (rp, _) = run_scalar_with_forces(
                &fix.cell,
                &atoms_p,
                &species,
                &opts,
                gamma_kpoints(),
                thresh,
            );
            let (rm, _) = run_scalar_with_forces(
                &fix.cell,
                &atoms_m,
                &species,
                &opts,
                gamma_kpoints(),
                thresh,
            );
            let f_fd = -(rp.outcome.result.total_hartree() - rm.outcome.result.total_hartree())
                / (2.0 * h);
            let err = (f0.values[atom_i][axis] - f_fd).abs();
            max_fd_err_gamma = max_fd_err_gamma.max(err);
        }
    }
    assert!(
        max_fd_err_gamma < 1e-6,
        "Gamma SCF analytic vs central FD force max error {max_fd_err_gamma:e} Ha/Bohr >= 1e-6"
    );

    // Part B: Non-Gamma k-point [0.25, 0.15, 0.1] + Fermi-Dirac smearing (free energy F = E - TS).
    let k_nongamma = vec![KPoint {
        fractional: [0.25, 0.15, 0.1],
        weight: 1.0,
    }];
    let fd_policy = Policy::FermiDirac {
        theta_ha: 0.02,
        band_cap: 6,
    };
    let opts_fd = make_options(ecut_pw, 6, thresh, None, Some(mb_cfg.clone()));

    let run_fd = |atoms: &[Atom]| -> (f64, dft_engine::forces::ForceResult) {
        let input = StartInput {
            cell: &fix.cell,
            atoms,
            potentials: &species,
            options: &opts_fd,
        };
        let mut req = Request::new(scf_profile(thresh), k_nongamma.clone());
        req.policy = Some(fd_policy.clone());
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            ..Derivatives::default()
        };
        let _scope = test_run_config().enter();
        let delivered = solve(input, req).expect("Fermi-Dirac mixed_basis SCF must succeed");
        let run = delivered
            .run
            .into_electronic()
            .expect("expected electronic run");
        let force = delivered.derivatives.forces.expect("expected forces");
        assert!(run.converged);
        assert!(run.mixed_basis.is_some());
        (run.thermodynamics.free_energy_ha, force)
    };

    let (_, f_fd0) = run_fd(&fix.atoms);
    let mut max_fd_err_k = 0.0_f64;
    for axis in 0..3 {
        let mut cart = [0.0; 3];
        cart[axis] = h;
        let df = fix.cell.cartesian_bohr_to_fractional(cart);
        let mut atoms_p = fix.atoms.clone();
        let mut atoms_m = fix.atoms.clone();
        for (a, &delta) in df.iter().enumerate() {
            atoms_p[0].fractional_position[a] += delta;
            atoms_m[0].fractional_position[a] -= delta;
        }
        let (fp, _) = run_fd(&atoms_p);
        let (fm, _) = run_fd(&atoms_m);
        let f_num = -(fp - fm) / (2.0 * h);
        max_fd_err_k = max_fd_err_k.max((f_fd0.values[0][axis] - f_num).abs());
    }
    assert!(
        max_fd_err_k < 1e-6,
        "Non-Gamma Fermi-Dirac SCF analytic vs central FD force max error {max_fd_err_k:e} Ha/Bohr >= 1e-6"
    );

    // Part C: Simulated MPI np=1 vs np=4 on a 2x2x1 k-mesh must match to < 1e-12.
    let kmesh = monkhorst_pack([2, 2, 1], [0.0, 0.0, 0.0]).unwrap();
    let opts_k = make_options(ecut_pw, 5, 1e-10, None, Some(mb_cfg));
    let (run_np1, f_np1) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_k,
        kmesh.clone(),
        1e-10,
    );
    let mpi_results = simulate(4, |comm| {
        parallel::set_communicator(Some(Arc::new(comm.clone())));
        let out = run_scalar_with_forces(
            &fix.cell,
            &fix.atoms,
            &species,
            &opts_k,
            kmesh.clone(),
            1e-10,
        );
        parallel::set_communicator(None);
        (out.0.outcome.result.total_hartree(), out.1.values)
    });
    for (rank, (e_rank, f_rank)) in mpi_results.iter().enumerate() {
        let de = (e_rank - run_np1.outcome.result.total_hartree()).abs();
        assert!(de < 1e-12, "MPI rank {rank} energy diff {de:e} >= 1e-12");
        let df_max = f_rank
            .iter()
            .zip(&f_np1.values)
            .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            df_max < 1e-12,
            "MPI rank {rank} force diff {df_max:e} >= 1e-12"
        );
    }
}

#[test]
fn l3_6_block_davidson_matches_dense_scf() {
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let ecut_pw = 1.6;
    let ecut_aug = 3.5;
    let thresh = 1e-11;

    let cfg_dense = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        dense_solver_max_dim: 4096,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let cfg_dav = MixedBasisConfig {
        dense_solver_max_dim: 0,
        ..cfg_dense.clone()
    };

    let (run_dense, f_dense) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, None, Some(cfg_dense)),
        gamma_kpoints(),
        thresh,
    );
    let (run_dav, f_dav) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &make_options(ecut_pw, 5, thresh, None, Some(cfg_dav)),
        gamma_kpoints(),
        thresh,
    );

    let de =
        (run_dense.outcome.result.total_hartree() - run_dav.outcome.result.total_hartree()).abs();
    assert!(
        de < 1e-11,
        "Davidson vs dense SCF energy mismatch: |dE| = {de:e} Ha >= 1e-11"
    );

    let mut max_df = 0.0_f64;
    for (a, b) in f_dense.values.iter().zip(&f_dav.values) {
        for axis in 0..3 {
            max_df = max_df.max((a[axis] - b[axis]).abs());
        }
    }
    assert!(
        max_df < 1e-10,
        "Davidson vs dense SCF force mismatch: max|dF| = {max_df:e} Ha/Bohr >= 1e-10"
    );
}

#[test]
fn l3_7_fail_closed_guards() {
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let ecut_pw = 2.0;
    let ecut_aug = 3.5;
    let thresh = 1e-9;
    let _scope = test_run_config().enter();

    let run_expect_err = |opts: &ScfOptions, req: Request, label: &str| {
        let input = StartInput {
            cell: &fix.cell,
            atoms: &fix.atoms,
            potentials: &species,
            options: opts,
        };
        let res = solve(input, req);
        assert!(res.is_err(), "expected fail-closed rejection for {label}");
    };

    // 1. ecut_aug <= ecut_pw
    let opts_bad_cut = make_options(
        ecut_pw,
        5,
        thresh,
        None,
        Some(MixedBasisConfig::new(ecut_pw)),
    );
    run_expect_err(
        &opts_bad_cut,
        Request::new(scf_profile(thresh), gamma_kpoints()),
        "ecut_aug <= ecut_pw",
    );

    // 2. Solvation
    let mut opts_solv = make_options(
        ecut_pw,
        5,
        thresh,
        None,
        Some(MixedBasisConfig::new(ecut_aug)),
    );
    opts_solv.solvation = Some(Box::new(SolvationConfig::default()));
    run_expect_err(
        &opts_solv,
        Request::new(scf_profile(thresh), gamma_kpoints()),
        "solvation",
    );

    // 3. Embedding
    let mut opts_emb = make_options(
        ecut_pw,
        5,
        thresh,
        None,
        Some(MixedBasisConfig::new(ecut_aug)),
    );
    opts_emb.embedding = Some(Box::new(EmbeddingConfig {
        mm_charges: vec![MmCharge {
            charge_e: 0.5,
            fractional_position: [0.0, 0.0, 0.0],
            sigma_bohr: 0.0,
        }],
        ewald_eta: None,
        ewald_tail_target: 1e-14,
        ces_grid: None,
    }));
    run_expect_err(
        &opts_emb,
        Request::new(scf_profile(thresh), gamma_kpoints()),
        "embedding",
    );

    // 4. Symmetry
    let opts_base = make_options(
        ecut_pw,
        5,
        thresh,
        None,
        Some(MixedBasisConfig::new(ecut_aug)),
    );
    let mut req_sym = Request::new(scf_profile(thresh), gamma_kpoints());
    req_sym.symmetry = Some(
        symmetry::Prepared::new(&fix.cell, &fix.atoms, &gamma_kpoints(), 1e-6, false).unwrap(),
    );
    run_expect_err(&opts_base, req_sym, "symmetry");

    // 5. Stress (both via Request.derivatives.stress AND direct dft_engine::stress())
    let mut req_stress = Request::new(scf_profile(thresh), gamma_kpoints());
    req_stress.derivatives.stress = true;
    run_expect_err(&opts_base, req_stress, "request.derivatives.stress");

    let (run_ok, _) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_base,
        gamma_kpoints(),
        thresh,
    );
    let state = dft_engine::ForceState {
        cell: &fix.cell,
        atoms: &fix.atoms,
        potentials: &species,
        options: &opts_base,
        electronic: dft_engine::ElectronicState::Fixed(&run_ok.outcome.result),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::stress(&state).is_err(),
        "direct dft_engine::stress must reject mixed_basis"
    );

    // 6. Spin & Grand-Canonical policies
    let mut req_spin = Request::new(scf_profile(thresh), gamma_kpoints());
    req_spin.policy = Some(Policy::FixedSpin(SpinSector {
        n_up: 2,
        n_down: 2,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    }));
    run_expect_err(&opts_base, req_spin, "fixed spin");

    let mut req_gc = Request::new(scf_profile(thresh), gamma_kpoints());
    req_gc.policy = Some(Policy::GrandCanonical {
        mu_ha: 0.0,
        theta_ha: 0.01,
        band_cap: 6,
    });
    run_expect_err(&opts_base, req_gc, "grand canonical");

    // 7. Truncated-mode forces rejected under default FailClosed, accepted under ExactDaleckiiKrein
    let near_dep_shells = vec![
        GaussianShellSpec {
            species: "Xa".into(),
            l: 0,
            alpha_bohr_inv2: 0.80,
        },
        GaussianShellSpec {
            species: "Xa".into(),
            l: 0,
            alpha_bohr_inv2: 0.82,
        },
        GaussianShellSpec {
            species: "Xb".into(),
            l: 0,
            alpha_bohr_inv2: 0.70,
        },
    ];
    let cfg_trunc_fail = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::ContractedGaussian(near_dep_shells.clone()),
        overlap_threshold: 1e-2, // deliberately truncates the near-dependent mode
        truncation_force_policy: TruncationForcePolicy::FailClosed,
        ..MixedBasisConfig::new(ecut_aug)
    };
    let opts_trunc_fail = make_options(ecut_pw, 5, thresh, None, Some(cfg_trunc_fail.clone()));
    let mut req_trunc_fail = Request::new(scf_profile(thresh), gamma_kpoints());
    req_trunc_fail.derivatives.forces = true;
    run_expect_err(
        &opts_trunc_fail,
        req_trunc_fail,
        "truncated-mode forces under FailClosed",
    );

    // Same truncated config with ExactDaleckiiKrein succeeds!
    let cfg_trunc_dk = MixedBasisConfig {
        truncation_force_policy: TruncationForcePolicy::ExactDaleckiiKrein,
        ..cfg_trunc_fail
    };
    let opts_trunc_dk = make_options(ecut_pw, 5, thresh, None, Some(cfg_trunc_dk));
    let (run_dk, f_dk) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_trunc_dk,
        gamma_kpoints(),
        thresh,
    );
    let rep_dk = &run_dk.outcome.result.mixed_basis.as_ref().unwrap().report;
    assert!(
        rep_dk.dropped_modes_per_k[0] > 0,
        "expected truncated modes to be active"
    );
    assert!(f_dk.pulay.is_some());
}

#[test]
fn l3_8_multithread_block_decomposed_scf_parity() {
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let ecut_pw = 1.6;
    let ecut_aug = 3.6;
    let thresh = 1e-11;

    let mb_cfg = MixedBasisConfig {
        ecut_aug_ha: ecut_aug,
        enrichment: AoEnrichmentMode::Pswfc,
        dense_solver_max_dim: 0, // force iterative block-decomposed ref_davidson_complex
        ..MixedBasisConfig::new(ecut_aug)
    };
    let mut opts_1 = make_options(ecut_pw, 5, thresh, None, Some(mb_cfg.clone()));
    opts_1.threads = 1;
    let mut opts_4 = make_options(ecut_pw, 5, thresh, None, Some(mb_cfg));
    opts_4.threads = 4;

    let (run_1, f_1) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_1,
        gamma_kpoints(),
        thresh,
    );
    let (run_4, f_4) = run_scalar_with_forces(
        &fix.cell,
        &fix.atoms,
        &species,
        &opts_4,
        gamma_kpoints(),
        thresh,
    );

    let de = (run_1.outcome.result.total_hartree() - run_4.outcome.result.total_hartree()).abs();
    assert!(
        de < 1e-12,
        "1-thread vs 4-thread mixed_basis SCF energy mismatch: |dE| = {de:e} Ha >= 1e-12"
    );
    let max_df = f_1
        .values
        .iter()
        .zip(&f_4.values)
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_df < 1e-11,
        "1-thread vs 4-thread mixed_basis SCF force mismatch: max|dF| = {max_df:e} Ha/Bohr >= 1e-11"
    );
}

#[test]
fn l3_9_mpi_intra_k_gamma_pbe_nlcc_and_nongamma_parity() {
    // Part A: Gamma-only (nk = 1) PBE + NLCC + iterative distributed Davidson (dense_solver_max_dim = 0)
    // across ranks = 1, 2, 3, 4 (testing uneven plane/PW/AO/band partitions, smooth PW-PW,
    // distributed PBE+NLCC, band-parallel density/audit, and distributed Coulomb-metric Broyden).
    let cell_pbe =
        Cell::from_user_rows_bohr([[7.5, 0.2, 0.0], [0.0, 7.6, 0.15], [0.1, 0.0, 7.8]]).unwrap();
    let atoms_pbe = vec![
        Atom::new("Xx", [0.15, 0.25, 0.30]),
        Atom::new("Xx", [0.55, 0.50, 0.58]),
    ];
    let pp_pbe = common::potential_with_nlcc(true, "PBE");
    let species_pbe = [SpeciesPotential {
        label: "Xx",
        potential: &pp_pbe,
    }];
    let thresh_pbe = 1e-13;
    let mb_pbe = MixedBasisConfig {
        ecut_aug_ha: 4.0,
        enrichment: AoEnrichmentMode::PswfcRadialDeriv,
        dense_solver_max_dim: 0, // force distributed iterative Davidson + polish_residuals
        ..MixedBasisConfig::new(4.0)
    };
    let mut opts_pbe = make_options(1.8, 5, thresh_pbe, None, Some(mb_pbe));
    opts_pbe.functional = Functional::Pbe;
    opts_pbe.threads = 1;

    let (run_pbe_1, f_pbe_1) = run_scalar_with_forces(
        &cell_pbe,
        &atoms_pbe,
        &species_pbe,
        &opts_pbe,
        gamma_kpoints(),
        thresh_pbe,
    );
    let e_pbe_1 = run_pbe_1.outcome.result.total_hartree();

    for ranks in [2usize, 3, 4] {
        let mpi_out = simulate(ranks, |comm| {
            parallel::set_communicator(Some(Arc::new(comm.clone())));
            let (run, f) = run_scalar_with_forces(
                &cell_pbe,
                &atoms_pbe,
                &species_pbe,
                &opts_pbe,
                gamma_kpoints(),
                thresh_pbe,
            );
            parallel::set_communicator(None);
            let res = &run.outcome.result;
            let ver_passed = res
                .verification
                .as_ref()
                .and_then(|v| v.attempts.last())
                .is_some_and(|a| a.passed);
            (
                res.total_hartree(),
                res.energy.harris_foulkes,
                res.energy.nlcc.is_some(),
                ver_passed,
                f.values,
            )
        });
        for (rank, (e_r, hf_r, has_nlcc, ver_ok, f_r)) in mpi_out.iter().enumerate() {
            assert!(*has_nlcc, "ranks={ranks} rank={rank}: missing NLCC ledger");
            assert!(
                *ver_ok,
                "ranks={ranks} rank={rank}: verification did not pass"
            );
            let de = (e_r - e_pbe_1).abs();
            assert!(
                de < 1e-12,
                "Gamma PBE+NLCC MPI ranks={ranks} rank={rank}: |dE| = {de:e} Ha >= 1e-12"
            );
            let dhf = (e_r - hf_r).abs();
            assert!(
                dhf < 1e-9,
                "Gamma PBE+NLCC MPI ranks={ranks} rank={rank}: |E - E_HF| = {dhf:e} Ha >= 1e-9"
            );
            let max_df = f_r
                .iter()
                .zip(&f_pbe_1.values)
                .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_df < 1e-11,
                "Gamma PBE+NLCC MPI ranks={ranks} rank={rank}: max|dF| = {max_df:e} Ha/Bohr >= 1e-11"
            );
        }
    }

    // Part B: Non-Gamma multi-k (nk = 2) Fermi-Dirac smearing + complex AO cache + iterative
    // distributed Davidson across ranks = 1, 2, 4.
    let fix = HeteroDimer::skewed();
    let species = fix.species();
    let k_pts = vec![
        KPoint {
            fractional: [0.25, 0.15, 0.10],
            weight: 0.4,
        },
        KPoint {
            fractional: [-0.20, 0.30, 0.15],
            weight: 0.6,
        },
    ];
    let thresh_fd = 1e-13;
    let mb_fd = MixedBasisConfig {
        ecut_aug_ha: 3.5,
        enrichment: AoEnrichmentMode::Pswfc,
        dense_solver_max_dim: 0,
        ..MixedBasisConfig::new(3.5)
    };
    let mut opts_fd = make_options(1.6, 6, thresh_fd, None, Some(mb_fd));
    opts_fd.threads = 1;
    let fd_policy = Policy::FermiDirac {
        theta_ha: 0.02,
        band_cap: 6,
    };

    let run_fd_once = || -> (f64, Vec<[f64; 3]>) {
        let input = StartInput {
            cell: &fix.cell,
            atoms: &fix.atoms,
            potentials: &species,
            options: &opts_fd,
        };
        let mut req = Request::new(scf_profile(thresh_fd), k_pts.clone());
        req.policy = Some(fd_policy.clone());
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            ..Derivatives::default()
        };
        let _scope = test_run_config().enter();
        let delivered = solve(input, req).expect("non-Gamma FD mixed_basis SCF must succeed");
        let run = delivered.run.into_electronic().unwrap();
        let force = delivered.derivatives.forces.unwrap();
        assert!(run.converged, "non-Gamma FD SCF did not converge");
        (run.thermodynamics.free_energy_ha, force.values)
    };

    let (e_fd_1, f_fd_1) = run_fd_once();
    for ranks in [2usize, 4] {
        let mpi_out = simulate(ranks, |comm| {
            parallel::set_communicator(Some(Arc::new(comm.clone())));
            let out = run_fd_once();
            parallel::set_communicator(None);
            out
        });
        for (rank, (e_r, f_r)) in mpi_out.iter().enumerate() {
            let de = (e_r - e_fd_1).abs();
            assert!(
                de < 1e-12,
                "Non-Gamma FD MPI ranks={ranks} rank={rank}: |dF_free| = {de:e} Ha >= 1e-12"
            );
            let max_df = f_r
                .iter()
                .zip(&f_fd_1)
                .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_df < 1e-11,
                "Non-Gamma FD MPI ranks={ranks} rank={rank}: max|dF| = {max_df:e} Ha/Bohr >= 1e-11"
            );
        }
    }
}
