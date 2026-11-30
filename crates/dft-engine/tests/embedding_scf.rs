//! Track C Gate 4 Level-3 End-to-End SCF Verification Suite (`L3-1`–`L3-6`, ADR 0064).
//!
//! Exercises full self-consistent electrostatic QM/MM embedding (point and Gaussian-smeared
//! MM charges) and DFT-CES(2) 3D grid coupling (`rho_mm` + `v_pauli`) across Gamma-real,
//! complex-k, and 4-rank simulated MPI paths using compact synthetic norm-conserving
//! pseudopotentials (no external UPF files).

#[allow(dead_code)]
mod common;

use dft_engine::{
    CesGridInput, ElectronicState, EmbeddingConfig, ForceState, Functional, MmCharge, forces,
    model::{
        GammaReal, ScfError, ScfOptions, SolvationConfig, SpeciesPotential, StandardProfile,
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
use dft_upf::Pseudopotential;
use std::f64::consts::TAU;
use std::sync::Arc;

struct DimerFixture {
    cell: Cell,
    atoms: Vec<Atom>,
    pp_a: Pseudopotential,
    pp_b: Pseudopotential,
}

impl DimerFixture {
    fn cubic(length_bohr: f64) -> Self {
        let cell = Cell::from_user_rows_bohr([
            [length_bohr, 0.0, 0.0],
            [0.0, length_bohr, 0.0],
            [0.0, 0.0, length_bohr],
        ])
        .unwrap();
        let atoms = vec![
            Atom::new("Xa", [0.34, 0.48, 0.49]),
            Atom::new("Xb", [0.50, 0.52, 0.51]),
        ];
        let pp_a = common::potential_with_atomic_start(2.0, 0.95, false, 161, "SLA PZ");
        let pp_b = common::potential_with_atomic_start(2.0, 1.15, false, 161, "SLA PZ");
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

fn embedding_profile(threshold_ha: f64) -> Profile {
    Profile {
        beta: 0.4,
        history: 8,
        threshold_ry: 2.0 * threshold_ha,
        preconditioning: Preconditioning::Plain,
    }
    .validate()
    .unwrap()
}

fn make_options(
    cutoff_hartree: f64,
    bands: usize,
    threshold_ha: f64,
    gamma_real: GammaReal,
    grid_override: Option<[usize; 3]>,
    embedding: Option<EmbeddingConfig>,
) -> ScfOptions {
    ScfOptions {
        standard: Some(StandardProfile { threshold_ha }),
        verification: Verification::FixedPoint,
        cutoff_hartree,
        bands: Some(bands),
        gamma_real,
        functional: Functional::LdaPz,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        grid_override,
        embedding: embedding.map(Box::new),
        ..ScfOptions::default()
    }
}

fn run_scalar_with_forces(
    fixture: &DimerFixture,
    atoms: &[Atom],
    options: &ScfOptions,
    points: Vec<KPoint>,
    threshold_ha: f64,
) -> (
    dft_engine::refscf::driver::Run,
    dft_engine::forces::ForceResult,
) {
    let species = fixture.species();
    let input = StartInput {
        cell: &fixture.cell,
        atoms,
        potentials: &species,
        options,
    };
    let mut req = Request::new(embedding_profile(threshold_ha), points);
    req.derivatives = Derivatives {
        forces: true,
        stress: false,
        ..Derivatives::default()
    };
    let _scope = test_run_config().enter();
    let delivered = solve(input, req).expect("SCF + forces must succeed");
    let run = delivered.run.into_scalar().expect("scalar run");
    let force = delivered.derivatives.forces.expect("forces delivered");
    assert!(run.outcome.converged, "SCF did not converge");
    (run, force)
}

fn assert_energy_identities(label: &str, audit: &dft_engine::energy::EnergyAudit) {
    let e_tot = audit.total_hartree();
    let d_band = (e_tot - audit.band_form).abs();
    let d_hf = (e_tot - audit.harris_foulkes).abs();
    assert!(
        d_band < 1.0e-12,
        "{label}: |E_direct - E_band_form| = {d_band:e} (E_direct={e_tot}, E_band_form={})",
        audit.band_form
    );
    assert!(
        d_hf < 1.0e-9,
        "{label}: |E_direct - E_HF| = {d_hf:e} (E_direct={e_tot}, E_HF={})",
        audit.harris_foulkes
    );
}

fn max_vec_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn l3_1_zero_embedding_reproduces_pure_pw_energy_and_forces() {
    let fixture = DimerFixture::cubic(9.5);
    let dims = [20, 20, 20];
    let n_tot = dims[0] * dims[1] * dims[2];
    let thr = 1.0e-11;

    let opts_off = make_options(5.0, 4, thr, GammaReal::On, Some(dims), None);
    let (run_off, force_off) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts_off, gamma_kpoints(), thr);

    assert!(run_off.outcome.result.energy.embedding.is_none());
    assert!(force_off.embedding.is_none());
    assert!(force_off.mm_forces.is_none());
    assert!(!force_off.ledger.iter().any(|e| e.term_id == "embedding"));

    let zero_cfg = EmbeddingConfig {
        mm_charges: vec![MmCharge {
            charge_e: 0.0,
            fractional_position: [0.78, 0.22, 0.25],
            sigma_bohr: 0.6,
        }],
        ces_grid: Some(CesGridInput {
            dims,
            rho_mm_e_per_bohr3: vec![0.0; n_tot],
            v_pauli_ha: None,
        }),
        ..EmbeddingConfig::default()
    };
    let opts_zero = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(zero_cfg));
    let (run_zero, force_zero) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts_zero, gamma_kpoints(), thr);

    let emb = run_zero
        .outcome
        .result
        .energy
        .embedding
        .expect("embedding ledger present");
    assert_eq!(emb.el_mm_ha, 0.0);
    assert_eq!(emb.ion_mm_ha, 0.0);
    assert_eq!(emb.pauli_ha, 0.0);
    assert_eq!(emb.total_ha, 0.0);

    let de = (run_off.outcome.result.energy.total_hartree()
        - run_zero.outcome.result.energy.total_hartree())
    .abs();
    let df = max_vec_diff(&force_off.values, &force_zero.values);
    assert!(de < 1.0e-13, "zero-embedding energy drift: {de:e}");
    assert!(df < 1.0e-13, "zero-embedding force drift: {df:e}");
    let mm_f = force_zero.mm_forces.expect("mm_forces present");
    assert_eq!(mm_f, vec![[0.0; 3]]);
}

#[test]
fn l3_2_gamma_real_qmmm_gaussian_dipole_fd_forces_and_newtons_third_law() {
    let fixture = DimerFixture::cubic(10.5);
    let dims = [24, 24, 24];
    let thr = 1.0e-11;
    let mm_sites = vec![
        MmCharge {
            charge_e: 0.55,
            fractional_position: [0.78, 0.26, 0.30],
            sigma_bohr: 0.6,
        },
        MmCharge {
            charge_e: -0.55,
            fractional_position: [0.84, 0.38, 0.36],
            sigma_bohr: 0.6,
        },
    ];
    let cfg = EmbeddingConfig {
        mm_charges: mm_sites.clone(),
        ..EmbeddingConfig::default()
    };
    let opts = make_options(6.0, 4, thr, GammaReal::On, Some(dims), Some(cfg.clone()));
    let (run, force) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts, gamma_kpoints(), thr);

    assert_energy_identities("gamma-real QM/MM", &run.outcome.result.energy);
    let ledger = run
        .outcome
        .result
        .energy
        .embedding
        .expect("embedding ledger");
    assert_eq!(ledger.pauli_ha, 0.0);
    assert!((ledger.total_ha - (ledger.el_mm_ha + ledger.ion_mm_ha)).abs() < 1.0e-14);
    assert!(ledger.el_mm_ha.abs() > 1.0e-4);
    assert!(ledger.ion_mm_ha.abs() > 1.0e-4);

    assert!(force.embedding.is_some());
    let mm_forces = force.mm_forces.as_ref().expect("mm_forces");
    assert_eq!(mm_forces.len(), 2);
    let emb_entry = force
        .ledger
        .iter()
        .find(|e| e.term_id == "embedding")
        .expect("embedding derivative ledger entry");
    assert!(emb_entry.active && emb_entry.force_available && !emb_entry.stress_available);

    // Global Newton's 3rd Law: ||sum F_QM + sum F_MM|| < 1e-5 Ha/Bohr.
    let mut net = [0.0; 3];
    for f in force.values.iter().chain(mm_forces.iter()) {
        for a in 0..3 {
            net[a] += f[a];
        }
    }
    let net_norm = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
    assert!(
        net_norm < 1.0e-5,
        "Newton's 3rd law violated: net={net:?}, norm={net_norm:e}"
    );

    // Central FD on QM ion 0 (all 3 axes).
    let h = 5.0e-4;
    let r0_qm = fixture
        .cell
        .fractional_to_cartesian_bohr(fixture.atoms[0].fractional_position);
    for axis in 0..3 {
        let eval_qm = |delta: f64| -> f64 {
            let mut atoms = fixture.atoms.clone();
            let mut r = r0_qm;
            r[axis] += delta;
            atoms[0].fractional_position = fixture.cell.cartesian_bohr_to_fractional(r);
            let (r_out, _) = run_scalar_with_forces(&fixture, &atoms, &opts, gamma_kpoints(), thr);
            r_out.outcome.result.energy.total_hartree()
        };
        let fd = -(eval_qm(h) - eval_qm(-h)) / (2.0 * h);
        let diff = (force.values[0][axis] - fd).abs();
        assert!(
            diff < 1.0e-6,
            "Gamma-real QM FD mismatch axis={axis}: analytic={} fd={} diff={diff:e}",
            force.values[0][axis],
            fd
        );
    }

    // Central FD on MM site 0 (all 3 axes).
    let r0_mm = fixture
        .cell
        .fractional_to_cartesian_bohr(mm_sites[0].fractional_position);
    for axis in 0..3 {
        let eval_mm = |delta: f64| -> f64 {
            let mut shifted_cfg = cfg.clone();
            let mut r = r0_mm;
            r[axis] += delta;
            shifted_cfg.mm_charges[0].fractional_position =
                fixture.cell.cartesian_bohr_to_fractional(r);
            let shifted_opts =
                make_options(6.0, 4, thr, GammaReal::On, Some(dims), Some(shifted_cfg));
            let (r_out, _) = run_scalar_with_forces(
                &fixture,
                &fixture.atoms,
                &shifted_opts,
                gamma_kpoints(),
                thr,
            );
            r_out.outcome.result.energy.total_hartree()
        };
        let fd = -(eval_mm(h) - eval_mm(-h)) / (2.0 * h);
        let diff = (mm_forces[0][axis] - fd).abs();
        assert!(
            diff < 1.0e-6,
            "Gamma-real MM FD mismatch axis={axis}: analytic={} fd={} diff={diff:e}",
            mm_forces[0][axis],
            fd
        );
    }
}

#[test]
fn l3_3_complex_k_qmmm_point_and_gaussian_fd_forces_and_newtons_third_law() {
    let fixture = DimerFixture::cubic(10.0);
    let dims = [24, 24, 24];
    let thr = 1.0e-11;
    let points = monkhorst_pack([2, 1, 1], [0.0, 0.0, 0.0]).unwrap();
    assert_eq!(points.len(), 2);

    // Mix one point charge (sigma = 0.0) and one Gaussian-smeared charge (sigma = 0.6).
    let mm_sites = vec![
        MmCharge {
            charge_e: 0.45,
            fractional_position: [0.80, 0.25, 0.28],
            sigma_bohr: 0.0,
        },
        MmCharge {
            charge_e: -0.45,
            fractional_position: [0.85, 0.37, 0.35],
            sigma_bohr: 0.6,
        },
    ];
    let cfg = EmbeddingConfig {
        mm_charges: mm_sites.clone(),
        ..EmbeddingConfig::default()
    };
    let opts = make_options(5.0, 4, thr, GammaReal::Off, Some(dims), Some(cfg.clone()));
    let (run, force) = run_scalar_with_forces(&fixture, &fixture.atoms, &opts, points.clone(), thr);

    assert_energy_identities("complex-k QM/MM", &run.outcome.result.energy);
    let mm_forces = force.mm_forces.as_ref().expect("mm_forces");
    assert_eq!(mm_forces.len(), 2);

    let mut net = [0.0; 3];
    for f in force.values.iter().chain(mm_forces.iter()) {
        for a in 0..3 {
            net[a] += f[a];
        }
    }
    let net_norm = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
    assert!(
        net_norm < 1.0e-5,
        "complex-k Newton's 3rd law violated: norm={net_norm:e}"
    );

    // Central FD on QM ion 0 (axis 0 and 1) and MM site 0 (point charge, axis 0 and 1).
    let h = 5.0e-4;
    let r0_qm = fixture
        .cell
        .fractional_to_cartesian_bohr(fixture.atoms[0].fractional_position);
    for axis in 0..2 {
        let eval_qm = |delta: f64| -> f64 {
            let mut atoms = fixture.atoms.clone();
            let mut r = r0_qm;
            r[axis] += delta;
            atoms[0].fractional_position = fixture.cell.cartesian_bohr_to_fractional(r);
            let (r_out, _) = run_scalar_with_forces(&fixture, &atoms, &opts, points.clone(), thr);
            r_out.outcome.result.energy.total_hartree()
        };
        let fd = -(eval_qm(h) - eval_qm(-h)) / (2.0 * h);
        let diff = (force.values[0][axis] - fd).abs();
        assert!(
            diff < 1.0e-6,
            "complex-k QM FD mismatch axis={axis}: analytic={} fd={} diff={diff:e}",
            force.values[0][axis],
            fd
        );
    }

    let r0_mm = fixture
        .cell
        .fractional_to_cartesian_bohr(mm_sites[0].fractional_position);
    for axis in 0..2 {
        let eval_mm = |delta: f64| -> f64 {
            let mut shifted_cfg = cfg.clone();
            let mut r = r0_mm;
            r[axis] += delta;
            shifted_cfg.mm_charges[0].fractional_position =
                fixture.cell.cartesian_bohr_to_fractional(r);
            let shifted_opts =
                make_options(5.0, 4, thr, GammaReal::Off, Some(dims), Some(shifted_cfg));
            let (r_out, _) = run_scalar_with_forces(
                &fixture,
                &fixture.atoms,
                &shifted_opts,
                points.clone(),
                thr,
            );
            r_out.outcome.result.energy.total_hartree()
        };
        let fd = -(eval_mm(h) - eval_mm(-h)) / (2.0 * h);
        let diff = (mm_forces[0][axis] - fd).abs();
        assert!(
            diff < 1.0e-6,
            "complex-k MM FD mismatch axis={axis}: analytic={} fd={} diff={diff:e}",
            mm_forces[0][axis],
            fd
        );
    }
}

fn build_ces_fields(dims: [usize; 3]) -> (Vec<f64>, Vec<f64>) {
    let n_tot = dims[0] * dims[1] * dims[2];
    let mut rho_mm = vec![0.0; n_tot];
    let mut v_pauli = vec![0.0; n_tot];
    for i in 0..dims[0] {
        let fx = i as f64 / dims[0] as f64;
        for j in 0..dims[1] {
            let fy = j as f64 / dims[1] as f64;
            for k in 0..dims[2] {
                let fz = k as f64 / dims[2] as f64;
                let idx = (i * dims[1] + j) * dims[2] + k;
                // Smooth zero-mean dipole charge density on the FFT grid.
                rho_mm[idx] = 0.008 * (TAU * fx).sin() + 0.005 * (TAU * (fy + fz)).cos()
                    - 0.004 * (TAU * (fx - fy)).sin();
                // Positive Gaussian repulsive wall localized around [0.80, 0.25, 0.25].
                let dx = (fx - 0.80).rem_euclid(1.0);
                let dx = if dx > 0.5 { dx - 1.0 } else { dx };
                let dy = (fy - 0.25).rem_euclid(1.0);
                let dy = if dy > 0.5 { dy - 1.0 } else { dy };
                let dz = (fz - 0.25).rem_euclid(1.0);
                let dz = if dz > 0.5 { dz - 1.0 } else { dz };
                let d2 = dx * dx + dy * dy + dz * dz;
                v_pauli[idx] = 0.08 * (-d2 / (2.0 * 0.14 * 0.14)).exp();
            }
        }
    }
    (rho_mm, v_pauli)
}

#[test]
fn l3_4_dft_ces_3d_grid_coupling_fd_forces_and_zero_mode_invariance() {
    let fixture = DimerFixture::cubic(10.0);
    let dims = [24, 24, 24];
    let thr = 1.0e-11;
    let (rho_mm, v_pauli) = build_ces_fields(dims);

    let cfg = EmbeddingConfig {
        ces_grid: Some(CesGridInput {
            dims,
            rho_mm_e_per_bohr3: rho_mm.clone(),
            v_pauli_ha: Some(v_pauli.clone()),
        }),
        ..EmbeddingConfig::default()
    };
    let opts = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(cfg));
    let (run, force) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts, gamma_kpoints(), thr);

    assert_energy_identities("DFT-CES(2) 3D grid", &run.outcome.result.energy);
    let ledger = run
        .outcome
        .result
        .energy
        .embedding
        .expect("embedding ledger");
    assert!(ledger.pauli_ha > 0.0, "expected positive Pauli energy");
    assert!(ledger.el_mm_ha.abs() > 1.0e-5);
    assert!(ledger.ion_mm_ha.abs() > 1.0e-5);
    assert!(
        (ledger.total_ha - (ledger.el_mm_ha + ledger.ion_mm_ha + ledger.pauli_ha)).abs() < 1.0e-14
    );
    assert!(force.embedding.is_some());
    assert!(force.mm_forces.is_none());

    // Central FD on QM ion 0 (all 3 axes).
    let h = 5.0e-4;
    let r0_qm = fixture
        .cell
        .fractional_to_cartesian_bohr(fixture.atoms[0].fractional_position);
    for axis in 0..3 {
        let eval_qm = |delta: f64| -> f64 {
            let mut atoms = fixture.atoms.clone();
            let mut r = r0_qm;
            r[axis] += delta;
            atoms[0].fractional_position = fixture.cell.cartesian_bohr_to_fractional(r);
            let (r_out, _) = run_scalar_with_forces(&fixture, &atoms, &opts, gamma_kpoints(), thr);
            r_out.outcome.result.energy.total_hartree()
        };
        let fd = -(eval_qm(h) - eval_qm(-h)) / (2.0 * h);
        let diff = (force.values[0][axis] - fd).abs();
        assert!(
            diff < 1.0e-6,
            "DFT-CES QM FD mismatch axis={axis}: analytic={} fd={} diff={diff:e}",
            force.values[0][axis],
            fd
        );
    }

    // Zero-mode gauge invariance:
    // (a) Shifting rho_mm by a constant leaves zero-mean phi_mm, total energy, and forces invariant.
    let rho_shifted: Vec<f64> = rho_mm.iter().map(|&r| r + 0.015).collect();
    let cfg_rho_shift = EmbeddingConfig {
        ces_grid: Some(CesGridInput {
            dims,
            rho_mm_e_per_bohr3: rho_shifted,
            v_pauli_ha: Some(v_pauli.clone()),
        }),
        ..EmbeddingConfig::default()
    };
    let opts_rho_shift = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(cfg_rho_shift));
    let (run_rho_shift, force_rho_shift) = run_scalar_with_forces(
        &fixture,
        &fixture.atoms,
        &opts_rho_shift,
        gamma_kpoints(),
        thr,
    );
    assert!(
        (run_rho_shift.outcome.result.energy.total_hartree()
            - run.outcome.result.energy.total_hartree())
        .abs()
            < 1.0e-12
    );
    assert!(max_vec_diff(&force_rho_shift.values, &force.values) < 1.0e-12);

    // (b) Shifting v_pauli by +c shifts total energy by N_e * c while leaving forces invariant,
    // which is equivalent to phi_mm -> phi_mm + c (delta E_el = -N_e*c, delta E_ion = +Q_ion*c,
    // canceling identically for neutral QM Q_ion == N_e = 4).
    let c_shift = 0.03;
    let v_pauli_shifted: Vec<f64> = v_pauli.iter().map(|&v| v + c_shift).collect();
    let cfg_v_shift = EmbeddingConfig {
        ces_grid: Some(CesGridInput {
            dims,
            rho_mm_e_per_bohr3: rho_mm,
            v_pauli_ha: Some(v_pauli_shifted),
        }),
        ..EmbeddingConfig::default()
    };
    let opts_v_shift = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(cfg_v_shift));
    let (run_v_shift, force_v_shift) = run_scalar_with_forces(
        &fixture,
        &fixture.atoms,
        &opts_v_shift,
        gamma_kpoints(),
        thr,
    );
    let n_el = 4.0;
    let de = run_v_shift.outcome.result.energy.total_hartree()
        - run.outcome.result.energy.total_hartree();
    assert!(
        (de - n_el * c_shift).abs() < 1.0e-11,
        "constant Pauli shift mismatch: dE={de} expected={}",
        n_el * c_shift
    );
    assert!(max_vec_diff(&force_v_shift.values, &force.values) < 1.0e-11);
}

#[test]
fn l3_5_simulated_mpi_4_rank_parity_for_qmmm_and_dft_ces() {
    let fixture = DimerFixture::cubic(10.0);
    let dims = [24, 24, 24];
    let thr = 1.0e-11;

    // Case A: QM/MM Gaussian dipole.
    let qmmm_cfg = EmbeddingConfig {
        mm_charges: vec![
            MmCharge {
                charge_e: 0.50,
                fractional_position: [0.79, 0.24, 0.29],
                sigma_bohr: 0.6,
            },
            MmCharge {
                charge_e: -0.50,
                fractional_position: [0.85, 0.36, 0.35],
                sigma_bohr: 0.6,
            },
        ],
        ..EmbeddingConfig::default()
    };
    let opts_qmmm = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(qmmm_cfg));
    let (run_p1, force_p1) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts_qmmm, gamma_kpoints(), thr);

    let mpi_qmmm = simulate(4, |comm| {
        parallel::set_communicator(Some(Arc::new(comm.clone())));
        let (r, f) =
            run_scalar_with_forces(&fixture, &fixture.atoms, &opts_qmmm, gamma_kpoints(), thr);
        parallel::set_communicator(None);
        (
            r.outcome.result.energy.total_hartree(),
            r.outcome.result.energy.embedding.unwrap(),
            f.values,
            f.mm_forces.unwrap(),
        )
    });
    for (rank, (e, led, fq, fm)) in mpi_qmmm.iter().enumerate() {
        assert!(
            (*e - run_p1.outcome.result.energy.total_hartree()).abs() < 1.0e-12,
            "QM/MM MPI rank {rank} energy diff: {:e}",
            (*e - run_p1.outcome.result.energy.total_hartree()).abs()
        );
        assert!(
            (led.total_ha - run_p1.outcome.result.energy.embedding.unwrap().total_ha).abs()
                < 1.0e-12
        );
        assert!(
            max_vec_diff(fq, &force_p1.values) < 1.0e-12,
            "QM/MM MPI rank {rank} QM force diff: {:e}",
            max_vec_diff(fq, &force_p1.values)
        );
        assert!(
            max_vec_diff(fm, force_p1.mm_forces.as_ref().unwrap()) < 1.0e-12,
            "QM/MM MPI rank {rank} MM force diff: {:e}",
            max_vec_diff(fm, force_p1.mm_forces.as_ref().unwrap())
        );
    }

    // Case B: DFT-CES(2) 3D grid coupling (`rho_mm + v_pauli`).
    let (rho_mm, v_pauli) = build_ces_fields(dims);
    let ces_cfg = EmbeddingConfig {
        ces_grid: Some(CesGridInput {
            dims,
            rho_mm_e_per_bohr3: rho_mm,
            v_pauli_ha: Some(v_pauli),
        }),
        ..EmbeddingConfig::default()
    };
    let opts_ces = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(ces_cfg));
    let (ces_p1, ces_f1) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts_ces, gamma_kpoints(), thr);

    let mpi_ces = simulate(4, |comm| {
        parallel::set_communicator(Some(Arc::new(comm.clone())));
        let (r, f) =
            run_scalar_with_forces(&fixture, &fixture.atoms, &opts_ces, gamma_kpoints(), thr);
        parallel::set_communicator(None);
        (
            r.outcome.result.energy.total_hartree(),
            r.outcome.result.energy.embedding.unwrap(),
            f.values,
        )
    });
    for (rank, (e, led, fq)) in mpi_ces.iter().enumerate() {
        assert!(
            (*e - ces_p1.outcome.result.energy.total_hartree()).abs() < 1.0e-12,
            "DFT-CES MPI rank {rank} energy diff: {:e}",
            (*e - ces_p1.outcome.result.energy.total_hartree()).abs()
        );
        assert!(
            (led.total_ha - ces_p1.outcome.result.energy.embedding.unwrap().total_ha).abs()
                < 1.0e-12
        );
        assert!(
            max_vec_diff(fq, &ces_f1.values) < 1.0e-12,
            "DFT-CES MPI rank {rank} QM force diff: {:e}",
            max_vec_diff(fq, &ces_f1.values)
        );
    }
}

#[test]
fn l3_6_fail_closed_guards_solvation_gc_stress_and_symmetry() {
    let fixture = DimerFixture::cubic(10.0);
    let dims = [24, 24, 24];
    let thr = 1.0e-10;
    let species = fixture.species();
    let cfg = EmbeddingConfig {
        mm_charges: vec![MmCharge {
            charge_e: 0.25,
            fractional_position: [0.80, 0.25, 0.25],
            sigma_bohr: 0.6,
        }],
        ..EmbeddingConfig::default()
    };

    let _scope = test_run_config().enter();
    // 1. Embedding + solvation rejected.
    let mut opts_solv = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(cfg.clone()));
    opts_solv.solvation = Some(Box::new(SolvationConfig::default()));
    let err_solv = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts_solv,
        },
        Request::new(embedding_profile(thr), gamma_kpoints()),
    )
    .err()
    .expect("embedding + solvation must fail closed");
    assert!(matches!(err_solv, ScfError::InvalidInput(_)));

    // 2. Embedding + grand-canonical DFT rejected.
    let opts_gc = make_options(5.0, 4, thr, GammaReal::Off, Some(dims), Some(cfg.clone()));
    let mut req_gc = Request::new(embedding_profile(thr), gamma_kpoints());
    req_gc.policy = Some(Policy::GrandCanonical {
        mu_ha: -0.15,
        theta_ha: 0.01,
        band_cap: 6,
    });
    let err_gc = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts_gc,
        },
        req_gc,
    )
    .err()
    .expect("embedding + grand-canonical must fail closed");
    assert!(matches!(err_gc, ScfError::InvalidInput(_)));

    // 3. Embedding + crystal symmetry rejected.
    let kpts = monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0]).unwrap();
    let sym = symmetry::Prepared::new(&fixture.cell, &fixture.atoms, &kpts, 1.0e-5, true).unwrap();
    let opts_sym = make_options(5.0, 4, thr, GammaReal::Off, Some(dims), Some(cfg.clone()));
    let mut req_sym = Request::new(embedding_profile(thr), kpts);
    req_sym.symmetry = Some(sym);
    let err_sym = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts_sym,
        },
        req_sym,
    )
    .err()
    .expect("embedding + crystal symmetry must fail closed");
    assert!(matches!(err_sym, ScfError::InvalidInput(_)));

    // 4. Embedding + stress rejected.
    let opts_stress = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(cfg.clone()));
    let mut req_stress = Request::new(embedding_profile(thr), gamma_kpoints());
    req_stress.derivatives = Derivatives {
        forces: true,
        stress: true,
        ..Derivatives::default()
    };
    let err_stress = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts_stress,
        },
        req_stress,
    )
    .err()
    .expect("embedding + stress must fail closed");
    assert!(matches!(err_stress, ScfError::InvalidInput(_)));

    // 5. Model identity mismatch in forces() rejected if MM charge changes post-SCF.
    let opts_ok = make_options(5.0, 4, thr, GammaReal::On, Some(dims), Some(cfg));
    let (run_ok, _) =
        run_scalar_with_forces(&fixture, &fixture.atoms, &opts_ok, gamma_kpoints(), thr);
    let mut altered_opts = opts_ok.clone();
    altered_opts.embedding.as_mut().unwrap().mm_charges[0].charge_e = 0.30;
    let err_id = forces(&ForceState {
        cell: &fixture.cell,
        atoms: &fixture.atoms,
        potentials: &species,
        options: &altered_opts,
        electronic: ElectronicState::Fixed(&run_ok.outcome.result),
        density_floor: None,
        symmetry: &[],
    })
    .expect_err("altered embedding config must fail ForceIdentity check");
    assert!(matches!(err_id, ScfError::InvalidInput(_)));

    // 6. Fermi-Dirac electronic driver with embedding + symmetry rejected.
    let mut req_fd_sym = Request::new(embedding_profile(thr), gamma_kpoints());
    req_fd_sym.policy = Some(Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 6,
    });
    let sym_g = symmetry::Prepared::new(
        &fixture.cell,
        &fixture.atoms,
        &gamma_kpoints(),
        1.0e-5,
        true,
    )
    .unwrap();
    req_fd_sym.symmetry = Some(sym_g);
    let err_fd_sym = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts_sym,
        },
        req_fd_sym,
    )
    .err()
    .expect("electronic driver with embedding + symmetry must fail closed");
    assert!(matches!(err_fd_sym, ScfError::InvalidInput(_)));
}
