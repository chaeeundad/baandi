//! Verification-Driven Development (VDD) tests for Phase 1B native central
//! finite-difference phonons (`dft_engine::phonon`).
//!
//! Covers:
//! 1. Force-constant sign and spectroscopic unit exactness (`a.u.`, `THz`, `cm^-1`, `meV`)
//!    on an anisotropic heteronuclear diatomic spring.
//! 2. Exact 1D and 3D harmonic crystal phonon dispersion across commensurate and
//!    incommensurate `q`-points (including Wigner-Seitz boundary multiplicity `n_ws > 1`,
//!    skewed cells, and exact equivalence between reference-cell translational reduction
//!    `6 * N_prim` and full-supercell displacement `6 * N_prim * S`).
//! 3. Acoustic sum rule (ASR) before vs after (`Simple` and `Iterative`), verifying
//!    nonzero raw acoustic frequencies under translational drift, exact zeroing after ASR,
//!    preservation of optical modes, and faithful pre-symmetrization asymmetry reporting.
//! 4. Imaginary mode preservation on a double-well / saddle-point potential
//!    (`eigenvalue_au2 < 0`, `is_imaginary = true`, negative signed frequencies — NEVER clamped).
//! 5. Displacement `delta` convergence (`0.02, 0.01, 0.005` Bohr -> exact `O(delta^2)` scaling)
//!    and supercell convergence (`1x1x1` vs `2x1x1` vs `4x1x1` on 1st+2nd-neighbor crystal).
//! 6. Fail-closed validation and mid-sweep evaluator failure handling.
//! 7. Real BAANDI norm-conserving pure-PW Gamma phonon calculation (`NcPurePwEvaluator`),
//!    verifying 3 zero acoustic modes after ASR, Hermiticity, warm-start consistency, and
//!    cross-checking the optical mode eigenvalue against an independent direct total-energy
//!    second derivative `(E(+eta) - 2 E(0) + E(-eta)) / eta^2` along the optical eigenvector.

#[allow(dead_code)]
mod common;

use dft_engine::{
    GammaReal, ScfError, ScfOptions, SpeciesPotential, StandardProfile, StartDensity,
    StartWavefunctions,
    ionic::{ForceEvaluator, IonicEvaluation, NcPurePwConfig, NcPurePwEvaluator},
    phonon::{
        AsrMode, PhononSettings, SupercellMap, apply_asr_detailed, is_commensurate_q,
        is_gamma_modulo_reciprocal, run_fd_phonons, run_fd_phonons_full_supercell,
    },
    refscf::{delivered::IonicSeed, profile::Profile},
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_units::dynamics::{
    amu_to_me, omega_au_to_cm_inv, omega_au_to_mev, omega_au_to_thz, signed_omega_au,
};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

fn eval_ok(energy: f64, forces: Vec<[f64; 3]>) -> IonicEvaluation {
    IonicEvaluation {
        potential_energy_ha: energy,
        forces_ha_bohr: forces,
        scf_iterations: 0,
        verified: true,
        verification_coulomb_error_ha: Some(0.0),
        density_residual: 0.0,
        seed: None,
    }
}

/// Anisotropic heteronuclear diatomic spring with optional anharmonic quartic
/// term `0.25 * c4 * (du_a)^4` and optional translational-violation trap/drift.
struct DiatomicModel {
    eq_cart: [[f64; 3]; 2],
    k: [f64; 3],
    c4: [f64; 3],
    /// Optional per-atom harmonic trap `0.5 * trap * |u_i|^2` breaking translational invariance.
    trap_k: f64,
    /// Optional asymmetric force perturbation `F_{1,x} += asym_eps * u_{0,y}` (non-conservative).
    asym_eps: f64,
}

impl ForceEvaluator for DiatomicModel {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        assert_eq!(atoms.len(), 2);
        let r0 = cell.fractional_to_cartesian_bohr(atoms[0].fractional_position);
        let r1 = cell.fractional_to_cartesian_bohr(atoms[1].fractional_position);
        let u0: [f64; 3] = std::array::from_fn(|a| r0[a] - self.eq_cart[0][a]);
        let u1: [f64; 3] = std::array::from_fn(|a| r1[a] - self.eq_cart[1][a]);

        let mut energy = 0.0;
        let mut f0 = [0.0; 3];
        let mut f1 = [0.0; 3];
        for a in 0..3 {
            let d = u1[a] - u0[a];
            energy += 0.5 * self.k[a] * d * d + 0.25 * self.c4[a] * d.powi(4);
            let f_spring = self.k[a] * d + self.c4[a] * d.powi(3);
            f0[a] = f_spring - self.trap_k * u0[a];
            f1[a] = -f_spring - self.trap_k * u1[a];
            energy += 0.5 * self.trap_k * (u0[a] * u0[a] + u1[a] * u1[a]);
        }
        f1[0] += self.asym_eps * u0[1];
        Ok(eval_ok(energy, vec![f0, f1]))
    }
}

/// Periodic 3D harmonic crystal with 1st- and optional 2nd-neighbor springs along
/// each primitive lattice direction (`k1[d]` and `k2[d]`) acting on Cartesian
/// displacement components.
struct PeriodicCrystalModel {
    prim_cell: Cell,
    supercell: [usize; 3],
    eq_cart: Vec<[f64; 3]>,
    k1: [f64; 3],
    k2: [f64; 3],
    /// Maps each supercell atom index to its `[r0, r1, r2]` cell shift.
    shifts: Vec<[i32; 3]>,
    map: SupercellMap,
}

impl PeriodicCrystalModel {
    fn new(prim_cell: &Cell, supercell: [usize; 3], k1: [f64; 3], k2: [f64; 3]) -> Self {
        let prim_atoms = [Atom::new("Si", [0.0; 3])];
        let map = SupercellMap::build(prim_cell, &prim_atoms, supercell).unwrap();
        let eq_cart = map
            .supercell_atoms
            .iter()
            .map(|a| {
                map.supercell_cell
                    .fractional_to_cartesian_bohr(a.fractional_position)
            })
            .collect();
        let shifts = map.atom_map.iter().map(|m| m.cell_shift).collect();
        Self {
            prim_cell: prim_cell.clone(),
            supercell,
            eq_cart,
            k1,
            k2,
            shifts,
            map,
        }
    }

    fn exact_omega_sq(&self, q: [f64; 3], axis: usize, mass_me: f64) -> f64 {
        let _ = (&self.prim_cell, &self.supercell);
        let q_a = q[axis];
        (2.0 * self.k1[axis] * (1.0 - (TAU * q_a).cos())
            + 2.0 * self.k2[axis] * (1.0 - (2.0 * TAU * q_a).cos()))
            / mass_me
    }
}

impl ForceEvaluator for PeriodicCrystalModel {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let n = atoms.len();
        let u: Vec<[f64; 3]> = atoms
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let r = cell.fractional_to_cartesian_bohr(a.fractional_position);
                [
                    r[0] - self.eq_cart[i][0],
                    r[1] - self.eq_cart[i][1],
                    r[2] - self.eq_cart[i][2],
                ]
            })
            .collect();

        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; n];
        for i in 0..n {
            let s = self.shifts[i];
            for dir in 0..3 {
                // 1st-neighbor bond along lattice direction `dir` (stiffness k1[dir] on Cartesian axis `dir`)
                if self.k1[dir] != 0.0 {
                    let mut sp = s;
                    sp[dir] += 1;
                    let j = self.map.supercell_index(0, sp);
                    let diff = u[j][dir] - u[i][dir];
                    energy += 0.5 * self.k1[dir] * diff * diff;
                    forces[i][dir] += self.k1[dir] * diff;
                    forces[j][dir] -= self.k1[dir] * diff;
                }
                // 2nd-neighbor bond along lattice direction `dir`
                if self.k2[dir] != 0.0 {
                    let mut sp2 = s;
                    sp2[dir] += 2;
                    let j2 = self.map.supercell_index(0, sp2);
                    let diff2 = u[j2][dir] - u[i][dir];
                    energy += 0.5 * self.k2[dir] * diff2 * diff2;
                    forces[i][dir] += self.k2[dir] * diff2;
                    forces[j2][dir] -= self.k2[dir] * diff2;
                }
            }
        }
        Ok(eval_ok(energy, forces))
    }
}

/// Single-atom double-well / saddle-point potential:
/// `V(x, y, z) = -0.5 * k_unstable * x^2 + 0.25 * c4 * x^4 + 0.5 * k_y * y^2 + 0.5 * k_z * z^2`.
struct SaddlePointModel {
    eq_cart: [f64; 3],
    k_unstable: f64,
    c4: f64,
    k_y: f64,
    k_z: f64,
}

impl ForceEvaluator for SaddlePointModel {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        assert_eq!(atoms.len(), 1);
        let r = cell.fractional_to_cartesian_bohr(atoms[0].fractional_position);
        let x = r[0] - self.eq_cart[0];
        let y = r[1] - self.eq_cart[1];
        let z = r[2] - self.eq_cart[2];
        let energy = -0.5 * self.k_unstable * x * x
            + 0.25 * self.c4 * x.powi(4)
            + 0.5 * self.k_y * y * y
            + 0.5 * self.k_z * z * z;
        let fx = self.k_unstable * x - self.c4 * x.powi(3);
        let fy = -self.k_y * y;
        let fz = -self.k_z * z;
        Ok(eval_ok(energy, vec![[fx, fy, fz]]))
    }
}

/// Evaluator that fails on the `fail_on_call`-th invocation to test fail-closed behavior.
struct FailingEvaluator {
    calls: usize,
    fail_on_call: usize,
}

impl ForceEvaluator for FailingEvaluator {
    fn evaluate(
        &mut self,
        _cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        self.calls += 1;
        if self.calls == self.fail_on_call {
            return Err(ScfError::NotConverged { history: vec![] });
        }
        Ok(eval_ok(0.0, vec![[0.0; 3]; atoms.len()]))
    }
}

#[test]
fn harmonic_diatomic_sign_and_spectroscopic_units_exact() {
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let atoms = [
        Atom::new("H", [0.4, 0.5, 0.5]),
        Atom::new("C", [0.5, 0.5, 0.5]),
    ];
    let eq_cart = [
        cell.fractional_to_cartesian_bohr(atoms[0].fractional_position),
        cell.fractional_to_cartesian_bohr(atoms[1].fractional_position),
    ];
    let k = [0.35, 0.12, 0.21]; // Ha / Bohr^2
    let mut model = DiatomicModel {
        eq_cart,
        k,
        c4: [0.0; 3],
        trap_k: 0.0,
        asym_eps: 0.0,
    };

    let mut overrides = BTreeMap::new();
    overrides.insert("H".to_string(), 1.008);
    overrides.insert("C".to_string(), 12.011);
    let settings = PhononSettings {
        displacement_bohr: 0.01,
        supercell: [1, 1, 1],
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: vec![[0.0; 3]],
        warm_start: false,
        mass_overrides_amu: overrides,
        evaluate_equilibrium: true,
    };

    let empty_pp: &[SpeciesPotential<'_>] = &[];
    let res = run_fd_phonons(&mut model, &cell, &atoms, empty_pp, &settings).unwrap();

    // 1 equilibrium + 6 * 2 displacements = 13 evaluations
    assert_eq!(res.total_evaluations, 13);
    assert!(res.asymmetry_max_ha_bohr2 < 1.0e-13);
    assert!(res.asr_residual_before_ha_bohr2 < 1.0e-13);
    assert!(res.asr_residual_after_ha_bohr2 < 1.0e-14);

    // Verify exact sign convention: Phi_{(0,a),(0,a)} = +k_a > 0, Phi_{(0,a),(1,a)} = -k_a < 0.
    for (a, &ka) in k.iter().enumerate() {
        assert!(
            (res.raw_force_constants_ha_bohr2[a][a] - ka).abs() < 1.0e-12,
            "on-site force constant sign/value mismatch along axis {a}"
        );
        assert!(
            (res.raw_force_constants_ha_bohr2[a][3 + a] + ka).abs() < 1.0e-12,
            "off-site force constant sign/value mismatch along axis {a}"
        );
        assert!(
            (res.raw_force_constants_ha_bohr2[3 + a][3 + a] - ka).abs() < 1.0e-12,
            "atom 1 on-site force constant mismatch along axis {a}"
        );
    }

    // Exact analytic eigenvalues: 3 zero acoustic modes + 3 optical modes k_a / mu.
    let m1 = amu_to_me(1.008);
    let m2 = amu_to_me(12.011);
    let mu = (m1 * m2) / (m1 + m2);
    let mut expected_eigs = [0.0, 0.0, 0.0, k[0] / mu, k[1] / mu, k[2] / mu];
    expected_eigs.sort_by(|a, b| a.total_cmp(b));

    let gamma = &res.q_results[0].asr;
    assert!(gamma.hermiticity_defect < 1.0e-15);
    for m in 0..3 {
        assert!(
            gamma.eigenvalues_au2[m].abs() < 1.0e-16,
            "acoustic mode {m} not zero: {:e}",
            gamma.eigenvalues_au2[m]
        );
        // Machine-epsilon roundoff on eigenvalue (~1e-20 au^-2) maps via sqrt to ~1e-6 THz
        // when eigenvalues are never clamped to zero.
        assert!(
            gamma.frequencies_thz[m].abs() < 1.0e-4,
            "acoustic mode {m} frequency too large: {:e} THz (eig={:e} au^-2)",
            gamma.frequencies_thz[m],
            gamma.eigenvalues_au2[m]
        );
    }
    for (m, &lam_exp) in expected_eigs.iter().enumerate().skip(3) {
        let omega_exp = signed_omega_au(lam_exp);
        let thz_exp = omega_au_to_thz(omega_exp);
        let cm_exp = omega_au_to_cm_inv(omega_exp);
        let mev_exp = omega_au_to_mev(omega_exp);

        assert!(!gamma.is_imaginary[m]);
        assert!((gamma.eigenvalues_au2[m] - lam_exp).abs() / lam_exp < 1.0e-12);
        assert!((gamma.angular_frequencies_au[m] - omega_exp).abs() / omega_exp < 1.0e-12);
        assert!((gamma.frequencies_thz[m] - thz_exp).abs() / thz_exp < 1.0e-12);
        assert!((gamma.frequencies_cm_inv[m] - cm_exp).abs() / cm_exp < 1.0e-12);
        assert!((gamma.frequencies_mev[m] - mev_exp).abs() / mev_exp < 1.0e-12);
    }
}

#[test]
fn harmonic_crystal_1d_and_3d_supercell_dispersion_and_full_supercell_equivalence() {
    let prim_cell =
        Cell::from_user_rows_bohr([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
    let prim_atoms = [Atom::new("Si", [0.0; 3])];
    let mass_me = amu_to_me(28.085);
    let empty_pp: &[SpeciesPotential<'_>] = &[];

    // 1D nearest-neighbor chain on [4, 1, 1] AND [2, 1, 1] (tests WS boundary n_ws = 2!).
    let q_1d = vec![
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.17, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.37, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ];
    for supercell in [[4, 1, 1], [2, 1, 1]] {
        let mut model =
            PeriodicCrystalModel::new(&prim_cell, supercell, [0.18, 0.0, 0.0], [0.0; 3]);
        let settings = PhononSettings {
            displacement_bohr: 0.01,
            supercell,
            asr: AsrMode::Simple,
            symmetrize_force_constants: true,
            q_points: q_1d.clone(),
            warm_start: false,
            evaluate_equilibrium: false,
            ..PhononSettings::default()
        };
        let res = run_fd_phonons(&mut model, &prim_cell, &prim_atoms, empty_pp, &settings).unwrap();
        assert_eq!(res.total_evaluations, 6); // 6 * N_prim = 6
        assert!(res.asymmetry_max_ha_bohr2 < 1.0e-13);

        for qr in &res.q_results {
            assert!(
                qr.asr.hermiticity_defect < 1.0e-14,
                "Hermiticity defect {} too large at q={:?} for supercell={supercell:?}",
                qr.asr.hermiticity_defect,
                qr.q_fractional
            );
            let exact_x = model.exact_omega_sq(qr.q_fractional, 0, mass_me);
            let got_max = qr.asr.eigenvalues_au2[2];
            assert!(
                (got_max - exact_x).abs() <= 1.0e-12 * exact_x.max(1.0e-10),
                "1D dispersion mismatch at q={:?} sc={supercell:?}: got={got_max:e}, exact={exact_x:e}",
                qr.q_fractional
            );
            // Transverse y, z modes are flat zero.
            assert!(qr.asr.eigenvalues_au2[0].abs() < 1.0e-16);
            assert!(qr.asr.eigenvalues_au2[1].abs() < 1.0e-16);
        }
    }

    // 3D anisotropic crystal on [2, 2, 2] supercell + exact equivalence with full-supercell displacement!
    let sc3 = [2, 2, 2];
    let q_3d = vec![
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.2, 0.35, 0.45],
        [0.5, 0.5, 0.5],
    ];
    let settings_3d = PhononSettings {
        displacement_bohr: 0.01,
        supercell: sc3,
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: q_3d,
        warm_start: false,
        evaluate_equilibrium: false,
        ..PhononSettings::default()
    };
    let mut model_red = PeriodicCrystalModel::new(&prim_cell, sc3, [0.15, 0.25, 0.40], [0.0; 3]);
    let res_red = run_fd_phonons(
        &mut model_red,
        &prim_cell,
        &prim_atoms,
        empty_pp,
        &settings_3d,
    )
    .unwrap();
    let mut model_full = PeriodicCrystalModel::new(&prim_cell, sc3, [0.15, 0.25, 0.40], [0.0; 3]);
    let res_full = run_fd_phonons_full_supercell(
        &mut model_full,
        &prim_cell,
        &prim_atoms,
        empty_pp,
        &settings_3d,
    )
    .unwrap();

    assert_eq!(res_red.total_evaluations, 6);
    assert_eq!(res_full.total_evaluations, 6 * 8);

    // Exact force-constant matrix equivalence between 6*N_prim and 6*N_prim*S.
    let mut max_phi_diff = 0.0_f64;
    for i in 0..res_red.raw_force_constants_ha_bohr2.len() {
        for j in 0..res_red.raw_force_constants_ha_bohr2[i].len() {
            max_phi_diff = max_phi_diff.max(
                (res_red.raw_force_constants_ha_bohr2[i][j]
                    - res_full.raw_force_constants_ha_bohr2[i][j])
                    .abs(),
            );
        }
    }
    assert!(
        max_phi_diff < 1.0e-13,
        "reduced vs full supercell Phi diff = {max_phi_diff:e}"
    );

    // Verify exact 3D dispersion against analytic eigenvalues at every q-point.
    for (qr_red, qr_full) in res_red.q_results.iter().zip(&res_full.q_results) {
        assert!(qr_red.asr.hermiticity_defect < 1.0e-14);
        let mut exact = [
            model_red.exact_omega_sq(qr_red.q_fractional, 0, mass_me),
            model_red.exact_omega_sq(qr_red.q_fractional, 1, mass_me),
            model_red.exact_omega_sq(qr_red.q_fractional, 2, mass_me),
        ];
        exact.sort_by(|a, b| a.total_cmp(b));
        for (m, &exact_m) in exact.iter().enumerate() {
            let err_analytic = (qr_red.asr.eigenvalues_au2[m] - exact_m).abs();
            let err_equiv = (qr_red.asr.eigenvalues_au2[m] - qr_full.asr.eigenvalues_au2[m]).abs();
            assert!(
                err_analytic <= 1.0e-12 * exact_m.max(1.0e-10),
                "3D dispersion mismatch at q={:?} mode {m}: got={:e} exact={:e}",
                qr_red.q_fractional,
                qr_red.asr.eigenvalues_au2[m],
                exact_m
            );
            assert!(err_equiv < 1.0e-14);
        }
    }
}

#[test]
fn skewed_fcc_supercell_dynamical_matrix_is_strictly_hermitian() {
    let a = 10.261_212_856_717_933;
    let prim_cell = Cell::from_user_rows_bohr([
        [0.0, a / 2.0, a / 2.0],
        [a / 2.0, 0.0, a / 2.0],
        [a / 2.0, a / 2.0, 0.0],
    ])
    .unwrap();
    let prim_atoms = [Atom::new("Si", [0.0; 3])];
    let sc = [2, 2, 2];
    let mut model = PeriodicCrystalModel::new(&prim_cell, sc, [0.11, 0.17, 0.23], [0.0; 3]);
    let settings = PhononSettings {
        displacement_bohr: 0.01,
        supercell: sc,
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.5],      // X
            [0.5, 0.5, 0.5],      // L
            [0.375, 0.375, 0.75], // K
            [0.13, 0.29, 0.41],   // general incommensurate point
        ],
        warm_start: false,
        evaluate_equilibrium: false,
        ..PhononSettings::default()
    };
    let res = run_fd_phonons(&mut model, &prim_cell, &prim_atoms, &[], &settings).unwrap();
    for qr in &res.q_results {
        assert!(
            qr.raw.hermiticity_defect < 1.0e-14,
            "FCC raw Hermiticity defect {:e} at q={:?}",
            qr.raw.hermiticity_defect,
            qr.q_fractional
        );
        assert!(
            qr.asr.hermiticity_defect < 1.0e-14,
            "FCC asr Hermiticity defect {:e} at q={:?}",
            qr.asr.hermiticity_defect,
            qr.q_fractional
        );
    }
}

#[test]
fn asr_zeroes_acoustic_modes_while_preserving_optical_modes_and_recording_raw_asymmetry() {
    let cell =
        Cell::from_user_rows_bohr([[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]]).unwrap();
    let atoms = [
        Atom::new("Si", [0.35, 0.5, 0.5]),
        Atom::new("Si", [0.65, 0.5, 0.5]),
    ];
    let eq_cart = [
        cell.fractional_to_cartesian_bohr(atoms[0].fractional_position),
        cell.fractional_to_cartesian_bohr(atoms[1].fractional_position),
    ];
    let k = [0.30, 0.15, 0.20];
    // Add a uniform constant-shift translational violation (same force constant
    // offset across all pairs via a uniform trap) AND a tiny asymmetric perturbation.
    // Note: for equal masses m1 = m2 = m, double-centering subtracts trap_k/2 from
    // diagonal and adds trap_k/2 to off-diagonal; to test pure translational drift
    // that leaves the optical subspace strictly orthogonal, add a uniform pair drift
    // F_j(u) -= drift * (u_0 + u_1) -> Phi += drift * [[1, 1], [1, 1]]!
    struct UniformDriftDiatomic {
        eq_cart: [[f64; 3]; 2],
        k: [f64; 3],
        drift_k: f64,
        asym_eps: f64,
    }
    impl ForceEvaluator for UniformDriftDiatomic {
        fn evaluate(
            &mut self,
            cell: &Cell,
            atoms: &[Atom],
            _seed: Option<&IonicSeed>,
        ) -> Result<IonicEvaluation, ScfError> {
            let r0 = cell.fractional_to_cartesian_bohr(atoms[0].fractional_position);
            let r1 = cell.fractional_to_cartesian_bohr(atoms[1].fractional_position);
            let u0: [f64; 3] = std::array::from_fn(|a| r0[a] - self.eq_cart[0][a]);
            let u1: [f64; 3] = std::array::from_fn(|a| r1[a] - self.eq_cart[1][a]);
            let mut f0 = [0.0; 3];
            let mut f1 = [0.0; 3];
            for a in 0..3 {
                let d = u1[a] - u0[a];
                let com_sum = u0[a] + u1[a];
                f0[a] = self.k[a] * d - self.drift_k * com_sum;
                f1[a] = -self.k[a] * d - self.drift_k * com_sum;
            }
            // Deliberate non-symmetric perturbation to verify pre-symmetrization audit:
            f1[0] += self.asym_eps * u0[1];
            Ok(eval_ok(0.0, vec![f0, f1]))
        }
    }

    let drift_k = 0.004; // Ha / Bohr^2
    let asym_eps = 1.5e-5; // Ha / Bohr^2
    let mass_me = amu_to_me(28.085);
    let mu = 0.5 * mass_me;

    for mode in [
        AsrMode::Simple,
        AsrMode::Iterative {
            max_iterations: 200,
            tolerance: 1.0e-13,
        },
    ] {
        let mut model = UniformDriftDiatomic {
            eq_cart,
            k,
            drift_k,
            asym_eps,
        };
        let settings = PhononSettings {
            displacement_bohr: 0.01,
            supercell: [1, 1, 1],
            asr: mode,
            symmetrize_force_constants: true,
            q_points: vec![[0.0; 3]],
            warm_start: false,
            evaluate_equilibrium: false,
            ..PhononSettings::default()
        };
        let res = run_fd_phonons(&mut model, &cell, &atoms, &[], &settings).unwrap();

        // Raw asymmetry MUST be recorded BEFORE symmetrization.
        assert!(
            (res.asymmetry_max_ha_bohr2 - asym_eps).abs() < 1.0e-11,
            "raw asymmetry not recorded accurately: got {:e}, expected {:e}",
            res.asymmetry_max_ha_bohr2,
            asym_eps
        );
        // Raw ASR residual must reflect the injected drift (~ 2 * drift_k).
        assert!(res.asr_residual_before_ha_bohr2 > 0.007);
        assert!(
            res.asr_residual_after_ha_bohr2 < 1.0e-14,
            "ASR residual after {mode:?} too large: {:e}",
            res.asr_residual_after_ha_bohr2
        );

        let qr = &res.q_results[0];
        // Raw Gamma spectrum MUST show nonzero acoustic frequencies from drift_k.
        for m in 0..3 {
            assert!(
                qr.raw.frequencies_thz[m] > 1.0,
                "expected nonzero raw acoustic frequency > 1 THz, got {}",
                qr.raw.frequencies_thz[m]
            );
        }
        // Post-ASR Gamma spectrum MUST zero all 3 acoustic modes.
        for m in 0..3 {
            assert!(
                qr.asr.eigenvalues_au2[m].abs() < 1.0e-16,
                "post-ASR acoustic eigenvalue {m} not zero for {mode:?}: {:e}",
                qr.asr.eigenvalues_au2[m]
            );
            assert!(
                qr.asr.frequencies_thz[m].abs() < 1.0e-4,
                "post-ASR acoustic freq {m} too large for {mode:?}: {:e} THz (eig={:e} au^-2)",
                qr.asr.frequencies_thz[m],
                qr.asr.eigenvalues_au2[m]
            );
        }
        // Optical modes must be preserved (within O(asym_eps / m) from the tiny off-axis asymmetry).
        let mut expected_opt = [k[0] / mu, k[1] / mu, k[2] / mu];
        expected_opt.sort_by(|a, b| a.total_cmp(b));
        for (idx, &lam_exp) in expected_opt.iter().enumerate() {
            let got = qr.asr.eigenvalues_au2[3 + idx];
            assert!(
                (got - lam_exp).abs() / lam_exp < 1.0e-4,
                "optical mode {idx} perturbed unexpectedly by ASR {mode:?}: got={got:e} exp={lam_exp:e}"
            );
        }
    }
}

#[test]
fn imaginary_saddle_point_mode_is_preserved_verbatim_never_clamped() {
    let cell =
        Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    let atoms = [Atom::new("C", [0.5, 0.5, 0.5])];
    let eq_cart = cell.fractional_to_cartesian_bohr(atoms[0].fractional_position);
    let mass_me = amu_to_me(12.011);

    let k_unstable = 0.08; // Ha / Bohr^2 -> negative curvature along x
    let c4 = 0.5; // Ha / Bohr^4 -> double well minima at x = +-sqrt(k/c4)
    let k_y = 0.12;
    let k_z = 0.25;

    // 1. Pure quadratic saddle (c4 = 0) gives exact eigenvalue = -k_unstable / m.
    let mut pure_saddle = SaddlePointModel {
        eq_cart,
        k_unstable,
        c4: 0.0,
        k_y,
        k_z,
    };
    let settings = PhononSettings {
        displacement_bohr: 0.01,
        supercell: [1, 1, 1],
        asr: AsrMode::None, // Single atom in external potential: ASR would project 1-atom Phi to 0.
        symmetrize_force_constants: true,
        q_points: vec![[0.0; 3]],
        warm_start: false,
        evaluate_equilibrium: true,
        ..PhononSettings::default()
    };
    let res = run_fd_phonons(&mut pure_saddle, &cell, &atoms, &[], &settings).unwrap();
    let modes = &res.q_results[0].raw;

    let expected_imag_eig = -k_unstable / mass_me;
    assert!(
        modes.eigenvalues_au2[0] < 0.0,
        "imaginary eigenvalue was clamped! got {}",
        modes.eigenvalues_au2[0]
    );
    assert!(
        (modes.eigenvalues_au2[0] - expected_imag_eig).abs() / expected_imag_eig.abs() < 1.0e-12
    );
    assert!(modes.is_imaginary[0]);
    assert!(modes.angular_frequencies_au[0] < 0.0);
    assert!(modes.frequencies_thz[0] < 0.0);
    assert!(modes.frequencies_cm_inv[0] < 0.0);
    assert!(modes.frequencies_mev[0] < 0.0);

    let expected_omega = signed_omega_au(expected_imag_eig);
    assert!((modes.frequencies_thz[0] - omega_au_to_thz(expected_omega)).abs() < 1.0e-10);
    assert!((modes.frequencies_cm_inv[0] - omega_au_to_cm_inv(expected_omega)).abs() < 1.0e-9);
    assert!((modes.frequencies_mev[0] - omega_au_to_mev(expected_omega)).abs() < 1.0e-10);
    // Stable transverse modes remain positive real.
    assert!(!modes.is_imaginary[1]);
    assert!(!modes.is_imaginary[2]);
    assert!((modes.eigenvalues_au2[1] - k_y / mass_me).abs() < 1.0e-14);
    assert!((modes.eigenvalues_au2[2] - k_z / mass_me).abs() < 1.0e-14);

    // 2. Double-well quartic potential (c4 > 0) at x = 0: preserves negative eigenvalue
    //    and converges at O(delta^2) to -k_unstable / mass_me.
    let mut double_well = SaddlePointModel {
        eq_cart,
        k_unstable,
        c4,
        k_y,
        k_z,
    };
    let mut errs = Vec::new();
    for delta in [0.02, 0.01, 0.005] {
        let mut s = settings.clone();
        s.displacement_bohr = delta;
        let r = run_fd_phonons(&mut double_well, &cell, &atoms, &[], &s).unwrap();
        let lam = r.q_results[0].raw.eigenvalues_au2[0];
        assert!(lam < 0.0 && r.q_results[0].raw.is_imaginary[0]);
        errs.push((lam - expected_imag_eig).abs());
    }
    let ratio1 = errs[0] / errs[1];
    let ratio2 = errs[1] / errs[2];
    assert!(
        (ratio1 - 4.0).abs() < 1.0e-6 && (ratio2 - 4.0).abs() < 1.0e-6,
        "expected O(delta^2) ratio 4.0 on double-well saddle, got {ratio1}, {ratio2}"
    );
}

#[test]
fn displacement_delta_quadratic_convergence_and_supercell_convergence() {
    // Part A: Central FD O(delta^2) convergence on anharmonic diatomic spring.
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let atoms = [
        Atom::new("Si", [0.4, 0.5, 0.5]),
        Atom::new("Si", [0.6, 0.5, 0.5]),
    ];
    let eq_cart = [
        cell.fractional_to_cartesian_bohr(atoms[0].fractional_position),
        cell.fractional_to_cartesian_bohr(atoms[1].fractional_position),
    ];
    let k = [0.25, 0.10, 0.15];
    let c4 = [3.5, 1.2, 2.0];
    let mut model = DiatomicModel {
        eq_cart,
        k,
        c4,
        trap_k: 0.0,
        asym_eps: 0.0,
    };
    let mu = 0.5 * amu_to_me(28.085);
    let exact_lam_max = k[0] / mu;

    let mut errors = Vec::new();
    for delta in [0.02, 0.01, 0.005] {
        let settings = PhononSettings {
            displacement_bohr: delta,
            supercell: [1, 1, 1],
            asr: AsrMode::Simple,
            symmetrize_force_constants: true,
            q_points: vec![[0.0; 3]],
            warm_start: false,
            evaluate_equilibrium: false,
            ..PhononSettings::default()
        };
        let res = run_fd_phonons(&mut model, &cell, &atoms, &[], &settings).unwrap();
        let lam_got = res.q_results[0].asr.eigenvalues_au2[5];
        errors.push((lam_got - exact_lam_max).abs());
    }
    let ratio_02_01 = errors[0] / errors[1];
    let ratio_01_005 = errors[1] / errors[2];
    assert!(
        (ratio_02_01 - 4.0).abs() < 1.0e-5 && (ratio_01_005 - 4.0).abs() < 1.0e-5,
        "central FD error must scale as O(delta^2): ratios = {ratio_02_01}, {ratio_01_005}"
    );

    // Part B: Supercell convergence (2x1x1 vs 4x1x1) on a 1D chain with both
    // 1st-neighbor (k1) and 2nd-neighbor (k2) couplings, while verifying that
    // 1x1x1 rejects non-Gamma q_probe fail-closed before any force evaluation.
    let prim_cell =
        Cell::from_user_rows_bohr([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
    let prim_atoms = [Atom::new("Si", [0.0; 3])];
    let mass_me = amu_to_me(28.085);
    let q_probe = [0.25, 0.0, 0.0];
    let k1 = [0.20, 0.0, 0.0];
    let k2 = [0.05, 0.0, 0.0];

    let mut m_1x1x1 = PeriodicCrystalModel::new(&prim_cell, [1, 1, 1], k1, k2);
    let s_1x1x1 = PhononSettings {
        displacement_bohr: 0.01,
        supercell: [1, 1, 1],
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: vec![q_probe],
        warm_start: false,
        evaluate_equilibrium: false,
        ..PhononSettings::default()
    };
    assert!(
        matches!(
            run_fd_phonons(&mut m_1x1x1, &prim_cell, &prim_atoms, &[], &s_1x1x1),
            Err(ScfError::InvalidInput(_))
        ),
        "1x1x1 supercell must reject non-Gamma q_probe fail-closed"
    );

    let eval_sc = |sc: [usize; 3]| -> (f64, bool) {
        let mut m = PeriodicCrystalModel::new(&prim_cell, sc, k1, k2);
        let s = PhononSettings {
            displacement_bohr: 0.01,
            supercell: sc,
            asr: AsrMode::Simple,
            symmetrize_force_constants: true,
            q_points: vec![q_probe],
            warm_start: false,
            evaluate_equilibrium: false,
            ..PhononSettings::default()
        };
        let r = run_fd_phonons(&mut m, &prim_cell, &prim_atoms, &[], &s).unwrap();
        (
            r.q_results[0].asr.eigenvalues_au2[2],
            r.q_results[0].is_commensurate,
        )
    };

    let exact_q25 = (2.0 * k1[0] * (1.0 - (TAU * 0.25).cos())
        + 2.0 * k2[0] * (1.0 - (2.0 * TAU * 0.25).cos()))
        / mass_me;
    let (eig_2x1x1, comm_2x1x1) = eval_sc([2, 1, 1]);
    let (eig_4x1x1, comm_4x1x1) = eval_sc([4, 1, 1]);
    let err_2x1x1 = (eig_2x1x1 - exact_q25).abs();
    let err_4x1x1 = (eig_4x1x1 - exact_q25).abs();

    assert!(!comm_2x1x1, "q=[0.25,0,0] is interpolated on 2x1x1");
    assert!(comm_4x1x1, "q=[0.25,0,0] is commensurate on 4x1x1");
    // 2x1x1 captures k1 but aliases k2 onto self; 4x1x1 is exact!
    assert!(err_2x1x1 > 1.0e-7);
    assert!(
        err_4x1x1 < 1.0e-14,
        "4x1x1 supercell should capture 1st+2nd neighbors exactly, err={err_4x1x1:e}"
    );
}

#[test]
fn validation_and_mid_sweep_failure_fail_closed() {
    let cell =
        Cell::from_user_rows_bohr([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]).unwrap();
    let atoms = [Atom::new("Si", [0.0; 3])];

    // Invalid displacement
    let mut bad = PhononSettings {
        displacement_bohr: 0.0,
        ..PhononSettings::default()
    };
    assert!(bad.validate().is_err());
    bad.displacement_bohr = f64::NAN;
    assert!(bad.validate().is_err());

    // Invalid supercell
    let bad_sc = PhononSettings {
        supercell: [2, 0, 1],
        ..PhononSettings::default()
    };
    assert!(bad_sc.validate().is_err());

    // Empty q-points
    let bad_q = PhononSettings {
        q_points: vec![],
        ..PhononSettings::default()
    };
    assert!(bad_q.validate().is_err());

    // Mid-sweep evaluator failure must propagate immediately and not continue evaluating.
    let mut failing = FailingEvaluator {
        calls: 0,
        fail_on_call: 3,
    };
    let ok_settings = PhononSettings {
        warm_start: false,
        evaluate_equilibrium: true,
        ..PhononSettings::default()
    };
    let err = run_fd_phonons(&mut failing, &cell, &atoms, &[], &ok_settings).unwrap_err();
    assert!(matches!(err, ScfError::NotConverged { .. }));
    assert_eq!(
        failing.calls, 3,
        "must abort immediately on failed displacement"
    );
}

#[test]
fn supercell_1x1x1_rejects_non_gamma_before_force_call_and_accepts_gamma_mod_z3() {
    assert!(is_gamma_modulo_reciprocal([0.0, 0.0, 0.0]));
    assert!(is_gamma_modulo_reciprocal([1.0, 0.0, 0.0]));
    assert!(is_gamma_modulo_reciprocal([-1.0, 2.0, 0.0]));
    assert!(!is_gamma_modulo_reciprocal([0.5, 0.0, 0.0]));
    assert!(!is_gamma_modulo_reciprocal([0.0, -0.25, 0.0]));
    assert!(!is_gamma_modulo_reciprocal([f64::NAN, 0.0, 0.0]));

    assert!(is_commensurate_q([0.0, 0.0, 0.0], [1, 1, 1]));
    assert!(is_commensurate_q([1.0, -2.0, 3.0], [1, 1, 1]));
    assert!(!is_commensurate_q([0.5, 0.0, 0.0], [1, 1, 1]));
    assert!(is_commensurate_q([0.5, 0.0, 0.0], [2, 1, 1]));
    assert!(!is_commensurate_q([0.25, 0.0, 0.0], [2, 1, 1]));
    assert!(is_commensurate_q([0.25, 0.0, 0.0], [4, 1, 1]));
    assert!(!is_commensurate_q([0.0, 0.0, 0.0], [0, 1, 1]));

    let cell =
        Cell::from_user_rows_bohr([[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]]).unwrap();
    let atoms = [
        Atom::new("H", [0.4, 0.5, 0.5]),
        Atom::new("C", [0.5, 0.5, 0.5]),
    ];

    // 1. Non-Gamma q on 1x1x1 must be rejected BEFORE any ForceEvaluator call.
    let mut counter = FailingEvaluator {
        calls: 0,
        fail_on_call: 100,
    };
    let bad_settings = PhononSettings {
        supercell: [1, 1, 1],
        q_points: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        ..PhononSettings::default()
    };
    let err = run_fd_phonons(&mut counter, &cell, &atoms, &[], &bad_settings).unwrap_err();
    match err {
        ScfError::InvalidInput(msg) => {
            assert!(
                msg.contains("supercell = [1, 1, 1]") && msg.contains("N_i > 1"),
                "unexpected 1x1x1 non-Gamma error message: {msg}"
            );
        }
        other => panic!("expected InvalidInput for 1x1x1 non-Gamma q, got {other:?}"),
    }
    assert_eq!(
        counter.calls, 0,
        "1x1x1 non-Gamma rejection must happen before any ForceEvaluator call"
    );

    // 2. Gamma modulo integer reciprocal vectors (q in Z^3) must be accepted on 1x1x1
    //    and yield identical eigenvalues across [0,0,0], [1,0,0], [-1,2,0].
    let eq_cart = [
        cell.fractional_to_cartesian_bohr(atoms[0].fractional_position),
        cell.fractional_to_cartesian_bohr(atoms[1].fractional_position),
    ];
    let mut model = DiatomicModel {
        eq_cart,
        k: [0.35, 0.12, 0.21],
        c4: [0.0; 3],
        trap_k: 0.0,
        asym_eps: 0.0,
    };
    let gamma_mod_settings = PhononSettings {
        supercell: [1, 1, 1],
        q_points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 2.0, 0.0]],
        warm_start: false,
        evaluate_equilibrium: false,
        ..PhononSettings::default()
    };
    let res = run_fd_phonons(&mut model, &cell, &atoms, &[], &gamma_mod_settings).unwrap();
    assert_eq!(res.q_results.len(), 3);
    for qr in &res.q_results {
        assert!(
            qr.is_commensurate,
            "q={:?} must be commensurate on 1x1x1",
            qr.q_fractional
        );
    }
    let ref_eigs = &res.q_results[0].asr.eigenvalues_au2;
    for qr in &res.q_results[1..] {
        for (a, b) in ref_eigs.iter().zip(&qr.asr.eigenvalues_au2) {
            assert!(
                (a - b).abs() < 1.0e-14,
                "Gamma modulo Z^3 mismatch at q={:?}: {a:e} vs {b:e}",
                qr.q_fractional
            );
        }
    }
}

#[test]
fn iterative_asr_non_convergence_is_reported_verbatim() {
    // 2-atom force-constant matrix with coupled off-diagonal (a != b) non-ASR entries
    // whose finite-precision double-centering residual after iteration 1 exceeds 1e-12
    // and converges cleanly on iteration 2.
    let scale = 1.0e6;
    let mut phi = vec![vec![0.0_f64; 6]; 6];
    // Diagonal spring (a == b)
    for a in 0..3 {
        let k = 0.2 + 0.05 * (a as f64);
        phi[a][a] = k;
        phi[3 + a][3 + a] = k;
        phi[a][3 + a] = -k;
        phi[3 + a][a] = -k;
    }
    // Coupled off-diagonal (a = 0, b = 1) non-ASR entries + symmetric (b = 1, a = 0) block
    let m00 = scale * 1.123_456_789;
    let m01 = scale * 0.333_333_333;
    let m10 = scale * 0.777_777_777;
    let m11 = scale * 0.191_919_191;
    phi[0][1] = m00;
    phi[0][4] = m01;
    phi[3][1] = m10;
    phi[3][4] = m11;
    phi[1][0] = m00;
    phi[4][0] = m01;
    phi[1][3] = m10;
    phi[4][3] = m11;

    // 1. Direct apply_asr_detailed check
    let not_conv = apply_asr_detailed(
        &phi,
        AsrMode::Iterative {
            max_iterations: 1,
            tolerance: 1.0e-12,
        },
        true,
    )
    .unwrap();
    assert!(!not_conv.converged);
    assert_eq!(not_conv.iterations, 1);
    assert!(
        not_conv.residual_after_ha_bohr2 > 1.0e-12,
        "expected residual > 1e-12 after 1 iteration, got {:e}",
        not_conv.residual_after_ha_bohr2
    );

    let conv = apply_asr_detailed(
        &phi,
        AsrMode::Iterative {
            max_iterations: 5,
            tolerance: 1.0e-12,
        },
        true,
    )
    .unwrap();
    assert!(conv.converged);
    assert_eq!(conv.iterations, 2);
    assert!(conv.residual_after_ha_bohr2 <= 1.0e-12);
    assert!(conv.asymmetry_after_ha_bohr2 <= 1.0e-12);

    // 2. End-to-end run_fd_phonons check reporting non-convergence verbatim on PhononResult
    struct LinearPhiEvaluator {
        eq_cart: [[f64; 3]; 2],
        phi: Vec<Vec<f64>>,
    }
    impl ForceEvaluator for LinearPhiEvaluator {
        fn evaluate(
            &mut self,
            cell: &Cell,
            atoms: &[Atom],
            _seed: Option<&IonicSeed>,
        ) -> Result<IonicEvaluation, ScfError> {
            let mut u = [0.0_f64; 6];
            for i in 0..2 {
                let r = cell.fractional_to_cartesian_bohr(atoms[i].fractional_position);
                for a in 0..3 {
                    u[3 * i + a] = r[a] - self.eq_cart[i][a];
                }
            }
            let mut forces = vec![[0.0_f64; 3]; 2];
            for (j, fj) in forces.iter_mut().enumerate() {
                for (b, fjb) in fj.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for (p, &up) in u.iter().enumerate() {
                        sum += self.phi[p][3 * j + b] * up;
                    }
                    *fjb = -sum;
                }
            }
            Ok(eval_ok(0.0, forces))
        }
    }

    let cell =
        Cell::from_user_rows_bohr([[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]]).unwrap();
    let atoms = [
        Atom::new("Si", [0.35, 0.5, 0.5]),
        Atom::new("Si", [0.65, 0.5, 0.5]),
    ];
    let eq_cart = [
        cell.fractional_to_cartesian_bohr(atoms[0].fractional_position),
        cell.fractional_to_cartesian_bohr(atoms[1].fractional_position),
    ];
    let mut eval = LinearPhiEvaluator { eq_cart, phi };
    let settings_fail = PhononSettings {
        displacement_bohr: 0.01,
        supercell: [1, 1, 1],
        asr: AsrMode::Iterative {
            max_iterations: 1,
            tolerance: 1.0e-12,
        },
        symmetrize_force_constants: true,
        q_points: vec![[0.0; 3]],
        warm_start: false,
        evaluate_equilibrium: false,
        ..PhononSettings::default()
    };
    let res_fail = run_fd_phonons(&mut eval, &cell, &atoms, &[], &settings_fail).unwrap();
    assert!(!res_fail.asr_converged);
    assert_eq!(res_fail.asr_iterations, 1);
    assert!(
        res_fail.asr_residual_after_ha_bohr2 > 1.0e-12,
        "run_fd_phonons must report residual_after > 1e-12 verbatim, got {:e}",
        res_fail.asr_residual_after_ha_bohr2
    );

    let mut settings_ok = settings_fail.clone();
    settings_ok.asr = AsrMode::Iterative {
        max_iterations: 5,
        tolerance: 1.0e-12,
    };
    let res_ok = run_fd_phonons(&mut eval, &cell, &atoms, &[], &settings_ok).unwrap();
    assert!(res_ok.asr_converged);
    assert!(res_ok.asr_iterations >= 2);
    assert!(res_ok.asr_residual_after_ha_bohr2 <= 1.0e-12);
    assert!(res_ok.asr_asymmetry_after_ha_bohr2 <= 1.0e-12);
}

#[test]
fn real_nc_pure_pw_gamma_phonon_matches_direct_energy_curvature() {
    // 2-atom synthetic NC pure-PW dimer in a periodic cubic box (z = 1 -> 2 valence
    // electrons, 1 closed-shell occupied band; positive real stretch optical mode + 3 zero
    // acoustic modes after ASR, verifying both warm-start and cold-start consistency).
    let pp = common::potential_with_atomic_start_dij(
        1.0,
        1.5,
        true,
        161,
        "SLA PZ",
        "0.5 0.1 0 0.1 0.8 0 0 0 0.6",
    );
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.32, 0.5, 0.5]),
        Atom::new("Xx", [0.68, 0.5, 0.5]),
    ];

    let threshold_ha = StandardProfile::FLOOR_HA;
    let options = ScfOptions {
        standard: Some(StandardProfile { threshold_ha }),
        cutoff_hartree: 5.0,
        bands: Some(3),
        gamma_real: GammaReal::On,
        start_density: StartDensity::Uniform,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        ..ScfOptions::default()
    };
    let profile = Profile::from_standard_ha(threshold_ha).unwrap();
    let k_points = vec![KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];

    let mut evaluator = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options: options.clone(),
            profile,
            k_points: k_points.clone(),
            save_ionic_seed: true,
        },
    )
    .unwrap();

    let mass_amu = 1.008;
    let mut overrides = BTreeMap::new();
    overrides.insert("Xx".to_string(), mass_amu);
    let delta_bohr = 0.01;
    let settings = PhononSettings {
        displacement_bohr: delta_bohr,
        supercell: [1, 1, 1],
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: vec![[0.0; 3]],
        warm_start: true,
        mass_overrides_amu: overrides,
        evaluate_equilibrium: true,
    };

    let res = run_fd_phonons(&mut evaluator, &cell, &atoms, &species, &settings).unwrap();

    // 1 equilibrium + 6 * 2 displacements = 13 verified NC pure-PW SCF evaluations.
    assert_eq!(res.total_evaluations, 13);
    assert!(res.displacements.iter().all(|d| d.verified));
    assert!(
        res.asymmetry_max_ha_bohr2 < 1.0e-5,
        "raw IFC asymmetry too large: {:e}",
        res.asymmetry_max_ha_bohr2
    );
    assert!(res.asr_residual_after_ha_bohr2 < 1.0e-14);

    let gamma = &res.q_results[0];
    assert!(gamma.raw.hermiticity_defect < 1.0e-14);
    assert!(gamma.asr.hermiticity_defect < 1.0e-14);

    // 3 acoustic modes at Gamma must be zero after ASR.
    // Note: since eigenvalues are never clamped, a dimer not at exact equilibrium may have
    // small negative rotational/bending modes; verify the 3 translational modes (zero eigenvalue)
    // exist and check the highest stretch optical mode against direct energy curvature.
    let mut sorted_by_abs: Vec<f64> = gamma.asr.eigenvalues_au2.iter().map(|v| v.abs()).collect();
    sorted_by_abs.sort_by(|a, b| a.total_cmp(b));
    for (k, &abs_eig) in sorted_by_abs.iter().take(3).enumerate() {
        assert!(
            abs_eig < 1.0e-14,
            "NC Gamma translational acoustic eigenvalue #{k} not zero: {abs_eig:e}"
        );
    }

    // Highest optical mode (dimer stretch) must be strictly positive (real vibration).
    let opt_mode = 5;
    let lam_opt = gamma.asr.eigenvalues_au2[opt_mode];
    assert!(
        lam_opt > 1.0e-8 && !gamma.asr.is_imaginary[opt_mode],
        "expected positive real optical stretch mode, got lambda={lam_opt:e}"
    );

    // Independent oracle cross-check: direct central energy second derivative
    // (E(+eta) - 2 E(0) + E(-eta)) / eta^2 along the mass-weighted optical eigenvector!
    let e_vec = &gamma.asr.eigenvectors[opt_mode];
    let inv_sqrt_m = 1.0 / amu_to_me(mass_amu).sqrt();
    let u_cart: Vec<[f64; 3]> = e_vec
        .iter()
        .map(|v| {
            [
                v[0].re * inv_sqrt_m,
                v[1].re * inv_sqrt_m,
                v[2].re * inv_sqrt_m,
            ]
        })
        .collect();
    let max_u = u_cart
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0_f64, f64::max);
    assert!(max_u > 0.0);
    // Choose eta so the max atomic displacement equals delta_bohr (0.01 Bohr).
    let eta = delta_bohr / max_u;

    let displace_atoms = |sign: f64| -> Vec<Atom> {
        atoms
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let du = [
                    sign * eta * u_cart[i][0],
                    sign * eta * u_cart[i][1],
                    sign * eta * u_cart[i][2],
                ];
                let df = cell.cartesian_bohr_to_fractional(du);
                Atom::new(
                    a.species.clone(),
                    [
                        a.fractional_position[0] + df[0],
                        a.fractional_position[1] + df[1],
                        a.fractional_position[2] + df[2],
                    ],
                )
            })
            .collect()
    };

    let e0 = res.equilibrium_energy_ha.unwrap();
    let e_plus = evaluator
        .evaluate(&cell, &displace_atoms(1.0), None)
        .unwrap()
        .potential_energy_ha;
    let e_minus = evaluator
        .evaluate(&cell, &displace_atoms(-1.0), None)
        .unwrap()
        .potential_energy_ha;
    let lam_direct = (e_plus - 2.0 * e0 + e_minus) / (eta * eta);
    let rel_err = (lam_opt - lam_direct).abs() / lam_direct.abs();
    println!(
        "NC pure-PW optical mode: lambda_fd={lam_opt:.10e} au^-2 ({:.4} THz / {:.2} cm^-1), lambda_energy_curv={lam_direct:.10e} au^-2, rel_err={rel_err:.3e}, asym={:.3e}, asr_before={:.3e}, asr_after={:.3e}",
        gamma.asr.frequencies_thz[opt_mode],
        gamma.asr.frequencies_cm_inv[opt_mode],
        res.asymmetry_max_ha_bohr2,
        res.asr_residual_before_ha_bohr2,
        res.asr_residual_after_ha_bohr2,
    );
    assert!(
        rel_err < 1.0e-3,
        "optical mode eigenvalue mismatch vs direct energy curvature: fd={lam_opt:e}, curv={lam_direct:e}, rel_err={rel_err:e}"
    );

    // Verify warm-start equilibrium seed reuse agrees with cold-start displacements
    // (no cross-contamination between displacements).
    let mut cold_settings = settings.clone();
    cold_settings.warm_start = false;
    let res_cold = run_fd_phonons(&mut evaluator, &cell, &atoms, &species, &cold_settings).unwrap();
    let lam_cold = res_cold.q_results[0].asr.eigenvalues_au2[opt_mode];
    let warm_cold_rel = (lam_opt - lam_cold).abs() / lam_cold.abs();
    assert!(
        warm_cold_rel < 1.0e-4,
        "warm-start vs cold-start optical eigenvalue mismatch: warm={lam_opt:e}, cold={lam_cold:e}, rel={warm_cold_rel:e}"
    );

    // Verify opt-in run_fd_phonons_with_timings matches run_fd_phonons bit-for-bit
    // while populating the separate PhononTimingReport without modifying PhononResult.
    let timed = dft_engine::phonon::run_fd_phonons_with_timings(
        &mut evaluator,
        &cell,
        &atoms,
        &species,
        &settings,
    )
    .unwrap();
    assert_eq!(
        timed.result.equilibrium_energy_ha.unwrap().to_bits(),
        res.equilibrium_energy_ha.unwrap().to_bits(),
        "run_fd_phonons_with_timings must not change equilibrium energy"
    );
    assert_eq!(
        timed.result.raw_force_constants_ha_bohr2, res.raw_force_constants_ha_bohr2,
        "run_fd_phonons_with_timings must produce bit-identical raw IFCs"
    );
    assert_eq!(
        timed.result.asr_force_constants_ha_bohr2, res.asr_force_constants_ha_bohr2,
        "run_fd_phonons_with_timings must produce bit-identical ASR IFCs"
    );
    assert_eq!(
        timed.result.q_results[0].asr.eigenvalues_au2, res.q_results[0].asr.eigenvalues_au2,
        "run_fd_phonons_with_timings must produce bit-identical eigenvalues"
    );
    let pt = &timed.timings.timings;
    assert!(pt.total_s.is_finite() && pt.total_s > 0.0);
    assert!(pt.supercell_setup_s.is_finite() && pt.supercell_setup_s >= 0.0);
    assert!(pt.equilibrium_eval_s.is_finite() && pt.equilibrium_eval_s > 0.0);
    assert!(pt.displacements_eval_s.is_finite() && pt.displacements_eval_s > 0.0);
    assert!(pt.force_constants_s.is_finite() && pt.force_constants_s >= 0.0);
    assert!(pt.dynamical_and_evd_s.is_finite() && pt.dynamical_and_evd_s >= 0.0);
    assert!(
        pt.total_s + 1.0e-6
            >= pt.supercell_setup_s
                + pt.equilibrium_eval_s
                + pt.displacements_eval_s
                + pt.force_constants_s
                + pt.dynamical_and_evd_s,
        "phonon timing sub-phases must not exceed total_s: {pt:?}"
    );
    let eq_t = timed
        .timings
        .equilibrium
        .as_ref()
        .expect("NcPurePwEvaluator must populate equilibrium timings");
    assert!(eq_t.total_s > 0.0 && eq_t.setup_s >= 0.0 && eq_t.scf_maps_s > 0.0);
    assert!(
        eq_t.forces_s > 0.0 && !eq_t.setup_phases_s.is_empty() && !eq_t.force_stages_s.is_empty()
    );
    assert!(eq_t.seed_export_s > 0.0, "warm_start=true exports eq seed");
    assert_eq!(timed.timings.displacements.len(), res.displacements.len());
    for d in &timed.timings.displacements {
        let dt = d
            .timings
            .as_ref()
            .expect("NcPurePwEvaluator must populate per-displacement timings");
        assert!(dt.total_s > 0.0 && dt.scf_maps_s > 0.0 && dt.forces_s > 0.0);
        assert!(!dt.setup_phases_s.is_empty() && !dt.force_stages_s.is_empty());
    }
}

#[test]
fn real_nc_pure_pw_periodic_finite_q_matches_direct_energy_curvature() {
    // Internal nonpolar finite-q energy-curvature cross-check on a synthetic
    // monatomic closed-shell periodic crystal (1 atom per 5x5x5 Bohr cubic
    // primitive cell, z = 2.0, SLA PZ, E_cut = 5.0 Ha, 2x1x1 supercell).
    // NOTE: This validates internal FD force-constant / dynamical-matrix /
    // Wigner-Seitz supercell consistency against direct frozen-phonon total
    // energy curvature at X = [0.5, 0, 0] — it is NOT an external-code
    // real-material dispersion claim (real dispersion validation awaits matched
    // external reference inputs and off-mesh convergence).
    let pp = common::potential_with_atomic_start_dij(
        2.0,
        1.5,
        true,
        161,
        "SLA PZ",
        "0.5 0.1 0 0.1 0.8 0 0 0 0.6",
    );
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let prim_cell =
        Cell::from_user_rows_bohr([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
    let prim_atoms = [Atom::new("Xx", [0.0, 0.0, 0.0])];

    let threshold_ha = 5.0e-14;
    let options = ScfOptions {
        standard: Some(StandardProfile { threshold_ha }),
        cutoff_hartree: 5.0,
        bands: Some(4),
        gamma_real: GammaReal::On,
        start_density: StartDensity::Uniform,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        ..ScfOptions::default()
    };
    let profile = Profile::from_standard_ha(threshold_ha).unwrap();
    let k_points = vec![KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];

    let mut evaluator = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options,
            profile,
            k_points,
            save_ionic_seed: true,
        },
    )
    .unwrap();

    let mass_amu = 4.002_602;
    let mass_me = amu_to_me(mass_amu);
    let mut overrides = BTreeMap::new();
    overrides.insert("Xx".to_string(), mass_amu);
    let delta_bohr = 0.01;
    let settings = PhononSettings {
        displacement_bohr: delta_bohr,
        supercell: [2, 1, 1],
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.0, 0.0]],
        warm_start: true,
        mass_overrides_amu: overrides,
        evaluate_equilibrium: true,
    };

    let res = run_fd_phonons(&mut evaluator, &prim_cell, &prim_atoms, &species, &settings).unwrap();

    // 1 equilibrium + 6 * 1_prim = 7 verified NC pure-PW SCF evaluations on the 2x1x1 supercell.
    assert_eq!(res.total_evaluations, 7);
    assert!(res.displacements.iter().all(|d| d.verified));
    assert!(res.asr_converged);
    assert!(res.asr_residual_after_ha_bohr2 < 1.0e-14);
    assert_eq!(res.q_results.len(), 3);
    assert_eq!(
        res.q_results
            .iter()
            .map(|qr| qr.is_commensurate)
            .collect::<Vec<_>>(),
        vec![true, true, false]
    );

    // Gamma: 3 zero acoustic modes after ASR.
    for (m, &eig) in res.q_results[0].asr.eigenvalues_au2.iter().enumerate() {
        assert!(
            eig.abs() < 1.0e-14,
            "monatomic Gamma acoustic mode {m} not zero: {eig:e}"
        );
    }

    // X = [0.5, 0, 0]: extract longitudinal (x) and transverse (y) branch eigenvalues from run_fd_phonons.
    let x_modes = &res.q_results[1].asr;
    assert!(x_modes.hermiticity_defect < 1.0e-14);
    let branch_eigenvalue = |axis: usize| -> f64 {
        let mut best_mode = 0usize;
        let mut best_weight = -1.0_f64;
        for (m, evec) in x_modes.eigenvectors.iter().enumerate() {
            let w = evec[0][axis].norm_sqr();
            if w > best_weight {
                best_weight = w;
                best_mode = m;
            }
        }
        assert!(
            best_weight > 0.99,
            "expected pure Cartesian polarization along axis {axis}, got weight {best_weight}"
        );
        x_modes.eigenvalues_au2[best_mode]
    };
    let lam_fd_long = branch_eigenvalue(0);
    let lam_fd_trans = branch_eigenvalue(1);

    // Independent direct frozen-phonon total-energy curvature baseline at X = [0.5, 0, 0]:
    // displace the 2 supercell atoms strictly out-of-phase (+u, -u) along axis a in {0 (x), 1 (y)}
    // and compute lambda_E = (E(+u) - 2*E(0) + E(-u)) / (2 * u^2 * m_me).
    let sc_cell = &res.supercell_map.supercell_cell;
    let sc_atoms = &res.supercell_map.supercell_atoms;
    let e0 = res.equilibrium_energy_ha.unwrap();
    let u = 0.01_f64;

    let direct_x_curvature = |eval: &mut NcPurePwEvaluator<'_>, axis: usize| -> f64 {
        let mut cart = [0.0_f64; 3];
        cart[axis] = u;
        let df = sc_cell.cartesian_bohr_to_fractional(cart);
        let displaced = |sign: f64| -> Vec<Atom> {
            let mut a = sc_atoms.clone();
            for (k, &dfk) in df.iter().enumerate() {
                a[0].fractional_position[k] += sign * dfk;
                a[1].fractional_position[k] -= sign * dfk;
            }
            a
        };
        let e_plus = eval
            .evaluate(sc_cell, &displaced(1.0), None)
            .unwrap()
            .potential_energy_ha;
        let e_minus = eval
            .evaluate(sc_cell, &displaced(-1.0), None)
            .unwrap()
            .potential_energy_ha;
        (e_plus - 2.0 * e0 + e_minus) / (2.0 * u * u * mass_me)
    };

    let lam_curv_long = direct_x_curvature(&mut evaluator, 0);
    let lam_curv_trans = direct_x_curvature(&mut evaluator, 1);

    let rel_long = (lam_fd_long - lam_curv_long).abs() / lam_curv_long.abs();
    let rel_trans = (lam_fd_trans - lam_curv_trans).abs() / lam_curv_trans.abs();
    println!(
        "NC pure-PW periodic X=[0.5,0,0] (2x1x1): L(x) fd={lam_fd_long:.10e} curv={lam_curv_long:.10e} rel={rel_long:.3e}; T(y) fd={lam_fd_trans:.10e} curv={lam_curv_trans:.10e} rel={rel_trans:.3e}; q=[0.25,0,0] eigs={:?}",
        res.q_results[2].asr.eigenvalues_au2,
    );
    assert!(
        lam_curv_long.abs() > 1.0e-10 && lam_curv_trans.abs() > 1.0e-10,
        "expected nontrivial zone-boundary curvature: long={lam_curv_long:e}, trans={lam_curv_trans:e}"
    );
    assert!(
        rel_long < 1.0e-3,
        "longitudinal X-point eigenvalue mismatch vs direct energy curvature: fd={lam_fd_long:e}, curv={lam_curv_long:e}, rel={rel_long:e}"
    );
    assert!(
        rel_trans < 1.0e-3,
        "transverse X-point eigenvalue mismatch vs direct energy curvature: fd={lam_fd_trans:e}, curv={lam_curv_trans:e}, rel={rel_trans:e}"
    );
}

#[test]
fn untimed_phonon_paths_call_evaluate_not_evaluate_with_timings() {
    use dft_engine::ionic::EvaluationTimings;
    use dft_engine::phonon::run_fd_phonons_with_timings;

    fn eval_harmonic_chain(cell: &Cell, atoms: &[Atom]) -> IonicEvaluation {
        let k = 0.2_f64;
        let n = atoms.len();
        let mut forces = vec![[0.0_f64; 3]; n];
        let mut energy = 0.0_f64;
        for i in 0..n {
            let j = (i + 1) % n;
            let df = std::array::from_fn(|a| {
                let d = atoms[j].fractional_position[a] - atoms[i].fractional_position[a];
                d - d.round()
            });
            let dr = cell.fractional_to_cartesian_bohr(df);
            for a in 0..3 {
                energy += 0.5 * k * dr[a] * dr[a];
                forces[i][a] += k * dr[a];
                forces[j][a] -= k * dr[a];
            }
        }
        eval_ok(energy, forces)
    }

    struct PanicOnTimedMock {
        evaluate_calls: usize,
    }

    impl ForceEvaluator for PanicOnTimedMock {
        fn evaluate(
            &mut self,
            cell: &Cell,
            atoms: &[Atom],
            _seed: Option<&IonicSeed>,
        ) -> Result<IonicEvaluation, ScfError> {
            self.evaluate_calls += 1;
            Ok(eval_harmonic_chain(cell, atoms))
        }

        fn evaluate_with_timings(
            &mut self,
            _cell: &Cell,
            _atoms: &[Atom],
            _seed: Option<&IonicSeed>,
        ) -> Result<(IonicEvaluation, Option<EvaluationTimings>), ScfError> {
            panic!("untimed phonon path must call evaluate, never evaluate_with_timings");
        }
    }

    struct DispatchCountingMock {
        evaluate_calls: usize,
        timed_calls: usize,
    }

    impl ForceEvaluator for DispatchCountingMock {
        fn evaluate(
            &mut self,
            cell: &Cell,
            atoms: &[Atom],
            _seed: Option<&IonicSeed>,
        ) -> Result<IonicEvaluation, ScfError> {
            self.evaluate_calls += 1;
            Ok(eval_harmonic_chain(cell, atoms))
        }

        fn evaluate_with_timings(
            &mut self,
            cell: &Cell,
            atoms: &[Atom],
            _seed: Option<&IonicSeed>,
        ) -> Result<(IonicEvaluation, Option<EvaluationTimings>), ScfError> {
            self.timed_calls += 1;
            Ok((
                eval_harmonic_chain(cell, atoms),
                Some(EvaluationTimings {
                    total_s: 0.125,
                    ..EvaluationTimings::default()
                }),
            ))
        }
    }

    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = [Atom::new("Si", [0.0, 0.0, 0.0])];
    let mut mass_overrides_amu = BTreeMap::new();
    mass_overrides_amu.insert("Si".to_string(), 28.085);
    let settings = PhononSettings {
        displacement_bohr: 0.01,
        supercell: [2, 1, 1],
        asr: AsrMode::Simple,
        symmetrize_force_constants: true,
        q_points: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        warm_start: true,
        evaluate_equilibrium: true,
        mass_overrides_amu,
    };

    // 1. Default run_fd_phonons must never enter evaluate_with_timings.
    let mut strict = PanicOnTimedMock { evaluate_calls: 0 };
    let untimed = run_fd_phonons(&mut strict, &cell, &atoms, &[], &settings).unwrap();
    assert_eq!(strict.evaluate_calls, 1 + 6);

    // 2. Default run_fd_phonons_full_supercell must also never enter evaluate_with_timings.
    let mut strict_full = PanicOnTimedMock { evaluate_calls: 0 };
    let untimed_full =
        run_fd_phonons_full_supercell(&mut strict_full, &cell, &atoms, &[], &settings).unwrap();
    assert_eq!(strict_full.evaluate_calls, 1 + 12);
    assert_eq!(
        untimed_full.raw_force_constants_ha_bohr2,
        untimed.raw_force_constants_ha_bohr2
    );

    // 3. Opt-in run_fd_phonons_with_timings dispatches strictly to evaluate_with_timings
    //    and yields bit-identical numerical results.
    let mut counting = DispatchCountingMock {
        evaluate_calls: 0,
        timed_calls: 0,
    };
    let timed = run_fd_phonons_with_timings(&mut counting, &cell, &atoms, &[], &settings).unwrap();
    assert_eq!(counting.evaluate_calls, 0);
    assert_eq!(counting.timed_calls, 1 + 6);
    assert_eq!(
        timed.result.raw_force_constants_ha_bohr2,
        untimed.raw_force_constants_ha_bohr2
    );
    assert_eq!(
        timed.result.asr_force_constants_ha_bohr2,
        untimed.asr_force_constants_ha_bohr2
    );
    for (a, b) in timed.result.q_results.iter().zip(&untimed.q_results) {
        assert_eq!(a.asr.eigenvalues_au2, b.asr.eigenvalues_au2);
    }
    assert_eq!(
        timed.timings.equilibrium.as_ref().map(|t| t.total_s),
        Some(0.125)
    );
    assert_eq!(timed.timings.displacements.len(), 6);
    assert!(
        timed
            .timings
            .displacements
            .iter()
            .all(|d| d.timings.as_ref().map(|t| t.total_s) == Some(0.125))
    );
}
