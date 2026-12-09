//! Unit and end-to-end NC pure-PW integration tests for native fixed-cell NVE BOMD.
#[allow(dead_code)]
mod common;

use dft_engine::{
    ionic::{ForceEvaluator, IonicEvaluation, NcPurePwConfig, NcPurePwEvaluator},
    md::{
        InitialVelocities, MD_RESTART_VERSION, MdDriver, MdEnsemble, MdRestart, MdSettings,
        MdState, run_nve,
    },
    model::{
        GammaReal, ScfError, ScfOptions, SpeciesPotential, StandardProfile, StartDensity,
        StartWavefunctions, Verification,
    },
    refscf::{delivered::IonicSeed, profile::Profile},
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_units::dynamics::{amu_to_me, ang_per_fs_to_bohr_per_au, fs_to_au};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Independent analytic model evaluators
// ---------------------------------------------------------------------------

/// 3D anisotropic harmonic trap `V(r) = sum_a 0.5 * k_a * (r_a - r0_a)^2` using
/// minimum-image Cartesian displacement from `center_bohr`.
struct HarmonicTrapEvaluator {
    center_bohr: [f64; 3],
    k_ha_bohr2: [f64; 3],
}

impl ForceEvaluator for HarmonicTrapEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let mut energy = 0.0;
        let mut forces = Vec::with_capacity(atoms.len());
        let center_frac = cell.cartesian_bohr_to_fractional(self.center_bohr);
        for atom in atoms {
            let mut df = [0.0; 3];
            for a in 0..3 {
                let d = atom.fractional_position[a] - center_frac[a];
                df[a] = d - d.round();
            }
            let dr = cell.fractional_to_cartesian_bohr(df);
            let mut f = [0.0; 3];
            for a in 0..3 {
                energy += 0.5 * self.k_ha_bohr2[a] * dr[a] * dr[a];
                f[a] = -self.k_ha_bohr2[a] * dr[a];
            }
            forces.push(f);
        }
        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: forces,
            scf_iterations: 0,
            verified: true,
            verification_coulomb_error_ha: None,
            density_residual: 0.0,
            seed: None,
            timings: None,
        })
    }
}

/// Periodic minimum-image diatomic harmonic bond `V(r1, r2) = 0.5 * k * (|r2 - r1| - r_eq)^2`.
struct DiatomicSpringEvaluator {
    k_ha_bohr2: f64,
    r_eq_bohr: f64,
}

impl ForceEvaluator for DiatomicSpringEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        assert_eq!(atoms.len(), 2);
        let df = std::array::from_fn(|a| {
            let d = atoms[1].fractional_position[a] - atoms[0].fractional_position[a];
            d - d.round()
        });
        let dr = cell.fractional_to_cartesian_bohr(df);
        let dist = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
        assert!(dist > 1.0e-12, "diatomic atoms collapsed");
        let stretch = dist - self.r_eq_bohr;
        let energy = 0.5 * self.k_ha_bohr2 * stretch * stretch;
        let f_mag = -self.k_ha_bohr2 * stretch / dist;
        let f1 = [f_mag * dr[0], f_mag * dr[1], f_mag * dr[2]];
        let f0 = [-f1[0], -f1[1], -f1[2]];
        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: vec![f0, f1],
            scf_iterations: 0,
            verified: true,
            verification_coulomb_error_ha: None,
            density_residual: 0.0,
            seed: None,
            timings: None,
        })
    }
}

/// Wrapper that injects a controlled SCF failure on a selected call index.
struct FailingEvaluator<E> {
    inner: E,
    calls: usize,
    fail_on_call: Option<usize>,
    fail_with_nonfinite: bool,
}

impl<E: ForceEvaluator> ForceEvaluator for FailingEvaluator<E> {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let idx = self.calls;
        self.calls += 1;
        if self.fail_on_call == Some(idx) {
            if self.fail_with_nonfinite {
                let mut ok = self.inner.evaluate(cell, atoms, seed)?;
                ok.forces_ha_bohr[0][0] = f64::NAN;
                return Ok(ok);
            }
            return Err(ScfError::NotConverged {
                history: Vec::new(),
            });
        }
        self.inner.evaluate(cell, atoms, seed)
    }
}

fn assert_state_bit_identical(a: &MdState, b: &MdState) {
    assert_eq!(a.step, b.step);
    assert_eq!(a.time_au.to_bits(), b.time_au.to_bits());
    assert_eq!(
        a.unwrapped_positions_bohr.len(),
        b.unwrapped_positions_bohr.len()
    );
    for (pa, pb) in a
        .unwrapped_positions_bohr
        .iter()
        .zip(&b.unwrapped_positions_bohr)
    {
        for k in 0..3 {
            assert_eq!(pa[k].to_bits(), pb[k].to_bits());
        }
    }
    for (fa, fb) in a.fractional_positions.iter().zip(&b.fractional_positions) {
        for k in 0..3 {
            assert_eq!(fa[k].to_bits(), fb[k].to_bits());
        }
    }
    for (va, vb) in a
        .velocities_bohr_per_au
        .iter()
        .zip(&b.velocities_bohr_per_au)
    {
        for k in 0..3 {
            assert_eq!(va[k].to_bits(), vb[k].to_bits());
        }
    }
    for (fa, fb) in a.forces_ha_bohr.iter().zip(&b.forces_ha_bohr) {
        for k in 0..3 {
            assert_eq!(fa[k].to_bits(), fb[k].to_bits());
        }
    }
    for (ma, mb) in a.masses_amu.iter().zip(&b.masses_amu) {
        assert_eq!(ma.to_bits(), mb.to_bits());
    }
    assert_eq!(
        a.potential_energy_ha.to_bits(),
        b.potential_energy_ha.to_bits()
    );
    assert_eq!(a.kinetic_energy_ha.to_bits(), b.kinetic_energy_ha.to_bits());
    assert_eq!(a.total_energy_ha.to_bits(), b.total_energy_ha.to_bits());
    assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits());
    for k in 0..3 {
        assert_eq!(
            a.com_momentum_au[k].to_bits(),
            b.com_momentum_au[k].to_bits()
        );
    }
    assert_eq!(a.scf_iterations, b.scf_iterations);
    assert_eq!(a.verified, b.verified);
    assert_eq!(
        a.verification_coulomb_error_ha.map(f64::to_bits),
        b.verification_coulomb_error_ha.map(f64::to_bits)
    );
}

#[test]
fn harmonic_oscillator_exact_solution_and_dt_halving() {
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let center = [10.0, 10.0, 10.0];
    let k = [0.05, 0.03, 0.02];
    let mass_amu = 4.0;
    let m_me = amu_to_me(mass_amu);
    let dr0 = [0.25, -0.15, 0.10];
    let v0 = [0.0020, 0.0012, -0.0015];
    let r0 = [center[0] + dr0[0], center[1] + dr0[1], center[2] + dr0[2]];
    let atoms = [Atom::new("He", cell.cartesian_bohr_to_fractional(r0))];
    let mut mass_overrides = BTreeMap::new();
    mass_overrides.insert("He".to_string(), mass_amu);

    let total_time_fs = 40.0;
    let dts_fs = [0.5_f64, 0.25_f64, 0.125_f64];
    let mut pos_errors = Vec::new();
    let mut vel_errors = Vec::new();
    let mut energy_drifts = Vec::new();

    for &dt_fs in &dts_fs {
        let steps = (total_time_fs / dt_fs).round() as usize;
        let settings = MdSettings {
            dt_fs,
            steps,
            ensemble: MdEnsemble::Nve,
            initial_velocities: InitialVelocities::ExplicitBohrPerAu(vec![v0]),
            remove_com_momentum: false,
            warm_start: false,
            mass_overrides_amu: mass_overrides.clone(),
        };
        let mut eval = HarmonicTrapEvaluator {
            center_bohr: center,
            k_ha_bohr2: k,
        };
        let traj = run_nve(
            cell.clone(),
            &atoms,
            &[],
            settings,
            &mut eval,
            "harmonic-test".to_string(),
        )
        .unwrap();
        assert_eq!(traj.frames.len(), steps + 1);

        let mut max_pos_err = 0.0_f64;
        let mut max_vel_err = 0.0_f64;
        let dt_au = fs_to_au(dt_fs);
        let mut max_shadow_err = 0.0_f64;
        let shadow0: f64 = (0..3)
            .map(|a| {
                let omega = (k[a] / m_me).sqrt();
                let factor = 1.0 - 0.25 * (omega * dt_au).powi(2);
                0.5 * m_me * v0[a] * v0[a] + 0.5 * k[a] * factor * dr0[a] * dr0[a]
            })
            .sum();

        for frame in &traj.frames {
            let t = frame.time_au;
            let mut shadow = 0.0;
            for a in 0..3 {
                let omega = (k[a] / m_me).sqrt();
                let x_exact =
                    center[a] + dr0[a] * (omega * t).cos() + (v0[a] / omega) * (omega * t).sin();
                let v_exact = -dr0[a] * omega * (omega * t).sin() + v0[a] * (omega * t).cos();
                max_pos_err =
                    max_pos_err.max((frame.unwrapped_positions_bohr[0][a] - x_exact).abs());
                max_vel_err = max_vel_err.max((frame.velocities_bohr_per_au[0][a] - v_exact).abs());

                let dr = frame.unwrapped_positions_bohr[0][a] - center[a];
                let v = frame.velocities_bohr_per_au[0][a];
                let factor = 1.0 - 0.25 * (omega * dt_au).powi(2);
                shadow += 0.5 * m_me * v * v + 0.5 * k[a] * factor * dr * dr;
            }
            max_shadow_err = max_shadow_err.max((shadow - shadow0).abs());
        }
        // Exact discrete shadow Hamiltonian conservation to machine precision!
        assert!(
            max_shadow_err < 1.0e-14,
            "shadow Hamiltonian error too large: {max_shadow_err:e}"
        );
        println!(
            "harmonic dt={dt_fs:.3} fs steps={steps}: max_pos_err={max_pos_err:.6e} Bohr, max_vel_err={max_vel_err:.6e} Bohr/au, max_dE={:.6e} Ha, shadow_err={max_shadow_err:.3e} Ha",
            traj.summary.max_abs_energy_drift_ha
        );
        pos_errors.push(max_pos_err);
        vel_errors.push(max_vel_err);
        energy_drifts.push(traj.summary.max_abs_energy_drift_ha);
    }

    // Verify O(dt^2) global error and energy oscillation scaling (ratio ~ 4 when dt halves).
    let pos_ratio_1 = pos_errors[0] / pos_errors[1];
    let pos_ratio_2 = pos_errors[1] / pos_errors[2];
    let vel_ratio_1 = vel_errors[0] / vel_errors[1];
    let vel_ratio_2 = vel_errors[1] / vel_errors[2];
    let de_ratio_1 = energy_drifts[0] / energy_drifts[1];
    let de_ratio_2 = energy_drifts[1] / energy_drifts[2];
    println!(
        "harmonic dt-halving ratios: pos=({pos_ratio_1:.3}, {pos_ratio_2:.3}), vel=({vel_ratio_1:.3}, {vel_ratio_2:.3}), dE=({de_ratio_1:.3}, {de_ratio_2:.3})"
    );
    assert!(
        (3.85..=4.15).contains(&pos_ratio_1) && (3.90..=4.10).contains(&pos_ratio_2),
        "position O(dt^2) ratios out of range: {pos_ratio_1}, {pos_ratio_2}"
    );
    assert!(
        (3.85..=4.15).contains(&vel_ratio_1) && (3.90..=4.10).contains(&vel_ratio_2),
        "velocity O(dt^2) ratios out of range: {vel_ratio_1}, {vel_ratio_2}"
    );
    assert!(
        (3.85..=4.15).contains(&de_ratio_1) && (3.90..=4.10).contains(&de_ratio_2),
        "energy-oscillation O(dt^2) ratios out of range: {de_ratio_1}, {de_ratio_2}"
    );
    assert!(pos_errors[2] < 5.0e-5, "finest dt position error too large");
    assert!(vel_errors[2] < 5.0e-7, "finest dt velocity error too large");
}

#[test]
fn diatomic_spring_conservation_com_momentum_and_time_reversibility() {
    let cell =
        Cell::from_user_rows_bohr([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).unwrap();
    // Place atoms near x = 0 so positive COM motion intentionally wraps across the periodic boundary.
    let r0_0 = [11.2, 6.0, 6.0];
    let r0_1 = [13.9, 6.0, 6.0]; // bond = 2.7 Bohr vs r_eq = 2.4 Bohr
    let atoms = [
        Atom::new("C", cell.cartesian_bohr_to_fractional(r0_0)),
        Atom::new("O", cell.cartesian_bohr_to_fractional(r0_1)),
    ];
    let mut mass_overrides = BTreeMap::new();
    mass_overrides.insert("C".to_string(), 12.0);
    mass_overrides.insert("O".to_string(), 16.0);

    // 1. Test zero-COM diatomic vibrational trajectory against exact reduced-mass analytic solution.
    let v_rel = 0.0015;
    let m1 = amu_to_me(12.0);
    let m2 = amu_to_me(16.0);
    let mu = (m1 * m2) / (m1 + m2);
    let k = 0.08;
    let omega = (k / mu).sqrt();
    let v_init_com0 = [
        [-v_rel * m2 / (m1 + m2), 0.0, 0.0],
        [v_rel * m1 / (m1 + m2), 0.0, 0.0],
    ];
    let settings = MdSettings {
        dt_fs: 0.2,
        steps: 100,
        ensemble: MdEnsemble::Nve,
        initial_velocities: InitialVelocities::ExplicitBohrPerAu(v_init_com0.to_vec()),
        remove_com_momentum: true,
        warm_start: false,
        mass_overrides_amu: mass_overrides.clone(),
    };
    let mut eval = DiatomicSpringEvaluator {
        k_ha_bohr2: k,
        r_eq_bohr: 2.4,
    };
    let traj = run_nve(
        cell.clone(),
        &atoms,
        &[],
        settings,
        &mut eval,
        "diatomic-com0".to_string(),
    )
    .unwrap();
    assert!(
        traj.summary.max_com_momentum_norm_au < 1.0e-12,
        "COM momentum not conserved: {:e}",
        traj.summary.max_com_momentum_norm_au
    );
    let stretch0 = 2.7 - 2.4;
    let mut max_bond_err = 0.0_f64;
    for frame in &traj.frames {
        let t = frame.time_au;
        let bond_exact = 2.4 + stretch0 * (omega * t).cos() + (v_rel / omega) * (omega * t).sin();
        let dx = frame.unwrapped_positions_bohr[1][0] - frame.unwrapped_positions_bohr[0][0];
        max_bond_err = max_bond_err.max((dx - bond_exact).abs());
    }
    println!(
        "diatomic zero-COM: max_bond_err={max_bond_err:.6e} Bohr, max_dE={:.6e} Ha, max_|P_com|={:.3e} au",
        traj.summary.max_abs_energy_drift_ha, traj.summary.max_com_momentum_norm_au
    );
    assert!(
        max_bond_err < 2.0e-4,
        "bond error too large: {max_bond_err}"
    );

    // 2. Test exact Velocity Verlet time-reversibility WITH periodic boundary crossing!
    let v_crossing = [[0.015, 0.002, -0.001], [0.017, -0.001, 0.002]];
    let rev_settings = MdSettings {
        dt_fs: 0.4,
        steps: 60,
        ensemble: MdEnsemble::Nve,
        initial_velocities: InitialVelocities::ExplicitBohrPerAu(v_crossing.to_vec()),
        remove_com_momentum: false,
        warm_start: false,
        mass_overrides_amu: mass_overrides,
    };
    let mut driver = MdDriver::new(
        cell,
        &atoms,
        &[],
        rev_settings,
        &mut eval,
        "diatomic-rev".to_string(),
    )
    .unwrap();
    let initial_pos = driver.state().unwrapped_positions_bohr.clone();
    let initial_vel = driver.state().velocities_bohr_per_au.clone();

    let n_steps = 60;
    let mut wrapped_boundary = false;
    for _ in 0..n_steps {
        let frame = driver.step_nve(&mut eval).unwrap();
        // Verify unwrapped positions moved beyond the 12 Bohr box while fractional stayed in [0, 1).
        for frac in &frame.fractional_positions {
            for &c in frac {
                assert!((0.0..1.0).contains(&c), "fractional out of [0, 1): {c}");
            }
        }
        if frame.unwrapped_positions_bohr[0][0] > 12.0 {
            wrapped_boundary = true;
        }
    }
    assert!(
        wrapped_boundary,
        "expected atom 0 to cross periodic box boundary during forward leg"
    );

    driver.flip_velocities();
    for _ in 0..n_steps {
        driver.step_nve(&mut eval).unwrap();
    }

    let mut max_pos_rev_err = 0.0_f64;
    let mut max_vel_rev_err = 0.0_f64;
    for i in 0..2 {
        for a in 0..3 {
            max_pos_rev_err = max_pos_rev_err
                .max((driver.state().unwrapped_positions_bohr[i][a] - initial_pos[i][a]).abs());
            max_vel_rev_err = max_vel_rev_err
                .max((driver.state().velocities_bohr_per_au[i][a] + initial_vel[i][a]).abs());
        }
    }
    println!(
        "time-reversibility (N={n_steps} with PBC crossing): max_pos_err={max_pos_rev_err:.3e} Bohr, max_vel_err={max_vel_rev_err:.3e} Bohr/au"
    );
    assert!(
        max_pos_rev_err < 1.0e-12,
        "position reversibility error: {max_pos_rev_err:e}"
    );
    assert!(
        max_vel_rev_err < 1.0e-12,
        "velocity reversibility error: {max_vel_rev_err:e}"
    );
}

#[test]
fn scf_failure_leaves_state_bit_identical() {
    let cell =
        Cell::from_user_rows_bohr([[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]]).unwrap();
    let atoms = [Atom::new("Si", [0.52, 0.5, 0.5])];
    let settings = MdSettings {
        dt_fs: 0.5,
        steps: 6,
        ensemble: MdEnsemble::Nve,
        initial_velocities: InitialVelocities::ExplicitBohrPerAu(vec![[0.001, -0.0005, 0.0002]]),
        remove_com_momentum: false,
        warm_start: true,
        mass_overrides_amu: BTreeMap::new(),
    };

    // Fail with NotConverged on call index 4 (which corresponds to step 4).
    let mut eval = FailingEvaluator {
        inner: HarmonicTrapEvaluator {
            center_bohr: [7.5, 7.5, 7.5],
            k_ha_bohr2: [0.04, 0.04, 0.04],
        },
        calls: 0,
        fail_on_call: Some(4),
        fail_with_nonfinite: false,
    };
    let mut driver = MdDriver::new(
        cell.clone(),
        &atoms,
        &[],
        settings.clone(),
        &mut eval,
        "fail-test".to_string(),
    )
    .unwrap();
    for _ in 0..3 {
        driver.step_nve(&mut eval).unwrap();
    }
    assert_eq!(driver.state().step, 3);
    let snapshot_before = driver.state().clone();
    let frames_before = driver.frames_completed();
    let has_seed_before = driver.has_seed();

    let err = driver.step_nve(&mut eval).unwrap_err();
    assert!(matches!(err, ScfError::NotConverged { .. }));
    assert_state_bit_identical(driver.state(), &snapshot_before);
    assert_eq!(driver.frames_completed(), frames_before);
    assert_eq!(driver.has_seed(), has_seed_before);

    // Also verify non-finite force injection leaves state bit-identical.
    eval.fail_on_call = Some(eval.calls);
    eval.fail_with_nonfinite = true;
    let err2 = driver.step_nve(&mut eval).unwrap_err();
    assert!(matches!(err2, ScfError::NonFinite));
    assert_state_bit_identical(driver.state(), &snapshot_before);
    assert_eq!(driver.frames_completed(), frames_before);

    // After transient failure clears, continuing from step 3 matches an uninterrupted run bit-for-bit.
    eval.fail_on_call = None;
    let step4_after_retry = driver.step_nve(&mut eval).unwrap();
    let mut clean_eval = HarmonicTrapEvaluator {
        center_bohr: [7.5, 7.5, 7.5],
        k_ha_bohr2: [0.04, 0.04, 0.04],
    };
    let mut clean_driver = MdDriver::new(
        cell,
        &atoms,
        &[],
        settings,
        &mut clean_eval,
        "fail-test".to_string(),
    )
    .unwrap();
    for _ in 0..4 {
        clean_driver.step_nve(&mut clean_eval).unwrap();
    }
    assert_state_bit_identical(driver.state(), clean_driver.state());
    assert_eq!(step4_after_retry.step, 4);
}

#[test]
fn exact_restart_bit_identical_and_mismatch_rejection() {
    let cell =
        Cell::from_user_rows_bohr([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]]).unwrap();
    let atoms = [
        Atom::new("Si", cell.cartesian_bohr_to_fractional([5.5, 7.0, 7.0])),
        Atom::new("Si", cell.cartesian_bohr_to_fractional([8.3, 7.0, 7.0])),
    ];
    let settings = MdSettings {
        dt_fs: 0.35,
        steps: 10,
        ensemble: MdEnsemble::Nve,
        initial_velocities: InitialVelocities::MaxwellBoltzmann {
            temperature_k: 300.0,
            seed: 20261209,
            remove_com_momentum: true,
        },
        remove_com_momentum: true,
        warm_start: false,
        mass_overrides_amu: BTreeMap::new(),
    };
    let identity = "sha256-exact-restart-identity".to_string();

    // Continuous 0..=10
    let mut eval_cont = DiatomicSpringEvaluator {
        k_ha_bohr2: 0.07,
        r_eq_bohr: 2.5,
    };
    let cont = run_nve(
        cell.clone(),
        &atoms,
        &[],
        settings.clone(),
        &mut eval_cont,
        identity.clone(),
    )
    .unwrap();

    // Split: 0..=4 -> JSON roundtrip -> 4..=10
    let mut eval_split = DiatomicSpringEvaluator {
        k_ha_bohr2: 0.07,
        r_eq_bohr: 2.5,
    };
    let mut driver1 = MdDriver::new(
        cell.clone(),
        &atoms,
        &[],
        settings.clone(),
        &mut eval_split,
        identity.clone(),
    )
    .unwrap();
    let mut split_frames = vec![driver1.current_frame()];
    split_frames.extend(driver1.run_steps(&mut eval_split, 4).unwrap());
    let snap = driver1.restart_snapshot();
    assert_eq!(snap.version, MD_RESTART_VERSION);
    assert_eq!(snap.state.step, 4);
    assert_eq!(snap.frames_completed, 5);

    let json = snap.to_json().unwrap();
    let restored_snap = MdRestart::from_json(&json).unwrap();
    assert_state_bit_identical(&snap.state, &restored_snap.state);
    assert_eq!(snap.dt_au.to_bits(), restored_snap.dt_au.to_bits());
    assert_eq!(
        snap.initial_total_energy_ha.to_bits(),
        restored_snap.initial_total_energy_ha.to_bits()
    );

    let mut driver2 = MdDriver::from_restart(
        cell.clone(),
        &atoms,
        settings.clone(),
        &identity,
        restored_snap.clone(),
    )
    .unwrap();
    split_frames.extend(driver2.run_steps(&mut eval_split, 6).unwrap());
    assert_eq!(split_frames.len(), cont.frames.len());
    assert_state_bit_identical(driver2.state(), &cont.final_restart.state);
    for (fc, fs) in cont.frames.iter().zip(&split_frames) {
        assert_eq!(fc.step, fs.step);
        assert_eq!(fc.time_au.to_bits(), fs.time_au.to_bits());
        assert_eq!(
            fc.potential_energy_ha.to_bits(),
            fs.potential_energy_ha.to_bits()
        );
        assert_eq!(
            fc.kinetic_energy_ha.to_bits(),
            fs.kinetic_energy_ha.to_bits()
        );
        assert_eq!(fc.total_energy_ha.to_bits(), fs.total_energy_ha.to_bits());
        assert_eq!(fc.temperature_k.to_bits(), fs.temperature_k.to_bits());
        for i in 0..2 {
            for a in 0..3 {
                assert_eq!(
                    fc.unwrapped_positions_bohr[i][a].to_bits(),
                    fs.unwrapped_positions_bohr[i][a].to_bits()
                );
                assert_eq!(
                    fc.velocities_bohr_per_au[i][a].to_bits(),
                    fs.velocities_bohr_per_au[i][a].to_bits()
                );
                assert_eq!(
                    fc.forces_ha_bohr[i][a].to_bits(),
                    fs.forces_ha_bohr[i][a].to_bits()
                );
            }
        }
    }

    // Mismatch fail-closed checks:
    // 1. Wrong version
    let mut bad_ver = restored_snap.clone();
    bad_ver.version = MD_RESTART_VERSION + 1;
    assert!(
        MdDriver::from_restart(cell.clone(), &atoms, settings.clone(), &identity, bad_ver).is_err()
    );

    // 2. Wrong identity
    assert!(
        MdDriver::from_restart(
            cell.clone(),
            &atoms,
            settings.clone(),
            "different-identity",
            restored_snap.clone()
        )
        .is_err()
    );

    // 3. Mismatched dt_fs / dt_au
    let mut wrong_dt = settings.clone();
    wrong_dt.dt_fs = 0.5;
    assert!(
        MdDriver::from_restart(
            cell.clone(),
            &atoms,
            wrong_dt,
            &identity,
            restored_snap.clone()
        )
        .is_err()
    );

    // 4. Mismatched atom count
    assert!(
        MdDriver::from_restart(
            cell.clone(),
            &atoms[..1],
            settings.clone(),
            &identity,
            restored_snap.clone()
        )
        .is_err()
    );

    // 5. Inconsistent frames_completed
    let mut bad_frames = restored_snap.clone();
    bad_frames.frames_completed = 99;
    assert!(MdDriver::from_restart(cell, &atoms, settings, &identity, bad_frames).is_err());

    // 6. Corrupted / unknown-key JSON fails closed
    assert!(MdRestart::from_json(&json.replacen("{", "{\"extra\":1,", 1)).is_err());
    assert!(MdRestart::from_json(&json[..json.len() - 5]).is_err());
}

#[test]
fn explicit_ang_per_fs_and_input_validation() {
    let cell =
        Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    let atoms = [Atom::new("Si", [0.5, 0.5, 0.5])];
    let v_ang_fs = [[0.02, -0.01, 0.03]];
    let v_bohr_au = [[
        ang_per_fs_to_bohr_per_au(0.02),
        ang_per_fs_to_bohr_per_au(-0.01),
        ang_per_fs_to_bohr_per_au(0.03),
    ]];
    let mut eval1 = HarmonicTrapEvaluator {
        center_bohr: [5.0, 5.0, 5.0],
        k_ha_bohr2: [0.02, 0.02, 0.02],
    };
    let mut eval2 = HarmonicTrapEvaluator {
        center_bohr: [5.0, 5.0, 5.0],
        k_ha_bohr2: [0.02, 0.02, 0.02],
    };
    let s1 = MdSettings {
        dt_fs: 0.5,
        steps: 3,
        initial_velocities: InitialVelocities::ExplicitAngPerFs(v_ang_fs.to_vec()),
        remove_com_momentum: false,
        ..MdSettings::default()
    };
    let s2 = MdSettings {
        dt_fs: 0.5,
        steps: 3,
        initial_velocities: InitialVelocities::ExplicitBohrPerAu(v_bohr_au.to_vec()),
        remove_com_momentum: false,
        ..MdSettings::default()
    };
    let t1 = run_nve(cell.clone(), &atoms, &[], s1, &mut eval1, "u1".into()).unwrap();
    let t2 = run_nve(cell.clone(), &atoms, &[], s2, &mut eval2, "u2".into()).unwrap();
    assert_state_bit_identical(&t1.final_restart.state, &t2.final_restart.state);

    // Invalid settings fail closed.
    for bad in [
        MdSettings {
            dt_fs: 0.0,
            ..MdSettings::default()
        },
        MdSettings {
            dt_fs: -0.5,
            ..MdSettings::default()
        },
        MdSettings {
            dt_fs: f64::NAN,
            ..MdSettings::default()
        },
        MdSettings {
            initial_velocities: InitialVelocities::ExplicitBohrPerAu(vec![]),
            ..MdSettings::default()
        },
        MdSettings {
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: -10.0,
                seed: 1,
                remove_com_momentum: true,
            },
            ..MdSettings::default()
        },
    ] {
        assert!(bad.validate(1).is_err());
    }
}

#[test]
fn nc_pure_pw_bomd_nve_conservation_and_dt_halving() {
    // 2-atom closed-shell insulating NC pure-PW system in a 6x6x6 Bohr cubic cell
    // (z = 2.0 per atom, 2 occupied bands, smooth rc = 1.8 Bohr, E_cut = 5.0 Ha = 10 Ry).
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.13, 0.21, 0.32]),
        Atom::new("Xx", [0.61, 0.55, 0.71]),
    ];
    let pp = common::potential_with_atomic_start(2.0, 1.8, true, 161, "SLA PZ");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let opts = ScfOptions {
        standard: Some(StandardProfile {
            threshold_ha: 5.0e-13,
        }),
        verification: Verification::FixedPoint,
        cutoff_hartree: 5.0,
        bands: Some(4),
        gamma_real: GammaReal::On,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        ..ScfOptions::default()
    };
    let profile = Profile::from_standard_ha(5.0e-13).unwrap();
    let mut mass_overrides = BTreeMap::new();
    mass_overrides.insert("Xx".to_string(), 28.085);

    let total_time_fs = 2.0;
    let mut drifts = Vec::new();

    for dt_fs in [0.5_f64, 0.25_f64] {
        let steps = (total_time_fs / dt_fs).round() as usize;
        let mut evaluator = NcPurePwEvaluator::new(
            &species,
            NcPurePwConfig {
                options: opts.clone(),
                profile,
                k_points: k_points.clone(),
                save_ionic_seed: true,
            },
        )
        .unwrap();
        let settings = MdSettings {
            dt_fs,
            steps,
            ensemble: MdEnsemble::Nve,
            initial_velocities: InitialVelocities::Zero,
            remove_com_momentum: true,
            warm_start: true,
            mass_overrides_amu: mass_overrides.clone(),
        };
        let traj = run_nve(
            cell.clone(),
            &atoms,
            &species,
            settings,
            &mut evaluator,
            format!("nc-bomd-dt-{dt_fs}"),
        )
        .unwrap();
        assert_eq!(traj.frames.len(), steps + 1);
        for frame in &traj.frames {
            assert!(frame.verified, "step {} was not verified", frame.step);
            assert!(frame.scf_iterations > 0);
        }
        let max_k = traj
            .frames
            .iter()
            .map(|f| f.kinetic_energy_ha)
            .fold(0.0_f64, f64::max);
        let initial_force_norm = (traj.frames[0].forces_ha_bohr[1][0].powi(2)
            + traj.frames[0].forces_ha_bohr[1][1].powi(2)
            + traj.frames[0].forces_ha_bohr[1][2].powi(2))
        .sqrt();
        println!(
            "NC BOMD dt={dt_fs:.2} fs steps={steps}: |F0|={initial_force_norm:.6e} Ha/Bohr, max_K={max_k:.6e} Ha, max_|dE|={:.6e} Ha, rms_dE={:.6e} Ha, max_|P_com|={:.3e} au",
            traj.summary.max_abs_energy_drift_ha,
            traj.summary.rms_energy_drift_ha,
            traj.summary.max_com_momentum_norm_au
        );
        assert!(
            initial_force_norm > 1.0e-4,
            "expected nontrivial initial KS force, got {initial_force_norm:e}"
        );
        assert!(
            max_k > 1.0e-6,
            "expected nontrivial kinetic energy transfer, got {max_k:e}"
        );
        assert!(
            traj.summary.max_abs_energy_drift_ha < 1.0e-5,
            "total energy drift too large: {:e} Ha",
            traj.summary.max_abs_energy_drift_ha
        );
        assert!(
            traj.summary.max_abs_energy_drift_ha < 0.05 * max_k,
            "energy drift ({:e}) not well below kinetic energy exchange ({max_k:e})",
            traj.summary.max_abs_energy_drift_ha
        );
        drifts.push(traj.summary.max_abs_energy_drift_ha);
    }

    let drift_ratio = drifts[0] / drifts[1];
    println!(
        "NC BOMD dt-halving drift ratio (0.50 fs / 0.25 fs) = {drift_ratio:.3} ({:.6e} / {:.6e})",
        drifts[0], drifts[1]
    );
    assert!(
        drifts[1] < drifts[0] && drift_ratio > 3.5,
        "expected O(dt^2) dt-halving drift reduction (~4x), got ratio {drift_ratio:.3}"
    );
}

/// Phase 1A qualified bit-exact split-resume test (`warm_start = false`, cold SCF per step).
///
/// Under the Phase 1A nuclear-only restart contract, bit-exact split-resume continuity across
/// `MdRestart::to_json` -> `MdRestart::from_json` -> `MdDriver::from_restart` is reserved
/// strictly for `warm_start = false` fixtures where no electronic `IonicSeed` is carried across
/// steps.
#[test]
fn nc_pure_pw_bomd_exact_restart_bit_identical() {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.13, 0.21, 0.32]),
        Atom::new("Xx", [0.61, 0.55, 0.71]),
    ];
    let pp = common::potential_with_atomic_start(2.0, 1.8, true, 161, "SLA PZ");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let opts = ScfOptions {
        standard: Some(StandardProfile {
            threshold_ha: 5.0e-12,
        }),
        verification: Verification::FixedPoint,
        cutoff_hartree: 3.0,
        bands: Some(4),
        gamma_real: GammaReal::On,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        ..ScfOptions::default()
    };
    let profile = Profile::from_standard_ha(5.0e-12).unwrap();
    let mut mass_overrides = BTreeMap::new();
    mass_overrides.insert("Xx".to_string(), 10.0);

    // Cold-start per step (`warm_start = false`) makes split restart bit-identical to continuous.
    let settings = MdSettings {
        dt_fs: 1.0,
        steps: 4,
        ensemble: MdEnsemble::Nve,
        initial_velocities: InitialVelocities::Zero,
        remove_com_momentum: true,
        warm_start: false,
        mass_overrides_amu: mass_overrides,
    };
    let identity = "nc-exact-restart-id".to_string();

    let mut eval_cont = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options: opts.clone(),
            profile,
            k_points: k_points.clone(),
            save_ionic_seed: false,
        },
    )
    .unwrap();
    let cont = run_nve(
        cell.clone(),
        &atoms,
        &species,
        settings.clone(),
        &mut eval_cont,
        identity.clone(),
    )
    .unwrap();

    let mut eval_split = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options: opts,
            profile,
            k_points,
            save_ionic_seed: false,
        },
    )
    .unwrap();
    let mut d1 = MdDriver::new(
        cell.clone(),
        &atoms,
        &species,
        settings.clone(),
        &mut eval_split,
        identity.clone(),
    )
    .unwrap();
    assert!(!d1.has_seed(), "warm_start=false must not retain IonicSeed");
    d1.run_steps(&mut eval_split, 2).unwrap();
    let json = d1.restart_snapshot().to_json().unwrap();
    let restored = MdRestart::from_json(&json).unwrap();
    let mut d2 = MdDriver::from_restart(cell, &atoms, settings, &identity, restored).unwrap();
    assert!(!d2.has_seed(), "warm_start=false must resume with no seed");
    let resumed_frames = d2.run_steps(&mut eval_split, 2).unwrap();

    assert_state_bit_identical(d2.state(), &cont.final_restart.state);
    assert_eq!(
        resumed_frames[0].scf_iterations,
        cont.frames[3].scf_iterations
    );
    assert_eq!(
        resumed_frames[1].scf_iterations,
        cont.frames[4].scf_iterations
    );
}

/// Phase 1A default warm-start (`warm_start = true`) nuclear-only split-resume test.
///
/// Validates the documented Phase 1A nuclear-only restart contract via `MdDriver::from_restart`:
/// - `d2.has_seed() == false` immediately after resume (`IonicSeed` is not persisted);
/// - the first resumed step (step 3) performs a fresh (cold) SCF (`scf_iterations` increases);
/// - `d2.has_seed() == true` immediately after step 3;
/// - the subsequent step (step 4) re-acquires electronic warm-start (`scf_iterations` drops);
/// - resumed energies, forces, positions, and velocities stay within predeclared tight budgets.
#[test]
fn nc_pure_pw_bomd_default_warm_start_resume_nuclear_only() {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.13, 0.21, 0.32]),
        Atom::new("Xx", [0.61, 0.55, 0.71]),
    ];
    let pp = common::potential_with_atomic_start(2.0, 1.8, true, 161, "SLA PZ");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_points = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let opts = ScfOptions {
        standard: Some(StandardProfile {
            threshold_ha: 5.0e-12,
        }),
        verification: Verification::FixedPoint,
        cutoff_hartree: 3.0,
        bands: Some(4),
        gamma_real: GammaReal::On,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        ..ScfOptions::default()
    };
    let profile = Profile::from_standard_ha(5.0e-12).unwrap();
    let mut mass_overrides = BTreeMap::new();
    mass_overrides.insert("Xx".to_string(), 28.085);

    // Default `warm_start = true` (inherited from `MdSettings::default()`) with a physical
    // time step (`dt_fs = 0.25`) so warm-start accelerates consecutive ionic SCF solves.
    let settings = MdSettings {
        dt_fs: 0.25,
        steps: 4,
        ensemble: MdEnsemble::Nve,
        initial_velocities: InitialVelocities::Zero,
        remove_com_momentum: true,
        mass_overrides_amu: mass_overrides,
        ..MdSettings::default()
    };
    assert!(
        settings.warm_start,
        "default MdSettings must enable warm_start"
    );
    let identity = "nc-warm-start-nuclear-only-restart-id".to_string();

    // Continuous reference run (0..=4) with in-memory warm-start throughout.
    let mut eval_cont = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options: opts.clone(),
            profile,
            k_points: k_points.clone(),
            save_ionic_seed: true,
        },
    )
    .unwrap();
    let cont = run_nve(
        cell.clone(),
        &atoms,
        &species,
        settings.clone(),
        &mut eval_cont,
        identity.clone(),
    )
    .unwrap();

    // Split run: 0..=2 -> JSON nuclear-only roundtrip -> from_restart -> 3..=4.
    let mut eval_split = NcPurePwEvaluator::new(
        &species,
        NcPurePwConfig {
            options: opts,
            profile,
            k_points,
            save_ionic_seed: true,
        },
    )
    .unwrap();
    let mut d1 = MdDriver::new(
        cell.clone(),
        &atoms,
        &species,
        settings.clone(),
        &mut eval_split,
        identity.clone(),
    )
    .unwrap();
    assert!(
        d1.has_seed(),
        "warm_start=true must capture IonicSeed after step 0"
    );
    d1.run_steps(&mut eval_split, 2).unwrap();
    assert!(
        d1.has_seed(),
        "warm_start=true must retain IonicSeed at step 2"
    );

    let json = d1.restart_snapshot().to_json().unwrap();
    let restored = MdRestart::from_json(&json).unwrap();
    let mut d2 = MdDriver::from_restart(cell, &atoms, settings, &identity, restored).unwrap();
    assert!(
        !d2.has_seed(),
        "Phase 1A nuclear-only from_restart must start with has_seed() == false"
    );

    // Step 3: cold SCF on first resumed step, then electronic seed is re-acquired.
    let f3 = d2.step_nve(&mut eval_split).unwrap();
    assert!(
        d2.has_seed(),
        "has_seed() must be true after completing first resumed step"
    );
    assert!(
        f3.scf_iterations > cont.frames[3].scf_iterations,
        "expected cold SCF on first resumed step (split={} vs cont={})",
        f3.scf_iterations,
        cont.frames[3].scf_iterations
    );

    // Step 4: warm-start re-acquisition reduces SCF iterations below cold step 3.
    let f4 = d2.step_nve(&mut eval_split).unwrap();
    assert!(d2.has_seed(), "has_seed() must remain true on step 4");
    assert!(
        f4.scf_iterations < f3.scf_iterations,
        "expected warm-start re-acquisition on step 4 (step4={} vs cold step3={})",
        f4.scf_iterations,
        f3.scf_iterations
    );

    // Predeclared tight numerical budgets at standard_threshold_ha = 5e-12.
    let max_vec3_diff = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
        a.iter()
            .zip(b.iter())
            .flat_map(|(u, v)| (0..3).map(move |k| (u[k] - v[k]).abs()))
            .fold(0.0_f64, f64::max)
    };
    let de_pot_3 = (f3.potential_energy_ha - cont.frames[3].potential_energy_ha).abs();
    let df_3 = max_vec3_diff(&f3.forces_ha_bohr, &cont.frames[3].forces_ha_bohr);
    let de_tot_3 = (f3.total_energy_ha - cont.frames[3].total_energy_ha).abs();
    let de_tot_4 = (f4.total_energy_ha - cont.frames[4].total_energy_ha).abs();
    let dr_4 = max_vec3_diff(
        &f4.unwrapped_positions_bohr,
        &cont.frames[4].unwrapped_positions_bohr,
    );
    let dv_3 = max_vec3_diff(
        &f3.velocities_bohr_per_au,
        &cont.frames[3].velocities_bohr_per_au,
    );
    let dv_4 = max_vec3_diff(
        &f4.velocities_bohr_per_au,
        &cont.frames[4].velocities_bohr_per_au,
    );
    println!(
        "NC BOMD warm_start=true nuclear-only resume: scf_iters cont=({},{}) split=({},{}), |dE_pot(3)|={de_pot_3:.3e}, max|dF(3)|={df_3:.3e}, |dE_tot(3,4)|=({de_tot_3:.3e},{de_tot_4:.3e}), max|dr(4)|={dr_4:.3e}, max|dv(3,4)|=({dv_3:.3e},{dv_4:.3e})",
        cont.frames[3].scf_iterations,
        cont.frames[4].scf_iterations,
        f3.scf_iterations,
        f4.scf_iterations
    );

    // Predeclared tight numerical budgets at standard_threshold_ha = 5e-12
    // (Hellmann-Feynman force sensitivity scales as O(sqrt(threshold_ha)) ~ 3e-6 Ha/Bohr).
    assert!(de_pot_3 < 5.0e-12, "|dE_pot(3)|={de_pot_3:e} >= 5e-12 Ha");
    assert!(df_3 < 2.0e-6, "max|dF(3)|={df_3:e} >= 2e-6 Ha/Bohr");
    assert!(
        de_tot_3.max(de_tot_4) < 2.0e-8,
        "|dE_tot(3..4)|={:e} >= 2e-8 Ha",
        de_tot_3.max(de_tot_4)
    );
    assert!(dr_4 < 2.0e-8, "max|dr(4)|={dr_4:e} >= 2e-8 Bohr");
    assert!(
        dv_3.max(dv_4) < 1.0e-9,
        "max|dv(3..4)|={:e} >= 1e-9 Bohr/au",
        dv_3.max(dv_4)
    );
}
