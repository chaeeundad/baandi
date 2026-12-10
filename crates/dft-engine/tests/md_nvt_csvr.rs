//! Predeclared Stage B verification gates (Gates B1-B4, pure engine) for fixed-cell
//! canonical NVT Bussi-Donadio-Parrinello CSVR thermostat dynamics (NO NPT / barostats).
//!
//! Gates covered here:
//! - **Gate B1:** Exact RNG restart (`MdRestart::to_json`/`from_json`) bit-identity
//!   (including zero-KE startup edge case) + transactional SCF failure safety leaving
//!   `MdState` (including `thermostat_rng_state` and `thermostat_heat_ha`) bit-identical.
//! - **Gate B2:** Exact active DOF / COM handling across `N = 1` (`dof = 3`), `N = 4`
//!   with `remove_com_momentum = true` (`dof = 9`, `max |P_com| < 1e-13 au`), and `N = 4`
//!   with `remove_com_momentum = false` (`dof = 12`), plus fail-closed input/ensemble validation.
//! - **Gate B3:** Multi-seed canonical kinetic-energy distribution across 8 independent seeds
//!   x 20,000 production steps (after 2,000 burn-in steps) on a coupled 3D anharmonic 4-atom
//!   system (`N_f = 9`, `T = 300 K`, `tau_fs = 10.0`, `dt_fs = 0.5`), verified with Sokal
//!   automatic-window autocorrelation-aware statistics, between-seed SEs, and thinned
//!   decorrelated empirical quantiles against exact `chi^2(9)` quantiles.
//! - **Gate B4:** `dt` sensitivity (`dt = 0.50, 0.25, 0.125 fs`) verifying `O(dt^2)` scaling
//!   of the Bussi effective conserved quantity `H_tilde = E_tot - Q_thermostat` and
//!   statistical consistency of `<K>` across `dt`.
//!
//! Note: Analytic model tests verify statistical and numerical properties of the integrator
//! and thermostat only; no claim of physical validation from synthetic tests alone is made.

use dft_engine::{
    ionic::{ForceEvaluator, IonicEvaluation},
    md::{
        InitialVelocities, MD_RESTART_VERSION, MdDriver, MdEnsemble, MdRestart, MdSettings,
        MdState, csvr_sample_one_step_kinetic_energy, degrees_of_freedom, run_nve, run_trajectory,
    },
    model::ScfError,
    refscf::delivered::IonicSeed,
};
use dft_geometry::{Atom, Cell};
use dft_units::dynamics::kelvin_to_ha;
use std::collections::BTreeMap;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Analytic coupled anharmonic model evaluators
// ---------------------------------------------------------------------------

/// Coupled 3D anharmonic 4-atom tetrahedral cluster with exact pairwise Newton's 3rd law
/// (`sum_i F_i == 0` to machine precision) and optional weak isotropic harmonic trap.
struct CoupledAnharmonicClusterEvaluator {
    k_pairs: [f64; 6],
    r0_bohr: f64,
    g3_ha_bohr3: f64,
    g4_ha_bohr4: f64,
    trap_center_bohr: [f64; 3],
    trap_k_ha_bohr2: Option<f64>,
}

impl CoupledAnharmonicClusterEvaluator {
    fn free_cluster() -> Self {
        Self {
            k_pairs: [0.050, 0.055, 0.060, 0.065, 0.070, 0.075],
            r0_bohr: 3.0,
            g3_ha_bohr3: -0.10,
            g4_ha_bohr4: 0.50,
            trap_center_bohr: [10.0, 10.0, 10.0],
            trap_k_ha_bohr2: None,
        }
    }

    fn trapped_cluster(trap_k: f64) -> Self {
        Self {
            trap_k_ha_bohr2: Some(trap_k),
            ..Self::free_cluster()
        }
    }
}

impl ForceEvaluator for CoupledAnharmonicClusterEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let n = atoms.len();
        assert_eq!(n, 4, "CoupledAnharmonicClusterEvaluator expects 4 atoms");
        let mut energy = 0.0;
        let mut forces = vec![[0.0_f64; 3]; n];

        let mut pair_idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let df = std::array::from_fn(|a| {
                    let d = atoms[j].fractional_position[a] - atoms[i].fractional_position[a];
                    d - d.round()
                });
                let dr = cell.fractional_to_cartesian_bohr(df);
                let dist = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                assert!(dist > 1.0e-12, "pair ({i}, {j}) collapsed");
                let u = dist - self.r0_bohr;
                let k = self.k_pairs[pair_idx];
                pair_idx += 1;

                energy += 0.5 * k * u * u
                    + (1.0 / 3.0) * self.g3_ha_bohr3 * u * u * u
                    + 0.25 * self.g4_ha_bohr4 * u * u * u * u;
                let dv_dr = k * u + self.g3_ha_bohr3 * u * u + self.g4_ha_bohr4 * u * u * u;
                let f_coeff = -dv_dr / dist;
                for a in 0..3 {
                    let f_ij = f_coeff * dr[a];
                    forces[j][a] += f_ij;
                    forces[i][a] -= f_ij;
                }
            }
        }

        if let Some(trap_k) = self.trap_k_ha_bohr2 {
            let center_frac = cell.cartesian_bohr_to_fractional(self.trap_center_bohr);
            for (i, atom) in atoms.iter().enumerate() {
                let df = std::array::from_fn(|a| {
                    let d = atom.fractional_position[a] - center_frac[a];
                    d - d.round()
                });
                let dr = cell.fractional_to_cartesian_bohr(df);
                for a in 0..3 {
                    energy += 0.5 * trap_k * dr[a] * dr[a];
                    forces[i][a] -= trap_k * dr[a];
                }
            }
        }

        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: forces,
            scf_iterations: 0,
            verified: true,
            verification_coulomb_error_ha: None,
            density_residual: 0.0,
            seed: None,
        })
    }
}

/// Single-atom 3D coupled anharmonic oscillator (strongly mode-coupled, coercive as |r| -> inf).
struct Anharmonic3DOscillatorEvaluator {
    center_bohr: [f64; 3],
    k_ha_bohr2: [f64; 3],
    g3: f64,
    g4: f64,
    c_cross: [f64; 3],
}

impl Anharmonic3DOscillatorEvaluator {
    fn default_oscillator() -> Self {
        Self {
            center_bohr: [10.0, 10.0, 10.0],
            k_ha_bohr2: [0.040, 0.055, 0.070],
            g3: 0.06,
            g4: 0.30,
            c_cross: [0.15, 0.12, 0.18],
        }
    }
}

impl ForceEvaluator for Anharmonic3DOscillatorEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let center_frac = cell.cartesian_bohr_to_fractional(self.center_bohr);
        let mut energy = 0.0;
        let mut forces = Vec::with_capacity(atoms.len());
        for atom in atoms {
            let df = std::array::from_fn(|a| {
                let d = atom.fractional_position[a] - center_frac[a];
                d - d.round()
            });
            let [x, y, z] = cell.fractional_to_cartesian_bohr(df);
            let r2 = x * x + y * y + z * z;
            energy += 0.5
                * (self.k_ha_bohr2[0] * x * x
                    + self.k_ha_bohr2[1] * y * y
                    + self.k_ha_bohr2[2] * z * z)
                + (1.0 / 3.0) * self.g3 * (x * x * x + y * y * y + z * z * z)
                + 0.25 * self.g4 * r2 * r2
                + self.c_cross[0] * x * x * y * y
                + self.c_cross[1] * y * y * z * z
                + self.c_cross[2] * z * z * x * x;
            let fx = -(self.k_ha_bohr2[0] * x
                + self.g3 * x * x
                + self.g4 * r2 * x
                + 2.0 * self.c_cross[0] * x * y * y
                + 2.0 * self.c_cross[2] * x * z * z);
            let fy = -(self.k_ha_bohr2[1] * y
                + self.g3 * y * y
                + self.g4 * r2 * y
                + 2.0 * self.c_cross[0] * y * x * x
                + 2.0 * self.c_cross[1] * y * z * z);
            let fz = -(self.k_ha_bohr2[2] * z
                + self.g3 * z * z
                + self.g4 * r2 * z
                + 2.0 * self.c_cross[1] * z * y * y
                + 2.0 * self.c_cross[2] * z * x * x);
            forces.push([fx, fy, fz]);
        }
        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: forces,
            scf_iterations: 0,
            verified: true,
            verification_coulomb_error_ha: None,
            density_residual: 0.0,
            seed: None,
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

fn build_tetrahedron_fixture() -> (Cell, Vec<Atom>, BTreeMap<String, f64>) {
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    // Regular tetrahedron of edge length r0 = 3.0 Bohr centered at [10, 10, 10], with small
    // initial asymmetry so all internal modes are excited.
    let s = 3.0 / (2.0 * 2.0_f64.sqrt());
    let coords = [
        [10.0 + s + 0.05, 10.0 + s - 0.02, 10.0 + s],
        [10.0 + s - 0.03, 10.0 - s + 0.04, 10.0 - s],
        [10.0 - s + 0.02, 10.0 + s + 0.03, 10.0 - s - 0.02],
        [10.0 - s - 0.04, 10.0 - s - 0.05, 10.0 + s + 0.02],
    ];
    let atoms = coords
        .iter()
        .map(|&r| Atom::new("C", cell.cartesian_bohr_to_fractional(r)))
        .collect();
    let mut masses = BTreeMap::new();
    masses.insert("C".to_string(), 12.0);
    (cell, atoms, masses)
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
    assert_eq!(
        a.thermostat_heat_ha.to_bits(),
        b.thermostat_heat_ha.to_bits()
    );
    assert_eq!(
        a.conserved_quantity_ha.to_bits(),
        b.conserved_quantity_ha.to_bits()
    );
    assert_eq!(a.thermostat_rng_state, b.thermostat_rng_state);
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

// ---------------------------------------------------------------------------
// Correlation-aware Sokal autocorrelation & exact chi^2(9) CDF/quantile tools
// ---------------------------------------------------------------------------

struct SokalStats {
    mean: f64,
    tau_int: f64,
    window: usize,
    n_eff: f64,
    se_corr: f64,
}

fn sokal_stats(series: &[f64]) -> SokalStats {
    let n = series.len();
    assert!(n >= 100);
    let nf = n as f64;
    let mean = series.iter().sum::<f64>() / nf;
    let var = series.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    assert!(var > 0.0 && var.is_finite());

    let max_lag = (n / 4).min(2_000);
    let mut tau_int = 0.5_f64;
    let mut window = 0usize;
    for lag in 1..=max_lag {
        let mut cov = 0.0;
        for t in 0..(n - lag) {
            cov += (series[t] - mean) * (series[t + lag] - mean);
        }
        let rho = cov / (((n - lag) as f64) * var);
        tau_int += rho;
        window = lag;
        if (lag as f64) >= 6.0 * tau_int.max(0.5) {
            break;
        }
    }
    tau_int = tau_int.max(0.5);
    let n_eff = nf / (2.0 * tau_int);
    let se_corr = (var / n_eff).sqrt();
    SokalStats {
        mean,
        tau_int,
        window,
        n_eff,
        se_corr,
    }
}

/// Exact regularized lower incomplete gamma `P(9/2, x/2)` = CDF of `chi^2(9)` at `x >= 0`,
/// computed via the positive power series `e^{-y} y^a sum_{k>=0} y^k / Gamma(a + k + 1)`
/// with `a = 4.5` and `Gamma(5.5) = (945 / 32) * sqrt(pi)`.
fn chi2_9_cdf(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let y = 0.5 * x;
    let a = 4.5_f64;
    let gamma_a_plus_1 = (945.0 / 32.0) * PI.sqrt();
    let mut term = (-y).exp() * y.powf(a) / gamma_a_plus_1;
    let mut sum = term;
    for k in 1..200 {
        term *= y / (a + (k as f64));
        sum += term;
        if term <= 1.0e-15 * sum {
            break;
        }
    }
    sum.clamp(0.0, 1.0)
}

/// Exact `chi^2(9)` quantile `F^{-1}(p)` by bisection to `1e-13`.
fn chi2_9_quantile(p: f64) -> f64 {
    assert!((0.0..1.0).contains(&p));
    let mut lo = 0.0_f64;
    let mut hi = 60.0_f64;
    while chi2_9_cdf(hi) < p {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if chi2_9_cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Exact `chi^2(9)` PDF `f(x) = x^{7/2} e^{-x/2} / (2^{9/2} Gamma(9/2))`.
fn chi2_9_pdf(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let gamma_4_5 = (105.0 / 16.0) * PI.sqrt();
    x.powf(3.5) * (-0.5 * x).exp() / (2.0_f64.powf(4.5) * gamma_4_5)
}

fn empirical_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    assert!(n >= 2);
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// ---------------------------------------------------------------------------
// Gate B1: Exact RNG restart + zero-KE startup + transactional SCF safety
// ---------------------------------------------------------------------------

#[test]
fn gate_b1_exact_rng_restart_zero_ke_and_transactional_scf_safety() {
    let (cell, atoms, masses) = build_tetrahedron_fixture();
    let identity = "gate-b1-nvt-csvr-identity".to_string();

    // 1. Standard Maxwell-Boltzmann startup: continuous 0..=20 vs split at step 8 via MdRestart JSON.
    let settings = MdSettings {
        dt_fs: 0.5,
        steps: 20,
        ensemble: MdEnsemble::NvtCsvr {
            temperature_k: 300.0,
            tau_fs: 10.0,
            seed: 20261209,
        },
        initial_velocities: InitialVelocities::MaxwellBoltzmann {
            temperature_k: 300.0,
            seed: 77,
            remove_com_momentum: true,
        },
        remove_com_momentum: true,
        warm_start: false,
        mass_overrides_amu: masses.clone(),
    };

    let mut eval_cont = CoupledAnharmonicClusterEvaluator::free_cluster();
    let cont = run_trajectory(
        cell.clone(),
        &atoms,
        &[],
        settings.clone(),
        &mut eval_cont,
        identity.clone(),
    )
    .unwrap();
    assert_eq!(cont.frames.len(), 21);
    assert!(
        cont.summary.thermostat_heat_ha.abs() > 0.0,
        "thermostat must exchange non-zero heat"
    );
    assert!(
        cont.summary.max_com_momentum_norm_au < 1.0e-13,
        "COM momentum drift: {:e}",
        cont.summary.max_com_momentum_norm_au
    );
    assert!(cont.final_restart.state.thermostat_rng_state.is_some());

    let mut eval_split = CoupledAnharmonicClusterEvaluator::free_cluster();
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
    split_frames.extend(driver1.run_steps(&mut eval_split, 8).unwrap());
    let snap = driver1.restart_snapshot();
    assert_eq!(snap.version, MD_RESTART_VERSION);
    assert_eq!(snap.state.step, 8);
    assert!(snap.state.thermostat_rng_state.is_some());

    let json = snap.to_json().unwrap();
    let restored_snap = MdRestart::from_json(&json).unwrap();
    assert_state_bit_identical(&snap.state, &restored_snap.state);

    // Fail-closed ensemble mismatch on restart: NVE settings cannot resume an NVT snapshot.
    let nve_settings = MdSettings {
        ensemble: MdEnsemble::Nve,
        ..settings.clone()
    };
    assert!(
        MdDriver::from_restart(
            cell.clone(),
            &atoms,
            nve_settings,
            &identity,
            restored_snap.clone()
        )
        .is_err()
    );

    let mut driver2 = MdDriver::from_restart(
        cell.clone(),
        &atoms,
        settings.clone(),
        &identity,
        restored_snap,
    )
    .unwrap();
    split_frames.extend(driver2.run_steps(&mut eval_split, 12).unwrap());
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
        assert_eq!(
            fc.thermostat_heat_ha.to_bits(),
            fs.thermostat_heat_ha.to_bits()
        );
        assert_eq!(
            fc.conserved_quantity_ha.to_bits(),
            fs.conserved_quantity_ha.to_bits()
        );
        for i in 0..4 {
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

    // 2. Exact zero-kinetic-energy startup edge case (InitialVelocities::Zero):
    //    must excite active (3N - 3)-dimensional subspace with zero COM momentum and exact restart.
    let zero_settings = MdSettings {
        dt_fs: 0.5,
        steps: 10,
        ensemble: MdEnsemble::NvtCsvr {
            temperature_k: 300.0,
            tau_fs: 10.0,
            seed: 9911,
        },
        initial_velocities: InitialVelocities::Zero,
        remove_com_momentum: true,
        warm_start: false,
        mass_overrides_amu: masses.clone(),
    };
    let mut eval_z = CoupledAnharmonicClusterEvaluator::free_cluster();
    let z_traj = run_trajectory(
        cell.clone(),
        &atoms,
        &[],
        zero_settings.clone(),
        &mut eval_z,
        "zero-ke".into(),
    )
    .unwrap();
    assert_eq!(z_traj.frames[0].kinetic_energy_ha, 0.0);
    assert!(
        z_traj.frames[1].kinetic_energy_ha > 0.0,
        "CSVR must thermalize K=0 initial state on step 1"
    );
    assert!(
        z_traj.summary.max_com_momentum_norm_au < 1.0e-13,
        "zero-KE CSVR COM momentum drift: {:e}",
        z_traj.summary.max_com_momentum_norm_au
    );

    // Split zero-KE trajectory right after step 1 and verify bit-identical continuation.
    let mut eval_zs = CoupledAnharmonicClusterEvaluator::free_cluster();
    let mut z_d1 = MdDriver::new(
        cell.clone(),
        &atoms,
        &[],
        zero_settings.clone(),
        &mut eval_zs,
        "zero-ke".into(),
    )
    .unwrap();
    z_d1.run_steps(&mut eval_zs, 1).unwrap();
    let z_snap = MdRestart::from_json(&z_d1.restart_snapshot().to_json().unwrap()).unwrap();
    let mut z_d2 =
        MdDriver::from_restart(cell.clone(), &atoms, zero_settings, "zero-ke", z_snap).unwrap();
    z_d2.run_steps(&mut eval_zs, 9).unwrap();
    assert_state_bit_identical(z_d2.state(), &z_traj.final_restart.state);

    // 3. Transactional SCF failure safety: mid-step SCF failure (NotConverged AND non-finite)
    //    must leave MdState (including thermostat_rng_state and thermostat_heat_ha) bit-identical!
    let mut failing_eval = FailingEvaluator {
        inner: CoupledAnharmonicClusterEvaluator::free_cluster(),
        calls: 0,
        fail_on_call: Some(5),
        fail_with_nonfinite: false,
    };
    let mut f_driver = MdDriver::new(
        cell.clone(),
        &atoms,
        &[],
        settings.clone(),
        &mut failing_eval,
        identity.clone(),
    )
    .unwrap();
    f_driver.run_steps(&mut failing_eval, 4).unwrap();
    assert_eq!(f_driver.state().step, 4);
    let before_fail = f_driver.state().clone();
    let frames_before = f_driver.frames_completed();

    let err1 = f_driver.step(&mut failing_eval).unwrap_err();
    assert!(matches!(err1, ScfError::NotConverged { .. }));
    assert_state_bit_identical(f_driver.state(), &before_fail);
    assert_eq!(f_driver.frames_completed(), frames_before);

    // Inject NaN force on the next attempt; state and RNG state must still be untouched.
    failing_eval.fail_on_call = Some(failing_eval.calls);
    failing_eval.fail_with_nonfinite = true;
    let err2 = f_driver.step(&mut failing_eval).unwrap_err();
    assert!(matches!(err2, ScfError::NonFinite));
    assert_state_bit_identical(f_driver.state(), &before_fail);
    assert_eq!(f_driver.frames_completed(), frames_before);

    // Clear failure and finish to step 20: must be bit-identical to uninterrupted `cont`!
    failing_eval.fail_on_call = None;
    f_driver.run_steps(&mut failing_eval, 16).unwrap();
    assert_state_bit_identical(f_driver.state(), &cont.final_restart.state);

    println!(
        "Gate B1 PASS: exact RNG split/resume, zero-KE startup (K1={:.4e} Ha, max|P_com|={:.2e} au), and transactional SCF rollback verified bit-identically",
        z_traj.frames[1].kinetic_energy_ha, z_traj.summary.max_com_momentum_norm_au
    );
}

// ---------------------------------------------------------------------------
// Gate B2: Active DOF / COM handling (dof=3, 9, 12) + fail-closed validation
// ---------------------------------------------------------------------------

#[test]
fn gate_b2_dof_com_handling_and_fail_closed_validation() {
    let temp_k = 300.0;
    let kbt = kelvin_to_ha(temp_k);
    let burn_in = 2_000usize;
    let prod_steps = 25_000usize;

    // Regime A: N = 1, remove_com_momentum = true -> active dof = 3 (NOT 0!).
    assert_eq!(degrees_of_freedom(1, true), 3);
    {
        let cell =
            Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .unwrap();
        let atoms = [Atom::new(
            "C",
            cell.cartesian_bohr_to_fractional([10.12, 9.91, 10.08]),
        )];
        let mut masses = BTreeMap::new();
        masses.insert("C".to_string(), 12.0);
        let settings = MdSettings {
            dt_fs: 0.5,
            steps: burn_in + prod_steps,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: temp_k,
                tau_fs: 10.0,
                seed: 101,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: temp_k,
                seed: 101,
                remove_com_momentum: true,
            },
            remove_com_momentum: true,
            warm_start: false,
            mass_overrides_amu: masses,
        };
        let mut eval = Anharmonic3DOscillatorEvaluator::default_oscillator();
        let mut driver =
            MdDriver::new(cell, &atoms, &[], settings, &mut eval, "b2-n1".into()).unwrap();
        driver.run_steps(&mut eval, burn_in).unwrap();
        let prod = driver.run_steps(&mut eval, prod_steps).unwrap();
        let ks: Vec<f64> = prod.iter().map(|f| f.kinetic_energy_ha).collect();
        let st_k = sokal_stats(&ks);
        let ys: Vec<f64> = ks.iter().map(|&k| (k - st_k.mean).powi(2)).collect();
        let st_v = sokal_stats(&ys);

        let k_exact = 0.5 * 3.0 * kbt;
        let v_exact = 0.5 * 3.0 * kbt * kbt;
        let z_k = (st_k.mean - k_exact) / st_k.se_corr;
        let z_v = (st_v.mean - v_exact) / st_v.se_corr;
        println!(
            "Gate B2 (N=1, dof=3): <K>={:.6e} vs {:.6e} (z={:+.2}, tau_K={:.1}), Var(K)={:.6e} vs {:.6e} (z={:+.2}, tau_V={:.1})",
            st_k.mean, k_exact, z_k, st_k.tau_int, st_v.mean, v_exact, z_v, st_v.tau_int
        );
        assert!(z_k.abs() < 3.0, "N=1 dof=3 <K> z={z_k}");
        assert!(z_v.abs() < 3.0, "N=1 dof=3 Var(K) z={z_v}");
    }

    // Regime B: N = 4, remove_com_momentum = true -> active dof = 9, max |P_com| < 1e-13 au.
    assert_eq!(degrees_of_freedom(4, true), 9);
    {
        let (cell, atoms, masses) = build_tetrahedron_fixture();
        let settings = MdSettings {
            dt_fs: 0.5,
            steps: burn_in + prod_steps,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: temp_k,
                tau_fs: 10.0,
                seed: 202,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: temp_k,
                seed: 202,
                remove_com_momentum: true,
            },
            remove_com_momentum: true,
            warm_start: false,
            mass_overrides_amu: masses,
        };
        let mut eval = CoupledAnharmonicClusterEvaluator::free_cluster();
        let mut driver =
            MdDriver::new(cell, &atoms, &[], settings, &mut eval, "b2-n4-com".into()).unwrap();
        driver.run_steps(&mut eval, burn_in).unwrap();
        let prod = driver.run_steps(&mut eval, prod_steps).unwrap();
        let max_pcom = prod
            .iter()
            .map(|f| {
                (f.com_momentum_au[0].powi(2)
                    + f.com_momentum_au[1].powi(2)
                    + f.com_momentum_au[2].powi(2))
                .sqrt()
            })
            .fold(0.0_f64, f64::max);
        let ks: Vec<f64> = prod.iter().map(|f| f.kinetic_energy_ha).collect();
        let st_k = sokal_stats(&ks);
        let ys: Vec<f64> = ks.iter().map(|&k| (k - st_k.mean).powi(2)).collect();
        let st_v = sokal_stats(&ys);

        let k_exact = 0.5 * 9.0 * kbt;
        let v_exact = 0.5 * 9.0 * kbt * kbt;
        let z_k = (st_k.mean - k_exact) / st_k.se_corr;
        let z_v = (st_v.mean - v_exact) / st_v.se_corr;
        println!(
            "Gate B2 (N=4, COM removed, dof=9): <K>={:.6e} vs {:.6e} (z={:+.2}, tau_K={:.1}), Var(K)={:.6e} vs {:.6e} (z={:+.2}, tau_V={:.1}), max|P_com|={:.2e}",
            st_k.mean, k_exact, z_k, st_k.tau_int, st_v.mean, v_exact, z_v, st_v.tau_int, max_pcom
        );
        assert!(max_pcom < 1.0e-13, "max |P_com|={max_pcom:e} >= 1e-13 au");
        assert!(z_k.abs() < 3.0, "N=4 dof=9 <K> z={z_k}");
        assert!(z_v.abs() < 3.0, "N=4 dof=9 Var(K) z={z_v}");
    }

    // Regime C: N = 4, remove_com_momentum = false -> active dof = 12.
    assert_eq!(degrees_of_freedom(4, false), 12);
    {
        let (cell, atoms, masses) = build_tetrahedron_fixture();
        let settings = MdSettings {
            dt_fs: 0.5,
            steps: burn_in + prod_steps,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: temp_k,
                tau_fs: 10.0,
                seed: 303,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: temp_k,
                seed: 303,
                remove_com_momentum: false,
            },
            remove_com_momentum: false,
            warm_start: false,
            mass_overrides_amu: masses,
        };
        let mut eval = CoupledAnharmonicClusterEvaluator::trapped_cluster(0.02);
        let mut driver =
            MdDriver::new(cell, &atoms, &[], settings, &mut eval, "b2-n4-free".into()).unwrap();
        driver.run_steps(&mut eval, burn_in).unwrap();
        let prod = driver.run_steps(&mut eval, prod_steps).unwrap();
        let ks: Vec<f64> = prod.iter().map(|f| f.kinetic_energy_ha).collect();
        let st_k = sokal_stats(&ks);
        let ys: Vec<f64> = ks.iter().map(|&k| (k - st_k.mean).powi(2)).collect();
        let st_v = sokal_stats(&ys);

        let k_exact = 0.5 * 12.0 * kbt;
        let v_exact = 0.5 * 12.0 * kbt * kbt;
        let z_k = (st_k.mean - k_exact) / st_k.se_corr;
        let z_v = (st_v.mean - v_exact) / st_v.se_corr;
        println!(
            "Gate B2 (N=4, COM kept, dof=12): <K>={:.6e} vs {:.6e} (z={:+.2}, tau_K={:.1}), Var(K)={:.6e} vs {:.6e} (z={:+.2}, tau_V={:.1})",
            st_k.mean, k_exact, z_k, st_k.tau_int, st_v.mean, v_exact, z_v, st_v.tau_int
        );
        assert!(z_k.abs() < 3.0, "N=4 dof=12 <K> z={z_k}");
        assert!(z_v.abs() < 3.0, "N=4 dof=12 Var(K) z={z_v}");
    }

    // Fail-closed validation checks:
    // 1. Reject NPT and unknown ensembles.
    for bad_label in ["npt", "NPT", "nvt", "nvt_nhc", "nvt_csvr", "langevin", ""] {
        assert!(
            MdEnsemble::parse(bad_label).is_err(),
            "expected MdEnsemble::parse({bad_label:?}) to fail closed"
        );
    }
    // 2. Reject invalid thermostat bath parameters.
    for (temp, tau) in [
        (0.0, 10.0),
        (-300.0, 10.0),
        (f64::NAN, 10.0),
        (f64::INFINITY, 10.0),
        (300.0, 0.0),
        (300.0, -5.0),
        (300.0, f64::NAN),
        (300.0, f64::INFINITY),
    ] {
        let bad = MdSettings {
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: temp,
                tau_fs: tau,
                seed: 0,
            },
            ..MdSettings::default()
        };
        assert!(
            bad.validate(4).is_err(),
            "expected validate to fail for temp={temp}, tau={tau}"
        );
    }
    // 3. Reject step_nve / run_nve called with NVT CSVR ensemble.
    let (cell, atoms, masses) = build_tetrahedron_fixture();
    let nvt_settings = MdSettings {
        dt_fs: 0.5,
        steps: 2,
        ensemble: MdEnsemble::NvtCsvr {
            temperature_k: 300.0,
            tau_fs: 10.0,
            seed: 1,
        },
        mass_overrides_amu: masses,
        ..MdSettings::default()
    };
    let mut eval = CoupledAnharmonicClusterEvaluator::free_cluster();
    assert!(
        run_nve(
            cell.clone(),
            &atoms,
            &[],
            nvt_settings.clone(),
            &mut eval,
            "reject-nve".into()
        )
        .is_err()
    );
    let mut driver = MdDriver::new(
        cell,
        &atoms,
        &[],
        nvt_settings,
        &mut eval,
        "reject-nve".into(),
    )
    .unwrap();
    assert!(driver.step_nve(&mut eval).is_err());
}

// ---------------------------------------------------------------------------
// Gate B3: 8-seed x 20,000-step canonical kinetic-energy distribution (N_f=9)
// ---------------------------------------------------------------------------

#[test]
fn gate_b3_multiseed_canonical_kinetic_energy_distribution_sokal() {
    let (cell, atoms, masses) = build_tetrahedron_fixture();
    let temp_k = 300.0;
    let tau_fs = 10.0;
    let dt_fs = 0.5;
    let burn_in = 2_000usize;
    let prod_steps = 20_000usize;
    let seeds: [u64; 8] = [1001, 2002, 3003, 4004, 5005, 6006, 7007, 8008];

    let dof = degrees_of_freedom(4, true);
    assert_eq!(dof, 9);
    let kbt = kelvin_to_ha(temp_k);
    let k_exact = 0.5 * (dof as f64) * kbt;
    let var_exact = 0.5 * (dof as f64) * kbt * kbt;

    let mut per_seed_ks: Vec<Vec<f64>> = Vec::with_capacity(seeds.len());
    let mut mean_ks = Vec::with_capacity(seeds.len());
    let mut se_corr_ks = Vec::with_capacity(seeds.len());
    let mut var_ks = Vec::with_capacity(seeds.len());
    let mut se_corr_vs = Vec::with_capacity(seeds.len());
    let mut max_tau_int_k = 0.5_f64;
    let mut global_max_pcom = 0.0_f64;

    println!();
    println!(
        "=== Gate B3: 8-seed x {prod_steps}-step NVT CSVR canonical distribution (4-atom anharmonic, N_f=9, T={temp_k} K, tau={tau_fs} fs, dt={dt_fs} fs) ==="
    );
    println!(
        "{:>6} | {:>12} | {:>10} | {:>6} | {:>6} | {:>7} | {:>12} | {:>10} | {:>6} | {:>6} | {:>9}",
        "seed",
        "<K> (Ha)",
        "SE_corr",
        "tau_K",
        "N_eff",
        "z_K",
        "Var(K) Ha^2",
        "SE_corr_V",
        "tau_V",
        "z_V",
        "max|Pcom|"
    );
    println!("{}", "-".repeat(120));

    for &seed in &seeds {
        let settings = MdSettings {
            dt_fs,
            steps: burn_in + prod_steps,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: temp_k,
                tau_fs,
                seed,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: temp_k,
                seed: seed.wrapping_mul(31).wrapping_add(7),
                remove_com_momentum: true,
            },
            remove_com_momentum: true,
            warm_start: false,
            mass_overrides_amu: masses.clone(),
        };
        let mut eval = CoupledAnharmonicClusterEvaluator::free_cluster();
        let mut driver = MdDriver::new(
            cell.clone(),
            &atoms,
            &[],
            settings,
            &mut eval,
            format!("b3-seed-{seed}"),
        )
        .unwrap();
        driver.run_steps(&mut eval, burn_in).unwrap();
        let prod = driver.run_steps(&mut eval, prod_steps).unwrap();

        let max_pcom = prod
            .iter()
            .map(|f| {
                (f.com_momentum_au[0].powi(2)
                    + f.com_momentum_au[1].powi(2)
                    + f.com_momentum_au[2].powi(2))
                .sqrt()
            })
            .fold(0.0_f64, f64::max);
        global_max_pcom = global_max_pcom.max(max_pcom);
        assert!(max_pcom < 1.0e-13, "seed {seed}: max|P_com|={max_pcom:e}");

        let ks: Vec<f64> = prod.iter().map(|f| f.kinetic_energy_ha).collect();
        let st_k = sokal_stats(&ks);
        let ys: Vec<f64> = ks.iter().map(|&k| (k - st_k.mean).powi(2)).collect();
        let st_v = sokal_stats(&ys);

        let z_k = (st_k.mean - k_exact) / st_k.se_corr;
        let z_v = (st_v.mean - var_exact) / st_v.se_corr;
        println!(
            "{:>6} | {:>12.6e} | {:>10.3e} | {:>6.1} | {:>6.0} | {:>+7.2} | {:>12.6e} | {:>10.3e} | {:>6.1} | {:>+6.2} | {:>9.2e}",
            seed,
            st_k.mean,
            st_k.se_corr,
            st_k.tau_int,
            st_k.n_eff,
            z_k,
            st_v.mean,
            st_v.se_corr,
            st_v.tau_int,
            z_v,
            max_pcom,
        );
        assert!(st_k.window > 0 && st_v.window > 0);

        max_tau_int_k = max_tau_int_k.max(st_k.tau_int);
        mean_ks.push(st_k.mean);
        se_corr_ks.push(st_k.se_corr);
        var_ks.push(st_v.mean);
        se_corr_vs.push(st_v.se_corr);
        per_seed_ks.push(ks);
    }

    let n_seeds = seeds.len() as f64;
    let pooled_k = mean_ks.iter().sum::<f64>() / n_seeds;
    let pooled_se_corr_k = se_corr_ks.iter().map(|s| s * s).sum::<f64>().sqrt() / n_seeds;
    let between_se_k =
        (mean_ks.iter().map(|&m| (m - pooled_k).powi(2)).sum::<f64>() / (n_seeds - 1.0) / n_seeds)
            .sqrt();
    let z_pooled_k_corr = (pooled_k - k_exact) / pooled_se_corr_k;
    let z_pooled_k_between = (pooled_k - k_exact) / between_se_k;

    let pooled_v = var_ks.iter().sum::<f64>() / n_seeds;
    let pooled_se_corr_v = se_corr_vs.iter().map(|s| s * s).sum::<f64>().sqrt() / n_seeds;
    let between_se_v =
        (var_ks.iter().map(|&v| (v - pooled_v).powi(2)).sum::<f64>() / (n_seeds - 1.0) / n_seeds)
            .sqrt();
    let z_pooled_v_corr = (pooled_v - var_exact) / pooled_se_corr_v;
    let z_pooled_v_between = (pooled_v - var_exact) / between_se_v;

    println!("{}", "-".repeat(120));
    println!(
        "POOLED <K>:   {:.6e} Ha vs exact {:.6e} Ha | SE_corr={:.3e} (z={:+.2}) | SE_between={:.3e} (z={:+.2})",
        pooled_k, k_exact, pooled_se_corr_k, z_pooled_k_corr, between_se_k, z_pooled_k_between
    );
    println!(
        "POOLED Var(K): {:.6e} Ha^2 vs exact {:.6e} Ha^2 | SE_corr={:.3e} (z={:+.2}) | SE_between={:.3e} (z={:+.2})",
        pooled_v, var_exact, pooled_se_corr_v, z_pooled_v_corr, between_se_v, z_pooled_v_between
    );
    println!("Global max |P_com| = {:.3e} au", global_max_pcom);

    assert!(
        z_pooled_k_corr.abs() < 3.0,
        "pooled <K> failed correlation-aware z-test: z={z_pooled_k_corr:+.2}"
    );
    assert!(
        z_pooled_k_between.abs() < 3.0,
        "pooled <K> failed between-seed z-test: z={z_pooled_k_between:+.2}"
    );
    assert!(
        z_pooled_v_corr.abs() < 3.0,
        "pooled Var(K) failed correlation-aware z-test: z={z_pooled_v_corr:+.2}"
    );
    assert!(
        z_pooled_v_between.abs() < 3.0,
        "pooled Var(K) failed between-seed z-test: z={z_pooled_v_between:+.2}"
    );

    // Thinned decorrelated empirical quantiles of `2 K / (k_B T)` vs exact chi^2(9) quantiles.
    let stride = (2.0 * max_tau_int_k).ceil().max(1.0) as usize;
    let mut thinned: Vec<f64> = Vec::new();
    for ks in &per_seed_ks {
        for &k in ks.iter().step_by(stride) {
            thinned.push(2.0 * k / kbt);
        }
    }
    thinned.sort_by(f64::total_cmp);
    let n_thin = thinned.len() as f64;
    println!(
        "Thinned decorrelated quantiles (stride={stride}, N_thinned={}):",
        thinned.len()
    );
    for &p in &[0.10, 0.25, 0.50, 0.75, 0.90] {
        let q_emp = empirical_quantile(&thinned, p);
        let q_exact = chi2_9_quantile(p);
        let pdf = chi2_9_pdf(q_exact);
        let se_q = (p * (1.0 - p) / n_thin).sqrt() / pdf;
        let z_q = (q_emp - q_exact) / se_q;
        println!(
            "  p{:02}: empirical={:.4} vs chi2(9)={:.4} (SE={:.4}, z={:+.2})",
            (p * 100.0).round() as usize,
            q_emp,
            q_exact,
            se_q,
            z_q
        );
        assert!(
            z_q.abs() < 3.5,
            "chi^2(9) quantile p={p} out of 3.5-sigma range: emp={q_emp:.4} vs exact={q_exact:.4} (z={z_q:+.2})"
        );
    }
}

// ---------------------------------------------------------------------------
// Gate B4: dt sensitivity (0.50, 0.25, 0.125 fs) -> O(dt^2) H_tilde drift & <K>
// ---------------------------------------------------------------------------

#[test]
fn gate_b4_dt_sensitivity_conserved_quantity_order_and_k_consistency() {
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let atoms = [Atom::new(
        "C",
        cell.cartesian_bohr_to_fractional([10.18, 9.86, 10.12]),
    )];
    let mut masses = BTreeMap::new();
    masses.insert("C".to_string(), 12.0);

    let temp_k = 300.0;
    let tau_fs = 10.0;
    let kbt = kelvin_to_ha(temp_k);
    let k_exact = 0.5 * 3.0 * kbt;

    // 1. O(dt^2) scaling of Bussi effective conserved quantity H_tilde = E_tot - Q_thermostat:
    //    average RMS and max |H_tilde(t) - H_tilde(0)| over 16 independent seeds at identical
    //    physical time T_phys = 400 fs across dt = 0.50, 0.25, 0.125 fs.
    let dts_fs = [0.50_f64, 0.25_f64, 0.125_f64];
    let total_time_fs = 400.0_f64;
    let n_seeds = 16usize;

    let mut mean_rms_drifts = Vec::new();
    let mut mean_max_drifts = Vec::new();
    let mut pooled_ks = Vec::new();
    let mut pooled_k_ses = Vec::new();

    println!();
    println!(
        "=== Gate B4: NVT CSVR dt sensitivity (3D anharmonic oscillator, T={temp_k} K, tau={tau_fs} fs, T_phys={total_time_fs} fs, {n_seeds} seeds) ==="
    );
    for &dt_fs in &dts_fs {
        let steps = (total_time_fs / dt_fs).round() as usize;
        let mut rms_list = Vec::with_capacity(n_seeds);
        let mut max_list = Vec::with_capacity(n_seeds);
        let mut k_means = Vec::with_capacity(n_seeds);

        for s in 0..n_seeds {
            let seed = 40_000 + (s as u64) * 137;
            let settings = MdSettings {
                dt_fs,
                steps,
                ensemble: MdEnsemble::NvtCsvr {
                    temperature_k: temp_k,
                    tau_fs,
                    seed,
                },
                initial_velocities: InitialVelocities::MaxwellBoltzmann {
                    temperature_k: temp_k,
                    seed: seed + 1,
                    remove_com_momentum: false,
                },
                remove_com_momentum: false,
                warm_start: false,
                mass_overrides_amu: masses.clone(),
            };
            let mut eval = Anharmonic3DOscillatorEvaluator::default_oscillator();
            let traj = run_trajectory(
                cell.clone(),
                &atoms,
                &[],
                settings,
                &mut eval,
                format!("b4-dt-{dt_fs}-s-{s}"),
            )
            .unwrap();
            rms_list.push(traj.summary.rms_conserved_drift_ha);
            max_list.push(traj.summary.max_abs_conserved_drift_ha);
            // Skip first 20% of steps as short burn-in when computing <K>.
            let start = steps / 5;
            let k_mean = traj.frames[start..]
                .iter()
                .map(|f| f.kinetic_energy_ha)
                .sum::<f64>()
                / ((traj.frames.len() - start) as f64);
            k_means.push(k_mean);
        }

        let mean_rms = rms_list.iter().sum::<f64>() / (n_seeds as f64);
        let mean_max = max_list.iter().sum::<f64>() / (n_seeds as f64);
        let mean_k = k_means.iter().sum::<f64>() / (n_seeds as f64);
        let se_k = (k_means.iter().map(|&m| (m - mean_k).powi(2)).sum::<f64>()
            / ((n_seeds - 1) as f64)
            / (n_seeds as f64))
            .sqrt();
        let z_k = (mean_k - k_exact) / se_k;
        println!(
            "  dt={dt_fs:.3} fs (steps={steps:>4}): mean_rms_dH={mean_rms:.4e} Ha, mean_max_dH={mean_max:.4e} Ha, <K>={mean_k:.6e} +/- {se_k:.2e} Ha (z={z_k:+.2})"
        );
        mean_rms_drifts.push(mean_rms);
        mean_max_drifts.push(mean_max);
        pooled_ks.push(mean_k);
        pooled_k_ses.push(se_k);
    }

    let rms_ratio_1 = mean_rms_drifts[0] / mean_rms_drifts[1];
    let rms_ratio_2 = mean_rms_drifts[1] / mean_rms_drifts[2];
    let max_ratio_1 = mean_max_drifts[0] / mean_max_drifts[1];
    let max_ratio_2 = mean_max_drifts[1] / mean_max_drifts[2];
    println!(
        "  H_tilde O(dt^2) halving ratios: rms=({rms_ratio_1:.3}, {rms_ratio_2:.3}), max=({max_ratio_1:.3}, {max_ratio_2:.3})"
    );
    assert!(
        (3.2..=5.0).contains(&rms_ratio_1) && (3.2..=5.0).contains(&rms_ratio_2),
        "RMS H_tilde drift did not scale as O(dt^2) (~4x per halving): ({rms_ratio_1:.3}, {rms_ratio_2:.3})"
    );
    assert!(
        (3.0..=5.2).contains(&max_ratio_1) && (3.0..=5.2).contains(&max_ratio_2),
        "Max H_tilde drift did not scale as O(dt^2) (~4x per halving): ({max_ratio_1:.3}, {max_ratio_2:.3})"
    );

    // Pairwise consistency of <K> across dt values (and with exact theory).
    for i in 0..3 {
        let z_exact = (pooled_ks[i] - k_exact) / pooled_k_ses[i];
        assert!(
            z_exact.abs() < 3.0,
            "dt={} fs <K> deviates from canonical theory: z={z_exact:+.2}",
            dts_fs[i]
        );
    }
    for (i, j) in [(0, 1), (1, 2), (0, 2)] {
        let diff = (pooled_ks[i] - pooled_ks[j]).abs();
        let se_diff = (pooled_k_ses[i].powi(2) + pooled_k_ses[j].powi(2)).sqrt();
        let z_diff = diff / se_diff;
        assert!(
            z_diff < 3.0,
            "<K> inconsistent between dt={} and dt={} fs: z={z_diff:.2}",
            dts_fs[i],
            dts_fs[j]
        );
    }
}

// ---------------------------------------------------------------------------
// Supplement 1: Force-free Bussi Appendix A one-step conditional moments
// ---------------------------------------------------------------------------

#[test]
fn supplement_bussi_appendix_a_one_step_conditional_moments() {
    // Exact analytical Bussi-Donadio-Parrinello (2007, Appendix A) conditional moments
    // at g = 3, c = 1/4, K = 2, k_B T = 2:
    //   E[K' | K]   = c * K + (1 - c) * (g / 2) * k_B T = 0.25 * 2 + 0.75 * 1.5 * 2 = 2.75
    //   Var[K' | K] = 2 * s^2 * g + 4 * c * K * s  (with s = (1 - c) * k_B T / 2 = 0.75)
    //               = 2 * (9/16) * 3 + 4 * 0.25 * 2 * 0.75 = 3.375 + 1.5 = 4.875
    let g = 3usize;
    let c = 0.25_f64;
    let k_init = 2.0_f64;
    let k_b_t = 2.0_f64;
    let exact_mean = 2.75_f64;
    let exact_var = 4.875_f64;

    let n = 200_000usize;
    let mut rng_state = 0x2026_1209_cafe_babe_u64;
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let (alpha, k_new) =
            csvr_sample_one_step_kinetic_energy(k_init, g, c, k_b_t, &mut rng_state).unwrap();
        assert!(alpha.is_finite() && k_new.is_finite() && k_new >= 0.0);
        assert!(
            (k_new - alpha * alpha * k_init).abs() <= 1.0e-13 * k_new.max(1.0),
            "k_new={k_new} inconsistent with alpha^2 * K"
        );
        samples.push(k_new);
    }

    let nf = n as f64;
    let mean = samples.iter().sum::<f64>() / nf;
    let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let m4 = samples.iter().map(|&x| (x - mean).powi(4)).sum::<f64>() / nf;

    let se_mean = (var / nf).sqrt();
    let se_var = ((m4 - var * var) / nf).sqrt();
    let z_mean = (mean - exact_mean) / se_mean;
    let z_var = (var - exact_var) / se_var;

    println!();
    println!(
        "=== Supplement 1: Force-free Bussi Appendix A one-step conditional moments (g={g}, c={c}, K={k_init}, k_B T={k_b_t}, N={n}) ==="
    );
    println!(
        "  E[K'|K]:   empirical={mean:.6} vs exact={exact_mean:.6} (SE={se_mean:.6}, z={z_mean:+.2})"
    );
    println!(
        "  Var[K'|K]: empirical={var:.6} vs exact={exact_var:.6} (SE={se_var:.6}, z={z_var:+.2})"
    );

    assert!(
        z_mean.abs() < 3.0,
        "one-step conditional mean out of 3-sigma: empirical={mean:.6} vs exact={exact_mean:.6} (z={z_mean:+.2})"
    );
    assert!(
        z_var.abs() < 3.0,
        "one-step conditional variance out of 3-sigma: empirical={var:.6} vs exact={exact_var:.6} (z={z_var:+.2})"
    );
}

// ---------------------------------------------------------------------------
// Supplement 2: Autocorrelation-aware harmonic configurational check Var(x) = k_B T / k
// ---------------------------------------------------------------------------

/// Pure 3D anisotropic harmonic oscillator `V(r) = sum_a 0.5 * k_a * (r_a - center_a)^2`
/// (incommensurate spring constants break orbital-plane symmetry so all 3 axes ergodically
/// exchange energy through the shared CSVR rescaling factor).
struct AnisotropicHarmonicEvaluator {
    center_bohr: [f64; 3],
    k_ha_bohr2: [f64; 3],
}

impl ForceEvaluator for AnisotropicHarmonicEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        let center_frac = cell.cartesian_bohr_to_fractional(self.center_bohr);
        let mut energy = 0.0;
        let mut forces = Vec::with_capacity(atoms.len());
        for atom in atoms {
            let df = std::array::from_fn(|a| {
                let d = atom.fractional_position[a] - center_frac[a];
                d - d.round()
            });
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
        })
    }
}

#[test]
fn supplement_harmonic_configurational_variance_sokal() {
    let cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let center = [10.0, 10.0, 10.0];
    let k = [0.040_f64, 0.055_f64, 0.075_f64];
    let atoms = [Atom::new(
        "C",
        cell.cartesian_bohr_to_fractional([10.10, 9.92, 10.07]),
    )];
    let mut masses = BTreeMap::new();
    masses.insert("C".to_string(), 12.0);

    let temp_k = 300.0;
    let tau_fs = 10.0;
    let dt_fs = 0.5;
    let burn_in = 2_000usize;
    let prod_steps = 20_000usize;
    let seeds: [u64; 8] = [5101, 5202, 5303, 5404, 5505, 5606, 5707, 5808];

    let kbt = kelvin_to_ha(temp_k);
    let exact_var_x = [kbt / k[0], kbt / k[1], kbt / k[2]];
    let exact_v_axis = 0.5 * kbt;

    let mut seed_mean_x: [Vec<f64>; 3] = Default::default();
    let mut seed_var_x: [Vec<f64>; 3] = Default::default();
    let mut seed_se_var_x: [Vec<f64>; 3] = Default::default();
    let mut seed_v_total: Vec<f64> = Vec::with_capacity(seeds.len());
    let mut seed_se_v_total: Vec<f64> = Vec::with_capacity(seeds.len());

    println!();
    println!(
        "=== Supplement 2: Harmonic configurational check Var(x_a) = k_B T / k_a (8 seeds x {prod_steps} steps, T={temp_k} K, tau={tau_fs} fs, dt={dt_fs} fs) ==="
    );
    println!(
        "{:>6} | {:>10} {:>10} {:>6} {:>6} | {:>10} {:>10} {:>6} {:>6} | {:>10} {:>10} {:>6} {:>6}",
        "seed",
        "Var(x)",
        "<Vx>",
        "tau_x2",
        "Neff_x",
        "Var(y)",
        "<Vy>",
        "tau_y2",
        "Neff_y",
        "Var(z)",
        "<Vz>",
        "tau_z2",
        "Neff_z"
    );
    println!("{}", "-".repeat(134));

    for &seed in &seeds {
        let settings = MdSettings {
            dt_fs,
            steps: burn_in + prod_steps,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: temp_k,
                tau_fs,
                seed,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: temp_k,
                seed: seed.wrapping_mul(17).wrapping_add(3),
                remove_com_momentum: false,
            },
            remove_com_momentum: false,
            warm_start: false,
            mass_overrides_amu: masses.clone(),
        };
        let mut eval = AnisotropicHarmonicEvaluator {
            center_bohr: center,
            k_ha_bohr2: k,
        };
        let mut driver = MdDriver::new(
            cell.clone(),
            &atoms,
            &[],
            settings,
            &mut eval,
            format!("harm-cfg-{seed}"),
        )
        .unwrap();
        driver.run_steps(&mut eval, burn_in).unwrap();
        let prod = driver.run_steps(&mut eval, prod_steps).unwrap();

        let mut xs: [Vec<f64>; 3] = [
            Vec::with_capacity(prod_steps),
            Vec::with_capacity(prod_steps),
            Vec::with_capacity(prod_steps),
        ];
        let mut vs = Vec::with_capacity(prod_steps);
        for f in &prod {
            let r = f.unwrapped_positions_bohr[0];
            for a in 0..3 {
                xs[a].push(r[a] - center[a]);
            }
            vs.push(f.potential_energy_ha);
        }

        let mut axis_stats = Vec::with_capacity(3);
        for a in 0..3 {
            let mean_x = xs[a].iter().sum::<f64>() / (prod_steps as f64);
            let x2: Vec<f64> = xs[a].iter().map(|&x| x * x).collect();
            let st_x2 = sokal_stats(&x2);
            let var_x = xs[a].iter().map(|&x| (x - mean_x).powi(2)).sum::<f64>()
                / ((prod_steps - 1) as f64);
            seed_mean_x[a].push(mean_x);
            seed_var_x[a].push(var_x);
            seed_se_var_x[a].push(st_x2.se_corr);
            axis_stats.push((var_x, 0.5 * k[a] * st_x2.mean, st_x2.tau_int, st_x2.n_eff));
        }
        let st_v = sokal_stats(&vs);
        seed_v_total.push(st_v.mean);
        seed_se_v_total.push(st_v.se_corr);

        println!(
            "{:>6} | {:>10.4e} {:>10.4e} {:>6.1} {:>6.0} | {:>10.4e} {:>10.4e} {:>6.1} {:>6.0} | {:>10.4e} {:>10.4e} {:>6.1} {:>6.0}",
            seed,
            axis_stats[0].0,
            axis_stats[0].1,
            axis_stats[0].2,
            axis_stats[0].3,
            axis_stats[1].0,
            axis_stats[1].1,
            axis_stats[1].2,
            axis_stats[1].3,
            axis_stats[2].0,
            axis_stats[2].1,
            axis_stats[2].2,
            axis_stats[2].3,
        );
    }

    let n_seeds = seeds.len() as f64;
    println!("{}", "-".repeat(134));
    for (a, label) in [(0, "x"), (1, "y"), (2, "z")] {
        let pooled_mean_x = seed_mean_x[a].iter().sum::<f64>() / n_seeds;
        let pooled_var_x = seed_var_x[a].iter().sum::<f64>() / n_seeds;
        let pooled_se_corr = seed_se_var_x[a].iter().map(|s| s * s).sum::<f64>().sqrt() / n_seeds;
        let between_se = (seed_var_x[a]
            .iter()
            .map(|&v| (v - pooled_var_x).powi(2))
            .sum::<f64>()
            / (n_seeds - 1.0)
            / n_seeds)
            .sqrt();
        let pooled_v_axis = 0.5 * k[a] * pooled_var_x;
        let z_corr = (pooled_var_x - exact_var_x[a]) / pooled_se_corr;
        let z_between = (pooled_var_x - exact_var_x[a]) / between_se;
        println!(
            "POOLED axis {label} (k={:.3}): <{label}>={:+.3e} Bohr, Var({label})={:.6e} vs kBT/k={:.6e} (SE_corr={:.2e} z={:+.2}, SE_between={:.2e} z={:+.2}), <V_{label}>={:.6e} vs 0.5*kBT={:.6e}",
            k[a],
            pooled_mean_x,
            pooled_var_x,
            exact_var_x[a],
            pooled_se_corr,
            z_corr,
            between_se,
            z_between,
            pooled_v_axis,
            exact_v_axis,
        );
        assert!(
            pooled_mean_x.abs() < 5.0e-3,
            "axis {label}: <{label}>={pooled_mean_x:+.3e} not centered near 0"
        );
        assert!(
            z_corr.abs() < 3.0,
            "axis {label}: Var({label}) correlation-aware z={z_corr:+.2}"
        );
        assert!(
            z_between.abs() < 3.0,
            "axis {label}: Var({label}) between-seed z={z_between:+.2}"
        );
    }

    let pooled_v = seed_v_total.iter().sum::<f64>() / n_seeds;
    let pooled_se_v_corr = seed_se_v_total.iter().map(|s| s * s).sum::<f64>().sqrt() / n_seeds;
    let exact_v_total = 1.5 * kbt;
    let z_v_total = (pooled_v - exact_v_total) / pooled_se_v_corr;
    println!(
        "POOLED <V_total>: {:.6e} Ha vs exact 1.5*kBT={:.6e} Ha (SE_corr={:.2e}, z={:+.2})",
        pooled_v, exact_v_total, pooled_se_v_corr, z_v_total
    );
    assert!(
        z_v_total.abs() < 3.0,
        "pooled <V_total> out of 3-sigma: z={z_v_total:+.2}"
    );
}

struct CountingHarmonicEvaluator {
    center_bohr: [f64; 3],
    k_ha_bohr2: f64,
    calls: usize,
}

impl ForceEvaluator for CountingHarmonicEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        _seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        self.calls += 1;
        let center_frac = cell.cartesian_bohr_to_fractional(self.center_bohr);
        let mut energy = 0.0;
        let mut forces = Vec::with_capacity(atoms.len());
        for atom in atoms {
            let df = std::array::from_fn(|a| {
                let d = atom.fractional_position[a] - center_frac[a];
                d - d.round()
            });
            let dr = cell.fractional_to_cartesian_bohr(df);
            energy += 0.5 * self.k_ha_bohr2 * (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
            forces.push([
                -self.k_ha_bohr2 * dr[0],
                -self.k_ha_bohr2 * dr[1],
                -self.k_ha_bohr2 * dr[2],
            ]);
        }
        Ok(IonicEvaluation {
            potential_energy_ha: energy,
            forces_ha_bohr: forces,
            scf_iterations: 0,
            verified: true,
            verification_coulomb_error_ha: None,
            density_residual: 0.0,
            seed: None,
        })
    }
}

#[test]
fn gate_b6_rng_domain_separation_no_reseed_on_resume_and_weak_coupling_boundary() {
    let (cell, atoms, masses) = build_tetrahedron_fixture();

    // 1. Domain separation for both default (0, 0) and explicit identical (42, 42) seeds,
    //    plus exact split/resume without reseeding the persisted thermostat_rng_state.
    for equal_seed in [0u64, 42u64] {
        let settings = MdSettings {
            dt_fs: 0.5,
            steps: 10,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: 300.0,
                tau_fs: 10.0,
                seed: equal_seed,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: 300.0,
                seed: equal_seed,
                remove_com_momentum: true,
            },
            remove_com_momentum: true,
            warm_start: false,
            mass_overrides_amu: masses.clone(),
        };

        let mut eval_full = CoupledAnharmonicClusterEvaluator::free_cluster();
        let mut full_driver = MdDriver::new(
            cell.clone(),
            &atoms,
            &[],
            settings.clone(),
            &mut eval_full,
            format!("domain-sep-{equal_seed}"),
        )
        .unwrap();
        let initial_thr_rng = full_driver
            .state()
            .thermostat_rng_state
            .expect("NVT CSVR must initialize thermostat_rng_state");
        let step0_velocities = full_driver.state().velocities_bohr_per_au.clone();
        assert_ne!(
            initial_thr_rng, equal_seed,
            "seed={equal_seed}: initial thermostat_rng_state must be domain-derived, not raw user seed"
        );
        let full_frames = full_driver.run_steps(&mut eval_full, 10).unwrap();

        // Split at step 4 -> serialize MdRestart JSON -> restore via MdDriver::from_restart
        // and prove persisted thermostat_rng_state is restored verbatim (NEVER reseeded).
        let mut eval_p1 = CoupledAnharmonicClusterEvaluator::free_cluster();
        let mut split_driver = MdDriver::new(
            cell.clone(),
            &atoms,
            &[],
            settings.clone(),
            &mut eval_p1,
            format!("domain-sep-{equal_seed}"),
        )
        .unwrap();
        split_driver.run_steps(&mut eval_p1, 4).unwrap();
        let step4_rng = split_driver.state().thermostat_rng_state.unwrap();
        assert_ne!(step4_rng, initial_thr_rng);
        let snap_json = split_driver.restart_snapshot().to_json().unwrap();
        let parsed = MdRestart::from_json(&snap_json).unwrap();
        let mut resumed_driver = MdDriver::from_restart(
            cell.clone(),
            &atoms,
            settings.clone(),
            &format!("domain-sep-{equal_seed}"),
            parsed,
        )
        .unwrap();
        assert_eq!(
            resumed_driver.state().thermostat_rng_state,
            Some(step4_rng),
            "seed={equal_seed}: from_restart must restore persisted thermostat_rng_state verbatim without reseeding"
        );
        let mut eval_p2 = CoupledAnharmonicClusterEvaluator::free_cluster();
        let resumed_frames = resumed_driver.run_steps(&mut eval_p2, 6).unwrap();
        assert_state_bit_identical(full_driver.state(), resumed_driver.state());
        assert_eq!(
            resumed_frames.last().unwrap().total_energy_ha.to_bits(),
            full_frames.last().unwrap().total_energy_ha.to_bits()
        );

        // Decoupling check: changing ONLY thermostat_seed preserves identical step-0 MB velocities
        // while producing a distinct step-1 thermostat kick.
        let mut alt_settings = settings.clone();
        alt_settings.ensemble = MdEnsemble::NvtCsvr {
            temperature_k: 300.0,
            tau_fs: 10.0,
            seed: equal_seed.wrapping_add(1),
        };
        let mut eval_alt = CoupledAnharmonicClusterEvaluator::free_cluster();
        let mut alt_driver = MdDriver::new(
            cell.clone(),
            &atoms,
            &[],
            alt_settings,
            &mut eval_alt,
            format!("domain-sep-alt-{equal_seed}"),
        )
        .unwrap();
        assert_eq!(
            alt_driver.state().velocities_bohr_per_au,
            step0_velocities,
            "seed={equal_seed}: changing thermostat_seed must not alter MB initial velocities"
        );
        let alt_step1 = alt_driver.step(&mut eval_alt).unwrap();
        assert_ne!(
            alt_step1.thermostat_heat_ha.to_bits(),
            full_frames[0].thermostat_heat_ha.to_bits(),
            "seed={equal_seed}: distinct thermostat_seed must diverge on step 1"
        );
    }

    // 2. Very weak coupling exp(-dt / (2 * tau)) rounding boundary:
    //    - Just below the f64 rounding threshold (`c < 1.0`): accepts & runs cleanly with finite state.
    //    - At / above the threshold (`c == 1.0` in f64): fails closed in MdDriver::new BEFORE any
    //      force evaluation (`eval.calls == 0`).
    let single_cell =
        Cell::from_user_rows_bohr([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
    let single_atom = [Atom::new("H", [0.51, 0.50, 0.50])];
    let ok_weak = MdSettings {
        dt_fs: 1.0,
        steps: 5,
        ensemble: MdEnsemble::NvtCsvr {
            temperature_k: 300.0,
            tau_fs: 4.0e15, // ratio = -0.5 / 4e15 = -1.25e-16 < -2^-53 => c < 1.0 across libm
            seed: 7,
        },
        initial_velocities: InitialVelocities::MaxwellBoltzmann {
            temperature_k: 300.0,
            seed: 7,
            remove_com_momentum: false,
        },
        remove_com_momentum: false,
        warm_start: false,
        mass_overrides_amu: BTreeMap::new(),
    };
    let mut ok_eval = CountingHarmonicEvaluator {
        center_bohr: [10.0, 10.0, 10.0],
        k_ha_bohr2: 0.05,
        calls: 0,
    };
    let mut ok_driver = MdDriver::new(
        single_cell.clone(),
        &single_atom,
        &[],
        ok_weak,
        &mut ok_eval,
        "weak-coupling-ok".to_string(),
    )
    .unwrap();
    let ok_frames = ok_driver.run_steps(&mut ok_eval, 5).unwrap();
    assert_eq!(ok_eval.calls, 6);
    for f in &ok_frames {
        assert!(f.total_energy_ha.is_finite());
        assert!(f.thermostat_heat_ha.is_finite());
        assert!(f.conserved_quantity_ha.is_finite());
    }

    for bad_tau in [1.0e16, 1.0e18, 1.0e308] {
        let bad_weak = MdSettings {
            dt_fs: 1.0,
            steps: 5,
            ensemble: MdEnsemble::NvtCsvr {
                temperature_k: 300.0,
                tau_fs: bad_tau,
                seed: 7,
            },
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: 300.0,
                seed: 7,
                remove_com_momentum: false,
            },
            remove_com_momentum: false,
            warm_start: false,
            mass_overrides_amu: BTreeMap::new(),
        };
        let mut bad_eval = CountingHarmonicEvaluator {
            center_bohr: [10.0, 10.0, 10.0],
            k_ha_bohr2: 0.05,
            calls: 0,
        };
        let err = MdDriver::new(
            single_cell.clone(),
            &single_atom,
            &[],
            bad_weak,
            &mut bad_eval,
            format!("weak-coupling-bad-{bad_tau:e}"),
        )
        .err()
        .expect("expected weak-coupling boundary rejection");
        assert_eq!(
            bad_eval.calls, 0,
            "tau={bad_tau:e}: weak-coupling boundary must fail BEFORE any force evaluation"
        );
        match err {
            ScfError::InvalidInput(msg) => assert!(
                msg.contains("rounds to 1.0") || msg.contains("tau_au"),
                "tau={bad_tau:e}: unexpected error: {msg}"
            ),
            other => panic!("tau={bad_tau:e}: expected InvalidInput, got {other:?}"),
        }
    }
}
