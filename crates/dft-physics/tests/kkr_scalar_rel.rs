//! Clean-room analytic, asymptotic, and fail-closed tests for Workstream W2-1
//! (`dft_physics::kkr::scalar_rel`, Koelling-Harmon scalar-relativistic valence
//! scattering, Issue #221).
//!
//! Uses ONLY analytic benchmarks and synthetic screened-Coulomb / square-well
//! fixtures. Zero real alloy runs or external code dependencies.

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{ComplexEnergy, KkrError, SingleSiteScatterer, TauIntegrator};
use dft_physics::kkr::cpa::{CpaConfig, ScattererComponent, solve_cpa_from_scatterers};
use dft_physics::kkr::scalar_rel::{
    C_LIGHT_AU, ScalarRelativisticScatterer, ValenceRelativityMode,
};
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};
use num_complex::Complex64;

fn log_radial_mesh(r_min: f64, r_max: f64, n: usize) -> Vec<f64> {
    let ratio = (r_max / r_min).powf(1.0 / ((n - 1) as f64));
    (0..n)
        .map(|i| {
            if i + 1 == n {
                r_max
            } else {
                r_min * ratio.powi(i as i32)
            }
        })
        .collect()
}

fn screened_coulomb_potential(
    z_atom: f64,
    lambda: f64,
    r_mt: f64,
    n_grid: usize,
    lmax: usize,
) -> SphericalMuffinTinPotential {
    let r_bohr = log_radial_mesh(1e-5, r_mt, n_grid);
    let v_edge = -(z_atom / r_mt) * (-lambda * r_mt).exp();
    let v_ha: Vec<f64> = r_bohr
        .iter()
        .map(|&r| -(z_atom / r) * (-lambda * r).exp() - v_edge)
        .collect();
    SphericalMuffinTinPotential::new(r_bohr, v_ha, lmax).expect("valid screened Coulomb")
}

#[test]
fn non_relativistic_mode_matches_existing_spherical_muffin_tin_exactly() {
    let lmax = 3usize;
    let z = ComplexEnergy::retarded_ha(0.35, 0.01).expect("complex energy");

    // 1. Bounded spherical square well on uniform grid starting at r = 0.
    let well = SphericalMuffinTinPotential::square_well(2.2, 0.45, 81, lmax).expect("well");
    let sr_well =
        ScalarRelativisticScatterer::new(&well, 0.0, ValenceRelativityMode::NonRelativistic)
            .expect("NR well scatterer");
    let nr_t = well.t_l_channels(z).expect("NR t_l");
    let nr_alpha = well.jost_alpha_channels(z).expect("NR alpha");
    let sr_t = sr_well.t_l_channels(z).expect("SR-NR t_l");
    let sr_alpha = sr_well.jost_alpha_channels(z).expect("SR-NR alpha");
    for l in 0..=lmax {
        assert!(
            (nr_t[l] - sr_t[l]).norm() < 1e-12,
            "well l={l}: t_l mismatch {:.3e}",
            (nr_t[l] - sr_t[l]).norm()
        );
        assert!(
            (nr_alpha[l] - sr_alpha[l]).norm() < 1e-12,
            "well l={l}: alpha_l mismatch {:.3e}",
            (nr_alpha[l] - sr_alpha[l]).norm()
        );
    }

    // 2. Heavy-Z screened Coulomb on logarithmic mesh.
    let coul = screened_coulomb_potential(28.0, 2.2, 2.5, 121, lmax);
    let sr_coul =
        ScalarRelativisticScatterer::new(&coul, 28.0, ValenceRelativityMode::NonRelativistic)
            .expect("NR Coulomb scatterer");
    let nr_tc = coul.t_l_channels(z).expect("NR Coulomb t_l");
    let sr_tc = sr_coul.t_l_channels(z).expect("SR-NR Coulomb t_l");
    for l in 0..=lmax {
        assert!(
            (nr_tc[l] - sr_tc[l]).norm() < 1e-12,
            "Coulomb l={l}: t_l mismatch {:.3e}",
            (nr_tc[l] - sr_tc[l]).norm()
        );
    }
}

#[test]
fn c_to_infinity_scaling_converges_as_one_over_c_squared() {
    let lmax = 2usize;
    let z = ComplexEnergy::retarded_ha(0.35, 0.01).expect("complex energy");

    // 1. Bounded square well + low-Z (Z=1) screened Coulomb: verify O(1/c^2) scaling across
    //    (c, 10c, 100c, 1000c) and < 1e-10 agreement with non-relativistic solver at 1000 c.
    let well = SphericalMuffinTinPotential::square_well(2.0, 0.5, 81, lmax).expect("well");
    let nr_well =
        ScalarRelativisticScatterer::new(&well, 0.0, ValenceRelativityMode::NonRelativistic)
            .expect("NR well");
    let mults = [1.0_f64, 10.0, 100.0, 1000.0];

    for l in 0..=lmax {
        let nr_ch = nr_well.solve_channel(l, z).expect("NR channel");
        let mut t_errs = Vec::with_capacity(mults.len());
        let mut d_errs = Vec::with_capacity(mults.len());
        for &m in &mults {
            let mode = ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: m * C_LIGHT_AU,
            };
            let sc = ScalarRelativisticScatterer::new(&well, 0.0, mode).expect("SR well");
            let ch = sc.solve_channel(l, z).expect("SR well channel");
            t_errs.push((ch.t_l - nr_ch.t_l).norm());
            d_errs.push((ch.phase_shift - nr_ch.phase_shift).norm());
        }
        for i in 0..3 {
            let r_t = t_errs[i] / t_errs[i + 1];
            let r_d = d_errs[i] / d_errs[i + 1];
            assert!(
                (90.0..=110.0).contains(&r_t) && (90.0..=110.0).contains(&r_d),
                "well l={l} step {i}: expected ~100x O(1/c^2) reduction, got r_t={r_t:.2}, r_d={r_d:.2} (t_errs={t_errs:?})"
            );
        }
        assert!(
            t_errs[3] < 1e-10 && d_errs[3] < 1e-10,
            "well l={l} at 1000c: expected < 1e-10, got dt={:.3e}, dd={:.3e}",
            t_errs[3],
            d_errs[3]
        );
    }

    // 2. Z = 1 screened Coulomb: exact O(1/c^2) scaling and < 1e-10 at 1000 c.
    let low_z = screened_coulomb_potential(1.0, 1.5, 2.2, 101, lmax);
    let nr_low =
        ScalarRelativisticScatterer::new(&low_z, 1.0, ValenceRelativityMode::NonRelativistic)
            .expect("NR Z=1");
    for l in 0..=lmax {
        let nr_ch = nr_low.solve_channel(l, z).expect("NR Z=1 ch");
        let mut t_errs = Vec::with_capacity(mults.len());
        for &m in &mults {
            let mode = ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: m * C_LIGHT_AU,
            };
            let sc = ScalarRelativisticScatterer::new(&low_z, 1.0, mode).expect("SR Z=1");
            let ch = sc.solve_channel(l, z).expect("SR Z=1 ch");
            t_errs.push((ch.t_l - nr_ch.t_l).norm());
        }
        for i in 0..3 {
            let ratio = t_errs[i] / t_errs[i + 1];
            assert!(
                (90.0..=110.0).contains(&ratio),
                "Z=1 l={l} step {i}: expected ~100x O(1/c^2) reduction, got {ratio:.2} ({t_errs:?})"
            );
        }
        assert!(
            t_errs[3] < 1e-10,
            "Z=1 l={l} at 1000c: expected < 1e-10, got {:.3e}",
            t_errs[3]
        );
    }

    // 3. Heavy-Z (Z = 28) nuclear Coulomb well: exact O(1/c^2) scaling across c, 10c, 100c, 1000c.
    let heavy_z = screened_coulomb_potential(28.0, 2.0, 2.4, 121, lmax);
    let nr_heavy =
        ScalarRelativisticScatterer::new(&heavy_z, 28.0, ValenceRelativityMode::NonRelativistic)
            .expect("NR Z=28");
    for l in 0..=lmax {
        let nr_ch = nr_heavy.solve_channel(l, z).expect("NR Z=28 ch");
        let mut t_errs = Vec::with_capacity(mults.len());
        let mut d_errs = Vec::with_capacity(mults.len());
        for &m in &mults {
            let mode = ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: m * C_LIGHT_AU,
            };
            let sc = ScalarRelativisticScatterer::new(&heavy_z, 28.0, mode).expect("SR Z=28");
            let ch = sc.solve_channel(l, z).expect("SR Z=28 ch");
            t_errs.push((ch.t_l - nr_ch.t_l).norm());
            d_errs.push((ch.phase_shift - nr_ch.phase_shift).norm());
        }
        for i in 0..3 {
            let r_t = t_errs[i] / t_errs[i + 1];
            let r_d = d_errs[i] / d_errs[i + 1];
            assert!(
                (95.0..=105.0).contains(&r_t) && (95.0..=105.0).contains(&r_d),
                "Z=28 l={l} step {i}: expected ~100x O(1/c^2) scaling, got r_t={r_t:.2}, r_d={r_d:.2} (t_errs={t_errs:?})"
            );
        }
    }
}

#[test]
fn free_electron_zero_potential_and_wronskian_and_lommel_invariants() {
    let lmax = 3usize;
    let r_mt = 2.1_f64;
    let z = ComplexEnergy::retarded_ha(0.6, 0.02).expect("z");

    // Check both uniform grid starting at r = 0 and log grid starting at r = 1e-5,
    // using an exaggerated c = 15.0 to stress relativistic mass/dispersion terms strongly!
    let mode_strong_rel = ValenceRelativityMode::ScalarRelativistic {
        speed_of_light_au: 15.0,
    };

    let empty_unif = SphericalMuffinTinPotential::empty(r_mt, 81, lmax).expect("empty uniform");
    let r_log = log_radial_mesh(1e-5, r_mt, 101);
    let empty_log =
        SphericalMuffinTinPotential::new(r_log, vec![0.0; 101], lmax).expect("empty log");

    for (name, pot) in [("uniform", &empty_unif), ("logarithmic", &empty_log)] {
        let sc = ScalarRelativisticScatterer::new(pot, 0.0, mode_strong_rel).expect("SR empty");
        for l in 0..=lmax {
            let prof = sc
                .solve_channel_with_profile(l, z)
                .expect("SR empty profile");
            assert!(
                prof.channel.t_l.norm() < 1e-12,
                "{name} l={l}: expected |t_l| < 1e-12, got {:.3e}",
                prof.channel.t_l.norm()
            );
            assert!(
                (prof.channel.jost_alpha - Complex64::new(1.0, 0.0)).norm() < 1e-12,
                "{name} l={l}: expected alpha_l == 1, got {:?}",
                prof.channel.jost_alpha
            );
            assert!(
                prof.channel.phase_shift.norm() < 1e-12,
                "{name} l={l}: expected delta_l == 0, got {:?}",
                prof.channel.phase_shift
            );

            // Symplectic Wronskian invariance across every single mesh node.
            let w_ref = prof.expected_wronskian;
            let mut max_w_rel = 0.0_f64;
            for &w in &prof.wronskian {
                let rel = (w - w_ref).norm() / w_ref.norm();
                max_w_rel = max_w_rel.max(rel);
            }
            assert!(
                max_w_rel < 1e-11,
                "{name} l={l}: Wronskian max rel err = {max_w_rel:.3e}"
            );
        }
    }

    // Exact Koelling-Harmon Lommel identity check at strong relativity c = 15.0:
    // int_0^{r_mt} r^2 [g^2 + f^2/c^2 + l(l+1)/(4 c^2 M^2 r^2) g^2] dr == [Q dP/dz - P dQ/dz]_{r_mt}.
    let sc_lommel =
        ScalarRelativisticScatterer::new(&empty_unif, 0.0, mode_strong_rel).expect("SR lommel");
    let dz = 1e-5_f64;
    let z_p = ComplexEnergy::retarded_ha(z.z_ha.re + dz, z.z_ha.im).expect("z+");
    let z_m = ComplexEnergy::retarded_ha(z.z_ha.re - dz, z.z_ha.im).expect("z-");
    for l in 0..=2 {
        let p0 = sc_lommel.solve_channel_with_profile(l, z).expect("p0");
        let pp = sc_lommel.solve_channel_with_profile(l, z_p).expect("pp");
        let pm = sc_lommel.solve_channel_with_profile(l, z_m).expect("pm");
        let last = empty_unif.r_bohr().len() - 1;
        let p_mt = Complex64::new(r_mt, 0.0) * p0.regular_g[last];
        let q_mt = Complex64::new(r_mt, 0.0) * p0.regular_f[last];
        let dp_dz =
            Complex64::new(r_mt, 0.0) * (pp.regular_g[last] - pm.regular_g[last]) / (2.0 * dz);
        let dq_dz =
            Complex64::new(r_mt, 0.0) * (pp.regular_f[last] - pm.regular_f[last]) / (2.0 * dz);
        let lommel_rhs = q_mt * dp_dz - p_mt * dq_dz;
        let rel_err = (p0.regular_integral - lommel_rhs).norm() / lommel_rhs.norm();
        assert!(
            rel_err < 1e-4,
            "Lommel relativistic norm mismatch at l={l}: int={:?}, rhs={:?}, rel={rel_err:.3e}",
            p0.regular_integral,
            lommel_rhs
        );
    }
}

#[test]
fn real_axis_optical_theorem_heavy_z_s_contraction_and_cpa_compatibility() {
    let lmax = 2usize;
    let z_real = ComplexEnergy::retarded_ha(0.40, 1e-10).expect("near real axis");
    let sr_mode = ValenceRelativityMode::scalar_relativistic_codata();

    let mut delta0_shifts = Vec::new();
    for &z_atom in &[28.0_f64, 79.0_f64] {
        let pot = screened_coulomb_potential(z_atom, 2.5, 2.4, 141, lmax);
        let sr = ScalarRelativisticScatterer::new(&pot, z_atom, sr_mode).expect("SR heavy");
        let nr =
            ScalarRelativisticScatterer::new(&pot, z_atom, ValenceRelativityMode::NonRelativistic)
                .expect("NR heavy");

        for l in 0..=lmax {
            let prof = sr
                .solve_channel_with_profile(l, z_real)
                .expect("SR heavy profile");
            let ch = prof.channel;

            // Real-axis optical theorem: Im(t_l) = -2 kappa_rel |t_l|^2.
            let optical_lhs = ch.t_l.im;
            let optical_rhs = -2.0 * ch.kappa_rel_bohr_inv.re * ch.t_l.norm_sqr();
            let optical_err = (optical_lhs - optical_rhs).abs();
            assert!(
                optical_err < 1e-8,
                "Z={z_atom} l={l}: optical theorem err={optical_err:.3e} (lhs={optical_lhs:.6e}, rhs={optical_rhs:.6e})"
            );

            // Check cot(delta_l) = -1 / (2 kappa_rel t_l) + i.
            if ch.t_l.norm() > 1e-10 {
                let cot_from_delta = ch.phase_shift.cos() / ch.phase_shift.sin();
                let cot_from_t = -Complex64::new(1.0, 0.0) / (2.0 * ch.kappa_rel_bohr_inv * ch.t_l)
                    + Complex64::new(0.0, 1.0);
                let cot_rel = (cot_from_delta - cot_from_t).norm() / cot_from_t.norm().max(1.0);
                assert!(
                    cot_rel < 1e-10,
                    "Z={z_atom} l={l}: cot(delta_l) identity mismatch {cot_rel:.3e}"
                );
            }

            // Symplectic Wronskian invariance across the inner/outer r_switch crossover!
            let w_ref = prof.expected_wronskian;
            let max_w_rel = prof
                .wronskian
                .iter()
                .map(|&w| (w - w_ref).norm() / w_ref.norm())
                .fold(0.0_f64, f64::max);
            assert!(
                max_w_rel < 1e-10,
                "Z={z_atom} l={l}: Wronskian invariance failed across r_switch: {max_w_rel:.3e}"
            );
        }

        // Physical relativistic s-channel contraction: delta_0^SR > delta_0^NR (measured via
        // branch-free arg(S_SR / S_NR) / 2 so modulo-pi wraps never obscure the sign).
        let ch_sr0 = sr.solve_channel(0, z_real).expect("SR l=0");
        let ch_nr0 = nr.solve_channel(0, z_real).expect("NR l=0");
        let s_sr0 = Complex64::new(1.0, 0.0)
            - Complex64::new(0.0, 4.0) * ch_sr0.kappa_rel_bohr_inv * ch_sr0.t_l;
        let s_nr0 = Complex64::new(1.0, 0.0)
            - Complex64::new(0.0, 4.0) * ch_nr0.kappa_rel_bohr_inv * ch_nr0.t_l;
        let delta_shift = 0.5 * (s_sr0 / s_nr0).arg();
        assert!(
            delta_shift > 1e-3,
            "Z={z_atom}: expected positive relativistic s-channel contraction delta_0^SR - delta_0^NR > 0, got {delta_shift:.6e}"
        );
        delta0_shifts.push(delta_shift);
    }

    // Relativistic s-channel contraction must be substantially stronger for Z=79 than Z=28.
    assert!(
        delta0_shifts[1] > 5.0 * delta0_shifts[0],
        "expected Z=79 s-contraction ({:.4}) >> Z=28 ({:.4})",
        delta0_shifts[1],
        delta0_shifts[0]
    );
    println!(
        "SCALAR_REL_S_CONTRACTION Z28_d_delta0={:.6} Z79_d_delta0={:.6}",
        delta0_shifts[0], delta0_shifts[1]
    );

    // Plug-and-play verification with BrillouinZoneTau and cpa::solve_cpa_from_scatterers!
    let a = 6.8_f64;
    let cell = Cell::from_user_rows_bohr([
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ])
    .expect("fcc cell");
    let kpoints = fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ");
    let bz_tau = BrillouinZoneTau::new(cell, kpoints, lmax).expect("bz_tau");

    let pot_a = screened_coulomb_potential(28.0, 2.5, 2.3, 81, lmax);
    let pot_b = screened_coulomb_potential(24.0, 2.4, 2.3, 81, lmax);
    let sc_a = ScalarRelativisticScatterer::new(&pot_a, 28.0, sr_mode).expect("sc_a");
    let sc_b = ScalarRelativisticScatterer::new(&pot_b, 24.0, sr_mode).expect("sc_b");
    let z_cpa = ComplexEnergy::retarded_ha(0.50, 0.002).expect("z_cpa");
    let tau_a = bz_tau
        .integrate_tau(z_cpa, &sc_a.t_matrix(z_cpa).expect("t_a"))
        .expect("tau_a");
    assert!(tau_a.iter().all(|v| v.re.is_finite() && v.im.is_finite()));

    let cpa_sol = solve_cpa_from_scatterers(
        z_cpa,
        &[
            ScattererComponent::new("A", 0.7, &sc_a).expect("comp A"),
            ScattererComponent::new("B", 0.3, &sc_b).expect("comp B"),
        ],
        &bz_tau,
        &CpaConfig {
            max_iterations: 100,
            tolerance: 1e-10,
            mixing_alpha: 0.5,
            check_causality: true,
        },
    )
    .expect("SR CPA solve");
    assert!(cpa_sol.converged);
    assert!(cpa_sol.t_residual_inf <= 1e-10 && cpa_sol.tau_residual_inf <= 1e-10);
}

#[test]
fn fail_closed_rejects_fully_relativistic_invalid_c_supercritical_z_and_origin_coulomb() {
    let pot_log = screened_coulomb_potential(28.0, 2.2, 2.4, 41, 2);
    let pot_unif = SphericalMuffinTinPotential::empty(2.0, 21, 2).expect("unif");

    // 1. FullyRelativistic must fail closed (zero silent fallback).
    assert!(matches!(
        ScalarRelativisticScatterer::new(&pot_log, 28.0, ValenceRelativityMode::FullyRelativistic),
        Err(KkrError::InvalidInput(_))
    ));
    assert!(matches!(
        ValenceRelativityMode::FullyRelativistic.validate(0.0),
        Err(KkrError::InvalidInput(_))
    ));

    // 2. Non-finite or non-positive speed of light must fail closed.
    for bad_c in [0.0, -137.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mode = ValenceRelativityMode::ScalarRelativistic {
            speed_of_light_au: bad_c,
        };
        assert!(
            matches!(
                ScalarRelativisticScatterer::new(&pot_log, 1.0, mode),
                Err(KkrError::InvalidInput(_))
            ),
            "expected InvalidInput for speed_of_light_au={bad_c}"
        );
    }

    // 3. Supercritical Z / c >= 1.0 must fail closed.
    assert!(matches!(
        ScalarRelativisticScatterer::new(
            &pot_log,
            138.0,
            ValenceRelativityMode::scalar_relativistic_codata(),
        ),
        Err(KkrError::InvalidInput(_))
    ));
    assert!(matches!(
        ScalarRelativisticScatterer::new(
            &pot_log,
            10.0,
            ValenceRelativityMode::ScalarRelativistic {
                speed_of_light_au: 10.0,
            },
        ),
        Err(KkrError::InvalidInput(_))
    ));

    // 4. Negative or NaN z_atom must fail closed.
    for bad_z in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            ScalarRelativisticScatterer::new(
                &pot_log,
                bad_z,
                ValenceRelativityMode::scalar_relativistic_codata(),
            ),
            Err(KkrError::InvalidInput(_))
        ));
    }

    // 5. Nuclear Coulomb z_atom > 0 on a mesh starting at r = 0.0 must fail closed.
    assert!(matches!(
        ScalarRelativisticScatterer::new(
            &pot_unif,
            1.0,
            ValenceRelativityMode::scalar_relativistic_codata(),
        ),
        Err(KkrError::InvalidInput(_))
    ));
}
