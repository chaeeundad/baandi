//! Bounded high-Z (Z = 24, 28) 7-shell (18 e-) relativistic Dirac semi-core audit suite
//! (Track 3, Issue #221).
//!
//! Uses purely analytic/synthetic potentials (bare Coulomb and published Thomas-Fermi-Molière
//! screened Coulomb, Molière *Z. Naturforsch.* **2a**, 133 (1947)) — zero external stock
//! potential files, zero alloy runs, zero I/O.
//!
//! Covers:
//! 1. Exact Dirac hydrogenic 7-shell (`1s1/2..3p3/2`) eigenvalues, `2p` & `3p` spin-orbit
//!    splittings (`< 1e-7` relative), and core charge normalization (`18.0`, `< 1e-8`) on
//!    `ndivin = 501` and `1001` log meshes extending to `R_free = 20.0 Bohr`.
//! 2. Finite ASA sphere confinement at `R_WS = 2.6158 Bohr` vs `R_free >= 20.0 Bohr` on the
//!    same analytic Thomas-Fermi-Molière potential for `Z = 24` and `Z = 28`, quantifying
//!    confinement shifts, outer tail leakage outside `R_WS`, gauge shift invariance relative to
//!    `V_MTZ = V(R_WS)`, and separation of `3p3/2` below `erbot = -0.25 Ha` (`-0.50 Ry`).
//! 3. Grid refinement convergence (`501 -> 1001`) on `R_WS = 2.6158 Bohr` for `Z = 24, 28`.

use dft_physics::kkr::dirac_core::{
    C_LIGHT_AU, DiracCoreSolverConfig, DiracCoreStateSpec, analytic_dirac_hydrogenic_energy_ha,
    build_logarithmic_radial_grid, integrate_radial_dr, integrate_spherical_density_charge,
    solve_dirac_core_shells,
};

/// Reference fcc Ni90Cr10 ASA Wigner-Seitz sphere radius (Bohr) from deck geometry audit.
const R_WS_BOHR: f64 = 2.6158;
/// Free-atom outer radial extent (Bohr) for zero-confinement reference.
const R_FREE_BOHR: f64 = 20.0;
/// Reference valence contour bottom relative to muffin-tin zero (`-0.50 Ry = -0.25 Ha`).
const ERBOT_REL_HA: f64 = -0.25;

/// 7-shell Ar-like relativistic core configuration (`18` electrons):
/// `1s1/2 (2), 2s1/2 (2), 2p1/2 (2), 2p3/2 (4), 3s1/2 (2), 3p1/2 (2), 3p3/2 (4)`.
fn seven_shell_ar_core_specs() -> [DiracCoreStateSpec; 7] {
    [
        DiracCoreStateSpec::new(1, -1).unwrap(), // 1s1/2
        DiracCoreStateSpec::new(2, -1).unwrap(), // 2s1/2
        DiracCoreStateSpec::new(2, 1).unwrap(),  // 2p1/2
        DiracCoreStateSpec::new(2, -2).unwrap(), // 2p3/2
        DiracCoreStateSpec::new(3, -1).unwrap(), // 3s1/2
        DiracCoreStateSpec::new(3, 1).unwrap(),  // 3p1/2
        DiracCoreStateSpec::new(3, -2).unwrap(), // 3p3/2
    ]
}

/// Published analytic Thomas-Fermi-Molière screened nuclear potential in Hartree atomic units
/// (G. Molière, *Z. Naturforsch.* **2a**, 133 (1947)):
///
/// `V_TFM(r) = -(Z / r) * [ 0.35 exp(-0.3 r / a_TF) + 0.55 exp(-1.2 r / a_TF) + 0.10 exp(-6.0 r / a_TF) ]`,
/// where `a_TF = (1 / 4) * (9 pi^2 / 2)^(1/3) * Z^(-1/3) ~= 0.88534138 * Z^(-1/3)` Bohr.
fn thomas_fermi_moliere_potential_ha(z: f64, r_bohr: f64) -> f64 {
    const ALPHA: [f64; 3] = [0.35, 0.55, 0.10];
    const BETA: [f64; 3] = [0.3, 1.2, 6.0];
    // Exact Thomas-Fermi length constant (9 * pi^2 / 2)^(1/3) / 4 in Bohr.
    let a_tf = 0.885_341_377_000_113_3 / z.cbrt();
    let u = r_bohr / a_tf;
    let phi = ALPHA[0] * (-BETA[0] * u).exp()
        + ALPHA[1] * (-BETA[1] * u).exp()
        + ALPHA[2] * (-BETA[2] * u).exp();
    -(z / r_bohr) * phi
}

/// Build an exact shared-step logarithmic grid whose prefix `[0..n_ws]` ends at `r_ws`
/// and extends outward at the identical log step `dx` to at least `r_free_min`.
fn build_shared_ws_and_free_grids(
    r_min: f64,
    r_ws: f64,
    n_ws: usize,
    r_free_min: f64,
) -> (Vec<f64>, Vec<f64>) {
    let r_ws_grid = build_logarithmic_radial_grid(r_min, r_ws, n_ws).unwrap();
    let x_min = r_min.ln();
    let x_ws = r_ws.ln();
    let dx = (x_ws - x_min) / (n_ws - 1) as f64;
    let extra_steps = ((r_free_min.ln() - x_ws) / dx).ceil().max(4.0) as usize;
    let mut r_free_grid = r_ws_grid.clone();
    r_free_grid.reserve(extra_steps);
    for k in 1..=extra_steps {
        r_free_grid.push((x_ws + k as f64 * dx).exp());
    }
    (r_ws_grid, r_free_grid)
}

#[test]
fn dirac_hydrogenic_z24_z28_seven_shell_benchmark() {
    let specs = seven_shell_ar_core_specs();
    let cfg = DiracCoreSolverConfig::fully_relativistic();

    for &z in &[24.0_f64, 28.0] {
        for &ndivin in &[501_usize, 1001] {
            let r = build_logarithmic_radial_grid(1e-5 / z, R_FREE_BOHR, ndivin).unwrap();
            let v: Vec<f64> = r.iter().map(|&ri| -z / ri).collect();
            let shells = solve_dirac_core_shells(&r, &v, z, &specs, cfg)
                .unwrap_or_else(|e| panic!("Z={z} ndivin={ndivin} failed: {e}"));

            assert!((shells.total_core_electrons - 18.0).abs() < 1e-15);
            let q_err = (shells.integrated_core_electrons - 18.0).abs();
            assert!(
                q_err < 1e-8,
                "Z={z} ndivin={ndivin}: integrated core charge {:.12} (err={q_err:.3e})",
                shells.integrated_core_electrons
            );

            let min_gamma = shells
                .states
                .iter()
                .map(|s| s.gamma)
                .fold(f64::INFINITY, f64::min);
            let q_indep =
                integrate_spherical_density_charge(&r, &shells.n_core_bohr3, 2.0 * min_gamma)
                    .unwrap();
            assert!((q_indep - 18.0).abs() < 1e-8);

            let mut max_eig_rel_err = 0.0_f64;
            for sol in &shells.states {
                let exact = analytic_dirac_hydrogenic_energy_ha(z, sol.spec, C_LIGHT_AU).unwrap();
                let rel_err = (sol.epsilon_ha - exact).abs() / exact.abs();
                max_eig_rel_err = max_eig_rel_err.max(rel_err);
                assert!(
                    rel_err < 1e-7,
                    "Z={z} ndivin={ndivin} {}: got {:.12e}, exact {:.12e}, rel={rel_err:.3e}",
                    sol.spec.label(),
                    sol.epsilon_ha,
                    exact
                );
                assert_eq!(sol.n_r, sol.spec.radial_quantum_number());
                assert_eq!(sol.g_nodes, sol.spec.large_component_nodes());
                assert!((sol.norm_integral - 1.0).abs() < 1e-10);
            }

            // Exact 2p and 3p spin-orbit splittings (< 1e-7 relative).
            let exact_2p12 = analytic_dirac_hydrogenic_energy_ha(z, specs[2], C_LIGHT_AU).unwrap();
            let exact_2p32 = analytic_dirac_hydrogenic_energy_ha(z, specs[3], C_LIGHT_AU).unwrap();
            let exact_2p_so = exact_2p32 - exact_2p12;
            let num_2p_so = shells.states[3].epsilon_ha - shells.states[2].epsilon_ha;
            let rel_2p_so = (num_2p_so - exact_2p_so).abs() / exact_2p_so.abs();
            assert!(
                rel_2p_so < 1e-7,
                "Z={z} ndivin={ndivin}: 2p SO got {num_2p_so:.12e}, exact {exact_2p_so:.12e}, rel={rel_2p_so:.3e}"
            );

            let exact_3p12 = analytic_dirac_hydrogenic_energy_ha(z, specs[5], C_LIGHT_AU).unwrap();
            let exact_3p32 = analytic_dirac_hydrogenic_energy_ha(z, specs[6], C_LIGHT_AU).unwrap();
            let exact_3p_so = exact_3p32 - exact_3p12;
            let num_3p_so = shells.states[6].epsilon_ha - shells.states[5].epsilon_ha;
            let rel_3p_so = (num_3p_so - exact_3p_so).abs() / exact_3p_so.abs();
            assert!(
                rel_3p_so < 1e-7,
                "Z={z} ndivin={ndivin}: 3p SO got {num_3p_so:.12e}, exact {exact_3p_so:.12e}, rel={rel_3p_so:.3e}"
            );

            println!(
                "HYDROGENIC_DIRAC Z={z:.0} ndivin={ndivin} max_eig_rel={max_eig_rel_err:.3e} \
                 so2p_ha={num_2p_so:.9} (rel={rel_2p_so:.3e}) so3p_ha={num_3p_so:.9} (rel={rel_3p_so:.3e}) \
                 q_core={:.12} q_err={q_err:.3e}",
                shells.integrated_core_electrons
            );
        }
    }
}

#[test]
fn dirac_finite_asa_sphere_confinement_z24_z28() {
    let specs = seven_shell_ar_core_specs();
    let cfg = DiracCoreSolverConfig::fully_relativistic();

    for &z in &[24.0_f64, 28.0] {
        for &ndivin in &[501_usize, 1001] {
            let (r_ws, r_free) =
                build_shared_ws_and_free_grids(1e-5, R_WS_BOHR, ndivin, R_FREE_BOHR);
            let v_ws: Vec<f64> = r_ws
                .iter()
                .map(|&ri| thomas_fermi_moliere_potential_ha(z, ri))
                .collect();
            let v_free: Vec<f64> = r_free
                .iter()
                .map(|&ri| thomas_fermi_moliere_potential_ha(z, ri))
                .collect();

            let shells_ws = solve_dirac_core_shells(&r_ws, &v_ws, z, &specs, cfg)
                .unwrap_or_else(|e| panic!("TFM R_WS solve Z={z} ndivin={ndivin} failed: {e}"));
            let shells_free = solve_dirac_core_shells(&r_free, &v_free, z, &specs, cfg)
                .unwrap_or_else(|e| panic!("TFM R_free solve Z={z} ndivin={ndivin} failed: {e}"));

            // Verify inside-sphere charge normalization == 18.0.
            let q_ws_err = (shells_ws.integrated_core_electrons - 18.0).abs();
            let q_free_err = (shells_free.integrated_core_electrons - 18.0).abs();
            assert!(
                q_ws_err < 1e-8,
                "Z={z} ndivin={ndivin}: R_WS core charge {:.12} (err={q_ws_err:.3e})",
                shells_ws.integrated_core_electrons
            );
            assert!(
                q_free_err < 1e-8,
                "Z={z} ndivin={ndivin}: R_free core charge {:.12} (err={q_free_err:.3e})",
                shells_free.integrated_core_electrons
            );

            // Verify exact Dirac gauge invariance under constant ASA potential shift V_rel = V - V(R_WS).
            let v_mtz = *v_ws.last().unwrap();
            let v_ws_rel: Vec<f64> = v_ws.iter().map(|&vi| vi - v_mtz).collect();
            let shells_ws_rel = solve_dirac_core_shells(&r_ws, &v_ws_rel, z, &specs, cfg).unwrap();
            for (s_abs, s_rel) in shells_ws.states.iter().zip(shells_ws_rel.states.iter()) {
                let gauge_err = ((s_abs.epsilon_ha - v_mtz) - s_rel.epsilon_ha).abs();
                assert!(
                    gauge_err < 1e-9 * (1.0 + s_abs.epsilon_ha.abs()),
                    "Z={z} {}: gauge shift mismatch {gauge_err:.3e}",
                    s_abs.spec.label()
                );
            }

            let mut total_leak_electrons = 0.0_f64;
            let mut deep_max_shift_ha = 0.0_f64;
            let mut shallow_max_shift_ha = 0.0_f64;

            println!(
                "ASA_CONFINEMENT Z={z:.0} ndivin={ndivin} R_WS={R_WS_BOHR:.4} V_MTZ={v_mtz:.6} Ha \
                 q_ws={:.12} (err={q_ws_err:.3e})",
                shells_ws.integrated_core_electrons
            );

            for (s_ws, s_free) in shells_ws.states.iter().zip(shells_free.states.iter()) {
                let shift_ha = (s_ws.epsilon_ha - s_free.epsilon_ha).abs();
                let eps_rel_mtz = s_ws.epsilon_ha - v_mtz;

                // Exact outer tail norm int_{R_WS}^{R_free} (G_free^2 + F_free^2) dr
                // = 1 - int_0^{R_WS} (G_free^2 + F_free^2) dr (computed directly on the outer tail).
                let r_tail = &r_free[(ndivin - 1)..];
                let prob_tail: Vec<f64> = s_free.g_r[(ndivin - 1)..]
                    .iter()
                    .zip(s_free.f_r[(ndivin - 1)..].iter())
                    .map(|(&g, &f)| g * g + f * f)
                    .collect();
                // Tail starts at R_WS (not 0), so subtract the origin-tail proxy used by
                // integrate_radial_dr (or integrate strictly from R_WS to R_free via exact panels).
                let tail_norm_with_origin = integrate_radial_dr(r_tail, &prob_tail, 1.0).unwrap();
                let origin_proxy = r_tail[0] * prob_tail[0] / 2.0;
                let tail_norm = (tail_norm_with_origin - origin_proxy).max(0.0);

                // Cross-check via full-minus-inner norm on the shared grid prefix.
                let prob_inner: Vec<f64> = s_free.g_r[..ndivin]
                    .iter()
                    .zip(s_free.f_r[..ndivin].iter())
                    .map(|(&g, &f)| g * g + f * f)
                    .collect();
                let inner_norm =
                    integrate_radial_dr(&r_ws, &prob_inner, 2.0 * s_free.gamma).unwrap();
                let tail_from_complement = (1.0 - inner_norm).max(0.0);
                let tail_cross_tol = if ndivin >= 1001 { 1e-7 } else { 1e-6 };
                assert!(
                    (tail_norm - tail_from_complement).abs() < tail_cross_tol,
                    "Z={z} ndivin={ndivin} {}: tail norm mismatch direct={tail_norm:.9e} vs complement={tail_from_complement:.9e}",
                    s_ws.spec.label()
                );

                let deg = s_ws.spec.degeneracy() as f64;
                total_leak_electrons += deg * tail_norm;

                if s_ws.spec.n <= 2 {
                    deep_max_shift_ha = deep_max_shift_ha.max(shift_ha);
                } else {
                    shallow_max_shift_ha = shallow_max_shift_ha.max(shift_ha);
                }

                println!(
                    "  shell={:<6} deg={:<2} eps_ws={:13.6} eps_free={:13.6} \
                     eps_rel_mtz={:12.6} |deps|={shift_ha:.3e} tail_frac={tail_norm:.3e} \
                     tail_e={:.3e}",
                    s_ws.spec.label(),
                    s_ws.spec.degeneracy(),
                    s_ws.epsilon_ha,
                    s_free.epsilon_ha,
                    eps_rel_mtz,
                    deg * tail_norm
                );
            }

            // Physical hierarchy: deep core (1s/2s/2p) has negligible confinement shift (< 1e-9 Ha),
            // strictly smaller than shallow 3s/3p confinement shift.
            assert!(
                deep_max_shift_ha < 1e-9,
                "Z={z} ndivin={ndivin}: deep core confinement shift unexpectedly large: {deep_max_shift_ha:.3e} Ha"
            );
            assert!(
                shallow_max_shift_ha >= deep_max_shift_ha,
                "Z={z} ndivin={ndivin}: expected shallow shift ({shallow_max_shift_ha:.3e}) >= deep shift ({deep_max_shift_ha:.3e})"
            );

            // Check shallowest core state (3p3/2) energy margin below contour bottom erbot = -0.25 Ha.
            let eps_3p32_rel_mtz = shells_ws.states[6].epsilon_ha - v_mtz;
            let margin_below_erbot_ha = ERBOT_REL_HA - eps_3p32_rel_mtz;
            assert!(
                margin_below_erbot_ha > 0.5,
                "Z={z} ndivin={ndivin}: 3p3/2 ({eps_3p32_rel_mtz:.6} Ha rel V_MTZ) too close to erbot={ERBOT_REL_HA} Ha"
            );

            // Check physically expected ordering in screened atomic potential:
            // E(2s1/2) < E(2p1/2) < E(2p3/2) < E(3s1/2) < E(3p1/2) < E(3p3/2).
            for pair in shells_ws.states.windows(2) {
                assert!(
                    pair[0].epsilon_ha < pair[1].epsilon_ha,
                    "Z={z}: shell ordering violated: {} ({:.6}) vs {} ({:.6})",
                    pair[0].spec.label(),
                    pair[0].epsilon_ha,
                    pair[1].spec.label(),
                    pair[1].epsilon_ha
                );
            }

            println!(
                "  SUMMARY Z={z:.0} ndivin={ndivin} deep_max_shift={deep_max_shift_ha:.3e} Ha \
                 shallow_max_shift={shallow_max_shift_ha:.3e} Ha total_tail_leak_e={total_leak_electrons:.3e} \
                 eps_3p32_rel_mtz={eps_3p32_rel_mtz:.6} Ha margin_below_erbot={margin_below_erbot_ha:.6} Ha"
            );
        }
    }
}

#[test]
fn dirac_grid_refinement_501_to_1001_z24_z28() {
    let specs = seven_shell_ar_core_specs();
    let cfg = DiracCoreSolverConfig::fully_relativistic();

    for &z in &[24.0_f64, 28.0] {
        let r501 = build_logarithmic_radial_grid(1e-5, R_WS_BOHR, 501).unwrap();
        let v501: Vec<f64> = r501
            .iter()
            .map(|&ri| thomas_fermi_moliere_potential_ha(z, ri))
            .collect();
        let r1001 = build_logarithmic_radial_grid(1e-5, R_WS_BOHR, 1001).unwrap();
        let v1001: Vec<f64> = r1001
            .iter()
            .map(|&ri| thomas_fermi_moliere_potential_ha(z, ri))
            .collect();

        let s501 = solve_dirac_core_shells(&r501, &v501, z, &specs, cfg).unwrap();
        let s1001 = solve_dirac_core_shells(&r1001, &v1001, z, &specs, cfg).unwrap();

        let mut max_rel_eig_diff = 0.0_f64;
        let mut max_abs_eig_diff = 0.0_f64;
        for (a, b) in s501.states.iter().zip(s1001.states.iter()) {
            let abs_diff = (b.epsilon_ha - a.epsilon_ha).abs();
            let rel_diff = abs_diff / b.epsilon_ha.abs();
            max_abs_eig_diff = max_abs_eig_diff.max(abs_diff);
            max_rel_eig_diff = max_rel_eig_diff.max(rel_diff);
            assert!(
                rel_diff < 1e-7,
                "Z={z} {}: 501->1001 eig diff abs={abs_diff:.3e} Ha rel={rel_diff:.3e}",
                a.spec.label()
            );
        }

        let q_err_501 = (s501.integrated_core_electrons - 18.0).abs();
        let q_err_1001 = (s1001.integrated_core_electrons - 18.0).abs();
        assert!(q_err_501 < 1e-8);
        assert!(q_err_1001 < 1e-9);

        // Compare radial core density at every shared even node (r1001[2*i] == r501[i]).
        let mut max_r2_ncore_diff = 0.0_f64;
        for i in 0..r501.len() {
            let ri = r501[i];
            assert!((r1001[2 * i] - ri).abs() <= 1e-13 * ri.max(1.0));
            let d = (ri * ri * (s1001.n_core_bohr3[2 * i] - s501.n_core_bohr3[i])).abs();
            max_r2_ncore_diff = max_r2_ncore_diff.max(d);
        }
        assert!(
            max_r2_ncore_diff < 1e-6,
            "Z={z}: max |r^2 (n_core_1001 - n_core_501)| = {max_r2_ncore_diff:.3e}"
        );

        println!(
            "GRID_REFINE_501_1001 Z={z:.0} max_abs_de={max_abs_eig_diff:.3e} Ha \
             max_rel_de={max_rel_eig_diff:.3e} q_err_501={q_err_501:.3e} q_err_1001={q_err_1001:.3e} \
             max_r2_dn={max_r2_ncore_diff:.3e}"
        );
    }
}
