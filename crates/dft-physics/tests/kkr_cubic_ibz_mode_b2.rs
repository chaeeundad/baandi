//! Regression tests for Mode B2 exact cubic `O_h` site-matrix projection (`P_{O_h}` on
//! both `t_eff` and `tau_eff`) for `fcc_oh` IBZ KKR and single-site CPA (Issue #221).
//!
//! Fast default tests (`< 5 s` in debug):
//! 1. `O_h` 48-operation unitarity, closure, `G^0(R k) = U(R) G^0(k) U(R)^T` covariance,
//!    projector idempotence `P^2 = P`, parity selection, and `Tr_l` invariance (`lmax = 0..=4`).
//! 2. `4^3` `lmax = 4` Mode B2 (`new_fcc_cubic_ibz`) vs Direct Full-BZ across multiple `z`
//!    and both `ATA` and `VCA` starts (`< 1e-13`), plus raw unsymmetrized IBZ negative control.
//! 3. Full-BZ (`new`, `from_monkhorst_pack`) and sheared non-cubic cells keep
//!    `project_site_matrix == None` and fail closed on `new_fcc_cubic_ibz` / `with_cubic_oh_projection`.
//! 4. Pure-metal `Tr_l(tau)` invariance + `PerNodeG0TauIntegrator` contour-worker bit-identity
//!    (`contour_workers = 1` vs `4`) under Mode B2.
//!
//! Exact `20^3` frozen `Ag50Pd50_a402` regression (`#[ignore]` per ADR 0004):
//! Run in release mode:
//!   `cargo test -p dft-physics --release --test kkr_cubic_ibz_mode_b2 -- --ignored --nocapture`

use std::f64::consts::PI;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{
    ComplexEnergy, KkrConventions, KkrError, SiteTMatrix, SpinNormalization, TauIntegrator,
    lmmax_for,
};
use dft_physics::kkr::cpa::{
    CpaComponent, CpaConfig, CpaDualStartConfig, average_t_matrix, solve_cpa_from_initial,
    solve_cpa_with_dual_start, vca_t_matrix,
};
use dft_physics::kkr::cubic_oh::{CubicOhProjector, OH_GROUP_ORDER};
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::KkrContourConfig;
use dft_physics::kkr::scf_physics::{
    build_semicircular_contour, evaluate_contour_valence_charge_with_workers,
};
use dft_physics::kkr::structure::StructureConstants;
use dft_physics::kkr::tau_dos::{BrillouinZoneTau, fcc_cubic_ibz_kpoints};
use nalgebra::DMatrix;
use num_complex::Complex64;

fn fcc_cell(a_bohr: f64) -> Cell {
    let half = 0.5 * a_bohr;
    Cell::from_user_rows_bohr([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
        .expect("valid primitive cubic fcc cell")
}

fn max_abs_slice_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0_f64, f64::max)
}

fn mat3_mul_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn row_major_to_dmatrix(data: &[Complex64], dim: usize) -> DMatrix<Complex64> {
    DMatrix::from_fn(dim, dim, |r, c| data[r * dim + c])
}

#[test]
fn cubic_oh_projector_unitarity_closure_idempotence_and_trace_invariance() {
    let cell = fcc_cell(7.5967);
    let z = ComplexEnergy::retarded_ha(0.37, 0.08).expect("retarded z");

    for lmax in 0..=4 {
        let proj = CubicOhProjector::new(lmax).expect("valid O_h projector");
        assert_eq!(proj.lmax(), lmax);
        assert_eq!(proj.lmmax(), lmmax_for(lmax));
        assert_eq!(proj.num_operations(), OH_GROUP_ORDER);

        // 1. Verify orthogonality of full block-diagonal U(R) across all 48 operations.
        let lmmax = proj.lmmax();
        let eye = DMatrix::<f64>::identity(lmmax, lmmax);
        let mut max_ortho = 0.0_f64;
        for op in 0..OH_GROUP_ORDER {
            let u = proj.full_rotation_matrix(op);
            let err = (&u.transpose() * &u - &eye)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            max_ortho = max_ortho.max(err);
        }
        assert!(
            max_ortho < 1e-13,
            "lmax={lmax}: O_h orthogonality error {max_ortho:.3e}"
        );

        // 2. Verify idempotence P^2 = P, odd-parity zeroing, and exact Tr_l invariance
        //    on a deterministic non-symmetric complex matrix.
        let m = DMatrix::from_fn(lmmax, lmmax, |r, c| {
            let rf = (r as f64) + 1.0;
            let cf = (c as f64) + 1.0;
            Complex64::new(
                (0.73 * rf + 1.19 * cf).sin() + 0.1 * rf / cf,
                (0.41 * rf - 0.89 * cf).cos() - 0.05 * cf / rf,
            )
        });
        let pm = proj.project_dmatrix(&m).expect("project M");
        let ppm = proj.project_dmatrix(&pm).expect("project P(M)");
        let idem_err = (&ppm - &pm)
            .iter()
            .map(|v| v.norm())
            .fold(0.0_f64, f64::max);
        assert!(
            idem_err < 1e-14,
            "lmax={lmax}: P^2 = P error {idem_err:.3e}"
        );

        for l in 0..=lmax {
            let start = l * l;
            let end = (l + 1) * (l + 1);
            let mut tr_orig = Complex64::new(0.0, 0.0);
            let mut tr_proj = Complex64::new(0.0, 0.0);
            for idx in start..end {
                tr_orig += m[(idx, idx)];
                tr_proj += pm[(idx, idx)];
            }
            let tr_err = (tr_orig - tr_proj).norm();
            assert!(
                tr_err < 1e-13,
                "lmax={lmax}, l={l}: Tr_l not preserved under P_Oh (err={tr_err:.3e})"
            );
        }

        // Verify odd-parity blocks (l1 + l2 odd) are identically zero.
        for l1 in 0..=lmax {
            for l2 in 0..=lmax {
                if (l1 + l2).is_multiple_of(2) {
                    continue;
                }
                for r in (l1 * l1)..((l1 + 1) * (l1 + 1)) {
                    for c in (l2 * l2)..((l2 + 1) * (l2 + 1)) {
                        assert_eq!(
                            pm[(r, c)],
                            Complex64::new(0.0, 0.0),
                            "odd-parity block ({l1},{l2}) must be identically zero"
                        );
                    }
                }
            }
        }
    }

    // 3. Direct G^0(R k; z) = U(R) G^0(k; z) U(R)^T covariance check at lmax = 4.
    let proj = CubicOhProjector::new(4).expect("lmax=4 projector");
    let sc = StructureConstants::new(cell, 4).expect("lmax=4 structure constants");
    let k_cart = sc.k_fractional_to_cartesian([0.13, 0.27, 0.41]);
    let g0_base = sc.matrix_dmatrix_cartesian(k_cart, z).expect("base G^0(k)");
    let g0_norm = g0_base.iter().map(|v| v.norm()).fold(1.0_f64, f64::max);

    let mut max_cov_rel = 0.0_f64;
    for op in 0..OH_GROUP_ORDER {
        let rk = mat3_mul_vec3(proj.rotation_matrix_3x3(op), k_cart);
        let g0_rot = sc.matrix_dmatrix_cartesian(rk, z).expect("rotated G^0(Rk)");
        let u_real = proj.full_rotation_matrix(op);
        let u_c = u_real.map(|v| Complex64::new(v, 0.0));
        let pred = &u_c * &g0_base * u_c.transpose();
        let abs_err = (&g0_rot - &pred)
            .iter()
            .map(|v| v.norm())
            .fold(0.0_f64, f64::max);
        max_cov_rel = max_cov_rel.max(abs_err / g0_norm);
    }
    assert!(
        max_cov_rel < 1e-13,
        "G^0 O_h covariance rel error {max_cov_rel:.3e} >= 1e-13"
    );
}

#[test]
fn fcc_4x4x4_lmax4_mode_b2_matches_direct_full_bz_ata_and_vca() {
    let cell = fcc_cell(7.5967);
    let lmax = 4;
    let lmmax = lmmax_for(lmax);
    let proj = CubicOhProjector::new(lmax).expect("lmax=4 projector");

    let bz_raw = BrillouinZoneTau::new(
        cell.clone(),
        fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ"),
        lmax,
    )
    .expect("raw IBZ");
    let bz_b2 = BrillouinZoneTau::new_fcc_cubic_ibz(cell.clone(), 4, lmax).expect("Mode B2 IBZ");
    let bz_fbz =
        BrillouinZoneTau::from_monkhorst_pack(cell, [4, 4, 4], [0.0, 0.0, 0.0], lmax).expect("FBZ");

    assert!(!bz_raw.has_cubic_oh_projection());
    assert!(bz_b2.has_cubic_oh_projection());
    assert!(!bz_fbz.has_cubic_oh_projection());
    assert_eq!(bz_b2.kpoints().len(), 8);
    assert_eq!(bz_fbz.kpoints().len(), 64);

    // Strictly Herglotz/causal single-site t-matrices in Hartree atomic units
    // (scattering.rs): Im(t_l^-1) = 2*(Re(k) + |Im(k)|) > 2*Re(k) >= Im(G^0_LL),
    // reducing on the real axis (Im(k) -> 0+) to -1 / (2 k (cot(delta_l) - i)).
    let phase_shift_t = |z: ComplexEnergy, cot_deltas: &[f64; 5]| -> SiteTMatrix {
        let k = (z.z_ha * 2.0).sqrt();
        let t_l: Vec<Complex64> = cot_deltas
            .iter()
            .map(|&cot_d| {
                Complex64::new(-1.0, 0.0)
                    / Complex64::new(2.0 * k.re * cot_d, -2.0 * (k.re + k.im.abs()))
            })
            .collect();
        SiteTMatrix::from_spherical_l(&t_l).expect("valid spherical t")
    };

    // Complex-contour CPA configuration (`check_causality: false`, matching `scf_physics.rs`
    // contour evaluation: at contour `Im(z)`, `G^0_{LL}` carries a `kappa^{-2l}` complex phase
    // rotation at `l >= 3` so `Im(tau_{LL}) > 0` legitimately occurs even in exact Full-BZ).
    let cfg = CpaConfig {
        max_iterations: 200,
        tolerance: 1e-12,
        mixing_alpha: 0.5,
        check_causality: false,
    };
    let dual = CpaDualStartConfig {
        dual_start_check: true,
        dual_start_tol: 1e-6,
    };

    for &(re, im) in &[(0.37_f64, 0.08_f64), (0.52_f64, 0.05_f64)] {
        let z = ComplexEnergy::retarded_ha(re, im).expect("retarded z");
        let t_a = phase_shift_t(z, &[1.8, 2.2, 0.45, 5.0, 12.0]);
        let t_b = phase_shift_t(z, &[1.2, 1.7, -0.55, 4.0, 10.0]);
        let comps = vec![
            CpaComponent::new("A", 0.5, t_a).expect("comp A"),
            CpaComponent::new("B", 0.5, t_b).expect("comp B"),
        ];
        let t_ata = average_t_matrix(&comps).expect("ATA");
        let t_vca = vca_t_matrix(&comps).expect("VCA");

        // Single-shot negative control: raw IBZ tau^{00} breaks O_h symmetry and disagrees
        // with Full-BZ, while Mode B2 matches Full-BZ to < 1e-13.
        let tau_raw_shot = bz_raw.integrate_tau(z, &t_ata).expect("raw single-shot");
        let tau_b2_shot = bz_b2.integrate_tau(z, &t_ata).expect("B2 single-shot");
        let tau_fbz_shot = bz_fbz.integrate_tau(z, &t_ata).expect("FBZ single-shot");
        assert!(max_abs_slice_diff(&tau_b2_shot, &tau_fbz_shot) < 1e-13);
        let raw_shot_err = max_abs_slice_diff(&tau_raw_shot, &tau_fbz_shot);
        let raw_shot_asym = proj
            .asymmetry_inf_norm_dmatrix(&row_major_to_dmatrix(&tau_raw_shot, lmmax))
            .expect("raw shot asym");
        assert!(
            raw_shot_err > 1e-4 && raw_shot_asym > 1e-4,
            "z=({re},{im}): expected raw IBZ O_h breaking > 1e-4, got err={raw_shot_err:.3e}, asym={raw_shot_asym:.3e}"
        );

        let b2_ata = solve_cpa_from_initial(z, &comps, &bz_b2, &cfg, &t_ata).expect("B2 ATA");
        let c_ata = solve_cpa_from_initial(z, &comps, &bz_fbz, &cfg, &t_ata).expect("FBZ ATA");
        let b2_vca = solve_cpa_from_initial(z, &comps, &bz_b2, &cfg, &t_vca).expect("B2 VCA");
        let c_vca = solve_cpa_from_initial(z, &comps, &bz_fbz, &cfg, &t_vca).expect("FBZ VCA");

        assert!(b2_ata.converged && c_ata.converged && b2_vca.converged && c_vca.converged);
        assert_eq!(b2_ata.iterations, c_ata.iterations);
        assert_eq!(b2_vca.iterations, c_vca.iterations);

        let ata_t_err = max_abs_slice_diff(&b2_ata.t_eff.data, &c_ata.t_eff.data);
        let ata_tau_err = max_abs_slice_diff(&b2_ata.tau_eff, &c_ata.tau_eff);
        let vca_t_err = max_abs_slice_diff(&b2_vca.t_eff.data, &c_vca.t_eff.data);
        let vca_tau_err = max_abs_slice_diff(&b2_vca.tau_eff, &c_vca.tau_eff);
        assert!(
            ata_t_err < 1e-13 && ata_tau_err < 1e-13 && vca_t_err < 1e-13 && vca_tau_err < 1e-13,
            "z=({re},{im}): Mode B2 vs Full-BZ mismatch: ata_t={ata_t_err:.3e}, ata_tau={ata_tau_err:.3e}, vca_t={vca_t_err:.3e}, vca_tau={vca_tau_err:.3e}"
        );

        let b2_dual =
            solve_cpa_with_dual_start(z, &comps, &bz_b2, &cfg, dual).expect("B2 dual-start pass");
        let c_dual =
            solve_cpa_with_dual_start(z, &comps, &bz_fbz, &cfg, dual).expect("FBZ dual-start pass");
        assert!(max_abs_slice_diff(&b2_dual.t_eff.data, &c_dual.t_eff.data) < 1e-13);

        let asym_t = proj
            .asymmetry_inf_norm_dmatrix(&row_major_to_dmatrix(&b2_ata.t_eff.data, lmmax))
            .expect("asym t");
        let asym_tau = proj
            .asymmetry_inf_norm_dmatrix(&row_major_to_dmatrix(&b2_ata.tau_eff, lmmax))
            .expect("asym tau");
        assert!(asym_t < 1e-13 && asym_tau < 1e-13);

        // Self-consistent negative control: raw unsymmetrized IBZ either fails or diverges
        // materially from the exact Full-BZ solution.
        if let Ok(raw_ata) = solve_cpa_from_initial(z, &comps, &bz_raw, &cfg, &t_ata) {
            let raw_vs_fbz = max_abs_slice_diff(&raw_ata.t_eff.data, &c_ata.t_eff.data);
            assert!(
                raw_vs_fbz > 1e-4,
                "z=({re},{im}): expected raw unsymmetrized IBZ CPA error > 1e-4, got {raw_vs_fbz:.3e}"
            );
        }
    }

    // Also verify Mode B2 vs Direct Full-BZ with strict `check_causality = true` at lmax = 2
    // using strongly passive Hartree scatterers (`Im(t_l^-1) = 4*(Re(k) + |Im(k)|) >> 2*Re(k)`).
    {
        let lmax_c = 2;
        let bz_b2_c = BrillouinZoneTau::new_fcc_cubic_ibz(fcc_cell(7.5967), 4, lmax_c)
            .expect("lmax=2 B2 IBZ");
        let bz_fbz_c =
            BrillouinZoneTau::from_monkhorst_pack(fcc_cell(7.5967), [4, 4, 4], [0.0; 3], lmax_c)
                .expect("lmax=2 FBZ");
        let z_c = ComplexEnergy::retarded_ha(0.45, 0.02).expect("retarded z_c");
        let k_c = (z_c.z_ha * 2.0).sqrt();
        let make_passive_l2 = |cot_deltas: &[f64; 3]| -> SiteTMatrix {
            let t_l: Vec<Complex64> = cot_deltas
                .iter()
                .map(|&cot_d| {
                    Complex64::new(-1.0, 0.0)
                        / Complex64::new(2.0 * k_c.re * cot_d, -4.0 * (k_c.re + k_c.im.abs()))
                })
                .collect();
            SiteTMatrix::from_spherical_l(&t_l).expect("valid lmax=2 passive t")
        };
        let comps_c = vec![
            CpaComponent::new("A", 0.5, make_passive_l2(&[1.5, 1.8, 0.8])).expect("comp A"),
            CpaComponent::new("B", 0.5, make_passive_l2(&[1.0, 1.2, -0.9])).expect("comp B"),
        ];
        let causal_cfg = CpaConfig {
            check_causality: true,
            ..cfg
        };
        let b2_c = solve_cpa_with_dual_start(z_c, &comps_c, &bz_b2_c, &causal_cfg, dual)
            .expect("lmax=2 Mode B2 strict check_causality=true pass");
        let fbz_c = solve_cpa_with_dual_start(z_c, &comps_c, &bz_fbz_c, &causal_cfg, dual)
            .expect("lmax=2 Full-BZ strict check_causality=true pass");
        assert_eq!(b2_c.iterations, fbz_c.iterations);
        assert!(max_abs_slice_diff(&b2_c.t_eff.data, &fbz_c.t_eff.data) < 1e-13);
        assert!(max_abs_slice_diff(&b2_c.tau_eff, &fbz_c.tau_eff) < 1e-13);
    }
}

#[test]
fn full_bz_and_non_cubic_integrators_keep_projection_disabled_fail_closed() {
    let fcc = fcc_cell(7.5967);
    let lmmax = lmmax_for(2);
    let probe = vec![Complex64::new(0.25, -0.1); lmmax * lmmax];

    let bz_mp =
        BrillouinZoneTau::from_monkhorst_pack(fcc.clone(), [2, 2, 2], [0.0; 3], 2).expect("MP");
    assert!(!bz_mp.has_cubic_oh_projection());
    assert!(bz_mp.project_site_matrix(&probe).is_none());

    let bz_raw =
        BrillouinZoneTau::new(fcc, fcc_cubic_ibz_kpoints(2).expect("IBZ"), 2).expect("default new");
    assert!(!bz_raw.has_cubic_oh_projection());
    assert!(bz_raw.project_site_matrix(&probe).is_none());

    // Sheared / tetragonal non-cubic cell must remain projection-free and fail closed
    // if cubic O_h projection is requested.
    let sheared = Cell::from_user_rows_bohr([[0.0, 3.8, 3.8], [3.8, 0.0, 3.8], [3.8, 3.8, 0.4]])
        .expect("valid sheared cell");
    let bz_sheared = BrillouinZoneTau::from_monkhorst_pack(sheared.clone(), [2, 2, 2], [0.0; 3], 2)
        .expect("sheared MP");
    assert!(!bz_sheared.has_cubic_oh_projection());
    assert!(bz_sheared.project_site_matrix(&probe).is_none());

    assert!(matches!(
        BrillouinZoneTau::new_fcc_cubic_ibz(sheared, 2, 2),
        Err(KkrError::InvalidInput(_))
    ));
    assert!(matches!(
        bz_sheared.with_cubic_oh_projection(),
        Err(KkrError::InvalidInput(_))
    ));
}

#[test]
fn pure_metal_l_trace_invariance_and_contour_worker_bit_identity() {
    let r_ws = 2.6_f64;
    let a = ((16.0 * PI) / 3.0).cbrt() * r_ws;
    let cell = fcc_cell(a);
    let lmax = 2;

    // 1. Pure-metal Tr_l(tau) invariance: raw IBZ == Mode B2 IBZ == Full-BZ for spherical t.
    let bz_raw = BrillouinZoneTau::new(
        cell.clone(),
        fcc_cubic_ibz_kpoints(4).expect("4^3 IBZ"),
        lmax,
    )
    .expect("raw");
    let bz_b2 = BrillouinZoneTau::new_fcc_cubic_ibz(cell.clone(), 4, lmax).expect("B2");
    let bz_fbz = BrillouinZoneTau::from_monkhorst_pack(cell.clone(), [4, 4, 4], [0.0; 3], lmax)
        .expect("FBZ");

    let t_sph = SiteTMatrix::from_spherical_l(&[
        Complex64::new(-0.11, -0.05),
        Complex64::new(-0.24, -0.18),
        Complex64::new(0.08, -0.01),
    ])
    .expect("spherical t");
    let z = ComplexEnergy::retarded_ha(0.35, 0.05).expect("z");
    let tau_raw = bz_raw.integrate_tau(z, &t_sph).expect("raw tau");
    let tau_b2 = bz_b2.integrate_tau(z, &t_sph).expect("b2 tau");
    let tau_fbz = bz_fbz.integrate_tau(z, &t_sph).expect("fbz tau");
    let lmmax = lmmax_for(lmax);

    for l in 0..=lmax {
        let mut tr_raw = Complex64::new(0.0, 0.0);
        let mut tr_b2 = Complex64::new(0.0, 0.0);
        let mut tr_fbz = Complex64::new(0.0, 0.0);
        for idx in (l * l)..((l + 1) * (l + 1)) {
            tr_raw += tau_raw[idx * lmmax + idx];
            tr_b2 += tau_b2[idx * lmmax + idx];
            tr_fbz += tau_fbz[idx * lmmax + idx];
        }
        assert!((tr_raw - tr_b2).norm() < 1e-14);
        assert!((tr_b2 - tr_fbz).norm() < 1e-14);
    }

    // 2. Contour-worker bit-for-bit identity (contour_workers = 1 vs 4) on binary CPA with Mode B2.
    let n_r = 65;
    let r_min = 1e-4_f64;
    let ratio = (r_ws / r_min).powf(1.0 / ((n_r - 1) as f64));
    let r_bohr: Vec<f64> = (0..n_r)
        .map(|i| {
            if i + 1 == n_r {
                r_ws
            } else {
                r_min * ratio.powi(i)
            }
        })
        .collect();
    let make_pot = |z_nuc: f64, kappa_scr: f64| -> SphericalMuffinTinPotential {
        let v_edge = -(z_nuc / r_ws) * (-kappa_scr * r_ws).exp();
        let v_ha: Vec<f64> = r_bohr
            .iter()
            .map(|&r| -(z_nuc / r) * (-kappa_scr * r).exp() - v_edge)
            .collect();
        SphericalMuffinTinPotential::new(r_bohr.clone(), v_ha, lmax).expect("valid potential")
    };
    let pots = vec![make_pot(13.0, 1.4), make_pot(14.0, 1.55)];
    let z_atoms = [13.0, 14.0];
    let labels = vec!["A".to_string(), "B".to_string()];
    let concs = [0.5, 0.5];
    let conventions = KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed)
        .expect("conventions");
    let contour = build_semicircular_contour(
        KkrContourConfig {
            e_bot_ha: -0.25,
            n_points: 8,
            min_imag_ha: 0.02,
        },
        0.35,
    )
    .expect("contour");
    let cpa_cfg = CpaConfig {
        max_iterations: 200,
        tolerance: 1e-8,
        mixing_alpha: 0.5,
        check_causality: false,
    };

    let eval_w1 = evaluate_contour_valence_charge_with_workers(
        conventions,
        &bz_b2,
        &pots,
        &z_atoms,
        &labels,
        &concs,
        &contour,
        &cpa_cfg,
        ValenceRelativityMode::NonRelativistic,
        1,
        1,
    )
    .expect("w=1");
    let eval_w4 = evaluate_contour_valence_charge_with_workers(
        conventions,
        &bz_b2,
        &pots,
        &z_atoms,
        &labels,
        &concs,
        &contour,
        &cpa_cfg,
        ValenceRelativityMode::NonRelativistic,
        1,
        4,
    )
    .expect("w=4");

    assert_eq!(
        eval_w1.total_valence_electrons.to_bits(),
        eval_w4.total_valence_electrons.to_bits()
    );
    for (c1, c4) in eval_w1.components.iter().zip(eval_w4.components.iter()) {
        assert_eq!(
            c1.valence_electrons.to_bits(),
            c4.valence_electrons.to_bits()
        );
        assert_eq!(
            c1.band_energy_rel_ha.to_bits(),
            c4.band_energy_rel_ha.to_bits()
        );
        for (&n1, &n4) in c1.n_val_r.iter().zip(c4.n_val_r.iter()) {
            assert_eq!(n1.to_bits(), n4.to_bits());
        }
    }
}

/// Frozen iter-2 `Ag50Pd50_a402` (`a = 7.5967 Bohr`, `lmax = 4`, `E_F = 0.5267625512456608 Ha`)
/// contour-node state extracted from an isolated fixed-state discriminator diagnostic
/// (`ag50pd50_fixed_state_discriminator_report.json`) derived from an iter-1 diagnostic checkpoint.
struct FrozenAg50Pd50Node {
    node_idx: usize,
    z_eff_re_ha: f64,
    z_eff_im_ha: f64,
    t_ag_l: [(f64, f64); 5],
    t_pd_l: [(f64, f64); 5],
    raw_ibz_expected_t_diff: Option<f64>,
}

const FROZEN_AG50PD50_NODES: [FrozenAg50Pd50Node; 4] = [
    FrozenAg50Pd50Node {
        node_idx: 29,
        z_eff_re_ha: 0.5261751070511228,
        z_eff_im_ha: 0.021487042598576003,
        t_ag_l: [
            (-0.1137394253634036, -0.006785081916745906),
            (-0.247228990385341, -0.18530482879243515),
            (-0.028431554926914487, -0.0034226063256726467),
            (-0.030386452906687445, -0.005518385315983006),
            (-0.0015339610731636797, -0.00022270668035384082),
        ],
        t_pd_l: [
            (0.1458261687626349, -0.03959000577373171),
            (0.007336672618766466, 0.0005949397862343919),
            (0.08334336963601209, -0.012495763531191624),
            (-0.007094846964722057, -0.0010404397784539532),
            (1.2611909696235489e-5, -5.226045615416416e-6),
        ],
        raw_ibz_expected_t_diff: Some(4.638546e-2),
    },
    FrozenAg50Pd50Node {
        node_idx: 30,
        z_eff_re_ha: 0.5266707417298249,
        z_eff_im_ha: 0.00877745351543224,
        t_ag_l: [
            (-0.10912945519696021, -0.01727246396854038),
            (-0.2416597796428118, -0.18871703852897462),
            (-0.02859667947657053, -0.0024043562892519313),
            (-0.030877485508567396, -0.003454895786427551),
            (-0.001548438358949715, -9.419879244071977e-5),
        ],
        t_pd_l: [
            (0.14293676718872048, -0.0428046605710335),
            (0.007376046056076774, 0.00017689307695070472),
            (0.08275484846508349, -0.013596713927915092),
            (-0.007169790270915237, -0.0004900200756194597),
            (1.1735900507000785e-5, -2.167729383191725e-6),
        ],
        raw_ibz_expected_t_diff: Some(4.572114e-2),
    },
    FrozenAg50Pd50Node {
        node_idx: 31,
        z_eff_re_ha: 0.5267663520319933,
        z_eff_im_ha: 0.001669271687790823,
        t_ag_l: [
            (-0.1065896976874329, -0.022957051589188534),
            (-0.2385787186215695, -0.19068303808677012),
            (-0.02868076256091924, -0.0018316774309434412),
            (-0.031082356545766247, -0.0022758496312445956),
            (-0.0015515618189946003, -2.1932583923820158e-5),
        ],
        t_pd_l: [
            (0.14134309019826072, -0.04454064148791264),
            (0.0073784823911346555, -5.691008269793701e-5),
            (0.08243193969327317, -0.014204253372540174),
            (-0.007190819852520291, -0.00017939093963285593),
            (1.1566024274186059e-5, -4.1367826307165166e-7),
        ],
        raw_ibz_expected_t_diff: Some(1.391156e-1),
    },
    FrozenAg50Pd50Node {
        node_idx: 16,
        z_eff_re_ha: 0.16782071347956545,
        z_eff_im_ha: 0.38726712276263675,
        t_ag_l: [
            (-0.9424820225364015, 1.222368770315605),
            (-0.5689835652037536, -0.3994267999807244),
            (0.02550437875914226, -0.026968916051031126),
            (0.018074312635966372, 0.00014406525655100665),
            (0.0004366641157979, 0.0008210410598155771),
        ],
        t_pd_l: [
            (0.13618012409429942, 0.33278195851020276),
            (0.005489437262328291, -0.024139743700941248),
            (0.08392759032575069, 0.10278942769241729),
            (0.0029630424297365883, 0.0018649188970668537),
            (-9.92169564355017e-5, -3.545814685017655e-5),
        ],
        raw_ibz_expected_t_diff: None,
    },
];

#[test]
#[ignore = "exact 20^3 frozen Ag50Pd50_a402 Mode B2 vs Direct Full-BZ regression; run with cargo test -p dft-physics --release --test kkr_cubic_ibz_mode_b2 -- --ignored --nocapture"]
fn frozen_ag50pd50_20x20x20_mode_b2_matches_direct_full_bz_and_reproduces_raw_ibz_split() {
    let cell = fcc_cell(7.5967);
    let lmax = 4;
    let lmmax = lmmax_for(lmax);
    let proj = CubicOhProjector::new(lmax).expect("lmax=4 O_h projector");

    let bz_raw = BrillouinZoneTau::new(
        cell.clone(),
        fcc_cubic_ibz_kpoints(20).expect("20^3 IBZ"),
        lmax,
    )
    .expect("raw 20^3 IBZ");
    let bz_b2 = BrillouinZoneTau::new_fcc_cubic_ibz(cell.clone(), 20, lmax).expect("Mode B2 IBZ");
    let bz_fbz = BrillouinZoneTau::from_monkhorst_pack(cell, [20, 20, 20], [0.0; 3], lmax)
        .expect("Direct Full-BZ 8000");

    assert_eq!(bz_raw.kpoints().len(), 256);
    assert_eq!(bz_b2.kpoints().len(), 256);
    assert_eq!(bz_fbz.kpoints().len(), 8000);

    let contour_cpa_cfg = CpaConfig {
        max_iterations: 200,
        tolerance: 1e-8,
        mixing_alpha: 0.5,
        check_causality: false,
    };
    let dual_cfg = CpaDualStartConfig {
        dual_start_check: true,
        dual_start_tol: 1e-6,
    };

    for node in &FROZEN_AG50PD50_NODES {
        let z_eff =
            ComplexEnergy::retarded_ha(node.z_eff_re_ha, node.z_eff_im_ha).expect("retarded z_eff");
        let t_ag: Vec<Complex64> = node
            .t_ag_l
            .iter()
            .map(|&(re, im)| Complex64::new(re, im))
            .collect();
        let t_pd: Vec<Complex64> = node
            .t_pd_l
            .iter()
            .map(|&(re, im)| Complex64::new(re, im))
            .collect();
        let comps = vec![
            CpaComponent::new(
                "Ag",
                0.5,
                SiteTMatrix::from_spherical_l(&t_ag).expect("t_Ag"),
            )
            .expect("Ag comp"),
            CpaComponent::new(
                "Pd",
                0.5,
                SiteTMatrix::from_spherical_l(&t_pd).expect("t_Pd"),
            )
            .expect("Pd comp"),
        ];
        let t_ata = average_t_matrix(&comps).expect("ATA");
        let t_vca = vca_t_matrix(&comps).expect("VCA");

        // 1. Immutable negative control: raw unsymmetrized 20^3 fcc_oh IBZ reproduces the exact
        //    CpaNonUniqueSolution branch split on Nodes 29, 30, 31.
        let raw_res = solve_cpa_with_dual_start(z_eff, &comps, &bz_raw, &contour_cpa_cfg, dual_cfg);
        if let Some(expected_t_diff) = node.raw_ibz_expected_t_diff {
            match raw_res {
                Err(KkrError::CpaNonUniqueSolution {
                    t_diff_inf,
                    tau_diff_inf,
                    tolerance,
                }) => {
                    assert_eq!(tolerance, 1e-6);
                    let rel_err = (t_diff_inf - expected_t_diff).abs() / expected_t_diff;
                    assert!(
                        rel_err < 1e-3,
                        "Node {}: raw IBZ t_diff_inf={t_diff_inf:.6e} deviated from expected {expected_t_diff:.6e} (tau_diff={tau_diff_inf:.6e})",
                        node.node_idx
                    );
                }
                other => panic!(
                    "Node {}: expected raw unsymmetrized IBZ CpaNonUniqueSolution, got {:?}",
                    node.node_idx, other
                ),
            }
        } else {
            assert!(
                raw_res.is_ok(),
                "control Node {} expected to pass dual-start even under raw IBZ",
                node.node_idx
            );
        }

        // 2. Mode B2 (256 IBZ + P_Oh on both t_eff and tau_eff) passes untouched dual-start
        //    and matches Direct Full-BZ (8000 k-pts) to < 1e-13 on BOTH ATA and VCA starts.
        let b2_dual = solve_cpa_with_dual_start(z_eff, &comps, &bz_b2, &contour_cpa_cfg, dual_cfg)
            .expect("Mode B2 must pass untouched dual-start check");
        let fbz_dual =
            solve_cpa_with_dual_start(z_eff, &comps, &bz_fbz, &contour_cpa_cfg, dual_cfg)
                .expect("Direct Full-BZ must pass untouched dual-start check");

        let b2_ata = solve_cpa_from_initial(z_eff, &comps, &bz_b2, &contour_cpa_cfg, &t_ata)
            .expect("B2 ATA");
        let fbz_ata = solve_cpa_from_initial(z_eff, &comps, &bz_fbz, &contour_cpa_cfg, &t_ata)
            .expect("FBZ ATA");
        let b2_vca = solve_cpa_from_initial(z_eff, &comps, &bz_b2, &contour_cpa_cfg, &t_vca)
            .expect("B2 VCA");
        let fbz_vca = solve_cpa_from_initial(z_eff, &comps, &bz_fbz, &contour_cpa_cfg, &t_vca)
            .expect("FBZ VCA");

        assert_eq!(b2_ata.iterations, fbz_ata.iterations);
        assert_eq!(b2_vca.iterations, fbz_vca.iterations);

        let ata_t_err = max_abs_slice_diff(&b2_ata.t_eff.data, &fbz_ata.t_eff.data);
        let ata_tau_err = max_abs_slice_diff(&b2_ata.tau_eff, &fbz_ata.tau_eff);
        let vca_t_err = max_abs_slice_diff(&b2_vca.t_eff.data, &fbz_vca.t_eff.data);
        let vca_tau_err = max_abs_slice_diff(&b2_vca.tau_eff, &fbz_vca.tau_eff);
        let dual_t_err = max_abs_slice_diff(&b2_dual.t_eff.data, &fbz_dual.t_eff.data);
        let dual_tau_err = max_abs_slice_diff(&b2_dual.tau_eff, &fbz_dual.tau_eff);

        assert!(
            ata_t_err < 1e-13
                && ata_tau_err < 1e-13
                && vca_t_err < 1e-13
                && vca_tau_err < 1e-13
                && dual_t_err < 1e-13
                && dual_tau_err < 1e-13,
            "Node {}: Mode B2 vs Direct Full-BZ exceeded 1e-13: ata_t={ata_t_err:.3e}, ata_tau={ata_tau_err:.3e}, vca_t={vca_t_err:.3e}, vca_tau={vca_tau_err:.3e}",
            node.node_idx
        );

        let asym_t = proj
            .asymmetry_inf_norm_dmatrix(&row_major_to_dmatrix(&b2_ata.t_eff.data, lmmax))
            .expect("asym t");
        let asym_tau = proj
            .asymmetry_inf_norm_dmatrix(&row_major_to_dmatrix(&b2_ata.tau_eff, lmmax))
            .expect("asym tau");
        assert!(
            asym_t < 1e-13 && asym_tau < 1e-13,
            "Node {}: Mode B2 O_h asymmetry too large: t={asym_t:.3e}, tau={asym_tau:.3e}",
            node.node_idx
        );

        println!(
            "Node {:2}: B2 vs Full-BZ PASS (ata_it={}, vca_it={}, ata_t={:.2e}, ata_tau={:.2e}, vca_t={:.2e}, vca_tau={:.2e})",
            node.node_idx,
            b2_ata.iterations,
            b2_vca.iterations,
            ata_t_err,
            ata_tau_err,
            vca_t_err,
            vca_tau_err
        );
    }
}
