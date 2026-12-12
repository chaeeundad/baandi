//! Independent Phase 1 VDD regression suite for Stage 4D-3D scoped 3D
//! self-consistent open-boundary Poisson–NEGF coupling
//! (`dft_engine::negf_poisson_3d`, model `"tight_binding_poisson_negf_3d_model"`).
//!
//! Covers:
//! 1. Genuinely asymmetric 7-orbital stepped/tapered 3D junction with Löwdin
//!    orthonormalized interior basis orbitals, non-unit permittivity (`eps_r = 3.4`),
//!    off-center external background charge `rho_ext`, controlled Dirichlet boundary
//!    potentials across `V in {+0.20, +0.45, -0.35} Ha` and
//!    `alpha_V in {0.15, 0.50, 0.85}`, bias-split gauge invariance, and genuine
//!    rectification (`|I(+0.35) + I(-0.35)| > 1e-3`).
//! 2. Full-junction `z`-mirror covariance (`L <-> R`, `k -> nz - 1 - k`, `V -> -V`,
//!    `alpha_V -> 1 - alpha_V`) plus independent final Poisson re-solve and
//!    projected-`Delta H` fixed-point residual audit.
//! 3. Controlled `eta`-reduction ladder (`1e-4, 1e-6, 1e-8, 1e-10, 1e-11`) auditing
//!    quantitative `O(eta)` scaling of Meir–Wingreen signed-terminal continuity and
//!    interior bond-current divergence separately from machine-precision `eta`-invariant
//!    discrete Gauss-law flux balance, charge deposition, and transmission reciprocity.
//! 4. Separation of `O(eta)` numerical broadening leakage from genuine physical
//!    third-bath (`Gamma_3 = 0.08 Ha`) current imbalance, matched against an
//!    independent 4th-order composite Simpson analytic oracle.
//! 5. Independent zero-temperature Christen–Büttiker wide-band single-orbital 3D
//!    charging oracle (`U_eff = 0.20 Ha/e` derived directly from unit 3D Poisson
//!    projection) verifying non-odd `+V/-V` rectification and mirror lead-swap symmetry.
//! 6. Fail-closed negative controls preserving structured `NegfPoisson3dError`
//!    variants without silent clamping.

use dft_engine::negf_poisson_3d::{
    BasisGridMap, BasisProjectionKind, MODEL_TAG, NegfPoisson3dConfig, NegfPoisson3dError,
    ReferenceDensityMatrix, bond_current_matrix_au, bond_cut_current_au,
    check_projected_potential_hermitian, integrate_signed_terminal_window,
    meir_wingreen_signed_influx_at_energy, solve_poisson_negf_3d,
};
use dft_negf::greens::{GreensError, adjoint, frobenius};
use dft_negf::keldysh_scf::{KeldyshSystem, WideBandSystem};
use dft_negf::landauer_iv::fermi_dirac;
use dft_negf::two_terminal::{Lead, SolverSettings, TwoTerminalSystem};
use dft_physics::mixed_poisson::{
    ChargeDensityGrid, DirichletZBoundary, MixedPoissonGrid, solve_mixed_poisson,
};
use dft_units::{Bohr, ElectrostaticPotentialHaPerE};
use faer::Mat;
use ndarray::Array3;
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

const ASYMMETRIC_EPS_R: f64 = 3.4;
const ASYMMETRIC_EF_HA: f64 = 0.05;
const ASYMMETRIC_KT_HA: f64 = 0.04;

struct AsymmetricFixture {
    system: TwoTerminalSystem,
    grid: MixedPoissonGrid,
    raw_orbitals: Vec<Array3<f64>>,
    basis_map: BasisGridMap,
    rho_ext: Array3<f64>,
}

fn tight_settings(eta: f64) -> SolverSettings {
    SolverSettings {
        eta,
        ..SolverSettings::default()
    }
}

fn min_periodic_delta(delta: f64, period: f64) -> f64 {
    let mut d = delta.rem_euclid(period);
    if d > 0.5 * period {
        d -= period;
    }
    d
}

fn sample_raw_interior_gaussian(
    grid: &MixedPoissonGrid,
    center_bohr: [f64; 3],
    sigma_bohr: f64,
) -> Array3<f64> {
    let [nx, ny, nz] = grid.dims();
    let [lx, ly] = grid.periodic_transverse_lengths_bohr().map(|b| b.0);
    let inv_two_sig2 = 0.5 / (sigma_bohr * sigma_bohr);
    let mut out = Array3::<f64>::zeros((nx, ny, nz));
    for i in 0..nx {
        let x = grid.x_bohr(i).unwrap().0;
        let dx = min_periodic_delta(x - center_bohr[0], lx);
        for j in 0..ny {
            let y = grid.y_bohr(j).unwrap().0;
            let dy = min_periodic_delta(y - center_bohr[1], ly);
            for k in 1..(nz - 1) {
                let z = grid.z_bohr(k).unwrap().0;
                let dz = z - center_bohr[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                out[[i, j, k]] = (-r2 * inv_two_sig2).exp();
            }
        }
    }
    out
}

fn max_normalized_raw_overlap(grid: &MixedPoissonGrid, raw: &[Array3<f64>]) -> f64 {
    let [nx, ny, nz] = grid.dims();
    let dv = grid.voxel_volume_bohr3();
    let norms: Vec<f64> = raw
        .iter()
        .map(|psi| {
            let mut s = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 1..(nz - 1) {
                        let v = psi[[i, j, k]];
                        s += v * v;
                    }
                }
            }
            (s * dv).sqrt()
        })
        .collect();
    let mut max_ov = 0.0_f64;
    for (a, (raw_a, &norm_a)) in raw.iter().zip(&norms).enumerate() {
        for (raw_b, &norm_b) in raw[(a + 1)..].iter().zip(&norms[(a + 1)..]) {
            let mut s = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 1..(nz - 1) {
                        s += raw_a[[i, j, k]] * raw_b[[i, j, k]];
                    }
                }
            }
            let corr = (s * dv / (norm_a * norm_b)).abs();
            max_ov = max_ov.max(corr);
        }
    }
    max_ov
}

fn reflect_array3_in_z(arr: &Array3<f64>) -> Array3<f64> {
    let shape = arr.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    Array3::from_shape_fn((nx, ny, nz), |(i, j, k)| arr[[i, j, nz - 1 - k]])
}

fn mirror_two_terminal_in_z(sys: &TwoTerminalSystem) -> TwoTerminalSystem {
    // Swapping L <-> R while keeping device orbital indices fixed requires
    // reversing lead hopping direction (`h01 -> h01^H`) and conjugating/transposing
    // the lead-device coupling blocks so Sigma_L^mir(z) == Sigma_R^orig(z) and
    // Sigma_R^mir(z) == Sigma_L^orig(z).
    TwoTerminalSystem {
        device: sys.device.clone(),
        left: Lead {
            h00: sys.right.h00.clone(),
            h01: adjoint(&sys.right.h01),
        },
        v_left_device: adjoint(&sys.v_device_right),
        right: Lead {
            h00: sys.left.h00.clone(),
            h01: adjoint(&sys.left.h01),
        },
        v_device_right: adjoint(&sys.v_left_device),
        energy_unit: sys.energy_unit.clone(),
    }
}

/// Build an independent, genuinely asymmetric 7-orbital stepped/tapered 3D junction:
/// - Sites {0, 1}: left contact layer coupled asymmetrically to a 2-channel left lead.
/// - Sites {2, 3, 4}: strictly interior tapered core (zero direct lead coupling).
/// - Sites {5, 6}: right contact layer coupled asymmetrically to a distinct 2-channel right lead.
/// - Non-coplanar 3D orbital centers with nontrivial spatial overlap, Löwdin-orthonormalized
///   on the interior planes of an exact unit-spacing `[8, 8, 13]` box (`[8, 8, 12]` Bohr).
/// - Off-center external background charge `rho_ext` localized in the interior.
fn build_asymmetric_stepped_7orb_fixture() -> AsymmetricFixture {
    let mut device = Mat::<C64>::zeros(7, 7);
    let onsite = [0.22, -0.08, 0.65, 0.24, -0.14, 0.12, -0.10];
    for (i, &e) in onsite.iter().enumerate() {
        device[(i, i)] = C64::new(e, 0.0);
    }
    let edges = [
        (0, 1, -0.24),
        (0, 2, -0.55),
        (1, 2, -0.28),
        (1, 3, -0.42),
        (0, 3, -0.18),
        (2, 3, -0.32),
        (2, 4, -0.25),
        (3, 4, -0.48),
        (3, 5, -0.22),
        (4, 5, -0.52),
        (4, 6, -0.40),
        (3, 6, -0.16),
        (5, 6, -0.20),
    ];
    for &(i, j, t) in &edges {
        device[(i, j)] = C64::new(t, 0.0);
        device[(j, i)] = C64::new(t, 0.0);
    }

    // Distinct asymmetric 2-channel semi-infinite leads with smooth wide bulk bands
    // spanning roughly [-2.3, +2.3] Ha so the full thermal bias window lies strictly
    // inside the propagating continuum for all tested biases and bias splits.
    let mut h00_left = Mat::<C64>::zeros(2, 2);
    h00_left[(0, 0)] = C64::new(0.06, 0.0);
    h00_left[(1, 1)] = C64::new(-0.04, 0.0);
    h00_left[(0, 1)] = C64::new(-0.25, 0.0);
    h00_left[(1, 0)] = C64::new(-0.25, 0.0);
    let mut h01_left = Mat::<C64>::zeros(2, 2);
    h01_left[(0, 0)] = C64::new(-1.30, 0.0);
    h01_left[(1, 1)] = C64::new(-1.20, 0.0);

    let mut h00_right = Mat::<C64>::zeros(2, 2);
    h00_right[(0, 0)] = C64::new(-0.08, 0.0);
    h00_right[(1, 1)] = C64::new(0.10, 0.0);
    h00_right[(0, 1)] = C64::new(-0.20, 0.0);
    h00_right[(1, 0)] = C64::new(-0.20, 0.0);
    let mut h01_right = Mat::<C64>::zeros(2, 2);
    h01_right[(0, 0)] = C64::new(-1.25, 0.0);
    h01_right[(1, 1)] = C64::new(-1.35, 0.0);

    let mut v_ld = Mat::<C64>::zeros(2, 7);
    v_ld[(0, 0)] = C64::new(-0.95, 0.0);
    v_ld[(1, 1)] = C64::new(-0.75, 0.0);
    v_ld[(0, 1)] = C64::new(-0.12, 0.0);

    let mut v_dr = Mat::<C64>::zeros(7, 2);
    v_dr[(5, 0)] = C64::new(-0.50, 0.0);
    v_dr[(6, 1)] = C64::new(-0.60, 0.0);

    let system = TwoTerminalSystem {
        device,
        left: Lead {
            h00: h00_left,
            h01: h01_left,
        },
        v_left_device: v_ld,
        right: Lead {
            h00: h00_right,
            h01: h01_right,
        },
        v_device_right: v_dr,
        energy_unit: "Ha".to_string(),
    };

    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [8, 8, 13]).unwrap();
    let centers = [
        [2.4, 2.2, 2.4],
        [5.6, 5.4, 2.8],
        [3.0, 5.0, 4.2],
        [4.8, 2.8, 4.6],
        [2.8, 3.4, 8.0],
        [2.4, 5.6, 9.2],
        [5.6, 2.4, 9.6],
    ];
    let sigmas = [1.20, 1.25, 1.30, 1.20, 1.30, 1.25, 1.15];
    let raw_orbitals: Vec<Array3<f64>> = centers
        .iter()
        .zip(sigmas.iter())
        .map(|(&c, &s)| sample_raw_interior_gaussian(&grid, c, s))
        .collect();
    let max_raw_ov = max_normalized_raw_overlap(&grid, &raw_orbitals);
    assert!(
        max_raw_ov > 0.25,
        "expected nontrivial raw orbital spatial overlap > 0.25, got {max_raw_ov:.4}"
    );
    let basis_map =
        BasisGridMap::from_lowdin_orthogonalized_real_orbitals(grid, &raw_orbitals).unwrap();
    assert_eq!(basis_map.kind(), BasisProjectionKind::OrthonormalOrbitals);
    assert!(basis_map.max_overlap_error() <= 1.0e-11);

    // Off-center interior external background charge density (strictly zero on k = 0, nz - 1).
    let [nx, ny, nz] = grid.dims();
    let [lx, ly] = grid.periodic_transverse_lengths_bohr().map(|b| b.0);
    let rho_ext = Array3::from_shape_fn((nx, ny, nz), |(i, j, k)| {
        if k == 0 || k == nz - 1 {
            return 0.0;
        }
        let x = grid.x_bohr(i).unwrap().0;
        let y = grid.y_bohr(j).unwrap().0;
        let z = grid.z_bohr(k).unwrap().0;
        let dx = min_periodic_delta(x - 2.6, lx);
        let dy = min_periodic_delta(y - 5.2, ly);
        let dz = z - 4.5;
        let r2 = dx * dx + dy * dy + dz * dz;
        0.014 * (-0.5 * r2 / 1.35).exp()
    });

    AsymmetricFixture {
        system,
        grid,
        raw_orbitals,
        basis_map,
        rho_ext,
    }
}

fn max_abs_diff_array3(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn max_abs_mat_diff(a: &Mat<C64>, b: &Mat<C64>) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).norm());
        }
    }
    m
}

fn offdiagonal_frobenius(m: &Mat<C64>) -> f64 {
    let mut sum_sq = 0.0_f64;
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            if i != j {
                sum_sq += m[(i, j)].norm_sqr();
            }
        }
    }
    sum_sq.sqrt()
}

fn build_uniform_1d_chain_ha(onsite: &[f64], t: f64) -> TwoTerminalSystem {
    let n = onsite.len();
    let mut device = Mat::<C64>::zeros(n, n);
    for (i, &e) in onsite.iter().enumerate() {
        device[(i, i)] = C64::new(e, 0.0);
        if i + 1 < n {
            device[(i, i + 1)] = C64::new(-t, 0.0);
            device[(i + 1, i)] = C64::new(-t, 0.0);
        }
    }
    let h00 = Mat::<C64>::zeros(1, 1);
    let mut h01 = Mat::<C64>::zeros(1, 1);
    h01[(0, 0)] = C64::new(-t, 0.0);
    let mut v_ld = Mat::<C64>::zeros(1, n);
    v_ld[(0, 0)] = C64::new(-t, 0.0);
    let mut v_dr = Mat::<C64>::zeros(n, 1);
    v_dr[(n - 1, 0)] = C64::new(-t, 0.0);

    TwoTerminalSystem {
        device,
        left: Lead {
            h00: h00.clone(),
            h01: h01.clone(),
        },
        v_left_device: v_ld,
        right: Lead { h00, h01 },
        v_device_right: v_dr,
        energy_unit: "Ha".to_string(),
    }
}

struct ChristenButtikerOracle {
    eps0: f64,
    gamma_l: f64,
    gamma_r: f64,
    mu_l: f64,
    mu_r: f64,
    v_ramp_proj: f64,
    u_eff: f64,
    n_ref: f64,
}

/// Independent zero-temperature Christen–Büttiker wide-band single-level oracle
/// (`T = 0`, `g_s = 1`, exact arctangent occupation and Landauer current).
fn christen_buttiker_t0_bisection(p: &ChristenButtikerOracle) -> (f64, f64, f64) {
    let gamma = p.gamma_l + p.gamma_r;
    let half_gamma = 0.5 * gamma;
    let occ_at = |e_star: f64| -> f64 {
        let nl = 0.5 + ((p.mu_l - e_star) / half_gamma).atan() / PI;
        let nr = 0.5 + ((p.mu_r - e_star) / half_gamma).atan() / PI;
        (p.gamma_l * nl + p.gamma_r * nr) / gamma
    };

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let e_star = p.eps0 + p.v_ramp_proj + p.u_eff * (mid - p.n_ref);
        if mid - occ_at(e_star) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let n_star = 0.5 * (lo + hi);
    let e_star = p.eps0 + p.v_ramp_proj + p.u_eff * (n_star - p.n_ref);
    let current_au = (1.0 / (2.0 * PI))
        * (2.0 * p.gamma_l * p.gamma_r / gamma)
        * (((p.mu_l - e_star) / half_gamma).atan() - ((p.mu_r - e_star) / half_gamma).atan());
    (n_star, e_star, current_au)
}

#[test]
fn asymmetric_7orb_biased_boundaries_gauge_invariance_and_rectification() {
    let fix = build_asymmetric_stepped_7orb_fixture();
    let settings = tight_settings(1.0e-11);
    let [nx, ny, nz] = fix.grid.dims();
    let alphas = [0.15_f64, 0.50, 0.85];

    for &bias in &[0.20_f64, 0.45, -0.35] {
        let mut results = Vec::with_capacity(alphas.len());
        for &alpha in &alphas {
            let mut cfg = NegfPoisson3dConfig::symmetric(
                ASYMMETRIC_EF_HA,
                bias,
                ASYMMETRIC_KT_HA,
                ASYMMETRIC_EPS_R,
            );
            cfg.bias_split = alpha;
            cfg.external_charge_e_per_bohr3 = Some(fix.rho_ext.clone());

            let res = solve_poisson_negf_3d(
                KeldyshSystem::TwoTerminal(&fix.system),
                &fix.basis_map,
                &cfg,
                &settings,
            )
            .unwrap();

            assert_eq!(res.model, MODEL_TAG);
            assert_eq!(
                res.projection_kind,
                BasisProjectionKind::OrthonormalOrbitals
            );
            assert!((res.relative_permittivity - ASYMMETRIC_EPS_R).abs() <= 1.0e-15);

            // Controlled Dirichlet boundary plane potentials:
            //   phi_L = -alpha_V * V,  phi_R = +(1 - alpha_V) * V
            //   U_el_L = +alpha_V * V, U_el_R = -(1 - alpha_V) * V
            let expected_phi_l = -alpha * bias;
            let expected_phi_r = (1.0 - alpha) * bias;
            let expected_v_l = alpha * bias;
            let expected_v_r = -(1.0 - alpha) * bias;
            assert!((res.v_left_ha.0 - expected_v_l).abs() <= 1.0e-14);
            assert!((res.v_right_ha.0 - expected_v_r).abs() <= 1.0e-14);

            let mut max_phi_bc_err = 0.0_f64;
            let mut max_u_bc_err = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    max_phi_bc_err = max_phi_bc_err
                        .max(
                            (res.electrostatic_potential_ha_per_e[[i, j, 0]] - expected_phi_l)
                                .abs(),
                        )
                        .max(
                            (res.electrostatic_potential_ha_per_e[[i, j, nz - 1]] - expected_phi_r)
                                .abs(),
                        );
                    max_u_bc_err = max_u_bc_err
                        .max((res.electron_potential_energy_ha[[i, j, 0]] - expected_v_l).abs())
                        .max(
                            (res.electron_potential_energy_ha[[i, j, nz - 1]] - expected_v_r).abs(),
                        );
                }
            }
            assert!(
                max_phi_bc_err <= 1.0e-14,
                "V={bias}, alpha={alpha}: Dirichlet phi boundary error={max_phi_bc_err:.3e}"
            );
            assert!(
                max_u_bc_err <= 1.0e-14,
                "V={bias}, alpha={alpha}: Dirichlet U_el boundary error={max_u_bc_err:.3e}"
            );

            // Nonzero Hermitian off-diagonal projection from Löwdin orthonormal orbitals.
            let offdiag = offdiagonal_frobenius(&res.projected_delta_h_ha);
            assert!(
                offdiag > 1.0e-4,
                "V={bias}, alpha={alpha}: expected nontrivial off-diagonal DeltaH, \
                 got {offdiag:.3e}"
            );
            check_projected_potential_hermitian(&res.projected_delta_h_ha, 1.0e-13).unwrap();
            assert!(res.delta_h_hermiticity_error_ha <= 1.0e-14);
            assert!(res.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-13);
            assert!(res.charge_deposition_error_e <= 1.0e-13);
            assert!(res.transmission_reciprocity_error_au <= 1.0e-12);
            assert!(res.signed_terminal_window_continuity_error_au <= 1.0e-9);
            assert!(res.max_interior_bond_divergence_au.unwrap() <= 1.0e-9);
            assert!(res.anchor_diff_frob <= 1.0e-9);

            results.push(res);
        }

        // Bias-split gauge invariance across alpha_V in {0.15, 0.50, 0.85}.
        let base = &results[0];
        for (idx, res) in results.iter().enumerate().skip(1) {
            let shift = (alphas[idx] - alphas[0]) * bias;
            let i_diff = (res.current_au - base.current_au).abs();
            let rho_diff = frobenius(&(&res.rho - &base.rho));
            let u_shifted = base.electron_potential_energy_ha.mapv(|v| v + shift);
            let u_diff = max_abs_diff_array3(&res.electron_potential_energy_ha, &u_shifted);
            let mut dh_expected = base.projected_delta_h_ha.clone();
            for a in 0..7 {
                dh_expected[(a, a)] += C64::new(shift, 0.0);
            }
            let dh_diff = frobenius(&(&res.projected_delta_h_ha - &dh_expected));

            assert!(
                i_diff <= 1.0e-9,
                "V={bias}, alpha={}: gauge I_diff={i_diff:.3e}",
                alphas[idx]
            );
            assert!(
                rho_diff <= 1.0e-9,
                "V={bias}, alpha={}: gauge rho_diff={rho_diff:.3e}",
                alphas[idx]
            );
            assert!(
                u_diff <= 1.0e-9,
                "V={bias}, alpha={}: gauge U_el diff={u_diff:.3e}",
                alphas[idx]
            );
            assert!(
                dh_diff <= 1.0e-9,
                "V={bias}, alpha={}: gauge DeltaH diff={dh_diff:.3e}",
                alphas[idx]
            );
        }
    }

    // Genuine asymmetry / rectification canary: bias flip alone must NOT force I to be odd.
    let mut cfg_pos =
        NegfPoisson3dConfig::symmetric(ASYMMETRIC_EF_HA, 0.35, ASYMMETRIC_KT_HA, ASYMMETRIC_EPS_R);
    cfg_pos.external_charge_e_per_bohr3 = Some(fix.rho_ext.clone());
    let mut cfg_neg = cfg_pos.clone();
    cfg_neg.bias_ha = -0.35;

    let res_pos = solve_poisson_negf_3d(
        KeldyshSystem::TwoTerminal(&fix.system),
        &fix.basis_map,
        &cfg_pos,
        &settings,
    )
    .unwrap();
    let res_neg = solve_poisson_negf_3d(
        KeldyshSystem::TwoTerminal(&fix.system),
        &fix.basis_map,
        &cfg_neg,
        &settings,
    )
    .unwrap();

    let rectification = (res_pos.current_au + res_neg.current_au).abs();
    assert!(
        res_pos.current_au > 1.0e-2,
        "expected positive current at +0.35 Ha"
    );
    assert!(
        res_neg.current_au < -1.0e-2,
        "expected negative current at -0.35 Ha"
    );
    assert!(
        rectification > 1.0e-3,
        "expected genuine rectification |I(+0.35) + I(-0.35)| > 1e-3, got {rectification:.3e} \
         (I(+0.35)={:.6}, I(-0.35)={:.6})",
        res_pos.current_au,
        res_neg.current_au
    );
    println!(
        "asymmetric_7orb_rectification: I(+0.35)={:+.6}, I(-0.35)={:+.6}, \
         |I(+)+I(-)|={rectification:.3e}",
        res_pos.current_au, res_neg.current_au
    );
}

#[test]
fn asymmetric_7orb_full_z_mirror_covariance_and_reprojection_audit() {
    let fix = build_asymmetric_stepped_7orb_fixture();
    let settings = tight_settings(1.0e-11);
    let bias = 0.35_f64;
    let alpha = 0.30_f64;

    let mut cfg_orig =
        NegfPoisson3dConfig::symmetric(ASYMMETRIC_EF_HA, bias, ASYMMETRIC_KT_HA, ASYMMETRIC_EPS_R);
    cfg_orig.bias_split = alpha;
    cfg_orig.quad_abs_tol = 1.0e-13;
    cfg_orig.quad_rel_tol = 1.0e-12;
    cfg_orig.max_quad_evals = 8192;
    cfg_orig.external_charge_e_per_bohr3 = Some(fix.rho_ext.clone());

    let res_orig = solve_poisson_negf_3d(
        KeldyshSystem::TwoTerminal(&fix.system),
        &fix.basis_map,
        &cfg_orig,
        &settings,
    )
    .unwrap();

    // Full-junction z-mirror: swap L <-> R, reflect basis orbitals & rho_ext in z
    // (k -> nz - 1 - k), flip V -> -V, and map alpha_V -> 1 - alpha_V.
    let sys_mir = mirror_two_terminal_in_z(&fix.system);
    let raw_mir: Vec<Array3<f64>> = fix.raw_orbitals.iter().map(reflect_array3_in_z).collect();
    let map_mir =
        BasisGridMap::from_lowdin_orthogonalized_real_orbitals(fix.grid, &raw_mir).unwrap();
    let rho_ext_mir = reflect_array3_in_z(&fix.rho_ext);

    let mut cfg_mir = cfg_orig.clone();
    cfg_mir.bias_ha = -bias;
    cfg_mir.bias_split = 1.0 - alpha;
    cfg_mir.external_charge_e_per_bohr3 = Some(rho_ext_mir.clone());

    let res_mir = solve_poisson_negf_3d(
        KeldyshSystem::TwoTerminal(&sys_mir),
        &map_mir,
        &cfg_mir,
        &settings,
    )
    .unwrap();

    let eta_leak_budget = 10.0
        * (res_orig.signed_terminal_window_continuity_error_au
            + res_mir.signed_terminal_window_continuity_error_au)
        + 1.0e-9;

    // 1. Swapped signed terminal influxes (I_L^mir == I_R^orig, I_R^mir == I_L^orig).
    let il_swap_diff =
        (res_mir.signed_terminal_window_left_au - res_orig.signed_terminal_window_right_au).abs();
    let ir_swap_diff =
        (res_mir.signed_terminal_window_right_au - res_orig.signed_terminal_window_left_au).abs();
    assert!(
        il_swap_diff <= eta_leak_budget,
        "z-mirror I_L^mir vs I_R^orig diff={il_swap_diff:.3e} > budget {eta_leak_budget:.3e}"
    );
    assert!(
        ir_swap_diff <= eta_leak_budget,
        "z-mirror I_R^mir vs I_L^orig diff={ir_swap_diff:.3e} > budget {eta_leak_budget:.3e}"
    );

    // 2. Reflected 3D potential U_el^mir(i, j, nz - 1 - k) == U_el^orig(i, j, k).
    let u_mir_reflected = reflect_array3_in_z(&res_mir.electron_potential_energy_ha);
    let u_mirror_diff =
        max_abs_diff_array3(&u_mir_reflected, &res_orig.electron_potential_energy_ha);
    assert!(
        u_mirror_diff <= 1.0e-9,
        "z-mirror potential reflection diff={u_mirror_diff:.3e}"
    );

    // 3. Matching basis density matrix rho^mir == rho^orig and projected Delta H.
    let rho_mirror_diff = frobenius(&(&res_mir.rho - &res_orig.rho));
    let dh_mirror_diff =
        frobenius(&(&res_mir.projected_delta_h_ha - &res_orig.projected_delta_h_ha));
    assert!(
        rho_mirror_diff <= 1.0e-9,
        "z-mirror rho diff={rho_mirror_diff:.3e}"
    );
    assert!(
        dh_mirror_diff <= 1.0e-9,
        "z-mirror DeltaH diff={dh_mirror_diff:.3e}"
    );

    // 4. Reversed Landauer current I^mir == -I^orig.
    let curr_mirror_diff = (res_mir.current_au + res_orig.current_au).abs();
    assert!(
        curr_mirror_diff <= 1.0e-9,
        "z-mirror current negation diff={curr_mirror_diff:.3e}"
    );

    // 5. Independent final Poisson re-solve & basis re-projection fixed-point audit
    //    on BOTH original and z-mirrored converged states.
    for (label, res, map, ext) in [
        ("orig", &res_orig, &fix.basis_map, &fix.rho_ext),
        ("mir", &res_mir, &map_mir, &rho_ext_mir),
    ] {
        let delta_rho = &res.rho - &res.reference_rho;
        let delta_ne = map
            .map_excess_electron_density(&delta_rho, res.spin_degeneracy)
            .unwrap();
        let net_rho = Array3::from_shape_fn(fix.grid.dims(), |idx| ext[idx] - delta_ne[idx]);
        let charge = ChargeDensityGrid::from_net_charge_e_per_bohr3(net_rho).unwrap();
        let bc =
            DirichletZBoundary::uniform_electron_energies(res.v_left_ha, res.v_right_ha).unwrap();
        let psol = solve_mixed_poisson(fix.grid, ASYMMETRIC_EPS_R, &charge, &bc).unwrap();
        let u_re = psol.electron_potential_energy_ha();
        let u_check_diff = max_abs_diff_array3(&u_re, &res.electron_potential_energy_ha);
        assert!(
            u_check_diff <= 1.0e-12,
            "{label}: independent Poisson re-solve U_el diff={u_check_diff:.3e}"
        );
        let dh_reproj = map.project_electron_potential(&u_re).unwrap();
        let reproj_residual = max_abs_mat_diff(&dh_reproj, &res.projected_delta_h_ha);
        assert!(
            reproj_residual <= cfg_orig.tol_scf_ha,
            "{label}: independent projected-H fixed-point residual={reproj_residual:.3e} \
             > tol {:.3e}",
            cfg_orig.tol_scf_ha
        );
    }

    println!(
        "z_mirror_covariance: I_L_swap={il_swap_diff:.3e}, I_R_swap={ir_swap_diff:.3e}, \
         U_diff={u_mirror_diff:.3e}, rho_diff={rho_mirror_diff:.3e}, I_neg={curr_mirror_diff:.3e}"
    );
}

#[test]
fn asymmetric_7orb_eta_reduction_ladder_scaling_and_invariants() {
    let fix = build_asymmetric_stepped_7orb_fixture();
    let etas = [1.0e-4_f64, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-11];

    let mut mw_errs = Vec::with_capacity(etas.len());
    let mut bond_divs = Vec::with_capacity(etas.len());
    let mut cut_diffs = Vec::with_capacity(etas.len());

    for &eta in &etas {
        let settings = tight_settings(eta);
        let mut cfg = NegfPoisson3dConfig::symmetric(
            ASYMMETRIC_EF_HA,
            0.40,
            ASYMMETRIC_KT_HA,
            ASYMMETRIC_EPS_R,
        );
        cfg.bias_split = 0.30;
        cfg.external_charge_e_per_bohr3 = Some(fix.rho_ext.clone());
        // Tighten bias-window quadrature so fine-eta (1e-11) O(eta) residuals are cleanly resolved.
        cfg.quad_abs_tol = 1.0e-13;
        cfg.quad_rel_tol = 1.0e-12;
        cfg.max_quad_evals = 8192;
        // Dual-anchor discrepancy scales as O(eta); scale fail-closed audit gate accordingly.
        cfg.anchor_tol = Some((1.0e-9_f64).max(2.0e2 * eta));

        let res = solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&fix.system),
            &fix.basis_map,
            &cfg,
            &settings,
        )
        .unwrap();

        let mw_err = res.signed_terminal_window_continuity_error_au;
        let bond_div = res.max_interior_bond_divergence_au.unwrap();
        let gauss_err = res.poisson_diagnostics.gauss_flux_balance_error;
        let q_dep_err = res.charge_deposition_error_e;
        let t_recip_err = res.transmission_reciprocity_error_au;

        let h_star = &fix.system.device + &res.projected_delta_h_ha;
        let bonds = bond_current_matrix_au(&h_star, &res.rho, res.spin_degeneracy);
        let cut_l = bond_cut_current_au(&bonds, &[0, 1]);
        let cut_r = bond_cut_current_au(&bonds, &[0, 1, 2, 3, 4]);
        let cut_diff = (cut_l - cut_r).abs();

        // Separate eta-independent machine-precision conservation invariants at EVERY eta.
        assert!(
            gauss_err <= 1.0e-14,
            "eta={eta:.0e}: discrete Gauss-law flux balance error={gauss_err:.3e} > 1e-14"
        );
        assert!(
            q_dep_err <= 1.0e-14,
            "eta={eta:.0e}: basis-to-grid charge deposition error={q_dep_err:.3e} > 1e-14"
        );
        assert!(
            t_recip_err <= 1.0e-12,
            "eta={eta:.0e}: transmission reciprocity error={t_recip_err:.3e} > 1e-12"
        );
        assert!(mw_err > 0.0 && mw_err.is_finite());
        assert!(bond_div > 0.0 && bond_div.is_finite());

        if eta <= 1.0e-10 {
            assert!(
                cut_diff <= 1.0e-9,
                "eta={eta:.0e}: dual-cut bond mismatch |cut_L - cut_R|={cut_diff:.3e}"
            );
            assert!(
                (cut_l - res.current_au).abs() <= 1.0e-9,
                "eta={eta:.0e}: cut_L vs I_landauer mismatch={:.3e}",
                (cut_l - res.current_au).abs()
            );
            assert!(
                (cut_r - res.current_au).abs() <= 1.0e-9,
                "eta={eta:.0e}: cut_R vs I_landauer mismatch={:.3e}",
                (cut_r - res.current_au).abs()
            );
            assert!(
                (res.signed_terminal_window_left_au - res.current_au).abs() <= 1.0e-9,
                "eta={eta:.0e}: I_L vs I_landauer mismatch={:.3e}",
                (res.signed_terminal_window_left_au - res.current_au).abs()
            );
            assert!(
                (res.signed_terminal_window_right_au + res.current_au).abs() <= 1.0e-9,
                "eta={eta:.0e}: I_R vs -I_landauer mismatch={:.3e}",
                (res.signed_terminal_window_right_au + res.current_au).abs()
            );
        }

        println!(
            "eta_ladder eta={eta:.0e}: mw_err={mw_err:.3e} (mw/eta={:.4}), \
             bond_div={bond_div:.3e} (div/eta={:.4}), cut_L={cut_l:.6}, cut_R={cut_r:.6}, \
             I={:.6}, gauss={gauss_err:.2e}, q_dep={q_dep_err:.2e}, t_recip={t_recip_err:.2e}",
            mw_err / eta,
            bond_div / eta,
            res.current_au
        );

        mw_errs.push(mw_err);
        bond_divs.push(bond_div);
        cut_diffs.push(cut_diff);
    }

    // Quantitative O(eta) scaling across 7 decades (1e-4 -> 1e-11):
    // Both mw_err / eta and bond_div / eta stay in a tight constant band (within 10%).
    let mw_scaled: Vec<f64> = mw_errs
        .iter()
        .zip(&etas)
        .map(|(&e, &eta)| e / eta)
        .collect();
    let bond_scaled: Vec<f64> = bond_divs
        .iter()
        .zip(&etas)
        .map(|(&d, &eta)| d / eta)
        .collect();

    let mw_min = mw_scaled.iter().copied().fold(f64::INFINITY, f64::min);
    let mw_max = mw_scaled.iter().copied().fold(0.0_f64, f64::max);
    let bond_min = bond_scaled.iter().copied().fold(f64::INFINITY, f64::min);
    let bond_max = bond_scaled.iter().copied().fold(0.0_f64, f64::max);

    assert!(
        mw_max / mw_min <= 1.10,
        "expected mw_cont_err / eta constant within 10% across 7 decades, got {mw_scaled:?}"
    );
    assert!(
        bond_max / bond_min <= 1.10,
        "expected bond_div / eta constant within 10% across 7 decades, got {bond_scaled:?}"
    );

    let eta_span_ratio = etas[0] / etas[etas.len() - 1];
    let mw_end_ratio = (mw_errs[0] / mw_errs[mw_errs.len() - 1]) / eta_span_ratio;
    let bond_end_ratio = (bond_divs[0] / bond_divs[bond_divs.len() - 1]) / eta_span_ratio;
    assert!(
        (0.90..=1.10).contains(&mw_end_ratio),
        "1e-4 -> 1e-11 mw_err ratio / eta_ratio = {mw_end_ratio:.4} outside [0.90, 1.10]"
    );
    assert!(
        (0.90..=1.10).contains(&bond_end_ratio),
        "1e-4 -> 1e-11 bond_div ratio / eta_ratio = {bond_end_ratio:.4} outside [0.90, 1.10]"
    );
    assert!(
        cut_diffs[0] / cut_diffs[cut_diffs.len() - 1] >= 1.0e5,
        "expected dual-cut discrepancy |cut_L - cut_R| to drop >= 1e5x across 1e-4 -> 1e-11, \
         got {cut_diffs:?}"
    );
}

#[test]
fn distinguish_eta_broadening_leakage_from_physical_third_bath_imbalance() {
    let etas = [1.0e-4_f64, 1.0e-6, 1.0e-8, 1.0e-10];
    let gamma_3 = 0.08_f64;
    let mu_l = 0.25_f64;
    let mu_r = -0.20_f64;
    let kt = 0.04_f64;
    let tail = 40.0_f64;

    // Part A: Wide-band single-level exact analytic Simpson oracle vs Gamma_3 = 0 control.
    let e0 = 0.12_f64;
    let gamma_l = 0.24_f64;
    let gamma_r = 0.14_f64;
    let wb = WideBandSystem::single_level(e0, gamma_l, gamma_r, "Ha");
    let mut g3_wb = Mat::<C64>::zeros(1, 1);
    g3_wb[(0, 0)] = C64::new(gamma_3, 0.0);

    // Independent 4th-order composite Simpson analytic oracle for the absorbed current.
    let gamma_tot = gamma_l + gamma_r + gamma_3;
    let e_lo = mu_l.min(mu_r) - tail * kt;
    let e_hi = mu_l.max(mu_r) + tail * kt;
    let n_steps = 8000_usize;
    let de = (e_hi - e_lo) / n_steps as f64;
    let integrand = |e: f64| -> f64 {
        let denom = (e - e0).powi(2) + (0.5 * gamma_tot).powi(2);
        let fl = fermi_dirac(e, mu_l, kt);
        let fr = fermi_dirac(e, mu_r, kt);
        (fl * gamma_l + fr * gamma_r) * gamma_3 / denom
    };
    let mut simpson = integrand(e_lo) + integrand(e_hi);
    for k in 1..n_steps {
        let e = e_lo + (k as f64) * de;
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        simpson += w * integrand(e);
    }
    let analytic_floor = simpson * (de / 3.0) / (2.0 * PI);
    assert!(analytic_floor > 1.0e-2);

    let mut wb_lossy_floors = Vec::with_capacity(etas.len());
    for &eta in &etas {
        let settings = tight_settings(eta);

        // Reciprocity is completely blind to third-bath leakage at every energy and eta.
        for &e_probe in &[-0.10_f64, 0.05, 0.12, 0.20] {
            let pt = meir_wingreen_signed_influx_at_energy(
                KeldyshSystem::WideBand(&wb),
                e_probe,
                mu_l,
                kt,
                mu_r,
                kt,
                Some(&g3_wb),
                &settings,
            )
            .unwrap();
            assert!(
                (pt.t_lr - pt.t_rl).abs() <= 1.0e-15,
                "wide-band reciprocity expected exact zero, got {:.3e}",
                (pt.t_lr - pt.t_rl).abs()
            );
        }

        let (il_clean, ir_clean) = integrate_signed_terminal_window(
            KeldyshSystem::WideBand(&wb),
            mu_l,
            kt,
            mu_r,
            kt,
            1,
            tail,
            1.0e-13,
            1.0e-11,
            8192,
            None,
            &settings,
        )
        .unwrap();
        assert!(
            (il_clean + ir_clean).abs() <= 1.0e-13,
            "wide-band lossless eta={eta:.0e}: expected machine-zero |I_L + I_R|, got {:.3e}",
            (il_clean + ir_clean).abs()
        );

        let (il_lossy, ir_lossy) = integrate_signed_terminal_window(
            KeldyshSystem::WideBand(&wb),
            mu_l,
            kt,
            mu_r,
            kt,
            1,
            tail,
            1.0e-13,
            1.0e-11,
            8192,
            Some(&g3_wb),
            &settings,
        )
        .unwrap();
        let floor = (il_lossy + ir_lossy).abs();
        assert!(
            (floor - analytic_floor).abs() <= 1.0e-10,
            "wide-band lossy eta={eta:.0e}: floor={floor:.12e} vs \
             Simpson oracle={analytic_floor:.12e}"
        );
        wb_lossy_floors.push(floor);
    }
    let wb_floor_ratio = wb_lossy_floors[0] / wb_lossy_floors[wb_lossy_floors.len() - 1];
    assert!(
        (0.98..=1.02).contains(&wb_floor_ratio),
        "wide-band lossy floor(1e-4)/floor(1e-10) = {wb_floor_ratio:.6} outside [0.98, 1.02]"
    );

    // Part B: Finite-bandwidth TwoTerminalSystem: lossless drops linearly O(eta) by >= 1e5x
    // while lossy (Gamma_3 = 0.08 Ha on interior site 1) saturates to an O(1) physical floor.
    let tt = build_uniform_1d_chain_ha(&[0.10, 0.22, -0.05], 1.25);
    let mut g3_tt = Mat::<C64>::zeros(3, 3);
    g3_tt[(1, 1)] = C64::new(gamma_3, 0.0);

    let mut tt_clean_errs = Vec::with_capacity(etas.len());
    let mut tt_lossy_floors = Vec::with_capacity(etas.len());
    for &eta in &etas {
        let settings = tight_settings(eta);
        let pt_tt = meir_wingreen_signed_influx_at_energy(
            KeldyshSystem::TwoTerminal(&tt),
            0.12,
            mu_l,
            kt,
            mu_r,
            kt,
            Some(&g3_tt),
            &settings,
        )
        .unwrap();
        assert!(
            (pt_tt.t_lr - pt_tt.t_rl).abs() <= 1.0e-14,
            "two-terminal lossy reciprocity expected zero, got {:.3e}",
            (pt_tt.t_lr - pt_tt.t_rl).abs()
        );

        let (il_c, ir_c) = integrate_signed_terminal_window(
            KeldyshSystem::TwoTerminal(&tt),
            mu_l,
            kt,
            mu_r,
            kt,
            1,
            tail,
            1.0e-13,
            1.0e-11,
            8192,
            None,
            &settings,
        )
        .unwrap();
        let (il_l, ir_l) = integrate_signed_terminal_window(
            KeldyshSystem::TwoTerminal(&tt),
            mu_l,
            kt,
            mu_r,
            kt,
            1,
            tail,
            1.0e-13,
            1.0e-11,
            8192,
            Some(&g3_tt),
            &settings,
        )
        .unwrap();
        tt_clean_errs.push((il_c + ir_c).abs());
        tt_lossy_floors.push((il_l + ir_l).abs());
    }

    let clean_drop = tt_clean_errs[0] / tt_clean_errs[tt_clean_errs.len() - 1];
    let tt_floor_ratio = tt_lossy_floors[0] / tt_lossy_floors[tt_lossy_floors.len() - 1];
    assert!(
        clean_drop >= 1.0e5,
        "two-terminal lossless |I_L + I_R| must drop >= 1e5x across 1e-4 -> 1e-10, \
         got {clean_drop:.3e} ({tt_clean_errs:?})"
    );
    assert!(
        tt_lossy_floors[tt_lossy_floors.len() - 1] > 5.0e-3,
        "expected O(1) physical floor > 5e-3, got {:.3e}",
        tt_lossy_floors[tt_lossy_floors.len() - 1]
    );
    assert!(
        (0.98..=1.02).contains(&tt_floor_ratio),
        "two-terminal lossy floor(1e-4)/floor(1e-10) = {tt_floor_ratio:.6} outside [0.98, 1.02]"
    );
    println!(
        "eta_vs_physical_imbalance: wb_oracle={analytic_floor:.6e} (ratio={wb_floor_ratio:.6}), \
         tt_clean_drop={clean_drop:.3e}, tt_lossy_floor={:.6e} (ratio={tt_floor_ratio:.6})",
        tt_lossy_floors[tt_lossy_floors.len() - 1]
    );
}

#[test]
fn christen_buttiker_wide_band_single_orbital_3d_charging_oracle() {
    // Independent zero-temperature Christen & Büttiker (cond-mat/9604029) charging oracle:
    // T = 0, E_F = 0, g_s = 1, bare eps0 = 0.03 Ha, Gamma_L = 0.12 Ha, Gamma_R = 0.04 Ha,
    // n_ref = 0.3857997487800918 (exact T = 0 equilibrium occupation at V = 0).
    let eps0 = 0.03_f64;
    let gamma_l = 0.12_f64;
    let gamma_r = 0.04_f64;
    let n_ref = 0.385_799_748_780_091_8_f64;
    let n_eq_exact = 0.5 - (eps0 / (0.5 * (gamma_l + gamma_r))).atan() / PI;
    assert!((n_ref - n_eq_exact).abs() <= 1.0e-15);

    let target_u_eff = 0.20_f64;
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [8, 8, 13]).unwrap();
    let map =
        BasisGridMap::localized_gaussian_site_weights(grid, &[[4.0, 4.0, 6.0]], &[1.0]).unwrap();

    // Derive the fixture's actual 3D effective charging slope directly from a unit
    // 3D Poisson solve (rho = -w(r), grounded boundaries), then choose exact eps_r >= 1
    // so the verified 3D fixture has U_eff = 0.20 Ha/e.
    let mut unit_rho = Mat::<C64>::zeros(1, 1);
    unit_rho[(0, 0)] = C64::new(1.0, 0.0);
    let unit_ne = map.map_excess_electron_density(&unit_rho, 1).unwrap();
    let unit_charge = ChargeDensityGrid::from_electron_density_delta(&unit_ne).unwrap();
    let grounded = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.0),
        ElectrostaticPotentialHaPerE(0.0),
    )
    .unwrap();
    let vac_sol = solve_mixed_poisson(grid, 1.0, &unit_charge, &grounded).unwrap();
    let u_eff_vac = map
        .project_electron_potential(&vac_sol.electron_potential_energy_ha())
        .unwrap()[(0, 0)]
        .re;
    assert!(
        u_eff_vac > target_u_eff,
        "expected U_eff_vac > 0.20, got {u_eff_vac}"
    );

    let eps_r = u_eff_vac / target_u_eff;
    assert!(eps_r >= 1.0);
    let scaled_sol = solve_mixed_poisson(grid, eps_r, &unit_charge, &grounded).unwrap();
    let u_eff_measured = map
        .project_electron_potential(&scaled_sol.electron_potential_energy_ha())
        .unwrap()[(0, 0)]
        .re;
    assert!(
        (u_eff_measured - target_u_eff).abs() <= 1.0e-14,
        "verified 3D U_eff={u_eff_measured:.16e} != {target_u_eff:.16e}"
    );

    let wb = WideBandSystem::single_level(eps0, gamma_l, gamma_r, "Ha");
    let wb_swapped = WideBandSystem::single_level(eps0, gamma_r, gamma_l, "Ha");
    let mut ref_rho = Mat::<C64>::zeros(1, 1);
    ref_rho[(0, 0)] = C64::new(n_ref, 0.0);
    let settings = tight_settings(1.0e-11);

    let run_case = |sys: &WideBandSystem, bias: f64, alpha: f64| {
        let mut cfg = NegfPoisson3dConfig::symmetric(0.0, bias, 0.0, eps_r);
        cfg.bias_split = alpha;
        cfg.spin_degeneracy = 1;
        cfg.reference_density = ReferenceDensityMatrix::ExplicitSingleSpin(ref_rho.clone());
        solve_poisson_negf_3d(KeldyshSystem::WideBand(sys), &map, &cfg, &settings).unwrap()
    };

    // 1. V = +0.08 Ha (alpha = 0.5 and alpha = 0.25 gauge check).
    let res_pos = run_case(&wb, 0.08, 0.5);
    let res_pos_alpha = run_case(&wb, 0.08, 0.25);
    let (n_pos_ref, _, i_pos_bisect) = christen_buttiker_t0_bisection(&ChristenButtikerOracle {
        eps0,
        gamma_l,
        gamma_r,
        mu_l: 0.04,
        mu_r: -0.04,
        v_ramp_proj: 0.0,
        u_eff: u_eff_measured,
        n_ref,
    });
    let i_pos_expected = 0.007_488_019_778_216_f64;

    assert_eq!(res_pos.ozaki_poles_used, 0);
    assert!((res_pos.occupations[0] - n_pos_ref).abs() <= 1.0e-10);
    assert!((res_pos.current_au - i_pos_bisect).abs() <= 1.0e-10);
    assert!(
        (res_pos.current_au - i_pos_expected).abs() <= 1.0e-10,
        "I(+0.08)={:.15} vs expected {i_pos_expected:.15}",
        res_pos.current_au
    );
    assert!((res_pos_alpha.current_au - res_pos.current_au).abs() <= 1.0e-10);
    assert!(res_pos.poisson_diagnostics.gauss_flux_balance_error <= 1.0e-14);
    assert!(res_pos.charge_deposition_error_e <= 1.0e-14);
    assert!(res_pos.signed_terminal_window_continuity_error_au <= 1.0e-12);

    // 2. V = -0.08 Ha (same leads -> non-odd rectification!).
    let res_neg = run_case(&wb, -0.08, 0.5);
    let (n_neg_ref, _, i_neg_bisect) = christen_buttiker_t0_bisection(&ChristenButtikerOracle {
        eps0,
        gamma_l,
        gamma_r,
        mu_l: -0.04,
        mu_r: 0.04,
        v_ramp_proj: 0.0,
        u_eff: u_eff_measured,
        n_ref,
    });
    let i_neg_expected = -0.008_334_612_478_072_f64;

    assert!((res_neg.occupations[0] - n_neg_ref).abs() <= 1.0e-10);
    assert!((res_neg.current_au - i_neg_bisect).abs() <= 1.0e-10);
    assert!(
        (res_neg.current_au - i_neg_expected).abs() <= 1.0e-10,
        "I(-0.08)={:.15} vs expected {i_neg_expected:.15}",
        res_neg.current_au
    );
    assert!(
        (res_pos.current_au + res_neg.current_au).abs() > 8.0e-4,
        "expected non-odd Christen-Büttiker rectification, got {:.3e}",
        (res_pos.current_au + res_neg.current_au).abs()
    );

    // 3. Mirror lead swap (Gamma_L <-> Gamma_R, V -> -V, alpha -> 1 - alpha): exact negation.
    let res_swap_sym = run_case(&wb_swapped, -0.08, 0.5);
    let res_swap_asym = run_case(&wb_swapped, -0.08, 0.75);
    for (label, res_swap) in [("alpha=0.5", &res_swap_sym), ("alpha=0.75", &res_swap_asym)] {
        assert!(
            (res_swap.current_au + i_pos_expected).abs() <= 1.0e-10,
            "{label}: swapped I(-0.08)={:.15} vs expected {:.15}",
            res_swap.current_au,
            -i_pos_expected
        );
        assert!(
            (res_swap.current_au + res_pos.current_au).abs() <= 1.0e-10,
            "{label}: mirror current negation mismatch"
        );
        assert!(
            (res_swap.occupations[0] - res_pos.occupations[0]).abs() <= 1.0e-10,
            "{label}: mirror occupation mismatch"
        );
    }

    println!(
        "christen_buttiker_3d: eps_r={eps_r:.6}, U_eff={u_eff_measured:.6}, \
         I(+0.08)={:+.15}, I(-0.08)={:+.15}, I_swap(-0.08)={:+.15}",
        res_pos.current_au, res_neg.current_au, res_swap_sym.current_au
    );
}

#[test]
fn fail_closed_negative_controls_preserve_structured_errors() {
    let fix = build_asymmetric_stepped_7orb_fixture();
    let settings = tight_settings(1.0e-11);
    let mut base_cfg =
        NegfPoisson3dConfig::symmetric(ASYMMETRIC_EF_HA, 0.45, ASYMMETRIC_KT_HA, ASYMMETRIC_EPS_R);
    base_cfg.external_charge_e_per_bohr3 = Some(fix.rho_ext.clone());

    // 1. Non-convergence (`max_iterations = 1`) fails closed with ScfNotConverged.
    let mut cfg_max1 = base_cfg.clone();
    cfg_max1.max_iterations = 1;
    let err_scf = solve_poisson_negf_3d(
        KeldyshSystem::TwoTerminal(&fix.system),
        &fix.basis_map,
        &cfg_max1,
        &settings,
    )
    .unwrap_err();
    assert!(
        matches!(
            err_scf,
            NegfPoisson3dError::ScfNotConverged {
                iterations: 1,
                max_iterations: 1,
                last_residual,
                tolerance,
            } if last_residual.is_finite() && last_residual > tolerance
        ),
        "expected ScfNotConverged(1/1), got {err_scf:?}"
    );

    // 2. Boundary-plane support violations on both k = 0 and k = nz - 1 fail closed.
    let [nx, ny, nz] = fix.grid.dims();
    let mut left_bc_bad = Array3::<f64>::zeros((nx, ny, nz));
    left_bc_bad[[2, 3, 0]] = 1.0e-3;
    assert!(matches!(
        BasisGridMap::from_site_weights(fix.grid, vec![left_bc_bad]),
        Err(NegfPoisson3dError::BoundarySupportViolation {
            orbital: 0,
            max_abs,
            tolerance,
        }) if max_abs > tolerance
    ));

    let mut right_bc_orbitals = fix.raw_orbitals.clone();
    right_bc_orbitals[3][[4, 5, nz - 1]] = 2.5e-4;
    assert!(matches!(
        BasisGridMap::from_lowdin_orthogonalized_real_orbitals(fix.grid, &right_bc_orbitals),
        Err(NegfPoisson3dError::BoundarySupportViolation {
            orbital: 3,
            max_abs,
            tolerance,
        }) if max_abs > tolerance
    ));

    // 3. Non-Hermitian device block AND non-Hermitian left/right lead blocks fail closed.
    let mut nh_device = fix.system.clone();
    nh_device.device[(1, 3)] = C64::new(-0.42, 0.25);
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&nh_device),
            &fix.basis_map,
            &base_cfg,
            &settings
        ),
        Err(NegfPoisson3dError::Greens(GreensError::NotHermitian {
            relative_deviation,
            tolerance,
            ..
        })) if relative_deviation > tolerance
    ));

    let mut nh_left_lead = fix.system.clone();
    nh_left_lead.left.h00[(0, 1)] = C64::new(-0.25, 0.15);
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&nh_left_lead),
            &fix.basis_map,
            &base_cfg,
            &settings
        ),
        Err(NegfPoisson3dError::Greens(GreensError::NotHermitian {
            relative_deviation,
            tolerance,
            ..
        })) if relative_deviation > tolerance
    ));

    let mut nh_right_lead = fix.system.clone();
    nh_right_lead.right.h00[(1, 0)] = C64::new(-0.20, -0.18);
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&nh_right_lead),
            &fix.basis_map,
            &base_cfg,
            &settings
        ),
        Err(NegfPoisson3dError::Greens(GreensError::NotHermitian {
            relative_deviation,
            tolerance,
            ..
        })) if relative_deviation > tolerance
    ));

    // 4. Non-Hartree energy units ("eV") rejected fail-closed for both TwoTerminal and WideBand.
    let mut ev_tt = fix.system.clone();
    ev_tt.energy_unit = "eV".to_string();
    assert!(matches!(
        solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&ev_tt),
            &fix.basis_map,
            &base_cfg,
            &settings
        ),
        Err(NegfPoisson3dError::UnsupportedEnergyUnit { ref unit }) if unit == "eV"
    ));

    let wb_ev = WideBandSystem::single_level(0.1, 0.2, 0.2, "eV");
    let map_1 = BasisGridMap::localized_gaussian_site_weights(fix.grid, &[[4.0, 4.0, 6.0]], &[1.0])
        .unwrap();
    let cfg_1 = NegfPoisson3dConfig::symmetric(0.0, 0.2, 0.04, 2.0);
    assert!(matches!(
        solve_poisson_negf_3d(KeldyshSystem::WideBand(&wb_ev), &map_1, &cfg_1, &settings),
        Err(NegfPoisson3dError::UnsupportedEnergyUnit { ref unit }) if unit == "eV"
    ));

    // 5. Negative (and sub-vacuum) permittivity rejected fail-closed with no silent clamping.
    for &bad_eps_r in &[-2.5_f64, 0.0, 0.75] {
        let mut cfg_bad_eps = base_cfg.clone();
        cfg_bad_eps.relative_permittivity = bad_eps_r;
        let err_eps = solve_poisson_negf_3d(
            KeldyshSystem::TwoTerminal(&fix.system),
            &fix.basis_map,
            &cfg_bad_eps,
            &settings,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_eps,
                NegfPoisson3dError::InvalidParameter {
                    what: "relative_permittivity",
                    value,
                } if (value - bad_eps_r).abs() == 0.0
            ),
            "expected InvalidParameter(relative_permittivity={bad_eps_r}), got {err_eps:?}"
        );
    }

    println!("fail_closed_negative_controls: PASS (all structured error variants verified)");
}
