//! Phase 2a principal-layer transport verification suite (issue #222, ADR 0072).
//!
//! Structure:
//! - Development fixtures & gates (Fixtures A, B1, B2, C 4x4, D W=4,5,
//!   fail-closed validation & truncation controls, and independent wave-matching
//!   scattering-matrix oracle at eta = 0).
//! - Frozen holdout tests (`holdout_*`) defined in `docs/research/negf-phase2-design.md`
//!   before solver runs, evaluated separately after all development gates pass.

use dft_negf::greens::{self, GreensError, adjoint, frobenius};
use dft_negf::principal_layer::{
    DEFAULT_BLOCH_NK_SAMPLES, DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy,
    PrincipalLayerError, RealSpaceHamiltonian, TransportAxis, TransverseMesh,
    build_principal_layer, bulk_transmission, fold_transverse, folded_band_parity_error,
};
use dft_negf::two_terminal::{
    Lead, SolverSettings, TwoTerminalSystem, open_channels, transmission_at,
};
use faer::Mat;
use faer::linalg::solvers::Solve;
use num_complex::Complex64 as C64;

const HARTREE_IN_EV: f64 = 27.211_386_245_988;

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn scalar_mat(z: C64) -> Mat<C64> {
    Mat::from_fn(1, 1, |_, _| z)
}

/// Fixture A: owner-mandated 1D scalar chain (onsite = 0, t_1 = 1/2, t_2 = 1).
/// Unfolded dispersion: E(k) = cos(2pi k) + 2 cos(4pi k), 2 right-moving modes on (-2.0625, 1),
/// 1 right-moving mode on (1, 3), 0 outside. Exact n_PL = 2.
fn fixture_a_scalar_chain() -> RealSpaceHamiltonian {
    let blocks = vec![
        HoppingBlock {
            r: [-2, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(1.0, 0.0)),
        },
        HoppingBlock {
            r: [-1, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(0.5, 0.0)),
        },
        HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(0.0, 0.0)),
        },
        HoppingBlock {
            r: [1, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(0.5, 0.0)),
        },
        HoppingBlock {
            r: [2, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(1.0, 0.0)),
        },
    ];
    RealSpaceHamiltonian::new(1, blocks, "t")
}

/// Fixture B1: 1D 2-orbital complex chain with |R_t| = 2 and synthetic WS degeneracy g(+-2) = 2.
fn fixture_b1_complex_chain(phi: f64) -> RealSpaceHamiltonian {
    let h0 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => c(-0.2, 0.0),
        (0, 1) => C64::from_polar(0.15, phi),
        (1, 0) => C64::from_polar(0.15, -phi),
        (1, 1) => c(0.25, 0.0),
        _ => unreachable!(),
    });
    let h1 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => C64::from_polar(-0.6, 0.17),
        (0, 1) => c(0.0, 0.25),
        (1, 0) => c(0.0, -0.2),
        (1, 1) => C64::from_polar(-0.45, -0.11),
        _ => unreachable!(),
    });
    let h2 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => c(0.7, 0.0),
        (0, 1) => C64::from_polar(0.1, phi),
        (1, 0) => c(0.05, 0.0),
        (1, 1) => c(-0.5, 0.0),
        _ => unreachable!(),
    });
    let blocks = vec![
        HoppingBlock {
            r: [-2, 0, 0],
            degeneracy: 2,
            matrix: adjoint(&h2),
        },
        HoppingBlock {
            r: [-1, 0, 0],
            degeneracy: 1,
            matrix: adjoint(&h1),
        },
        HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: h0,
        },
        HoppingBlock {
            r: [1, 0, 0],
            degeneracy: 1,
            matrix: h1,
        },
        HoppingBlock {
            r: [2, 0, 0],
            degeneracy: 2,
            matrix: h2,
        },
    ];
    RealSpaceHamiltonian::new(2, blocks, "t")
}

/// Fixture B2: 1D 2-orbital complex chain with |R_t| = 3 and rank-1 H(+3) (singular H01).
fn fixture_b2_singular_h01_chain(phi: f64) -> RealSpaceHamiltonian {
    let h0 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => c(-0.2, 0.0),
        (0, 1) => C64::from_polar(0.15, phi),
        (1, 0) => C64::from_polar(0.15, -phi),
        (1, 1) => c(0.25, 0.0),
        _ => unreachable!(),
    });
    let h1 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => C64::from_polar(-0.6, 0.17),
        (0, 1) => c(0.0, 0.25),
        (1, 0) => c(0.0, -0.2),
        (1, 1) => C64::from_polar(-0.45, -0.11),
        _ => unreachable!(),
    });
    let h2 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => c(0.7, 0.0),
        (0, 1) => C64::from_polar(0.1, phi),
        (1, 0) => c(0.05, 0.0),
        (1, 1) => c(-0.5, 0.0),
        _ => unreachable!(),
    });
    let h3 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => C64::from_polar(0.3, phi),
        _ => c(0.0, 0.0),
    });
    let blocks = vec![
        HoppingBlock {
            r: [-3, 0, 0],
            degeneracy: 1,
            matrix: adjoint(&h3),
        },
        HoppingBlock {
            r: [-2, 0, 0],
            degeneracy: 1,
            matrix: adjoint(&h2),
        },
        HoppingBlock {
            r: [-1, 0, 0],
            degeneracy: 1,
            matrix: adjoint(&h1),
        },
        HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: h0,
        },
        HoppingBlock {
            r: [1, 0, 0],
            degeneracy: 1,
            matrix: h1,
        },
        HoppingBlock {
            r: [2, 0, 0],
            degeneracy: 1,
            matrix: h2,
        },
        HoppingBlock {
            r: [3, 0, 0],
            degeneracy: 1,
            matrix: h3,
        },
    ];
    RealSpaceHamiltonian::new(2, blocks, "t")
}

/// Fixture C: 3D conventional cubic fcc Al [001] 4-atom cell (Hartree units),
/// with 12 NN (t_nn = -0.04 Ha), 6 NNN (t_nnn = -0.008 Ha), and 6 second-shell
/// cubic-axis hoppings (t_2 = +0.004 Ha, giving n_PL = 2 with exact cubic symmetry).
fn fixture_c_fcc_al_001() -> RealSpaceHamiltonian {
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let t_nn = -0.04_f64;
    let t_nnn = -0.008_f64;
    let t_2 = 0.004_f64;
    let mut blocks = Vec::new();

    for r0 in -2_i32..=2 {
        for r1 in -2_i32..=2 {
            for r2 in -2_i32..=2 {
                let mut m = Mat::<C64>::zeros(4, 4);
                let mut nonzero = r0 == 0 && r1 == 0 && r2 == 0;
                for (i, bi) in basis.iter().enumerate() {
                    for (j, bj) in basis.iter().enumerate() {
                        let dx = (r0 as f64) + bj[0] - bi[0];
                        let dy = (r1 as f64) + bj[1] - bi[1];
                        let dz = (r2 as f64) + bj[2] - bi[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 - 0.5).abs() < 1e-9 {
                            m[(i, j)] += c(t_nn, 0.0);
                            nonzero = true;
                        } else if (d2 - 1.0).abs() < 1e-9 {
                            m[(i, j)] += c(t_nnn, 0.0);
                            nonzero = true;
                        } else if i == j && (d2 - 4.0).abs() < 1e-9 {
                            // Pure cubic-axis +-2a_0, +-2a_1, +-2a_2 shell.
                            m[(i, j)] += c(t_2, 0.0);
                            nonzero = true;
                        }
                    }
                }
                if nonzero {
                    blocks.push(HoppingBlock {
                        r: [r0, r1, r2],
                        degeneracy: 1,
                        matrix: m,
                    });
                }
            }
        }
    }
    RealSpaceHamiltonian::new(4, blocks, "Ha")
}

/// Fixture D: H-passivated armchair graphene nanoribbon (AGNR) of width `w` dimer lines
/// (n_orb = 2*w carbon p_z orbitals, transport along axis A0, primitive period 3 a_cc).
/// - `t1_ev = -2.7 eV` (nearest neighbor, |d|^2 = 1)
/// - `t_long_ev` optional longitudinal second-cell diagonal hopping
///   `H_long(R_0 = +-2) = t_long * I_{2W}` (per ADR 0072 §4 pre-run spec update:
///   `t_long = -0.05 eV` gives `|R_0| = 2 => n_PL = 2` while keeping `E = 0` deep
///   inside the `W = 4, 7` semiconducting gaps).
fn fixture_d_agnr(w: usize, t_long_ev: f64) -> RealSpaceHamiltonian {
    let n_orb = 2 * w;
    let sqrt3 = 3.0_f64.sqrt();
    let t1 = -2.7 / HARTREE_IN_EV;
    let t_long = t_long_ev / HARTREE_IN_EV;

    let mut pos = Vec::with_capacity(n_orb);
    for l in 0..w {
        let y = (l as f64) * 0.5 * sqrt3;
        if l % 2 == 0 {
            pos.push((0.0_f64, y));
            pos.push((1.0_f64, y));
        } else {
            pos.push((1.5_f64, y));
            pos.push((2.5_f64, y));
        }
    }

    let r_lim: i32 = if t_long_ev != 0.0 { 2 } else { 1 };
    let mut blocks = Vec::new();
    for rx in -r_lim..=r_lim {
        let mut m = Mat::<C64>::zeros(n_orb, n_orb);
        let mut nonzero = rx == 0;
        if rx.abs() <= 1 {
            for (i, &(xi, yi)) in pos.iter().enumerate() {
                for (j, &(xj, yj)) in pos.iter().enumerate() {
                    let dx = (rx as f64) * 3.0 + xj - xi;
                    let dy = yj - yi;
                    let d2 = dx * dx + dy * dy;
                    if (d2 - 1.0).abs() < 1e-8 {
                        m[(i, j)] += c(t1, 0.0);
                        nonzero = true;
                    }
                }
            }
        } else if rx.abs() == 2 && t_long != 0.0 {
            for i in 0..n_orb {
                m[(i, i)] = c(t_long, 0.0);
            }
            nonzero = true;
        }
        if nonzero {
            blocks.push(HoppingBlock {
                r: [rx, 0, 0],
                degeneracy: 1,
                matrix: m,
            });
        }
    }
    RealSpaceHamiltonian::new(n_orb, blocks, "Ha")
}

/// Independent same-H wave-matching scattering-matrix oracle at exact `eta = 0`
/// (requires invertible `h01`, distinct eigenvalues away from band edges).
/// Returns `(T_smatrix, R_smatrix, n_right_moving)`.
fn wave_matching_smatrix_oracle(sys: &TwoTerminalSystem, energy: f64) -> (f64, f64, usize) {
    let lead = &sys.left;
    let n = lead.h00.nrows();
    let nd = sys.device.nrows();
    assert_eq!(sys.right.h00.nrows(), n);

    let tinv = greens::checked_inverse("smatrix h01 inv", &lead.h01, 1e-10).unwrap();
    let e_minus_h00 = Mat::from_fn(n, n, |i, j| {
        (if i == j { c(energy, 0.0) } else { c(0.0, 0.0) }) - lead.h00[(i, j)]
    });
    let h01_adj = adjoint(&lead.h01);
    let b_left = -(&tinv * &h01_adj);
    let b_right = &tinv * &e_minus_h00;

    let comp = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => c(0.0, 0.0),
        (true, false) => {
            if j - n == i {
                c(1.0, 0.0)
            } else {
                c(0.0, 0.0)
            }
        }
        (false, true) => b_left[(i - n, j)],
        (false, false) => b_right[(i - n, j - n)],
    });
    let evd = comp.eigen().unwrap();
    let lam = evd.S().column_vector();
    let vecs = evd.U();

    let mut right_prop: Vec<(C64, Vec<C64>)> = Vec::new();
    let mut left_prop: Vec<(C64, Vec<C64>)> = Vec::new();
    let mut right_evan: Vec<(C64, Vec<C64>)> = Vec::new();
    let mut left_evan: Vec<(C64, Vec<C64>)> = Vec::new();

    for k in 0..2 * n {
        let l = lam[k];
        let mut u: Vec<C64> = (0..n).map(|r| vecs[(r, k)]).collect();
        let norm = u.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        for z in &mut u {
            *z /= norm;
        }
        if (l.norm() - 1.0).abs() < 1e-6 {
            // Propagating mode: compute velocity v = 2 Re(i l u^H H01 u) = i (l u^H H01 u - l* u^H H01^H u).
            let mut u_h01_u = c(0.0, 0.0);
            for i in 0..n {
                for j in 0..n {
                    u_h01_u += u[i].conj() * lead.h01[(i, j)] * u[j];
                }
            }
            let v = (c(0.0, 1.0) * (l * u_h01_u - l.conj() * u_h01_u.conj())).re;
            assert!(v.abs() > 1e-8, "band-edge mode in smatrix oracle: v={v}");
            let scale = v.abs().sqrt();
            for z in &mut u {
                *z /= scale;
            }
            if v > 0.0 {
                right_prop.push((l, u));
            } else {
                left_prop.push((l, u));
            }
        } else if l.norm() < 1.0 {
            right_evan.push((l, u));
        } else {
            left_evan.push((l, u));
        }
    }

    assert_eq!(right_prop.len(), left_prop.len());
    let n_prop = right_prop.len();
    let mut left_out: Vec<(C64, Vec<C64>)> = Vec::new();
    left_out.extend(left_prop.iter().cloned());
    left_out.extend(left_evan.iter().cloned());
    assert_eq!(left_out.len(), n);

    let mut right_out: Vec<(C64, Vec<C64>)> = Vec::new();
    right_out.extend(right_prop.iter().cloned());
    right_out.extend(right_evan.iter().cloned());
    assert_eq!(right_out.len(), n);

    if n_prop == 0 {
        return (0.0, 0.0, 0);
    }

    // Wave-matching unknowns: x = [r (n); psi_D (nd); t (n)], size 2n + nd.
    // Left surface cell n = -1: psi_{-1} = u_in + sum_m r_m u_Lm, psi_{-2} = l_in^{-1} u_in + sum_m r_m l_Lm^{-1} u_Lm
    // Right surface cell n = +1: psi_{+1} = sum_m t_m u_Rm, psi_{+2} = sum_m t_m l_Rm u_Rm
    // Equations:
    //   1) (H00 - E) psi_{-1} + H01^H psi_{-2} + V_LD psi_D = 0
    //   2) V_LD^H psi_{-1} + (H_D - E) psi_D + V_DR psi_{+1} = 0
    //   3) V_DR^H psi_D + (H00 - E) psi_{+1} + H01 psi_{+2} = 0
    let dim = 2 * n + nd;
    let h00_minus_e = Mat::from_fn(n, n, |i, j| {
        lead.h00[(i, j)] - if i == j { c(energy, 0.0) } else { c(0.0, 0.0) }
    });
    let hd_minus_e = Mat::from_fn(nd, nd, |i, j| {
        sys.device[(i, j)] - if i == j { c(energy, 0.0) } else { c(0.0, 0.0) }
    });
    let v_ld_adj = adjoint(&sys.v_left_device);
    let v_dr_adj = adjoint(&sys.v_device_right);

    let mut a = Mat::<C64>::zeros(dim, dim);
    // Block row 0 (cell -1): cols 0..n (r), cols n..n+nd (psi_D)
    for (col, (l, u)) in left_out.iter().enumerate() {
        let linv = c(1.0, 0.0) / *l;
        for i in 0..n {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += (h00_minus_e[(i, j)] + h01_adj[(i, j)] * linv) * uj;
            }
            a[(i, col)] = val;
        }
    }
    for i in 0..n {
        for j in 0..nd {
            a[(i, n + j)] = sys.v_left_device[(i, j)];
        }
    }
    // Block row 1 (device): cols 0..n (r), cols n..n+nd (psi_D), cols n+nd..dim (t)
    for (col, (_l, u)) in left_out.iter().enumerate() {
        for i in 0..nd {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += v_ld_adj[(i, j)] * uj;
            }
            a[(n + i, col)] = val;
        }
    }
    for i in 0..nd {
        for j in 0..nd {
            a[(n + i, n + j)] = hd_minus_e[(i, j)];
        }
    }
    for (col, (_l, u)) in right_out.iter().enumerate() {
        for i in 0..nd {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += sys.v_device_right[(i, j)] * uj;
            }
            a[(n + i, n + nd + col)] = val;
        }
    }
    // Block row 2 (cell +1): cols n..n+nd (psi_D), cols n+nd..dim (t)
    for i in 0..n {
        for j in 0..nd {
            a[(n + nd + i, n + j)] = v_dr_adj[(i, j)];
        }
    }
    for (col, (l, u)) in right_out.iter().enumerate() {
        for i in 0..n {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += (h00_minus_e[(i, j)] + lead.h01[(i, j)] * (*l)) * uj;
            }
            a[(n + nd + i, n + nd + col)] = val;
        }
    }

    let lu = a.partial_piv_lu();
    let mut total_t = 0.0_f64;
    let mut total_r = 0.0_f64;
    for (l_in, u_in) in &right_prop {
        let linv = c(1.0, 0.0) / *l_in;
        let mut rhs = Mat::<C64>::zeros(dim, 1);
        for i in 0..n {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u_in.iter().enumerate() {
                val += (h00_minus_e[(i, j)] + h01_adj[(i, j)] * linv) * uj;
            }
            rhs[(i, 0)] = -val;
        }
        for i in 0..nd {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u_in.iter().enumerate() {
                val += v_ld_adj[(i, j)] * uj;
            }
            rhs[(n + i, 0)] = -val;
        }
        let sol = lu.solve(&rhs);
        let mut r_sum = 0.0_f64;
        let mut t_sum = 0.0_f64;
        for m in 0..n_prop {
            r_sum += sol[(m, 0)].norm_sqr();
            t_sum += sol[(n + nd + m, 0)].norm_sqr();
        }
        assert!(
            (r_sum + t_sum - 1.0).abs() < 1e-10,
            "smatrix unitarity violated at E={energy}: R+T = {}",
            r_sum + t_sum
        );
        total_r += r_sum;
        total_t += t_sum;
    }

    (total_t, total_r, n_prop)
}

/// Minimum distance from `energy` to any local band extremum of an unfolded 1D chain
/// (sampled on `nk` periodic points), used to separate edge-adjacent points from the
/// frozen `>= 0.05` band-scale in-band/gap gates (ADR 0072 §4).
fn min_dist_to_band_extremum(
    chain: &dft_negf::principal_layer::Folded1DChain,
    energy: f64,
    nk: usize,
) -> f64 {
    let mut bands = Vec::with_capacity(nk);
    for j in 0..nk {
        let k = (j as f64) / (nk as f64);
        let h = chain.bloch_hamiltonian_1d(k).unwrap();
        bands.push(greens::hermitian_eigenvalues(&h).unwrap());
    }
    let mut best = f64::INFINITY;
    for j in 0..nk {
        let prev = &bands[(j + nk - 1) % nk];
        let next = &bands[(j + 1) % nk];
        for (b, &y1) in bands[j].iter().enumerate() {
            let y0 = prev[b];
            let y2 = next[b];
            if (y1 >= y0 && y1 >= y2) || (y1 <= y0 && y1 <= y2) {
                best = best.min((energy - y1).abs());
            }
        }
    }
    best
}

fn check_point_invariants(
    p: &dft_negf::two_terminal::TransmissionPoint,
    expected_channels: usize,
    trs_preserving: bool,
) {
    assert!(
        (p.transmission - expected_channels as f64).abs() <= 1e-6,
        "E = {}: T = {}, expected {}",
        p.energy,
        p.transmission,
        expected_channels
    );
    // Amendment 1 (docs/research/negf-phase2-design.md §8): TRS-preserving systems satisfy
    // |T_LR - T_RL| <= 1e-9; broken-TRS systems with E(k) != E(-k) have a physical O(eta)
    // dwell-time attenuation difference 2 n_PL eta |1/v_+ - 1/|v_-||, gated at <= 1e-6 at
    // eta = 1e-9 and checked explicitly for linear O(eta) convergence to 0 as eta -> 0.
    let rev_tol = if trs_preserving { 1e-9 } else { 1e-6 };
    assert!(
        (p.transmission - p.transmission_reverse).abs() <= rev_tol,
        "E = {}: T_LR != T_RL ({} vs {}, tol {rev_tol:.0e})",
        p.energy,
        p.transmission,
        p.transmission_reverse
    );
    assert!(
        p.transmission_imag.abs() <= 1e-12,
        "E = {}: Im T = {}",
        p.energy,
        p.transmission_imag
    );
    assert!(
        p.transmission >= -1e-9 && p.transmission <= expected_channels as f64 + 1e-9,
        "E = {}: T = {} out of [0, {}]",
        p.energy,
        p.transmission,
        expected_channels
    );
    assert!(
        p.im_trace_surface_left <= 0.0 && p.im_trace_surface_right <= 0.0,
        "E = {}: non-retarded Im Tr g ({}, {})",
        p.energy,
        p.im_trace_surface_left,
        p.im_trace_surface_right
    );
    assert!(
        p.min_eig_gamma_left >= -1e-10 && p.min_eig_gamma_right >= -1e-10,
        "E = {}: Gamma not PSD ({}, {})",
        p.energy,
        p.min_eig_gamma_left,
        p.min_eig_gamma_right
    );
    if p.transmission > 1e-6 {
        assert!(
            p.ward_relative_error <= 1e-6,
            "E = {}: Ward error {}",
            p.energy,
            p.ward_relative_error
        );
    }
}

#[test]
fn fixture_a_scalar_chain_dev_gates_and_smatrix_oracle() {
    let hr = fixture_a_scalar_chain();
    let pl = build_principal_layer(
        &hr,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert_eq!(pl.n_pl, 2);
    assert_eq!(pl.layer_dim(), 2);
    assert_eq!(pl.truncation.dropped_shells, 0);
    assert_eq!(pl.truncation.dropped_frobenius, 0.0);
    assert_eq!(pl.truncation.dropped_spectral_sum, 0.0);

    // Exact analytic H00 = [[0, 1/2], [1/2, 0]], H01 = [[1, 0], [1/2, 1]].
    assert!((pl.lead.h00[(0, 0)] - c(0.0, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h00[(0, 1)] - c(0.5, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h00[(1, 0)] - c(0.5, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h00[(1, 1)] - c(0.0, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h01[(0, 0)] - c(1.0, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h01[(0, 1)] - c(0.0, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h01[(1, 0)] - c(0.5, 0.0)).norm() < 1e-15);
    assert!((pl.lead.h01[(1, 1)] - c(1.0, 0.0)).norm() < 1e-15);

    // Folded-band parity gate (<= 1e-10).
    let mut worst_band_err = 0.0_f64;
    for &kt in &[0.0, 0.13, 0.25, 0.37, 0.50, 0.71] {
        let err = folded_band_parity_error(&hr, &pl, kt, DEFAULT_HERMITICITY_TOL).unwrap();
        worst_band_err = worst_band_err.max(err);
    }
    println!("Fixture A dev: worst folded-band parity error = {worst_band_err:.3e}");
    assert!(worst_band_err <= 1e-10);

    // Independent unfolded Bloch root-and-velocity check at E = 0.
    let chain =
        fold_transverse(&hr, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
    let bloch_ch = chain
        .open_channels_bloch(0.0, DEFAULT_BLOCH_NK_SAMPLES)
        .unwrap();
    assert_eq!(bloch_ch.right_moving, 2);
    assert_eq!(bloch_ch.left_moving, 2);
    // Analytic right-moving roots: k2 = arccos((-1 - sqrt(33))/8)/(2pi), k1 = 1 - arccos((-1 + sqrt(33))/8)/(2pi).
    let c_plus = (-1.0 + 33.0_f64.sqrt()) / 8.0;
    let c_minus = (-1.0 - 33.0_f64.sqrt()) / 8.0;
    let k_exact_1 = c_minus.acos() / std::f64::consts::TAU;
    let k_exact_2 = 1.0 - c_plus.acos() / std::f64::consts::TAU;
    assert!((bloch_ch.positive_velocity_roots[0].0 - k_exact_1).abs() < 1e-12);
    assert!((bloch_ch.positive_velocity_roots[1].0 - k_exact_2).abs() < 1e-12);

    // eta-convergence ladder at E = 0 -> T(0) -> 2.
    let sys = pl.pristine_bulk_system();
    let mut prev_err = f64::INFINITY;
    for &eta in &[1e-4, 1e-6, 1e-9] {
        let s = SolverSettings {
            eta,
            ..SolverSettings::default()
        };
        let pt = transmission_at(&sys, 0.0, &s).unwrap();
        let err = (pt.transmission - 2.0).abs();
        println!(
            "Fixture A E=0 eta={eta:.0e}: T={:.12}, |T-2|={err:.3e}",
            pt.transmission
        );
        assert!(err < prev_err);
        prev_err = err;
    }
    assert!(prev_err <= 1e-6);

    // Development energies (8 points) + Phase 1 open_channels + Bloch counter + smatrix oracle.
    let settings = SolverSettings::default();
    let dev_energies = [-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5];
    for &e in &dev_energies {
        let expected = if e > -2.0625 && e < 1.0 {
            2
        } else if e > 1.0 && e < 3.0 {
            1
        } else {
            0
        };
        let pt = transmission_at(&sys, e, &settings).unwrap();
        check_point_invariants(&pt, expected, true);
        assert_eq!(pt.open_channels_left, Some(expected));
        assert_eq!(pt.open_channels_right, Some(expected));
        let bch = chain
            .open_channels_bloch(e, DEFAULT_BLOCH_NK_SAMPLES)
            .unwrap();
        assert_eq!(bch.right_moving, expected);
        let (t_sm, r_sm, n_sm) = wave_matching_smatrix_oracle(&sys, e);
        assert_eq!(n_sm, expected);
        assert!((pt.transmission - t_sm).abs() <= 1e-6);
        assert!(r_sm.abs() <= 1e-10);
    }

    // Non-pristine scattering barrier (onsite U = 1.5 on cell 0 of a 2-layer device) vs smatrix oracle!
    let mut scattered = pl.pristine_bulk_system_with_layers(2).unwrap();
    scattered.device[(0, 0)] += c(1.5, 0.0);
    scattered.device[(1, 1)] += c(-0.7, 0.0);
    for &e in &[-1.5, -0.5, 0.0, 0.5, 1.5, 2.5] {
        let pt = transmission_at(&scattered, e, &settings).unwrap();
        let (t_sm, _r_sm, _n_sm) = wave_matching_smatrix_oracle(&scattered, e);
        assert!(
            (pt.transmission - t_sm).abs() <= 1e-6,
            "Fixture A scattered E={e}: NEGF={} vs smatrix={}",
            pt.transmission,
            t_sm
        );
    }

    // Explicit truncation negative and positive controls (ADR 0072 §4 Fixture A).
    let err = build_principal_layer(
        &hr,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::Truncated {
            max_layer_cells: 1,
            max_dropped_norm: 0.5,
        },
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        PrincipalLayerError::TruncationExceeded {
            max_layer_cells: 1,
            max_r_transport: 2,
            ..
        }
    ));

    let trunc = build_principal_layer(
        &hr,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::Truncated {
            max_layer_cells: 1,
            max_dropped_norm: 2.5,
        },
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert_eq!(trunc.n_pl, 1);
    assert_eq!(trunc.truncation.dropped_shells, 2);
    assert!((trunc.truncation.dropped_frobenius - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((trunc.truncation.dropped_spectral_sum - 2.0).abs() < 1e-12);
    let t_trunc = transmission_at(&trunc.pristine_bulk_system(), 0.0, &settings).unwrap();
    assert!((t_trunc.transmission - 1.0).abs() <= 1e-6);
}

#[test]
fn fixture_b_multiorbital_complex_and_singular_h01_dev() {
    let settings = SolverSettings::default();
    let dev_energies = [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0];

    // B1: |R_t| = 2, g(+-2) = 2 (tests single application of 1/g(R)!)
    let b1 = fixture_b1_complex_chain(0.23);
    let pl1 = build_principal_layer(
        &b1,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert_eq!(pl1.n_pl, 2);
    assert_eq!(pl1.layer_dim(), 4);
    // Verify 1/g(+-2) = 1/2 was applied ONCE: H01[(0, 0)] = H(+2)[(0, 0)] / 2 = 0.35.
    assert!((pl1.lead.h01[(0, 0)] - c(0.35, 0.0)).norm() < 1e-15);

    let mut worst_b1_band = 0.0_f64;
    for &kt in &[0.0, 0.11, 0.27, 0.43, 0.68, 0.89] {
        worst_b1_band = worst_b1_band
            .max(folded_band_parity_error(&b1, &pl1, kt, DEFAULT_HERMITICITY_TOL).unwrap());
    }
    println!("Fixture B1 dev: worst folded-band parity = {worst_b1_band:.3e}");
    assert!(worst_b1_band <= 1e-10);

    let chain1 =
        fold_transverse(&b1, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
    let sys1 = pl1.pristine_bulk_system();
    let mut b1_checked = 0usize;
    for &e in &dev_energies {
        let Ok(bch) = chain1.open_channels_bloch(e, DEFAULT_BLOCH_NK_SAMPLES) else {
            continue; // skip edge-adjacent points cleanly
        };
        let pt = transmission_at(&sys1, e, &settings).unwrap();
        if pt.open_channels_left.is_none() {
            continue;
        }
        check_point_invariants(&pt, bch.right_moving, false);
        assert_eq!(pt.open_channels_left, Some(bch.right_moving));
        let (t_sm, r_sm, n_sm) = wave_matching_smatrix_oracle(&sys1, e);
        assert_eq!(n_sm, bch.right_moving);
        assert!((pt.transmission - t_sm).abs() <= 1e-6);
        assert!(r_sm.abs() <= 1e-9);
        b1_checked += 1;
    }
    assert!(
        b1_checked >= 8,
        "too few non-edge B1 points checked: {b1_checked}"
    );

    // Amendment 1 explicit O(eta) broken-TRS reciprocity convergence check at E = -1.2:
    // analytic difference |T_LR - T_RL| / eta -> 4 * |1/v_+ - 1/|v_-|| ≈ 2.197527.
    let mut prev_rev_diff = f64::INFINITY;
    for &eta in &[1e-6, 1e-8, 1e-9, 1e-10] {
        let s = SolverSettings {
            eta,
            ..SolverSettings::default()
        };
        let pt = transmission_at(&sys1, -1.2, &s).unwrap();
        let diff = (pt.transmission - pt.transmission_reverse).abs();
        let ratio = diff / eta;
        println!("Fixture B1 E=-1.2 eta={eta:.0e}: |T_LR-T_RL|={diff:.3e}, diff/eta={ratio:.6}");
        assert!(diff < prev_rev_diff);
        assert!((ratio - 2.197_527).abs() < 1e-2);
        prev_rev_diff = diff;
    }
    assert!(prev_rev_diff <= 1e-9);

    // B2: |R_t| = 3, rank-1 H(+3) => strictly singular 6x6 H01 (exercises decimation fallback!).
    let b2 = fixture_b2_singular_h01_chain(0.23);
    let pl2 = build_principal_layer(
        &b2,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert_eq!(pl2.n_pl, 3);
    assert_eq!(pl2.layer_dim(), 6);
    // Confirm H01 is strictly singular (zero columns on second orbital of each subcell diagonal).
    let smin = {
        let svd = pl2.lead.h01.thin_svd().unwrap();
        (0..6)
            .map(|i| svd.S().column_vector()[i].re)
            .fold(f64::INFINITY, f64::min)
    };
    assert!(smin < 1e-14, "expected singular H01 on B2, got smin={smin}");

    let mut worst_b2_band = 0.0_f64;
    for &kt in &[0.0, 0.13, 0.31, 0.52, 0.77] {
        worst_b2_band = worst_b2_band
            .max(folded_band_parity_error(&b2, &pl2, kt, DEFAULT_HERMITICITY_TOL).unwrap());
    }
    println!("Fixture B2 dev: worst folded-band parity = {worst_b2_band:.3e}");
    assert!(worst_b2_band <= 1e-10);

    let chain2 =
        fold_transverse(&b2, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
    let sys2 = pl2.pristine_bulk_system();
    let mut b2_checked = 0usize;
    let mut used_decimation = false;
    for &e in &dev_energies {
        let Ok(bch) = chain2.open_channels_bloch(e, DEFAULT_BLOCH_NK_SAMPLES) else {
            continue;
        };
        let pt = transmission_at(&sys2, e, &settings).unwrap();
        if pt.decimation_steps_left > 0 && pt.decimation_steps_right > 0 {
            used_decimation = true;
        }
        if pt.open_channels_left.is_none() {
            continue;
        }
        check_point_invariants(&pt, bch.right_moving, false);
        assert_eq!(pt.open_channels_left, Some(bch.right_moving));
        b2_checked += 1;
    }
    assert!(
        used_decimation,
        "expected Auto mode to fall back to decimation on singular H01"
    );
    assert!(
        b2_checked >= 8,
        "too few non-edge B2 points checked: {b2_checked}"
    );
}

#[test]
fn fixture_c_fcc_al_001_4x4_dev() {
    let hr = fixture_c_fcc_al_001();
    let mesh = TransverseMesh::uniform([4, 4], [0.0, 0.0]).unwrap();
    let dev_energies = [-0.20, -0.10, 0.0, 0.10, 0.20];
    let settings = SolverSettings::default();

    // Check folded-band parity across multiple k_perp and k_t points.
    let mut worst_band = 0.0_f64;
    for &(kp, _) in &mesh.points {
        let pl = build_principal_layer(
            &hr,
            TransportAxis::A2,
            kp,
            PackingPolicy::default(),
            DEFAULT_HERMITICITY_TOL,
        )
        .unwrap();
        assert_eq!(pl.n_pl, 2);
        assert_eq!(pl.layer_dim(), 8);
        for &kt in &[0.07, 0.29, 0.63] {
            worst_band = worst_band
                .max(folded_band_parity_error(&hr, &pl, kt, DEFAULT_HERMITICITY_TOL).unwrap());
        }
    }
    println!("Fixture C dev (4x4): worst folded-band parity = {worst_band:.3e} Ha");
    assert!(worst_band <= 1e-10);

    let res = bulk_transmission(
        &hr,
        TransportAxis::A2,
        &mesh,
        &dev_energies,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    assert_eq!(res.n_pl, 2);
    assert_eq!(res.max_dropped_frobenius, 0.0);
    for p in &res.points {
        println!(
            "Fixture C dev 4x4 E={:+.2} Ha: T={:.6}, rev_diff={:.2e}, ward={:.2e}, ch={:?} (unres={})",
            p.energy,
            p.transmission,
            p.max_reverse_diff,
            p.max_ward_relative_error,
            p.mean_open_channels,
            p.unresolved_k_count
        );
        assert!(p.transmission >= -1e-9);
        assert!(p.max_reverse_diff <= 1e-9);
        assert!(p.max_transmission_imag <= 1e-12);
        assert!(p.max_im_trace_surface <= 0.0);
        assert!(p.min_eig_gamma >= -1e-10);
        if p.transmission > 1e-6 {
            assert!(p.max_ward_relative_error <= 1e-6);
        }
        // Independent Bloch channel average matches bulk T(E) away from edges.
        let mut bloch_avg = 0.0_f64;
        let mut all_resolved = true;
        for &(kp, w) in &mesh.points {
            let chain =
                fold_transverse(&hr, TransportAxis::A2, kp, DEFAULT_HERMITICITY_TOL).unwrap();
            match chain.open_channels_bloch(p.energy, 1024) {
                Ok(ch) => bloch_avg += w * (ch.right_moving as f64),
                Err(_) => all_resolved = false,
            }
        }
        if all_resolved {
            assert!(
                (p.transmission - bloch_avg).abs() <= 1e-5,
                "E={}: T={} vs Bloch avg {}",
                p.energy,
                p.transmission,
                bloch_avg
            );
        }
    }
    // Metallic fcc model must have strictly positive conductance across the band center.
    assert!(res.points[2].transmission > 1.0);
}

#[test]
fn fixture_d_agnr_dev_widths_4_and_5() {
    let settings = SolverSettings::default();
    let dev_energies = [-0.10, -0.05, 0.0, 0.05, 0.10];

    for &(w, t_long_ev, expected_npl, expected_t0_opt) in &[
        (5usize, 0.0_f64, 1usize, Some(1usize)), // metallic 3p+2
        (5, -0.05, 2, Some(1)),                  // metallic + longitudinal R_0=+-2, n_PL=2
        (4, 0.0, 1, Some(0)),                    // semiconducting 3p+1
        (4, -0.05, 2, Some(0)),                  // semiconducting + longitudinal R_0=+-2, n_PL=2
    ] {
        let hr = fixture_d_agnr(w, t_long_ev);
        let pl = build_principal_layer(
            &hr,
            TransportAxis::A0,
            [0.0, 0.0],
            PackingPolicy::default(),
            DEFAULT_HERMITICITY_TOL,
        )
        .unwrap();
        assert_eq!(pl.n_pl, expected_npl);

        let mut worst_band = 0.0_f64;
        for &kt in &[0.0, 0.17, 0.33, 0.50, 0.79] {
            worst_band = worst_band
                .max(folded_band_parity_error(&hr, &pl, kt, DEFAULT_HERMITICITY_TOL).unwrap());
        }
        println!(
            "Fixture D dev W={w} t_long={t_long_ev} eV (n_PL={}): worst band parity = {worst_band:.3e} Ha",
            pl.n_pl
        );
        assert!(worst_band <= 1e-10);

        let chain =
            fold_transverse(&hr, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
        let sys = pl.pristine_bulk_system();
        let edge_margin = 0.05 * (2.7 / HARTREE_IN_EV);
        let mut dev_gated = 0usize;
        for &e in &dev_energies {
            // Amendment 2 (docs/research/negf-phase2-design.md §8): for singular-H01 bipartite
            // AGNR (t_long = 0, exact chiral symmetry S H S = -H around E = 0, both metallic
            // W = 5, 8 and semiconducting W = 4), Lopez Sancho-Rubio decimation hits the
            // Phase 1 Amendment 1 chiral-center conditioning limit at exact E = 0.0 Ha and
            // fails closed; verify that fail-closed guard and evaluate at E = +0.001 Ha
            // (deep inside the W = 4 gap / W = 5, 8 Dirac cone) with default eta = 1e-9 Ha.
            let eval_e = if e == 0.0 && t_long_ev == 0.0 {
                let err = transmission_at(&sys, e, &settings).unwrap_err();
                assert!(
                    matches!(err, GreensError::SolveFailed { .. }),
                    "expected fail-closed decimation at chiral center E=0, got {err:?}"
                );
                0.001_f64
            } else {
                e
            };
            let edge_dist = min_dist_to_band_extremum(&chain, eval_e, 512);
            if edge_dist < edge_margin && e != 0.0 {
                match transmission_at(&sys, eval_e, &settings) {
                    Ok(pt) => println!(
                        "Fixture D dev W={w} t_long={t_long_ev} E={eval_e:+.3} Ha (edge-adjacent, dist={edge_dist:.2e} Ha): T={:.6} (reported, not gated)",
                        pt.transmission
                    ),
                    Err(err) => println!(
                        "Fixture D dev W={w} t_long={t_long_ev} E={eval_e:+.3} Ha (edge-adjacent, dist={edge_dist:.2e} Ha): fail-closed {err} (reported, not gated)"
                    ),
                }
                continue;
            }
            let pt = transmission_at(&sys, eval_e, &settings).unwrap();
            if e == 0.0
                && let Some(exp0) = expected_t0_opt
            {
                check_point_invariants(&pt, exp0, true);
            }
            if let Ok(bch) = chain.open_channels_bloch(eval_e, DEFAULT_BLOCH_NK_SAMPLES) {
                check_point_invariants(&pt, bch.right_moving, true);
            }
            dev_gated += 1;
        }
        assert!(
            dev_gated >= 3,
            "expected >= 3 non-edge gated dev energies for W={w}"
        );
    }
}

#[test]
fn fail_closed_validation_and_rejection_guards() {
    // 1. Empty orbitals / empty blocks.
    assert!(matches!(
        RealSpaceHamiltonian::new(0, vec![], "Ha").validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::EmptyHamiltonian { what: "num_wann" })
    ));
    assert!(matches!(
        RealSpaceHamiltonian::new(1, vec![], "Ha").validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::EmptyHamiltonian { what: "blocks" })
    ));

    // 2. Duplicate R.
    let dup = RealSpaceHamiltonian::new(
        1,
        vec![
            HoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(0.0, 0.0)),
            },
            HoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(0.0, 0.0)),
            },
        ],
        "Ha",
    );
    assert!(matches!(
        dup.validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::DuplicateVector { r: [0, 0, 0] })
    ));

    // 3. Zero degeneracy g(R) = 0.
    let zero_g = RealSpaceHamiltonian::new(
        1,
        vec![HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 0,
            matrix: scalar_mat(c(0.0, 0.0)),
        }],
        "Ha",
    );
    assert!(matches!(
        zero_g.validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::ZeroDegeneracy { r: [0, 0, 0] })
    ));

    // 4. Missing inversion partner -R.
    let missing = RealSpaceHamiltonian::new(
        1,
        vec![
            HoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(0.0, 0.0)),
            },
            HoppingBlock {
                r: [1, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(-1.0, 0.0)),
            },
        ],
        "Ha",
    );
    assert!(matches!(
        missing.validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::MissingConjugatePartner {
            r: [1, 0, 0],
            missing: [-1, 0, 0]
        })
    ));

    // 5. Degeneracy asymmetry g(R) != g(-R).
    let asym_g = RealSpaceHamiltonian::new(
        1,
        vec![
            HoppingBlock {
                r: [-1, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(-1.0, 0.0)),
            },
            HoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(0.0, 0.0)),
            },
            HoppingBlock {
                r: [1, 0, 0],
                degeneracy: 2,
                matrix: scalar_mat(c(-1.0, 0.0)),
            },
        ],
        "Ha",
    );
    assert!(matches!(
        asym_g.validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::DegeneracyAsymmetry { .. })
    ));

    // 6. Non-Hermitian hopping pair H(R) != H(-R)^H.
    let non_herm = RealSpaceHamiltonian::new(
        1,
        vec![
            HoppingBlock {
                r: [-1, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(-1.0, 0.1)),
            },
            HoppingBlock {
                r: [0, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(0.0, 0.0)),
            },
            HoppingBlock {
                r: [1, 0, 0],
                degeneracy: 1,
                matrix: scalar_mat(c(-1.0, 0.1)), // should be -0.1i
            },
        ],
        "Ha",
    );
    assert!(matches!(
        non_herm.validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::NotHermitian { .. })
    ));

    // 7. Non-finite matrix entry.
    let nan_hr = RealSpaceHamiltonian::new(
        1,
        vec![HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(f64::NAN, 0.0)),
        }],
        "Ha",
    );
    assert!(matches!(
        nan_hr.validate(DEFAULT_HERMITICITY_TOL),
        Err(PrincipalLayerError::NonFinite { .. })
    ));

    // 8. Invalid transverse k-mesh weights (not summing to 1, zero weight, or manually
    //    mutated public `points` passed directly to `bulk_transmission`).
    assert!(matches!(
        TransverseMesh::from_points(vec![([0.0, 0.0], 0.5)]),
        Err(PrincipalLayerError::InvalidKMesh { .. })
    ));
    assert!(matches!(
        TransverseMesh::from_points(vec![([0.0, 0.0], 0.0), ([0.5, 0.5], 1.0)]),
        Err(PrincipalLayerError::InvalidKMesh { .. })
    ));
    assert!(matches!(
        TransverseMesh::uniform([0, 4], [0.0, 0.0]),
        Err(PrincipalLayerError::InvalidKMesh { .. })
    ));
    let mut bad_mesh = TransverseMesh::gamma_only();
    bad_mesh.points[0].1 = 0.5;
    assert!(matches!(
        bulk_transmission(
            &fixture_a_scalar_chain(),
            TransportAxis::A0,
            &bad_mesh,
            &[0.0],
            PackingPolicy::default(),
            &SolverSettings::default(),
        ),
        Err(PrincipalLayerError::InvalidKMesh { .. })
    ));

    // 9. Exact min_layer_cells > max_r_transport gives identical T(E) with zero dropped terms.
    let hr = fixture_a_scalar_chain();
    let pl2 = build_principal_layer(
        &hr,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::Exact { min_layer_cells: 2 },
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let pl3 = build_principal_layer(
        &hr,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::Exact { min_layer_cells: 3 },
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert_eq!(pl3.n_pl, 3);
    assert_eq!(pl3.truncation.dropped_shells, 0);
    let t2 = transmission_at(&pl2.pristine_bulk_system(), 0.0, &SolverSettings::default()).unwrap();
    let t3 = transmission_at(&pl3.pristine_bulk_system(), 0.0, &SolverSettings::default()).unwrap();
    assert!((t2.transmission - t3.transmission).abs() <= 1e-8);
    assert_eq!(open_channels(&pl3.lead, 0.0).unwrap(), 2);
}

// ============================================================================
// Frozen Holdout Tests (ADR 0072 §4 — frozen before solver runs)
// ============================================================================

#[test]
fn holdout_a_scalar_chain() {
    let hr = fixture_a_scalar_chain();
    let pl = build_principal_layer(
        &hr,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let chain =
        fold_transverse(&hr, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
    let sys = pl.pristine_bulk_system();
    let settings = SolverSettings::default();
    let holdout_energies = [-3.0, -1.9, -1.1, -0.25, 0.35, 0.85, 1.25, 2.15, 2.85, 4.0];

    let mut worst_dt = 0.0_f64;
    for &e in &holdout_energies {
        let expected = if e > -2.0625 && e < 1.0 {
            2
        } else if e > 1.0 && e < 3.0 {
            1
        } else {
            0
        };
        let pt = transmission_at(&sys, e, &settings).unwrap();
        check_point_invariants(&pt, expected, true);
        assert_eq!(pt.open_channels_left, Some(expected));
        assert_eq!(
            chain
                .open_channels_bloch(e, DEFAULT_BLOCH_NK_SAMPLES)
                .unwrap()
                .right_moving,
            expected
        );
        let (t_sm, r_sm, n_sm) = wave_matching_smatrix_oracle(&sys, e);
        assert_eq!(n_sm, expected);
        assert!((pt.transmission - t_sm).abs() <= 1e-6);
        assert!(r_sm.abs() <= 1e-10);
        worst_dt = worst_dt.max((pt.transmission - expected as f64).abs());
    }
    println!("Holdout A (10 energies): PASS, worst |T - N_ch| = {worst_dt:.3e}");
}

#[test]
fn holdout_b_multiorbital_and_direction_reversal() {
    let settings = SolverSettings::default();
    let holdout_energies = [-1.85, -1.05, -0.35, 0.25, 0.95, 1.55];

    for (label, hr) in [
        ("B1_holdout", fixture_b1_complex_chain(0.41)),
        ("B2_holdout", fixture_b2_singular_h01_chain(0.41)),
    ] {
        let pl = build_principal_layer(
            &hr,
            TransportAxis::A0,
            [0.0, 0.0],
            PackingPolicy::default(),
            DEFAULT_HERMITICITY_TOL,
        )
        .unwrap();
        let mut worst_band = 0.0_f64;
        for &kt in &[0.05, 0.22, 0.48, 0.81] {
            worst_band = worst_band
                .max(folded_band_parity_error(&hr, &pl, kt, DEFAULT_HERMITICITY_TOL).unwrap());
        }
        assert!(worst_band <= 1e-10);

        // Direction-reversed Hamiltonian H'(R) = H(-R).
        let rev_blocks: Vec<HoppingBlock> = hr
            .blocks
            .iter()
            .map(|b| HoppingBlock {
                r: [-b.r[0], -b.r[1], -b.r[2]],
                degeneracy: b.degeneracy,
                matrix: b.matrix.clone(),
            })
            .collect();
        let hr_rev = RealSpaceHamiltonian::new(hr.num_wann, rev_blocks, hr.energy_unit.clone());
        let pl_rev = build_principal_layer(
            &hr_rev,
            TransportAxis::A0,
            [0.0, 0.0],
            PackingPolicy::default(),
            DEFAULT_HERMITICITY_TOL,
        )
        .unwrap();

        let chain =
            fold_transverse(&hr, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
        let sys = pl.pristine_bulk_system();
        let sys_rev = pl_rev.pristine_bulk_system();
        let mut worst_swap = 0.0_f64;
        let mut worst_rev = 0.0_f64;
        let mut checked = 0usize;
        for &e in &holdout_energies {
            let pt = transmission_at(&sys, e, &settings).unwrap();
            let pt_rev = transmission_at(&sys_rev, e, &settings).unwrap();
            // Reversing R -> -R swaps left and right leads exactly at every finite eta > 0:
            // T_LR(H) == T_RL(H_rev) and T_RL(H) == T_LR(H_rev) to machine precision, while
            // |T_LR(H) - T_LR(H_rev)| == |T_LR(H) - T_RL(H)| <= 1e-6 (Amendment 1, broken TRS).
            let swap_err = (pt.transmission - pt_rev.transmission_reverse)
                .abs()
                .max((pt.transmission_reverse - pt_rev.transmission).abs());
            let rev_err = (pt.transmission - pt_rev.transmission).abs();
            worst_swap = worst_swap.max(swap_err);
            worst_rev = worst_rev.max(rev_err);
            assert!(
                swap_err <= 1e-11,
                "{label} E={e}: R -> -R lead-swap identity violated (err={swap_err:.3e})"
            );
            assert!(
                rev_err <= 1e-6,
                "{label} E={e}: R -> -R broken-TRS Amendment 1 mismatch {} vs {}",
                pt.transmission,
                pt_rev.transmission
            );
            if let Ok(bch) = chain.open_channels_bloch(e, DEFAULT_BLOCH_NK_SAMPLES)
                && pt.open_channels_left.is_some()
            {
                check_point_invariants(&pt, bch.right_moving, false);
                assert_eq!(pt.open_channels_left, Some(bch.right_moving));
                checked += 1;
            }
        }
        println!(
            "Holdout {label}: PASS ({checked}/{} certified non-edge), worst band={worst_band:.3e}, worst |T_LR(R)-T_RL(-R)|={worst_swap:.3e}, worst |T_LR(R)-T_LR(-R)|={worst_rev:.3e}",
            holdout_energies.len()
        );
        assert!(checked >= 4);
    }
}

#[test]
fn holdout_c_fcc_al_001_6x6_and_axis_invariance() {
    let hr = fixture_c_fcc_al_001();
    let mesh = TransverseMesh::uniform([6, 6], [0.0, 0.0]).unwrap();
    let holdout_energies = [-0.15, -0.05, 0.05, 0.15];
    let settings = SolverSettings::default();

    let res_a2 = bulk_transmission(
        &hr,
        TransportAxis::A2,
        &mesh,
        &holdout_energies,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    let res_a0 = bulk_transmission(
        &hr,
        TransportAxis::A0,
        &mesh,
        &holdout_energies,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    let res_a1 = bulk_transmission(
        &hr,
        TransportAxis::A1,
        &mesh,
        &holdout_energies,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();

    let mut worst_axis_diff = 0.0_f64;
    for i in 0..holdout_energies.len() {
        let p2 = &res_a2.points[i];
        let p0 = &res_a0.points[i];
        let p1 = &res_a1.points[i];
        let d02 = (p0.transmission - p2.transmission).abs();
        let d12 = (p1.transmission - p2.transmission).abs();
        worst_axis_diff = worst_axis_diff.max(d02).max(d12);
        println!(
            "Holdout C (6x6) E={:+.2} Ha: T_a2={:.6}, |T_a0-T_a2|={d02:.2e}, |T_a1-T_a2|={d12:.2e}, ward={:.2e}",
            p2.energy, p2.transmission, p2.max_ward_relative_error
        );
        assert!(p2.max_reverse_diff <= 1e-9);
        assert!(p2.max_transmission_imag <= 1e-12);
        assert!(p2.max_im_trace_surface <= 0.0);
        assert!(p2.min_eig_gamma >= -1e-10);
        if p2.transmission > 1e-6 {
            assert!(p2.max_ward_relative_error <= 1e-6);
        }
        assert!(d02 <= 1e-9 && d12 <= 1e-9);
    }
    println!("Holdout C (6x6): PASS, worst cubic axis-permutation diff = {worst_axis_diff:.3e}");
}

#[test]
fn holdout_d_agnr_widths_7_and_8() {
    let settings = SolverSettings::default();
    let holdout_energies = [-0.08, -0.03, 0.0, 0.03, 0.08];

    for &(w, t_long_ev, expected_npl, expected_t0) in &[
        (7usize, -0.05_f64, 2usize, 0usize), // semiconducting W=7, t_long=-0.05 eV, n_PL=2
        (8usize, 0.0_f64, 1usize, 1usize),   // metallic W=8, t_long=0, n_PL=1
    ] {
        let hr = fixture_d_agnr(w, t_long_ev);
        let pl = build_principal_layer(
            &hr,
            TransportAxis::A0,
            [0.0, 0.0],
            PackingPolicy::default(),
            DEFAULT_HERMITICITY_TOL,
        )
        .unwrap();
        assert_eq!(pl.n_pl, expected_npl);

        let mut worst_band = 0.0_f64;
        for &kt in &[0.03, 0.19, 0.41, 0.67] {
            worst_band = worst_band
                .max(folded_band_parity_error(&hr, &pl, kt, DEFAULT_HERMITICITY_TOL).unwrap());
        }
        assert!(worst_band <= 1e-10);

        let chain =
            fold_transverse(&hr, TransportAxis::A0, [0.0, 0.0], DEFAULT_HERMITICITY_TOL).unwrap();
        let sys = pl.pristine_bulk_system();
        let edge_margin = 0.05 * (2.7 / HARTREE_IN_EV);
        for &e in &holdout_energies {
            let eval_e = if e == 0.0 && t_long_ev == 0.0 {
                let err = transmission_at(&sys, e, &settings).unwrap_err();
                assert!(matches!(err, GreensError::SolveFailed { .. }));
                0.001_f64
            } else {
                e
            };
            let edge_dist = min_dist_to_band_extremum(&chain, eval_e, 512);
            if edge_dist < edge_margin && e != 0.0 {
                match transmission_at(&sys, eval_e, &settings) {
                    Ok(pt) => println!(
                        "Holdout D W={w} (t_long={t_long_ev} eV, n_PL={}) E={eval_e:+.3} Ha (edge-adjacent, dist={edge_dist:.2e} Ha): T={:.6}",
                        pl.n_pl, pt.transmission
                    ),
                    Err(err) => println!(
                        "Holdout D W={w} (t_long={t_long_ev} eV, n_PL={}) E={eval_e:+.3} Ha (edge-adjacent, dist={edge_dist:.2e} Ha): fail-closed {err}",
                        pl.n_pl
                    ),
                }
                continue;
            }
            let pt = transmission_at(&sys, eval_e, &settings).unwrap();
            if e == 0.0 {
                check_point_invariants(&pt, expected_t0, true);
            }
            if let Ok(bch) = chain.open_channels_bloch(eval_e, DEFAULT_BLOCH_NK_SAMPLES) {
                check_point_invariants(&pt, bch.right_moving, true);
            }
            println!(
                "Holdout D W={w} (t_long={t_long_ev} eV, n_PL={}) E={eval_e:+.3} Ha: T={:.6}",
                pl.n_pl, pt.transmission
            );
        }
        println!("Holdout D W={w}: PASS, worst folded-band parity = {worst_band:.3e} Ha");
    }
}

#[test]
fn folded_band_parity_respects_hermiticity_and_frobenius_scale() {
    // Sanity check: confirm `Lead` helper accessors match `faer::Mat` entries directly.
    let hr = fixture_b1_complex_chain(0.23);
    let pl = build_principal_layer(
        &hr,
        TransportAxis::A1,
        [0.125, -0.25],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    // Since all hoppings are along A0, folding along A1 gives R_1 = 0 only => n_PL = 1, H01 = 0.
    assert_eq!(pl.n_pl, 1);
    assert_eq!(frobenius(&pl.lead.h01), 0.0);
    for i in 0..pl.layer_dim() {
        for j in 0..pl.layer_dim() {
            let (re, im) = pl.h00_entry(i, j);
            assert_eq!(c(re, im), pl.lead.h00[(i, j)]);
            let (re1, im1) = pl.h01_entry(i, j);
            assert_eq!(c(re1, im1), pl.lead.h01[(i, j)]);
        }
    }
    let _lead: &Lead = &pl.lead;
}
