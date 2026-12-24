//! Phase 2b two-terminal supercell device junction verification suite
//! (issue #222, `docs/research/negf-phase2b-design.md`, ADR 0072 §7).
//!
//! Structure:
//! - Development Gates 1–3: pristine zero-reflection (P2b-1a/1b/1c), defect /
//!   asymmetric / broken-TRS junctions vs independent `eta = 0` asymmetric
//!   wave-matching scattering-matrix oracle (P2b-2a/2b/2c), and all 9 fail-closed
//!   negative controls.
//! - Frozen Holdout Tests (`holdout_p2b_*`): P2b-A, P2b-B, P2b-C evaluated once
//!   after all development gates pass.

use dft_negf::device_junction::{
    AlignmentMode, DeviceJunctionError, DeviceJunctionSpec, DeviceMapping, EnergyFrame,
    InterfaceTolerances, LeadGauge, WrapAroundPolicy, assemble_verified_junction,
    build_pristine_supercell, device_transmission,
};
use dft_negf::greens::{self, adjoint};
use dft_negf::principal_layer::{
    DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy, RealSpaceHamiltonian, TransportAxis,
    TransverseMesh, bulk_transmission,
};
use dft_negf::two_terminal::{Lead, SolverSettings, TwoTerminalSystem};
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

fn scalar_chain_1d(onsite: f64, t1: f64, t2: Option<f64>, unit: &str) -> RealSpaceHamiltonian {
    let mut blocks = vec![
        HoppingBlock {
            r: [-1, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(t1, 0.0)),
        },
        HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(onsite, 0.0)),
        },
        HoppingBlock {
            r: [1, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(t1, 0.0)),
        },
    ];
    if let Some(t2v) = t2 {
        blocks.push(HoppingBlock {
            r: [-2, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(t2v, 0.0)),
        });
        blocks.push(HoppingBlock {
            r: [2, 0, 0],
            degeneracy: 1,
            matrix: scalar_mat(c(t2v, 0.0)),
        });
    }
    RealSpaceHamiltonian::new(1, blocks, unit)
}

fn complex_2orb_chain(phi: f64, alt_params: bool) -> RealSpaceHamiltonian {
    let (h0, h1, h2) = if !alt_params {
        // Matches P2a Fixture B1 with g(+-2) = 2.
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
        (h0, h1, h2)
    } else {
        // Distinct right lead for Holdout P2b-C asymmetric heterojunction.
        let h0 = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => c(0.1, 0.0),
            (0, 1) => C64::from_polar(0.18, phi),
            (1, 0) => C64::from_polar(0.18, -phi),
            (1, 1) => c(-0.15, 0.0),
            _ => unreachable!(),
        });
        let h1 = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => C64::from_polar(-0.55, -0.14),
            (0, 1) => c(0.08, 0.18),
            (1, 0) => c(-0.06, -0.15),
            (1, 1) => C64::from_polar(-0.5, 0.19),
            _ => unreachable!(),
        });
        let h2 = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => c(0.45, 0.0),
            (0, 1) => C64::from_polar(0.08, phi),
            (1, 0) => c(0.04, 0.0),
            (1, 1) => c(-0.35, 0.0),
            _ => unreachable!(),
        });
        (h0, h1, h2)
    };
    let g2 = if !alt_params { 2 } else { 1 };
    let blocks = vec![
        HoppingBlock {
            r: [-2, 0, 0],
            degeneracy: g2,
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
            degeneracy: g2,
            matrix: h2,
        },
    ];
    RealSpaceHamiltonian::new(2, blocks, "t")
}

fn fixture_fcc_al_001() -> RealSpaceHamiltonian {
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

fn fixture_agnr(w: usize, t_long_ev: f64) -> RealSpaceHamiltonian {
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

/// Deterministic non-diagonal unitary matrix in U(2).
fn unitary_u2(theta: f64, alpha: f64, beta: f64) -> Mat<C64> {
    let ct = theta.cos();
    let st = theta.sin();
    Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => C64::from_polar(ct, alpha),
        (0, 1) => C64::from_polar(st, beta),
        (1, 0) => C64::from_polar(-st, -beta),
        (1, 1) => C64::from_polar(ct, -alpha),
        _ => unreachable!(),
    })
}

/// Deterministic non-diagonal unitary matrix in U(4) (product of two Givens/U(2) blocks).
fn unitary_u4() -> Mat<C64> {
    let u_a = unitary_u2(0.57, 0.31, -0.42);
    let u_b = unitary_u2(0.83, -0.27, 0.64);
    let u_mid = unitary_u2(0.49, 0.19, 0.53);
    let mut p1 = Mat::<C64>::zeros(4, 4);
    for i in 0..2 {
        for j in 0..2 {
            p1[(i, j)] = u_a[(i, j)];
            p1[(i + 2, j + 2)] = u_b[(i, j)];
        }
    }
    let mut p2 = Mat::<C64>::identity(4, 4);
    for i in 0..2 {
        for j in 0..2 {
            p2[(i + 1, j + 1)] = u_mid[(i, j)];
        }
    }
    &p2 * &p1
}

/// Apply block-diagonal unitary rotation `Q` (`dim x dim`) to a specific orbital slice
/// inside every hopping block of a supercell `RealSpaceHamiltonian`: `H -> W^H H W`.
fn rotate_supercell_slice(
    hr: &RealSpaceHamiltonian,
    slice: &[usize],
    q: &Mat<C64>,
) -> RealSpaceHamiltonian {
    let n = hr.num_wann;
    let mut w = Mat::<C64>::identity(n, n);
    for (r_idx, &or) in slice.iter().enumerate() {
        for (c_idx, &oc) in slice.iter().enumerate() {
            w[(or, oc)] = q[(r_idx, c_idx)];
        }
    }
    let wh = adjoint(&w);
    let blocks = hr
        .blocks
        .iter()
        .map(|b| HoppingBlock {
            r: b.r,
            degeneracy: b.degeneracy,
            matrix: &wh * &b.matrix * &w,
        })
        .collect();
    RealSpaceHamiltonian::new(n, blocks, hr.energy_unit.clone())
}

struct LeadModes {
    right_prop: Vec<(C64, Vec<C64>)>,
    left_prop: Vec<(C64, Vec<C64>)>,
    right_evan: Vec<(C64, Vec<C64>)>,
    left_evan: Vec<(C64, Vec<C64>)>,
}

fn solve_lead_modes(lead: &Lead, energy: f64) -> LeadModes {
    let n = lead.h00.nrows();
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

    let mut right_prop = Vec::new();
    let mut left_prop = Vec::new();
    let mut right_evan = Vec::new();
    let mut left_evan = Vec::new();
    for k in 0..2 * n {
        let l = lam[k];
        let mut u: Vec<C64> = (0..n).map(|r| vecs[(r, k)]).collect();
        let norm = u.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        for z in &mut u {
            *z /= norm;
        }
        if (l.norm() - 1.0).abs() < 1e-6 {
            let mut u_h01_u = c(0.0, 0.0);
            for (i, &ui) in u.iter().enumerate() {
                for (j, &uj) in u.iter().enumerate() {
                    u_h01_u += ui.conj() * lead.h01[(i, j)] * uj;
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
    LeadModes {
        right_prop,
        left_prop,
        right_evan,
        left_evan,
    }
}

/// Independent same-H wave-matching scattering-matrix oracle at exact `eta = 0`,
/// supporting **asymmetric leads (`left != right`, distinct dimensions `n_l, n_r`)**.
/// Returns `(T_LR_smatrix, R_LL_smatrix)`.
fn asymmetric_smatrix_oracle(sys: &TwoTerminalSystem, energy: f64) -> (f64, f64) {
    let nl = sys.left.h00.nrows();
    let nr = sys.right.h00.nrows();
    let nd = sys.device.nrows();
    let ml = solve_lead_modes(&sys.left, energy);
    let mr = solve_lead_modes(&sys.right, energy);

    let n_in = ml.right_prop.len();
    let n_out = mr.right_prop.len();
    if n_in == 0 {
        return (0.0, 0.0);
    }

    let mut left_out = Vec::with_capacity(nl);
    left_out.extend(ml.left_prop.iter().cloned());
    left_out.extend(ml.left_evan.iter().cloned());
    assert_eq!(left_out.len(), nl);

    let mut right_out = Vec::with_capacity(nr);
    right_out.extend(mr.right_prop.iter().cloned());
    right_out.extend(mr.right_evan.iter().cloned());
    assert_eq!(right_out.len(), nr);

    let dim = nl + nd + nr;
    let hl00_e = Mat::from_fn(nl, nl, |i, j| {
        sys.left.h00[(i, j)] - if i == j { c(energy, 0.0) } else { c(0.0, 0.0) }
    });
    let hr00_e = Mat::from_fn(nr, nr, |i, j| {
        sys.right.h00[(i, j)] - if i == j { c(energy, 0.0) } else { c(0.0, 0.0) }
    });
    let hd_e = Mat::from_fn(nd, nd, |i, j| {
        sys.device[(i, j)] - if i == j { c(energy, 0.0) } else { c(0.0, 0.0) }
    });
    let hl01_adj = adjoint(&sys.left.h01);
    let v_ld_adj = adjoint(&sys.v_left_device);
    let v_dr_adj = adjoint(&sys.v_device_right);

    let mut a = Mat::<C64>::zeros(dim, dim);
    // Block row 0 (left surface cell -1)
    for (col, (l, u)) in left_out.iter().enumerate() {
        let linv = c(1.0, 0.0) / *l;
        for i in 0..nl {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += (hl00_e[(i, j)] + hl01_adj[(i, j)] * linv) * uj;
            }
            a[(i, col)] = val;
        }
    }
    for i in 0..nl {
        for j in 0..nd {
            a[(i, nl + j)] = sys.v_left_device[(i, j)];
        }
    }
    // Block row 1 (device)
    for (col, (_l, u)) in left_out.iter().enumerate() {
        for i in 0..nd {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += v_ld_adj[(i, j)] * uj;
            }
            a[(nl + i, col)] = val;
        }
    }
    for i in 0..nd {
        for j in 0..nd {
            a[(nl + i, nl + j)] = hd_e[(i, j)];
        }
    }
    for (col, (_l, u)) in right_out.iter().enumerate() {
        for i in 0..nd {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += sys.v_device_right[(i, j)] * uj;
            }
            a[(nl + i, nl + nd + col)] = val;
        }
    }
    // Block row 2 (right surface cell +1)
    for i in 0..nr {
        for j in 0..nd {
            a[(nl + nd + i, nl + j)] = v_dr_adj[(i, j)];
        }
    }
    for (col, (l, u)) in right_out.iter().enumerate() {
        for i in 0..nr {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u.iter().enumerate() {
                val += (hr00_e[(i, j)] + sys.right.h01[(i, j)] * (*l)) * uj;
            }
            a[(nl + nd + i, nl + nd + col)] = val;
        }
    }

    let lu = a.partial_piv_lu();
    let mut total_t = 0.0_f64;
    let mut total_r = 0.0_f64;
    for (l_in, u_in) in &ml.right_prop {
        let linv = c(1.0, 0.0) / *l_in;
        let mut rhs = Mat::<C64>::zeros(dim, 1);
        for i in 0..nl {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u_in.iter().enumerate() {
                val += (hl00_e[(i, j)] + hl01_adj[(i, j)] * linv) * uj;
            }
            rhs[(i, 0)] = -val;
        }
        for i in 0..nd {
            let mut val = c(0.0, 0.0);
            for (j, &uj) in u_in.iter().enumerate() {
                val += v_ld_adj[(i, j)] * uj;
            }
            rhs[(nl + i, 0)] = -val;
        }
        let sol = lu.solve(&rhs);
        let mut r_sum = 0.0_f64;
        let mut t_sum = 0.0_f64;
        for m in 0..n_in {
            r_sum += sol[(m, 0)].norm_sqr();
        }
        for m in 0..n_out {
            t_sum += sol[(nl + nd + m, 0)].norm_sqr();
        }
        assert!(
            (r_sum + t_sum - 1.0).abs() < 1e-10,
            "smatrix unitarity violated at E={energy}: R+T = {}",
            r_sum + t_sum
        );
        total_r += r_sum;
        total_t += t_sum;
    }
    (total_t, total_r)
}

// ============================================================================
// Gate 1: Pristine zero-spurious-reflection (separate supercell + potential shift)
// ============================================================================

#[test]
fn gate1_pristine_zero_reflection_1d_fcc_agnr_and_unitary_gauge() {
    let settings = SolverSettings::default();

    // P2b-1a: t_1 = 1/2, t_2 = 1 scalar chain (n_PL = 2), 5-PL periodic pristine supercell
    // shifted by +0.73, plus non-diagonal unitary gauge Q in U(2).
    let lead_a = scalar_chain_1d(0.0, 0.5, Some(1.0), "t");
    let shift_a = 0.73_f64;
    let sc_a = build_pristine_supercell(
        &lead_a,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::CutPeriodicBoundary,
        shift_a,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let mapping_a = DeviceMapping::contiguous(2, 2, 10).unwrap();
    let es_a = [-1.5, -0.5, 0.0, 0.5, 1.5, 2.5];
    let mesh_1d = TransverseMesh::gamma_only();

    let bulk_a = bulk_transmission(
        &lead_a,
        TransportAxis::A0,
        &mesh_1d,
        &es_a,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();

    let spec_a = DeviceJunctionSpec {
        left_lead: &lead_a,
        right_lead: &lead_a,
        device_supercell: &sc_a,
        axis: TransportAxis::A0,
        mapping: mapping_a.clone(),
        wrap_policy: WrapAroundPolicy::CutPeriodicBoundary,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let dev_a = device_transmission(&spec_a, &mesh_1d, &es_a, &settings).unwrap();
    assert!((dev_a.alignment_report.delta_e_left - shift_a).abs() <= 1e-12);
    assert!((dev_a.alignment_report.delta_e_right - shift_a).abs() <= 1e-12);
    let mut worst_1a = 0.0_f64;
    for (p_dev, p_bulk) in dev_a.points.iter().zip(&bulk_a.points) {
        let dt = (p_dev.transmission - p_bulk.transmission).abs();
        worst_1a = worst_1a.max(dt);
        assert!(dt <= 1e-6);
        assert!(p_dev.max_reverse_diff <= 1e-9);
        assert!(p_dev.max_ward_relative_error <= 1e-6);
    }
    println!(
        "Gate 1a (t1=1/2, t2=1 pristine 5-PL, shift=+0.73): delta_e={:.12}, worst |T_dev-T_bulk|={worst_1a:.3e}",
        dev_a.alignment_report.delta_e_left
    );

    // Non-trivial unitary gauge Q in U(2) applied to left & right buffer PLs of supercell!
    let q = unitary_u2(0.61, 0.37, -0.52);
    let mut sc_rot = rotate_supercell_slice(&sc_a, &mapping_a.left_outer_pl, &q);
    sc_rot = rotate_supercell_slice(&sc_rot, &mapping_a.left_inner_pl, &q);
    sc_rot = rotate_supercell_slice(&sc_rot, &mapping_a.right_inner_pl, &q);
    sc_rot = rotate_supercell_slice(&sc_rot, &mapping_a.right_outer_pl, &q);
    let spec_rot = DeviceJunctionSpec {
        device_supercell: &sc_rot,
        left_gauge: LeadGauge::Unitary(q.clone()),
        right_gauge: LeadGauge::Unitary(q),
        ..spec_a
    };
    let dev_rot = device_transmission(&spec_rot, &mesh_1d, &es_a, &settings).unwrap();
    assert!((dev_rot.alignment_report.delta_e_left - shift_a).abs() <= 1e-12);
    assert!((dev_rot.alignment_report.delta_e_right - shift_a).abs() <= 1e-12);
    for (p_rot, p_bulk) in dev_rot.points.iter().zip(&bulk_a.points) {
        assert!((p_rot.transmission - p_bulk.transmission).abs() <= 1e-6);
    }

    // P2b-1b: 3D fcc Al [001] 4-PL periodic supercell (N_sc = 32) shifted by -0.37 Ha, 4x4 k_perp.
    let lead_fcc = fixture_fcc_al_001();
    let shift_fcc = -0.37_f64;
    let sc_fcc = build_pristine_supercell(
        &lead_fcc,
        TransportAxis::A2,
        4,
        WrapAroundPolicy::CutPeriodicBoundary,
        shift_fcc,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let mesh_4x4 = TransverseMesh::uniform([4, 4], [0.0, 0.0]).unwrap();
    let es_fcc = [-0.20, -0.10, 0.0, 0.10, 0.20];
    let bulk_fcc = bulk_transmission(
        &lead_fcc,
        TransportAxis::A2,
        &mesh_4x4,
        &es_fcc,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    let spec_fcc = DeviceJunctionSpec {
        left_lead: &lead_fcc,
        right_lead: &lead_fcc,
        device_supercell: &sc_fcc,
        axis: TransportAxis::A2,
        mapping: DeviceMapping::contiguous(8, 8, 32).unwrap(),
        wrap_policy: WrapAroundPolicy::CutPeriodicBoundary,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let dev_fcc = device_transmission(&spec_fcc, &mesh_4x4, &es_fcc, &settings).unwrap();
    assert!((dev_fcc.alignment_report.delta_e_left - shift_fcc).abs() <= 1e-12);
    let mut worst_1b = 0.0_f64;
    for (p_dev, p_bulk) in dev_fcc.points.iter().zip(&bulk_fcc.points) {
        let dt = (p_dev.transmission - p_bulk.transmission).abs();
        worst_1b = worst_1b.max(dt);
        assert!(dt <= 1e-6);
        assert!(p_dev.max_reverse_diff <= 1e-9);
        if p_dev.transmission > 1e-6 {
            assert!(p_dev.max_ward_relative_error <= 1e-6);
        }
    }
    println!(
        "Gate 1b (fcc Al [001] 4x4 pristine 4-PL, shift=-0.37 Ha): delta_e={:.12}, worst |T_dev-T_bulk|={worst_1b:.3e}",
        dev_fcc.alignment_report.delta_e_left
    );

    // P2b-1c: AGNR W=5, t_long = -0.05 eV (n_PL = 2, N_PL = 20), 4-PL periodic supercell (N_sc = 80), shift +0.12 Ha.
    let lead_gnr = fixture_agnr(5, -0.05);
    let shift_gnr = 0.12_f64;
    let sc_gnr = build_pristine_supercell(
        &lead_gnr,
        TransportAxis::A0,
        4,
        WrapAroundPolicy::CutPeriodicBoundary,
        shift_gnr,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let es_gnr = [-0.05, 0.0, 0.05];
    let bulk_gnr = bulk_transmission(
        &lead_gnr,
        TransportAxis::A0,
        &mesh_1d,
        &es_gnr,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    let spec_gnr = DeviceJunctionSpec {
        left_lead: &lead_gnr,
        right_lead: &lead_gnr,
        device_supercell: &sc_gnr,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(20, 20, 80).unwrap(),
        wrap_policy: WrapAroundPolicy::CutPeriodicBoundary,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let dev_gnr = device_transmission(&spec_gnr, &mesh_1d, &es_gnr, &settings).unwrap();
    assert!((dev_gnr.alignment_report.delta_e_left - shift_gnr).abs() <= 1e-12);
    let mut worst_1c = 0.0_f64;
    for (p_dev, p_bulk) in dev_gnr.points.iter().zip(&bulk_gnr.points) {
        let dt = (p_dev.transmission - p_bulk.transmission).abs();
        worst_1c = worst_1c.max(dt);
        assert!(dt <= 1e-6);
        assert!(p_dev.max_reverse_diff <= 1e-9);
        assert!(p_dev.max_ward_relative_error <= 1e-6);
    }
    println!(
        "Gate 1c (AGNR W=5 pristine 4-PL, shift=+0.12 Ha): delta_e={:.12}, worst |T_dev-T_bulk|={worst_1c:.3e}",
        dev_gnr.alignment_report.delta_e_left
    );
}

// ============================================================================
// Gate 2: Defect, asymmetric heterojunction, and broken-TRS junctions vs smatrix
// ============================================================================

#[test]
fn gate2_defect_asymmetric_and_broken_trs_junctions_vs_smatrix() {
    let settings = SolverSettings::default();
    let mesh_1d = TransverseMesh::gamma_only();

    // P2b-2a (1): 5-PL t1=1/2, t2=1 supercell shifted +0.42 with central barrier [+1.5, -0.8].
    let lead_a = scalar_chain_1d(0.0, 0.5, Some(1.0), "t");
    let mut sc_def = build_pristine_supercell(
        &lead_a,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.42,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    sc_def.blocks[0].matrix[(4, 4)] += c(1.5, 0.0);
    sc_def.blocks[0].matrix[(5, 5)] += c(-0.8, 0.0);
    let spec_def = DeviceJunctionSpec {
        left_lead: &lead_a,
        right_lead: &lead_a,
        device_supercell: &sc_def,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(2, 2, 10).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let es_2a = [-1.5, -0.5, 0.0, 0.5, 1.5, 2.5];
    let res_2a = device_transmission(&spec_def, &mesh_1d, &es_2a, &settings).unwrap();
    assert!((res_2a.alignment_report.delta_e_left - 0.42).abs() <= 1e-12);
    let (_rep, aligned_2a) = assemble_verified_junction(&spec_def, &mesh_1d).unwrap();
    let mut worst_2a = 0.0_f64;
    for p in &res_2a.points {
        let (t_sm, _r_sm) = asymmetric_smatrix_oracle(&aligned_2a[0].system, p.energy + 0.42);
        let err = (p.transmission - t_sm).abs();
        worst_2a = worst_2a.max(err);
        assert!(
            err <= 1e-6,
            "P2b-2a E={}: NEGF={} vs sm={t_sm}",
            p.energy,
            p.transmission
        );
        assert!(p.max_reverse_diff <= 1e-9);
        assert!(p.max_ward_relative_error <= 1e-6);
    }
    println!("Gate 2a (t1=1/2,t2=1 central barrier): worst |T_NEGF-T_smatrix|={worst_2a:.3e}");

    // P2b-2a (2): Analytic single-site barrier U = 2.0 in shifted 5-site uniform chain (t = -1, shift = -1.25).
    let lead_u = scalar_chain_1d(0.0, -1.0, None, "t");
    let mut sc_u = build_pristine_supercell(
        &lead_u,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        -1.25,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    sc_u.blocks[0].matrix[(2, 2)] += c(2.0, 0.0);
    let spec_u = DeviceJunctionSpec {
        left_lead: &lead_u,
        right_lead: &lead_u,
        device_supercell: &sc_u,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(1, 1, 5).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let res_u = device_transmission(&spec_u, &mesh_1d, &[-1.0, 0.0, 1.0], &settings).unwrap();
    assert!((res_u.alignment_report.delta_e_left + 1.25).abs() <= 1e-12);
    for (p, &expected) in res_u.points.iter().zip(&[3.0 / 7.0, 0.5, 3.0 / 7.0]) {
        assert!((p.transmission - expected).abs() <= 1e-6);
        assert!(p.max_reverse_diff <= 1e-9);
    }

    // P2b-2b: Asymmetric heterojunction H_L != H_R with distinct Delta E_L = -0.50, Delta E_R = +0.80.
    // Left bulk has eps_L = +0.50 (so supercell left buffer eps = 0.0 => Delta E_L = -0.50).
    // Right bulk has eps_R = +0.35 - 0.80 = -0.45 (so supercell right buffer eps = +0.35 => Delta E_R = +0.80).
    let lead_l = scalar_chain_1d(0.50, -1.0, None, "t");
    let lead_r = scalar_chain_1d(-0.45, -0.7, None, "t");
    let mut h_het = Mat::<C64>::zeros(6, 6);
    let diag = [0.0, 0.0, 0.2, -0.1, 0.35, 0.35];
    let hops = [-1.0, -0.85, -0.60, -0.75, -0.7];
    for (i, &d) in diag.iter().enumerate() {
        h_het[(i, i)] = c(d, 0.0);
    }
    for (i, &t) in hops.iter().enumerate() {
        h_het[(i, i + 1)] = c(t, 0.0);
        h_het[(i + 1, i)] = c(t, 0.0);
    }
    let sc_het = RealSpaceHamiltonian::new(
        6,
        vec![HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: h_het,
        }],
        "t",
    );
    let spec_het = DeviceJunctionSpec {
        left_lead: &lead_l,
        right_lead: &lead_r,
        device_supercell: &sc_het,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(1, 1, 6).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::default(),
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::DeviceSupercell,
    };
    let es_het = [-0.8, -0.3, 0.2, 0.7, 1.2];
    let res_het = device_transmission(&spec_het, &mesh_1d, &es_het, &settings).unwrap();
    assert!((res_het.alignment_report.delta_e_left + 0.50).abs() <= 1e-12);
    assert!((res_het.alignment_report.delta_e_right - 0.80).abs() <= 1e-12);
    let (_rep_h, aligned_h) = assemble_verified_junction(&spec_het, &mesh_1d).unwrap();
    let mut worst_2b = 0.0_f64;
    for p in &res_het.points {
        let (t_sm, _r_sm) = asymmetric_smatrix_oracle(&aligned_h[0].system, p.energy);
        let err = (p.transmission - t_sm).abs();
        worst_2b = worst_2b.max(err);
        assert!(err <= 1e-6);
        assert!(p.max_reverse_diff <= 1e-9);
        if p.transmission > 1e-6 {
            assert!(p.max_ward_relative_error <= 1e-6);
        }
    }
    println!(
        "Gate 2b (asymmetric heterojunction dE_L={:+.2}, dE_R={:+.2}): worst |T_NEGF-T_smatrix|={worst_2b:.3e}",
        res_het.alignment_report.delta_e_left, res_het.alignment_report.delta_e_right
    );

    // P2b-2c: Broken-TRS complex Peierls junction (Fixture B1 phi=0.23, 5-PL supercell N_sc=20, shift +0.19).
    let lead_b1 = complex_2orb_chain(0.23, false);
    let mut sc_b1 = build_pristine_supercell(
        &lead_b1,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.19,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    // Complex Hermitian defect in central_region (indices 8..12).
    let h0_b1 = &mut sc_b1.blocks[0].matrix;
    h0_b1[(8, 8)] += c(0.65, 0.0);
    h0_b1[(9, 9)] += c(-0.40, 0.0);
    h0_b1[(8, 9)] += c(0.15, 0.22);
    h0_b1[(9, 8)] += c(0.15, -0.22);
    h0_b1[(10, 11)] += c(-0.12, 0.18);
    h0_b1[(11, 10)] += c(-0.12, -0.18);
    let spec_b1 = DeviceJunctionSpec {
        left_lead: &lead_b1,
        right_lead: &lead_b1,
        device_supercell: &sc_b1,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(4, 4, 20).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let es_2c = [-1.6, -1.2, -0.4, 0.4, 1.2];
    let res_2c = device_transmission(&spec_b1, &mesh_1d, &es_2c, &settings).unwrap();
    assert!((res_2c.alignment_report.delta_e_left - 0.19).abs() <= 1e-12);
    let (_rep_c, aligned_c) = assemble_verified_junction(&spec_b1, &mesh_1d).unwrap();
    let mut worst_2c = 0.0_f64;
    for p in &res_2c.points {
        let (t_sm, _r_sm) = asymmetric_smatrix_oracle(&aligned_c[0].system, p.energy + 0.19);
        let err = (p.transmission - t_sm).abs();
        worst_2c = worst_2c.max(err);
        assert!(err <= 1e-6);
        assert!(p.max_reverse_diff <= 1e-6);
        if p.transmission > 1e-6 {
            assert!(p.max_ward_relative_error <= 1e-6);
        }
    }
    // Verify linear O(eta) decay of |T_LR - T_RL| on broken-TRS junction at E = -1.2.
    let mut prev_rev = f64::INFINITY;
    for &eta in &[1e-6, 1e-8, 1e-9] {
        let s = SolverSettings { eta, ..settings };
        let r = device_transmission(&spec_b1, &mesh_1d, &[-1.2], &s).unwrap();
        let d = r.points[0].max_reverse_diff;
        assert!(d < prev_rev);
        prev_rev = d;
    }
    println!(
        "Gate 2c (broken-TRS complex Peierls junction): worst |T_NEGF-T_smatrix|={worst_2c:.3e}, final |T_LR-T_RL|={prev_rev:.3e}"
    );
}

// ============================================================================
// Gate 3: All 9 fail-closed negative controls
// ============================================================================

#[test]
fn gate3_all_nine_fail_closed_negative_controls() {
    let lead = scalar_chain_1d(0.0, 0.5, Some(1.0), "t");
    let mesh = TransverseMesh::gamma_only();
    let sc_base = build_pristine_supercell(
        &lead,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        0.5,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let mapping = DeviceMapping::contiguous(2, 2, 10).unwrap();

    fn make_spec<'a>(
        lead: &'a RealSpaceHamiltonian,
        sc: &'a RealSpaceHamiltonian,
        mapping: &DeviceMapping,
    ) -> DeviceJunctionSpec<'a> {
        DeviceJunctionSpec {
            left_lead: lead,
            right_lead: lead,
            device_supercell: sc,
            axis: TransportAxis::A0,
            mapping: mapping.clone(),
            wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
            left_packing: PackingPolicy::default(),
            right_packing: PackingPolicy::default(),
            left_gauge: LeadGauge::Identity,
            right_gauge: LeadGauge::Identity,
            alignment: AlignmentMode::default(),
            tolerances: InterfaceTolerances::exact(),
            energy_frame: EnergyFrame::DeviceSupercell,
        }
    }

    // 1. Non-scalar (orbital-dependent) on-site perturbation in left_outer_pl -> OuterH00Mismatch.
    let mut sc1 = sc_base.clone();
    sc1.blocks[0].matrix[(0, 0)] += c(0.05, 0.0);
    sc1.blocks[0].matrix[(1, 1)] -= c(0.05, 0.0);
    assert!(matches!(
        assemble_verified_junction(&make_spec(&lead, &sc1, &mapping), &mesh),
        Err(DeviceJunctionError::OuterH00Mismatch { side: "left", .. })
    ));

    // 2. Unitary basis rotation Q != I on left_outer_pl under LeadGauge::Identity (preserves Tr & evals!).
    let q = unitary_u2(0.5, 0.2, -0.3);
    let sc2 = rotate_supercell_slice(&sc_base, &mapping.left_outer_pl, &q);
    assert!(matches!(
        assemble_verified_junction(&make_spec(&lead, &sc2, &mapping), &mesh),
        Err(DeviceJunctionError::OuterH00Mismatch { side: "left", .. }
            | DeviceJunctionError::OuterH01Mismatch { side: "left", .. })
    ));

    // 3. Pure relative layer phase twist e^{i 0.2} on left_outer_pl ONLY (delta_00 == 0 identically!) -> OuterH01Mismatch!
    let phase_mat = Mat::from_fn(2, 2, |i, j| {
        if i == j {
            C64::from_polar(1.0, 0.2)
        } else {
            c(0.0, 0.0)
        }
    });
    let sc3 = rotate_supercell_slice(&sc_base, &mapping.left_outer_pl, &phase_mat);
    assert!(matches!(
        assemble_verified_junction(&make_spec(&lead, &sc3, &mapping), &mesh),
        Err(DeviceJunctionError::OuterH01Mismatch { side: "left", .. })
    ));

    // 4. Swapped orbital ordering in right_outer_pl under LeadGauge::Identity -> rejected fail-closed.
    let swap = Mat::from_fn(2, 2, |i, j| if i != j { c(1.0, 0.0) } else { c(0.0, 0.0) });
    let sc4 = rotate_supercell_slice(&sc_base, &mapping.right_outer_pl, &swap);
    assert!(matches!(
        assemble_verified_junction(&make_spec(&lead, &sc4, &mapping), &mesh),
        Err(DeviceJunctionError::OuterH00Mismatch { side: "right", .. }
            | DeviceJunctionError::OuterH01Mismatch { side: "right", .. })
    ));

    // 5. Long-range intra-supercell hopping from left_outer_pl into central_region -> OuterRangeViolation.
    let mut sc5 = sc_base.clone();
    sc5.blocks[0].matrix[(0, 4)] += c(1e-4, 0.0);
    sc5.blocks[0].matrix[(4, 0)] += c(1e-4, 0.0);
    assert!(matches!(
        assemble_verified_junction(&make_spec(&lead, &sc5, &mapping), &mesh),
        Err(DeviceJunctionError::OuterRangeViolation { side: "left", .. })
    ));

    // 6a. Supercell wrap-around coupling above tol_wrap under ZeroAllInterSupercell -> WrapAroundExceeded.
    let sc_per = build_pristine_supercell(
        &lead,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::CutPeriodicBoundary,
        0.5,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert!(matches!(
        assemble_verified_junction(&make_spec(&lead, &sc_per, &mapping), &mesh),
        Err(DeviceJunctionError::WrapAroundExceeded { .. })
    ));

    // 6b. Non-seam R_t^{sc} = +-1 leakage under CutPeriodicBoundary -> WrapAroundExceeded.
    let mut sc6b = sc_per.clone();
    for blk in &mut sc6b.blocks {
        if blk.r == [1, 0, 0] {
            blk.matrix[(7, 0)] += c(1e-4, 0.0); // right_inner -> left_outer (NOT the seam!)
        } else if blk.r == [-1, 0, 0] {
            blk.matrix[(0, 7)] += c(1e-4, 0.0);
        }
    }
    let mut spec6b = make_spec(&lead, &sc6b, &mapping);
    spec6b.wrap_policy = WrapAroundPolicy::CutPeriodicBoundary;
    assert!(matches!(
        assemble_verified_junction(&spec6b, &mesh),
        Err(DeviceJunctionError::WrapAroundExceeded { .. })
    ));

    // 7. Non-unitary matrix passed to LeadGauge::Unitary -> NonUnitaryGauge.
    let mut spec7 = make_spec(&lead, &sc_base, &mapping);
    spec7.left_gauge = LeadGauge::Unitary(Mat::from_fn(2, 2, |i, j| {
        if i == j { c(1.2, 0.0) } else { c(0.0, 0.0) }
    }));
    assert!(matches!(
        assemble_verified_junction(&spec7, &mesh),
        Err(DeviceJunctionError::NonUnitaryGauge { side: "left", .. })
    ));

    // 8. Duplicate / overlapping / incomplete / out-of-bounds DeviceMapping -> InvalidMapping.
    let mut bad_map = mapping.clone();
    bad_map.central_region.pop(); // incomplete partition
    let mut spec8 = make_spec(&lead, &sc_base, &mapping);
    spec8.mapping = bad_map;
    assert!(matches!(
        assemble_verified_junction(&spec8, &mesh),
        Err(DeviceJunctionError::InvalidMapping { .. })
    ));
    let mut dup_map = mapping.clone();
    dup_map.central_region[0] = 0; // overlaps left_outer_pl
    spec8.mapping = dup_map;
    assert!(matches!(
        assemble_verified_junction(&spec8, &mesh),
        Err(DeviceJunctionError::InvalidMapping { .. })
    ));

    // 9. require_symmetric_shift triggered when Delta E_L != Delta E_R -> AsymmetricPotentialShift.
    let mut sc9 = sc_base.clone();
    // Shift right_outer_pl + right_inner_pl by +0.25 relative to left.
    for &i in &[6usize, 7, 8, 9] {
        sc9.blocks[0].matrix[(i, i)] += c(0.25, 0.0);
    }
    let mut spec9 = make_spec(&lead, &sc9, &mapping);
    spec9.alignment = AlignmentMode::AutoScalar {
        require_symmetric_shift: Some(1e-10),
    };
    assert!(matches!(
        assemble_verified_junction(&spec9, &mesh),
        Err(DeviceJunctionError::AsymmetricPotentialShift { .. })
    ));
}

// ============================================================================
// Frozen Holdouts (evaluated ONCE after Gates 1-4 pass; negf-phase2b-design.md §5)
// ============================================================================

#[test]
fn holdout_p2b_a_fcc_al_6x6_shifted() {
    let lead = fixture_fcc_al_001();
    let shift = 0.51_f64;
    let sc = build_pristine_supercell(
        &lead,
        TransportAxis::A2,
        4,
        WrapAroundPolicy::CutPeriodicBoundary,
        shift,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let mesh = TransverseMesh::uniform([6, 6], [0.0, 0.0]).unwrap();
    let es = [-0.15, -0.05, 0.05, 0.15];
    let settings = SolverSettings::default();

    let bulk = bulk_transmission(
        &lead,
        TransportAxis::A2,
        &mesh,
        &es,
        PackingPolicy::default(),
        &settings,
    )
    .unwrap();
    let spec = DeviceJunctionSpec {
        left_lead: &lead,
        right_lead: &lead,
        device_supercell: &sc,
        axis: TransportAxis::A2,
        mapping: DeviceMapping::contiguous(8, 8, 32).unwrap(),
        wrap_policy: WrapAroundPolicy::CutPeriodicBoundary,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    let dev = device_transmission(&spec, &mesh, &es, &settings).unwrap();
    assert!((dev.alignment_report.delta_e_left - shift).abs() <= 1e-12);
    assert!((dev.alignment_report.delta_e_right - shift).abs() <= 1e-12);
    let mut worst_dt = 0.0_f64;
    for (pd, pb) in dev.points.iter().zip(&bulk.points) {
        let dt = (pd.transmission - pb.transmission).abs();
        worst_dt = worst_dt.max(dt);
        assert!(dt <= 1e-6);
        assert!(pd.max_reverse_diff <= 1e-9);
        if pd.transmission > 1e-6 {
            assert!(pd.max_ward_relative_error <= 1e-6);
        }
    }
    println!(
        "Holdout P2b-A (fcc Al 6x6 pristine 4-PL, shift=+0.51 Ha): PASS, dE={:.12}, worst |T_dev-T_bulk|={worst_dt:.3e}",
        dev.alignment_report.delta_e_left
    );
}

#[test]
fn holdout_p2b_b_agnr_w7_edge_impurity() {
    let lead = fixture_agnr(7, -0.05);
    let shift = -0.29_f64;
    let n_pl_dim = 28; // 2 * (2*7)
    let mut sc = build_pristine_supercell(
        &lead,
        TransportAxis::A0,
        5,
        WrapAroundPolicy::ZeroAllInterSupercell,
        shift,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    // Substitutional edge impurity (+0.08 Ha) on edge dimer orbitals (0, 1) of central PL (index 2*28 = 56).
    let c0 = 2 * n_pl_dim;
    sc.blocks[0].matrix[(c0, c0)] += c(0.08, 0.0);
    sc.blocks[0].matrix[(c0 + 1, c0 + 1)] += c(0.08, 0.0);

    let mesh = TransverseMesh::gamma_only();
    let es = [-0.08, -0.03, 0.0, 0.03, 0.08];
    let settings = SolverSettings::default();
    let spec = DeviceJunctionSpec {
        left_lead: &lead,
        right_lead: &lead,
        device_supercell: &sc,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(n_pl_dim, n_pl_dim, 5 * n_pl_dim).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(1e-12),
        },
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::LeftLead,
    };
    // P2b Amendment 1 (`docs/research/negf-phase2b-design.md` §7): AGNR uses Hartree
    // energy scale |t_1| = 2.7 eV = 0.09922 Ha, so default eta = 1e-9 Ha has 10x larger
    // dimensionless broadening eta/|t_1| = 1.01e-8 (producing exact linear O(eta) dwell-time
    // attenuation dT = -1.047e-6 at E = +0.08 Ha). Evaluate BOTH default eta = 1e-9 Ha and
    // dimensionless-matched eta = 1e-10 Ha (eta/|t_1| ~ 1e-9), asserting |T - T_sm| <= 1e-6
    // at eta = 1e-10 Ha and Richardson O(eta) convergence |(10*T(1e-10) - T(1e-9))/9 - T_sm| <= 1e-8.
    let dev_1e9 = device_transmission(&spec, &mesh, &es, &settings).unwrap();
    let settings_matched = SolverSettings {
        eta: 1e-10,
        ..settings
    };
    let dev_1e10 = device_transmission(&spec, &mesh, &es, &settings_matched).unwrap();
    assert!((dev_1e9.alignment_report.delta_e_left - shift).abs() <= 1e-12);
    assert!((dev_1e10.alignment_report.delta_e_left - shift).abs() <= 1e-12);
    let (_rep, aligned) = assemble_verified_junction(&spec, &mesh).unwrap();
    let mut worst_err_1e10 = 0.0_f64;
    let mut worst_err_1e9 = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    for (p9, p10) in dev_1e9.points.iter().zip(&dev_1e10.points) {
        let (t_sm, _r_sm) = asymmetric_smatrix_oracle(&aligned[0].system, p9.energy + shift);
        let err9 = (p9.transmission - t_sm).abs();
        let err10 = (p10.transmission - t_sm).abs();
        let t_rich = (10.0 * p10.transmission - p9.transmission) / 9.0;
        let rich_err = (t_rich - t_sm).abs();
        worst_err_1e9 = worst_err_1e9.max(err9);
        worst_err_1e10 = worst_err_1e10.max(err10);
        worst_richardson = worst_richardson.max(rich_err);
        println!(
            "Holdout P2b-B AGNR W=7 E={:+.2} Ha: T(1e-9)={:.9}, T(1e-10)={:.9}, T_sm={t_sm:.9}, |dT9|={err9:.2e}, |dT10|={err10:.2e}, |rich|={rich_err:.2e}",
            p9.energy, p9.transmission, p10.transmission
        );
        let lin_err = ((p9.transmission - t_sm) - 10.0 * (p10.transmission - t_sm)).abs();
        assert!(err10 <= 1e-6);
        assert!(rich_err <= 1e-8);
        assert!(lin_err <= 1e-8);
        assert!(p9.max_reverse_diff <= 1e-9);
        assert!(p10.max_reverse_diff <= 1e-9);
        if p9.transmission > 1e-6 {
            assert!(p9.max_ward_relative_error <= 1e-6);
            assert!(p10.max_ward_relative_error <= 1e-6);
        }
    }
    println!(
        "Holdout P2b-B (AGNR W=7 5-PL edge impurity, shift=-0.29 Ha): PASS, worst |dT(1e-9)|={worst_err_1e9:.3e}, |dT(1e-10)|={worst_err_1e10:.3e}, |Richardson|={worst_richardson:.3e}"
    );
}

#[test]
fn holdout_p2b_c_asymmetric_broken_trs_and_rotated_gauge() {
    let lead_l = complex_2orb_chain(0.41, false);
    let lead_r = complex_2orb_chain(-0.29, true);
    let ul = unitary_u4();
    let de_l = 0.33_f64;
    let de_r = -0.61_f64;

    // Build exact 4-orbital left & right PL blocks.
    let pl_l = dft_negf::principal_layer::build_principal_layer(
        &lead_l,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let pl_r = dft_negf::principal_layer::build_principal_layer(
        &lead_r,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let ul_h = adjoint(&ul);
    let hl00_rot = &ul_h * &pl_l.lead.h00 * &ul;
    let hl01_rot = &ul_h * &pl_l.lead.h01 * &ul;

    // 20-orbital device supercell: [L1(4) | L2(4) | C(4) | R2(4) | R1(4)].
    let mut h_sc = Mat::<C64>::zeros(20, 20);
    // Left buffers (shifted by +de_l and rotated by U_L).
    for i in 0..4 {
        for j in 0..4 {
            let s = if i == j { c(de_l, 0.0) } else { c(0.0, 0.0) };
            h_sc[(i, j)] = hl00_rot[(i, j)] + s;
            h_sc[(4 + i, 4 + j)] = hl00_rot[(i, j)] + s;
            h_sc[(i, 4 + j)] = hl01_rot[(i, j)];
            h_sc[(4 + j, i)] = hl01_rot[(i, j)].conj();
        }
    }
    // Right buffers (shifted by +de_r, Identity gauge).
    for i in 0..4 {
        for j in 0..4 {
            let s = if i == j { c(de_r, 0.0) } else { c(0.0, 0.0) };
            h_sc[(12 + i, 12 + j)] = pl_r.lead.h00[(i, j)] + s;
            h_sc[(16 + i, 16 + j)] = pl_r.lead.h00[(i, j)] + s;
            h_sc[(12 + i, 16 + j)] = pl_r.lead.h01[(i, j)];
            h_sc[(16 + j, 12 + i)] = pl_r.lead.h01[(i, j)].conj();
        }
    }
    // Central 4-orbital complex Hermitian scattering block + couplings to L2 (4..8) and R2 (12..16).
    for i in 0..4 {
        h_sc[(8 + i, 8 + i)] = c(0.15 * (i as f64) - 0.25, 0.0);
        if i + 1 < 4 {
            let v = C64::from_polar(-0.4, 0.27 * ((i + 1) as f64));
            h_sc[(8 + i, 9 + i)] = v;
            h_sc[(9 + i, 8 + i)] = v.conj();
        }
        // Couplings L2 -> C and C -> R2.
        let vl = C64::from_polar(-0.55, 0.19 * ((i + 1) as f64));
        let vr = C64::from_polar(-0.48, -0.23 * ((i + 1) as f64));
        h_sc[(4 + i, 8 + i)] = vl;
        h_sc[(8 + i, 4 + i)] = vl.conj();
        h_sc[(8 + i, 12 + i)] = vr;
        h_sc[(12 + i, 8 + i)] = vr.conj();
    }

    let sc_hr = RealSpaceHamiltonian::new(
        20,
        vec![HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: h_sc,
        }],
        "t",
    );
    let mesh = TransverseMesh::gamma_only();
    let es = [-1.1, -0.4, 0.2, 0.8];
    let settings = SolverSettings::default();
    let spec = DeviceJunctionSpec {
        left_lead: &lead_l,
        right_lead: &lead_r,
        device_supercell: &sc_hr,
        axis: TransportAxis::A0,
        mapping: DeviceMapping::contiguous(4, 4, 20).unwrap(),
        wrap_policy: WrapAroundPolicy::ZeroAllInterSupercell,
        left_packing: PackingPolicy::default(),
        right_packing: PackingPolicy::default(),
        left_gauge: LeadGauge::Unitary(ul.clone()),
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::default(),
        tolerances: InterfaceTolerances::exact(),
        energy_frame: EnergyFrame::DeviceSupercell,
    };
    let dev = device_transmission(&spec, &mesh, &es, &settings).unwrap();
    assert!((dev.alignment_report.delta_e_left - de_l).abs() <= 1e-12);
    assert!((dev.alignment_report.delta_e_right - de_r).abs() <= 1e-12);
    let (_rep, aligned) = assemble_verified_junction(&spec, &mesh).unwrap();

    // Exact lead-swap reversal of the assembled TwoTerminalSystem: swap left/right roles.
    let sys = &aligned[0].system;
    let sys_swapped = TwoTerminalSystem {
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
    };

    let mut worst_err = 0.0_f64;
    let mut worst_swap = 0.0_f64;
    for p in &dev.points {
        let (t_sm, _r_sm) = asymmetric_smatrix_oracle(sys, p.energy);
        let p_swap =
            dft_negf::two_terminal::transmission_at(&sys_swapped, p.energy, &settings).unwrap();
        let err = (p.transmission - t_sm).abs();
        let swap_err = (p.transmission - p_swap.transmission_reverse)
            .abs()
            .max((p.transmission_reverse - p_swap.transmission).abs());
        worst_err = worst_err.max(err);
        worst_swap = worst_swap.max(swap_err);
        assert!(err <= 1e-6);
        assert!(swap_err <= 1e-11);
        assert!(p.max_reverse_diff <= 1e-6);
        if p.transmission > 1e-6 {
            assert!(p.max_ward_relative_error <= 1e-6);
        }
    }
    println!(
        "Holdout P2b-C (asymmetric broken-TRS + U_L in U(4)): PASS, dE_L={:+.6}, dE_R={:+.6}, worst |T_NEGF-T_sm|={worst_err:.3e}, worst lead-swap={worst_swap:.3e}",
        dev.alignment_report.delta_e_left, dev.alignment_report.delta_e_right
    );
}
