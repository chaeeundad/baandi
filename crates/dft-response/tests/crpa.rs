//! R4B-CRPA slice 1 core gates (design `docs/roadmap/crpa-r4-design.md`
//! sections 4-6; ADR 0063), synthetic data only:
//! - `add_weighted` with constant weights is bit-identical to `add` (R2/R3);
//!   zero-weight columns are skipped, positive weights need D < 0;
//! - occupation pairing: the folded weighted chi0 with fractional
//!   occupations equals the unfolded complex-frequency sum over all ordered
//!   pairs on a time-reversal-symmetric plane-wave model (1e-12 relative);
//! - constraint factors: weighted == band on an isolated manifold, the R2
//!   weight `s_k` bit for bit, projector invariance under `U -> U Q`, guard;
//! - limits: no screening U == V exactly; empty target equals the full RPA
//!   through an independent eps~^-1 path (Hermitian EVD), 1e-10 relative;
//!   q = 0 macroscopic tensor equals `dielectric::optical` (1e-12);
//! - Loewner order `V >= U_r >= U_full`; covariance of the tensor under a
//!   unitary rotation of the orbitals (1e-10); reductions on a known tensor.
//!
//! Fast gate: `cargo test -p dft-response --test crpa -- --nocapture`
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_response::{
    chi0::{Accumulator, Chi0},
    coulomb::{MeshCell, Q0Scheme},
    crpa::{
        BandFactor, FiniteQ, OpticalQ, Scheme, WeightStats, column_weights, constraint,
        contract_finite, contract_optical, element, loewner_margin, reductions,
    },
    dielectric,
};
use num_complex::Complex64 as C;

/// Degenerate limit off (tolerance 0): the explicit quotient everywhere.
const LIMIT: dft_response::crpa::DegenerateLimit = dft_response::crpa::DegenerateLimit {
    tolerance: 0.,
    theta: None,
    k_left: 0,
    k_right: 1,
    right_start: 0,
};
use std::f64::consts::PI;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
    fn c(&mut self) -> C {
        C::new(self.next(), self.next())
    }
    fn matrix(&mut self, r: usize, c: usize) -> ComplexMatrix {
        let mut m = ComplexMatrix::zeros(r, c).unwrap();
        for z in m.as_mut_slice() {
            *z = self.c();
        }
        m
    }
}

fn bits(m: &ComplexMatrix) -> Vec<u64> {
    m.as_slice()
        .iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

#[test]
fn constant_weights_are_bit_identical_to_add() {
    let mut rng = Rng(7);
    let (n, t) = (11, 9);
    let pairs = rng.matrix(n, t);
    let delta: Vec<f64> = (0..t).map(|j| -0.1 - 0.05 * j as f64).collect();
    let slopes: Vec<[C; 3]> = (0..t).map(|_| [rng.c(), rng.c(), rng.c()]).collect();
    for optical in [false, true] {
        let freq = [0., 0.3, 1.7];
        let mut a = Accumulator::new(n, &freq, optical, 2).unwrap();
        let mut b = Accumulator::new(n, &freq, optical, 2).unwrap();
        let s = optical.then_some(slopes.as_slice());
        a.add(&pairs, &delta, 0.0123, s).unwrap();
        b.add_weighted(&pairs, &delta, &vec![0.0123; t], s).unwrap();
        let (a, b) = (
            a.reduce(&dft_mpi::Comm::Single).unwrap(),
            b.reduce(&dft_mpi::Comm::Single).unwrap(),
        );
        for w in 0..freq.len() {
            assert_eq!(bits(&a.body[w]), bits(&b.body[w]));
            assert_eq!(bits(&a.wings[w]), bits(&b.wings[w]));
        }
        if optical {
            for (x, y) in a.head.iter().zip(&b.head) {
                for (p, q) in x.iter().flatten().zip(y.iter().flatten()) {
                    assert_eq!(p.re.to_bits(), q.re.to_bits());
                    assert_eq!(p.im.to_bits(), q.im.to_bits());
                }
            }
        }
        assert_eq!(a.transitions, b.transitions);
    }
    // Zero weight: skipped (any sign of D); positive weight needs D < 0.
    let mut acc = Accumulator::new(n, &[0.2], false, 1).unwrap();
    let mut d = delta.clone();
    d[2] = 0.4;
    let mut w = vec![0.01; t];
    w[2] = 0.;
    acc.add_weighted(&pairs, &d, &w, None).unwrap();
    w[2] = 1e-300;
    assert!(acc.add_weighted(&pairs, &d, &w, None).is_err());
    w[2] = -1.;
    assert!(acc.add_weighted(&pairs, &delta, &w, None).is_err());
}

/// Plane-wave model on a 1D lattice along x (cubic cell a, basis G = -L..L
/// in units of 2 pi / a): H(k) = |k+G|^2 / 2 delta + V_{G - G'} with a
/// real even potential (time-reversal symmetric). Eigenpairs at any k.
fn model_states(k: f64, a: f64, l: i32) -> (Vec<f64>, ComplexMatrix) {
    let b = 2. * PI / a;
    let n = (2 * l + 1) as usize;
    let mut h = ComplexMatrix::zeros(n, n).unwrap();
    let pot = |d: i32| -> f64 {
        match d.abs() {
            0 => 0.,
            1 => -0.31,
            2 => 0.12,
            3 => -0.05,
            _ => 0.,
        }
    };
    for i in 0..n {
        for j in 0..n {
            let (gi, gj) = (i as i32 - l, j as i32 - l);
            let mut v = pot(gi - gj);
            if i == j {
                v += 0.5 * (b * (k + gi as f64)).powi(2);
            }
            h[(i, j)] = C::new(v, 0.);
        }
    }
    let (e, v) = hermitian_eigh(&h).unwrap();
    (e, v)
}

#[test]
fn fractional_occupations_fold_by_time_reversal() {
    // k set symmetric about -q/2 (closed under k -> -k - q without wrapping).
    let (a, l, q) = (5.0_f64, 4, 0.25);
    let ks = [-0.5, -0.25, 0., 0.25];
    let nb = 5;
    let (mu, theta) = (0.35, 0.08);
    let fd = |e: f64| 1. / (1. + ((e - mu) / theta).exp());
    let omega = [0., 0.21, 0.9];
    let s_k = 2. / ks.len() as f64 / a.powi(3);
    let gs: Vec<i32> = (-3..=3).collect(); // response G (units 2 pi / a)
    let ng = gs.len();
    let width = 2 * l + 1;
    // rho^k_nm(q+G) = sum_G1 conj(c_nk(G1)) c_m,k+q(G1 + G).
    let rho = |cl: &ComplexMatrix, cr: &ComplexMatrix, n: usize, m: usize, g: i32| -> C {
        let mut s = C::default();
        for i in 0..width {
            let j = i + g;
            if (0..width).contains(&j) {
                s += cl[(i as usize, n)].conj() * cr[(j as usize, m)];
            }
        }
        s
    };
    let mut folded = Accumulator::new(ng, &omega, false, 1).unwrap();
    let mut unfolded = vec![ComplexMatrix::zeros(ng, ng).unwrap(); omega.len()];
    let mut stats = WeightStats::default();
    for &k in &ks {
        let (el, cl) = model_states(k, a, l);
        let (er, cr) = model_states(k + q, a, l);
        // Folded: every band with f > 0 at k against every band with f < 1.
        let left: Vec<BandFactor> = (0..nb)
            .map(|n| BandFactor {
                occupation: fd(el[n]),
                weight: 0.,
                in_window: false,
            })
            .collect();
        let right: Vec<BandFactor> = (0..nb)
            .map(|m| BandFactor {
                occupation: fd(er[m]),
                weight: 0.,
                in_window: false,
            })
            .collect();
        let mut pairs = ComplexMatrix::zeros(ng, nb * nb).unwrap();
        let mut delta = Vec::new();
        for n in 0..nb {
            for m in 0..nb {
                for (gi, &g) in gs.iter().enumerate() {
                    pairs[(gi, n * nb + m)] = rho(&cl, &cr, n, m, g);
                }
                delta.push(el[n] - er[m]);
            }
        }
        let mut w = Vec::new();
        column_weights(
            Scheme::None,
            &left,
            &right,
            &delta,
            s_k,
            1e-6,
            &LIMIT,
            &mut w,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut stats,
        )
        .unwrap();
        folded.add_weighted(&pairs, &delta, &w, None).unwrap();
        // Unfolded: sum over ALL ordered pairs (f_n - f_m) / (i w + e_n - e_m).
        for (wi, &om) in omega.iter().enumerate() {
            for n in 0..nb {
                for m in 0..nb {
                    let df = fd(el[n]) - fd(er[m]);
                    if df == 0. {
                        continue;
                    }
                    let f = C::new(df * s_k, 0.) / C::new(el[n] - er[m], om);
                    for gi in 0..ng {
                        for gj in 0..ng {
                            unfolded[wi][(gi, gj)] +=
                                f * pairs[(gi, n * nb + m)] * pairs[(gj, n * nb + m)].conj();
                        }
                    }
                }
            }
        }
    }
    // The unfolded Adler-Wiser sum `s_k sum_{all n, m} (f_n - f_m) / (i w +
    // e_n - e_m)` over the k set closed under k -> -k - q: each ordered pair
    // with f_n > f_m and its time-reversed partner give `2 D / (D^2 + w^2)`.
    let folded = folded.reduce(&dft_mpi::Comm::Single).unwrap();
    for (wi, u) in unfolded.iter().enumerate() {
        let scale = u.as_slice().iter().map(|z| z.norm()).fold(0., f64::max);
        let diff = folded.body[wi]
            .as_slice()
            .iter()
            .zip(u.as_slice())
            .map(|(a, b)| (a - b).norm())
            .fold(0., f64::max);
        println!(
            "w = {}: max |folded - unfolded| / max = {:.2e}",
            omega[wi],
            diff / scale
        );
        assert!(diff <= 1e-12 * scale, "w index {wi}: {diff:e} of {scale:e}");
    }
    assert!(stats.kept > 0);
}

#[test]
fn constraint_factors_and_guard() {
    let f = |occupation: f64, weight: f64, in_window: bool| BandFactor {
        occupation,
        weight,
        in_window,
    };
    // R2/R3 reduction: c = 1, f in {0, 1} gives s_k bit for bit.
    let mut w = Vec::new();
    let mut st = WeightStats::default();
    let s_k = 0.0123456789;
    column_weights(
        Scheme::Weighted,
        &[f(1., 0., false), f(1., 0., false)],
        &[f(0., 0., false)],
        &[-0.3, -0.2],
        s_k,
        1e-6,
        &LIMIT,
        &mut w,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut st,
    )
    .unwrap();
    assert!(w.iter().all(|x| x.to_bits() == s_k.to_bits()));
    // Isolated manifold: weighted equals band (p exactly 1 or 0 up to roundoff).
    let mut rng = Rng(3);
    for _ in 0..50 {
        let pin = 1. - 1e-16 * rng.next().abs();
        let l = f(1., pin, true);
        let r_in = f(0.3, pin, true);
        let r_out = f(0., 0., false);
        let a = constraint(Scheme::Weighted, l, r_in);
        let b = constraint(Scheme::Band, l, r_in);
        assert!((a - b).abs() <= 1e-12, "{a} {b}");
        assert_eq!(constraint(Scheme::Weighted, l, r_out), 1.);
        assert_eq!(constraint(Scheme::Band, l, r_out), 1.);
    }
    // Projector invariance: p = sum_i |U_mi|^2 is unchanged by U -> U Q.
    let u = {
        let a = rng.matrix(7, 3);
        // Orthonormalize the columns (Gram-Schmidt).
        let mut q = a.clone();
        for j in 0..3 {
            for i in 0..j {
                let d: C = (0..7).map(|r| q[(r, i)].conj() * q[(r, j)]).sum();
                for r in 0..7 {
                    let v = q[(r, i)] * d;
                    q[(r, j)] -= v;
                }
            }
            let nrm = (0..7).map(|r| q[(r, j)].norm_sqr()).sum::<f64>().sqrt();
            for r in 0..7 {
                q[(r, j)] /= nrm;
            }
        }
        q
    };
    let rot = {
        let h = rng.matrix(3, 3);
        let mut herm = ComplexMatrix::zeros(3, 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                herm[(i, j)] = h[(i, j)] + h[(j, i)].conj();
            }
        }
        let (l, v) = hermitian_eigh(&herm).unwrap();
        // exp(i H) = V diag(e^{i l}) V^H
        let mut out = ComplexMatrix::zeros(3, 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                out[(i, j)] = (0..3)
                    .map(|k| v[(i, k)] * C::from_polar(1., l[k]) * v[(j, k)].conj())
                    .sum();
            }
        }
        out
    };
    let uq = gemm(&u, MatrixOp::Identity, &rot, MatrixOp::Identity).unwrap();
    for m in 0..7 {
        let p: f64 = (0..3).map(|i| u[(m, i)].norm_sqr()).sum();
        let pq: f64 = (0..3).map(|i| uq[(m, i)].norm_sqr()).sum();
        assert!((p - pq).abs() < 1e-14 && (-1e-15..=1. + 1e-15).contains(&p));
    }
    // Guard: weight > 1e-12 with |D| < floor rejects; tiny weight drops.
    let mut st = WeightStats::default();
    let e = column_weights(
        Scheme::Weighted,
        &[f(0.7, 0.2, true)],
        &[f(0.4, 0.3, true)],
        &[-1e-8],
        1.,
        1e-6,
        &LIMIT,
        &mut w,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut st,
    );
    assert!(e.is_err());
    // c = 1 - p_n p_m at roundoff level (an isolated target, p = 1 +- ulp)
    // is an exact zero (`CONSTRAINT_ZERO`): removed, never kept or dropped
    // depending on the rounding (rank-count independent classification).
    let removed = st.removed;
    column_weights(
        Scheme::Weighted,
        &[f(0.7, 1. - 1e-15, true)],
        &[f(0.4, 1., true)],
        &[-1e-8],
        1.,
        1e-6,
        &LIMIT,
        &mut w,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut st,
    )
    .unwrap();
    assert_eq!((w[0], st.dropped, st.removed), (0., 0, removed + 1));
    assert_eq!(
        constraint(
            Scheme::Weighted,
            f(0.7, 1. - 1e-15, true),
            f(0.4, 1. + 1e-16, true)
        ),
        0.
    );
    let c = constraint(Scheme::Weighted, f(0.7, 1. - 1e-9, true), f(0.4, 1., true));
    assert!(c > 0. && c < 2e-9);
    // Band scheme removes the intra-window pair exactly.
    column_weights(
        Scheme::Band,
        &[f(0.7, 0.2, true)],
        &[f(0.4, 0.3, true)],
        &[-1e-8],
        1.,
        1e-6,
        &LIMIT,
        &mut w,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut st,
    )
    .unwrap();
    assert_eq!((w[0], st.removed), (0., removed + 2));
}

/// Random chi0 (NSD) from random transitions; `keep[j]` scales column j.
fn random_chi0(n: usize, t: usize, freq: &[f64], keep: &[f64], optical: bool, seed: u64) -> Chi0 {
    let mut rng = Rng(seed);
    let mut pairs = rng.matrix(n, t);
    for z in pairs.as_mut_slice() {
        *z *= 0.6;
    }
    let delta: Vec<f64> = (0..t).map(|j| -0.25 - 0.13 * j as f64).collect();
    let slopes: Vec<[C; 3]> = (0..t).map(|_| [rng.c(), rng.c(), rng.c()]).collect();
    let weights: Vec<f64> = keep.iter().map(|k| 0.02 * k).collect();
    let mut acc = Accumulator::new(n, freq, optical, 1).unwrap();
    acc.add_weighted(
        &pairs,
        &delta,
        &weights,
        optical.then_some(slopes.as_slice()),
    )
    .unwrap();
    acc.reduce(&dft_mpi::Comm::Single).unwrap()
}

/// Independent path: `S^H eps~^-1 S` with eps~^-1 from the Hermitian EVD.
fn evd_tensor(chi0: &ComplexMatrix, norms: &[f64], m: &ComplexMatrix) -> ComplexMatrix {
    let n = norms.len();
    let sv: Vec<f64> = norms.iter().map(|g| (4. * PI).sqrt() / g).collect();
    let mut e = ComplexMatrix::zeros(n, n).unwrap();
    for i in 0..n {
        for j in 0..n {
            let x = 0.5 * (chi0[(i, j)] + chi0[(j, i)].conj()) * sv[i] * sv[j];
            e[(i, j)] = C::new(f64::from(i == j), 0.) - x;
        }
    }
    let (l, v) = hermitian_eigh(&e).unwrap();
    let mut s = m.clone();
    for c in 0..s.cols() {
        for (g, z) in s.column_mut(c).iter_mut().enumerate() {
            *z *= sv[g];
        }
    }
    // S^H V diag(1/l) V^H S
    let y = gemm(&v, MatrixOp::Adjoint, &s, MatrixOp::Identity).unwrap();
    let mut yl = y.clone();
    for c in 0..yl.cols() {
        for (k, z) in yl.column_mut(c).iter_mut().enumerate() {
            *z /= l[k];
        }
    }
    gemm(&y, MatrixOp::Adjoint, &yl, MatrixOp::Identity).unwrap()
}

fn max_rel(a: &ComplexMatrix, b: &ComplexMatrix) -> f64 {
    let scale = b.as_slice().iter().map(|z| z.norm()).fold(0., f64::max);
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max)
        / scale
}

#[test]
fn limits_loewner_and_covariance_at_finite_q() {
    let (ng, t, norb) = (13, 20, 2);
    let freq = [0., 0.4];
    let mut rng = Rng(21);
    let m = rng.matrix(ng, norb * norb);
    let norms: Vec<f64> = (0..ng).map(|g| 0.45 + 0.37 * g as f64).collect();
    let rows: Vec<usize> = (0..ng).collect();
    let q = FiniteQ {
        m: &m,
        bare_norms: &norms,
        response_rows: &rows,
    };
    // 1. No screening: U == V exactly.
    let zero = random_chi0(ng, t, &freq, &vec![0.; t], false, 5);
    let (v, u, _) = contract_finite(&q, Some(&zero)).unwrap();
    for uw in &u {
        assert_eq!(bits(uw), bits(&v));
    }
    // 2. Empty target (all c = 1): independent eps~^-1 path, 1e-10 relative.
    let full = random_chi0(ng, t, &freq, &vec![1.; t], false, 5);
    let (v, u_full, stats) = contract_finite(&q, Some(&full)).unwrap();
    for (w, uw) in u_full.iter().enumerate() {
        let reference = evd_tensor(&full.body[w], &norms, &m);
        let d = max_rel(uw, &reference);
        println!(
            "finite q, w index {w}: |U - U_evd| / max = {d:.2e}, min pivot {:.3}",
            stats.min_pivot
        );
        assert!(d < 1e-10);
    }
    // 3. Loewner order V >= U_r >= U_full (c in [0, 1]).
    let keep: Vec<f64> = (0..t)
        .map(|j| (0.5 + rng.next()).clamp(0., 1.) * f64::from(j % 3 != 0))
        .collect();
    let part = random_chi0(ng, t, &freq, &keep, false, 5);
    let (_, u_r, _) = contract_finite(&q, Some(&part)).unwrap();
    for w in 0..freq.len() {
        let a = loewner_margin(&v, &u_r[w]).unwrap();
        let b = loewner_margin(&u_r[w], &u_full[w]).unwrap();
        println!("Loewner margins: V - U_r {a:.3e}, U_r - U_full {b:.3e}");
        assert!(a >= -1e-12 && b >= -1e-12);
    }
    // Static U below the U at finite imaginary frequency (screening decays).
    let c = loewner_margin(&u_r[1], &u_r[0]).unwrap();
    assert!(c >= -1e-12, "U(i w) >= U(0): {c:e}");
    // 4. Covariance under a unitary rotation Q of the orbitals:
    // M'_ij = sum_ab conj(Q_ai) M_ab Q_bj, T' = four-index transform of T.
    let qr = {
        let h = rng.matrix(norb, norb);
        let mut herm = ComplexMatrix::zeros(norb, norb).unwrap();
        for i in 0..norb {
            for j in 0..norb {
                herm[(i, j)] = h[(i, j)] + h[(j, i)].conj();
            }
        }
        let (l, vv) = hermitian_eigh(&herm).unwrap();
        let mut out = ComplexMatrix::zeros(norb, norb).unwrap();
        for i in 0..norb {
            for j in 0..norb {
                out[(i, j)] = (0..norb)
                    .map(|k| vv[(i, k)] * C::from_polar(1., l[k]) * vv[(j, k)].conj())
                    .sum();
            }
        }
        out
    };
    let mut m2 = ComplexMatrix::zeros(ng, norb * norb).unwrap();
    for g in 0..ng {
        for i in 0..norb {
            for j in 0..norb {
                let mut s = C::default();
                for a in 0..norb {
                    for b in 0..norb {
                        s += qr[(a, i)].conj() * m[(g, a * norb + b)] * qr[(b, j)];
                    }
                }
                m2[(g, i * norb + j)] = s;
            }
        }
    }
    let q2 = FiniteQ {
        m: &m2,
        bare_norms: &norms,
        response_rows: &rows,
    };
    let (_, u2, _) = contract_finite(&q2, Some(&part)).unwrap();
    let n = norb;
    let mut worst = 0_f64;
    let scale = u_r[0]
        .as_slice()
        .iter()
        .map(|z| z.norm())
        .fold(0., f64::max);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    // U'_{ij,kl} = sum conj(Q_ai) Q_bj conj(Q_ck) Q_dl U_{ab,cd}.
                    let mut s = C::default();
                    for a in 0..n {
                        for b in 0..n {
                            for c in 0..n {
                                for d in 0..n {
                                    s += qr[(a, i)].conj()
                                        * qr[(b, j)]
                                        * qr[(c, k)].conj()
                                        * qr[(d, l)]
                                        * element(&u_r[0], n, a, b, c, d);
                                }
                            }
                        }
                    }
                    worst = worst.max((s - element(&u2[0], n, i, j, k, l)).norm());
                }
            }
        }
    }
    println!("covariance defect {:.2e}", worst / scale);
    assert!(worst < 1e-10 * scale);
}

#[test]
fn optical_limits_and_macroscopic_tensor() {
    let (ng, t, norb) = (11, 16, 2);
    let freq = [0., 0.5];
    let mut rng = Rng(31);
    let m = rng.matrix(ng, norb * norb);
    let mut norms: Vec<f64> = (0..ng).map(|g| 0.5 * g as f64 + 0.1).collect();
    norms[0] = 0.;
    let rows: Vec<usize> = (0..ng).collect();
    let cell = MeshCell::new([[1.1, 0.1, 0.], [0., 0.9, 0.2], [0., 0., 1.3]], [3, 3, 3]).unwrap();
    for scheme in [Q0Scheme::Madelung, Q0Scheme::MiniBz, Q0Scheme::Sphere] {
        let q = OpticalQ {
            m: &m,
            bare_norms: &norms,
            response_rows: &rows,
            prefactor: 0.01,
            cell: &cell,
            scheme,
        };
        let zero = random_chi0(ng, t, &freq, &vec![0.; t], true, 9);
        let o = contract_optical(&q, Some(&zero)).unwrap();
        let (v, head_v, u) = (o.v, o.head_v, o.u);
        for (uw, h) in &u {
            assert_eq!(bits(uw), bits(&v), "{scheme:?}: no screening U == V");
            assert_eq!(h.head.to_bits(), head_v.to_bits());
        }
        let full = random_chi0(ng, t, &freq, &vec![1.; t], true, 9);
        let o = contract_optical(&q, Some(&full)).unwrap();
        let (v, u, stats) = (o.v, o.u, o.stats);
        for (w, (uw, h)) in u.iter().enumerate() {
            let reference = dielectric::optical(&full, w, &norms).unwrap();
            let mut d = 0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    d = d.max((h.epsilon[a][b] - reference.with_local_fields[a][b]).abs());
                }
            }
            println!(
                "{scheme:?} w {w}: |E - eps_M(LF)| {d:.2e}, head {:.6e}, min pivot {:.3}",
                h.head, stats.min_pivot
            );
            assert!(d < 1e-12);
            assert!(loewner_margin(&v, uw).unwrap() >= -1e-12);
        }
    }
}

#[test]
fn degenerate_group_mean_makes_weighted_chi0_basis_independent() {
    // One left band against a degenerate pair of right bands, in two bases
    // related by a 2x2 rotation R: columns rho' = rho R, weights p' from the
    // rotated gauge rows. Per-band weights differ; group means do not.
    let mut rng = Rng(77);
    let ng = 9;
    let rho = rng.matrix(ng, 2);
    let gauge = rng.matrix(2, 3); // rows of U for the two degenerate bands
    let (c, s) = (0.6_f64, 0.8_f64);
    let rot = [
        [C::new(c, 0.), C::new(-s, 0.1)],
        [C::new(s, 0.1), C::new(c, 0.)],
    ];
    // Make rot unitary: normalize columns of [[c, -s'], [s', c]] with complex entries.
    let norm0 = (rot[0][0].norm_sqr() + rot[1][0].norm_sqr()).sqrt();
    let r = [
        [rot[0][0] / norm0, -(rot[1][0] / norm0).conj()],
        [rot[1][0] / norm0, (rot[0][0] / norm0).conj()],
    ];
    let mut rho2 = ComplexMatrix::zeros(ng, 2).unwrap();
    let mut gauge2 = ComplexMatrix::zeros(2, 3).unwrap();
    for b in 0..2 {
        for g in 0..ng {
            rho2[(g, b)] = (0..2).map(|a| rho[(g, a)] * r[a][b]).sum();
        }
        for i in 0..3 {
            // Rows transform with conj(R)^T: U' = R^T U for columns rho R.
            gauge2[(b, i)] = (0..2).map(|a| r[a][b] * gauge[(a, i)]).sum();
        }
    }
    let p = |u: &ComplexMatrix, b: usize| (0..3).map(|i| u[(b, i)].norm_sqr()).sum::<f64>() * 0.2;
    let energies = [0.4, 0.4];
    let chi = |pairs: &ComplexMatrix, u: &ComplexMatrix, average: bool| {
        let mut w = [p(u, 0), p(u, 1)];
        if average {
            dft_response::crpa::degenerate_group_mean(&energies, &mut w, 1e-6);
        }
        let left = [BandFactor {
            occupation: 1.,
            weight: 0.5,
            in_window: true,
        }];
        let right: Vec<BandFactor> = w
            .iter()
            .map(|&weight| BandFactor {
                occupation: 0.,
                weight,
                in_window: true,
            })
            .collect();
        let mut out = Vec::new();
        let mut st = WeightStats::default();
        column_weights(
            Scheme::Weighted,
            &left,
            &right,
            &[-0.5, -0.5],
            0.01,
            1e-6,
            &LIMIT,
            &mut out,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut st,
        )
        .unwrap();
        let mut acc = Accumulator::new(ng, &[0.], false, 1).unwrap();
        acc.add_weighted(pairs, &[-0.5, -0.5], &out, None).unwrap();
        acc.reduce(&dft_mpi::Comm::Single).unwrap().body.remove(0)
    };
    let (a, b) = (chi(&rho, &gauge, false), chi(&rho2, &gauge2, false));
    let (c1, c2) = (chi(&rho, &gauge, true), chi(&rho2, &gauge2, true));
    let raw = max_rel(&a, &b);
    let averaged = max_rel(&c1, &c2);
    println!("degenerate rotation: per-band weights {raw:.2e}, group means {averaged:.2e}");
    assert!(raw > 1e-6, "the fixture must expose the basis dependence");
    assert!(averaged < 1e-13);
}

#[test]
fn reductions_of_a_kanamori_tensor() {
    // T[(j i), (k l)] with U_{ii,ii} = U, U_{ii,jj} = U', U_{ij,ji} = U_{ij,ij} = J.
    let (n, uu, up, jj) = (3, 4.0, 2.6, 0.7);
    let mut t = ComplexMatrix::zeros(n * n, n * n).unwrap();
    for i in 0..n {
        for j in 0..n {
            let set = |t: &mut ComplexMatrix, a: usize, b: usize, c: usize, d: usize, v: f64| {
                t[(b * n + a, c * n + d)] = C::new(v, 0.);
            };
            if i == j {
                set(&mut t, i, i, i, i, uu);
            } else {
                set(&mut t, i, i, j, j, up);
                set(&mut t, i, j, j, i, jj);
                set(&mut t, i, j, i, j, jj);
            }
        }
    }
    let r = reductions(&t, n).unwrap();
    assert!((r.u - uu).abs() < 1e-15);
    assert!((r.u_prime.unwrap() - up).abs() < 1e-15);
    assert!((r.j.unwrap() - jj).abs() < 1e-15);
    let hub = (n as f64 * uu + (n * (n - 1)) as f64 * up) / (n * n) as f64;
    assert!((r.hubbard_u - hub).abs() < 1e-14);
    let hj = hub - (up - jj);
    assert!((r.hubbard_j.unwrap() - hj).abs() < 1e-14);
    assert!((r.u_eff.unwrap() - (hub - hj)).abs() < 1e-14);
    let one = reductions(&ComplexMatrix::zeros(1, 1).unwrap(), 1).unwrap();
    assert!(one.u_prime.is_none() && one.j.is_none());
}

/// Window boundaries that split a degenerate group (the MPI rank-count
/// defect of 2026-11-29): the lower and upper edge, an interior hole, the
/// highest solved band, and whole groups (accepted).
#[test]
fn degenerate_window_cut_detects_split_groups() {
    use dft_response::crpa::{WindowCut, degenerate_window_cut};
    // Groups: {0}, {1, 2}, {3}, {4, 5, 6}, {7}.
    let e = [-1.0, 0.0, 1e-9, 0.5, 1.0, 1.0 + 4e-7, 1.0 + 8e-7, 2.0];
    let cut = |w: &[usize]| degenerate_window_cut(&e, w, 1e-6, |_| true);
    assert_eq!(cut(&[0, 1, 2, 3]), None);
    assert_eq!(cut(&[3, 4, 5, 6]), None);
    assert_eq!(
        cut(&[0, 1]),
        Some(WindowCut::Split {
            inside: 1,
            outside: 2
        })
    );
    assert_eq!(
        cut(&[2, 3]),
        Some(WindowCut::Split {
            inside: 2,
            outside: 1
        })
    );
    // Chained grouping: 4 and 6 differ by 8e-7 through 5.
    assert_eq!(
        cut(&[0, 4, 5]),
        Some(WindowCut::Split {
            inside: 4,
            outside: 6
        })
    );
    assert_eq!(cut(&[4, 5, 6, 7]), Some(WindowCut::ReachesTop { top: 7 }));
    assert_eq!(cut(&[]), None);
    // Only bands that carry gauge weight count (an embedded gauge with zero
    // rows outside its own window, e.g. an imported Wannier90 gauge).
    let all: Vec<usize> = (0..8).collect();
    assert_eq!(degenerate_window_cut(&e, &all, 1e-6, |b| b < 4), None);
    assert_eq!(degenerate_window_cut(&e, &all, 1e-6, |b| b < 7), None);
    assert_eq!(
        degenerate_window_cut(&e, &all, 1e-6, |_| true),
        Some(WindowCut::ReachesTop { top: 7 })
    );
    let w: Vec<usize> = (0..6).collect();
    assert_eq!(degenerate_window_cut(&e, &w, 1e-6, |b| b < 4), None);
    assert_eq!(
        degenerate_window_cut(&e, &w, 1e-6, |b| b < 5),
        Some(WindowCut::Split {
            inside: 4,
            outside: 6
        })
    );
}

/// Degenerate limit of the transition weights (CRPA-FD-GUARD, ADR 0063
/// amendment 2026-11-30): for `|D|` below the tolerance `(f_n - f_m) / D`
/// becomes `df/de = -f (1 - f) / theta` at the mean energy (f the mean of the
/// delivered fractions); the switch is smooth (limit vs explicit quotient
/// O((D / theta)^2)), each unordered pair counts once, and the guard rejects
/// only pairs whose two states both carry target weight.
#[test]
fn degenerate_limit_is_smooth_and_guarded() {
    use dft_response::crpa::{DegenerateLimit, WeightStats};
    let theta = 0.0025;
    let fd = |e: f64| 1. / (1. + (e / theta).exp());
    let band = |occupation: f64, weight: f64| BandFactor {
        occupation,
        weight,
        in_window: weight > 0.,
    };
    // Accumulator factor `w 2 d / (d^2 + w^2)` of a one-column block.
    let factor = |w: f64, d: f64, omega: f64| w * 2. * d / (d * d + omega * omega);
    let run = |tolerance: f64, e_n: f64, e_m: f64, p: (f64, f64)| {
        let limit = DegenerateLimit {
            tolerance,
            theta: Some(theta),
            k_left: 0,
            k_right: 1,
            right_start: 0,
        };
        let (mut w, mut d, mut cols, mut st) =
            (Vec::new(), Vec::new(), Vec::new(), WeightStats::default());
        column_weights(
            Scheme::Weighted,
            &[band(fd(e_n), p.0)],
            &[band(fd(e_m), p.1)],
            &[e_n - e_m],
            1.,
            1e-6,
            &limit,
            &mut w,
            &mut d,
            &mut cols,
            &mut st,
        )
        .map(|()| (w[0], d[0], st))
    };
    for e in [0.0, 0.004, 0.03] {
        for omega in [0., 0.01, 0.2] {
            // Limit vs the exact FD quotient at the same D, both sides of the switch.
            for dd in [0.99e-6, 1.01e-6] {
                let (en, em) = (e - 0.5 * dd, e + 0.5 * dd);
                let exact = factor(fd(en) - fd(em), en - em, omega);
                let (wl, dl, st) = run(2e-6, en, em, (0., 0.)).unwrap();
                assert_eq!(st.limit, 1);
                let lim = factor(wl, dl, omega);
                let rel = ((lim - exact) / exact).abs();
                println!("e {e} w {omega} D {dd:e}: limit vs exact {rel:.2e}");
                assert!(
                    rel < 2. * (dd / theta).powi(2),
                    "e {e} w {omega} D {dd}: {rel:e}"
                );
            }
            // Across the switch at tolerance 1e-6: explicit at 1.01e-6, limit at 0.99e-6.
            let (a, b) = ((e - 0.505e-6, e + 0.505e-6), (e - 0.495e-6, e + 0.495e-6));
            let (wa, da, sa) = run(1e-6, a.0, a.1, (0., 0.)).unwrap();
            let (wb, db, sb) = run(1e-6, b.0, b.1, (0., 0.)).unwrap();
            assert_eq!((sa.limit, sb.limit), (0, 1));
            let (fa, fb) = (factor(wa, da, omega), factor(wb, db, omega));
            if omega == 0. {
                let rel = ((fa - fb) / fa).abs();
                println!("e {e}: switch at w = 0, explicit 1.01e-6 vs limit 0.99e-6 {rel:.2e}");
                assert!(rel < 1e-6, "switch jump at e {e}: {rel:e}");
            } else {
                // Both ~ 2 f' D^2 / w^2: continuous up to the D^2 change (4 %).
                assert!((fa - fb).abs() <= 0.05 * fa.abs(), "{fa:e} {fb:e}");
            }
        }
    }
    // D = 0: counted once (k 0 < k 1 on the left), exactly 2 df/de at w = 0;
    // nothing in the reverse orientation.
    let (w, d, _) = run(1e-6, 0.004, 0.004, (0., 0.)).unwrap();
    let f = fd(0.004);
    let df = -f * (1. - f) / theta;
    assert!((factor(w, d, 0.) - 2. * df).abs() <= 1e-12 * df.abs());
    let reverse = DegenerateLimit {
        tolerance: 1e-6,
        theta: Some(theta),
        k_left: 1,
        k_right: 0,
        right_start: 0,
    };
    let (mut ws, mut ds, mut cs, mut st) =
        (Vec::new(), Vec::new(), Vec::new(), WeightStats::default());
    column_weights(
        Scheme::Weighted,
        &[band(f, 0.)],
        &[band(f, 0.)],
        &[0.],
        1.,
        1e-6,
        &reverse,
        &mut ws,
        &mut ds,
        &mut cs,
        &mut st,
    )
    .unwrap();
    assert_eq!((ws[0], st.kept), (0., 0));
    // Guard: both states in the target (p_n p_m > 0, c > 0) below the floor
    // rejects; one state outside the target or a zero constraint does not.
    let v = run(1e-6, 0.004, 0.004 + 3e-7, (0.6, 0.5)).unwrap_err();
    assert!(!v.missing_width && v.factor > 1e-12);
    assert!(run(1e-6, 0.004, 0.004 + 3e-7, (0.6, 0.)).is_ok());
    let (w, _, st) = run(1e-6, 0.004, 0.004 + 3e-7, (1., 1.)).unwrap();
    assert_eq!((w, st.removed), (0., 1));
    // Fixed occupations: equal f, nothing counted, delta unchanged;
    // fractional f without a width rejects.
    let none = DegenerateLimit {
        theta: None,
        ..reverse
    };
    let mut st = WeightStats::default();
    column_weights(
        Scheme::Weighted,
        &[band(1., 0.)],
        &[band(1., 0.)],
        &[-1e-9],
        1.,
        1e-6,
        &none,
        &mut ws,
        &mut ds,
        &mut cs,
        &mut st,
    )
    .unwrap();
    assert_eq!((ws[0], ds[0], st), (0., -1e-9, WeightStats::default()));
    let e = column_weights(
        Scheme::Weighted,
        &[band(0.3, 0.)],
        &[band(0.2, 0.)],
        &[-1e-9],
        1.,
        1e-6,
        &none,
        &mut ws,
        &mut ds,
        &mut cs,
        &mut st,
    )
    .unwrap_err();
    assert!(e.missing_width);
}
