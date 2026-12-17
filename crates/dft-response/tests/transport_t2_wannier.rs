//! T2 wannier_subspace checks frozen in the ALCHEM Lab plan (PR #239 comments
//! 7659971420 and 7663621369): basis-rotation invariance, split doublet with
//! unequal velocities, an analytic tight-binding control for the gradient and
//! units, and clustering-tolerance sensitivity (reported).

use dft_numerics::linalg::ComplexMatrix;
use dft_response::subspace::{RealSpaceHamiltonian, WsPoint};
use dft_response::transport::{SubspaceClusterTerm, minus_df_de_au, solve_subspace_crta};
use dft_response::transport_wannier::{
    WannierSubspaceSettings, cluster_terms_at_k, wannier_subspace_crta,
};
use num_complex::Complex64 as C;

const VOL: f64 = 100.0;
const KBT: f64 = 0.001;

fn mat(n: usize, mut f: impl FnMut(usize, usize) -> C) -> ComplexMatrix {
    let mut m = ComplexMatrix::zeros(n, n).unwrap();
    for j in 0..n {
        for i in 0..n {
            m[(i, j)] = f(i, j);
        }
    }
    m
}

fn mul(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    let n = a.rows();
    mat(n, |i, j| (0..n).map(|k| a[(i, k)] * b[(k, j)]).sum())
}

fn adj(a: &ComplexMatrix) -> ComplexMatrix {
    mat(a.rows(), |i, j| a[(j, i)].conj())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Random unitary by Gram-Schmidt of a random complex matrix.
fn random_unitary(n: usize, rng: &mut Rng) -> ComplexMatrix {
    let mut cols: Vec<Vec<C>> = Vec::new();
    for _ in 0..n {
        let mut v: Vec<C> = (0..n)
            .map(|_| C::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect();
        for c in &cols {
            let p: C = c.iter().zip(&v).map(|(a, b)| a.conj() * b).sum();
            for (vi, ci) in v.iter_mut().zip(c) {
                *vi -= p * ci;
            }
        }
        let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        cols.push(v.into_iter().map(|z| z / norm).collect());
    }
    mat(n, |i, j| cols[j][i])
}

fn l0_xx(terms: &[SubspaceClusterTerm], mu: f64) -> f64 {
    solve_subspace_crta(terms, VOL, mu, KBT, 1e-12)
        .unwrap()
        .unwrap()
        .moments
        .l0[0][0]
}

/// Split doublet with unequal velocities: below the tolerance the pair is one
/// cluster (trace); above it each level contributes at its own energy, equal
/// to an independent per-level sum.
#[test]
fn split_doublet_unequal_velocities() {
    let (e0, v1, v2, c) = (0.0, 0.3, -0.7, 0.05);
    let mu = 0.002;
    for (delta, tol) in [(1e-3, 1e-5), (1e-6, 1e-5), (1e-5, 1e-5), (2e-5, 1e-5)] {
        let h = mat(2, |i, j| {
            if i == j {
                C::new(e0 + delta * i as f64, 0.0)
            } else {
                C::new(0.0, 0.0)
            }
        });
        let vx = mat(2, |i, j| match (i, j) {
            (0, 0) => C::new(v1, 0.0),
            (1, 1) => C::new(v2, 0.0),
            _ => C::new(c, 0.0),
        });
        // y and z velocities only make L0 full rank (L0xx is what is compared)
        let vy = mat(2, |i, j| {
            if i == j {
                C::new([0.2, 0.1][i], 0.0)
            } else {
                C::new(0.0, 0.0)
            }
        });
        let vz = mat(2, |i, j| {
            if i == j {
                C::new([0.15, -0.05][i], 0.0)
            } else {
                C::new(0.0, 0.0)
            }
        });
        let dh = [vx, vy, vz];
        let terms: Vec<SubspaceClusterTerm> = cluster_terms_at_k(&h, &dh, 1.0, tol)
            .unwrap()
            .into_iter()
            .map(|t| t.0)
            .collect();
        // an extra one-level term at another k with no x velocity makes L0 full
        // rank without contributing to L0xx
        let mut terms = terms;
        let one = |x: f64| mat(1, |_, _| C::new(x, 0.0));
        terms.push(SubspaceClusterTerm {
            energy_ha: 0.0015,
            k_weight: 1.0,
            velocity_matrices: [one(0.0), one(0.37), one(0.29)],
        });
        let got = l0_xx(&terms, mu);
        let pref = 2.0 / VOL;
        let per_level = pref
            * (minus_df_de_au(e0 - mu, KBT) * v1 * v1
                + minus_df_de_au(e0 + delta - mu, KBT) * v2 * v2);
        let merged =
            pref * minus_df_de_au(e0 + 0.5 * delta - mu, KBT) * (v1 * v1 + v2 * v2 + 2.0 * c * c);
        let n = terms.len() - 1;
        println!(
            "delta {delta:e} tol {tol:e}: clusters {n}, L0xx {got:.15e}, per-level {per_level:.15e}, merged {merged:.15e}"
        );
        if delta > tol {
            assert_eq!(n, 2);
            assert!(((got - per_level) / per_level).abs() <= 1e-12);
        } else {
            assert_eq!(n, 1);
            assert!(((got - merged) / merged).abs() <= 1e-12);
        }
    }
}

/// Basis rotation: H = U diag(e) U^H with a threefold degenerate block and
/// dH = U V U^H; the result must not depend on U (random, 20 trials).
#[test]
fn basis_rotation_invariance_degenerate_triplet() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let e = [-0.01, 0.0, 0.0, 0.0, 0.02];
    let n = e.len();
    let d = mat(n, |i, j| {
        if i == j {
            C::new(e[i], 0.0)
        } else {
            C::new(0.0, 0.0)
        }
    });
    let vs: Vec<ComplexMatrix> = (0..3)
        .map(|_| {
            let m = mat(n, |_, _| C::new(rng.next() - 0.5, rng.next() - 0.5));
            mat(n, |i, j| 0.5 * (m[(i, j)] + m[(j, i)].conj()))
        })
        .collect();
    let mu = 0.001;
    let mut reference: Option<[f64; 3]> = None;
    let mut worst: f64 = 0.0;
    for _ in 0..20 {
        let u = random_unitary(n, &mut rng);
        let h = mul(&mul(&u, &d), &adj(&u));
        let dh = [0, 1, 2].map(|a| mul(&mul(&u, &vs[a]), &adj(&u)));
        let terms: Vec<SubspaceClusterTerm> = cluster_terms_at_k(&h, &dh, 1.0, 1e-8)
            .unwrap()
            .into_iter()
            .map(|t| t.0)
            .collect();
        assert_eq!(terms.len(), 3);
        let s = solve_subspace_crta(&terms, VOL, mu, KBT, 1e-12)
            .unwrap()
            .unwrap();
        let got = [s.moments.l0[0][0], s.moments.l1[1][2], s.schur_k_au[2][2]];
        match reference {
            None => reference = Some(got),
            Some(r) => {
                for (a, b) in got.iter().zip(r.iter()) {
                    worst = worst.max(((a - b) / b).abs());
                }
            }
        }
    }
    println!("rotation invariance: worst relative change {worst:.2e}");
    assert!(worst <= 1e-12);
}

/// Simple-cubic s band, nearest-neighbour hopping t on a lattice of constant a:
/// E = -2t sum cos(k_a a), v_a = 2 t a sin(k_a a). The dense-grid result must
/// equal an independent per-k sum of the analytic E and v on the same grid.
#[test]
fn analytic_tight_binding_control() {
    let (a, t) = (5.0, 0.05);
    let lat = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let mut points = vec![WsPoint {
        r: [0, 0, 0],
        degeneracy: 1,
    }];
    let mut hoppings = vec![mat(1, |_, _| C::new(0.0, 0.0))];
    for r in [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ] {
        points.push(WsPoint { r, degeneracy: 1 });
        hoppings.push(mat(1, |_, _| C::new(-t, 0.0)));
    }
    let hr = RealSpaceHamiltonian {
        num_wann: 1,
        mesh: [1, 1, 1],
        points,
        hoppings,
    };
    let vol = a * a * a;
    let n = 24;
    let mu = -0.12;
    let settings = WannierSubspaceSettings {
        grid: [n, n, n],
        degeneracy_tolerance_ha: 1e-9,
        thermal_window_kt: 1e6,
        singular_rcond: 1e-12,
    };
    let rep = wannier_subspace_crta(&hr, lat, vol, mu, KBT * 10.0, settings).unwrap();
    let s = rep.solution.unwrap();
    let mut l0 = 0.0;
    let mut l1 = 0.0;
    let tau = std::f64::consts::TAU;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let kk = [i, j, k].map(|q| tau * q as f64 / n as f64);
                let e: f64 = -2.0 * t * kk.iter().map(|x| x.cos()).sum::<f64>();
                let vx = 2.0 * t * a * kk[0].sin();
                let w = minus_df_de_au(e - mu, KBT * 10.0) / (n * n * n) as f64;
                l0 += w * vx * vx;
                l1 += w * (e - mu) * vx * vx;
            }
        }
    }
    l0 *= 2.0 / vol;
    l1 *= 2.0 / vol;
    let r0 = (s.moments.l0[0][0] - l0).abs() / l0;
    let r1 = (s.moments.l1[0][0] - l1).abs() / l1.abs();
    println!(
        "analytic TB: L0xx rel {r0:.2e}, L1xx rel {r1:.2e}, clusters {}",
        rep.clusters_in_window
    );
    assert!(r0 <= 1e-12 && r1 <= 1e-10);
}
