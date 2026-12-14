//! S5-U1 physics gates of `dft_physics::hubbard::augmented` (ticket
//! USPP-PAW-DFTU, assessment `docs/roadmap/uspp-paw-dftu-assessment.md`
//! sections 2.1-2.3, 2.6, 2.7 and 4). Synthetic data only: plane-wave rows are
//! deterministic pseudo-random `k + G` vectors, AO and projector columns are
//! `exp(-i (k+G).tau) g(k+G)` with smooth tau-independent `g`, and the radial
//! datasets are SYNTHETIC "Xx" files generated at runtime (never a real
//! pseudopotential).
//!
//! Gates (frozen before measurement):
//! - `Q = 0`: `S x`, ortho-atomic and atomic columns, diagnostics, `S Phi~` and
//!   the Hubbard operator apply are bit-identical to the norm-conserving path;
//!   the generalized radial norm of an NC dataset is the plain norm bit for bit.
//! - `S x` against an independent dense `S`: `<= 1e-13` relative; `S` and `dS`
//!   Hermiticity `<= 1e-13` relative; `V_U = S Phi~ V Phi~^H S` Hermiticity
//!   `<= 1e-13` relative.
//! - `max |Phi~^H S Phi~ - 1| <= 1e-12` (ortho-atomic), and occupation
//!   eigenvalues of S-orthonormal bands with `0 <= f <= 1` in
//!   `[-1e-12, 1 + 1e-12]`; a complete S-orthonormal set gives `n = 1` within
//!   1e-12.
//! - Generalized radial norm against closed-form Gaussian integrals: `<= 1e-8`
//!   absolute; the generalized-norm check accepts a channel normalized in the
//!   S metric and rejects the same file at the plain norm (and vice versa).
//! - Derivative kernels (`dS X`, `d(Phi~)`, `d(S Phi~)`, `dE_U` at fixed
//!   orbitals) against central differences at h = 1e-3, 5e-4, 2.5e-4 Bohr:
//!   error ratio in [3, 5] where the error exceeds 1e-10 of the scale (h^2
//!   trend), Richardson value `<= 1e-8` relative to the largest analytic entry.
//!   Displaced atoms: the Hubbard atom (AO and projectors move), a non-Hubbard
//!   atom with AOs and projectors (full-set Loewdin), and a non-Hubbard
//!   augmented neighbour with projectors only (`dS Phi` alone).
//!
//! The ignored U0 probe at the end reads real UPF files (release command in its
//! doc comment); it prints numbers and asserts nothing about them.
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_physics::hubbard::{
    HubbardOperator, Occupations, PlaneWaveProjectors, ProjectorKind,
    augmented::{
        AugmentedMetric, generalized_radial_norm_squared, hubbard_columns_with_metric,
        projector_derivative_with_metric, validate_hubbard_channel_with_metric,
    },
    forces::{atomic_displacement, energy_derivative, projector_derivative},
    projectors::{hubbard_columns, radial_norm_squared, validate_hubbard_channel},
};
use dft_upf::Pseudopotential;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Deterministic pseudo-random value in [-1, 1).
fn noise(i: usize) -> f64 {
    let x = (i as f64 * 12.9898 + 4.1414).sin() * 43758.5453;
    2. * (x - x.floor()) - 1.
}

const ROWS: usize = 64;
const HUBBARD: [usize; 5] = [0, 1, 2, 3, 4];
/// AO columns per atom (atom 2 has none) and projector columns per atom.
const AO_PER_ATOM: [usize; 3] = [5, 3, 0];
const BETA_PER_ATOM: [usize; 3] = [3, 2, 2];
const BASE: [[f64; 3]; 3] = [[0.3, 0.5, 0.7], [2.1, 1.4, 0.9], [1.0, 2.6, 2.2]];

fn momenta() -> Vec<[f64; 3]> {
    (0..ROWS)
        .map(|i| {
            [
                0.1 + 2. * noise(3 * i + 1),
                0.2 + 2. * noise(3 * i + 2),
                -0.15 + 2. * noise(3 * i + 3),
            ]
        })
        .collect()
}

/// `g_c(q)` of a column with seed `c`, scaled to unit column norm (the scale
/// does not depend on positions, so derivatives are exactly `-i q_axis`).
fn shape(c: usize, momenta: &[[f64; 3]]) -> Vec<C> {
    let a: Vec<f64> = (0..6).map(|j| noise(1000 + 17 * c + j)).collect();
    let alpha = 0.25 + 0.1 * (1. + noise(2000 + c));
    let g: Vec<C> = momenta
        .iter()
        .map(|q| {
            let q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
            C::new(
                a[0] + a[1] * q[0] + a[3] * q[2] * q[0],
                a[2] * q[1] + a[4] * q2,
            ) * (1. + 0.2 * a[5] * q[2])
                * (-alpha * q2).exp()
        })
        .collect();
    let norm = g.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    g.into_iter().map(|z| z / norm).collect()
}

fn columns(
    momenta: &[[f64; 3]],
    pos: &[[f64; 3]; 3],
    per_atom: &[usize; 3],
    seed: usize,
) -> (ComplexMatrix, Vec<usize>) {
    let total: usize = per_atom.iter().sum();
    let mut out = ComplexMatrix::zeros(momenta.len(), total).unwrap();
    let mut owners = Vec::new();
    let mut col = 0;
    for (atom, &n) in per_atom.iter().enumerate() {
        for _ in 0..n {
            let g = shape(seed + col, momenta);
            for (i, q) in momenta.iter().enumerate() {
                let angle = q[0] * pos[atom][0] + q[1] * pos[atom][1] + q[2] * pos[atom][2];
                out[(i, col)] = C::from_polar(1.0, -angle) * g[i];
            }
            owners.push(atom);
            col += 1;
        }
    }
    (out, owners)
}

/// Real symmetric blocks with mixed-sign spectra (indefinite `q`, as in real
/// ultrasoft datasets), scaled by `scale`.
fn q_blocks(scale: f64) -> Vec<Vec<f64>> {
    BETA_PER_ATOM
        .iter()
        .enumerate()
        .map(|(a, &n)| {
            let mut m = vec![0.; n * n];
            for i in 0..n {
                for j in i..n {
                    let v = if i == j {
                        if i == n - 1 {
                            -0.3
                        } else {
                            0.45 + 0.1 * noise(50 + 7 * a + i)
                        }
                    } else {
                        0.15 * noise(80 + 11 * a + 3 * i + j)
                    };
                    m[i * n + j] = scale * v;
                    m[j * n + i] = scale * v;
                }
            }
            m
        })
        .collect()
}

struct Fixture {
    momenta: Vec<[f64; 3]>,
    ao: ComplexMatrix,
    ao_atoms: Vec<usize>,
    metric: AugmentedMetric,
}
fn fixture(pos: &[[f64; 3]; 3], scale: f64) -> Fixture {
    let momenta = momenta();
    let (ao, ao_atoms) = columns(&momenta, pos, &AO_PER_ATOM, 0);
    let (beta, _) = columns(&momenta, pos, &BETA_PER_ATOM, 100);
    let metric = AugmentedMetric::new(beta, &BETA_PER_ATOM, &[0, 1, 2], q_blocks(scale)).unwrap();
    Fixture {
        momenta,
        ao,
        ao_atoms,
        metric,
    }
}
fn displaced(atom: usize, axis: usize, h: f64) -> [[f64; 3]; 3] {
    let mut p = BASE;
    p[atom][axis] += h;
    p
}

fn random_block(rows: usize, cols: usize, seed: usize) -> ComplexMatrix {
    let mut m = ComplexMatrix::zeros(rows, cols).unwrap();
    for j in 0..cols {
        for i in 0..rows {
            m[(i, j)] = C::new(
                noise(seed + 2 * (i + rows * j)),
                noise(seed + 2 * (i + rows * j) + 1),
            );
        }
    }
    m
}

/// Independent dense `S = 1 + B Q B^H` (explicit loops, no metric code).
fn dense_s(f: &Fixture, scale: f64) -> ComplexMatrix {
    let b = f.metric.beta();
    let q = q_blocks(scale);
    let mut s = ComplexMatrix::zeros(ROWS, ROWS).unwrap();
    for i in 0..ROWS {
        s[(i, i)] = C::new(1., 0.);
    }
    let mut offset = 0;
    for (a, &n) in BETA_PER_ATOM.iter().enumerate() {
        for x in 0..n {
            for y in 0..n {
                let v = q[a][x * n + y];
                for i in 0..ROWS {
                    for j in 0..ROWS {
                        s[(i, j)] += b[(i, offset + x)] * v * b[(j, offset + y)].conj();
                    }
                }
            }
        }
        offset += n;
    }
    s
}

fn max_abs(a: &ComplexMatrix) -> f64 {
    a.as_slice().iter().map(|z| z.norm()).fold(0., f64::max)
}
fn max_diff(a: &ComplexMatrix, b: &ComplexMatrix) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max)
}
fn bits_equal(a: &ComplexMatrix, b: &ComplexMatrix) -> bool {
    a.rows() == b.rows()
        && a.cols() == b.cols()
        && a.as_slice()
            .iter()
            .zip(b.as_slice())
            .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

/// S-orthonormal bands `psi = X G^{-1/2}`, `G = X^H S X`.
fn s_orthonormal_bands(metric: &AugmentedMetric, bands: usize, seed: usize) -> ComplexMatrix {
    let x = random_block(ROWS, bands, seed);
    let sx = metric.apply(&x).unwrap();
    let mut g = gemm(&x, MatrixOp::Adjoint, &sx, MatrixOp::Identity).unwrap();
    for j in 0..bands {
        for i in 0..j {
            let z = (g[(i, j)] + g[(j, i)].conj()) * 0.5;
            g[(i, j)] = z;
            g[(j, i)] = z.conj();
        }
        g[(j, j)].im = 0.;
    }
    let (lambda, w) = hermitian_eigh(&g).unwrap();
    let mut scaled = ComplexMatrix::zeros(bands, bands).unwrap();
    for j in 0..bands {
        for a in 0..bands {
            scaled[(a, j)] = w[(j, a)].conj() / lambda[a].sqrt();
        }
    }
    let inv = gemm(&w, MatrixOp::Identity, &scaled, MatrixOp::Identity).unwrap();
    gemm(&x, MatrixOp::Identity, &inv, MatrixOp::Identity).unwrap()
}

fn kinds() -> [ProjectorKind; 2] {
    [ProjectorKind::OrthoAtomic, ProjectorKind::Atomic]
}

#[test]
fn q_zero_reduces_bitwise_to_the_norm_conserving_path() {
    let f = fixture(&BASE, 0.);
    assert!(f.metric.is_trivial());
    let s_ao = f.metric.apply(&f.ao).unwrap();
    assert!(bits_equal(&s_ao, &f.ao), "S x != x at Q = 0");
    let x = random_block(ROWS, 3, 7);
    let db = f.metric.displacement(&f.momenta, 1, 2).unwrap();
    assert_eq!(max_abs(&f.metric.apply_derivative(&db, &x).unwrap()), 0.);
    for kind in kinds() {
        let nc = hubbard_columns(&f.ao, &HUBBARD, kind, 0).unwrap();
        let us = hubbard_columns_with_metric(&f.ao, &s_ao, &HUBBARD, kind, 0).unwrap();
        assert!(bits_equal(&nc.columns, &us.columns), "{kind:?} columns");
        assert!(bits_equal(&nc.columns, &us.s_columns), "{kind:?} S columns");
        assert_eq!(
            nc.orthonormality_defect.to_bits(),
            us.orthonormality_defect.to_bits()
        );
        assert_eq!(
            nc.min_overlap_eigenvalue.to_bits(),
            us.min_overlap_eigenvalue.to_bits()
        );
        // Equal-potential operator identity: V_U x bit for bit.
        let mut v = Occupations::zeros(2, &[5]).unwrap();
        for (i, z) in v.block_mut(0, 0).iter_mut().enumerate() {
            *z = C::new(noise(300 + i), 0.);
        }
        v.hermitize();
        let mut a =
            HubbardOperator::new(PlaneWaveProjectors::new(nc.columns).unwrap(), &[5], 3).unwrap();
        let mut b =
            HubbardOperator::new(PlaneWaveProjectors::new(us.s_columns).unwrap(), &[5], 3).unwrap();
        a.set_coupling(&v, 0).unwrap();
        b.set_coupling(&v, 0).unwrap();
        let (mut ya, mut yb) = (x.clone(), x.clone());
        a.apply_into(&x, &mut ya).unwrap();
        b.apply_into(&x, &mut yb).unwrap();
        assert!(bits_equal(&ya, &yb), "{kind:?} V_U x");
        // Zero-q derivative kernel agrees with the NC kernel (different
        // summation of dO, so rounding class, not bits).
        let dao = atomic_displacement(&f.ao, &f.momenta, &f.ao_atoms, 0, 1).unwrap();
        let nc_d = projector_derivative(&f.ao, &dao, &HUBBARD, kind, 0).unwrap();
        let us_d =
            projector_derivative_with_metric(&f.metric, Some(&db), &f.ao, &dao, &HUBBARD, kind, 0)
                .unwrap();
        let rel = max_diff(&nc_d, &us_d.s_columns) / max_abs(&nc_d);
        println!("Q=0 derivative vs NC kernel {kind:?}: rel {rel:.2e}");
        assert!(rel <= 1e-13, "{kind:?} zero-q derivative rel {rel:e}");
        assert!(bits_equal(&us_d.columns, &us_d.s_columns));
    }
}

#[test]
fn metric_matches_dense_and_is_hermitian() {
    let scale = 1.;
    let f = fixture(&BASE, scale);
    let s = dense_s(&f, scale);
    let (spectrum, _) = hermitian_eigh(&s).unwrap();
    println!(
        "dense S spectrum: min {:.6} max {:.6}",
        spectrum[0],
        spectrum[ROWS - 1]
    );
    assert!(spectrum[0] > 0.1, "fixture S must be SPD");
    let x = random_block(ROWS, 4, 11);
    let sx = f.metric.apply(&x).unwrap();
    let dense = gemm(&s, MatrixOp::Identity, &x, MatrixOp::Identity).unwrap();
    let rel = max_diff(&sx, &dense) / max_abs(&dense);
    println!("S x vs dense: rel {rel:.2e}");
    assert!(rel <= 1e-13);
    let herm = |apply: &dyn Fn(&ComplexMatrix) -> ComplexMatrix| {
        let ax = apply(&x);
        let g = gemm(&x, MatrixOp::Adjoint, &ax, MatrixOp::Identity).unwrap();
        let mut d = 0_f64;
        for i in 0..4 {
            for j in 0..4 {
                d = d.max((g[(i, j)] - g[(j, i)].conj()).norm());
            }
        }
        d / max_abs(&g)
    };
    let hs = herm(&|v| f.metric.apply(v).unwrap());
    for atom in 0..3 {
        let db = f.metric.displacement(&f.momenta, atom, atom % 3).unwrap();
        let hd = herm(&|v| f.metric.apply_derivative(&db, v).unwrap());
        println!("Hermiticity: S {hs:.2e}, dS(atom {atom}) {hd:.2e}");
        assert!(hd <= 1e-13);
    }
    assert!(hs <= 1e-13);
}

#[test]
fn ortho_atomic_is_s_orthonormal_and_occupations_are_bounded() {
    let scale = 1.;
    let f = fixture(&BASE, scale);
    let s_ao = f.metric.apply(&f.ao).unwrap();
    let cols =
        hubbard_columns_with_metric(&f.ao, &s_ao, &HUBBARD, ProjectorKind::OrthoAtomic, 0).unwrap();
    // Independent defect with the dense S.
    let s = dense_s(&f, scale);
    let sphi = gemm(&s, MatrixOp::Identity, &cols.columns, MatrixOp::Identity).unwrap();
    let o = gemm(&cols.columns, MatrixOp::Adjoint, &sphi, MatrixOp::Identity).unwrap();
    let mut dense_defect = 0_f64;
    for i in 0..5 {
        for j in 0..5 {
            dense_defect = dense_defect.max((o[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
        }
    }
    let plain = hubbard_columns(&f.ao, &HUBBARD, ProjectorKind::OrthoAtomic, 0).unwrap();
    let plain_sphi = f.metric.apply(&plain.columns).unwrap();
    let po = gemm(
        &plain.columns,
        MatrixOp::Adjoint,
        &plain_sphi,
        MatrixOp::Identity,
    )
    .unwrap();
    let mut plain_defect = 0_f64;
    for i in 0..5 {
        for j in 0..5 {
            plain_defect = plain_defect.max((po[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
        }
    }
    println!(
        "S-orthonormality: kernel {:.2e}, dense {dense_defect:.2e}, lambda_min(O) {:.4}; I-metric Loewdin under S (informational) {plain_defect:.2e}",
        cols.orthonormality_defect, cols.min_overlap_eigenvalue
    );
    assert!(cols.orthonormality_defect <= 1e-12);
    assert!(dense_defect <= 1e-12);

    let cases: [(usize, Vec<f64>); 3] = [
        (6, vec![1., 1., 0.7, 0.4, 1., 0.]),
        (20, (0..20).map(|b| 0.5 + 0.5 * noise(400 + b)).collect()),
        (ROWS, vec![1.; ROWS]),
    ];
    for (bands, occ) in cases {
        let psi = s_orthonormal_bands(&f.metric, bands, 900 + bands);
        let spsi = f.metric.apply(&psi).unwrap();
        let g = gemm(&psi, MatrixOp::Adjoint, &spsi, MatrixOp::Identity).unwrap();
        let mut psi_defect = 0_f64;
        for i in 0..bands {
            for j in 0..bands {
                psi_defect = psi_defect.max((g[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
            }
        }
        for kind in kinds() {
            let c = hubbard_columns_with_metric(&f.ao, &s_ao, &HUBBARD, kind, 0).unwrap();
            let p = gemm(&c.s_columns, MatrixOp::Adjoint, &psi, MatrixOp::Identity).unwrap();
            let mut n = Occupations::zeros(2, &[5]).unwrap();
            for (b, &w) in occ.iter().enumerate() {
                n.add_band(0, p.column(b), w);
            }
            let herm = n.hermitize();
            let (values, _) = n.eigen(0, 0).unwrap();
            println!(
                "{kind:?} bands {bands}: psi S-defect {psi_defect:.2e}, n Hermiticity {herm:.2e}, eigenvalues {values:.12?}"
            );
            assert!(psi_defect <= 1e-12);
            if kind == ProjectorKind::OrthoAtomic {
                assert!(values.iter().all(|&v| (-1e-12..=1. + 1e-12).contains(&v)));
                if bands == ROWS {
                    // Complete S-orthonormal set: sum psi psi^H = S^-1, n = 1.
                    assert!(values.iter().all(|&v| (v - 1.).abs() <= 1e-12));
                }
            }
        }
    }
}

#[test]
fn hubbard_operator_with_s_columns_is_hermitian() {
    let f = fixture(&BASE, 1.);
    let s_ao = f.metric.apply(&f.ao).unwrap();
    for kind in kinds() {
        let c = hubbard_columns_with_metric(&f.ao, &s_ao, &HUBBARD, kind, 0).unwrap();
        let mut v = Occupations::zeros(2, &[5]).unwrap();
        for (i, z) in v.block_mut(0, 0).iter_mut().enumerate() {
            *z = C::new(noise(500 + i), noise(600 + i));
        }
        v.hermitize();
        let mut op = HubbardOperator::new(
            PlaneWaveProjectors::new(c.s_columns.clone()).unwrap(),
            &[5],
            4,
        )
        .unwrap();
        op.set_coupling(&v, 0).unwrap();
        let x = random_block(ROWS, 4, 33);
        let mut y = ComplexMatrix::zeros(ROWS, 4).unwrap();
        op.apply_into(&x, &mut y).unwrap();
        let g = gemm(&x, MatrixOp::Adjoint, &y, MatrixOp::Identity).unwrap();
        let mut d = 0_f64;
        for i in 0..4 {
            for j in 0..4 {
                d = d.max((g[(i, j)] - g[(j, i)].conj()).norm());
            }
        }
        let rel = d / max_abs(&g);
        // Dense formula S Phi~ V (S Phi~)^H x.
        let mut vm = ComplexMatrix::zeros(5, 5).unwrap();
        for i in 0..5 {
            for j in 0..5 {
                vm[(i, j)] = v.block(0, 0)[i * 5 + j];
            }
        }
        let p = gemm(&c.s_columns, MatrixOp::Adjoint, &x, MatrixOp::Identity).unwrap();
        let vp = gemm(&vm, MatrixOp::Identity, &p, MatrixOp::Identity).unwrap();
        let dense = gemm(&c.s_columns, MatrixOp::Identity, &vp, MatrixOp::Identity).unwrap();
        let drel = max_diff(&dense, &y) / max_abs(&dense);
        println!("{kind:?}: V_U Hermiticity {rel:.2e}, vs dense {drel:.2e}");
        assert!(rel <= 1e-13);
        assert!(drel <= 1e-13);
    }
}

/// Central-difference gate of a matrix-valued derivative.
fn matrix_gate(label: &str, analytic: &ComplexMatrix, value: impl Fn(f64) -> ComplexMatrix) {
    let steps = [1e-3, 5e-4, 2.5e-4];
    let fd: Vec<ComplexMatrix> = steps
        .iter()
        .map(|&h| {
            let (p, m) = (value(h), value(-h));
            let mut d = p.clone();
            for ((o, a), b) in d
                .as_mut_slice()
                .iter_mut()
                .zip(p.as_slice())
                .zip(m.as_slice())
            {
                *o = (a - b) / (2. * h);
            }
            d
        })
        .collect();
    let scale = max_abs(analytic);
    assert!(scale > 0., "{label}: zero analytic derivative");
    let errors: Vec<f64> = fd.iter().map(|d| max_diff(d, analytic)).collect();
    let mut rich = fd[2].clone();
    for ((o, a), b) in rich
        .as_mut_slice()
        .iter_mut()
        .zip(fd[2].as_slice())
        .zip(fd[1].as_slice())
    {
        *o = (4. * a - b) / 3.;
    }
    let relative = max_diff(&rich, analytic) / scale;
    let ratios = [errors[0] / errors[1], errors[1] / errors[2]];
    println!(
        "FD {label}: scale {scale:.3e}; |err| {:.2e} {:.2e} {:.2e}; ratios {:.2} {:.2}; Richardson rel {relative:.2e}",
        errors[0], errors[1], errors[2], ratios[0], ratios[1]
    );
    for (i, r) in ratios.iter().enumerate() {
        if errors[i + 1] > 1e-10 * scale {
            assert!((3. ..=5.).contains(r), "{label}: h^2 trend ratio {r}");
        }
    }
    assert!(relative <= 1e-8, "{label}: Richardson rel {relative:e}");
}

#[test]
fn derivative_kernels_match_central_differences() {
    let scale = 1.;
    let f = fixture(&BASE, scale);
    let x = random_block(ROWS, 3, 77);
    let psi = s_orthonormal_bands(&f.metric, 6, 1234);
    let occ = [1., 0.8, 0.6, 1., 0.3, 0.9];
    let mut v = Occupations::zeros(2, &[5]).unwrap();
    for (i, z) in v.block_mut(0, 0).iter_mut().enumerate() {
        *z = C::new(noise(700 + i), noise(800 + i));
    }
    v.hermitize();
    let energy = |s_columns: &ComplexMatrix| -> f64 {
        let p = gemm(s_columns, MatrixOp::Adjoint, &psi, MatrixOp::Identity).unwrap();
        let block = v.block(0, 0);
        let mut e = 0.;
        for (b, &w) in occ.iter().enumerate() {
            for i in 0..5 {
                for j in 0..5 {
                    e += w * (p[(i, b)].conj() * block[i * 5 + j] * p[(j, b)]).re;
                }
            }
        }
        e
    };
    // (atom, axis): Hubbard atom, non-Hubbard atom with AOs, projector-only
    // augmented neighbour.
    for (atom, axis) in [(0, 0), (1, 1), (2, 2)] {
        let dbeta = f.metric.displacement(&f.momenta, atom, axis).unwrap();
        let dao = atomic_displacement(&f.ao, &f.momenta, &f.ao_atoms, atom, axis).unwrap();
        let analytic_ds = f.metric.apply_derivative(&dbeta, &x).unwrap();
        matrix_gate(
            &format!("dS X atom {atom} axis {axis}"),
            &analytic_ds,
            |h| {
                fixture(&displaced(atom, axis, h), scale)
                    .metric
                    .apply(&x)
                    .unwrap()
            },
        );
        for kind in kinds() {
            let d = projector_derivative_with_metric(
                &f.metric,
                Some(&dbeta),
                &f.ao,
                &dao,
                &HUBBARD,
                kind,
                0,
            )
            .unwrap();
            let build = |h: f64| {
                let g = fixture(&displaced(atom, axis, h), scale);
                let s_ao = g.metric.apply(&g.ao).unwrap();
                hubbard_columns_with_metric(&g.ao, &s_ao, &HUBBARD, kind, 0).unwrap()
            };
            if max_abs(&d.columns) > 0. {
                matrix_gate(
                    &format!("dPhi~ {kind:?} atom {atom} axis {axis}"),
                    &d.columns,
                    |h| build(h).columns,
                );
            } else {
                // Atomic projectors of the Hubbard atom do not move when another
                // atom is displaced: exactly zero, also by finite differences.
                assert_eq!(kind, ProjectorKind::Atomic);
                assert_ne!(atom, 0);
                assert_eq!(max_diff(&build(1e-3).columns, &build(-1e-3).columns), 0.);
            }
            matrix_gate(
                &format!("d(S Phi~) {kind:?} atom {atom} axis {axis}"),
                &d.s_columns,
                |h| build(h).s_columns,
            );
            // Energy at frozen orbitals and frozen V.
            let base = build(0.);
            let p = gemm(&base.s_columns, MatrixOp::Adjoint, &psi, MatrixOp::Identity).unwrap();
            let dp = gemm(&d.s_columns, MatrixOp::Adjoint, &psi, MatrixOp::Identity).unwrap();
            let analytic = energy_derivative(&p, &dp, &v, 0, &occ).unwrap();
            let steps = [1e-3, 5e-4, 2.5e-4];
            let fd: Vec<f64> = steps
                .iter()
                .map(|&h| (energy(&build(h).s_columns) - energy(&build(-h).s_columns)) / (2. * h))
                .collect();
            let errors: Vec<f64> = fd.iter().map(|e| (e - analytic).abs()).collect();
            let rich = (4. * fd[2] - fd[1]) / 3.;
            let escale = analytic.abs();
            let rel = (rich - analytic).abs() / escale;
            println!(
                "FD dE_U {kind:?} atom {atom} axis {axis}: analytic {analytic:+.12e}; |err| {:.2e} {:.2e} {:.2e}; Richardson rel {rel:.2e}",
                errors[0], errors[1], errors[2]
            );
            for pair in errors.windows(2) {
                if pair[1] > 1e-10 * escale {
                    let r = pair[0] / pair[1];
                    assert!((3. ..=5.).contains(&r), "dE_U ratio {r}");
                }
            }
            assert!(rel <= 1e-8, "dE_U Richardson rel {rel:e}");
        }
    }
}

// ---------------------------------------------------------------------------
// Generalized radial norm of PP_CHI.

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
struct Mesh {
    points: usize,
    dx: f64,
    r: Vec<f64>,
    rab: Vec<f64>,
}
fn mesh() -> Mesh {
    let (points, end, r0) = (801, 12.0_f64, 0.01_f64);
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab = r.iter().map(|r| dx * (r + r0)).collect();
    Mesh { points, dx, r, rab }
}
fn local(m: &Mesh, z: f64) -> Vec<f64> {
    let rc = 1.6;
    m.r.iter()
        .map(|&r| {
            if r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * dft_physics::data::erf(r / rc) / r
            }
        })
        .collect()
}
/// Exponents of the synthetic dataset: projectors `r^(l+1) exp(-b_i r^2)`
/// (l = 0, 0, 1), orbitals `c r^(l+1) exp(-a r^2)`, augmentation
/// `Q_ij^L = amp_ij (1 + 0.2 L) r^(L+2) exp(-r^2 / w^2)`.
const BETA_EXP: [f64; 3] = [1., 0.5, 1. / 3.];
const BETA_L: [usize; 3] = [0, 0, 1];
const CHI_EXP: [f64; 2] = [0.6, 0.5];
const W: f64 = 1.2;
fn amp(i: usize, j: usize) -> f64 {
    0.6 * (0.25 + 0.05 * i as f64 + 0.04 * j as f64)
}
/// `int_0^inf r^(2n) exp(-a r^2) dr` for n = 1, 2.
fn gauss_moment(n: usize, a: f64) -> f64 {
    match n {
        1 => PI.sqrt() / (4. * a.powf(1.5)),
        2 => 3. * PI.sqrt() / (8. * a.powf(2.5)),
        _ => unreachable!(),
    }
}
/// Closed-form `(plain, generalized)` for channel `c` (0: s, 1: p) and scale.
fn closed_form(channel: usize, scale: f64) -> (f64, f64) {
    let l = channel;
    let a = CHI_EXP[channel];
    let plain = scale * scale * gauss_moment(l + 1, 2. * a);
    let overlaps: Vec<f64> = (0..3)
        .map(|i| {
            if BETA_L[i] == l {
                scale * gauss_moment(l + 1, a + BETA_EXP[i])
            } else {
                0.
            }
        })
        .collect();
    let q = |i: usize, j: usize| {
        if BETA_L[i] == BETA_L[j] {
            amp(i.min(j), i.max(j)) * PI.sqrt() * W.powi(3) / 4.
        } else {
            0.
        }
    };
    let mut aug = 0.;
    for i in 0..3 {
        for j in 0..3 {
            aug += overlaps[i] * q(i, j) * overlaps[j];
        }
    }
    (plain, plain + aug)
}
fn uspp_text(chi_scale: [f64; 2]) -> String {
    let m = mesh();
    let z = 4.;
    let points = m.points;
    let mut betas = String::new();
    for (i, &l) in BETA_L.iter().enumerate() {
        let v: Vec<f64> =
            m.r.iter()
                .map(|r| r.powi(l as i32 + 1) * (-BETA_EXP[i] * r * r).exp())
                .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let mut q = vec![0.; 9];
    let mut body = String::new();
    for i in 0..3 {
        for j in i..3 {
            if BETA_L[i] == BETA_L[j] {
                let v = amp(i, j) * PI.sqrt() * W.powi(3) / 4.;
                q[i * 3 + j] = v;
                q[j * 3 + i] = v;
            }
            for l in (BETA_L[i].abs_diff(BETA_L[j])..=BETA_L[i] + BETA_L[j]).step_by(2) {
                let v: Vec<f64> =
                    m.r.iter()
                        .map(|&r| {
                            amp(i, j)
                                * (1. + 0.2 * l as f64)
                                * r.powi(l as i32 + 2)
                                * (-r * r / (W * W)).exp()
                        })
                        .collect();
                body.push_str(&format!(
                    "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                    array(&v),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
    }
    let chi = |c: usize| {
        array(
            &m.r.iter()
                .map(|r| chi_scale[c] * r.powi(c as i32 + 1) * (-CHI_EXP[c] * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    let rho = vec![0.; points];
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC test data, no real element.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ><PP_AUGMENTATION q_with_l="T" nqf="0" nqlc="3"><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION></PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&m.r),
        array(&m.rab),
        array(&local(&m, z)),
        array(&q),
        chi(0),
        chi(1),
        array(&rho),
        dx = m.dx,
    )
}
fn nc_text(chi_scale: [f64; 2]) -> String {
    let m = mesh();
    let points = m.points;
    let chi = |c: usize| {
        array(
            &m.r.iter()
                .map(|r| chi_scale[c] * r.powi(c as i32 + 1) * (-CHI_EXP[c] * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC, no real data.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="4" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="0" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="1">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="0">{}</PP_CHI.2></PP_PSWFC></UPF>"#,
        array(&m.r),
        array(&m.rab),
        array(&local(&m, 4.)),
        array(&vec![0.; points]),
        chi(0),
        chi(1),
        dx = m.dx,
    )
}

#[test]
fn generalized_norm_matches_closed_form_and_reduces_for_nc() {
    let pp = dft_upf::parse_upf_any_class(&uspp_text([1., 1.])).unwrap();
    for channel in 0..2 {
        let n = generalized_radial_norm_squared(&pp, channel).unwrap();
        let (plain, generalized) = closed_form(channel, 1.);
        println!(
            "USPP channel {channel} (l = {}): plain {:.15} (closed {plain:.15}), generalized {:.15} (closed {generalized:.15}), augmentation {:.6e}",
            n.l, n.plain, n.generalized, n.augmentation
        );
        assert!((n.plain - plain).abs() <= 1e-8);
        assert!((n.generalized - generalized).abs() <= 1e-8);
        assert!(
            n.augmentation.abs() > 1e-3,
            "fixture must have a visible augmentation part"
        );
        assert_eq!(
            n.plain.to_bits(),
            radial_norm_squared(&pp, channel).unwrap().to_bits()
        );
    }
    // NC: generalized is the plain norm bit for bit; validation unchanged.
    let s_norm = closed_form(0, 1.).0.sqrt();
    let p_norm = closed_form(1, 1.).0.sqrt();
    let nc = dft_upf::parse_upf_any_class(&nc_text([1. / s_norm, 1. / p_norm])).unwrap();
    for channel in 0..2 {
        let n = generalized_radial_norm_squared(&nc, channel).unwrap();
        assert_eq!(n.generalized.to_bits(), n.plain.to_bits());
        assert_eq!(n.augmentation, 0.);
        assert_eq!(n.column_scale(), 1.);
        assert_eq!(
            validate_hubbard_channel(&nc, channel, "nc").is_ok(),
            validate_hubbard_channel_with_metric(&nc, channel, "nc").is_ok()
        );
        assert!(validate_hubbard_channel_with_metric(&nc, channel, "nc").is_ok());
    }
    let raw_nc = dft_upf::parse_upf_any_class(&nc_text([1., 1.])).unwrap();
    assert!(validate_hubbard_channel(&raw_nc, 0, "nc").is_err());
    assert!(validate_hubbard_channel_with_metric(&raw_nc, 0, "nc").is_err());
}

#[test]
fn generalized_norm_check_accepts_s_normalized_and_rejects_plain_normalized() {
    // Scale chi so that <chi|S|chi> = 1 with the measured (quadrature) norms.
    let raw = dft_upf::parse_upf_any_class(&uspp_text([1., 1.])).unwrap();
    let g: Vec<f64> = (0..2)
        .map(|c| {
            generalized_radial_norm_squared(&raw, c)
                .unwrap()
                .generalized
        })
        .collect();
    let p: Vec<f64> = (0..2)
        .map(|c| generalized_radial_norm_squared(&raw, c).unwrap().plain)
        .collect();
    let s_normalized =
        dft_upf::parse_upf_any_class(&uspp_text([1. / g[0].sqrt(), 1. / g[1].sqrt()])).unwrap();
    let plain_normalized =
        dft_upf::parse_upf_any_class(&uspp_text([1. / p[0].sqrt(), 1. / p[1].sqrt()])).unwrap();
    for channel in 0..2 {
        let n = validate_hubbard_channel_with_metric(&s_normalized, channel, "Xx").unwrap();
        println!(
            "S-normalized channel {channel}: generalized {:.15}, plain {:.15}, column scale {:.15}",
            n.generalized,
            n.plain,
            n.column_scale()
        );
        assert!((n.generalized - 1.).abs() <= 1e-12);
        // The plain-norm check (G-h) rejects the S-normalized channel ...
        assert!(validate_hubbard_channel(&s_normalized, channel, "Xx").is_err());
        // ... and the metric check rejects the plain-normalized one, by name.
        let err = validate_hubbard_channel_with_metric(&plain_normalized, channel, "Xx 3d")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Xx 3d") && err.contains("generalized norm"),
            "{err}"
        );
        assert!(validate_hubbard_channel(&plain_normalized, channel, "Xx").is_ok());
        // column_scale maps plain-normalized columns to unit generalized norm.
        let q = generalized_radial_norm_squared(&plain_normalized, channel).unwrap();
        let scaled = q.column_scale().powi(2) * q.generalized;
        assert!((scaled - 1.).abs() <= 1e-12, "{scaled}");
    }
}

/// U0 probe (stage S5-U0, read-only): plain and generalized `PP_CHI` norms of
/// real UPF files. Prints one tab-separated line per file and channel; asserts
/// only that each file parses. Run on the validation host, never with UPF
/// files in the repository:
///
/// ```sh
/// BAANDI_DFTU_U0_UPF_DIR=<dir with the pinned UPF files> \
///   cargo test --release -p dft-physics --test hubbard_augmented \
///   u0_chi_norm_probe -- --ignored --nocapture
/// ```
#[test]
#[ignore = "U0 probe: needs real UPF files in BAANDI_DFTU_U0_UPF_DIR"]
fn u0_chi_norm_probe() {
    let dir = std::env::var("BAANDI_DFTU_U0_UPF_DIR").expect("BAANDI_DFTU_U0_UPF_DIR");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("upf")))
        .collect();
    files.sort();
    println!(
        "U0\tfile\tclass\telement\tfunctional\tchannel\tlabel\tl\toccupation\tplain\taugmentation\tgeneralized\t|plain-1|\t|gen-1|\tplain_ok\tgen_ok\tgen_ppq\t|gen_ppq-1|\tmax_q_defect"
    );
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let pp: Pseudopotential = dft_upf::from_file_any_class(&path)
            .unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
        let Some(wfcs) = pp.atomic_wavefunctions() else {
            println!(
                "U0\t{name}\t{}\t{}\t{}\t-\tno PP_PSWFC",
                pp.class().name(),
                pp.element(),
                pp.functional()
            );
            continue;
        };
        for (c, w) in wfcs.iter().enumerate() {
            let n = generalized_radial_norm_squared(&pp, c).unwrap();
            let (dp, dg) = ((n.plain - 1.).abs(), (n.generalized - 1.).abs());
            // Diagnostic only: the same sum with the file's stored PP_Q in place
            // of int Q_ij^0 dr (the engine's q), to separate the dataset's own
            // normalization convention from the monopole defect of its Q(r).
            let (gen_ppq, q_defect) = match pp.augmentation() {
                Some(a) => {
                    let np = pp.projectors().len();
                    let mut sum = n.plain;
                    for i in 0..np {
                        for j in 0..np {
                            sum += n.overlaps[i] * a.q_integrals[i * np + j] * n.overlaps[j];
                        }
                    }
                    (sum, a.max_q_integral_defect)
                }
                None => (n.plain, 0.),
            };
            println!(
                "U0\t{name}\t{}\t{}\t{}\t{c}\t{}\t{}\t{}\t{:.10}\t{:+.10}\t{:.10}\t{dp:.3e}\t{dg:.3e}\t{}\t{}\t{gen_ppq:.10}\t{:.3e}\t{q_defect:.3e}",
                pp.class().name(),
                pp.element(),
                pp.functional()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                w.label.as_deref().unwrap_or("-"),
                w.l,
                w.occupation.map_or("-".into(), |o| format!("{o}")),
                n.plain,
                n.augmentation,
                n.generalized,
                dp <= 1e-6,
                dg <= 1e-6,
                (gen_ppq - 1.).abs(),
            );
        }
    }
}
