//! USPP-S2b gates for `dft_physics::uspp` (ticket USPP-S2, design 5, 6, 11.2)
//! on a synthetic USPP-like two-atom set (4 + 3 channels, decaying projector
//! columns, Q blocks with a negative eigenvalue) in a cubic and a skewed cell
//! at Gamma and general k:
//! (c) `S = I + P Q P^H` against the explicit dense matrix; `s_diag`; the
//!     certified `lambda_min(S)` against a dense EVD; SPD rejection;
//!     the H half bit-identical to the NC complex Hamiltonian;
//! (b) Q = 0: generalized solver on the USPP operator returns the NC solver's
//!     eigenpairs on the NC operator bit for bit;
//!     generalized solver on Q != 0, full (cross-l) D against a dense
//!     generalized oracle; S-orthonormality;
//! (d) simulated ranks 1/2/3 parity, rank-replicated bits, thread independence.
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::Cell;
use dft_mpi::{Collective, simulate};
use dft_numerics::{
    linalg::{ComplexMatrix as Matrix, hermitian_eigh},
    pool::WorkerPool,
};
use dft_physics::{
    distributed_complex::DistributedComplexHamiltonian,
    hamiltonian::NonlocalOperator,
    uspp::{
        DistributedGeneralizedComplexHamiltonian, OVERLAP_SPD_THRESHOLD, OverlapOperator,
        UsppError, channel_layout, expand_channels, overlap_min_eigenvalue,
    },
};
use dft_solvers::{
    ref_davidson::{Options, ReducedPlacement},
    ref_davidson_complex, ref_davidson_generalized,
};
use dft_units::Hartree;
use num_complex::Complex64 as C;

const CHANNELS: [usize; 2] = [4, 3];

fn cells() -> Vec<(&'static str, Cell)> {
    vec![
        (
            "cubic",
            Cell::from_user_rows_bohr([[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]).unwrap(),
        ),
        (
            "skewed",
            Cell::from_user_rows_bohr([[6., 0., 0.], [0.7, 5.5, 0.], [0.3, -0.2, 7.]]).unwrap(),
        ),
    ]
}

fn symmetric(n: usize, seed: usize, diag: impl Fn(usize) -> f64, off: f64) -> Vec<f64> {
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..i {
            let z = off * (((i * 7 + j * 3 + seed) as f64).sin());
            a[i * n + j] = z;
            a[j * n + i] = z;
        }
        a[i * n + i] = diag(i);
    }
    a
}

/// Q blocks with one negative eigenvalue per atom (scaled by `scale`).
fn q_blocks(scale: f64) -> Vec<Vec<f64>> {
    CHANNELS
        .iter()
        .enumerate()
        .map(|(a, &n)| {
            symmetric(
                n,
                a,
                |i| if i == 0 { -0.4 } else { 0.5 + 0.2 * i as f64 },
                0.15,
            )
            .into_iter()
            .map(|v| v * scale)
            .collect()
        })
        .collect()
}
fn full_couplings() -> Vec<Vec<f64>> {
    CHANNELS
        .iter()
        .enumerate()
        .map(|(a, &n)| symmetric(n, 3 + a, |i| 0.6 - 0.25 * i as f64, -0.11))
        .collect()
}
fn nc_couplings() -> Vec<Vec<f64>> {
    CHANNELS
        .iter()
        .map(|&n| {
            (0..n * n)
                .map(|i| if i / n == i % n { 0.7 } else { -0.13 })
                .collect()
        })
        .collect()
}

struct Fixture {
    basis: PlaneWaveBasis,
    grid: FftGridSpec,
    nonlocal: NonlocalOperator,
    potential: Vec<f64>,
}
fn fixture(cell: &Cell, k: [f64; 3], couplings: &[Vec<f64>]) -> Fixture {
    let basis = PlaneWaveBasis::at_k(cell, Hartree(2.0), k).unwrap();
    let db = PlaneWaveBasis::new(cell, Hartree(8.0)).unwrap();
    let grid = FftGridSpec::new(&basis, &db, None).unwrap();
    let atoms = CHANNELS
        .iter()
        .zip(couplings)
        .enumerate()
        .map(|(a, (&count, coupling))| {
            let columns = (0..count)
                .map(|j| {
                    basis
                        .momenta()
                        .iter()
                        .map(|g| {
                            C::from_polar(
                                0.45 / (1. + 0.6 * g.norm_squared),
                                g.cartesian[0] * (j + 1) as f64 * 0.37
                                    + g.cartesian[1] * 0.23
                                    + g.cartesian[2] * 0.11 * (a + 1) as f64,
                            )
                        })
                        .collect()
                })
                .collect();
            (columns, coupling.clone())
        })
        .collect();
    let nonlocal = NonlocalOperator::from_columns(basis.momenta().to_vec(), atoms, 4);
    let dims = grid.dims();
    let potential = ndarray::Array3::from_shape_fn(dims, |(i, j, l)| {
        0.2 * (std::f64::consts::TAU * i as f64 / dims[0] as f64).cos()
            + 0.1 * (std::f64::consts::TAU * j as f64 / dims[1] as f64).sin()
            - 0.07 * (std::f64::consts::TAU * l as f64 / dims[2] as f64).cos()
    })
    .as_slice()
    .unwrap()
    .to_vec();
    Fixture {
        basis,
        grid,
        nonlocal,
        potential,
    }
}

fn dense_projectors(f: &Fixture) -> Matrix {
    let n = f.basis.vectors().len();
    let p = f.nonlocal.projector_count();
    Matrix::new(
        n,
        p,
        f.nonlocal
            .projector_rows(&(0..n).collect::<Vec<_>>())
            .unwrap(),
    )
    .unwrap()
}
/// Explicit `I + P blockdiag(Q) P^H`.
fn dense_s(p: &Matrix, q: &[Vec<f64>]) -> Matrix {
    let n = p.rows();
    let mut s = Matrix::zeros(n, n).unwrap();
    for b in 0..n {
        for a in 0..n {
            let mut z = C::new(f64::from(a == b), 0.);
            let mut offset = 0;
            for (&c, block) in CHANNELS.iter().zip(q) {
                for i in 0..c {
                    for j in 0..c {
                        z += p[(a, offset + i)] * block[i * c + j] * p[(b, offset + j)].conj();
                    }
                }
                offset += c;
            }
            s[(a, b)] = z;
        }
    }
    s
}
fn waves(rows: &[usize], bands: usize) -> Matrix {
    let mut x = Matrix::zeros(rows.len(), bands).unwrap();
    for j in 0..bands {
        for (i, &g) in rows.iter().enumerate() {
            x[(i, j)] = C::new(
                ((g * 7 + j * 13 + 1) as f64).sin(),
                ((g * 11 + j * 3 + 2) as f64).cos(),
            );
        }
    }
    x
}
fn pool(threads: usize) -> std::sync::Arc<WorkerPool> {
    WorkerPool::new(threads).unwrap()
}
fn owned_potential(f: &Fixture, offsets: &[usize]) -> Vec<f64> {
    offsets.iter().map(|&i| f.potential[i]).collect()
}
fn uspp_op<K: Collective>(
    comm: &K,
    f: &Fixture,
    couplings: Option<Vec<Vec<f64>>>,
    q: Vec<Vec<f64>>,
    capacity: usize,
    threads: usize,
) -> DistributedGeneralizedComplexHamiltonian {
    let mut op = DistributedGeneralizedComplexHamiltonian::new_owned(
        comm,
        &f.basis,
        &f.grid,
        &f.nonlocal,
        couplings,
        q,
        capacity,
        pool(threads),
    )
    .unwrap();
    let v = owned_potential(f, &op.plane_offsets());
    op.set_owned_potential(&v, 0).unwrap();
    op
}
fn nc_op<K: Collective>(
    comm: &K,
    f: &Fixture,
    capacity: usize,
    threads: usize,
) -> DistributedComplexHamiltonian {
    let mut op = DistributedComplexHamiltonian::new_owned(
        &f.basis,
        &f.grid,
        &f.nonlocal,
        capacity,
        comm.rank(),
        comm.size(),
        pool(threads),
    )
    .unwrap();
    let v = owned_potential(f, &op.plane_offsets());
    op.set_owned_potential(&v, 0).unwrap();
    op
}
const KS: [[f64; 3]; 3] = [[0.; 3], [0.25, 0.25, 0.25], [0.13, -0.21, 0.07]];

#[test]
fn channel_expansion_follows_nonlocal_layout() {
    let ls = [0, 1, 1];
    assert_eq!(channel_layout(&ls).len(), 7);
    let radial = [1., 0., 0., 0., 2., 3., 0., 3., 4.];
    let a = expand_channels(&ls, &radial).unwrap();
    // channels: (0,0,0) (1,1,-1) (1,1,0) (1,1,1) (2,1,-1) (2,1,0) (2,1,1)
    assert_eq!(a[0], 1.);
    assert_eq!(a[7 + 1], 2.);
    assert_eq!(a[7 + 4], 3.);
    assert_eq!(a[4 * 7 + 1], 3.);
    assert_eq!(a[7 + 5], 0.);
    assert_eq!(a[6 * 7 + 6], 4.);
}

#[test]
fn overlap_matches_dense_and_certifies_spd() {
    let mut worst_apply = 0_f64;
    let mut worst_lambda = 0_f64;
    for (name, cell) in cells() {
        for k in KS {
            let f = fixture(&cell, k, &nc_couplings());
            let p = dense_projectors(&f);
            let q = q_blocks(1.);
            let s = dense_s(&p, &q);
            let (dense_values, _) = hermitian_eigh(&s).unwrap();
            let x = waves(&(0..p.rows()).collect::<Vec<_>>(), 3);
            for ranks in [1, 2, 3] {
                let out = simulate(ranks, |comm| {
                    let op = uspp_op(comm, &f, None, q.clone(), 3, 1);
                    let rows = op.local_rows().to_vec();
                    let mut ov = OverlapOperator::from_nonlocal(
                        comm,
                        &f.nonlocal,
                        &rows,
                        q.clone(),
                        3,
                        pool(1),
                    )
                    .unwrap();
                    let local = waves(&rows, 3);
                    let mut sx = Matrix::zeros(rows.len(), 3).unwrap();
                    ov.apply_block(comm, &local, &mut sx).unwrap();
                    let mut err = 0_f64;
                    for j in 0..3 {
                        for (i, &g) in rows.iter().enumerate() {
                            let want: C = (0..p.rows()).map(|b| s[(g, b)] * x[(b, j)]).sum();
                            err = err.max((sx[(i, j)] - want).norm());
                        }
                    }
                    for (i, &g) in rows.iter().enumerate() {
                        err = err.max((ov.s_diag()[i] - s[(g, g)].re).abs());
                        assert_eq!(op.s_diag()[i].to_bits(), ov.s_diag()[i].to_bits());
                    }
                    (err, ov.min_eigenvalue())
                });
                for (err, lambda) in &out {
                    assert_eq!(lambda.to_bits(), out[0].1.to_bits(), "replicated lambda");
                    let want = dense_values[0].min(1.);
                    let dl = (lambda - want).abs();
                    worst_apply = worst_apply.max(*err);
                    worst_lambda = worst_lambda.max(dl);
                    assert!(*err <= 1e-13, "{name} {k:?} S apply {err:e}");
                    assert!(dl <= 1e-12, "{name} {k:?} lambda {lambda} vs {want}");
                    assert!(*lambda > OVERLAP_SPD_THRESHOLD && *lambda < 1.);
                }
            }
        }
    }
    eprintln!(
        "S2b overlap: max |S x - S_dense x| {worst_apply:e}, max |lambda_min - dense| {worst_lambda:e}"
    );
}

#[test]
fn non_spd_overlap_is_rejected() {
    let (_, cell) = cells().pop().unwrap();
    let f = fixture(&cell, KS[2], &nc_couplings());
    let p = dense_projectors(&f);
    // Gram spectrum of the projectors: q = -c I makes S = I - c P P^H, whose
    // smallest eigenvalue is 1 - c sigma_max.
    let mut gram = Matrix::zeros(p.cols(), p.cols()).unwrap();
    for b in 0..p.cols() {
        for a in 0..p.cols() {
            gram[(a, b)] = (0..p.rows()).map(|i| p[(i, a)].conj() * p[(i, b)]).sum();
        }
    }
    let (sigma, _) = hermitian_eigh(&gram).unwrap();
    let top = *sigma.last().unwrap();
    let minus = |c: f64| -> Vec<Vec<f64>> {
        CHANNELS
            .iter()
            .map(|&n| {
                (0..n * n)
                    .map(|i| if i / n == i % n { -c } else { 0. })
                    .collect()
            })
            .collect()
    };
    for (c, reject) in [
        (0.5 / top, false),
        ((1. - 1e-10) / top, true),
        (2. / top, true),
    ] {
        let q = minus(c);
        let lambda = overlap_min_eigenvalue(&gram, &CHANNELS, &q).unwrap();
        let (dense, _) = hermitian_eigh(&dense_s(&p, &q)).unwrap();
        assert!(
            (lambda - dense[0].min(1.)).abs() <= 1e-11,
            "{lambda} {}",
            dense[0]
        );
        for ranks in [1, 2] {
            let out = simulate(ranks, |comm| {
                DistributedGeneralizedComplexHamiltonian::new_owned(
                    comm,
                    &f.basis,
                    &f.grid,
                    &f.nonlocal,
                    None,
                    q.clone(),
                    2,
                    pool(1),
                )
                .map(|_| ())
            });
            for r in out {
                match (reject, r) {
                    (true, Err(UsppError::NonPositiveOverlap { min_eigenvalue, .. })) => {
                        assert!(min_eigenvalue <= OVERLAP_SPD_THRESHOLD)
                    }
                    (false, Ok(())) => {}
                    (_, other) => panic!("c = {c}: unexpected {other:?}"),
                }
            }
        }
    }
    // Asymmetric Q is a named shape error, never silently symmetrized.
    let mut bad = q_blocks(1.);
    bad[1][1] += 1e-3;
    let r = simulate(1, |comm| {
        DistributedGeneralizedComplexHamiltonian::new_owned(
            comm,
            &f.basis,
            &f.grid,
            &f.nonlocal,
            None,
            bad.clone(),
            2,
            pool(1),
        )
        .map(|_| ())
    });
    assert!(matches!(r[0], Err(UsppError::InvalidBlock { atom: 1, .. })));
}

#[test]
fn h_half_is_nc_bitwise_and_full_d_matches_dense() {
    for (name, cell) in cells() {
        for k in KS {
            // (1) NC couplings: H half identical to the NC operator.
            let f = fixture(&cell, k, &nc_couplings());
            for ranks in [1, 3] {
                simulate(ranks, |comm| {
                    let mut nc = nc_op(comm, &f, 3, 1);
                    let mut us = uspp_op(comm, &f, None, q_blocks(1.), 3, 1);
                    let rows = us.local_rows().to_vec();
                    let x = waves(&rows, 3);
                    let mut a = Matrix::zeros(rows.len(), 3).unwrap();
                    let mut b = a.clone();
                    let mut sx = a.clone();
                    let mut sx2 = a.clone();
                    nc.apply_block(comm, &x, &mut a).unwrap();
                    us.apply_h_and_s_block(comm, &x, &mut b, &mut sx).unwrap();
                    assert_eq!(a, b, "{name} {k:?} H half");
                    us.apply_s_block(comm, &x, &mut sx2).unwrap();
                    assert_eq!(sx, sx2, "S half vs S-only");
                    us.apply_block(comm, &x, &mut b).unwrap();
                    assert_eq!(a, b, "H-only");
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(nc.diagonal_static()), bits(us.diagonal_static()));
                });
            }
            // (2) Full symmetric D with cross-channel coupling, set at runtime.
            let full = full_couplings();
            let ff = fixture(&cell, k, &full);
            let dense_h = simulate(1, |comm| nc_op(comm, &ff, 1, 1).dense_matrix(comm).unwrap())
                .pop()
                .unwrap();
            let x = waves(&(0..dense_h.rows()).collect::<Vec<_>>(), 2);
            for ranks in [1, 2] {
                simulate(ranks, |comm| {
                    let mut us = uspp_op(comm, &f, None, q_blocks(1.), 2, 1);
                    us.set_couplings(full.clone()).unwrap();
                    let rows = us.local_rows().to_vec();
                    let mut hx = Matrix::zeros(rows.len(), 2).unwrap();
                    let mut sx = hx.clone();
                    us.apply_h_and_s_block(comm, &waves(&rows, 2), &mut hx, &mut sx)
                        .unwrap();
                    let mut err = 0_f64;
                    for j in 0..2 {
                        for (i, &g) in rows.iter().enumerate() {
                            let want: C = (0..dense_h.rows())
                                .map(|b| dense_h[(g, b)] * x[(b, j)])
                                .sum();
                            err = err.max((hx[(i, j)] - want).norm());
                        }
                    }
                    assert!(err <= 1e-12, "{name} {k:?} full-D H error {err:e}");
                    // Dense diagonal = T + V_N(0) + D part, V_N(0) = mean V.
                    let vmean = f.potential.iter().sum::<f64>() / f.potential.len() as f64;
                    for (i, &g) in rows.iter().enumerate() {
                        let d = us.diagonal_static()[i] + vmean - dense_h[(g, g)].re;
                        assert!(d.abs() <= 1e-12, "{name} diagonal {d:e}");
                    }
                });
            }
        }
    }
}

fn start(rows: &[usize], n: usize) -> Matrix {
    let mut x = Matrix::zeros(rows.len(), n).unwrap();
    for j in 0..n {
        for (i, &g) in rows.iter().enumerate() {
            x[(i, j)] = C::new(f64::from(g == j), 0.)
                + C::new(
                    ((g + 1) * (j + 2)) as f64 * 0.001,
                    ((g + 2) * (j + 1)) as f64 * 0.002,
                );
        }
    }
    x
}
fn options(n: usize) -> Options {
    let mut o = Options::new(n, 1e-13, n);
    o.max_iterations = 300;
    o.return_hx = true;
    o.placement = ReducedPlacement::Replicated;
    o
}
fn h_diag(diag: &[f64], f: &Fixture) -> Vec<f64> {
    let vmean = f.potential.iter().sum::<f64>() / f.potential.len() as f64;
    diag.iter().map(|d| d + vmean).collect()
}

#[test]
fn q_zero_generalized_reproduces_nc_solver_bitwise() {
    let n = 5;
    for (name, cell) in cells() {
        for k in [KS[0], KS[2]] {
            let f = fixture(&cell, k, &nc_couplings());
            let zero: Vec<Vec<f64>> = CHANNELS.iter().map(|&c| vec![0.; c * c]).collect();
            for ranks in [1, 2, 3] {
                simulate(ranks, |comm| {
                    let cap = 2 * n;
                    let mut nc = nc_op(comm, &f, cap, 1);
                    let mut us = uspp_op(comm, &f, None, zero.clone(), cap, 1);
                    assert_eq!(us.min_overlap_eigenvalue(), 1.);
                    let rows = us.local_rows().to_vec();
                    let x0 = start(&rows, n);
                    let hd = h_diag(nc.diagonal_static(), &f);
                    let sd = us.s_diag().to_vec();
                    let a =
                        ref_davidson_complex::solve(comm, &mut nc, &x0, &hd, options(n)).unwrap();
                    let b =
                        ref_davidson_generalized::solve(comm, &mut us, &x0, &hd, &sd, options(n))
                            .unwrap();
                    assert!(a.converged.iter().all(|c| *c));
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&a.eigenvalues),
                        bits(&b.eigenvalues),
                        "{name} {k:?} r{ranks}"
                    );
                    assert_eq!(a.eigenvectors, b.eigenvectors);
                    assert_eq!(a.hx, b.hx);
                    assert!(b.s_orthonormality_defect <= 1e-12);
                });
            }
        }
    }
}

/// Lowest generalized eigenvalues via S^-1/2 H S^-1/2 (two dense EVDs).
fn oracle(h: &Matrix, s: &Matrix) -> Vec<f64> {
    let n = h.rows();
    let (sw, su) = hermitian_eigh(s).unwrap();
    let mut inv = Matrix::zeros(n, n).unwrap();
    for j in 0..n {
        for i in 0..n {
            inv[(i, j)] = (0..n)
                .map(|k| su[(i, k)] * (1. / sw[k].sqrt()) * su[(j, k)].conj())
                .sum();
        }
    }
    let mut m = Matrix::zeros(n, n).unwrap();
    for j in 0..n {
        for i in 0..n {
            m[(i, j)] = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .map(|(a, b)| inv[(i, a)] * h[(a, b)] * inv[(b, j)])
                .sum();
        }
    }
    for j in 0..n {
        m[(j, j)].im = 0.;
        for i in 0..j {
            let z = (m[(i, j)] + m[(j, i)].conj()) * 0.5;
            m[(i, j)] = z;
            m[(j, i)] = z.conj();
        }
    }
    hermitian_eigh(&m).unwrap().0
}

#[test]
fn generalized_solver_on_uspp_operator_matches_dense_oracle() {
    let n = 4;
    let full = full_couplings();
    let mut worst = 0_f64;
    let mut worst_defect = 0_f64;
    for (name, cell) in cells() {
        let k = KS[2];
        let f = fixture(&cell, k, &full);
        let q = q_blocks(1.);
        let dense_h = simulate(1, |comm| nc_op(comm, &f, 1, 1).dense_matrix(comm).unwrap())
            .pop()
            .unwrap();
        let exact = oracle(&dense_h, &dense_s(&dense_projectors(&f), &q));
        let run = |ranks: usize, threads: usize| {
            simulate(ranks, |comm| {
                let mut us = uspp_op(comm, &f, Some(full.clone()), q.clone(), 2 * n, threads);
                let rows = us.local_rows().to_vec();
                let hd = h_diag(us.diagonal_static(), &f);
                let sd = us.s_diag().to_vec();
                let sol = ref_davidson_generalized::solve(
                    comm,
                    &mut us,
                    &start(&rows, n),
                    &hd,
                    &sd,
                    options(n),
                )
                .unwrap();
                assert!(sol.converged.iter().all(|c| *c));
                (
                    sol.eigenvalues,
                    sol.s_orthonormality_defect,
                    sol.eigenvectors,
                )
            })
        };
        let serial = run(1, 1);
        assert_eq!(serial, run(1, 2), "{name}: thread count changes bits");
        for ranks in [1, 2, 3] {
            let out = run(ranks, 1);
            for (values, defect, _) in &out {
                assert_eq!(values, &out[0].0, "rank-replicated values");
                worst_defect = worst_defect.max(*defect);
                assert!(*defect <= 1e-12, "{name} defect {defect:e}");
                for (b, v) in values.iter().enumerate() {
                    let err = (v - exact[b]).abs() / exact[b].abs().max(1.);
                    worst = worst.max(err);
                    assert!(
                        err <= 1e-10,
                        "{name} r{ranks} band {b}: {v} vs {}",
                        exact[b]
                    );
                    let dv = (v - serial[0].0[b]).abs() / v.abs().max(1.);
                    assert!(dv <= 1e-12, "rank parity {dv:e}");
                }
            }
            assert_eq!(out, run(ranks, 1), "rerun r{ranks}");
        }
    }
    eprintln!(
        "S2b USPP operator solve: max rel eigenvalue error {worst:e}, max S-defect {worst_defect:e}"
    );
}

// ---------------------------------------------------------------------------
// USPP-S2c: augmentation tables, becsum and the D^eff / n_aug consistency
// (design 7.1, 7.2; Lean L3 bridge). Synthetic UPF text only.
mod augmentation {
    use super::*;
    use dft_physics::{
        hamiltonian::Species,
        uspp::{AugmentationTables, UsppSpeciesTables, accumulate_becsum, pack_blocks},
    };
    use std::f64::consts::PI;

    fn array(v: &[f64]) -> String {
        v.iter()
            .map(|v| format!("{v:.17e}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
    /// Synthetic ultrasoft UPF (projectors l = 0, 0, 1; q_with_l = T).
    /// `same_radial`: every L of a pair carries the same Q(r) = a r^2
    /// exp(-r^2 / w^2) (then Q_ab(r) = Q(r)/r^2 Y_a Y_b exactly, the oracle
    /// below); otherwise Q^L(r) = a r^(L+2) exp(-r^2 / w^2).
    pub(super) fn uspp_text(scale: f64, same_radial: bool) -> String {
        let points = 801;
        let (end, r0) = (12.0_f64, 0.002_f64);
        let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
        let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
        let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
        let local: Vec<f64> = r
            .iter()
            .map(|&r| {
                if r == 0. {
                    -8. / (1.5 * PI.sqrt())
                } else {
                    -4. * dft_physics::data::erf(r / 1.5) / r
                }
            })
            .collect();
        let ls = [0usize, 0, 1];
        let mut betas = String::new();
        for (i, &l) in ls.iter().enumerate() {
            let v: Vec<f64> = r
                .iter()
                .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
                .collect();
            betas.push_str(&format!(
                "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
                array(&v),
                k = i + 1
            ));
        }
        let w = 0.9_f64;
        let amp = |i: usize, j: usize| scale * (0.3 + 0.1 * i as f64 + 0.07 * j as f64);
        let mut q = vec![0.; 9];
        let mut body = String::new();
        for i in 0..3 {
            for j in i..3 {
                if ls[i] == ls[j] {
                    let v = amp(i, j) * PI.sqrt() * w.powi(3) / 4.;
                    q[i * 3 + j] = v;
                    q[j * 3 + i] = v;
                }
                for l in (ls[i].abs_diff(ls[j])..=ls[i] + ls[j]).step_by(2) {
                    let (p, factor) = if same_radial {
                        (2, 1.)
                    } else {
                        (l as i32 + 2, 1. + 0.2 * l as f64)
                    };
                    let v: Vec<f64> = r
                        .iter()
                        .map(|&r| amp(i, j) * factor * r.powi(p) * (-r * r / (w * w)).exp())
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
        let body = format!("<PP_Q>{}</PP_Q>{body}", array(&q));
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC ultrasoft test data; not a real pseudopotential.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="2" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="0" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ><PP_AUGMENTATION q_with_l="T" nqf="0" nqlc="3">{body}</PP_AUGMENTATION></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
            array(&r),
            array(&rab),
            array(&local),
            array(&vec![0.; points]),
        )
    }
    fn pp(scale: f64, same_radial: bool) -> dft_upf::Pseudopotential {
        dft_upf::parse_upf_any_class(&uspp_text(scale, same_radial)).unwrap()
    }
    const POSITIONS: [[f64; 3]; 2] = [[0.4, 0.3, -0.2], [2.1, 1.7, 2.6]];

    fn tables(p: &dft_upf::Pseudopotential, cell: &Cell, g: &[[f64; 3]]) -> AugmentationTables {
        AugmentationTables::new(
            &[Species {
                potential: p,
                positions_bohr: &POSITIONS,
            }],
            g,
            cell.volume_bohr3(),
        )
        .unwrap()
    }

    /// Omega Q_ab(0) = q_ab of the overlap (same Q(r) integral, never PP_Q).
    #[test]
    fn monopole_equals_overlap_q() {
        let (_, cell) = cells().remove(1);
        let p = pp(1.0, false);
        let t = tables(&p, &cell, &[[0.; 3]]);
        let q = UsppSpeciesTables::from_pseudopotential(&p).unwrap();
        let nc = q.channel_count;
        let mut worst: f64 = 0.;
        for a in 0..nc {
            for b in 0..nc {
                let mut rho = vec![vec![0.; nc * nc]; 2];
                rho[0][a * nc + b] = 1.;
                rho[0][b * nc + a] = 1.;
                let want = if a == b {
                    q.q_channels[a * nc + a]
                } else {
                    2. * q.q_channels[a * nc + b]
                };
                let got = t.monopole(0, &rho).unwrap();
                worst = worst.max((got - want).abs());
            }
        }
        println!("S2c monopole: max |Omega Q_ab(0) - q_ab| = {worst:.3e}");
        assert!(worst <= 1e-14, "{worst}");
    }

    /// Q_ab^I(G) against a direct 3D quadrature of the real-space function
    /// Q(r)/r^2 Y_a(r^) Y_b(r^) centred at tau_I (no Gaunt, no Bessel).
    #[test]
    fn transform_matches_direct_real_space_quadrature() {
        let (_, cell) = cells().remove(1);
        let p = pp(1.0, true);
        let g = [
            [0.31, -0.42, 0.57],
            [-1.1, 0.25, 0.4],
            [0.0, 0.0, 1.35],
            [0.9, 1.2, -0.7],
        ];
        let t = tables(&p, &cell, &g);
        let ls = [0usize, 0, 1];
        let layout = channel_layout(&ls);
        let nc = layout.len();
        let omega = cell.volume_bohr3();
        let w = 0.9_f64;
        let amp = |i: usize, j: usize| 0.3 + 0.1 * i.min(j) as f64 + 0.07 * i.max(j) as f64;
        // Radial Simpson on [0, 8], angular Gauss-Legendre x trapezoid.
        let (nr, rmax) = (400usize, 8.0);
        let h = rmax / nr as f64;
        let gl = gauss_legendre(40);
        let nphi = 80;
        let mut worst: f64 = 0.;
        let mut scale: f64 = 0.;
        for (gi, gv) in g.iter().enumerate() {
            // Per atom table value for every channel pair through a unit becsum.
            for (atom, tau) in POSITIONS.iter().enumerate() {
                // Angular-radial integral of every pair.
                let mut direct = vec![C::default(); nc * nc];
                for ir in 0..=nr {
                    let r = ir as f64 * h;
                    let wr = h / 3.
                        * if ir == 0 || ir == nr {
                            1.
                        } else if ir % 2 == 1 {
                            4.
                        } else {
                            2.
                        };
                    let radial = (-r * r / (w * w)).exp(); // Q(r)/r^2 / amp
                    for &(z, wz) in &gl {
                        let s = (1. - z * z).sqrt();
                        for k in 0..nphi {
                            let phi = 2. * PI * k as f64 / nphi as f64;
                            let u = [s * phi.cos(), s * phi.sin(), z];
                            let dot = r * (gv[0] * u[0] + gv[1] * u[1] + gv[2] * u[2]);
                            let e = C::from_polar(1., -dot)
                                * (wr * wz * 2. * PI / nphi as f64 * r * r * radial);
                            let y: Vec<f64> = layout
                                .iter()
                                .map(|&(_, l, m)| {
                                    dft_upf::radial::real_spherical_harmonic(l, m, u).unwrap()
                                })
                                .collect();
                            for a in 0..nc {
                                for b in a..nc {
                                    direct[a * nc + b] += e * (y[a] * y[b]);
                                }
                            }
                        }
                    }
                }
                let phase = C::from_polar(1., -(gv[0] * tau[0] + gv[1] * tau[1] + gv[2] * tau[2]));
                for a in 0..nc {
                    for b in a..nc {
                        let want =
                            direct[a * nc + b] * phase * (amp(layout[a].0, layout[b].0) / omega);
                        // Unit becsum on (a, b) of this atom: n_aug(G) = w Q_ab(G).
                        let mut rho = vec![vec![0.; nc * nc]; 2];
                        rho[atom][a * nc + b] = if a == b { 1. } else { 0.5 };
                        rho[atom][b * nc + a] = if a == b { 1. } else { 0.5 };
                        let mut out = vec![C::default(); g.len()];
                        t.density(&rho, &mut out).unwrap();
                        worst = worst.max((out[gi] - want).norm());
                        scale = scale.max(want.norm());
                    }
                }
            }
        }
        println!(
            "S2c Q_ab(G) vs direct real-space quadrature: max abs diff {worst:.3e} (max |Q| {scale:.3e})"
        );
        // Quadrature-limited (file log mesh vs uniform Simpson); a phase, sign,
        // harmonic or structure-factor error would be O(1).
        assert!(worst <= 1e-7 * scale, "{worst} vs {scale}");
    }

    fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
                let mut dp = 0.;
                for _ in 0..100 {
                    let (mut p0, mut p1) = (1., x);
                    for k in 2..=n {
                        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                        p0 = p1;
                        p1 = p2;
                    }
                    dp = n as f64 * (x * p1 - p0) / (x * x - 1.);
                    let dx = p1 / dp;
                    x -= dx;
                    if dx.abs() < 1e-16 {
                        break;
                    }
                }
                (x, 2. / ((1. - x * x) * dp * dp))
            })
            .collect()
    }

    /// The sphere vectors (4x of a 2 Ha wavefunction basis) of a cell.
    fn sphere(cell: &Cell) -> PlaneWaveBasis {
        PlaneWaveBasis::new(cell, Hartree(8.0)).unwrap()
    }
    fn hermitian_potential(s: &PlaneWaveBasis) -> Vec<C> {
        let index: std::collections::HashMap<[i32; 3], usize> = s
            .vectors()
            .iter()
            .enumerate()
            .map(|(i, g)| (g.miller, i))
            .collect();
        let raw = |m: [i32; 3]| {
            C::new(
                0.3 / (1. + (m[0] * m[0] + 2 * m[1] * m[1] + 3 * m[2] * m[2]) as f64)
                    * ((m[0] + 2 * m[1] - m[2]) as f64 * 0.7).cos(),
                0.2 / (1. + (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) as f64)
                    * ((3 * m[0] - m[1] + 2 * m[2]) as f64 * 0.3).sin(),
            )
        };
        s.vectors()
            .iter()
            .map(|g| {
                let neg = g.miller.map(|v| -v);
                assert!(index.contains_key(&neg));
                // V(-G) = conj V(G): symmetric combination.
                (raw(g.miller) + raw(neg).conj()) * 0.5
            })
            .collect()
    }

    /// `n_aug` is Hermitian (real field) and `sum rho I = Omega sum Re(conj V
    /// n_aug)` (D^eff integral is the Parseval dual of the density).
    #[test]
    fn potential_integrals_are_the_dual_of_the_density() {
        for (name, cell) in cells() {
            let p = pp(1.0, false);
            let s = sphere(&cell);
            let g: Vec<_> = s.vectors().iter().map(|v| v.cartesian).collect();
            let t = tables(&p, &cell, &g);
            let nc = 5;
            let rho: Vec<Vec<f64>> = (0..2)
                .map(|a| symmetric(nc, 11 + a, |i| 0.4 + 0.1 * i as f64, 0.13))
                .collect();
            let mut n = vec![C::default(); g.len()];
            t.density(&rho, &mut n).unwrap();
            let index: std::collections::HashMap<[i32; 3], usize> = s
                .vectors()
                .iter()
                .enumerate()
                .map(|(i, g)| (g.miller, i))
                .collect();
            let mut asym: f64 = 0.;
            for (i, v) in s.vectors().iter().enumerate() {
                let j = index[&v.miller.map(|m| -m)];
                asym = asym.max((n[i] - n[j].conj()).norm());
            }
            let v = hermitian_potential(&s);
            let omega = cell.volume_bohr3();
            let direct: f64 = omega
                * v.iter()
                    .zip(&n)
                    .map(|(v, n)| v.re * n.re + v.im * n.im)
                    .sum::<f64>();
            let integrals = t.potential_integrals(&v).unwrap();
            let dual: f64 = rho
                .iter()
                .zip(&integrals)
                .map(|(r, i)| r.iter().zip(i).map(|(a, b)| a * b).sum::<f64>())
                .sum();
            let symmetric_blocks = integrals
                .iter()
                .all(|b| (0..nc).all(|i| (0..nc).all(|j| b[i * nc + j] == b[j * nc + i])));
            println!(
                "S2c {name}: |n(-G) - conj n(G)| max {asym:.3e}; int V n_aug = {direct:.15e}, sum rho D = {dual:.15e}, diff {:.3e}",
                (direct - dual).abs()
            );
            assert!(asym <= 1e-15, "{name}: {asym}");
            assert!(
                (direct - dual).abs() <= 1e-13 * direct.abs().max(1.),
                "{name}"
            );
            assert!(symmetric_blocks, "{name}");
        }
    }

    #[test]
    fn becsum_is_symmetric_and_matches_definition() {
        let channels = [5usize, 4];
        let p: usize = channels.iter().sum();
        let mut b = Matrix::zeros(p, 3).unwrap();
        for j in 0..3 {
            for i in 0..p {
                b[(i, j)] = C::new(
                    ((i * 5 + j * 3) as f64).sin(),
                    ((i * 2 + j * 7) as f64).cos(),
                );
            }
        }
        let w = [2.0, 0.7, 0.];
        let mut out = vec![0.; 25 + 16];
        accumulate_becsum(&b, &channels, &w, &mut out).unwrap();
        let mut worst: f64 = 0.;
        let mut offset = (0, 0);
        for &n in &channels {
            for a in 0..n {
                for c in 0..n {
                    let want: f64 = (0..3)
                        .map(|j| w[j] * (b[(offset.0 + a, j)].conj() * b[(offset.0 + c, j)]).re)
                        .sum();
                    let got = out[offset.1 + a * n + c];
                    worst = worst.max((got - want).abs());
                    assert_eq!(got.to_bits(), out[offset.1 + c * n + a].to_bits());
                }
            }
            offset = (offset.0 + n, offset.1 + n * n);
        }
        assert!(worst <= 1e-14, "{worst}");
        assert_eq!(pack_blocks(&[vec![1., 2.], vec![3.]]), vec![1., 2., 3.]);
    }

    /// Orbital finite differences of the augmented model functional
    /// `E(c) = sum D^0 rho + Omega sum_G Re(conj(V) n) + 1/2 Omega sum_G
    /// kappa |n|^2`, `n = ~n + n_aug`, against `2 f Re <e|H_eff c>` with
    /// `H_eff = V_eff + P (D^0 + int V_eff Q) P^H`, `V_eff = V + kappa n`
    /// (Lean L3 (a); central differences, h^2 trend). Gamma and general k,
    /// cubic and skewed cells.
    #[test]
    fn orbital_derivative_matches_effective_hamiltonian() {
        for (name, cell) in cells() {
            for k in [[0.; 3], [0.13, -0.21, 0.07]] {
                fd_case(name, &cell, k);
            }
        }
    }

    fn fd_case(name: &str, cell: &Cell, k: [f64; 3]) {
        let p = pp(0.8, false);
        let basis = PlaneWaveBasis::at_k(cell, Hartree(1.2), k).unwrap();
        let s = PlaneWaveBasis::new(cell, Hartree(4.8)).unwrap();
        let sphere: std::collections::HashMap<[i32; 3], usize> = s
            .vectors()
            .iter()
            .enumerate()
            .map(|(i, g)| (g.miller, i))
            .collect();
        let gcart: Vec<_> = s.vectors().iter().map(|v| v.cartesian).collect();
        let t = tables(&p, cell, &gcart);
        let species = [Species {
            potential: &p,
            positions_bohr: &POSITIONS,
        }];
        let nl = NonlocalOperator::new(&basis, cell.volume_bohr3(), &species).unwrap();
        let n = basis.vectors().len();
        let np = nl.projector_count();
        let proj = Matrix::new(
            n,
            np,
            nl.projector_rows(&(0..n).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap();
        let channels: Vec<usize> = nl.atoms().iter().map(|a| a.channel_count()).collect();
        let d0: Vec<Vec<f64>> = nl
            .atoms()
            .iter()
            .map(|a| a.coupling_hartree().to_vec())
            .collect();
        let omega = cell.volume_bohr3();
        let v = hermitian_potential(&s);
        let kappa: Vec<f64> = s
            .vectors()
            .iter()
            .map(|g| 0.05 / (1. + g.norm_squared))
            .collect();
        let f = [2.0, 1.3];
        let bands = f.len();
        let mut c = Matrix::zeros(n, bands).unwrap();
        for j in 0..bands {
            for i in 0..n {
                c[(i, j)] = C::new(
                    ((i * 3 + j * 5 + 1) as f64).sin(),
                    ((i * 7 + j + 2) as f64).cos(),
                ) / (1. + basis.momenta()[i].norm_squared);
            }
        }
        // Soft density on the sphere by G-space convolution.
        let soft = |c: &Matrix| -> Vec<C> {
            let mut out = vec![C::default(); s.vectors().len()];
            for j in 0..bands {
                for a in 0..n {
                    for b in 0..n {
                        let m: [i32; 3] = std::array::from_fn(|x| {
                            basis.vectors()[b].miller[x] - basis.vectors()[a].miller[x]
                        });
                        if let Some(&g) = sphere.get(&m) {
                            out[g] += f[j] * c[(a, j)].conj() * c[(b, j)] / omega;
                        }
                    }
                }
            }
            out
        };
        let project = |c: &Matrix| -> Matrix {
            let mut b = Matrix::zeros(np, bands).unwrap();
            for j in 0..bands {
                for a in 0..np {
                    b[(a, j)] = (0..n).map(|i| proj[(i, a)].conj() * c[(i, j)]).sum();
                }
            }
            b
        };
        let becsum = |c: &Matrix| -> Vec<Vec<f64>> {
            let mut flat = vec![0.; channels.iter().map(|x| x * x).sum()];
            accumulate_becsum(&project(c), &channels, &f, &mut flat).unwrap();
            dft_physics::uspp::unpack_blocks(&channels, &flat).unwrap()
        };
        let total = |c: &Matrix| -> (Vec<C>, Vec<Vec<f64>>) {
            let rho = becsum(c);
            let mut aug = vec![C::default(); s.vectors().len()];
            t.density(&rho, &mut aug).unwrap();
            let soft = soft(c);
            (soft.iter().zip(&aug).map(|(a, b)| a + b).collect(), rho)
        };
        let energy = |c: &Matrix| -> f64 {
            let (dens, rho) = total(c);
            let e_nl: f64 = rho
                .iter()
                .zip(&d0)
                .map(|(r, d)| r.iter().zip(d).map(|(a, b)| a * b).sum::<f64>())
                .sum();
            let e_v: f64 = omega
                * v.iter()
                    .zip(&dens)
                    .map(|(v, n)| v.re * n.re + v.im * n.im)
                    .sum::<f64>();
            let e_k: f64 = 0.5
                * omega
                * kappa
                    .iter()
                    .zip(&dens)
                    .map(|(k, n)| k * n.norm_sqr())
                    .sum::<f64>();
            e_nl + e_v + e_k
        };
        // H_eff c.
        let (dens, _) = total(&c);
        let veff: Vec<C> = v
            .iter()
            .zip(&dens)
            .zip(&kappa)
            .map(|((v, n), k)| v + k * n)
            .collect();
        let deff: Vec<Vec<f64>> = t
            .potential_integrals(&veff)
            .unwrap()
            .iter()
            .zip(&d0)
            .map(|(i, d)| i.iter().zip(d).map(|(a, b)| a + b).collect())
            .collect();
        let b = project(&c);
        let mut hc = Matrix::zeros(n, bands).unwrap();
        for j in 0..bands {
            for a in 0..n {
                let mut z = C::default();
                for bb in 0..n {
                    let m: [i32; 3] = std::array::from_fn(|x| {
                        basis.vectors()[a].miller[x] - basis.vectors()[bb].miller[x]
                    });
                    z += veff[sphere[&m]] * c[(bb, j)];
                }
                let mut offset = 0;
                for (&nch, d) in channels.iter().zip(&deff) {
                    for x in 0..nch {
                        for y in 0..nch {
                            z += proj[(a, offset + x)] * d[x * nch + y] * b[(offset + y, j)];
                        }
                    }
                    offset += nch;
                }
                hc[(a, j)] = z;
            }
        }
        // Direction e on both bands.
        let mut e = Matrix::zeros(n, bands).unwrap();
        for j in 0..bands {
            for i in 0..n {
                e[(i, j)] = C::new(((i * 11 + j) as f64).cos(), ((i * 13 + 3 * j) as f64).sin())
                    / (1. + basis.momenta()[i].norm_squared);
            }
        }
        let analytic: f64 = (0..bands)
            .map(|j| {
                2. * f[j]
                    * (0..n)
                        .map(|i| (e[(i, j)].conj() * hc[(i, j)]).re)
                        .sum::<f64>()
            })
            .sum();
        let shifted = |h: f64| {
            let mut x = c.clone();
            for (a, b) in x.as_mut_slice().iter_mut().zip(e.as_slice()) {
                *a += h * b;
            }
            energy(&x)
        };
        let fd = |h: f64| (shifted(h) - shifted(-h)) / (2. * h);
        let (e1, e2) = (
            (fd(1e-3) - analytic).abs() / analytic.abs(),
            (fd(5e-4) - analytic).abs() / analytic.abs(),
        );
        println!(
            "S2c {name} k={k:?}: dE analytic {analytic:.12e}; FD rel err h=1e-3 {e1:.3e}, h=5e-4 {e2:.3e} (ratio {:.2})",
            e1 / e2
        );
        assert!(e2 <= 1e-9, "{name}: {e2}");
        assert!(
            e1 / e2 > 3.0 || e1 <= 1e-12,
            "{name}: no h^2 trend {e1} {e2}"
        );
    }
}
