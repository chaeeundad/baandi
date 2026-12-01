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
