//! USPP-S2b gates for `ref_davidson_generalized` (ticket USPP-S2, design 6.2,
//! 11.2) on synthetic dense Hermitian-definite pencils:
//! (a) eigenvalues against an independent dense oracle (S^-1/2 H S^-1/2 by
//!     two Hermitian EVDs, no Cholesky) and against the prescribed spectrum,
//!     S-orthonormality defect <= 1e-12, residuals reported;
//! (b) with S = I exactly the generalized solver returns the NC
//!     `ref_davidson_complex::solve` eigenpairs bit for bit;
//! (d) simulated ranks 1/2/3 agree with serial to 1e-12 relative, every rank
//!     holds the same bits, reruns and worker-thread counts are bit-identical.
use dft_mpi::{Collective, simulate};
use dft_numerics::{
    linalg::{ComplexMatrix as Matrix, hermitian_eigh},
    pool::WorkerPool,
};
use dft_solvers::{
    SolverError,
    ref_davidson::{Options, ReducedPlacement},
    ref_davidson_complex::{self, DistributedComplexOperator},
    ref_davidson_generalized::{self, DistributedGeneralizedComplexOperator},
};
use num_complex::Complex64 as C;
use std::sync::Arc;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1_u64 << 53) as f64) - 0.5
    }
    fn c(&mut self) -> C {
        C::new(self.next(), self.next())
    }
}

fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(a.rows(), b.cols()).unwrap();
    for j in 0..b.cols() {
        for i in 0..a.rows() {
            out[(i, j)] = (0..a.cols()).map(|k| a[(i, k)] * b[(k, j)]).sum();
        }
    }
    out
}
fn adjoint(a: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(a.cols(), a.rows()).unwrap();
    for j in 0..a.cols() {
        for i in 0..a.rows() {
            out[(j, i)] = a[(i, j)].conj();
        }
    }
    out
}
fn hermitized(mut a: Matrix) -> Matrix {
    for j in 0..a.cols() {
        a[(j, j)].im = 0.;
        for i in 0..j {
            let z = (a[(i, j)] + a[(j, i)].conj()) * 0.5;
            a[(i, j)] = z;
            a[(j, i)] = z.conj();
        }
    }
    a
}

/// Pencil with a prescribed generalized spectrum. S = I + P Q P^H with Q
/// having a negative eigenvalue (S still SPD, as for USPP); H = M W M with
/// M = S^1/2 (EVD) and W a random unitary rotation of diag(spectrum), so
/// `H x = l S x` iff `W y = l y` with `y = M x`: the spectrum is exact.
fn pencil(dim: usize, spectrum: &[f64], seed: u64) -> (Matrix, Matrix) {
    let mut rng = Rng(seed);
    let projectors = 4;
    let mut p = Matrix::zeros(dim, projectors).unwrap();
    for j in 0..projectors {
        for i in 0..dim {
            p[(i, j)] = rng.c() * (0.6 / (1. + 0.15 * i as f64));
        }
    }
    let mut q = Matrix::zeros(projectors, projectors).unwrap();
    for i in 0..projectors {
        for j in 0..=i {
            let z = C::new(rng.next() * 0.4, 0.);
            q[(i, j)] = z;
            q[(j, i)] = z;
        }
        q[(i, i)] = C::new(if i == 0 { -0.35 } else { 0.8 + 0.3 * i as f64 }, 0.);
    }
    let mut s = mul(&mul(&p, &q), &adjoint(&p));
    for i in 0..dim {
        s[(i, i)] += C::new(1., 0.);
    }
    let s = hermitized(s);
    let (sw, su) = hermitian_eigh(&s).unwrap();
    assert!(sw[0] > 1e-3, "fixture S must be SPD: {}", sw[0]);
    let mut root = Matrix::zeros(dim, dim).unwrap();
    for j in 0..dim {
        for i in 0..dim {
            root[(i, j)] = (0..dim)
                .map(|k| su[(i, k)] * sw[k].sqrt() * su[(j, k)].conj())
                .sum();
        }
    }
    // Random unitary from the EVD of a random Hermitian matrix.
    let mut a = Matrix::zeros(dim, dim).unwrap();
    for j in 0..dim {
        for i in 0..=j {
            let z = rng.c();
            a[(i, j)] = z;
            a[(j, i)] = z.conj();
        }
    }
    let (_, u) = hermitian_eigh(&hermitized(a)).unwrap();
    let mut w = Matrix::zeros(dim, dim).unwrap();
    for j in 0..dim {
        for i in 0..dim {
            w[(i, j)] = (0..dim)
                .map(|k| u[(i, k)] * spectrum[k] * u[(j, k)].conj())
                .sum();
        }
    }
    let h = hermitized(mul(&mul(&root, &w), &root));
    (h, s)
}

/// Independent dense oracle: lowest generalized eigenvalues through
/// S^-1/2 H S^-1/2 (two Hermitian EVDs; no Cholesky, no Davidson).
fn oracle(h: &Matrix, s: &Matrix) -> Vec<f64> {
    let dim = h.rows();
    let (sw, su) = hermitian_eigh(s).unwrap();
    let mut inv = Matrix::zeros(dim, dim).unwrap();
    for j in 0..dim {
        for i in 0..dim {
            inv[(i, j)] = (0..dim)
                .map(|k| su[(i, k)] * (1. / sw[k].sqrt()) * su[(j, k)].conj())
                .sum();
        }
    }
    hermitian_eigh(&hermitized(mul(&mul(&inv, h), &inv)))
        .unwrap()
        .0
}

struct Dense {
    h: Matrix,
    s: Option<Matrix>,
    rows: Vec<usize>,
    pool: Option<Arc<WorkerPool>>,
}
impl Dense {
    fn gather<K: Collective>(&self, comm: &K, x: &Matrix) -> Result<Matrix, SolverError> {
        let dim = self.h.rows();
        let mut full = Matrix::zeros(dim, x.cols())?;
        for j in 0..x.cols() {
            for (i, &g) in self.rows.iter().enumerate() {
                full[(g, j)] = x[(i, j)];
            }
        }
        let flat: Vec<f64> = full.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
        let mut sum = vec![0.; flat.len()];
        comm.tree_sum_f64(&flat, &mut sum)
            .map_err(|e| SolverError::Application(e.to_string()))?;
        for (z, p) in full.as_mut_slice().iter_mut().zip(sum.as_chunks::<2>().0) {
            *z = C::new(p[0], p[1]);
        }
        Ok(full)
    }
    fn local_apply(&self, a: &Matrix, full: &Matrix, out: &mut Matrix) {
        for j in 0..full.cols() {
            for (i, &g) in self.rows.iter().enumerate() {
                out[(i, j)] = (0..a.rows()).map(|k| a[(g, k)] * full[(k, j)]).sum();
            }
        }
    }
}
impl DistributedComplexOperator for Dense {
    fn global_len(&self) -> usize {
        self.h.rows()
    }
    fn local_rows(&self) -> &[usize] {
        &self.rows
    }
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        self.pool.clone()
    }
    fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &Matrix,
        out: &mut Matrix,
    ) -> Result<(), SolverError> {
        let full = self.gather(comm, x)?;
        self.local_apply(&self.h, &full, out);
        Ok(())
    }
}
impl DistributedGeneralizedComplexOperator for Dense {
    fn global_len(&self) -> usize {
        self.h.rows()
    }
    fn local_rows(&self) -> &[usize] {
        &self.rows
    }
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        self.pool.clone()
    }
    fn apply_h_and_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &Matrix,
        hx: &mut Matrix,
        sx: &mut Matrix,
    ) -> Result<(), SolverError> {
        let full = self.gather(comm, x)?;
        self.local_apply(&self.h, &full, hx);
        match &self.s {
            Some(s) => self.local_apply(s, &full, sx),
            None => sx.as_mut_slice().copy_from_slice(x.as_slice()),
        }
        Ok(())
    }
    fn apply_s_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &Matrix,
        sx: &mut Matrix,
    ) -> Result<(), SolverError> {
        match &self.s {
            Some(s) => {
                let full = self.gather(comm, x)?;
                self.local_apply(s, &full, sx);
            }
            None => sx.as_mut_slice().copy_from_slice(x.as_slice()),
        }
        Ok(())
    }
}

fn local_rows(dim: usize, rank: usize, ranks: usize) -> Vec<usize> {
    (0..dim).filter(|i| i % ranks == rank).collect()
}
fn start(rows: &[usize], n: usize, seed: u64) -> Matrix {
    let mut rng = Rng(seed);
    let mut full = vec![C::default(); 1000 * n];
    for z in &mut full {
        *z = rng.c() * 0.05;
    }
    let mut x = Matrix::zeros(rows.len(), n).unwrap();
    for j in 0..n {
        for (i, &g) in rows.iter().enumerate() {
            x[(i, j)] = full[g * n + j] + C::new(f64::from(g == j), 0.);
        }
    }
    x
}
fn diagonals(op: &Dense) -> (Vec<f64>, Vec<f64>) {
    let h = op.rows.iter().map(|&g| op.h[(g, g)].re).collect();
    let s = op
        .rows
        .iter()
        .map(|&g| op.s.as_ref().map_or(1., |s| s[(g, g)].re))
        .collect();
    (h, s)
}
fn options(n: usize, capacity: usize, placement: ReducedPlacement) -> Options {
    let mut o = Options::new(n, 1e-13, n);
    o.max_iterations = 200;
    o.capacity = capacity;
    o.placement = placement;
    o.return_hx = true;
    o
}

/// Spectra: well separated, exactly degenerate triplet (+ a pair), and a
/// tight 1e-7 triplet inside the retained bands (a cluster cut by the band
/// count needs buffer bands, as in the NC solver; not tested here).
fn spectra(dim: usize) -> Vec<(&'static str, Vec<f64>)> {
    let base = |i: usize| -1.2 + 0.37 * i as f64 + 0.002 * (i * i) as f64;
    let separated: Vec<f64> = (0..dim).map(base).collect();
    let mut degenerate = separated.clone();
    degenerate[1] = degenerate[0];
    degenerate[2] = degenerate[0];
    degenerate[4] = degenerate[3];
    let mut cluster = separated.clone();
    for k in 1..3 {
        cluster[k] = cluster[0] + 1e-7 * k as f64;
    }
    vec![
        ("separated", separated),
        ("degenerate", degenerate),
        ("cluster", cluster),
    ]
}

#[test]
fn generalized_matches_dense_oracle_and_is_s_orthonormal() {
    let mut worst_value = 0_f64;
    let mut worst_defect = 0_f64;
    let mut worst_residual = 0_f64;
    for (dim, n, capacity) in [(18, 3, 0), (30, 5, 12), (44, 7, 0)] {
        for (name, spectrum) in spectra(dim) {
            let (h, s) = pencil(dim, &spectrum, 7 + dim as u64);
            let exact = oracle(&h, &s);
            let mut sorted = spectrum.clone();
            sorted.sort_by(f64::total_cmp);
            for (a, b) in exact.iter().zip(&sorted) {
                assert!(
                    (a - b).abs() <= 1e-11 * b.abs().max(1.),
                    "{name} oracle {a} {b}"
                );
            }
            for placement in [ReducedPlacement::Replicated, ReducedPlacement::Root] {
                let o = options(n, capacity, placement);
                let sol = simulate(1, |comm| {
                    let rows = local_rows(dim, 0, 1);
                    let x0 = start(&rows, n, 99);
                    let mut op = Dense {
                        h: h.clone(),
                        s: Some(s.clone()),
                        rows,
                        pool: None,
                    };
                    let (hd, sd) = diagonals(&op);
                    ref_davidson_generalized::solve(comm, &mut op, &x0, &hd, &sd, o).unwrap()
                })
                .pop()
                .unwrap();
                assert!(
                    sol.converged.iter().all(|c| *c),
                    "{name} {dim} not converged"
                );
                for (k, value) in sol.eigenvalues.iter().enumerate() {
                    let err = (value - exact[k]).abs() / exact[k].abs().max(1.);
                    worst_value = worst_value.max(err);
                    assert!(
                        err <= 1e-10,
                        "{name} dim {dim} band {k}: {value} vs {}",
                        exact[k]
                    );
                }
                // Independent defect on the returned vectors with the dense S.
                let x = &sol.eigenvectors;
                let gram = mul(&adjoint(x), &mul(&s, x));
                let mut defect = 0_f64;
                for j in 0..n {
                    for i in 0..n {
                        defect = defect.max((gram[(i, j)] - C::new(f64::from(i == j), 0.)).norm());
                    }
                }
                worst_defect = worst_defect.max(defect).max(sol.s_orthonormality_defect);
                assert!(defect <= 1e-12, "{name} defect {defect:e}");
                assert!(sol.s_orthonormality_defect <= 1e-12);
                let worst = sol.residual_norms.iter().copied().fold(0., f64::max);
                worst_residual = worst_residual.max(worst);
                assert!(worst <= 1e-5, "{name} residual {worst:e}");
                // Reported SX equals the dense S X.
                let sx = mul(&s, x);
                let dsx = sx
                    .as_slice()
                    .iter()
                    .zip(sol.sx.as_ref().unwrap().as_slice())
                    .map(|(a, b)| (a - b).norm())
                    .fold(0., f64::max);
                assert!(dsx <= 1e-12, "{name} SX {dsx:e}");
            }
        }
    }
    eprintln!(
        "S2b generalized Davidson: max rel eigenvalue error {worst_value:e}, max S-defect {worst_defect:e}, max residual {worst_residual:e} Ha"
    );
}

#[test]
fn identity_overlap_reproduces_nc_solver_bitwise() {
    let dim = 40;
    let n = 6;
    let spectrum = &spectra(dim)[1].1;
    let (h, _) = pencil(dim, spectrum, 3);
    for ranks in [1, 2, 3] {
        for (capacity, placement) in [
            (0, ReducedPlacement::Replicated),
            (14, ReducedPlacement::Root),
        ] {
            let results = simulate(ranks, |comm| {
                let rows = local_rows(dim, comm.rank(), ranks);
                let x0 = start(&rows, n, 5);
                let mut op = Dense {
                    h: h.clone(),
                    s: None,
                    rows,
                    pool: None,
                };
                let (hd, sd) = diagonals(&op);
                let o = options(n, capacity, placement);
                let nc = ref_davidson_complex::solve(comm, &mut op, &x0, &hd, o).unwrap();
                let g = ref_davidson_generalized::solve(comm, &mut op, &x0, &hd, &sd, o).unwrap();
                (nc, g)
            });
            for (nc, g) in results {
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&nc.eigenvalues), bits(&g.eigenvalues), "ranks {ranks}");
                assert_eq!(nc.eigenvectors, g.eigenvectors, "ranks {ranks}");
                assert_eq!(nc.hx, g.hx);
                assert_eq!(nc.converged, g.converged);
                assert_eq!(nc.record.restarts, g.record.restarts);
                assert_eq!(nc.record.reduced_solves, g.record.reduced_solves);
                if capacity != 0 {
                    assert!(g.record.restarts > 0, "restart path not exercised");
                }
            }
        }
    }
}

#[test]
fn ranks_and_threads_are_deterministic() {
    let dim = 36;
    let n = 5;
    let spectrum = &spectra(dim)[2].1;
    let (h, s) = pencil(dim, spectrum, 11);
    let run = |ranks: usize, threads: usize| {
        simulate(ranks, |comm| {
            let rows = local_rows(dim, comm.rank(), ranks);
            let x0 = start(&rows, n, 17);
            let mut op = Dense {
                h: h.clone(),
                s: Some(s.clone()),
                rows,
                pool: Some(WorkerPool::new(threads).unwrap()),
            };
            let (hd, sd) = diagonals(&op);
            let o = options(n, 11, ReducedPlacement::Replicated);
            let sol = ref_davidson_generalized::solve(comm, &mut op, &x0, &hd, &sd, o).unwrap();
            (
                sol.eigenvalues,
                sol.eigenvectors,
                sol.s_orthonormality_defect,
            )
        })
    };
    let serial = run(1, 1).pop().unwrap();
    assert_eq!(serial, run(1, 1).pop().unwrap(), "serial rerun");
    assert_eq!(serial, run(1, 3).pop().unwrap(), "thread count");
    for ranks in [2, 3] {
        let a = run(ranks, 1);
        for r in &a {
            assert_eq!(r.0, a[0].0, "ranks {ranks}: values differ between ranks");
        }
        assert_eq!(a, run(ranks, 1), "ranks {ranks} rerun");
        assert_eq!(a, run(ranks, 2), "ranks {ranks} thread count");
        for (x, y) in a[0].0.iter().zip(&serial.0) {
            assert!(
                (x - y).abs() <= 1e-12 * y.abs().max(1.),
                "ranks {ranks}: {x} {y}"
            );
        }
    }
}

#[test]
fn dependent_start_is_rejected() {
    let dim = 12;
    let (h, s) = pencil(dim, &spectra(dim)[0].1, 1);
    simulate(1, |comm| {
        let rows = local_rows(dim, 0, 1);
        let mut x0 = start(&rows, 3, 2);
        let first = x0.column(0).to_vec();
        x0.column_mut(1).copy_from_slice(&first);
        let mut op = Dense {
            h: h.clone(),
            s: Some(s.clone()),
            rows,
            pool: None,
        };
        let (hd, sd) = diagonals(&op);
        assert!(
            ref_davidson_generalized::solve(
                comm,
                &mut op,
                &x0,
                &hd,
                &sd,
                options(3, 0, ReducedPlacement::Replicated)
            )
            .is_err()
        );
        let bad_s: Vec<f64> = sd.iter().map(|_| 0.).collect();
        let good = start(&op.rows.clone(), 3, 2);
        let o = options(3, 0, ReducedPlacement::Replicated);
        assert!(ref_davidson_generalized::solve(comm, &mut op, &good, &hd, &bad_s, o).is_err());
    });
}

#[test]
fn generalized_occupied_residual_guard_enforces_s_metric_bound() {
    let dim = 24;
    let bands = 4;
    let occupied = 2;
    let (h, s) = pencil(dim, &spectra(dim)[0].1, 31);
    let mut o = Options::new(bands, 5e-14, occupied);
    o.max_iterations = 200;
    o.return_hx = true;
    let r_tol = o.occupied_residual_threshold(0).unwrap();
    assert!(o.occupied_residual_threshold(occupied).is_none());

    for ranks in [1, 4] {
        simulate(ranks, |comm| {
            let rows = local_rows(dim, comm.rank(), comm.size());
            let x0 = start(&rows, bands, 11);
            let mut op = Dense {
                h: h.clone(),
                s: Some(s.clone()),
                rows,
                pool: None,
            };
            let (hd, sd) = diagonals(&op);
            let sol = ref_davidson_generalized::solve(comm, &mut op, &x0, &hd, &sd, o).unwrap();
            assert!(sol.converged[..occupied].iter().all(|&v| v));
            assert!(sol.s_orthonormality_defect <= 1e-12);
            for (b, &res) in sol.residual_norms.iter().enumerate().take(occupied) {
                assert!(
                    res < r_tol,
                    "ranks {ranks} band {b} S-metric residual {res:e} >= r_tol {r_tol:e}"
                );
            }

            // Conditional generalized behavior: NSCF sentinel and early-SCF 1e-6 Ha
            // do not activate the tight residual guard.
            let mut o_nscf = Options::new(bands, f64::MIN_POSITIVE, bands);
            o_nscf.max_iterations = 200;
            assert!(o_nscf.occupied_residual_threshold(0).is_none());
            let sol_nscf =
                ref_davidson_generalized::solve(comm, &mut op, &x0, &hd, &sd, o_nscf).unwrap();
            assert!(
                sol_nscf.record.iterations.len() < o_nscf.max_iterations,
                "ranks {ranks}: generalized NSCF sentinel collapsed"
            );
            assert!(sol_nscf.s_orthonormality_defect <= 1e-12);

            let mut o_early = Options::new(bands, 1e-6, occupied);
            o_early.max_iterations = 200;
            assert!(o_early.occupied_residual_threshold(0).is_none());
            let sol_early =
                ref_davidson_generalized::solve(comm, &mut op, &x0, &hd, &sd, o_early).unwrap();
            assert!(sol_early.converged[..occupied].iter().all(|&v| v));
            assert!(sol_early.s_orthonormality_defect <= 1e-12);
            assert!(sol_early.record.iterations.len() < sol_nscf.record.iterations.len());
        });
    }
}
