//! Physics-agnostic Green-function numerics shared by the NEGF solver.
//!
//! Everything here works on dense complex matrices and a retarded complex
//! energy `z = E + i*eta` (eta > 0). Nothing here knows about tight binding,
//! leads or devices, so the same pieces can later serve other Green-function
//! methods (for example KKR scattering-path operators or layered KKR leads).
//! Every routine either returns a checked result or a typed error; no partial
//! or non-finite value is ever returned as a result.

use faer::Mat;
use faer::Side;
use faer::linalg::solvers::Solve;
use num_complex::Complex64 as C64;

/// Typed failures of the Green-function numerics.
#[derive(Clone, Debug, PartialEq)]
pub enum GreensError {
    /// Matrix shapes do not agree.
    Shape {
        what: &'static str,
        expected: (usize, usize),
        found: (usize, usize),
    },
    /// A matrix or scalar contains NaN or infinity.
    NonFinite { what: &'static str },
    /// A block that must be Hermitian is not, within the stated relative tolerance.
    NotHermitian {
        what: &'static str,
        relative_deviation: f64,
        tolerance: f64,
    },
    /// The broadening must be finite and strictly positive (retarded convention).
    InvalidBroadening { eta: f64 },
    /// A dense solve produced a residual above tolerance or non-finite entries.
    SolveFailed {
        what: &'static str,
        residual: f64,
        tolerance: f64,
    },
    /// Surface decimation did not converge within the step limit.
    DecimationNotConverged {
        steps: usize,
        remaining_ratio: f64,
        tolerance: f64,
    },
}

impl std::fmt::Display for GreensError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for GreensError {}

/// Retarded complex energy `E + i*eta`, with eta checked to be finite and > 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetardedEnergy {
    energy: f64,
    eta: f64,
}

impl RetardedEnergy {
    pub fn new(energy: f64, eta: f64) -> Result<Self, GreensError> {
        if !energy.is_finite() {
            return Err(GreensError::NonFinite { what: "energy" });
        }
        if !(eta.is_finite() && eta > 0.0) {
            return Err(GreensError::InvalidBroadening { eta });
        }
        Ok(Self { energy, eta })
    }
    pub fn energy(&self) -> f64 {
        self.energy
    }
    pub fn eta(&self) -> f64 {
        self.eta
    }
    pub fn z(&self) -> C64 {
        C64::new(self.energy, self.eta)
    }
}

/// Frobenius norm.
pub fn frobenius(a: &Mat<C64>) -> f64 {
    let mut s = 0.0;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            s += a[(i, j)].norm_sqr();
        }
    }
    s.sqrt()
}

pub fn adjoint(a: &Mat<C64>) -> Mat<C64> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}

pub fn trace(a: &Mat<C64>) -> C64 {
    (0..a.nrows().min(a.ncols())).map(|i| a[(i, i)]).sum()
}

pub fn is_finite(a: &Mat<C64>) -> bool {
    (0..a.ncols())
        .all(|j| (0..a.nrows()).all(|i| a[(i, j)].re.is_finite() && a[(i, j)].im.is_finite()))
}

pub fn check_shape(
    what: &'static str,
    a: &Mat<C64>,
    rows: usize,
    cols: usize,
) -> Result<(), GreensError> {
    if a.nrows() != rows || a.ncols() != cols {
        return Err(GreensError::Shape {
            what,
            expected: (rows, cols),
            found: (a.nrows(), a.ncols()),
        });
    }
    if !is_finite(a) {
        return Err(GreensError::NonFinite { what });
    }
    Ok(())
}

/// Relative Hermiticity deviation ||A - A^H||_F / max(||A||_F, 1).
pub fn hermiticity_deviation(a: &Mat<C64>) -> f64 {
    let d = a - adjoint(a);
    frobenius(&d) / frobenius(a).max(1.0)
}

pub fn check_hermitian(what: &'static str, a: &Mat<C64>, tol: f64) -> Result<(), GreensError> {
    let dev = hermiticity_deviation(a);
    if dev > tol {
        return Err(GreensError::NotHermitian {
            what,
            relative_deviation: dev,
            tolerance: tol,
        });
    }
    Ok(())
}

/// Checked inverse of a square matrix by LU with partial pivoting.
/// The residual ||A X - I||_F / sqrt(n) must be below `tol`.
pub fn checked_inverse(
    what: &'static str,
    a: &Mat<C64>,
    tol: f64,
) -> Result<Mat<C64>, GreensError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(GreensError::Shape {
            what,
            expected: (n, n),
            found: (a.nrows(), a.ncols()),
        });
    }
    if !is_finite(a) {
        return Err(GreensError::NonFinite { what });
    }
    let lu = a.partial_piv_lu();
    let x = lu.solve(Mat::<C64>::identity(n, n));
    if !is_finite(&x) {
        return Err(GreensError::SolveFailed {
            what,
            residual: f64::INFINITY,
            tolerance: tol,
        });
    }
    let r = a * &x - Mat::<C64>::identity(n, n);
    let residual = frobenius(&r) / (n.max(1) as f64).sqrt();
    if residual.is_nan() || residual > tol {
        return Err(GreensError::SolveFailed {
            what,
            residual,
            tolerance: tol,
        });
    }
    Ok(x)
}

/// Resolvent `(z - H - Sigma)^-1` with a residual-checked solve.
pub fn resolvent(
    z: C64,
    h: &Mat<C64>,
    sigma: &Mat<C64>,
    tol: f64,
) -> Result<Mat<C64>, GreensError> {
    let n = h.nrows();
    let a = Mat::from_fn(n, n, |i, j| if i == j { z } else { C64::new(0.0, 0.0) }) - h - sigma;
    checked_inverse("resolvent", &a, tol)
}

/// Broadening `Gamma = i (Sigma - Sigma^H)`.
pub fn broadening(sigma: &Mat<C64>) -> Mat<C64> {
    let d = sigma - adjoint(sigma);
    Mat::from_fn(d.nrows(), d.ncols(), |i, j| C64::new(0.0, 1.0) * d[(i, j)])
}

/// Spectral function `A = i (G - G^H)`.
pub fn spectral(g: &Mat<C64>) -> Mat<C64> {
    broadening(g)
}

/// Smallest eigenvalue of a Hermitian matrix (the Hermitian part is used).
pub fn min_hermitian_eigenvalue(a: &Mat<C64>) -> Result<f64, GreensError> {
    let n = a.nrows();
    if n == 0 {
        return Ok(0.0);
    }
    let h = Mat::from_fn(n, n, |i, j| (a[(i, j)] + a[(j, i)].conj()) * 0.5);
    let ev = h
        .self_adjoint_eigenvalues(Side::Lower)
        .map_err(|_| GreensError::SolveFailed {
            what: "hermitian eigenvalues",
            residual: f64::NAN,
            tolerance: 0.0,
        })?;
    Ok(ev.into_iter().fold(f64::INFINITY, f64::min))
}

/// Eigenvalues (ascending) of a Hermitian matrix.
pub fn hermitian_eigenvalues(a: &Mat<C64>) -> Result<Vec<f64>, GreensError> {
    let n = a.nrows();
    let h = Mat::from_fn(n, n, |i, j| (a[(i, j)] + a[(j, i)].conj()) * 0.5);
    h.self_adjoint_eigenvalues(Side::Lower)
        .map_err(|_| GreensError::SolveFailed {
            what: "hermitian eigenvalues",
            residual: f64::NAN,
            tolerance: 0.0,
        })
}

/// Settings of the surface decimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecimationSettings {
    pub tol: f64,
    pub max_steps: usize,
    pub solve_residual_tol: f64,
}

/// Outcome of a surface decimation.
#[derive(Clone, Debug)]
pub struct SurfaceGreen {
    pub g: Mat<C64>,
    pub steps: usize,
    pub remaining_ratio: f64,
}

/// Retarded surface Green function of a semi-infinite block-tridiagonal chain.
///
/// The chain is cell 0 (the surface), 1, 2, ... with on-site block `h00` and
/// `<n|H|n+1> = t_out` (coupling from a cell to the next cell away from the
/// surface). Solves `g = (z - h00 - t_out g_bulk t_out^H)` in the Lopez Sancho,
/// Lopez Sancho and Rubio decimation form (J. Phys. F 15, 851 (1985)).
pub fn surface_green(
    z: C64,
    h00: &Mat<C64>,
    t_out: &Mat<C64>,
    s: DecimationSettings,
) -> Result<SurfaceGreen, GreensError> {
    let n = h00.nrows();
    check_shape("lead on-site block", h00, n, n)?;
    check_shape("lead hopping block", t_out, n, n)?;
    let zi = Mat::from_fn(n, n, |i, j| if i == j { z } else { C64::new(0.0, 0.0) });
    // alpha: effective hopping to the next (outer) cell, beta: to the previous one.
    let mut alpha = t_out.clone();
    let mut beta = adjoint(t_out);
    let mut eps_s = h00.clone();
    let mut eps = h00.clone();
    let scale = frobenius(t_out).max(f64::MIN_POSITIVE);
    if frobenius(t_out) == 0.0 {
        let g = checked_inverse(
            "surface green (decoupled lead)",
            &(&zi - &eps_s),
            s.solve_residual_tol,
        )?;
        return Ok(SurfaceGreen {
            g,
            steps: 0,
            remaining_ratio: 0.0,
        });
    }
    let mut ratio = 1.0;
    for step in 1..=s.max_steps {
        let gb = checked_inverse("decimation bulk", &(&zi - &eps), s.solve_residual_tol)?;
        let a_g = &alpha * &gb;
        let b_g = &beta * &gb;
        let a_g_b = &a_g * &beta;
        let b_g_a = &b_g * &alpha;
        eps_s = &eps_s + &a_g_b;
        eps = &eps + &a_g_b + &b_g_a;
        alpha = &a_g * &alpha;
        beta = &b_g * &beta;
        ratio = frobenius(&alpha).max(frobenius(&beta)) / scale;
        if !ratio.is_finite() {
            return Err(GreensError::NonFinite {
                what: "decimation hoppings",
            });
        }
        if ratio < s.tol {
            let g = checked_inverse("surface green", &(&zi - &eps_s), s.solve_residual_tol)?;
            return Ok(SurfaceGreen {
                g,
                steps: step,
                remaining_ratio: ratio,
            });
        }
    }
    Err(GreensError::DecimationNotConverged {
        steps: s.max_steps,
        remaining_ratio: ratio,
        tolerance: s.tol,
    })
}

/// Relative residual of the surface Dyson equation
/// `g = (z - h00 - t_out g t_out^H)^-1`, measured as
/// ||(z - h00 - t_out g t_out^H) g - I||_F / sqrt(n).
pub fn surface_dyson_residual(z: C64, h00: &Mat<C64>, t_out: &Mat<C64>, g: &Mat<C64>) -> f64 {
    let n = h00.nrows();
    let zi = Mat::from_fn(n, n, |i, j| if i == j { z } else { C64::new(0.0, 0.0) });
    let a = &zi - h00 - t_out * g * adjoint(t_out);
    let r = &a * g - Mat::<C64>::identity(n, n);
    frobenius(&r) / (n.max(1) as f64).sqrt()
}

/// Maximum Frobenius-scaled norm of the bottom companion blocks
/// `(-t_out^-1 t_out^H, t_out^-1 (z - h00))` accepted by [`surface_green_modes`]
/// before invoking the dense 2n x 2n eigensolver. Above this scale the unbalanced
/// companion eigenproblem loses accuracy below `dyson_tol` and can stall QR
/// iteration on ill-conditioned multi-layer hoppings.
pub const MAX_MODES_COMPANION_SCALE: f64 = 1e6;

/// Maximum initial surface Dyson residual eligible for local Newton-Stein
/// polish. Larger residuals indicate catastrophic loss of accuracy (such as
/// band-centre cancellation) and must fail closed rather than attempting local
/// refinement.
pub const DYSON_POLISH_TRIGGER_RES: f64 = 1e-4;

const MAX_POLISH_NEWTON_STEPS: usize = 3;
const MAX_POLISH_SMITH_STEPS: usize = 48;
const POLISH_SMITH_TOL: f64 = 1e-13;
const POLISH_SMITH_OVERFLOW: f64 = 1e12;
const POLISH_MAX_STEP_RATIO: f64 = 1e-2;
const POLISH_RETARDED_SPEC_TOL: f64 = 1e-10;

/// Solve `X - A X B = rhs` by Smith doubling (`X <- X + A_k X B_k`,
/// `A_k <- A_k^2`, `B_k <- B_k^2`), failing closed on overflow or
/// non-convergence within [`MAX_POLISH_SMITH_STEPS`].
fn smith_doubling_stein(a: &Mat<C64>, b: &Mat<C64>, rhs: &Mat<C64>) -> Option<Mat<C64>> {
    let mut x = rhs.clone();
    let mut ak = a.clone();
    let mut bk = b.clone();
    for _ in 0..MAX_POLISH_SMITH_STEPS {
        x = &x + &ak * &x * &bk;
        ak = &ak * &ak;
        bk = &bk * &bk;
        let prod = frobenius(&ak) * frobenius(&bk);
        if !is_finite(&x) || !prod.is_finite() || prod > POLISH_SMITH_OVERFLOW {
            return None;
        }
        if prod <= POLISH_SMITH_TOL {
            return Some(x);
        }
    }
    None
}

/// Bounded Newton-Stein polish for a near-converged retarded surface Green
/// function `g_init` whose Dyson residual lies in
/// `(target_res, DYSON_POLISH_TRIGGER_RES]` (where
/// `target_res = (dyson_tol * 1e-4).min(1e-12)`), eliminating step
/// discontinuities across `dyson_tol` while keeping the fail-closed gate
/// strictly at `<= dyson_tol`.
///
/// Solves the linearized Dyson fixed-point equation `X - A X B = Phi(g) - g`
/// (`Phi(g) = (z - h00 - t_out g t_out^H)^-1`, `A = Phi * t_out`,
/// `B = t_out^H * Phi`) via Smith doubling. If unshifted Smith doubling cannot
/// contract (e.g. a small error pushed a mode of `Phi * t_out` slightly outside
/// the unit circle), retries the linear Jacobian with a small scale-invariant
/// imaginary shift `+i * eta_jac` while keeping the right-hand side `Phi(z; g) - g`
/// at the exact target energy `z`.
///
/// Returns `Some(g_polished)` only if at least one step strictly reduces the
/// Dyson residual while staying finite and within the local basin
/// (`||X||_F <= 1e-2 * ||g||_F.max(1.0)`), the polished matrix is strictly
/// retarded (`Im Tr g <= 0` and
/// `min_eig(i(g - g^H)) >= -1e-10 * ||g||_F`), and the final unshifted Dyson
/// residual satisfies `<= dyson_tol`.
pub fn polish_surface_green_newton_stein(
    z: C64,
    h00: &Mat<C64>,
    t_out: &Mat<C64>,
    g_init: &Mat<C64>,
    solve_residual_tol: f64,
    dyson_tol: f64,
) -> Option<Mat<C64>> {
    let n = h00.nrows();
    if n == 0 || !z.re.is_finite() || !(z.im.is_finite() && z.im > 0.0) {
        return None;
    }
    let mut res = surface_dyson_residual(z, h00, t_out, g_init);
    let target_res = (dyson_tol * 1e-4).min(1e-12);
    if !res.is_finite() || res <= target_res || res > DYSON_POLISH_TRIGGER_RES {
        return None;
    }
    let zi = Mat::from_fn(n, n, |i, j| if i == j { z } else { C64::new(0.0, 0.0) });
    let t_adj = adjoint(t_out);
    let energy_scale = (frobenius(t_out) / (n as f64).sqrt()).max(f64::MIN_POSITIVE);

    let mut g_cur = g_init.clone();
    let mut improved = false;
    for _ in 0..MAX_POLISH_NEWTON_STEPS {
        let sigma = t_out * &g_cur * &t_adj;
        let a_exact = &zi - h00 - &sigma;
        let Ok(phi) = checked_inverse("surface polish Phi", &a_exact, solve_residual_tol) else {
            if improved && res <= dyson_tol {
                break;
            }
            return None;
        };
        let delta = &phi - &g_cur;
        if !is_finite(&delta) {
            if improved && res <= dyson_tol {
                break;
            }
            return None;
        }

        let a0 = &phi * t_out;
        let b0 = &t_adj * &phi;
        let step_opt = smith_doubling_stein(&a0, &b0, &delta).or_else(|| {
            let eta_jac = (100.0 * res * energy_scale).max(z.im);
            let a_jac = Mat::from_fn(n, n, |i, j| {
                let base = a_exact[(i, j)];
                if i == j {
                    base + C64::new(0.0, eta_jac)
                } else {
                    base
                }
            });
            let phi_jac =
                checked_inverse("surface polish Jacobian", &a_jac, solve_residual_tol).ok()?;
            let a1 = &phi_jac * t_out;
            let b1 = &t_adj * &phi_jac;
            smith_doubling_stein(&a1, &b1, &delta)
        });
        let Some(x) = step_opt else {
            if improved && res <= dyson_tol {
                break;
            }
            return None;
        };

        let g_norm = frobenius(&g_cur);
        if !g_norm.is_finite() || frobenius(&x) > POLISH_MAX_STEP_RATIO * g_norm.max(1.0) {
            if improved && res <= dyson_tol {
                break;
            }
            return None;
        }
        let g_next = &g_cur + &x;
        if !is_finite(&g_next) {
            if improved && res <= dyson_tol {
                break;
            }
            return None;
        }
        let next_res = surface_dyson_residual(z, h00, t_out, &g_next);
        if !next_res.is_finite() || next_res >= res {
            if improved && res <= dyson_tol {
                break;
            }
            return None;
        }
        g_cur = g_next;
        res = next_res;
        improved = true;
        if res <= target_res {
            break;
        }
    }

    if !improved || !res.is_finite() || res > dyson_tol {
        return None;
    }
    if trace(&g_cur).im > 0.0 {
        return None;
    }
    let spec = spectral(&g_cur);
    let min_ev = min_hermitian_eigenvalue(&spec).ok()?;
    if !min_ev.is_finite() || min_ev < -POLISH_RETARDED_SPEC_TOL * frobenius(&g_cur) {
        return None;
    }
    Some(g_cur)
}

/// Retarded surface Green function from the Bloch modes of the lead.
///
/// Same chain and conventions as [`surface_green`]. Requires an invertible
/// `t_out`. The 2n x 2n companion matrix of
/// `t_out l^2 u = (z - h00) l u - t_out^H u` is diagonalised; with eta > 0 the
/// n modes with |l| < 1 decay away from the surface (retarded choice). With
/// U = [u_1..u_n] and F = U diag(l) U^-1 (psi_{m+1} = F psi_m), the surface
/// Green function is g = (z - h00 - t_out F)^-1. The result is accepted only if
/// the companion blocks are well-scaled (`<= MAX_MODES_COMPANION_SCALE`),
/// exactly n modes satisfy |l| < 1, and the surface Dyson residual is below
/// `dyson_tol`.
pub fn surface_green_modes(
    z: C64,
    h00: &Mat<C64>,
    t_out: &Mat<C64>,
    solve_residual_tol: f64,
    dyson_tol: f64,
) -> Result<SurfaceGreen, GreensError> {
    let n = h00.nrows();
    check_shape("lead on-site block", h00, n, n)?;
    check_shape("lead hopping block", t_out, n, n)?;
    let tinv = checked_inverse("lead hopping inverse", t_out, solve_residual_tol)?;
    let zi = Mat::from_fn(n, n, |i, j| if i == j { z } else { C64::new(0.0, 0.0) });
    let b_left = -(&tinv * adjoint(t_out));
    let b_right = &tinv * (&zi - h00);
    let inv_sqrt_n = 1.0 / (n.max(1) as f64).sqrt();
    let companion_scale = (frobenius(&b_left) * inv_sqrt_n).max(frobenius(&b_right) * inv_sqrt_n);
    if !companion_scale.is_finite() || companion_scale > MAX_MODES_COMPANION_SCALE {
        return Err(GreensError::SolveFailed {
            what: "lead mode companion conditioning",
            residual: companion_scale,
            tolerance: MAX_MODES_COMPANION_SCALE,
        });
    }
    let m = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => C64::new(0.0, 0.0),
        (true, false) => {
            if j - n == i {
                C64::new(1.0, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        }
        (false, true) => b_left[(i - n, j)],
        (false, false) => b_right[(i - n, j - n)],
    });
    let evd = m.eigen().map_err(|_| GreensError::SolveFailed {
        what: "lead mode eigenproblem",
        residual: f64::NAN,
        tolerance: 0.0,
    })?;
    let lam = evd.S().column_vector();
    let vecs = evd.U();
    let mut idx: Vec<usize> = (0..2 * n).collect();
    idx.sort_by(|&a, &b| {
        lam[a]
            .norm()
            .partial_cmp(&lam[b].norm())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let decaying = idx.iter().filter(|&&k| lam[k].norm() < 1.0).count();
    if decaying != n {
        return Err(GreensError::SolveFailed {
            what: "lead mode split (|lambda| < 1 count != n)",
            residual: decaying as f64,
            tolerance: n as f64,
        });
    }
    let u = Mat::from_fn(n, n, |i, j| vecs[(i, idx[j])]);
    let uinv = checked_inverse("lead mode matrix", &u, solve_residual_tol)?;
    let lmat = Mat::from_fn(n, n, |i, j| {
        if i == j {
            lam[idx[j]]
        } else {
            C64::new(0.0, 0.0)
        }
    });
    let f = &u * &lmat * &uinv;
    let g = checked_inverse(
        "surface green (modes)",
        &(&zi - h00 - t_out * &f),
        solve_residual_tol,
    )?;
    let res = surface_dyson_residual(z, h00, t_out, &g);
    if res.is_nan() || res > dyson_tol {
        return Err(GreensError::SolveFailed {
            what: "surface Dyson residual (modes)",
            residual: res,
            tolerance: dyson_tol,
        });
    }
    let ratio = lam[idx[n - 1]].norm();
    Ok(SurfaceGreen {
        g,
        steps: 0,
        remaining_ratio: ratio,
    })
}
