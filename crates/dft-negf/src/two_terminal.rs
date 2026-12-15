//! Two-terminal coherent transmission (Caroli formula) for a fixed
//! tight-binding Hamiltonian. Conventions: docs/research/negf-phase1-design.md.

use crate::greens::{
    self, DecimationSettings, GreensError, RetardedEnergy, adjoint, broadening, check_hermitian,
    check_shape, min_hermitian_eigenvalue, resolvent, spectral, surface_green, trace,
};
use faer::Mat;
use num_complex::Complex64 as C64;

/// One semi-infinite periodic lead.
#[derive(Clone, Debug)]
pub struct Lead {
    /// On-site block of every lead cell (Hermitian).
    pub h00: Mat<C64>,
    /// `<n|H|n+1>` between consecutive lead cells, cell index increasing to the right.
    pub h01: Mat<C64>,
}

/// Device with two leads. Left cells are ..., -2, -1; right cells are 1, 2, ....
#[derive(Clone, Debug)]
pub struct TwoTerminalSystem {
    pub device: Mat<C64>,
    pub left: Lead,
    /// `<-1|H|D>`, shape n_L x N_D.
    pub v_left_device: Mat<C64>,
    pub right: Lead,
    /// `<D|H|1>`, shape N_D x n_R.
    pub v_device_right: Mat<C64>,
    /// Energy unit label carried to the output (the solver is unit-agnostic).
    pub energy_unit: String,
}

/// Solver settings. Defaults are frozen in the design note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverSettings {
    pub eta: f64,
    pub decimation: DecimationSettings,
    pub hermiticity_tol: f64,
    /// Surface Green function method.
    pub surface_method: SurfaceMethod,
    /// Gate on the surface Dyson residual.
    pub dyson_tol: f64,
}

/// Surface Green function method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceMethod {
    /// Decimation (with local Newton-Stein Dyson polish) first; falls back to
    /// Bloch modes on any numerical decimation failure (both must satisfy the
    /// same `dyson_tol` gate).
    Auto,
    Modes,
    Decimation,
}

impl Default for SolverSettings {
    fn default() -> Self {
        Self {
            eta: 1e-9,
            decimation: DecimationSettings {
                tol: 1e-13,
                max_steps: 200,
                solve_residual_tol: 1e-9,
            },
            hermiticity_tol: 1e-12,
            surface_method: SurfaceMethod::Auto,
            dyson_tol: 1e-8,
        }
    }
}

/// Result at one energy, with the internal checks that accompany it.
#[derive(Clone, Debug)]
pub struct TransmissionPoint {
    pub energy: f64,
    /// Tr[Gamma_L G Gamma_R G^H].
    pub transmission: f64,
    /// Tr[Gamma_R G Gamma_L G^H] (must equal `transmission`).
    pub transmission_reverse: f64,
    /// Imaginary part of the Caroli trace (must vanish).
    pub transmission_imag: f64,
    /// Certified open-channel counts (diagnostic); `None` when unresolved.
    pub open_channels_left: Option<usize>,
    pub open_channels_right: Option<usize>,
    /// Why a channel count is `None`, if it is.
    pub channel_note: Option<String>,
    /// |Tr[Gamma_L A] - Tr[Gamma_L G (Gamma_L+Gamma_R) G^H]| / max(|Tr[Gamma_L A]|, 1e-30).
    pub ward_relative_error: f64,
    pub min_eig_gamma_left: f64,
    pub min_eig_gamma_right: f64,
    pub im_trace_surface_left: f64,
    pub im_trace_surface_right: f64,
    pub decimation_steps_left: usize,
    pub decimation_steps_right: usize,
}

/// Validate shapes, finiteness and Hermiticity of all blocks.
pub fn validate(sys: &TwoTerminalSystem, s: &SolverSettings) -> Result<(), GreensError> {
    let nd = sys.device.nrows();
    let nl = sys.left.h00.nrows();
    let nr = sys.right.h00.nrows();
    check_shape("device Hamiltonian", &sys.device, nd, nd)?;
    check_shape("left on-site block", &sys.left.h00, nl, nl)?;
    check_shape("left hopping block", &sys.left.h01, nl, nl)?;
    check_shape("right on-site block", &sys.right.h00, nr, nr)?;
    check_shape("right hopping block", &sys.right.h01, nr, nr)?;
    check_shape("left-device coupling", &sys.v_left_device, nl, nd)?;
    check_shape("device-right coupling", &sys.v_device_right, nd, nr)?;
    check_hermitian("device Hamiltonian", &sys.device, s.hermiticity_tol)?;
    check_hermitian("left on-site block", &sys.left.h00, s.hermiticity_tol)?;
    check_hermitian("right on-site block", &sys.right.h00, s.hermiticity_tol)?;
    RetardedEnergy::new(0.0, s.eta)?;
    Ok(())
}

/// Velocity noise floor, relative to the Frobenius norm of the lead hopping.
pub const CHANNEL_VELOCITY_FLOOR: f64 = 1e-10;
/// Pencil roots within this distance of the unit circle are candidates.
pub const CHANNEL_CANDIDATE: f64 = 1e-4;
/// After refinement on the unit circle, a root whose scaled residual
/// sigma_min(Q(e^{i theta}) W) is at or below max(this value, 100 eps cond(M))
/// is propagating (M = stacked terms; weak directions inherit the rounding of
/// strong ones) ...
pub const CHANNEL_ON_CIRCLE: f64 = 1e-10;
/// ... and at or above max(this value, 1e3 times the propagating threshold)
/// evanescent; in between, the count is unresolved.
pub const CHANNEL_OFF_CIRCLE: f64 = 1e-7;
/// Refined unit-circle roots closer than this (in angle) form one cluster. The
/// residual of a double root is quadratic, so roots of a band edge, of two
/// distinct modes very near an edge, and of an evanescent pair hugging the circle
/// cannot be told apart below about sqrt(`CHANNEL_ON_CIRCLE`); such clusters are
/// certified only when they are an exact degeneracy (null-space dimension equal to
/// the number of roots), otherwise unresolved.
pub const CHANNEL_CLUSTER_ANGLE: f64 = 1e-4;
/// Largest accepted scaled backward error sigma_min(Q(l) W) / (1 + |l|^2) of a
/// pencil eigenvalue with 1e-2 <= |l| <= 1e2.
pub const CHANNEL_BACKWARD_ERROR: f64 = 1e-8;
/// Scaled singular-value threshold of the mode null space at a Bloch factor.
pub const CHANNEL_NULL_TOL: f64 = 1e-8;

/// Scaled singular values (ascending, with their column index) and right
/// singular vectors of Q(l) W.
type ScaledSvd = (Vec<(f64, usize)>, Mat<C64>);

fn unresolved(what: &'static str, residual: f64, tolerance: f64) -> GreensError {
    GreensError::SolveFailed {
        what,
        residual,
        tolerance,
    }
}

/// Certified number of right-moving propagating Bloch states of a lead at real
/// energy `e`, or a typed error when the count cannot be certified in double
/// precision. It never returns a count it has not certified; the solver treats
/// the count as a diagnostic (`TransmissionPoint::open_channels_*` is `None`
/// when unresolved). Design note amendment 7. Steps:
/// 1. Eigenvalues of the pencil of `h01 l^2 u - (e - h00) l u + h01^H u = 0`
///    (generalized problem, no inverse of `h01`, eigenvectors not used).
/// 2. Candidates within `CHANNEL_CANDIDATE` of the unit circle. Each is refined
///    on the circle by minimising f(theta) = sigma_min(Q(e^{i theta}) W) in a
///    window that excludes the other candidates, with Q(l) = h01 l^2 - (e - h00) l +
///    h01^H and W scaling every direction by the stacked terms [h01; e - h00; h01^H]
///    (thin SVD; weak bands keep their relative precision). f <= `CHANNEL_ON_CIRCLE`
///    (raised by the metric condition): on the circle; f >= `CHANNEL_OFF_CIRCLE`:
///    evanescent; else unresolved.
/// 3. Refined on-circle roots within `CHANNEL_CLUSTER_ANGLE` form one cluster of m roots.
/// 4. Only isolated roots (clusters of one, with a one-dimensional null space of
///    the scaled Q, `CHANNEL_NULL_TOL`) are certified: an evanescent root of a
///    Hermitian lead has its partner 1/conj(l) beside it near the circle, so a
///    singleton cannot be an evanescent pair; clusters (band edges, degeneracies,
///    near-circle evanescent pairs) are unresolved. Each certified mode counts by
///    the sign of its velocity `V = i (l w^H h01 w - conj(l) w^H h01^H w)`; a velocity
///    at the noise floor is unresolved.
/// 5. Right- and left-moving counts must agree.
pub fn open_channels(lead: &Lead, e: f64) -> Result<usize, GreensError> {
    let n = lead.h00.nrows();
    check_shape("lead on-site block", &lead.h00, n, n)?;
    check_shape("lead hopping block", &lead.h01, n, n)?;
    if n == 0 {
        return Err(GreensError::Shape {
            what: "lead on-site block",
            expected: (1, 1),
            found: (0, 0),
        });
    }
    if !e.is_finite() {
        return Err(GreensError::NonFinite { what: "energy" });
    }
    // Only Delta = E I - H00 and H01 enter the pencil. Form Delta in the input
    // units first (normalising E and H00 separately can round away their
    // difference, review of PR #223), then divide Delta and H01 by their largest
    // norm: the count is invariant under a common energy offset and a positive
    // rescaling of the energy unit.
    let delta = Mat::from_fn(n, n, |r, c| {
        (if r == c {
            C64::new(e, 0.0)
        } else {
            C64::new(0.0, 0.0)
        }) - lead.h00[(r, c)]
    });
    if delta
        .col_iter()
        .any(|col| col.iter().any(|z| !(z.re.is_finite() && z.im.is_finite())))
    {
        return Err(GreensError::NonFinite {
            what: "E - H00 (overflow)",
        });
    }
    let unit = greens::frobenius(&lead.h01).max(greens::frobenius(&delta));
    if !(unit > 0.0 && unit.is_finite()) {
        return Err(unresolved(
            "open-channel count unresolved (zero or non-finite pencil coefficients)",
            unit,
            0.0,
        ));
    }
    // Scaled lead with E' = 0 and H00' = -Delta / unit, so that E' - H00' = Delta / unit exactly.
    let h00s = Mat::from_fn(n, n, |r, c| -delta[(r, c)] / unit);
    let t = &Mat::from_fn(n, n, |r, c| lead.h01[(r, c)] / unit);
    let e = 0.0;
    let lead = &Lead {
        h00: h00s,
        h01: t.clone(),
    };
    let td = adjoint(t);
    let zero = C64::new(0.0, 0.0);
    let one = C64::new(1.0, 0.0);
    let scale = greens::frobenius(t).max(f64::MIN_POSITIVE);
    let ediff = Mat::from_fn(n, n, |r, c| {
        (if r == c { C64::new(e, 0.0) } else { zero }) - lead.h00[(r, c)]
    });
    let mstack = Mat::from_fn(3 * n, n, |r, c| match r / n {
        0 => t[(r, c)],
        1 => ediff[(r - n, c)],
        _ => td[(r - 2 * n, c)],
    });
    let msvd = mstack
        .thin_svd()
        .map_err(|_| unresolved("mode metric SVD", f64::NAN, 0.0))?;
    let ms: Vec<f64> = (0..n).map(|r| msvd.S().column_vector()[r].re).collect();
    let mmax = ms
        .iter()
        .cloned()
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    if ms.iter().any(|&x| x <= 1e-14 * mmax) {
        return Err(unresolved(
            "open-channel count unresolved (lead direction with no hopping and no energy offset)",
            ms.iter().cloned().fold(f64::INFINITY, f64::min) / mmax,
            1e-14,
        ));
    }
    let mv = msvd.V();
    let w0 = Mat::from_fn(n, n, |r, c| mv[(r, c)] / ms[c]);
    // Rounding floor of the scaled residual: a weak direction (small metric
    // singular value) inherits the rounding of the strong ones, amplified by the
    // metric condition number.
    let mmin = ms.iter().cloned().fold(f64::INFINITY, f64::min);
    let floor_res = 100.0 * f64::EPSILON * (mmax / mmin);
    let on_circle = CHANNEL_ON_CIRCLE.max(floor_res);
    let off_circle = CHANNEL_OFF_CIRCLE.max(1e3 * on_circle);
    let tw0 = t * &w0;
    let ew0 = &ediff * &w0;
    let tdw0 = &td * &w0;
    let qw_of = |l: C64| {
        let l2 = l * l;
        Mat::from_fn(n, n, |r, c| {
            tw0[(r, c)] * l2 - ew0[(r, c)] * l + tdw0[(r, c)]
        })
    };
    let sigma_min = |l: C64| -> Result<f64, GreensError> {
        let qw = qw_of(l);
        let sv = qw
            .singular_values()
            .map_err(|_| unresolved("mode null-space SVD", f64::NAN, 0.0))?;
        let mut min_s = f64::INFINITY;
        for s in sv {
            if !s.is_finite() {
                return Err(unresolved("mode null-space SVD", f64::NAN, 0.0));
            }
            if s < min_s {
                min_s = s;
            }
        }
        Ok(min_s)
    };
    let scaled = |l: C64| -> Result<ScaledSvd, GreensError> {
        let qw = qw_of(l);
        let svd = qw
            .svd()
            .map_err(|_| unresolved("mode null-space SVD", f64::NAN, 0.0))?;
        let mut s: Vec<(f64, usize)> = (0..n).map(|r| (svd.S().column_vector()[r].re, r)).collect();
        s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok((s, svd.V().to_owned()))
    };
    let fmin = |theta: f64| -> Result<f64, GreensError> { sigma_min(C64::from_polar(1.0, theta)) };
    // 1. Pencil eigenvalues.
    let a = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => zero,
        (true, false) => {
            if j - n == i {
                one
            } else {
                zero
            }
        }
        (false, true) => -td[(i - n, j)],
        (false, false) => ediff[(i - n, j - n)],
    });
    let b = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => {
            if i == j {
                one
            } else {
                zero
            }
        }
        (false, false) => t[(i - n, j - n)],
        _ => zero,
    });
    let ge = a
        .generalized_eigen(&b)
        .map_err(|_| unresolved("lead mode generalized eigenproblem", f64::NAN, 0.0))?;
    let (sa, sb) = (ge.S_a().column_vector(), ge.S_b().column_vector());
    let mut cand: Vec<C64> = Vec::new();
    for k in 0..2 * n {
        if !(sa[k].re.is_finite()
            && sa[k].im.is_finite()
            && sb[k].re.is_finite()
            && sb[k].im.is_finite())
        {
            return Err(unresolved(
                "lead pencil eigenvalue not finite",
                f64::NAN,
                0.0,
            ));
        }
        if sa[k].norm() == 0.0 && sb[k].norm() == 0.0 {
            return Err(unresolved("singular lead pencil", 0.0, 0.0));
        }
        if sb[k].norm() <= 1e-14 * sa[k].norm() {
            continue; // infinite eigenvalue (singular h01)
        }
        let l = sa[k] / sb[k];
        // A root missed because of an inaccurate eigenvalue would turn into a wrong
        // certified count: every eigenvalue in 1e-2 <= |l| <= 1e2 must satisfy its
        // own equation to a small scaled backward error.
        let r = l.norm();
        if (1e-2..=1e2).contains(&r) {
            let be = sigma_min(l)? / (1.0 + r * r);
            if be > CHANNEL_BACKWARD_ERROR {
                return Err(unresolved(
                    "open-channel count unresolved (inaccurate pencil eigenvalue)",
                    be,
                    CHANNEL_BACKWARD_ERROR,
                ));
            }
        }
        if (r - 1.0).abs() < CHANNEL_CANDIDATE {
            cand.push(l);
        }
    }
    // 2. Refine each candidate on the unit circle (golden section on its window).
    let mut on_roots: Vec<f64> = Vec::new();
    for (i, &l) in cand.iter().enumerate() {
        let theta0 = l.arg();
        let nearest = cand
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, x)| (x / x.norm() - l / l.norm()).norm())
            .filter(|&d| d > 0.0)
            .fold(f64::INFINITY, f64::min);
        let w = (10.0 * (l.norm() - 1.0).abs())
            .max(1e-7)
            .min(0.5 * nearest)
            .min(1e-6);
        let (mut lo, mut hi) = (theta0 - w, theta0 + w);
        let g = 0.5 * (5f64.sqrt() - 1.0);
        let (mut x1, mut x2) = (hi - g * (hi - lo), lo + g * (hi - lo));
        let (mut f1, mut f2) = (fmin(x1)?, fmin(x2)?);
        let angle_tol = 4.0 * f64::EPSILON * (1.0 + theta0.abs());
        for _ in 0..80 {
            if hi - lo <= angle_tol {
                break;
            }
            if f1 <= f2 {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - g * (hi - lo);
                f1 = fmin(x1)?;
            } else {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + g * (hi - lo);
                f2 = fmin(x2)?;
            }
        }
        let (theta, f) = if f1 <= f2 { (x1, f1) } else { (x2, f2) };
        let f0 = fmin(theta0)?;
        let (theta, f) = if f0 < f { (theta0, f0) } else { (theta, f) };
        if f <= on_circle {
            on_roots.push(theta);
        } else if f < off_circle {
            return Err(unresolved(
                "open-channel count unresolved (root neither certified propagating nor evanescent)",
                f,
                off_circle,
            ));
        }
    }
    // 3. Group refined angles.
    let ang = |a: f64, b: f64| {
        let d = (a - b).rem_euclid(std::f64::consts::TAU);
        d.min(std::f64::consts::TAU - d)
    };
    let mut groups: Vec<(f64, usize)> = Vec::new();
    for &th in &on_roots {
        match groups
            .iter_mut()
            .find(|g| ang(g.0, th) < CHANNEL_CLUSTER_ANGLE)
        {
            Some(g) => g.1 += 1,
            None => groups.push((th, 1)),
        }
    }
    let (mut right, mut left) = (0usize, 0usize);
    for &(theta, m) in &groups {
        let l = C64::from_polar(1.0, theta);
        // 4. Null space and velocities.
        let (sv, vv) = scaled(l)?;
        let null: Vec<usize> = sv
            .iter()
            .filter(|x| x.0 <= CHANNEL_NULL_TOL)
            .map(|x| x.1)
            .collect();
        let g = null.len();
        // Only an isolated root is certified. For a Hermitian lead an evanescent
        // root l comes with its partner 1/conj(l); near the unit circle the two
        // refine to the same angle and form a cluster, as do band-edge pairs and
        // exact or near degeneracies. None of these can be certified in floating
        // point (an avoided crossing with a gap below the rounding level looks
        // like an exact degeneracy), so every cluster with m >= 2 is unresolved.
        if m != 1 || g != 1 {
            return Err(unresolved(
                "open-channel count unresolved (degenerate or near-coincident roots: band edge, degeneracy or near-circle evanescent pair)",
                g as f64,
                m as f64,
            ));
        }
        let raw = Mat::from_fn(n, g, |r, c| {
            (0..n).map(|p| w0[(r, p)] * vv[(p, null[c])]).sum::<C64>()
        });
        let rsvd = raw
            .thin_svd()
            .map_err(|_| unresolved("mode basis SVD", f64::NAN, 0.0))?;
        let rs: Vec<f64> = (0..g).map(|r| rsvd.S().column_vector()[r].re).collect();
        let rmax = rs
            .iter()
            .cloned()
            .fold(0.0f64, f64::max)
            .max(f64::MIN_POSITIVE);
        if rs.iter().any(|&x| x <= 1e-13 * rmax) {
            return Err(unresolved(
                "open-channel count unresolved (mode basis is rank deficient)",
                rs.iter().cloned().fold(f64::INFINITY, f64::min) / rmax,
                1e-13,
            ));
        }
        let w = rsvd.U().to_owned();
        let wh = adjoint(&w);
        let x = &wh * t * &w;
        let y = &wh * &td * &w;
        let vh = Mat::from_fn(g, g, |r, c| {
            let vrc = C64::new(0.0, 1.0) * (l * x[(r, c)] - l.conj() * y[(r, c)]);
            let vcr = C64::new(0.0, 1.0) * (l * x[(c, r)] - l.conj() * y[(c, r)]);
            (vrc + vcr.conj()) * 0.5
        });
        let vel: Vec<f64> = vh
            .self_adjoint_eigen(faer::Side::Lower)
            .map_err(|_| unresolved("mode velocity eigenproblem", f64::NAN, 0.0))?
            .S()
            .column_vector()
            .iter()
            .map(|z| z.re)
            .collect();
        let floor = CHANNEL_VELOCITY_FLOOR * scale;
        for v in vel {
            if v > floor {
                right += 1;
            } else if v < -floor {
                left += 1;
            } else {
                return Err(unresolved(
                    "open-channel count unresolved (zero velocity of a propagating mode)",
                    v,
                    floor,
                ));
            }
        }
    }
    if right != left {
        return Err(unresolved(
            "open-channel count unresolved (right- and left-moving modes differ)",
            right as f64 - left as f64,
            0.0,
        ));
    }
    Ok(right)
}

/// Surface Green function used by the solver: under [`SurfaceMethod::Auto`],
/// runs decimation (with bounded local Newton-Stein Dyson polish) first and
/// falls back to Bloch modes only if decimation fails numerically
/// (`SolveFailed` or `DecimationNotConverged`, e.g. band-centre cancellation on
/// a well-conditioned lead); if both fail, the original decimation error is
/// returned. Both paths enforce the exact same `dyson_tol` surface Dyson
/// residual gate and fail closed on invalid inputs or failure.
pub fn lead_surface_green(
    z: C64,
    h00: &Mat<C64>,
    t_out: &Mat<C64>,
    s: &SolverSettings,
) -> Result<greens::SurfaceGreen, GreensError> {
    match s.surface_method {
        SurfaceMethod::Decimation => decimation_checked(z, h00, t_out, s),
        SurfaceMethod::Modes => {
            greens::surface_green_modes(z, h00, t_out, s.decimation.solve_residual_tol, s.dyson_tol)
        }
        SurfaceMethod::Auto => match decimation_checked(z, h00, t_out, s) {
            Ok(g) => Ok(g),
            Err(
                dec_err @ (GreensError::SolveFailed { .. }
                | GreensError::DecimationNotConverged { .. }),
            ) => match greens::surface_green_modes(
                z,
                h00,
                t_out,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            ) {
                Ok(g) => Ok(g),
                Err(_) => Err(dec_err),
            },
            Err(e) => Err(e),
        },
    }
}

fn decimation_checked(
    z: C64,
    h00: &Mat<C64>,
    t_out: &Mat<C64>,
    s: &SolverSettings,
) -> Result<greens::SurfaceGreen, GreensError> {
    let mut g = surface_green(z, h00, t_out, s.decimation)?;
    let mut res = greens::surface_dyson_residual(z, h00, t_out, &g.g);
    let target_res = (s.dyson_tol * 1e-4).min(1e-12);
    if res.is_finite()
        && res > target_res
        && res <= greens::DYSON_POLISH_TRIGGER_RES
        && let Some(polished) = greens::polish_surface_green_newton_stein(
            z,
            h00,
            t_out,
            &g.g,
            s.decimation.solve_residual_tol,
            s.dyson_tol,
        )
    {
        g.g = polished;
        res = greens::surface_dyson_residual(z, h00, t_out, &g.g);
    }
    if res.is_nan() || res > s.dyson_tol {
        return Err(GreensError::SolveFailed {
            what: "surface Dyson residual (decimation)",
            residual: res,
            tolerance: s.dyson_tol,
        });
    }
    Ok(g)
}

fn real_trace(a: &Mat<C64>) -> C64 {
    trace(a)
}

fn transmission_at_core(
    sys: &TwoTerminalSystem,
    energy: f64,
    s: &SolverSettings,
    compute_channels: bool,
) -> Result<TransmissionPoint, GreensError> {
    validate(sys, s)?;
    let ze = RetardedEnergy::new(energy, s.eta)?;
    let z = ze.z();
    // Left lead: surface cell -1 couples outward to -2 by <-1|H|-2> = H_L01^H.
    let gl = lead_surface_green(z, &sys.left.h00, &adjoint(&sys.left.h01), s)?;
    // Right lead: surface cell 1 couples outward to 2 by <1|H|2> = H_R01.
    let gr = lead_surface_green(z, &sys.right.h00, &sys.right.h01, s)?;
    let sigma_l = &adjoint(&sys.v_left_device) * &gl.g * &sys.v_left_device;
    let sigma_r = &sys.v_device_right * &gr.g * &adjoint(&sys.v_device_right);
    let gamma_l = broadening(&sigma_l);
    let gamma_r = broadening(&sigma_r);
    let sigma = &sigma_l + &sigma_r;
    let g = resolvent(z, &sys.device, &sigma, s.decimation.solve_residual_tol)?;
    let ga = adjoint(&g);
    let t_lr = real_trace(&(&gamma_l * &g * &gamma_r * &ga));
    let t_rl = real_trace(&(&gamma_r * &g * &gamma_l * &ga));
    let a = spectral(&g);
    let lhs = real_trace(&(&gamma_l * &a)).re;
    let rhs = real_trace(&(&gamma_l * &g * &(&gamma_l + &gamma_r) * &ga)).re;
    let ward = (lhs - rhs).abs() / lhs.abs().max(1e-30);
    let (chl, chr) = if compute_channels {
        let chl = open_channels(&sys.left, energy);
        let chr = if sys.left.h00 == sys.right.h00 && sys.left.h01 == sys.right.h01 {
            chl.clone()
        } else {
            open_channels(&sys.right, energy)
        };
        (Some(chl), Some(chr))
    } else {
        (None, None)
    };
    let out = TransmissionPoint {
        energy,
        transmission: t_lr.re,
        transmission_reverse: t_rl.re,
        transmission_imag: t_lr.im,
        open_channels_left: chl.as_ref().and_then(|r| r.as_ref().ok().copied()),
        open_channels_right: chr.as_ref().and_then(|r| r.as_ref().ok().copied()),
        channel_note: match (&chl, &chr) {
            (Some(Err(x)), _) | (_, Some(Err(x))) => Some(x.to_string()),
            _ => None,
        },
        ward_relative_error: ward,
        min_eig_gamma_left: min_hermitian_eigenvalue(&gamma_l)?,
        min_eig_gamma_right: min_hermitian_eigenvalue(&gamma_r)?,
        im_trace_surface_left: trace(&gl.g).im,
        im_trace_surface_right: trace(&gr.g).im,
        decimation_steps_left: gl.steps,
        decimation_steps_right: gr.steps,
    };
    if !(out.transmission.is_finite()
        && out.transmission_reverse.is_finite()
        && out.ward_relative_error.is_finite())
    {
        return Err(GreensError::NonFinite {
            what: "transmission",
        });
    }
    Ok(out)
}

/// Transmission and checks at one energy.
pub fn transmission_at(
    sys: &TwoTerminalSystem,
    energy: f64,
    s: &SolverSettings,
) -> Result<TransmissionPoint, GreensError> {
    transmission_at_core(sys, energy, s, true)
}

/// Transmission on an energy grid; the first failing energy aborts the run.
pub fn transmission(
    sys: &TwoTerminalSystem,
    energies: &[f64],
    s: &SolverSettings,
) -> Result<Vec<TransmissionPoint>, GreensError> {
    validate(sys, s)?;
    if energies.is_empty() {
        return Err(GreensError::Shape {
            what: "energy grid",
            expected: (1, 1),
            found: (0, 0),
        });
    }
    energies
        .iter()
        .map(|&e| transmission_at_core(sys, e, s, true))
        .collect()
}

/// Caroli transmission at one energy without computing the generalized-QZ
/// `open_channels` diagnostic (used by `landauer_iv` adaptive quadrature,
/// which integrates `T(E)` and does not consume `open_channels_*`).
pub(crate) fn transmission_at_without_open_channels(
    sys: &TwoTerminalSystem,
    energy: f64,
    s: &SolverSettings,
) -> Result<TransmissionPoint, GreensError> {
    transmission_at_core(sys, energy, s, false)
}

/// Caroli transmission on an energy grid without computing the generalized-QZ
/// `open_channels` diagnostic (used by `principal_layer::bulk_transmission`,
/// which populates open-channel diagnostics from the unfolded Hermitian Bloch
/// dispersion `Folded1DChain::open_channels_bloch`).
pub(crate) fn transmission_without_open_channels(
    sys: &TwoTerminalSystem,
    energies: &[f64],
    s: &SolverSettings,
) -> Result<Vec<TransmissionPoint>, GreensError> {
    validate(sys, s)?;
    if energies.is_empty() {
        return Err(GreensError::Shape {
            what: "energy grid",
            expected: (1, 1),
            found: (0, 0),
        });
    }
    energies
        .iter()
        .map(|&e| transmission_at_core(sys, e, s, false))
        .collect()
}

/// Uniform nearest-neighbour chain helpers used by tests and examples.
pub mod fixtures {
    use super::*;

    pub fn scalar(x: C64) -> Mat<C64> {
        Mat::from_fn(1, 1, |_, _| x)
    }

    /// Matched chain, on-site 0 and hopping -t everywhere, device of `n` sites
    /// with on-site energies `onsite`.
    pub fn chain_with_device(t: f64, onsite: &[f64]) -> TwoTerminalSystem {
        let n = onsite.len();
        let hop = C64::new(-t, 0.0);
        let device = Mat::from_fn(n, n, |i, j| {
            if i == j {
                C64::new(onsite[i], 0.0)
            } else if i + 1 == j || j + 1 == i {
                hop
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let lead = Lead {
            h00: scalar(C64::new(0.0, 0.0)),
            h01: scalar(hop),
        };
        let v_ld = Mat::from_fn(1, n, |_, j| if j == 0 { hop } else { C64::new(0.0, 0.0) });
        let v_dr = Mat::from_fn(
            n,
            1,
            |i, _| if i + 1 == n { hop } else { C64::new(0.0, 0.0) },
        );
        TwoTerminalSystem {
            device,
            left: lead.clone(),
            v_left_device: v_ld,
            right: lead,
            v_device_right: v_dr,
            energy_unit: "t".into(),
        }
    }
}

// Re-export for callers that only need the error type.
pub use greens::GreensError as Error;

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an `n_PL = 4` principal-layer block-Toeplitz lead for a 1D chain
    /// with 1st- through 4th-neighbor real hoppings `[t1, t2, t3, t4]`.
    /// When `|t4| << |t1|`, the lower-triangular `H01` is severely ill-conditioned
    /// (`cond(H01) ~ |t1 / t4^4|`), mimicking real-DFT Wannier tails.
    fn toeplitz_npl4_lead(t: [f64; 4]) -> (Mat<C64>, Mat<C64>) {
        let h00 = Mat::from_fn(4, 4, |i, j| {
            let d = i.abs_diff(j);
            if d == 0 {
                C64::new(0.0, 0.0)
            } else {
                C64::new(t[d - 1], 0.0)
            }
        });
        let h01 = Mat::from_fn(4, 4, |i, j| {
            let dist = 4 + j - i;
            if (1..=4).contains(&dist) {
                C64::new(t[dist - 1], 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        (h00, h01)
    }

    #[test]
    fn auto_falls_back_to_decimation_for_ill_conditioned_npl4_h01_and_fails_closed() {
        let s = SolverSettings::default();
        assert_eq!(s.surface_method, SurfaceMethod::Auto);
        assert_eq!(s.dyson_tol, 1e-8);
        let z = RetardedEnergy::new(-1.1, s.eta).unwrap().z();

        // 1. Ill-conditioned n_PL = 4 block-Toeplitz H01 (cond ~ 1e9 and ~ 1e11):
        //    modes fail closed, while Auto falls back to decimation at the exact
        //    same dyson_tol = 1e-8 and matches SurfaceMethod::Decimation.
        for &t4 in &[-3e-4, -1e-4] {
            let (h00, h01) = toeplitz_npl4_lead([-1.0, -0.15, -0.02, t4]);
            let modes_err = greens::surface_green_modes(
                z,
                &h00,
                &h01,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            )
            .unwrap_err();
            assert!(
                matches!(modes_err, GreensError::SolveFailed { .. }),
                "expected SolveFailed from modes for t4={t4}, got {modes_err:?}"
            );

            let auto_g = lead_surface_green(z, &h00, &h01, &s).unwrap();
            let res = greens::surface_dyson_residual(z, &h00, &h01, &auto_g.g);
            assert!(
                res <= s.dyson_tol,
                "Auto Dyson residual {res:.3e} > {:.3e} for t4={t4}",
                s.dyson_tol
            );
            assert!(trace(&auto_g.g).im <= 0.0, "surface Green must be retarded");
            assert!(
                auto_g.steps > 0,
                "Auto should have fallen back to decimation"
            );

            let dec_g = lead_surface_green(
                z,
                &h00,
                &h01,
                &SolverSettings {
                    surface_method: SurfaceMethod::Decimation,
                    ..s
                },
            )
            .unwrap();
            assert!(greens::frobenius(&(&auto_g.g - &dec_g.g)) <= 1e-12);
        }

        // 2. Diagonal ill-conditioned t_out: `checked_inverse("lead hopping inverse")`
        //    has ~0 residual, so modes fail downstream (NOT on "lead hopping inverse");
        //    Auto must still fall back to decimation and meet dyson_tol = 1e-8.
        let h00_diag = Mat::from_fn(2, 2, |i, j| {
            if i == j {
                C64::new(0.0, 0.0)
            } else {
                C64::new(0.5, 0.0)
            }
        });
        let t_out_diag = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => C64::new(-1.0, 0.0),
            (1, 1) => C64::new(-1e-200, 0.0),
            _ => C64::new(0.0, 0.0),
        });
        let modes_diag_err = greens::surface_green_modes(
            z,
            &h00_diag,
            &t_out_diag,
            s.decimation.solve_residual_tol,
            s.dyson_tol,
        )
        .unwrap_err();
        assert!(
            matches!(
                modes_diag_err,
                GreensError::SolveFailed { what, .. } if what != "lead hopping inverse"
            ),
            "expected downstream mode failure, got {modes_diag_err:?}"
        );
        let auto_diag = lead_surface_green(z, &h00_diag, &t_out_diag, &s).unwrap();
        assert!(
            auto_diag.steps > 0,
            "Auto should have fallen back to decimation"
        );
        assert!(
            greens::surface_dyson_residual(z, &h00_diag, &t_out_diag, &auto_diag.g) <= s.dyson_tol
        );

        // 3. Fail-closed checks under Auto: invalid inputs and decimation failure
        //    must never be silently accepted.
        let (h00, h01) = toeplitz_npl4_lead([-1.0, -0.15, -0.02, -1e-4]);
        let mut h00_nan = h00.clone();
        h00_nan[(0, 0)] = C64::new(f64::NAN, 0.0);
        assert!(matches!(
            lead_surface_green(z, &h00_nan, &h01, &s),
            Err(GreensError::NonFinite { .. })
        ));
        let bad_shape = Mat::<C64>::zeros(4, 3);
        assert!(matches!(
            lead_surface_green(z, &h00, &bad_shape, &s),
            Err(GreensError::Shape { .. })
        ));
        let starved = SolverSettings {
            decimation: DecimationSettings {
                max_steps: 1,
                ..s.decimation
            },
            ..s
        };
        assert!(matches!(
            lead_surface_green(z, &h00, &h01, &starved),
            Err(GreensError::DecimationNotConverged { .. })
        ));
        // Unsatisfiable Dyson gate at band center E = 0, eta = 1e-9 where modes
        // fail (singular t_out) and decimation also fails dyson_tol = 1e-8.
        let z0 = RetardedEnergy::new(0.0, s.eta).unwrap().z();
        let h00_zero = Mat::<C64>::zeros(2, 2);
        let t_out_singular = Mat::from_fn(2, 2, |i, j| {
            if i == 0 && j == 0 {
                C64::new(-1.0, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        assert!(matches!(
            lead_surface_green(z0, &h00_zero, &t_out_singular, &s),
            Err(GreensError::SolveFailed {
                what: "surface Dyson residual (decimation)",
                ..
            })
        ));
    }

    #[test]
    fn modes_rejects_large_ill_conditioned_block_toeplitz_fast_and_auto_succeeds() {
        // 64x64 (n_PL = 4, 16 orbitals/cell) decaying block-Toeplitz lead with
        // invertible but severely ill-conditioned H01 (cond ~ 1e12), mimicking
        // real DFT Wannier principal layers (Al/Si). Modes must reject via the
        // companion-scale guard before entering faer::Mat::eigen(), and Auto
        // must succeed quickly via decimation at the exact dyson_tol = 1e-8.
        let n_pl = 4usize;
        let n_orb = 16usize;
        let n = n_pl * n_orb;
        let hop = [-0.25_f64, -0.04, -0.005, -2e-4];
        let cell_block = |d: usize, o1: usize, o2: usize| -> f64 {
            if d == 0 {
                if o1 == o2 {
                    -0.30 + 0.04 * (o1 as f64)
                } else if o1.abs_diff(o2) == 1 {
                    -0.08
                } else {
                    0.0
                }
            } else if d <= n_pl {
                let t = hop[d - 1];
                if o1 == o2 {
                    t
                } else if o1.abs_diff(o2) == 1 {
                    0.15 * t
                } else {
                    0.0
                }
            } else {
                0.0
            }
        };
        let h00 = Mat::from_fn(n, n, |i, j| {
            let (c1, o1) = (i / n_orb, i % n_orb);
            let (c2, o2) = (j / n_orb, j % n_orb);
            C64::new(cell_block(c1.abs_diff(c2), o1, o2), 0.0)
        });
        let h01 = Mat::from_fn(n, n, |i, j| {
            let (c1, o1) = (i / n_orb, i % n_orb);
            let (c2, o2) = (j / n_orb, j % n_orb);
            let dist = n_pl + c2 - c1;
            let val = if (1..=n_pl).contains(&dist) {
                cell_block(dist, o1, o2)
            } else {
                0.0
            };
            C64::new(val, 0.0)
        });

        let s = SolverSettings::default();
        let z = RetardedEnergy::new(-0.15, s.eta).unwrap().z();

        let t0 = std::time::Instant::now();
        let modes_err = greens::surface_green_modes(
            z,
            &h00,
            &h01,
            s.decimation.solve_residual_tol,
            s.dyson_tol,
        )
        .unwrap_err();
        let modes_elapsed = t0.elapsed();
        assert!(
            matches!(
                modes_err,
                GreensError::SolveFailed {
                    what: "lead mode companion conditioning",
                    residual,
                    tolerance,
                } if residual > tolerance
            ),
            "expected fast companion conditioning rejection, got {modes_err:?}"
        );
        assert!(
            modes_elapsed < std::time::Duration::from_secs(10),
            "modes guard took unexpectedly long: {modes_elapsed:?}"
        );

        let t1 = std::time::Instant::now();
        let auto_g = lead_surface_green(z, &h00, &h01, &s).unwrap();
        let auto_elapsed = t1.elapsed();
        assert!(
            auto_elapsed < std::time::Duration::from_secs(10),
            "Auto decimation took unexpectedly long: {auto_elapsed:?}"
        );
        assert!(auto_g.steps > 0);
        let res = greens::surface_dyson_residual(z, &h00, &h01, &auto_g.g);
        assert!(
            res <= s.dyson_tol,
            "Auto Dyson residual {res:.3e} > {:.3e}",
            s.dyson_tol
        );
        assert!(trace(&auto_g.g).im <= 0.0);
        let min_spec = min_hermitian_eigenvalue(&spectral(&auto_g.g)).unwrap();
        assert!(
            min_spec >= -1e-10 * greens::frobenius(&auto_g.g),
            "non-retarded spectral eigenvalue {min_spec:.3e}"
        );
    }

    #[test]
    fn decimation_polish_recovers_near_converged_and_keeps_band_center_fail_closed() {
        let s = SolverSettings::default();
        let dec = SolverSettings {
            surface_method: SurfaceMethod::Decimation,
            ..s
        };
        let h00_1 = fixtures::scalar(C64::new(0.0, 0.0));
        let h01_1 = fixtures::scalar(C64::new(-1.0, 0.0));
        let exact_chain_g = |z: C64| -> C64 {
            let root = (z * z - C64::new(4.0, 0.0)).sqrt();
            let g1 = (z - root) * 0.5;
            if g1.im <= 0.0 { g1 } else { (z + root) * 0.5 }
        };

        // 1. Smooth mid-band energies where accidental near-zero intermediate
        //    (z - eps_0) leaves raw Sancho-Rubio with 1e-8 < raw_res < 1e-4
        //    (including E = 2e-5 where unstabilized Phi * t has |lambda| > 1):
        //    Newton-Stein polish recovers <= dyson_tol = 1e-8 and matches exact g.
        for &e in &[2.0e-6_f64, 5.0e-6, 2.0e-5] {
            let z = RetardedEnergy::new(e, s.eta).unwrap().z();
            let raw = surface_green(z, &h00_1, &h01_1, s.decimation).unwrap();
            let raw_res = greens::surface_dyson_residual(z, &h00_1, &h01_1, &raw.g);
            assert!(
                raw_res > s.dyson_tol && raw_res <= greens::DYSON_POLISH_TRIGGER_RES,
                "expected raw decimation residual in (1e-8, 1e-4] at E={e:.1e}, got {raw_res:.3e}"
            );

            let pol = lead_surface_green(z, &h00_1, &h01_1, &dec).unwrap();
            let pol_res = greens::surface_dyson_residual(z, &h00_1, &h01_1, &pol.g);
            assert!(
                pol_res <= s.dyson_tol,
                "polished residual {pol_res:.3e} > {:.3e} at E={e:.1e}",
                s.dyson_tol
            );
            let g_ex = exact_chain_g(z);
            assert!(
                (pol.g[(0, 0)] - g_ex).norm() <= 1e-10,
                "polished g error {:.3e} at E={e:.1e}",
                (pol.g[(0, 0)] - g_ex).norm()
            );
            assert!(trace(&pol.g).im <= 0.0);
            let min_spec = min_hermitian_eigenvalue(&spectral(&pol.g)).unwrap();
            assert!(min_spec >= -1e-10 * greens::frobenius(&pol.g));
        }

        // 2. Coupled 5x5 block-diagonal lead combining the E = 5e-6 scalar mode
        //    with an ill-conditioned 4x4 n_PL = 4 Toeplitz block: Modes fails
        //    companion conditioning AND raw decimation exceeds dyson_tol = 1e-8,
        //    so SurfaceMethod::Auto relies strictly on decimation + Newton-Stein.
        let (h00_4, h01_4) = toeplitz_npl4_lead([-1.0, -0.15, -0.02, -1e-4]);
        let h00_5 = Mat::from_fn(5, 5, |i, j| {
            if i > 0 && j > 0 {
                h00_4[(i - 1, j - 1)]
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let h01_5 = Mat::from_fn(5, 5, |i, j| {
            if i == 0 && j == 0 {
                C64::new(-1.0, 0.0)
            } else if i > 0 && j > 0 {
                h01_4[(i - 1, j - 1)]
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let z5 = RetardedEnergy::new(5.0e-6, s.eta).unwrap().z();
        assert!(matches!(
            greens::surface_green_modes(
                z5,
                &h00_5,
                &h01_5,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            ),
            Err(GreensError::SolveFailed {
                what: "lead mode companion conditioning",
                ..
            })
        ));
        let raw5 = surface_green(z5, &h00_5, &h01_5, s.decimation).unwrap();
        let raw5_res = greens::surface_dyson_residual(z5, &h00_5, &h01_5, &raw5.g);
        assert!(
            raw5_res > s.dyson_tol && raw5_res <= greens::DYSON_POLISH_TRIGGER_RES,
            "expected 5x5 raw residual in (1e-8, 1e-4], got {raw5_res:.3e}"
        );
        let auto5 = lead_surface_green(z5, &h00_5, &h01_5, &s).unwrap();
        let auto5_res = greens::surface_dyson_residual(z5, &h00_5, &h01_5, &auto5.g);
        assert!(
            auto5_res <= s.dyson_tol,
            "5x5 Auto polished residual {auto5_res:.3e} > {:.3e}",
            s.dyson_tol
        );
        assert!(trace(&auto5.g).im <= 0.0);
        let min_spec5 = min_hermitian_eigenvalue(&spectral(&auto5.g)).unwrap();
        assert!(min_spec5 >= -1e-10 * greens::frobenius(&auto5.g));
        assert!((auto5.g[(0, 0)] - exact_chain_g(z5)).norm() <= 1e-10);

        // 3. Catastrophic band-centre cancellation (E = 0, raw_res ~ 0.994 > 1e-4)
        //    must NOT be rescued by polish and must remain fail-closed.
        let z0 = RetardedEnergy::new(0.0, s.eta).unwrap().z();
        let raw0 = surface_green(z0, &h00_1, &h01_1, s.decimation).unwrap();
        assert!(
            greens::surface_dyson_residual(z0, &h00_1, &h01_1, &raw0.g)
                > greens::DYSON_POLISH_TRIGGER_RES
        );
        assert!(
            greens::polish_surface_green_newton_stein(
                z0,
                &h00_1,
                &h01_1,
                &raw0.g,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            )
            .is_none()
        );
        assert!(matches!(
            lead_surface_green(z0, &h00_1, &h01_1, &dec),
            Err(GreensError::SolveFailed {
                what: "surface Dyson residual (decimation)",
                ..
            })
        ));
    }

    #[test]
    fn decimation_polish_refines_already_accepted_residual_interval_without_relaxing_gate() {
        let s = SolverSettings::default();
        let dec = SolverSettings {
            surface_method: SurfaceMethod::Decimation,
            ..s
        };
        let target_res = (s.dyson_tol * 1e-4).min(1e-12);
        let h00_1 = fixtures::scalar(C64::new(0.0, 0.0));
        let h01_1 = fixtures::scalar(C64::new(-1.0, 0.0));
        let exact_chain_g = |z: C64| -> C64 {
            let root = (z * z - C64::new(4.0, 0.0)).sqrt();
            let g1 = (z - root) * 0.5;
            if g1.im <= 0.0 { g1 } else { (z + root) * 0.5 }
        };

        // 1. One-entry retarded chain energies where raw Sancho-Rubio decimation
        //    already satisfies raw_res <= dyson_tol (= 1e-8) but exceeds
        //    target_res = min(dyson_tol * 1e-4, 1e-12) = 1e-12: Newton-Stein
        //    polish strictly reduces the Dyson residual to <= target_res while
        //    preserving retardedness and improving accuracy against exact g.
        for &e in &[1.0e-4_f64, 5.0e-4, 2.0e-3] {
            let z = RetardedEnergy::new(e, s.eta).unwrap().z();
            let raw = surface_green(z, &h00_1, &h01_1, s.decimation).unwrap();
            let raw_res = greens::surface_dyson_residual(z, &h00_1, &h01_1, &raw.g);
            assert!(
                raw_res > target_res && raw_res <= s.dyson_tol,
                "expected raw decimation residual in ({target_res:.1e}, {:.1e}] at E={e:.1e}, got {raw_res:.3e}",
                s.dyson_tol
            );

            let pol_direct = greens::polish_surface_green_newton_stein(
                z,
                &h00_1,
                &h01_1,
                &raw.g,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            )
            .expect("polish should refine already-accepted residual in (target_res, dyson_tol]");
            let pol_direct_res = greens::surface_dyson_residual(z, &h00_1, &h01_1, &pol_direct);
            assert!(
                pol_direct_res <= target_res && pol_direct_res < raw_res,
                "direct polish did not strictly refine residual to <= {target_res:.1e} at E={e:.1e}: raw={raw_res:.3e} pol={pol_direct_res:.3e}"
            );

            let pol_checked = lead_surface_green(z, &h00_1, &h01_1, &dec).unwrap();
            let pol_checked_res = greens::surface_dyson_residual(z, &h00_1, &h01_1, &pol_checked.g);
            assert!(
                pol_checked_res <= target_res && pol_checked_res < raw_res,
                "decimation_checked did not refine accepted residual at E={e:.1e}: raw={raw_res:.3e} pol={pol_checked_res:.3e}"
            );
            let g_ex = exact_chain_g(z);
            assert!(
                (pol_checked.g[(0, 0)] - g_ex).norm() <= 1e-12,
                "polished g error {:.3e} at E={e:.1e}",
                (pol_checked.g[(0, 0)] - g_ex).norm()
            );
            assert!(trace(&pol_checked.g).im <= 0.0);
        }

        // 2. When raw residual is already <= target_res, polish is a clean no-op (None).
        let z_tight = RetardedEnergy::new(0.5, s.eta).unwrap().z();
        let raw_tight = surface_green(z_tight, &h00_1, &h01_1, s.decimation).unwrap();
        let raw_tight_res = greens::surface_dyson_residual(z_tight, &h00_1, &h01_1, &raw_tight.g);
        assert!(
            raw_tight_res <= target_res,
            "expected raw residual <= {target_res:.1e} at E=0.5, got {raw_tight_res:.3e}"
        );
        assert!(
            greens::polish_surface_green_newton_stein(
                z_tight,
                &h00_1,
                &h01_1,
                &raw_tight.g,
                s.decimation.solve_residual_tol,
                s.dyson_tol,
            )
            .is_none()
        );
    }
}
