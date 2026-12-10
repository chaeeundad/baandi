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
    /// Bloch modes if the outward hopping is invertible, else decimation.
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
    pub open_channels_left: usize,
    pub open_channels_right: usize,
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
/// Velocities above it are counted by their sign; at or below it a mode is
/// closed only if its degenerate group is numerically defective (band-edge
/// Jordan pair), otherwise the count is a typed error.
pub const CHANNEL_VELOCITY_FLOOR: f64 = 1e-10;
/// Singular-value threshold, relative to |Q(l)|, for the mode null space of
/// a Bloch factor l (Q(l) = h01 l^2 - (e - h00) l + h01^H).
pub const CHANNEL_NULL_TOL: f64 = 1e-6;
/// Required ratio between the first excluded and the last kept null singular
/// value when more directions than modes fall below `CHANNEL_NULL_TOL`.
pub const CHANNEL_NULL_GAP: f64 = 1e3;

/// Number of right-moving propagating Bloch states of a lead at real energy `e`.
///
/// Independent of the Green functions. Solves the lead's quadratic eigenproblem
/// `h01 l^2 u - (e - h00) l u + h01^H u = 0` as the generalized problem
/// A v = l B v with v = [u; l u] (no inverse of `h01` needed), keeps the modes
/// with |l| = 1 within 1e-6, groups numerically degenerate l, and diagonalises the
/// velocity form `V = i (l U^H h01 U - conj(l) U^H h01^H U)` on each group in an
/// orthonormalised basis, so that coincident crossings with opposite slopes are
/// counted separately. For each group the mode subspace is the null space of
/// Q(l) (`CHANNEL_NULL_TOL`); its dimension g and the algebraic multiplicity m
/// give the number of band-edge Jordan pairs, m - g, which must equal the number
/// of zero-velocity directions in the null space (else a typed error). Every
/// other direction is counted by the sign of its velocity, however small above
/// `CHANNEL_VELOCITY_FLOOR` times |h01|, so an edge pair cannot mask an open mode
/// of the same Bloch factor. Also an error if right- and left-moving counts differ.
pub fn open_channels(lead: &Lead, e: f64) -> Result<usize, GreensError> {
    let n = lead.h00.nrows();
    let t = &lead.h01;
    let td = adjoint(t);
    let zero = C64::new(0.0, 0.0);
    let one = C64::new(1.0, 0.0);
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
        (false, false) => (if i == j { C64::new(e, 0.0) } else { zero }) - lead.h00[(i - n, j - n)],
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
        .map_err(|_| GreensError::SolveFailed {
            what: "lead mode generalized eigenproblem",
            residual: f64::NAN,
            tolerance: 0.0,
        })?;
    let (sa, sb) = (ge.S_a().column_vector(), ge.S_b().column_vector());
    let scale = greens::frobenius(t).max(f64::MIN_POSITIVE);
    let mut prop: Vec<(C64, usize)> = Vec::new();
    for k in 0..2 * n {
        if sb[k].norm() <= 1e-14 * sa[k].norm().max(1.0) {
            continue; // infinite eigenvalue (singular h01)
        }
        let l = sa[k] / sb[k];
        if (l.norm() - 1.0).abs() < 1e-6 {
            prop.push((l, k));
        }
    }
    let (mut right, mut left) = (0usize, 0usize);
    let mut used = vec![false; prop.len()];
    for i in 0..prop.len() {
        if used[i] {
            continue;
        }
        let group: Vec<usize> = (i..prop.len())
            .filter(|&j| !used[j] && (prop[j].0 - prop[i].0).norm() < CHANNEL_NULL_TOL)
            .collect();
        for &j in &group {
            used[j] = true;
        }
        // Bloch factor of the group, put on the unit circle.
        let l0 = group.iter().map(|&j| prop[j].0).sum::<C64>() / group.len() as f64;
        let l = l0 / l0.norm();
        let m = group.len(); // algebraic multiplicity
        // Mode subspace = null space of Q(l) = h01 l^2 - (e - h00) l + h01^H,
        // from Q^H Q (eigenvectors of the pencil are not used: they can be
        // non-finite when h01 is nearly singular).
        let q = Mat::from_fn(n, n, |r, c| {
            t[(r, c)] * l * l
                - (if r == c { C64::new(e, 0.0) } else { zero } - lead.h00[(r, c)]) * l
                + td[(r, c)]
        });
        // Scale-aware null space: minimise |Q w|^2 / |M w|^2 with M stacking the
        // three terms of Q (h01 l^2, (e - h00) l, h01^H), so a weak band is judged
        // against its own magnitude, not against the strongest band of the lead.
        let ediff = Mat::from_fn(n, n, |r, c| {
            (if r == c { C64::new(e, 0.0) } else { zero }) - lead.h00[(r, c)]
        });
        // Singular value decompositions (not normal equations), so a weak band
        // keeps its relative precision instead of being squared below rounding.
        let mstack = Mat::from_fn(3 * n, n, |r, c| match r / n {
            0 => t[(r, c)],
            1 => ediff[(r - n, c)],
            _ => td[(r - 2 * n, c)],
        });
        let msvd = mstack.thin_svd().map_err(|_| GreensError::SolveFailed {
            what: "mode metric SVD",
            residual: f64::NAN,
            tolerance: 0.0,
        })?;
        let (ms, mv) = (msvd.S().column_vector(), msvd.V());
        let ms: Vec<f64> = (0..n).map(|r| ms[r].re).collect();
        let mmax = (0..n)
            .map(|r| ms[r])
            .fold(0.0f64, f64::max)
            .max(f64::MIN_POSITIVE);
        if (0..n).any(|r| ms[r] <= 1e-14 * mmax) {
            return Err(GreensError::SolveFailed {
                what: "open-channel count unresolved (lead orbital with zero hopping at its on-site energy)",
                residual: f64::NAN,
                tolerance: 0.0,
            });
        }
        // W0 = V diag(1/s): every column has unit size under the metric M.
        let w0 = Mat::from_fn(n, n, |r, c| mv[(r, c)] / ms[c]);
        let qw = &q * &w0;
        let qsvd = qw.svd().map_err(|_| GreensError::SolveFailed {
            what: "mode null-space SVD",
            residual: f64::NAN,
            tolerance: 0.0,
        })?;
        let (qs, qv) = (qsvd.S().column_vector(), qsvd.V());
        let qs: Vec<f64> = (0..n).map(|r| qs[r].re).collect();
        let mut null: Vec<usize> = (0..n).filter(|&r| qs[r] <= CHANNEL_NULL_TOL).collect();
        null.sort_by(|&a, &b| {
            qs[a]
                .partial_cmp(&qs[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        // A band edge near this Bloch factor is quadratic in the distance, so its
        // direction can fall below the tolerance although its modes belong to a
        // neighbouring group. Keep the m smallest only if they are separated from
        // the rest by a clear gap; otherwise the count is unresolved.
        if null.len() > m {
            let (inside, outside) = (qs[null[m - 1]], qs[null[m]]);
            if outside < CHANNEL_NULL_GAP * inside.max(f64::MIN_POSITIVE) {
                return Err(GreensError::SolveFailed {
                    what: "open-channel count unresolved (no gap between mode and near-mode directions)",
                    residual: outside / inside.max(f64::MIN_POSITIVE),
                    tolerance: CHANNEL_NULL_GAP,
                });
            }
            null.truncate(m);
        }
        let g = null.len(); // geometric multiplicity
        if g == 0 || g > m {
            return Err(GreensError::SolveFailed {
                what: "open-channel count unresolved (mode null space inconsistent with multiplicity)",
                residual: g as f64,
                tolerance: m as f64,
            });
        }
        // Each band-edge Jordan pair lowers the geometric multiplicity by one and
        // contributes one zero-velocity direction to the null space.
        let pairs = m - g;
        let raw = Mat::from_fn(n, g, |r, c| {
            (0..n).map(|p| w0[(r, p)] * qv[(p, null[c])]).sum::<C64>()
        });
        // Orthonormal basis of the null directions from a thin SVD (an overlap
        // matrix would be ill-conditioned when weak and strong bands mix).
        let rsvd = raw.thin_svd().map_err(|_| GreensError::SolveFailed {
            what: "mode basis SVD",
            residual: f64::NAN,
            tolerance: 0.0,
        })?;
        let rs: Vec<f64> = (0..g).map(|r| rsvd.S().column_vector()[r].re).collect();
        let rmax = rs
            .iter()
            .cloned()
            .fold(0.0f64, f64::max)
            .max(f64::MIN_POSITIVE);
        if rs.iter().any(|&x| x <= 1e-13 * rmax) {
            return Err(GreensError::SolveFailed {
                what: "open-channel count unresolved (mode basis is rank deficient)",
                residual: rs.iter().cloned().fold(f64::INFINITY, f64::min) / rmax,
                tolerance: 1e-13,
            });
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
            .map_err(|_| GreensError::SolveFailed {
                what: "mode velocity eigenproblem",
                residual: f64::NAN,
                tolerance: 0.0,
            })?
            .S()
            .column_vector()
            .iter()
            .map(|z| z.re)
            .collect();
        let floor = CHANNEL_VELOCITY_FLOOR * scale;
        let zero_v = vel.iter().filter(|v| v.abs() <= floor).count();
        if zero_v != pairs {
            return Err(GreensError::SolveFailed {
                what: "open-channel count unresolved (zero-velocity directions do not match band-edge pairs)",
                residual: zero_v as f64,
                tolerance: pairs as f64,
            });
        }
        for v in vel {
            if v > floor {
                right += 1;
            } else if v < -floor {
                left += 1;
            }
        }
    }
    if right != left {
        return Err(GreensError::SolveFailed {
            what: "open-channel count (right- and left-moving modes differ)",
            residual: right as f64 - left as f64,
            tolerance: 0.0,
        });
    }
    Ok(right)
}

/// Surface Green function used by the solver: Bloch modes when the outward
/// hopping is invertible, otherwise decimation; both must pass the surface
/// Dyson residual gate.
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
        SurfaceMethod::Auto => match greens::surface_green_modes(
            z,
            h00,
            t_out,
            s.decimation.solve_residual_tol,
            s.dyson_tol,
        ) {
            Ok(g) => Ok(g),
            Err(GreensError::SolveFailed {
                what: "lead hopping inverse",
                ..
            }) => decimation_checked(z, h00, t_out, s),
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
    let g = surface_green(z, h00, t_out, s.decimation)?;
    let res = greens::surface_dyson_residual(z, h00, t_out, &g.g);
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

/// Transmission and checks at one energy.
pub fn transmission_at(
    sys: &TwoTerminalSystem,
    energy: f64,
    s: &SolverSettings,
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
    let out = TransmissionPoint {
        energy,
        transmission: t_lr.re,
        transmission_reverse: t_rl.re,
        transmission_imag: t_lr.im,
        open_channels_left: open_channels(&sys.left, energy)?,
        open_channels_right: open_channels(&sys.right, energy)?,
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
        .map(|&e| transmission_at(sys, e, s))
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
