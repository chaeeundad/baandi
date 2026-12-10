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
/// Velocity threshold, relative to |h01|, inside a numerically defective
/// (band-edge) group; the Jordan splitting is of order sqrt(machine epsilon).
pub const CHANNEL_EDGE_VELOCITY: f64 = 1e-6;

/// Number of right-moving propagating Bloch states of a lead at real energy `e`.
///
/// Independent of the Green functions. Solves the lead's quadratic eigenproblem
/// `h01 l^2 u - (e - h00) l u + h01^H u = 0` as the generalized problem
/// A v = l B v with v = [u; l u] (no inverse of `h01` needed), keeps the modes
/// with |l| = 1 within 1e-6, groups numerically degenerate l, and diagonalises the
/// velocity form `V = i (l U^H h01 U - conj(l) U^H h01^H U)` on each group in an
/// orthonormalised basis, so that coincident crossings with opposite slopes are
/// counted separately. A velocity above `CHANNEL_VELOCITY_FLOOR` times |h01|
/// is counted by its sign, however narrow the band. A velocity at the floor
/// counts as closed only when its group is numerically defective (the Jordan
/// pair of an exact band edge); otherwise the count is a typed error, never a
/// silent undercount. Also an error if the numbers of right- and left-moving
/// modes differ (they must agree at a real energy).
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
    let (sa, sb, vecs) = (ge.S_a().column_vector(), ge.S_b().column_vector(), ge.U());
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
            .filter(|&j| !used[j] && (prop[j].0 - prop[i].0).norm() < 1e-7)
            .collect();
        for &j in &group {
            used[j] = true;
        }
        let l = prop[i].0;
        let m = group.len();
        let u = Mat::from_fn(n, m, |r, c| vecs[(r, prop[group[c]].1)]);
        // Orthonormal basis of span(U) from the eigen-decomposition of S = U^H U.
        let s = &adjoint(&u) * &u;
        let sh = Mat::from_fn(m, m, |r, c| (s[(r, c)] + s[(c, r)].conj()) * 0.5);
        let evd =
            sh.self_adjoint_eigen(faer::Side::Lower)
                .map_err(|_| GreensError::SolveFailed {
                    what: "mode overlap eigenproblem",
                    residual: f64::NAN,
                    tolerance: 0.0,
                })?;
        let (sv, q) = (evd.S().column_vector(), evd.U());
        let smax = (0..m).map(|r| sv[r].re).fold(0.0f64, f64::max);
        let keep: Vec<usize> = (0..m).filter(|&r| sv[r].re > 1e-10 * smax).collect();
        let w = Mat::from_fn(n, keep.len(), |r, c| {
            let kk = keep[c];
            let mut acc = zero;
            for p in 0..m {
                acc += u[(r, p)] * q[(p, kk)];
            }
            acc / sv[kk].re.sqrt()
        });
        let wh = adjoint(&w);
        let x = &wh * t * &w;
        let y = &wh * &td * &w;
        let v = Mat::from_fn(keep.len(), keep.len(), |r, c| {
            C64::new(0.0, 1.0) * (l * x[(r, c)] - l.conj() * y[(r, c)])
        });
        let k = keep.len();
        let vh = Mat::from_fn(k, k, |r, c| (v[(r, c)] + v[(c, r)].conj()) * 0.5);
        let vevd =
            vh.self_adjoint_eigen(faer::Side::Lower)
                .map_err(|_| GreensError::SolveFailed {
                    what: "mode velocity eigenproblem",
                    residual: f64::NAN,
                    tolerance: 0.0,
                })?;
        let vel = vevd.S().column_vector();
        // Closure needs evidence of a band edge: a numerically defective group
        // (a Jordan pair at an edge has nearly parallel eigenvectors, so the
        // orthonormalised group has lower rank than the number of modes).
        // A full-rank group with a velocity at the noise floor is unresolved.
        let defective = k < m;
        // In a defective group the surviving direction carries the splitting of
        // the Jordan pair, of order sqrt(machine epsilon) times |h01|; velocities
        // below CHANNEL_EDGE_VELOCITY there are the band-edge pair (closed).
        let floor = if defective {
            CHANNEL_EDGE_VELOCITY
        } else {
            CHANNEL_VELOCITY_FLOOR
        } * scale;
        for r in 0..k {
            let speed = vel[r].re;
            if speed.abs() > floor {
                if speed > 0.0 { right += 1 } else { left += 1 }
            } else if !defective {
                return Err(GreensError::SolveFailed {
                    what: "open-channel count unresolved (zero velocity without a band-edge pair)",
                    residual: speed,
                    tolerance: floor,
                });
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
