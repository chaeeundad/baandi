//! DFTU-2 explicit frozen-Miller strain derivatives of pure-PW NC Hubbard
//! projectors and energy (ADR 0033, ADR 0066, design 8.4).
//!
//! Under homogeneous strain `A(eps) = (I + eps) A` at fixed fractional atomic
//! coordinates and fixed integer Miller indices:
//!
//! ```text
//! q(eps)         = (I + eps)^{-T} q    =>  dq_gamma / d eps_{ab} = -delta_{gamma b} q_a
//! Omega(eps)     = det(I + eps) Omega  =>  d(Omega^{-1/2}) / d eps_{ab} = -(1/2) delta_{ab} Omega^{-1/2}
//! q(eps).tau(eps)= q.tau               =>  structure phase exp(-i q.tau) has zero strain derivative
//! ```
//!
//! Therefore each raw AO column
//! `g_{I,c,m}(q) = (-i)^l exp(-i q.tau_I) Omega^{-1/2} R_{l,c}(|q|) Y_{lm}(q)`
//! has exact nonsymmetric strain derivative
//!
//! ```text
//! dg / d eps_{ab} = -q_a (-i)^l exp(-i q.tau_I) Omega^{-1/2}
//!                     [ R'_{l,c}(|q|) (q_b / |q|) Y_{lm}(q) + R_{l,c}(|q|) dY_{lm}/dq_b ]
//!                   - (1/2) delta_{ab} g
//! ```
//!
//! for `|q| > 0`, and `-(1/2) delta_{ab} g` at `q = 0` (since `q(eps) = 0`
//! identically under any homogeneous strain).
//!
//! For `ortho-atomic` projectors, the full-AO overlap `O = Phi^H Phi` (including
//! non-U neighbor atoms) differentiates through [`super::forces::projector_derivative`],
//! and the tensile-positive Cauchy stress contribution is
//! `sigma^U_{ab} = +(1 / Omega) dE_U / d eps_{ab}` (Ha/Bohr^3).
use super::{
    AoChannel, HubbardError, MAX_L, Occupations, ProjectorKind, forces, invalid, numerical,
    projectors,
};
use crate::stress::{Tensor, bessel_prime, harmonic};
use dft_basis::PlaneWaveBasis;
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm};
use dft_upf::{
    Pseudopotential,
    radial::{RadialEvenRule, RadialMesh, projector_transform_with_rule},
};
use num_complex::Complex64 as C;
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn finite(a: &ComplexMatrix) -> Result<(), HubbardError> {
    a.validate_finite().map_err(numerical)
}

/// Exact `d/dq` of `projector_transform_with_rule(mesh, l, radial_times_r, q, rule)`:
/// `4 pi int r^2 u(r) j_l'(q r) dr`, using the same radial quadrature rule.
pub(crate) fn radial_transform_slope(
    mesh: &RadialMesh,
    l: usize,
    radial_times_r: &[f64],
    q: f64,
    rule: RadialEvenRule,
) -> Result<f64, HubbardError> {
    if l > MAX_L || !q.is_finite() || q < 0.0 || radial_times_r.len() != mesh.r().len() {
        return Err(invalid("AO radial slope arguments"));
    }
    let mut integrand = Vec::with_capacity(radial_times_r.len());
    for (&u, &r) in radial_times_r.iter().zip(mesh.r()) {
        let jp = bessel_prime(l, q * r).map_err(numerical)?;
        integrand.push(r * r * u * jp);
    }
    let integral = mesh
        .integrate_with_rule(&integrand, rule)
        .map_err(numerical)?;
    let slope = 4.0 * PI * integral;
    if !slope.is_finite() {
        return Err(numerical("nonfinite AO radial transform slope"));
    }
    Ok(slope)
}

/// Exact frozen-Miller nonsymmetric strain derivatives `d Phi / d eps_{ab}`
/// (`[a][b]` for `a, b in 0..3`) of the full raw AO matrix `Phi(k)` (`N_pw x N_ao`).
///
/// `channels` must match the full AO set passed to [`projectors::atomic_orbital_columns`],
/// including every non-U neighbor channel needed by Loewdin orthonormalization.
pub fn atomic_strain_derivatives(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    rule: RadialEvenRule,
) -> Result<[[ComplexMatrix; 3]; 3], HubbardError> {
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(invalid("volume"));
    }
    if channels.iter().any(|c| c.l > MAX_L) {
        return Err(HubbardError::Capability("AO channel with l > 3".into()));
    }
    let n_pw = basis.momenta().len();
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    let inv_sqrt_vol = 1.0 / volume_bohr3.sqrt();

    let mut radials: Vec<Vec<f64>> = Vec::with_capacity(channels.len());
    let mut radial_of = Vec::with_capacity(channels.len());
    let mut seen: Vec<(*const Pseudopotential, usize)> = Vec::new();
    for c in channels {
        let key = (c.potential as *const Pseudopotential, c.channel);
        if let Some(i) = seen.iter().position(|k| *k == key) {
            radial_of.push(i);
        } else {
            seen.push(key);
            radials.push(projectors::normalized_radial(c.potential, c.channel)?);
            radial_of.push(radials.len() - 1);
        }
    }

    let mut cache: BTreeMap<(usize, u64), (f64, f64)> = BTreeMap::new();
    let mut out = [
        [
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
        ],
        [
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
        ],
        [
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
            ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?,
        ],
    ];

    let mut col = 0;
    for (c, &ri) in channels.iter().zip(&radial_of) {
        let pos = c.position_cartesian_bohr;
        let il = C::new(0.0, -1.0).powu(c.l as u32);
        for m in -(c.l as isize)..=(c.l as isize) {
            for (ig, g) in basis.momenta().iter().enumerate() {
                let angle =
                    g.cartesian[0] * pos[0] + g.cartesian[1] * pos[1] + g.cartesian[2] * pos[2];
                let phase = C::from_polar(1.0, -angle);
                let pref = phase * il;
                let q2_bits = g.norm_squared.to_bits();
                let (r_val, r_slope) = if let Some(&pair) = cache.get(&(ri, q2_bits)) {
                    pair
                } else {
                    let q = g.norm_squared.sqrt();
                    let v = projector_transform_with_rule(
                        c.potential.mesh(),
                        c.l,
                        &radials[ri],
                        q,
                        rule,
                    )
                    .map_err(numerical)?
                        * inv_sqrt_vol;
                    let s = if g.norm_squared > 0.0 {
                        radial_transform_slope(c.potential.mesh(), c.l, &radials[ri], q, rule)?
                            * inv_sqrt_vol
                    } else {
                        0.0
                    };
                    cache.insert((ri, q2_bits), (v, s));
                    (v, s)
                };

                if g.norm_squared == 0.0 {
                    if c.l == 0 {
                        let val = pref * (r_val / (4.0 * PI).sqrt());
                        for (a, row) in out.iter_mut().enumerate() {
                            row[a][(ig, col)] = -0.5 * val;
                        }
                    }
                } else {
                    let q = g.norm_squared.sqrt();
                    let (y, dy) = harmonic(c.l, m, g.cartesian);
                    let val = pref * (r_val * y);
                    let mut grad = [C::default(); 3];
                    for (b, slot) in grad.iter_mut().enumerate() {
                        *slot = pref * (r_slope * y * (g.cartesian[b] / q) + r_val * dy[b]);
                    }
                    for (a, row) in out.iter_mut().enumerate() {
                        for (b, mat) in row.iter_mut().enumerate() {
                            let mut d = -g.cartesian[a] * grad[b];
                            if a == b {
                                d -= 0.5 * val;
                            }
                            mat[(ig, col)] = d;
                        }
                    }
                }
            }
            col += 1;
        }
    }

    for row in &out {
        for mat in row {
            finite(mat)?;
        }
    }
    Ok(out)
}

/// Tensile-positive Hubbard stress contribution `(1 / Omega) dE_U / d eps_{ab}`
/// (Ha/Bohr^3, full 3x3 unsymmetrized Cartesian tensor) of one `(spin, k)` block.
///
/// Uses [`forces::projector_derivative`] (including the full-AO Loewdin inverse
/// square-root Frechet derivative for [`ProjectorKind::OrthoAtomic`]) and
/// [`forces::energy_derivative`] (same Hermitian potential and multiplicity
/// contract as forces).
#[allow(clippy::too_many_arguments)]
pub fn stress_contribution(
    ao: &ComplexMatrix,
    dao: &[[ComplexMatrix; 3]; 3],
    selected: &[usize],
    kind: ProjectorKind,
    k: usize,
    orbitals: &ComplexMatrix,
    projections: &ComplexMatrix,
    potential: &Occupations,
    spin: usize,
    weights: &[f64],
    volume_bohr3: f64,
) -> Result<Tensor, HubbardError> {
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(invalid("Hubbard stress volume"));
    }
    if ao.rows() != orbitals.rows() {
        return Err(invalid("Hubbard stress AO/orbital row mismatch"));
    }
    finite(ao)?;
    finite(orbitals)?;
    finite(projections)?;
    let mut out = [[0.0; 3]; 3];
    for (out_row, dao_row) in out.iter_mut().zip(dao.iter()) {
        for (slot, dao_ab) in out_row.iter_mut().zip(dao_row.iter()) {
            let dc = forces::projector_derivative(ao, dao_ab, selected, kind, k)?;
            let dp =
                gemm(&dc, MatrixOp::Adjoint, orbitals, MatrixOp::Identity).map_err(numerical)?;
            let de = forces::energy_derivative(projections, &dp, potential, spin, weights)?;
            *slot = de / volume_bohr3;
        }
    }
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("nonfinite Hubbard stress tensor"));
    }
    Ok(out)
}
