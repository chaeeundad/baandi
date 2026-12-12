//! Atomic-orbital and Loewdin projector derivatives for PW+AO DFT+U (#200, spec §§2–3).
//!
//! Units: Hartree atomic units (Bohr, Hartree, cell volume $\Omega$ in $\mathrm{Bohr}^3$).
//! Forces follow $F_{J\alpha} = -\partial E_U / \partial R_{J\alpha}$ (Ha/Bohr) and
//! frozen-Miller stress follows $\sigma_{\alpha\beta} = +\frac{1}{\Omega}\partial E_U / \partial \varepsilon_{\alpha\beta}$
//! (tensile-positive Ha/Bohr$^3$).
//!
//! Design invariants (spec `docs/design/mixed-basis-hubbard-derivatives-spec.md` §§2–3):
//! - Raw AO columns match [`crate::hubbard::projectors::atomic_orbital_columns`] and
//!   [`RadialEvenRule`] exactly (including the $\mathbf{q} = \mathbf{0}$ guard).
//! - For `ProjectorKind::OrthoAtomic`, projections $c_{nks} = \tilde{\Phi}_{\mathrm{ao}}^\dagger |\psi_{nks}\rangle$
//!   live on the **full** AO manifold ($N_{\mathrm{ao}}$ columns), with $V^s$ zero-padded outside
//!   Hubbard site indices, preserving non-Hermitian $A_k = \sum_s \sigma_s N_k^s V^s$ and the exact
//!   Hermitianized Loewdin adjoint $\operatorname{Herm}(X_k^{-1} A_k) = \frac{1}{2}(X_k^{-1} A_k + A_k^\dagger X_k^{-1})$.
//! - Fail-closed on singular AO overlap $\lambda_{\min}(O_k) \le \text{SINGULAR\_TOLERANCE}$ ($10^{-10}$)
//!   and on excessive anti-Hermitian defect in $\partial O_k / \partial \lambda$ (safe when $\|\partial O_k\|_F = 0$).

use crate::hubbard::{
    AoChannel, HubbardError, MAX_L, Occupations, ProjectorKind, SINGULAR_TOLERANCE,
};
use dft_basis::PlaneWaveBasis;
use dft_mpi::Collective;
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_upf::{
    Pseudopotential,
    radial::{
        RadialError, RadialEvenRule, RadialMesh, projector_transform_with_rule,
        real_spherical_harmonic,
    },
};
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ops::Range;

/// Maximum admissible relative anti-Hermitian defect $\|\frac{1}{2}(M - M^\dagger)\|_F / \|M\|_F$
/// for overlap and overlap-derivative matrices before explicit Hermitization (spec §3.2).
pub const OVERLAP_DERIV_HERMITICITY_TOL: f64 = 1e-10;

fn invalid(msg: impl Into<String>) -> HubbardError {
    HubbardError::Invalid(msg.into())
}

fn numerical(err: impl std::fmt::Display) -> HubbardError {
    HubbardError::Numerical(err.to_string())
}

/// Wavefunctions and per-spin band occupations for one spin channel at a single k-point.
#[derive(Clone, Copy)]
pub struct SpinChannelOrbitals<'a> {
    /// Spin channel index in [`Occupations`] (`0` for unpolarized; `0` or `1` for collinear).
    pub spin: usize,
    /// Lifted augmentation-sphere orbitals $|\psi_{nks}\rangle$ (`n_aug x n_bands`).
    pub orbitals: &'a ComplexMatrix,
    /// **Per-spin** band occupations $f_{nks} \ge 0$ (WITHOUT `weight_k` and WITHOUT spin
    /// multiplicity $\sigma_s$). For unpolarized `ForceState` where total band occupations lie
    /// in `[0, 2]`, pass `0.5 * occ_total[b]` (matching `Occupations::add_band`).
    pub per_spin_occupations: &'a [f64],
}

/// Validated spectral decomposition of the full-AO overlap matrix $O_k = \Phi_{\mathrm{ao}}^\dagger \Phi_{\mathrm{ao}}$
/// at one k-point, with $X_k = O_k^{-1/2}$ and $X_k^{-1} = O_k^{+1/2}$.
#[derive(Clone, Debug)]
pub struct LowdinSpectrum {
    /// Ascending eigenvalues $\lambda_a > \text{SINGULAR\_TOLERANCE}$ of $O_k$.
    pub eigenvalues: Vec<f64>,
    /// Positive square roots $s_a = \sqrt{\lambda_a} > 10^{-5}$.
    pub singular_values: Vec<f64>,
    /// Unitary eigenvector matrix $W_k$ (`n_ao x n_ao`), columns aligned with `eigenvalues`.
    pub eigenvectors: ComplexMatrix,
    /// $X_k = O_k^{-1/2} = W_k \operatorname{diag}(s_a^{-1}) W_k^\dagger$.
    pub inv_sqrt: ComplexMatrix,
    /// $X_k^{-1} = O_k^{+1/2} = W_k \operatorname{diag}(s_a) W_k^\dagger$.
    pub sqrt: ComplexMatrix,
    /// Smallest eigenvalue $\lambda_{\min}(O_k)$ (`f64::INFINITY` when `n_ao == 0`).
    pub min_eigenvalue: f64,
    /// Relative anti-Hermitian defect of $O_k$ prior to Hermitization (`0.0` when $\|O_k\|_F = 0$).
    pub overlap_hermiticity_defect: f64,
}

impl LowdinSpectrum {
    /// Build a validated Loewdin spectral decomposition from a full $N_{\mathrm{ao}} \times N_{\mathrm{ao}}$
    /// overlap matrix $O_k$, failing closed whenever $\lambda_{\min}(O_k) \le \text{SINGULAR\_TOLERANCE}$.
    pub fn from_overlap(overlap: &ComplexMatrix, k: usize) -> Result<Self, HubbardError> {
        let n_ao = overlap.rows();
        if n_ao != overlap.cols() {
            return Err(invalid(format!(
                "AO overlap at k={k} must be square, got {}x{}",
                overlap.rows(),
                overlap.cols()
            )));
        }
        overlap.validate_finite().map_err(numerical)?;
        let mut o = overlap.clone();
        let overlap_hermiticity_defect = check_and_hermitize_overlap_derivative(&mut o)?;
        if n_ao == 0 {
            return Ok(Self {
                eigenvalues: Vec::new(),
                singular_values: Vec::new(),
                eigenvectors: ComplexMatrix::zeros(0, 0).map_err(numerical)?,
                inv_sqrt: ComplexMatrix::zeros(0, 0).map_err(numerical)?,
                sqrt: ComplexMatrix::zeros(0, 0).map_err(numerical)?,
                min_eigenvalue: f64::INFINITY,
                overlap_hermiticity_defect,
            });
        }
        let (eigenvalues, eigenvectors) = hermitian_eigh(&o).map_err(numerical)?;
        let min_eigenvalue = eigenvalues.first().copied().unwrap_or(f64::INFINITY);
        if !min_eigenvalue.is_finite() || min_eigenvalue <= SINGULAR_TOLERANCE {
            return Err(HubbardError::Singular { k, min_eigenvalue });
        }
        let s_floor = SINGULAR_TOLERANCE.sqrt();
        let mut singular_values = Vec::with_capacity(n_ao);
        for &lam in &eigenvalues {
            if !lam.is_finite() || lam <= SINGULAR_TOLERANCE {
                return Err(HubbardError::Singular {
                    k,
                    min_eigenvalue: lam,
                });
            }
            let s = lam.sqrt();
            if !s.is_finite() || s <= s_floor {
                return Err(HubbardError::Singular {
                    k,
                    min_eigenvalue: lam,
                });
            }
            singular_values.push(s);
        }

        // Build X_k = W diag(s^{-1}) W^H and X_k^{-1} = W diag(s) W^H.
        let mut scaled_inv = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
        let mut scaled_pos = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
        for j in 0..n_ao {
            for a in 0..n_ao {
                let w_conj = eigenvectors[(j, a)].conj();
                scaled_inv[(a, j)] = w_conj / singular_values[a];
                scaled_pos[(a, j)] = w_conj * singular_values[a];
            }
        }
        let mut inv_sqrt = gemm(
            &eigenvectors,
            MatrixOp::Identity,
            &scaled_inv,
            MatrixOp::Identity,
        )
        .map_err(numerical)?;
        let mut sqrt = gemm(
            &eigenvectors,
            MatrixOp::Identity,
            &scaled_pos,
            MatrixOp::Identity,
        )
        .map_err(numerical)?;
        hermitize_in_place(&mut inv_sqrt);
        hermitize_in_place(&mut sqrt);
        inv_sqrt.validate_finite().map_err(numerical)?;
        sqrt.validate_finite().map_err(numerical)?;
        Ok(Self {
            eigenvalues,
            singular_values,
            eigenvectors,
            inv_sqrt,
            sqrt,
            min_eigenvalue,
            overlap_hermiticity_defect,
        })
    }

    /// Form $O_k = \Phi_{\mathrm{ao}}^\dagger \Phi_{\mathrm{ao}}$ and compute its Loewdin spectrum.
    pub fn from_ao_columns(phi_ao: &ComplexMatrix, k: usize) -> Result<Self, HubbardError> {
        let overlap = partial_overlap_rows(phi_ao)?;
        Self::from_overlap(&overlap, k)
    }

    /// Form global $O_k = \sum_{\text{ranks}} \Phi_{\mathrm{ao,loc}}^\dagger \Phi_{\mathrm{ao,loc}}$
    /// via `tree_sum_f64` across `comm` and compute its Loewdin spectrum.
    pub fn from_ao_rows_distributed<K: Collective>(
        comm: &K,
        phi_ao_rows: &ComplexMatrix,
        k: usize,
    ) -> Result<Self, HubbardError> {
        let local_o = agree_hubbard_result(
            comm,
            partial_overlap_rows(phi_ao_rows),
            "hubbard partial AO overlap",
        )?;
        let global_o = sum_complex_matrix(comm, &local_o, "hubbard AO overlap reduction")?;
        Self::from_overlap(&global_o, k)
    }

    /// Number of full-AO columns $N_{\mathrm{ao}}$.
    pub fn dim(&self) -> usize {
        self.eigenvalues.len()
    }
}

/// Prepared row-local weight matrices on `aug_range` for contracting forces and/or frozen-Miller
/// stress in one pass for either `Atomic` or `OrthoAtomic` projectors.
#[derive(Clone, Debug)]
pub struct HubbardWeightMatrices {
    /// Direct weight matrix $Y_{\mathrm{dir}} = \sum_s \Psi_{s,\mathrm{loc}} (X_k V^s C_s \operatorname{diag}(\sigma_s f_{nks}))^\dagger$
    /// (`aug_range.len() x n_ao`, with $X_k = I$ for `Atomic`).
    pub y_dir_rows: ComplexMatrix,
    /// Daleckii-Krein Loewdin adjoint matrix $M_k$ (`n_ao x n_ao`) when `ProjectorKind::OrthoAtomic`.
    pub lowdin_m: Option<ComplexMatrix>,
    /// Combined contraction matrix $Y_{\mathrm{tot}} = Y_{\mathrm{dir}} + 2 \Phi_{\mathrm{ao,loc}} M_k$
    /// (`aug_range.len() x n_ao`), such that
    /// $\mathrm{d}E_U^{(A1)+(A2)} = 2 w_k \operatorname{Re}\operatorname{Tr}[Y_{\mathrm{tot}}^\dagger \mathrm{d}\Phi_{\mathrm{ao}}]$.
    pub y_total_rows: ComplexMatrix,
    /// Full Loewdin spectral decomposition when `ProjectorKind::OrthoAtomic`.
    pub lowdin: Option<LowdinSpectrum>,
}

fn hermitize_in_place(m: &mut ComplexMatrix) {
    let n = m.rows();
    debug_assert_eq!(n, m.cols());
    for j in 0..n {
        m[(j, j)] = Complex64::new(m[(j, j)].re, 0.0);
        for i in 0..j {
            let avg = (m[(i, j)] + m[(j, i)].conj()) * 0.5;
            m[(i, j)] = avg;
            m[(j, i)] = avg.conj();
        }
    }
}

/// Check the relative anti-Hermitian defect $\|\frac{1}{2}(M - M^\dagger)\|_F / \|M\|_F$ of a
/// square matrix `d_overlap`, fail closed if it exceeds [`OVERLAP_DERIV_HERMITICITY_TOL`], and
/// explicitly Hermitize `d_overlap` in place.
///
/// Safely returns `Ok(0.0)` without division by zero when $\|M\|_F = 0$.
pub fn check_and_hermitize_overlap_derivative(
    d_overlap: &mut ComplexMatrix,
) -> Result<f64, HubbardError> {
    let n = d_overlap.rows();
    if n != d_overlap.cols() {
        return Err(invalid(format!(
            "overlap derivative must be square, got {}x{}",
            d_overlap.rows(),
            d_overlap.cols()
        )));
    }
    d_overlap.validate_finite().map_err(numerical)?;
    if n == 0 {
        return Ok(0.0);
    }
    let mut norm_sq = 0.0_f64;
    let mut anti_sq = 0.0_f64;
    for j in 0..n {
        let diag = d_overlap[(j, j)];
        norm_sq += diag.norm_sqr();
        anti_sq += diag.im * diag.im;
        for i in 0..j {
            let a = d_overlap[(i, j)];
            let b = d_overlap[(j, i)];
            norm_sq += a.norm_sqr() + b.norm_sqr();
            let anti = (a - b.conj()) * 0.5;
            anti_sq += 2.0 * anti.norm_sqr();
        }
    }
    if !norm_sq.is_finite() || !anti_sq.is_finite() {
        return Err(numerical("non-finite norm in overlap derivative check"));
    }
    if norm_sq == 0.0 {
        hermitize_in_place(d_overlap);
        return Ok(0.0);
    }
    let rel_defect = (anti_sq / norm_sq).sqrt();
    if !rel_defect.is_finite() || rel_defect > OVERLAP_DERIV_HERMITICITY_TOL {
        return Err(numerical(format!(
            "overlap derivative anti-Hermitian defect {rel_defect:e} exceeds tolerance {OVERLAP_DERIV_HERMITICITY_TOL:e}"
        )));
    }
    hermitize_in_place(d_overlap);
    Ok(rel_defect)
}

/// Compute $\partial O / \partial \lambda = (\partial \Phi_{\mathrm{ao}} / \partial \lambda)^\dagger \Phi_{\mathrm{ao}} + \Phi_{\mathrm{ao}}^\dagger (\partial \Phi_{\mathrm{ao}} / \partial \lambda)$,
/// verify its anti-Hermitian defect (safe when $\|\partial O\|_F = 0$), and return `(dO, rel_defect)`.
pub fn overlap_derivative_checked(
    phi_ao: &ComplexMatrix,
    d_phi_ao: &ComplexMatrix,
) -> Result<(ComplexMatrix, f64), HubbardError> {
    if phi_ao.rows() != d_phi_ao.rows() || phi_ao.cols() != d_phi_ao.cols() {
        return Err(invalid(format!(
            "overlap_derivative_checked shape mismatch: phi={}x{}, d_phi={}x{}",
            phi_ao.rows(),
            phi_ao.cols(),
            d_phi_ao.rows(),
            d_phi_ao.cols()
        )));
    }
    phi_ao.validate_finite().map_err(numerical)?;
    d_phi_ao.validate_finite().map_err(numerical)?;
    let n_ao = phi_ao.cols();
    if phi_ao.rows() == 0 || n_ao == 0 {
        return Ok((ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?, 0.0));
    }
    let t1 = gemm(d_phi_ao, MatrixOp::Adjoint, phi_ao, MatrixOp::Identity).map_err(numerical)?;
    let t2 = gemm(phi_ao, MatrixOp::Adjoint, d_phi_ao, MatrixOp::Identity).map_err(numerical)?;
    let mut d_o = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
    for (dst, (&a, &b)) in d_o
        .as_mut_slice()
        .iter_mut()
        .zip(t1.as_slice().iter().zip(t2.as_slice()))
    {
        *dst = a + b;
    }
    let rel_defect = check_and_hermitize_overlap_derivative(&mut d_o)?;
    Ok((d_o, rel_defect))
}

/// Normalized radial wavefunction matching `hubbard::projectors::atomic_orbital_columns`.
fn normalized_radial(pp: &Pseudopotential, channel: usize) -> Result<Vec<f64>, HubbardError> {
    let wfc = pp
        .atomic_wavefunctions()
        .and_then(|w| w.get(channel))
        .ok_or_else(|| invalid(format!("PP_CHI channel {channel} missing")))?;
    let sq: Vec<f64> = wfc.radial_times_r.iter().map(|&v| v * v).collect();
    let norm_sq = pp.mesh().integrate(&sq).map_err(numerical)?;
    if !norm_sq.is_finite() || norm_sq <= 1e-16 {
        return Err(numerical(format!(
            "atomic wavefunction channel {channel} has zero or non-finite radial norm"
        )));
    }
    let inv = 1.0 / norm_sq.sqrt();
    Ok(wfc.radial_times_r.iter().map(|&v| v * inv).collect())
}

/// Exact radial derivative $\mathrm{d}/\mathrm{d}q [4\pi \int r u(r) j_l(qr)\,\mathrm{d}r]
/// = 4\pi \int r^2 u(r) j_l'(qr)\,\mathrm{d}r$ under the exact same [`RadialEvenRule`]
/// quadrature as [`projector_transform_with_rule`].
fn radial_transform_slope_with_rule(
    mesh: &RadialMesh,
    l: usize,
    radial_times_r: &[f64],
    q: f64,
    rule: RadialEvenRule,
) -> Result<f64, HubbardError> {
    if l > MAX_L || !q.is_finite() || q < 0.0 || radial_times_r.len() != mesh.r().len() {
        return Err(invalid("invalid radial slope arguments"));
    }
    let values: Vec<f64> = mesh
        .r()
        .iter()
        .zip(radial_times_r)
        .map(|(&r, &u)| Ok(r * r * u * crate::stress::bessel_prime(l, q * r)?))
        .collect::<Result<Vec<_>, RadialError>>()
        .map_err(numerical)?;
    let slope = 4.0 * PI * mesh.integrate_with_rule(&values, rule).map_err(numerical)?;
    if !slope.is_finite() {
        return Err(numerical("non-finite radial transform slope"));
    }
    Ok(slope)
}

fn validate_range(basis: &PlaneWaveBasis, aug_range: &Range<usize>) -> Result<(), HubbardError> {
    let n_aug = basis.momenta().len();
    if aug_range.start > aug_range.end || aug_range.end > n_aug {
        return Err(invalid(format!(
            "aug_range {aug_range:?} out of bounds for n_aug={n_aug}"
        )));
    }
    Ok(())
}

type PreparedChannels = (Vec<Vec<f64>>, Vec<usize>, usize);

fn validate_channels(
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
) -> Result<PreparedChannels, HubbardError> {
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(invalid("volume must be finite and positive"));
    }
    if channels.iter().any(|c| c.l > MAX_L) {
        return Err(HubbardError::Capability("AO channel with l > 3".into()));
    }
    for c in channels {
        if c.position_cartesian_bohr.iter().any(|x| !x.is_finite()) {
            return Err(invalid("AO channel position must be finite"));
        }
    }
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    let mut radials: Vec<Vec<f64>> = Vec::with_capacity(channels.len());
    let mut radial_of = Vec::with_capacity(channels.len());
    let mut seen: Vec<(*const Pseudopotential, usize)> = Vec::new();
    for c in channels {
        let key = (c.potential as *const Pseudopotential, c.channel);
        if let Some(i) = seen.iter().position(|k| *k == key) {
            radial_of.push(i);
        } else {
            seen.push(key);
            radials.push(normalized_radial(c.potential, c.channel)?);
            radial_of.push(radials.len() - 1);
        }
    }
    Ok((radials, radial_of, n_ao))
}

/// Evaluate raw atomic-orbital columns $\Phi_{\mathrm{ao}}(\mathbf{k})$ restricted to rows
/// `aug_range` of `basis.momenta()`, matching [`crate::hubbard::projectors::atomic_orbital_columns`]
/// and [`RadialEvenRule`] bit for bit (including the explicit $\mathbf{q} = \mathbf{0}$ guard).
pub fn atomic_orbital_columns_rows(
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    rule: RadialEvenRule,
) -> Result<ComplexMatrix, HubbardError> {
    validate_range(basis, &aug_range)?;
    let (radials, radial_of, n_ao) = validate_channels(volume_bohr3, channels)?;
    let n_rows = aug_range.len();
    let mut out = ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?;
    if n_rows == 0 || n_ao == 0 {
        return Ok(out);
    }
    let inv_sqrt_vol = 1.0 / volume_bohr3.sqrt();
    let momenta = &basis.momenta()[aug_range];
    let mut cache: BTreeMap<(usize, u64), f64> = BTreeMap::new();
    let mut col = 0usize;
    for (c, &ri) in channels.iter().zip(&radial_of) {
        let pos = c.position_cartesian_bohr;
        let il = Complex64::new(0.0, -1.0).powu(c.l as u32);
        for m in -(c.l as isize)..=(c.l as isize) {
            for (ig, g) in momenta.iter().enumerate() {
                let angle =
                    g.cartesian[0] * pos[0] + g.cartesian[1] * pos[1] + g.cartesian[2] * pos[2];
                let phase = Complex64::from_polar(1.0, -angle);
                let q2_bits = g.norm_squared.to_bits();
                let r_val = if let Some(&v) = cache.get(&(ri, q2_bits)) {
                    v
                } else {
                    let v = projector_transform_with_rule(
                        c.potential.mesh(),
                        c.l,
                        &radials[ri],
                        g.norm_squared.sqrt(),
                        rule,
                    )
                    .map_err(numerical)?
                        * inv_sqrt_vol;
                    cache.insert((ri, q2_bits), v);
                    v
                };
                let y = if g.norm_squared == 0.0 {
                    if c.l == 0 {
                        1.0 / (4.0 * PI).sqrt()
                    } else {
                        0.0
                    }
                } else {
                    real_spherical_harmonic(c.l, m, g.cartesian).map_err(numerical)?
                };
                let mut sum = Complex64::default();
                sum += il * (1.0 * r_val * y);
                out[(ig, col)] = phase * sum;
            }
            col += 1;
        }
    }
    out.validate_finite().map_err(numerical)?;
    Ok(out)
}

/// Exact ionic-position derivative $\partial \Phi_{\mathrm{ao}}(\mathbf{q}, \mu) / \partial R_{J\alpha}
/// = -i q_\alpha \Phi_{\mathrm{ao}}(\mathbf{q}, \mu) \delta_{I(\mu), J}$ on rows `aug_range`.
pub fn atomic_orbital_position_derivative(
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    phi_ao_rows: &ComplexMatrix,
    channels: &[AoChannel<'_>],
    atom: usize,
    axis: usize,
) -> Result<ComplexMatrix, HubbardError> {
    validate_range(basis, &aug_range)?;
    if axis >= 3 {
        return Err(invalid(format!("Cartesian axis {axis} out of range 0..3")));
    }
    let n_rows = aug_range.len();
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    if phi_ao_rows.rows() != n_rows || phi_ao_rows.cols() != n_ao {
        return Err(invalid(format!(
            "phi_ao_rows shape {}x{} does not match expected {n_rows}x{n_ao}",
            phi_ao_rows.rows(),
            phi_ao_rows.cols()
        )));
    }
    phi_ao_rows.validate_finite().map_err(numerical)?;
    let mut out = ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?;
    if n_rows == 0 || n_ao == 0 {
        return Ok(out);
    }
    let momenta = &basis.momenta()[aug_range];
    let mut col = 0usize;
    for c in channels {
        let width = 2 * c.l + 1;
        if c.atom == atom {
            for k in 0..width {
                let src = phi_ao_rows.column(col + k);
                let dst = out.column_mut(col + k);
                for (ig, g) in momenta.iter().enumerate() {
                    dst[ig] = Complex64::new(0.0, -g.cartesian[axis]) * src[ig];
                }
            }
        }
        col += width;
    }
    out.validate_finite().map_err(numerical)?;
    Ok(out)
}

/// Fixed-phase momentum gradients $D_\gamma(\mathbf{q}, \mu)$ ($\gamma \in \{0, 1, 2\}$) on rows
/// `aug_range` of `basis.momenta()`:
///
/// $$D_\gamma(\mathbf{q}, \mu) = \frac{1}{\sqrt{\Omega}} (-i)^l e^{-i\mathbf{q}\cdot\mathbf{R}_I}
///   \left[\frac{\partial T_{I,n_r,l}(q)}{\partial q}\frac{q_\gamma}{q} Y_{lm}(\hat{\mathbf{q}})
///         + T_{I,n_r,l}(q)\frac{\partial Y_{lm}(\hat{\mathbf{q}})}{\partial q_\gamma}\right],$$
///
/// with an explicit $\mathbf{q} = \mathbf{0}$ guard (smooth $l = 1$ limit at $q = 0$, zero for $l \ne 1$).
pub fn atomic_orbital_momentum_gradients_rows(
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    rule: RadialEvenRule,
) -> Result<[ComplexMatrix; 3], HubbardError> {
    validate_range(basis, &aug_range)?;
    let (radials, radial_of, n_ao) = validate_channels(volume_bohr3, channels)?;
    let n_rows = aug_range.len();
    let mut out = [
        ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?,
        ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?,
        ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?,
    ];
    if n_rows == 0 || n_ao == 0 {
        return Ok(out);
    }
    let inv_sqrt_vol = 1.0 / volume_bohr3.sqrt();
    let momenta = &basis.momenta()[aug_range];
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    let mut cache: BTreeMap<(usize, u64), (f64, f64)> = BTreeMap::new();
    let mut col = 0usize;
    for (c, &ri) in channels.iter().zip(&radial_of) {
        let pos = c.position_cartesian_bohr;
        let il = Complex64::new(0.0, -1.0).powu(c.l as u32);
        for m in -(c.l as isize)..=(c.l as isize) {
            for (ig, g) in momenta.iter().enumerate() {
                let q2 = g.norm_squared;
                let q = q2.sqrt();
                let q2_bits = q2.to_bits();
                let (r_val, r_slope) = if let Some(&pair) = cache.get(&(ri, q2_bits)) {
                    pair
                } else {
                    let mesh = c.potential.mesh();
                    let v = projector_transform_with_rule(mesh, c.l, &radials[ri], q, rule)
                        .map_err(numerical)?
                        * inv_sqrt_vol;
                    let s = radial_transform_slope_with_rule(mesh, c.l, &radials[ri], q, rule)?
                        * inv_sqrt_vol;
                    cache.insert((ri, q2_bits), (v, s));
                    (v, s)
                };
                let mut d_ry = [0.0_f64; 3];
                if q2 == 0.0 {
                    // Explicit q == 0 guard: never call `stress::harmonic` or divide by q.
                    if c.l == 1 {
                        match m {
                            -1 => d_ry[1] = r_slope * c1,
                            0 => d_ry[2] = r_slope * c1,
                            1 => d_ry[0] = r_slope * c1,
                            _ => unreachable!(),
                        }
                    }
                } else {
                    let (y, dy) = crate::stress::harmonic(c.l, m, g.cartesian);
                    for gamma in 0..3 {
                        d_ry[gamma] = r_slope * (g.cartesian[gamma] / q) * y + r_val * dy[gamma];
                    }
                }
                let angle =
                    g.cartesian[0] * pos[0] + g.cartesian[1] * pos[1] + g.cartesian[2] * pos[2];
                let phase = Complex64::from_polar(1.0, -angle);
                let pref = phase * il;
                for gamma in 0..3 {
                    out[gamma][(ig, col)] = pref * d_ry[gamma];
                }
            }
            col += 1;
        }
    }
    for m in &out {
        m.validate_finite().map_err(numerical)?;
    }
    Ok(out)
}

/// Full-basis convenience wrapper around [`atomic_orbital_momentum_gradients_rows`].
pub fn atomic_orbital_momentum_gradients(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    rule: RadialEvenRule,
) -> Result<[ComplexMatrix; 3], HubbardError> {
    atomic_orbital_momentum_gradients_rows(
        basis,
        0..basis.momenta().len(),
        volume_bohr3,
        channels,
        rule,
    )
}

/// Exact symmetrized frozen-Miller strain derivative $\partial \Phi_{\mathrm{ao}} / \partial \varepsilon_{\alpha\beta}$
/// on rows `aug_range` (spec §3.1):
///
/// $$\frac{\partial \Phi_{\mathrm{ao}}(\mathbf{q}, \mu)}{\partial \varepsilon_{\alpha\beta}}
/// = -\frac{1}{2}\delta_{\alpha\beta}\Phi_{\mathrm{ao}}(\mathbf{q}, \mu)
///   - \frac{1}{2}\left(q_\alpha D_\beta(\mathbf{q}, \mu) + q_\beta D_\alpha(\mathbf{q}, \mu)\right).$$
///
/// At $\mathbf{q} = \mathbf{0}$, $\partial \mathbf{q}/\partial \varepsilon = \mathbf{0}$ so only
/// the exact $-\frac{1}{2}\delta_{\alpha\beta}\Phi_{\mathrm{ao}}(\mathbf{0}, \mu)$ volume term
/// contributes.
pub fn atomic_orbital_strain_derivative_rows(
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    phi_ao_rows: &ComplexMatrix,
    d_phi_dq_rows: &[ComplexMatrix; 3],
    alpha: usize,
    beta: usize,
) -> Result<ComplexMatrix, HubbardError> {
    validate_range(basis, &aug_range)?;
    if alpha >= 3 || beta >= 3 {
        return Err(invalid(format!(
            "strain indices ({alpha}, {beta}) out of range 0..3"
        )));
    }
    let n_rows = aug_range.len();
    let n_ao = phi_ao_rows.cols();
    if phi_ao_rows.rows() != n_rows
        || d_phi_dq_rows
            .iter()
            .any(|m| m.rows() != n_rows || m.cols() != n_ao)
    {
        return Err(invalid(
            "atomic_orbital_strain_derivative_rows shape mismatch",
        ));
    }
    phi_ao_rows.validate_finite().map_err(numerical)?;
    for m in d_phi_dq_rows {
        m.validate_finite().map_err(numerical)?;
    }
    let mut out = ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?;
    if n_rows == 0 || n_ao == 0 {
        return Ok(out);
    }
    let momenta = &basis.momenta()[aug_range];
    let diag = alpha == beta;
    for col in 0..n_ao {
        let phi_col = phi_ao_rows.column(col);
        let d_a_col = d_phi_dq_rows[alpha].column(col);
        let d_b_col = d_phi_dq_rows[beta].column(col);
        let dst = out.column_mut(col);
        for (ig, g) in momenta.iter().enumerate() {
            let mut val = if g.norm_squared == 0.0 {
                Complex64::default()
            } else {
                -0.5 * (g.cartesian[alpha] * d_b_col[ig] + g.cartesian[beta] * d_a_col[ig])
            };
            if diag {
                val -= 0.5 * phi_col[ig];
            }
            dst[ig] = val;
        }
    }
    out.validate_finite().map_err(numerical)?;
    Ok(out)
}

/// Full-basis convenience wrapper around [`atomic_orbital_strain_derivative_rows`].
pub fn atomic_orbital_strain_derivative(
    basis: &PlaneWaveBasis,
    phi_ao: &ComplexMatrix,
    d_phi_dq: &[ComplexMatrix; 3],
    alpha: usize,
    beta: usize,
) -> Result<ComplexMatrix, HubbardError> {
    atomic_orbital_strain_derivative_rows(
        basis,
        0..basis.momenta().len(),
        phi_ao,
        d_phi_dq,
        alpha,
        beta,
    )
}

/// Validate `hubbard_columns` against `v` and `n_ao` (bounds, length, and uniqueness).
fn validate_hubbard_columns(
    v: &Occupations,
    hubbard_columns: &[usize],
    n_ao: usize,
) -> Result<(), HubbardError> {
    if hubbard_columns.len() != v.columns() {
        return Err(invalid(format!(
            "hubbard_columns length {} does not match potential columns {}",
            hubbard_columns.len(),
            v.columns()
        )));
    }
    let mut seen = vec![false; n_ao];
    for &col in hubbard_columns {
        if col >= n_ao {
            return Err(invalid(format!(
                "hubbard column {col} outside AO manifold n_ao={n_ao}"
            )));
        }
        if seen[col] {
            return Err(invalid(format!("duplicate hubbard column index {col}")));
        }
        seen[col] = true;
    }
    if v.as_slice()
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(numerical("non-finite entry in Hubbard potential V"));
    }
    Ok(())
}

/// Embed site-block Hubbard potential $V^s = \bigoplus_I V^{Is}$ as a full $N_{\mathrm{ao}} \times N_{\mathrm{ao}}$
/// matrix zero-padded outside `hubbard_columns` (spec §3.2).
pub fn embed_hubbard_potential_full_ao(
    v: &Occupations,
    spin: usize,
    hubbard_columns: &[usize],
    n_ao: usize,
) -> Result<ComplexMatrix, HubbardError> {
    if spin >= v.spins() {
        return Err(invalid(format!(
            "spin index {spin} out of range for spins={}",
            v.spins()
        )));
    }
    validate_hubbard_columns(v, hubbard_columns, n_ao)?;
    let mut full = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
    let mut offset = 0usize;
    for site in 0..v.sites() {
        let d = v.dim(site);
        let block = v.block(spin, site);
        for m in 0..d {
            let row = hubbard_columns[offset + m];
            for mp in 0..d {
                let col = hubbard_columns[offset + mp];
                full[(row, col)] = block[m * d + mp];
            }
        }
        offset += d;
    }
    full.validate_finite().map_err(numerical)?;
    Ok(full)
}

/// Build the full-AO-manifold (generally **non-Hermitian**) matrix
/// $A_k = \sum_s \sigma_s N_k^s V^s \in \mathbb{C}^{N_{\mathrm{ao}} \times N_{\mathrm{ao}}}$
/// with $N_k^s = \sum_n f_{nks}\, c_{nks} c_{nks}^\dagger$ and $V^s$ zero-padded outside
/// `hubbard_columns` (spec §3.2).
///
/// Each tuple in `projections_per_spin` is `(spin, c_s, per_spin_occupations)` where `c_s` has
/// shape `n_ao x n_bands` and holds the full-AO projections $c_{nks} = \tilde{\Phi}_{\mathrm{ao}}^\dagger |\psi_{nks}\rangle$.
pub fn build_non_hermitian_a_matrix(
    projections_per_spin: &[(usize, &ComplexMatrix, &[f64])],
    v: &Occupations,
    hubbard_columns: &[usize],
    n_ao: usize,
) -> Result<ComplexMatrix, HubbardError> {
    validate_hubbard_columns(v, hubbard_columns, n_ao)?;
    let sigma = v.multiplicity();
    let mut a_k = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
    if n_ao == 0 {
        return Ok(a_k);
    }
    for &(spin, c_s, occs) in projections_per_spin {
        if spin >= v.spins() {
            return Err(invalid(format!(
                "spin index {spin} out of range for spins={}",
                v.spins()
            )));
        }
        if c_s.rows() != n_ao || c_s.cols() != occs.len() {
            return Err(invalid(format!(
                "projection matrix shape {}x{} does not match n_ao={n_ao} or n_bands={}",
                c_s.rows(),
                c_s.cols(),
                occs.len()
            )));
        }
        if occs.iter().any(|&f| !f.is_finite() || f < 0.0) {
            return Err(invalid(
                "per-spin occupations must be finite and nonnegative",
            ));
        }
        c_s.validate_finite().map_err(numerical)?;
        if occs.is_empty() {
            continue;
        }
        let v_full = embed_hubbard_potential_full_ao(v, spin, hubbard_columns, n_ao)?;
        // N_k^s = sum_n f_{nks} c_{nks} c_{nks}^H
        let mut c_scaled = ComplexMatrix::zeros(n_ao, occs.len()).map_err(numerical)?;
        for (b, &f_b) in occs.iter().enumerate() {
            if f_b == 0.0 {
                continue;
            }
            let src = c_s.column(b);
            let dst = c_scaled.column_mut(b);
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * f_b;
            }
        }
        let n_k_s =
            gemm(&c_scaled, MatrixOp::Identity, c_s, MatrixOp::Adjoint).map_err(numerical)?;
        let term =
            gemm(&n_k_s, MatrixOp::Identity, &v_full, MatrixOp::Identity).map_err(numerical)?;
        for (dst, &val) in a_k.as_mut_slice().iter_mut().zip(term.as_slice()) {
            *dst += val * sigma;
        }
    }
    a_k.validate_finite().map_err(numerical)?;
    Ok(a_k)
}

/// Exact Hermitianized Loewdin adjoint argument (spec §3.2):
/// $$\operatorname{Herm}(X_k^{-1} A_k) = \frac{1}{2}\left(X_k^{-1} A_k + A_k^\dagger X_k^{-1}\right).$$
pub fn hermitianized_x_inv_a(
    lowdin: &LowdinSpectrum,
    a_k: &ComplexMatrix,
) -> Result<ComplexMatrix, HubbardError> {
    let n_ao = lowdin.dim();
    if a_k.rows() != n_ao || a_k.cols() != n_ao {
        return Err(invalid(format!(
            "A_k shape {}x{} does not match n_ao={n_ao}",
            a_k.rows(),
            a_k.cols()
        )));
    }
    a_k.validate_finite().map_err(numerical)?;
    if n_ao == 0 {
        return ComplexMatrix::zeros(0, 0).map_err(numerical);
    }
    // B = X_k^{-1} A_k; since X_k^{-1} is Hermitian, B^H = A_k^H X_k^{-1}.
    let b = gemm(&lowdin.sqrt, MatrixOp::Identity, a_k, MatrixOp::Identity).map_err(numerical)?;
    let mut herm = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
    for j in 0..n_ao {
        for i in 0..n_ao {
            herm[(i, j)] = (b[(i, j)] + b[(j, i)].conj()) * 0.5;
        }
    }
    herm.validate_finite().map_err(numerical)?;
    Ok(herm)
}

/// Exact Daleckii-Krein spectral weight matrix $M_k = W_k \tilde{M}_k W_k^\dagger = M_k^\dagger$
/// (spec §3.2), formed once per k-point:
///
/// $$(\tilde{M}_k)_{ab} = -\frac{\left[W_k^\dagger \operatorname{Herm}(X_k^{-1} A_k)\, W_k\right]_{ab}}{s_a s_b (s_a + s_b)}.$$
pub fn lowdin_adjoint_matrix(
    lowdin: &LowdinSpectrum,
    a_k: &ComplexMatrix,
) -> Result<ComplexMatrix, HubbardError> {
    let n_ao = lowdin.dim();
    let herm = hermitianized_x_inv_a(lowdin, a_k)?;
    if n_ao == 0 {
        return ComplexMatrix::zeros(0, 0).map_err(numerical);
    }
    let s_floor = SINGULAR_TOLERANCE.sqrt();
    for &s in &lowdin.singular_values {
        if !s.is_finite() || s <= s_floor {
            return Err(numerical(format!(
                "singular value {s:e} <= {s_floor:e} in lowdin_adjoint_matrix"
            )));
        }
    }
    let tmp = gemm(
        &lowdin.eigenvectors,
        MatrixOp::Adjoint,
        &herm,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    let h_tilde = gemm(
        &tmp,
        MatrixOp::Identity,
        &lowdin.eigenvectors,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    let mut m_tilde = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
    for b in 0..n_ao {
        let sb = lowdin.singular_values[b];
        for a in 0..n_ao {
            let sa = lowdin.singular_values[a];
            let denom = sa * sb * (sa + sb);
            if !denom.is_finite() || denom <= 0.0 {
                return Err(numerical(format!(
                    "non-positive or non-finite Daleckii-Krein denominator {denom:e}"
                )));
            }
            m_tilde[(a, b)] = -h_tilde[(a, b)] / denom;
        }
    }
    let left = gemm(
        &lowdin.eigenvectors,
        MatrixOp::Identity,
        &m_tilde,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    let mut m_k = gemm(
        &left,
        MatrixOp::Identity,
        &lowdin.eigenvectors,
        MatrixOp::Adjoint,
    )
    .map_err(numerical)?;
    hermitize_in_place(&mut m_k);
    m_k.validate_finite().map_err(numerical)?;
    Ok(m_k)
}

/// Direct Daleckii-Krein spectral derivative $\mathrm{d}X_k / \mathrm{d}\lambda$ from $\mathrm{d}O_k / \mathrm{d}\lambda$
/// (spec §3.2):
///
/// $$\left[W_k^\dagger \frac{\partial X_k}{\partial \lambda} W_k\right]_{ab}
///   = -\frac{\left[W_k^\dagger (\partial O_k / \partial \lambda) W_k\right]_{ab}}{s_a s_b (s_a + s_b)}.$$
pub fn lowdin_inverse_sqrt_derivative(
    lowdin: &LowdinSpectrum,
    d_overlap: &ComplexMatrix,
) -> Result<ComplexMatrix, HubbardError> {
    let n_ao = lowdin.dim();
    if d_overlap.rows() != n_ao || d_overlap.cols() != n_ao {
        return Err(invalid(format!(
            "d_overlap shape {}x{} does not match n_ao={n_ao}",
            d_overlap.rows(),
            d_overlap.cols()
        )));
    }
    let mut d_o = d_overlap.clone();
    check_and_hermitize_overlap_derivative(&mut d_o)?;
    if n_ao == 0 {
        return ComplexMatrix::zeros(0, 0).map_err(numerical);
    }
    let s_floor = SINGULAR_TOLERANCE.sqrt();
    for &s in &lowdin.singular_values {
        if !s.is_finite() || s <= s_floor {
            return Err(numerical(format!(
                "singular value {s:e} <= {s_floor:e} in lowdin_inverse_sqrt_derivative"
            )));
        }
    }
    let tmp = gemm(
        &lowdin.eigenvectors,
        MatrixOp::Adjoint,
        &d_o,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    let do_tilde = gemm(
        &tmp,
        MatrixOp::Identity,
        &lowdin.eigenvectors,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    let mut dx_tilde = ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical)?;
    for b in 0..n_ao {
        let sb = lowdin.singular_values[b];
        for a in 0..n_ao {
            let sa = lowdin.singular_values[a];
            let denom = sa * sb * (sa + sb);
            if !denom.is_finite() || denom <= 0.0 {
                return Err(numerical(format!(
                    "non-positive or non-finite Daleckii-Krein denominator {denom:e}"
                )));
            }
            dx_tilde[(a, b)] = -do_tilde[(a, b)] / denom;
        }
    }
    let left = gemm(
        &lowdin.eigenvectors,
        MatrixOp::Identity,
        &dx_tilde,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    let mut dx = gemm(
        &left,
        MatrixOp::Identity,
        &lowdin.eigenvectors,
        MatrixOp::Adjoint,
    )
    .map_err(numerical)?;
    hermitize_in_place(&mut dx);
    dx.validate_finite().map_err(numerical)?;
    Ok(dx)
}

/// Direct spectral evaluation of the Loewdin energy derivative
/// $\partial E_U^{\text{Loewdin}} / \partial \lambda = 2 w_k \operatorname{Re}\operatorname{Tr}[(X_k^{-1} A_k)\, \mathrm{d}X_k]$
/// (energy-derivative sign: force is $-\partial E_U/\partial R$, stress is $+\frac{1}{\Omega}\partial E_U/\partial \varepsilon$).
pub fn lowdin_energy_derivative_direct(
    weight_k: f64,
    lowdin: &LowdinSpectrum,
    a_k: &ComplexMatrix,
    d_overlap: &ComplexMatrix,
) -> Result<f64, HubbardError> {
    if !weight_k.is_finite() || weight_k < 0.0 {
        return Err(invalid("weight_k must be finite and nonnegative"));
    }
    let n_ao = lowdin.dim();
    if a_k.rows() != n_ao || a_k.cols() != n_ao {
        return Err(invalid("A_k shape mismatch"));
    }
    let dx = lowdin_inverse_sqrt_derivative(lowdin, d_overlap)?;
    if n_ao == 0 {
        return Ok(0.0);
    }
    let x_inv_a =
        gemm(&lowdin.sqrt, MatrixOp::Identity, a_k, MatrixOp::Identity).map_err(numerical)?;
    let mut tr = 0.0_f64;
    for j in 0..n_ao {
        for i in 0..n_ao {
            tr += (x_inv_a[(i, j)] * dx[(j, i)]).re;
        }
    }
    let res = 2.0 * weight_k * tr;
    if !res.is_finite() {
        return Err(numerical("non-finite direct Loewdin energy derivative"));
    }
    Ok(res)
}

/// Adjoint evaluation of the Loewdin energy derivative via $\partial O_k / \partial \lambda$:
/// $\partial E_U^{\text{Loewdin}} / \partial \lambda = 2 w_k \operatorname{Tr}[M_k (\partial O_k / \partial \lambda)]$.
pub fn lowdin_energy_derivative_from_overlap_deriv(
    weight_k: f64,
    m_k: &ComplexMatrix,
    d_overlap: &ComplexMatrix,
) -> Result<f64, HubbardError> {
    if !weight_k.is_finite() || weight_k < 0.0 {
        return Err(invalid("weight_k must be finite and nonnegative"));
    }
    let n_ao = m_k.rows();
    if m_k.cols() != n_ao || d_overlap.rows() != n_ao || d_overlap.cols() != n_ao {
        return Err(invalid("M_k / d_overlap shape mismatch"));
    }
    m_k.validate_finite().map_err(numerical)?;
    let mut d_o = d_overlap.clone();
    check_and_hermitize_overlap_derivative(&mut d_o)?;
    let mut tr = 0.0_f64;
    for j in 0..n_ao {
        for i in 0..n_ao {
            tr += (m_k[(i, j)] * d_o[(j, i)]).re;
        }
    }
    let res = 2.0 * weight_k * tr;
    if !res.is_finite() {
        return Err(numerical("non-finite adjoint Loewdin energy derivative"));
    }
    Ok(res)
}

/// Adjoint evaluation of the Loewdin energy derivative directly from $\partial \Phi_{\mathrm{ao}} / \partial \lambda$:
/// $\partial E_U^{\text{Loewdin}} / \partial \lambda = 4 w_k \operatorname{Re}\operatorname{Tr}[(\Phi_{\mathrm{ao}} M_k)^\dagger (\partial \Phi_{\mathrm{ao}} / \partial \lambda)]$.
pub fn lowdin_energy_derivative_from_phi_deriv(
    weight_k: f64,
    phi_ao: &ComplexMatrix,
    m_k: &ComplexMatrix,
    d_phi_ao: &ComplexMatrix,
) -> Result<f64, HubbardError> {
    if !weight_k.is_finite() || weight_k < 0.0 {
        return Err(invalid("weight_k must be finite and nonnegative"));
    }
    let n_rows = phi_ao.rows();
    let n_ao = phi_ao.cols();
    if m_k.rows() != n_ao
        || m_k.cols() != n_ao
        || d_phi_ao.rows() != n_rows
        || d_phi_ao.cols() != n_ao
    {
        return Err(invalid("phi_ao / M_k / d_phi_ao shape mismatch"));
    }
    phi_ao.validate_finite().map_err(numerical)?;
    m_k.validate_finite().map_err(numerical)?;
    d_phi_ao.validate_finite().map_err(numerical)?;
    if n_rows == 0 || n_ao == 0 {
        return Ok(0.0);
    }
    let phi_m = gemm(phi_ao, MatrixOp::Identity, m_k, MatrixOp::Identity).map_err(numerical)?;
    let mut acc = 0.0_f64;
    for (a, b) in phi_m.as_slice().iter().zip(d_phi_ao.as_slice()) {
        acc += (a.conj() * b).re;
    }
    let res = 4.0 * weight_k * acc;
    if !res.is_finite() {
        return Err(numerical(
            "non-finite phi-contraction Loewdin energy derivative",
        ));
    }
    Ok(res)
}

/// Row-local partial overlap $O_{\mathrm{loc}} = \Phi_{\mathrm{ao,loc}}^\dagger \Phi_{\mathrm{ao,loc}}$
/// (`n_ao x n_ao`), returning exact zeros when `phi_ao_rows.rows() == 0`.
pub fn partial_overlap_rows(phi_ao_rows: &ComplexMatrix) -> Result<ComplexMatrix, HubbardError> {
    phi_ao_rows.validate_finite().map_err(numerical)?;
    let n_ao = phi_ao_rows.cols();
    if phi_ao_rows.rows() == 0 || n_ao == 0 {
        return ComplexMatrix::zeros(n_ao, n_ao).map_err(numerical);
    }
    gemm(
        phi_ao_rows,
        MatrixOp::Adjoint,
        phi_ao_rows,
        MatrixOp::Identity,
    )
    .map_err(numerical)
}

/// Slice rows `aug_range` from a full `n_aug x n_bands` orbital matrix into a contiguous matrix.
fn slice_orbital_rows(
    psi_aug: &ComplexMatrix,
    aug_range: Range<usize>,
) -> Result<ComplexMatrix, HubbardError> {
    let n_aug = psi_aug.rows();
    if aug_range.start > aug_range.end || aug_range.end > n_aug {
        return Err(invalid(format!(
            "aug_range {aug_range:?} out of bounds for psi_aug rows {n_aug}"
        )));
    }
    let n_rows = aug_range.len();
    let n_bands = psi_aug.cols();
    let mut out = ComplexMatrix::zeros(n_rows, n_bands).map_err(numerical)?;
    for b in 0..n_bands {
        out.column_mut(b)
            .copy_from_slice(&psi_aug.column(b)[aug_range.clone()]);
    }
    out.validate_finite().map_err(numerical)?;
    Ok(out)
}

/// Row-local partial raw projections $P_{\mathrm{raw,loc}} = \Phi_{\mathrm{ao,loc}}^\dagger \Psi_{\mathrm{loc}}$
/// (`n_ao x n_bands`) over `aug_range`, returning exact zeros when `aug_range` or `n_bands` is empty.
pub fn partial_raw_projections_rows(
    phi_ao_rows: &ComplexMatrix,
    psi_aug: &ComplexMatrix,
    aug_range: Range<usize>,
) -> Result<ComplexMatrix, HubbardError> {
    if phi_ao_rows.rows() != aug_range.len() {
        return Err(invalid(format!(
            "phi_ao_rows row count {} does not match aug_range len {}",
            phi_ao_rows.rows(),
            aug_range.len()
        )));
    }
    phi_ao_rows.validate_finite().map_err(numerical)?;
    let psi_rows = slice_orbital_rows(psi_aug, aug_range)?;
    let n_ao = phi_ao_rows.cols();
    let n_bands = psi_rows.cols();
    if phi_ao_rows.rows() == 0 || n_ao == 0 || n_bands == 0 {
        return ComplexMatrix::zeros(n_ao, n_bands).map_err(numerical);
    }
    gemm(
        phi_ao_rows,
        MatrixOp::Adjoint,
        &psi_rows,
        MatrixOp::Identity,
    )
    .map_err(numerical)
}

/// Assemble row-local weight matrices [`HubbardWeightMatrices`] on `aug_range` from globally
/// reduced `overlap` (required when `kind == ProjectorKind::OrthoAtomic`) and globally reduced
/// raw projections `raw_projections_per_spin` (`&[(spin, &P_raw_s, per_spin_occs)]`).
#[allow(clippy::too_many_arguments)]
pub fn assemble_weight_matrices_rows(
    phi_ao_rows: &ComplexMatrix,
    aug_range: Range<usize>,
    spin_channels: &[SpinChannelOrbitals<'_>],
    raw_projections_per_spin: &[ComplexMatrix],
    global_overlap: Option<&ComplexMatrix>,
    v: &Occupations,
    hubbard_columns: &[usize],
    kind: ProjectorKind,
    k_index: usize,
) -> Result<HubbardWeightMatrices, HubbardError> {
    let n_rows = aug_range.len();
    let n_ao = phi_ao_rows.cols();
    if phi_ao_rows.rows() != n_rows {
        return Err(invalid("phi_ao_rows row count does not match aug_range"));
    }
    if spin_channels.len() != raw_projections_per_spin.len() {
        return Err(invalid(
            "spin_channels and raw_projections_per_spin lengths must match",
        ));
    }
    validate_hubbard_columns(v, hubbard_columns, n_ao)?;
    phi_ao_rows.validate_finite().map_err(numerical)?;

    let lowdin = match kind {
        ProjectorKind::Atomic => None,
        ProjectorKind::OrthoAtomic => {
            let overlap = global_overlap.ok_or_else(|| {
                invalid("OrthoAtomic weight assembly requires global AO overlap matrix")
            })?;
            Some(LowdinSpectrum::from_overlap(overlap, k_index)?)
        }
    };

    // Orthogonalized full-AO projections c_{nks} = X_k P_raw (or P_raw for Atomic).
    let mut c_per_spin: Vec<ComplexMatrix> = Vec::with_capacity(spin_channels.len());
    for (ch, p_raw) in spin_channels.iter().zip(raw_projections_per_spin) {
        if ch.spin >= v.spins() {
            return Err(invalid(format!(
                "spin index {} out of range for spins={}",
                ch.spin,
                v.spins()
            )));
        }
        if ch.orbitals.cols() != ch.per_spin_occupations.len()
            || p_raw.rows() != n_ao
            || p_raw.cols() != ch.per_spin_occupations.len()
        {
            return Err(invalid(
                "spin channel orbitals or raw projection shape mismatch",
            ));
        }
        if ch
            .per_spin_occupations
            .iter()
            .any(|&f| !f.is_finite() || f < 0.0)
        {
            return Err(invalid(
                "per-spin occupations must be finite and nonnegative",
            ));
        }
        p_raw.validate_finite().map_err(numerical)?;
        let c_s = match &lowdin {
            Some(l) if n_ao > 0 && p_raw.cols() > 0 => {
                gemm(&l.inv_sqrt, MatrixOp::Identity, p_raw, MatrixOp::Identity)
                    .map_err(numerical)?
            }
            _ => p_raw.clone(),
        };
        c_per_spin.push(c_s);
    }

    // Build Y_dir = sum_s Psi_{s,loc} (X_k V^s C_s diag(sigma_s f_{nks}))^H.
    let sigma = v.multiplicity();
    let mut y_dir_rows = ComplexMatrix::zeros(n_rows, n_ao).map_err(numerical)?;
    if n_rows > 0 && n_ao > 0 {
        for (ch, c_s) in spin_channels.iter().zip(&c_per_spin) {
            let n_bands = ch.per_spin_occupations.len();
            if n_bands == 0 {
                continue;
            }
            let v_full = embed_hubbard_potential_full_ao(v, ch.spin, hubbard_columns, n_ao)?;
            let vc =
                gemm(&v_full, MatrixOp::Identity, c_s, MatrixOp::Identity).map_err(numerical)?;
            let mut w_s = match &lowdin {
                Some(l) => gemm(&l.inv_sqrt, MatrixOp::Identity, &vc, MatrixOp::Identity)
                    .map_err(numerical)?,
                None => vc,
            };
            for (b, &f_b) in ch.per_spin_occupations.iter().enumerate() {
                let scale = sigma * f_b;
                for val in w_s.column_mut(b) {
                    *val *= scale;
                }
            }
            let psi_rows = slice_orbital_rows(ch.orbitals, aug_range.clone())?;
            let contrib =
                gemm(&psi_rows, MatrixOp::Identity, &w_s, MatrixOp::Adjoint).map_err(numerical)?;
            for (dst, &src) in y_dir_rows.as_mut_slice().iter_mut().zip(contrib.as_slice()) {
                *dst += src;
            }
        }
    }

    let (lowdin_m, y_total_rows) = match &lowdin {
        None => (None, y_dir_rows.clone()),
        Some(l) => {
            let proj_refs: Vec<(usize, &ComplexMatrix, &[f64])> = spin_channels
                .iter()
                .zip(&c_per_spin)
                .map(|(ch, c_s)| (ch.spin, c_s, ch.per_spin_occupations))
                .collect();
            let a_k = build_non_hermitian_a_matrix(&proj_refs, v, hubbard_columns, n_ao)?;
            let m_k = lowdin_adjoint_matrix(l, &a_k)?;
            let mut y_tot = y_dir_rows.clone();
            if n_rows > 0 && n_ao > 0 {
                let phi_m = gemm(phi_ao_rows, MatrixOp::Identity, &m_k, MatrixOp::Identity)
                    .map_err(numerical)?;
                for (dst, &pm) in y_tot.as_mut_slice().iter_mut().zip(phi_m.as_slice()) {
                    *dst += 2.0 * pm;
                }
            }
            (Some(m_k), y_tot)
        }
    };

    y_dir_rows.validate_finite().map_err(numerical)?;
    y_total_rows.validate_finite().map_err(numerical)?;
    Ok(HubbardWeightMatrices {
        y_dir_rows,
        lowdin_m,
        y_total_rows,
        lowdin,
    })
}

/// Row-local partial force contraction on `aug_range` (force sign $F_{J\alpha} = -\partial E_U / \partial R_{J\alpha}$):
///
/// $$F_{J\alpha}^{\mathrm{loc}} = -2 w_k \sum_{\mu:\, I(\mu) = J} \sum_{g \in \mathrm{aug\_range}}
///   \operatorname{Re}\!\left[ (Y_{\mathrm{tot}})_{g,\mu}^* (-i q_{g,\alpha}) \Phi_{\mathrm{ao}}(g,\mu) \right].$$
pub fn contract_forces_partial_rows(
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    phi_ao_rows: &ComplexMatrix,
    y_total_rows: &ComplexMatrix,
    channels: &[AoChannel<'_>],
    n_atoms: usize,
    weight_k: f64,
) -> Result<Vec<[f64; 3]>, HubbardError> {
    validate_range(basis, &aug_range)?;
    if !weight_k.is_finite() || weight_k < 0.0 {
        return Err(invalid("weight_k must be finite and nonnegative"));
    }
    let n_rows = aug_range.len();
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    if phi_ao_rows.rows() != n_rows
        || phi_ao_rows.cols() != n_ao
        || y_total_rows.rows() != n_rows
        || y_total_rows.cols() != n_ao
    {
        return Err(invalid("contract_forces_partial_rows shape mismatch"));
    }
    if channels.iter().any(|c| c.atom >= n_atoms) {
        return Err(invalid("AO channel atom index >= n_atoms"));
    }
    let mut forces = vec![[0.0_f64; 3]; n_atoms];
    if n_rows == 0 || n_ao == 0 || weight_k == 0.0 {
        return Ok(forces);
    }
    let momenta = &basis.momenta()[aug_range];
    let scale = -2.0 * weight_k;
    let mut col = 0usize;
    for c in channels {
        let width = 2 * c.l + 1;
        let f_atom = &mut forces[c.atom];
        for k in 0..width {
            let phi_col = phi_ao_rows.column(col + k);
            let y_col = y_total_rows.column(col + k);
            for (ig, g) in momenta.iter().enumerate() {
                // Re[y^* (-i q_a) phi] = q_a * Im[y^* phi]
                let im_prod = (y_col[ig].conj() * phi_col[ig]).im;
                f_atom[0] += scale * g.cartesian[0] * im_prod;
                f_atom[1] += scale * g.cartesian[1] * im_prod;
                f_atom[2] += scale * g.cartesian[2] * im_prod;
            }
        }
        col += width;
    }
    if forces.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("non-finite partial Hubbard force"));
    }
    Ok(forces)
}

/// Row-local partial frozen-Miller stress contraction on `aug_range`
/// (tensile-positive sign $\sigma_{\alpha\beta} = +\frac{1}{\Omega} \partial E_U / \partial \varepsilon_{\alpha\beta}$):
///
/// $$\sigma_{\alpha\beta}^{\mathrm{loc}} = +\frac{2 w_k}{\Omega} \sum_{\mu} \sum_{g \in \mathrm{aug\_range}}
///   \operatorname{Re}\!\left[(Y_{\mathrm{tot}})_{g,\mu}^* \left(
///     -\frac{1}{2}\delta_{\alpha\beta}\Phi_{\mathrm{ao}}(g,\mu)
///     - \frac{1}{2}\left(q_{g,\alpha} D_\beta(g,\mu) + q_{g,\beta} D_\alpha(g,\mu)\right)
///   \right)\right].$$
pub fn contract_stress_partial_rows(
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    volume_bohr3: f64,
    phi_ao_rows: &ComplexMatrix,
    d_phi_dq_rows: &[ComplexMatrix; 3],
    y_total_rows: &ComplexMatrix,
    weight_k: f64,
) -> Result<[[f64; 3]; 3], HubbardError> {
    validate_range(basis, &aug_range)?;
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(invalid("volume must be finite and positive"));
    }
    if !weight_k.is_finite() || weight_k < 0.0 {
        return Err(invalid("weight_k must be finite and nonnegative"));
    }
    let n_rows = aug_range.len();
    let n_ao = phi_ao_rows.cols();
    if phi_ao_rows.rows() != n_rows
        || y_total_rows.rows() != n_rows
        || y_total_rows.cols() != n_ao
        || d_phi_dq_rows
            .iter()
            .any(|m| m.rows() != n_rows || m.cols() != n_ao)
    {
        return Err(invalid("contract_stress_partial_rows shape mismatch"));
    }
    let mut stress = [[0.0_f64; 3]; 3];
    if n_rows == 0 || n_ao == 0 || weight_k == 0.0 {
        return Ok(stress);
    }
    let momenta = &basis.momenta()[aug_range];
    let pref = 2.0 * weight_k / volume_bohr3;
    let mut raw = [[0.0_f64; 3]; 3];
    let mut vol_term = 0.0_f64;
    for col in 0..n_ao {
        let phi_col = phi_ao_rows.column(col);
        let y_col = y_total_rows.column(col);
        let d0 = d_phi_dq_rows[0].column(col);
        let d1 = d_phi_dq_rows[1].column(col);
        let d2 = d_phi_dq_rows[2].column(col);
        for (ig, g) in momenta.iter().enumerate() {
            let yc = y_col[ig].conj();
            vol_term += (yc * phi_col[ig]).re;
            if g.norm_squared == 0.0 {
                continue;
            }
            let r0 = (yc * d0[ig]).re;
            let r1 = (yc * d1[ig]).re;
            let r2 = (yc * d2[ig]).re;
            let q = g.cartesian;
            raw[0][0] += q[0] * r0;
            raw[0][1] += q[0] * r1;
            raw[0][2] += q[0] * r2;
            raw[1][0] += q[1] * r0;
            raw[1][1] += q[1] * r1;
            raw[1][2] += q[1] * r2;
            raw[2][0] += q[2] * r0;
            raw[2][1] += q[2] * r1;
            raw[2][2] += q[2] * r2;
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            let sym_q = -0.5 * (raw[a][b] + raw[b][a]);
            let diag = if a == b { -0.5 * vol_term } else { 0.0 };
            stress[a][b] = pref * (diag + sym_q);
        }
    }
    if stress.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("non-finite partial Hubbard stress"));
    }
    Ok(stress)
}

fn agree_hubbard_result<K: Collective, T>(
    comm: &K,
    local: Result<T, HubbardError>,
    context: &'static str,
) -> Result<T, HubbardError> {
    if comm.size() <= 1 {
        return local;
    }
    let mut err_count = [0.0_f64];
    comm.tree_sum_f64(&[f64::from(local.is_err())], &mut err_count)
        .map_err(|e| numerical(format!("{context} error agreement: {e}")))?;
    match local {
        Err(e) => Err(e),
        Ok(_) if err_count[0] != 0.0 => Err(numerical(format!("{context} failed on another rank"))),
        Ok(val) => Ok(val),
    }
}

fn sum_complex_matrix<K: Collective>(
    comm: &K,
    local: &ComplexMatrix,
    context: &'static str,
) -> Result<ComplexMatrix, HubbardError> {
    if comm.size() <= 1 {
        return Ok(local.clone());
    }
    let n = local.as_slice().len();
    if n == 0 {
        return Ok(local.clone());
    }
    let mut send = Vec::with_capacity(2 * n);
    for z in local.as_slice() {
        send.push(z.re);
        send.push(z.im);
    }
    let mut recv = vec![0.0_f64; 2 * n];
    comm.tree_sum_f64(&send, &mut recv)
        .map_err(|e| numerical(format!("{context}: {e}")))?;
    let data: Vec<Complex64> = recv
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Complex64::new(re, im))
        .collect();
    ComplexMatrix::new(local.rows(), local.cols(), data).map_err(numerical)
}

#[allow(clippy::too_many_arguments)]
fn prepare_distributed_weights<K: Collective>(
    comm: &K,
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    hubbard_columns: &[usize],
    kind: ProjectorKind,
    rule: RadialEvenRule,
    v: &Occupations,
    spin_channels: &[SpinChannelOrbitals<'_>],
    k_index: usize,
) -> Result<(ComplexMatrix, HubbardWeightMatrices), HubbardError> {
    let local_setup =
        (|| -> Result<(ComplexMatrix, Option<ComplexMatrix>, Vec<ComplexMatrix>), HubbardError> {
            validate_range(basis, &aug_range)?;
            let n_aug = basis.momenta().len();
            let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
            validate_hubbard_columns(v, hubbard_columns, n_ao)?;
            for ch in spin_channels {
                if ch.orbitals.rows() != n_aug {
                    return Err(invalid(format!(
                        "spin channel orbitals rows {} != basis n_aug {n_aug}",
                        ch.orbitals.rows()
                    )));
                }
            }
            let phi_ao_rows = atomic_orbital_columns_rows(
                basis,
                aug_range.clone(),
                volume_bohr3,
                channels,
                rule,
            )?;
            let local_o = match kind {
                ProjectorKind::Atomic => None,
                ProjectorKind::OrthoAtomic => Some(partial_overlap_rows(&phi_ao_rows)?),
            };
            let mut local_projs = Vec::with_capacity(spin_channels.len());
            for ch in spin_channels {
                local_projs.push(partial_raw_projections_rows(
                    &phi_ao_rows,
                    ch.orbitals,
                    aug_range.clone(),
                )?);
            }
            Ok((phi_ao_rows, local_o, local_projs))
        })();
    let (phi_ao_rows, local_o, local_projs) = agree_hubbard_result(
        comm,
        local_setup,
        "hubbard projector derivative local setup",
    )?;

    let global_o = match local_o {
        Some(o_loc) => Some(sum_complex_matrix(
            comm,
            &o_loc,
            "hubbard projector AO overlap reduction",
        )?),
        None => None,
    };
    let mut global_projs = Vec::with_capacity(local_projs.len());
    for p_loc in &local_projs {
        global_projs.push(sum_complex_matrix(
            comm,
            p_loc,
            "hubbard projector raw projection reduction",
        )?);
    }

    let weights = assemble_weight_matrices_rows(
        &phi_ao_rows,
        aug_range,
        spin_channels,
        &global_projs,
        global_o.as_ref(),
        v,
        hubbard_columns,
        kind,
        k_index,
    )?;
    Ok((phi_ao_rows, weights))
}

/// MPI-distributed Hubbard projector ionic forces $F_{J\alpha} = -\partial E_U^{(A1)+(A2)} / \partial R_{J\alpha}$
/// (Ha/Bohr) at one k-point, split over `aug_range` rows per rank with `tree_sum_f64` reductions.
///
/// Handles both [`ProjectorKind::Atomic`] and [`ProjectorKind::OrthoAtomic`] (exact full-AO-manifold
/// Hermitianized Loewdin adjoint), unpolarized (`spins == 1`) and collinear (`spins == 2`).
#[allow(clippy::too_many_arguments)]
pub fn hubbard_projector_forces_at_k_distributed<K: Collective>(
    comm: &K,
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    hubbard_columns: &[usize],
    kind: ProjectorKind,
    rule: RadialEvenRule,
    v: &Occupations,
    spin_channels: &[SpinChannelOrbitals<'_>],
    n_atoms: usize,
    weight_k: f64,
    k_index: usize,
) -> Result<Vec<[f64; 3]>, HubbardError> {
    let (phi_ao_rows, weights) = prepare_distributed_weights(
        comm,
        basis,
        aug_range.clone(),
        volume_bohr3,
        channels,
        hubbard_columns,
        kind,
        rule,
        v,
        spin_channels,
        k_index,
    )?;
    let local_forces = agree_hubbard_result(
        comm,
        contract_forces_partial_rows(
            basis,
            aug_range,
            &phi_ao_rows,
            &weights.y_total_rows,
            channels,
            n_atoms,
            weight_k,
        ),
        "hubbard projector partial force contraction",
    )?;
    if comm.size() <= 1 || n_atoms == 0 {
        return Ok(local_forces);
    }
    let send: Vec<f64> = local_forces.iter().flatten().copied().collect();
    let mut recv = vec![0.0_f64; send.len()];
    comm.tree_sum_f64(&send, &mut recv)
        .map_err(|e| numerical(format!("hubbard projector force reduction: {e}")))?;
    Ok(recv.as_chunks::<3>().0.to_vec())
}

/// Serial Hubbard projector ionic forces $F_{J\alpha} = -\partial E_U^{(A1)+(A2)} / \partial R_{J\alpha}$
/// (Ha/Bohr) at one k-point on the full augmentation sphere `basis`.
#[allow(clippy::too_many_arguments)]
pub fn hubbard_projector_forces_at_k(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    hubbard_columns: &[usize],
    kind: ProjectorKind,
    rule: RadialEvenRule,
    v: &Occupations,
    spin_channels: &[SpinChannelOrbitals<'_>],
    n_atoms: usize,
    weight_k: f64,
    k_index: usize,
) -> Result<Vec<[f64; 3]>, HubbardError> {
    let aug_range = 0..basis.momenta().len();
    let n_aug = aug_range.len();
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    validate_hubbard_columns(v, hubbard_columns, n_ao)?;
    for ch in spin_channels {
        if ch.orbitals.rows() != n_aug {
            return Err(invalid(format!(
                "spin channel orbitals rows {} != basis n_aug {n_aug}",
                ch.orbitals.rows()
            )));
        }
    }
    let phi_ao =
        atomic_orbital_columns_rows(basis, aug_range.clone(), volume_bohr3, channels, rule)?;
    let overlap = match kind {
        ProjectorKind::Atomic => None,
        ProjectorKind::OrthoAtomic => Some(partial_overlap_rows(&phi_ao)?),
    };
    let mut raw_projs = Vec::with_capacity(spin_channels.len());
    for ch in spin_channels {
        raw_projs.push(partial_raw_projections_rows(
            &phi_ao,
            ch.orbitals,
            aug_range.clone(),
        )?);
    }
    let weights = assemble_weight_matrices_rows(
        &phi_ao,
        aug_range.clone(),
        spin_channels,
        &raw_projs,
        overlap.as_ref(),
        v,
        hubbard_columns,
        kind,
        k_index,
    )?;
    contract_forces_partial_rows(
        basis,
        aug_range,
        &phi_ao,
        &weights.y_total_rows,
        channels,
        n_atoms,
        weight_k,
    )
}

/// MPI-distributed Hubbard projector frozen-Miller stress tensor
/// $\sigma_{\alpha\beta} = +\frac{1}{\Omega}\partial E_U^{(A1)+(A2)} / \partial \varepsilon_{\alpha\beta}$
/// (tensile-positive Ha/Bohr$^3$) at one k-point, split over `aug_range` rows per rank.
#[allow(clippy::too_many_arguments)]
pub fn hubbard_projector_stress_at_k_distributed<K: Collective>(
    comm: &K,
    basis: &PlaneWaveBasis,
    aug_range: Range<usize>,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    hubbard_columns: &[usize],
    kind: ProjectorKind,
    rule: RadialEvenRule,
    v: &Occupations,
    spin_channels: &[SpinChannelOrbitals<'_>],
    weight_k: f64,
    k_index: usize,
) -> Result<[[f64; 3]; 3], HubbardError> {
    let (phi_ao_rows, weights) = prepare_distributed_weights(
        comm,
        basis,
        aug_range.clone(),
        volume_bohr3,
        channels,
        hubbard_columns,
        kind,
        rule,
        v,
        spin_channels,
        k_index,
    )?;
    let local_stress = agree_hubbard_result(
        comm,
        (|| -> Result<[[f64; 3]; 3], HubbardError> {
            let d_phi_dq_rows = atomic_orbital_momentum_gradients_rows(
                basis,
                aug_range.clone(),
                volume_bohr3,
                channels,
                rule,
            )?;
            contract_stress_partial_rows(
                basis,
                aug_range,
                volume_bohr3,
                &phi_ao_rows,
                &d_phi_dq_rows,
                &weights.y_total_rows,
                weight_k,
            )
        })(),
        "hubbard projector partial stress contraction",
    )?;
    if comm.size() <= 1 {
        return Ok(local_stress);
    }
    let send: Vec<f64> = local_stress.iter().flatten().copied().collect();
    let mut recv = vec![0.0_f64; 9];
    comm.tree_sum_f64(&send, &mut recv)
        .map_err(|e| numerical(format!("hubbard projector stress reduction: {e}")))?;
    let mut out = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            out[a][b] = recv[a * 3 + b];
        }
    }
    Ok(out)
}

/// Serial Hubbard projector frozen-Miller stress tensor
/// $\sigma_{\alpha\beta} = +\frac{1}{\Omega}\partial E_U^{(A1)+(A2)} / \partial \varepsilon_{\alpha\beta}$
/// (tensile-positive Ha/Bohr$^3$) at one k-point on the full augmentation sphere `basis`.
#[allow(clippy::too_many_arguments)]
pub fn hubbard_projector_stress_at_k(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    hubbard_columns: &[usize],
    kind: ProjectorKind,
    rule: RadialEvenRule,
    v: &Occupations,
    spin_channels: &[SpinChannelOrbitals<'_>],
    weight_k: f64,
    k_index: usize,
) -> Result<[[f64; 3]; 3], HubbardError> {
    let aug_range = 0..basis.momenta().len();
    let n_aug = aug_range.len();
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    validate_hubbard_columns(v, hubbard_columns, n_ao)?;
    for ch in spin_channels {
        if ch.orbitals.rows() != n_aug {
            return Err(invalid(format!(
                "spin channel orbitals rows {} != basis n_aug {n_aug}",
                ch.orbitals.rows()
            )));
        }
    }
    let phi_ao =
        atomic_orbital_columns_rows(basis, aug_range.clone(), volume_bohr3, channels, rule)?;
    let overlap = match kind {
        ProjectorKind::Atomic => None,
        ProjectorKind::OrthoAtomic => Some(partial_overlap_rows(&phi_ao)?),
    };
    let mut raw_projs = Vec::with_capacity(spin_channels.len());
    for ch in spin_channels {
        raw_projs.push(partial_raw_projections_rows(
            &phi_ao,
            ch.orbitals,
            aug_range.clone(),
        )?);
    }
    let weights = assemble_weight_matrices_rows(
        &phi_ao,
        aug_range.clone(),
        spin_channels,
        &raw_projs,
        overlap.as_ref(),
        v,
        hubbard_columns,
        kind,
        k_index,
    )?;
    let d_phi_dq = atomic_orbital_momentum_gradients_rows(
        basis,
        aug_range.clone(),
        volume_bohr3,
        channels,
        rule,
    )?;
    contract_stress_partial_rows(
        basis,
        aug_range,
        volume_bohr3,
        &phi_ao,
        &d_phi_dq,
        &weights.y_total_rows,
        weight_k,
    )
}
