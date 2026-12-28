//! Stage 4A: Non-orthogonal localized-basis (`S(R) != I`) generalized NEGF
//! coherent two-terminal transport (issue #222,
//! `docs/research/negf-phase4ab-design.md`, ADR 0017 & ADR 0072).
//!
//! # Scientific Honesty Boundary
//! Every result carries [`NONORTHO_MODEL_TAG`] = `"nonorthogonal_fixed_h_caroli_negf"`:
//! coherent, fixed-Hamiltonian, non-orthogonal two-terminal Caroli transmission
//! with exact generalized surface decimation, Bloch SPD overlap validation,
//! real-space `(H(R), S(R))` principal-layer packing (single `1/g(R)` applied
//! once to both `H` and `S`), and Löwdin / general invertible congruence
//! reduction. No self-consistent electrostatics, file I/O, `serde`, or logging
//! live in this crate (ADR 0017).
//!
//! # Critical Complex-`z` Sign Contract (`docs/research/negf-phase4ab-design.md` §2.2)
//! For retarded complex energy `z = E + i eta` (`eta > 0`), the block-tridiagonal
//! operator `K(z) = z S - H` has blocks
//! `K_00(z) = z S_00 - H_00`, `K_01(z) = z S_01 - H_01`, and
//! `K_10(z) = z S_01^H - H_01^H`. Because `K_10(z) != K_01(z)^H` whenever
//! `S_01 != 0` and `eta > 0`, generalized surface decimation maintains `alpha`
//! and `beta` as independent non-adjoint matrices, and lead self-energies use
//! `+z` on both coupling factors:
//! - `Sigma_L(z) = (z S_LD^H - V_LD^H) g_L(z) (z S_LD - V_LD)`
//! - `Sigma_R(z) = (z S_DR - V_DR) g_R(z) (z S_DR^H - V_DR^H)`
//! - `G^R(z) = (z S_D - H_D - Sigma_L(z) - Sigma_R(z))^-1`
//! - `T(E) = Re Tr[Gamma_L(z) G^R(z) Gamma_R(z) G^A(z)]` (no extra `S_D` factor).

use crate::greens::{
    self, DecimationSettings, GreensError, RetardedEnergy, adjoint, broadening, checked_inverse,
    frobenius, hermitian_eigenvalues, is_finite, min_hermitian_eigenvalue, spectral, trace,
};
use crate::principal_layer::{HoppingBlock, PrincipalLayerError, TransportAxis, TransverseMesh};
use crate::two_terminal::{Lead, TwoTerminalSystem};
use faer::{Mat, Side};
use num_complex::Complex64 as C64;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Mandatory model provenance tag for Stage 4A non-orthogonal NEGF.
pub const NONORTHO_MODEL_TAG: &str = "nonorthogonal_fixed_h_caroli_negf";

/// Default relative Hermiticity tolerance for `H` and `S` blocks.
pub const DEFAULT_HERMITICITY_TOL: f64 = 1e-12;

/// Default minimum eigenvalue floor `tau_S` for strict SPD validation of `S(k)` and `S_D`.
pub const DEFAULT_OVERLAP_SPD_TOL: f64 = 1e-8;

/// Default uniform 1D Bloch grid count `N_k` for lead overlap SPD validation.
pub const DEFAULT_BLOCH_SPD_SAMPLES: usize = 64;

/// Default sampling density for the independent unfolded generalized Bloch channel counter.
pub const DEFAULT_BLOCH_CHANNEL_SAMPLES: usize = 2048;

/// Default surface Dyson residual gate for generalized surface Green functions.
pub const DEFAULT_DYSON_TOL: f64 = 1e-8;

/// Typed fail-closed errors for Stage 4A non-orthogonal NEGF.
#[derive(Clone, Debug, PartialEq)]
pub enum NonOrthoError {
    /// Zero orbitals or zero hopping blocks.
    Empty { what: &'static str },
    /// Matrix dimensions do not agree.
    Shape {
        what: &'static str,
        expected: (usize, usize),
        found: (usize, usize),
    },
    /// Non-finite number in input matrix, energy, wavevector, or parameter.
    NonFinite {
        what: &'static str,
        r: Option<[i32; 3]>,
    },
    /// Matrix or real-space pair violates Hermiticity beyond `tolerance`.
    NotHermitian {
        what: &'static str,
        r: Option<[i32; 3]>,
        relative_deviation: f64,
        tolerance: f64,
    },
    /// Overlap matrix fails strict positive-definiteness (`min_eigenvalue <= tolerance`).
    OverlapNotPositiveDefinite {
        what: &'static str,
        k_point: Option<[f64; 3]>,
        min_eigenvalue: f64,
        tolerance: f64,
    },
    /// Duplicate lattice displacement vector `R`.
    DuplicateVector { what: &'static str, r: [i32; 3] },
    /// Lattice vector cannot be negated without `i32` overflow.
    VectorOverflow { r: [i32; 3] },
    /// Wigner-Seitz degeneracy `g(R)` must be `>= 1`.
    ZeroDegeneracy { r: [i32; 3] },
    /// Input contains `R` without its Hermiticity partner `-R`.
    MissingConjugatePartner {
        what: &'static str,
        r: [i32; 3],
        missing: [i32; 3],
    },
    /// Degeneracy mismatch between `R` and `-R` or between `H(R)` and `S(R)`.
    DegeneracyMismatch { r: [i32; 3], g_a: usize, g_b: usize },
    /// Invalid tolerance or solver parameter.
    InvalidParameter { what: &'static str, value: f64 },
    /// Invalid operation precondition (e.g., requesting finite-block Löwdin reduction
    /// when inter-block overlap `S01` / `S_LD` / `S_DR` is nonzero).
    UnsupportedOperation { reason: &'static str },
    /// Invalid transverse `k_perp` mesh.
    InvalidKMesh { reason: &'static str },
    /// Empty energy grid.
    EmptyEnergyGrid,
    /// Generalized surface Dyson residual exceeded `tolerance`.
    DysonResidualExceeded {
        side: &'static str,
        residual: f64,
        tolerance: f64,
    },
    /// Underlying Phase 1 Green-function error.
    Greens(GreensError),
    /// Underlying Phase 2a principal-layer error.
    PrincipalLayer(PrincipalLayerError),
}

impl std::fmt::Display for NonOrthoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for NonOrthoError {}

impl From<GreensError> for NonOrthoError {
    fn from(value: GreensError) -> Self {
        Self::Greens(value)
    }
}

impl From<PrincipalLayerError> for NonOrthoError {
    fn from(value: PrincipalLayerError) -> Self {
        Self::PrincipalLayer(value)
    }
}

/// Surface Green function method for Stage 4A non-orthogonal leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonOrthoSurfaceMethod {
    /// Try generalized Bloch modes first when `K_out(z)` is invertible,
    /// falling back to generalized Lopez Sancho–Rubio decimation if needed.
    Auto,
    /// Generalized companion-matrix Bloch modes only (requires invertible `K_out(z)`).
    Modes,
    /// Generalized asymmetric Lopez Sancho–Rubio decimation only.
    Decimation,
}

/// Solver settings for Stage 4A non-orthogonal NEGF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonOrthoSolverSettings {
    /// Positive imaginary broadening `eta > 0` (`z = E + i eta`).
    pub eta: f64,
    /// Generalized Lopez Sancho–Rubio decimation parameters.
    pub decimation: DecimationSettings,
    /// Surface Green function solver strategy (default [`NonOrthoSurfaceMethod::Auto`]).
    pub surface_method: NonOrthoSurfaceMethod,
    /// Relative Hermiticity tolerance for `H` and `S` blocks.
    pub hermiticity_tol: f64,
    /// Minimum eigenvalue threshold `tau_S > 0` for strict overlap SPD validation.
    pub overlap_spd_tol: f64,
    /// Uniform 1D Bloch sampling points `N_k >= 2` for lead SPD certification.
    pub bloch_spd_samples: usize,
    /// Fail-closed gate on the generalized surface Dyson residual.
    pub dyson_tol: f64,
}

impl Default for NonOrthoSolverSettings {
    fn default() -> Self {
        Self {
            eta: 1e-9,
            decimation: DecimationSettings {
                tol: 1e-13,
                max_steps: 200,
                solve_residual_tol: 1e-9,
            },
            surface_method: NonOrthoSurfaceMethod::Auto,
            hermiticity_tol: DEFAULT_HERMITICITY_TOL,
            overlap_spd_tol: DEFAULT_OVERLAP_SPD_TOL,
            bloch_spd_samples: DEFAULT_BLOCH_SPD_SAMPLES,
            dyson_tol: DEFAULT_DYSON_TOL,
        }
    }
}

impl NonOrthoSolverSettings {
    /// Validate all numerical tolerances and parameters fail-closed.
    pub fn validate(&self) -> Result<(), NonOrthoError> {
        RetardedEnergy::new(0.0, self.eta)?;
        for (what, value) in [
            ("decimation.tol", self.decimation.tol),
            (
                "decimation.solve_residual_tol",
                self.decimation.solve_residual_tol,
            ),
            ("hermiticity_tol", self.hermiticity_tol),
            ("overlap_spd_tol", self.overlap_spd_tol),
            ("dyson_tol", self.dyson_tol),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(NonOrthoError::InvalidParameter { what, value });
            }
        }
        if self.decimation.max_steps == 0 {
            return Err(NonOrthoError::InvalidParameter {
                what: "decimation.max_steps",
                value: 0.0,
            });
        }
        if self.bloch_spd_samples < 2 {
            return Err(NonOrthoError::InvalidParameter {
                what: "bloch_spd_samples",
                value: self.bloch_spd_samples as f64,
            });
        }
        Ok(())
    }
}

/// Semi-infinite periodic non-orthogonal lead with on-site `(H00, S00)` and
/// rightward inter-cell `(H01, S01) = (<m|H|m+1>, <m|S|m+1>)`.
#[derive(Clone, Debug)]
pub struct NonOrthoLead {
    pub h00: Mat<C64>,
    pub h01: Mat<C64>,
    pub s00: Mat<C64>,
    pub s01: Mat<C64>,
}

impl NonOrthoLead {
    /// Construct a non-orthogonal lead from an orthonormal lead (`S00 = I`, `S01 = 0`).
    pub fn from_orthonormal(lead: &Lead) -> Self {
        let n = lead.h00.nrows();
        Self {
            h00: lead.h00.clone(),
            h01: lead.h01.clone(),
            s00: Mat::<C64>::identity(n, n),
            s01: Mat::<C64>::zeros(n, n),
        }
    }

    /// Number of orbitals per principal layer.
    pub fn dim(&self) -> usize {
        self.h00.nrows()
    }

    /// Bloch Hamiltonian `H(k_t) = H00 + H01 exp(+i k_t) + H01^H exp(-i k_t)`
    /// for phase `k_t` in radians.
    pub fn bloch_hamiltonian(&self, k_t_rad: f64) -> Mat<C64> {
        let phase_p = C64::from_polar(1.0, k_t_rad);
        let phase_m = phase_p.conj();
        let h10 = adjoint(&self.h01);
        Mat::from_fn(self.h00.nrows(), self.h00.ncols(), |i, j| {
            self.h00[(i, j)] + phase_p * self.h01[(i, j)] + phase_m * h10[(i, j)]
        })
    }

    /// Bloch overlap `S(k_t) = S00 + S01 exp(+i k_t) + S01^H exp(-i k_t)`
    /// for phase `k_t` in radians.
    pub fn bloch_overlap(&self, k_t_rad: f64) -> Mat<C64> {
        let phase_p = C64::from_polar(1.0, k_t_rad);
        let phase_m = phase_p.conj();
        let s10 = adjoint(&self.s01);
        Mat::from_fn(self.s00.nrows(), self.s00.ncols(), |i, j| {
            self.s00[(i, j)] + phase_p * self.s01[(i, j)] + phase_m * s10[(i, j)]
        })
    }

    /// Generalized Bloch eigenvalues of `H(k_t) v = E S(k_t) v` (sorted ascending).
    pub fn bloch_eigenvalues(
        &self,
        k_t_rad: f64,
        settings: &NonOrthoSolverSettings,
    ) -> Result<Vec<f64>, NonOrthoError> {
        let h_k = self.bloch_hamiltonian(k_t_rad);
        let s_k = self.bloch_overlap(k_t_rad);
        generalized_hermitian_eigenvalues(
            &h_k,
            &s_k,
            settings.overlap_spd_tol,
            settings.hermiticity_tol,
            "lead Bloch pair",
        )
    }

    /// Fail-closed validation of shapes, finiteness, Hermiticity, `S00 > tau_S I`,
    /// and Bloch overlap `S(k_t) > tau_S I` across `k_t in {0, pi}` and the
    /// uniform `bloch_spd_samples` grid. Returns the minimum Bloch overlap eigenvalue.
    pub fn validate(
        &self,
        settings: &NonOrthoSolverSettings,
        label: &'static str,
    ) -> Result<f64, NonOrthoError> {
        settings.validate()?;
        let n = self.h00.nrows();
        if n == 0 {
            return Err(NonOrthoError::Empty { what: label });
        }
        check_matrix_shape("lead h00", &self.h00, n, n)?;
        check_matrix_shape("lead h01", &self.h01, n, n)?;
        check_matrix_shape("lead s00", &self.s00, n, n)?;
        check_matrix_shape("lead s01", &self.s01, n, n)?;
        check_matrix_hermitian("lead h00", &self.h00, settings.hermiticity_tol, None)?;
        check_matrix_hermitian("lead s00", &self.s00, settings.hermiticity_tol, None)?;

        let min_s00 = min_hermitian_eigenvalue(&self.s00)?;
        if !min_s00.is_finite() || min_s00 <= settings.overlap_spd_tol {
            return Err(NonOrthoError::OverlapNotPositiveDefinite {
                what: label,
                k_point: None,
                min_eigenvalue: min_s00,
                tolerance: settings.overlap_spd_tol,
            });
        }

        let mut min_bloch = min_s00;
        let nk = settings.bloch_spd_samples;
        // Check exact k_t = 0 and k_t = pi explicitly plus uniform [0, 2*pi).
        let mut phases = Vec::with_capacity(nk + 2);
        phases.push(0.0);
        phases.push(std::f64::consts::PI);
        for m in 0..nk {
            phases.push(TAU * (m as f64) / (nk as f64));
        }
        for k_rad in phases {
            let s_k = self.bloch_overlap(k_rad);
            let min_ev = min_hermitian_eigenvalue(&s_k)?;
            if !min_ev.is_finite() || min_ev <= settings.overlap_spd_tol {
                return Err(NonOrthoError::OverlapNotPositiveDefinite {
                    what: label,
                    k_point: Some([k_rad / TAU, 0.0, 0.0]),
                    min_eigenvalue: min_ev,
                    tolerance: settings.overlap_spd_tol,
                });
            }
            if min_ev < min_bloch {
                min_bloch = min_ev;
            }
        }
        Ok(min_bloch)
    }
}

/// Non-orthogonal two-terminal device coupled to left and right semi-infinite leads.
#[derive(Clone, Debug)]
pub struct NonOrthoSystem {
    pub device_h: Mat<C64>,
    pub device_s: Mat<C64>,
    pub left: NonOrthoLead,
    /// `<-1|H|D>`, shape `(n_L, N_D)`.
    pub v_ld_h: Mat<C64>,
    /// `<-1|S|D>`, shape `(n_L, N_D)`.
    pub v_ld_s: Mat<C64>,
    pub right: NonOrthoLead,
    /// `<D|H|1>`, shape `(N_D, n_R)`.
    pub v_dr_h: Mat<C64>,
    /// `<D|S|1>`, shape `(N_D, n_R)`.
    pub v_dr_s: Mat<C64>,
    /// Unit label propagated to results (solver is unit-agnostic).
    pub energy_unit: String,
}

impl NonOrthoSystem {
    /// Lift an orthonormal Phase 1 [`TwoTerminalSystem`] into a [`NonOrthoSystem`]
    /// with identity on-site overlap and zero inter-block overlap.
    pub fn from_orthonormal(sys: &TwoTerminalSystem) -> Self {
        let nd = sys.device.nrows();
        let nl = sys.left.h00.nrows();
        let nr = sys.right.h00.nrows();
        Self {
            device_h: sys.device.clone(),
            device_s: Mat::<C64>::identity(nd, nd),
            left: NonOrthoLead::from_orthonormal(&sys.left),
            v_ld_h: sys.v_left_device.clone(),
            v_ld_s: Mat::<C64>::zeros(nl, nd),
            right: NonOrthoLead::from_orthonormal(&sys.right),
            v_dr_h: sys.v_device_right.clone(),
            v_dr_s: Mat::<C64>::zeros(nd, nr),
            energy_unit: sys.energy_unit.clone(),
        }
    }

    /// Fail-closed validation of all blocks, Hermiticity, device SPD overlap,
    /// and both leads' Bloch SPD overlap.
    pub fn validate(&self, settings: &NonOrthoSolverSettings) -> Result<(), NonOrthoError> {
        settings.validate()?;
        let nd = self.device_h.nrows();
        if nd == 0 {
            return Err(NonOrthoError::Empty { what: "device_h" });
        }
        let nl = self.left.dim();
        let nr = self.right.dim();
        self.left.validate(settings, "left lead")?;
        self.right.validate(settings, "right lead")?;
        check_matrix_shape("device_h", &self.device_h, nd, nd)?;
        check_matrix_shape("device_s", &self.device_s, nd, nd)?;
        check_matrix_shape("v_ld_h", &self.v_ld_h, nl, nd)?;
        check_matrix_shape("v_ld_s", &self.v_ld_s, nl, nd)?;
        check_matrix_shape("v_dr_h", &self.v_dr_h, nd, nr)?;
        check_matrix_shape("v_dr_s", &self.v_dr_s, nd, nr)?;
        check_matrix_hermitian("device_h", &self.device_h, settings.hermiticity_tol, None)?;
        check_matrix_hermitian("device_s", &self.device_s, settings.hermiticity_tol, None)?;
        let min_sd = min_hermitian_eigenvalue(&self.device_s)?;
        if !min_sd.is_finite() || min_sd <= settings.overlap_spd_tol {
            return Err(NonOrthoError::OverlapNotPositiveDefinite {
                what: "device_s",
                k_point: None,
                min_eigenvalue: min_sd,
                tolerance: settings.overlap_spd_tol,
            });
        }
        Ok(())
    }
}

/// Outcome of a generalized non-orthogonal surface decimation.
#[derive(Clone, Debug)]
pub struct NonOrthoSurfaceGreen {
    pub g: Mat<C64>,
    pub steps: usize,
    pub remaining_ratio: f64,
    pub dyson_residual: f64,
}

/// Result of a generalized non-orthogonal Caroli transmission evaluation at one energy.
#[derive(Clone, Debug)]
pub struct NonOrthoTransmissionPoint {
    /// Always [`NONORTHO_MODEL_TAG`] = `"nonorthogonal_fixed_h_caroli_negf"`.
    pub model: &'static str,
    pub energy: f64,
    /// `Re Tr[Gamma_L G^R Gamma_R G^A]`.
    pub transmission: f64,
    /// `Re Tr[Gamma_R G^R Gamma_L G^A]` (must equal `transmission`).
    pub transmission_reverse: f64,
    /// `Im Tr[Gamma_L G^R Gamma_R G^A]` (must vanish).
    pub transmission_imag: f64,
    /// Relative Frobenius residual of the exact generalized Ward identity
    /// `A = G^R (Gamma_L + Gamma_R + 2 eta S_D) G^A`.
    pub ward_relative_error: f64,
    pub min_eig_gamma_left: f64,
    pub min_eig_gamma_right: f64,
    pub dyson_residual_left: f64,
    pub dyson_residual_right: f64,
    pub decimation_steps_left: usize,
    pub decimation_steps_right: usize,
}

// ============================================================================
// Matrix helpers: scale, validation, Löwdin S^{-1/2}, generalized eigensolver
// ============================================================================

fn scale_mat(c: C64, m: &Mat<C64>) -> Mat<C64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| c * m[(i, j)])
}

fn check_matrix_shape(
    what: &'static str,
    m: &Mat<C64>,
    rows: usize,
    cols: usize,
) -> Result<(), NonOrthoError> {
    if m.nrows() != rows || m.ncols() != cols {
        return Err(NonOrthoError::Shape {
            what,
            expected: (rows, cols),
            found: (m.nrows(), m.ncols()),
        });
    }
    if !is_finite(m) {
        return Err(NonOrthoError::NonFinite { what, r: None });
    }
    Ok(())
}

fn check_matrix_hermitian(
    what: &'static str,
    m: &Mat<C64>,
    tol: f64,
    r: Option<[i32; 3]>,
) -> Result<(), NonOrthoError> {
    let dev = greens::hermiticity_deviation(m);
    if !dev.is_finite() {
        return Err(NonOrthoError::NonFinite { what, r });
    }
    if dev > tol {
        return Err(NonOrthoError::NotHermitian {
            what,
            r,
            relative_deviation: dev,
            tolerance: tol,
        });
    }
    Ok(())
}

fn symmetrize_hermitian(m: &Mat<C64>) -> Mat<C64> {
    let n = m.nrows();
    Mat::from_fn(n, n, |i, j| (m[(i, j)] + m[(j, i)].conj()) * 0.5)
}

/// Compute the Hermitian inverse square root `S^{-1/2}` of an SPD overlap matrix `S`.
/// Fails closed with [`NonOrthoError::OverlapNotPositiveDefinite`] if
/// `lambda_min(S) <= spd_tol`.
pub fn hermitian_inv_sqrt(
    s: &Mat<C64>,
    spd_tol: f64,
    hermiticity_tol: f64,
    what: &'static str,
) -> Result<Mat<C64>, NonOrthoError> {
    if !spd_tol.is_finite() || spd_tol <= 0.0 {
        return Err(NonOrthoError::InvalidParameter {
            what: "spd_tol",
            value: spd_tol,
        });
    }
    if !hermiticity_tol.is_finite() || hermiticity_tol < 0.0 {
        return Err(NonOrthoError::InvalidParameter {
            what: "hermiticity_tol",
            value: hermiticity_tol,
        });
    }
    let n = s.nrows();
    if n == 0 {
        return Err(NonOrthoError::Empty { what });
    }
    check_matrix_shape(what, s, n, n)?;
    check_matrix_hermitian(what, s, hermiticity_tol, None)?;
    let s_sym = symmetrize_hermitian(s);
    let evd = s_sym.self_adjoint_eigen(Side::Lower).map_err(|_| {
        NonOrthoError::Greens(GreensError::SolveFailed {
            what,
            residual: f64::NAN,
            tolerance: 0.0,
        })
    })?;
    let evals = evd.S().column_vector();
    let u = evd.U();
    let mut min_ev = f64::INFINITY;
    let mut inv_sqrt = Vec::with_capacity(n);
    for k in 0..n {
        let lam = evals[k].re;
        if lam < min_ev {
            min_ev = lam;
        }
        if !lam.is_finite() || lam <= spd_tol {
            return Err(NonOrthoError::OverlapNotPositiveDefinite {
                what,
                k_point: None,
                min_eigenvalue: lam,
                tolerance: spd_tol,
            });
        }
        inv_sqrt.push(lam.sqrt().recip());
    }
    if min_ev <= spd_tol {
        return Err(NonOrthoError::OverlapNotPositiveDefinite {
            what,
            k_point: None,
            min_eigenvalue: min_ev,
            tolerance: spd_tol,
        });
    }
    // S^{-1/2} = U diag(inv_sqrt) U^H
    let u_scaled = Mat::from_fn(n, n, |i, k| u[(i, k)] * inv_sqrt[k]);
    Ok(u_scaled * adjoint(&u.to_owned()))
}

/// Sorted eigenvalues of the generalized Hermitian eigenproblem `H v = E S v`
/// via exact Löwdin reduction `H_tilde = S^{-1/2} H S^{-1/2}`.
pub fn generalized_hermitian_eigenvalues(
    h: &Mat<C64>,
    s: &Mat<C64>,
    spd_tol: f64,
    hermiticity_tol: f64,
    what: &'static str,
) -> Result<Vec<f64>, NonOrthoError> {
    let n = h.nrows();
    if n == 0 {
        return Err(NonOrthoError::Empty { what });
    }
    check_matrix_shape(what, h, n, n)?;
    check_matrix_shape(what, s, n, n)?;
    check_matrix_hermitian(what, h, hermiticity_tol, None)?;
    let s_inv_sqrt = hermitian_inv_sqrt(s, spd_tol, hermiticity_tol, what)?;
    let h_tilde = &s_inv_sqrt * h * &s_inv_sqrt;
    let mut ev = hermitian_eigenvalues(&h_tilde)?;
    ev.sort_by(|a, b| a.total_cmp(b));
    Ok(ev)
}

/// Apply a general invertible basis congruence `M -> P^H M P` to a [`NonOrthoLead`].
pub fn congruence_transform_lead(
    lead: &NonOrthoLead,
    p: &Mat<C64>,
) -> Result<NonOrthoLead, NonOrthoError> {
    let n = lead.dim();
    check_matrix_shape("congruence P", p, n, n)?;
    let p_h = adjoint(p);
    Ok(NonOrthoLead {
        h00: &p_h * &lead.h00 * p,
        h01: &p_h * &lead.h01 * p,
        s00: &p_h * &lead.s00 * p,
        s01: &p_h * &lead.s01 * p,
    })
}

/// Apply general invertible basis congruences `(P_L, P_D, P_R)` to every block of a
/// [`NonOrthoSystem`], preserving Caroli transmission identically
/// (`docs/research/negf-phase4ab-design.md` §2.3).
pub fn congruence_transform_system(
    sys: &NonOrthoSystem,
    p_left: &Mat<C64>,
    p_device: &Mat<C64>,
    p_right: &Mat<C64>,
) -> Result<NonOrthoSystem, NonOrthoError> {
    let nl = sys.left.dim();
    let nd = sys.device_h.nrows();
    let nr = sys.right.dim();
    check_matrix_shape("p_left", p_left, nl, nl)?;
    check_matrix_shape("p_device", p_device, nd, nd)?;
    check_matrix_shape("p_right", p_right, nr, nr)?;
    let pl_h = adjoint(p_left);
    let pd_h = adjoint(p_device);
    Ok(NonOrthoSystem {
        device_h: &pd_h * &sys.device_h * p_device,
        device_s: &pd_h * &sys.device_s * p_device,
        left: congruence_transform_lead(&sys.left, p_left)?,
        v_ld_h: &pl_h * &sys.v_ld_h * p_device,
        v_ld_s: &pl_h * &sys.v_ld_s * p_device,
        right: congruence_transform_lead(&sys.right, p_right)?,
        v_dr_h: &pd_h * &sys.v_dr_h * p_right,
        v_dr_s: &pd_h * &sys.v_dr_s * p_right,
        energy_unit: sys.energy_unit.clone(),
    })
}

/// Reduce a block-diagonal-overlap [`NonOrthoSystem`] (`S01 = 0`, `S_LD = 0`,
/// `S_DR = 0`) to an exact Phase 1 orthonormal [`TwoTerminalSystem`] via
/// Löwdin orthogonalization `P_X = S_{X,00}^{-1/2}`.
///
/// Fails closed with [`NonOrthoError::UnsupportedOperation`] if any inter-block
/// overlap (`left.s01`, `right.s01`, `v_ld_s`, or `v_dr_s`) is nonzero.
pub fn lowdin_orthogonalize_system(
    sys: &NonOrthoSystem,
    settings: &NonOrthoSolverSettings,
) -> Result<TwoTerminalSystem, NonOrthoError> {
    sys.validate(settings)?;
    let zero_tol = 1e-14;
    if frobenius(&sys.left.s01) > zero_tol
        || frobenius(&sys.right.s01) > zero_tol
        || frobenius(&sys.v_ld_s) > zero_tol
        || frobenius(&sys.v_dr_s) > zero_tol
    {
        return Err(NonOrthoError::UnsupportedOperation {
            reason: "finite-block Lowdin reduction requires zero inter-block overlap (s01 = 0, v_ld_s = 0, v_dr_s = 0); use congruence_transform_system for arbitrary nonzero inter-block overlap",
        });
    }
    let p_l = hermitian_inv_sqrt(
        &sys.left.s00,
        settings.overlap_spd_tol,
        settings.hermiticity_tol,
        "left.s00",
    )?;
    let p_d = hermitian_inv_sqrt(
        &sys.device_s,
        settings.overlap_spd_tol,
        settings.hermiticity_tol,
        "device_s",
    )?;
    let p_r = hermitian_inv_sqrt(
        &sys.right.s00,
        settings.overlap_spd_tol,
        settings.hermiticity_tol,
        "right.s00",
    )?;
    let t = congruence_transform_system(sys, &p_l, &p_d, &p_r)?;
    Ok(TwoTerminalSystem {
        device: t.device_h,
        left: Lead {
            h00: t.left.h00,
            h01: t.left.h01,
        },
        v_left_device: t.v_ld_h,
        right: Lead {
            h00: t.right.h00,
            h01: t.right.h01,
        },
        v_device_right: t.v_dr_h,
        energy_unit: t.energy_unit,
    })
}

// ============================================================================
// Generalized surface Green function & Caroli transmission (§2.2–§2.3)
// ============================================================================

/// Generalized surface Dyson residual:
/// `||(K_00 - K_out g K_in) g - I||_F / sqrt(n)`.
pub fn generalized_surface_dyson_residual(
    k00: &Mat<C64>,
    k_out: &Mat<C64>,
    k_in: &Mat<C64>,
    g: &Mat<C64>,
) -> f64 {
    let n = k00.nrows();
    let eff = k00 - k_out * g * k_in;
    let r = &eff * g - Mat::<C64>::identity(n, n);
    frobenius(&r) / (n.max(1) as f64).sqrt()
}

/// Retarded surface Green function of a semi-infinite non-orthogonal lead from
/// the generalized `2n x 2n` companion-matrix Bloch modes of
/// `K_out(z) l^2 u + K_00(z) l u + K_in(z) u = 0`.
///
/// With `eta > 0`, the `n` modes satisfying `|l| < 1` decay away from the surface
/// (unique retarded branch). Forming `F = U diag(l) U^-1` gives
/// `g = (K_00(z) + K_out(z) F)^-1`, certified against the exact generalized
/// Dyson residual `||(K_00 - K_out g K_in) g - I||_F / sqrt(n) <= dyson_tol`.
pub fn nonortho_surface_green_modes(
    z: C64,
    h00: &Mat<C64>,
    s00: &Mat<C64>,
    h_out: &Mat<C64>,
    s_out: &Mat<C64>,
    settings: &NonOrthoSolverSettings,
    side: &'static str,
) -> Result<NonOrthoSurfaceGreen, NonOrthoError> {
    let n = h00.nrows();
    check_matrix_shape("surface h00", h00, n, n)?;
    check_matrix_shape("surface s00", s00, n, n)?;
    check_matrix_shape("surface h_out", h_out, n, n)?;
    check_matrix_shape("surface s_out", s_out, n, n)?;

    let k00 = scale_mat(z, s00) - h00;
    let k_out = scale_mat(z, s_out) - h_out;
    let k_in = scale_mat(z, &adjoint(s_out)) - adjoint(h_out);

    let k_out_inv = checked_inverse(
        "nonortho k_out inverse",
        &k_out,
        settings.decimation.solve_residual_tol,
    )?;
    let b_left = -(&k_out_inv * &k_in);
    let b_right = -(&k_out_inv * &k00);
    let companion = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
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

    let evd = companion.eigen().map_err(|_| {
        NonOrthoError::Greens(GreensError::SolveFailed {
            what: "nonortho lead mode eigenproblem",
            residual: f64::NAN,
            tolerance: 0.0,
        })
    })?;
    let lam = evd.S().column_vector();
    let vecs = evd.U();
    let mut idx: Vec<usize> = (0..2 * n).collect();
    idx.sort_by(|&a, &b| lam[a].norm().total_cmp(&lam[b].norm()));

    let decaying = idx.iter().filter(|&&k| lam[k].norm() < 1.0).count();
    if decaying != n {
        return Err(NonOrthoError::Greens(GreensError::SolveFailed {
            what: "nonortho lead mode split (|lambda| < 1 count != n)",
            residual: decaying as f64,
            tolerance: n as f64,
        }));
    }

    let u = Mat::from_fn(n, n, |i, j| vecs[(i, idx[j])]);
    let uinv = checked_inverse(
        "nonortho lead mode matrix",
        &u,
        settings.decimation.solve_residual_tol,
    )?;
    let lmat = Mat::from_fn(n, n, |i, j| {
        if i == j {
            lam[idx[j]]
        } else {
            C64::new(0.0, 0.0)
        }
    });
    let f = &u * &lmat * &uinv;
    let g = checked_inverse(
        "nonortho surface green (modes)",
        &(&k00 + &k_out * &f),
        settings.decimation.solve_residual_tol,
    )?;
    let dyson_residual = generalized_surface_dyson_residual(&k00, &k_out, &k_in, &g);
    if !dyson_residual.is_finite() || dyson_residual > settings.dyson_tol {
        return Err(NonOrthoError::DysonResidualExceeded {
            side,
            residual: dyson_residual,
            tolerance: settings.dyson_tol,
        });
    }
    Ok(NonOrthoSurfaceGreen {
        g,
        steps: 0,
        remaining_ratio: lam[idx[n - 1]].norm(),
        dyson_residual,
    })
}

/// Retarded surface Green function of a semi-infinite non-orthogonal lead via
/// exact asymmetric generalized Lopez Sancho–Rubio decimation of `K(z) = z S - H`.
///
/// Here `(h_out, s_out)` is the hopping/overlap block from surface cell `0` to
/// outward cell `1` (`(h01, s01)` for the right lead; `(h01^H, s01^H)` for the
/// left lead). Both `K_out(z) = z S_out - H_out` and `K_in(z) = z S_out^H - H_out^H`
/// use `+z` (never `adjoint(K_out)`).
pub fn nonortho_surface_green_decimation(
    z: C64,
    h00: &Mat<C64>,
    s00: &Mat<C64>,
    h_out: &Mat<C64>,
    s_out: &Mat<C64>,
    settings: &NonOrthoSolverSettings,
    side: &'static str,
) -> Result<NonOrthoSurfaceGreen, NonOrthoError> {
    let n = h00.nrows();
    check_matrix_shape("surface h00", h00, n, n)?;
    check_matrix_shape("surface s00", s00, n, n)?;
    check_matrix_shape("surface h_out", h_out, n, n)?;
    check_matrix_shape("surface s_out", s_out, n, n)?;

    let k00 = scale_mat(z, s00) - h00;
    let k_out = scale_mat(z, s_out) - h_out;
    let k_in = scale_mat(z, &adjoint(s_out)) - adjoint(h_out);

    let scale = frobenius(&k_out).max(frobenius(&k_in));
    if scale == 0.0 {
        let g = checked_inverse(
            "nonortho surface green (decoupled)",
            &k00,
            settings.decimation.solve_residual_tol,
        )?;
        let dyson_residual = generalized_surface_dyson_residual(&k00, &k_out, &k_in, &g);
        if !dyson_residual.is_finite() || dyson_residual > settings.dyson_tol {
            return Err(NonOrthoError::DysonResidualExceeded {
                side,
                residual: dyson_residual,
                tolerance: settings.dyson_tol,
            });
        }
        return Ok(NonOrthoSurfaceGreen {
            g,
            steps: 0,
            remaining_ratio: 0.0,
            dyson_residual,
        });
    }

    let mut eps_s = k00.clone();
    let mut eps = k00.clone();
    let mut alpha = k_out.clone();
    let mut beta = k_in.clone();
    let denom = scale.max(f64::MIN_POSITIVE);
    let mut ratio = 1.0;

    for step in 1..=settings.decimation.max_steps {
        let gb = checked_inverse(
            "nonortho decimation bulk",
            &eps,
            settings.decimation.solve_residual_tol,
        )?;
        let a_g = &alpha * &gb;
        let b_g = &beta * &gb;
        let a_g_b = &a_g * &beta;
        let b_g_a = &b_g * &alpha;
        eps_s = &eps_s - &a_g_b;
        eps = &eps - &a_g_b - &b_g_a;
        alpha = -(&a_g * &alpha);
        beta = -(&b_g * &beta);

        ratio = frobenius(&alpha).max(frobenius(&beta)) / denom;
        if !ratio.is_finite() {
            return Err(NonOrthoError::NonFinite {
                what: "nonortho decimation hoppings",
                r: None,
            });
        }
        if ratio < settings.decimation.tol {
            let g = checked_inverse(
                "nonortho surface green",
                &eps_s,
                settings.decimation.solve_residual_tol,
            )?;
            let dyson_residual = generalized_surface_dyson_residual(&k00, &k_out, &k_in, &g);
            if !dyson_residual.is_finite() || dyson_residual > settings.dyson_tol {
                return Err(NonOrthoError::DysonResidualExceeded {
                    side,
                    residual: dyson_residual,
                    tolerance: settings.dyson_tol,
                });
            }
            return Ok(NonOrthoSurfaceGreen {
                g,
                steps: step,
                remaining_ratio: ratio,
                dyson_residual,
            });
        }
    }

    Err(NonOrthoError::Greens(GreensError::DecimationNotConverged {
        steps: settings.decimation.max_steps,
        remaining_ratio: ratio,
        tolerance: settings.decimation.tol,
    }))
}

/// Retarded surface Green function of a semi-infinite non-orthogonal lead
/// dispatched according to `settings.surface_method` (`Auto` tries generalized
/// Bloch modes first when `K_out(z)` is invertible and falls back to generalized
/// Lopez Sancho–Rubio decimation).
pub fn nonortho_surface_green(
    z: C64,
    h00: &Mat<C64>,
    s00: &Mat<C64>,
    h_out: &Mat<C64>,
    s_out: &Mat<C64>,
    settings: &NonOrthoSolverSettings,
    side: &'static str,
) -> Result<NonOrthoSurfaceGreen, NonOrthoError> {
    match settings.surface_method {
        NonOrthoSurfaceMethod::Modes => {
            nonortho_surface_green_modes(z, h00, s00, h_out, s_out, settings, side)
        }
        NonOrthoSurfaceMethod::Decimation => {
            nonortho_surface_green_decimation(z, h00, s00, h_out, s_out, settings, side)
        }
        NonOrthoSurfaceMethod::Auto => {
            match nonortho_surface_green_modes(z, h00, s00, h_out, s_out, settings, side) {
                Ok(sg) => Ok(sg),
                Err(_) => {
                    nonortho_surface_green_decimation(z, h00, s00, h_out, s_out, settings, side)
                }
            }
        }
    }
}

/// Evaluate generalized non-orthogonal Caroli transmission and Ward diagnostics
/// at one real energy `energy` (using `z = energy + i settings.eta`).
pub fn transmission_at(
    sys: &NonOrthoSystem,
    energy: f64,
    settings: &NonOrthoSolverSettings,
) -> Result<NonOrthoTransmissionPoint, NonOrthoError> {
    sys.validate(settings)?;
    transmission_at_validated(sys, energy, settings)
}

/// Evaluate generalized non-orthogonal Caroli transmission across an energy grid,
/// validating the system once upfront.
pub fn transmission_spectrum(
    sys: &NonOrthoSystem,
    energies: &[f64],
    settings: &NonOrthoSolverSettings,
) -> Result<Vec<NonOrthoTransmissionPoint>, NonOrthoError> {
    if energies.is_empty() {
        return Err(NonOrthoError::EmptyEnergyGrid);
    }
    sys.validate(settings)?;
    let mut out = Vec::with_capacity(energies.len());
    for &energy in energies {
        out.push(transmission_at_validated(sys, energy, settings)?);
    }
    Ok(out)
}

fn transmission_at_validated(
    sys: &NonOrthoSystem,
    energy: f64,
    settings: &NonOrthoSolverSettings,
) -> Result<NonOrthoTransmissionPoint, NonOrthoError> {
    let re = RetardedEnergy::new(energy, settings.eta)?;
    let z = re.z();

    // Left lead outward direction is -1 -> -2: (H_L01^H, S_L01^H).
    let h_out_l = adjoint(&sys.left.h01);
    let s_out_l = adjoint(&sys.left.s01);
    let g_l = nonortho_surface_green(
        z,
        &sys.left.h00,
        &sys.left.s00,
        &h_out_l,
        &s_out_l,
        settings,
        "left",
    )?;
    // Right lead outward direction is 1 -> 2: (H_R01, S_R01).
    let g_r = nonortho_surface_green(
        z,
        &sys.right.h00,
        &sys.right.s00,
        &sys.right.h01,
        &sys.right.s01,
        settings,
        "right",
    )?;

    // Self-energies with +z on BOTH coupling blocks (§2.3).
    let k_dl = scale_mat(z, &adjoint(&sys.v_ld_s)) - adjoint(&sys.v_ld_h);
    let k_ld = scale_mat(z, &sys.v_ld_s) - &sys.v_ld_h;
    let sigma_l = &k_dl * &g_l.g * &k_ld;

    let k_dr = scale_mat(z, &sys.v_dr_s) - &sys.v_dr_h;
    let k_rd = scale_mat(z, &adjoint(&sys.v_dr_s)) - adjoint(&sys.v_dr_h);
    let sigma_r = &k_dr * &g_r.g * &k_rd;

    let gamma_l = broadening(&sigma_l);
    let gamma_r = broadening(&sigma_r);

    // Generalized device resolvent G^R(z) = (z S_D - H_D - Sigma_L - Sigma_R)^-1.
    let k_d = scale_mat(z, &sys.device_s) - &sys.device_h - &sigma_l - &sigma_r;
    let g_dev = checked_inverse(
        "nonortho device resolvent",
        &k_d,
        settings.decimation.solve_residual_tol,
    )?;
    let g_dev_a = adjoint(&g_dev);

    // Caroli transmission (no extra S_D factor).
    let gr_gdev_a = &gamma_r * &g_dev_a;
    let t_fwd = trace(&(&gamma_l * &g_dev * &gr_gdev_a));
    let gl_gdev_a = &gamma_l * &g_dev_a;
    let t_rev = trace(&(&gamma_r * &g_dev * &gl_gdev_a));

    // Exact generalized Ward identity: A = G^R (Gamma_L + Gamma_R + 2 eta S_D) G^A.
    let a_spec = spectral(&g_dev);
    let two_eta_sd = scale_mat(C64::new(2.0 * settings.eta, 0.0), &sys.device_s);
    let ward_rhs = &g_dev * (&gamma_l + &gamma_r + &two_eta_sd) * &g_dev_a;
    let ward_relative_error = frobenius(&(&a_spec - &ward_rhs)) / frobenius(&a_spec).max(1e-30);

    let min_eig_gamma_left = min_hermitian_eigenvalue(&gamma_l)?;
    let min_eig_gamma_right = min_hermitian_eigenvalue(&gamma_r)?;

    Ok(NonOrthoTransmissionPoint {
        model: NONORTHO_MODEL_TAG,
        energy,
        transmission: t_fwd.re,
        transmission_reverse: t_rev.re,
        transmission_imag: t_fwd.im,
        ward_relative_error,
        min_eig_gamma_left,
        min_eig_gamma_right,
        dyson_residual_left: g_l.dyson_residual,
        dyson_residual_right: g_r.dyson_residual,
        decimation_steps_left: g_l.steps,
        decimation_steps_right: g_r.steps,
    })
}

// ============================================================================
// Periodic real-space (H(R), S(R)) & principal-layer folding (§2.1)
// ============================================================================

/// Transverse-folded 1D `(H_1d(R_t; k_perp), S_1d(R_t; k_perp))` block map.
pub type FoldedNonOrthoBlocks = BTreeMap<i32, (Mat<C64>, Mat<C64>)>;

/// One real-space non-orthogonal pair `(H(R), S(R))` sharing a single
/// Wigner-Seitz degeneracy `g(R) >= 1`.
#[derive(Clone, Debug)]
pub struct NonOrthoHoppingBlock {
    pub r: [i32; 3],
    pub degeneracy: usize,
    pub h: Mat<C64>,
    pub s: Mat<C64>,
}

/// Validated periodic real-space tight-binding pair `(H(R), S(R))`.
///
/// Follows the exact P2a / ADR 0059 / ADR 0060 convention:
/// `M(k) = sum_R (1 / g(R)) M(R) exp(+i 2 pi k . R)` for both `M = H` and `M = S`,
/// with `1 / g(R)` applied ONCE during Bloch or transverse folding.
#[derive(Clone, Debug)]
pub struct NonOrthoRealSpaceHamiltonian {
    num_wann: usize,
    energy_unit: String,
    hermiticity_tol: f64,
    blocks: BTreeMap<[i32; 3], (usize, Mat<C64>, Mat<C64>)>,
}

impl NonOrthoRealSpaceHamiltonian {
    /// Validate and build from paired `(H(R), S(R))` blocks.
    pub fn new(
        num_wann: usize,
        blocks: Vec<NonOrthoHoppingBlock>,
        energy_unit: impl Into<String>,
        hermiticity_tol: f64,
    ) -> Result<Self, NonOrthoError> {
        if num_wann == 0 {
            return Err(NonOrthoError::Empty { what: "num_wann" });
        }
        if blocks.is_empty() {
            return Err(NonOrthoError::Empty {
                what: "non-orthogonal hopping blocks",
            });
        }
        if !hermiticity_tol.is_finite() || hermiticity_tol < 0.0 {
            return Err(NonOrthoError::InvalidParameter {
                what: "hermiticity_tol",
                value: hermiticity_tol,
            });
        }

        let mut map: BTreeMap<[i32; 3], (usize, Mat<C64>, Mat<C64>)> = BTreeMap::new();
        for blk in blocks {
            if blk.degeneracy == 0 {
                return Err(NonOrthoError::ZeroDegeneracy { r: blk.r });
            }
            if blk.r.contains(&i32::MIN) {
                return Err(NonOrthoError::VectorOverflow { r: blk.r });
            }
            if blk.h.nrows() != num_wann || blk.h.ncols() != num_wann {
                return Err(NonOrthoError::Shape {
                    what: "H(R)",
                    expected: (num_wann, num_wann),
                    found: (blk.h.nrows(), blk.h.ncols()),
                });
            }
            if blk.s.nrows() != num_wann || blk.s.ncols() != num_wann {
                return Err(NonOrthoError::Shape {
                    what: "S(R)",
                    expected: (num_wann, num_wann),
                    found: (blk.s.nrows(), blk.s.ncols()),
                });
            }
            if !is_finite(&blk.h) {
                return Err(NonOrthoError::NonFinite {
                    what: "H(R)",
                    r: Some(blk.r),
                });
            }
            if !is_finite(&blk.s) {
                return Err(NonOrthoError::NonFinite {
                    what: "S(R)",
                    r: Some(blk.r),
                });
            }
            if map.insert(blk.r, (blk.degeneracy, blk.h, blk.s)).is_some() {
                return Err(NonOrthoError::DuplicateVector {
                    what: "(H(R), S(R))",
                    r: blk.r,
                });
            }
        }

        // Fail-closed conjugate-pair, degeneracy symmetry, and Hermiticity checks
        // for BOTH H(R) and S(R).
        let mut h_scale = 0.0_f64;
        let mut s_scale = 0.0_f64;
        for (g, h, s) in map.values() {
            let w = 1.0 / (*g as f64);
            h_scale = h_scale.max(frobenius(h) * w);
            s_scale = s_scale.max(frobenius(s) * w);
        }
        let h_denom_floor = h_scale.max(1.0);
        let s_denom_floor = s_scale.max(1.0);

        for (&r, (g_pos, h_pos, s_pos)) in &map {
            let neg_r = [-r[0], -r[1], -r[2]];
            let Some((g_neg, h_neg, s_neg)) = map.get(&neg_r) else {
                return Err(NonOrthoError::MissingConjugatePartner {
                    what: "(H(R), S(R))",
                    r,
                    missing: neg_r,
                });
            };
            if g_pos != g_neg {
                return Err(NonOrthoError::DegeneracyMismatch {
                    r,
                    g_a: *g_pos,
                    g_b: *g_neg,
                });
            }
            let h_diff = h_pos - adjoint(h_neg);
            let h_dev = frobenius(&h_diff) / frobenius(h_pos).max(h_denom_floor);
            if !h_dev.is_finite() || h_dev > hermiticity_tol {
                return Err(NonOrthoError::NotHermitian {
                    what: "H(R)",
                    r: Some(r),
                    relative_deviation: h_dev,
                    tolerance: hermiticity_tol,
                });
            }
            let s_diff = s_pos - adjoint(s_neg);
            let s_dev = frobenius(&s_diff) / frobenius(s_pos).max(s_denom_floor);
            if !s_dev.is_finite() || s_dev > hermiticity_tol {
                return Err(NonOrthoError::NotHermitian {
                    what: "S(R)",
                    r: Some(r),
                    relative_deviation: s_dev,
                    tolerance: hermiticity_tol,
                });
            }
        }

        Ok(Self {
            num_wann,
            energy_unit: energy_unit.into(),
            hermiticity_tol,
            blocks: map,
        })
    }

    /// Build from separate `H(R)` and `S(R)` [`HoppingBlock`] lists by taking the
    /// union of lattice vectors `R` (zero-filling missing blocks and failing closed
    /// if both provide `R` with different `g(R)`).
    pub fn from_separate_blocks(
        num_wann: usize,
        h_blocks: Vec<HoppingBlock>,
        s_blocks: Vec<HoppingBlock>,
        energy_unit: impl Into<String>,
        hermiticity_tol: f64,
    ) -> Result<Self, NonOrthoError> {
        if num_wann == 0 {
            return Err(NonOrthoError::Empty { what: "num_wann" });
        }
        let mut h_map: BTreeMap<[i32; 3], (usize, Mat<C64>)> = BTreeMap::new();
        for blk in h_blocks {
            if h_map.insert(blk.r, (blk.degeneracy, blk.matrix)).is_some() {
                return Err(NonOrthoError::DuplicateVector {
                    what: "H(R)",
                    r: blk.r,
                });
            }
        }
        let mut s_map: BTreeMap<[i32; 3], (usize, Mat<C64>)> = BTreeMap::new();
        for blk in s_blocks {
            if s_map.insert(blk.r, (blk.degeneracy, blk.matrix)).is_some() {
                return Err(NonOrthoError::DuplicateVector {
                    what: "S(R)",
                    r: blk.r,
                });
            }
        }
        let mut all_r: Vec<[i32; 3]> = h_map.keys().chain(s_map.keys()).copied().collect();
        all_r.sort_unstable();
        all_r.dedup();
        let mut paired = Vec::with_capacity(all_r.len());
        for r in all_r {
            match (h_map.remove(&r), s_map.remove(&r)) {
                (Some((gh, h)), Some((gs, s))) => {
                    if gh != gs {
                        return Err(NonOrthoError::DegeneracyMismatch {
                            r,
                            g_a: gh,
                            g_b: gs,
                        });
                    }
                    paired.push(NonOrthoHoppingBlock {
                        r,
                        degeneracy: gh,
                        h,
                        s,
                    });
                }
                (Some((gh, h)), None) => {
                    paired.push(NonOrthoHoppingBlock {
                        r,
                        degeneracy: gh,
                        h,
                        s: Mat::<C64>::zeros(num_wann, num_wann),
                    });
                }
                (None, Some((gs, s))) => {
                    paired.push(NonOrthoHoppingBlock {
                        r,
                        degeneracy: gs,
                        h: Mat::<C64>::zeros(num_wann, num_wann),
                        s,
                    });
                }
                (None, None) => unreachable!(),
            }
        }
        Self::new(num_wann, paired, energy_unit, hermiticity_tol)
    }

    pub fn num_wann(&self) -> usize {
        self.num_wann
    }

    pub fn energy_unit(&self) -> &str {
        &self.energy_unit
    }

    pub fn hermiticity_tol(&self) -> f64 {
        self.hermiticity_tol
    }

    /// Maximum `|R_t|` across the union of `H(R)` and `S(R)` along `axis`.
    pub fn max_transport_range(&self, axis: TransportAxis) -> usize {
        let t = axis.index();
        self.blocks
            .keys()
            .map(|r| r[t].unsigned_abs() as usize)
            .max()
            .unwrap_or(0)
    }

    /// Direct 3D Bloch Fourier pair `(H(k), S(k))` at fractional `k_frac in [0, 1)^3`:
    /// `M(k) = sum_R (1 / g(R)) M(R) exp(+i 2 pi k . R)`.
    pub fn bloch_pair(&self, k_frac: [f64; 3]) -> Result<(Mat<C64>, Mat<C64>), NonOrthoError> {
        if !k_frac.iter().all(|v| v.is_finite()) {
            return Err(NonOrthoError::NonFinite {
                what: "k_frac",
                r: None,
            });
        }
        let n = self.num_wann;
        let mut h_k = Mat::<C64>::zeros(n, n);
        let mut s_k = Mat::<C64>::zeros(n, n);
        for (&r, (g, h_r, s_r)) in &self.blocks {
            let dot =
                k_frac[0] * (r[0] as f64) + k_frac[1] * (r[1] as f64) + k_frac[2] * (r[2] as f64);
            let coeff = C64::from_polar(1.0 / (*g as f64), TAU * dot);
            for j in 0..n {
                for i in 0..n {
                    h_k[(i, j)] += coeff * h_r[(i, j)];
                    s_k[(i, j)] += coeff * s_r[(i, j)];
                }
            }
        }
        Ok((h_k, s_k))
    }

    /// Direct generalized Bloch eigenvalues of `H(k) v = E S(k) v` (sorted ascending),
    /// failing closed if `S(k)` is not strictly SPD (`min_eig <= spd_tol`).
    pub fn bloch_eigenvalues(
        &self,
        k_frac: [f64; 3],
        spd_tol: f64,
    ) -> Result<Vec<f64>, NonOrthoError> {
        let (h_k, s_k) = self.bloch_pair(k_frac)?;
        let min_ev = min_hermitian_eigenvalue(&s_k)?;
        if !min_ev.is_finite() || min_ev <= spd_tol {
            return Err(NonOrthoError::OverlapNotPositiveDefinite {
                what: "S(k)",
                k_point: Some(k_frac),
                min_eigenvalue: min_ev,
                tolerance: spd_tol,
            });
        }
        generalized_hermitian_eigenvalues(&h_k, &s_k, spd_tol, self.hermiticity_tol, "Bloch (H,S)")
    }

    /// Transverse Fourier folding along `axis` at fractional `k_perp = [k_{p0}, k_{p1}]`.
    /// Applies `1 / g(R)` ONCE to both `H(R)` and `S(R)`.
    pub fn fold_transverse(
        &self,
        axis: TransportAxis,
        k_perp: [f64; 2],
    ) -> Result<FoldedNonOrthoBlocks, NonOrthoError> {
        if !k_perp[0].is_finite() || !k_perp[1].is_finite() {
            return Err(NonOrthoError::NonFinite {
                what: "k_perp",
                r: None,
            });
        }
        let t = axis.index();
        let [p0, p1] = axis.transverse_axes();
        let n = self.num_wann;
        let mut folded: FoldedNonOrthoBlocks = BTreeMap::new();
        for (&r, (g, h_r, s_r)) in &self.blocks {
            let dot = k_perp[0] * (r[p0] as f64) + k_perp[1] * (r[p1] as f64);
            let coeff = C64::from_polar(1.0 / (*g as f64), TAU * dot);
            let entry = folded
                .entry(r[t])
                .or_insert_with(|| (Mat::<C64>::zeros(n, n), Mat::<C64>::zeros(n, n)));
            for j in 0..n {
                for i in 0..n {
                    entry.0[(i, j)] += coeff * h_r[(i, j)];
                    entry.1[(i, j)] += coeff * s_r[(i, j)];
                }
            }
        }
        Ok(folded)
    }

    /// Pack `(H(R), S(R))` into an exact nearest-neighbor principal-layer
    /// [`NonOrthoLead`] (`n_PL = max(1, max |R_t|)`, zero dropped hoppings) at
    /// `k_perp`, validating Bloch SPD overlap `S_PL(k_t) > tau_S I`.
    pub fn build_principal_layer(
        &self,
        axis: TransportAxis,
        k_perp: [f64; 2],
        settings: &NonOrthoSolverSettings,
    ) -> Result<NonOrthoPrincipalLayerLead, NonOrthoError> {
        settings.validate()?;
        let folded = self.fold_transverse(axis, k_perp)?;
        let n_pl = self.max_transport_range(axis).max(1);
        let n = self.num_wann;
        let dim = n_pl * n;
        let mut h00 = Mat::<C64>::zeros(dim, dim);
        let mut h01 = Mat::<C64>::zeros(dim, dim);
        let mut s00 = Mat::<C64>::zeros(dim, dim);
        let mut s01 = Mat::<C64>::zeros(dim, dim);

        for a in 0..n_pl {
            for b in 0..n_pl {
                let dr00 = (b as i32) - (a as i32);
                if let Some((h_1d, s_1d)) = folded.get(&dr00) {
                    for j in 0..n {
                        for i in 0..n {
                            h00[(a * n + i, b * n + j)] = h_1d[(i, j)];
                            s00[(a * n + i, b * n + j)] = s_1d[(i, j)];
                        }
                    }
                }
                let dr01 = (n_pl as i32) + (b as i32) - (a as i32);
                if let Some((h_1d, s_1d)) = folded.get(&dr01) {
                    for j in 0..n {
                        for i in 0..n {
                            h01[(a * n + i, b * n + j)] = h_1d[(i, j)];
                            s01[(a * n + i, b * n + j)] = s_1d[(i, j)];
                        }
                    }
                }
            }
        }

        let lead = NonOrthoLead { h00, h01, s00, s01 };
        let min_bloch_overlap_eig = lead.validate(settings, "principal-layer lead")?;
        Ok(NonOrthoPrincipalLayerLead {
            axis,
            k_perp,
            num_wann: n,
            n_pl,
            energy_unit: self.energy_unit.clone(),
            min_bloch_overlap_eig,
            lead,
        })
    }

    /// Independent unfolded generalized Bloch propagating-channel counter at
    /// `(k_perp, energy)`: counts positive-velocity crossings (`dE_n/dk_t > 0`)
    /// of the generalized Bloch bands `H(k) v = E S(k) v` over `k_t in [0, 1)`.
    pub fn count_generalized_bloch_channels(
        &self,
        axis: TransportAxis,
        k_perp: [f64; 2],
        energy: f64,
        nk_samples: usize,
        spd_tol: f64,
    ) -> Result<usize, NonOrthoError> {
        if !energy.is_finite() {
            return Err(NonOrthoError::NonFinite {
                what: "energy",
                r: None,
            });
        }
        if nk_samples < 16 {
            return Err(NonOrthoError::InvalidParameter {
                what: "nk_samples",
                value: nk_samples as f64,
            });
        }
        let t = axis.index();
        let [p0, p1] = axis.transverse_axes();
        let mut bands = Vec::with_capacity(nk_samples);
        for m in 0..nk_samples {
            let kt = (m as f64) / (nk_samples as f64);
            let mut k = [0.0; 3];
            k[t] = kt;
            k[p0] = k_perp[0];
            k[p1] = k_perp[1];
            bands.push(self.bloch_eigenvalues(k, spd_tol)?);
        }
        let mut channels = 0usize;
        for m in 0..nk_samples {
            let next = (m + 1) % nk_samples;
            for (&eb0, &eb1) in bands[m].iter().zip(&bands[next]) {
                let e0 = eb0 - energy;
                let e1 = eb1 - energy;
                if e0 <= 0.0 && e1 > 0.0 {
                    channels += 1;
                }
            }
        }
        Ok(channels)
    }

    /// Compute `k_perp`-averaged zero-bias pristine bulk transmission for a
    /// periodic non-orthogonal `(H(R), S(R))` model.
    pub fn bulk_transmission(
        &self,
        axis: TransportAxis,
        k_mesh: &TransverseMesh,
        energies: &[f64],
        settings: &NonOrthoSolverSettings,
    ) -> Result<NonOrthoBulkTransmissionResult, NonOrthoError> {
        if energies.is_empty() {
            return Err(NonOrthoError::EmptyEnergyGrid);
        }
        settings.validate()?;
        k_mesh.validate()?;

        let mut pl_leads = Vec::with_capacity(k_mesh.points.len());
        let mut min_bloch_overlap_eig = f64::INFINITY;
        for &(k_perp, weight) in &k_mesh.points {
            let pl = self.build_principal_layer(axis, k_perp, settings)?;
            if pl.min_bloch_overlap_eig < min_bloch_overlap_eig {
                min_bloch_overlap_eig = pl.min_bloch_overlap_eig;
            }
            pl_leads.push((k_perp, weight, pl));
        }

        let n_pl = pl_leads[0].2.n_pl;
        let systems: Vec<NonOrthoSystem> = pl_leads
            .iter()
            .map(|(_, _, pl)| pl.pristine_bulk_system())
            .collect();

        let mut points = Vec::with_capacity(energies.len());
        for &energy in energies {
            let mut t_avg = 0.0;
            let mut t_rev_avg = 0.0;
            let mut max_ward = 0.0_f64;
            let mut max_dyson = 0.0_f64;
            let mut per_k = Vec::with_capacity(pl_leads.len());
            for (idx, (k_perp, weight, _)) in pl_leads.iter().enumerate() {
                let res = transmission_at_validated(&systems[idx], energy, settings)?;
                t_avg += weight * res.transmission;
                t_rev_avg += weight * res.transmission_reverse;
                max_ward = max_ward.max(res.ward_relative_error);
                max_dyson = max_dyson
                    .max(res.dyson_residual_left)
                    .max(res.dyson_residual_right);
                per_k.push(NonOrthoKPerpPoint {
                    k_perp: *k_perp,
                    weight: *weight,
                    transmission: res.transmission,
                    ward_relative_error: res.ward_relative_error,
                });
            }
            points.push(NonOrthoBulkPoint {
                energy,
                transmission_avg: t_avg,
                transmission_reverse_avg: t_rev_avg,
                max_ward_relative_error: max_ward,
                max_dyson_residual: max_dyson,
                per_k,
            });
        }

        Ok(NonOrthoBulkTransmissionResult {
            model: NONORTHO_MODEL_TAG,
            axis,
            energy_unit: self.energy_unit.clone(),
            num_wann: self.num_wann,
            n_pl,
            min_bloch_overlap_eig,
            points,
        })
    }
}

/// Exact principal-layer lead packed from a [`NonOrthoRealSpaceHamiltonian`] at one `k_perp`.
#[derive(Clone, Debug)]
pub struct NonOrthoPrincipalLayerLead {
    pub axis: TransportAxis,
    pub k_perp: [f64; 2],
    pub num_wann: usize,
    pub n_pl: usize,
    pub energy_unit: String,
    pub min_bloch_overlap_eig: f64,
    pub lead: NonOrthoLead,
}

impl NonOrthoPrincipalLayerLead {
    /// Construct the pristine bulk two-terminal system (`device = lead`,
    /// `v_ld = v_dr = (h01, s01)`).
    pub fn pristine_bulk_system(&self) -> NonOrthoSystem {
        NonOrthoSystem {
            device_h: self.lead.h00.clone(),
            device_s: self.lead.s00.clone(),
            left: self.lead.clone(),
            v_ld_h: self.lead.h01.clone(),
            v_ld_s: self.lead.s01.clone(),
            right: self.lead.clone(),
            v_dr_h: self.lead.h01.clone(),
            v_dr_s: self.lead.s01.clone(),
            energy_unit: self.energy_unit.clone(),
        }
    }
}

/// Per-`k_perp` diagnostic entry in [`NonOrthoBulkPoint`].
#[derive(Clone, Debug)]
pub struct NonOrthoKPerpPoint {
    pub k_perp: [f64; 2],
    pub weight: f64,
    pub transmission: f64,
    pub ward_relative_error: f64,
}

/// `k_perp`-averaged non-orthogonal bulk transmission at one energy.
#[derive(Clone, Debug)]
pub struct NonOrthoBulkPoint {
    pub energy: f64,
    pub transmission_avg: f64,
    pub transmission_reverse_avg: f64,
    pub max_ward_relative_error: f64,
    pub max_dyson_residual: f64,
    pub per_k: Vec<NonOrthoKPerpPoint>,
}

/// Complete `k_perp`-averaged non-orthogonal bulk transmission spectrum.
#[derive(Clone, Debug)]
pub struct NonOrthoBulkTransmissionResult {
    /// Always [`NONORTHO_MODEL_TAG`].
    pub model: &'static str,
    pub axis: TransportAxis,
    pub energy_unit: String,
    pub num_wann: usize,
    pub n_pl: usize,
    pub min_bloch_overlap_eig: f64,
    pub points: Vec<NonOrthoBulkPoint>,
}
