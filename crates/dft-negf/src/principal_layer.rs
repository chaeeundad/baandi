//! Phase 2a: Real-space Wannier/tight-binding `H(R)` to principal-layer
//! conversion, independent Bloch Fourier evaluation, positive-velocity
//! propagating-mode counting, and `k_perp`-averaged zero-bias bulk transmission
//! (issue #222, ADR 0072).
//!
//! Conventions (matching ADR 0059 / ADR 0060 `dft_response::subspace` and
//! Phase 1 `crate::two_terminal`):
//! - Real-space hopping matrix elements are `H_{ij}(R) = <0, i | H | R, j>`,
//!   with Wigner-Seitz degeneracy `g(R) >= 1`.
//! - Direct Bloch Fourier transform:
//!   `H(k) = sum_R (1 / g(R)) H(R) exp(+i 2 pi k . R)`,
//!   with fractional wavevector `k in [0, 1)^3`.
//! - Transverse folding along transport axis `t in {0, 1, 2}` with ascending
//!   transverse axes `(p0, p1)` and fractional `k_perp = [k_{p0}, k_{p1}]`:
//!   `H_1d(R_t; k_perp) = sum_{R: R[t] = R_t} (1 / g(R)) H(R) exp(+i 2 pi (k_{p0} R_{p0} + k_{p1} R_{p1}))`.
//!   The degeneracy factor `1 / g(R)` is applied **once** here and never again.
//! - Exact principal-layer packing chooses `n_PL = max(1, max |R_t|)` (zero
//!   dropped hoppings by default) and forms `(n_PL * N_orb) x (n_PL * N_orb)`
//!   nearest-neighbor principal-layer blocks for subcells `a, b in 0..n_PL`:
//!   - `H00[a, b] = H_1d(b - a; k_perp)`
//!   - `H01[a, b] = H_1d(n_PL + b - a; k_perp)` (`<L | H | L + 1>`)
//! - Pure numerical core: no file I/O, serde, or logging (ADR 0017).

use crate::greens::{self, GreensError, adjoint, frobenius, hermitian_eigenvalues};
use crate::two_terminal::{self, Lead, SolverSettings, TransmissionPoint, TwoTerminalSystem};
use faer::{Mat, Side};
use num_complex::Complex64 as C64;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Default relative Hermiticity tolerance for `H(R) == H(-R)^H`.
pub const DEFAULT_HERMITICITY_TOL: f64 = 1e-12;

/// Default sampling density for the independent unfolded Bloch channel counter.
pub const DEFAULT_BLOCH_NK_SAMPLES: usize = 2048;

/// Velocity noise floor (relative to the hopping Frobenius norm) below which
/// the independent Bloch channel counter treats a root as a band edge / unresolved.
pub const BLOCH_VELOCITY_FLOOR: f64 = 1e-8;

/// Transport direction along one primitive lattice vector `a_0`, `a_1`, or `a_2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransportAxis {
    A0 = 0,
    A1 = 1,
    A2 = 2,
}

impl TransportAxis {
    /// Zero-based lattice axis index (`0`, `1`, or `2`).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The two transverse lattice axis indices in ascending order `(p0, p1)`.
    pub const fn transverse_axes(self) -> [usize; 2] {
        match self {
            Self::A0 => [1, 2],
            Self::A1 => [0, 2],
            Self::A2 => [0, 1],
        }
    }

    /// Construct from a zero-based axis index (`0`, `1`, or `2`).
    pub fn from_index(axis: usize) -> Result<Self, PrincipalLayerError> {
        match axis {
            0 => Ok(Self::A0),
            1 => Ok(Self::A1),
            2 => Ok(Self::A2),
            _ => Err(PrincipalLayerError::InvalidAxis { axis }),
        }
    }
}

/// Typed errors for Phase 2a principal-layer construction and bulk transport.
#[derive(Clone, Debug, PartialEq)]
pub enum PrincipalLayerError {
    /// Zero orbitals or zero hopping blocks.
    EmptyHamiltonian { what: &'static str },
    /// Transport axis outside `0..=2`.
    InvalidAxis { axis: usize },
    /// Duplicate lattice displacement vector `R`.
    DuplicateVector { r: [i32; 3] },
    /// Lattice vector cannot be negated without `i32` overflow.
    VectorOverflow { r: [i32; 3] },
    /// Wigner-Seitz degeneracy `g(R)` must be `>= 1`.
    ZeroDegeneracy { r: [i32; 3] },
    /// Block matrix dimensions do not match `(num_wann, num_wann)`.
    ShapeMismatch {
        r: [i32; 3],
        expected: (usize, usize),
        found: (usize, usize),
    },
    /// Non-finite number in input Hamiltonian, wavevector, weight, or energy.
    NonFinite {
        what: &'static str,
        r: Option<[i32; 3]>,
    },
    /// Input contains `R` without its Hermiticity partner `-R`.
    MissingConjugatePartner { r: [i32; 3], missing: [i32; 3] },
    /// Wigner-Seitz degeneracy asymmetry `g(R) != g(-R)`.
    DegeneracyAsymmetry {
        r: [i32; 3],
        g_pos: usize,
        g_neg: usize,
    },
    /// Input violates `H(R) == H(-R)^H` beyond the stated relative tolerance.
    NotHermitian {
        r: [i32; 3],
        relative_deviation: f64,
        tolerance: f64,
    },
    /// Invalid tolerance parameter (negative or non-finite).
    InvalidTolerance { what: &'static str, value: f64 },
    /// Invalid principal-layer cell count (must be `>= 1`).
    InvalidLayerCells { requested: usize },
    /// Explicit truncation dropped hopping norm exceeds `max_dropped_norm`.
    TruncationExceeded {
        max_layer_cells: usize,
        max_r_transport: usize,
        dropped_frobenius: f64,
        dropped_spectral_sum: f64,
        max_dropped_norm: f64,
    },
    /// Invalid transverse `k_perp` mesh or weights.
    InvalidKMesh { reason: &'static str },
    /// Empty energy grid.
    EmptyEnergyGrid,
    /// Independent Bloch channel counter could not certify the channel count
    /// (for example at or near a band edge, crossing degeneracy, or low resolution).
    BlochChannelsUnresolved { reason: &'static str, detail: f64 },
    /// Underlying Phase 1 Green-function / two-terminal solver error.
    Greens(GreensError),
}

impl std::fmt::Display for PrincipalLayerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PrincipalLayerError {}

impl From<GreensError> for PrincipalLayerError {
    fn from(value: GreensError) -> Self {
        Self::Greens(value)
    }
}

/// One real-space hopping block `H(R)` with its Wigner-Seitz degeneracy `g(R)`.
#[derive(Clone, Debug)]
pub struct HoppingBlock {
    /// Integer lattice displacement `R = [R_0, R_1, R_2]`.
    pub r: [i32; 3],
    /// Wigner-Seitz degeneracy `g(R) >= 1`.
    pub degeneracy: usize,
    /// Matrix `<0, i | H | R, j>`, shape `(num_wann, num_wann)`.
    pub matrix: Mat<C64>,
}

impl HoppingBlock {
    /// Construct a hopping block from row-major `(re, im)` entries of length `num_wann * num_wann`.
    pub fn from_row_major(
        r: [i32; 3],
        degeneracy: usize,
        num_wann: usize,
        entries: &[(f64, f64)],
    ) -> Result<Self, PrincipalLayerError> {
        if entries.len() != num_wann.saturating_mul(num_wann) {
            return Err(PrincipalLayerError::ShapeMismatch {
                r,
                expected: (num_wann, num_wann),
                found: (entries.len(), 1),
            });
        }
        let matrix = Mat::from_fn(num_wann, num_wann, |i, j| {
            let (re, im) = entries[i * num_wann + j];
            C64::new(re, im)
        });
        Ok(Self {
            r,
            degeneracy,
            matrix,
        })
    }

    /// Construct a hopping block from column-major `(re, im)` entries (`i` fastest, then `j`),
    /// matching Wannier90 `seedname_hr.dat` ordering.
    pub fn from_col_major(
        r: [i32; 3],
        degeneracy: usize,
        num_wann: usize,
        entries: &[(f64, f64)],
    ) -> Result<Self, PrincipalLayerError> {
        if entries.len() != num_wann.saturating_mul(num_wann) {
            return Err(PrincipalLayerError::ShapeMismatch {
                r,
                expected: (num_wann, num_wann),
                found: (entries.len(), 1),
            });
        }
        let matrix = Mat::from_fn(num_wann, num_wann, |i, j| {
            let (re, im) = entries[j * num_wann + i];
            C64::new(re, im)
        });
        Ok(Self {
            r,
            degeneracy,
            matrix,
        })
    }
}

/// Validated summary of a [`RealSpaceHamiltonian`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealSpaceValidation {
    pub num_wann: usize,
    pub nrpts: usize,
    /// Maximum relative Hermiticity defect `||H(R) - H(-R)^H||_F / scale`.
    pub max_hermiticity_defect: f64,
    /// Maximum `|R_a|` over blocks with non-zero Frobenius norm along each axis `a`.
    pub max_abs_r: [usize; 3],
    /// Maximum Frobenius norm `max_R ||H(R)||_F`.
    pub max_block_frobenius: f64,
}

/// Real-space tight-binding / Wannier Hamiltonian `H(R)` on Wigner-Seitz vectors `R`.
#[derive(Clone, Debug)]
pub struct RealSpaceHamiltonian {
    pub num_wann: usize,
    pub blocks: Vec<HoppingBlock>,
    /// Energy unit label carried through to outputs (the numerical core is unit-agnostic).
    pub energy_unit: String,
}

impl RealSpaceHamiltonian {
    /// Create a real-space Hamiltonian (call [`Self::validate`] or any solver entry point to validate).
    pub fn new(num_wann: usize, blocks: Vec<HoppingBlock>, energy_unit: impl Into<String>) -> Self {
        Self {
            num_wann,
            blocks,
            energy_unit: energy_unit.into(),
        }
    }

    /// Fail-closed validation of shapes, finiteness, unique `R`, `g(R) >= 1`,
    /// `g(R) == g(-R)`, conjugate partner presence, and `H(R) == H(-R)^H`.
    pub fn validate(
        &self,
        hermiticity_tol: f64,
    ) -> Result<RealSpaceValidation, PrincipalLayerError> {
        if self.num_wann == 0 {
            return Err(PrincipalLayerError::EmptyHamiltonian { what: "num_wann" });
        }
        if self.blocks.is_empty() {
            return Err(PrincipalLayerError::EmptyHamiltonian { what: "blocks" });
        }
        if !hermiticity_tol.is_finite() || hermiticity_tol < 0.0 {
            return Err(PrincipalLayerError::InvalidTolerance {
                what: "hermiticity_tol",
                value: hermiticity_tol,
            });
        }

        let mut index: BTreeMap<[i32; 3], usize> = BTreeMap::new();
        let mut max_block_frobenius = 0.0_f64;
        let mut max_abs_r = [0_usize; 3];

        for (idx, b) in self.blocks.iter().enumerate() {
            if b.degeneracy == 0 {
                return Err(PrincipalLayerError::ZeroDegeneracy { r: b.r });
            }
            if b.r[0].checked_neg().is_none()
                || b.r[1].checked_neg().is_none()
                || b.r[2].checked_neg().is_none()
            {
                return Err(PrincipalLayerError::VectorOverflow { r: b.r });
            }
            if b.matrix.nrows() != self.num_wann || b.matrix.ncols() != self.num_wann {
                return Err(PrincipalLayerError::ShapeMismatch {
                    r: b.r,
                    expected: (self.num_wann, self.num_wann),
                    found: (b.matrix.nrows(), b.matrix.ncols()),
                });
            }
            if !greens::is_finite(&b.matrix) {
                return Err(PrincipalLayerError::NonFinite {
                    what: "hopping matrix",
                    r: Some(b.r),
                });
            }
            if index.insert(b.r, idx).is_some() {
                return Err(PrincipalLayerError::DuplicateVector { r: b.r });
            }
            let nrm = frobenius(&b.matrix);
            if nrm > max_block_frobenius {
                max_block_frobenius = nrm;
            }
            if nrm > 0.0 {
                for (a, slot) in max_abs_r.iter_mut().enumerate() {
                    let abs_r = b.r[a].unsigned_abs() as usize;
                    if abs_r > *slot {
                        *slot = abs_r;
                    }
                }
            }
        }

        let scale = if max_block_frobenius > 0.0 {
            max_block_frobenius
        } else {
            1.0
        };
        let mut max_hermiticity_defect = 0.0_f64;
        for b in &self.blocks {
            let neg = [-b.r[0], -b.r[1], -b.r[2]];
            let Some(&neg_idx) = index.get(&neg) else {
                return Err(PrincipalLayerError::MissingConjugatePartner {
                    r: b.r,
                    missing: neg,
                });
            };
            let b_neg = &self.blocks[neg_idx];
            if b.degeneracy != b_neg.degeneracy {
                return Err(PrincipalLayerError::DegeneracyAsymmetry {
                    r: b.r,
                    g_pos: b.degeneracy,
                    g_neg: b_neg.degeneracy,
                });
            }
            let diff = &b.matrix - adjoint(&b_neg.matrix);
            let rel = frobenius(&diff) / scale;
            if !rel.is_finite() {
                return Err(PrincipalLayerError::NonFinite {
                    what: "hermiticity check",
                    r: Some(b.r),
                });
            }
            if rel > max_hermiticity_defect {
                max_hermiticity_defect = rel;
            }
            if rel > hermiticity_tol {
                return Err(PrincipalLayerError::NotHermitian {
                    r: b.r,
                    relative_deviation: rel,
                    tolerance: hermiticity_tol,
                });
            }
        }

        Ok(RealSpaceValidation {
            num_wann: self.num_wann,
            nrpts: self.blocks.len(),
            max_hermiticity_defect,
            max_abs_r,
            max_block_frobenius,
        })
    }

    /// Independent direct Bloch Fourier transform from original 3D `H(R)`:
    /// `H(k) = sum_R (1 / g(R)) H(R) exp(+i 2 pi k . R)`.
    pub fn bloch_hamiltonian(
        &self,
        k_frac: [f64; 3],
        hermiticity_tol: f64,
    ) -> Result<Mat<C64>, PrincipalLayerError> {
        let summary = self.validate(hermiticity_tol)?;
        if k_frac.iter().any(|x| !x.is_finite()) {
            return Err(PrincipalLayerError::NonFinite {
                what: "k_frac",
                r: None,
            });
        }
        let n = self.num_wann;
        let mut hk = Mat::<C64>::zeros(n, n);
        let mut sum_inv_g = 0.0_f64;
        for b in &self.blocks {
            let inv_g = 1.0 / (b.degeneracy as f64);
            sum_inv_g += inv_g;
            let phase_arg = TAU
                * (k_frac[0] * b.r[0] as f64
                    + k_frac[1] * b.r[1] as f64
                    + k_frac[2] * b.r[2] as f64);
            let w = C64::from_polar(inv_g, phase_arg);
            for j in 0..n {
                for i in 0..n {
                    hk[(i, j)] += b.matrix[(i, j)] * w;
                }
            }
        }
        let scale = if summary.max_block_frobenius > 0.0 {
            summary.max_block_frobenius
        } else {
            1.0
        };
        let bound = sum_inv_g.max(1.0) * hermiticity_tol.max(1e-12);
        let rel = frobenius(&(&hk - adjoint(&hk))) / scale;
        if rel > bound {
            return Err(PrincipalLayerError::NotHermitian {
                r: [0, 0, 0],
                relative_deviation: rel,
                tolerance: bound,
            });
        }
        Ok(hk)
    }

    /// Independent direct Bloch eigenvalues (ascending) at fractional `k_frac`.
    pub fn bloch_eigenvalues(
        &self,
        k_frac: [f64; 3],
        hermiticity_tol: f64,
    ) -> Result<Vec<f64>, PrincipalLayerError> {
        let hk = self.bloch_hamiltonian(k_frac, hermiticity_tol)?;
        Ok(hermitian_eigenvalues(&hk)?)
    }

    /// Exact analytic transport-axis derivative `dH / dk_t(k)` (in energy units per
    /// fractional reciprocal coordinate):
    /// `dH/dk_t(k) = sum_R (1 / g(R)) (i 2 pi R_t) H(R) exp(+i 2 pi k . R)`.
    pub fn bloch_velocity_matrix(
        &self,
        axis: TransportAxis,
        k_frac: [f64; 3],
        hermiticity_tol: f64,
    ) -> Result<Mat<C64>, PrincipalLayerError> {
        let summary = self.validate(hermiticity_tol)?;
        if k_frac.iter().any(|x| !x.is_finite()) {
            return Err(PrincipalLayerError::NonFinite {
                what: "k_frac",
                r: None,
            });
        }
        let n = self.num_wann;
        let t_idx = axis.index();
        let mut vk = Mat::<C64>::zeros(n, n);
        let mut sum_weight = 0.0_f64;
        for b in &self.blocks {
            let rt = b.r[t_idx];
            if rt == 0 {
                continue;
            }
            let mag = TAU * (rt.unsigned_abs() as f64) / (b.degeneracy as f64);
            sum_weight += mag;
            let phase_arg = TAU
                * (k_frac[0] * b.r[0] as f64
                    + k_frac[1] * b.r[1] as f64
                    + k_frac[2] * b.r[2] as f64);
            let w = C64::new(0.0, TAU * (rt as f64) / (b.degeneracy as f64))
                * C64::from_polar(1.0, phase_arg);
            for j in 0..n {
                for i in 0..n {
                    vk[(i, j)] += b.matrix[(i, j)] * w;
                }
            }
        }
        let scale = if summary.max_block_frobenius > 0.0 {
            summary.max_block_frobenius
        } else {
            1.0
        };
        let bound = sum_weight.max(1.0) * hermiticity_tol.max(1e-12);
        let rel = frobenius(&(&vk - adjoint(&vk))) / scale;
        if rel > bound {
            return Err(PrincipalLayerError::NotHermitian {
                r: [0, 0, 0],
                relative_deviation: rel,
                tolerance: bound,
            });
        }
        Ok(vk)
    }
}

/// Transverse-folded 1D chain `H_1d(R_t; k_perp)` obtained by applying `1 / g(R)`
/// once and summing over all transverse displacements `R_perp`.
#[derive(Clone, Debug)]
pub struct Folded1DChain {
    pub num_wann: usize,
    pub axis: TransportAxis,
    pub k_perp: [f64; 2],
    /// Maximum `|R_t|` over non-zero 3D blocks in the source Hamiltonian.
    pub max_r_transport: usize,
    /// Reference Frobenius scale `max_R ||H(R)||_F` (fallback `1.0`) from the source 3D `H(R)`.
    pub source_scale: f64,
    /// Map `R_t -> H_1d(R_t; k_perp)` (`1 / g(R)` already applied once).
    pub blocks: BTreeMap<i32, Mat<C64>>,
    pub energy_unit: String,
}

/// Fold a 3D `RealSpaceHamiltonian` along `axis` at fractional transverse wavevector
/// `k_perp = [k_{p0}, k_{p1}]` (`p0 < p1`).
pub fn fold_transverse(
    hr: &RealSpaceHamiltonian,
    axis: TransportAxis,
    k_perp: [f64; 2],
    hermiticity_tol: f64,
) -> Result<Folded1DChain, PrincipalLayerError> {
    let summary = hr.validate(hermiticity_tol)?;
    if !k_perp[0].is_finite() || !k_perp[1].is_finite() {
        return Err(PrincipalLayerError::NonFinite {
            what: "k_perp",
            r: None,
        });
    }
    let t_idx = axis.index();
    let [p0, p1] = axis.transverse_axes();
    let n = hr.num_wann;
    let mut blocks: BTreeMap<i32, Mat<C64>> = BTreeMap::new();
    let mut shell_weight: BTreeMap<i32, f64> = BTreeMap::new();

    for b in &hr.blocks {
        let rt = b.r[t_idx];
        let inv_g = 1.0 / (b.degeneracy as f64);
        *shell_weight.entry(rt).or_insert(0.0) += inv_g;
        let phase_arg = TAU * (k_perp[0] * b.r[p0] as f64 + k_perp[1] * b.r[p1] as f64);
        let weight = C64::from_polar(inv_g, phase_arg);
        let entry = blocks.entry(rt).or_insert_with(|| Mat::<C64>::zeros(n, n));
        for j in 0..n {
            for i in 0..n {
                entry[(i, j)] += b.matrix[(i, j)] * weight;
            }
        }
    }

    // Verify 1D Hermiticity H_1d(R_t) == H_1d(-R_t)^H consistently against the
    // scale-invariant source norm `s_ref` (fallback `1.0`).
    let source_scale = if summary.max_block_frobenius > 0.0 {
        summary.max_block_frobenius
    } else {
        1.0
    };
    let base_tol = hermiticity_tol.max(1e-12);
    for (&rt, mat_pos) in &blocks {
        let Some(mat_neg) = blocks.get(&(-rt)) else {
            return Err(PrincipalLayerError::MissingConjugatePartner {
                r: [rt, 0, 0],
                missing: [-rt, 0, 0],
            });
        };
        let bound = shell_weight.get(&rt).copied().unwrap_or(1.0).max(1.0) * base_tol;
        let rel = frobenius(&(mat_pos - adjoint(mat_neg))) / source_scale;
        if rel > bound {
            return Err(PrincipalLayerError::NotHermitian {
                r: [rt, 0, 0],
                relative_deviation: rel,
                tolerance: bound,
            });
        }
    }

    Ok(Folded1DChain {
        num_wann: n,
        axis,
        k_perp,
        max_r_transport: summary.max_abs_r[t_idx],
        source_scale,
        blocks,
        energy_unit: hr.energy_unit.clone(),
    })
}

/// Certified propagating-mode count obtained directly from the unfolded 1D Bloch
/// bands `H_1d(k_t; k_perp)` without principal-layer folding or Green functions.
#[derive(Clone, Debug, PartialEq)]
pub struct BlochChannelCount {
    /// Number of propagating roots with positive group velocity `dE/dk_t > 0`.
    pub right_moving: usize,
    /// Number of propagating roots with negative group velocity `dE/dk_t < 0`.
    pub left_moving: usize,
    /// Refined `(k_t in [0, 1), dE/dk_t)` pairs for all right-moving roots.
    pub positive_velocity_roots: Vec<(f64, f64)>,
}

impl Folded1DChain {
    /// Evaluate `H_1d(k_t; k_perp) = sum_{R_t} H_1d(R_t; k_perp) exp(+i 2 pi k_t R_t)`.
    pub fn bloch_hamiltonian_1d(&self, k_t: f64) -> Result<Mat<C64>, PrincipalLayerError> {
        if !k_t.is_finite() {
            return Err(PrincipalLayerError::NonFinite {
                what: "k_t",
                r: None,
            });
        }
        let n = self.num_wann;
        let mut h = Mat::<C64>::zeros(n, n);
        for (&rt, mat) in &self.blocks {
            let phase = C64::from_polar(1.0, TAU * k_t * (rt as f64));
            for j in 0..n {
                for i in 0..n {
                    h[(i, j)] += mat[(i, j)] * phase;
                }
            }
        }
        Ok(h)
    }

    /// Evaluate exact analytic derivative `dH_1d / dk_t(k_t; k_perp)`.
    pub fn bloch_velocity_1d(&self, k_t: f64) -> Result<Mat<C64>, PrincipalLayerError> {
        if !k_t.is_finite() {
            return Err(PrincipalLayerError::NonFinite {
                what: "k_t",
                r: None,
            });
        }
        let n = self.num_wann;
        let mut v = Mat::<C64>::zeros(n, n);
        for (&rt, mat) in &self.blocks {
            if rt == 0 {
                continue;
            }
            let factor =
                C64::new(0.0, TAU * (rt as f64)) * C64::from_polar(1.0, TAU * k_t * (rt as f64));
            for j in 0..n {
                for i in 0..n {
                    v[(i, j)] += mat[(i, j)] * factor;
                }
            }
        }
        Ok(v)
    }

    fn eigh_1d(&self, k: f64) -> Result<(Vec<f64>, Mat<C64>), PrincipalLayerError> {
        let n = self.num_wann;
        let h = self.bloch_hamiltonian_1d(k)?;
        let hh = Mat::from_fn(n, n, |i, j| (h[(i, j)] + h[(j, i)].conj()) * 0.5);
        let evd = hh
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| GreensError::SolveFailed {
                what: "Bloch Hermitian eigenproblem",
                residual: f64::NAN,
                tolerance: 0.0,
            })?;
        let evals: Vec<f64> = (0..n).map(|i| evd.S().column_vector()[i].re).collect();
        Ok((evals, evd.U().to_owned()))
    }

    fn build_bloch_grid(
        &self,
        nk_samples: usize,
    ) -> Result<BlochDispersionGrid, PrincipalLayerError> {
        if nk_samples < 64 {
            return Err(PrincipalLayerError::BlochChannelsUnresolved {
                reason: "nk_samples must be >= 64",
                detail: nk_samples as f64,
            });
        }
        let hop_scale: f64 = self
            .blocks
            .iter()
            .filter(|&(&rt, _)| rt != 0)
            .map(|(_, m)| frobenius(m))
            .fold(0.0_f64, f64::max);
        if hop_scale == 0.0 {
            return Ok(BlochDispersionGrid {
                nk_samples,
                hop_scale,
                grid_k: Vec::new(),
                grid_e: Vec::new(),
                grid_u: Vec::new(),
                perms: Vec::new(),
            });
        }
        // Fixed irrational-like shift avoids landing on high-symmetry k = 0, 1/2
        // where degeneracies or extrema commonly occur, while remaining deterministic.
        const K_SHIFT: f64 = 0.371_928_374_65;
        let mut grid_k = Vec::with_capacity(nk_samples + 1);
        let mut grid_e = Vec::with_capacity(nk_samples + 1);
        let mut grid_u = Vec::with_capacity(nk_samples + 1);
        for j in 0..nk_samples {
            let k = (j as f64 + K_SHIFT) / (nk_samples as f64);
            let (ev, u) = self.eigh_1d(k)?;
            grid_k.push(k);
            grid_e.push(ev);
            grid_u.push(u);
        }
        // Periodic wrap: k_{N} = k_0 + 1.0 has identical H(k) and eigenbasis.
        grid_k.push(grid_k[0] + 1.0);
        grid_e.push(grid_e[0].clone());
        grid_u.push(grid_u[0].clone());
        let perms = (0..nk_samples)
            .map(|j| match_bands(&grid_u[j], &grid_u[j + 1]))
            .collect();
        Ok(BlochDispersionGrid {
            nk_samples,
            hop_scale,
            grid_k,
            grid_e,
            grid_u,
            perms,
        })
    }

    fn open_channels_bloch_on_grid(
        &self,
        energy: f64,
        grid: &BlochDispersionGrid,
    ) -> Result<BlochChannelCount, PrincipalLayerError> {
        if !energy.is_finite() {
            return Err(PrincipalLayerError::NonFinite {
                what: "energy",
                r: None,
            });
        }
        let n = self.num_wann;
        let hop_scale = grid.hop_scale;
        let h0_norm = self
            .blocks
            .get(&0)
            .map(|h0| {
                let delta = Mat::from_fn(n, n, |i, j| {
                    (if i == j {
                        C64::new(energy, 0.0)
                    } else {
                        C64::new(0.0, 0.0)
                    }) - h0[(i, j)]
                });
                frobenius(&delta)
            })
            .unwrap_or_else(|| energy.abs() * (n as f64).sqrt());
        let unit = hop_scale.max(h0_norm);
        if !(unit > 0.0 && unit.is_finite()) {
            return Err(PrincipalLayerError::BlochChannelsUnresolved {
                reason: "zero or non-finite Hamiltonian scale",
                detail: unit,
            });
        }
        if hop_scale == 0.0 {
            // Decoupled dispersionless chain: 0 propagating channels unless E hits an eigenvalue.
            let h0 = self.bloch_hamiltonian_1d(0.0)?;
            let evs = hermitian_eigenvalues(&h0)?;
            for e in evs {
                if (e - energy).abs() <= 1e-10 * unit {
                    return Err(PrincipalLayerError::BlochChannelsUnresolved {
                        reason: "dispersionless band coincides with target energy",
                        detail: (e - energy).abs(),
                    });
                }
            }
            return Ok(BlochChannelCount {
                right_moving: 0,
                left_moving: 0,
                positive_velocity_roots: Vec::new(),
            });
        }

        let vel_floor = BLOCH_VELOCITY_FLOOR * TAU * hop_scale;
        let edge_energy_tol = 1e-6 * unit;
        let mut right_moving = 0usize;
        let mut left_moving = 0usize;
        let mut positive_velocity_roots = Vec::new();

        for j in 0..grid.nk_samples {
            let perm = &grid.perms[j];
            for (a, &b) in perm.iter().enumerate() {
                let f0 = grid.grid_e[j][a] - energy;
                let f1 = grid.grid_e[j + 1][b] - energy;
                if f0.abs() <= 1e-14 * unit {
                    return Err(PrincipalLayerError::BlochChannelsUnresolved {
                        reason: "energy coincides with Bloch sample point",
                        detail: f0.abs(),
                    });
                }
                if (f0 < 0.0 && f1 > 0.0) || (f0 > 0.0 && f1 < 0.0) {
                    // Refine root on [k_lo, k_hi] by bisection, tracking the branch
                    // eigenvector continuously from the left endpoint.
                    let mut k_lo = grid.grid_k[j];
                    let mut k_hi = grid.grid_k[j + 1];
                    let mut f_lo = f0;
                    let mut ref_vec: Vec<C64> = (0..n).map(|r| grid.grid_u[j][(r, a)]).collect();
                    let mut last_vec = ref_vec.clone();
                    for _ in 0..64 {
                        let k_mid = 0.5 * (k_lo + k_hi);
                        let (ev_m, u_m) = self.eigh_1d(k_mid)?;
                        let idx = best_overlap_column(&ref_vec, &u_m);
                        let f_mid = ev_m[idx] - energy;
                        let col_vec: Vec<C64> = (0..n).map(|r| u_m[(r, idx)]).collect();
                        last_vec = col_vec.clone();
                        if (f_lo < 0.0 && f_mid <= 0.0) || (f_lo > 0.0 && f_mid >= 0.0) {
                            k_lo = k_mid;
                            f_lo = f_mid;
                            ref_vec = col_vec;
                        } else {
                            k_hi = k_mid;
                        }
                    }
                    let k_star = (0.5 * (k_lo + k_hi)).rem_euclid(1.0);
                    let vmat = self.bloch_velocity_1d(k_star)?;
                    let vel = rayleigh_real(&last_vec, &vmat);
                    if vel.abs() <= vel_floor {
                        return Err(PrincipalLayerError::BlochChannelsUnresolved {
                            reason: "near-zero group velocity at Bloch crossing (band edge)",
                            detail: vel,
                        });
                    }
                    let expected_pos = f1 > f0;
                    if (vel > 0.0) != expected_pos {
                        return Err(PrincipalLayerError::BlochChannelsUnresolved {
                            reason: "velocity sign disagrees with bracketed band slope",
                            detail: vel,
                        });
                    }
                    if vel > 0.0 {
                        right_moving += 1;
                        positive_velocity_roots.push((k_star, vel));
                    } else {
                        left_moving += 1;
                    }
                } else if f0.abs() < edge_energy_tol {
                    // Check whether a band extremum is grazing the target energy without crossing.
                    let vmat = self.bloch_velocity_1d(grid.grid_k[j])?;
                    let vec_a: Vec<C64> = (0..n).map(|r| grid.grid_u[j][(r, a)]).collect();
                    let vel = rayleigh_real(&vec_a, &vmat);
                    if vel.abs() < 1e-3 * TAU * hop_scale {
                        return Err(PrincipalLayerError::BlochChannelsUnresolved {
                            reason: "band extremum within tolerance of target energy",
                            detail: f0.abs(),
                        });
                    }
                }
            }
        }

        if right_moving != left_moving {
            return Err(PrincipalLayerError::BlochChannelsUnresolved {
                reason: "right- and left-moving Bloch crossing counts disagree",
                detail: (right_moving as f64) - (left_moving as f64),
            });
        }
        positive_velocity_roots.sort_by(|x, y| x.0.total_cmp(&y.0));
        Ok(BlochChannelCount {
            right_moving,
            left_moving,
            positive_velocity_roots,
        })
    }

    /// Independent propagating-mode channel counter from the unfolded 1D Bloch
    /// dispersion `H_1d(k_t; k_perp)` using eigenvector-overlap branch tracking,
    /// bisection root refinement, and exact analytic `dH/dk_t` group velocity.
    ///
    /// Counts every propagating root with positive velocity (with multiplicity),
    /// NOT merely distinct band labels. Fails closed near band edges or when
    /// right- and left-moving counts disagree.
    pub fn open_channels_bloch(
        &self,
        energy: f64,
        nk_samples: usize,
    ) -> Result<BlochChannelCount, PrincipalLayerError> {
        if !energy.is_finite() {
            return Err(PrincipalLayerError::NonFinite {
                what: "energy",
                r: None,
            });
        }
        let grid = self.build_bloch_grid(nk_samples)?;
        self.open_channels_bloch_on_grid(energy, &grid)
    }
}

struct BlochDispersionGrid {
    nk_samples: usize,
    hop_scale: f64,
    grid_k: Vec<f64>,
    grid_e: Vec<Vec<f64>>,
    grid_u: Vec<Mat<C64>>,
    perms: Vec<Vec<usize>>,
}

/// Match eigenbasis columns from `u0` to `u1` by greedy maximum squared overlap.
fn match_bands(u0: &Mat<C64>, u1: &Mat<C64>) -> Vec<usize> {
    let n = u0.ncols();
    if n == 1 {
        return vec![0];
    }
    let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(n * n);
    for a in 0..n {
        for b in 0..n {
            let mut ov = C64::new(0.0, 0.0);
            for r in 0..u0.nrows() {
                ov += u0[(r, a)].conj() * u1[(r, b)];
            }
            pairs.push((ov.norm_sqr(), a, b));
        }
    }
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut perm = vec![usize::MAX; n];
    let mut used_b = vec![false; n];
    for (_, a, b) in pairs {
        if perm[a] == usize::MAX && !used_b[b] {
            perm[a] = b;
            used_b[b] = true;
        }
    }
    perm
}

fn best_overlap_column(ref_vec: &[C64], u: &Mat<C64>) -> usize {
    let mut best_idx = 0usize;
    let mut best_ov = -1.0_f64;
    for col in 0..u.ncols() {
        let mut ov = C64::new(0.0, 0.0);
        for (r, &rv) in ref_vec.iter().enumerate() {
            ov += rv.conj() * u[(r, col)];
        }
        let s = ov.norm_sqr();
        if s > best_ov {
            best_ov = s;
            best_idx = col;
        }
    }
    best_idx
}

fn rayleigh_real(v: &[C64], op: &Mat<C64>) -> f64 {
    let n = v.len();
    let mut acc = C64::new(0.0, 0.0);
    for i in 0..n {
        let mut row_dot = C64::new(0.0, 0.0);
        for j in 0..n {
            row_dot += op[(i, j)] * v[j];
        }
        acc += v[i].conj() * row_dot;
    }
    acc.re
}

/// Exact spectral 2-norm `||M||_2` (largest singular value) of a dense matrix.
fn spectral_norm(m: &Mat<C64>) -> Result<f64, PrincipalLayerError> {
    if m.nrows() == 0 || m.ncols() == 0 {
        return Ok(0.0);
    }
    let svd = m.thin_svd().map_err(|_| GreensError::SolveFailed {
        what: "dropped-hopping spectral norm SVD",
        residual: f64::NAN,
        tolerance: 0.0,
    })?;
    let mut max_s = 0.0_f64;
    for i in 0..svd.S().column_vector().nrows() {
        max_s = max_s.max(svd.S().column_vector()[i].re);
    }
    Ok(max_s)
}

/// Principal-layer packing policy.
///
/// Exact packing (`PackingPolicy::Exact`) is the default and never silently drops
/// hoppings. Truncation (`PackingPolicy::Truncated`) is explicit opt-in, reports
/// dropped hopping norms, and fails closed if they exceed `max_dropped_norm`.
/// Note that dropped hopping norms bound the Bloch band error (`<= dropped_spectral_sum`),
/// **not** the Landauer transmission error (which can jump by `O(1)` near band edges).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PackingPolicy {
    /// Pack `n_PL = max(min_layer_cells.max(1), max |R_t|)` primitive cells per
    /// principal layer with zero dropped terms.
    Exact { min_layer_cells: usize },
    /// Explicitly cap principal-layer thickness to `max_layer_cells`, dropping all
    /// hoppings with `|R_t| > max_layer_cells` and rejecting if either
    /// `dropped_frobenius > max_dropped_norm` or `dropped_spectral_sum > max_dropped_norm`.
    Truncated {
        max_layer_cells: usize,
        max_dropped_norm: f64,
    },
}

impl Default for PackingPolicy {
    fn default() -> Self {
        Self::Exact { min_layer_cells: 1 }
    }
}

/// Diagnostic record of hoppings dropped when constructing principal layers.
/// Always all-zero for [`PackingPolicy::Exact`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TruncationReport {
    /// Number of dropped 1D `R_t` shells (`|R_t| > n_pl`).
    pub dropped_shells: usize,
    /// `(sum_{|R_t| > n_pl} ||H_1d(R_t; k_perp)||_F^2)^(1/2)`.
    pub dropped_frobenius: f64,
    /// `sum_{|R_t| > n_pl} ||H_1d(R_t; k_perp)||_2` (exact Weyl upper bound on
    /// `max_{k_t} |E_trunc(k_t) - E_exact(k_t)|`; does NOT bound transmission).
    pub dropped_spectral_sum: f64,
    /// `sum_{|R_t| > n_pl} ||H_1d(R_t; k_perp)||_F`.
    pub dropped_l1_frobenius: f64,
}

impl TruncationReport {
    pub const ZERO: Self = Self {
        dropped_shells: 0,
        dropped_frobenius: 0.0,
        dropped_spectral_sum: 0.0,
        dropped_l1_frobenius: 0.0,
    };
}

/// Nearest-neighbor principal-layer lead `(H00, H01)` constructed from `H(R)`
/// at a single transverse wavevector `k_perp`.
#[derive(Clone, Debug)]
pub struct PrincipalLayerLead {
    /// Phase 1 `Lead { h00, h01 }` of dimension `(n_pl * num_wann) x (n_pl * num_wann)`.
    pub lead: Lead,
    pub num_wann: usize,
    /// Primitive cells packed into one principal layer (`>= 1`).
    pub n_pl: usize,
    /// Maximum `|R_t|` over non-zero blocks in the source `H(R)`.
    pub max_r_transport: usize,
    pub axis: TransportAxis,
    pub k_perp: [f64; 2],
    pub energy_unit: String,
    pub truncation: TruncationReport,
}

impl PrincipalLayerLead {
    /// Dimension of `H00` and `H01` (`n_pl * num_wann`).
    pub fn layer_dim(&self) -> usize {
        self.n_pl * self.num_wann
    }

    /// `(re, im)` entry `(i, j)` of principal-layer on-site block `H00`.
    pub fn h00_entry(&self, i: usize, j: usize) -> (f64, f64) {
        let z = self.lead.h00[(i, j)];
        (z.re, z.im)
    }

    /// `(re, im)` entry `(i, j)` of principal-layer hopping block `H01 = <L | H | L+1>`.
    pub fn h01_entry(&self, i: usize, j: usize) -> (f64, f64) {
        let z = self.lead.h01[(i, j)];
        (z.re, z.im)
    }

    /// Build a pristine infinite bulk [`TwoTerminalSystem`] with one principal
    /// layer in the central device (`H_D = H00`, `V_LD = H01`, `V_DR = H01`).
    pub fn pristine_bulk_system(&self) -> TwoTerminalSystem {
        self.pristine_bulk_system_with_layers(1)
            .expect("single-layer pristine bulk system is always valid")
    }

    /// Build a pristine infinite bulk [`TwoTerminalSystem`] with `n_device_layers >= 1`
    /// principal layers in the central device.
    pub fn pristine_bulk_system_with_layers(
        &self,
        n_device_layers: usize,
    ) -> Result<TwoTerminalSystem, PrincipalLayerError> {
        if n_device_layers == 0 {
            return Err(PrincipalLayerError::InvalidLayerCells { requested: 0 });
        }
        let d = self.layer_dim();
        let nd = d * n_device_layers;
        let h01_adj = adjoint(&self.lead.h01);
        let mut device = Mat::<C64>::zeros(nd, nd);
        for l in 0..n_device_layers {
            let off = l * d;
            for j in 0..d {
                for i in 0..d {
                    device[(off + i, off + j)] = self.lead.h00[(i, j)];
                }
            }
            if l + 1 < n_device_layers {
                let off_next = (l + 1) * d;
                for j in 0..d {
                    for i in 0..d {
                        device[(off + i, off_next + j)] = self.lead.h01[(i, j)];
                        device[(off_next + i, off + j)] = h01_adj[(i, j)];
                    }
                }
            }
        }
        let mut v_left_device = Mat::<C64>::zeros(d, nd);
        let mut v_device_right = Mat::<C64>::zeros(nd, d);
        let last_off = (n_device_layers - 1) * d;
        for j in 0..d {
            for i in 0..d {
                v_left_device[(i, j)] = self.lead.h01[(i, j)];
                v_device_right[(last_off + i, j)] = self.lead.h01[(i, j)];
            }
        }
        Ok(TwoTerminalSystem {
            device,
            left: self.lead.clone(),
            v_left_device,
            right: self.lead.clone(),
            v_device_right,
            energy_unit: self.energy_unit.clone(),
        })
    }
}

/// Convert a 3D `RealSpaceHamiltonian` into a nearest-neighbor principal-layer lead
/// `(H00, H01)` along `axis` at transverse wavevector `k_perp`.
pub fn build_principal_layer(
    hr: &RealSpaceHamiltonian,
    axis: TransportAxis,
    k_perp: [f64; 2],
    policy: PackingPolicy,
    hermiticity_tol: f64,
) -> Result<PrincipalLayerLead, PrincipalLayerError> {
    let chain = fold_transverse(hr, axis, k_perp, hermiticity_tol)?;
    pack_folded_chain(&chain, policy, hermiticity_tol)
}

/// Pack an already transverse-folded [`Folded1DChain`] into a [`PrincipalLayerLead`].
pub fn pack_folded_chain(
    chain: &Folded1DChain,
    policy: PackingPolicy,
    hermiticity_tol: f64,
) -> Result<PrincipalLayerLead, PrincipalLayerError> {
    if !hermiticity_tol.is_finite() || hermiticity_tol < 0.0 {
        return Err(PrincipalLayerError::InvalidTolerance {
            what: "hermiticity_tol",
            value: hermiticity_tol,
        });
    }
    let (n_pl, max_dropped_opt) = match policy {
        PackingPolicy::Exact { min_layer_cells } => {
            if min_layer_cells == 0 {
                return Err(PrincipalLayerError::InvalidLayerCells { requested: 0 });
            }
            (min_layer_cells.max(chain.max_r_transport).max(1), None)
        }
        PackingPolicy::Truncated {
            max_layer_cells,
            max_dropped_norm,
        } => {
            if max_layer_cells == 0 {
                return Err(PrincipalLayerError::InvalidLayerCells { requested: 0 });
            }
            if !max_dropped_norm.is_finite() || max_dropped_norm < 0.0 {
                return Err(PrincipalLayerError::InvalidTolerance {
                    what: "max_dropped_norm",
                    value: max_dropped_norm,
                });
            }
            (
                max_layer_cells.min(chain.max_r_transport.max(1)),
                Some(max_dropped_norm),
            )
        }
    };

    // Compute dropped hopping norms if any |R_t| > n_pl.
    let n_pl_i32 = i32::try_from(n_pl)
        .map_err(|_| PrincipalLayerError::InvalidLayerCells { requested: n_pl })?;
    let mut dropped_shells = 0usize;
    let mut dropped_frob_sq = 0.0_f64;
    let mut dropped_spectral_sum = 0.0_f64;
    let mut dropped_l1_frobenius = 0.0_f64;
    for (&rt, mat) in &chain.blocks {
        if rt.unsigned_abs() as usize > n_pl {
            let fnrm = frobenius(mat);
            if fnrm > 0.0 {
                dropped_shells += 1;
                dropped_frob_sq += fnrm * fnrm;
                dropped_l1_frobenius += fnrm;
                dropped_spectral_sum += spectral_norm(mat)?;
            }
        }
    }
    let dropped_frobenius = dropped_frob_sq.sqrt();
    if let Some(max_dropped_norm) = max_dropped_opt
        && (dropped_frobenius > max_dropped_norm || dropped_spectral_sum > max_dropped_norm)
    {
        return Err(PrincipalLayerError::TruncationExceeded {
            max_layer_cells: n_pl,
            max_r_transport: chain.max_r_transport,
            dropped_frobenius,
            dropped_spectral_sum,
            max_dropped_norm,
        });
    }

    let nw = chain.num_wann;
    let dim = n_pl * nw;
    let mut h00 = Mat::<C64>::zeros(dim, dim);
    let mut h01 = Mat::<C64>::zeros(dim, dim);

    for a in 0..n_pl {
        for b in 0..n_pl {
            let d00 = (b as i32) - (a as i32);
            if d00.abs() <= n_pl_i32
                && let Some(blk) = chain.blocks.get(&d00)
            {
                for j in 0..nw {
                    for i in 0..nw {
                        h00[(a * nw + i, b * nw + j)] = blk[(i, j)];
                    }
                }
            }
            let d01 = n_pl_i32 + (b as i32) - (a as i32);
            if d01 <= n_pl_i32
                && let Some(blk) = chain.blocks.get(&d01)
            {
                for j in 0..nw {
                    for i in 0..nw {
                        h01[(a * nw + i, b * nw + j)] = blk[(i, j)];
                    }
                }
            }
        }
    }

    let h00_scale = frobenius(&h00)
        .max(chain.source_scale)
        .max(f64::MIN_POSITIVE);
    let h00_bound = ((n_pl * n_pl) as f64).sqrt() * hermiticity_tol.max(1e-12);
    let h00_rel = frobenius(&(&h00 - adjoint(&h00))) / h00_scale;
    if h00_rel > h00_bound {
        return Err(PrincipalLayerError::NotHermitian {
            r: [0, 0, 0],
            relative_deviation: h00_rel,
            tolerance: h00_bound,
        });
    }

    Ok(PrincipalLayerLead {
        lead: Lead { h00, h01 },
        num_wann: nw,
        n_pl,
        max_r_transport: chain.max_r_transport,
        axis: chain.axis,
        k_perp: chain.k_perp,
        energy_unit: chain.energy_unit.clone(),
        truncation: TruncationReport {
            dropped_shells,
            dropped_frobenius,
            dropped_spectral_sum,
            dropped_l1_frobenius,
        },
    })
}

/// Evaluate the folded principal-layer Bloch Hamiltonian
/// `H_PL(K_PL) = H00 + H01 exp(+i 2 pi K_PL) + H01^H exp(-i 2 pi K_PL)`.
pub fn folded_bloch_hamiltonian(
    lead: &Lead,
    k_pl_frac: f64,
) -> Result<Mat<C64>, PrincipalLayerError> {
    if !k_pl_frac.is_finite() {
        return Err(PrincipalLayerError::NonFinite {
            what: "k_pl_frac",
            r: None,
        });
    }
    let dim = lead.h00.nrows();
    greens::check_shape("folded H00", &lead.h00, dim, dim)?;
    greens::check_shape("folded H01", &lead.h01, dim, dim)?;
    let p_plus = C64::from_polar(1.0, TAU * k_pl_frac);
    let p_minus = p_plus.conj();
    let h01_adj = adjoint(&lead.h01);
    Ok(Mat::from_fn(dim, dim, |i, j| {
        lead.h00[(i, j)] + lead.h01[(i, j)] * p_plus + h01_adj[(i, j)] * p_minus
    }))
}

/// Independent folded-band parity check at primitive transport wavevector `k_t_frac`:
/// returns `max_i |E_folded[i] - E_direct_merged[i]|`, comparing the sorted eigenvalues
/// of `H_PL(n_PL * k_t_frac)` against the merged sorted eigenvalues of the direct 3D
/// Fourier evaluation `H(k_m)` at `k_t = k_t_frac + m / n_PL` (`m = 0..n_PL`).
pub fn folded_band_parity_error(
    hr: &RealSpaceHamiltonian,
    pl_lead: &PrincipalLayerLead,
    k_t_frac: f64,
    hermiticity_tol: f64,
) -> Result<f64, PrincipalLayerError> {
    if !k_t_frac.is_finite() {
        return Err(PrincipalLayerError::NonFinite {
            what: "k_t_frac",
            r: None,
        });
    }
    let h_pl = folded_bloch_hamiltonian(&pl_lead.lead, (pl_lead.n_pl as f64) * k_t_frac)?;
    let mut e_folded = hermitian_eigenvalues(&h_pl)?;
    e_folded.sort_by(f64::total_cmp);

    let t_idx = pl_lead.axis.index();
    let [p0, p1] = pl_lead.axis.transverse_axes();
    let mut e_direct = Vec::with_capacity(pl_lead.layer_dim());
    for m in 0..pl_lead.n_pl {
        let mut k = [0.0_f64; 3];
        k[t_idx] = k_t_frac + (m as f64) / (pl_lead.n_pl as f64);
        k[p0] = pl_lead.k_perp[0];
        k[p1] = pl_lead.k_perp[1];
        e_direct.extend(hr.bloch_eigenvalues(k, hermiticity_tol)?);
    }
    e_direct.sort_by(f64::total_cmp);

    let mut max_err = 0.0_f64;
    for (&ef, &ed) in e_folded.iter().zip(&e_direct) {
        max_err = max_err.max((ef - ed).abs());
    }
    Ok(max_err)
}

/// Weighted 2D transverse Brillouin-zone mesh `{(k_perp, w_k)}` with `sum w_k = 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransverseMesh {
    /// `(k_perp, normalized_weight)` pairs.
    pub points: Vec<([f64; 2], f64)>,
}

impl TransverseMesh {
    /// Gamma-only transverse mesh `[(0, 0)]` with weight `1.0` (exact for 1D systems).
    pub fn gamma_only() -> Self {
        Self {
            points: vec![([0.0, 0.0], 1.0)],
        }
    }

    /// Uniform `dims[0] x dims[1]` transverse mesh with fractional shift in `[0, 1)`.
    /// `shift = [0.0, 0.0]` is Gamma-centered; `shift = [0.5, 0.5]` is half-shifted MP.
    pub fn uniform(dims: [usize; 2], shift: [f64; 2]) -> Result<Self, PrincipalLayerError> {
        if dims[0] == 0 || dims[1] == 0 {
            return Err(PrincipalLayerError::InvalidKMesh {
                reason: "mesh dimensions must be positive",
            });
        }
        if !shift[0].is_finite() || !shift[1].is_finite() {
            return Err(PrincipalLayerError::NonFinite {
                what: "k_perp shift",
                r: None,
            });
        }
        let n_tot = dims[0]
            .checked_mul(dims[1])
            .ok_or(PrincipalLayerError::InvalidKMesh {
                reason: "mesh size overflow",
            })?;
        let w = 1.0 / (n_tot as f64);
        let mut points = Vec::with_capacity(n_tot);
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                let k0 = ((i0 as f64) + shift[0]) / (dims[0] as f64);
                let k1 = ((i1 as f64) + shift[1]) / (dims[1] as f64);
                points.push(([k0, k1], w));
            }
        }
        Ok(Self { points })
    }

    /// Custom weighted transverse mesh; weights must be strictly positive, finite,
    /// and sum to `1.0` within `1e-12` (fail-closed per ADR 0072 §2.7).
    pub fn from_points(points: Vec<([f64; 2], f64)>) -> Result<Self, PrincipalLayerError> {
        let mesh = Self { points };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Fail-closed validation of mesh non-emptiness, finiteness, positivity, and
    /// normalized weight sum `|sum w_q - 1| <= 1e-12`.
    pub fn validate(&self) -> Result<(), PrincipalLayerError> {
        if self.points.is_empty() {
            return Err(PrincipalLayerError::InvalidKMesh {
                reason: "transverse k-mesh must be non-empty",
            });
        }
        let mut w_sum = 0.0_f64;
        for &(k, w) in &self.points {
            if !k[0].is_finite() || !k[1].is_finite() {
                return Err(PrincipalLayerError::NonFinite {
                    what: "k_perp coordinate",
                    r: None,
                });
            }
            if !w.is_finite() || w <= 0.0 {
                return Err(PrincipalLayerError::InvalidKMesh {
                    reason: "k_perp weights must be finite and strictly positive",
                });
            }
            w_sum += w;
        }
        if (w_sum - 1.0).abs() > 1e-12 {
            return Err(PrincipalLayerError::InvalidKMesh {
                reason: "k_perp weights must sum to 1.0 within 1e-12",
            });
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// Per-`k_perp` diagnostic contribution to one energy point.
#[derive(Clone, Debug)]
pub struct KPerpTransmission {
    pub k_perp: [f64; 2],
    pub weight: f64,
    pub point: TransmissionPoint,
}

/// `k_perp`-averaged bulk zero-bias transmission and diagnostics at one energy.
#[derive(Clone, Debug)]
pub struct BulkTransmissionPoint {
    pub energy: f64,
    /// `sum_k w_k T_{LR}(E, k_perp)`.
    pub transmission: f64,
    /// `sum_k w_k T_{RL}(E, k_perp)`.
    pub transmission_reverse: f64,
    /// Worst `|T_{LR}(E, k_perp) - T_{RL}(E, k_perp)|` across `k_perp`.
    pub max_reverse_diff: f64,
    /// Worst `|Im T(E, k_perp)|` across `k_perp`.
    pub max_transmission_imag: f64,
    /// Worst Ward-identity relative error across `k_perp` (for points with `T > 1e-6`).
    pub max_ward_relative_error: f64,
    /// Minimum eigenvalue of `Gamma_L` or `Gamma_R` across `k_perp` (must be `>= -tol`).
    pub min_eig_gamma: f64,
    /// Maximum `Im Tr g_surface` across `k_perp` (must be `<= 0`, retarded sign).
    pub max_im_trace_surface: f64,
    /// Weighted average open channels when every `k_perp` resolved; `None` if any unresolved.
    pub mean_open_channels: Option<f64>,
    /// Number of `k_perp` points where unfolded Bloch `open_channels_bloch` was unresolved.
    pub unresolved_k_count: usize,
    /// Per-`k_perp` detailed results.
    pub per_k: Vec<KPerpTransmission>,
}

/// Complete output of a `k_perp`-averaged bulk zero-bias NEGF transport calculation.
#[derive(Clone, Debug)]
pub struct BulkTransmissionResult {
    pub axis: TransportAxis,
    pub num_wann: usize,
    pub n_pl: usize,
    pub max_r_transport: usize,
    pub energy_unit: String,
    pub k_mesh: TransverseMesh,
    pub max_dropped_frobenius: f64,
    pub max_dropped_spectral_sum: f64,
    pub points: Vec<BulkTransmissionPoint>,
}

/// Compute `k_perp`-averaged zero-bias bulk transmission `T(E) = sum_k w_k T(E, k_perp)`
/// from a 3D `RealSpaceHamiltonian`, using the Phase 1 Caroli solver on packed principal
/// layers and populating open-channel diagnostics from the unfolded Hermitian Bloch
/// dispersion (`Folded1DChain::open_channels_bloch`) at every transverse `k_perp`.
pub fn bulk_transmission(
    hr: &RealSpaceHamiltonian,
    axis: TransportAxis,
    k_mesh: &TransverseMesh,
    energies: &[f64],
    policy: PackingPolicy,
    solver_settings: &SolverSettings,
) -> Result<BulkTransmissionResult, PrincipalLayerError> {
    k_mesh.validate()?;
    if energies.is_empty() {
        return Err(PrincipalLayerError::EmptyEnergyGrid);
    }
    for &e in energies {
        if !e.is_finite() {
            return Err(PrincipalLayerError::NonFinite {
                what: "energy",
                r: None,
            });
        }
    }
    // Validate once up front so input errors fail cleanly before looping over k_perp.
    let summary = hr.validate(solver_settings.hermiticity_tol)?;

    let mut per_k_series: Vec<(PrincipalLayerLead, Vec<TransmissionPoint>)> =
        Vec::with_capacity(k_mesh.len());
    let mut max_dropped_frobenius = 0.0_f64;
    let mut max_dropped_spectral_sum = 0.0_f64;

    for &(k_perp, _w) in &k_mesh.points {
        let chain = fold_transverse(hr, axis, k_perp, solver_settings.hermiticity_tol)?;
        let pl = pack_folded_chain(&chain, policy, solver_settings.hermiticity_tol)?;
        max_dropped_frobenius = max_dropped_frobenius.max(pl.truncation.dropped_frobenius);
        max_dropped_spectral_sum = max_dropped_spectral_sum.max(pl.truncation.dropped_spectral_sum);
        let sys = pl.pristine_bulk_system();
        let mut pts =
            two_terminal::transmission_without_open_channels(&sys, energies, solver_settings)?;
        let truncated_chain;
        let ch_chain = if pl.truncation.dropped_shells == 0 {
            &chain
        } else {
            let max_rt = pl.n_pl as i32;
            truncated_chain = Folded1DChain {
                num_wann: chain.num_wann,
                axis: chain.axis,
                k_perp: chain.k_perp,
                max_r_transport: pl.n_pl,
                source_scale: chain.source_scale,
                blocks: chain
                    .blocks
                    .iter()
                    .filter(|&(&rt, _)| rt.abs() <= max_rt)
                    .map(|(&rt, m)| (rt, m.clone()))
                    .collect(),
                energy_unit: chain.energy_unit.clone(),
            };
            &truncated_chain
        };
        let bloch_grid = ch_chain.build_bloch_grid(DEFAULT_BLOCH_NK_SAMPLES)?;
        for pt in &mut pts {
            match ch_chain.open_channels_bloch_on_grid(pt.energy, &bloch_grid) {
                Ok(bch) => {
                    pt.open_channels_left = Some(bch.right_moving);
                    pt.open_channels_right = Some(bch.right_moving);
                    pt.channel_note = None;
                }
                Err(err) => {
                    pt.open_channels_left = None;
                    pt.open_channels_right = None;
                    pt.channel_note = Some(err.to_string());
                }
            }
        }
        per_k_series.push((pl, pts));
    }

    let n_pl = per_k_series[0].0.n_pl;
    let max_r_transport = summary.max_abs_r[axis.index()];
    let mut points = Vec::with_capacity(energies.len());

    for (ie, &energy) in energies.iter().enumerate() {
        let mut t_sum = 0.0_f64;
        let mut t_rev_sum = 0.0_f64;
        let mut max_rev_diff = 0.0_f64;
        let mut max_imag = 0.0_f64;
        let mut max_ward = 0.0_f64;
        let mut min_eig_gamma = f64::INFINITY;
        let mut max_im_tr_g = f64::NEG_INFINITY;
        let mut ch_sum = 0.0_f64;
        let mut unresolved = 0usize;
        let mut per_k = Vec::with_capacity(k_mesh.len());

        for ((k_perp, w), (_pl, series)) in k_mesh.points.iter().zip(&per_k_series) {
            let p = &series[ie];
            t_sum += w * p.transmission;
            t_rev_sum += w * p.transmission_reverse;
            max_rev_diff = max_rev_diff.max((p.transmission - p.transmission_reverse).abs());
            max_imag = max_imag.max(p.transmission_imag.abs());
            if p.transmission > 1e-6 {
                max_ward = max_ward.max(p.ward_relative_error);
            }
            min_eig_gamma = min_eig_gamma
                .min(p.min_eig_gamma_left)
                .min(p.min_eig_gamma_right);
            max_im_tr_g = max_im_tr_g
                .max(p.im_trace_surface_left)
                .max(p.im_trace_surface_right);
            match (p.open_channels_left, p.open_channels_right) {
                (Some(cl), Some(cr)) if cl == cr => {
                    ch_sum += w * (cl as f64);
                }
                _ => {
                    unresolved += 1;
                }
            }
            per_k.push(KPerpTransmission {
                k_perp: *k_perp,
                weight: *w,
                point: p.clone(),
            });
        }

        points.push(BulkTransmissionPoint {
            energy,
            transmission: t_sum,
            transmission_reverse: t_rev_sum,
            max_reverse_diff: max_rev_diff,
            max_transmission_imag: max_imag,
            max_ward_relative_error: max_ward,
            min_eig_gamma,
            max_im_trace_surface: max_im_tr_g,
            mean_open_channels: if unresolved == 0 { Some(ch_sum) } else { None },
            unresolved_k_count: unresolved,
            per_k,
        });
    }

    Ok(BulkTransmissionResult {
        axis,
        num_wann: hr.num_wann,
        n_pl,
        max_r_transport,
        energy_unit: hr.energy_unit.clone(),
        k_mesh: k_mesh.clone(),
        max_dropped_frobenius,
        max_dropped_spectral_sum,
        points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_transmission_64x64_npl4_decaying_hr_fast_and_matches_bloch_channels() {
        // 16-orbital, n_PL = 4 (64x64 principal-layer block) decaying 3D H(R)
        // mimicking real DFT Wannier models (Si/Al) where 128x128 QZ stalls.
        // Gershgorin bounds guarantee all 16 bands span at least [-0.34, +0.17] Ha
        // across all transverse k_perp, so E in [-0.10, 0.00, +0.08] has exactly
        // 16 open channels everywhere.
        let nw = 16usize;
        let hop = [-0.25_f64, -0.04, -0.005, -2e-4];
        let mut blocks = Vec::new();

        let h0 = Mat::from_fn(nw, nw, |i, j| {
            let v = if i == j {
                -0.12 + 0.015 * (i as f64)
            } else if i.abs_diff(j) == 1 {
                -0.03
            } else {
                0.0
            };
            C64::new(v, 0.0)
        });
        blocks.push(HoppingBlock {
            r: [0, 0, 0],
            degeneracy: 1,
            matrix: h0,
        });

        for (idx, &t) in hop.iter().enumerate() {
            let d = (idx + 1) as i32;
            let m = Mat::from_fn(nw, nw, |i, j| {
                let v = if i == j {
                    t
                } else if i.abs_diff(j) == 1 {
                    0.15 * t
                } else {
                    0.0
                };
                C64::new(v, 0.0)
            });
            blocks.push(HoppingBlock {
                r: [0, 0, d],
                degeneracy: 1,
                matrix: m.clone(),
            });
            blocks.push(HoppingBlock {
                r: [0, 0, -d],
                degeneracy: 1,
                matrix: m,
            });
        }

        let t_perp = Mat::from_fn(nw, nw, |i, j| {
            C64::new(if i == j { -0.02 } else { 0.0 }, 0.0)
        });
        for r in [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]] {
            blocks.push(HoppingBlock {
                r,
                degeneracy: 1,
                matrix: t_perp.clone(),
            });
        }

        let hr = RealSpaceHamiltonian {
            num_wann: nw,
            energy_unit: "Ha".to_string(),
            blocks,
        };
        let mesh = TransverseMesh::uniform([2, 2], [0.0, 0.0]).unwrap();
        let energies = [-0.10, 0.0, 0.08];
        let settings = SolverSettings::default();

        let t0 = std::time::Instant::now();
        let res = bulk_transmission(
            &hr,
            TransportAxis::A2,
            &mesh,
            &energies,
            PackingPolicy::default(),
            &settings,
        )
        .unwrap();
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(15),
            "64x64 bulk_transmission took unexpectedly long: {elapsed:?}"
        );
        assert_eq!(res.num_wann, nw);
        assert_eq!(res.n_pl, 4);
        assert_eq!(res.max_dropped_frobenius, 0.0);
        for p in &res.points {
            assert_eq!(
                p.unresolved_k_count, 0,
                "E={} had {} unresolved k_perp points",
                p.energy, p.unresolved_k_count
            );
            let ch = p
                .mean_open_channels
                .expect("expected resolved Bloch channels");
            assert!(
                (ch - 16.0).abs() <= 1e-12,
                "E={}: expected 16.0 open channels, got {ch}",
                p.energy
            );
            assert!(
                (p.transmission - ch).abs() <= 1e-4,
                "E={}: T={} vs Bloch channels={ch}",
                p.energy,
                p.transmission
            );
            assert!(p.max_ward_relative_error <= 1e-6);
            assert!(p.max_reverse_diff <= 1e-9);
            assert!(p.max_transmission_imag <= 1e-12);
            assert!(p.max_im_trace_surface <= 0.0);
            assert!(p.min_eig_gamma >= -1e-10);
        }
    }
}
