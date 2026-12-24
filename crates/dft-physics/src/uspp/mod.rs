//! Ultrasoft pseudopotential operators (USPP-S2b, ADR 0067 decisions 5-6,
//! design `docs/roadmap/uspp-paw-design.md` sections 5-6).
//!
//! Isolated from the norm-conserving path: nothing here is reached when every
//! species is norm-conserving, and `NonlocalOperator`,
//! `DistributedComplexHamiltonian` and the NC solvers are not modified.
//!
//! - [`overlap::OverlapOperator`]: `S = I + P Q P^H` on owned plane-wave rows,
//!   with the projector rows taken from the shared NC projector table
//!   (`NonlocalOperator::projector_rows`), `s_diag`, and the runtime SPD
//!   certificate `lambda_min(S) = min(1, lambda_min(I + W^H Q W))`, `W = U
//!   Sigma^1/2` from the projector Gram matrix `P^H P = U Sigma U^H` (Lean L1).
//! - [`hamiltonian::DistributedGeneralizedComplexHamiltonian`]: `H` and `S` in
//!   one pass sharing the projection `P^H X`, with a mutable full-symmetric
//!   per-atom `D_ij` (S2b: the bare `D^0` of the file).
//! - [`UsppSpeciesTables`]: per-species channel-space `q` and `D^0`, with
//!   `q_ij = int Q_ij^{L=0}(r) dr` computed from the file's `Q(r)` (never the
//!   stored `PP_Q`, ADR 0067 S1 note).
//! - [`augmentation::AugmentationTables`] (S2c): `Q_ab^I(G)` on the dense
//!   sphere, the augmentation density `n_aug(G)`, the integrals
//!   `int V Q_ab^I` of `D^eff`, and the deterministic `becsum` accumulation.
//! - [`derivatives`] (S4a): the generalized nonlocal + overlap force and the
//!   augmentation force (ADR 0067 decision 9, design 8.1).
//! - [`symmetry::BecsumSymmetrizer`]: Wigner-D group average of the becsum
//!   for nonmagnetic runs (building block only, not wired into any path).
pub mod augmentation;
pub mod derivatives;
pub mod hamiltonian;
pub mod overlap;
pub mod symmetry;

pub use augmentation::{AugmentationTables, accumulate_becsum, pack_blocks, unpack_blocks};
pub use hamiltonian::DistributedGeneralizedComplexHamiltonian;
pub use overlap::{OVERLAP_SPD_THRESHOLD, OverlapOperator, overlap_min_eigenvalue};

use dft_numerics::linalg::LinalgError;
use dft_solvers::SolverError;
use dft_upf::Pseudopotential;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum UsppError {
    /// Fail-closed SPD guard of the overlap operator (design 5.2).
    #[error(
        "USPP overlap S is not positive definite: lambda_min(S) = {min_eigenvalue:e} <= {threshold:e}"
    )]
    NonPositiveOverlap { min_eigenvalue: f64, threshold: f64 },
    #[error("USPP block of atom {atom} is not a finite symmetric {channels}x{channels} matrix")]
    InvalidBlock { atom: usize, channels: usize },
    #[error("USPP operator shape: {0}")]
    Shape(&'static str),
    #[error("USPP pseudopotential: {0}")]
    Pseudopotential(String),
    #[error(transparent)]
    Linalg(#[from] LinalgError),
    #[error(transparent)]
    Solver(#[from] SolverError),
}

/// Channel order of one species, identical to `NonlocalOperator::new`:
/// projector `i` in file order, then `m = -l..=l`. Entries `(i, l, m)`.
pub fn channel_layout(ls: &[usize]) -> Vec<(usize, usize, isize)> {
    ls.iter()
        .enumerate()
        .flat_map(|(i, &l)| {
            let li = l as isize;
            (-li..=li).map(move |m| (i, l, m))
        })
        .collect()
}

/// Expand a radial `np x np` matrix (row-major) to the channel space
/// (`nc x nc`, row-major) with the rule of `NonlocalOperator::new`:
/// `A_(i l m),(j l' m') = a_ij` when `l == l'` and `m == m'`, else 0.
pub fn expand_channels(ls: &[usize], radial: &[f64]) -> Result<Vec<f64>, UsppError> {
    let np = ls.len();
    if radial.len() != np * np {
        return Err(UsppError::Shape("radial matrix"));
    }
    let channels = channel_layout(ls);
    let nc = channels.len();
    let mut out = vec![0.; nc * nc];
    for (a, &(i, l, m)) in channels.iter().enumerate() {
        for (b, &(j, ll, mm)) in channels.iter().enumerate() {
            if l == ll && m == mm {
                out[a * nc + b] = radial[i * np + j];
            }
        }
    }
    Ok(out)
}

/// Diagnostic `BAANDI_USPP_QIJ_SOURCE=stored` (USPP-QIJ): use the file's
/// `PP_Q` instead of `int Q_ij^0 dr` for the monopole. Default `integral`.
pub fn qij_source_stored() -> bool {
    dft_numerics::switches::choice(dft_numerics::switches::Id::USPP_QIJ_SOURCE) == "stored"
}

/// Per-pair monopole scale `PP_Q_ij / int Q_ij^0 dr` of the diagnostic
/// `USPP_QIJ_SOURCE=stored` (radial `np x np`, row-major): 1 for every pair
/// under the default `integral`, for `l_i != l_j` pairs and for pairs whose
/// integral is zero. Applied to the `L = 0` radial transform of the
/// augmentation tables so that `Omega Q_ab(G = 0)` equals the `q` of `S`.
pub fn qij_monopole_scales(pp: &Pseudopotential) -> Result<Vec<f64>, UsppError> {
    let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
    let np = ls.len();
    let mut out = vec![1.; np * np];
    if !qij_source_stored() {
        return Ok(out);
    }
    let augmentation = pp.augmentation().ok_or_else(|| {
        UsppError::Pseudopotential("dataset has no augmentation (not USPP/PAW)".into())
    })?;
    for i in 0..np {
        for j in 0..np {
            if ls[i] != ls[j] || augmentation.channel(i, j, 0).is_none() {
                continue;
            }
            let integral = pp
                .augmentation_transform(i.min(j), i.max(j), 0, 0.)
                .map_err(|e| UsppError::Pseudopotential(e.to_string()))?
                / (4. * std::f64::consts::PI);
            if integral != 0. {
                out[i * np + j] = augmentation.q_integrals[i * np + j] / integral;
            }
        }
    }
    Ok(out)
}

/// Per-species channel-space tables of an ultrasoft dataset.
#[derive(Clone, Debug)]
pub struct UsppSpeciesTables {
    pub channel_count: usize,
    /// `q_ij = int Q_ij^{L=0}(r) dr` (radial, `np x np`, symmetric), from the
    /// file's `Q(r)`; zero for `l_i != l_j`.
    pub q_radial: Vec<f64>,
    /// `q` expanded to channels (`nc x nc`, row-major, symmetric).
    pub q_channels: Vec<f64>,
    /// Bare `D^0` (Ha) expanded to channels and symmetrized `(a + a^T)/2`.
    pub d0_channels: Vec<f64>,
}
impl UsppSpeciesTables {
    pub fn from_pseudopotential(pp: &Pseudopotential) -> Result<Self, UsppError> {
        let augmentation = pp.augmentation().ok_or_else(|| {
            UsppError::Pseudopotential("dataset has no augmentation (not USPP/PAW)".into())
        })?;
        let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
        let np = ls.len();
        let mut q_radial = vec![0.; np * np];
        for i in 0..np {
            for j in i..np {
                if ls[i] != ls[j] || augmentation.channel(i, j, 0).is_none() {
                    continue;
                }
                // Q^{L=0}(q = 0) = 4 pi int Q_ij^0(r) dr (j_0(0) = 1).
                let q = pp
                    .augmentation_transform(i, j, 0, 0.)
                    .map_err(|e| UsppError::Pseudopotential(e.to_string()))?
                    / (4. * std::f64::consts::PI);
                // Diagnostic USPP_QIJ_SOURCE=stored: the file's PP_Q.
                let q = if qij_source_stored() {
                    augmentation.q_integrals[i * np + j]
                } else {
                    q
                };
                q_radial[i * np + j] = q;
                q_radial[j * np + i] = q;
            }
        }
        let mut d0 = pp.dij_hartree().to_vec();
        if d0.len() != np * np {
            return Err(UsppError::Shape("D_ij size"));
        }
        for i in 0..np {
            for j in 0..i {
                let z = 0.5 * (d0[i * np + j] + d0[j * np + i]);
                d0[i * np + j] = z;
                d0[j * np + i] = z;
            }
        }
        let q_channels = expand_channels(&ls, &q_radial)?;
        let d0_channels = expand_channels(&ls, &d0)?;
        Ok(Self {
            channel_count: channel_layout(&ls).len(),
            q_radial,
            q_channels,
            d0_channels,
        })
    }
}

/// Check that every block is a finite, exactly symmetric `n x n` matrix.
pub fn validate_blocks(channels: &[usize], blocks: &[Vec<f64>]) -> Result<(), UsppError> {
    if channels.len() != blocks.len() {
        return Err(UsppError::Shape("one block per atom"));
    }
    for (atom, (&n, b)) in channels.iter().zip(blocks).enumerate() {
        let bad = b.len() != n * n
            || b.iter().any(|v| !v.is_finite())
            || (0..n).any(|i| (0..i).any(|j| b[i * n + j] != b[j * n + i]));
        if bad {
            return Err(UsppError::InvalidBlock { atom, channels: n });
        }
    }
    Ok(())
}
