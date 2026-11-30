//! MF10 DFT+U building blocks (ADR 0066, `docs/roadmap/dftu-design.md`):
//! atomic and Loewdin-orthonormalized atomic projectors, on-site occupation
//! matrices, the simplified rotationally invariant (Dudarev) energy and
//! potential, real-harmonic rotations and symmetrization, and the Hubbard
//! operator added to `H |psi>`.
//!
//! Units: Hartree atomic units. No I/O, serde or logging (ADR 0017). Methods
//! from the published papers only (no DFT+U source code was read):
//! S. L. Dudarev et al., Phys. Rev. B 57, 1505 (1998) (functional with
//! `U_eff = U - J`, fully localized limit double counting built in);
//! M. Cococcioni and S. de Gironcoli, Phys. Rev. B 71, 035105 (2005)
//! (plane-wave occupation matrices from atomic projectors); I. Timrov et al.,
//! Phys. Rev. B 102, 235159 (2020) (Loewdin orthonormalized atomic orbitals);
//! P.-O. Loewdin, J. Chem. Phys. 18, 365 (1950).
//!
//! Spin convention: an [`Occupations`] with one spin block stores the
//! per-spin matrix of an unpolarized state (`n^up = n^down = n / 2`); every
//! energy, trace and remainder then counts it twice (`multiplicity() == 2`).
pub mod energy;
pub mod occupations;
pub mod operator;
pub mod projectors;
pub mod rotation;

pub use energy::{EnergyTerms, energy, potential, remainder, trace_product, u_derivative};
pub use occupations::Occupations;
pub use operator::{HubbardOperator, PlaneWaveProjectors, ProjectorSpace};
pub use projectors::{AoChannel, ProjectorColumns, ProjectorKind};
pub use rotation::{Symmetrizer, SymmetryAction};

use std::fmt;

/// Smallest admissible eigenvalue of the AO overlap `O(k)` for the Loewdin
/// orthonormalization (the R4A singular tolerance, design 3.3). No clipping.
pub const SINGULAR_TOLERANCE: f64 = 1e-10;
/// Admissible deviation of `int chi(r)^2 dr` from one for a Hubbard channel.
pub const CHI_NORM_TOLERANCE: f64 = 1e-6;
/// Largest supported angular momentum of a Hubbard shell or AO channel.
pub const MAX_L: usize = 3;

#[derive(Debug, Clone, PartialEq)]
pub enum HubbardError {
    /// Inconsistent shapes or arguments supplied by the caller.
    Invalid(String),
    /// A dataset or model that slice 1 cannot represent (named in the text).
    Capability(String),
    /// The AO overlap at a k point has an eigenvalue at or below
    /// [`SINGULAR_TOLERANCE`].
    Singular { k: usize, min_eigenvalue: f64 },
    /// Backend or nonfinite arithmetic failure.
    Numerical(String),
}
impl fmt::Display for HubbardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => write!(f, "hubbard: {s}"),
            Self::Capability(s) => write!(f, "hubbard: unsupported: {s}"),
            Self::Singular { k, min_eigenvalue } => write!(
                f,
                "hubbard: ortho-atomic projector: AO overlap at k index {k} has smallest eigenvalue {min_eigenvalue:e} <= {SINGULAR_TOLERANCE:e}; the atomic orbital set is linearly dependent in this basis (no clipping applied)"
            ),
            Self::Numerical(s) => write!(f, "hubbard: numerical: {s}"),
        }
    }
}
impl std::error::Error for HubbardError {}
pub(crate) fn invalid(s: impl Into<String>) -> HubbardError {
    HubbardError::Invalid(s.into())
}
pub(crate) fn numerical(e: impl fmt::Display) -> HubbardError {
    HubbardError::Numerical(e.to_string())
}

/// One Hubbard shell on one atom: angular momentum `l` (`2l + 1` real
/// harmonics in the order `m = -l..l`) and `U_eff = U - J` in Ha.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    /// Input atom index (the atom carrying the shell).
    pub atom: usize,
    pub l: usize,
    pub u_eff_ha: f64,
}
impl Site {
    pub fn dim(&self) -> usize {
        2 * self.l + 1
    }
}
/// Column offsets of every site in the packed Hubbard column table and the
/// total column count.
pub fn site_offsets(sites: &[Site]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(sites.len());
    let mut total = 0;
    for s in sites {
        offsets.push(total);
        total += s.dim();
    }
    (offsets, total)
}
