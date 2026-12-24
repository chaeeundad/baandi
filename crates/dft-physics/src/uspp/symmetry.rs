//! Wigner-D group averaging of the augmentation occupancies (becsum) for
//! nonmagnetic USPP/PAW (`docs/roadmap/uspp-paw-symmetry-spec.md`, section 8).
//!
//! Building block only: nothing in the SCF, force, stress or CLI path calls
//! this module, and crystal symmetry stays rejected for augmented runs (PR
//! #211 and #224 guards).
//!
//! Conventions (pinned by `tests/uspp_symmetry_covariance.rs`):
//! - channels per atom in [`super::channel_layout`] order (projector `i`,
//!   then `m = -l..=l`), packed per atom as row-major `nc x nc` blocks in
//!   atom order (the [`super::pack_blocks`] layout of `accumulate_becsum`);
//! - an operation `S = {R|t}` maps atom `a` to `atom_permutation[a]`;
//!   lattice translations and the fractional translation enter only through
//!   that map (the Bloch phase cancels in the bilinear becsum);
//! - `D(R)` is block-diagonal over the projectors with one real-harmonic
//!   `D^l(R)` (`hubbard::rotation::real_harmonic_rotation`, Cartesian `R`
//!   from `cartesian_rotation`) per projector; improper operations carry
//!   `(-1)^l` through `D^l(R)` itself;
//! - covariance `rho^{S(I)}(S psi) = D(R) rho^I(psi) D(R)^T`, so the group
//!   average is `rho^J_sym = (1/|G|) sum_S D(R_S) rho^{S^-1(J)} D(R_S)^T`.
//!
//! Fail closed: operations with `SpinAction::Swap` or `antiunitary = true`
//! are rejected (no symmetrizer path for them has been verified), as are a
//! set that is not closed under composition, duplicates, a broken atom
//! permutation, an atom image with a different channel layout, `l > 3`,
//! more than [`MAX_CHANNELS_PER_ATOM`] channels on one atom, integer
//! overflow in the group arithmetic, and a Cartesian rotation that is not
//! finite and orthogonal. Supported `l` and the channel count are checked
//! before any dimension arithmetic or allocation. The input becsum must be
//! finite and symmetric (real Hermitian).
use crate::hubbard::rotation::{cartesian_rotation, real_harmonic_rotation};
use dft_geometry::symmetry::{SpinAction, SymmetryOperation};
use thiserror::Error;

/// Largest projector angular momentum with a real-harmonic `D^l`.
pub const MAX_PROJECTOR_L: usize = 3;
/// Largest number of channels `nc = sum (2l + 1)` on one atom. Real
/// USPP/PAW files have at most a few tens; the cap bounds the `nc x nc`
/// allocations of [`channel_rotation`] and the packed becsum.
pub const MAX_CHANNELS_PER_ATOM: usize = 1024;
/// Orthogonality tolerance of the Cartesian rotation (`R^T R = I`).
const ORTHOGONALITY_TOL: f64 = 1e-10;
/// Relative symmetry tolerance of an input becsum block.
const SYMMETRY_TOL: f64 = 1e-12;

#[derive(Debug, Error, PartialEq)]
#[error("becsum symmetrizer: {0}")]
pub struct BecsumSymmetryError(pub String);

fn fail<T>(msg: impl Into<String>) -> Result<T, BecsumSymmetryError> {
    Err(BecsumSymmetryError(msg.into()))
}

/// Channel count `nc = sum (2l + 1)` of one atom. Every `l` is checked
/// against [`MAX_PROJECTOR_L`] before any arithmetic, and `nc` against
/// [`MAX_CHANNELS_PER_ATOM`] with checked additions, so no input can
/// overflow or trigger a large allocation. An empty `ls` (an atom without
/// projectors) has `nc = 0`.
fn channel_count(ls: &[usize]) -> Result<usize, BecsumSymmetryError> {
    let mut nc = 0_usize;
    for &l in ls {
        if l > MAX_PROJECTOR_L {
            return fail(format!("projector l = {l} > {MAX_PROJECTOR_L}"));
        }
        nc += 2 * l + 1;
        if nc > MAX_CHANNELS_PER_ATOM {
            return fail(format!(
                "more than {MAX_CHANNELS_PER_ATOM} channels on one atom"
            ));
        }
    }
    Ok(nc)
}

/// `R` is finite and orthogonal (`R^T R = I` to [`ORTHOGONALITY_TOL`]).
fn check_orthogonal(r: &[[f64; 3]; 3]) -> Result<(), BecsumSymmetryError> {
    if r.iter().flatten().any(|v| !v.is_finite()) {
        return fail("Cartesian rotation is not finite");
    }
    let orthogonal = (0..3).all(|p| {
        (0..3).all(|q| {
            let s: f64 = (0..3).map(|k| r[k][p] * r[k][q]).sum();
            (s - if p == q { 1. } else { 0. }).abs() <= ORTHOGONALITY_TOL
        })
    });
    if !orthogonal {
        return fail("Cartesian rotation is not orthogonal");
    }
    Ok(())
}

/// Block-diagonal channel rotation `D(R)` (row-major `nc x nc`) of one atom
/// with projector angular momenta `ls`.
///
/// Contract: every `l <= MAX_PROJECTOR_L`, at most
/// [`MAX_CHANNELS_PER_ATOM`] channels, and `R` finite and orthogonal
/// (proper or improper); otherwise `Err`, before any allocation. An empty
/// `ls` gives `Ok(vec![])` (the `0 x 0` rotation of an atom without
/// projectors), after the same check of `R`.
pub fn channel_rotation(
    ls: &[usize],
    rotation_cartesian: &[[f64; 3]; 3],
) -> Result<Vec<f64>, BecsumSymmetryError> {
    let nc = channel_count(ls)?;
    check_orthogonal(rotation_cartesian)?;
    let mut out = vec![0.; nc * nc];
    let mut at = 0;
    for &l in ls {
        let d = 2 * l + 1;
        let block = real_harmonic_rotation(l, rotation_cartesian)
            .map_err(|e| BecsumSymmetryError(e.to_string()))?;
        for a in 0..d {
            out[(at + a) * nc + at..(at + a) * nc + at + d]
                .copy_from_slice(&block[a * d..(a + 1) * d]);
        }
        at += d;
    }
    Ok(out)
}

struct PreparedOp {
    image: Vec<usize>,
    /// `D(R)` per atom (layouts can differ between species).
    d: Vec<Vec<f64>>,
}

/// Group average of packed per-atom becsum blocks for one spin channel.
pub struct BecsumSymmetrizer {
    channels: Vec<usize>,
    offsets: Vec<usize>,
    ops: Vec<PreparedOp>,
}

/// Exact: a product of three `i32` is below `2^93`, far inside `i128`.
fn int_det(r: &[[i32; 3]; 3]) -> i128 {
    let r = |i: usize, j: usize| i128::from(r[i][j]);
    r(0, 0) * (r(1, 1) * r(2, 2) - r(1, 2) * r(2, 1))
        - r(0, 1) * (r(1, 0) * r(2, 2) - r(1, 2) * r(2, 0))
        + r(0, 2) * (r(1, 0) * r(2, 1) - r(1, 1) * r(2, 0))
}
/// Integer product, `None` if an entry leaves `i32` (sums of three
/// products of `i32` are exact in `i128`).
fn int_mul(a: &[[i32; 3]; 3], b: &[[i32; 3]; 3]) -> Option<[[i32; 3]; 3]> {
    let mut out = [[0_i32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let v: i128 = (0..3)
                .map(|k| i128::from(a[i][k]) * i128::from(b[k][j]))
                .sum();
            out[i][j] = i32::try_from(v).ok()?;
        }
    }
    Some(out)
}

impl BecsumSymmetrizer {
    /// `lattice_columns`: lattice vectors as the columns of `A`;
    /// `atom_ls[a]`: projector angular momenta of atom `a` in file order;
    /// `operations`: the whole group (mesh or crystal), each applied once.
    pub fn new(
        lattice_columns: &[[f64; 3]; 3],
        atom_ls: &[Vec<usize>],
        operations: &[SymmetryOperation],
    ) -> Result<Self, BecsumSymmetryError> {
        let atoms = atom_ls.len();
        if atoms == 0 || operations.is_empty() {
            return fail("no atoms or empty group");
        }
        // Supported l and channel counts first: every later size is bounded.
        let mut channels = Vec::with_capacity(atoms);
        let mut offsets = Vec::with_capacity(atoms);
        let mut total = 0_usize;
        for (a, ls) in atom_ls.iter().enumerate() {
            let n =
                channel_count(ls).map_err(|e| BecsumSymmetryError(format!("atom {a}: {}", e.0)))?;
            offsets.push(total);
            total = total
                .checked_add(n * n)
                .ok_or_else(|| BecsumSymmetryError("packed becsum length overflows".into()))?;
            channels.push(n);
        }
        for (i, o) in operations.iter().enumerate() {
            if o.spin_action != SpinAction::Identity {
                return fail(format!(
                    "operation {i}: spin-exchange operations are not supported"
                ));
            }
            if o.antiunitary {
                return fail(format!(
                    "operation {i}: antiunitary operations are not supported"
                ));
            }
            if int_det(&o.rotation).abs() != 1 {
                return fail(format!("operation {i}: rotation is not unimodular"));
            }
            let mut seen = vec![false; atoms];
            if o.atom_permutation.len() != atoms
                || o.atom_permutation
                    .iter()
                    .any(|&j| j >= atoms || std::mem::replace(&mut seen[j], true))
            {
                return fail(format!("operation {i}: atom map is not a permutation"));
            }
            for (a, &j) in o.atom_permutation.iter().enumerate() {
                if atom_ls[a] != atom_ls[j] {
                    return fail(format!(
                        "operation {i}: atom {a} maps to atom {j} with another channel layout"
                    ));
                }
            }
        }
        let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        let key = |o: &SymmetryOperation| (o.rotation, o.atom_permutation.clone());
        for (i, a) in operations.iter().enumerate() {
            if operations[..i].iter().any(|b| key(a) == key(b)) {
                return fail(format!("operation {i}: duplicate rotation and atom map"));
            }
        }
        if !operations.iter().any(|o| {
            o.rotation == identity && o.atom_permutation.iter().enumerate().all(|(a, &j)| a == j)
        }) {
            return fail("group has no identity");
        }
        for a in operations {
            for b in operations {
                let Some(r) = int_mul(&a.rotation, &b.rotation) else {
                    return fail("integer overflow in the composition of two rotations");
                };
                let p: Vec<usize> = b
                    .atom_permutation
                    .iter()
                    .map(|&j| a.atom_permutation[j])
                    .collect();
                if !operations
                    .iter()
                    .any(|c| c.rotation == r && c.atom_permutation == p)
                {
                    return fail("operations are not closed under composition");
                }
            }
        }
        let mut ops = Vec::with_capacity(operations.len());
        for (i, o) in operations.iter().enumerate() {
            let r = cartesian_rotation(lattice_columns, &o.rotation)
                .map_err(|e| BecsumSymmetryError(e.to_string()))?;
            check_orthogonal(&r).map_err(|e| {
                BecsumSymmetryError(format!("operation {i}: {} for this lattice", e.0))
            })?;
            let mut cache: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();
            let mut d = Vec::with_capacity(atoms);
            for ls in atom_ls {
                let block = match cache.iter().find(|(k, _)| k == ls) {
                    Some((_, b)) => b.clone(),
                    None => {
                        let b = channel_rotation(ls, &r)?;
                        cache.push((ls.clone(), b.clone()));
                        b
                    }
                };
                d.push(block);
            }
            ops.push(PreparedOp {
                image: o.atom_permutation.clone(),
                d,
            });
        }
        Ok(Self {
            channels,
            offsets,
            ops,
        })
    }

    /// Group order `|G|`.
    pub fn order(&self) -> usize {
        self.ops.len()
    }

    /// Packed length `sum_a nc_a^2` of one spin channel.
    pub fn packed_len(&self) -> usize {
        self.channels.iter().map(|n| n * n).sum()
    }

    /// `rho^J_sym = (1/|G|) sum_S D(R_S) rho^{S^-1(J)} D(R_S)^T` of the packed
    /// blocks of one spin channel; the result is exactly symmetric.
    pub fn symmetrize(&self, blocks: &[f64]) -> Result<Vec<f64>, BecsumSymmetryError> {
        if blocks.len() != self.packed_len() {
            return fail("packed becsum length");
        }
        if blocks.iter().any(|v| !v.is_finite()) {
            return fail("becsum is not finite");
        }
        let scale = blocks.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, (&n, &at)) in self.channels.iter().zip(&self.offsets).enumerate() {
            for i in 0..n {
                for j in i + 1..n {
                    if (blocks[at + i * n + j] - blocks[at + j * n + i]).abs()
                        > SYMMETRY_TOL * scale
                    {
                        return fail(format!("becsum block of atom {a} is not symmetric"));
                    }
                }
            }
        }
        let weight = 1. / self.ops.len() as f64;
        let mut out = vec![0.; blocks.len()];
        let mut tmp = Vec::new();
        for op in &self.ops {
            for (a, (&n, &at)) in self.channels.iter().zip(&self.offsets).enumerate() {
                let d = &op.d[a];
                let rho = &blocks[at..at + n * n];
                // tmp = rho D^T, then out[S(a)] += w D tmp.
                tmp.clear();
                tmp.resize(n * n, 0.);
                for i in 0..n {
                    for j in 0..n {
                        tmp[i * n + j] = (0..n).map(|k| rho[i * n + k] * d[j * n + k]).sum();
                    }
                }
                let target = self.offsets[op.image[a]];
                for i in 0..n {
                    for j in 0..n {
                        let v: f64 = (0..n).map(|k| d[i * n + k] * tmp[k * n + j]).sum();
                        out[target + i * n + j] += weight * v;
                    }
                }
            }
        }
        for (&n, &at) in self.channels.iter().zip(&self.offsets) {
            for i in 0..n {
                for j in i + 1..n {
                    let v = 0.5 * (out[at + i * n + j] + out[at + j * n + i]);
                    out[at + i * n + j] = v;
                    out[at + j * n + i] = v;
                }
            }
        }
        Ok(out)
    }
}
