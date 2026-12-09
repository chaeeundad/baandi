//! Augmentation charges of ultrasoft datasets on the dense density sphere
//! (USPP-S2c, ADR 0067 decision 7, design `docs/roadmap/uspp-paw-design.md`
//! 7.1; Lean item L3).
//!
//! Conventions (BAANDI's, `docs/physics-conventions.md`): `n(G) = (1/Omega)
//! int n(r) exp(-i G.r) dr`, so `n(G = 0) = N / Omega`. For atom `I` at
//! `tau_I` and the channels `a = (i, l, m)`, `b = (j, l', m')` of its species
//! (the channel order of `NonlocalOperator::new`, see
//! [`super::channel_layout`]), the augmentation function
//! `Q_ab(r) = sum_LM G(l m, l' m'; L M) Q_ij^L(|r|) / |r|^2 Y_LM(r^)` has the
//! transform
//!
//! `Q_ab^I(G) = exp(-i G.tau_I) / Omega sum_LM (-i)^L G(l m, l' m'; L M)
//!              Y_LM(G^) Q_ij^L(|G|)`
//!
//! with `Q_ij^L(q) = 4 pi int Q_ij^L(r) j_L(q r) dr` from the file's `Q(r)`
//! ([`dft_upf::Pseudopotential::augmentation_transform`]), the real Gaunt
//! coefficients of `dft_upf::gaunt` and BAANDI's real harmonics. At `G = 0`
//! only `L = 0` survives and `Omega Q_ab(0) = q_ab = int Q_ab^0(r) dr`, the
//! same `q` as the overlap operator (never the stored `PP_Q`).
//!
//! With the real symmetric occupancy `rho_ab^I` ("becsum",
//! [`accumulate_becsum`]):
//! - `n_aug(G) = sum_I sum_ab rho_ab^I Q_ab^I(G)` ([`AugmentationTables::density`]);
//! - `int V Q_ab^I = Omega sum_G Re(conj(V(G)) Q_ab^I(G))`
//!   ([`AugmentationTables::potential_integrals`]), the exact discrete
//!   counterpart (Parseval on the dense grid) of `int V n_aug` because `n_aug`
//!   is band-limited to the same G list. `D^eff = D^0 + int V_eff Q` is then
//!   the exact derivative of `int V_eff n_aug` with respect to `rho`.
//!
//! Determinism: every `G` entry of `n_aug` is formed on the rank that owns it
//! in a fixed (atom, pair) order; the potential integrals are rank-local
//! partials in local G order that the caller reduces with the ascending-rank
//! tree sum. `becsum` accumulates bands in their fixed order.
//!
//! Storage: one structure-factor-free table per augmented species and channel
//! pair `a <= b` on the local G list, plus one phase vector per augmented atom
//! (no per-atom pair tables). S6 may replace the direct radial transforms by
//! interpolation tables; S2 keeps the exact transform per distinct |G|.
use super::{UsppError, channel_layout};
use crate::hamiltonian::Species;
use dft_numerics::linalg::ComplexMatrix;
use dft_upf::{gaunt::real_gaunt, radial::real_spherical_harmonics_extended_upto};
use num_complex::Complex64 as C;
use std::collections::HashMap;

struct SpeciesTable {
    /// Channel pairs `(a, b)`, `a <= b`, whose table is not identically zero.
    pairs: Vec<(usize, usize)>,
    /// Per pair: `Omega^-1 sum_LM (-i)^L G Y_LM Q^L` on the local G list.
    values: Vec<Vec<C>>,
}

struct AtomEntry {
    species: usize,
    channels: usize,
    /// `exp(-i G.tau)` on the local G list (augmented species only).
    phase: Option<Vec<C>>,
}

/// Augmentation tables of every atom (projector-operator atom order) on a
/// rank's local list of dense-sphere G vectors.
pub struct AugmentationTables {
    volume: f64,
    len: usize,
    /// Cartesian G (Bohr^-1) of the local list (USPP-S4a force gradients).
    gvectors: Vec<[f64; 3]>,
    species: Vec<Option<SpeciesTable>>,
    atoms: Vec<AtomEntry>,
}

fn phase(g: [f64; 3], tau: [f64; 3]) -> C {
    let angle: f64 = g.iter().zip(tau).map(|(g, r)| g * r).sum();
    C::from_polar(1.0, -angle)
}

/// `(-i)^L`.
fn minus_i_pow(l: usize) -> C {
    match l % 4 {
        0 => C::new(1., 0.),
        1 => C::new(0., -1.),
        2 => C::new(-1., 0.),
        _ => C::new(0., 1.),
    }
}

impl AugmentationTables {
    /// `species` in the order of `NonlocalOperator::new` (the atom order of
    /// the projector table and of every `D`/`q`/`rho` block). Norm-conserving
    /// species get zero blocks. `gvectors`: Cartesian G (Bohr^-1) of the local
    /// dense-sphere list. Local (no collective).
    pub fn new(
        species: &[Species<'_>],
        gvectors: &[[f64; 3]],
        volume: f64,
    ) -> Result<Self, UsppError> {
        if !volume.is_finite() || volume <= 0. || gvectors.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(UsppError::Shape("augmentation volume or G vectors"));
        }
        let len = gvectors.len();
        let norms: Vec<f64> = gvectors
            .iter()
            .map(|g| g.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let mut tables = Vec::with_capacity(species.len());
        let mut atoms = Vec::new();
        for (s, sp) in species.iter().enumerate() {
            let pp = sp.potential;
            let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
            let layout = channel_layout(&ls);
            let nc = layout.len();
            let table = match pp.augmentation() {
                None => None,
                Some(aug) => {
                    let np = ls.len();
                    let lmax = aug.max_l();
                    if lmax > dft_upf::MAX_AUGMENTATION_L {
                        return Err(UsppError::Pseudopotential("augmentation L above 6".into()));
                    }
                    let nlm = (lmax + 1) * (lmax + 1);
                    // Radial transforms per distinct |G| (exact bits of |G|^2),
                    // for every (i <= j, L) channel the file carries.
                    let mut keys: Vec<(usize, usize, usize)> = Vec::new();
                    for i in 0..np {
                        for j in i..np {
                            for l in ls[i].abs_diff(ls[j])..=ls[i] + ls[j] {
                                if (ls[i] + ls[j] + l).is_multiple_of(2)
                                    && aug.channel(i, j, l).is_some()
                                {
                                    keys.push((i, j, l));
                                }
                            }
                        }
                    }
                    let key_index: HashMap<(usize, usize, usize), usize> =
                        keys.iter().enumerate().map(|(k, &v)| (v, k)).collect();
                    // 1 everywhere unless the USPP_QIJ_SOURCE=stored diagnostic.
                    let scales = super::qij_monopole_scales(pp)?;
                    let mut shells: HashMap<u64, usize> = HashMap::new();
                    let mut radial: Vec<f64> = Vec::new();
                    let mut shell_of = Vec::with_capacity(len);
                    for (g, &q) in gvectors.iter().zip(&norms) {
                        let key = g.iter().map(|v| v * v).sum::<f64>().to_bits();
                        let next = shells.len();
                        let slot = *shells.entry(key).or_insert_with(|| {
                            for &(i, j, l) in &keys {
                                let value =
                                    pp.augmentation_transform(i, j, l, q).unwrap_or(f64::NAN);
                                radial.push(if l == 0 {
                                    value * scales[i * np + j]
                                } else {
                                    value
                                });
                            }
                            next
                        });
                        shell_of.push(slot);
                    }
                    if radial.iter().any(|v| !v.is_finite()) {
                        return Err(UsppError::Pseudopotential(
                            "augmentation radial transform failed".into(),
                        ));
                    }
                    let nk = keys.len();
                    let mut ylm = vec![0.; nlm];
                    let mut harmonics = vec![0.; len * nlm];
                    for (g, (v, &q)) in gvectors.iter().zip(&norms).enumerate() {
                        // Direction at zero is arbitrary: every L > 0 radial
                        // transform vanishes there.
                        let direction = if q == 0. { [0., 0., 1.] } else { *v };
                        real_spherical_harmonics_extended_upto(lmax, direction, &mut ylm)
                            .map_err(|e| UsppError::Pseudopotential(e.to_string()))?;
                        harmonics[g * nlm..(g + 1) * nlm].copy_from_slice(&ylm);
                    }
                    let mut pairs = Vec::new();
                    let mut values = Vec::new();
                    for a in 0..nc {
                        let (i, l1, m1) = layout[a];
                        for (b, &(j, l2, m2)) in layout.iter().enumerate().skip(a) {
                            // (L, M, k-index, Gaunt) terms of this pair.
                            let mut terms = Vec::new();
                            for l in l1.abs_diff(l2)..=(l1 + l2) {
                                if !(l1 + l2 + l).is_multiple_of(2) {
                                    continue;
                                }
                                let Some(&k) = key_index.get(&(i.min(j), i.max(j), l)) else {
                                    continue;
                                };
                                for m in -(l as isize)..=l as isize {
                                    let gaunt = real_gaunt(l1, m1, l2, m2, l, m)
                                        .map_err(|e| UsppError::Pseudopotential(e.to_string()))?;
                                    if gaunt != 0. {
                                        terms.push((
                                            l,
                                            (l * l + l).wrapping_add_signed(m),
                                            k,
                                            gaunt,
                                        ));
                                    }
                                }
                            }
                            if terms.is_empty() {
                                continue;
                            }
                            let column: Vec<C> = (0..len)
                                .map(|g| {
                                    let r = &radial[shell_of[g] * nk..(shell_of[g] + 1) * nk];
                                    let y = &harmonics[g * nlm..(g + 1) * nlm];
                                    let mut z = C::default();
                                    for &(l, lm, k, gaunt) in &terms {
                                        z += minus_i_pow(l) * (gaunt * y[lm] * r[k]);
                                    }
                                    z / volume
                                })
                                .collect();
                            pairs.push((a, b));
                            values.push(column);
                        }
                    }
                    Some(SpeciesTable { pairs, values })
                }
            };
            for &tau in sp.positions_bohr {
                atoms.push(AtomEntry {
                    species: s,
                    channels: nc,
                    phase: table
                        .as_ref()
                        .map(|_| gvectors.iter().map(|&g| phase(g, tau)).collect()),
                });
            }
            tables.push(table);
        }
        Ok(Self {
            volume,
            len,
            gvectors: gvectors.to_vec(),
            species: tables,
            atoms,
        })
    }

    /// Local G count.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Channel count of every atom (projector-table order).
    pub fn channels(&self) -> Vec<usize> {
        self.atoms.iter().map(|a| a.channels).collect()
    }
    /// Whether atom `atom` carries augmentation.
    pub fn augmented(&self, atom: usize) -> bool {
        self.atoms.get(atom).is_some_and(|a| a.phase.is_some())
    }

    /// `out[g] = n_aug(G_g) = sum_I sum_ab rho_ab^I Q_ab^I(G_g)` for symmetric
    /// per-atom `nc x nc` blocks `becsum` (row-major). Local.
    pub fn density(&self, becsum: &[Vec<f64>], out: &mut [C]) -> Result<(), UsppError> {
        if becsum.len() != self.atoms.len() || out.len() != self.len {
            return Err(UsppError::Shape("augmentation density"));
        }
        out.fill(C::default());
        for (atom, rho) in self.atoms.iter().zip(becsum) {
            let n = atom.channels;
            if rho.len() != n * n {
                return Err(UsppError::Shape("becsum block"));
            }
            let (Some(phase), Some(table)) = (&atom.phase, &self.species[atom.species]) else {
                continue;
            };
            for (&(a, b), column) in table.pairs.iter().zip(&table.values) {
                let weight = if a == b {
                    rho[a * n + b]
                } else {
                    rho[a * n + b] + rho[b * n + a]
                };
                if weight == 0. {
                    continue;
                }
                for ((o, q), p) in out.iter_mut().zip(column).zip(phase) {
                    *o += weight * (p * q);
                }
            }
        }
        Ok(())
    }

    /// Rank-local partials of `int V Q_ab^I = Omega sum_G Re(conj(V(G))
    /// Q_ab^I(G))` over this rank's G (local order), as symmetric per-atom
    /// `nc x nc` blocks (zero for norm-conserving atoms). Sum over ranks with
    /// the ascending-rank tree sum ([`pack_blocks`] / [`unpack_blocks`]).
    pub fn potential_integrals(&self, v: &[C]) -> Result<Vec<Vec<f64>>, UsppError> {
        if v.len() != self.len {
            return Err(UsppError::Shape("augmentation potential"));
        }
        let mut out = Vec::with_capacity(self.atoms.len());
        for atom in &self.atoms {
            let n = atom.channels;
            let mut block = vec![0.; n * n];
            if let (Some(phase), Some(table)) = (&atom.phase, &self.species[atom.species]) {
                for (&(a, b), column) in table.pairs.iter().zip(&table.values) {
                    let mut sum = 0.;
                    for ((z, q), p) in v.iter().zip(column).zip(phase) {
                        let w = p * q;
                        sum += z.re * w.re + z.im * w.im;
                    }
                    block[a * n + b] = self.volume * sum;
                    block[b * n + a] = self.volume * sum;
                }
            }
            out.push(block);
        }
        Ok(out)
    }

    /// USPP-S4a (design 8.1 item 3): rank-local partials of the gradients
    /// `g^I_ab = Omega sum_G G Im(conj(V(G)) Q_ab^I(G))` (Bohr^-1 Ha per unit
    /// occupancy) over this rank's G, per atom as `n x n` row-major blocks of
    /// Cartesian 3-vectors (empty-valued zero blocks for norm-conserving
    /// atoms). `-d/d tau_I int V Q_ab^I = -g^I_ab` because `d Q_ab^I(G) / d
    /// tau_I = -i G Q_ab^I(G)`; the same G order and products as
    /// [`Self::potential_integrals`]. Sum over ranks in ascending-rank order.
    pub fn potential_integral_gradients(&self, v: &[C]) -> Result<Vec<Vec<[f64; 3]>>, UsppError> {
        if v.len() != self.len {
            return Err(UsppError::Shape("augmentation potential"));
        }
        let mut out = Vec::with_capacity(self.atoms.len());
        for atom in &self.atoms {
            let n = atom.channels;
            let mut block = vec![[0.; 3]; n * n];
            if let (Some(phase), Some(table)) = (&atom.phase, &self.species[atom.species]) {
                for (&(a, b), column) in table.pairs.iter().zip(&table.values) {
                    let mut sum = [0.; 3];
                    for (((z, q), p), g) in v.iter().zip(column).zip(phase).zip(&self.gvectors) {
                        let w = p * q;
                        // Im(conj(z) w)
                        let im = z.re * w.im - z.im * w.re;
                        for axis in 0..3 {
                            sum[axis] += g[axis] * im;
                        }
                    }
                    let value = sum.map(|s| self.volume * s);
                    block[a * n + b] = value;
                    block[b * n + a] = value;
                }
            }
            out.push(block);
        }
        Ok(out)
    }

    /// `sum_ab rho_ab^I q_ab^I` from the tables at G = 0 (`Omega Q_ab(0)`),
    /// when this rank holds G = 0 (`index`); used by charge checks.
    pub fn monopole(&self, index: usize, becsum: &[Vec<f64>]) -> Result<f64, UsppError> {
        if index >= self.len || becsum.len() != self.atoms.len() {
            return Err(UsppError::Shape("augmentation monopole"));
        }
        let mut total = 0.;
        for (atom, rho) in self.atoms.iter().zip(becsum) {
            let n = atom.channels;
            if let Some(table) = &self.species[atom.species]
                && atom.phase.is_some()
            {
                for (&(a, b), column) in table.pairs.iter().zip(&table.values) {
                    let w = if a == b {
                        rho[a * n + b]
                    } else {
                        rho[a * n + b] + rho[b * n + a]
                    };
                    total += w * column[index].re * self.volume;
                }
            }
        }
        Ok(total)
    }
}

/// Flatten per-atom blocks (atom order, row-major) for one reduction.
pub fn pack_blocks(blocks: &[Vec<f64>]) -> Vec<f64> {
    blocks.iter().flatten().copied().collect()
}
/// Inverse of [`pack_blocks`] for the channel counts `channels`.
pub fn unpack_blocks(channels: &[usize], flat: &[f64]) -> Result<Vec<Vec<f64>>, UsppError> {
    if channels.iter().map(|n| n * n).sum::<usize>() != flat.len() {
        return Err(UsppError::Shape("packed blocks"));
    }
    let mut out = Vec::with_capacity(channels.len());
    let mut at = 0;
    for &n in channels {
        out.push(flat[at..at + n * n].to_vec());
        at += n * n;
    }
    Ok(out)
}

/// Add `rho_ab^I += sum_n w_n Re(conj(B_an) B_bn)` for the replicated
/// projections `B = P^H X` (`p x bands`, channels in atom order) into the
/// packed per-atom blocks `out` (the [`pack_blocks`] layout). Bands in their
/// fixed order; each block is formed for `a <= b` and mirrored, so it is
/// exactly symmetric. Local.
pub fn accumulate_becsum(
    projection: &ComplexMatrix,
    channels: &[usize],
    weights: &[f64],
    out: &mut [f64],
) -> Result<(), UsppError> {
    let p: usize = channels.iter().sum();
    if projection.rows() != p
        || projection.cols() != weights.len()
        || out.len() != channels.iter().map(|n| n * n).sum::<usize>()
    {
        return Err(UsppError::Shape("becsum accumulation"));
    }
    for (band, &w) in weights.iter().enumerate() {
        if w == 0. {
            continue;
        }
        let column = projection.column(band);
        let (mut row, mut at) = (0, 0);
        for &n in channels {
            for a in 0..n {
                let za = column[row + a];
                for b in a..n {
                    let zb = column[row + b];
                    let v = w * (za.re * zb.re + za.im * zb.im);
                    out[at + a * n + b] += v;
                    if a != b {
                        out[at + b * n + a] += v;
                    }
                }
            }
            row += n;
            at += n * n;
        }
    }
    Ok(())
}
