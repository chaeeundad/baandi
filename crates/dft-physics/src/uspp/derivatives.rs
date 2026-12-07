//! Analytic ionic forces of ultrasoft and PAW runs (USPP-S4a; ADR 0067
//! decision 9, design `docs/roadmap/uspp-paw-design.md` 8.1).
//!
//! Two kernels, both isolated from the norm-conserving path (nothing here is
//! reached by a norm-conserving run):
//!
//! 1. Generalized nonlocal + overlap (Pulay) force of the `S` constraint
//!    (Lean item L5):
//!
//!    `F_I = -2 sum_{k,n,s} w_k f_nks sum_{a,b in I} (D^eff,I,s_ab -
//!    eps_nks q^I_ab) Re[<d beta_a / d tau_I | psi> <psi | beta_b>]`,
//!
//!    with `d beta_a(k+G) / d tau_I = -i (k+G) beta_a(k+G)`. `D^eff = D^0 +
//!    int V_eff Q (+ D^PAW)` already contains every dependence of the energy
//!    on the occupancy `rho_ab`, so the PAW one-centre energy, which has no
//!    explicit `tau` dependence at fixed `rho_ab` (its sphere moves rigidly
//!    with the atom), contributes only through `D^PAW` here.
//!
//!    The band sum is split from the couplings: per k block
//!    ([`projector_record`]) the occupancy `rho_ab = sum w f Re(conj(O_a)
//!    O_b)` and the two products `A^x_ab = sum w f Re(conj(dO^x_a) O_b)`,
//!    `E^x_ab = sum w f eps Re(conj(dO^x_a) O_b)` are formed, with `O_a =
//!    <beta_a|psi>` and `dO^x_a = <d_x beta_a|psi>`. The records of all k
//!    blocks are summed in global block order; the couplings `D^eff`, which
//!    depend on the summed occupancy through `D^PAW`, are applied afterwards
//!    ([`nonlocal_forces`]: `F^x = -2 sum (D_ab A^x_ab - q_ab E^x_ab)`).
//!    One pass over the bands therefore serves the occupancy, the couplings
//!    and the force.
//!
//! 2. Augmentation force (`-d/d tau_I int V_eff n_aug` at fixed `rho_ab` and
//!    fixed `V_eff`):
//!
//!    `F_I = -Omega sum_G G sum_{ab,s} rho^I,s_ab Im[conj(V^s(G)) Q^I_ab(G)]`
//!
//!    ([`augmentation_forces`] on the per-pair gradients of
//!    [`super::AugmentationTables::potential_integral_gradients`]), since
//!    `d Q^I_ab(G) / d tau_I = -i G Q^I_ab(G)` and `Re(conj(V) (-i G) Q) = G
//!    Im(conj(V) Q)`.
//!
//! Determinism: bands in their fixed order inside a block, atoms in input
//! order, channel pairs in row-major order; the caller sums block records in
//! global block order (k then spin), so the result does not depend on the
//! rank count when the records are exchanged by exact copy.
use super::{UsppError, UsppSpeciesTables, channel_layout, expand_channels};
use crate::{
    hamiltonian::{Species, structure_factor},
    stress::ProjectorRadialTables,
};
use dft_basis::PlaneWaveBasis;
use dft_numerics::linalg::{ComplexMatrix, complex_gemm_slices_into};
use dft_upf::PseudopotentialClass;
use num_complex::Complex64 as C;

/// Matrices per atom in one block record: the occupancy `rho`, `A^x,y,z`
/// and `E^x,y,z` (each `n x n`, row-major).
pub const RECORD_MATRICES: usize = 7;

fn error(e: impl std::fmt::Display) -> UsppError {
    UsppError::Pseudopotential(e.to_string())
}

/// Projector channel count of every atom (input order of `species`).
pub fn atom_channels(species: &[Species<'_>]) -> Vec<usize> {
    species
        .iter()
        .flat_map(|s| {
            let n: usize = s.potential.projectors().iter().map(|p| 2 * p.l() + 1).sum();
            std::iter::repeat_n(n, s.positions_bohr.len())
        })
        .collect()
}

/// Length of one block record for the channel counts `channels`.
pub fn record_len(channels: &[usize]) -> usize {
    channels.iter().map(|n| RECORD_MATRICES * n * n).sum()
}

/// Per-atom row-major `n x n` blocks, one `Vec` per atom.
pub type AtomBlocks = Vec<Vec<f64>>;

/// Bare couplings `D^0` (Ha, channel space, symmetrized `(a + a^T)/2`) and
/// overlap blocks `q` (from the file's `Q(r)`, zero for norm-conserving
/// species) of every atom, in the channel order of
/// `NonlocalOperator::new` (the blocks of the SCF's generalized operator).
pub fn atom_couplings(species: &[Species<'_>]) -> Result<(AtomBlocks, AtomBlocks), UsppError> {
    let mut d0 = Vec::new();
    let mut q = Vec::new();
    for s in species {
        let pp = s.potential;
        let (d, qq) = match pp.class() {
            PseudopotentialClass::Ultrasoft | PseudopotentialClass::Paw => {
                let t = UsppSpeciesTables::from_pseudopotential(pp)?;
                (t.d0_channels, t.q_channels)
            }
            PseudopotentialClass::NormConserving => {
                let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
                let np = ls.len();
                let mut radial = pp.dij_hartree().to_vec();
                if radial.len() != np * np {
                    return Err(UsppError::Shape("D_ij size"));
                }
                for i in 0..np {
                    for j in 0..i {
                        let z = 0.5 * (radial[i * np + j] + radial[j * np + i]);
                        radial[i * np + j] = z;
                        radial[j * np + i] = z;
                    }
                }
                let d = expand_channels(&ls, &radial)?;
                let n = channel_layout(&ls).len();
                (d, vec![0.; n * n])
            }
        };
        for _ in s.positions_bohr {
            d0.push(d.clone());
            q.push(qq.clone());
        }
    }
    Ok((d0, q))
}

/// The record of one k block (see the module documentation) into `out`
/// ([`record_len`] values, overwritten): per atom `rho`, `A^x,y,z`,
/// `E^x,y,z` for the orbitals `orbitals` (rows in `basis.momenta()` order),
/// the weights `w_k f_n` (`weights`, zero bands skipped) and the eigenvalues
/// `eps_n` (Ha). Projector radial values come from `tables` (one optional
/// entry per species entry, as `stress::nonlocal_k_derivatives`) or from the
/// quadrature `Pseudopotential::projector_transform` when absent or out of
/// range.
#[allow(clippy::too_many_arguments)]
pub fn projector_record(
    basis: &PlaneWaveBasis,
    volume: f64,
    species: &[Species<'_>],
    tables: &[Option<&ProjectorRadialTables>],
    orbitals: &ComplexMatrix,
    weights: &[f64],
    eigenvalues: &[f64],
    out: &mut [f64],
) -> Result<(), UsppError> {
    let momenta = basis.momenta();
    let ng = momenta.len();
    let channels = atom_channels(species);
    if orbitals.rows() != ng
        || orbitals.cols() != weights.len()
        || eigenvalues.len() != weights.len()
        || out.len() != record_len(&channels)
    {
        return Err(UsppError::Shape("derivative record"));
    }
    if !volume.is_finite() || volume <= 0. {
        return Err(UsppError::Shape("derivative volume"));
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.)
        || eigenvalues.iter().any(|e| !e.is_finite())
    {
        return Err(UsppError::Shape("derivative weights or eigenvalues"));
    }
    out.fill(0.);
    let occupied: Vec<usize> = (0..weights.len()).filter(|&b| weights[b] != 0.).collect();
    let nb = occupied.len();
    if nb == 0 || ng == 0 {
        return Ok(());
    }
    let mut psi = vec![C::default(); ng * nb];
    for (j, &band) in occupied.iter().enumerate() {
        psi[j * ng..(j + 1) * ng].copy_from_slice(orbitals.column(band));
    }
    if psi.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(UsppError::Shape("nonfinite orbitals"));
    }
    let w: Vec<f64> = occupied.iter().map(|&b| weights[b]).collect();
    let eps: Vec<f64> = occupied.iter().map(|&b| eigenvalues[b]).collect();
    let root = volume.sqrt();
    let mut at = 0;
    let mut ylm = [0.; 16];
    let mut left = Vec::new();
    let mut scaled = Vec::new();
    let mut overlaps = Vec::new();
    let mut slopes = [Vec::new(), Vec::new(), Vec::new()];
    for (si, s) in species.iter().enumerate() {
        let pp = s.potential;
        let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
        let np = ls.len();
        let layout = channel_layout(&ls);
        let nc = layout.len();
        if nc == 0 {
            continue;
        }
        let lmax = ls.iter().copied().max().unwrap_or(0);
        if lmax > 3 {
            return Err(error("projector l > 3"));
        }
        let table = tables
            .get(si)
            .copied()
            .flatten()
            .filter(|t| t.value.len() == np);
        // Phase-free factors (-i)^l Y_lm(q^) R_i(|q|) / sqrt(Omega).
        let mut factor = vec![C::default(); nc * ng];
        let mut cache: std::collections::HashMap<u64, Vec<f64>> = std::collections::HashMap::new();
        let mut radial = vec![0.; np];
        for (ig, g) in momenta.iter().enumerate() {
            let q = g.norm_squared.sqrt();
            let mut missing = table.is_none();
            if let Some(t) = table {
                for (i, r) in radial.iter_mut().enumerate() {
                    match t.value[i].eval(q) {
                        Some(v) => *r = v,
                        None => missing = true,
                    }
                }
            }
            if missing {
                if let Some(v) = cache.get(&q.to_bits()) {
                    radial.copy_from_slice(v);
                } else {
                    for (i, r) in radial.iter_mut().enumerate() {
                        *r = pp.projector_transform(i, q).map_err(error)?;
                    }
                    cache.insert(q.to_bits(), radial.clone());
                }
            }
            // Direction at zero is arbitrary: all l > 0 radial transforms vanish.
            let direction = if g.norm_squared == 0. {
                [0., 0., 1.]
            } else {
                g.cartesian
            };
            dft_upf::radial::real_spherical_harmonics_upto(lmax, direction, &mut ylm)
                .map_err(error)?;
            for (c, &(i, l, m)) in layout.iter().enumerate() {
                factor[c * ng + ig] = C::new(0., -1.).powu(l as u32)
                    * (ylm[(l * l + l).wrapping_add_signed(m)] * radial[i] / root);
            }
        }
        left.resize(ng * nc, C::default());
        scaled.resize(ng * nc, C::default());
        overlaps.resize(nc * nb, C::default());
        for s in &mut slopes {
            s.resize(nc * nb, C::default());
        }
        for &position in s.positions_bohr {
            for (ig, g) in momenta.iter().enumerate() {
                let phase = structure_factor(g.cartesian, std::slice::from_ref(&position))
                    .map_err(error)?;
                for c in 0..nc {
                    left[c * ng + ig] = factor[c * ng + ig] * phase;
                }
            }
            // O_cn = <beta_c|psi_n> at (c + n nc).
            complex_gemm_slices_into(&left, ng, nc, true, &psi, nb, &mut overlaps)?;
            // T^x_cn = sum_G (k+G)_x conj(beta_c) psi_n; dO^x = i T^x.
            for (axis, slope) in slopes.iter_mut().enumerate() {
                for c in 0..nc {
                    for (ig, g) in momenta.iter().enumerate() {
                        scaled[c * ng + ig] = left[c * ng + ig] * g.cartesian[axis];
                    }
                }
                complex_gemm_slices_into(&scaled, ng, nc, true, &psi, nb, slope)?;
            }
            let block = &mut out[at..at + RECORD_MATRICES * nc * nc];
            let nn = nc * nc;
            for (j, (&wj, &ej)) in w.iter().zip(&eps).enumerate() {
                let o = &overlaps[j * nc..(j + 1) * nc];
                for a in 0..nc {
                    for b in 0..nc {
                        let ob = o[b];
                        block[a * nc + b] += wj * (o[a].re * ob.re + o[a].im * ob.im);
                        for (axis, slope) in slopes.iter().enumerate() {
                            // Re(conj(i T_a) O_b) = Im(conj(T_a) O_b).
                            let t = slope[j * nc + a];
                            let v = wj * (t.re * ob.im - t.im * ob.re);
                            block[(1 + axis) * nn + a * nc + b] += v;
                            block[(4 + axis) * nn + a * nc + b] += ej * v;
                        }
                    }
                }
            }
            at += RECORD_MATRICES * nc * nc;
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(UsppError::Shape("nonfinite derivative record"));
    }
    Ok(())
}

/// The occupancy blocks `rho^I_ab` (row-major, exactly symmetrized) of a
/// summed record.
pub fn record_occupancy(channels: &[usize], record: &[f64]) -> Result<Vec<Vec<f64>>, UsppError> {
    if record.len() != record_len(channels) {
        return Err(UsppError::Shape("derivative record"));
    }
    let mut at = 0;
    let mut out = Vec::with_capacity(channels.len());
    for &n in channels {
        let mut rho = record[at..at + n * n].to_vec();
        for i in 0..n {
            for j in 0..i {
                let z = 0.5 * (rho[i * n + j] + rho[j * n + i]);
                rho[i * n + j] = z;
                rho[j * n + i] = z;
            }
        }
        out.push(rho);
        at += RECORD_MATRICES * n * n;
    }
    Ok(out)
}

/// Generalized nonlocal + overlap force `F^x_I = -2 sum_s sum_ab (D^s_ab
/// A^s,x_ab - q_ab E^s,x_ab)` from the summed record of every channel
/// (`records[s]`), the couplings `couplings[s][atom]` (Ha) and the overlap
/// blocks `q[atom]`. Ha/Bohr, atoms in record order.
pub fn nonlocal_forces(
    channels: &[usize],
    records: &[Vec<f64>],
    couplings: &[Vec<Vec<f64>>],
    q: &[Vec<f64>],
) -> Result<Vec<[f64; 3]>, UsppError> {
    if records.len() != couplings.len()
        || q.len() != channels.len()
        || records.iter().any(|r| r.len() != record_len(channels))
        || couplings.iter().any(|c| {
            c.len() != channels.len() || c.iter().zip(channels).any(|(d, n)| d.len() != n * n)
        })
        || q.iter().zip(channels).any(|(b, n)| b.len() != n * n)
    {
        return Err(UsppError::Shape("nonlocal force operands"));
    }
    let mut forces = vec![[0.; 3]; channels.len()];
    for (record, coupling) in records.iter().zip(couplings) {
        let mut at = 0;
        for (atom, &n) in channels.iter().enumerate() {
            let nn = n * n;
            let block = &record[at..at + RECORD_MATRICES * nn];
            for (axis, f) in forces[atom].iter_mut().enumerate() {
                let a = &block[(1 + axis) * nn..(2 + axis) * nn];
                let e = &block[(4 + axis) * nn..(5 + axis) * nn];
                let mut sum = 0.;
                for i in 0..nn {
                    sum += coupling[atom][i] * a[i] - q[atom][i] * e[i];
                }
                *f -= 2. * sum;
            }
            at += RECORD_MATRICES * nn;
        }
    }
    if forces.iter().flatten().any(|v| !v.is_finite()) {
        return Err(UsppError::Shape("nonfinite nonlocal force"));
    }
    Ok(forces)
}

/// Augmentation force `F_I = -sum_s sum_ab rho^I,s_ab g^I,s_ab` from the
/// per-pair potential gradients `g^I,s_ab = Omega sum_G G Im(conj(V^s(G))
/// Q^I_ab(G))` of every channel (`gradients[s][atom][ab]`,
/// [`super::AugmentationTables::potential_integral_gradients`], summed over
/// the ranks' G lists) and the occupancies `occupancy[s][atom]`. Ha/Bohr.
pub fn augmentation_forces(
    gradients: &[Vec<Vec<[f64; 3]>>],
    occupancy: &[Vec<Vec<f64>>],
) -> Result<Vec<[f64; 3]>, UsppError> {
    if gradients.len() != occupancy.len()
        || gradients
            .iter()
            .zip(occupancy)
            .any(|(g, r)| g.len() != r.len() || g.iter().zip(r).any(|(a, b)| a.len() != b.len()))
    {
        return Err(UsppError::Shape("augmentation force operands"));
    }
    let atoms = gradients.first().map_or(0, Vec::len);
    let mut forces = vec![[0.; 3]; atoms];
    for (g, r) in gradients.iter().zip(occupancy) {
        for (f, (ga, ra)) in forces.iter_mut().zip(g.iter().zip(r)) {
            for (gv, rv) in ga.iter().zip(ra) {
                for axis in 0..3 {
                    f[axis] -= rv * gv[axis];
                }
            }
        }
    }
    if forces.iter().flatten().any(|v| !v.is_finite()) {
        return Err(UsppError::Shape("nonfinite augmentation force"));
    }
    Ok(forces)
}
