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

// ---------------------------------------------------------------------------
// USPP-S4b: frozen-Miller stress (design 8.2).
//
// Strain `A(eta) = (I + eta) A` at fixed fractional coordinates and fixed
// plane-wave coefficients: `k+G -> (I - eta^T)(k+G)`, so a function f(q) of
// the momentum changes by `d f / d eta_ab = -q_a d f / d q_b`; `q.tau` is
// invariant and `Omega^-1/2` gives `-delta_ab / 2`. With `P_c = <beta_c|psi>`
// and `T^ab_c = <q_a d_b beta_c|psi>` (the derivative of the phase-free
// factor, same phase), `dP_c / d eta_ab = -delta_ab P_c / 2 - T^ab_c`.
//
// Generalized nonlocal + overlap stress (Lean item L5 under strain):
//   `sigma^nl+S_ab = (1/Omega) sum_s sum_cd [ -delta_ab (D_cd rho_cd - q_cd
//    R_cd) - 2 (D_cd M^ab_cd - q_cd N^ab_cd) ]`
// with the block record (per atom, `n x n` each) `rho_cd = sum w Re(conj(P_c)
// P_d)`, `R_cd = sum w eps Re(conj(P_c) P_d)`, `M^ab_cd = sum w Re(conj(T^ab_c)
// P_d)` and `N^ab_cd = sum w eps Re(conj(T^ab_c) P_d)`.
//
// Augmentation stress: `Omega n_aug(G) = sum rho_cd Qhat_cd(G) exp(-i G.tau)`
// with the Omega-free transform `Qhat`, so at fixed `V_eff(G)` and fixed
// occupancy `d/d eta_ab int V n_aug = sum rho_cd S^ab_cd` with
//   `S^ab_cd = -sum_G G_a Re[conj(V(G)) exp(-i G.tau) d_b Qhat_cd(G)]`,
//   `d_b Qhat_cd = sum_LM (-i)^L Gaunt [dQ^L/dG G_b / G Y_LM + Q^L d_b Y_LM]`,
// and `sigma^aug = (1/Omega) sum_s sum_I sum_cd rho^s_cd S^ab_cd`. The
// occupancy change under strain enters `sigma^nl+S` through `int V Q` inside
// `D^eff`; the local, Hartree, XC and core terms at fixed `Omega n(G)` are the
// norm-conserving kernels on the total dense density.

/// Matrices per atom in one strain block record: `rho`, `R`, `M^ab` (9, row
/// a, column b) and `N^ab` (9), each `n x n` row-major.
pub const STRAIN_MATRICES: usize = 20;

/// Length of one strain block record for the channel counts `channels`.
pub fn strain_record_len(channels: &[usize]) -> usize {
    channels.iter().map(|n| STRAIN_MATRICES * n * n).sum()
}

/// The strain record of one k block (see the S4b notes above) into `out`
/// ([`strain_record_len`] values, overwritten). Arguments as
/// [`projector_record`]; the projector radial slopes come from `tables`
/// (`slope`) or from [`crate::stress::projector_transform_slope`].
#[allow(clippy::too_many_arguments)]
pub fn strain_record(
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
        || out.len() != strain_record_len(&channels)
    {
        return Err(UsppError::Shape("strain record"));
    }
    if !volume.is_finite() || volume <= 0. {
        return Err(UsppError::Shape("strain volume"));
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.)
        || eigenvalues.iter().any(|e| !e.is_finite())
    {
        return Err(UsppError::Shape("strain weights or eigenvalues"));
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
    let mut slopes: Vec<Vec<C>> = vec![Vec::new(); 9];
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
            .filter(|t| t.value.len() == np && t.slope.len() == np);
        // Phase-free factors (-i)^l Y_lm R_i / sqrt(Omega) and their momentum
        // gradients d_b of the same (zero at q = 0, where q_a vanishes).
        let mut factor = vec![C::default(); nc * ng];
        let mut gradient = [
            vec![C::default(); nc * ng],
            vec![C::default(); nc * ng],
            vec![C::default(); nc * ng],
        ];
        type Pair = (Vec<f64>, Vec<f64>);
        let mut cache: std::collections::HashMap<u64, Pair> = std::collections::HashMap::new();
        let mut radial = vec![0.; np];
        let mut slope = vec![0.; np];
        for (ig, g) in momenta.iter().enumerate() {
            let q = g.norm_squared.sqrt();
            let strained = q > 0.;
            let mut missing = table.is_none();
            if let Some(t) = table {
                for i in 0..np {
                    let value = t.value[i].eval(q);
                    let prime = if strained {
                        t.slope[i].eval(q)
                    } else {
                        Some(0.)
                    };
                    match (value, prime) {
                        (Some(v), Some(p)) => {
                            radial[i] = v;
                            slope[i] = p;
                        }
                        _ => missing = true,
                    }
                }
            }
            if missing {
                if let Some((v, p)) = cache.get(&q.to_bits()) {
                    radial.copy_from_slice(v);
                    slope.copy_from_slice(p);
                } else {
                    for i in 0..np {
                        radial[i] = pp.projector_transform(i, q).map_err(error)?;
                        slope[i] = if strained {
                            crate::stress::projector_transform_slope(pp, i, q).map_err(error)?
                        } else {
                            0.
                        };
                    }
                    cache.insert(q.to_bits(), (radial.clone(), slope.clone()));
                }
            }
            let direction = if g.norm_squared == 0. {
                [0., 0., 1.]
            } else {
                g.cartesian
            };
            dft_upf::radial::real_spherical_harmonics_upto(lmax, direction, &mut ylm)
                .map_err(error)?;
            for (c, &(i, l, m)) in layout.iter().enumerate() {
                // Same arithmetic as `projector_record` (bit-identical rho).
                factor[c * ng + ig] = C::new(0., -1.).powu(l as u32)
                    * (ylm[(l * l + l).wrapping_add_signed(m)] * radial[i] / root);
                if strained {
                    let (y, dy) = crate::stress::harmonic(l, m, g.cartesian);
                    for (b, grad) in gradient.iter_mut().enumerate() {
                        grad[c * ng + ig] = C::new(0., -1.).powu(l as u32)
                            * ((slope[i] * y * g.cartesian[b] / q + radial[i] * dy[b]) / root);
                    }
                }
            }
        }
        left.resize(ng * nc, C::default());
        scaled.resize(ng * nc, C::default());
        overlaps.resize(nc * nb, C::default());
        for s in &mut slopes {
            s.resize(nc * nb, C::default());
        }
        for &position in s.positions_bohr {
            let phases = momenta
                .iter()
                .map(|g| structure_factor(g.cartesian, std::slice::from_ref(&position)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(error)?;
            for c in 0..nc {
                for ig in 0..ng {
                    left[c * ng + ig] = factor[c * ng + ig] * phases[ig];
                }
            }
            complex_gemm_slices_into(&left, ng, nc, true, &psi, nb, &mut overlaps)?;
            for a in 0..3 {
                for (b, grad) in gradient.iter().enumerate() {
                    for c in 0..nc {
                        for (ig, g) in momenta.iter().enumerate() {
                            scaled[c * ng + ig] = grad[c * ng + ig] * (phases[ig] * g.cartesian[a]);
                        }
                    }
                    complex_gemm_slices_into(
                        &scaled,
                        ng,
                        nc,
                        true,
                        &psi,
                        nb,
                        &mut slopes[3 * a + b],
                    )?;
                }
            }
            let block = &mut out[at..at + STRAIN_MATRICES * nc * nc];
            let nn = nc * nc;
            for (j, (&wj, &ej)) in w.iter().zip(&eps).enumerate() {
                let o = &overlaps[j * nc..(j + 1) * nc];
                for c in 0..nc {
                    for d in 0..nc {
                        let od = o[d];
                        let v = wj * (o[c].re * od.re + o[c].im * od.im);
                        block[c * nc + d] += v;
                        block[nn + c * nc + d] += ej * v;
                        for (ab, slope) in slopes.iter().enumerate() {
                            let t = slope[j * nc + c];
                            let v = wj * (t.re * od.re + t.im * od.im);
                            block[(2 + ab) * nn + c * nc + d] += v;
                            block[(11 + ab) * nn + c * nc + d] += ej * v;
                        }
                    }
                }
            }
            at += STRAIN_MATRICES * nc * nc;
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(UsppError::Shape("nonfinite strain record"));
    }
    Ok(())
}

/// The occupancy blocks `rho^I_cd` (row-major, exactly symmetrized) of a
/// summed strain record.
pub fn strain_record_occupancy(
    channels: &[usize],
    record: &[f64],
) -> Result<Vec<Vec<f64>>, UsppError> {
    if record.len() != strain_record_len(channels) {
        return Err(UsppError::Shape("strain record"));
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
        at += STRAIN_MATRICES * n * n;
    }
    Ok(out)
}

/// Generalized nonlocal + overlap stress (Ha/Bohr^3, unsymmetrized) from the
/// summed strain records of every channel (`records[s]`), the couplings
/// `couplings[s][atom]` (Ha) and the overlap blocks `q[atom]`.
pub fn nonlocal_stress(
    channels: &[usize],
    records: &[Vec<f64>],
    couplings: &[Vec<Vec<f64>>],
    q: &[Vec<f64>],
    volume: f64,
) -> Result<[[f64; 3]; 3], UsppError> {
    if records.len() != couplings.len()
        || q.len() != channels.len()
        || records
            .iter()
            .any(|r| r.len() != strain_record_len(channels))
        || couplings.iter().any(|c| {
            c.len() != channels.len() || c.iter().zip(channels).any(|(d, n)| d.len() != n * n)
        })
        || q.iter().zip(channels).any(|(b, n)| b.len() != n * n)
        || !volume.is_finite()
        || volume <= 0.
    {
        return Err(UsppError::Shape("nonlocal stress operands"));
    }
    let mut out = [[0.; 3]; 3];
    for (record, coupling) in records.iter().zip(couplings) {
        let mut at = 0;
        for (atom, &n) in channels.iter().enumerate() {
            let nn = n * n;
            let block = &record[at..at + STRAIN_MATRICES * nn];
            let (d, qq) = (&coupling[atom], &q[atom]);
            let mut trace = 0.;
            for i in 0..nn {
                trace += d[i] * block[i] - qq[i] * block[nn + i];
            }
            for (a, row) in out.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    let ab = 3 * a + b;
                    let m = &block[(2 + ab) * nn..(3 + ab) * nn];
                    let e = &block[(11 + ab) * nn..(12 + ab) * nn];
                    let mut sum = 0.;
                    for i in 0..nn {
                        sum += d[i] * m[i] - qq[i] * e[i];
                    }
                    *value -= 2. * sum / volume;
                    if a == b {
                        *value -= trace / volume;
                    }
                }
            }
            at += STRAIN_MATRICES * nn;
        }
    }
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err(UsppError::Shape("nonfinite nonlocal stress"));
    }
    Ok(out)
}

/// Per-atom, per-pair strain integrals `S^ab_cd = -sum_G G_a Re[conj(V(G))
/// exp(-i G.tau) d_b Qhat_cd(G)]` (Ha per unit occupancy) over the local G
/// list `gvectors` (Cartesian, Bohr^-1; any order, one entry per G) for the
/// potential `v` (same order). Row-major `n x n` blocks of 3 x 3 tensors,
/// exactly symmetric in `(c, d)`; zero blocks for norm-conserving atoms.
/// Rank-local partials: sum over the ranks' G lists in ascending-rank order.
pub fn augmentation_strain_integrals(
    species: &[Species<'_>],
    gvectors: &[[f64; 3]],
    v: &[C],
) -> Result<Vec<Vec<[[f64; 3]; 3]>>, UsppError> {
    use dft_upf::gaunt::real_gaunt;
    if v.len() != gvectors.len() || gvectors.iter().flatten().any(|x| !x.is_finite()) {
        return Err(UsppError::Shape("augmentation strain operands"));
    }
    let len = gvectors.len();
    let norms: Vec<f64> = gvectors
        .iter()
        .map(|g| g.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    let mut out = Vec::new();
    for sp in species {
        let pp = sp.potential;
        let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
        let layout = channel_layout(&ls);
        let nc = layout.len();
        let Some(aug) = pp.augmentation() else {
            for _ in sp.positions_bohr {
                out.push(vec![[[0.; 3]; 3]; nc * nc]);
            }
            continue;
        };
        let np = ls.len();
        let lmax = aug.max_l();
        if lmax > dft_upf::MAX_AUGMENTATION_L {
            return Err(error("augmentation L above 6"));
        }
        let mut keys: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..np {
            for j in i..np {
                for l in ls[i].abs_diff(ls[j])..=ls[i] + ls[j] {
                    if (ls[i] + ls[j] + l).is_multiple_of(2) && aug.channel(i, j, l).is_some() {
                        keys.push((i, j, l));
                    }
                }
            }
        }
        let nk = keys.len();
        let scales = super::qij_monopole_scales(pp)?;
        // Radial values and slopes per distinct |G| (exact bits of |G|^2).
        let mut shells: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        let mut radial: Vec<f64> = Vec::new();
        let mut slope: Vec<f64> = Vec::new();
        let mut shell_of = Vec::with_capacity(len);
        for (g, &q) in gvectors.iter().zip(&norms) {
            let key = g.iter().map(|x| x * x).sum::<f64>().to_bits();
            let next = shells.len();
            let slot = match shells.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    for &(i, j, l) in &keys {
                        let s = if l == 0 { scales[i * np + j] } else { 1. };
                        radial.push(s * pp.augmentation_transform(i, j, l, q).map_err(error)?);
                        slope.push(if q > 0. {
                            s * pp.augmentation_transform_slope(i, j, l, q).map_err(error)?
                        } else {
                            0.
                        });
                    }
                    *e.insert(next)
                }
            };
            shell_of.push(slot);
        }
        // Per channel pair a <= b: the (L, M, key, Gaunt) terms.
        let mut pairs = Vec::new();
        for a in 0..nc {
            let (i, l1, m1) = layout[a];
            for (b, &(j, l2, m2)) in layout.iter().enumerate().skip(a) {
                let mut terms = Vec::new();
                for l in l1.abs_diff(l2)..=(l1 + l2) {
                    if !(l1 + l2 + l).is_multiple_of(2) {
                        continue;
                    }
                    let Some(k) = keys.iter().position(|&x| x == (i.min(j), i.max(j), l)) else {
                        continue;
                    };
                    for m in -(l as isize)..=l as isize {
                        let gaunt = real_gaunt(l1, m1, l2, m2, l, m).map_err(error)?;
                        if gaunt != 0. {
                            terms.push((l, m, k, gaunt));
                        }
                    }
                }
                if !terms.is_empty() {
                    pairs.push((a, b, terms));
                }
            }
        }
        // d_b Qhat per pair at every G (phase-free), then per atom the phase.
        let mut grads: Vec<Vec<[C; 3]>> = vec![vec![[C::default(); 3]; len]; pairs.len()];
        let mut harmonics = vec![(0., [0.; 3]); (lmax + 1) * (lmax + 1)];
        for (ig, g) in gvectors.iter().enumerate() {
            let q = norms[ig];
            if q == 0. {
                continue;
            }
            for l in 0..=lmax {
                for m in -(l as isize)..=l as isize {
                    harmonics[(l * l + l).wrapping_add_signed(m)] =
                        crate::stress::harmonic(l, m, *g);
                }
            }
            let r = &radial[shell_of[ig] * nk..(shell_of[ig] + 1) * nk];
            let p = &slope[shell_of[ig] * nk..(shell_of[ig] + 1) * nk];
            for ((_, _, terms), grad) in pairs.iter().zip(&mut grads) {
                let mut z = [C::default(); 3];
                for &(l, m, k, gaunt) in terms {
                    let (y, dy) = harmonics[(l * l + l).wrapping_add_signed(m)];
                    let c = minus_i_pow(l) * gaunt;
                    for b in 0..3 {
                        z[b] += c * (p[k] * y * g[b] / q + r[k] * dy[b]);
                    }
                }
                grad[ig] = z;
            }
        }
        for &tau in sp.positions_bohr {
            let mut block = vec![[[0.; 3]; 3]; nc * nc];
            let weights: Vec<C> = gvectors
                .iter()
                .zip(v)
                .map(|(g, z)| {
                    let angle: f64 = g.iter().zip(tau).map(|(g, t)| g * t).sum();
                    z.conj() * C::from_polar(1.0, -angle)
                })
                .collect();
            for ((a, b, _), grad) in pairs.iter().zip(&grads) {
                let mut s = [[0.; 3]; 3];
                for ((g, w), d) in gvectors.iter().zip(&weights).zip(grad) {
                    for x in 0..3 {
                        for y in 0..3 {
                            s[x][y] -= g[x] * (w * d[y]).re;
                        }
                    }
                }
                block[a * nc + b] = s;
                block[b * nc + a] = s;
            }
            out.push(block);
        }
    }
    if out
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .any(|x| !x.is_finite())
    {
        return Err(UsppError::Shape("nonfinite augmentation strain"));
    }
    Ok(out)
}

/// Augmentation stress `sigma^aug = (1/Omega) sum_s sum_I sum_cd rho^s_cd
/// S^s_cd` (Ha/Bohr^3, unsymmetrized) from the per-channel strain integrals
/// (`integrals[s]`, [`augmentation_strain_integrals`] summed over ranks) and
/// occupancies (`occupancy[s][atom]`).
pub fn augmentation_stress(
    integrals: &[Vec<Vec<[[f64; 3]; 3]>>],
    occupancy: &[Vec<Vec<f64>>],
    volume: f64,
) -> Result<[[f64; 3]; 3], UsppError> {
    if integrals.len() != occupancy.len()
        || !volume.is_finite()
        || volume <= 0.
        || integrals
            .iter()
            .zip(occupancy)
            .any(|(g, r)| g.len() != r.len() || g.iter().zip(r).any(|(a, b)| a.len() != b.len()))
    {
        return Err(UsppError::Shape("augmentation stress operands"));
    }
    let mut out = [[0.; 3]; 3];
    for (g, r) in integrals.iter().zip(occupancy) {
        for (ga, ra) in g.iter().zip(r) {
            for (s, rho) in ga.iter().zip(ra) {
                for x in 0..3 {
                    for y in 0..3 {
                        out[x][y] += rho * s[x][y] / volume;
                    }
                }
            }
        }
    }
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err(UsppError::Shape("nonfinite augmentation stress"));
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    /// The momentum-gradient harmonics of the S4b strain kernels equal the
    /// augmentation tables' real harmonics (L <= 6) and their central
    /// differences.
    #[test]
    fn strain_harmonics_match_the_augmentation_harmonics_up_to_l6() {
        let mut table = vec![0.; 49];
        for (n, q) in [[0.3, -1.1, 0.7], [-0.8, 0.2, -0.45], [0.05, 0.9, 1.3]]
            .into_iter()
            .enumerate()
        {
            dft_upf::radial::real_spherical_harmonics_extended_upto(6, q, &mut table).unwrap();
            for l in 0..=6usize {
                for m in -(l as isize)..=l as isize {
                    let i = (l * l + l).wrapping_add_signed(m);
                    let (y, dy) = crate::stress::harmonic(l, m, q);
                    assert!((y - table[i]).abs() <= 1e-13, "Y {l} {m} case {n}");
                    for b in 0..3 {
                        let h = 1e-6;
                        let mut p = q;
                        p[b] += h;
                        let mut r = q;
                        r[b] -= h;
                        let fd = (crate::stress::harmonic(l, m, p).0
                            - crate::stress::harmonic(l, m, r).0)
                            / (2. * h);
                        assert!((fd - dy[b]).abs() <= 1e-8, "dY {l} {m} {b}: {fd} {}", dy[b]);
                    }
                }
            }
        }
    }
}
