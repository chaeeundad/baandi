//! Bare first-order and second-order ionic perturbation primitives for phonon
//! DFPT (Issue #228) in Hartree atomic units.
//!
//! All signs, normalizations, structure-factor phases (`exp(-i K . tau)`),
//! Kleinman-Bylander projector conventions, and C-type lattice-wave displacement
//! conventions (`u_{R, kappa} = u_kappa exp(+i q . R)`) match
//! [`crate::hamiltonian`], [`crate::forces`], [`crate::ewald`], and
//! `docs/physics-conventions.md` exactly.

use crate::hamiltonian::{HamiltonianError, NonlocalOperator, Species, structure_factor};
use crate::radial_shells::{ShellEvaluator, ShellKind};
use dft_basis::{CUTOFF_TOLERANCE, GVector, PlaneWaveBasis};
use dft_geometry::Cell;
use dft_numerics::linalg::ComplexMatrix;
use dft_units::Hartree;
use dft_upf::{Pseudopotential, radial::real_spherical_harmonic};
use ndarray::Array3;
use num_complex::Complex64;
use std::collections::HashMap;

/// Threshold `|q + G|^2 <= ZERO_MOMENTUM_SQ` below which `q + G` is treated as
/// identically zero (`dV_loc(0) = 0`, consistent with `forces::local_or_core`).
pub const ZERO_MOMENTUM_SQ: f64 = 1e-24;

fn finite_complex(z: &Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn check_volume(volume_bohr3: f64) -> Result<(), HamiltonianError> {
    if volume_bohr3.is_finite() && volume_bohr3 > 0.0 {
        Ok(())
    } else {
        Err(HamiltonianError::Volume)
    }
}

fn check_vec3(v: [f64; 3]) -> Result<(), HamiltonianError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(HamiltonianError::NonFinite)
    }
}

fn check_axis(axis: usize) -> Result<(), HamiltonianError> {
    if axis < 3 {
        Ok(())
    } else {
        Err(HamiltonianError::Shape)
    }
}

fn atomic_phase(k_cart: [f64; 3], tau_bohr: [f64; 3]) -> Result<Complex64, HamiltonianError> {
    let angle = k_cart[0] * tau_bohr[0] + k_cart[1] * tau_bohr[1] + k_cart[2] * tau_bohr[2];
    if !angle.is_finite() {
        return Err(HamiltonianError::NonFinite);
    }
    Ok(Complex64::from_polar(1.0, -angle))
}

/// First-order bare local ionic potential Fourier coefficients
/// `dV_loc^{kappa, alpha}(q + G)` in `Ha / Bohr` evaluated on an arbitrary
/// `GVector` list (for example an unshifted density sphere or a `q`-shifted
/// `PlaneWaveBasis::at_k(cell, 4*Ecut, q_frac)`):
///
/// ```text
/// dV_loc^{kappa, alpha}(q + G) = -i (q_alpha + G_alpha) v_loc(|q + G|) exp(-i (q + G) . tau_kappa)
/// ```
///
/// where `v_loc(|q + G|)` is [`dft_upf::radial::LocalTransform::at_g`] (which
/// already includes `1 / Omega` and the analytic Coulomb tail). Whenever
/// `|q + G|^2 <= ZERO_MOMENTUM_SQ`, the coefficient is set to zero cleanly
/// (matching the constant `alpha_z()` `G = 0` term whose position derivative
/// vanishes).
pub fn local_potential_derivative_g(
    g_vectors: &[GVector],
    volume_bohr3: f64,
    potential: &Pseudopotential,
    position_bohr: [f64; 3],
    q_cart: [f64; 3],
    axis: usize,
) -> Result<Vec<Complex64>, HamiltonianError> {
    check_volume(volume_bohr3)?;
    check_vec3(position_bohr)?;
    check_vec3(q_cart)?;
    check_axis(axis)?;

    let mut evaluator = ShellEvaluator::new(potential, volume_bohr3)?;
    let mut cache: HashMap<u64, f64> = HashMap::new();
    let mut out = Vec::with_capacity(g_vectors.len());

    for g in g_vectors {
        let qpg = [
            q_cart[0] + g.cartesian[0],
            q_cart[1] + g.cartesian[1],
            q_cart[2] + g.cartesian[2],
        ];
        let norm2 = qpg[0] * qpg[0] + qpg[1] * qpg[1] + qpg[2] * qpg[2];
        if !norm2.is_finite() {
            return Err(HamiltonianError::NonFinite);
        }
        if norm2 <= ZERO_MOMENTUM_SQ {
            out.push(Complex64::new(0.0, 0.0));
            continue;
        }
        let key = norm2.to_bits();
        let v = if let Some(&cached) = cache.get(&key) {
            cached
        } else {
            let val = evaluator
                .eval(ShellKind::LocalValue, norm2.sqrt())?
                .ok_or(HamiltonianError::NonFinite)?;
            cache.insert(key, val);
            val
        };
        let phase = atomic_phase(qpg, position_bohr)?;
        let coeff = Complex64::new(0.0, -qpg[axis]) * v * phase;
        if !finite_complex(&coeff) {
            return Err(HamiltonianError::NonFinite);
        }
        out.push(coeff);
    }
    Ok(out)
}

/// First-order bare local ionic potential `dV_loc^{kappa, alpha}(q + G)` in
/// `Ha / Bohr` placed directly on a canonical 3D reciprocal FFT grid of shape
/// `dims` (ready for `fft.to_real`).
///
/// When `cutoff_rho` is `Some(ecut_rho)`, includes every canonical FFT grid
/// vector `G` satisfying `0.5 * |q + G|^2 <= ecut_rho * (1 + CUTOFF_TOLERANCE)`
/// (the exact `q`-shifted density sphere, avoiding boundary truncation when
/// `q != 0` shifts Miller indices outside the Gamma sphere). When `None`,
/// evaluates all canonical grid frequencies. Zeroes `|q + G|^2 <= ZERO_MOMENTUM_SQ`.
pub fn local_potential_derivative_fft_grid(
    cell: &Cell,
    dims: [usize; 3],
    cutoff_rho: Option<Hartree>,
    potential: &Pseudopotential,
    position_bohr: [f64; 3],
    q_cart: [f64; 3],
    axis: usize,
) -> Result<Array3<Complex64>, HamiltonianError> {
    if dims.contains(&0) {
        return Err(HamiltonianError::Shape);
    }
    let volume_bohr3 = cell.volume_bohr3();
    check_volume(volume_bohr3)?;
    check_vec3(position_bohr)?;
    check_vec3(q_cart)?;
    check_axis(axis)?;
    let limit_g2 = match cutoff_rho {
        Some(ecut) => {
            if !ecut.0.is_finite() || ecut.0 <= 0.0 {
                return Err(HamiltonianError::NonFinite);
            }
            Some(2.0 * ecut.0 * (1.0 + CUTOFF_TOLERANCE))
        }
        None => None,
    };

    let b = cell.reciprocal_columns_inverse_bohr();
    let signed = |idx: usize, n: usize| -> f64 {
        if idx <= (n - 1) / 2 {
            idx as f64
        } else {
            idx as f64 - n as f64
        }
    };

    let mut evaluator = ShellEvaluator::new(potential, volume_bohr3)?;
    let mut cache: HashMap<u64, f64> = HashMap::new();
    let mut grid = Array3::zeros(dims);

    for ((i, j, k), slot) in grid.indexed_iter_mut() {
        let m = [signed(i, dims[0]), signed(j, dims[1]), signed(k, dims[2])];
        let qpg = [
            q_cart[0] + b[0][0] * m[0] + b[0][1] * m[1] + b[0][2] * m[2],
            q_cart[1] + b[1][0] * m[0] + b[1][1] * m[1] + b[1][2] * m[2],
            q_cart[2] + b[2][0] * m[0] + b[2][1] * m[1] + b[2][2] * m[2],
        ];
        let norm2 = qpg[0] * qpg[0] + qpg[1] * qpg[1] + qpg[2] * qpg[2];
        if !norm2.is_finite() {
            return Err(HamiltonianError::NonFinite);
        }
        if norm2 <= ZERO_MOMENTUM_SQ || limit_g2.is_some_and(|lim| norm2 > lim) {
            continue;
        }
        let key = norm2.to_bits();
        let v = if let Some(&cached) = cache.get(&key) {
            cached
        } else {
            let val = evaluator
                .eval(ShellKind::LocalValue, norm2.sqrt())?
                .ok_or(HamiltonianError::NonFinite)?;
            cache.insert(key, val);
            val
        };
        let phase = atomic_phase(qpg, position_bohr)?;
        let coeff = Complex64::new(0.0, -qpg[axis]) * v * phase;
        if !finite_complex(&coeff) {
            return Err(HamiltonianError::NonFinite);
        }
        *slot = coeff;
    }
    Ok(grid)
}

/// Second-order on-site local ionic force-constant contribution `C_loc,onsite`
/// in `Ha / Bohr^2`, contracted against the ground-state density Fourier
/// coefficients `density_g` (forward `1/N` FFT normalization on `basis.vectors()`):
///
/// ```text
/// C_{loc, onsite}[kappa][alpha][beta]
///   = -Omega * sum_{G != 0} G_alpha * G_beta * Re[ n_0(G)^* * v_loc^kappa(|G|) * exp(-i G . tau_kappa) ]
/// ```
///
/// Strictly diagonal in `kappa = kappa'`, real symmetric in `(alpha, beta)`,
/// independent of wavevector `q`, and equal to `-d F_loc / d tau` of
/// [`crate::forces::local_or_core`]. Returned in species-then-position order
/// (matching [`crate::forces::local_or_core`]).
pub fn local_onsite_force_constants(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    species: &[Species<'_>],
    density_g: &[Complex64],
) -> Result<Vec<[[f64; 3]; 3]>, HamiltonianError> {
    check_volume(volume_bohr3)?;
    if density_g.len() != basis.vectors().len() {
        return Err(HamiltonianError::Shape);
    }
    if !density_g.iter().all(finite_complex) {
        return Err(HamiltonianError::NonFinite);
    }

    let mut output = Vec::new();
    let mut per_potential: HashMap<usize, Vec<f64>> = HashMap::new();
    for s in species {
        let potential_id = s.potential as *const _ as *const () as usize;
        #[allow(clippy::map_entry)]
        if !per_potential.contains_key(&potential_id) {
            let mut evaluator = ShellEvaluator::new(s.potential, volume_bohr3)?;
            let mut shells: HashMap<u64, f64> = HashMap::new();
            let radial: Vec<f64> = basis
                .vectors()
                .iter()
                .map(|g| {
                    if g.miller == [0; 3] {
                        return Ok(0.0);
                    }
                    let q = g.norm_squared.sqrt();
                    if let Some(&v) = shells.get(&q.to_bits()) {
                        return Ok(v);
                    }
                    let v = evaluator
                        .eval(ShellKind::LocalValue, q)?
                        .ok_or(HamiltonianError::NonFinite)?;
                    shells.insert(q.to_bits(), v);
                    Ok(v)
                })
                .collect::<Result<_, HamiltonianError>>()?;
            per_potential.insert(potential_id, radial);
        }
        let radial = &per_potential[&potential_id];
        for &position in s.positions_bohr {
            check_vec3(position)?;
            let mut block = [[0.0; 3]; 3];
            for ((g, &v), &n_g) in basis.vectors().iter().zip(radial).zip(density_g) {
                if g.miller == [0; 3] {
                    continue;
                }
                let product = n_g.conj() * v * structure_factor(g.cartesian, &[position])?;
                let weight = -volume_bohr3 * product.re;
                for (row, &ga) in block.iter_mut().zip(&g.cartesian) {
                    let w_a = weight * ga;
                    for (entry, &gb) in row.iter_mut().zip(&g.cartesian) {
                        *entry += w_a * gb;
                    }
                }
            }
            if block.iter().flatten().any(|x| !x.is_finite()) {
                return Err(HamiltonianError::NonFinite);
            }
            output.push(block);
        }
    }
    Ok(output)
}

/// Kleinman-Bylander projectors `P_{mu}(k + G)` and their Cartesian atomic-position
/// derivatives `d P_{mu}(k + G) / d tau_alpha = -i (k + G)_alpha P_{mu}(k + G)`
/// for a single atom on a plane-wave basis.
#[derive(Clone, Debug)]
pub struct AtomProjectorDerivatives {
    /// `projectors[channel][ig] = <k + G | beta_{kappa, channel}>` (dimensionless).
    pub projectors: Vec<Vec<Complex64>>,
    /// `derivatives[axis][channel][ig] = -i (k + G)_axis * projectors[channel][ig]` (`Bohr^-1`).
    pub derivatives: [Vec<Vec<Complex64>>; 3],
    /// Row-major `nc x nc` coupling matrix `D_{mu, nu}` in Hartree.
    pub coupling_hartree: Vec<f64>,
}

/// Evaluate Kleinman-Bylander projectors and their three Cartesian position
/// derivatives for one atom at `position_bohr` on `basis` (`k + G` momenta),
/// matching [`NonlocalOperator::new`] bit-for-bit in projector normalization and
/// channel ordering (`(radial_index, m = -l..=l)`).
pub fn atom_projectors_and_derivatives(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    potential: &Pseudopotential,
    position_bohr: [f64; 3],
) -> Result<AtomProjectorDerivatives, HamiltonianError> {
    check_volume(volume_bohr3)?;
    check_vec3(position_bohr)?;

    let np = potential.projectors().len();
    for i in 0..np {
        for j in 0..np {
            if potential.projectors()[i].l() != potential.projectors()[j].l()
                && potential.dij_hartree()[i * np + j] != 0.0
            {
                return Err(HamiltonianError::AngularCoupling);
            }
        }
    }
    let channels: Vec<_> = potential
        .projectors()
        .iter()
        .enumerate()
        .flat_map(|(i, p)| {
            let l = p.l() as isize;
            (-l..=l).map(move |m| (i, p.l(), m))
        })
        .collect();
    let nc = channels.len();
    let ng = basis.momenta().len();

    let mut projectors = vec![vec![Complex64::new(0.0, 0.0); ng]; nc];
    let mut derivatives = std::array::from_fn(|_| vec![vec![Complex64::new(0.0, 0.0); ng]; nc]);
    let mut radial_cache: HashMap<u64, Vec<f64>> = HashMap::new();
    let inv_sqrt_vol = 1.0 / volume_bohr3.sqrt();

    for (ig, g) in basis.momenta().iter().enumerate() {
        let ph = atomic_phase(g.cartesian, position_bohr)?;
        let key = g.norm_squared.to_bits();
        #[allow(clippy::map_entry)]
        if !radial_cache.contains_key(&key) {
            let q = g.norm_squared.sqrt();
            let mut vals = Vec::with_capacity(np);
            for i in 0..np {
                vals.push(potential.projector_transform(i, q)?);
            }
            radial_cache.insert(key, vals);
        }
        let radial = &radial_cache[&key];
        let direction = if g.norm_squared == 0.0 {
            [0.0, 0.0, 1.0]
        } else {
            g.cartesian
        };
        for (c, &(i, l, m)) in channels.iter().enumerate() {
            let val = Complex64::new(0.0, -1.0).powu(l as u32)
                * real_spherical_harmonic(l, m, direction)?
                * radial[i]
                * inv_sqrt_vol
                * ph;
            if !finite_complex(&val) {
                return Err(HamiltonianError::NonFinite);
            }
            projectors[c][ig] = val;
            for (axis, deriv_axis) in derivatives.iter_mut().enumerate() {
                let dval = Complex64::new(0.0, -g.cartesian[axis]) * val;
                if !finite_complex(&dval) {
                    return Err(HamiltonianError::NonFinite);
                }
                deriv_axis[c][ig] = dval;
            }
        }
    }

    let mut coupling_hartree = vec![0.0; nc * nc];
    for (a, &(i, l, m)) in channels.iter().enumerate() {
        for (b, &(j, ll, mm)) in channels.iter().enumerate() {
            if l == ll && m == mm {
                coupling_hartree[a * nc + b] = potential.dij_hartree()[i * np + j];
            }
        }
    }

    Ok(AtomProjectorDerivatives {
        projectors,
        derivatives,
        coupling_hartree,
    })
}

/// Apply the first-order bare nonlocal perturbation `dV_NL^{atom_index, axis}(q)`
/// to a single Bloch orbital `psi_k` in `basis_k`, writing the result into
/// `out_kq` in the `basis_kq` plane-wave basis (`k' = wrap_fractional(k + q)`):
///
/// ```text
/// (dV_NL^{kappa, alpha}(q) |psi_k>)(G_2)
///   = sum_{mu, nu} D^kappa_{mu, nu} * [
///         (-i (k' + G_2)_alpha) P_{kappa, mu}(k' + G_2) <beta_{kappa, nu}(k) | psi_k>
///       + P_{kappa, mu}(k' + G_2) <d_alpha beta_{kappa, nu}(k) | psi_k>
///     ]
/// ```
///
/// where `<d_alpha beta_{kappa, nu}(k) | psi_k> = sum_{G_1} (+i (k + G_1)_alpha) P_{kappa, nu}(k + G_1)^* psi_k(G_1)`.
/// Reuses the already-built [`NonlocalOperator`] instances at `k` and `k'`;
/// no extra `G_0` phase factor is needed because `k' + G_2 = k + q + (G_2 - G_0)`
/// already carries the physical crystal momentum.
#[allow(clippy::too_many_arguments)]
pub fn apply_nonlocal_derivative(
    op_k: &NonlocalOperator,
    basis_k: &PlaneWaveBasis,
    op_kq: &NonlocalOperator,
    basis_kq: &PlaneWaveBasis,
    atom_index: usize,
    axis: usize,
    psi_k: &[Complex64],
    out_kq: &mut [Complex64],
) -> Result<(), HamiltonianError> {
    check_axis(axis)?;
    let ng_k = basis_k.momenta().len();
    let ng_kq = basis_kq.momenta().len();
    if psi_k.len() != ng_k
        || out_kq.len() != ng_kq
        || op_k.atoms().len() != op_kq.atoms().len()
        || atom_index >= op_k.atoms().len()
    {
        return Err(HamiltonianError::Shape);
    }
    if !psi_k.iter().all(finite_complex) {
        return Err(HamiltonianError::NonFinite);
    }

    out_kq.fill(Complex64::new(0.0, 0.0));
    let atom_k = &op_k.atoms()[atom_index];
    let atom_kq = &op_kq.atoms()[atom_index];
    let nc = atom_k.channel_count();
    if atom_kq.channel_count() != nc
        || atom_k.coupling_hartree().len() != nc * nc
        || atom_kq.coupling_hartree() != atom_k.coupling_hartree()
    {
        return Err(HamiltonianError::Shape);
    }
    if nc == 0 {
        return Ok(());
    }

    let cols_k = atom_k.columns();
    let cols_kq = atom_kq.columns();
    let coupling = atom_k.coupling_hartree();

    let mut p_k = vec![Complex64::new(0.0, 0.0); nc];
    let mut dp_k = vec![Complex64::new(0.0, 0.0); nc];
    for (nu, col) in cols_k.iter().enumerate() {
        if col.len() != ng_k {
            return Err(HamiltonianError::Shape);
        }
        let mut s0 = Complex64::new(0.0, 0.0);
        let mut s1 = Complex64::new(0.0, 0.0);
        for (ig, (&beta, g)) in col.iter().zip(basis_k.momenta()).enumerate() {
            let z = beta.conj() * psi_k[ig];
            s0 += z;
            s1 += Complex64::new(0.0, g.cartesian[axis]) * z;
        }
        p_k[nu] = s0;
        dp_k[nu] = s1;
    }

    let mut wp = vec![Complex64::new(0.0, 0.0); nc];
    let mut wdp = vec![Complex64::new(0.0, 0.0); nc];
    for mu in 0..nc {
        let mut a = Complex64::new(0.0, 0.0);
        let mut b = Complex64::new(0.0, 0.0);
        for nu in 0..nc {
            let d = coupling[mu * nc + nu];
            a += d * p_k[nu];
            b += d * dp_k[nu];
        }
        wp[mu] = a;
        wdp[mu] = b;
    }

    for (mu, col) in cols_kq.iter().enumerate() {
        if col.len() != ng_kq {
            return Err(HamiltonianError::Shape);
        }
        let w0 = wp[mu];
        let w1 = wdp[mu];
        for ((out, &beta), g) in out_kq.iter_mut().zip(col).zip(basis_kq.momenta()) {
            *out += beta * (Complex64::new(0.0, -g.cartesian[axis]) * w0 + w1);
        }
    }

    if !out_kq.iter().all(finite_complex) {
        return Err(HamiltonianError::NonFinite);
    }
    Ok(())
}

/// Apply `dV_NL^{atom_index, axis}(q)` to every band column of `orbitals_k`
/// (`ng_k x nbands`), writing the result into `out_kq` (`ng_kq x nbands`).
#[allow(clippy::too_many_arguments)]
pub fn apply_nonlocal_derivative_block(
    op_k: &NonlocalOperator,
    basis_k: &PlaneWaveBasis,
    op_kq: &NonlocalOperator,
    basis_kq: &PlaneWaveBasis,
    atom_index: usize,
    axis: usize,
    orbitals_k: &ComplexMatrix,
    out_kq: &mut ComplexMatrix,
) -> Result<(), HamiltonianError> {
    if orbitals_k.rows() != basis_k.momenta().len()
        || out_kq.rows() != basis_kq.momenta().len()
        || orbitals_k.cols() != out_kq.cols()
    {
        return Err(HamiltonianError::Shape);
    }
    let nbands = orbitals_k.cols();
    let ng_k = orbitals_k.rows();
    let ng_kq = out_kq.rows();
    let mut psi = vec![Complex64::new(0.0, 0.0); ng_k];
    let mut dst = vec![Complex64::new(0.0, 0.0); ng_kq];
    for band in 0..nbands {
        for (ig, slot) in psi.iter_mut().enumerate() {
            *slot = orbitals_k[(ig, band)];
        }
        apply_nonlocal_derivative(
            op_k, basis_k, op_kq, basis_kq, atom_index, axis, &psi, &mut dst,
        )?;
        for (ig, &val) in dst.iter().enumerate() {
            out_kq[(ig, band)] = val;
        }
    }
    Ok(())
}

/// Second-order on-site nonlocal Kleinman-Bylander force-constant contribution
/// `C_nl,onsite` in `Ha / Bohr^2` for one k-point (sum over k-points for the
/// crystal total):
///
/// ```text
/// C_{nl, onsite}[kappa][alpha][beta]
///   = sum_n f_{n, k} * 2 * sum_{mu, nu} D^kappa_{mu, nu} * Re[
///         (d^2_{alpha beta} p_mu)^* * p_nu + (d_alpha p_mu)^* * (d_beta p_nu)
///     ]
/// ```
///
/// where `occupations` already include normalized `k`-point weight and spin
/// degeneracy (matching [`crate::forces::nonlocal`]), `p_mu = <beta_mu | psi>`,
/// `d_alpha p_mu = sum_G (+i K_alpha) P_mu(K)^* c(G)`, and
/// `d^2_{alpha beta} p_mu = sum_G (-K_alpha K_beta) P_mu(K)^* c(G)`.
///
/// Strictly diagonal in `kappa = kappa'`, real symmetric in `(alpha, beta)`,
/// independent of wavevector `q`, and equal to `-d F_nl / d tau` of
/// [`crate::forces::nonlocal`].
pub fn nonlocal_onsite_force_constants(
    operator: &NonlocalOperator,
    basis: &PlaneWaveBasis,
    orbitals: &ComplexMatrix,
    occupations: &[f64],
) -> Result<Vec<[[f64; 3]; 3]>, HamiltonianError> {
    let ng = basis.momenta().len();
    if orbitals.rows() != ng || orbitals.cols() != occupations.len() {
        return Err(HamiltonianError::Shape);
    }
    if occupations.iter().any(|f| !f.is_finite() || *f < 0.0) {
        return Err(HamiltonianError::NonFinite);
    }

    let mut result = vec![[[0.0; 3]; 3]; operator.atoms().len()];
    for (atom, block) in operator.atoms().iter().zip(&mut result) {
        let nc = atom.channel_count();
        if nc == 0 {
            continue;
        }
        let coupling = atom.coupling_hartree();
        if coupling.len() != nc * nc {
            return Err(HamiltonianError::Shape);
        }
        let cols = atom.columns();
        let mut p0 = vec![Complex64::new(0.0, 0.0); nc];
        let mut p1 = vec![[Complex64::new(0.0, 0.0); 3]; nc];
        let mut p2 = vec![[[Complex64::new(0.0, 0.0); 3]; 3]; nc];

        for (band, &occ) in occupations.iter().enumerate() {
            if occ == 0.0 {
                continue;
            }
            p0.fill(Complex64::new(0.0, 0.0));
            p1.fill([Complex64::new(0.0, 0.0); 3]);
            p2.fill([[Complex64::new(0.0, 0.0); 3]; 3]);

            for (mu, col) in cols.iter().enumerate() {
                if col.len() != ng {
                    return Err(HamiltonianError::Shape);
                }
                for (ig, (&beta, g)) in col.iter().zip(basis.momenta()).enumerate() {
                    let z = beta.conj() * orbitals[(ig, band)];
                    p0[mu] += z;
                    for ((p1_a, p2_row), &ka) in
                        p1[mu].iter_mut().zip(&mut p2[mu]).zip(&g.cartesian)
                    {
                        *p1_a += Complex64::new(0.0, ka) * z;
                        for (p2_ab, &kb) in p2_row.iter_mut().zip(&g.cartesian) {
                            *p2_ab -= (ka * kb) * z;
                        }
                    }
                }
            }

            // Contract with D_{mu, nu}.
            for mu in 0..nc {
                let mut d_p0 = Complex64::new(0.0, 0.0);
                let mut d_p1 = [Complex64::new(0.0, 0.0); 3];
                for nu in 0..nc {
                    let d = coupling[mu * nc + nu];
                    d_p0 += d * p0[nu];
                    for (dp, &v) in d_p1.iter_mut().zip(&p1[nu]) {
                        *dp += d * v;
                    }
                }
                for alpha in 0..3 {
                    let p1_conj = p1[mu][alpha].conj();
                    for beta_ax in 0..3 {
                        let term =
                            (p2[mu][alpha][beta_ax].conj() * d_p0 + p1_conj * d_p1[beta_ax]).re;
                        block[alpha][beta_ax] += 2.0 * occ * term;
                    }
                }
            }
        }
    }

    if result.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err(HamiltonianError::NonFinite);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces;
    use crate::hamiltonian::ionic_local;
    use dft_basis::FftGridSpec;
    use dft_numerics::{Fft3d, FftPlan3d};
    use dft_upf::parse_upf;
    use std::f64::consts::{PI, TAU};

    fn synthetic_upf(include_nonlocal: bool) -> Pseudopotential {
        let n = 601usize;
        let r0 = 0.02;
        let end = 12.0;
        let dx = (1.0_f64 + end / r0).ln() / (n - 1) as f64;
        let r: Vec<f64> = (0..n).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
        let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
        let local: Vec<f64> = r
            .iter()
            .map(|&rv| {
                if rv == 0.0 {
                    -16.0 / PI.sqrt()
                } else {
                    -8.0 * libm::erf(rv) / rv
                }
            })
            .collect();
        let fmt_arr = |vals: &[f64]| {
            vals.iter()
                .map(|v| format!("{v:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let (nproj, lmax, nonlocal_xml) = if include_nonlocal {
            // 4 projectors: two coupled s (l=0), one p (l=1), one d (l=2).
            let ls = [0usize, 0, 1, 2];
            let mut betas = String::new();
            for (i, &l) in ls.iter().enumerate() {
                let vals: Vec<f64> = r
                    .iter()
                    .map(|&rv| rv.powi(l as i32 + 1) * (-rv * rv / (i + 1) as f64).exp())
                    .collect();
                betas.push_str(&format!(
                    "<PP_BETA.{} index=\"{}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{n}\">{}</PP_BETA.{}>",
                    i + 1,
                    i + 1,
                    fmt_arr(&vals),
                    i + 1
                ));
            }
            let dij = "2.0 0.4 0.0 0.0  0.4 4.0 0.0 0.0  0.0 0.0 6.0 0.0  0.0 0.0 0.0 -3.5";
            (4, 2, format!("{betas}<PP_DIJ>{dij}</PP_DIJ>"))
        } else {
            (0, 0, String::new())
        };
        let text = format!(
            r#"<UPF version="2.0.1">
<PP_INFO>SYNTHETIC DFPT test fixture.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic"
 element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
 has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ"
 z_valence="4" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="{lmax}" l_max_rho="0" l_local="-1"
 mesh_size="{n}" number_of_wfc="0" number_of_proj="{nproj}" />
<PP_MESH dx="0.01" mesh="{n}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{nonlocal_xml}</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&local),
            fmt_arr(&vec![0.0; n]),
        );
        parse_upf(&text).unwrap()
    }

    fn skew_cell() -> Cell {
        Cell::from_user_rows_bohr([[6.4, 0.3, 0.1], [0.4, 6.8, -0.2], [0.2, 0.5, 7.1]]).unwrap()
    }

    fn random_vec(n: usize, mut seed: u64) -> Vec<Complex64> {
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / ((1_u64 << 53) as f64) - 0.5
        };
        (0..n).map(|_| Complex64::new(next(), next())).collect()
    }

    #[test]
    fn d_vloc_matches_central_fd_at_gamma_and_nonzero_q() {
        let cell = skew_cell();
        let pp = synthetic_upf(false);
        let ecut = Hartree(2.5);
        let wfc_basis = PlaneWaveBasis::new(&cell, ecut).unwrap();
        let dens_basis = wfc_basis.density_basis(&cell).unwrap();
        let grid = FftGridSpec::new(&dens_basis, &dens_basis, None).unwrap();
        let pos0 = cell.fractional_to_cartesian_bohr([0.11, 0.23, 0.37]);
        let pos1 = cell.fractional_to_cartesian_bohr([0.62, 0.49, 0.71]);
        let h = 1e-5;

        // 1. Gamma q = 0: compare against central FD of hamiltonian::ionic_local.
        for axis in 0..3 {
            let mut p_plus = pos0;
            let mut p_minus = pos0;
            p_plus[axis] += h;
            p_minus[axis] -= h;
            let vp = ionic_local(
                &dens_basis,
                cell.volume_bohr3(),
                &[Species {
                    potential: &pp,
                    positions_bohr: &[p_plus, pos1],
                }],
            )
            .unwrap();
            let vm = ionic_local(
                &dens_basis,
                cell.volume_bohr3(),
                &[Species {
                    potential: &pp,
                    positions_bohr: &[p_minus, pos1],
                }],
            )
            .unwrap();
            let dv_g = local_potential_derivative_g(
                dens_basis.vectors(),
                cell.volume_bohr3(),
                &pp,
                pos0,
                [0.0; 3],
                axis,
            )
            .unwrap();
            assert_eq!(dv_g[0], Complex64::new(0.0, 0.0), "G=0 must vanish");

            let max_err = dv_g
                .iter()
                .zip(vp.iter().zip(&vm))
                .map(|(a, (p, m))| (*a - (*p - *m) / (2.0 * h)).norm())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-9,
                "Gamma dV_loc G-list axis {axis} err={max_err:e}"
            );

            // Also verify local_potential_derivative_fft_grid matches scatter(dv_g) exactly.
            let scattered = grid.scatter(&dv_g).unwrap();
            let fft_grid = local_potential_derivative_fft_grid(
                &cell,
                grid.dims(),
                Some(Hartree(4.0 * ecut.0)),
                &pp,
                pos0,
                [0.0; 3],
                axis,
            )
            .unwrap();
            let grid_err = scattered
                .iter()
                .zip(&fft_grid)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(grid_err < 1e-13, "Gamma FFT grid mismatch err={grid_err:e}");
        }

        // 2. Nonzero commensurate q = (1/3, 0, 0) on a 3x1x1 supercell (genuinely complex!).
        let n_sc = 3usize;
        let q_frac = [1.0 / 3.0, 0.0, 0.0];
        let b = cell.reciprocal_columns_inverse_bohr();
        let q_cart = std::array::from_fn(|i| (0..3).map(|j| b[i][j] * q_frac[j]).sum::<f64>());
        let a_cols = cell.lattice_columns_bohr();
        let sc_cols = std::array::from_fn(|row| {
            [a_cols[row][0] * n_sc as f64, a_cols[row][1], a_cols[row][2]]
        });
        let sc_cell = Cell::from_matrix_columns_bohr(sc_cols).unwrap();
        let sc_dens = PlaneWaveBasis::new(&sc_cell, Hartree(4.0 * ecut.0)).unwrap();
        let prim_dims = [grid.dims()[0] + 2, grid.dims()[1] + 2, grid.dims()[2] + 2];
        let sc_dims = [prim_dims[0] * n_sc, prim_dims[1], prim_dims[2]];
        let sc_grid = FftGridSpec::new(&sc_dens, &sc_dens, Some(sc_dims)).unwrap();
        let mut sc_fft = FftPlan3d::new(sc_dims).unwrap();
        let mut prim_fft = FftPlan3d::new(prim_dims).unwrap();

        let axis = 1usize;
        let dv_q_g = local_potential_derivative_fft_grid(
            &cell,
            prim_dims,
            Some(Hartree(4.0 * ecut.0)),
            &pp,
            pos0,
            q_cart,
            axis,
        )
        .unwrap();
        let mut dv_q_r = Array3::zeros(prim_dims);
        prim_fft.to_real(&dv_q_g, &mut dv_q_r).unwrap();

        // Test both cos(q.R) and sin(q.R) displacements to check real AND imaginary parts of dv_q(r).
        for use_sin in [false, true] {
            let mut eval_sc_vloc = |amp: f64| -> Array3<Complex64> {
                let mut positions = Vec::with_capacity(n_sc);
                for r0 in 0..n_sc {
                    let mut pos = [
                        pos0[0] + a_cols[0][0] * r0 as f64,
                        pos0[1] + a_cols[1][0] * r0 as f64,
                        pos0[2] + a_cols[2][0] * r0 as f64,
                    ];
                    let angle = TAU * q_frac[0] * r0 as f64;
                    let disp = if use_sin { angle.sin() } else { angle.cos() };
                    pos[axis] += amp * disp;
                    positions.push(pos);
                }
                let vg = ionic_local(
                    &sc_dens,
                    sc_cell.volume_bohr3(),
                    &[Species {
                        potential: &pp,
                        positions_bohr: &positions,
                    }],
                )
                .unwrap();
                let rec = sc_grid.scatter(&vg).unwrap();
                let mut real = Array3::zeros(sc_dims);
                sc_fft.to_real(&rec, &mut real).unwrap();
                real
            };
            let vp = eval_sc_vloc(h);
            let vm = eval_sc_vloc(-h);
            let mut max_err = 0.0_f64;
            for i in 0..sc_dims[0] {
                for j in 0..sc_dims[1] {
                    for k in 0..sc_dims[2] {
                        let fd = (vp[[i, j, k]] - vm[[i, j, k]]).re / (2.0 * h);
                        let r_frac_x = (i as f64) / (prim_dims[0] as f64);
                        let bloch = Complex64::from_polar(1.0, TAU * q_frac[0] * r_frac_x);
                        let z = bloch * dv_q_r[[i % prim_dims[0], j, k]];
                        let expected = if use_sin { z.im } else { z.re };
                        max_err = max_err.max((fd - expected).abs());
                    }
                }
            }
            assert!(
                max_err < 1e-9,
                "q=(1/3,0,0) dV_loc use_sin={use_sin} err={max_err:e} Ha/Bohr"
            );
        }
    }

    #[test]
    fn local_onsite_force_constants_matches_fd_of_forces() {
        let cell = skew_cell();
        let pp = synthetic_upf(false);
        let ecut = Hartree(2.5);
        let dens_basis = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut.0)).unwrap();
        let grid = FftGridSpec::new(&dens_basis, &dens_basis, None).unwrap();
        let dims = grid.dims();
        let mut fft = FftPlan3d::new(dims).unwrap();

        // Smooth real periodic density n_0(r).
        let n_r = Array3::from_shape_fn(dims, |(i, j, k)| {
            let x = TAU * i as f64 / dims[0] as f64;
            let y = TAU * j as f64 / dims[1] as f64;
            let z = TAU * k as f64 / dims[2] as f64;
            Complex64::new(
                0.25 + 0.04 * (x - y).cos() + 0.03 * (y + 2.0 * z).sin() + 0.02 * (x + z).cos(),
                0.0,
            )
        });
        let mut n_rec = Array3::zeros(dims);
        fft.to_reciprocal(&n_r, &mut n_rec).unwrap();
        let n_g = grid.gather(&n_rec).unwrap();

        let pos = [
            cell.fractional_to_cartesian_bohr([0.08, 0.19, 0.31]),
            cell.fractional_to_cartesian_bohr([0.55, 0.67, 0.43]),
        ];
        let species = [Species {
            potential: &pp,
            positions_bohr: &pos,
        }];
        let c_loc =
            local_onsite_force_constants(&dens_basis, cell.volume_bohr3(), &species, &n_g).unwrap();
        assert_eq!(c_loc.len(), 2);

        let h = 1e-5;
        for atom_idx in 0..2 {
            for beta in 0..3 {
                let mut pos_p = pos;
                let mut pos_m = pos;
                pos_p[atom_idx][beta] += h;
                pos_m[atom_idx][beta] -= h;
                let fp = forces::local_or_core(
                    &dens_basis,
                    cell.volume_bohr3(),
                    &[Species {
                        potential: &pp,
                        positions_bohr: &pos_p,
                    }],
                    &n_g,
                    false,
                )
                .unwrap();
                let fm = forces::local_or_core(
                    &dens_basis,
                    cell.volume_bohr3(),
                    &[Species {
                        potential: &pp,
                        positions_bohr: &pos_m,
                    }],
                    &n_g,
                    false,
                )
                .unwrap();
                for alpha in 0..3 {
                    let fd = -(fp[atom_idx][alpha] - fm[atom_idx][alpha]) / (2.0 * h);
                    let err = (c_loc[atom_idx][alpha][beta] - fd).abs();
                    assert!(
                        err < 1e-9,
                        "C_loc,onsite atom {atom_idx} ({alpha},{beta}): analytic={} fd={fd} err={err:e}",
                        c_loc[atom_idx][alpha][beta]
                    );
                    assert!(
                        (c_loc[atom_idx][alpha][beta] - c_loc[atom_idx][beta][alpha]).abs() < 1e-14
                    );
                }
            }
        }
    }

    #[test]
    fn nonlocal_derivatives_and_onsite_fc_match_fd_at_gamma_and_nonzero_q() {
        let cell = skew_cell();
        let pp_nl = synthetic_upf(true);
        let pp_loc = synthetic_upf(false);
        let ecut = Hartree(2.5);
        let pos = [
            cell.fractional_to_cartesian_bohr([0.07, 0.14, 0.29]),
            cell.fractional_to_cartesian_bohr([0.52, 0.61, 0.44]),
        ];

        // 1. Local-only potential gives exact zeros for dV_NL and C_nl,onsite.
        let k_frac = [0.17, -0.23, 0.31];
        let basis_k = PlaneWaveBasis::at_k(&cell, ecut, k_frac).unwrap();
        let op_loc = NonlocalOperator::new(
            &basis_k,
            cell.volume_bohr3(),
            &[Species {
                potential: &pp_loc,
                positions_bohr: &pos,
            }],
        )
        .unwrap();
        let psi = random_vec(basis_k.momenta().len(), 101);
        let mut out = vec![Complex64::new(1.0, 1.0); basis_k.momenta().len()];
        apply_nonlocal_derivative(&op_loc, &basis_k, &op_loc, &basis_k, 0, 0, &psi, &mut out)
            .unwrap();
        assert!(out.iter().all(|&z| z == Complex64::new(0.0, 0.0)));

        // 2. Multi-projector nonlocal (s, s, p, d with off-diagonal D_ij) at q = 0 (general k != 0).
        let op_k = NonlocalOperator::new(
            &basis_k,
            cell.volume_bohr3(),
            &[Species {
                potential: &pp_nl,
                positions_bohr: &pos,
            }],
        )
        .unwrap();
        let phi = random_vec(basis_k.momenta().len(), 202);
        let h4 = 1e-4;
        for atom_idx in 0..2 {
            for axis in 0..3 {
                let eval_vnl = |step: f64| -> Vec<Complex64> {
                    let mut p = pos;
                    p[atom_idx][axis] += step;
                    let op = NonlocalOperator::new(
                        &basis_k,
                        cell.volume_bohr3(),
                        &[Species {
                            potential: &pp_nl,
                            positions_bohr: &p,
                        }],
                    )
                    .unwrap();
                    let mut v = vec![Complex64::new(0.0, 0.0); psi.len()];
                    op.apply(&psi, &mut v).unwrap();
                    v
                };
                let vp1 = eval_vnl(h4);
                let vm1 = eval_vnl(-h4);
                let vp2 = eval_vnl(2.0 * h4);
                let vm2 = eval_vnl(-2.0 * h4);

                let mut dv_psi = vec![Complex64::new(0.0, 0.0); psi.len()];
                apply_nonlocal_derivative(
                    &op_k,
                    &basis_k,
                    &op_k,
                    &basis_k,
                    atom_idx,
                    axis,
                    &psi,
                    &mut dv_psi,
                )
                .unwrap();
                let err = (0..psi.len())
                    .map(|ig| {
                        let fd = (-vp2[ig] + 8.0 * vp1[ig] - 8.0 * vm1[ig] + vm2[ig]) / (12.0 * h4);
                        (dv_psi[ig] - fd).norm()
                    })
                    .fold(0.0_f64, f64::max);
                assert!(
                    err < 1e-9,
                    "q=0 dV_NL atom {atom_idx} axis {axis} err={err:e}"
                );

                // Hermiticity at q = 0: <phi | dV_NL | psi> == <dV_NL phi | psi>.
                let mut dv_phi = vec![Complex64::new(0.0, 0.0); phi.len()];
                apply_nonlocal_derivative(
                    &op_k,
                    &basis_k,
                    &op_k,
                    &basis_k,
                    atom_idx,
                    axis,
                    &phi,
                    &mut dv_phi,
                )
                .unwrap();
                let lhs: Complex64 = phi.iter().zip(&dv_psi).map(|(a, b)| a.conj() * b).sum();
                let rhs: Complex64 = dv_phi.iter().zip(&psi).map(|(a, b)| a.conj() * b).sum();
                assert!((lhs - rhs).norm() < 1e-13, "q=0 dV_NL Hermiticity failed");
            }
        }

        // Verify atom_projectors_and_derivatives matches NonlocalOperator columns & -i K_alpha P.
        let p_deriv =
            atom_projectors_and_derivatives(&basis_k, cell.volume_bohr3(), &pp_nl, pos[0]).unwrap();
        let cols0 = op_k.atoms()[0].columns();
        assert_eq!(p_deriv.projectors.len(), cols0.len());
        assert_eq!(p_deriv.coupling_hartree, op_k.atoms()[0].coupling_hartree());
        for (c, col) in cols0.iter().enumerate() {
            for (ig, g) in basis_k.momenta().iter().enumerate() {
                assert!((p_deriv.projectors[c][ig] - col[ig]).norm() < 1e-14);
                for (axis, deriv_axis) in p_deriv.derivatives.iter().enumerate() {
                    let expected = Complex64::new(0.0, -g.cartesian[axis]) * col[ig];
                    assert!((deriv_axis[c][ig] - expected).norm() < 1e-14);
                }
            }
        }

        // 3. C_nl,onsite matches -d F_nl / d tau via central FD of forces::nonlocal.
        let nbands = 3usize;
        let ng_k = basis_k.momenta().len();
        let mut orbitals = ComplexMatrix::zeros(ng_k, nbands).unwrap();
        for band in 0..nbands {
            let v = random_vec(ng_k, 300 + band as u64);
            let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            for (ig, &val) in v.iter().enumerate() {
                orbitals[(ig, band)] = val / norm;
            }
        }
        let occs = [0.5, 0.5, 0.25];
        let c_nl = nonlocal_onsite_force_constants(&op_k, &basis_k, &orbitals, &occs).unwrap();
        for atom_idx in 0..2 {
            for beta in 0..3 {
                let eval_fnl = |step: f64| -> [f64; 3] {
                    let mut p = pos;
                    p[atom_idx][beta] += step;
                    let op = NonlocalOperator::new(
                        &basis_k,
                        cell.volume_bohr3(),
                        &[Species {
                            potential: &pp_nl,
                            positions_bohr: &p,
                        }],
                    )
                    .unwrap();
                    forces::nonlocal(&op, &basis_k, &orbitals, &occs).unwrap()[atom_idx]
                };
                let fp1 = eval_fnl(h4);
                let fm1 = eval_fnl(-h4);
                let fp2 = eval_fnl(2.0 * h4);
                let fm2 = eval_fnl(-2.0 * h4);
                for alpha in 0..3 {
                    let fd = -(-fp2[alpha] + 8.0 * fp1[alpha] - 8.0 * fm1[alpha] + fm2[alpha])
                        / (12.0 * h4);
                    let err = (c_nl[atom_idx][alpha][beta] - fd).abs();
                    assert!(
                        err < 1e-9,
                        "C_nl,onsite atom {atom_idx} ({alpha},{beta}): err={err:e}"
                    );
                    assert!(
                        (c_nl[atom_idx][alpha][beta] - c_nl[atom_idx][beta][alpha]).abs() < 1e-13
                    );
                }
            }
        }

        // 4. Nonzero q = (1/3, 0, 0) WITH BZ wrapping (G_0 != 0!):
        //    k = (0.4, 0.25, -0.15) -> k + q = (0.7333..., 0.25, -0.15) wraps to k' = (-0.2666..., 0.25, -0.15).
        //    Verify both adjoint symmetry AND direct 3x1x1 supercell central FD!
        let n_sc = 3usize;
        let k_wrap = [0.4, 0.25, -0.15];
        let q_frac = [1.0 / 3.0, 0.0, 0.0];
        let kq_frac = [k_wrap[0] + q_frac[0], k_wrap[1], k_wrap[2]];
        let bk = PlaneWaveBasis::at_k(&cell, ecut, k_wrap).unwrap();
        let bkq = PlaneWaveBasis::at_k(&cell, ecut, kq_frac).unwrap();
        let op_bk = NonlocalOperator::new(
            &bk,
            cell.volume_bohr3(),
            &[Species {
                potential: &pp_nl,
                positions_bohr: &pos,
            }],
        )
        .unwrap();
        let op_bkq = NonlocalOperator::new(
            &bkq,
            cell.volume_bohr3(),
            &[Species {
                potential: &pp_nl,
                positions_bohr: &pos,
            }],
        )
        .unwrap();

        let psi_k = random_vec(bk.momenta().len(), 401);
        let phi_kq = random_vec(bkq.momenta().len(), 402);

        // 4a. Adjoint relation: <phi_{k+q} | dV_NL(q) | psi_k> == <psi_k | dV_NL(-q) | phi_{k+q}>^*
        for axis in 0..3 {
            let mut fwd = vec![Complex64::new(0.0, 0.0); bkq.momenta().len()];
            let mut bwd = vec![Complex64::new(0.0, 0.0); bk.momenta().len()];
            apply_nonlocal_derivative(&op_bk, &bk, &op_bkq, &bkq, 0, axis, &psi_k, &mut fwd)
                .unwrap();
            apply_nonlocal_derivative(&op_bkq, &bkq, &op_bk, &bk, 0, axis, &phi_kq, &mut bwd)
                .unwrap();
            let lhs: Complex64 = phi_kq.iter().zip(&fwd).map(|(a, b)| a.conj() * b).sum();
            let rhs: Complex64 = psi_k.iter().zip(&bwd).map(|(a, b)| a.conj() * b).sum();
            assert!(
                (lhs - rhs.conj()).norm() < 1e-13,
                "q!=0 adjoint mismatch axis {axis}: lhs={lhs} rhs*={}",
                rhs.conj()
            );
        }

        // 4b. Direct 3x1x1 supercell central FD check for <phi_{k'} | dV_NL^{0, axis}(q) | psi_k>!
        // Lift |psi_k> and |phi_{k'}> into the 3x1x1 supercell at folded k_sc = (3*k_x mod 1, k_y, k_z).
        // Note: 3 * (k_x + 1/3) = 3*k_x + 1 == 3*k_x (mod 1), so BOTH states live in the SAME supercell k_sc!
        let a_cols = cell.lattice_columns_bohr();
        let sc_cols = std::array::from_fn(|row| {
            [a_cols[row][0] * n_sc as f64, a_cols[row][1], a_cols[row][2]]
        });
        let sc_cell = Cell::from_matrix_columns_bohr(sc_cols).unwrap();
        let k_sc_frac = [k_wrap[0] * n_sc as f64, k_wrap[1], k_wrap[2]];
        let sc_basis = PlaneWaveBasis::at_k(&sc_cell, ecut, k_sc_frac).unwrap();

        let lift = |prim_basis: &PlaneWaveBasis, coeffs: &[Complex64]| -> Vec<Complex64> {
            let mut out = vec![Complex64::new(0.0, 0.0); sc_basis.momenta().len()];
            for (ig_p, gp) in prim_basis.momenta().iter().enumerate() {
                let mut found = false;
                for (ig_s, gs) in sc_basis.momenta().iter().enumerate() {
                    let diff = (gp.cartesian[0] - gs.cartesian[0]).abs()
                        + (gp.cartesian[1] - gs.cartesian[1]).abs()
                        + (gp.cartesian[2] - gs.cartesian[2]).abs();
                    if diff < 1e-11 {
                        out[ig_s] = coeffs[ig_p];
                        found = true;
                        break;
                    }
                }
                assert!(
                    found,
                    "primitive momentum not found in 3x1x1 supercell basis"
                );
            }
            out
        };
        let psi_sc = lift(&bk, &psi_k);
        let phi_sc = lift(&bkq, &phi_kq);

        let axis = 2usize;
        let mut dv_psi = vec![Complex64::new(0.0, 0.0); bkq.momenta().len()];
        apply_nonlocal_derivative(&op_bk, &bk, &op_bkq, &bkq, 0, axis, &psi_k, &mut dv_psi)
            .unwrap();
        let analytic: Complex64 = phi_kq.iter().zip(&dv_psi).map(|(a, b)| a.conj() * b).sum();
        assert!(
            analytic.im.abs() > 1e-5,
            "expected genuinely complex matrix element"
        );

        // Supercell perturbation u_{R, 0} = amp * cos(2pi q.R) gives (1/2) * (dV(+q) + dV(-q)),
        // and only dV(+q) couples |k> -> |k+q> (since k - q != k + q mod G for n_sc = 3!).
        // Similarly u_{R, 0} = amp * sin(2pi q.R) gives (1/(2i)) * (dV(+q) - dV(-q)),
        // so d/d(amp)|cos + i * d/d(amp)|sin == <phi_{k+q} | dV_NL(+q) | psi_k>!
        let sc_matrix_elem = |amp: f64, use_sin: bool| -> Complex64 {
            let mut sc_pos = Vec::with_capacity(2 * n_sc);
            for r0 in 0..n_sc {
                let mut p0 = [
                    pos[0][0] + a_cols[0][0] * r0 as f64,
                    pos[0][1] + a_cols[1][0] * r0 as f64,
                    pos[0][2] + a_cols[2][0] * r0 as f64,
                ];
                let angle = TAU * q_frac[0] * r0 as f64;
                p0[axis] += amp * if use_sin { angle.sin() } else { angle.cos() };
                sc_pos.push(p0);
                sc_pos.push([
                    pos[1][0] + a_cols[0][0] * r0 as f64,
                    pos[1][1] + a_cols[1][0] * r0 as f64,
                    pos[1][2] + a_cols[2][0] * r0 as f64,
                ]);
            }
            let op_sc = NonlocalOperator::new(
                &sc_basis,
                sc_cell.volume_bohr3(),
                &[Species {
                    potential: &pp_nl,
                    positions_bohr: &sc_pos,
                }],
            )
            .unwrap();
            let mut v_psi = vec![Complex64::new(0.0, 0.0); psi_sc.len()];
            op_sc.apply(&psi_sc, &mut v_psi).unwrap();
            phi_sc.iter().zip(&v_psi).map(|(a, b)| a.conj() * b).sum()
        };

        let d_cos = (-sc_matrix_elem(2.0 * h4, false) + 8.0 * sc_matrix_elem(h4, false)
            - 8.0 * sc_matrix_elem(-h4, false)
            + sc_matrix_elem(-2.0 * h4, false))
            / (12.0 * h4);
        let d_sin = (-sc_matrix_elem(2.0 * h4, true) + 8.0 * sc_matrix_elem(h4, true)
            - 8.0 * sc_matrix_elem(-h4, true)
            + sc_matrix_elem(-2.0 * h4, true))
            / (12.0 * h4);
        let fd_complex = d_cos + Complex64::new(0.0, 1.0) * d_sin;
        let err = (analytic - fd_complex).norm();
        assert!(
            err < 1e-9,
            "q=(1/3,0,0) supercell dV_NL mismatch: analytic={analytic} fd={fd_complex} err={err:e}"
        );
    }
}
