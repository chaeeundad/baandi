//! Scattering-path operator `tau(k; z)` and KKR DOS reconstruction (WS1: kkr-core).
//!
//! # Multiple-Scattering Formulation (Hartree Atomic Units)
//!
//! Given the single-site scattering matrix `t(z)` (from [`crate::kkr::scattering`])
//! and the 3D Bravais lattice structure constants `G^0(k; z)` (from [`crate::kkr::structure`]),
//! the k-resolved scattering-path operator is
//!
//! ```text
//! tau(k; z) = [ t(z)^{-1} - G^0(k; z) ]^{-1}
//!           = [ I - t(z) G^0(k; z) ]^{-1} t(z),
//! ```
//!
//! where the second form is algebraically identical whenever `t(z)` is invertible
//! and remains nonsingular in the empty-lattice limit `t(z) -> 0` (yielding `tau = 0`).
//!
//! The site-diagonal Brillouin-zone integral is
//!
//! ```text
//! tau^{00}(z) = sum_k w_k tau(k; z),     sum_k w_k = 1,
//! ```
//!
//! and obeys retarded causality `Im(tau^{00}_{LL}(z)) <= 0` for physical scatterers
//! in the upper half-plane `Im(z) > 0`.
//!
//! # Density of States (Lloyd Formula)
//!
//! In Hartree atomic units (`kappa = sqrt(2 z)`, `Im(kappa) > 0`), the free-electron
//! empty-lattice DOS per primitive cell is
//!
//! ```text
//! n_0(z) = s_spin * (V_cell / (2 pi^2)) * Re(kappa(z)),
//! ```
//!
//! reducing on the real axis (`E > 0`, `eta -> 0+`) to `s_spin * (V_cell / (2 pi^2)) * (2 E)^{1/2}`.
//!
//! For a spherical muffin-tin potential with exact single-site Jost functions `alpha_l(z)`
//! (normalized to `alpha_l = 1` when `V = 0`), the exact Lloyd formula gives
//!
//! ```text
//! n(z) = n_0(z) + Delta n(z),
//! Delta n(z) = -(s_spin / pi) * Im [
//!     sum_{l=0}^{lmax} (2 l + 1) * (alpha'_l(z) / alpha_l(z))
//!   - sum_k w_k Tr( [I - G^0(k; z) t(z)]^{-1} * d/dz (G^0(k; z) t(z)) )
//! ].
//! ```

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Mutex;

use dft_geometry::Cell;
use dft_geometry::kpoints::{
    KPoint, monkhorst_pack, validate as validate_kpoints, wrap_fractional,
};
use nalgebra::DMatrix;
use num_complex::Complex64;

use crate::kkr::conventions::{
    ComplexEnergy, KkrConventions, KkrError, SingleSiteScatterer, SiteTMatrix, TauIntegrator,
    lmmax_for,
};
use crate::kkr::cubic_oh::CubicOhProjector;
use crate::kkr::scalar_rel::{ScalarRelativisticScatterer, ValenceRelativityMode};
use crate::kkr::scattering::{
    CommonMuffinTinPotential, ImportedTMatrixTable, SphericalMuffinTinPotential,
};
use crate::kkr::structure::StructureConstants;

/// Generate the exact `O_h`-reduced irreducible Brillouin zone (IBZ) k-mesh for an
/// unshifted `n_per_axis x n_per_axis x n_per_axis` Gamma-centered Monkhorst-Pack grid
/// on a primitive fcc reciprocal lattice (`B` = bcc reciprocal lattice).
///
/// Exact for scalar Brillouin-zone integrals whose integrand is invariant under the full
/// cubic point group `O_h` (such as the Lloyd DOS of spherical muffin-tin potentials on
/// an fcc Bravais lattice). Exactness against full-BZ integration is verified in unit tests.
pub fn fcc_cubic_ibz_kpoints(n_per_axis: usize) -> Result<Vec<KPoint>, KkrError> {
    if n_per_axis == 0 {
        return Err(KkrError::InvalidInput(
            "fcc_cubic_ibz_kpoints requires n_per_axis >= 1".into(),
        ));
    }
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let n_i = n_per_axis as isize;
    let mut orbits: BTreeMap<[usize; 3], usize> = BTreeMap::new();

    for m0 in 0..n_per_axis {
        let m0_i = m0 as isize;
        for m1 in 0..n_per_axis {
            let m1_i = m1 as isize;
            for m2 in 0..n_per_axis {
                let m2_i = m2 as isize;
                // Integer Cartesian vector c in units of 2*pi / (a * N) for primitive fcc
                // reciprocal basis b_0=(-1,1,1), b_1=(1,-1,1), b_2=(1,1,-1) * (2*pi/a).
                let c = [-m0_i + m1_i + m2_i, m0_i - m1_i + m2_i, m0_i + m1_i - m2_i];
                let mut canon = [m0, m1, m2];
                for perm in PERMS {
                    let p = [c[perm[0]], c[perm[1]], c[perm[2]]];
                    for sign_mask in 0..8usize {
                        let sx = if (sign_mask & 1) == 0 { 1 } else { -1 };
                        let sy = if (sign_mask & 2) == 0 { 1 } else { -1 };
                        let sz = if (sign_mask & 4) == 0 { 1 } else { -1 };
                        let cx = sx * p[0];
                        let cy = sy * p[1];
                        let cz = sz * p[2];
                        let img = [
                            ((cy + cz) / 2).rem_euclid(n_i) as usize,
                            ((cx + cz) / 2).rem_euclid(n_i) as usize,
                            ((cx + cy) / 2).rem_euclid(n_i) as usize,
                        ];
                        if img < canon {
                            canon = img;
                        }
                    }
                }
                *orbits.entry(canon).or_insert(0) += 1;
            }
        }
    }

    let total = (n_per_axis * n_per_axis * n_per_axis) as f64;
    let n_f = n_per_axis as f64;
    let mut kpoints = Vec::with_capacity(orbits.len());
    for (m, count) in orbits {
        let fractional = wrap_fractional([m[0] as f64 / n_f, m[1] as f64 / n_f, m[2] as f64 / n_f])
            .map_err(|e| KkrError::InvalidInput(e.to_string()))?;
        kpoints.push(KPoint {
            fractional,
            weight: count as f64 / total,
        });
    }
    validate_kpoints(&kpoints).map_err(|e| KkrError::InvalidInput(e.to_string()))?;
    Ok(kpoints)
}

/// Cached structure-constant matrices `G^0(k_i; z)` for the most recent complex energy `z`.
type G0EnergyCache = Option<(Complex64, Vec<DMatrix<Complex64>>)>;

/// Brillouin-zone integrator for the KKR scattering-path operator `tau^{00}(z)`.
pub struct BrillouinZoneTau {
    cell: Cell,
    kpoints: Vec<KPoint>,
    kpoints_cart: Vec<[f64; 3]>,
    lmax: usize,
    structure: StructureConstants,
    /// Optional exact cubic `O_h` site-matrix projector (enabled only for `fcc_oh` IBZ).
    cubic_oh_projector: Option<CubicOhProjector>,
    /// Single-entry energy cache so CPA iterations at fixed `z` compute `G^0(k; z)` only once.
    g0_cache: Mutex<G0EnergyCache>,
}

impl BrillouinZoneTau {
    /// Construct a BZ `tau^{00}(z)` integrator from a [`Cell`], validated [`KPoint`] mesh
    /// (positive weights summing to 1), and angular-momentum cutoff `lmax`.
    ///
    /// Leaves point-group site-matrix projection disabled (`None`) so Full-BZ and
    /// non-cubic meshes remain bit-identical. For primitive cubic fcc IBZ meshes, use
    /// [`Self::new_fcc_cubic_ibz`] or [`Self::with_cubic_oh_projection`].
    pub fn new(cell: Cell, kpoints: Vec<KPoint>, lmax: usize) -> Result<Self, KkrError> {
        validate_kpoints(&kpoints).map_err(|e| KkrError::InvalidInput(e.to_string()))?;
        let structure = StructureConstants::new(cell.clone(), lmax)?;
        let kpoints_cart = kpoints
            .iter()
            .map(|kp| structure.k_fractional_to_cartesian(kp.fractional))
            .collect();
        Ok(Self {
            cell,
            kpoints,
            kpoints_cart,
            lmax,
            structure,
            cubic_oh_projector: None,
            g0_cache: Mutex::new(None),
        })
    }

    /// Construct an exact `O_h`-symmetrized primitive cubic fcc IBZ integrator
    /// (`fcc_cubic_ibz_kpoints(n_per_axis)` paired with [`CubicOhProjector`]).
    ///
    /// Fails closed if `cell` is not a primitive cubic fcc cell or `n_per_axis == 0`.
    pub fn new_fcc_cubic_ibz(cell: Cell, n_per_axis: usize, lmax: usize) -> Result<Self, KkrError> {
        if !is_primitive_cubic_fcc_cell(&cell) {
            return Err(KkrError::InvalidInput(
                "BrillouinZoneTau::new_fcc_cubic_ibz requires a primitive cubic fcc cell ([0,a/2,a/2], [a/2,0,a/2], [a/2,a/2,0])"
                    .into(),
            ));
        }
        let kpoints = fcc_cubic_ibz_kpoints(n_per_axis)?;
        Self::new(cell, kpoints, lmax)?.with_cubic_oh_projection()
    }

    /// Enable exact cubic `O_h` site-matrix projection (`P_{O_h}`) on this integrator.
    ///
    /// Fails closed if the underlying cell is not a primitive cubic fcc cell.
    pub fn with_cubic_oh_projection(mut self) -> Result<Self, KkrError> {
        if !is_primitive_cubic_fcc_cell(&self.cell) {
            return Err(KkrError::InvalidInput(
                "cubic O_h site-matrix projection is supported only for primitive cubic fcc cells"
                    .into(),
            ));
        }
        self.cubic_oh_projector = Some(CubicOhProjector::new(self.lmax)?);
        Ok(self)
    }

    /// Returns `true` when cubic `O_h` site-matrix projection is active (`fcc_oh` IBZ mode).
    #[inline]
    pub fn has_cubic_oh_projection(&self) -> bool {
        self.cubic_oh_projector.is_some()
    }

    /// Apply site-matrix point-group projection if enabled, moving `mat` unchanged when `None`.
    pub(crate) fn apply_site_projection(
        &self,
        mat: DMatrix<Complex64>,
    ) -> Result<DMatrix<Complex64>, KkrError> {
        match &self.cubic_oh_projector {
            Some(proj) => proj.project_dmatrix(&mat),
            None => Ok(mat),
        }
    }

    /// Convenience constructor using an unshifted or shifted Monkhorst-Pack k-mesh.
    pub fn from_monkhorst_pack(
        cell: Cell,
        grid: [usize; 3],
        shift: [f64; 3],
        lmax: usize,
    ) -> Result<Self, KkrError> {
        let kpoints =
            monkhorst_pack(grid, shift).map_err(|e| KkrError::InvalidInput(e.to_string()))?;
        Self::new(cell, kpoints, lmax)
    }

    #[inline]
    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    #[inline]
    pub fn kpoints(&self) -> &[KPoint] {
        &self.kpoints
    }

    #[inline]
    pub fn structure(&self) -> &StructureConstants {
        &self.structure
    }

    /// Compute `tau(k; z) = [t(z)^{-1} - G^0(k; z)]^{-1}` at a single Cartesian wavevector
    /// `k_cart_bohr_inv`, returned as `lmmax x lmmax` row-major.
    pub fn tau_at_k(
        &self,
        k_cart_bohr_inv: [f64; 3],
        z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        self.check_t_matrix(t_eff)?;
        let g0 = self
            .structure
            .matrix_dmatrix_cartesian(k_cart_bohr_inv, z)?;
        let t_mat = site_t_to_dmatrix(t_eff);
        let tau = solve_tau_matrix(&t_mat, &g0)?;
        Ok(dmatrix_to_row_major(&tau))
    }

    /// Retrieve (or compute and cache) `G^0(k_i; z)` for all BZ mesh points at energy `z`.
    pub(crate) fn g0_matrices_for_energy(
        &self,
        z: ComplexEnergy,
    ) -> Result<Vec<DMatrix<Complex64>>, KkrError> {
        {
            let guard = self
                .g0_cache
                .lock()
                .map_err(|_| KkrError::InvalidInput("G^0 cache mutex poisoned".into()))?;
            if let Some((cached_z, ref mats)) = *guard
                && cached_z == z.z_ha
            {
                return Ok(mats.clone());
            }
        }
        let mut mats = Vec::with_capacity(self.kpoints_cart.len());
        for &k_cart in &self.kpoints_cart {
            mats.push(self.structure.matrix_dmatrix_cartesian(k_cart, z)?);
        }
        {
            let mut guard = self
                .g0_cache
                .lock()
                .map_err(|_| KkrError::InvalidInput("G^0 cache mutex poisoned".into()))?;
            *guard = Some((z.z_ha, mats.clone()));
        }
        Ok(mats)
    }

    /// Compute `G^0(k_i; z)` for all BZ mesh points at energy `z` without touching the
    /// shared single-entry `g0_cache` mutex.
    ///
    /// Executes the exact same k-point iteration order as [`Self::g0_matrices_for_energy`],
    /// allowing each multicomponent CPA contour worker to hold an immutable stack-local
    /// `G^0(k; z)` slice across all CPA iterations at its assigned contour node `z`.
    pub(crate) fn compute_g0_matrices_uncached(
        &self,
        z: ComplexEnergy,
    ) -> Result<Vec<DMatrix<Complex64>>, KkrError> {
        let mut mats = Vec::with_capacity(self.kpoints_cart.len());
        for &k_cart in &self.kpoints_cart {
            mats.push(self.structure.matrix_dmatrix_cartesian(k_cart, z)?);
        }
        Ok(mats)
    }

    /// Lock-free Brillouin-zone integration of `tau^{00}(z)` using a caller-owned slice of
    /// precomputed `G^0(k_i; z)` matrices (one per BZ k-point in `self.kpoints()` order).
    ///
    /// Executes the exact same k-point loop and floating-point accumulation order as
    /// [`TauIntegrator::integrate_tau`], guaranteeing bit-for-bit (`to_bits()`) identity
    /// with zero mutex contention across concurrent CPA contour workers.
    pub(crate) fn integrate_tau_from_g0_matrices(
        &self,
        g0_mats: &[DMatrix<Complex64>],
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        self.check_t_matrix(t_eff)?;
        if g0_mats.len() != self.kpoints.len() {
            return Err(KkrError::DimensionMismatch {
                expected: self.kpoints.len(),
                got: g0_mats.len(),
            });
        }
        let lmmax = lmmax_for(self.lmax);
        let t_mat = site_t_to_dmatrix(t_eff);

        // Short-circuit exact empty-lattice limit t = 0 cleanly without matrix solves.
        if matrix_max_abs(&t_mat) == 0.0 {
            return Ok(vec![Complex64::new(0.0, 0.0); lmmax * lmmax]);
        }

        let mut tau_sum = DMatrix::<Complex64>::zeros(lmmax, lmmax);
        for (kp, g0) in self.kpoints.iter().zip(g0_mats.iter()) {
            let tau_k = solve_tau_matrix(&t_mat, g0)?;
            tau_sum += tau_k * Complex64::new(kp.weight, 0.0);
        }
        let tau_sum = self.apply_site_projection(tau_sum)?;

        let out = dmatrix_to_row_major(&tau_sum);
        if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(KkrError::NonFinite(
                "non-finite entry in BZ-integrated tau^{00}(z)".into(),
            ));
        }
        Ok(out)
    }

    fn check_t_matrix(&self, t_eff: &SiteTMatrix) -> Result<(), KkrError> {
        let expected = lmmax_for(self.lmax);
        if t_eff.lmax != self.lmax || t_eff.lmmax != expected {
            return Err(KkrError::DimensionMismatch {
                expected,
                got: t_eff.lmmax,
            });
        }
        Ok(())
    }

    /// Lock-free single-energy Brillouin-zone integration of `tau^{00}(z)` that does
    /// not touch the shared single-entry CPA `g0_cache` mutex.
    ///
    /// Executes the exact same k-point loop and floating-point accumulation order as
    /// [`TauIntegrator::integrate_tau`], guaranteeing bit-for-bit (`to_bits()`) identity
    /// while allowing bounded pure-metal contour workers to run with zero shared mutable state.
    pub fn integrate_tau_uncached(
        &self,
        z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        self.check_t_matrix(t_eff)?;
        let lmmax = lmmax_for(self.lmax);
        let t_mat = site_t_to_dmatrix(t_eff);

        if matrix_max_abs(&t_mat) == 0.0 {
            return Ok(vec![Complex64::new(0.0, 0.0); lmmax * lmmax]);
        }

        let mut tau_sum = DMatrix::<Complex64>::zeros(lmmax, lmmax);
        for (kp, &k_cart) in self.kpoints.iter().zip(self.kpoints_cart.iter()) {
            let g0 = self.structure.matrix_dmatrix_cartesian(k_cart, z)?;
            let tau_k = solve_tau_matrix(&t_mat, &g0)?;
            tau_sum += tau_k * Complex64::new(kp.weight, 0.0);
        }
        let tau_sum = self.apply_site_projection(tau_sum)?;

        let out = dmatrix_to_row_major(&tau_sum);
        if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(KkrError::NonFinite(
                "non-finite entry in BZ-integrated tau^{00}(z)".into(),
            ));
        }
        Ok(out)
    }
}

impl TauIntegrator for BrillouinZoneTau {
    fn lmax(&self) -> usize {
        self.lmax
    }

    fn integrate_tau(
        &self,
        z: ComplexEnergy,
        t_eff: &SiteTMatrix,
    ) -> Result<Vec<Complex64>, KkrError> {
        self.check_t_matrix(t_eff)?;
        let lmmax = lmmax_for(self.lmax);
        let t_mat = site_t_to_dmatrix(t_eff);

        // Short-circuit exact empty-lattice limit t = 0 cleanly without matrix solves.
        if matrix_max_abs(&t_mat) == 0.0 {
            return Ok(vec![Complex64::new(0.0, 0.0); lmmax * lmmax]);
        }

        let g0_list = self.g0_matrices_for_energy(z)?;
        let mut tau_sum = DMatrix::<Complex64>::zeros(lmmax, lmmax);
        for (kp, g0) in self.kpoints.iter().zip(g0_list.iter()) {
            let tau_k = solve_tau_matrix(&t_mat, g0)?;
            tau_sum += tau_k * Complex64::new(kp.weight, 0.0);
        }
        let tau_sum = self.apply_site_projection(tau_sum)?;

        let out = dmatrix_to_row_major(&tau_sum);
        if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(KkrError::NonFinite(
                "non-finite entry in BZ-integrated tau^{00}(z)".into(),
            ));
        }
        Ok(out)
    }

    fn project_site_matrix(&self, data: &[Complex64]) -> Option<Vec<Complex64>> {
        self.cubic_oh_projector
            .as_ref()
            .and_then(|proj| proj.project_row_major(data).ok())
    }
}

/// Check that `cell` has canonical primitive cubic fcc lattice vectors
/// `[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]` (`a > 0`).
fn is_primitive_cubic_fcc_cell(cell: &Cell) -> bool {
    let a = cell.lattice_columns_bohr();
    let half = a[1][0];
    if !half.is_finite() || half <= 0.0 {
        return false;
    }
    let expected = [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]];
    let tol = 1e-9 * (1.0 + half.abs());
    for (row, exp_row) in a.iter().zip(expected.iter()) {
        for (&val, &exp_val) in row.iter().zip(exp_row.iter()) {
            if (val - exp_val).abs() > tol {
                return false;
            }
        }
    }
    true
}

/// Solve `tau = [t^{-1} - G^0]^{-1}` robustly across empty (`t = 0`), weak, moderate,
/// and resonant (`||t|| >> 1`) scattering regimes.
fn solve_tau_matrix(
    t_mat: &DMatrix<Complex64>,
    g0: &DMatrix<Complex64>,
) -> Result<DMatrix<Complex64>, KkrError> {
    let n = t_mat.nrows();
    let t_max = matrix_max_abs(t_mat);
    if t_max == 0.0 {
        return Ok(DMatrix::zeros(n, n));
    }

    let eye = DMatrix::<Complex64>::identity(n, n);
    // For very large ||t|| (near a single-site scattering pole), use (t^{-1} - G^0)^{-1}
    // directly when t is invertible; otherwise solve (I - t G^0) tau = t.
    if t_max > 1e4
        && let Some(t_inv) = t_mat.clone().lu().try_inverse()
    {
        let m = t_inv - g0;
        return m
            .lu()
            .try_inverse()
            .ok_or_else(|| KkrError::SingularMatrix("invert (t^{-1} - G^0)".into()));
    }

    let lhs = eye - t_mat * g0;
    lhs.lu()
        .solve(t_mat)
        .ok_or_else(|| KkrError::SingularMatrix("solve (I - t G^0) tau = t".into()))
}

/// Single energy point of a KKR density-of-states calculation (Hartree atomic units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DosPoint {
    /// Real energy `E` in Hartree relative to `v_mtz_ha`.
    pub energy_ha: f64,
    /// Retarded broadening `eta > 0` in Hartree (`z = E + i eta`).
    pub eta_ha: f64,
    /// Free-electron empty-lattice DOS `n_0(z)` in `states / (Ha * cell)` (with spin factor).
    pub free_dos_per_ha: f64,
    /// Lloyd multiple-scattering + single-site correction `Delta n(z)` in `states / (Ha * cell)`.
    pub delta_dos_per_ha: f64,
    /// Total DOS `n(z) = n_0(z) + Delta n(z)` in `states / (Ha * cell)` (with spin factor).
    pub total_dos_per_ha: f64,
}

/// Single energy point of an ASA on-site sphere-integrated KKR DOS calculation
/// (`states / (Ha * primitive cell)`, with spin factor from [`KkrConventions`]),
/// including `l`-resolved partial DOS channels `l = 0..=lmax`.
#[derive(Clone, Debug, PartialEq)]
pub struct AsaDosPoint {
    /// Real energy `E` in Hartree relative to `v_mtz_ha`.
    pub energy_ha: f64,
    /// Retarded broadening `eta > 0` in Hartree (`z = E + i eta`).
    pub eta_ha: f64,
    /// Total ASA sphere-integrated DOS `sum_{l=0}^{lmax} dos_l_per_ha`.
    pub total_dos_per_ha: f64,
    /// Angular-momentum-resolved partial DOS `dos_l_per_ha[l]` for `l = 0..=lmax`.
    pub dos_l_per_ha: Vec<f64>,
}

/// Pure-metal KKR density-of-states calculator using the free-electron baseline
/// and the exact Lloyd formula in Hartree atomic units.
pub struct KkrDosCalculator {
    conventions: KkrConventions,
    bz_tau: BrillouinZoneTau,
}

impl KkrDosCalculator {
    /// Construct a KKR DOS calculator pairing frozen [`KkrConventions`] with a [`BrillouinZoneTau`].
    pub fn new(conventions: KkrConventions, bz_tau: BrillouinZoneTau) -> Result<Self, KkrError> {
        if conventions.lmax != bz_tau.lmax() {
            return Err(KkrError::DimensionMismatch {
                expected: conventions.lmax,
                got: bz_tau.lmax(),
            });
        }
        Ok(Self {
            conventions,
            bz_tau,
        })
    }

    #[inline]
    pub fn conventions(&self) -> KkrConventions {
        self.conventions
    }

    #[inline]
    pub fn bz_tau(&self) -> &BrillouinZoneTau {
        &self.bz_tau
    }

    /// Exact free-electron DOS `n_0(z) = s_spin * (V_cell / (2 pi^2)) * Re(kappa(z))`
    /// in `states / (Ha * primitive cell)`.
    pub fn free_electron_dos_ha(&self, z: ComplexEnergy) -> f64 {
        let vol = self.bz_tau.cell().volume_bohr3();
        let spin = self.conventions.spin.factor();
        let kappa = z.kappa_bohr_inv();
        spin * (vol / (2.0 * PI * PI)) * kappa.re
    }

    /// Exact analytic real-axis integrated free-electron DOS over `[e_min_ha, e_max_ha]`
    /// (`e_min_ha >= 0`, `e_max_ha >= e_min_ha`), in `states / primitive cell` (with spin factor).
    pub fn free_electron_integrated_dos(
        &self,
        e_min_ha: f64,
        e_max_ha: f64,
    ) -> Result<f64, KkrError> {
        if !e_min_ha.is_finite() || !e_max_ha.is_finite() || e_min_ha < 0.0 || e_max_ha < e_min_ha {
            return Err(KkrError::InvalidInput(format!(
                "free_electron_integrated_dos requires 0 <= e_min <= e_max, got [{e_min_ha}, {e_max_ha}]"
            )));
        }
        let vol = self.bz_tau.cell().volume_bohr3();
        let spin = self.conventions.spin.factor();
        let n_hi = (2.0 * e_max_ha).powf(1.5);
        let n_lo = (2.0 * e_min_ha).powf(1.5);
        Ok(spin * (vol / (6.0 * PI * PI)) * (n_hi - n_lo))
    }

    /// Exact analytic integrated broadened free-electron DOS over `[e_min_ha, e_max_ha]`
    /// at fixed retarded broadening `eta_ha > 0`, in `states / primitive cell` (with spin factor):
    /// `int_{e_min}^{e_max} n_0(E + i eta) dE = s_spin * (V_cell / (6 pi^2)) * Re[ kappa(z_max)^3 - kappa(z_min)^3 ]`.
    pub fn free_electron_broadened_integrated_dos(
        &self,
        e_min_ha: f64,
        e_max_ha: f64,
        eta_ha: f64,
    ) -> Result<f64, KkrError> {
        if !e_min_ha.is_finite() || !e_max_ha.is_finite() || e_max_ha < e_min_ha {
            return Err(KkrError::InvalidInput(format!(
                "free_electron_broadened_integrated_dos requires finite e_min <= e_max, got [{e_min_ha}, {e_max_ha}]"
            )));
        }
        let z_min = ComplexEnergy::retarded_ha(e_min_ha, eta_ha)?;
        let z_max = ComplexEnergy::retarded_ha(e_max_ha, eta_ha)?;
        let k_min = z_min.kappa_bohr_inv();
        let k_max = z_max.kappa_bohr_inv();
        let k3_hi = k_max * k_max * k_max;
        let k3_lo = k_min * k_min * k_min;
        let vol = self.bz_tau.cell().volume_bohr3();
        let spin = self.conventions.spin.factor();
        Ok(spin * (vol / (6.0 * PI * PI)) * (k3_hi.re - k3_lo.re))
    }

    /// Evaluate the exact Lloyd-formula DOS for a Pathway A [`CommonMuffinTinPotential`]
    /// at an **absolute** energy `e_abs_ha` (Hartree), verifying that `self.conventions.v_mtz_ha`
    /// matches `common.v_mtz_ha()` and mapping deterministically to `z_rel = (e_abs_ha - v_mtz_ha) + i eta_ha`.
    pub fn dos_common_potential_abs_ha(
        &self,
        common: &CommonMuffinTinPotential,
        e_abs_ha: f64,
        eta_ha: f64,
    ) -> Result<DosPoint, KkrError> {
        if (self.conventions.v_mtz_ha - common.v_mtz_ha()).abs() > 1e-12 {
            return Err(KkrError::InvalidInput(format!(
                "conventions.v_mtz_ha={} does not match common potential v_mtz_ha={}",
                self.conventions.v_mtz_ha,
                common.v_mtz_ha()
            )));
        }
        let z_rel = common.energy_relative_to_mtz_ha(e_abs_ha, eta_ha)?;
        let mut pt = self.dos_muffin_tin(common.potential(), z_rel)?;
        pt.energy_ha = e_abs_ha;
        Ok(pt)
    }

    /// Compute the exact Lloyd-formula DOS `n(z) = n_0(z) + Delta n(z)` for a native
    /// [`SphericalMuffinTinPotential`] at complex energy `z`.
    pub fn dos_muffin_tin(
        &self,
        potential: &SphericalMuffinTinPotential,
        z: ComplexEnergy,
    ) -> Result<DosPoint, KkrError> {
        if potential.lmax() != self.conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.conventions.lmax,
                got: potential.lmax(),
            });
        }
        let n0 = self.free_electron_dos_ha(z);
        let t_center = potential.t_matrix(z)?;
        let t_mat = site_t_to_dmatrix(&t_center);

        // Energy step strictly preserving Im(z) > 0 for holomorphic central difference.
        let delta = (1e-5_f64).min(0.1 * z.z_ha.im);
        let z_plus = ComplexEnergy::retarded_ha(z.z_ha.re + delta, z.z_ha.im)?;
        let z_minus = ComplexEnergy::retarded_ha(z.z_ha.re - delta, z.z_ha.im)?;
        let inv_2delta = 0.5 / delta;

        // 1. Exact single-site Jost-function contribution: sum_l (2l+1) alpha'_l(z) / alpha_l(z).
        let alpha_c = potential.jost_alpha_channels(z)?;
        let alpha_p = potential.jost_alpha_channels(z_plus)?;
        let alpha_m = potential.jost_alpha_channels(z_minus)?;
        let mut ss_trace = Complex64::new(0.0, 0.0);
        for l in 0..=self.conventions.lmax {
            let d_alpha = (alpha_p[l] - alpha_m[l]) * inv_2delta;
            ss_trace += Complex64::new((2 * l + 1) as f64, 0.0) * (d_alpha / alpha_c[l]);
        }

        // 2. Multiple-scattering contribution:
        //    -sum_k w_k Tr( [I - G^0(k; z) t(z)]^{-1} * (dG^0/dz * t + G^0 * dt/dz) ).
        let t_p = site_t_to_dmatrix(&potential.t_matrix(z_plus)?);
        let t_m = site_t_to_dmatrix(&potential.t_matrix(z_minus)?);
        let dt_dz = (t_p - t_m) * Complex64::new(inv_2delta, 0.0);

        let ms_trace = if matrix_max_abs(&t_mat) == 0.0 && matrix_max_abs(&dt_dz) == 0.0 {
            Complex64::new(0.0, 0.0)
        } else {
            self.multiple_scattering_lloyd_trace(z, z_plus, z_minus, inv_2delta, &t_mat, &dt_dz)?
        };

        let spin = self.conventions.spin.factor();
        let delta_dos = -(spin / PI) * (ss_trace + ms_trace).im;
        let total_dos = n0 + delta_dos;

        Ok(DosPoint {
            energy_ha: z.z_ha.re,
            eta_ha: z.z_ha.im,
            free_dos_per_ha: n0,
            delta_dos_per_ha: delta_dos,
            total_dos_per_ha: total_dos,
        })
    }

    /// Compute the Lloyd-formula DOS for an arbitrary [`SingleSiteScatterer`] at complex energy `z`.
    ///
    /// Reconstructs the single-site contribution directly from `t(z)` and `dt/dz` via the
    /// unitary S-matrix `S(z) = I - 4 i kappa(z) t(z)` (`ss_trace = -1/2 Tr(S^{-1} dS/dz)`),
    /// which reduces to the exact Friedel phase-shift derivative on the continuum (`E > 0`)
    /// without dividing by `t(z)`.
    pub fn dos_from_scatterer(
        &self,
        scatterer: &dyn SingleSiteScatterer,
        z: ComplexEnergy,
    ) -> Result<DosPoint, KkrError> {
        if scatterer.lmax() != self.conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.conventions.lmax,
                got: scatterer.lmax(),
            });
        }
        let n0 = self.free_electron_dos_ha(z);
        let t_center = scatterer.t_matrix(z)?;
        let t_mat = site_t_to_dmatrix(&t_center);

        let delta = (1e-5_f64).min(0.1 * z.z_ha.im);
        let z_plus = ComplexEnergy::retarded_ha(z.z_ha.re + delta, z.z_ha.im)?;
        let z_minus = ComplexEnergy::retarded_ha(z.z_ha.re - delta, z.z_ha.im)?;
        let inv_2delta = 0.5 / delta;

        let t_p = site_t_to_dmatrix(&scatterer.t_matrix(z_plus)?);
        let t_m = site_t_to_dmatrix(&scatterer.t_matrix(z_minus)?);
        let dt_dz = (t_p - t_m) * Complex64::new(inv_2delta, 0.0);

        if matrix_max_abs(&t_mat) == 0.0 && matrix_max_abs(&dt_dz) == 0.0 {
            return Ok(DosPoint {
                energy_ha: z.z_ha.re,
                eta_ha: z.z_ha.im,
                free_dos_per_ha: n0,
                delta_dos_per_ha: 0.0,
                total_dos_per_ha: n0,
            });
        }

        let ss_trace = single_site_s_matrix_lloyd_trace(z, &t_mat, &dt_dz)?;
        let ms_trace =
            self.multiple_scattering_lloyd_trace(z, z_plus, z_minus, inv_2delta, &t_mat, &dt_dz)?;

        let spin = self.conventions.spin.factor();
        let delta_dos = -(spin / PI) * (ss_trace + ms_trace).im;
        let total_dos = n0 + delta_dos;

        Ok(DosPoint {
            energy_ha: z.z_ha.re,
            eta_ha: z.z_ha.im,
            free_dos_per_ha: n0,
            delta_dos_per_ha: delta_dos,
            total_dos_per_ha: total_dos,
        })
    }

    /// Pathway B diagnostic observable: BZ-integrated scattering-path spectral trace
    /// `-(s_spin / pi) * Im Tr(tau^{00}(z))` for any [`SingleSiteScatterer`] (including a
    /// discrete [`ImportedTMatrixTable`] evaluated at an exact table energy `z`).
    pub fn tau_trace_from_scatterer(
        &self,
        scatterer: &dyn SingleSiteScatterer,
        z: ComplexEnergy,
    ) -> Result<f64, KkrError> {
        if scatterer.lmax() != self.conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.conventions.lmax,
                got: scatterer.lmax(),
            });
        }
        let lmmax = lmmax_for(self.conventions.lmax);
        let t_mat = scatterer.t_matrix(z)?;
        let tau = self.bz_tau.integrate_tau(z, &t_mat)?;
        let mut im_trace = 0.0_f64;
        for i in 0..lmmax {
            im_trace += tau[i * lmmax + i].im;
        }
        Ok(-(self.conventions.spin.factor() / PI) * im_trace)
    }

    /// Pathway B compatibility: evaluate the Lloyd-formula DOS directly on every energy
    /// point of a discrete [`ImportedTMatrixTable`], computing `dt/dz` via table Lagrange
    /// differentiation without querying off-grid `t(z +/- delta)` values.
    pub fn dos_grid_from_t_table(
        &self,
        table: &ImportedTMatrixTable,
    ) -> Result<Vec<DosPoint>, KkrError> {
        if table.lmax() != self.conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.conventions.lmax,
                got: table.lmax(),
            });
        }
        let spin = self.conventions.spin.factor();
        let mut out = Vec::with_capacity(table.len());
        for idx in 0..table.len() {
            let (z, t_site, dt_site) = table.t_matrix_and_deriv_at(idx)?;
            let n0 = self.free_electron_dos_ha(z);
            let t_mat = site_t_to_dmatrix(t_site);
            let dt_dz = site_t_to_dmatrix(&dt_site);

            if matrix_max_abs(&t_mat) == 0.0 && matrix_max_abs(&dt_dz) == 0.0 {
                out.push(DosPoint {
                    energy_ha: z.z_ha.re,
                    eta_ha: z.z_ha.im,
                    free_dos_per_ha: n0,
                    delta_dos_per_ha: 0.0,
                    total_dos_per_ha: n0,
                });
                continue;
            }

            let delta = (1e-5_f64).min(0.1 * z.z_ha.im);
            let z_plus = ComplexEnergy::retarded_ha(z.z_ha.re + delta, z.z_ha.im)?;
            let z_minus = ComplexEnergy::retarded_ha(z.z_ha.re - delta, z.z_ha.im)?;
            let inv_2delta = 0.5 / delta;

            let ss_trace = single_site_s_matrix_lloyd_trace(z, &t_mat, &dt_dz)?;
            let ms_trace = self
                .multiple_scattering_lloyd_trace(z, z_plus, z_minus, inv_2delta, &t_mat, &dt_dz)?;
            let delta_dos = -(spin / PI) * (ss_trace + ms_trace).im;
            out.push(DosPoint {
                energy_ha: z.z_ha.re,
                eta_ha: z.z_ha.im,
                free_dos_per_ha: n0,
                delta_dos_per_ha: delta_dos,
                total_dos_per_ha: n0 + delta_dos,
            });
        }
        Ok(out)
    }

    /// Evaluate the KKR DOS for a native [`SphericalMuffinTinPotential`] on a fixed energy grid.
    pub fn dos_grid_muffin_tin(
        &self,
        potential: &SphericalMuffinTinPotential,
        energies_ha: &[f64],
        eta_ha: f64,
    ) -> Result<Vec<DosPoint>, KkrError> {
        let mut out = Vec::with_capacity(energies_ha.len());
        for &e in energies_ha {
            let z = ComplexEnergy::retarded_ha(e, eta_ha)?;
            out.push(self.dos_muffin_tin(potential, z)?);
        }
        Ok(out)
    }

    /// Evaluate the KKR DOS for a [`SingleSiteScatterer`] on a fixed energy grid.
    pub fn dos_grid_from_scatterer(
        &self,
        scatterer: &dyn SingleSiteScatterer,
        energies_ha: &[f64],
        eta_ha: f64,
    ) -> Result<Vec<DosPoint>, KkrError> {
        let mut out = Vec::with_capacity(energies_ha.len());
        for &e in energies_ha {
            let z = ComplexEnergy::retarded_ha(e, eta_ha)?;
            out.push(self.dos_from_scatterer(scatterer, z)?);
        }
        Ok(out)
    }

    /// Trapezoidal integration of `total_dos_per_ha` over a sorted energy grid (`states / cell`).
    pub fn integrate_dos_trapezoid(points: &[DosPoint]) -> f64 {
        if points.len() < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        for w in points.windows(2) {
            let de = w[1].energy_ha - w[0].energy_ha;
            sum += 0.5 * de * (w[0].total_dos_per_ha + w[1].total_dos_per_ha);
        }
        sum
    }

    /// Trapezoidal integration of `AsaDosPoint::total_dos_per_ha` over a sorted energy grid (`states / cell`).
    pub fn integrate_asa_dos_trapezoid(points: &[AsaDosPoint]) -> f64 {
        if points.len() < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        for w in points.windows(2) {
            let de = w[1].energy_ha - w[0].energy_ha;
            sum += 0.5 * de * (w[0].total_dos_per_ha + w[1].total_dos_per_ha);
        }
        sum
    }

    /// Compute the exact on-site ASA sphere-integrated KKR DOS (total + `l`-resolved)
    /// over `[0, r_mt]` at complex energy `z`:
    ///
    /// ```text
    /// rho_l(z) = -(s_spin / pi) * Im [
    ///     (2 l + 1) * (-2 i kappa int_0^R R_l^scatt H_l^scatt r^2 dr)
    ///   + (int_0^R [R_l^scatt]^2 r^2 dr) * sum_{m=-l}^l G_back^{00}_{lm, lm}(z)
    /// ],
    /// G_back^{00}(z) = sum_k w_k [ I - G^0(k; z) t(z) ]^{-1} G^0(k; z).
    /// ```
    ///
    /// Requires only a single `G^0(k; z)` evaluation per energy (no finite differences in `z`).
    pub fn dos_asa_muffin_tin(
        &self,
        potential: &SphericalMuffinTinPotential,
        z: ComplexEnergy,
    ) -> Result<AsaDosPoint, KkrError> {
        if potential.lmax() != self.conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.conventions.lmax,
                got: potential.lmax(),
            });
        }
        let lmax = self.conventions.lmax;
        let mut channels = Vec::with_capacity(lmax + 1);
        let mut t_l = Vec::with_capacity(lmax + 1);
        for l in 0..=lmax {
            let ch = potential.solve_channel_with_integrals(l, z)?;
            t_l.push(ch.channel.t_l);
            channels.push(ch);
        }
        let t_site = SiteTMatrix::from_spherical_l(&t_l)?;
        let t_mat = site_t_to_dmatrix(&t_site);
        let g0_list = self.bz_tau.g0_matrices_for_energy(z)?;

        let mut g_back_l_trace = vec![Complex64::new(0.0, 0.0); lmax + 1];
        for (kp, g0) in self.bz_tau.kpoints().iter().zip(g0_list.iter()) {
            let g_back = solve_g_back_matrix(&t_mat, g0)?;
            let wt = Complex64::new(kp.weight, 0.0);
            for (l, slot) in g_back_l_trace.iter_mut().enumerate() {
                let start = l * l;
                let end = (l + 1) * (l + 1);
                let mut l_tr = Complex64::new(0.0, 0.0);
                for idx in start..end {
                    l_tr += g_back[(idx, idx)];
                }
                *slot += l_tr * wt;
            }
        }

        let spin = self.conventions.spin.factor();
        let mut dos_l_per_ha = Vec::with_capacity(lmax + 1);
        for (l, ch) in channels.iter().enumerate() {
            let g_tr = Complex64::new((2 * l + 1) as f64, 0.0) * ch.single_site_integral
                + ch.regular_integral * g_back_l_trace[l];
            dos_l_per_ha.push(-(spin / PI) * g_tr.im);
        }
        let total_dos_per_ha: f64 = dos_l_per_ha.iter().sum();

        if !total_dos_per_ha.is_finite() || dos_l_per_ha.iter().any(|v| !v.is_finite()) {
            return Err(KkrError::NonFinite(format!(
                "non-finite ASA DOS at E={}",
                z.z_ha.re
            )));
        }

        Ok(AsaDosPoint {
            energy_ha: z.z_ha.re,
            eta_ha: z.z_ha.im,
            total_dos_per_ha,
            dos_l_per_ha,
        })
    }

    /// Evaluate the exact on-site ASA sphere-integrated KKR DOS on a fixed energy grid.
    pub fn dos_asa_grid_muffin_tin(
        &self,
        potential: &SphericalMuffinTinPotential,
        energies_ha: &[f64],
        eta_ha: f64,
    ) -> Result<Vec<AsaDosPoint>, KkrError> {
        let mut out = Vec::with_capacity(energies_ha.len());
        for &e in energies_ha {
            let z = ComplexEnergy::retarded_ha(e, eta_ha)?;
            out.push(self.dos_asa_muffin_tin(potential, z)?);
        }
        Ok(out)
    }

    /// Compute the opt-in on-site ASA sphere-integrated KKR DOS at complex energy `z`
    /// under [`ValenceRelativityMode`].
    ///
    /// - [`ValenceRelativityMode::NonRelativistic`] delegates directly to [`Self::dos_asa_muffin_tin`]
    ///   (bit-identical to Week-1).
    /// - [`ValenceRelativityMode::ScalarRelativistic`] uses Koelling-Harmon radial scattering
    ///   profiles with relativistic dispersion `z_eff = z * M_0(z)` in `G^0(k; z_eff)` and
    ///   the exact `M_0(z)` propagator factor on `G_back^{00}(z_eff)`.
    /// - [`ValenceRelativityMode::FullyRelativistic`] fails closed with `KkrError::InvalidInput`.
    pub fn dos_asa_relativistic(
        &self,
        potential: &SphericalMuffinTinPotential,
        z_atom: f64,
        mode: ValenceRelativityMode,
        z: ComplexEnergy,
    ) -> Result<AsaDosPoint, KkrError> {
        if potential.lmax() != self.conventions.lmax {
            return Err(KkrError::DimensionMismatch {
                expected: self.conventions.lmax,
                got: potential.lmax(),
            });
        }
        mode.validate(z_atom)?;
        if matches!(mode, ValenceRelativityMode::NonRelativistic) {
            return self.dos_asa_muffin_tin(potential, z);
        }

        let scatterer = ScalarRelativisticScatterer::new(potential, z_atom, mode)?;
        let m0 = mode.free_mass(z)?;
        let z_eff = mode.effective_free_energy(z)?;

        let lmax = self.conventions.lmax;
        let mut profiles = Vec::with_capacity(lmax + 1);
        let mut t_l = Vec::with_capacity(lmax + 1);
        for l in 0..=lmax {
            let prof = scatterer.solve_channel_with_profile(l, z)?;
            t_l.push(prof.channel.t_l);
            profiles.push(prof);
        }
        let t_site = SiteTMatrix::from_spherical_l(&t_l)?;
        let t_mat = site_t_to_dmatrix(&t_site);
        let g0_list = self.bz_tau.g0_matrices_for_energy(z_eff)?;

        let mut g_back_l_trace = vec![Complex64::new(0.0, 0.0); lmax + 1];
        for (kp, g0) in self.bz_tau.kpoints().iter().zip(g0_list.iter()) {
            let g_back = solve_g_back_matrix(&t_mat, g0)?;
            let wt = Complex64::new(kp.weight, 0.0);
            for (l, slot) in g_back_l_trace.iter_mut().enumerate() {
                let start = l * l;
                let end = (l + 1) * (l + 1);
                let mut l_tr = Complex64::new(0.0, 0.0);
                for idx in start..end {
                    l_tr += g_back[(idx, idx)];
                }
                *slot += l_tr * wt;
            }
        }

        let spin = self.conventions.spin.factor();
        let mut dos_l_per_ha = Vec::with_capacity(lmax + 1);
        for (l, prof) in profiles.iter().enumerate() {
            let g_tr = Complex64::new((2 * l + 1) as f64, 0.0) * prof.single_site_integral
                + prof.regular_integral * m0 * g_back_l_trace[l];
            dos_l_per_ha.push(-(spin / PI) * g_tr.im);
        }
        let total_dos_per_ha: f64 = dos_l_per_ha.iter().sum();

        if !total_dos_per_ha.is_finite() || dos_l_per_ha.iter().any(|v| !v.is_finite()) {
            return Err(KkrError::NonFinite(format!(
                "non-finite scalar-relativistic ASA DOS at E={}",
                z.z_ha.re
            )));
        }

        Ok(AsaDosPoint {
            energy_ha: z.z_ha.re,
            eta_ha: z.z_ha.im,
            total_dos_per_ha,
            dos_l_per_ha,
        })
    }

    /// Evaluate the opt-in scalar-relativistic (or non-relativistic) on-site ASA
    /// sphere-integrated KKR DOS on a fixed energy grid.
    pub fn dos_asa_grid_relativistic(
        &self,
        potential: &SphericalMuffinTinPotential,
        z_atom: f64,
        mode: ValenceRelativityMode,
        energies_ha: &[f64],
        eta_ha: f64,
    ) -> Result<Vec<AsaDosPoint>, KkrError> {
        mode.validate(z_atom)?;
        if matches!(mode, ValenceRelativityMode::NonRelativistic) {
            return self.dos_asa_grid_muffin_tin(potential, energies_ha, eta_ha);
        }
        let mut out = Vec::with_capacity(energies_ha.len());
        for &e in energies_ha {
            let z = ComplexEnergy::retarded_ha(e, eta_ha)?;
            out.push(self.dos_asa_relativistic(potential, z_atom, mode, z)?);
        }
        Ok(out)
    }

    fn multiple_scattering_lloyd_trace(
        &self,
        z: ComplexEnergy,
        z_plus: ComplexEnergy,
        z_minus: ComplexEnergy,
        inv_2delta: f64,
        t_mat: &DMatrix<Complex64>,
        dt_dz: &DMatrix<Complex64>,
    ) -> Result<Complex64, KkrError> {
        let lmmax = lmmax_for(self.conventions.lmax);
        let eye = DMatrix::<Complex64>::identity(lmmax, lmmax);
        let g0_c = self.bz_tau.g0_matrices_for_energy(z)?;
        let g0_p = self.bz_tau.g0_matrices_for_energy(z_plus)?;
        let g0_m = self.bz_tau.g0_matrices_for_energy(z_minus)?;

        let mut trace_sum = Complex64::new(0.0, 0.0);
        for (i, kp) in self.bz_tau.kpoints().iter().enumerate() {
            let dg0_dz = (&g0_p[i] - &g0_m[i]) * Complex64::new(inv_2delta, 0.0);
            let d_g0t = dg0_dz * t_mat + &g0_c[i] * dt_dz;
            let lhs = &eye - &g0_c[i] * t_mat;
            let solved = lhs
                .lu()
                .solve(&d_g0t)
                .ok_or_else(|| KkrError::SingularMatrix("Lloyd trace solve (I - G^0 t)".into()))?;
            trace_sum -= solved.trace() * Complex64::new(kp.weight, 0.0);
        }
        Ok(trace_sum)
    }
}

fn solve_g_back_matrix(
    t_mat: &DMatrix<Complex64>,
    g0: &DMatrix<Complex64>,
) -> Result<DMatrix<Complex64>, KkrError> {
    let n = t_mat.nrows();
    let t_max = matrix_max_abs(t_mat);
    if t_max == 0.0 {
        return Ok(g0.clone());
    }
    let eye = DMatrix::<Complex64>::identity(n, n);
    if t_max > 1e4
        && let Some(t_inv) = t_mat.clone().lu().try_inverse()
    {
        let m = &t_inv - g0;
        let solved = m
            .lu()
            .solve(g0)
            .ok_or_else(|| KkrError::SingularMatrix("solve (t^{-1} - G^0) X = G^0".into()))?;
        return Ok(t_inv * solved);
    }
    let lhs = eye - g0 * t_mat;
    lhs.lu()
        .solve(g0)
        .ok_or_else(|| KkrError::SingularMatrix("solve (I - G^0 t) G_back = G^0".into()))
}

fn single_site_s_matrix_lloyd_trace(
    z: ComplexEnergy,
    t_mat: &DMatrix<Complex64>,
    dt_dz: &DMatrix<Complex64>,
) -> Result<Complex64, KkrError> {
    let n = t_mat.nrows();
    let eye = DMatrix::<Complex64>::identity(n, n);
    let kappa = z.kappa_bohr_inv();
    let inv_kappa = Complex64::new(1.0, 0.0) / kappa;
    let neg_4i = Complex64::new(0.0, -4.0);
    let s_mat = eye + t_mat * (neg_4i * kappa);
    let ds_dz = (t_mat * inv_kappa + dt_dz * kappa) * neg_4i;
    let solved = s_mat
        .lu()
        .solve(&ds_dz)
        .ok_or_else(|| KkrError::SingularMatrix("single-site S-matrix Lloyd solve".into()))?;
    Ok(solved.trace() * Complex64::new(-0.5, 0.0))
}

/// Quantitative DOS comparison metrics matching the frozen Week-1 acceptance contract
/// (`L1`, `L2`, `Linf` normalized errors and composite-trapezoidal integrated weights).
///
/// Enforces exact energy-grid equality with zero post-hoc energy shifting or amplitude rescaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DosComparisonMetrics {
    pub l1_rel: f64,
    pub l2_rel: f64,
    pub linf_rel: f64,
    pub integral_candidate: f64,
    pub integral_reference: f64,
    pub delta_integral: f64,
}

/// Compute frozen Week-1 normalized `L1`, `L2`, `Linf` DOS errors and integrated-weight
/// differences between `candidate` and `reference` on an identical energy grid.
pub fn compare_dos_curves(
    candidate: &[DosPoint],
    reference: &[DosPoint],
) -> Result<DosComparisonMetrics, KkrError> {
    if candidate.len() != reference.len() {
        return Err(KkrError::DimensionMismatch {
            expected: reference.len(),
            got: candidate.len(),
        });
    }
    if candidate.len() < 2 {
        return Err(KkrError::InvalidInput(
            "compare_dos_curves requires at least 2 energy points".into(),
        ));
    }
    for (idx, (c, r)) in candidate.iter().zip(reference.iter()).enumerate() {
        if !c.energy_ha.is_finite()
            || !r.energy_ha.is_finite()
            || !c.eta_ha.is_finite()
            || !r.eta_ha.is_finite()
            || !c.total_dos_per_ha.is_finite()
            || !r.total_dos_per_ha.is_finite()
        {
            return Err(KkrError::NonFinite(format!(
                "non-finite DOS point at index {idx}"
            )));
        }
        if (c.energy_ha - r.energy_ha).abs() > 1e-12 || (c.eta_ha - r.eta_ha).abs() > 1e-12 {
            return Err(KkrError::InvalidInput(format!(
                "DOS grid mismatch at index {idx}: candidate=({}, {}), reference=({}, {}); post-hoc energy shifts are forbidden",
                c.energy_ha, c.eta_ha, r.energy_ha, r.eta_ha
            )));
        }
        if idx > 0 && c.energy_ha <= candidate[idx - 1].energy_ha {
            return Err(KkrError::InvalidInput(format!(
                "DOS energy grid must be strictly increasing at index {idx}"
            )));
        }
    }

    let mut int_abs_diff = 0.0_f64;
    let mut int_abs_ref = 0.0_f64;
    let mut int_sq_diff = 0.0_f64;
    let mut int_sq_ref = 0.0_f64;
    let mut max_abs_diff = 0.0_f64;
    let mut max_abs_ref = 0.0_f64;

    for (c, r) in candidate.iter().zip(reference.iter()) {
        max_abs_diff = max_abs_diff.max((c.total_dos_per_ha - r.total_dos_per_ha).abs());
        max_abs_ref = max_abs_ref.max(r.total_dos_per_ha.abs());
    }

    for i in 0..(candidate.len() - 1) {
        let de = candidate[i + 1].energy_ha - candidate[i].energy_ha;
        let d0 = candidate[i].total_dos_per_ha - reference[i].total_dos_per_ha;
        let d1 = candidate[i + 1].total_dos_per_ha - reference[i + 1].total_dos_per_ha;
        let r0 = reference[i].total_dos_per_ha;
        let r1 = reference[i + 1].total_dos_per_ha;

        int_abs_diff += 0.5 * de * (d0.abs() + d1.abs());
        int_abs_ref += 0.5 * de * (r0.abs() + r1.abs());
        int_sq_diff += 0.5 * de * (d0 * d0 + d1 * d1);
        int_sq_ref += 0.5 * de * (r0 * r0 + r1 * r1);
    }

    if int_abs_ref == 0.0 || int_sq_ref == 0.0 || max_abs_ref == 0.0 {
        return Err(KkrError::InvalidInput(
            "reference DOS curve has zero norm".into(),
        ));
    }

    let integral_candidate = KkrDosCalculator::integrate_dos_trapezoid(candidate);
    let integral_reference = KkrDosCalculator::integrate_dos_trapezoid(reference);

    Ok(DosComparisonMetrics {
        l1_rel: int_abs_diff / int_abs_ref,
        l2_rel: int_sq_diff.sqrt() / int_sq_ref.sqrt(),
        linf_rel: max_abs_diff / max_abs_ref,
        integral_candidate,
        integral_reference,
        delta_integral: (integral_candidate - integral_reference).abs(),
    })
}

fn site_t_to_dmatrix(t_eff: &SiteTMatrix) -> DMatrix<Complex64> {
    let n = t_eff.lmmax;
    DMatrix::from_fn(n, n, |r, c| t_eff.get(r, c))
}

fn dmatrix_to_row_major(mat: &DMatrix<Complex64>) -> Vec<Complex64> {
    let nr = mat.nrows();
    let nc = mat.ncols();
    let mut out = Vec::with_capacity(nr * nc);
    for r in 0..nr {
        for c in 0..nc {
            out.push(mat[(r, c)]);
        }
    }
    out
}

fn matrix_max_abs(mat: &DMatrix<Complex64>) -> f64 {
    mat.iter().map(|v| v.norm()).fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;

    use super::*;
    use crate::kkr::conventions::{SpinNormalization, ha_to_ry};
    use crate::kkr::scattering::CommonPotentialMetadata;

    /// Frozen Week-1 fcc Al lattice parameter in Bohr (`a = 7.6534000000 Bohr`).
    const FCC_AL_A_BOHR: f64 = 7.6534;
    /// Frozen Week-1 fcc Al nuclear charge (`Z = 13`).
    const FCC_AL_Z_ATOM: f64 = 13.0;
    /// Frozen Week-1 complex broadening (`eta = 0.005 Ha = 0.010 Ry`).
    const WEEK1_ETA_HA: f64 = 0.005;

    fn fcc_cell(a_bohr: f64) -> Cell {
        Cell::from_user_rows_bohr([
            [0.0, 0.5 * a_bohr, 0.5 * a_bohr],
            [0.5 * a_bohr, 0.0, 0.5 * a_bohr],
            [0.5 * a_bohr, 0.5 * a_bohr, 0.0],
        ])
        .unwrap()
    }

    /// Local synthetic screened-Coulomb `Z = 13` muffin-tin fixture for fcc Al convergence
    /// testing (Yukawa screening `lambda = 2.1 Bohr^-1`, shifted smoothly to `V_rel(r_mt) = 0`,
    /// 98% touching MT radius `r_mt = 0.98 * a / (2 sqrt(2)) = 2.6517678092 Bohr`).
    ///
    /// **SYNTHETIC LOCAL FIXTURE ONLY — NOT a JuKKR SCF potential or cross-code comparison.**
    fn synthetic_fcc_al_muffin_tin(lmax: usize) -> CommonMuffinTinPotential {
        let r_mt = 0.98 * FCC_AL_A_BOHR / (2.0 * SQRT_2);
        let lambda = 2.1_f64;
        let n_grid = 251usize;
        let r0 = 1e-5_f64;
        let ratio = (r_mt / r0).powf(1.0 / ((n_grid - 1) as f64));
        let r_bohr: Vec<f64> = (0..n_grid)
            .map(|i| {
                if i + 1 == n_grid {
                    r_mt
                } else {
                    r0 * ratio.powi(i as i32)
                }
            })
            .collect();
        let boundary = -(FCC_AL_Z_ATOM / r_mt) * (-lambda * r_mt).exp();
        let v_total_ha: Vec<f64> = r_bohr
            .iter()
            .map(|&r| -(FCC_AL_Z_ATOM / r) * (-lambda * r).exp() - boundary)
            .collect();
        let meta = CommonPotentialMetadata::new(FCC_AL_Z_ATOM, r_mt, 0.0, None, lmax).unwrap();
        CommonMuffinTinPotential::from_v_ha(r_bohr, v_total_ha, meta).unwrap()
    }

    fn analytic_free_electron_curve(
        calc: &KkrDosCalculator,
        energies_ha: &[f64],
        eta_ha: f64,
    ) -> Vec<DosPoint> {
        energies_ha
            .iter()
            .map(|&e| {
                let z = ComplexEnergy::retarded_ha(e, eta_ha).unwrap();
                let n0 = calc.free_electron_dos_ha(z);
                DosPoint {
                    energy_ha: e,
                    eta_ha,
                    free_dos_per_ha: n0,
                    delta_dos_per_ha: 0.0,
                    total_dos_per_ha: n0,
                }
            })
            .collect()
    }

    /// Constant synthetic diagonal scatterer `t_l = value` (for testing tiny perturbations).
    struct ConstantScatterer {
        lmax: usize,
        value: Complex64,
    }

    impl SingleSiteScatterer for ConstantScatterer {
        fn lmax(&self) -> usize {
            self.lmax
        }
        fn t_matrix(&self, _z: ComplexEnergy) -> Result<SiteTMatrix, KkrError> {
            SiteTMatrix::from_spherical_l(&vec![self.value; self.lmax + 1])
        }
    }

    #[test]
    fn empty_lattice_fcc_free_electron_dos_and_integrated_count() {
        let cell = fcc_cell(6.83);
        let vol = cell.volume_bohr3();
        let lmax = 2;
        let conv =
            KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let bz_tau =
            BrillouinZoneTau::from_monkhorst_pack(cell, [4, 4, 4], [0.5; 3], lmax).unwrap();
        let calc = KkrDosCalculator::new(conv, bz_tau).unwrap();

        // 1. Exact V = 0 empty muffin-tin potential (full RK4 radial solve) reproduces free-electron DOS.
        let empty_pot = SphericalMuffinTinPotential::empty(2.3, 151, lmax).unwrap();
        let e_min = 0.05;
        let e_max = 0.55;
        let n_pts = 51;
        let energies: Vec<f64> = (0..n_pts)
            .map(|i| e_min + (e_max - e_min) * (i as f64) / ((n_pts - 1) as f64))
            .collect();
        let eta_ha = 2e-3;

        let dos_empty = calc
            .dos_grid_muffin_tin(&empty_pot, &energies, eta_ha)
            .unwrap();
        let mut max_delta_empty = 0.0_f64;
        let mut max_rel_n0 = 0.0_f64;
        for pt in &dos_empty {
            let exact_real_n0 = 2.0 * (vol / (2.0 * PI * PI)) * (2.0 * pt.energy_ha).sqrt();
            let rel_n0 = (pt.free_dos_per_ha - exact_real_n0).abs() / exact_real_n0;
            let err_delta = pt.delta_dos_per_ha.abs();
            max_rel_n0 = max_rel_n0.max(rel_n0);
            max_delta_empty = max_delta_empty.max(err_delta);
            assert!(
                rel_n0 < 5e-4,
                "free DOS mismatch at E={}: got {}, exact={}, rel={rel_n0:.3e}",
                pt.energy_ha,
                pt.free_dos_per_ha,
                exact_real_n0
            );
            assert!(
                err_delta < 1e-8,
                "empty potential Delta n(E) != 0 at E={}: got {err_delta:.3e}",
                pt.energy_ha
            );
        }

        // Integrated electron count over [e_min, e_max] matches analytic integral.
        let n_integ_num = KkrDosCalculator::integrate_dos_trapezoid(&dos_empty);
        let n_integ_exact = calc.free_electron_integrated_dos(e_min, e_max).unwrap();
        let rel_count_err = (n_integ_num - n_integ_exact).abs() / n_integ_exact;
        assert!(
            rel_count_err < 1e-4,
            "integrated electron count mismatch: num={n_integ_num:.6}, exact={n_integ_exact:.6}, rel={rel_count_err:.3e}"
        );
        println!(
            "empty_lattice_fcc: max_rel_n0={max_rel_n0:.3e}, max_|Delta_n|={max_delta_empty:.3e}, N_num={n_integ_num:.6}, N_exact={n_integ_exact:.6}, rel_N={rel_count_err:.3e}"
        );

        // 2. Exact t = 0 and tiny perturbation |t| = 1e-6 via SingleSiteScatterer.
        let zero_scat = ConstantScatterer {
            lmax,
            value: Complex64::new(0.0, 0.0),
        };
        let z_test = ComplexEnergy::retarded_ha(0.30, 0.01).unwrap();
        let t_zero = zero_scat.t_matrix(z_test).unwrap();
        let tau_zero = calc.bz_tau().integrate_tau(z_test, &t_zero).unwrap();
        assert!(tau_zero.iter().all(|v| v.norm() == 0.0));
        let pt_zero = calc.dos_from_scatterer(&zero_scat, z_test).unwrap();
        assert!(pt_zero.delta_dos_per_ha.abs() < 1e-14);

        let tiny_scat = ConstantScatterer {
            lmax,
            value: Complex64::new(0.0, -1e-6),
        };
        let pt_tiny = calc.dos_from_scatterer(&tiny_scat, z_test).unwrap();
        let rel_tiny =
            (pt_tiny.total_dos_per_ha - pt_tiny.free_dos_per_ha).abs() / pt_tiny.free_dos_per_ha;
        assert!(
            rel_tiny < 1e-4,
            "tiny t=1e-6 perturbation deviated too far from free-electron DOS: rel={rel_tiny:.3e}"
        );
    }

    #[test]
    fn tau_diagonal_causality_and_weak_potential_perturbation_theory() {
        let cell = fcc_cell(6.83);
        let lmax = 2;
        let lmmax = lmmax_for(lmax);
        let conv = KkrConventions::new(lmax, 0.0, SpinNormalization::PerSpin).unwrap();
        let bz_tau =
            BrillouinZoneTau::from_monkhorst_pack(cell, [4, 4, 4], [0.5; 3], lmax).unwrap();
        let calc = KkrDosCalculator::new(conv, bz_tau).unwrap();

        // 1. Physical spherical square well (moderate depth) obeys Im(tau^{00}_{LL}) <= 0.
        let r_mt = 2.3;
        let well = SphericalMuffinTinPotential::square_well(r_mt, 0.45, 151, lmax).unwrap();
        for &e_ha in &[0.12, 0.28, 0.45] {
            let z = ComplexEnergy::retarded_ha(e_ha, 0.015).unwrap();
            let t_mat = well.t_matrix(z).unwrap();
            let tau00 = calc.bz_tau().integrate_tau(z, &t_mat).unwrap();
            for i in 0..lmmax {
                let diag = tau00[i * lmmax + i];
                assert!(
                    diag.im <= 1e-12,
                    "causality violation at E={e_ha}, L={i}: Im(tau^{{00}}_{{LL}}) = {}",
                    diag.im
                );
            }
        }

        // 2. Weak attractive square well V = -V_0 (first-order perturbation check):
        //    For small kappa * r_mt (l <= 2 captures >99.9% of partial waves) and eta > k-mesh spacing,
        //    Delta n^{per spin}(z) ~ +(Omega_mt * V_0) / (2 pi^2) * Re(1 / kappa(z)).
        let r_mt_weak = 1.6;
        let v0 = 1e-3;
        let weak_well = SphericalMuffinTinPotential::square_well(r_mt_weak, v0, 151, lmax).unwrap();
        let e_pt = 0.14;
        let eta_smooth = 0.08;
        let z_pt = ComplexEnergy::retarded_ha(e_pt, eta_smooth).unwrap();
        let dos_pt = calc.dos_muffin_tin(&weak_well, z_pt).unwrap();
        let omega_mt = (4.0 * PI / 3.0) * r_mt_weak.powi(3);
        let expected_delta = (omega_mt * v0) / (2.0 * PI * PI)
            * (Complex64::new(1.0, 0.0) / z_pt.kappa_bohr_inv()).re;
        let rel_err = (dos_pt.delta_dos_per_ha - expected_delta).abs() / expected_delta;
        assert!(
            rel_err < 0.05,
            "weak-well Lloyd DOS vs 1st-order perturbation theory failed: got {}, expected {}, rel={rel_err:.3e}",
            dos_pt.delta_dos_per_ha,
            expected_delta
        );
        println!(
            "weak_well_lloyd: delta_dos={:.6e}, expected={:.6e}, rel_err={rel_err:.3e}",
            dos_pt.delta_dos_per_ha, expected_delta
        );
    }

    #[test]
    fn pathway_b_imported_t_table_compatibility_with_kkr_dos_calculator() {
        let cell = fcc_cell(FCC_AL_A_BOHR);
        let lmax = 2;
        let conv =
            KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let kpts = fcc_cubic_ibz_kpoints(4).unwrap();
        let bz_tau = BrillouinZoneTau::new(cell, kpts, lmax).unwrap();
        let calc = KkrDosCalculator::new(conv, bz_tau).unwrap();

        let well = SphericalMuffinTinPotential::square_well(2.4, 0.55, 151, lmax).unwrap();
        let eta = WEEK1_ETA_HA;
        let energies_ha: Vec<f64> = (0..11).map(|i| 0.20 + 0.01 * (i as f64)).collect();

        // Export t_l(z) into Rydberg units (E_Ry = 2 E_Ha, t_Ry = 2 t_Ha) and re-import.
        let mut energies_ry = Vec::with_capacity(energies_ha.len());
        let mut t_ry_rows = Vec::with_capacity(energies_ha.len());
        for &e in &energies_ha {
            let z = ComplexEnergy::retarded_ha(e, eta).unwrap();
            let t_l_ha = well.t_l_channels(z).unwrap();
            energies_ry.push((ha_to_ry(e), ha_to_ry(eta)));
            t_ry_rows.push(t_l_ha.iter().map(|&v| v * 2.0).collect());
        }
        let table =
            ImportedTMatrixTable::from_spherical_ry(&energies_ry, &t_ry_rows, 1e-12).unwrap();

        // 1. Exact BZ tau-trace parity between ImportedTMatrixTable and native scatterer.
        let mut max_tau_trace_diff = 0.0_f64;
        for &e in &energies_ha {
            let z = ComplexEnergy::retarded_ha(e, eta).unwrap();
            let tr_native = calc.tau_trace_from_scatterer(&well, z).unwrap();
            let tr_table = calc.tau_trace_from_scatterer(&table, z).unwrap();
            max_tau_trace_diff = max_tau_trace_diff.max((tr_native - tr_table).abs());
        }
        assert!(
            max_tau_trace_diff < 1e-13,
            "Pathway B tau_trace mismatch: max_diff={max_tau_trace_diff:.3e}"
        );

        // 2. Discrete-grid Lloyd DOS compatibility via dos_grid_from_t_table.
        let dos_native = calc.dos_grid_muffin_tin(&well, &energies_ha, eta).unwrap();
        let dos_table = calc.dos_grid_from_t_table(&table).unwrap();
        let metrics = compare_dos_curves(&dos_table, &dos_native).unwrap();
        assert!(
            metrics.l1_rel < 0.02,
            "Pathway B Lloyd DOS mismatch vs native muffin-tin: L1={:.3e}, L2={:.3e}, Linf={:.3e}",
            metrics.l1_rel,
            metrics.l2_rel,
            metrics.linf_rel
        );
        println!(
            "pathway_b_compat: max_tau_trace_diff={max_tau_trace_diff:.3e}, L1={:.4}%, L2={:.4}%, Linf={:.4}%, dN={:.3e}",
            100.0 * metrics.l1_rel,
            100.0 * metrics.l2_rel,
            100.0 * metrics.linf_rel,
            metrics.delta_integral
        );
    }

    #[test]
    fn week1_fcc_al_c0_empty_lattice_and_synthetic_convergence() {
        let cell = fcc_cell(FCC_AL_A_BOHR);
        let vol = cell.volume_bohr3();
        assert!(
            (vol - 112.073_579_960_3).abs() < 1e-8,
            "fcc Al cell volume mismatch: {vol:.10}"
        );

        // 1. Verify exact O_h cubic IBZ equivalence against full 4^3 Monkhorst-Pack mesh.
        let synth_l2 = synthetic_fcc_al_muffin_tin(2);
        let full_4 =
            BrillouinZoneTau::from_monkhorst_pack(cell.clone(), [4, 4, 4], [0.0; 3], 2).unwrap();
        let ibz_4 =
            BrillouinZoneTau::new(cell.clone(), fcc_cubic_ibz_kpoints(4).unwrap(), 2).unwrap();
        let conv_l2 =
            KkrConventions::new(2, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let calc_full_4 = KkrDosCalculator::new(conv_l2, full_4).unwrap();
        let calc_ibz_4 = KkrDosCalculator::new(conv_l2, ibz_4).unwrap();
        let z_check = ComplexEnergy::retarded_ha(0.30, WEEK1_ETA_HA).unwrap();
        let d_full = calc_full_4
            .dos_muffin_tin(synth_l2.potential(), z_check)
            .unwrap();
        let d_ibz = calc_ibz_4
            .dos_muffin_tin(synth_l2.potential(), z_check)
            .unwrap();
        let ibz_diff = (d_full.total_dos_per_ha - d_ibz.total_dos_per_ha).abs();
        assert!(
            ibz_diff < 1e-11,
            "O_h IBZ vs full 4^3 MP Lloyd DOS mismatch: diff={ibz_diff:.3e}"
        );

        // 2. Empty-lattice gate C0: lmax = 3, V = 0, fcc Al cell, frozen W_FULL = [-0.10, +0.65] Ha
        //    (151 pts, dE = 0.005 Ha, eta = 0.005 Ha, nonmagnetic spin-summed).
        let lmax_c0 = 3;
        let conv_c0 =
            KkrConventions::new(lmax_c0, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let bz_c0 = BrillouinZoneTau::new(cell.clone(), fcc_cubic_ibz_kpoints(4).unwrap(), lmax_c0)
            .unwrap();
        let calc_c0 = KkrDosCalculator::new(conv_c0, bz_c0).unwrap();

        let r_mt_al = 0.98 * FCC_AL_A_BOHR / (2.0 * SQRT_2);
        let empty_al = SphericalMuffinTinPotential::empty(r_mt_al, 151, lmax_c0).unwrap();
        let w_full: Vec<f64> = (0..151).map(|i| -0.10 + 0.005 * (i as f64)).collect();
        let dos_c0 = calc_c0
            .dos_grid_muffin_tin(&empty_al, &w_full, WEEK1_ETA_HA)
            .unwrap();
        let ref_c0 = analytic_free_electron_curve(&calc_c0, &w_full, WEEK1_ETA_HA);
        let metrics_c0 = compare_dos_curves(&dos_c0, &ref_c0).unwrap();
        assert!(
            metrics_c0.l1_rel <= 0.005,
            "C0 empty-lattice L1 gate (>0.5%) failed: L1={:.4}%",
            100.0 * metrics_c0.l1_rel
        );
        assert!(
            metrics_c0.linf_rel <= 0.005,
            "C0 empty-lattice Linf gate (>0.5%) failed: Linf={:.4}%",
            100.0 * metrics_c0.linf_rel
        );

        let n_exact_broad_full = calc_c0
            .free_electron_broadened_integrated_dos(-0.10, 0.65, WEEK1_ETA_HA)
            .unwrap();
        let rel_n_full =
            (metrics_c0.integral_candidate - n_exact_broad_full).abs() / n_exact_broad_full;
        assert!(
            rel_n_full < 1e-3,
            "C0 integrated W_FULL count mismatch: num={:.6}, exact={:.6}, rel={rel_n_full:.3e}",
            metrics_c0.integral_candidate,
            n_exact_broad_full
        );
        // Occupied window [0.0, 0.43] Ha (indices 20..=106) vs analytic broadened & real-axis counts.
        let n_num_occ = KkrDosCalculator::integrate_dos_trapezoid(&dos_c0[20..=106]);
        let n_exact_broad_occ = calc_c0
            .free_electron_broadened_integrated_dos(0.0, 0.43, WEEK1_ETA_HA)
            .unwrap();
        let n_exact_real_occ = calc_c0.free_electron_integrated_dos(0.0, 0.43).unwrap();
        assert!(
            (n_num_occ - n_exact_broad_occ).abs() / n_exact_broad_occ < 1e-3,
            "C0 occupied count mismatch vs broadened analytic: {n_num_occ:.6} vs {n_exact_broad_occ:.6}"
        );
        assert!(
            (n_num_occ - n_exact_real_occ).abs() / n_exact_real_occ < 0.01,
            "C0 occupied count mismatch vs real-axis analytic: {n_num_occ:.6} vs {n_exact_real_occ:.6}"
        );

        // Constant shifted potential V(r) = V_MTZ = -0.35 Ha (Z = 0) via Pathway A loader:
        // zero energy-offset check at absolute energies E_abs = E_rel - 0.35 Ha.
        let v0_ha = -0.35_f64;
        let const_common = CommonMuffinTinPotential::from_v_ha(
            empty_al.r_bohr().to_vec(),
            vec![v0_ha; empty_al.r_bohr().len()],
            CommonPotentialMetadata::new(0.0, r_mt_al, v0_ha, None, lmax_c0).unwrap(),
        )
        .unwrap();
        let calc_shifted = KkrDosCalculator::new(
            const_common
                .conventions(SpinNormalization::NonmagneticSpinSummed)
                .unwrap(),
            BrillouinZoneTau::new(cell.clone(), fcc_cubic_ibz_kpoints(4).unwrap(), lmax_c0)
                .unwrap(),
        )
        .unwrap();
        let e_rel_probe: Vec<f64> = (0..11).map(|i| 0.05 + 0.05 * (i as f64)).collect();
        let dos_shifted: Vec<DosPoint> = e_rel_probe
            .iter()
            .map(|&e_rel| {
                calc_shifted
                    .dos_common_potential_abs_ha(&const_common, e_rel + v0_ha, WEEK1_ETA_HA)
                    .unwrap()
            })
            .collect();
        let ref_shifted: Vec<DosPoint> = e_rel_probe
            .iter()
            .map(|&e_rel| {
                let z = ComplexEnergy::retarded_ha(e_rel, WEEK1_ETA_HA).unwrap();
                let n0 = calc_shifted.free_electron_dos_ha(z);
                DosPoint {
                    energy_ha: e_rel + v0_ha,
                    eta_ha: WEEK1_ETA_HA,
                    free_dos_per_ha: n0,
                    delta_dos_per_ha: 0.0,
                    total_dos_per_ha: n0,
                }
            })
            .collect();
        let metrics_shifted = compare_dos_curves(&dos_shifted, &ref_shifted).unwrap();
        assert!(
            metrics_shifted.l1_rel <= 0.005,
            "C0 shifted-zero constant-V gate failed: L1={:.4}%",
            100.0 * metrics_shifted.l1_rel
        );

        println!(
            "week1_fcc_al_C0: L1={:.4}%, Linf={:.4}%, N_full={:.6} (exact={:.6}), N_occ_0_0.43={:.6} (real_exact={:.6}), shifted_V0_L1={:.4}%, ibz_vs_full_diff={ibz_diff:.3e}",
            100.0 * metrics_c0.l1_rel,
            100.0 * metrics_c0.linf_rel,
            metrics_c0.integral_candidate,
            n_exact_broad_full,
            n_num_occ,
            n_exact_real_occ,
            100.0 * metrics_shifted.l1_rel
        );

        // 3. Small-mesh (lmax = 2, 3) fixed-potential fcc Al local SYNTHETIC muffin-tin
        //    convergence check on W_EF = [+0.05, +0.65] Ha (25 pts, dE = 0.025 Ha).
        //    Uses coarse-mesh broadening eta = 0.03 Ha (~ k-mesh band spacing on 4^3/6^3) to
        //    prevent discrete free-electron pole undershoot in Lloyd's formula; dense meshes
        //    (12^3, 24^3, 36^3) at frozen eta = 0.005 Ha live in the #[ignore] sweep below.
        //    NOTE: Synthetic local Yukawa-screened Z=13 fixture — NOT a JuKKR comparison claim.
        let synth_l3 = synthetic_fcc_al_muffin_tin(3);
        let w_ef_coarse: Vec<f64> = (0..25).map(|i| 0.05 + 0.025 * (i as f64)).collect();
        let eta_coarse_ha = 0.03_f64;

        let calc_l2_k6 = KkrDosCalculator::new(
            conv_l2,
            BrillouinZoneTau::new(cell.clone(), fcc_cubic_ibz_kpoints(6).unwrap(), 2).unwrap(),
        )
        .unwrap();
        let calc_l3_k4 = KkrDosCalculator::new(
            conv_c0,
            BrillouinZoneTau::new(cell.clone(), fcc_cubic_ibz_kpoints(4).unwrap(), 3).unwrap(),
        )
        .unwrap();
        let calc_l3_k6 = KkrDosCalculator::new(
            conv_c0,
            BrillouinZoneTau::new(cell, fcc_cubic_ibz_kpoints(6).unwrap(), 3).unwrap(),
        )
        .unwrap();

        let dos_l2_k6 = calc_l2_k6
            .dos_grid_muffin_tin(synth_l2.potential(), &w_ef_coarse, eta_coarse_ha)
            .unwrap();
        let dos_l3_k4 = calc_l3_k4
            .dos_grid_muffin_tin(synth_l3.potential(), &w_ef_coarse, eta_coarse_ha)
            .unwrap();
        let dos_l3_k6 = calc_l3_k6
            .dos_grid_muffin_tin(synth_l3.potential(), &w_ef_coarse, eta_coarse_ha)
            .unwrap();

        for (label, curve) in [
            ("lmax2_6^3", &dos_l2_k6),
            ("lmax3_4^3", &dos_l3_k4),
            ("lmax3_6^3", &dos_l3_k6),
        ] {
            for pt in curve {
                assert!(
                    pt.total_dos_per_ha.is_finite() && pt.total_dos_per_ha > 0.0,
                    "synthetic fcc Al {label} non-positive DOS at E={}: {}",
                    pt.energy_ha,
                    pt.total_dos_per_ha
                );
            }
        }

        let lmax_delta = compare_dos_curves(&dos_l2_k6, &dos_l3_k6).unwrap();
        let kmesh_delta = compare_dos_curves(&dos_l3_k4, &dos_l3_k6).unwrap();
        assert!(
            lmax_delta.l1_rel < 0.25,
            "synthetic fcc Al lmax=2 vs lmax=3 L1 unexpectedly large: {:.2}%",
            100.0 * lmax_delta.l1_rel
        );
        assert!(
            kmesh_delta.l1_rel < 0.25,
            "synthetic fcc Al 4^3 vs 6^3 L1 unexpectedly large: {:.2}%",
            100.0 * kmesh_delta.l1_rel
        );
        println!(
            "[SYNTHETIC LOCAL FIXTURE — NOT A JUKKR COMPARISON] small-mesh fcc Al W_EF: \
             N(lmax2,6^3)={:.4}, N(lmax3,4^3)={:.4}, N(lmax3,6^3)={:.4}, \
             lmax(2 vs 3) L1={:.3}% dN={:.4}, kmesh(4^3 vs 6^3) L1={:.3}% dN={:.4}",
            lmax_delta.integral_candidate,
            kmesh_delta.integral_candidate,
            lmax_delta.integral_reference,
            100.0 * lmax_delta.l1_rel,
            lmax_delta.delta_integral,
            100.0 * kmesh_delta.l1_rel,
            kmesh_delta.delta_integral
        );
    }

    #[test]
    #[ignore = "dense Week-1 fcc Al k-mesh/lmax convergence sweep (12^3, 24^3, 36^3); run in --release"]
    fn week1_fcc_al_dense_m1_m2_k1_k2_convergence_sweep() {
        let cell = fcc_cell(FCC_AL_A_BOHR);
        let w_full: Vec<f64> = (0..151).map(|i| -0.10 + 0.005 * (i as f64)).collect();
        let ef_start = 30usize; // E = +0.05 Ha -> W_EF = [+0.05, +0.65] Ha (121 pts)
        let occ_end = 106usize; // E = +0.43 Ha -> occupied window [-0.10, +0.43] Ha (107 pts)

        let conv_l2 =
            KkrConventions::new(2, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let conv_l3 =
            KkrConventions::new(3, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();

        let k12 = fcc_cubic_ibz_kpoints(12).unwrap();
        let k24 = fcc_cubic_ibz_kpoints(24).unwrap();
        let k36 = fcc_cubic_ibz_kpoints(36).unwrap();

        let calc_k1 = KkrDosCalculator::new(
            conv_l3,
            BrillouinZoneTau::new(cell.clone(), k12.clone(), 3).unwrap(),
        )
        .unwrap();
        let calc_m1 = KkrDosCalculator::new(
            conv_l2,
            BrillouinZoneTau::new(cell.clone(), k24.clone(), 2).unwrap(),
        )
        .unwrap();
        let calc_m2 = KkrDosCalculator::new(
            conv_l3,
            BrillouinZoneTau::new(cell.clone(), k24.clone(), 3).unwrap(),
        )
        .unwrap();
        let calc_k2 = KkrDosCalculator::new(
            conv_l3,
            BrillouinZoneTau::new(cell, k36.clone(), 3).unwrap(),
        )
        .unwrap();

        // C0: Empty-lattice zero-offset gate at frozen lmax = 3, 24^3 (IBZ).
        let r_mt_al = 0.98 * FCC_AL_A_BOHR / (2.0 * SQRT_2);
        let empty_al = SphericalMuffinTinPotential::empty(r_mt_al, 151, 3).unwrap();
        let dos_c0 = calc_m2
            .dos_grid_muffin_tin(&empty_al, &w_full, WEEK1_ETA_HA)
            .unwrap();
        let ref_c0 = analytic_free_electron_curve(&calc_m2, &w_full, WEEK1_ETA_HA);
        let m_c0 = compare_dos_curves(&dos_c0, &ref_c0).unwrap();
        assert!(
            m_c0.l1_rel <= 0.005,
            "dense C0 (lmax=3, 24^3) empty-lattice gate failed: L1={:.4}%",
            100.0 * m_c0.l1_rel
        );

        // Frozen M1 / M2 / K1 / K2 sweep on the local synthetic fcc Al fixed muffin-tin fixture.
        let synth_l2 = synthetic_fcc_al_muffin_tin(2);
        let synth_l3 = synthetic_fcc_al_muffin_tin(3);

        let dos_k1 = calc_k1
            .dos_grid_muffin_tin(synth_l3.potential(), &w_full, WEEK1_ETA_HA)
            .unwrap();
        let dos_m1 = calc_m1
            .dos_grid_muffin_tin(synth_l2.potential(), &w_full, WEEK1_ETA_HA)
            .unwrap();
        let dos_m2 = calc_m2
            .dos_grid_muffin_tin(synth_l3.potential(), &w_full, WEEK1_ETA_HA)
            .unwrap();
        let dos_k2 = calc_k2
            .dos_grid_muffin_tin(synth_l3.potential(), &w_full, WEEK1_ETA_HA)
            .unwrap();

        for (tag, curve, require_pos_ef) in [
            ("K1(lmax3,12^3)", &dos_k1, false),
            ("M1(lmax2,24^3)", &dos_m1, true),
            ("M2(lmax3,24^3)", &dos_m2, true),
            ("K2(lmax3,36^3)", &dos_k2, true),
        ] {
            for pt in curve {
                assert!(
                    pt.total_dos_per_ha.is_finite(),
                    "{tag} non-finite DOS at E={}: {}",
                    pt.energy_ha,
                    pt.total_dos_per_ha
                );
            }
            if require_pos_ef {
                for pt in &curve[ef_start..] {
                    assert!(
                        pt.total_dos_per_ha > 0.0,
                        "{tag} non-positive valence DOS in W_EF at E={}: {}",
                        pt.energy_ha,
                        pt.total_dos_per_ha
                    );
                }
            }
        }

        let k1_vs_k2_full = compare_dos_curves(&dos_k1, &dos_k2).unwrap();
        let k1_vs_k2_ef = compare_dos_curves(&dos_k1[ef_start..], &dos_k2[ef_start..]).unwrap();
        let m2_vs_k2_full = compare_dos_curves(&dos_m2, &dos_k2).unwrap();
        let m2_vs_k2_ef = compare_dos_curves(&dos_m2[ef_start..], &dos_k2[ef_start..]).unwrap();
        let m1_vs_m2_full = compare_dos_curves(&dos_m1, &dos_m2).unwrap();
        let m1_vs_m2_ef = compare_dos_curves(&dos_m1[ef_start..], &dos_m2[ef_start..]).unwrap();

        let n_occ_k1 = KkrDosCalculator::integrate_dos_trapezoid(&dos_k1[..=occ_end]);
        let n_occ_m1 = KkrDosCalculator::integrate_dos_trapezoid(&dos_m1[..=occ_end]);
        let n_occ_m2 = KkrDosCalculator::integrate_dos_trapezoid(&dos_m2[..=occ_end]);
        let n_occ_k2 = KkrDosCalculator::integrate_dos_trapezoid(&dos_k2[..=occ_end]);

        println!(
            "=== Week-1 fcc Al Dense Convergence Sweep [SYNTHETIC LOCAL FIXTURE — NOT A JUKKR COMPARISON] ==="
        );
        println!(
            "cell: a={FCC_AL_A_BOHR:.10} Bohr, Z={FCC_AL_Z_ATOM}, eta={WEEK1_ETA_HA} Ha, IBZ_kpts=(12^3:{}, 24^3:{}, 36^3:{})",
            k12.len(),
            k24.len(),
            k36.len()
        );
        println!(
            "C0 (lmax=3, 24^3, V=0): W_FULL L1={:.4}%, L2={:.4}%, Linf={:.4}%, N_full={:.6}",
            100.0 * m_c0.l1_rel,
            100.0 * m_c0.l2_rel,
            100.0 * m_c0.linf_rel,
            m_c0.integral_candidate
        );
        println!(
            "K1 (lmax=3, 12^3) vs K2 (36^3): W_FULL L1={:.4}% L2={:.4}% Linf={:.4}% | W_EF L1={:.4}% | N_occ={:.6} (dN_occ={:.3e}) N_full={:.6}",
            100.0 * k1_vs_k2_full.l1_rel,
            100.0 * k1_vs_k2_full.l2_rel,
            100.0 * k1_vs_k2_full.linf_rel,
            100.0 * k1_vs_k2_ef.l1_rel,
            n_occ_k1,
            (n_occ_k1 - n_occ_k2).abs(),
            k1_vs_k2_full.integral_candidate
        );
        println!(
            "M2 (lmax=3, 24^3) vs K2 (36^3): W_FULL L1={:.4}% L2={:.4}% Linf={:.4}% | W_EF L1={:.4}% | N_occ={:.6} (dN_occ={:.3e}) N_full={:.6}",
            100.0 * m2_vs_k2_full.l1_rel,
            100.0 * m2_vs_k2_full.l2_rel,
            100.0 * m2_vs_k2_full.linf_rel,
            100.0 * m2_vs_k2_ef.l1_rel,
            n_occ_m2,
            (n_occ_m2 - n_occ_k2).abs(),
            m2_vs_k2_full.integral_candidate
        );
        println!(
            "M1 (lmax=2, 24^3) vs M2 (lmax=3, 24^3): W_FULL L1={:.4}% L2={:.4}% Linf={:.4}% | W_EF L1={:.4}% | N_occ={:.6} (dN_occ={:.3e}) N_full={:.6}",
            100.0 * m1_vs_m2_full.l1_rel,
            100.0 * m1_vs_m2_full.l2_rel,
            100.0 * m1_vs_m2_full.linf_rel,
            100.0 * m1_vs_m2_ef.l1_rel,
            n_occ_m1,
            (n_occ_m1 - n_occ_m2).abs(),
            m1_vs_m2_full.integral_candidate
        );
        println!(
            "K2 (lmax=3, 36^3): N_occ={:.6}, N_full={:.6}",
            n_occ_k2, m2_vs_k2_full.integral_reference
        );

        assert!(
            m2_vs_k2_full.l1_rel < k1_vs_k2_full.l1_rel,
            "expected 24^3 vs 36^3 L1 ({:.4}%) < 12^3 vs 36^3 L1 ({:.4}%)",
            100.0 * m2_vs_k2_full.l1_rel,
            100.0 * k1_vs_k2_full.l1_rel
        );
        assert!(
            m2_vs_k2_full.l1_rel <= 0.005,
            "24^3 vs 36^3 self-convergence L1 ({:.4}%) exceeded 0.5%",
            100.0 * m2_vs_k2_full.l1_rel
        );
    }

    /// Minimal self-contained FIPS 180-4 SHA-256 hex digest for provenance recording in
    /// matched-input verification tests (zero extra crate dependencies).
    fn sha256_hex(data: &[u8]) -> String {
        use std::fmt::Write as _;

        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];

        let bit_len = (data.len() as u64) * 8;
        let mut padded = data.to_vec();
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in padded.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for (slot, bytes) in w[..16].iter_mut().zip(chunk.as_chunks::<4>().0) {
                *slot = u32::from_be_bytes(*bytes);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for (&k_val, &w_val) in K.iter().zip(w.iter()) {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(k_val)
                    .wrapping_add(w_val);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);

                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *dst = dst.wrapping_add(add);
            }
        }

        let mut out = String::with_capacity(64);
        for word in h {
            let _ = write!(out, "{word:08x}");
        }
        out
    }

    #[test]
    fn asa_onsite_dos_positivity_ibz_exactness_and_sha256_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let cell = fcc_cell(FCC_AL_A_BOHR);
        let lmax = 2;
        let conv =
            KkrConventions::new(lmax, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let full_4 =
            BrillouinZoneTau::from_monkhorst_pack(cell.clone(), [4, 4, 4], [0.0; 3], lmax).unwrap();
        let ibz_4 = BrillouinZoneTau::new(cell, fcc_cubic_ibz_kpoints(4).unwrap(), lmax).unwrap();
        let calc_full = KkrDosCalculator::new(conv, full_4).unwrap();
        let calc_ibz = KkrDosCalculator::new(conv, ibz_4).unwrap();

        let synth = synthetic_fcc_al_muffin_tin(lmax);
        let z = ComplexEnergy::retarded_ha(0.225, WEEK1_ETA_HA).unwrap();
        let d_full = calc_full.dos_asa_muffin_tin(synth.potential(), z).unwrap();
        let d_ibz = calc_ibz.dos_asa_muffin_tin(synth.potential(), z).unwrap();

        // Exact O_h IBZ invariance for every l-channel and total ASA DOS.
        assert!(
            (d_full.total_dos_per_ha - d_ibz.total_dos_per_ha).abs() < 1e-11,
            "ASA IBZ vs full 4^3 total mismatch: {} vs {}",
            d_full.total_dos_per_ha,
            d_ibz.total_dos_per_ha
        );
        for l in 0..=lmax {
            assert!(
                (d_full.dos_l_per_ha[l] - d_ibz.dos_l_per_ha[l]).abs() < 1e-11,
                "ASA IBZ vs full 4^3 l={l} mismatch"
            );
            assert!(
                d_ibz.dos_l_per_ha[l] > 0.0,
                "ASA l={l} partial DOS must be strictly positive even on coarse 4^3 at eta=0.005 Ha, got {}",
                d_ibz.dos_l_per_ha[l]
            );
        }
    }

    #[test]
    #[ignore = "matched-input JuKKR v3.6 fcc Al DOS check; run with --release"]
    fn week1_fcc_al_matched_jukkr_dos_check() {
        use std::fmt::Write as _;
        use std::fs;
        use std::path::PathBuf;
        use std::time::Instant;

        let pot_csv_path = std::env::var("BAANDI_KKR_POTENTIAL_CSV")
            .expect("BAANDI_KKR_POTENTIAL_CSV must point to common_potential_al_fcc.csv");
        let out_dir = PathBuf::from(
            std::env::var("BAANDI_KKR_OUT_DIR")
                .expect("BAANDI_KKR_OUT_DIR must point to output directory"),
        );
        fs::create_dir_all(&out_dir).expect("create BAANDI_KKR_OUT_DIR");

        let pinned_sha = std::env::var("BAANDI_PINNED_SHA")
            .ok()
            .filter(|s| s.len() == 40 && s.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')))
            .unwrap_or_else(|| "4bb3188a834ff3d5397bcf6f15ec43d535e5f54c".to_string());

        let pot_bytes = fs::read(&pot_csv_path).expect("read BAANDI_KKR_POTENTIAL_CSV");
        let pot_sha256 = sha256_hex(&pot_bytes);
        let pot_csv = String::from_utf8(pot_bytes).expect("UTF-8 potential CSV");

        let pot_l3 = CommonMuffinTinPotential::from_csv_str(&pot_csv, 3)
            .expect("parse common_potential_al_fcc.csv at lmax=3");
        let pot_l2 = CommonMuffinTinPotential::from_csv_str(&pot_csv, 2)
            .expect("parse common_potential_al_fcc.csv at lmax=2");

        let r_ws = pot_l3.r_mt_bohr();
        assert!((pot_l3.z_atom() - FCC_AL_Z_ATOM).abs() < 1e-12);
        assert!(pot_l3.v_mtz_ha().abs() < 1e-12);

        let cell = fcc_cell(FCC_AL_A_BOHR);
        let vol = cell.volume_bohr3();
        let k24 = fcc_cubic_ibz_kpoints(24).unwrap();

        let conv_l3 =
            KkrConventions::new(3, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let conv_l2 =
            KkrConventions::new(2, 0.0, SpinNormalization::NonmagneticSpinSummed).unwrap();
        let calc_l3 = KkrDosCalculator::new(
            conv_l3,
            BrillouinZoneTau::new(cell.clone(), k24.clone(), 3).unwrap(),
        )
        .unwrap();
        let calc_l2 = KkrDosCalculator::new(
            conv_l2,
            BrillouinZoneTau::new(cell, k24.clone(), 2).unwrap(),
        )
        .unwrap();

        let write_artifacts = |check_id: &str,
                               lmax: usize,
                               z_atom: f64,
                               pot_sha: Option<&str>,
                               anchor_mode: &str,
                               e_fermi_ha: f64,
                               points: &[AsaDosPoint]| {
            let mut csv = String::from("energy,im_z,dos_total,dos_s,dos_p,dos_d\n");
            for pt in points {
                let s = pt.dos_l_per_ha.first().copied().unwrap_or(0.0);
                let p = pt.dos_l_per_ha.get(1).copied().unwrap_or(0.0);
                let d = pt.dos_l_per_ha.get(2).copied().unwrap_or(0.0);
                let _ = writeln!(
                    csv,
                    "{:.10e},{:.10e},{:.10e},{:.10e},{:.10e},{:.10e}",
                    pt.energy_ha, pt.eta_ha, pt.total_dos_per_ha, s, p, d
                );
            }
            let csv_path = out_dir.join(format!("baandi_fcc_al_{check_id}.csv"));
            fs::write(&csv_path, csv).expect("write BAANDI DOS CSV");

            let pot_sha_json = match pot_sha {
                Some(h) => format!("\"{h}\""),
                None => "null".to_string(),
            };
            let e_min = points.first().unwrap().energy_ha;
            let e_max = points.last().unwrap().energy_ha;
            let meta = format!(
                "{{\n  \"schema_version\": \"1.0.0\",\n  \"code\": \"baandi\",\n  \"license\": \"GPL-3.0-or-later\",\n  \"release_tag\": \"exp/kkr-cpa-w1\",\n  \"pinned_sha\": \"{pinned_sha}\",\n  \"check_id\": \"{check_id}\",\n  \"pathway\": \"A_common_potential\",\n  \"system\": {{\n    \"material\": \"fcc_Al\",\n    \"z_atom\": {z_atom},\n    \"a_bohr\": {FCC_AL_A_BOHR},\n    \"cell_volume_bohr3\": {vol:.16},\n    \"nspin\": 1,\n    \"radial_equation\": \"non_relativistic\",\n    \"geometry_mode\": \"asa\",\n    \"r_sphere_bohr\": {r_ws:.15},\n    \"potential_sha256\": {pot_sha_json}\n  }},\n  \"units\": {{\n    \"energy\": \"Ha\",\n    \"length\": \"Bohr\",\n    \"dos\": \"states_per_Ha_per_cell\",\n    \"spin_factor\": 2\n  }},\n  \"energy_zero\": {{\n    \"anchor_mode\": \"{anchor_mode}\",\n    \"v_mtz_ha\": 0.0,\n    \"v_mtz_ry\": 0.0,\n    \"e_fermi_pot_ha\": {e_fermi_ha:.16},\n    \"e_fermi_pot_ry\": {:.16},\n    \"energy_shift_applied_ha\": 0.0\n  }},\n  \"lm_basis\": {{\n    \"lmax\": {lmax},\n    \"harmonic_type\": \"real\",\n    \"condon_shortley\": true,\n    \"m_ordering\": \"m=-l..+l\"\n  }},\n  \"broadening\": {{\n    \"eta_ha\": {WEEK1_ETA_HA},\n    \"eta_ry\": {:.16},\n    \"max_im_z_deviation_ha\": 0.0,\n    \"n_energy_points\": {},\n    \"e_min_ha\": {e_min:.16},\n    \"e_max_ha\": {e_max:.16}\n  }},\n  \"kmesh\": {{\n    \"nk1\": 24,\n    \"nk2\": 24,\n    \"nk3\": 24,\n    \"shift\": [0.0, 0.0, 0.0],\n    \"symmetry_reduced\": true,\n    \"quadrature_weights\": \"baandi_fcc_oh_ibz_uniform\"\n  }},\n  \"comparison_policy\": {{\n    \"prospective_track_isolated_from_prosp01_and_s5\": true,\n    \"post_hoc_shift_forbidden\": true,\n    \"majority_vote_forbidden\": true\n  }}\n}}\n",
                ha_to_ry(e_fermi_ha),
                ha_to_ry(WEEK1_ETA_HA),
                points.len()
            );
            let meta_path = out_dir.join(format!("baandi_fcc_al_{check_id}.meta.json"));
            fs::write(&meta_path, meta).expect("write BAANDI DOS meta JSON");
        };

        let t0 = Instant::now();

        // 1. C0: Empty-lattice ASA zero-offset gate (Z=0, V=0, R=R_WS, lmax=3, 24^3 unshifted).
        let c0_energies: Vec<f64> = (0..151).map(|i| -0.10 + 0.005 * (i as f64)).collect();
        let empty_ws = SphericalMuffinTinPotential::empty(r_ws, 201, 3).unwrap();
        let dos_c0 = calc_l3
            .dos_asa_grid_muffin_tin(&empty_ws, &c0_energies, WEEK1_ETA_HA)
            .unwrap();
        write_artifacts("C0", 3, 0.0, None, "synthetic_v_mtz", 0.428_216, &dos_c0);
        let t_c0 = t0.elapsed().as_secs_f64();

        // 2. M2 (Primary) & M1: Frozen SCF fcc Al common potential (E_F = 0.3222365393564865 Ha).
        let e_fermi_al_ha = 0.322_236_539_356_486_5_f64;
        let al_energies: Vec<f64> = (0..151)
            .map(|i| e_fermi_al_ha - 0.50 + 0.005 * (i as f64))
            .collect();

        let dos_m2 = calc_l3
            .dos_asa_grid_muffin_tin(pot_l3.potential(), &al_energies, WEEK1_ETA_HA)
            .unwrap();
        write_artifacts(
            "M2",
            3,
            FCC_AL_Z_ATOM,
            Some(&pot_sha256),
            "scf_e_fermi_pot",
            e_fermi_al_ha,
            &dos_m2,
        );
        let t_m2 = t0.elapsed().as_secs_f64();

        let dos_m1 = calc_l2
            .dos_asa_grid_muffin_tin(pot_l2.potential(), &al_energies, WEEK1_ETA_HA)
            .unwrap();
        write_artifacts(
            "M1",
            2,
            FCC_AL_Z_ATOM,
            Some(&pot_sha256),
            "scf_e_fermi_pot",
            e_fermi_al_ha,
            &dos_m1,
        );
        let t_all = t0.elapsed().as_secs_f64();

        let n_occ_m2 = KkrDosCalculator::integrate_asa_dos_trapezoid(&dos_m2[..=100]);
        let n_full_m2 = KkrDosCalculator::integrate_asa_dos_trapezoid(&dos_m2);
        let n_occ_m1 = KkrDosCalculator::integrate_asa_dos_trapezoid(&dos_m1[..=100]);
        let n_full_m1 = KkrDosCalculator::integrate_asa_dos_trapezoid(&dos_m1);
        let n_full_c0 = KkrDosCalculator::integrate_asa_dos_trapezoid(&dos_c0);

        println!(
            "matched_jukkr_fcc_al: pot_sha256={pot_sha256}, r_ws={r_ws:.12}, ibz_kpts={}, out_dir={}",
            k24.len(),
            out_dir.display()
        );
        println!("  C0 (lmax=3, 24^3): N_full={n_full_c0:.6} e- (elapsed={t_c0:.2}s)");
        println!(
            "  M2 (lmax=3, 24^3): N_occ={n_occ_m2:.6} e-, N_full={n_full_m2:.6} e- (cum_elapsed={t_m2:.2}s)"
        );
        println!(
            "  M1 (lmax=2, 24^3): N_occ={n_occ_m1:.6} e-, N_full={n_full_m1:.6} e- (total_elapsed={t_all:.2}s)"
        );
    }
}
