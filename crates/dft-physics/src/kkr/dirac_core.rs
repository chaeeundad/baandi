//! Relativistic radial Dirac and non-relativistic radial Schrödinger bound-state core solver
//! in Hartree atomic units (Week-2 Workstream W2-2, Issue #221).
//!
//! Independently derived from published relativistic atomic structure theory
//! (M. E. Rose, *Relativistic Electron Theory*; P. Strange, *Relativistic Quantum Mechanics*;
//! I. P. Grant, *Relativistic Quantum Theory of Atoms and Molecules*).
//!
//! ## Physics Conventions (Hartree Atomic Units)
//!
//! - Lengths in Bohr, energies in Hartree (`hbar = m_e = e = 1`), densities in `Bohr^-3`.
//! - Speed of light `C_LIGHT_AU = 137.035999084` (CODATA 2018 exact `1 / alpha`),
//!   configurable via [`DiracCoreSolverConfig`] to test the `c -> infinity` limit.
//! - Spin-orbit quantum number `kappa`:
//!   - `kappa = -(l + 1) < 0` for `j = l + 1/2` (`1s1/2`: `kappa = -1`, `2p3/2`: `kappa = -2`, ...),
//!   - `kappa = +l > 0` for `j = l - 1/2` (`2p1/2`: `kappa = +1`, `3d3/2`: `kappa = +2`, ...).
//!   - Shell degeneracy `2 j + 1 = 2 |kappa|`.
//!   - Dirac radial quantum number `n_r = n - |kappa| >= 0` (with `l < n`).
//!   - Interior node count of the large component `G(r)`: `n - l - 1`
//!     (equals `n_r` for `kappa < 0` and `n_r - 1` for `kappa > 0`).
//! - Coupled first-order radial Dirac equations for `G(r) = r g(r)` and `F(r) = r f(r)`
//!   with binding energy `epsilon` excluding the rest mass `c^2` (`W = epsilon + c^2`):
//!   ```text
//!   dG/dr + (kappa / r) G = (2 c + (epsilon - V(r)) / c) F
//!   dF/dr - (kappa / r) F = -((epsilon - V(r)) / c) G
//!   ```
//! - Introducing the scaled small component `Q(r) = c F(r)` and relativistic parameter
//!   `alpha_c = 1 / c^2` (`alpha_c = 0` in [`CoreRelativityMode::NonRelativistic`]) removes
//!   all `1 / c` divisions and yields a single smooth system valid uniformly up to `c = infinity`:
//!   ```text
//!   dG/dr + (kappa / r) G = (2 + alpha_c * (epsilon - V(r))) Q
//!   dQ/dr - (kappa / r) Q = -(epsilon - V(r)) G
//!   ```
//! - Origin Frobenius exponent `gamma = sqrt(kappa^2 - alpha_c * Z^2)` (requiring `Z / c < |kappa|`).
//! - Normalization: `int_0^{r_max} (G(r)^2 + F(r)^2) dr = 1`.
//! - Spherical core density:
//!   `n_core(r) = (1 / (4 pi r^2)) * sum_s (2 |kappa_s|) * (G_s(r)^2 + F_s(r)^2)`,
//!   integrating `int_0^{r_max} 4 pi r^2 n_core(r) dr = sum_s 2 |kappa_s| = N_core`.

use std::collections::HashSet;
use std::f64::consts::PI;

use crate::kkr::conventions::KkrError;

/// Speed of light in Hartree atomic units (`1 / alpha`, CODATA 2018).
pub const C_LIGHT_AU: f64 = 137.035999084;

/// Default relative/absolute eigenvalue convergence tolerance in Hartree.
pub const DEFAULT_CORE_ENERGY_TOL_HA: f64 = 1e-12;

/// Default maximum shooting/matching iterations per core state.
pub const DEFAULT_CORE_MAX_ITERATIONS: usize = 200;

/// Minimum number of radial mesh points accepted by the core solver.
pub const MIN_CORE_RADIAL_POINTS: usize = 8;

/// WKB tail exponent cutoff (`exp(-45) ~ 2.9e-20`) beyond which the decaying tail is
/// negligible in `f64` and inward integration starts cleanly without overflow.
const WKB_TAIL_EXPONENT_CUTOFF: f64 = 45.0;

/// Maximum local RK4 phase/growth step per substep in `x = ln r`.
const MAX_RK4_LOCAL_STEP: f64 = 0.012;

/// Cap on per-panel RK4 substeps to keep pathological grids bounded.
const MAX_PANEL_SUBSTEPS: usize = 64;

/// Relativity treatment for bound core states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreRelativityMode {
    /// Non-relativistic radial Schrödinger bound-state equations (`alpha_c = 0`, `F(r) = 0`).
    NonRelativistic,
    /// Fully relativistic coupled 4-component radial Dirac equations (`alpha_c = 1 / c^2`).
    FullyRelativistic,
}

/// Configuration for the radial Dirac / Schrödinger core bound-state solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiracCoreSolverConfig {
    /// Relativity mode (`NonRelativistic` or `FullyRelativistic`).
    pub mode: CoreRelativityMode,
    /// Speed of light in Hartree atomic units (defaults to [`C_LIGHT_AU`]; configurable
    /// to test the `c -> infinity` limit).
    pub speed_of_light_au: f64,
    /// Convergence tolerance on the first-order perturbation energy residual `|delta E|`
    /// relative to `1 + |E|` (Hartree).
    pub energy_tol_ha: f64,
    /// Maximum number of shooting-matching refinement iterations.
    pub max_iterations: usize,
}

impl DiracCoreSolverConfig {
    /// Standard fully relativistic configuration using CODATA 2018 `C_LIGHT_AU`.
    #[inline]
    pub const fn fully_relativistic() -> Self {
        Self {
            mode: CoreRelativityMode::FullyRelativistic,
            speed_of_light_au: C_LIGHT_AU,
            energy_tol_ha: DEFAULT_CORE_ENERGY_TOL_HA,
            max_iterations: DEFAULT_CORE_MAX_ITERATIONS,
        }
    }

    /// Fully relativistic configuration with an explicit speed of light `c` (a.u.).
    #[inline]
    pub const fn fully_relativistic_with_c(speed_of_light_au: f64) -> Self {
        Self {
            mode: CoreRelativityMode::FullyRelativistic,
            speed_of_light_au,
            energy_tol_ha: DEFAULT_CORE_ENERGY_TOL_HA,
            max_iterations: DEFAULT_CORE_MAX_ITERATIONS,
        }
    }

    /// Exact non-relativistic Schrödinger bound-state configuration (`1 / c^2 = 0`).
    #[inline]
    pub const fn non_relativistic() -> Self {
        Self {
            mode: CoreRelativityMode::NonRelativistic,
            speed_of_light_au: C_LIGHT_AU,
            energy_tol_ha: DEFAULT_CORE_ENERGY_TOL_HA,
            max_iterations: DEFAULT_CORE_MAX_ITERATIONS,
        }
    }

    /// Validate all numerical parameters, failing closed on invalid or non-finite values.
    pub fn validate(&self) -> Result<(), KkrError> {
        if !self.speed_of_light_au.is_finite() || self.speed_of_light_au <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "speed_of_light_au must be finite and > 0, got {}",
                self.speed_of_light_au
            )));
        }
        if !self.energy_tol_ha.is_finite() || self.energy_tol_ha <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "energy_tol_ha must be finite and > 0, got {}",
                self.energy_tol_ha
            )));
        }
        if self.max_iterations == 0 {
            return Err(KkrError::InvalidInput("max_iterations must be >= 1".into()));
        }
        Ok(())
    }

    /// Effective relativistic parameter `alpha_c = 1 / c^2` (`0.0` in non-relativistic mode).
    #[inline]
    fn alpha_c(&self) -> f64 {
        match self.mode {
            CoreRelativityMode::NonRelativistic => 0.0,
            CoreRelativityMode::FullyRelativistic => {
                1.0 / (self.speed_of_light_au * self.speed_of_light_au)
            }
        }
    }
}

/// Quantum-number specification `(n, kappa)` for a relativistic core subshell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DiracCoreStateSpec {
    /// Principal quantum number `n >= 1`.
    pub n: usize,
    /// Relativistic spin-orbit quantum number `kappa != 0`
    /// (`kappa = -(l + 1)` for `j = l + 1/2`; `kappa = +l` for `j = l - 1/2`).
    pub kappa: isize,
}

impl DiracCoreStateSpec {
    /// Construct and validate a core subshell specification `(n, kappa)`.
    pub fn new(n: usize, kappa: isize) -> Result<Self, KkrError> {
        let spec = Self { n, kappa };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate `n >= 1`, `kappa != 0`, `l < n`, and `n_r = n - |kappa| >= 0`.
    pub fn validate(&self) -> Result<(), KkrError> {
        if self.n == 0 {
            return Err(KkrError::InvalidInput(
                "principal quantum number n must be >= 1".into(),
            ));
        }
        if self.kappa == 0 {
            return Err(KkrError::InvalidInput(
                "Dirac quantum number kappa must be non-zero".into(),
            ));
        }
        let abs_k = self.kappa.unsigned_abs();
        let l = self.l();
        if l >= self.n {
            return Err(KkrError::InvalidInput(format!(
                "invalid Dirac state (n={}, kappa={}): orbital angular momentum l={l} must satisfy l < n",
                self.n, self.kappa
            )));
        }
        if abs_k > self.n {
            return Err(KkrError::InvalidInput(format!(
                "invalid Dirac state (n={}, kappa={}): |kappa|={abs_k} exceeds n={}",
                self.n, self.kappa, self.n
            )));
        }
        Ok(())
    }

    /// Orbital angular momentum `l` of the large component `G(r)`.
    #[inline]
    pub const fn l(&self) -> usize {
        if self.kappa < 0 {
            self.kappa.unsigned_abs() - 1
        } else {
            self.kappa as usize
        }
    }

    /// Twice the total angular momentum `2 j = 2 |kappa| - 1`.
    #[inline]
    pub const fn j_twice(&self) -> usize {
        2 * self.kappa.unsigned_abs() - 1
    }

    /// Subshell electron degeneracy `2 j + 1 = 2 |kappa|`.
    #[inline]
    pub const fn degeneracy(&self) -> usize {
        2 * self.kappa.unsigned_abs()
    }

    /// Dirac radial quantum number `n_r = n - |kappa| >= 0` appearing in the
    /// hydrogenic eigenvalue formula `E_{n,kappa} = c^2 ([1 + (Z/(c*(n_r + gamma)))^2]^{-1/2} - 1)`.
    #[inline]
    pub const fn radial_quantum_number(&self) -> usize {
        self.n - self.kappa.unsigned_abs()
    }

    /// Exact number of interior radial nodes of the large component `G(r)`: `n - l - 1`.
    #[inline]
    pub const fn large_component_nodes(&self) -> usize {
        self.n - self.l() - 1
    }

    /// Exact number of interior radial nodes of the small component `F(r)`: `n - |kappa|`.
    #[inline]
    pub const fn small_component_nodes(&self) -> usize {
        self.radial_quantum_number()
    }

    /// Human-readable spectroscopic subshell label (e.g. `"1s1/2"`, `"2p1/2"`, `"2p3/2"`).
    pub fn label(&self) -> String {
        let l_char = match self.l() {
            0 => "s",
            1 => "p",
            2 => "d",
            3 => "f",
            4 => "g",
            5 => "h",
            _ => "?",
        };
        format!("{}{l_char}{}/2", self.n, self.j_twice())
    }
}

/// Converged bound-state solution for a single relativistic or non-relativistic core subshell.
#[derive(Clone, Debug, PartialEq)]
pub struct DiracCoreStateSolution {
    /// Subshell quantum numbers `(n, kappa)`.
    pub spec: DiracCoreStateSpec,
    /// Relativity mode used for this solve.
    pub mode: CoreRelativityMode,
    /// Bound-state eigenvalue `epsilon` in Hartree (excluding rest mass `c^2`).
    pub epsilon_ha: f64,
    /// Origin Frobenius exponent `gamma = sqrt(kappa^2 - (Z/c)^2)` (`|kappa|` in NR mode).
    pub gamma: f64,
    /// Dirac radial quantum number `n_r = n - |kappa|`.
    pub n_r: usize,
    /// Verified interior radial node count of the large component `G(r)` (`== n - l - 1`).
    pub g_nodes: usize,
    /// Grid index of the outward/inward matching point.
    pub match_index: usize,
    /// Radius `r_match` (Bohr) of the matching point.
    pub match_radius_bohr: f64,
    /// Final logarithmic/ratio matching mismatch `|Q_out/G_out - Q_in/G_in|` (or `|c(F/G)|`).
    pub match_residual: f64,
    /// Final first-order perturbation energy residual `|delta E|` in Hartree.
    pub energy_residual_ha: f64,
    /// Number of shooting-matching refinement iterations executed.
    pub iterations: usize,
    /// Verified radial norm integral `int_0^{r_max} (G(r)^2 + F(r)^2) dr` (`== 1.0`).
    pub norm_integral: f64,
    /// Normalized large radial component `G(r) = r g(r)` on `r_bohr` (`Bohr^(-1/2)`).
    pub g_r: Vec<f64>,
    /// Normalized small radial component `F(r) = r f(r)` on `r_bohr` (`Bohr^(-1/2)`;
    /// identically `0.0` in [`CoreRelativityMode::NonRelativistic`]).
    pub f_r: Vec<f64>,
}

/// Combined solution for a set of filled core subshells and their summed spherical density.
#[derive(Clone, Debug, PartialEq)]
pub struct DiracCoreShellsSolution {
    /// Relativity mode used for all core subshells.
    pub mode: CoreRelativityMode,
    /// Individual solved core subshells in the order requested.
    pub states: Vec<DiracCoreStateSolution>,
    /// Summed spherical core electron density `n_core(r)` (`Bohr^-3`):
    /// `n_core(r) = (1 / (4 pi r^2)) * sum_s (2 |kappa_s|) * (G_s(r)^2 + F_s(r)^2)`.
    pub n_core_bohr3: Vec<f64>,
    /// Exact total core electron count `N_core = sum_s (2 |kappa_s|)`.
    pub total_core_electrons: f64,
    /// Numerically integrated sphere charge `int_0^{r_max} 4 pi r^2 n_core(r) dr`.
    pub integrated_core_electrons: f64,
    /// Degeneracy-weighted sum of core eigenvalues `sum_s (2 |kappa_s|) * epsilon_s` (Ha).
    pub eigenvalue_sum_ha: f64,
}

/// Exact analytic Dirac hydrogenic bound-state energy `E_{n,kappa}` in Hartree
/// (excluding rest mass `c^2`) for nuclear charge `Z > 0`:
///
/// ```text
/// E_{n,kappa} = c^2 * ( [1 + (Z / (c * (n_r + gamma)))^2]^{-1/2} - 1 ),
/// gamma       = sqrt(kappa^2 - (Z / c)^2),
/// n_r         = n - |kappa|.
/// ```
///
/// Evaluated in the cancellation-free rationalized form
/// `-Z^2 / [ (n_r + gamma)^2 * sqrt(1 + u) * (1 + sqrt(1 + u)) ]` where
/// `u = (Z / (c * (n_r + gamma)))^2`, preserving full `f64` accuracy even for huge `c`.
pub fn analytic_dirac_hydrogenic_energy_ha(
    z_atom: f64,
    spec: DiracCoreStateSpec,
    speed_of_light_au: f64,
) -> Result<f64, KkrError> {
    spec.validate()?;
    if !z_atom.is_finite() || z_atom <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "analytic Dirac hydrogenic energy requires finite Z > 0, got {z_atom}"
        )));
    }
    if !speed_of_light_au.is_finite() || speed_of_light_au <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "speed_of_light_au must be finite and > 0, got {speed_of_light_au}"
        )));
    }
    let abs_k = spec.kappa.unsigned_abs() as f64;
    let z_over_c = z_atom / speed_of_light_au;
    if z_over_c >= abs_k {
        return Err(KkrError::InvalidInput(format!(
            "supercritical nuclear charge Z/c = {z_over_c:.6} >= |kappa| = {abs_k}"
        )));
    }
    let gamma = (abs_k * abs_k - z_over_c * z_over_c).sqrt();
    let n_eff = spec.radial_quantum_number() as f64 + gamma;
    let u = (z_over_c / n_eff).powi(2);
    let root = (1.0 + u).sqrt();
    let energy = -(z_atom * z_atom) / (n_eff * n_eff * root * (1.0 + root));
    if !energy.is_finite() {
        return Err(KkrError::NonFinite(
            "analytic Dirac hydrogenic energy overflowed".into(),
        ));
    }
    Ok(energy)
}

/// Exact non-relativistic hydrogenic energy `-Z^2 / (2 n^2)` in Hartree.
pub fn analytic_nonrel_hydrogenic_energy_ha(z_atom: f64, n: usize) -> Result<f64, KkrError> {
    if !z_atom.is_finite() || z_atom <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "analytic non-relativistic hydrogenic energy requires finite Z > 0, got {z_atom}"
        )));
    }
    if n == 0 {
        return Err(KkrError::InvalidInput(
            "principal quantum number n must be >= 1".into(),
        ));
    }
    let nf = n as f64;
    Ok(-0.5 * z_atom * z_atom / (nf * nf))
}

/// Construct a strictly increasing logarithmic radial mesh `r_i = r_min * (r_max / r_min)^{i/(n-1)}`.
pub fn build_logarithmic_radial_grid(
    r_min_bohr: f64,
    r_max_bohr: f64,
    n_points: usize,
) -> Result<Vec<f64>, KkrError> {
    if !r_min_bohr.is_finite() || !r_max_bohr.is_finite() || r_min_bohr <= 0.0 {
        return Err(KkrError::InvalidInput(format!(
            "logarithmic radial grid requires finite 0 < r_min < r_max, got ({r_min_bohr}, {r_max_bohr})"
        )));
    }
    if r_max_bohr <= r_min_bohr {
        return Err(KkrError::InvalidInput(format!(
            "r_max_bohr ({r_max_bohr}) must exceed r_min_bohr ({r_min_bohr})"
        )));
    }
    if n_points < MIN_CORE_RADIAL_POINTS {
        return Err(KkrError::InvalidInput(format!(
            "radial grid requires at least {MIN_CORE_RADIAL_POINTS} points, got {n_points}"
        )));
    }
    let x_min = r_min_bohr.ln();
    let x_max = r_max_bohr.ln();
    let dx = (x_max - x_min) / (n_points - 1) as f64;
    let mut r = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let val = if i + 1 == n_points {
            r_max_bohr
        } else {
            (x_min + i as f64 * dx).exp()
        };
        r.push(val);
    }
    Ok(r)
}

/// Integrate `int_0^{r_max} y(r) dr` on a strictly positive increasing radial mesh `r_bohr`
/// using 4th-order cubic Hermite quadrature in `x = ln r` (`y(r) dr = r y(r) dx`) plus an
/// analytic power-law origin tail `r_0 * y(r_0) / (origin_power + 1)` on `[0, r_0]`.
pub fn integrate_radial_dr(
    r_bohr: &[f64],
    y_r: &[f64],
    origin_power: f64,
) -> Result<f64, KkrError> {
    if r_bohr.len() != y_r.len() {
        return Err(KkrError::DimensionMismatch {
            expected: r_bohr.len(),
            got: y_r.len(),
        });
    }
    if r_bohr.len() < 4 {
        return Err(KkrError::InvalidInput(
            "radial quadrature requires at least 4 grid points".into(),
        ));
    }
    if !origin_power.is_finite() || origin_power <= -1.0 {
        return Err(KkrError::InvalidInput(format!(
            "origin_power must be finite and > -1, got {origin_power}"
        )));
    }
    let mut x = Vec::with_capacity(r_bohr.len());
    let mut g = Vec::with_capacity(r_bohr.len());
    for i in 0..r_bohr.len() {
        let r = r_bohr[i];
        let y = y_r[i];
        if !r.is_finite() || !y.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "non-finite radial quadrature input at index {i}"
            )));
        }
        if r <= 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "radial quadrature requires r_bohr > 0, got {} at index {i}",
                r
            )));
        }
        if i > 0 && r <= r_bohr[i - 1] {
            return Err(KkrError::InvalidInput(format!(
                "r_bohr must be strictly increasing at index {i}"
            )));
        }
        x.push(r.ln());
        g.push(r * y);
    }
    let dg_dx = cubic_lagrange_derivatives(&x, &g);
    let mut sum = r_bohr[0] * y_r[0] / (origin_power + 1.0);
    for i in 0..(r_bohr.len() - 1) {
        let h = x[i + 1] - x[i];
        sum += 0.5 * h * (g[i] + g[i + 1]) + (h * h / 12.0) * (dg_dx[i] - dg_dx[i + 1]);
    }
    if !sum.is_finite() {
        return Err(KkrError::NonFinite(
            "radial quadrature produced non-finite integral".into(),
        ));
    }
    Ok(sum)
}

/// Integrate `int_0^{r_max} 4 pi r^2 n(r) dr` for a spherical radial density `n_r_bohr3`.
pub fn integrate_spherical_density_charge(
    r_bohr: &[f64],
    n_r_bohr3: &[f64],
    origin_power: f64,
) -> Result<f64, KkrError> {
    if r_bohr.len() != n_r_bohr3.len() {
        return Err(KkrError::DimensionMismatch {
            expected: r_bohr.len(),
            got: n_r_bohr3.len(),
        });
    }
    let y: Vec<f64> = r_bohr
        .iter()
        .zip(n_r_bohr3.iter())
        .map(|(&r, &n)| 4.0 * PI * r * r * n)
        .collect();
    integrate_radial_dr(r_bohr, &y, origin_power)
}

/// Solve a single radial Dirac (or non-relativistic Schrödinger) bound core state `(n, kappa)`
/// in the spherical potential `v_ha` on the strictly positive increasing radial grid `r_bohr`.
///
/// Fails closed on:
/// - invalid `(n, kappa)` or invalid [`DiracCoreSolverConfig`],
/// - supercritical nuclear charge `Z / c >= |kappa|` in [`CoreRelativityMode::FullyRelativistic`],
/// - non-finite, non-positive, or non-increasing radial mesh or non-finite potential,
/// - unbracketed state (e.g. repulsive/too-shallow potential or insufficient `r_max`),
/// - failure to converge within `config.max_iterations`.
pub fn solve_dirac_core_state(
    r_bohr: &[f64],
    v_ha: &[f64],
    z_atom: f64,
    spec: DiracCoreStateSpec,
    config: DiracCoreSolverConfig,
) -> Result<DiracCoreStateSolution, KkrError> {
    spec.validate()?;
    config.validate()?;
    let grid = ValidatedRadialPotential::new(r_bohr, v_ha, z_atom)?;
    solve_single_state_prepared(&grid, spec, config)
}

/// Solve a set of filled core subshells `specs` in the spherical potential `v_ha` and sum
/// their spherical core density `n_core(r) = (1/(4 pi r^2)) sum (2 |kappa|) (G^2 + F^2)`.
///
/// Rejects duplicate `(n, kappa)` entries and fails closed if any subshell fails validation,
/// bracketing, or convergence.
pub fn solve_dirac_core_shells(
    r_bohr: &[f64],
    v_ha: &[f64],
    z_atom: f64,
    specs: &[DiracCoreStateSpec],
    config: DiracCoreSolverConfig,
) -> Result<DiracCoreShellsSolution, KkrError> {
    config.validate()?;
    let grid = ValidatedRadialPotential::new(r_bohr, v_ha, z_atom)?;

    let mut seen = HashSet::with_capacity(specs.len());
    for &spec in specs {
        spec.validate()?;
        if !seen.insert(spec) {
            return Err(KkrError::InvalidInput(format!(
                "duplicate core subshell specification (n={}, kappa={})",
                spec.n, spec.kappa
            )));
        }
    }

    let n_pts = r_bohr.len();
    let mut states = Vec::with_capacity(specs.len());
    let mut n_core_bohr3 = vec![0.0_f64; n_pts];
    let mut total_core_electrons = 0.0_f64;
    let mut eigenvalue_sum_ha = 0.0_f64;
    let mut min_gamma = f64::INFINITY;

    for &spec in specs {
        let sol = solve_single_state_prepared(&grid, spec, config)?;
        let deg = spec.degeneracy() as f64;
        total_core_electrons += deg;
        eigenvalue_sum_ha += deg * sol.epsilon_ha;
        min_gamma = min_gamma.min(sol.gamma);
        for i in 0..n_pts {
            let r = r_bohr[i];
            let prob = sol.g_r[i] * sol.g_r[i] + sol.f_r[i] * sol.f_r[i];
            n_core_bohr3[i] += deg * prob / (4.0 * PI * r * r);
        }
        states.push(sol);
    }

    let integrated_core_electrons = if states.is_empty() {
        0.0
    } else {
        integrate_spherical_density_charge(r_bohr, &n_core_bohr3, 2.0 * min_gamma)?
    };

    if !integrated_core_electrons.is_finite() || !eigenvalue_sum_ha.is_finite() {
        return Err(KkrError::NonFinite(
            "core shell summation produced non-finite quantity".into(),
        ));
    }

    Ok(DiracCoreShellsSolution {
        mode: config.mode,
        states,
        n_core_bohr3,
        total_core_electrons,
        integrated_core_electrons,
        eigenvalue_sum_ha,
    })
}

/// Pre-validated radial mesh and `W(x) = r V(r)` cubic-Hermite representation in `x = ln r`.
struct ValidatedRadialPotential<'a> {
    r: &'a [f64],
    v: &'a [f64],
    x: Vec<f64>,
    s_scr: Vec<f64>,
    ds_dx: Vec<f64>,
    z_atom: f64,
    v0_scr: f64,
    v1_scr: f64,
    v_min: f64,
    v_max: f64,
    dv_min: f64,
}

impl<'a> ValidatedRadialPotential<'a> {
    fn new(r_bohr: &'a [f64], v_ha: &'a [f64], z_atom: f64) -> Result<Self, KkrError> {
        if r_bohr.len() != v_ha.len() {
            return Err(KkrError::DimensionMismatch {
                expected: r_bohr.len(),
                got: v_ha.len(),
            });
        }
        if r_bohr.len() < MIN_CORE_RADIAL_POINTS {
            return Err(KkrError::InvalidInput(format!(
                "radial grid requires at least {MIN_CORE_RADIAL_POINTS} points, got {}",
                r_bohr.len()
            )));
        }
        if !z_atom.is_finite() || z_atom < 0.0 {
            return Err(KkrError::InvalidInput(format!(
                "z_atom must be finite and >= 0, got {z_atom}"
            )));
        }

        let n = r_bohr.len();
        let mut x = Vec::with_capacity(n);
        let mut s_scr = Vec::with_capacity(n);
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut dv_min = f64::INFINITY;

        for i in 0..n {
            let r = r_bohr[i];
            let v = v_ha[i];
            if !r.is_finite() || !v.is_finite() {
                return Err(KkrError::NonFinite(format!(
                    "non-finite radial mesh or potential at index {i}"
                )));
            }
            if r <= 0.0 {
                return Err(KkrError::InvalidInput(format!(
                    "dirac core solver requires strictly positive r_bohr, got {r} at index {i}"
                )));
            }
            if i > 0 && r <= r_bohr[i - 1] {
                return Err(KkrError::InvalidInput(format!(
                    "r_bohr must be strictly increasing at index {i}: {} <= {}",
                    r,
                    r_bohr[i - 1]
                )));
            }
            let s_val = v + z_atom / r;
            if !s_val.is_finite() {
                return Err(KkrError::NonFinite(format!(
                    "non-finite V(r) + Z / r at index {i}"
                )));
            }
            x.push(r.ln());
            s_scr.push(s_val);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
            dv_min = dv_min.min(s_val);
        }

        let ds_dx = cubic_lagrange_derivatives(&x, &s_scr);

        // Smooth screening expansion V(r) + Z / r = v0_scr + v1_scr * r + O(r^2) near r = 0.
        let s0 = s_scr[0];
        let s1 = s_scr[1];
        let v1_scr = (s1 - s0) / (r_bohr[1] - r_bohr[0]);
        let v0_scr = s0 - v1_scr * r_bohr[0];

        Ok(Self {
            r: r_bohr,
            v: v_ha,
            x,
            s_scr,
            ds_dx,
            z_atom,
            v0_scr,
            v1_scr,
            v_min,
            v_max,
            dv_min,
        })
    }

    /// Evaluate `W(r) = r V(r) = -Z + r * S(x)` on panel `[i, i + 1]` at normalized
    /// coordinate `t in [0, 1]` and radius `r_eval = exp(x_i + t * dx)`.
    ///
    /// Splining the smooth screening potential `S(x) = V(r) + Z / r` instead of `r V(r)`
    /// reproduces any constant gauge shift `V(r) -> V(r) + C` exactly (cubic Hermite
    /// reproduces constants to machine precision) while keeping pure Coulomb `V = -Z / r`
    /// (`S(x) == 0`) exact.
    #[inline]
    fn eval_w_panel(&self, i: usize, t: f64, r_eval: f64) -> f64 {
        let h = self.x[i + 1] - self.x[i];
        let omt = 1.0 - t;
        let h00 = (1.0 + 2.0 * t) * omt * omt;
        let h10 = t * omt * omt;
        let h01 = t * t * (3.0 - 2.0 * t);
        let h11 = t * t * (t - 1.0);
        let s_interp = h00 * self.s_scr[i]
            + h * h10 * self.ds_dx[i]
            + h01 * self.s_scr[i + 1]
            + h * h11 * self.ds_dx[i + 1];
        -self.z_atom + r_eval * s_interp
    }
}

struct ShootOutcome {
    nodes: usize,
    match_index: usize,
    i_inf: usize,
    delta_ratio: f64,
    delta_e: f64,
    too_low: bool,
    norm_q_scaled: f64,
    g_raw: Vec<f64>,
    q_raw: Vec<f64>,
}

fn solve_single_state_prepared(
    grid: &ValidatedRadialPotential<'_>,
    spec: DiracCoreStateSpec,
    config: DiracCoreSolverConfig,
) -> Result<DiracCoreStateSolution, KkrError> {
    let alpha_c = config.alpha_c();
    let abs_k = spec.kappa.unsigned_abs() as f64;
    let z = grid.z_atom;

    let gamma = match config.mode {
        CoreRelativityMode::NonRelativistic => abs_k,
        CoreRelativityMode::FullyRelativistic => {
            let z_over_c = z / config.speed_of_light_au;
            if z_over_c >= abs_k {
                return Err(KkrError::InvalidInput(format!(
                    "supercritical nuclear charge Z/c = {z_over_c:.6} >= |kappa| = {abs_k} for {}",
                    spec.label()
                )));
            }
            (abs_k * abs_k - z_over_c * z_over_c).sqrt()
        }
    };

    let target_nodes = spec.large_component_nodes();
    let v_outer = *grid.v.last().expect("validated non-empty");
    let e_ceil = v_outer - 1e-12 * (1.0 + v_outer.abs());

    // Lower energy floor: stay strictly inside the Dirac positive-energy continuum
    // 2 + alpha_c * (E - V(r)) > 0 everywhere on the grid.
    let e_dirac_floor = match config.mode {
        CoreRelativityMode::NonRelativistic => f64::NEG_INFINITY,
        CoreRelativityMode::FullyRelativistic => {
            grid.v_max - 1.95 * config.speed_of_light_au * config.speed_of_light_au
        }
    };

    if e_ceil <= e_dirac_floor {
        return Err(KkrError::InvalidInput(format!(
            "empty bound-state energy window for {} (e_ceil={e_ceil:.6e}, floor={e_dirac_floor:.6e})",
            spec.label()
        )));
    }

    // Check upper bracket edge: if still below the target eigenvalue at e_ceil, state is unbound.
    let hi_check = shoot_trial(grid, spec, gamma, alpha_c, e_ceil, target_nodes)?;
    if hi_check.too_low {
        return Err(KkrError::InvalidInput(format!(
            "state {} is not bound below V(r_max)={v_outer:.6e} Ha (nodes={} < target={target_nodes} or phase insufficient)",
            spec.label(),
            hi_check.nodes
        )));
    }

    // Construct initial physics-based lower bracket candidate and step down if necessary.
    let e_hyd_guess = if z > 0.0 {
        match config.mode {
            CoreRelativityMode::NonRelativistic => analytic_nonrel_hydrogenic_energy_ha(z, spec.n)?,
            CoreRelativityMode::FullyRelativistic => {
                analytic_dirac_hydrogenic_energy_ha(z, spec, config.speed_of_light_au)?
            }
        }
    } else {
        grid.v_min
    };

    let mut e_lo = if z > 0.0 {
        (1.25 * e_hyd_guess + grid.dv_min - 0.5).min(e_ceil - 1e-3)
    } else {
        grid.v_min + 1e-9 * (v_outer - grid.v_min).max(1.0)
    };
    if e_lo <= e_dirac_floor {
        e_lo = 0.5 * (e_dirac_floor + e_ceil);
    }

    let mut lo_found = false;
    for _ in 0..48 {
        if e_lo <= e_dirac_floor {
            e_lo = e_dirac_floor + 1e-6 * (e_ceil - e_dirac_floor);
            let check = shoot_trial(grid, spec, gamma, alpha_c, e_lo, target_nodes)?;
            lo_found = check.too_low;
            break;
        }
        let check = shoot_trial(grid, spec, gamma, alpha_c, e_lo, target_nodes)?;
        if check.too_low {
            lo_found = true;
            break;
        }
        let span = (e_ceil - e_lo).max(1.0);
        e_lo = (e_lo - span).max(e_dirac_floor + 1e-6 * (e_ceil - e_dirac_floor));
    }
    if !lo_found {
        return Err(KkrError::InvalidInput(format!(
            "failed to bracket lower bound for state {} above relativistic floor",
            spec.label()
        )));
    }

    let mut e_hi = e_ceil;
    // Start at the analytic guess if it falls cleanly inside the certified bracket.
    let e_start_guess = e_hyd_guess + grid.v0_scr;
    let mut e_trial = if e_start_guess > e_lo && e_start_guess < e_hi {
        e_start_guess
    } else {
        0.5 * (e_lo + e_hi)
    };

    let mut prev_bracket_width = e_hi - e_lo;
    let mut slow_newton_steps = 0_usize;
    let mut converged_outcome: Option<(f64, usize, ShootOutcome)> = None;

    for iter in 1..=config.max_iterations {
        let out = shoot_trial(grid, spec, gamma, alpha_c, e_trial, target_nodes)?;

        if out.too_low {
            e_lo = e_trial;
        } else {
            e_hi = e_trial;
        }

        let scale_e = 1.0 + e_trial.abs();
        let bracket_width = e_hi - e_lo;
        let energy_ok = out.nodes == target_nodes
            && out.delta_e.is_finite()
            && out.delta_e.abs() <= config.energy_tol_ha * scale_e;
        let bracket_ok = out.nodes == target_nodes && bracket_width <= 1e-14 * scale_e;

        if energy_ok || bracket_ok {
            converged_outcome = Some((e_trial, iter, out));
            break;
        }

        // Safeguarded perturbation-Newton update with automatic bisection fallback.
        let use_newton = out.nodes == target_nodes && out.delta_e.is_finite();
        let mut next_e = 0.5 * (e_lo + e_hi);
        if use_newton {
            let cand = e_trial + out.delta_e;
            if cand > e_lo && cand < e_hi {
                if bracket_width > 0.5 * prev_bracket_width {
                    slow_newton_steps += 1;
                } else {
                    slow_newton_steps = 0;
                }
                if slow_newton_steps < 3 {
                    next_e = cand;
                } else {
                    slow_newton_steps = 0;
                }
            }
        }
        prev_bracket_width = bracket_width;
        e_trial = next_e;
    }

    let Some((epsilon_ha, iterations, out)) = converged_outcome else {
        return Err(KkrError::InvalidInput(format!(
            "state {} did not converge within {} iterations (bracket=[{e_lo:.12e}, {e_hi:.12e}])",
            spec.label(),
            config.max_iterations
        )));
    };

    if out.nodes != target_nodes {
        return Err(KkrError::InvalidInput(format!(
            "converged state {} node count mismatch: got {}, expected {target_nodes}",
            spec.label(),
            out.nodes
        )));
    }

    let n_pts = grid.r.len();
    let inv_c = match config.mode {
        CoreRelativityMode::NonRelativistic => 0.0,
        CoreRelativityMode::FullyRelativistic => 1.0 / config.speed_of_light_au,
    };

    if !out.norm_q_scaled.is_finite() || out.norm_q_scaled <= 0.0 {
        return Err(KkrError::NonFinite(format!(
            "invalid radial norm {} for state {}",
            out.norm_q_scaled,
            spec.label()
        )));
    }

    // Canonical positive sign near the origin (G[0] >= 0).
    let sign = if out.g_raw[0] < 0.0 { -1.0 } else { 1.0 };
    let inv_norm = sign / out.norm_q_scaled.sqrt();

    let mut g_r = Vec::with_capacity(n_pts);
    let mut f_r = Vec::with_capacity(n_pts);
    let mut prob_r = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let g_val = if i <= out.i_inf {
            out.g_raw[i] * inv_norm
        } else {
            0.0
        };
        let f_val = if i <= out.i_inf {
            out.q_raw[i] * inv_c * inv_norm
        } else {
            0.0
        };
        if !g_val.is_finite() || !f_val.is_finite() {
            return Err(KkrError::NonFinite(format!(
                "non-finite normalized wavefunction at index {i} for {}",
                spec.label()
            )));
        }
        g_r.push(g_val);
        f_r.push(f_val);
        prob_r.push(g_val * g_val + f_val * f_val);
    }

    let norm_integral = integrate_radial_dr(grid.r, &prob_r, 2.0 * gamma)?;
    let g_nodes = count_interior_nodes(&g_r, out.i_inf);
    if g_nodes != target_nodes {
        return Err(KkrError::InvalidInput(format!(
            "final normalized state {} has {g_nodes} G-nodes, expected {target_nodes}",
            spec.label()
        )));
    }

    Ok(DiracCoreStateSolution {
        spec,
        mode: config.mode,
        epsilon_ha,
        gamma,
        n_r: spec.radial_quantum_number(),
        g_nodes,
        match_index: out.match_index,
        match_radius_bohr: grid.r[out.match_index],
        match_residual: out.delta_ratio.abs(),
        energy_residual_ha: out.delta_e.abs(),
        iterations,
        norm_integral,
        g_r,
        f_r,
    })
}

/// Evaluate outward + inward shooting and exact Wronskian matching at a trial energy `e_ha`.
fn shoot_trial(
    grid: &ValidatedRadialPotential<'_>,
    spec: DiracCoreStateSpec,
    gamma: f64,
    alpha_c: f64,
    e_ha: f64,
    target_nodes: usize,
) -> Result<ShootOutcome, KkrError> {
    let n = grid.r.len();
    let kappa = spec.kappa as f64;

    // Outermost classical turning point where V(r_i) <= E.
    // For r > r_match, V(r) > E so d/dr(G * Q) = A Q^2 + B G^2 > 0 everywhere on [r_match, r_inf],
    // guaranteeing that the decaying inward solution has zero nodes on [r_match, r_inf].
    let mut match_index = 2_usize;
    let mut found_allowed = false;
    for i in (2..=(n - 3)).rev() {
        if grid.v[i] <= e_ha {
            match_index = i;
            found_allowed = true;
            break;
        }
    }

    // If E is below the entire potential on r >= r[2], no oscillation is possible: definitely too low.
    if !found_allowed {
        return Ok(ShootOutcome {
            nodes: 0,
            match_index: 2,
            i_inf: n - 1,
            delta_ratio: f64::INFINITY,
            delta_e: f64::NAN,
            too_low: true,
            norm_q_scaled: 0.0,
            g_raw: Vec::new(),
            q_raw: Vec::new(),
        });
    }

    // 1. Outward integration in reduced log variables u(x) = r^{-gamma} G(r), w(x) = r^{-gamma} Q(r)
    //    initialized from the exact regular Frobenius series at r_0.
    let (mut u, mut w) = frobenius_initial_uv(grid, spec.kappa, gamma, alpha_c, e_ha)?;
    let mut u_arr = vec![0.0_f64; match_index + 1];
    let mut w_arr = vec![0.0_f64; match_index + 1];
    let mut shift_out = vec![0.0_f64; match_index + 1];
    u_arr[0] = u;
    w_arr[0] = w;

    let mut cur_shift = 0.0_f64;
    let mut nodes = 0_usize;
    let mut last_sign = if u > 0.0 {
        1_i8
    } else if u < 0.0 {
        -1_i8
    } else {
        0_i8
    };

    for i in 0..match_index {
        let x0 = grid.x[i];
        let dx_panel = grid.x[i + 1] - x0;
        let r_hi = grid.r[i + 1];
        let a_est = (2.0 + alpha_c * (e_ha - grid.v[i + 1])).abs().max(2.0);
        let b_est = (e_ha - grid.v[i + 1]).abs();
        let local_rate = (2.0 * gamma + 1.0).max((a_est * b_est).sqrt() * r_hi);
        let n_sub = ((local_rate * dx_panel) / MAX_RK4_LOCAL_STEP)
            .ceil()
            .clamp(1.0, MAX_PANEL_SUBSTEPS as f64) as usize;
        let h = dx_panel / n_sub as f64;

        for s in 0..n_sub {
            let t0 = s as f64 / n_sub as f64;
            let tm = (s as f64 + 0.5) / n_sub as f64;
            let t1 = (s as f64 + 1.0) / n_sub as f64;

            let r0_s = (x0 + t0 * dx_panel).exp();
            let rm_s = (x0 + tm * dx_panel).exp();
            let r1_s = (x0 + t1 * dx_panel).exp();

            let w0_s = grid.eval_w_panel(i, t0, r0_s);
            let wm_s = grid.eval_w_panel(i, tm, rm_s);
            let w1_s = grid.eval_w_panel(i, t1, r1_s);

            let (k1u, k1w) = rhs_reduced_uv(u, w, r0_s, w0_s, e_ha, kappa, gamma, alpha_c);
            let (k2u, k2w) = rhs_reduced_uv(
                u + 0.5 * h * k1u,
                w + 0.5 * h * k1w,
                rm_s,
                wm_s,
                e_ha,
                kappa,
                gamma,
                alpha_c,
            );
            let (k3u, k3w) = rhs_reduced_uv(
                u + 0.5 * h * k2u,
                w + 0.5 * h * k2w,
                rm_s,
                wm_s,
                e_ha,
                kappa,
                gamma,
                alpha_c,
            );
            let (k4u, k4w) = rhs_reduced_uv(
                u + h * k3u,
                w + h * k3w,
                r1_s,
                w1_s,
                e_ha,
                kappa,
                gamma,
                alpha_c,
            );

            u += (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
            w += (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);

            let mag = u.abs().max(w.abs());
            if !mag.is_finite() {
                return Err(KkrError::NonFinite(
                    "outward Dirac RK4 integration overflowed".into(),
                ));
            }
            if mag > 1e50 || (mag > 0.0 && mag < 1e-50) {
                let scale = 1.0 / mag;
                u *= scale;
                w *= scale;
                cur_shift += mag.ln();
            }
        }

        u_arr[i + 1] = u;
        w_arr[i + 1] = w;
        shift_out[i + 1] = cur_shift;

        if u > 0.0 {
            if last_sign < 0 {
                nodes += 1;
            }
            last_sign = 1;
        } else if u < 0.0 {
            if last_sign > 0 {
                nodes += 1;
            }
            last_sign = -1;
        }
    }

    // If node count already disagrees with target, skip inward solve and return monotonicity direction.
    if nodes != target_nodes {
        return Ok(ShootOutcome {
            nodes,
            match_index,
            i_inf: n - 1,
            delta_ratio: f64::NAN,
            delta_e: f64::NAN,
            too_low: nodes < target_nodes,
            norm_q_scaled: 0.0,
            g_raw: Vec::new(),
            q_raw: Vec::new(),
        });
    }

    // 2. Determine practical outer radius i_inf where WKB tail exponent reaches cutoff.
    let mut i_inf = n - 1;
    let mut wkb_phi = 0.0_f64;
    for i in match_index..(n - 1) {
        let r_mid = 0.5 * (grid.r[i] + grid.r[i + 1]);
        let v_mid = 0.5 * (grid.v[i] + grid.v[i + 1]);
        let a_mid = (2.0 + alpha_c * (e_ha - v_mid)).max(0.0);
        let b_mid = (v_mid - e_ha).max(0.0);
        let mu = (a_mid * b_mid + (kappa / r_mid).powi(2)).sqrt();
        wkb_phi += mu * (grid.r[i + 1] - grid.r[i]);
        if wkb_phi >= WKB_TAIL_EXPONENT_CUTOFF && i + 1 >= match_index + 3 {
            i_inf = i + 1;
            break;
        }
    }

    // 3. Inward integration of (G, Q) in x = ln r from i_inf down to match_index.
    let r_inf = grid.r[i_inf];
    let v_inf = grid.v[i_inf];
    let a_inf = (2.0 + alpha_c * (e_ha - v_inf)).max(1e-12);
    let b_inf = (v_inf - e_ha).max(0.0);
    let mu_inf = (a_inf * b_inf + (kappa / r_inf).powi(2)).sqrt();
    let ratio_inf = if kappa >= 0.0 {
        if mu_inf + kappa / r_inf > 0.0 {
            -b_inf / (mu_inf + kappa / r_inf)
        } else {
            0.0
        }
    } else {
        (kappa / r_inf - mu_inf) / a_inf
    };

    let tail_len = i_inf - match_index + 1;
    let mut g_in_arr = vec![0.0_f64; tail_len];
    let mut q_in_arr = vec![0.0_f64; tail_len];
    let mut shift_in = vec![0.0_f64; tail_len];

    let mut gi = 1.0_f64;
    let mut qi = ratio_inf;
    let mut cur_shift_in = 0.0_f64;
    g_in_arr[tail_len - 1] = gi;
    q_in_arr[tail_len - 1] = qi;

    for i in (match_index..i_inf).rev() {
        let x0 = grid.x[i];
        let dx_panel = grid.x[i + 1] - x0;
        let r_hi = grid.r[i + 1];
        let a_est = (2.0 + alpha_c * (e_ha - grid.v[i + 1])).abs().max(2.0);
        let b_est = (grid.v[i + 1] - e_ha).abs();
        let local_rate = kappa.abs() + (a_est * b_est).sqrt() * r_hi;
        let n_sub = ((local_rate * dx_panel) / MAX_RK4_LOCAL_STEP)
            .ceil()
            .clamp(1.0, MAX_PANEL_SUBSTEPS as f64) as usize;
        let h = -dx_panel / n_sub as f64;

        for s in 0..n_sub {
            let t0 = 1.0 - s as f64 / n_sub as f64;
            let tm = 1.0 - (s as f64 + 0.5) / n_sub as f64;
            let t1 = 1.0 - (s as f64 + 1.0) / n_sub as f64;

            let r0_s = (x0 + t0 * dx_panel).exp();
            let rm_s = (x0 + tm * dx_panel).exp();
            let r1_s = (x0 + t1 * dx_panel).exp();

            let w0_s = grid.eval_w_panel(i, t0, r0_s);
            let wm_s = grid.eval_w_panel(i, tm, rm_s);
            let w1_s = grid.eval_w_panel(i, t1, r1_s);

            let (k1g, k1q) = rhs_gq(gi, qi, r0_s, w0_s, e_ha, kappa, alpha_c);
            let (k2g, k2q) = rhs_gq(
                gi + 0.5 * h * k1g,
                qi + 0.5 * h * k1q,
                rm_s,
                wm_s,
                e_ha,
                kappa,
                alpha_c,
            );
            let (k3g, k3q) = rhs_gq(
                gi + 0.5 * h * k2g,
                qi + 0.5 * h * k2q,
                rm_s,
                wm_s,
                e_ha,
                kappa,
                alpha_c,
            );
            let (k4g, k4q) = rhs_gq(gi + h * k3g, qi + h * k3q, r1_s, w1_s, e_ha, kappa, alpha_c);

            gi += (h / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g);
            qi += (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);

            let mag = gi.abs().max(qi.abs());
            if !mag.is_finite() {
                return Err(KkrError::NonFinite(
                    "inward Dirac RK4 integration overflowed".into(),
                ));
            }
            if mag > 1e50 || (mag > 0.0 && mag < 1e-50) {
                let scale = 1.0 / mag;
                gi *= scale;
                qi *= scale;
                cur_shift_in += mag.ln();
            }
        }

        let idx_local = i - match_index;
        g_in_arr[idx_local] = gi;
        q_in_arr[idx_local] = qi;
        shift_in[idx_local] = cur_shift_in;
    }

    // 4. Match Q / G at match_index and compute exact first-order Wronskian perturbation delta_e.
    let u_m = u_arr[match_index];
    let w_m = w_arr[match_index];
    let g_in_m = g_in_arr[0];
    let q_in_m = q_in_arr[0];

    if u_m.abs() <= 1e-300 * w_m.abs().max(1.0) {
        // Outward node sits right at match_index: use sign of u_m relative to expected parity.
        let expected_positive = target_nodes.is_multiple_of(2);
        let too_low = if expected_positive {
            w_m > 0.0
        } else {
            w_m < 0.0
        };
        return Ok(ShootOutcome {
            nodes,
            match_index,
            i_inf,
            delta_ratio: f64::INFINITY,
            delta_e: f64::NAN,
            too_low,
            norm_q_scaled: 0.0,
            g_raw: Vec::new(),
            q_raw: Vec::new(),
        });
    }

    if g_in_m.abs() <= 1e-300 {
        return Err(KkrError::NonFinite(
            "inward decaying solution vanished at matching radius".into(),
        ));
    }

    let ratio_out = w_m / u_m;
    let ratio_in = q_in_m / g_in_m;
    let delta_ratio = ratio_out - ratio_in;
    let too_low = delta_ratio > 0.0;

    // Assemble continuous G_raw (normalized to G_raw[match_index] = sign(u_m) * 1.0) and Q_raw.
    let x_m = grid.x[match_index];
    let shift_m_out = shift_out[match_index];
    let shift_m_in = shift_in[0];
    let g_m_target = if u_m >= 0.0 { 1.0 } else { -1.0 };
    let scale_out_m = g_m_target / u_m;
    let scale_in_m = g_m_target / g_in_m;

    let mut g_raw = vec![0.0_f64; n];
    let mut q_raw = vec![0.0_f64; n];
    let mut prob_raw = vec![0.0_f64; n];

    for i in 0..=match_index {
        let log_fac = gamma * (grid.x[i] - x_m) + (shift_out[i] - shift_m_out);
        let fac = if log_fac < -700.0 {
            0.0
        } else {
            log_fac.exp() * scale_out_m
        };
        let gv = u_arr[i] * fac;
        let qv = w_arr[i] * fac;
        g_raw[i] = gv;
        q_raw[i] = qv;
        prob_raw[i] = gv * gv + alpha_c * qv * qv;
    }

    for i in (match_index + 1)..=i_inf {
        let idx_local = i - match_index;
        let log_fac = shift_in[idx_local] - shift_m_in;
        let fac = if log_fac < -700.0 {
            0.0
        } else {
            log_fac.exp() * scale_in_m
        };
        let gv = g_in_arr[idx_local] * fac;
        let qv = q_in_arr[idx_local] * fac;
        g_raw[i] = gv;
        q_raw[i] = qv;
        prob_raw[i] = gv * gv + alpha_c * qv * qv;
    }

    let norm_q_scaled = integrate_radial_dr(grid.r, &prob_raw, 2.0 * gamma)?;
    // Exact Wronskian perturbation step:
    //   delta_E = G_m * (Q_out(r_m) - Q_in(r_m)) / int_0^{r_max} (G^2 + alpha_c Q^2) dr
    //           = G_m^2 * (ratio_out - ratio_in) / norm_q_scaled.
    let delta_e = if norm_q_scaled > 0.0 && norm_q_scaled.is_finite() {
        (g_m_target * g_m_target * delta_ratio) / norm_q_scaled
    } else {
        f64::NAN
    };

    Ok(ShootOutcome {
        nodes,
        match_index,
        i_inf,
        delta_ratio,
        delta_e,
        too_low,
        norm_q_scaled,
        g_raw,
        q_raw,
    })
}

/// Exact regular Frobenius series at `r_0` for `u(r) = r^{-gamma} G(r)` and `w(r) = r^{-gamma} Q(r)`
/// up to order `r^6` using the smooth screening expansion `r V(r) = -Z + v0 r + v1 r^2`.
fn frobenius_initial_uv(
    grid: &ValidatedRadialPotential<'_>,
    kappa_i: isize,
    gamma: f64,
    alpha_c: f64,
    e_ha: f64,
) -> Result<(f64, f64), KkrError> {
    let kappa = kappa_i as f64;
    let z = grid.z_atom;
    let r0 = grid.r[0];

    let mut g_coeff = [0.0_f64; 7];
    let mut q_coeff = [0.0_f64; 7];

    if kappa_i < 0 {
        g_coeff[0] = 1.0;
        q_coeff[0] = -z / (gamma - kappa);
    } else {
        // Choose q_0 = 1/2 so that g_1 = O(1) uniformly as c -> infinity (alpha_c -> 0).
        q_coeff[0] = 0.5;
        g_coeff[0] = (alpha_c * z / (gamma + kappa)) * q_coeff[0];
    }

    let a1 = 2.0 + alpha_c * (e_ha - grid.v0_scr);
    let a2 = -alpha_c * grid.v1_scr;
    let b1 = -(e_ha - grid.v0_scr);
    let b2 = grid.v1_scr;

    for k in 1..g_coeff.len() {
        let kf = k as f64;
        let rk = a1 * q_coeff[k - 1] + if k >= 2 { a2 * q_coeff[k - 2] } else { 0.0 };
        let sk = b1 * g_coeff[k - 1] + if k >= 2 { b2 * g_coeff[k - 2] } else { 0.0 };
        let denom = kf * (2.0 * gamma + kf);
        g_coeff[k] = ((gamma + kf - kappa) * rk + alpha_c * z * sk) / denom;
        q_coeff[k] = (-z * rk + (gamma + kf + kappa) * sk) / denom;
    }

    // Horner evaluation at r = r_0.
    let mut u = g_coeff[g_coeff.len() - 1];
    let mut w = q_coeff[q_coeff.len() - 1];
    for k in (0..(g_coeff.len() - 1)).rev() {
        u = u * r0 + g_coeff[k];
        w = w * r0 + q_coeff[k];
    }

    if !u.is_finite() || !w.is_finite() {
        return Err(KkrError::NonFinite(
            "Frobenius origin series produced non-finite initial condition".into(),
        ));
    }

    Ok((u, w))
}

/// Right-hand side of the reduced outward ODE in `x = ln r`:
/// `du/dx = -(gamma + kappa) u + [2 r + alpha_c (r E - W)] w`,
/// `dw/dx = -(gamma - kappa) w - (r E - W) u`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rhs_reduced_uv(
    u: f64,
    w: f64,
    r: f64,
    w_rv: f64,
    e_ha: f64,
    kappa: f64,
    gamma: f64,
    alpha_c: f64,
) -> (f64, f64) {
    let re_minus_w = r * e_ha - w_rv;
    let du = -(gamma + kappa) * u + (2.0 * r + alpha_c * re_minus_w) * w;
    let dw = -(gamma - kappa) * w - re_minus_w * u;
    (du, dw)
}

/// Right-hand side of the direct inward ODE in `x = ln r`:
/// `dG/dx = -kappa G + [2 r + alpha_c (r E - W)] Q`,
/// `dQ/dx = +kappa Q - (r E - W) G`.
#[inline]
fn rhs_gq(g: f64, q: f64, r: f64, w_rv: f64, e_ha: f64, kappa: f64, alpha_c: f64) -> (f64, f64) {
    let re_minus_w = r * e_ha - w_rv;
    let dg = -kappa * g + (2.0 * r + alpha_c * re_minus_w) * q;
    let dq = kappa * q - re_minus_w * g;
    (dg, dq)
}

/// Count strict interior sign changes of `g_r[0..=i_end]`.
fn count_interior_nodes(g_r: &[f64], i_end: usize) -> usize {
    let mut nodes = 0_usize;
    let mut last_sign = 0_i8;
    for &val in g_r.iter().take(i_end + 1) {
        if val > 0.0 {
            if last_sign < 0 {
                nodes += 1;
            }
            last_sign = 1;
        } else if val < 0.0 {
            if last_sign > 0 {
                nodes += 1;
            }
            last_sign = -1;
        }
    }
    nodes
}

/// 4-point cubic Lagrange derivatives `dy/dx` on a strictly increasing coordinate array `x`.
fn cubic_lagrange_derivatives(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut dy = vec![0.0_f64; n];
    for i in 0..n {
        let s = i.saturating_sub(1).min(n - 4);
        let xi = x[i];
        let mut sum = 0.0_f64;
        for a in s..(s + 4) {
            if a == i {
                let mut d_diag = 0.0_f64;
                for (b, &xb) in x.iter().enumerate().take(s + 4).skip(s) {
                    if b != i {
                        d_diag += 1.0 / (xi - xb);
                    }
                }
                sum += y[a] * d_diag;
            } else {
                let mut num = 1.0_f64;
                let mut den = 1.0_f64;
                let xa = x[a];
                for (b, &xb) in x.iter().enumerate().take(s + 4).skip(s) {
                    if b != a {
                        den *= xa - xb;
                        if b != i {
                            num *= xi - xb;
                        }
                    }
                }
                sum += y[a] * (num / den);
            }
        }
        dy[i] = sum;
    }
    dy
}
