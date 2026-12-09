//! Shared SCF options and occupation contracts.
use super::{ScfError, StandardProfile, Verification};
use crate::Functional;
use dft_basis::PlaneWaveBasis;
use dft_geometry::Cell;
use dft_physics::data::Hartree;

/// Implicit continuum solvation configuration (Track B Phase B1, ADR 0061).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolvationConfig {
    pub params: dft_physics::solvation::SolvationParams,
    pub solver: dft_physics::solvation::SolverConfig,
    pub ionic_width_bohr: f64,
    pub adaptive_tolerance: bool,
}

impl Default for SolvationConfig {
    fn default() -> Self {
        Self {
            params: dft_physics::solvation::SolvationParams::vaspsol_water(),
            solver: dft_physics::solvation::SolverConfig {
                kind: dft_physics::solvation::SolverKind::DirectPcg,
                tolerance: 1.0e-10,
                max_iterations: 300,
                diis_history: 8,
                warm_start: true,
            },
            ionic_width_bohr: 0.60,
            adaptive_tolerance: true,
        }
    }
}

impl SolvationConfig {
    pub fn validate(&self) -> Result<(), ScfError> {
        self.params.validate()?;
        self.solver.validate()?;
        if !self.ionic_width_bohr.is_finite() || self.ionic_width_bohr <= 0.0 {
            return Err(ScfError::InvalidInput(
                "solvation ionic_width_bohr must be finite and > 0.0",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum Mixing {
    Linear {
        beta: f64,
    },
    Pulay {
        beta: f64,
        history: usize,
    },
    /// Optional filtering; q0 is a positive inverse screening length in Bohr^-1.
    KerkerPulay {
        beta: f64,
        history: usize,
        q0_inverse_bohr: f64,
    },
}
impl Default for Mixing {
    fn default() -> Self {
        Self::Pulay {
            beta: 0.3,
            history: 6,
        }
    }
}
/// Provenance label only; the CLI resolves the existing numerical options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompatMode {
    #[default]
    None,
    Reference,
}
impl CompatMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Reference => "reference",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScfOptions {
    pub start_wavefunctions: StartWavefunctions,
    /// Starting density (default uniform, bit-identical to the original start).
    pub start_density: StartDensity,
    pub compat_mode: CompatMode,
    /// Research density projector uses all crystal operations; requires enable_symmetry.
    pub crystal_density_group: bool,
    pub gamma_real: GammaReal,
    pub standard: Option<StandardProfile>,
    /// Experimental standard-profile stagnation guard; never enabled by default.
    pub standard_stall_guard: bool,
    /// Experimental density-residual forcing cap; default off, standard only.
    pub standard_density_forcing: bool,
    /// ADR 0043: fixed-point verification after a standard stop (default
    /// `FixedPoint` since ONEPATH-4, `Off` in `strict_reference()`; requires
    /// the standard profile).
    pub verification: Verification,
    pub hartree_mixing: bool,
    pub spectral_guard: crate::SpectralGuard,
    pub locking: dft_solvers::locking::Locking,
    /// Experimental opt-in hybrid; Davidson remains the default.
    pub eigensolver: dft_solvers::SolverChoice,
    /// Independent k-point workers; zero means one, capped at the k-point count.
    pub threads: usize,
    pub functional: Functional,
    pub pw92_prefactor: crate::Pw92Prefactor,
    pub local_mesh: crate::LocalMesh,
    pub radial_even_rule: crate::RadialEvenRule,
    pub allow_functional_override: bool,
    pub cutoff_hartree: f64,
    pub bands: Option<usize>,
    pub extra_bands: usize,
    pub grid_override: Option<[usize; 3]>,
    /// Dense density cutoff in Ha (`[basis] ecutrho_ry / 2`, ADR 0067 owner
    /// decision 1). `None` (and any value equal to `4 * cutoff_hartree`
    /// without `smooth_grid_override`) is the single-grid run, bit-identical
    /// to the legacy path. A larger value puts the density, Hartree, XC and
    /// local potentials on a dense grid (`grid_override` is its explicit
    /// dimension) while the Hamiltonian applies on the smooth `4 * cutoff`
    /// grid through `dft_basis::GridTransfer` (USPP-S2a).
    pub density_cutoff_hartree: Option<f64>,
    /// Explicit smooth (wavefunction) FFT grid of a dual-grid run
    /// (`[basis] smooth_fft_grid`); `None` selects it from the `4 * cutoff`
    /// sphere. Setting it activates the dual-grid path.
    pub smooth_grid_override: Option<[usize; 3]>,
    /// Opt-in frozen Miller protocol. The reference cell selects all reciprocal
    /// lists; an explicit reference FFT grid is required. None is legacy.
    pub strain_reference: Option<Box<Cell>>,
    pub mixing: Mixing,
    pub density_tolerance: f64,
    pub energy_tolerance: f64,
    pub eigen_tolerance: f64,
    /// Legacy schedule (residual_eigen_schedule=false):
    /// tau_k = max(0.1*eigen_tolerance, initial_eigen_tolerance*decay^(k-1)).
    pub initial_eigen_tolerance: f64,
    pub eigen_tolerance_decay: f64,
    /// Use density-residual scheduling; false selects the legacy geometric schedule.
    pub residual_eigen_schedule: bool,
    /// Start cold solves from deterministic lowest-kinetic plane waves.
    pub free_electron_initial_guess: bool,
    pub max_iterations: usize,
    pub davidson_max_iterations: usize,
    /// Minimum working capacity, combined with the configured per-band floor.
    pub davidson_subspace: usize,
    /// Research capacity floor per band, inclusive range 2..=12; default 6.
    pub davidson_capacity_per_band: usize,
    /// Experimental kinetic Davidson damping; default preserves legacy arithmetic.
    pub preconditioner: dft_solvers::DavidsonPreconditioner,
    pub seed: u64,
    pub divergence_factor: f64,
    pub divergence_patience: usize,
    /// Optional implicit continuum solvation model (ADR 0061). Boxed to keep
    /// `ScfOptions` compact; `None` keeps pure-PW execution bit-identical with
    /// zero allocations or extra FFTs.
    pub solvation: Option<Box<SolvationConfig>>,
    /// Optional Track C electrostatic QM/MM and/or DFT-CES(2) 3D grid embedding
    /// configuration (ADR 0064). Boxed to keep `ScfOptions` compact; `None`
    /// keeps pure-PW execution bit-identical with zero allocations or extra FFTs.
    pub embedding: Option<Box<dft_physics::embedding::EmbeddingConfig>>,
    /// DFT+U model (ADR 0066, `[hubbard]`). `None`: no Hubbard code runs
    /// (bit-identical); a model with every `U_eff = 0` attaches no operator.
    pub hubbard: Option<Box<crate::refscf::hubbard::HubbardModel>>,
    /// Site-resolved collinear starting magnetization per species label,
    /// `mu in [-1, 1]` (design 7.5). `None`: the global moment seed as before.
    pub starting_magnetization: Option<Box<Vec<(String, f64)>>>,
    /// Optional Track A joint variational PW + AO mixed-basis solver configuration
    /// (ADR 0065). Boxed to keep `ScfOptions` compact; `None` keeps pure-PW
    /// execution bit-identical with zero allocations or extra FFTs.
    pub mixed_basis: Option<Box<dft_physics::mixed_basis::MixedBasisConfig>>,
}
impl ScfOptions {
    /// Dense density cutoff in Ha (`4 * cutoff_hartree` when absent).
    pub fn density_cutoff(&self) -> f64 {
        self.density_cutoff_hartree
            .unwrap_or(4.0 * self.cutoff_hartree)
    }
    /// True when the density lives on a dense grid distinct from the smooth
    /// wavefunction grid (USPP-S2a). False keeps every legacy code path.
    pub fn dual_grid_active(&self) -> bool {
        self.smooth_grid_override.is_some()
            || self
                .density_cutoff_hartree
                .is_some_and(|d| d != 4.0 * self.cutoff_hartree)
    }
    /// Named rejection of an invalid density cutoff and of the combinations
    /// the dual-grid path does not support yet (fail closed).
    pub fn validate_density_cutoff(&self) -> Result<(), super::ScfError> {
        if let Some(d) = self.density_cutoff_hartree
            && (!d.is_finite() || d < 4.0 * self.cutoff_hartree)
        {
            return Err(super::ScfError::InvalidInput(
                "basis.ecutrho_ry must be >= 4 * basis.ecutwfc_ry",
            ));
        }
        if !self.dual_grid_active() {
            return Ok(());
        }
        let unsupported = [
            (
                self.solvation.is_some(),
                "dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with implicit solvation in USPP-S2a",
            ),
            (
                self.embedding.is_some(),
                "dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with embedding in USPP-S2a",
            ),
            (
                self.hubbard.is_some(),
                "dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with DFT+U in USPP-S2a",
            ),
            (
                self.mixed_basis.is_some(),
                "dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with the mixed basis in USPP-S2a",
            ),
            (
                self.crystal_density_group,
                "dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) is not supported with crystal symmetry in USPP-S2a; set symmetry.mode = \"off\"",
            ),
            (
                self.is_strict_reference(),
                "dual density grid (ecutrho_ry > 4 * ecutwfc_ry or smooth_fft_grid) runs on the standard reference path only (not BAANDI_REFERENCE_STRICT) in USPP-S2a",
            ),
        ];
        match unsupported.iter().find(|(bad, _)| *bad) {
            Some((_, message)) => Err(super::ScfError::InvalidInput(message)),
            None => Ok(()),
        }
    }
    /// The density sphere of the field layer: the legacy `4 * cutoff` sphere
    /// (`basis(cell, [0; 3], 4.)`, bit-identical) unless the dual grid is
    /// active, then the dense `density_cutoff()` sphere.
    pub(crate) fn density_sphere(
        &self,
        cell: &Cell,
    ) -> Result<PlaneWaveBasis, dft_basis::BasisError> {
        if self.dual_grid_active() {
            // USPP-S4b: a frozen strain reference selects the dense Miller
            // set as for the 4x sphere (`DensityPlan::with_fft` does the same).
            match &self.strain_reference {
                Some(reference) => {
                    PlaneWaveBasis::new(reference, Hartree(self.density_cutoff()))?.in_cell(cell)
                }
                None => PlaneWaveBasis::new(cell, Hartree(self.density_cutoff())),
            }
        } else {
            self.basis(cell, [0.; 3], 4.)
        }
    }
    pub(crate) fn basis(
        &self,
        cell: &Cell,
        k: [f64; 3],
        scale: f64,
    ) -> Result<PlaneWaveBasis, dft_basis::BasisError> {
        let basis = PlaneWaveBasis::at_k(
            self.strain_reference.as_deref().unwrap_or(cell),
            Hartree(scale * self.cutoff_hartree),
            k,
        )?;
        if let Some(reference) = &self.strain_reference {
            basis.in_cell_with_frozen_density(cell, reference)
        } else {
            Ok(basis)
        }
    }
}
/// ADR 0043 amendment ONEPATH-4 (user decision 2026-11-16): the engine default
/// is the single standard SCF path with the fixed-point verification after
/// convergence (`StandardProfile::default()`, 5e-9 Ha; Pulay beta 0.5, the
/// standard-class mixing default of the CLI). The strict path is a reference
/// tool reached only through `ScfOptions::strict_reference()` (mirrored by the
/// CLI and Python switch `BAANDI_REFERENCE_STRICT=on`, see
/// `ScfOptions::from_reference_switch`). Every other field is shared.
impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            standard: Some(StandardProfile::default()),
            verification: Verification::FixedPoint,
            mixing: Mixing::Pulay {
                beta: 0.5,
                history: 6,
            },
            ..Self::strict_reference()
        }
    }
}
impl ScfOptions {
    /// The strict reference path (the engine default before ONEPATH-4, bit for
    /// bit): residual stop rule and the strict fixed-point certificate, Pulay
    /// beta 0.3. For accuracy gates, references and tests that need the strict
    /// arithmetic; production callers use `ScfOptions::default()`.
    pub fn strict_reference() -> Self {
        Self {
            start_wavefunctions: StartWavefunctions::default(),
            start_density: StartDensity::Uniform,
            compat_mode: CompatMode::None,
            crystal_density_group: false,
            gamma_real: GammaReal::default(),
            standard: None,
            standard_stall_guard: false,
            standard_density_forcing: false,
            verification: Verification::Off,
            hartree_mixing: false,
            spectral_guard: crate::SpectralGuard::Off,
            locking: dft_solvers::locking::Locking::Off,
            eigensolver: dft_solvers::SolverChoice::default(),
            threads: 1,
            functional: Functional::LdaPz,
            pw92_prefactor: crate::Pw92Prefactor::Modified,
            local_mesh: crate::LocalMesh::Baandi,
            radial_even_rule: crate::RadialEvenRule::Simpson3_8,
            allow_functional_override: false,
            cutoff_hartree: 5.0,
            bands: None,
            extra_bands: 4,
            grid_override: None,
            density_cutoff_hartree: None,
            smooth_grid_override: None,
            strain_reference: None,
            mixing: Mixing::default(),
            density_tolerance: 1e-7,
            energy_tolerance: 1e-8,
            eigen_tolerance: 1e-8,
            initial_eigen_tolerance: 1e-5,
            eigen_tolerance_decay: 0.5,
            residual_eigen_schedule: true,
            free_electron_initial_guess: true,
            max_iterations: 200,
            davidson_max_iterations: 400,
            davidson_subspace: 48,
            davidson_capacity_per_band: 6,
            preconditioner: dft_solvers::DavidsonPreconditioner::Default,
            seed: 2026,
            divergence_factor: 20.0,
            divergence_patience: 3,
            solvation: None,
            embedding: None,
            hubbard: None,
            starting_magnetization: None,
            mixed_basis: None,
        }
    }
    /// Host default that mirrors the reference switch of the CLI:
    /// `BAANDI_REFERENCE_STRICT=on` gives `strict_reference()`, otherwise
    /// `default()` (the standard path with verification). Hosts without an
    /// input file (Python session) use this; engine tests and the numerical
    /// core never read the environment through `default()`.
    pub fn from_reference_switch() -> Self {
        if dft_numerics::switches::on(dft_numerics::switches::Id::REFERENCE_STRICT) {
            Self::strict_reference()
        } else {
            Self::default()
        }
    }
    /// True when these options select the strict reference path.
    pub fn is_strict_reference(&self) -> bool {
        self.standard.is_none()
    }
}
/// Whether `bands` fit a basis of `plane_waves` functions. The solvers raise the
/// Davidson capacity to at least `capacity_per_band * bands` (every solve path), so the check uses
/// that effective capacity rather than the raw `davidson_subspace` option: a raw
/// limit of 48 must not reject a 68-band calculation the solver can run.
pub fn bands_fit_subspace(
    davidson_subspace: usize,
    capacity_per_band: usize,
    bands: usize,
    plane_waves: usize,
) -> bool {
    if !(2..=12).contains(&capacity_per_band) {
        return false;
    }
    let capacity = davidson_subspace
        .max(capacity_per_band.saturating_mul(bands))
        .min(plane_waves);
    bands <= plane_waves && (capacity > bands || bands == plane_waves)
}

/// Explicit occupation contract for the k-point API. Partial occupations and
/// smearing are unsupported. At least one empty band per k is required.
#[derive(Clone, Copy, Debug)]
pub enum OccupationPolicy {
    /// Require a sampled indirect gap larger than this positive threshold (Ha)
    /// and twice the requested eigen residual tolerance.
    Insulator { minimum_gap_hartree: f64 },
    /// Explicitly rejected: this engine cannot compute metallic occupations.
    PartialOccupations,
}

/// On fails closed; Auto records why a complex solve was selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GammaReal {
    Off,
    /// Default (ADR 0040): the real path when the problem qualifies, otherwise
    /// the complex path with the reason recorded.
    #[default]
    Auto,
    On,
}
impl GammaReal {
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StartWavefunctions {
    FreeElectron,
    /// Default (ADR 0042): atomic-orbital subspace with Rayleigh-Ritz; falls back to
    /// the free-electron start with a recorded reason when it does not apply.
    #[default]
    Atomic,
}
impl StartWavefunctions {
    pub fn name(self) -> &'static str {
        match self {
            Self::FreeElectron => "free_electron",
            Self::Atomic => "atomic",
        }
    }
}

/// Starting density of the SCF. Default `Uniform` is bit-identical to before.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StartDensity {
    #[default]
    Uniform,
    /// Sum of the atomic charge densities of the pseudopotentials (UPF
    /// `PP_RHOATOM`, 4 pi r^2 rho), negative ringing clipped, charge renormalised.
    Atomic,
}
impl StartDensity {
    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Atomic => "atomic",
        }
    }
}
