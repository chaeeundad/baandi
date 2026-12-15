//! Strict TOML input; conversion to atomic units happens only at this boundary.
#[path = "preflight.rs"]
pub mod preflight;
/// INTENT-I1: generated input schema (`baandi schema`).
#[path = "schema.rs"]
pub mod schema;
#[path = "structure_input.rs"]
pub mod structure_input;
use dft_basis::{BasisError, FftGridSpec, PlaneWaveBasis};
use dft_geometry::{Cell, CellError};
use dft_units::{Angstrom, Bohr, Hartree, Rydberg};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("{0}")]
    Preflight(Box<preflight::Finding>),
    #[error("invalid TOML input: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid configuration: {0}")]
    Invalid(String),
    #[error("invalid cell: {0}")]
    Cell(#[from] CellError),
    #[error("invalid basis: {0}")]
    Basis(#[from] BasisError),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(skip)]
    symmetry_cache: std::cell::RefCell<Option<std::sync::Arc<dft_engine::PreparedSymmetry>>>,
    /// ADR 0049: record of the input projection onto the detected group
    /// (symmetry.mode = auto only); the projected geometry replaced the input.
    #[serde(skip)]
    pub symmetrization: Option<dft_geometry::symmetry::Symmetrized>,
    #[serde(default)]
    pub preflight: preflight::structure::Policy,
    #[serde(skip)]
    pub species_identity: BTreeMap<String, preflight::Identity>,
    #[serde(skip)]
    pub input_expressions: Vec<InputExpression>,
    /// SI1: where the structure came from (`[system]`, compact `[structure]`
    /// or a structure file) with the per-atom flags as given.
    #[serde(skip)]
    pub structure_source: structure_input::Source,
    /// SI1: relax constraints from per-atom `fixed` flags or POSCAR selective
    /// dynamics (Cartesian components, merged into `relax.fixed` by `relax`).
    #[serde(skip)]
    pub structure_fixed: Vec<crate::relax::Fixed>,
    /// SI1: record of the `[pseudopotentials] dir` lookup, when used.
    #[serde(skip)]
    pub pseudo_lookup: Option<structure_input::PseudoLookup>,
    pub system: System,
    pub pseudopotentials: BTreeMap<String, PathBuf>,
    pub basis: Basis,
    pub xc: Xc,
    #[serde(default)]
    pub compat: Compat,
    #[serde(default)]
    pub pseudo: Pseudo,
    #[serde(default)]
    pub symmetry: Symmetry,
    pub spin: Option<SpinConfig>,
    pub occupations: Option<Occupations>,
    pub scf: Option<Scf>,
    pub output: Option<Output>,
    pub bands: Option<Bands>,
    /// R1: many-band fixed-density solve (`baandi nscf`, docs/cli.md).
    pub nscf: Option<Nscf>,
    /// R2: dielectric response (`baandi dielectric`, docs/cli.md).
    pub response: Option<Response>,
    /// R3: RPA correlation energy (`baandi rpa`; uses `[response]` too).
    pub rpa: Option<Rpa>,
    /// R4a: atomic-orbital subspace projection (`baandi subspace`, ADR 0059).
    pub subspace: Option<Subspace>,
    /// R4B-CRPA: constrained RPA tensors (`baandi crpa`, ADR 0063; uses `[subspace]`).
    pub crpa: Option<Crpa>,
    /// Transport T1: 3D bulk linearized Boltzmann CRTA transport (`baandi transport`, ADR 0073).
    pub transport: Option<Transport>,
    pub dos: Option<Dos>,
    pub relax: Option<crate::relax::Settings>,
    /// Native central finite-difference phonon settings (`[phonon]`, Phase 1B, `baandi phonon`).
    pub phonon: Option<crate::phonon::PhononConfig>,
    /// D3-DISPERSION (ADR 0048): Grimme D3 correction evaluated once per
    /// geometry after the SCF; absent = no code path runs.
    pub dispersion: Option<Dispersion>,
    /// Implicit continuum solvation (Track B Phase B1, ADR 0061); absent = zero
    /// solvation work and byte-identical pure-PW behavior.
    pub solvation: Option<Solvation>,
    /// Electrostatic QM/MM embedding and/or DFT-CES(2) 3D grid coupling
    /// (Track C, ADR 0064); absent = zero embedding work and byte-identical
    /// pure-PW behavior.
    pub embedding: Option<Embedding>,
    /// DFT+U (ADR 0066, `crate::hubbard_out`); absent = no Hubbard code runs.
    pub hubbard: Option<crate::hubbard_out::HubbardInput>,
    /// Joint variational PW + AO mixed-basis solver (Track A, ADR 0065);
    /// absent = zero mixed-basis work and bit-identical pure-PW behavior.
    pub mixed_basis: Option<MixedBasis>,
    /// Molecular dynamics settings: `[md.lammps]` (ADR 0068, `baandi ces`) and
    /// `[md.bomd]` (Phase 1A native Born-Oppenheimer MD, `baandi md`).
    pub md: Option<MdConfig>,
    /// Mean-field DFT-CES / DFT-CES2 outer-loop settings (`[ces]`, ADR 0068);
    /// used by `baandi ces`.
    pub ces: Option<CesConfig>,
    /// RUN-CONFIG: switch values by registry name (`m2_grid = "on"`); see
    /// `crate::run_config` (environment > input > default).
    #[serde(default)]
    pub performance: BTreeMap<String, toml::Value>,
    /// RUN-CONFIG: measurement switches (`phase_profile`, `stage_timers`,
    /// `davidson_stages`, `snapshot_dir`, `phase_wait`, `first_block`,
    /// `dgemm_timers`).
    #[serde(default)]
    pub profile: BTreeMap<String, toml::Value>,
    /// UX1 (ADR 0053): job selection of the single entry (`crate::task`);
    /// the drivers ignore it, the alias subcommands select their own job.
    pub task: Option<crate::task::TaskTable>,
    /// Shared typed multi-stage TOML workflow (`[workflow]`, `baandi workflow`).
    pub workflow: Option<crate::workflow::WorkflowConfig>,
}
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Compat {
    pub mode: Option<String>,
}
impl Compat {
    pub fn reference(&self) -> bool {
        self.mode.as_deref() == Some("reference")
    }
}
pub const REFERENCE_SCOPE: &str = "compat.mode = \"reference\" is for unpolarized PBE energies and densities; spin-polarized PBE, LDA, analytic forces, stress and relaxation are unsupported";

#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum SymmetryMode {
    #[default]
    Off,
    Auto,
}
#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum DensityGroup {
    #[default]
    Mesh,
    Crystal,
}
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Symmetry {
    pub mode: SymmetryMode,
    pub density_group: DensityGroup,
    pub tolerance_bohr: f64,
}
impl Default for Symmetry {
    fn default() -> Self {
        Self {
            mode: SymmetryMode::Off,
            density_group: DensityGroup::Mesh,
            tolerance_bohr: dft_geometry::symmetry::DEFAULT_TOLERANCE_BOHR,
        }
    }
}
impl Config {
    pub fn density_operations(
        &self,
    ) -> Result<Vec<dft_geometry::symmetry::SymmetryOperation>, ConfigError> {
        Ok(self.prepared_symmetry()?.map_or_else(Vec::new, |p| {
            p.density_operations(self.symmetry.density_group == DensityGroup::Crystal)
        }))
    }
    pub fn symmetry_map(&self) -> Result<Option<dft_geometry::symmetry::KOrbitMap>, ConfigError> {
        Ok(self.prepared_symmetry()?.map(|p| p.map().clone()))
    }
    /// Shared by validation, preflight, result metadata and engine setup.
    pub fn prepared_symmetry(
        &self,
    ) -> Result<Option<std::sync::Arc<dft_engine::PreparedSymmetry>>, ConfigError> {
        if self.symmetry.density_group == DensityGroup::Crystal
            && self.symmetry.mode != SymmetryMode::Auto
        {
            return Err(ConfigError::Invalid(
                "symmetry.density_group=crystal requires symmetry.mode=auto".into(),
            ));
        }
        if self.symmetry.mode == SymmetryMode::Off {
            return Ok(None);
        }
        let fail = |e: String| {
            ConfigError::Invalid(format!(
                "symmetry.operations: {e}; cannot safely reduce; use symmetry.mode='off' or correct the structure/mesh"
            ))
        };
        let full = self.symmetry_full_mesh()?;
        let atoms: Vec<_> = self
            .system
            .atoms
            .iter()
            .map(|a| dft_geometry::Atom::new(&a.species, a.fractional))
            .collect();
        let cell = self.cell()?;
        let tr = self.basis.time_reversal();
        let mut cache = self.symmetry_cache.borrow_mut();
        if let Some(prepared) = cache.as_ref()
            && prepared.matches_for_grid(
                &cell,
                &atoms,
                &full,
                self.detection_tolerance(),
                tr,
                self.basis.fft_grid,
            )
        {
            return Ok(Some(prepared.clone()));
        }
        let prepared = std::sync::Arc::new(
            dft_engine::PreparedSymmetry::new_for_grid(
                &cell,
                &atoms,
                &full,
                self.detection_tolerance(),
                tr,
                self.basis.fft_grid,
            )
            .map_err(|e| fail(e.to_string()))?,
        );
        *cache = Some(prepared.clone());
        Ok(Some(prepared))
    }
    pub fn symmetry_full_mesh(&self) -> Result<Vec<dft_geometry::kpoints::KPoint>, ConfigError> {
        let points = self.basis.unreduced_kpoints()?; // Preserve all input consistency checks.
        if self.basis.kgrid.is_some()
            || self.basis.kpoints.as_deref() == Some(&[vec![0.0, 0.0, 0.0]])
        {
            Ok(points)
        } else {
            Err(ConfigError::Invalid("symmetry.mesh: auto requires kgrid or legacy Gamma; use a full Monkhorst-Pack mesh".into()))
        }
    }
    pub fn resolved_points(&self) -> Result<Vec<dft_geometry::kpoints::KPoint>, ConfigError> {
        Ok(if let Some(prepared) = self.prepared_symmetry()? {
            prepared.map().points.clone()
        } else {
            self.basis.resolve_kpoints()?
        })
    }
    pub fn symmetry_json(&self) -> Result<Option<serde_json::Value>, ConfigError> {
        let Some(prepared) = self.prepared_symmetry()? else {
            return Ok(None);
        };
        let density_ops =
            prepared.density_operations(self.symmetry.density_group == DensityGroup::Crystal);
        let crystal_count = prepared.density_operations(true).len();
        let m = prepared.map();
        let mut multiplicities = vec![0usize; m.points.len()];
        for e in &m.entries {
            multiplicities[e.representative_id] += 1;
        }
        Ok(Some(serde_json::json!({
            "grid_incompatible_ops": {
                "policy": dft_numerics::switches::choice(dft_numerics::switches::Id::GRID_INCOMPATIBLE_OPS),
                "explicit_fft_grid": self.basis.fft_grid,
                "rotations_not_permuting_grid_kept": self.basis.fft_grid.map_or(0, |d| density_ops.iter().filter(|o| !dft_geometry::symmetry::grid_rotation_compatible(d, o)).count()),
                "potential_projection": self.basis.fft_grid.is_some_and(|d| dft_engine::needs_potential_projection(d, &density_ops)),
                "rule": "ADR 0049 GS1D-B: drop = keep the grid-permuting subgroup; reciprocal = keep operations whose rotation does not map the explicit grid and project density and local potential onto the whole group in G space",
            },
            "k_reduction": {
                "requested": dft_numerics::switches::choice(dft_numerics::switches::Id::K_REDUCTION),
                "applied": m.reduction.label(),
                "crystal_operations_count": crystal_count,
                "mesh_preserving_operations_count": m.mesh_preserving_operations,
                "irreducible_k_count": m.points.len(),
                "full_k_count": m.entries.len(),
                "policy": "ADR 0051: pointwise_crystal = orbits star(k) on the mesh under every crystal operation (and k ~ -k when time reversal is on), weights orbit size / mesh size, density, forces, stress and relaxation symmetrized with the crystal group; exact for the full mesh with crystal projection, a k-quadrature change (group average of the mesh) against the unsymmetrized full mesh when the mesh is not invariant; mesh_subgroup = the mesh-preserving subgroup only (exact for the unsymmetrized full mesh); a mesh every operation preserves is reduced identically by both",
            },
            "density_group": if self.symmetry.density_group == DensityGroup::Crystal { "crystal" } else { "mesh" },
            "density_operations_count": density_ops.len(),
            "density_operations": density_ops.iter().map(|o| serde_json::json!({"rotation":o.rotation,"translation":o.translation,"atom_permutation":o.atom_permutation,"antiunitary":o.antiunitary})).collect::<Vec<_>>(),
            "mode":"auto", "operations_count":m.operations.iter().filter(|o|!o.antiunitary).count(),
            "irreducible_k_count":m.points.len(),"full_k_count":m.entries.len(),"tolerance_bohr":self.symmetry.tolerance_bohr,"detection_tolerance_bohr":self.detection_tolerance(),
            "crystal_operations_count": self.symmetrization.as_ref().map(|r| r.operations_count),
            "detected_operations_count": self.symmetrization.as_ref().map(|r| r.detected_operations_count),
            "dropped_operations": self.symmetrization.as_ref().filter(|r| r.dropped_for_grid > 0).map(|r| serde_json::json!({
                "count": r.dropped_for_grid,
                "rotation_count": r.dropped_for_grid_rotation,
                "translation_count": r.dropped_for_grid_translation,
                "reason": format!("{} operations rotate the explicit basis.fft_grid {:?} off itself (n_i R_ij / n_j not an integer: the rotation mixes axes whose dimensions do not divide each other) and {} have a fractional translation that is not a multiple of the grid spacing; the largest grid-preserving subgroup is used (ADR 0049, GS1C/GS1D)", r.dropped_for_grid_rotation, self.basis.fft_grid.unwrap_or_default(), r.dropped_for_grid_translation),
            })),
            "input_symmetrization": self.symmetrization.as_ref().map(|r| serde_json::json!({
                "policy": "ADR 0049: lattice and positions projected onto the group detected at tolerance_bohr; refused above it",
                "positions_changed": r.positions_changed, "lattice_changed": r.lattice_changed,
                "translations_snapped": r.translations_snapped,
                "max_atom_displacement_bohr": r.max_atom_displacement_bohr,
                "max_lattice_change_bohr": r.max_lattice_change_bohr,
            })),
            "phase_convention":m.phase_convention,"magnetic_policy":"identity spin only; spin swap and magnetic antiunitary operations disabled without model-invariance proof",
            "points":m.points.iter().enumerate().map(|(i,p)|serde_json::json!({"fractional":p.fractional,"weight":p.weight,"multiplicity":multiplicities[i]})).collect::<Vec<_>>(),
            "operations":m.operations.iter().map(|o|serde_json::json!({"rotation":o.rotation,"translation":o.translation,"atom_permutation":o.atom_permutation,"spin_action":"identity","antiunitary":o.antiunitary,"model_invariance_proof":"nc_scalar_periodic_identity_spin_no_external_terms_v1"})).collect::<Vec<_>>(),
            "orbit_map":m.entries.iter().map(|e|serde_json::json!({"full_id":e.full_id,"representative_id":e.representative_id,"operation_id":e.operation_id,"reciprocal_shift":e.reciprocal_shift,"multiplicity":e.multiplicity})).collect::<Vec<_>>()
        })))
    }
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct System {
    pub name: String,
    pub lattice_unit: LatticeUnit,
    /// Each row is one lattice vector, transposed into internal columns.
    pub lattice_vectors: [[f64; 3]; 3],
    pub atoms: Vec<Atom>,
    /// Optional `[system.provenance]` table written by the workstation-side
    /// structure converter (`baandi-convert`). It never enters the physics;
    /// it is checked for plain values and copied into results.json.
    #[serde(default)]
    pub provenance: Option<BTreeMap<String, toml::Value>>,
}
impl System {
    /// `[system.provenance]` as JSON for results.json; `None` when absent.
    pub fn provenance_json(&self) -> Option<serde_json::Value> {
        self.provenance.as_ref().map(|table| {
            serde_json::Value::Object(
                table
                    .iter()
                    .map(|(k, v)| (k.clone(), provenance_value(v)))
                    .collect(),
            )
        })
    }
    fn validate_provenance(&self) -> Result<(), ConfigError> {
        fn plain(v: &toml::Value) -> bool {
            match v {
                toml::Value::String(_)
                | toml::Value::Integer(_)
                | toml::Value::Float(_)
                | toml::Value::Boolean(_) => true,
                toml::Value::Array(items) => items.iter().all(plain),
                toml::Value::Datetime(_) | toml::Value::Table(_) => false,
            }
        }
        for (key, value) in self.provenance.iter().flatten() {
            if !plain(value) {
                return Err(ConfigError::Invalid(format!(
                    "system.provenance.{key}: only strings, numbers, booleans and arrays of them are allowed (write times as strings)"
                )));
            }
        }
        Ok(())
    }
}
fn provenance_value(v: &toml::Value) -> serde_json::Value {
    match v {
        toml::Value::String(s) => serde_json::Value::from(s.as_str()),
        toml::Value::Integer(i) => serde_json::Value::from(*i),
        toml::Value::Float(f) => serde_json::Value::from(*f),
        toml::Value::Boolean(b) => serde_json::Value::from(*b),
        toml::Value::Array(items) => items.iter().map(provenance_value).collect(),
        // Rejected by validation; kept total for unvalidated diagnostics.
        other => serde_json::Value::from(other.to_string()),
    }
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LatticeUnit {
    Angstrom,
    Bohr,
}
impl LatticeUnit {
    fn to_bohr(&self, value: f64) -> f64 {
        match self {
            Self::Angstrom => Bohr::from(Angstrom(value)).0,
            Self::Bohr => value,
        }
    }
}
/// GT1 (ADR 0050): whether the k sampling of a run used time reversal
/// (k ~ -k; within each channel for collinear spin) and why.
pub fn time_reversal_json(config: &Config) -> serde_json::Value {
    let used = config.basis.time_reversal();
    serde_json::json!({
        "used": used,
        "source": if config.basis.ktime_reversal.is_some() { "basis.ktime_reversal" } else if config.basis.kgrid.is_some() { "kgrid default" } else { "explicit-list default" },
        "scope": if config.spin.as_ref().is_some_and(|s| s.mode != SpinMode::Unpolarized) { "within each collinear spin channel; no spin swap" } else { "spin-unpolarized" },
        "policy": "ADR 0050",
    })
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Atom {
    pub species: String,
    pub fractional: [f64; 3],
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Basis {
    pub ecutwfc_ry: f64,
    pub kpoints: Option<Vec<Vec<f64>>>,
    pub kgrid: Option<[usize; 3]>,
    pub kshift: Option<[f64; 3]>,
    pub ktime_reversal: Option<bool>,
    pub fft_grid: Option<[usize; 3]>,
    /// Density cutoff in Ry (ADR 0067 owner decision 1): one key with the
    /// same meaning for NC, USPP and PAW. Absent: `4 * ecutwfc_ry` (single
    /// grid, bit-identical). Larger: density, Hartree, XC and local
    /// potentials on the dense grid (`fft_grid` is its explicit size), the
    /// Hamiltonian on the smooth `4 * ecutwfc_ry` grid (USPP-S2a).
    pub ecutrho_ry: Option<f64>,
    /// Explicit smooth (wavefunction) FFT grid of a dual-grid run.
    pub smooth_fft_grid: Option<[usize; 3]>,
}
impl Basis {
    /// True when the run uses a dense density grid distinct from the smooth
    /// wavefunction grid (`ecutrho_ry != 4 * ecutwfc_ry` or an explicit
    /// `smooth_fft_grid`).
    pub fn dual_density_grid(&self) -> bool {
        self.smooth_fft_grid.is_some()
            || self.ecutrho_ry.is_some_and(|r| r != 4.0 * self.ecutwfc_ry)
    }
    pub fn legacy_gamma(&self) -> bool {
        self.kgrid.is_none()
            && self.ktime_reversal.is_none()
            && self.kpoints.as_deref() == Some(&[vec![0.0, 0.0, 0.0]])
    }
    pub fn time_reversal(&self) -> bool {
        self.ktime_reversal.unwrap_or(self.kgrid.is_some())
    }
    /// Validate k-point inputs and return the unreduced mesh/list without
    /// applying time-reversal reduction.
    pub fn unreduced_kpoints(&self) -> Result<Vec<dft_geometry::kpoints::KPoint>, ConfigError> {
        use dft_geometry::kpoints::{KPoint, monkhorst_pack, validate};
        let invalid = |s: String| ConfigError::Invalid(format!("basis k points: {s}"));
        let gamma = self.kpoints.as_deref() == Some(&[vec![0.0, 0.0, 0.0]]);
        let points = if let Some(grid) = self.kgrid {
            if self.kpoints.is_some() && !gamma {
                return Err(invalid(
                    "cannot specify both kgrid and kpoints (except legacy Gamma placeholder)"
                        .into(),
                ));
            }
            monkhorst_pack(grid, self.kshift.unwrap_or([0.0; 3]))
                .map_err(|e| invalid(e.to_string()))?
        } else {
            if self.kshift.is_some() {
                return Err(invalid("kshift requires kgrid".into()));
            }
            if gamma {
                vec![KPoint {
                    fractional: [0.0; 3],
                    weight: 1.0,
                }]
            } else {
                self.kpoints.as_ref().ok_or_else(|| invalid("supply kgrid or kpoints".into()))?.iter().map(|row| {
                    if row.len() != 4 {
                        return Err(invalid("explicit kpoints rows require [kx, ky, kz, weight]; only [[0,0,0]] is legacy Gamma".into()));
                    }
                    Ok(KPoint { fractional: [row[0], row[1], row[2]], weight: row[3] })
                }).collect::<Result<Vec<_>, _>>()?
            }
        };
        if points.is_empty() {
            return Err(invalid("explicit kpoints list must not be empty".into()));
        }
        validate(&points).map_err(|e| invalid(e.to_string()))?;
        Ok(points)
    }
    /// Validate k-point inputs without materializing or reducing large
    /// Monkhorst-Pack `kgrid` meshes. Explicit `kpoints` lists run full
    /// `resolve_kpoints()` so post-reduction weight-sum checks stay enforced
    /// during validation.
    pub fn validate_kpoints(&self) -> Result<(), ConfigError> {
        let invalid = |s: String| ConfigError::Invalid(format!("basis k points: {s}"));
        let gamma = self.kpoints.as_deref() == Some(&[vec![0.0, 0.0, 0.0]]);
        if let Some(grid) = self.kgrid {
            if self.kpoints.is_some() && !gamma {
                return Err(invalid(
                    "cannot specify both kgrid and kpoints (except legacy Gamma placeholder)"
                        .into(),
                ));
            }
            let shift = self.kshift.unwrap_or([0.0; 3]);
            if grid.contains(&0)
                || shift.iter().any(|s| *s != 0.0 && *s != 0.5)
                || grid
                    .iter()
                    .try_fold(1usize, |n, m| n.checked_mul(*m))
                    .is_none()
            {
                return Err(invalid(dft_geometry::kpoints::KPointError.to_string()));
            }
            Ok(())
        } else {
            self.resolve_kpoints().map(|_| ())
        }
    }
    /// First fractional coordinate of `resolve_kpoints()`, bit-identical
    /// without building or reducing the full mesh for `kgrid` inputs.
    pub fn first_resolved_kpoint(&self) -> Result<[f64; 3], ConfigError> {
        let invalid = |s: String| ConfigError::Invalid(format!("basis k points: {s}"));
        if let Some(grid) = self.kgrid {
            self.validate_kpoints()?;
            let shift = self.kshift.unwrap_or([0.0; 3]);
            dft_geometry::kpoints::wrap_fractional(std::array::from_fn(|a| {
                (0usize as f64 + shift[a]) / grid[a] as f64
            }))
            .map_err(|e| invalid(e.to_string()))
        } else {
            let points = self.unreduced_kpoints()?;
            if self.time_reversal() {
                dft_geometry::kpoints::wrap_fractional(points[0].fractional)
                    .map_err(|e| invalid(e.to_string()))
            } else {
                Ok(points[0].fractional)
            }
        }
    }
    pub fn resolve_kpoints(&self) -> Result<Vec<dft_geometry::kpoints::KPoint>, ConfigError> {
        let points = self.unreduced_kpoints()?;
        if self.time_reversal() {
            dft_geometry::kpoints::reduce_time_reversal(&points)
                .map_err(|e| ConfigError::Invalid(format!("basis k points: {e}")))
        } else {
            Ok(points)
        }
    }
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Xc {
    pub pw92_prefactor: Option<String>,
    /// Negative-density rule of the PBE evaluation (ADR 0046 amendment
    /// 2026-12-02): `screen` (default) or `abs` (QE-compatibility option).
    pub negative_density: Option<String>,
    pub functional: Functional,
    #[serde(default)]
    pub allow_functional_override: bool,
}
impl Xc {
    pub fn prefactor(&self) -> Result<dft_engine::Pw92Prefactor, ConfigError> {
        match self.pw92_prefactor.as_deref().unwrap_or("modified") {
            "modified" => Ok(dft_engine::Pw92Prefactor::Modified),
            "original" => Ok(dft_engine::Pw92Prefactor::Original),
            _ => Err(ConfigError::Invalid(
                "xc.pw92_prefactor must be modified or original".into(),
            )),
        }
    }
    /// `xc.negative_density`: `screen` (default) or `abs`. The value is the
    /// input-file layer of the `XC_NEGATIVE` switch (the environment variable
    /// `BAANDI_XC_NEGATIVE` overrides it, see `run_config`).
    pub fn negative_density(&self) -> Result<&'static str, ConfigError> {
        match self.negative_density.as_deref().unwrap_or("screen") {
            "screen" => Ok("screen"),
            "abs" => Ok("abs"),
            _ => Err(ConfigError::Invalid(
                "xc.negative_density must be screen or abs".into(),
            )),
        }
    }
}
#[derive(Debug, Deserialize)]
pub enum Functional {
    #[serde(rename = "lda-pz")]
    LdaPz,
    #[serde(rename = "lda-pw")]
    LdaPw,
    #[serde(rename = "pbe")]
    Pbe,
}
impl Functional {
    pub fn engine(&self) -> dft_engine::Functional {
        match self {
            Self::LdaPz => dft_engine::Functional::LdaPz,
            Self::LdaPw => dft_engine::Functional::LdaPw,
            Self::Pbe => dft_engine::Functional::Pbe,
        }
    }
}
/// Fermi-Dirac band count when neither `scf.nbands` nor `occupations.band_cap` is given.
pub const DEFAULT_FD_BAND_CAP: usize = 32;
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Occupations {
    pub mode: String,
    pub smearing_ha: Option<f64>,
    pub smearing_ev: Option<f64>,
    pub smearing_kelvin: Option<f64>,
    pub band_cap: Option<usize>,
    #[serde(default)]
    pub chemical_potential_ha: Option<f64>,
    #[serde(default)]
    pub chemical_potential_ev: Option<f64>,
}
impl Config {
    /// Fixed electron chemical potential (Ha, relative to bulk electrolyte
    /// potential = 0) for grand-canonical DFT, if configured in `[occupations]`.
    pub fn fixed_chemical_potential_ha(&self) -> Result<Option<f64>, String> {
        let Some(o) = &self.occupations else {
            return Ok(None);
        };
        let mu_ha = match (o.chemical_potential_ha, o.chemical_potential_ev) {
            (None, None) => return Ok(None),
            (Some(_), Some(_)) => {
                return Err(
                    "occupations.chemical_potential: cannot specify both chemical_potential_ha and chemical_potential_ev"
                        .into(),
                );
            }
            (Some(ha), None) => ha,
            (None, Some(ev)) => ev / dft_units::HARTREE_IN_EV,
        };
        if !mu_ha.is_finite() {
            return Err("occupations.chemical_potential: finite value required".into());
        }
        if o.mode != "fermi_dirac" {
            return Err(
                "occupations.chemical_potential: fixed chemical potential requires mode = \"fermi_dirac\" with positive smearing"
                    .into(),
            );
        }
        Ok(Some(mu_ha))
    }
    pub fn finite_temperature(&self) -> Result<Option<f64>, ConfigError> {
        let Some(o) = &self.occupations else {
            return Ok(None);
        };
        let fixed_mu = self
            .fixed_chemical_potential_ha()
            .map_err(ConfigError::Invalid)?;
        let values = [
            o.smearing_ha,
            o.smearing_ev
                .map(|v| dft_units::to_hartree(v, dft_units::EnergyUnit::ElectronVolt)),
            o.smearing_kelvin
                .map(|v| dft_units::to_hartree(v * 1.380649e-23, dft_units::EnergyUnit::Joule)),
        ];
        let count = values.iter().flatten().count();
        match o.mode.as_str() {
            "fixed" if count == 0 && o.band_cap.is_none() => Ok(None),
            "fermi_dirac" if count == 1 => {
                let theta = values.into_iter().flatten().next().unwrap();
                if !theta.is_finite() || theta <= 0.0 || o.band_cap == Some(0) {
                    return Err(ConfigError::Invalid("occupations.smearing: positive finite width and band cap required; use fixed mode for zero temperature".into()));
                }
                if fixed_mu.is_some()
                    && self.spin.as_ref().is_some_and(|s| {
                        s.total_moment.is_some() || s.n_up.is_some() || s.n_down.is_some()
                    })
                {
                    return Err(ConfigError::Invalid(
                        "occupations.chemical_potential: fixed-moment spin constraints (total_moment, n_up, n_down) are incompatible with fixed chemical potential; omit them for free-moment grand-canonical spin"
                            .into(),
                    ));
                }
                Ok(Some(theta))
            }
            "fixed" => Err(ConfigError::Invalid("occupations: fixed mode cannot carry smearing or band cap; remove them".into())),
            "fermi_dirac" => Err(ConfigError::Invalid("occupations.smearing: supply exactly one of smearing_ha, smearing_ev, smearing_kelvin".into())),
            _ => Err(ConfigError::Invalid("occupations.mode: unsupported smearing scheme; select fixed or fermi_dirac".into())),
        }
    }
    /// Band count of a Fermi-Dirac run (per spin channel and k point):
    /// `scf.nbands` when given, otherwise `occupations.band_cap`, otherwise
    /// the default cap `max(DEFAULT_FD_BAND_CAP, BandGrowth::automatic_cap(n))`
    /// for the largest channel electron target `n` (`fd_channel_target`; GB1:
    /// the fixed 32 left no empty state above n >= 32, for example 75
    /// electrons unpolarized). An explicit `band_cap` stays the documented
    /// cap: `scf.nbands` above it is rejected instead of silently replaced.
    pub fn fd_band_count(&self, channel_target: f64) -> Result<usize, ConfigError> {
        let cap = self.occupations.as_ref().and_then(|o| o.band_cap);
        match (self.scf.as_ref().and_then(|s| s.nbands), cap) {
            (Some(0), _) => Err(ConfigError::Invalid(
                "scf.nbands: Fermi-Dirac occupations need a positive band count".into(),
            )),
            (Some(n), Some(c)) if n > c => Err(ConfigError::Invalid(format!(
                "scf.nbands = {n} exceeds occupations.band_cap = {c}; raise band_cap to at least {n} or lower scf.nbands"
            ))),
            (Some(n), _) => Ok(n),
            (None, Some(c)) => Ok(c),
            (None, None) => Ok(DEFAULT_FD_BAND_CAP.max(
                dft_engine::refscf::electronic::BandGrowth::automatic_cap(channel_target),
            )),
        }
    }
    /// Largest channel electron target of a Fermi-Dirac run, as the reference
    /// driver's automatic start uses it: N/2 unpolarized, (N + |m|)/2 at a
    /// fixed moment, max(N/2, n_up, n_down) for a free-moment sector.
    pub fn fd_channel_target(&self, electrons: f64) -> Result<f64, ConfigError> {
        let half = electrons / 2.0;
        if let dft_physics::occupations::Constraint::FixedMoment(m) = self.finite_constraint() {
            return Ok((electrons + m.abs()) / 2.0);
        }
        Ok(self
            .spin_sector(electrons)?
            .map_or(half, |s| half.max(s.n_up.max(s.n_down) as f64)))
    }
    /// Reference FD band count: automatic growth from the engine's start rule
    /// up to `band_cap` (`fd_band_count`) unless `scf.nbands` is explicit,
    /// which keeps the fixed count `scf.nbands`.
    pub fn fd_band_growth(
        &self,
        finite: bool,
    ) -> Option<dft_engine::refscf::electronic::BandGrowth> {
        (finite && self.scf.as_ref().and_then(|s| s.nbands).is_none())
            .then_some(dft_engine::refscf::electronic::BandGrowth::Automatic)
    }
    pub fn finite_constraint(&self) -> dft_physics::occupations::Constraint {
        use dft_physics::occupations::Constraint;
        self.spin
            .as_ref()
            .and_then(|s| {
                s.total_moment
                    .or_else(|| s.n_up.zip(s.n_down).map(|(u, d)| u as f64 - d as f64))
            })
            .map_or(Constraint::Total, Constraint::FixedMoment)
    }
}
/// Additive fixed-sector input; magnetic seeds are provenance only.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpinConfig {
    pub mode: SpinMode,
    pub n_up: Option<usize>,
    pub n_down: Option<usize>,
    pub total_moment: Option<f64>,
    pub axis: Option<String>,
    pub axis_cartesian: Option<[f64; 3]>,
    pub initial_moment_seed: Option<f64>,
    /// Site-resolved starting magnetization per species label, mu in [-1, 1]
    /// (design 7.5; collinear reference driver only). Absent: unchanged.
    pub starting_magnetization: Option<BTreeMap<String, f64>>,
}
#[derive(Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum SpinMode {
    Unpolarized,
    Collinear,
}
/// ADR 0043: the SCF path of one run and why.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfPath {
    pub standard: Option<dft_engine::StandardProfile>,
    pub verification: dft_engine::Verification,
    /// `applied` (the single standard path) or `reference_strict`
    /// (`BAANDI_REFERENCE_STRICT=on`). Since ONEPATH-4 there is no strict
    /// fallback (`not_applicable` is no longer produced).
    pub status: &'static str,
    pub reason: Option<&'static str>,
    /// Where the standard threshold came from (None off the standard path):
    /// `user` (`scf.standard_threshold_ha`), `stress_default`
    /// (`STRESS_DEFAULT_THRESHOLD_HA`, stress or variable-cell input),
    /// `relax_force_default` (force_tol^2/3200 of a relaxation that moves
    /// atoms, when tighter than the other default; ADR 0057) or `default`
    /// (`StandardProfile::default()`).
    pub threshold_source: Option<&'static str>,
}
/// Default standard threshold, Ha, of inputs that ask for stress
/// (`output.stress`, `relax.mode = "cell"` or `"ions_cell"`) without
/// `scf.standard_threshold_ha` (ONEPATH-2, orchestrator decision 2026-11-16
/// under the adoption rule "the default must meet the accuracy class"): the
/// default 5e-9 Ha missed the 1e-7 Ha/Bohr^3 stress class on a synthetic
/// nonlocal fixture (1.3e-7), 5e-11 Ha met it on both fixtures (margin 1.6x).
/// A rule by observable, not by material; provisional until the dev08 list
/// `docs/performance/requests/onepath2-stress.md` confirms it.
pub const STRESS_DEFAULT_THRESHOLD_HA: f64 = dft_engine::StandardProfile::STRESS_THRESHOLD_HA;
/// Reason recorded when the reference switch forces the strict path.
pub const REFERENCE_STRICT_REASON: &str = crate::driver_select::STRICT;
/// Error for the removed `scf.convergence_profile` key (user decision 2026-11-16).
pub const CONVERGENCE_PROFILE_REMOVED: &str = "scf.convergence_profile was removed (user decision 2026-11-16, ADR 0043): every run uses the single standard SCF path with the fixed-point verification after convergence; set the accuracy with scf.standard_threshold_ha (default 5e-9 Ha) and the verification with scf.verify = \"fixed_point\" (default) or \"off\"; the strict path is a reference tool only (environment BAANDI_REFERENCE_STRICT=on); delete the key";
/// Error for `scf.locking = "auto"` on the standard path (ONEPATH-4).
impl Config {
    /// Path selection (ADR 0043, default flipped 2026-11-16; single path
    /// complete since ONEPATH-4). Every command (`run` in every execution mode,
    /// `relax`, `bands`, `dos`, `checkpoint`, `restart`, `explain`) uses the
    /// standard path with the fixed-point verification. The strict path is
    /// reached only through the reference switch `BAANDI_REFERENCE_STRICT=on`.
    pub fn scf_path(&self) -> Result<ScfPath, ConfigError> {
        self.scf_path_selected(crate::driver_select::preliminary(self))
    }
    /// `scf_path` with the reference switch given explicitly (`true` = the
    /// strict reference path, as under `BAANDI_REFERENCE_STRICT=on`), for
    /// in-process callers that must match a child process with the switch set.
    pub fn scf_path_with(&self, reference_strict: bool) -> Result<ScfPath, ConfigError> {
        let mut selection = crate::driver_select::preliminary(self);
        selection.driver = if reference_strict {
            crate::driver_select::Driver::StrictOracle
        } else {
            crate::driver_select::Driver::Reference
        };
        self.scf_path_selected(selection)
    }
    pub fn scf_path_selected(
        &self,
        selection: crate::driver_select::Selection,
    ) -> Result<ScfPath, ConfigError> {
        selection.validate(self)?;
        let invalid = |m: String| ConfigError::Invalid(m);
        let s = self.scf.as_ref();
        if let Some(s) = s {
            s.reject_removed_keys()?;
        }
        let verify = s.map(Scf::verify).transpose()?.flatten();
        let threshold = s.and_then(|s| s.standard_threshold_ha);
        if threshold.is_some_and(|t| !t.is_finite() || t <= 0.0) {
            return Err(invalid(
                "scf.standard_threshold_ha must be finite and positive".into(),
            ));
        }
        if selection.strict() {
            // Reference tool: the same input runs on the strict path; the
            // standard-only keys are recorded as ignored by the status.
            return Ok(ScfPath {
                standard: None,
                verification: dft_engine::Verification::Off,
                status: "reference_strict",
                reason: selection.reason,
                threshold_source: None,
            });
        }
        self.check_single_path_input()?;
        let verification = if verify == Some(false) {
            dft_engine::Verification::Off
        } else {
            dft_engine::Verification::FixedPoint
        };
        if verification == dft_engine::Verification::Off
            && (self.relax.is_some() || self.has_bomd() || self.phonon.is_some())
        {
            return Err(invalid(
                "relax, native md and phonon need forces from a passed fixed-point verification on every ionic step (ADR 0043 item 5, ONEPATH-1); remove scf.verify = \"off\"".into(),
            ));
        }
        // An explicit threshold always wins.
        let (threshold_ha, source) = match threshold {
            Some(t) => (t, "user"),
            None => self.default_standard_threshold(),
        };
        Ok(ScfPath {
            standard: Some(dft_engine::StandardProfile { threshold_ha }),
            verification,
            status: "applied",
            reason: None,
            threshold_source: Some(source),
        })
    }
    /// The input asks for stress: `output.stress` or a variable-cell
    /// relaxation (`relax.mode = "cell"` or `"ions_cell"`).
    /// Pulay assessment mode of every stress evaluation of this input.
    pub fn pulay_assessment(&self) -> dft_engine::PulayAssessmentMode {
        if self
            .output
            .as_ref()
            .is_some_and(|o| o.stress_pulay_assessment)
        {
            dft_engine::PulayAssessmentMode::CutoffScan
        } else {
            dft_engine::PulayAssessmentMode::Off
        }
    }
    /// Standard threshold, Ha, and its source when the input sets no
    /// `scf.standard_threshold_ha`: inputs that ask for stress get the stress
    /// default, everything else the class default, and a relaxation that moves
    /// atoms tightens it to the force-tied threshold when that is smaller
    /// (ADR 0057). The one rule for `scf_path` and the reference profile.
    pub fn default_standard_threshold(&self) -> (f64, &'static str) {
        let (base, source) = if self.wants_stress() {
            (STRESS_DEFAULT_THRESHOLD_HA, "stress_default")
        } else {
            (
                dft_engine::StandardProfile::default().threshold_ha,
                "default",
            )
        };
        match self.relax_force_threshold_ha() {
            Some(t) if t < base => (t, "relax_force_default"),
            _ => (base, source),
        }
    }
    /// Force-tied default threshold (ADR 0057) of a relaxation that moves
    /// atoms (`relax.mode = "ions"` or `"ions_cell"`) with a valid force
    /// tolerance; None otherwise (no relaxation, `cell` mode, or a tolerance
    /// that validation rejects later).
    pub fn relax_force_threshold_ha(&self) -> Option<f64> {
        let r = self.relax.as_ref()?;
        (r.mode != crate::relax::cell::Mode::Cell
            && r.force_tol_ha_bohr.is_finite()
            && r.force_tol_ha_bohr > 0.)
            .then(|| crate::relax::force_default_threshold_ha(r.force_tol_ha_bohr))
    }
    pub fn wants_stress(&self) -> bool {
        self.output.as_ref().is_some_and(|o| o.stress)
            || self
                .relax
                .as_ref()
                .is_some_and(|r| r.mode != crate::relax::cell::Mode::Ions)
    }
    /// Inputs the single standard path cannot run (ADR 0043 item 5). Stages
    /// ONEPATH-1 to 3 (user decisions 2026-11-16) moved forces, every
    /// relaxation mode, stress, collinear spin and Fermi-Dirac occupations onto
    /// the standard path with the verification; ONEPATH-4 turned the last
    /// input fallback, `scf.locking = "auto"`, into an input error (the
    /// locking eigensolver exists only for the strict residual Davidson).
    fn check_single_path_input(&self) -> Result<(), ConfigError> {
        self.finite_temperature()?;
        Ok(())
    }
    pub fn collinear(&self) -> bool {
        self.spin
            .as_ref()
            .is_some_and(|s| s.mode == SpinMode::Collinear)
    }
    pub fn spin_sector(
        &self,
        electrons: f64,
    ) -> Result<Option<dft_engine::collinear::SpinSector>, ConfigError> {
        let fail = |s: &str| ConfigError::Invalid(s.into());
        let Some(s) = &self.spin else { return Ok(None) };
        if s.mode == SpinMode::Unpolarized {
            if s.n_up.is_some()
                || s.n_down.is_some()
                || s.total_moment.is_some()
                || s.axis.is_some()
                || s.axis_cartesian.is_some()
                || s.initial_moment_seed.is_some()
            {
                return Err(fail(
                    "spin.mode: unpolarized input cannot carry spin-channel controls; remove them or select collinear",
                ));
            }
            return Ok(None);
        }
        if self.xc.functional.engine() == dft_engine::Functional::LdaPz {
            return Err(fail(
                "xc.spin: required polarized capability unavailable for lda-pz; select pbe or lda-pw",
            ));
        }
        // GT1 (ADR 0050): k ~ -k holds within each collinear channel; the
        // former rejection stays available as COLLINEAR_TIME_REVERSAL=off.
        if self.basis.time_reversal()
            && !dft_numerics::switches::on(dft_numerics::switches::Id::COLLINEAR_TIME_REVERSAL)
        {
            return Err(fail(
                "symmetry.operations: reduction is not valid for this model; use the full mesh with basis.ktime_reversal = false",
            ));
        }
        let finite = self.finite_temperature()?.is_some();
        let (n_up, n_down) = if finite {
            if s.n_up.is_some() != s.n_down.is_some()
                || (s.total_moment.is_some() && s.n_up.is_some())
            {
                return Err(fail(
                    "spin.constraint: competing or incomplete constraint; choose total_moment or both channel counts",
                ));
            }
            if let (Some(u), Some(d)) = (s.n_up, s.n_down)
                && u.checked_add(d)
                    .is_none_or(|n| (n as f64 - electrons).abs() > 1e-10)
            {
                return Err(fail(
                    "spin.constraint: channel counts must sum to total electrons; correct n_up/n_down",
                ));
            }
            if let dft_physics::occupations::Constraint::FixedMoment(m) = self.finite_constraint()
                && (!m.is_finite() || m.abs() >= electrons)
            {
                return Err(fail(
                    "occupations.electron_target: finite temperature requires interior spin-sector targets",
                ));
            }
            let n = electrons.round() as usize;
            (n.div_ceil(2), n / 2)
        } else {
            match (s.n_up, s.n_down, s.total_moment) {
                (Some(u), Some(d), None) => (u, d),
                (None, None, Some(m)) => {
                    let up = (electrons + m) / 2.0;
                    let down = (electrons - m) / 2.0;
                    if !m.is_finite()
                        || up < 0.0
                        || down < 0.0
                        || up >= usize::MAX as f64
                        || down >= usize::MAX as f64
                        || (up - up.round()).abs() > 1e-10
                        || (down - down.round()).abs() > 1e-10
                    {
                        return Err(fail(
                            "spin.constraint: fixed occupations require integer channel counts within capacity; correct total_moment",
                        ));
                    }
                    (up.round() as usize, down.round() as usize)
                }
                _ => {
                    return Err(fail(
                        "spin.constraint: select exactly one fixed sector; supply both n_up/n_down or total_moment",
                    ));
                }
            }
        };
        if s.axis.is_some() && s.axis_cartesian.is_some() {
            return Err(fail(
                "spin.axis: competing axis definitions; supply axis or axis_cartesian",
            ));
        }
        let axis_cartesian = match s.axis.as_deref() {
            None => s.axis_cartesian.unwrap_or([0.0, 0.0, 1.0]),
            Some("x") => [1.0, 0.0, 0.0],
            Some("y") => [0.0, 1.0, 0.0],
            Some("z") => [0.0, 0.0, 1.0],
            _ => return Err(fail("spin.axis: unsupported label; select x, y or z")),
        };
        let sector = dft_engine::collinear::SpinSector {
            n_up,
            n_down,
            axis_cartesian,
            initial_moment_seed: s.initial_moment_seed,
        };
        sector
            .validate(electrons)
            .map_err(|e| fail(&e.to_string()))?;
        Ok(Some(sector))
    }
}
/// Optional SCF controls; omitted fields use engine defaults.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scf {
    /// Optional reference selector, accepted as a no-op.
    pub driver: Option<String>,
    /// Reference-driver-only screening: plain (default) or tf.
    pub reference_preconditioning: Option<String>,
    pub start_wavefunctions: Option<String>,
    pub start_density: Option<String>,
    pub gamma_real: Option<String>,
    /// Removed key (user decision 2026-11-16): kept only so that an input that
    /// still names it fails with `CONVERGENCE_PROFILE_REMOVED` instead of a
    /// generic unknown-field error.
    #[serde(rename = "convergence_profile")]
    pub removed_convergence_profile: Option<toml::Value>,
    /// Threshold of the standard stop rule in Ha (default 5e-9 Ha, ADR 0035).
    pub standard_threshold_ha: Option<f64>,
    /// ADR 0043: "fixed_point" (default) or "off".
    pub verify: Option<String>,
    pub threads: Option<usize>,
    pub max_iterations: Option<i64>,
    pub mixing: Option<String>,
    /// Original reference-only spelling before the shared preflight adapter.
    #[serde(skip)]
    pub reference_mixing_input: Option<String>,
    pub mixing_beta: Option<f64>,
    pub mixing_history: Option<usize>,
    pub nbands: Option<usize>,
    pub extra_bands: Option<usize>,
    pub seed: Option<u64>,
    /// Oracle compatibility pin: "off" keeps the full-cutoff cold start;
    /// omission keeps the historical fixed-default ladder. Other values reject.
    pub cutoff_ladder: Option<String>,
}
impl Scf {
    pub fn start_density(&self) -> Result<dft_engine::StartDensity, ConfigError> {
        match self.start_density.as_deref().unwrap_or("uniform") {
            "uniform" if self.start_density.is_none() => Ok(dft_engine::StartDensity::Uniform),
            "atomic" => Ok(dft_engine::StartDensity::Atomic),
            _ => Err(ConfigError::Invalid(
                "unknown scf.start_density value; expected atomic".into(),
            )),
        }
    }
    pub fn start_wavefunctions(&self) -> Result<dft_engine::StartWavefunctions, ConfigError> {
        match self.start_wavefunctions.as_deref().unwrap_or("atomic") {
            "atomic" => Ok(dft_engine::StartWavefunctions::Atomic),
            _ => Err(ConfigError::Invalid(
                "unknown scf.start_wavefunctions value; expected atomic".into(),
            )),
        }
    }
    pub fn gamma_real(&self) -> Result<dft_engine::GammaReal, ConfigError> {
        match self.gamma_real.as_deref().unwrap_or("auto") {
            "off" => Ok(dft_engine::GammaReal::Off),
            "auto" => Ok(dft_engine::GammaReal::Auto),
            "on" => Ok(dft_engine::GammaReal::On),
            _ => Err(ConfigError::Invalid(
                "scf.gamma_real must be off, auto or on".into(),
            )),
        }
    }

    /// Reject removed keys and check the standard-path controls' syntax. The
    /// path itself is chosen by `Config::scf_path`.
    pub fn reject_removed_keys(&self) -> Result<(), ConfigError> {
        if self.removed_convergence_profile.is_some() {
            return Err(ConfigError::Invalid(CONVERGENCE_PROFILE_REMOVED.into()));
        }
        Ok(())
    }
    /// `scf.verify`: Some(true) = fixed_point, Some(false) = off, None = default.
    pub fn verify(&self) -> Result<Option<bool>, ConfigError> {
        match self.verify.as_deref() {
            None => Ok(None),
            Some("fixed_point") => Ok(Some(true)),
            Some("off") => Ok(Some(false)),
            Some(_) => Err(ConfigError::Invalid(
                "scf.verify must be fixed_point or off".into(),
            )),
        }
    }
    /// Mixing strategy for the strict oracle; reference mixing is resolved separately.
    pub fn mixing_strategy(&self) -> Result<dft_engine::Mixing, ConfigError> {
        let invalid = |message: &str| ConfigError::Invalid(message.into());
        let beta = self.mixing_beta.unwrap_or(0.3);
        let history = self.mixing_history.unwrap_or(6);
        if !beta.is_finite() || beta <= 0.0 {
            return Err(invalid("mixing_beta must be finite and positive"));
        }
        if history == 0 || history.checked_add(1).is_none() {
            return Err(invalid("mixing_history must be positive and representable"));
        }
        let method = self.mixing.as_deref().unwrap_or("pulay");
        match method {
            "pulay" | "broyden" | "plain" => Ok(dft_engine::Mixing::Pulay { beta, history }),
            _ => Err(invalid(
                "unknown scf.mixing value; expected plain, broyden or pulay",
            )),
        }
    }
}
/// `[dispersion]` (ADR 0048). Damping parameters are dimensionless except
/// `a2` (Bohr); absent parameters come from the library's set for the run's
/// functional. `library` is used as given (absolute, or relative to the working
/// directory); without it `BAANDI_DFTD3_LIB`, then the platform default name.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dispersion {
    pub method: String,
    pub s6: Option<f64>,
    pub s8: Option<f64>,
    pub s9: Option<f64>,
    pub a1: Option<f64>,
    pub a2: Option<f64>,
    pub rs6: Option<f64>,
    pub rs8: Option<f64>,
    pub alpha6: Option<f64>,
    pub library: Option<PathBuf>,
}

/// `[solvation]` (Track B Phase B1, ADR 0061): implicit continuum solvation
/// (generalized Poisson / linearized Poisson-Boltzmann). Absent = zero
/// solvation work and byte-identical pure-PW behavior.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solvation {
    pub model: Option<String>,
    pub epsilon_bulk: Option<f64>,
    pub nc_bohr3: Option<f64>,
    pub sigma: Option<f64>,
    pub rho_min_bohr3: Option<f64>,
    pub rho_max_bohr3: Option<f64>,
    pub log_epsilon: Option<bool>,
    pub kappa_inv_bohr: Option<f64>,
    pub tau_ha_bohr2: Option<f64>,
    pub beta_ha_bohr3: Option<f64>,
    pub solver: Option<String>,
    pub tolerance: Option<f64>,
    pub max_iterations: Option<usize>,
    pub warm_start: Option<bool>,
    pub adaptive_tolerance: Option<bool>,
    pub ionic_width_bohr: Option<f64>,
}

impl Solvation {
    pub fn to_engine_config(&self) -> Result<dft_engine::SolvationConfig, String> {
        use dft_physics::solvation::{CavityModel, SolvationParams, SolverConfig, SolverKind};
        let defaults = dft_engine::SolvationConfig::default();
        let model = self.model.as_deref().unwrap_or("vaspsol");
        let mut params = match model {
            "vaspsol" => {
                if self.rho_min_bohr3.is_some()
                    || self.rho_max_bohr3.is_some()
                    || self.log_epsilon.is_some()
                {
                    return Err(
                        "solvation.rho_min_bohr3, rho_max_bohr3, and log_epsilon are SCCS-only keys and cannot be used with model = \"vaspsol\""
                            .into(),
                    );
                }
                let mut p = SolvationParams::vaspsol_water();
                let CavityModel::VaspSol { nc_bohr3, sigma } = p.cavity else {
                    unreachable!();
                };
                p.cavity = CavityModel::VaspSol {
                    nc_bohr3: self.nc_bohr3.unwrap_or(nc_bohr3),
                    sigma: self.sigma.unwrap_or(sigma),
                };
                p
            }
            "sccs" => {
                if self.nc_bohr3.is_some() || self.sigma.is_some() {
                    return Err(
                        "solvation.nc_bohr3 and sigma are VASPsol-only keys and cannot be used with model = \"sccs\""
                            .into(),
                    );
                }
                let mut p = SolvationParams::sccs_water();
                let CavityModel::Sccs {
                    rho_min_bohr3,
                    rho_max_bohr3,
                    log_epsilon,
                } = p.cavity
                else {
                    unreachable!();
                };
                p.cavity = CavityModel::Sccs {
                    rho_min_bohr3: self.rho_min_bohr3.unwrap_or(rho_min_bohr3),
                    rho_max_bohr3: self.rho_max_bohr3.unwrap_or(rho_max_bohr3),
                    log_epsilon: self.log_epsilon.unwrap_or(log_epsilon),
                };
                p
            }
            other => {
                return Err(format!(
                    "unknown solvation.model {other:?}; expected \"vaspsol\" or \"sccs\""
                ));
            }
        };
        if let Some(eps) = self.epsilon_bulk {
            params.epsilon_bulk = eps;
        }
        if let Some(kappa) = self.kappa_inv_bohr {
            params.kappa_inv_bohr = kappa;
        }
        if let Some(tau) = self.tau_ha_bohr2 {
            params.tau_ha_bohr2 = tau;
        }
        if let Some(beta) = self.beta_ha_bohr3 {
            params.beta_ha_bohr3 = beta;
        }
        let kind = match self.solver.as_deref().unwrap_or("direct_pcg") {
            "direct_pcg" => SolverKind::DirectPcg,
            "fisicaro_pcg" => SolverKind::FisicaroPcg,
            other => {
                return Err(format!(
                    "unknown solvation.solver {other:?}; expected \"direct_pcg\" or \"fisicaro_pcg\""
                ));
            }
        };
        let cfg = dft_engine::SolvationConfig {
            params,
            solver: SolverConfig {
                kind,
                tolerance: self.tolerance.unwrap_or(defaults.solver.tolerance),
                max_iterations: self
                    .max_iterations
                    .unwrap_or(defaults.solver.max_iterations),
                diis_history: defaults.solver.diis_history,
                warm_start: self.warm_start.unwrap_or(defaults.solver.warm_start),
            },
            ionic_width_bohr: self.ionic_width_bohr.unwrap_or(defaults.ionic_width_bohr),
            adaptive_tolerance: self
                .adaptive_tolerance
                .unwrap_or(defaults.adaptive_tolerance),
        };
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// `[embedding]` (Track C, ADR 0064): electrostatic QM/MM point/Gaussian
/// charges and/or DFT-CES(2) 3D grid coupling (`rho_mm_cube`, `v_pauli_cube`).
/// Absent = zero embedding work and byte-identical pure-PW behavior.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Embedding {
    #[serde(default)]
    pub mm_charges: Vec<MmChargeInput>,
    pub rho_mm_cube: Option<String>,
    pub v_pauli_cube: Option<String>,
    pub ewald_eta: Option<f64>,
    pub ewald_tail_target: Option<f64>,
}

/// One classical MM charge site in `[embedding].mm_charges`.
/// `fractional` and `cartesian_bohr` are mutually exclusive (exactly one must
/// be provided). `sigma_bohr` defaults to `0.0` (point charge).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MmChargeInput {
    pub charge_e: f64,
    pub fractional: Option<[f64; 3]>,
    pub cartesian_bohr: Option<[f64; 3]>,
    pub sigma_bohr: Option<f64>,
}

impl Embedding {
    pub fn validate(&self) -> Result<(), String> {
        if self.mm_charges.is_empty() && self.rho_mm_cube.is_none() && self.v_pauli_cube.is_none() {
            return Err(
                "empty [embedding] table: specify at least one of mm_charges, rho_mm_cube, or v_pauli_cube"
                    .into(),
            );
        }
        for (idx, site) in self.mm_charges.iter().enumerate() {
            if !site.charge_e.is_finite() {
                return Err(format!("mm_charges[{idx}].charge_e must be finite"));
            }
            match (site.fractional, site.cartesian_bohr) {
                (Some(f), None) => {
                    if f.iter().any(|x| !x.is_finite()) {
                        return Err(format!("mm_charges[{idx}].fractional must be finite"));
                    }
                }
                (None, Some(c)) => {
                    if c.iter().any(|x| !x.is_finite()) {
                        return Err(format!("mm_charges[{idx}].cartesian_bohr must be finite"));
                    }
                }
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "mm_charges[{idx}]: fractional and cartesian_bohr are mutually exclusive"
                    ));
                }
                (None, None) => {
                    return Err(format!(
                        "mm_charges[{idx}]: specify exactly one of fractional or cartesian_bohr"
                    ));
                }
            }
            let sigma = site.sigma_bohr.unwrap_or(0.0);
            if !sigma.is_finite() || sigma < 0.0 {
                return Err(format!(
                    "mm_charges[{idx}].sigma_bohr must be finite and >= 0.0"
                ));
            }
        }
        if let Some(p) = &self.rho_mm_cube
            && p.trim().is_empty()
        {
            return Err("rho_mm_cube path must be nonempty".into());
        }
        if let Some(p) = &self.v_pauli_cube
            && p.trim().is_empty()
        {
            return Err("v_pauli_cube path must be nonempty".into());
        }
        if let Some(eta) = self.ewald_eta
            && (!eta.is_finite() || eta <= 0.0)
        {
            return Err("ewald_eta must be finite and > 0.0".into());
        }
        if let Some(target) = self.ewald_tail_target
            && (!target.is_finite() || target <= 0.0 || target >= 1.0)
        {
            return Err("ewald_tail_target must be finite and in (0, 1)".into());
        }
        Ok(())
    }
}

impl Config {
    /// Resolve the exact FFT grid dimensions used by `refstart` across all
    /// configured k-points (identical to `prepared.grid.dims()` for Gamma-only
    /// or explicit `basis.fft_grid`).
    pub fn resolved_fft_grid_dims(
        &self,
        prepared: &PreparedInput,
    ) -> Result<[usize; 3], ConfigError> {
        let mut dims = prepared.grid.dims();
        if self.basis.fft_grid.is_none() {
            for k in self.resolved_points()? {
                if k.fractional != [0.0; 3] {
                    let b = PlaneWaveBasis::at_k(
                        &prepared.cell,
                        prepared.wavefunctions.cutoff(),
                        k.fractional,
                    )?;
                    let d = FftGridSpec::new(&b, &prepared.density, None)?.dims();
                    for axis in 0..3 {
                        dims[axis] = dims[axis].max(d[axis]);
                    }
                }
            }
        }
        Ok(dims)
    }

    /// Build and strictly validate the engine-level [`dft_engine::EmbeddingConfig`],
    /// resolving any relative `.cube` paths against `base_dir`.
    pub fn build_engine_embedding(
        &self,
        cell: &Cell,
        dims: [usize; 3],
        base_dir: &std::path::Path,
    ) -> Result<Option<dft_engine::EmbeddingConfig>, String> {
        let Some(emb) = &self.embedding else {
            return Ok(None);
        };
        emb.validate()?;
        let mut mm_charges = Vec::with_capacity(emb.mm_charges.len());
        for (idx, site) in emb.mm_charges.iter().enumerate() {
            let fractional_position = match (site.fractional, site.cartesian_bohr) {
                (Some(f), None) => f,
                (None, Some(c)) => cell.cartesian_bohr_to_fractional(c),
                _ => {
                    return Err(format!(
                        "mm_charges[{idx}]: specify exactly one of fractional or cartesian_bohr"
                    ));
                }
            };
            mm_charges.push(dft_engine::MmCharge {
                charge_e: site.charge_e,
                fractional_position,
                sigma_bohr: site.sigma_bohr.unwrap_or(0.0),
            });
        }
        let rho_mm = emb
            .rho_mm_cube
            .as_deref()
            .map(|p| crate::run::volumetric_out::read_cube(&base_dir.join(p), cell, dims))
            .transpose()?;
        let v_pauli = emb
            .v_pauli_cube
            .as_deref()
            .map(|p| crate::run::volumetric_out::read_cube(&base_dir.join(p), cell, dims))
            .transpose()?;
        let ces_grid = match (rho_mm, v_pauli) {
            (Some(rho_mm_e_per_bohr3), v_pauli_ha) => Some(dft_engine::CesGridInput {
                dims,
                rho_mm_e_per_bohr3,
                v_pauli_ha,
            }),
            (None, Some(v_pauli_ha)) => {
                let n = dims
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| "embedding grid size overflow".to_owned())?;
                Some(dft_engine::CesGridInput {
                    dims,
                    rho_mm_e_per_bohr3: vec![0.0; n],
                    v_pauli_ha: Some(v_pauli_ha),
                })
            }
            (None, None) => None,
        };
        let cfg = dft_engine::EmbeddingConfig {
            mm_charges,
            ces_grid,
            ewald_eta: emb.ewald_eta,
            ewald_tail_target: emb
                .ewald_tail_target
                .unwrap_or(dft_physics::embedding::DEFAULT_EWALD_TAIL_TARGET),
        };
        cfg.validate(dims).map_err(|e| e.to_string())?;
        Ok(Some(cfg))
    }
}

/// Analytic Gaussian shell specification for `[mixed_basis]` when
/// `enrichment = "contracted_gaussian"` (ADR 0065).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianShellConfig {
    pub species: String,
    pub l: usize,
    pub alpha_bohr_inv2: f64,
}

/// Opt-in Track A PW + AO mixed-basis solver configuration (`[mixed_basis]`,
/// ADR 0065). Absent = pure-PW execution with zero overhead.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixedBasis {
    pub ecutaug_ry: f64,
    pub enrichment: Option<String>,
    pub overlap_threshold: Option<f64>,
    pub truncation_force_policy: Option<String>,
    pub dense_solver_max_dim: Option<usize>,
    pub species: Option<Vec<String>>,
    pub gaussian_shells: Option<Vec<GaussianShellConfig>>,
}

impl MixedBasis {
    pub fn validate(&self, ecutwfc_ry: f64) -> Result<(), String> {
        self.to_engine_config(ecutwfc_ry).map(|_| ())
    }

    pub fn to_engine_config(
        &self,
        ecutwfc_ry: f64,
    ) -> Result<dft_engine::MixedBasisConfig, String> {
        if !ecutwfc_ry.is_finite() || ecutwfc_ry <= 0.0 {
            return Err("basis.ecutwfc_ry must be finite and positive".into());
        }
        if !self.ecutaug_ry.is_finite() || self.ecutaug_ry <= ecutwfc_ry {
            return Err(format!(
                "ecutaug_ry ({}) must be finite and strictly greater than basis.ecutwfc_ry ({})",
                self.ecutaug_ry, ecutwfc_ry
            ));
        }
        let enrichment = match self.enrichment.as_deref().unwrap_or("pswfc") {
            "pswfc" => {
                if self.gaussian_shells.is_some() {
                    return Err(
                        "gaussian_shells is only allowed when enrichment = \"contracted_gaussian\""
                            .into(),
                    );
                }
                dft_engine::AoEnrichmentMode::Pswfc
            }
            "pswfc_radial_deriv" => {
                if self.gaussian_shells.is_some() {
                    return Err(
                        "gaussian_shells is only allowed when enrichment = \"contracted_gaussian\""
                            .into(),
                    );
                }
                dft_engine::AoEnrichmentMode::PswfcRadialDeriv
            }
            "contracted_gaussian" => {
                let Some(shells) = &self.gaussian_shells else {
                    return Err(
                        "gaussian_shells is required and must be non-empty when enrichment = \"contracted_gaussian\""
                            .into(),
                    );
                };
                if shells.is_empty() {
                    return Err(
                        "gaussian_shells must be non-empty when enrichment = \"contracted_gaussian\""
                            .into(),
                    );
                }
                let specs = shells
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| {
                        if s.species.trim().is_empty() {
                            return Err(format!(
                                "gaussian_shells[{idx}].species must be non-empty"
                            ));
                        }
                        if s.l > 3 {
                            return Err(format!(
                                "gaussian_shells[{idx}].l ({}) exceeds maximum supported l=3",
                                s.l
                            ));
                        }
                        if !s.alpha_bohr_inv2.is_finite() || s.alpha_bohr_inv2 <= 0.0 {
                            return Err(format!(
                                "gaussian_shells[{idx}].alpha_bohr_inv2 ({}) must be finite and positive",
                                s.alpha_bohr_inv2
                            ));
                        }
                        Ok(dft_engine::GaussianShellSpec {
                            species: s.species.clone(),
                            l: s.l,
                            alpha_bohr_inv2: s.alpha_bohr_inv2,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                dft_engine::AoEnrichmentMode::ContractedGaussian(specs)
            }
            other => {
                return Err(format!(
                    "unknown enrichment {other:?}; expected \"pswfc\", \"pswfc_radial_deriv\", or \"contracted_gaussian\""
                ));
            }
        };
        let overlap_threshold = self.overlap_threshold.unwrap_or(1e-10);
        if !overlap_threshold.is_finite() || overlap_threshold <= 0.0 || overlap_threshold >= 1.0 {
            return Err(format!(
                "overlap_threshold ({overlap_threshold}) must be finite and in (0, 1)"
            ));
        }
        let truncation_force_policy = match self
            .truncation_force_policy
            .as_deref()
            .unwrap_or("fail_closed")
        {
            "fail_closed" => dft_engine::TruncationForcePolicy::FailClosed,
            "exact_daleckii_krein" => dft_engine::TruncationForcePolicy::ExactDaleckiiKrein,
            other => {
                return Err(format!(
                    "unknown truncation_force_policy {other:?}; expected \"fail_closed\" or \"exact_daleckii_krein\""
                ));
            }
        };
        let dense_solver_max_dim = self.dense_solver_max_dim.unwrap_or(768);
        if let Some(species) = &self.species {
            for (idx, sp) in species.iter().enumerate() {
                if sp.trim().is_empty() {
                    return Err(format!("species[{idx}] must be non-empty"));
                }
            }
        }
        let cfg = dft_engine::MixedBasisConfig {
            ecut_aug_ha: self.ecutaug_ry * 0.5,
            enrichment,
            overlap_threshold,
            truncation_force_policy,
            dense_solver_max_dim,
            species_filter: self.species.clone(),
        };
        cfg.validate(ecutwfc_ry * 0.5).map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// `[md]`: molecular dynamics configuration (`[md.lammps]` for `baandi ces`,
/// `[md.bomd]` for native fixed-cell Born-Oppenheimer MD `baandi md`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MdConfig {
    pub lammps: Option<LammpsMdConfig>,
    pub bomd: Option<crate::md::BomdConfig>,
}

/// `[md.lammps]` (ADR 0068): LAMMPS shared-library path, script, units, and sampling settings.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LammpsMdConfig {
    /// Explicit path to `liblammps.{dylib,so}` (highest precedence; relative to input file dir).
    pub library_path: Option<String>,
    /// LAMMPS setup script run before the `fix external` MD loop (relative to input file dir).
    pub input_script: Option<String>,
    /// LAMMPS unit system (`"real"`, `"metal"`, or `"electron"`).
    pub units: LammpsUnitsInput,
    /// Required LAMMPS MPI mode (`"auto"`, `"serial"`, or `"mpi"`).
    pub mpi_mode: LammpsMpiModeInput,
    /// Working directory used when LAMMPS executes `input_script` (`"cwd"` default, or `"script_dir"`).
    pub working_dir: LammpsWorkingDirInput,
    /// LAMMPS session lifecycle across outer CES iterations (`"fresh"` default, or opt-in `"reuse_reset"`).
    pub session_mode: LammpsSessionModeInput,
    /// `fix external pf/callback` identifier declared in `input_script` (default `"ces_ext"`).
    pub fix_id: String,
    /// Equilibration steps with QM forces applied before accumulating MM grids.
    pub equil_steps: u64,
    /// Production MD steps over which MM charge and Pauli grids are averaged.
    pub average_steps: u64,
    /// Sampling cadence in timesteps during `average_steps` (`>= 1`).
    pub sample_interval: u64,
    /// Supercell replication factor dividing accumulated MM densities (`>= 1`).
    pub supercell_factor: usize,
    /// Map from 1-based LAMMPS atom type ID string (e.g. `"1"`) to chemical symbol (e.g. `"O"`).
    pub species_types: BTreeMap<String, String>,
    /// Optional TIP4P virtual M-site geometry for rigid 4-site water models (TIP4P/2005, TIP4P-Ew).
    pub tip4p: Option<Tip4pMdConfig>,
}

/// `[md.lammps.tip4p]` (ADR 0068): TIP4P virtual M-site parameters in Bohr / degrees.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tip4pMdConfig {
    /// 1-based LAMMPS atom type ID of TIP4P oxygen atoms.
    pub oxygen_type: i32,
    /// 1-based LAMMPS atom type ID of TIP4P hydrogen atoms (bonded at IDs `O+1`, `O+2`).
    pub hydrogen_type: i32,
    /// O–H bond length in Bohr (TIP4P/2005 default: `0.9572 A = 1.808846 Bohr`).
    #[serde(default = "default_tip4p_bond_bohr")]
    pub bond_length_bohr: f64,
    /// H–O–H bond angle in degrees (default `104.52`).
    #[serde(default = "default_tip4p_angle_deg")]
    pub angle_deg: f64,
    /// O–M virtual site distance in Bohr (TIP4P/2005: `0.1546 A = 0.292152 Bohr`; TIP4P-Ew: `0.125 A = 0.236216 Bohr`).
    #[serde(default = "default_tip4p_om_bohr")]
    pub om_distance_bohr: f64,
}

fn default_tip4p_bond_bohr() -> f64 {
    0.9572 / 0.529_177_210_903
}
fn default_tip4p_angle_deg() -> f64 {
    104.52
}
fn default_tip4p_om_bohr() -> f64 {
    0.1546 / 0.529_177_210_903
}

impl Default for LammpsMdConfig {
    fn default() -> Self {
        Self {
            library_path: None,
            input_script: None,
            units: LammpsUnitsInput::Real,
            mpi_mode: LammpsMpiModeInput::Auto,
            working_dir: LammpsWorkingDirInput::Cwd,
            session_mode: LammpsSessionModeInput::Fresh,
            fix_id: "ces_ext".into(),
            equil_steps: 0,
            average_steps: 100,
            sample_interval: 1,
            supercell_factor: 1,
            species_types: BTreeMap::new(),
            tip4p: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LammpsUnitsInput {
    #[default]
    Real,
    Metal,
    Electron,
}

impl LammpsUnitsInput {
    pub fn to_lammps_units(self) -> dft_lammps::LammpsUnitSystem {
        match self {
            Self::Real => dft_lammps::LammpsUnitSystem::Real,
            Self::Metal => dft_lammps::LammpsUnitSystem::Metal,
            Self::Electron => dft_lammps::LammpsUnitSystem::Electron,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LammpsMpiModeInput {
    #[default]
    Auto,
    Serial,
    Mpi,
}

impl LammpsMpiModeInput {
    pub fn to_requested_mpi(self) -> dft_lammps::RequestedMpiMode {
        match self {
            Self::Auto => dft_lammps::RequestedMpiMode::Auto,
            Self::Serial => dft_lammps::RequestedMpiMode::Serial,
            Self::Mpi => dft_lammps::RequestedMpiMode::Mpi,
        }
    }
}

/// `[md.lammps].working_dir`: working directory used when LAMMPS executes `input_script`
/// and resolves relative script directives (e.g. `read_data`).
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LammpsWorkingDirInput {
    /// Default (preserves existing behavior): run LAMMPS in the caller's working directory
    /// where `baandi ces` was invoked.
    #[default]
    Cwd,
    /// Explicitly switch LAMMPS's working directory to `input_script`'s parent directory
    /// while keeping `--output-dir` anchored to the caller's working directory.
    ScriptDir,
}

impl LammpsWorkingDirInput {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cwd => "cwd",
            Self::ScriptDir => "script_dir",
        }
    }
}

/// `[md.lammps].session_mode`: LAMMPS session lifecycle across outer CES iterations.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LammpsSessionModeInput {
    /// Default: open a fresh `LammpsSession` on every outer CES iteration (isolates all
    /// LAMMPS script variables, PRNG state, fixes, and thermostats).
    #[default]
    Fresh,
    /// Explicit opt-in: reuse one `LammpsSession` via LAMMPS `clear` + cached script replay,
    /// guarded by both static lexical/nested-command auditing and a live `info variables`
    /// runtime variable-table check (never mixes warm MD continuation into reset).
    ReuseReset,
}

impl MdConfig {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(lmp) = &self.lammps {
            if let Some(p) = &lmp.library_path
                && p.trim().is_empty()
            {
                return Err("md.lammps.library_path must be nonempty".into());
            }
            if let Some(s) = &lmp.input_script
                && s.trim().is_empty()
            {
                return Err("md.lammps.input_script must be nonempty".into());
            }
            if lmp.working_dir == LammpsWorkingDirInput::ScriptDir && lmp.input_script.is_none() {
                return Err(
                    "md.lammps.working_dir = \"script_dir\" requires [md.lammps].input_script"
                        .into(),
                );
            }
            if lmp.session_mode == LammpsSessionModeInput::ReuseReset && lmp.input_script.is_none()
            {
                return Err(
                    "md.lammps.session_mode = \"reuse_reset\" requires [md.lammps].input_script"
                        .into(),
                );
            }
            if lmp.session_mode == LammpsSessionModeInput::ReuseReset
                && lmp.mpi_mode == LammpsMpiModeInput::Mpi
            {
                return Err(
                    "md.lammps.session_mode = \"reuse_reset\" is currently restricted to serial \
                     liblammps (mpi_mode = \"serial\"); MPI session reuse is disabled until \
                     multi-rank MPI reuse parity and single-rank failure collective termination \
                     are verified (use default session_mode = \"fresh\")"
                        .into(),
                );
            }
            if lmp.fix_id.trim().is_empty() {
                return Err("md.lammps.fix_id must be nonempty".into());
            }
            if lmp.average_steps == 0 {
                return Err("md.lammps.average_steps must be >= 1".into());
            }
            if lmp.sample_interval == 0 {
                return Err("md.lammps.sample_interval must be >= 1".into());
            }
            if lmp.supercell_factor == 0 {
                return Err("md.lammps.supercell_factor must be >= 1".into());
            }
            for (k, v) in &lmp.species_types {
                if k.parse::<i32>().ok().is_none_or(|id| id <= 0) {
                    return Err(format!(
                        "md.lammps.species_types key '{k}' must be a positive integer LAMMPS atom type"
                    ));
                }
                if v.trim().is_empty() {
                    return Err(format!(
                        "md.lammps.species_types['{k}'] symbol must be nonempty"
                    ));
                }
            }
            if let Some(t) = &lmp.tip4p {
                if t.oxygen_type <= 0 || t.hydrogen_type <= 0 || t.oxygen_type == t.hydrogen_type {
                    return Err(
                        "md.lammps.tip4p oxygen_type and hydrogen_type must be distinct positive integers"
                            .into(),
                    );
                }
                let g = dft_physics::ces::Tip4pGeometry {
                    bond_length_bohr: t.bond_length_bohr,
                    angle_deg: t.angle_deg,
                    om_distance_bohr: t.om_distance_bohr,
                };
                g.validate().map_err(|e| format!("md.lammps.tip4p: {e}"))?;
            }
        }
        Ok(())
    }
}

/// `[ces]` (ADR 0068): DFT-CES / DFT-CES2 outer self-consistent loop settings.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CesQmParallel {
    #[default]
    Root,
    Collective,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CesConfig {
    pub qm_parallel: CesQmParallel,
    pub mode: CesModeInput,
    pub max_iterations: usize,
    pub energy_tol_ha: f64,
    pub density_tol: f64,
    pub mixing_beta: f64,
    pub charge_smearing_bohr: f64,
    pub enable_induction: bool,
    /// Optional slab dipole correction (`dipc2`) along axis 0/1/2 at `position_frac in (0, 1)`.
    pub dipole_correction: Option<CesDipoleCorrectionConfig>,
    /// Optional QM–MM Becke–Johnson damped `C6` dispersion pair table (`bjdisp`).
    pub bj_dispersion: Vec<BjDispersionPairInput>,
    /// Optional QM ionic relaxation inside CES outer iterations (`iter >= 1`, requires `[relax]`).
    pub qm_relax: bool,
    pub pauli_species: Vec<PauliSpeciesInput>,
}

/// `[ces.dipole_correction]` (ADR 0068): slab dipole correction sheet on `<rho_MM>`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CesDipoleCorrectionConfig {
    /// Zero-based lattice axis normal to the slab (`0 = x`, `1 = y`, `2 = z`).
    pub axis: usize,
    /// Fractional plane position in `(0, 1)` where the neutralizing dipole sheet is placed (e.g. `0.85`).
    pub position_frac: f64,
}

/// One QM–MM Becke–Johnson damped `C6` dispersion pair in `[ces].bj_dispersion`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BjDispersionPairInput {
    pub qm_species: String,
    pub mm_type: i32,
    /// Dispersion coefficient `C6` in atomic units (`Ha * Bohr^6`, `>= 0`).
    pub c6_au: f64,
    /// Becke–Johnson damping radius `R0` in Bohr (`> 0`).
    pub r0_bohr: f64,
    /// Real-space cutoff in Bohr (`> 0`; default `28.34589 Bohr` = `15 Angstrom`).
    #[serde(default = "default_bj_cutoff_bohr")]
    pub cutoff_bohr: f64,
    /// Shift energy to zero at `cutoff_bohr` (default `true`).
    #[serde(default = "default_true")]
    pub shift_cutoff: bool,
}

fn default_bj_cutoff_bohr() -> f64 {
    15.0 / 0.529_177_210_903
}
fn default_true() -> bool {
    true
}

impl Default for CesConfig {
    fn default() -> Self {
        Self {
            mode: CesModeInput::DftCes2,
            qm_parallel: CesQmParallel::Root,
            max_iterations: 6,
            energy_tol_ha: 1.6e-4,
            density_tol: 1.0e-4,
            mixing_beta: 1.0,
            charge_smearing_bohr: 0.0,
            enable_induction: true,
            dipole_correction: None,
            bj_dispersion: Vec::new(),
            qm_relax: false,
            pauli_species: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum CesModeInput {
    DftCes,
    #[default]
    DftCes2,
}

impl CesModeInput {
    pub fn to_physics_mode(self) -> dft_physics::ces::CesMode {
        match self {
            Self::DftCes => dft_physics::ces::CesMode::DftCes,
            Self::DftCes2 => dft_physics::ces::CesMode::DftCes2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::DftCes => "dft-ces",
            Self::DftCes2 => "dft-ces2",
        }
    }
}

/// Optional species override in `[ces].pauli_species`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliSpeciesInput {
    pub symbol: String,
    pub repulsion_a_au: f64,
    pub polarizability_alpha_bohr3: f64,
}

impl CesConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_iterations == 0 {
            return Err("ces.max_iterations must be >= 1".into());
        }
        if !self.energy_tol_ha.is_finite() || self.energy_tol_ha <= 0.0 {
            return Err("ces.energy_tol_ha must be finite and > 0.0".into());
        }
        if !self.density_tol.is_finite() || self.density_tol <= 0.0 {
            return Err("ces.density_tol must be finite and > 0.0".into());
        }
        if !self.mixing_beta.is_finite() || self.mixing_beta <= 0.0 || self.mixing_beta > 1.0 {
            return Err("ces.mixing_beta must be finite and in (0, 1]".into());
        }
        if !self.charge_smearing_bohr.is_finite() || self.charge_smearing_bohr < 0.0 {
            return Err("ces.charge_smearing_bohr must be finite and >= 0.0".into());
        }
        for (idx, sp) in self.pauli_species.iter().enumerate() {
            let p = dft_physics::ces::PauliSpeciesParams {
                symbol: sp.symbol.clone(),
                repulsion_a_ha_bohr3: sp.repulsion_a_au,
                polarizability_alpha_bohr3: sp.polarizability_alpha_bohr3,
            };
            p.validate()
                .map_err(|e| format!("ces.pauli_species[{idx}]: {e}"))?;
        }
        if let Some(dc) = &self.dipole_correction {
            if dc.axis > 2 {
                return Err("ces.dipole_correction.axis must be 0 (x), 1 (y), or 2 (z)".into());
            }
            if !dc.position_frac.is_finite() || dc.position_frac <= 0.0 || dc.position_frac >= 1.0 {
                return Err(
                    "ces.dipole_correction.position_frac must be finite and in (0, 1)".into(),
                );
            }
        }
        for (idx, bj) in self.bj_dispersion.iter().enumerate() {
            if bj.qm_species.trim().is_empty() {
                return Err(format!(
                    "ces.bj_dispersion[{idx}].qm_species must be nonempty"
                ));
            }
            if bj.mm_type <= 0 {
                return Err(format!(
                    "ces.bj_dispersion[{idx}].mm_type must be a positive integer LAMMPS atom type"
                ));
            }
            let pair = dft_physics::ces::BjDispersionPair {
                c6_ha_bohr6: bj.c6_au,
                r0_bohr: bj.r0_bohr,
                cutoff_bohr: bj.cutoff_bohr,
                shift_cutoff: bj.shift_cutoff,
            };
            pair.validate()
                .map_err(|e| format!("ces.bj_dispersion[{idx}]: {e}"))?;
        }
        Ok(())
    }
}

/// Output paths resolve against the process working directory.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    #[serde(default)]
    pub forces: bool,
    #[serde(default)]
    pub stress: bool,
    /// PULAY-OPTIN (2026-11-26): run the isotropic cutoff-derivative Pulay
    /// assessment of the stress (three extra SCFs); default off. Applies to
    /// `output.stress` and to the nominal-cutoff frames of cell relaxation.
    #[serde(default)]
    pub stress_pulay_assessment: bool,
    pub directory: Option<String>,
    pub volumetric: Option<Volumetric>,
}

/// Optional post-SCF scalar exports; one-based inclusive band selection.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Volumetric {
    pub quantities: Vec<String>,
    pub formats: Vec<String>,
    pub kpoint: Option<usize>,
    pub bands: Option<[usize; 2]>,
}
impl Volumetric {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let fail = |s: &str| ConfigError::Invalid(format!("output.volumetric: {s}"));
        for (values, allowed) in [
            (
                &self.quantities,
                &[
                    "density",
                    "electrostatic_potential",
                    "elf",
                    "hartree",
                    "local_potential",
                    "partial_charge",
                ][..],
            ),
            (&self.formats, &["cube", "xsf", "vasp", "vti"][..]),
        ] {
            if values.is_empty() {
                return Err(fail("quantities and formats must be nonempty"));
            }
            for (i, value) in values.iter().enumerate() {
                if !allowed.contains(&value.as_str()) || values[..i].contains(value) {
                    return Err(fail("unknown or duplicate quantity/format"));
                }
            }
        }
        if self.kpoint == Some(0) || self.bands.is_some_and(|[a, b]| a == 0 || a > b) {
            return Err(fail(
                "kpoint and inclusive bands must be positive and ordered",
            ));
        }
        if (self.kpoint.is_some() || self.bands.is_some())
            && !self.quantities.iter().any(|q| q == "partial_charge")
        {
            return Err(fail("band/k selection requires partial_charge"));
        }
        Ok(())
    }
}

/// Original string and resolved boundary value (units follow the documented key).
#[derive(Debug, Serialize)]
pub struct InputExpression {
    pub key_path: String,
    pub text: String,
    pub value: f64,
}

#[derive(Clone, Copy)]
enum Scalar {
    Float,
    Integer,
    Energy(dft_units::EnergyUnit),
    Length,
}

// Traverse only explicitly selected numeric fields; serde still checks shapes/types.
fn resolve(
    value: &mut toml::Value,
    path: &str,
    kind: Scalar,
    records: &mut Vec<InputExpression>,
) -> Result<(), ConfigError> {
    if let Some(array) = value.as_array_mut() {
        for (i, item) in array.iter_mut().enumerate() {
            resolve(item, &format!("{path}[{i}]"), kind, records)?;
        }
    } else if let Some(text) = value.as_str() {
        let fail = |e| ConfigError::Invalid(format!("{path}: {e}"));
        let (resolved, replacement) = match kind {
            Scalar::Integer => {
                let n = dft_units::eval_expr_integer(text).map_err(fail)?;
                if n < 0 && path != "scf.max_iterations" {
                    return Err(ConfigError::Invalid(format!(
                        "{path}: expression {text:?} must be nonnegative"
                    )));
                }
                (n as f64, toml::Value::Integer(n))
            }
            _ => {
                let n = match kind {
                    Scalar::Float => dft_units::eval_expr(text).map_err(fail)?,
                    Scalar::Energy(target) => {
                        let (n, unit) =
                            dft_units::parse_quantity_expr::<dft_units::EnergyUnit>(text)
                                .map_err(fail)?;
                        dft_units::from_hartree(dft_units::to_hartree(n, unit), target)
                    }
                    Scalar::Length => {
                        let (n, unit) =
                            dft_units::parse_quantity_expr::<dft_units::LengthUnit>(text)
                                .map_err(fail)?;
                        dft_units::to_bohr(n, unit)
                    }
                    Scalar::Integer => unreachable!(),
                };
                if !n.is_finite() {
                    return Err(ConfigError::Invalid(format!(
                        "{path}: expression {text:?} is not finite after conversion"
                    )));
                }
                (n, toml::Value::Float(n))
            }
        };
        records.push(InputExpression {
            key_path: path.into(),
            text: text.into(),
            value: resolved,
        });
        *value = replacement;
    } else if matches!(kind, Scalar::Energy(_) | Scalar::Length) {
        return Err(ConfigError::Invalid(format!(
            "{path} requires a unit string: {value}"
        )));
    }
    Ok(())
}

fn normalize(
    value: &mut toml::Value,
    records: &mut Vec<InputExpression>,
) -> Result<(), ConfigError> {
    for (section, floats, integers) in [
        ("system", &["lattice_vectors"][..], &[][..]),
        (
            "basis",
            &["ecutwfc_ry", "kpoints", "kshift"][..],
            &["kgrid", "fft_grid"][..],
        ),
        (
            "scf",
            &["standard_threshold_ha", "mixing_beta"][..],
            &[
                "max_iterations",
                "nbands",
                "extra_bands",
                "seed",
                "mixing_history",
            ][..],
        ),
    ] {
        if let Some(table) = value.get_mut(section).and_then(toml::Value::as_table_mut) {
            for (keys, kind) in [(floats, Scalar::Float), (integers, Scalar::Integer)] {
                for key in keys {
                    if let Some(v) = table.get_mut(*key) {
                        resolve(v, &format!("{section}.{key}"), kind, records)?;
                    }
                }
            }
        }
    }
    for (section, alternate, legacy, kind) in [
        (
            "basis",
            "cutoff",
            "ecutwfc_ry",
            Scalar::Energy(dft_units::EnergyUnit::Rydberg),
        ),
        (
            "system",
            "lattice_vectors_with_units",
            "lattice_vectors",
            Scalar::Length,
        ),
    ] {
        if let Some(table) = value.get_mut(section).and_then(toml::Value::as_table_mut)
            && let Some(mut input) = table.remove(alternate)
        {
            if table.contains_key(legacy)
                || (section == "system" && table.contains_key("lattice_unit"))
            {
                return Err(ConfigError::Invalid(format!(
                    "{section}.{alternate}: conflicts with {legacy} or lattice_unit"
                )));
            }
            resolve(&mut input, &format!("{section}.{alternate}"), kind, records)?;
            table.insert(legacy.into(), input);
            if section == "system" {
                table.insert("lattice_unit".into(), toml::Value::String("bohr".into()));
            }
        }
    }
    if let Some(system) = value.get_mut("system").and_then(toml::Value::as_table_mut) {
        // Construct the cell lazily so legacy missing-field errors remain serde errors.
        let cartesian_cell = if system
            .get("atoms")
            .and_then(toml::Value::as_array)
            .is_some_and(|atoms| atoms.iter().any(|a| a.get("cartesian").is_some()))
        {
            let get = |key: &str| {
                system
                    .get(key)
                    .cloned()
                    .ok_or_else(|| ConfigError::Invalid(format!("system.{key} is required")))
            };
            let rows: [[f64; 3]; 3] = get("lattice_vectors")?.try_into()?;
            let unit: LatticeUnit = get("lattice_unit")?.try_into()?;
            Some((
                Cell::from_user_rows_bohr(rows.map(|r| r.map(|x| unit.to_bohr(x))))?,
                unit,
            ))
        } else {
            None
        };
        if let Some(atoms) = system.get_mut("atoms").and_then(toml::Value::as_array_mut) {
            for (i, atom) in atoms.iter_mut().enumerate() {
                for key in ["fractional", "cartesian"] {
                    if let Some(v) = atom.get_mut(key) {
                        resolve(
                            v,
                            &format!("system.atoms[{i}].{key}"),
                            Scalar::Float,
                            records,
                        )?;
                    }
                }
                if let Some(table) = atom.as_table_mut()
                    && let Some(v) = table.remove("cartesian")
                {
                    if table.contains_key("fractional") {
                        return Err(ConfigError::Invalid(format!(
                            "system.atoms[{i}].cartesian: conflicts with fractional"
                        )));
                    }
                    let xyz: [f64; 3] = v.try_into()?;
                    if !xyz.iter().all(|x| x.is_finite()) {
                        return Err(ConfigError::Invalid(format!(
                            "system.atoms[{i}].cartesian must be finite"
                        )));
                    }
                    let (cell, unit) = cartesian_cell.as_ref().unwrap();
                    let fractional =
                        cell.cartesian_bohr_to_fractional(xyz.map(|x| unit.to_bohr(x)));
                    table.insert(
                        "fractional".into(),
                        toml::Value::Array(
                            fractional.into_iter().map(toml::Value::Float).collect(),
                        ),
                    );
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
pub struct PreparedInput {
    pub cell: Cell,
    pub wavefunctions: PlaneWaveBasis,
    /// Density sphere of the field layer (the dense `ecutrho_ry` sphere with
    /// a dual density grid, otherwise `4 * ecutwfc_ry`).
    pub density: PlaneWaveBasis,
    /// FFT grid of the field layer (the dense grid with a dual density grid).
    pub grid: FftGridSpec,
    /// USPP-S2a: the smooth/dense descriptor when the dual grid is active.
    pub dual: Option<dft_basis::DualGridSpec>,
}
impl Config {
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let mut config = Self::parse_unvalidated(text)?;
        config.symmetrize_input()?;
        config.validate()?;
        Ok(config)
    }
    /// ADR 0049: with symmetry.mode = auto, detect the group at the configured
    /// tolerance and replace the lattice and positions by their projection onto
    /// that group (refused above the tolerance). Changes at roundoff level keep
    /// the input bits. Runs once at parse time so every driver, output and
    /// relaxation start sees one consistent, exactly symmetric geometry.
    /// ADR 0049 (amendment GS1B): tolerance (Bohr) for every group detection
    /// after the input was projected onto its group at `symmetry.tolerance_bohr`.
    /// The projected input carries that group exactly and relaxations keep it to
    /// roundoff, so the tight tolerance re-finds exactly the start group. The
    /// loose input tolerance applied to a relaxed geometry would add operations
    /// once the trajectory passes within it of a higher symmetry, and the
    /// symmetrized stress/forces would then lose the component driving it there.
    /// Without a projection record (configs built without `parse`) the
    /// configured tolerance is used unchanged.
    pub fn detection_tolerance(&self) -> f64 {
        if self.symmetrization.is_some() {
            self.symmetry
                .tolerance_bohr
                .min(dft_geometry::symmetry::SYMMETRIZATION_VERIFY_BOHR)
        } else {
            self.symmetry.tolerance_bohr
        }
    }
    pub fn symmetrize_input(&mut self) -> Result<(), ConfigError> {
        if self.symmetry.mode != SymmetryMode::Auto || self.symmetrization.is_some() {
            return Ok(());
        }
        let cell = self.cell()?;
        let atoms: Vec<_> = self
            .system
            .atoms
            .iter()
            .map(|a| dft_geometry::Atom::new(&a.species, a.fractional))
            .collect();
        let record =
            dft_geometry::symmetry::symmetrize_for_grid_with(
                &cell,
                &atoms,
                self.symmetry.tolerance_bohr,
                self.basis.fft_grid,
                dft_engine::grid_rotations_free(),
            )
                .map_err(|e| {
                    ConfigError::Invalid(format!(
                        "symmetry.operations: {e}; cannot safely reduce; use symmetry.mode='off', a different symmetry.tolerance_bohr or correct the structure"
                    ))
                })?;
        if record.lattice_changed {
            self.system.lattice_unit = LatticeUnit::Bohr;
            self.system.lattice_vectors =
                std::array::from_fn(|v| std::array::from_fn(|c| record.lattice_columns_bohr[c][v]));
        }
        if record.positions_changed {
            for (atom, p) in self.system.atoms.iter_mut().zip(&record.fractional) {
                atom.fractional = *p;
            }
        }
        self.symmetrization = Some(record);
        Ok(())
    }
    /// `parse` for the text of the input file `input`: relative structure
    /// files and `[pseudopotentials] dir` resolve against its directory (SI1).
    pub fn parse_at(text: &str, input: &std::path::Path) -> Result<Self, ConfigError> {
        let mut config = Self::parse_unvalidated_at(text, input)?;
        config.symmetrize_input()?;
        config.validate()?;
        Ok(config)
    }
    /// `parse_unvalidated` for the text of the input file `input` (SI1).
    pub fn parse_unvalidated_at(text: &str, input: &std::path::Path) -> Result<Self, ConfigError> {
        Self::parse_unvalidated_in(
            text,
            Some(input.parent().unwrap_or(std::path::Path::new("."))),
        )
    }
    /// Parse for diagnostic reporting before geometry validation. Never run unchecked.
    /// Relative structure files and pseudopotential directories resolve
    /// against the working directory; use `parse_unvalidated_at` for a file.
    pub fn parse_unvalidated(text: &str) -> Result<Self, ConfigError> {
        Self::parse_unvalidated_in(text, None)
    }
    fn parse_unvalidated_in(
        text: &str,
        base: Option<&std::path::Path>,
    ) -> Result<Self, ConfigError> {
        let mut value: toml::Value = toml::from_str(text)?;
        let mut records = Vec::new();
        let expanded = structure_input::expand(&mut value, base, &mut records)?;
        let pseudo_lookup = structure_input::resolve_pseudo_dir(&mut value, base)?;
        normalize(&mut value, &mut records)?;
        let identities = preflight::normalize(&mut value)?;
        let explicit_density_group = value
            .get("symmetry")
            .and_then(|s| s.get("density_group"))
            .cloned();
        let mut config: Self = value.try_into()?;
        // Both remaining drivers (reference and strict oracle) accept the
        // reference mixer names; broyden/plain are aliases of pulay here.
        if let Some(s) = &mut config.scf {
            s.reference_mixing_input = s.mixing.clone();
            if matches!(s.mixing.as_deref(), Some("broyden" | "plain")) {
                s.mixing = Some("pulay".into());
            }
        }
        match config.compat.mode.as_deref().unwrap_or("none") {
            "none" => {}
            "reference" => {
                config.validate_reference_scope()?;
                for (key, slot, expected) in [
                    (
                        "xc.pw92_prefactor",
                        &mut config.xc.pw92_prefactor,
                        "original",
                    ),
                    (
                        "pseudo.local_mesh",
                        &mut config.pseudo.local_mesh,
                        "qe_like",
                    ),
                    (
                        "pseudo.radial_even_rule",
                        &mut config.pseudo.radial_even_rule,
                        "simpson_quadratic_end",
                    ),
                ] {
                    if let Some(actual) = slot.as_deref()
                        && actual != expected
                    {
                        return Err(ConfigError::Invalid(format!(
                            "compat.mode = \"reference\" conflicts with {key} = {actual:?}; requires {expected:?}"
                        )));
                    }
                    *slot = Some(expected.into());
                }
                let expected = if config.symmetry.mode == SymmetryMode::Auto {
                    "crystal"
                } else {
                    "mesh"
                };
                if let Some(actual) = explicit_density_group
                    && actual.as_str() != Some(expected)
                {
                    return Err(ConfigError::Invalid(format!(
                        "compat.mode = \"reference\" conflicts with symmetry.density_group = {actual}; requires {expected:?} for this symmetry.mode"
                    )));
                }
                config.symmetry.density_group = if config.symmetry.mode == SymmetryMode::Auto {
                    DensityGroup::Crystal
                } else {
                    DensityGroup::Mesh
                };
            }
            _ => {
                return Err(ConfigError::Invalid(
                    "compat.mode must be none or reference".into(),
                ));
            }
        }
        config.input_expressions = records;
        config.species_identity = identities;
        config.structure_source = expanded.source;
        config.structure_fixed = expanded.fixed;
        config.pseudo_lookup = pseudo_lookup;
        Ok(config)
    }
    fn has_bomd(&self) -> bool {
        self.md.as_ref().is_some_and(|m| m.bomd.is_some())
    }
    fn validate_reference_scope(&self) -> Result<(), ConfigError> {
        let is_transport = self.transport.is_some()
            || self
                .task
                .as_ref()
                .is_some_and(|t| t.kind == crate::task::TaskType::Transport);
        if self.compat.reference()
            && (self.xc.functional.engine() != dft_engine::Functional::Pbe
                || self.collinear()
                || self.relax.is_some()
                || is_transport
                || self.has_bomd()
                || self.phonon.is_some()
                || self.output.as_ref().is_some_and(|o| o.forces || o.stress))
        {
            return Err(ConfigError::Invalid(REFERENCE_SCOPE.into()));
        }
        Ok(())
    }
    /// Validate active physical settings and cell geometry. SCF/output are type-checked only.
    pub fn validate(&self) -> Result<(), ConfigError> {
        crate::driver_select::preliminary(self).validate(self)?;
        self.validate_reference_scope()?;
        self.system.validate_provenance()?;
        if let Some(s) = &self.scf {
            s.start_density()?;
            s.start_wavefunctions()?;
            s.mixing_strategy()?;
            if !matches!(s.cutoff_ladder.as_deref(), None | Some("off")) {
                return Err(ConfigError::Invalid(
                    "unknown scf.cutoff_ladder value; expected off".into(),
                ));
            }
            if !matches!(s.driver.as_deref(), None | Some("reference")) {
                return Err(ConfigError::Invalid(
                    "unknown scf.driver value; expected reference".into(),
                ));
            }
            if !matches!(
                s.reference_preconditioning.as_deref(),
                None | Some("plain" | "tf")
            ) {
                return Err(ConfigError::Invalid(
                    "scf.reference_preconditioning must be plain or tf".into(),
                ));
            }
        }
        if self.symmetry.density_group == DensityGroup::Crystal {
            if self.symmetry.mode != SymmetryMode::Auto {
                return Err(ConfigError::Invalid(
                    "symmetry.density_group=crystal requires symmetry.mode=auto".into(),
                ));
            }
            if self.collinear()
                || self.relax.is_some()
                || self.has_bomd()
                || self.phonon.is_some()
                || self.output.as_ref().is_some_and(|o| o.forces || o.stress)
            {
                return Err(ConfigError::Invalid("symmetry.density_group=crystal does not support spin, forces, stress, relaxation, md or phonons".into()));
            }
        }
        let local_mesh = self.pseudo.local_mesh()?;
        let radial_even_rule = self.pseudo.radial_even_rule()?;
        let mut research_pseudo = Vec::new();
        if local_mesh != dft_engine::LocalMesh::Baandi {
            research_pseudo.push(format!("pseudo.local_mesh={}", local_mesh.name()));
        }
        if radial_even_rule != dft_engine::RadialEvenRule::Simpson3_8 {
            research_pseudo.push(format!(
                "pseudo.radial_even_rule={}",
                radial_even_rule.name()
            ));
        }
        if !research_pseudo.is_empty() {
            let mut derivatives = Vec::new();
            if self.output.as_ref().is_some_and(|o| o.forces) {
                derivatives.push("output.forces");
            }
            if self.output.as_ref().is_some_and(|o| o.stress) {
                derivatives.push("output.stress");
            }
            if self.relax.is_some() {
                derivatives.push("relax");
            }
            if self.has_bomd() {
                derivatives.push("md.bomd");
            }
            if self.phonon.is_some() {
                derivatives.push("phonon");
            }
            if !derivatives.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "research pseudo conventions ({}) do not support analytic derivatives ({}); \
                     use default pseudo.local_mesh=baandi and pseudo.radial_even_rule=simpson_3_8, \
                     or disable forces/stress/relax",
                    research_pseudo.join(", "),
                    derivatives.join(", ")
                )));
            }
        }
        let is_transport = self.transport.is_some()
            || self
                .task
                .as_ref()
                .is_some_and(|t| t.kind == crate::task::TaskType::Transport);
        if is_transport && !research_pseudo.is_empty() {
            return Err(ConfigError::Invalid(format!(
                "transport T1 supports default pseudo.local_mesh = \"baandi\" and \
                 pseudo.radial_even_rule = \"simpson_3_8\" only (got {}; unverified radial \
                 integration rules are rejected fail-closed)",
                research_pseudo.join(", ")
            )));
        }
        if let Some(tr) = &self.transport {
            tr.validate()?;
        }
        if self.xc.prefactor()? == dft_engine::Pw92Prefactor::Original
            && (self.xc.functional.engine() != dft_engine::Functional::Pbe || self.collinear())
        {
            return Err(ConfigError::Invalid(
                "xc.pw92_prefactor=original requires unpolarized PBE".into(),
            ));
        }
        self.xc.negative_density()?;
        self.check_negative_density(|name| std::env::var_os(name))?;
        self.check_cuda_backend(|name| std::env::var_os(name))?;
        if self.finite_temperature()?.is_some() {
            // Validation of scf.nbands against band_cap only; the default cap
            // (which needs the electron count) is resolved at preflight.
            self.fd_band_count(0.0)?;
        }
        if let Some(relax) = &self.relax {
            relax
                .validate(self.system.atoms.len())
                .map_err(|e| ConfigError::Invalid(e.to_string()))?;
            // Fixed-cell relaxation runs the standard path with verification
            // (ONEPATH-1); variable-cell relaxation keeps the strict path and
            // `scf_path` rejects standard-only controls there.
        }
        let invalid = |message: &str| ConfigError::Invalid(message.to_owned());
        if !self.basis.ecutwfc_ry.is_finite() || self.basis.ecutwfc_ry <= 0. {
            return Err(invalid("basis.ecutwfc_ry must be finite and positive"));
        }
        self.validate_density_grid()?;
        self.basis.validate_kpoints()?;
        for atom in &self.system.atoms {
            if !atom.fractional.iter().all(|x| x.is_finite()) {
                return Err(invalid("atomic fractional coordinates must be finite"));
            }
            if !self.pseudopotentials.contains_key(&atom.species) {
                return Err(ConfigError::Invalid(format!(
                    "species {:?} has no pseudopotential entry",
                    atom.species
                )));
            }
        }
        if let Some(s) = &self.scf {
            s.gamma_real()?;
            s.start_wavefunctions()?;
            s.start_density()?;
            s.reject_removed_keys()?;
            s.verify()?;
        }
        self.scf_path()?;
        let cell = self.cell()?;
        if let Some(phonon) = &self.phonon {
            phonon
                .validate_config(self, &cell)
                .map_err(|err| ConfigError::Invalid(err.cause))?;
        }
        self.symmetry_map()?;
        if let Some(v) = self.output.as_ref().and_then(|o| o.volumetric.as_ref()) {
            v.validate()?;
        }
        if let Some(s) = &self.solvation {
            s.to_engine_config()
                .map_err(|e| ConfigError::Invalid(format!("solvation: {e}")))?;
        }
        if let Some(e) = &self.embedding {
            e.validate()
                .map_err(|err| ConfigError::Invalid(format!("embedding: {err}")))?;
        }
        if let Some(m) = &self.mixed_basis {
            m.validate(self.basis.ecutwfc_ry)
                .map_err(|err| ConfigError::Invalid(format!("mixed_basis: {err}")))?;
        }
        if let Some(md) = &self.md {
            md.validate()
                .map_err(|err| ConfigError::Invalid(format!("md: {err}")))?;
            if let Some(bomd) = &md.bomd {
                bomd.to_engine_settings(self.system.atoms.len())
                    .map_err(|err| ConfigError::Invalid(err.cause))?;
            }
        }
        if let Some(ces) = &self.ces {
            ces.validate()
                .map_err(|err| ConfigError::Invalid(format!("ces: {err}")))?;
        }
        self.validate_hubbard()?;
        Ok(())
    }
    /// ADR 0046 amendment 2026-12-02: the `abs` negative-density rule is
    /// implemented only by the unpolarized PBE energy evaluators. The check
    /// uses the EFFECTIVE value of the `XC_NEGATIVE` switch (environment
    /// `BAANDI_XC_NEGATIVE` > `[performance] xc_negative` or `[xc]
    /// negative_density` > default `screen`), so every entry point is held
    /// to the same scope: LDA, collinear spin, forces, stress, relaxation
    /// and force-driven runs (`[md]`, `[ces]`) are rejected by name. `env`
    /// is the environment lookup (tests pass their own).
    pub fn check_negative_density(
        &self,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<(), ConfigError> {
        let effective =
            crate::run_config::effective_xc_negative(self, env).map_err(ConfigError::Invalid)?;
        if effective != "abs" {
            return Ok(());
        }
        let mut unsupported = Vec::new();
        if self.xc.functional.engine() != dft_engine::Functional::Pbe {
            unsupported.push(format!("functional {}", self.xc.functional.engine().name()));
        }
        if self.collinear() {
            unsupported.push("collinear spin".to_string());
        }
        if self.output.as_ref().is_some_and(|o| o.forces) {
            unsupported.push("forces".to_string());
        }
        if self.output.as_ref().is_some_and(|o| o.stress) {
            unsupported.push("stress".to_string());
        }
        if self.relax.is_some() {
            unsupported.push("relaxation".to_string());
        }
        if self.phonon.is_some() {
            unsupported.push("[phonon]".to_string());
        }
        if self.md.is_some() {
            unsupported.push("[md]".to_string());
        }
        if self.ces.is_some() {
            unsupported.push("[ces]".to_string());
        }
        if unsupported.is_empty() {
            return Ok(());
        }
        Err(ConfigError::Invalid(format!(
            "xc.negative_density=abs (effective XC_NEGATIVE, from [xc] negative_density, [performance] xc_negative or BAANDI_XC_NEGATIVE) requires unpolarized PBE without forces, stress or relaxation; unsupported here: {}",
            unsupported.join(", ")
        )))
    }
    /// Validate `[performance] backend` / `gpu_device` (and `BAANDI_BACKEND` /
    /// `BAANDI_GPU_DEVICE`) and enforce the exact P1 CUDA allowlist before any
    /// device probe, allocation, cache lookup, or job launch (zero silent CPU fallback).
    pub fn check_cuda_backend(
        &self,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<(), ConfigError> {
        let backend = crate::run_config::resolve_execution_backend(&self.performance, &env)
            .map_err(ConfigError::Invalid)?;
        if !backend.is_cuda() {
            return Ok(());
        }
        let mut unsupported = Vec::new();
        if let Some(t) = &self.task {
            if t.kind != crate::task::TaskType::Scf {
                unsupported.push(format!("task.type = \"{}\"", t.kind.name()));
            }
            if t.resume {
                unsupported.push("task.resume = true".to_string());
            }
            if t.checkpoint_dir.is_some() {
                unsupported.push("task.checkpoint_dir".to_string());
            }
        }
        if self.relax.is_some() {
            unsupported.push("[relax]".to_string());
        }
        if self.md.is_some() {
            unsupported.push("[md]".to_string());
        }
        if self.phonon.is_some() {
            unsupported.push("[phonon]".to_string());
        }
        if self.bands.is_some() {
            unsupported.push("[bands]".to_string());
        }
        if self.dos.is_some() {
            unsupported.push("[dos]".to_string());
        }
        if self.nscf.is_some() {
            unsupported.push("[nscf]".to_string());
        }
        if self.response.is_some() {
            unsupported.push("[response]".to_string());
        }
        if self.rpa.is_some() {
            unsupported.push("[rpa]".to_string());
        }
        if self.subspace.is_some() {
            unsupported.push("[subspace]".to_string());
        }
        if self.crpa.is_some() {
            unsupported.push("[crpa]".to_string());
        }
        if self.workflow.is_some() {
            unsupported.push("[workflow]".to_string());
        }
        if self.ces.is_some() {
            unsupported.push("[ces]".to_string());
        }
        if self.dispersion.is_some() {
            unsupported.push("[dispersion]".to_string());
        }
        if self.output.as_ref().is_some_and(|o| o.forces) {
            unsupported.push("output.forces = true".to_string());
        }
        if self.output.as_ref().is_some_and(|o| o.stress) {
            unsupported.push("output.stress = true".to_string());
        }
        let env_on = |name: &str| {
            env(name).is_some_and(|v| {
                let s = v.to_string_lossy();
                s.eq_ignore_ascii_case("on") || s == "1" || s.eq_ignore_ascii_case("true")
            })
        };
        let env_off = |name: &str| {
            env(name).is_some_and(|v| {
                let s = v.to_string_lossy();
                s.eq_ignore_ascii_case("off") || s == "0" || s.eq_ignore_ascii_case("false")
            })
        };
        let perf_is_on = |key: &str| match self.performance.get(key) {
            Some(toml::Value::Boolean(true)) => true,
            Some(toml::Value::String(s)) => {
                s.eq_ignore_ascii_case("on") || s == "1" || s.eq_ignore_ascii_case("true")
            }
            _ => false,
        };
        let perf_is_off = |key: &str| match self.performance.get(key) {
            Some(toml::Value::Boolean(false)) => true,
            Some(toml::Value::String(s)) => {
                s.eq_ignore_ascii_case("off") || s == "0" || s.eq_ignore_ascii_case("false")
            }
            _ => false,
        };
        if env_on("BAANDI_REFERENCE_STRICT")
            || perf_is_on("reference_strict")
            || crate::driver_select::preliminary(self).strict()
        {
            unsupported.push("strict_oracle (BAANDI_REFERENCE_STRICT=on)".to_string());
        }
        if self.xc.functional.engine() != dft_engine::Functional::Pbe {
            unsupported.push(format!(
                "xc.functional = \"{}\"",
                self.xc.functional.engine().name()
            ));
        }
        if self.collinear() {
            unsupported.push("collinear spin".to_string());
        }
        if self.starting_magnetization().is_some() {
            unsupported.push("spin.starting_magnetization".to_string());
        }
        if self.finite_temperature()?.is_some() {
            unsupported.push("finite-temperature occupations".to_string());
        }
        if self
            .fixed_chemical_potential_ha()
            .map_err(ConfigError::Invalid)?
            .is_some()
        {
            unsupported.push("fixed chemical potential".to_string());
        }
        if self.mixed_basis.is_some() {
            unsupported.push("[mixed_basis]".to_string());
        }
        if self.hubbard.is_some() {
            unsupported.push("[hubbard]".to_string());
        }
        if self.solvation.is_some() {
            unsupported.push("[solvation]".to_string());
        }
        if self.embedding.is_some() {
            unsupported.push("[embedding]".to_string());
        }
        if self.dual_density_grid() {
            unsupported.push("dual density grid".to_string());
        }
        if self.symmetry.mode != SymmetryMode::Off {
            unsupported.push("symmetry.mode != \"off\"".to_string());
        }
        if self.scf.as_ref().and_then(|s| s.verify.as_deref()) == Some("off") {
            unsupported.push("scf.verify = \"off\"".to_string());
        }
        if env_on("BAANDI_REFSCF_RMM") || perf_is_on("refscf_rmm") {
            unsupported.push("refscf_rmm = \"on\"".to_string());
        }
        if env_on("BAANDI_REFSCF_LADDER") || perf_is_on("refscf_ladder") {
            unsupported.push("refscf_ladder = \"on\"".to_string());
        }
        if env_off("BAANDI_XC_SCREEN_NEGATIVE") || perf_is_off("xc_screen_negative") {
            unsupported.push("xc_screen_negative = \"off\"".to_string());
        }
        if crate::run_config::effective_xc_negative(self, &env).map_err(ConfigError::Invalid)?
            != "screen"
        {
            unsupported.push("xc_negative != \"screen\"".to_string());
        }
        let gga_screen_nonzero = env("BAANDI_XC_GGA_SCREEN")
            .and_then(|v| v.to_string_lossy().parse::<f64>().ok())
            .is_some_and(|v| v > 0.0)
            || match self.performance.get("xc_gga_screen") {
                Some(toml::Value::Float(v)) => *v > 0.0,
                Some(toml::Value::Integer(v)) => *v > 0,
                Some(toml::Value::String(s)) => s.parse::<f64>().is_ok_and(|v| v > 0.0),
                _ => false,
            };
        if gga_screen_nonzero {
            unsupported.push("xc_gga_screen > 0".to_string());
        }
        if let Ok(points) = self.basis.resolve_kpoints()
            && points.len() == 1
            && points[0].fractional == [0.0; 3]
        {
            let gr = self.scf.as_ref().and_then(|s| s.gamma_real.as_deref());
            if gr != Some("off") {
                unsupported.push(format!(
                    "single Gamma point with scf.gamma_real = {:?} (CUDA P1 requires explicit scf.gamma_real = \"off\")",
                    gr.unwrap_or("auto")
                ));
            }
        }
        if !unsupported.is_empty() {
            return Err(ConfigError::Invalid(format!(
                "performance.backend = \"cuda\" (P1 scope: single-process cold-start nonmagnetic NC UPF v2 PBE fixed-occupation pure-PW single-grid complex-Bloch reference SCF with symmetry off and fixed-point verification on) does not support: {}",
                unsupported.join(", ")
            )));
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(ConfigError::Invalid(
                "performance.backend = \"cuda\" requested, but this binary was built without the `cuda` feature; rebuild with `--features cuda` or set `[performance] backend = \"cpu\"`"
                    .into(),
            ))
        }
        #[cfg(feature = "cuda")]
        Ok(())
    }
    /// See [`Basis::dual_density_grid`].
    pub fn dual_density_grid(&self) -> bool {
        self.basis.dual_density_grid()
    }
    /// USPP-S2a: `[basis] ecutrho_ry >= 4 * ecutwfc_ry` (named error), and the
    /// combinations the dual density grid does not support yet fail closed.
    fn validate_density_grid(&self) -> Result<(), ConfigError> {
        let invalid = |m: String| Err(ConfigError::Invalid(m));
        if let Some(r) = self.basis.ecutrho_ry
            && (!r.is_finite() || r < 4.0 * self.basis.ecutwfc_ry)
        {
            return invalid(format!(
                "basis.ecutrho_ry must be >= 4 * basis.ecutwfc_ry (got {r} Ry, minimum {} Ry)",
                4.0 * self.basis.ecutwfc_ry
            ));
        }
        if !self.dual_density_grid() {
            return Ok(());
        }
        const WHAT: &str =
            "dual density grid (basis.ecutrho_ry > 4 * ecutwfc_ry or basis.smooth_fft_grid)";
        if self.symmetry.mode == SymmetryMode::Auto {
            return invalid(format!(
                "symmetry.mode: {WHAT} is not supported with symmetry.mode = \"auto\" in USPP-S2a; set symmetry.mode = \"off\""
            ));
        }
        // USPP-S4b: stress and relaxation with a dual grid are available for
        // ultrasoft / PAW runs; the norm-conserving case is rejected after the
        // pseudopotentials are read (`validate_nc_dual_grid_derivatives`).
        // USPP-PAW-NSCF-BANDS: [bands], [dos] and [nscf] likewise (USPP/PAW
        // only; the norm-conserving fixed-density start rejects a dual grid).
        for (present, key) in [
            (self.response.is_some(), "response"),
            (self.rpa.is_some(), "rpa"),
            (self.subspace.is_some(), "subspace"),
            (self.crpa.is_some(), "crpa"),
            (self.transport.is_some(), "transport"),
            (self.hubbard.is_some(), "hubbard"),
            (self.solvation.is_some(), "solvation"),
            (self.embedding.is_some(), "embedding"),
            (self.mixed_basis.is_some(), "mixed_basis"),
            (self.has_bomd(), "md.bomd"),
            (self.phonon.is_some(), "phonon"),
        ] {
            if present {
                return invalid(format!(
                    "{key}: [{key}] is not supported with a {WHAT} in USPP-S2a"
                ));
            }
        }
        if self
            .fixed_chemical_potential_ha()
            .map_err(ConfigError::Invalid)?
            .is_some()
        {
            return invalid(format!(
                "occupations.chemical_potential: grand-canonical DFT is not supported with a {WHAT} in USPP-S2a"
            ));
        }
        Ok(())
    }
    /// USPP-S4b: a dual density grid supports stress and relaxation only
    /// with an ultrasoft or PAW species (validated in USPP-S4b); call when no
    /// augmented species is present.
    pub fn validate_nc_dual_grid_derivatives(&self) -> Result<(), ConfigError> {
        if !self.dual_density_grid() {
            return Ok(());
        }
        const WHAT: &str =
            "dual density grid (basis.ecutrho_ry > 4 * ecutwfc_ry or basis.smooth_fft_grid)";
        if self.wants_stress() {
            return Err(ConfigError::Invalid(format!(
                "output: stress is not available with a {WHAT} and norm-conserving pseudopotentials only (available with USPP/PAW since USPP-S4b)"
            )));
        }
        if self.relax.is_some() {
            return Err(ConfigError::Invalid(format!(
                "relax: [relax] is not supported with a {WHAT} and norm-conserving pseudopotentials only (available with USPP/PAW since USPP-S4b)"
            )));
        }
        for (present, key) in [
            (self.bands.is_some(), "bands"),
            (self.dos.is_some(), "dos"),
            (self.nscf.is_some(), "nscf"),
        ] {
            if present {
                return Err(ConfigError::Invalid(format!(
                    "{key}: [{key}] is not supported with a {WHAT} and norm-conserving pseudopotentials only (available with USPP/PAW since USPP-PAW-NSCF-BANDS)"
                )));
            }
        }
        Ok(())
    }
    /// USPP-S2c (ADR 0067, design 9): the scope of ultrasoft SCF in stage S2.
    /// Unpolarized, `symmetry.mode = "off"`, fixed or Fermi-Dirac
    /// occupations, Gamma and k meshes (Gamma on the complex k path), serial
    /// and MPI; every other feature fails closed by name.
    pub fn validate_uspp_scope(&self) -> Result<(), ConfigError> {
        let invalid = |m: String| Err(ConfigError::Invalid(m));
        const WHAT: &str = "ultrasoft (USPP) and PAW pseudopotentials in USPP-S3";
        if self.symmetry.mode == SymmetryMode::Auto {
            return invalid(format!(
                "symmetry.mode: {WHAT} require symmetry.mode = \"off\" (Wigner-D symmetrization of rho_ij is not implemented yet)"
            ));
        }
        // USPP-S3: collinear spin (fixed sector or Fermi-Dirac) runs on the
        // reference spin/FD driver with per-channel D^eff and becsum.
        // USPP-S4a/S4b: forces, stress and fixed-/variable-cell relaxation
        // are available (relaxation itself requires unpolarized fixed
        // occupations, as for norm-conserving runs).
        // USPP-PAW-NSCF-BANDS: [bands], [dos] and [nscf] run the generalized
        // fixed-density solve (unpolarized; collinear spin is rejected by
        // name below, before any SCF, and again in the engine and the
        // post-SCF context).
        for (present, key) in [
            (self.response.is_some(), "response"),
            (self.rpa.is_some(), "rpa"),
            (self.subspace.is_some(), "subspace"),
            (self.crpa.is_some(), "crpa"),
            (self.transport.is_some(), "transport"),
            (self.hubbard.is_some(), "hubbard"),
            (self.solvation.is_some(), "solvation"),
            (self.embedding.is_some(), "embedding"),
            (self.mixed_basis.is_some(), "mixed_basis"),
            (self.dispersion.is_some(), "dispersion"),
            (self.has_bomd(), "md.bomd"),
            (self.phonon.is_some(), "phonon"),
        ] {
            if present {
                return invalid(format!(
                    "{key}: [{key}] is not supported with {WHAT} (stage S4/S5)"
                ));
            }
        }
        if self
            .spin
            .as_ref()
            .is_some_and(|s| s.mode != SpinMode::Unpolarized)
        {
            for (present, key) in [
                (self.bands.is_some(), "bands"),
                (self.dos.is_some(), "dos"),
                (self.nscf.is_some(), "nscf"),
            ] {
                if present {
                    return invalid(format!(
                        "{key}: [{key}] with collinear spin is not supported with {WHAT} (the augmented fixed-density solve is unpolarized only; stage S5)"
                    ));
                }
            }
        }
        if self
            .fixed_chemical_potential_ha()
            .map_err(ConfigError::Invalid)?
            .is_some()
        {
            return invalid(format!(
                "occupations.chemical_potential: grand-canonical DFT is not supported with {WHAT}"
            ));
        }
        if crate::driver_select::requested(self).strict() {
            return invalid(format!(
                "BAANDI_REFERENCE_STRICT: the strict oracle does not support {WHAT}; unset BAANDI_REFERENCE_STRICT"
            ));
        }
        if dft_numerics::switches::on(dft_numerics::switches::Id::REFSCF_RMM) {
            return invalid(format!(
                "REFSCF_RMM: RMM-DIIS is not supported with {WHAT} (generalized RMM is stage S6)"
            ));
        }
        Ok(())
    }
    /// Species-label starting magnetization (design 7.5), `None` when absent.
    pub fn starting_magnetization(&self) -> Option<Vec<(String, f64)>> {
        self.spin
            .as_ref()
            .and_then(|s| s.starting_magnetization.as_ref())
            .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect())
    }
    /// DFT+U and starting-magnetization input checks (ADR 0066, design 7).
    fn validate_hubbard(&self) -> Result<(), ConfigError> {
        let invalid = |s: String| Err(ConfigError::Invalid(s));
        let labels: Vec<&str> = self.pseudopotentials.keys().map(String::as_str).collect();
        if let Some(m) = self
            .spin
            .as_ref()
            .and_then(|s| s.starting_magnetization.as_ref())
        {
            if !self.collinear() {
                return invalid(
                    "spin.starting_magnetization requires [spin] mode = \"collinear\"".into(),
                );
            }
            for (label, mu) in m {
                if !labels.contains(&label.as_str()) {
                    return invalid(format!(
                        "spin.starting_magnetization: unknown species label '{label}'"
                    ));
                }
                if !mu.is_finite() || mu.abs() > 1. {
                    return invalid(format!(
                        "spin.starting_magnetization.{label} = {mu}: must lie in [-1, 1]"
                    ));
                }
            }
        }
        let Some(h) = &self.hubbard else {
            return Ok(());
        };
        h.validate(&labels).map_err(ConfigError::Invalid)?;
        let fd = self.finite_temperature()?.is_some();
        if !(self.collinear() || fd) {
            return invalid(crate::hubbard_out::ROUTE.into());
        }
        if self.compat.reference() {
            return invalid(
                "hubbard: compat.mode = \"reference\" is unsupported with [hubbard]".into(),
            );
        }
        for (present, key) in [
            (self.relax.is_some(), "relax"),
            (self.bands.is_some(), "bands"),
            (self.dos.is_some(), "dos"),
            (self.nscf.is_some(), "nscf"),
            (self.response.is_some(), "response"),
            (self.rpa.is_some(), "rpa"),
            (self.subspace.is_some(), "subspace"),
            (self.crpa.is_some(), "crpa"),
            (self.transport.is_some(), "transport"),
        ] {
            if present {
                return invalid(format!(
                    "{key}: [{key}] (non-SCF commands, relaxation) is unsupported with [hubbard] in this DFT+U slice (no frozen-V_U NSCF or relaxation)"
                ));
            }
        }
        if self.output.as_ref().is_some_and(|o| o.stress) {
            if fd {
                return invalid("hubbard stress: finite-temperature CLI route remains unqualified; use fixed collinear occupations".into());
            }
            if self
                .scf
                .as_ref()
                .is_some_and(|s| s.verify.as_deref() == Some("off"))
            {
                return invalid("hubbard stress requires scf.verify = \"fixed_point\"".into());
            }
            if self
                .output
                .as_ref()
                .is_some_and(|o| o.stress_pulay_assessment)
            {
                return invalid(
                    "hubbard stress: stress_pulay_assessment (cutoff scan) remains unqualified; disable output.stress_pulay_assessment".into(),
                );
            }
            for (unsupported, route) in [
                (self.mixed_basis.is_some(), "mixed_basis"),
                (self.solvation.is_some(), "solvation"),
                (self.embedding.is_some(), "embedding"),
                (self.symmetry.mode != SymmetryMode::Off, "symmetry"),
            ] {
                if unsupported {
                    return invalid(format!(
                        "hubbard stress: {route} is unqualified; requires NC pure PW without symmetry, solvation or embedding"
                    ));
                }
            }
        }
        if self.output.as_ref().is_some_and(|o| o.forces) {
            if fd {
                return invalid("hubbard forces: finite-temperature CLI route remains unqualified; use fixed collinear occupations".into());
            }
            if self
                .scf
                .as_ref()
                .is_some_and(|s| s.verify.as_deref() == Some("off"))
            {
                return invalid("hubbard forces require scf.verify = \"fixed_point\"".into());
            }
            for (unsupported, route) in [
                (self.mixed_basis.is_some(), "mixed_basis"),
                (self.solvation.is_some(), "solvation"),
                (self.embedding.is_some(), "embedding"),
                (self.symmetry.mode != SymmetryMode::Off, "symmetry"),
            ] {
                if unsupported {
                    return invalid(format!(
                        "hubbard forces: {route} is unqualified; requires NC pure PW without symmetry, solvation or embedding"
                    ));
                }
            }
        }
        Ok(())
    }
    /// SI1: add `structure` (the structure the run used, after any symmetry
    /// projection, with its source and per-atom flags; `[structure]` inputs
    /// only) and, when
    /// `[pseudopotentials] dir` was used, `pseudopotential_lookup` to a
    /// results document.
    /// Inputs with an explicit `[system]` table keep their results schema
    /// unchanged (no `structure` key): the table itself is the record.
    pub fn annotate_structure(&self, result: &mut serde_json::Value) {
        // USPP-S2a: additive dual-grid record, only when the dual grid ran.
        if self.dual_density_grid()
            && let Ok(prepared) = self.prepare()
            && let Some(d) = prepared.dual
        {
            result["dual_density_grid"] = serde_json::json!({
                "ecutwfc_ry": self.basis.ecutwfc_ry,
                "ecutrho_ry": self.basis.ecutrho_ry.unwrap_or(4.0 * self.basis.ecutwfc_ry),
                "smooth_fft_grid": d.smooth_dims,
                "dense_fft_grid": d.dense_dims,
                "smooth_role": "wavefunction FFTs (H applied), sphere 4 * ecutwfc",
                "dense_role": "density, Hartree, XC, local potentials, mixing, delivered density",
                "transfer": "Fourier embedding / restriction on the smooth sphere (ADR 0033, USPP-S2a)",
            });
        }
        if let Some(lookup) = &self.pseudo_lookup {
            result["pseudopotential_lookup"] = serde_json::json!(lookup);
        }
        if self.structure_source.kind == "system" {
            return;
        }
        let Ok(cell) = self.cell() else { return };
        let columns = cell.lattice_columns_bohr();
        let rows: [[f64; 3]; 3] = std::array::from_fn(|v| std::array::from_fn(|c| columns[c][v]));
        let mut fixed = vec![None; self.system.atoms.len()];
        for f in &self.structure_fixed {
            if let Some(slot) = fixed.get_mut(f.atom) {
                *slot = Some(f.components);
            }
        }
        let mut record = serde_json::json!({
            "schema": "baandi-structure-1",
            "conventions": "lattice_rows_bohr: each row one lattice vector in Bohr; fractional: positions in the lattice basis as used by the run (after any symmetry projection), not wrapped; fixed: Cartesian components frozen by relax (true = frozen) from per-atom flags or selective dynamics; magmoms only enter as their sum, spin.initial_moment_seed",
            "lattice_rows_bohr": rows,
            "species": self.system.atoms.iter().map(|a| a.species.as_str()).collect::<Vec<_>>(),
            "fractional": self.system.atoms.iter().map(|a| a.fractional).collect::<Vec<_>>(),
            "source": self.structure_source,
        });
        if !self.structure_fixed.is_empty() {
            record["fixed"] = serde_json::json!(fixed);
        }
        result["structure"] = record;
    }
    pub fn cell(&self) -> Result<Cell, ConfigError> {
        let rows = self
            .system
            .lattice_vectors
            .map(|row| row.map(|x| self.system.lattice_unit.to_bohr(x)));
        Ok(Cell::from_user_rows_bohr(rows)?)
    }
    /// Both CLI commands prepare the grid, so validate also rejects small overrides.
    pub fn prepare(&self) -> Result<PreparedInput, ConfigError> {
        self.validate()?;
        let cell = self.cell()?;
        let cutoff = Hartree::from(Rydberg(self.basis.ecutwfc_ry));
        let wavefunctions = PlaneWaveBasis::new(&cell, cutoff)?;
        let (density, dual) = if self.dual_density_grid() {
            let dense = Hartree::from(Rydberg(
                self.basis.ecutrho_ry.unwrap_or(4.0 * self.basis.ecutwfc_ry),
            ));
            let spec = dft_basis::DualGridSpec::new(
                &wavefunctions,
                &cell,
                dense,
                self.basis.fft_grid,
                self.basis.smooth_fft_grid,
            )
            .map_err(|e| {
                ConfigError::Invalid(format!("basis.smooth_fft_grid / ecutrho_ry: {e}"))
            })?;
            let density = wavefunctions
                .density_basis_with_cutoff(&cell, dense)
                .map_err(|e| ConfigError::Invalid(format!("basis.ecutrho_ry: {e}")))?;
            (density, Some(spec))
        } else {
            (wavefunctions.density_basis(&cell)?, None)
        };
        let mut grid = FftGridSpec::new(&wavefunctions, &density, self.basis.fft_grid)?;
        if self.symmetry_map()?.is_some() {
            let ops = self.density_operations()?;
            if self.basis.fft_grid.is_some() && !dft_engine::grid_supports(grid.dims(), &ops) {
                return Err(ConfigError::Invalid("symmetry.fft_grid: explicit grid does not preserve translations/rotations; omit basis.fft_grid for automatic compatible dimensions".into()));
            }
            if self.basis.fft_grid.is_none() {
                let dims = dft_geometry::symmetry::compatible_fft_grid(grid.dims(), &ops)
                    .map_err(|e| ConfigError::Invalid(e.to_string()))?;
                grid = FftGridSpec::automatic_with_dims(&wavefunctions, &density, dims)?;
            }
        }
        let first = self.basis.first_resolved_kpoint()?;
        let wavefunctions = PlaneWaveBasis::at_k(&cell, cutoff, first)?;
        Ok(PreparedInput {
            cell,
            wavefunctions,
            density,
            grid,
            dual,
        })
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    const EXAMPLE: &str = include_str!("../../../examples/si_lda.toml");

    #[test]
    fn cuda_backend_p1_allowlist_and_negative_controls() {
        let pbe_base = EXAMPLE.replace("functional = \"lda-pz\"", "functional = \"pbe\"");
        let valid_p1_cuda =
            format!("{pbe_base}\n[scf]\ngamma_real = \"off\"\n[performance]\nbackend = \"cuda\"\n");
        // On non-CUDA builds, even a valid P1 CUDA input fails closed with a clear feature error.
        let res = Config::parse(&valid_p1_cuda);
        #[cfg(not(feature = "cuda"))]
        {
            let err = res.unwrap_err().to_string();
            assert!(err.contains("built without the `cuda` feature"), "{err}");
        }
        #[cfg(feature = "cuda")]
        {
            res.unwrap();
        }
        // Unknown backend is always rejected (never swallowed to default).
        let unknown = format!("{pbe_base}\n[performance]\nbackend = \"rocm\"\n");
        assert!(
            Config::parse(&unknown)
                .unwrap_err()
                .to_string()
                .contains("unknown backend")
        );
        // gpu_device on CPU is always rejected.
        let dev_cpu = format!("{pbe_base}\n[performance]\nbackend = \"cpu\"\ngpu_device = 0\n");
        assert!(
            Config::parse(&dev_cpu)
                .unwrap_err()
                .to_string()
                .contains("gpu_device cannot be set")
        );
        // Single Gamma without explicit gamma_real = "off" is rejected (both "on" and auto/omitted).
        let gamma_on =
            format!("{pbe_base}\n[scf]\ngamma_real = \"on\"\n[performance]\nbackend = \"cuda\"\n");
        assert!(
            Config::parse(&gamma_on)
                .unwrap_err()
                .to_string()
                .contains("gamma_real")
        );
        let gamma_auto = format!("{pbe_base}\n[performance]\nbackend = \"cuda\"\n");
        assert!(
            Config::parse(&gamma_auto)
                .unwrap_err()
                .to_string()
                .contains("gamma_real")
        );
        // LDA rejected on CUDA P1.
        let lda =
            format!("{EXAMPLE}\n[scf]\ngamma_real = \"off\"\n[performance]\nbackend = \"cuda\"\n");
        assert!(
            Config::parse(&lda)
                .unwrap_err()
                .to_string()
                .contains("xc.functional")
        );
        // Symmetry != off rejected.
        let sym = format!(
            "{pbe_base}\n[symmetry]\nmode = \"auto\"\n[scf]\ngamma_real = \"off\"\n[performance]\nbackend = \"cuda\"\n"
        );
        assert!(
            Config::parse(&sym)
                .unwrap_err()
                .to_string()
                .contains("symmetry.mode")
        );
        // Verification off rejected.
        let verify_off = format!(
            "{pbe_base}\n[scf]\ngamma_real = \"off\"\nverify = \"off\"\n[performance]\nbackend = \"cuda\"\n"
        );
        assert!(
            Config::parse(&verify_off)
                .unwrap_err()
                .to_string()
                .contains("scf.verify")
        );
        // Forces / stress rejected.
        let forces = format!(
            "{pbe_base}\n[scf]\ngamma_real = \"off\"\n[output]\nforces = true\n[performance]\nbackend = \"cuda\"\n"
        );
        assert!(
            Config::parse(&forces)
                .unwrap_err()
                .to_string()
                .contains("output.forces")
        );
        // Strict oracle rejected via env override.
        let mut cfg = Config::parse_unvalidated(&valid_p1_cuda).unwrap();
        let err = cfg
            .check_cuda_backend(|name| {
                (name == "BAANDI_REFERENCE_STRICT").then(|| std::ffi::OsString::from("on"))
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("strict_oracle"), "{err}");
        cfg.performance.clear();
        assert!(cfg.check_cuda_backend(|_| None).is_ok());
    }
    /// GB1: the default FD cap (no scf.nbands, no band_cap) is
    /// max(32, automatic start + two growth steps) of the largest channel
    /// target, so it always leaves empty states (odd or even N); explicit
    /// counts and caps are unchanged.
    #[test]
    fn fd_default_cap_exceeds_channel_target() {
        let fd = "[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.005\n";
        let parse = |tail: &str| Config::parse(&format!("{EXAMPLE}\n{fd}{tail}")).unwrap();
        let auto = parse("");
        // Cs2TcI6 (dev08): 75 electrons, n = 37.5; start 45, cap 65.
        assert_eq!(auto.fd_channel_target(75.).unwrap(), 37.5);
        assert_eq!(
            dft_engine::refscf::electronic::BandGrowth::automatic_initial(37.5),
            45
        );
        assert_eq!(auto.fd_band_count(37.5).unwrap(), 65);
        for electrons in 1..=400 {
            let n = auto.fd_channel_target(electrons as f64).unwrap();
            let cap = auto.fd_band_count(n).unwrap();
            assert!(
                cap as f64 > n && cap >= DEFAULT_FD_BAND_CAP,
                "N={electrons}"
            );
            assert!(
                cap >= dft_engine::refscf::electronic::BandGrowth::automatic_initial(n),
                "N={electrons}"
            );
        }
        // n <= 17: the historical 32 (n = 18 gives 22 -> 27 -> 33).
        assert_eq!(auto.fd_band_count(17.).unwrap(), 32);
        assert_eq!(auto.fd_band_count(18.).unwrap(), 33);
        assert_eq!(parse("band_cap=20\n").fd_band_count(37.5).unwrap(), 20);
        let explicit = parse("[scf]\nnbands=45\n");
        assert_eq!(explicit.fd_band_count(37.5).unwrap(), 45);
    }
    /// ADR 0057: a relaxation that moves atoms and sets no threshold runs at
    /// force_tol^2/3200 Ha (Bohr^2/Ha coefficient, never above the class or
    /// stress default, never below the floor); an explicit threshold wins and
    /// inputs without `[relax]` keep their thresholds exactly.
    #[test]
    fn relax_force_tied_default_threshold() {
        let path = |tail: &str| {
            let c = Config::parse(&format!("{EXAMPLE}\n{tail}")).unwrap();
            let p = c.scf_path_with(false).unwrap();
            (
                p.standard.unwrap().threshold_ha,
                p.threshold_source.unwrap(),
            )
        };
        let tol = crate::relax::default_force_tol_ha_bohr();
        let ions = path("[relax]\n");
        assert_eq!(
            ions,
            (
                crate::relax::force_default_threshold_ha(tol),
                "relax_force_default"
            )
        );
        assert!((ions.0 - 4.727e-11).abs() < 1e-14, "{}", ions.0);
        assert_eq!(
            path("[relax]\nforce_tol_ha_bohr=1e-4\n"),
            (
                crate::relax::force_default_threshold_ha(1e-4),
                "relax_force_default"
            )
        );
        // 1e-8 / 3200 Ha, to rounding.
        assert!((crate::relax::force_default_threshold_ha(1e-4) - 3.125e-12).abs() < 1e-24);
        // Loose tolerances never loosen the class default; tiny ones stop at the floor.
        assert_eq!(path("[relax]\nforce_tol_ha_bohr=1e-2\n"), (5e-9, "default"));
        assert_eq!(
            path("[relax]\nforce_tol_ha_bohr=1e-7\n"),
            (dft_engine::StandardProfile::FLOOR_HA, "relax_force_default")
        );
        assert_eq!(
            path("[relax]\nmode='ions_cell'\n"),
            (
                crate::relax::force_default_threshold_ha(tol),
                "relax_force_default"
            )
        );
        assert_eq!(
            path("[relax]\nmode='ions_cell'\nforce_tol_ha_bohr=1e-3\n"),
            (STRESS_DEFAULT_THRESHOLD_HA, "stress_default")
        );
        assert_eq!(
            path("[relax]\nmode='cell'\n"),
            (STRESS_DEFAULT_THRESHOLD_HA, "stress_default")
        );
        assert_eq!(
            path("[scf]\nstandard_threshold_ha=5e-9\n[relax]\n"),
            (5e-9, "user")
        );
        assert_eq!(path(""), (5e-9, "default"));
        assert_eq!(
            path("[output]\nstress=true\n"),
            (STRESS_DEFAULT_THRESHOLD_HA, "stress_default")
        );
    }
    #[test]
    fn density_group_contract_and_metadata() {
        let base = EXAMPLE.replace(
            "kpoints = [[0.0, 0.0, 0.0]]",
            "kgrid = [4,4,4]\nkshift = [0.5,0.5,0.5]",
        );
        let parse = |tail: &str| Config::parse(&format!("{base}\n{tail}\n")).unwrap();
        assert_eq!(parse("").symmetry.density_group, DensityGroup::Mesh);
        assert!(Config::parse(&format!("{base}\n[symmetry]\ndensity_group='typo'\n")).is_err());
        for tail in [
            "[symmetry]\ndensity_group='crystal'",
            "[symmetry]\nmode='off'\ndensity_group='crystal'",
            "[symmetry]\nmode='auto'\ndensity_group='crystal'\n[output]\nforces=true",
            "[symmetry]\nmode='auto'\ndensity_group='crystal'\n[output]\nstress=true",
            "[symmetry]\nmode='auto'\ndensity_group='crystal'\n[spin]\nmode='collinear'",
        ] {
            assert!(
                Config::parse(&format!("{base}\n{tail}\n"))
                    .unwrap_err()
                    .to_string()
                    .contains("density_group")
            );
        }
        let mesh = parse("[symmetry]\nmode='auto'");
        let crystal = parse("[symmetry]\nmode='auto'\ndensity_group='crystal'");
        assert_eq!(
            mesh.resolved_points().unwrap(),
            crystal.resolved_points().unwrap()
        );
        let m = mesh.symmetry_json().unwrap().unwrap();
        let c = crystal.symmetry_json().unwrap().unwrap();
        assert_eq!(m["operations"], c["operations"]);
        assert_eq!(m["orbit_map"], c["orbit_map"]);
        // GT2 (ADR 0051): the point-wise default reduces with all 48
        // operations (12 preserve the shifted mesh; the orbits and hence the
        // 10 k are the same), so the "mesh" density group is the crystal group.
        assert_eq!(m["density_operations_count"], 48);
        assert_eq!(m["k_reduction"]["applied"], "pointwise_crystal");
        assert_eq!(m["k_reduction"]["mesh_preserving_operations_count"], 12);
        assert_eq!(m["k_reduction"]["irreducible_k_count"], 10);
        {
            let _mesh = dft_numerics::switches::RunConfig::from_pairs(&[("k_reduction", "mesh")])
                .unwrap()
                .enter();
            let old = parse("[symmetry]\nmode='auto'");
            let o = old.symmetry_json().unwrap().unwrap();
            assert_eq!(o["density_operations_count"], 12);
            assert_eq!(o["k_reduction"]["applied"], "mesh_subgroup");
            assert_eq!(
                old.resolved_points().unwrap(),
                mesh.resolved_points().unwrap()
            );
        }
        assert_eq!(c["density_operations_count"], 48);
        assert_eq!(c["density_operations"].as_array().unwrap().len(), 48);
        assert_eq!(c["density_group"], "crystal");
        assert_eq!(crystal.prepare().unwrap().grid.dims(), [32; 3]);
        let bad = base.replace("[basis]", "[basis]\nfft_grid=[25,25,25]");
        let bad = Config::parse(&format!(
            "{bad}\n[symmetry]\nmode='auto'\ndensity_group='crystal'\n"
        ))
        .unwrap();
        // GS1C: an explicit grid that cannot carry the diamond quarter
        // translations keeps the grid-preserving subgroup instead of rejecting.
        assert_eq!(bad.prepare().unwrap().grid.dims(), [25; 3]);
        let kept = bad.density_operations().unwrap();
        assert_eq!(kept.len(), 24); // Td: the quarter-translation half is dropped.
        assert!(dft_geometry::symmetry::preserves_fft_grid([25; 3], &kept));
        assert_eq!(
            bad.symmetrization.as_ref().unwrap().dropped_for_grid,
            48 - kept.len()
        );
    }

    /// User decision 2026-11-16: the profile key is removed; every value of it
    /// (including the old "strict" and "standard") fails with a message that
    /// names the replacement controls.
    #[test]
    fn removed_convergence_profile_key_is_a_clear_error() {
        for value in ["'strict'", "'standard'", "'typo'", "1"] {
            let err = Config::parse(&format!(
                "{EXAMPLE}\n[scf]\nconvergence_profile = {value}\n"
            ))
            .unwrap_err()
            .to_string();
            for needle in [
                "convergence_profile was removed",
                "scf.standard_threshold_ha",
                "scf.verify",
                "BAANDI_REFERENCE_STRICT",
            ] {
                assert!(err.contains(needle), "{value}: {err}");
            }
        }
    }
    #[test]
    fn example_and_units_and_rows() {
        let input = Config::parse(EXAMPLE).unwrap();
        let prepared = input.prepare().unwrap();
        assert_eq!(prepared.wavefunctions.cutoff(), Hartree(15.));
        assert!(!prepared.grid.overridden());
        let rows = "[[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0]]";
        let changed = EXAMPLE.replace("angstrom", "bohr").replace(
            "[[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]",
            rows,
        );
        let c = Config::parse(&changed).unwrap();
        assert_eq!(
            c.cell().unwrap().fractional_to_cartesian_bohr([1., 0., 0.]),
            [2., 1., 0.]
        );
        let changed = EXAMPLE.replace("kpoints =", "fft_grid = [27, 27, 27]\nkpoints =");
        assert!(
            Config::parse(&changed)
                .unwrap()
                .prepare()
                .unwrap()
                .grid
                .overridden()
        );
    }

    #[test]
    fn kpoint_fast_helpers_match_resolve_kpoints_bit_for_bit() {
        // Verify `first_resolved_kpoint`, `symmetry_full_mesh`, `validate_kpoints`,
        // and `symmetry_json` multiplicities match full resolution bit-for-bit.
        let cases = [
            "kpoints = [[0.0, 0.0, 0.0]]",
            "kgrid = [4, 4, 4]\nkshift = [0.0, 0.0, 0.0]",
            "kgrid = [4, 4, 4]\nkshift = [0.5, 0.5, 0.5]",
            "kgrid = [3, 4, 5]\nkshift = [0.0, 0.5, 0.0]\nktime_reversal = false",
            "kpoints = [[1.25, -0.5, 0.0, 0.5], [-0.25, 0.5, 0.0, 0.5]]\nktime_reversal = true",
            "kpoints = [[1.25, -0.5, 0.0, 0.5], [-0.25, 0.5, 0.0, 0.5]]\nktime_reversal = false",
        ];
        for snippet in cases {
            let text = EXAMPLE.replace("kpoints = [[0.0, 0.0, 0.0]]", snippet);
            let cfg = Config::parse(&text).unwrap();
            cfg.basis.validate_kpoints().unwrap();
            let first = cfg.basis.first_resolved_kpoint().unwrap();
            let full = cfg.basis.resolve_kpoints().unwrap();
            for (axis, (&a, &b)) in first.iter().zip(&full[0].fractional).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "snippet={snippet} axis={axis}");
            }
        }

        // Verify symmetry_json multiplicities match orbit_map counts exactly.
        let sym_text = format!(
            "{}\n[symmetry]\nmode = \"auto\"\n",
            EXAMPLE.replace(
                "kpoints = [[0.0, 0.0, 0.0]]",
                "kgrid = [6, 6, 6]\nkshift = [0.0, 0.0, 0.0]"
            )
        );
        let cfg = Config::parse(&sym_text).unwrap();
        let sym_json = cfg.symmetry_json().unwrap().unwrap();
        let map = cfg.symmetry_map().unwrap().unwrap();
        let points = sym_json["points"].as_array().unwrap();
        assert_eq!(points.len(), map.points.len());
        for (i, pt) in points.iter().enumerate() {
            let expected = map
                .entries
                .iter()
                .filter(|e| e.representative_id == i)
                .count();
            assert_eq!(pt["multiplicity"].as_u64().unwrap() as usize, expected);
        }

        // Verify symmetry_full_mesh still rejects invalid basis k-point combinations.
        for bad in [
            "kgrid = [0, 2, 2]",
            "kgrid = [2, 2, 2]\nkshift = [0.25, 0.0, 0.0]",
            "kgrid = [2, 2, 2]\nkpoints = [[0.1, 0.0, 0.0, 1.0]]",
            "kshift = [0.5, 0.5, 0.5]\nkpoints = [[0.0, 0.0, 0.0]]",
        ] {
            let text = format!(
                "{}\n[symmetry]\nmode = \"auto\"\n",
                EXAMPLE.replace("kpoints = [[0.0, 0.0, 0.0]]", bad)
            );
            assert!(Config::parse(&text).is_err(), "accepted invalid {bad}");
        }
    }

    #[test]
    fn validate_rejects_explicit_kpoints_post_tr_weight_drift() {
        // 10,000 copies of [0, 0, 0, 0.0001] pass the unreduced pairwise weight
        // sum check, but linear accumulation into one representative during
        // time-reversal reduction drifts beyond 1e-14 and must be rejected by
        // `Config::validate()`.
        let mut cfg = Config::parse_unvalidated(EXAMPLE).unwrap();
        cfg.basis.kgrid = None;
        cfg.basis.kpoints = Some(vec![vec![0.0, 0.0, 0.0, 0.0001]; 10_000]);
        cfg.basis.ktime_reversal = Some(true);
        assert!(
            cfg.basis.unreduced_kpoints().is_ok(),
            "precondition: unreduced pairwise sum must pass"
        );
        assert!(
            cfg.validate().is_err(),
            "Config::validate() must reject explicit kpoints whose post-TR reduced weight sum drifts past 1e-14"
        );

        // Without time-reversal reduction, the unreduced explicit list remains valid.
        cfg.basis.ktime_reversal = Some(false);
        assert!(cfg.validate().is_ok());
    }
    #[test]
    fn rejects_invalid_inputs() {
        for (from, to) in [
            ("ecutwfc_ry = 30.0", "ecutwfc_ry = 0.0"),
            ("ecutwfc_ry = 30.0", "ecutwfc_ry = -1.0"),
            ("ecutwfc_ry = 30.0", "ecutwfc_ry = nan"),
            ("ecutwfc_ry = 30.0", "ecutwfc_ry = inf"),
            ("kpoints = [[0.0, 0.0, 0.0]]", "kpoints = [[0.1, 0.0, 0.0]]"),
            ("kpoints = [[0.0, 0.0, 0.0]]", "kpoints = []"),
            (
                "kpoints = [[0.0, 0.0, 0.0]]",
                "kpoints = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]",
            ),
            ("kpoints = [[0.0, 0.0, 0.0]]", "kpoints = [[nan, 0.0, 0.0]]"),
            ("angstrom", "meter"),
            ("lda-pz", "unsupported-xc"),
            ("species = \"Si\"", "species = \"C\""),
            (
                "fractional = [0.25, 0.25, 0.25]",
                "fractional = [0.25, 0.25]",
            ),
            (
                "fractional = [0.25, 0.25, 0.25]",
                "fractional = [inf, 0.25, 0.25]",
            ),
            ("2.715", "nan"),
        ] {
            assert!(EXAMPLE.contains(from));
            assert!(
                Config::parse(&EXAMPLE.replace(from, to)).is_err(),
                "accepted {to}"
            );
        }
        let small = EXAMPLE.replace("kpoints =", "fft_grid = [1, 1, 1]\nkpoints =");
        assert!(matches!(
            Config::parse(&small).unwrap().prepare(),
            Err(ConfigError::Basis(BasisError::GridTooSmall { .. }))
        ));
    }
    #[test]
    fn unknown_fields_rejected_at_every_level() {
        assert!(Config::parse(&format!("typo = 1\n{EXAMPLE}")).is_err());
        for header in ["[system]", "[[system.atoms]]", "[basis]", "[xc]"] {
            assert!(
                Config::parse(&EXAMPLE.replace(header, &format!("{header}\ntypo = 1"))).is_err()
            );
        }
        for section in ["scf", "output"] {
            assert!(Config::parse(&format!("{EXAMPLE}\n[{section}]\ntypo = 1\n")).is_err());
        }
        // Pseudopotentials intentionally permits arbitrary species keys, but values are paths.
        assert!(
            Config::parse(&EXAMPLE.replace("Si = \"/absolute/path/to/Si.UPF\"", "Si = 1")).is_err()
        );
    }
    #[test]
    fn mixing_strategy_parameters_and_expressions() {
        let parse = |keys: &str| {
            Config::parse(&format!("{EXAMPLE}\n[scf]\n{keys}\n"))
                .unwrap()
                .scf
                .unwrap()
        };
        assert!(matches!(
            parse("").mixing_strategy().unwrap(),
            dft_engine::Mixing::Pulay {
                beta: 0.3,
                history: 6
            }
        ));
        let keys = "mixing='pulay'\nmixing_beta='1/2'\nmixing_history='2*3'";
        assert!(matches!(
            parse(keys).mixing_strategy().unwrap(),
            dft_engine::Mixing::Pulay {
                beta: 0.5,
                history: 6
            }
        ));
        for keys in [
            "mixing='kerker-pulay'",
            "mixing='linear'",
            "mixing='unknown'",
            "mixing_q0_inverse_bohr=1.0",
        ] {
            assert!(
                Config::parse(&format!("{EXAMPLE}\n[scf]\n{keys}\n")).is_err(),
                "{keys}"
            );
        }
    }
    #[test]
    fn typed_optional_sections() {
        let optional = "\n[scf]\nmax_iterations = 80\nmixing = 'pulay'\nstandard_threshold_ha = 1e-8\nmixing_beta = 0.3\n[output]\ndirectory = 'results'\n";
        assert!(Config::parse(&format!("{EXAMPLE}{optional}")).is_ok());
        assert!(Config::parse(&format!("{EXAMPLE}\n[scf]\n[output]\n")).is_ok());
        for (from, to) in [
            ("max_iterations = 80", "max_iterations = '7/2'"),
            ("mixing = 'pulay'", "mixing = 1"),
            (
                "standard_threshold_ha = 1e-8",
                "standard_threshold_ha = 'small'",
            ),
            ("mixing_beta = 0.3", "mixing_beta = '1/0'"),
            ("directory = 'results'", "directory = 1"),
        ] {
            assert!(Config::parse(&format!("{EXAMPLE}{}", optional.replace(from, to))).is_err());
        }
        // Reject all superseded provisional keys, even when their types are valid.
        for section in [
            "[scf]\nmax_iter = 80",
            "[scf]\nenergy_tol_ha = 1e-8",
            "[scf]\ndensity_tol = 1e-6",
            "[output]\nprefix = 'si'",
            "[output]\nverbosity = 1",
        ] {
            assert!(Config::parse(&format!("{EXAMPLE}\n{section}\n")).is_err());
        }
    }
    #[test]
    fn threading_input() {
        for threads in [0, 1, 2, 8] {
            let config =
                Config::parse(&format!("{EXAMPLE}\n[scf]\nthreads = {threads}\n")).unwrap();
            assert_eq!(config.scf.unwrap().threads, Some(threads));
        }
        for invalid in ["-1", "1.5", "true", "'two'", "[2]", "9223372036854775808"] {
            assert!(Config::parse(&format!("{EXAMPLE}\n[scf]\nthreads = {invalid}\n")).is_err());
        }
        assert!(Config::parse(EXAMPLE).unwrap().scf.is_none());
    }
    #[test]
    fn solvation_input_validation() {
        assert!(Config::parse(EXAMPLE).unwrap().solvation.is_none());

        // Empty `[solvation]` resolves to VASPsol water + DirectPcg defaults.
        let default_cfg = Config::parse(&format!("{EXAMPLE}\n[solvation]\n")).unwrap();
        let eng = default_cfg
            .solvation
            .as_ref()
            .unwrap()
            .to_engine_config()
            .unwrap();
        assert_eq!(eng, dft_engine::SolvationConfig::default());

        // SCCS + FisicaroPcg + custom physical/solver overrides.
        let sccs_cfg = Config::parse(&format!(
            "{EXAMPLE}\n[solvation]\nmodel = 'sccs'\nepsilon_bulk = 42.0\nrho_min_bohr3 = 2e-4\nrho_max_bohr3 = 2e-3\nlog_epsilon = false\nkappa_inv_bohr = 0.05\ntau_ha_bohr2 = 1e-5\nbeta_ha_bohr3 = -1e-6\nsolver = 'fisicaro_pcg'\ntolerance = 1e-11\nmax_iterations = 400\nwarm_start = false\nadaptive_tolerance = false\nionic_width_bohr = 0.55\n"
        ))
        .unwrap();
        let eng = sccs_cfg
            .solvation
            .as_ref()
            .unwrap()
            .to_engine_config()
            .unwrap();
        assert_eq!(eng.params.epsilon_bulk, 42.0);
        assert_eq!(eng.params.kappa_inv_bohr, 0.05);
        assert_eq!(eng.params.tau_ha_bohr2, 1e-5);
        assert_eq!(eng.params.beta_ha_bohr3, -1e-6);
        assert_eq!(
            eng.params.cavity,
            dft_physics::solvation::CavityModel::Sccs {
                rho_min_bohr3: 2e-4,
                rho_max_bohr3: 2e-3,
                log_epsilon: false,
            }
        );
        assert_eq!(
            eng.solver.kind,
            dft_physics::solvation::SolverKind::FisicaroPcg
        );
        assert_eq!(eng.solver.tolerance, 1e-11);
        assert_eq!(eng.solver.max_iterations, 400);
        assert!(!eng.solver.warm_start);
        assert!(!eng.adaptive_tolerance);
        assert_eq!(eng.ionic_width_bohr, 0.55);

        // Reject unknown fields, unknown models/solvers, cross-model keys, and invalid values.
        for bad in [
            "[solvation]\nunknown_key = 1\n",
            "[solvation]\nmodel = 'pcm'\n",
            "[solvation]\nsolver = 'hybrid_fisicaro_direct'\n",
            "[solvation]\nrho_min_bohr3 = 1e-4\n",
            "[solvation]\nmodel = 'vaspsol'\nlog_epsilon = true\n",
            "[solvation]\nmodel = 'sccs'\nnc_bohr3 = 0.0025\n",
            "[solvation]\nmodel = 'sccs'\nsigma = 0.6\n",
            "[solvation]\nepsilon_bulk = 0.5\n",
            "[solvation]\nionic_width_bohr = 0.0\n",
            "[solvation]\ntolerance = 0.0\n",
            "[solvation]\nmax_iterations = 0\n",
            "[solvation]\nmodel = 'sccs'\nrho_min_bohr3 = 2e-3\nrho_max_bohr3 = 1e-3\n",
        ] {
            assert!(
                Config::parse(&format!("{EXAMPLE}\n{bad}")).is_err(),
                "expected invalid solvation config to be rejected: {bad}"
            );
        }
    }
}

/// Optional fixed-density band path, with raw numeric values in the stated units.
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Bands {
    pub preset: Option<String>,
    pub points: Option<Vec<PathPoint>>,
    pub points_per_segment: Option<usize>,
    pub spacing_inv_bohr: Option<f64>,
    pub nbands: Option<usize>,
    pub eigen_tolerance_ha: Option<f64>,
    pub max_iterations: Option<usize>,
}
/// `[nscf]` (R1, `docs/roadmap/rpa-crpa-plan.md` 3.6): bands per channel and
/// k, the solver, the residual certificate and an optional Gamma-centered
/// full k mesh (no symmetry reduction); without `k_mesh` the `[basis]` k
/// points are used.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Nscf {
    pub bands: usize,
    /// "davidson" | "dense" | "chebyshev" (default "dense").
    pub band_solver: Option<String>,
    /// Default 1e-6 Ha.
    pub eigen_tolerance_ha: Option<f64>,
    pub k_mesh: Option<[usize; 3]>,
    /// Chebyshev only: uncertified buffer columns (default max(8, bands/10)).
    pub buffer_bands: Option<usize>,
    /// Chebyshev only: filter degree (default 10).
    pub filter_degree: Option<usize>,
    /// Chebyshev only: sweeps before failure (default 300).
    pub max_iterations: Option<usize>,
}
/// `[response]` (R2, `docs/roadmap/rpa-crpa-plan.md` 3.6), minimal key set:
/// the optical-limit dielectric tensor on a Gamma-centred full k mesh.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Response {
    /// Response sphere |G|^2/2 <= ecut_chi_ha (Ha), at most 4 x the
    /// wavefunction cutoff.
    pub ecut_chi_ha: f64,
    /// "auto" (= N_G(ecut_chi), clamped to the smallest k basis) or a count.
    pub bands: Option<toml::Value>,
    /// "dense" (default) | "chebyshev".
    pub band_solver: Option<String>,
    pub k_mesh: [usize; 3],
    /// "kp" (default and only production value).
    pub head: Option<String>,
    /// Headline tensor with (default) or without local fields; both are
    /// always written.
    pub local_fields: Option<bool>,
    /// NSCF residual certificate (Ha), default 1e-6.
    pub eigen_tolerance_ha: Option<f64>,
    pub frequency: Option<ResponseFrequency>,
}
/// `[rpa]` (R3, `docs/roadmap/rpa-crpa-plan.md` 3.6, ADR 0055), minimal key
/// set; the k mesh, bands, band solver, tolerance and frequency grid come
/// from `[response]`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rpa {
    /// Response cutoffs (Ha), ascending, each <= 4 x the wavefunction
    /// cutoff; default `[response.ecut_chi_ha]`. Two or more give the
    /// `(E_cut^chi)^{-3/2}` extrapolation.
    pub ecut_chi_ha_series: Option<Vec<f64>>,
    /// Lebedev order of the q -> 0 direction average: 6, 14, 26 (default) or 50.
    pub q0_directions: Option<usize>,
    /// q reduction: "crystal" (default), "time-reversal" or "none".
    pub q_symmetry: Option<String>,
    /// Response sphere at finite q: "q+G" (default, |q+G|^2/2 <= ecut_chi)
    /// or "G" (one Miller set |G|^2/2 <= ecut_chi for every q; oracle matching).
    pub response_sphere: Option<String>,
}
/// `[subspace]` (R4a, `docs/roadmap/rpa-crpa-plan.md` 2.8, 3.6; ADR 0059):
/// atomic-orbital projection onto a band window with Loewdin
/// orthonormalization and Wigner-Seitz real-space hoppings.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Subspace {
    /// "atomic-projection" (R4a default; "wannier90" added in R4b).
    pub method: Option<String>,
    /// Gamma-centred uniform k mesh; defaults to `[response].k_mesh` if present.
    pub k_mesh: Option<[usize; 3]>,
    /// NSCF bands per k; default max(occupied + 8, occupied + n_orb).
    pub bands: Option<usize>,
    /// "dense" (default) | "davidson" | "chebyshev".
    pub band_solver: Option<String>,
    /// NSCF residual certificate (Ha), default 1e-6.
    pub eigen_tolerance_ha: Option<f64>,
    /// Energy window [min, max] in Ha relative to the reference energy (VBM).
    pub window_ha: Option<[f64; 2]>,
    /// Explicit 1-based inclusive band index range [first, last].
    pub band_range: Option<[usize; 2]>,
    /// Optional inner frozen energy window [min, max] in Ha relative to the
    /// reference energy (VBM or Fermi level) for SMV disentanglement.
    pub frozen_window_ha: Option<[f64; 2]>,
    /// Maximum iterations for SMV frozen-window disentanglement (default 200).
    pub disentangle_max_iter: Option<usize>,
    /// Linear mixing factor in (0, 1] for SMV disentanglement (default 0.5).
    pub disentangle_mix: Option<f64>,
    /// Convergence tolerance on |Delta Omega_I| in Bohr^2 for SMV disentanglement (default 1e-10).
    pub disentangle_tol: Option<f64>,
    /// Minimum acceptable overlap eigenvalue of S = A^H A (default 1e-10).
    pub singular_tolerance: Option<f64>,
    /// Single-selector shorthand (plan 3.6): species label.
    pub species: Option<String>,
    /// Optional 0-based atom indices matching `species`.
    pub atoms: Option<Vec<usize>>,
    /// Optional angular momentum `l in 0..=3`.
    pub l: Option<usize>,
    /// Optional UPF PSWFC channel label.
    pub channel: Option<String>,
    /// Orbital names or shorthands (e.g. `["dxy", "dyz", "dxz"]`, `["sp3"]`).
    pub orbitals: Option<Vec<String>>,
    /// Multi-selector projection list (alternative to shorthand keys).
    pub projections: Vec<SubspaceProjection>,
    /// R4b (`baandi wannier-export` / `method = "wannier90"`): Wannier90 seedname (default `"baandi"`).
    pub seedname: Option<String>,
    /// R4b (`baandi wannier-export`): optional `.nnkp` file written by `wannier90.x -pp`.
    pub nnkp: Option<PathBuf>,
    /// R4b (`method = "wannier90"`): directory holding `<seedname>_u.mat` (and optional `_u_dis.mat`).
    pub wannier_dir: Option<PathBuf>,
    /// R4b (`method = "wannier90"`): semi-unitarity tolerance `max |U^H U - I|` (default 1e-8).
    pub gauge_tolerance: Option<f64>,
    /// R4A-PROJECTORS (`atomic-projection`): write the real-space functions
    /// as XSF (`subspace_wf_<i>.xsf`; default false).
    pub write_functions: Option<bool>,
    /// Cells on each side of the home cell in the function box (default 1).
    pub function_margin: Option<usize>,
    /// R4-SLICE1B (`atomic-projection`, spin-unpolarized): write the Loewdin
    /// gauge in the Wannier90 `_u.mat` / `_u_dis.mat` layout
    /// (`subspace_u.mat` = identity, `subspace_u_dis.mat` = U(k) over all
    /// solved bands, zero outside the window; full f64 precision), so the
    /// same gauge can be imported through `method = "wannier90"` (default false).
    pub write_gauge: Option<bool>,
}
/// `[crpa]` (R4B-CRPA slice 1, `docs/roadmap/crpa-r4-design.md` section 7,
/// ADR 0063): constrained RPA on-site tensors of the `[subspace]` functions.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Crpa {
    /// "weighted" (default, c = 1 - p_n p_m) | "band" (window exclusion).
    pub scheme: Option<String>,
    /// Response sphere |q+G|^2/2 <= ecut_chi_ha (Ha); default `[response].ecut_chi_ha`.
    pub ecut_chi_ha: Option<f64>,
    /// Bare-tensor sphere: "density" (default: 4 E_cut, clipped to the
    /// density grid), "same" (= ecut_chi_ha) or a value in Ha.
    pub ecut_bare_ha: Option<toml::Value>,
    /// NSCF bands (default `[subspace].bands`; must agree when both are set).
    pub bands: Option<usize>,
    /// "static" (default, w = 0) | "grid" (w = 0 plus the mapped Gauss-Legendre grid).
    pub frequencies: Option<String>,
    /// Grid nodes in "grid" mode (default 12).
    pub frequency_points: Option<usize>,
    /// Grid scale in Ha (default: the R2 rule from the computed spectrum).
    pub omega0_ha: Option<f64>,
    /// q = 0 head: "madelung" (default) | "mini-bz" | "sphere".
    pub q0: Option<String>,
    /// R shells beyond on-site (slice 1: 0 only).
    pub neighbors: Option<usize>,
    /// "auto" (slice 1: spin-unpolarized densities only).
    pub spin: Option<String>,
    /// Constrained-gap guard floor |D| (Ha), default 1e-6.
    pub gap_floor_ha: Option<f64>,
    /// Right bands per transition unit (default 32).
    pub band_block: Option<usize>,
    /// Occupation floor of the left band list (fraction of the channel
    /// maximum occupation; default 1e-12, 0 = exhaustive f > 0; inactive for
    /// fixed occupations; ADR 0063 amendment item 7).
    pub occupation_floor: Option<f64>,
}
/// `[transport]` (Transport T1, ADR 0073): 3D bulk linearized Boltzmann
/// electronic transport in the constant relaxation time approximation (CRTA)
/// from verified serial NC pure-PW NSCF bands on a uniform full-BZ k-mesh.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Transport {
    /// Temperatures in Kelvin (positive finite values; default `[300.0]`).
    pub temperatures_k: Option<Vec<f64>>,
    /// Chemical potentials in eV relative to `mu_reference` (default `[0.0]`).
    pub mu_ev: Option<Vec<f64>>,
    /// Energy reference for `mu_ev`: "fermi" (default), "absolute", or "vbm".
    pub mu_reference: Option<String>,
    /// Uniform full-BZ k-mesh `[nx, ny, nz]` (no symmetry reduction).
    /// Falls back to `[nscf].k_mesh` or `[basis].kgrid` when absent.
    pub k_mesh: Option<[usize; 3]>,
    /// Optional Monkhorst-Pack shift `[sx, sy, sz]` (`0.0` or `0.5`; default `[0.0, 0.0, 0.0]`).
    pub k_shift: Option<[f64; 3]>,
    /// NSCF bands per k point (default `ceil(electrons / 2) + 8`, clamped to k basis).
    pub bands: Option<usize>,
    /// NSCF eigensolver: "dense" (default), "davidson", or "chebyshev".
    pub band_solver: Option<String>,
    /// Fresh NSCF residual certificate in Ha (default `1e-10`).
    pub eigen_tolerance_ha: Option<f64>,
    /// Eigenvalue gap (Ha) below which adjacent bands form a degenerate cluster (default `1e-5`).
    pub degeneracy_tolerance_ha: Option<f64>,
    /// Required headroom `(e_top - mu) / (k_B T)` above `mu` (default `20.0`).
    pub thermal_window_kt: Option<f64>,
    /// Minimum reciprocal condition number `lambda_min / lambda_max` of `L_0` (default `1e-12`).
    pub singular_rcond: Option<f64>,
    /// Brillouin-zone k-space quadrature: `"tricubic_hermite"` (default; qualified
    /// route for tested 3D non-magnetic NC pure-PW fixed-mu bcc Na and n-type MgO
    /// only) or `"direct"` (diagnostic/unconverged uninterpolated sum; formula and
    /// same-grid reference only, not supported production accuracy).
    pub quadrature: Option<String>,
    /// Per-axis sub-cell subdivisions for `quadrature = "tricubic_hermite"`
    /// (default `12`; disallowed with `quadrature = "direct"`).
    pub subgrid: Option<usize>,
}

impl Transport {
    /// Fail-closed preflight validation of `[transport]` table fields so
    /// `baandi validate` and single-entry `baandi -i` reject invalid transport
    /// mode/option combinations before SCF.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let invalid = |m: String| Err(ConfigError::Invalid(m));
        if let Some(temps) = &self.temperatures_k
            && (temps.is_empty() || temps.iter().any(|t| !t.is_finite() || *t <= 0.0))
        {
            return invalid(
                "transport.temperatures_k must be non-empty, finite, and strictly positive (K)"
                    .into(),
            );
        }
        if let Some(mus) = &self.mu_ev
            && (mus.is_empty() || mus.iter().any(|m| !m.is_finite()))
        {
            return invalid("transport.mu_ev must be non-empty and finite (eV)".into());
        }
        if let Some(mu_ref) = self.mu_reference.as_deref()
            && dft_engine::transport::MuReference::parse(mu_ref).is_none()
        {
            return invalid(format!(
                "transport.mu_reference = {mu_ref:?}: use \"fermi\", \"absolute\", or \"vbm\""
            ));
        }
        if let Some(solver) = self.band_solver.as_deref()
            && dft_engine::refscf::nscf::BandSolver::parse(solver).is_none()
        {
            return invalid(format!(
                "transport.band_solver = {solver:?}: use dense, davidson, or chebyshev"
            ));
        }
        let quad = self.quadrature.as_deref().unwrap_or("tricubic_hermite");
        match quad {
            "tricubic_hermite" => {
                if let Some(0) = self.subgrid {
                    return invalid(
                        "transport.subgrid must be >= 1 for quadrature = \"tricubic_hermite\""
                            .into(),
                    );
                }
                if let Some(k_mesh) = self.k_mesh
                    && k_mesh.iter().any(|&n| n < 2)
                {
                    return invalid(format!(
                        "transport: quadrature = \"tricubic_hermite\" requires k_mesh dimensions >= 2 (got {k_mesh:?}); use explicit quadrature = \"direct\" only for diagnostic/same-grid checks"
                    ));
                }
            }
            "direct" => {
                if self.subgrid.is_some() {
                    return invalid(
                        "transport.subgrid is only supported with quadrature = \"tricubic_hermite\""
                            .into(),
                    );
                }
            }
            other => {
                return invalid(format!(
                    "transport.quadrature = {other:?}: use \"tricubic_hermite\" or \"direct\""
                ));
            }
        }
        if let Some(tol) = self.eigen_tolerance_ha
            && (!tol.is_finite() || tol <= 0.0)
        {
            return invalid("transport.eigen_tolerance_ha must be finite and positive".into());
        }
        if let Some(tol) = self.degeneracy_tolerance_ha
            && (!tol.is_finite() || tol < 0.0)
        {
            return invalid(
                "transport.degeneracy_tolerance_ha must be finite and non-negative".into(),
            );
        }
        if let Some(win) = self.thermal_window_kt
            && (!win.is_finite() || win <= 0.0)
        {
            return invalid("transport.thermal_window_kt must be finite and positive".into());
        }
        if let Some(rc) = self.singular_rcond
            && (!rc.is_finite() || rc <= 0.0 || rc >= 1.0)
        {
            return invalid("transport.singular_rcond must lie strictly in (0, 1)".into());
        }
        Ok(())
    }
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubspaceProjection {
    pub species: String,
    pub atoms: Option<Vec<usize>>,
    pub l: Option<usize>,
    pub channel: Option<String>,
    pub orbitals: Option<Vec<String>>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseFrequency {
    /// "gauss-legendre" (default and only value; minimax later).
    pub grid: Option<String>,
    /// Gauss-Legendre points (default 16).
    pub points: Option<usize>,
    /// "auto" (default) or a scale in Ha.
    pub omega0_ha: Option<toml::Value>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathPoint {
    pub label: String,
    pub fractional: [f64; 3],
    #[serde(default)]
    pub break_before: bool,
}
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Dos {
    pub dos_kgrid: Option<[usize; 3]>,
    pub sigma_ev: Option<f64>,
    pub spacing_ev: Option<f64>,
    pub window_ev: Option<[f64; 2]>,
    pub nbands: Option<usize>,
    pub eigen_tolerance_ha: Option<f64>,
    pub max_iterations: Option<usize>,
}

/// Independent research options; omission preserves the existing conventions.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Pseudo {
    pub local_mesh: Option<String>,
    pub radial_even_rule: Option<String>,
}
impl Pseudo {
    pub fn local_mesh(&self) -> Result<dft_engine::LocalMesh, ConfigError> {
        match self.local_mesh.as_deref().unwrap_or("baandi") {
            "baandi" => Ok(dft_engine::LocalMesh::Baandi),
            "qe_like" => Ok(dft_engine::LocalMesh::QeLike),
            "qe_like_g0" => Ok(dft_engine::LocalMesh::QeLikeG0),
            _ => Err(ConfigError::Invalid(
                "pseudo.local_mesh must be baandi, qe_like or qe_like_g0".into(),
            )),
        }
    }
    pub fn radial_even_rule(&self) -> Result<dft_engine::RadialEvenRule, ConfigError> {
        match self.radial_even_rule.as_deref().unwrap_or("simpson_3_8") {
            "simpson_3_8" => Ok(dft_engine::RadialEvenRule::Simpson3_8),
            "simpson_quadratic_end" => Ok(dft_engine::RadialEvenRule::SimpsonQuadraticEnd),
            _ => Err(ConfigError::Invalid(
                "pseudo.radial_even_rule must be simpson_3_8 or simpson_quadratic_end".into(),
            )),
        }
    }
}
