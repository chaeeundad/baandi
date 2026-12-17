//! Shared CLI preflight. No SCF problem, orbital arrays or density files are opened.
use super::{Config, ConfigError};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_numerics::switches::{InitProfile, RunCounter as IC};
use dft_units::Hartree;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub path: PathBuf,
    pub element: Option<String>,
    #[serde(default)]
    pub allow_element_mismatch: bool,
}

pub fn normalize(value: &mut toml::Value) -> Result<BTreeMap<String, Identity>, ConfigError> {
    let mut identities = BTreeMap::new();
    if let Some(table) = value
        .get_mut("pseudopotentials")
        .and_then(toml::Value::as_table_mut)
    {
        for (label, entry) in table {
            if entry.is_table() {
                let identity: Identity = entry.clone().try_into()?;
                *entry = toml::Value::String(identity.path.to_string_lossy().into_owned());
                identities.insert(label.clone(), identity);
            }
        }
    }
    Ok(identities)
}
fn fail(key: &str, problem: impl std::fmt::Display, fix: &str) -> ConfigError {
    ConfigError::Invalid(format!(
        "{key}: {problem}; cannot safely prepare the requested calculation; {fix}"
    ))
}
/// Named SCF blocker for an augmented dataset (USPP-S1, ADR 0067): the reader
/// accepts USPP/PAW for inspection; SCF arrives in stage S2 (USPP) / S3 (PAW).
pub fn augmented_scf_blocker(class: dft_upf::PseudopotentialClass) -> String {
    let stage = match class {
        dft_upf::PseudopotentialClass::Paw => "S3",
        _ => "S2",
    };
    format!(
        "{} pseudopotential read by the USPP-S1 reader; SCF with {} is not supported until stage {stage} (ADR 0067)",
        class.name(),
        class.name()
    )
}
/// USPP-S2c/S3: read a UPF for SCF. Norm-conserving files go through the NC
/// reader exactly as before; ultrasoft and PAW files are read by the
/// augmented reader (scope: [`Config::validate_uspp_scope`]).
pub fn scf_upf(text: &str) -> Result<dft_upf::Pseudopotential, String> {
    match dft_upf::parse_upf(text) {
        Ok(p) => Ok(p),
        Err(e) => match dft_upf::pseudopotential_class(text) {
            Ok(dft_upf::PseudopotentialClass::Ultrasoft | dft_upf::PseudopotentialClass::Paw) => {
                dft_upf::parse_upf_any_class(text).map_err(|e| e.to_string())
            }
            _ => Err(e.to_string()),
        },
    }
}
fn chemical(s: &str) -> bool {
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split_whitespace().any(|x| x == s)
}

/// Implicit continuum solvation validation (Track B Phase B1, ADR 0061).
fn solvation_check(config: &Config) -> Result<(), ConfigError> {
    if let Some(s) = &config.solvation {
        s.to_engine_config()
            .map_err(|e| fail("solvation", e, "correct the [solvation] table"))?;
    }
    Ok(())
}

/// Electrostatic QM/MM and DFT-CES(2) embedding validation (Track C, ADR 0064).
pub fn embedding_check(config: &Config) -> Result<(), ConfigError> {
    let Some(emb) = &config.embedding else {
        return Ok(());
    };
    emb.validate()
        .map_err(|e| fail("embedding", e, "correct the [embedding] table"))?;
    if config.solvation.is_some() {
        return Err(fail(
            "embedding",
            "[embedding] cannot be combined with [solvation] (coupled LPB+MM dielectric embedding is not implemented; ADR 0064)",
            "remove either [embedding] or [solvation]",
        ));
    }
    if config
        .fixed_chemical_potential_ha()
        .map_err(|e| fail("occupations.chemical_potential", e, "correct [occupations]"))?
        .is_some()
    {
        return Err(fail(
            "embedding",
            "[embedding] cannot be combined with grand-canonical fixed chemical potential (ADR 0064)",
            "remove either [embedding] or occupations.chemical_potential_ha/ev",
        ));
    }
    if config.symmetry.mode != crate::config::SymmetryMode::Off {
        return Err(fail(
            "symmetry.mode",
            "[embedding] requires symmetry.mode = \"off\" so asymmetric MM/grid fields are not symmetrized away (ADR 0064)",
            "set symmetry.mode = \"off\" (or remove [symmetry])",
        ));
    }
    if config.wants_stress() {
        return Err(fail(
            "output.stress",
            "embedding stress is unavailable (incomplete derivative coverage: embedding; ADR 0064)",
            "disable output.stress and variable-cell relaxation",
        ));
    }
    if crate::driver_select::requested(config).driver == crate::driver_select::Driver::StrictOracle
    {
        return Err(fail(
            "embedding",
            "[embedding] is only supported on the production reference SCF path and cannot run with the strict_oracle driver (ADR 0064)",
            "unset BAANDI_REFERENCE_STRICT or remove [embedding]",
        ));
    }
    Ok(())
}

/// Track A PW + AO mixed-basis solver validation (ADR 0065).
pub fn mixed_basis_check(config: &Config) -> Result<(), ConfigError> {
    let Some(mb) = &config.mixed_basis else {
        return Ok(());
    };
    mb.validate(config.basis.ecutwfc_ry)
        .map_err(|e| fail("mixed_basis", e, "correct the [mixed_basis] table"))?;
    if config.solvation.is_some() {
        return Err(fail(
            "mixed_basis",
            "[mixed_basis] cannot be combined with [solvation] in Phase 1 (ADR 0065)",
            "remove either [mixed_basis] or [solvation]",
        ));
    }
    if config.embedding.is_some() {
        return Err(fail(
            "mixed_basis",
            "[mixed_basis] cannot be combined with [embedding] in Phase 1 (ADR 0065)",
            "remove either [mixed_basis] or [embedding]",
        ));
    }
    if config.hubbard.is_some() && config.ces.is_some() {
        return Err(fail(
            "mixed_basis",
            "[mixed_basis] with [hubbard] cannot be combined with [ces]",
            "remove [ces] or [hubbard]",
        ));
    }
    if config.hubbard.is_some() && config.symmetry.mode != crate::config::SymmetryMode::Off {
        return Err(fail(
            "symmetry.mode",
            "[mixed_basis] with [hubbard] requires symmetry.mode = \"off\"",
            "set symmetry.mode = \"off\" (or remove [symmetry])",
        ));
    }
    if config
        .fixed_chemical_potential_ha()
        .map_err(|e| fail("occupations.chemical_potential", e, "correct [occupations]"))?
        .is_some()
    {
        return Err(fail(
            "mixed_basis",
            "[mixed_basis] cannot be combined with grand-canonical fixed chemical potential in Phase 1 (ADR 0065)",
            "remove either [mixed_basis] or occupations.chemical_potential_ha/ev",
        ));
    }
    if crate::driver_select::requested(config).driver == crate::driver_select::Driver::StrictOracle
    {
        return Err(fail(
            "mixed_basis",
            "[mixed_basis] is only supported on the production reference SCF path and cannot run with the strict_oracle driver (ADR 0065)",
            "unset BAANDI_REFERENCE_STRICT or remove [mixed_basis]",
        ));
    }
    if config.collinear() {
        let finite = config
            .finite_temperature()
            .map_err(|e| fail("occupations", e, "correct [occupations]"))?;
        let free_moment = finite.is_some()
            && matches!(
                config.finite_constraint(),
                dft_physics::occupations::Constraint::Total
            );
        let s2_or_hubbard = free_moment || config.hubbard.is_some();
        if config.starting_magnetization().is_some() && !s2_or_hubbard {
            return Err(fail(
                "spin.starting_magnetization",
                "[mixed_basis] collinear spin S1 does not support starting_magnetization without free-moment S2 or [hubbard]",
                "remove spin.starting_magnetization or use free-moment Fermi-Dirac spin",
            ));
        }
        if config.xc.functional.engine() == dft_engine::Functional::LdaPz {
            return Err(fail(
                "xc.functional",
                "[mixed_basis] collinear spin supports lda-pw and pbe only",
                "set xc.functional = \"lda-pw\" or \"pbe\"",
            ));
        }
        if config
            .xc
            .prefactor()
            .map_err(|e| fail("xc.pw92_prefactor", e, "correct [xc]"))?
            != dft_engine::Pw92Prefactor::Modified
        {
            return Err(fail(
                "xc.pw92_prefactor",
                "[mixed_basis] collinear spin requires default PW92 prefactor (modified)",
                "set xc.pw92_prefactor = \"modified\" (or omit it)",
            ));
        }
        if config.symmetry.mode != crate::config::SymmetryMode::Off {
            return Err(fail(
                "symmetry.mode",
                "[mixed_basis] collinear spin requires symmetry.mode = \"off\"",
                "set symmetry.mode = \"off\" (or remove [symmetry])",
            ));
        }
        if s2_or_hubbard {
            let verify_off = config
                .scf
                .as_ref()
                .map(|s| s.verify())
                .transpose()
                .map_err(|e| fail("scf.verify", e, "correct [scf]"))?
                == Some(Some(false));
            if verify_off {
                return Err(fail(
                    "scf.verify",
                    "[mixed_basis] collinear spin S2 / [hubbard] requires scf.verify = \"fixed_point\"",
                    "set scf.verify = \"fixed_point\" (or omit it)",
                ));
            }
            if config
                .scf
                .as_ref()
                .and_then(|s| s.reference_preconditioning.as_deref())
                == Some("tf")
            {
                return Err(fail(
                    "scf.reference_preconditioning",
                    "[mixed_basis] collinear spin S2 / [hubbard] does not support Thomas-Fermi preconditioning",
                    "set scf.reference_preconditioning = \"plain\" (or omit it)",
                ));
            }
        }
        if config.output.as_ref().is_some_and(|o| o.forces) {
            return Err(fail(
                "output.forces",
                "[mixed_basis] collinear spin does not support forces",
                "set output.forces = false",
            ));
        }
        if config.wants_stress() {
            return Err(fail(
                "output.stress",
                "[mixed_basis] collinear spin does not support stress or variable-cell relaxation",
                "disable output.stress and variable-cell relaxation",
            ));
        }
        if config.relax.is_some() {
            return Err(fail(
                "relax",
                "[mixed_basis] collinear spin does not support relaxation",
                "remove [relax]",
            ));
        }
        if config.md.is_some() {
            return Err(fail(
                "md",
                "[mixed_basis] collinear spin does not support molecular dynamics",
                "remove [md]",
            ));
        }
        if config.phonon.is_some() {
            return Err(fail(
                "phonon",
                "[mixed_basis] collinear spin does not support phonons",
                "remove [phonon]",
            ));
        }
        if !s2_or_hubbard {
            let kpts = config
                .basis
                .resolve_kpoints()
                .map_err(|e| fail("basis.k_points", e, "correct k-point specification"))?;
            if kpts.len() != 1 || kpts[0].fractional.iter().any(|x| x.abs() > 1e-12) {
                return Err(fail(
                    "basis.k_points",
                    "[mixed_basis] collinear spin S1 supports Gamma-only single-k calculations; general k-points are deferred",
                    "use Gamma-only basis.kgrid = [1, 1, 1] (or kpoints = \"gamma\")",
                ));
            }
        }
    }
    Ok(())
}

/// Grand-canonical DFT validation (Track B Phase B2, ADR 0062).
pub(crate) fn grand_canonical_check(config: &Config) -> Result<(), ConfigError> {
    let fixed_mu = config
        .fixed_chemical_potential_ha()
        .map_err(|e| fail("occupations.chemical_potential", e, "correct [occupations]"))?;
    if fixed_mu.is_none() {
        return Ok(());
    }
    if config.finite_temperature()?.is_none() {
        return Err(fail(
            "occupations.smearing",
            "fixed chemical potential requires occupations.mode = \"fermi_dirac\" with positive smearing",
            "set occupations.mode = \"fermi_dirac\" and one positive smearing width",
        ));
    }
    if config
        .spin
        .as_ref()
        .is_some_and(|s| s.total_moment.is_some() || s.n_up.is_some() || s.n_down.is_some())
    {
        return Err(fail(
            "spin.constraint",
            "fixed-moment spin constraints (total_moment, n_up, n_down) are incompatible with fixed chemical potential",
            "remove total_moment/n_up/n_down to use free-moment grand-canonical spin",
        ));
    }
    let Some(solv) = &config.solvation else {
        return Err(fail(
            "solvation",
            "grand-canonical DFT (fixed chemical potential) requires [solvation] with kappa_inv_bohr > 0.0 to pin the bulk electrostatic potential reference (phi_bulk = 0) and provide mobile counterion neutralization",
            "add [solvation] with kappa_inv_bohr > 0.0 (e.g. kappa_inv_bohr = 0.15)",
        ));
    };
    let eng = solv
        .to_engine_config()
        .map_err(|e| fail("solvation", e, "correct the [solvation] table"))?;
    if !eng.params.kappa_inv_bohr.is_finite() || eng.params.kappa_inv_bohr <= 0.0 {
        return Err(fail(
            "solvation.kappa_inv_bohr",
            "grand-canonical DFT requires kappa_inv_bohr > 0.0 to pin the bulk potential reference (phi_bulk = 0) and neutralize net solute charge via mobile electrolyte counterions",
            "set solvation.kappa_inv_bohr > 0.0 (e.g. 0.15)",
        ));
    }
    if config.wants_stress() {
        return Err(fail(
            "output.stress",
            "grand-canonical DFT stress is unavailable (incomplete derivative coverage: solvation, grand_potential)",
            "disable output.stress and variable-cell relaxation",
        ));
    }
    Ok(())
}

/// D3-DISPERSION (ADR 0048): `[dispersion]` needs the `dftd3` build, a valid
/// method and parameter set for the functional, a loadable library of the 1.x
/// series, and a run model the term is wired into.
fn dispersion_check(config: &Config) -> Result<(), ConfigError> {
    #[cfg(not(feature = "dftd3"))]
    {
        let _ = config;
        Err(fail(
            "dispersion",
            "this build has no D3 dispersion support",
            "rebuild with `cargo build --release -p dft-cli --features dftd3` or remove [dispersion]",
        ))
    }
    #[cfg(feature = "dftd3")]
    {
        let (_, path) = dispersion_request(config)?;
        dft_dispersion::library_version(&path).map_err(|e| {
            fail(
                "dispersion.library",
                e,
                "run scripts/fetch_dftd3.py and set dispersion.library or BAANDI_DFTD3_LIB to libs-dftd3",
            )
        })?;
        Ok(())
    }
}

/// Parameters and library path of a `[dispersion]` table (shared by preflight
/// and the run, so both resolve the same request).
#[cfg(feature = "dftd3")]
pub fn dispersion_request(
    config: &Config,
) -> Result<(dft_dispersion::Parameters, PathBuf), ConfigError> {
    let Some(d) = &config.dispersion else {
        return Err(fail("dispersion", "absent", "add a [dispersion] table"));
    };
    let damping = dft_dispersion::Damping::from_method(&d.method).ok_or_else(|| {
        fail(
            "dispersion.method",
            format!("unknown method {:?}", d.method),
            "use \"d3bj\" or \"d3zero\"",
        )
    })?;
    // D3 parameterizes PBE; LDA has no D3 parameter set, so every damping
    // parameter must then be given explicitly.
    let functional = match config.xc.functional {
        super::Functional::Pbe => Some("pbe"),
        super::Functional::LdaPz | super::Functional::LdaPw => None,
    };
    let overrides = dft_dispersion::Overrides {
        s6: d.s6,
        s8: d.s8,
        s9: d.s9,
        a1: d.a1,
        a2: d.a2,
        rs6: d.rs6,
        rs8: d.rs8,
        alpha6: d.alpha6,
    };
    let parameters =
        dft_dispersion::Parameters::resolve(damping, functional, &overrides).map_err(|e| {
            fail(
                "dispersion",
                e,
                "give no damping parameter (library set, PBE only) or all of them",
            )
        })?;
    Ok((
        parameters,
        dft_dispersion::library_path(d.library.as_deref()),
    ))
}

/// Version of the additive findings contract, independent of the legacy report.
pub const FINDINGS_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

/// Code and evidence are one typed variant, so they cannot disagree.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "code", content = "evidence", deny_unknown_fields)]
pub enum FindingData {
    #[serde(rename = "PF_INPUT_INVALID")]
    InputInvalid { message: String },
    #[serde(rename = "PF_CELL_VOLUME")]
    CellVolume {
        volume_bohr3: Option<f64>,
        minimum_bohr3: Option<f64>,
        reason: String,
    },
    #[serde(rename = "PF_CELL_SKEW")]
    CellSkew {
        volume_ratio: f64,
        minimum_ratio: f64,
    },
    #[serde(rename = "PF_MIN_DISTANCE")]
    MinDistance {
        atoms: [usize; 2],
        distance_bohr: f64,
        minimum_bohr: f64,
    },
    #[serde(rename = "PF_ATOM_OVERLAP")]
    AtomOverlap {
        atoms: [usize; 2],
        distance_bohr: f64,
        tolerance_bohr: f64,
    },
    #[serde(rename = "PF_SLAB_VACUUM")]
    SlabVacuum {
        axis: usize,
        gap_bohr: f64,
        minimum_bohr: f64,
    },
    #[serde(rename = "PF_KMESH_CELL")]
    KmeshCell {
        lengths_bohr: [f64; 3],
        spacing_inverse_bohr: [f64; 3],
        maximum_inverse_bohr: f64,
    },
    #[serde(rename = "PF_ELECTRON_PARITY")]
    ElectronParity { electrons: usize },
    #[serde(rename = "PF_SPECIES_IDENTITY")]
    SpeciesIdentity {
        species: String,
        declared_element: String,
        upf_element: String,
        upf_file: String,
    },
    #[serde(rename = "PF_CUTOFF_BELOW_SUGGESTED")]
    CutoffBelowSuggested {
        species: String,
        cutoff_ry: f64,
        suggested_cutoff_ry: f64,
    },
    #[serde(rename = "PF_ELEMENT_OVERRIDE")]
    ElementOverride {
        species: String,
        declared_element: String,
        upf_element: String,
        mismatch: bool,
    },
    #[serde(rename = "PF_FUNCTIONAL_OVERRIDE")]
    FunctionalOverride {
        requested_functional: String,
        upf_functional: String,
        species: String,
    },
    /// USPP-S2a (ADR 0067 owner decision 1): an augmented (USPP/PAW) species
    /// with a density cutoff below 8 * ecutwfc_ry (absent key: 4 * ecutwfc_ry).
    #[serde(rename = "PF_ECUTRHO_BELOW_AUGMENTED")]
    EcutrhoBelowAugmented {
        species: String,
        class: String,
        ecutrho_ry: f64,
        ecutwfc_ry: f64,
        minimum_ry: f64,
    },
}

/// Advisory density-cutoff findings for augmented datasets (USPP-S2a, ADR
/// 0067 decision 1): one warning per USPP/PAW species when the density cutoff
/// (`basis.ecutrho_ry`, default `4 * ecutwfc_ry`) is below `8 * ecutwfc_ry`.
/// Reads only the UPF header class; no class-specific default is applied.
pub fn augmented_cutoff_findings(config: &Config, input: &Path) -> Vec<Finding> {
    let ecutwfc = config.basis.ecutwfc_ry;
    let ecutrho = config.basis.ecutrho_ry.unwrap_or(4.0 * ecutwfc);
    let minimum = 8.0 * ecutwfc;
    if !ecutrho.is_finite() || ecutrho >= minimum {
        return Vec::new();
    }
    let parent = input
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let Ok(parent) = parent.canonicalize() else {
        return Vec::new();
    };
    let mut findings = Vec::new();
    for (label, path) in &config.pseudopotentials {
        let class = std::fs::read_to_string(parent.join(path))
            .ok()
            .and_then(|t| dft_upf::pseudopotential_class(&t).ok());
        if let Some(class) = class.filter(|c| *c != dft_upf::PseudopotentialClass::NormConserving) {
            findings.push(Finding {
                severity: Severity::Warning,
                key_path: "basis.ecutrho_ry".into(),
                data: FindingData::EcutrhoBelowAugmented {
                    species: label.clone(),
                    class: class.name().into(),
                    ecutrho_ry: ecutrho,
                    ecutwfc_ry: ecutwfc,
                    minimum_ry: minimum,
                },
                fix_hint: "Set basis.ecutrho_ry to at least 8 * ecutwfc_ry (typically 8-12x for USPP/PAW) and test convergence of the augmentation charge.".into(),
            });
        }
    }
    findings
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct Finding {
    pub severity: Severity,
    /// TOML path; dynamic species labels are quoted, including labels with dots.
    pub key_path: String,
    #[serde(flatten)]
    pub data: FindingData,
    pub fix_hint: String,
}

/// Read-only input geometry, with unit conversion only at the CLI boundary.
#[derive(Debug, Serialize)]
pub struct StructureSummary {
    /// Each row is a lattice vector, matching the input file convention.
    pub lattice_vectors_bohr: [[f64; 3]; 3],
    pub atoms: Vec<StructureAtom>,
    pub review: structure::Metrics,
}

#[derive(Debug, Serialize)]
pub struct StructureAtom {
    pub species: String,
    pub fractional: [f64; 3],
}

#[derive(Debug, Serialize)]
pub struct Report {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub atomic_start: Option<serde_json::Value>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub compat: Option<serde_json::Value>,
    pub findings_schema_version: u32,
    pub findings: Vec<Finding>,
    pub structure: StructureSummary,
    pub schema_version: u32,
    pub valid: bool,
    pub warnings: Vec<String>,
    pub overrides: Vec<String>,
    pub summary: String,
    pub electrons: usize,
    pub bands: usize,
    pub plane_waves_per_k: Vec<usize>,
    pub fft_grid: [usize; 3],
    pub estimated_array_bytes: u128,
    pub memory_note: &'static str,
    /// INIT-CLI: the `Config::prepare` result the check built, handed to the
    /// run so the bases, density sphere and grid are not built a second time
    /// (same function, same configuration). Not serialized.
    #[serde(skip)]
    pub prepared: Option<crate::config::PreparedInput>,
}
impl Report {
    pub fn print(&self) {
        if let Some(atomic) = &self.atomic_start {
            eprintln!("atomic_start: {atomic}");
        }
        for finding in &self.findings {
            eprintln!("{finding}");
        }
        for warning in &self.warnings {
            eprintln!("warning: {warning}");
        }
        for item in &self.overrides {
            eprintln!("override: {item}");
        }
        println!("{}", self.summary);
        println!(
            "Plane waves per k: {:?}; FFT grid: {:?}; estimated array payload: {} bytes ({})",
            self.plane_waves_per_k, self.fft_grid, self.estimated_array_bytes, self.memory_note
        );
    }
}

pub fn check(config: &Config, input: &Path) -> Result<Report, ConfigError> {
    let profile = InitProfile::current();
    let _total = profile.map(|p| p.span(IC::InitPreflightCalls, IC::InitPreflightNanos));
    let span = profile.map(|p| p.span(IC::InitStructureCalls, IC::InitStructureNanos));
    let (mut findings, metrics) = structure::review(config)?;
    drop(span);
    solvation_check(config)?;
    embedding_check(config)?;
    mixed_basis_check(config)?;
    grand_canonical_check(config)?;
    if config.hubbard.is_some()
        && crate::driver_select::requested(config).driver
            == crate::driver_select::Driver::StrictOracle
    {
        return Err(fail(
            "hubbard",
            "[hubbard] is only supported on the production reference SCF path and cannot run with the strict_oracle driver (ADR 0066)",
            "unset BAANDI_REFERENCE_STRICT or remove [hubbard]",
        ));
    }
    config.validate()?;
    if config.system.atoms.is_empty() {
        return Err(fail(
            "system.atoms",
            "empty system",
            "add at least one atom",
        ));
    }
    if let Some(s) = &config.scf {
        if s.mixing_beta
            .is_some_and(|x| !x.is_finite() || x <= 0. || x > 1.)
        {
            return Err(fail(
                "scf.mixing_beta",
                "invalid value",
                "set a finite value in (0, 1]",
            ));
        }
        if s.max_iterations.is_some_and(|n| n <= 0) {
            return Err(fail(
                "scf.max_iterations",
                "nonpositive iteration budget",
                "set a positive integer",
            ));
        }
        if s.threads == Some(0) {
            return Err(fail(
                "scf.threads",
                "zero threads",
                "set a positive integer",
            ));
        }
        if s.mixing
            .as_deref()
            .is_some_and(|s| !matches!(s, "pulay" | "broyden" | "plain"))
        {
            return Err(fail(
                "scf.mixing",
                "unknown mixer",
                "use broyden (pulay and plain are aliases)",
            ));
        }
    }
    // ADR 0043: check the controls as a classic run would resolve them.
    let options =
        crate::run::options(config).map_err(|e| fail("scf", e, "correct the SCF controls"))?;
    let mut warnings = Vec::new();
    if let Some(metadata) = crate::run::reference_metadata(&options) {
        warnings.push(metadata.to_string());
    }
    if config.dispersion.is_some() {
        dispersion_check(config)?;
    }
    let mut overrides = Vec::new();
    let mut charges = BTreeMap::new();
    let mut elements = BTreeMap::new();
    let mut atomic_counts = std::collections::BTreeMap::new();
    let mut atomic_fallback = None;
    let mut augmented_any = false;
    for (label, path) in &config.pseudopotentials {
        let segment = if label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            label.clone()
        } else {
            toml::Value::String(label.clone()).to_string()
        };
        let key = format!("pseudopotentials.{segment}");
        let parent = input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let parent = parent
            .canonicalize()
            .map_err(|e| fail("input", e, "use a readable input directory"))?;
        let path = parent.join(path);
        let span = profile.map(|p| p.span(IC::InitUpfCalls, IC::InitUpfNanos));
        let p = dft_upf::from_file(&path).or_else(|e| {
            // USPP-S2c (ADR 0067): an ultrasoft dataset is read by the
            // augmented reader for the S2 scope; PAW stays fail-closed (S3).
            let text = std::fs::read_to_string(&path).ok();
            let class = text
                .as_deref()
                .and_then(|t| dft_upf::pseudopotential_class(t).ok())
                .filter(|c| *c != dft_upf::PseudopotentialClass::NormConserving);
            if matches!(
                class,
                Some(dft_upf::PseudopotentialClass::Ultrasoft | dft_upf::PseudopotentialClass::Paw)
            ) {
                return dft_upf::parse_upf_any_class(text.as_deref().unwrap_or_default())
                    .map_err(|any| {
                        fail(
                            &key,
                            format!("{}: {any}", path.display()),
                            "supply a readable supported UPF file",
                        )
                    });
            }
            Err(match class {
                Some(class) => fail(
                    &key,
                    format!(
                        "{}: {}",
                        path.display(),
                        augmented_scf_blocker(class)
                    ),
                    "use a norm-conserving UPF for SCF; `inspect-upf --json` reports the USPP/PAW metadata",
                ),
                None => fail(
                    &key,
                    format!("{}: {e}", path.display()),
                    "supply a readable supported NC UPF file",
                ),
            })
        })?;
        drop(span);
        if p.class() != dft_upf::PseudopotentialClass::NormConserving {
            config.validate_uspp_scope()?;
            augmented_any = true;
        }
        let identity = config.species_identity.get(label);
        let element = identity.and_then(|i| i.element.as_deref()).unwrap_or(label);
        if !chemical(element) {
            return Err(fail(
                &format!("{key}.element"),
                format!("label {label:?} needs an explicit chemical element"),
                "use { path = 'file.UPF', element = 'Si' } with the intended element",
            ));
        }
        if element != p.element().trim() {
            let message = format!(
                "{key}.element: label {label:?}, declared element {element:?}, file {}, UPF header element {:?}",
                path.display(),
                p.element()
            );
            if identity.is_some_and(|i| i.allow_element_mismatch) {
                overrides.push(format!("{message}; allow_element_mismatch = true"));
            } else {
                return Err(Finding::error(
                    &key,
                    FindingData::SpeciesIdentity {
                        species: label.clone(),
                        declared_element: element.into(),
                        upf_element: p.element().trim().into(),
                        upf_file: path.display().to_string(),
                    },
                    "correct the label/element or select the matching UPF; deliberate tests may set allow_element_mismatch = true",
                ));
            }
        } else if identity.is_some_and(|i| i.allow_element_mismatch) {
            overrides.push(format!(
                "{key}.allow_element_mismatch = true (permission enabled; no mismatch)"
            ));
        }
        if identity.is_some_and(|i| i.allow_element_mismatch) {
            findings.push(Finding {
                severity: Severity::Info,
                key_path: format!("pseudopotentials.{}.allow_element_mismatch", toml::Value::String(label.clone())),
                data: FindingData::ElementOverride {
                    species: label.clone(),
                    declared_element: element.to_owned(),
                    upf_element: p.element().trim().to_owned(),
                    mismatch: element != p.element().trim(),
                },
                fix_hint: "Review the intended species and UPF identity; remove the override unless deliberate.".into(),
            });
        }
        if !options.functional.matches_upf(p.functional()) {
            let message = format!(
                "xc.functional: requested {}, {} has UPF functional {:?}",
                options.functional.name(),
                path.display(),
                p.functional()
            );
            if options.allow_functional_override {
                findings.push(Finding {
                    severity: Severity::Info,
                    key_path: "xc.allow_functional_override".into(),
                    data: FindingData::FunctionalOverride {
                        requested_functional: options.functional.name().to_owned(),
                        upf_functional: p.functional().to_owned(),
                        species: label.clone(),
                    },
                    fix_hint: "Review the functional and UPF compatibility; select matching inputs unless the override is deliberate.".into(),
                });
                overrides.push(format!("{message}; xc.allow_functional_override = true"));
            } else {
                return Err(fail(
                    "xc.functional",
                    message,
                    "select a matching UPF/functional or explicitly set xc.allow_functional_override = true",
                ));
            }
        }
        let suggested = p.raw().header.wfc_cutoff;
        if suggested.is_finite() && suggested > 0. && config.basis.ecutwfc_ry < suggested {
            findings.push(Finding {
                severity: Severity::Warning,
                key_path: "basis.ecutwfc_ry".into(),
                data: FindingData::CutoffBelowSuggested {
                    species: label.clone(),
                    cutoff_ry: config.basis.ecutwfc_ry,
                    suggested_cutoff_ry: suggested,
                },
                fix_hint: "Increase cutoff and test convergence; the UPF suggestion is not a convergence certificate.".into(),
            });
            warnings.push(format!("basis.ecutwfc_ry: {} Ry is below {} suggested wfc_cutoff = {suggested} Ry; increase cutoff and test convergence", config.basis.ecutwfc_ry, path.display()));
        }
        match p.atomic_wavefunctions() {
            Some(w) if !w.is_empty() && w.iter().all(|c| c.l <= 3) => {
                atomic_counts.insert(label, w.iter().map(|c| 2 * c.l + 1).sum::<usize>());
            }
            _ => atomic_fallback = Some("missing or unsupported PP_PSWFC atomic orbitals"),
        }
        if let Some(mb) = &config.mixed_basis
            && matches!(
                mb.enrichment.as_deref(),
                None | Some("pswfc" | "pswfc_radial_deriv")
            )
            && mb
                .species
                .as_ref()
                .is_none_or(|list| list.iter().any(|s| s == label))
        {
            let has_supported_wfc = p
                .atomic_wavefunctions()
                .is_some_and(|w| w.iter().any(|c| c.l <= 3));
            if !has_supported_wfc {
                return Err(fail(
                    "mixed_basis.enrichment",
                    format!(
                        "species {label:?} UPF {} has no PP_PSWFC atomic wavefunction channel with l <= 3 required for mixed_basis enrichment {:?}",
                        path.display(),
                        mb.enrichment.as_deref().unwrap_or("pswfc"),
                    ),
                    "supply a UPF containing PP_PSWFC channels (l <= 3), exclude this species via mixed_basis.species, or use enrichment = \"contracted_gaussian\"",
                ));
            }
        }
        elements.insert(label, p.element().trim().to_owned());
        charges.insert(label, p.z_valence());
    }
    if !augmented_any {
        config.validate_nc_dual_grid_derivatives()?;
    }
    let electrons: f64 = config
        .system
        .atoms
        .iter()
        .map(|a| charges[&a.species])
        .sum();
    if !electrons.is_finite()
        || electrons <= 0.
        || electrons >= usize::MAX as f64
        || (electrons - electrons.round()).abs() > 1e-10
    {
        return Err(fail(
            "system.atoms / pseudopotentials",
            "nonpositive or nonintegral valence electron count",
            "use potentials and composition giving a positive integral count",
        ));
    }
    let finite = config.finite_temperature()?.is_some();
    let has_orbital_volumetric = config
        .output
        .as_ref()
        .and_then(|o| o.volumetric.as_ref())
        .is_some_and(|v| {
            v.quantities.iter().any(|q| {
                !matches!(
                    q.as_str(),
                    "density" | "hartree" | "electrostatic_potential"
                )
            })
        });
    if finite && (config.bands.is_some() || config.dos.is_some() || has_orbital_volumetric) {
        return Err(fail(
            "occupations.outputs",
            "finite-T legacy band/DOS/orbital volumetric postprocessing is unsupported",
            "remove bands/DOS/elf/partial_charge/local_potential; finite-T supports density, hartree, and electrostatic_potential volumetric output",
        ));
    }
    let sector = config.spin_sector(electrons)?;
    if options.preconditioner != dft_engine::DavidsonPreconditioner::Default
        && (sector.is_some() || finite)
    {
        return Err(fail(
            "scf.preconditioner",
            "nondefault preconditioner requires fixed unpolarized occupations",
            "use preconditioner = default",
        ));
    }
    if sector.is_some()
        && (config.bands.is_some() || config.dos.is_some() || has_orbital_volumetric)
    {
        return Err(fail(
            "spin.outputs",
            "legacy band/DOS/orbital volumetric requests are not spin-resolved",
            "remove bands/DOS/elf/partial_charge/local_potential; spin runs support total density, hartree, and electrostatic_potential volumetric output",
        ));
    }
    let occupied = sector
        .as_ref()
        .map_or(electrons.round() as usize / 2, |s| s.n_up.max(s.n_down));
    let electrons = electrons.round() as usize;
    if !finite && sector.is_none() && !electrons.is_multiple_of(2) {
        return Err(Finding::error(
            "system.atoms / pseudopotentials",
            FindingData::ElectronParity { electrons },
            &format!(
                "odd electron count {electrons}: spin-unpolarized occupations require pairs; use an even-electron composition"
            ),
        ));
    }
    let default_bands = occupied.checked_add(options.extra_bands).ok_or_else(|| {
        fail(
            "scf.extra_bands",
            "band count overflow",
            "reduce extra_bands",
        )
    })?;
    let bands = if finite {
        config
            .fd_channel_target(electrons as f64)
            .and_then(|n| config.fd_band_count(n))
            .map_err(|e| {
                fail(
                    "scf.nbands / occupations.band_cap",
                    e,
                    "set scf.nbands <= occupations.band_cap",
                )
            })?
    } else {
        options.bands.unwrap_or(default_bands)
    };
    if finite {
        let required = if sector.is_some() {
            match config.finite_constraint() {
                dft_physics::occupations::Constraint::Total => electrons as f64 / 2.0,
                dft_physics::occupations::Constraint::FixedMoment(m) => {
                    (electrons as f64 + m.abs()) / 2.0
                }
            }
        } else {
            electrons as f64 / 2.0
        };
        if bands as f64 <= required {
            return Err(fail(
                "occupations.band_cap",
                "no finite chemical potential at retained-capacity endpoint",
                "increase band_cap to provide empty states",
            ));
        }
        if options.density_tolerance > 1e-7
            || options.energy_tolerance > 1e-8
            || options.eigen_tolerance > 1e-8
        {
            return Err(fail(
                "occupations.certificate",
                "tolerances exceed approved finite-T caps",
                "use density<=1e-7 and energy/eigen<=1e-8 Ha",
            ));
        }
    }
    if !finite && sector.is_some() && bands <= occupied {
        return Err(fail(
            "spin.constraint",
            "fixed channels require an empty band",
            "increase scf.nbands above max(n_up,n_down)",
        ));
    }
    if bands < occupied {
        return Err(fail(
            "scf.nbands",
            "too few bands for occupied electron pairs",
            "set nbands >= electrons/2",
        ));
    }
    if !config.basis.legacy_gamma() && bands <= occupied {
        return Err(fail(
            "scf.nbands / scf.extra_bands",
            "k-point gap certification requires an empty band",
            "set nbands > electrons/2 or extra_bands >= 1",
        ));
    }
    let span = profile.map(|p| p.span(IC::InitPrepareCalls, IC::InitPrepareNanos));
    let prepared = config.prepare().map_err(|e| {
        fail(
            "basis.ecutwfc_ry / basis.fft_grid",
            e,
            "use a representable cutoff and a sufficiently large FFT grid",
        )
    })?;
    drop(span);
    if let Some(p) = profile {
        p.count(
            IC::InitPreflightDensityRows,
            prepared.density.vectors().len(),
        );
        p.count(
            IC::InitPreflightGridPoints,
            prepared.grid.dims().iter().product(),
        );
    }
    if let Some(solv_cfg) = &options.solvation
        && solv_cfg.solver.kind == dft_physics::solvation::SolverKind::FisicaroPcg
    {
        let cols = prepared.cell.lattice_columns_bohr();
        let dims = prepared.grid.dims();
        let max_dx = (0..3)
            .map(|a| {
                let norm =
                    (cols[0][a] * cols[0][a] + cols[1][a] * cols[1][a] + cols[2][a] * cols[2][a])
                        .sqrt();
                norm / dims[a] as f64
            })
            .fold(0.0_f64, f64::max);
        if max_dx > 0.25 {
            warnings.push(format!(
                "solvation.solver=fisicaro_pcg: max FFT grid spacing {max_dx:.3} Bohr exceeds 0.25 Bohr (ADR 0061); coarse-grid product-rule aliasing may exceed 1e-5 Ha; increase ecutwfc_ry or use solver = \"direct_pcg\""
            ));
        }
    }
    if config.embedding.is_some() {
        let dims = config.resolved_fft_grid_dims(&prepared)?;
        let base_dir = input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        config
            .build_engine_embedding(&prepared.cell, dims, base_dir)
            .map_err(|e| {
                fail(
                    "embedding",
                    e,
                    "correct the [embedding] table or cube files",
                )
            })?;
    }
    let points = config.resolved_points()?;
    if let Some(symmetry) = config.prepared_symmetry()? {
        let map = symmetry.map();
        warnings.push(format!(
            "symmetry.density_group={:?}: {} density operations; all must permute FFT grid {:?}",
            config.symmetry.density_group,
            config.density_operations()?.len(),
            prepared.grid.dims()
        ));
        warnings.push(if prepared.grid.overridden() {
            {
                let ops = config.density_operations()?;
                let kept = ops.iter().filter(|o| !dft_geometry::symmetry::grid_rotation_compatible(prepared.grid.dims(), o)).count();
                if kept > 0 {
                    format!("symmetry.fft_grid: using explicit dimensions {:?} exactly; {kept} of {} density operations rotate this grid off itself and are kept (GRID_INCOMPATIBLE_OPS=reciprocal, ADR 0049 GS1D-B): density and local potential are projected onto the whole group in G space", prepared.grid.dims(), ops.len())
                } else {
                    format!("symmetry.fft_grid: using explicit dimensions {:?} exactly; every density operation permutes this grid", prepared.grid.dims())
                }
            }
        } else {
            format!("symmetry.fft_grid: automatic dimensions {:?} selected for alias-free density support {:?}, FFT-friendly factors 2/3/5, and all density translations/rotations", prepared.grid.dims(), prepared.grid.required_dims())
        });
        if let Some(r) = config
            .symmetrization
            .as_ref()
            .filter(|r| r.dropped_for_grid > 0)
        {
            warnings.push(format!("symmetry.fft_grid: explicit basis.fft_grid {:?} does not preserve {} of {} detected operations ({} by rotation, {} by translation); using the {}-operation subgroup it preserves (omit basis.fft_grid for the full group{})", prepared.grid.dims(), r.dropped_for_grid, r.detected_operations_count, r.dropped_for_grid_rotation, r.dropped_for_grid_translation, r.operations_count, if r.dropped_for_grid_rotation > 0 { ", or set GRID_INCOMPATIBLE_OPS=reciprocal to keep the rotations (ADR 0049 GS1D-B)" } else { "" }));
        }
        // GT1: state what the reduction actually used (the former text said
        // "time reversal disabled" even when the k ~ -k partners were applied).
        let collinear = config
            .spin
            .as_ref()
            .is_some_and(|s| s.mode != crate::config::SpinMode::Unpolarized);
        let crystal = config.symmetrization.as_ref().map_or_else(
            || symmetry.density_operations(true).len(),
            |r| r.operations_count,
        );
        let time_reversal = match (map.operations.iter().any(|o| o.antiunitary), collinear) {
            (false, _) => "time reversal off (basis.ktime_reversal = false)",
            (true, false) => "time reversal on (k ~ -k)",
            (true, true) => "time reversal on within each spin channel (k ~ -k; ADR 0050)",
        };
        // GT2 (ADR 0051): name the reduction applied.
        let reduction = match map.reduction {
            dft_geometry::symmetry::KReduction::MeshSubgroup => format!(
                "{} of {crystal} crystal operations preserve the k mesh and reduce it (mesh_subgroup)",
                map.mesh_preserving_operations
            ),
            dft_geometry::symmetry::KReduction::Pointwise => format!(
                "all {crystal} crystal operations reduce point by point (pointwise_crystal; {} preserve the whole mesh; k quadrature = crystal-group average of the mesh, ADR 0051)",
                map.mesh_preserving_operations
            ),
            dft_geometry::symmetry::KReduction::Unreduced => format!(
                "no k reduction, density projected with all {crystal} crystal operations (unreduced_crystal oracle)"
            ),
        };
        warnings.push(format!("symmetry.mode=auto: {} full k points -> {} irreducible; {reduction}; {}; tolerance={} Bohr; spin swaps and spin-flipping magnetic operations disabled",map.entries.len(),map.points.len(),time_reversal,config.symmetry.tolerance_bohr));
    }
    let mut counts = Vec::new();
    for point in &points {
        let span = profile.map(|p| p.span(IC::InitCheckBasisCalls, IC::InitCheckBasisNanos));
        // GK18: the count and the grid check need no sorted basis per k.
        let basis = dft_basis::KBasisSummary::at_k(
            &prepared.cell,
            Hartree(options.cutoff_hartree),
            point.fractional,
        )
        .map_err(|e| fail("basis.ecutwfc_ry", e, "correct the cutoff"))?;
        drop(span);
        let n = basis.count;
        if let Some(p) = profile {
            p.count(IC::InitPreflightWaveRows, n);
        }
        if !dft_engine::bands_fit_subspace(
            options.davidson_subspace,
            options.davidson_capacity_per_band,
            bands,
            n,
        ) {
            return Err(fail(
                "scf.nbands / basis.ecutwfc_ry",
                format!(
                    "{bands} bands incompatible with {n} plane waves and Davidson subspace {}",
                    options
                        .davidson_subspace
                        .max(options.davidson_capacity_per_band.saturating_mul(bands))
                ),
                "increase cutoff or reduce bands within occupation and subspace limits",
            ));
        }
        let span = profile.map(|p| p.span(IC::InitCheckGridCalls, IC::InitCheckGridNanos));
        FftGridSpec::dims_for_summary(
            &basis,
            &prepared.density,
            Some(prepared.grid.dims()),
            || {
                PlaneWaveBasis::at_k(
                    &prepared.cell,
                    Hartree(options.cutoff_hartree),
                    point.fractional,
                )
            },
        )
        .map_err(|e| fail("basis.fft_grid", e, "increase FFT dimensions"))?;
        drop(span);
        counts.push(n);
    }
    let mut composition = BTreeMap::<&str, usize>::new();
    for atom in &config.system.atoms {
        *composition.entry(&atom.species).or_default() += 1;
    }
    let composition = composition
        .iter()
        .map(|(s, n)| format!("{s}:{n}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut material = BTreeMap::<&str, usize>::new();
    for atom in &config.system.atoms {
        *material
            .entry(elements[&atom.species].as_str())
            .or_default() += 1;
    }
    let material = material
        .iter()
        .map(|(s, n)| format!("{s}:{n}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sampling = if let Some(grid) = config.basis.kgrid {
        format!(
            "{grid:?}, shift {:?}",
            config.basis.kshift.unwrap_or([0.; 3])
        )
    } else if config.basis.legacy_gamma() {
        "Gamma only".into()
    } else {
        format!("explicit {:?}", config.basis.kpoints)
    };
    let summary = format!(
        "Valid: {}. Will compute {} {} SCF for UPF composition {} (labels {}; {} atoms, {electrons} electrons), k mesh {} ({} resolved points), cutoff {} Ry, {bands} bands, {} threads.",
        config.system.name,
        if finite && sector.is_some() {
            "collinear finite-T"
        } else if finite {
            "spin-unpolarized finite-T"
        } else if sector.is_some() {
            "collinear fixed-sector"
        } else {
            "spin-unpolarized"
        },
        options.functional.name(),
        material,
        composition,
        config.system.atoms.len(),
        sampling,
        points.len(),
        config.basis.ecutwfc_ry,
        options.threads
    );
    let fft_grid = prepared.grid.dims();
    let estimated_array_bytes = counts
        .iter()
        .map(|&n| n as u128 * bands as u128 * 16)
        .sum::<u128>()
        + fft_grid.iter().map(|&n| n as u128).product::<u128>() * 24;
    Ok(Report {
        findings_schema_version: FINDINGS_SCHEMA_VERSION,
        findings,
        structure: StructureSummary {
            review: metrics,
            lattice_vectors_bohr: config
                .system
                .lattice_vectors
                .map(|v| v.map(|x| config.system.lattice_unit.to_bohr(x))),
            atoms: config
                .system
                .atoms
                .iter()
                .map(|atom| StructureAtom {
                    species: atom.species.clone(),
                    fractional: atom.fractional,
                })
                .collect(),
        },
        atomic_start: (options.start_wavefunctions == dft_engine::StartWavefunctions::Atomic).then(
            || {
                // ONEPATH-3B: a collinear fixed sector uses the atomic start.
                // GB2: so does Fermi-Dirac on the reference driver (atomic
                // orbital span and Ritz start, atomic density when available);
                // only the strict oracle FD path starts without them.
                let reference = crate::driver_select::select(
                    config,
                    crate::driver_select::Mode::Classic,
                    crate::driver_select::Command::Run,
                    &[],
                )
                .reference();
                let reason = if finite && !reference {
                    Some("Fermi-Dirac occupations (strict oracle path)")
                } else {
                    atomic_fallback
                };
                serde_json::json!({"requested": "atomic", "fallback_reason": reason,
                "atomic_orbitals_used": reason.map(|_| 0),
                "atomic_orbitals_available_per_k": if reason.is_some() { 0 } else {
                    config.system.atoms.iter().map(|a| atomic_counts[&a.species]).sum::<usize>()
                }, "supplied_initial_vectors_take_precedence": true})
            },
        ),
        compat: crate::run::reference_metadata(&options),
        schema_version: 1,
        valid: true,
        warnings,
        overrides,
        summary,
        electrons,
        bands,
        plane_waves_per_k: counts,
        fft_grid,
        estimated_array_bytes,
        memory_note: "orbital plus one real and one complex grid payload only; excludes scratch, projectors, allocator overhead; not peak RSS",
        prepared: Some(prepared),
    })
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {}; {}",
            self.key_path,
            serde_json::to_string(&self.data).map_err(|_| std::fmt::Error)?,
            self.fix_hint
        )
    }
}
impl Finding {
    pub fn error(key: &str, data: FindingData, hint: &str) -> ConfigError {
        ConfigError::Preflight(Box::new(Self {
            severity: Severity::Error,
            key_path: key.into(),
            data,
            fix_hint: hint.into(),
        }))
    }
    pub fn from_error(error: ConfigError) -> Self {
        match error {
            ConfigError::Preflight(f) => *f,
            other => Self { severity: Severity::Error, key_path: "$".into(), data: FindingData::InputInvalid { message: other.to_string() }, fix_hint: "Correct the reported input error and repeat preflight; dependent checks have not completed.".into() },
        }
    }
}

/// Success preserves the legacy report; failure explicitly stops dependent checks.
pub fn inspect(input: &Path) -> serde_json::Value {
    let mut advisory = Vec::new();
    let mut workflow_plan = None;
    let result = std::fs::read_to_string(input)
        .map_err(|e| ConfigError::Invalid(format!("{}: {e}", input.display())))
        .and_then(|text| Config::parse_unvalidated_at(&text, input))
        .and_then(|config| {
            advisory = augmented_cutoff_findings(&config, input);
            let is_workflow = config.workflow.is_some()
                || config
                    .task
                    .as_ref()
                    .is_some_and(|t| t.kind == crate::task::TaskType::Workflow);
            let report = check(&config, input)?;
            if is_workflow {
                crate::task::resolve(input).map_err(ConfigError::Invalid)?;
                let plan = crate::workflow::validate_workflow(
                    input,
                    &crate::workflow::CliWorkflowOptions::default(),
                )
                .map_err(ConfigError::Invalid)?;
                workflow_plan = Some(plan);
            }
            Ok(report)
        });
    let mut value = match result {
        Ok(report) => serde_json::to_value(report).expect("finite preflight report"),
        Err(error) => failure(error),
    };
    if let Some(plan) = workflow_plan {
        value["workflow_plan"] = serde_json::to_value(plan).expect("finite workflow plan");
    }
    // USPP-S2a: advisory findings are reported with and without a blocker.
    if !advisory.is_empty()
        && let Some(list) = value["findings"].as_array_mut()
    {
        list.extend(
            advisory
                .into_iter()
                .map(|f| serde_json::to_value(f).expect("finite finding")),
        );
    }
    value
}

fn failure(error: ConfigError) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "findings_schema_version": FINDINGS_SCHEMA_VERSION,
        "valid": false, "coverage": "stopped_at_first_error",
        "findings": [Finding::from_error(error)]
    })
}

pub fn cli_check(
    input: &Path,
    json: bool,
    explain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let report = inspect(input);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if report["valid"] == true {
        let text = std::fs::read_to_string(input)?;
        let config = Config::parse_at(&text, input)?;
        for record in &config.input_expressions {
            println!("{}: {:?} = {}", record.key_path, record.text, record.value);
        }
        check(&config, input)?.print();
        if let Some(plan) = report.get("workflow_plan") {
            let pid = plan["plan_id"].as_str().unwrap_or("?");
            let n_stages = plan["stages"].as_array().map_or(0, Vec::len);
            let n_scf = plan["unique_scf_ids"].as_array().map_or(0, Vec::len);
            println!(
                "Workflow plan: {pid} ({n_stages} stage instance(s), {n_scf} unique certified SCF state(s); no compute performed)"
            );
        }
        if explain {
            println!(
                "Only deterministic rules decide validity. Findings are advisory unless severity is error; no edits are applied."
            );
        }
    } else {
        for finding in report["findings"].as_array().expect("findings array") {
            let finding: Finding = serde_json::from_value(finding.clone())?;
            eprintln!("{finding}");
        }
    }
    if report["valid"] == true {
        Ok(())
    } else {
        Err("preflight failed; dependent checks stopped".into())
    }
}

pub mod structure {
    //! Deterministic CLI geometry review. No thresholds affect numerical settings.
    use super::{Config, ConfigError, Finding, FindingData, Severity};
    use dft_geometry::Cell;
    use serde::{Deserialize, Serialize};
    use std::f64::consts::TAU;

    /// Optional advisory policies, in atomic units. No material-specific defaults.
    #[derive(Debug, Default, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Policy {
        pub minimum_distance_bohr: Option<f64>,
        pub minimum_volume_bohr3: Option<f64>,
        pub minimum_volume_ratio: Option<f64>,
        pub slab_axis: Option<usize>,
        pub minimum_vacuum_bohr: Option<f64>,
        pub maximum_k_spacing_inverse_bohr: Option<f64>,
    }
    #[derive(Debug, Serialize)]
    pub struct Metrics {
        pub volume_bohr3: f64,
        pub volume_ratio: f64,
        pub minimum_distance_bohr: f64,
        /// Equal indices denote a nonzero periodic self image.
        pub nearest_atoms: [usize; 2],
        pub vacuum_gap_bohr: Option<f64>,
        /// None for arbitrary explicit k points; no mesh is inferred.
        pub k_spacing_inverse_bohr: Option<[f64; 3]>,
    }
    fn invalid(message: &str) -> ConfigError {
        ConfigError::Invalid(message.into())
    }
    fn norm(v: [f64; 3]) -> f64 {
        v[0].hypot(v[1]).hypot(v[2])
    }
    fn warning(key: &str, data: FindingData, hint: &str) -> Finding {
        Finding {
            severity: Severity::Warning,
            key_path: key.into(),
            data,
            fix_hint: hint.into(),
        }
    }

    pub fn review(config: &Config) -> Result<(Vec<Finding>, Metrics), ConfigError> {
        let policy = &config.preflight;
        for (key, value) in [
            ("minimum_distance_bohr", policy.minimum_distance_bohr),
            ("minimum_volume_bohr3", policy.minimum_volume_bohr3),
            ("minimum_volume_ratio", policy.minimum_volume_ratio),
            ("minimum_vacuum_bohr", policy.minimum_vacuum_bohr),
            (
                "maximum_k_spacing_inverse_bohr",
                policy.maximum_k_spacing_inverse_bohr,
            ),
        ] {
            if value.is_some_and(|v| !v.is_finite() || v <= 0.) {
                return Err(invalid(&format!(
                    "preflight.{key} must be finite and positive"
                )));
            }
        }
        if policy.minimum_volume_ratio.is_some_and(|v| v > 1.)
            || policy.slab_axis.is_some_and(|axis| axis > 2)
            || policy.minimum_vacuum_bohr.is_some() && policy.slab_axis.is_none()
        {
            return Err(invalid(
                "preflight: volume ratio must be <= 1; slab axis must be 0..2 and is required for a vacuum threshold",
            ));
        }
        let cell = config.cell().map_err(|e| Finding::error(
        "system.lattice_vectors",
        FindingData::CellVolume { volume_bohr3: None, minimum_bohr3: None, reason: e.to_string() },
        "Correct lattice vectors and units; the cell must have finite, representable nonzero volume.",
    ))?;
        if config.system.atoms.is_empty()
            || config
                .system
                .atoms
                .iter()
                .any(|a| a.fractional.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(
                "system.atoms must be nonempty with finite fractional coordinates",
            ));
        }
        let a = cell.lattice_columns_bohr();
        let lengths = std::array::from_fn(|i| norm([a[0][i], a[1][i], a[2][i]]));
        let b = cell.reciprocal_columns_inverse_bohr();
        let reciprocal: [f64; 3] = std::array::from_fn(|i| norm([b[0][i], b[1][i], b[2][i]]));
        let volume = cell.volume_bohr3();
        let ratio = lengths.iter().fold(volume, |v, length| v / length).min(1.);
        if !ratio.is_finite()
            || ratio <= 0.
            || lengths
                .iter()
                .chain(reciprocal.iter())
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(invalid(
                "system.lattice_vectors: geometry metrics are not representable",
            ));
        }
        let mut findings = Vec::new();
        if let Some(minimum) = policy.minimum_volume_bohr3.filter(|min| volume < *min) {
            findings.push(warning(
                "system.lattice_vectors",
                FindingData::CellVolume {
                    volume_bohr3: Some(volume),
                    minimum_bohr3: Some(minimum),
                    reason: "below explicit review policy".into(),
                },
                "Review lattice units and intended cell volume.",
            ));
        }
        if let Some(minimum) = policy.minimum_volume_ratio.filter(|min| ratio < *min) {
            findings.push(warning(
                "system.lattice_vectors",
                FindingData::CellSkew {
                    volume_ratio: ratio,
                    minimum_ratio: minimum,
                },
                "Review cell conditioning; a basis change must preserve the structure.",
            ));
        }
        // Budget bounds work, not distance accuracy. Exhaustion fails explicitly.
        let mut budget = 1_000_000_u64;
        let mut nearest = [0, 0];
        let mut distance = closest(&cell, [0.; 3], true, &mut budget)?;
        for (i, atom) in config.system.atoms.iter().enumerate() {
            for (j, other) in config.system.atoms.iter().enumerate().skip(i + 1) {
                let delta = std::array::from_fn(|k| {
                    atom.fractional[k].rem_euclid(1.) - other.fractional[k].rem_euclid(1.)
                });
                let d = closest(&cell, delta, false, &mut budget)?;
                if d <= 1e-10 {
                    return Err(Finding::error(
                        "system.atoms",
                        FindingData::AtomOverlap {
                            atoms: [i, j],
                            distance_bohr: d,
                            tolerance_bohr: 1e-10,
                        },
                        "Remove unintended periodic duplicates or correct coordinates; do not automatically move atoms.",
                    ));
                }
                if d < distance {
                    distance = d;
                    nearest = [i, j];
                }
            }
        }
        if let Some(minimum) = policy.minimum_distance_bohr.filter(|min| distance < *min) {
            findings.push(warning(
                "system.atoms",
                FindingData::MinDistance {
                    atoms: nearest,
                    distance_bohr: distance,
                    minimum_bohr: minimum,
                },
                "Review coordinates, units and bonding; no atom is moved automatically.",
            ));
        }
        let gap = policy.slab_axis.map(|axis| {
            let mut coordinates: Vec<_> = config
                .system
                .atoms
                .iter()
                .map(|a| a.fractional[axis].rem_euclid(1.))
                .collect();
            coordinates.sort_by(f64::total_cmp);
            let cyclic = coordinates[0] + 1. - coordinates[coordinates.len() - 1];
            let gap = coordinates
                .windows(2)
                .map(|p| p[1] - p[0])
                .fold(cyclic, f64::max);
            gap * (TAU / reciprocal[axis])
        });
        if let (Some(axis), Some(gap), Some(minimum)) =
            (policy.slab_axis, gap, policy.minimum_vacuum_bohr)
            && gap < minimum
        {
            findings.push(warning("system.lattice_vectors", FindingData::SlabVacuum { axis, gap_bohr: gap, minimum_bohr: minimum }, "Consider more vacuum and test convergence; this is an empty nuclear-plane gap, not electronic vacuum thickness."));
        }
        let spacing = config
            .basis
            .kgrid
            .filter(|grid| grid.iter().all(|n| *n > 0))
            .map(|grid| std::array::from_fn(|i| reciprocal[i] / grid[i] as f64));
        if let (Some(spacing), Some(maximum)) = (spacing, policy.maximum_k_spacing_inverse_bohr)
            && spacing.iter().any(|s| *s > maximum)
        {
            findings.push(warning(
                "basis.kgrid",
                FindingData::KmeshCell {
                    lengths_bohr: lengths,
                    spacing_inverse_bohr: spacing,
                    maximum_inverse_bohr: maximum,
                },
                "Review reciprocal spacing and perform a k-mesh convergence study.",
            ));
        }
        Ok((
            findings,
            Metrics {
                volume_bohr3: volume,
                volume_ratio: ratio,
                minimum_distance_bohr: distance,
                nearest_atoms: nearest,
                vacuum_gap_bohr: gap,
                k_spacing_inverse_bohr: spacing,
            },
        ))
    }

    /// Exhaustive closest-vector search with rigorous inverse-row bounds.
    /// If |A(d+n)| <= R, then |d_i+n_i| <= R |row_i(A^-1)|.
    /// Unlike componentwise rounding, this also covers highly skewed cells.
    fn closest(
        cell: &Cell,
        delta: [f64; 3],
        self_image: bool,
        budget: &mut u64,
    ) -> Result<f64, ConfigError> {
        let d = delta.map(|x| x - x.round());
        let a = cell.lattice_columns_bohr();
        let radius = if self_image {
            (0..3)
                .map(|i| norm([a[0][i], a[1][i], a[2][i]]))
                .fold(f64::INFINITY, f64::min)
        } else {
            norm(cell.fractional_to_cartesian_bohr(d))
        };
        if !radius.is_finite() {
            return Err(invalid("structure distance is not representable"));
        }
        let b = cell.reciprocal_columns_inverse_bohr();
        let mut bounds = [(0_i64, 0_i64); 3];
        let mut count = 1_u64;
        for i in 0..3 {
            let bound = radius * (norm([b[0][i], b[1][i], b[2][i]]) / TAU);
            if !bound.is_finite() || bound > 1e6 {
                return Err(invalid(
                    "structure review search budget exceeded; reduce cell skew or use an equivalent reduced basis",
                ));
            }
            let lower = (-d[i] - bound - 1e-12).ceil() as i64;
            let upper = (-d[i] + bound + 1e-12).floor() as i64;
            count = count.saturating_mul((upper - lower + 1).max(0) as u64);
            bounds[i] = (lower, upper);
        }
        if count > *budget {
            return Err(invalid(
                "structure review search budget exceeded; use an equivalent reduced lattice or a separately reviewed larger search budget",
            ));
        }
        *budget -= count;
        let mut best = radius;
        for i in bounds[0].0..=bounds[0].1 {
            for j in bounds[1].0..=bounds[1].1 {
                for k in bounds[2].0..=bounds[2].1 {
                    if self_image && i == 0 && j == 0 && k == 0 {
                        continue;
                    }
                    best = best.min(norm(cell.fractional_to_cartesian_bohr([
                        d[0] + i as f64,
                        d[1] + j as f64,
                        d[2] + k as f64,
                    ])));
                }
            }
        }
        Ok(best)
    }
}

pub mod proposal {
    //! Offline proposal validation and immutable review records. Never edits inputs.
    use super::{Config, inspect};
    use serde::{Deserialize, Serialize};
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use std::{
        collections::BTreeMap,
        fs,
        io::Write,
        path::Path,
        time::{SystemTime, UNIX_EPOCH},
    };

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    pub fn digest(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Edit {
        /// Literal TOML table segments. Arrays are replaced as a whole.
        pub key_path: Vec<String>,
        pub before: Value,
        pub after: Value,
        pub reason: String,
        pub finding_codes: Vec<String>,
    }
    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Proposal {
        pub schema_version: u32,
        pub input_sha256: String,
        pub findings_sha256: String,
        pub pseudopotentials: BTreeMap<String, String>,
        pub candidate_pseudopotentials: BTreeMap<String, String>,
        pub advisory: String,
        pub diff: String,
        pub edits: Vec<Edit>,
        pub candidate_input_sha256: String,
        pub agent: String,
    }
    #[derive(Debug, Clone, Copy, Serialize, Deserialize, clap::ValueEnum)]
    #[serde(rename_all = "snake_case")]
    pub enum Decision {
        Approved,
        Rejected,
    }

    /// Exactly the bytes printed by check/validate --json, including trailing newline.
    pub fn findings_bytes(input: &Path) -> Result<Vec<u8>> {
        Ok(format!("{}\n", serde_json::to_string_pretty(&inspect(input))?).into_bytes())
    }
    pub fn potential_hashes(config: &Config, input: &Path) -> Result<BTreeMap<String, String>> {
        config
            .pseudopotentials
            .iter()
            .map(|(species, path)| {
                let path = input.parent().unwrap_or(Path::new(".")).join(path);
                Ok((species.clone(), digest(&fs::read(path)?)))
            })
            .collect()
    }
    fn nonempty(s: &str) -> bool {
        !s.trim().is_empty()
    }
    fn is_hash(s: &str) -> bool {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }

    /// A deliberately strict unified diff subset: one full-file hunk, exact context,
    /// deletions then additions, UTF-8 files with final newline. No paths are executed.
    fn candidate(source: &str, diff: &str) -> Result<String> {
        if !source.ends_with('\n') || !diff.ends_with('\n') {
            return Err("input and diff require final newlines".into());
        }
        let mut lines = diff.split_terminator('\n');
        if lines.next() != Some("--- a/input.toml") || lines.next() != Some("+++ b/input.toml") {
            return Err("diff must target only a/input.toml and b/input.toml".into());
        }
        let header = lines.next().ok_or("missing unified hunk")?;
        let mut old = String::new();
        let mut new = String::new();
        let mut adding = false;
        for line in lines {
            if let Some(line) = line.strip_prefix('-') {
                if adding {
                    return Err("deletions must precede additions".into());
                }
                old.push_str(line);
                old.push('\n');
            } else if let Some(line) = line.strip_prefix('+') {
                adding = true;
                new.push_str(line);
                new.push('\n');
            } else {
                return Err("only a full-file replacement hunk is supported".into());
            }
        }
        let expected = format!(
            "@@ -1,{} +1,{} @@",
            old.lines().count(),
            new.lines().count()
        );
        if header != expected || old != source || new.is_empty() || old == new {
            return Err(
                "diff hunk counts, exact original bytes or candidate content mismatch".into(),
            );
        }
        Ok(new)
    }

    fn changes(
        before: &Value,
        after: &Value,
        path: &mut Vec<String>,
        out: &mut BTreeMap<Vec<String>, (Value, Value)>,
    ) {
        if before == after {
            return;
        }
        if let (Some(a), Some(b)) = (before.as_object(), after.as_object()) {
            let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
            for key in keys {
                path.push(key.clone());
                changes(
                    a.get(key).unwrap_or(&Value::Null),
                    b.get(key).unwrap_or(&Value::Null),
                    path,
                    out,
                );
                path.pop();
            }
        } else {
            out.insert(path.clone(), (before.clone(), after.clone()));
        }
    }

    /// Validates syntax, freshness and the complete declared TOML delta. A rejected
    /// proposal may contain a candidate that still fails deterministic preflight.
    pub fn validate(input: &Path, proposal: &Proposal) -> Result<(String, Value)> {
        let source = fs::read_to_string(input)?;
        let config = Config::parse_unvalidated_at(&source, input)?;
        if proposal.schema_version != 1
            || !nonempty(&proposal.advisory)
            || !nonempty(&proposal.agent)
            || ![
                &proposal.input_sha256,
                &proposal.findings_sha256,
                &proposal.candidate_input_sha256,
            ]
            .iter()
            .all(|s| is_hash(s))
            || proposal.edits.is_empty()
        {
            return Err("invalid proposal schema, metadata or hash encoding".into());
        }
        if digest(source.as_bytes()) != proposal.input_sha256
            || potential_hashes(&config, input)? != proposal.pseudopotentials
            || digest(&findings_bytes(input)?) != proposal.findings_sha256
        {
            return Err("stale input, pseudopotentials or findings".into());
        }
        let text = candidate(&source, &proposal.diff)?;
        if digest(text.as_bytes()) != proposal.candidate_input_sha256 {
            return Err("candidate digest mismatch".into());
        }
        let candidate_config = Config::parse_unvalidated_at(&text, input)?;
        if potential_hashes(&candidate_config, input)? != proposal.candidate_pseudopotentials {
            return Err("candidate pseudopotential hashes mismatch".into());
        }
        let before: toml::Value = toml::from_str(&source)?;
        let after: toml::Value = toml::from_str(&text)?;
        let mut delta = BTreeMap::new();
        changes(
            &serde_json::to_value(before)?,
            &serde_json::to_value(after)?,
            &mut Vec::new(),
            &mut delta,
        );
        if delta.len() != proposal.edits.len() {
            return Err("undeclared or duplicate TOML edits".into());
        }
        let report = inspect(input);
        let codes: Vec<_> = report["findings"]
            .as_array()
            .ok_or("missing findings")?
            .iter()
            .filter_map(|v| v["code"].as_str())
            .collect();
        for edit in &proposal.edits {
            if edit.key_path.is_empty()
                || !nonempty(&edit.reason)
                || edit.finding_codes.is_empty()
                || edit
                    .finding_codes
                    .iter()
                    .any(|code| !codes.contains(&code.as_str()))
                || delta.remove(&edit.key_path) != Some((edit.before.clone(), edit.after.clone()))
            {
                return Err(
                    "edit must match the actual delta and cite findings with a reason".into(),
                );
            }
        }
        // Path resolution stays relative to the original input; nothing is staged or run.
        let recheck = match super::check(&candidate_config, input) {
            Ok(report) => serde_json::to_value(report)?,
            Err(error) => super::failure(error),
        };
        Ok((text, recheck))
    }

    /// Records an explicit operator decision, without applying even approved edits.
    /// The proposal and decision are one atomic, no-clobber sidecar beside results.json.
    pub fn record(
        input: &Path,
        proposal_path: &Path,
        output: &Path,
        decision: Decision,
        actor: &str,
        reason: &str,
    ) -> Result<std::path::PathBuf> {
        if !nonempty(actor) || !nonempty(reason) {
            return Err("decision requires actor and reason".into());
        }
        let bytes = fs::read(proposal_path)?;
        if bytes.len() > 4 * 1024 * 1024 {
            return Err("proposal exceeds 4 MiB".into());
        }
        let proposal: Proposal = serde_json::from_slice(&bytes)?;
        let (candidate, report) = validate(input, &proposal)?;
        if matches!(decision, Decision::Approved) && report["valid"] != true {
            return Err("cannot approve a candidate that fails deterministic preflight".into());
        }
        println!("{}\n{}", proposal.advisory, proposal.diff);
        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let record = serde_json::json!({
            "schema_version":1,
            "proposal_sha256":digest(&bytes),
            "proposal":proposal,
            "proposal_source":std::str::from_utf8(&bytes)?,
            "decision":{"value":decision,"actor":actor,"reason":reason,"unix_time_ns":timestamp.as_nanos().to_string()},
            "candidate_input":candidate,
            "candidate_preflight":report,
            "applied":false
        });
        // Refuse symlink destinations and ancestors. No symlink or overwrite follows.
        for component in output.ancestors() {
            if component.as_os_str().is_empty() {
                continue;
            }
            if fs::symlink_metadata(component).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err("audit destination must not contain symlinks".into());
            }
        }
        fs::create_dir_all(output)?;
        let target = output.join(format!("preflight-review-{}.json", digest(&bytes)));
        let temporary = output.join(format!(
            ".preflight-review-{}-{}.tmp",
            std::process::id(),
            timestamp.as_nanos()
        ));
        // Only clean up a temporary file that this call actually created.
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let result = (|| -> Result<()> {
            file.write_all(&serde_json::to_vec_pretty(&record)?)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            // Detect source or UPF changes while the review was being prepared.
            validate(input, &proposal)?;
            fs::hard_link(&temporary, &target)?;
            fs::File::open(output)?.sync_all()?;
            Ok(())
        })();
        let _ = fs::remove_file(&temporary);
        result?;
        Ok(target)
    }

    /// Display the exact validated diff before an operator supplies a decision.
    pub fn preview(input: &Path, proposal_path: &Path) -> Result<()> {
        let bytes = fs::read(proposal_path)?;
        if bytes.len() > 4 * 1024 * 1024 {
            return Err("proposal exceeds 4 MiB".into());
        }
        let proposal: Proposal = serde_json::from_slice(&bytes)?;
        let (_, recheck) = validate(input, &proposal)?;
        println!(
            "Proposal SHA-256: {}\n{}\n{}\nCandidate valid: {}; no decision recorded, input unchanged",
            digest(&bytes),
            proposal.advisory,
            proposal.diff,
            recheck["valid"]
        );
        Ok(())
    }
}
