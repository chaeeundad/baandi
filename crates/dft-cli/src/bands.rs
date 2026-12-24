//! Portable spectral output; all numerical work remains in the engine.
use crate::{
    config::Config,
    run::{RunError, sha256},
};
use dft_engine::{
    OccupationPolicy, ScfOptions, ScfProblem, ScfResult, SpeciesPotential, refscf,
    refstart::StartInput,
};
use dft_geometry::{
    Atom, Cell,
    kpath::{self, KPath},
    kpoints::KPoint,
};
use dft_units::{Angstrom, Bohr, EnergyUnit, from_hartree};
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

pub fn err(code: u8, cause: impl std::fmt::Display) -> RunError {
    RunError {
        code,
        cause: cause.to_string(),
    }
}
pub fn ev(ha: f64) -> f64 {
    from_hartree(ha, EnergyUnit::ElectronVolt)
}
/// Certified frozen-Hubbard SCF + polish metadata retained in-process for
/// Stage 2 nonmagnetic NC fixed-insulator post-SCF (`bands`, `dos`, `nscf`).
#[derive(Clone)]
pub struct HubbardScfMeta {
    pub frozen: refscf::frozen_hubbard::FrozenHubbard,
    pub scf_energy_hartree: f64,
    pub scf_occupation_residual: f64,
    pub polish_occupation_residual: f64,
    pub max_eig_shift_from_scf_ha: f64,
    pub max_occ_eig_shift_from_scf_ha: f64,
    pub polished_vbm_ha: f64,
    pub polished_cbm_ha: f64,
    pub polished_gap_ha: f64,
    pub polished_direct_gap_ha: f64,
    pub polished_max_residual_ha: f64,
    pub polish_band_sum_shift_ha: f64,
    pub scf_hubbard_energy_ha: f64,
    pub polish_hubbard_energy_ha: f64,
    pub polish_hubbard_remainder_ha: f64,
    pub scf_verified: bool,
    pub verification_attempts: usize,
}

/// Certified collinear 2-spin frozen-Hubbard SCF metadata retained in-process
/// for Lane C8 spin-resolved post-SCF (`bands`, `dos`, `nscf`).
#[derive(Clone)]
pub struct HubbardSpinScfMeta {
    pub frozen: refscf::frozen_hubbard::FrozenHubbardSpin,
    pub scf_energy_hartree: f64,
    pub scf_free_energy_hartree: f64,
    pub scf_hubbard_energy_ha: f64,
    pub scf_verified: bool,
    pub verification_attempts: usize,
}

#[derive(Clone)]
pub enum HubbardScfRecord {
    Unpolarized(Box<HubbardScfMeta>),
    CollinearSpin(Box<HubbardSpinScfMeta>),
}

impl HubbardScfRecord {
    pub fn nscf_store_hubbard_key(&self) -> String {
        match self {
            Self::Unpolarized(m) => m.frozen.nscf_store_hubbard_key(),
            Self::CollinearSpin(m) => m.frozen.nscf_store_hubbard_key(),
        }
    }
}

pub enum HubbardNscfRecord {
    Unpolarized(Box<refscf::frozen_hubbard::FrozenHubbardNscfResult>),
    CollinearSpin(Box<refscf::frozen_hubbard::FrozenHubbardSpinNscfResult>),
}

/// Output-only records: retain the density's spin axis, never reinterpret a
/// collinear state as a scalar SCF state. Numerical work stays in the engine.
#[derive(Clone)]
pub struct Scf {
    pub density: Vec<dft_physics::data::Array3<f64>>,
    pub occupied: Vec<usize>,
    pub energy: f64,
    pub iterations: usize,
    pub path: Value,
    pub hubbard: Option<HubbardScfRecord>,
    /// USPP/PAW: the frozen augmented state of the delivered map (grids,
    /// PAW `rho_ij`, SCF eigenvalues); `None` for norm-conserving runs and
    /// for a density restored from a cache (an augmented NSCF then fails
    /// closed).
    pub augmented: Option<refscf::nscf::AugmentedScfState>,
}
impl Scf {
    fn scalar(result: ScfResult, options: &ScfOptions) -> Self {
        let augmented = result.uspp_report().map(|r| {
            let mut a = refscf::nscf::AugmentedScfState::from_report(r);
            a.scf_points = result.k_points.iter().map(|k| k.point).collect();
            a.scf_eigenvalues = result
                .k_points
                .iter()
                .map(|k| k.solution.eigenvalues.clone())
                .collect();
            a
        });
        Self {
            augmented,
            occupied: vec![result.occupations.iter().filter(|&&f| f > 0.).count()],
            energy: result.total_hartree(),
            iterations: result.history.len(),
            path: scf_path_json(options, &result),
            density: vec![result.density],
            hubbard: None,
        }
    }
}
pub struct Spectrum {
    pub points: Vec<KPoint>,
    /// Channel, k point, band; Hartree. No distributed orbitals are exported.
    pub eigenvalues: Vec<Vec<Vec<f64>>>,
    pub residuals: Vec<Vec<Vec<f64>>>,
    pub occupied: Vec<usize>,
    pub electrons: f64,
    pub tolerance_hartree: f64,
    pub hubbard_nscf: Option<HubbardNscfRecord>,
    /// USPP/PAW record of the fixed-density solve (`None` for NC runs).
    pub augmented: Option<Value>,
}
impl Spectrum {
    pub fn bands(&self) -> usize {
        self.eigenvalues[0][0].len()
    }
    pub fn polarized(&self) -> bool {
        self.eigenvalues.len() == 2
    }
    pub fn spectra_ev(&self, reference: f64) -> Vec<Vec<f64>> {
        (0..self.points.len())
            .map(|k| {
                self.eigenvalues
                    .iter()
                    .flat_map(|s| s[k].iter().map(|e| ev(e - reference)))
                    .collect()
            })
            .collect()
    }
}
pub struct Context {
    pub config: Config,
    pub cell: Cell,
    pub atoms: Vec<Atom>,
    pub potentials: Vec<(String, dft_upf::Pseudopotential)>,
    pub options: ScfOptions,
    pub selection: crate::driver_select::Selection,
    pub out: PathBuf,
    /// Canonical paths of all read input files (input TOML + pseudopotentials).
    pub inputs: Vec<PathBuf>,
    pub input_hash: String,
    pub pp_metadata: Value,
    /// Fermi-Dirac smearing (Ha) of a finite-temperature context (only
    /// [`Context::load_finite`] admits one; `None` = fixed occupations).
    pub smearing_ha: Option<f64>,
}
impl Context {
    /// Fixed-occupation context (bands, DOS, NSCF, dielectric, rpa,
    /// wannier-export): Fermi-Dirac inputs reject (decision D6 for the
    /// response drivers; the band writers need an insulating VBM reference).
    pub fn load(
        input: &Path,
        output: Option<&Path>,
        command: crate::driver_select::Command,
        names: &[&str],
    ) -> Result<Self, RunError> {
        Self::load_with(input, output, command, names, false, false)
    }
    /// Context for post-SCF band/DOS/NSCF workflows that also support `[mixed_basis]` (S4a).
    pub fn load_postscf(
        input: &Path,
        output: Option<&Path>,
        command: crate::driver_select::Command,
        names: &[&str],
    ) -> Result<Self, RunError> {
        Self::load_with(input, output, command, names, false, true)
    }
    /// Context constructed from an already-parsed `Config` (used by shared
    /// multi-stage workflows so overrides and base inputs run through the
    /// exact same post-SCF engine setup without duplicating code).
    pub fn load_postscf_from_config(
        config: Config,
        input: &Path,
        input_hash: String,
        output: Option<&Path>,
        command: crate::driver_select::Command,
        names: &[&str],
    ) -> Result<Self, RunError> {
        Self::from_config_with(
            config, input, input_hash, output, command, names, false, true,
        )
    }
    /// Context that also admits Fermi-Dirac (finite-temperature) inputs,
    /// unpolarized and collinear (R4-SLICE1B: `subspace` and `crpa`, whose
    /// engine paths re-solve the Fermi level on their own mesh). The SCF of
    /// such a context runs the reference electronic FD policy exactly as
    /// `baandi run` does (`run::reference_electronic_run`); fixed-occupation
    /// inputs take the unchanged fixed path.
    pub fn load_finite(
        input: &Path,
        output: Option<&Path>,
        command: crate::driver_select::Command,
        names: &[&str],
    ) -> Result<Self, RunError> {
        Self::load_with(input, output, command, names, true, false)
    }
    fn load_with(
        input: &Path,
        output: Option<&Path>,
        command: crate::driver_select::Command,
        names: &[&str],
        allow_finite: bool,
        allow_mixed_basis: bool,
    ) -> Result<Self, RunError> {
        let bytes = fs::read(input)?;
        let config = Config::parse_at(std::str::from_utf8(&bytes).map_err(|e| err(1, e))?, input)
            .map_err(|e| err(1, e))?;
        Self::from_config_with(
            config,
            input,
            sha256(&bytes),
            output,
            command,
            names,
            allow_finite,
            allow_mixed_basis,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn from_config_with(
        config: Config,
        input: &Path,
        input_hash: String,
        output: Option<&Path>,
        command: crate::driver_select::Command,
        names: &[&str],
        allow_finite: bool,
        allow_mixed_basis: bool,
    ) -> Result<Self, RunError> {
        if config.embedding.is_some() {
            return Err(err(
                1,
                "embedding: bands/DOS/subspace/cRPA post-processing is not supported with [embedding] (ADR 0064)",
            ));
        }
        if config.mixed_basis.is_some() && !allow_mixed_basis {
            return Err(err(
                1,
                "mixed_basis: subspace/cRPA/dielectric/wannier/RPA post-processing is not supported with [mixed_basis] (ADR 0065)",
            ));
        }
        if config.mixed_basis.is_some() && config.collinear() && config.hubbard.is_none() {
            return Err(err(
                1,
                "mixed_basis: collinear spin post-processing (bands/DOS/NSCF) is not supported in S1",
            ));
        }
        if config.mixed_basis.is_some() {
            crate::config::preflight::mixed_basis_check(&config).map_err(|e| err(1, e))?;
        }
        // A direct subcommand can omit its TOML table and bypass the table checks.
        if config.hubbard.is_some()
            && (config.output.as_ref().is_some_and(|o| o.forces) || config.wants_stress())
        {
            return Err(err(
                1,
                "hubbard: frozen-V_U post-processing excludes forces and stress",
            ));
        }
        if config.hubbard.is_some() && !allow_mixed_basis {
            return Err(err(
                1,
                "hubbard: dielectric/rpa/subspace/crpa/wannier-export post-processing is not supported with [hubbard]",
            ));
        }
        let smearing_ha = config.finite_temperature().map_err(|e| err(1, e))?;
        let collinear_hubbard_postscf =
            allow_mixed_basis && config.collinear() && config.hubbard.is_some();
        if config.hubbard.is_some() && !config.collinear() && smearing_ha.is_some() {
            return Err(err(
                1,
                "hubbard: unpolarized frozen-V_U bands/dos/nscf requires fixed insulating occupations (Fermi-Dirac unsupported)",
            ));
        }
        if smearing_ha.is_some() && !allow_finite && !collinear_hubbard_postscf {
            return Err(err(
                1,
                "occupations: bands/DOS requires fixed mode; use the finite-T SCF band data",
            ));
        }
        if config.hubbard.is_some() {
            if config.collinear() {
                if config.xc.functional.engine() == dft_engine::Functional::LdaPz {
                    return Err(err(
                        1,
                        "hubbard: collinear frozen-V_U bands/dos/nscf supports lda-pw and pbe only",
                    ));
                }
                if config.xc.prefactor().map_err(|e| err(1, e))?
                    != dft_engine::Pw92Prefactor::Modified
                {
                    return Err(err(
                        1,
                        "hubbard: collinear frozen-V_U bands/dos/nscf requires xc.pw92_prefactor = \"modified\"",
                    ));
                }
                if config
                    .scf
                    .as_ref()
                    .and_then(|s| s.reference_preconditioning.as_deref())
                    == Some("tf")
                {
                    return Err(err(
                        1,
                        "hubbard: collinear frozen-V_U bands/dos/nscf does not support Thomas-Fermi preconditioning",
                    ));
                }
            } else {
                if config.starting_magnetization().is_some() {
                    return Err(err(
                        1,
                        "hubbard: unpolarized frozen-V_U bands/dos/nscf does not support starting_magnetization",
                    ));
                }
                if smearing_ha.is_some() {
                    return Err(err(
                        1,
                        "hubbard: unpolarized frozen-V_U bands/dos/nscf requires fixed insulating occupations (Fermi-Dirac unsupported)",
                    ));
                }
            }
            if config.symmetry.mode != crate::config::SymmetryMode::Off {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U bands/dos/nscf requires symmetry.mode = \"off\"",
                ));
            }
            if config.compat.reference() {
                return Err(err(
                    1,
                    "hubbard: compat.mode = \"reference\" is unsupported with [hubbard]",
                ));
            }
            if config.solvation.is_some()
                || config.embedding.is_some()
                || config.ces.is_some()
                || config
                    .fixed_chemical_potential_ha()
                    .map_err(|e| err(1, e))?
                    .is_some()
            {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U bands/dos/nscf cannot be combined with [solvation], [embedding], [ces], or fixed chemical potential",
                ));
            }
        }
        let cell = config.cell().map_err(|e| err(1, e))?;
        let atoms = config
            .system
            .atoms
            .iter()
            .map(|a| Atom::new(&a.species, a.fractional))
            .collect();
        let mut potentials = Vec::new();
        let mut inputs = vec![fs::canonicalize(input)?];
        let mut pp = Vec::new();
        for (label, path) in &config.pseudopotentials {
            let path = input.parent().unwrap_or(Path::new(".")).join(path);
            let data = fs::read(&path)?;
            let text = std::str::from_utf8(&data).map_err(|e| err(2, e))?;
            // USPP-PAW-NSCF-BANDS: the band/DOS/NSCF contexts read ultrasoft
            // and PAW datasets with the augmented reader; every other
            // post-SCF command keeps the norm-conserving reader.
            let p = if allow_mixed_basis {
                crate::config::preflight::scf_upf(text).map_err(|e| err(2, e))?
            } else {
                dft_upf::parse_upf(text).map_err(|e| err(2, e))?
            };
            inputs.push(fs::canonicalize(&path)?);
            pp.push(json!({"species":label,"path":path,"sha256":sha256(&data),"functional":p.functional()}));
            potentials.push((label.clone(), p));
        }
        if potentials
            .iter()
            .any(|(_, p)| p.class() != dft_upf::PseudopotentialClass::NormConserving)
        {
            config.validate_uspp_scope().map_err(|e| err(1, e))?;
            if config.collinear() {
                return Err(err(
                    1,
                    "spin: USPP/PAW bands/DOS/NSCF support unpolarized runs only (collinear-spin fixed-density solve is stage S5)",
                ));
            }
        } else {
            config
                .validate_nc_dual_grid_derivatives()
                .map_err(|e| err(1, e))?;
        }
        let upfs: Vec<_> = potentials.iter().map(|(_, p)| p).collect();
        let selection = crate::driver_select::select(
            &config,
            crate::driver_select::Mode::Classic,
            command,
            &upfs,
        );
        selection.announce();
        crate::progress::emit_driver(
            if selection.reference() {
                "reference"
            } else {
                "strict_oracle"
            },
            selection.reference(),
        );
        let mut options = crate::run::options_for(&config, selection)?;
        if let Some(m) = config.starting_magnetization() {
            options.starting_magnetization = Some(Box::new(m));
        }
        if let Some(h) = &config.hubbard {
            if !selection.reference() {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U bands/dos/nscf requires the reference driver (BAANDI_REFERENCE_STRICT / strict_oracle unsupported)",
                ));
            }
            if options.verification != dft_engine::Verification::FixedPoint {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U bands/dos/nscf requires Verification::FixedPoint (scf.verify = \"off\" is rejected)",
                ));
            }
            if options.local_mesh != dft_engine::LocalMesh::Baandi
                || options.radial_even_rule != dft_engine::RadialEvenRule::Simpson3_8
            {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U bands/dos/nscf requires pseudo.local_mesh = \"baandi\" and pseudo.radial_even_rule = \"simpson_3_8\"",
                ));
            }
            if potentials
                .iter()
                .any(|(_, p)| p.class() != dft_upf::PseudopotentialClass::NormConserving)
            {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U bands/dos/nscf supports norm-conserving pseudopotentials only",
                ));
            }
            let refs: Vec<SpeciesPotential<'_>> = potentials
                .iter()
                .map(|(label, potential)| SpeciesPotential { label, potential })
                .collect();
            let model = crate::hubbard_out::model(h, &refs).map_err(|e| err(1, e))?;
            options.hubbard = Some(Box::new(model));
        }
        let out = output.map(Path::to_owned).unwrap_or_else(|| {
            PathBuf::from(
                config
                    .output
                    .as_ref()
                    .and_then(|o| o.directory.as_deref())
                    .unwrap_or("results"),
            )
        });
        fs::create_dir_all(&out)?;
        // Refuse symlinks and multiply linked outputs, including output/output
        // aliases and input collisions. Check every destination before any
        // computation or writing.
        let mut reserved_outputs = Vec::with_capacity(names.len());
        for name in names {
            let path = out.join(name);
            let canon = check_output_destination(&path, &inputs, &reserved_outputs)?;
            reserved_outputs.push(canon);
        }
        Ok(Self {
            config,
            cell,
            atoms,
            potentials,
            options,
            selection,
            out,
            inputs,
            input_hash,
            pp_metadata: json!(pp),
            smearing_ha,
        })
    }
    /// Validate an extra output path (e.g. `--export-bands`) before running
    /// SCF or writing any files: rejects symlinks, hardlinks, directories,
    /// input-file collisions (TOML + read UPFs), and collisions with any
    /// planned output file in `self.out`.
    pub fn check_extra_output(
        &self,
        path: &Path,
        output_names: &[&str],
    ) -> Result<PathBuf, RunError> {
        let mut reserved = Vec::with_capacity(output_names.len());
        for name in output_names {
            reserved.push(resolve_destination_canonical(&self.out.join(name))?);
        }
        check_output_destination(path, &self.inputs, &reserved)
    }
    fn refs(&self) -> Vec<SpeciesPotential<'_>> {
        self.potentials
            .iter()
            .map(|(label, potential)| SpeciesPotential { label, potential })
            .collect()
    }
    pub fn scf(&self) -> Result<Scf, RunError> {
        if self.selection.reference() {
            return self.reference_scf();
        }
        if self.smearing_ha.is_some() {
            return Err(err(
                1,
                "Fermi-Dirac post-processing requires the reference driver",
            ));
        }
        if self.config.collinear() {
            return Err(err(
                1,
                "collinear bands/DOS requires the reference driver; legacy NSCF supports only total density",
            ));
        }
        let points = self.config.basis.resolve_kpoints().map_err(|e| err(1, e))?;
        let problem = if self.config.basis.legacy_gamma() {
            ScfProblem::new(&self.cell, &self.atoms, &self.refs(), self.options.clone())
        } else {
            ScfProblem::with_kpoints(
                &self.cell,
                &self.atoms,
                &self.refs(),
                self.options.clone(),
                &points,
                OccupationPolicy::Insulator {
                    minimum_gap_hartree: 1e-7,
                },
            )
        }
        .map_err(|e| err(4, e))?;
        let result = problem.run().map_err(|e| {
            err(
                if matches!(e, dft_engine::ScfError::NotConverged { .. }) {
                    3
                } else {
                    4
                },
                e,
            )
        })?;
        println!(
            "SCF converged: {:.12} Ha, {} iterations",
            result.total_hartree(),
            result.history.len()
        );
        // ADR 0043 ONEPATH-4: the SCF of bands/dos runs the single standard
        // path with the verification (strict only behind the reference switch).
        match (&self.options.standard, &result.verification) {
            (Some(p), Some(v)) => println!(
                "SCF path: standard; threshold {} Ha; verification: fixed_point; passed: {}; attempts: {}",
                p.threshold_ha,
                v.passed(),
                v.attempts.len()
            ),
            (Some(p), None) => println!(
                "SCF path: standard; threshold {} Ha; verification: off",
                p.threshold_ha
            ),
            (None, _) => println!("SCF path: strict reference (certificate)"),
        }
        Ok(Scf::scalar(result, &self.options))
    }
    fn reference_scf(&self) -> Result<Scf, RunError> {
        let points = self.config.resolved_points().map_err(|e| err(1, e))?;
        let potentials = self.refs();
        if self.options.hubbard.is_some() && self.config.collinear() {
            if !self.selection.reference()
                || self.config.symmetry.mode != crate::config::SymmetryMode::Off
                || self.options.verification != dft_engine::Verification::FixedPoint
            {
                return Err(err(
                    1,
                    "hubbard: collinear frozen-V_U SCF requires reference driver with symmetry.mode = \"off\" and Verification::FixedPoint",
                ));
            }
            let electrons: f64 = self
                .atoms
                .iter()
                .map(|a| {
                    potentials
                        .iter()
                        .find(|p| p.label == a.species)
                        .map(|p| p.potential.z_valence())
                        .ok_or_else(|| err(1, "missing species potential"))
                })
                .collect::<Result<Vec<_>, _>>()?
                .iter()
                .sum();
            let sector = self
                .config
                .spin_sector(electrons)
                .map_err(|e| err(1, e))?
                .ok_or_else(|| err(1, "hubbard: collinear spin sector missing"))?;
            let mut request =
                refscf::api::Request::new(crate::run::reference_profile(&self.config)?, points);
            let policy = match self.smearing_ha {
                None => refscf::electronic::Policy::FixedSpin(sector),
                Some(theta_ha) => {
                    let band_cap = self
                        .config
                        .fd_channel_target(electrons)
                        .and_then(|n| self.config.fd_band_count(n))
                        .map_err(|e| err(1, e))?;
                    request.band_growth = self.config.fd_band_growth(true);
                    refscf::electronic::Policy::SpinFermiDirac {
                        sector,
                        theta_ha,
                        constraint: self.config.finite_constraint(),
                        band_cap,
                    }
                }
            };
            request.policy = Some(policy.clone());
            let start_input = StartInput {
                cell: &self.cell,
                atoms: &self.atoms,
                potentials: &potentials,
                options: &self.options,
            };
            let delivered = crate::progress::solve(start_input, request).map_err(|e| {
                err(
                    if matches!(e, dft_engine::ScfError::NotConverged { .. }) {
                        3
                    } else {
                        4
                    },
                    e,
                )
            })?;
            let r = match delivered.run {
                refscf::api::Run::Electronic(r) => r,
                refscf::api::Run::Scalar(_) => {
                    return Err(err(
                        4,
                        "hubbard: collinear spin SCF unexpectedly returned scalar run",
                    ));
                }
            };
            if !r.converged {
                return Err(err(
                    3,
                    "collinear spin +U SCF did not converge; NSCF not run",
                ));
            }
            let verification_attempts = r.verification.as_ref().map_or(0, |v| v.attempts.len());
            let start_seal = StartInput {
                cell: &self.cell,
                atoms: &self.atoms,
                potentials: &potentials,
                options: &self.options,
            };
            let frozen = refscf::frozen_hubbard::FrozenHubbardSpin::from_spin_electronic_run(
                &start_seal,
                &policy,
                &r,
                refscf::frozen_hubbard::DEFAULT_OCCUPATION_TOLERANCE,
            )
            .map_err(|e| err(4, e))?;
            let scf_energy_hartree = r.energy.total_hartree();
            let scf_free_energy_hartree = r.thermodynamics.free_energy_ha;
            let scf_hubbard_energy_ha = r.hubbard.as_ref().map_or(0.0, |h| h.ledger.energy_ha);
            let scf_verified = frozen.scf_verified();
            let path = json!({
                "effective_profile": if self.options.standard.is_some() { "standard" } else { "strict" },
                "standard_threshold_ha": self.options.standard.map(|p| p.threshold_ha),
                "verification": self.options.verification.name(),
                "verified": Some(scf_verified),
                "verification_attempts": Some(verification_attempts),
                "certified": false,
                "frozen_hubbard_staged": true,
                "frozen_hubbard_spin_v3": true,
                "switch": "BAANDI_REFERENCE_STRICT",
                "adr": "0043"
            });
            let occupied = r
                .channel_electrons
                .iter()
                .map(|n| n.ceil().max(0.0) as usize)
                .collect();
            let result = Scf {
                density: r.density,
                occupied,
                energy: scf_energy_hartree,
                iterations: r.history.len(),
                path,
                augmented: None,
                hubbard: Some(HubbardScfRecord::CollinearSpin(Box::new(
                    HubbardSpinScfMeta {
                        frozen,
                        scf_energy_hartree,
                        scf_free_energy_hartree,
                        scf_hubbard_energy_ha,
                        scf_verified,
                        verification_attempts,
                    },
                ))),
            };
            println!(
                "SCF converged (collinear frozen-V_U v3): {:.12} Ha, {} iterations",
                result.energy, result.iterations
            );
            println!("SCF path: {}", result.path);
            return Ok(result);
        }
        if self.options.hubbard.is_some() {
            if !self.selection.reference()
                || self.config.collinear()
                || self.smearing_ha.is_some()
                || self.config.symmetry.mode != crate::config::SymmetryMode::Off
                || self.options.verification != dft_engine::Verification::FixedPoint
            {
                return Err(err(
                    1,
                    "hubbard: frozen-V_U SCF requires unpolarized fixed-occupation reference driver with symmetry.mode = \"off\" and Verification::FixedPoint",
                ));
            }
            let profile = crate::run::reference_profile(&self.config)?;
            let polish_tol = self.options.eigen_tolerance.min(1e-11);
            let mk_input = || StartInput {
                cell: &self.cell,
                atoms: &self.atoms,
                potentials: &potentials,
                options: &self.options,
            };
            let run_stage2 = |comm_err: dft_engine::ScfError| {
                err(
                    if matches!(comm_err, dft_engine::ScfError::NotConverged { .. }) {
                        3
                    } else {
                        4
                    },
                    comm_err,
                )
            };
            let polished = match dft_engine::parallel::SharedComm::active() {
                Some(comm) => {
                    let raw = refscf::frozen_hubbard::solve_fixed_insulator_hubbard_staged(
                        mk_input(),
                        profile,
                        &points,
                        refscf::frozen_hubbard::DEFAULT_INSULATOR_MIN_GAP_HA,
                        &comm,
                    )
                    .map_err(run_stage2)?;
                    if !raw.scf_verified {
                        return Err(err(
                            4,
                            "hubbard: SCF state is not fixed-point verified; refusing frozen-V_U handoff",
                        ));
                    }
                    refscf::frozen_hubbard::polish_fixed_insulator_hubbard_staged(
                        mk_input(),
                        raw,
                        refscf::frozen_hubbard::DEFAULT_OCCUPATION_TOLERANCE,
                        refscf::frozen_hubbard::DEFAULT_INSULATOR_MIN_GAP_HA,
                        polish_tol,
                        refscf::nscf::BandSolver::Davidson,
                        &comm,
                    )
                    .map_err(|e| err(4, e))?
                }
                None => {
                    let serial = refscf::metric::Serial;
                    let raw = refscf::frozen_hubbard::solve_fixed_insulator_hubbard_staged(
                        mk_input(),
                        profile,
                        &points,
                        refscf::frozen_hubbard::DEFAULT_INSULATOR_MIN_GAP_HA,
                        &serial,
                    )
                    .map_err(run_stage2)?;
                    if !raw.scf_verified {
                        return Err(err(
                            4,
                            "hubbard: SCF state is not fixed-point verified; refusing frozen-V_U handoff",
                        ));
                    }
                    refscf::frozen_hubbard::polish_fixed_insulator_hubbard_staged(
                        mk_input(),
                        raw,
                        refscf::frozen_hubbard::DEFAULT_OCCUPATION_TOLERANCE,
                        refscf::frozen_hubbard::DEFAULT_INSULATOR_MIN_GAP_HA,
                        polish_tol,
                        refscf::nscf::BandSolver::Davidson,
                        &serial,
                    )
                    .map_err(|e| err(4, e))?
                }
            };
            let diag = polished.energy_diagnostics();
            let scf_energy_hartree = polished.scf_energy().total_hartree();
            let iterations = polished.scf_iterations();
            let scf_verified = polished.scf_verified();
            let verification_attempts = polished.scf_verification_attempts();
            let path = json!({
                "effective_profile": if self.options.standard.is_some() { "standard" } else { "strict" },
                "standard_threshold_ha": self.options.standard.map(|p| p.threshold_ha),
                "verification": self.options.verification.name(),
                "verified": Some(scf_verified),
                "verification_attempts": Some(verification_attempts),
                "certified": false,
                "frozen_hubbard_staged": true,
                "switch": "BAANDI_REFERENCE_STRICT",
                "adr": "0043"
            });
            let result = Scf {
                density: polished.density().to_vec(),
                occupied: vec![polished.occupied_bands()],
                energy: scf_energy_hartree,
                iterations,
                path,
                augmented: None,
                hubbard: Some(HubbardScfRecord::Unpolarized(Box::new(HubbardScfMeta {
                    frozen: polished.frozen().clone(),
                    scf_energy_hartree,
                    scf_occupation_residual: polished.scf_occupation_residual(),
                    polish_occupation_residual: polished.polish_occupation_residual(),
                    max_eig_shift_from_scf_ha: polished.max_eig_shift_from_scf_ha(),
                    max_occ_eig_shift_from_scf_ha: polished.max_occ_eig_shift_from_scf_ha(),
                    polished_vbm_ha: polished.polished_vbm_ha(),
                    polished_cbm_ha: polished.polished_cbm_ha(),
                    polished_gap_ha: polished.polished_gap_ha(),
                    polished_direct_gap_ha: polished.polished_direct_gap_ha(),
                    polished_max_residual_ha: polished.polished_max_residual_ha(),
                    polish_band_sum_shift_ha: diag.band_sum_shift_ha(),
                    scf_hubbard_energy_ha: diag.scf_hubbard_energy_ha(),
                    polish_hubbard_energy_ha: diag.polish_hubbard_energy_ha(),
                    polish_hubbard_remainder_ha: diag.polish_hubbard_remainder_ha(),
                    scf_verified,
                    verification_attempts,
                }))),
            };
            println!(
                "SCF converged (frozen-V_U staged): {:.12} Ha, {} iterations",
                result.energy, result.iterations
            );
            println!("SCF path: {}", result.path);
            return Ok(result);
        }
        let electrons = self
            .atoms
            .iter()
            .map(|a| {
                potentials
                    .iter()
                    .find(|p| p.label == a.species)
                    .map(|p| p.potential.z_valence())
                    .ok_or_else(|| err(1, "missing species potential"))
            })
            .collect::<Result<Vec<_>, _>>()?
            .iter()
            .sum();
        let sector = self.config.spin_sector(electrons).map_err(|e| err(1, e))?;
        let mut request =
            refscf::api::Request::new(crate::run::reference_profile(&self.config)?, points);
        match self.smearing_ha {
            // Fixed occupations: unchanged (scalar, or a fixed spin sector).
            None => request.policy = sector.map(refscf::electronic::Policy::FixedSpin),
            // Fermi-Dirac: the policy, band cap and automatic band growth of
            // `run::reference_electronic_run` (same input, same SCF).
            Some(theta_ha) => {
                use refscf::electronic::Policy;
                let band_cap = self
                    .config
                    .fd_channel_target(electrons)
                    .and_then(|n| self.config.fd_band_count(n))
                    .map_err(|e| err(1, e))?;
                request.policy = Some(match sector {
                    None => Policy::FermiDirac { theta_ha, band_cap },
                    Some(sector) => Policy::SpinFermiDirac {
                        sector,
                        theta_ha,
                        constraint: self.config.finite_constraint(),
                        band_cap,
                    },
                });
                request.band_growth = self.config.fd_band_growth(true);
            }
        }
        request.symmetry = self
            .config
            .prepared_symmetry()
            .map_err(|e| err(1, e))?
            .map(|p| {
                refscf::symmetry::Prepared::from_prepared(
                    &self.cell,
                    &self.atoms,
                    &self.config.symmetry_full_mesh().map_err(|e| err(1, e))?,
                    self.config.detection_tolerance(),
                    self.config.basis.time_reversal(),
                    &p,
                )
                .map_err(|e| err(4, e))
            })
            .transpose()?;
        let delivered = crate::progress::solve(
            StartInput {
                cell: &self.cell,
                atoms: &self.atoms,
                potentials: &potentials,
                options: &self.options,
            },
            request,
        )
        .map_err(|e| err(4, e))?;
        let result = match delivered.run {
            refscf::api::Run::Scalar(r) => {
                if !r.outcome.converged {
                    return Err(err(3, "reference SCF did not converge; NSCF not run"));
                }
                Scf::scalar(r.outcome.result, &self.options)
            }
            refscf::api::Run::Electronic(r) => {
                if !r.converged {
                    return Err(err(3, "reference spin SCF did not converge; NSCF not run"));
                }
                Scf {
                    occupied: r
                        .channel_electrons
                        .iter()
                        .map(|n| n.round() as usize)
                        .collect(),
                    energy: r.energy.total_hartree(),
                    iterations: r.history.len(),
                    path: path_json(&self.options, r.verification.as_ref(), false),
                    augmented: r
                        .uspp_report()
                        .map(refscf::nscf::AugmentedScfState::from_report),
                    density: r.density,
                    hubbard: None,
                }
            }
        };
        println!(
            "SCF converged: {:.12} Ha, {} iterations",
            result.energy, result.iterations
        );
        println!("SCF path: {}", result.path);
        Ok(result)
    }
    pub fn spectrum(
        &self,
        scf: &Scf,
        points: &[KPoint],
        bands: Option<usize>,
        tolerance: Option<f64>,
        iterations: Option<usize>,
    ) -> Result<Spectrum, RunError> {
        let occupied = *scf.occupied.iter().max().unwrap();
        let mut opts = self.options.clone();
        let count = bands.unwrap_or(occupied + opts.extra_bands.max(4));
        if count < occupied + 4 {
            return Err(err(1, "NSCF requires occupied + at least four empty bands"));
        }
        opts.bands = Some(count);
        opts.eigen_tolerance = tolerance.unwrap_or(1e-8);
        opts.davidson_max_iterations = iterations.unwrap_or(opts.davidson_max_iterations);
        opts.davidson_subspace = opts.davidson_subspace.max(count.saturating_mul(4));
        println!(
            "NSCF: {} k points, {count} bands, residual tolerance {} Ha; all bands strict (degenerate top bands may need more bands/iterations)",
            points.len(),
            opts.eigen_tolerance
        );
        let augmented_run = self
            .potentials
            .iter()
            .any(|(_, p)| p.class() != dft_upf::PseudopotentialClass::NormConserving);
        if augmented_run {
            return self.augmented_spectrum(scf, points, count, opts);
        }
        let (eigenvalues, residuals, electrons, hubbard_nscf) = if self.options.hubbard.is_some() {
            let hub_scf = scf.hubbard.as_ref().ok_or_else(|| {
                err(
                    4,
                    "hubbard: missing certified FrozenHubbard SCF handoff; refusing NSCF",
                )
            })?;
            let potentials = self.refs();
            let input_state = StartInput {
                cell: &self.cell,
                atoms: &self.atoms,
                potentials: &potentials,
                options: &opts,
            };
            let band_options = refscf::nscf::BandOptions::new(
                count,
                opts.eigen_tolerance,
                refscf::nscf::BandSolver::Davidson,
            );
            match hub_scf {
                HubbardScfRecord::Unpolarized(meta) => {
                    let fh_res = match dft_engine::parallel::SharedComm::active() {
                        Some(comm) => refscf::frozen_hubbard::nscf_bands_frozen_hubbard_staged(
                            input_state,
                            &scf.density,
                            points,
                            band_options,
                            &meta.frozen,
                            &comm,
                            &mut refscf::nscf::NoStore,
                        ),
                        None => refscf::frozen_hubbard::nscf_bands_frozen_hubbard_staged(
                            input_state,
                            &scf.density,
                            points,
                            band_options,
                            &meta.frozen,
                            &refscf::metric::Serial,
                            &mut refscf::nscf::NoStore,
                        ),
                    }
                    .map_err(|e| err(4, e))?;
                    meta.frozen.verify_v_immutable().map_err(|e| err(4, e))?;
                    if fh_res.provenance_sha256 != meta.frozen.provenance_sha256()
                        || fh_res.v_frozen_sha256 != meta.frozen.v_frozen_sha256()
                    {
                        return Err(err(
                            4,
                            "hubbard: frozen-V_U provenance/potential hash mismatch after NSCF",
                        ));
                    }
                    let mut eigenvalues = Vec::new();
                    let mut residuals = Vec::new();
                    for channel in &fh_res.nscf.channels {
                        let (values, norms) = channel
                            .iter()
                            .map(|b| (b.eigenvalues.clone(), b.residuals.clone()))
                            .unzip();
                        eigenvalues.push(values);
                        residuals.push(norms);
                    }
                    let electrons = fh_res.nscf.electrons;
                    (
                        eigenvalues,
                        residuals,
                        electrons,
                        Some(HubbardNscfRecord::Unpolarized(Box::new(fh_res))),
                    )
                }
                HubbardScfRecord::CollinearSpin(meta) => {
                    let fh_res = match dft_engine::parallel::SharedComm::active() {
                        Some(comm) => {
                            refscf::frozen_hubbard::nscf_spin_bands_frozen_hubbard_staged(
                                input_state,
                                &scf.density,
                                points,
                                band_options,
                                &meta.frozen,
                                &comm,
                                &mut refscf::nscf::NoStore,
                            )
                        }
                        None => refscf::frozen_hubbard::nscf_spin_bands_frozen_hubbard_staged(
                            input_state,
                            &scf.density,
                            points,
                            band_options,
                            &meta.frozen,
                            &refscf::metric::Serial,
                            &mut refscf::nscf::NoStore,
                        ),
                    }
                    .map_err(|e| err(4, e))?;
                    meta.frozen.verify_v_immutable().map_err(|e| err(4, e))?;
                    let v_spin = meta.frozen.v_frozen_spin_sha256();
                    if fh_res.provenance_sha256 != meta.frozen.provenance_sha256()
                        || fh_res.v_frozen_sha256 != meta.frozen.v_frozen_sha256()
                        || fh_res.v_frozen_spin_sha256[0] != v_spin[0]
                        || fh_res.v_frozen_spin_sha256[1] != v_spin[1]
                    {
                        return Err(err(
                            4,
                            "hubbard: collinear frozen-V_U provenance/potential hash mismatch after NSCF",
                        ));
                    }
                    let mut eigenvalues = Vec::new();
                    let mut residuals = Vec::new();
                    for channel in &fh_res.nscf.channels {
                        let (values, norms) = channel
                            .iter()
                            .map(|b| (b.eigenvalues.clone(), b.residuals.clone()))
                            .unzip();
                        eigenvalues.push(values);
                        residuals.push(norms);
                    }
                    let electrons = fh_res.nscf.electrons;
                    (
                        eigenvalues,
                        residuals,
                        electrons,
                        Some(HubbardNscfRecord::CollinearSpin(Box::new(fh_res))),
                    )
                }
            }
        } else if self.selection.reference() {
            let result = refscf::nscf::nscf(
                StartInput {
                    cell: &self.cell,
                    atoms: &self.atoms,
                    potentials: &self.refs(),
                    options: &opts,
                },
                &scf.density,
                points,
                count,
                opts.eigen_tolerance,
            )
            .map_err(|e| err(4, e))?;
            let mut eigenvalues = Vec::new();
            let mut residuals = Vec::new();
            for channel in result.channels {
                let (values, norms) = channel
                    .into_iter()
                    .map(|b| (b.eigenvalues, b.residuals))
                    .unzip();
                eigenvalues.push(values);
                residuals.push(norms);
            }
            (eigenvalues, residuals, result.electrons, None)
        } else {
            let result = dft_engine::nscf(
                &self.cell,
                &self.atoms,
                &self.refs(),
                &scf.density[0],
                points,
                opts.clone(),
            )
            .map_err(|e| err(4, e))?;
            let (values, norms) = result
                .solutions
                .into_iter()
                .map(|k| (k.solution.eigenvalues, k.solution.residuals))
                .unzip();
            (vec![values], vec![norms], result.electrons, None)
        };
        Ok(Spectrum {
            points: points.to_vec(),
            eigenvalues,
            residuals,
            occupied: scf.occupied.clone(),
            electrons,
            tolerance_hartree: opts.eigen_tolerance,
            hubbard_nscf,
            augmented: None,
        })
    }
    /// USPP-PAW-NSCF-BANDS: the generalized fixed-density solve from the
    /// SCF's frozen augmented state, with the in-run checks recorded.
    fn augmented_spectrum(
        &self,
        scf: &Scf,
        points: &[KPoint],
        count: usize,
        opts: ScfOptions,
    ) -> Result<Spectrum, RunError> {
        let state = self.augmented_state(scf)?;
        let result = refscf::nscf::nscf_bands_augmented(
            StartInput {
                cell: &self.cell,
                atoms: &self.atoms,
                potentials: &self.refs(),
                options: &opts,
            },
            &scf.density,
            state,
            points,
            refscf::nscf::BandOptions::new(
                count,
                opts.eigen_tolerance,
                refscf::nscf::BandSolver::Davidson,
            ),
        )
        .map_err(|e| err(4, e))?;
        let augmented = augmented_json(&result, scf.occupied[0]);
        let mut eigenvalues = Vec::new();
        let mut residuals = Vec::new();
        for channel in result.channels {
            let (values, norms) = channel
                .into_iter()
                .map(|b| (b.eigenvalues, b.residuals))
                .unzip();
            eigenvalues.push(values);
            residuals.push(norms);
        }
        Ok(Spectrum {
            points: points.to_vec(),
            eigenvalues,
            residuals,
            occupied: scf.occupied.clone(),
            electrons: result.electrons,
            tolerance_hartree: opts.eigen_tolerance,
            augmented,
            hubbard_nscf: None,
        })
    }
    /// The SCF's augmented record, or a named rejection (reference driver,
    /// unpolarized, and a live SCF: a cached density carries no `rho_ij`).
    pub fn augmented_state<'a>(
        &self,
        scf: &'a Scf,
    ) -> Result<&'a refscf::nscf::AugmentedScfState, RunError> {
        if !self.selection.reference() {
            return Err(err(
                1,
                "USPP/PAW bands/DOS/NSCF require the reference driver",
            ));
        }
        if scf.density.len() != 1 {
            return Err(err(
                1,
                "USPP/PAW bands/DOS/NSCF: collinear spin is not supported (stage S5); unpolarized only",
            ));
        }
        scf.augmented.as_ref().ok_or_else(|| {
            err(
                1,
                "USPP/PAW bands/DOS/NSCF: the SCF state carries no augmented record (PAW rho_ij, dense/smooth grids); a cached or restored SCF density cannot seed an augmented fixed-density solve, rerun the SCF",
            )
        })
    }
    pub fn metadata(&self, result: &Spectrum, edges: &Edges, scf: &Scf) -> Result<Value, RunError> {
        let density_bytes: Vec<_> = scf
            .density
            .iter()
            .flat_map(|s| s.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        let mut metadata = json!({"schema_version":1,"scf_density_sha256":sha256(&density_bytes),"scf_energy_hartree":scf.energy,"scf_iterations":scf.iterations,"scf_path":scf.path,"eigen_tolerance_hartree":result.tolerance_hartree,"title":self.config.system.name,"code":"rust-dft","code_version":env!("CARGO_PKG_VERSION"),"input_sha256":self.input_hash,"pseudopotentials":self.pp_metadata,
        "energy_reference":"maximum occupied eigenvalue over this computed sampling (VBM); not a Fermi level","hartree_to_ev":ev(1.0),"energy_reference_hartree":edges.vbm,"vbm":{"hartree":edges.vbm,"k_index":edges.vi,"fractional":result.points[edges.vi].fractional},"cbm":{"hartree":edges.cbm,"k_index":edges.ci,"fractional":result.points[edges.ci].fractional},"gap_ev":ev(edges.cbm-edges.vbm),"gap_hartree":edges.cbm-edges.vbm,"electrons":result.electrons,"nbands":result.bands(),"cutoff_hartree":self.options.cutoff_hartree,"threads":self.options.threads,"converged":true,"functional":self.options.functional.name(),"pw92_prefactor":self.options.pw92_prefactor.name(),"lattice_columns_bohr":self.cell.lattice_columns_bohr(),"kpoints":result.points.iter().map(|p| json!({"fractional":p.fractional,"weight":p.weight})).collect::<Vec<_>>(),"residuals_hartree":result.residuals[0]});
        self.selection.record(&mut metadata);
        if let Some(provenance) = self.config.system.provenance_json() {
            metadata["structure_provenance"] = provenance;
        }
        self.config.annotate_structure(&mut metadata);
        // Both stages use the resolved selection, with no error-triggered fallback.
        metadata["nscf"] = self.selection.json();
        metadata["band_data"] = json!({"ordering":"spin_k_band", "shape":[result.eigenvalues.len(), result.points.len(), result.bands()],
            "eigenvalues_ha":result.eigenvalues,"residuals_ha":result.residuals});
        if let Some(a) = &result.augmented {
            metadata["augmented"] = a.clone();
        }
        if let Some(mb) = &self.options.mixed_basis {
            metadata["mixed_basis"] = json!({
                "ecut_pw_ha": self.options.cutoff_hartree,
                "ecut_aug_ha": mb.ecut_aug_ha,
                "enrichment": mb.enrichment.label(),
                "overlap_threshold": mb.overlap_threshold,
                "descriptor": refscf::frozen_hubbard::mixed_basis_descriptor(Some(mb)),
            });
        }
        if self.options.hubbard.is_some() {
            match (&scf.hubbard, &result.hubbard_nscf) {
                (
                    Some(HubbardScfRecord::Unpolarized(hub_scf)),
                    Some(HubbardNscfRecord::Unpolarized(hub_nscf)),
                ) => {
                    metadata["hubbard"] = hubbard_metadata_json(
                        hub_scf,
                        &scf.density,
                        &hub_nscf.min_overlap_eigenvalue,
                        hub_nscf.orthonormality_defect,
                        &hub_nscf.provenance_sha256,
                        &hub_nscf.v_frozen_sha256,
                    )?;
                }
                (
                    Some(HubbardScfRecord::CollinearSpin(hub_scf)),
                    Some(HubbardNscfRecord::CollinearSpin(hub_nscf)),
                ) => {
                    metadata["hubbard"] = hubbard_spin_metadata_json(
                        hub_scf,
                        &scf.density,
                        &hub_nscf.min_overlap_eigenvalue,
                        hub_nscf.orthonormality_defect,
                        &hub_nscf.provenance_sha256,
                        &hub_nscf.v_frozen_sha256,
                        &hub_nscf.v_frozen_spin_sha256,
                    )?;
                }
                _ => {
                    return Err(err(
                        4,
                        "hubbard: missing frozen-V_U SCF/NSCF provenance record; refusing to emit outputs",
                    ));
                }
            }
        }
        if result.polarized() {
            metadata["schema_version"] = json!(2);
            metadata["vbm"]["spin_index"] = json!(edges.vs);
            metadata["cbm"]["spin_index"] = json!(edges.cs);
            let mut spin_meta = json!({"mode":"collinear","channel_order":["up","down"],
                "occupied_bands":result.occupied,"axis_cartesian":self.config.spin_sector(result.electrons).ok().flatten().map(|s| s.axis_cartesian),
                "density_hash_order":"up then down, C order, little-endian f64",
                "band_columns":"up bands followed by down bands; nbands is per channel",
                "dos_columns":"spin-summed; DOSCAR and band_data retain channels"});
            if let Some(HubbardScfRecord::CollinearSpin(hub_scf)) = &scf.hubbard {
                let f = &hub_scf.frozen;
                spin_meta["constraint"] = json!(f.constraint().label());
                spin_meta["electrons"] = json!(f.electrons());
                spin_meta["channel_electrons"] = json!(f.channel_electrons());
                spin_meta["total_moment_mu_b"] = json!(f.total_moment_mu_b());
                spin_meta["temperature_ha"] = json!(f.constraint().theta_ha());
                spin_meta["chemical_potentials_ha"] = json!(f.chemical_potentials_ha());
                if f.constraint().theta_ha().is_some() {
                    metadata["energy_reference"] = json!("SCF Fermi level (chemical potential)");
                }
            }
            metadata["spin"] = spin_meta;
            metadata["residuals_hartree"] = json!(result.residuals);
        }
        Ok(metadata)
    }
    pub fn write(&self, name: &str, text: &str) -> Result<(), RunError> {
        fs::write(self.out.join(name), text)?;
        Ok(())
    }
    pub fn json(&self, name: &str, value: &Value) -> Result<(), RunError> {
        self.write(
            name,
            &serde_json::to_string_pretty(value).map_err(|e| err(5, e))?,
        )
    }
    pub fn vasp_header(&self, eigenval: bool, polarized: bool) -> String {
        // EIGENVAL: NBLOCK*KBLOCK=1, ISPIN=1/2. DOSCAR: no partial DOS,
        // unused NCDIJ=0. Remaining header fields have the same layout.
        let flags = if eigenval {
            if polarized { "1 2" } else { "1 1" }
        } else {
            "0 0"
        };
        let n = self.atoms.len();
        let a = self.cell.lattice_columns_bohr();
        let lengths: [f64; 3] = std::array::from_fn(|j| {
            Angstrom::from(Bohr((0..3).map(|i| a[i][j] * a[i][j]).sum::<f64>().sqrt())).0 * 1e-10
        });
        let volume = self.cell.volume_bohr3() * Angstrom::from(Bohr(1.0)).0.powi(3);
        format!(
            "{n} {n} {flags}\n{volume:.16e} {:.16e} {:.16e} {:.16e} 0.0\n0.0\nCAR\nrust-dft VBM-referenced export (not VASP)\n",
            lengths[0], lengths[1], lengths[2]
        )
    }
}

/// Normalize a path lexically (resolving `.` and `..` without touching disk)
/// anchored at the current working directory when relative.
fn normalize_lexical(path: &Path) -> Result<PathBuf, RunError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

/// Resolve a planned output file destination to a canonical path even if the
/// target file (or trailing subdirectories) do not yet exist.
pub(crate) fn resolve_destination_canonical(path: &Path) -> Result<PathBuf, RunError> {
    let norm = normalize_lexical(path)?;
    if let Ok(canon) = fs::canonicalize(&norm) {
        return Ok(canon);
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = norm.as_path();
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut full = canon_parent;
            for seg in tail.into_iter().rev() {
                full.push(seg);
            }
            return Ok(full);
        }
        cur = parent;
    }
    Ok(norm)
}

#[cfg(unix)]
fn same_file_inode(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(a), fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_file_inode(_a: &Path, _b: &Path) -> bool {
    false
}

/// Common pre-flight output destination guard shared by `Context::load_with`
/// and extra output flags such as `baandi transport --export-bands`.
/// Refuses symlinks (including dangling), directories/nonregular files,
/// hard-linked files, input-file overwrites, and output-path collisions.
pub(crate) fn check_output_destination(
    path: &Path,
    inputs: &[PathBuf],
    reserved_outputs: &[PathBuf],
) -> Result<PathBuf, RunError> {
    if path.as_os_str().is_empty() {
        return Err(err(5, "refusing empty output path"));
    }
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.file_type().is_file() {
                return Err(err(
                    5,
                    format!("refusing nonregular output {}", path.display()),
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(err(
                        5,
                        format!("refusing hard-linked output {}", path.display()),
                    ));
                }
            }
            let canon = fs::canonicalize(path)?;
            if inputs
                .iter()
                .any(|inp| inp == &canon || same_file_inode(path, inp))
            {
                return Err(err(
                    5,
                    format!("refusing to overwrite an input {}", path.display()),
                ));
            }
            if reserved_outputs
                .iter()
                .any(|out| out == &canon || same_file_inode(path, out))
            {
                return Err(err(
                    5,
                    format!("refusing output path collision {}", path.display()),
                ));
            }
            Ok(canon)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Also check parent chain does not contain a regular file blocking creation.
            let canon = resolve_destination_canonical(path)?;
            if let Some(parent) = canon.parent() {
                for anc in parent.ancestors() {
                    if let Ok(m) = fs::symlink_metadata(anc) {
                        if !m.file_type().is_dir() {
                            return Err(err(
                                5,
                                format!(
                                    "refusing output under non-directory path {}",
                                    anc.display()
                                ),
                            ));
                        }
                        break;
                    }
                }
            }
            if inputs.iter().any(|inp| inp == &canon) {
                return Err(err(
                    5,
                    format!("refusing to overwrite an input {}", path.display()),
                ));
            }
            if reserved_outputs.iter().any(|out| out == &canon) {
                return Err(err(
                    5,
                    format!("refusing output path collision {}", path.display()),
                ));
            }
            Ok(canon)
        }
        Err(e) => Err(e.into()),
    }
}

/// USPP/PAW record of a fixed-density solve (`augmented` in bands.json,
/// dos.json, nscf.json and results.json): class, grids, the S-metric and
/// augmentation checks. `occupied` bands per k carry 2 electrons with the k
/// weights of this sampling (a band path's equal weights give a per-point
/// average, not a Brillouin-zone integral).
pub fn augmented_json(result: &refscf::nscf::NscfResult, occupied: usize) -> Option<Value> {
    let a = result.augmented.as_ref()?;
    let weights: Vec<f64> = result.points.iter().map(|p| p.weight).collect();
    let weight_sum: f64 = weights.iter().sum();
    let (mut soft, mut aug) = (0., 0.);
    let mut s_norm_defect = 0_f64;
    for (k, w) in weights.iter().enumerate() {
        for n in 0..a.band_soft_norm[0][k].len() {
            let (x, q) = (a.band_soft_norm[0][k][n], a.band_augmentation[0][k][n]);
            s_norm_defect = s_norm_defect.max((x + q - 1.).abs());
            if n < occupied {
                soft += 2. * w * x;
                aug += 2. * w * q;
            }
        }
    }
    Some(json!({
        "class": a.class,
        "ticket": "USPP-PAW-NSCF-BANDS",
        "method": "fixed total density n = ~n + n_aug of the SCF; V_eff[n]; D_eff = D0 + int V_eff Q (+ D_PAW at the SCF's delivered rho_ij, frozen); projectors and S rebuilt at every k; generalized H x = eps S x (Davidson)",
        "ecutrho_ha": a.ecutrho_ha,
        "dense_fft_grid": a.dense_grid,
        "smooth_fft_grid": a.smooth_grid,
        "paw_rho_ij_frozen": a.paw_rho_frozen,
        "min_overlap_eigenvalue": a.min_overlap_eigenvalue,
        "max_s_orthonormality_defect": a.max_s_orthonormality_defect,
        "max_band_s_norm_defect": s_norm_defect,
        "residual_definition": "fresh ||H x - eps S x|| (Ha)",
        "electron_count": {
            "occupied_bands": occupied,
            "k_weight_sum": weight_sum,
            "soft_electrons": soft,
            "augmentation_electrons": aug,
            "total_electrons": soft + aug,
            "expected_electrons": 2. * occupied as f64 * weight_sum,
            "definition": "sum_k w_k sum_{n<occupied} 2 (x^H x + sum_ab Re(conj(b_a) b_b) q_ab)",
        },
        "insulator_augmentation_charge_e": a.insulator_augmentation_charge,
        "scf_augmentation_charge_e": a.scf_augmentation_charge,
        "scf_eigenvalue_max_deviation_ha": a.scf_eigenvalue_max_deviation_ha,
        "energy_reference_note": "eigenvalues use the BAANDI G=0 convention of the SCF potential; band/DOS views are VBM referenced",
    }))
}
/// SCF path of the density the spectrum was computed at (ADR 0043): profile,
/// threshold and verification outcome. The NSCF solve itself is always the
/// all-bands residual solve (`eigen_tolerance_hartree`).
fn scf_path_json(options: &ScfOptions, scf: &ScfResult) -> Value {
    path_json(options, scf.verification.as_ref(), scf.certified)
}
fn path_json(
    options: &ScfOptions,
    verification: Option<&dft_engine::VerificationReport>,
    certified: bool,
) -> Value {
    json!({
        "effective_profile": if options.standard.is_some() { "standard" } else { "strict" },
        "standard_threshold_ha": options.standard.map(|p| p.threshold_ha),
        "verification": if options.standard.is_some() { options.verification.name() } else { "strict_certificate" },
        "verified": verification.map(|v| v.passed()),
        "verification_attempts": verification.map(|v| v.attempts.len()),
        "certified": certified,
        "switch": "BAANDI_REFERENCE_STRICT", "adr": "0043"
    })
}
/// Build and verify the additive `"hubbard"` metadata block shared by `bands`, `dos`, and `nscf`.
pub fn hubbard_metadata_json(
    hub_scf: &HubbardScfMeta,
    density: &[dft_physics::data::Array3<f64>],
    min_overlap_eigenvalue: &[f64],
    orthonormality_defect: f64,
    nscf_provenance_sha256: &str,
    nscf_v_frozen_sha256: &str,
) -> Result<Value, RunError> {
    let frozen = &hub_scf.frozen;
    frozen.verify_v_immutable().map_err(|e| err(4, e))?;
    let cur_density_sha = refscf::frozen_hubbard::density_digest(density).map_err(|e| err(4, e))?;
    if cur_density_sha != frozen.density_sha256() {
        return Err(err(
            4,
            "hubbard: density SHA-256 mismatch against FrozenHubbard provenance",
        ));
    }
    if nscf_provenance_sha256 != frozen.provenance_sha256()
        || nscf_v_frozen_sha256 != frozen.v_frozen_sha256()
    {
        return Err(err(
            4,
            "hubbard: NSCF provenance/v_frozen SHA-256 mismatch against FrozenHubbard handoff",
        ));
    }
    let sites: Vec<Value> = frozen
        .records()
        .iter()
        .map(|r| {
            json!({
                "atom": r.atom + 1,
                "species": r.species,
                "channel": r.channel_label,
                "l": r.l,
                "u_ha": r.u_ha,
                "j_ha": r.j_ha,
                "u_eff_ha": r.u_ha - r.j_ha,
                "u_ev": ev(r.u_ha),
                "j_ev": ev(r.j_ha),
                "u_eff_ev": ev(r.u_ha - r.j_ha),
            })
        })
        .collect();
    Ok(json!({
        "form": "dudarev",
        "projector": frozen.model().projector.name(),
        "mixing": frozen.model().mixing.name(),
        "active": frozen.active(),
        "sites": sites,
        "occupation_source": frozen.occupation_source().label(),
        "density_sha256": frozen.density_sha256(),
        "n_in_sha256": frozen.n_in_sha256(),
        "n_out_sha256": frozen.n_out_sha256(),
        "v_frozen_sha256": frozen.v_frozen_sha256(),
        "provenance_sha256": frozen.provenance_sha256(),
        "nscf_store_hubbard_key": frozen.nscf_store_hubbard_key(),
        "max_imag_n": frozen.max_imag_n(),
        "scf_verified": hub_scf.scf_verified,
        "scf_verification_attempts": hub_scf.verification_attempts,
        "functional": frozen.functional().name(),
        "pw92_prefactor": frozen.pw92_prefactor().name(),
        "mixed_basis_descriptor": frozen.mixed_basis_descriptor(),
        "scf_occupation_residual": hub_scf.scf_occupation_residual,
        "polish_occupation_residual": hub_scf.polish_occupation_residual,
        "max_eig_shift_from_scf_ha": hub_scf.max_eig_shift_from_scf_ha,
        "max_occ_eig_shift_from_scf_ha": hub_scf.max_occ_eig_shift_from_scf_ha,
        "scf_energy_hartree": hub_scf.scf_energy_hartree,
        "polished_vbm_ha": hub_scf.polished_vbm_ha,
        "polished_cbm_ha": hub_scf.polished_cbm_ha,
        "polished_gap_ha": hub_scf.polished_gap_ha,
        "polished_direct_gap_ha": hub_scf.polished_direct_gap_ha,
        "polished_max_residual_ha": hub_scf.polished_max_residual_ha,
        "polish_band_sum_shift_ha": hub_scf.polish_band_sum_shift_ha,
        "scf_hubbard_energy_ha": hub_scf.scf_hubbard_energy_ha,
        "polish_hubbard_energy_ha": hub_scf.polish_hubbard_energy_ha,
        "polish_hubbard_remainder_ha": hub_scf.polish_hubbard_remainder_ha,
        "min_overlap_eigenvalue_per_k": min_overlap_eigenvalue,
        "orthonormality_defect": orthonormality_defect,
        "frozen_vu_invariance_verified": true,
    }))
}

/// Build and verify the additive v3 `"hubbard"` metadata block for collinear
/// 2-spin `bands`, `dos`, and `nscf`.
pub fn hubbard_spin_metadata_json(
    hub_scf: &HubbardSpinScfMeta,
    density: &[dft_physics::data::Array3<f64>],
    min_overlap_eigenvalue: &[f64],
    orthonormality_defect: f64,
    nscf_provenance_sha256: &str,
    nscf_v_frozen_sha256: &str,
    nscf_v_frozen_spin_sha256: &[String; 2],
) -> Result<Value, RunError> {
    let frozen = &hub_scf.frozen;
    frozen.verify_v_immutable().map_err(|e| err(4, e))?;
    if density.len() != 2 {
        return Err(err(
            4,
            "hubbard: expected 2-channel collinear density for v3 metadata",
        ));
    }
    let cur_up = refscf::frozen_hubbard::density_digest(&density[0..1]).map_err(|e| err(4, e))?;
    let cur_dn = refscf::frozen_hubbard::density_digest(&density[1..2]).map_err(|e| err(4, e))?;
    let cur_all = refscf::frozen_hubbard::density_digest(density).map_err(|e| err(4, e))?;
    if cur_up != frozen.density_up_sha256()
        || cur_dn != frozen.density_dn_sha256()
        || cur_all != frozen.density_sha256()
    {
        return Err(err(
            4,
            "hubbard: collinear density SHA-256 mismatch against FrozenHubbardSpin provenance",
        ));
    }
    let v_spin = frozen.v_frozen_spin_sha256();
    if nscf_provenance_sha256 != frozen.provenance_sha256()
        || nscf_v_frozen_sha256 != frozen.v_frozen_sha256()
        || nscf_v_frozen_spin_sha256[0] != v_spin[0]
        || nscf_v_frozen_spin_sha256[1] != v_spin[1]
    {
        return Err(err(
            4,
            "hubbard: collinear NSCF provenance/v_frozen SHA-256 mismatch against FrozenHubbardSpin",
        ));
    }
    let sites: Vec<Value> = frozen
        .records()
        .iter()
        .map(|r| {
            json!({
                "atom": r.atom + 1,
                "species": r.species,
                "channel": r.channel_label,
                "l": r.l,
                "u_ha": r.u_ha,
                "j_ha": r.j_ha,
                "u_eff_ha": r.u_ha - r.j_ha,
                "u_ev": ev(r.u_ha),
                "j_ev": ev(r.j_ha),
                "u_eff_ev": ev(r.u_ha - r.j_ha),
            })
        })
        .collect();
    Ok(json!({
        "schema_version": 3,
        "form": "dudarev",
        "projector": frozen.model().projector.name(),
        "mixing": frozen.model().mixing.name(),
        "active": frozen.active(),
        "spins": 2,
        "constraint": frozen.constraint().label(),
        "sites": sites,
        "ao_labels": frozen.ao_labels(),
        "ao_columns": frozen.ao_columns(),
        "occupation_source": frozen.occupation_source().label(),
        "density_up_sha256": frozen.density_up_sha256(),
        "density_dn_sha256": frozen.density_dn_sha256(),
        "density_sha256": frozen.density_sha256(),
        "n_in_spin_sha256": frozen.n_in_spin_sha256(),
        "n_out_spin_sha256": frozen.n_out_spin_sha256(),
        "v_frozen_spin_sha256": frozen.v_frozen_spin_sha256(),
        "n_in_sha256": frozen.n_in_sha256(),
        "n_out_sha256": frozen.n_out_sha256(),
        "v_frozen_sha256": frozen.v_frozen_sha256(),
        "provenance_sha256": frozen.provenance_sha256(),
        "nscf_store_hubbard_key": frozen.nscf_store_hubbard_key(),
        "tau_n": frozen.tau_n(),
        "occupation_residual_per_spin": frozen.occupation_residual_per_spin(),
        "max_imag_n_per_spin": frozen.max_imag_n_per_spin(),
        "scf_verified": hub_scf.scf_verified,
        "scf_verification_attempts": hub_scf.verification_attempts,
        "scf_energy_hartree": hub_scf.scf_energy_hartree,
        "scf_free_energy_hartree": hub_scf.scf_free_energy_hartree,
        "scf_hubbard_energy_ha": hub_scf.scf_hubbard_energy_ha,
        "functional": frozen.functional().name(),
        "pw92_prefactor": frozen.pw92_prefactor().name(),
        "mixed_basis_descriptor": frozen.mixed_basis_descriptor(),
        "min_overlap_eigenvalue_per_k": min_overlap_eigenvalue,
        "orthonormality_defect": orthonormality_defect,
        "frozen_vu_invariance_verified": true,
    }))
}

/// Compute energy-reference edges for `bands` and `dos`, supporting finite-T
/// Fermi-level referencing and half-metallic collinear `+U` states without
/// failing when opposite-spin bands overlap.
pub fn edges_for_scf(result: &Spectrum, scf: &Scf) -> Result<Edges, RunError> {
    if let Some(HubbardScfRecord::CollinearSpin(meta)) = &scf.hubbard {
        let mus = meta.frozen.chemical_potentials_ha();
        if let Some(mu_ref) = match mus {
            [Some(a), Some(b)] => Some(0.5 * (a + b)),
            [Some(a), None] => Some(a),
            [None, Some(b)] => Some(b),
            [None, None] => None,
        } {
            return Ok(Edges {
                vbm: mu_ref,
                cbm: mu_ref,
                vi: 0,
                ci: 0,
                vs: 0,
                cs: 0,
            });
        }
        let mut e = Edges {
            vbm: f64::NEG_INFINITY,
            cbm: f64::INFINITY,
            vi: 0,
            ci: 0,
            vs: 0,
            cs: 0,
        };
        for (spin, (channel, &occupied)) in
            result.eigenvalues.iter().zip(&result.occupied).enumerate()
        {
            for (i, values) in channel.iter().enumerate() {
                if occupied > 0 && occupied <= values.len() && values[occupied - 1] > e.vbm {
                    e.vbm = values[occupied - 1];
                    e.vi = i;
                    e.vs = spin;
                }
                if occupied < values.len() && values[occupied] < e.cbm {
                    e.cbm = values[occupied];
                    e.ci = i;
                    e.cs = spin;
                }
            }
        }
        if !e.vbm.is_finite() {
            e.vbm = result.eigenvalues[0][0][0];
        }
        if !e.cbm.is_finite() {
            e.cbm = e.vbm;
        }
        return Ok(e);
    }
    edges(result)
}

pub struct Edges {
    pub vbm: f64,
    pub cbm: f64,
    pub vi: usize,
    pub ci: usize,
    pub vs: usize,
    pub cs: usize,
}
pub fn edges(result: &Spectrum) -> Result<Edges, RunError> {
    let mut e = Edges {
        vbm: f64::NEG_INFINITY,
        cbm: f64::INFINITY,
        vi: 0,
        ci: 0,
        vs: 0,
        cs: 0,
    };
    for (spin, (channel, &occupied)) in result.eigenvalues.iter().zip(&result.occupied).enumerate()
    {
        for (i, values) in channel.iter().enumerate() {
            if occupied > 0 && values[occupied - 1] > e.vbm {
                e.vbm = values[occupied - 1];
                e.vi = i;
                e.vs = spin;
            }
            if values[occupied] < e.cbm {
                e.cbm = values[occupied];
                e.ci = i;
                e.cs = spin;
            }
        }
    }
    if e.cbm <= e.vbm {
        return Err(err(
            4,
            "computed sampling has overlapping bands; insulating VBM reference is unavailable (smearing unsupported)",
        ));
    }
    Ok(e)
}
pub fn agr_world(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> String {
    format!(
        "@ world xmin {xmin:.16e}\n@ world xmax {xmax:.16e}\n@ world ymin {ymin:.16e}\n@ world ymax {ymax:.16e}\n@ xaxis tick major {:.16e}\n@ yaxis tick major {:.16e}\n",
        (xmax - xmin) / 5.0,
        (ymax - ymin) / 5.0
    )
}

pub fn agr_header(x: &str, y: &str) -> String {
    format!(
        "# rust-dft portable Grace project\n@version 50122\n@with g0\n@ xaxis label \"{x}\"\n@ yaxis label \"{y}\"\n"
    )
}

fn path(config: &Config, cell: &Cell) -> Result<KPath, RunError> {
    let b = config
        .bands
        .as_ref()
        .ok_or_else(|| err(1, "bands requires a [bands] table"))?;
    let vertices = match (&b.preset, &b.points) {
        (Some(name), None) => kpath::preset(cell, name).map_err(|e| err(1, e))?,
        (None, Some(points)) => points
            .iter()
            .map(|p| kpath::Vertex {
                label: p.label.clone(),
                fractional: p.fractional,
                break_before: p.break_before,
            })
            .collect(),
        _ => {
            return Err(err(
                1,
                "supply exactly one of bands.preset and bands.points",
            ));
        }
    };
    if b.points_per_segment.is_some() && b.spacing_inv_bohr.is_some() {
        return Err(err(1, "choose points_per_segment or spacing_inv_bohr"));
    }
    kpath::generate(
        cell,
        &vertices,
        b.points_per_segment.unwrap_or(20),
        b.spacing_inv_bohr,
    )
    .map_err(|e| err(1, e))
}
fn csv_label(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// Files written by the `bands` driver.
pub const OUTPUT_FILES: &[&str] = &[
    "bands.csv",
    "bands_labels.csv",
    "bands.json",
    "results.json",
    "bands.dat",
    "bands.dat.gnu",
    "bands.agr",
    "EIGENVAL",
    "bands.svg",
];

/// Validate `[bands]` geometry/path settings without running SCF/NSCF.
pub fn validate_config(config: &Config, cell: &Cell) -> Result<usize, RunError> {
    let p = path(config, cell)?;
    Ok(p.fractional.len())
}

pub fn execute(input: &Path, output: Option<&Path>) -> Result<(), RunError> {
    let ctx = Context::load_postscf(
        input,
        output,
        crate::driver_select::Command::Bands,
        OUTPUT_FILES,
    )?;
    let _ = path(&ctx.config, &ctx.cell)?;
    let scf = ctx.scf()?;
    execute_with_scf(&ctx, &scf)
}

/// Shared band-structure execution over a precomputed certified SCF state.
pub fn execute_with_scf(ctx: &Context, scf: &Scf) -> Result<(), RunError> {
    let path = path(&ctx.config, &ctx.cell)?;
    let b = ctx.config.bands.as_ref().unwrap();
    let points: Vec<_> = path
        .fractional
        .iter()
        .map(|&fractional| KPoint {
            fractional,
            weight: 1.0 / path.fractional.len() as f64,
        })
        .collect();
    let result = ctx.spectrum(
        scf,
        &points,
        b.nbands,
        b.eigen_tolerance_ha,
        b.max_iterations,
    )?;
    let edge = edges_for_scf(&result, scf)?;
    let spectra = result.spectra_ev(edge.vbm);
    let nb = spectra[0].len();
    let mut csv = String::from(
        "# k fractional; distance 1/Bohr; energies eV relative to sampled VBM\nk_index,distance_inv_bohr,kx,ky,kz",
    );
    for band in 1..=nb {
        write!(csv, ",band_{band}").unwrap();
    }
    csv.push('\n');
    let mut dat = String::from(
        "# distance_inv_bohr band_1..band_N_eV_relative_to_VBM; blank lines mark path breaks\n",
    );
    let mut eigenval = ctx.vasp_header(true, result.polarized());
    writeln!(
        eigenval,
        "{:.0} {} {}",
        result.electrons,
        points.len(),
        result.bands()
    )
    .unwrap();
    for (i, (p, energies)) in points.iter().zip(&spectra).enumerate() {
        if path.breaks.contains(&i) {
            dat.push('\n');
        }
        write!(
            csv,
            "{i},{:.16e},{:.16e},{:.16e},{:.16e}",
            path.distances[i], p.fractional[0], p.fractional[1], p.fractional[2]
        )
        .unwrap();
        write!(dat, "{:.16e}", path.distances[i]).unwrap();
        writeln!(
            eigenval,
            "\n{:.16e} {:.16e} {:.16e} 0.0",
            p.fractional[0], p.fractional[1], p.fractional[2]
        )
        .unwrap();
        for &energy in energies {
            write!(csv, ",{energy:.16e}").unwrap();
            write!(dat, " {energy:.16e}").unwrap();
        }
        for band in 0..result.bands() {
            if result.polarized() {
                // ISPIN=2: band, epsilon_up, epsilon_down, f_up, f_down.
                writeln!(
                    eigenval,
                    "{} {:.16e} {:.16e} {:.1} {:.1}",
                    band + 1,
                    energies[band],
                    energies[result.bands() + band],
                    if band < result.occupied[0] { 1.0 } else { 0.0 },
                    if band < result.occupied[1] { 1.0 } else { 0.0 }
                )
                .unwrap();
            } else {
                writeln!(
                    eigenval,
                    "{} {:.16e} {:.1}",
                    band + 1,
                    energies[band],
                    if band < result.occupied[0] { 2.0 } else { 0.0 }
                )
                .unwrap();
            }
        }
        csv.push('\n');
        dat.push('\n');
    }
    let mut labels = String::from("label,k_index,distance\n");
    for l in &path.labels {
        writeln!(
            labels,
            "{},{},{:.16e}",
            csv_label(&l.label),
            l.index,
            l.distance
        )
        .unwrap();
    }
    let mut gnu = String::from(
        "# rust-dft: x in 1/Bohr; energy in eV relative to VBM; one band/branch per block\n",
    );
    let mut agr = agr_header("Path (1/Bohr)", "Energy relative to VBM (eV)");
    let min_energy = spectra
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_energy = spectra
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    agr.push_str(&agr_world(
        0.0,
        *path.distances.last().unwrap(),
        min_energy - 0.1,
        max_energy + 0.1,
    ));
    let mut set = 0;
    let mut starts = vec![0];
    starts.extend(&path.breaks);
    starts.push(points.len());
    for band in 0..nb {
        for range in starts.windows(2) {
            writeln!(agr, "@target G0.S{set}\n@type xy").unwrap();
            set += 1;
            for (i, energies) in spectra.iter().enumerate().take(range[1]).skip(range[0]) {
                writeln!(gnu, "{:.16e} {:.16e}", path.distances[i], energies[band]).unwrap();
                writeln!(agr, "{:.16e} {:.16e}", path.distances[i], energies[band]).unwrap();
            }
            gnu.push('\n');
            agr.push_str("&\n");
        }
    }
    let mut meta = ctx.metadata(&result, &edge, scf)?;
    meta["path_break_indices"] = json!(path.breaks);
    meta["path_labels"] = json!(
        path.labels
            .iter()
            .map(|l| json!({"label":l.label,"k_index":l.index,"distance_inv_bohr":l.distance}))
            .collect::<Vec<_>>()
    );
    meta["sampling_role"] =
        json!("path points are not a Brillouin-zone quadrature; EIGENVAL weights are zero");
    for (name, text) in [
        ("bands.csv", csv),
        ("bands_labels.csv", labels),
        ("bands.dat", dat),
        ("bands.dat.gnu", gnu),
        ("bands.agr", agr),
        ("EIGENVAL", eigenval),
    ] {
        ctx.write(name, &text)?;
    }
    ctx.json("bands.json", &meta)?;
    ctx.json("results.json", &meta)?;
    let status = std::process::Command::new("python3")
        .args([
            "-I",
            "-c",
            include_str!("../../../scripts/plot_bands_dos.py"),
        ])
        .arg(ctx.out.join("bands.csv"))
        .arg("-o")
        .arg(ctx.out.join("bands.svg"))
        .status()?;
    if !status.success() {
        return Err(err(5, "SVG generation failed; Python 3 required"));
    }
    println!(
        "VBM {:.12} Ha at {:?}; CBM {:.12} Ha at {:?}; sampled gap {:.9} eV",
        edge.vbm,
        points[edge.vi].fractional,
        edge.cbm,
        points[edge.ci].fractional,
        ev(edge.cbm - edge.vbm)
    );
    Ok(())
}
