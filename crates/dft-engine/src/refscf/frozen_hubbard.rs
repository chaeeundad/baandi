//! Staged frozen-$V_U$ active-Hubbard post-SCF (`bands`, `dos`, `nscf`) handoff
//! and D1(a) fixed-occupation insulator active-Hubbard SCF prerequisite.
//!
//! Design contract:
//! - Public non-staged `refscf::nscf`, `mixed_basis_nscf`, CLI `bands`/`dos`/`nscf`,
//!   and active-`U` checkpoint save/resume remain strictly fail-closed.
//! - A converged SCF produces an immutable [`FrozenHubbard`] handoff binding
//!   the converged on-site occupations `n_in` (verified against `n_out` within
//!   `tau_n`), precomputed `V^s = U_eff (1/2 I - n_in^s)`, density digest,
//!   geometry/species digest, basis/cutoff/radial-rule descriptor, and full
//!   SHA-256 provenance digest.
//! - At every NSCF k-point `k'`, projectors are rebuilt fresh for `k'` (never
//!   reusing any SCF k-index cache), and `V_U` is held strictly frozen.

use super::{
    electronic,
    hubbard::{self as ref_hubbard, HubbardDelivery, HubbardModel, SiteRecord},
    nscf::{BandOptions, BandSolver, BandStore, NoStore, NscfResult},
    profile::Profile,
};
use crate::{
    energy::EnergyAudit,
    model::{ScfError, SpeciesPotential},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{
    data::Array3,
    hubbard::{self as phys_hubbard, AoChannel, Occupations, Site},
    mixed_basis::MixedBasisConfig,
};
use sha2::{Digest, Sha256};

/// Pre-registered default SCF occupation self-consistency admission tolerance (`tau_n`).
pub const DEFAULT_OCCUPATION_TOLERANCE: f64 = 1e-6;

/// Pre-registered default minimum insulating band gap (Ha) required by Stage 1B
/// fixed-occupation insulator active-Hubbard SCF.
pub const DEFAULT_INSULATOR_MIN_GAP_HA: f64 = 1e-3;

fn hub_err(e: phys_hubbard::HubbardError) -> ScfError {
    ScfError::Numerical(e.to_string())
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn hash_f64(hasher: &mut Sha256, v: f64) {
    hasher.update(v.to_bits().to_le_bytes());
}

fn hash_usize(hasher: &mut Sha256, v: usize) {
    hasher.update((v as u64).to_le_bytes());
}

fn hash_str(hasher: &mut Sha256, s: &str) {
    hash_usize(hasher, s.len());
    hasher.update(s.as_bytes());
}

pub(crate) fn mixed_basis_descriptor(mb: Option<&MixedBasisConfig>) -> String {
    mb.map_or_else(
        || "none".to_owned(),
        |cfg| {
            format!(
                "aug:{}:enr:{}:thr:{}:sp:{:?}",
                cfg.ecut_aug_ha.to_bits(),
                cfg.enrichment.label(),
                cfg.overlap_threshold.to_bits(),
                cfg.species_filter
            )
        },
    )
}

pub(crate) fn density_digest(density: &[Array3<f64>]) -> Result<String, ScfError> {
    let mut hasher = Sha256::new();
    hash_str(&mut hasher, "baandi.density.v1");
    hash_usize(&mut hasher, density.len());
    for ch in density {
        let shape = ch.shape();
        hash_usize(&mut hasher, shape.len());
        for &d in shape {
            hash_usize(&mut hasher, d);
        }
        for &val in ch {
            if !val.is_finite() {
                return Err(ScfError::NonFinite);
            }
            hash_f64(&mut hasher, val);
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub(crate) fn occupations_digest(occ: &Occupations) -> Result<String, ScfError> {
    let mut hasher = Sha256::new();
    hash_str(&mut hasher, "baandi.hubbard.occupations.v1");
    hash_usize(&mut hasher, occ.spins());
    hash_usize(&mut hasher, occ.sites());
    for &d in occ.dims() {
        hash_usize(&mut hasher, d);
    }
    for &z in occ.as_slice() {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(ScfError::NonFinite);
        }
        hash_f64(&mut hasher, z.re);
        hash_f64(&mut hasher, z.im);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub(crate) fn cell_atoms_digest(cell: &Cell, atoms: &[Atom]) -> String {
    let mut hasher = Sha256::new();
    hash_str(&mut hasher, "baandi.geometry.v1");
    let cols = cell.lattice_columns_bohr();
    for col in cols {
        for x in col {
            hash_f64(&mut hasher, x);
        }
    }
    hash_usize(&mut hasher, atoms.len());
    for a in atoms {
        hash_str(&mut hasher, &a.species);
        for x in a.fractional_position {
            hash_f64(&mut hasher, x);
        }
    }
    format!("{:x}", hasher.finalize())
}

/// Shared AO-channel and Hubbard-site assembly matching SCF order identically for
/// both pure-PW (`refscf::hubbard`) and PW+AO (`mixed_basis::MixedBasisHubbard`).
pub(crate) struct HubbardGeometry<'a> {
    pub channels: Vec<AoChannel<'a>>,
    pub ao_labels: Vec<String>,
    pub ao_columns: usize,
    pub hubbard_columns: Vec<usize>,
    pub sites: Vec<Site>,
    pub records: Vec<SiteRecord>,
    pub fingerprint_text: String,
}

pub(crate) fn build_hubbard_geometry<'a>(
    model: &HubbardModel,
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'a>],
) -> Result<HubbardGeometry<'a>, ScfError> {
    model.validate(potentials)?;
    let pp_of = |label: &str| {
        potentials
            .iter()
            .find(|p| p.label == label)
            .map(|p| p.potential)
            .ok_or(ScfError::InvalidInput(
                "hubbard: atom species without potential",
            ))
    };

    let mut channels = Vec::new();
    let mut ao_labels = Vec::new();
    let mut hubbard_columns = Vec::new();
    let mut sites = Vec::new();
    let mut records = Vec::new();
    let mut column = 0usize;

    for (a, atom) in atoms.iter().enumerate() {
        let pp = pp_of(&atom.species)?;
        let wfcs = pp.atomic_wavefunctions().unwrap_or(&[]);
        for (c, w) in wfcs.iter().enumerate() {
            if w.l > phys_hubbard::MAX_L {
                continue;
            }
            let label = w
                .label
                .clone()
                .unwrap_or_else(|| format!("chi{}_l{}", c + 1, w.l));
            channels.push(AoChannel {
                atom: a,
                position_cartesian_bohr: cell
                    .fractional_to_cartesian_bohr(atom.fractional_position),
                potential: pp,
                channel: c,
                l: w.l,
            });
            ao_labels.push(format!("{}#{}:{}", atom.species, a + 1, label));
            if let Some(shell) = model
                .shells
                .iter()
                .find(|s| s.species == atom.species && s.channel == c)
            {
                hubbard_columns.extend(column..column + 2 * w.l + 1);
                sites.push(Site {
                    atom: a,
                    l: w.l,
                    u_eff_ha: shell.u_eff_ha(),
                });
                records.push(SiteRecord {
                    atom: a,
                    species: atom.species.clone(),
                    channel_label: label,
                    channel: c,
                    l: w.l,
                    u_ha: shell.u_ha,
                    j_ha: shell.j_ha,
                });
            }
            column += 2 * w.l + 1;
        }
    }
    if sites.is_empty() {
        return Err(ScfError::InvalidInput(
            "hubbard: no atom carries a [[hubbard.site]] shell",
        ));
    }
    let fingerprint_text = ref_hubbard::fingerprint(model, &ao_labels, &records, potentials);
    Ok(HubbardGeometry {
        channels,
        ao_labels,
        ao_columns: column,
        hubbard_columns,
        sites,
        records,
        fingerprint_text,
    })
}

/// Which SCF occupation matrix was used to construct `V_fr = U_eff (1/2 I - n)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrozenOccupationSource {
    /// Unpolished SCF handoff: `V_fr` built from delivered SCF map input `n_in`.
    ScfInput,
    /// Fixed-density final-operator polish handoff: `V_fr` built from delivered SCF
    /// output `n_out`, paired consistently with delivered SCF output density `rho_out`.
    ScfOutput,
}

impl FrozenOccupationSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::ScfInput => "scf_n_in",
            Self::ScfOutput => "scf_n_out",
        }
    }
}

/// Immutable in-process frozen-`V_U` handoff from a converged SCF run.
///
/// All fields are private and cryptographically bound by `provenance_sha256`
/// and `v_frozen_sha256`. Post-SCF solvers verify this provenance before
/// running and verify `v_frozen` immutability again on exit.
#[derive(Clone, Debug)]
pub struct FrozenHubbard {
    model: HubbardModel,
    sites: Vec<Site>,
    records: Vec<SiteRecord>,
    ao_labels: Vec<String>,
    ao_columns: usize,
    active: bool,
    spins: usize,
    occupation_source: FrozenOccupationSource,
    n_in: Occupations,
    n_out: Occupations,
    v_frozen: Occupations,
    occupation_residual: f64,
    tau_n: f64,
    scf_converged: bool,
    is_mixed_basis: bool,
    cutoff_ha_bits: u64,
    ecut_aug_ha_bits: Option<u64>,
    mixed_basis_descriptor: String,
    radial_even_rule: crate::RadialEvenRule,
    local_mesh: crate::LocalMesh,
    grid_dims: [usize; 3],
    projector_fingerprint_text: String,
    cell_atoms_sha256: String,
    density_sha256: String,
    n_in_sha256: String,
    n_out_sha256: String,
    v_frozen_sha256: String,
    provenance_sha256: String,
}

impl FrozenHubbard {
    /// Construct an immutable frozen-`V_U` handoff from a converged unpolarized
    /// electronic SCF run (Stage 1A: Fermi-Dirac SCF fixture; uses `n_in`).
    pub fn from_electronic_run(
        input: &StartInput<'_>,
        run: &electronic::Run,
        tau_n: f64,
    ) -> Result<Self, ScfError> {
        let delivery = run.hubbard.as_ref().ok_or(ScfError::InvalidInput(
            "frozen_hubbard: SCF run has no Hubbard delivery record",
        ))?;
        Self::seal(
            input,
            &run.density,
            run.converged,
            delivery,
            tau_n,
            FrozenOccupationSource::ScfInput,
        )
    }

    /// Construct an immutable frozen-`V_U` handoff from a certified Stage 1B
    /// fixed-occupation insulator active-Hubbard SCF run (unpolished, `n_in`).
    pub fn from_fixed_insulator_run(
        input: &StartInput<'_>,
        run: &FixedInsulatorHubbardRun,
        tau_n: f64,
    ) -> Result<Self, ScfError> {
        Self::seal(
            input,
            &run.density,
            run.converged,
            &run.hubbard,
            tau_n,
            FrozenOccupationSource::ScfInput,
        )
    }

    /// Construct an immutable frozen-`V_U` handoff pairing delivered SCF output
    /// density `rho_out` with delivered SCF output occupations `n_out`
    /// (`V_fr = U_eff (1/2 I - n_out)`), used by the opt-in fixed-density
    /// final-operator polish.
    pub fn from_fixed_insulator_output(
        input: &StartInput<'_>,
        run: &FixedInsulatorHubbardRun,
        tau_n: f64,
    ) -> Result<Self, ScfError> {
        Self::seal(
            input,
            &run.density,
            run.converged,
            &run.hubbard,
            tau_n,
            FrozenOccupationSource::ScfOutput,
        )
    }

    fn seal(
        input: &StartInput<'_>,
        density: &[Array3<f64>],
        scf_converged: bool,
        delivery: &HubbardDelivery,
        tau_n: f64,
        occupation_source: FrozenOccupationSource,
    ) -> Result<Self, ScfError> {
        if !scf_converged {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: refusing to freeze an unconverged SCF state",
            ));
        }
        if !tau_n.is_finite() || tau_n < 0.0 {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: tau_n must be finite and non-negative",
            ));
        }
        let model = input
            .options
            .hubbard
            .as_deref()
            .ok_or(ScfError::InvalidInput(
                "frozen_hubbard: StartInput has no [hubbard] model",
            ))?;
        if *model != delivery.model {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: StartInput [hubbard] model disagrees with SCF HubbardDelivery",
            ));
        }
        if density.len() != 1 || delivery.n_in.spins() != 1 || delivery.n_out.spins() != 1 {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: Stage 1A/1B supports spin-unpolarized (1-channel) states only",
            ));
        }
        let dims: [usize; 3] = density[0]
            .shape()
            .try_into()
            .map_err(|_| ScfError::InvalidInput("frozen_hubbard: invalid density rank"))?;
        if dims.contains(&0) {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: density grid must be non-empty",
            ));
        }

        let geom = build_hubbard_geometry(model, input.cell, input.atoms, input.potentials)?;
        if geom.records != delivery.sites
            || geom.ao_labels != delivery.ao_labels
            || geom.ao_columns != delivery.ao_columns
            || geom.fingerprint_text != delivery.fingerprint_text
        {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: SCF delivery site/projector metadata disagrees with StartInput",
            ));
        }

        let occupation_residual =
            ref_hubbard::Hubbard::max_frobenius(&delivery.n_out, &delivery.n_in)?;
        if !occupation_residual.is_finite() || (model.active() && occupation_residual > tau_n) {
            return Err(ScfError::Numerical(format!(
                "frozen_hubbard: SCF occupation residual {occupation_residual:e} exceeds admission bound tau_n = {tau_n:e}"
            )));
        }

        let n_source = match occupation_source {
            FrozenOccupationSource::ScfInput => &delivery.n_in,
            FrozenOccupationSource::ScfOutput => &delivery.n_out,
        };
        let mut v_frozen =
            Occupations::for_sites(n_source.spins(), &geom.sites).map_err(hub_err)?;
        phys_hubbard::potential(n_source, &geom.sites, &mut v_frozen).map_err(hub_err)?;

        let cell_atoms_sha256 = cell_atoms_digest(input.cell, input.atoms);
        let density_sha256 = density_digest(density)?;
        let n_in_sha256 = occupations_digest(&delivery.n_in)?;
        let n_out_sha256 = occupations_digest(&delivery.n_out)?;
        let v_frozen_sha256 = occupations_digest(&v_frozen)?;
        let mb_cfg = input.options.mixed_basis.as_deref();
        let is_mixed_basis = mb_cfg.is_some();
        let ecut_aug_ha_bits = mb_cfg.map(|c| c.ecut_aug_ha.to_bits());
        let mixed_basis_descriptor = mixed_basis_descriptor(mb_cfg);

        let mut frozen = Self {
            model: model.clone(),
            sites: geom.sites,
            records: geom.records,
            ao_labels: geom.ao_labels,
            ao_columns: geom.ao_columns,
            active: model.active(),
            spins: density.len(),
            occupation_source,
            n_in: delivery.n_in.clone(),
            n_out: delivery.n_out.clone(),
            v_frozen,
            occupation_residual,
            tau_n,
            scf_converged,
            is_mixed_basis,
            cutoff_ha_bits: input.options.cutoff_hartree.to_bits(),
            ecut_aug_ha_bits,
            mixed_basis_descriptor,
            radial_even_rule: input.options.radial_even_rule,
            local_mesh: input.options.local_mesh,
            grid_dims: dims,
            projector_fingerprint_text: geom.fingerprint_text,
            cell_atoms_sha256,
            density_sha256,
            n_in_sha256,
            n_out_sha256,
            v_frozen_sha256,
            provenance_sha256: String::new(),
        };
        frozen.provenance_sha256 = frozen.compute_provenance_sha256();
        Ok(frozen)
    }

    fn compute_provenance_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hash_str(&mut hasher, "baandi.frozen_hubbard.provenance.v1");
        hash_str(&mut hasher, self.occupation_source.label());
        hash_str(&mut hasher, self.model.projector.name());
        hash_str(&mut hasher, self.model.mixing.name());
        hash_usize(&mut hasher, usize::from(self.active));
        hash_usize(&mut hasher, self.spins);
        hash_usize(&mut hasher, self.sites.len());
        for (site, rec) in self.sites.iter().zip(&self.records) {
            hash_usize(&mut hasher, site.atom);
            hash_usize(&mut hasher, site.l);
            hash_f64(&mut hasher, site.u_eff_ha);
            hash_str(&mut hasher, &rec.species);
            hash_usize(&mut hasher, rec.channel);
            hash_f64(&mut hasher, rec.u_ha);
            hash_f64(&mut hasher, rec.j_ha);
        }
        hash_usize(&mut hasher, usize::from(self.scf_converged));
        hash_f64(&mut hasher, self.occupation_residual);
        hash_f64(&mut hasher, self.tau_n);
        hash_usize(&mut hasher, usize::from(self.is_mixed_basis));
        hasher.update(self.cutoff_ha_bits.to_le_bytes());
        match self.ecut_aug_ha_bits {
            Some(bits) => {
                hash_usize(&mut hasher, 1);
                hasher.update(bits.to_le_bytes());
            }
            None => hash_usize(&mut hasher, 0),
        }
        hash_str(&mut hasher, &self.mixed_basis_descriptor);
        hash_str(&mut hasher, &format!("{:?}", self.radial_even_rule));
        hash_str(&mut hasher, &format!("{:?}", self.local_mesh));
        for d in self.grid_dims {
            hash_usize(&mut hasher, d);
        }
        hash_str(&mut hasher, &self.projector_fingerprint_text);
        hash_str(&mut hasher, &self.cell_atoms_sha256);
        hash_str(&mut hasher, &self.density_sha256);
        hash_str(&mut hasher, &self.n_in_sha256);
        hash_str(&mut hasher, &self.n_out_sha256);
        hash_str(&mut hasher, &self.v_frozen_sha256);
        format!("{:x}", hasher.finalize())
    }

    /// Verify internal cryptographic integrity and exact compatibility with an
    /// NSCF `StartInput` and `density`. Fails closed on any mismatch.
    pub fn validate_against(
        &self,
        input: &StartInput<'_>,
        density: &[Array3<f64>],
    ) -> Result<(), ScfError> {
        if !self.scf_converged {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: SCF state is not converged",
            ));
        }
        if !self.occupation_residual.is_finite()
            || (self.active && self.occupation_residual > self.tau_n)
        {
            return Err(ScfError::Numerical(format!(
                "frozen_hubbard: occupation residual {:e} exceeds tau_n {:e}",
                self.occupation_residual, self.tau_n
            )));
        }
        self.verify_v_immutable()?;
        let expected_prov = self.compute_provenance_sha256();
        if expected_prov != self.provenance_sha256 {
            return Err(ScfError::Numerical(
                "frozen_hubbard: provenance SHA-256 mismatch (tampered frozen state)".into(),
            ));
        }
        let n_in_sha = occupations_digest(&self.n_in)?;
        if n_in_sha != self.n_in_sha256 {
            return Err(ScfError::Numerical(
                "frozen_hubbard: n_in SHA-256 mismatch (tampered occupations)".into(),
            ));
        }
        let n_out_sha = occupations_digest(&self.n_out)?;
        if n_out_sha != self.n_out_sha256 {
            return Err(ScfError::Numerical(
                "frozen_hubbard: n_out SHA-256 mismatch (tampered occupations)".into(),
            ));
        }
        let n_src = self.n_frozen();
        let mut v_check = Occupations::for_sites(n_src.spins(), &self.sites).map_err(hub_err)?;
        phys_hubbard::potential(n_src, &self.sites, &mut v_check).map_err(hub_err)?;
        if occupations_digest(&v_check)? != self.v_frozen_sha256 {
            return Err(ScfError::Numerical(format!(
                "frozen_hubbard: v_frozen disagrees with V({}) = U_eff (1/2 I - n)",
                self.occupation_source.label()
            )));
        }

        let model = input
            .options
            .hubbard
            .as_deref()
            .ok_or(ScfError::InvalidInput(
                "frozen_hubbard: NSCF input is missing [hubbard] model",
            ))?;
        if model.projector != self.model.projector {
            return Err(ScfError::Numerical(format!(
                "frozen_hubbard: projector mismatch (frozen '{}', NSCF '{}')",
                self.model.projector.name(),
                model.projector.name()
            )));
        }
        if *model != self.model {
            return Err(ScfError::Numerical(
                "frozen_hubbard: Hubbard model/U_eff/shell mismatch between frozen state and NSCF input"
                    .into(),
            ));
        }
        if density.len() != self.spins || self.n_in.spins() != self.spins || self.spins != 1 {
            return Err(ScfError::Numerical(format!(
                "frozen_hubbard: spin channel mismatch (frozen spins={}, density channels={})",
                self.spins,
                density.len()
            )));
        }
        let dims: [usize; 3] = density[0]
            .shape()
            .try_into()
            .map_err(|_| ScfError::InvalidInput("frozen_hubbard: invalid density rank"))?;
        if dims != self.grid_dims {
            return Err(ScfError::Numerical(format!(
                "frozen_hubbard: density grid mismatch (frozen {:?}, NSCF {:?})",
                self.grid_dims, dims
            )));
        }
        let cur_density_sha = density_digest(density)?;
        if cur_density_sha != self.density_sha256 {
            return Err(ScfError::Numerical(
                "frozen_hubbard: density SHA-256 mismatch against frozen SCF density".into(),
            ));
        }
        let cur_geom_sha = cell_atoms_digest(input.cell, input.atoms);
        if cur_geom_sha != self.cell_atoms_sha256 {
            return Err(ScfError::Numerical(
                "frozen_hubbard: cell/atom geometry mismatch against frozen SCF state".into(),
            ));
        }
        if input.options.cutoff_hartree.to_bits() != self.cutoff_ha_bits {
            return Err(ScfError::Numerical(
                "frozen_hubbard: plane-wave cutoff mismatch against frozen SCF state".into(),
            ));
        }
        let cur_mb = input.options.mixed_basis.as_deref();
        if cur_mb.is_some() != self.is_mixed_basis
            || cur_mb.map(|c| c.ecut_aug_ha.to_bits()) != self.ecut_aug_ha_bits
            || mixed_basis_descriptor(cur_mb) != self.mixed_basis_descriptor
        {
            return Err(ScfError::Numerical(
                "frozen_hubbard: basis / mixed_basis descriptor mismatch against frozen SCF state"
                    .into(),
            ));
        }
        if input.options.radial_even_rule != self.radial_even_rule {
            return Err(ScfError::Numerical(
                "frozen_hubbard: radial_even_rule mismatch against frozen SCF state".into(),
            ));
        }
        if input.options.local_mesh != self.local_mesh {
            return Err(ScfError::Numerical(
                "frozen_hubbard: local_mesh mismatch against frozen SCF state".into(),
            ));
        }
        let geom = build_hubbard_geometry(model, input.cell, input.atoms, input.potentials)?;
        if geom.records != self.records
            || geom.ao_labels != self.ao_labels
            || geom.ao_columns != self.ao_columns
            || geom.fingerprint_text != self.projector_fingerprint_text
        {
            return Err(ScfError::Numerical(
                "frozen_hubbard: site ordering / AO projector fingerprint mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Assert that `v_frozen` has not changed from its sealed SHA-256 digest.
    pub fn verify_v_immutable(&self) -> Result<(), ScfError> {
        let current = occupations_digest(&self.v_frozen)?;
        if current != self.v_frozen_sha256 {
            return Err(ScfError::Numerical(
                "frozen_hubbard: v_frozen SHA-256 mismatch (V_U was mutated)".into(),
            ));
        }
        Ok(())
    }

    pub fn model(&self) -> &HubbardModel {
        &self.model
    }
    pub fn sites(&self) -> &[Site] {
        &self.sites
    }
    pub fn records(&self) -> &[SiteRecord] {
        &self.records
    }
    pub fn ao_labels(&self) -> &[String] {
        &self.ao_labels
    }
    pub fn active(&self) -> bool {
        self.active
    }
    pub fn spins(&self) -> usize {
        self.spins
    }
    pub fn occupation_source(&self) -> FrozenOccupationSource {
        self.occupation_source
    }
    /// The occupation matrix (`n_in` or `n_out`) that generated `v_frozen`.
    pub fn n_frozen(&self) -> &Occupations {
        match self.occupation_source {
            FrozenOccupationSource::ScfInput => &self.n_in,
            FrozenOccupationSource::ScfOutput => &self.n_out,
        }
    }
    pub fn n_in(&self) -> &Occupations {
        &self.n_in
    }
    pub fn n_out(&self) -> &Occupations {
        &self.n_out
    }
    pub fn v_frozen(&self) -> &Occupations {
        &self.v_frozen
    }
    pub fn occupation_residual(&self) -> f64 {
        self.occupation_residual
    }
    pub fn tau_n(&self) -> f64 {
        self.tau_n
    }
    pub fn is_mixed_basis(&self) -> bool {
        self.is_mixed_basis
    }
    pub fn grid_dims(&self) -> [usize; 3] {
        self.grid_dims
    }
    pub fn density_sha256(&self) -> &str {
        &self.density_sha256
    }
    pub fn v_frozen_sha256(&self) -> &str {
        &self.v_frozen_sha256
    }
    pub fn n_in_sha256(&self) -> &str {
        &self.n_in_sha256
    }
    pub fn cell_atoms_sha256(&self) -> &str {
        &self.cell_atoms_sha256
    }
    pub fn provenance_sha256(&self) -> &str {
        &self.provenance_sha256
    }
    pub fn projector_fingerprint_text(&self) -> &str {
        &self.projector_fingerprint_text
    }
    /// Canonical `hubbard` fingerprint value to bind into `NscfStore` manifests.
    pub fn nscf_store_hubbard_key(&self) -> String {
        format!("frozen_vu_v1:{}", self.provenance_sha256)
    }

    /// Test-only helper for B5 negative tampering verification (corrupts provenance SHA).
    #[doc(hidden)]
    pub fn tamper_provenance_sha_for_test(&mut self) {
        self.provenance_sha256 = sha256_hex(b"tampered-provenance");
    }

    /// Test-only helper for B5 negative tampering verification (corrupts `v_frozen` matrix).
    #[doc(hidden)]
    pub fn tamper_v_frozen_for_test(&mut self) {
        if let Some(slot) = self.v_frozen.as_mut_slice().first_mut() {
            slot.re += 1e-3;
        }
    }
}

/// Output of a staged frozen-`V_U` active-Hubbard NSCF / bands / DOS solve.
#[derive(Debug)]
pub struct FrozenHubbardNscfResult {
    pub nscf: NscfResult,
    pub provenance_sha256: String,
    pub v_frozen_sha256: String,
    /// Smallest AO overlap eigenvalue at each NSCF k-point (`1.0` for `Atomic`).
    pub min_overlap_eigenvalue: Vec<f64>,
    /// Maximum `OrthoAtomic` orthonormality defect across NSCF k-points.
    pub orthonormality_defect: f64,
    /// Per-k global Hubbard projections `p[k](j, b) = <P_j(k') | psi_{b, k'}>`,
    /// shape `n_hub x nbands`, evaluated from the freshly rebuilt k'-point projectors.
    pub hubbard_projections: Vec<ComplexMatrix>,
    sites: Vec<Site>,
}

impl FrozenHubbardNscfResult {
    pub(crate) fn new(
        nscf: NscfResult,
        frozen: &FrozenHubbard,
        min_overlap_eigenvalue: Vec<f64>,
        orthonormality_defect: f64,
        hubbard_projections: Vec<ComplexMatrix>,
    ) -> Self {
        Self {
            nscf,
            provenance_sha256: frozen.provenance_sha256().to_owned(),
            v_frozen_sha256: frozen.v_frozen_sha256().to_owned(),
            min_overlap_eigenvalue,
            orthonormality_defect,
            hubbard_projections,
            sites: frozen.sites().to_vec(),
        }
    }

    /// Reconstruct the per-spin on-site Hubbard occupation matrices `n_out` from
    /// the NSCF eigenstates and supplied per-k unpolarized band occupations
    /// (capacity 2.0 per band, matching SCF `occupations_per_k`).
    pub fn reconstruct_occupations(
        &self,
        occupations_per_k: &[Vec<f64>],
    ) -> Result<Occupations, ScfError> {
        let (occ, _) = self.reconstruct_occupations_with_defect(occupations_per_k)?;
        Ok(occ)
    }

    /// Like [`Self::reconstruct_occupations`], also returning the raw pre-hermitization
    /// Hermiticity defect `max |n - n^dag|` for explicit diagnostics.
    pub fn reconstruct_occupations_with_defect(
        &self,
        occupations_per_k: &[Vec<f64>],
    ) -> Result<(Occupations, f64), ScfError> {
        if occupations_per_k.len() != self.nscf.points.len()
            || self.hubbard_projections.len() != self.nscf.points.len()
        {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: occupations_per_k length does not match NSCF k points",
            ));
        }
        let mut n_out = Occupations::for_sites(1, &self.sites).map_err(hub_err)?;
        for (ik, (point, occ_k)) in self.nscf.points.iter().zip(occupations_per_k).enumerate() {
            let p = &self.hubbard_projections[ik];
            if occ_k.len() > p.cols() {
                return Err(ScfError::InvalidInput(
                    "frozen_hubbard: occupation count exceeds solved NSCF bands",
                ));
            }
            for (b, &occ_b) in occ_k.iter().enumerate() {
                if occ_b == 0.0 {
                    continue;
                }
                // Unpolarized Occupations stores per-spin n^s (multiplicity = 2).
                n_out.add_band(0, p.column(b), point.weight * occ_b * 0.5);
            }
        }
        let defect = n_out.hermitize();
        Ok((n_out, defect))
    }

    /// Spin-unpolarized Gaussian total DOS (states / Ha / cell) and cumulative
    /// integrated states on `energy_ha`, using degeneracy 2 per band.
    pub fn total_dos_ha(
        &self,
        energy_ha: &[f64],
        sigma_ha: f64,
    ) -> Result<Vec<[f64; 3]>, ScfError> {
        if !sigma_ha.is_finite() || sigma_ha <= 0.0 {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: DOS sigma_ha must be finite and positive",
            ));
        }
        let spectra: Vec<Vec<f64>> = self.nscf.channels[0]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        let weights: Vec<f64> = self.nscf.points.iter().map(|p| p.weight).collect();
        gaussian_dos_unpolarized(&spectra, &weights, energy_ha, sigma_ha)
    }

    /// Spin-unpolarized Gaussian PDOS (states / Ha / cell) per Hubbard site on
    /// `energy_ha`, weighted by `2 * w_k * sum_{m} |<P_{I,m}(k') | psi_{b,k'}>|^2`.
    pub fn hubbard_pdos_ha(
        &self,
        energy_ha: &[f64],
        sigma_ha: f64,
    ) -> Result<Vec<Vec<f64>>, ScfError> {
        if !sigma_ha.is_finite() || sigma_ha <= 0.0 {
            return Err(ScfError::InvalidInput(
                "frozen_hubbard: PDOS sigma_ha must be finite and positive",
            ));
        }
        let inv_sigma = 1.0 / sigma_ha;
        let norm = 1.0 / ((2.0 * std::f64::consts::PI).sqrt() * sigma_ha);
        let mut offsets = Vec::with_capacity(self.sites.len());
        let mut at = 0usize;
        for site in &self.sites {
            offsets.push(at);
            at += site.dim();
        }
        let mut pdos = vec![vec![0.0_f64; energy_ha.len()]; self.sites.len()];
        for (ik, (point, bands_k)) in self
            .nscf
            .points
            .iter()
            .zip(&self.nscf.channels[0])
            .enumerate()
        {
            let proj = &self.hubbard_projections[ik];
            let nb = bands_k.eigenvalues.len();
            for b in 0..nb {
                let eps = bands_k.eigenvalues[b];
                let p_col = proj.column(b);
                for (site_idx, (site, &off)) in self.sites.iter().zip(&offsets).enumerate() {
                    let weight_site: f64 = p_col[off..off + site.dim()]
                        .iter()
                        .map(|z| z.norm_sqr())
                        .sum();
                    if weight_site == 0.0 {
                        continue;
                    }
                    let prefactor = 2.0 * point.weight * weight_site * norm;
                    let dst = &mut pdos[site_idx];
                    for (ei, &e) in energy_ha.iter().enumerate() {
                        let x = (e - eps) * inv_sigma;
                        dst[ei] += prefactor * (-0.5 * x * x).exp();
                    }
                }
            }
        }
        Ok(pdos)
    }
}

/// Pure Gaussian total DOS and exact analytical erf-integrated states (unpolarized,
/// degeneracy 2 per band), mirroring `oracle::nscf::gaussian_dos` without requiring
/// the `strict-oracle` feature.
fn gaussian_dos_unpolarized(
    spectra: &[Vec<f64>],
    weights: &[f64],
    energy: &[f64],
    sigma: f64,
) -> Result<Vec<[f64; 3]>, ScfError> {
    if spectra.len() != weights.len() || spectra.is_empty() || energy.is_empty() {
        return Err(ScfError::InvalidInput("invalid DOS input dimensions"));
    }
    let inv_sigma = 1.0 / sigma;
    let inv_sqrt2_sigma = 1.0 / (std::f64::consts::SQRT_2 * sigma);
    let norm = 1.0 / ((2.0 * std::f64::consts::PI).sqrt() * sigma);
    let mut rows = Vec::with_capacity(energy.len());
    for &e in energy {
        let mut dos = 0.0_f64;
        let mut idos = 0.0_f64;
        for (bands_k, &w_k) in spectra.iter().zip(weights) {
            for &eps in bands_k {
                let x = (e - eps) * inv_sigma;
                dos += 2.0 * w_k * norm * (-0.5 * x * x).exp();
                idos += 2.0 * w_k * 0.5 * (1.0 + erf_approx((e - eps) * inv_sqrt2_sigma));
            }
        }
        rows.push([e, dos, idos]);
    }
    Ok(rows)
}

/// Abramowitz & Stegun 7.1.26 error function (max error < 1.5e-7).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Certified Stage 1B (D1(a)) fixed-occupation unpolarized insulator active-Hubbard SCF delivery.
#[derive(Debug)]
pub struct FixedInsulatorHubbardRun {
    pub converged: bool,
    pub is_mixed_basis: bool,
    pub density: Vec<Array3<f64>>,
    pub points: Vec<KPoint>,
    pub eigenvalues_per_k: Vec<Vec<f64>>,
    pub occupations_per_k: Vec<Vec<f64>>,
    pub occupied_bands: usize,
    pub electrons: f64,
    pub vbm_ha: f64,
    pub cbm_ha: f64,
    pub gap_ha: f64,
    pub direct_gap_ha: f64,
    pub energy: EnergyAudit,
    pub hubbard: HubbardDelivery,
}

impl FixedInsulatorHubbardRun {
    /// Seal this certified fixed-occupation insulator SCF into an immutable
    /// [`FrozenHubbard`] handoff for staged frozen-`V_U` bands/DOS/NSCF.
    pub fn freeze(&self, input: &StartInput<'_>, tau_n: f64) -> Result<FrozenHubbard, ScfError> {
        FrozenHubbard::from_fixed_insulator_run(input, self, tau_n)
    }
}

/// Stage 1B (D1(a)): Staged unpolarized fixed-occupation insulator active-Hubbard SCF
/// for both pure-PW and PW+AO.
///
/// Explicitly certifies:
/// - even integer valence electrons (`n_occ = N_el / 2 >= 1`),
/// - at least one empty band (`nbands > n_occ`),
/// - exact integer occupations (`2.0` for `b < n_occ`, `0.0` for `b >= n_occ` at every k),
/// - positive insulating gap `cbm - vbm > min_gap_ha` AND positive direct gap at every k.
///
/// Rejects metallic, zero-gap, inverted-gap, odd-electron, fractional-occupation, or
/// unconverged states. Public non-staged SCF drivers remain unchanged and fail-closed.
pub fn solve_fixed_insulator_hubbard_staged<K: Collective>(
    input: StartInput<'_>,
    profile: Profile,
    points: &[KPoint],
    min_gap_ha: f64,
    comm: &K,
) -> Result<FixedInsulatorHubbardRun, ScfError> {
    if !min_gap_ha.is_finite() || min_gap_ha <= 0.0 {
        return Err(ScfError::InvalidInput(
            "fixed_insulator_hubbard: min_gap_ha must be finite and positive",
        ));
    }
    let Some(hub) = input.options.hubbard.as_deref() else {
        return Err(ScfError::InvalidInput(
            "fixed_insulator_hubbard: [hubbard] model is required",
        ));
    };
    hub.validate(input.potentials)?;
    if input.options.starting_magnetization.is_some() {
        return Err(ScfError::InvalidInput(
            "fixed_insulator_hubbard: starting_magnetization is unsupported for unpolarized insulator SCF",
        ));
    }
    if crate::refscf::uspp::active(input.potentials)? {
        return Err(ScfError::InvalidInput(
            "fixed_insulator_hubbard: supports norm-conserving pseudopotentials only",
        ));
    }
    dft_geometry::kpoints::validate(points).map_err(super::numerical)?;

    let electrons: f64 = input
        .atoms
        .iter()
        .map(|a| {
            input
                .potentials
                .iter()
                .find(|p| p.label == a.species)
                .map(|p| p.potential.z_valence())
                .ok_or(ScfError::InvalidInput(
                    "fixed_insulator_hubbard: unknown atom species",
                ))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    let n_int = electrons.round();
    if !electrons.is_finite()
        || n_int < 2.0
        || (electrons - n_int).abs() > 1e-10
        || !(n_int as usize).is_multiple_of(2)
    {
        return Err(ScfError::InvalidInput(
            "fixed_insulator_hubbard: requires an even positive integer electron count (fractional/odd/metallic states rejected)",
        ));
    }
    let n_occ = (n_int as usize) / 2;
    let nbands = input
        .options
        .bands
        .unwrap_or(n_occ + input.options.extra_bands);
    if nbands <= n_occ {
        return Err(ScfError::InvalidInput(
            "fixed_insulator_hubbard: requires at least one empty band (nbands > occupied_bands) to certify an insulating gap",
        ));
    }

    let raw = if input.options.mixed_basis.is_some() {
        crate::mixed_basis::run_fixed_unpolarized_insulator_hubbard_staged(
            input, profile, points, comm,
        )?
    } else {
        let parity = electronic::StagedFixedInsulatorParity {
            ultratight_density_parity: input.options.verification
                == crate::Verification::FixedPoint
                && input
                    .options
                    .standard
                    .is_some_and(|s| s.threshold_ha <= 1e-10),
        };
        let el_run = electronic::run_fixed_unpolarized_insulator_staged(
            input, profile, points, n_occ, parity, comm,
        )?;
        let hubbard = el_run.hubbard.ok_or(ScfError::Numerical(
            "fixed_insulator_hubbard: pure-PW run did not produce HubbardDelivery".into(),
        ))?;
        let eigenvalues_per_k: Vec<Vec<f64>> = el_run.blocks[0]
            .iter()
            .map(|b| b.eigenvalues_ha.clone())
            .collect();
        let occupations_per_k: Vec<Vec<f64>> = el_run.blocks[0]
            .iter()
            .map(|b| b.occupations.clone())
            .collect();
        FixedInsulatorHubbardRun {
            converged: el_run.converged,
            is_mixed_basis: false,
            density: el_run.density,
            points: points.to_vec(),
            eigenvalues_per_k,
            occupations_per_k,
            occupied_bands: n_occ,
            electrons,
            vbm_ha: 0.0,
            cbm_ha: 0.0,
            gap_ha: 0.0,
            direct_gap_ha: 0.0,
            energy: el_run.energy,
            hubbard,
        }
    };

    certify_fixed_insulator(raw, n_occ, min_gap_ha)
}

fn certify_fixed_insulator(
    mut run: FixedInsulatorHubbardRun,
    n_occ: usize,
    min_gap_ha: f64,
) -> Result<FixedInsulatorHubbardRun, ScfError> {
    if !run.converged {
        return Err(ScfError::Numerical(
            "fixed_insulator_hubbard: SCF did not converge".into(),
        ));
    }
    if run.eigenvalues_per_k.is_empty()
        || run.eigenvalues_per_k.len() != run.occupations_per_k.len()
    {
        return Err(ScfError::Numerical(
            "fixed_insulator_hubbard: missing k-point eigenvalues/occupations".into(),
        ));
    }
    let mut vbm = f64::NEG_INFINITY;
    let mut cbm = f64::INFINITY;
    let mut direct_gap = f64::INFINITY;
    for (ik, (evals, occs)) in run
        .eigenvalues_per_k
        .iter()
        .zip(&run.occupations_per_k)
        .enumerate()
    {
        if evals.len() <= n_occ || occs.len() != evals.len() {
            return Err(ScfError::Numerical(format!(
                "fixed_insulator_hubbard: k index {ik} lacks empty bands for gap certification"
            )));
        }
        for (b, &f) in occs.iter().enumerate() {
            let target = if b < n_occ { 2.0 } else { 0.0 };
            if !f.is_finite() || (f - target).abs() > 1e-12 {
                return Err(ScfError::Numerical(format!(
                    "fixed_insulator_hubbard: non-integer/fractional occupation {f} at k={ik}, band={b} (expected {target})"
                )));
            }
        }
        let e_v = evals[n_occ - 1];
        let e_c = evals[n_occ];
        if !e_v.is_finite() || !e_c.is_finite() {
            return Err(ScfError::NonFinite);
        }
        vbm = vbm.max(e_v);
        cbm = cbm.min(e_c);
        direct_gap = direct_gap.min(e_c - e_v);
    }
    let gap = cbm - vbm;
    if !gap.is_finite() || gap <= min_gap_ha || !direct_gap.is_finite() || direct_gap <= min_gap_ha
    {
        return Err(ScfError::NonInsulating {
            gap_hartree: gap.min(direct_gap),
            required_hartree: min_gap_ha,
        });
    }
    run.vbm_ha = vbm;
    run.cbm_ha = cbm;
    run.gap_ha = gap;
    run.direct_gap_ha = direct_gap;
    Ok(run)
}

/// Unified staged frozen-`V_U` active-Hubbard NSCF / bands / DOS solver for both
/// pure-PW (`refscf::nscf`) and PW+AO (`mixed_basis_nscf`).
///
/// Validates `frozen` against `input` and `density` before solving, rebuilds
/// `Atomic` or full-AO Loewdin `OrthoAtomic` projectors fresh at every NSCF
/// k-point `k'` (never reusing SCF k caches), holds `V_U` strictly frozen,
/// certifies every returned band residual, and re-verifies `V_U` immutability.
pub fn nscf_bands_frozen_hubbard_staged<K: Collective, S: BandStore<K>>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    band_options: BandOptions,
    frozen: &FrozenHubbard,
    comm: &K,
    store: &mut S,
) -> Result<FrozenHubbardNscfResult, ScfError> {
    frozen.validate_against(&input, density)?;
    let result = if input.options.mixed_basis.is_some() {
        crate::mixed_basis_nscf::nscf_bands_frozen_hubbard_staged(
            input,
            density,
            points,
            band_options,
            frozen,
            comm,
            store,
        )?
    } else {
        super::nscf::nscf_bands_frozen_hubbard_pw_staged(
            input,
            density,
            points,
            band_options,
            frozen,
            comm,
            store,
        )?
    };
    frozen.verify_v_immutable()?;
    Ok(result)
}

/// Convenience wrapper for [`nscf_bands_frozen_hubbard_staged`] using `NoStore`
/// and Davidson (or custom `BandSolver`).
#[allow(clippy::too_many_arguments)]
pub fn nscf_frozen_hubbard_staged_with<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    bands: usize,
    eigen_tolerance: f64,
    solver: BandSolver,
    frozen: &FrozenHubbard,
    comm: &K,
) -> Result<FrozenHubbardNscfResult, ScfError> {
    nscf_bands_frozen_hubbard_staged(
        input,
        density,
        points,
        BandOptions::new(bands, eigen_tolerance, solver),
        frozen,
        comm,
        &mut NoStore,
    )
}

/// Transparent energy & Harris-Foulkes consistency ledger for a staged fixed-density
/// final-operator polish.
///
/// All fields are private and exposed via read-only accessors only. The SCF variational
/// total energy `scf_energy()` is **preserved verbatim** and is NEVER overwritten by a
/// single fixed-potential diagonalization. The band-sum and Hubbard deltas below are
/// reported purely as explicit diagnostics of the potential shift between
/// `H[rho_in, V_U(n_in)]` (which generated raw SCF eigenvalues) and the frozen post-SCF
/// operator `H[rho_out, V_U(n_out)]`.
#[derive(Clone, Debug)]
pub struct PolishEnergyDiagnostics {
    scf_energy: EnergyAudit,
    scf_band_sum_ha: f64,
    polish_band_sum_ha: f64,
    band_sum_shift_ha: f64,
    scf_hubbard_energy_ha: f64,
    polish_hubbard_energy_ha: f64,
    frozen_hubbard_band_term_ha: f64,
    polish_hubbard_band_term_ha: f64,
    polish_hubbard_remainder_ha: f64,
    consistency_note: &'static str,
}

impl PolishEnergyDiagnostics {
    /// Original SCF energy audit (verbatim, unmodified).
    pub fn scf_energy(&self) -> &EnergyAudit {
        &self.scf_energy
    }
    /// Weighted occupied band sum from raw SCF eigenvalues (`sum_{k,b} w_k f_{bk} eps_scf`).
    pub fn scf_band_sum_ha(&self) -> f64 {
        self.scf_band_sum_ha
    }
    /// Weighted occupied band sum from polished eigenvalues of `H[rho_out, V_U(n_out)]`.
    pub fn polish_band_sum_ha(&self) -> f64 {
        self.polish_band_sum_ha
    }
    /// `polish_band_sum_ha - scf_band_sum_ha` (first-order potential shift diagnostic).
    pub fn band_sum_shift_ha(&self) -> f64 {
        self.band_sum_shift_ha
    }
    /// Dudarev Hubbard energy `E_U[n_out]` from SCF output occupations.
    pub fn scf_hubbard_energy_ha(&self) -> f64 {
        self.scf_hubbard_energy_ha
    }
    /// Dudarev Hubbard energy `E_U[n_polish]` from polished eigenstates.
    pub fn polish_hubbard_energy_ha(&self) -> f64 {
        self.polish_hubbard_energy_ha
    }
    /// Hubbard band term `mult * Re Tr[V_U(n_out) n_out]` at frozen `n_out`.
    pub fn frozen_hubbard_band_term_ha(&self) -> f64 {
        self.frozen_hubbard_band_term_ha
    }
    /// Hubbard band term `mult * Re Tr[V_U(n_out) n_polish]` from polished eigenstates.
    pub fn polish_hubbard_band_term_ha(&self) -> f64 {
        self.polish_hubbard_band_term_ha
    }
    /// Exact second-order Hubbard remainder `R_U(n_out, n_polish) = -sum_I mult (U_eff/2) ||n_polish - n_out||_F^2`.
    pub fn polish_hubbard_remainder_ha(&self) -> f64 {
        self.polish_hubbard_remainder_ha
    }
    /// Explicit provenance note clarifying that `scf_energy` is untouched.
    pub fn consistency_note(&self) -> &'static str {
        self.consistency_note
    }
}

/// Output of an explicit, opt-in staged fixed-density final-operator polish on top of
/// a certified Stage 1B fixed-occupation insulator active-Hubbard SCF run.
///
/// Non-reuse safety encapsulation:
/// - All fields are private and exposed via read-only `&` getters only (no `&mut` access,
///   no `into_scf(self)`, no stored eigenvectors/orbitals, and no `From`/`Into` conversion
///   into `ScfResult`, `electronic::Run`, `ElectronicState`, `ForceState`, `StressState`,
///   `IonicSeed`, or checkpoint formats).
/// - Prevents callers from accidentally calling `scf.freeze()` (which would produce an
///   inconsistent `ScfInput` handoff instead of `self.frozen()`), mutating `scf.energy`,
///   or feeding `n_polish` back into a pseudo-SCF pass with stale `rho_out`.
///
/// Physical meaning:
/// - **What this guarantees**: exact eigenpairs `(polished_eigenvalues_per_k, n_polish)`
///   of the frozen post-SCF operator `H[rho_out, V_U(n_out)]` on the SCF k-mesh, so
///   subsequent frozen-`V_U` NSCF on the exact SCF k-mesh reproduces `polished_eigenvalues_per_k`
///   to eigensolver tolerance (`<= 1e-10 Ha`) and reproduces `n_polish` to `<= 1e-10`.
/// - **What this does NOT guarantee**: it is a single fixed-potential diagonalization,
///   NOT an extra self-consistent SCF loop. It does NOT update `rho_out`, does NOT update
///   `V_U(n_out)`, does NOT overwrite `scf.energy`, and does NOT hide or shrink the true
///   SCF self-consistency residual: both `scf_occupation_residual = ||n_out - n_in||_F`
///   and `polish_occupation_residual = ||n_polish - n_out||_F` are reported honestly.
#[derive(Debug)]
pub struct PolishedFixedInsulatorHubbardRun {
    scf: FixedInsulatorHubbardRun,
    frozen: FrozenHubbard,
    polished_eigenvalues_per_k: Vec<Vec<f64>>,
    polished_max_residual_ha: f64,
    n_polish: Occupations,
    n_polish_hermiticity_defect: f64,
    max_eig_shift_from_scf_ha: f64,
    max_occ_eig_shift_from_scf_ha: f64,
    scf_occupation_residual: f64,
    polish_occupation_residual: f64,
    trace_n_out: Vec<f64>,
    trace_n_polish: Vec<f64>,
    max_trace_shift: f64,
    polished_vbm_ha: f64,
    polished_cbm_ha: f64,
    polished_gap_ha: f64,
    polished_direct_gap_ha: f64,
    energy_diagnostics: PolishEnergyDiagnostics,
    solver: BandSolver,
    polish_tolerance_ha: f64,
}

impl PolishedFixedInsulatorHubbardRun {
    /// Immutable frozen-`V_U` handoff sealed at `(rho_out, V_U(n_out))` (`ScfOutput`).
    pub fn frozen(&self) -> &FrozenHubbard {
        &self.frozen
    }
    /// Delivered SCF output density `rho_out` (verbatim, unmodified by polish).
    pub fn density(&self) -> &[Array3<f64>] {
        &self.scf.density
    }
    /// SCF k-points used for the run and fixed-density polish.
    pub fn points(&self) -> &[KPoint] {
        &self.scf.points
    }
    /// Verbatim fixed integer SCF occupations per k (`2.0` occupied, `0.0` empty).
    pub fn occupations_per_k(&self) -> &[Vec<f64>] {
        &self.scf.occupations_per_k
    }
    /// Number of doubly occupied bands (`N_el / 2`).
    pub fn occupied_bands(&self) -> usize {
        self.scf.occupied_bands
    }
    /// Total valence electron count.
    pub fn electrons(&self) -> f64 {
        self.scf.electrons
    }
    /// Whether this run used the PW+AO mixed-basis driver.
    pub fn is_mixed_basis(&self) -> bool {
        self.scf.is_mixed_basis
    }
    /// Verbatim SCF energy audit (unmodified by polish).
    pub fn scf_energy(&self) -> &EnergyAudit {
        &self.scf.energy
    }
    /// Verbatim raw SCF eigenvalues (from `H[rho_in, V_U(n_in)]`), kept distinct from polished eigenvalues.
    pub fn scf_eigenvalues_per_k(&self) -> &[Vec<f64>] {
        &self.scf.eigenvalues_per_k
    }
    /// Verbatim raw SCF Hubbard delivery record (`n_in`, `n_out`, ledger), kept distinct from `n_polish()`.
    pub fn scf_hubbard(&self) -> &HubbardDelivery {
        &self.scf.hubbard
    }
    /// Raw SCF insulating gap (Ha) prior to fixed-density polish.
    pub fn scf_gap_ha(&self) -> f64 {
        self.scf.gap_ha
    }
    /// Polished eigenvalues on the SCF k-mesh (exact eigenpairs of `H[rho_out, V_U(n_out)]`).
    pub fn polished_eigenvalues_per_k(&self) -> &[Vec<f64>] {
        &self.polished_eigenvalues_per_k
    }
    /// Maximum fresh residual `||H_fr psi - eps psi||_2` across all SCF k-points and bands.
    pub fn polished_max_residual_ha(&self) -> f64 {
        self.polished_max_residual_ha
    }
    /// On-site occupation matrices reconstructed from polished eigenvectors of `H[rho_out, V_U(n_out)]`.
    pub fn n_polish(&self) -> &Occupations {
        &self.n_polish
    }
    /// Raw pre-hermitization Hermiticity defect of `n_polish`.
    pub fn n_polish_hermiticity_defect(&self) -> f64 {
        self.n_polish_hermiticity_defect
    }
    /// `max_{k, b} |eps_polish - eps_scf_raw|` over all SCF bands (honest potential-shift diagnostic).
    pub fn max_eig_shift_from_scf_ha(&self) -> f64 {
        self.max_eig_shift_from_scf_ha
    }
    /// `max_{k, b < n_occ} |eps_polish - eps_scf_raw|` over occupied bands.
    pub fn max_occ_eig_shift_from_scf_ha(&self) -> f64 {
        self.max_occ_eig_shift_from_scf_ha
    }
    /// Honest SCF occupation residual `max ||n_out - n_in||_F` from the underlying SCF run.
    pub fn scf_occupation_residual(&self) -> f64 {
        self.scf_occupation_residual
    }
    /// Honest one-step fixed-point occupation residual `max ||n_polish - n_out||_F` at `(rho_out, V_U(n_out))`.
    pub fn polish_occupation_residual(&self) -> f64 {
        self.polish_occupation_residual
    }
    /// Per-site per-spin trace `Tr(n_out)` of SCF output occupations.
    pub fn trace_n_out(&self) -> &[f64] {
        &self.trace_n_out
    }
    /// Per-site per-spin trace `Tr(n_polish)` of polished occupations.
    pub fn trace_n_polish(&self) -> &[f64] {
        &self.trace_n_polish
    }
    /// Maximum per-site trace shift `max |Tr(n_polish) - Tr(n_out)|`.
    pub fn max_trace_shift(&self) -> f64 {
        self.max_trace_shift
    }
    /// Certified VBM (Ha) on the polished SCF k-mesh spectrum.
    pub fn polished_vbm_ha(&self) -> f64 {
        self.polished_vbm_ha
    }
    /// Certified CBM (Ha) on the polished SCF k-mesh spectrum.
    pub fn polished_cbm_ha(&self) -> f64 {
        self.polished_cbm_ha
    }
    /// Certified indirect insulating gap `polished_cbm_ha - polished_vbm_ha` (Ha).
    pub fn polished_gap_ha(&self) -> f64 {
        self.polished_gap_ha
    }
    /// Certified minimum direct gap across SCF k-points on the polished spectrum (Ha).
    pub fn polished_direct_gap_ha(&self) -> f64 {
        self.polished_direct_gap_ha
    }
    /// Transparent energy & Harris-Foulkes diagnostics (leaving `scf_energy()` verbatim).
    pub fn energy_diagnostics(&self) -> &PolishEnergyDiagnostics {
        &self.energy_diagnostics
    }
    /// Eigensolver used for the fixed-density final-operator polish.
    pub fn solver(&self) -> BandSolver {
        self.solver
    }
    /// Fresh residual certificate tolerance used for the polish (Ha).
    pub fn polish_tolerance_ha(&self) -> f64 {
        self.polish_tolerance_ha
    }
}

/// Explicit, opt-in staged fixed-density final-operator polish for Stage 1B
/// fixed-occupation insulator active-Hubbard SCF (both pure-PW and PW+AO).
///
/// Seals `FrozenHubbard` at `(rho_out, V_U(n_out))`, performs ONE fixed-potential
/// diagonalization of `H[rho_out, V_U(n_out)]` on the exact SCF k-mesh, re-certifies
/// the insulating gap (failing closed with `ScfError::NonInsulating` if polish closes
/// or narrows the gap below `min_gap_ha`), reconstructs `n_polish` honestly, and leaves
/// `scf.energy` and `scf.density` completely unmodified.
#[allow(clippy::too_many_arguments)]
pub fn polish_fixed_insulator_hubbard_staged<K: Collective>(
    input: StartInput<'_>,
    scf: FixedInsulatorHubbardRun,
    tau_n: f64,
    min_gap_ha: f64,
    polish_tolerance_ha: f64,
    solver: BandSolver,
    comm: &K,
) -> Result<PolishedFixedInsulatorHubbardRun, ScfError> {
    if !scf.converged {
        return Err(ScfError::InvalidInput(
            "polish_fixed_insulator_hubbard: refusing to polish an unconverged SCF run",
        ));
    }
    if !min_gap_ha.is_finite() || min_gap_ha <= 0.0 {
        return Err(ScfError::InvalidInput(
            "polish_fixed_insulator_hubbard: min_gap_ha must be finite and positive",
        ));
    }
    if !polish_tolerance_ha.is_finite() || polish_tolerance_ha <= 0.0 {
        return Err(ScfError::InvalidInput(
            "polish_fixed_insulator_hubbard: polish_tolerance_ha must be finite and positive",
        ));
    }
    if scf.eigenvalues_per_k.is_empty()
        || scf.eigenvalues_per_k.len() != scf.points.len()
        || scf.occupations_per_k.len() != scf.points.len()
    {
        return Err(ScfError::InvalidInput(
            "polish_fixed_insulator_hubbard: inconsistent SCF k-point spectrum metadata",
        ));
    }
    let scf_nbands = scf.eigenvalues_per_k[0].len();
    if scf_nbands <= scf.occupied_bands {
        return Err(ScfError::InvalidInput(
            "polish_fixed_insulator_hubbard: requires at least one empty band",
        ));
    }

    // Seal immutable frozen-V_U handoff at (rho_out, V_U(n_out)).
    let frozen = FrozenHubbard::from_fixed_insulator_output(&input, &scf, tau_n)?;

    // Pure-PW `refstart::start_kpoints_from_density` requires at least `occupied + 4` bands.
    let solve_bands = if scf.is_mixed_basis {
        scf_nbands
    } else {
        scf_nbands.max(scf.occupied_bands + 4)
    };

    // Single fixed-potential diagonalization of H[rho_out, V_U(n_out)] on the SCF k-mesh.
    let polished = nscf_frozen_hubbard_staged_with(
        input,
        &scf.density,
        &scf.points,
        solve_bands,
        polish_tolerance_ha,
        solver,
        &frozen,
        comm,
    )?;
    frozen.verify_v_immutable()?;

    let mut polished_eigenvalues_per_k = Vec::with_capacity(scf.points.len());
    let mut polished_max_residual_ha = 0.0_f64;
    let mut max_eig_shift_from_scf_ha = 0.0_f64;
    let mut max_occ_eig_shift_from_scf_ha = 0.0_f64;
    let mut polished_vbm_ha = f64::NEG_INFINITY;
    let mut polished_cbm_ha = f64::INFINITY;
    let mut polished_direct_gap_ha = f64::INFINITY;
    let mut scf_band_sum_ha = 0.0_f64;
    let mut polish_band_sum_ha = 0.0_f64;

    for (ik, (point, (scf_evals, scf_occs))) in scf
        .points
        .iter()
        .zip(scf.eigenvalues_per_k.iter().zip(&scf.occupations_per_k))
        .enumerate()
    {
        let blk = &polished.nscf.channels[0][ik];
        let pol_evals: Vec<f64> = blk.eigenvalues[..scf_nbands].to_vec();
        for &r in &blk.residuals[..scf_nbands] {
            polished_max_residual_ha = polished_max_residual_ha.max(r);
        }
        for (b, (&ep, &es)) in pol_evals.iter().zip(scf_evals).enumerate() {
            let diff = (ep - es).abs();
            max_eig_shift_from_scf_ha = max_eig_shift_from_scf_ha.max(diff);
            if b < scf.occupied_bands {
                max_occ_eig_shift_from_scf_ha = max_occ_eig_shift_from_scf_ha.max(diff);
            }
            let f_occ = scf_occs[b];
            if f_occ != 0.0 {
                scf_band_sum_ha += point.weight * f_occ * es;
                polish_band_sum_ha += point.weight * f_occ * ep;
            }
        }
        let e_v = pol_evals[scf.occupied_bands - 1];
        let e_c = pol_evals[scf.occupied_bands];
        if !e_v.is_finite() || !e_c.is_finite() {
            return Err(ScfError::NonFinite);
        }
        polished_vbm_ha = polished_vbm_ha.max(e_v);
        polished_cbm_ha = polished_cbm_ha.min(e_c);
        polished_direct_gap_ha = polished_direct_gap_ha.min(e_c - e_v);
        polished_eigenvalues_per_k.push(pol_evals);
    }

    let polished_gap_ha = polished_cbm_ha - polished_vbm_ha;
    if !polished_gap_ha.is_finite()
        || polished_gap_ha <= min_gap_ha
        || !polished_direct_gap_ha.is_finite()
        || polished_direct_gap_ha <= min_gap_ha
    {
        return Err(ScfError::NonInsulating {
            gap_hartree: polished_gap_ha.min(polished_direct_gap_ha),
            required_hartree: min_gap_ha,
        });
    }

    // Reconstruct n_polish honestly from polished eigenvectors with fixed integer occupations.
    let (n_polish, n_polish_hermiticity_defect) =
        polished.reconstruct_occupations_with_defect(&scf.occupations_per_k)?;
    let scf_occupation_residual =
        ref_hubbard::Hubbard::max_frobenius(&scf.hubbard.n_out, &scf.hubbard.n_in)?;
    let polish_occupation_residual =
        ref_hubbard::Hubbard::max_frobenius(&n_polish, &scf.hubbard.n_out)?;

    let trace_n_out = scf.hubbard.n_out.traces();
    let trace_n_polish = n_polish.traces();
    let max_trace_shift = trace_n_out
        .iter()
        .zip(&trace_n_polish)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let polish_e_u = phys_hubbard::energy(&n_polish, frozen.sites()).map_err(hub_err)?;
    let frozen_hubbard_band_term_ha =
        phys_hubbard::trace_product(frozen.v_frozen(), &scf.hubbard.n_out).map_err(hub_err)?;
    let polish_hubbard_band_term_ha =
        phys_hubbard::trace_product(frozen.v_frozen(), &n_polish).map_err(hub_err)?;
    let polish_hubbard_remainder_ha =
        phys_hubbard::remainder(&scf.hubbard.n_out, &n_polish, frozen.sites()).map_err(hub_err)?;

    let energy_diagnostics = PolishEnergyDiagnostics {
        scf_energy: scf.energy.clone(),
        scf_band_sum_ha,
        polish_band_sum_ha,
        band_sum_shift_ha: polish_band_sum_ha - scf_band_sum_ha,
        scf_hubbard_energy_ha: scf.hubbard.ledger.energy_ha,
        polish_hubbard_energy_ha: polish_e_u.total_ha,
        frozen_hubbard_band_term_ha,
        polish_hubbard_band_term_ha,
        polish_hubbard_remainder_ha,
        consistency_note: "scf_energy is preserved verbatim; fixed-density polish diagonalizes H[rho_out, V_U(n_out)] once without modifying rho_out, V_U(n_out), or variational E_tot",
    };

    Ok(PolishedFixedInsulatorHubbardRun {
        scf,
        frozen,
        polished_eigenvalues_per_k,
        polished_max_residual_ha,
        n_polish,
        n_polish_hermiticity_defect,
        max_eig_shift_from_scf_ha,
        max_occ_eig_shift_from_scf_ha,
        scf_occupation_residual,
        polish_occupation_residual,
        trace_n_out,
        trace_n_polish,
        max_trace_shift,
        polished_vbm_ha,
        polished_cbm_ha,
        polished_gap_ha,
        polished_direct_gap_ha,
        energy_diagnostics,
        solver,
        polish_tolerance_ha,
    })
}
