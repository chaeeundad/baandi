//! DFT+U state shared by the reference maps (ADR 0066, design 6).
//!
//! One run-owned [`Hubbard`] holds the Hubbard columns of every k block (they
//! depend on the geometry only), the input occupation matrices `n_in`, the
//! potential `V(n_in)`, the symmetrizer and the mixer weights. The maps call
//! it at three points: before the solves ([`Hubbard::prepare`]: `V(n_in)` and
//! the operator couplings), inside the solves ([`WithHubbard`], `H + V_U`
//! applied as the unchanged distributed Hamiltonian followed by the Hubbard
//! term), and after the occupations ([`Hubbard::output`]: `n_out` from the
//! orbitals of the map, symmetrized, and the energy terms).
//!
//! Model choices that the owner may still change (ADR 0066 open questions,
//! provisionally answered with the design's recommendations): both projector
//! types are admitted ([`ProjectorKind`]); joint mixing is the default with
//! `lagged` as an A/B mode ([`HubbardMixing`]); site-resolved starting
//! magnetization lives in `ScfOptions::starting_magnetization`. Each is a
//! plain enum or option field, so changing a default or removing a variant
//! touches the parser and this module only.
//!
//! When the model is absent nothing here exists. When every `U_eff` is zero the
//! state is diagnostic only: no operator is attached, no mixer block is added
//! and no energy term changes (bit-identical runs); `n_out` is still formed
//! and reported.
use super::numerical;
use crate::{energy::EnergyAudit, model::ScfError, refstart::KStartState};
use dft_geometry::{Atom, Cell};
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::Complex64 as C;
use dft_physics::hubbard::{
    self as phys, AoChannel, HubbardOperator, Occupations, PlaneWaveProjectors, ProjectorKind,
    Site, Symmetrizer, SymmetryAction, projectors,
};
use std::sync::Arc;

pub use dft_physics::hubbard::ProjectorKind as HubbardProjector;

/// Occupation-matrix mixing mode (design 6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HubbardMixing {
    /// `n` joins the Broyden vector with metric weight `|U_eff|` (Ry).
    #[default]
    Joint,
    /// Joint mixing with no prior secants for the first three SCF iterations.
    JointDelayed,
    /// Density-only mixing, `n_in` = `n_out` of the previous map (A/B only).
    Lagged,
}
impl HubbardMixing {
    pub fn name(self) -> &'static str {
        match self {
            Self::Joint => "joint",
            Self::JointDelayed => "joint-delayed",
            Self::Lagged => "lagged",
        }
    }
}
/// One Hubbard shell of a species label (Hartree).
#[derive(Clone, Debug, PartialEq)]
pub struct HubbardShell {
    pub species: String,
    /// Index into the UPF `PP_PSWFC` channel list of the species.
    pub channel: usize,
    pub u_ha: f64,
    pub j_ha: f64,
}
impl HubbardShell {
    pub fn u_eff_ha(&self) -> f64 {
        self.u_ha - self.j_ha
    }
}
/// The Hubbard model of a run (`[hubbard]`, converted to Hartree by the host).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct HubbardModel {
    pub projector: ProjectorKind,
    pub mixing: HubbardMixing,
    pub shells: Vec<HubbardShell>,
}
impl HubbardModel {
    /// Some shell has a nonzero `U_eff` (an operator is attached).
    pub fn active(&self) -> bool {
        self.shells.iter().any(|s| s.u_eff_ha() != 0.)
    }
    /// Model checks independent of the geometry (named keys).
    pub fn validate(&self, potentials: &[crate::SpeciesPotential<'_>]) -> Result<(), ScfError> {
        let bad = |s: String| Err(ScfError::Numerical(s));
        for (i, s) in self.shells.iter().enumerate() {
            if !s.u_ha.is_finite() || !s.j_ha.is_finite() {
                return bad(format!("hubbard.site[{i}]: U and J must be finite"));
            }
            // Owner review 2026-11-30 (design 5.1): slice 1 admits U_eff >= 0
            // only; the formulas keep the sign, convergence quantities use |U|.
            if s.u_eff_ha() < 0. {
                return bad(format!(
                    "hubbard.site[{i}]: U_eff = U - J = {} Ha < 0 is rejected in DFTU-1 (design 5.1)",
                    s.u_eff_ha()
                ));
            }
            let Some(p) = potentials.iter().find(|p| p.label == s.species) else {
                return bad(format!(
                    "hubbard.site[{i}].species: unknown species label '{}'",
                    s.species
                ));
            };
            projectors::validate_hubbard_channel(
                p.potential,
                s.channel,
                &format!(
                    "hubbard.site[{i}] (species '{}', PP_CHI channel {})",
                    s.species,
                    s.channel + 1
                ),
            )
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
            if self.shells[..i]
                .iter()
                .any(|t| t.species == s.species && t.channel == s.channel)
            {
                return bad(format!(
                    "hubbard.site[{i}]: duplicate shell (species '{}', channel {})",
                    s.species,
                    s.channel + 1
                ));
            }
        }
        Ok(())
    }
}
fn hub(e: phys::HubbardError) -> ScfError {
    ScfError::Numerical(e.to_string())
}

/// Per-site descriptor of the delivered record.
#[derive(Clone, Debug, PartialEq)]
pub struct SiteRecord {
    pub atom: usize,
    pub species: String,
    pub channel_label: String,
    /// Index into the UPF `PP_PSWFC` channel list.
    pub channel: usize,
    pub l: usize,
    pub u_ha: f64,
    pub j_ha: f64,
}
/// Diagnostics of one map's output occupations.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct OutputDiagnostics {
    pub hermiticity_defect: f64,
    pub max_imag_before_tr: f64,
    pub symmetrization_defect: f64,
}
pub use crate::energy::HubbardEnergyLedger;
/// The Hubbard part of one map's output.
#[derive(Clone, Debug)]
pub struct HubbardOutput {
    pub n_in: Occupations,
    pub n_out: Occupations,
    pub ledger: HubbardEnergyLedger,
    pub diagnostics: OutputDiagnostics,
}

/// The DFT+U record of a delivered state (ADR 0066, design 9.1).
#[derive(Clone, Debug)]
pub struct HubbardDelivery {
    pub model: HubbardModel,
    pub sites: Vec<SiteRecord>,
    /// `U_eff` per site (Ha), same order as `sites`.
    pub u_eff_ha: Vec<f64>,
    /// Whether an operator was attached (some `U_eff != 0`).
    pub active: bool,
    /// AO channel labels (`species#atom:label`) and the AO function count
    /// `N_AO` (sum of `2l + 1`, the set of the Loewdin orthonormalization).
    pub ao_labels: Vec<String>,
    pub ao_columns: usize,
    /// Canonical fingerprint text (the host hashes it with the UPF SHA-256s).
    pub fingerprint_text: String,
    /// Occupations of the delivered map: its input and output matrices.
    pub n_in: Occupations,
    pub n_out: Occupations,
    pub ledger: HubbardEnergyLedger,
    pub diagnostics: OutputDiagnostics,
    pub min_overlap_eigenvalue: Vec<f64>,
    pub orthonormality_defect: f64,
    /// `max ||n_out - n_in||_F` of the delivered map.
    pub occupation_residual: f64,
    /// Post-convergence checks between the delivered map and its
    /// verification map (design 6.4), when verified.
    pub verification: Option<VerificationChecks>,
    /// `max ||n_out - n_in||_F` per SCF map (progress record).
    pub history: Vec<f64>,
}

/// Per-site occupation tolerance `tau_n` (design 6.4): 1e-5 for the strict
/// class (`eps_class <= 1e-10` Ha), 1e-4 otherwise; independent of U.
pub fn occupation_tolerance(eps_class_ha: f64) -> f64 {
    if eps_class_ha <= 1e-10 { 1e-5 } else { 1e-4 }
}
/// Share of the class budget reserved for the Hubbard energy error (`f_U`).
pub const HUBBARD_BUDGET_SHARE: f64 = 0.5;
/// The two separate post-convergence checks of design 6.4 (owner review
/// 2026-11-30), both reported.
#[derive(Clone, Debug, PartialEq)]
pub struct VerificationChecks {
    /// `||Delta n^{Is}||_F` per (spin, site), spin major.
    pub per_site: Vec<f64>,
    pub tau_n: f64,
    /// Every site and spin within `tau_n` (no averaging across sites).
    pub per_site_passed: bool,
    /// `sum_I sum_s mult (|U_eff,I| / 2) ||Delta n^{Is}||_F^2` (Ha).
    pub energy_budget_ha: f64,
    /// `f_U eps_class` (Ha).
    pub budget_limit_ha: f64,
    pub budget_passed: bool,
    /// `max_{I,s} ||Delta n^{Is}||_F / tau_n` (pass when <= 1).
    pub per_site_utilization: f64,
    /// `energy_budget_ha / budget_limit_ha` (pass when <= 1).
    pub budget_utilization: f64,
    /// The check with the larger utilization on these data, `per_site` or
    /// `budget` (ties: `per_site`). Computed from both utilizations, so an
    /// aggregate budget exceeded by many blocks that each pass `tau_n` is
    /// labelled `budget` (owner review of #59).
    pub binding: &'static str,
}
impl VerificationChecks {
    pub fn passed(&self) -> bool {
        self.per_site_passed && self.budget_passed
    }
}
/// Design 6.4 checks between two occupation sets (every term non-negative:
/// `|U_eff|` per site, so sites cannot cancel).
pub fn verification_checks(
    sites: &[Site],
    before: &Occupations,
    after: &Occupations,
    eps_class_ha: f64,
) -> Result<VerificationChecks, ScfError> {
    let d2 = after.frobenius_distance2(before).map_err(hub)?;
    let tau_n = occupation_tolerance(eps_class_ha);
    let mut energy_budget_ha = 0.;
    for s in 0..before.spins() {
        for (i, site) in sites.iter().enumerate() {
            energy_budget_ha +=
                before.multiplicity() * 0.5 * site.u_eff_ha.abs() * d2[s * sites.len() + i];
        }
    }
    let per_site: Vec<f64> = d2.iter().map(|v| v.sqrt()).collect();
    let budget_limit_ha = HUBBARD_BUDGET_SHARE * eps_class_ha;
    let per_site_utilization = per_site.iter().fold(0., |a: f64, v| a.max(*v)) / tau_n;
    let budget_utilization = energy_budget_ha / budget_limit_ha;
    Ok(VerificationChecks {
        per_site_passed: per_site.iter().all(|v| *v <= tau_n),
        per_site,
        tau_n,
        energy_budget_ha,
        budget_limit_ha,
        budget_passed: energy_budget_ha <= budget_limit_ha,
        per_site_utilization,
        budget_utilization,
        binding: if per_site_utilization >= budget_utilization {
            "per_site"
        } else {
            "budget"
        },
    })
}

/// Distributed Hamiltonian plus the Hubbard term of one k block and spin.
pub(super) struct WithHubbard<'a> {
    pub op: &'a mut dft_physics::distributed_complex::DistributedComplexHamiltonian,
    pub term: &'a mut KTerm,
}
type Dch = dft_physics::distributed_complex::DistributedComplexHamiltonian;
/// The operator a map's Davidson solves: the unchanged Hamiltonian, or the
/// Hamiltonian followed by the Hubbard term. The plain arm forwards every
/// call unchanged (bit-identical runs without an active model).
pub(super) enum MapOperator<'a> {
    Plain(&'a mut Dch),
    Hubbard(WithHubbard<'a>),
}
impl dft_solvers::ref_davidson_complex::DistributedComplexOperator for MapOperator<'_> {
    fn global_len(&self) -> usize {
        match self {
            Self::Plain(op) => op.global_len(),
            Self::Hubbard(w) => w.op.global_len(),
        }
    }
    fn local_rows(&self) -> &[usize] {
        match self {
            Self::Plain(op) => op.local_rows(),
            Self::Hubbard(w) => w.op.local_rows(),
        }
    }
    fn worker_pool(&self) -> Option<Arc<dft_numerics::pool::WorkerPool>> {
        match self {
            Self::Plain(op) => Some(op.worker_pool()),
            Self::Hubbard(w) => Some(w.op.worker_pool()),
        }
    }
    fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), dft_solvers::SolverError> {
        match self {
            Self::Plain(op) => op.apply_block(comm, x, out),
            Self::Hubbard(w) => w.apply_block(comm, x, out),
        }
    }
}
/// One k block's Hubbard operator and its reduction scratch.
pub(super) struct KTerm {
    op: HubbardOperator<PlaneWaveProjectors>,
    partial: Vec<f64>,
    reduced: Vec<f64>,
}
impl KTerm {
    pub(super) fn new(op: HubbardOperator<PlaneWaveProjectors>) -> Self {
        Self {
            op,
            partial: Vec::new(),
            reduced: Vec::new(),
        }
    }
    pub(super) fn set_coupling(&mut self, v: &Occupations, spin: usize) -> Result<(), ScfError> {
        self.op.set_coupling(v, spin).map_err(hub)
    }
    pub(super) fn ensure_capacity(&mut self, capacity: usize) -> Result<(), ScfError> {
        self.op.ensure_capacity(capacity).map_err(hub)
    }
    pub(super) fn project_global<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
    ) -> Result<ComplexMatrix, ScfError> {
        let mut p = ComplexMatrix::zeros(self.op.count(), x.cols()).map_err(numerical)?;
        if x.cols() > 0 && self.op.count() > 0 {
            self.op.project_fixed(x, &mut p).map_err(hub)?;
            Self::reduce(&mut self.partial, &mut self.reduced, comm, &mut p).map_err(hub)?;
        }
        Ok(p)
    }
    fn reduce<K: Collective>(
        partial: &mut Vec<f64>,
        reduced: &mut Vec<f64>,
        comm: &K,
        p: &mut ComplexMatrix,
    ) -> Result<(), phys::HubbardError> {
        let len = 2 * p.as_slice().len();
        if partial.len() < len {
            // Grows only with the band block (Davidson capacity), never per apply.
            partial.resize(len, 0.);
            reduced.resize(len, 0.);
        }
        for (pair, z) in partial[..len]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(p.as_slice())
        {
            pair[0] = z.re;
            pair[1] = z.im;
        }
        comm.tree_sum_f64(&partial[..len], &mut reduced[..len])
            .map_err(|e| phys::HubbardError::Numerical(e.to_string()))?;
        for (z, pair) in p
            .as_mut_slice()
            .iter_mut()
            .zip(reduced[..len].as_chunks::<2>().0)
        {
            *z = C::new(pair[0], pair[1]);
        }
        Ok(())
    }
}
impl dft_solvers::ref_davidson_complex::DistributedComplexOperator for WithHubbard<'_> {
    fn global_len(&self) -> usize {
        self.op.global_len()
    }
    fn local_rows(&self) -> &[usize] {
        self.op.local_rows()
    }
    fn worker_pool(&self) -> Option<Arc<dft_numerics::pool::WorkerPool>> {
        Some(self.op.worker_pool())
    }
    fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), dft_solvers::SolverError> {
        self.op.apply_block(comm, x, out)?;
        let KTerm {
            op,
            partial,
            reduced,
        } = &mut *self.term;
        if x.cols() > op.capacity() {
            op.ensure_capacity(x.cols())
                .map_err(|e| dft_solvers::SolverError::Application(e.to_string()))?;
        }
        op.apply_reduced_into(x, out, |p| KTerm::reduce(partial, reduced, comm, p))
            .map_err(|e| dft_solvers::SolverError::Application(e.to_string()))
    }
}

/// Run-owned Hubbard state (one per run; shared by every spin channel).
pub(crate) struct Hubbard {
    pub model: HubbardModel,
    pub sites: Vec<Site>,
    pub records: Vec<SiteRecord>,
    pub ao_labels: Vec<String>,
    pub ao_columns: usize,
    pub active: bool,
    pub spins: usize,
    terms: Vec<KTerm>,
    pub n_in: Occupations,
    v: Occupations,
    symmetrizer: Option<Symmetrizer>,
    time_reversal: bool,
    /// Metric weights of the packed parameters (Ry), rank 0 only (zeros elsewhere).
    pub weights: Vec<f64>,
    pub min_overlap_eigenvalue: Vec<f64>,
    pub orthonormality_defect: f64,
    pub fingerprint_text: String,
}
impl Hubbard {
    /// Build the state for the local k blocks of `state` (no k pools), or
    /// `None` without a model. `magnetization` gives the species starting
    /// magnetization of the start matrices (missing labels: 0).
    #[allow(clippy::too_many_arguments)]
    pub fn new<K: Collective>(
        model: Option<&HubbardModel>,
        cell: &Cell,
        atoms: &[Atom],
        potentials: &[crate::SpeciesPotential<'_>],
        state: &KStartState,
        comm: &K,
        spins: usize,
        symmetry: Option<(&[dft_geometry::symmetry::SymmetryOperation], bool)>,
        magnetization: &[(String, f64)],
        rule: dft_upf::radial::RadialEvenRule,
    ) -> Result<Option<Self>, ScfError> {
        let Some(model) = model else {
            return Ok(None);
        };
        model.validate(potentials)?;
        if model.mixing == HubbardMixing::JointDelayed && spins != 2 {
            return Err(ScfError::InvalidInput(
                "joint-delayed requires collinear spin",
            ));
        }
        if state.pool.is_some() {
            return Err(ScfError::InvalidInput(
                "hubbard: k-point pools are not supported with [hubbard] in DFTU-1; set BAANDI_REFSCF_K_POOLS=off",
            ));
        }
        let pp_of = |label: &str| {
            potentials
                .iter()
                .find(|p| p.label == label)
                .map(|p| p.potential)
                .ok_or(ScfError::InvalidInput(
                    "hubbard: atom species without potential",
                ))
        };
        // Full AO set: every atom, every PP_CHI channel with l <= 3, in atom
        // order then UPF channel order then m.
        let mut channels = Vec::new();
        let mut ao_labels = Vec::new();
        let mut hubbard_columns = Vec::new();
        let mut sites = Vec::new();
        let mut records = Vec::new();
        let mut column = 0;
        for (a, atom) in atoms.iter().enumerate() {
            let pp = pp_of(&atom.species)?;
            let wfcs = pp.atomic_wavefunctions().unwrap_or(&[]);
            for (c, w) in wfcs.iter().enumerate() {
                if w.l > phys::MAX_L {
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
        let dims: Vec<usize> = sites.iter().map(Site::dim).collect();
        let mut terms = Vec::with_capacity(state.blocks.len());
        let mut min_overlap_eigenvalue = Vec::with_capacity(state.blocks.len());
        let mut orthonormality_defect = 0_f64;
        for (k, block) in state.blocks.iter().enumerate() {
            let ao = projectors::atomic_orbital_columns(
                &block.basis,
                cell.volume_bohr3(),
                &channels,
                rule,
            )
            .map_err(hub)?;
            let cols = projectors::hubbard_columns(&ao, &hubbard_columns, model.projector, k)
                .map_err(hub)?;
            if model.projector == ProjectorKind::OrthoAtomic && cols.orthonormality_defect > 1e-12 {
                return Err(ScfError::Numerical(format!(
                    "hubbard: ortho-atomic orthonormality defect {:e} > 1e-12 at k index {k}",
                    cols.orthonormality_defect
                )));
            }
            orthonormality_defect = orthonormality_defect.max(cols.orthonormality_defect);
            min_overlap_eigenvalue.push(cols.min_overlap_eigenvalue);
            let rows = block.operator.local_rows();
            let mut local =
                ComplexMatrix::zeros(rows.len(), cols.columns.cols()).map_err(numerical)?;
            for j in 0..cols.columns.cols() {
                for (i, &g) in rows.iter().enumerate() {
                    local[(i, j)] = cols.columns[(g, j)];
                }
            }
            let op = HubbardOperator::new(
                PlaneWaveProjectors::new(local).map_err(hub)?,
                &dims,
                block.operator.capacity().max(1),
            )
            .map_err(hub)?;
            terms.push(KTerm {
                op,
                partial: Vec::new(),
                reduced: Vec::new(),
            });
        }
        // Isotropic start (design 6.5).
        let mut traces = Vec::with_capacity(spins * sites.len());
        for s in 0..spins {
            for (site, rec) in sites.iter().zip(&records) {
                let pp = pp_of(&rec.species)?;
                let oc = pp
                    .atomic_wavefunctions()
                    .and_then(|w| w[rec.channel].occupation)
                    .unwrap_or(0.)
                    .max(0.);
                let d = site.dim() as f64;
                let value = if spins == 1 {
                    (oc / 2.).min(d)
                } else {
                    let mu = magnetization
                        .iter()
                        .find(|(l, _)| *l == rec.species)
                        .map_or(0., |(_, m)| *m);
                    let up = (oc * (1. + mu) / 2.).clamp(0., d);
                    let down = (oc - up).clamp(0., d);
                    if s == 0 { up } else { down }
                };
                traces.push(value);
            }
        }
        let n_in = Occupations::isotropic(spins, &dims, &traces).map_err(hub)?;
        let symmetrizer = symmetry
            .map(|(ops, _)| {
                let lattice = cell.lattice_columns_bohr();
                let actions = ops
                    .iter()
                    .map(|o| {
                        if o.antiunitary || o.spin_action != dft_geometry::symmetry::SpinAction::Identity {
                            return Err(ScfError::InvalidInput(
                                "hubbard: symmetrization supports identity-spin unitary operations only",
                            ));
                        }
                        Ok(SymmetryAction {
                            rotation_cartesian: phys::rotation::cartesian_rotation(&lattice, &o.rotation)
                                .map_err(hub)?,
                            atom_image: o.atom_permutation.clone(),
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Symmetrizer::new(&sites, &actions).map_err(hub)
            })
            .transpose()?;
        let time_reversal = symmetry.is_some_and(|(_, tr)| tr);
        let factor = dft_numerics::switches::number(dft_numerics::switches::Id::HUBBARD_MIX_WEIGHT)
            .unwrap_or(1.);
        let abs_sites: Vec<Site> = sites
            .iter()
            .map(|s| Site {
                u_eff_ha: s.u_eff_ha.abs(),
                ..s.clone()
            })
            .collect();
        let mut weights = n_in
            .parameter_weights(&abs_sites, 2. * factor)
            .map_err(hub)?;
        if comm.rank() != 0 {
            weights.fill(0.);
        }
        let fingerprint_text = fingerprint(model, &ao_labels, &records, potentials);
        let v = n_in.clone();
        Ok(Some(Self {
            active: model.active(),
            model: model.clone(),
            sites,
            records,
            ao_labels,
            ao_columns: column,
            spins,
            terms,
            n_in,
            v,
            symmetrizer,
            time_reversal,
            weights,
            min_overlap_eigenvalue,
            orthonormality_defect,
            fingerprint_text,
        }))
    }
    /// Joint-mixing block length (zero when inactive or lagged).
    pub fn mixed_parameters(&self) -> usize {
        if self.active
            && matches!(
                self.model.mixing,
                HubbardMixing::Joint | HubbardMixing::JointDelayed
            )
        {
            self.n_in.parameter_count()
        } else {
            0
        }
    }
    /// `V(n_in)` for this map.
    pub fn prepare(&mut self) -> Result<(), ScfError> {
        phys::potential(&self.n_in, &self.sites, &mut self.v).map_err(hub)
    }
    /// The Hamiltonian of local k block `k` and spin `s` with the Hubbard term.
    pub(super) fn operator<'a>(
        &'a mut self,
        k: usize,
        s: usize,
        op: &'a mut Dch,
    ) -> Result<MapOperator<'a>, ScfError> {
        if !self.active {
            return Ok(MapOperator::Plain(op));
        }
        let spin = s.min(self.spins - 1);
        let term = &mut self.terms[k];
        term.op.set_coupling(&self.v, spin).map_err(hub)?;
        term.op.ensure_capacity(op.capacity()).map_err(hub)?;
        Ok(MapOperator::Hubbard(WithHubbard { op, term }))
    }
    /// Add one k block's bands to `n` (collective over `kc`): projections in
    /// fixed row order, one ascending-rank tree sum, then band by band.
    /// `weights[b]` = `w_k f_b` per spin channel without capacity.
    pub(super) fn accumulate<K: Collective>(
        &mut self,
        kc: &K,
        k: usize,
        spin: usize,
        x: &ComplexMatrix,
        weights: &[f64],
        n: &mut Occupations,
    ) -> Result<(), ScfError> {
        let count = self.terms[k].op.count();
        let bands = weights.iter().rposition(|&w| w != 0.).map_or(0, |b| b + 1);
        let mut p = ComplexMatrix::zeros(count, bands).map_err(numerical)?;
        let mut head = ComplexMatrix::zeros(x.rows(), bands).map_err(numerical)?;
        for b in 0..bands {
            head.column_mut(b).copy_from_slice(x.column(b));
        }
        self.terms[k].op.project_fixed(&head, &mut p).map_err(hub)?;
        let term = &mut self.terms[k];
        KTerm::reduce(&mut term.partial, &mut term.reduced, kc, &mut p).map_err(hub)?;
        for (b, &w) in weights[..bands].iter().enumerate() {
            if w != 0. {
                n.add_band(spin, p.column(b), w);
            }
        }
        Ok(())
    }
    /// Hermitize and symmetrize the accumulated `n_out`, then form the energy
    /// terms against `n_in` (replicated arithmetic).
    pub fn output(&mut self, mut n_out: Occupations) -> Result<HubbardOutput, ScfError> {
        let hermiticity_defect = n_out.hermitize();
        let max_imag_before_tr = n_out.max_imag();
        let mut symmetrization_defect = 0.;
        if let Some(sym) = &mut self.symmetrizer {
            symmetrization_defect = sym.apply(&mut n_out, self.time_reversal).map_err(hub)?;
        }
        let out = phys::energy(&n_out, &self.sites).map_err(hub)?;
        let input = phys::energy(&self.n_in, &self.sites).map_err(hub)?;
        let ledger = HubbardEnergyLedger {
            energy_ha: out.total_ha,
            per_block_ha: out.per_block_ha,
            band_term_ha: phys::trace_product(&self.v, &n_out).map_err(hub)?,
            input_energy_ha: input.total_ha,
            input_band_term_ha: phys::trace_product(&self.v, &self.n_in).map_err(hub)?,
            remainder_ha: phys::remainder(&self.n_in, &n_out, &self.sites).map_err(hub)?,
            max_abs_delta_n: n_out.max_abs_difference(&self.n_in).map_err(hub)?,
        };
        Ok(HubbardOutput {
            n_in: self.n_in.clone(),
            n_out,
            ledger,
            diagnostics: OutputDiagnostics {
                hermiticity_defect,
                max_imag_before_tr,
                symmetrization_defect,
            },
        })
    }
    /// The delivery record of a map's output.
    pub fn deliver(
        &self,
        out: &HubbardOutput,
        eps_class_ha: f64,
        verification: Option<VerificationChecks>,
        history: Vec<f64>,
    ) -> Result<HubbardDelivery, ScfError> {
        let _ = eps_class_ha;
        Ok(HubbardDelivery {
            model: self.model.clone(),
            sites: self.records.clone(),
            u_eff_ha: self.sites.iter().map(|s| s.u_eff_ha).collect(),
            active: self.active,
            ao_labels: self.ao_labels.clone(),
            ao_columns: self.ao_columns,
            fingerprint_text: self.fingerprint_text.clone(),
            n_in: out.n_in.clone(),
            n_out: out.n_out.clone(),
            ledger: out.ledger.clone(),
            diagnostics: out.diagnostics.clone(),
            min_overlap_eigenvalue: self.min_overlap_eigenvalue.clone(),
            orthonormality_defect: self.orthonormality_defect,
            occupation_residual: Self::max_frobenius(&out.n_out, &out.n_in)?,
            verification,
            history,
        })
    }
    /// Empty output matrices of this model.
    pub fn zeros(&self) -> Result<Occupations, ScfError> {
        Occupations::for_sites(self.spins, &self.sites).map_err(hub)
    }
    /// Append the packed `n` to a mixing vector (joint mode only).
    pub fn append(&self, n: &Occupations, x: &mut Vec<C>) -> Result<(), ScfError> {
        let count = self.mixed_parameters();
        if count == 0 {
            return Ok(());
        }
        let start = x.len();
        x.resize(start + count, C::default());
        n.pack(&mut x[start..]).map_err(hub)
    }
    /// Squared Hubbard residual in the metric (Ry), replicated (every rank).
    pub fn residual_norm(&self, n_out: &Occupations, n_in: &Occupations) -> Result<f64, ScfError> {
        let d2 = n_out.frobenius_distance2(n_in).map_err(hub)?;
        let factor = dft_numerics::switches::number(dft_numerics::switches::Id::HUBBARD_MIX_WEIGHT)
            .unwrap_or(1.);
        let mut total = 0.;
        for s in 0..self.spins {
            for (i, site) in self.sites.iter().enumerate() {
                total += 2.
                    * factor
                    * n_in.multiplicity()
                    * site.u_eff_ha.abs()
                    * d2[s * self.sites.len() + i];
            }
        }
        Ok(total)
    }
    /// Largest `||n_out - n_in||_F` over (spin, site) blocks.
    pub fn max_frobenius(n_out: &Occupations, n_in: &Occupations) -> Result<f64, ScfError> {
        Ok(n_out
            .frobenius_distance2(n_in)
            .map_err(hub)?
            .into_iter()
            .fold(0., f64::max)
            .sqrt())
    }
    /// The two post-convergence checks of design 6.4 for this model.
    pub fn verification_checks(
        &self,
        before: &Occupations,
        after: &Occupations,
        eps_class_ha: f64,
    ) -> Result<VerificationChecks, ScfError> {
        verification_checks(&self.sites, before, after, eps_class_ha)
    }
    /// The next input matrices from a mixed vector tail (joint) or the map
    /// output (lagged), with a common feasibility fraction toward `n_in`.
    pub fn advance(
        &mut self,
        mixed: Option<&[C]>,
        n_out: &Occupations,
        fraction: f64,
    ) -> Result<(), ScfError> {
        let mut next = self.n_in.clone();
        match mixed {
            Some(tail) if self.mixed_parameters() > 0 => next.unpack(tail).map_err(hub)?,
            _ => next.clone_from(n_out),
        }
        if fraction < 1. {
            for (a, b) in next.as_mut_slice().iter_mut().zip(self.n_in.as_slice()) {
                *a = b + fraction * (*a - b);
            }
        }
        self.n_in = next;
        Ok(())
    }
    /// Patch a map's energy audit with the Hubbard ledger (active only).
    pub fn patch_energy(ledger: &HubbardEnergyLedger, e: &mut EnergyAudit) {
        if e.band_form.is_finite() {
            e.band_form += ledger.energy_ha - ledger.band_term_ha;
        }
        e.harris_foulkes += ledger.input_energy_ha - ledger.input_band_term_ha;
        if e.functional_difference_bound.is_finite() {
            e.functional_difference_bound += ledger.remainder_ha.abs();
        }
        e.hubbard = Some(ledger.clone());
    }
}

/// Canonical text of the projector fingerprint (design 3.5); the host hashes it.
pub(crate) fn fingerprint(
    model: &HubbardModel,
    ao_labels: &[String],
    records: &[SiteRecord],
    potentials: &[crate::SpeciesPotential<'_>],
) -> String {
    let mut species: Vec<String> = potentials
        .iter()
        .map(|p| {
            let chans: Vec<String> = p
                .potential
                .atomic_wavefunctions()
                .unwrap_or(&[])
                .iter()
                .map(|w| format!("{}:l{}", w.label.as_deref().unwrap_or("?"), w.l))
                .collect();
            format!("{}[{}]", p.label, chans.join(","))
        })
        .collect();
    species.sort();
    let shells: Vec<String> = records
        .iter()
        .map(|r| {
            format!(
                "atom{}:{}:{}:l{}",
                r.atom + 1,
                r.species,
                r.channel_label,
                r.l
            )
        })
        .collect();
    format!(
        "{{\"projector\":\"{}\",\"orthonormalization\":\"{}\",\"ao_set\":[{}],\"species_channels\":[{}],\"shells\":[{}],\"harmonics\":\"real, m=-l..l (dft_upf::radial::real_spherical_harmonic)\",\"radial_rule\":\"ADR 0059 trial-orbital transform\",\"singular_tolerance\":{:e}}}",
        model.projector.name(),
        model.projector.orthonormalization(),
        ao_labels
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(","),
        species
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(","),
        shells
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(","),
        phys::SINGULAR_TOLERANCE
    )
}
