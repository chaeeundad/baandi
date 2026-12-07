//! Independent setup-time model record. Exact parsed PP content is compared
//! because the engine never receives original-file SHA-256 values. No hashing,
//! I/O or work in SCF numerical kernels; PP storage is shared by result clones.
use crate::model::SpinSector;
use crate::model::finite_temperature::OccupationWorkspace;
use crate::{Functional, ScfOptions, SpeciesPotential};
use dft_geometry::{Atom, Cell, kpoints::KPoint, symmetry::SymmetryOperation};
use dft_physics::occupations::Constraint;
use std::sync::Arc;
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}
/// `(i, j, L, Q_ij^L(r) bits)` of one augmentation channel.
type AugmentationIdentity = (usize, usize, usize, Vec<u64>);
#[derive(Clone, PartialEq)]
struct PseudoIdentity {
    label: String,
    element: String,
    functional: String,
    charge: u64,
    radial: Vec<Vec<u64>>,
    core: Option<Vec<u64>>,
    projectors: Vec<(usize, usize, Vec<u64>)>,
    /// USPP-S2c: pseudopotential class and every augmentation function
    /// `(i, j, L, Q_ij^L(r))` (`None` for norm-conserving data).
    class: &'static str,
    augmentation: Option<Vec<AugmentationIdentity>>,
}
fn species(potentials: &[SpeciesPotential<'_>]) -> Arc<[PseudoIdentity]> {
    let mut result: Vec<_> = potentials
        .iter()
        .map(|s| {
            let p = s.potential;
            PseudoIdentity {
                label: s.label.into(),
                element: p.element().into(),
                functional: p.functional().into(),
                charge: p.z_valence().to_bits(),
                radial: vec![
                    bits(p.mesh().r()),
                    bits(p.mesh().rab()),
                    bits(p.local_hartree()),
                    bits(p.dij_hartree()),
                ],
                core: p.core_density().map(bits),
                projectors: p
                    .projectors()
                    .iter()
                    .map(|p| (p.l(), p.cutoff_index(), bits(p.radial_times_r())))
                    .collect(),
                class: p.class().name(),
                augmentation: p.augmentation().map(|a| {
                    a.qfuncl
                        .iter()
                        .map(|c| (c.i, c.j, c.l, bits(&c.values)))
                        .collect()
                }),
            }
        })
        .collect();
    result.sort_by(|a, b| a.label.cmp(&b.label));
    result.into()
}
#[derive(Clone, PartialEq)]
enum CavityIdentity {
    VaspSol {
        nc_bohr3: u64,
        sigma: u64,
    },
    Sccs {
        rho_min_bohr3: u64,
        rho_max_bohr3: u64,
        log_epsilon: bool,
    },
}
#[derive(Clone, PartialEq)]
struct SolvationIdentity {
    epsilon_bulk: u64,
    kappa_inv_bohr: u64,
    tau_ha_bohr2: u64,
    beta_ha_bohr3: u64,
    cavity_grad_reg: u64,
    density_floor_bohr3: u64,
    cavity: CavityIdentity,
    solver_kind: dft_physics::solvation::SolverKind,
    ionic_width_bohr: u64,
}
impl SolvationIdentity {
    fn from_config(s: crate::model::SolvationConfig) -> Self {
        Self {
            epsilon_bulk: s.params.epsilon_bulk.to_bits(),
            kappa_inv_bohr: s.params.kappa_inv_bohr.to_bits(),
            tau_ha_bohr2: s.params.tau_ha_bohr2.to_bits(),
            beta_ha_bohr3: s.params.beta_ha_bohr3.to_bits(),
            cavity_grad_reg: s.params.cavity_grad_reg.to_bits(),
            density_floor_bohr3: s.params.density_floor_bohr3.to_bits(),
            cavity: match s.params.cavity {
                dft_physics::solvation::CavityModel::VaspSol { nc_bohr3, sigma } => {
                    CavityIdentity::VaspSol {
                        nc_bohr3: nc_bohr3.to_bits(),
                        sigma: sigma.to_bits(),
                    }
                }
                dft_physics::solvation::CavityModel::Sccs {
                    rho_min_bohr3,
                    rho_max_bohr3,
                    log_epsilon,
                } => CavityIdentity::Sccs {
                    rho_min_bohr3: rho_min_bohr3.to_bits(),
                    rho_max_bohr3: rho_max_bohr3.to_bits(),
                    log_epsilon,
                },
            },
            solver_kind: s.solver.kind,
            ionic_width_bohr: s.ionic_width_bohr.to_bits(),
        }
    }
}
#[derive(Clone, PartialEq)]
struct EmbeddingIdentity {
    mm_charges: Vec<(u64, [u64; 3], u64)>,
    ewald_eta: Option<u64>,
    ewald_tail_target: u64,
    ces_grid_dims: Option<[usize; 3]>,
    ces_grid_digest: [u64; 4],
}
impl EmbeddingIdentity {
    fn from_config(cfg: &dft_physics::embedding::EmbeddingConfig) -> Self {
        Self {
            mm_charges: cfg
                .mm_charges
                .iter()
                .map(|c| {
                    (
                        c.charge_e.to_bits(),
                        c.fractional_position.map(f64::to_bits),
                        c.sigma_bohr.to_bits(),
                    )
                })
                .collect(),
            ewald_eta: cfg.ewald_eta.map(f64::to_bits),
            ewald_tail_target: cfg.ewald_tail_target.to_bits(),
            ces_grid_dims: cfg.ces_grid.as_ref().map(|g| g.dims),
            ces_grid_digest: cfg.grid_digest(),
        }
    }
}
#[derive(Clone, PartialEq)]
enum MixedBasisEnrichmentIdentity {
    Pswfc,
    PswfcRadialDeriv,
    ContractedGaussian(Vec<(String, usize, u64)>),
}
#[derive(Clone, PartialEq)]
struct MixedBasisIdentity {
    ecut_aug_ha: u64,
    enrichment: MixedBasisEnrichmentIdentity,
    overlap_threshold: u64,
    truncation_force_policy: dft_physics::mixed_basis::TruncationForcePolicy,
    species_filter: Option<Vec<String>>,
}
impl MixedBasisIdentity {
    fn from_config(cfg: &dft_physics::mixed_basis::MixedBasisConfig) -> Self {
        Self {
            ecut_aug_ha: cfg.ecut_aug_ha.to_bits(),
            enrichment: match &cfg.enrichment {
                dft_physics::mixed_basis::AoEnrichmentMode::Pswfc => {
                    MixedBasisEnrichmentIdentity::Pswfc
                }
                dft_physics::mixed_basis::AoEnrichmentMode::PswfcRadialDeriv => {
                    MixedBasisEnrichmentIdentity::PswfcRadialDeriv
                }
                dft_physics::mixed_basis::AoEnrichmentMode::ContractedGaussian(specs) => {
                    MixedBasisEnrichmentIdentity::ContractedGaussian(
                        specs
                            .iter()
                            .map(|s| (s.species.clone(), s.l, s.alpha_bohr_inv2.to_bits()))
                            .collect(),
                    )
                }
            },
            overlap_threshold: cfg.overlap_threshold.to_bits(),
            truncation_force_policy: cfg.truncation_force_policy,
            species_filter: cfg.species_filter.clone(),
        }
    }
}
#[derive(Clone, PartialEq)]
pub(crate) struct ModelDescription {
    cell: [[u64; 3]; 3],
    atoms: Vec<(String, [u64; 3])>,
    species: Arc<[PseudoIdentity]>,
    cutoff: u64,
    strain_reference: Option<[[u64; 3]; 3]>,
    functional: Functional,
    pw92_prefactor: crate::Pw92Prefactor,
    local_mesh: crate::LocalMesh,
    radial_even_rule: crate::RadialEvenRule,
    solvation: Option<SolvationIdentity>,
    embedding: Option<EmbeddingIdentity>,
    mixed_basis: Option<MixedBasisIdentity>,
    /// USPP-S2a/S2c: explicit density cutoff (bits) and smooth grid override.
    density_cutoff: Option<u64>,
    smooth_grid: Option<[usize; 3]>,
    pub(crate) grid: [usize; 3],
    pub(crate) floor: Option<f64>,
    pub(crate) symmetry: Vec<SymmetryOperation>,
    pub(crate) points: Vec<KPoint>,
}
impl ModelDescription {
    /// Fixed-cell density transfer allows only ordered atomic positions to differ.
    #[cfg(feature = "strict-oracle")]
    pub(crate) fn transfer_matches(&self, other: &Self) -> bool {
        let mut source = other.clone();
        if self.atoms.len() != source.atoms.len()
            || self
                .atoms
                .iter()
                .zip(&source.atoms)
                .any(|(a, b)| a.0 != b.0)
        {
            return false;
        }
        source.atoms.clone_from(&self.atoms);
        *self == source
    }
    /// Changed-cell warm transfer retains the fractional grid and frozen basis.
    #[cfg(feature = "strict-oracle")]
    pub(crate) fn cell_transfer_matches(&self, other: &Self) -> bool {
        if self.strain_reference.is_none() || other.strain_reference.is_none() {
            return false;
        }
        let mut source = other.clone();
        source.cell = self.cell;
        self.transfer_matches(&source)
    }
    pub(crate) fn new(
        cell: &Cell,
        atoms: &[Atom],
        potentials: &[SpeciesPotential<'_>],
        options: &ScfOptions,
        grid: [usize; 3],
        points: Vec<KPoint>,
    ) -> Self {
        Self {
            cell: cell.lattice_columns_bohr().map(|row| row.map(f64::to_bits)),
            atoms: atoms
                .iter()
                .map(|a| (a.species.clone(), a.fractional_position.map(f64::to_bits)))
                .collect(),
            species: species(potentials),
            cutoff: options.cutoff_hartree.to_bits(),
            strain_reference: options
                .strain_reference
                .as_ref()
                .map(|c| c.lattice_columns_bohr().map(|r| r.map(f64::to_bits))),
            functional: options.functional,
            pw92_prefactor: options.pw92_prefactor,
            local_mesh: options.local_mesh,
            radial_even_rule: options.radial_even_rule,
            solvation: options
                .solvation
                .as_deref()
                .copied()
                .map(SolvationIdentity::from_config),
            embedding: options
                .embedding
                .as_deref()
                .map(EmbeddingIdentity::from_config),
            mixed_basis: options
                .mixed_basis
                .as_deref()
                .map(MixedBasisIdentity::from_config),
            density_cutoff: options.density_cutoff_hartree.map(f64::to_bits),
            smooth_grid: options.smooth_grid_override,
            grid,
            floor: None,
            symmetry: Vec::new(),
            points,
        }
    }
    pub(crate) fn with_policy(&self, policy: OccupationIdentity) -> ForceIdentity {
        ForceIdentity {
            model: self.clone(),
            policy,
            unverified_delivery: false,
            reference_delivery: false,
            uspp: None,
        }
    }
}
#[derive(Clone, PartialEq)]
pub(crate) struct OccupationIdentity {
    fixed: Vec<Vec<u64>>,
    finite: Option<(u64, Constraint, usize)>,
    sector: Option<(usize, usize, [u64; 3])>,
    fixed_mu_ha: Option<u64>,
    target_electrons: Option<u64>,
}
impl OccupationIdentity {
    pub(crate) fn new(
        fixed: &[&[f64]],
        finite: Option<&OccupationWorkspace>,
        sector: Option<&SpinSector>,
    ) -> Self {
        Self {
            fixed: if finite.is_some() {
                Vec::new()
            } else {
                fixed.iter().map(|f| bits(f)).collect()
            },
            finite: finite.map(|f| (f.theta_ha().to_bits(), f.constraint(), f.bands)),
            sector: sector.map(|s| (s.n_up, s.n_down, s.axis_cartesian.map(f64::to_bits))),
            fixed_mu_ha: None,
            target_electrons: None,
        }
    }
}
impl OccupationIdentity {
    /// Reference spin/FD policy: theta, constraint and band cap, or the fixed
    /// sector, plus optional fixed chemical potential or charged electron
    /// target; the delivered fractional occupations follow from the model.
    pub(crate) fn reference(
        finite: Option<(f64, Constraint, usize)>,
        sector: Option<&SpinSector>,
        fixed_mu_ha: Option<f64>,
        target_electrons: Option<f64>,
    ) -> Self {
        Self {
            fixed: Vec::new(),
            finite: finite.map(|(theta, constraint, bands)| (theta.to_bits(), constraint, bands)),
            sector: sector.map(|s| (s.n_up, s.n_down, s.axis_cartesian.map(f64::to_bits))),
            fixed_mu_ha: fixed_mu_ha.map(f64::to_bits),
            target_electrons: target_electrons.map(f64::to_bits),
        }
    }
}
#[derive(Clone)]
pub(crate) struct ForceIdentity {
    /// Granted only after converged verify-off delivery by the adapter.
    pub(crate) unverified_delivery: bool,
    /// Selects the reference occupation layout and cutoff-scan driver.
    pub(crate) reference_delivery: bool,
    model: ModelDescription,
    policy: OccupationIdentity,
    /// USPP-S2c run record (not part of the identity comparison).
    uspp: Option<crate::refscf::uspp::UsppReport>,
}
impl std::fmt::Debug for ForceIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ForceIdentity { independent_setup_record: true }")
    }
}
impl ForceIdentity {
    /// Attach the USPP run record (additive; `None` keeps NC results unchanged).
    pub(crate) fn with_uspp(mut self, report: Option<crate::refscf::uspp::UsppReport>) -> Self {
        self.uspp = report;
        self
    }
    pub(crate) fn uspp(&self) -> Option<&crate::refscf::uspp::UsppReport> {
        self.uspp.as_ref()
    }
    pub(crate) fn matches(&self, model: &ModelDescription, policy: &OccupationIdentity) -> bool {
        self.model == *model && self.policy == *policy
    }
}

impl crate::model::ScfResult {
    /// USPP-S2c: the ultrasoft run record (`None` for norm-conserving runs).
    pub fn uspp_report(&self) -> Option<&crate::refscf::uspp::UsppReport> {
        self.force_identity.uspp.as_ref()
    }
}
