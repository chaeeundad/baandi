//! Ultrasoft SCF glue of the reference k drivers (USPP-S2c; ADR 0067
//! decisions 6-7 and owner decision 3, design
//! `docs/roadmap/uspp-paw-design.md` 6.3, 6.4, 7.1, 7.2).
//!
//! Opt-in: `KStartState::uspp` is `Some` only when a species of the run is
//! ultrasoft; every norm-conserving run takes the unchanged NC path. Each map
//! of `k_map` / `electronic_map` then
//! 1. integrates the dense input potential `V_eff = V_loc + V_H + V_xc` against
//!    the augmentation functions, `D^eff = D^0 + Omega sum_G Re(conj(V(G))
//!    Q(G))` ([`update_couplings`]), and installs it on the generalized
//!    operator of every k (refreshed `h_diag`);
//! 2. solves `H x = eps S x` with `ref_davidson_generalized` on the restricted
//!    smooth potential ([`solve`]); the residuals are `||H x - eps S x||`;
//! 3. forms the soft band density `~n` with the NC operator (same FFTs), the
//!    per-k `becsum` contribution ([`becsum`]) in fixed band order, sums the
//!    contributions in global k order and adds `n_aug(G) = sum rho Q(G)` on
//!    the dense sphere to the prolonged soft density ([`augment`]).
//!
//! The energy ledger needs no new term: with the total density `n = ~n +
//! n_aug` in `local`, `hartree`, `xc` and the double counting, `nonlocal` is
//! the bare `sum D^0 rho` (the NC operator's band energies with the file's
//! `D^0`), and the band sum of the generalized eigenvalues contains `int V_eff
//! n_aug` exactly once (Lean L3; the D^eff integral is the discrete Parseval
//! counterpart of `int V_eff n_aug` on the same G list).
//!
//! Disabled on this path: kept H X (reported `disabled: uspp_paw`), RMM, the
//! real-Gamma driver (Gamma runs on the complex k path), symmetry, DFT+U,
//! solvation, embedding, mixed basis, checkpoints, strict oracle, forces and
//! stress (derivative ledger rows `uspp_overlap`, `uspp_augmentation`,
//! `paw_one_center` unavailable).
//!
//! USPP-S3 additions: collinear spin on the electronic driver (per-channel
//! `D^eff,s` from `V_eff^s`, per-channel `becsum` and `n_aug^s`; the k
//! operators are shared by the channels and receive the channel's couplings
//! before its solves, [`select_channel`]) and PAW datasets
//! ([`super::paw::PawState`]: `D^eff += D^PAW[rho_in]`, the one-centre ledger
//! taken at `rho_out` in [`finish_map`]).
use super::numerical;
use crate::{
    model::{ScfError, ScfOptions},
    refstart::{KStartState, StartFields},
};
use dft_basis::{FftGridSpec, PlaneWaveBasis, miller_of_flat};
use dft_geometry::Cell;
use dft_mpi::Collective;
use dft_numerics::{linalg::ComplexMatrix, pool::WorkerPool};
use dft_physics::{
    data::Complex64 as C,
    hamiltonian::{NonlocalOperator, Species},
    uspp::{
        AugmentationTables, DistributedGeneralizedComplexHamiltonian, UsppSpeciesTables,
        accumulate_becsum, pack_blocks, unpack_blocks,
    },
};
use dft_solvers::{ref_davidson, ref_davidson_complex, ref_davidson_generalized};
use dft_upf::PseudopotentialClass;
use std::sync::Arc;

/// Reported kept-H X state of every USPP run (design 6.3).
pub const KEPT_HX_DISABLED: &str = "disabled: uspp_paw";
/// Gross-failure bound of the delivered S-orthonormality defect; the
/// certification gate (`<= 1e-12`) is checked by the tests and reported.
pub const S_DEFECT_FAIL: f64 = 1e-10;

/// Additive run record of an ultrasoft SCF (results.json `uspp`).
#[derive(Clone, Debug, PartialEq)]
pub struct UsppReport {
    pub ecutrho_ha: f64,
    pub smooth_grid: [usize; 3],
    pub dense_grid: [usize; 3],
    /// Smallest certified `lambda_min(S(k))` over every k point.
    pub min_overlap_eigenvalue: f64,
    /// Largest `max |X^H S X - I|` of the delivered (last) map over every k.
    pub max_s_orthonormality_defect: f64,
    /// `sum rho_ij q_ij` of the delivered map (electrons in the augmentation).
    pub augmentation_charge: f64,
    pub kept_hx: &'static str,
    /// PAW one-centre record (`None` on ultrasoft-only runs).
    pub paw: Option<super::paw::PawReport>,
}

/// Whether the run carries an augmented (ultrasoft or PAW) species.
pub(crate) fn active(potentials: &[crate::SpeciesPotential<'_>]) -> Result<bool, ScfError> {
    Ok(potentials
        .iter()
        .any(|s| s.potential.class() != PseudopotentialClass::NormConserving))
}
/// Whether the run carries a PAW species.
pub(crate) fn paw_active(potentials: &[crate::SpeciesPotential<'_>]) -> bool {
    potentials
        .iter()
        .any(|s| s.potential.class() == PseudopotentialClass::Paw)
}

/// Named rejection of every combination outside the S2 USPP scope.
pub(crate) fn validate(options: &ScfOptions, channels: usize) -> Result<(), ScfError> {
    let unsupported = [
        (
            channels > 2,
            "USPP/PAW: only unpolarized and collinear spin are supported",
        ),
        (
            options.crystal_density_group,
            "USPP (S2): crystal symmetry is not supported with ultrasoft pseudopotentials; set symmetry.mode = \"off\"",
        ),
        (
            options.strain_reference.is_some(),
            "USPP (S2): stress, variable cell and frozen strain references are not supported with ultrasoft pseudopotentials (stage S4)",
        ),
        (
            options.hubbard.is_some(),
            "USPP (S2): DFT+U is not supported with ultrasoft pseudopotentials (stage S5)",
        ),
        (
            options.solvation.is_some(),
            "USPP (S2): implicit solvation and GC-DFT are not supported with ultrasoft pseudopotentials (stage S5)",
        ),
        (
            options.embedding.is_some(),
            "USPP (S2): embedding is not supported with ultrasoft pseudopotentials (stage S5)",
        ),
        (
            options.mixed_basis.is_some(),
            "USPP (S2): the mixed basis is not supported with ultrasoft pseudopotentials (stage S5)",
        ),
        (
            options.is_strict_reference(),
            "USPP (S2): ultrasoft SCF runs on the standard reference path only (not BAANDI_REFERENCE_STRICT)",
        ),
    ];
    if let Some((_, message)) = unsupported.iter().find(|(bad, _)| *bad) {
        return Err(ScfError::InvalidInput(message));
    }
    use dft_numerics::switches::{Id, on};
    if on(Id::REFSCF_RMM) {
        return Err(ScfError::InvalidInput(
            "USPP (S2): REFSCF_RMM is not supported with ultrasoft pseudopotentials (generalized RMM is stage S6)",
        ));
    }
    Ok(())
}

/// Per-atom (projector-table order) `D^0` and `q` blocks of a run.
pub(crate) struct AtomBlocks {
    pub d0: Vec<Vec<f64>>,
    pub q: Vec<Vec<f64>>,
}

/// `D^0` (the NC operator's expanded couplings, symmetrized) and `q` (from
/// the file's `Q(r)` for ultrasoft species, zero otherwise) of every atom.
pub(crate) fn atom_blocks(
    species: &[Species<'_>],
    nonlocal: &NonlocalOperator,
) -> Result<AtomBlocks, ScfError> {
    let mut q = Vec::new();
    for s in species {
        let table = match s.potential.class() {
            PseudopotentialClass::Ultrasoft | PseudopotentialClass::Paw => {
                Some(UsppSpeciesTables::from_pseudopotential(s.potential).map_err(uspp_error)?)
            }
            PseudopotentialClass::NormConserving => None,
        };
        let nc: usize = s.potential.projectors().iter().map(|p| 2 * p.l() + 1).sum();
        for _ in s.positions_bohr {
            q.push(
                table
                    .as_ref()
                    .map_or_else(|| vec![0.; nc * nc], |t| t.q_channels.clone()),
            );
        }
    }
    let d0: Vec<Vec<f64>> = nonlocal
        .atoms()
        .iter()
        .map(|a| {
            let n = a.channel_count();
            let c = a.coupling_hartree();
            let mut d = c.to_vec();
            for i in 0..n {
                for j in 0..i {
                    let z = 0.5 * (c[i * n + j] + c[j * n + i]);
                    d[i * n + j] = z;
                    d[j * n + i] = z;
                }
            }
            d
        })
        .collect();
    if d0.len() != q.len() || d0.iter().zip(&q).any(|(d, q)| d.len() != q.len()) {
        return Err(ScfError::InvalidInput(
            "USPP: projector atoms and species blocks disagree",
        ));
    }
    Ok(AtomBlocks { d0, q })
}

fn uspp_error(e: impl std::fmt::Display) -> ScfError {
    ScfError::Numerical(format!("USPP: {e}"))
}

/// The generalized operator of one k block (collective on the k solve
/// communicator: the overlap SPD certificate, fail closed at `lambda_min(S)
/// <= 1e-8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn operator<K: Collective>(
    kc: &K,
    basis: &PlaneWaveBasis,
    grid: &FftGridSpec,
    nonlocal: &NonlocalOperator,
    blocks: &AtomBlocks,
    capacity: usize,
    pool: Arc<WorkerPool>,
) -> Result<DistributedGeneralizedComplexHamiltonian, ScfError> {
    DistributedGeneralizedComplexHamiltonian::new_owned(
        kc,
        basis,
        grid,
        nonlocal,
        Some(blocks.d0.clone()),
        blocks.q.clone(),
        capacity,
        pool,
    )
    .map_err(|e| match e {
        dft_physics::uspp::UsppError::NonPositiveOverlap { .. } => {
            ScfError::Numerical(format!("NonPositiveOverlap: {e}"))
        }
        e => uspp_error(e),
    })
}

/// Ultrasoft / PAW state of a k start (one or two collinear channels; the k
/// operators are shared by the channels).
pub struct UsppState {
    pub(crate) ops: Vec<DistributedGeneralizedComplexHamiltonian>,
    tables: AugmentationTables,
    /// Index in the dense field coefficient vector of each local sphere G.
    slots: Vec<usize>,
    channels: Vec<usize>,
    d0: Vec<Vec<f64>>,
    q: Vec<Vec<f64>>,
    /// Current `D^eff` blocks per channel (Ha), `[s][atom]`.
    pub deff: Vec<Vec<Vec<f64>>>,
    /// Channel whose couplings are installed on the operators.
    installed: usize,
    /// `rho_ij^{I,s}` of the last map, `[s][atom]` (total when unpolarized).
    pub becsum: Vec<Vec<Vec<f64>>>,
    pub report: UsppReport,
    map_defect: f64,
    /// PAW one-centre state (`None` without a PAW species).
    pub paw: Option<super::paw::PawState>,
}

impl UsppState {
    /// Collective: the global minimum overlap eigenvalue over every k.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<K: Collective>(
        comm: &K,
        cell: &Cell,
        options: &ScfOptions,
        species: &[Species<'_>],
        fields: &StartFields,
        ops: Vec<DistributedGeneralizedComplexHamiltonian>,
        blocks: AtomBlocks,
        smooth_grid: [usize; 3],
        spins: usize,
    ) -> Result<Self, ScfError> {
        let sphere = options.density_sphere(cell)?;
        let lookup: std::collections::HashMap<[i32; 3], [f64; 3]> = sphere
            .vectors()
            .iter()
            .map(|g| (g.miller, g.cartesian))
            .collect();
        let dims = fields.dims();
        let mut slots = Vec::new();
        let mut gvectors = Vec::new();
        for (i, &flat) in fields.reciprocal_indices().iter().enumerate() {
            let m = miller_of_flat(flat, dims);
            if let Some(&g) = lookup.get(&m) {
                slots.push(i);
                gvectors.push(g);
            }
        }
        // Every sphere vector is held by exactly one rank.
        let mut count = [0.];
        comm.tree_sum_f64(&[slots.len() as f64], &mut count)
            .map_err(numerical)?;
        if count[0] as usize != sphere.vectors().len() {
            return Err(ScfError::InvalidInput(
                "USPP: the dense sphere is not covered once by the field grid",
            ));
        }
        let tables =
            AugmentationTables::new(species, &gvectors, cell.volume_bohr3()).map_err(uspp_error)?;
        let channels = tables.channels();
        if channels.len() != blocks.d0.len()
            || channels
                .iter()
                .zip(&blocks.d0)
                .any(|(n, d)| n * n != d.len())
        {
            return Err(ScfError::InvalidInput("USPP: augmentation atom layout"));
        }
        let local_min = ops
            .iter()
            .map(|o| o.min_overlap_eigenvalue())
            .fold(1_f64, f64::min);
        let mut all = vec![0.; comm.size()];
        let mut mine = vec![0.; comm.size()];
        mine[comm.rank()] = local_min;
        comm.tree_sum_f64(&mine, &mut all).map_err(numerical)?;
        let min_overlap_eigenvalue = all.into_iter().fold(1_f64, f64::min);
        let becsum: Vec<Vec<f64>> = channels.iter().map(|n| vec![0.; n * n]).collect();
        let paw = super::paw::PawState::new(
            species,
            options.functional,
            spins,
            &channels,
            comm.rank(),
        )?;
        Ok(Self {
            ops,
            tables,
            slots,
            report: UsppReport {
                ecutrho_ha: options.density_cutoff(),
                smooth_grid,
                dense_grid: dims,
                min_overlap_eigenvalue,
                max_s_orthonormality_defect: 0.,
                augmentation_charge: 0.,
                kept_hx: KEPT_HX_DISABLED,
                paw: None,
            },
            deff: vec![blocks.d0.clone(); spins],
            installed: 0,
            d0: blocks.d0,
            q: blocks.q,
            channels,
            becsum: vec![becsum; spins],
            map_defect: 0.,
            paw,
        })
    }
    /// The run record with the PAW part of the delivered map.
    pub fn full_report(&self) -> UsppReport {
        let mut r = self.report.clone();
        r.paw = self.paw.as_ref().map(|p| {
            let mut report = p.report.clone();
            report.rho_out = p.rho_out.clone();
            report
        });
        r
    }
    /// Channel count of every atom.
    pub fn channels(&self) -> &[usize] {
        &self.channels
    }
    /// The per-atom `q` blocks (channel space).
    pub fn q_blocks(&self) -> &[Vec<f64>] {
        &self.q
    }
    /// The bare `D^0` blocks (Ha).
    pub fn d0_blocks(&self) -> &[Vec<f64>] {
        &self.d0
    }
    /// Zero-length packed `becsum` buffer.
    pub fn becsum_len(&self) -> usize {
        self.channels.iter().map(|n| n * n).sum()
    }
    /// Grow every operator's column capacity (FD band growth).
    pub(crate) fn ensure_capacity(&mut self, k: usize, capacity: usize) -> Result<(), ScfError> {
        self.ops[k].ensure_capacity(capacity).map_err(uspp_error)
    }
    /// `sum_I sum_ab rho_ab q_ab` of packed blocks.
    pub fn augmentation_charge(&self, becsum: &[Vec<f64>]) -> f64 {
        becsum
            .iter()
            .zip(&self.q)
            .map(|(r, q)| r.iter().zip(q).map(|(a, b)| a * b).sum::<f64>())
            .sum()
    }
}

/// Step 1: `D^eff,s = D^0 + int V_eff^s Q (+ D^PAW,s[rho_in])` from the dense
/// input potential planes of every channel (field layout); channel 0 is
/// installed on every k operator. Collective.
pub(super) fn update_couplings<K: Collective>(
    state: &mut KStartState,
    comm: &K,
    potentials: &[&[f64]],
) -> Result<(), ScfError> {
    let spins = state.uspp.as_deref().expect("USPP state").deff.len();
    if potentials.len() != spins {
        return Err(ScfError::InvalidInput("USPP: channel potential count"));
    }
    let mut deff = Vec::with_capacity(spins);
    for potential in potentials {
        let coefficients = state.common.fields.forward(comm, potential)?;
        let uspp = state.uspp.as_deref().expect("USPP state");
        let local: Vec<C> = uspp.slots.iter().map(|&i| coefficients[i]).collect();
        let partial = uspp
            .tables
            .potential_integrals(&local)
            .map_err(uspp_error)?;
        let flat = pack_blocks(&partial);
        let mut total = vec![0.; flat.len()];
        comm.tree_sum_f64(&flat, &mut total).map_err(numerical)?;
        let integrals = unpack_blocks(&uspp.channels, &total).map_err(uspp_error)?;
        deff.push(
            uspp.d0
                .iter()
                .zip(&integrals)
                .map(|(d, v)| d.iter().zip(v).map(|(a, b)| a + b).collect::<Vec<f64>>())
                .collect::<Vec<_>>(),
        );
    }
    let uspp = state.uspp.as_deref_mut().expect("USPP state");
    // PAW: the one-centre derivative at this map's input occupancy.
    if let Some(paw) = uspp.paw.as_mut() {
        paw.prepare()?;
        for (s, channel) in deff.iter_mut().enumerate() {
            for (atom, d) in channel.iter_mut().enumerate() {
                for (a, b) in d.iter_mut().zip(paw.d_paw(s, atom)) {
                    *a += b;
                }
            }
        }
    }
    uspp.deff = deff;
    for op in &mut uspp.ops {
        op.set_couplings(uspp.deff[0].clone()).map_err(uspp_error)?;
    }
    uspp.installed = 0;
    uspp.map_defect = 0.;
    Ok(())
}

/// Install channel `s`'s couplings on every k operator (no-op when already
/// installed; never runs on an unpolarized run).
pub(super) fn select_channel(uspp: &mut UsppState, s: usize) -> Result<(), ScfError> {
    if uspp.installed == s {
        return Ok(());
    }
    let couplings = uspp
        .deff
        .get(s)
        .ok_or(ScfError::InvalidInput("USPP: channel index"))?
        .clone();
    for op in &mut uspp.ops {
        op.set_couplings(couplings.clone()).map_err(uspp_error)?;
    }
    uspp.installed = s;
    Ok(())
}

/// Step 2: install the restricted potential on the generalized operator of
/// local k block `k` and return its `h_diag` (static plus mean potential).
pub(super) fn prepare(
    uspp: &mut UsppState,
    k: usize,
    potential: &[f64],
    epoch: u64,
    v0: f64,
) -> Result<Vec<f64>, ScfError> {
    let op = &mut uspp.ops[k];
    // USPP-S3: the operators are shared by the collinear channels, whose NC
    // operators count epochs independently; keep the shared count strictly
    // increasing (unchanged on unpolarized runs, where it follows the NC one).
    let epoch = match op.owned_epoch() {
        Some(old) if old >= epoch => old + 1,
        _ => epoch,
    };
    op.set_owned_potential(potential, epoch)
        .map_err(numerical)?;
    Ok(op.diagonal_static().iter().map(|v| v + v0).collect())
}

/// Generalized solve on local k block `k`, returned in the NC solution shape
/// (the S-metric Ritz pairs) with `S X`. Collective on the k communicator.
pub(super) fn solve<K: Collective>(
    kc: &K,
    uspp: &mut UsppState,
    k: usize,
    start: &ComplexMatrix,
    h_diag: &[f64],
    options: ref_davidson::Options,
) -> Result<(ref_davidson_complex::Solution, ComplexMatrix), ScfError> {
    let op = &mut uspp.ops[k];
    let s_diag = op.s_diag().to_vec();
    let g = ref_davidson_generalized::solve(kc, op, start, h_diag, &s_diag, options)
        .map_err(numerical)?;
    let sx =
        g.sx.ok_or_else(|| ScfError::Numerical("USPP: generalized solve returned no S X".into()))?;
    uspp.map_defect = uspp.map_defect.max(g.s_orthonormality_defect);
    if g.s_orthonormality_defect.is_nan() || g.s_orthonormality_defect > S_DEFECT_FAIL {
        return Err(ScfError::Numerical(format!(
            "USPP: S-orthonormality defect {:e} above {S_DEFECT_FAIL:e}",
            g.s_orthonormality_defect
        )));
    }
    Ok((
        ref_davidson_complex::Solution {
            eigenvalues: g.eigenvalues,
            eigenvectors: g.eigenvectors,
            hx: g.hx,
            converged: g.converged,
            ritz_changes_ha: g.ritz_changes_ha,
            ritz_values_ha: g.ritz_values_ha,
            band_thresholds_ha: g.band_thresholds_ha,
            record: g.record,
        },
        sx,
    ))
}

/// Step 3a: packed `becsum` contribution of local k block `k` for the
/// weights `w_n = f_n w_k` (fixed band order). Collective on the k
/// communicator (one projection reduction).
pub(super) fn becsum<K: Collective>(
    kc: &K,
    uspp: &mut UsppState,
    k: usize,
    x: &ComplexMatrix,
    weights: &[f64],
) -> Result<Vec<f64>, ScfError> {
    let projection = uspp.ops[k].projections(kc, x).map_err(numerical)?;
    let mut out = vec![0.; uspp.becsum_len()];
    accumulate_becsum(&projection, &uspp.channels, weights, &mut out).map_err(uspp_error)?;
    Ok(out)
}

/// Step 3b: the per-k contributions of channel `channel` summed in global k
/// order into its `becsum`, `n_aug` on the dense sphere added to the
/// channel's dense density planes (field layout). Collective.
pub(super) fn augment<'a, K: Collective>(
    state: &mut KStartState,
    comm: &K,
    channel: usize,
    contributions: impl Iterator<Item = &'a [f64]>,
    density: &mut [f64],
) -> Result<(), ScfError> {
    let len = state.uspp.as_deref().expect("USPP state").becsum_len();
    let mut total = vec![0.; len];
    for c in contributions {
        if c.len() != len {
            return Err(ScfError::InvalidInput("USPP: becsum contribution length"));
        }
        for (a, b) in total.iter_mut().zip(c) {
            *a += b;
        }
    }
    let coefficient_len = state.common.fields.reciprocal_indices().len();
    let uspp = state.uspp.as_deref_mut().expect("USPP state");
    if channel >= uspp.becsum.len() {
        return Err(ScfError::InvalidInput("USPP: channel index"));
    }
    uspp.becsum[channel] = unpack_blocks(&uspp.channels, &total).map_err(uspp_error)?;
    let mut local = vec![C::default(); uspp.slots.len()];
    uspp.tables
        .density(&uspp.becsum[channel], &mut local)
        .map_err(uspp_error)?;
    let mut coefficients = vec![C::default(); coefficient_len];
    for (&slot, &z) in uspp.slots.iter().zip(&local) {
        coefficients[slot] = z;
    }
    uspp.report.augmentation_charge = uspp
        .becsum
        .iter()
        .map(|b| uspp.augmentation_charge(b))
        .sum();
    let planes = state.common.fields.inverse(comm, &coefficients)?;
    if planes.len() != density.len() {
        return Err(ScfError::InvalidInput("USPP: augmentation planes layout"));
    }
    for (n, a) in density.iter_mut().zip(planes) {
        *n += a;
    }
    Ok(())
}

/// Close the map's certification record: the global largest S-orthonormality
/// defect of this map becomes the reported value; a PAW run takes the
/// one-centre ledger at the map's `rho_out` (every channel augmented).
/// Collective.
pub(super) fn finish_map<K: Collective>(
    state: &mut KStartState,
    comm: &K,
) -> Result<Option<crate::energy::PawEnergyLedger>, ScfError> {
    let uspp = state.uspp.as_deref_mut().expect("USPP state");
    let mut mine = vec![0.; comm.size()];
    mine[comm.rank()] = uspp.map_defect;
    let mut all = vec![0.; comm.size()];
    comm.tree_sum_f64(&mine, &mut all).map_err(numerical)?;
    uspp.report.max_s_orthonormality_defect = all.into_iter().fold(0., f64::max);
    match uspp.paw.as_mut() {
        Some(paw) => Ok(Some(paw.output(&uspp.becsum)?)),
        None => Ok(None),
    }
}
