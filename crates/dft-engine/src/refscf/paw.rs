//! PAW SCF layer on the ultrasoft machinery (USPP-S3; design
//! `docs/roadmap/uspp-paw-design.md` 7.3-7.5, ADR 0067 decision 8 and owner
//! decision 4).
//!
//! A PAW run is an ultrasoft run (`refscf::uspp`: overlap `S`, compensation
//! charges `Q_ij^L` of the dataset on the dense sphere, generalized Davidson)
//! plus the one-centre terms of every PAW atom, evaluated by
//! `dft_physics::paw::PawOneCenter` from the occupancies `rho_ij^{I,s}`:
//!
//! - couplings: `D^eff = D^0 + int V_eff Q + D^PAW[rho_in]`, `D^PAW = d Delta
//!   E / d rho` (installed by `uspp::update_couplings`);
//! - energy: `Delta E[rho_out] = sum_I (E_1^I - E~_1^I)` enters the direct
//!   functional; the band sum already holds `sum D^PAW[rho_in] rho_out`, so the
//!   band form subtracts it and Harris-Foulkes takes the first-order expansion
//!   at `rho_in` ([`crate::energy::PawEnergyLedger`], Lean L4);
//! - mixing: `rho_in` is the joint Broyden tail of the density vector (owner
//!   decision 4, the DFT+U pattern) or, with `PAW_MIX_MODE=lagged`, the
//!   previous map's `rho_out`.
//!
//! The dataset `core_energy` is reported in the ledger and is not part of the
//! total (an additive constant of all-electron energies; the convention is
//! checked against QE 7.6 on dev08). Every quantity here is replicated: the
//! occupancies are tree sums (the same bits on every rank), the one-centre
//! terms are evaluated by their owner ranks and gathered by exact copy in
//! atom order (PAW-SPEED 3, [`gather_records`]; the bits of the serial
//! evaluation for every rank count), and the mixing block is counted once
//! (metric weights on rank 0 only).
use crate::{Functional, energy::PawEnergyLedger, model::ScfError};
use dft_mpi::Collective;
use dft_physics::{
    data::Complex64 as C,
    hamiltonian::Species,
    paw::{AngularGrid, LebedevOrder, PawOneCenter, PawSphere, PawXc},
};
use dft_upf::PseudopotentialClass;
use std::sync::Arc;

/// Occupancy mixing mode (`PAW_MIX_MODE`, design 7.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PawMixing {
    /// `rho_ij` joins the density in one Broyden vector.
    #[default]
    Joint,
    /// Density-only mixing; `rho_in` = previous `rho_out` (A/B only).
    Lagged,
}
impl PawMixing {
    pub fn name(self) -> &'static str {
        match self {
            Self::Joint => "joint",
            Self::Lagged => "lagged",
        }
    }
    fn from_switch() -> Self {
        use dft_numerics::switches::{Id, choice};
        if choice(Id::PAW_MIX_MODE) == "lagged" {
            Self::Lagged
        } else {
            Self::Joint
        }
    }
}

/// Additive run record of a PAW SCF (results.json `paw`).
#[derive(Clone, Debug, PartialEq)]
pub struct PawReport {
    pub mixing: &'static str,
    pub lebedev_points: usize,
    pub functional: &'static str,
    /// Number of PAW atoms (the others carry no one-centre term).
    pub paw_atoms: usize,
    /// Length of the joint mixing block (zero when lagged).
    pub mixed_parameters: usize,
    /// Per-atom metric curvature (Ha), zero for non-PAW atoms.
    pub curvature_ha: Vec<f64>,
    /// Ledger of the delivered (last) map.
    pub ledger: Option<PawEnergyLedger>,
    /// `max ||rho_out - rho_in||_F` of every ordinary map.
    pub history: Vec<f64>,
    /// Post-convergence check: `max ||rho_out(verification) -
    /// rho_out(stopped)||_F` of the last verification attempt.
    pub verification_delta_rho: Option<f64>,
    /// `rho_out[s][atom]` of the delivered map (row-major; total occupancy
    /// when unpolarized). Engine record only, not written to results.json.
    pub rho_out: Vec<Vec<Vec<f64>>>,
}

fn paw_error(e: impl std::fmt::Display) -> ScfError {
    ScfError::Numerical(format!("PAW: {e}"))
}

/// One-centre state of a PAW run (`None` without a PAW species).
pub struct PawState {
    /// Per atom (projector-table order); `None` for non-PAW atoms.
    centers: Vec<Option<Arc<PawOneCenter>>>,
    core_energy_ha: f64,
    channels: Vec<usize>,
    spins: usize,
    pub mixing: PawMixing,
    /// `rho_in[s][atom]`, row-major `n x n` (total occupancy when unpolarized).
    pub rho_in: Vec<Vec<Vec<f64>>>,
    /// `rho_out` of the last map (the occupancy the ledger was taken at).
    pub rho_out: Vec<Vec<Vec<f64>>>,
    /// `D^PAW[rho_in]` per spin and atom.
    d_in: Vec<Vec<Vec<f64>>>,
    /// `Delta E[rho_in]`.
    e_in: f64,
    /// Packed parameter weights (Ry) on every rank (replicated norms).
    weights_all: Vec<f64>,
    /// The same on rank 0, zeros elsewhere (metric block, counted once).
    pub(crate) weights: Vec<f64>,
    pub report: PawReport,
}

impl PawState {
    /// Collective-free: every rank builds the same state. `channels` is the
    /// projector channel count of every atom (the ultrasoft layout).
    pub(crate) fn new(
        species: &[Species<'_>],
        functional: Functional,
        spins: usize,
        channels: &[usize],
        rank: usize,
    ) -> Result<Option<Self>, ScfError> {
        if !species
            .iter()
            .any(|s| s.potential.class() == PseudopotentialClass::Paw)
        {
            return Ok(None);
        }
        let xc = match (functional, spins) {
            (Functional::LdaPz, 1) => PawXc::LdaPz,
            (Functional::LdaPz, _) => {
                return Err(ScfError::InvalidInput(
                    "PAW (S3): collinear spin with LDA-PZ is not supported by the one-centre XC (use PBE or LDA-PW)",
                ));
            }
            (Functional::LdaPw, _) => PawXc::LdaPw,
            (Functional::Pbe, _) => PawXc::Pbe,
        };
        let order = LebedevOrder::from_env().map_err(paw_error)?;
        let mut centers = Vec::new();
        let mut core_energy_ha = 0.;
        let mut start: Vec<Vec<f64>> = Vec::new();
        for s in species {
            let paw = s.potential.class() == PseudopotentialClass::Paw;
            let (center, occupancy) = if paw {
                let sphere = PawSphere::from_upf(s.potential).map_err(paw_error)?;
                let center = Arc::new(
                    PawOneCenter::new(&sphere, xc, AngularGrid::lebedev(order))
                        .map_err(paw_error)?,
                );
                // Atomic start: the dataset occupations spread evenly over m.
                let occupations = &s
                    .potential
                    .paw()
                    .ok_or_else(|| paw_error("dataset without PP_PAW"))?
                    .occupations;
                let nb = center.channel_count();
                let mut rho = vec![0.; nb * nb];
                for (i, &(a, l, _)) in center.channels().iter().enumerate() {
                    rho[i * nb + i] = occupations[a] / (2 * l + 1) as f64;
                }
                (Some(center), rho)
            } else {
                let nb: usize = s.potential.projectors().iter().map(|p| 2 * p.l() + 1).sum();
                (None, vec![0.; nb * nb])
            };
            let core = if paw {
                s.potential
                    .paw()
                    .and_then(|p| p.core_energy_ha)
                    .unwrap_or(0.)
            } else {
                0.
            };
            for _ in s.positions_bohr {
                centers.push(center.clone());
                start.push(occupancy.clone());
                core_energy_ha += core;
            }
        }
        if centers.len() != channels.len()
            || centers
                .iter()
                .zip(channels)
                .any(|(c, &n)| c.as_ref().is_some_and(|c| c.channel_count() != n))
        {
            return Err(ScfError::InvalidInput(
                "PAW: one-centre channels and projector atoms disagree",
            ));
        }
        let split = if spins == 2 { 0.5 } else { 1. };
        let rho_in: Vec<Vec<Vec<f64>>> = (0..spins)
            .map(|_| {
                start
                    .iter()
                    .map(|r| r.iter().map(|v| split * v).collect())
                    .collect()
            })
            .collect();
        // Metric curvature of each PAW atom: the largest diagonal element of
        // the all-electron one-centre Hartree Hessian, K_(ii,ii) =
        // 2 E_H^AE[rho = e_ii] (positive; the Hartree energy is a positive
        // quadratic form of the valence occupancy).
        let mut curvature_ha = vec![0.; centers.len()];
        let mut cache: Vec<(*const PawOneCenter, f64)> = Vec::new();
        for (atom, center) in centers.iter().enumerate() {
            let Some(c) = center else { continue };
            let key = Arc::as_ptr(c);
            if let Some(&(_, k)) = cache.iter().find(|(p, _)| *p == key) {
                curvature_ha[atom] = k;
                continue;
            }
            let nb = c.channel_count();
            let mut k = 0_f64;
            for i in 0..nb {
                let mut e = vec![0.; nb * nb];
                e[i * nb + i] = 1.;
                // Hartree only (PAW-SPEED 2c): the bits of the full
                // evaluation's `hartree_ae_ha`, without the XC quadrature.
                let (ae, _) = c.hartree_energies(&[e]).map_err(paw_error)?;
                k = k.max(2. * ae);
            }
            if !(k.is_finite() && k > 0.) {
                return Err(paw_error("non-positive one-centre Hartree curvature"));
            }
            cache.push((key, k));
            curvature_ha[atom] = k;
        }
        let mut weights_all = Vec::new();
        for _ in 0..spins {
            for (atom, center) in centers.iter().enumerate() {
                if center.is_none() {
                    continue;
                }
                let n = channels[atom];
                let w = 2. * curvature_ha[atom];
                for i in 0..n {
                    for j in i..n {
                        weights_all.push(if i == j { w } else { 2. * w });
                    }
                }
            }
        }
        let mixing = PawMixing::from_switch();
        let weights = if rank == 0 {
            weights_all.clone()
        } else {
            vec![0.; weights_all.len()]
        };
        let paw_atoms = centers.iter().filter(|c| c.is_some()).count();
        let d_in = rho_in
            .iter()
            .map(|s| s.iter().map(|r| vec![0.; r.len()]).collect())
            .collect();
        Ok(Some(Self {
            report: PawReport {
                mixing: mixing.name(),
                lebedev_points: order.points(),
                functional: functional.name(),
                paw_atoms,
                mixed_parameters: if mixing == PawMixing::Joint {
                    weights_all.len()
                } else {
                    0
                },
                curvature_ha,
                ledger: None,
                history: Vec::new(),
                verification_delta_rho: None,
                rho_out: Vec::new(),
            },
            centers,
            core_energy_ha,
            channels: channels.to_vec(),
            spins,
            mixing,
            rho_out: rho_in.clone(),
            rho_in,
            d_in,
            e_in: 0.,
            weights_all,
            weights,
        }))
    }
    pub fn spins(&self) -> usize {
        self.spins
    }
    /// Joint mixing block length (zero when lagged).
    pub fn mixed_parameters(&self) -> usize {
        if self.mixing == PawMixing::Joint {
            self.weights_all.len()
        } else {
            0
        }
    }
    /// Evaluate the one-centre terms at `rho_in`: `D^PAW[rho_in]` and
    /// `Delta E[rho_in]` for this map.
    /// Collective over `comm`.
    pub(crate) fn prepare<K: Collective + ?Sized>(&mut self, comm: &K) -> Result<(), ScfError> {
        let (e, d) = self.evaluate(comm, &self.rho_in, true)?;
        self.e_in = e.2;
        self.d_in = d;
        Ok(())
    }
    /// `D^PAW` of spin `s` and atom `atom` at `rho_in` (zero for non-PAW atoms).
    pub(crate) fn d_paw(&self, s: usize, atom: usize) -> &[f64] {
        &self.d_in[s][atom]
    }
    /// One atom: `(Delta E_H, Delta E_xc, D[s])`; `D` symmetrized, empty
    /// without `derivatives` (PAW-SPEED 2: energy only, the same bits).
    #[allow(clippy::type_complexity)]
    fn evaluate_atom(
        &self,
        center: &PawOneCenter,
        atom: usize,
        rho: &[Vec<Vec<f64>>],
        derivatives: bool,
    ) -> Result<(f64, f64, Vec<Vec<f64>>), ScfError> {
        let blocks: Vec<Vec<f64>> = (0..self.spins).map(|s| rho[s][atom].clone()).collect();
        let clock = one_centre_clock();
        if !derivatives {
            let r = center.evaluate_energy(&blocks).map_err(paw_error)?;
            one_centre_count(1, clock);
            return Ok((r.energy_hartree_ha, r.energy_xc_ha, Vec::new()));
        }
        let r = center.evaluate(&blocks).map_err(paw_error)?;
        one_centre_count(0, clock);
        // The derivative is symmetric in exact arithmetic; the operator
        // blocks must be exactly symmetric (the generalized operator checks
        // it), so the rounding-level asymmetry is averaged out.
        let n = self.channels[atom];
        let mut d = r.d_paw_per_spin;
        for ds in &mut d {
            for i in 0..n {
                for j in 0..i {
                    let z = 0.5 * (ds[i * n + j] + ds[j * n + i]);
                    ds[i * n + j] = z;
                    ds[j * n + i] = z;
                }
            }
        }
        Ok((r.energy_hartree_ha, r.energy_xc_ha, d))
    }
    /// `((Delta E_H, Delta E_xc, Delta E), D[s][atom])` at `rho`; `D` is
    /// empty with `derivatives = false` (energy only). Collective over
    /// `comm`: the per-atom records `[Delta E_H, Delta E_xc, D]` come from
    /// [`gather_records`] (PAW-SPEED 3; owner per `PAW_ONE_CENTRE_RANKS`) and
    /// are summed in atom order on every rank, so the result has the bits of
    /// the serial evaluation for every rank count and mode.
    #[allow(clippy::type_complexity)]
    fn evaluate<K: Collective + ?Sized>(
        &self,
        comm: &K,
        rho: &[Vec<Vec<f64>>],
        derivatives: bool,
    ) -> Result<((f64, f64, f64), Vec<Vec<Vec<f64>>>), ScfError> {
        if rho.len() != self.spins || rho.iter().any(|s| s.len() != self.centers.len()) {
            return Err(ScfError::InvalidInput("PAW: occupancy layout"));
        }
        let paw: Vec<usize> = (0..self.centers.len())
            .filter(|&a| self.centers[a].is_some())
            .collect();
        let payload = |atom: usize| {
            let n = self.channels[atom];
            2 + if derivatives { self.spins * n * n } else { 0 }
        };
        let records = gather_records(comm, OneCentreRanks::from_switch(), &paw, payload, |atom| {
            let center = self.centers[atom].as_deref().expect("PAW atom");
            let (eh, ex, d) = self.evaluate_atom(center, atom, rho, derivatives)?;
            let mut r = Vec::with_capacity(payload(atom));
            r.extend([eh, ex]);
            for ds in d {
                r.extend(ds);
            }
            Ok(r)
        })?;
        let mut d: Vec<Vec<Vec<f64>>> = if derivatives {
            (0..self.spins)
                .map(|_| self.channels.iter().map(|n| vec![0.; n * n]).collect())
                .collect()
        } else {
            Vec::new()
        };
        let (mut eh, mut ex) = (0., 0.);
        for (&atom, r) in paw.iter().zip(&records) {
            eh += r[0];
            ex += r[1];
            if derivatives {
                let nn = self.channels[atom] * self.channels[atom];
                for (s, ds) in d.iter_mut().enumerate() {
                    ds[atom] = r[2 + s * nn..2 + (s + 1) * nn].to_vec();
                }
            }
        }
        if !(eh.is_finite() && ex.is_finite()) {
            return Err(ScfError::NonFinite);
        }
        Ok(((eh, ex, eh + ex), d))
    }
    /// The map's ledger at `rho_out` against the prepared `rho_in`.
    /// Collective over `comm`.
    pub(crate) fn output<K: Collective + ?Sized>(
        &mut self,
        comm: &K,
        rho_out: &[Vec<Vec<f64>>],
    ) -> Result<PawEnergyLedger, ScfError> {
        // Energy only: the ledger's derivative is the input `D^PAW[rho_in]`
        // (Lean L4 f); `PAW_OUTPUT_EVALUATION=full` restores the full
        // evaluation (D discarded) for A/B.
        let full =
            dft_numerics::switches::choice(dft_numerics::switches::Id::PAW_OUTPUT_EVALUATION)
                == "full";
        let ((eh, ex, e), _) = self.evaluate(comm, rho_out, full)?;
        let mut band = 0.;
        let mut input_band = 0.;
        // Spin then atom order (fixed summation order on every rank).
        for ((d, o), i) in self
            .d_in
            .iter()
            .flatten()
            .zip(rho_out.iter().flatten())
            .zip(self.rho_in.iter().flatten())
        {
            for ((d, o), i) in d.iter().zip(o).zip(i) {
                band += d * o;
                input_band += d * i;
            }
        }
        let ledger = PawEnergyLedger {
            one_center_hartree_ha: eh,
            one_center_xc_ha: ex,
            one_center_total_ha: e,
            core_energy_ha: self.core_energy_ha,
            double_counting_ha: band,
            input_energy_ha: self.e_in,
            input_double_counting_ha: input_band,
            bregman_remainder_ha: e - self.e_in - (band - input_band),
            max_frobenius_delta_rho: max_frobenius(rho_out, &self.rho_in),
        };
        self.report.ledger = Some(ledger.clone());
        self.rho_out = rho_out.to_vec();
        Ok(ledger)
    }
    /// Append the packed independent entries (`i <= j`, spin then PAW atom)
    /// of `rho` to a mixing vector (joint mode only).
    pub(crate) fn append(&self, rho: &[Vec<Vec<f64>>], x: &mut Vec<C>) {
        if self.mixed_parameters() == 0 {
            return;
        }
        x.reserve(self.weights_all.len());
        self.for_each_packed(|s, atom, i, j| {
            let n = self.channels[atom];
            x.push(C::new(rho[s][atom][i * n + j], 0.));
        });
    }
    fn for_each_packed(&self, mut f: impl FnMut(usize, usize, usize, usize)) {
        for s in 0..self.spins {
            for (atom, center) in self.centers.iter().enumerate() {
                if center.is_none() {
                    continue;
                }
                let n = self.channels[atom];
                for i in 0..n {
                    for j in i..n {
                        f(s, atom, i, j);
                    }
                }
            }
        }
    }
    /// Squared occupancy residual in the block metric (Ry), replicated.
    pub(crate) fn residual_norm(&self, a: &[Vec<Vec<f64>>], b: &[Vec<Vec<f64>>]) -> f64 {
        let mut total = 0.;
        let mut p = 0;
        self.for_each_packed(|s, atom, i, j| {
            let n = self.channels[atom];
            let d = a[s][atom][i * n + j] - b[s][atom][i * n + j];
            total += self.weights_all[p] * d * d;
            p += 1;
        });
        total
    }
    /// Next `rho_in`: the joint tail (symmetric unpack) or `rho_out` (lagged),
    /// moved toward the current `rho_in` by the common feasibility fraction.
    pub(crate) fn advance(
        &mut self,
        tail: Option<&[C]>,
        rho_out: &[Vec<Vec<f64>>],
        fraction: f64,
    ) -> Result<(), ScfError> {
        let mut next = match tail {
            Some(t) if self.mixed_parameters() > 0 => {
                if t.len() != self.weights_all.len() {
                    return Err(ScfError::InvalidInput("PAW: mixing tail length"));
                }
                let mut next = self.rho_in.clone();
                let mut p = 0;
                let channels = self.channels.clone();
                self.for_each_packed(|s, atom, i, j| {
                    let n = channels[atom];
                    next[s][atom][i * n + j] = t[p].re;
                    next[s][atom][j * n + i] = t[p].re;
                    p += 1;
                });
                next
            }
            _ => rho_out.to_vec(),
        };
        if fraction < 1. {
            for (a, b) in next.iter_mut().flatten().zip(self.rho_in.iter().flatten()) {
                for (a, b) in a.iter_mut().zip(b) {
                    *a = b + fraction * (*a - b);
                }
            }
        }
        self.rho_in = next;
        Ok(())
    }
}

/// Phase-profile clock of one atom evaluation: `None` unless the profile
/// mirror is on (profile off: one relaxed load, no clock read).
fn one_centre_clock() -> Option<std::time::Instant> {
    use dft_numerics::stage_clock;
    if stage_clock::local::enabled() {
        stage_clock::start()
    } else {
        None
    }
}
/// Count one atom evaluation (`kind` 0 full, 1 energy-only) in the profile.
fn one_centre_count(kind: usize, clock: Option<std::time::Instant>) {
    use dft_numerics::stage_clock::{self, local};
    local::add(local::PAW_ONE_CENTRE + kind, stage_clock::elapsed_ns(clock));
}

/// Who evaluates the PAW one-centre terms of a multi-rank run (PAW-SPEED 3,
/// switch `PAW_ONE_CENTRE_RANKS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OneCentreRanks {
    /// Contiguous blocks of the atom order over the ranks (`block_counts`).
    Distribute,
    /// Rank 0 evaluates every atom; the others receive the records.
    Root,
    /// Every rank evaluates every atom (before PAW-SPEED 3).
    Replicate,
}
impl OneCentreRanks {
    fn from_switch() -> Self {
        use dft_numerics::switches::{Id, choice};
        match choice(Id::PAW_ONE_CENTRE_RANKS) {
            "root" => Self::Root,
            "replicate" => Self::Replicate,
            _ => Self::Distribute,
        }
    }
}

/// Evaluate `items` (in this order) on their owner ranks and give every rank
/// the payload of every item in item order, by exact copy (allgatherv). Item
/// `i` has `payload(i)` words; `eval(i)` runs only on its owner. Collective
/// over `comm` unless the mode is `Replicate` or the communicator has one
/// rank (then every item is evaluated here, the earlier behaviour). Failures
/// reach every rank: each record carries a status word, the gather always
/// completes, the owner returns its own error and every other rank a named
/// error for the first failed item, so no rank waits in a later collective.
pub(crate) fn gather_records<K: Collective + ?Sized>(
    comm: &K,
    mode: OneCentreRanks,
    items: &[usize],
    payload: impl Fn(usize) -> usize,
    mut eval: impl FnMut(usize) -> Result<Vec<f64>, ScfError>,
) -> Result<Vec<Vec<f64>>, ScfError> {
    let size = comm.size();
    if size == 1 || mode == OneCentreRanks::Replicate {
        return items.iter().map(|&i| eval(i)).collect();
    }
    let counts = match mode {
        OneCentreRanks::Root => {
            let mut c = vec![0; size];
            c[0] = items.len();
            c
        }
        _ => dft_mpi::block_counts(items.len(), size),
    };
    let rank = comm.rank();
    let first: usize = counts[..rank].iter().sum();
    let mine = &items[first..first + counts[rank]];
    let mut local = Vec::with_capacity(mine.iter().map(|&i| 1 + payload(i)).sum());
    let mut failure = None;
    for &i in mine {
        let n = payload(i);
        let outcome = eval(i).and_then(|r| {
            if r.len() == n {
                Ok(r)
            } else {
                Err(ScfError::InvalidInput("PAW: one-centre record length"))
            }
        });
        match outcome {
            Ok(r) => {
                local.push(0.);
                local.extend(r);
            }
            Err(e) => {
                if failure.is_none() {
                    failure = Some(e);
                }
                local.push(1.);
                local.resize(local.len() + n, 0.);
            }
        }
    }
    let mut words = Vec::with_capacity(size);
    let mut at = 0;
    for &c in &counts {
        words.push(items[at..at + c].iter().map(|&i| 1 + payload(i)).sum());
        at += c;
    }
    let mut all = vec![0.; words.iter().sum()];
    comm.allgatherv_f64(&local, &words, &mut all)
        .map_err(paw_error)?;
    if let Some(e) = failure {
        return Err(e);
    }
    let mut out = Vec::with_capacity(items.len());
    let mut at = 0;
    for &i in items {
        let n = payload(i);
        if all[at] != 0. {
            return Err(ScfError::Numerical(format!(
                "PAW: one-centre evaluation of atom {i} failed on another rank"
            )));
        }
        out.push(all[at + 1..at + 1 + n].to_vec());
        at += 1 + n;
    }
    Ok(out)
}

/// Largest `||a - b||_F` over (spin, atom) blocks.
pub fn max_frobenius(a: &[Vec<Vec<f64>>], b: &[Vec<Vec<f64>>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| {
            x.iter()
                .zip(y)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0., f64::max)
}

/// The PAW state of a k start (`None` on NC and ultrasoft-only runs).
pub(crate) fn of(state: &crate::refstart::KStartState) -> Option<&PawState> {
    state.uspp.as_deref().and_then(|u| u.paw.as_ref())
}
pub(crate) fn of_mut(state: &mut crate::refstart::KStartState) -> Option<&mut PawState> {
    state.uspp.as_deref_mut().and_then(|u| u.paw.as_mut())
}
impl PawState {
    /// Write the packed independent entries of `rho` into a fixed-length
    /// tail (joint mode; `out.len() == mixed_parameters()`).
    pub(crate) fn pack_into(&self, rho: &[Vec<Vec<f64>>], out: &mut [C]) -> Result<(), ScfError> {
        if out.len() != self.mixed_parameters() {
            return Err(ScfError::InvalidInput("PAW: mixing tail length"));
        }
        let mut packed = Vec::with_capacity(out.len());
        self.append(rho, &mut packed);
        out.copy_from_slice(&packed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const ITEMS: [usize; 5] = [0, 2, 3, 5, 7];
    fn payload(i: usize) -> usize {
        i + 2
    }
    fn record(i: usize) -> Vec<f64> {
        (0..payload(i))
            .map(|k| (10 * i + k) as f64 + 0.125)
            .collect()
    }

    #[test]
    fn gather_records_gives_every_rank_the_serial_records() {
        let serial = gather_records(
            &crate::refscf::metric::Serial,
            OneCentreRanks::Distribute,
            &ITEMS,
            payload,
            |i| Ok(record(i)),
        )
        .unwrap();
        for mode in [
            OneCentreRanks::Distribute,
            OneCentreRanks::Root,
            OneCentreRanks::Replicate,
        ] {
            for ranks in [1, 2, 3, 4, 8] {
                let out = dft_mpi::simulate(ranks, |comm| {
                    let calls = Cell::new(0);
                    let r = gather_records(comm, mode, &ITEMS, payload, |i| {
                        calls.set(calls.get() + 1);
                        Ok(record(i))
                    })
                    .unwrap();
                    (r, calls.get())
                });
                let total: usize = out.iter().map(|o| o.1).sum();
                let expected = if mode == OneCentreRanks::Replicate || ranks == 1 {
                    ranks * ITEMS.len()
                } else {
                    ITEMS.len()
                };
                assert_eq!(total, expected, "{mode:?} ranks {ranks}: evaluations");
                for (r, _) in &out {
                    assert_eq!(r, &serial, "{mode:?} ranks {ranks}");
                }
            }
        }
    }

    #[test]
    fn gather_records_propagates_a_failure_on_one_rank_to_every_rank() {
        // Item 5 is the fourth item: block_counts(5, 4) = [2, 1, 1, 1] puts it
        // on rank 2 alone (Distribute); Root puts it on rank 0.
        for (mode, owner) in [(OneCentreRanks::Distribute, 2), (OneCentreRanks::Root, 0)] {
            let out = dft_mpi::simulate(4, |comm| {
                gather_records(comm, mode, &ITEMS, payload, |i| {
                    if i == 5 {
                        Err(ScfError::NonFinite)
                    } else {
                        Ok(record(i))
                    }
                })
                .map_err(|e| e.to_string())
            });
            for (rank, r) in out.iter().enumerate() {
                let e = r.as_ref().expect_err("every rank fails");
                if rank == owner {
                    assert_eq!(e, &ScfError::NonFinite.to_string(), "{mode:?}");
                } else {
                    assert!(e.contains("atom 5 failed on another rank"), "{mode:?}: {e}");
                }
            }
            // A wrong record length is a failure of its owner, not a hang.
            let out = dft_mpi::simulate(3, |comm| {
                gather_records(comm, mode, &ITEMS, payload, |i| {
                    Ok(if i == 7 { vec![0.; 1] } else { record(i) })
                })
                .is_err()
            });
            assert!(out.iter().all(|&failed| failed), "{mode:?}");
        }
    }
}
