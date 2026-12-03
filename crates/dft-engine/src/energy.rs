//! Direct orbital functional and input-density Harris-Foulkes audit, in Ha.
use crate::{Functional, ScfError};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::Cell;
use dft_physics::{data::*, hamiltonian::NonlocalOperator, hartree, kinetic, xc};

#[derive(Clone, Debug)]
pub struct EnergyAudit {
    pub xc_floor: Option<XcFloorAudit>,
    /// Explicit audit-only core contribution; XC energy includes core, all band
    /// double counting excludes it. None preserves the legacy model/ledger.
    pub nlcc: Option<CoreXcLedger>,
    /// Implicit continuum solvation energy ledger (ADR 0061). `None` preserves
    /// bit-identical pure-PW summation.
    pub solvation: Option<SolvationEnergyLedger>,
    /// Electrostatic QM/MM and/or DFT-CES(2) embedding energy ledger (ADR 0064).
    /// `None` preserves bit-identical pure-PW summation.
    pub embedding: Option<dft_physics::embedding::EmbeddingEnergyLedger>,
    /// DFT+U (Dudarev) ledger of the map (ADR 0066): `E_U[n_out]` enters the
    /// total; band form and Harris-Foulkes carry their Hubbard parts and
    /// `|R_U|` is in the bound. `None` keeps every sum bit-identical.
    pub hubbard: Option<HubbardEnergyLedger>,
    /// PAW one-centre ledger of the map (USPP-S3, design 7.3 item 4):
    /// `Delta E_PAW[rho_out]` enters the total; band form and Harris-Foulkes
    /// carry their PAW parts and the Bregman remainder is in the bound.
    /// `None` (NC and USPP) keeps every sum bit-identical.
    pub paw: Option<PawEnergyLedger>,
    pub kinetic: f64,
    pub local: f64,
    pub local_zero_mode: f64,
    pub nonlocal: f64,
    pub hartree: f64,
    pub xc: f64,
    pub ewald: f64,
    pub band_sum: f64,
    /// Integral n_out (V_H[n_in]+V_xc[n_in]) d^3r.
    pub double_counting: f64,
    /// E_band - double_counting + E_H[n_out] + E_xc[n_out] + E_ewald (+ E_solv[n_out]).
    pub band_form: f64,
    pub harris_foulkes: f64,
    /// Bound using exact Hartree remainder, absolute XC remainder, and
    /// sum f_b ||H c_b-eps_b c_b|| (normalized orbitals).
    pub functional_difference_bound: f64,
}
/// Hubbard energy ledger of one map (Ha; design 6.2).
#[derive(Clone, Debug, PartialEq)]
pub struct HubbardEnergyLedger {
    /// `E_U[n_out]` (enters the direct functional).
    pub energy_ha: f64,
    pub per_block_ha: Vec<f64>,
    /// `Re Tr[V(n_in) n_out]` (inside the band sum).
    pub band_term_ha: f64,
    /// `E_U[n_in]` and `Re Tr[V(n_in) n_in]` (Harris-Foulkes part).
    pub input_energy_ha: f64,
    pub input_band_term_ha: f64,
    /// `R_U = -(U/2) ||n_out - n_in||_F^2` (exact functional difference).
    pub remainder_ha: f64,
    pub max_abs_delta_n: f64,
}
/// PAW one-centre energy ledger of one map (Ha; design 7.3 item 4, Lean L4).
///
/// `rho_in` is the occupancy the map's `D^PAW` was evaluated at (the mixed
/// one in joint mode, the previous output when lagged), `rho_out` the map's
/// own `rho_ij^{I,s}`. `Delta E = sum_I (E_1^I - E~_1^I)` (Hartree + XC).
#[derive(Clone, Debug, PartialEq)]
pub struct PawEnergyLedger {
    /// `sum_I (E_H[n1] - E_H[n~1])` at `rho_out`.
    pub one_center_hartree_ha: f64,
    /// `sum_I (E_xc[n1 + n_c] - E_xc[n~1 + n~_c])` at `rho_out`.
    pub one_center_xc_ha: f64,
    /// `Delta E[rho_out]` (enters the direct functional and the total).
    pub one_center_total_ha: f64,
    /// `sum_I core_energy^I` of the datasets: an additive constant reported
    /// for all-electron comparisons, NOT part of `total_hartree()`.
    pub core_energy_ha: f64,
    /// `sum D^PAW[rho_in] rho_out` (inside the band sum).
    pub double_counting_ha: f64,
    /// `Delta E[rho_in]` and `sum D^PAW[rho_in] rho_in` (Harris-Foulkes part).
    pub input_energy_ha: f64,
    pub input_double_counting_ha: f64,
    /// `Delta E[rho_out] - Delta E[rho_in] - sum D^PAW[rho_in] (rho_out -
    /// rho_in)` (second order in `rho_out - rho_in`).
    pub bregman_remainder_ha: f64,
    /// Largest `||rho_out - rho_in||_F` over (spin, atom) blocks.
    pub max_frobenius_delta_rho: f64,
}
impl PawEnergyLedger {
    /// Add the PAW parts to a map's audit (band form only when finite: lean
    /// maps fill it later through [`Self::complete_band_form`]).
    pub fn patch(&self, e: &mut EnergyAudit) {
        if e.band_form.is_finite() {
            e.band_form += self.one_center_total_ha - self.double_counting_ha;
        }
        e.harris_foulkes += self.input_energy_ha - self.input_double_counting_ha;
        if e.functional_difference_bound.is_finite() {
            e.functional_difference_bound += self.bregman_remainder_ha.abs();
        }
        e.paw = Some(self.clone());
    }
    /// The PAW part of a band form and bound assembled after `patch`.
    pub fn complete_band_form(&self, e: &mut EnergyAudit) {
        e.band_form += self.one_center_total_ha - self.double_counting_ha;
        e.functional_difference_bound += self.bregman_remainder_ha.abs();
    }
}
/// Implicit continuum solvation energy breakdown and inner-solver telemetry (ADR 0061).
#[derive(Clone, Debug, PartialEq)]
pub struct SolvationEnergyLedger {
    pub electrostatic_ha: f64,
    pub background_correction_ha: f64,
    pub cavitation_ha: f64,
    pub total_ha: f64,
    pub potential_integral_ha: f64,
    pub iterations: usize,
    pub relative_residual: f64,
    pub fft_count: usize,
}
/// B2 consistency report at the final state: the nonlocal energy from the
/// band-sum identity against the explicit audit on the same orbitals (Ha).
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyIdentityCheck {
    pub identity_nonlocal_ha: f64,
    pub audit_nonlocal_ha: f64,
    /// identity minus audit; also the change of the total energy.
    pub difference_ha: f64,
}
#[derive(Clone, Debug)]
pub struct XcFloorAudit {
    pub density_floor: f64,
    pub input_negative_charge: f64,
    pub output_negative_charge: f64,
}
#[derive(Clone, Debug)]
pub struct CoreXcLedger {
    pub core_electrons: f64,
    pub core_potential_integral_ha: f64,
    pub valence_potential_integral_ha: f64,
}
pub(crate) fn core_ledger(
    core: Option<&Array3<f64>>,
    valence: &Array3<f64>,
    x: &xc::XcGrid,
    volume: f64,
) -> Option<CoreXcLedger> {
    core.map(|core| {
        let weight = volume / valence.len() as f64;
        CoreXcLedger {
            core_electrons: core.sum() * weight,
            core_potential_integral_ha: weight
                * core
                    .iter()
                    .zip(&x.potential)
                    .map(|(c, v)| c * v)
                    .sum::<f64>(),
            valence_potential_integral_ha: x.potential_integral.0,
        }
    })
}
impl EnergyAudit {
    pub fn total_hartree(&self) -> f64 {
        let mut total =
            self.kinetic + self.local + self.nonlocal + self.hartree + self.xc + self.ewald;
        if let Some(s) = &self.solvation {
            total += s.total_ha;
        }
        if let Some(e) = &self.embedding {
            total += e.total_ha;
        }
        if let Some(h) = &self.hubbard {
            total += h.energy_ha;
        }
        if let Some(p) = &self.paw {
            total += p.one_center_total_ha;
        }
        total
    }
    pub fn total_rydberg(&self) -> f64 {
        2.0 * self.total_hartree()
    }
}

/// Full-grid Parseval integral, including G=0, with the production FFT convention.
pub fn local_energy(
    n: &Array3<f64>,
    ionic_g: &Array3<Complex64>,
    volume: f64,
    fft: &mut FftPlan3d,
) -> Result<f64, ScfError> {
    if n.shape() != ionic_g.shape() || !volume.is_finite() || volume <= 0.0 {
        return Err(ScfError::InvalidInput("local energy shape/volume"));
    }
    let mut ng = Array3::zeros(n.raw_dim());
    fft.to_reciprocal(&n.mapv(|n| Complex64::new(n, 0.0)), &mut ng)?;
    let e = volume
        * ng.iter()
            .zip(ionic_g)
            .map(|(n, v)| (n.conj() * v).re)
            .sum::<f64>();
    if !e.is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok(e)
}

#[cfg(feature = "strict-oracle")]
fn local_energy_reciprocal(
    ng: &Array3<Complex64>,
    ionic_g: &Array3<Complex64>,
    volume: f64,
) -> Result<f64, ScfError> {
    if ng.shape() != ionic_g.shape() || !volume.is_finite() || volume <= 0.0 {
        return Err(ScfError::InvalidInput("local energy shape/volume"));
    }
    let e = volume
        * ng.iter()
            .zip(ionic_g)
            .map(|(n, v)| (n.conj() * v).re)
            .sum::<f64>();
    if !e.is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok(e)
}

/// All orbitals are normalized in basis order. Input fields must be those used
/// for the supplied eigenpairs; output density must be built from these orbitals.
pub struct AuditInput<'a> {
    pub cell: &'a Cell,
    pub basis: &'a PlaneWaveBasis,
    pub grid: &'a FftGridSpec,
    pub ionic_g: &'a Array3<Complex64>,
    pub nonlocal: &'a NonlocalOperator,
    pub orbitals: &'a [Vec<Complex64>],
    pub occupations: &'a [f64],
    pub eigenvalues: &'a [f64],
    pub eigen_residuals: &'a [f64],
    pub input_density: &'a Array3<f64>,
    pub output_density: &'a Array3<f64>,
    pub input_hartree: &'a hartree::HartreeGrid,
    pub input_xc: &'a xc::XcGrid,
    pub ewald: f64,
}
/// Sum over plane waves of Re(conj(c) V_nl c) for every band; halves split
/// across the worker pool (bands are independent).
fn band_nonlocal(
    nonlocal: &NonlocalOperator,
    orbitals: &[Vec<Complex64>],
    out: &mut [f64],
) -> Result<(), ScfError> {
    match orbitals.len() {
        0 => Ok(()),
        1 => {
            let c = &orbitals[0];
            let mut v = vec![Complex64::default(); c.len()];
            nonlocal.apply(c, &mut v)?;
            out[0] = c.iter().zip(v).map(|(c, v)| (c.conj() * v).re).sum::<f64>();
            Ok(())
        }
        n => {
            let half = n / 2;
            let (left, right) = out.split_at_mut(half);
            let (ol, or) = orbitals.split_at(half);
            let (a, b) = dft_numerics::pool::WorkerPool::join(
                || band_nonlocal(nonlocal, ol, left),
                || band_nonlocal(nonlocal, or, right),
            );
            a?;
            b
        }
    }
}
/// Fast nonlocal audit energy: default ON since the user's adopt-what-improves rule
/// (2026-11-10; dev08 ledger SINGLE-NODE-AB1: energy within 6.3e-13 Ha, wall
/// better in all eight cells). The nonlocal energy comes from projections only,
/// for occupied bands only, blocks of bands sharing each pass over a projector
/// column. `BAANDI_NL_ENERGY=exact` restores the band-by-band operator application.
fn fast_nonlocal_energy() -> bool {
    // RUN-CONFIG: read from the run's configuration (thread scope or process),
    // not cached per process; called once per construction / step / audit.
    dft_numerics::switches::choice(dft_numerics::switches::Id::NL_ENERGY) != "exact"
}

fn expectation_tree(
    nonlocal: &NonlocalOperator,
    bands: &[&[Complex64]],
    out: &mut [f64],
) -> Result<(), ScfError> {
    const LEAF: usize = 8;
    if bands.len() <= LEAF {
        return Ok(nonlocal.expectation_values(bands, out)?);
    }
    let half = bands.len() / 2;
    let (left, right) = out.split_at_mut(half);
    let (bl, br) = bands.split_at(half);
    let (a, b) = dft_numerics::pool::WorkerPool::join(
        || expectation_tree(nonlocal, bl, left),
        || expectation_tree(nonlocal, br, right),
    );
    a?;
    b
}

/// Per-band Re<c|V_nl|c>. Unoccupied bands contribute exactly zero to the
/// occupation-weighted sum, so the fast path leaves their entry at zero.
fn band_nonlocal_partials(a: &AuditInput<'_>) -> Result<Vec<f64>, ScfError> {
    nonlocal_partials(a.nonlocal, a.orbitals, a.occupations)
}

fn nonlocal_partials(
    nonlocal: &NonlocalOperator,
    orbitals: &[Vec<Complex64>],
    occupations: &[f64],
) -> Result<Vec<f64>, ScfError> {
    let mut partial = vec![0.0; orbitals.len()];
    if fast_nonlocal_energy() {
        let selected: Vec<usize> = (0..orbitals.len())
            .filter(|&b| occupations[b] != 0.0)
            .collect();
        let bands: Vec<&[Complex64]> = selected.iter().map(|&b| orbitals[b].as_slice()).collect();
        let mut values = vec![0.0; bands.len()];
        expectation_tree(nonlocal, &bands, &mut values)?;
        for (&b, v) in selected.iter().zip(values) {
            partial[b] = v;
        }
    } else {
        band_nonlocal(nonlocal, orbitals, &mut partial)?;
    }
    Ok(partial)
}

/// Explicit occupation-weighted nonlocal energy sum_b f_b <c_b|V_nl|c_b> of one
/// k point, with exactly the arithmetic (and `BAANDI_NL_ENERGY` choice) of the
/// audit, so the result equals the audit's `nonlocal` field bit for bit.
#[cfg(feature = "strict-oracle")]
pub(crate) fn explicit_nonlocal_energy(
    nonlocal: &NonlocalOperator,
    orbitals: &[Vec<Complex64>],
    occupations: &[f64],
) -> Result<f64, ScfError> {
    if orbitals.len() != occupations.len() {
        return Err(ScfError::InvalidInput("energy dimensions"));
    }
    let partial = nonlocal_partials(nonlocal, orbitals, occupations)?;
    let mut sum = 0.0;
    for (s, f) in partial.iter().zip(occupations) {
        sum += f * s;
    }
    Ok(sum)
}

/// `BAANDI_ENERGY_IDENTITY=on` (B2, default off, bit-identical when off): in
/// non-final SCF iterations of the integer-occupation spin-unpolarized driver
/// the nonlocal energy comes from the band-sum identity
/// sum_b f_b eps_b = E_kin + E_nl + integral V_eff,in n_out (exact for
/// Rayleigh-quotient eigenvalues of H[V_in]) instead of projector work. The
/// total energy of such an iteration then equals the band-structure form
/// (`band_form`). The explicit audit stays at the certificate solve and the
/// final state.
#[cfg(feature = "strict-oracle")]
pub(crate) fn energy_identity_requested() -> bool {
    // RUN-CONFIG: read from the run's configuration (thread scope or process),
    // not cached per process; called once per construction / step / audit.
    dft_numerics::switches::on(dft_numerics::switches::Id::ENERGY_IDENTITY)
}

/// Replace the nonlocal term of a k-weighted audit by the band-sum identity
/// E_nl = sum f eps - E_kin - integral V_loc n_out - integral (V_H + V_xc)[n_in] n_out.
#[cfg(feature = "strict-oracle")]
pub(crate) fn apply_band_sum_identity(audit: &mut EnergyAudit) {
    audit.nonlocal = audit.band_sum - audit.kinetic - audit.local - audit.double_counting;
}
pub fn evaluate(a: AuditInput<'_>, fft: &mut FftPlan3d) -> Result<EnergyAudit, ScfError> {
    evaluate_with_functional(a, fft, Functional::LdaPz)
}
pub fn evaluate_with_functional(
    a: AuditInput<'_>,
    fft: &mut FftPlan3d,
    functional: Functional,
) -> Result<EnergyAudit, ScfError> {
    evaluate_with_core_xc(a, fft, functional, None, None)
}
pub(crate) fn evaluate_with_core_xc(
    a: AuditInput<'_>,
    fft: &mut FftPlan3d,
    functional: Functional,
    output_xc: Option<&xc::XcGrid>,
    core: Option<&Array3<f64>>,
) -> Result<EnergyAudit, ScfError> {
    let n = a.output_density;
    if a.orbitals.len() != a.occupations.len()
        || a.eigenvalues.len() != a.occupations.len()
        || a.eigen_residuals.len() != a.occupations.len()
        || n.shape() != a.grid.dims()
        || a.input_density.shape() != n.shape()
        || a.input_hartree.potential.shape() != n.shape()
        || a.input_xc.potential.shape() != n.shape()
    {
        return Err(ScfError::InvalidInput("energy dimensions"));
    }
    if a.eigenvalues.iter().any(|v| !v.is_finite())
        || a.eigen_residuals.iter().any(|r| !r.is_finite() || *r < 0.0)
        || !a.ewald.is_finite()
        || !a.input_hartree.energy.0.is_finite()
        || !a.input_xc.energy.0.is_finite()
        || !a.input_xc.potential_integral.0.is_finite()
    {
        return Err(ScfError::InvalidInput("invalid energy/eigenpair data"));
    }
    let volume = a.cell.volume_bohr3();
    let weight = volume / n.len() as f64;
    let h = hartree::evaluate(n, a.cell, fft)?;
    let owned_xc;
    let x = if let Some(x) = output_xc {
        x
    } else {
        owned_xc = functional.evaluate(n, a.cell, fft)?;
        &owned_xc
    };
    let kinetic = kinetic::energy(a.basis, a.orbitals, a.occupations)?.0;
    let local = local_energy(n, a.ionic_g, volume, fft)?;
    let charge = n.sum() * weight;
    // Per-band <c|V_nl|c> in parallel (each band's own arithmetic unchanged),
    // accumulated in ascending band order: bit-identical to the serial loop.
    let partial = band_nonlocal_partials(&a)?;
    let mut nonlocal = 0.0;
    for (s, f) in partial.iter().zip(a.occupations) {
        nonlocal += f * s;
    }
    let band_sum = a
        .eigenvalues
        .iter()
        .zip(a.occupations)
        .map(|(e, f)| e * f)
        .sum::<f64>();
    let double_counting = weight
        * n.iter()
            .zip(&a.input_hartree.potential)
            .zip(&a.input_xc.potential)
            .map(|((n, h), x)| n * (h.re + x))
            .sum::<f64>();
    let harris_foulkes = band_sum - a.input_hartree.energy.0 + a.input_xc.energy.0
        - a.input_xc.potential_integral.0
        + a.ewald;
    let band_form = band_sum - double_counting + h.energy.0 + x.energy.0 + a.ewald;
    // Exact discrete functional remainders apply to LDA and GGA alike.
    // No local-density Hessian or quadratic GGA bound is assumed.
    // Bregman remainders. Hartree is quadratic, so its remainder is >=0.
    let linear_h = weight
        * n.iter()
            .zip(a.input_density)
            .zip(&a.input_hartree.potential)
            .map(|((o, i), h)| (o - i) * h.re)
            .sum::<f64>();
    let linear_x = weight
        * n.iter()
            .zip(a.input_density)
            .zip(&a.input_xc.potential)
            .map(|((o, i), x)| (o - i) * x)
            .sum::<f64>();
    let rh = h.energy.0 - a.input_hartree.energy.0 - linear_h;
    let rx = x.energy.0 - a.input_xc.energy.0 - linear_x;
    let eig_bound = a
        .eigen_residuals
        .iter()
        .zip(a.occupations)
        .map(|(r, f)| r * f)
        .sum::<f64>();
    let audit = EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc: core_ledger(core, n, x, volume),
        solvation: None,
        embedding: None,
        kinetic,
        local,
        local_zero_mode: charge * a.ionic_g[[0, 0, 0]].re,
        nonlocal,
        hartree: h.energy.0,
        xc: x.energy.0,
        ewald: a.ewald,
        band_sum,
        double_counting,
        band_form,
        harris_foulkes,
        functional_difference_bound: rh.abs() + rx.abs() + eig_bound,
    };
    if [
        audit.total_hartree(),
        audit.band_sum,
        audit.double_counting,
        audit.band_form,
        audit.harris_foulkes,
        audit.functional_difference_bound,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(ScfError::NonFinite);
    }
    Ok(audit)
}

/// Common terms for one output density and the input fields that produced it.
/// Rebuild every iteration; never reuse across density/potential updates.
pub(crate) struct SharedAudit {
    local: f64,
    local_zero_mode: f64,
    hartree: f64,
    xc: f64,
    double_counting: f64,
    rh: f64,
    rx: f64,
    nlcc: Option<CoreXcLedger>,
}

#[cfg(feature = "strict-oracle")]
pub(crate) fn prepare_shared(
    a: &AuditInput<'_>,
    fft: &mut FftPlan3d,
    functional: Functional,
    output_xc: Option<&xc::XcGrid>,
    core: Option<&Array3<f64>>,
) -> Result<SharedAudit, ScfError> {
    let n = a.output_density;
    if a.orbitals.len() != a.occupations.len()
        || a.eigenvalues.len() != a.occupations.len()
        || a.eigen_residuals.len() != a.occupations.len()
        || n.shape() != a.grid.dims()
        || a.input_density.shape() != n.shape()
        || a.input_hartree.potential.shape() != n.shape()
        || a.input_xc.potential.shape() != n.shape()
    {
        return Err(ScfError::InvalidInput("energy dimensions"));
    }
    if a.eigenvalues.iter().any(|v| !v.is_finite())
        || a.eigen_residuals.iter().any(|r| !r.is_finite() || *r < 0.0)
        || !a.ewald.is_finite()
        || !a.input_hartree.energy.0.is_finite()
        || !a.input_xc.energy.0.is_finite()
        || !a.input_xc.potential_integral.0.is_finite()
    {
        return Err(ScfError::InvalidInput("invalid energy/eigenpair data"));
    }
    let volume = a.cell.volume_bohr3();
    let weight = volume / n.len() as f64;
    let (h, ng) = hartree::energy_and_density_reciprocal(n, a.cell, fft)?;
    let owned_xc;
    let x = if let Some(x) = output_xc {
        x
    } else {
        owned_xc = functional.evaluate(n, a.cell, fft)?;
        &owned_xc
    };
    // Hartree clamps tiny negative values; the old local integral does not.
    // Retain its raw-density FFT whenever the clamp changes any input bit.
    let local = if n.iter().any(|v| v.to_bits() != v.max(0.0).to_bits()) {
        local_energy(n, a.ionic_g, volume, fft)?
    } else {
        local_energy_reciprocal(&ng, a.ionic_g, volume)?
    };
    let charge = n.sum() * weight;
    let double_counting = weight
        * n.iter()
            .zip(&a.input_hartree.potential)
            .zip(&a.input_xc.potential)
            .map(|((n, h), x)| n * (h.re + x))
            .sum::<f64>();
    // Exact discrete functional remainders apply to LDA and GGA alike.
    // No local-density Hessian or quadratic GGA bound is assumed.
    // Bregman remainders. Hartree is quadratic, so its remainder is >=0.
    let linear_h = weight
        * n.iter()
            .zip(a.input_density)
            .zip(&a.input_hartree.potential)
            .map(|((o, i), h)| (o - i) * h.re)
            .sum::<f64>();
    let linear_x = weight
        * n.iter()
            .zip(a.input_density)
            .zip(&a.input_xc.potential)
            .map(|((o, i), x)| (o - i) * x)
            .sum::<f64>();
    let rh = h.0 - a.input_hartree.energy.0 - linear_h;
    let rx = x.energy.0 - a.input_xc.energy.0 - linear_x;
    Ok(SharedAudit {
        local,
        local_zero_mode: charge * a.ionic_g[[0, 0, 0]].re,
        hartree: h.0,
        xc: x.energy.0,
        double_counting,
        rh,
        rx,
        nlcc: core_ledger(core, n, x, volume),
    })
}

impl SharedAudit {
    /// M2-GRID: the shared terms from the distributed grid stages
    /// (`grid_dist::GridPlan::audit`, in this order: local, charge, hartree,
    /// xc, double counting, rh, rx; no core density on that path, no kept
    /// full-grid coefficients).
    #[allow(dead_code)] // the test crates that include this file do not call it
    pub(crate) fn from_distributed(terms: [f64; 7], ionic_g0: f64) -> Self {
        let [local, charge, hartree, xc, double_counting, rh, rx] = terms;
        Self {
            local,
            local_zero_mode: charge * ionic_g0,
            hartree,
            xc,
            double_counting,
            rh,
            rx,
            nlcc: None,
        }
    }
}

#[allow(dead_code)] // exercised by tests/audit_shared_identity.rs
pub(crate) fn evaluate_shared(
    a: AuditInput<'_>,
    shared: &SharedAudit,
) -> Result<EnergyAudit, ScfError> {
    evaluate_shared_with(a, shared, true)
}

/// As `evaluate_shared`; without `explicit_nonlocal` the nonlocal term is left
/// at zero for `apply_band_sum_identity` on the k-weighted sum (no projector work).
pub(crate) fn evaluate_shared_with(
    a: AuditInput<'_>,
    shared: &SharedAudit,
    explicit_nonlocal: bool,
) -> Result<EnergyAudit, ScfError> {
    evaluate_shared_with_partials(a, shared, explicit_nonlocal, None)
}

/// As `evaluate_shared_with`; `partials` (NL-ENERGY-REAL) supplies per-band
/// <c|V_nl|c> computed on the real Gamma path for exactly these orbitals, used
/// in place of the projector sums (zero-occupation entries are ignored).
pub(crate) fn evaluate_shared_with_partials(
    a: AuditInput<'_>,
    shared: &SharedAudit,
    explicit_nonlocal: bool,
    partials: Option<&[f64]>,
) -> Result<EnergyAudit, ScfError> {
    evaluate_shared_with_kinetic(a, shared, explicit_nonlocal, partials, None)
}

/// As `evaluate_shared_with_partials`; `kinetic` (MPI-LAZY-ORBITALS) is the
/// kinetic energy (Ha) of these orbitals computed from distributed rows, used
/// in place of the plane-wave sum over `a.orbitals` (which then need only the
/// right count; their coefficients are not read).
pub(crate) fn evaluate_shared_with_kinetic(
    a: AuditInput<'_>,
    shared: &SharedAudit,
    explicit_nonlocal: bool,
    partials: Option<&[f64]>,
    kinetic: Option<f64>,
) -> Result<EnergyAudit, ScfError> {
    let n = a.output_density;
    // The densities are not read here either; two empty arrays mark densities
    // kept on the owned planes (M2-OWNED, `BAANDI_M2_LOCAL_DENSITY`).
    let owned_densities = n.is_empty() && a.input_density.is_empty();
    if a.orbitals.len() != a.occupations.len()
        || a.eigenvalues.len() != a.occupations.len()
        || a.eigen_residuals.len() != a.occupations.len()
        || (n.shape() != a.grid.dims() && !owned_densities)
        || a.input_density.shape() != n.shape()
        // The potentials are not read here; an empty array marks fields kept
        // on the distributed planes (M2-GRID).
        || (a.input_hartree.potential.shape() != n.shape() && !a.input_hartree.potential.is_empty())
        || (a.input_xc.potential.shape() != n.shape() && !a.input_xc.potential.is_empty())
    {
        return Err(ScfError::InvalidInput("energy dimensions"));
    }
    if a.eigenvalues.iter().any(|v| !v.is_finite())
        || a.eigen_residuals.iter().any(|r| !r.is_finite() || *r < 0.0)
        || !a.ewald.is_finite()
        || !a.input_hartree.energy.0.is_finite()
        || !a.input_xc.energy.0.is_finite()
        || !a.input_xc.potential_integral.0.is_finite()
    {
        return Err(ScfError::InvalidInput("invalid energy/eigenpair data"));
    }
    let kinetic = match kinetic {
        Some(value) if value.is_finite() => value,
        Some(_) => return Err(ScfError::NonFinite),
        None => kinetic::energy(a.basis, a.orbitals, a.occupations)?.0,
    };
    // Per-band <c|V_nl|c> in parallel (each band's own arithmetic unchanged),
    // accumulated in ascending band order: bit-identical to the serial loop.
    let mut nonlocal = 0.0;
    if explicit_nonlocal {
        let partial = match partials.filter(|p| p.len() == a.occupations.len()) {
            Some(p) => p
                .iter()
                .zip(a.occupations)
                .map(|(&v, &f)| if f != 0.0 { v } else { 0.0 })
                .collect(),
            None => band_nonlocal_partials(&a)?,
        };
        for (s, f) in partial.iter().zip(a.occupations) {
            nonlocal += f * s;
        }
    }
    let band_sum = a
        .eigenvalues
        .iter()
        .zip(a.occupations)
        .map(|(e, f)| e * f)
        .sum::<f64>();
    let harris_foulkes = band_sum - a.input_hartree.energy.0 + a.input_xc.energy.0
        - a.input_xc.potential_integral.0
        + a.ewald;
    let band_form = band_sum - shared.double_counting + shared.hartree + shared.xc + a.ewald;
    let eig_bound = a
        .eigen_residuals
        .iter()
        .zip(a.occupations)
        .map(|(r, f)| r * f)
        .sum::<f64>();
    let audit = EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc: shared.nlcc.clone(),
        solvation: None,
        embedding: None,
        kinetic,
        local: shared.local,
        local_zero_mode: shared.local_zero_mode,
        nonlocal,
        hartree: shared.hartree,
        xc: shared.xc,
        ewald: a.ewald,
        band_sum,
        double_counting: shared.double_counting,
        band_form,
        harris_foulkes,
        functional_difference_bound: shared.rh.abs() + shared.rx.abs() + eig_bound,
    };
    if [
        audit.total_hartree(),
        audit.band_sum,
        audit.double_counting,
        audit.band_form,
        audit.harris_foulkes,
        audit.functional_difference_bound,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(ScfError::NonFinite);
    }
    Ok(audit)
}

// Each audit uses the SAME total density and input potential. Thus averaging
// adds k weights only to orbital terms; common nonlinear terms occur once.
#[cfg(feature = "strict-oracle")]
pub(crate) fn weighted_audits(audits: &[(f64, EnergyAudit)]) -> EnergyAudit {
    macro_rules! sum {
        ($field:ident) => {
            audits.iter().map(|(w, a)| w * a.$field).sum()
        };
    }
    EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc: audits.first().and_then(|(_, a)| a.nlcc.clone()),
        solvation: None,
        embedding: None,
        kinetic: sum!(kinetic),
        local: sum!(local),
        local_zero_mode: sum!(local_zero_mode),
        nonlocal: sum!(nonlocal),
        hartree: sum!(hartree),
        xc: sum!(xc),
        ewald: sum!(ewald),
        band_sum: sum!(band_sum),
        double_counting: sum!(double_counting),
        band_form: sum!(band_form),
        harris_foulkes: sum!(harris_foulkes),
        functional_difference_bound: sum!(functional_difference_bound),
    }
}
