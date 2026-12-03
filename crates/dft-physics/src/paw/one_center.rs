//! One-centre energy `Delta E = (E_H[n1] - E_H[n~1]) + (E_xc[n1 + n_c] -
//! E_xc[n~1 + n~_c])` and its exact derivative `D_ij^s = d Delta E / d
//! rho_ij^s` (design 7.3, items 1 to 3).
//!
//! Every valence one-centre density is linear in `rho`:
//! `n^s_LM(r) = sum_(ij) rho^s_ij G(l_i m_i, l_j m_j; L M) f_(ab)L(r)` with
//! the radial pair functions `f = phi_a phi_b / r^2` (AE) and
//! `f = (phi~_a phi~_b + Q_ab^L) / r^2` (PS), `a`, `b` the radial channels of
//! `i`, `j`. Hartree is evaluated per `(L, M)` from these radial components;
//! XC on the radial x angular grid with
//!
//! ```text
//! n(r, u)       = sum_LM n_LM(r) Y_LM(u) + c_s n_c(r)
//! grad n        = (d/dr n) u + (1/r) sum_LM n_LM(r) grad_Omega Y_LM(u)
//! E_xc          = 4 pi sum_q w_q sum_k omega_k r_k^2 n eps_xc(n, sigma)
//! ```
//!
//! (`d/dr` is the discrete 7-point operator, `grad_Omega Y` the analytic
//! tangential gradient). The derivative uses the chain rule with the same
//! discrete operators, `dE/dn_LM(r_k) = A_LM(k) + (D_r^T B_LM)(k)`, where
//! `A` collects `v_rho Y + F_t . grad_Omega Y / r` and `B` collects `F_r Y`
//! with the flux `F = 2 v_sigma grad n` (unpolarized) or
//! `F^s = 2 v_sigma_ss grad n^s + v_sigma_ud grad n^s'` (collinear). No second
//! derivative of the density is formed; the result is the exact derivative
//! of the discrete energy.
use super::hartree::multipole_with;
use super::lebedev::AngularGrid;
use super::xc::{PawXc, evaluate as xc_evaluate};
use super::{PawError, PawSphere, RadialOps};
use dft_upf::gaunt::real_gaunt_table;
use dft_upf::radial::{real_spherical_harmonic_gradient, real_spherical_harmonics_extended_upto};
use std::f64::consts::PI;

/// PAW-SPEED 1b: sub-stage clocks of the phase profile (slots after
/// `stage_clock::local::PAW_ONE_CENTRE` and `+ 1`): Hartree multipoles,
/// density and gradient assembly, XC library call with the energy quadrature,
/// XC back-projection, `D^PAW` assembly. Profile off: one relaxed load per
/// site, no clock read; nothing numerical reads them.
mod stage {
    use dft_numerics::stage_clock::{self, local};
    pub(super) const HARTREE: usize = 2;
    pub(super) const DENSITY: usize = 3;
    pub(super) const XC_CALL: usize = 4;
    pub(super) const XC_BACK: usize = 5;
    pub(super) const D_ASSEMBLY: usize = 6;
    #[inline]
    pub(super) fn start() -> Option<std::time::Instant> {
        if local::enabled() {
            stage_clock::start()
        } else {
            None
        }
    }
    /// Add the time since `clock` to `slot`; `call` counts one call.
    #[inline]
    pub(super) fn stop(slot: usize, clock: Option<std::time::Instant>, call: bool) {
        local::add_n(
            local::PAW_ONE_CENTRE + slot,
            stage_clock::elapsed_ns(clock),
            u64::from(call),
        );
    }
}

/// One radial pair function at one `L`.
#[derive(Clone, Debug)]
struct PairFunction {
    l: usize,
    ae: Vec<f64>,
    ps: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct Coupling {
    i: usize,
    j: usize,
    func: usize,
    lm: usize,
    gaunt: f64,
}

/// Precomputed one-centre evaluator for one species.
#[derive(Clone, Debug)]
pub struct PawOneCenter {
    ops: RadialOps,
    xc: PawXc,
    angular: AngularGrid,
    channels: Vec<(usize, usize, isize)>,
    nlm: usize,
    funcs: Vec<PairFunction>,
    couplings: Vec<Coupling>,
    /// `[q * nlm + lm]`.
    ylm: Vec<f64>,
    /// `[q * nlm + lm]`, tangential gradient on the unit sphere.
    grad_ylm: Vec<[f64; 3]>,
    ae_core: Vec<f64>,
    ps_core: Vec<f64>,
    ae_core_dr: Vec<f64>,
    ps_core_dr: Vec<f64>,
}

/// Result of [`PawOneCenter::evaluate_energy`] (Hartree units): the energy
/// fields of [`PawOneCenterResult`], bit-identical to them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PawOneCenterEnergy {
    pub hartree_ae_ha: f64,
    pub hartree_ps_ha: f64,
    pub xc_ae_ha: f64,
    pub xc_ps_ha: f64,
    pub energy_hartree_ha: f64,
    pub energy_xc_ha: f64,
    pub total_ha: f64,
}

/// Result of [`PawOneCenter::evaluate`] (Hartree units).
#[derive(Clone, Debug)]
pub struct PawOneCenterResult {
    /// `E_H[n1]` (valence AE).
    pub hartree_ae_ha: f64,
    /// `E_H[n~1]` (valence PS including the compensation charge).
    pub hartree_ps_ha: f64,
    /// `E_xc[n1 + n_c]`.
    pub xc_ae_ha: f64,
    /// `E_xc[n~1 + n~_c]`.
    pub xc_ps_ha: f64,
    /// `E_H[n1] - E_H[n~1]`.
    pub energy_hartree_ha: f64,
    /// `E_xc[n1 + n_c] - E_xc[n~1 + n~_c]`.
    pub energy_xc_ha: f64,
    /// `energy_hartree_ha + energy_xc_ha` (the dataset `core_energy` is a
    /// separate constant, not included).
    pub total_ha: f64,
    /// `d energy_hartree / d rho_ij` (spin independent), row-major.
    pub d_hartree: Vec<f64>,
    /// `d energy_xc / d rho_ij^s` per spin, row-major.
    pub d_xc_per_spin: Vec<Vec<f64>>,
    /// `D_ij^{PAW,s} = d total / d rho_ij^s` per spin, row-major.
    pub d_paw_per_spin: Vec<Vec<f64>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ae,
    Ps,
}

/// Energy of one kind (AE or PS) and the exact gradient with respect to the
/// valence radial components, per spin (`[s][lm][k]`; empty when only the
/// energy was requested).
struct KindTerms {
    hartree: f64,
    xc: f64,
    grad_hartree: Vec<Vec<f64>>,
    grad_xc: Vec<Vec<Vec<f64>>>,
}

impl PawOneCenter {
    pub fn new(sphere: &PawSphere, xc: PawXc, angular: AngularGrid) -> Result<Self, PawError> {
        sphere.validate()?;
        let ops = RadialOps::new(&sphere.r, &sphere.rab);
        let r = &sphere.r;
        let lproj_max = sphere.l.iter().copied().max().unwrap_or(0);
        let lmax = 2 * lproj_max;
        let nlm = (lmax + 1) * (lmax + 1);
        let channels: Vec<(usize, usize, isize)> = sphere
            .l
            .iter()
            .enumerate()
            .flat_map(|(a, &l)| (-(l as isize)..=l as isize).map(move |m| (a, l, m)))
            .collect();
        // Pair functions for every unordered radial pair and allowed L.
        let nrad = sphere.l.len();
        let mut funcs = Vec::new();
        let mut func_index = vec![Vec::new(); nrad * nrad];
        for a in 0..nrad {
            for b in a..nrad {
                let (la, lb) = (sphere.l[a], sphere.l[b]);
                for l in (la.abs_diff(lb)..=la + lb).step_by(2) {
                    let ae = (0..r.len())
                        .map(|k| sphere.ae_wfc[a][k] * sphere.ae_wfc[b][k] / (r[k] * r[k]))
                        .collect();
                    let mut ps: Vec<f64> = (0..r.len())
                        .map(|k| sphere.ps_wfc[a][k] * sphere.ps_wfc[b][k] / (r[k] * r[k]))
                        .collect();
                    for q in sphere
                        .aug
                        .iter()
                        .filter(|q| q.i == a && q.j == b && q.l == l)
                    {
                        for (k, v) in ps.iter_mut().enumerate() {
                            *v += q.values[k] / (r[k] * r[k]);
                        }
                    }
                    func_index[a * nrad + b].push((l, funcs.len()));
                    funcs.push(PairFunction { l, ae, ps });
                }
            }
        }
        let gaunt = real_gaunt_table();
        let mut couplings = Vec::new();
        for (i, &(a, la, ma)) in channels.iter().enumerate() {
            for (j, &(b, lb, mb)) in channels.iter().enumerate() {
                let key = a.min(b) * nrad + a.max(b);
                for &(l, func) in &func_index[key] {
                    for m in -(l as isize)..=l as isize {
                        let g = gaunt
                            .get(la, ma, lb, mb, l, m)
                            .map_err(|_| PawError::Argument("Gaunt index"))?;
                        if g != 0.0 {
                            couplings.push(Coupling {
                                i,
                                j,
                                func,
                                lm: (l * l + l).wrapping_add_signed(m),
                                gaunt: g,
                            });
                        }
                    }
                }
            }
        }
        let mut ylm = Vec::with_capacity(angular.len() * nlm);
        let mut grad_ylm = Vec::with_capacity(angular.len() * nlm);
        let mut y = vec![0.0; nlm];
        for u in angular.points() {
            real_spherical_harmonics_extended_upto(lmax, *u, &mut y)
                .map_err(|_| PawError::Argument("angular point"))?;
            ylm.extend_from_slice(&y);
            for l in 0..=lmax {
                for m in -(l as isize)..=l as isize {
                    grad_ylm.push(
                        real_spherical_harmonic_gradient(l, m, *u)
                            .map_err(|_| PawError::Argument("angular point"))?,
                    );
                }
            }
        }
        let ae_core_dr = ops.derivative(&sphere.ae_core);
        let ps_core_dr = ops.derivative(&sphere.ps_core);
        Ok(Self {
            ops,
            xc,
            angular,
            channels,
            nlm,
            funcs,
            couplings,
            ylm,
            grad_ylm,
            ae_core: sphere.ae_core.clone(),
            ps_core: sphere.ps_core.clone(),
            ae_core_dr,
            ps_core_dr,
        })
    }

    /// Number of projector channels `(radial index, m)`; `rho` is this squared.
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }
    /// `(radial index, l, m)` of every channel, in `rho` order.
    pub fn channels(&self) -> &[(usize, usize, isize)] {
        &self.channels
    }
    pub fn functional(&self) -> PawXc {
        self.xc
    }
    pub fn angular(&self) -> &AngularGrid {
        &self.angular
    }

    /// One-centre energy and derivatives for `rho` (one matrix: unpolarized
    /// total occupancy; two: collinear up and down).
    pub fn evaluate(&self, rho: &[Vec<f64>]) -> Result<PawOneCenterResult, PawError> {
        let nb = self.channels.len();
        let nspin = rho.len();
        let nf = self.funcs.len();
        let coeff = self.coefficients(rho)?;
        let ae = self.kind_terms(Kind::Ae, &coeff, true)?;
        let ps = self.kind_terms(Kind::Ps, &coeff, true)?;
        let clock = stage::start();
        // g^s[func, lm] = grad_AE . f_AE - grad_PS . f_PS
        let project = |grad_ae: &[Vec<f64>], grad_ps: &[Vec<f64>]| -> Vec<f64> {
            let mut d = vec![0.0; nb * nb];
            let mut g = vec![0.0; nf * self.nlm];
            for (f, func) in self.funcs.iter().enumerate() {
                let l = func.l;
                for m in -(l as isize)..=l as isize {
                    let lm = (l * l + l).wrapping_add_signed(m);
                    let dot =
                        |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
                    g[f * self.nlm + lm] = (if grad_ae[lm].is_empty() {
                        0.0
                    } else {
                        dot(&grad_ae[lm], &func.ae)
                    }) - (if grad_ps[lm].is_empty() {
                        0.0
                    } else {
                        dot(&grad_ps[lm], &func.ps)
                    });
                }
            }
            for cp in &self.couplings {
                d[cp.i * nb + cp.j] += cp.gaunt * g[cp.func * self.nlm + cp.lm];
            }
            d
        };
        let d_hartree = project(&ae.grad_hartree, &ps.grad_hartree);
        let d_xc_per_spin: Vec<Vec<f64>> = (0..nspin)
            .map(|s| project(&ae.grad_xc[s], &ps.grad_xc[s]))
            .collect();
        let d_paw_per_spin = d_xc_per_spin
            .iter()
            .map(|dx| dx.iter().zip(&d_hartree).map(|(x, h)| x + h).collect())
            .collect();
        stage::stop(stage::D_ASSEMBLY, clock, true);
        let energy_hartree_ha = ae.hartree - ps.hartree;
        let energy_xc_ha = ae.xc - ps.xc;
        let result = PawOneCenterResult {
            hartree_ae_ha: ae.hartree,
            hartree_ps_ha: ps.hartree,
            xc_ae_ha: ae.xc,
            xc_ps_ha: ps.xc,
            energy_hartree_ha,
            energy_xc_ha,
            total_ha: energy_hartree_ha + energy_xc_ha,
            d_hartree,
            d_xc_per_spin,
            d_paw_per_spin,
        };
        if !result.total_ha.is_finite() {
            return Err(PawError::NonFinite);
        }
        Ok(result)
    }

    /// The energy fields of [`Self::evaluate`] only, bit-identical to them:
    /// the same densities, Hartree multipoles and XC quadrature (including
    /// the PBE density gradient), without the Hartree backward integrations,
    /// the XC back-projection and the derivative `D^PAW`. Fails exactly when
    /// [`Self::evaluate`] fails.
    pub fn evaluate_energy(&self, rho: &[Vec<f64>]) -> Result<PawOneCenterEnergy, PawError> {
        let coeff = self.coefficients(rho)?;
        let ae = self.kind_terms(Kind::Ae, &coeff, false)?;
        let ps = self.kind_terms(Kind::Ps, &coeff, false)?;
        let energy_hartree_ha = ae.hartree - ps.hartree;
        let energy_xc_ha = ae.xc - ps.xc;
        let result = PawOneCenterEnergy {
            hartree_ae_ha: ae.hartree,
            hartree_ps_ha: ps.hartree,
            xc_ae_ha: ae.xc,
            xc_ps_ha: ps.xc,
            energy_hartree_ha,
            energy_xc_ha,
            total_ha: energy_hartree_ha + energy_xc_ha,
        };
        if !result.total_ha.is_finite() {
            return Err(PawError::NonFinite);
        }
        Ok(result)
    }

    /// Checked input: `c^s[func * nlm + lm] = sum_ij rho^s_ij G`.
    fn coefficients(&self, rho: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, PawError> {
        let nb = self.channels.len();
        let nspin = rho.len();
        if !(nspin == 1 || nspin == 2) {
            return Err(PawError::Argument("rho must hold one or two spin matrices"));
        }
        if rho
            .iter()
            .any(|m| m.len() != nb * nb || m.iter().any(|v| !v.is_finite()))
        {
            return Err(PawError::Argument("rho shape or non-finite entry"));
        }
        if self.xc == PawXc::LdaPz && nspin == 2 {
            return Err(PawError::Unsupported(
                "LDA-PZ with collinear spin (use LdaPw)",
            ));
        }
        let nf = self.funcs.len();
        Ok(rho
            .iter()
            .map(|m| {
                let mut c = vec![0.0; nf * self.nlm];
                for cp in &self.couplings {
                    c[cp.func * self.nlm + cp.lm] += m[cp.i * nb + cp.j] * cp.gaunt;
                }
                c
            })
            .collect())
    }

    /// Diagnostic: statistics of the total (spin-summed, core included)
    /// one-centre density on the radial x angular grid at `rho`, for the AE
    /// and the PS kind: `(min n, max n, points with r_s in [rs_lo, rs_hi],
    /// points)`. Not used by the energy.
    pub fn density_statistics(
        &self,
        rho: &[Vec<f64>],
        rs_lo: f64,
        rs_hi: f64,
    ) -> Result<[(f64, f64, usize, usize); 2], PawError> {
        let nb = self.channels.len();
        if rho.is_empty() || rho.len() > 2 || rho.iter().any(|m| m.len() != nb * nb) {
            return Err(PawError::Argument("rho shape"));
        }
        let nf = self.funcs.len();
        let coeff: Vec<Vec<f64>> = rho
            .iter()
            .map(|m| {
                let mut c = vec![0.0; nf * self.nlm];
                for cp in &self.couplings {
                    c[cp.func * self.nlm + cp.lm] += m[cp.i * nb + cp.j] * cp.gaunt;
                }
                c
            })
            .collect();
        let mut out = [(f64::MAX, f64::MIN, 0, 0); 2];
        for (slot, kind) in [Kind::Ae, Kind::Ps].into_iter().enumerate() {
            let dens = self.components(kind, &coeff);
            let core = if kind == Kind::Ae {
                &self.ae_core
            } else {
                &self.ps_core
            };
            for k in 0..self.ops.len() {
                for q in 0..self.angular.len() {
                    let y = &self.ylm[q * self.nlm..(q + 1) * self.nlm];
                    let mut v = core[k];
                    for d in &dens {
                        for (lm, c) in d.iter().enumerate() {
                            if !c.is_empty() {
                                v += c[k] * y[lm];
                            }
                        }
                    }
                    let o = &mut out[slot];
                    o.0 = o.0.min(v);
                    o.1 = o.1.max(v);
                    o.3 += 1;
                    if v > 0.0 {
                        let rs = (3.0 / (4.0 * PI * v)).cbrt();
                        if (rs_lo..=rs_hi).contains(&rs) {
                            o.2 += 1;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Valence radial components `n^s_LM(r)` of one kind (`[s][lm]`; an
    /// empty vector marks an identically zero component).
    fn components(&self, kind: Kind, coeff: &[Vec<f64>]) -> Vec<Vec<Vec<f64>>> {
        let n = self.ops.len();
        coeff
            .iter()
            .map(|c| {
                let mut dens = vec![Vec::new(); self.nlm];
                for (f, func) in self.funcs.iter().enumerate() {
                    let values = if kind == Kind::Ae { &func.ae } else { &func.ps };
                    let l = func.l;
                    for m in -(l as isize)..=l as isize {
                        let lm = (l * l + l).wrapping_add_signed(m);
                        let a = c[f * self.nlm + lm];
                        if a == 0.0 {
                            continue;
                        }
                        let target: &mut Vec<f64> = &mut dens[lm];
                        if target.is_empty() {
                            target.resize(n, 0.0);
                        }
                        for (t, v) in target.iter_mut().zip(values) {
                            *t += a * v;
                        }
                    }
                }
                dens
            })
            .collect()
    }

    /// Hartree energy of the total valence density of one kind and (with
    /// `derivatives`) its gradient per `LM` (empty where no component).
    fn hartree_terms(&self, dens: &[Vec<Vec<f64>>], derivatives: bool) -> (f64, Vec<Vec<f64>>) {
        let n = self.ops.len();
        let mut hartree = 0.0;
        let mut grad_hartree = vec![Vec::new(); self.nlm];
        for lm in 0..self.nlm {
            let mut total = vec![0.0; n];
            let mut any = false;
            for d in dens {
                if !d[lm].is_empty() {
                    any = true;
                    for (t, v) in total.iter_mut().zip(&d[lm]) {
                        *t += v;
                    }
                }
            }
            if !any {
                continue;
            }
            let l = (lm as f64).sqrt() as usize;
            let term = multipole_with(&self.ops, l, &total, derivatives);
            hartree += term.energy;
            grad_hartree[lm] = term.gradient;
        }
        (hartree, grad_hartree)
    }

    /// `(E_H[n1], E_H[n~1])` only, bit-identical to `hartree_ae_ha` and
    /// `hartree_ps_ha` of [`Self::evaluate`] (same components and multipoles,
    /// no XC). For the metric curvature at start-up.
    pub fn hartree_energies(&self, rho: &[Vec<f64>]) -> Result<(f64, f64), PawError> {
        let coeff = self.coefficients(rho)?;
        let ae = self
            .hartree_terms(&self.components(Kind::Ae, &coeff), false)
            .0;
        let ps = self
            .hartree_terms(&self.components(Kind::Ps, &coeff), false)
            .0;
        if !(ae.is_finite() && ps.is_finite()) {
            return Err(PawError::NonFinite);
        }
        Ok((ae, ps))
    }

    // Index loops over (radial k, angular q, spin s) mirror the formulas.
    #[allow(clippy::needless_range_loop)]
    fn kind_terms(
        &self,
        kind: Kind,
        coeff: &[Vec<f64>],
        derivatives: bool,
    ) -> Result<KindTerms, PawError> {
        let nspin = coeff.len();
        let n = self.ops.len();
        let nlm = self.nlm;
        let clock = stage::start();
        let dens = self.components(kind, coeff);
        stage::stop(stage::DENSITY, clock, true);
        let clock = stage::start();
        let (hartree, grad_hartree) = self.hartree_terms(&dens, derivatives);
        stage::stop(stage::HARTREE, clock, true);
        let clock = stage::start();
        // XC on the radial x angular grid.
        let (core, core_dr) = match kind {
            Kind::Ae => (&self.ae_core, &self.ae_core_dr),
            Kind::Ps => (&self.ps_core, &self.ps_core_dr),
        };
        let core_factor = 1.0 / nspin as f64;
        let gga = self.xc.is_gga();
        let nq = self.angular.len();
        let np = n * nq;
        let r = &self.ops.r;
        let dens_dr: Vec<Vec<Vec<f64>>> = if gga {
            dens.iter()
                .map(|d| {
                    d.iter()
                        .map(|c| {
                            if c.is_empty() {
                                Vec::new()
                            } else {
                                self.ops.derivative(c)
                            }
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut rho = vec![0.0; nspin * np];
        // Per spin: radial and tangential gradient components.
        let mut grad_r = if gga {
            vec![0.0; nspin * np]
        } else {
            Vec::new()
        };
        let mut grad_t = if gga {
            vec![[0.0; 3]; nspin * np]
        } else {
            Vec::new()
        };
        for s in 0..nspin {
            for k in 0..n {
                for q in 0..nq {
                    let p = k * nq + q;
                    let y = &self.ylm[q * nlm..(q + 1) * nlm];
                    let mut v = core_factor * core[k];
                    for (lm, c) in dens[s].iter().enumerate() {
                        if !c.is_empty() {
                            v += c[k] * y[lm];
                        }
                    }
                    rho[nspin * p + s] = v;
                    if gga {
                        let gy = &self.grad_ylm[q * nlm..(q + 1) * nlm];
                        let mut gr = core_factor * core_dr[k];
                        let mut gt = [0.0; 3];
                        for lm in 0..nlm {
                            let c = &dens[s][lm];
                            if c.is_empty() {
                                continue;
                            }
                            gr += dens_dr[s][lm][k] * y[lm];
                            let a = c[k] / r[k];
                            for x in 0..3 {
                                gt[x] += a * gy[lm][x];
                            }
                        }
                        grad_r[nspin * p + s] = gr;
                        grad_t[nspin * p + s] = gt;
                    }
                }
            }
        }
        let ns = if nspin == 1 { 1 } else { 3 };
        let mut sigma = if gga { vec![0.0; ns * np] } else { Vec::new() };
        if gga {
            let dotg = |a: usize, b: usize| {
                grad_r[a] * grad_r[b]
                    + grad_t[a][0] * grad_t[b][0]
                    + grad_t[a][1] * grad_t[b][1]
                    + grad_t[a][2] * grad_t[b][2]
            };
            for p in 0..np {
                if nspin == 1 {
                    sigma[p] = dotg(p, p);
                } else {
                    sigma[3 * p] = dotg(2 * p, 2 * p);
                    sigma[3 * p + 1] = dotg(2 * p, 2 * p + 1);
                    sigma[3 * p + 2] = dotg(2 * p + 1, 2 * p + 1);
                }
            }
        }
        stage::stop(stage::DENSITY, clock, false);
        let clock = stage::start();
        let out = xc_evaluate(self.xc, nspin, &rho, &sigma)?;
        let w = self.angular.weights();
        let radial_weight: Vec<f64> = (0..n)
            .map(|k| 4.0 * PI * self.ops.weights[k] * r[k] * r[k])
            .collect();
        let mut xc = 0.0;
        for k in 0..n {
            let mut shell = 0.0;
            for q in 0..nq {
                shell += w[q] * out.energy_density[k * nq + q];
            }
            xc += radial_weight[k] * shell;
        }
        stage::stop(stage::XC_CALL, clock, true);
        if !derivatives {
            return Ok(KindTerms {
                hartree,
                xc,
                grad_hartree: Vec::new(),
                grad_xc: Vec::new(),
            });
        }
        // Gradient with respect to the valence components n^s_LM(r_k).
        let clock = stage::start();
        let mut grad_xc = vec![vec![Vec::new(); nlm]; nspin];
        for s in 0..nspin {
            // Every LM gets a gradient: D needs dE/dn_LM wherever a coupling
            // reaches, even where the current component vanishes.
            let mut a_term = vec![vec![0.0; n]; nlm];
            let mut b_term = if gga {
                vec![vec![0.0; n]; nlm]
            } else {
                Vec::new()
            };
            for k in 0..n {
                for q in 0..nq {
                    let p = k * nq + q;
                    let wk = radial_weight[k] * w[q];
                    let vr = out.vrho[nspin * p + s];
                    let y = &self.ylm[q * nlm..(q + 1) * nlm];
                    if gga {
                        let (fr, ft) = flux(nspin, s, p, &out.vsigma, &grad_r, &grad_t);
                        let gy = &self.grad_ylm[q * nlm..(q + 1) * nlm];
                        for lm in 0..nlm {
                            let tang = ft[0] * gy[lm][0] + ft[1] * gy[lm][1] + ft[2] * gy[lm][2];
                            a_term[lm][k] += wk * (vr * y[lm] + tang / r[k]);
                            b_term[lm][k] += wk * fr * y[lm];
                        }
                    } else {
                        for lm in 0..nlm {
                            a_term[lm][k] += wk * vr * y[lm];
                        }
                    }
                }
            }
            for lm in 0..nlm {
                if gga {
                    self.ops.derivative_t_add(&b_term[lm], &mut a_term[lm]);
                }
                grad_xc[s][lm] = std::mem::take(&mut a_term[lm]);
            }
        }
        stage::stop(stage::XC_BACK, clock, true);
        Ok(KindTerms {
            hartree,
            xc,
            grad_hartree,
            grad_xc,
        })
    }
}

/// XC flux `F^s = d e / d (grad n^s)` split into radial and tangential parts.
fn flux(
    nspin: usize,
    s: usize,
    p: usize,
    vsigma: &[f64],
    grad_r: &[f64],
    grad_t: &[[f64; 3]],
) -> (f64, [f64; 3]) {
    if nspin == 1 {
        let c = 2.0 * vsigma[p];
        let t = grad_t[p];
        (c * grad_r[p], [c * t[0], c * t[1], c * t[2]])
    } else {
        let same = 2.0 * vsigma[3 * p + 2 * s];
        let cross = vsigma[3 * p + 1];
        let (a, b) = (2 * p + s, 2 * p + 1 - s);
        let (ta, tb) = (grad_t[a], grad_t[b]);
        (
            same * grad_r[a] + cross * grad_r[b],
            std::array::from_fn(|x| same * ta[x] + cross * tb[x]),
        )
    }
}
