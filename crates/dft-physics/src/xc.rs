//! Slater exchange (alpha=2/3) and unpolarized PZ81 correlation.
use crate::{PhysicsError, volume};
use dft_units::Hartree;
use ndarray::Array3;
use std::f64::consts::PI;

pub const DENSITY_THRESHOLD: f64 = 1e-10;
pub const NEGATIVE_ROUNDOFF: f64 = 1e-14;

pub(crate) fn checked_density(n: f64) -> Result<f64, PhysicsError> {
    if !n.is_finite() || n < -NEGATIVE_ROUNDOFF {
        Err(PhysicsError::Density(n))
    } else {
        Ok(n.max(0.0))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct XcPoint {
    /// Exchange energy per electron (Ha).
    pub eps_x: f64,
    /// Correlation energy per electron (Ha).
    pub eps_c: f64,
    /// Exchange potential (Ha).
    pub v_x: f64,
    /// Correlation potential (Ha).
    pub v_c: f64,
}
impl XcPoint {
    pub fn eps_xc(self) -> f64 {
        self.eps_x + self.eps_c
    }
    pub fn v_xc(self) -> f64 {
        self.v_x + self.v_c
    }
}

/// Allocation-free point evaluation. At/below threshold all four values vanish.
pub fn lda_pz(n: f64) -> Result<XcPoint, PhysicsError> {
    let n = if screen_negative() && n.is_finite() {
        screened_argument(n)
    } else {
        checked_density(n)?
    };
    lda_pz_checked(n)
}

fn lda_pz_checked(n: f64) -> Result<XcPoint, PhysicsError> {
    if n <= DENSITY_THRESHOLD {
        return Ok(XcPoint::default());
    }
    let rs = (3.0 / (4.0 * PI)).cbrt() / n.cbrt();
    let eps_x = -0.75 * (3.0 / PI).cbrt() * n.cbrt();
    let (eps_c, derivative) = if rs >= 1.0 {
        let denominator = 1.0 + 1.0529 * rs.sqrt() + 0.3334 * rs;
        (
            -0.1423 / denominator,
            0.1423 * (1.0529 / (2.0 * rs.sqrt()) + 0.3334) / denominator.powi(2),
        )
    } else {
        (
            0.0311 * rs.ln() - 0.048 + 0.0020 * rs * rs.ln() - 0.0116 * rs,
            0.0311 / rs + 0.0020 * (rs.ln() + 1.0) - 0.0116,
        )
    };
    // drs/dn = -rs/(3n); d(n eps_c)/dn = eps_c - rs eps_c'/3.
    Ok(XcPoint {
        eps_x,
        eps_c,
        v_x: 4.0 * eps_x / 3.0,
        v_c: eps_c - rs * derivative / 3.0,
    })
}

pub struct XcGrid {
    pub potential: Array3<f64>,
    pub energy: Hartree,
    /// Integral n(r) v_xc(r) d^3r (Ha), for energy double counting.
    pub potential_integral: Hartree,
}

pub fn evaluate(n: &Array3<f64>, volume_bohr3: f64) -> Result<XcGrid, PhysicsError> {
    volume(volume_bohr3)?;
    if n.is_empty() {
        return Err(PhysicsError::Shape);
    }
    audit_density(n, volume_bohr3, "total", -NEGATIVE_ROUNDOFF)?;
    let mut potential = Array3::zeros(n.raw_dim());
    let mut energy = 0.0;
    let mut integral = 0.0;
    let screening = screen_negative();
    for (v, &n) in potential.iter_mut().zip(n) {
        let n = if screening {
            screened_argument(n)
        } else {
            checked_density(n)?
        };
        let p = lda_pz_checked(n)?;
        *v = p.v_xc();
        energy += n * p.eps_xc();
        integral += n * *v;
    }
    let weight = volume_bohr3 / n.len() as f64;
    energy *= weight;
    integral *= weight;
    if !energy.is_finite() || !integral.is_finite() {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(XcGrid {
        potential,
        energy: Hartree(energy),
        potential_integral: Hartree(integral),
    })
}

/// Proposed ADR 0046. This bounds a model modification, not an energy error.
pub const SCREENED_CHARGE_FRACTION: f64 = 1e-4;

/// SLAB-VAC diagnostic `BAANDI_XC_GGA_SCREEN`: density at or below which the
/// unpolarized PBE evaluators drop the gradient correction; `None` when off
/// (the default 0), so callers leave every value untouched.
pub fn gga_gradient_screen() -> Option<f64> {
    dft_numerics::switches::number(dft_numerics::switches::Id::XC_GGA_SCREEN).filter(|&v| v > 0.)
}

/// SLAB-VAC diagnostic `BAANDI_XC_NEGATIVE=abs`: negative densities below
/// `-DENSITY_THRESHOLD` are evaluated at `|n|` (LDA only) instead of screened.
pub fn negative_abs() -> bool {
    dft_numerics::switches::choice(dft_numerics::switches::Id::XC_NEGATIVE) == "abs"
}

/// Points evaluated at `|n|` under [`negative_abs`].
pub fn negative_evaluated(n: f64, abs: bool) -> bool {
    abs && n < -DENSITY_THRESHOLD
}

pub fn screen_negative() -> bool {
    dft_numerics::switches::on(dft_numerics::switches::Id::XC_SCREEN_NEGATIVE)
}

/// XC argument only; never store this value in an electronic density.
pub fn screened_argument(n: f64) -> f64 {
    if n <= DENSITY_THRESHOLD { 0.0 } else { n }
}

/// In-memory field audit. The caller owns persistence; no I/O in evaluators.
#[derive(Clone, Debug, PartialEq)]
pub struct ScreeningRecord {
    pub stage: &'static str,
    pub channel: &'static str,
    pub points: usize,
    pub charge_electrons: f64,
    pub total_electrons: f64,
    pub minimum_bohr3: f64,
    pub minimum_grid_index: usize,
}

thread_local! {
    static AUDIT: std::cell::RefCell<(u64, Vec<ScreeningRecord>)> = const { std::cell::RefCell::new((0, Vec::new())) };
    static CONTEXT: std::cell::Cell<(&'static str, bool, Option<f64>)> = const { std::cell::Cell::new(("map/verification", false, None)) };
}

/// Dynamic context for a single XC boundary, restored even on an error.
pub struct ScreeningScope((&'static str, bool, Option<f64>));
impl Drop for ScreeningScope {
    fn drop(&mut self) {
        CONTEXT.set(self.0);
    }
}
/// `prechecked` is for distributed callers that already checked the GLOBAL
/// charge budget; never apply a per-rank charge-fraction test.
pub fn screening_scope(
    stage: &'static str,
    prechecked: bool,
    electrons: Option<f64>,
) -> ScreeningScope {
    ScreeningScope(CONTEXT.replace((stage, prechecked, electrons)))
}
pub fn screening_stage() -> &'static str {
    CONTEXT.get().0
}

pub fn screening_records() -> Vec<ScreeningRecord> {
    let id = dft_numerics::switches::RunConfig::current().run_id();
    AUDIT.with_borrow(|a| if a.0 == id { a.1.clone() } else { Vec::new() })
}
pub fn clear_screening_records() {
    AUDIT.with_borrow_mut(|a| {
        a.0 = dft_numerics::switches::RunConfig::current().run_id();
        a.1.clear();
    });
}

/// A fixed z-row partition makes the diagnostic sums independent of MPI rank
/// count. Each complete row must belong to exactly one rank. These are small
/// row summaries, never a gathered density field. Five columns per row:
/// screened count, screened |n|, signed n, minimum n, minimum global index.
pub fn screening_rows(n: &[f64], indices: &[usize], dims: [usize; 3]) -> Vec<f64> {
    let mut rows = vec![0.; 5 * dims[0] * dims[1]];
    for (&n, &i) in n.iter().zip(indices) {
        let row = &mut rows[5 * (i / dims[2])..5 * (i / dims[2]) + 5];
        if n <= DENSITY_THRESHOLD {
            row[0] += 1.;
            row[1] += n.abs();
        }
        row[2] += n;
        if i % dims[2] == 0 || n < row[3] || !n.is_finite() {
            row[3] = n;
            row[4] = i as f64;
        }
    }
    rows
}

pub fn finish_screening(
    rows: &[f64],
    weight: f64,
    channel: &'static str,
    electrons: Option<f64>,
) -> Result<ScreeningRecord, PhysicsError> {
    let mut record = ScreeningRecord {
        stage: screening_stage(),
        channel,
        points: 0,
        charge_electrons: 0.,
        total_electrons: 0.,
        minimum_bohr3: f64::INFINITY,
        minimum_grid_index: 0,
    };
    for row in rows.as_chunks::<5>().0.iter() {
        record.points += row[0] as usize;
        record.charge_electrons += row[1];
        record.total_electrons += row[2];
        if row[3] < record.minimum_bohr3 || !row[3].is_finite() {
            record.minimum_bohr3 = row[3];
            record.minimum_grid_index = row[4] as usize;
        }
    }
    record.charge_electrons *= weight;
    record.total_electrons = electrons.unwrap_or(record.total_electrons * weight);
    let enabled = screen_negative();
    let bad = !record.minimum_bohr3.is_finite()
        || !record.total_electrons.is_finite()
        || (enabled
            && record.charge_electrons > SCREENED_CHARGE_FRACTION * record.total_electrons.max(0.));
    if enabled {
        let id = dft_numerics::switches::RunConfig::current().run_id();
        AUDIT.with_borrow_mut(|a| {
            if a.0 != id {
                a.0 = id;
                a.1.clear();
            }
            a.1.push(record.clone());
        });
    }
    if bad {
        return Err(PhysicsError::Xc(format!(
            "{}: XC channel {} minimum {:.17e} Bohr^-3 at grid point {}; screened charge {:.17e} e exceeds fraction {} of {:.17e} e, or nonfinite input",
            record.stage,
            channel,
            record.minimum_bohr3,
            record.minimum_grid_index,
            record.charge_electrons,
            SCREENED_CHARGE_FRACTION,
            record.total_electrons,
        )));
    }
    Ok(record)
}

/// Check an ordinary complete field. Legacy off-mode arithmetic remains intact.
pub fn audit_density(
    n: &Array3<f64>,
    volume: f64,
    channel: &'static str,
    negative_limit: f64,
) -> Result<(), PhysicsError> {
    if CONTEXT.get().1 {
        return Ok(());
    }
    if !screen_negative() && n.iter().all(|v| v.is_finite() && *v >= negative_limit) {
        return Ok(());
    }
    let dims = [n.shape()[0], n.shape()[1], n.shape()[2]];
    let values: Vec<_> = n.iter().copied().collect();
    let rows = screening_rows(&values, &(0..n.len()).collect::<Vec<_>>(), dims);
    let record = finish_screening(&rows, volume / n.len() as f64, channel, CONTEXT.get().2)?;
    if !screen_negative() && record.minimum_bohr3 < negative_limit {
        return Err(PhysicsError::Xc(format!(
            "{}: XC channel {} minimum {:.17e} Bohr^-3 at grid point {} (screening off)",
            record.stage, channel, record.minimum_bohr3, record.minimum_grid_index
        )));
    }
    Ok(())
}

pub fn screening_prechecked() -> bool {
    CONTEXT.get().1
}

/// Preserve the first rank's detailed failure on every rank before continuing.
pub fn agree_error<K: dft_mpi::Collective>(
    comm: &K,
    error: Option<String>,
) -> Result<(), PhysicsError> {
    let mut failures = [0.];
    comm.tree_sum_f64(&[f64::from(error.is_some())], &mut failures)
        .map_err(|e| PhysicsError::Xc(e.to_string()))?;
    if failures[0] == 0. {
        return Ok(());
    }
    for root in 0..comm.size() {
        let mut length = [if root == comm.rank() {
            error.as_ref().map_or(0, String::len) as f64
        } else {
            0.
        }];
        comm.bcast_f64(&mut length, root)
            .map_err(|e| PhysicsError::Xc(e.to_string()))?;
        if length[0] > 0. {
            let mut bytes = if root == comm.rank() {
                error
                    .as_ref()
                    .unwrap()
                    .bytes()
                    .map(f64::from)
                    .collect::<Vec<_>>()
            } else {
                vec![0.; length[0] as usize]
            };
            comm.bcast_f64(&mut bytes, root)
                .map_err(|e| PhysicsError::Xc(e.to_string()))?;
            return Err(PhysicsError::Xc(
                String::from_utf8_lossy(&bytes.iter().map(|&v| v as u8).collect::<Vec<_>>())
                    .into_owned(),
            ));
        }
    }
    Ok(())
}

/// Functional selector for the analytic LDA exchange-correlation kernel `f_xc`.
/// Non-LDA variants (e.g. [`XcFunctional::Pbe`]) are rejected fail-closed by
/// [`lda_fxc_on_grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XcFunctional {
    /// Slater exchange (`alpha = 2/3`) + Perdew-Zunger 1981 correlation.
    LdaPz,
    /// Slater exchange (`alpha = 2/3`) + Perdew-Wang 1992 unpolarized correlation.
    LdaPw,
    /// PBE GGA (unsupported by the Phase 1 analytic LDA kernel).
    Pbe,
}

/// Exact analytic LDA-PZ exchange-correlation kernel `f_xc(n) = d v_xc / d n`
/// in `Ha * Bohr^3` for spin-unpolarized density `n` in `Bohr^-3`.
///
/// Matches [`lda_pz`] exactly, including `DENSITY_THRESHOLD` (`1e-10 Bohr^-3`,
/// at/below which `v_xc` and `f_xc` vanish) and both Perdew-Zunger branches
/// (`r_s >= 1` and `r_s < 1`). Returns `NaN` for non-finite inputs.
pub fn lda_pz_fxc(density: f64) -> f64 {
    if !density.is_finite() {
        return f64::NAN;
    }
    if density <= DENSITY_THRESHOLD {
        return 0.0;
    }
    let n_cbrt = density.cbrt();
    let rs = (3.0 / (4.0 * PI)).cbrt() / n_cbrt;
    // v_x(n) = -(3/pi)^(1/3) n^(1/3) => f_x(n) = dv_x/dn = v_x / (3 n).
    let f_x = -(3.0 / PI).cbrt() * n_cbrt / (3.0 * density);
    let (ec_p, ec_pp) = if rs >= 1.0 {
        let s = rs.sqrt();
        let d = 1.0 + 1.0529 * s + 0.3334 * rs;
        let dp = 1.0529 / (2.0 * s) + 0.3334;
        let dpp = -1.0529 / (4.0 * rs * s);
        let d2 = d * d;
        (0.1423 * dp / d2, -0.1423 / d2 * (2.0 * dp * dp / d - dpp))
    } else {
        let ln_rs = rs.ln();
        (
            0.0311 / rs + 0.0020 * (ln_rs + 1.0) - 0.0116,
            -0.0311 / (rs * rs) + 0.0020 / rs,
        )
    };
    // v_c = eps_c - (rs/3) eps_c', drs/dn = -rs/(3n)
    // => f_c = dv_c/dn = (rs / (9 n)) * (rs * eps_c'' - 2 * eps_c').
    let f_c = (rs / (9.0 * density)) * (rs * ec_pp - 2.0 * ec_p);
    f_x + f_c
}

/// Exact analytic LDA-PW92 exchange-correlation kernel `f_xc(n) = d v_xc / d n`
/// in `Ha * Bohr^3` for spin-unpolarized density `n` in `Bohr^-3`.
///
/// Matches [`crate::spin::unpolarized_pw`] (`xcx::FunctionalId::LdaX` +
/// `xcx::FunctionalId::LdaCPw`, Perdew & Wang, PRB 45, 13244 (1992), Table I)
/// and vanishes at/below `DENSITY_THRESHOLD` (`1e-10 Bohr^-3`). Returns `NaN`
/// for non-finite inputs.
pub fn lda_pw_fxc(density: f64) -> f64 {
    if !density.is_finite() {
        return f64::NAN;
    }
    if density <= DENSITY_THRESHOLD {
        return 0.0;
    }
    const A: f64 = 0.031091;
    const A1: f64 = 0.21370;
    const B1: f64 = 7.5957;
    const B2: f64 = 3.5876;
    const B3: f64 = 1.6382;
    const B4: f64 = 0.49294;

    let n_cbrt = density.cbrt();
    let rs = (3.0 / (4.0 * PI)).cbrt() / n_cbrt;
    let f_x = -(3.0 / PI).cbrt() * n_cbrt / (3.0 * density);

    let s = rs.sqrt();
    let q = 2.0 * A * (B1 * s + B2 * rs + B3 * rs * s + B4 * rs * rs);
    let qp = 2.0 * A * (0.5 * B1 / s + B2 + 1.5 * B3 * s + 2.0 * B4 * rs);
    let qpp = 2.0 * A * (-0.25 * B1 / (rs * s) + 0.75 * B3 / s + 2.0 * B4);
    let log_term = (1.0 / q).ln_1p();
    let p = q * (q + 1.0);
    let lp = -qp / p;
    let lpp = -qpp / p + (2.0 * q + 1.0) * qp * qp / (p * p);
    let f = 1.0 + A1 * rs;
    let ec_p = -2.0 * A * (A1 * log_term + f * lp);
    let ec_pp = -2.0 * A * (2.0 * A1 * lp + f * lpp);
    let f_c = (rs / (9.0 * density)) * (rs * ec_pp - 2.0 * ec_p);
    f_x + f_c
}

/// Evaluate the analytic LDA kernel `f_xc(n) = d v_xc / d n` (`Ha * Bohr^3`) on
/// a density grid slice. Rejects non-LDA functionals fail-closed and applies
/// the same density validation/screening contract as [`evaluate`].
pub fn lda_fxc_on_grid(
    functional: XcFunctional,
    density: &[f64],
) -> Result<Vec<f64>, PhysicsError> {
    let eval: fn(f64) -> f64 = match functional {
        XcFunctional::LdaPz => lda_pz_fxc,
        XcFunctional::LdaPw => lda_pw_fxc,
        XcFunctional::Pbe => {
            return Err(PhysicsError::Xc(
                "analytic LDA f_xc kernel does not support PBE; only LdaPz and LdaPw are supported"
                    .into(),
            ));
        }
    };
    let screening = screen_negative();
    let mut out = Vec::with_capacity(density.len());
    for &n in density {
        let n_eff = if screening && n.is_finite() {
            screened_argument(n)
        } else {
            checked_density(n)?
        };
        let fxc = eval(n_eff);
        if !fxc.is_finite() {
            return Err(PhysicsError::Unrepresentable);
        }
        out.push(fxc);
    }
    Ok(out)
}

#[cfg(test)]
mod fxc_tests {
    use super::*;
    use crate::spin::unpolarized_pw;
    use ndarray::Array3;

    fn central_4th_order(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
        (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
    }

    #[test]
    fn lda_pz_fxc_matches_central_fd_across_both_branches() {
        let mut densities: Vec<f64> = (0..=80)
            .map(|i| 10.0_f64.powf(-6.0 + 8.0 * (i as f64) / 80.0))
            .collect();
        // Explicitly bracket both sides of the rs = 1 branch boundary (n_join = 3/(4 pi) ~ 0.2387324).
        let n_join = 3.0 / (4.0 * PI);
        densities.extend([n_join * 0.995, n_join * 1.005]);

        let mut max_rel = 0.0_f64;
        for n in densities {
            let h = n * 1e-4;
            // Skip if the 4-point stencil crosses the rs = 1 join.
            let rs_lo = (3.0 / (4.0 * PI * (n + 2.0 * h))).cbrt();
            let rs_hi = (3.0 / (4.0 * PI * (n - 2.0 * h))).cbrt();
            if rs_lo < 1.0 && rs_hi >= 1.0 {
                continue;
            }
            let fd = central_4th_order(|x| lda_pz(x).unwrap().v_xc(), n, h);
            let exact = lda_pz_fxc(n);
            let rel = (exact - fd).abs() / fd.abs();
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-9,
                "PZ f_xc mismatch at n={n:.6e}: exact={exact:.16e}, fd={fd:.16e}, rel={rel:.3e}"
            );
        }
        assert!(max_rel < 1e-9, "max PZ rel={max_rel:.3e}");
    }

    #[test]
    fn lda_pw_fxc_matches_central_fd_of_unpolarized_pw() {
        let densities: Vec<f64> = (0..=80)
            .map(|i| 10.0_f64.powf(-6.0 + 8.0 * (i as f64) / 80.0))
            .collect();
        let v_pw = |n: f64| {
            let grid = Array3::from_elem([1, 1, 1], n);
            unpolarized_pw(&grid, 1.0).unwrap().potential[[0, 0, 0]]
        };
        let mut max_rel = 0.0_f64;
        for n in densities {
            let h = n * 1e-4;
            let fd = central_4th_order(v_pw, n, h);
            let exact = lda_pw_fxc(n);
            let rel = (exact - fd).abs() / fd.abs();
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-9,
                "PW92 f_xc mismatch at n={n:.6e}: exact={exact:.16e}, fd={fd:.16e}, rel={rel:.3e}"
            );
        }
        assert!(max_rel < 1e-9, "max PW92 rel={max_rel:.3e}");
    }

    #[test]
    fn lda_fxc_thresholds_and_fail_closed_guards() {
        let off = dft_numerics::switches::RunConfig::from_pairs(&[("xc_screen_negative", "off")])
            .unwrap();
        let _scope = off.enter();

        for n in [-1e-14, 0.0, 1e-12, DENSITY_THRESHOLD] {
            assert_eq!(lda_pz_fxc(n), 0.0);
            assert_eq!(lda_pw_fxc(n), 0.0);
        }
        assert!(lda_pz_fxc(f64::NAN).is_nan());
        assert!(lda_pw_fxc(f64::INFINITY).is_nan());

        let grid = [0.0, 1e-10, 0.05, 0.5, 5.0];
        let pz = lda_fxc_on_grid(XcFunctional::LdaPz, &grid).unwrap();
        let pw = lda_fxc_on_grid(XcFunctional::LdaPw, &grid).unwrap();
        assert_eq!(pz.len(), grid.len());
        assert_eq!(pw.len(), grid.len());
        assert_eq!(pz[0], 0.0);
        assert_eq!(pz[1], 0.0);
        assert!(pz[2] < 0.0 && pw[2] < 0.0);
        for ((&n, &pzv), &pwv) in grid.iter().zip(&pz).zip(&pw) {
            assert_eq!(pzv, lda_pz_fxc(n));
            assert_eq!(pwv, lda_pw_fxc(n));
        }

        // Non-LDA functional rejected cleanly.
        assert!(matches!(
            lda_fxc_on_grid(XcFunctional::Pbe, &grid),
            Err(PhysicsError::Xc(_))
        ));
        // Invalid negative or nonfinite density rejected cleanly.
        assert!(matches!(
            lda_fxc_on_grid(XcFunctional::LdaPz, &[-1e-5]),
            Err(PhysicsError::Density(_))
        ));
        assert!(matches!(
            lda_fxc_on_grid(XcFunctional::LdaPw, &[f64::NAN]),
            Err(PhysicsError::Density(_))
        ));
    }
}
