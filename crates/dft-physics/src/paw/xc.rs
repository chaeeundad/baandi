//! Pointwise XC for the one-centre radial x angular grid (design 7.3,
//! item 3). Evaluation goes through BAANDI's existing functionals:
//! [`crate::xc::lda_pz`] (Slater + PZ81, unpolarized) and the `xcx` library
//! (`LdaX + LdaCPw` = Slater + PW92, `GgaXPbe + GgaCPbe` = PBE), each for
//! unpolarized and collinear spin where available.
//!
//! Screening is the convention of `gga.rs` / `spin.rs`: a point whose total
//! density is at or below [`crate::xc::DENSITY_THRESHOLD`] contributes
//! nothing (energy and every derivative zero). Pseudo one-centre densities
//! may be negative in places; such points are screened, as on the plane-wave
//! grid.
use super::PawError;
use crate::xc::DENSITY_THRESHOLD;
use xcx::{Functional, FunctionalId, Spin, XcInput};

/// One-centre functional.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PawXc {
    /// Slater exchange + Perdew-Zunger 1981 correlation (unpolarized only).
    LdaPz,
    /// Slater exchange + Perdew-Wang 1992 correlation.
    LdaPw,
    /// Perdew-Burke-Ernzerhof GGA.
    Pbe,
}

impl PawXc {
    pub fn is_gga(self) -> bool {
        self == Self::Pbe
    }
}

/// Energy per volume `n eps_xc` and first derivatives per point.
pub(crate) struct XcOut {
    pub energy_density: Vec<f64>,
    /// `nspin` values per point.
    pub vrho: Vec<f64>,
    /// GGA only: 1 (unpolarized: d/d sigma) or 3 (uu, ud, dd) per point.
    pub vsigma: Vec<f64>,
}

/// `rho`: `nspin` values per point (interleaved up, down). `sigma` (GGA):
/// 1 or 3 contracted gradients per point.
pub(crate) fn evaluate(
    xc: PawXc,
    nspin: usize,
    rho: &[f64],
    sigma: &[f64],
) -> Result<XcOut, PawError> {
    let np = rho.len() / nspin;
    let ns = if nspin == 1 { 1 } else { 3 };
    let mut rho_s = rho.to_vec();
    let mut sigma_s = sigma.to_vec();
    let mut screened = vec![false; np];
    for (p, flag) in screened.iter_mut().enumerate() {
        let total: f64 = rho[nspin * p..nspin * (p + 1)].iter().sum();
        if total <= DENSITY_THRESHOLD {
            *flag = true;
            rho_s[nspin * p..nspin * (p + 1)].fill(0.0);
            if xc.is_gga() {
                sigma_s[ns * p..ns * (p + 1)].fill(0.0);
            }
        }
    }
    let mut out = match xc {
        PawXc::LdaPz => {
            if nspin != 1 {
                return Err(PawError::Unsupported(
                    "LDA-PZ with collinear spin (use LdaPw)",
                ));
            }
            let mut energy_density = vec![0.0; np];
            let mut vrho = vec![0.0; np];
            for p in 0..np {
                if screened[p] {
                    continue;
                }
                let point = crate::xc::lda_pz(rho_s[p]).map_err(|e| PawError::Xc(e.to_string()))?;
                energy_density[p] = rho_s[p] * point.eps_xc();
                vrho[p] = point.v_xc();
            }
            XcOut {
                energy_density,
                vrho,
                vsigma: Vec::new(),
            }
        }
        PawXc::LdaPw | PawXc::Pbe => {
            let spin = if nspin == 1 {
                Spin::Unpolarized
            } else {
                Spin::Polarized
            };
            let (x, c) = if xc == PawXc::Pbe {
                (FunctionalId::GgaXPbe, FunctionalId::GgaCPbe)
            } else {
                (FunctionalId::LdaX, FunctionalId::LdaCPw)
            };
            let input = if xc.is_gga() {
                XcInput::gga(&rho_s, &sigma_s)
            } else {
                XcInput::lda(&rho_s)
            };
            let run = |id| {
                Functional::new(id, spin)
                    .and_then(|f| f.eval(np, &input))
                    .map_err(|e| PawError::Xc(e.to_string()))
            };
            let rx = run(x)?;
            let rc = if xc.is_gga() && nspin == 1 && unpolarized_c_through_polarized() {
                pbe_c_unpolarized_through_polarized(np, &rho_s, &sigma_s)?
            } else {
                run(c)?
            };
            let energy_density = (0..np)
                .map(|p| {
                    let total: f64 = rho_s[nspin * p..nspin * (p + 1)].iter().sum();
                    total * (rx.exc[p] + rc.exc[p])
                })
                .collect();
            let vrho = rx.vrho.iter().zip(&rc.vrho).map(|(a, b)| a + b).collect();
            let vsigma = if xc.is_gga() {
                rx.vsigma
                    .iter()
                    .zip(&rc.vsigma)
                    .map(|(a, b)| a + b)
                    .collect()
            } else {
                Vec::new()
            };
            XcOut {
                energy_density,
                vrho,
                vsigma,
            }
        }
    };
    for (p, &flag) in screened.iter().enumerate() {
        if flag {
            out.energy_density[p] = 0.0;
            out.vrho[nspin * p..nspin * (p + 1)].fill(0.0);
            if xc.is_gga() {
                out.vsigma[ns * p..ns * (p + 1)].fill(0.0);
            }
        }
    }
    if out
        .energy_density
        .iter()
        .chain(&out.vrho)
        .chain(&out.vsigma)
        .any(|v| !v.is_finite())
    {
        return Err(PawError::NonFinite);
    }
    Ok(out)
}

/// PAW-SPEED 4 (switch `PAW_XC_UNPOLARIZED_C`): evaluate the unpolarized PBE
/// correlation through the library's spin-polarized path with equal
/// channels (`n_up = n_down = n/2`, `sigma_uu = sigma_ud = sigma_dd =
/// sigma/4`), mapping the derivatives back by the chain rule
/// (`v_rho = (v_up + v_down)/2`, `v_sigma = (v_uu + v_ud + v_dd)/4`). The
/// library's unpolarized dual-number path runs into subnormal intermediates
/// for a wide range of one-centre densities (measured 3.7x slower than with
/// flush-to-zero, and than the polarized path); the polarized path does not.
fn unpolarized_c_through_polarized() -> bool {
    use dft_numerics::switches::{Id, choice};
    choice(Id::PAW_XC_UNPOLARIZED_C) == "polarized"
}

fn pbe_c_unpolarized_through_polarized(
    np: usize,
    rho: &[f64],
    sigma: &[f64],
) -> Result<xcx::XcResult, PawError> {
    let rho2: Vec<f64> = rho.iter().flat_map(|&n| [0.5 * n, 0.5 * n]).collect();
    let sigma3: Vec<f64> = sigma
        .iter()
        .flat_map(|&s| [0.25 * s, 0.25 * s, 0.25 * s])
        .collect();
    let mut r = Functional::new(FunctionalId::GgaCPbe, Spin::Polarized)
        .and_then(|f| f.eval(np, &XcInput::gga(&rho2, &sigma3)))
        .map_err(|e| PawError::Xc(e.to_string()))?;
    r.vrho = (0..np)
        .map(|p| 0.5 * (r.vrho[2 * p] + r.vrho[2 * p + 1]))
        .collect();
    r.vsigma = (0..np)
        .map(|p| 0.25 * (r.vsigma[3 * p] + r.vsigma[3 * p + 1] + r.vsigma[3 * p + 2]))
        .collect();
    Ok(r)
}
