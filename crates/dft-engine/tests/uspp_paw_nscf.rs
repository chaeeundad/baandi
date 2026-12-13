//! USPP-PAW-NSCF-BANDS gates of the fixed-density (NSCF, bands, DOS) solve
//! with ultrasoft and PAW datasets (ADR 0067 decision 10, stage S5):
//!
//! - reproduction: the NSCF at the SCF k points from the SCF's delivered
//!   total density (and, for PAW, its delivered `rho_ij`, frozen) reproduces
//!   the SCF's occupied eigenvalues, `becsum` / PAW `rho_ij` and augmentation
//!   charge at a tight stop, on the single grid and the 8x dual grid;
//! - S-metric checks: fresh `max |X^H S X - I| <= 1e-12`, per-band `x^H x +
//!   sum rho q = 1`, fresh generalized residuals within the tolerance;
//! - Q = 0 oracle: an ultrasoft file with all augmentation functions zero
//!   gives the norm-conserving NSCF eigenvalues of the same projectors at
//!   off-mesh k points (independent NC fixed-density path);
//! - k independence: a k point solved alone or inside a path gives the same
//!   bands;
//! - unsupported combinations fail closed by name (PAW without the frozen
//!   state, dense/Chebyshev solvers, collinear spin).
//!
//! Synthetic datasets only (SYNTHETIC "Xx", never QE evidence); the QE 7.6
//! comparison with real GBRV / PSlibrary files is recorded under
//! `tests/reference/uspp-paw/nscf-bands-2026-12-13/`.
use dft_engine::{
    GammaReal, ScfOptions, SpeciesPotential,
    refscf::{
        k_driver,
        nscf::{
            AugmentedScfState, BandOptions, BandSolver, NscfResult, nscf_bands_augmented_with,
            nscf_bands_with, nscf_with,
        },
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::data::erf;
use dft_upf::Pseudopotential;
use std::f64::consts::PI;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn us_text(z: f64, rc: f64, aug: Option<f64>, functional: &str) -> String {
    let points = 401;
    let (end, r0) = (12.0_f64, 0.02_f64);
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * erf(r / rc) / r
            }
        })
        .collect();
    let ls = [0usize, 0, 1];
    let mut betas = String::new();
    for (i, &l) in ls.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let augmentation = aug.map(|scale| {
        let w = 1.2_f64;
        let amp = |i: usize, j: usize| scale * (0.25 + 0.05 * i as f64 + 0.04 * j as f64);
        let mut q = vec![0.; 9];
        let mut body = String::new();
        for i in 0..3 {
            for j in i..3 {
                if ls[i] == ls[j] {
                    let v = amp(i, j) * PI.sqrt() * w.powi(3) / 4.;
                    q[i * 3 + j] = v;
                    q[j * 3 + i] = v;
                }
                for l in (ls[i].abs_diff(ls[j])..=ls[i] + ls[j]).step_by(2) {
                    let v: Vec<f64> = r
                        .iter()
                        .map(|&r| {
                            amp(i, j)
                                * (1. + 0.2 * l as f64)
                                * r.powi(l as i32 + 2)
                                * (-r * r / (w * w)).exp()
                        })
                        .collect();
                    body.push_str(&format!(
                        "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                        array(&v),
                        a = i + 1,
                        b = j + 1
                    ));
                }
            }
        }
        format!(
            "<PP_AUGMENTATION q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION>",
            array(&q)
        )
    });
    let (kind, us) = if aug.is_some() {
        ("US", "T")
    } else {
        ("NC", "F")
    };
    let chi = |l: i32, a: f64| {
        array(
            &r.iter()
                .map(|r| r.powi(l + 1) * (-a * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC test data, no real element.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="{kind}" relativistic="scalar" is_ultrasoft="{us}" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>{}</PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&local),
        augmentation.unwrap_or_default(),
        chi(0, 0.6),
        chi(1, 0.5),
        array(&rho),
    )
}

const LS: [usize; 3] = [0, 0, 1];
/// Partial-wave matching radius and compensation-function radius (Bohr).
const RA: f64 = 1.5;

fn ps_wave(i: usize, r: f64) -> f64 {
    r.powi(LS[i] as i32 + 1) * (-r * r / 2.).exp() * (1. + 0.1 * i as f64)
}
fn sharp() -> bool {
    false
}
fn ae_wave(i: usize, r: f64) -> f64 {
    let d = if r >= RA {
        0.
    } else {
        let (a0, a1) = if sharp() { (0.3, 0.05) } else { (0.04, 0.01) };
        (a0 + a1 * i as f64) * r.powi(LS[i] as i32 + 1) * (RA * RA - r * r).powi(3)
    };
    ps_wave(i, r) + d
}
/// Compensation shape `g_L(r) = r^(L+2) (RA^2 - r^2)^4` (C^3, compact).
fn shape(l: usize, r: f64) -> f64 {
    if r >= RA {
        0.
    } else {
        r.powi(l as i32 + 2) * (RA * RA - r * r).powi(4)
    }
}
/// Composite Simpson on [0, RA] of an analytic function (mesh independent).
fn simpson(f: impl Fn(f64) -> f64) -> f64 {
    let m = 20_000;
    let h = RA / m as f64;
    let mut s = f(0.) + f(RA);
    for k in 1..m {
        s += f(k as f64 * h) * if k % 2 == 1 { 4. } else { 2. };
    }
    s * h / 3.
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Genuine PAW: multipole-matched compensation charges, distinct cores.
    Paw,
    /// PAW with `n1 = n~1` (Delta E = 0).
    PawLimit,
    /// The limit file read as ultrasoft (no PP_PAW / PP_FULL_WFC).
    UsLimit,
}

/// Synthetic dataset text. Gaussian ion of charge `z`, projectors l = 0, 0, 1
/// with `D^0 = [[2, 0.4, 0], [0.4, 4, 0], [0, 0, 6]] Ry + shift`, PS partial
/// waves `r^(l+1) exp(-r^2/2)`, AE = PS + a compact `(RA^2 - r^2)^3` term.
fn paw_text(kind: Kind, z: f64, functional: &str, shift: Option<(usize, usize, f64)>) -> String {
    let (rmin, dx, rmax) = (2e-4_f64, 0.02_f64, 12.0_f64);
    let points = ((rmax / rmin).ln() / dx) as usize + 1;
    let r: Vec<f64> = (0..points).map(|i| rmin * (i as f64 * dx).exp()).collect();
    let rab: Vec<f64> = r.iter().map(|r| r * dx).collect();
    let iraug = r.iter().position(|&x| x >= RA).unwrap() + 1;
    let rc = 1.6;
    let local: Vec<f64> = r.iter().map(|&r| -2. * z * erf(r / rc) / r).collect();
    let np = LS.len();
    let mut betas = String::new();
    for (i, &l) in LS.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\" ultrasoft_cutoff_radius=\"{RA}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let mut dij = vec![0.; np * np];
    for (i, j, v) in [(0, 0, 2.), (0, 1, 0.4), (1, 1, 4.), (2, 2, 6.)] {
        dij[i * np + j] = v;
        dij[j * np + i] = v;
    }
    if let Some((i, j, h)) = shift {
        dij[i * np + j] += h;
        if i != j {
            dij[j * np + i] += h;
        }
    }
    // Multipoles m_ij^L = int r^L (AE AE - PS PS) dr and the shape norms.
    let moment = |i: usize, j: usize, l: usize| {
        simpson(|x| {
            x.powi(l as i32) * (ae_wave(i, x) * ae_wave(j, x) - ps_wave(i, x) * ps_wave(j, x))
        })
    };
    let mut q = vec![0.; np * np];
    let mut body = String::new();
    for i in 0..np {
        for j in i..np {
            if LS[i] == LS[j] {
                let v = moment(i, j, 0);
                q[i * np + j] = v;
                q[j * np + i] = v;
            }
            for l in (LS[i].abs_diff(LS[j])..=LS[i] + LS[j]).step_by(2) {
                let v: Vec<f64> = match kind {
                    Kind::Paw => {
                        let norm = simpson(|x| x.powi(l as i32) * shape(l, x));
                        let m = moment(i, j, l);
                        r.iter().map(|&x| m * shape(l, x) / norm).collect()
                    }
                    Kind::PawLimit | Kind::UsLimit => r
                        .iter()
                        .map(|&x| ae_wave(i, x) * ae_wave(j, x) - ps_wave(i, x) * ps_wave(j, x))
                        .collect(),
                };
                body.push_str(&format!(
                    "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                    array(&v),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
    }
    let paw = kind != Kind::UsLimit;
    let aug_attrs = if paw {
        format!(
            "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\" shape=\"PSQ\" cutoff_r=\"{RA}\" cutoff_r_index=\"{iraug}\" l_max_aug=\"2\""
        )
    } else {
        "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"".to_string()
    };
    let chi = |l: i32, a: f64| {
        array(
            &r.iter()
                .map(|r| r.powi(l + 1) * (-a * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    // Cores: AE 2 electrons in a Gaussian; PS a smooth partial core.
    let ae_core: Vec<f64> = r
        .iter()
        .map(|&x| {
            let a: f64 = if sharp() { 6. } else { 0.6 };
            2. * (a / PI).powf(1.5) * (-a * x * x).exp()
        })
        .collect();
    let ps_core: Vec<f64> = match kind {
        Kind::Paw => r.iter().map(|&x| 0.05 * (-x * x / 0.8).exp()).collect(),
        _ => ae_core.clone(),
    };
    let (pseudo_type, is_paw) = if paw { ("PAW", "T") } else { ("US", "F") };
    let mut paw_sections = String::new();
    if paw {
        let mut full = String::new();
        for (i, &l) in LS.iter().enumerate() {
            let ae: Vec<f64> = r.iter().map(|&x| ae_wave(i, x)).collect();
            let ps: Vec<f64> = r.iter().map(|&x| ps_wave(i, x)).collect();
            full.push_str(&format!(
                "<PP_AEWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_AEWFC.{k}><PP_PSWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_PSWFC.{k}>",
                array(&ae),
                array(&ps),
                k = i + 1
            ));
        }
        paw_sections = format!(
            "<PP_FULL_WFC number_of_wfc=\"{np}\">{full}</PP_FULL_WFC><PP_PAW paw_data_format=\"2\" core_energy=\"-3.5\"><PP_OCCUPATIONS size=\"{np}\">2 0 2</PP_OCCUPATIONS><PP_AE_NLCC>{}</PP_AE_NLCC></PP_PAW>",
            array(&ae_core)
        );
    }
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC test data, no real element.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="{pseudo_type}" relativistic="scalar" is_ultrasoft="T" is_paw="{is_paw}" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="T" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="{np}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="{xmin}" rmax="{rmax}" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_NLCC>{}</PP_NLCC><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>{}</PP_DIJ><PP_AUGMENTATION {aug_attrs}><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION></PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC>{paw_sections}<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&ps_core),
        array(&local),
        array(&dij),
        array(&q),
        chi(0, 0.6),
        chi(1, 0.5),
        array(&rho),
        xmin = rmin.ln(),
    )
}

fn uspp(scale: f64) -> Pseudopotential {
    dft_upf::parse_upf_any_class(&us_text(4., 1.6, Some(scale), "SLA PZ")).unwrap()
}
fn nc() -> Pseudopotential {
    dft_upf::parse_upf(&us_text(4., 1.6, None, "SLA PZ")).unwrap()
}
fn paw() -> Pseudopotential {
    dft_upf::parse_upf_any_class(&paw_text(Kind::Paw, 4., "SLA PZ", None)).unwrap()
}
#[allow(dead_code)]
fn unused_kinds() -> [Kind; 2] {
    [Kind::PawLimit, Kind::UsLimit]
}

fn serial() -> dft_engine::refscf::metric::Serial {
    dft_engine::refscf::metric::Serial
}
fn fcc() -> (Cell, Vec<Atom>) {
    let a = 10.0;
    (
        Cell::from_user_rows_bohr([
            [0.0, a / 2.0, a / 2.0],
            [a / 2.0, 0.0, a / 2.0],
            [a / 2.0, a / 2.0, 0.0],
        ])
        .unwrap(),
        vec![Atom::new("Xx", [0.0; 3]), Atom::new("Xx", [0.25; 3])],
    )
}
fn skewed() -> (Cell, Vec<Atom>) {
    (
        Cell::from_user_rows_bohr([[6.5, 0., 0.], [0.4, 6.8, 0.], [0., 0.3, 7.1]]).unwrap(),
        vec![
            Atom::new("Xx", [0.13, 0.21, 0.32]),
            Atom::new("Xx", [0.61, 0.55, 0.71]),
        ],
    )
}
fn klist() -> Vec<KPoint> {
    vec![
        KPoint {
            fractional: [0.; 3],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.25, -0.125, 0.0],
            weight: 0.75,
        },
    ]
}
/// Off-mesh path points (not in the SCF list).
fn path() -> Vec<KPoint> {
    [[0.5, 0., 0.5], [0.375, 0.375, 0.75], [0.1, 0.2, -0.3]]
        .into_iter()
        .map(|fractional| KPoint {
            fractional,
            weight: 1. / 3.,
        })
        .collect()
}
/// `dual`: 8x density cutoff (dual grid); otherwise the single 4x grid.
fn options(bands: usize, dual: bool) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 1.5,
        density_cutoff_hartree: dual.then_some(12.0),
        bands: Some(bands),
        max_iterations: 150,
        gamma_real: GammaReal::Off,
        ..Default::default()
    }
}
fn tight() -> Profile {
    Profile {
        threshold_ry: 1e-14,
        ..Profile::default()
    }
}
fn input<'a>(
    cell: &'a Cell,
    atoms: &'a [Atom],
    potentials: &'a [SpeciesPotential<'a>],
    options: &'a ScfOptions,
) -> StartInput<'a> {
    StartInput {
        cell,
        atoms,
        potentials,
        options,
    }
}

/// A converged tight SCF and its frozen augmented state with reproduction data.
fn scf(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    o: &ScfOptions,
) -> (dft_engine::ScfResult, AugmentedScfState) {
    let run = k_driver::run_with(
        input(cell, atoms, potentials, o),
        tight(),
        &klist(),
        &serial(),
    )
    .unwrap();
    assert!(run.outcome.converged, "{}", run.exit_reason);
    let r = run.outcome.result;
    let mut state = AugmentedScfState::from_report(r.uspp_report().expect("USPP report"));
    state.scf_points = r.k_points.iter().map(|k| k.point).collect();
    state.scf_eigenvalues = r
        .k_points
        .iter()
        .map(|k| k.solution.eigenvalues.clone())
        .collect();
    (r, state)
}

/// Shared S-metric checks of an augmented result; returns max residual.
fn check_metric(result: &NscfResult, tolerance: f64, label: &str) -> f64 {
    let a = result.augmented.as_ref().expect("augmented record");
    assert!(a.min_overlap_eigenvalue > 1e-8, "{label}");
    assert!(
        a.max_s_orthonormality_defect <= 1e-12,
        "{label}: S defect {:e}",
        a.max_s_orthonormality_defect
    );
    let mut s_norm = 0_f64;
    for (soft, aug) in a.band_soft_norm[0].iter().zip(&a.band_augmentation[0]) {
        for (x, q) in soft.iter().zip(aug) {
            s_norm = s_norm.max((x + q - 1.).abs());
        }
    }
    assert!(s_norm <= 1e-12, "{label}: band S-norm defect {s_norm:e}");
    let residual = result.channels[0]
        .iter()
        .flat_map(|b| b.residuals.iter().copied())
        .fold(0., f64::max);
    assert!(residual <= tolerance, "{label}: residual {residual:e}");
    residual
}

fn max_block_difference(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

/// Reproduction at the SCF points: occupied eigenvalues, becsum / rho_ij and
/// the augmentation charge; then an off-mesh path. USPP and PAW, single grid
/// and dual grid.
fn reproduction(kind: &str, dual: bool) {
    let pp = if kind == "paw" { paw() } else { uspp(1.0) };
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let (cell, atoms) = fcc();
    let o = options(6, dual);
    let (r, state) = scf(&cell, &atoms, &potentials, &o);
    let label = format!("{kind} dual={dual}");
    let tolerance = 1e-9;
    let nscf = nscf_bands_augmented_with(
        input(&cell, &atoms, &potentials, &o),
        std::slice::from_ref(&r.density),
        &state,
        &state.scf_points.clone(),
        BandOptions::new(8, tolerance, BandSolver::Davidson),
        &serial(),
    )
    .unwrap();
    let residual = check_metric(&nscf, tolerance, &label);
    let a = nscf.augmented.as_ref().unwrap();
    assert_eq!(a.class, if kind == "paw" { "paw" } else { "ultrasoft" });
    assert_eq!(a.paw_rho_frozen, kind == "paw");
    assert_eq!(a.dense_grid, state.dense_grid, "{label}");
    assert_eq!(a.smooth_grid, state.smooth_grid, "{label}");
    assert_eq!(dual, a.smooth_grid != a.dense_grid, "{label}");
    let deviation = a.scf_eigenvalue_max_deviation_ha.expect("SCF points");
    let aug = a.insulator_augmentation_charge.unwrap();
    let aug_error = (aug - state.augmentation_charge).abs();
    let becsum = a.insulator_becsum.as_ref().unwrap();
    let rho_error = state
        .paw_rho
        .as_ref()
        .map(|rho| max_block_difference(becsum, &rho[0]));
    let electrons: f64 = nscf
        .points
        .iter()
        .enumerate()
        .map(|(k, p)| {
            (0..4)
                .map(|n| 2. * p.weight * (a.band_soft_norm[0][k][n] + a.band_augmentation[0][k][n]))
                .sum::<f64>()
        })
        .sum();
    println!(
        "NSCF-AUG {label}: max |eps_NSCF - eps_SCF| (occupied) = {deviation:.3e} Ha; |aug - aug_SCF| = {aug_error:.3e} e (aug {aug:.9} e); max |rho_ij - rho_ij(SCF)| = {rho_error:?}; electrons {electrons:.14} (N = 8); S defect {:.2e}; lambda_min(S) {:.4}; residual {residual:.2e} Ha; grids dense {:?} smooth {:?}; Davidson calls {:?}",
        a.max_s_orthonormality_defect,
        a.min_overlap_eigenvalue,
        a.dense_grid,
        a.smooth_grid,
        nscf.stats[0]
            .iter()
            .map(|s| s.iterations)
            .collect::<Vec<_>>()
    );
    assert!(
        deviation <= 1e-8,
        "{label}: eigenvalue deviation {deviation:e}"
    );
    assert!(
        aug_error <= 1e-8,
        "{label}: augmentation charge {aug_error:e}"
    );
    // rho_ij of the NSCF bands (at V[n_out], D[rho_out]) against the SCF's
    // delivered rho_out (bands at V[n_in], D[rho_in]): first order in the
    // SCF residual at the 1e-14 Ry stop, like the eigenvalues.
    if let Some(e) = rho_error {
        assert!(e <= 1e-7, "{label}: rho_ij {e:e}");
    }
    assert!(
        (electrons - 8.).abs() <= 1e-10,
        "{label}: electrons {electrons}"
    );
    // Off-mesh path: certified, S-orthonormal; a point alone equals the
    // same point inside the path (k independence of the frozen state).
    let points = path();
    let along = nscf_bands_augmented_with(
        input(&cell, &atoms, &potentials, &o),
        std::slice::from_ref(&r.density),
        &state,
        &points,
        BandOptions::new(8, tolerance, BandSolver::Davidson),
        &serial(),
    )
    .unwrap();
    check_metric(&along, tolerance, &format!("{label} path"));
    assert!(
        along
            .augmented
            .as_ref()
            .unwrap()
            .scf_eigenvalue_max_deviation_ha
            .is_none()
    );
    let alone = nscf_bands_augmented_with(
        input(&cell, &atoms, &potentials, &o),
        std::slice::from_ref(&r.density),
        &state,
        &[KPoint {
            weight: 1.,
            ..points[2]
        }],
        BandOptions::new(8, tolerance, BandSolver::Davidson),
        &serial(),
    )
    .unwrap();
    let split = along.channels[0][2]
        .eigenvalues
        .iter()
        .zip(&alone.channels[0][0].eigenvalues)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!("NSCF-AUG {label}: path point alone vs in path {split:.2e} Ha");
    assert!(split <= 1e-9, "{label}: k independence {split:e}");
}

#[test]
#[ignore = "debug runtime over 10 s; release: cargo test --release -p dft-engine --test uspp_paw_nscf -- --ignored --nocapture"]
fn uspp_nscf_reproduces_the_scf_on_the_single_grid() {
    reproduction("uspp", false);
}
#[test]
#[ignore = "debug runtime over 10 s; release: cargo test --release -p dft-engine --test uspp_paw_nscf -- --ignored --nocapture"]
fn uspp_nscf_reproduces_the_scf_on_the_dual_grid() {
    reproduction("uspp", true);
}
#[test]
#[ignore = "debug runtime over 10 s; release: cargo test --release -p dft-engine --test uspp_paw_nscf -- --ignored --nocapture"]
fn paw_nscf_reproduces_the_scf_with_frozen_rho_ij() {
    reproduction("paw", true);
}

/// Q = 0: an ultrasoft file with zero augmentation is the norm-conserving
/// problem of the same projectors (S = 1, D_eff = D0); the generalized NSCF
/// must give the independent NC fixed-density eigenvalues at off-mesh k.
#[test]
#[ignore = "debug runtime over 10 s; release: cargo test --release -p dft-engine --test uspp_paw_nscf -- --ignored --nocapture"]
fn q_zero_ultrasoft_nscf_matches_the_norm_conserving_nscf() {
    let (cell, atoms) = skewed();
    let nc_pp = nc();
    let us_pp = uspp(0.0);
    let ncp = [SpeciesPotential {
        label: "Xx",
        potential: &nc_pp,
    }];
    let usp = [SpeciesPotential {
        label: "Xx",
        potential: &us_pp,
    }];
    let o = options(8, false);
    let run = k_driver::run_with(
        input(&cell, &atoms, &ncp, &o),
        Profile::default(),
        &klist(),
        &serial(),
    )
    .unwrap();
    assert!(run.outcome.converged);
    let density = run.outcome.result.density;
    let reference = nscf_with(
        input(&cell, &atoms, &ncp, &o),
        std::slice::from_ref(&density),
        &path(),
        8,
        1e-9,
        &serial(),
    )
    .unwrap();
    // No frozen state: the ultrasoft path through the ordinary NSCF entry.
    let us = nscf_bands_with(
        input(&cell, &atoms, &usp, &o),
        std::slice::from_ref(&density),
        &path(),
        BandOptions::new(8, 1e-9, BandSolver::Davidson),
        &serial(),
        &mut dft_engine::refscf::nscf::NoStore,
    )
    .unwrap();
    check_metric(&us, 1e-9, "Q=0");
    let a = us.augmented.as_ref().unwrap();
    assert!(
        a.band_augmentation[0]
            .iter()
            .flatten()
            .all(|q| q.abs() <= 1e-14)
    );
    let mut worst = 0_f64;
    for (x, y) in reference.channels[0].iter().zip(&us.channels[0]) {
        for (a, b) in x.eigenvalues.iter().zip(&y.eigenvalues) {
            worst = worst.max((a - b).abs());
        }
    }
    println!("NSCF-AUG Q=0 vs NC NSCF: max |d eps| = {worst:.3e} Ha");
    assert!(worst <= 1e-8, "Q=0: {worst:e}");
}

#[test]
fn unsupported_combinations_fail_closed() {
    let (cell, atoms) = fcc();
    let pp = paw();
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let o = options(8, false);
    // A uniform density with the right charge (no SCF needed to reach the
    // rejections, which come before any solve).
    let dims = [15, 15, 15];
    let n = 8. / cell.volume_bohr3();
    let density = dft_physics::data::Array3::from_elem(dims, n);
    let message = |r: Result<NscfResult, dft_engine::ScfError>| match r {
        Err(e) => e.to_string(),
        Ok(_) => "accepted".into(),
    };
    // PAW without the SCF's rho_ij.
    let m = message(nscf_bands_with(
        input(&cell, &atoms, &potentials, &o),
        std::slice::from_ref(&density),
        &path(),
        BandOptions::new(8, 1e-8, BandSolver::Davidson),
        &serial(),
        &mut dft_engine::refscf::nscf::NoStore,
    ));
    println!("NSCF-AUG rejection: {m}");
    assert!(m.contains("PAW NSCF") && m.contains("rho_ij"), "{m}");
    let us_pp = uspp(1.0);
    let usp = [SpeciesPotential {
        label: "Xx",
        potential: &us_pp,
    }];
    for solver in [BandSolver::Dense, BandSolver::Chebyshev] {
        let m = message(nscf_bands_with(
            input(&cell, &atoms, &usp, &o),
            std::slice::from_ref(&density),
            &path(),
            BandOptions::new(8, 1e-8, solver),
            &serial(),
            &mut dft_engine::refscf::nscf::NoStore,
        ));
        println!("NSCF-AUG rejection: {m}");
        assert!(m.contains("davidson"), "{m}");
    }
    let half = density.mapv(|v| 0.5 * v);
    let m = message(nscf_bands_with(
        input(&cell, &atoms, &usp, &o),
        &[half.clone(), half],
        &path(),
        BandOptions::new(8, 1e-8, BandSolver::Davidson),
        &serial(),
        &mut dft_engine::refscf::nscf::NoStore,
    ));
    println!("NSCF-AUG rejection: {m}");
    assert!(m.contains("collinear"), "{m}");
    // The norm-conserving fixed-density start keeps its dual-grid rejection.
    let nc_pp = nc();
    let ncp = [SpeciesPotential {
        label: "Xx",
        potential: &nc_pp,
    }];
    let m = message(nscf_bands_with(
        input(&cell, &atoms, &ncp, &options(8, true)),
        std::slice::from_ref(&density),
        &path(),
        BandOptions::new(8, 1e-8, BandSolver::Davidson),
        &serial(),
        &mut dft_engine::refscf::nscf::NoStore,
    ));
    assert!(m.contains("dual density grid"), "{m}");
}
