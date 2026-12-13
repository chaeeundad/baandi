//! USPP-S4a full-SCF gates of the ultrasoft and PAW analytic forces (ticket
//! USPP-S4, design `docs/roadmap/uspp-paw-design.md` 8.1 and 11.4 item 2):
//! central finite differences of converged total (or Mermin free) energies
//! against `dft_engine::forces`, `<= 1e-6 Ha/Bohr` per component, on
//! synthetic datasets (SYNTHETIC "Xx", generated at runtime; never a real
//! pseudopotential): ultrasoft LDA-PZ and PBE, PAW LDA-PZ with NLCC, PAW
//! collinear PBE Fermi-Dirac at a fixed moment, ultrasoft scalar
//! Fermi-Dirac, all on a skewed two-atom cell with a two-point k list and a
//! dual grid (`ecutrho = 8 ecutwfc`). Also: the norm-conserving path keeps
//! `augmentation == None` and its 8-entry ledger, and the term breakdown sums
//! to the total.
//!
//! The finite-difference cases take minutes in debug builds and are
//! `#[ignore]`d (ADR 0004); release command:
//! `cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored --nocapture`.
use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    refscf::{delivered, electronic, k_driver, profile::Profile},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::data::erf;
use dft_upf::Pseudopotential;
use std::f64::consts::PI;

/// Synthetic dataset text: Gaussian ion of charge `z`, projectors l = 0, 0, 1
/// (D^0 = [[2, 0.4, 0], [0.4, 4, 0], [0, 0, 6]] Ry), s/p atomic orbitals and a
/// Gaussian atomic charge. `aug = Some(scale)`: ultrasoft with
/// `Q_ij^L(r) = scale a_ij (1 + 0.2 L) r^(L+2) exp(-r^2 / w^2)`.
fn uspp_text(z: f64, rc: f64, aug: Option<f64>, functional: &str) -> String {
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

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
fn ps_wave(i: usize, r: f64) -> f64 {
    r.powi(LS[i] as i32 + 1) * (-r * r / 2.).exp() * (1. + 0.1 * i as f64)
}
thread_local! {
    /// The ORIGINAL first synthetic set (owner review of the softening):
    /// AE - PS amplitude 0.3 + 0.05 i and a tight AE core (alpha = 6).
    static SHARP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn sharp() -> bool {
    SHARP.with(|s| s.get())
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

#[allow(dead_code)]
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
fn dataset(kind: Kind, functional: &str) -> Pseudopotential {
    dft_upf::parse_upf_any_class(&paw_text(kind, 4., functional, None)).unwrap()
}

fn uspp(z: f64, scale: f64, functional: &str) -> Pseudopotential {
    dft_upf::parse_upf_any_class(&uspp_text(z, 1.6, Some(scale), functional)).unwrap()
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
fn skewed() -> (Cell, Vec<Atom>) {
    (
        Cell::from_user_rows_bohr([[6.5, 0., 0.], [0.4, 6.8, 0.], [0., 0.3, 7.1]]).unwrap(),
        vec![
            Atom::new("Xx", [0.13, 0.21, 0.32]),
            Atom::new("Xx", [0.61, 0.55, 0.71]),
        ],
    )
}
fn profile() -> Profile {
    Profile::from_standard_ha(5e-13).unwrap()
}
fn options(bands: usize, functional: Functional) -> ScfOptions {
    let profile = profile();
    ScfOptions {
        cutoff_hartree: 1.5,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        max_iterations: 200,
        functional,
        gamma_real: GammaReal::Off,
        standard: Some(StandardProfile {
            threshold_ha: profile.threshold_ry / 2.,
        }),
        verification: Verification::FixedPoint,
        ..Default::default()
    }
}

/// One converged state: energy (E, or F for Fermi-Dirac) and, on request,
/// the force record.
struct State {
    energy: f64,
    forces: Option<dft_engine::forces::ForceResult>,
}

#[derive(Clone)]
enum Driver {
    K,
    Electronic(electronic::Policy),
}

fn solve(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    driver: &Driver,
    forces: bool,
) -> State {
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: pp,
    }];
    let input = || StartInput {
        cell,
        atoms,
        potentials: &potentials,
        options,
    };
    let points = klist();
    match driver {
        Driver::K => {
            let run = k_driver::run_with(
                input(),
                profile(),
                &points,
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            assert!(run.outcome.converged, "{}", run.exit_reason);
            let mut outcome = run.outcome;
            let energy = outcome.result.total_hartree();
            let forces = forces.then(|| {
                let view = delivered::force_state(input(), &mut outcome).unwrap();
                dft_engine::forces(&view).unwrap()
            });
            State { energy, forces }
        }
        Driver::Electronic(policy) => {
            let mut run = electronic::run_with(
                input(),
                profile(),
                &points,
                policy.clone(),
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            assert!(run.converged);
            assert!(run.verification.as_ref().is_some_and(|v| v.passed()));
            let energy = run.thermodynamics.free_energy_ha;
            let forces = forces.then(|| {
                let view = delivered::electronic_state(input(), &mut run, &[]).unwrap();
                dft_engine::forces(&view).unwrap()
            });
            State { energy, forces }
        }
    }
}

/// Central differences of every Cartesian component of atom `moved` at step
/// `h` against the analytic forces; returns the largest deviation.
fn fd_case(label: &str, pp: &Pseudopotential, options: &ScfOptions, driver: Driver) -> f64 {
    let (cell, atoms) = skewed();
    let base = solve(&cell, &atoms, pp, options, &driver, true);
    let f = base.forces.expect("forces");
    let aug = f.augmentation.as_ref().expect("augmentation term");
    let breakdown = (0..atoms.len())
        .flat_map(|i| (0..3).map(move |a| (i, a)))
        .map(|(i, a)| {
            let sum = f.ewald[i][a] + f.local[i][a] + f.nonlocal[i][a] + f.core[i][a] + aug[i][a];
            (sum - f.values[i][a]).abs()
        })
        .fold(0., f64::max);
    assert!(breakdown <= 1e-12, "{label}: breakdown {breakdown:e}");
    let ids: Vec<_> = f.ledger.iter().map(|e| e.term_id).collect();
    assert!(ids.contains(&"uspp_overlap") && ids.contains(&"uspp_augmentation"));
    assert!(
        f.ledger.iter().all(|e| !e.active || e.force_available),
        "{label}: incomplete ledger"
    );
    let net = f.net_force.iter().fold(0., |m: f64, v| m.max(v.abs()));
    let h = 1e-3;
    let moved = 1;
    let mut worst = 0_f64;
    for axis in 0..3 {
        let energy = |s: f64| {
            let mut displaced = atoms.clone();
            let mut d = [0.; 3];
            d[axis] = s;
            let shift = cell.cartesian_bohr_to_fractional(d);
            for (v, dx) in displaced[moved].fractional_position.iter_mut().zip(shift) {
                *v += dx;
            }
            solve(&cell, &displaced, pp, options, &driver, false).energy
        };
        let fd = -(energy(h) - energy(-h)) / (2. * h);
        let analytic = f.values[moved][axis];
        let err = (analytic - fd).abs();
        worst = worst.max(err);
        println!(
            "S4a SCF FD {label} atom {moved} axis {axis}: analytic {analytic:+.10e} fd {fd:+.10e} |diff| {err:.2e} Ha/Bohr (nl+S {:+.3e}, aug {:+.3e}, local {:+.3e}, core {:+.3e})",
            f.nonlocal[moved][axis], aug[moved][axis], f.local[moved][axis], f.core[moved][axis]
        );
    }
    println!(
        "S4a SCF FD {label}: max |F - F_fd| {worst:.2e} Ha/Bohr; net force max {net:.2e} Ha/Bohr; E {:.12} Ha; quantity {}; verification {}",
        base.energy, f.quantity, f.verification
    );
    assert!(worst <= 1e-6, "{label}: {worst:e}");
    worst
}

#[test]
#[ignore = "full-SCF finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn uspp_lda_forces_match_scf_finite_differences() {
    let pp = uspp(4., 1.0, "SLA PZ");
    fd_case(
        "USPP LDA-PZ",
        &pp,
        &options(6, Functional::LdaPz),
        Driver::K,
    );
}

#[test]
#[ignore = "full-SCF finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn uspp_pbe_forces_match_scf_finite_differences() {
    let pp = uspp(4., 1.0, "SLA PW PBX PBC");
    fd_case("USPP PBE", &pp, &options(6, Functional::Pbe), Driver::K);
}

#[test]
#[ignore = "full-SCF finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn uspp_fermi_dirac_forces_match_free_energy_differences() {
    let pp = uspp(3., 1.0, "SLA PZ");
    fd_case(
        "USPP LDA-PZ Fermi-Dirac",
        &pp,
        &options(14, Functional::LdaPz),
        Driver::Electronic(electronic::Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 14,
        }),
    );
}

#[test]
#[ignore = "full-SCF finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn paw_lda_forces_match_scf_finite_differences() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    fd_case(
        "PAW LDA-PZ NLCC",
        &pp,
        &options(6, Functional::LdaPz),
        Driver::K,
    );
}

#[test]
#[ignore = "full-SCF finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn paw_collinear_pbe_forces_match_free_energy_differences() {
    let pp = dataset(Kind::Paw, "SLA PW PBX PBC");
    fd_case(
        "PAW PBE collinear FD fixed moment 2",
        &pp,
        &options(14, Functional::Pbe),
        Driver::Electronic(electronic::Policy::SpinFermiDirac {
            sector: dft_engine::collinear::SpinSector {
                n_up: 5,
                n_down: 3,
                axis_cartesian: [0., 0., 1.],
                initial_moment_seed: Some(0.3),
            },
            theta_ha: 0.01,
            constraint: dft_physics::occupations::Constraint::FixedMoment(2.),
            band_cap: 14,
        }),
    );
}

/// Net force on a discrete grid: the analytic net force equals minus the
/// derivative of the energy under a rigid translation of every atom (the
/// grid does not move with the atoms, so the discrete energy is not exactly
/// translation invariant: egg-box effect), and it falls as the dense
/// (`ecutrho`) grid is refined at fixed ecutwfc. Collinear PAW PBE (the
/// largest net force of the synthetic set) and ultrasoft PBE.
#[test]
#[ignore = "full-SCF finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn net_force_is_the_rigid_translation_derivative_and_falls_with_ecutrho() {
    let spin = Driver::Electronic(electronic::Policy::SpinFermiDirac {
        sector: dft_engine::collinear::SpinSector {
            n_up: 5,
            n_down: 3,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: Some(0.3),
        },
        theta_ha: 0.01,
        constraint: dft_physics::occupations::Constraint::FixedMoment(2.),
        band_cap: 14,
    });
    let paw = dataset(Kind::Paw, "SLA PW PBX PBC");
    let us = uspp(4., 1.0, "SLA PW PBX PBC");
    for (label, pp, bands, driver) in [
        ("PAW PBE collinear", &paw, 14, spin),
        ("USPP PBE", &us, 6, Driver::K),
    ] {
        let (cell, atoms) = skewed();
        let mut nets = Vec::new();
        for ecutrho in [12., 24., 48.] {
            let o = ScfOptions {
                density_cutoff_hartree: Some(ecutrho),
                ..options(bands, Functional::Pbe)
            };
            let base = solve(&cell, &atoms, pp, &o, &driver, true);
            let f = base.forces.unwrap();
            let net = f.net_force;
            if ecutrho == 12. {
                // Rigid translation along x of every atom.
                let h = 1e-3;
                let energy = |s: f64| {
                    let shift = cell.cartesian_bohr_to_fractional([s, 0., 0.]);
                    let moved: Vec<Atom> = atoms
                        .iter()
                        .map(|a| {
                            let mut a = a.clone();
                            for (v, d) in a.fractional_position.iter_mut().zip(shift) {
                                *v += d;
                            }
                            a
                        })
                        .collect();
                    solve(&cell, &moved, pp, &o, &driver, false).energy
                };
                let fd = -(energy(h) - energy(-h)) / (2. * h);
                let err = (fd - net[0]).abs();
                println!(
                    "S4a net force {label} ecutrho {ecutrho} Ha: sum F_x {:+.6e}, rigid-translation FD {fd:+.6e}, |diff| {err:.2e} Ha/Bohr",
                    net[0]
                );
                assert!(err <= 1e-6, "{label}: {err:e}");
            }
            let max = net.iter().fold(0., |m: f64, v| m.max(v.abs()));
            println!("S4a net force {label} ecutrho {ecutrho} Ha: max |sum F| {max:.2e} Ha/Bohr");
            nets.push(max);
        }
        assert!(
            nets[2] < nets[0],
            "{label}: net force does not fall: {nets:?}"
        );
    }
}

/// The norm-conserving path: no augmentation term, the 8-entry ledger.
#[test]
fn norm_conserving_forces_carry_no_augmentation_term() {
    let pp = dft_upf::parse_upf(&uspp_text(4., 1.6, None, "SLA PZ")).unwrap();
    let (cell, atoms) = skewed();
    let o = ScfOptions {
        density_cutoff_hartree: None,
        ..options(6, Functional::LdaPz)
    };
    let s = solve(&cell, &atoms, &pp, &o, &Driver::K, true);
    let f = s.forces.unwrap();
    assert!(f.augmentation.is_none());
    assert_eq!(f.ledger.len(), 8);
    assert!(
        f.ledger
            .iter()
            .all(|e| !e.term_id.starts_with("uspp") && e.term_id != "paw_one_center")
    );
}

/// MPI-DERIV parity of the augmented force pass (ticket MPI-DERIV gate,
/// applied to USPP-S4a): the same delivered state evaluated with a simulated
/// communicator of P = 1, 2, 3, 4 ranks (k and spin blocks distributed,
/// deterministic global block order) equals the replicated evaluation within
/// 1e-12 relative, total and every term. Each simulated rank rebuilds the
/// state with the serial (deterministic) SCF before it registers its
/// communicator, so every rank holds bit-identical orbitals.
#[test]
#[ignore = "full SCF per simulated rank (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives -- --ignored"]
fn augmented_force_pass_is_rank_count_independent() {
    let spin = Driver::Electronic(electronic::Policy::SpinFermiDirac {
        sector: dft_engine::collinear::SpinSector {
            n_up: 5,
            n_down: 3,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: Some(0.3),
        },
        theta_ha: 0.01,
        constraint: dft_physics::occupations::Constraint::FixedMoment(2.),
        band_cap: 14,
    });
    let paw = dataset(Kind::Paw, "SLA PW PBX PBC");
    let us = uspp(4., 1.0, "SLA PW PBX PBC");
    let (cell, atoms) = skewed();
    for (label, pp, bands, driver) in [
        ("USPP PBE k", &us, 6, Driver::K),
        ("PAW PBE collinear FD", &paw, 14, spin),
    ] {
        let o = options(bands, Functional::Pbe);
        let flat = |f: &dft_engine::forces::ForceResult| -> Vec<f64> {
            let aug = f.augmentation.as_ref().expect("augmentation term");
            [&f.values, &f.ewald, &f.local, &f.nonlocal, &f.core, aug]
                .into_iter()
                .flat_map(|t| t.iter().flatten().copied())
                .chain(f.net_force)
                .collect()
        };
        let reference = flat(&solve(&cell, &atoms, pp, &o, &driver, true).forces.unwrap());
        let scale = reference.iter().fold(0., |m: f64, v| m.max(v.abs()));
        for p in [1, 2, 3, 4] {
            let ranks = dft_mpi::simulate(p, |comm| {
                let comm = std::sync::Arc::new(comm.clone());
                let (energy, forces) = {
                    let s = solve_then_forces(&cell, &atoms, pp, &o, &driver, comm);
                    (s.energy, s.forces.unwrap())
                };
                (energy, flat(&forces))
            });
            for (rank, (_, values)) in ranks.iter().enumerate() {
                let dev = values
                    .iter()
                    .zip(&reference)
                    .fold(0., |m: f64, (a, b)| m.max((a - b).abs()));
                println!(
                    "S4a MPI-DERIV {label} P={p} rank {rank}: max |F_P - F_replicated| {dev:.2e} Ha/Bohr, relative {:.2e}",
                    dev / scale
                );
                assert!(dev <= 1e-12 * scale, "{label} P={p} rank {rank}: {dev:e}");
            }
        }
    }
}

/// Serial SCF (no communicator registered on this thread), then the force
/// pass with `comm` registered.
fn solve_then_forces(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    driver: &Driver,
    comm: std::sync::Arc<dyn dft_mpi::Collective + Send + Sync>,
) -> State {
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: pp,
    }];
    let input = || StartInput {
        cell,
        atoms,
        potentials: &potentials,
        options,
    };
    let points = klist();
    let with_comm = |f: &mut dyn FnMut() -> dft_engine::forces::ForceResult| {
        dft_engine::parallel::set_communicator(Some(comm.clone()));
        let r = f();
        dft_engine::parallel::set_communicator(None);
        r
    };
    match driver {
        Driver::K => {
            let run = k_driver::run_with(
                input(),
                profile(),
                &points,
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            let mut outcome = run.outcome;
            let energy = outcome.result.total_hartree();
            let view = delivered::force_state(input(), &mut outcome).unwrap();
            let forces = with_comm(&mut || dft_engine::forces(&view).unwrap());
            State {
                energy,
                forces: Some(forces),
            }
        }
        Driver::Electronic(policy) => {
            let mut run = electronic::run_with(
                input(),
                profile(),
                &points,
                policy.clone(),
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            let energy = run.thermodynamics.free_energy_ha;
            let view = delivered::electronic_state(input(), &mut run, &[]).unwrap();
            let forces = with_comm(&mut || dft_engine::forces(&view).unwrap());
            State {
                energy,
                forces: Some(forces),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// USPP-S4b: full-SCF frozen-Miller strain gates of the ultrasoft and PAW
// analytic stress (design 8.2, 11.4 item 3): symmetric strains
// `A(h) = (I + h (e_a e_b^T + e_b e_a^T)/(1 + delta_ab)) A` at fixed fractional
// positions, Miller sets frozen to the reference cell (`strain_reference`,
// explicit dense and smooth FFT grids), central differences of converged E
// (or F) at h = 5e-4 (gate, `<= 1e-7 Ha/Bohr^3`) and 1e-3 (Richardson
// value reported). The sum of the terms equals the total and the
// antisymmetric part of the raw tensor is below 1e-10 Ha/Bohr^3 (checked by
// `frozen_stress` itself).

fn strain_cell(cell: &Cell, a: usize, b: usize, h: f64) -> Cell {
    let rows = cell.lattice_columns_bohr();
    let mut next = rows;
    for j in 0..3 {
        next[a][j] += h * rows[b][j];
        if a != b {
            next[b][j] += h * rows[a][j];
        }
    }
    Cell::from_user_rows_bohr(std::array::from_fn(|i| std::array::from_fn(|j| next[j][i]))).unwrap()
}

/// The options with Miller sets and both FFT grids frozen to `reference`.
fn frozen(reference: &Cell, options: &ScfOptions) -> ScfOptions {
    use dft_basis::{FftGridSpec, PlaneWaveBasis};
    use dft_units::Hartree;
    let mut o = options.clone();
    let dense = PlaneWaveBasis::new(reference, Hartree(o.density_cutoff_hartree.unwrap())).unwrap();
    let smooth = PlaneWaveBasis::new(reference, Hartree(4. * o.cutoff_hartree)).unwrap();
    let (mut dims, mut sdims) = ([0; 3], [0; 3]);
    for k in std::iter::once([0.; 3]).chain(klist().iter().map(|p| p.fractional)) {
        let b = PlaneWaveBasis::at_k(reference, Hartree(o.cutoff_hartree), k).unwrap();
        for (d, n) in dims
            .iter_mut()
            .zip(FftGridSpec::new(&b, &dense, None).unwrap().dims())
        {
            *d = (*d).max(n);
        }
        for (d, n) in sdims
            .iter_mut()
            .zip(FftGridSpec::new(&b, &smooth, None).unwrap().dims())
        {
            *d = (*d).max(n);
        }
    }
    o.grid_override = Some(dims);
    o.smooth_grid_override = Some(sdims);
    o.strain_reference = Some(Box::new(reference.clone()));
    o
}

/// Converged energy (E or F) and, on request, the frozen-Miller stress.
fn solve_stress(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    driver: &Driver,
    stress: bool,
    comm: Option<std::sync::Arc<dyn dft_mpi::Collective + Send + Sync>>,
) -> (f64, Option<dft_engine::stress::StressResult>) {
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: pp,
    }];
    let input = || StartInput {
        cell,
        atoms,
        potentials: &potentials,
        options,
    };
    let points = klist();
    let evaluate = |view: &dft_engine::forces::ForceState<'_>| {
        dft_engine::parallel::set_communicator(comm.clone());
        let r = dft_engine::stress::frozen_stress(view);
        dft_engine::parallel::set_communicator(None);
        r.unwrap()
    };
    match driver {
        Driver::K => {
            let run = k_driver::run_with(
                input(),
                profile(),
                &points,
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            assert!(run.outcome.converged, "{}", run.exit_reason);
            let mut outcome = run.outcome;
            let energy = outcome.result.total_hartree();
            let s = stress.then(|| {
                let view = delivered::force_state(input(), &mut outcome).unwrap();
                evaluate(&view)
            });
            (energy, s)
        }
        Driver::Electronic(policy) => {
            let mut run = electronic::run_with(
                input(),
                profile(),
                &points,
                policy.clone(),
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            assert!(run.converged);
            assert!(run.verification.as_ref().is_some_and(|v| v.passed()));
            let energy = run.thermodynamics.free_energy_ha;
            let s = stress.then(|| {
                let view = delivered::electronic_state(input(), &mut run, &[]).unwrap();
                evaluate(&view)
            });
            (energy, s)
        }
    }
}

fn stress_fd_case(label: &str, pp: &Pseudopotential, options: &ScfOptions, driver: Driver) -> f64 {
    let (cell, atoms) = skewed();
    let o = frozen(&cell, options);
    let (base_energy, s) = solve_stress(&cell, &atoms, pp, &o, &driver, true, None);
    let s = s.expect("stress");
    let names: Vec<_> = s.terms.iter().map(|t| t.0).collect();
    assert!(names.contains(&"augmentation"), "{label}: {names:?}");
    let mut sum = [[0.; 3]; 3];
    for (_, t) in &s.terms {
        for a in 0..3 {
            for b in 0..3 {
                sum[a][b] += t[a][b];
            }
        }
    }
    let breakdown = (0..9)
        .map(|i| (sum[i / 3][i % 3] - s.values[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    assert!(breakdown <= 1e-12, "{label}: breakdown {breakdown:e}");
    assert!(s.antisymmetric_norm < 1e-10);
    for id in ["uspp_overlap", "uspp_augmentation"] {
        assert!(
            s.ledger
                .iter()
                .any(|e| e.term_id == id && e.active && e.stress_available),
            "{label}: ledger {id}"
        );
    }
    let volume = cell.volume_bohr3();
    let mut worst = 0_f64;
    for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
        let fd = |h: f64| {
            let e = |x: f64| {
                let strained = strain_cell(&cell, a, b, x);
                solve_stress(&strained, &atoms, pp, &o, &driver, false, None).0
            };
            (e(h) - e(-h)) / (2. * h * volume * if a == b { 1. } else { 2. })
        };
        let (coarse, fine) = (fd(1e-3), fd(5e-4));
        let richardson = (4. * fine - coarse) / 3.;
        let analytic = s.values[a][b];
        let err = (analytic - fine).abs();
        worst = worst.max(err);
        println!(
            "S4b SCF strain FD {label} ({a},{b}): analytic {analytic:+.10e} fd(5e-4) {fine:+.10e} |diff| {err:.2e}; fd(1e-3) {coarse:+.10e}; Richardson |diff| {:.2e} Ha/Bohr^3",
            (analytic - richardson).abs()
        );
    }
    println!(
        "S4b SCF strain FD {label}: max |sigma - sigma_fd| {worst:.2e} Ha/Bohr^3; antisymmetric {:.2e}; pressure {:+.6e}; E {base_energy:.12} Ha; terms {:?}",
        s.antisymmetric_norm,
        s.pressure,
        s.terms
            .iter()
            .map(|(n, t)| format!("{n} {:+.3e}", (t[0][0] + t[1][1] + t[2][2]) / 3.))
            .collect::<Vec<_>>()
    );
    assert!(worst <= 1e-7, "{label}: {worst:e}");
    worst
}

#[test]
#[ignore = "full-SCF strain finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives stress -- --ignored"]
fn uspp_lda_stress_matches_scf_strain_differences() {
    let pp = uspp(4., 1.0, "SLA PZ");
    stress_fd_case(
        "USPP LDA-PZ",
        &pp,
        &options(6, Functional::LdaPz),
        Driver::K,
    );
}

#[test]
#[ignore = "full-SCF strain finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives stress -- --ignored"]
fn uspp_pbe_stress_matches_scf_strain_differences() {
    let pp = uspp(4., 1.0, "SLA PW PBX PBC");
    stress_fd_case("USPP PBE", &pp, &options(6, Functional::Pbe), Driver::K);
}

#[test]
#[ignore = "full-SCF strain finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives stress -- --ignored"]
fn uspp_fermi_dirac_stress_matches_free_energy_strain_differences() {
    let pp = uspp(3., 1.0, "SLA PZ");
    stress_fd_case(
        "USPP LDA-PZ Fermi-Dirac",
        &pp,
        &options(14, Functional::LdaPz),
        Driver::Electronic(electronic::Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 14,
        }),
    );
}

#[test]
#[ignore = "full-SCF strain finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives stress -- --ignored"]
fn paw_lda_stress_matches_scf_strain_differences() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    stress_fd_case(
        "PAW LDA-PZ NLCC",
        &pp,
        &options(6, Functional::LdaPz),
        Driver::K,
    );
}

fn paw_spin_driver() -> Driver {
    Driver::Electronic(electronic::Policy::SpinFermiDirac {
        sector: dft_engine::collinear::SpinSector {
            n_up: 5,
            n_down: 3,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: Some(0.3),
        },
        theta_ha: 0.01,
        constraint: dft_physics::occupations::Constraint::FixedMoment(2.),
        band_cap: 14,
    })
}

#[test]
#[ignore = "full-SCF strain finite differences (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives stress -- --ignored"]
fn paw_collinear_pbe_stress_matches_free_energy_strain_differences() {
    let pp = dataset(Kind::Paw, "SLA PW PBX PBC");
    stress_fd_case(
        "PAW PBE collinear FD fixed moment 2",
        &pp,
        &options(14, Functional::Pbe),
        paw_spin_driver(),
    );
}

/// MPI-DERIV parity of the augmented stress pass on one delivered state:
/// every simulated rank re-solves serially (bit-identical state) and then
/// evaluates the stress with its communicator registered, P = 1..4.
#[test]
#[ignore = "full SCF per simulated rank (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives stress -- --ignored"]
fn augmented_stress_pass_is_rank_count_independent() {
    let paw = dataset(Kind::Paw, "SLA PW PBX PBC");
    let us = uspp(4., 1.0, "SLA PW PBX PBC");
    let (cell, atoms) = skewed();
    for (label, pp, bands, driver) in [
        ("USPP PBE k", &us, 6, Driver::K),
        ("PAW PBE collinear FD", &paw, 14, paw_spin_driver()),
    ] {
        let o = options(bands, Functional::Pbe);
        let flat = |s: &dft_engine::stress::StressResult| -> Vec<f64> {
            s.values
                .iter()
                .flatten()
                .copied()
                .chain(s.terms.iter().flat_map(|t| t.1.iter().flatten().copied()))
                .collect()
        };
        let reference = flat(
            &solve_stress(&cell, &atoms, pp, &o, &driver, true, None)
                .1
                .unwrap(),
        );
        let scale = reference.iter().fold(0., |m: f64, v| m.max(v.abs()));
        for p in [1, 2, 3, 4] {
            let ranks = dft_mpi::simulate(p, |comm| {
                let comm = std::sync::Arc::new(comm.clone());
                let s = solve_stress(&cell, &atoms, pp, &o, &driver, true, Some(comm)).1;
                flat(&s.unwrap())
            });
            for (rank, values) in ranks.iter().enumerate() {
                let dev = values
                    .iter()
                    .zip(&reference)
                    .fold(0., |m: f64, (a, b)| m.max((a - b).abs()));
                println!(
                    "S4b MPI-DERIV stress {label} P={p} rank {rank}: max |sigma_P - sigma_replicated| {dev:.2e} Ha/Bohr^3, relative {:.2e}",
                    dev / scale
                );
                assert!(dev <= 1e-12 * scale, "{label} P={p} rank {rank}: {dev:e}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// USPP-S4b real-dataset gate (design 11.4 item 3; `<= 1e-5 Ha/Bohr^3`): the
// S4a systems (Si, skewed Si, MgO, GaN, Fe collinear Fermi-Dirac, Cu
// Fermi-Dirac) with GBRV ultrasoft and PSlibrary 1.0.0 PAW datasets (PBE),
// frozen-Miller strain differences of the converged E (F for Fermi-Dirac)
// at h = 5e-4 (and 1e-3 on xx for the h^2 estimate). The datasets are read
// from the directories `S4B_PSEUDO_GBRV` and `S4B_PSEUDO_PSL` (never part of
// the repository); `S4B_CASES` selects cases (comma list, default all),
// `S4B_THREADS` the worker threads. Release command (one case per process):
// `S4B_PSEUDO_GBRV=<dir> S4B_PSEUDO_PSL=<dir> S4B_CASES=uspp-si cargo test
// --release -p dft-engine --test uspp_paw_derivatives real_dataset -- --ignored --nocapture`.

struct RealSystem {
    lattice_rows: [[f64; 3]; 3],
    atoms: Vec<(&'static str, [f64; 3])>,
    kgrid: [usize; 3],
    fermi_dirac: bool,
    collinear: bool,
}

fn real_system(name: &str) -> RealSystem {
    let ang = 1. / 0.529177210903;
    let fcc = |a: f64| {
        [
            [0., a / 2., a / 2.],
            [a / 2., 0., a / 2.],
            [a / 2., a / 2., 0.],
        ]
    };
    let asi = 10.2612128567;
    let u = 0.377;
    match name {
        "si" => RealSystem {
            lattice_rows: fcc(asi),
            atoms: vec![("Si", [0., 0., 0.]), ("Si", [0.26, 0.245, 0.255])],
            kgrid: [2, 2, 2],
            fermi_dirac: false,
            collinear: false,
        },
        "si-skew" => RealSystem {
            lattice_rows: [
                [0., 0.5 * asi, 0.5 * asi],
                [0.52 * asi, 0.03 * asi, 0.49 * asi],
                [0.47 * asi, 0.53 * asi, 0.04 * asi],
            ],
            atoms: vec![("Si", [0., 0., 0.]), ("Si", [0.25, 0.26, 0.24])],
            kgrid: [2, 2, 2],
            fermi_dirac: false,
            collinear: false,
        },
        "mgo" => RealSystem {
            lattice_rows: fcc(4.212 * ang),
            atoms: vec![("Mg", [0., 0., 0.]), ("O", [0.51, 0.495, 0.505])],
            kgrid: [2, 2, 2],
            fermi_dirac: false,
            collinear: false,
        },
        "gan" => {
            let (a, c) = (3.189 * ang, 5.185 * ang);
            RealSystem {
                lattice_rows: [
                    [a, 0., 0.],
                    [-a / 2., a * 3f64.sqrt() / 2., 0.],
                    [0., 0., c],
                ],
                atoms: vec![
                    ("Ga", [1. / 3., 2. / 3., 0.]),
                    ("Ga", [2. / 3., 1. / 3., 0.5]),
                    ("N", [1. / 3. + 0.01, 2. / 3., u]),
                    ("N", [2. / 3., 1. / 3., 0.5 + u]),
                ],
                kgrid: [2, 2, 2],
                fermi_dirac: false,
                collinear: false,
            }
        }
        "fe" => {
            let a = 2.83 * ang;
            RealSystem {
                lattice_rows: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
                atoms: vec![("Fe", [0., 0., 0.]), ("Fe", [0.51, 0.495, 0.505])],
                kgrid: [3, 3, 3],
                fermi_dirac: true,
                collinear: true,
            }
        }
        "cu" => {
            let a = 3.61 * ang;
            RealSystem {
                lattice_rows: [
                    [a / 2f64.sqrt(), 0., 0.],
                    [0., a / 2f64.sqrt(), 0.],
                    [0., 0., a],
                ],
                atoms: vec![("Cu", [0., 0., 0.]), ("Cu", [0.51, 0.495, 0.505])],
                kgrid: [3, 3, 2],
                fermi_dirac: true,
                collinear: false,
            }
        }
        _ => panic!("unknown system {name}"),
    }
}

/// (case, system, PAW, ecutwfc Ry, ecutrho factor): the S4a FD cases.
const REAL_CASES: [(&str, &str, bool, f64, f64); 12] = [
    ("uspp-si", "si", false, 40., 8.),
    ("uspp-si-skew", "si-skew", false, 40., 8.),
    ("uspp-mgo", "mgo", false, 40., 10.),
    ("uspp-gan", "gan", false, 40., 8.),
    ("uspp-fe", "fe", false, 40., 8.),
    ("uspp-cu", "cu", false, 40., 12.),
    ("paw-si", "si", true, 45., 8.),
    ("paw-si-skew", "si-skew", true, 45., 8.),
    ("paw-mgo", "mgo", true, 60., 10.),
    ("paw-gan", "gan", true, 50., 8.),
    ("paw-fe", "fe", true, 60., 8.),
    ("paw-cu", "cu", true, 50., 12.),
];

fn real_file(element: &str, paw: bool) -> String {
    if paw {
        let s = match element {
            "Si" | "O" | "N" => "n",
            "Mg" => "spnl",
            "Fe" | "Cu" => "spn",
            "Ga" => "dn",
            _ => panic!("{element}"),
        };
        format!("{element}.pbe-{s}-kjpaw_psl.1.0.0.UPF")
    } else {
        match element {
            "Si" => "si_pbe_v1.uspp.F.UPF",
            "Mg" => "mg_pbe_v1.4.uspp.F.UPF",
            "O" => "o_pbe_v1.2.uspp.F.UPF",
            "Ga" => "ga_pbe_v1.4.uspp.F.UPF",
            "N" => "n_pbe_v1.2.uspp.F.UPF",
            "Cu" => "cu_pbe_v1.2.uspp.F.UPF",
            "Fe" => "fe_pbe_v1.5.uspp.F.UPF",
            _ => panic!("{element}"),
        }
        .into()
    }
}

#[test]
#[ignore = "real GBRV/PSL datasets from S4B_PSEUDO_GBRV / S4B_PSEUDO_PSL (dev08); release: see the section comment"]
fn real_dataset_stress_matches_strain_differences() {
    use dft_basis::{FftGridSpec, PlaneWaveBasis};
    use dft_units::Hartree;
    let (Ok(gbrv), Ok(psl)) = (
        std::env::var("S4B_PSEUDO_GBRV"),
        std::env::var("S4B_PSEUDO_PSL"),
    ) else {
        println!("S4B_PSEUDO_GBRV / S4B_PSEUDO_PSL unset: skipped");
        return;
    };
    let selected: Option<Vec<String>> = std::env::var("S4B_CASES")
        .ok()
        .map(|s| s.split(',').map(str::to_owned).collect());
    let threads: usize = std::env::var("S4B_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let h = 5e-4;
    let mut worst_all = 0_f64;
    for (case, system, paw, ecutwfc_ry, factor) in REAL_CASES {
        if selected
            .as_ref()
            .is_some_and(|s| !s.iter().any(|c| c == case))
        {
            continue;
        }
        let clock = std::time::Instant::now();
        let sys = real_system(system);
        let cell = Cell::from_user_rows_bohr(sys.lattice_rows).unwrap();
        let atoms: Vec<Atom> = sys.atoms.iter().map(|(e, f)| Atom::new(*e, *f)).collect();
        let mut elements: Vec<&str> = sys.atoms.iter().map(|a| a.0).collect();
        elements.sort();
        elements.dedup();
        let datasets: Vec<(String, Pseudopotential)> = elements
            .iter()
            .map(|e| {
                let path =
                    std::path::Path::new(if paw { &psl } else { &gbrv }).join(real_file(e, paw));
                let text = std::fs::read_to_string(&path).unwrap();
                (
                    (*e).to_owned(),
                    dft_upf::parse_upf_any_class(&text).unwrap(),
                )
            })
            .collect();
        let potentials: Vec<SpeciesPotential<'_>> = datasets
            .iter()
            .map(|(label, potential)| SpeciesPotential { label, potential })
            .collect();
        let electrons: f64 = sys
            .atoms
            .iter()
            .map(|(e, _)| datasets.iter().find(|d| d.0 == *e).unwrap().1.z_valence())
            .sum();
        let [n1, n2, n3] = sys.kgrid;
        let count = (n1 * n2 * n3) as f64;
        let mut points = Vec::new();
        for i in 0..n1 {
            for j in 0..n2 {
                for k in 0..n3 {
                    points.push(KPoint {
                        fractional: [
                            i as f64 / n1 as f64,
                            j as f64 / n2 as f64,
                            k as f64 / n3 as f64,
                        ],
                        weight: 1. / count,
                    });
                }
            }
        }
        let half = (electrons / 2.).ceil() as usize;
        let cap = half + half / 5 + 8;
        let mut options = ScfOptions {
            cutoff_hartree: ecutwfc_ry / 2.,
            density_cutoff_hartree: Some(ecutwfc_ry * factor / 2.),
            bands: Some(if sys.fermi_dirac { cap } else { half + 4 }),
            max_iterations: 400,
            functional: Functional::Pbe,
            gamma_real: GammaReal::Off,
            standard: Some(StandardProfile {
                threshold_ha: 1e-11,
            }),
            verification: Verification::FixedPoint,
            threads,
            ..Default::default()
        };
        if sys.collinear {
            options.starting_magnetization = Some(Box::new(
                elements.iter().map(|e| ((*e).to_owned(), 0.4)).collect(),
            ));
        }
        // Frozen Miller sets and grids of the reference cell.
        let dense =
            PlaneWaveBasis::new(&cell, Hartree(options.density_cutoff_hartree.unwrap())).unwrap();
        let smooth = PlaneWaveBasis::new(&cell, Hartree(4. * options.cutoff_hartree)).unwrap();
        let (mut dims, mut sdims) = ([0; 3], [0; 3]);
        for k in std::iter::once([0.; 3]).chain(points.iter().map(|p| p.fractional)) {
            let b = PlaneWaveBasis::at_k(&cell, Hartree(options.cutoff_hartree), k).unwrap();
            for (d, n) in dims
                .iter_mut()
                .zip(FftGridSpec::new(&b, &dense, None).unwrap().dims())
            {
                *d = (*d).max(n);
            }
            for (d, n) in sdims
                .iter_mut()
                .zip(FftGridSpec::new(&b, &smooth, None).unwrap().dims())
            {
                *d = (*d).max(n);
            }
        }
        options.grid_override = Some(dims);
        options.smooth_grid_override = Some(sdims);
        options.strain_reference = Some(Box::new(cell.clone()));
        let profile = Profile::from_standard_ha(1e-11).unwrap();
        let policy = match (sys.fermi_dirac, sys.collinear) {
            (false, false) => None,
            (true, false) => Some(electronic::Policy::FermiDirac {
                theta_ha: 0.005,
                band_cap: cap,
            }),
            (true, true) => {
                let n = electrons.round() as usize;
                let n_up = n / 2 + 1;
                Some(electronic::Policy::SpinFermiDirac {
                    sector: dft_engine::collinear::SpinSector {
                        n_up,
                        n_down: n - n_up,
                        axis_cartesian: [0., 0., 1.],
                        initial_moment_seed: Some(0.4),
                    },
                    theta_ha: 0.005,
                    constraint: dft_physics::occupations::Constraint::Total,
                    band_cap: cap,
                })
            }
            (false, true) => unreachable!(),
        };
        let solve = |c: &Cell, stress: bool| -> (f64, Option<dft_engine::stress::StressResult>) {
            let input = || StartInput {
                cell: c,
                atoms: &atoms,
                potentials: &potentials,
                options: &options,
            };
            match &policy {
                None => {
                    let run = k_driver::run_with(
                        input(),
                        profile,
                        &points,
                        &dft_engine::refscf::metric::Serial,
                    )
                    .unwrap();
                    assert!(run.outcome.converged, "{case}: {}", run.exit_reason);
                    let mut outcome = run.outcome;
                    let energy = outcome.result.total_hartree();
                    let s = stress.then(|| {
                        let view = delivered::force_state(input(), &mut outcome).unwrap();
                        dft_engine::stress::frozen_stress(&view).unwrap()
                    });
                    (energy, s)
                }
                Some(policy) => {
                    let mut run = electronic::run_with(
                        input(),
                        profile,
                        &points,
                        policy.clone(),
                        &dft_engine::refscf::metric::Serial,
                    )
                    .unwrap();
                    assert!(run.converged, "{case}");
                    assert!(run.verification.as_ref().is_some_and(|v| v.passed()));
                    let energy = run.thermodynamics.free_energy_ha;
                    let s = stress.then(|| {
                        let view = delivered::electronic_state(input(), &mut run, &[]).unwrap();
                        dft_engine::stress::frozen_stress(&view).unwrap()
                    });
                    (energy, s)
                }
            }
        };
        let (energy, s) = solve(&cell, true);
        let s = s.unwrap();
        let volume = cell.volume_bohr3();
        let mut worst = 0_f64;
        let mut truncation = 0_f64;
        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let e = |x: f64| solve(&strain_cell(&cell, a, b, x), false).0;
            let scale = 2. * volume * if a == b { 1. } else { 2. };
            let fd = (e(h) - e(-h)) / (h * scale);
            let analytic = s.values[a][b];
            let err = (analytic - fd).abs();
            worst = worst.max(err);
            let mut line = format!(
                "S4b real {case} ({a},{b}): analytic {analytic:+.10e} fd {fd:+.10e} |diff| {err:.2e} Ha/Bohr^3"
            );
            if (a, b) == (0, 0) {
                let fd2 = (e(2. * h) - e(-2. * h)) / (2. * h * scale);
                truncation = (fd2 - fd).abs();
                line += &format!(
                    "; fd(2h) {fd2:+.10e}, h^2 estimate {truncation:.2e}, Richardson |diff| {:.2e}",
                    (analytic - (4. * fd - fd2) / 3.).abs()
                );
            }
            println!("{line}");
        }
        println!(
            "S4b real {case}: ecut {ecutwfc_ry}/{} Ry, k {:?}, electrons {electrons}, E {energy:.10} Ha, pressure {:+.6e} Ha/Bohr^3, max |sigma - sigma_fd| {worst:.2e} Ha/Bohr^3 (gate 1e-5), h^2 estimate {truncation:.2e}, antisymmetric {:.2e}, augmentation trace/3 {:+.3e}, wall {:.0} s",
            ecutwfc_ry * factor,
            sys.kgrid,
            s.pressure,
            s.antisymmetric_norm,
            s.terms
                .iter()
                .find(|t| t.0 == "augmentation")
                .map_or(0., |t| (t.1[0][0] + t.1[1][1] + t.1[2][2]) / 3.),
            clock.elapsed().as_secs_f64()
        );
        assert!(worst <= 1e-5, "{case}: {worst:e}");
        worst_all = worst_all.max(worst);
    }
    println!("S4b real: max |sigma - sigma_fd| {worst_all:.2e} Ha/Bohr^3");
}

// ------------------------------------------------------------------------
// USPP/PAW symmetry preflight: time-reversal pairing against the full mesh.
// With `symmetry.mode = "off"` BAANDI pairs k with -k (ADR 0050; used by the
// S4c QE comparison, where QE evaluated the full mesh). This is the only
// k-point reduction available to augmented runs; crystal symmetry stays
// rejected (no Wigner-D symmetrization of rho_ij). Low-symmetry skewed cell
// (P1), 3x3x1 Gamma-centred mesh: 9 points against 5 after pairing.
// Pre-registered gates (ADR 0050 bounds): |dE| <= 1e-10 Ha (free energy for
// Fermi-Dirac), max |dF| <= 1e-6 Ha/Bohr, max |d sigma| <= 1e-8 Ha/Bohr^3.

/// Energy, forces and frozen-Miller stress of one converged state on `points`.
fn solve_on(
    pp: &Pseudopotential,
    options: &ScfOptions,
    driver: &Driver,
    points: &[KPoint],
) -> (f64, Vec<[f64; 3]>, [[f64; 3]; 3]) {
    let (cell, atoms) = skewed();
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: pp,
    }];
    let input = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options,
    };
    let derivatives = |view: &dft_engine::forces::ForceState<'_>| {
        let f = dft_engine::forces(view).unwrap().values;
        let s = dft_engine::stress::frozen_stress(view).unwrap().values;
        (f, s)
    };
    match driver {
        Driver::K => {
            let run = k_driver::run_with(
                input(),
                profile(),
                points,
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            assert!(run.outcome.converged, "{}", run.exit_reason);
            let mut outcome = run.outcome;
            let energy = outcome.result.total_hartree();
            let view = delivered::force_state(input(), &mut outcome).unwrap();
            let (f, s) = derivatives(&view);
            (energy, f, s)
        }
        Driver::Electronic(policy) => {
            let mut run = electronic::run_with(
                input(),
                profile(),
                points,
                policy.clone(),
                &dft_engine::refscf::metric::Serial,
            )
            .unwrap();
            assert!(run.converged);
            assert!(run.verification.as_ref().is_some_and(|v| v.passed()));
            let energy = run.thermodynamics.free_energy_ha;
            let view = delivered::electronic_state(input(), &mut run, &[]).unwrap();
            let (f, s) = derivatives(&view);
            (energy, f, s)
        }
    }
}

#[test]
#[ignore = "full SCF on 9 + 5 k-points per case (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_derivatives time_reversal -- --ignored --nocapture"]
fn augmented_time_reversal_pairing_matches_the_full_mesh() {
    let full = dft_geometry::kpoints::monkhorst_pack([3, 3, 1], [0.; 3]).unwrap();
    let paired = dft_geometry::kpoints::reduce_time_reversal(&full).unwrap();
    assert_eq!((full.len(), paired.len()), (9, 5));
    let fd = || {
        Driver::Electronic(electronic::Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 14,
        })
    };
    let cases: Vec<(&str, Pseudopotential, ScfOptions, Driver)> = vec![
        (
            "USPP LDA fixed",
            uspp(4., 1.0, "SLA PZ"),
            options(6, Functional::LdaPz),
            Driver::K,
        ),
        (
            "USPP LDA Fermi-Dirac",
            uspp(3., 1.0, "SLA PZ"),
            options(14, Functional::LdaPz),
            fd(),
        ),
        (
            "PAW LDA fixed",
            dataset(Kind::Paw, "SLA PZ"),
            options(6, Functional::LdaPz),
            Driver::K,
        ),
        (
            "PAW PBE collinear FD fixed moment 2",
            dataset(Kind::Paw, "SLA PW PBX PBC"),
            options(14, Functional::Pbe),
            paw_spin_driver(),
        ),
    ];
    for (label, pp, o, driver) in cases {
        let (e_full, f_full, s_full) = solve_on(&pp, &o, &driver, &full);
        let (e_tr, f_tr, s_tr) = solve_on(&pp, &o, &driver, &paired);
        let de = (e_tr - e_full).abs();
        let df = f_full
            .iter()
            .zip(&f_tr)
            .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0_f64, f64::max);
        let ds = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| (s_full[i][j] - s_tr[i][j]).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "{label}: E_full {e_full:.12} Ha, |dE| {de:.2e} Ha, max|dF| {df:.2e} Ha/Bohr, max|dsigma| {ds:.2e} Ha/Bohr^3"
        );
        assert!(de <= 1e-10, "{label}: |dE| {de:e}");
        assert!(df <= 1e-6, "{label}: max |dF| {df:e}");
        assert!(ds <= 1e-8, "{label}: max |dsigma| {ds:e}");
    }
}

/// USPP/PAW symmetry guard (`docs/roadmap/uspp-paw-symmetry-spec.md`,
/// sections 7 and 11): the shared force/stress preconditions accept a
/// symmetry list for augmented states only in the validated scope (an
/// unpolarized fixed-occupation k-driver state on a single density grid) and
/// reject it by name everywhere else: here the dual grid on the k driver and
/// the Fermi-Dirac driver. The same states with an empty list still
/// evaluate. In scope, a list the SCF did not use is still refused by the
/// model identity, not by the guard. Norm-conserving states are not affected
/// by the guard.
#[test]
fn augmented_forces_and_stress_reject_symmetry_outside_the_validated_scope() {
    use dft_geometry::symmetry::{SpinAction, SymmetryOperation};
    let identity = [SymmetryOperation {
        rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        translation: [0.; 3],
        atom_permutation: vec![0, 1],
        spin_action: SpinAction::Identity,
        antiunitary: false,
        model_invariance_proof: "test: identity",
    }];
    let (cell, atoms) = skewed();
    let fd = Driver::Electronic(electronic::Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 14,
    });
    let cases: [(&str, Pseudopotential, Driver, usize); 3] = [
        ("USPP k driver", uspp(4., 1.0, "SLA PZ"), Driver::K, 6),
        ("PAW k driver", dataset(Kind::Paw, "SLA PZ"), Driver::K, 6),
        (
            "PAW Fermi-Dirac driver",
            dataset(Kind::Paw, "SLA PZ"),
            fd,
            14,
        ),
    ];
    for (label, pp, driver, bands) in cases {
        let o = options(bands, Functional::LdaPz);
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let input = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &o,
        };
        let points = klist();
        match &driver {
            Driver::K => {
                let run = k_driver::run_with(
                    input(),
                    profile(),
                    &points,
                    &dft_engine::refscf::metric::Serial,
                )
                .unwrap();
                let mut outcome = run.outcome;
                let mut view = delivered::force_state(input(), &mut outcome).unwrap();
                reject_with_symmetry(label, &mut view, &identity);
            }
            Driver::Electronic(policy) => {
                let mut run = electronic::run_with(
                    input(),
                    profile(),
                    &points,
                    policy.clone(),
                    &dft_engine::refscf::metric::Serial,
                )
                .unwrap();
                let mut view = delivered::electronic_state(input(), &mut run, &[]).unwrap();
                reject_with_symmetry(label, &mut view, &identity);
            }
        }
        println!("{label}: forces and stress rejected with a symmetry list");
    }
    // In scope (single grid, k driver): the guard lets the list through and
    // the model identity rejects a list the SCF did not use.
    let pp = uspp(4., 1.0, "SLA PZ");
    let o = ScfOptions {
        density_cutoff_hartree: None,
        ..options(6, Functional::LdaPz)
    };
    assert!(!o.dual_grid_active());
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let input = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options: &o,
    };
    let run = k_driver::run_with(
        input(),
        profile(),
        &klist(),
        &dft_engine::refscf::metric::Serial,
    )
    .unwrap();
    let mut outcome = run.outcome;
    let mut view = delivered::force_state(input(), &mut outcome).unwrap();
    assert!(dft_engine::forces(&view).is_ok());
    view.symmetry = &identity;
    let forces = match dft_engine::forces(&view) {
        Ok(_) => panic!("forces must fail"),
        Err(e) => e.to_string(),
    };
    let stress = match dft_engine::stress::frozen_stress(&view) {
        Ok(_) => panic!("stress must fail"),
        Err(e) => e.to_string(),
    };
    for e in [forces, stress] {
        assert!(
            !e.contains("crystal symmetry") && e.contains("model or occupation policy differs"),
            "USPP single grid: {e}"
        );
    }
    println!(
        "USPP single grid: guard passed, uncertified symmetry list rejected by the model identity"
    );
}

fn reject_with_symmetry<'a>(
    label: &str,
    view: &mut dft_engine::forces::ForceState<'a>,
    ops: &'a [dft_geometry::symmetry::SymmetryOperation],
) {
    assert!(
        dft_engine::forces(view).is_ok(),
        "{label}: forces without symmetry"
    );
    assert!(
        dft_engine::stress::frozen_stress(view).is_ok(),
        "{label}: stress without symmetry"
    );
    view.symmetry = ops;
    let Err(f) = dft_engine::forces(view) else {
        panic!("{label}: forces must fail with a symmetry list");
    };
    let Err(s) = dft_engine::stress::frozen_stress(view) else {
        panic!("{label}: stress must fail with a symmetry list");
    };
    for e in [f.to_string(), s.to_string()] {
        assert!(e.contains("crystal symmetry"), "{label}: {e}");
    }
}
