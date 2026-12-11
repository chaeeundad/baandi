//! USPP-S3 gates of the PAW SCF on the reference k drivers (ticket USPP-S3,
//! design `docs/roadmap/uspp-paw-design.md` 7.3-7.5, 11.3 Level 1):
//!
//! - USPP limit: a PAW dataset whose one-centre densities coincide (`Q_ij^L
//!   = phi_i phi_j - phi~_i phi~_j` for every L, `n_c = n~_c`, so `n1 = n~1`
//!   and `Delta E = 0`) reproduces the ultrasoft SCF of the same file read as
//!   USPP;
//! - convergence, charge conservation (`<= 1e-12 e`), S-orthonormality and
//!   band form / Harris-Foulkes consistency on cubic, skewed and slab cells
//!   (Gamma and a k list);
//! - joint and lagged occupancy mixing reach the same state (`<= 1e-9 Ha`);
//! - variational consistency: the one-centre `D^PAW` against central finite
//!   differences of `Delta E` at the converged occupancy (`<= 1e-10 Ha`), and
//!   the whole SCF against Hellmann-Feynman in the bare coupling (`dE / dD^0_ij
//!   = rho_ij + rho_ji`, central differences of converged SCF energies);
//! - Fermi-Dirac and collinear spin (equal spins reproduce the unpolarized
//!   run; a polarized sector converges and conserves both channel charges);
//! - simulated ranks 2/3 and k pools against serial (`<= 1e-12` relative),
//!   threads bitwise;
//! - NC and USPP runs carry no PAW ledger; unsupported combinations fail
//!   closed by name.
//!
//! Synthetic datasets only, generated at runtime (SYNTHETIC "Xx", never a
//! real pseudopotential and never QE evidence; dev08 runs the real PSlibrary
//! PAW datasets against QE 7.6).
use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential,
    refscf::{driver::Run, electronic, k_driver, profile::Profile},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::data::erf;
use dft_physics::paw::{AngularGrid, LebedevOrder, PawOneCenter, PawSphere, PawXc};
use dft_upf::Pseudopotential;
use std::f64::consts::PI;
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod nc_common;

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
fn text(kind: Kind, z: f64, functional: &str, shift: Option<(usize, usize, f64)>) -> String {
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
    dft_upf::parse_upf_any_class(&text(kind, 4., functional, None)).unwrap()
}

fn gamma() -> Vec<KPoint> {
    vec![KPoint {
        fractional: [0.; 3],
        weight: 1.,
    }]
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
/// Cubic (fcc two-atom), skewed and slab (vacuum along c) cells.
fn cells() -> Vec<(&'static str, Cell, Vec<Atom>)> {
    let a = 10.0;
    vec![
        (
            "fcc",
            Cell::from_user_rows_bohr([
                [0.0, a / 2.0, a / 2.0],
                [a / 2.0, 0.0, a / 2.0],
                [a / 2.0, a / 2.0, 0.0],
            ])
            .unwrap(),
            vec![Atom::new("Xx", [0.0; 3]), Atom::new("Xx", [0.25; 3])],
        ),
        (
            "skewed",
            Cell::from_user_rows_bohr([[6.5, 0., 0.], [0.4, 6.8, 0.], [0., 0.3, 7.1]]).unwrap(),
            vec![
                Atom::new("Xx", [0.13, 0.21, 0.32]),
                Atom::new("Xx", [0.61, 0.55, 0.71]),
            ],
        ),
        (
            "slab",
            Cell::from_user_rows_bohr([[5.6, 0., 0.], [0., 5.6, 0.], [0., 0., 11.]]).unwrap(),
            vec![
                Atom::new("Xx", [0.0, 0.0, 0.5 - 1.3 / 11.]),
                Atom::new("Xx", [0.5, 0.5, 0.5 + 1.3 / 11.]),
            ],
        ),
    ]
}
fn options(bands: usize) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 1.5,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        max_iterations: 120,
        gamma_real: GammaReal::Off,
        ..Default::default()
    }
}
fn serial() -> dft_engine::refscf::metric::Serial {
    dft_engine::refscf::metric::Serial
}
fn tight() -> Profile {
    Profile {
        threshold_ry: 1e-13,
        ..Profile::default()
    }
}
fn lagged() -> dft_numerics::switches::RunConfig {
    dft_numerics::switches::RunConfig::from_pairs(&[("paw_mix_mode", "lagged")]).unwrap()
}
fn joint() -> dft_numerics::switches::RunConfig {
    dft_numerics::switches::RunConfig::from_pairs(&[]).unwrap()
}

/// Collinear Fermi-Dirac at a fixed moment of 2 (5 up, 3 down electrons).
fn polarized() -> electronic::Policy {
    electronic::Policy::SpinFermiDirac {
        sector: dft_engine::collinear::SpinSector {
            n_up: 5,
            n_down: 3,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: Some(0.3),
        },
        theta_ha: 0.01,
        constraint: dft_physics::occupations::Constraint::FixedMoment(2.),
        band_cap: 14,
    }
}
fn run_k<K: dft_mpi::Collective>(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    points: &[KPoint],
    profile: Profile,
    comm: &K,
) -> Result<Run, dft_engine::ScfError> {
    k_driver::run_with(
        StartInput {
            cell,
            atoms,
            potentials: &[SpeciesPotential {
                label: "Xx",
                potential: pp,
            }],
            options,
        },
        profile,
        points,
        comm,
    )
}
fn run_e(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    points: &[KPoint],
    profile: Profile,
    policy: electronic::Policy,
) -> Result<electronic::Run, dft_engine::ScfError> {
    electronic::run_with(
        StartInput {
            cell,
            atoms,
            potentials: &[SpeciesPotential {
                label: "Xx",
                potential: pp,
            }],
            options,
        },
        profile,
        points,
        policy,
        &serial(),
    )
}

/// Converged-run checks of a PAW k-driver run; returns the energy.
fn check(run: &Run, electrons: f64, label: &str) -> f64 {
    let r = &run.outcome.result;
    assert!(run.outcome.converged, "{label}: {}", run.exit_reason);
    if let Some(v) = &r.verification {
        assert!(v.passed(), "{label}: verification");
    }
    let u = r.uspp_report().expect("USPP report");
    let p = u.paw.as_ref().expect("PAW report");
    let e = &r.energy;
    let l = e.paw.as_ref().expect("PAW ledger");
    let charge = (r.charge - electrons).abs();
    let band_form = (e.band_form - e.total_hartree()).abs();
    let hf = (e.harris_foulkes - e.total_hartree()).abs();
    println!(
        "S3 {label}: E = {:.12} Ha; Delta E_PAW = {:.10} (H {:.10}, xc {:.10}); core {:.3}; |charge - N| = {charge:.2e}; aug {:.6}; max|X^H S X - I| = {:.2e}; |E_bf - E| = {band_form:.2e}; |E_HF - E| = {hf:.2e}; remainder {:.2e}; maps {}; mixing {} ({} parameters); verification d rho {:?}",
        e.total_hartree(),
        l.one_center_total_ha,
        l.one_center_hartree_ha,
        l.one_center_xc_ha,
        l.core_energy_ha,
        u.augmentation_charge,
        u.max_s_orthonormality_defect,
        l.bregman_remainder_ha,
        run.records.len(),
        p.mixing,
        p.mixed_parameters,
        p.verification_delta_rho,
    );
    assert!(
        charge <= 1e-12 * electrons.max(1.),
        "{label}: charge {charge:e}"
    );
    assert!(u.min_overlap_eigenvalue > 1e-8, "{label}");
    assert!(u.max_s_orthonormality_defect <= 1e-12, "{label}");
    assert_eq!(u.kept_hx, "disabled: uspp_paw");
    assert!(band_form <= 1e-6, "{label}: band form {band_form:e}");
    assert!(hf <= 1e-6, "{label}: Harris-Foulkes {hf:e}");
    e.total_hartree()
}

#[test]
fn paw_uspp_limit_reproduces_the_uspp_scf() {
    let (paw, us) = (
        dataset(Kind::PawLimit, "SLA PZ"),
        dataset(Kind::UsLimit, "SLA PZ"),
    );
    // One-centre level: n1 = n~1 exactly in exact arithmetic.
    let sphere = PawSphere::from_upf(&paw).unwrap();
    let oc = PawOneCenter::new(
        &sphere,
        PawXc::LdaPz,
        AngularGrid::lebedev(LebedevOrder::L302),
    )
    .unwrap();
    let nb = oc.channel_count();
    let mut rho = vec![0.; nb * nb];
    for i in 0..nb {
        for j in 0..nb {
            rho[i * nb + j] = 0.3 / (1. + (i + j) as f64) + if i == j { 0.5 } else { 0. };
        }
    }
    let one = oc.evaluate(&[rho]).unwrap();
    let dmax = one.d_paw_per_spin[0]
        .iter()
        .fold(0_f64, |m, v| m.max(v.abs()));
    println!(
        "S3 USPP limit one-centre: Delta E = {:.2e} Ha, max |D^PAW| = {dmax:.2e} Ha",
        one.total_ha
    );
    assert!(one.total_ha.abs() <= 1e-13 && dmax <= 1e-13);
    let (name, cell, atoms) = cells().remove(1);
    let o = options(6);
    let base = run_k(&cell, &atoms, &us, &o, &klist(), tight(), &serial()).unwrap();
    assert!(base.outcome.converged, "{}", base.exit_reason);
    assert!(base.outcome.result.energy.paw.is_none());
    assert!(base.outcome.result.uspp_report().unwrap().paw.is_none());
    let e_us = base.outcome.result.total_hartree();
    for (mode, config) in [("lagged", lagged()), ("joint", joint())] {
        let _scope = config.enter();
        let run = run_k(&cell, &atoms, &paw, &o, &klist(), tight(), &serial()).unwrap();
        let e = check(&run, 8., &format!("USPP limit {name} {mode}"));
        let de = (e - e_us).abs();
        let l = run.outcome.result.energy.paw.clone().unwrap();
        println!(
            "S3 USPP limit {name} {mode}: E_PAW = {e:.15} Ha, E_USPP = {e_us:.15} Ha, |dE| = {de:.2e}, Delta E_PAW = {:.2e}; maps {} / {}",
            l.one_center_total_ha,
            run.records.len(),
            base.records.len()
        );
        assert!(l.one_center_total_ha.abs() <= 1e-13);
        assert!(de <= 1e-13, "{mode}: {de:e}");
    }
}

#[test]
fn paw_scf_converges_and_conserves_charge_on_several_cells() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    for (name, cell, atoms) in cells() {
        let o = if name == "slab" {
            ScfOptions {
                cutoff_hartree: 2.0,
                density_cutoff_hartree: Some(16.0),
                max_iterations: 300,
                ..options(6)
            }
        } else {
            options(6)
        };
        for (kname, points) in [("gamma", gamma()), ("k", klist())] {
            let run = run_k(
                &cell,
                &atoms,
                &pp,
                &o,
                &points,
                Profile::default(),
                &serial(),
            )
            .unwrap();
            check(&run, 8., &format!("{name} {kname}"));
            let l = run.outcome.result.energy.paw.as_ref().unwrap();
            assert!(l.one_center_total_ha.abs() > 1e-4, "PAW term inactive");
            assert_eq!(l.core_energy_ha, -3.5);
        }
    }
}

#[test]
fn paw_joint_and_lagged_mixing_reach_the_same_state() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    let (name, cell, atoms) = cells().remove(1);
    let o = options(6);
    let mut out = Vec::new();
    for (mode, config) in [("joint", joint()), ("lagged", lagged())] {
        let _scope = config.enter();
        let run = run_k(&cell, &atoms, &pp, &o, &klist(), tight(), &serial()).unwrap();
        let e = check(&run, 8., &format!("{name} {mode}"));
        let p = run
            .outcome
            .result
            .uspp_report()
            .unwrap()
            .paw
            .clone()
            .unwrap();
        assert_eq!(p.mixing, mode);
        out.push((e, p.rho_out, run.records.len()));
    }
    let de = (out[0].0 - out[1].0).abs();
    let drho = out[0]
        .1
        .iter()
        .flatten()
        .flatten()
        .zip(out[1].1.iter().flatten().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!(
        "S3 joint vs lagged {name}: E = {:.14} / {:.14} Ha, |dE| = {de:.2e}, max |d rho_ij| = {drho:.2e}; maps {} / {}",
        out[0].0, out[1].0, out[0].2, out[1].2
    );
    assert!(de <= 1e-9, "{de:e}");
}

/// `D^PAW` against central differences of `Delta E` at the converged
/// occupancy of the synthetic dataset (LDA-PW and PBE, unpolarized and
/// collinear at a split occupancy). LDA-PZ is not used for finite
/// differences: the Perdew-Zunger 1981 correlation switches formula at
/// `r_s = 1` with a potential that is not continuous there, so `Delta E` is
/// not differentiable when a quadrature point crosses `r_s = 1` (measured on
/// this dataset: 1.6e-6 Ha against 1e-12 for PW92 and PBE).
#[test]
fn paw_one_center_derivative_at_the_converged_occupancy() {
    let pp = dataset(Kind::Paw, "SLA PW");
    let (_, cell, atoms) = cells().remove(1);
    let o = ScfOptions {
        functional: Functional::LdaPw,
        ..options(6)
    };
    let run = run_k(
        &cell,
        &atoms,
        &pp,
        &o,
        &klist(),
        Profile::default(),
        &serial(),
    )
    .unwrap();
    assert!(run.outcome.converged);
    let rho = run
        .outcome
        .result
        .uspp_report()
        .unwrap()
        .paw
        .clone()
        .unwrap()
        .rho_out;
    let sphere = PawSphere::from_upf(&pp).unwrap();
    for (xc, spins) in [
        (PawXc::LdaPz, 1),
        (PawXc::LdaPw, 1),
        (PawXc::Pbe, 1),
        (PawXc::LdaPw, 2),
        (PawXc::Pbe, 2),
    ] {
        let oc = PawOneCenter::new(&sphere, xc, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
        let nb = oc.channel_count();
        let base: Vec<Vec<f64>> = (0..spins)
            .map(|s| {
                rho[0][0]
                    .iter()
                    .map(|v| {
                        v * if spins == 1 {
                            1.
                        } else {
                            0.5 + 0.1 * (1. - 2. * s as f64)
                        }
                    })
                    .collect()
            })
            .collect();
        let d = oc.evaluate(&base).unwrap().d_paw_per_spin;
        if xc == PawXc::LdaPz {
            let st = oc.density_statistics(&base, 0.9, 1.1).unwrap();
            println!(
                "S3 LDA-PZ converged one-centre density: AE n [{:.4e}, {:.4e}], {} of {} points with r_s in [0.9, 1.1]; PS n [{:.4e}, {:.4e}], {} of {}",
                st[0].0, st[0].1, st[0].2, st[0].3, st[1].0, st[1].1, st[1].2, st[1].3
            );
        }
        // Symmetric direction per spin.
        let dir: Vec<Vec<f64>> = (0..spins)
            .map(|s| {
                let mut m = vec![0.; nb * nb];
                for i in 0..nb {
                    for j in i..nb {
                        let v = ((1 + i * 7 + j * 3 + s * 5) as f64).sin() * 0.1;
                        m[i * nb + j] = v;
                        m[j * nb + i] = v;
                    }
                }
                m
            })
            .collect();
        let analytic: f64 = d
            .iter()
            .zip(&dir)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
            .sum();
        let energy = |h: f64| {
            let r: Vec<Vec<f64>> = base
                .iter()
                .zip(&dir)
                .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + h * y).collect())
                .collect();
            oc.evaluate(&r).unwrap().total_ha
        };
        let fd = |h: f64| (energy(h) - energy(-h)) / (2. * h);
        let (h1, h2) = (1e-3, 5e-4);
        let richardson = (4. * fd(h2) - fd(h1)) / 3.;
        let err = (richardson - analytic).abs();
        println!(
            "S3 one-centre FD at converged rho {xc:?} spins {spins}: Tr[D Delta] = {analytic:.12e}, Richardson FD = {richardson:.12e}, |diff| = {err:.2e} Ha"
        );
        // Diagnostic only for LDA-PZ (see above); the gate is PW92 and PBE.
        if xc != PawXc::LdaPz {
            assert!(err <= 1e-10, "{xc:?}: {err:e}");
        }
    }
}

/// Whole-SCF variational consistency (Hellmann-Feynman): `D^0_ij` enters the
/// functional only through `sum D^0 rho`, so at a stationary point `dE /
/// d D^0_ij = rho_ij + rho_ji` summed over atoms. Any inconsistency between
/// `D^PAW` and `Delta E` (or the band-form double counting) leaves a first-
/// order term. Central differences of tight SCF energies, Richardson.
#[test]
fn paw_scf_obeys_hellmann_feynman_in_the_bare_coupling() {
    let (_, cell, atoms) = cells().remove(1);
    // LDA-PW: smooth in the density (LDA-PZ is not differentiable at r_s = 1).
    let o = ScfOptions {
        functional: Functional::LdaPw,
        ..options(6)
    };
    let energy = |shift: Option<(usize, usize, f64)>| {
        let pp = dft_upf::parse_upf_any_class(&text(Kind::Paw, 4., "SLA PW", shift)).unwrap();
        let run = run_k(&cell, &atoms, &pp, &o, &klist(), tight(), &serial()).unwrap();
        assert!(run.outcome.converged, "{}", run.exit_reason);
        let r = &run.outcome.result;
        (
            r.total_hartree(),
            r.uspp_report().unwrap().paw.clone().unwrap().rho_out,
        )
    };
    let (_, rho) = energy(None);
    // Projector (0, 1) -> channels (0, 1); projector 2 (p) -> channels 2..5.
    for (i, j, channels) in [
        (0usize, 1usize, vec![(0usize, 1usize)]),
        (2, 2, vec![(2, 2), (3, 3), (4, 4)]),
    ] {
        let hellmann: f64 = rho[0]
            .iter()
            .map(|a| {
                let n = (a.len() as f64).sqrt() as usize;
                channels
                    .iter()
                    .map(|&(p, q)| {
                        if p == q {
                            a[p * n + p]
                        } else {
                            a[p * n + q] + a[q * n + p]
                        }
                    })
                    .sum::<f64>()
            })
            .sum();
        // PP_DIJ is in Ry: a shift of h Ry is h / 2 Ha.
        let fd = |h: f64| (energy(Some((i, j, h))).0 - energy(Some((i, j, -h))).0) / h;
        let (h1, h2) = (4e-3, 2e-3);
        let richardson = (4. * fd(h2) - fd(h1)) / 3.;
        let err = (richardson - hellmann).abs();
        println!(
            "S3 Hellmann-Feynman D0({i},{j}): sum rho = {hellmann:.12e}, dE/dD0 (Richardson FD) = {richardson:.12e}, |diff| = {err:.2e}"
        );
        assert!(err <= 1e-7, "D0({i},{j}): {err:e}");
    }
}

#[test]
fn paw_fermi_dirac_and_collinear_spin() {
    let (_, cell, atoms) = cells().remove(1);
    // Fermi-Dirac, unpolarized (electronic driver).
    let pp = dataset(Kind::Paw, "SLA PZ");
    let o = ScfOptions {
        bands: Some(10),
        functional: Functional::LdaPz,
        ..options(8)
    };
    let r = run_e(
        &cell,
        &atoms,
        &pp,
        &o,
        &klist(),
        Profile::default(),
        electronic::Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 10,
        },
    )
    .unwrap();
    assert!(r.converged);
    let dv = cell.volume_bohr3() / r.density[0].len() as f64;
    let charge = r.density[0].sum() * dv;
    let l = r.energy.paw.as_ref().unwrap();
    println!(
        "S3 FD: E = {:.12} Ha, F = {:.12}, charge {charge:.15}, Delta E_PAW {:.10}, |E_bf - E| {:.2e}, maps {}",
        r.energy.total_hartree(),
        r.thermodynamics.free_energy_ha,
        l.one_center_total_ha,
        (r.energy.band_form - r.energy.total_hartree()).abs(),
        r.history.len()
    );
    assert!((charge - 8.).abs() <= 1e-12 * 8.);
    // Equal spins (LDA-PW at zero moment) reproduce the unpolarized fixed run.
    let pw = dataset(Kind::Paw, "SLA PW");
    let opw = ScfOptions {
        functional: Functional::LdaPw,
        ..options(6)
    };
    let unpolarized = run_k(&cell, &atoms, &pw, &opw, &klist(), tight(), &serial()).unwrap();
    let e0 = check(&unpolarized, 8., "LDA-PW unpolarized");
    let sector = |up: usize, down: usize, seed: Option<f64>| {
        electronic::Policy::FixedSpin(dft_engine::collinear::SpinSector {
            n_up: up,
            n_down: down,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: seed,
        })
    };
    let equal = run_e(
        &cell,
        &atoms,
        &pw,
        &opw,
        &klist(),
        tight(),
        sector(4, 4, None),
    )
    .unwrap();
    assert!(equal.converged);
    let de = (equal.energy.total_hartree() - e0).abs();
    println!(
        "S3 spin 4/4 vs unpolarized (LDA-PW): E = {:.14} / {e0:.14} Ha, |dE| = {de:.2e}, moment {:.2e}, maps {}",
        equal.energy.total_hartree(),
        equal.moment_mu_b,
        equal.history.len()
    );
    assert!(de <= 1e-9, "{de:e}");
    // A polarized sector converges, conserves both channel charges and
    // carries a spin-resolved PAW ledger (LDA-PW and PBE).
    for (label, f, functional) in [
        ("LDA-PW", Functional::LdaPw, "SLA PW"),
        ("PBE", Functional::Pbe, "SLA PW PBX PBC"),
    ] {
        let pp = dataset(Kind::Paw, functional);
        let os = ScfOptions {
            functional: f,
            bands: Some(14),
            ..options(6)
        };
        let r = run_e(
            &cell,
            &atoms,
            &pp,
            &os,
            &klist(),
            Profile::default(),
            polarized(),
        )
        .unwrap();
        assert!(r.converged, "{label}");
        let dv = cell.volume_bohr3() / r.density[0].len() as f64;
        let (up, down) = (r.density[0].sum() * dv, r.density[1].sum() * dv);
        let p = r.uspp_report().unwrap().paw.clone().unwrap();
        println!(
            "S3 spin 5/3 {label}: E = {:.12} Ha, N_up {up:.15}, N_down {down:.15}, moment {:.12}, Delta E_PAW {:.10}, |E_bf - E| {:.2e}, maps {}",
            r.energy.total_hartree(),
            r.moment_mu_b,
            r.energy.paw.as_ref().unwrap().one_center_total_ha,
            (r.energy.band_form - r.energy.total_hartree()).abs(),
            r.history.len()
        );
        assert_eq!(p.rho_out.len(), 2);
        assert!((up - 5.).abs() <= 1e-12 * 5. && (down - 3.).abs() <= 1e-12 * 3.);
        assert!((r.energy.band_form - r.energy.total_hartree()).abs() <= 1e-6);
    }
    // Ultrasoft collinear spin (no PAW) is lifted as well.
    let us = dataset(Kind::UsLimit, "SLA PW");
    let ous = ScfOptions {
        bands: Some(14),
        ..opw.clone()
    };
    let r = run_e(
        &cell,
        &atoms,
        &us,
        &ous,
        &klist(),
        Profile::default(),
        polarized(),
    )
    .unwrap();
    assert!(r.converged && r.energy.paw.is_none());
    let dv = cell.volume_bohr3() / r.density[0].len() as f64;
    let (up, down) = (r.density[0].sum() * dv, r.density[1].sum() * dv);
    println!(
        "S3 USPP spin 5/3: E = {:.12} Ha, N_up {up:.15}, N_down {down:.15}, moment {:.12}",
        r.energy.total_hartree(),
        r.moment_mu_b
    );
    assert!((up - 5.).abs() <= 1e-12 * 5. && (down - 3.).abs() <= 1e-12 * 3.);
}

#[test]
fn paw_ranks_pools_and_threads_agree() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    let (name, cell, atoms) = cells().remove(1);
    let o = options(6);
    let base = run_k(
        &cell,
        &atoms,
        &pp,
        &o,
        &klist(),
        Profile::default(),
        &serial(),
    )
    .unwrap();
    let e0 = check(&base, 8., &format!("{name} serial"));
    let threaded = ScfOptions {
        threads: 2,
        ..o.clone()
    };
    let t = run_k(
        &cell,
        &atoms,
        &pp,
        &threaded,
        &klist(),
        Profile::default(),
        &serial(),
    )
    .unwrap();
    assert_eq!(
        t.outcome.result.total_hartree().to_bits(),
        e0.to_bits(),
        "threads 1 vs 2"
    );
    assert_eq!(
        t.outcome.result.density.as_slice().unwrap(),
        base.outcome.result.density.as_slice().unwrap()
    );
    for (ranks, pools) in [(2, "off"), (3, "off"), (2, "on")] {
        let config =
            dft_numerics::switches::RunConfig::from_pairs(&[("refscf_k_pools", pools)]).unwrap();
        let out = dft_mpi::simulate(ranks, |comm| {
            let _scope = config.enter();
            let r = run_k(&cell, &atoms, &pp, &o, &klist(), Profile::default(), comm).unwrap();
            (
                r.outcome.converged,
                r.outcome.result.total_hartree(),
                r.outcome.result.charge,
            )
        });
        let rel = (out[0].1 - e0).abs() / e0.abs();
        println!(
            "S3 ranks {ranks} pools {pools}: E = {:.14} Ha, rel diff vs serial {rel:.2e}, charge {:.15}",
            out[0].1, out[0].2
        );
        assert!(
            out.iter()
                .all(|r| r.0 && r.1.to_bits() == out[0].1.to_bits())
        );
        assert!(rel <= 1e-12, "ranks {ranks} pools {pools}: {rel:e}");
        assert!((out[0].2 - 8.).abs() <= 1e-12 * 8.);
    }
    // Collinear spin on the electronic driver: ranks 2 against serial.
    let pw = dataset(Kind::Paw, "SLA PW");
    let os = ScfOptions {
        functional: Functional::LdaPw,
        bands: Some(14),
        ..options(6)
    };
    let policy = polarized();
    let s0 = run_e(
        &cell,
        &atoms,
        &pw,
        &os,
        &klist(),
        Profile::default(),
        policy.clone(),
    )
    .unwrap()
    .energy
    .total_hartree();
    let out = dft_mpi::simulate(2, |comm| {
        electronic::run_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &[SpeciesPotential {
                    label: "Xx",
                    potential: &pw,
                }],
                options: &os,
            },
            Profile::default(),
            &klist(),
            policy.clone(),
            comm,
        )
        .unwrap()
        .energy
        .total_hartree()
    });
    let rel = (out[0] - s0).abs() / s0.abs();
    println!(
        "S3 spin ranks 2: E = {:.14} / {s0:.14} Ha, rel {rel:.2e}",
        out[0]
    );
    assert!(out.iter().all(|e| e.to_bits() == out[0].to_bits()));
    assert!(rel <= 1e-12, "{rel:e}");
}

/// Bits of everything a rank delivers: energy, every PAW ledger field,
/// density, map count.
fn delivered_bits(run: &Run) -> (u64, Vec<u64>, Vec<u64>, usize, bool) {
    let r = &run.outcome.result;
    let l = r.energy.paw.as_ref().expect("PAW ledger");
    (
        r.total_hartree().to_bits(),
        [
            l.one_center_hartree_ha,
            l.one_center_xc_ha,
            l.one_center_total_ha,
            l.double_counting_ha,
            l.input_energy_ha,
            l.input_double_counting_ha,
            l.bregman_remainder_ha,
            l.max_frobenius_delta_rho,
            r.energy.band_form,
            r.energy.harris_foulkes,
        ]
        .iter()
        .map(|v| v.to_bits())
        .collect(),
        r.density.iter().map(|v| v.to_bits()).collect(),
        run.records.len(),
        run.outcome.converged,
    )
}

#[test]
#[ignore = "14 s in debug (H200); release: cargo test --release -p dft-engine --test paw_scf -- --ignored paw_output_energy_only_is_bit_identical_in_the_scf"]
fn paw_output_energy_only_is_bit_identical_in_the_scf() {
    // PAW-SPEED 2: the energy-only evaluation at rho_out (default) against
    // the full evaluation (PAW_OUTPUT_EVALUATION=full): same convergence
    // decision, map count, energy, ledger and density bits, unpolarized
    // (LDA-PZ, k driver) and collinear (LDA-PW, electronic driver).
    let full = dft_numerics::switches::RunConfig::from_pairs(&[("paw_output_evaluation", "full")])
        .unwrap();
    let pp = dataset(Kind::Paw, "SLA PZ");
    let (_, cell, atoms) = cells().remove(1);
    let o = options(6);
    let mut out = Vec::new();
    for config in [full, joint()] {
        let _scope = config.enter();
        let r = run_k(
            &cell,
            &atoms,
            &pp,
            &o,
            &klist(),
            Profile::default(),
            &serial(),
        )
        .unwrap();
        out.push(delivered_bits(&r));
    }
    assert!(out[0].4);
    assert_eq!(out[0], out[1], "k driver");
    let pw = dataset(Kind::Paw, "SLA PW");
    let os = ScfOptions {
        functional: Functional::LdaPw,
        bands: Some(14),
        ..options(6)
    };
    let mut spin = Vec::new();
    for config in [full, joint()] {
        let _scope = config.enter();
        let r = run_e(
            &cell,
            &atoms,
            &pw,
            &os,
            &klist(),
            Profile::default(),
            polarized(),
        )
        .unwrap();
        let l = r.energy.paw.as_ref().expect("PAW ledger");
        spin.push((
            r.energy.total_hartree().to_bits(),
            l.one_center_total_ha.to_bits(),
            l.bregman_remainder_ha.to_bits(),
            r.converged,
            r.history.len(),
        ));
    }
    assert!(spin[0].3);
    assert_eq!(spin[0], spin[1], "collinear");
}

/// `rho_out` bits of the delivered map (the occupancy entering the last
/// one-centre evaluations).
fn rho_out_bits(run: &Run) -> Vec<u64> {
    let u = run.outcome.result.uspp_report().expect("USPP report");
    let p = u.paw.as_ref().expect("PAW report");
    p.rho_out
        .iter()
        .flatten()
        .flatten()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
#[ignore = "26 s in debug (H200); release: cargo test --release -p dft-engine --test paw_scf -- --ignored paw_one_centre_rank_distribution_is_bit_identical"]
fn paw_one_centre_rank_distribution_is_bit_identical() {
    // PAW-SPEED 3: (1) the occupancies entering the one-centre terms are the
    // same bits on every rank (the premise of evaluating each atom once);
    // (2) the atoms split over the ranks (distribute) or evaluated on rank 0
    // (root) give the bits of the replicated evaluation on every rank, for
    // rank counts with one, several and no atoms per rank, with and without
    // k pools, and on the collinear electronic driver.
    let pp = dataset(Kind::Paw, "SLA PZ");
    let (_, cell, atoms) = cells().remove(1);
    let mut three = atoms.clone();
    three.push(Atom::new("Xx", [0.37, 0.88, 0.05]));
    for (atoms, bands, ranks, pools) in [
        (&atoms, 6, 2, "off"),
        (&atoms, 6, 3, "off"),
        (&atoms, 6, 4, "on"),
        (&three, 9, 2, "off"),
    ] {
        let o = options(bands);
        let mut out = Vec::new();
        for mode in ["replicate", "distribute", "root"] {
            let pairs = [("refscf_k_pools", pools), ("paw_one_centre_ranks", mode)];
            let config = dft_numerics::switches::RunConfig::from_pairs(&pairs).unwrap();
            let per_rank = dft_mpi::simulate(ranks, |comm| {
                let _scope = config.enter();
                let r = run_k(&cell, atoms, &pp, &o, &klist(), Profile::default(), comm).unwrap();
                (delivered_bits(&r), rho_out_bits(&r))
            });
            assert!(
                per_rank.iter().all(|r| r.1 == per_rank[0].1),
                "{mode}: rho_out differs between ranks"
            );
            out.push(per_rank);
        }
        println!(
            "PAW-SPEED 3: {} atoms, ranks {ranks}, pools {pools}: maps {}, converged {}",
            atoms.len(),
            out[0][0].0.3,
            out[0][0].0.4
        );
        assert!(out[0][0].0.4, "converged");
        assert_eq!(
            out[0],
            out[1],
            "distribute: {} atoms ranks {ranks} pools {pools}",
            atoms.len()
        );
        assert_eq!(
            out[0],
            out[2],
            "root: {} atoms ranks {ranks} pools {pools}",
            atoms.len()
        );
    }
    // Collinear spin (LDA-PW) on the electronic driver, 3 ranks.
    let pw = dataset(Kind::Paw, "SLA PW");
    let os = ScfOptions {
        functional: Functional::LdaPw,
        bands: Some(14),
        ..options(6)
    };
    let mut out = Vec::new();
    for mode in ["replicate", "distribute"] {
        let config =
            dft_numerics::switches::RunConfig::from_pairs(&[("paw_one_centre_ranks", mode)])
                .unwrap();
        out.push(dft_mpi::simulate(3, |comm| {
            let _scope = config.enter();
            let r = electronic::run_with(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &[SpeciesPotential {
                        label: "Xx",
                        potential: &pw,
                    }],
                    options: &os,
                },
                Profile::default(),
                &klist(),
                polarized(),
                comm,
            )
            .unwrap();
            let l = r.energy.paw.as_ref().expect("PAW ledger");
            (
                r.energy.total_hartree().to_bits(),
                l.one_center_total_ha.to_bits(),
                l.bregman_remainder_ha.to_bits(),
                r.history.len(),
            )
        }));
    }
    assert!(out[0].iter().all(|r| r == &out[0][0]), "spin: ranks differ");
    assert_eq!(out[0], out[1], "spin ranks 3");
}

#[test]
#[ignore = "28 s in debug (H200); release: cargo test --release -p dft-engine --test paw_scf -- --ignored paw_pbe_c_polarized_path_is_bit_identical_in_the_scf"]
fn paw_pbe_c_polarized_path_is_bit_identical_in_the_scf() {
    // PAW-SPEED 4: unpolarized PBE PAW SCF with the one-centre PBE
    // correlation through the polarized path (default) against the direct
    // unpolarized path: convergence, map count, energy, ledger, density bits.
    let pp = dataset(Kind::Paw, "SLA PW PBX PBC");
    let (_, cell, atoms) = cells().remove(1);
    let o = ScfOptions {
        functional: Functional::Pbe,
        ..options(6)
    };
    let mut out = Vec::new();
    for mode in ["direct", "polarized"] {
        let config =
            dft_numerics::switches::RunConfig::from_pairs(&[("paw_xc_unpolarized_c", mode)])
                .unwrap();
        let _scope = config.enter();
        let r = run_k(
            &cell,
            &atoms,
            &pp,
            &o,
            &klist(),
            Profile::default(),
            &serial(),
        )
        .unwrap();
        out.push(delivered_bits(&r));
    }
    println!("PAW-SPEED 4 SCF: maps {}, converged {}", out[0].3, out[0].4);
    assert!(out[0].4);
    assert_eq!(out[0], out[1]);
}

#[test]
fn paw_unsupported_combinations_fail_closed() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    let (_, cell, atoms) = cells().remove(1);
    // LDA-PZ has no collinear one-centre XC: named rejection.
    let r = run_e(
        &cell,
        &atoms,
        &pp,
        &options(6),
        &klist(),
        Profile::default(),
        electronic::Policy::FixedSpin(dft_engine::collinear::SpinSector {
            n_up: 5,
            n_down: 3,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: Some(0.3),
        }),
    );
    let m = r.err().map(|e| e.to_string()).unwrap_or_default();
    println!("S3 rejection: {m}");
    assert!(m.to_lowercase().contains("lda-pz"), "{m}");
    // Crystal symmetry stays rejected for USPP/PAW.
    let o = ScfOptions {
        crystal_density_group: true,
        ..options(6)
    };
    let m = run_k(
        &cell,
        &atoms,
        &pp,
        &o,
        &klist(),
        Profile::default(),
        &serial(),
    )
    .err()
    .map(|e| e.to_string())
    .unwrap_or_default();
    println!("S3 rejection: {m}");
    assert!(m.contains("symmetry"), "{m}");
    // USPP-S4a/S4b: the PAW one-centre force and stress rows are available
    // (through D^PAW).
    let ledger = dft_engine::forces::derivative_ledger_with_paw(true);
    assert!(
        ledger
            .iter()
            .any(|e| e.term_id == "paw_one_center" && e.force_available && e.stress_available)
    );
    assert!(dft_engine::forces::require_complete(&ledger).is_ok());
}

// ------------------------------------------------------------------------
// Real-dataset diagnostic (USPP-S3 follow-up of dev08 #136): Si PSL 1.0.0
// PAW against the QE 7.6 record. The UPF is read from BAANDI_PAW_SI_UPF
// (never committed); prints the per-atom one-centre decomposition at the
// converged BAANDI occupancy and the hypothesis variants.

/// The dataset restricted to the first `n` mesh points (variant spheres).
fn sphere_to(pp: &Pseudopotential, n: usize) -> PawSphere {
    let base = PawSphere::from_upf(pp).unwrap();
    let paw = pp.paw().unwrap();
    let aug = pp.augmentation().unwrap();
    let n = n.min(pp.mesh().r().len());
    let cut = |v: &[f64]| v[..n].to_vec();
    PawSphere {
        r: cut(pp.mesh().r()),
        rab: cut(pp.mesh().rab()),
        l: base.l.clone(),
        ae_wfc: paw.wavefunctions.ae.iter().map(|v| cut(v)).collect(),
        ps_wfc: paw.wavefunctions.ps.iter().map(|v| cut(v)).collect(),
        aug: base
            .aug
            .iter()
            .map(|a| {
                let full = &aug
                    .qfuncl
                    .iter()
                    .find(|c| c.i == a.i && c.j == a.j && c.l == a.l)
                    .unwrap()
                    .values;
                dft_physics::paw::SphereAugmentation {
                    i: a.i,
                    j: a.j,
                    l: a.l,
                    values: cut(full),
                }
            })
            .collect(),
        ae_core: cut(&paw.ae_core_density),
        ps_core: paw
            .ps_core_density
            .as_ref()
            .map_or_else(|| vec![0.; n], |v| cut(v)),
    }
}

// Diagnostic: per-atom index loops over (atom, matrix) read clearer here.
#[allow(clippy::needless_range_loop)]
#[test]
#[ignore = "needs BAANDI_PAW_SI_UPF (PSL 1.0.0 Si PAW, sha256 8f630aad...); diagnostic"]
fn real_si_paw_one_center_decomposition() {
    let path = std::env::var("BAANDI_PAW_SI_UPF").expect("BAANDI_PAW_SI_UPF");
    let pp = dft_upf::parse_upf_any_class(&std::fs::read_to_string(path).unwrap()).unwrap();
    let h = 5.130606428350;
    let cell = Cell::from_user_rows_bohr([[0., h, h], [h, 0., h], [h, h, 0.]]).unwrap();
    let atoms = vec![Atom::new("Si", [0.; 3]), Atom::new("Si", [0.25; 3])];
    let o = ScfOptions {
        cutoff_hartree: 22.5,
        density_cutoff_hartree: Some(180.),
        grid_override: Some([45; 3]),
        smooth_grid_override: Some([32; 3]),
        bands: Some(8),
        functional: Functional::Pbe,
        max_iterations: 200,
        gamma_real: GammaReal::Off,
        ..Default::default()
    };
    let run = k_driver::run_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &[SpeciesPotential {
                label: "Si",
                potential: &pp,
            }],
            options: &o,
        },
        Profile {
            threshold_ry: 1e-12,
            ..Profile::default()
        },
        &gamma(),
        &serial(),
    )
    .unwrap();
    let r = &run.outcome.result;
    let l = r.energy.paw.clone().unwrap();
    println!(
        "SI total {:.10} Ha (QE -46.10047758805888, diff {:.3e}); maps {}; one-centre H {:.10} xc {:.10}",
        r.total_hartree(),
        r.total_hartree() + 46.10047758805888,
        run.records.len(),
        l.one_center_hartree_ha,
        l.one_center_xc_ha
    );
    println!(
        "SI QE lines (Ry): H AE 3.55999615 PS -3.54777259 xc AE -41.11946523 PS 5.51576725 total one-centre -71.18294902"
    );
    let rho = r.uspp_report().unwrap().paw.clone().unwrap().rho_out;
    let paw = pp.paw().unwrap();
    let mesh = pp.mesh().r();
    let n0 = PawSphere::from_upf(&pp).unwrap().r.len();
    let four_pi = 4. * PI;
    let charge = |c: &[f64], n: usize| -> f64 {
        (0..n.saturating_sub(1))
            .map(|k| {
                0.5 * (four_pi * mesh[k] * mesh[k] * c[k] * pp.mesh().rab()[k]
                    + four_pi * mesh[k + 1] * mesh[k + 1] * c[k + 1] * pp.mesh().rab()[k + 1])
            })
            .sum()
    };
    let last_core_diff = (0..mesh.len())
        .rev()
        .find(|&k| {
            (paw.ae_core_density[k] - paw.ps_core_density.as_ref().unwrap()[k]).abs() > 1e-12
        })
        .unwrap_or(0);
    println!(
        "SI mesh {} pts, sphere {} pts (r = {:.4}), iraug {} q_support {} ae_ps_support {}; core AE-PS last differ at {} (r = {:.4}); AE core charge {:.8} (in sphere {:.8}), PS core charge {:.8}",
        mesh.len(),
        n0,
        mesh[n0 - 1],
        paw.iraug,
        paw.q_support_index,
        paw.ae_ps_support_index,
        last_core_diff + 1,
        mesh[last_core_diff],
        charge(&paw.ae_core_density, mesh.len()),
        charge(&paw.ae_core_density, n0),
        charge(paw.ps_core_density.as_ref().unwrap(), mesh.len())
    );
    let eval = |s: &PawSphere, label: &str| {
        let oc =
            PawOneCenter::new(s, PawXc::Pbe, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
        let mut sum = (0., 0., 0., 0.);
        for block in &rho[0][..2] {
            let e = oc.evaluate(std::slice::from_ref(block)).unwrap();
            sum.0 += e.hartree_ae_ha;
            sum.1 += e.hartree_ps_ha;
            sum.2 += e.xc_ae_ha;
            sum.3 += e.xc_ps_ha;
        }
        println!(
            "SI variant {label}: per atom (Ry) H AE {:.8} H PS {:.8} xc AE {:.8} xc PS {:.8}; cell Delta xc {:.10} Ha, Delta H {:.10} Ha",
            sum.0,
            sum.1,
            sum.2,
            sum.3,
            sum.2 - sum.3,
            sum.0 - sum.1
        );
        sum.2 - sum.3
    };
    let base = eval(&PawSphere::from_upf(&pp).unwrap(), "base");
    // (a) sphere end: past the last core difference, and the full mesh.
    for (label, n) in [
        ("a: to core coincidence +20", (last_core_diff + 21).max(n0)),
        ("a: full mesh", mesh.len()),
    ] {
        let d = eval(&sphere_to(&pp, n), label) - base;
        println!("SI   change {d:+.3e} Ha");
    }
    // (a'') point-by-point sweep near the sphere end.
    for n in n0..n0 + 10 {
        eval(
            &sphere_to(&pp, n),
            &format!("a'': {n} pts r = {:.5}", mesh[n - 1]),
        );
    }
    // (a') radius sweep: absolute AE and PS terms against QE's lines.
    for rmax in [2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0] {
        let n = mesh.iter().position(|&x| x > rmax).unwrap_or(mesh.len());
        eval(&sphere_to(&pp, n), &format!("a': r <= {rmax} ({n} pts)"));
    }
    // Spherical (L = 0) parts of the one-centre valence densities.
    {
        let sp = PawSphere::from_upf(&pp).unwrap();
        let oc =
            PawOneCenter::new(&sp, PawXc::Pbe, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
        let ch = oc.channels().to_vec();
        let nb = ch.len();
        let (mut min_ps, mut r_ps, mut neg_ps) = (f64::MAX, 0., 0.);
        let (mut min_val, mut r_val) = (f64::MAX, 0.);
        for k in 0..sp.r.len() {
            let r = sp.r[k];
            let (mut ps, mut ae, mut psv) = (0., 0., 0.);
            for i in 0..nb {
                for j in 0..nb {
                    let ((a, la, ma), (b, lb, mb)) = (ch[i], ch[j]);
                    if la != lb || ma != mb {
                        continue;
                    }
                    let w = rho[0][0][i * nb + j] / (4. * PI * r * r);
                    let q = sp
                        .aug
                        .iter()
                        .find(|c| c.l == 0 && c.i == a.min(b) && c.j == a.max(b))
                        .map_or(0., |c| c.values[k]);
                    ps += w * (sp.ps_wfc[a][k] * sp.ps_wfc[b][k] + q);
                    psv += w * sp.ps_wfc[a][k] * sp.ps_wfc[b][k];
                    ae += w * sp.ae_wfc[a][k] * sp.ae_wfc[b][k];
                }
            }
            let _ = ae;
            let tot = ps + sp.ps_core[k];
            if tot < min_ps {
                min_ps = tot;
                r_ps = r;
            }
            if ps < min_val {
                min_val = ps;
                r_val = r;
            }
            if tot < 0. {
                neg_ps += 4. * PI * r * r * tot * sp.rab[k];
            }
            let _ = psv;
        }
        println!(
            "SI spherical PS one-centre density: min (valence + n^ + n~_c) {min_ps:.4e} at r = {r_ps:.4}; min (valence + n^) {min_val:.4e} at r = {r_val:.4}; negative charge {neg_ps:.3e} e"
        );
    }
    // (e) angular quadrature sensitivity of Delta xc (cell, Ha).
    {
        let sp = PawSphere::from_upf(&pp).unwrap();
        let mut grids: Vec<AngularGrid> =
            [LebedevOrder::L110, LebedevOrder::L194, LebedevOrder::L302]
                .into_iter()
                .map(AngularGrid::lebedev)
                .collect();
        for (t, f) in [
            (3, 6),
            (4, 8),
            (5, 10),
            (6, 12),
            (8, 16),
            (12, 24),
            (48, 96),
        ] {
            grids.push(AngularGrid::gauss_product(t, f).unwrap());
        }
        for g in grids {
            let name = g.name().to_string();
            let oc = PawOneCenter::new(&sp, PawXc::Pbe, g).unwrap();
            let mut dxc = 0.;
            for block in &rho[0][..2] {
                let e = oc.evaluate(std::slice::from_ref(block)).unwrap();
                dxc += e.xc_ae_ha - e.xc_ps_ha;
            }
            println!(
                "SI angular {name}: Delta xc {dxc:.10} Ha, change vs 302 {:+.3e}",
                dxc - base
            );
        }
    }
    // QE 7.6's converged rho_ij (dev08 PR #137, paw.txt; whitespace text
    // of 2 x 18 x 18 values in QE's channel order) mapped onto BAANDI's real
    // harmonics: m order from the record (p: z, x, y; d: z2, xz, yz, x2-y2,
    // xy), signs chosen by the closest match to BAANDI's converged rho.
    if let Ok(path) = std::env::var("BAANDI_PAW_SI_QE_RHOIJ") {
        let vals: Vec<f64> = std::fs::read_to_string(path)
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        let nb = 18;
        assert_eq!(vals.len(), 2 * nb * nb);
        // BAANDI channel order: projector, m = -l..l. QE local m order -> BAANDI offset.
        let ls = [0usize, 0, 1, 1, 2, 2];
        let mut target = Vec::new(); // BAANDI index of each QE index
        let mut lm_of = Vec::new(); // (l, BAANDI m offset) of each BAANDI index
        let mut start = 0;
        for &l in &ls {
            let offs: &[usize] = match l {
                0 => &[0],
                1 => &[1, 2, 0],
                _ => &[2, 3, 1, 4, 0],
            };
            for &o in offs {
                target.push(start + o);
            }
            for o in 0..2 * l + 1 {
                lm_of.push((l, o));
            }
            start += 2 * l + 1;
        }
        let map = |signs: &[f64; 8]| -> Vec<Vec<f64>> {
            let sign = |b: usize| {
                let (l, o) = lm_of[b];
                match l {
                    0 => 1.,
                    1 => signs[o],
                    _ => signs[3 + o],
                }
            };
            (0..2)
                .map(|a| {
                    let mut m = vec![0.; nb * nb];
                    for i in 0..nb {
                        for j in 0..nb {
                            let (bi, bj) = (target[i], target[j]);
                            m[bi * nb + bj] = vals[a * nb * nb + i * nb + j] * sign(bi) * sign(bj);
                        }
                    }
                    m
                })
                .collect()
        };
        let mut best = (f64::MAX, [1.; 8]);
        for bits in 0..256u32 {
            let mut signs = [1.; 8];
            for (k, s) in signs.iter_mut().enumerate() {
                if bits >> k & 1 == 1 {
                    *s = -1.;
                }
            }
            let q = map(&signs);
            let dist = (0..2)
                .map(|a| {
                    q[a].iter()
                        .zip(&rho[0][a])
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>()
                })
                .sum::<f64>()
                .sqrt();
            if dist < best.0 {
                best = (dist, signs);
            }
        }
        let q = map(&best.1);
        let maxdiff = q
            .iter()
            .flatten()
            .zip(rho[0].iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        println!(
            "SI QE rho_ij mapped: signs {:?}; ||rho_QE - rho_BAANDI||_F = {:.3e}, max |d rho| = {maxdiff:.3e}",
            best.1, best.0
        );
        let oc = PawOneCenter::new(
            &PawSphere::from_upf(&pp).unwrap(),
            PawXc::Pbe,
            AngularGrid::lebedev(LebedevOrder::L302),
        )
        .unwrap();
        let mut t = [0.; 4];
        for block in &q[..2] {
            let e = oc.evaluate(std::slice::from_ref(block)).unwrap();
            t[0] += e.hartree_ae_ha;
            t[1] += e.hartree_ps_ha;
            t[2] += e.xc_ae_ha;
            t[3] += e.xc_ps_ha;
        }
        // For the independent oracle: rho_QE in BAANDI order (2 x 18 x 18).
        if let Ok(out) = std::env::var("BAANDI_PAW_SI_QE_RHO_OUT") {
            let text: Vec<String> = q
                .iter()
                .flat_map(|m| {
                    m.chunks(nb).map(|row| {
                        row.iter()
                            .map(|v| format!("{v:.17e}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                })
                .collect();
            std::fs::write(out, text.join("\n") + "\n").unwrap();
        }
        // LDA-PW92 control at rho_QE (same sphere).
        let lda = PawOneCenter::new(
            &PawSphere::from_upf(&pp).unwrap(),
            PawXc::LdaPw,
            AngularGrid::lebedev(LebedevOrder::L302),
        )
        .unwrap();
        let (mut ae, mut ps) = (0., 0.);
        for block in &q[..2] {
            let e = lda.evaluate(std::slice::from_ref(block)).unwrap();
            ae += e.xc_ae_ha;
            ps += e.xc_ps_ha;
        }
        println!(
            "SI LDA-PW92 at rho_QE: xc AE {ae:.10} xc PS {ps:.10} Delta {:.10} Ha",
            ae - ps
        );
        println!(
            "SI one-centre at rho_QE: H AE {:.8} H PS {:.8} xc AE {:.10} xc PS {:.10}; Delta H {:.10} (QE 0.01222356, diff {:+.3e}); Delta xc {:.10} (QE -35.60369798, diff {:+.3e}) Ha",
            t[0],
            t[1],
            t[2],
            t[3],
            t[0] - t[1],
            t[0] - t[1] - 0.01222356,
            t[2] - t[3],
            t[2] - t[3] + 35.60369798
        );
    }
    // (b) compensation charge left out of the PS density (Hartree changes too;
    // read the XC part only).
    let mut s = PawSphere::from_upf(&pp).unwrap();
    for q in &mut s.aug {
        q.values.iter_mut().for_each(|v| *v = 0.);
    }
    let d = eval(&s, "b: no n^ in PS") - base;
    println!("SI   change {d:+.3e} Ha");
    // (c) core conventions.
    let mut s = PawSphere::from_upf(&pp).unwrap();
    s.ps_core.iter_mut().for_each(|v| *v = 0.);
    let d = eval(&s, "c: no PS core") - base;
    println!("SI   change {d:+.3e} Ha");
    // (d) radial quadrature: every second mesh point (dx doubled).
    let full = PawSphere::from_upf(&pp).unwrap();
    let pick = |v: &[f64]| v.iter().step_by(2).copied().collect::<Vec<_>>();
    let coarse = PawSphere {
        r: pick(&full.r),
        rab: full.rab.iter().step_by(2).map(|v| 2. * v).collect(),
        l: full.l.clone(),
        ae_wfc: full.ae_wfc.iter().map(|v| pick(v)).collect(),
        ps_wfc: full.ps_wfc.iter().map(|v| pick(v)).collect(),
        aug: full
            .aug
            .iter()
            .map(|a| dft_physics::paw::SphereAugmentation {
                values: pick(&a.values),
                ..a.clone()
            })
            .collect(),
        ae_core: pick(&full.ae_core),
        ps_core: pick(&full.ps_core),
    };
    let d = eval(&coarse, "d: dx doubled") - base;
    println!("SI   change {d:+.3e} Ha (h^p estimate of the radial error)");
}

/// Owner review of the softened synthetic set: the ORIGINAL sharp set (AE -
/// PS amplitude 0.3, AE core alpha = 6) fails closed by name in the audited
/// plane-wave XC screening at 12 Ha (negative total density from Fourier
/// truncation of the sharp PS core / compensation charges on the dense grid);
/// the same sets at a higher density cutoff show whether the cause is
/// resolution (not a BAANDI defect).
#[test]
fn original_sharp_synthetic_set_fails_closed_in_the_xc_audit() {
    SHARP.with(|s| s.set(true));
    let (_, cell, atoms) = cells().remove(1);
    for (label, kind, policy) in [
        (
            "limit (PS core = sharp AE core), fixed",
            Kind::PawLimit,
            None,
        ),
        (
            "PAW (AE - PS 0.3), Fermi-Dirac",
            Kind::Paw,
            Some(electronic::Policy::FermiDirac {
                theta_ha: 0.01,
                band_cap: 10,
            }),
        ),
    ] {
        let pp = dataset(kind, "SLA PZ");
        for ecutrho in [12.0, 48.0, 120.0] {
            let o = ScfOptions {
                density_cutoff_hartree: Some(ecutrho),
                bands: Some(if policy.is_some() { 10 } else { 6 }),
                ..options(6)
            };
            let result = match &policy {
                None => run_k(
                    &cell,
                    &atoms,
                    &pp,
                    &o,
                    &klist(),
                    Profile::default(),
                    &serial(),
                )
                .map(|r| (r.outcome.converged, r.outcome.result.total_hartree())),
                Some(p) => run_e(
                    &cell,
                    &atoms,
                    &pp,
                    &o,
                    &klist(),
                    Profile::default(),
                    p.clone(),
                )
                .map(|r| (r.converged, r.energy.total_hartree())),
            };
            match &result {
                Ok((c, e)) => println!(
                    "S3 sharp set {label}, ecutrho {ecutrho} Ha: converged {c}, E = {e:.10} Ha"
                ),
                Err(m) => println!("S3 sharp set {label}, ecutrho {ecutrho} Ha: REJECTED {m}"),
            }
            if ecutrho == 12.0 {
                let m = result.err().map(|e| e.to_string()).unwrap_or_default();
                assert!(
                    m.contains("XC library") && m.contains("screened charge"),
                    "{label}: {m}"
                );
            } else if ecutrho == 120.0 {
                // Measured 2026-12-01: the limit set passes the audit at 120
                // Ha (still rejected at 48), the PAW set from 48 Ha on: the
                // rejection is resolution of the sharp core / compensation
                // charges, not a defect.
                assert!(result.is_ok_and(|(c, _)| c), "{label} at {ecutrho} Ha");
            }
        }
    }
}

// ------------------------------------------------------------------------
// USPP/PAW crystal symmetry (spec section 9): Wigner-D rho_ij average wired
// into the unpolarized SCF; collinear spin and the dual grid fail closed.
/// Symmetry gates swap a process-global control; run them one at a time.
static SYMMETRY_RUNS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Spec `docs/roadmap/uspp-paw-symmetry-spec.md` section 9 (local
/// synthetic gate). An unpolarized USPP/PAW run on the irreducible k list
/// with the Wigner-D becsum average reproduces the full-mesh symmetry-off
/// run with the same FFT grid, cutoffs, bands, threshold and start.
///
/// Fermi-Dirac gate on the slab cell (P4/mmm-like, polar C4v sites where
/// the s-p_z block of rho_ij is allowed, a mirror swapping the atoms):
/// |dF| <= 1e-10 Ha for the mesh and crystal groups. Negative controls: a
/// wrong average (identity atom map, parity-free rotations) must miss the
/// full mesh by more than 1e-6 on both kinds; skipping the average must miss
/// it on PAW (`D^PAW[rho_ij]`) and must NOT change the USPP state (`n_aug` is
/// linear and covariant and `D^eff` does not depend on rho_ij). The
/// augmentation charge and the PAW `rho_out` are reported with the noise
/// floor of the full mesh itself (the same run with the k list reversed).
fn symmetry_gate(kind: Kind, label: &str) {
    use dft_engine::refscf::{
        symmetry::Prepared,
        uspp::becsum_symmetry_control::{Control, with},
    };
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let (_, cell, atoms) = cells().remove(2);
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 1], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    assert!(prepared.points().len() < full.len(), "fixture must reduce");
    let pp = dataset(kind, "SLA PZ");
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    // 14 bands: a too small band count lets a symmetric start subspace miss
    // a degenerate state the full mesh finds (spec section 9 finding).
    let fd = electronic::Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 14,
    };
    struct Out {
        f: f64,
        aug: f64,
        rho: Vec<Vec<f64>>,
    }
    let of = |r: &electronic::Run| -> Out {
        assert!(r.converged, "{label}: not converged");
        let u = r.uspp_report().expect("USPP report");
        Out {
            f: r.thermodynamics.free_energy_ha,
            aug: u.augmentation_charge,
            rho: u
                .paw
                .as_ref()
                .map(|p| p.rho_out[0].clone())
                .unwrap_or_default(),
        }
    };
    let rho_diff = |a: &Out, b: &Out| {
        a.rho
            .iter()
            .flatten()
            .zip(b.rho.iter().flatten())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    };
    let base0 = ScfOptions {
        cutoff_hartree: 5.0,
        density_cutoff_hartree: Some(20.0),
        bands: Some(14),
        ..options(6)
    };
    let fd_sym = |base: &ScfOptions, crystal: bool| {
        let o = ScfOptions {
            crystal_density_group: crystal,
            ..base.clone()
        };
        electronic::run_prepared_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &o,
            },
            tight(),
            &prepared,
            fd.clone(),
            &serial(),
        )
    };
    let grid = fd_sym(&base0, true)
        .map(|r| r.uspp_report().expect("USPP report").dense_grid)
        .unwrap();
    let base = ScfOptions {
        grid_override: Some(grid),
        ..base0
    };
    let off = run_e(&cell, &atoms, &pp, &base, &full, tight(), fd.clone()).unwrap();
    assert_eq!(off.uspp_report().unwrap().dense_grid, grid, "same grid");
    let reference = of(&off);
    let reversed: Vec<KPoint> = full.iter().rev().cloned().collect();
    let floor = of(&run_e(&cell, &atoms, &pp, &base, &reversed, tight(), fd.clone()).unwrap());
    println!(
        "{label} slab: grid {grid:?}, {} of {} k, |G| mesh {} crystal {}; full-mesh noise floor (k list reversed): |dF| {:.2e}, |d aug| {:.2e}, max |d rho_out| {:.2e}",
        prepared.points().len(),
        full.len(),
        prepared.operations(false).len(),
        prepared.operations(true).len(),
        (floor.f - reference.f).abs(),
        (floor.aug - reference.aug).abs(),
        rho_diff(&floor, &reference)
    );
    for (group, crystal) in [("mesh", false), ("crystal", true)] {
        let got = of(&fd_sym(&base, crystal).unwrap());
        let df = (got.f - reference.f).abs();
        println!(
            "{label} FD {group} group: F {:.13} vs full mesh {:.13}; |dF| {df:.2e} Ha, |d aug| {:.2e}, max |d rho_out| {:.2e}",
            got.f,
            reference.f,
            (got.aug - reference.aug).abs(),
            rho_diff(&got, &reference)
        );
        assert!(df <= 1e-10, "{label} {group}: |dF| {df:e}");
    }
    for control in [Control::Skip, Control::IdentityAtomMap, Control::NoParity] {
        match with(control, || fd_sym(&base, true)) {
            Err(e) => println!("{label} control {control:?}: rejected ({e})"),
            Ok(r) => {
                let got = of(&r);
                let d = (got.f - reference.f)
                    .abs()
                    .max((got.aug - reference.aug).abs())
                    .max(rho_diff(&got, &reference));
                println!("{label} control {control:?}: max deviation {d:.2e}");
                if kind == Kind::UsLimit && control == Control::Skip {
                    // USPP: n_aug is linear and covariant and D^eff does not
                    // depend on rho_ij, so the projected density already
                    // carries the average: skipping it must not matter.
                    assert!(d <= 1e-6, "{label}: USPP state changed by Skip: {d:e}");
                } else {
                    assert!(d > 1e-6, "{label} control {control:?} not detected: {d:e}");
                }
            }
        }
    }
}

/// The fixed-occupation k driver with symmetry on an insulating fcc fixture
/// (one atom per cell, a = 12 Bohr, z = 2, the s-derived band occupied; the
/// diamond-structure fixture cannot be insulating at an even band count below
/// four because of the X-point pairing and the Gamma p triplet; the test
/// asserts the gap on the full mesh so a metallic fixture cannot pass with a
/// symmetry-broken reference): |dE| <= 1e-10 Ha against the full mesh.
fn k_driver_symmetry_gate(kind: Kind, label: &str) {
    use dft_engine::refscf::symmetry::Prepared;
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let a = 12.0;
    let cell = Cell::from_user_rows_bohr([
        [0.0, a / 2.0, a / 2.0],
        [a / 2.0, 0.0, a / 2.0],
        [a / 2.0, a / 2.0, 0.0],
    ])
    .unwrap();
    let atoms = vec![Atom::new("Xx", [0.0; 3])];
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    let pp = dft_upf::parse_upf_any_class(&text(kind, 2., "SLA PZ", None)).unwrap();
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let base0 = ScfOptions {
        cutoff_hartree: 4.0,
        density_cutoff_hartree: Some(16.0),
        bands: Some(6),
        ..options(6)
    };
    let k_sym = |base: &ScfOptions, crystal: bool| {
        let o = ScfOptions {
            crystal_density_group: crystal,
            ..base.clone()
        };
        k_driver::run_prepared_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &o,
            },
            tight(),
            &prepared,
            &serial(),
        )
    };
    let grid = k_sym(&base0, true)
        .map(|r| {
            r.outcome
                .result
                .uspp_report()
                .expect("USPP report")
                .dense_grid
        })
        .unwrap();
    let base = ScfOptions {
        grid_override: Some(grid),
        ..base0
    };
    let reference = run_k(&cell, &atoms, &pp, &base, &full, tight(), &serial()).unwrap();
    assert!(reference.outcome.converged, "{label} k full mesh");
    let ks = &reference.outcome.result.k_points;
    let homo = ks
        .iter()
        .map(|k| k.solution.eigenvalues[0])
        .fold(f64::MIN, f64::max);
    let lumo = ks
        .iter()
        .map(|k| k.solution.eigenvalues[1])
        .fold(f64::MAX, f64::min);
    println!(
        "{label} k fixture gap on the full mesh: {:.4} Ha",
        lumo - homo
    );
    assert!(lumo - homo > 0.02, "{label}: k fixture is not insulating");
    let e0 = reference.outcome.result.energy.total_hartree();
    let a0 = reference
        .outcome
        .result
        .uspp_report()
        .unwrap()
        .augmentation_charge;
    for (group, crystal) in [("mesh", false), ("crystal", true)] {
        let r = k_sym(&base, crystal).unwrap();
        assert!(r.outcome.converged, "{label} k {group}");
        let e = r.outcome.result.energy.total_hartree();
        let a = r.outcome.result.uspp_report().unwrap().augmentation_charge;
        println!(
            "{label} k driver fcc one atom z=2 {group} group ({} of {} k): E {e:.13} vs full mesh {e0:.13}; |dE| {:.2e} Ha, |d aug| {:.2e}",
            prepared.points().len(),
            full.len(),
            (e - e0).abs(),
            (a - a0).abs()
        );
        assert!(
            (e - e0).abs() <= 1e-10,
            "{label} k {group}: |dE| {:e}",
            (e - e0).abs()
        );
    }
}

#[test]
fn uspp_symmetry_reproduces_the_full_mesh() {
    symmetry_gate(Kind::UsLimit, "USPP");
}

#[test]
fn paw_symmetry_reproduces_the_full_mesh() {
    symmetry_gate(Kind::Paw, "PAW");
}

#[test]
fn uspp_symmetry_k_driver_reproduces_the_full_mesh() {
    k_driver_symmetry_gate(Kind::UsLimit, "USPP");
}

#[test]
fn paw_symmetry_k_driver_reproduces_the_full_mesh() {
    k_driver_symmetry_gate(Kind::Paw, "PAW");
}

/// Collinear spin with crystal symmetry stays rejected for USPP/PAW.
#[test]
fn augmented_symmetry_rejects_collinear_spin() {
    use dft_engine::refscf::symmetry::Prepared;
    let (_, cell, atoms) = cells().remove(0);
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.5, 0.5, 0.5]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, false).unwrap();
    let o = ScfOptions {
        density_cutoff_hartree: Some(6.0),
        functional: Functional::LdaPw,
        ..options(8)
    };
    for (label, kind) in [("PAW", Kind::Paw), ("USPP", Kind::UsLimit)] {
        let pp = dataset(kind, "SLA PW");
        let species = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let m = electronic::run_prepared_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &o,
            },
            Profile::default(),
            &prepared,
            polarized(),
            &serial(),
        )
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
        println!("{label} collinear + symmetry: {m}");
        assert!(m.contains("unpolarized runs only"), "{label}: {m:?}");
    }
}

/// One electronic-driver run on a fixture, symmetry off on `points` (when
/// `prepared` is `None`) or on the prepared irreducible list.
#[allow(clippy::too_many_arguments)]
fn fd_arm(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    base: &ScfOptions,
    points: &[KPoint],
    prepared: Option<(&dft_engine::refscf::symmetry::Prepared, bool)>,
    bands: usize,
) -> Result<electronic::Run, dft_engine::ScfError> {
    let fd = electronic::Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: bands,
    };
    let species = [SpeciesPotential {
        label: "Xx",
        potential: pp,
    }];
    match prepared {
        None => run_e(cell, atoms, pp, base, points, tight(), fd),
        Some((p, crystal)) => {
            let o = ScfOptions {
                crystal_density_group: crystal,
                ..base.clone()
            };
            electronic::run_prepared_with(
                StartInput {
                    cell,
                    atoms,
                    potentials: &species,
                    options: &o,
                },
                tight(),
                p,
                fd,
                &serial(),
            )
        }
    }
}

/// Spec section 10.1 (diagnostic, #[ignore]; H200 command in the spec):
/// isolate the augmented 10-band Fermi-Dirac counterexample of section 9 on
/// the fcc fixture (MP 2x2x2 unshifted, 3 / 12 Ha, FFT 12^3, theta 0.01 Ha,
/// threshold 1e-13 Ry), one factor at a time: band count, the start
/// subspace (the dataset's atomic s and p orbitals with kinetic completion,
/// against the same dataset with PP_PSWFC emptied so the start is the
/// lowest-kinetic plane waves; `free_electron_initial_guess` is not read by
/// this path), symmetry on against the full mesh, the becsum average
/// (skip), the group (mesh vs crystal) and the irreducible list without any
/// symmetrization.
/// Prints free energy, maps, coverage misses and the Gamma block
/// (eigenvalues, occupations, residuals) of every arm, and the full-mesh
/// Gamma states the arm does not reproduce within 1e-4 Ha.
#[test]
#[ignore = "diagnostic: spec section 10.1, run on H200 with --ignored --nocapture"]
fn ten_band_counterexample_isolation() {
    use dft_engine::refscf::{
        symmetry::Prepared,
        uspp::becsum_symmetry_control::{Control, with},
    };
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let (_, cell, atoms) = cells().remove(0);
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    let gamma = |r: &electronic::Run| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let b = r.blocks[0]
            .iter()
            .find(|b| b.point.fractional == [0.; 3])
            .expect("Gamma block");
        (
            b.eigenvalues_ha.clone(),
            b.occupations.clone(),
            b.residuals_ha.clone(),
        )
    };
    let kinetic_only = |kind: Kind| {
        let t = text(kind, 4., "SLA PZ", None);
        let (a, b) = (
            t.find("<PP_PSWFC>").unwrap(),
            t.find("</PP_PSWFC>").unwrap(),
        );
        let t = format!(
            "{}<PP_PSWFC></PP_PSWFC>{}",
            &t[..a],
            &t[b + "</PP_PSWFC>".len()..]
        )
        .replace(
            "number_of_wfc=\"2\" number_of_proj",
            "number_of_wfc=\"0\" number_of_proj",
        );
        dft_upf::parse_upf_any_class(&t).unwrap()
    };
    let cases = [
        (
            "NC",
            "kinetic start (no PP_PSWFC)",
            nc_common::potential(4., 1., true, 401),
        ),
        ("USPP", "atomic s,p start", dataset(Kind::UsLimit, "SLA PZ")),
        (
            "USPP",
            "kinetic start (PP_PSWFC emptied)",
            kinetic_only(Kind::UsLimit),
        ),
        ("PAW", "atomic s,p start", dataset(Kind::Paw, "SLA PZ")),
        (
            "PAW",
            "kinetic start (PP_PSWFC emptied)",
            kinetic_only(Kind::Paw),
        ),
    ];
    for (label, start, pp) in cases {
        {
            let base = ScfOptions {
                cutoff_hartree: 3.0,
                density_cutoff_hartree: Some(12.0),
                grid_override: Some([12; 3]),
                ..options(6)
            };
            let mut reference: Option<Vec<f64>> = None;
            let arms: [(&str, usize, Option<bool>, bool, Control); 7] = [
                ("full mesh, sym off", 14, None, false, Control::On),
                ("full mesh, sym off", 10, None, false, Control::On),
                ("crystal group", 10, Some(true), false, Control::On),
                ("mesh group", 10, Some(false), false, Control::On),
                (
                    "crystal group, avg skipped",
                    10,
                    Some(true),
                    false,
                    Control::Skip,
                ),
                ("irreducible list, sym off", 10, None, true, Control::On),
                ("crystal group", 14, Some(true), false, Control::On),
            ];
            for (arm, bands, group, irreducible, control) in arms {
                let o = ScfOptions {
                    bands: Some(bands),
                    ..base.clone()
                };
                let points: Vec<KPoint> = if irreducible {
                    prepared.points().to_vec()
                } else {
                    full.clone()
                };
                let run = with(control, || {
                    fd_arm(
                        &cell,
                        &atoms,
                        &pp,
                        &o,
                        &points,
                        group.map(|c| (&prepared, c)),
                        bands,
                    )
                });
                let r = match run {
                    Ok(r) => r,
                    Err(e) => {
                        println!("{label} | {start} | {arm} | {bands} bands: error {e}");
                        continue;
                    }
                };
                let (e, f, res) = gamma(&r);
                let fmt = |v: &[f64]| {
                    v.iter()
                        .map(|x| format!("{x:.5}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                println!(
                    "{label} | {start} | {arm} | {bands} bands: F {:.12} Ha, converged {}, maps {}, coverage misses {}",
                    r.thermodynamics.free_energy_ha,
                    r.converged,
                    r.history.len(),
                    r.coverage_misses.len()
                );
                println!("    Gamma eps {}", fmt(&e));
                println!("    Gamma occ {}", fmt(&f));
                println!(
                    "    Gamma res {}",
                    res.iter()
                        .map(|x| format!("{x:.1e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                match &reference {
                    None => reference = Some(e),
                    Some(full_eps) => {
                        let missing: Vec<String> = full_eps
                            .iter()
                            .take(bands)
                            .filter(|x| e.iter().all(|y| (*x - y).abs() > 1e-4))
                            .map(|x| format!("{x:.5}"))
                            .collect();
                        println!(
                            "    Gamma states of the 14-band full mesh missing here: [{}]",
                            missing.join(" ")
                        );
                    }
                }
            }
        }
    }
}

/// Spec section 10.2: on a P1 cell (the skewed two-atom cell is P-1, so a
/// third atom removes the inversion; the test asserts |G| = 1) symmetry on
/// must reproduce symmetry off. The unshifted 2x2x2 mesh holds only
/// time-reversal-invariant points, so the k list is the full mesh and the
/// only difference is the identity projector's FFT round trip and the
/// identity becsum average. Gate |dF| <= 1e-10 Ha with and without time
/// reversal; bitwise equality of F is reported, not required. The P-1 cell
/// (|G| = 2) is run too.
fn p1_symmetry_matches_symmetry_off(kind: Kind, label: &str) {
    use dft_engine::refscf::symmetry::Prepared;
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let (_, cell, pm1) = cells().remove(1);
    let mut p1 = pm1.clone();
    p1.push(Atom::new("Xx", [0.37, 0.88, 0.02]));
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
    let pp = dataset(kind, "SLA PZ");
    let base0 = ScfOptions {
        cutoff_hartree: 3.0,
        density_cutoff_hartree: Some(12.0),
        bands: Some(14),
        ..options(6)
    };
    for (name, atoms, tr, order) in [
        ("P1", &p1, false, 1usize),
        ("P1", &p1, true, 1),
        ("P-1", &pm1, true, 2),
    ] {
        let atoms = atoms.as_slice();
        let prepared = Prepared::new(&cell, atoms, &full, 1e-7, tr).unwrap();
        assert_eq!(
            prepared.operations(true).len(),
            order,
            "{label} {name}: group order"
        );
        let on0 = fd_arm(
            &cell,
            atoms,
            &pp,
            &base0,
            &full,
            Some((&prepared, true)),
            14,
        )
        .unwrap();
        let grid = on0.uspp_report().expect("USPP report").dense_grid;
        let base = ScfOptions {
            grid_override: Some(grid),
            ..base0.clone()
        };
        let on = fd_arm(&cell, atoms, &pp, &base, &full, Some((&prepared, true)), 14).unwrap();
        let off = fd_arm(&cell, atoms, &pp, &base, &full, None, 14).unwrap();
        assert!(on.converged && off.converged, "{label}: not converged");
        let (a, b) = (
            on.thermodynamics.free_energy_ha,
            off.thermodynamics.free_energy_ha,
        );
        println!(
            "{label} {name} (time reversal {tr}): |G| {}, {} of {} k, grid {grid:?}: F on {a:.13} off {b:.13}, |dF| {:.2e} Ha, bitwise equal {}",
            prepared.operations(true).len(),
            prepared.points().len(),
            full.len(),
            (a - b).abs(),
            a.to_bits() == b.to_bits()
        );
        assert!(
            (a - b).abs() <= 1e-10,
            "{label} {name} tr {tr}: |dF| {:e}",
            (a - b).abs()
        );
    }
}

#[test]
fn uspp_p1_symmetry_matches_symmetry_off() {
    p1_symmetry_matches_symmetry_off(Kind::UsLimit, "USPP");
}

#[test]
fn paw_p1_symmetry_matches_symmetry_off() {
    p1_symmetry_matches_symmetry_off(Kind::Paw, "PAW");
}

/// Spec section 10.3: a transposed Wigner-D (`D(R)^T = D(R^-1)` with the
/// atom map of `R`) is invisible in the complete group average whenever
/// every site permutation is its own inverse: reindexing the sum by
/// `g -> g^-1` maps the transposed sum onto the production one, even with a
/// fourfold rotation. That always holds with at most two sites, so the
/// two-atom slab of section 9 cannot detect it (measured 0 difference) and
/// is not used for this control. The discriminating fixture is a tetragonal P4 cell with four
/// atoms on general positions cycled by the fourfold axis (atom 1 -> 2 under
/// C4, 1 -> 4 under C4^-1), z = 2 per atom. Gate: symmetry on reproduces
/// the full mesh (|dF| <= 1e-10 Ha) and the transposed control misses it by
/// more than 1e-6 on both kinds. The slab result of the control is printed
/// for information.
fn transposed_d_is_detected(kind: Kind, label: &str) {
    use dft_engine::refscf::{
        symmetry::Prepared,
        uspp::becsum_symmetry_control::{Control, with},
    };
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let a = 8.0;
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., 6.]]).unwrap();
    let (x, y, z) = (0.25, 0.1, 0.5);
    let atoms = vec![
        Atom::new("Xx", [x, y, z]),
        Atom::new("Xx", [1. - y, x, z]),
        Atom::new("Xx", [1. - x, 1. - y, z]),
        Atom::new("Xx", [y, 1. - x, z]),
    ];
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 1], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    let pp = dft_upf::parse_upf_any_class(&text(kind, 2., "SLA PZ", None)).unwrap();
    // 16 bands: at 12 the full mesh can miss the partly occupied Gamma
    // state at 0.655 Ha (USPP; machine-dependent, spec section 10.3) and
    // both arms miss a 0.711 Ha state (PAW).
    let bands = 16;
    let base0 = ScfOptions {
        cutoff_hartree: 3.0,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        ..options(6)
    };
    let on0 = fd_arm(
        &cell,
        &atoms,
        &pp,
        &base0,
        &full,
        Some((&prepared, true)),
        bands,
    )
    .unwrap();
    let grid = on0.uspp_report().expect("USPP report").dense_grid;
    let base = ScfOptions {
        grid_override: Some(grid),
        ..base0
    };
    let off = fd_arm(&cell, &atoms, &pp, &base, &full, None, bands).unwrap();
    assert!(off.converged, "{label}: full mesh not converged");
    let f0 = off.thermodynamics.free_energy_ha;
    let ops = prepared.operations(true);
    let order4 = ops
        .iter()
        .filter(|o| {
            let r = o.rotation;
            let mut m = r;
            let mut n = 1;
            while m != [[1, 0, 0], [0, 1, 0], [0, 0, 1]] && n < 7 {
                m = std::array::from_fn(|i| {
                    std::array::from_fn(|j| (0..3).map(|k| m[i][k] * r[k][j]).sum())
                });
                n += 1;
            }
            n > 2
        })
        .count();
    println!(
        "{label} P4 fixture: |G| {} ({order4} operations of order > 2), {} of {} k, grid {grid:?}",
        ops.len(),
        prepared.points().len(),
        full.len()
    );
    assert!(order4 > 0, "{label}: fixture lost its fourfold axis");
    // Discriminability on the detected group, before any SCF: (a) some
    // site permutation is not an involution, and (b) the production and the
    // transposed symmetrizer give different site blocks for an s-p_x seed on
    // site 0 (channels l = 0, 0, 1: index 0 is s, index 4 is m = +1). A
    // quadratic p-p seed cannot discriminate an in-plane C4: there
    // R^-1 = -R in the plane, so R M R^T = R^-1 M R^-T (measured 2.8e-17
    // with a p_x p_x seed); the s-p block is linear in R.
    let cycles = ops
        .iter()
        .filter(|o| {
            let p = &o.atom_permutation;
            (0..p.len()).any(|a| p[p[a]] != a)
        })
        .count();
    assert!(
        cycles > 0,
        "{label}: every site permutation is an involution"
    );
    let atom_ls = vec![vec![0usize, 0, 1]; atoms.len()];
    let lattice = cell.lattice_columns_bohr();
    let inverse = |r: [[i32; 3]; 3]| -> [[i32; 3]; 3] {
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        let c = |i: usize, j: usize| {
            let (a, b) = ((i + 1) % 3, (i + 2) % 3);
            let (x, y) = ((j + 1) % 3, (j + 2) % 3);
            r[a][x] * r[b][y] - r[a][y] * r[b][x]
        };
        std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) * det))
    };
    let transposed: Vec<_> = ops
        .iter()
        .map(|o| {
            let mut o = o.clone();
            o.rotation = inverse(o.rotation);
            o
        })
        .collect();
    use dft_physics::uspp::symmetry::BecsumSymmetrizer;
    let good = BecsumSymmetrizer::new(&lattice, &atom_ls, ops).unwrap();
    let bad = BecsumSymmetrizer::new(&lattice, &atom_ls, &transposed).unwrap();
    let nc = 5;
    let mut seed = vec![0.0; good.packed_len()];
    seed[4] = 1.0;
    seed[4 * nc] = 1.0;
    let (sg, sb) = (
        good.symmetrize(&seed).unwrap(),
        bad.symmetrize(&seed).unwrap(),
    );
    let gap = sg
        .iter()
        .zip(&sb)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    println!(
        "{label} P4 discriminability: {cycles} operations with a non-involutive site permutation; s-p_x seed, max |production - transposed| block element {gap:.3e}"
    );
    assert!(
        gap > 1e-3,
        "{label}: transposed symmetrizer not discriminable: {gap:e}"
    );
    assert!(
        prepared.points().len() < full.len(),
        "{label}: fixture must reduce"
    );
    for (control, expect_match) in [
        (Control::On, true),
        (Control::TransposeD, false),
        (Control::IdentityAtomMap, false),
    ] {
        let r = with(control, || {
            fd_arm(
                &cell,
                &atoms,
                &pp,
                &base,
                &full,
                Some((&prepared, true)),
                bands,
            )
        });
        match r {
            Err(e) => {
                println!("{label} P4 {control:?}: rejected ({e})");
                assert!(!expect_match, "{label}: production run failed: {e}");
            }
            Ok(r) => {
                let d = (r.thermodynamics.free_energy_ha - f0).abs();
                println!(
                    "{label} P4 {control:?}: F {:.13} vs full mesh {f0:.13}, |dF| {d:.2e} Ha (converged {})",
                    r.thermodynamics.free_energy_ha, r.converged
                );
                if expect_match {
                    assert!(r.converged && d <= 1e-10, "{label} P4: |dF| {d:e}");
                } else {
                    assert!(d > 1e-6, "{label} P4 {control:?} not detected: {d:e}");
                }
            }
        }
    }
    // Information: the transposed control on the section 9 slab.
    let (_, slab, slab_atoms) = cells().remove(2);
    let mesh = dft_geometry::kpoints::monkhorst_pack([2, 2, 1], [0.; 3]).unwrap();
    let sp = Prepared::new(&slab, &slab_atoms, &mesh, 1e-7, true).unwrap();
    let spp = dataset(kind, "SLA PZ");
    let so = ScfOptions {
        cutoff_hartree: 5.0,
        density_cutoff_hartree: Some(20.0),
        bands: Some(14),
        ..options(6)
    };
    let on = fd_arm(&slab, &slab_atoms, &spp, &so, &mesh, Some((&sp, true)), 14);
    let tr = with(Control::TransposeD, || {
        fd_arm(&slab, &slab_atoms, &spp, &so, &mesh, Some((&sp, true)), 14)
    });
    if let (Ok(a), Ok(b)) = (on, tr) {
        println!(
            "{label} slab (information): TransposeD vs production |dF| {:.2e} Ha",
            (a.thermodynamics.free_energy_ha - b.thermodynamics.free_energy_ha).abs()
        );
    }
}

#[test]
fn uspp_transposed_wigner_d_is_detected() {
    transposed_d_is_detected(Kind::UsLimit, "USPP");
}

#[test]
fn paw_transposed_wigner_d_is_detected() {
    transposed_d_is_detected(Kind::Paw, "PAW");
}

/// Spec section 10.3 (diagnostic, #[ignore]): the P4 fixture's USPP
/// full-mesh symmetry-off reference converged to different states on two
/// machines at 12 bands. Prints, for 12 and 16 bands, the symmetry-off and
/// symmetry-on free energies and the Gamma eigenvalues and occupations.
#[test]
#[ignore = "diagnostic: spec section 10.3, run with --ignored --nocapture"]
fn p4_reference_band_diagnostic() {
    use dft_engine::refscf::symmetry::Prepared;
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let a = 8.0;
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., 6.]]).unwrap();
    let (x, y, z) = (0.25, 0.1, 0.5);
    let atoms = vec![
        Atom::new("Xx", [x, y, z]),
        Atom::new("Xx", [1. - y, x, z]),
        Atom::new("Xx", [1. - x, 1. - y, z]),
        Atom::new("Xx", [y, 1. - x, z]),
    ];
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 1], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    for (label, kind) in [("USPP", Kind::UsLimit), ("PAW", Kind::Paw)] {
        let pp = dft_upf::parse_upf_any_class(&text(kind, 2., "SLA PZ", None)).unwrap();
        for bands in [12usize, 16] {
            let base = ScfOptions {
                cutoff_hartree: 3.0,
                density_cutoff_hartree: Some(12.0),
                bands: Some(bands),
                grid_override: Some([15, 15, 9]),
                ..options(6)
            };
            for (arm, sym) in [("full mesh, sym off", false), ("crystal group", true)] {
                let p = sym.then_some((&prepared, true));
                match fd_arm(&cell, &atoms, &pp, &base, &full, p, bands) {
                    Err(e) => println!("{label} {bands} bands {arm}: error {e}"),
                    Ok(r) => {
                        println!(
                            "{label} {bands} bands {arm}: F {:.13} Ha, converged {}, maps {}, coverage misses {}",
                            r.thermodynamics.free_energy_ha,
                            r.converged,
                            r.history.len(),
                            r.coverage_misses.len()
                        );
                        for b in &r.blocks[0] {
                            let f = |v: &[f64]| {
                                v.iter()
                                    .map(|e| format!("{e:.5}"))
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            };
                            println!(
                                "    k {:?} w {:.3} eps {}\n        occ {}",
                                b.point.fractional,
                                b.point.weight,
                                f(&b.eigenvalues_ha),
                                f(&b.occupations)
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Spec section 10.6 (diagnostic, #[ignore]): the P4 USPP 12-band
/// discrepancy (symmetry off misses a partly occupied Gamma state on EC2).
/// nbands, physical inputs, cutoffs, grid and threshold fixed. Reports:
/// (1) both arms at 12 bands, per-map free energy, final Gamma eigenvalues,
/// occupations and residuals; (2) the Gamma start subspace that both arms
/// build (atomic columns, Rayleigh-Ritz, lowest `bands` kept) for the full
/// list and for the irreducible list, at 12 and 16 bands, and whether the
/// 12-band start is identical bit for bit between the two lists; (3) the
/// plain-metric weight of the missing state (taken from the converged
/// 16-band symmetry-off run) in each start subspace.
#[test]
#[ignore = "diagnostic: spec section 10.6, run with --ignored --nocapture"]
fn p4_twelve_band_start_isolation() {
    use dft_engine::refscf::symmetry::Prepared;
    use dft_engine::refstart::start_kpoints;
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let a = 8.0;
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., 6.]]).unwrap();
    let (x, y, z) = (0.25, 0.1, 0.5);
    let atoms = vec![
        Atom::new("Xx", [x, y, z]),
        Atom::new("Xx", [1. - y, x, z]),
        Atom::new("Xx", [1. - x, 1. - y, z]),
        Atom::new("Xx", [y, 1. - x, z]),
    ];
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 1], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    let pp = dft_upf::parse_upf_any_class(&text(Kind::UsLimit, 2., "SLA PZ", None)).unwrap();
    let species = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let opts = |bands: usize| ScfOptions {
        cutoff_hartree: 3.0,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        grid_override: Some([15, 15, 9]),
        ..options(6)
    };
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|e| format!("{e:.5}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let gamma_block = |r: &electronic::Run| -> usize {
        r.blocks[0]
            .iter()
            .position(|b| b.point.fractional == [0.; 3])
            .expect("Gamma")
    };
    // (1) Both arms at 12 bands, and the 16-band symmetry-off control.
    let mut target: Option<Vec<dft_physics::data::Complex64>> = None;
    for (arm, bands, sym) in [
        ("sym off", 12usize, false),
        ("sym on", 12, true),
        ("sym off (16-band control)", 16, false),
    ] {
        let o = opts(bands);
        let mut r = fd_arm(
            &cell,
            &atoms,
            &pp,
            &o,
            &full,
            sym.then_some((&prepared, true)),
            bands,
        )
        .unwrap();
        println!(
            "[run] {arm}, {bands} bands: F {:.13} Ha, converged {}, maps {}, coverage misses {}",
            r.thermodynamics.free_energy_ha,
            r.converged,
            r.history.len(),
            r.coverage_misses.len()
        );
        let trace: Vec<String> = r
            .history
            .iter()
            .map(|h| format!("{:.10}", h.free_energy_ha))
            .collect();
        println!("    per-map F: {}", trace.join(" "));
        let g = gamma_block(&r);
        let b = &r.blocks[0][g];
        println!("    Gamma eps {}", fmt(&b.eigenvalues_ha));
        println!("    Gamma occ {}", fmt(&b.occupations));
        println!(
            "    Gamma res {}",
            b.residuals_ha
                .iter()
                .map(|v| format!("{v:.1e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if bands == 16 {
            r.materialize_orbitals().unwrap();
            let b = &r.blocks[0][g];
            let j = b
                .eigenvalues_ha
                .iter()
                .position(|e| (e - 0.65531).abs() < 2e-4)
                .expect("0.65531 state in the 16-band run");
            let v = b.orbitals.column(j).to_vec();
            let n = v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            target = Some(v.iter().map(|c| c / n).collect());
            println!("    target: band {j} at {:.6} Ha", b.eigenvalues_ha[j]);
        }
    }
    let target = target.unwrap();
    // (2)+(3) The start subspaces.
    let mut twelve: Vec<(String, Vec<dft_physics::data::Complex64>)> = Vec::new();
    for (list, points) in [
        ("full list", full.clone()),
        ("irreducible list", prepared.points().to_vec()),
    ] {
        for bands in [12usize, 16] {
            let o = opts(bands);
            let s = start_kpoints(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &o,
                },
                &points,
                &serial(),
            )
            .unwrap();
            let g = s
                .blocks
                .iter()
                .position(|b| b.point.fractional == [0.; 3])
                .expect("Gamma start");
            let xg = &s.orbitals.0[g];
            assert_eq!(xg.rows(), target.len(), "same Gamma basis");
            let weight: f64 = (0..xg.cols())
                .map(|j| {
                    xg.column(j)
                        .iter()
                        .zip(&target)
                        .map(|(a, b)| a.conj() * b)
                        .sum::<dft_physics::data::Complex64>()
                        .norm_sqr()
                })
                .sum();
            let gram_defect = (0..xg.cols())
                .flat_map(|i| (0..xg.cols()).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let d: dft_physics::data::Complex64 = xg
                        .column(i)
                        .iter()
                        .zip(xg.column(j))
                        .map(|(a, b)| a.conj() * b)
                        .sum();
                    (d - if i == j { 1.0 } else { 0.0 }).norm()
                })
                .fold(0.0_f64, f64::max);
            println!(
                "[start] {list}, {bands} bands: atomic columns {}, Gamma start {} x {}, orthonormality defect {gram_defect:.1e}, weight of the missing state {weight:.3e}",
                s.common.memory.atomic_columns,
                xg.rows(),
                xg.cols()
            );
            if bands == 12 {
                let flat: Vec<_> = (0..xg.cols()).flat_map(|j| xg.column(j).to_vec()).collect();
                twelve.push((list.to_string(), flat));
            }
        }
    }
    let (a, b) = (&twelve[0].1, &twelve[1].1);
    let max_diff = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (p, q)| m.max((p - q).norm()));
    println!(
        "[start] 12-band Gamma start, full vs irreducible list: bitwise equal {}, max |diff| {max_diff:.1e}",
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(p, q)| p.re.to_bits() == q.re.to_bits() && p.im.to_bits() == q.im.to_bits())
    );
}

/// START-COMPLETENESS-227 (issue #227; diagnostic and amplitude scan,
/// `#[ignore]`, release: cargo test --release -p dft-engine --test paw_scf
/// -- --ignored --nocapture start_random_scan). The known start-completeness
/// misses with the `REFSCF_START_RANDOM` switch off and on at several
/// amplitudes, against references taken with more bands (switch off):
/// (a) the P4 USPP 12-band fixture (spec 10.6/10.7), symmetry off and on,
/// reference 16 bands; (b) the fcc 10-band USPP and PAW arms of spec 10.1
/// (full mesh, symmetry off, and the crystal group), reference 14 bands.
/// Asserts only what spec 10.7 established: switch off reproduces the P4
/// miss (> 1e-6 Ha) and switch on at the default amplitude removes it
/// (<= 1e-10 Ha on both arms). Everything else is printed for the
/// amplitude decision.
#[test]
#[ignore = "diagnostic: START-COMPLETENESS-227 amplitude scan, run in release with --ignored --nocapture"]
fn start_random_scan() {
    use dft_engine::refscf::symmetry::Prepared;
    use dft_numerics::switches::RunConfig;
    let _serial = SYMMETRY_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let scope = |amp: Option<f64>| match amp {
        None => RunConfig::from_pairs(&[("refscf_start_random", "off")]).unwrap(),
        Some(a) => RunConfig::from_pairs(&[
            ("refscf_start_random", "on"),
            ("refscf_start_random_amplitude", &format!("{a}")),
        ])
        .unwrap(),
    };
    let amplitudes = [None, Some(1e-3), Some(1e-2), Some(5e-2), Some(1e-1)];
    let label = |a: Option<f64>| a.map_or("off".to_string(), |a| format!("on {a:.0e}"));
    // (a) P4 USPP.
    let a = 8.0;
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., 6.]]).unwrap();
    let (x, y, z) = (0.25, 0.1, 0.5);
    let atoms = vec![
        Atom::new("Xx", [x, y, z]),
        Atom::new("Xx", [1. - y, x, z]),
        Atom::new("Xx", [1. - x, 1. - y, z]),
        Atom::new("Xx", [y, 1. - x, z]),
    ];
    let full = dft_geometry::kpoints::monkhorst_pack([2, 2, 1], [0.; 3]).unwrap();
    let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
    let pp = dft_upf::parse_upf_any_class(&text(Kind::UsLimit, 2., "SLA PZ", None)).unwrap();
    let opts = |bands: usize| ScfOptions {
        cutoff_hartree: 3.0,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        grid_override: Some([15, 15, 9]),
        ..options(6)
    };
    let p4 = |bands: usize, sym: bool, amp: Option<f64>| {
        let _g = scope(amp).enter();
        fd_arm(
            &cell,
            &atoms,
            &pp,
            &opts(bands),
            &full,
            sym.then_some((&prepared, true)),
            bands,
        )
        .unwrap()
    };
    let f_ref = p4(16, false, None).thermodynamics.free_energy_ha;
    println!("[P4 USPP] reference 16 bands, sym off, switch off: F {f_ref:.13} Ha");
    let mut p4_df = Vec::new();
    for amp in amplitudes {
        let r16 = p4(16, false, amp);
        println!(
            "[P4 USPP] {} | 16 bands sym off: |dF| {:.2e}, maps {}",
            label(amp),
            (r16.thermodynamics.free_energy_ha - f_ref).abs(),
            r16.history.len()
        );
        for sym in [false, true] {
            let r = p4(12, sym, amp);
            let g = r.blocks[0]
                .iter()
                .find(|b| b.point.fractional == [0.; 3])
                .unwrap();
            let found = g.eigenvalues_ha.iter().any(|e| (e - 0.65531).abs() < 2e-4);
            let df = (r.thermodynamics.free_energy_ha - f_ref).abs();
            println!(
                "[P4 USPP] {} | 12 bands sym {}: |dF| {df:.2e}, converged {}, maps {}, coverage misses {}, Gamma 0.6553 state {}",
                label(amp),
                if sym { "on " } else { "off" },
                r.converged,
                r.history.len(),
                r.coverage_misses.len(),
                if found { "present" } else { "ABSENT" }
            );
            p4_df.push((amp, sym, df));
        }
    }
    // (b) fcc 10 bands (spec 10.1).
    let (_, fcc, fcc_atoms) = cells().remove(0);
    let mesh = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
    let fcc_prepared = Prepared::new(&fcc, &fcc_atoms, &mesh, 1e-7, true).unwrap();
    for (kind_label, kind) in [("USPP", Kind::UsLimit), ("PAW", Kind::Paw)] {
        let pp = dataset(kind, "SLA PZ");
        let run = |bands: usize, group: bool, amp: Option<f64>| {
            let _g = scope(amp).enter();
            let o = ScfOptions {
                cutoff_hartree: 3.0,
                density_cutoff_hartree: Some(12.0),
                grid_override: Some([12; 3]),
                bands: Some(bands),
                ..options(6)
            };
            fd_arm(
                &fcc,
                &fcc_atoms,
                &pp,
                &o,
                &mesh,
                group.then_some((&fcc_prepared, true)),
                bands,
            )
        };
        let f14 = run(14, false, None).unwrap().thermodynamics.free_energy_ha;
        println!("[fcc {kind_label}] reference 14 bands, sym off, switch off: F {f14:.13} Ha");
        for amp in amplitudes {
            for group in [false, true] {
                match run(10, group, amp) {
                    Ok(r) => println!(
                        "[fcc {kind_label}] {} | 10 bands {}: |dF| {:.2e}, converged {}, maps {}, coverage misses {}",
                        label(amp),
                        if group {
                            "crystal group"
                        } else {
                            "full mesh, sym off"
                        },
                        (r.thermodynamics.free_energy_ha - f14).abs(),
                        r.converged,
                        r.history.len(),
                        r.coverage_misses.len()
                    ),
                    Err(e) => println!("[fcc {kind_label}] {} | 10 bands: error {e}", label(amp)),
                }
            }
        }
    }
    let get = |amp: Option<f64>, sym: bool| {
        p4_df
            .iter()
            .find(|(a, s, _)| *a == amp && *s == sym)
            .unwrap()
            .2
    };
    assert!(
        get(None, false) > 1e-6,
        "switch off no longer reproduces the P4 miss"
    );
    for sym in [false, true] {
        assert!(
            get(Some(5e-2), sym) <= 1e-10,
            "switch on (0.05) leaves the P4 miss, sym {sym}"
        );
    }
}

/// START-COMPLETENESS-227 trace (diagnostic, `#[ignore]`): the several-cell
/// runs with the start switch off and on, at the test's 6 bands and at 12
/// bands (reference for missed states). Prints the outcome, energy, maps and
/// the lowest Gamma eigenvalues of every arm.
#[test]
#[ignore = "diagnostic: START-COMPLETENESS-227 trace, run in release with --ignored --nocapture"]
fn start_random_trace_several_cells() {
    use dft_numerics::switches::RunConfig;
    let pp = dataset(Kind::Paw, "SLA PZ");
    for (name, cell, atoms) in cells() {
        for (kname, points) in [("gamma", gamma()), ("k", klist())] {
            for bands in [6usize, 12] {
                for switch in ["off", "on"] {
                    let _g = RunConfig::from_pairs(&[("refscf_start_random", switch)])
                        .unwrap()
                        .enter();
                    let o = if name == "slab" {
                        ScfOptions {
                            cutoff_hartree: 2.0,
                            density_cutoff_hartree: Some(16.0),
                            max_iterations: 300,
                            ..options(bands)
                        }
                    } else {
                        options(bands)
                    };
                    match run_k(
                        &cell,
                        &atoms,
                        &pp,
                        &o,
                        &points,
                        Profile::default(),
                        &serial(),
                    ) {
                        Ok(run) => {
                            let r = &run.outcome.result;
                            let g = r
                                .k_points
                                .iter()
                                .find(|k| k.point.fractional == [0.; 3])
                                .map(|k| {
                                    k.solution
                                        .eigenvalues
                                        .iter()
                                        .take(6)
                                        .map(|e| format!("{e:.6}"))
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                })
                                .unwrap_or_default();
                            println!(
                                "[trace paw] {name} {kname} bands {bands} switch {switch}: converged {}, E {:.12} Ha, maps {}, exit {}; Gamma eps {g}",
                                run.outcome.converged,
                                r.total_hartree(),
                                run.records.len(),
                                run.exit_reason
                            );
                        }
                        Err(e) => println!(
                            "[trace paw] {name} {kname} bands {bands} switch {switch}: ERROR {e}"
                        ),
                    }
                }
            }
        }
    }
}
