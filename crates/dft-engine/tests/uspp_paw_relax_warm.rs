//! USPP-RELAX-WARM gates (ticket `tickets/USPP-PAW-RELAX-WARM.md`): the
//! opt-in ionic warm start of ultrasoft and PAW runs
//! (`refscf::uspp::warm_start`), on synthetic datasets (SYNTHETIC "Xx",
//! generated at run time; the generators are copies of those of
//! `uspp_paw_derivatives.rs`) and on real GBRV / PSlibrary datasets read from
//! `S4B_PSEUDO_GBRV` / `S4B_PSEUDO_PSL` (never part of the repository).
//!
//! Gates (fixed before measuring, never relaxed):
//! - cold vs warm along the SAME geometry path (fixed cell: displaced atoms;
//!   variable cell: frozen-Miller strained cells with displaced atoms), per
//!   geometry `|dE| <= 1e-10 Ha`, `max |dF| <= 1e-6 Ha/Bohr` and, for the
//!   variable cell, `max |d sigma| <= 1e-8 Ha/Bohr^3`; both arms converge
//!   and pass the fixed-point verification;
//! - bad seeds (non-finite, zero/S-dependent, wrong band count, other cell,
//!   other density grid) are refused by name (`uspp::is_warm_start_error`);
//!   a perturbed seed converges to the cold answer within the gates;
//! - forces of a warm-started converged state against central differences
//!   of warm-started energies: `1e-6 Ha/Bohr` (synthetic) and `1e-4
//!   Ha/Bohr` (real datasets), the USPP-S4 FD classes (ADR 0067, S4a).
//!
//! SCF iteration counts of both arms are printed as an observation only.
//! Every case runs full SCFs (minutes in debug) and is `#[ignore]`d (ADR
//! 0004); release command:
//! `cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture`
//! (real datasets: add `S4B_PSEUDO_GBRV=<dir> S4B_PSEUDO_PSL=<dir>` and
//! optionally `WARM_CASES=uspp-si,paw-mgo`, `WARM_THREADS=4`,
//! `WARM_PATHS=ions,cell,fd`, `WARM_HISTORY=1` to print the per-iteration
//! density residuals of both arms, and `WARM_REAL_THRESHOLD_HA` for a
//! threshold scan of both arms).
use dft_engine::{
    Functional, GammaReal, ScfError, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    refscf::{
        delivered::{
            self, IonicSeed,
            seed_test_controls::{Corruption, corrupt},
        },
        k_driver,
        metric::Serial,
        profile::Profile,
        uspp,
    },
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

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const GATE_ENERGY_HA: f64 = 1e-10;
const GATE_FORCE_HA_BOHR: f64 = 1e-6;
const GATE_STRESS_HA_BOHR3: f64 = 1e-8;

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
fn options(bands: usize, functional: Functional, threshold_ha: f64) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 1.5,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        max_iterations: 200,
        functional,
        gamma_real: GammaReal::Off,
        standard: Some(StandardProfile { threshold_ha }),
        verification: Verification::FixedPoint,
        ..Default::default()
    }
}

/// A displaced copy: atom `moved` shifted by the Cartesian `d` (Bohr).
fn displaced(cell: &Cell, atoms: &[Atom], moved: usize, d: [f64; 3]) -> Vec<Atom> {
    let mut out = atoms.to_vec();
    let shift = cell.cartesian_bohr_to_fractional(d);
    for (v, dx) in out[moved].fractional_position.iter_mut().zip(shift) {
        *v += dx;
    }
    out
}

/// Symmetric strain `A -> (I + e) A` with `e_ab = e_ba = h` (frozen Miller).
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
fn frozen(reference: &Cell, options: &ScfOptions, points: &[KPoint]) -> ScfOptions {
    use dft_basis::{FftGridSpec, PlaneWaveBasis};
    use dft_units::Hartree;
    let mut o = options.clone();
    let dense = PlaneWaveBasis::new(reference, Hartree(o.density_cutoff_hartree.unwrap())).unwrap();
    let smooth = PlaneWaveBasis::new(reference, Hartree(4. * o.cutoff_hartree)).unwrap();
    let (mut dims, mut sdims) = ([0; 3], [0; 3]);
    for k in std::iter::once([0.; 3]).chain(points.iter().map(|p| p.fractional)) {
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

struct Model<'a> {
    potentials: Vec<SpeciesPotential<'a>>,
    points: Vec<KPoint>,
    profile: Profile,
}

/// One converged, verified state with its derivatives and exported seed.
struct Solved {
    energy: f64,
    forces: Vec<[f64; 3]>,
    stress: Option<[[f64; 3]; 3]>,
    iterations: usize,
    /// Density residual per SCF iteration (printed with `WARM_HISTORY=1`).
    residuals: Vec<f64>,
    seed: IonicSeed,
}

fn solve(
    model: &Model<'_>,
    cell: &Cell,
    atoms: &[Atom],
    options: &ScfOptions,
    seed: Option<IonicSeed>,
    stress: bool,
) -> Result<Solved, ScfError> {
    let input = || StartInput {
        cell,
        atoms,
        potentials: &model.potentials,
        options,
    };
    let run = match seed {
        None => k_driver::run_with(input(), model.profile, &model.points, &Serial)?,
        Some(IonicSeed::K(seed)) => {
            k_driver::run_seeded_with(input(), model.profile, &model.points, &Serial, seed)?
        }
        Some(IonicSeed::Gamma(_)) => panic!("augmented runs use the complex k path"),
    };
    assert!(run.outcome.converged, "{}", run.exit_reason);
    let mut outcome = run.outcome;
    assert!(
        outcome
            .result
            .verification
            .as_ref()
            .is_some_and(|v| v.passed()),
        "verification"
    );
    let iterations = outcome.result.history.len();
    let residuals = outcome
        .result
        .history
        .iter()
        .map(|r| r.density_residual)
        .collect();
    let energy = outcome.result.total_hartree();
    let (forces, stress) = {
        let view = delivered::force_state(input(), &mut outcome)?;
        let forces = dft_engine::forces(&view)?.values;
        let stress = if stress {
            Some(dft_engine::stress::frozen_stress(&view)?.values)
        } else {
            None
        };
        (forces, stress)
    };
    let density: Vec<f64> = outcome.result.density.iter().copied().collect();
    let seed = delivered::ionic_seed(input(), &outcome.result, &density, &Serial)?;
    Ok(Solved {
        energy,
        forces,
        stress,
        iterations,
        residuals,
        seed,
    })
}

/// One geometry of a path: cell, atoms and the options (frozen for cells).
struct Geometry {
    cell: Cell,
    atoms: Vec<Atom>,
    options: ScfOptions,
}

#[derive(Default, Debug)]
struct Worst {
    energy: f64,
    force: f64,
    stress: f64,
}

fn differences(label: &str, i: usize, cold: &Solved, warm: &Solved, worst: &mut Worst) {
    let de = (cold.energy - warm.energy).abs();
    let df = cold
        .forces
        .iter()
        .zip(&warm.forces)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0., f64::max);
    let ds = match (&cold.stress, &warm.stress) {
        (Some(a), Some(b)) => a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max),
        _ => 0.,
    };
    println!(
        "WARM {label} geometry {i}: E_cold {:.12} Ha |dE| {de:.2e} Ha, max|dF| {df:.2e} Ha/Bohr, max|dsigma| {ds:.2e} Ha/Bohr^3; SCF iterations cold {} warm {}",
        cold.energy, cold.iterations, warm.iterations
    );
    if std::env::var_os("WARM_HISTORY").is_some() {
        let show = |r: &[f64]| {
            r.iter()
                .map(|v| format!("{v:.1e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!(
            "WARM {label} geometry {i} residuals cold: {}",
            show(&cold.residuals)
        );
        println!(
            "WARM {label} geometry {i} residuals warm: {}",
            show(&warm.residuals)
        );
    }
    worst.energy = worst.energy.max(de);
    worst.force = worst.force.max(df);
    worst.stress = worst.stress.max(ds);
}

/// Cold SCF at every geometry against the warm chain (geometry 0 cold, each
/// next one seeded by the previous warm state; cells mapped by `in_cell`).
fn path_case(label: &str, model: &Model<'_>, path: &[Geometry], stress: bool) -> Worst {
    let cold: Vec<Solved> = path
        .iter()
        .map(|g| solve(model, &g.cell, &g.atoms, &g.options, None, stress).unwrap())
        .collect();
    let mut worst = Worst::default();
    let mut previous = solve(
        model,
        &path[0].cell,
        &path[0].atoms,
        &path[0].options,
        None,
        stress,
    )
    .unwrap();
    for (i, g) in path.iter().enumerate().skip(1) {
        let seed = previous
            .seed
            .in_cell_if_changed(&path[i - 1].cell, &g.cell, &g.options);
        let warm = solve(model, &g.cell, &g.atoms, &g.options, Some(seed), stress)
            .unwrap_or_else(|e| panic!("{label} geometry {i}: warm start refused: {e}"));
        differences(label, i, &cold[i], &warm, &mut worst);
        previous = warm;
    }
    println!(
        "WARM {label}: worst |dE| {:.2e} Ha, max|dF| {:.2e} Ha/Bohr, max|dsigma| {:.2e} Ha/Bohr^3 over {} warm geometries",
        worst.energy,
        worst.force,
        worst.stress,
        path.len() - 1
    );
    assert!(worst.energy <= GATE_ENERGY_HA, "{label}: {worst:?}");
    assert!(worst.force <= GATE_FORCE_HA_BOHR, "{label}: {worst:?}");
    assert!(worst.stress <= GATE_STRESS_HA_BOHR3, "{label}: {worst:?}");
    worst
}

trait InCell {
    fn in_cell_if_changed(&self, source: &Cell, target: &Cell, options: &ScfOptions) -> IonicSeed;
}
impl InCell for IonicSeed {
    fn in_cell_if_changed(&self, source: &Cell, target: &Cell, options: &ScfOptions) -> IonicSeed {
        if source.lattice_columns_bohr() == target.lattice_columns_bohr() {
            self.clone()
        } else {
            self.clone().in_cell(source, target, options).unwrap()
        }
    }
}

/// Forces of a warm-started state (seeded from `seed_geometry`) against
/// central differences of warm-started energies (each seeded from it).
fn fd_case(
    label: &str,
    model: &Model<'_>,
    seed_geometry: &Geometry,
    center: &Geometry,
    moved: usize,
    h: f64,
    gate: f64,
) -> f64 {
    let source = solve(
        model,
        &seed_geometry.cell,
        &seed_geometry.atoms,
        &seed_geometry.options,
        None,
        false,
    )
    .unwrap();
    let base = solve(
        model,
        &center.cell,
        &center.atoms,
        &center.options,
        Some(source.seed.clone()),
        false,
    )
    .unwrap();
    let mut worst = 0_f64;
    for axis in 0..3 {
        let energy = |s: f64| {
            let mut d = [0.; 3];
            d[axis] = s;
            let atoms = displaced(&center.cell, &center.atoms, moved, d);
            solve(
                model,
                &center.cell,
                &atoms,
                &center.options,
                Some(base.seed.clone()),
                false,
            )
            .unwrap()
            .energy
        };
        let fd = -(energy(h) - energy(-h)) / (2. * h);
        let analytic = base.forces[moved][axis];
        let err = (analytic - fd).abs();
        worst = worst.max(err);
        println!(
            "WARM FD {label} atom {moved} axis {axis}: analytic {analytic:+.10e} fd {fd:+.10e} |diff| {err:.2e} Ha/Bohr"
        );
    }
    println!("WARM FD {label}: max |F - F_fd| {worst:.2e} Ha/Bohr (gate {gate:e})");
    assert!(worst <= gate, "{label}: {worst:e}");
    worst
}

fn synthetic_model(pp: &Pseudopotential) -> Model<'_> {
    Model {
        potentials: vec![SpeciesPotential {
            label: "Xx",
            potential: pp,
        }],
        points: klist(),
        profile: Profile::from_standard_ha(5e-13).unwrap(),
    }
}

/// Fixed cell: base geometry and two displaced geometries.
fn synthetic_ions_path(options: &ScfOptions) -> Vec<Geometry> {
    let (cell, atoms) = skewed();
    [[0.; 3], [0.04, -0.03, 0.02], [0.09, -0.05, 0.06]]
        .into_iter()
        .map(|d| Geometry {
            cell: cell.clone(),
            atoms: displaced(&cell, &atoms, 1, d),
            options: options.clone(),
        })
        .collect()
}

/// Variable cell: frozen-Miller strained cells with displaced atoms.
fn synthetic_cell_path(options: &ScfOptions) -> Vec<Geometry> {
    let (cell, atoms) = skewed();
    let frozen_options = frozen(&cell, options, &klist());
    let c1 = strain_cell(&strain_cell(&cell, 0, 0, 0.01), 0, 1, 0.005);
    let c2 = strain_cell(&strain_cell(&c1, 2, 2, -0.012), 1, 2, 0.004);
    vec![
        Geometry {
            cell: cell.clone(),
            atoms: atoms.clone(),
            options: frozen_options.clone(),
        },
        Geometry {
            cell: c1,
            atoms: displaced(&cell, &atoms, 1, [0.03, 0.02, -0.02]),
            options: frozen_options.clone(),
        },
        Geometry {
            cell: c2,
            atoms: displaced(&cell, &atoms, 0, [-0.02, 0.04, 0.01]),
            options: frozen_options,
        },
    ]
}

// ---------------------------------------------------------------------------
// Synthetic gates
// ---------------------------------------------------------------------------

#[test]
#[ignore = "full SCFs (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture"]
fn synthetic_uspp_fixed_cell_cold_equals_warm() {
    let pp = uspp(4., 1.0, "SLA PZ");
    let model = synthetic_model(&pp);
    let o = options(6, Functional::LdaPz, 2.5e-13);
    path_case(
        "synthetic USPP ions",
        &model,
        &synthetic_ions_path(&o),
        false,
    );
}

#[test]
#[ignore = "full SCFs (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture"]
fn synthetic_paw_fixed_cell_cold_equals_warm() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    let model = synthetic_model(&pp);
    let o = options(6, Functional::LdaPz, 2.5e-13);
    path_case(
        "synthetic PAW ions",
        &model,
        &synthetic_ions_path(&o),
        false,
    );
}

#[test]
#[ignore = "full SCFs (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture"]
fn synthetic_uspp_variable_cell_cold_equals_warm() {
    let pp = uspp(4., 1.0, "SLA PW PBX PBC");
    let model = synthetic_model(&pp);
    let o = options(6, Functional::Pbe, 2.5e-13);
    path_case(
        "synthetic USPP cell",
        &model,
        &synthetic_cell_path(&o),
        true,
    );
}

#[test]
#[ignore = "full SCFs (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture"]
fn synthetic_paw_variable_cell_cold_equals_warm() {
    let pp = dataset(Kind::Paw, "SLA PZ");
    let model = synthetic_model(&pp);
    let o = options(6, Functional::LdaPz, 2.5e-13);
    path_case("synthetic PAW cell", &model, &synthetic_cell_path(&o), true);
}

#[test]
#[ignore = "full SCFs (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture"]
fn synthetic_warm_forces_match_finite_differences() {
    for (label, pp) in [
        ("synthetic USPP", uspp(4., 1.0, "SLA PZ")),
        ("synthetic PAW", dataset(Kind::Paw, "SLA PZ")),
    ] {
        let model = synthetic_model(&pp);
        let path = synthetic_ions_path(&options(6, Functional::LdaPz, 2.5e-13));
        fd_case(label, &model, &path[0], &path[1], 1, 1e-3, 1e-6);
    }
}

fn refused(label: &str, result: Result<Solved, ScfError>, contains: &str) {
    match result {
        Ok(_) => panic!("{label}: a bad seed was accepted"),
        Err(e) => {
            println!("WARM bad seed {label}: refused by name: {e}");
            assert!(
                uspp::is_warm_start_error(&e),
                "{label}: unnamed refusal {e}"
            );
            assert!(e.to_string().contains(contains), "{label}: {e}");
        }
    }
}

#[test]
#[ignore = "full SCFs (minutes in debug); release: cargo test --release -p dft-engine --test uspp_paw_relax_warm -- --ignored --nocapture"]
fn synthetic_bad_seeds_are_refused_by_name_or_converge() {
    for (label, pp) in [
        ("USPP", uspp(4., 1.0, "SLA PZ")),
        ("PAW", dataset(Kind::Paw, "SLA PZ")),
    ] {
        let model = synthetic_model(&pp);
        let o = options(6, Functional::LdaPz, 2.5e-13);
        let path = synthetic_ions_path(&o);
        let (g0, g1) = (&path[0], &path[1]);
        let source = solve(&model, &g0.cell, &g0.atoms, &o, None, false).unwrap();
        let cold = solve(&model, &g1.cell, &g1.atoms, &o, None, false).unwrap();
        let run = |seed: IonicSeed, options: &ScfOptions, cell: &Cell| {
            solve(&model, cell, &g1.atoms, options, Some(seed), false)
        };
        for (name, corruption, contains) in [
            ("non-finite", Corruption::NonFinite, "non-finite"),
            ("zero", Corruption::Zero, "S-orthonormalization failed"),
        ] {
            let mut seed = source.seed.clone();
            corrupt(&mut seed, corruption);
            refused(
                &format!("{label} {name}"),
                run(seed, &o, &g1.cell),
                contains,
            );
        }
        // More bands than the seed carries.
        refused(
            &format!("{label} band count"),
            run(
                source.seed.clone(),
                &options(8, Functional::LdaPz, 2.5e-13),
                &g1.cell,
            ),
            "band count",
        );
        // A different (strained) cell without the frozen-Miller mapping.
        let strained = strain_cell(&g1.cell, 0, 0, 0.01);
        let frozen_options = frozen(&g1.cell, &o, &klist());
        refused(
            &format!("{label} other cell"),
            run(source.seed.clone(), &frozen_options, &strained),
            "incompatible seed",
        );
        // A changed dense grid (dual-grid change).
        let mut denser = o.clone();
        denser.density_cutoff_hartree = Some(16.0);
        refused(
            &format!("{label} dual-grid change"),
            run(source.seed.clone(), &denser, &g1.cell),
            "incompatible seed",
        );
        // A perturbed seed is a valid (worse) start: same answer.
        let mut seed = source.seed.clone();
        corrupt(&mut seed, Corruption::Noise(0.2));
        let warm = run(seed, &o, &g1.cell).unwrap();
        let mut worst = Worst::default();
        differences(
            &format!("{label} perturbed seed"),
            1,
            &cold,
            &warm,
            &mut worst,
        );
        assert!(worst.energy <= GATE_ENERGY_HA, "{label}: {worst:?}");
        assert!(worst.force <= GATE_FORCE_HA_BOHR, "{label}: {worst:?}");
    }
}

// ---------------------------------------------------------------------------
// Real datasets (GBRV USPP, PSlibrary 1.0.0 PAW; PBE)
// ---------------------------------------------------------------------------

fn real_file(element: &str, paw: bool) -> String {
    if paw {
        let s = match element {
            "Si" | "O" => "n",
            "Mg" => "spnl",
            _ => panic!("{element}"),
        };
        format!("{element}.pbe-{s}-kjpaw_psl.1.0.0.UPF")
    } else {
        match element {
            "Si" => "si_pbe_v1.uspp.F.UPF",
            "Mg" => "mg_pbe_v1.4.uspp.F.UPF",
            "O" => "o_pbe_v1.2.uspp.F.UPF",
            _ => panic!("{element}"),
        }
        .into()
    }
}

/// SCF stop threshold of both arms on the real datasets (Ha). Forces and
/// stress are first order in the SCF residual (the energy second order), so
/// the cold-vs-warm force/stress differences shrink with the threshold of
/// BOTH arms: the uspp-mgo variable-cell scan (evidence README
/// `tests/reference/uspp-paw/relax-warm-2026-12-13/`) gave max |dF| 1.02e-6,
/// 5.3e-8, 1.3e-9 Ha/Bohr and max |d sigma| 1.68e-8, 2.0e-9, 3.3e-10
/// Ha/Bohr^3 at 5e-13, 5e-15, 5e-17 Ha. The harness uses 5e-15 for every
/// case; the gates are unchanged.
const REAL_THRESHOLD_HA: f64 = 5e-15;

/// (case, system, PAW, ecutwfc Ry, ecutrho factor): the S4a cutoffs.
const REAL_CASES: [(&str, &str, bool, f64, f64); 4] = [
    ("uspp-si", "si", false, 40., 8.),
    ("paw-si", "si", true, 45., 8.),
    ("uspp-mgo", "mgo", false, 40., 10.),
    ("paw-mgo", "mgo", true, 60., 10.),
];

/// Lattice columns (Bohr) and (species, fractional position) atoms.
type RealSystem = ([[f64; 3]; 3], Vec<(&'static str, [f64; 3])>);

fn real_system(name: &str) -> RealSystem {
    let ang = 1. / 0.529177210903;
    let fcc = |a: f64| {
        [
            [0., a / 2., a / 2.],
            [a / 2., 0., a / 2.],
            [a / 2., a / 2., 0.],
        ]
    };
    match name {
        // The distorted S4a geometries.
        "si" => (
            fcc(10.2612128567),
            vec![("Si", [0., 0., 0.]), ("Si", [0.26, 0.245, 0.255])],
        ),
        "mgo" => (
            fcc(4.212 * ang),
            vec![("Mg", [0., 0., 0.]), ("O", [0.51, 0.495, 0.505])],
        ),
        _ => panic!("{name}"),
    }
}

#[test]
#[ignore = "real GBRV/PSL datasets from S4B_PSEUDO_GBRV / S4B_PSEUDO_PSL; release: see the module comment"]
fn real_dataset_cold_equals_warm_and_finite_differences() {
    let (Ok(gbrv), Ok(psl)) = (
        std::env::var("S4B_PSEUDO_GBRV"),
        std::env::var("S4B_PSEUDO_PSL"),
    ) else {
        println!("S4B_PSEUDO_GBRV / S4B_PSEUDO_PSL unset: skipped");
        return;
    };
    let selected: Option<Vec<String>> = std::env::var("WARM_CASES")
        .ok()
        .map(|s| s.split(',').map(str::to_owned).collect());
    let threads: usize = std::env::var("WARM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    // SCF stop threshold of BOTH arms (total residual Hartree energy, Ha).
    // `WARM_REAL_THRESHOLD_HA` overrides it for a threshold scan only; the
    // gates do not depend on it. `WARM_PATHS=ions,cell,fd` selects parts.
    let threshold_ha: f64 = std::env::var("WARM_REAL_THRESHOLD_HA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(REAL_THRESHOLD_HA);
    let paths: Vec<String> = std::env::var("WARM_PATHS")
        .map(|s| s.split(',').map(str::to_owned).collect())
        .unwrap_or_else(|_| vec!["ions".into(), "cell".into(), "fd".into()]);
    let part = |p: &str| paths.iter().any(|q| q == p);
    println!("WARM real: SCF threshold {threshold_ha:e} Ha (both arms), parts {paths:?}");
    for (case, system, paw, ecutwfc_ry, factor) in REAL_CASES {
        if selected
            .as_ref()
            .is_some_and(|s| !s.iter().any(|c| c == case))
        {
            continue;
        }
        let clock = std::time::Instant::now();
        let (rows, sites) = real_system(system);
        let cell = Cell::from_user_rows_bohr(rows).unwrap();
        let atoms: Vec<Atom> = sites.iter().map(|(e, f)| Atom::new(*e, *f)).collect();
        let mut elements: Vec<&str> = sites.iter().map(|a| a.0).collect();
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
        let electrons: f64 = sites
            .iter()
            .map(|(e, _)| datasets.iter().find(|d| d.0 == *e).unwrap().1.z_valence())
            .sum();
        let mut points = Vec::new();
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    points.push(KPoint {
                        fractional: [i as f64 / 2., j as f64 / 2., k as f64 / 2.],
                        weight: 1. / 8.,
                    });
                }
            }
        }
        let model = Model {
            potentials: datasets
                .iter()
                .map(|(label, potential)| SpeciesPotential { label, potential })
                .collect(),
            points: points.clone(),
            profile: Profile::from_standard_ha(threshold_ha).unwrap(),
        };
        let half = (electrons / 2.).ceil() as usize;
        let options = ScfOptions {
            cutoff_hartree: ecutwfc_ry / 2.,
            density_cutoff_hartree: Some(ecutwfc_ry * factor / 2.),
            bands: Some(half + 4),
            max_iterations: 400,
            functional: Functional::Pbe,
            gamma_real: GammaReal::Off,
            standard: Some(StandardProfile {
                threshold_ha: threshold_ha / 2.,
            }),
            verification: Verification::FixedPoint,
            threads,
            ..Default::default()
        };
        // Fixed cell: the distorted geometry and two further displacements.
        let ions: Vec<Geometry> = [[0.; 3], [0.03, -0.02, 0.015], [0.07, -0.03, 0.04]]
            .into_iter()
            .map(|d| Geometry {
                cell: cell.clone(),
                atoms: displaced(&cell, &atoms, 1, d),
                options: options.clone(),
            })
            .collect();
        if part("ions") {
            path_case(&format!("{case} ions"), &model, &ions, false);
        }
        // Variable cell: strained frozen-Miller cells with displaced atoms.
        let frozen_options = frozen(&cell, &options, &points);
        let c1 = strain_cell(&strain_cell(&cell, 0, 0, 0.008), 0, 1, 0.004);
        let c2 = strain_cell(&strain_cell(&c1, 2, 2, -0.01), 1, 2, 0.003);
        let cells = vec![
            Geometry {
                cell: cell.clone(),
                atoms: atoms.clone(),
                options: frozen_options.clone(),
            },
            Geometry {
                cell: c1,
                atoms: displaced(&cell, &atoms, 1, [0.02, 0.015, -0.01]),
                options: frozen_options.clone(),
            },
            Geometry {
                cell: c2,
                atoms: displaced(&cell, &atoms, 1, [0.04, -0.01, 0.02]),
                options: frozen_options,
            },
        ];
        if part("cell") {
            path_case(&format!("{case} cell"), &model, &cells, true);
        }
        // FD class of the real datasets (ADR 0067 S4a): 1e-4 Ha/Bohr.
        if part("fd") {
            fd_case(case, &model, &ions[0], &ions[1], 1, 1e-3, 1e-4);
        }
        println!("WARM {case}: wall {:.0} s", clock.elapsed().as_secs_f64());
    }
}
