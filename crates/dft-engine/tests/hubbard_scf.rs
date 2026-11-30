//! DFTU-1 SCF gates (design 11.1 items 1, 7, 9-15; ADR 0066) on synthetic
//! in-memory datasets (Gaussian ions with normalized s/p/d atomic orbitals;
//! never a real element, never QE evidence). Caps fixed in the design.
//!
//! Fast gate: `cargo test -p dft-engine --test hubbard_scf -- --nocapture`
//! Slow items (ignored in the debug gate):
//! `cargo test --release -p dft-engine --test hubbard_scf -- --include-ignored --nocapture`
use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    collinear::SpinSector,
    refscf::{
        electronic::{self, Policy, Run},
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        profile::Profile,
        symmetry::Prepared,
    },
    refstart::StartInput,
};
use dft_geometry::{
    Atom, Cell,
    kpoints::{KPoint, monkhorst_pack},
};
use dft_mpi::Collective;
use dft_physics::hubbard::{Occupations, ProjectorKind};
use dft_physics::occupations::Constraint;
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
/// Synthetic NC dataset: Gaussian ion of charge `z` and width `rc`, KB
/// projectors `r^(l+1) exp(-r^2 / w^2)` with diagonal `D` (Ry) from `betas`
/// `(l, w, D)`, a Gaussian atomic charge, and normalized atomic orbitals
/// `N r^(l+1) exp(-a r^2)` with labels and occupations `chis`.
fn dataset(
    element: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> Pseudopotential {
    let points = 401;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|r| {
            if *r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * libm_erf(r / rc) / r
            }
        })
        .collect();
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.; betas.len() * betas.len()];
    for (i, (l, w, d)) in betas.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(*l as i32 + 1) * (-r * r / (w * w)).exp())
            .collect();
        beta.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{n}>",
            array(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = *d;
    }
    let dij = array(&dij);
    let np = betas.len();
    let text = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                array(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC, no real data.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{nw}" number_of_proj="{np}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{dij}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            array(&r),
            array(&rab),
            array(&local),
            array(&rho),
            nw = chis.len()
        )
    };
    let raw: Vec<Vec<f64>> = chis
        .iter()
        .map(|(_, l, _, a)| {
            r.iter()
                .map(|r| r.powi(*l as i32 + 1) * (-a * r * r).exp())
                .collect()
        })
        .collect();
    let pp = parse_upf(&text(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&text(&normalized)).unwrap()
}
fn libm_erf(x: f64) -> f64 {
    dft_physics::data::erf(x)
}
/// MnO-like metal: z = 5, an attractive d projector puts a narrow half-filled
/// d shell below the other states; a repulsive s projector lifts 4s.
fn metal() -> Pseudopotential {
    dataset(
        "Xx",
        5.,
        0.9,
        &[(0, 1.0, 2.0), (2, 1.3, METAL_D_RY)],
        &[("4S", 0, 0., 0.5), ("3D", 2, 5., 1.1)],
    )
}
const METAL_D_RY: f64 = -8.;
const ANION_S_RY: f64 = -14.;
fn anion() -> Pseudopotential {
    dataset(
        "Yy",
        2.,
        0.8,
        &[(0, 1.0, ANION_S_RY)],
        &[("2S", 0, 2., 0.9), ("2P", 1, 0., 0.8)],
    )
}

/// NiO-like AFM-II analogue: two metal labels (M1, M2) on a skewed cell with
/// two anions; 14 valence electrons (7 per spin: two anion s, five d).
fn afm_geometry() -> (Cell, Vec<Atom>) {
    let cell = Cell::from_user_rows_bohr([[7.6, 0., 0.], [0.3, 7.4, 0.], [0.2, 0.1, 7.9]]).unwrap();
    let atoms = vec![
        Atom::new("M1", [0.0, 0.0, 0.0]),
        Atom::new("M2", [0.5, 0.5, 0.5]),
        Atom::new("O", [0.25, 0.25, 0.27]),
        Atom::new("O", [0.75, 0.73, 0.75]),
    ];
    (cell, atoms)
}
fn model(u_ha: f64, projector: ProjectorKind, mixing: HubbardMixing) -> HubbardModel {
    HubbardModel {
        projector,
        mixing,
        shells: ["M1", "M2"]
            .iter()
            .map(|s| HubbardShell {
                species: s.to_string(),
                channel: 1,
                u_ha,
                j_ha: 0.,
            })
            .collect(),
    }
}

/// Exercise the public engine facade with a neutral, nonmagnetic FD policy.
/// Each model alone converges; their composition rejects before either solver.
#[test]
fn neutral_fd_model_composition_engine_api() {
    use dft_engine::refscf::api::{Request, solve};
    let cell = Cell::from_user_rows_bohr([[7.6, 0., 0.], [0., 7.6, 0.], [0., 0., 7.6]]).unwrap();
    let atoms = [Atom::new("O", [0.13, 0.21, 0.32])];
    let pp = dataset("H", 2., 1.5, &[(0, 1., 0.1)], &[("1S", 0, 2., 0.5)]);
    let potentials = [SpeciesPotential {
        label: "O",
        potential: &pp,
    }];
    for (h, m) in [(true, true), (true, false), (false, true)] {
        let opts = ScfOptions {
            cutoff_hartree: 5.,
            functional: Functional::LdaPw,
            bands: Some(8),
            max_iterations: 120,
            verification: Verification::FixedPoint,
            gamma_real: GammaReal::Off,
            standard: Some(StandardProfile { threshold_ha: 5e-9 }),
            hubbard: h.then(|| {
                Box::new(HubbardModel {
                    shells: vec![HubbardShell {
                        species: "O".into(),
                        channel: 0,
                        u_ha: 0.05,
                        j_ha: 0.,
                    }],
                    ..HubbardModel::default()
                })
            }),
            mixed_basis: m.then(|| Box::new(dft_engine::MixedBasisConfig::new(6.))),
            ..ScfOptions::default()
        };
        let input = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &opts,
        };
        let mut request = Request::new(Profile::default(), gamma());
        request.policy = Some(Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 8,
        });
        let result = solve(input, request);
        if h && m {
            let error = result.err().expect("combined models must not run");
            assert!(
                error
                    .to_string()
                    .contains("mixed_basis cannot be combined with hubbard"),
                "{error}"
            );
        } else {
            let run = result
                .expect("single-model neutral FD run must succeed")
                .run
                .into_electronic()
                .expect("FD delivery");
            assert!(run.converged, "hubbard={h}, mixed_basis={m}");
            assert_eq!(run.channel_electrons.len(), 1);
            assert!((run.channel_electrons[0] - 2.).abs() < 1e-10);
            assert_eq!(run.moment_mu_b, 0.);
            assert_eq!(run.hubbard.is_some(), h);
            assert_eq!(run.mixed_basis.is_some(), m);
        }
    }
}
fn options(hubbard: Option<HubbardModel>, magnetization: bool) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 5.,
        functional: Functional::LdaPw,
        bands: Some(12),
        max_iterations: 80,
        verification: Verification::Off,
        gamma_real: GammaReal::Off,
        standard: Some(StandardProfile {
            threshold_ha: 1e-10,
        }),
        hubbard: hubbard.map(Box::new),
        starting_magnetization: magnetization.then(|| {
            Box::new(vec![
                ("M1".to_string(), 0.5),
                ("M2".to_string(), -0.5),
                ("O".to_string(), 0.),
            ])
        }),
        ..ScfOptions::strict_reference()
    }
}
fn afm_policy() -> Policy {
    Policy::FixedSpin(SpinSector {
        n_up: 7,
        n_down: 7,
        axis_cartesian: [0., 0., 1.],
        initial_moment_seed: None,
    })
}
fn strict() -> Profile {
    Profile {
        threshold_ry: THRESHOLD_RY.with(|t| t.get()),
        ..Profile::default()
    }
}
thread_local! {
    /// SCF stop threshold of this test thread (Ry). The default 2e-12 is the
    /// strict class; occupation-matrix comparisons tighten it because `n`,
    /// unlike the energy, is first order in the SCF residual.
    static THRESHOLD_RY: std::cell::Cell<f64> = const { std::cell::Cell::new(2e-12) };
}
fn tighten(threshold_ry: f64) {
    THRESHOLD_RY.with(|t| t.set(threshold_ry));
}
fn run_afm<K: Collective>(comm: &K, options: &ScfOptions, points: &[KPoint]) -> Run {
    run_policy(comm, options, points, afm_policy(), afm_geometry())
}
fn run_policy<K: Collective>(
    comm: &K,
    options: &ScfOptions,
    points: &[KPoint],
    policy: Policy,
    geometry: (Cell, Vec<Atom>),
) -> Run {
    let (cell, atoms) = geometry;
    let (m, o) = (metal(), anion());
    let potentials = [
        SpeciesPotential {
            label: "M1",
            potential: &m,
        },
        SpeciesPotential {
            label: "M2",
            potential: &m,
        },
        SpeciesPotential {
            label: "O",
            potential: &o,
        },
    ];
    let input = StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options,
    };
    electronic::run_with(input, strict(), points, policy, comm).unwrap()
}
fn gamma() -> Vec<KPoint> {
    vec![KPoint {
        fractional: [0.; 3],
        weight: 1.,
    }]
}
fn site_moments(n: &Occupations) -> Vec<f64> {
    let t = n.traces();
    let sites = n.sites();
    (0..sites).map(|i| t[i] - t[sites + i]).collect()
}

#[test]
fn afm_scf_with_u_converges_with_opposite_site_moments() {
    let r = run_afm(
        &dft_engine::refscf::metric::Serial,
        &options(
            Some(model(0.3, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
            true,
        ),
        &gamma(),
    );
    let h = r.hubbard.as_ref().unwrap();
    for (it, dn) in r.history.iter().zip(&h.history) {
        println!(
            "map {:3} dr2 {:.3e} E {:.12} |dn| {:.3e}",
            it.iteration, it.dr2_ry, it.energy_ha, dn
        );
    }
    let moments = site_moments(&h.n_out);
    println!(
        "AFM U=0.3 Ha: converged {} in {} maps, E {:.12} Ha, E_U {:.6e} Ha, moments {:?}, total {:.3e}, |dn| {:.3e}",
        r.converged,
        r.history.len(),
        r.energy.total_hartree(),
        h.ledger.energy_ha,
        moments,
        r.moment_mu_b,
        h.occupation_residual
    );
    assert!(r.converged);
    assert!(r.moment_mu_b.abs() <= 1e-10);
    assert!(moments[0] > 1e-3 && moments[1] < -1e-3, "{moments:?}");
    assert!(h.ledger.energy_ha > 0.);
    // Item 12: R_U from the stored matrices equals the ledger value.
    let sites: Vec<dft_physics::hubbard::Site> = h
        .sites
        .iter()
        .zip(&h.u_eff_ha)
        .map(|(s, &u)| dft_physics::hubbard::Site {
            atom: s.atom,
            l: s.l,
            u_eff_ha: u,
        })
        .collect();
    let r_u = dft_physics::hubbard::remainder(&h.n_in, &h.n_out, &sites).unwrap();
    assert!((r_u - h.ledger.remainder_ha).abs() <= 1e-14 * r_u.abs().max(1e-300));
    // Audit identity: direct functional vs Harris-Foulkes within the bound.
    let e = &r.energy;
    assert!((e.band_form - e.total_hartree()).abs() <= e.functional_difference_bound + 1e-12);
    // Item 7: ortho-atomic occupation eigenvalues within [-1e-12, 1 + 1e-12].
    for s in 0..2 {
        for i in 0..2 {
            let (ev, _) = h.n_out.eigen(s, i).unwrap();
            assert!(ev[0] >= -1e-12 && ev[ev.len() - 1] <= 1. + 1e-12, "{ev:?}");
        }
    }
    assert!(h.orthonormality_defect <= 1e-12);
}

const SERIAL: dft_engine::refscf::metric::Serial = dft_engine::refscf::metric::Serial;
fn hubbard_sites(r: &Run) -> Vec<dft_physics::hubbard::Site> {
    let h = r.hubbard.as_ref().unwrap();
    h.sites
        .iter()
        .zip(&h.u_eff_ha)
        .map(|(s, &u)| dft_physics::hubbard::Site {
            atom: s.atom,
            l: s.l,
            u_eff_ha: u,
        })
        .collect()
}
fn bits(r: &Run) -> Vec<u64> {
    let mut b: Vec<u64> = r
        .density
        .iter()
        .flat_map(|d| d.iter().map(|v| v.to_bits()))
        .collect();
    for block in r.blocks.iter().flatten() {
        b.extend(block.eigenvalues_ha.iter().map(|v| v.to_bits()));
    }
    b.push(r.energy.total_hartree().to_bits());
    b.push(r.energy.band_form.to_bits());
    b.push(r.energy.harris_foulkes.to_bits());
    b.push(r.history.len() as u64);
    b
}

/// Item 1 (a, b): no [hubbard] versus every U_eff = 0: bit-identical energy,
/// density, eigenvalues, audit and iteration count; n still reported.
#[test]
fn u_zero_is_bit_identical_to_no_model() {
    let base = run_afm(&SERIAL, &options(None, false), &gamma());
    let zero = run_afm(
        &SERIAL,
        &options(
            Some(model(0., ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
            false,
        ),
        &gamma(),
    );
    assert!(base.converged && zero.converged);
    assert!(base.hubbard.is_none() && zero.energy.hubbard.is_none());
    assert_eq!(bits(&base), bits(&zero));
    let h = zero.hubbard.as_ref().unwrap();
    assert!(!h.active);
    let traces = h.n_out.traces();
    println!(
        "U = 0: {} maps, bit-identical; diagnostic Tr n = {traces:?}",
        zero.history.len()
    );
    assert!(traces.iter().all(|t| *t > 0.1));
}

/// Item 13: joint and lagged mixing reach the same state.
#[test]
fn joint_and_lagged_mixing_agree() {
    tighten(1e-16);
    let joint = run_afm(
        &SERIAL,
        &options(
            Some(model(0.3, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
            true,
        ),
        &gamma(),
    );
    let mut lagged_options = options(
        Some(model(
            0.3,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Lagged,
        )),
        true,
    );
    lagged_options.max_iterations = 1000;
    let lagged = run_afm(&SERIAL, &lagged_options, &gamma());
    let de = (joint.energy.total_hartree() - lagged.energy.total_hartree()).abs();
    let dn = joint
        .hubbard
        .as_ref()
        .unwrap()
        .n_out
        .max_abs_difference(&lagged.hubbard.as_ref().unwrap().n_out)
        .unwrap();
    println!(
        "joint {} maps, lagged {} maps; |dE| {de:.3e} Ha, max|dn| {dn:.3e}",
        joint.history.len(),
        lagged.history.len()
    );
    assert!(joint.converged && lagged.converged);
    assert!(de <= 1e-9 && dn <= 1e-7);
}

/// Atomic projectors converge too; occupation eigenvalue excursions reported.
#[test]
fn atomic_projector_converges() {
    let r = run_afm(
        &SERIAL,
        &options(
            Some(model(0.3, ProjectorKind::Atomic, HubbardMixing::Joint)),
            true,
        ),
        &gamma(),
    );
    let h = r.hubbard.as_ref().unwrap();
    let mut range = (f64::INFINITY, f64::NEG_INFINITY);
    for s in 0..2 {
        for i in 0..2 {
            let (ev, _) = h.n_out.eigen(s, i).unwrap();
            range = (range.0.min(ev[0]), range.1.max(ev[ev.len() - 1]));
        }
    }
    println!(
        "atomic: {} maps, E {:.12} Ha, E_U {:.6e} Ha, n eigenvalues [{:.4}, {:.4}], raw overlap defect {:.3e}",
        r.history.len(),
        r.energy.total_hartree(),
        h.ledger.energy_ha,
        range.0,
        range.1,
        h.orthonormality_defect
    );
    assert!(r.converged);
}

/// Item 11: dE/dU_eff = sum_I,s (1/2) Tr[n (1 - n)] against central
/// differences of strict SCF energies at U +- 0.01 and +- 0.005 Ha.
#[test]
fn energy_derivative_in_u_matches_finite_differences() {
    let u0 = 0.3;
    let energy = |u: f64| {
        let r = run_afm(
            &SERIAL,
            &options(
                Some(model(u, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
                true,
            ),
            &gamma(),
        );
        assert!(r.converged, "U = {u}");
        r
    };
    let r0 = energy(u0);
    let h = r0.hubbard.as_ref().unwrap();
    // Common U on both sites: the derivative is the sum over sites.
    let analytic: f64 = dft_physics::hubbard::u_derivative(&h.n_out, &hubbard_sites(&r0))
        .unwrap()
        .iter()
        .sum();
    let mut fd = Vec::new();
    for step in [0.01, 0.005] {
        let ep = energy(u0 + step).energy.total_hartree();
        let em = energy(u0 - step).energy.total_hartree();
        fd.push((ep - em) / (2. * step));
    }
    let errors: Vec<f64> = fd.iter().map(|d| (d - analytic).abs()).collect();
    // The two central differences differ by their h^2 truncation; the
    // Richardson combination of the same four energies removes it.
    let richardson = (4. * fd[1] - fd[0]) / 3.;
    let extrapolated = (richardson - analytic).abs();
    println!(
        "dE/dU analytic {analytic:.10}; |FD - analytic| at h = 0.01, 0.005: {errors:?} (ratio {:.2}); Richardson {extrapolated:.3e}",
        errors[0] / errors[1]
    );
    assert!((errors[0] / errors[1] - 4.).abs() < 0.2, "h^2 trend");
    assert!(extrapolated <= 1e-6, "{extrapolated:e}");
}

/// Item 9: unpolarized versus collinear at zero moment (Fermi-Dirac, U on).
#[test]
fn unpolarized_equals_zero_moment_collinear() {
    let opts = options(
        Some(model(0.3, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
        false,
    );
    let theta = 0.005;
    let scalar = run_policy(
        &SERIAL,
        &opts,
        &gamma(),
        Policy::FermiDirac {
            theta_ha: theta,
            band_cap: 12,
        },
        afm_geometry(),
    );
    let spin = run_policy(
        &SERIAL,
        &opts,
        &gamma(),
        Policy::SpinFermiDirac {
            sector: SpinSector {
                n_up: 7,
                n_down: 7,
                axis_cartesian: [0., 0., 1.],
                initial_moment_seed: None,
            },
            theta_ha: theta,
            constraint: Constraint::FixedMoment(0.),
            band_cap: 12,
        },
        afm_geometry(),
    );
    let (a, b) = (
        scalar.hubbard.as_ref().unwrap(),
        spin.hubbard.as_ref().unwrap(),
    );
    let de = (scalar.thermodynamics.free_energy_ha - spin.thermodynamics.free_energy_ha).abs();
    let mut updown = 0_f64;
    for i in 0..b.n_out.sites() {
        for (x, y) in b.n_out.block(0, i).iter().zip(b.n_out.block(1, i)) {
            updown = updown.max((x - y).norm());
        }
    }
    let mut scalar_vs_up = 0_f64;
    for i in 0..a.n_out.sites() {
        for (x, y) in a.n_out.block(0, i).iter().zip(b.n_out.block(0, i)) {
            scalar_vs_up = scalar_vs_up.max((x - y).norm());
        }
    }
    println!(
        "unpolarized vs zero-moment collinear: |dF| {de:.3e} Ha, max|n_up - n_down| {updown:.3e}, max|n/2 - n_up| {scalar_vs_up:.3e}; maps {} / {}",
        scalar.history.len(),
        spin.history.len()
    );
    assert!(scalar.converged && spin.converged);
    assert!(de <= 1e-10 && updown <= 1e-12);
}

/// Item 14: threads 1 and 2 bit-identical; simulated np = 1 bit-identical to
/// the serial run; np = 2, 3: one map from the same start agrees within
/// 1e-12 in n (the accumulation itself), and the converged energy within
/// 1e-12 relative. The converged n of different rank counts differ at the
/// level of the SCF residual (n is first order in it): rounding-level
/// differences in one map change the trajectory, and n is only converged to
/// its last-map step, so that step is the bound (data in the assertion).
#[test]
fn thread_and_rank_independence() {
    tighten(1e-17);
    let opts = options(
        Some(model(0.3, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
        true,
    );
    let one_map = ScfOptions {
        max_iterations: 1,
        ..opts.clone()
    };
    let points = vec![
        KPoint {
            fractional: [0.; 3],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, -0.25, 0.25],
            weight: 0.5,
        },
    ];
    let serial = run_afm(&SERIAL, &opts, &points);
    assert!(serial.converged);
    let two = run_afm(
        &SERIAL,
        &ScfOptions {
            threads: 2,
            ..opts.clone()
        },
        &points,
    );
    assert_eq!(bits(&serial), bits(&two), "threads");
    let serial_stop = (
        serial.history.len(),
        serial.history.last().unwrap().dr2_ry,
        *serial.hubbard.as_ref().unwrap().history.last().unwrap(),
    );
    let first = run_afm(&SERIAL, &one_map, &points);
    let n0 = serial.hubbard.as_ref().unwrap().n_out.clone();
    let n1 = first.hubbard.as_ref().unwrap().n_out.clone();
    for p in [1, 2, 3] {
        let runs = dft_mpi::simulate(p, |comm| {
            tighten(1e-17);
            let r = run_afm(comm, &opts, &points);
            let m = run_afm(comm, &one_map, &points);
            let stop = (
                r.history.len(),
                r.history.last().unwrap().dr2_ry,
                *r.hubbard.as_ref().unwrap().history.last().unwrap(),
            );
            (
                bits(&r),
                r.energy.total_hartree(),
                r.hubbard.unwrap().n_out,
                m.hubbard.unwrap().n_out,
                stop,
            )
        });
        for (b, e, n, m, stop) in &runs {
            if p == 1 {
                assert_eq!(b, &bits(&serial), "np = 1");
            }
            let de = (e - serial.energy.total_hartree()).abs() / e.abs();
            let dn = n.max_abs_difference(&n0).unwrap();
            let dm = m.max_abs_difference(&n1).unwrap();
            println!(
                "np = {p}: converged |dE|/|E| {de:.3e}, max|dn| {dn:.3e}; first map max|dn| {dm:.3e}; stop: maps {} dr2 {:.3e} Ry last-map |dn| {:.3e} (serial: maps {} dr2 {:.3e} Ry last-map |dn| {:.3e})",
                stop.0, stop.1, stop.2, serial_stop.0, serial_stop.1, serial_stop.2
            );
            // Converged n: bounded by n's own remaining SCF change at the stop
            // (the last-map occupation step of either run), not by a fixed
            // number; measured 2026-11-30 (Mac): np 3 max|dn| 1.70e-10 against
            // a last-map step 2.06e-9 at dr2 6e-18 Ry (owner review of #59).
            let own = stop.2.max(serial_stop.2);
            assert!(de <= 1e-12 && dm <= 1e-12 && dn <= own, "np = {p}");
        }
        // Replicated small algebra: every rank holds the same n bits.
        for (_, _, n, m, _) in &runs[1..] {
            assert_eq!(n, &runs[0].2);
            assert_eq!(m, &runs[0].3);
        }
    }
}

/// Item 10: full mesh without symmetry versus the irreducible mesh with the
/// symmetrized occupation matrices (cubic and tetragonal CsCl-type AFM).
#[test]
fn full_mesh_equals_reduced_mesh_with_symmetrization() {
    for (name, rows) in [
        ("cubic", [[7.6, 0., 0.], [0., 7.6, 0.], [0., 0., 7.6]]),
        ("tetragonal", [[7.6, 0., 0.], [0., 7.6, 0.], [0., 0., 8.3]]),
    ] {
        let cell = Cell::from_user_rows_bohr(rows).unwrap();
        let atoms = vec![Atom::new("M1", [0.; 3]), Atom::new("M2", [0.5; 3])];
        let policy = Policy::SpinFermiDirac {
            sector: SpinSector {
                n_up: 5,
                n_down: 5,
                axis_cartesian: [0., 0., 1.],
                initial_moment_seed: None,
            },
            theta_ha: 0.005,
            constraint: Constraint::FixedMoment(0.),
            band_cap: 16,
        };
        let mut opts = options(
            Some(model(0.3, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
            true,
        );
        opts.starting_magnetization = Some(Box::new(vec![("M1".into(), 0.8), ("M2".into(), -0.8)]));
        opts.bands = Some(16);
        let full = monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
        let reference = run_policy(
            &SERIAL,
            &opts,
            &full,
            policy.clone(),
            (cell.clone(), atoms.clone()),
        );
        let m = metal();
        let o = anion();
        let potentials = [
            SpeciesPotential {
                label: "M1",
                potential: &m,
            },
            SpeciesPotential {
                label: "M2",
                potential: &m,
            },
            SpeciesPotential {
                label: "O",
                potential: &o,
            },
        ];
        let prepared = Prepared::new(&cell, &atoms, &full, 1e-8, true).unwrap();
        let input = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &opts,
        };
        let reduced =
            electronic::run_prepared_with(input, strict(), &prepared, policy, &SERIAL).unwrap();
        let (a, b) = (
            reference.hubbard.as_ref().unwrap(),
            reduced.hubbard.as_ref().unwrap(),
        );
        let de = (reference.energy.total_hartree() - reduced.energy.total_hartree()).abs();
        let dn = a.n_out.max_abs_difference(&b.n_out).unwrap();
        let moments = |n: &Occupations| site_moments(n);
        let dm = moments(&a.n_out)
            .iter()
            .zip(moments(&b.n_out))
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        println!(
            "{name}: {} k full vs {} reduced; |dE| {de:.3e} Ha, max|dn| {dn:.3e}, site moments {:?} (|d| {dm:.3e}), symmetrization defect {:.3e}",
            full.len(),
            prepared.points().len(),
            moments(&b.n_out),
            b.diagnostics.symmetrization_defect
        );
        assert!(reference.converged && reduced.converged);
        assert!(prepared.points().len() < full.len());
        assert!(de <= 1e-10 && dn <= 1e-9 && dm <= 1e-9, "{name}");
    }
}

/// Item 7 (builder): the AO columns equal the R4A trial-orbital builder bit
/// for bit for single-term orbitals.
#[test]
fn ao_columns_match_trial_orbital_builder_bitwise() {
    use dft_engine::response::subspace::{OrbitalTerm, TrialOrbital, build_trial_matrix_at_k};
    let (cell, atoms) = afm_geometry();
    let m = metal();
    let o = anion();
    let potentials = [
        SpeciesPotential {
            label: "M1",
            potential: &m,
        },
        SpeciesPotential {
            label: "M2",
            potential: &m,
        },
        SpeciesPotential {
            label: "O",
            potential: &o,
        },
    ];
    let basis =
        dft_basis::PlaneWaveBasis::at_k(&cell, dft_units::Hartree(5.), [0.25, 0.125, -0.375])
            .unwrap();
    let mut channels = Vec::new();
    let mut trial = Vec::new();
    for (a, atom) in atoms.iter().enumerate() {
        let pp = if atom.species == "O" { &o } else { &m };
        for (c, w) in pp.atomic_wavefunctions().unwrap().iter().enumerate() {
            let pos = cell.fractional_to_cartesian_bohr(atom.fractional_position);
            channels.push(dft_physics::hubbard::AoChannel {
                atom: a,
                position_cartesian_bohr: pos,
                potential: pp,
                channel: c,
                l: w.l,
            });
            for mm in -(w.l as isize)..=w.l as isize {
                trial.push(TrialOrbital {
                    index: trial.len(),
                    atom_index: a,
                    species: atom.species.clone(),
                    position_fractional: atom.fractional_position,
                    position_cartesian_bohr: pos,
                    orbital_name: format!("{c}:{mm}"),
                    channel_labels: vec![],
                    l_values: vec![w.l],
                    terms: vec![OrbitalTerm {
                        channel_index: c,
                        l: w.l,
                        m: mm,
                        coeff: 1.,
                    }],
                });
            }
        }
    }
    let ours = dft_physics::hubbard::projectors::atomic_orbital_columns(
        &basis,
        cell.volume_bohr3(),
        &channels,
        Default::default(),
    )
    .unwrap();
    let theirs = build_trial_matrix_at_k(
        &basis,
        cell.volume_bohr3(),
        &potentials,
        &trial,
        Default::default(),
    )
    .unwrap();
    assert_eq!(ours.cols(), theirs.cols());
    for (a, b) in ours.as_slice().iter().zip(theirs.as_slice()) {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (b.re.to_bits(), b.im.to_bits())
        );
    }
}

/// Item 16 (engine part): force and stress requests reject through the
/// derivative ledger while a Hubbard model is active.
#[test]
fn derivative_ledger_rejects_active_hubbard() {
    let ledger = dft_engine::forces::derivative_ledger_with_hubbard(true);
    let message = dft_engine::forces::require_complete(&ledger).unwrap_err();
    assert!(message.contains("hubbard"), "{message}");
    assert!(
        dft_engine::forces::require_complete(&dft_engine::forces::derivative_ledger_with_hubbard(
            false
        ))
        .is_ok()
    );
    let entry = ledger.iter().find(|e| e.term_id == "hubbard").unwrap();
    assert!(!entry.force_available && !entry.stress_available);
}

/// Owner review of #59: three site/spin blocks with |U_eff| = 0.22 Ha and
/// ||Delta n||_F = 9e-5 each pass tau_n = 1e-4, but the aggregate
/// 3 x 0.11 x 8.1e-9 = 2.673e-9 Ha exceeds the 2.5e-9 Ha budget; the binding
/// label must name the budget, and both utilizations are reported.
#[test]
fn binding_names_the_aggregate_budget_when_every_block_passes() {
    use dft_engine::refscf::hubbard::verification_checks;
    use dft_physics::hubbard::Site;
    let sites: Vec<Site> = (0..3)
        .map(|atom| Site {
            atom,
            l: 2,
            u_eff_ha: 0.22,
        })
        .collect();
    // Two spins (multiplicity 1); the residual sits in the three spin-up blocks.
    let before = Occupations::isotropic(2, &[5, 5, 5], &[3., 3., 3., 2., 2., 2.]).unwrap();
    let mut after = before.clone();
    for i in 0..3 {
        after.block_mut(0, i)[0].re += 9e-5;
    }
    let c = verification_checks(&sites, &before, &after, 5e-9).unwrap();
    println!(
        "per-site {:?} (tau_n {:e}, utilization {:.4}), budget {:.4e} / {:.4e} (utilization {:.4}), binding {}",
        c.per_site,
        c.tau_n,
        c.per_site_utilization,
        c.energy_budget_ha,
        c.budget_limit_ha,
        c.budget_utilization,
        c.binding
    );
    assert!(c.per_site_passed && !c.budget_passed && !c.passed());
    assert!((c.energy_budget_ha / 2.673e-9 - 1.).abs() <= 1e-9);
    assert!((c.per_site_utilization - 0.9).abs() <= 1e-9);
    assert!((c.budget_utilization - 1.0692).abs() <= 1e-9);
    assert_eq!(c.binding, "budget");
    // The opposite case: one block above tau_n, budget far below its limit.
    let mut one = before.clone();
    one.block_mut(1, 0)[0].re += 1.2e-4; // budget 1.584e-9 Ha
    let c = verification_checks(&sites, &before, &one, 5e-9).unwrap();
    assert!(!c.per_site_passed && c.budget_passed && c.binding == "per_site");
}

/// Owner review 2026-11-30 (design 6.4): two sites with very different U;
/// the small-U site's large residual fails the per-site check although the
/// total Hubbard energy budget passes. Negative U_eff rejects.
#[test]
fn per_site_tolerance_is_independent_of_the_energy_budget() {
    use dft_engine::refscf::hubbard::verification_checks;
    use dft_physics::hubbard::Site;
    let sites = vec![
        Site {
            atom: 0,
            l: 2,
            u_eff_ha: 0.5,
        },
        Site {
            atom: 1,
            l: 2,
            u_eff_ha: 1e-4,
        },
    ];
    let before = Occupations::isotropic(2, &[5, 5], &[2., 3., 3., 2.]).unwrap();
    let mut after = before.clone();
    after.block_mut(0, 0)[0].re += 1e-7; // large-U site: tiny residual
    after.block_mut(0, 1)[0].re += 1e-3; // small-U site: large residual
    let eps = 5e-9; // standard class
    let c = verification_checks(&sites, &before, &after, eps).unwrap();
    println!(
        "per-site {:?} (tau_n {:e}), budget {:.3e} <= {:.3e}, binding {}",
        c.per_site, c.tau_n, c.energy_budget_ha, c.budget_limit_ha, c.binding
    );
    assert!(c.budget_passed && !c.per_site_passed && !c.passed());
    let mut fine = before.clone();
    fine.block_mut(0, 1)[0].re += 5e-5;
    assert!(
        verification_checks(&sites, &before, &fine, eps)
            .unwrap()
            .passed()
    );
    let (m, o) = (metal(), anion());
    let potentials = [
        SpeciesPotential {
            label: "M1",
            potential: &m,
        },
        SpeciesPotential {
            label: "M2",
            potential: &m,
        },
        SpeciesPotential {
            label: "O",
            potential: &o,
        },
    ];
    let mut negative = model(0.1, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    negative.shells[0].j_ha = 0.2;
    assert!(
        negative
            .validate(&potentials)
            .unwrap_err()
            .to_string()
            .contains("U_eff")
    );
}

/// Item 16 (engine part): the drivers without the Hubbard term reject it.
#[test]
fn drivers_without_hubbard_term_reject() {
    let opts = options(
        Some(model(0.3, ProjectorKind::OrthoAtomic, HubbardMixing::Joint)),
        false,
    );
    let (cell, atoms) = afm_geometry();
    let (m, o) = (metal(), anion());
    let potentials = [
        SpeciesPotential {
            label: "M1",
            potential: &m,
        },
        SpeciesPotential {
            label: "M2",
            potential: &m,
        },
        SpeciesPotential {
            label: "O",
            potential: &o,
        },
    ];
    let input = StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options: &opts,
    };
    let e = dft_engine::refscf::k_driver::run_with(input, strict(), &gamma(), &SERIAL)
        .err()
        .unwrap();
    assert!(format!("{e:?}").contains("hubbard"), "{e:?}");
}
