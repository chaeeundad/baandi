//! Lane C6 (S2) integration tests for Free-Moment Collinear Spin
//! (`Policy::SpinFermiDirac { constraint: Constraint::Total, .. }`) PW+AO
//! (`U = 0` and active `+U`, both `Atomic` and full-AO Loewdin `OrthoAtomic`):
//!
//! 1. `U = 0` free-moment zero-AO parity vs independent pure-PW `electronic.rs`
//!    free-moment collinear SCF + bit-identity between `hubbard: None` and
//!    `hubbard: Some(U = 0)`.
//! 2. Active-`U` (`Atomic` & `OrthoAtomic`, `Joint` & `Lagged` mixing)
//!    free-moment zero-AO parity vs independent pure-PW `electronic.rs`
//!    free-moment collinear `+U` (`|dE|, |dF| <= 1e-10 Ha`, `|dM_z| <= 1e-6`,
//!    `||dn||_F <= 1e-7`), exact Mermin `F = E - TS`, `direct-band`/`direct-HF`,
//!    and ADR 0066 Hubbard verification checks.
//! 3. Free-moment spin relaxation from perturbed `starting_magnetization` seeds
//!    converges to the identical fixed point `M_z*` (plus exact `M_z -> -M_z`
//!    spin-flip symmetry and linear-mixing total-charge conservation).
//! 4. Nonzero-AO (`pswfc`, `n_ao_kept > 0`) multi-k `Pbe` variational bracket
//!    and complex non-Gamma active-`U` convergence.
//! 5. Exhaustive fail-closed rejection matrix (`forces`, `stress`, `symmetry`,
//!    `strain_reference`, `LdaPz`, `Pw92Prefactor::Original`, `KerkerPulay`,
//!    `SpinGrandCanonical`, `USPP`, `PAW`, `checkpoint`, and collinear
//!    `mixed_basis_nscf`).

use dft_engine::{
    Functional, Mixing, Pw92Prefactor, ScfOptions, SpeciesPotential, StandardProfile, StartDensity,
    Verification,
    collinear::SpinSector,
    refscf::{
        api::{self, Request},
        checkpoint::Identity as CheckpointIdentity,
        electronic::{self, Policy},
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{BandOptions, BandSolver, NoStore, nscf_bands_with},
        profile::{Preconditioning, Profile},
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::erf,
    hubbard::ProjectorKind,
    mixed_basis::{AoEnrichmentMode, MixedBasisConfig},
    occupations::Constraint,
};
use dft_upf::{Pseudopotential, parse_upf, parse_upf_any_class};
use std::f64::consts::PI;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_nc_upf(
    element: &str,
    functional: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> Pseudopotential {
    let points = 301;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|r| {
            if *r == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * erf(r / rc) / r
            }
        })
        .collect();
    let alpha = 1.0 / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4.0 * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.0; betas.len() * betas.len()];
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
    let build = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                array(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC Lane C6 free-moment spin+U test.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            betas.len(),
            array(&r),
            array(&rab),
            array(&local),
            array(&dij),
            array(&rho)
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
    let pp0 = parse_upf(&build(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&build(&normalized)).unwrap()
}

fn synthetic_uspp_or_paw_upf(is_paw: bool) -> Pseudopotential {
    let points = 301;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let z = 3.0_f64;
    let rc = 1.2_f64;
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * erf(r / rc) / r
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
    let w = 1.2_f64;
    let mut q = vec![0.0_f64; 9];
    let mut aug_body = String::new();
    let aug_scale = if is_paw { 0.0 } else { 0.05 };
    for i in 0..3 {
        for j in i..3 {
            let amp = aug_scale * (0.25 + 0.05 * i as f64 + 0.04 * j as f64);
            if ls[i] == ls[j] {
                let v = amp * PI.sqrt() * w.powi(3) / 4.0;
                q[i * 3 + j] = v;
                q[j * 3 + i] = v;
            }
            for l in (ls[i].abs_diff(ls[j])..=ls[i] + ls[j]).step_by(2) {
                let v: Vec<f64> = r
                    .iter()
                    .map(|&r| {
                        amp * (1.0 + 0.2 * l as f64)
                            * r.powi(l as i32 + 2)
                            * (-r * r / (w * w)).exp()
                    })
                    .collect();
                aug_body.push_str(&format!(
                    "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                    array(&v),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
    }
    let iraug = r.partition_point(|&x| x < 2.0) + 1;
    let aug_attrs = if is_paw {
        format!(
            "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\" shape=\"PSQ\" cutoff_r=\"2.0\" cutoff_r_index=\"{iraug}\" l_max_aug=\"2\""
        )
    } else {
        "q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"".to_owned()
    };
    let aug = format!(
        "<PP_AUGMENTATION {aug_attrs}><PP_Q>{}</PP_Q>{aug_body}</PP_AUGMENTATION>",
        array(&q)
    );
    let chi = |l: i32, a: f64| {
        array(
            &r.iter()
                .map(|r| r.powi(l + 1) * (-a * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    let alpha = 1.0 / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4.0 * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    let ae_core: Vec<f64> = r
        .iter()
        .map(|&x| 2.0 * (0.6 / PI).powf(1.5) * (-0.6 * x * x).exp())
        .collect();
    let (pseudo_type, paw_flag, core_flag, nlcc_section, paw_sections) = if is_paw {
        let mut full = String::new();
        for (i, &l) in ls.iter().enumerate() {
            let wv: Vec<f64> = r
                .iter()
                .map(|&x| x.powi(l as i32 + 1) * (-0.7 * x * x).exp())
                .collect();
            full.push_str(&format!(
                "<PP_AEWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_AEWFC.{k}><PP_PSWFC.{k} index=\"{k}\" label=\"W{k}\" l=\"{l}\">{}</PP_PSWFC.{k}>",
                array(&wv),
                array(&wv),
                k = i + 1
            ));
        }
        (
            "PAW",
            "T",
            "T",
            format!("<PP_NLCC>{}</PP_NLCC>", array(&ae_core)),
            format!(
                "<PP_FULL_WFC number_of_wfc=\"3\">{full}</PP_FULL_WFC><PP_PAW paw_data_format=\"2\" core_energy=\"-1.0\"><PP_OCCUPATIONS size=\"3\">2 0 0</PP_OCCUPATIONS><PP_AE_NLCC>{}</PP_AE_NLCC></PP_PAW>",
                array(&ae_core)
            ),
        )
    } else {
        ("US", "F", "F", String::new(), String::new())
    };
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC USPP/PAW negative fixture.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Li" pseudo_type="{pseudo_type}" relativistic="scalar" is_ultrasoft="T" is_paw="{paw_flag}" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="{core_flag}" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>{nlcc_section}<PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>{aug}</PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="2S" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="2P" occupation="1">{}</PP_CHI.2></PP_PSWFC>{paw_sections}<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&local),
        chi(0, 0.75),
        chi(1, 0.55),
        array(&rho)
    );
    parse_upf_any_class(&xml).unwrap()
}

/// Odd-electron (`Z = 3`) magnetic atom in a skewed cell with `2S` (occ=2) and
/// open-shell `2P` (occ=1) channels, guaranteeing a genuine nonzero free-moment
/// ground state (`M_z* ~ 1 mu_B`) for both `U = 0` and active `U`.
fn magnetic_atom_fixture(functional: &str) -> (Cell, Vec<Atom>, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[7.4, 0.12, 0.0], [0.0, 7.6, 0.08], [0.06, 0.0, 7.8]]).unwrap();
    let atoms = vec![Atom::new("M", [0.23, 0.31, 0.37])];
    let pp = synthetic_nc_upf(
        "Li",
        functional,
        3.0,
        1.10,
        &[(0, 1.0, 0.25), (1, 1.05, 0.18)],
        &[("2S", 0, 2.0, 0.75), ("2P", 1, 1.0, 0.55)],
    );
    (cell, atoms, pp)
}

fn free_sector(n_up: usize, n_down: usize, seed: Option<f64>) -> SpinSector {
    SpinSector {
        n_up,
        n_down,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: seed,
    }
}

fn free_policy(n_up: usize, n_down: usize, seed: Option<f64>, theta_ha: f64, cap: usize) -> Policy {
    Policy::SpinFermiDirac {
        sector: free_sector(n_up, n_down, seed),
        theta_ha,
        constraint: Constraint::Total,
        band_cap: cap,
    }
}

fn hub_model(u_ha: f64, projector: ProjectorKind, mixing: HubbardMixing) -> HubbardModel {
    HubbardModel {
        projector,
        mixing,
        shells: vec![HubbardShell {
            species: "M".to_owned(),
            channel: 1,
            u_ha,
            j_ha: 0.0,
        }],
    }
}

fn base_opts(
    functional: Functional,
    mb: Option<MixedBasisConfig>,
    hub: Option<HubbardModel>,
    grid_override: Option<[usize; 3]>,
) -> ScfOptions {
    ScfOptions {
        functional,
        pw92_prefactor: Pw92Prefactor::Modified,
        cutoff_hartree: 3.5,
        bands: Some(10),
        extra_bands: 2,
        mixed_basis: mb.map(Box::new),
        hubbard: hub.map(Box::new),
        grid_override,
        density_tolerance: 1e-9,
        energy_tolerance: 1e-10,
        eigen_tolerance: 1e-10,
        max_iterations: 220,
        start_density: StartDensity::Atomic,
        mixing: Mixing::Pulay {
            beta: 0.4,
            history: 8,
        },
        standard: Some(StandardProfile {
            threshold_ha: 1e-10,
        }),
        verification: Verification::FixedPoint,
        threads: 1,
        ..ScfOptions::default()
    }
}

fn zero_ao_cfg(ecut_aug_ha: f64) -> MixedBasisConfig {
    let mut mb = MixedBasisConfig::new(ecut_aug_ha);
    mb.enrichment = AoEnrichmentMode::ContractedGaussian(Vec::new());
    mb
}

fn run_electronic_with_thresh(
    cell: &Cell,
    atoms: &[Atom],
    pots: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    points: &[KPoint],
    policy: Policy,
    profile_thresh_ha: f64,
) -> Box<electronic::Run> {
    let mut req = Request::new(
        Profile {
            beta: 0.4,
            history: 8,
            threshold_ry: 2.0 * profile_thresh_ha,
            preconditioning: Preconditioning::Plain,
        },
        points.to_vec(),
    );
    req.policy = Some(policy);
    let delivered = api::solve(
        StartInput {
            cell,
            atoms,
            potentials: pots,
            options: opts,
        },
        req,
    )
    .expect("free-moment electronic SCF must succeed");
    match delivered.run {
        api::Run::Electronic(r) => r,
        _ => panic!("expected electronic run"),
    }
}

fn run_electronic(
    cell: &Cell,
    atoms: &[Atom],
    pots: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    points: &[KPoint],
    policy: Policy,
) -> Box<electronic::Run> {
    run_electronic_with_thresh(cell, atoms, pots, opts, points, policy, 1e-10)
}

fn tighten_for_zero_ao_parity(opts: &mut ScfOptions, thresh_ha: f64) {
    opts.density_tolerance = 1e-12;
    opts.energy_tolerance = thresh_ha;
    opts.eigen_tolerance = 1e-13;
    opts.standard = Some(StandardProfile {
        threshold_ha: thresh_ha,
    });
    opts.max_iterations = 300;
}

fn max_occ_diff(
    a: &dft_physics::hubbard::Occupations,
    b: &dft_physics::hubbard::Occupations,
) -> f64 {
    a.frobenius_distance2(b)
        .unwrap()
        .into_iter()
        .map(f64::sqrt)
        .fold(0.0_f64, f64::max)
}

#[test]
fn free_moment_u0_zero_ao_parity_vs_pure_pw_and_bit_identical_hubbard_u0() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = [KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let policy = free_policy(2, 1, Some(0.5), 0.003, 10);

    let mut opts_none = base_opts(Functional::LdaPw, Some(zero_ao_cfg(3.500001)), None, None);
    opts_none.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
    tighten_for_zero_ao_parity(&mut opts_none, 1e-12);
    let run_none = run_electronic_with_thresh(
        &cell,
        &atoms,
        &pots,
        &opts_none,
        &gamma,
        policy.clone(),
        1e-12,
    );
    assert!(run_none.converged);
    assert!(run_none.verification.as_ref().unwrap().passed());
    assert!(run_none.hubbard.is_none());
    let fd = run_none.occupations.expect("Fermi-Dirac evaluation");
    assert!(fd.roots[0].is_some() && fd.roots[1].is_none());
    assert!(fd.moment_residual.is_none());
    assert!(
        (run_none.channel_electrons.iter().sum::<f64>() - 3.0).abs() < 1e-10,
        "total electrons not conserved: {:?}",
        run_none.channel_electrons
    );
    assert!(
        run_none.moment_mu_b > 0.1,
        "odd-electron atom must relax to nonzero free moment, got {}",
        run_none.moment_mu_b
    );

    // U = 0 with Atomic and OrthoAtomic must be bit-identical to hubbard: None.
    for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let mut opts_u0 = opts_none.clone();
        opts_u0.hubbard = Some(Box::new(hub_model(0.0, proj, HubbardMixing::Joint)));
        let run_u0 = run_electronic_with_thresh(
            &cell,
            &atoms,
            &pots,
            &opts_u0,
            &gamma,
            policy.clone(),
            1e-12,
        );
        assert!(run_u0.converged);
        assert_eq!(
            run_u0.energy.total_hartree().to_bits(),
            run_none.energy.total_hartree().to_bits(),
            "U=0 ({proj:?}) total energy must be bit-identical to hubbard:None"
        );
        assert_eq!(
            run_u0.thermodynamics.free_energy_ha.to_bits(),
            run_none.thermodynamics.free_energy_ha.to_bits()
        );
        assert_eq!(run_u0.moment_mu_b.to_bits(), run_none.moment_mu_b.to_bits());
        let h = run_u0
            .hubbard
            .as_ref()
            .expect("diagnostic U=0 HubbardDelivery");
        assert!(!h.active);
    }

    // Independent pure-PW electronic.rs free-moment reference on identical FFT grid.
    let dims: [usize; 3] = run_none.density[0].shape().try_into().unwrap();
    let mut opts_pw = base_opts(Functional::LdaPw, None, None, Some(dims));
    opts_pw.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
    tighten_for_zero_ao_parity(&mut opts_pw, 1e-13);
    let run_pw = run_electronic_with_thresh(&cell, &atoms, &pots, &opts_pw, &gamma, policy, 1e-13);
    assert!(run_pw.converged);

    let de = (run_none.energy.total_hartree() - run_pw.energy.total_hartree()).abs();
    let df = (run_none.thermodynamics.free_energy_ha - run_pw.thermodynamics.free_energy_ha).abs();
    let dm = (run_none.moment_mu_b - run_pw.moment_mu_b).abs();
    assert!(de <= 1e-10, "U=0 zero-AO vs pure-PW |dE| = {de:e} Ha");
    assert!(df <= 1e-10, "U=0 zero-AO vs pure-PW |dF| = {df:e} Ha");
    assert!(dm <= 1e-6, "U=0 zero-AO vs pure-PW |dM_z| = {dm:e}");
}

#[test]
fn free_moment_active_u_zero_ao_parity_vs_pure_pw_atomic_and_ortho() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = [
        KPoint {
            fractional: [0.11, -0.17, 0.23],
            weight: 0.5,
        },
        KPoint {
            fractional: [-0.29, 0.13, -0.07],
            weight: 0.5,
        },
    ];
    let policy = free_policy(2, 1, None, 0.005, 10);

    for (proj, mixing) in [
        (ProjectorKind::Atomic, HubbardMixing::Joint),
        (ProjectorKind::OrthoAtomic, HubbardMixing::Joint),
        (ProjectorKind::OrthoAtomic, HubbardMixing::Lagged),
    ] {
        let model = hub_model(0.16, proj, mixing);
        let mut opts_mb = base_opts(
            Functional::LdaPw,
            Some(zero_ao_cfg(3.500001)),
            Some(model),
            None,
        );
        opts_mb.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
        tighten_for_zero_ao_parity(&mut opts_mb, 1e-13);
        if mixing == HubbardMixing::Lagged {
            // Lagged linear Hubbard mixing converges linearly in n_hub, so require
            // a tighter density residual on the PW+AO run to eliminate O(theta*dn)
            // finite-T entropy drift while keeping all parity assertions unchanged.
            opts_mb.density_tolerance = 2e-13;
            opts_mb.eigen_tolerance = 5e-14;
        }
        let run_mb = run_electronic_with_thresh(
            &cell,
            &atoms,
            &pots,
            &opts_mb,
            &kpts,
            policy.clone(),
            1e-13,
        );
        assert!(run_mb.converged);
        assert!(run_mb.verification.as_ref().unwrap().passed());
        let hub_mb = run_mb.hubbard.as_ref().expect("HubbardDelivery");
        assert!(hub_mb.active);
        assert!(hub_mb.verification.as_ref().unwrap().passed());

        // Exact Mermin F = E - TS and direct-band / direct-HF consistency.
        let fd_mb = run_mb.occupations.unwrap();
        assert!(
            ((run_mb.energy.total_hartree() - fd_mb.entropy_term_ha)
                - run_mb.thermodynamics.free_energy_ha)
                .abs()
                <= 1e-13
        );
        assert!((run_mb.energy.total_hartree() - run_mb.energy.band_form).abs() <= 1e-9);
        assert!((run_mb.energy.total_hartree() - run_mb.energy.harris_foulkes).abs() <= 1e-9);
        assert!(run_mb.energy.functional_difference_bound <= 1e-9);

        // Independent pure-PW electronic.rs free-moment +U reference on identical grid.
        // Use Joint mixing for the pure-PW fixed-point reference (identical Hamiltonian
        // and converged fixed point) so Lagged linear-mixing early stopping in refscf
        // does not leave an O(theta*dn) finite-T entropy offset in E.
        let dims: [usize; 3] = run_mb.density[0].shape().try_into().unwrap();
        let ref_model = hub_model(0.16, proj, HubbardMixing::Joint);
        let mut opts_pw = base_opts(Functional::LdaPw, None, Some(ref_model), Some(dims));
        opts_pw.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
        tighten_for_zero_ao_parity(&mut opts_pw, 1e-14);
        let run_pw = run_electronic_with_thresh(
            &cell,
            &atoms,
            &pots,
            &opts_pw,
            &kpts,
            policy.clone(),
            1e-14,
        );
        assert!(run_pw.converged);
        let hub_pw = run_pw.hubbard.as_ref().expect("PW HubbardDelivery");

        let de = (run_mb.energy.total_hartree() - run_pw.energy.total_hartree()).abs();
        let df =
            (run_mb.thermodynamics.free_energy_ha - run_pw.thermodynamics.free_energy_ha).abs();
        let dm = (run_mb.moment_mu_b - run_pw.moment_mu_b).abs();
        let dn = max_occ_diff(&hub_mb.n_out, &hub_pw.n_out);
        let deu = (hub_mb.ledger.energy_ha - hub_pw.ledger.energy_ha).abs();
        assert!(
            de <= 1e-10,
            "{proj:?}/{mixing:?} active-U zero-AO vs pure-PW |dE| = {de:e} Ha (|dF|={df:e}, |dM_z|={dm:e}, ||dn||_F={dn:e}, |dE_U|={deu:e})"
        );
        assert!(
            df <= 1e-10,
            "{proj:?}/{mixing:?} active-U zero-AO vs pure-PW |dF| = {df:e} Ha"
        );
        assert!(
            dm <= 1e-6,
            "{proj:?}/{mixing:?} active-U zero-AO vs pure-PW |dM_z| = {dm:e}"
        );
        assert!(
            dn <= 1e-7,
            "{proj:?}/{mixing:?} active-U zero-AO vs pure-PW ||dn||_F = {dn:e}"
        );
        assert!(
            deu <= 1e-8,
            "{proj:?}/{mixing:?} active-U zero-AO vs pure-PW |dE_U| = {deu:e} Ha"
        );
    }
}

#[test]
fn free_moment_spin_relaxation_convergence_independence_and_spin_flip_symmetry() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = [KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let mb = MixedBasisConfig::new(4.5);
    let model = hub_model(0.24, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let policy = free_policy(2, 1, None, 0.003, 10);

    // Seed A (mu=0.25 -> initial M_0 ~ 0.75) vs Seed B (mu=0.75 -> M_0 ~ 2.25) in the same
    // positive magnetic basin, both far from the relaxed fixed-point moment M_z*.
    let mut opts_a = base_opts(
        Functional::LdaPw,
        Some(mb.clone()),
        Some(model.clone()),
        None,
    );
    opts_a.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.25)]));
    let run_a = run_electronic(&cell, &atoms, &pots, &opts_a, &gamma, policy.clone());

    let mut opts_b = base_opts(
        Functional::LdaPw,
        Some(mb.clone()),
        Some(model.clone()),
        None,
    );
    opts_b.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.75)]));
    let run_b = run_electronic(&cell, &atoms, &pots, &opts_b, &gamma, policy.clone());

    // Seed C (opposite negative mu=-0.50 -> spin-flipped twin M_z* -> -M_z*)
    let mut opts_c = base_opts(
        Functional::LdaPw,
        Some(mb.clone()),
        Some(model.clone()),
        None,
    );
    opts_c.starting_magnetization = Some(Box::new(vec![("M".to_owned(), -0.50)]));
    let run_c = run_electronic(&cell, &atoms, &pots, &opts_c, &gamma, policy.clone());

    assert!(run_a.converged && run_b.converged && run_c.converged);
    assert!(
        run_a
            .mixed_basis
            .as_ref()
            .unwrap()
            .report
            .n_ao_kept_per_k
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            > 0
    );
    // Moment genuinely relaxed away from both initial seeds (M_0 = 0.75 and 2.25) to the same M_z* > 0.2.
    assert!(
        run_a.moment_mu_b > 0.2
            && (run_a.moment_mu_b - 0.75).abs() > 0.05
            && (run_b.moment_mu_b - 2.25).abs() > 0.5,
        "moment did not relax away from initial seeds: M_a={}, M_b={}",
        run_a.moment_mu_b,
        run_b.moment_mu_b
    );
    assert!(
        (run_a.moment_mu_b - run_b.moment_mu_b).abs() < 1e-6,
        "different positive seeds converged to different moments: {} vs {}",
        run_a.moment_mu_b,
        run_b.moment_mu_b
    );
    assert!(
        (run_a.thermodynamics.free_energy_ha - run_b.thermodynamics.free_energy_ha).abs() < 1e-8
    );
    assert!(
        max_occ_diff(
            &run_a.hubbard.as_ref().unwrap().n_out,
            &run_b.hubbard.as_ref().unwrap().n_out
        ) < 1e-6
    );

    // Exact spin-flip symmetry: M_c == -M_a, F_c == F_a, E_c == E_a, rho_up(C) == rho_dn(A).
    assert!(
        (run_c.moment_mu_b + run_a.moment_mu_b).abs() < 1e-6,
        "spin-flip moment mismatch: M_a={}, M_c={}",
        run_a.moment_mu_b,
        run_c.moment_mu_b
    );
    assert!(
        (run_c.thermodynamics.free_energy_ha - run_a.thermodynamics.free_energy_ha).abs() < 1e-8
    );
    assert!((run_c.energy.total_hartree() - run_a.energy.total_hartree()).abs() < 1e-8);
    let dv = cell.volume_bohr3() / run_a.density[0].len() as f64;
    let flip_l2 = (dv
        * run_c.density[0]
            .iter()
            .zip(&run_a.density[1])
            .map(|(u, d)| (u - d) * (u - d))
            .sum::<f64>())
    .sqrt();
    assert!(
        flip_l2 < 1e-6,
        "spin-flip channel density mismatch: {flip_l2:e}"
    );

    // Linear mixing fallback in free-moment mode also conserves total charge and reaches same fixed point.
    let mut opts_lin = base_opts(Functional::LdaPw, Some(mb), Some(model), None);
    opts_lin.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
    opts_lin.mixing = Mixing::Linear { beta: 0.35 };
    let run_lin = run_electronic(&cell, &atoms, &pots, &opts_lin, &gamma, policy);
    assert!(run_lin.converged);
    assert!((run_lin.channel_electrons.iter().sum::<f64>() - 3.0).abs() < 1e-10);
    assert!((run_lin.moment_mu_b - run_a.moment_mu_b).abs() < 1e-6);
    assert!(
        (run_lin.thermodynamics.free_energy_ha - run_a.thermodynamics.free_energy_ha).abs() < 1e-8
    );
}

#[test]
fn free_moment_nonzero_ao_multik_pbe_variational_bracket() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW PBX PBC");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = [
        KPoint {
            fractional: [0.125, 0.25, -0.125],
            weight: 0.5,
        },
        KPoint {
            fractional: [-0.25, 0.125, 0.375],
            weight: 0.5,
        },
    ];
    let policy = free_policy(2, 1, None, 0.015, 10);

    // 1. Strict variational bracket at U = 0: F_pw(3.5) >= F_pwao(3.5, 5.0) >= F_pw(5.0).
    let mut opts_pw_lo = base_opts(Functional::Pbe, Some(zero_ao_cfg(5.0)), None, None);
    opts_pw_lo.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.4)]));
    let run_lo = run_electronic(&cell, &atoms, &pots, &opts_pw_lo, &kpts, policy.clone());

    let mut opts_pwao = base_opts(
        Functional::Pbe,
        Some(MixedBasisConfig::new(5.0)),
        None,
        None,
    );
    opts_pwao.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.4)]));
    let run_pwao = run_electronic(&cell, &atoms, &pots, &opts_pwao, &kpts, policy.clone());
    assert!(
        run_pwao
            .mixed_basis
            .as_ref()
            .unwrap()
            .report
            .n_ao_kept_per_k
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            > 0
    );

    let mut opts_pw_hi = base_opts(Functional::Pbe, Some(zero_ao_cfg(5.000001)), None, None);
    opts_pw_hi.cutoff_hartree = 5.0;
    opts_pw_hi.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.4)]));
    let run_hi = run_electronic(&cell, &atoms, &pots, &opts_pw_hi, &kpts, policy.clone());

    let f_lo = run_lo.thermodynamics.free_energy_ha;
    let f_mid = run_pwao.thermodynamics.free_energy_ha;
    let f_hi = run_hi.thermodynamics.free_energy_ha;
    assert!(
        f_mid <= f_lo + 1e-8 && f_mid >= f_hi - 1e-8,
        "free-moment PBE variational bracket violated: F(3.5)={f_lo:.10}, F(PW+AO)={f_mid:.10}, F(5.0)={f_hi:.10}"
    );

    // 2. Nonzero-AO multi-k PBE active-U convergence for both Atomic and OrthoAtomic.
    for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let mut opts_u = base_opts(
            Functional::Pbe,
            Some(MixedBasisConfig::new(5.0)),
            Some(hub_model(0.14, proj, HubbardMixing::Joint)),
            None,
        );
        opts_u.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.4)]));
        let run_u = run_electronic(&cell, &atoms, &pots, &opts_u, &kpts, policy.clone());
        assert!(run_u.converged);
        assert!(run_u.verification.as_ref().unwrap().passed());
        assert!(
            run_u
                .mixed_basis
                .as_ref()
                .unwrap()
                .report
                .n_ao_kept_per_k
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                > 0
        );
        let h = run_u.hubbard.as_ref().expect("HubbardDelivery");
        assert!(h.active && h.verification.as_ref().unwrap().passed());
        assert!(h.diagnostics.hermiticity_defect <= 1e-12);
        assert!((run_u.channel_electrons.iter().sum::<f64>() - 3.0).abs() < 1e-10);
    }
}

#[test]
fn free_moment_fail_closed_rejection_matrix() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = vec![KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let model = hub_model(0.14, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let base = base_opts(
        Functional::LdaPw,
        Some(MixedBasisConfig::new(4.5)),
        Some(model),
        None,
    );
    let free = free_policy(2, 1, None, 0.01, 10);

    let run_err =
        |opts: &ScfOptions, potentials: &[SpeciesPotential<'_>], req: Request| -> String {
            api::solve(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials,
                    options: opts,
                },
                req,
            )
            .err()
            .expect("expected fail-closed rejection")
            .to_string()
        };

    // 1. Forces rejected.
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    req.derivatives.forces = true;
    let e = run_err(&base, &pots, req);
    assert!(e.contains("hubbard") || e.contains("forces"), "got: {e}");

    // 2. Stress rejected.
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    req.derivatives.stress = true;
    let e = run_err(&base, &pots, req);
    assert!(e.contains("hubbard") || e.contains("stress"), "got: {e}");

    // 3. Symmetry rejected.
    let mut bad_sym = base.clone();
    bad_sym.crystal_density_group = true;
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    assert!(run_err(&bad_sym, &pots, req).contains("symmetry"));

    // 4. strain_reference rejected.
    let mut bad_strain = base.clone();
    bad_strain.strain_reference = Some(Box::new(cell.clone()));
    bad_strain.grid_override = Some([16, 16, 16]);
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    assert!(run_err(&bad_strain, &pots, req).contains("strain_reference"));

    // 5. LdaPz rejected.
    let mut bad_xc = base.clone();
    bad_xc.functional = Functional::LdaPz;
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    let e = run_err(&bad_xc, &pots, req);
    assert!(e.contains("LDA-PW") || e.contains("PBE"), "got: {e}");

    // 6. Pw92Prefactor::Original rejected.
    let mut bad_pw92 = base.clone();
    bad_pw92.pw92_prefactor = Pw92Prefactor::Original;
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    assert!(run_err(&bad_pw92, &pots, req).contains("PW92"));

    // 7. KerkerPulay rejected.
    let mut bad_mix = base.clone();
    bad_mix.mixing = Mixing::KerkerPulay {
        beta: 0.4,
        history: 6,
        q0_inverse_bohr: 1.0,
    };
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(free.clone());
    assert!(run_err(&bad_mix, &pots, req).contains("Kerker"));

    // 8. SpinGrandCanonical rejected.
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(Policy::SpinGrandCanonical {
        sector: free_sector(2, 1, None),
        mu_ha: 0.0,
        theta_ha: 0.01,
        band_cap: 10,
    });
    assert!(!run_err(&base, &pots, req).is_empty());

    // 9. USPP and PAW rejected.
    for is_paw in [false, true] {
        let pp_bad = synthetic_uspp_or_paw_upf(is_paw);
        let bad_pots = [SpeciesPotential {
            label: "M",
            potential: &pp_bad,
        }];
        let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
        req.policy = Some(free.clone());
        let e = run_err(&base, &bad_pots, req);
        assert!(
            e.contains("norm-conserving") || e.contains("USPP") || e.contains("PAW"),
            "expected USPP/PAW rejection (is_paw={is_paw}), got: {e}"
        );
    }

    // 10. Checkpoint save/resume rejected on free-moment collinear spin.
    let mut req_cp = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req_cp.policy = Some(free);
    let mut stepper = api::stepper(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &base,
        },
        req_cp,
    );
    stepper.initialize().expect("stepper initialize");
    let cp_id = CheckpointIdentity {
        input_sha256: "a".repeat(64),
        upf_sha256: vec!["b".repeat(64)],
        binary_sha256: "c".repeat(64),
        platform: "test-platform".into(),
        threads: 1,
        ranks: 1,
    };
    let e_cp = stepper
        .checkpoint(cp_id, 0)
        .expect_err("free-moment collinear spin checkpoint must fail closed")
        .to_string();
    assert!(
        e_cp.contains("checkpoint"),
        "expected checkpoint rejection, got: {e_cp}"
    );

    // 11. Collinear mixed-basis NSCF remains fail-closed.
    let dummy_density = vec![
        dft_physics::data::Array3::from_elem([16, 16, 16], 0.01),
        dft_physics::data::Array3::from_elem([16, 16, 16], 0.01),
    ];
    let e_nscf = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &base,
        },
        &dummy_density,
        &gamma,
        BandOptions::new(6, 1e-8, BandSolver::Davidson),
        &Serial,
        &mut NoStore,
    )
    .expect_err("collinear mixed-basis NSCF must fail closed")
    .to_string();
    assert!(
        e_nscf.contains("collinear") || e_nscf.contains("hubbard") || e_nscf.contains("spin"),
        "unexpected NSCF error: {e_nscf}"
    );
}
