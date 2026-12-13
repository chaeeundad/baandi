//! Lane C2 integration tests for collinear constrained-spin PW+AO `+U` SCF
//! (`FixedSpin` and `SpinFermiDirac(FixedMoment)`, both `Atomic` and full-AO
//! Loewdin `OrthoAtomic`, Gamma-only and general multi-k):
//! 1. `U = 0` bit-identical parity against non-Hubbard S1 `mixed_basis/spin.rs`.
//! 2. Zero-AO reduction against independent pure-PW `electronic.rs` collinear `+U`.
//! 3. Spin-flip invariance `(n_up, n_down) <-> (n_down, n_up)`, `M = 0` symmetry,
//!    site-resolved AFM `starting_magnetization` seeding, and `HubbardMixing::Lagged`.
//! 4. Nonzero-AO (`pswfc`, `n_ao_kept > 0`) multi-k complex states (`Atomic` &
//!    `OrthoAtomic`, `LdaPw` & `Pbe`) and strict variational bracket vs zero-AO.
//! 5. Fail-closed rejection matrix (free-moment, forces, stress, symmetry,
//!    strain_reference, LdaPz, Pw92Prefactor::Original, KerkerPulay, singular
//!    OrthoAtomic overlap, and collinear mixed-basis NSCF).

use dft_engine::{
    Functional, Mixing, Pw92Prefactor, ScfOptions, SpeciesPotential, StandardProfile, StartDensity,
    Verification,
    collinear::SpinSector,
    refscf::{
        api::{self, Request},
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
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_upf(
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC Lane C2 spin+U test.</PP_INFO>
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

fn dimer_fixture(functional: &str) -> (Cell, Vec<Atom>, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[7.2, 0.15, 0.0], [0.0, 7.4, 0.10], [0.08, 0.0, 7.6]]).unwrap();
    let atoms = vec![
        Atom::new("M", [0.22, 0.30, 0.35]),
        Atom::new("M", [0.60, 0.32, 0.37]),
    ];
    let pp = synthetic_upf(
        "He",
        functional,
        2.0,
        1.05,
        &[(0, 1.0, 0.25), (1, 1.05, 0.18)],
        &[("1S", 0, 1.5, 0.75), ("2P", 1, 0.5, 0.55)],
    );
    (cell, atoms, pp)
}

fn sector(n_up: usize, n_down: usize) -> SpinSector {
    SpinSector {
        n_up,
        n_down,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    }
}

fn hub_model(
    species: &[(&str, f64)],
    projector: ProjectorKind,
    mixing: HubbardMixing,
) -> HubbardModel {
    HubbardModel {
        projector,
        mixing,
        shells: species
            .iter()
            .map(|(sp, u_ha)| HubbardShell {
                species: (*sp).to_owned(),
                channel: 1,
                u_ha: *u_ha,
                j_ha: 0.0,
            })
            .collect(),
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
        density_tolerance: 1e-8,
        energy_tolerance: 1e-9,
        eigen_tolerance: 1e-9,
        max_iterations: 200,
        start_density: StartDensity::Atomic,
        mixing: Mixing::Pulay {
            beta: 0.4,
            history: 8,
        },
        standard: Some(StandardProfile { threshold_ha: 1e-9 }),
        verification: Verification::FixedPoint,
        threads: 1,
        ..Default::default()
    }
}

fn solve_elec_with_threshold(
    cell: &Cell,
    atoms: &[Atom],
    pots: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    policy: Policy,
    points: Vec<KPoint>,
    threshold_ha: f64,
) -> electronic::Run {
    let mut req = Request::new(
        Profile {
            beta: 0.4,
            history: 8,
            threshold_ry: 2.0 * threshold_ha,
            preconditioning: Preconditioning::Plain,
        },
        points,
    );
    req.policy = Some(policy);
    api::solve(
        StartInput {
            cell,
            atoms,
            potentials: pots,
            options: opts,
        },
        req,
    )
    .unwrap()
    .run
    .into_electronic()
    .unwrap()
}

fn solve_elec(
    cell: &Cell,
    atoms: &[Atom],
    pots: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    policy: Policy,
    points: Vec<KPoint>,
) -> electronic::Run {
    solve_elec_with_threshold(cell, atoms, pots, opts, policy, points, 1e-9)
}

#[test]
fn collinear_spin_hubbard_u0_bit_identical_vs_s1_non_hubbard() {
    let (cell, atoms, pp) = dimer_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];

    for policy in [
        Policy::FixedSpin(sector(3, 1)),
        Policy::SpinFermiDirac {
            sector: sector(2, 2),
            theta_ha: 0.01,
            constraint: Constraint::FixedMoment(0.4),
            band_cap: 10,
        },
    ] {
        let mb = MixedBasisConfig::new(5.0);
        let opts_plain = base_opts(Functional::LdaPw, Some(mb.clone()), None, None);
        let r_plain = solve_elec(
            &cell,
            &atoms,
            &pots,
            &opts_plain,
            policy.clone(),
            gamma.clone(),
        );
        assert!(r_plain.converged);
        assert!(r_plain.hubbard.is_none());

        for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
            let opts_u0 = base_opts(
                Functional::LdaPw,
                Some(mb.clone()),
                Some(hub_model(&[("M", 0.0)], proj, HubbardMixing::Joint)),
                None,
            );
            let r_u0 = solve_elec(
                &cell,
                &atoms,
                &pots,
                &opts_u0,
                policy.clone(),
                gamma.clone(),
            );
            assert!(r_u0.converged);
            let del = r_u0
                .hubbard
                .as_ref()
                .expect("U=0 must still deliver diagnostic HubbardDelivery");
            assert!(!del.active);
            assert_eq!(del.n_out.spins(), 2);
            assert_eq!(
                r_u0.energy.total_hartree().to_bits(),
                r_plain.energy.total_hartree().to_bits(),
                "U=0 total energy must be bit-identical to non-Hubbard S1"
            );
            assert_eq!(
                r_u0.thermodynamics.free_energy_ha.to_bits(),
                r_plain.thermodynamics.free_energy_ha.to_bits(),
                "U=0 free energy must be bit-identical to non-Hubbard S1"
            );
            for s in 0..2 {
                assert_eq!(
                    r_u0.blocks[s][0].eigenvalues_ha, r_plain.blocks[s][0].eigenvalues_ha,
                    "U=0 eigenvalues must be bit-identical"
                );
                assert_eq!(
                    r_u0.density[s], r_plain.density[s],
                    "U=0 density must be bit-identical"
                );
            }
        }
    }
}

#[test]
fn collinear_spin_hubbard_zero_ao_matches_pure_pw_electronic() {
    let (cell, atoms, pp) = dimer_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let grid = Some([16, 16, 16]);

    for (tag, policy) in [
        ("fixed_m2", Policy::FixedSpin(sector(3, 1))),
        (
            "fd_m04",
            Policy::SpinFermiDirac {
                sector: sector(2, 2),
                theta_ha: 0.01,
                constraint: Constraint::FixedMoment(0.4),
                band_cap: 10,
            },
        ),
    ] {
        for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
            let hub = hub_model(&[("M", 0.15)], proj, HubbardMixing::Joint);
            let mut mb_zero = MixedBasisConfig::new(3.500001);
            mb_zero.enrichment = AoEnrichmentMode::ContractedGaussian(Vec::new());

            let mut opts_mb = base_opts(Functional::LdaPw, Some(mb_zero), Some(hub.clone()), grid);
            let mut opts_pw = base_opts(Functional::LdaPw, None, Some(hub), grid);
            for opts in [&mut opts_mb, &mut opts_pw] {
                opts.density_tolerance = 1e-10;
                opts.energy_tolerance = 1e-11;
                opts.eigen_tolerance = 1e-11;
                opts.standard = Some(StandardProfile {
                    threshold_ha: 1e-12,
                });
            }

            let r_mb = solve_elec_with_threshold(
                &cell,
                &atoms,
                &pots,
                &opts_mb,
                policy.clone(),
                gamma.clone(),
                1e-12,
            );
            let r_pw = solve_elec_with_threshold(
                &cell,
                &atoms,
                &pots,
                &opts_pw,
                policy.clone(),
                gamma.clone(),
                1e-12,
            );

            assert!(r_mb.converged && r_pw.converged);
            let h_mb = r_mb.hubbard.as_ref().unwrap();
            let h_pw = r_pw.hubbard.as_ref().unwrap();
            assert!(h_mb.active && h_pw.active);
            assert!(h_mb.verification.as_ref().unwrap().passed());
            assert_eq!(
                r_mb.mixed_basis.as_ref().unwrap().report.n_ao_kept_per_k[0],
                0
            );

            let de_tot = (r_mb.energy.total_hartree() - r_pw.energy.total_hartree()).abs();
            let de_free =
                (r_mb.thermodynamics.free_energy_ha - r_pw.thermodynamics.free_energy_ha).abs();
            let de_u = (h_mb.ledger.energy_ha - h_pw.ledger.energy_ha).abs();
            let dn_frob = h_mb
                .n_out
                .frobenius_distance2(&h_pw.n_out)
                .unwrap()
                .into_iter()
                .map(f64::sqrt)
                .fold(0.0_f64, f64::max);
            assert!(
                de_tot < 1e-8 && de_free < 1e-8 && de_u < 1e-8 && dn_frob < 1e-7,
                "{tag} ({proj:?}) zero-AO vs pure-PW mismatch: dEtot={de_tot:e} dF={de_free:e} dEu={de_u:e} dn={dn_frob:e}"
            );
        }
    }
}

#[test]
fn collinear_spin_hubbard_spin_flip_afm_seeding_and_lagged_mixing() {
    let (cell, atoms, pp) = dimer_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let mb = MixedBasisConfig::new(5.0);

    // 1. Spin-flip symmetry: FixedSpin(3, 1) vs FixedSpin(1, 3) with nonzero AOs & OrthoAtomic +U
    let mut opts = base_opts(
        Functional::LdaPw,
        Some(mb.clone()),
        Some(hub_model(
            &[("M", 0.15)],
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
    );
    opts.max_iterations = 400;
    let r_up = solve_elec(
        &cell,
        &atoms,
        &pots,
        &opts,
        Policy::FixedSpin(sector(3, 1)),
        gamma.clone(),
    );
    let r_dn = solve_elec(
        &cell,
        &atoms,
        &pots,
        &opts,
        Policy::FixedSpin(sector(1, 3)),
        gamma.clone(),
    );
    assert!(
        (r_up.energy.total_hartree() - r_dn.energy.total_hartree()).abs() < 1e-9,
        "spin-flip energy mismatch"
    );
    let h_up = r_up.hubbard.as_ref().unwrap();
    let h_dn = r_dn.hubbard.as_ref().unwrap();
    assert!(h_up.verification.as_ref().unwrap().passed());
    for site in 0..h_up.sites.len() {
        let b_u0 = h_up.n_out.block(0, site);
        let b_d1 = h_dn.n_out.block(1, site);
        let diff: f64 = b_u0
            .iter()
            .zip(b_d1)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            diff < 1e-7,
            "spin-flip n_up/n_down block mismatch on site {site}: {diff:e}"
        );
    }

    // 2. M = 0 symmetric state without starting_magnetization -> n_up == n_down
    let r_sym = solve_elec(
        &cell,
        &atoms,
        &pots,
        &opts,
        Policy::FixedSpin(sector(2, 2)),
        gamma.clone(),
    );
    let h_sym = r_sym.hubbard.as_ref().unwrap();
    assert!(r_sym.moment_mu_b.abs() < 1e-9);
    for site in 0..h_sym.sites.len() {
        let diff: f64 = h_sym
            .n_out
            .block(0, site)
            .iter()
            .zip(h_sym.n_out.block(1, site))
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            diff < 1e-9,
            "M=0 symmetric state broke spin symmetry: {diff:e}"
        );
    }

    // 3. Site-resolved AFM starting_magnetization (M1 = +0.6, M2 = -0.6) + HubbardMixing::Lagged parity
    let afm_atoms = vec![
        Atom::new("M1", [0.15, 0.30, 0.35]),
        Atom::new("M2", [0.65, 0.32, 0.37]),
    ];
    let afm_pots = [
        SpeciesPotential {
            label: "M1",
            potential: &pp,
        },
        SpeciesPotential {
            label: "M2",
            potential: &pp,
        },
    ];
    let mut opts_afm = base_opts(
        Functional::LdaPw,
        Some(mb.clone()),
        Some(hub_model(
            &[("M1", 0.12), ("M2", 0.12)],
            ProjectorKind::Atomic,
            HubbardMixing::Joint,
        )),
        None,
    );
    opts_afm.max_iterations = 400;
    opts_afm.starting_magnetization = Some(Box::new(vec![
        ("M1".to_owned(), 0.6),
        ("M2".to_owned(), -0.6),
    ]));
    let r_joint = solve_elec(
        &cell,
        &afm_atoms,
        &afm_pots,
        &opts_afm,
        Policy::FixedSpin(sector(2, 2)),
        gamma.clone(),
    );
    assert!(r_joint.converged);
    assert!(r_joint.moment_mu_b.abs() < 1e-9);
    assert!(
        r_joint
            .hubbard
            .as_ref()
            .unwrap()
            .verification
            .as_ref()
            .unwrap()
            .passed()
    );

    let mut opts_lag = opts_afm.clone();
    opts_lag.hubbard = Some(Box::new(hub_model(
        &[("M1", 0.12), ("M2", 0.12)],
        ProjectorKind::Atomic,
        HubbardMixing::Lagged,
    )));
    let r_lag = solve_elec(
        &cell,
        &afm_atoms,
        &afm_pots,
        &opts_lag,
        Policy::FixedSpin(sector(2, 2)),
        gamma,
    );
    assert!(r_lag.converged);
    assert!(
        r_lag
            .hubbard
            .as_ref()
            .unwrap()
            .verification
            .as_ref()
            .unwrap()
            .passed()
    );
    assert!(
        (r_joint.energy.total_hartree() - r_lag.energy.total_hartree()).abs() < 1e-8,
        "joint vs lagged mixing energy mismatch"
    );
}

#[test]
fn collinear_spin_hubbard_nonzero_ao_multi_k_and_variational_bracket() {
    let (cell, atoms, pp) = dimer_fixture("SLA PW PBX PBC");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = vec![
        KPoint {
            fractional: [0.13, 0.27, -0.19],
            weight: 0.5,
        },
        KPoint {
            fractional: [-0.13, -0.27, 0.19],
            weight: 0.5,
        },
    ];
    let grid = Some([16, 16, 16]);

    for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let hub = hub_model(&[("M", 0.12)], proj, HubbardMixing::Joint);
        let mb_enr = MixedBasisConfig::new(5.0);
        let mut mb_zero = MixedBasisConfig::new(5.0);
        mb_zero.enrichment = AoEnrichmentMode::ContractedGaussian(Vec::new());

        let r_enr = solve_elec(
            &cell,
            &atoms,
            &pots,
            &base_opts(Functional::Pbe, Some(mb_enr), Some(hub.clone()), grid),
            Policy::FixedSpin(sector(3, 1)),
            kpts.clone(),
        );
        let r_zero = solve_elec(
            &cell,
            &atoms,
            &pots,
            &base_opts(Functional::Pbe, Some(mb_zero), Some(hub), grid),
            Policy::FixedSpin(sector(3, 1)),
            kpts.clone(),
        );
        assert!(r_enr.converged && r_zero.converged);
        let n_ao = &r_enr.mixed_basis.as_ref().unwrap().report.n_ao_kept_per_k;
        assert!(
            n_ao.len() == 2 && n_ao.iter().all(|&n| n > 0),
            "expected nonzero AOs at both complex non-Gamma k-points, got {n_ao:?}"
        );
        let h_enr = r_enr.hubbard.as_ref().unwrap();
        assert!(h_enr.verification.as_ref().unwrap().passed());
        if proj == ProjectorKind::OrthoAtomic {
            assert!(h_enr.orthonormality_defect <= 1e-12);
        }
        assert!(
            r_enr.energy.total_hartree() <= r_zero.energy.total_hartree() + 1e-7,
            "enriched PW+AO+U energy ({}) exceeded zero-AO energy ({})",
            r_enr.energy.total_hartree(),
            r_zero.energy.total_hartree()
        );
    }
}

#[test]
fn collinear_spin_hubbard_fail_closed_rejection_matrix() {
    let (cell, atoms, pp) = dimer_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let gamma = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let mb = MixedBasisConfig::new(5.0);
    let hub = hub_model(
        &[("M", 0.15)],
        ProjectorKind::OrthoAtomic,
        HubbardMixing::Joint,
    );
    let base = base_opts(Functional::LdaPw, Some(mb), Some(hub), None);
    let fixed = Policy::FixedSpin(sector(3, 1));

    let run_err = |opts: &ScfOptions, req: Request| -> String {
        api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: opts,
            },
            req,
        )
        .err()
        .expect("expected fail-closed rejection")
        .to_string()
    };

    // 1. Free-moment SpinFermiDirac (`Constraint::Total`) + forces rejected.
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(Policy::SpinFermiDirac {
        sector: sector(2, 2),
        theta_ha: 0.01,
        constraint: Constraint::Total,
        band_cap: 6,
    });
    req.derivatives.forces = true;
    let e_free_forces = run_err(&base, req);
    assert!(
        e_free_forces.contains("hubbard") || e_free_forces.contains("forces"),
        "got: {e_free_forces}"
    );

    // 2. Forces rejected.
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    req.derivatives.forces = true;
    let e = run_err(&base, req);
    assert!(e.contains("hubbard") || e.contains("forces"), "got: {e}");

    // 3. Stress rejected.
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    req.derivatives.stress = true;
    let e = run_err(&base, req);
    assert!(e.contains("hubbard") || e.contains("stress"), "got: {e}");

    // 4. crystal_density_group / symmetry rejected.
    let mut bad_sym = base.clone();
    bad_sym.crystal_density_group = true;
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    assert!(run_err(&bad_sym, req).contains("symmetry"));

    // 5. strain_reference rejected.
    let mut bad_strain = base.clone();
    bad_strain.strain_reference = Some(Box::new(cell.clone()));
    bad_strain.grid_override = Some([16, 16, 16]);
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    assert!(run_err(&bad_strain, req).contains("strain_reference"));

    // 6. LdaPz rejected.
    let mut bad_xc = base.clone();
    bad_xc.functional = Functional::LdaPz;
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    assert!(run_err(&bad_xc, req).contains("LDA-PW and PBE"));

    // 7. Pw92Prefactor::Original rejected.
    let mut bad_pw92 = base.clone();
    bad_pw92.pw92_prefactor = Pw92Prefactor::Original;
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    assert!(run_err(&bad_pw92, req).contains("PW92"));

    // 8. KerkerPulay rejected.
    let mut bad_mix = base.clone();
    bad_mix.mixing = Mixing::KerkerPulay {
        beta: 0.4,
        history: 6,
        q0_inverse_bohr: 1.0,
    };
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    assert!(run_err(&bad_mix, req).contains("Kerker"));

    // 9. Singular OrthoAtomic AO overlap (coincident atoms -> lambda_min <= 1e-10) fails closed.
    let sing_atoms = vec![
        Atom::new("M", [0.25, 0.25, 0.25]),
        Atom::new("M", [0.25 + 1e-7, 0.25, 0.25]),
    ];
    let mut req = Request::new(Profile::from_standard_ha(1e-9).unwrap(), gamma.clone());
    req.policy = Some(fixed.clone());
    let e_sing = api::solve(
        StartInput {
            cell: &cell,
            atoms: &sing_atoms,
            potentials: &pots,
            options: &base,
        },
        req,
    )
    .err()
    .expect("singular OrthoAtomic overlap must fail closed")
    .to_string();
    assert!(
        e_sing.contains("singular") || e_sing.contains("overlap") || e_sing.contains("1e-10"),
        "expected singular overlap error, got: {e_sing}"
    );

    // 10. Collinear mixed-basis + [hubbard] NSCF remains strictly fail-closed.
    let dummy_rho = dft_physics::data::Array3::from_elem((8, 8, 8), 2.0 / cell.volume_bohr3());
    let e_nscf = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &base,
        },
        &[dummy_rho.clone(), dummy_rho],
        &gamma,
        BandOptions::new(6, 1e-8, BandSolver::Davidson),
        &Serial,
        &mut NoStore,
    )
    .expect_err("collinear mixed-basis +U NSCF must fail closed")
    .to_string();
    assert!(
        e_nscf.contains("collinear")
            || e_nscf.contains("hubbard")
            || e_nscf.contains("unpolarized"),
        "unexpected NSCF rejection: {e_nscf}"
    );
}
