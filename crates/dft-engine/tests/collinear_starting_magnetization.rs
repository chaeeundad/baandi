#![cfg(feature = "strict-oracle")]
//! WP-1 (`DEF-BAANDI-002`) engine regression: verifies that
//! `ScfOptions::starting_magnetization` is honored by the strict-oracle
//! collinear Fermi-Dirac driver (`CollinearProblem`) in BOTH `initial_density()`
//! AND the first SCF iteration (`max_iterations = 1`), for ferromagnetic and
//! antiferromagnetic starts, and fails cleanly when `PP_RHOATOM` is missing or
//! a start channel is empty.

use dft_engine::{
    Functional, Mixing, ScfOptions, SpeciesPotential,
    collinear::{CollinearProblem, SpinSector},
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{occupations::Constraint, spin::SpinDensity};
use dft_upf::Pseudopotential;
use std::f64::consts::PI;

fn synthetic_pbe_upf(element: &str, z: f64, with_rhoatom: bool) -> Pseudopotential {
    let n = 401usize;
    let dr = 0.025_f64;
    let r: Vec<f64> = (0..n).map(|i| i as f64 * dr).collect();
    let rab = vec![dr; n];
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| -2.0 * z / (rv * rv + 1.0).sqrt())
        .collect();
    let beta: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv).exp()).collect();
    let sigma = 1.1_f64;
    let norm = 4.0 * z / (PI.sqrt() * sigma.powi(3));
    let rhoatom: Vec<f64> = if with_rhoatom {
        r.iter()
            .map(|&rv| norm * rv * rv * (-(rv / sigma).powi(2)).exp())
            .collect()
    } else {
        vec![0.0; n]
    };
    let fmt = |vals: &[f64]| -> String {
        vals.iter()
            .map(|v| format!("{v:.15e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC WP1 TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="PBE"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="0" l_max_rho="0"
l_local="-1" mesh_size="{n}" number_of_wfc="0" number_of_proj="1"/>
<PP_MESH dx="{dr}" mesh="{n}" xmin="0" rmax="10" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL><PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="10" cutoff_radius_index="{n}">{}</PP_BETA.1><PP_DIJ>1.0</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        fmt(&r),
        fmt(&rab),
        fmt(&local),
        fmt(&beta),
        fmt(&rhoatom),
    );
    dft_upf::parse_upf(&xml).unwrap()
}

fn free_moment_options(
    starting_magnetization: Option<Vec<(String, f64)>>,
    max_iterations: usize,
) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 4.0,
        functional: Functional::Pbe,
        max_iterations,
        starting_magnetization: starting_magnetization.map(Box::new),
        ..ScfOptions::strict_reference()
    }
}

#[test]
fn oracle_collinear_free_moment_pbe_reflects_starting_magnetization_in_first_scf_state() {
    let cell =
        Cell::from_user_rows_bohr([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]).unwrap();
    let pp = synthetic_pbe_upf("Fe", 4.0, true);
    let atoms = [Atom::new("Fe", [0.0, 0.0, 0.0])];
    let potentials = [SpeciesPotential {
        label: "Fe",
        potential: &pp,
    }];
    let kpoints = [KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let sector = SpinSector {
        n_up: 2,
        n_down: 2,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    };

    // 1. Check initial_density() reflects +0.5, -0.5, and 0.0 before SCF runs.
    let run_one_iter = |mu: f64| {
        let opts = free_moment_options(Some(vec![("Fe".into(), mu)]), 1);
        let problem = CollinearProblem::new_fermi_dirac(
            &cell,
            &atoms,
            &potentials,
            opts,
            &kpoints,
            sector.clone(),
            0.01,
            Constraint::Total,
            12,
        )
        .unwrap();
        let init = problem.initial_density().unwrap();
        let dv = cell.volume_bohr3() / init[0].len() as f64;
        let init_n = (init[0].sum() + init[1].sum()) * dv;
        let init_m = (init[0].sum() - init[1].sum()) * dv;
        assert!(
            (init_n - 4.0).abs() < 1e-11,
            "initial charge {init_n} != 4.0"
        );
        assert!(
            (init_m - 4.0 * mu).abs() < 1e-3,
            "initial moment {init_m} != {}",
            4.0 * mu
        );
        let res = problem.run().unwrap();
        let SpinDensity::Collinear {
            channels: [up, down],
            ..
        } = &res.density
        else {
            panic!("expected collinear spin density");
        };
        let iter1_m = (up.sum() - down.sum()) * dv;
        let iter1_spin_l2: f64 = up
            .iter()
            .zip(down.iter())
            .map(|(&u, &d)| (u - d).powi(2))
            .sum::<f64>()
            .sqrt();
        (init, up.clone(), down.clone(), iter1_m, iter1_spin_l2)
    };

    let (_, up_pos, dn_pos, m_pos, l2_pos) = run_one_iter(0.5);
    let (_, up_neg, dn_neg, m_neg, l2_neg) = run_one_iter(-0.5);
    let (_, _, _, m_zero, l2_zero) = run_one_iter(0.0);

    // Opposite starting_magnetization MUST produce opposite-sign first-SCF spin densities!
    assert!(
        l2_pos > 1e-3 && l2_neg > 1e-3,
        "first SCF state must be spin-polarized: l2_pos={l2_pos:.3e}, l2_neg={l2_neg:.3e}"
    );
    assert!(
        l2_zero < 1e-12 && m_zero.abs() < 1e-12,
        "mu=0 control must stay unpolarized: m_zero={m_zero:.3e}, l2_zero={l2_zero:.3e}"
    );
    assert!(
        (m_pos + m_neg).abs() < 1e-9,
        "opposite starts must give opposite moments: m_pos={m_pos:.6e}, m_neg={m_neg:.6e}"
    );
    let sym_err: f64 = up_pos
        .iter()
        .zip(dn_pos.iter())
        .zip(up_neg.iter().zip(dn_neg.iter()))
        .map(|((&u1, &d1), (&u2, &d2))| ((u1 - d1) + (u2 - d2)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        sym_err < 1e-9,
        "first SCF spin density m(+0.5) + m(-0.5) max err = {sym_err:.3e}"
    );
}

#[test]
fn oracle_collinear_afm_starting_magnetization_breaks_local_symmetry_with_zero_net_moment() {
    let cell =
        Cell::from_user_rows_bohr([[9.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let pp1 = synthetic_pbe_upf("Fe", 3.0, true);
    let pp2 = synthetic_pbe_upf("Fe", 3.0, true);
    let atoms = [
        Atom::new("Fe1", [0.0, 0.0, 0.0]),
        Atom::new("Fe2", [0.5, 0.0, 0.0]),
    ];
    let potentials = [
        SpeciesPotential {
            label: "Fe1",
            potential: &pp1,
        },
        SpeciesPotential {
            label: "Fe2",
            potential: &pp2,
        },
    ];
    let kpoints = [KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let sector = SpinSector {
        n_up: 3,
        n_down: 3,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    };

    let problem = CollinearProblem::new_fermi_dirac(
        &cell,
        &atoms,
        &potentials,
        free_moment_options(Some(vec![("Fe1".into(), 0.6), ("Fe2".into(), -0.6)]), 1),
        &kpoints,
        sector.clone(),
        0.01,
        Constraint::Total,
        8,
    )
    .unwrap();
    let init = problem.initial_density().unwrap();
    let dv = cell.volume_bohr3() / init[0].len() as f64;
    let init_net_m = (init[0].sum() - init[1].sum()) * dv;
    let init_abs_m: f64 = init[0]
        .iter()
        .zip(init[1].iter())
        .map(|(&u, &d)| (u - d).abs())
        .sum::<f64>()
        * dv;
    assert!(
        init_net_m.abs() < 1e-10,
        "AFM net moment must be 0, got {init_net_m:.3e}"
    );
    assert!(
        init_abs_m > 1.0,
        "AFM local |m(r)| integral must be large, got {init_abs_m:.3e}"
    );

    let res = problem.run().unwrap();
    let SpinDensity::Collinear {
        channels: [up, down],
        ..
    } = &res.density
    else {
        panic!("expected collinear spin density");
    };
    let iter1_abs_m: f64 = up
        .iter()
        .zip(down.iter())
        .map(|(&u, &d)| (u - d).abs())
        .sum::<f64>()
        * dv;
    assert!(
        iter1_abs_m > 1e-3,
        "AFM local spin polarization must survive into iteration 1: {iter1_abs_m:.3e}"
    );
}

#[test]
fn oracle_collinear_starting_magnetization_rejects_missing_rhoatom_and_empty_channel() {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let kpoints = [KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let sector = SpinSector {
        n_up: 2,
        n_down: 2,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    };

    // Missing PP_RHOATOM.
    let pp_no_rho = synthetic_pbe_upf("Fe", 4.0, false);
    let err = CollinearProblem::new_fermi_dirac(
        &cell,
        &[Atom::new("Fe", [0.0, 0.0, 0.0])],
        &[SpeciesPotential {
            label: "Fe",
            potential: &pp_no_rho,
        }],
        free_moment_options(Some(vec![("Fe".into(), 0.5)]), 1),
        &kpoints,
        sector.clone(),
        0.01,
        Constraint::Total,
        6,
    )
    .err()
    .expect("missing PP_RHOATOM must fail");
    assert!(err.to_string().contains("PP_RHOATOM"), "{err}");

    // Impossible target moment (> electrons) -> negative minority target -> empty channel error.
    let pp_rho = synthetic_pbe_upf("Fe", 4.0, true);
    let prob_empty = CollinearProblem::new_fermi_dirac(
        &cell,
        &[Atom::new("Fe", [0.0, 0.0, 0.0])],
        &[SpeciesPotential {
            label: "Fe",
            potential: &pp_rho,
        }],
        free_moment_options(Some(vec![("Fe".into(), 0.5)]), 1),
        &kpoints,
        sector.clone(),
        0.01,
        Constraint::FixedMoment(4.5),
        6,
    )
    .unwrap();
    let err = prob_empty
        .initial_density()
        .expect_err("target moment > electrons must fail with empty channel");
    assert!(err.to_string().contains("empty start channel"), "{err}");
}

#[test]
fn oracle_collinear_free_moment_coupled_mixing_converges_for_pulay_and_kerker() {
    let cell =
        Cell::from_user_rows_bohr([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]).unwrap();
    let pp = synthetic_pbe_upf("Fe", 4.0, true);
    let atoms = [Atom::new("Fe", [0.0, 0.0, 0.0])];
    let potentials = [SpeciesPotential {
        label: "Fe",
        potential: &pp,
    }];
    let kpoints = [KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let sector = SpinSector {
        n_up: 2,
        n_down: 2,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    };

    let mut energies = Vec::new();
    for mixing in [
        Mixing::Pulay {
            beta: 0.4,
            history: 6,
        },
        Mixing::KerkerPulay {
            beta: 0.4,
            history: 6,
            q0_inverse_bohr: 0.8,
        },
    ] {
        let mut opts = free_moment_options(Some(vec![("Fe".into(), 0.5)]), 60);
        opts.mixing = mixing.clone();
        let res = CollinearProblem::new_fermi_dirac(
            &cell,
            &atoms,
            &potentials,
            opts,
            &kpoints,
            sector.clone(),
            0.01,
            Constraint::Total,
            10,
        )
        .unwrap()
        .run()
        .unwrap();
        assert!(res.converged, "mixing {mixing:?} failed to converge");
        let f = res.thermodynamics.expect("thermodynamics").free_energy_ha;
        energies.push((f, res.moment_mu_b));
    }
    assert!(
        (energies[0].0 - energies[1].0).abs() < 1e-7,
        "Pulay vs KerkerPulay free energy mismatch: {energies:?}"
    );
    assert!(
        (energies[0].1 - energies[1].1).abs() < 1e-6,
        "Pulay vs KerkerPulay moment mismatch: {energies:?}"
    );
}
