//! Independent end-to-end qualification test suite for PW+AO DFT+U analytic forces (Stage 4a)
//! and frozen-Miller stress (Stage 4b) (#200).
//!
//! Covers the pre-registered local verification matrix in
//! `tests/reference/mixed_basis_hubbard/evidence_plan.md`:
//! 1. Public & direct-call fail-closed active-U guard matrix (`api::solve`, `forces`,
//!    `frozen_stress`, `stress`, `stress_with`, plus stripped-options defense-in-depth).
//! 2. `U = 0` inactive-path numerical regression for forces and frozen-Miller stress
//!    (`Atomic` and `OrthoAtomic`).
//! 3. Two-step (`h` and `h/2`, $O(h^2)$) active-U central FD convergence for BOTH forces
//!    (Hubbard site + non-Hubbard ligand, `Atomic` and `OrthoAtomic`, plus Pulay ablation
//!    and gauge diagnostic) AND frozen-Miller stress (diagonal + shear, `Atomic` and `OrthoAtomic`).
//! 4. Zero-AO (`species_filter = Some(vec![])`) reduction to pure-PW DFT+U:
//!    exact vanishing of Pulay force/stress + pure-PW free-energy and central-FD parity.
//! 5. Rigid translational invariance (`sum_I F_I` vs rigid-translation FD & egg-box bound)
//!    and stress tensor symmetry (`antisymmetric_norm`, `max |sigma - sigma^T|`).
//! 6. 2-rank simulated MPI parity against serial for both forces and frozen-Miller stress
//!    (`Atomic` and `OrthoAtomic`). Real Open MPI (`mpirun -n 2`) is deferred to `dev08`
//!    (`DEFERRED_NO_LOCAL_MPI`); QE 7.6 comparison is `NOT_RUN_LOCAL` (pending approved `dev08` run).

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    ElectronicState, ForceState, Functional, Mixing, ScfOptions, SpeciesPotential, StandardProfile,
    StressState, Verification,
    mixed_basis::{
        StagedHubbardForceOptions, staged_hubbard_forces_for_qualification,
        staged_hubbard_forces_for_qualification_with_options,
        staged_hubbard_stress_for_qualification,
    },
    refscf::{
        api::{self, Derivatives, Request},
        electronic::{Policy, Run},
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        profile::Profile,
    },
    refstart::StartInput,
    stress::{PulayAssessmentMode, frozen_stress, stress, stress_with},
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::{Hartree, erf},
    hubbard::ProjectorKind,
    mixed_basis::{AoEnrichmentMode, MixedBasisConfig},
};
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic norm-conserving UPF with unit-norm `PP_PSWFC` channels (`l <= 2`).
fn synthetic_upf(
    element: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> Pseudopotential {
    let points = 301usize;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            if rv == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * erf(rv / rc) / rv
            }
        })
        .collect();
    let alpha = 1.0 / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|&rv| z * 4.0 * PI * rv * rv * (alpha / PI).powf(1.5) * (-alpha * rv * rv).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.0; betas.len() * betas.len()];
    for (i, (l, w, d)) in betas.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|&rv| rv.powi(*l as i32 + 1) * (-rv * rv / (w * w)).exp())
            .collect();
        beta.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{n}>",
            fmt_arr(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = *d;
    }
    let dij_str = fmt_arr(&dij);
    let np = betas.len();
    let render = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                fmt_arr(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC PR200 INDEPENDENT QUALIFICATION</PP_INFO>
<PP_HEADER generated="synthetic" author="verifier" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{nw}" number_of_proj="{np}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{dij_str}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&local),
            fmt_arr(&rho),
            nw = chis.len()
        )
    };
    let raw: Vec<Vec<f64>> = chis
        .iter()
        .map(|(_, l, _, a)| {
            r.iter()
                .map(|&rv| rv.powi(*l as i32 + 1) * (-a * rv * rv).exp())
                .collect()
        })
        .collect();
    let pp0 = parse_upf(&render(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&render(&normalized)).unwrap()
}

fn metal_upf() -> Pseudopotential {
    synthetic_upf(
        "Tm",
        4.0,
        1.08,
        &[(0, 1.05, 1.8), (2, 1.25, -5.5)],
        &[("4S", 0, 0.0, 0.55), ("3D", 2, 4.0, 1.05)],
    )
}

fn ligand_upf() -> Pseudopotential {
    synthetic_upf(
        "Lg",
        2.0,
        0.98,
        &[(0, 0.95, -9.0)],
        &[("2S", 0, 2.0, 0.85), ("2P", 1, 0.0, 0.78)],
    )
}

/// Independent low-symmetry triclinic cell with one Hubbard d-shell atom and one ligand atom.
fn independent_skewed_cell() -> (Cell, Vec<Atom>) {
    let cell =
        Cell::from_user_rows_bohr([[6.15, 0.32, -0.14], [0.18, 5.90, 0.24], [-0.11, 0.16, 6.30]])
            .unwrap();
    let atoms = vec![
        Atom::new("M", [0.09, 0.11, 0.06]),
        Atom::new("O", [0.54, 0.47, 0.51]),
    ];
    (cell, atoms)
}

fn hubbard_model(u_ha: f64, j_ha: f64, projector: ProjectorKind) -> HubbardModel {
    HubbardModel {
        projector,
        mixing: HubbardMixing::Joint,
        shells: vec![HubbardShell {
            species: "M".into(),
            channel: 1, // 3D (l = 2)
            u_ha,
            j_ha,
        }],
    }
}

fn scf_profile(thresh_ha: f64) -> Profile {
    let mut p = Profile::from_standard_ha(thresh_ha).unwrap();
    p.beta = 0.35;
    p.history = 10;
    p
}

fn aug_grid_dims(cell: &Cell, ecut_aug_ha: f64) -> [usize; 3] {
    let db = PlaneWaveBasis::new(cell, Hartree(4.0 * ecut_aug_ha)).unwrap();
    FftGridSpec::new(&db, &db, None).unwrap().dims()
}

fn make_opts(
    ecut_pw_ha: f64,
    mb_cfg: Option<MixedBasisConfig>,
    hub: Option<HubbardModel>,
    grid_override: Option<[usize; 3]>,
    strain_reference: Option<&Cell>,
    thresh_ha: f64,
) -> ScfOptions {
    ScfOptions {
        functional: Functional::LdaPw,
        start_density: dft_engine::StartDensity::Atomic,
        cutoff_hartree: ecut_pw_ha,
        grid_override,
        strain_reference: strain_reference.map(|c| Box::new(c.clone())),
        bands: Some(8),
        max_iterations: 140,
        energy_tolerance: thresh_ha,
        density_tolerance: (thresh_ha * 100.0).min(1e-10),
        eigen_tolerance: (thresh_ha * 10.0).min(1e-11),
        standard: Some(StandardProfile {
            threshold_ha: thresh_ha,
        }),
        verification: Verification::FixedPoint,
        mixing: Mixing::Pulay {
            beta: 0.35,
            history: 10,
        },
        mixed_basis: mb_cfg.map(Box::new),
        hubbard: hub.map(Box::new),
        ..ScfOptions::default()
    }
}

fn solve_electronic(
    cell: &Cell,
    atoms: &[Atom],
    species: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    kpoints: Vec<KPoint>,
    thresh_ha: f64,
) -> Box<Run> {
    let input = StartInput {
        cell,
        atoms,
        potentials: species,
        options: opts,
    };
    let mut req = Request::new(scf_profile(thresh_ha), kpoints);
    req.policy = Some(Policy::FermiDirac {
        theta_ha: 0.015,
        band_cap: 10,
    });
    let del = api::solve(input, req).expect("SCF must converge");
    let run = Box::new(del.run.into_electronic().expect("expected electronic run"));
    assert!(run.converged, "electronic SCF did not converge");
    run
}

fn displace_atom_cartesian(
    cell: &Cell,
    atoms: &[Atom],
    atom_idx: usize,
    axis: usize,
    delta_bohr: f64,
) -> Vec<Atom> {
    let mut out = atoms.to_vec();
    let mut cart = cell.fractional_to_cartesian_bohr(out[atom_idx].fractional_position);
    cart[axis] += delta_bohr;
    out[atom_idx].fractional_position = cell.cartesian_bohr_to_fractional(cart);
    out
}

fn translate_all_atoms_cartesian(
    cell: &Cell,
    atoms: &[Atom],
    axis: usize,
    delta_bohr: f64,
) -> Vec<Atom> {
    atoms
        .iter()
        .map(|a| {
            let mut cart = cell.fractional_to_cartesian_bohr(a.fractional_position);
            cart[axis] += delta_bohr;
            Atom::new(a.species.clone(), cell.cartesian_bohr_to_fractional(cart))
        })
        .collect()
}

fn strain_cell(cell: &Cell, alpha: usize, beta: usize, eps: f64) -> Cell {
    let a = cell.lattice_columns_bohr();
    let mut strained = a;
    for col in 0..3 {
        strained[alpha][col] += eps * a[beta][col];
    }
    Cell::from_matrix_columns_bohr(strained).unwrap()
}

/// Gate E7: Public & direct-call fail-closed guard matrix for active-U PW+AO states.
#[test]
fn validation_public_and_direct_active_u_guards_fail_closed() {
    let m_pp = metal_upf();
    let o_pp = ligand_upf();
    let (cell, atoms) = independent_skewed_cell();
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.125, -0.175, 0.075],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let mb = MixedBasisConfig::new(4.5);

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.24, 0.04, projector);
        let opts = make_opts(2.0, Some(mb.clone()), Some(hub.clone()), None, None, thresh);

        // 1. Qualified nonmagnetic NC FD symmetry=off PW+AO active-U now succeeds via
        //    public api::solve (forces, stress, forces+stress) with PulayAssessmentMode::Off.
        for (forces_flag, stress_flag, case_name) in [
            (true, false, "api::solve(forces=true)"),
            (false, true, "api::solve(stress=true)"),
            (true, true, "api::solve(forces=true,stress=true)"),
        ] {
            let mut req = Request::new(scf_profile(thresh), kpts.clone());
            req.policy = Some(Policy::FermiDirac {
                theta_ha: 0.015,
                band_cap: 10,
            });
            req.derivatives = Derivatives {
                forces: forces_flag,
                stress: stress_flag,
                deferred: false,
                pulay_assessment: PulayAssessmentMode::Off,
            };
            let del = api::solve(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &opts,
                },
                req,
            )
            .unwrap_or_else(|e| panic!("{label}: qualified {case_name} must succeed: {e}"));
            assert_eq!(del.derivatives.forces.is_some(), forces_flag);
            assert_eq!(del.derivatives.stress.is_some(), stress_flag);
        }

        // 2. Direct library calls on a converged qualified active-U PW+AO state match staged paths,
        //    while CutoffScan, stripped-options, Verification::Off, and pure-PW STILL fail closed!
        let run = solve_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
        let state = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        };

        let f_dir = dft_engine::forces(&state).expect("qualified direct forces must succeed");
        let f_stg = staged_hubbard_forces_for_qualification(&state).expect("staged forces");
        assert_eq!(f_dir.values, f_stg.values);

        let fs_dir = frozen_stress(&state).expect("qualified direct frozen_stress must succeed");
        let sw_dir = stress_with(&state, None, PulayAssessmentMode::Off)
            .expect("qualified direct stress_with(Off) must succeed");
        let s_stg = staged_hubbard_stress_for_qualification(&state).expect("staged stress");
        assert_eq!(fs_dir.values, s_stg.stress.values);
        assert_eq!(sw_dir.values, s_stg.stress.values);

        let s_err = stress(&state)
            .expect_err("CutoffScan direct stress must remain fail-closed on active-U PW+AO");
        assert!(
            s_err.to_string().to_lowercase().contains("hubbard"),
            "{label}: CutoffScan stress error must name hubbard, got: {s_err}"
        );

        // 3. Defense-in-depth: stripping options.hubbard while passing an active-U delivered
        //    Reference state must STILL fail closed on both forces and frozen_stress.
        let mut opts_stripped = opts.clone();
        opts_stripped.hubbard = None;
        let state_stripped = StressState {
            options: &opts_stripped,
            ..state
        };
        let stripped_f_err = dft_engine::forces(&state_stripped)
            .expect_err("forces must fail closed even when options.hubbard is stripped");
        assert!(
            stripped_f_err.to_string().contains("hubbard"),
            "{label}: stripped-options forces unexpected error: {stripped_f_err}"
        );
        let stripped_err = frozen_stress(&state_stripped)
            .expect_err("frozen_stress must fail closed even when options.hubbard is stripped");
        assert!(
            stripped_err.to_string().contains("hubbard"),
            "{label}: stripped-options frozen_stress unexpected error: {stripped_err}"
        );

        // 4. Pure-PW active-U MUST remain strictly fail-closed pending #78/#208.
        let opts_pw = make_opts(2.0, None, Some(hub), None, None, thresh);
        let run_pw = solve_electronic(&cell, &atoms, &species, &opts_pw, kpts.clone(), thresh);
        let state_pw = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_pw,
            electronic: ElectronicState::Reference(&run_pw),
            density_floor: None,
            symmetry: &[],
        };
        assert!(
            dft_engine::forces(&state_pw)
                .expect_err("pure-PW active-U forces must remain fail-closed")
                .to_string()
                .contains("hubbard")
        );
        assert!(
            frozen_stress(&state_pw)
                .expect_err("pure-PW active-U frozen_stress must remain fail-closed")
                .to_string()
                .contains("hubbard")
        );
    }
    println!(
        "VALIDATION[E7 Guards]: PASS (qualified PW+AO public/direct parity + fail-closed CutoffScan, stripped-options, pure-PW)"
    );
}

/// Gate E1: `U = 0` inactive-path numerical regression for forces and frozen-Miller stress.
#[test]
fn validation_u_zero_regression_forces_and_stress() {
    let m_pp = metal_upf();
    let o_pp = ligand_upf();
    let (cell, atoms) = independent_skewed_cell();
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.125, -0.175, 0.075],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let ecut_pw = 2.0;
    let ecut_aug = 4.2;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;

    let opts_plain = make_opts(ecut_pw, Some(mb.clone()), None, Some(dims), None, thresh);
    let run_plain = solve_electronic(&cell, &atoms, &species, &opts_plain, kpts.clone(), thresh);
    let state_plain = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_plain,
        electronic: ElectronicState::Reference(&run_plain),
        density_floor: None,
        symmetry: &[],
    };
    let f_plain = dft_engine::forces(&state_plain).expect("plain forces");
    let s_plain = frozen_stress(&state_plain).expect("plain frozen_stress");

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let opts_u0 = make_opts(
            ecut_pw,
            Some(mb.clone()),
            Some(hubbard_model(0.0, 0.0, projector)),
            Some(dims),
            None,
            thresh,
        );
        let run_u0 = solve_electronic(&cell, &atoms, &species, &opts_u0, kpts.clone(), thresh);
        let state_u0 = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_u0,
            electronic: ElectronicState::Reference(&run_u0),
            density_floor: None,
            symmetry: &[],
        };

        let f_pub = dft_engine::forces(&state_u0).expect("U=0 public forces must succeed");
        let f_stg = staged_hubbard_forces_for_qualification(&state_u0)
            .expect("U=0 staged forces must succeed");
        assert!(!f_stg.hubbard_active);

        let s_pub = frozen_stress(&state_u0).expect("U=0 public frozen_stress must succeed");
        let s_stg = staged_hubbard_stress_for_qualification(&state_u0)
            .expect("U=0 staged stress must succeed");
        assert!(!s_stg.hubbard_active);

        let mut max_df_pub = 0.0_f64;
        let mut max_df_stg = 0.0_f64;
        for i in 0..atoms.len() {
            for a in 0..3 {
                max_df_pub = max_df_pub.max((f_plain.values[i][a] - f_pub.values[i][a]).abs());
                max_df_stg = max_df_stg.max((f_plain.values[i][a] - f_stg.values[i][a]).abs());
            }
        }
        let mut max_ds_pub = 0.0_f64;
        let mut max_ds_stg = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                max_ds_pub = max_ds_pub.max((s_plain.values[a][b] - s_pub.values[a][b]).abs());
                max_ds_stg =
                    max_ds_stg.max((s_plain.values[a][b] - s_stg.stress.values[a][b]).abs());
            }
        }

        println!(
            "VALIDATION[E1 U=0 {label}]: dF_pub={max_df_pub:.3e} dF_stg={max_df_stg:.3e} Ha/Bohr, dS_pub={max_ds_pub:.3e} dS_stg={max_ds_stg:.3e} Ha/Bohr^3"
        );
        assert!(
            max_df_pub < 1e-12,
            "{label}: U=0 public force diff {max_df_pub:e}"
        );
        assert!(
            max_df_stg < 1e-12,
            "{label}: U=0 staged force diff {max_df_stg:e}"
        );
        assert!(
            max_ds_pub < 1e-12,
            "{label}: U=0 public stress diff {max_ds_pub:e}"
        );
        assert!(
            max_ds_stg < 1e-12,
            "{label}: U=0 staged stress diff {max_ds_stg:e}"
        );
    }
}

/// Gates E2 + E5 (Forces): Two-step (`h` and `h/2`, $O(h^2)$) active-U central FD convergence,
/// Pulay `V_U |psi>` activity, gauge stationarity, and rigid translational invariance.
#[test]
fn validation_two_step_fd_forces_and_translation_invariance() {
    let m_pp = metal_upf();
    let o_pp = ligand_upf();
    let (cell, atoms) = independent_skewed_cell();
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.125, -0.175, 0.075],
        weight: 1.0,
    }];
    let thresh = 1e-12;
    let ecut_pw = 1.8;
    let ecut_aug = 5.0;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.24, 0.04, projector); // U_eff = 0.20 Ha
        let opts = make_opts(
            ecut_pw,
            Some(mb.clone()),
            Some(hub.clone()),
            Some(dims),
            None,
            thresh,
        );
        let run0 = solve_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
        let state0 = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run0),
            density_floor: None,
            symmetry: &[],
        };

        let f_full = staged_hubbard_forces_for_qualification(&state0)
            .expect("staged active-U forces must succeed");
        let f_no_pulay = staged_hubbard_forces_for_qualification_with_options(
            &state0,
            StagedHubbardForceOptions {
                include_hubbard_pulay: false,
                evaluate_gauge_diagnostic: false,
            },
        )
        .expect("ablation forces must succeed");

        assert!(f_full.hubbard_active);
        assert!(
            f_full.gauge.total_residual.max_chi_dag_r_norm < 1e-8,
            "{label}: full residual ||chi^dag r|| too large: {:e}",
            f_full.gauge.total_residual.max_chi_dag_r_norm
        );
        assert!(
            f_full.gauge.total_residual.max_skew_gauge_leakage < 1e-8,
            "{label}: full residual skew gauge leakage too large: {:e}",
            f_full.gauge.total_residual.max_skew_gauge_leakage
        );
        assert!(
            f_full.gauge.ks_only_residual.max_chi_dag_r_norm > 1e-3,
            "{label}: KS-only residual must break chi^dag r = 0, got {:e}",
            f_full.gauge.ks_only_residual.max_chi_dag_r_norm
        );

        // Verify ligand Hubbard projector force behavior: zero for Atomic, strictly nonzero for OrthoAtomic.
        let lig_proj_norm = f_full.hubbard_projector[1]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        if projector == ProjectorKind::Atomic {
            assert_eq!(
                lig_proj_norm, 0.0,
                "Atomic ligand projector force must be 0"
            );
        } else {
            assert!(
                lig_proj_norm > 1e-5,
                "OrthoAtomic ligand Loewdin force must be nonzero, got {lig_proj_norm:e}"
            );
        }

        // Two-step central FD (h = 2e-3, h/2 = 1e-3 Bohr) on Hubbard site (atom 0, x) and ligand (atom 1, y).
        let (h1, h2) = (2e-3_f64, 1e-3_f64);
        for (atom_idx, axis, tag) in [(0usize, 0usize, "site0_x"), (1usize, 1usize, "lig1_y")] {
            let mut errs = [0.0_f64; 2];
            let mut f_fd_fine = 0.0_f64;
            for (k_step, &h) in [h1, h2].iter().enumerate() {
                let atoms_p = displace_atom_cartesian(&cell, &atoms, atom_idx, axis, h);
                let atoms_m = displace_atom_cartesian(&cell, &atoms, atom_idx, axis, -h);
                let run_p =
                    solve_electronic(&cell, &atoms_p, &species, &opts, kpts.clone(), thresh);
                let run_m =
                    solve_electronic(&cell, &atoms_m, &species, &opts, kpts.clone(), thresh);
                let f_fd = -(run_p.thermodynamics.free_energy_ha
                    - run_m.thermodynamics.free_energy_ha)
                    / (2.0 * h);
                if k_step == 1 {
                    f_fd_fine = f_fd;
                }
                errs[k_step] = (f_full.values[atom_idx][axis] - f_fd).abs();
            }
            let ratio = errs[0] / errs[1].max(1e-16);
            let ablation_err = (f_no_pulay.values[atom_idx][axis] - f_fd_fine).abs();
            println!(
                "VALIDATION[E2 Force {label} {tag}]: F_an={:+.10} err(2e-3)={:.3e} err(1e-3)={:.3e} ratio={:.2} no_pulay_err={:.3e} ||chi^H r||={:.2e}",
                f_full.values[atom_idx][axis],
                errs[0],
                errs[1],
                ratio,
                ablation_err,
                f_full.gauge.total_residual.max_chi_dag_r_norm
            );
            assert!(
                errs[1] < 1e-6,
                "{label} {tag}: force FD error {:.3e} >= 1e-6 Ha/Bohr",
                errs[1]
            );
            assert!(
                (3.2..=4.8).contains(&ratio) || errs[1] < 1e-8,
                "{label} {tag}: force FD not O(h^2): ratio={ratio:.3}, errs={errs:?}"
            );
            assert!(
                ablation_err > 10.0 * errs[1] && ablation_err > 1e-6,
                "{label} {tag}: removing Hubbard Pulay did not break FD agreement (ablation={ablation_err:e}, full={:e})",
                errs[1]
            );
        }

        // Rigid translation invariance: compare analytic sum_I F_I against rigid-translation FD
        // (separating exact analytic invariance from finite FFT-grid egg-box ripple).
        let h_tr = 1e-3_f64;
        let mut max_net_abs = 0.0_f64;
        let mut max_net_fd_err = 0.0_f64;
        for axis in 0..3 {
            let atoms_p = translate_all_atoms_cartesian(&cell, &atoms, axis, h_tr);
            let atoms_m = translate_all_atoms_cartesian(&cell, &atoms, axis, -h_tr);
            let run_p = solve_electronic(&cell, &atoms_p, &species, &opts, kpts.clone(), thresh);
            let run_m = solve_electronic(&cell, &atoms_m, &species, &opts, kpts.clone(), thresh);
            let net_fd = -(run_p.thermodynamics.free_energy_ha
                - run_m.thermodynamics.free_energy_ha)
                / (2.0 * h_tr);
            max_net_abs = max_net_abs.max(f_full.net_force[axis].abs());
            max_net_fd_err = max_net_fd_err.max((f_full.net_force[axis] - net_fd).abs());
        }
        println!(
            "VALIDATION[E5 Translation {label}]: max|sum F_I|={max_net_abs:.3e} Ha/Bohr (coarse-grid egg-box), max|sum F_I - FD_rigid|={max_net_fd_err:.3e} Ha/Bohr, lig_proj_norm={lig_proj_norm:.3e}"
        );
        assert!(
            max_net_fd_err < 1e-6,
            "{label}: rigid translation analytic vs FD mismatch {max_net_fd_err:e}"
        );
    }

    // Dedicated Newton's 3rd law check on a resolved FFT grid (eliminating coarse-grid V_xc egg-box
    // ripple) comparing non-Hubbard baseline vs Atomic & OrthoAtomic active-U.
    let fine_dims = [dims[0] * 2, dims[1] * 2, dims[2] * 2];
    let opts_plain_fine = make_opts(
        ecut_pw,
        Some(mb.clone()),
        None,
        Some(fine_dims),
        None,
        thresh,
    );
    let run_plain_fine = solve_electronic(
        &cell,
        &atoms,
        &species,
        &opts_plain_fine,
        kpts.clone(),
        thresh,
    );
    let f_plain_fine = dft_engine::forces(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_plain_fine,
        electronic: ElectronicState::Reference(&run_plain_fine),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();
    let max_net_plain = f_plain_fine
        .net_force
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    println!(
        "VALIDATION[E5 Newton3rd fine_grid={fine_dims:?} no-hubbard]: max|sum F_I|={max_net_plain:.3e} Ha/Bohr"
    );

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.24, 0.04, projector);
        let opts_fine = make_opts(
            ecut_pw,
            Some(mb.clone()),
            Some(hub),
            Some(fine_dims),
            None,
            thresh,
        );
        let run_fine = solve_electronic(&cell, &atoms, &species, &opts_fine, kpts.clone(), thresh);
        let state_fine = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_fine,
            electronic: ElectronicState::Reference(&run_fine),
            density_floor: None,
            symmetry: &[],
        };
        let f_fine = staged_hubbard_forces_for_qualification(&state_fine)
            .expect("fine-grid staged active-U forces must succeed");
        let max_net_fine = f_fine
            .net_force
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        println!(
            "VALIDATION[E5 Newton3rd fine_grid={fine_dims:?} {label}]: max|sum F_I|={max_net_fine:.3e} Ha/Bohr"
        );
        assert!(
            max_net_fine < 1e-5,
            "{label}: fine-grid Newton's 3rd law |sum F_I| = {max_net_fine:e}"
        );
    }
}

/// Gates E3 + E5 (Stress): Two-step (`h` and `h/2`, $O(h^2)$) active-U frozen-Miller strain FD
/// convergence (diagonal & shear) and stress tensor symmetry for `Atomic` & `OrthoAtomic`.
#[test]
fn validation_two_step_fd_frozen_miller_stress_and_symmetry() {
    let m_pp = metal_upf();
    let o_pp = ligand_upf();
    let (cell, atoms) = independent_skewed_cell();
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.125, -0.175, 0.075],
        weight: 1.0,
    }];
    let thresh = 1e-12;
    let ecut_pw = 1.8;
    let ecut_aug = 5.0;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let vol = cell.volume_bohr3();
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.24, 0.04, projector);
        let opts0 = make_opts(
            ecut_pw,
            Some(mb.clone()),
            Some(hub.clone()),
            Some(dims),
            None,
            thresh,
        );
        let run0 = solve_electronic(&cell, &atoms, &species, &opts0, kpts.clone(), thresh);
        let state0 = StressState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts0,
            electronic: ElectronicState::Reference(&run0),
            density_floor: None,
            symmetry: &[],
        };
        let staged = staged_hubbard_stress_for_qualification(&state0)
            .expect("staged frozen-Miller active-U stress must succeed");
        assert!(staged.hubbard_active);
        assert!(
            staged.gauge_max_chi_dag_r_comp_norm < 1e-8,
            "{label}: stress gauge residual {:e} >= 1e-8",
            staged.gauge_max_chi_dag_r_comp_norm
        );

        // Stress tensor symmetry check (Gate E5).
        let mut max_asym = 0.0_f64;
        let mut max_hub_asym = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                max_asym =
                    max_asym.max((staged.stress.values[a][b] - staged.stress.values[b][a]).abs());
                max_hub_asym = max_hub_asym.max(
                    (staged.hubbard_projector_stress[a][b] - staged.hubbard_projector_stress[b][a])
                        .abs(),
                );
            }
        }
        println!(
            "VALIDATION[E5 Stress Symmetry {label}]: antisym_norm={:.3e} max|S-S^T|={max_asym:.3e} max|S_hub-S_hub^T|={max_hub_asym:.3e} gauge={:.2e}",
            staged.stress.antisymmetric_norm, staged.gauge_max_chi_dag_r_comp_norm
        );
        assert!(
            staged.stress.antisymmetric_norm < 1e-11,
            "{label}: antisymmetric_norm {:e} >= 1e-11",
            staged.stress.antisymmetric_norm
        );
        assert!(max_asym < 1e-12, "{label}: stress asymmetry {max_asym:e}");
        assert!(
            max_hub_asym < 1e-12,
            "{label}: Hubbard projector stress asymmetry {max_hub_asym:e}"
        );

        // Two-step frozen-Miller strain FD at eps1 = 4e-4, eps2 = 2e-4 (clearly above SCF noise floor
        // so O(eps^2) ratio ~= 4 is cleanly resolved) for diagonal (0,0) and shear (0,1).
        let opts_strained = make_opts(
            ecut_pw,
            Some(mb.clone()),
            Some(hub),
            Some(dims),
            Some(&cell),
            thresh,
        );
        let (e1, e2) = (4e-4_f64, 2e-4_f64);
        for (a, b, tag) in [(0usize, 0usize, "diag_xx"), (0usize, 1usize, "shear_xy")] {
            let mut errs = [0.0_f64; 2];
            for (k_step, &eps) in [e1, e2].iter().enumerate() {
                let cp = strain_cell(&cell, a, b, eps);
                let cm = strain_cell(&cell, a, b, -eps);
                let rp =
                    solve_electronic(&cp, &atoms, &species, &opts_strained, kpts.clone(), thresh);
                let rm =
                    solve_electronic(&cm, &atoms, &species, &opts_strained, kpts.clone(), thresh);
                let s_fd = (rp.thermodynamics.free_energy_ha - rm.thermodynamics.free_energy_ha)
                    / (2.0 * eps * vol);
                errs[k_step] = (staged.stress.values[a][b] - s_fd).abs();
            }
            let ratio = errs[0] / errs[1].max(1e-16);
            println!(
                "VALIDATION[E3 Stress {label} {tag}]: S_an={:+.10} err(4e-4)={:.3e} err(2e-4)={:.3e} ratio={:.2}",
                staged.stress.values[a][b], errs[0], errs[1], ratio
            );
            assert!(
                errs[1] < 1e-7,
                "{label} {tag}: stress FD error {:.3e} >= 1e-7 Ha/Bohr^3",
                errs[1]
            );
            assert!(
                (3.2..=4.8).contains(&ratio) || errs[1] < 1e-8,
                "{label} {tag}: stress FD not O(eps^2): ratio={ratio:.3}, errs={errs:?}"
            );
        }
    }
}

/// Gate E4: Zero-AO (`species_filter = Some(vec![])`) reduction to pure-PW DFT+U derivatives.
#[test]
fn validation_zero_ao_reduction_to_pure_pw_hubbard() {
    let m_pp = metal_upf();
    let o_pp = ligand_upf();
    let (cell, atoms) = independent_skewed_cell();
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.125, -0.175, 0.075],
        weight: 1.0,
    }];
    let thresh = 1e-12;
    let ecut_pw = 3.0;
    // Choose ecut_aug slightly above ecut_pw so MixedBasisConfig::validate succeeds while
    // the discrete plane-wave sphere G_aug(k) equals G_pw(k) identically!
    let ecut_aug = 3.0001;
    let b_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), kpts[0].fractional).unwrap();
    let b_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), kpts[0].fractional).unwrap();
    assert_eq!(
        b_pw.momenta().len(),
        b_aug.momenta().len(),
        "zero-AO bridge requires identical discrete PW and aug G-spheres"
    );
    let dims = aug_grid_dims(&cell, ecut_aug);
    let vol = cell.volume_bohr3();

    let mut mb_zero = MixedBasisConfig::new(ecut_aug);
    mb_zero.enrichment = AoEnrichmentMode::Pswfc;
    mb_zero.species_filter = Some(Vec::new());

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.24, 0.04, projector);
        let opts_zero = make_opts(
            ecut_pw,
            Some(mb_zero.clone()),
            Some(hub.clone()),
            Some(dims),
            None,
            thresh,
        );
        let opts_pw = make_opts(ecut_pw, None, Some(hub.clone()), Some(dims), None, thresh);

        let run_zero = solve_electronic(&cell, &atoms, &species, &opts_zero, kpts.clone(), thresh);
        let run_pw = solve_electronic(&cell, &atoms, &species, &opts_pw, kpts.clone(), thresh);
        let df_free =
            (run_zero.thermodynamics.free_energy_ha - run_pw.thermodynamics.free_energy_ha).abs();
        assert!(
            df_free < 1e-10,
            "{label}: zero-AO vs pure-PW free energy mismatch {df_free:e}"
        );

        let state_zero = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_zero,
            electronic: ElectronicState::Reference(&run_zero),
            density_floor: None,
            symmetry: &[],
        };
        let f_zero = staged_hubbard_forces_for_qualification(&state_zero)
            .expect("zero-AO staged forces must succeed");
        let s_zero = staged_hubbard_stress_for_qualification(&state_zero)
            .expect("zero-AO staged stress must succeed");

        // 1. Exact vanishing of PW+AO Pulay force and stress when N_AO = 0.
        let max_pulay_f = f_zero
            .pulay
            .iter()
            .flatten()
            .chain(f_zero.pulay_hubbard.iter().flatten())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let pulay_s_tensor = s_zero
            .stress
            .terms
            .iter()
            .find(|(name, _)| *name == "pulay")
            .map(|(_, t)| *t)
            .expect("pulay stress term missing");
        let max_pulay_s = pulay_s_tensor
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_pulay_f < 1e-14,
            "{label}: zero-AO Pulay force must vanish, got {max_pulay_f:e}"
        );
        assert!(
            max_pulay_s < 1e-14,
            "{label}: zero-AO Pulay stress must vanish, got {max_pulay_s:e}"
        );

        // 2. Compare zero-AO analytic force & frozen-Miller stress directly against pure-PW central FD!
        let h_f = 1e-3_f64;
        let atoms_p = displace_atom_cartesian(&cell, &atoms, 0, 0, h_f);
        let atoms_m = displace_atom_cartesian(&cell, &atoms, 0, 0, -h_f);
        let pw_fp = solve_electronic(&cell, &atoms_p, &species, &opts_pw, kpts.clone(), thresh);
        let pw_fm = solve_electronic(&cell, &atoms_m, &species, &opts_pw, kpts.clone(), thresh);
        let f_pw_fd = -(pw_fp.thermodynamics.free_energy_ha - pw_fm.thermodynamics.free_energy_ha)
            / (2.0 * h_f);
        let err_f_pw = (f_zero.values[0][0] - f_pw_fd).abs();

        let opts_pw_str = make_opts(ecut_pw, None, Some(hub), Some(dims), Some(&cell), thresh);
        let eps = 1e-4_f64;
        let cp = strain_cell(&cell, 0, 1, eps);
        let cm = strain_cell(&cell, 0, 1, -eps);
        let pw_sp = solve_electronic(&cp, &atoms, &species, &opts_pw_str, kpts.clone(), thresh);
        let pw_sm = solve_electronic(&cm, &atoms, &species, &opts_pw_str, kpts.clone(), thresh);
        let s_pw_fd = (pw_sp.thermodynamics.free_energy_ha - pw_sm.thermodynamics.free_energy_ha)
            / (2.0 * eps * vol);
        let err_s_pw = (s_zero.stress.values[0][1] - s_pw_fd).abs();

        println!(
            "VALIDATION[E4 Zero-AO {label}]: dF_free={df_free:.2e} max_pulay_F={max_pulay_f:.1e} max_pulay_S={max_pulay_s:.1e} |F_zeroAO - FD_PW|={err_f_pw:.3e} |S_zeroAO - FD_PW|={err_s_pw:.3e}"
        );
        assert!(
            err_f_pw < 1e-6,
            "{label}: zero-AO force vs pure-PW FD mismatch {err_f_pw:e}"
        );
        assert!(
            err_s_pw < 1e-7,
            "{label}: zero-AO stress vs pure-PW FD mismatch {err_s_pw:e}"
        );
    }
}

/// Gate E6 (Simulated MPI): 2-rank simulated MPI parity against serial for both active-U forces
/// and frozen-Miller stress (`Atomic` and `OrthoAtomic`).
/// Note: Local macOS host has no Open MPI toolchain (`mpirun`/`mpicc` absent); real Open MPI
/// `np=1` vs `np=2` parity is tracked as `DEFERRED_NO_LOCAL_MPI` for `dev08`.
#[test]
fn validation_simulated_mpi_two_rank_parity_forces_and_stress() {
    let m_pp = metal_upf();
    let o_pp = ligand_upf();
    let (cell, atoms) = independent_skewed_cell();
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.125, -0.175, 0.075],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let ecut_pw = 2.2;
    let ecut_aug = 4.4;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.24, 0.04, projector);
        let opts = make_opts(
            ecut_pw,
            Some(mb.clone()),
            Some(hub),
            Some(dims),
            None,
            thresh,
        );
        let run_serial = solve_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
        let state_serial = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run_serial),
            density_floor: None,
            symmetry: &[],
        };
        let f_serial = staged_hubbard_forces_for_qualification(&state_serial).unwrap();
        let s_serial = staged_hubbard_stress_for_qualification(&state_serial).unwrap();

        let mpi_out = dft_mpi::simulate(2, |comm| {
            dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
            let f_res = staged_hubbard_forces_for_qualification(&state_serial).unwrap();
            let s_res = staged_hubbard_stress_for_qualification(&state_serial).unwrap();
            dft_engine::parallel::set_communicator(None);
            (f_res, s_res)
        });

        let mut max_df = 0.0_f64;
        let mut max_ds = 0.0_f64;
        for (rank, (f_r, s_r)) in mpi_out.iter().enumerate() {
            for i in 0..atoms.len() {
                for a in 0..3 {
                    let df = (f_r.values[i][a] - f_serial.values[i][a]).abs();
                    max_df = max_df.max(df);
                    assert!(
                        df < 1e-11,
                        "{label} rank={rank} force parity failed: {df:e}"
                    );
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let ds = (s_r.stress.values[a][b] - s_serial.stress.values[a][b]).abs();
                    max_ds = max_ds.max(ds);
                    assert!(
                        ds < 1e-11,
                        "{label} rank={rank} stress parity failed: {ds:e}"
                    );
                }
            }
        }
        println!(
            "VALIDATION[E6 SimMPI np=2 {label}]: max_dF={max_df:.3e} Ha/Bohr, max_dS={max_ds:.3e} Ha/Bohr^3 (real Open MPI: DEFERRED_NO_LOCAL_MPI; QE 7.6: NOT_RUN_LOCAL)"
        );
    }
}
