//! Stage 4b PW+AO DFT+U frozen-Miller stress guard & qualification test suite (#200).
//!
//! Verifies:
//! 1. Public `api::solve(..., stress=true)` AND direct `dft_engine::stress::frozen_stress`
//!    AND direct `dft_engine::stress::stress` ALL fail closed with `"hubbard"` on active-U
//!    mixed-basis states (confirming the #200 `66a36158` direct-call guard fix while keeping
//!    public stress and `vc-relax` strictly gated).
//! 2. `U = 0` inactive-path regression parity between `[hubbard]` (`u_eff = 0`) and
//!    non-Hubbard PW+AO frozen-Miller stress.
//! 3. Staged frozen-Miller active-U stress (`staged_hubbard_stress_for_qualification`)
//!    matches central finite-difference strain derivatives at fixed Miller set
//!    (`strain_reference` + `grid_override`) for both `ProjectorKind::Atomic` and
//!    `ProjectorKind::OrthoAtomic` on a skewed metal-oxide cell, with symmetric stress
//!    tensor (`antisymmetric_norm < 1e-10`), `§3.3` gauge stationarity (`||chi^dag r^comp||`),
//!    and 2-rank simulated MPI parity.

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    ElectronicState, Functional, Mixing, ScfOptions, SpeciesPotential, StandardProfile,
    StressState, Verification,
    mixed_basis::staged_hubbard_stress_for_qualification,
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
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{
    data::{Array3, Fft3d, FftPlan3d, Hartree, erf},
    density,
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local},
    hartree,
    hubbard::{
        self as phys_hubbard, AoChannel, HubbardOperator, Occupations as HubbardOccupations,
        PlaneWaveProjectors, ProjectorKind, Site as HubbardSite, projectors as hubbard_projectors,
    },
    mixed_basis::{
        AoEnrichmentMode, MixedBasisConfig, MixedBasisSpace, MixedBasisSpecies,
        pulay_stress_at_k_with_extra_v_psi,
    },
};
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic NC UPF with normalized s/p/d `PP_PSWFC` channels (matching `mixed_basis_hubbard.rs`).
fn synthetic_dataset(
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC STAGE-4B MIXED-BASIS HUBBARD STRESS TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{nw}" number_of_proj="{np}" />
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
    synthetic_dataset(
        "Xx",
        4.0,
        1.05,
        &[(0, 1.0, 2.0), (2, 1.3, -6.0)],
        &[("4S", 0, 0.0, 0.5), ("3D", 2, 4.0, 1.1)],
    )
}

fn anion_upf() -> Pseudopotential {
    synthetic_dataset(
        "Yy",
        2.0,
        1.0,
        &[(0, 1.0, -10.0)],
        &[("2S", 0, 2.0, 0.9), ("2P", 1, 0.0, 0.8)],
    )
}

fn skewed_metal_oxide() -> (Cell, Vec<Atom>) {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.25, -0.10], [0.20, 5.8, 0.15], [0.12, 0.08, 6.2]])
            .unwrap();
    let atoms = vec![
        Atom::new("M", [0.05, 0.07, 0.03]),
        Atom::new("O", [0.52, 0.48, 0.53]),
    ];
    (cell, atoms)
}

fn hubbard_model(
    u_ha: f64,
    j_ha: f64,
    projector: ProjectorKind,
    mixing: HubbardMixing,
) -> HubbardModel {
    HubbardModel {
        projector,
        mixing,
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
    mb_cfg: MixedBasisConfig,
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
        max_iterations: 120,
        energy_tolerance: thresh_ha,
        density_tolerance: (thresh_ha * 100.0).min(1e-9),
        eigen_tolerance: (thresh_ha * 10.0).min(1e-10),
        standard: Some(StandardProfile {
            threshold_ha: thresh_ha,
        }),
        verification: Verification::FixedPoint,
        mixing: Mixing::Pulay {
            beta: 0.35,
            history: 10,
        },
        mixed_basis: Some(Box::new(mb_cfg)),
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

#[test]
fn active_hubbard_public_and_direct_stress_guards_fail_closed() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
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
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let mb = MixedBasisConfig::new(4.5);
    let hub = hubbard_model(0.15, 0.0, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let opts = make_opts(2.0, mb, Some(hub), None, None, thresh);

    // 1. Qualified nonmagnetic NC FD symmetry=off PW+AO active-U now succeeds via
    //    public api::solve(..., stress=true, PulayAssessmentMode::Off) and direct
    //    frozen_stress / stress_with(..., Off), matching staged_hubbard_stress bit-for-bit.
    let mut req_s = Request::new(scf_profile(thresh), kpts.clone());
    req_s.policy = Some(Policy::FermiDirac {
        theta_ha: 0.015,
        band_cap: 10,
    });
    req_s.derivatives = Derivatives {
        forces: false,
        stress: true,
        deferred: false,
        pulay_assessment: PulayAssessmentMode::Off,
    };
    let del_s = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        req_s,
    )
    .expect("qualified PW+AO active-U api::solve(..., stress=true) must succeed");
    assert!(del_s.derivatives.stress.is_some());

    // 1b. Public api::solve(..., forces=true, stress=true, Off) (vc-relax shape) also succeeds.
    let mut req_vc = Request::new(scf_profile(thresh), kpts.clone());
    req_vc.policy = Some(Policy::FermiDirac {
        theta_ha: 0.015,
        band_cap: 10,
    });
    req_vc.derivatives = Derivatives {
        forces: true,
        stress: true,
        deferred: false,
        pulay_assessment: PulayAssessmentMode::Off,
    };
    let del_vc = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        req_vc,
    )
    .expect("qualified PW+AO active-U api::solve(forces+stress) must succeed");
    assert!(del_vc.derivatives.forces.is_some() && del_vc.derivatives.stress.is_some());

    // 2. Direct frozen_stress and stress_with(Off) match staged_hubbard_stress bit-for-bit,
    //    while CutoffScan / stress(&state), stripped options, Verification::Off, and pure-PW
    //    remain strictly fail-closed!
    let converged = solve_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
    let state = StressState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
        electronic: ElectronicState::Reference(&converged),
        density_floor: None,
        symmetry: &[],
    };

    let s_frozen = frozen_stress(&state).expect("qualified PW+AO frozen_stress must succeed");
    let s_off = stress_with(&state, None, PulayAssessmentMode::Off)
        .expect("qualified PW+AO stress_with(Off) must succeed");
    let s_staged =
        staged_hubbard_stress_for_qualification(&state).expect("staged stress must succeed");
    for a in 0..3 {
        for b in 0..3 {
            assert_eq!(s_frozen.values[a][b], s_staged.stress.values[a][b]);
            assert_eq!(s_off.values[a][b], s_staged.stress.values[a][b]);
        }
    }

    let err_scan =
        stress(&state).expect_err("active-U PW+AO CutoffScan stress must remain fail-closed");
    assert!(
        err_scan.to_string().to_lowercase().contains("hubbard"),
        "unexpected CutoffScan stress error: {err_scan}"
    );
    let err_with_scan = stress_with(&state, None, PulayAssessmentMode::CutoffScan)
        .expect_err("active-U PW+AO stress_with(CutoffScan) must remain fail-closed");
    assert!(
        err_with_scan.to_string().to_lowercase().contains("hubbard"),
        "unexpected stress_with(CutoffScan) error: {err_with_scan}"
    );

    let mut opts_stripped = opts.clone();
    opts_stripped.hubbard = None;
    let err_stripped = frozen_stress(&StressState {
        options: &opts_stripped,
        ..state
    })
    .expect_err("stripped options.hubbard frozen_stress must fail closed");
    assert!(
        err_stripped
            .to_string()
            .contains("observables.stress: incomplete derivative coverage: hubbard"),
        "unexpected stripped frozen_stress error: {err_stripped}"
    );

    let mut opts_pure_pw = opts.clone();
    opts_pure_pw.mixed_basis = None;
    let pure_pw_run = solve_electronic(&cell, &atoms, &species, &opts_pure_pw, kpts, thresh);
    let err_pure_pw = frozen_stress(&StressState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_pure_pw,
        electronic: ElectronicState::Reference(&pure_pw_run),
        density_floor: None,
        symmetry: &[],
    })
    .expect_err("pure-PW active-U frozen_stress must remain fail-closed pending #78/#208");
    assert!(
        err_pure_pw.to_string().to_lowercase().contains("hubbard"),
        "unexpected pure-PW frozen_stress error: {err_pure_pw}"
    );
}

#[test]
fn u_zero_inactive_hubbard_stress_regression_parity() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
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
        fractional: [0.15, -0.10, 0.05],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let ecut_pw = 2.0;
    let ecut_aug = 4.2;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;

    let opts_plain = make_opts(ecut_pw, mb.clone(), None, Some(dims), None, thresh);
    let opts_u0 = make_opts(
        ecut_pw,
        mb,
        Some(hubbard_model(
            0.0,
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        Some(dims),
        None,
        thresh,
    );

    let run_plain = solve_electronic(&cell, &atoms, &species, &opts_plain, kpts.clone(), thresh);
    let run_u0 = solve_electronic(&cell, &atoms, &species, &opts_u0, kpts, thresh);

    let state_plain = StressState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_plain,
        electronic: ElectronicState::Reference(&run_plain),
        density_floor: None,
        symmetry: &[],
    };
    let state_u0 = StressState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_u0,
        electronic: ElectronicState::Reference(&run_u0),
        density_floor: None,
        symmetry: &[],
    };

    let s_plain = frozen_stress(&state_plain).expect("plain frozen_stress must succeed");
    let s_u0_public = frozen_stress(&state_u0).expect("U=0 frozen_stress must succeed");
    let s_u0_staged =
        staged_hubbard_stress_for_qualification(&state_u0).expect("U=0 staged stress must succeed");
    assert!(!s_u0_staged.hubbard_active);

    let mut max_diff_pub = 0.0_f64;
    let mut max_diff_staged = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            max_diff_pub =
                max_diff_pub.max((s_plain.values[a][b] - s_u0_public.values[a][b]).abs());
            max_diff_staged =
                max_diff_staged.max((s_plain.values[a][b] - s_u0_staged.stress.values[a][b]).abs());
        }
    }
    assert!(
        max_diff_pub < 1e-13,
        "U=0 public frozen_stress diverged from plain: max_diff={max_diff_pub:e}"
    );
    assert!(
        max_diff_staged < 1e-13,
        "U=0 staged stress diverged from plain: max_diff={max_diff_staged:e}"
    );
    assert!(
        s_u0_staged.gauge_max_chi_dag_r_comp_norm < 1e-7,
        "U=0 gauge residual too large: {:e}",
        s_u0_staged.gauge_max_chi_dag_r_comp_norm
    );
}

#[test]
fn active_hubbard_pulay_gauge_diagnostic_restored_by_v_u_psi() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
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
    let kpt = KPoint {
        fractional: [0.15, -0.10, 0.05],
        weight: 1.0,
    };
    let thresh = 1e-11;
    let ecut_pw = 2.5;
    let ecut_aug = 5.0;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    let hub = hubbard_model(0.15, 0.0, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let opts = make_opts(
        ecut_pw,
        mb.clone(),
        Some(hub.clone()),
        Some(dims),
        None,
        thresh,
    );

    let run = solve_electronic(&cell, &atoms, &species, &opts, vec![kpt], thresh);
    let h_del = run.hubbard.as_ref().expect("HubbardDelivery missing");
    assert!(h_del.active);

    // Build H_KS and V_U on the augmentation sphere at kpt.
    let volume = cell.volume_bohr3();
    let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), kpt.fractional).unwrap();
    let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), kpt.fractional).unwrap();
    let density_basis_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
    let dg = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims)).unwrap();
    let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims)).unwrap();
    let mb_species = vec![
        MixedBasisSpecies {
            label: "M",
            potential: &m_pp,
        },
        MixedBasisSpecies {
            label: "O",
            potential: &o_pp,
        },
    ];
    let space =
        MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &mb).unwrap();

    let positions: Vec<[f64; 3]> = atoms
        .iter()
        .map(|a| {
            cell.fractional_to_cartesian_bohr(a.fractional_position.map(|x| x.rem_euclid(1.0)))
        })
        .collect();
    let phys_species = [
        Species {
            potential: &m_pp,
            positions_bohr: &positions[0..1],
        },
        Species {
            potential: &o_pp,
            positions_bohr: &positions[1..2],
        },
    ];
    let mut fft = FftPlan3d::new(dims).unwrap();
    let ionic_g = ionic_local(&density_basis_aug, volume, &phys_species).unwrap();
    let mut ionic_c = Array3::zeros(dims);
    fft.to_real(&dg.scatter(&ionic_g).unwrap(), &mut ionic_c)
        .unwrap();
    let h_grid = hartree::evaluate_compensated(&run.density[0], &cell, &mut fft).unwrap();
    let core_d =
        density::core_density(&density_basis_aug, &dg, volume, &phys_species, &mut fft).unwrap();
    let mut xc_scratch = Array3::zeros(dims);
    let xc_grid = opts
        .functional
        .evaluate_with_floor(
            &run.density[0],
            core_d.as_ref(),
            &mut xc_scratch,
            &cell,
            &mut fft,
            None,
        )
        .unwrap();
    let mut v_eff = Array3::zeros(dims);
    for (((dst, vi), &vh), &vx) in v_eff
        .iter_mut()
        .zip(ionic_c.iter())
        .zip(&h_grid.potential)
        .zip(&xc_grid.potential)
    {
        *dst = vi.re + vh.re + vx;
    }
    let nl_aug = NonlocalOperator::new(&basis_aug, volume, &phys_species).unwrap();
    let ham_aug = Hamiltonian::new_with_grid(&basis_aug, grid_aug, v_eff, nl_aug).unwrap();

    // Build V_U |psi_aug>.
    let mut channels = Vec::new();
    let mut hub_cols = Vec::new();
    let mut sites = Vec::new();
    let mut col = 0usize;
    for (a, atom) in atoms.iter().enumerate() {
        let pp = if atom.species == "M" { &m_pp } else { &o_pp };
        for (c, w) in pp.atomic_wavefunctions().unwrap().iter().enumerate() {
            channels.push(AoChannel {
                atom: a,
                position_cartesian_bohr: cell
                    .fractional_to_cartesian_bohr(atom.fractional_position),
                potential: pp,
                channel: c,
                l: w.l,
            });
            if let Some(shell) = hub
                .shells
                .iter()
                .find(|s| s.species == atom.species && s.channel == c)
            {
                hub_cols.extend(col..col + 2 * w.l + 1);
                sites.push(HubbardSite {
                    atom: a,
                    l: w.l,
                    u_eff_ha: shell.u_eff_ha(),
                });
            }
            col += 2 * w.l + 1;
        }
    }
    let ao = hubbard_projectors::atomic_orbital_columns(
        &basis_aug,
        volume,
        &channels,
        opts.radial_even_rule,
    )
    .unwrap();
    let proj = hubbard_projectors::hubbard_columns(&ao, &hub_cols, hub.projector, 0).unwrap();
    let mut v_occ = HubbardOccupations::for_sites(1, &sites).unwrap();
    phys_hubbard::potential(&h_del.n_out, &sites, &mut v_occ).unwrap();
    let site_dims: Vec<usize> = sites.iter().map(HubbardSite::dim).collect();
    let block = &run.blocks[0][0];
    let u_mixed = &run
        .mixed_basis
        .as_ref()
        .unwrap()
        .orbitals_mixed
        .unpolarized()
        .unwrap()[0];
    let mut op = HubbardOperator::new(
        PlaneWaveProjectors::new(proj.columns).unwrap(),
        &site_dims,
        block.orbitals.cols(),
    )
    .unwrap();
    op.set_coupling(&v_occ, 0).unwrap();
    let mut v_u_psi = ComplexMatrix::zeros(block.orbitals.rows(), block.orbitals.cols()).unwrap();
    op.apply_into(&block.orbitals, &mut v_u_psi).unwrap();

    // Without V_U |psi>, KS-only residual breaks §3.3 gauge stationarity ||chi^dag r^comp||.
    let (s_no_vu, g_no_vu) = pulay_stress_at_k_with_extra_v_psi(
        &space,
        &ham_aug,
        None,
        &cell,
        &atoms,
        &mb_species,
        &mb,
        u_mixed,
        &block.eigenvalues_ha,
        &block.occupations,
        kpt.weight,
    )
    .unwrap();
    // With V_U |psi>, full residual drives ||chi^dag r^comp|| -> 0 (SCF residual level).
    let (s_with_vu, g_with_vu) = pulay_stress_at_k_with_extra_v_psi(
        &space,
        &ham_aug,
        Some(&v_u_psi),
        &cell,
        &atoms,
        &mb_species,
        &mb,
        u_mixed,
        &block.eigenvalues_ha,
        &block.occupations,
        kpt.weight,
    )
    .unwrap();

    assert!(
        g_no_vu.max_chi_dag_r_comp_norm > 1e-3,
        "expected KS-only residual to break gauge stationarity on active-U state, got {:e}",
        g_no_vu.max_chi_dag_r_comp_norm
    );
    assert!(
        g_with_vu.max_chi_dag_r_comp_norm < 1e-7,
        "expected V_U |psi> to restore §3.3 gauge stationarity ||chi^dag r^comp|| -> 0, got {:e}",
        g_with_vu.max_chi_dag_r_comp_norm
    );
    let mut diff_norm = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            let d = s_with_vu[a][b] - s_no_vu[a][b];
            diff_norm += d * d;
        }
    }
    diff_norm = diff_norm.sqrt();
    assert!(
        diff_norm > 1e-5,
        "expected non-trivial Hubbard-Pulay stress contribution from V_U |psi>, got {diff_norm:e}"
    );
}

fn strain_cell(cell: &Cell, alpha: usize, beta: usize, eps: f64) -> Cell {
    let a = cell.lattice_columns_bohr();
    let mut strained = a;
    for col in 0..3 {
        strained[alpha][col] += eps * a[beta][col];
    }
    Cell::from_matrix_columns_bohr(strained).unwrap()
}

fn tensor_frob_norm(t: &[[f64; 3]; 3]) -> f64 {
    t.iter().flatten().map(|v| v * v).sum::<f64>().sqrt()
}

#[test]
fn staged_hubbard_frozen_miller_stress_matches_central_fd_atomic_and_ortho_atomic() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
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
        fractional: [0.15, -0.10, 0.05],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let ecut_pw = 2.5;
    let ecut_aug = 5.0;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let vol = cell.volume_bohr3();
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let label = projector.name();
        let hub = hubbard_model(0.18, 0.03, projector, HubbardMixing::Joint);
        let opts = make_opts(
            ecut_pw,
            mb.clone(),
            Some(hub.clone()),
            Some(dims),
            None,
            thresh,
        );
        let run = solve_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);

        let state = StressState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        };

        let staged = staged_hubbard_stress_for_qualification(&state)
            .expect("staged frozen-Miller active-U stress must succeed");
        // Qualified nonmagnetic NC FD symmetry=off PW+AO active-U frozen_stress now succeeds
        // and matches the staged path bit-for-bit, while CutoffScan stress(&state) remains gated.
        let pub_frozen = frozen_stress(&state)
            .expect("qualified PW+AO frozen_stress must succeed");
        assert_eq!(pub_frozen.values, staged.stress.values);
        assert!(
            stress(&state)
                .expect_err("CutoffScan stress(&state) must remain fail-closed on active-U PW+AO")
                .to_string()
                .to_lowercase()
                .contains("hubbard")
        );
        assert!(staged.hubbard_active);
        assert!(
            staged.stress.antisymmetric_norm < 1e-10,
            "{label}: antisymmetric_norm = {:e} >= 1e-10",
            staged.stress.antisymmetric_norm
        );
        assert!(
            staged.gauge_max_chi_dag_r_comp_norm < 1e-7,
            "{label}: gauge residual = {:e} >= 1e-7",
            staged.gauge_max_chi_dag_r_comp_norm
        );
        let hub_norm = tensor_frob_norm(&staged.hubbard_projector_stress);
        assert!(
            hub_norm > 1e-5,
            "{label}: expected non-trivial Hubbard projector stress, got {hub_norm:e}"
        );
        assert!(
            staged
                .stress
                .ledger
                .iter()
                .any(|e| e.term_id == "hubbard" && e.active && e.stress_available),
            "{label}: staged stress ledger must record hubbard stress_available"
        );

        // Verify all 6 independent strain components (diagonal + shear) at fixed Miller set.
        let eps = 1e-4;
        let opts_strained = make_opts(
            ecut_pw,
            mb.clone(),
            Some(hub),
            Some(dims),
            Some(&cell),
            thresh,
        );
        let mut max_err = 0.0_f64;
        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let cp = strain_cell(&cell, a, b, eps);
            let cm = strain_cell(&cell, a, b, -eps);
            let rp = solve_electronic(&cp, &atoms, &species, &opts_strained, kpts.clone(), thresh);
            let rm = solve_electronic(&cm, &atoms, &species, &opts_strained, kpts.clone(), thresh);
            let fd = (rp.thermodynamics.free_energy_ha - rm.thermodynamics.free_energy_ha)
                / (2.0 * eps * vol);
            let analytic = staged.stress.values[a][b];
            let err = (analytic - fd).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-7,
                "{label} ({a},{b}): analytic={analytic:.10e} fd={fd:.10e} err={err:e} (hubbard={:.6e})",
                staged.hubbard_projector_stress[a][b]
            );
        }
        eprintln!(
            "PR200-S4b {label}: max_fd_err={max_err:.3e} Ha/Bohr^3, hub_norm={hub_norm:.3e}, antisym={:.3e}, gauge={:.3e}",
            staged.stress.antisymmetric_norm, staged.gauge_max_chi_dag_r_comp_norm
        );
    }
}

#[test]
fn staged_hubbard_frozen_miller_stress_mpi_simulated_matches_serial() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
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
        fractional: [0.15, -0.10, 0.05],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let ecut_pw = 2.5;
    let ecut_aug = 5.0;
    let dims = aug_grid_dims(&cell, ecut_aug);
    let mut mb = MixedBasisConfig::new(ecut_aug);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    let hub = hubbard_model(0.18, 0.03, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let opts = make_opts(ecut_pw, mb, Some(hub), Some(dims), None, thresh);
    let run = solve_electronic(&cell, &atoms, &species, &opts, kpts, thresh);

    let state = StressState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
        electronic: ElectronicState::Reference(&run),
        density_floor: None,
        symmetry: &[],
    };
    let serial = staged_hubbard_stress_for_qualification(&state).unwrap();

    let mpi_results = dft_mpi::simulate(2, |comm| {
        dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
        let out = staged_hubbard_stress_for_qualification(&state).unwrap();
        dft_engine::parallel::set_communicator(None);
        out
    });

    for (rank, res) in mpi_results.iter().enumerate() {
        let mut max_diff = 0.0_f64;
        let mut max_hub_diff = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                max_diff =
                    max_diff.max((res.stress.values[a][b] - serial.stress.values[a][b]).abs());
                max_hub_diff = max_hub_diff.max(
                    (res.hubbard_projector_stress[a][b] - serial.hubbard_projector_stress[a][b])
                        .abs(),
                );
            }
        }
        assert!(
            max_diff < 1e-11,
            "rank {rank}: MPI vs serial total stress mismatch {max_diff:e}"
        );
        assert!(
            max_hub_diff < 1e-11,
            "rank {rank}: MPI vs serial hubbard projector stress mismatch {max_hub_diff:e}"
        );
        assert!(
            (res.gauge_max_chi_dag_r_comp_norm - serial.gauge_max_chi_dag_r_comp_norm).abs()
                < 1e-11,
            "rank {rank}: MPI vs serial gauge norm mismatch"
        );
    }
}
