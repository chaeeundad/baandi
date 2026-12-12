//! S3 PW+AO Hubbard DFT+U (Dudarev) integration tests (ADR 0065 + ADR 0066):
//! - U_eff = 0 diagnostic-only bit-identity with non-Hubbard PW+AO.
//! - Direct / band-form / Harris-Foulkes energy consistency, variational basis
//!   ordering against pure-PW at ecut_aug, and central finite-difference dF/dU
//!   Hellmann-Feynman identity on a d-shell metal + anion skewed cell.
//! - Davidson vs dense, Joint vs Lagged mixing, and OrthoAtomic vs Atomic parity.
//! - 2-rank simulated MPI parity (including distributed Davidson Hubbard operator).
//! - Qualified nonmagnetic NC FD `lda-pw` PW+AO active-`U` forces and frozen-Miller
//!   stress parity against staged qualification, plus fail-closed rejection of
//!   unsupported active-`U` derivatives (`lda-pz`, `CutoffScan`, `Verification::Off`,
//!   `symmetry != off`, pure-PW `#78/#208`) and `starting_magnetization`.

use dft_engine::{
    ElectronicState, ForceState, Functional, Mixing, ScfOptions, SpeciesPotential, StandardProfile,
    Verification,
    mixed_basis::{
        staged_hubbard_forces_for_qualification, staged_hubbard_stress_for_qualification,
    },
    refscf::{
        api::{self, Derivatives, Request},
        electronic::{Policy, Run},
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        profile::Profile,
        symmetry::Prepared,
    },
    refstart::StartInput,
    stress::{PulayAssessmentMode, frozen_stress, stress},
};
use dft_geometry::{
    Atom, Cell,
    kpoints::KPoint,
    symmetry::{SpinAction, SymmetryOperation},
};
use dft_physics::{
    data::erf,
    hubbard::{ProjectorKind, u_derivative},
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

/// Synthetic NC UPF with normalized s/p/d PP_PSWFC channels (matching hubbard_scf.rs).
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC S3 MIXED-BASIS HUBBARD TEST</PP_INFO>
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
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.25, 5.8, 0.0], [0.15, 0.1, 6.2]]).unwrap();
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

#[allow(clippy::too_many_arguments)]
fn run_fd_electronic(
    cell: &Cell,
    atoms: &[Atom],
    m_pp: &Pseudopotential,
    o_pp: &Pseudopotential,
    ecut_pw_ha: f64,
    mb_cfg: Option<MixedBasisConfig>,
    hub: Option<HubbardModel>,
    grid_override: Option<[usize; 3]>,
    kpoints: Vec<KPoint>,
    thresh_ha: f64,
) -> Box<Run> {
    let species = vec![
        SpeciesPotential {
            label: "M",
            potential: m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: o_pp,
        },
    ];
    let opts = ScfOptions {
        functional: Functional::LdaPw,
        start_density: dft_engine::StartDensity::Atomic,
        cutoff_hartree: ecut_pw_ha,
        grid_override,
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
        mixed_basis: mb_cfg.map(Box::new),
        hubbard: hub.map(Box::new),
        ..ScfOptions::default()
    };
    let input = StartInput {
        cell,
        atoms,
        potentials: &species,
        options: &opts,
    };
    let mut req = Request::new(scf_profile(thresh_ha), kpoints);
    req.policy = Some(Policy::FermiDirac {
        theta_ha: 0.015,
        band_cap: 10,
    });
    let del = api::solve(input, req).unwrap();
    Box::new(del.run.into_electronic().unwrap())
}

#[test]
fn mixed_basis_hubbard_u_zero_bit_identity_and_diagnostics() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
    let kpts = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.125, 0.0],
            weight: 0.5,
        },
    ];
    let mut mb = MixedBasisConfig::new(5.0);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    mb.dense_solver_max_dim = 768;

    let thresh = 1e-11;
    let plain = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb.clone()),
        None,
        None,
        kpts.clone(),
        thresh,
    );
    let diag = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb),
        Some(hubbard_model(
            0.0,
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts,
        thresh,
    );

    assert!(plain.converged && diag.converged);
    assert!(plain.hubbard.is_none());
    assert_eq!(
        plain.energy.total_hartree().to_bits(),
        diag.energy.total_hartree().to_bits(),
        "U_eff=0 diagnostic Hubbard must be bit-identical in total energy"
    );
    assert_eq!(
        plain.thermodynamics.free_energy_ha.to_bits(),
        diag.thermodynamics.free_energy_ha.to_bits(),
        "U_eff=0 diagnostic Hubbard must be bit-identical in free energy"
    );
    assert_eq!(
        plain.density[0].as_slice().unwrap(),
        diag.density[0].as_slice().unwrap(),
        "U_eff=0 diagnostic Hubbard must be bit-identical in density"
    );

    let h = diag
        .hubbard
        .as_ref()
        .expect("U_eff=0 run must still deliver HubbardDelivery diagnostics");
    assert!(!h.active);
    assert_eq!(h.sites.len(), 1);
    assert_eq!(h.sites[0].l, 2);
    assert!(h.orthonormality_defect < 1e-12);
    assert!(h.diagnostics.hermiticity_defect < 1e-13);
    assert_eq!(h.ledger.energy_ha, 0.0);
    let tr = h.n_out.traces()[0];
    assert!(
        tr > 0.5 && tr < 5.0,
        "expected physical per-spin d-shell occupation trace in (0.5, 5.0), got {tr}"
    );
}

#[test]
fn mixed_basis_hubbard_dudarev_energy_audit_variational_and_de_du_identity() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
    let kpts = vec![KPoint {
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let u0 = 0.18;
    let j0 = 0.03; // U_eff = 0.15 Ha

    let mut mb = MixedBasisConfig::new(6.0);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    mb.dense_solver_max_dim = 768;

    let run = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        3.0,
        Some(mb.clone()),
        Some(hubbard_model(
            u0,
            j0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    assert!(run.converged);
    let h = run.hubbard.as_ref().expect("HubbardDelivery present");
    assert!(h.active);
    assert!(h.verification.as_ref().expect("hub verification").passed());
    assert!(h.orthonormality_defect < 1e-12);

    // 1. Direct vs Band-form vs Harris-Foulkes exact energy consistency.
    let e_tot = run.energy.total_hartree();
    let d_band = (e_tot - run.energy.band_form).abs();
    let d_hf = (e_tot - run.energy.harris_foulkes).abs();
    assert!(
        d_band < 1e-10 && d_hf < 1e-10,
        "Hubbard energy audit mismatch: |E-band|={d_band:.3e}, |E-HF|={d_hf:.3e}"
    );
    assert!(
        h.ledger.energy_ha.abs() > 1e-3,
        "expected non-trivial Dudarev Hubbard energy, got {:.3e}",
        h.ledger.energy_ha
    );

    // 2. Exact Hellmann-Feynman dF/dU_eff = (1/2) * mult * Re Tr[n (1 - n)].
    let du = 5e-4;
    let run_p = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        3.0,
        Some(mb.clone()),
        Some(hubbard_model(
            u0 + du,
            j0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    let run_m = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        3.0,
        Some(mb.clone()),
        Some(hubbard_model(
            u0 - du,
            j0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    assert!(run_p.converged && run_m.converged);
    let df_du_num =
        (run_p.thermodynamics.free_energy_ha - run_m.thermodynamics.free_energy_ha) / (2.0 * du);
    let sites = vec![dft_physics::hubbard::Site {
        atom: 0,
        l: 2,
        u_eff_ha: u0 - j0,
    }];
    let df_du_ana = u_derivative(&h.n_out, &sites).unwrap()[0];
    let deriv_err = (df_du_num - df_du_ana).abs();
    assert!(
        deriv_err < 2e-5,
        "Hellmann-Feynman dF/dU_eff mismatch: numeric={df_du_num:.10}, analytic={df_du_ana:.10}, err={deriv_err:.3e}"
    );

    // 3. Variational ordering on shared augmentation grid:
    //    F_PW(ecut_aug) <= F_mixed(ecut_pw, ecut_aug) < F_mixed_no_ao(ecut_pw, ecut_aug).
    let dims: [usize; 3] = run.density[0].shape().try_into().unwrap();
    let pw_aug = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        6.0,
        None,
        Some(hubbard_model(
            u0,
            j0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        Some(dims),
        kpts.clone(),
        thresh,
    );
    let mut mb_no_ao = mb;
    mb_no_ao.species_filter = Some(Vec::new());
    let no_ao = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        3.0,
        Some(mb_no_ao),
        Some(hubbard_model(
            u0,
            j0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        Some(dims),
        kpts,
        thresh,
    );
    assert!(pw_aug.converged && no_ao.converged);
    let f_aug = pw_aug.thermodynamics.free_energy_ha;
    let f_mix = run.thermodynamics.free_energy_ha;
    let f_no_ao = no_ao.thermodynamics.free_energy_ha;
    assert!(
        f_aug <= f_mix + 1e-8 && f_mix < f_no_ao - 1e-4,
        "variational ordering violated: F_aug={f_aug:.10}, F_mixed={f_mix:.10}, F_no_ao={f_no_ao:.10}"
    );
    eprintln!(
        "S3 Hubbard audit: E_U={:.6} Ha, |E-band|={d_band:.2e}, |E-HF|={d_hf:.2e}, dF/dU err={deriv_err:.2e}, F_aug={f_aug:.6} <= F_mix={f_mix:.6} < F_no_ao={f_no_ao:.6}",
        h.ledger.energy_ha
    );
}

#[test]
fn mixed_basis_hubbard_davidson_lagged_and_atomic_parity() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
    let kpts = vec![KPoint {
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let u0 = 0.08;

    let mut mb_dense = MixedBasisConfig::new(5.0);
    mb_dense.enrichment = AoEnrichmentMode::Pswfc;
    mb_dense.dense_solver_max_dim = 768;

    let mut mb_dav = mb_dense.clone();
    mb_dav.dense_solver_max_dim = 0;

    let dense = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb_dense.clone()),
        Some(hubbard_model(
            u0,
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    let dav = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb_dav),
        Some(hubbard_model(
            u0,
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    let lagged = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb_dense.clone()),
        Some(hubbard_model(
            u0,
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Lagged,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    let atomic = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb_dense),
        Some(hubbard_model(
            u0,
            0.0,
            ProjectorKind::Atomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts,
        thresh,
    );

    assert!(
        dense.converged && dav.converged && lagged.converged && atomic.converged,
        "convergence flags: dense={}, dav={}, lagged={}, atomic={}",
        dense.converged,
        dav.converged,
        lagged.converged,
        atomic.converged
    );

    let h_dense = dense.hubbard.as_ref().unwrap();
    let h_dav = dav.hubbard.as_ref().unwrap();
    let h_lagged = lagged.hubbard.as_ref().unwrap();
    let h_atomic = atomic.hubbard.as_ref().unwrap();

    assert!(
        (dav.thermodynamics.free_energy_ha - dense.thermodynamics.free_energy_ha).abs() < 1e-9,
        "Davidson vs dense free energy mismatch"
    );
    assert!(
        h_dav.n_out.max_abs_difference(&h_dense.n_out).unwrap() < 1e-8,
        "Davidson vs dense Hubbard occupation mismatch"
    );
    assert!(
        (lagged.thermodynamics.free_energy_ha - dense.thermodynamics.free_energy_ha).abs() < 1e-9,
        "Lagged vs Joint free energy mismatch"
    );
    assert!(
        h_lagged.n_out.max_abs_difference(&h_dense.n_out).unwrap() < 1e-7,
        "Lagged vs Joint Hubbard occupation mismatch"
    );

    let e_atom = atomic.energy.total_hartree();
    assert!(
        (e_atom - atomic.energy.band_form).abs() < 1e-9
            && (e_atom - atomic.energy.harris_foulkes).abs() < 1e-9,
        "Atomic projector energy audit mismatch"
    );
    assert!(
        h_atomic.model.projector == ProjectorKind::Atomic && h_atomic.n_out.traces()[0] > 0.5,
        "Atomic projector delivery check failed"
    );
}

#[test]
fn mixed_basis_hubbard_mpi_simulated_matches_serial() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
    let kpts = vec![KPoint {
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let mut mb = MixedBasisConfig::new(5.0);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    // Exercise distributed Davidson + HubbarMixedTerm::apply_add_distributed + joint Broyden.
    mb.dense_solver_max_dim = 0;

    let serial = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb.clone()),
        Some(hubbard_model(
            0.15,
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
        kpts.clone(),
        thresh,
    );
    assert!(serial.converged);
    let h_serial = serial.hubbard.as_ref().unwrap();

    let mpi_runs = dft_mpi::simulate(2, |comm| {
        dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
        let out = run_fd_electronic(
            &cell,
            &atoms,
            &m_pp,
            &o_pp,
            2.5,
            Some(mb.clone()),
            Some(hubbard_model(
                0.15,
                0.0,
                ProjectorKind::OrthoAtomic,
                HubbardMixing::Joint,
            )),
            None,
            kpts.clone(),
            thresh,
        );
        dft_engine::parallel::set_communicator(None);
        out
    });

    for (rank, run) in mpi_runs.iter().enumerate() {
        assert!(run.converged, "rank {rank} did not converge");
        let df = (run.thermodynamics.free_energy_ha - serial.thermodynamics.free_energy_ha).abs();
        assert!(
            df < 1e-10,
            "rank {rank}: MPI vs serial free energy mismatch: {df:.3e} Ha"
        );
        let h_mpi = run.hubbard.as_ref().unwrap();
        let dn = h_mpi.n_out.max_abs_difference(&h_serial.n_out).unwrap();
        assert!(
            dn < 1e-8,
            "rank {rank}: MPI vs serial Hubbard occupation mismatch: {dn:.3e}"
        );
    }
}

#[test]
fn mixed_basis_hubbard_fail_closed_forces_stress_and_starting_mag() {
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
    let hub = hubbard_model(0.15, 0.0, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let mb = MixedBasisConfig::new(5.0);

    let opts = ScfOptions {
        functional: Functional::LdaPw,
        start_density: dft_engine::StartDensity::Atomic,
        cutoff_hartree: 2.5,
        bands: Some(8),
        max_iterations: 120,
        energy_tolerance: thresh,
        density_tolerance: (thresh * 100.0).min(1e-9),
        eigen_tolerance: (thresh * 10.0).min(1e-10),
        standard: Some(StandardProfile {
            threshold_ha: thresh,
        }),
        verification: Verification::FixedPoint,
        mixing: Mixing::Pulay {
            beta: 0.35,
            history: 10,
        },
        mixed_basis: Some(Box::new(mb)),
        hubbard: Some(Box::new(hub.clone())),
        ..ScfOptions::default()
    };

    let make_fd_req = |forces: bool, stress_flag: bool, pulay_assessment: PulayAssessmentMode| {
        let mut req = Request::new(scf_profile(thresh), kpts.clone());
        req.policy = Some(Policy::FermiDirac {
            theta_ha: 0.015,
            band_cap: 10,
        });
        req.derivatives = Derivatives {
            forces,
            stress: stress_flag,
            deferred: false,
            pulay_assessment,
        };
        req
    };

    // 1. Qualified positive control: nonmagnetic NC FD symmetry=off lda-pw PW+AO active-U
    //    forces and frozen-Miller stress succeed via api::solve and direct calls, matching
    //    staged qualification bit-for-bit.
    let delivered = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        make_fd_req(true, true, PulayAssessmentMode::Off),
    )
    .expect("qualified nonmagnetic NC FD lda-pw PW+AO active-U forces/stress must succeed");
    let f_api = delivered
        .derivatives
        .forces
        .expect("qualified api::solve must deliver forces");
    let s_api = delivered
        .derivatives
        .stress
        .expect("qualified api::solve must deliver frozen-Miller stress");
    let converged = delivered
        .run
        .into_electronic()
        .expect("expected electronic run");
    assert!(converged.converged, "qualified SCF must converge");
    assert!(
        converged.verification.as_ref().is_some_and(|v| v.passed()),
        "qualified SCF fixed-point verification must pass"
    );
    assert!(
        converged
            .hubbard
            .as_ref()
            .is_some_and(|h| h.active && h.verification.as_ref().is_some_and(|v| v.passed())),
        "qualified Hubbard fixed-point verification must pass"
    );
    assert!(f_api.hubbard.is_some() && f_api.pulay.is_some());
    assert!(
        f_api
            .ledger
            .iter()
            .any(|e| e.term_id == "hubbard" && e.active && e.force_available),
        "qualified force ledger must mark hubbard force_available"
    );
    assert!(s_api.terms.iter().any(|(k, _)| *k == "hubbard"));
    assert!(s_api.terms.iter().any(|(k, _)| *k == "pulay"));
    assert!(
        s_api
            .ledger
            .iter()
            .any(|e| e.term_id == "hubbard" && e.active && e.stress_available),
        "qualified stress ledger must mark hubbard stress_available"
    );

    let qualified_state = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
        electronic: ElectronicState::Reference(&converged),
        density_floor: None,
        symmetry: &[],
    };
    let f_direct =
        dft_engine::forces(&qualified_state).expect("qualified direct forces must succeed");
    let f_staged = staged_hubbard_forces_for_qualification(&qualified_state)
        .expect("staged forces must succeed");
    assert_eq!(f_direct.values, f_staged.values);
    assert_eq!(f_api.values, f_staged.values);

    let s_direct =
        frozen_stress(&qualified_state).expect("qualified direct frozen_stress must succeed");
    let s_staged = staged_hubbard_stress_for_qualification(&qualified_state)
        .expect("staged stress must succeed");
    assert_eq!(s_direct.values, s_staged.stress.values);
    assert_eq!(s_api.values, s_staged.stress.values);

    // 2a. Negative control: Functional::LdaPz active-U forces and stress MUST fail closed
    //     on both api::solve and direct calls, naming hubbard and lda-pz.
    let mut opts_ldapz = opts.clone();
    opts_ldapz.functional = Functional::LdaPz;
    for (forces_flag, stress_flag, label) in [
        (true, false, "api::solve(lda-pz, forces=true)"),
        (false, true, "api::solve(lda-pz, stress=true)"),
    ] {
        let err = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts_ldapz,
            },
            make_fd_req(forces_flag, stress_flag, PulayAssessmentMode::Off),
        )
        .err()
        .unwrap_or_else(|| panic!("{label} must fail closed"));
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("hubbard") && msg.contains("lda-pz"),
            "{label}: expected hubbard + lda-pz rejection, got: {err}"
        );
    }
    let state_ldapz = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_ldapz,
        electronic: ElectronicState::Reference(&converged),
        density_floor: None,
        symmetry: &[],
    };
    let err_ldapz_f =
        dft_engine::forces(&state_ldapz).expect_err("direct lda-pz active-U forces must fail");
    assert!(
        err_ldapz_f.to_string().contains("hubbard") && err_ldapz_f.to_string().contains("lda-pz"),
        "unexpected direct lda-pz forces error: {err_ldapz_f}"
    );
    let err_ldapz_s =
        frozen_stress(&state_ldapz).expect_err("direct lda-pz active-U frozen_stress must fail");
    assert!(
        err_ldapz_s.to_string().contains("hubbard") && err_ldapz_s.to_string().contains("lda-pz"),
        "unexpected direct lda-pz frozen_stress error: {err_ldapz_s}"
    );

    // 2b. Negative control: CutoffScan stress MUST fail closed on active-U PW+AO.
    let err_scan_api = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        make_fd_req(false, true, PulayAssessmentMode::CutoffScan),
    )
    .err()
    .expect("api::solve CutoffScan stress on active-U PW+AO must fail closed");
    assert!(
        err_scan_api.to_string().contains("hubbard"),
        "unexpected CutoffScan api error: {err_scan_api}"
    );
    let err_scan_direct =
        stress(&qualified_state).expect_err("direct CutoffScan stress on active-U PW+AO must fail");
    assert!(
        err_scan_direct.to_string().contains("hubbard"),
        "unexpected CutoffScan direct error: {err_scan_direct}"
    );

    // 2c. Negative control: Verification::Off MUST fail closed on active-U PW+AO derivatives.
    let mut opts_voff = opts.clone();
    opts_voff.verification = Verification::Off;
    let err_voff_api = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_voff,
        },
        make_fd_req(true, false, PulayAssessmentMode::Off),
    )
    .err()
    .expect("api::solve with Verification::Off must fail closed for active-U forces");
    assert!(
        err_voff_api.to_string().contains("hubbard"),
        "unexpected Verification::Off api error: {err_voff_api}"
    );
    let state_voff = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_voff,
        electronic: ElectronicState::Reference(&converged),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces(&state_voff)
            .expect_err("direct Verification::Off forces must fail closed")
            .to_string()
            .contains("hubbard")
    );
    assert!(
        frozen_stress(&state_voff)
            .expect_err("direct Verification::Off frozen_stress must fail closed")
            .to_string()
            .contains("hubbard")
    );

    // 2d. Negative control: symmetry != off MUST fail closed on active-U PW+AO derivatives.
    let sym_prepared = Prepared::new(&cell, &atoms, &kpts, 1e-5, false).expect("symmetry");
    let mut req_sym = make_fd_req(true, false, PulayAssessmentMode::Off);
    req_sym.symmetry = Some(sym_prepared);
    let err_sym_api = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        req_sym,
    )
    .err()
    .expect("api::solve with symmetry != off must fail closed for active-U forces");
    assert!(
        err_sym_api.to_string().contains("hubbard"),
        "unexpected symmetry api error: {err_sym_api}"
    );
    let identity_op = SymmetryOperation {
        rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        translation: [0.0, 0.0, 0.0],
        atom_permutation: vec![0, 1],
        spin_action: SpinAction::Identity,
        antiunitary: false,
        model_invariance_proof: "identity",
    };
    let sym_slice = [identity_op];
    let state_sym = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
        electronic: ElectronicState::Reference(&converged),
        density_floor: None,
        symmetry: &sym_slice,
    };
    assert!(
        dft_engine::forces(&state_sym)
            .expect_err("direct symmetry != off forces must fail closed")
            .to_string()
            .contains("hubbard")
    );
    assert!(
        frozen_stress(&state_sym)
            .expect_err("direct symmetry != off frozen_stress must fail closed")
            .to_string()
            .contains("hubbard")
    );

    // 2e. Negative control: pure-PW active-U MUST remain fail-closed pending #78/#208.
    let mut opts_pw = opts.clone();
    opts_pw.mixed_basis = None;
    opts_pw.cutoff_hartree = 6.0;
    let err_pw_api = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_pw,
        },
        make_fd_req(true, false, PulayAssessmentMode::Off),
    )
    .err()
    .expect("pure-PW active-U api::solve forces must remain fail-closed");
    assert!(
        err_pw_api.to_string().contains("hubbard"),
        "unexpected pure-PW api error: {err_pw_api}"
    );
    let converged_pw = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        6.0,
        None,
        Some(hub),
        None,
        kpts.clone(),
        thresh,
    );
    let state_pw = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_pw,
        electronic: ElectronicState::Reference(&converged_pw),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::forces(&state_pw)
            .expect_err("pure-PW active-U direct forces must remain fail-closed")
            .to_string()
            .contains("hubbard")
    );
    assert!(
        frozen_stress(&state_pw)
            .expect_err("pure-PW active-U direct frozen_stress must remain fail-closed")
            .to_string()
            .contains("hubbard")
    );

    // 2f. Negative control: starting_magnetization without collinear spin must fail closed.
    let mut opts_mag = opts;
    opts_mag.starting_magnetization = Some(Box::new(vec![("M".into(), 0.5)]));
    let err_mag = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_mag,
        },
        make_fd_req(false, false, PulayAssessmentMode::Off),
    )
    .err()
    .expect("starting_magnetization must fail closed on unpolarized mixed_basis");
    assert!(
        err_mag.to_string().contains("starting_magnetization"),
        "unexpected error for starting_magnetization: {err_mag}"
    );
}
