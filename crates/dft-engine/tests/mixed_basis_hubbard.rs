//! S3 PW+AO Hubbard DFT+U (Dudarev) integration tests (ADR 0065 + ADR 0066):
//! - U_eff = 0 diagnostic-only bit-identity with non-Hubbard PW+AO.
//! - Direct / band-form / Harris-Foulkes energy consistency, variational basis
//!   ordering against pure-PW at ecut_aug, and central finite-difference dF/dU
//!   Hellmann-Feynman identity on a d-shell metal + anion skewed cell.
//! - Davidson vs dense, Joint vs Lagged mixing, and OrthoAtomic vs Atomic parity.
//! - 2-rank simulated MPI parity (including distributed Davidson Hubbard operator).
//! - Fail-closed rejection of active Hubbard forces/stress and starting_magnetization.

use dft_engine::{
    ElectronicState, ForceState, Functional, Mixing, ScfOptions, SpeciesPotential, StandardProfile,
    Verification,
    refscf::{
        api::{self, Derivatives, Request},
        electronic::{Policy, Run},
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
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
        cutoff_hartree: 2.5,
        bands: Some(8),
        max_iterations: 80,
        standard: Some(StandardProfile {
            threshold_ha: thresh,
        }),
        verification: Verification::FixedPoint,
        mixed_basis: Some(Box::new(mb.clone())),
        hubbard: Some(Box::new(hub.clone())),
        ..ScfOptions::default()
    };

    // 1. Requesting forces with active Hubbard must fail closed through derivative ledger.
    let mut req_f = Request::new(scf_profile(thresh), kpts.clone());
    req_f.policy = Some(Policy::FermiDirac {
        theta_ha: 0.015,
        band_cap: 10,
    });
    req_f.derivatives = Derivatives {
        forces: true,
        stress: false,
        deferred: false,
        pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
    };
    let err_f = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        req_f,
    )
    .err()
    .expect("active Hubbard forces request must fail closed");
    assert!(
        err_f.to_string().contains("hubbard"),
        "unexpected error for active Hubbard forces request: {err_f}"
    );

    // 2. Direct dft_engine::forces on a converged active Hubbard state must fail closed.
    let converged = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        2.5,
        Some(mb),
        Some(hub),
        None,
        kpts.clone(),
        thresh,
    );
    let direct_err = dft_engine::forces(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
        electronic: ElectronicState::Reference(&converged),
        density_floor: None,
        symmetry: &[],
    })
    .expect_err("direct forces on active Hubbard mixed_basis must fail closed");
    assert!(
        direct_err.to_string().contains("hubbard"),
        "unexpected error for direct forces: {direct_err}"
    );

    // 3. starting_magnetization without collinear spin must fail closed.
    let mut opts_mag = opts.clone();
    opts_mag.starting_magnetization = Some(Box::new(vec![("M".into(), 0.5)]));
    let mut req_mag = Request::new(scf_profile(thresh), kpts);
    req_mag.policy = Some(Policy::FermiDirac {
        theta_ha: 0.015,
        band_cap: 10,
    });
    let err_mag = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_mag,
        },
        req_mag,
    )
    .err()
    .expect("starting_magnetization must fail closed on unpolarized mixed_basis");
    assert!(
        err_mag.to_string().contains("starting_magnetization"),
        "unexpected error for starting_magnetization: {err_mag}"
    );
}

#[test]
fn mixed_basis_direct_stress_rejects_active_u_and_allows_u0() {
    use dft_engine::stress::{PulayAssessmentMode, frozen_stress, stress, stress_with};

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
    let ecut_pw = 4.0;
    let mb = MixedBasisConfig::new(7.0);

    let make_opts = |hub: Option<HubbardModel>| ScfOptions {
        functional: Functional::LdaPw,
        start_density: dft_engine::StartDensity::Atomic,
        cutoff_hartree: ecut_pw,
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
        mixed_basis: Some(Box::new(mb.clone())),
        hubbard: hub.map(Box::new),
        ..ScfOptions::default()
    };

    let assert_hubbard_rejected = |res: Result<dft_engine::StressResult, dft_engine::ScfError>,
                                   label: &str| {
        let err = res.expect_err(&format!("{label}: active-U stress must fail closed"));
        let msg = err.to_string();
        assert!(
            msg.contains("hubbard") && msg.contains("incomplete derivative coverage"),
            "{label}: unexpected error message: {msg}"
        );
    };

    // 1. Active U > 0 on ElectronicState::Reference (Fermi-Dirac) — both direct routes reject.
    let hub_active = hubbard_model(0.15, 0.0, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let opts_active = make_opts(Some(hub_active.clone()));
    let conv_ref = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        ecut_pw,
        Some(mb.clone()),
        Some(hub_active.clone()),
        None,
        kpts.clone(),
        thresh,
    );
    let state_ref = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_active,
        electronic: ElectronicState::Reference(&conv_ref),
        density_floor: None,
        symmetry: &[],
    };
    assert_hubbard_rejected(frozen_stress(&state_ref), "Reference frozen_stress");
    assert_hubbard_rejected(stress(&state_ref), "Reference stress");
    assert_hubbard_rejected(
        stress_with(&state_ref, None, PulayAssessmentMode::Off),
        "Reference stress_with(Off)",
    );
    assert_hubbard_rejected(
        stress_with(&state_ref, None, PulayAssessmentMode::CutoffScan),
        "Reference stress_with(CutoffScan)",
    );

    // 2. Active U > 0 on ElectronicState::Fixed (scalar fixed-occupation):
    //    (a) direct unpolarized fixed-occupation active-U api::solve fails closed
    //        (staged only via frozen_hubbard::solve_fixed_insulator_hubbard_staged), and
    //    (b) pairing a converged ElectronicState::Fixed with active-U options still
    //        rejects in both direct frozen_stress and stress.
    let opts_none = make_opts(None);
    let err_fixed_active = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_active,
        },
        Request::new(scf_profile(thresh), kpts.clone()),
    )
    .err()
    .expect("unpolarized fixed-occupation active-U api::solve must fail closed")
    .to_string();
    assert!(
        err_fixed_active.contains("staged only"),
        "expected staged-only rejection for fixed-occupation active-U, got: {err_fixed_active}"
    );
    let del_fixed = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_none,
        },
        Request::new(scf_profile(thresh), kpts.clone()),
    )
    .expect("no-Hubbard scalar mixed_basis SCF must succeed");
    let mut scalar_run = del_fixed.run.into_scalar().unwrap();
    scalar_run.outcome.result.materialize_orbitals().unwrap();
    let state_fixed = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_active,
        electronic: ElectronicState::Fixed(&scalar_run.outcome.result),
        density_floor: None,
        symmetry: &[],
    };
    assert_hubbard_rejected(frozen_stress(&state_fixed), "Fixed frozen_stress");
    assert_hubbard_rejected(stress(&state_fixed), "Fixed stress");

    // 3. Inactive U = 0 (HubbardModel::active() == false): both direct routes succeed
    //    and match the non-Hubbard mixed-basis stress tensor.
    let hub_u0 = hubbard_model(0.0, 0.0, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    assert!(!hub_u0.active());
    let opts_u0 = make_opts(Some(hub_u0.clone()));

    let conv_u0 = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        ecut_pw,
        Some(mb.clone()),
        Some(hub_u0),
        None,
        kpts.clone(),
        thresh,
    );
    let conv_none = run_fd_electronic(
        &cell,
        &atoms,
        &m_pp,
        &o_pp,
        ecut_pw,
        Some(mb),
        None,
        None,
        kpts,
        thresh,
    );
    let state_u0 = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_u0,
        electronic: ElectronicState::Reference(&conv_u0),
        density_floor: None,
        symmetry: &[],
    };
    let state_none = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_none,
        electronic: ElectronicState::Reference(&conv_none),
        density_floor: None,
        symmetry: &[],
    };

    let s_frozen_u0 = frozen_stress(&state_u0).expect("U=0 direct frozen_stress must succeed");
    let s_frozen_none =
        frozen_stress(&state_none).expect("no-Hubbard direct frozen_stress must succeed");
    let s_full_u0 = stress(&state_u0).expect("U=0 direct stress must succeed");
    let s_full_none = stress(&state_none).expect("no-Hubbard direct stress must succeed");

    for a in 0..3 {
        for b in 0..3 {
            assert!(s_frozen_u0.values[a][b].is_finite());
            assert!(s_full_u0.values[a][b].is_finite());
            let d_frozen = (s_frozen_u0.values[a][b] - s_frozen_none.values[a][b]).abs();
            let d_full = (s_full_u0.values[a][b] - s_full_none.values[a][b]).abs();
            assert!(
                d_frozen <= 1e-12,
                "U=0 vs no-Hubbard frozen_stress[{a}][{b}] mismatch: {d_frozen:e}"
            );
            assert!(
                d_full <= 1e-12,
                "U=0 vs no-Hubbard stress[{a}][{b}] mismatch: {d_full:e}"
            );
        }
    }
}
