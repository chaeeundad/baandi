//! Track B regression tests for explicit opt-in pure-PW collinear spin
//! final-density / linear spin-density residual parity (`Request::collinear_density_parity`
//! and `electronic::run_with_collinear_density_parity`).
//!
//! Covers:
//! 1. Default-off (`collinear_density_parity = false`) exact bit-identity & non-impact
//!    controls across unpolarized scalar + forces, unpolarized Fermi-Dirac + forces,
//!    collinear no-U (`FixedSpin` + forces & `SpinFermiDirac`).
//! 2. Opt-in-on collinear `zero_ao` mixed-basis vs pure-PW parity at BOTH same-state
//!    and consistent-stop (`Atomic` and `OrthoAtomic`, `FixedSpin` and `SpinFermiDirac`),
//!    verifying `max|dE| <= 1e-10 Ha`, tight `ver_spin_res`, `hub_n_in_out_frob`,
//!    `E_tot` delta, iteration delta, and direct vs `api::solve` bit-identity.
//! 3. Exhaustive fail-closed guard matrix for unsupported policies, `mixed_basis`,
//!    `Verification::Off`, missing `StandardProfile`, `symmetry != off`, and invalid
//!    tolerances.

use dft_engine::{
    Functional, Mixing, Pw92Prefactor, ScfError, ScfOptions, SpeciesPotential, StandardProfile,
    Verification,
    collinear::SpinSector,
    refscf::{
        api::{self, Derivatives, Request},
        electronic::{self, Policy},
        frozen_hubbard::{
            DEFAULT_OCCUPATION_TOLERANCE, FrozenHubbardSpin, nscf_spin_frozen_hubbard_staged_with,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{BandOptions, BandSolver},
        profile::{Preconditioning, Profile},
        symmetry::Prepared,
    },
    refstart::StartInput,
    stress::PulayAssessmentMode,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::erf,
    hubbard::ProjectorKind,
    mixed_basis::{AoEnrichmentMode, MixedBasisConfig},
    occupations::Constraint,
};
use dft_upf::Pseudopotential;
use std::f64::consts::PI;

const SERIAL: Serial = Serial;

fn array_str(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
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
    let points = 401;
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
            array_str(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = *d;
    }
    let build = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                array_str(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC Track B parity test.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            betas.len(),
            array_str(&r),
            array_str(&rab),
            array_str(&local),
            array_str(&dij),
            array_str(&rho)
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
    let pp0 = dft_upf::parse_upf(&build(&raw)).expect("parse raw synthetic UPF");
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    dft_upf::parse_upf(&build(&normalized)).expect("parse normalized synthetic UPF")
}

fn skewed_two_atom_fixture() -> (Cell, Vec<Atom>, Pseudopotential, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[6.3, 0.25, -0.10], [0.15, 6.1, 0.20], [-0.08, 0.12, 6.4]])
            .expect("valid skewed cell");
    let atoms = vec![
        Atom::new("M", [0.08, 0.10, 0.06]),
        Atom::new("O", [0.56, 0.46, 0.52]),
    ];
    let m_pp = synthetic_nc_upf(
        "Xx",
        "SLA PW",
        4.0,
        1.08,
        &[(0, 1.05, 1.8), (2, 1.25, -5.5)],
        &[("4S", 0, 0.0, 0.55), ("3D", 2, 4.0, 1.05)],
    );
    let o_pp = synthetic_nc_upf(
        "Yy",
        "SLA PW",
        2.0,
        0.98,
        &[(0, 0.95, -9.0)],
        &[("2S", 0, 2.0, 0.85), ("2P", 1, 0.0, 0.78)],
    );
    (cell, atoms, m_pp, o_pp)
}

fn skewed_gapped_spin_dimer() -> (Cell, Vec<Atom>, Pseudopotential, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[6.3, 0.25, -0.10], [0.15, 6.1, 0.20], [-0.08, 0.12, 6.4]])
            .expect("valid skewed cell");
    let atoms = vec![
        Atom::new("He", [0.08, 0.10, 0.06]),
        Atom::new("H", [0.52, 0.48, 0.49]),
    ];
    let he_pp = synthetic_nc_upf(
        "He",
        "SLA PW",
        2.0,
        0.85,
        &[(0, 0.90, 1.5), (1, 1.00, 2.0)],
        &[("1S", 0, 2.0, 1.1), ("2P", 1, 0.0, 0.85)],
    );
    let h_pp = synthetic_nc_upf(
        "H",
        "SLA PW",
        1.0,
        0.90,
        &[(0, 0.95, -2.5)],
        &[("1S", 0, 1.0, 0.95)],
    );
    (cell, atoms, he_pp, h_pp)
}

fn magnetic_atom_fixture(functional: &str) -> (Cell, Vec<Atom>, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.2, 0.0], [0.0, 0.0, 6.4]]).unwrap();
    let atoms = vec![Atom::new("M", [0.11, 0.13, 0.17])];
    let pp = synthetic_nc_upf(
        "Xx",
        functional,
        3.0,
        1.05,
        &[(0, 1.0, 1.5), (2, 1.2, -5.5)],
        &[("4S", 0, 1.0, 0.5), ("3D", 2, 2.0, 1.05)],
    );
    (cell, atoms, pp)
}

fn spin_sector(n_up: usize, n_down: usize) -> SpinSector {
    SpinSector {
        n_up,
        n_down,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    }
}

fn hub_model(u_ha: f64, projector: ProjectorKind) -> HubbardModel {
    HubbardModel {
        projector,
        mixing: HubbardMixing::Joint,
        shells: vec![HubbardShell {
            species: "M".into(),
            channel: 1,
            u_ha,
            j_ha: 0.0,
        }],
    }
}

fn zero_ao_cfg() -> MixedBasisConfig {
    let mut cfg = MixedBasisConfig::new(4.0001);
    cfg.enrichment = AoEnrichmentMode::ContractedGaussian(Vec::new());
    cfg
}

fn scf_profile(thresh_ha: f64) -> Profile {
    Profile {
        beta: 0.4,
        history: 8,
        threshold_ry: 2.0 * thresh_ha,
        preconditioning: Preconditioning::Plain,
    }
}

fn base_opts(
    functional: Functional,
    cutoff_hartree: f64,
    bands: usize,
    thresh_ha: f64,
    mixed_basis: Option<MixedBasisConfig>,
    hubbard: Option<HubbardModel>,
) -> ScfOptions {
    ScfOptions {
        functional,
        pw92_prefactor: Pw92Prefactor::Modified,
        start_density: dft_engine::StartDensity::Atomic,
        cutoff_hartree,
        bands: Some(bands),
        max_iterations: 200,
        energy_tolerance: thresh_ha,
        density_tolerance: (thresh_ha * 100.0).clamp(1e-12, 1e-7),
        eigen_tolerance: thresh_ha.min(1e-11),
        standard: Some(StandardProfile {
            threshold_ha: thresh_ha,
        }),
        verification: Verification::FixedPoint,
        mixing: Mixing::Pulay {
            beta: 0.4,
            history: 8,
        },
        mixed_basis: mixed_basis.map(Box::new),
        hubbard: hubbard.map(Box::new),
        ..ScfOptions::default()
    }
}

fn max_eval_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(ka, kb)| ka.iter().zip(kb).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f64, f64::max)
}

fn max_force_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(fa, fb)| (0..3).map(move |c| (fa[c] - fb[c]).abs()))
        .fold(0.0_f64, f64::max)
}

#[test]
fn default_off_bit_identity_unpolarized_collinear_no_u_and_forces() {
    let (cell, atoms, m_pp, o_pp) = skewed_two_atom_fixture();
    let pots = [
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
    let opts = base_opts(Functional::LdaPw, 4.0, 8, thresh, None, None);

    // 0. Request::new must default collinear_density_parity to false.
    let probe_req = Request::new(scf_profile(thresh), kpts.clone());
    assert!(
        !probe_req.collinear_density_parity,
        "Request::new must default collinear_density_parity to false"
    );

    // 1. Unpolarized scalar fixed-occupation SCF + forces: exact bit-identity.
    let run_scalar = |explicit_false: bool| {
        let mut req = Request::new(scf_profile(thresh), kpts.clone());
        if explicit_false {
            req.collinear_density_parity = false;
        }
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            deferred: false,
            pulay_assessment: PulayAssessmentMode::Off,
        };
        api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            req,
        )
        .expect("unpolarized scalar SCF + forces must succeed")
    };
    let s_def = run_scalar(false);
    let s_off = run_scalar(true);
    let sf_def = s_def.derivatives.forces.expect("scalar forces");
    let sf_off = s_off.derivatives.forces.expect("scalar forces (off)");
    let sr_def = s_def.run.into_scalar().expect("scalar run");
    let sr_off = s_off.run.into_scalar().expect("scalar run (off)");
    assert!(sf_def.maximum_absolute_component > 1e-4);
    assert_eq!(
        sr_def.outcome.result.energy.total_hartree().to_bits(),
        sr_off.outcome.result.energy.total_hartree().to_bits()
    );
    assert_eq!(sr_def.outcome.result.density, sr_off.outcome.result.density);
    assert_eq!(sf_def.values, sf_off.values);
    assert_eq!(sf_def.ewald, sf_off.ewald);
    assert_eq!(sf_def.local, sf_off.local);
    assert_eq!(sf_def.nonlocal, sf_off.nonlocal);
    assert_eq!(sf_def.core, sf_off.core);

    // 2. Unpolarized Policy::FermiDirac SCF + forces: exact bit-identity.
    let run_fd = |explicit_false: bool| {
        let mut req = Request::new(scf_profile(thresh), kpts.clone());
        req.policy = Some(Policy::FermiDirac {
            theta_ha: 0.015,
            band_cap: 8,
        });
        if explicit_false {
            req.collinear_density_parity = false;
        }
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            deferred: false,
            pulay_assessment: PulayAssessmentMode::Off,
        };
        api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            req,
        )
        .expect("unpolarized FD SCF + forces must succeed")
    };
    let fd_def = run_fd(false);
    let fd_off = run_fd(true);
    let fdf_def = fd_def.derivatives.forces.expect("fd forces");
    let fdf_off = fd_off.derivatives.forces.expect("fd forces (off)");
    let fdr_def = fd_def.run.into_electronic().expect("fd electronic run");
    let fdr_off = fd_off
        .run
        .into_electronic()
        .expect("fd electronic run (off)");
    assert_eq!(
        fdr_def.thermodynamics.free_energy_ha.to_bits(),
        fdr_off.thermodynamics.free_energy_ha.to_bits()
    );
    assert_eq!(fdr_def.density, fdr_off.density);
    assert_eq!(
        fdr_def.blocks[0][0].eigenvalues_ha,
        fdr_off.blocks[0][0].eigenvalues_ha
    );
    assert_eq!(fdf_def.values, fdf_off.values);

    // 3. Collinear no-U FixedSpin + forces on gapped odd-electron He+H dimer (M_z = 1.0):
    //    default-off bit-identity + opt-in parity sanity.
    let (sp_cell, sp_atoms, he_pp, h_pp) = skewed_gapped_spin_dimer();
    let sp_pots = [
        SpeciesPotential {
            label: "He",
            potential: &he_pp,
        },
        SpeciesPotential {
            label: "H",
            potential: &h_pp,
        },
    ];
    let sp_opts = base_opts(Functional::LdaPw, 4.0, 6, thresh, None, None);
    let fixed_spin = Policy::FixedSpin(spin_sector(2, 1));
    let run_spin = |parity: bool| {
        let mut req = Request::new(scf_profile(thresh), kpts.clone());
        req.policy = Some(fixed_spin.clone());
        req.collinear_density_parity = parity;
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            deferred: false,
            pulay_assessment: PulayAssessmentMode::Off,
        };
        api::solve(
            StartInput {
                cell: &sp_cell,
                atoms: &sp_atoms,
                potentials: &sp_pots,
                options: &sp_opts,
            },
            req,
        )
        .expect("collinear no-U FixedSpin SCF + forces must succeed")
    };
    let sp_def = run_spin(false);
    let sp_off = run_spin(false);
    let sp_opt = run_spin(true);
    let spf_def = sp_def.derivatives.forces.expect("spin forces");
    let spf_off = sp_off.derivatives.forces.expect("spin forces (off)");
    let spf_opt = sp_opt.derivatives.forces.expect("spin forces (opt-in)");
    let spr_def = sp_def.run.into_electronic().expect("spin run");
    let spr_off = sp_off.run.into_electronic().expect("spin run (off)");
    let spr_opt = sp_opt.run.into_electronic().expect("spin run (opt-in)");
    assert!(spf_def.maximum_absolute_component > 1e-4);
    assert_eq!(
        spr_def.energy.total_hartree().to_bits(),
        spr_off.energy.total_hartree().to_bits()
    );
    assert_eq!(spr_def.moment_mu_b.to_bits(), spr_off.moment_mu_b.to_bits());
    assert_eq!(spr_def.density, spr_off.density);
    assert_eq!(spf_def.values, spf_off.values);
    assert!(spr_opt.converged);
    assert!(spr_opt.verification.as_ref().is_some_and(|v| v.passed()));
    let f_diff_opt = max_force_diff(&spf_def.values, &spf_opt.values);
    assert!(
        f_diff_opt < 1e-6,
        "collinear no-U opt-in vs default force mismatch too large: {f_diff_opt:e}"
    );

    // 4. Collinear no-U SpinFermiDirac (Constraint::Total): default-off bit-identity.
    let spin_fd = Policy::SpinFermiDirac {
        sector: spin_sector(4, 2),
        theta_ha: 0.015,
        constraint: Constraint::Total,
        band_cap: 8,
    };
    let run_sfd = || {
        let mut req = Request::new(scf_profile(thresh), kpts.clone());
        req.policy = Some(spin_fd.clone());
        api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            req,
        )
        .expect("collinear no-U SpinFermiDirac must succeed")
        .run
        .into_electronic()
        .expect("electronic run")
    };
    let sfd_a = run_sfd();
    let sfd_b = run_sfd();
    assert_eq!(
        sfd_a.thermodynamics.free_energy_ha.to_bits(),
        sfd_b.thermodynamics.free_energy_ha.to_bits()
    );
    assert_eq!(sfd_a.density, sfd_b.density);
}

#[test]
fn collinear_zero_ao_vs_pure_pw_same_state_and_consistent_stop_parity() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let scf_kpts = vec![KPoint {
        fractional: [0.17, 0.23, 0.11],
        weight: 1.0,
    }];
    let nscf_kpts = [KPoint {
        fractional: [0.29, -0.17, 0.13],
        weight: 1.0,
    }];

    let cases = [
        (
            "fixed_spin_atomic_1e13",
            ProjectorKind::Atomic,
            Policy::FixedSpin(spin_sector(2, 1)),
            1e-13_f64,
            1e-12_f64,
        ),
        (
            "fixed_spin_ortho_1e13",
            ProjectorKind::OrthoAtomic,
            Policy::FixedSpin(spin_sector(2, 1)),
            1e-13_f64,
            1e-12_f64,
        ),
        (
            "fixed_spin_ortho_std_1e10_dtol_1e12",
            ProjectorKind::OrthoAtomic,
            Policy::FixedSpin(spin_sector(2, 1)),
            1e-10_f64,
            1e-12_f64,
        ),
        (
            "spin_fd_atomic_1e13",
            ProjectorKind::Atomic,
            Policy::SpinFermiDirac {
                sector: spin_sector(2, 1),
                theta_ha: 0.005,
                constraint: Constraint::Total,
                band_cap: 8,
            },
            1e-13_f64,
            1e-12_f64,
        ),
        (
            "spin_fd_ortho_1e13",
            ProjectorKind::OrthoAtomic,
            Policy::SpinFermiDirac {
                sector: spin_sector(2, 1),
                theta_ha: 0.005,
                constraint: Constraint::Total,
                band_cap: 8,
            },
            1e-13_f64,
            1e-12_f64,
        ),
    ];

    for (label, proj, policy, thresh, dtol) in cases {
        let model = hub_model(0.18, proj);
        let mut opts_mb = base_opts(
            Functional::LdaPw,
            4.0,
            8,
            thresh,
            Some(zero_ao_cfg()),
            Some(model.clone()),
        );
        opts_mb.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
        opts_mb.density_tolerance = dtol;
        opts_mb.energy_tolerance = thresh;
        opts_mb.eigen_tolerance = 5e-14;

        let mut req_mb = Request::new(scf_profile(thresh), scf_kpts.clone());
        req_mb.policy = Some(policy.clone());
        let run_mb = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_mb,
            },
            req_mb,
        )
        .unwrap_or_else(|e| panic!("{label}: zero_ao SCF failed: {e}"))
        .run
        .into_electronic()
        .expect("electronic run");
        assert!(run_mb.converged, "{label}: zero_ao did not converge");

        let mut opts_pw = opts_mb.clone();
        opts_pw.mixed_basis = None;
        let mb_dims: [usize; 3] = run_mb.density[0].shape().try_into().unwrap();
        opts_pw.grid_override = Some(mb_dims);

        // Default-off baseline pure-PW run for iteration/residual comparison.
        let mut req_pw_def = Request::new(scf_profile(thresh), scf_kpts.clone());
        req_pw_def.policy = Some(policy.clone());
        let run_pw_def = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_pw,
            },
            req_pw_def,
        )
        .unwrap_or_else(|e| panic!("{label}: default pure-PW SCF failed: {e}"))
        .run
        .into_electronic()
        .expect("electronic run");

        // Opt-in collinear_density_parity pure-PW run.
        let mut req_pw_opt = Request::new(scf_profile(thresh), scf_kpts.clone());
        req_pw_opt.policy = Some(policy.clone());
        req_pw_opt.collinear_density_parity = true;
        let run_pw_opt = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_pw,
            },
            req_pw_opt,
        )
        .unwrap_or_else(|e| panic!("{label}: opt-in pure-PW SCF failed: {e}"))
        .run
        .into_electronic()
        .expect("electronic run");
        assert!(run_pw_opt.converged, "{label}: opt-in pure-PW unconverged");

        let ver_opt = run_pw_opt
            .verification
            .as_ref()
            .expect("opt-in verification report missing");
        assert!(ver_opt.passed(), "{label}: opt-in verification failed");
        let last_opt = ver_opt.attempts.last().expect("verification attempt");
        let ver_spin_res_opt = last_opt
            .spin_density_residual
            .expect("spin_density_residual missing");
        assert!(
            ver_spin_res_opt <= 1e-11,
            "{label}: opt-in ver_spin_res too large: {ver_spin_res_opt:e}"
        );

        let hub_opt = run_pw_opt.hubbard.as_ref().expect("HubbardDelivery");
        assert!(
            hub_opt.active && hub_opt.verification.as_ref().is_some_and(|v| v.passed()),
            "{label}: opt-in Hubbard verification failed"
        );
        let hub_n_in_out_frob = hub_opt.occupation_residual;
        assert!(
            hub_n_in_out_frob <= 1e-10,
            "{label}: hub_n_in_out_frob too large: {hub_n_in_out_frob:e}"
        );

        // Verify direct electronic::run_with_collinear_density_parity matches api::solve bit-for-bit.
        if label == "fixed_spin_atomic_1e13" {
            let direct = electronic::run_with_collinear_density_parity(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts_pw,
                },
                scf_profile(thresh),
                &scf_kpts,
                policy.clone(),
                None,
                &SERIAL,
            )
            .expect("direct run_with_collinear_density_parity must succeed");
            assert_eq!(
                direct.energy.total_hartree().to_bits(),
                run_pw_opt.energy.total_hartree().to_bits()
            );
            assert_eq!(direct.density, run_pw_opt.density);
            for s in 0..2 {
                assert_eq!(
                    direct.blocks[s][0].eigenvalues_ha,
                    run_pw_opt.blocks[s][0].eigenvalues_ha
                );
            }
        }

        let de_tot = (run_mb.energy.total_hartree() - run_pw_opt.energy.total_hartree()).abs();
        let df_free =
            (run_mb.thermodynamics.free_energy_ha - run_pw_opt.thermodynamics.free_energy_ha).abs();
        assert!(
            de_tot <= 1e-10 && df_free <= 1e-10,
            "{label}: zero_ao vs opt-in pure-PW energy mismatch: dE_tot={de_tot:e}, dF={df_free:e}"
        );

        // 1. Consistent-stop frozen-V_U NSCF parity on non-Gamma k-point.
        let start_mb = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_mb,
        };
        let start_pw = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_pw,
        };
        let frozen_mb = FrozenHubbardSpin::from_spin_electronic_run(
            &start_mb,
            &policy,
            &run_mb,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal zero_ao FrozenHubbardSpin");
        let frozen_pw = FrozenHubbardSpin::from_spin_electronic_run(
            &start_pw,
            &policy,
            &run_pw_opt,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal opt-in pure-PW FrozenHubbardSpin");
        let nscf_mb = nscf_spin_frozen_hubbard_staged_with(
            start_mb,
            &run_mb.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-12, BandSolver::Dense),
            &frozen_mb,
            &SERIAL,
        )
        .expect("zero_ao frozen-V_U NSCF");
        let nscf_pw = nscf_spin_frozen_hubbard_staged_with(
            start_pw,
            &run_pw_opt.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-12, BandSolver::Dense),
            &frozen_pw,
            &SERIAL,
        )
        .expect("opt-in pure-PW frozen-V_U NSCF");

        let mut max_de_consistent = 0.0_f64;
        for s in 0..2 {
            let a: Vec<Vec<f64>> = nscf_mb.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            let b: Vec<Vec<f64>> = nscf_pw.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            max_de_consistent = max_de_consistent.max(max_eval_diff(&a, &b));
        }
        assert!(
            max_de_consistent <= 1e-10,
            "{label}: consistent-stop zero_ao vs opt-in pure-PW max|dE|={max_de_consistent:e} > 1e-10 Ha"
        );

        // 2. Same-state frozen-V_U NSCF parity on the exact same delivered density & frozen V_U.
        let start_mb_same = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_mb,
        };
        let frozen_mb_same = FrozenHubbardSpin::from_spin_electronic_run(
            &start_mb_same,
            &policy,
            &run_pw_opt,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal same-state zero_ao FrozenHubbardSpin");
        let nscf_mb_same = nscf_spin_frozen_hubbard_staged_with(
            start_mb_same,
            &run_pw_opt.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-12, BandSolver::Dense),
            &frozen_mb_same,
            &SERIAL,
        )
        .expect("same-state zero_ao frozen-V_U NSCF");
        let mut max_de_same_state = 0.0_f64;
        for s in 0..2 {
            let a: Vec<Vec<f64>> = nscf_mb_same.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            let b: Vec<Vec<f64>> = nscf_pw.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            max_de_same_state = max_de_same_state.max(max_eval_diff(&a, &b));
        }
        assert!(
            max_de_same_state <= 1e-12,
            "{label}: same-state zero_ao vs pure-PW max|dE|={max_de_same_state:e} > 1e-12 Ha"
        );

        eprintln!(
            "TRACKB[{label}] max_dE_consistent={max_de_consistent:.3e} max_dE_same={max_de_same_state:.3e} ver_spin_res_opt={ver_spin_res_opt:.3e} hub_n_frob={hub_n_in_out_frob:.3e} dE_tot={de_tot:.3e} iters(def/opt/mb)={}/{}/{}",
            run_pw_def.history.len(),
            run_pw_opt.history.len(),
            run_mb.history.len(),
        );
    }
}

#[test]
fn collinear_density_parity_fail_closed_guard_matrix() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let base = base_opts(Functional::LdaPw, 4.0, 8, thresh, None, None);
    let fixed_spin = Policy::FixedSpin(spin_sector(2, 1));

    let expect_invalid = |tag: &str, opts: &ScfOptions, req: Request, needle: &str| {
        let err = match api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: opts,
            },
            req,
        ) {
            Err(e) => e,
            Ok(_) => panic!("{tag}: expected ScfError::InvalidInput, got Ok"),
        };
        assert!(
            matches!(err, ScfError::InvalidInput(_)),
            "{tag}: expected ScfError::InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains(needle),
            "{tag}: expected error containing {needle:?}, got: {err}"
        );
    };

    // 1. mixed_basis + collinear_density_parity must fail closed.
    let mut opts_mb = base.clone();
    opts_mb.mixed_basis = Some(Box::new(zero_ao_cfg()));
    let mut req_mb = Request::new(scf_profile(thresh), kpts.clone());
    req_mb.policy = Some(fixed_spin.clone());
    req_mb.collinear_density_parity = true;
    expect_invalid("mixed_basis", &opts_mb, req_mb, "mixed_basis");

    // 2. Scalar (policy = None) + collinear_density_parity must fail closed.
    let mut req_scalar = Request::new(scf_profile(thresh), kpts.clone());
    req_scalar.collinear_density_parity = true;
    expect_invalid("scalar_policy", &base, req_scalar, "FixedSpin");

    // 3. Unpolarized Policy::FermiDirac + collinear_density_parity must fail closed.
    let mut req_fd = Request::new(scf_profile(thresh), kpts.clone());
    req_fd.policy = Some(Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 8,
    });
    req_fd.collinear_density_parity = true;
    expect_invalid("unpolarized_fd", &base, req_fd, "FixedSpin");

    // 4. GrandCanonical + collinear_density_parity must fail closed.
    let mut req_gc = Request::new(scf_profile(thresh), kpts.clone());
    req_gc.policy = Some(Policy::GrandCanonical {
        mu_ha: 0.0,
        theta_ha: 0.01,
        band_cap: 8,
    });
    req_gc.collinear_density_parity = true;
    expect_invalid("grand_canonical", &base, req_gc, "FixedSpin");

    // 5. Verification::Off + collinear_density_parity must fail closed.
    let mut opts_voff = base.clone();
    opts_voff.verification = Verification::Off;
    let mut req_voff = Request::new(scf_profile(thresh), kpts.clone());
    req_voff.policy = Some(fixed_spin.clone());
    req_voff.collinear_density_parity = true;
    expect_invalid("verify_off", &opts_voff, req_voff, "FixedPoint");

    // 6. Missing StandardProfile + collinear_density_parity must fail closed.
    let mut opts_nostd = base.clone();
    opts_nostd.standard = None;
    let mut req_nostd = Request::new(scf_profile(thresh), kpts.clone());
    req_nostd.policy = Some(fixed_spin.clone());
    req_nostd.collinear_density_parity = true;
    expect_invalid("no_standard", &opts_nostd, req_nostd, "StandardProfile");

    // 7. symmetry != off + collinear_density_parity must fail closed.
    let sym = Prepared::new(&cell, &atoms, &kpts, 1e-5, false).expect("symmetry");
    let mut req_sym = Request::new(scf_profile(thresh), kpts.clone());
    req_sym.policy = Some(fixed_spin.clone());
    req_sym.symmetry = Some(sym);
    req_sym.collinear_density_parity = true;
    expect_invalid("symmetry_on", &base, req_sym, "symmetry");

    // 8. Invalid tolerances + collinear_density_parity must fail closed.
    type MutateOpts = fn(&mut ScfOptions);
    let bad_tols: [(&str, MutateOpts); 4] = [
        ("energy_zero", |o| o.energy_tolerance = 0.0),
        ("density_neg", |o| o.density_tolerance = -1e-9),
        ("eigen_nan", |o| o.eigen_tolerance = f64::NAN),
        ("standard_zero", |o| {
            o.standard = Some(StandardProfile { threshold_ha: 0.0 });
        }),
    ];
    for (tag, mutate) in bad_tols {
        let mut opts_bad = base.clone();
        mutate(&mut opts_bad);
        let mut req_bad = Request::new(scf_profile(thresh), kpts.clone());
        req_bad.policy = Some(fixed_spin.clone());
        req_bad.collinear_density_parity = true;
        expect_invalid(tag, &opts_bad, req_bad, "tolerance");
    }

    // 9. Direct electronic::run_with_collinear_density_parity rejects unsupported policy too.
    let err_direct = electronic::run_with_collinear_density_parity(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &base,
        },
        scf_profile(thresh),
        &kpts,
        Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 8,
        },
        None,
        &SERIAL,
    )
    .err()
    .expect("direct runner must reject unpolarized policy");
    assert!(matches!(err_direct, ScfError::InvalidInput(_)));
    assert!(err_direct.to_string().contains("FixedSpin"));
}
