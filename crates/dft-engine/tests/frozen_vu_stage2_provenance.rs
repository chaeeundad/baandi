//! Stage 2 engine provenance & fail-closed guard tests (`META-1`, `META-2`,
//! `META-3`, `META-4`, `GAP-5`, `GAP-6`).
//!
//! Deliberately avoids duplicating the existing tamper/sensitivity suite in
//! `frozen_vu_bands_dos.rs`; focuses strictly on the new Stage 2 provenance
//! bindings, verified-SCF enforcement, and silent-drop guard closures.

use dft_engine::{
    Functional, Pw92Prefactor, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    refscf::{
        api::{self, Request},
        electronic::Policy,
        frozen_hubbard::{
            DEFAULT_INSULATOR_MIN_GAP_HA, DEFAULT_OCCUPATION_TOLERANCE, FrozenHubbard,
            mixed_basis_descriptor, polish_fixed_insulator_hubbard_staged,
            solve_fixed_insulator_hubbard_staged,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::BandSolver,
        profile::Profile,
    },
    refstart::StartInput,
    response::{
        self, DielectricOptions,
        crpa::{CrpaOptions, crpa_projected_with},
        rpa::{NoQStore, RpaOptions, rpa_with},
        subspace::{SubspaceOptions, subspace_with},
        wannier::{
            GaugeImportCheck, WannierExportOptions, WannierImportOptions,
            subspace_from_wannier_with, wannier_export_with,
        },
    },
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::{Array3, erf},
    hubbard::ProjectorKind,
    mixed_basis::{AoEnrichmentMode, GaussianShellSpec, MixedBasisConfig},
};
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

const SERIAL: Serial = Serial;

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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC stage2 provenance test.</PP_INFO>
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

fn insulator_fixture() -> (Cell, Vec<Atom>, Pseudopotential, Pseudopotential) {
    let cell = Cell::from_user_rows_bohr([[7.4, 0.25, 0.15], [0.10, 7.6, 0.20], [0.20, 0.12, 7.8]])
        .unwrap();
    let atoms = vec![
        Atom::new("M", [0.05, 0.03, 0.04]),
        Atom::new("X", [0.52, 0.49, 0.51]),
    ];
    let pp_m = synthetic_upf(
        "He",
        "SLA PW",
        2.0,
        1.15,
        &[(0, 1.0, 0.25), (1, 1.1, 0.15)],
        &[("2S", 0, 2.0, 0.65), ("2P", 1, 0.0, 0.55)],
    );
    let pp_x = synthetic_upf(
        "He",
        "SLA PW",
        2.0,
        1.05,
        &[(0, 0.95, 0.20)],
        &[("1S", 0, 2.0, 0.80)],
    );
    (cell, atoms, pp_m, pp_x)
}

fn hubbard_model(u_ha: f64, projector: ProjectorKind) -> HubbardModel {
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

fn scf_profile(thresh_ha: f64) -> Profile {
    let mut p = Profile::from_standard_ha(thresh_ha).unwrap();
    p.beta = 0.4;
    p.history = 10;
    p
}

fn base_options(
    mb_cfg: Option<MixedBasisConfig>,
    hub: Option<HubbardModel>,
    verification: Verification,
) -> ScfOptions {
    ScfOptions {
        functional: Functional::LdaPw,
        pw92_prefactor: Pw92Prefactor::Modified,
        cutoff_hartree: 4.5,
        mixed_basis: mb_cfg.map(Box::new),
        hubbard: hub.map(Box::new),
        bands: Some(7),
        max_iterations: 120,
        threads: 1,
        standard: Some(StandardProfile { threshold_ha: 1e-9 }),
        verification,
        ..Default::default()
    }
}

#[test]
fn stage2_meta1_functional_pw92_upf_digest_provenance() {
    let (cell, atoms, pp_m, pp_x) = insulator_fixture();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &pp_m,
        },
        SpeciesPotential {
            label: "X",
            potential: &pp_x,
        },
    ];
    let mb = MixedBasisConfig::new(6.0);
    let opts = base_options(
        Some(mb),
        Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
        Verification::FixedPoint,
    );
    let kpts = vec![KPoint {
        fractional: [0.13, 0.27, -0.19],
        weight: 1.0,
    }];
    let raw = solve_fixed_insulator_hubbard_staged(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        },
        scf_profile(1e-9),
        &kpts,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap();
    assert!(raw.converged);
    assert!(raw.scf_verified);

    let polished = polish_fixed_insulator_hubbard_staged(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        },
        raw,
        DEFAULT_OCCUPATION_TOLERANCE,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        1e-11,
        BandSolver::Davidson,
        &SERIAL,
    )
    .unwrap();
    let frozen = polished.frozen();
    assert_eq!(frozen.functional(), Functional::LdaPw);
    assert_eq!(frozen.pw92_prefactor(), Pw92Prefactor::Modified);
    assert!(!frozen.allow_functional_override());
    assert_eq!(frozen.potential_digests().len(), 2);
    assert!(frozen.scf_verified());
    assert!(frozen.max_imag_n().is_finite() && frozen.max_imag_n() >= 0.0);

    // Matching input validates cleanly.
    frozen
        .validate_against(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            polished.density(),
        )
        .unwrap();

    // 1. Mismatched Functional fails closed.
    let mut bad_func = opts.clone();
    bad_func.functional = Functional::Pbe;
    let err = frozen
        .validate_against(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &bad_func,
            },
            polished.density(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("functional mismatch"),
        "expected functional mismatch, got: {err}"
    );

    // 2. Mismatched Pw92Prefactor fails closed.
    let mut bad_pw92 = opts.clone();
    bad_pw92.pw92_prefactor = Pw92Prefactor::Original;
    let err = frozen
        .validate_against(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &bad_pw92,
            },
            polished.density(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("pw92_prefactor mismatch"),
        "expected pw92_prefactor mismatch, got: {err}"
    );

    // 3. Mismatched allow_functional_override fails closed.
    let mut bad_ovr = opts.clone();
    bad_ovr.allow_functional_override = true;
    let err = frozen
        .validate_against(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &bad_ovr,
            },
            polished.density(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("allow_functional_override mismatch"),
        "expected allow_functional_override mismatch, got: {err}"
    );

    // 4. Mismatched UPF (perturbed local potential radius rc on X, same AO labels) fails closed.
    let pp_x_alt = synthetic_upf(
        "He",
        "SLA PW",
        2.0,
        1.10, // altered local core radius
        &[(0, 0.95, 0.20)],
        &[("1S", 0, 2.0, 0.80)],
    );
    let alt_pots = [
        SpeciesPotential {
            label: "M",
            potential: &pp_m,
        },
        SpeciesPotential {
            label: "X",
            potential: &pp_x_alt,
        },
    ];
    let alt_in = StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &alt_pots,
        options: &opts,
    };
    let err = frozen
        .validate_against(&alt_in, polished.density())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("pseudopotential/UPF digest mismatch"),
        "expected UPF digest mismatch, got: {err}"
    );
}

#[test]
fn stage2_meta2_contracted_gaussian_descriptor_binding() {
    let mut mb_a = MixedBasisConfig::new(6.0);
    mb_a.enrichment = AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
        species: "M".into(),
        l: 1,
        alpha_bohr_inv2: 0.8,
    }]);
    let mut mb_b = MixedBasisConfig::new(6.0);
    mb_b.enrichment = AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
        species: "M".into(),
        l: 1,
        alpha_bohr_inv2: 0.9,
    }]);
    let mut mb_c = MixedBasisConfig::new(6.0);
    mb_c.enrichment = AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
        species: "M".into(),
        l: 0,
        alpha_bohr_inv2: 0.8,
    }]);

    let da = mixed_basis_descriptor(Some(&mb_a));
    let db = mixed_basis_descriptor(Some(&mb_b));
    let dc = mixed_basis_descriptor(Some(&mb_c));
    assert_ne!(
        da, db,
        "distinct Gaussian alpha must produce distinct descriptors"
    );
    assert_ne!(
        da, dc,
        "distinct Gaussian l must produce distinct descriptors"
    );
    assert!(da.contains("contracted_gaussian["));

    let (cell, atoms, pp_m, pp_x) = insulator_fixture();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &pp_m,
        },
        SpeciesPotential {
            label: "X",
            potential: &pp_x,
        },
    ];
    let opts_a = base_options(
        Some(mb_a),
        Some(hubbard_model(0.15, ProjectorKind::Atomic)),
        Verification::FixedPoint,
    );
    let opts_b = base_options(
        Some(mb_b),
        Some(hubbard_model(0.15, ProjectorKind::Atomic)),
        Verification::FixedPoint,
    );
    let kpts = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let raw = solve_fixed_insulator_hubbard_staged(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_a,
        },
        scf_profile(1e-9),
        &kpts,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap();
    let frozen = raw
        .freeze(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_a,
            },
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .unwrap();
    let err = frozen
        .validate_against(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_b,
            },
            &raw.density,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("mixed_basis descriptor mismatch"),
        "expected Gaussian shell descriptor mismatch, got: {err}"
    );
}

#[test]
fn stage2_meta3_unverified_scf_fails_closed() {
    let (cell, atoms, pp_m, pp_x) = insulator_fixture();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &pp_m,
        },
        SpeciesPotential {
            label: "X",
            potential: &pp_x,
        },
    ];
    let kpts = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];

    // Both pure-PW and PW+AO unverified (Verification::Off) runs MUST refuse to freeze/polish.
    for mb in [None, Some(MixedBasisConfig::new(6.0))] {
        let opts = base_options(
            mb,
            Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
            Verification::Off,
        );
        let mk_in = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        };
        let raw = solve_fixed_insulator_hubbard_staged(
            mk_in(),
            scf_profile(1e-9),
            &kpts,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            &SERIAL,
        )
        .unwrap();
        assert!(raw.converged);
        assert!(
            !raw.scf_verified,
            "Verification::Off run must record scf_verified = false"
        );

        let e_in =
            FrozenHubbard::from_fixed_insulator_run(&mk_in(), &raw, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap_err()
                .to_string();
        assert!(
            e_in.contains("unverified"),
            "expected unverified rejection from from_fixed_insulator_run, got: {e_in}"
        );

        let e_out = FrozenHubbard::from_fixed_insulator_output(
            &mk_in(),
            &raw,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .unwrap_err()
        .to_string();
        assert!(
            e_out.contains("unverified"),
            "expected unverified rejection from from_fixed_insulator_output, got: {e_out}"
        );

        let e_pol = polish_fixed_insulator_hubbard_staged(
            mk_in(),
            raw,
            DEFAULT_OCCUPATION_TOLERANCE,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            1e-11,
            BandSolver::Davidson,
            &SERIAL,
        )
        .unwrap_err()
        .to_string();
        assert!(
            e_pol.contains("unverified"),
            "expected unverified rejection from polish_fixed_insulator_hubbard_staged, got: {e_pol}"
        );
    }

    // Electronic FD run with Verification::Off also fails closed in from_electronic_run.
    let opts_fd = base_options(
        Some(MixedBasisConfig::new(6.0)),
        Some(hubbard_model(0.15, ProjectorKind::Atomic)),
        Verification::Off,
    );
    let mut req = Request::new(scf_profile(1e-9), kpts);
    req.policy = Some(Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 7,
    });
    let el_run = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_fd,
        },
        req,
    )
    .unwrap()
    .run
    .into_electronic()
    .unwrap();
    let e_el = FrozenHubbard::from_electronic_run(
        &StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_fd,
        },
        &el_run,
        DEFAULT_OCCUPATION_TOLERANCE,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e_el.contains("unverified"),
        "expected unverified rejection from from_electronic_run, got: {e_el}"
    );
}

#[test]
fn stage2_gap5_gap6_oracle_and_response_reject_hubbard() {
    let (cell, atoms, pp_m, pp_x) = insulator_fixture();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &pp_m,
        },
        SpeciesPotential {
            label: "X",
            potential: &pp_x,
        },
    ];
    let density = vec![Array3::from_elem((8, 8, 8), 4.0 / cell.volume_bohr3())];
    let kpts = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];

    for u_ha in [0.15, 0.0] {
        let opts = base_options(
            None,
            Some(hubbard_model(u_ha, ProjectorKind::OrthoAtomic)),
            Verification::FixedPoint,
        );
        let mk_in = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        };

        // GAP-5: oracle::nscf rejects [hubbard] presence (when strict-oracle feature enabled).
        #[cfg(feature = "strict-oracle")]
        {
            let e = dft_engine::nscf(&cell, &atoms, &pots, &density[0], &kpts, opts.clone())
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("hubbard"),
                "expected oracle::nscf hubbard rejection (u={u_ha}), got: {e}"
            );
        }

        // GAP-6: all response / RPA / subspace / cRPA / Wannier entry points reject [hubbard].
        let e = response::dielectric_with(
            mk_in(),
            &density,
            &kpts,
            DielectricOptions::new(1.0),
            &SERIAL,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("hubbard"), "dielectric rejection: {e}");

        let e = rpa_with(
            mk_in(),
            &density,
            &RpaOptions::new(vec![1.0], [1, 1, 1]),
            &SERIAL,
            &mut NoQStore,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("hubbard"), "rpa rejection: {e}");

        let e = subspace_with(
            mk_in(),
            &density,
            &SubspaceOptions::new([1, 1, 1], Vec::new()),
            &SERIAL,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("hubbard"), "subspace rejection: {e}");

        let e = crpa_projected_with(
            mk_in(),
            &density,
            &SubspaceOptions::new([1, 1, 1], Vec::new()),
            &CrpaOptions::new(1.0),
            &SERIAL,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("hubbard"), "crpa_projected rejection: {e}");

        let e = wannier_export_with(
            mk_in(),
            &density,
            &WannierExportOptions::new([1, 1, 1], Vec::new()),
            &SERIAL,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("hubbard"), "wannier_export rejection: {e}");

        let import_opts = WannierImportOptions {
            k_mesh: [1, 1, 1],
            solver: BandSolver::Dense,
            eigen_tolerance: 1e-6,
            k_fractional: vec![[0.0, 0.0, 0.0]],
            u_matrices: Vec::new(),
            u_dis_matrices: None,
            gauge_tolerance: 1e-6,
            gauge_check: GaugeImportCheck {
                projections: Vec::new(),
                exported_amn: Vec::new(),
                tolerance: 1e-6,
            },
        };
        let e = subspace_from_wannier_with(mk_in(), &density, &import_opts, &SERIAL)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("hubbard"),
            "subspace_from_wannier rejection: {e}"
        );
    }
}
