//! Option B Regression Suite: Scoped Pure-PW Ultratight Linear `density_l2` Parity,
//! Fresh Verification Retention, Zero-AO Independent-SCF B2 under Immutable `1e-9` Gates,
//! Normal-Path Opt-In (`false`) Non-Impact, and Intact Public/Direct Active-`U` Guards.

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    AoEnrichmentMode, Functional, MixedBasisConfig, ScfOptions, SpeciesPotential, StandardProfile,
    Verification,
    input::{Atom, Cell, Pseudopotential, kpoints::KPoint, parse_upf},
    refscf::{
        api::{self, Request},
        electronic::Policy,
        frozen_hubbard::{
            DEFAULT_INSULATOR_MIN_GAP_HA, DEFAULT_OCCUPATION_TOLERANCE, FrozenHubbard,
            FrozenOccupationSource, nscf_frozen_hubbard_staged_with,
            polish_fixed_insulator_hubbard_staged, solve_fixed_insulator_hubbard_staged,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{self, BandSolver},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_physics::{
    data::{Array3, Hartree},
    hubbard::{Occupations, ProjectorKind, projectors as hubbard_projectors},
};
use std::f64::consts::PI;

const SERIAL: Serial = Serial;

fn erf_real(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.15e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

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
                -2.0 * z * erf_real(rv / rc) / rv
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC B2 OPTIONB TEST</PP_INFO>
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
            let n = hubbard_projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&render(&normalized)).unwrap()
}

fn insulator_metal_upf() -> Pseudopotential {
    synthetic_upf(
        "Ii",
        2.0,
        0.95,
        &[(0, 1.0, -8.0), (2, 1.2, -4.0)],
        &[("1S", 0, 2.0, 1.0), ("3D", 2, 0.0, 1.1)],
    )
}

fn insulator_anion_upf() -> Pseudopotential {
    synthetic_upf(
        "Jj",
        2.0,
        0.9,
        &[(0, 0.95, -9.0)],
        &[("1S", 0, 2.0, 1.1), ("2P", 1, 0.0, 0.9)],
    )
}

fn insulator_cell() -> (Cell, Vec<Atom>) {
    let cell =
        Cell::from_user_rows_bohr([[7.2, 0.0, 0.0], [0.2, 7.0, 0.0], [0.15, 0.1, 7.4]]).unwrap();
    let atoms = vec![
        Atom::new("M", [0.08, 0.11, 0.06]),
        Atom::new("O", [0.53, 0.47, 0.54]),
    ];
    (cell, atoms)
}

fn hubbard_model(u_ha: f64, projector: ProjectorKind) -> HubbardModel {
    HubbardModel {
        projector,
        mixing: HubbardMixing::Joint,
        shells: vec![HubbardShell {
            species: "M".into(),
            channel: 1, // 3D (l = 2)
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

fn make_options(
    ecut_pw_ha: f64,
    mb_cfg: Option<MixedBasisConfig>,
    hub: Option<HubbardModel>,
    grid_override: Option<[usize; 3]>,
    bands: usize,
    thresh_ha: f64,
    verification: Verification,
) -> ScfOptions {
    ScfOptions {
        functional: Functional::LdaPw,
        cutoff_hartree: ecut_pw_ha,
        mixed_basis: mb_cfg.map(Box::new),
        hubbard: hub.map(Box::new),
        grid_override,
        bands: Some(bands),
        max_iterations: 120,
        threads: 1,
        energy_tolerance: thresh_ha,
        density_tolerance: (thresh_ha * 100.0).min(1e-10),
        eigen_tolerance: (thresh_ha * 10.0).min(1e-11),
        standard: Some(StandardProfile {
            threshold_ha: thresh_ha,
        }),
        verification,
        ..Default::default()
    }
}

fn max_frob(a: &Occupations, b: &Occupations) -> f64 {
    a.frobenius_distance2(b)
        .unwrap()
        .into_iter()
        .fold(0.0_f64, f64::max)
        .sqrt()
}

fn density_l2_diff(a: &Array3<f64>, b: &Array3<f64>, volume: f64) -> f64 {
    let dv = volume / a.len() as f64;
    (dv * a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f64>())
    .sqrt()
}

/// Option B: Ultratight (`thresh = 1e-11 Ha <= 1e-10`) staged fixed-insulator pure-PW
/// matches zero-AO PW+AO (`4.5 / 4.5001 Ha`) under immutable `1e-9` two-SCF B2 gates
/// and retains the freshly verified map cleanly across `Atomic`, `OrthoAtomic`, and `U = 0`.
#[test]
fn optionb_ultratight_staged_zero_ao_b2_parity_under_immutable_1e9_gates() {
    let m_pp = insulator_metal_upf();
    let o_pp = insulator_anion_upf();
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
    let (cell, atoms) = insulator_cell();
    let scf_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.25, 0.0],
            weight: 0.5,
        },
    ];
    let path_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.25, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.5, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.25, 0.25, 0.0],
            weight: 0.25,
        },
    ];

    let ecut_pw = 4.5_f64;
    let ecut_aug = 4.5001_f64;
    for kp in scf_k.iter().chain(&path_k) {
        let b_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), kp.fractional).unwrap();
        let b_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), kp.fractional).unwrap();
        assert_eq!(b_pw.momenta().len(), b_aug.momenta().len());
    }
    let dense_basis = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
    let shared_grid = FftGridSpec::new(&dense_basis, &dense_basis, None)
        .unwrap()
        .dims();
    let nbands = 7usize; // 2 occ + 5 empty
    let thresh = 1e-11_f64;
    let path_occs = vec![vec![2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]; path_k.len()];

    let cases: [(&str, f64, ProjectorKind); 3] = [
        ("atomic_u015", 0.15, ProjectorKind::Atomic),
        ("ortho_u015", 0.15, ProjectorKind::OrthoAtomic),
        ("u0_control", 0.0, ProjectorKind::OrthoAtomic),
    ];

    for (label, u_ha, projector) in cases {
        let mut mb_zero = MixedBasisConfig::new(ecut_aug);
        mb_zero.enrichment = AoEnrichmentMode::Pswfc;
        mb_zero.species_filter = Some(Vec::new());

        let opts_pw = make_options(
            ecut_pw,
            None,
            Some(hubbard_model(u_ha, projector)),
            Some(shared_grid),
            nbands,
            thresh,
            Verification::FixedPoint,
        );
        let opts_mb = make_options(
            ecut_pw,
            Some(mb_zero),
            Some(hubbard_model(u_ha, projector)),
            Some(shared_grid),
            nbands,
            thresh,
            Verification::FixedPoint,
        );
        let mk_pw = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_pw,
        };
        let mk_mb = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_mb,
        };

        let raw_pw = solve_fixed_insulator_hubbard_staged(
            mk_pw(),
            scf_profile(thresh),
            &scf_k,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            &SERIAL,
        )
        .unwrap();
        let raw_mb = solve_fixed_insulator_hubbard_staged(
            mk_mb(),
            scf_profile(thresh),
            &scf_k,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            &SERIAL,
        )
        .unwrap();
        assert!(raw_pw.converged && raw_mb.converged);

        // Fresh verification audit invariants on delivered pure-PW state
        let d_hf_pw = (raw_pw.energy.total_hartree() - raw_pw.energy.harris_foulkes).abs();
        let d_band_pw = (raw_pw.energy.total_hartree() - raw_pw.energy.band_form).abs();
        assert!(
            d_hf_pw <= 1e-9 && d_band_pw <= 1e-9,
            "{label}: fresh HF/band audit violation: d_hf={d_hf_pw:.3e}, d_band={d_band_pw:.3e}"
        );
        let raw_etot_bits = raw_pw.energy.total_hartree().to_bits();

        // Seal same-state zero-AO handoff before polishing raw_pw
        let frozen_mb_same = FrozenHubbard::from_fixed_insulator_output(
            &mk_mb(),
            &raw_pw,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .unwrap();

        let pol_pw = polish_fixed_insulator_hubbard_staged(
            mk_pw(),
            raw_pw,
            DEFAULT_OCCUPATION_TOLERANCE,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            1e-12,
            BandSolver::Dense,
            &SERIAL,
        )
        .unwrap();
        let pol_mb = polish_fixed_insulator_hubbard_staged(
            mk_mb(),
            raw_mb,
            DEFAULT_OCCUPATION_TOLERANCE,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            1e-12,
            BandSolver::Dense,
            &SERIAL,
        )
        .unwrap();

        assert_eq!(pol_pw.scf_energy().total_hartree().to_bits(), raw_etot_bits);
        assert_eq!(
            pol_pw.frozen().occupation_source(),
            FrozenOccupationSource::ScfOutput
        );
        assert!(
            pol_pw.max_occ_eig_shift_from_scf_ha() <= 1e-9,
            "{label}: expected fresh-retained pure-PW polish shift <= 1e-9 Ha, got {:.3e}",
            pol_pw.max_occ_eig_shift_from_scf_ha()
        );
        assert!(
            pol_pw.polish_occupation_residual() <= 1e-10,
            "{label}: expected ultratight pure-PW polish occ residual <= 1e-10, got {:.3e}",
            pol_pw.polish_occupation_residual()
        );
        if u_ha > 0.0 {
            assert!(
                pol_pw.scf_occupation_residual() <= 1e-10,
                "{label}: expected ultratight pure-PW scf occ residual <= 1e-10, got {:.3e}",
                pol_pw.scf_occupation_residual()
            );
        }

        let rho_l2 = density_l2_diff(
            &pol_pw.density()[0],
            &pol_mb.density()[0],
            cell.volume_bohr3(),
        );
        assert!(
            rho_l2 <= 1e-9,
            "{label}: two-SCF density_l2 diff {rho_l2:.3e} > 1e-9"
        );

        let res_pw = nscf_frozen_hubbard_staged_with(
            mk_pw(),
            pol_pw.density(),
            &path_k,
            nbands,
            1e-11,
            BandSolver::Dense,
            pol_pw.frozen(),
            &SERIAL,
        )
        .unwrap();
        let res_mb_same = nscf_frozen_hubbard_staged_with(
            mk_mb(),
            pol_pw.density(),
            &path_k,
            nbands,
            1e-11,
            BandSolver::Dense,
            &frozen_mb_same,
            &SERIAL,
        )
        .unwrap();
        let res_mb_two = nscf_frozen_hubbard_staged_with(
            mk_mb(),
            pol_mb.density(),
            &path_k,
            nbands,
            1e-11,
            BandSolver::Dense,
            pol_mb.frozen(),
            &SERIAL,
        )
        .unwrap();

        let mut single_de = 0.0_f64;
        let mut two_de = 0.0_f64;
        for ik in 0..path_k.len() {
            for b in 0..nbands {
                let ep = res_pw.nscf.channels[0][ik].eigenvalues[b];
                single_de =
                    single_de.max((ep - res_mb_same.nscf.channels[0][ik].eigenvalues[b]).abs());
                two_de = two_de.max((ep - res_mb_two.nscf.channels[0][ik].eigenvalues[b]).abs());
            }
        }
        let n_pw = res_pw.reconstruct_occupations(&path_occs).unwrap();
        let n_same = res_mb_same.reconstruct_occupations(&path_occs).unwrap();
        let n_two = res_mb_two.reconstruct_occupations(&path_occs).unwrap();
        let single_dn = max_frob(&n_pw, &n_same);
        let two_dn = max_frob(&n_pw, &n_two);
        let two_detot =
            (pol_pw.scf_energy().total_hartree() - pol_mb.scf_energy().total_hartree()).abs();

        assert!(
            single_de <= 1e-10,
            "{label}: single_de={single_de:.3e} > 1e-10"
        );
        assert!(
            single_dn <= 1e-10,
            "{label}: single_dn={single_dn:.3e} > 1e-10"
        );
        assert!(
            two_detot <= 1e-9,
            "{label}: two_detot={two_detot:.3e} > 1e-9"
        );
        assert!(two_de <= 1e-9, "{label}: two_de={two_de:.3e} > 1e-9");
        assert!(two_dn <= 1e-9, "{label}: two_dn={two_dn:.3e} > 1e-9");
    }
}

/// Option B opt-in (`false`) scoping: normal `api::solve` paths, `Verification::Off`,
/// standard `thresh > 1e-10` runs, and all public/direct active-`U` guards remain intact.
#[test]
fn optionb_normal_path_non_impact_and_fail_closed_guards() {
    let m_pp = insulator_metal_upf();
    let o_pp = insulator_anion_upf();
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
    let (cell, atoms) = insulator_cell();
    let scf_k = vec![KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let nbands = 7usize;

    // 1. Staged fixed-insulator with Verification::Off (parity flag = false)
    let opts_unver = make_options(
        4.5,
        None,
        Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
        None,
        nbands,
        1e-11,
        Verification::Off,
    );
    let inp_unver = StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &pots,
        options: &opts_unver,
    };
    let run_unver = solve_fixed_insulator_hubbard_staged(
        inp_unver,
        scf_profile(1e-11),
        &scf_k,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap();
    assert!(run_unver.converged);

    // 2. Ordinary api::solve non-Hubbard FixedPoint (parity flag = false)
    let opts_nohub = make_options(
        4.5,
        None,
        None,
        None,
        nbands,
        1e-11,
        Verification::FixedPoint,
    );
    let del_nohub = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_nohub,
        },
        Request::new(scf_profile(1e-11), scf_k.clone()),
    )
    .unwrap();
    assert!(del_nohub.run.into_scalar().unwrap().outcome.converged);

    // 3. Ordinary api::solve active-U Fermi-Dirac (both Verification::Off and FixedPoint)
    for ver in [Verification::Off, Verification::FixedPoint] {
        let opts_fd = make_options(
            4.5,
            None,
            Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
            None,
            nbands,
            1e-11,
            ver,
        );
        let mut req = Request::new(scf_profile(1e-11), scf_k.clone());
        req.policy = Some(Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: nbands,
        });
        let del_fd = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_fd,
            },
            req,
        )
        .unwrap();
        assert!(del_fd.run.into_electronic().unwrap().converged);
    }

    // 4. Direct non-staged NSCF and public fixed-occ active-U SCF remain strictly fail-closed
    for is_mb in [false, true] {
        let mb = is_mb.then(|| {
            let mut c = MixedBasisConfig::new(5.0);
            c.enrichment = AoEnrichmentMode::Pswfc;
            c
        });
        let ecut = if is_mb { 2.5 } else { 4.5 };
        let opts_u = make_options(
            ecut,
            mb,
            Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
            None,
            nbands,
            1e-11,
            Verification::FixedPoint,
        );
        let mk_u = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_u,
        };
        let nscf_err = nscf::nscf_with(mk_u(), &run_unver.density, &scf_k, nbands, 1e-8, &SERIAL)
            .unwrap_err()
            .to_string();
        assert!(
            nscf_err.to_ascii_lowercase().contains("hubbard"),
            "direct NSCF must remain fail-closed: {nscf_err}"
        );
        let pub_err = api::solve(mk_u(), Request::new(scf_profile(1e-11), scf_k.clone()))
            .err()
            .expect("public fixed-occ active-U SCF must stay fail-closed")
            .to_string();
        assert!(
            pub_err.to_ascii_lowercase().contains("hubbard"),
            "public fixed-occ active-U SCF must name hubbard: {pub_err}"
        );
    }
}

/// Option B pure-PW ultratight `density_l2` + fresh retention preserves MPI `np=2` parity.
#[test]
fn optionb_simulated_mpi_np2_parity() {
    let m_pp = insulator_metal_upf();
    let o_pp = insulator_anion_upf();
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
    let (cell, atoms) = insulator_cell();
    let scf_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.25, 0.0],
            weight: 0.5,
        },
    ];
    let nbands = 7usize;
    let opts = make_options(
        4.5,
        None,
        Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
        None,
        nbands,
        1e-11,
        Verification::FixedPoint,
    );
    let mk_inp = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &pots,
        options: &opts,
    };

    let scf_ser = solve_fixed_insulator_hubbard_staged(
        mk_inp(),
        scf_profile(1e-11),
        &scf_k,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap();
    let pol_ser = polish_fixed_insulator_hubbard_staged(
        mk_inp(),
        scf_ser,
        DEFAULT_OCCUPATION_TOLERANCE,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        1e-11,
        BandSolver::Davidson,
        &SERIAL,
    )
    .unwrap();

    let mpi_runs = dft_mpi::simulate(2, |comm| {
        let scf_m = solve_fixed_insulator_hubbard_staged(
            mk_inp(),
            scf_profile(1e-11),
            &scf_k,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            comm,
        )
        .unwrap();
        polish_fixed_insulator_hubbard_staged(
            mk_inp(),
            scf_m,
            DEFAULT_OCCUPATION_TOLERANCE,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            1e-11,
            BandSolver::Davidson,
            comm,
        )
        .unwrap()
    });

    for (rank, pol_m) in mpi_runs.iter().enumerate() {
        assert!(
            (pol_ser.scf_energy().total_hartree() - pol_m.scf_energy().total_hartree()).abs()
                <= 1e-11,
            "rank {rank} energy mismatch"
        );
        let max_de: f64 = pol_ser
            .polished_eigenvalues_per_k()
            .iter()
            .zip(pol_m.polished_eigenvalues_per_k())
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_de <= 1e-11,
            "rank {rank} eigenvalue mismatch: {max_de:.3e}"
        );
        let dn = max_frob(pol_ser.n_polish(), pol_m.n_polish());
        assert!(dn <= 1e-11, "rank {rank} n_polish mismatch: {dn:.3e}");
    }
}
