//! Workstream (1) Verification Suite: Pure-PW vs PW+AO B1 Discrepancy Reproduction,
//! Staged Fixed-Density Final-Operator Polish, Energy/Occupation Consistency, and Fail-Closed Guards.

use dft_engine::{
    AoEnrichmentMode, Functional, MixedBasisConfig, ScfError, ScfOptions, SpeciesPotential,
    StandardProfile, Verification,
    input::{Atom, Cell, Pseudopotential, kpoints::KPoint, parse_upf},
    refscf::{
        api::{self, Request},
        frozen_hubbard::{
            DEFAULT_INSULATOR_MIN_GAP_HA, DEFAULT_OCCUPATION_TOLERANCE, FrozenOccupationSource,
            nscf_frozen_hubbard_staged_with, polish_fixed_insulator_hubbard_staged,
            solve_fixed_insulator_hubbard_staged,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{self, BandSolver},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_physics::hubbard::{Occupations, ProjectorKind, projectors as hubbard_projectors};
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC B1 POLISH TEST</PP_INFO>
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

/// Closed-shell 2-atom insulator with active M-3d Hubbard manifold (4 valence electrons, 2 occ bands).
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

fn mb_pswfc(ecut_aug_ha: f64) -> MixedBasisConfig {
    let mut c = MixedBasisConfig::new(ecut_aug_ha);
    c.enrichment = AoEnrichmentMode::Pswfc;
    c
}

fn make_options(
    ecut_pw_ha: f64,
    mb_cfg: Option<MixedBasisConfig>,
    hub: HubbardModel,
    bands: usize,
    std_thresh_ha: Option<f64>,
) -> ScfOptions {
    let mut opts = ScfOptions {
        functional: Functional::LdaPw,
        cutoff_hartree: ecut_pw_ha,
        mixed_basis: mb_cfg.map(Box::new),
        hubbard: Some(Box::new(hub)),
        bands: Some(bands),
        max_iterations: 120,
        threads: 1,
        ..Default::default()
    };
    if let Some(th) = std_thresh_ha {
        opts.energy_tolerance = th;
        opts.density_tolerance = (th * 100.0).min(1e-10);
        opts.eigen_tolerance = (th * 10.0).min(1e-11);
        opts.standard = Some(StandardProfile { threshold_ha: th });
        opts.verification = Verification::FixedPoint;
    }
    opts
}

fn max_frob(a: &Occupations, b: &Occupations) -> f64 {
    a.frobenius_distance2(b)
        .unwrap()
        .into_iter()
        .fold(0.0_f64, f64::max)
        .sqrt()
}

/// Reproduce pure-PW vs PW+AO standard-profile B1 discrepancy locally across thresholds
/// (`1e-9`, `1e-11`, `1e-14`, `1e-18` Ha) and verify BEFORE vs AFTER fixed-density polish.
#[test]
fn b1_polish_reproduces_discrepancy_and_verifies_before_after_scaling() {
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
    let nbands = 7usize; // 2 occ + 5 empty
    let u_ha = 0.15_f64;

    println!(
        "=== B1 POLISH BEFORE/AFTER DIAGNOSTIC TABLE (U_eff={u_ha} Ha, 2-k skewed insulator) ==="
    );
    println!(
        "{:<7} {:<12} {:>8} | {:>11} {:>11} {:>11} | {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}",
        "basis",
        "projector",
        "thresh",
        "raw_b1_dE",
        "raw_dn_out",
        "scf_occ_res",
        "pol_b1_dE",
        "pol_dn_nscf",
        "dE_pol_scf",
        "dn_pol_out",
        "d_bandsum",
        "R_U_pol"
    );

    for is_mb in [false, true] {
        for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
            let mb = is_mb.then(|| mb_pswfc(5.0));
            let ecut = if is_mb { 2.5 } else { 4.5 };

            let mut prev_pol_shift = f64::INFINITY;
            let mut prev_dn_pol_out = f64::INFINITY;
            let thresholds = [1e-9, 1e-11, 1e-14, 1e-18];

            for &thresh in &thresholds {
                // Match Stage 1C's exact StandardProfile + Verification::FixedPoint configuration!
                let opts = make_options(
                    ecut,
                    mb.clone(),
                    hubbard_model(u_ha, projector),
                    nbands,
                    Some(thresh),
                );
                let mk_inp = || StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts,
                };
                let raw_scf = solve_fixed_insulator_hubbard_staged(
                    mk_inp(),
                    scf_profile(thresh),
                    &scf_k,
                    DEFAULT_INSULATOR_MIN_GAP_HA,
                    &SERIAL,
                )
                .unwrap();
                let raw_etot_bits = raw_scf.energy.total_hartree().to_bits();
                let raw_hf_bits = raw_scf.energy.harris_foulkes.to_bits();
                let raw_band_bits = raw_scf.energy.band_form.to_bits();

                // BEFORE polish: unpolished handoff (rho_out paired with V_U(n_in))
                let frozen_raw = raw_scf
                    .freeze(&mk_inp(), DEFAULT_OCCUPATION_TOLERANCE)
                    .unwrap();
                assert_eq!(
                    frozen_raw.occupation_source(),
                    FrozenOccupationSource::ScfInput
                );
                let nscf_raw = nscf_frozen_hubbard_staged_with(
                    mk_inp(),
                    &raw_scf.density,
                    &scf_k,
                    nbands,
                    1e-12,
                    BandSolver::Dense,
                    &frozen_raw,
                    &SERIAL,
                )
                .unwrap();
                let raw_b1_de: f64 = raw_scf
                    .eigenvalues_per_k
                    .iter()
                    .zip(&nscf_raw.nscf.channels[0])
                    .flat_map(|(es, blk)| {
                        es.iter()
                            .take(raw_scf.occupied_bands)
                            .zip(&blk.eigenvalues)
                            .map(|(a, b)| (a - b).abs())
                    })
                    .fold(0.0_f64, f64::max);
                let n_nscf_raw = nscf_raw
                    .reconstruct_occupations(&raw_scf.occupations_per_k)
                    .unwrap();
                let raw_dn_out = max_frob(&n_nscf_raw, &raw_scf.hubbard.n_out);

                // AFTER polish: opt-in staged fixed-density final-operator polish at (rho_out, V_U(n_out))
                let polished = polish_fixed_insulator_hubbard_staged(
                    mk_inp(),
                    raw_scf,
                    DEFAULT_OCCUPATION_TOLERANCE,
                    DEFAULT_INSULATOR_MIN_GAP_HA,
                    1e-12,
                    BandSolver::Dense,
                    &SERIAL,
                )
                .unwrap();
                assert_eq!(
                    polished.frozen().occupation_source(),
                    FrozenOccupationSource::ScfOutput
                );
                // 1. Verbatim SCF energy preservation (NEVER overwrite E_tot / HF / band_form!)
                assert_eq!(
                    polished.scf_energy().total_hartree().to_bits(),
                    raw_etot_bits,
                    "polish must never modify SCF variational total energy"
                );
                assert_eq!(
                    polished.scf_energy().harris_foulkes.to_bits(),
                    raw_hf_bits,
                    "polish must never modify SCF Harris-Foulkes energy"
                );
                assert_eq!(
                    polished.scf_energy().band_form.to_bits(),
                    raw_band_bits,
                    "polish must never modify SCF band_form energy"
                );
                assert_eq!(
                    polished
                        .energy_diagnostics()
                        .scf_energy()
                        .total_hartree()
                        .to_bits(),
                    raw_etot_bits
                );

                // 2. Exact Hubbard remainder identity: R_U = -mult * (U_eff / 2) * ||n_polish - n_out||_F^2
                let expected_r_u =
                    -2.0 * 0.5 * u_ha * polished.polish_occupation_residual().powi(2);
                assert!(
                    (polished.energy_diagnostics().polish_hubbard_remainder_ha() - expected_r_u)
                        .abs()
                        <= 1e-18,
                    "R_U identity mismatch: {} vs {}",
                    polished.energy_diagnostics().polish_hubbard_remainder_ha(),
                    expected_r_u
                );

                // 3. Exact B1 self-consistency against polished operator H[rho_out, V_U(n_out)]
                // Test BOTH Dense AND Davidson NSCF on exact SCF k-mesh!
                let mut pol_b1_de = 0.0_f64;
                let mut pol_dn_nscf = 0.0_f64;
                for solver in [BandSolver::Dense, BandSolver::Davidson] {
                    let nscf_pol = nscf_frozen_hubbard_staged_with(
                        mk_inp(),
                        polished.density(),
                        &scf_k,
                        nbands,
                        1e-11,
                        solver,
                        polished.frozen(),
                        &SERIAL,
                    )
                    .unwrap();
                    let de_s: f64 = polished
                        .polished_eigenvalues_per_k()
                        .iter()
                        .zip(&nscf_pol.nscf.channels[0])
                        .flat_map(|(ep, blk)| {
                            ep.iter().zip(&blk.eigenvalues).map(|(a, b)| (a - b).abs())
                        })
                        .fold(0.0_f64, f64::max);
                    assert!(
                        de_s <= 1e-11,
                        "B1 polish eigenpair identity failed (mb={is_mb}, proj={projector:?}, thresh={thresh:e}, solver={solver:?}): {de_s:.3e} Ha"
                    );
                    let n_nscf_pol = nscf_pol
                        .reconstruct_occupations(polished.occupations_per_k())
                        .unwrap();
                    let dn_s = max_frob(&n_nscf_pol, polished.n_polish());
                    assert!(
                        dn_s <= 1e-11,
                        "B1 polish occupation reproduction failed (mb={is_mb}, proj={projector:?}, thresh={thresh:e}, solver={solver:?}): {dn_s:.3e}"
                    );
                    pol_b1_de = pol_b1_de.max(de_s);
                    pol_dn_nscf = pol_dn_nscf.max(dn_s);
                }

                // 4. Hermiticity, trace preservation, and gap certification on polished state
                assert!(
                    polished.n_polish_hermiticity_defect() <= 1e-14,
                    "n_polish Hermiticity defect too large: {:e}",
                    polished.n_polish_hermiticity_defect()
                );
                assert!(polished.polished_gap_ha() > DEFAULT_INSULATOR_MIN_GAP_HA);
                assert!(polished.polished_direct_gap_ha() > DEFAULT_INSULATOR_MIN_GAP_HA);

                // 5. Reproduce the Stage 1C standard-profile pure-PW discrepancy explicitly:
                // At thresh=1e-9 / 1e-11 on pure-PW, raw_b1_dE is O(1e-7..1e-6 Ha), whereas
                // PW+AO already runs strict density_l2 + final ver_eval so raw_b1_dE is <= 1e-11 Ha!
                if !is_mb && thresh == 1e-9 {
                    assert!(
                        raw_b1_de > 1e-8,
                        "expected pure-PW standard-profile thresh=1e-9 to reproduce O(>1e-8) raw B1 drift, got {raw_b1_de:.3e}"
                    );
                }
                if is_mb && thresh <= 1e-11 {
                    assert!(
                        raw_b1_de <= 1e-10,
                        "expected PW+AO final ver_eval to already meet <=1e-10 raw B1 at thresh={thresh:e}, got {raw_b1_de:.3e}"
                    );
                }

                // 6. Verify honest shift & occupation residual tighten monotonically at extreme tightening
                if thresh == 1e-18 {
                    assert!(
                        polished.max_occ_eig_shift_from_scf_ha() <= prev_pol_shift.max(1e-12),
                        "expected polished shift to shrink at thresh=1e-18"
                    );
                    assert!(
                        polished.polish_occupation_residual() <= prev_dn_pol_out.max(1e-12),
                        "expected ||n_polish - n_out||_F to shrink at thresh=1e-18"
                    );
                }
                prev_pol_shift = polished.max_occ_eig_shift_from_scf_ha();
                prev_dn_pol_out = polished.polish_occupation_residual();

                println!(
                    "{:<7} {:<12} {:>8.0e} | {:>11.3e} {:>11.3e} {:>11.3e} | {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e}",
                    if is_mb { "PW+AO" } else { "pure-PW" },
                    projector.name(),
                    thresh,
                    raw_b1_de,
                    raw_dn_out,
                    polished.scf_occupation_residual(),
                    pol_b1_de,
                    pol_dn_nscf,
                    polished.max_occ_eig_shift_from_scf_ha(),
                    polished.polish_occupation_residual(),
                    polished.energy_diagnostics().band_sum_shift_ha(),
                    polished.energy_diagnostics().polish_hubbard_remainder_ha()
                );
            }
        }
    }
}

/// Simulated MPI np=2 parity for staged fixed-density polish + NSCF (both pure-PW & PW+AO).
#[test]
fn b1_polish_simulated_mpi_parity() {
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

    for is_mb in [false, true] {
        let mb = is_mb.then(|| mb_pswfc(5.0));
        let ecut = if is_mb { 2.5 } else { 4.5 };
        let opts = make_options(
            ecut,
            mb,
            hubbard_model(0.15, ProjectorKind::OrthoAtomic),
            nbands,
            Some(1e-11),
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
            let de: f64 = pol_ser
                .polished_eigenvalues_per_k()
                .iter()
                .zip(pol_m.polished_eigenvalues_per_k())
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
                .fold(0.0_f64, f64::max);
            let dn = max_frob(pol_ser.n_polish(), pol_m.n_polish());
            assert!(
                de <= 1e-10,
                "MPI np=2 polish eig mismatch (mb={is_mb}, rank={rank}): {de:.3e} Ha"
            );
            assert!(
                dn <= 1e-10,
                "MPI np=2 polish n_polish mismatch (mb={is_mb}, rank={rank}): {dn:.3e}"
            );
            println!(
                "B1 POLISH MPI PASS (mb={is_mb}, rank={rank}): max|dE_mpi|={de:.3e} Ha, ||dn_mpi||_F={dn:.3e}"
            );
        }
    }
}

/// Negative & fail-closed polish tests: unconverged rejection, gap-closure rejection,
/// provenance source distinction (`ScfInput` vs `ScfOutput`), tamper rejection, and
/// verification that public non-staged active-U guards remain 100% fail-closed.
#[test]
fn b1_polish_fail_closed_guards_and_gap_rejection() {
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
    let opts = make_options(
        4.5,
        None,
        hubbard_model(0.15, ProjectorKind::OrthoAtomic),
        nbands,
        Some(1e-11),
    );
    let mk_inp = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &pots,
        options: &opts,
    };

    let raw_scf = solve_fixed_insulator_hubbard_staged(
        mk_inp(),
        scf_profile(1e-11),
        &scf_k,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap();

    // 1. Provenance SHA distinguishes ScfInput vs ScfOutput
    let fr_in = raw_scf
        .freeze(&mk_inp(), DEFAULT_OCCUPATION_TOLERANCE)
        .unwrap();
    let fr_out = dft_engine::refscf::frozen_hubbard::FrozenHubbard::from_fixed_insulator_output(
        &mk_inp(),
        &raw_scf,
        DEFAULT_OCCUPATION_TOLERANCE,
    )
    .unwrap();
    assert_eq!(fr_in.occupation_source(), FrozenOccupationSource::ScfInput);
    assert_eq!(
        fr_out.occupation_source(),
        FrozenOccupationSource::ScfOutput
    );
    assert_ne!(
        fr_in.provenance_sha256(),
        fr_out.provenance_sha256(),
        "ScfInput and ScfOutput provenance SHAs must differ"
    );

    // 2. Polish rejects gap closure / insufficient gap (fail-closed NonInsulating!)
    let gap_err = polish_fixed_insulator_hubbard_staged(
        mk_inp(),
        solve_fixed_insulator_hubbard_staged(
            mk_inp(),
            scf_profile(1e-11),
            &scf_k,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            &SERIAL,
        )
        .unwrap(),
        DEFAULT_OCCUPATION_TOLERANCE,
        10.0, // impossible gap requirement -> must fail closed as NonInsulating!
        1e-12,
        BandSolver::Dense,
        &SERIAL,
    )
    .unwrap_err();
    assert!(
        matches!(gap_err, ScfError::NonInsulating { .. }),
        "expected ScfError::NonInsulating on polish gap violation, got: {gap_err:?}"
    );

    // 3. Polish rejects unconverged SCF
    let mut unconv = solve_fixed_insulator_hubbard_staged(
        mk_inp(),
        scf_profile(1e-11),
        &scf_k,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap();
    unconv.converged = false;
    let unc_err = polish_fixed_insulator_hubbard_staged(
        mk_inp(),
        unconv,
        DEFAULT_OCCUPATION_TOLERANCE,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        1e-12,
        BandSolver::Dense,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        unc_err.contains("unconverged"),
        "expected unconverged polish rejection, got: {unc_err}"
    );

    // 4. Tampered ScfOutput FrozenHubbard fails closed
    let mut tampered = fr_out.clone();
    tampered.tamper_v_frozen_for_test();
    let t_err = nscf_frozen_hubbard_staged_with(
        mk_inp(),
        &raw_scf.density,
        &scf_k,
        nbands,
        1e-10,
        BandSolver::Dense,
        &tampered,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        t_err.contains("v_frozen SHA-256"),
        "expected v_frozen tamper rejection, got: {t_err}"
    );

    // 5. Public direct non-staged NSCF and public fixed-occ active-U SCF stay 100% fail-closed!
    let direct_err = nscf::nscf_with(mk_inp(), &raw_scf.density, &scf_k, nbands, 1e-8, &SERIAL)
        .unwrap_err()
        .to_string();
    assert!(
        direct_err.to_lowercase().contains("hubbard"),
        "public direct pure-PW NSCF must stay fail-closed: {direct_err}"
    );
    let pub_scf_err = api::solve(mk_inp(), Request::new(scf_profile(1e-11), scf_k.clone()))
        .err()
        .expect("public pure-PW fixed-occ active-U SCF must stay fail-closed")
        .to_string();
    assert!(
        pub_scf_err.to_lowercase().contains("hubbard"),
        "public pure-PW fixed-occ active-U SCF error must name hubbard: {pub_scf_err}"
    );
    // 6. Non-reuse encapsulation invariants on PolishedFixedInsulatorHubbardRun:
    //    distinct BandStore/NscfStore hubbard keys (ScfInput vs ScfOutput),
    //    verbatim raw SCF separation, and immutable V_U across repeated NSCF calls.
    assert_ne!(
        fr_in.nscf_store_hubbard_key(),
        fr_out.nscf_store_hubbard_key(),
        "BandStore/NscfStore keys must distinguish ScfInput vs ScfOutput"
    );
    let pol = polish_fixed_insulator_hubbard_staged(
        mk_inp(),
        solve_fixed_insulator_hubbard_staged(
            mk_inp(),
            scf_profile(1e-11),
            &scf_k,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            &SERIAL,
        )
        .unwrap(),
        DEFAULT_OCCUPATION_TOLERANCE,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        1e-12,
        BandSolver::Dense,
        &SERIAL,
    )
    .unwrap();
    assert_eq!(
        pol.frozen().occupation_source(),
        FrozenOccupationSource::ScfOutput
    );
    assert_eq!(pol.points().len(), 1);
    assert_eq!(pol.occupied_bands(), 2);
    assert!((pol.electrons() - 4.0).abs() <= 1e-12);
    assert!(!pol.is_mixed_basis());
    assert!(pol.scf_gap_ha() > DEFAULT_INSULATOR_MIN_GAP_HA);
    assert_eq!(pol.scf_eigenvalues_per_k().len(), 1);
    assert_eq!(pol.trace_n_out().len(), 1);
    assert_eq!(pol.trace_n_polish().len(), 1);
    assert!(pol.max_trace_shift().is_finite());
    assert!(pol.polished_max_residual_ha() <= 1e-12);
    assert!(pol.polished_vbm_ha() < pol.polished_cbm_ha());
    assert_eq!(pol.solver(), BandSolver::Dense);
    assert_eq!(pol.polish_tolerance_ha(), 1e-12);
    assert_eq!(
        pol.scf_hubbard().n_out.as_slice(),
        pol.frozen().n_frozen().as_slice()
    );
    assert!(
        pol.energy_diagnostics()
            .consistency_note()
            .contains("verbatim")
    );
    assert!(pol.energy_diagnostics().scf_band_sum_ha().is_finite());
    assert!(pol.energy_diagnostics().polish_band_sum_ha().is_finite());
    assert!(pol.energy_diagnostics().scf_hubbard_energy_ha().is_finite());
    assert!(
        pol.energy_diagnostics()
            .polish_hubbard_energy_ha()
            .is_finite()
    );
    assert!(
        pol.energy_diagnostics()
            .frozen_hubbard_band_term_ha()
            .is_finite()
    );
    assert!(
        pol.energy_diagnostics()
            .polish_hubbard_band_term_ha()
            .is_finite()
    );
    assert!(pol.max_eig_shift_from_scf_ha() >= pol.max_occ_eig_shift_from_scf_ha());
    let v_sha_0 = pol.frozen().v_frozen_sha256().to_owned();
    let r1 = nscf_frozen_hubbard_staged_with(
        mk_inp(),
        pol.density(),
        pol.points(),
        nbands,
        1e-11,
        BandSolver::Dense,
        pol.frozen(),
        &SERIAL,
    )
    .unwrap();
    let r2 = nscf_frozen_hubbard_staged_with(
        mk_inp(),
        pol.density(),
        pol.points(),
        nbands,
        1e-11,
        BandSolver::Dense,
        pol.frozen(),
        &SERIAL,
    )
    .unwrap();
    assert_eq!(r1.v_frozen_sha256, v_sha_0);
    assert_eq!(r2.v_frozen_sha256, v_sha_0);
    assert_eq!(
        r1.nscf.channels[0][0].eigenvalues,
        r2.nscf.channels[0][0].eigenvalues
    );
    println!("B1 POLISH FAIL-CLOSED GUARDS & NON-REUSE ENCAPSULATION PASS");
}
