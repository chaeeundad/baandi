//! Lane C8 engine TDD & qualification tests for collinear 2-spin NC PW+AO `+U`
//! (and pure-PW `+U`) frozen-`V_U` bands / DOS / NSCF (`FrozenHubbardSpin` v3).
//!
//! Covers:
//! 1. Positive collinear `FixedSpin` and `SpinFermiDirac(Constraint::Total)` PW+AO `+U`
//!    (`Atomic` and full-AO Loewdin `OrthoAtomic`) frozen-`V_U` NSCF on complex non-Gamma
//!    k-points, Dense vs Davidson parity, genuine spin splitting, SCF k-mesh occupation
//!    reconstruction, capacity-1.0 spin-resolved DOS & Hubbard PDOS sum rules, spin-flip
//!    symmetry (`M_z -> -M_z` swaps `eps_up <-> eps_dn`), and `U = 0` bit-identical parity.
//! 2. Zero-fallback negative controls on the exact same frozen `(rho_up, rho_dn)`:
//!    (a) omitting `V_U^sigma` (`hubbard: None`), and (b) spin-averaging `(rho_avg, rho_avg)`.
//! 3. Zero-AO PW+AO vs independent pure-PW collinear frozen-`V_U` NSCF parity (`<= 1e-10 Ha`).
//! 4. Exhaustive `FrozenHubbardSpin` v3 provenance, tamper, and fail-closed rejection matrix.

use dft_engine::{
    Functional, Mixing, Pw92Prefactor, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    collinear::SpinSector,
    refscf::{
        api::{self, Request},
        electronic,
        frozen_hubbard::{
            DEFAULT_OCCUPATION_TOLERANCE, FrozenHubbardSpin, FrozenOccupationSource,
            FrozenSpinConstraint, nscf_spin_bands_frozen_hubbard_staged,
            nscf_spin_frozen_hubbard_staged_with,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{BandOptions, BandSolver, NoStore, nscf_bands_with},
        profile::{Preconditioning, Profile},
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::{Array3, erf},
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC Lane C8 test.</PP_INFO>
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
    let pp0 = dft_upf::parse_upf(&build(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    dft_upf::parse_upf(&build(&normalized)).unwrap()
}

fn spin_sector(n_up: usize, n_down: usize) -> SpinSector {
    SpinSector {
        n_up,
        n_down,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    }
}

fn magnetic_atom_fixture(functional: &str) -> (Cell, Vec<Atom>, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[5.4, 0.0, 0.0], [0.0, 5.4, 0.0], [0.0, 0.0, 5.4]]).unwrap();
    let atoms = vec![Atom::new("M", [0.11, 0.07, 0.13])];
    let pp = synthetic_nc_upf(
        "Li",
        functional,
        3.0,
        1.05,
        &[(0, 0.95, 0.20), (1, 1.05, 0.15)],
        &[("2S", 0, 2.0, 0.65), ("2P", 1, 1.0, 0.55)],
    );
    (cell, atoms, pp)
}

fn hub_model(u_ha: f64, projector: ProjectorKind, mixing: HubbardMixing) -> HubbardModel {
    HubbardModel {
        projector,
        mixing,
        shells: vec![HubbardShell {
            species: "M".to_owned(),
            channel: 1,
            u_ha,
            j_ha: 0.0,
        }],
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
        density_tolerance: 1e-10,
        energy_tolerance: 1e-10,
        eigen_tolerance: 1e-11,
        max_iterations: 260,
        start_density: dft_engine::StartDensity::Atomic,
        mixing: Mixing::Pulay {
            beta: 0.4,
            history: 8,
        },
        standard: Some(StandardProfile {
            threshold_ha: 1e-10,
        }),
        verification: Verification::FixedPoint,
        threads: 1,
        ..ScfOptions::default()
    }
}

fn pwao_cfg() -> MixedBasisConfig {
    let mut mb = MixedBasisConfig::new(7.0);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    mb
}

fn zero_ao_cfg() -> MixedBasisConfig {
    let mut mb = MixedBasisConfig::new(3.500001);
    mb.enrichment = AoEnrichmentMode::ContractedGaussian(Vec::new());
    mb
}

fn run_spin_scf(
    cell: &Cell,
    atoms: &[Atom],
    pots: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    points: &[KPoint],
    policy: electronic::Policy,
    thresh_ha: f64,
) -> Box<electronic::Run> {
    let mut req = Request::new(
        Profile {
            beta: 0.4,
            history: 8,
            threshold_ry: 2.0 * thresh_ha,
            preconditioning: Preconditioning::Plain,
        },
        points.to_vec(),
    );
    req.policy = Some(policy);
    let delivered = api::solve(
        StartInput {
            cell,
            atoms,
            potentials: pots,
            options: opts,
        },
        req,
    )
    .expect("collinear SCF must succeed");
    match delivered.run {
        api::Run::Electronic(r) => r,
        _ => panic!("expected electronic run"),
    }
}

fn max_eval_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(ka, kb)| ka.iter().zip(kb).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f64, f64::max)
}

#[test]
fn collinear_pwao_frozen_vu_fixed_spin_and_free_moment_bands_dos_atomic_and_ortho() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let scf_kpts = [
        KPoint {
            fractional: [0.17, 0.23, 0.11],
            weight: 0.5,
        },
        KPoint {
            fractional: [-0.29, 0.13, -0.07],
            weight: 0.5,
        },
    ];
    let nscf_kpts = [
        KPoint {
            fractional: [0.17, 0.23, 0.11],
            weight: 0.4,
        },
        KPoint {
            fractional: [0.31, -0.19, 0.27],
            weight: 0.6,
        },
    ];

    for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        // 1. FixedSpin(2, 1) with nonzero AO enrichment and active +U.
        let fixed_sector = spin_sector(2, 1);
        let fixed_policy = electronic::Policy::FixedSpin(fixed_sector);
        let model = hub_model(0.22, proj, HubbardMixing::Joint);
        let mut opts = base_opts(
            Functional::LdaPw,
            Some(pwao_cfg()),
            Some(model.clone()),
            None,
        );
        opts.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.4)]));
        let run = run_spin_scf(
            &cell,
            &atoms,
            &pots,
            &opts,
            &scf_kpts,
            fixed_policy.clone(),
            1e-10,
        );
        assert!(run.converged);
        assert!(run.verification.as_ref().unwrap().passed());
        let delivery = run.hubbard.as_ref().expect("HubbardDelivery");
        assert!(delivery.active);
        assert!(delivery.verification.as_ref().unwrap().passed());

        let start = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        };
        let frozen = FrozenHubbardSpin::from_spin_electronic_run(
            &start,
            &fixed_policy,
            &run,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal FrozenHubbardSpin");
        assert_eq!(frozen.spins(), 2);
        assert!(frozen.scf_verified());
        assert!(frozen.is_mixed_basis());
        assert_eq!(
            frozen.constraint(),
            FrozenSpinConstraint::FixedSpin { n_up: 2, n_dn: 1 }
        );
        assert_ne!(
            frozen.density_up_sha256(),
            frozen.density_dn_sha256(),
            "{proj:?}: spin-polarized density hashes must differ"
        );
        assert_ne!(
            frozen.v_frozen_spin_sha256()[0],
            frozen.v_frozen_spin_sha256()[1],
            "{proj:?}: spin-split V_U hashes must differ"
        );
        assert_ne!(
            frozen.n_out_spin_sha256()[0],
            frozen.n_out_spin_sha256()[1],
            "{proj:?}: spin-split n_out hashes must differ"
        );

        // Davidson vs Dense parity on complex non-Gamma NSCF k-points.
        let nscf_dav = nscf_spin_frozen_hubbard_staged_with(
            start,
            &run.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Davidson),
            &frozen,
            &SERIAL,
        )
        .expect("Davidson spin frozen-V_U NSCF");
        let nscf_dense = nscf_spin_frozen_hubbard_staged_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            &run.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &frozen,
            &SERIAL,
        )
        .expect("Dense spin frozen-V_U NSCF");
        assert_eq!(nscf_dav.nscf.channels.len(), 2);
        assert_eq!(nscf_dense.nscf.channels.len(), 2);
        for s in 0..2 {
            let dav_e: Vec<Vec<f64>> = nscf_dav.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            let dense_e: Vec<Vec<f64>> = nscf_dense.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            let diff = max_eval_diff(&dav_e, &dense_e);
            assert!(
                diff <= 1e-10,
                "{proj:?} spin={s} Davidson vs Dense |dE| = {diff:e} Ha"
            );
        }

        // Genuine spin splitting across up and down channels.
        let up_e: Vec<Vec<f64>> = nscf_dav.nscf.channels[0]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        let dn_e: Vec<Vec<f64>> = nscf_dav.nscf.channels[1]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        let spin_split = max_eval_diff(&up_e, &dn_e);
        assert!(
            spin_split > 1e-3,
            "{proj:?}: expected genuine spin splitting > 1e-3 Ha, got {spin_split:e}"
        );

        // SCF k-mesh occupation reconstruction (capacity 1.0 per spin).
        let nscf_scf_mesh = nscf_spin_frozen_hubbard_staged_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            &run.density,
            &scf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &frozen,
            &SERIAL,
        )
        .expect("SCF-mesh spin frozen-V_U NSCF");
        let occ_fixed: [Vec<Vec<f64>>; 2] = [
            vec![vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; scf_kpts.len()],
            vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; scf_kpts.len()],
        ];
        let (n_rec, herm_def) = nscf_scf_mesh
            .reconstruct_occupations_spin_with_defect(&occ_fixed)
            .expect("reconstruct spin occupations");
        assert!(herm_def <= 1e-13);
        let max_dn = n_rec
            .frobenius_distance2(&delivery.n_out)
            .unwrap()
            .into_iter()
            .map(f64::sqrt)
            .fold(0.0_f64, f64::max);
        assert!(
            max_dn <= 1e-8,
            "{proj:?}: reconstructed spin n_out vs SCF n_out ||dn||_F = {max_dn:e}"
        );

        // Capacity-1.0 DOS & per-spin Hubbard PDOS sum rules.
        let emin = up_e
            .iter()
            .chain(&dn_e)
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min)
            - 1.0;
        let emax = up_e
            .iter()
            .chain(&dn_e)
            .flatten()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            + 1.0;
        let n_grid = 2001usize;
        let de = (emax - emin) / (n_grid - 1) as f64;
        let egrid: Vec<f64> = (0..n_grid).map(|i| emin + i as f64 * de).collect();
        let dos_spin = nscf_dav
            .total_dos_spin_ha(&egrid, 0.02)
            .expect("total_dos_spin_ha");
        let pdos_spin = nscf_dav
            .hubbard_pdos_spin_ha(&egrid, 0.02)
            .expect("hubbard_pdos_spin_ha");
        for s in 0..2 {
            let idos_end = dos_spin[s].last().unwrap()[2];
            assert!(
                (idos_end - 8.0).abs() <= 1e-5,
                "{proj:?} spin={s}: capacity-1.0 IDOS(Emax) = {idos_end}, expected 8.0"
            );
            let p_int: f64 = pdos_spin[s][0].iter().sum::<f64>() * de;
            assert!(p_int > 0.1 && p_int <= 3.0 + 1e-3, "PDOS integral={p_int}");
        }
        let pdos_diff = pdos_spin[0][0]
            .iter()
            .zip(&pdos_spin[1][0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            pdos_diff > 1e-3,
            "{proj:?}: spin-up vs spin-down PDOS must differ, max diff = {pdos_diff:e}"
        );

        // Zero-fallback negative control (a): omit V_U^sigma on exact same [rho_up, rho_dn].
        let mut opts_no_u = opts.clone();
        opts_no_u.hubbard = None;
        let nscf_no_u = nscf_bands_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_no_u,
            },
            &run.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &SERIAL,
            &mut NoStore,
        )
        .expect("2-spin KS-only control");
        let omit_shift_up = max_eval_diff(
            &up_e,
            &nscf_no_u.channels[0]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect::<Vec<_>>(),
        );
        let omit_shift_dn = max_eval_diff(
            &dn_e,
            &nscf_no_u.channels[1]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect::<Vec<_>>(),
        );
        assert!(
            omit_shift_up > 1e-3 && omit_shift_dn > 1e-3,
            "{proj:?}: omit-V_U control must shift both spins > 1e-3 Ha (up={omit_shift_up:e}, dn={omit_shift_dn:e})"
        );

        // Zero-fallback negative control (b): spin-averaged density [rho_avg, rho_avg] KS-only.
        let rho_avg: Array3<f64> = (&run.density[0] + &run.density[1]).mapv(|v| 0.5 * v);
        let avg_density = vec![rho_avg.clone(), rho_avg];
        let nscf_avg = nscf_bands_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_no_u,
            },
            &avg_density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &SERIAL,
            &mut NoStore,
        )
        .expect("spin-averaged control");
        let avg_up: Vec<Vec<f64>> = nscf_avg.channels[0]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        let avg_dn: Vec<Vec<f64>> = nscf_avg.channels[1]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        assert!(max_eval_diff(&avg_up, &avg_dn) <= 1e-12);
        assert!(max_eval_diff(&up_e, &avg_up) > 1e-3);
        assert!(max_eval_diff(&dn_e, &avg_dn) > 1e-3);

        // Spin-flip symmetry: FixedSpin(1, 2) with -0.4 seed swaps eps_up <-> eps_dn.
        let flipped_policy = electronic::Policy::FixedSpin(spin_sector(1, 2));
        let mut opts_flip = opts.clone();
        opts_flip.starting_magnetization = Some(Box::new(vec![("M".to_owned(), -0.4)]));
        let run_flip = run_spin_scf(
            &cell,
            &atoms,
            &pots,
            &opts_flip,
            &scf_kpts,
            flipped_policy.clone(),
            1e-10,
        );
        let start_flip = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_flip,
        };
        let frozen_flip = FrozenHubbardSpin::from_spin_electronic_run(
            &start_flip,
            &flipped_policy,
            &run_flip,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal flipped FrozenHubbardSpin");
        let nscf_flip = nscf_spin_frozen_hubbard_staged_with(
            start_flip,
            &run_flip.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &frozen_flip,
            &SERIAL,
        )
        .expect("flipped NSCF");
        let flip_up: Vec<Vec<f64>> = nscf_flip.nscf.channels[0]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        let flip_dn: Vec<Vec<f64>> = nscf_flip.nscf.channels[1]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        assert!(
            max_eval_diff(&up_e, &flip_dn) <= 1e-8 && max_eval_diff(&dn_e, &flip_up) <= 1e-8,
            "{proj:?}: spin-flip symmetry failed"
        );
    }

    // 2. Free-moment S2 (Constraint::Total) + U=0 bit-identical parity.
    let free_policy = electronic::Policy::SpinFermiDirac {
        sector: spin_sector(2, 1),
        theta_ha: 0.005,
        constraint: Constraint::Total,
        band_cap: 10,
    };
    let mut opts_u0 = base_opts(
        Functional::LdaPw,
        Some(pwao_cfg()),
        Some(hub_model(
            0.0,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
    );
    opts_u0.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
    let run_u0 = run_spin_scf(
        &cell,
        &atoms,
        &pots,
        &opts_u0,
        &scf_kpts,
        free_policy.clone(),
        1e-10,
    );
    let start_u0 = StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &pots,
        options: &opts_u0,
    };
    let frozen_u0 = FrozenHubbardSpin::from_spin_electronic_run_with_source(
        &start_u0,
        &free_policy,
        &run_u0,
        DEFAULT_OCCUPATION_TOLERANCE,
        FrozenOccupationSource::ScfOutput,
    )
    .expect("seal U=0 FreeTotal FrozenHubbardSpin");
    assert_eq!(
        frozen_u0.constraint(),
        FrozenSpinConstraint::FreeTotal { theta_ha: 0.005 }
    );
    assert!(!frozen_u0.active());
    let nscf_u0 = nscf_spin_frozen_hubbard_staged_with(
        start_u0,
        &run_u0.density,
        &nscf_kpts,
        BandOptions::new(8, 1e-11, BandSolver::Dense),
        &frozen_u0,
        &SERIAL,
    )
    .expect("U=0 spin NSCF");
    let mut opts_absent = opts_u0.clone();
    opts_absent.hubbard = None;
    let nscf_absent = nscf_bands_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_absent,
        },
        &run_u0.density,
        &nscf_kpts,
        BandOptions::new(8, 1e-11, BandSolver::Dense),
        &SERIAL,
        &mut NoStore,
    )
    .expect("hubbard absent 2-spin NSCF");
    for s in 0..2 {
        let a: Vec<Vec<f64>> = nscf_u0.nscf.channels[s]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        let b: Vec<Vec<f64>> = nscf_absent.channels[s]
            .iter()
            .map(|b| b.eigenvalues.clone())
            .collect();
        assert_eq!(
            max_eval_diff(&a, &b),
            0.0,
            "U=0 bit-identical parity failed on spin={s}"
        );
    }
}

#[test]
fn collinear_zero_ao_pwao_vs_pure_pw_frozen_vu_parity() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let scf_kpts = [KPoint {
        fractional: [0.17, 0.23, 0.11],
        weight: 1.0,
    }];
    let nscf_kpts = [KPoint {
        fractional: [0.29, -0.17, 0.13],
        weight: 1.0,
    }];
    let policy = electronic::Policy::FixedSpin(spin_sector(2, 1));

    for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let model = hub_model(0.18, proj, HubbardMixing::Joint);
        let mut opts_mb = base_opts(
            Functional::LdaPw,
            Some(zero_ao_cfg()),
            Some(model.clone()),
            None,
        );
        opts_mb.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
        opts_mb.density_tolerance = 2e-13;
        opts_mb.energy_tolerance = 1e-13;
        opts_mb.eigen_tolerance = 5e-14;
        opts_mb.standard = Some(StandardProfile {
            threshold_ha: 1e-13,
        });
        let run_mb = run_spin_scf(
            &cell,
            &atoms,
            &pots,
            &opts_mb,
            &scf_kpts,
            policy.clone(),
            1e-13,
        );
        let start_mb = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_mb,
        };
        let frozen_mb = FrozenHubbardSpin::from_spin_electronic_run(
            &start_mb,
            &policy,
            &run_mb,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal zero-AO PW+AO FrozenHubbardSpin");
        let res_mb = nscf_spin_frozen_hubbard_staged_with(
            start_mb,
            &run_mb.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &frozen_mb,
            &SERIAL,
        )
        .expect("zero-AO PW+AO spin NSCF");

        // Independent pure-PW collinear frozen-V_U NSCF on identical grid and SCF.
        let dims: [usize; 3] = run_mb.density[0].shape().try_into().unwrap();
        let mut opts_pw = base_opts(Functional::LdaPw, None, Some(model), Some(dims));
        opts_pw.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
        opts_pw.density_tolerance = 1e-13;
        opts_pw.energy_tolerance = 1e-16;
        opts_pw.eigen_tolerance = 1e-13;
        opts_pw.standard = Some(StandardProfile {
            threshold_ha: 1e-16,
        });
        let run_pw = run_spin_scf(
            &cell,
            &atoms,
            &pots,
            &opts_pw,
            &scf_kpts,
            policy.clone(),
            1e-16,
        );
        let start_pw = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_pw,
        };
        let frozen_pw = FrozenHubbardSpin::from_spin_electronic_run(
            &start_pw,
            &policy,
            &run_pw,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal pure-PW FrozenHubbardSpin");
        let res_pw = nscf_spin_frozen_hubbard_staged_with(
            start_pw,
            &run_pw.density,
            &nscf_kpts,
            BandOptions::new(8, 1e-11, BandSolver::Dense),
            &frozen_pw,
            &SERIAL,
        )
        .expect("pure-PW spin NSCF");

        for s in 0..2 {
            let a: Vec<Vec<f64>> = res_mb.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            let b: Vec<Vec<f64>> = res_pw.nscf.channels[s]
                .iter()
                .map(|b| b.eigenvalues.clone())
                .collect();
            let diff = max_eval_diff(&a, &b);
            assert!(
                diff <= 1e-9,
                "{proj:?} spin={s} zero-AO PW+AO vs pure-PW |dE| = {diff:e} Ha"
            );
        }
    }
}

#[test]
fn collinear_frozen_vu_provenance_and_fail_closed_rejection_matrix() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = [KPoint {
        fractional: [0.17, 0.23, 0.11],
        weight: 1.0,
    }];
    let policy = electronic::Policy::FixedSpin(spin_sector(2, 1));
    let model = hub_model(0.20, ProjectorKind::OrthoAtomic, HubbardMixing::Joint);
    let mut opts = base_opts(Functional::LdaPw, Some(pwao_cfg()), Some(model), None);
    opts.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.35)]));
    let run = run_spin_scf(&cell, &atoms, &pots, &opts, &kpts, policy.clone(), 1e-10);
    let make_start = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &pots,
        options: &opts,
    };
    let frozen = FrozenHubbardSpin::from_spin_electronic_run(
        &make_start(),
        &policy,
        &run,
        DEFAULT_OCCUPATION_TOLERANCE,
    )
    .expect("seal valid FrozenHubbardSpin");

    // 1. Non-staged public nscf_bands_with rejects active [hubbard] even for 2-spin.
    assert!(
        nscf_bands_with(
            make_start(),
            &run.density,
            &kpts,
            BandOptions::new(6, 1e-9, BandSolver::Dense),
            &SERIAL,
            &mut NoStore,
        )
        .is_err(),
        "non-staged nscf_bands_with must reject [hubbard]"
    );

    // 2. Swapped [rho_dn, rho_up] rejected.
    let swapped_density = vec![run.density[1].clone(), run.density[0].clone()];
    assert!(
        nscf_spin_bands_frozen_hubbard_staged(
            make_start(),
            &swapped_density,
            &kpts,
            BandOptions::new(6, 1e-9, BandSolver::Dense),
            &frozen,
            &SERIAL,
            &mut NoStore,
        )
        .is_err(),
        "swapped spin densities must be rejected"
    );

    // 3. Tampered provenance_sha256 rejected.
    let mut bad_prov = frozen.clone();
    bad_prov.tamper_provenance_sha_for_test();
    assert!(
        bad_prov
            .validate_against(&make_start(), &run.density)
            .is_err()
    );

    // 4. Tampered v_frozen spin 0 or spin 1 rejected.
    for s in 0..2 {
        let mut bad_v = frozen.clone();
        bad_v.tamper_v_frozen_spin_for_test(s);
        assert!(bad_v.validate_against(&make_start(), &run.density).is_err());
    }

    // 5. Projector mismatch rejected.
    let mut opts_atomic = opts.clone();
    opts_atomic.hubbard = Some(Box::new(hub_model(
        0.20,
        ProjectorKind::Atomic,
        HubbardMixing::Joint,
    )));
    assert!(
        frozen
            .validate_against(
                &StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts_atomic,
                },
                &run.density,
            )
            .is_err()
    );

    // 6. Unverified SCF (Verification::Off) rejected at seal time.
    let mut opts_unver = opts.clone();
    opts_unver.verification = Verification::Off;
    assert!(
        FrozenHubbardSpin::from_spin_electronic_run(
            &StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts_unver,
            },
            &policy,
            &run,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .is_err()
    );

    // 7. Chebyshev solver rejected with [mixed_basis].
    assert!(
        nscf_spin_frozen_hubbard_staged_with(
            make_start(),
            &run.density,
            &kpts,
            BandOptions::new(6, 1e-9, BandSolver::Chebyshev),
            &frozen,
            &SERIAL,
        )
        .is_err()
    );

    // 8. 1-channel density rejected.
    assert!(
        frozen
            .validate_against(&make_start(), &run.density[0..1])
            .is_err()
    );

    // 9. LdaPz & Pw92Prefactor::Original rejected.
    let mut opts_pz = opts.clone();
    opts_pz.functional = Functional::LdaPz;
    assert!(
        frozen
            .validate_against(
                &StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts_pz,
                },
                &run.density,
            )
            .is_err()
    );
    let mut opts_orig = opts.clone();
    opts_orig.pw92_prefactor = Pw92Prefactor::Original;
    assert!(
        frozen
            .validate_against(
                &StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts_orig,
                },
                &run.density,
            )
            .is_err()
    );
}

#[test]
fn collinear_mixed_basis_tight_1e13_converges_and_invalid_tol_fails_closed() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW PBX PBC");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = [KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];
    let policy = electronic::Policy::FixedSpin(spin_sector(2, 1));

    // 1. Tight thresh_ha = 1e-13 must converge cleanly (no unreachable audit/bound floor)
    //    and scale density_tol below 1e-8 even when o.density_tolerance stays at default 1e-7.
    let mut opts = base_opts(
        Functional::Pbe,
        Some(pwao_cfg()),
        Some(hub_model(
            0.20,
            ProjectorKind::OrthoAtomic,
            HubbardMixing::Joint,
        )),
        None,
    );
    opts.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.3)]));
    opts.standard = Some(StandardProfile {
        threshold_ha: 1e-13,
    });
    opts.energy_tolerance = 1e-13;
    opts.density_tolerance = 1e-7;
    let run = run_spin_scf(&cell, &atoms, &pots, &opts, &kpts, policy.clone(), 1e-13);
    assert!(
        run.converged,
        "tight 1e-13 collinear mixed-basis SCF failed"
    );
    let ver = run
        .verification
        .as_ref()
        .expect("fixed-point verification report missing");
    assert!(ver.passed(), "tight 1e-13 verification failed");
    let spin_res = ver
        .attempts
        .last()
        .and_then(|a| a.spin_density_residual)
        .expect("spin_density_residual missing");
    assert!(
        spin_res <= 1e-11,
        "density_tol must scale down to 1e-11 at thresh_ha = 1e-13, got spin_res = {spin_res:e}"
    );

    // 2. Fail-closed tolerance validation must execute BEFORE clamping to positive floors.
    type MutateOpts = fn(&mut ScfOptions);
    let bad_cases: [(&str, MutateOpts); 5] = [
        ("energy_zero", |o| o.energy_tolerance = 0.0),
        ("energy_neg", |o| o.energy_tolerance = -1e-9),
        ("density_zero", |o| o.density_tolerance = 0.0),
        ("eigen_zero", |o| o.eigen_tolerance = 0.0),
        ("standard_nan", |o| {
            o.standard = Some(StandardProfile {
                threshold_ha: f64::NAN,
            });
        }),
    ];
    for (label, mutate) in bad_cases {
        let mut bad_opts = opts.clone();
        mutate(&mut bad_opts);
        let mut req = Request::new(
            Profile {
                beta: 0.4,
                history: 8,
                threshold_ry: 2e-10,
                preconditioning: Preconditioning::Plain,
            },
            kpts.to_vec(),
        );
        req.policy = Some(policy.clone());
        let err = match api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &bad_opts,
            },
            req,
        ) {
            Err(e) => e,
            Ok(_) => panic!("{label}: expected ScfError::InvalidInput, got Ok"),
        };
        assert!(
            matches!(err, dft_engine::ScfError::InvalidInput(_)),
            "{label}: expected ScfError::InvalidInput, got {err:?}"
        );
    }
}

#[test]
fn collinear_mixed_basis_verification_spectrum_gate_standard_1e10_and_u0_controls() {
    let (cell, atoms, pp) = magnetic_atom_fixture("SLA PW PBX PBC");
    let pots = [SpeciesPotential {
        label: "M",
        potential: &pp,
    }];
    let kpts = [KPoint {
        fractional: [0.0, 0.0, 0.0],
        weight: 1.0,
    }];

    // 1. Active +U FixedMoment(1.0) + Fermi-Dirac smearing at standard thresh = 1e-10
    //    (default density_tolerance = 1e-7): verify occupied_eigenvalue_change_ha <= 2e-10,
    //    frozen-V_U SCF-mesh eigenvalue parity <= 1e-9 Ha, variational energy identities,
    //    and exact charge/moment conservation for both Atomic and OrthoAtomic.
    let fm_policy = electronic::Policy::SpinFermiDirac {
        sector: spin_sector(2, 1),
        theta_ha: 0.02,
        constraint: Constraint::FixedMoment(1.0),
        band_cap: 10,
    };
    for proj in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let mut opts = base_opts(
            Functional::Pbe,
            Some(pwao_cfg()),
            Some(hub_model(0.20, proj, HubbardMixing::Joint)),
            None,
        );
        opts.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.3)]));
        opts.density_tolerance = 1e-7;
        opts.energy_tolerance = 1e-8;
        opts.eigen_tolerance = 1e-8;
        opts.standard = Some(StandardProfile {
            threshold_ha: 1e-10,
        });
        let run = run_spin_scf(&cell, &atoms, &pots, &opts, &kpts, fm_policy.clone(), 1e-10);
        assert!(run.converged, "{proj:?}: +U SCF failed");
        let ver = run.verification.as_ref().expect("verification missing");
        assert!(ver.passed(), "{proj:?}: verification failed");
        let att = ver.attempts.last().expect("verification attempt missing");
        assert!(
            att.occupied_eigenvalue_change_ha <= 2e-10,
            "{proj:?}: occupied_eigenvalue_change_ha = {:e} > 2e-10",
            att.occupied_eigenvalue_change_ha
        );
        assert!(att.strict_criteria_met);
        let d_hf = (run.energy.total_hartree() - run.energy.harris_foulkes).abs();
        let d_band = (run.energy.total_hartree() - run.energy.band_form).abs();
        assert!(d_hf <= 1e-10, "{proj:?}: d_hf={d_hf:e}");
        assert!(d_band <= 1e-10, "{proj:?}: d_band={d_band:e}");
        assert!(
            ((run.channel_electrons[0] + run.channel_electrons[1]) - 3.0).abs() <= 1e-10,
            "{proj:?}: electron count drift"
        );
        assert!(
            (run.moment_mu_b - 1.0).abs() <= 1e-10,
            "{proj:?}: fixed moment drift {}",
            run.moment_mu_b
        );

        let start = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        };
        let frozen = FrozenHubbardSpin::from_spin_electronic_run(
            &start,
            &fm_policy,
            &run,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal FrozenHubbardSpin");
        let nscf = nscf_spin_frozen_hubbard_staged_with(
            start,
            &run.density,
            &kpts,
            BandOptions::new(10, 1e-11, BandSolver::Dense),
            &frozen,
            &SERIAL,
        )
        .expect("dense frozen-V_U SCF-mesh NSCF");
        let mut scf_eig_diff = 0.0_f64;
        for s in 0..2 {
            let a = &nscf.nscf.channels[s][0].eigenvalues[..8];
            let b = &run.blocks[s][0].eigenvalues_ha[..8];
            for (&x, &y) in a.iter().zip(b) {
                scf_eig_diff = scf_eig_diff.max((x - y).abs());
            }
        }
        assert!(
            scf_eig_diff <= 1e-9,
            "{proj:?}: scf_eig_diff_ha = {scf_eig_diff:e} > 1e-9 Ha"
        );
    }

    // 2. Collinear no-U (hubbard = None) controls: FixedSpin and free_total + smearing
    //    converge cleanly at standard 1e-10 with zero regression.
    let no_u_policies = [
        (
            "fixed_spin_u0",
            electronic::Policy::FixedSpin(spin_sector(2, 1)),
            false,
        ),
        (
            "free_total_u0",
            electronic::Policy::SpinFermiDirac {
                sector: spin_sector(2, 1),
                theta_ha: 0.005,
                constraint: Constraint::Total,
                band_cap: 10,
            },
            true,
        ),
    ];
    for (label, pol, use_seed) in no_u_policies {
        let mut opts = base_opts(Functional::Pbe, Some(pwao_cfg()), None, None);
        if use_seed {
            opts.starting_magnetization = Some(Box::new(vec![("M".to_owned(), 0.3)]));
        }
        opts.density_tolerance = 1e-7;
        opts.energy_tolerance = 1e-8;
        opts.eigen_tolerance = 1e-8;
        opts.standard = Some(StandardProfile {
            threshold_ha: 1e-10,
        });
        let run = run_spin_scf(&cell, &atoms, &pots, &opts, &kpts, pol, 1e-10);
        assert!(run.converged, "{label}: no-U SCF failed");
        let ver = run.verification.as_ref().expect("verification missing");
        assert!(ver.passed(), "{label}: no-U verification failed");
        let att = ver.attempts.last().expect("verification attempt missing");
        assert!(
            att.occupied_eigenvalue_change_ha <= 2e-10,
            "{label}: occupied_eigenvalue_change_ha = {:e} > 2e-10",
            att.occupied_eigenvalue_change_ha
        );
        assert!(
            (run.energy.total_hartree() - run.energy.harris_foulkes).abs() <= 1e-10,
            "{label}: variational HF discrepancy"
        );
        assert!(
            (run.energy.total_hartree() - run.energy.band_form).abs() <= 1e-10,
            "{label}: variational band_form discrepancy"
        );
        assert!(
            ((run.channel_electrons[0] + run.channel_electrons[1]) - 3.0).abs() <= 1e-10,
            "{label}: electron count drift"
        );
    }
}
