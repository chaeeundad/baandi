//! Stage 4a qualification tests for PW+AO DFT+U analytic forces (#200 §§3.3, 4, 5):
//! 1. Fail-closed public `api::solve(..., forces=true)` and direct `dft_engine::forces(&ForceState)`
//!    guards remain intact for active `U` (both `Atomic` and `OrthoAtomic`).
//! 2. `U = 0` inactive-path numerical regression against non-Hubbard baseline forces.
//! 3. Skew-Hermitian gauge diagnostic (`chi^dag r^comp = 0` sufficient condition, §5.1a,
//!    and exact per-state no-false-converse check, §5.1b), plus single-pass vs distributed
//!    Pulay residual parity (`FailClosed` and `ExactDaleckiiKrein`).
//! 4. Staged active-U central finite-difference force verification on a skewed cell for
//!    both `Atomic` and `OrthoAtomic` (including `ExactDaleckiiKrein`), Newton's 3rd law,
//!    ablation proving the Pulay `V_U |psi>` term is active and required for FD agreement,
//!    and 2-rank simulated MPI parity.

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    ElectronicState, ForceState, Functional, Mixing, ScfOptions, SpeciesPotential, StandardProfile,
    Verification,
    mixed_basis::{
        StagedHubbardForceOptions, staged_hubbard_forces_for_qualification,
        staged_hubbard_forces_for_qualification_with_options,
    },
    refscf::{
        api::{self, Derivatives, Request},
        electronic::{Policy, Run},
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm};
use dft_physics::{
    data::{Array3, Complex64, Fft3d, FftPlan3d, Hartree, erf},
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local},
    hartree,
    hubbard::{
        self as phys_hubbard, AoChannel, Occupations as HubbardOccupations, ProjectorKind,
        Site as HubbardSite, projectors as hubbard_projectors,
    },
    mixed_basis::{
        AoEnrichmentMode, MixedBasisConfig, MixedBasisSpace, MixedBasisSpecies,
        TruncationForcePolicy, pulay_forces_at_k_with_extra_residual,
        pulay_gauge_diagnostic_from_chi_projection,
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

/// Synthetic NC UPF with normalized s/p/d PP_PSWFC channels (matching mixed_basis_hubbard.rs).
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC PW+AO HUBBARD FORCE TEST</PP_INFO>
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

fn build_options(
    ecut_pw_ha: f64,
    mb_cfg: MixedBasisConfig,
    hub: Option<HubbardModel>,
    thresh_ha: f64,
) -> ScfOptions {
    ScfOptions {
        functional: Functional::LdaPw,
        start_density: dft_engine::StartDensity::Atomic,
        cutoff_hartree: ecut_pw_ha,
        bands: Some(8),
        max_iterations: 160,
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
        mixed_basis: Some(Box::new(mb_cfg)),
        hubbard: hub.map(Box::new),
        ..ScfOptions::default()
    }
}

fn solve_fd_electronic(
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
    let del = api::solve(input, req).unwrap();
    let run = Box::new(del.run.into_electronic().unwrap());
    assert!(run.converged, "SCF failed to converge");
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

#[test]
fn public_and_direct_active_u_force_guards_remain_fail_closed() {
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
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-10;
    let mb = MixedBasisConfig::new(5.0);

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let hub = hubbard_model(0.18, 0.03, projector);
        let opts = build_options(2.5, mb.clone(), Some(hub), thresh);

        // 1. Qualified nonmagnetic NC FD symmetry=off PW+AO active-U now succeeds via
        //    public api::solve(..., forces = true) and direct dft_engine::forces(&ForceState),
        //    matching staged_hubbard_forces_for_qualification bit-for-bit (Lane C3 / #200).
        let mut req = Request::new(scf_profile(thresh), kpts.clone());
        req.policy = Some(Policy::FermiDirac {
            theta_ha: 0.015,
            band_cap: 10,
        });
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            deferred: false,
            pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
        };
        let delivered = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts,
            },
            req,
        )
        .expect("qualified PW+AO active-U api::solve forces=true must succeed");
        let f_api = delivered
            .derivatives
            .forces
            .expect("api::solve must deliver forces");
        assert!(f_api.hubbard.is_some());

        let run = solve_fd_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
        let state = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        };
        let f_direct =
            dft_engine::forces(&state).expect("qualified PW+AO direct forces must succeed");
        let f_staged = staged_hubbard_forces_for_qualification(&state).expect("staged forces");
        for (a, b) in f_direct.values.iter().zip(&f_staged.values) {
            for axis in 0..3 {
                assert_eq!(
                    a[axis], b[axis],
                    "direct vs staged force parity ({projector:?})"
                );
            }
        }
        for (a, b) in f_api.values.iter().zip(&f_direct.values) {
            for axis in 0..3 {
                assert!(
                    (a[axis] - b[axis]).abs() < 1e-12,
                    "api::solve vs direct force parity ({projector:?})"
                );
            }
        }

        // 2. Unqualified active-U force paths MUST STILL fail closed with "hubbard":
        //    (a) Verification::Off on PW+AO; (b) stripped options.hubbard; (c) pure-PW (mixed_basis = None).
        let mut opts_unver = opts.clone();
        opts_unver.verification = Verification::Off;
        let err_unver = dft_engine::forces(&ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_unver,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        })
        .expect_err("Verification::Off PW+AO active-U direct forces must fail closed");
        assert!(
            err_unver.to_string().to_lowercase().contains("hubbard"),
            "Verification::Off error must mention hubbard ({projector:?}): {err_unver}"
        );

        let mut opts_stripped = opts.clone();
        opts_stripped.hubbard = None;
        let err_stripped = dft_engine::forces(&ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_stripped,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        })
        .expect_err("stripped options.hubbard direct forces must fail closed");
        assert!(
            err_stripped.to_string().to_lowercase().contains("hubbard"),
            "stripped options error must mention hubbard ({projector:?}): {err_stripped}"
        );

        let mut opts_pure_pw = opts.clone();
        opts_pure_pw.mixed_basis = None;
        let run_pure_pw =
            solve_fd_electronic(&cell, &atoms, &species, &opts_pure_pw, kpts.clone(), thresh);
        let err_pure_pw = dft_engine::forces(&ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_pure_pw,
            electronic: ElectronicState::Reference(&run_pure_pw),
            density_floor: None,
            symmetry: &[],
        })
        .expect_err("pure-PW active-U direct forces must remain fail-closed pending #78/#208");
        assert!(
            err_pure_pw.to_string().to_lowercase().contains("hubbard"),
            "pure-PW active-U force error must mention hubbard ({projector:?}): {err_pure_pw}"
        );
    }
}

#[test]
fn u_zero_inactive_path_matches_baseline_forces() {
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
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let mb = MixedBasisConfig::new(5.0);

    let opts_plain = build_options(2.5, mb.clone(), None, thresh);
    let opts_u0 = build_options(
        2.5,
        mb,
        Some(hubbard_model(0.0, 0.0, ProjectorKind::OrthoAtomic)),
        thresh,
    );

    let run_plain = solve_fd_electronic(&cell, &atoms, &species, &opts_plain, kpts.clone(), thresh);
    let run_u0 = solve_fd_electronic(&cell, &atoms, &species, &opts_u0, kpts, thresh);

    let f_plain = dft_engine::forces(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_plain,
        electronic: ElectronicState::Reference(&run_plain),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();
    let f_u0_direct = dft_engine::forces(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_u0,
        electronic: ElectronicState::Reference(&run_u0),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();
    let f_u0_staged = staged_hubbard_forces_for_qualification(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_u0,
        electronic: ElectronicState::Reference(&run_u0),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();

    assert!(!f_u0_staged.hubbard_active);
    let max_diff_direct = f_plain
        .values
        .iter()
        .flatten()
        .zip(f_u0_direct.values.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_diff_staged = f_plain
        .values
        .iter()
        .flatten()
        .zip(f_u0_staged.values.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff_direct < 1e-13 && max_diff_staged < 1e-13,
        "U=0 force mismatch vs baseline: direct={max_diff_direct:.3e}, staged={max_diff_staged:.3e}"
    );
    assert!(
        f_u0_staged
            .pulay_hubbard
            .iter()
            .flatten()
            .all(|&v| v == 0.0)
            && f_u0_staged
                .hubbard_projector
                .iter()
                .flatten()
                .all(|&v| v == 0.0),
        "U=0 staged Hubbard force components must be identically zero"
    );
}

#[test]
fn skew_hermitian_gauge_diagnostic_respects_sufficiency_and_no_false_converse() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let (cell, atoms) = skewed_metal_oxide();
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
    let mb_cfg = MixedBasisConfig::new(5.0);
    let k = [0.25, 0.125, 0.0];
    let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(2.5), k).unwrap();
    let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(5.0), k).unwrap();
    let space =
        MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &mb_cfg).unwrap();
    assert!(
        space.n_ao_kept() >= 2,
        "need at least 2 AO modes for gauge test"
    );

    let n_mixed = space.n_mixed();
    let n_ao = space.n_ao_kept();
    let mut u_mixed = ComplexMatrix::zeros(n_mixed, 1).unwrap();
    for j in 0..n_ao {
        u_mixed[(space.n_pw() + j, 0)] =
            Complex64::new(0.3 + 0.1 * j as f64, -0.2 + 0.05 * j as f64);
    }

    // Case 1 (§5.1a): chi^dag r = 0 -> zero residual and zero skew-Hermitian gauge leakage.
    let y_zero = ComplexMatrix::zeros(n_ao, 1).unwrap();
    let d_zero =
        pulay_gauge_diagnostic_from_chi_projection(&space, &u_mixed, &y_zero, &[2.0], 1.0).unwrap();
    assert_eq!(d_zero.max_chi_dag_r_norm, 0.0);
    assert_eq!(d_zero.max_skew_gauge_leakage, 0.0);

    // Case 2 (§5.1b no-false-converse): collinear real scaling y = alpha * u_AO (alpha in R\{0})
    // gives ||chi^dag r|| > 0, YET exact skew-Hermitian gauge leakage MUST be zero!
    let alpha = -0.37_f64;
    let mut y_collinear = ComplexMatrix::zeros(n_ao, 1).unwrap();
    for j in 0..n_ao {
        y_collinear[(j, 0)] = u_mixed[(space.n_pw() + j, 0)] * alpha;
    }
    let d_collinear =
        pulay_gauge_diagnostic_from_chi_projection(&space, &u_mixed, &y_collinear, &[2.0], 1.0)
            .unwrap();
    assert!(
        d_collinear.max_chi_dag_r_norm > 0.1,
        "collinear real scaling must have nonzero ||chi^dag r||, got {}",
        d_collinear.max_chi_dag_r_norm
    );
    assert!(
        d_collinear.max_skew_gauge_leakage < 1e-13,
        "collinear real scaling must have zero skew-Hermitian gauge leakage (no false converse), got {:e}",
        d_collinear.max_skew_gauge_leakage
    );

    // Case 3 (§5.1b broken gauge invariance): non-collinear y breaks skew-Hermitian invariance
    // and matches explicit evaluation 2 Re <A u_AO | y> for a normalized skew-Hermitian generator A.
    let mut y_noncol = ComplexMatrix::zeros(n_ao, 1).unwrap();
    for j in 0..n_ao {
        let phase = if j % 2 == 0 {
            Complex64::new(0.4, 0.9)
        } else {
            Complex64::new(-0.7, 0.2)
        };
        y_noncol[(j, 0)] = phase * (1.0 + 0.2 * j as f64);
    }
    let d_noncol =
        pulay_gauge_diagnostic_from_chi_projection(&space, &u_mixed, &y_noncol, &[2.0], 1.0)
            .unwrap();
    // Construct the optimal normalized skew-Hermitian generator A = -S / ||S||_F,
    // where S = (y x^dag - x y^dag) / 2.
    let mut s_mat = ComplexMatrix::zeros(n_ao, n_ao).unwrap();
    let mut s_norm2 = 0.0_f64;
    for i in 0..n_ao {
        let xi = u_mixed[(space.n_pw() + i, 0)];
        let yi = y_noncol[(i, 0)];
        for j in 0..n_ao {
            let xj = u_mixed[(space.n_pw() + j, 0)];
            let yj = y_noncol[(j, 0)];
            let sij = 0.5 * (yi * xj.conj() - xi * yj.conj());
            s_mat[(i, j)] = sij;
            s_norm2 += sij.norm_sqr();
        }
    }
    let s_norm = s_norm2.sqrt();
    let mut a_gen = ComplexMatrix::zeros(n_ao, n_ao).unwrap();
    for i in 0..n_ao {
        for j in 0..n_ao {
            a_gen[(i, j)] = -s_mat[(i, j)] / s_norm;
        }
    }
    let mut u_ao = ComplexMatrix::zeros(n_ao, 1).unwrap();
    for j in 0..n_ao {
        u_ao[(j, 0)] = u_mixed[(space.n_pw() + j, 0)];
    }
    let a_u = gemm(&a_gen, MatrixOp::Identity, &u_ao, MatrixOp::Identity).unwrap();
    let direct_leak = (2.0
        * (0..n_ao)
            .map(|j| a_u[(j, 0)].conj() * y_noncol[(j, 0)])
            .sum::<Complex64>()
            .re)
        .abs();
    assert!(
        (d_noncol.max_skew_gauge_leakage - direct_leak).abs() < 1e-13,
        "diagnostic skew leakage ({:.12e}) != direct 2 Re<A u_AO|y> ({:.12e})",
        d_noncol.max_skew_gauge_leakage,
        direct_leak
    );
}

#[test]
fn staged_active_u_forces_match_central_fd_and_prove_pulay_and_gauge() {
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
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-12;
    let delta = 1e-3;
    let mut mb = MixedBasisConfig::new(5.0);
    mb.enrichment = AoEnrichmentMode::Pswfc;
    mb.dense_solver_max_dim = 768;

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let hub = hubbard_model(0.22, 0.02, projector);
        let opts = build_options(2.5, mb.clone(), Some(hub), thresh);
        let run0 = solve_fd_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
        let state0 = ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run0),
            density_floor: None,
            symmetry: &[],
        };

        let full = staged_hubbard_forces_for_qualification(&state0).unwrap();
        let no_hub_pulay = staged_hubbard_forces_for_qualification_with_options(
            &state0,
            StagedHubbardForceOptions {
                include_hubbard_pulay: false,
                evaluate_gauge_diagnostic: false,
            },
        )
        .unwrap();

        // 1. Gauge diagnostic holds for full residual (chi^dag r^comp ~ 0),
        //    and omitting V_U breaks both chi^dag r^comp and skew-Hermitian gauge invariance.
        assert!(
            full.gauge.total_residual.max_chi_dag_r_norm < 1e-7,
            "({projector:?}) full residual ||chi^dag r^comp|| too large: {:e}",
            full.gauge.total_residual.max_chi_dag_r_norm
        );
        assert!(
            full.gauge.total_residual.max_skew_gauge_leakage < 1e-7,
            "({projector:?}) full residual skew-Hermitian gauge leakage too large: {:e}",
            full.gauge.total_residual.max_skew_gauge_leakage
        );
        assert!(
            full.gauge.ks_only_residual.max_chi_dag_r_norm > 1e-3,
            "({projector:?}) expected non-trivial KS-only ||chi^dag r_KS^comp|| when U is active, got {:e}",
            full.gauge.ks_only_residual.max_chi_dag_r_norm
        );
        assert!(
            full.gauge.ks_only_residual.max_skew_gauge_leakage > 1e-4,
            "({projector:?}) expected non-trivial KS-only skew-Hermitian gauge leakage when V_U is omitted, got {:e}",
            full.gauge.ks_only_residual.max_skew_gauge_leakage
        );

        // 2. Central FD check on both the Hubbard metal atom (0) and the non-Hubbard ligand (1).
        let mut max_fd_err_full = 0.0_f64;
        let mut max_fd_err_no_pulay = 0.0_f64;
        let mut fd_net = [0.0_f64; 3];
        for atom_idx in 0..atoms.len() {
            for (axis, fd_axis) in fd_net.iter_mut().enumerate() {
                let atoms_p = displace_atom_cartesian(&cell, &atoms, atom_idx, axis, delta);
                let atoms_m = displace_atom_cartesian(&cell, &atoms, atom_idx, axis, -delta);
                let run_p =
                    solve_fd_electronic(&cell, &atoms_p, &species, &opts, kpts.clone(), thresh);
                let run_m =
                    solve_fd_electronic(&cell, &atoms_m, &species, &opts, kpts.clone(), thresh);
                let f_fd = -(run_p.thermodynamics.free_energy_ha
                    - run_m.thermodynamics.free_energy_ha)
                    / (2.0 * delta);
                *fd_axis += f_fd;
                let err_full = (full.values[atom_idx][axis] - f_fd).abs();
                let err_no_pulay = (no_hub_pulay.values[atom_idx][axis] - f_fd).abs();
                max_fd_err_full = max_fd_err_full.max(err_full);
                max_fd_err_no_pulay = max_fd_err_no_pulay.max(err_no_pulay);
            }
        }
        let max_hub_pulay = full
            .pulay_hubbard
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let net_norm =
            (full.net_force[0].powi(2) + full.net_force[1].powi(2) + full.net_force[2].powi(2))
                .sqrt();
        let net_vs_fd = (0..3)
            .map(|a| (full.net_force[a] - fd_net[a]).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "staged active-U forces ({projector:?}): max_fd_err={max_fd_err_full:.3e}, max_fd_err_without_V_U_pulay={max_fd_err_no_pulay:.3e}, max|pulay_hubbard|={max_hub_pulay:.3e}, ||chi^dag r_tot||={:.3e}, ||chi^dag r_ks||={:.3e}, net={net_norm:.3e}, |net-fd_net|={net_vs_fd:.3e}",
            full.gauge.total_residual.max_chi_dag_r_norm,
            full.gauge.ks_only_residual.max_chi_dag_r_norm,
        );

        assert!(
            max_fd_err_full < 1e-6,
            "({projector:?}) staged active-U analytic force FD mismatch {max_fd_err_full:.3e} >= 1e-6 Ha/Bohr"
        );
        assert!(
            max_hub_pulay > 1e-5 && max_fd_err_no_pulay > 100.0 * max_fd_err_full.max(1e-8),
            "({projector:?}) removing Hubbard Pulay V_U|psi> must visibly break FD agreement: max|pulay_hubbard|={max_hub_pulay:.3e}, err_no_pulay={max_fd_err_no_pulay:.3e}, err_full={max_fd_err_full:.3e}"
        );
        assert!(
            net_vs_fd < 2e-6,
            "({projector:?}) analytic net force differs from rigid-translation FD net force by {net_vs_fd:.3e}"
        );
    }

    // 4. Multi-k (2 k-points) + two-step O(h^2) central FD check for OrthoAtomic
    //    (using PswfcRadialDeriv so multi-k uses direct quadrature rather than #203 radial cache,
    //     verifying multi-k n_out accumulation and non-commuting k-resolved N_k^s vs V^s).
    let kpts_2k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.4,
        },
        KPoint {
            fractional: [0.25, 0.125, 0.0],
            weight: 0.6,
        },
    ];
    let hub_2k = hubbard_model(0.22, 0.02, ProjectorKind::OrthoAtomic);
    let mut mb_2k = mb;
    mb_2k.enrichment = AoEnrichmentMode::PswfcRadialDeriv;
    let opts_2k = build_options(2.5, mb_2k, Some(hub_2k), thresh);
    let run_2k = solve_fd_electronic(&cell, &atoms, &species, &opts_2k, kpts_2k.clone(), thresh);
    let f_2k = staged_hubbard_forces_for_qualification(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_2k,
        electronic: ElectronicState::Reference(&run_2k),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();
    assert_eq!(f_2k.gauge.per_k.len(), 2);
    assert!(
        f_2k.gauge.total_residual.max_chi_dag_r_norm < 1e-7
            && f_2k.gauge.total_residual.max_skew_gauge_leakage < 1e-7,
        "2-k gauge residual failed: {:?}",
        f_2k.gauge.total_residual
    );
    let mut errs_h = [0.0_f64; 2];
    for (idx, h) in [2e-3_f64, 1e-3_f64].into_iter().enumerate() {
        let atoms_p = displace_atom_cartesian(&cell, &atoms, 1, 0, h);
        let atoms_m = displace_atom_cartesian(&cell, &atoms, 1, 0, -h);
        let run_p =
            solve_fd_electronic(&cell, &atoms_p, &species, &opts_2k, kpts_2k.clone(), thresh);
        let run_m =
            solve_fd_electronic(&cell, &atoms_m, &species, &opts_2k, kpts_2k.clone(), thresh);
        let f_fd = -(run_p.thermodynamics.free_energy_ha - run_m.thermodynamics.free_energy_ha)
            / (2.0 * h);
        errs_h[idx] = (f_2k.values[1][0] - f_fd).abs();
    }
    let ratio = errs_h[0] / errs_h[1].max(1e-16);
    eprintln!(
        "2-k OrthoAtomic ligand x-force two-step FD: err(2e-3)={:.3e}, err(1e-3)={:.3e}, ratio={ratio:.2}",
        errs_h[0], errs_h[1]
    );
    assert!(
        errs_h[1] < 1e-6 && ratio > 3.5 && ratio < 4.5,
        "2-k two-step FD convergence failed: err(2e-3)={:.3e}, err(1e-3)={:.3e}, ratio={ratio:.3}",
        errs_h[0],
        errs_h[1]
    );
}

#[test]
fn staged_active_u_forces_exact_daleckii_krein_and_mpi_parity() {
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
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let thresh = 1e-11;
    let delta = 1e-3;

    // 1. Truncated complement with ExactDaleckiiKrein (verify truncation triggers and FD passes).
    let mut mb_dk = MixedBasisConfig::new(5.0);
    mb_dk.enrichment = AoEnrichmentMode::Pswfc;
    mb_dk.overlap_threshold = 0.05;
    mb_dk.truncation_force_policy = TruncationForcePolicy::ExactDaleckiiKrein;
    mb_dk.dense_solver_max_dim = 768;

    let hub = hubbard_model(0.20, 0.0, ProjectorKind::OrthoAtomic);
    let opts_dk = build_options(2.5, mb_dk.clone(), Some(hub.clone()), thresh);
    let run_dk = solve_fd_electronic(&cell, &atoms, &species, &opts_dk, kpts.clone(), thresh);
    let mb_report = &run_dk.mixed_basis.as_ref().unwrap().report;
    assert!(
        mb_report.dropped_modes_per_k.iter().any(|&d| d > 0),
        "expected truncated complement modes at overlap_threshold=0.05, got {:?}",
        mb_report.dropped_modes_per_k
    );
    let f_dk = staged_hubbard_forces_for_qualification(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_dk,
        electronic: ElectronicState::Reference(&run_dk),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();
    let atoms_p = displace_atom_cartesian(&cell, &atoms, 0, 0, delta);
    let atoms_m = displace_atom_cartesian(&cell, &atoms, 0, 0, -delta);
    let run_p = solve_fd_electronic(&cell, &atoms_p, &species, &opts_dk, kpts.clone(), thresh);
    let run_m = solve_fd_electronic(&cell, &atoms_m, &species, &opts_dk, kpts.clone(), thresh);
    let f_fd = -(run_p.thermodynamics.free_energy_ha - run_m.thermodynamics.free_energy_ha)
        / (2.0 * delta);
    let dk_err = (f_dk.values[0][0] - f_fd).abs();
    assert!(
        dk_err < 2e-6,
        "ExactDaleckiiKrein active-U force FD error {dk_err:.3e} >= 2e-6 Ha/Bohr (ana={:.10}, fd={:.10})",
        f_dk.values[0][0],
        f_fd
    );

    // 2. 2-rank simulated MPI parity matching serial to < 1e-11 Ha/Bohr.
    let mut mb_mpi = MixedBasisConfig::new(5.0);
    mb_mpi.enrichment = AoEnrichmentMode::Pswfc;
    mb_mpi.dense_solver_max_dim = 0;
    let opts_mpi = build_options(2.5, mb_mpi, Some(hub), thresh);
    let run_serial = solve_fd_electronic(&cell, &atoms, &species, &opts_mpi, kpts.clone(), thresh);
    let f_serial = staged_hubbard_forces_for_qualification(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_mpi,
        electronic: ElectronicState::Reference(&run_serial),
        density_floor: None,
        symmetry: &[],
    })
    .unwrap();

    let mpi_forces = dft_mpi::simulate(2, |comm| {
        dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
        let f = staged_hubbard_forces_for_qualification(&ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_mpi,
            electronic: ElectronicState::Reference(&run_serial),
            density_floor: None,
            symmetry: &[],
        })
        .unwrap();
        dft_engine::parallel::set_communicator(None);
        f
    });

    for (rank, f_mpi) in mpi_forces.iter().enumerate() {
        let max_diff = f_serial
            .values
            .iter()
            .flatten()
            .zip(f_mpi.values.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_pulay_diff = f_serial
            .pulay_hubbard
            .iter()
            .flatten()
            .zip(f_mpi.pulay_hubbard.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_proj_diff = f_serial
            .hubbard_projector
            .iter()
            .flatten()
            .zip(f_mpi.hubbard_projector.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let gauge_diff = (f_serial.gauge.total_residual.max_chi_dag_r_norm
            - f_mpi.gauge.total_residual.max_chi_dag_r_norm)
            .abs();
        assert!(
            max_diff < 1e-11
                && max_pulay_diff < 1e-11
                && max_proj_diff < 1e-11
                && gauge_diff < 1e-11,
            "rank {rank} MPI parity mismatch: total={max_diff:.3e}, pulay_hub={max_pulay_diff:.3e}, proj={max_proj_diff:.3e}, gauge={gauge_diff:.3e}"
        );
    }
}

#[test]
fn single_pass_pulay_extra_residual_matches_staged_pulay_and_gauge() {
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
    let k = [0.25, 0.125, 0.0];
    let kpts = vec![KPoint {
        fractional: k,
        weight: 1.0,
    }];
    let thresh = 1e-11;

    for (overlap_threshold, policy) in [
        (1e-10, TruncationForcePolicy::FailClosed),
        (0.05, TruncationForcePolicy::ExactDaleckiiKrein),
    ] {
        let mut mb = MixedBasisConfig::new(5.0);
        mb.enrichment = AoEnrichmentMode::Pswfc;
        mb.overlap_threshold = overlap_threshold;
        mb.truncation_force_policy = policy;
        mb.dense_solver_max_dim = 768;

        let hub = hubbard_model(0.22, 0.02, ProjectorKind::OrthoAtomic);
        let opts = build_options(2.5, mb.clone(), Some(hub.clone()), thresh);
        let run = solve_fd_electronic(&cell, &atoms, &species, &opts, kpts.clone(), thresh);
        let staged = staged_hubbard_forces_for_qualification(&ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        })
        .unwrap();

        // Build serial H_aug + exact eta_U^comp = (V_U psi)^comp on the augmentation sphere.
        let volume = cell.volume_bohr3();
        let dims: [usize; 3] = run.density[0].shape().try_into().unwrap();
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(2.5), k).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(5.0), k).unwrap();
        let density_basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(20.0), [0.0; 3]).unwrap();
        let dg = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims)).unwrap();
        let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims)).unwrap();
        let space =
            MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &mb).unwrap();

        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| {
                cell.fractional_to_cartesian_bohr(a.fractional_position.map(|x| x.rem_euclid(1.0)))
            })
            .collect();
        let phys_species = vec![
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
        let xc_grid = dft_physics::spin::unpolarized_pw(&run.density[0], volume).unwrap();
        let mut v_eff = Array3::zeros(dims);
        for (((dst, &vi), &vh), &vx) in v_eff
            .iter_mut()
            .zip(&ionic_c)
            .zip(&h_grid.potential)
            .zip(&xc_grid.potential)
        {
            *dst = vi.re + vh.re + vx;
        }
        let nl = NonlocalOperator::new(&basis_aug, volume, &phys_species).unwrap();
        let ham_aug = Hamiltonian::new_with_grid(&basis_aug, grid_aug, v_eff, nl).unwrap();

        let u_k = &run
            .mixed_basis
            .as_ref()
            .unwrap()
            .orbitals_mixed
            .unpolarized()
            .unwrap()[0];
        let psi_k = space.lift_block(u_k).unwrap();
        let evals = &run.blocks[0][0].eigenvalues_ha;
        let occs = &run.blocks[0][0].occupations;

        // Build exact Hubbard projectors & eta_U^comp.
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
                if atom.species == "M" && c == 1 {
                    hub_cols.extend(col..col + 2 * w.l + 1);
                    sites.push(HubbardSite {
                        atom: a,
                        l: w.l,
                        u_eff_ha: 0.20,
                    });
                }
                col += 2 * w.l + 1;
            }
        }
        let phi_ao = hubbard_projectors::atomic_orbital_columns(
            &basis_aug,
            volume,
            &channels,
            opts.radial_even_rule,
        )
        .unwrap();
        let phi_hub =
            hubbard_projectors::hubbard_columns(&phi_ao, &hub_cols, ProjectorKind::OrthoAtomic, 0)
                .unwrap()
                .columns;
        let c_hub = gemm(&phi_hub, MatrixOp::Adjoint, &psi_k, MatrixOp::Identity).unwrap();
        let mut v_hub = HubbardOccupations::for_sites(1, &sites).unwrap();
        phys_hubbard::potential(&run.hubbard.as_ref().unwrap().n_out, &sites, &mut v_hub).unwrap();
        let nb = u_k.cols();
        let d = sites[0].dim();
        let v_blk = v_hub.block(0, 0);
        let mut q_hub = ComplexMatrix::zeros(d, nb).unwrap();
        for b in 0..nb {
            for m in 0..d {
                let mut sum = Complex64::default();
                for mp in 0..d {
                    sum += v_blk[m * d + mp] * c_hub[(mp, b)];
                }
                q_hub[(m, b)] = sum;
            }
        }
        let eta_aug = gemm(&phi_hub, MatrixOp::Identity, &q_hub, MatrixOp::Identity).unwrap();
        let n_comp = space.comp_to_aug().len();
        let mut eta_comp = ComplexMatrix::zeros(n_comp, nb).unwrap();
        for b in 0..nb {
            let src = eta_aug.column(b);
            let dst = eta_comp.column_mut(b);
            for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                dst[ic] = src[iaug];
            }
        }

        let (single_pass_pulay, single_pass_gauge) = pulay_forces_at_k_with_extra_residual(
            &space,
            &ham_aug,
            u_k,
            evals,
            occs,
            1.0,
            policy,
            Some(&eta_comp),
        )
        .unwrap();
        let (ks_only_pulay, ks_only_gauge) = pulay_forces_at_k_with_extra_residual(
            &space, &ham_aug, u_k, evals, occs, 1.0, policy, None,
        )
        .unwrap();

        let pulay_diff = staged
            .pulay
            .iter()
            .flatten()
            .zip(single_pass_pulay.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let ks_diff = staged
            .pulay_ks
            .iter()
            .flatten()
            .zip(ks_only_pulay.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let gauge_tot_diff = (staged.gauge.total_residual.max_chi_dag_r_norm
            - single_pass_gauge.max_chi_dag_r_norm)
            .abs();
        let gauge_ks_diff = (staged.gauge.ks_only_residual.max_skew_gauge_leakage
            - ks_only_gauge.max_skew_gauge_leakage)
            .abs();
        assert!(
            pulay_diff < 1e-13
                && ks_diff < 1e-13
                && gauge_tot_diff < 1e-13
                && gauge_ks_diff < 1e-13,
            "({policy:?}) single-pass vs staged Pulay/gauge mismatch: pulay={pulay_diff:.3e}, ks={ks_diff:.3e}, g_tot={gauge_tot_diff:.3e}, g_ks={gauge_ks_diff:.3e}"
        );
        assert!(
            single_pass_gauge.max_chi_dag_r_norm < 1e-7
                && single_pass_gauge.max_skew_gauge_leakage < 1e-7
                && ks_only_gauge.max_skew_gauge_leakage > 1e-4,
            "({policy:?}) gauge check failed: tot={single_pass_gauge:?}, ks={ks_only_gauge:?}"
        );
    }
}
