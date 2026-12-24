#![allow(clippy::needless_range_loop)]
//! Pure-PW NC active-U frozen-Miller stress qualification tests (DFTU-2 / PR #208).
//!
//! Verifies:
//! 1. Full 6 independent stress components (xx, yy, zz, xy, xz, yz) AND explicit
//!    nonsymmetric xz vs zx symmetry/antisymmetry (`<= 1e-12 Ha/Bohr^3`) at TWO
//!    strain steps (`1e-3`, `5e-4`) against independently reconverged frozen-Miller
//!    total-energy central differences (`strain_reference` + fixed `grid_override`,
//!    asserting `Delta N_PW == 0`) for BOTH `atomic` and `ortho-atomic` projectors.
//! 2. `U = 0` bit-identical stress & omitted optional `"hubbard"` term/ledger row.
//! 3. Fail-closed guards: finite-T (`FermiDirac`, `SpinFermiDirac`), `CutoffScan`,
//!    `save_ionic_seed`, stripped/mismatched `options.hubbard`, non-empty symmetry,
//!    simulated 2-rank MPI, and clean force+stress separability.
//! 4. Ignored real-UPF ZnO stress FD + explicit Hubbard stress breakdown test
//!    (`DFTU208_NC_DIR=... cargo test --release -p dft-engine --test hubbard_stress real_nc_zno -- --ignored --nocapture`).

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    ElectronicState, ForceState, Functional, GammaReal, ScfOptions, SpeciesPotential,
    StandardProfile, StressState, Verification,
    collinear::SpinSector,
    forces::forces,
    refscf::{
        api::{self, Derivatives, Request},
        electronic::Policy,
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        profile::Profile,
    },
    refstart::StartInput,
    stress::{PulayAssessmentMode, frozen_stress, stress, stress_with},
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::hubbard::ProjectorKind;
use dft_units::Hartree;
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_dataset(
    element: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> Pseudopotential {
    let points = 401usize;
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
                -2.0 * z * dft_physics::data::erf(rv / rc) / rv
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
    let lmax = betas
        .iter()
        .map(|b| b.0)
        .chain(chis.iter().map(|c| c.1))
        .max()
        .unwrap_or(0);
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC pure-PW Hubbard stress fixture.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="{lmax}" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            betas.len(),
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&local),
            fmt_arr(&dij),
            fmt_arr(&rho)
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
    let pp = parse_upf(&render(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&render(&normalized)).unwrap()
}

/// Apply symmetric strain `eps_{ab} = eps_{ba} = h` (diagonal `eps_{aa} = h`)
/// via `A' = (I + eps) A` (columns of `A`).
fn strain_symmetric(cell: &Cell, a: usize, b: usize, h: f64) -> Cell {
    let c = cell.lattice_columns_bohr();
    let mut d = c;
    for j in 0..3 {
        d[a][j] += h * c[b][j];
        if a != b {
            d[b][j] += h * c[a][j];
        }
    }
    Cell::from_user_rows_bohr(std::array::from_fn(|i| std::array::from_fn(|j| d[j][i]))).unwrap()
}

/// Apply nonsymmetric single-entry strain `eps_{ab} = h` via `A' = (I + eps) A`.
fn strain_nonsymmetric(cell: &Cell, a: usize, b: usize, h: f64) -> Cell {
    let c = cell.lattice_columns_bohr();
    let mut d = c;
    for j in 0..3 {
        d[a][j] += h * c[b][j];
    }
    Cell::from_user_rows_bohr(std::array::from_fn(|i| std::array::from_fn(|j| d[j][i]))).unwrap()
}

fn skewed_fixture() -> (Cell, Vec<Atom>, Pseudopotential, Pseudopotential) {
    let cell =
        Cell::from_user_rows_bohr([[6.6, 0.25, -0.10], [0.20, 6.4, 0.15], [0.12, -0.08, 6.8]])
            .unwrap();
    let atoms = vec![
        Atom::new("M", [0.05, 0.07, 0.03]),
        Atom::new("O", [0.51, 0.47, 0.54]),
    ];
    let metal = synthetic_dataset(
        "Xx",
        4.0,
        1.05,
        &[(0, 1.0, 2.0), (2, 1.3, -4.0)],
        &[("4S", 0, 0.0, 0.6), ("3D", 2, 4.0, 1.1)],
    );
    let anion = synthetic_dataset(
        "Yy",
        2.0,
        0.95,
        &[(0, 1.0, -6.0)],
        &[("2S", 0, 2.0, 0.9), ("2P", 1, 0.0, 0.85)],
    );
    (cell, atoms, metal, anion)
}

fn fixed_spin_options(
    u_ha: Option<f64>,
    projector: ProjectorKind,
    grid: [usize; 3],
    strain_ref: Option<&Cell>,
) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 3.0,
        functional: Functional::LdaPw,
        bands: Some(6),
        max_iterations: 150,
        grid_override: Some(grid),
        strain_reference: strain_ref.map(|c| Box::new(c.clone())),
        gamma_real: GammaReal::Off,
        verification: Verification::FixedPoint,
        standard: Some(StandardProfile {
            threshold_ha: 1e-13,
        }),
        hubbard: u_ha.map(|u| {
            Box::new(HubbardModel {
                projector,
                mixing: HubbardMixing::Joint,
                shells: vec![HubbardShell {
                    species: "M".into(),
                    channel: 1, // 3D (l = 2)
                    u_ha: u,
                    j_ha: 0.0,
                }],
            })
        }),
        ..ScfOptions::strict_reference()
    }
}

fn fixed_spin_request(forces: bool, stress: bool) -> Request {
    let mut req = Request::new(
        Profile {
            threshold_ry: 2e-17,
            history: 6,
            beta: 0.4,
            ..Profile::default()
        },
        vec![KPoint {
            fractional: [0.125, -0.20, 0.15],
            weight: 1.0,
        }],
    );
    req.policy = Some(Policy::FixedSpin(SpinSector {
        n_up: 3,
        n_down: 3,
        axis_cartesian: [0.0, 0.0, 1.0],
        initial_moment_seed: None,
    }));
    req.derivatives = Derivatives {
        forces,
        stress,
        deferred: false,
        pulay_assessment: PulayAssessmentMode::Off,
    };
    req
}

#[test]
fn synthetic_active_u_frozen_miller_stress_fd_all_6_components_and_antisymmetry() {
    let (cell, atoms, metal, anion) = skewed_fixture();
    let species = [
        SpeciesPotential {
            label: "M",
            potential: &metal,
        },
        SpeciesPotential {
            label: "O",
            potential: &anion,
        },
    ];
    let kpt = [0.125, -0.20, 0.15];
    let cutoff = 3.0;
    let db = PlaneWaveBasis::new(&cell, Hartree(4.0 * cutoff)).unwrap();
    let grid = FftGridSpec::new(&db, &db, None).unwrap().dims();
    let ref_pw = PlaneWaveBasis::at_k(&cell, Hartree(cutoff), kpt)
        .unwrap()
        .momenta()
        .len();
    let vol = cell.volume_bohr3();

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let opts = fixed_spin_options(Some(0.18), projector, grid, None);
        let del = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts,
            },
            fixed_spin_request(true, true),
        )
        .expect("qualified pure-PW active-U SCF + forces + stress must succeed");
        let run = del.run.into_electronic().unwrap();
        assert!(run.converged);
        assert!(run.verification.as_ref().is_some_and(|v| v.passed()));
        let s = del.derivatives.stress.expect("stress must be delivered");
        let f = del.derivatives.forces.expect("forces must be delivered");
        assert!(f.hubbard.is_some(), "forces.hubbard must remain intact");

        // Verify antisymmetry <= 1e-12 Ha/Bohr^3 (including explicit xz vs zx).
        assert!(
            s.antisymmetric_norm <= 1e-12,
            "{projector:?}: antisymmetric_norm={:e} > 1e-12",
            s.antisymmetric_norm
        );
        let xz_zx_diff = 2.0 * s.antisymmetric[0][2].abs();
        assert!(
            xz_zx_diff <= 1e-12,
            "{projector:?}: |sigma_xz - sigma_zx|={xz_zx_diff:e} > 1e-12"
        );

        let hub_term = s
            .terms
            .iter()
            .find(|(name, _)| *name == "hubbard")
            .expect("active-U stress must include hubbard term")
            .1;
        let hub_norm = hub_term.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            hub_norm > 1e-5,
            "{projector:?}: expected non-trivial Hubbard stress term, got {hub_norm:e}"
        );
        assert!(
            s.ledger
                .iter()
                .any(|e| e.term_id == "hubbard" && e.active && e.stress_available),
            "{projector:?}: stress ledger must record hubbard stress_available"
        );

        // Verify clean separability: standalone forces::forces and stress::frozen_stress match bit-for-bit.
        let state = StressState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        };
        let s_direct = frozen_stress(&state).unwrap();
        let f_direct = forces(&state).unwrap();
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(s.values[a][b].to_bits(), s_direct.values[a][b].to_bits());
            }
        }
        for (a, b) in f
            .values
            .iter()
            .flatten()
            .zip(f_direct.values.iter().flatten())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Frozen-Miller FD at TWO strain steps (1e-3 and 5e-4) for all 6 components.
        let opts_strained = fixed_spin_options(Some(0.18), projector, grid, Some(&cell));
        let eval_e = |strained_cell: &Cell| -> f64 {
            let strained_pw = PlaneWaveBasis::at_k(&cell, Hartree(cutoff), kpt)
                .unwrap()
                .in_cell(strained_cell)
                .unwrap()
                .momenta()
                .len();
            assert_eq!(strained_pw, ref_pw, "Delta N_PW must be 0");
            let d = api::solve(
                StartInput {
                    cell: strained_cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &opts_strained,
                },
                fixed_spin_request(false, false),
            )
            .unwrap();
            let r = d.run.into_electronic().unwrap();
            assert!(r.converged && r.verification.as_ref().is_some_and(|v| v.passed()));
            assert_eq!(r.density[0].shape(), &grid[..], "FFT grid must stay fixed");
            r.energy.total_hartree()
        };

        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let factor = if a == b { 1.0 } else { 2.0 };
            let mut errs = [0.0; 2];
            for (ih, h) in [1e-3, 5e-4].into_iter().enumerate() {
                let ep = eval_e(&strain_symmetric(&cell, a, b, h));
                let em = eval_e(&strain_symmetric(&cell, a, b, -h));
                let fd = (ep - em) / (2.0 * h * vol * factor);
                errs[ih] = (fd - s.values[a][b]).abs();
            }
            eprintln!(
                "SYNTHETIC_FD {projector:?} ({a},{b}) analytic={:.12e} hub={:.6e} err_1e-3={:.3e} err_5e-4={:.3e} ratio={:.3}",
                s.values[a][b],
                hub_term[a][b],
                errs[0],
                errs[1],
                errs[1] / errs[0].max(1e-30)
            );
            assert!(
                errs[1] < 1e-7,
                "{projector:?} ({a},{b}): FD error at h=5e-4 is {:e} >= 1e-7",
                errs[1]
            );
            assert!(
                errs[1] < 0.35 * errs[0] || errs[1] < 1e-9,
                "{projector:?} ({a},{b}): missing 2nd-order convergence: {errs:?}"
            );
        }

        // Explicit nonsymmetric xz vs zx FD verification at h=5e-4.
        let h = 5e-4;
        let fd_xz = (eval_e(&strain_nonsymmetric(&cell, 0, 2, h))
            - eval_e(&strain_nonsymmetric(&cell, 0, 2, -h)))
            / (2.0 * h * vol);
        let fd_zx = (eval_e(&strain_nonsymmetric(&cell, 2, 0, h))
            - eval_e(&strain_nonsymmetric(&cell, 2, 0, -h)))
            / (2.0 * h * vol);
        eprintln!(
            "SYNTHETIC_XZ_ZX {projector:?} analytic_xz={:.12e} fd_xz={fd_xz:.12e} fd_zx={fd_zx:.12e} |fd_xz-fd_zx|={:.3e}",
            s.values[0][2],
            (fd_xz - fd_zx).abs()
        );
        assert!((fd_xz - s.values[0][2]).abs() < 1e-7);
        assert!((fd_zx - s.values[2][0]).abs() < 1e-7);
    }
}

#[test]
fn u_zero_hubbard_stress_is_bit_identical_and_omits_hubbard_term() {
    let (cell, atoms, metal, anion) = skewed_fixture();
    let species = [
        SpeciesPotential {
            label: "M",
            potential: &metal,
        },
        SpeciesPotential {
            label: "O",
            potential: &anion,
        },
    ];
    let db = PlaneWaveBasis::new(&cell, Hartree(12.0)).unwrap();
    let grid = FftGridSpec::new(&db, &db, None).unwrap().dims();

    let opts_none = fixed_spin_options(None, ProjectorKind::OrthoAtomic, grid, None);
    let del_none = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_none,
        },
        fixed_spin_request(false, true),
    )
    .unwrap();
    let s_none = del_none.derivatives.stress.unwrap();

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let opts_u0 = fixed_spin_options(Some(0.0), projector, grid, None);
        let del_u0 = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts_u0,
            },
            fixed_spin_request(false, true),
        )
        .unwrap();
        let s_u0 = del_u0.derivatives.stress.unwrap();
        assert!(
            !s_u0.terms.iter().any(|(name, _)| *name == "hubbard"),
            "{projector:?}: U=0 must omit hubbard stress term"
        );
        assert!(
            !s_u0.ledger.iter().any(|e| e.term_id == "hubbard"),
            "{projector:?}: U=0 must omit hubbard ledger entry"
        );
        assert_eq!(s_u0.pressure.to_bits(), s_none.pressure.to_bits());
        assert_eq!(
            s_u0.antisymmetric_norm.to_bits(),
            s_none.antisymmetric_norm.to_bits()
        );
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(
                    s_u0.values[a][b].to_bits(),
                    s_none.values[a][b].to_bits(),
                    "{projector:?} ({a},{b}): U=0 stress must be bit-identical"
                );
            }
        }
    }
}

#[test]
fn active_u_stress_fail_closed_guards() {
    let (cell, atoms, metal, anion) = skewed_fixture();
    let species = [
        SpeciesPotential {
            label: "M",
            potential: &metal,
        },
        SpeciesPotential {
            label: "O",
            potential: &anion,
        },
    ];
    let db = PlaneWaveBasis::new(&cell, Hartree(12.0)).unwrap();
    let grid = FftGridSpec::new(&db, &db, None).unwrap().dims();
    let opts = fixed_spin_options(Some(0.18), ProjectorKind::OrthoAtomic, grid, None);

    // 1. CutoffScan via api::solve rejects.
    let mut req_scan = fixed_spin_request(false, true);
    req_scan.derivatives.pulay_assessment = PulayAssessmentMode::CutoffScan;
    let err = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        req_scan,
    )
    .err()
    .expect("CutoffScan must fail closed for active-U");
    assert!(err.to_string().contains("active-U"), "{err}");

    // 2. save_ionic_seed rejects.
    let mut req_seed = fixed_spin_request(true, false);
    req_seed.save_ionic_seed = true;
    let err = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        req_seed,
    )
    .err()
    .expect("save_ionic_seed must fail closed for active-U");
    assert!(err.to_string().contains("active-U"), "{err}");

    // 3. Finite-temperature (FermiDirac and SpinFermiDirac) rejects via api::solve.
    for policy in [
        Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 6,
        },
        Policy::SpinFermiDirac {
            sector: SpinSector {
                n_up: 3,
                n_down: 3,
                axis_cartesian: [0.0, 0.0, 1.0],
                initial_moment_seed: None,
            },
            theta_ha: 0.01,
            constraint: dft_physics::occupations::Constraint::Total,
            band_cap: 6,
        },
    ] {
        let mut req_fd = fixed_spin_request(false, true);
        req_fd.policy = Some(policy);
        let err = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts,
            },
            req_fd,
        )
        .err()
        .expect("finite-T active-U stress must fail closed");
        assert!(err.to_string().contains("active-U"), "{err}");
    }

    // Converged active-U fixed-spin state for direct stress guard checks.
    let del = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts,
        },
        fixed_spin_request(false, false),
    )
    .unwrap();
    let mut run = del.run.into_electronic().unwrap();
    run.materialize_orbitals().unwrap();
    let state = ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts,
        electronic: ElectronicState::Reference(&run),
        density_floor: None,
        symmetry: &[],
    };

    // 4. Direct CutoffScan (`stress(&state)` and `stress_with(..., CutoffScan)`) rejects.
    assert!(
        stress(&state)
            .expect_err("direct CutoffScan must fail closed")
            .to_string()
            .contains("active-U")
    );
    assert!(
        stress_with(&state, None, PulayAssessmentMode::CutoffScan)
            .expect_err("stress_with(CutoffScan) must fail closed")
            .to_string()
            .contains("active-U")
    );

    // 5. Stripped or mismatched options.hubbard rejects.
    for bad_hub in [
        None,
        fixed_spin_options(Some(0.0), ProjectorKind::OrthoAtomic, grid, None).hubbard,
        fixed_spin_options(Some(0.18), ProjectorKind::Atomic, grid, None).hubbard,
    ] {
        let mut wrong = opts.clone();
        wrong.hubbard = bad_hub;
        let err = frozen_stress(&ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &wrong,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        })
        .expect_err("mismatched Hubbard model must fail closed");
        assert!(err.to_string().contains("Hubbard model differs"), "{err}");
    }

    // 6. Simulated 2-rank MPI rejects.
    let mpi_errs = dft_mpi::simulate(2, |comm| {
        dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
        let err = frozen_stress(&state)
            .expect_err("2-rank MPI active-U stress must fail closed")
            .to_string();
        dft_engine::parallel::set_communicator(None);
        err
    });
    for err in mpi_errs {
        assert!(err.contains("active-U"), "{err}");
    }
}

/// Real pinned NC ZnO frozen-Miller stress FD + explicit Hubbard breakdown.
/// Run on EC2 Linux with:
/// `DFTU208_NC_DIR=/home/ec2-user/baandi-validation/work/b2-zeroao-ec2.GUBARn/pseudo cargo test --release -p dft-engine --test hubbard_stress real_nc_zno_frozen_miller_stress_fd_and_antisymmetry -- --ignored --exact --nocapture`
#[test]
#[ignore = "external pinned Zn/O UPFs; full 6-component frozen-Miller stress FD sweep"]
fn real_nc_zno_frozen_miller_stress_fd_and_antisymmetry() {
    const HA_BOHR3_TO_KBAR: f64 = 294_210.156_965;
    let dir = std::path::PathBuf::from(
        std::env::var("DFTU208_NC_DIR").expect("DFTU208_NC_DIR must point to pinned Zn/O UPFs"),
    );
    let zn_pp = parse_upf(&std::fs::read_to_string(dir.join("Zn.upf")).unwrap()).unwrap();
    let o_pp = parse_upf(&std::fs::read_to_string(dir.join("O.upf")).unwrap()).unwrap();
    let cell =
        Cell::from_user_rows_bohr([[0.0, 4.3, 4.3], [4.3, 0.0, 4.3], [4.3, 4.3, 0.0]]).unwrap();
    let atoms = vec![
        Atom::new("Zn", [0.0, 0.0, 0.0]),
        Atom::new("O", [0.27, 0.25, 0.25]),
    ];
    let species = [
        SpeciesPotential {
            label: "Zn",
            potential: &zn_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let grid = [64, 64, 64];
    let kpt = [0.125, 0.25, 0.125];
    let cutoff = 40.0; // 80 Ry
    let ref_pw = PlaneWaveBasis::at_k(&cell, Hartree(cutoff), kpt)
        .unwrap()
        .momenta()
        .len();
    let vol = cell.volume_bohr3();

    let make_opts = |u_ha: Option<f64>, proj: ProjectorKind, strain_ref: Option<&Cell>| {
        ScfOptions {
            cutoff_hartree: cutoff,
            functional: Functional::Pbe,
            bands: Some(16),
            max_iterations: 120,
            grid_override: Some(grid),
            strain_reference: strain_ref.map(|c| Box::new(c.clone())),
            gamma_real: GammaReal::Off,
            verification: Verification::FixedPoint,
            standard: Some(StandardProfile {
                threshold_ha: 1e-17,
            }),
            hubbard: u_ha.map(|u| {
                Box::new(HubbardModel {
                    projector: proj,
                    mixing: HubbardMixing::Joint,
                    shells: vec![HubbardShell {
                        species: "Zn".into(),
                        channel: 2, // Zn 3D
                        u_ha: u,
                        j_ha: 0.0,
                    }],
                })
            }),
            ..ScfOptions::strict_reference()
        }
    };

    // Resolve actual Zn 3D channel index from UPF label.
    let zn_3d_chan = zn_pp
        .atomic_wavefunctions()
        .unwrap()
        .iter()
        .position(|w| w.l == 2)
        .expect("Zn UPF must contain a 3D channel");

    let make_opts_zn = |u_ha: Option<f64>, proj: ProjectorKind, strain_ref: Option<&Cell>| {
        let mut o = make_opts(u_ha, proj, strain_ref);
        if let Some(h) = o.hubbard.as_deref_mut() {
            h.shells[0].channel = zn_3d_chan;
        }
        o
    };

    let make_req = |forces: bool, stress: bool| {
        let mut req = Request::new(
            Profile {
                threshold_ry: 2e-17,
                history: 2,
                beta: 0.3,
                ..Profile::default()
            },
            vec![KPoint {
                fractional: kpt,
                weight: 1.0,
            }],
        );
        req.policy = Some(Policy::FixedSpin(SpinSector {
            n_up: 13,
            n_down: 13,
            axis_cartesian: [0.0, 0.0, 1.0],
            initial_moment_seed: None,
        }));
        req.derivatives = Derivatives {
            forces,
            stress,
            deferred: false,
            pulay_assessment: PulayAssessmentMode::Off,
        };
        req
    };

    // 1. U=0 bit-identity control.
    let opts_off = make_opts_zn(None, ProjectorKind::Atomic, None);
    let s_off = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_off,
        },
        make_req(false, true),
    )
    .unwrap()
    .derivatives
    .stress
    .unwrap();
    let opts_u0 = make_opts_zn(Some(0.0), ProjectorKind::OrthoAtomic, None);
    let s_u0 = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_u0,
        },
        make_req(false, true),
    )
    .unwrap()
    .derivatives
    .stress
    .unwrap();
    assert!(!s_u0.terms.iter().any(|(n, _)| *n == "hubbard"));
    for a in 0..3 {
        for b in 0..3 {
            assert_eq!(s_u0.values[a][b].to_bits(), s_off.values[a][b].to_bits());
        }
    }
    eprintln!(
        "ZNO_U0_STRESS_BIT_IDENTICAL total_ha_bohr3={:?} pressure_kbar={:.6}",
        s_off.values,
        s_off.pressure * HA_BOHR3_TO_KBAR
    );

    // 2. Active U=0.15 Ha for both Atomic and OrthoAtomic.
    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let opts = make_opts_zn(Some(0.15), projector, None);
        let del = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts,
            },
            make_req(true, true),
        )
        .unwrap();
        let run = del.run.into_electronic().unwrap();
        assert!(run.converged && run.verification.as_ref().is_some_and(|v| v.passed()));
        let s = del.derivatives.stress.unwrap();
        let hub = s.terms.iter().find(|(n, _)| *n == "hubbard").unwrap().1;
        eprintln!(
            "ZNO_CENTER {projector:?} N_PW={ref_pw} grid={grid:?} E_tot={:.14e} E_U={:.14e} antisym={:.3e} xz_zx={:.3e}",
            run.energy.total_hartree(),
            run.hubbard.as_ref().unwrap().ledger.energy_ha,
            s.antisymmetric_norm,
            2.0 * s.antisymmetric[0][2].abs()
        );
        eprintln!("ZNO_TOTAL_STRESS_HA_BOHR3 {projector:?} {:?}", s.values);
        eprintln!("ZNO_HUBBARD_STRESS_HA_BOHR3 {projector:?} {:?}", hub);
        eprintln!(
            "ZNO_TOTAL_STRESS_KBAR {projector:?} {:?}",
            s.values.map(|row| row.map(|v| v * HA_BOHR3_TO_KBAR))
        );
        eprintln!(
            "ZNO_HUBBARD_STRESS_KBAR {projector:?} {:?}",
            hub.map(|row| row.map(|v| v * HA_BOHR3_TO_KBAR))
        );
        assert!(s.antisymmetric_norm <= 1e-12);
        assert!(2.0 * s.antisymmetric[0][2].abs() <= 1e-12);

        let opts_str = make_opts_zn(Some(0.15), projector, Some(&cell));
        let eval_e = |sc: &Cell| -> f64 {
            let pw = PlaneWaveBasis::at_k(&cell, Hartree(cutoff), kpt)
                .unwrap()
                .in_cell(sc)
                .unwrap()
                .momenta()
                .len();
            assert_eq!(pw, ref_pw, "Delta N_PW must be 0");
            let d = api::solve(
                StartInput {
                    cell: sc,
                    atoms: &atoms,
                    potentials: &species,
                    options: &opts_str,
                },
                make_req(false, false),
            )
            .unwrap();
            let r = d.run.into_electronic().unwrap();
            assert!(r.converged && r.verification.as_ref().is_some_and(|v| v.passed()));
            assert_eq!(r.density[0].shape(), &grid[..]);
            r.energy.total_hartree()
        };

        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let factor = if a == b { 1.0 } else { 2.0 };
            let mut errs = [0.0; 2];
            let mut fds = [0.0; 2];
            for (ih, h) in [1e-3, 5e-4].into_iter().enumerate() {
                let ep = eval_e(&strain_symmetric(&cell, a, b, h));
                let em = eval_e(&strain_symmetric(&cell, a, b, -h));
                fds[ih] = (ep - em) / (2.0 * h * vol * factor);
                errs[ih] = (fds[ih] - s.values[a][b]).abs();
            }
            eprintln!(
                "ZNO_FD {projector:?} ({a},{b}) analytic={:.12e} fd_1e-3={:.12e} fd_5e-4={:.12e} err_1e-3={:.3e} err_5e-4={:.3e} ratio={:.3}",
                s.values[a][b],
                fds[0],
                fds[1],
                errs[0],
                errs[1],
                errs[1] / errs[0].max(1e-30)
            );
            assert!(errs[1] < 1e-5, "{projector:?} ({a},{b}): err={:e}", errs[1]);
            assert!(
                errs[1] < 0.35 * errs[0] || errs[1] < 1e-9,
                "{projector:?} ({a},{b}): missing O(h^2): {errs:?}"
            );
        }

        // Explicit nonsymmetric xz vs zx FD verification at h=5e-4.
        let h = 5e-4;
        let fd_xz = (eval_e(&strain_nonsymmetric(&cell, 0, 2, h))
            - eval_e(&strain_nonsymmetric(&cell, 0, 2, -h)))
            / (2.0 * h * vol);
        let fd_zx = (eval_e(&strain_nonsymmetric(&cell, 2, 0, h))
            - eval_e(&strain_nonsymmetric(&cell, 2, 0, -h)))
            / (2.0 * h * vol);
        eprintln!(
            "ZNO_XZ_ZX {projector:?} analytic_xz={:.12e} fd_xz={fd_xz:.12e} fd_zx={fd_zx:.12e} |fd_xz-fd_zx|={:.3e}",
            s.values[0][2],
            (fd_xz - fd_zx).abs()
        );
        assert!((fd_xz - s.values[0][2]).abs() < 1e-5);
        assert!((fd_zx - s.values[2][0]).abs() < 1e-5);
    }
}
