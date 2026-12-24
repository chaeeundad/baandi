//! Local DFTU-2 full-SCF force checks. Radial PP_CHI functions are integrated
//! through the production AO path; the NC dataset is synthetic, not a material
//! or QE reference. Run the ignored displacement sweep with --release --ignored.
use dft_engine::refscf::{
    api::{Request, solve},
    electronic::Policy,
    hubbard::{HubbardMixing, HubbardModel, HubbardShell},
    profile::Profile,
};
use dft_engine::refstart::StartInput;
use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential, StandardProfile, Verification,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::hubbard::ProjectorKind;
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;
fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
/// Synthetic NC dataset: Gaussian ion of charge `z` and width `rc`, KB
/// projectors `r^(l+1) exp(-r^2 / w^2)` with diagonal `D` (Ry) from `betas`
/// `(l, w, D)`, a Gaussian atomic charge, and normalized atomic orbitals
/// `N r^(l+1) exp(-a r^2)` with labels and occupations `chis`.
fn dataset(
    element: &str,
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
            if *r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * libm_erf(r / rc) / r
            }
        })
        .collect();
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.; betas.len() * betas.len()];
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
    let dij = array(&dij);
    let np = betas.len();
    let lmax = betas
        .iter()
        .map(|b| b.0)
        .chain(chis.iter().map(|c| c.1))
        .max()
        .unwrap_or(0);
    let text = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                array(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC, no real data.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="{lmax}" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{nw}" number_of_proj="{np}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{dij}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            array(&r),
            array(&rab),
            array(&local),
            array(&rho),
            nw = chis.len()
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
    let pp = parse_upf(&text(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&text(&normalized)).unwrap()
}
fn libm_erf(x: f64) -> f64 {
    dft_physics::data::erf(x)
}

fn fixture(
    u: Option<f64>,
    projector: ProjectorKind,
) -> (Cell, Vec<Atom>, Pseudopotential, ScfOptions) {
    let pp = dataset("Xx", 1., 0.9, &[(0, 0.8, 0.4)], &[("1S", 0, 1., 0.8)]);
    let cell = Cell::from_user_rows_bohr([[7., 0., 0.], [0.2, 7.2, 0.], [0.1, 0.3, 7.4]]).unwrap();
    let atoms = vec![
        Atom::new("U", [0.15, 0.2, 0.25]),
        Atom::new("N", [0.48, 0.43, 0.38]),
    ];
    let opts = ScfOptions {
        cutoff_hartree: 3.,
        functional: Functional::LdaPw,
        bands: Some(4),
        max_iterations: 150,
        grid_override: Some([24, 24, 24]),
        gamma_real: GammaReal::Off,
        verification: Verification::Off,
        standard: Some(StandardProfile {
            threshold_ha: 1e-12,
        }),
        hubbard: u.map(|u_ha| {
            Box::new(HubbardModel {
                projector,
                mixing: HubbardMixing::Joint,
                shells: vec![HubbardShell {
                    species: "U".into(),
                    channel: 0,
                    u_ha,
                    j_ha: 0.,
                }],
            })
        }),
        ..ScfOptions::strict_reference()
    };
    (cell, atoms, pp, opts)
}
fn request(spin: bool, forces: bool) -> Request {
    let mut req = Request::new(
        Profile {
            threshold_ry: 2e-17,
            history: 1,
            beta: 0.5,
            ..Profile::default()
        },
        vec![
            KPoint {
                fractional: [0.13, 0.07, 0.03],
                weight: 0.4,
            },
            KPoint {
                fractional: [-0.17, 0.02, 0.11],
                weight: 0.6,
            },
        ],
    );
    req.policy = Some(if spin {
        Policy::FixedSpin(dft_engine::collinear::SpinSector {
            n_up: 1,
            n_down: 1,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: None,
        })
    } else {
        Policy::FermiDirac {
            theta_ha: 0.01,
            band_cap: 4,
        }
    });
    req.derivatives.forces = forces;
    req
}
fn evaluate(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    spin: bool,
    forces: bool,
) -> (f64, Option<dft_engine::forces::ForceResult>) {
    evaluate_threshold(cell, atoms, pp, options, spin, forces, 2e-17)
}
fn evaluate_threshold(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    options: &ScfOptions,
    spin: bool,
    forces: bool,
    threshold: f64,
) -> (f64, Option<dft_engine::forces::ForceResult>) {
    let potentials = [
        SpeciesPotential {
            label: "U",
            potential: pp,
        },
        SpeciesPotential {
            label: "N",
            potential: pp,
        },
    ];
    let mut req = request(spin, forces);
    req.profile.threshold_ry = threshold;
    let result = solve(
        StartInput {
            cell,
            atoms,
            potentials: &potentials,
            options,
        },
        req,
    )
    .unwrap();
    let run = result.run.into_electronic().unwrap();
    assert!(run.converged, "SCF must reconverge at every displacement");
    if options.verification == Verification::FixedPoint {
        assert!(
            run.verification.as_ref().is_some_and(|v| v.passed()),
            "each displaced energy must pass the requested fixed-point verification"
        );
    }
    if forces
        && let Some(h) = &run.hubbard
        && h.active
        && h.n_out.dim(0) > 1
    {
        let dim = h.n_out.dim(0);
        let offdiag = h
            .n_out
            .block(0, 0)
            .iter()
            .enumerate()
            .filter(|(i, _)| i / dim != i % dim)
            .map(|(_, v)| v.norm())
            .fold(0., f64::max);
        let imaginary = h
            .n_out
            .block(0, 0)
            .iter()
            .map(|v| v.im.abs())
            .fold(0., f64::max);
        assert!(
            offdiag > 1e-10,
            "angular fixture must exercise a non-diagonal occupation matrix"
        );
        eprintln!(
            "ANGULAR_OCCUPATION dim={dim} max_offdiag={offdiag:.12e} max_imag={imaginary:.12e}"
        );
    }
    let energy = if spin {
        run.energy.total_hartree()
    } else {
        run.thermodynamics.free_energy_ha
    };
    eprintln!(
        "SCF spin={spin} maps={} E={energy:.16e} dr2={:.3e} n_res={:.3e}",
        run.history.len(),
        run.history.last().unwrap().dr2_ry,
        run.hubbard.as_ref().map_or(0., |h| h.occupation_residual)
    );
    (energy, result.derivatives.forces)
}
#[test]
#[ignore = "full SCF displacement sweep; cargo test --release -p dft-engine --test hubbard_derivatives -- --ignored --nocapture"]
fn reconverged_radial_ao_forces() {
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        for spin in [false, true] {
            for u in [0., 0.2] {
                let (cell, atoms, pp, opts) = fixture(Some(u), kind);
                let (_, f) = evaluate(&cell, &atoms, &pp, &opts, spin, true);
                let f = f.unwrap();
                let (_, tightened) =
                    evaluate_threshold(&cell, &atoms, &pp, &opts, spin, true, 2e-19);
                let uncertainty = f
                    .values
                    .iter()
                    .flatten()
                    .zip(tightened.unwrap().values.iter().flatten())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f64::max);
                eprintln!(
                    "UNCERTAINTY kind={kind:?} spin={spin} U={u} force_change={uncertainty:.6e} Ha/Bohr net={:?}",
                    f.net_force
                );
                assert!(uncertainty < 1e-6 / 3.);
                assert!(
                    f.net_force.iter().all(|x| x.abs() < 1e-8),
                    "net force {:?}",
                    f.net_force
                );
                assert_eq!(
                    f.ledger.iter().any(|e| e.term_id == "hubbard"
                        && e.active
                        && e.force_available
                        && !e.stress_available),
                    u != 0.
                );
                // Atom 1 has no U: its ortho-atomic response includes the full AO overlap.
                for atom in 0..2 {
                    for axis in 0..3 {
                        let mut errors = Vec::new();
                        for step in [0.02, 0.01, 0.005] {
                            let mut energies = Vec::new();
                            for sign in [-1., 1.] {
                                let mut shifted = atoms.clone();
                                let delta =
                                    cell.cartesian_bohr_to_fractional(std::array::from_fn(|a| {
                                        if a == axis { sign * step } else { 0. }
                                    }));
                                for (x, d) in
                                    shifted[atom].fractional_position.iter_mut().zip(delta)
                                {
                                    *x += d;
                                }
                                energies.push(evaluate(&cell, &shifted, &pp, &opts, spin, false).0);
                            }
                            let fd = -(energies[1] - energies[0]) / (2. * step);
                            let error = (fd - f.values[atom][axis]).abs();
                            eprintln!(
                                "FORCE kind={kind:?} spin={spin} U={u} atom={atom} axis={axis} h={step:.5} analytic={:.12e} fd={fd:.12e} raw_error={error:.6e} Ha/Bohr",
                                f.values[atom][axis]
                            );
                            errors.push(error);
                        }
                        assert!(errors[2] < 1e-6, "force cap 1e-6 Ha/Bohr: {errors:?}");
                        assert!(
                            errors[2] < errors[0] * 0.4 || errors.iter().all(|e| *e < 1e-8),
                            "h^2 trend or resolved plateau: {errors:?}"
                        );
                    }
                }
            }
        }
    }
}
#[test]
fn unsupported_routes_keep_structured_errors() {
    let (cell, atoms, pp, mut opts) = fixture(Some(0.2), ProjectorKind::Atomic);
    let potentials = [
        SpeciesPotential {
            label: "U",
            potential: &pp,
        },
        SpeciesPotential {
            label: "N",
            potential: &pp,
        },
    ];
    for (mixed, relax) in [(false, false), (true, false), (false, true)] {
        opts.mixed_basis = mixed.then(|| Box::new(dft_engine::MixedBasisConfig::new(4.)));
        let mut req = request(false, true);
        req.derivatives.stress = !mixed && !relax;
        req.save_ionic_seed = relax;
        let error = solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &potentials,
                options: &opts,
            },
            req,
        )
        .err()
        .expect("unqualified route must reject");
        eprintln!("GUARD mixed={mixed} relax={relax}: {error}");
        assert!(
            error
                .to_string()
                .contains(if mixed { "hubbard" } else { "active-U" })
        );
    }
}
#[test]
#[ignore = "SCF force identity; release gate"]
fn zero_u_returned_forces_are_bit_identical() {
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let (cell, atoms, pp, mut opts) = fixture(None, kind);
        let (_, a) = evaluate(&cell, &atoms, &pp, &opts, false, true);
        opts.hubbard = fixture(Some(0.), kind).3.hubbard;
        let (_, b) = evaluate(&cell, &atoms, &pp, &opts, false, true);
        for (a, b) in a
            .unwrap()
            .values
            .iter()
            .flatten()
            .zip(b.unwrap().values.iter().flatten())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn delivered_model_cannot_drop_or_change_hubbard_and_stress_stays_gated() {
    let (cell, atoms, pp, opts) = fixture(Some(0.2), ProjectorKind::OrthoAtomic);
    let potentials = [
        SpeciesPotential {
            label: "U",
            potential: &pp,
        },
        SpeciesPotential {
            label: "N",
            potential: &pp,
        },
    ];
    let mut run = solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &opts,
        },
        request(false, true),
    )
    .unwrap()
    .run
    .into_electronic()
    .unwrap();
    run.materialize_orbitals().unwrap();
    let state = dft_engine::ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options: &opts,
        electronic: dft_engine::ElectronicState::Reference(&run),
        density_floor: None,
        symmetry: &[],
    };
    assert!(
        dft_engine::stress::frozen_stress(&state)
            .err()
            .unwrap()
            .to_string()
            .contains("active-U")
    );
    assert!(
        dft_engine::stress::forces_and_frozen_stress(&state)
            .err()
            .unwrap()
            .to_string()
            .contains("active-U")
    );
    for model in [
        None,
        fixture(Some(0.), ProjectorKind::OrthoAtomic).3.hubbard,
        fixture(Some(0.2), ProjectorKind::Atomic).3.hubbard,
    ] {
        let mut wrong = opts.clone();
        wrong.hubbard = model;
        let state = dft_engine::ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &wrong,
            electronic: dft_engine::ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        };
        let error = dft_engine::forces(&state).expect_err(
            "mismatched Hubbard model must not silently drop or replace the force term",
        );
        assert!(
            error.to_string().contains("Hubbard model differs"),
            "{error}"
        );
    }
}

#[test]
#[ignore = "reconverged finite-difference uncertainty; local slow gate"]
fn finite_difference_uncertainty_under_scf_tightening() {
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        for spin in [false, true] {
            let (cell, atoms, pp, opts) = fixture(Some(0.2), kind);
            let step = 0.005;
            let mut differences = Vec::new();
            for threshold in [2e-17, 2e-19] {
                let mut energies = Vec::new();
                for sign in [-1., 1.] {
                    let mut shifted = atoms.clone();
                    shifted[1].fractional_position[0] += sign * step / 7.;
                    energies.push(
                        evaluate_threshold(&cell, &shifted, &pp, &opts, spin, false, threshold).0,
                    );
                }
                differences.push(-(energies[1] - energies[0]) / (2. * step));
            }
            let uncertainty = (differences[1] - differences[0]).abs();
            eprintln!(
                "FD_UNCERTAINTY kind={kind:?} spin={spin} h={step} change={uncertainty:.12e} Ha/Bohr"
            );
            assert!(uncertainty < 1e-6 / 3.);
        }
    }
}

/// Exercise non-spherical, complex occupation matrices and full-AO Loewdin
/// response with production radial transforms. These remain synthetic datasets.
#[test]
#[ignore = "reconverged p/d/f radial force sweep; local slow gate"]
fn verified_angular_radial_forces() {
    for l in [1, 2, 3] {
        for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
            let (cell, atoms, _, mut opts) = fixture(Some(0.2), kind);
            let pp = dataset(
                "Xx",
                1.,
                0.9,
                &[(0, 0.8, 0.4), (l, 1., -0.4)],
                &[("1S", 0, 1., 0.8), ("ANG", l, 0., 0.6)],
            );
            opts.hubbard.as_mut().unwrap().shells[0].channel = 1;
            opts.verification = Verification::FixedPoint;
            let (_, f) = evaluate(&cell, &atoms, &pp, &opts, true, true);
            let f = f.unwrap();
            assert_eq!(f.verification, "verified");
            assert!(f.net_force.iter().all(|v| v.abs() < 1e-8));
            let mut zero = opts.clone();
            zero.hubbard.as_mut().unwrap().shells[0].u_ha = 0.;
            let (_, f0) = evaluate(&cell, &atoms, &pp, &zero, true, true);
            let response = f
                .values
                .iter()
                .flatten()
                .zip(f0.unwrap().values.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            assert!(
                response > 1e-7,
                "active-U force response must be resolved: {response}"
            );
            eprintln!(
                "ANGULAR_RESPONSE l={l} kind={kind:?} max_u_change={response:.12e} net={:?}",
                f.net_force
            );
            for atom in 0..2 {
                let mut errors = Vec::new();
                for step in [0.02, 0.01, 0.005] {
                    let mut energies = Vec::new();
                    for sign in [-1., 1.] {
                        let mut shifted = atoms.clone();
                        shifted[atom].fractional_position[0] += sign * step / 7.;
                        energies.push(evaluate(&cell, &shifted, &pp, &opts, true, false).0);
                    }
                    let fd = -(energies[1] - energies[0]) / (2. * step);
                    let error = (fd - f.values[atom][0]).abs();
                    errors.push(error);
                    eprintln!(
                        "ANGULAR_FORCE l={l} kind={kind:?} atom={atom} h={step} analytic={:.12e} fd={fd:.12e} raw_error={error:.12e} Ha/Bohr",
                        f.values[atom][0]
                    );
                }
                assert!(errors[2] < 1e-6, "synthetic cap 1e-6 Ha/Bohr: {errors:?}");
                assert!(
                    errors[2] < errors[0] * 0.4 || errors.iter().all(|e| *e < 1e-8),
                    "trend: {errors:?}"
                );
            }
        }
    }
}

/// A guard sentinel, not an MPI simulation or native MPI qualification. Any
/// collective call fails the test immediately instead of risking a mock hang.
struct GuardOnlyComm(usize);
impl dft_mpi::Collective for GuardOnlyComm {
    fn rank(&self) -> usize {
        self.0
    }
    fn size(&self) -> usize {
        2
    }
    fn barrier(&self) -> Result<(), dft_mpi::MpiError> {
        panic!("guard entered barrier")
    }
    fn allgatherv_f64(
        &self,
        _: &[f64],
        _: &[usize],
        _: &mut [f64],
    ) -> Result<(), dft_mpi::MpiError> {
        panic!("guard entered allgather")
    }
    fn tree_sum_f64(&self, _: &[f64], _: &mut [f64]) -> Result<(), dft_mpi::MpiError> {
        panic!("guard entered reduction")
    }
    fn bcast_f64(&self, _: &mut [f64], _: usize) -> Result<(), dft_mpi::MpiError> {
        panic!("guard entered broadcast")
    }
    fn alltoall_f64(&self, _: &[f64], _: usize, _: &mut [f64]) -> Result<(), dft_mpi::MpiError> {
        panic!("guard entered alltoall")
    }
}
#[test]
fn multi_rank_force_route_rejects_before_collectives() {
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let (cell, atoms, pp, opts) = fixture(Some(0.2), kind);
        let potentials = [
            SpeciesPotential {
                label: "U",
                potential: &pp,
            },
            SpeciesPotential {
                label: "N",
                potential: &pp,
            },
        ];
        let run = solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &potentials,
                options: &opts,
            },
            request(false, true),
        )
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
        let state = dft_engine::ForceState {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &opts,
            electronic: dft_engine::ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        };
        let mut errors = Vec::new();
        for rank in 0..2 {
            struct Restore;
            impl Drop for Restore {
                fn drop(&mut self) {
                    dft_engine::parallel::set_communicator(None);
                }
            }
            dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(GuardOnlyComm(rank))));
            let restore = Restore;
            let error = dft_engine::forces(&state)
                .expect_err("multi-rank remains gated")
                .to_string();
            drop(restore);
            assert!(error.contains("requires serial NC pure PW"), "{error}");
            errors.push(error);
        }
        assert_eq!(errors[0], errors[1]);
        eprintln!("MULTI_RANK_GUARD kind={kind:?} ranks=2 identical error, no collectives");
    }
}

#[test]
#[ignore = "spin-asymmetric reconverged force sweep; local slow gate"]
fn polarized_radial_forces() {
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let (cell, atoms, pp, mut opts) = fixture(Some(0.2), kind);
        opts.verification = Verification::FixedPoint;
        let potentials = [
            SpeciesPotential {
                label: "U",
                potential: &pp,
            },
            SpeciesPotential {
                label: "N",
                potential: &pp,
            },
        ];
        let evaluate_polarized = |atoms: &[Atom], forces: bool| {
            let mut req = request(true, forces);
            req.policy = Some(Policy::FixedSpin(dft_engine::collinear::SpinSector {
                n_up: 2,
                n_down: 0,
                axis_cartesian: [0., 0., 1.],
                initial_moment_seed: None,
            }));
            let result = solve(
                StartInput {
                    cell: &cell,
                    atoms,
                    potentials: &potentials,
                    options: &opts,
                },
                req,
            )
            .unwrap();
            let run = result.run.into_electronic().unwrap();
            assert!(run.converged && run.verification.as_ref().is_some_and(|v| v.passed()));
            assert!((run.moment_mu_b - 2.).abs() < 1e-10);
            (run.energy.total_hartree(), result.derivatives.forces)
        };
        let (_, f) = evaluate_polarized(&atoms, true);
        let f = f.unwrap();
        assert_eq!(f.verification, "verified");
        assert!(f.net_force.iter().all(|v| v.abs() < 1e-8));
        let mut errors = Vec::new();
        for step in [0.02, 0.01, 0.005] {
            let mut energies = Vec::new();
            for sign in [-1., 1.] {
                let mut shifted = atoms.clone();
                shifted[1].fractional_position[0] += sign * step / 7.;
                energies.push(evaluate_polarized(&shifted, false).0);
            }
            let fd = -(energies[1] - energies[0]) / (2. * step);
            let error = (fd - f.values[1][0]).abs();
            eprintln!(
                "POLARIZED_FORCE kind={kind:?} n_up=2 n_down=0 h={step} analytic={:.12e} fd={fd:.12e} raw_error={error:.12e}",
                f.values[1][0]
            );
            errors.push(error);
        }
        assert!(errors[2] < 1e-6, "synthetic cap: {errors:?}");
        assert!(
            errors[2] < errors[0] * 0.4 || errors.iter().all(|e| *e < 1e-8),
            "trend: {errors:?}"
        );
    }
}

/// Optional real-dataset gate. External UPFs are never committed or silently
/// downloaded; a missing dataset is a failed preflight, not a passing skip.
fn real_zno(
    kind: ProjectorKind,
    u: f64,
    displacement_bohr: f64,
    forces: bool,
    threshold: f64,
) -> (f64, Option<dft_engine::forces::ForceResult>) {
    let dir = std::path::PathBuf::from(
        std::env::var("DFTU208_NC_DIR").expect("set DFTU208_NC_DIR to the pinned NC UPF directory"),
    );
    let zinc = parse_upf(&std::fs::read_to_string(dir.join("Zn.upf")).unwrap()).unwrap();
    let oxygen = parse_upf(&std::fs::read_to_string(dir.join("O.upf")).unwrap()).unwrap();
    // Distorted zincblende ZnO primitive cell; fixed geometry, not an equilibrium claim.
    let cell = Cell::from_user_rows_bohr([[0., 4.3, 4.3], [4.3, 0., 4.3], [4.3, 4.3, 0.]]).unwrap();
    let mut atoms = vec![
        Atom::new("Zn", [0., 0., 0.]),
        Atom::new("O", [0.27, 0.25, 0.25]),
    ];
    let delta = cell.cartesian_bohr_to_fractional([displacement_bohr, 0., 0.]);
    for (x, d) in atoms[1].fractional_position.iter_mut().zip(delta) {
        *x += d;
    }
    let potentials = [
        SpeciesPotential {
            label: "Zn",
            potential: &zinc,
        },
        SpeciesPotential {
            label: "O",
            potential: &oxygen,
        },
    ];
    let opts = ScfOptions {
        cutoff_hartree: 40.,
        grid_override: Some([64, 64, 64]),
        functional: Functional::Pbe,
        bands: Some(16),
        max_iterations: 120,
        gamma_real: GammaReal::Off,
        verification: Verification::FixedPoint,
        standard: Some(StandardProfile {
            threshold_ha: 1e-10,
        }),
        hubbard: Some(Box::new(HubbardModel {
            projector: kind,
            mixing: HubbardMixing::Joint,
            shells: vec![HubbardShell {
                species: "Zn".into(),
                channel: 2,
                u_ha: u,
                j_ha: 0.,
            }],
        })),
        ..ScfOptions::strict_reference()
    };
    let mut req = Request::new(
        Profile {
            threshold_ry: threshold,
            beta: 0.3,
            history: 2,
            ..Profile::default()
        },
        vec![KPoint {
            fractional: [0.125, 0.25, 0.125],
            weight: 1.,
        }],
    );
    req.policy = Some(Policy::FixedSpin(dft_engine::collinear::SpinSector {
        n_up: 13,
        n_down: 13,
        axis_cartesian: [0., 0., 1.],
        initial_moment_seed: None,
    }));
    req.derivatives.forces = forces;
    let result = solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &opts,
        },
        req,
    )
    .unwrap();
    let run = result.run.into_electronic().unwrap();
    assert!(run.converged, "real material SCF exhausted");
    assert!(
        run.verification.as_ref().is_some_and(|v| v.passed()),
        "real material verification failed"
    );
    let energy = run.energy.total_hartree();
    eprintln!(
        "REAL_ZNO kind={kind:?} U={u} dx={displacement_bohr} threshold={threshold:.3e} E={energy:.16e} maps={} dr2={:.6e} verified=true",
        run.history.len(),
        run.history.last().unwrap().dr2_ry
    );
    (energy, result.derivatives.forces)
}
#[test]
#[ignore = "external pinned NC UPFs; bounded local center preflight"]
fn real_nc_zno_center() {
    let (_, f) = real_zno(ProjectorKind::Atomic, 0.15, 0., true, 2e-17);
    let f = f.unwrap();
    eprintln!(
        "REAL_ZNO_CENTER forces={:?} net={:?}",
        f.values, f.net_force
    );
    assert!(f.net_force.iter().all(|x| x.abs() < 1e-8));
}
#[test]
#[ignore = "external pinned NC UPFs; bounded material force sweep"]
fn real_nc_zno_force_fd() {
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        for u in [0., 0.15] {
            let (_, f) = real_zno(kind, u, 0., true, 2e-17);
            let f = f.unwrap();
            assert!(
                f.net_force.iter().all(|x| x.abs() < 1e-8),
                "net {:?}",
                f.net_force
            );
            let mut errors = Vec::new();
            for h in [0.02, 0.01, 0.005] {
                let em = real_zno(kind, u, -h, false, 2e-17).0;
                let ep = real_zno(kind, u, h, false, 2e-17).0;
                let fd = -(ep - em) / (2. * h);
                let error = (fd - f.values[1][0]).abs();
                eprintln!(
                    "REAL_ZNO_FD kind={kind:?} U={u} h={h} analytic={:.12e} fd={fd:.12e} raw_error={error:.12e} Ha/Bohr",
                    f.values[1][0]
                );
                errors.push(error);
            }
            assert!(errors[2] < 1e-4, "material cap1e-4: {errors:?}");
            assert!(
                errors[2] < 0.4 * errors[0] || errors.iter().all(|e| *e < 1e-6),
                "trend or resolved plateau: {errors:?}"
            );
            let (_, tight) = real_zno(kind, u, 0., true, 2e-19);
            let change = f
                .values
                .iter()
                .flatten()
                .zip(tight.unwrap().values.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            eprintln!("REAL_ZNO_UNCERTAINTY kind={kind:?} U={u} force_change={change:.12e}");
            assert!(change < 1e-4 / 3.);
        }
    }
}
