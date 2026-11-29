//! R4A-PROJECTORS slice 1 engine gates (`docs/roadmap/crpa-r4-design.md`
//! sections 3 and 7) on a synthetic in-memory pseudopotential with s and p
//! PSWFC channels in a skewed cell (not reference evidence):
//! - insulator path: populations, weights, `H(R)` and the VBM reference equal
//!   the R4a algorithm (NSCF + `project_k` + `projected_populations` with
//!   integer occupations and spin factor 2) bit for bit;
//! - Fermi-Dirac ground state: the Fermi level is re-solved on the NSCF mesh
//!   (`reference = fermi`), occupations are fractional, and with a window of
//!   exactly `N_orb` bands the Loewdin populations sum to the electrons in the
//!   window (1e-10); non-positive smearing rejects;
//! - collinear spin: a spin-unpolarized density split into two equal channels
//!   gives identical per-channel gauges and populations (1e-14);
//! - real-space functions: BvK supercell norm 1 and `M^0(G = 0) = I` (1e-10);
//! - typed handoff `CorrelatedSubspace` from the driver (Loewdin gate 1e-12,
//!   weight sum rule 1e-12);
//! - rank counts 1/2/3: np = 1 bit-identical to serial, 2 and 3 within 1e-12.
//!
//! Fast gate: `cargo test -p dft-engine --test response_r4_metal_spin -- --nocapture`
//!
//! The fixture density comes from the oracle `ScfProblem` (as `response_r4a`
//! and `response_r4b`, which declare `required-features = ["strict-oracle"]`
//! in the manifest); this file gates itself with the same feature.
#![cfg(feature = "strict-oracle")]
#[allow(dead_code)]
mod common;
use dft_engine::response::subspace::{
    BandWindow, ProjectionSelector, ReferenceKind, SubspaceOccupations, SubspaceOptions,
    build_trial_matrix_at_k, gamma_mesh, resolve_trial_orbitals, subspace_with,
};
use dft_engine::{refstart::StartInput, *};
use dft_geometry::{Atom, Cell};
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::Array3;
use dft_response::subspace::{project_k, projected_populations, raw_overlap_all_bands};

struct System {
    cell: Cell,
    atoms: Vec<Atom>,
    p: dft_upf::Pseudopotential,
    options: ScfOptions,
    density: Array3<f64>,
}

fn build_system(functional: Functional) -> System {
    let cell = Cell::from_user_rows_bohr([[6.0, 0., 0.], [0.7, 5.5, 0.], [0.3, 0.4, 6.5]]).unwrap();
    let label = match functional {
        Functional::LdaPz => "SLA PZ",
        _ => "SLA PW",
    };
    let p = common::potential_with_atomic_start_dij(
        2.,
        0.8,
        true,
        401,
        label,
        "-1 0.1 0 0.1 -0.5 0 0 0 0.8",
    );
    let atoms = vec![Atom::new("Xx", [0.13, 0.21, 0.37])];
    let options = ScfOptions {
        cutoff_hartree: 4.0,
        bands: Some(8),
        eigen_tolerance: 1e-8,
        functional,
        ..ScfOptions::strict_reference()
    };
    let density = {
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &p,
        }];
        ScfProblem::with_kpoints(
            &cell,
            &atoms,
            &potentials,
            options.clone(),
            &gamma_mesh([2, 2, 2]).unwrap(),
            OccupationPolicy::Insulator {
                minimum_gap_hartree: 1e-7,
            },
        )
        .unwrap()
        .starting_density()
    };
    System {
        cell,
        atoms,
        p,
        options,
        density,
    }
}

fn selector(orbitals: &[&str]) -> Vec<ProjectionSelector> {
    vec![ProjectionSelector {
        species: "Xx".into(),
        atoms: None,
        l: None,
        channel: None,
        orbitals: orbitals.iter().map(|s| s.to_string()).collect(),
    }]
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn insulator_path_equals_the_r4a_algorithm_bit_for_bit() {
    let sys = build_system(Functional::LdaPz);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &sys.p,
    }];
    let input = || StartInput {
        cell: &sys.cell,
        atoms: &sys.atoms,
        potentials: &potentials,
        options: &sys.options,
    };
    let mut opts = SubspaceOptions::new([2, 2, 2], selector(&["sp3"]));
    opts.bands = Some(8);
    opts.window = BandWindow::EnergyRelative {
        min_ha: -1.0,
        max_ha: 1.5,
    };
    let res = subspace_with(
        input(),
        std::slice::from_ref(&sys.density),
        &opts,
        &refscf::metric::Serial,
    )
    .unwrap();
    assert_eq!(res.reference_kind, ReferenceKind::ValenceMaximum);
    assert_eq!(res.channels.len(), 1);
    assert_eq!(res.spin_factor, 2.0);

    // Independent replay of the R4a insulator algorithm (as of ADR 0059).
    let points = gamma_mesh([2, 2, 2]).unwrap();
    let nscf = refscf::nscf::nscf_bands_with(
        input(),
        std::slice::from_ref(&sys.density),
        &points,
        refscf::nscf::BandOptions::new(8, 1e-6, refscf::nscf::BandSolver::Dense),
        &refscf::metric::Serial,
        &mut refscf::nscf::NoStore,
    )
    .unwrap();
    let occupied = (nscf.electrons / 2.0).round() as usize;
    let vbm = nscf.channels[0]
        .iter()
        .map(|b| b.eigenvalues[occupied - 1])
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(res.reference_energy_ha.to_bits(), vbm.to_bits());
    assert_eq!(res.valence_maximum_ha.unwrap().to_bits(), vbm.to_bits());
    let orbitals =
        resolve_trial_orbitals(&sys.cell, &sys.atoms, &potentials, &opts.projections).unwrap();
    let mut projections = Vec::new();
    let mut raw_all = vec![0.0_f64; orbitals.len()];
    let mut occs = Vec::new();
    for (k, (b, basis)) in nscf.channels[0].iter().zip(&nscf.bases).enumerate() {
        let mut full = ComplexMatrix::zeros(basis.vectors().len(), 8).unwrap();
        for (i, &g) in b.rows.iter().enumerate() {
            for m in 0..8 {
                full[(g, m)] = b.eigenvectors[(i, m)];
            }
        }
        let trial = build_trial_matrix_at_k(
            basis,
            sys.cell.volume_bohr3(),
            &potentials,
            &orbitals,
            sys.options.radial_even_rule,
        )
        .unwrap();
        let window: Vec<usize> = (0..8)
            .filter(|&m| b.eigenvalues[m] >= vbm - 1.0 && b.eigenvalues[m] <= vbm + 1.5)
            .collect();
        let p = project_k(&full, &b.eigenvalues, &trial, &window, 1e-10).unwrap();
        let a = raw_overlap_all_bands(&full, &trial).unwrap();
        for m in 0..occupied {
            for (i, x) in raw_all.iter_mut().enumerate() {
                *x += 2.0 * points[k].weight * a[(m, i)].norm_sqr();
            }
        }
        let mut f = vec![0.0; 8];
        for x in f.iter_mut().take(occupied) {
            *x = 1.0;
        }
        occs.push(f);
        projections.push(p);
    }
    let weights: Vec<f64> = points.iter().map(|p| p.weight).collect();
    let slices: Vec<&[f64]> = occs.iter().map(Vec::as_slice).collect();
    let (raw_window, lowdin) = projected_populations(&weights, &slices, &projections, 2.0).unwrap();
    let ch = &res.channels[0];
    assert_eq!(bits(&ch.lowdin_populations), bits(&lowdin));
    assert_eq!(bits(&ch.raw_populations_window), bits(&raw_window));
    assert_eq!(bits(&ch.raw_populations_all), bits(&raw_all));
    for (a, b) in ch.projections.iter().zip(&projections) {
        assert_eq!(a.window_bands, b.window_bands);
        assert_eq!(bits(&a.band_weights), bits(&b.band_weights));
        assert_eq!(
            a.hamiltonian_k
                .as_slice()
                .iter()
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                .collect::<Vec<_>>(),
            b.hamiltonian_k
                .as_slice()
                .iter()
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                .collect::<Vec<_>>()
        );
    }
    println!(
        "insulator replay: reference VBM {vbm:.12} Ha, Loewdin populations {:?} (bit-identical)",
        ch.lowdin_populations
    );

    // Typed handoff from the driver.
    let h = res.correlated_subspace("test-fingerprint".into()).unwrap();
    assert!(h.max_orthonormality_defect() <= 1e-12);
    assert!(h.max_weight_sum_defect() <= 1e-12);
    assert_eq!(h.n_orb(), 4);
    assert_eq!(h.fingerprint(), "test-fingerprint");
    for (a, b) in h.populations(0).unwrap().iter().zip(&ch.lowdin_populations) {
        assert!((a - b).abs() < 1e-13, "handoff population {a} vs {b}");
    }
}

#[test]
fn fermi_dirac_window_functions_and_rank_counts() {
    let sys = build_system(Functional::LdaPz);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &sys.p,
    }];
    let input = || StartInput {
        cell: &sys.cell,
        atoms: &sys.atoms,
        potentials: &potentials,
        options: &sys.options,
    };
    // Window of exactly N_orb = 1 band (the lowest) with the s orbital:
    // p_mk = 1 inside, so the Loewdin populations carry every window electron.
    let mut opts = SubspaceOptions::new([2, 2, 2], selector(&["s"]));
    opts.bands = Some(12);
    opts.window = BandWindow::BandRange { first: 0, last: 0 };
    opts.occupations = SubspaceOccupations::FermiDirac { theta_ha: 0.05 };
    opts.function_margin = Some(1);
    let res = subspace_with(
        input(),
        std::slice::from_ref(&sys.density),
        &opts,
        &refscf::metric::Serial,
    )
    .unwrap();
    assert_eq!(res.reference_kind, ReferenceKind::FermiLevel);
    assert_eq!(res.smearing_ha, Some(0.05));
    assert!(res.valence_maximum_ha.is_none());
    let ch = &res.channels[0];
    let total: f64 = ch
        .occupations
        .iter()
        .zip(&res.k_points)
        .map(|(f, p)| 2.0 * p.weight * f.iter().sum::<f64>())
        .sum();
    let fractional = ch
        .occupations
        .iter()
        .flatten()
        .filter(|&&f| f > 1e-6 && f < 1.0 - 1e-6)
        .count();
    let pop: f64 = ch.lowdin_populations.iter().sum();
    println!(
        "Fermi-Dirac: mu {:.10} Ha, electrons {total:.14} (target {}), fractional (band, k) entries {fractional}, edge fraction {:.3e}; window electrons {:.14}, sum Loewdin populations {pop:.14}",
        res.reference_energy_ha,
        res.electrons,
        res.fermi_edge_fraction.unwrap(),
        ch.window_electrons
    );
    assert!((total - res.electrons).abs() < 1e-10);
    assert!(
        (pop - ch.window_electrons).abs() < 1e-10,
        "populations {pop} vs window electrons {}",
        ch.window_electrons
    );
    // Real-space functions.
    let checks = ch.function_checks.as_ref().unwrap();
    let norm = checks.supercell_norm_defect.unwrap();
    let m0 = checks.m0_defect.unwrap();
    println!(
        "functions: grid {:?}, supercell norm defect {norm:.3e}, M0 defect {m0:.3e}, box norms {:?}, grid-vs-spread center distances {:?} Bohr",
        res.grid_dims, checks.box_norms, checks.center_distance_bohr
    );
    assert!(norm <= 1e-10 && m0 <= 1e-10);
    let h = res.correlated_subspace("fd".into()).unwrap();
    assert_eq!(h.reference_kind(), ReferenceKind::FermiLevel);

    // Non-positive smearing rejects.
    let mut bad = opts.clone();
    bad.occupations = SubspaceOccupations::FermiDirac { theta_ha: 0.0 };
    assert!(
        subspace_with(
            input(),
            std::slice::from_ref(&sys.density),
            &bad,
            &refscf::metric::Serial
        )
        .is_err()
    );

    // Rank counts 1/2/3.
    let mut lean = opts.clone();
    lean.function_margin = None;
    let serial = subspace_with(
        input(),
        std::slice::from_ref(&sys.density),
        &lean,
        &refscf::metric::Serial,
    )
    .unwrap();
    for np in [1usize, 2, 3] {
        let got = dft_mpi::simulate(np, |comm| {
            subspace_with(input(), std::slice::from_ref(&sys.density), &lean, comm).unwrap()
        });
        let (a, b) = (&got[0].channels[0], &serial.channels[0]);
        if np == 1 {
            assert_eq!(
                got[0].reference_energy_ha.to_bits(),
                serial.reference_energy_ha.to_bits()
            );
            assert_eq!(bits(&a.lowdin_populations), bits(&b.lowdin_populations));
            assert_eq!(
                a.spreads.omega_total_bohr2.to_bits(),
                b.spreads.omega_total_bohr2.to_bits()
            );
        } else {
            let mut d = (got[0].reference_energy_ha - serial.reference_energy_ha).abs();
            for (x, y) in a.lowdin_populations.iter().zip(&b.lowdin_populations) {
                d = d.max((x - y).abs());
            }
            d = d.max((a.spreads.omega_i_bohr2 - b.spreads.omega_i_bohr2).abs());
            println!("np = {np}: max difference to serial {d:.3e}");
            assert!(d < 1e-12, "np = {np}: {d:.3e}");
        }
    }
}

#[test]
fn equal_spin_channels_give_identical_projections() {
    let sys = build_system(Functional::LdaPw);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &sys.p,
    }];
    let input = || StartInput {
        cell: &sys.cell,
        atoms: &sys.atoms,
        potentials: &potentials,
        options: &sys.options,
    };
    let half = sys.density.mapv(|x| 0.5 * x);
    let mut opts = SubspaceOptions::new([2, 2, 2], selector(&["sp3"]));
    opts.bands = Some(8);
    opts.window = BandWindow::BandRange { first: 0, last: 7 };
    let spin = subspace_with(
        input(),
        &[half.clone(), half],
        &opts,
        &refscf::metric::Serial,
    )
    .unwrap();
    assert_eq!(spin.channels.len(), 2);
    assert_eq!(spin.spin_factor, 1.0);
    let (up, dn) = (&spin.channels[0], &spin.channels[1]);
    assert_eq!(up.occupied, Some(1));
    assert_eq!(dn.occupied, Some(1));
    let mut d = 0.0_f64;
    for (a, b) in up.projections.iter().zip(&dn.projections) {
        assert_eq!(a.window_bands, b.window_bands);
        for (x, y) in a.gauge.as_slice().iter().zip(b.gauge.as_slice()) {
            d = d.max((x - y).norm());
        }
        for (x, y) in a.band_weights.iter().zip(&b.band_weights) {
            d = d.max((x - y).abs());
        }
    }
    for (x, y) in up.lowdin_populations.iter().zip(&dn.lowdin_populations) {
        d = d.max((x - y).abs());
    }
    // Against the spin-unpolarized run (different XC code path: reported).
    let unpol = subspace_with(
        input(),
        std::slice::from_ref(&sys.density),
        &opts,
        &refscf::metric::Serial,
    )
    .unwrap();
    let mut d_unpol = 0.0_f64;
    for ((u, a), b) in unpol.channels[0]
        .lowdin_populations
        .iter()
        .zip(&up.lowdin_populations)
        .zip(&dn.lowdin_populations)
    {
        d_unpol = d_unpol.max((u - (a + b)).abs());
    }
    println!(
        "equal channels: max |up - down| (gauges, weights, populations) = {d:.3e}; |unpolarized - (up + down)| populations = {d_unpol:.3e}; moments {:?}",
        up.lowdin_populations
            .iter()
            .zip(&dn.lowdin_populations)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>()
    );
    assert!(d <= 1e-14, "channels differ by {d:.3e}");
    assert!(d_unpol < 1e-8, "unpolarized vs channel sum {d_unpol:.3e}");
    let h = spin.correlated_subspace("spin".into()).unwrap();
    assert_eq!(h.channels().len(), 2);
    assert_eq!(h.spin_factor(), 1.0);
}
