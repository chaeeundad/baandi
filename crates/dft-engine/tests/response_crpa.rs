//! R4B-CRPA slice 1 engine gates (design `docs/roadmap/crpa-r4-design.md`
//! section 6, ADR 0063) on the synthetic s+p ion in a skewed cell (never
//! reference evidence):
//! - isolated one-band target crossing the Fermi level (Fermi-Dirac): `weighted == band` (1e-12 relative), Loewner
//!   order `V >= U_r >= U_full` in pair space, `M^0(0) = I` (1e-10), tensor
//!   Hermiticity and pair-swap symmetry (1e-12), V independent of the scheme;
//! - entangled sp3 window: grid mode, the static entry is the w = 0 node bit
//!   for bit, `U(i w)` non-decreasing towards V;
//! - MPI: np = 1 bit-identical to the threads-only run, np = 2 and 3 within
//!   1e-12 relative;
//! - windows that split a degenerate group (or, in crpa, reach the highest
//!   solved band) reject; whole-group windows are stable under roundoff
//!   density changes (1e-12) and the complete subspace + crpa pipeline on
//!   simulated np = 2, 3, 4 agrees with one rank (the dev08 rank-count
//!   defect of 2026-11-29, ADR 0063 amendment);
//! - occupations averaged over degenerate groups: an FD tail split inside
//!   a near-degenerate empty pair passes the guard (dev08 SrVO3, 2026-11-30);
//!   transition classification (kept/removed/dropped) identical under
//!   roundoff density changes and simulated rank counts;
//! - Fermi-Dirac isolated-target fixture runs; the constrained-gap guard
//!   rejects (forced by a large floor); bands of another solve reject.
//!
//! Fast gate: `cargo test -p dft-engine --test response_crpa -- --nocapture`
#[allow(dead_code)]
mod common;
use dft_engine::response::crpa::{CrpaFrequencies, CrpaOptions, CrpaResult, crpa_with};
use dft_engine::response::subspace::{
    BandWindow, ProjectionSelector, SubspaceOccupations, SubspaceOptions, gamma_mesh, subspace_with,
};
use dft_engine::{refstart::StartInput, *};
use dft_geometry::{Atom, Cell};
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::Array3;
use dft_response::crpa::{Scheme, loewner_margin};
use dft_response::subspace::CorrelatedSubspace;

struct System {
    cell: Cell,
    atoms: Vec<Atom>,
    p: dft_upf::Pseudopotential,
    options: ScfOptions,
    density: Array3<f64>,
}

fn build_system() -> System {
    let cell = Cell::from_user_rows_bohr([[6.0, 0., 0.], [0.7, 5.5, 0.], [0.3, 0.4, 6.5]]).unwrap();
    build_system_in(cell, vec![Atom::new("Xx", [0.13, 0.21, 0.37])])
}

fn build_system_in(cell: Cell, atoms: Vec<Atom>) -> System {
    let p = common::potential_with_atomic_start_dij(
        2.,
        0.8,
        true,
        401,
        "SLA PZ",
        "-1 0.1 0 0.1 -0.5 0 0 0 0.8",
    );
    let options = ScfOptions {
        cutoff_hartree: 4.0,
        bands: Some(8),
        eigen_tolerance: 1e-8,
        functional: Functional::LdaPz,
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

#[test]
fn projected_crpa_recomputes_changed_density_and_preserves_unchanged_bits() {
    use dft_engine::response::crpa::crpa_projected_with;
    let fx = Fixture {
        sys: build_system(),
    };
    let mut changed = fx.sys.density.clone();
    // Same grid and total charge, different local Hamiltonian. This was accepted
    // with stale bands by the old independently callable reuse API.
    let delta = changed[[0, 0, 0]] * 0.01;
    changed[[0, 0, 0]] += delta;
    changed[[0, 0, 1]] -= delta;
    assert_eq!(changed.dim(), fx.sys.density.dim());
    assert!((changed.iter().sum::<f64>() - fx.sys.density.iter().sum::<f64>()).abs() < 1e-12);
    for finite in [false, true] {
        for ranks in [1, 2] {
            dft_mpi::simulate(ranks, |comm| {
                let potentials = [SpeciesPotential {
                    label: "Xx",
                    potential: &fx.sys.p,
                }];
                let mut so = SubspaceOptions::new([2, 2, 2], selector(&["s"]));
                so.bands = Some(12);
                so.window = BandWindow::BandRange { first: 0, last: 0 };
                if finite {
                    so.occupations = SubspaceOccupations::FermiDirac { theta_ha: 0.05 };
                }
                let mut opts = CrpaOptions::new(2.0);
                opts.band_block = 5;
                opts.frequencies = CrpaFrequencies::Grid {
                    points: 2,
                    omega0_hartree: None,
                };
                let mut original_eigenvalues = None;
                for density in [&fx.sys.density, &changed] {
                    let density = std::slice::from_ref(density);
                    let (projection, kept) =
                        crpa_projected_with(fx.input(&potentials), density, &so, &opts, comm)
                            .unwrap();
                    let eig = &projection.channels[0].eigenvalues;
                    if let Some(original) = &original_eigenvalues {
                        assert_ne!(eig, original, "changed density must recompute the bands");
                    } else {
                        original_eigenvalues = Some(eig.clone());
                    }
                    let sub = projection
                        .correlated_subspace("projected-test".into())
                        .unwrap();
                    let fresh =
                        crpa_with(fx.input(&potentials), density, &opts, &sub, Some(eig), comm)
                            .unwrap();
                    assert_eq!(bits(&fresh.v), bits(&kept.v));
                    assert_eq!(fresh.u.len(), kept.u.len());
                    for (a, b) in fresh.u.iter().zip(&kept.u) {
                        assert_eq!(bits(a), bits(b));
                    }
                    assert_eq!(fresh.q_points, kept.q_points);
                    assert_eq!(fresh.bare_heads, kept.bare_heads);
                    assert_eq!(fresh.frequencies, kept.frequencies);
                }
            });
        }
    }
}

struct Fixture {
    sys: System,
}
impl Fixture {
    fn input<'a>(&'a self, potentials: &'a [SpeciesPotential<'a>]) -> StartInput<'a> {
        StartInput {
            cell: &self.sys.cell,
            atoms: &self.sys.atoms,
            potentials,
            options: &self.sys.options,
        }
    }
    fn subspace(&self, opts: &SubspaceOptions) -> (CorrelatedSubspace, Vec<Vec<f64>>) {
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &self.sys.p,
        }];
        let res = subspace_with(
            self.input(&potentials),
            std::slice::from_ref(&self.sys.density),
            opts,
            &refscf::metric::Serial,
        )
        .unwrap();
        let eig = res.channels[0].eigenvalues.clone();
        (res.correlated_subspace("test".into()).unwrap(), eig)
    }
    fn crpa<K: dft_mpi::Collective>(
        &self,
        opts: &CrpaOptions,
        sub: &CorrelatedSubspace,
        eig: &[Vec<f64>],
        comm: &K,
    ) -> Result<CrpaResult, ScfError> {
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &self.sys.p,
        }];
        crpa_with(
            self.input(&potentials),
            std::slice::from_ref(&self.sys.density),
            opts,
            sub,
            Some(eig),
            comm,
        )
    }
}

fn max_rel(a: &ComplexMatrix, b: &ComplexMatrix) -> f64 {
    let scale = b.as_slice().iter().map(|z| z.norm()).fold(0., f64::max);
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max)
        / scale
}
fn bits(m: &ComplexMatrix) -> Vec<u64> {
    m.as_slice()
        .iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}
fn report(tag: &str, r: &CrpaResult) {
    let ev = |x: f64| dft_units::from_hartree(x, dft_units::EnergyUnit::ElectronVolt);
    let (v, u) = (&r.v_reductions, &r.u_reductions[0]);
    println!(
        "{tag}: scheme {} q0 {} N_orb {} bands {} | V: U {:.6} U' {:.6} J {:.6} UU {:.6} JJ {:.6} eV | U(0): U {:.6} U' {:.6} J {:.6} UU {:.6} JJ {:.6} eV | kept {} removed {} dropped {} | Loewner V-U {:.2e} | M0 {:.1e} sym V {:.1e}/{:.1e} U {:.1e}/{:.1e} | pivot {:.4}",
        r.scheme.name(),
        r.q0.name(),
        r.n_orb,
        r.bands,
        ev(v.u),
        ev(v.u_prime.unwrap_or(f64::NAN)),
        ev(v.j.unwrap_or(f64::NAN)),
        ev(v.hubbard_u),
        ev(v.hubbard_j.unwrap_or(f64::NAN)),
        ev(u.u),
        ev(u.u_prime.unwrap_or(f64::NAN)),
        ev(u.j.unwrap_or(f64::NAN)),
        ev(u.hubbard_u),
        ev(u.hubbard_j.unwrap_or(f64::NAN)),
        r.weights.kept,
        r.weights.removed,
        r.weights.dropped,
        r.loewner_v_u,
        r.m0_defect,
        r.v_symmetry.0,
        r.v_symmetry.1,
        r.u_symmetry.0,
        r.u_symmetry.1,
        r.min_pivot
    );
}

#[test]
fn isolated_manifold_schemes_limits_and_order() {
    let fx = Fixture {
        sys: build_system(),
    };
    // One s function on the lowest band of a Fermi-Dirac ground state: an
    // isolated target (p = 1 inside) crossing the Fermi level; its
    // intraband k -> k+q transitions are the constrained ones.
    let mut so = SubspaceOptions::new([2, 2, 2], selector(&["s"]));
    so.bands = Some(12);
    so.window = BandWindow::BandRange { first: 0, last: 0 };
    so.occupations = SubspaceOccupations::FermiDirac { theta_ha: 0.05 };
    let (sub, eig) = fx.subspace(&so);
    let serial = refscf::metric::Serial;
    let mut opts = CrpaOptions::new(2.0);
    opts.band_block = 5;
    let weighted = fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    report("isolated s (Fermi-Dirac)", &weighted);
    opts.scheme = Scheme::Band;
    let band = fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    report("isolated s (Fermi-Dirac)", &band);
    opts.scheme = Scheme::None;
    let full = fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    report("isolated s (Fermi-Dirac)", &full);
    let d = max_rel(&weighted.u[0], &band.u[0]);
    println!("weighted vs band: {d:.2e}");
    assert!(d < 1e-12);
    assert_eq!(bits(&weighted.v), bits(&band.v));
    assert_eq!(bits(&weighted.v), bits(&full.v));
    for r in [&weighted, &band, &full] {
        assert!(r.m0_defect < 1e-10, "M0 {}", r.m0_defect);
        assert!(
            r.v_symmetry.0 < 1e-12 && r.v_symmetry.1 < 1e-12,
            "{:?}",
            r.v_symmetry
        );
        assert!(
            r.u_symmetry.0 < 1e-12 && r.u_symmetry.1 < 1e-12,
            "{:?}",
            r.u_symmetry
        );
        assert!(r.loewner_v_u >= -1e-12);
        assert!(r.min_pivot >= 1. - 1e-12);
    }
    let order = loewner_margin(&weighted.u[0], &full.u[0]).unwrap();
    println!("Loewner U_r - U_full: {order:.3e}");
    assert!(order >= -1e-12);
    assert!(band.weights.removed > 0 && full.weights.removed == 0);
    assert!(loewner_margin(&band.u[0], &full.u[0]).unwrap() >= -1e-12);
    // V is the same tensor for every q0 scheme up to the head; the Madelung
    // head is larger than the mini-zone head (point-sampled cells, ADR 0063).
    let heads: Vec<f64> = weighted.bare_heads.iter().map(|h| h.1).collect();
    println!("bare heads (madelung, mini-bz, sphere) {heads:?} Ha");
    assert!(heads[0] > heads[1]);
}

#[test]
fn entangled_window_grid_and_rank_counts() {
    let fx = Fixture {
        sys: build_system(),
    };
    let mut so = SubspaceOptions::new([2, 2, 2], selector(&["sp3"]));
    so.bands = Some(12);
    so.window = BandWindow::BandRange { first: 0, last: 7 };
    let (sub, eig) = fx.subspace(&so);
    let serial = refscf::metric::Serial;
    let mut opts = CrpaOptions::new(2.0);
    opts.band_block = 3;
    let stat = fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    report("entangled sp3 static", &stat);
    opts.frequencies = CrpaFrequencies::Grid {
        points: 6,
        omega0_hartree: None,
    };
    let grid = fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    assert_eq!(
        bits(&grid.u[0]),
        bits(&stat.u[0]),
        "static entry = w = 0 node"
    );
    let uu: Vec<f64> = grid.u_reductions.iter().map(|r| r.hubbard_u).collect();
    println!(
        "U(i w): w {:?} Ha, UU {uu:?} Ha, V UU {} Ha, Loewner over the grid {:.2e}",
        grid.frequencies,
        grid.v_reductions.hubbard_u,
        grid.loewner_frequency.unwrap()
    );
    assert!(grid.loewner_frequency.unwrap() >= -1e-12);
    assert!(uu.windows(2).all(|w| w[1] >= w[0] - 1e-14));
    assert!(*uu.last().unwrap() <= grid.v_reductions.hubbard_u + 1e-14);
    // MPI: np = 1 bit-identical; np = 2, 3 within 1e-12 relative.
    let one = dft_mpi::simulate(1, |comm| fx.crpa(&opts, &sub, &eig, comm).unwrap());
    for w in 0..grid.u.len() {
        assert_eq!(bits(&one[0].u[w]), bits(&grid.u[w]));
    }
    assert_eq!(bits(&one[0].v), bits(&grid.v));
    for np in [2, 3] {
        let many = dft_mpi::simulate(np, |comm| fx.crpa(&opts, &sub, &eig, comm).unwrap());
        for r in &many {
            for w in 0..grid.u.len() {
                let d = max_rel(&r.u[w], &grid.u[w]);
                assert!(d < 1e-12, "np {np}: {d:e}");
            }
            assert!(max_rel(&r.v, &grid.v) < 1e-12);
        }
        assert_eq!(
            bits(&many[0].u[0]),
            bits(&many[np - 1].u[0]),
            "replicated bits"
        );
    }
}

#[test]
fn metal_fixture_guard_and_band_check() {
    let fx = Fixture {
        sys: build_system(),
    };
    let serial = refscf::metric::Serial;
    // Fermi-Dirac ground state, isolated one-band target (the s band).
    let mut so = SubspaceOptions::new([2, 2, 2], selector(&["s"]));
    so.bands = Some(12);
    so.window = BandWindow::BandRange { first: 0, last: 0 };
    so.occupations = SubspaceOccupations::FermiDirac { theta_ha: 0.05 };
    let (sub, eig) = fx.subspace(&so);
    let mut opts = CrpaOptions::new(2.0);
    opts.scheme = Scheme::Band;
    let metal = fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    report("Fermi-Dirac s target", &metal);
    assert!(metal.loewner_v_u >= -1e-12);
    // A floor above every transition: pairs with a state outside the
    // isolated target (1 - p_n p_m = 1) are never rejected for a small D.
    opts.scheme = Scheme::Weighted;
    opts.gap_floor_hartree = 50.;
    fx.crpa(&opts, &sub, &eig, &serial).unwrap();
    // The guard rejects a column whose two states both carry target weight
    // below the gap floor (an entangled metallic target: sp3 on bands 1-8 of
    // the Fermi-Dirac state, forced by the same floor).
    let mut entangled = SubspaceOptions::new([2, 2, 2], selector(&["sp3"]));
    entangled.bands = Some(12);
    entangled.window = BandWindow::BandRange { first: 0, last: 7 };
    entangled.occupations = SubspaceOccupations::FermiDirac { theta_ha: 0.05 };
    let (esub, eeig) = fx.subspace(&entangled);
    opts.fermi_dirac_theta_hartree = Some(0.05);
    let e = fx
        .crpa(&opts, &esub, &eeig, &serial)
        .unwrap_err()
        .to_string();
    println!("guard: {e}");
    assert!(e.contains("constrained-gap guard"), "{e}");
    opts.gap_floor_hartree = 1e-6;
    fx.crpa(&opts, &esub, &eeig, &serial).unwrap();
    // Eigenvalues of another solve reject (gauge consistency).
    let mut other = eig.clone();
    other[1][0] += 1e-15;
    let e = fx
        .crpa(&opts, &sub, &other, &serial)
        .unwrap_err()
        .to_string();
    assert!(e.contains("differ from those of the subspace"), "{e}");
    // Spin densities reject in slice 1.
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &fx.sys.p,
    }];
    let two = [fx.sys.density.clone(), fx.sys.density.clone()];
    assert!(crpa_with(fx.input(&potentials), &two, &opts, &sub, None, &serial).is_err());
}

/// Two atoms on a body-centred arrangement of a cubic cell (one s function
/// each): the folded s bands are degenerate in pairs at most mesh points.
fn paired_system(perturbation: f64) -> System {
    let cell = Cell::from_user_rows_bohr([[6.0, 0., 0.], [0., 6.0, 0.], [0., 0., 6.0]]).unwrap();
    let mut sys = build_system_in(
        cell,
        vec![
            Atom::new("Xx", [0., 0., 0.]),
            Atom::new("Xx", [0.5, 0.5, 0.5]),
        ],
    );
    // Roundoff-level change of the density: what differs between real MPI
    // rank counts upstream of the response (SCF energies agree to ~1e-14).
    // Simulated ranks on a fixed density reproduce the Hamiltonian bits
    // exactly and so never exposed the defect.
    for (i, v) in sys.density.iter_mut().enumerate() {
        *v *= 1. + perturbation * (0.7 * i as f64).sin();
    }
    sys
}

/// `baandi crpa` order: subspace, then crpa, both on `comm`.
fn subspace_crpa<K: dft_mpi::Collective>(
    sys: &System,
    last: usize,
    comm: &K,
) -> Result<CrpaResult, ScfError> {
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
    let mut so = SubspaceOptions::new([2, 2, 2], selector(&["s"]));
    so.bands = Some(12);
    so.window = BandWindow::BandRange { first: 0, last };
    let density = std::slice::from_ref(&sys.density);
    let res = subspace_with(input(), density, &so, comm)?;
    let eig = res.channels[0].eigenvalues.clone();
    let sub = res.correlated_subspace("test".into()).unwrap();
    let mut opts = CrpaOptions::new(2.0);
    opts.band_block = 3;
    crpa_with(input(), density, &opts, &sub, Some(&eig), comm)
}

/// MPI rank-count defect (dev08 2026-11-29, Si sp3 `band_range = [1, 12]`:
/// np = 2, 3, 4, 8 differed from np = 1 by ~1e-3 relative). A window that
/// splits a degenerate group makes the gauge depend on the eigensolver's
/// basis inside the group, which changes under roundoff of H. Before the
/// fix, window bands 1-3 here (splits the band 3/4 pair) moved V by 9.9e-4
/// and 2.1e-4 relative for density changes of 1e-15 and 1e-14 (bands 1-5:
/// 2.3e-4); it is now rejected. Whole-group windows are roundoff-stable,
/// and the complete pipeline (subspace and crpa both collective, as
/// `baandi crpa` runs them) agrees across simulated rank counts.
#[test]
fn degenerate_window_cut_rejected_and_rank_counts_agree() {
    let serial = refscf::metric::Serial;
    let base = paired_system(0.);
    // Cut windows: rejected by the subspace (old code: accepted).
    for last in [2, 4] {
        let e = subspace_crpa(&base, last, &serial).unwrap_err().to_string();
        println!("bands 1-{}: {e}", last + 1);
        assert!(e.contains("splits a degenerate group"), "{e}");
    }
    // A window reaching the highest solved band: the subspace cannot check
    // the band above it, crpa rejects it.
    let e = subspace_crpa(&base, 11, &serial).unwrap_err().to_string();
    assert!(e.contains("highest solved band"), "{e}");
    // Whole groups: roundoff-stable.
    let reference = subspace_crpa(&base, 1, &serial).unwrap();
    report("paired s, whole groups", &reference);
    for eps in [1e-15, 1e-14] {
        let r = subspace_crpa(&paired_system(eps), 1, &serial).unwrap();
        let (dv, du) = (
            max_rel(&r.v, &reference.v),
            max_rel(&r.u[0], &reference.u[0]),
        );
        println!("density x (1 + {eps:e} sin): V {dv:.2e}, U {du:.2e}");
        assert!(dv < 1e-12 && du < 1e-12);
    }
    // Complete pipeline on simulated ranks.
    let one = dft_mpi::simulate(1, |comm| subspace_crpa(&base, 1, comm).unwrap());
    assert_eq!(bits(&one[0].v), bits(&reference.v));
    assert_eq!(bits(&one[0].u[0]), bits(&reference.u[0]));
    for np in [2, 3, 4] {
        let many = dft_mpi::simulate(np, |comm| subspace_crpa(&base, 1, comm).unwrap());
        for r in &many {
            let (dv, du) = (
                max_rel(&r.v, &reference.v),
                max_rel(&r.u[0], &reference.u[0]),
            );
            println!("np {np}: V {dv:.2e}, U {du:.2e}");
            assert!(dv < 1e-12 && du < 1e-12, "np {np}: V {dv:e} U {du:e}");
        }
        assert_eq!(bits(&many[0].v), bits(&many[np - 1].v), "replicated bits");
    }
}

fn perturbed(mut sys: System, eps: f64) -> System {
    for (i, v) in sys.density.iter_mut().enumerate() {
        *v *= 1. + eps * (0.7 * i as f64).sin();
    }
    sys
}

/// Subspace (window bands 1..=last+1, s functions, 12 bands) and crpa on
/// `comm`; `occupations` may rewrite the handoff occupations from the
/// eigenvalues before the handoff is built; `tune` adjusts the crpa
/// options (the subspace Fermi-Dirac width is passed by default).
fn subspace_crpa_occ<K: dft_mpi::Collective>(
    sys: &System,
    last: usize,
    fermi_dirac: Option<f64>,
    occupations: impl Fn(&[Vec<f64>], &mut Vec<Vec<f64>>),
    tune: impl Fn(&mut CrpaOptions),
    comm: &K,
) -> Result<CrpaResult, ScfError> {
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
    let mut so = SubspaceOptions::new([2, 2, 2], selector(&["s"]));
    so.bands = Some(12);
    so.window = BandWindow::BandRange { first: 0, last };
    if let Some(theta_ha) = fermi_dirac {
        so.occupations = SubspaceOccupations::FermiDirac { theta_ha };
    }
    let density = std::slice::from_ref(&sys.density);
    let mut res = subspace_with(input(), density, &so, comm)?;
    let eig = res.channels[0].eigenvalues.clone();
    occupations(&eig, &mut res.channels[0].occupations);
    let sub = res.correlated_subspace("test".into()).unwrap();
    let mut opts = CrpaOptions::new(2.0);
    opts.band_block = 3;
    opts.fermi_dirac_theta_hartree = fermi_dirac;
    tune(&mut opts);
    crpa_with(input(), density, &opts, &sub, Some(&eig), comm)
}

/// dev08 2026-11-30 (SrVO3 t2g, FD 0.0025 Ha): the constrained-gap guard
/// rejected "transition k 0 -> k+q 0 (q 0), bands 24 -> 25, c (f_n - f_m) =
/// 1.36e-12, D = -1.29e-7 Ha": an EMPTY near-degenerate pair outside the
/// target whose Fermi-Dirac tails differ (and, on a reduced Mac run, the
/// same across symmetry-equivalent k: "k 18 -> k+q 1, bands 24 -> 24,
/// D = -2.86e-7 Ha"). Occupations stay as delivered; for |D| below the
/// degeneracy tolerance the transition weight takes the degenerate limit
/// `(f_n - f_m) / D -> df/de = -f (1 - f) / theta` at the mean (f the mean
/// of the pair's fractions), and the guard rejects only pairs whose two
/// states both carry target weight.
///
/// Synthetic reproduction: the paired fixture with Fermi-Dirac occupations
/// f(e) = 1 / (1 + exp((e - mu) / theta)) of its own eigenvalues (theta 0.05
/// Ha, mu 0.04 Ha between bands 2 and 3), and the second member of every
/// degenerate pair above mu scaled by (1 - 1e-4) (within k), or every state
/// above mu at one of three symmetry-equivalent k (across k). Old code:
/// "constrained-gap guard: transition k 0 -> k+q 0 (q index 0), bands 4 -> 5,
/// c (f_n - f_m) = 8.321e-8, D = -5.940e-15 Ha" (within k) and "k 1 -> k+q 2
/// (q index 3), bands 3 -> 3, 5.402e-9, D = 7.8e-16 Ha" (across k). Now both
/// run; V is bit-identical to the unsplit run and U within 1e-6. Without the
/// width such pairs reject. (The forced-floor guard check on an entangled
/// target is in `metal_fixture_guard_and_band_check`.)
#[test]
fn degenerate_group_occupations_pass_the_guard() {
    let serial = refscf::metric::Serial;
    let sys = paired_system(0.);
    let (theta, mu) = (0.05, 0.04);
    let fd_width = |o: &mut CrpaOptions| o.fermi_dirac_theta_hartree = Some(theta);
    let fd = |split: f64| {
        move |eig: &[Vec<f64>], occ: &mut Vec<Vec<f64>>| {
            for (e, f) in eig.iter().zip(occ.iter_mut()) {
                for b in 0..e.len() {
                    f[b] = 1. / (1. + ((e[b] - mu) / theta).exp());
                    if b > 0 && e[b] > mu && e[b] - e[b - 1] < 1e-6 {
                        f[b] = f[b - 1] * (1. - split);
                    }
                }
            }
        }
    };
    // Across k: the tails of every state above mu at k index 2 (equivalent
    // to k index 1 by symmetry) scaled by (1 - 1e-4), as SCF noise splits
    // symmetry copies (Mac SrVO3 40 Ry: "k 18 -> k+q 1, bands 24 -> 24,
    // D = -2.86e-7 Ha" with per-k averaging only).
    let cross = move |eig: &[Vec<f64>], occ: &mut Vec<Vec<f64>>| {
        fd(0.)(eig, occ);
        for (e, f) in eig[2].iter().zip(occ[2].iter_mut()) {
            if *e > mu {
                *f *= 1. - 1e-4;
            }
        }
    };
    let rc = subspace_crpa_occ(&sys, 1, None, cross, fd_width, &serial)
        .unwrap_or_else(|e| panic!("split FD tails across k: {e}"));
    let r = subspace_crpa_occ(&sys, 1, None, fd(1e-4), fd_width, &serial)
        .unwrap_or_else(|e| panic!("split FD pair: {e}"));
    report("paired s, FD tails split in degenerate pairs", &r);
    assert_eq!(bits(&rc.v), bits(&r.v));
    let plain = subspace_crpa_occ(&sys, 1, None, fd(0.), fd_width, &serial).unwrap();
    let (dv, du) = (max_rel(&r.v, &plain.v), max_rel(&r.u[0], &plain.u[0]));
    println!("split vs unsplit: V {dv:.2e}, U {du:.2e}");
    assert_eq!(bits(&r.v), bits(&plain.v));
    assert!(du < 1e-6, "{du:e}");
    // Without the Fermi-Dirac width the fractional near-degenerate pairs
    // cannot take the limit and reject.
    let e = subspace_crpa_occ(&sys, 1, None, fd(1e-4), |_| {}, &serial)
        .unwrap_err()
        .to_string();
    assert!(e.contains("need the Fermi-Dirac width"), "{e}");
    // Smooth switch: moving the degeneracy tolerance across pairs moves them
    // between the explicit quotient and the limit form, O((D/theta)^2) each.
    for t in [3e-6, 1e-5, 1e-4, 1e-3] {
        let r = subspace_crpa_occ(
            &sys,
            1,
            None,
            fd(0.),
            |o: &mut CrpaOptions| {
                fd_width(o);
                o.degeneracy_tolerance_hartree = t;
            },
            &serial,
        )
        .unwrap();
        let du = max_rel(&r.u[0], &plain.u[0]);
        println!(
            "tolerance {t:e}: limit columns {} (default {}), U vs default {du:.2e}",
            r.weights.limit, plain.weights.limit
        );
        assert!(du < 1e-10, "{du:e}");
    }
}

/// dev08 2026-11-30 (SrVO3 t2g): kept/removed transition counts depended on
/// the rank count (np 1: 55243/161, np 4: 55302/102, total 55404): on an
/// isolated target p = 1 only up to roundoff, so `1 - p_n p_m` fell on
/// either side of 0. Factors at or below `CONSTRAINT_ZERO` are now exact
/// zeros. Isolated s target crossing the Fermi level (FD 0.05 Ha), density
/// changed at roundoff level (what differs between real rank counts) and
/// simulated np = 1..4: every count identical, tensors within 1e-12.
/// Before the fix (kept/removed): 3809/19 unperturbed, 3812/16, 3814/14,
/// 3806/22, 3818/10 at eps = 1e-15, 3e-15, 1e-14, 3e-14 (total 3828, the
/// dev08 signature); now 3800/28 for every eps and rank count.
#[test]
fn transition_classification_is_rank_count_independent() {
    let keep = |_: &[Vec<f64>], _: &mut Vec<Vec<f64>>| {};
    let serial = refscf::metric::Serial;
    let reference =
        subspace_crpa_occ(&build_system(), 0, Some(0.05), keep, |_| {}, &serial).unwrap();
    let counts = |r: &CrpaResult| {
        (
            r.weights.kept,
            r.weights.removed,
            r.weights.dropped,
            r.q_points
                .iter()
                .map(|q| (q.weights.kept, q.weights.removed, q.weights.dropped))
                .collect::<Vec<_>>(),
        )
    };
    println!(
        "reference kept {} removed {} dropped {}",
        reference.weights.kept, reference.weights.removed, reference.weights.dropped
    );
    assert!(reference.weights.removed > 0);
    let mut differing = 0;
    for eps in [1e-15, 3e-15, 1e-14, 3e-14] {
        let sys = perturbed(build_system(), eps);
        for np in [1, 2, 3, 4] {
            let runs = dft_mpi::simulate(np, |comm| {
                subspace_crpa_occ(&sys, 0, Some(0.05), keep, |_| {}, comm).unwrap()
            });
            for r in &runs {
                if counts(r) != counts(&reference) {
                    differing += 1;
                    println!(
                        "eps {eps:e} np {np}: kept {} removed {} dropped {}",
                        r.weights.kept, r.weights.removed, r.weights.dropped
                    );
                }
                let (dv, du) = (
                    max_rel(&r.v, &reference.v),
                    max_rel(&r.u[0], &reference.u[0]),
                );
                assert!(
                    dv < 1e-12 && du < 1e-12,
                    "eps {eps:e} np {np}: {dv:e} {du:e}"
                );
            }
        }
    }
    assert_eq!(
        differing, 0,
        "classification changed with roundoff or ranks"
    );
}
