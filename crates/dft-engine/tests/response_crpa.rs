//! R4B-CRPA slice 1 engine gates (design `docs/roadmap/crpa-r4-design.md`
//! section 6, ADR 0062) on the synthetic s+p ion in a skewed cell (never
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
//!   defect of 2026-11-29, ADR 0062 amendment);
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
    // head is larger than the mini-zone head (point-sampled cells, ADR 0062).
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
    // The guard rejects a column with weight > 1e-12 below the gap floor
    // (an entangled metal; forced here by a floor above every transition).
    opts.scheme = Scheme::Weighted;
    opts.gap_floor_hartree = 50.;
    let e = fx.crpa(&opts, &sub, &eig, &serial).unwrap_err().to_string();
    println!("guard: {e}");
    assert!(e.contains("constrained-gap guard"), "{e}");
    // Eigenvalues of another solve reject (gauge consistency).
    opts.gap_floor_hartree = 1e-6;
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
