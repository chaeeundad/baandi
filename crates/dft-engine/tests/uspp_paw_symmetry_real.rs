//! Spec `docs/roadmap/uspp-paw-symmetry-spec.md` section 10.4: real-file
//! USPP/PAW crystal-symmetry oracle harness (BAANDI symmetry on against the
//! BAANDI full-mesh symmetry-off run, same files, cutoffs, FFT grid, bands,
//! threshold and start).
//!
//! Prepared, not run by default: `#[ignore]`, and it needs real UPF files that
//! are never committed. Launch only with owner approval (dev08), release mode:
//!
//! ```text
//! BAANDI_SYM_REAL_UPF_DIR=<dir with the GBRV and PSlibrary files of
//!   tests/reference/uspp-paw/s4c-oracles-2026-12-08/dev08/upf.sha256> \
//! BAANDI_SYM_REAL_CASES=uspp-si,paw-si,uspp-mgo,paw-mgo,uspp-gan,paw-gan \
//! BAANDI_SYM_REAL_OUT=<results.jsonl> \
//! cargo test --release -p dft-engine --test uspp_paw_symmetry_real -- \
//!   --ignored --nocapture --test-threads=1
//! ```
//!
//! Limits of the comparison (spec section 10.4):
//! - single grid only (`ecutrho = 4 ecutwfc`): the dual grid is still
//!   rejected with symmetry, so the wavefunction cutoff is the S4c density
//!   cutoff / 4 (higher than S4c's ecutwfc, same density cutoff);
//! - ideal (undisplaced) S4c structures, unpolarized, fixed occupations, PBE
//!   from the files; Fe (collinear spin) is excluded;
//! - the gate is BAANDI against BAANDI: |dE| <= 1e-10 Ha. The matched QE
//!   decks (`tools/mk_sym_decks.py`) give QE's own symmetry-on against nosym
//!   difference and BAANDI - QE as information only (the PBE PAW one-centre
//!   offset, DEF-BAANDI-003, stays).

use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential,
    refscf::{k_driver, metric::Serial, profile::Profile, symmetry::Prepared},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints};
use std::time::Instant;

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529177210903;

struct Case {
    name: &'static str,
    rows: [[f64; 3]; 3],
    atoms: Vec<(&'static str, [f64; 3])>,
    files: Vec<(&'static str, &'static str)>,
    /// S4c dense cutoff (Ry); the single-grid run uses ecutwfc = this / 4.
    ecutrho_ry: f64,
    electrons: usize,
}

fn fcc(a: f64) -> [[f64; 3]; 3] {
    [
        [0., a / 2., a / 2.],
        [a / 2., 0., a / 2.],
        [a / 2., a / 2., 0.],
    ]
}

fn wurtzite(a: f64, c: f64) -> [[f64; 3]; 3] {
    [
        [a, 0., 0.],
        [-a / 2., a * 3f64.sqrt() / 2., 0.],
        [0., 0., c],
    ]
}

fn case(name: &str) -> Option<Case> {
    let si = fcc(10.2612128567);
    let mgo = fcc(4.212 * BOHR_PER_ANGSTROM);
    let gan = wurtzite(3.189 * BOHR_PER_ANGSTROM, 5.185 * BOHR_PER_ANGSTROM);
    let u = 0.377;
    let gan_atoms = vec![
        ("Ga", [1. / 3., 2. / 3., 0.]),
        ("Ga", [2. / 3., 1. / 3., 0.5]),
        ("N", [1. / 3., 2. / 3., u]),
        ("N", [2. / 3., 1. / 3., 0.5 + u]),
    ];
    Some(match name {
        "uspp-si" => Case {
            name: "uspp-si",
            rows: si,
            atoms: vec![("Si", [0.; 3]), ("Si", [0.25; 3])],
            files: vec![("Si", "si_pbe_v1.uspp.F.UPF")],
            ecutrho_ry: 320.,
            electrons: 8,
        },
        "paw-si" => Case {
            name: "paw-si",
            rows: si,
            atoms: vec![("Si", [0.; 3]), ("Si", [0.25; 3])],
            files: vec![("Si", "Si.pbe-n-kjpaw_psl.1.0.0.UPF")],
            ecutrho_ry: 360.,
            electrons: 8,
        },
        "uspp-mgo" => Case {
            name: "uspp-mgo",
            rows: mgo,
            atoms: vec![("Mg", [0.; 3]), ("O", [0.5; 3])],
            files: vec![
                ("Mg", "mg_pbe_v1.4.uspp.F.UPF"),
                ("O", "o_pbe_v1.2.uspp.F.UPF"),
            ],
            ecutrho_ry: 400.,
            electrons: 16,
        },
        "paw-mgo" => Case {
            name: "paw-mgo",
            rows: mgo,
            atoms: vec![("Mg", [0.; 3]), ("O", [0.5; 3])],
            files: vec![
                ("Mg", "Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF"),
                ("O", "O.pbe-n-kjpaw_psl.1.0.0.UPF"),
            ],
            ecutrho_ry: 600.,
            electrons: 16,
        },
        "uspp-gan" => Case {
            name: "uspp-gan",
            rows: gan,
            atoms: gan_atoms,
            files: vec![
                ("Ga", "ga_pbe_v1.4.uspp.F.UPF"),
                ("N", "n_pbe_v1.2.uspp.F.UPF"),
            ],
            ecutrho_ry: 320.,
            electrons: 48,
        },
        "paw-gan" => Case {
            name: "paw-gan",
            rows: gan,
            atoms: gan_atoms,
            files: vec![
                ("Ga", "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF"),
                ("N", "N.pbe-n-kjpaw_psl.1.0.0.UPF"),
            ],
            ecutrho_ry: 400.,
            electrons: 36,
        },
        // P1 parity (follow-up of spec 10.2 on real files): three Si atoms on
        // general positions of a cubic cell, |G| = 1 asserted by the test.
        // The unshifted 2x2x2 mesh holds only time-reversal-invariant points,
        // so both arms use all 8 k. Lower cutoff than the S4c cases: this is
        // a within-code parity check, the gate is unchanged.
        "uspp-si-p1" => Case {
            name: "uspp-si-p1",
            rows: cubic(SI3_A),
            atoms: si3_p1(),
            files: vec![("Si", "si_pbe_v1.uspp.F.UPF")],
            ecutrho_ry: 160.,
            electrons: 12,
        },
        "paw-si-p1" => Case {
            name: "paw-si-p1",
            rows: cubic(SI3_A),
            atoms: si3_p1(),
            files: vec![("Si", "Si.pbe-n-kjpaw_psl.1.0.0.UPF")],
            ecutrho_ry: 160.,
            electrons: 12,
        },
        _ => return None,
    })
}

/// Cubic edge (Bohr) of the three-atom Si fixtures (four primitive Si cells
/// in volume, so about the diamond density with 3 instead of 8 atoms).
const SI3_A: f64 = 10.2612128567;

fn cubic(a: f64) -> [[f64; 3]; 3] {
    [[a, 0., 0.], [0., a, 0.], [0., 0., a]]
}

/// Three Si atoms on general positions: no operation but the identity.
fn si3_p1() -> Vec<(&'static str, [f64; 3])> {
    vec![
        ("Si", [0.10, 0.20, 0.30]),
        ("Si", [0.55, 0.40, 0.15]),
        ("Si", [0.30, 0.75, 0.60]),
    ]
}

/// Conventional rock-salt MgO (8 atoms) with small chiral displacements that
/// keep only the threefold axis [111] through the origin: (x, y, z) ->
/// (z, x, y). The three face-centred Mg and the three edge-centred O each
/// form one 3-site orbit (p_x -> p_y -> p_z); one Mg and one O sit on the
/// axis. The displacements (about 0.1 Bohr) remove the fcc translations,
/// inversion and the mirrors, and keep MgO's gap (fixed occupations need an
/// insulator: a three-atom Si cell left the full mesh unconverged). The O
/// orbit comes first, so site 0 is an O atom.
fn mgo_c3() -> Vec<(&'static str, [f64; 3])> {
    let cyc = |p: [f64; 3]| [[p[0], p[1], p[2]], [p[2], p[0], p[1]], [p[1], p[2], p[0]]];
    let (d, e, f) = (-0.006, 0.012, 0.003);
    let (a, b, c) = (0.013, -0.007, 0.004);
    let (s_o, s_mg) = (-0.009, 0.011);
    let mut out = Vec::new();
    for q in cyc([0.5 + d, e, f]) {
        out.push(("O", q));
    }
    out.push(("O", [0.5 + s_o; 3]));
    for q in cyc([0.5 + a, 0.5 + b, c]) {
        out.push(("Mg", q));
    }
    out.push(("Mg", [s_mg; 3]));
    out
}

/// Conventional MgO edge (Bohr), the S4c lattice constant.
const MGO_A: f64 = 4.212 * BOHR_PER_ANGSTROM;

#[test]
#[ignore = "real UPF files and owner approval needed; spec section 10.4"]
fn real_upf_symmetry_matches_full_mesh() {
    let dir = std::env::var("BAANDI_SYM_REAL_UPF_DIR").expect("BAANDI_SYM_REAL_UPF_DIR");
    let names = std::env::var("BAANDI_SYM_REAL_CASES")
        .unwrap_or_else(|_| "uspp-si,paw-si,uspp-mgo,paw-mgo,uspp-gan,paw-gan".into());
    let out = std::env::var("BAANDI_SYM_REAL_OUT").ok();
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let c = case(name).unwrap_or_else(|| panic!("unknown case {name}"));
        let cell = Cell::from_user_rows_bohr(c.rows).unwrap();
        let atoms: Vec<Atom> = c.atoms.iter().map(|(s, f)| Atom::new(*s, *f)).collect();
        let pps: Vec<_> = c
            .files
            .iter()
            .map(|(_, f)| {
                let t = std::fs::read_to_string(format!("{dir}/{f}"))
                    .unwrap_or_else(|e| panic!("{f}: {e}"));
                dft_upf::parse_upf_any_class(&t).unwrap_or_else(|e| panic!("{f}: {e:?}"))
            })
            .collect();
        let species: Vec<SpeciesPotential> = c
            .files
            .iter()
            .zip(&pps)
            .map(|((label, _), p)| SpeciesPotential {
                label,
                potential: p,
            })
            .collect();
        let ecutwfc_ha = c.ecutrho_ry / 8.;
        let bands = c.electrons / 2 + 4;
        let full = kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
        let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
        let profile = Profile {
            threshold_ry: 1e-12,
            ..Profile::default()
        };
        let base0 = ScfOptions {
            cutoff_hartree: ecutwfc_ha,
            density_cutoff_hartree: Some(4. * ecutwfc_ha),
            bands: Some(bands),
            functional: Functional::Pbe,
            gamma_real: GammaReal::Off,
            max_iterations: 200,
            ..Default::default()
        };
        let run_sym = |base: &ScfOptions| {
            let o = ScfOptions {
                crystal_density_group: true,
                ..base.clone()
            };
            k_driver::run_prepared_with(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &o,
                },
                profile,
                &prepared,
                &Serial,
            )
        };
        let t0 = Instant::now();
        let probe = run_sym(&base0).unwrap_or_else(|e| panic!("{name} symmetry run: {e}"));
        let grid = probe
            .outcome
            .result
            .uspp_report()
            .expect("USPP report")
            .dense_grid;
        let base = ScfOptions {
            grid_override: Some(grid),
            ..base0
        };
        let sym = run_sym(&base).unwrap_or_else(|e| panic!("{name} symmetry run: {e}"));
        let t_sym = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let off = k_driver::run_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &base,
            },
            profile,
            &full,
            &Serial,
        )
        .unwrap_or_else(|e| panic!("{name} full mesh: {e}"));
        let t_off = t1.elapsed().as_secs_f64();
        let (rs, ro) = (&sym.outcome.result, &off.outcome.result);
        let (es, eo) = (rs.energy.total_hartree(), ro.energy.total_hartree());
        let (as_, ao) = (
            rs.uspp_report().unwrap().augmentation_charge,
            ro.uspp_report().unwrap().augmentation_charge,
        );
        let de = (es - eo).abs();
        let line = format!(
            "{{\"case\":\"{name}\",\"ecutwfc_ry\":{},\"ecutrho_ry\":{},\"grid\":[{},{},{}],\"bands\":{bands},\"k_sym\":{},\"k_full\":{},\"group_order\":{},\"converged\":[{},{}],\"e_sym_ha\":{es:.13},\"e_full_ha\":{eo:.13},\"abs_de_ha\":{de:.3e},\"aug_sym\":{as_:.12},\"aug_full\":{ao:.12},\"wall_sym_s\":{t_sym:.1},\"wall_full_s\":{t_off:.1}}}",
            2. * ecutwfc_ha,
            c.ecutrho_ry,
            grid[0],
            grid[1],
            grid[2],
            prepared.points().len(),
            full.len(),
            prepared.operations(true).len(),
            sym.outcome.converged,
            off.outcome.converged,
        );
        println!("{line}");
        lines.push(line);
        if c.name.ends_with("-p1") {
            assert_eq!(
                prepared.operations(true).len(),
                1,
                "{name}: fixture is not P1"
            );
        }
        if !(sym.outcome.converged && off.outcome.converged && de <= 1e-10) {
            failures.push(format!("{}: |dE| {de:e}", c.name));
        }
    }
    if let Some(path) = out {
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Three-site C3 p-channel negative control on real files (the closed-form
/// fixture recorded as an option in spec section 10.3). Two-site fixtures
/// and groups of involutions only test the sign of each Wigner-D block: a
/// transposed D is hidden by the group sum there. A threefold orbit
/// (x, y, z) -> (z, x, y) has 3-cycle site permutations and maps
/// p_x -> p_y -> p_z, so it tests the direction of the rotation. Fixture:
/// [`mgo_c3`].
///
/// Gate (frozen criteria, unchanged): the production symmetry run matches the
/// full mesh, both converged and |dE| <= 1e-10 Ha; the transposed-D and
/// identity-atom-map controls miss it by more than 1e-6 Ha. Before any SCF,
/// on the detected group and the file's own projector channels: a diagonal
/// seed on one p component of site 0 gives a maximum block difference of
/// exactly 1/3 between the production symmetrizer and either control.
///
/// ```text
/// BAANDI_SYM_REAL_UPF_DIR=<dir> BAANDI_SYM_REAL_C3_KINDS=uspp,paw \
/// cargo test --release -p dft-engine --test uspp_paw_symmetry_real -- \
///   --ignored --nocapture --test-threads=1 real_upf_c3_p_channel_negative_control
/// ```
#[test]
#[ignore = "real UPF files needed; spec section 10.3 (C3 option)"]
fn real_upf_c3_p_channel_negative_control() {
    use dft_engine::refscf::uspp::becsum_symmetry_control::{Control, with};
    use dft_physics::uspp::symmetry::BecsumSymmetrizer;
    let dir = std::env::var("BAANDI_SYM_REAL_UPF_DIR").expect("BAANDI_SYM_REAL_UPF_DIR");
    let kinds = std::env::var("BAANDI_SYM_REAL_C3_KINDS").unwrap_or_else(|_| "uspp,paw".into());
    let mut failures = Vec::new();
    for kind in kinds.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let files = match kind {
            "uspp" => [
                ("Mg", "mg_pbe_v1.4.uspp.F.UPF"),
                ("O", "o_pbe_v1.2.uspp.F.UPF"),
            ],
            "paw" => [
                ("Mg", "Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF"),
                ("O", "O.pbe-n-kjpaw_psl.1.0.0.UPF"),
            ],
            _ => panic!("unknown kind {kind}"),
        };
        let label = format!("{kind}-mgo-c3");
        let cell = Cell::from_user_rows_bohr(cubic(MGO_A)).unwrap();
        let atoms: Vec<Atom> = mgo_c3().iter().map(|(s, f)| Atom::new(*s, *f)).collect();
        let pps: Vec<_> = files
            .iter()
            .map(|(_, f)| {
                let t = std::fs::read_to_string(format!("{dir}/{f}"))
                    .unwrap_or_else(|e| panic!("{f}: {e}"));
                dft_upf::parse_upf_any_class(&t).unwrap_or_else(|e| panic!("{f}: {e:?}"))
            })
            .collect();
        let species: Vec<SpeciesPotential> = files
            .iter()
            .zip(&pps)
            .map(|((label, _), p)| SpeciesPotential {
                label,
                potential: p,
            })
            .collect();
        let full = kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
        let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
        let ops = prepared.operations(true);
        // The detected group is C3 alone: order 3, every non-identity site
        // permutation a 3-cycle.
        assert_eq!(
            ops.len(),
            3,
            "{label}: expected the C3 group, got |G| {}",
            ops.len()
        );
        // Both 3-site orbits (O: atoms 0..3, Mg: atoms 4..7) are 3-cycles
        // under the two rotations; the axis atoms 3 and 7 stay fixed.
        let cycles = ops
            .iter()
            .filter(|o| {
                let p = &o.atom_permutation;
                (0..3).all(|a| p[a] != a && p[a] < 3)
                    && (4..7).all(|a| p[a] != a && (4..7).contains(&p[a]))
                    && p[3] == 3
                    && p[7] == 7
            })
            .count();
        assert_eq!(cycles, 2, "{label}: site permutations are not 3-cycles");
        assert!(
            prepared.points().len() < full.len(),
            "{label}: fixture must reduce the mesh"
        );
        // Closed-form precheck on the file's channels.
        let ls_of = |species: &str| -> Vec<usize> {
            let i = files.iter().position(|(l, _)| *l == species).unwrap();
            pps[i].projectors().iter().map(|q| q.l()).collect()
        };
        let atom_ls: Vec<Vec<usize>> = atoms.iter().map(|a| ls_of(&a.species)).collect();
        // Site 0 is an O atom and is packed first.
        let ls = &atom_ls[0];
        let p_at = ls.iter().position(|&l| l == 1).expect("a p projector");
        let p0: usize = ls[..p_at].iter().map(|l| 2 * l + 1).sum();
        let nc: usize = ls.iter().map(|l| 2 * l + 1).sum();
        let lattice = cell.lattice_columns_bohr();
        let transposed: Vec<_> = ops
            .iter()
            .map(|o| {
                let mut o = o.clone();
                let r = o.rotation;
                // C3 rotations are unimodular with det 1: the inverse is the
                // adjugate.
                o.rotation = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        let (a, b) = ((j + 1) % 3, (j + 2) % 3);
                        let (x, y) = ((i + 1) % 3, (i + 2) % 3);
                        r[a][x] * r[b][y] - r[a][y] * r[b][x]
                    })
                });
                o
            })
            .collect();
        let identity_map: Vec<_> = ops
            .iter()
            .map(|o| {
                let mut o = o.clone();
                o.atom_permutation = (0..atoms.len()).collect();
                o
            })
            .collect();
        let good = BecsumSymmetrizer::new(&lattice, &atom_ls, ops).unwrap();
        let mut gaps = Vec::new();
        for m in 0..3 {
            let mut seed = vec![0.0; good.packed_len()];
            seed[(p0 + m) * nc + p0 + m] = 1.0;
            let sg = good.symmetrize(&seed).unwrap();
            for (name, bad_ops) in [
                ("transposed D", &transposed),
                ("identity atom map", &identity_map),
            ] {
                let bad = BecsumSymmetrizer::new(&lattice, &atom_ls, bad_ops).unwrap();
                let sb = bad.symmetrize(&seed).unwrap();
                let gap = sg
                    .iter()
                    .zip(&sb)
                    .fold(0.0_f64, |g, (x, y)| g.max((x - y).abs()));
                println!(
                    "{label} precheck: p component {m}, {name}: max |production - control| {gap:.15}"
                );
                gaps.push(gap);
            }
        }
        if gaps.iter().any(|g| (g - 1. / 3.).abs() > 1e-12) {
            failures.push(format!("{label}: precheck gaps {gaps:?}, expected 1/3"));
        }
        // SCF arms.
        // Single grid at ecutrho 240 Ry (ecutwfc 60 Ry), below the S4c MgO
        // values: a within-code parity check, the gate is unchanged.
        let ecutwfc_ha = 240. / 8.;
        let bands = 64 / 2 + 4;
        let profile = Profile {
            threshold_ry: 1e-12,
            ..Profile::default()
        };
        let base0 = ScfOptions {
            cutoff_hartree: ecutwfc_ha,
            density_cutoff_hartree: Some(4. * ecutwfc_ha),
            bands: Some(bands),
            functional: Functional::Pbe,
            gamma_real: GammaReal::Off,
            max_iterations: 200,
            ..Default::default()
        };
        let run_sym = |base: &ScfOptions| {
            let o = ScfOptions {
                crystal_density_group: true,
                ..base.clone()
            };
            k_driver::run_prepared_with(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &o,
                },
                profile,
                &prepared,
                &Serial,
            )
        };
        let t0 = Instant::now();
        let probe = run_sym(&base0).unwrap_or_else(|e| panic!("{label} symmetry run: {e}"));
        let grid = probe
            .outcome
            .result
            .uspp_report()
            .expect("USPP report")
            .dense_grid;
        let base = ScfOptions {
            grid_override: Some(grid),
            ..base0
        };
        let off = k_driver::run_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &base,
            },
            profile,
            &full,
            &Serial,
        )
        .unwrap_or_else(|e| panic!("{label} full mesh: {e}"));
        let eo = off.outcome.result.energy.total_hartree();
        println!(
            "{label}: grid {grid:?}, |G| 3, k {} of {}, bands {bands}, full mesh E {eo:.13} Ha (converged {}, {:.1} s)",
            prepared.points().len(),
            full.len(),
            off.outcome.converged,
            t0.elapsed().as_secs_f64()
        );
        if !off.outcome.converged {
            failures.push(format!("{label}: full mesh not converged"));
        }
        for (control, expect_match) in [
            (Control::On, true),
            (Control::TransposeD, false),
            (Control::IdentityAtomMap, false),
        ] {
            let t = Instant::now();
            match with(control, || run_sym(&base)) {
                Err(e) => {
                    println!("{label} {control:?}: rejected ({e})");
                    if expect_match {
                        failures.push(format!("{label}: production run failed: {e}"));
                    }
                }
                Ok(r) => {
                    let e = r.outcome.result.energy.total_hartree();
                    let d = (e - eo).abs();
                    println!(
                        "{label} {control:?}: E {e:.13} vs full mesh {eo:.13}, |dE| {d:.3e} Ha (converged {}, {:.1} s)",
                        r.outcome.converged,
                        t.elapsed().as_secs_f64()
                    );
                    if expect_match && !(r.outcome.converged && off.outcome.converged && d <= 1e-10)
                    {
                        failures.push(format!("{label}: production |dE| {d:e}"));
                    }
                    if !expect_match && d <= 1e-6 {
                        failures.push(format!("{label}: {control:?} not detected: {d:e}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
