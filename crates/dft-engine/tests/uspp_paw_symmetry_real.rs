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
        _ => return None,
    })
}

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
        if !(sym.outcome.converged && off.outcome.converged && de <= 1e-10) {
            failures.push(format!("{}: |dE| {de:e}", c.name));
        }
    }
    if let Some(path) = out {
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    }
    assert!(failures.is_empty(), "{failures:?}");
}
