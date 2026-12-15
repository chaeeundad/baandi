//! Spec `docs/roadmap/uspp-paw-symmetry-spec.md` section 11: forces and
//! stress of unpolarized, fixed-occupation, single-grid USPP and PAW runs
//! with crystal symmetry, on real UPF files (never committed), against the
//! same code on the full k mesh with symmetry off.
//!
//! Pre-registered gates (section 8 item 2 and section 4 item 4, unchanged):
//! both arms converged, `|dE| <= 1e-10` Ha, becsum atom by atom
//! `<= 1e-10`, `max |dF| <= 1e-6` Ha/Bohr, `max |dsigma| <= 1e-8` Ha/Bohr^3.
//! The arms share files, cutoffs, FFT grid (taken from the symmetry run),
//! bands, threshold, verification and start. The symmetry arm uses the mesh
//! group (`symmetry.density_group = "mesh"`, the CLI default): forces and
//! stress reject the crystal group for every pseudopotential class.
//!
//! Every test is `#[ignore]` (real files, minutes in release). Release
//! commands, with `BAANDI_SYM_REAL_UPF_DIR` the directory of the GBRV and
//! PSlibrary files of `tests/reference/uspp-paw/s4c-oracles-2026-12-08`:
//!
//! ```text
//! BAANDI_SYM_REAL_UPF_DIR=<dir> BAANDI_SYM_DERIV_CASES=uspp-si-distorted,paw-si-distorted \
//! BAANDI_SYM_DERIV_OUT=<out.jsonl> \
//! cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real -- \
//!   --ignored --nocapture --test-threads=1 symmetry_derivatives_match_full_mesh
//! BAANDI_SYM_REAL_UPF_DIR=<dir> BAANDI_SYM_DERIV_KINDS=uspp,paw \
//! cargo test --release -p dft-engine --test uspp_paw_symmetry_derivatives_real -- \
//!   --ignored --nocapture --test-threads=1 symmetry_on_energy_finite_differences
//! ```
//!
//! Cases (`<kind>-<fixture>`, kind `uspp` or `paw`):
//! - `si-distorted`: diamond Si with the bond along [111] stretched, atoms at
//!   +-0.131 (1, 1, 1) about the bond centre (D3d, forces along [111],
//!   anisotropic stress). Centred so every operation is symmorphic: with the
//!   atoms at 0 and 0.262 the bond-centre inversion carries the translation
//!   131/500 and the symmetry-compatible FFT grid becomes about 500^3 (a
//!   first EC2 run aborted on a 2 GB allocation);
//! - `si-strained`: diamond Si under a shear and a uniaxial strain, atoms on
//!   the ideal sites +-0.125 (1, 1, 1) (internal-strain forces, anisotropic
//!   stress);
//! - `mgo-distorted`: rock-salt MgO under a trigonal strain with O moved along
//!   the threefold axis (C3v);
//! - `mgo-c3`: the 8-atom C3 MgO cell of `uspp_paw_symmetry_real.rs` (3-site
//!   orbits, p_x -> p_y -> p_z); with `BAANDI_SYM_DERIV_CONTROLS=1` the
//!   transposed-D and identity-atom-map controls must miss the force or the
//!   stress gate.
//!
//! `BAANDI_SYM_DERIV_THRESHOLD_RY` overrides the per-case SCF threshold
//! (`threshold_ry` below) for every case.

use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    refscf::{delivered, k_driver, metric::Serial, profile::Profile, symmetry::Prepared},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints};
use std::time::Instant;

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529177210903;
const SI_A: f64 = 10.2612128567;
const MGO_A: f64 = 4.212 * BOHR_PER_ANGSTROM;

struct Fixture {
    rows: [[f64; 3]; 3],
    atoms: Vec<(&'static str, [f64; 3])>,
    elements: Vec<&'static str>,
    ecutrho_ry: f64,
    electrons: usize,
    /// SCF threshold (Ry) of both arms; `BAANDI_SYM_DERIV_THRESHOLD_RY`
    /// overrides it for every case.
    threshold_ry: f64,
}

fn fcc(a: f64) -> [[f64; 3]; 3] {
    [
        [0., a / 2., a / 2.],
        [a / 2., 0., a / 2.],
        [a / 2., a / 2., 0.],
    ]
}

/// Rows `r_i' = (I + eps) r_i` for a symmetric Cartesian strain `eps`.
fn strained(rows: [[f64; 3]; 3], eps: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|a| rows[i][a] + (0..3).map(|b| eps[a][b] * rows[i][b]).sum::<f64>())
    })
}

/// Conventional rock-salt MgO with chiral displacements keeping only the
/// threefold axis [111] (copy of `uspp_paw_symmetry_real.rs::mgo_c3`).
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

fn fixture(name: &str) -> Fixture {
    match name {
        "si-distorted" => Fixture {
            rows: fcc(SI_A),
            atoms: vec![("Si", [-0.131; 3]), ("Si", [0.131; 3])],
            elements: vec!["Si"],
            ecutrho_ry: 160.,
            electrons: 8,
            threshold_ry: 1e-13,
        },
        "si-strained" => Fixture {
            rows: strained(fcc(SI_A), [[0., 0.02, 0.], [0.02, 0., 0.], [0., 0., -0.01]]),
            atoms: vec![("Si", [-0.125; 3]), ("Si", [0.125; 3])],
            elements: vec!["Si"],
            ecutrho_ry: 160.,
            electrons: 8,
            threshold_ry: 1e-13,
        },
        "mgo-distorted" => Fixture {
            rows: strained(
                fcc(MGO_A),
                [[0., 0.015, 0.015], [0.015, 0., 0.015], [0.015, 0.015, 0.]],
            ),
            atoms: vec![("Mg", [0.; 3]), ("O", [0.51; 3])],
            elements: vec!["Mg", "O"],
            ecutrho_ry: 200.,
            electrons: 16,
            threshold_ry: 1e-20,
        },
        "mgo-c3" => Fixture {
            rows: [[MGO_A, 0., 0.], [0., MGO_A, 0.], [0., 0., MGO_A]],
            atoms: mgo_c3(),
            elements: vec!["O", "Mg"],
            ecutrho_ry: 200.,
            electrons: 64,
            threshold_ry: 1e-20,
        },
        _ => panic!("unknown fixture {name}"),
    }
}

fn file(kind: &str, element: &str) -> &'static str {
    match (kind, element) {
        ("uspp", "Si") => "si_pbe_v1.uspp.F.UPF",
        ("uspp", "Mg") => "mg_pbe_v1.4.uspp.F.UPF",
        ("uspp", "O") => "o_pbe_v1.2.uspp.F.UPF",
        ("paw", "Si") => "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        ("paw", "Mg") => "Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF",
        ("paw", "O") => "O.pbe-n-kjpaw_psl.1.0.0.UPF",
        _ => panic!("no file for {kind} {element}"),
    }
}

fn read_upfs(kind: &str, elements: &[&str]) -> Vec<dft_upf::Pseudopotential> {
    let dir = std::env::var("BAANDI_SYM_REAL_UPF_DIR").expect("BAANDI_SYM_REAL_UPF_DIR");
    elements
        .iter()
        .map(|e| {
            let f = file(kind, e);
            let t = std::fs::read_to_string(format!("{dir}/{f}"))
                .unwrap_or_else(|e| panic!("{f}: {e}"));
            dft_upf::parse_upf_any_class(&t).unwrap_or_else(|e| panic!("{f}: {e:?}"))
        })
        .collect()
}

/// Convergence threshold (Ry) of a case: `BAANDI_SYM_DERIV_THRESHOLD_RY`
/// when set, else the fixture's (1e-13 Si, 1e-20 for both MgO cells). At
/// looser thresholds the full-mesh MgO becsum is not yet group-symmetric to
/// the 1e-10 gate (PAW C3: 1.2e-7 at 1e-13, 1.1e-10 at 1e-19; PAW distorted
/// MgO after the Davidson change of PR #257: 2.0e-10 at 1e-19, 5.5e-11 at
/// 1e-20; spec section 11.3), so the difference is convergence-limited. The
/// same on both arms; a convergence setting, not a gate.
fn threshold_ry(fixture: f64) -> f64 {
    std::env::var("BAANDI_SYM_DERIV_THRESHOLD_RY")
        .ok()
        .map(|v| v.parse::<f64>().expect("threshold"))
        .unwrap_or(fixture)
}

/// The profile of `options`' standard threshold.
fn profile(options: &ScfOptions) -> Profile {
    Profile::from_standard_ha(options.standard.as_ref().unwrap().threshold_ha).unwrap()
}

fn options(ecutrho_ry: f64, bands: usize, threshold_ry: f64) -> ScfOptions {
    let ecutwfc_ha = ecutrho_ry / 8.;
    ScfOptions {
        cutoff_hartree: ecutwfc_ha,
        density_cutoff_hartree: Some(4. * ecutwfc_ha),
        bands: Some(bands),
        functional: Functional::Pbe,
        gamma_real: GammaReal::Off,
        // `BAANDI_SYM_DERIV_MAX_ITER` (default 1000): PAW C3 at 1e-20 Ry
        // needs more than 200 iterations; converged runs stop earlier.
        max_iterations: std::env::var("BAANDI_SYM_DERIV_MAX_ITER")
            .ok()
            .map_or(1000, |v| v.parse().expect("max iterations")),
        standard: Some(StandardProfile {
            threshold_ha: threshold_ry / 2.,
        }),
        verification: Verification::FixedPoint,
        ..Default::default()
    }
}

/// The fixed geometry and files of one arm.
struct Inputs<'a> {
    cell: &'a Cell,
    atoms: &'a [Atom],
    species: &'a [SpeciesPotential<'a>],
}
impl<'a> Inputs<'a> {
    fn at<'b>(&'b self, options: &'b ScfOptions) -> StartInput<'b> {
        StartInput {
            cell: self.cell,
            atoms: self.atoms,
            potentials: self.species,
            options,
        }
    }
}

/// Energy, forces, frozen-Miller stress and derivative becsum of one
/// converged arm, with the controls of `refscf::uspp::becsum_symmetry_control`
/// optionally active during the derivative pass only.
struct Arm {
    converged: bool,
    energy: f64,
    d: Derivatives,
    k: usize,
    wall: f64,
}

type Control = dft_engine::refscf::uspp::becsum_symmetry_control::Control;

/// Forces, stress and becsum of a delivered state. A failing stress (for
/// example its antisymmetric-part check) is recorded, not fatal: the arm then
/// carries NaN stress and the message, so both arms always report.
fn derivatives(view: &dft_engine::forces::ForceState<'_>) -> Derivatives {
    let f = dft_engine::forces(view).unwrap_or_else(|e| panic!("forces: {e}"));
    let (stress, stress_error, antisymmetric) = match dft_engine::stress::frozen_stress(view) {
        Ok(s) => (s.values, None, s.antisymmetric_norm),
        Err(e) => ([[f64::NAN; 3]; 3], Some(e.to_string()), f64::NAN),
    };
    let rho =
        dft_engine::forces::augmented_occupancy(view).unwrap_or_else(|e| panic!("becsum: {e}"));
    assert_eq!(rho.len(), 1, "unpolarized occupancy");
    Derivatives {
        forces: f.values,
        stress,
        stress_error,
        antisymmetric,
        becsum: rho.into_iter().next().unwrap(),
    }
}

struct Derivatives {
    forces: Vec<[f64; 3]>,
    stress: [[f64; 3]; 3],
    stress_error: Option<String>,
    antisymmetric: f64,
    becsum: Vec<Vec<f64>>,
}

/// `[[g, k], ...]` as JSON.
fn pairs(v: &[(usize, usize)]) -> String {
    let inner: Vec<String> = v.iter().map(|(g, k)| format!("[{g},{k}]")).collect();
    format!("[{}]", inner.join(","))
}

/// A JSON number, or `null` when not finite (a refused evaluation).
fn j(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.3e}")
    } else {
        "null".into()
    }
}

fn progress(what: &str) {
    eprintln!(
        "[{:>10.1} s] {what}",
        START.get_or_init(Instant::now).elapsed().as_secs_f64()
    );
}
static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// The symmetry arm: SCF on the irreducible mesh with the mesh group, then
/// forces, stress and becsum. `scf_control` is active during the SCF and the
/// derivative pass (end-to-end control); `derivative_control`, when given,
/// replaces it for an extra derivative pass on the same delivered state
/// (derivative-only control). Returns the arm and the extra pass, or the
/// SCF error (a control may drive the SCF into a refused state).
fn symmetry_arm(
    inputs: &Inputs<'_>,
    options: &ScfOptions,
    prepared: &Prepared,
    scf_control: Control,
    derivative_control: Option<Control>,
) -> Result<(Arm, Option<Derivatives>), String> {
    use dft_engine::refscf::uspp::becsum_symmetry_control::with;
    with(scf_control, || {
        let t = Instant::now();
        progress(&format!("symmetry SCF ({scf_control:?})"));
        let run =
            k_driver::run_prepared_with(inputs.at(options), profile(options), prepared, &Serial)
                .map_err(|e| format!("symmetry run: {e}"))?;
        progress("symmetry SCF done; derivatives");
        let converged = run.outcome.converged;
        let k = run.outcome.result.k_points.len();
        let mut outcome = run.outcome;
        let energy = outcome.result.total_hartree();
        let view = delivered::force_state_prepared(inputs.at(options), &mut outcome, prepared)
            .unwrap_or_else(|e| panic!("symmetry delivery: {e}"));
        let d = derivatives(&view);
        let extra = derivative_control.map(|c| with(c, || derivatives(&view)));
        Ok((
            Arm {
                converged,
                energy,
                d,
                k,
                wall: t.elapsed().as_secs_f64(),
            },
            extra,
        ))
    })
}

fn full_arm(inputs: &Inputs<'_>, options: &ScfOptions, full: &[kpoints::KPoint]) -> Arm {
    let t = Instant::now();
    progress("full-mesh SCF");
    let run = k_driver::run_with(inputs.at(options), profile(options), full, &Serial)
        .unwrap_or_else(|e| panic!("full mesh: {e}"));
    let converged = run.outcome.converged;
    let k = run.outcome.result.k_points.len();
    let mut outcome = run.outcome;
    let energy = outcome.result.total_hartree();
    let view = delivered::force_state(inputs.at(options), &mut outcome)
        .unwrap_or_else(|e| panic!("full delivery: {e}"));
    progress("full-mesh SCF done; derivatives");
    let d = derivatives(&view);
    Arm {
        converged,
        energy,
        d,
        k,
        wall: t.elapsed().as_secs_f64(),
    }
}

/// Largest absolute difference; infinite when either side is not finite (a
/// recorded stress error), so a failed evaluation can never pass a gate.
fn max_vec(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0., |m: f64, (x, y)| {
            let d = (x - y).abs();
            if d.is_finite() {
                m.max(d)
            } else {
                f64::INFINITY
            }
        })
}
fn max_tensor(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    max_vec(a, b)
}
fn max_becsum(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| {
            assert_eq!(x.len(), y.len());
            x.iter().zip(y).map(|(p, q)| (p - q).abs())
        })
        .fold(0., f64::max)
}
fn json_vec(v: &[[f64; 3]]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|r| format!("[{:.12e},{:.12e},{:.12e}]", r[0], r[1], r[2]))
            .collect::<Vec<_>>()
            .join(",")
    )
}

#[test]
#[ignore = "real UPF files needed (spec section 11); release: see the module documentation"]
fn symmetry_derivatives_match_full_mesh() {
    let names = std::env::var("BAANDI_SYM_DERIV_CASES").unwrap_or_else(|_| {
        "uspp-si-distorted,paw-si-distorted,uspp-si-strained,paw-si-strained,uspp-mgo-distorted,paw-mgo-distorted,uspp-mgo-c3,paw-mgo-c3".into()
    });
    let controls = std::env::var("BAANDI_SYM_DERIV_CONTROLS").is_ok_and(|v| v == "1");
    let out = std::env::var("BAANDI_SYM_DERIV_OUT").ok();
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (kind, fixture_name) = name.split_once('-').expect("<kind>-<fixture>");
        let fx = fixture(fixture_name);
        let pps = read_upfs(kind, &fx.elements);
        let species: Vec<SpeciesPotential> = fx
            .elements
            .iter()
            .zip(&pps)
            .map(|(label, p)| SpeciesPotential {
                label,
                potential: p,
            })
            .collect();
        let cell = Cell::from_user_rows_bohr(fx.rows).unwrap();
        let atoms: Vec<Atom> = fx.atoms.iter().map(|(s, f)| Atom::new(*s, *f)).collect();
        let full = kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
        let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
        let order = prepared.operations(false).len();
        let crystal_order = prepared.operations(true).len();
        let bands = fx.electrons / 2 + 4;
        let base0 = options(fx.ecutrho_ry, bands, threshold_ry(fx.threshold_ry));
        let inputs = Inputs {
            cell: &cell,
            atoms: &atoms,
            species: &species,
        };
        // Probe: the symmetry run's own grid becomes the explicit grid of
        // both arms.
        progress(&format!(
            "{name}: probe (|G| {order}, k {}/{})",
            prepared.points().len(),
            full.len()
        ));
        let probe =
            k_driver::run_prepared_with(inputs.at(&base0), profile(&base0), &prepared, &Serial)
                .unwrap_or_else(|e| panic!("{name} probe: {e}"));
        let grid = probe
            .outcome
            .result
            .uspp_report()
            .expect("USPP report")
            .dense_grid;
        drop(probe);
        progress(&format!("{name}: grid {grid:?}"));
        let base = ScfOptions {
            grid_override: Some(grid),
            ..base0
        };
        let (sym, _) = symmetry_arm(&inputs, &base, &prepared, Control::On, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let off = full_arm(&inputs, &base, &full);
        let de = (sym.energy - off.energy).abs();
        let db = max_becsum(&sym.d.becsum, &off.d.becsum);
        let df = max_vec(&sym.d.forces, &off.d.forces);
        let ds = max_tensor(&sym.d.stress, &off.d.stress);
        // Becsum diagnostics (information): the largest entry, the full-mesh
        // arm's own departure from its group average (its SCF noise floor;
        // the symmetry arm is symmetric by construction) and the symmetry
        // arm against the group average of the full-mesh becsum.
        let atom_ls: Vec<Vec<usize>> = atoms
            .iter()
            .map(|a| {
                let i = fx.elements.iter().position(|e| *e == a.species).unwrap();
                pps[i].projectors().iter().map(|q| q.l()).collect()
            })
            .collect();
        let symmetrizer = dft_physics::uspp::symmetry::BecsumSymmetrizer::new(
            &cell.lattice_columns_bohr(),
            &atom_ls,
            prepared.operations(false),
        )
        .unwrap();
        let channels: Vec<usize> = atom_ls
            .iter()
            .map(|ls| ls.iter().map(|l| 2 * l + 1).sum())
            .collect();
        let full_avg = dft_physics::uspp::unpack_blocks(
            &channels,
            &symmetrizer
                .symmetrize(&dft_physics::uspp::pack_blocks(&off.d.becsum))
                .unwrap(),
        )
        .unwrap();
        let becsum_scale = off
            .d
            .becsum
            .iter()
            .flatten()
            .fold(0., |m: f64, v| m.max(v.abs()));
        let full_self = max_becsum(&full_avg, &off.d.becsum);
        let sym_vs_avg = max_becsum(&sym.d.becsum, &full_avg);
        let fmax = off
            .d
            .forces
            .iter()
            .flatten()
            .fold(0., |m: f64, v| m.max(v.abs()));
        let smax = off
            .d
            .stress
            .iter()
            .flatten()
            .fold(0., |m: f64, v| m.max(v.abs()));
        let offdiag = (0..3)
            .flat_map(|a| (0..3).filter(move |&b| b != a).map(move |b| (a, b)))
            .fold(0., |m: f64, (a, b)| m.max(off.d.stress[a][b].abs()));
        let pass = sym.converged
            && off.converged
            && de <= 1e-10
            && db <= 1e-10
            && df <= 1e-6
            && ds <= 1e-8;
        let err = |d: &Derivatives| {
            d.stress_error
                .as_deref()
                .map_or("null".to_string(), |e| format!("{e:?}"))
        };
        let line = format!(
            "{{\"case\":\"{name}\",\"kind\":\"{kind}\",\"ecutrho_ry\":{},\"threshold_ry\":{:e},\"grid\":[{},{},{}],\"bands\":{bands},\"atoms\":{},\"mesh_group_order\":{order},\"crystal_group_order\":{crystal_order},\"k_sym\":{},\"k_full\":{},\"converged\":[{},{}],\"e_sym_ha\":{:.13},\"e_full_ha\":{:.13},\"abs_de_ha\":{de:.3e},\"max_dbecsum\":{db:.3e},\"becsum_max_entry\":{becsum_scale:.6e},\"rel_dbecsum\":{:.3e},\"full_becsum_self_asymmetry\":{full_self:.3e},\"sym_vs_avg_full_becsum\":{sym_vs_avg:.3e},\"max_df_ha_bohr\":{df:.3e},\"max_dsigma_ha_bohr3\":{ds:.3e},\"antisym_norm\":[{:.3e},{:.3e}],\"stress_error\":[{},{}],\"max_abs_force_full\":{fmax:.6e},\"max_abs_stress_full\":{smax:.6e},\"max_abs_offdiag_stress_full\":{offdiag:.6e},\"forces_full\":{},\"forces_sym\":{},\"stress_full\":{},\"stress_sym\":{},\"wall_sym_s\":{:.1},\"wall_full_s\":{:.1},\"pass\":{pass}}}",
            fx.ecutrho_ry,
            profile(&base).threshold_ry,
            grid[0],
            grid[1],
            grid[2],
            atoms.len(),
            sym.k,
            off.k,
            sym.converged,
            off.converged,
            sym.energy,
            off.energy,
            db / becsum_scale,
            sym.d.antisymmetric,
            off.d.antisymmetric,
            err(&sym.d),
            err(&off.d),
            json_vec(&off.d.forces),
            json_vec(&sym.d.forces),
            json_vec(&off.d.stress),
            json_vec(&sym.d.stress),
            sym.wall,
            off.wall,
        );
        println!("{line}");
        lines.push(line);
        if order < 2 || sym.k >= off.k {
            failures.push(format!(
                "{name}: fixture is trivial (|G| {order}, k {}/{})",
                sym.k, off.k
            ));
        }
        if !pass {
            failures.push(format!(
                "{name}: converged {}/{}, |dE| {de:e}, becsum {db:e}, dF {df:e}, dsigma {ds:e}",
                sym.converged, off.converged
            ));
        }
        if controls {
            for control in [Control::TransposeD, Control::IdentityAtomMap] {
                // Derivative-only control on the production state.
                let (_, extra) =
                    symmetry_arm(&inputs, &base, &prepared, Control::On, Some(control))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                let x = extra.expect("derivative control pass");
                let (d_df, d_ds, d_db) = (
                    max_vec(&x.forces, &off.d.forces),
                    max_tensor(&x.stress, &off.d.stress),
                    max_becsum(&x.becsum, &off.d.becsum),
                );
                // End to end: SCF and derivative pass under the control. An
                // SCF the engine refuses under the control counts as
                // detected, with its message recorded.
                let (end_to_end, detected, e_df, e_ds) = match symmetry_arm(
                    &inputs, &base, &prepared, control, None,
                ) {
                    Ok((c, _)) => {
                        let (e_de, e_df, e_ds, e_db) = (
                            (c.energy - off.energy).abs(),
                            max_vec(&c.d.forces, &off.d.forces),
                            max_tensor(&c.d.stress, &off.d.stress),
                            max_becsum(&c.d.becsum, &off.d.becsum),
                        );
                        (
                            format!(
                                "{{\"converged\":{},\"abs_de_ha\":{e_de:.3e},\"max_df_ha_bohr\":{e_df:.3e},\"max_dsigma_ha_bohr3\":{},\"max_dbecsum\":{e_db:.3e},\"stress_error\":{},\"scf_error\":null}}",
                                c.converged,
                                j(e_ds),
                                err(&c.d)
                            ),
                            e_df > 1e-6 || e_ds > 1e-8,
                            e_df,
                            e_ds,
                        )
                    }
                    Err(e) => (format!("{{\"scf_error\":{e:?}}}"), true, f64::NAN, f64::NAN),
                };
                let line = format!(
                    "{{\"case\":\"{name}\",\"control\":\"{control:?}\",\"derivative_only\":{{\"max_df_ha_bohr\":{d_df:.3e},\"max_dsigma_ha_bohr3\":{},\"max_dbecsum\":{d_db:.3e},\"stress_error\":{}}},\"end_to_end\":{end_to_end},\"force_gate_ratio\":{},\"stress_gate_ratio\":{},\"detected\":{detected}}}",
                    j(d_ds),
                    err(&x),
                    j(e_df / 1e-6),
                    j(e_ds / 1e-8),
                );
                println!("{line}");
                lines.push(line);
                if !detected {
                    failures.push(format!(
                        "{name} {control:?}: not detected (dF {e_df:e}, dsigma {e_ds:e})"
                    ));
                }
            }
        }
    }
    if let Some(path) = out {
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Converged symmetry-on energy at a geometry, with the group re-detected
/// there (mesh group, restricted to the operations that permute the explicit
/// grid of `options`).
fn symmetry_energy(
    cell: &Cell,
    atoms: &[Atom],
    species: &[SpeciesPotential<'_>],
    options: &ScfOptions,
) -> (f64, usize, usize) {
    let full = kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
    // The subgroup that permutes the explicit grid (GS1C): moving one atom
    // keeps the bond-centre inversion, now with a translation the frozen
    // grid cannot carry.
    let prepared =
        Prepared::new_for_grid(cell, atoms, &full, 1e-7, true, options.grid_override).unwrap();
    progress(&format!(
        "FD arm (|G| {}, k {})",
        prepared.operations(false).len(),
        prepared.points().len()
    ));
    let run = k_driver::run_prepared_with(
        StartInput {
            cell,
            atoms,
            potentials: species,
            options,
        },
        profile(options),
        &prepared,
        &Serial,
    )
    .unwrap_or_else(|e| panic!("FD arm: {e}"));
    assert!(run.outcome.converged, "FD arm not converged");
    (
        run.outcome.result.total_hartree(),
        prepared.operations(false).len(),
        prepared.points().len(),
    )
}

/// `A' = (I + h (e_a e_b^T + e_b e_a^T) / (1 + delta_ab)) A` (as
/// `uspp_paw_derivatives.rs::strain_cell`).
fn strain_cell(cell: &Cell, a: usize, b: usize, h: f64) -> Cell {
    let cols = cell.lattice_columns_bohr();
    let mut next = cols;
    for j in 0..3 {
        next[a][j] += h * cols[b][j];
        if a != b {
            next[b][j] += h * cols[a][j];
        }
    }
    Cell::from_user_rows_bohr(std::array::from_fn(|i| std::array::from_fn(|j| next[j][i]))).unwrap()
}

/// Spec section 11: central finite differences of the symmetry-on energy for
/// one force component (atom 1, x, h = 1e-3 Bohr; the displaced geometries
/// keep a nontrivial group, re-detected) and one strain component ((0, 1),
/// frozen Miller set and grid, h = 5e-4, also 1e-3 and Richardson
/// reported), against the analytic forces and stress of the symmetry run.
/// FD classes of the S4a/S4b tests: 1e-6 Ha/Bohr and 1e-7 Ha/Bohr^3.
#[test]
#[ignore = "real UPF files needed (spec section 11); release: see the module documentation"]
fn symmetry_on_energy_finite_differences() {
    let kinds = std::env::var("BAANDI_SYM_DERIV_KINDS").unwrap_or_else(|_| "uspp,paw".into());
    let out = std::env::var("BAANDI_SYM_DERIV_FD_OUT").ok();
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    for kind in kinds.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let name = format!("{kind}-si-distorted");
        let fx = fixture("si-distorted");
        let pps = read_upfs(kind, &fx.elements);
        let species: Vec<SpeciesPotential> = fx
            .elements
            .iter()
            .zip(&pps)
            .map(|(label, p)| SpeciesPotential {
                label,
                potential: p,
            })
            .collect();
        let cell = Cell::from_user_rows_bohr(fx.rows).unwrap();
        let atoms: Vec<Atom> = fx.atoms.iter().map(|(s, f)| Atom::new(*s, *f)).collect();
        let full = kpoints::monkhorst_pack([2, 2, 2], [0.; 3]).unwrap();
        let prepared = Prepared::new(&cell, &atoms, &full, 1e-7, true).unwrap();
        let base0 = options(
            fx.ecutrho_ry,
            fx.electrons / 2 + 4,
            threshold_ry(fx.threshold_ry),
        );
        let probe = k_driver::run_prepared_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &base0,
            },
            profile(&base0),
            &prepared,
            &Serial,
        )
        .unwrap_or_else(|e| panic!("{name} probe: {e}"));
        let grid = probe.outcome.result.uspp_report().unwrap().dense_grid;
        drop(probe);
        // Frozen Miller set and grid of the reference cell on every arm.
        let o = ScfOptions {
            grid_override: Some(grid),
            strain_reference: Some(Box::new(cell.clone())),
            ..base0
        };
        let inputs = Inputs {
            cell: &cell,
            atoms: &atoms,
            species: &species,
        };
        let (base, _) = symmetry_arm(&inputs, &o, &prepared, Control::On, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(base.converged);
        // Force component: atom 1, Cartesian x.
        let (moved, axis, h) = (1usize, 0usize, 1e-3);
        let mut groups = Vec::new();
        let mut fd_energy = |s: f64| {
            let mut displaced = atoms.clone();
            let mut d = [0.; 3];
            d[axis] = s;
            let shift = cell.cartesian_bohr_to_fractional(d);
            for (v, dx) in displaced[moved].fractional_position.iter_mut().zip(shift) {
                *v += dx;
            }
            let (e, g, k) = symmetry_energy(&cell, &displaced, &species, &o);
            groups.push((g, k));
            e
        };
        let fd_force = -(fd_energy(h) - fd_energy(-h)) / (2. * h);
        let analytic_force = base.d.forces[moved][axis];
        let force_err = (analytic_force - fd_force).abs();
        // Strain component (0, 1).
        let (a, b) = (0usize, 1usize);
        let volume = cell.volume_bohr3();
        let mut strain_groups = Vec::new();
        let mut fd_strain = |h: f64| {
            let mut e = |x: f64| {
                let strained = strain_cell(&cell, a, b, x);
                let (e, g, k) = symmetry_energy(&strained, &atoms, &species, &o);
                strain_groups.push((g, k));
                e
            };
            (e(h) - e(-h)) / (2. * h * volume * if a == b { 1. } else { 2. })
        };
        let (coarse, fine) = (fd_strain(1e-3), fd_strain(5e-4));
        let richardson = (4. * fine - coarse) / 3.;
        let analytic_stress = base.d.stress[a][b];
        let stress_err = (analytic_stress - fine).abs();
        let pass = force_err <= 1e-6 && stress_err <= 1e-7;
        let line = format!(
            "{{\"case\":\"{name}\",\"base_group_order\":{},\"base_k\":{},\"force\":{{\"atom\":{moved},\"axis\":{axis},\"h_bohr\":{h},\"analytic_ha_bohr\":{analytic_force:.10e},\"fd_ha_bohr\":{fd_force:.10e},\"abs_diff\":{force_err:.3e},\"displaced_groups_k\":{}}},\"stress\":{{\"component\":[{a},{b}],\"analytic_ha_bohr3\":{analytic_stress:.10e},\"fd_h5e-4\":{fine:.10e},\"fd_h1e-3\":{coarse:.10e},\"abs_diff_h5e-4\":{stress_err:.3e},\"abs_diff_richardson\":{:.3e},\"strained_groups_k\":{}}},\"pass\":{pass}}}",
            prepared.operations(false).len(),
            base.k,
            pairs(&groups),
            (analytic_stress - richardson).abs(),
            pairs(&strain_groups),
        );
        println!("{line}");
        lines.push(line);
        if groups.iter().chain(&strain_groups).any(|&(g, _)| g < 2) {
            failures.push(format!("{name}: an FD geometry lost every operation"));
        }
        if !pass {
            failures.push(format!(
                "{name}: force {force_err:e}, stress {stress_err:e}"
            ));
        }
    }
    if let Some(path) = out {
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    }
    assert!(failures.is_empty(), "{failures:?}");
}
