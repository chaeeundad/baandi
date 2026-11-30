//! R4-SLICE1B CLI gates on a synthetic UPF (code-path evidence, never
//! reference evidence):
//! - Fermi-Dirac (finite-temperature) inputs through `baandi subspace` and
//!   `baandi crpa`: the shared CLI context runs the reference FD SCF, the
//!   subspace re-solves the Fermi level on its mesh (`reference = fermi`), a
//!   window around E_F isolates the s band (an isolated target crossing E_F),
//!   cRPA `weighted == band` to 1e-12 relative (design 4.2 on an isolated
//!   manifold) with the Loewner order; the constrained-gap guard rejects
//!   an entangled sp3 target through the CLI (not the isolated one); collinear free-moment FD gives one projection per
//!   channel; fixed-moment FD and the wannier90 route reject FD.
//! - Wannier90 route of `baandi crpa` (`[subspace] method = "wannier90"`):
//!   the Loewdin gauge written by `baandi subspace` (`write_gauge = true`,
//!   Wannier90 `_u.mat`/`_u_dis.mat` layout) and imported next to a
//!   `baandi wannier-export` of the same bands passes the gauge-import
//!   fingerprint check, and the cRPA tensors and averages equal those of the
//!   atomic-projection route to 1e-12 relative (same unitary).
//!
//! Fast gate: `cargo test -p dft-cli --test crpa_slice1b -- --nocapture`
#[allow(dead_code)]
mod common;
use serde_json::Value;
use std::{fs, path::Path, path::PathBuf, process::Command};

fn atomic(z: f64) -> String {
    let mut pp = common::gaussian_with(z, 0.8, true, 401)
        .replace("SLA PZ", "SLA PW")
        .replace(
            "<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>",
            "<PP_DIJ>-1 0.1 0 0.1 -0.5 0 0 0 0.8</PP_DIJ>",
        );
    let p = dft_upf::parse_upf(&pp).unwrap();
    let array = |f: &dyn Fn(f64) -> f64| {
        p.mesh()
            .r()
            .iter()
            .map(|&r| format!("{:.17e}", f(r)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let rho = array(&|r| {
        4. * z
            * std::f64::consts::PI
            * r
            * r
            * (1. / (2.25 * std::f64::consts::PI)).powf(1.5)
            * (-r * r / 2.25).exp()
    });
    let start = pp.find("<PP_RHOATOM>").unwrap() + "<PP_RHOATOM>".len();
    let end = pp.find("</PP_RHOATOM>").unwrap();
    pp.replace_range(start..end, &rho);
    pp.replace("number_of_wfc=\"0\"", "number_of_wfc=\"2\"").replace(
        "</UPF>",
        &format!(
            "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC></UPF>",
            array(&|r| r * (-0.6 * r * r).exp()),
            array(&|r| r * r * (-0.5 * r * r).exp())
        ),
    )
}

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    /// `z` valence electrons on the one atom: 2 fills the s band (the
    /// insulator of R4B), 1 half-fills it (a metal with E_F inside the
    /// isolated s band).
    fn new(tag: &str, z: f64) -> Self {
        let dir = std::env::temp_dir().join(format!("r4-slice1b-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ion.upf"), atomic(z)).unwrap();
        Self(dir)
    }
    /// The R4B fixture cell; `extra` goes into `[basis]` (after the mesh).
    fn input(&self, label: &str, basis_extra: &str, tables: &str) -> PathBuf {
        let text = format!(
            "[system]\nname='R4 slice 1b'\nlattice_unit='bohr'\nlattice_vectors=[[6.0,0.0,0.0],[0.7,5.5,0.0],[0.3,0.4,6.5]]\n[[system.atoms]]\nspecies='Xx'\nfractional=[0.13,0.21,0.37]\n[pseudopotentials]\nXx='ion.upf'\n[basis]\necutwfc_ry=8.0\nkgrid=[2,2,2]\n{basis_extra}[xc]\nfunctional='lda-pw'\n[scf]\nmax_iterations=150\n{tables}\n"
        );
        let path = self.0.join(format!("{label}.toml"));
        fs::write(&path, text).unwrap();
        path
    }
    fn run(&self, command: &str, input: &Path, out: &str) -> std::process::Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        for (key, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            cmd.env_remove(key);
        }
        cmd.current_dir(&self.0)
            .arg(command)
            .arg(input)
            .arg("--output-dir")
            .arg(self.0.join(out))
            .output()
            .unwrap()
    }
    fn json(&self, path: &str) -> Value {
        serde_json::from_str(&fs::read_to_string(self.0.join(path)).unwrap()).unwrap()
    }
}

fn ok(o: &std::process::Output) {
    assert!(
        o.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}
fn fails_with(o: &std::process::Output, needle: &str) {
    assert!(!o.status.success(), "should fail ({needle})");
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains(needle), "expected '{needle}': {e}");
}

/// Static tensor of a `crpa_U.csv` / `crpa_V.csv` (re, im per row, Ha).
fn tensor(path: &Path) -> Vec<(f64, f64)> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with('i'))
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            (c[7].parse().unwrap(), c[8].parse().unwrap())
        })
        .collect()
}
fn max_rel(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().map(|z| z.0.hypot(z.1)).fold(0., f64::max);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.0 - y.0).hypot(x.1 - y.1))
        .fold(0., f64::max)
        / scale
}
/// Every number of the Kanamori / Hubbard reductions of a crpa record.
fn reductions(record: &Value) -> Vec<f64> {
    let s = &record["summary"];
    let mut out = Vec::new();
    for block in std::iter::once(&s["bare"]).chain(s["screened"].as_array().unwrap()) {
        for key in [
            "U_ha",
            "U_prime_ha",
            "J_ha",
            "hubbard_UU_ha",
            "hubbard_JJ_ha",
            "U_eff_ha",
        ] {
            if let Some(x) = block[key].as_f64() {
                out.push(x);
            }
        }
    }
    out
}

const FD: &str = "[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\n";

#[test]
fn fermi_dirac_subspace_and_crpa() {
    let case = Case::new("fd", 1.);
    // Fermi level first (window "all" and the s orbital on the lowest band).
    let probe = case.input(
        "probe",
        "",
        &format!("{FD}[subspace]\nspecies='Xx'\norbitals=['s']\nk_mesh=[2,2,2]\nbands=12\nband_range=[1,1]\n"),
    );
    ok(&case.run("subspace", &probe, "probe"));
    let rec = case.json("probe/subspace.json");
    assert_eq!(rec["summary"]["reference_kind"], "fermi");
    assert_eq!(rec["settings"]["occupations"]["kind"], "fermi_dirac");
    let mu = rec["summary"]["fermi_level_ha"].as_f64().unwrap();
    assert_eq!(mu, rec["summary"]["reference_energy_ha"].as_f64().unwrap());
    // Band energies relative to E_F from the weights file: the window
    // [lowest band 1 - margin, highest band 1 + half the gap to band 2]
    // relative to E_F, which isolates band 1 at every k.
    let weights = fs::read_to_string(case.0.join("probe/subspace_weights.csv")).unwrap();
    let (mut b1, mut b2) = ((f64::INFINITY, f64::NEG_INFINITY), f64::INFINITY);
    let mut fractional = 0;
    for l in weights
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with('k'))
    {
        let c: Vec<&str> = l.split(',').collect();
        let (band, e): (usize, f64) = (c[4].parse().unwrap(), c[5].parse().unwrap());
        let f: f64 = c[10].parse().unwrap();
        if f > 1e-6 && f < 1. - 1e-6 {
            fractional += 1;
        }
        match band {
            1 => b1 = (b1.0.min(e), b1.1.max(e)),
            2 => b2 = b2.min(e),
            _ => {}
        }
    }
    println!(
        "FD fixture: E_F {mu:.8} Ha, band 1 [{:.6}, {:.6}] Ha, band 2 min {b2:.6} Ha, fractional (k, band) entries {fractional}, edge fraction {:?}",
        b1.0, b1.1, rec["summary"]["fermi_edge_fraction"]
    );
    assert!(fractional > 0, "a metal: fractional occupations");
    assert!(b1.1 < b2, "band 1 is isolated");
    // E_F inside the window; band 2 outside it.
    let window = [b1.0 - mu - 0.05, b2 - mu - 0.25 * (b2 - b1.1)];
    assert!(window[0] < 0. && window[1] > 0.);
    let sub = format!(
        "[subspace]\nspecies='Xx'\norbitals=['s']\nk_mesh=[2,2,2]\nbands=12\nwindow_ha=[{:.12},{:.12}]\n",
        window[0], window[1]
    );
    let input = case.input("sub", "", &format!("{FD}{sub}"));
    ok(&case.run("subspace", &input, "sub"));
    let rec = case.json("sub/subspace.json");
    assert_eq!(rec["summary"]["reference_kind"], "fermi");
    for k in rec["k_projections"].as_array().unwrap() {
        assert_eq!(k["window_bands_1based"], serde_json::json!([1]), "{k}");
    }
    let pop = rec["summary"]["total_lowdin_population"].as_f64().unwrap();
    let win = rec["channels"][0]["window_electrons"].as_f64().unwrap();
    println!(
        "FD window: {window:?} Ha rel. E_F; window electrons {win:.12}, Loewdin population {pop:.12}"
    );
    assert!((pop - win).abs() < 1e-10, "{pop} vs {win}");
    assert!(win > 0.5 && win < 1.5, "band 1 crosses E_F: {win}");

    // cRPA through the CLI: weighted == band on the isolated target.
    let crpa_input = |label: &str, scheme: &str, extra: &str| {
        case.input(
            label,
            "",
            &format!("{FD}{sub}[crpa]\necut_chi_ha=2.0\nband_block=5\nscheme='{scheme}'\n{extra}"),
        )
    };
    ok(&case.run("crpa", &crpa_input("cw", "weighted", ""), "cw"));
    ok(&case.run("crpa", &crpa_input("cb", "band", ""), "cb"));
    let w = case.json("cw/crpa.json");
    let b = case.json("cb/crpa.json");
    for r in [&w, &b] {
        assert_eq!(r["settings"]["occupations"]["kind"], "fermi_dirac");
        assert_eq!(r["settings"]["occupations"]["smearing_ha"], 0.01);
        assert_eq!(r["summary"]["subspace_reference_kind"], "fermi");
        assert_eq!(r["summary"]["fermi_level_ha"].as_f64().unwrap(), mu);
        assert!(r["summary"]["loewner_v_minus_u_static"].as_f64().unwrap() >= -1e-12);
        assert!(r["summary"]["m0_defect"].as_f64().unwrap() < 1e-10);
        assert!(r["summary"]["transitions"]["removed"].as_u64().unwrap() > 0);
    }
    let d = max_rel(
        &tensor(&case.0.join("cw/crpa_U.csv")),
        &tensor(&case.0.join("cb/crpa_U.csv")),
    );
    println!(
        "FD crpa: bare UU {:.6} eV, screened UU {:.6} eV, weighted vs band {d:.2e}",
        w["summary"]["bare"]["hubbard_UU_ev"], w["summary"]["screened_static"]["hubbard_UU_ev"]
    );
    assert!(d < 1e-12, "weighted vs band {d:e}");
    // Occupation floor (default 1e-12) vs the exhaustive left list (floor 0):
    // bands are dropped, U and V agree to 1e-10 relative.
    let floor = &w["summary"]["occupation_floor"];
    assert_eq!(floor["floor_fraction"], 1e-12);
    let dropped = floor["dropped_left_bands_over_k"].as_u64().unwrap();
    assert!(dropped > 0, "the floor drops FD tail bands");
    ok(&case.run(
        "crpa",
        &crpa_input("cx", "weighted", "occupation_floor=0.0\n"),
        "cx",
    ));
    let x = case.json("cx/crpa.json");
    assert_eq!(
        x["summary"]["occupation_floor"]["dropped_left_bands_over_k"],
        0
    );
    let mut worst: f64 = 0.;
    for name in ["crpa_U.csv", "crpa_V.csv"] {
        worst = worst.max(max_rel(
            &tensor(&case.0.join("cw").join(name)),
            &tensor(&case.0.join("cx").join(name)),
        ));
    }
    println!(
        "occupation floor: dropped left bands over k {dropped}, neglected weight bound {}, kept transitions {} (floor) vs {} (exhaustive), U/V floor vs exhaustive {worst:.2e}",
        floor["neglected_weight_bound"],
        w["summary"]["transitions"]["kept"],
        x["summary"]["transitions"]["kept"]
    );
    assert!(worst <= 1e-10, "floor vs exhaustive {worst:e}");
    // A floor above every transition: the isolated target's pairs with a
    // state outside the target are never rejected for a small D (ADR 0063
    // amendment 2026-11-30) ...
    ok(&case.run(
        "crpa",
        &crpa_input("guard", "weighted", "gap_floor_ha=50.0\n"),
        "guard",
    ));
    // ... while an entangled target (sp3 on bands 1-8 of the FD state: both
    // states of a pair carry target weight) rejects through the CLI.
    let entangled = case.input(
        "guard_sp3",
        "",
        &format!(
            "{FD}[subspace]\nspecies='Xx'\norbitals=['sp3']\nk_mesh=[2,2,2]\nbands=12\nband_range=[1,8]\n[crpa]\necut_chi_ha=2.0\nband_block=5\ngap_floor_ha=50.0\n"
        ),
    );
    fails_with(
        &case.run("crpa", &entangled, "guard_sp3"),
        "constrained-gap guard",
    );
}

#[test]
fn fermi_dirac_collinear_subspace_and_rejections() {
    let case = Case::new("fdspin", 1.);
    let sub =
        "[subspace]\nspecies='Xx'\norbitals=['s']\nk_mesh=[2,2,2]\nbands=12\nband_range=[1,1]\n";
    // Free-moment collinear FD: one projection per channel.
    let input = case.input(
        "spin",
        "ktime_reversal=false\n",
        &format!("[spin]\nmode='collinear'\n{FD}{sub}"),
    );
    ok(&case.run("subspace", &input, "spin"));
    let rec = case.json("spin/subspace.json");
    assert_eq!(rec["settings"]["spin_channels"], 2);
    assert_eq!(rec["summary"]["reference_kind"], "fermi");
    let ch = rec["channels"].as_array().unwrap();
    assert_eq!(ch.len(), 2);
    let electrons: f64 = ch
        .iter()
        .map(|c| c["window_electrons"].as_f64().unwrap())
        .sum();
    println!("collinear FD: window electrons up + down {electrons:.12}");
    assert!(case.0.join("spin/subspace_up_hr.dat").is_file());
    assert!(case.0.join("spin/subspace_down_hr.dat").is_file());
    // Fixed-moment FD: two channel chemical potentials, rejected.
    let moment = case.input(
        "moment",
        "ktime_reversal=false\n",
        &format!("[spin]\nmode='collinear'\ntotal_moment=0.5\n{FD}{sub}"),
    );
    fails_with(&case.run("subspace", &moment, "moment"), "fixed-moment");
    // crpa keeps its slice-1 spin rejection for FD collinear inputs.
    let crpa = case.input(
        "crpaspin",
        "ktime_reversal=false\n",
        &format!("[spin]\nmode='collinear'\n{FD}{sub}[crpa]\necut_chi_ha=2.0\n"),
    );
    fails_with(&case.run("crpa", &crpa, "crpaspin"), "collinear");
    // The wannier90 import builds insulator occupations: FD rejects.
    let w90 = case.input(
        "w90",
        "",
        &format!("{FD}[subspace]\nmethod='wannier90'\nk_mesh=[2,2,2]\nwannier_dir='none'\n"),
    );
    fails_with(&case.run("subspace", &w90, "w90"), "fixed (insulator)");
    // The other users of the context keep rejecting Fermi-Dirac inputs.
    let bands = case.input("bands", "", &format!("{FD}[bands]\npreset='cubic'\n"));
    fails_with(&case.run("bands", &bands, "bands"), "requires fixed mode");
}

#[test]
fn wannier90_route_equals_loewdin_crpa() {
    let case = Case::new("w90", 2.);
    let proj = "species='Xx'\norbitals=['sp3']\nk_mesh=[2,2,2]\nbands=12\n";
    // 1. Export the Bloch data (bands, A(k), M(k,b)) of 12 bands.
    let export = case.input("export", "", &format!("[subspace]\n{proj}seedname='toy'\n"));
    ok(&case.run("wannier-export", &export, "w90"));
    // 2. The Loewdin gauge of the atomic projection (window bands 1-8) in the
    //    Wannier90 layout, next to the export.
    let loew = case.input(
        "loew",
        "",
        &format!("[subspace]\n{proj}band_range=[1,8]\nwrite_gauge=true\n"),
    );
    ok(&case.run("subspace", &loew, "loew"));
    let rec = case.json("loew/subspace.json");
    assert_eq!(
        rec["outputs"]["gauge_mat"]["u_dis_mat"],
        "subspace_u_dis.mat"
    );
    let u_dis = fs::read_to_string(case.0.join("loew/subspace_u_dis.mat")).unwrap();
    assert_eq!(
        u_dis
            .lines()
            .nth(1)
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["8", "4", "12"],
        "num_kpts num_wann num_bands"
    );
    fs::copy(
        case.0.join("loew/subspace_u.mat"),
        case.0.join("w90/toy_u.mat"),
    )
    .unwrap();
    fs::copy(
        case.0.join("loew/subspace_u_dis.mat"),
        case.0.join("w90/toy_u_dis.mat"),
    )
    .unwrap();
    // 3. cRPA on both routes (grid frequencies: every U(i w) compared).
    let crpa = "[crpa]\necut_chi_ha=2.0\nband_block=4\nfrequencies='grid'\nfrequency_points=4\n";
    let a = case.input(
        "crpa_loew",
        "",
        &format!("[subspace]\n{proj}band_range=[1,8]\n{crpa}"),
    );
    ok(&case.run("crpa", &a, "crpa_loew"));
    let b = case.input(
        "crpa_w90",
        "",
        &format!("[subspace]\nmethod='wannier90'\nk_mesh=[2,2,2]\nseedname='toy'\nwannier_dir='w90'\n{crpa}"),
    );
    ok(&case.run("crpa", &b, "crpa_w90"));
    let ra = case.json("crpa_loew/crpa.json");
    let rb = case.json("crpa_w90/crpa.json");
    assert_eq!(rb["subspace_method"], "wannier90");
    assert_eq!(rb["settings"]["subspace_method"], "wannier90");
    assert!(ra.get("subspace_method").is_none());
    // Fixed occupations: the occupation floor is inactive and not recorded.
    assert!(ra["summary"].get("occupation_floor").is_none());
    let check = &rb["gauge_import_check"];
    let defect = check["max_relative_defect"].as_f64().unwrap();
    assert!(defect <= 1e-10, "gauge-import check {defect:e}");
    assert!(
        check["coefficients_bit_identical"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b.as_bool() == Some(true))
    );
    assert_eq!(rb["summary"]["n_orb"], 4);
    assert_eq!(rb["settings"]["bands"], 12);
    assert!(rb["summary"]["m0_defect"].as_f64().unwrap() < 1e-10);
    let mut worst: f64 = 0.;
    for name in ["crpa_U.csv", "crpa_V.csv"] {
        let d = max_rel(
            &tensor(&case.0.join("crpa_w90").join(name)),
            &tensor(&case.0.join("crpa_loew").join(name)),
        );
        println!("{name}: wannier90 route vs Loewdin route {d:.2e}");
        worst = worst.max(d);
    }
    let (x, y) = (reductions(&rb), reductions(&ra));
    assert_eq!(x.len(), y.len());
    let scale = y.iter().map(|v| v.abs()).fold(0., f64::max);
    let d = x
        .iter()
        .zip(&y)
        .map(|(p, q)| (p - q).abs())
        .fold(0., f64::max)
        / scale;
    println!(
        "Kanamori/Hubbard (bare + {} frequencies): wannier90 vs Loewdin {d:.2e}; static UU {} eV",
        rb["summary"]["screened"].as_array().unwrap().len(),
        rb["summary"]["screened_static"]["hubbard_UU_ev"]
    );
    worst = worst.max(d);
    assert!(worst < 1e-12, "routes differ by {worst:e}");
    // The imported route rejects a band count other than the gauge's.
    let bad = case.input(
        "bad",
        "",
        &format!("[subspace]\nmethod='wannier90'\nk_mesh=[2,2,2]\nseedname='toy'\nwannier_dir='w90'\nbands=10\n{crpa}"),
    );
    fails_with(&case.run("crpa", &bad, "bad"), "band count is the gauge's");
}
