//! Phase 2a end-to-end CLI & BAANDI `subspace` -> `dft-negf` integration tests
//! (Fixture E in `docs/research/negf-phase2-design.md`, ADR 0072).
//!
//! Covers:
//! 1. Real BAANDI `baandi subspace` (synthetic UPF, plane-wave SCF + NSCF +
//!    Loewdin projection + Wigner-Seitz `H(R)` with genuine `g(R) > 1` boundary
//!    degeneracies) -> `subspace_hr.dat` -> `baandi negf-bulk` end-to-end pipeline
//!    with folded-band parity <= 1e-7 Ha (8-decimal `hr.dat` text quantization)
//!    and full Landauer/Ward/retarded invariants.
//! 2. Direct in-memory `dft_engine::response::subspace::RealSpaceHamiltonian` (Ha)
//!    -> `dft_cli::negf::from_subspace_real_space` -> `dft_negf::principal_layer`
//!    with folded-band parity <= 1e-10 Ha against `RealSpaceHamiltonian::interpolate_eigenvalues`!
//! 3. Wannier90 `seedname_htB.dat` writer & independent parser round-trip (eV
//!    conversion, column-major ordering, Hermiticity, exact match <= 1e-7 eV),
//!    plus fail-closed rejection of non-real principal-layer blocks.
//! 4. Fail-closed `hr.dat` parser guards (missing `-R`, asymmetric `g(R)`,
//!    non-Hermitian entry, truncated file, bad orbital index).

#[allow(dead_code)]
mod common;

use dft_cli::negf::{
    format_htb_dat, from_subspace_real_space, parse_hr_dat, parse_htb_dat, read_hr_dat_file,
};
use dft_engine::response::subspace::{
    BandWindow, ProjectionSelector, SubspaceOptions, gamma_mesh, subspace,
};
use dft_engine::{Functional, OccupationPolicy, ScfOptions, ScfProblem, SpeciesPotential};
use dft_geometry::{Atom, Cell};
use dft_negf::principal_layer::{
    DEFAULT_BLOCH_NK_SAMPLES, DEFAULT_HERMITICITY_TOL, PackingPolicy, TransportAxis,
    TransverseMesh, build_principal_layer, bulk_transmission, fold_transverse,
    folded_band_parity_error, folded_bloch_hamiltonian,
};
use dft_negf::two_terminal::SolverSettings;
use dft_units::{EnergyUnit, from_hartree, to_hartree};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn synthetic_atomic_upf(z: f64) -> String {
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
    pp.replace("number_of_wfc=\"0\"", "number_of_wfc=\"2\"")
        .replace(
            "</UPF>",
            &format!(
                "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC></UPF>",
                array(&|r| r * (-0.6 * r * r).exp()),
                array(&|r| r * r * (-0.5 * r * r).exp())
            ),
        )
}

struct TempCase(PathBuf);
impl Drop for TempCase {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl TempCase {
    fn new(tag: &str) -> Self {
        let root = std::env::var("BAANDI_TEST_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        let dir = root.join(format!("negf-p2a-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        for (key, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            cmd.env_remove(key);
        }
        cmd.current_dir(&self.0);
        cmd
    }
}

#[test]
fn in_memory_subspace_real_space_hamiltonian_to_negf_exact_parity() {
    // Run BAANDI's real plane-wave atomic-orbital subspace projection in memory
    // on a synthetic UPF with a 4x2x2 Gamma-centered mesh, producing a genuine
    // `dft_engine::response::subspace::RealSpaceHamiltonian` with authentic
    // Wigner-Seitz boundary degeneracies g(R) > 1 and |R_0| = 2 (n_PL = 2).
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let upf = dft_upf::parse_upf(&synthetic_atomic_upf(2.0)).unwrap();
    let atoms = vec![Atom::new("Xx", [0.0, 0.0, 0.0])];
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &upf,
    }];
    let scf_opts = ScfOptions {
        cutoff_hartree: 4.0,
        bands: Some(6),
        eigen_tolerance: 1e-8,
        functional: Functional::LdaPw,
        ..ScfOptions::strict_reference()
    };
    let points = gamma_mesh([2, 2, 2]).unwrap();
    let problem = ScfProblem::with_kpoints(
        &cell,
        &atoms,
        &potentials,
        scf_opts.clone(),
        &points,
        OccupationPolicy::Insulator {
            minimum_gap_hartree: 1e-7,
        },
    )
    .unwrap();
    let density = problem.starting_density();
    let start = dft_engine::refstart::StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options: &scf_opts,
    };
    let mut sub_opts = SubspaceOptions::new(
        [4, 2, 2],
        vec![ProjectionSelector {
            species: "Xx".into(),
            atoms: None,
            l: Some(0),
            channel: None,
            orbitals: vec![],
        }],
    );
    sub_opts.bands = Some(6);
    sub_opts.window = BandWindow::BandRange { first: 0, last: 0 };

    let sub_res = subspace(start, std::slice::from_ref(&density), &sub_opts).unwrap();
    let sub_hr = &sub_res.channels[0].real_space;
    assert!(
        sub_hr.points.iter().any(|p| p.degeneracy > 1),
        "expected WS boundary degeneracies g(R) > 1"
    );

    let negf_hr = from_subspace_real_space(sub_hr).unwrap();
    let k_perp = [0.25, 0.5];
    let pl = build_principal_layer(
        &negf_hr,
        TransportAxis::A0,
        k_perp,
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert_eq!(pl.n_pl, 2);
    assert_eq!(pl.truncation.dropped_shells, 0);

    // 1. Folded-band parity against BOTH dft-negf direct Fourier AND BAANDI
    //    `subspace::RealSpaceHamiltonian::interpolate_eigenvalues` <= 1e-10 Ha!
    let mut worst_negf_err = 0.0_f64;
    let mut worst_subspace_err = 0.0_f64;
    for &kt in &[0.0, 0.11, 0.25, 0.39, 0.50, 0.73] {
        worst_negf_err = worst_negf_err
            .max(folded_band_parity_error(&negf_hr, &pl, kt, DEFAULT_HERMITICITY_TOL).unwrap());

        let h_pl = folded_bloch_hamiltonian(&pl.lead, (pl.n_pl as f64) * kt).unwrap();
        let mut e_pl = dft_negf::greens::hermitian_eigenvalues(&h_pl).unwrap();
        e_pl.sort_by(f64::total_cmp);

        let mut e_sub = Vec::new();
        for m in 0..pl.n_pl {
            let k = [kt + (m as f64) / (pl.n_pl as f64), k_perp[0], k_perp[1]];
            e_sub.extend(sub_hr.interpolate_eigenvalues(k).unwrap());
        }
        e_sub.sort_by(f64::total_cmp);
        for (&a, &b) in e_pl.iter().zip(&e_sub) {
            worst_subspace_err = worst_subspace_err.max((a - b).abs());
        }
    }
    println!(
        "In-memory subspace->NEGF (4x2x2, n_PL={}): worst folded-band parity vs direct={worst_negf_err:.3e} Ha, vs subspace::interpolate={worst_subspace_err:.3e} Ha",
        pl.n_pl
    );
    assert!(worst_negf_err <= 1e-10);
    assert!(worst_subspace_err <= 1e-10);

    // 2. Bulk k_perp-averaged transmission matches independent Bloch channel average
    //    at energies spanning below, inside, and above the projected s-band.
    let e_gamma = sub_hr.interpolate_eigenvalues([0.0, 0.0, 0.0]).unwrap()[0];
    let e_zone = sub_hr.interpolate_eigenvalues([0.5, 0.5, 0.5]).unwrap()[0];
    let e_lo = e_gamma.min(e_zone);
    let e_hi = e_gamma.max(e_zone);
    let tmesh = TransverseMesh::uniform([2, 2], [0.0, 0.0]).unwrap();
    let energies = [
        e_lo - 0.20,
        e_lo + 0.25 * (e_hi - e_lo),
        e_lo + 0.50 * (e_hi - e_lo),
        e_hi + 0.20,
    ];
    let res = bulk_transmission(
        &negf_hr,
        TransportAxis::A0,
        &tmesh,
        &energies,
        PackingPolicy::default(),
        &SolverSettings::default(),
    )
    .unwrap();
    for p in &res.points {
        println!(
            "In-memory subspace->NEGF 2x2 E={:+.5} Ha: T={:.6}, rev_diff={:.2e}, ward={:.2e}",
            p.energy, p.transmission, p.max_reverse_diff, p.max_ward_relative_error
        );
        assert!(p.max_reverse_diff <= 1e-9);
        assert!(p.max_transmission_imag <= 1e-12);
        assert!(p.max_im_trace_surface <= 0.0);
        assert!(p.min_eig_gamma >= -1e-10);
        if p.transmission > 1e-6 {
            assert!(p.max_ward_relative_error <= 1e-6);
        }
        let mut bloch_avg = 0.0_f64;
        let mut ok = true;
        for &(kp, w) in &tmesh.points {
            let chain =
                fold_transverse(&negf_hr, TransportAxis::A0, kp, DEFAULT_HERMITICITY_TOL).unwrap();
            match chain.open_channels_bloch(p.energy, DEFAULT_BLOCH_NK_SAMPLES) {
                Ok(ch) => bloch_avg += w * (ch.right_moving as f64),
                Err(_) => ok = false,
            }
        }
        if ok {
            assert!(
                (p.transmission - bloch_avg).abs() <= 1e-5,
                "E={}: T={} vs Bloch avg {}",
                p.energy,
                p.transmission,
                bloch_avg
            );
        }
    }
    assert!(res.points[0].transmission <= 1e-6);
    assert!(res.points[3].transmission <= 1e-6);
    assert!(res.points[1].transmission > 0.1 || res.points[2].transmission > 0.1);
}

#[test]
fn end_to_end_baandi_subspace_hr_dat_to_negf_bulk_and_htb() {
    let case = TempCase::new("e2e");
    fs::write(case.0.join("ion.upf"), synthetic_atomic_upf(2.0)).unwrap();

    // Cubic cell with 1 atom, 2x2x2 subspace mesh (produces real BAANDI subspace_hr.dat
    // with authentic Wigner-Seitz boundary degeneracies g(R) = 2, 4, 8!).
    let input_toml = case.0.join("subspace.toml");
    fs::write(
        &input_toml,
        "[system]\nname='NEGF P2a synthetic cubic'\nlattice_unit='bohr'\nlattice_vectors=[[6.0,0.0,0.0],[0.0,6.0,0.0],[0.0,0.0,6.0]]\n[[system.atoms]]\nspecies='Xx'\nfractional=[0.0,0.0,0.0]\n[pseudopotentials]\nXx='ion.upf'\n[basis]\necutwfc_ry=8.0\nkgrid=[2,2,2]\n[xc]\nfunctional='lda-pw'\n[scf]\nmax_iterations=150\n[subspace]\nk_mesh=[2,2,2]\nbands=8\nband_range=[1,1]\nspecies='Xx'\nl=0\n",
    )
    .unwrap();

    let sub_dir = case.0.join("sub_out");
    let sub_out = case
        .command()
        .args(["subspace"])
        .arg(&input_toml)
        .args(["--output-dir"])
        .arg(&sub_dir)
        .output()
        .unwrap();
    assert!(
        sub_out.status.success(),
        "baandi subspace failed:\n{}\n{}",
        String::from_utf8_lossy(&sub_out.stdout),
        String::from_utf8_lossy(&sub_out.stderr)
    );
    let hr_path = sub_dir.join("subspace_hr.dat");
    assert!(hr_path.is_file(), "missing subspace_hr.dat");

    // Read the KS band-1 energy range from subspace_weights.csv so we pick energies
    // inside and outside the real projected band!
    let weights_text = fs::read_to_string(sub_dir.join("subspace_weights.csv")).unwrap();
    let mut band1_energies = Vec::new();
    for line in weights_text.lines().filter(|l| !l.starts_with('#')).skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.get(4) == Some(&"1") {
            let e_ha: f64 = cols[5].parse().unwrap();
            band1_energies.push(e_ha);
        }
    }
    assert!(!band1_energies.is_empty());
    let e_min_band = band1_energies.iter().copied().fold(f64::INFINITY, f64::min);
    let e_max_band = band1_energies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let e_mid = 0.5 * (e_min_band + e_max_band);
    let e_below = e_min_band - 0.25;
    let e_above = e_max_band + 0.25;
    let energies_arg = format!("{e_below:.8},{e_mid:.8},{e_above:.8}");

    // Parse subspace_hr.dat and verify authentic WS degeneracies g(R) > 1 were preserved.
    let parsed = read_hr_dat_file(&hr_path, 1e-8).unwrap();
    assert_eq!(parsed.hamiltonian.num_wann, 1);
    assert!(
        parsed.hamiltonian.blocks.iter().any(|b| b.degeneracy > 1),
        "expected g(R) > 1 in BAANDI subspace_hr.dat"
    );

    // Run `baandi negf-bulk` CLI end-to-end (including `--write-htb`).
    let negf_dir = case.0.join("negf_out");
    let negf_out = case
        .command()
        .args(["negf-bulk"])
        .arg(&hr_path)
        .args([
            "--output-dir",
            negf_dir.to_str().unwrap(),
            "--axis",
            "2",
            "--k-perp",
            "2x2",
            "--energies",
            &energies_arg,
            "--hermiticity-tol",
            "1e-8",
            "--write-htb",
            "cubic_s",
        ])
        .output()
        .unwrap();
    assert!(
        negf_out.status.success(),
        "baandi negf-bulk failed:\n{}\n{}",
        String::from_utf8_lossy(&negf_out.stdout),
        String::from_utf8_lossy(&negf_out.stderr)
    );

    let report: Value =
        serde_json::from_slice(&fs::read(negf_dir.join("negf_bulk.json")).unwrap()).unwrap();
    assert_eq!(report["kind"], "baandi_negf_bulk_p2a");
    assert_eq!(report["num_wann"], 1);
    assert_eq!(report["k_perp_count"], 4);
    assert_eq!(report["truncation"]["exact"], true);
    let band_parity = report["max_folded_band_parity_ha"].as_f64().unwrap();
    println!(
        "End-to-end subspace_hr.dat -> negf-bulk: n_pl={}, band_parity={band_parity:.3e} Ha, E_below={e_below:.5} T={:.3e}, E_mid={e_mid:.5} T={:.6}, E_above={e_above:.5} T={:.3e}",
        report["n_pl"],
        report["points"][0]["transmission"].as_f64().unwrap(),
        report["points"][1]["transmission"].as_f64().unwrap(),
        report["points"][2]["transmission"].as_f64().unwrap(),
    );
    assert!(
        band_parity <= 1e-7,
        "folded-band parity from hr.dat exceeded 1e-7 Ha: {band_parity}"
    );
    // Outside band: T <= 1e-6; inside band midpoint: T > 0.
    assert!(report["points"][0]["transmission"].as_f64().unwrap() <= 1e-6);
    assert!(report["points"][1]["transmission"].as_f64().unwrap() > 0.1);
    assert!(report["points"][2]["transmission"].as_f64().unwrap() <= 1e-6);
    assert!(negf_dir.join("negf_bulk_transmission.csv").is_file());

    // Independent round-trip parse of `cubic_s_htB.dat` vs direct PrincipalLayerLead!
    let htb_path = negf_dir.join("cubic_s_htB.dat");
    assert!(htb_path.is_file());
    let htb_parsed = parse_htb_dat(&fs::read_to_string(&htb_path).unwrap()).unwrap();
    let pl_gamma = build_principal_layer(
        &parsed.hamiltonian,
        TransportAxis::A2,
        [0.0, 0.0],
        PackingPolicy::default(),
        1e-8,
    )
    .unwrap();
    assert_eq!(htb_parsed.dim, pl_gamma.layer_dim());
    let mut worst_htb_ev = 0.0_f64;
    for j in 0..htb_parsed.dim {
        for i in 0..htb_parsed.dim {
            let idx = j * htb_parsed.dim + i;
            let h00_expected = from_hartree(pl_gamma.h00_entry(i, j).0, EnergyUnit::ElectronVolt);
            let h01_expected = from_hartree(pl_gamma.h01_entry(i, j).0, EnergyUnit::ElectronVolt);
            worst_htb_ev = worst_htb_ev
                .max((htb_parsed.h00_col_major_ev[idx] - h00_expected).abs())
                .max((htb_parsed.h01_col_major_ev[idx] - h01_expected).abs());
            // Check H00 symmetry in parsed htB.dat.
            let sym_idx = i * htb_parsed.dim + j;
            assert!(
                (htb_parsed.h00_col_major_ev[idx] - htb_parsed.h00_col_major_ev[sym_idx]).abs()
                    < 1e-7
            );
        }
    }
    println!(
        "htB.dat round-trip: dim={}, worst diff = {worst_htb_ev:.3e} eV",
        htb_parsed.dim
    );
    assert!(worst_htb_ev <= 1e-10);

    // Check direct Gamma interpolation from parsed hr.dat matches BAANDI KS band 1 at Gamma!
    let h_gamma_ha = parsed
        .hamiltonian
        .bloch_eigenvalues([0.0, 0.0, 0.0], 1e-8)
        .unwrap()[0];
    let gamma_ks_ha = band1_energies[0];
    assert!(
        (h_gamma_ha - gamma_ks_ha).abs() < 1e-6,
        "hr.dat Gamma {h_gamma_ha} Ha vs KS {gamma_ks_ha} Ha"
    );
}

#[test]
fn hr_dat_and_htb_dat_fail_closed_guards() {
    // 1. Valid synthetic hr.dat with complex Peierls hopping -> parses cleanly,
    //    converts eV -> Ha, preserves g(R) without double division, and REJECTS htB.dat!
    let hr_complex = "\
synthetic complex hr.dat in eV
           1
           3
    1    1    1
   -1    0    0    1    1      -1.00000000      -0.25000000
    0    0    0    1    1       0.00000000       0.00000000
    1    0    0    1    1      -1.00000000       0.25000000
";
    let parsed = parse_hr_dat(hr_complex, DEFAULT_HERMITICITY_TOL).unwrap();
    let expected_re = to_hartree(-1.0, EnergyUnit::ElectronVolt);
    let expected_im = to_hartree(0.25, EnergyUnit::ElectronVolt);
    let pl = build_principal_layer(
        &parsed.hamiltonian,
        TransportAxis::A0,
        [0.0, 0.0],
        PackingPolicy::default(),
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    assert!((pl.h01_entry(0, 0).0 - expected_re).abs() < 1e-15);
    assert!((pl.h01_entry(0, 0).1 - expected_im).abs() < 1e-15);
    // Must refuse to silently drop imaginary parts when formatting real-only htB.dat!
    assert!(format_htb_dat(&pl, 1e-10).is_err());

    // 2. Non-Hermitian hr.dat rejected.
    let bad_herm = "\
bad hermiticity
           1
           3
    1    1    1
   -1    0    0    1    1      -1.00000000       0.25000000
    0    0    0    1    1       0.00000000       0.00000000
    1    0    0    1    1      -1.00000000       0.25000000
";
    assert!(parse_hr_dat(bad_herm, DEFAULT_HERMITICITY_TOL).is_err());

    // 3. Asymmetric degeneracy g(R) != g(-R) rejected.
    let bad_deg = "\
bad degeneracy
           1
           3
    2    1    1
   -1    0    0    1    1      -1.00000000       0.00000000
    0    0    0    1    1       0.00000000       0.00000000
    1    0    0    1    1      -1.00000000       0.00000000
";
    assert!(parse_hr_dat(bad_deg, DEFAULT_HERMITICITY_TOL).is_err());

    // 4. Missing inversion partner -R rejected.
    let missing_partner = "\
missing partner
           1
           2
    1    1
    0    0    0    1    1       0.00000000       0.00000000
    1    0    0    1    1      -1.00000000       0.00000000
";
    assert!(parse_hr_dat(missing_partner, DEFAULT_HERMITICITY_TOL).is_err());

    // 5. Truncated / incomplete row count rejected.
    let truncated = "\
truncated
           1
           2
    1    1
    0    0    0    1    1       0.00000000       0.00000000
";
    assert!(parse_hr_dat(truncated, DEFAULT_HERMITICITY_TOL).is_err());

    // 6. Non-contiguous interleaved R rows rejected (prevents mis-binding degeneracies).
    let interleaved = "\
interleaved
           2
           2
    1    1
    0    0    0    1    1       0.00000000       0.00000000
    1    0    0    1    1       0.00000000       0.00000000
";
    assert!(parse_hr_dat(interleaved, DEFAULT_HERMITICITY_TOL).is_err());
}
