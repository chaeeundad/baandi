//! S4c CLI integration test: `symmetry.mode = "auto"` with `[mixed_basis]`
//! (fixed-occupation and Fermi-Dirac, automatic symmetry-compatible augmentation grid
//! and analytic forces including Pulay term).

use serde_json::Value;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "baandi-mixed-basis-sym-cli-{}-{name}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_synthetic_pbe_upf(dir: &Path, filename: &str) -> PathBuf {
    let path = dir.join(filename);
    let points = 161usize;
    let z = 2.0;
    let rc = 0.75;
    let end = 12.0;
    let r0 = 0.02;
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            let s = (rv / rc).tanh();
            if rv < 1e-12 {
                -2.0 * z / rc
            } else {
                -2.0 * z * s / rv
            }
        })
        .collect();
    let beta_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.4 * rv * rv).exp()).collect();
    let beta_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-1.1 * rv * rv).exp())
        .collect();
    let chi_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.2 * rv * rv).exp()).collect();
    let chi_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-0.9 * rv * rv).exp())
        .collect();
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| 4.0 * PI * rv * rv * 0.25 * (-1.1 * rv * rv).exp())
        .collect();
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC S4C CLI SYMMETRY TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="PBE"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>1.8 0.0 0.0 2.4</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>
<PP_PSWFC>
<PP_CHI.1 l="0" label="1s" occupation="2">{}</PP_CHI.1>
<PP_CHI.2 l="1" label="2p" occupation="0">{}</PP_CHI.2>
</PP_PSWFC>
</UPF>"#,
        fmt_arr(&r),
        fmt_arr(&rab),
        fmt_arr(&local),
        fmt_arr(&beta_s),
        fmt_arr(&beta_p),
        fmt_arr(&rhoatom),
        fmt_arr(&chi_s),
        fmt_arr(&chi_p),
    );
    fs::write(&path, xml).unwrap();
    path
}

fn run_baandi(input: &Path, out: &Path) -> Value {
    let res = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .arg("run")
        .arg(input)
        .arg("--output-dir")
        .arg(out)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "baandi run failed for {}:\nstdout:\n{}\nstderr:\n{}",
        input.display(),
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );
    serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap()
}

fn sym_toml(upf_name: &str, sym_mode: &str, extra: &str) -> String {
    format!(
        r#"[system]
name = "mixed_basis_sym_cli"
lattice_unit = "bohr"
lattice_vectors = [[6.5, 0.0, 0.0], [0.0, 6.5, 0.0], [0.0, 0.0, 6.5]]

[[system.atoms]]
species = "He"
fractional = [0.21, 0.21, 0.21]

[[system.atoms]]
species = "He"
fractional = [0.79, 0.79, 0.79]

[pseudopotentials]
He = "{upf_name}"

[basis]
ecutwfc_ry = 4.0
kgrid = [2, 2, 2]
kshift = [0.5, 0.5, 0.5]

[symmetry]
mode = "{sym_mode}"

[xc]
functional = "pbe"

[scf]
max_iterations = 80
standard_threshold_ha = 1e-11
mixing_beta = 0.4

[mixed_basis]
ecutaug_ry = 9.0
enrichment = "pswfc"
dense_solver_max_dim = 768

[output]
forces = true
{extra}
"#
    )
}

fn max_json_force_diff(a: &Value, b: &Value) -> f64 {
    let va = a.as_array().unwrap();
    let vb = b.as_array().unwrap();
    assert_eq!(va.len(), vb.len());
    va.iter()
        .zip(vb)
        .flat_map(|(fa, fb)| {
            let ca = fa.as_array().unwrap();
            let cb = fb.as_array().unwrap();
            (0..3).map(move |i| (ca[i].as_f64().unwrap() - cb[i].as_f64().unwrap()).abs())
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn cli_mixed_basis_symmetry_auto_matches_off_fixed_and_fermi_dirac() {
    let root = temp_dir("fixed_and_fd");
    write_synthetic_pbe_upf(&root, "he_pbe.xml");

    // 1. Fixed occupations (automatic FFT grid promotion on 4 * ecutaug_ry).
    let off_in = root.join("fixed_off.toml");
    let auto_in = root.join("fixed_auto.toml");
    fs::write(&off_in, sym_toml("he_pbe.xml", "off", "")).unwrap();
    fs::write(&auto_in, sym_toml("he_pbe.xml", "auto", "")).unwrap();

    let j_off = run_baandi(&off_in, &root.join("out_fixed_off"));
    let j_auto = run_baandi(&auto_in, &root.join("out_fixed_auto"));

    assert_eq!(j_off["convergence"]["converged"], serde_json::json!(true));
    assert_eq!(j_auto["convergence"]["converged"], serde_json::json!(true));
    assert!(
        j_auto["reference_scf"]["symmetry"]["group_order"]
            .as_u64()
            .unwrap()
            >= 6
    );
    assert!(
        j_auto["reference_scf"]["symmetry"]["irreducible_k_count"]
            .as_u64()
            .unwrap()
            < 8
    );

    let e_off = j_off["total_energy"]["ha"].as_f64().unwrap();
    let e_auto = j_auto["total_energy"]["ha"].as_f64().unwrap();
    assert!(
        (e_auto - e_off).abs() < 1e-9,
        "CLI fixed symmetry energy mismatch: auto={e_auto:.12}, off={e_off:.12}"
    );
    let f_diff = max_json_force_diff(&j_auto["forces"]["values"], &j_off["forces"]["values"]);
    assert!(
        f_diff < 1e-7,
        "CLI fixed symmetry total force mismatch: {f_diff:.3e} Ha/Bohr"
    );
    let pulay_diff = max_json_force_diff(
        &j_auto["forces"]["per_term"]["pulay"],
        &j_off["forces"]["per_term"]["pulay"],
    );
    assert!(
        pulay_diff < 1e-7,
        "CLI fixed symmetry Pulay force mismatch: {pulay_diff:.3e} Ha/Bohr"
    );

    // 2. Fermi-Dirac occupations with symmetry.mode = "auto".
    let fd_extra = "\n[occupations]\nmode = \"fermi_dirac\"\nsmearing_ev = 0.25\nband_cap = 6\n";
    let fd_off_in = root.join("fd_off.toml");
    let fd_auto_in = root.join("fd_auto.toml");
    fs::write(&fd_off_in, sym_toml("he_pbe.xml", "off", fd_extra)).unwrap();
    fs::write(&fd_auto_in, sym_toml("he_pbe.xml", "auto", fd_extra)).unwrap();

    let j_fd_off = run_baandi(&fd_off_in, &root.join("out_fd_off"));
    let j_fd_auto = run_baandi(&fd_auto_in, &root.join("out_fd_auto"));

    assert_eq!(
        j_fd_off["convergence"]["converged"],
        serde_json::json!(true)
    );
    assert_eq!(
        j_fd_auto["convergence"]["converged"],
        serde_json::json!(true)
    );
    assert!(
        j_fd_auto["reference_scf"]["symmetry"]["irreducible_k_count"]
            .as_u64()
            .unwrap()
            < 8
    );

    let fe_off = j_fd_off["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    let fe_auto = j_fd_auto["thermodynamics"]["free_energy_ha"]
        .as_f64()
        .unwrap();
    assert!(
        (fe_auto - fe_off).abs() < 1e-9,
        "CLI FD symmetry free energy mismatch: auto={fe_auto:.12}, off={fe_off:.12}"
    );
    let fd_f_diff = max_json_force_diff(
        &j_fd_auto["forces"]["values"],
        &j_fd_off["forces"]["values"],
    );
    assert!(
        fd_f_diff < 1e-7,
        "CLI FD symmetry force mismatch: {fd_f_diff:.3e} Ha/Bohr"
    );

    fs::remove_dir_all(&root).unwrap();
}

fn run_subcmd(subcmd: &str, input: &Path, out: &Path) {
    let res = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .arg(subcmd)
        .arg(input)
        .arg("--output-dir")
        .arg(out)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .env("BAANDI_BINARY_HASH_CACHE", "off")
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "baandi {subcmd} failed for {}:\nstdout:\n{}\nstderr:\n{}",
        input.display(),
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );
}

fn diamond_fcc_toml(upf_name: &str, sym_mode: &str, fft_grid_line: &str, extra: &str) -> String {
    format!(
        r#"[system]
name = "mixed_basis_diamond_fcc_sym"
lattice_unit = "bohr"
lattice_vectors = [[0.0, 5.13, 5.13], [5.13, 0.0, 5.13], [5.13, 5.13, 0.0]]

[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]

[[system.atoms]]
species = "He"
fractional = [0.25, 0.25, 0.25]

[pseudopotentials]
He = "{upf_name}"

[basis]
ecutwfc_ry = 4.0
kgrid = [2, 2, 2]
kshift = [0.0, 0.0, 0.0]
{fft_grid_line}

[symmetry]
mode = "{sym_mode}"

[xc]
functional = "pbe"

[scf]
nbands = 6
max_iterations = 80
standard_threshold_ha = 1e-11
mixing_beta = 0.4

[mixed_basis]
ecutaug_ry = 9.0
enrichment = "pswfc"
dense_solver_max_dim = 0

[output]
forces = true
{extra}
"#
    )
}

fn frac_eq_mod1(a: &[f64; 3], b: &[f64; 3]) -> bool {
    (0..3).all(|i| {
        let mut d = (a[i] - b[i]).rem_euclid(1.0);
        if d > 0.5 {
            d -= 1.0;
        }
        d.abs() < 1e-9
    })
}

fn extract_k_eigs(results: &Value) -> Vec<([f64; 3], Vec<f64>)> {
    results["kpoints"]["points"]
        .as_array()
        .expect("kpoints.points array in results.json")
        .iter()
        .map(|k| {
            let f = k["fractional"].as_array().unwrap();
            let frac = [
                f[0].as_f64().unwrap(),
                f[1].as_f64().unwrap(),
                f[2].as_f64().unwrap(),
            ];
            let eigs: Vec<f64> = k["eigenvalues"]["ha"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            (frac, eigs)
        })
        .collect()
}

fn max_nested_2d_diff(a: &Value, b: &Value) -> f64 {
    let va = a.as_array().unwrap();
    let vb = b.as_array().unwrap();
    assert_eq!(va.len(), vb.len());
    va.iter()
        .zip(vb)
        .flat_map(|(ra, rb)| {
            let ea = ra.as_array().unwrap();
            let eb = rb.as_array().unwrap();
            assert_eq!(ea.len(), eb.len());
            ea.iter()
                .zip(eb)
                .map(|(x, y)| (x.as_f64().unwrap() - y.as_f64().unwrap()).abs())
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn cli_mixed_basis_diamond_fcc_symmetry_grid_promotion_and_postscf() {
    let root = temp_dir("diamond_fcc_postscf");
    let upf_path = write_synthetic_pbe_upf(&root, "he_pbe.xml");
    let upf_sha = dft_cli::run::sha256(&fs::read(&upf_path).unwrap());

    // 1. Unpromoted baseline (symmetry = off, no explicit fft_grid) -> 15^3 augmentation grid, 8 k-points.
    let off_default_in = root.join("diamond_off_default.toml");
    fs::write(
        &off_default_in,
        diamond_fcc_toml("he_pbe.xml", "off", "", ""),
    )
    .unwrap();
    let out_off_default = root.join("out_off_default");
    let j_off_default = run_baandi(&off_default_in, &out_off_default);
    assert_eq!(
        j_off_default["basis"]["fft_grid"],
        serde_json::json!([15, 15, 15]),
        "unpromoted diamond-FCC augmentation grid must be 15^3"
    );
    assert_eq!(
        j_off_default["kpoints"]["count"],
        serde_json::json!(8),
        "symmetry=off must solve all 8 full-BZ k-points"
    );

    // 2. Auto symmetry (no explicit fft_grid) -> nonsymmorphic Fd-3m promotes 15^3 -> 16^3 and reduces 8 -> 3 k-points.
    let auto_in = root.join("diamond_auto.toml");
    let auto_toml = diamond_fcc_toml("he_pbe.xml", "auto", "", "");
    let auto_sha = dft_cli::run::sha256(auto_toml.as_bytes());
    fs::write(&auto_in, &auto_toml).unwrap();
    let out_auto = root.join("out_auto");
    let j_auto = run_baandi(&auto_in, &out_auto);
    let dens_auto: Value =
        serde_json::from_str(&fs::read_to_string(out_auto.join("density.json")).unwrap()).unwrap();

    assert_eq!(j_auto["convergence"]["converged"], serde_json::json!(true));
    assert_eq!(
        j_auto["basis"]["fft_grid"],
        serde_json::json!([16, 16, 16]),
        "symmetry=auto must promote diamond-FCC augmentation grid 15^3 -> 16^3"
    );
    assert_eq!(
        dens_auto["fft_grid"],
        serde_json::json!([16, 16, 16]),
        "density.json must record the promoted 16^3 augmentation grid"
    );
    assert_eq!(
        j_auto["reference_scf"]["symmetry"]["group_order"],
        serde_json::json!(48)
    );
    assert_eq!(
        j_auto["reference_scf"]["symmetry"]["irreducible_k_count"],
        serde_json::json!(3)
    );
    assert_eq!(j_auto["kpoints"]["count"], serde_json::json!(3));

    // 3. Matched-grid control (symmetry = off, explicit fft_grid = [16, 16, 16], 8 k-points).
    let off16_in = root.join("diamond_off16.toml");
    let off16_toml = diamond_fcc_toml("he_pbe.xml", "off", "fft_grid = [16, 16, 16]", "");
    let off16_sha = dft_cli::run::sha256(off16_toml.as_bytes());
    fs::write(&off16_in, &off16_toml).unwrap();
    let out_off16 = root.join("out_off16");
    let j_off16 = run_baandi(&off16_in, &out_off16);
    assert_eq!(j_off16["convergence"]["converged"], serde_json::json!(true));
    assert_eq!(
        j_off16["basis"]["fft_grid"],
        serde_json::json!([16, 16, 16])
    );
    assert_eq!(j_off16["kpoints"]["count"], serde_json::json!(8));

    let e_auto = j_auto["total_energy"]["ha"].as_f64().unwrap();
    let e_off16 = j_off16["total_energy"]["ha"].as_f64().unwrap();
    let de = (e_auto - e_off16).abs();
    assert!(
        de < 1e-10,
        "diamond-FCC SCF |E_auto(3k,16^3) - E_off(8k,16^3)| = {de:.3e} Ha >= 1e-10"
    );
    let df = max_json_force_diff(&j_auto["forces"]["values"], &j_off16["forces"]["values"]);
    assert!(
        df < 1e-8,
        "diamond-FCC SCF max|F_auto - F_off16| = {df:.3e} Ha/Bohr >= 1e-8"
    );
    let df_pulay = max_json_force_diff(
        &j_auto["forces"]["per_term"]["pulay"],
        &j_off16["forces"]["per_term"]["pulay"],
    );
    assert!(
        df_pulay < 1e-8,
        "diamond-FCC SCF max|F_pulay_auto - F_pulay_off16| = {df_pulay:.3e} Ha/Bohr >= 1e-8"
    );

    // Compare strictly converged occupied SCF eigenvalues (2 occupied bands for 4 valence e-)
    // at every IBZ k-point against the matching full-BZ k-point on 16^3.
    // (Unoccupied buffer bands are verified strictly across all 6 bands in `bands` and `nscf` below.)
    let occupied = 2usize;
    let k_eigs_auto = extract_k_eigs(&j_auto);
    let k_eigs_off16 = extract_k_eigs(&j_off16);
    let mut max_scf_deig = 0.0_f64;
    for (k_ibz, eigs_ibz) in &k_eigs_auto {
        let (_, eigs_full) = k_eigs_off16
            .iter()
            .find(|(kf, _)| frac_eq_mod1(k_ibz, kf))
            .unwrap_or_else(|| panic!("IBZ k-point {k_ibz:?} not found in full-BZ mesh"));
        assert_eq!(eigs_ibz.len(), eigs_full.len());
        for (ea, eb) in eigs_ibz.iter().zip(eigs_full).take(occupied) {
            max_scf_deig = max_scf_deig.max((ea - eb).abs());
        }
    }
    assert!(
        max_scf_deig < 1e-8,
        "diamond-FCC SCF IBZ vs full-BZ(16^3) occupied max|deig| = {max_scf_deig:.3e} Ha >= 1e-8"
    );

    // 4. Post-SCF `bands`: symmetry=auto (promoted 16^3) vs symmetry=off (explicit 16^3).
    let bands_block = "\n[bands]\npoints = [[\"G\", [0.0, 0.0, 0.0]], [\"X\", [0.5, 0.0, 0.5]], [\"L\", [0.5, 0.5, 0.5]]]\npoints_per_segment = 3\nnbands = 6\neigen_tolerance_ha = 1e-9\n";
    let bands_auto_in = root.join("bands_auto.toml");
    let bands_off16_in = root.join("bands_off16.toml");
    fs::write(
        &bands_auto_in,
        diamond_fcc_toml("he_pbe.xml", "auto", "", bands_block),
    )
    .unwrap();
    fs::write(
        &bands_off16_in,
        diamond_fcc_toml("he_pbe.xml", "off", "fft_grid = [16, 16, 16]", bands_block),
    )
    .unwrap();
    let out_bands_auto = root.join("out_bands_auto");
    let out_bands_off16 = root.join("out_bands_off16");
    run_subcmd("bands", &bands_auto_in, &out_bands_auto);
    run_subcmd("bands", &bands_off16_in, &out_bands_off16);
    for f in [
        "bands.csv",
        "bands.dat.gnu",
        "EIGENVAL",
        "bands.json",
        "bands.svg",
    ] {
        assert!(out_bands_auto.join(f).exists(), "missing bands output {f}");
    }
    let jb_auto: Value =
        serde_json::from_str(&fs::read_to_string(out_bands_auto.join("bands.json")).unwrap())
            .unwrap();
    let jb_off16: Value =
        serde_json::from_str(&fs::read_to_string(out_bands_off16.join("bands.json")).unwrap())
            .unwrap();
    let max_bands_deig = max_nested_2d_diff(
        &jb_auto["band_data"]["eigenvalues_ha"][0],
        &jb_off16["band_data"]["eigenvalues_ha"][0],
    );
    assert!(
        max_bands_deig < 1e-8,
        "bands auto(16^3) vs off(16^3) max|deig| = {max_bands_deig:.3e} Ha >= 1e-8"
    );

    // 5. Post-SCF `nscf`: symmetry=auto (promoted 16^3) vs symmetry=off (explicit 16^3).
    let nscf_block = "\n[nscf]\nk_mesh = [2, 2, 2]\nbands = 6\nband_solver = \"davidson\"\neigen_tolerance_ha = 1e-9\n";
    let nscf_auto_in = root.join("nscf_auto.toml");
    let nscf_off16_in = root.join("nscf_off16.toml");
    fs::write(
        &nscf_auto_in,
        diamond_fcc_toml("he_pbe.xml", "auto", "", nscf_block),
    )
    .unwrap();
    fs::write(
        &nscf_off16_in,
        diamond_fcc_toml("he_pbe.xml", "off", "fft_grid = [16, 16, 16]", nscf_block),
    )
    .unwrap();
    let out_nscf_auto = root.join("out_nscf_auto");
    let out_nscf_off16 = root.join("out_nscf_off16");
    run_subcmd("nscf", &nscf_auto_in, &out_nscf_auto);
    run_subcmd("nscf", &nscf_off16_in, &out_nscf_off16);
    for f in [
        "nscf.json",
        "nscf_eigenvalues.csv",
        "EIGENVAL",
        "results.json",
    ] {
        assert!(out_nscf_auto.join(f).exists(), "missing nscf output {f}");
    }
    let jn_auto: Value =
        serde_json::from_str(&fs::read_to_string(out_nscf_auto.join("nscf.json")).unwrap())
            .unwrap();
    let jn_off16: Value =
        serde_json::from_str(&fs::read_to_string(out_nscf_off16.join("nscf.json")).unwrap())
            .unwrap();
    let max_nscf_deig = max_nested_2d_diff(
        &jn_auto["band_data"]["eigenvalues_ha"][0],
        &jn_off16["band_data"]["eigenvalues_ha"][0],
    );
    assert!(
        max_nscf_deig < 1e-8,
        "nscf auto(16^3) vs off(16^3) max|deig| = {max_nscf_deig:.3e} Ha >= 1e-8"
    );

    // 6. Post-SCF `dos`: symmetry=auto (promoted 16^3) vs symmetry=off (explicit 16^3).
    let dos_block = "\n[dos]\ndos_kgrid = [2, 2, 2]\nnbands = 6\nsigma_ev = 0.2\nspacing_ev = 0.05\neigen_tolerance_ha = 1e-8\n";
    let dos_auto_in = root.join("dos_auto.toml");
    let dos_off16_in = root.join("dos_off16.toml");
    fs::write(
        &dos_auto_in,
        diamond_fcc_toml("he_pbe.xml", "auto", "", dos_block),
    )
    .unwrap();
    fs::write(
        &dos_off16_in,
        diamond_fcc_toml("he_pbe.xml", "off", "fft_grid = [16, 16, 16]", dos_block),
    )
    .unwrap();
    let out_dos_auto = root.join("out_dos_auto");
    let out_dos_off16 = root.join("out_dos_off16");
    run_subcmd("dos", &dos_auto_in, &out_dos_auto);
    run_subcmd("dos", &dos_off16_in, &out_dos_off16);
    for f in ["dos.csv", "dos.dat", "DOSCAR", "dos.json", "dos.svg"] {
        assert!(out_dos_auto.join(f).exists(), "missing dos output {f}");
    }
    let parse_dos = |path: &Path| -> Vec<(f64, f64, f64)> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| {
                l.trim()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit() || c == '-')
            })
            .map(|l| {
                let cols: Vec<f64> = l.split(',').map(|s| s.trim().parse().unwrap()).collect();
                (cols[0], cols[1], cols[2])
            })
            .collect()
    };
    let dos_auto = parse_dos(&out_dos_auto.join("dos.csv"));
    let dos_off16 = parse_dos(&out_dos_off16.join("dos.csv"));
    assert_eq!(dos_auto.len(), dos_off16.len());
    let last_idos = dos_auto.last().unwrap().2;
    assert!(
        (last_idos - 12.0).abs() < 1e-3,
        "integrated DOS should approach 2 * 6 = 12 states, got {last_idos}"
    );
    let max_dos_diff = dos_auto
        .iter()
        .zip(&dos_off16)
        .map(|(a, b)| (a.1 - b.1).abs().max((a.2 - b.2).abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_dos_diff < 1e-6,
        "dos auto(16^3) vs off(16^3) max|ddos| = {max_dos_diff:.3e} >= 1e-6"
    );

    eprintln!(
        "PR173-VERIFY diamond-FCC: upf_sha256={upf_sha} auto_in_sha256={auto_sha} off16_in_sha256={off16_sha} \
         grid=15^3->16^3 kpts=8->3 ops=48 |dE|={de:.3e} Ha max|dF|={df:.3e} Ha/Bohr \
         max|dF_pulay|={df_pulay:.3e} Ha/Bohr max|deig_scf|={max_scf_deig:.3e} Ha \
         max|deig_bands|={max_bands_deig:.3e} Ha max|deig_nscf|={max_nscf_deig:.3e} Ha \
         max|ddos|={max_dos_diff:.3e} idos={last_idos:.6}"
    );

    fs::remove_dir_all(&root).unwrap();
}
