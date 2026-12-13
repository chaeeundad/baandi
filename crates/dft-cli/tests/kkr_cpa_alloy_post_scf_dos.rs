//! Fast synthetic CLI end-to-end tests for Wave-1 alloy KKR-CPA capabilities (Issue #221):
//! 1. Multi-component (`N >= 2`) alloy `mode = "post_scf_dos"` (NR & SR) with component- and
//!    `l`-resolved ASA sphere CPA DOS sum rules and fail-closed checkpoint guards,
//! 2. Opt-in `[scf] continuation_checkpoint` (neighboring-composition continuation) vs strict
//!    `resume_checkpoint`,
//! 3. Opt-in `[scf] cpa_dual_start_check = true`,
//! 4. Fixed-potential scalar-relativistic binary CPA DOS.
//!
//! Uses strictly small synthetic fixtures (< 10 s debug); zero real material/alloy runs.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-wave1-cli-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

fn fcc_a_for_r_ws(r_ws: f64) -> f64 {
    ((16.0 * PI) / 3.0).cbrt() * r_ws
}

fn assert_dir_empty(dir: &Path) {
    if !dir.exists() {
        return;
    }
    let entries: Vec<_> = fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.is_empty(),
        "expected ZERO artifacts in '{}', found {:?}",
        dir.display(),
        entries
    );
}

fn log_mesh(r_min: f64, r_max: f64, n: usize) -> Vec<f64> {
    let ratio = (r_max / r_min).powf(1.0 / ((n - 1) as f64));
    (0..n)
        .map(|i| {
            if i + 1 == n {
                r_max
            } else {
                r_min * ratio.powi(i as i32)
            }
        })
        .collect()
}

fn write_screened_coulomb_potential(
    path: &Path,
    r_bohr: &[f64],
    z_atom: f64,
    kappa_scr: f64,
    e_fermi_ha: f64,
) {
    let r_ws = *r_bohr.last().expect("non-empty radial mesh");
    let v_edge = -(z_atom / r_ws) * (-kappa_scr * r_ws).exp();
    let mut csv = String::new();
    let _ = writeln!(csv, "# unit=hartree");
    let _ = writeln!(csv, "# z_atom={z_atom:.12e}");
    let _ = writeln!(csv, "# r_mt_bohr={r_ws:.12e}");
    let _ = writeln!(csv, "# v_mtz_ha=0.0");
    let _ = writeln!(csv, "# e_fermi_pot_ha={e_fermi_ha:.12e}");
    let _ = writeln!(csv, "r_bohr,v_total_ha");
    for &r in r_bohr {
        let v = -(z_atom / r) * (-kappa_scr * r).exp() - v_edge;
        let _ = writeln!(csv, "{r:.17e},{v:.17e}");
    }
    fs::write(path, csv).expect("write potential csv");
}

fn write_zero_core_density(path: &Path, r_bohr: &[f64]) {
    let mut csv = String::new();
    let _ = writeln!(csv, "r_bohr,n_core");
    for &r in r_bohr {
        let _ = writeln!(csv, "{r:.17e},0.0");
    }
    fs::write(path, csv).expect("write core density csv");
}

#[allow(clippy::too_many_arguments)]
fn build_binary_scf_toml(
    a_bohr: f64,
    valence_rel: &str,
    c_a: f64,
    c_b: f64,
    max_iterations: usize,
    potential_rms_tol: f64,
    dual_start: bool,
    extra_scf_lines: &str,
) -> String {
    format!(
        r#"
schema_version = 1
mode = "experimental_scf"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.12}

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "{valence_rel}"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[[components]]
label = "A"
concentration = {c_a:.6}
potential_csv = "pot_a.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[[components]]
label = "B"
concentration = {c_b:.6}
potential_csv = "pot_b.csv"
atomic_number = 4.0
core_electrons = 2.0
core_density_csv = "core_zero.csv"

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-9
mixing_alpha = 0.5
enforce_causality = true

[scf]
allow_experimental = true
max_iterations = {max_iterations}
energy_tol = 1e-6
charge_tol = 1e-8
potential_rms_tol = {potential_rms_tol:.3e}
cpa_tol = 1e-8
contour_e_bot = -1.0
contour_points = 8
contour_min_imag = 0.01
cpa_dual_start_check = {dual_start}
{extra_scf_lines}

[scf.mixing]
scheme = "anderson"
beta = 0.25
history = 5
"#
    )
}

#[allow(clippy::too_many_arguments)]
fn build_binary_post_scf_dos_toml(
    a_bohr: f64,
    valence_rel: &str,
    c_a: f64,
    c_b: f64,
    ckpt_path: &Path,
    extra_tail: &str,
) -> String {
    let ckpt_str = ckpt_path.to_str().expect("utf8 ckpt path");
    format!(
        r#"
schema_version = 1
mode = "post_scf_dos"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a_bohr:.12}

[kkr]
lmax = 1
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "{valence_rel}"
xc_functional = "lda_vwn5"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = -0.4
e_max = 0.4
n_points = 7

[[components]]
label = "A"
concentration = {c_a:.6}
atomic_number = 4.0
core_electrons = 2.0

[[components]]
label = "B"
concentration = {c_b:.6}
atomic_number = 4.0
core_electrons = 2.0

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-9
mixing_alpha = 0.5
enforce_causality = true

[post_scf_dos]
allow_experimental = true
checkpoint_file = "{ckpt_str}"
{extra_tail}
"#
    )
}

fn verify_binary_asa_cpa_dos_csv(dos_csv_path: &Path, c_a: f64, c_b: f64, expected_rows: usize) {
    let text = fs::read_to_string(dos_csv_path).expect("read kkr_dos.csv");
    let mut lines = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    let header = lines.next().expect("csv header");
    let cols: Vec<&str> = header.split(',').collect();
    let idx = |name: &str| -> usize {
        cols.iter()
            .position(|&c| c == name)
            .unwrap_or_else(|| panic!("missing column '{name}' in header: {header}"))
    };
    let i_tot = idx("total_dos_per_ha");
    let i_l0 = idx("dos_l0_per_ha");
    let i_l1 = idx("dos_l1_per_ha");
    let i_a_tot = idx("dos_A_total_per_ha");
    let i_a_l0 = idx("dos_A_l0_per_ha");
    let i_a_l1 = idx("dos_A_l1_per_ha");
    let i_b_tot = idx("dos_B_total_per_ha");
    let i_b_l0 = idx("dos_B_l0_per_ha");
    let i_b_l1 = idx("dos_B_l1_per_ha");
    let _ = idx("cpa_iterations");
    let _ = idx("cpa_t_residual");
    let _ = idx("cpa_tau_residual");

    let mut count = 0usize;
    for row in lines {
        let vals: Vec<&str> = row.split(',').collect();
        let f = |i: usize| -> f64 { vals[i].parse::<f64>().expect("finite f64") };
        let tot = f(i_tot);
        let l0 = f(i_l0);
        let l1 = f(i_l1);
        let a_tot = f(i_a_tot);
        let a_l0 = f(i_a_l0);
        let a_l1 = f(i_a_l1);
        let b_tot = f(i_b_tot);
        let b_l0 = f(i_b_l0);
        let b_l1 = f(i_b_l1);

        assert!(tot.is_finite() && tot > 0.0, "non-positive total DOS {tot}");
        assert!(
            (tot - (c_a * a_tot + c_b * b_tot)).abs() < 1e-10,
            "component-weighted sum rule violated: tot={tot} vs {}",
            c_a * a_tot + c_b * b_tot
        );
        assert!(
            (tot - (l0 + l1)).abs() < 1e-10,
            "total l-sum violated: tot={tot} vs {}",
            l0 + l1
        );
        assert!(
            (a_tot - (a_l0 + a_l1)).abs() < 1e-10,
            "component A l-sum violated"
        );
        assert!(
            (b_tot - (b_l0 + b_l1)).abs() < 1e-10,
            "component B l-sum violated"
        );
        count += 1;
    }
    assert_eq!(count, expected_rows);
}

#[test]
fn binary_alloy_scf_post_scf_dos_nr_and_sr_plus_fail_closed_controls() {
    let dir = fresh_temp_dir("alloy-post-dos");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    let mut nr_ckpt_path = PathBuf::new();

    for (tag, val_rel) in [("nr", "non_relativistic"), ("sr", "scalar_relativistic")] {
        let scf_in = dir.join(format!("scf_{tag}.toml"));
        let scf_out = dir.join(format!("out_scf_{tag}"));
        let ckpt_name = format!("alloy_{tag}_ckpt.json");
        fs::write(
            &scf_in,
            build_binary_scf_toml(
                a,
                val_rel,
                0.6,
                0.4,
                25,
                1e-5,
                true,
                &format!("checkpoint_file = \"{ckpt_name}\""),
            ),
        )
        .unwrap();

        let run_scf = Command::new(baandi_bin())
            .args([
                "kkr",
                scf_in.to_str().unwrap(),
                "--output-dir",
                scf_out.to_str().unwrap(),
            ])
            .output()
            .expect("run binary alloy SCF");
        assert!(
            run_scf.status.success(),
            "binary SCF '{tag}' failed: {}",
            String::from_utf8_lossy(&run_scf.stderr)
        );

        let scf_prov: serde_json::Value =
            serde_json::from_slice(&fs::read(scf_out.join("kkr_provenance.json")).unwrap())
                .unwrap();
        assert_eq!(scf_prov["convergence"]["cpa_dual_start_check"], true);

        let ckpt_path = scf_out.join(&ckpt_name);
        let ckpt_sha = sha256_hex(&fs::read(&ckpt_path).unwrap());
        if tag == "nr" {
            nr_ckpt_path = ckpt_path.clone();
        }

        // Positive mode = "post_scf_dos" on converged binary checkpoint.
        let dos_in = dir.join(format!("post_dos_{tag}.toml"));
        let dos_out = dir.join(format!("out_post_dos_{tag}"));
        fs::write(
            &dos_in,
            build_binary_post_scf_dos_toml(a, val_rel, 0.6, 0.4, &ckpt_path, ""),
        )
        .unwrap();

        let run_dos = Command::new(baandi_bin())
            .args([
                "kkr",
                dos_in.to_str().unwrap(),
                "--output-dir",
                dos_out.to_str().unwrap(),
            ])
            .output()
            .expect("run alloy post_scf_dos");
        assert!(
            run_dos.status.success(),
            "alloy post_scf_dos '{tag}' failed: {}",
            String::from_utf8_lossy(&run_dos.stderr)
        );

        let dos_bytes = fs::read(dos_out.join("kkr_dos.csv")).unwrap();
        let dos_sha = sha256_hex(&dos_bytes);
        let dos_prov: serde_json::Value =
            serde_json::from_slice(&fs::read(dos_out.join("kkr_provenance.json")).unwrap())
                .unwrap();
        assert_eq!(dos_prov["mode"], "post_scf_dos");
        assert_eq!(dos_prov["scope"], "experimental_post_scf_alloy_cpa_dos");
        assert_eq!(
            dos_prov["verification_status"],
            "experimental_unverified_physical_validation_pending"
        );
        assert_eq!(
            dos_prov["output_sha256s"]["kkr_dos.csv"].as_str().unwrap(),
            dos_sha
        );
        assert_eq!(
            dos_prov["convergence"]["source_checkpoint_sha256"]
                .as_str()
                .unwrap(),
            ckpt_sha
        );
        assert_eq!(dos_prov["potential_sha256s"].as_array().unwrap().len(), 2);

        verify_binary_asa_cpa_dos_csv(&dos_out.join("kkr_dos.csv"), 0.6, 0.4, 7);
    }

    // Fail-closed negative controls for alloy post_scf_dos (nonzero exit + ZERO output artifacts).
    let unconv_ckpt = dir.join("unconv_alloy_ckpt.json");
    let unconv_in = dir.join("scf_unconv.toml");
    let unconv_out = dir.join("out_scf_unconv");
    fs::write(
        &unconv_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.6,
            0.4,
            1,
            1e-12,
            false,
            &format!("checkpoint_file = \"{}\"", unconv_ckpt.to_str().unwrap()),
        ),
    )
    .unwrap();
    let res_unconv = Command::new(baandi_bin())
        .args([
            "kkr",
            unconv_in.to_str().unwrap(),
            "--output-dir",
            unconv_out.to_str().unwrap(),
        ])
        .output()
        .expect("run unconverged binary SCF");
    assert!(!res_unconv.status.success());
    assert_dir_empty(&unconv_out);
    assert!(unconv_ckpt.is_file());

    let corrupt_ckpt = dir.join("corrupt_alloy_ckpt.json");
    fs::write(&corrupt_ckpt, b"{ broken json").unwrap();

    let neg_cases: Vec<(&str, String, &str)> = vec![
        (
            "concentration_mismatch",
            build_binary_post_scf_dos_toml(a, "non_relativistic", 0.7, 0.3, &nr_ckpt_path, ""),
            "does not match checkpoint concentration",
        ),
        (
            "unconverged_checkpoint",
            build_binary_post_scf_dos_toml(a, "non_relativistic", 0.6, 0.4, &unconv_ckpt, ""),
            "post_scf_dos requires a converged checkpoint",
        ),
        (
            "corrupt_checkpoint",
            build_binary_post_scf_dos_toml(a, "non_relativistic", 0.6, 0.4, &corrupt_ckpt, ""),
            "parse checkpoint JSON",
        ),
    ];

    for (name, toml_text, expected_err) in neg_cases {
        let in_path = dir.join(format!("neg_{name}.toml"));
        let out_dir = dir.join(format!("out_neg_{name}"));
        fs::write(&in_path, toml_text).unwrap();
        let out = Command::new(baandi_bin())
            .args([
                "kkr",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run negative alloy post_scf_dos");
        assert!(!out.status.success(), "case '{name}' unexpectedly passed");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_err),
            "case '{name}' stderr missing '{expected_err}': {stderr}"
        );
        assert_dir_empty(&out_dir);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_alloy_composition_continuation_vs_strict_resume_and_fixed_pot_sr_cpa_dos() {
    let dir = fresh_temp_dir("alloy-continuation");
    let r_ws = 2.4_f64;
    let a = fcc_a_for_r_ws(r_ws);
    let r_bohr = log_mesh(1e-5, r_ws, 61);
    write_screened_coulomb_potential(&dir.join("pot_a.csv"), &r_bohr, 4.0, 1.65, 0.15);
    write_screened_coulomb_potential(&dir.join("pot_b.csv"), &r_bohr, 4.0, 1.95, 0.15);
    write_zero_core_density(&dir.join("core_zero.csv"), &r_bohr);

    // 1. Converge c = 0.6/0.4 source checkpoint.
    let src_in = dir.join("scf_60_40.toml");
    let src_out = dir.join("out_60_40");
    fs::write(
        &src_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.6,
            0.4,
            25,
            1e-5,
            true,
            "checkpoint_file = \"ckpt_60_40.json\"",
        ),
    )
    .unwrap();
    let res_src = Command::new(baandi_bin())
        .args([
            "kkr",
            src_in.to_str().unwrap(),
            "--output-dir",
            src_out.to_str().unwrap(),
        ])
        .output()
        .expect("run 60/40 SCF");
    assert!(
        res_src.status.success(),
        "60/40 SCF failed: {}",
        String::from_utf8_lossy(&res_src.stderr)
    );
    let ckpt_60_40 = src_out.join("ckpt_60_40.json");
    let ckpt_60_40_sha = sha256_hex(&fs::read(&ckpt_60_40).unwrap());

    // 2. Positive composition continuation: 0.6/0.4 -> 0.7/0.3 succeeds and records continuation provenance.
    let cont_in = dir.join("scf_70_30_cont.toml");
    let cont_out = dir.join("out_70_30_cont");
    fs::write(
        &cont_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.7,
            0.3,
            25,
            1e-5,
            true,
            &format!(
                "checkpoint_file = \"ckpt_70_30.json\"\ncontinuation_checkpoint = \"{}\"",
                ckpt_60_40.to_str().unwrap()
            ),
        ),
    )
    .unwrap();
    let res_cont = Command::new(baandi_bin())
        .args([
            "kkr",
            cont_in.to_str().unwrap(),
            "--output-dir",
            cont_out.to_str().unwrap(),
        ])
        .output()
        .expect("run 70/30 continuation SCF");
    assert!(
        res_cont.status.success(),
        "70/30 continuation SCF failed: {}",
        String::from_utf8_lossy(&res_cont.stderr)
    );
    let cont_prov: serde_json::Value =
        serde_json::from_slice(&fs::read(cont_out.join("kkr_provenance.json")).unwrap()).unwrap();
    let conv = &cont_prov["convergence"];
    assert_eq!(conv["converged"], true);
    assert_eq!(conv["cpa_dual_start_check"], true);
    assert_eq!(
        conv["continued_from_checkpoint_sha256"].as_str().unwrap(),
        ckpt_60_40_sha
    );
    assert!(
        conv["continued_from_checkpoint_path"]
            .as_str()
            .unwrap()
            .ends_with("ckpt_60_40.json")
    );
    assert!((conv["continued_from_concentrations"]["A"].as_f64().unwrap() - 0.6).abs() < 1e-12);
    assert!((conv["continued_from_concentrations"]["B"].as_f64().unwrap() - 0.4).abs() < 1e-12);

    // 3. Strict resume_checkpoint on 0.7/0.3 pointing to 0.6/0.4 MUST STILL FAIL CLOSED!
    let resume_bad_in = dir.join("scf_70_30_resume_bad.toml");
    let resume_bad_out = dir.join("out_70_30_resume_bad");
    fs::write(
        &resume_bad_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.7,
            0.3,
            25,
            1e-5,
            false,
            &format!("resume_checkpoint = \"{}\"", ckpt_60_40.to_str().unwrap()),
        ),
    )
    .unwrap();
    let res_resume_bad = Command::new(baandi_bin())
        .args([
            "kkr",
            resume_bad_in.to_str().unwrap(),
            "--output-dir",
            resume_bad_out.to_str().unwrap(),
        ])
        .output()
        .expect("run mismatched strict resume");
    assert!(!res_resume_bad.status.success());
    assert_dir_empty(&resume_bad_out);

    // 4. Setting BOTH resume_checkpoint and continuation_checkpoint MUST FAIL CLOSED (exit 2).
    let both_in = dir.join("scf_both_bad.toml");
    let both_out = dir.join("out_both_bad");
    fs::write(
        &both_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.7,
            0.3,
            5,
            1e-5,
            false,
            &format!(
                "resume_checkpoint = \"{}\"\ncontinuation_checkpoint = \"{}\"",
                ckpt_60_40.to_str().unwrap(),
                ckpt_60_40.to_str().unwrap()
            ),
        ),
    )
    .unwrap();
    let res_both = Command::new(baandi_bin())
        .args([
            "kkr",
            both_in.to_str().unwrap(),
            "--output-dir",
            both_out.to_str().unwrap(),
        ])
        .output()
        .expect("run both resume and continuation");
    assert_eq!(res_both.status.code(), Some(2));
    assert_dir_empty(&both_out);

    // 5. Unconverged continuation_checkpoint MUST FAIL CLOSED with zero artifacts.
    let unconv_ckpt = dir.join("unconv_60_40.json");
    let unconv_src_in = dir.join("scf_unconv_60_40.toml");
    let unconv_src_out = dir.join("out_unconv_60_40");
    fs::write(
        &unconv_src_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.6,
            0.4,
            1,
            1e-12,
            false,
            &format!("checkpoint_file = \"{}\"", unconv_ckpt.to_str().unwrap()),
        ),
    )
    .unwrap();
    let r_uc = Command::new(baandi_bin())
        .args([
            "kkr",
            unconv_src_in.to_str().unwrap(),
            "--output-dir",
            unconv_src_out.to_str().unwrap(),
        ])
        .output()
        .expect("run unconverged 60/40");
    assert!(!r_uc.status.success());
    assert!(unconv_ckpt.is_file());

    let cont_unconv_in = dir.join("scf_cont_unconv.toml");
    let cont_unconv_out = dir.join("out_cont_unconv");
    fs::write(
        &cont_unconv_in,
        build_binary_scf_toml(
            a,
            "non_relativistic",
            0.7,
            0.3,
            10,
            1e-5,
            false,
            &format!(
                "continuation_checkpoint = \"{}\"",
                unconv_ckpt.to_str().unwrap()
            ),
        ),
    )
    .unwrap();
    let res_cont_uc = Command::new(baandi_bin())
        .args([
            "kkr",
            cont_unconv_in.to_str().unwrap(),
            "--output-dir",
            cont_unconv_out.to_str().unwrap(),
        ])
        .output()
        .expect("run unconverged continuation");
    assert!(!res_cont_uc.status.success());
    assert_dir_empty(&cont_unconv_out);

    // 6. Fixed-potential scalar-relativistic binary CPA DOS succeeds cleanly via ASA CPA DOS.
    let sr_fixed_in = dir.join("fixed_sr_cpa_dos.toml");
    let sr_fixed_out = dir.join("out_fixed_sr_cpa_dos");
    fs::write(
        &sr_fixed_in,
        format!(
            r#"
schema_version = 1
mode = "fixed_potential_dos"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = {a:.12}

[kkr]
lmax = 1
v_mtz = 0.0
eta = 0.03
spin = "nonmagnetic"
valence_relativity = "scalar_relativistic"

[k_mesh]
grid = [2, 2, 2]
symmetry = "fcc_oh"

[energy_grid]
e_min = 0.05
e_max = 0.35
n_points = 5

[[components]]
label = "A"
concentration = 0.6
potential_csv = "pot_a.csv"

[[components]]
label = "B"
concentration = 0.4
potential_csv = "pot_b.csv"

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-9
mixing_alpha = 0.5
enforce_causality = true
"#
        ),
    )
    .unwrap();
    let res_sr_fixed = Command::new(baandi_bin())
        .args([
            "kkr",
            sr_fixed_in.to_str().unwrap(),
            "--output-dir",
            sr_fixed_out.to_str().unwrap(),
        ])
        .output()
        .expect("run fixed-potential SR binary CPA DOS");
    assert!(
        res_sr_fixed.status.success(),
        "fixed-potential SR CPA DOS failed: {}",
        String::from_utf8_lossy(&res_sr_fixed.stderr)
    );
    let dos_bytes = fs::read(sr_fixed_out.join("kkr_dos.csv")).unwrap();
    let prov: serde_json::Value =
        serde_json::from_slice(&fs::read(sr_fixed_out.join("kkr_provenance.json")).unwrap())
            .unwrap();
    assert_eq!(
        prov["output_sha256s"]["kkr_dos.csv"].as_str().unwrap(),
        sha256_hex(&dos_bytes)
    );
    verify_binary_asa_cpa_dos_csv(&sr_fixed_out.join("kkr_dos.csv"), 0.6, 0.4, 5);

    let _ = fs::remove_dir_all(&dir);
}
