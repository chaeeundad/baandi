//! End-to-end CLI integration tests for `baandi ces` and `baandi setup lammps` (ADR 0068):
//! - Full `baandi ces input.toml` self-consistent DFT-CES and DFT-CES2 loops against a compiled
//!   mock `liblammps` shared library (recording `library_path`, `library_source`, `version`,
//!   `mpi_mode`, and double-counting-free energy ledger in `results.json`).
//! - `--config <FILE>` relative-path resolution and strict fail-closed error reporting (never
//!   silently falling back to lower tiers).
//! - Unconfigured + uncached `baandi ces` directing the user to `baandi setup lammps` without
//!   auto-downloading or compiling.
//! - `baandi setup lammps --verify-only` and missing-`--yes` license/checksum checks.

#[allow(dead_code)]
mod common;

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!("baandi-ces-cli-{name}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn shared_lib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

fn compile_mock_lammps(out_path: &Path, version_code: i32, has_mpi: i32) {
    let c_path = out_path.with_extension("c");
    let src = format!(
        r#"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);

typedef struct {{
    int nlocal;
    double x[2][3];
    double f[2][3];
    double *x_ptrs[2];
    double *f_ptrs[2];
    double q[2];
    int types[2];
    double ext_energy;
    double base_pe;
    FixExtCb cb;
    void *cb_ptr;
}} MockLmp;

int lammps_config_has_mpi_support(void) {{ return {has_mpi}; }}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {{
    (void)argc; (void)argv; (void)comm;
    MockLmp *m = (MockLmp *)calloc(1, sizeof(MockLmp));
    m->nlocal = 2;
    /* Two neutral-pair solvent sites in Angstrom inside the 6 Bohr (~3.175 A) cell */
    m->x[0][0] = 0.50; m->x[0][1] = 0.50; m->x[0][2] = 0.50;
    m->x[1][0] = 0.95; m->x[1][1] = 0.55; m->x[1][2] = 0.50;
    m->x_ptrs[0] = m->x[0]; m->x_ptrs[1] = m->x[1];
    m->f_ptrs[0] = m->f[0]; m->f_ptrs[1] = m->f[1];
    m->q[0] = -0.30; m->q[1] = 0.30;
    m->types[0] = 1; m->types[1] = 2;
    m->base_pe = -4.0;
    return (void *)m;
}}

void lammps_close(void *handle) {{ free(handle); }}
int lammps_version(void *handle) {{ (void)handle; return {version_code}; }}

const char *lammps_command(void *handle, const char *cmd) {{
    MockLmp *m = (MockLmp *)handle;
    if (strncmp(cmd, "run ", 4) == 0) {{
        int steps = atoi(cmd + 4);
        int32_t ids[2] = {{1, 2}};
        for (int s = 1; s <= steps; s++) {{
            if (m->cb) {{
                m->cb(m->cb_ptr, (int64_t)s, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
            }}
        }}
    }}
    return NULL;
}}

void lammps_commands_string(void *handle, const char *str) {{ (void)handle; (void)str; }}

double lammps_get_thermo(void *handle, const char *name) {{
    MockLmp *m = (MockLmp *)handle;
    if (strcmp(name, "pe") == 0) return m->base_pe + m->ext_energy;
    return 0.0;
}}

void *lammps_extract_atom(void *handle, const char *name) {{
    MockLmp *m = (MockLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}}

void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {{
    (void)id;
    MockLmp *m = (MockLmp *)handle;
    m->cb = cb;
    m->cb_ptr = ptr;
}}

void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {{
    (void)id;
    MockLmp *m = (MockLmp *)handle;
    m->ext_energy = eng;
}}
"#
    );
    fs::write(&c_path, src).unwrap();
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(out_path)
        .arg(&c_path)
        .status()
        .expect("invoke system C compiler `cc`");
    assert!(status.success(), "cc failed to compile mock liblammps");
}

fn write_synthetic_upf(dir: &Path) -> PathBuf {
    let path = dir.join("He.xml");
    let xml = common::gaussian_with(2.0, 0.95, false, 161).replace("Xx", "He");
    fs::write(&path, xml).unwrap();
    path
}

fn ces_input_toml(md_block: &str, ces_block: &str) -> String {
    format!(
        r#"[system]
name = "ces_he_smoke"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "He"
fractional = [0.50, 0.50, 0.50]

[pseudopotentials]
He = "He.xml"

[basis]
ecutwfc_ry = 8.0
fft_grid = [12, 12, 12]
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 40
standard_threshold_ha = 1e-7

{md_block}

{ces_block}
"#
    )
}

#[test]
fn baandi_ces_runs_dft_ces2_loop_and_records_loaded_lammps_metadata() {
    let root = temp_dir("dft_ces2_e2e");
    let proj = root.join("job");
    let lib_dir = proj.join("vendor_lib");
    let out_dir = root.join("out_ces2");
    fs::create_dir_all(&lib_dir).unwrap();

    write_synthetic_upf(&proj);
    let ext = shared_lib_ext();
    let lib_path = lib_dir.join(format!("libmock_ces2.{ext}"));
    compile_mock_lammps(&lib_path, 20250722, 0);

    // Relative library_path resolved against `job/input.toml` directory!
    let input_toml = proj.join("input.toml");
    let toml_text = ces_input_toml(
        &format!(
            r#"[md.lammps]
library_path = "vendor_lib/libmock_ces2.{ext}"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 1
average_steps = 2
sample_interval = 1

[md.lammps.species_types]
"1" = "O"
"2" = "H""#
        ),
        r#"[ces]
mode = "dft-ces2"
max_iterations = 3
energy_tol_ha = 1e-4
density_tol = 1e-3
mixing_beta = 1.0
enable_induction = true"#,
    );
    fs::write(&input_toml, toml_text).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_toml)
        .arg("--output-dir")
        .arg(&out_dir)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "baandi ces failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let res: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(res["schema"], "dft-ces-1");
    assert_eq!(res["mode"], "dft-ces2");
    assert_eq!(res["lammps"]["version"], "2025-07-22");
    assert_eq!(res["lammps"]["version_code"], 20250722);
    assert_eq!(res["lammps"]["mpi_mode"], "serial");
    assert_eq!(res["lammps"]["library_source"]["tier"], "input_file");
    let canonical_lib = fs::canonicalize(&lib_path).unwrap();
    assert_eq!(
        PathBuf::from(res["lammps"]["library_path"].as_str().unwrap()),
        canonical_lib
    );

    // Double-counting-free energy accounting check.
    let e = &res["final_energies"];
    let e_qm_emb = e["e_qm_embedded_ha"].as_f64().unwrap();
    let e_ces_qm = e["e_ces_qm_ha"].as_f64().unwrap();
    let e_qm_int = e["e_qm_internal_ha"].as_f64().unwrap();
    let e_mm_tot = e["e_mm_total_ha"].as_f64().unwrap();
    let e_mm_grid = e["e_mm_grid_ha"].as_f64().unwrap();
    let e_mm_pure = e["e_mm_pure_ha"].as_f64().unwrap();
    let e_ces_tot = e["e_ces_total_ha"].as_f64().unwrap();
    assert!((e_qm_int - (e_qm_emb - e_ces_qm)).abs() < 1e-12);
    assert!((e_mm_pure - (e_mm_tot - e_mm_grid)).abs() < 1e-12);
    assert!((e_ces_tot - (e_qm_emb + e_mm_pure)).abs() < 1e-12);
    // DFT-CES2 must produce both rho_mm.cube and v_pauli.cube.
    assert!(out_dir.join("iter_00/mm/rho_mm.cube").is_file());
    assert!(out_dir.join("iter_00/mm/v_pauli.cube").is_file());
    assert!(res["iterations"].as_u64().unwrap() >= 2);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn baandi_ces_unconfigured_guides_to_setup_without_downloading_and_setup_verify_works() {
    let root = temp_dir("setup_separation");
    let proj = root.join("job");
    let fake_home = root.join("home");
    let empty_cache = root.join("empty_cache");
    let out_dir = root.join("out");
    fs::create_dir_all(&proj).unwrap();
    fs::create_dir_all(&fake_home).unwrap();
    write_synthetic_upf(&proj);

    let input_toml = proj.join("input.toml");
    fs::write(
        &input_toml,
        ces_input_toml(
            r#"[md.lammps]
units = "real"
average_steps = 1"#,
            r#"[ces]
mode = "dft-ces"
max_iterations = 1"#,
        ),
    )
    .unwrap();

    // 1. `baandi ces` with no config and empty cache MUST fail cleanly and mention `baandi setup lammps`.
    let ces_out = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_toml)
        .arg("--output-dir")
        .arg(&out_dir)
        .env("HOME", &fake_home)
        .env("XDG_CACHE_HOME", &empty_cache)
        .output()
        .unwrap();
    assert!(
        !ces_out.status.success(),
        "must fail when no liblammps exists"
    );
    let stderr = String::from_utf8_lossy(&ces_out.stderr);
    assert!(
        stderr.contains("baandi setup lammps"),
        "expected setup guidance in stderr, got:\n{stderr}"
    );
    assert!(
        !empty_cache.exists(),
        "baandi ces must never create/download into cache"
    );

    // 2. `baandi setup lammps --verify-only` prints license + SHA-256 and fails cleanly on empty cache.
    let setup_out = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["setup", "lammps", "--verify-only", "--cache-dir"])
        .arg(&empty_cache)
        .output()
        .unwrap();
    assert!(!setup_out.status.success());
    let stdout = String::from_utf8_lossy(&setup_out.stdout);
    assert!(stdout.contains("GPL-2.0-only"), "{stdout}");
    assert!(stdout.contains("Package SHA-256"), "{stdout}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn baandi_ces_external_config_flag_resolves_relative_path_and_fails_closed() {
    let root = temp_dir("ext_config");
    let proj = root.join("job");
    let cfg_dir = root.join("site_cfg");
    let lib_dir = cfg_dir.join("lmp_libs");
    let out_dir = root.join("out");
    fs::create_dir_all(&proj).unwrap();
    fs::create_dir_all(&lib_dir).unwrap();
    write_synthetic_upf(&proj);

    let ext = shared_lib_ext();
    let lib_path = lib_dir.join(format!("libmock_cfg.{ext}"));
    compile_mock_lammps(&lib_path, 20250722, 0);

    let input_toml = proj.join("input.toml");
    fs::write(
        &input_toml,
        ces_input_toml(
            r#"[md.lammps]
units = "real"
mpi_mode = "serial"
average_steps = 2"#,
            r#"[ces]
mode = "dft-ces"
max_iterations = 2"#,
        ),
    )
    .unwrap();

    // External --config file declares a RELATIVE path resolved against `site_cfg/site.conf`.
    let site_conf = cfg_dir.join("site.conf");
    fs::write(
        &site_conf,
        format!("[md.lammps]\nlibrary_path = \"lmp_libs/libmock_cfg.{ext}\"\n"),
    )
    .unwrap();

    let ok_out = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_toml)
        .arg("--config")
        .arg(&site_conf)
        .arg("--output-dir")
        .arg(&out_dir)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "baandi ces --config failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let res: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(res["mode"], "dft-ces");
    assert_eq!(res["lammps"]["library_source"]["tier"], "external_config");
    assert_eq!(res["lammps"]["mpi_mode"], "serial");
    assert_eq!(res["lammps"]["version"], "2025-07-22");

    // Broken --config library_path MUST fail closed naming --config (no fallback to ~/.baandi.conf).
    let broken_conf = cfg_dir.join("broken.conf");
    fs::write(
        &broken_conf,
        "[md.lammps]\nlibrary_path = \"missing/liblammps.so\"\n",
    )
    .unwrap();
    let bad_out = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_toml)
        .arg("--config")
        .arg(&broken_conf)
        .arg("--output-dir")
        .arg(root.join("out_bad"))
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    let stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(stderr.contains("--config"), "{stderr}");
    assert!(stderr.contains("missing/liblammps.so"), "{stderr}");
    assert!(stderr.contains("does not exist"), "{stderr}");

    let _ = fs::remove_dir_all(&root);
}

fn compile_mock_lammps_tip4p(out_path: &Path, version_code: i32) {
    let c_path = out_path.with_extension("c");
    let src = format!(
        r#"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);

typedef struct {{
    int nlocal;
    double x[3][3];
    double f[3][3];
    double *x_ptrs[3];
    double *f_ptrs[3];
    double q[3];
    int types[3];
    double ext_energy;
    double base_pe;
    FixExtCb cb;
    void *cb_ptr;
}} MockTip4pLmp;

int lammps_config_has_mpi_support(void) {{ return 0; }}
int lammps_extract_setting(void *handle, const char *keyword) {{
    (void)handle;
    if (strcmp(keyword, "tagint") == 0) return 4;
    return -1;
}}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {{
    (void)argc; (void)argv; (void)comm;
    MockTip4pLmp *m = (MockTip4pLmp *)calloc(1, sizeof(MockTip4pLmp));
    m->nlocal = 3;
    /* One rigid TIP4P/2005 water molecule in Angstrom inside the 6 Bohr (~3.175 A) cell */
    m->x[0][0] = 0.90; m->x[0][1] = 0.90; m->x[0][2] = 0.60;
    m->x[1][0] = 1.65695; m->x[1][1] = 0.90; m->x[1][2] = 1.18588;
    m->x[2][0] = 0.14305; m->x[2][1] = 0.90; m->x[2][2] = 1.18588;
    for (int i = 0; i < 3; i++) {{
        m->x_ptrs[i] = m->x[i];
        m->f_ptrs[i] = m->f[i];
    }}
    m->q[0] = -1.1128; m->q[1] = 0.5564; m->q[2] = 0.5564;
    m->types[0] = 1; m->types[1] = 2; m->types[2] = 2;
    m->base_pe = -9.5;
    return (void *)m;
}}

void lammps_close(void *handle) {{ free(handle); }}
int lammps_version(void *handle) {{ (void)handle; return {version_code}; }}

const char *lammps_command(void *handle, const char *cmd) {{
    MockTip4pLmp *m = (MockTip4pLmp *)handle;
    if (strncmp(cmd, "run ", 4) == 0) {{
        int steps = atoi(cmd + 4);
        int32_t ids[3] = {{1, 2, 3}};
        for (int s = 1; s <= steps; s++) {{
            if (m->cb) {{
                m->cb(m->cb_ptr, (int64_t)s, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
            }}
        }}
    }}
    return NULL;
}}

void lammps_commands_string(void *handle, const char *str) {{ (void)handle; (void)str; }}

double lammps_get_thermo(void *handle, const char *name) {{
    MockTip4pLmp *m = (MockTip4pLmp *)handle;
    if (strcmp(name, "pe") == 0) return m->base_pe + m->ext_energy;
    return 0.0;
}}

void *lammps_extract_atom(void *handle, const char *name) {{
    MockTip4pLmp *m = (MockTip4pLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}}

void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {{
    (void)id;
    MockTip4pLmp *m = (MockTip4pLmp *)handle;
    m->cb = cb;
    m->cb_ptr = ptr;
}}

void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {{
    (void)id;
    MockTip4pLmp *m = (MockTip4pLmp *)handle;
    m->ext_energy = eng;
}}
"#
    );
    fs::write(&c_path, src).unwrap();
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(out_path)
        .arg(&c_path)
        .status()
        .expect("invoke system C compiler `cc`");
    assert!(
        status.success(),
        "cc failed to compile mock tip4p liblammps"
    );
}

#[test]
fn baandi_ces_supports_tip4p_dipole_correction_bj_dispersion_and_qm_relax() {
    let root = temp_dir("dft_ces2_surface_features");
    let proj = root.join("job");
    let out_dir = root.join("out_ces2_full");
    fs::create_dir_all(&proj).unwrap();

    write_synthetic_upf(&proj);
    let ext = shared_lib_ext();
    let lib_path = proj.join(format!("libmock_tip4p.{ext}"));
    compile_mock_lammps_tip4p(&lib_path, 20260930);

    let input_toml = proj.join("input.toml");
    let toml_text = format!(
        r#"[system]
name = "ces2_tip4p_surface_smoke"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "He"
fractional = [0.50, 0.50, 0.55]

[pseudopotentials]
He = "He.xml"

[basis]
ecutwfc_ry = 8.0
fft_grid = [12, 12, 12]
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 40
standard_threshold_ha = 1e-7

[relax]
max_steps = 1
force_tol_ha_bohr = 1e-6

[md.lammps]
library_path = "libmock_tip4p.{ext}"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 1
average_steps = 2
sample_interval = 1

[md.lammps.species_types]
"1" = "O"
"2" = "H"

[md.lammps.tip4p]
oxygen_type = 1
hydrogen_type = 2
bond_length_bohr = 1.8088458
angle_deg = 104.52
om_distance_bohr = 0.2921516

[ces]
mode = "dft-ces2"
max_iterations = 2
energy_tol_ha = 1e-12
density_tol = 1e-12
mixing_beta = 0.7
enable_induction = true
qm_relax = true

[ces.dipole_correction]
axis = 2
position_frac = 0.90

[[ces.bj_dispersion]]
qm_species = "He"
mm_type = 1
c6_au = 12.0
r0_bohr = 3.5
cutoff_bohr = 15.0
shift_cutoff = true
"#
    );
    fs::write(&input_toml, toml_text).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_toml)
        .arg("--output-dir")
        .arg(&out_dir)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "baandi ces (TIP4P + dipc2 + bjdisp + qm_relax) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let res: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(res["mode"], "dft-ces2");
    assert_eq!(res["lammps"]["version"], "2026-09-30");
    assert_eq!(res["features"]["tip4p_m_site"], true);
    assert_eq!(res["features"]["bj_dispersion_pairs"], 1);
    assert_eq!(res["features"]["slab_dipole_correction"]["axis"], 2);
    assert_eq!(res["features"]["qm_relax"], true);

    let e = &res["final_energies"];
    let e_qm_emb = e["e_qm_embedded_ha"].as_f64().unwrap();
    let e_mm_pure = e["e_mm_pure_ha"].as_f64().unwrap();
    let e_disp = e["e_disp_qm_mm_ha"].as_f64().unwrap();
    let e_ces_tot = e["e_ces_total_ha"].as_f64().unwrap();
    assert!(
        e_disp < 0.0,
        "BJ dispersion must be attractive, got {e_disp}"
    );
    assert!(
        (e_ces_tot - (e_qm_emb + e_mm_pure + e_disp)).abs() < 1e-12,
        "energy ledger mismatch with dispersion"
    );

    let f_disp = res["qm_dispersion_forces_ha_bohr"][0].as_array().unwrap();
    let f_norm = (f_disp[0].as_f64().unwrap().powi(2)
        + f_disp[1].as_f64().unwrap().powi(2)
        + f_disp[2].as_f64().unwrap().powi(2))
    .sqrt();
    assert!(
        f_norm > 1e-8,
        "expected nonzero QM dispersion force, got {f_norm}"
    );

    let hist = res["history"].as_array().unwrap();
    assert_eq!(hist.len(), 2);
    assert!(hist[0]["raw_slab_dipole"].as_f64().unwrap().is_finite());
    assert_eq!(hist[0]["qm_relaxed"], false);
    assert_eq!(hist[1]["qm_relaxed"], true);

    let _ = fs::remove_dir_all(&root);
}
