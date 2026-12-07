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
    int64_t step;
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
    m->step = 0;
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
        int pre_no = (strstr(cmd, "pre no") != NULL);
        int32_t ids[2] = {{1, 2}};
        if (!pre_no && m->cb) {{
            m->cb(m->cb_ptr, m->step, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
        }}
        for (int s = 1; s <= steps; s++) {{
            m->step += 1;
            if (m->cb) {{
                m->cb(m->cb_ptr, m->step, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
            }}
        }}
    }}
    return NULL;
}}

void lammps_commands_string(void *handle, const char *str) {{ (void)handle; (void)str; }}

double lammps_get_thermo(void *handle, const char *name) {{
    MockLmp *m = (MockLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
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
    int64_t step;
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
    m->step = 0;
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
        int pre_no = (strstr(cmd, "pre no") != NULL);
        int32_t ids[3] = {{1, 2, 3}};
        if (!pre_no && m->cb) {{
            m->cb(m->cb_ptr, m->step, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
        }}
        for (int s = 1; s <= steps; s++) {{
            m->step += 1;
            if (m->cb) {{
                m->cb(m->cb_ptr, m->step, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
            }}
        }}
    }}
    return NULL;
}}

void lammps_commands_string(void *handle, const char *str) {{ (void)handle; (void)str; }}

double lammps_get_thermo(void *handle, const char *name) {{
    MockTip4pLmp *m = (MockTip4pLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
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
    assert_eq!(hist[0]["qm_dispersion_forces_applied_to_relax"], false);
    assert_eq!(hist[1]["qm_relaxed"], true);
    assert_eq!(hist[1]["qm_dispersion_forces_applied_to_relax"], true);

    // Verify that `iter_01/qm_relax` actually added the exact iter_00 BJ dispersion force
    // to frame 0 of `baandi relax` (exact delta vs standalone `baandi relax` without BJ force).
    let relax_ces: Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("iter_01/qm_relax/results.json")).unwrap(),
    )
    .unwrap();
    let f_with_disp = relax_ces["relaxation"]["frames"][0]["forces_ha_bohr"][0]
        .as_array()
        .unwrap();
    let qm_in_iter1 = fs::read_to_string(out_dir.join("iter_01/qm_input.toml")).unwrap();
    // Restore pre-relax fractional coordinate [0.50, 0.50, 0.55] on a temp copy to isolate frame 0.
    let mut doc: toml::Value = toml::from_str(&qm_in_iter1).unwrap();
    let atoms = doc["system"]["atoms"].as_array_mut().unwrap();
    atoms[0]["fractional"] = toml::Value::Array(vec![
        toml::Value::Float(0.50),
        toml::Value::Float(0.50),
        toml::Value::Float(0.55),
    ]);
    let pre_relax_toml = out_dir.join("iter_01/qm_pre_relax_check.toml");
    fs::write(&pre_relax_toml, toml::to_string_pretty(&doc).unwrap()).unwrap();
    let check_relax_dir = root.join("relax_no_disp_check");
    let plain_out = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["relax"])
        .arg(&pre_relax_toml)
        .arg("--output-dir")
        .arg(&check_relax_dir)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    let relax_plain: Value = serde_json::from_str(
        &fs::read_to_string(check_relax_dir.join("results.json")).unwrap_or_else(|e| {
            panic!(
                "missing plain relax results.json ({e}); status={:?}\nstdout:\n{}\nstderr:\n{}",
                plain_out.status,
                String::from_utf8_lossy(&plain_out.stdout),
                String::from_utf8_lossy(&plain_out.stderr),
            )
        }),
    )
    .unwrap();
    let f_plain = relax_plain["relaxation"]["frames"][0]["forces_ha_bohr"][0]
        .as_array()
        .unwrap();

    // Expected iter_00 BJ dispersion force on He at [0.50, 0.50, 0.55] from TIP4P O at (0.90, 0.90, 0.60) A.
    let cell = dft_geometry::Cell::from_user_rows_bohr([
        [6.0, 0.0, 0.0],
        [0.0, 6.0, 0.0],
        [0.0, 0.0, 6.0],
    ])
    .unwrap();
    const ANG_TO_BOHR: f64 = 1.0 / 0.529177210903;
    let qm_pos0 = [cell.fractional_to_cartesian_bohr([0.50, 0.50, 0.55])];
    let mm_o = [[0.90 * ANG_TO_BOHR, 0.90 * ANG_TO_BOHR, 0.60 * ANG_TO_BOHR]];
    let pair = dft_physics::ces::BjDispersionPair {
        c6_ha_bohr6: 12.0,
        r0_bohr: 3.5,
        cutoff_bohr: 15.0,
        shift_cutoff: true,
    };
    let (_e_exp, f_qm_exp, _f_mm_exp) =
        dft_physics::ces::evaluate_bj_dispersion_qm_mm(&cell, &qm_pos0, &mm_o, |_, _| Some(pair))
            .unwrap();
    for a in 0..3 {
        let delta = f_with_disp[a].as_f64().unwrap() - f_plain[a].as_f64().unwrap();
        assert!(
            (delta - f_qm_exp[0][a]).abs() < 1e-8,
            "qm_relax frame 0 force component {a} did not include exact BJ dispersion force: \
             delta={delta:.10}, expected={:.10}",
            f_qm_exp[0][a]
        );
    }

    let _ = fs::remove_dir_all(&root);
}

fn compile_mock_lammps_realistic_cadence(
    out_path: &Path,
    start_step: i64,
    energy_yes: i32,
    trace_path: &Path,
) {
    let c_path = out_path.with_extension("c");
    let trace_escaped = trace_path.to_string_lossy().replace('\\', "\\\\");
    let src = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);

typedef struct {{
    int nlocal;
    int64_t step;
    int energy_yes;
    double x[2][3];
    double f[2][3];
    double *x_ptrs[2];
    double *f_ptrs[2];
    double q[2];
    int types[2];
    double ext_energy;
    double tallied_pe;
    int has_tallied_pe;
    FixExtCb cb;
    void *cb_ptr;
}} MockCadenceLmp;

static double mm_only_pe(int64_t step) {{
    double d = (double)(step - {start_step});
    return -10.0 - 3.0 * d - 0.5 * d * d;
}}

static void update_coords(MockCadenceLmp *m) {{
    double d = (double)(m->step - {start_step});
    /* Move both atoms cleanly at every timestep inside the 6 Bohr (~3.175 A) cell */
    m->x[0][0] = 0.45 + 0.14 * d; m->x[0][1] = 0.60 + 0.05 * d; m->x[0][2] = 0.70;
    m->x[1][0] = 1.15 + 0.14 * d; m->x[1][1] = 0.80 + 0.05 * d; m->x[1][2] = 0.90;
}}

static void invoke_and_tally(MockCadenceLmp *m, const char *phase) {{
    int32_t ids[2] = {{1, 2}};
    update_coords(m);
    m->has_tallied_pe = 0;
    m->f[0][0] = m->f[0][1] = m->f[0][2] = 0.0;
    m->f[1][0] = m->f[1][1] = m->f[1][2] = 0.0;
    if (m->cb) {{
        m->cb(m->cb_ptr, m->step, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
    }}
    m->tallied_pe = mm_only_pe(m->step) + (m->energy_yes ? m->ext_energy : 0.0);
    m->has_tallied_pe = 1;
    FILE *fp = fopen("{trace_escaped}", "a");
    if (fp) {{
        fprintf(fp, "%s %lld %.12f %.12f %.12f %.12f\n",
            phase, (long long)m->step, m->x[0][0], m->f[0][0], m->ext_energy, m->tallied_pe);
        fclose(fp);
    }}
}}

int lammps_config_has_mpi_support(void) {{ return 0; }}
int lammps_extract_setting(void *handle, const char *keyword) {{
    (void)handle;
    if (strcmp(keyword, "tagint") == 0) return 4;
    return -1;
}}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {{
    (void)argc; (void)argv; (void)comm;
    MockCadenceLmp *m = (MockCadenceLmp *)calloc(1, sizeof(MockCadenceLmp));
    m->nlocal = 2;
    m->step = {start_step};
    m->energy_yes = {energy_yes};
    m->x_ptrs[0] = m->x[0]; m->x_ptrs[1] = m->x[1];
    m->f_ptrs[0] = m->f[0]; m->f_ptrs[1] = m->f[1];
    m->q[0] = -0.45; m->q[1] = 0.45;
    m->types[0] = 1; m->types[1] = 2;
    update_coords(m);
    m->tallied_pe = mm_only_pe(m->step);
    return (void *)m;
}}

void lammps_close(void *handle) {{ free(handle); }}
int lammps_version(void *handle) {{ (void)handle; return 20260930; }}

const char *lammps_command(void *handle, const char *cmd) {{
    MockCadenceLmp *m = (MockCadenceLmp *)handle;
    if (strncmp(cmd, "run ", 4) == 0) {{
        int steps = atoi(cmd + 4);
        int pre_no = (strstr(cmd, "pre no") != NULL);
        if (steps > 0) {{
            FILE *fp = fopen("{trace_escaped}", "a");
            if (fp) {{
                fprintf(fp, "cmd %s\n", cmd);
                fclose(fp);
            }}
        }}
        if (!pre_no) {{
            /* Real LAMMPS FixExternal::setup() invokes callback at current step before advancing */
            invoke_and_tally(m, "setup");
        }}
        for (int s = 1; s <= steps; s++) {{
            m->step += 1;
            invoke_and_tally(m, "step");
        }}
    }}
    return NULL;
}}

void lammps_commands_string(void *handle, const char *str) {{ (void)handle; (void)str; }}

double lammps_get_thermo(void *handle, const char *name) {{
    MockCadenceLmp *m = (MockCadenceLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
    if (strcmp(name, "pe") == 0) return m->tallied_pe;
    return 0.0;
}}

void *lammps_extract_atom(void *handle, const char *name) {{
    MockCadenceLmp *m = (MockCadenceLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}}

void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {{
    (void)id;
    MockCadenceLmp *m = (MockCadenceLmp *)handle;
    m->cb = cb;
    m->cb_ptr = ptr;
}}

void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {{
    (void)id;
    MockCadenceLmp *m = (MockCadenceLmp *)handle;
    m->ext_energy = eng;
    /* Note: in real LAMMPS, pe is only tallied AFTER post_force returns (not inside callback) */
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
        "cc failed to compile cadence mock liblammps"
    );
}

#[test]
fn baandi_ces_samples_by_md_timestep_and_averages_frame_matched_pe() {
    let root = temp_dir("timestep_cadence_pe");
    let proj = root.join("job");
    fs::create_dir_all(&proj).unwrap();
    write_synthetic_upf(&proj);

    let ext = shared_lib_ext();
    let trace_ok = root.join("trace_ok.txt");
    let lib_ok = proj.join(format!("libmock_cadence_ok.{ext}"));
    compile_mock_lammps_realistic_cadence(&lib_ok, 100, 1, &trace_ok);

    // Case 1: start_step = 100, average_steps = 4, sample_interval = 2 -> exact samples [102, 104]
    let input_ok = proj.join("input_ok.toml");
    fs::write(
        &input_ok,
        ces_input_toml(
            &format!(
                r#"[md.lammps]
library_path = "libmock_cadence_ok.{ext}"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 4
sample_interval = 2"#
            ),
            r#"[ces]
mode = "dft-ces"
max_iterations = 1
energy_tol_ha = 1e-4
density_tol = 1e-3"#,
        ),
    )
    .unwrap();

    let out_ok = root.join("out_ok");
    let run_ok = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_ok)
        .arg("--output-dir")
        .arg(&out_ok)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        run_ok.status.success(),
        "baandi ces cadence case failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_ok.stdout),
        String::from_utf8_lossy(&run_ok.stderr)
    );

    let res: Value =
        serde_json::from_str(&fs::read_to_string(out_ok.join("results.json")).unwrap()).unwrap();
    let hist0 = &res["history"][0];
    assert_eq!(hist0["md_samples"], 2);
    let sampled_steps: Vec<i64> = hist0["sampled_timesteps"]
        .as_array()
        .expect("history[0].sampled_timesteps must be recorded")
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(
        sampled_steps,
        vec![102, 104],
        "must sample completed production timesteps [102, 104], not setup-shifted [101, 103]"
    );

    // Parse mock trace to obtain the exact coupling energies at steps 102 and 104, verify setup
    // force, and assert every production chunk passes the shared `start 100 stop 104` window.
    let trace_text = fs::read_to_string(&trace_ok).unwrap();
    let mut setup_seen_at_100 = false;
    let mut prod_run_cmds = Vec::<String>::new();
    let mut ext_by_step = std::collections::BTreeMap::<i64, f64>::new();
    let mut pe_by_step = std::collections::BTreeMap::<i64, f64>::new();
    for line in trace_text.lines() {
        if let Some(cmd_rest) = line.strip_prefix("cmd ") {
            prod_run_cmds.push(cmd_rest.to_owned());
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() == 6 {
            let phase = parts[0];
            let step: i64 = parts[1].parse().unwrap();
            let fx: f64 = parts[3].parse().unwrap();
            let ext_e: f64 = parts[4].parse().unwrap();
            let pe: f64 = parts[5].parse().unwrap();
            if phase == "setup" && step == 100 && fx.abs() > 0.0 {
                setup_seen_at_100 = true;
            }
            if phase == "step" {
                ext_by_step.insert(step, ext_e);
                pe_by_step.insert(step, pe);
            }
        }
    }
    assert!(
        setup_seen_at_100,
        "setup callback at step 100 must still apply physical forces"
    );
    assert_eq!(
        prod_run_cmds,
        vec![
            "run 2 start 100 stop 104 pre yes post no".to_owned(),
            "run 2 start 100 stop 104 pre no post no".to_owned(),
        ],
        "production chunks must share `start 100 stop 104` so ramped fixes stay interval-invariant"
    );

    const KCAL_TO_HA: f64 = 1.0 / 627.5094740631;
    // Independently known MM-only PE: mm_only_pe(102) = -18.0, mm_only_pe(104) = -30.0 -> mean = -24.0 kcal/mol
    let expected_mm_pure_ha = -24.0 * KCAL_TO_HA;
    let expected_grid_ha = 0.5 * (ext_by_step[&102] + ext_by_step[&104]) * KCAL_TO_HA;
    let expected_total_ha = 0.5 * (pe_by_step[&102] + pe_by_step[&104]) * KCAL_TO_HA;

    let fe = &res["final_energies"];
    let got_pure = fe["e_mm_pure_ha"].as_f64().unwrap();
    let got_grid = fe["e_mm_grid_ha"].as_f64().unwrap();
    let got_tot = fe["e_mm_total_ha"].as_f64().unwrap();
    assert!(
        (got_pure - expected_mm_pure_ha).abs() < 1e-11,
        "e_mm_pure_ha mismatch: got {got_pure}, expected {expected_mm_pure_ha}"
    );
    assert!(
        (got_grid - expected_grid_ha).abs() < 1e-11,
        "e_mm_grid_ha mismatch: got {got_grid}, expected {expected_grid_ha}"
    );
    assert!(
        (got_tot - expected_total_ha).abs() < 1e-11,
        "e_mm_total_ha mismatch: got {got_tot}, expected {expected_total_ha}"
    );

    // Verify deposited rho_mm.cube matches exact CIC average of frames 102 and 104 (not 101 and 103).
    let cube_text = fs::read_to_string(out_ok.join("iter_00/mm/rho_mm.cube")).unwrap();
    let mut lines = cube_text.lines();
    let _c1 = lines.next().unwrap();
    let _c2 = lines.next().unwrap();
    let nat: usize = lines
        .next()
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<isize>()
        .unwrap()
        .unsigned_abs();
    for _ in 0..(3 + nat) {
        lines.next().unwrap();
    }
    let got_rho: Vec<f64> = lines
        .flat_map(|l| l.split_whitespace())
        .map(|s| s.parse::<f64>().unwrap())
        .collect();
    let cell = dft_geometry::Cell::from_user_rows_bohr([
        [6.0, 0.0, 0.0],
        [0.0, 6.0, 0.0],
        [0.0, 0.0, 6.0],
    ])
    .unwrap();
    const ANG_TO_BOHR: f64 = 1.0 / 0.529177210903;
    let mut expected_rho = vec![0.0_f64; 12 * 12 * 12];
    for &step in &[102_i64, 104_i64] {
        let d = (step - 100) as f64;
        let pos_frac = [
            cell.cartesian_bohr_to_fractional([
                (0.45 + 0.14 * d) * ANG_TO_BOHR,
                (0.60 + 0.05 * d) * ANG_TO_BOHR,
                0.70 * ANG_TO_BOHR,
            ]),
            cell.cartesian_bohr_to_fractional([
                (1.15 + 0.14 * d) * ANG_TO_BOHR,
                (0.80 + 0.05 * d) * ANG_TO_BOHR,
                0.90 * ANG_TO_BOHR,
            ]),
        ];
        let frame_rho = dft_physics::ces::deposit_charges_cic(
            &pos_frac,
            &[-0.45, 0.45],
            [12, 12, 12],
            &cell,
            1,
        )
        .unwrap();
        for (dst, src) in expected_rho.iter_mut().zip(frame_rho.iter()) {
            *dst += 0.5 * src;
        }
    }
    let max_rho_diff = got_rho
        .iter()
        .zip(expected_rho.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rho_diff < 1e-6,
        "rho_mm.cube must match exact [102, 104] CIC mean (max diff = {max_rho_diff:.3e})"
    );

    // Case 2: 1 step with sample_interval = 2 must collect 0 samples and fail cleanly.
    let input_zero = proj.join("input_zero.toml");
    fs::write(
        &input_zero,
        ces_input_toml(
            &format!(
                r#"[md.lammps]
library_path = "libmock_cadence_ok.{ext}"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 1
sample_interval = 2"#
            ),
            r#"[ces]
mode = "dft-ces"
max_iterations = 1"#,
        ),
    )
    .unwrap();
    let run_zero = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_zero)
        .arg("--output-dir")
        .arg(root.join("out_zero"))
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        !run_zero.status.success(),
        "average_steps=1 with sample_interval=2 must fail with 0 samples"
    );
    let zero_stderr = String::from_utf8_lossy(&run_zero.stderr);
    assert!(
        zero_stderr.contains("0 samples"),
        "expected 0 samples error, got:\n{zero_stderr}"
    );

    // Case 3: incompatible `fix_modify <id> energy no` must be rejected cleanly.
    let trace_no = root.join("trace_no.txt");
    let lib_no = proj.join(format!("libmock_cadence_no_energy.{ext}"));
    compile_mock_lammps_realistic_cadence(&lib_no, 100, 0, &trace_no);
    let input_no = proj.join("input_no_energy.toml");
    fs::write(
        &input_no,
        ces_input_toml(
            &format!(
                r#"[md.lammps]
library_path = "libmock_cadence_no_energy.{ext}"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 4
sample_interval = 2"#
            ),
            r#"[ces]
mode = "dft-ces"
max_iterations = 1"#,
        ),
    )
    .unwrap();
    let run_no = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_no)
        .arg("--output-dir")
        .arg(root.join("out_no_energy"))
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        !run_no.status.success(),
        "fix_modify energy no must be rejected"
    );
    let no_stderr = String::from_utf8_lossy(&run_no.stderr);
    assert!(
        no_stderr.contains("energy yes"),
        "expected actionable fix_modify energy yes error, got:\n{no_stderr}"
    );

    let _ = fs::remove_dir_all(&root);
}

fn compile_mock_lammps_session_reuse(out_path: &Path, trace_path: &Path) {
    let c_path = out_path.with_extension("c");
    let trace_escaped = trace_path.to_string_lossy().replace('\\', "\\\\");
    let src = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);

typedef struct {{
    int nlocal;
    int64_t step;
    int64_t start_step;
    double temp_ramp;
    double x[2][3];
    double v[2][3];
    double f[2][3];
    double *x_ptrs[2];
    double *f_ptrs[2];
    double q[2];
    int types[2];
    double ext_energy;
    double tallied_pe;
    FixExtCb cb;
    void *cb_ptr;
}} MockReuseLmp;

static void trace_line(const char *msg) {{
    FILE *fp = fopen("{trace_escaped}", "a");
    if (fp) {{
        fprintf(fp, "%s\n", msg);
        fclose(fp);
    }}
}}

static void init_from_script(MockReuseLmp *m, const char *str) {{
    m->nlocal = 2;
    m->start_step = (strstr(str, "reset_timestep 100") != NULL) ? 100 : 0;
    m->step = m->start_step;
    m->temp_ramp = 300.0;
    m->x[0][0] = 0.50; m->x[0][1] = 0.60; m->x[0][2] = 0.70;
    m->x[1][0] = 1.20; m->x[1][1] = 0.85; m->x[1][2] = 0.90;
    m->v[0][0] = 0.08; m->v[0][1] = 0.02; m->v[0][2] = 0.01;
    m->v[1][0] = -0.04; m->v[1][1] = 0.03; m->v[1][2] = -0.01;
    m->f[0][0] = m->f[0][1] = m->f[0][2] = 0.0;
    m->f[1][0] = m->f[1][1] = m->f[1][2] = 0.0;
    m->q[0] = -0.42; m->q[1] = 0.42;
    m->types[0] = 1; m->types[1] = 2;
    m->ext_energy = 0.0;
    m->tallied_pe = -8.5;
}}

static void invoke_cb(MockReuseLmp *m) {{
    int32_t ids[2] = {{1, 2}};
    m->f[0][0] = m->f[0][1] = m->f[0][2] = 0.0;
    m->f[1][0] = m->f[1][1] = m->f[1][2] = 0.0;
    if (m->cb) {{
        m->cb(m->cb_ptr, m->step, m->nlocal, (void *)ids, m->x_ptrs, m->f_ptrs);
    }}
    double mm_pe = -8.5 - 0.004 * (m->temp_ramp - 300.0) - 0.15 * (m->x[0][0] - 0.50);
    m->tallied_pe = mm_pe + m->ext_energy;
}}

int lammps_config_has_mpi_support(void) {{ return 0; }}
int lammps_extract_setting(void *handle, const char *keyword) {{
    (void)handle;
    if (strcmp(keyword, "tagint") == 0) return 4;
    return -1;
}}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {{
    (void)argc; (void)argv; (void)comm;
    trace_line("open");
    MockReuseLmp *m = (MockReuseLmp *)calloc(1, sizeof(MockReuseLmp));
    m->x_ptrs[0] = m->x[0]; m->x_ptrs[1] = m->x[1];
    m->f_ptrs[0] = m->f[0]; m->f_ptrs[1] = m->f[1];
    return (void *)m;
}}

void lammps_close(void *handle) {{
    trace_line("close");
    free(handle);
}}

int lammps_version(void *handle) {{ (void)handle; return 20260930; }}

const char *lammps_command(void *handle, const char *cmd) {{
    MockReuseLmp *m = (MockReuseLmp *)handle;
    if (strcmp(cmd, "clear") == 0) {{
        trace_line("clear");
        m->step = 0;
        m->temp_ramp = 0.0;
        m->ext_energy = 0.0;
        m->cb = NULL;
        m->cb_ptr = NULL;
        return NULL;
    }}
    if (strncmp(cmd, "info variables out overwrite ", 29) == 0) {{
        const char *path = cmd + 29;
        FILE *fp = fopen(path, "w");
        if (fp) {{
            fprintf(fp, "Variable information:\n\n");
            fclose(fp);
        }}
        return NULL;
    }}
    if (strncmp(cmd, "run ", 4) == 0) {{
        int steps = atoi(cmd + 4);
        int pre_no = (strstr(cmd, "pre no") != NULL);
        long long r_start = m->step;
        long long r_stop = m->step + steps;
        const char *st = strstr(cmd, "start ");
        const char *sp = strstr(cmd, "stop ");
        if (st && sp) {{
            r_start = atoll(st + 6);
            r_stop = atoll(sp + 5);
        }}
        if (!pre_no) {{
            invoke_cb(m);
        }}
        for (int s = 1; s <= steps; s++) {{
            m->step += 1;
            double frac = (r_stop > r_start)
                ? (double)(m->step - r_start) / (double)(r_stop - r_start)
                : 0.0;
            m->temp_ramp = 300.0 + 200.0 * frac;
            double scale = 1.0 + 1.0e-4 * (m->temp_ramp - 300.0);
            for (int a = 0; a < 2; a++) {{
                for (int c = 0; c < 3; c++) {{
                    m->v[a][c] = m->v[a][c] * scale + 1.0e-4 * m->f[a][c];
                    m->x[a][c] += m->v[a][c];
                }}
            }}
            invoke_cb(m);
        }}
    }}
    return NULL;
}}

void lammps_commands_string(void *handle, const char *str) {{
    trace_line("script");
    init_from_script((MockReuseLmp *)handle, str);
}}

double lammps_get_thermo(void *handle, const char *name) {{
    MockReuseLmp *m = (MockReuseLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
    if (strcmp(name, "pe") == 0) return m->tallied_pe;
    if (strcmp(name, "temp") == 0) return m->temp_ramp;
    return 0.0;
}}

void *lammps_extract_atom(void *handle, const char *name) {{
    MockReuseLmp *m = (MockReuseLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}}

void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {{
    (void)id;
    MockReuseLmp *m = (MockReuseLmp *)handle;
    m->cb = cb;
    m->cb_ptr = ptr;
}}

void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {{
    (void)id;
    ((MockReuseLmp *)handle)->ext_energy = eng;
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
        "cc failed to compile reuse mock liblammps"
    );
}

#[test]
fn baandi_ces_in_memory_matches_cube_control_bit_for_bit() {
    let root = temp_dir("memory_parity");
    write_synthetic_upf(&root);
    let ext = shared_lib_ext();
    let lib_ctrl = root.join(format!("libmock_ctrl.{ext}"));
    let trace_ctrl = root.join("trace_ctrl.log");
    compile_mock_lammps_session_reuse(&lib_ctrl, &trace_ctrl);

    let lib_mem = root.join(format!("libmock_mem.{ext}"));
    let trace_mem = root.join("trace_mem.log");
    compile_mock_lammps_session_reuse(&lib_mem, &trace_mem);

    let lmp_script = root.join("solvent.in");
    fs::write(
        &lmp_script,
        "units real\nreset_timestep 100\nfix ces_ext all external pf/callback 1 1\nfix_modify ces_ext energy yes\n",
    )
    .unwrap();

    let make_input = |lib_name: &str| {
        format!(
            r#"[system]
name = "ces_memory_parity"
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
standard_threshold_ha = 1e-8

[output]
forces = true

[md.lammps]
library_path = "{lib_name}"
input_script = "solvent.in"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 2
average_steps = 6
sample_interval = 2
supercell_factor = 1
species_types = {{ "1" = "O", "2" = "H" }}

[ces]
mode = "dft-ces2"
max_iterations = 3
energy_tol_ha = 1e-12
density_tol = 1e-12
mixing_beta = 0.7
charge_smearing_bohr = 0.4
enable_induction = true

[[ces.bj_dispersion]]
qm_species = "He"
mm_type = 1
c6_au = 8.0
r0_bohr = 3.5
"#
        )
    };

    let input_ctrl = root.join("input_ctrl.toml");
    let input_mem = root.join("input_mem.toml");
    fs::write(&input_ctrl, make_input(&format!("libmock_ctrl.{ext}"))).unwrap();
    fs::write(&input_mem, make_input(&format!("libmock_mem.{ext}"))).unwrap();

    // Control group (#106 path): CUBE file exchange + fresh LAMMPS session per iteration.
    let out_ctrl = root.join("out_ctrl");
    let st_ctrl = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_ctrl)
        .arg("--output-dir")
        .arg(&out_ctrl)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .env("BAANDI_CES_EXCHANGE", "cube")
        .output()
        .unwrap();
    assert!(
        st_ctrl.status.success(),
        "control failed:\n{}",
        String::from_utf8_lossy(&st_ctrl.stderr)
    );

    // Default `baandi ces input.toml` (zero env overrides):
    // In-memory grid exchange + fresh LAMMPS session per iteration.
    let out_mem = root.join("out_mem");
    let st_mem = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_mem)
        .arg("--output-dir")
        .arg(&out_mem)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        st_mem.status.success(),
        "default in-memory failed:\n{}",
        String::from_utf8_lossy(&st_mem.stderr)
    );

    let res_ctrl: Value =
        serde_json::from_str(&fs::read_to_string(out_ctrl.join("results.json")).unwrap()).unwrap();
    let res_mem: Value =
        serde_json::from_str(&fs::read_to_string(out_mem.join("results.json")).unwrap()).unwrap();

    // Verify transport & session lifecycle accounting.
    assert_eq!(res_ctrl["exchange"]["mode"], "cube_file");
    assert!(res_ctrl["exchange"]["cube_reads"].as_u64().unwrap() > 0);
    assert_eq!(res_ctrl["lammps"]["session_opens"], 3);

    // Default `baandi ces` uses in-memory grid exchange AND opens a fresh LAMMPS session per iteration.
    assert_eq!(res_mem["exchange"]["mode"], "in_memory");
    assert_eq!(res_mem["exchange"]["cube_reads"], 0);
    assert_eq!(res_mem["lammps"]["session_opens"], 3);

    // CUBE files remain written strictly as verification & visualization outputs.
    for iter in 0..3 {
        assert!(
            out_mem
                .join(format!("iter_{iter:02}/qm/density.cube"))
                .is_file()
        );
        assert!(
            out_mem
                .join(format!("iter_{iter:02}/qm/electrostatic_potential.cube"))
                .is_file()
        );
        assert!(
            out_mem
                .join(format!("iter_{iter:02}/mm/rho_mm.cube"))
                .is_file()
        );
        assert!(
            out_mem
                .join(format!("iter_{iter:02}/mm/v_pauli.cube"))
                .is_file()
        );
    }

    // Verify bit-exact parity across every iteration: non-zero sample IDs, grids, forces, energies, and convergence.
    let h_ctrl = res_ctrl["history"].as_array().unwrap();
    let h_mem = res_mem["history"].as_array().unwrap();
    assert_eq!(h_ctrl.len(), 3);
    assert_eq!(h_mem.len(), 3);

    for iter in 0..3 {
        assert_eq!(
            h_mem[iter]["sampled_timesteps"],
            serde_json::json!([104, 106, 108]),
            "iter {iter}: non-zero reset_timestep 100 + equil 2 must sample [104, 106, 108]"
        );
        assert_eq!(
            h_mem[iter]["sampled_timesteps"], h_ctrl[iter]["sampled_timesteps"],
            "iter {iter}: sample IDs mismatch"
        );
        // Bit-exact SHA-256 digests on all 4 QM/MM grids and per-atom MD callback forces.
        assert_eq!(
            h_mem[iter]["grid_digests"], h_ctrl[iter]["grid_digests"],
            "iter {iter}: grid SHA-256 digest mismatch"
        );
        assert_eq!(
            h_mem[iter]["mm_forces"]["first_sample"]["sha256"],
            h_ctrl[iter]["mm_forces"]["first_sample"]["sha256"],
            "iter {iter}: first-sample per-atom MM forces mismatch"
        );
        assert_eq!(
            h_mem[iter]["mm_forces"]["last_sample"]["sha256"],
            h_ctrl[iter]["mm_forces"]["last_sample"]["sha256"],
            "iter {iter}: last-sample per-atom MM forces mismatch"
        );
        for key in [
            "e_qm_embedded_ha",
            "e_ces_qm_ha",
            "e_qm_internal_ha",
            "e_mm_total_ha",
            "e_mm_grid_ha",
            "e_mm_pure_ha",
            "e_disp_qm_mm_ha",
            "e_ces_total_ha",
        ] {
            let a = h_mem[iter][key].as_f64().unwrap();
            let b = h_ctrl[iter][key].as_f64().unwrap();
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "iter {iter} {key}: test={a:.16e} ctrl={b:.16e}"
            );
        }
        // QM ionic forces bit-exact match.
        assert_eq!(
            h_mem[iter]["qm_forces_ha_bohr"], h_ctrl[iter]["qm_forces_ha_bohr"],
            "iter {iter}: QM ionic forces mismatch"
        );
        // Separated walltime fields present and non-negative.
        for tkey in [
            "session_setup_s",
            "file_io_s",
            "qm_s",
            "md_s",
            "total_walltime_s",
        ] {
            let t = h_mem[iter]["timings"][tkey].as_f64().unwrap();
            assert!(t.is_finite() && t >= 0.0, "iter {iter} timing {tkey}={t}");
        }
    }
    assert_eq!(res_mem["converged"], res_ctrl["converged"]);
    assert_eq!(res_mem["final_energies"], res_ctrl["final_energies"]);
    for tkey in [
        "session_setup_s",
        "file_io_s",
        "qm_s",
        "md_s",
        "total_walltime_s",
    ] {
        let t = res_mem["timings"][tkey].as_f64().unwrap();
        assert!(t.is_finite() && t >= 0.0, "total timing {tkey}={t}");
    }

    // Fail-closed env-var validation.
    let bad_env = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&input_mem)
        .arg("--output-dir")
        .arg(root.join("out_bad_env"))
        .env("BAANDI_CES_EXCHANGE", "invalid_transport")
        .output()
        .unwrap();
    assert!(!bad_env.status.success());
    assert!(
        String::from_utf8_lossy(&bad_env.stderr).contains("BAANDI_CES_EXCHANGE"),
        "expected BAANDI_CES_EXCHANGE error"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn baandi_ces_isolates_stateful_lammps_variables_and_honors_working_dir_policy() {
    let root = temp_dir("stateful_vars_and_working_dir");
    let case_dir = root.join("nested_case");
    let caller_dir = root.join("caller_cwd");
    fs::create_dir_all(&case_dir).unwrap();
    fs::create_dir_all(&caller_dir).unwrap();

    write_synthetic_upf(&case_dir);
    // Place two DIFFERENT files with the SAME filename `water.data` in both directories so we
    // prove which file LAMMPS actually opens under default (`cwd`) vs explicit (`script_dir`).
    fs::write(caller_dir.join("water.data"), "CALLER_DATA\n").unwrap();
    fs::write(case_dir.join("water.data"), "SCRIPT_DATA\n").unwrap();

    let ext = shared_lib_ext();
    let lib_path = case_dir.join(format!("libmock_stateful_vars.{ext}"));
    let trace_path = root.join("var_trace.log");
    let c_path = lib_path.with_extension("c");
    let trace_escaped = trace_path.to_string_lossy().replace('\\', "\\\\");

    // Mock faithfully modeling TWO real LAMMPS behaviors:
    // 1. `read_data water.data` opens `water.data` relative to the process's current working
    //    directory, reads its marker line (`CALLER_DATA` vs `SCRIPT_DATA`), and shifts energy/x
    //    accordingly so the caller can observe which file LAMMPS actually loaded.
    // 2. Script-level `variable seed index 1001 2002 3003` + `next seed` resets cleanly only when
    //    a fresh LAMMPS session is opened on every iteration.
    let src = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);

typedef struct {{
    int seed_initialized;
    int seed_idx;
    int seeds[3];
    int active_seed;
    int64_t step;
    int has_err;
    char err_msg[256];
    double x[2][3];
    double f[2][3];
    double *x_ptrs[2];
    double *f_ptrs[2];
    double q[2];
    int types[2];
    double ext_energy;
    double base_pe;
    double tallied_pe;
    FixExtCb cb;
    void *cb_ptr;
}} MockVarLmp;

int lammps_config_has_mpi_support(void) {{ return 0; }}
int lammps_version(void *handle) {{ (void)handle; return 20260930; }}
int lammps_has_error(void *handle) {{ return ((MockVarLmp *)handle)->has_err; }}
int lammps_get_last_error_message(void *handle, char *buf, int buf_size) {{
    MockVarLmp *m = (MockVarLmp *)handle;
    snprintf(buf, (size_t)buf_size, "%s", m->err_msg);
    return m->has_err;
}}
int lammps_extract_setting(void *handle, const char *keyword) {{
    (void)handle;
    return strcmp(keyword, "tagint") == 0 ? 4 : -1;
}}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {{
    (void)argc; (void)argv; (void)comm;
    MockVarLmp *m = (MockVarLmp *)calloc(1, sizeof(MockVarLmp));
    m->seeds[0] = 1001; m->seeds[1] = 2002; m->seeds[2] = 3003;
    m->x_ptrs[0] = m->x[0]; m->x_ptrs[1] = m->x[1];
    m->f_ptrs[0] = m->f[0]; m->f_ptrs[1] = m->f[1];
    m->q[0] = -0.4; m->q[1] = 0.4;
    m->types[0] = 1; m->types[1] = 2;
    return (void *)m;
}}

void lammps_close(void *handle) {{ free(handle); }}

void lammps_commands_string(void *handle, const char *str) {{
    MockVarLmp *m = (MockVarLmp *)handle;
    char marker[64] = "NONE";
    double data_offset = 0.0;
    if (strstr(str, "read_data water.data") != NULL) {{
        FILE *data_fp = fopen("water.data", "r");
        if (!data_fp) {{
            m->has_err = 1;
            snprintf(m->err_msg, sizeof(m->err_msg), "Cannot open file water.data from current working directory");
            return;
        }}
        if (fgets(marker, (int)sizeof(marker), data_fp) != NULL) {{
            size_t len = strlen(marker);
            while (len > 0 && (marker[len - 1] == '\n' || marker[len - 1] == '\r')) {{
                marker[--len] = '\0';
            }}
        }}
        fclose(data_fp);
        if (strcmp(marker, "SCRIPT_DATA") == 0) {{
            data_offset = -2.5;
        }} else if (strcmp(marker, "CALLER_DATA") == 0) {{
            data_offset = -1.0;
        }}
    }}
    if (strstr(str, "variable seed index") != NULL && !m->seed_initialized) {{
        m->seed_initialized = 1;
        m->seed_idx = 0;
    }}
    m->active_seed = m->seeds[m->seed_idx % 3];
    if (strstr(str, "next seed") != NULL) {{
        m->seed_idx += 1;
    }}
    m->step = 0;
    double shift = 0.01 * (double)(m->active_seed - 1001);
    m->x[0][0] = 0.50 + shift; m->x[0][1] = 0.60; m->x[0][2] = 0.70;
    m->x[1][0] = 1.10 + shift; m->x[1][1] = 0.80; m->x[1][2] = 0.90;
    m->base_pe = -6.0 + data_offset - shift;
    m->tallied_pe = m->base_pe;
    FILE *fp = fopen("{trace_escaped}", "a");
    if (fp) {{
        fprintf(fp, "data=%s seed=%d\n", marker, m->active_seed);
        fclose(fp);
    }}
}}

const char *lammps_command(void *handle, const char *cmd) {{
    MockVarLmp *m = (MockVarLmp *)handle;
    if (strncmp(cmd, "run ", 4) == 0) {{
        int steps = atoi(cmd + 4);
        int pre_no = (strstr(cmd, "pre no") != NULL);
        int32_t ids[2] = {{1, 2}};
        if (!pre_no && m->cb) {{
            m->cb(m->cb_ptr, m->step, 2, (void *)ids, m->x_ptrs, m->f_ptrs);
            m->tallied_pe = m->base_pe + m->ext_energy;
        }}
        for (int s = 1; s <= steps; s++) {{
            m->step += 1;
            m->x[0][0] += 0.02;
            if (m->cb) {{
                m->cb(m->cb_ptr, m->step, 2, (void *)ids, m->x_ptrs, m->f_ptrs);
            }}
            m->tallied_pe = m->base_pe - 0.1 * (double)m->step + m->ext_energy;
        }}
    }}
    return NULL;
}}

double lammps_get_thermo(void *handle, const char *name) {{
    MockVarLmp *m = (MockVarLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
    if (strcmp(name, "pe") == 0) return m->tallied_pe;
    return 0.0;
}}

void *lammps_extract_atom(void *handle, const char *name) {{
    MockVarLmp *m = (MockVarLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}}

void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {{
    (void)id;
    MockVarLmp *m = (MockVarLmp *)handle;
    m->cb = cb;
    m->cb_ptr = ptr;
}}

void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {{
    (void)id;
    ((MockVarLmp *)handle)->ext_energy = eng;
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
        .arg(&lib_path)
        .arg(&c_path)
        .status()
        .unwrap();
    assert!(status.success());

    // Script using BOTH relative `read_data water.data` AND stateful `variable seed` + `next seed`.
    fs::write(
        case_dir.join("stateful_vars.in"),
        "units real\nread_data water.data\nvariable seed index 1001 2002 3003\nvelocity all create 300.0 ${seed}\nnext seed\nfix ces_ext all external pf/callback 1 1\nfix_modify ces_ext energy yes\n",
    )
    .unwrap();

    // Input A: default (`working_dir` omitted -> `"cwd"`, preserves existing `#106` behavior).
    let input_default = case_dir.join("input_default.toml");
    fs::write(
        &input_default,
        ces_input_toml(
            &format!(
                r#"[md.lammps]
library_path = "libmock_stateful_vars.{ext}"
input_script = "stateful_vars.in"
units = "real"
mpi_mode = "serial"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 4
sample_interval = 2"#
            ),
            r#"[ces]
mode = "dft-ces"
max_iterations = 3
energy_tol_ha = 1e-12
density_tol = 1e-12"#,
        ),
    )
    .unwrap();

    // Input B: explicit opt-in `working_dir = "script_dir"` (as used by Example 19).
    let input_script_dir = case_dir.join("input_script_dir.toml");
    fs::write(
        &input_script_dir,
        fs::read_to_string(&input_default).unwrap().replace(
            "input_script = \"stateful_vars.in\"\n",
            "input_script = \"stateful_vars.in\"\nworking_dir = \"script_dir\"\n",
        ),
    )
    .unwrap();

    // 1. Default (`working_dir` omitted -> `"cwd"`): MUST read `caller_dir/water.data` (`CALLER_DATA`)
    //    and anchor `--output-dir` to `caller_dir`.
    let st_default = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&caller_dir)
        .args([
            "ces",
            "../nested_case/input_default.toml",
            "--output-dir",
            "rel_results_cwd",
        ])
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        st_default.status.success(),
        "default working_dir=cwd failed:\n{}",
        String::from_utf8_lossy(&st_default.stderr)
    );
    let out_cwd_json = caller_dir.join("rel_results_cwd/results.json");
    assert!(out_cwd_json.is_file());
    assert!(!case_dir.join("rel_results_cwd").exists());
    let res_cwd: Value = serde_json::from_str(&fs::read_to_string(&out_cwd_json).unwrap()).unwrap();
    assert_eq!(res_cwd["exchange"]["mode"], "in_memory");
    assert_eq!(res_cwd["exchange"]["cube_reads"], 0);
    assert_eq!(res_cwd["lammps"]["working_dir"], "cwd");
    assert_eq!(res_cwd["lammps"]["session_opens"], 3);
    let trace_cwd: Vec<String> = fs::read_to_string(&trace_path)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        trace_cwd,
        vec![
            "data=CALLER_DATA seed=1001",
            "data=CALLER_DATA seed=1001",
            "data=CALLER_DATA seed=1001",
        ],
        "default working_dir=cwd must read caller_dir/water.data and isolate LAMMPS variables"
    );

    // Clear trace before testing explicit `working_dir = "script_dir"`.
    fs::write(&trace_path, "").unwrap();

    // 2. Explicit `working_dir = "script_dir"`: MUST read `case_dir/water.data` (`SCRIPT_DATA`)
    //    while STILL anchoring `--output-dir` to `caller_dir`.
    let st_script_dir = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&caller_dir)
        .args([
            "ces",
            "../nested_case/input_script_dir.toml",
            "--output-dir",
            "rel_results_script_dir",
        ])
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        st_script_dir.status.success(),
        "explicit working_dir=script_dir failed:\n{}",
        String::from_utf8_lossy(&st_script_dir.stderr)
    );
    let out_sdir_json = caller_dir.join("rel_results_script_dir/results.json");
    assert!(
        out_sdir_json.is_file(),
        "expected output anchored to caller CWD at {}",
        out_sdir_json.display()
    );
    assert!(
        !case_dir.join("rel_results_script_dir").exists(),
        "output must remain anchored to caller CWD and not leak into script directory"
    );
    let res_sdir: Value =
        serde_json::from_str(&fs::read_to_string(&out_sdir_json).unwrap()).unwrap();
    assert_eq!(res_sdir["exchange"]["mode"], "in_memory");
    assert_eq!(res_sdir["exchange"]["cube_reads"], 0);
    assert_eq!(res_sdir["lammps"]["working_dir"], "script_dir");
    assert_eq!(res_sdir["lammps"]["session_opens"], 3);
    let trace_sdir: Vec<String> = fs::read_to_string(&trace_path)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        trace_sdir,
        vec![
            "data=SCRIPT_DATA seed=1001",
            "data=SCRIPT_DATA seed=1001",
            "data=SCRIPT_DATA seed=1001",
        ],
        "working_dir=script_dir must read case_dir/water.data and isolate LAMMPS variables"
    );
    // Confirm the two distinct water.data files yielded distinct pure MM energies.
    let e_mm_cwd = res_cwd["final_energies"]["e_mm_pure_ha"].as_f64().unwrap();
    let e_mm_sdir = res_sdir["final_energies"]["e_mm_pure_ha"].as_f64().unwrap();
    assert!(
        (e_mm_cwd - e_mm_sdir).abs() > 1e-4,
        "expected distinct energies for CALLER_DATA ({e_mm_cwd}) vs SCRIPT_DATA ({e_mm_sdir})"
    );

    // 3. Fail-closed validation: `working_dir = "script_dir"` without `input_script` must be rejected.
    let input_bad = case_dir.join("input_bad_working_dir.toml");
    fs::write(
        &input_bad,
        fs::read_to_string(&input_script_dir)
            .unwrap()
            .replace("input_script = \"stateful_vars.in\"\n", ""),
    )
    .unwrap();
    let st_bad = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["validate"])
        .arg(&input_bad)
        .output()
        .unwrap();
    assert!(
        !st_bad.status.success(),
        "working_dir=script_dir without input_script must fail validation"
    );
    let bad_stderr = String::from_utf8_lossy(&st_bad.stderr);
    assert!(
        bad_stderr.contains("input_script"),
        "expected actionable error naming input_script, got:\n{bad_stderr}"
    );

    // 4. Fail-closed MPI guard: launching a serial liblammps under a multi-rank MPI launcher
    //    (e.g. `mpirun -np 2` setting OMPI_COMM_WORLD_SIZE=2) must be rejected immediately.
    let st_mpi_mismatch = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&caller_dir)
        .args([
            "ces",
            "../nested_case/input_default.toml",
            "--output-dir",
            "rel_results_mpi_err",
        ])
        .env("OMPI_COMM_WORLD_SIZE", "2")
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        !st_mpi_mismatch.status.success(),
        "serial liblammps under OMPI_COMM_WORLD_SIZE=2 must fail closed"
    );
    let mpi_err = String::from_utf8_lossy(&st_mpi_mismatch.stderr);
    assert!(
        mpi_err.contains("mpi_mode=serial") && mpi_err.contains("world_size=2"),
        "expected actionable MPI mismatch error, got:\n{mpi_err}"
    );

    let _ = fs::remove_dir_all(&root);
}

/// Compile a mock MPI-enabled `liblammps` exporting Open MPI symbols backed by POSIX FIFOs for a
/// 2-rank IPC test. Rank 0 writes to `MOCK_MPI_FIFO_01` and rank 1 reads from it during
/// `MPI_Bcast(root=0)`, faithfully reproducing the blocking collective wait that would deadlock
/// non-root ranks if rank 0 returned early on a QM error without broadcasting failure status.
#[cfg(unix)]
fn compile_mock_openmpi_lammps(out_path: &Path) {
    let c_path = out_path.with_extension("c");
    let src = r#"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);

/* Exported Open MPI predefined handle symbols (addresses passed as opaque handles). */
int ompi_mpi_comm_world = 1;
int ompi_mpi_double = 2;
int ompi_mpi_int64_t = 3;
int ompi_mpi_op_sum = 4;
int ompi_mpi_op_min = 5;
int ompi_mpi_op_max = 6;

static int g_initialized = 1;
static int g_finalized = 0;

static int mock_rank(void) {
    const char *s = getenv("MOCK_MPI_RANK");
    return s ? atoi(s) : 0;
}

static int mock_size(void) {
    const char *s = getenv("MOCK_MPI_SIZE");
    return s ? atoi(s) : 2;
}

static int write_all(int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

static int read_all(int fd, void *buf, size_t n) {
    unsigned char *p = (unsigned char *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int g_fifo_01_fd = -1;
static int g_fifo_10_fd = -1;

static int ensure_fifos_open(void) {
    if (g_fifo_01_fd >= 0 && g_fifo_10_fd >= 0) return 0;
    const char *f01 = getenv("MOCK_MPI_FIFO_01");
    const char *f10 = getenv("MOCK_MPI_FIFO_10");
    if (!f01) return -1;
    int r = mock_rank();
    if (r == 0) {
        if (g_fifo_01_fd < 0) {
            g_fifo_01_fd = open(f01, O_WRONLY);
            if (g_fifo_01_fd < 0) return -1;
        }
        if (f10 && g_fifo_10_fd < 0) {
            g_fifo_10_fd = open(f10, O_RDONLY);
            if (g_fifo_10_fd < 0) return -1;
        }
    } else {
        if (g_fifo_01_fd < 0) {
            g_fifo_01_fd = open(f01, O_RDONLY);
            if (g_fifo_01_fd < 0) return -1;
        }
        if (f10 && g_fifo_10_fd < 0) {
            g_fifo_10_fd = open(f10, O_WRONLY);
            if (g_fifo_10_fd < 0) return -1;
        }
    }
    return 0;
}

int MPI_Initialized(int *flag) { *flag = g_initialized; return 0; }
int MPI_Finalized(int *flag) { *flag = g_finalized; return 0; }
int MPI_Finalize(void) {
    g_finalized = 1;
    if (g_fifo_01_fd >= 0) {
        close(g_fifo_01_fd);
        g_fifo_01_fd = -1;
    }
    if (g_fifo_10_fd >= 0) {
        close(g_fifo_10_fd);
        g_fifo_10_fd = -1;
    }
    const char *dir = getenv("MOCK_MPI_FIN_DIR");
    if (dir) {
        char path[512];
        snprintf(path, sizeof(path), "%s/finalized_rank_%d", dir, mock_rank());
        FILE *f = fopen(path, "w");
        if (f) {
            fprintf(f, "ok\n");
            fclose(f);
        }
    }
    return 0;
}
int MPI_Comm_rank(void *comm, int *rank) { (void)comm; *rank = mock_rank(); return 0; }
int MPI_Comm_size(void *comm, int *size) { (void)comm; *size = mock_size(); return 0; }

static int g_bcast_f64_calls = 0;

int MPI_Bcast(void *buf, int count, void *datatype, int root, void *comm) {
    (void)comm;
    if (mock_size() <= 1 || count <= 0) return 0;
    size_t elem_sz = (datatype == (void *)&ompi_mpi_double || datatype == (void *)&ompi_mpi_int64_t)
        ? 8u
        : 1u;
    size_t bytes = (size_t)count * elem_sz;
    if (ensure_fifos_open() != 0 || g_fifo_01_fd < 0) return 1;
    int r = mock_rank();
    int rc = (r == root)
        ? write_all(g_fifo_01_fd, buf, bytes)
        : read_all(g_fifo_01_fd, buf, bytes);
    if (rc == 0 && datatype == (void *)&ompi_mpi_double) {
        g_bcast_f64_calls += 1;
        /* After the 3 QM f64 broadcasts (phi_qm, n_qm, pos_flat), optionally remove this rank's
           script_dir to simulate a single-rank `chdir` failure right before LAMMPS session init. */
        if (g_bcast_f64_calls == 3) {
            const char *rm_dir = getenv("MOCK_MPI_REMOVE_SCRIPT_DIR");
            const char *rm_file = getenv("MOCK_MPI_REMOVE_SCRIPT_FILE");
            if (rm_file && rm_file[0] != '\0') unlink(rm_file);
            if (rm_dir && rm_dir[0] != '\0') rmdir(rm_dir);
        }
    }
    return rc == 0 ? 0 : 1;
}

int MPI_Barrier(void *comm) {
    int64_t token = 42;
    return MPI_Bcast(&token, 1, (void *)&ompi_mpi_int64_t, 0, comm);
}

int MPI_Allreduce(const void *s, void *r, int count, void *dt, void *op, void *comm) {
    (void)comm;
    if (mock_size() <= 1 || count <= 0) {
        size_t elem_sz = (dt == (void *)&ompi_mpi_double || dt == (void *)&ompi_mpi_int64_t) ? 8u : 1u;
        memcpy(r, s, (size_t)count * elem_sz);
        return 0;
    }
    if (ensure_fifos_open() != 0 || g_fifo_01_fd < 0 || g_fifo_10_fd < 0) return 1;
    size_t elem_sz = (dt == (void *)&ompi_mpi_double || dt == (void *)&ompi_mpi_int64_t) ? 8u : 1u;
    size_t bytes = (size_t)count * elem_sz;
    unsigned char *peer = (unsigned char *)malloc(bytes);
    if (!peer) return 1;
    int rank = mock_rank();
    int rc = 0;
    if (rank == 0) {
        if (write_all(g_fifo_01_fd, s, bytes) != 0) rc = 1;
        if (rc == 0 && read_all(g_fifo_10_fd, peer, bytes) != 0) rc = 1;
    } else {
        if (read_all(g_fifo_01_fd, peer, bytes) != 0) rc = 1;
        if (rc == 0 && write_all(g_fifo_10_fd, s, bytes) != 0) rc = 1;
    }
    if (rc == 0) {
        if (dt == (void *)&ompi_mpi_int64_t) {
            const int64_t *a = (const int64_t *)s;
            const int64_t *b = (const int64_t *)peer;
            int64_t *out = (int64_t *)r;
            for (int i = 0; i < count; i++) {
                if (op == (void *)&ompi_mpi_op_max) out[i] = a[i] > b[i] ? a[i] : b[i];
                else if (op == (void *)&ompi_mpi_op_min) out[i] = a[i] < b[i] ? a[i] : b[i];
                else out[i] = a[i] + b[i];
            }
        } else if (dt == (void *)&ompi_mpi_double) {
            const double *a = (const double *)s;
            const double *b = (const double *)peer;
            double *out = (double *)r;
            for (int i = 0; i < count; i++) {
                out[i] = a[i] + b[i];
            }
        } else {
            memcpy(r, s, bytes);
        }
    }
    free(peer);
    return rc;
}

int MPI_Allgather(const void *s, int sc, void *sdt, void *r, int rc_n, void *rdt, void *comm) {
    (void)sdt; (void)rc_n; (void)rdt; (void)comm;
    if (mock_size() <= 1) {
        memcpy(r, s, (size_t)sc * 8u);
        return 0;
    }
    if (ensure_fifos_open() != 0 || g_fifo_01_fd < 0 || g_fifo_10_fd < 0) return 1;
    size_t bytes = (size_t)sc * 8u;
    unsigned char *dst = (unsigned char *)r;
    if (mock_rank() == 0) {
        memcpy(dst, s, bytes);
        if (write_all(g_fifo_01_fd, s, bytes) != 0) return 1;
        if (read_all(g_fifo_10_fd, dst + bytes, bytes) != 0) return 1;
    } else {
        memcpy(dst + bytes, s, bytes);
        if (read_all(g_fifo_01_fd, dst, bytes) != 0) return 1;
        if (write_all(g_fifo_10_fd, s, bytes) != 0) return 1;
    }
    return 0;
}

int MPI_Allgatherv(const void *s, int sc, void *sdt, void *r, const int *rc_arr, const int *displs, void *rdt, void *comm) {
    (void)sdt; (void)rdt; (void)comm;
    if (mock_size() <= 1) {
        memcpy(r, s, (size_t)sc * 8u);
        return 0;
    }
    if (ensure_fifos_open() != 0 || g_fifo_01_fd < 0 || g_fifo_10_fd < 0) return 1;
    unsigned char *dst = (unsigned char *)r;
    size_t b0 = (size_t)rc_arr[0] * 8u;
    size_t b1 = (size_t)rc_arr[1] * 8u;
    if (mock_rank() == 0) {
        if (b0 > 0) memcpy(dst + (size_t)displs[0] * 8u, s, b0);
        if (b0 > 0 && write_all(g_fifo_01_fd, s, b0) != 0) return 1;
        if (b1 > 0 && read_all(g_fifo_10_fd, dst + (size_t)displs[1] * 8u, b1) != 0) return 1;
    } else {
        if (b1 > 0) memcpy(dst + (size_t)displs[1] * 8u, s, b1);
        if (b0 > 0 && read_all(g_fifo_01_fd, dst + (size_t)displs[0] * 8u, b0) != 0) return 1;
        if (b1 > 0 && write_all(g_fifo_10_fd, s, b1) != 0) return 1;
    }
    return 0;
}

/* Realistic 2-rank mock liblammps supporting optional single-rank FFI callback error injection. */
typedef struct {
    int64_t step;
    int cb_calls;
    double x[1][3];
    double f[1][3];
    double *x_ptrs[1];
    double *f_ptrs[1];
    double q[1];
    int types[1];
    double ext_energy;
    double base_pe;
    FixExtCb cb;
    void *cb_ptr;
} MockOmpiLmp;

int lammps_config_has_mpi_support(void) { return 1; }
int lammps_version(void *h) { (void)h; return 20260930; }
double lammps_get_natoms(void *h) { (void)h; return (double)mock_size(); }
void *lammps_open_no_mpi(int argc, char **argv, void *comm) {
    (void)argc; (void)argv; (void)comm;
    /* During MD session open (after QM broadcasts), simulate real MPI LAMMPS collective init
       by recording an open marker and entering MPI_Barrier. */
    if (g_bcast_f64_calls >= 3) {
        const char *dir = getenv("MOCK_MPI_FIN_DIR");
        if (dir) {
            char path[512];
            snprintf(path, sizeof(path), "%s/lammps_opened_rank_%d", dir, mock_rank());
            FILE *f = fopen(path, "w");
            if (f) {
                fprintf(f, "opened\n");
                fclose(f);
            }
        }
        MPI_Barrier((void *)&ompi_mpi_comm_world);
    }
    MockOmpiLmp *m = (MockOmpiLmp *)calloc(1, sizeof(MockOmpiLmp));
    int r = mock_rank();
    m->x[0][0] = 0.5 + 0.4 * r;
    m->x[0][1] = 0.5;
    m->x[0][2] = 0.5;
    m->x_ptrs[0] = m->x[0];
    m->f_ptrs[0] = m->f[0];
    m->q[0] = (r == 0) ? -0.3 : 0.3;
    m->types[0] = r + 1;
    m->base_pe = -4.0;
    return (void *)m;
}
void lammps_close(void *h) { free(h); }
static void mock_invoke_cb(MockOmpiLmp *m) {
    if (!m->cb) return;
    m->cb_calls += 1;
    int32_t ids[1] = { mock_rank() + 1 };
    const char *inj_rank_s = getenv("MOCK_MPI_INJECT_CB_ERR_RANK");
    const char *inj_call_s = getenv("MOCK_MPI_INJECT_CB_ERR_CALL");
    int inj_rank = inj_rank_s ? atoi(inj_rank_s) : -1;
    int inj_call = inj_call_s ? atoi(inj_call_s) : 4;
    if (mock_rank() == inj_rank && m->cb_calls == inj_call) {
        /* Inject an FFI input pointer error ONLY on the target rank during MD. */
        m->cb(m->cb_ptr, m->step, 1, (void *)ids, NULL, m->f_ptrs);
    } else {
        m->cb(m->cb_ptr, m->step, 1, (void *)ids, m->x_ptrs, m->f_ptrs);
    }
}
const char *lammps_command(void *h, const char *cmd) {
    MockOmpiLmp *m = (MockOmpiLmp *)h;
    if (strncmp(cmd, "run ", 4) == 0) {
        int steps = atoi(cmd + 4);
        int pre_no = (strstr(cmd, "pre no") != NULL);
        if (!pre_no) {
            mock_invoke_cb(m);
        }
        for (int s = 1; s <= steps; s++) {
            m->step += 1;
            mock_invoke_cb(m);
        }
    }
    return NULL;
}
void lammps_commands_string(void *h, const char *s) { (void)h; (void)s; }
double lammps_get_thermo(void *h, const char *n) {
    MockOmpiLmp *m = (MockOmpiLmp *)h;
    if (strcmp(n, "step") == 0) return (double)m->step;
    if (strcmp(n, "pe") == 0) return m->base_pe + m->ext_energy;
    return 0.0;
}
void *lammps_extract_atom(void *h, const char *n) {
    MockOmpiLmp *m = (MockOmpiLmp *)h;
    if (strcmp(n, "q") == 0) return (void *)m->q;
    if (strcmp(n, "type") == 0) return (void *)m->types;
    return NULL;
}
void lammps_set_fix_external_callback(void *h, const char *id, FixExtCb cb, void *p) {
    (void)id;
    MockOmpiLmp *m = (MockOmpiLmp *)h;
    m->cb = cb;
    m->cb_ptr = p;
}
void lammps_fix_external_set_energy_global(void *h, const char *id, double e) {
    (void)id;
    ((MockOmpiLmp *)h)->ext_energy = e;
}
int lammps_has_error(void *h) { (void)h; return 0; }
int lammps_get_last_error_message(void *h, char *b, int n) { (void)h; if (n > 0) b[0] = '\0'; return 0; }
"#;
    fs::write(&c_path, src).expect("write mock Open MPI liblammps C source");
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let st = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(out_path)
        .arg(&c_path)
        .status()
        .expect("invoke C compiler `cc`");
    assert!(st.success(), "cc failed to compile mock Open MPI liblammps");
}

#[cfg(unix)]
#[test]
fn mpi_rank0_qm_failure_terminates_all_ranks_without_deadlock() {
    let root = temp_dir("mpi_rank0_qm_fail");
    let ext = shared_lib_ext();
    let lib = root.join(format!("libmock_ompi.{ext}"));
    compile_mock_openmpi_lammps(&lib);

    let fifo = root.join("mpi_01.fifo");
    let mkfifo_st = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("invoke mkfifo");
    assert!(mkfifo_st.success(), "mkfifo failed");
    // Script identity agreement needs both directions, even when no script is set.
    let fifo10 = root.join("mpi_10.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo10)
            .status()
            .unwrap()
            .success()
    );

    // Deliberately point the pseudopotential to a missing UPF so rank 0's QM step fails inside
    // `execute_with_ces_memory` AFTER `config.prepare()` succeeds on all ranks. Without rank-0
    // status broadcast before `MPI_Bcast`, rank 1 would hang indefinitely blocked on `fifo`.
    let input = root.join("input_fail_qm.toml");
    let toml = ces_input_toml(
        &format!(
            r#"[md.lammps]
library_path = "libmock_ompi.{ext}"
units = "real"
mpi_mode = "mpi"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 2
sample_interval = 1"#
        ),
        r#"[ces]
mode = "dft-ces"
max_iterations = 2"#,
    )
    .replace("He = \"He.xml\"", "He = \"does_not_exist_qm_failure.upf\"");
    fs::write(&input, toml).unwrap();

    let out_dir = root.join("out");
    let spawn_rank = |rank: i32| {
        Command::new(env!("CARGO_BIN_EXE_baandi"))
            .args(["ces"])
            .arg(&input)
            .arg("--output-dir")
            .arg(&out_dir)
            .env("MOCK_MPI_RANK", rank.to_string())
            .env("MOCK_MPI_SIZE", "2")
            .env("MOCK_MPI_FIFO_01", &fifo)
            .env("MOCK_MPI_FIFO_10", &fifo10)
            .env("MOCK_MPI_FIN_DIR", &root)
            .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn baandi ces mock MPI rank")
    };

    let mut child0 = spawn_rank(0);
    let mut child1 = spawn_rank(1);

    // Wait with a strict timeout so a regression (rank-1 broadcast deadlock) fails fast instead of
    // hanging CI forever.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let (mut done0, mut done1) = (false, false);
    while !(done0 && done1) {
        if !done0 && child0.try_wait().unwrap().is_some() {
            done0 = true;
        }
        if !done1 && child1.try_wait().unwrap().is_some() {
            done1 = true;
        }
        if done0 && done1 {
            break;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child0.kill();
            let _ = child1.kill();
            let _ = child0.wait();
            let _ = child1.wait();
            panic!(
                "MPI deadlock detected: rank 0 (done={done0}) / rank 1 (done={done1}) did not exit \
                 within 15 s after forced rank-0 QM failure"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    let out0 = child0.wait_with_output().unwrap();
    let out1 = child1.wait_with_output().unwrap();
    assert!(
        !out0.status.success(),
        "rank 0 must exit non-zero on forced QM failure"
    );
    assert!(
        !out1.status.success(),
        "rank 1 must exit non-zero after receiving rank-0 QM failure status"
    );

    let err0 = String::from_utf8_lossy(&out0.stderr);
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        err0.contains("does_not_exist_qm_failure.upf") || err0.contains("No such file"),
        "expected rank 0 stderr to report the QM failure, got:\n{err0}"
    );
    assert!(
        err1.contains("MPI rank 0 failed during QM step (iteration 0)")
            && err1.contains("terminating rank 1 cleanly"),
        "expected rank 1 stderr to report clean collective termination, got:\n{err1}"
    );
    assert!(
        root.join("finalized_rank_0").exists() && root.join("finalized_rank_1").exists(),
        "both ranks must call MPI_Finalize before exiting on error"
    );

    let _ = fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn mpi_script_body_mismatch_fails_on_all_ranks_before_qm() {
    let root = temp_dir("mpi_script_identity");
    let lib = root.join(format!("libmock_script_identity.{}", shared_lib_ext()));
    compile_mock_openmpi_lammps(&lib);
    let fifo01 = root.join("mpi_01.fifo");
    let fifo10 = root.join("mpi_10.fifo");
    for fifo in [&fifo01, &fifo10] {
        assert!(Command::new("mkfifo").arg(fifo).status().unwrap().success());
    }
    // Identical TOML and relative script names, but different rank-local bodies.
    // No UPF exists: the script identity error must precede even QM preparation.
    let input = ces_input_toml(
        &format!(
            "[md.lammps]\nlibrary_path = \"{}\"\ninput_script = \"script.in\"\nworking_dir = \"script_dir\"\nmpi_mode = \"mpi\"\nunits = \"real\"\nfix_id = \"ces_ext\"\naverage_steps = 2\n",
            lib.display()
        ),
        "[ces]\nmode = \"dft-ces2\"\nmax_iterations = 1\n",
    );
    let out_dir = root.join("out");
    let mut children = Vec::new();
    for rank in 0..2 {
        let dir = root.join(format!("rank{rank}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("input.toml"), &input).unwrap();
        fs::write(dir.join("script.in"), format!("print \"rank {rank}\"\n")).unwrap();
        children.push(
            Command::new(env!("CARGO_BIN_EXE_baandi"))
                .current_dir(&dir)
                .args(["ces", "input.toml", "--output-dir"])
                .arg(&out_dir)
                .env("MOCK_MPI_RANK", rank.to_string())
                .env("MOCK_MPI_SIZE", "2")
                .env("MOCK_MPI_FIFO_01", &fifo01)
                .env("MOCK_MPI_FIFO_10", &fifo10)
                .env("MOCK_MPI_FIN_DIR", &root)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap(),
        );
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        if children
            .iter_mut()
            .all(|child| child.try_wait().unwrap().is_some())
        {
            break;
        }
        if std::time::Instant::now() >= deadline {
            for child in &mut children {
                let _ = child.kill();
                let _ = child.wait();
            }
            panic!("script mismatch did not terminate both ranks within 20 seconds");
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let message = "CES LAMMPS input script differs between ranks; refusing to execute";
    let mut errors = Vec::new();
    for child in children {
        let result = child.wait_with_output().unwrap();
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        errors.push(
            stderr
                .lines()
                .find(|line| line.contains(message))
                .expect(&stderr)
                .to_string(),
        );
    }
    assert_eq!(
        errors[0], errors[1],
        "every rank must report the same mismatch"
    );
    assert!(
        !out_dir.exists(),
        "must fail before staging a QM output directory"
    );
    assert!(root.join("finalized_rank_0").exists() && root.join("finalized_rank_1").exists());
    let _ = fs::remove_dir_all(root);
}

#[cfg(unix)]
#[test]
fn mpi_rank1_md_callback_error_terminates_all_ranks_without_deadlock() {
    let root = temp_dir("mpi_rank1_md_cb_fail");
    write_synthetic_upf(&root);
    let ext = shared_lib_ext();
    let lib = root.join(format!("libmock_ompi_md.{ext}"));
    compile_mock_openmpi_lammps(&lib);

    let fifo01 = root.join("mpi_01.fifo");
    let fifo10 = root.join("mpi_10.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo01)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("mkfifo")
            .arg(&fifo10)
            .status()
            .unwrap()
            .success()
    );

    let input = root.join("input_md_fail.toml");
    let toml = ces_input_toml(
        &format!(
            r#"[md.lammps]
library_path = "libmock_ompi_md.{ext}"
units = "real"
mpi_mode = "mpi"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 2
sample_interval = 1"#
        ),
        r#"[ces]
mode = "dft-ces"
max_iterations = 2"#,
    );
    fs::write(&input, toml).unwrap();

    let out_dir = root.join("out");
    let spawn_rank = |rank: i32| {
        Command::new(env!("CARGO_BIN_EXE_baandi"))
            .args(["ces"])
            .arg(&input)
            .arg("--output-dir")
            .arg(&out_dir)
            .env("MOCK_MPI_RANK", rank.to_string())
            .env("MOCK_MPI_SIZE", "2")
            .env("MOCK_MPI_FIFO_01", &fifo01)
            .env("MOCK_MPI_FIFO_10", &fifo10)
            .env("MOCK_MPI_FIN_DIR", &root)
            // Inject NULL `x` pointer ONLY on rank 1 on callback #4 (first production MD callback
            // after the 3 Phase-0 `verify_fix_external_energy_included` probe calls succeed).
            .env("MOCK_MPI_INJECT_CB_ERR_RANK", "1")
            .env("MOCK_MPI_INJECT_CB_ERR_CALL", "4")
            .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn baandi ces mock MPI rank")
    };

    let mut child0 = spawn_rank(0);
    let mut child1 = spawn_rank(1);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let (mut done0, mut done1) = (false, false);
    while !(done0 && done1) {
        if !done0 && child0.try_wait().unwrap().is_some() {
            done0 = true;
        }
        if !done1 && child1.try_wait().unwrap().is_some() {
            done1 = true;
        }
        if done0 && done1 {
            break;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child0.kill();
            let _ = child1.kill();
            let _ = child0.wait();
            let _ = child1.wait();
            panic!(
                "MPI deadlock detected: rank 0 (done={done0}) / rank 1 (done={done1}) did not exit \
                 within 20 s after rank-1-only MD callback error"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    let out0 = child0.wait_with_output().unwrap();
    let out1 = child1.wait_with_output().unwrap();
    assert!(
        !out0.status.success(),
        "rank 0 must exit non-zero after rank 1 MD callback failure"
    );
    assert!(
        !out1.status.success(),
        "rank 1 must exit non-zero on injected MD callback input error"
    );

    let err0 = String::from_utf8_lossy(&out0.stderr);
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        err1.contains("NULL x or fexternal"),
        "expected rank 1 stderr to report FFI callback input error, got:\n{err1}"
    );
    assert!(
        err0.contains("another MPI rank encountered an MD callback error")
            && err0.contains("terminating rank 0 cleanly"),
        "expected rank 0 stderr to report collective termination, got:\n{err0}"
    );
    assert!(
        root.join("finalized_rank_0").exists() && root.join("finalized_rank_1").exists(),
        "both ranks must call MPI_Finalize before exiting on MD callback error"
    );

    let _ = fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn mpi_rank1_script_dir_chdir_failure_aborts_before_lammps_init() {
    let root = temp_dir("mpi_rank1_chdir_fail");
    let ext = shared_lib_ext();
    let lib = root.join(format!("libmock_ompi_chdir.{ext}"));
    compile_mock_openmpi_lammps(&lib);

    let fifo01 = root.join("mpi_01.fifo");
    let fifo10 = root.join("mpi_10.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo01)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("mkfifo")
            .arg(&fifo10)
            .status()
            .unwrap()
            .success()
    );

    // Give each rank its own case directory with an identical relative `sub/script.in` and
    // `working_dir = "script_dir"`. Both ranks read `sub/script.in` cleanly at startup; right
    // after QM broadcasts finish, rank 1's `sub/` directory disappears so ONLY rank 1 fails
    // `chdir` to `script_dir`. Both ranks must agree on failure BEFORE `lammps_open_no_mpi`.
    let rank0_dir = root.join("rank0_case");
    let rank1_dir = root.join("rank1_case");
    for d in [&rank0_dir, &rank1_dir] {
        fs::create_dir_all(d.join("sub")).unwrap();
        write_synthetic_upf(d);
        fs::write(
            d.join("sub/script.in"),
            "units real\nfix ces_ext all external pf/callback 1 1\nfix_modify ces_ext energy yes\n",
        )
        .unwrap();
        let toml = ces_input_toml(
            &format!(
                r#"[md.lammps]
library_path = "{}"
input_script = "sub/script.in"
working_dir = "script_dir"
units = "real"
mpi_mode = "mpi"
fix_id = "ces_ext"
equil_steps = 0
average_steps = 2
sample_interval = 1"#,
                lib.display()
            ),
            r#"[ces]
mode = "dft-ces"
max_iterations = 2"#,
        );
        fs::write(d.join("input.toml"), toml).unwrap();
    }

    let out_dir = root.join("out");
    let mut child0 = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&rank0_dir)
        .args(["ces", "input.toml", "--output-dir"])
        .arg(&out_dir)
        .env("MOCK_MPI_RANK", "0")
        .env("MOCK_MPI_SIZE", "2")
        .env("MOCK_MPI_FIFO_01", &fifo01)
        .env("MOCK_MPI_FIFO_10", &fifo10)
        .env("MOCK_MPI_FIN_DIR", &root)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn rank 0");

    let mut child1 = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .current_dir(&rank1_dir)
        .args(["ces", "input.toml", "--output-dir"])
        .arg(&out_dir)
        .env("MOCK_MPI_RANK", "1")
        .env("MOCK_MPI_SIZE", "2")
        .env("MOCK_MPI_FIFO_01", &fifo01)
        .env("MOCK_MPI_FIFO_10", &fifo10)
        .env("MOCK_MPI_FIN_DIR", &root)
        .env(
            "MOCK_MPI_REMOVE_SCRIPT_FILE",
            rank1_dir.join("sub/script.in"),
        )
        .env("MOCK_MPI_REMOVE_SCRIPT_DIR", rank1_dir.join("sub"))
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn rank 1");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let (mut done0, mut done1) = (false, false);
    while !(done0 && done1) {
        if !done0 && child0.try_wait().unwrap().is_some() {
            done0 = true;
        }
        if !done1 && child1.try_wait().unwrap().is_some() {
            done1 = true;
        }
        if done0 && done1 {
            break;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child0.kill();
            let _ = child1.kill();
            let _ = child0.wait();
            let _ = child1.wait();
            panic!(
                "MPI deadlock detected: rank 0 (done={done0}) / rank 1 (done={done1}) did not exit \
                 within 20 s after rank-1-only script_dir chdir failure"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    let out0 = child0.wait_with_output().unwrap();
    let out1 = child1.wait_with_output().unwrap();
    assert!(
        !out0.status.success(),
        "rank 0 must exit non-zero when rank 1 fails script_dir chdir"
    );
    assert!(
        !out1.status.success(),
        "rank 1 must exit non-zero on script_dir chdir failure"
    );

    let err0 = String::from_utf8_lossy(&out0.stderr);
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        err0.contains("another MPI rank failed during LAMMPS working directory setup")
            && err0.contains("terminating rank 0 cleanly"),
        "expected rank 0 stderr to report collective chdir abort, got:\n{err0}"
    );
    assert!(
        err1.contains("No such file") || err1.contains("working directory") || err1.contains("sub"),
        "expected rank 1 stderr to report chdir failure, got:\n{err1}"
    );
    assert!(
        !root.join("lammps_opened_rank_0").exists() && !root.join("lammps_opened_rank_1").exists(),
        "neither rank may enter collective lammps_open_no_mpi when chdir fails on any rank"
    );
    assert!(
        root.join("finalized_rank_0").exists() && root.join("finalized_rank_1").exists(),
        "both ranks must call MPI_Finalize before exiting on chdir failure"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn baandi_ces_opt_in_reuse_reset_matches_fresh_bit_exact_and_rejects_nested_if_variables() {
    let root = temp_dir("opt_in_reuse_reset_and_nested_if");
    write_synthetic_upf(&root);
    let ext = shared_lib_ext();
    let lib_ctrl = root.join(format!("libmock_ctrl.{ext}"));
    let trace_ctrl = root.join("trace_ctrl.log");
    compile_mock_lammps_session_reuse(&lib_ctrl, &trace_ctrl);

    let lib_reuse = root.join(format!("libmock_reuse.{ext}"));
    let trace_reuse = root.join("trace_reuse.log");
    compile_mock_lammps_session_reuse(&lib_reuse, &trace_reuse);

    // 1. Clean stateless script: opt-in `session_mode = "reuse_reset"` must reuse 1 session,
    //    run 2 `clear` resets, and match `#106` `cube` + `fresh` bit-for-bit.
    fs::write(
        root.join("clean.in"),
        "units real\nreset_timestep 100\nfix ces_ext all external pf/callback 1 1\nfix_modify ces_ext energy yes\n",
    )
    .unwrap();

    let make_toml = |lib_name: &str, script_name: &str, extra_lmp: &str| {
        ces_input_toml(
            &format!(
                r#"[md.lammps]
library_path = "{lib_name}"
input_script = "{script_name}"
units = "real"
mpi_mode = "serial"
{extra_lmp}fix_id = "ces_ext"
equil_steps = 2
average_steps = 6
sample_interval = 2
species_types = {{ "1" = "O", "2" = "H" }}"#
            ),
            r#"[ces]
mode = "dft-ces2"
max_iterations = 3
energy_tol_ha = 1e-12
density_tol = 1e-12
mixing_beta = 0.7
charge_smearing_bohr = 0.4
enable_induction = true"#,
        )
    };

    let in_ctrl = root.join("in_ctrl.toml");
    let in_reuse = root.join("in_reuse.toml");
    fs::write(
        &in_ctrl,
        make_toml(&format!("libmock_ctrl.{ext}"), "clean.in", ""),
    )
    .unwrap();
    fs::write(
        &in_reuse,
        make_toml(
            &format!("libmock_reuse.{ext}"),
            "clean.in",
            "session_mode = \"reuse_reset\"\n",
        ),
    )
    .unwrap();

    let out_ctrl = root.join("out_ctrl");
    let st_ctrl = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&in_ctrl)
        .arg("--output-dir")
        .arg(&out_ctrl)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .env("BAANDI_CES_EXCHANGE", "cube")
        .output()
        .unwrap();
    assert!(
        st_ctrl.status.success(),
        "ctrl failed:\n{}",
        String::from_utf8_lossy(&st_ctrl.stderr)
    );

    let out_reuse = root.join("out_reuse");
    let st_reuse = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&in_reuse)
        .arg("--output-dir")
        .arg(&out_reuse)
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        st_reuse.status.success(),
        "opt-in reuse_reset failed:\n{}",
        String::from_utf8_lossy(&st_reuse.stderr)
    );

    let res_ctrl: Value =
        serde_json::from_str(&fs::read_to_string(out_ctrl.join("results.json")).unwrap()).unwrap();
    let res_reuse: Value =
        serde_json::from_str(&fs::read_to_string(out_reuse.join("results.json")).unwrap()).unwrap();

    assert_eq!(res_ctrl["lammps"]["session_mode"], "fresh_per_iteration");
    assert_eq!(res_ctrl["lammps"]["session_opens"], 3);
    assert_eq!(res_ctrl["lammps"]["session_resets"], 0);

    assert_eq!(res_reuse["exchange"]["mode"], "in_memory");
    assert_eq!(res_reuse["exchange"]["cube_reads"], 0);
    assert_eq!(
        res_reuse["lammps"]["session_mode"],
        "reuse_reset_initial_state"
    );
    assert_eq!(res_reuse["lammps"]["session_reused"], true);
    assert_eq!(res_reuse["lammps"]["session_opens"], 1);
    assert_eq!(res_reuse["lammps"]["session_resets"], 2);

    let trace_txt = fs::read_to_string(&trace_reuse).unwrap();
    assert_eq!(trace_txt.lines().filter(|&l| l == "open").count(), 2);
    assert_eq!(trace_txt.lines().filter(|&l| l == "clear").count(), 2);
    assert_eq!(trace_txt.lines().filter(|&l| l == "script").count(), 3);

    for iter in 0..3 {
        assert_eq!(
            res_reuse["history"][iter]["sampled_timesteps"],
            res_ctrl["history"][iter]["sampled_timesteps"]
        );
        assert_eq!(
            res_reuse["history"][iter]["grid_digests"],
            res_ctrl["history"][iter]["grid_digests"]
        );
        assert_eq!(
            res_reuse["history"][iter]["mm_forces"],
            res_ctrl["history"][iter]["mm_forces"]
        );
        for key in [
            "e_qm_embedded_ha",
            "e_ces_qm_ha",
            "e_qm_internal_ha",
            "e_mm_total_ha",
            "e_mm_grid_ha",
            "e_mm_pure_ha",
            "e_ces_total_ha",
        ] {
            let a = res_reuse["history"][iter][key].as_f64().unwrap();
            let b = res_ctrl["history"][iter][key].as_f64().unwrap();
            assert_eq!(a.to_bits(), b.to_bits(), "iter {iter} {key}: {a} != {b}");
        }
    }

    // 2. Adversarial nested `if ... then "variable ..." "next ..."` script MUST be rejected
    //    fail-closed under `session_mode = "reuse_reset"`, while default `fresh` succeeds.
    fs::write(
        root.join("nested_if_var.in"),
        "units real\nif \"1 == 1\" then \"variable seed index 1001 2002\" \"next seed\"\nfix ces_ext all external pf/callback 1 1\nfix_modify ces_ext energy yes\n",
    )
    .unwrap();
    let in_nested_reuse = root.join("in_nested_reuse.toml");
    fs::write(
        &in_nested_reuse,
        make_toml(
            &format!("libmock_reuse.{ext}"),
            "nested_if_var.in",
            "session_mode = \"reuse_reset\"\n",
        ),
    )
    .unwrap();
    let st_nested_rejected = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&in_nested_reuse)
        .arg("--output-dir")
        .arg(root.join("out_nested_rejected"))
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        !st_nested_rejected.status.success(),
        "reuse_reset must reject nested `if ... then \"variable ...\"` fail-closed"
    );
    let nested_err = String::from_utf8_lossy(&st_nested_rejected.stderr);
    assert!(
        nested_err.contains("if") && nested_err.contains("fresh"),
        "expected actionable error naming `if` and `fresh`, got:\n{nested_err}"
    );

    // 3. `session_mode = "reuse_reset"` is strictly restricted to serial liblammps until
    //    multi-rank MPI reuse parity and single-rank failure collective termination are verified:
    //    (a) `baandi validate` rejects `mpi_mode = "mpi"` + `session_mode = "reuse_reset"`.
    let in_mpi_cfg = root.join("in_mpi_reuse_cfg.toml");
    fs::write(
        &in_mpi_cfg,
        make_toml(
            &format!("libmock_reuse.{ext}"),
            "clean.in",
            "session_mode = \"reuse_reset\"\n",
        )
        .replace("mpi_mode = \"serial\"", "mpi_mode = \"mpi\""),
    )
    .unwrap();
    let st_mpi_val = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["validate"])
        .arg(&in_mpi_cfg)
        .output()
        .unwrap();
    assert!(
        !st_mpi_val.status.success(),
        "reuse_reset with mpi_mode=mpi must fail validation"
    );
    let mpi_val_err = String::from_utf8_lossy(&st_mpi_val.stderr);
    assert!(
        mpi_val_err.contains("serial") && mpi_val_err.contains("fresh"),
        "expected serial-only reuse_reset validation error, got:\n{mpi_val_err}"
    );

    //    (b) `baandi ces` with `mpi_mode = "auto"` loading an MPI-enabled liblammps fails closed.
    let lib_mpi = root.join(format!("libmock_mpi_reuse_blocked.{ext}"));
    compile_mock_lammps(&lib_mpi, 20260930, 1);
    let in_mpi_auto = root.join("in_mpi_reuse_auto.toml");
    fs::write(
        &in_mpi_auto,
        make_toml(
            &format!("libmock_mpi_reuse_blocked.{ext}"),
            "clean.in",
            "session_mode = \"reuse_reset\"\n",
        )
        .replace("mpi_mode = \"serial\"", "mpi_mode = \"auto\""),
    )
    .unwrap();
    let st_mpi_auto = Command::new(env!("CARGO_BIN_EXE_baandi"))
        .args(["ces"])
        .arg(&in_mpi_auto)
        .arg("--output-dir")
        .arg(root.join("out_mpi_reuse_blocked"))
        .env("BAANDI_XC_SCREEN_NEGATIVE", "off")
        .output()
        .unwrap();
    assert!(
        !st_mpi_auto.status.success(),
        "reuse_reset with an MPI-enabled liblammps must fail closed at runtime"
    );
    let mpi_auto_err = String::from_utf8_lossy(&st_mpi_auto.stderr);
    assert!(
        mpi_auto_err.contains("serial") && mpi_auto_err.contains("mpi_mode=mpi"),
        "expected runtime serial-only reuse_reset error, got:\n{mpi_auto_err}"
    );

    let _ = fs::remove_dir_all(&root);
}
