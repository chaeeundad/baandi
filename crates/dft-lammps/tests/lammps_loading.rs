//! Integration tests for `dft-lammps`: 4-tier `library_path` resolution, relative-path semantics,
//! fail-closed no-silent-fallback reporting, SHA-256 managed-cache verification, and real `dlopen`
//! C-API callback execution against compiled mock `liblammps` shared libraries.

use dft_lammps::{
    LammpsError, LammpsMpiMode, LibrarySource, LoadedLammps, RequestedMpiMode, ResolveRequest,
    registry::{CacheManifest, embedded_registry, sha256_file},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!(
        "baandi-dft-lammps-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn shared_lib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

/// Compile a minimal mock `liblammps` C shared library into `out_path`.
fn compile_mock_lammps(out_path: &Path, version_code: i32, has_mpi: i32, complete_abi: bool) {
    let c_path = out_path.with_extension("c");
    let src = if complete_abi {
        format!(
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
    int has_err;
    char err_msg[128];
}} MockLmp;

int lammps_config_has_mpi_support(void) {{
    return {has_mpi};
}}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {{
    (void)argc; (void)argv; (void)comm;
    MockLmp *m = (MockLmp *)calloc(1, sizeof(MockLmp));
    m->nlocal = 2;
    m->x[0][0] = 1.0; m->x[0][1] = 2.0; m->x[0][2] = 3.0;
    m->x[1][0] = 2.5; m->x[1][1] = 2.5; m->x[1][2] = 3.5;
    m->x_ptrs[0] = m->x[0]; m->x_ptrs[1] = m->x[1];
    m->f_ptrs[0] = m->f[0]; m->f_ptrs[1] = m->f[1];
    m->q[0] = -0.834; m->q[1] = 0.834;
    m->types[0] = 1; m->types[1] = 2;
    m->base_pe = -12.5;
    return (void *)m;
}}

void lammps_close(void *handle) {{
    free(handle);
}}

int lammps_version(void *handle) {{
    (void)handle;
    return {version_code};
}}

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

void lammps_commands_string(void *handle, const char *str) {{
    (void)handle; (void)str;
}}

double lammps_get_thermo(void *handle, const char *name) {{
    MockLmp *m = (MockLmp *)handle;
    if (strcmp(name, "pe") == 0) {{
        return m->base_pe + m->ext_energy;
    }}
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

int lammps_has_error(void *handle) {{
    MockLmp *m = (MockLmp *)handle;
    return m->has_err;
}}

int lammps_get_last_error_message(void *handle, char *buf, int buf_size) {{
    MockLmp *m = (MockLmp *)handle;
    strncpy(buf, m->err_msg, (size_t)(buf_size - 1));
    buf[buf_size - 1] = '\0';
    return m->has_err;
}}
"#
        )
    } else {
        // Deliberately missing lammps_set_fix_external_callback to test incompatibility rejection.
        r#"
int lammps_config_has_mpi_support(void) { return 0; }
int lammps_version(void *h) { (void)h; return 20250722; }
"#
        .to_owned()
    };

    fs::write(&c_path, src).expect("write mock C source");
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

#[test]
fn four_tier_precedence_and_relative_path_resolution() {
    let root = temp_dir("precedence");
    let ext = shared_lib_ext();

    // Prepare 4 distinct mock libraries with distinct version codes so we prove WHICH one loaded.
    let input_dir = root.join("proj");
    let cfg_dir = root.join("configs");
    let home_dir = root.join("home");
    let cache_dir = root.join("cache");
    for d in [
        input_dir.join("libs"),
        cfg_dir.join("extlibs"),
        home_dir.join("homelibs"),
    ] {
        fs::create_dir_all(&d).unwrap();
    }

    let lib_input = input_dir.join("libs").join(format!("liblammps_in.{ext}"));
    let lib_ext = cfg_dir.join("extlibs").join(format!("liblammps_cfg.{ext}"));
    let lib_home = home_dir
        .join("homelibs")
        .join(format!("liblammps_home.{ext}"));
    compile_mock_lammps(&lib_input, 20250101, 0, true);
    compile_mock_lammps(&lib_ext, 20250202, 0, true);
    compile_mock_lammps(&lib_home, 20250303, 0, true);

    // Populate Tier 4 managed cache for osx-arm64 serial pin.
    let reg = embedded_registry().unwrap();
    let pin = reg
        .pins
        .iter()
        .find(|p| p.platform == "osx-arm64" && p.mpi_mode == LammpsMpiMode::Serial)
        .unwrap();
    let pin_dir = cache_dir.join(&pin.id);
    let lib_cache = pin_dir.join(&pin.library_relpath);
    fs::create_dir_all(lib_cache.parent().unwrap()).unwrap();
    compile_mock_lammps(&lib_cache, 20250404, 0, true);
    let manifest = CacheManifest {
        schema_version: 1,
        id: pin.id.clone(),
        version: pin.version.clone(),
        version_code: pin.version_code,
        platform: pin.platform.clone(),
        mpi_mode: pin.mpi_mode,
        license: pin.license.clone(),
        package_sha256: pin.sha256.clone(),
        library_relpath: pin.library_relpath.clone(),
        library_sha256: sha256_file(&lib_cache).unwrap(),
    };
    fs::write(
        pin_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Config files using RELATIVE paths (each resolved against its OWN directory!).
    let input_toml = input_dir.join("input.toml");
    let ext_conf = cfg_dir.join("site.conf");
    let user_conf = home_dir.join(".baandi.conf");
    fs::write(
        &ext_conf,
        format!("[md.lammps]\nlibrary_path = \"extlibs/liblammps_cfg.{ext}\"\n"),
    )
    .unwrap();
    fs::write(
        &user_conf,
        format!("[lammps]\nlibrary_path = \"homelibs/liblammps_home.{ext}\"\n"),
    )
    .unwrap();

    // Tier 1 wins over 2, 3, 4.
    let loaded1 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(&format!("libs/liblammps_in.{ext}")),
        external_config_file: Some(&ext_conf),
        user_config_file: Some(&user_conf),
        cache_dir: Some(&cache_dir),
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();
    assert_eq!(loaded1.info().version_code, 20250101);
    assert_eq!(loaded1.info().version, "2025-01-01");
    assert_eq!(loaded1.info().mpi_mode, LammpsMpiMode::Serial);
    assert!(matches!(
        loaded1.info().library_source,
        LibrarySource::InputFile { .. }
    ));

    // Tier 2 (--config) wins over 3, 4 when Tier 1 is absent.
    let loaded2 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: None,
        external_config_file: Some(&ext_conf),
        user_config_file: Some(&user_conf),
        cache_dir: Some(&cache_dir),
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();
    assert_eq!(loaded2.info().version_code, 20250202);
    assert!(matches!(
        loaded2.info().library_source,
        LibrarySource::ExternalConfig { .. }
    ));

    // Tier 3 (~/.baandi.conf) wins over 4 when Tiers 1 & 2 are absent.
    let loaded3 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: None,
        external_config_file: None,
        user_config_file: Some(&user_conf),
        cache_dir: Some(&cache_dir),
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();
    assert_eq!(loaded3.info().version_code, 20250303);
    assert!(matches!(
        loaded3.info().library_source,
        LibrarySource::UserConfig { .. }
    ));

    // Tier 4 (BAANDI managed cache) used when Tiers 1, 2, 3 are absent.
    let missing_home_conf = home_dir.join("absent.conf");
    let loaded4 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: None,
        external_config_file: None,
        user_config_file: Some(&missing_home_conf),
        cache_dir: Some(&cache_dir),
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();
    assert_eq!(loaded4.info().version_code, 20250404);
    assert!(matches!(
        loaded4.info().library_source,
        LibrarySource::ManagedCache { .. }
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn explicit_broken_or_incompatible_library_never_silently_falls_back() {
    let root = temp_dir("nofallback");
    let ext = shared_lib_ext();
    let good_lib = root.join(format!("good.{ext}"));
    let broken_abi_lib = root.join(format!("broken_abi.{ext}"));
    let mpi_lib = root.join(format!("mpi_only.{ext}"));
    compile_mock_lammps(&good_lib, 20250722, 0, true);
    compile_mock_lammps(&broken_abi_lib, 20250722, 0, false);
    compile_mock_lammps(&mpi_lib, 20250722, 1, true);

    let good_conf = root.join("good.conf");
    fs::write(
        &good_conf,
        format!("[lammps]\nlibrary_path = \"good.{ext}\"\n"),
    )
    .unwrap();

    // 1. Missing library declared in [md.lammps] MUST fail naming input file, never fall back to good.conf!
    let input_toml = root.join("job.toml");
    let err1 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some("does_not_exist.dylib"),
        external_config_file: Some(&good_conf),
        user_config_file: Some(&good_conf),
        cache_dir: None,
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Auto,
    })
    .err()
    .expect("must fail when explicit path is missing");
    let msg1 = err1.to_string();
    assert!(msg1.contains("[md.lammps].library_path"), "{msg1}");
    assert!(msg1.contains("does_not_exist.dylib"), "{msg1}");
    assert!(msg1.contains("does not exist"), "{msg1}");

    // 2. Incompatible library (missing symbols) in --config MUST fail naming --config, never fall back!
    let bad_conf = root.join("bad.conf");
    fs::write(
        &bad_conf,
        format!("[md.lammps]\nlibrary_path = \"broken_abi.{ext}\"\n"),
    )
    .unwrap();
    let err2 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: None,
        external_config_file: Some(&bad_conf),
        user_config_file: Some(&good_conf),
        cache_dir: None,
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Auto,
    })
    .err()
    .expect("must fail on missing symbols");
    let msg2 = err2.to_string();
    assert!(msg2.contains("--config"), "{msg2}");
    assert!(msg2.contains("missing symbol"), "{msg2}");

    // 3. MPI mismatch MUST fail naming declaring config, never fall back!
    let mpi_conf = root.join("mpi.conf");
    fs::write(
        &mpi_conf,
        format!("[lammps]\nlibrary_path = \"mpi_only.{ext}\"\n"),
    )
    .unwrap();
    let err3 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: None,
        external_config_file: Some(&mpi_conf),
        user_config_file: Some(&good_conf),
        cache_dir: None,
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Serial,
    })
    .err()
    .expect("must fail on MPI mode mismatch");
    let msg3 = err3.to_string();
    assert!(msg3.contains("--config"), "{msg3}");
    assert!(msg3.contains("mpi_mode"), "{msg3}");

    // 4. Nothing configured and empty cache MUST guide user to `baandi setup lammps` without downloading!
    let empty_cache = root.join("empty_cache");
    let absent_conf = root.join("nope.conf");
    let err4 = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: None,
        external_config_file: None,
        user_config_file: Some(&absent_conf),
        cache_dir: Some(&empty_cache),
        platform: Some("osx-arm64"),
        requested_mpi: RequestedMpiMode::Serial,
    })
    .err()
    .expect("must return NotConfigured");
    assert!(matches!(err4, LammpsError::NotConfigured { .. }));
    let msg4 = err4.to_string();
    assert!(msg4.contains("baandi setup lammps"), "{msg4}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn session_executes_fix_external_callback_and_reports_energy() {
    let root = temp_dir("callback");
    let ext = shared_lib_ext();
    let lib = root.join(format!("mock_cb.{ext}"));
    compile_mock_lammps(&lib, 20250722, 0, true);

    let input_toml = root.join("input.toml");
    let loaded = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(lib.to_str().unwrap()),
        external_config_file: None,
        user_config_file: None,
        cache_dir: None,
        platform: None,
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();

    let mut session = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    let mut steps_seen = Vec::new();
    session
        .run_with_external_callback("ces_ext", 4, |view| {
            steps_seen.push(view.timestep);
            assert_eq!(view.positions.len(), 2);
            assert_eq!(view.charges, &[-0.834, 0.834]);
            assert_eq!(view.types, &[1, 2]);
            for f in view.forces_out.iter_mut() {
                *f = [0.1, -0.2, 0.3];
            }
            -3.25
        })
        .unwrap();

    assert_eq!(steps_seen, vec![1, 2, 3, 4]);
    let pe = session.get_thermo("pe").unwrap();
    assert!((pe - (-12.5 - 3.25)).abs() < 1e-12, "pe={pe}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn session_taints_on_error_and_fails_closed() {
    let root = temp_dir("taint_fail_closed");
    let ext = shared_lib_ext();
    let lib = root.join(format!("mock_taint.{ext}"));
    let c_path = lib.with_extension("c");
    let src = r#"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);
typedef struct {
    int64_t step;
    int cb_cleared;
    int has_err;
    char err_msg[256];
    double x[1][3];
    double f[1][3];
    double *x_ptrs[1];
    double *f_ptrs[1];
    double q[1];
    int types[1];
    double ext_energy;
    FixExtCb cb;
    void *cb_ptr;
} MockTaintLmp;

int lammps_config_has_mpi_support(void) { return 0; }
int lammps_version(void *handle) { (void)handle; return 20260930; }
int lammps_has_error(void *handle) { return ((MockTaintLmp *)handle)->has_err; }
int lammps_get_last_error_message(void *handle, char *buf, int buf_size) {
    MockTaintLmp *m = (MockTaintLmp *)handle;
    snprintf(buf, (size_t)buf_size, "%s", m->err_msg);
    return m->has_err;
}

void *lammps_open_no_mpi(int argc, char **argv, void *comm) {
    (void)argc; (void)argv; (void)comm;
    MockTaintLmp *m = (MockTaintLmp *)calloc(1, sizeof(MockTaintLmp));
    m->x_ptrs[0] = m->x[0];
    m->f_ptrs[0] = m->f[0];
    m->q[0] = 0.5;
    m->types[0] = 1;
    return (void *)m;
}
void lammps_close(void *handle) { free(handle); }

const char *lammps_command(void *handle, const char *cmd) {
    MockTaintLmp *m = (MockTaintLmp *)handle;
    if (strcmp(cmd, "fail_now") == 0) {
        m->has_err = 1;
        snprintf(m->err_msg, sizeof(m->err_msg), "injected LAMMPS error");
    } else if (strncmp(cmd, "run ", 4) == 0) {
        int steps = atoi(cmd + 4);
        int32_t ids[1] = {1};
        for (int s = 0; s < steps; s++) {
            m->step += 1;
            if (m->cb) {
                m->cb(m->cb_ptr, m->step, 1, (void *)ids, m->x_ptrs, m->f_ptrs);
            }
        }
    }
    return NULL;
}

void lammps_commands_string(void *handle, const char *str) {
    MockTaintLmp *m = (MockTaintLmp *)handle;
    if (strstr(str, "reset_timestep 100") != NULL) {
        m->step = 100;
    }
}

double lammps_get_thermo(void *handle, const char *name) {
    MockTaintLmp *m = (MockTaintLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
    if (strcmp(name, "cb_cleared") == 0) return (double)m->cb_cleared;
    return 0.0;
}

void *lammps_extract_atom(void *handle, const char *name) {
    MockTaintLmp *m = (MockTaintLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}

void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {
    (void)id;
    MockTaintLmp *m = (MockTaintLmp *)handle;
    if (cb == NULL) m->cb_cleared += 1;
    m->cb = cb;
    m->cb_ptr = ptr;
}

void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {
    (void)id;
    ((MockTaintLmp *)handle)->ext_energy = eng;
}
"#;
    fs::write(&c_path, src).unwrap();
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(&lib)
        .arg(&c_path)
        .status()
        .unwrap();
    assert!(status.success());

    let input_toml = root.join("input.toml");
    let loaded = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(lib.to_str().unwrap()),
        external_config_file: None,
        user_config_file: None,
        cache_dir: None,
        platform: None,
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();

    let script = "units real\nreset_timestep 100\nfix ces_ext all external pf/callback 1 1\n";
    let mut session = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    session.commands_string(script).unwrap();
    assert_eq!(session.get_thermo("step").unwrap(), 100.0);

    // RAII CallbackGuard must always unregister the external callback on return.
    session
        .run_with_external_callback("ces_ext", 2, |_v| -1.0)
        .unwrap();
    assert_eq!(session.get_thermo("cb_cleared").unwrap(), 1.0);

    // Any LAMMPS error taints the session and blocks subsequent calls fail-closed.
    assert!(!session.is_tainted());
    let err = session.command("fail_now").unwrap_err();
    assert!(matches!(err, LammpsError::Runtime(_)));
    assert!(session.is_tainted());
    assert!(matches!(
        session.get_thermo("step"),
        Err(LammpsError::SessionTainted { .. })
    ));
    assert!(matches!(
        session.command("run 0"),
        Err(LammpsError::SessionTainted { .. })
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn mpi_library_without_open_mpi_symbols_fails_closed() {
    let root = temp_dir("non_ompi_fail_closed");
    let ext = shared_lib_ext();
    let lib = root.join(format!("mock_non_ompi.{ext}"));
    // Compiled with `has_mpi = 1` but without Open MPI symbols (`ompi_mpi_comm_world`).
    compile_mock_lammps(&lib, 20260930, 1, true);

    let input_toml = root.join("input.toml");
    let loaded = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(lib.to_str().unwrap()),
        external_config_file: None,
        user_config_file: None,
        cache_dir: None,
        platform: None,
        requested_mpi: RequestedMpiMode::Mpi,
    })
    .unwrap();
    assert_eq!(loaded.info().mpi_mode, LammpsMpiMode::Mpi);

    let err = loaded
        .mpi_context()
        .err()
        .expect("non-Open-MPI library must fail closed on mpi_context()");
    let msg = err.to_string();
    assert!(
        msg.contains("ompi_mpi_comm_world") && msg.contains("Open MPI"),
        "expected actionable Open MPI-only diagnostic, got: {msg}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn callback_input_error_still_invokes_callback_and_taints_session() {
    let root = temp_dir("cb_input_err");
    let ext = shared_lib_ext();
    let lib = root.join(format!("mock_cb_null.{ext}"));
    let c_path = lib.with_extension("c");
    let src = r#"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);
typedef struct {
    FixExtCb cb;
    void *cb_ptr;
} MockNullLmp;

int lammps_config_has_mpi_support(void) { return 0; }
int lammps_version(void *h) { (void)h; return 20260930; }
void *lammps_open_no_mpi(int argc, char **argv, void *comm) {
    (void)argc; (void)argv; (void)comm;
    return calloc(1, sizeof(MockNullLmp));
}
void lammps_close(void *h) { free(h); }
const char *lammps_command(void *h, const char *cmd) {
    MockNullLmp *m = (MockNullLmp *)h;
    if (strncmp(cmd, "run ", 4) == 0 && m->cb) {
        int32_t ids[1] = {1};
        /* Deliberately pass NULL x pointer to trigger FFI input validation error. */
        m->cb(m->cb_ptr, 1, 1, (void *)ids, NULL, NULL);
    }
    return NULL;
}
void lammps_commands_string(void *h, const char *s) { (void)h; (void)s; }
double lammps_get_thermo(void *h, const char *n) { (void)h; (void)n; return 0.0; }
void *lammps_extract_atom(void *h, const char *n) { (void)h; (void)n; return NULL; }
void lammps_set_fix_external_callback(void *h, const char *id, FixExtCb cb, void *p) {
    (void)id;
    MockNullLmp *m = (MockNullLmp *)h;
    m->cb = cb;
    m->cb_ptr = p;
}
void lammps_fix_external_set_energy_global(void *h, const char *id, double e) {
    (void)h; (void)id; (void)e;
}
int lammps_has_error(void *h) { (void)h; return 0; }
int lammps_get_last_error_message(void *h, char *b, int n) { (void)h; if (n > 0) b[0] = '\0'; return 0; }
"#;
    fs::write(&c_path, src).unwrap();
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(&lib)
        .arg(&c_path)
        .status()
        .unwrap();
    assert!(status.success());

    let input_toml = root.join("input.toml");
    let loaded = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(lib.to_str().unwrap()),
        external_config_file: None,
        user_config_file: None,
        cache_dir: None,
        platform: None,
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();

    let mut session = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    let mut saw_input_error = None;
    let err = session
        .run_with_external_callback("ces_ext", 1, |view| {
            saw_input_error = view.input_error.map(str::to_owned);
            0.0
        })
        .unwrap_err();
    assert!(
        saw_input_error
            .as_deref()
            .is_some_and(|s| s.contains("NULL x or fexternal")),
        "trampoline must still invoke callback with input_error so MPI ranks stay in lockstep, got: {saw_input_error:?}"
    );
    assert!(
        err.to_string().contains("NULL x or fexternal"),
        "expected NULL pointer runtime error, got: {err}"
    );
    assert!(session.is_tainted());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn session_reset_restores_initial_state_and_runtime_variable_audit_fails_closed() {
    let root = temp_dir("reset_and_live_var_audit");
    let ext = shared_lib_ext();
    let lib = root.join(format!("mock_reset_audit.{ext}"));
    let c_path = lib.with_extension("c");
    let src = r#"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);
typedef struct {
    int64_t step;
    int clear_calls;
    int script_calls;
    int has_live_var;
    int has_err;
    char err_msg[256];
    double x[1][3];
    double f[1][3];
    double *x_ptrs[1];
    double *f_ptrs[1];
    double q[1];
    int types[1];
    double ext_energy;
    FixExtCb cb;
    void *cb_ptr;
} MockAuditLmp;

int lammps_config_has_mpi_support(void) { return 0; }
int lammps_version(void *handle) { (void)handle; return 20260930; }
int lammps_has_error(void *handle) { return ((MockAuditLmp *)handle)->has_err; }
int lammps_get_last_error_message(void *handle, char *buf, int buf_size) {
    MockAuditLmp *m = (MockAuditLmp *)handle;
    snprintf(buf, (size_t)buf_size, "%s", m->err_msg);
    return m->has_err;
}
void *lammps_open_no_mpi(int argc, char **argv, void *comm) {
    (void)argc; (void)argv; (void)comm;
    MockAuditLmp *m = (MockAuditLmp *)calloc(1, sizeof(MockAuditLmp));
    m->x_ptrs[0] = m->x[0];
    m->f_ptrs[0] = m->f[0];
    m->q[0] = 0.5;
    m->types[0] = 1;
    return (void *)m;
}
void lammps_close(void *handle) { free(handle); }

const char *lammps_command(void *handle, const char *cmd) {
    MockAuditLmp *m = (MockAuditLmp *)handle;
    if (strcmp(cmd, "clear") == 0) {
        m->clear_calls += 1;
        m->step = 0;
        m->x[0][0] = 0.0;
        m->cb = NULL;
        m->cb_ptr = NULL;
    } else if (strcmp(cmd, "inject_secret_var") == 0) {
        m->has_live_var = 1;
    } else if (strncmp(cmd, "info variables out overwrite ", 29) == 0) {
        const char *path = cmd + 29;
        FILE *fp = fopen(path, "w");
        if (fp) {
            fprintf(fp, "Variable information:\n");
            if (m->has_live_var) {
                fprintf(fp, "Variable[  0]: hidden_seed, style = index, def = 1001 2002\n");
            }
            fclose(fp);
        }
    } else if (strncmp(cmd, "run ", 4) == 0) {
        int steps = atoi(cmd + 4);
        int32_t ids[1] = {1};
        for (int s = 0; s < steps; s++) {
            m->step += 1;
            m->x[0][0] += 0.25;
            if (m->cb) {
                m->cb(m->cb_ptr, m->step, 1, (void *)ids, m->x_ptrs, m->f_ptrs);
            }
        }
    }
    return NULL;
}

void lammps_commands_string(void *handle, const char *str) {
    MockAuditLmp *m = (MockAuditLmp *)handle;
    m->script_calls += 1;
    if (strstr(str, "reset_timestep 100") != NULL) {
        m->step = 100;
        m->x[0][0] = 1.5;
    }
}

double lammps_get_thermo(void *handle, const char *name) {
    MockAuditLmp *m = (MockAuditLmp *)handle;
    if (strcmp(name, "step") == 0) return (double)m->step;
    if (strcmp(name, "clear_calls") == 0) return (double)m->clear_calls;
    if (strcmp(name, "script_calls") == 0) return (double)m->script_calls;
    return 0.0;
}
void *lammps_extract_atom(void *handle, const char *name) {
    MockAuditLmp *m = (MockAuditLmp *)handle;
    if (strcmp(name, "q") == 0) return (void *)m->q;
    if (strcmp(name, "type") == 0) return (void *)m->types;
    return NULL;
}
void lammps_set_fix_external_callback(void *handle, const char *id, FixExtCb cb, void *ptr) {
    (void)id;
    MockAuditLmp *m = (MockAuditLmp *)handle;
    m->cb = cb;
    m->cb_ptr = ptr;
}
void lammps_fix_external_set_energy_global(void *handle, const char *id, double eng) {
    (void)id;
    ((MockAuditLmp *)handle)->ext_energy = eng;
}
"#;
    fs::write(&c_path, src).unwrap();
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(&lib)
        .arg(&c_path)
        .status()
        .unwrap();
    assert!(status.success());

    let input_toml = root.join("input.toml");
    let loaded = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(lib.to_str().unwrap()),
        external_config_file: None,
        user_config_file: None,
        cache_dir: None,
        platform: None,
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();

    let clean_script = "units real\nreset_timestep 100\nfix ces_ext all external pf/callback 1 1\n";
    let mut session = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    session.commands_string(clean_script).unwrap();
    session.assert_no_live_variables().unwrap();

    let mut run1_x = Vec::new();
    session
        .run_with_external_callback("ces_ext", 3, |v| {
            run1_x.push((v.timestep, v.positions[0][0]));
            -1.0
        })
        .unwrap();
    assert_eq!(session.get_thermo("step").unwrap(), 103.0);

    // Deterministic reset restores exact initial timestep & coordinates.
    session
        .reset_to_initial_state("ces_ext", clean_script)
        .unwrap();
    assert_eq!(session.reset_count(), 1);
    assert_eq!(session.get_thermo("step").unwrap(), 100.0);
    assert_eq!(session.get_thermo("clear_calls").unwrap(), 1.0);
    assert_eq!(session.get_thermo("script_calls").unwrap(), 2.0);

    let mut run2_x = Vec::new();
    session
        .run_with_external_callback("ces_ext", 3, |v| {
            run2_x.push((v.timestep, v.positions[0][0]));
            -1.0
        })
        .unwrap();
    assert_eq!(run1_x, run2_x);

    // Defense-in-depth runtime audit: if ANY live LAMMPS variable exists, reset MUST taint & fail closed!
    session.command("inject_secret_var").unwrap();
    let err = session
        .reset_to_initial_state("ces_ext", clean_script)
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("hidden_seed") && msg.contains("fresh"),
        "expected live variable audit naming hidden_seed and fresh, got: {msg}"
    );
    assert!(session.is_tainted());
    assert!(matches!(
        session.get_thermo("step"),
        Err(LammpsError::SessionTainted { .. })
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn runtime_variable_audit_fails_closed_when_probe_missing_or_malformed() {
    let root = temp_dir("audit_probe_fail_closed");
    let ext = shared_lib_ext();
    let lib = root.join(format!("mock_probe_bad.{ext}"));
    let c_path = lib.with_extension("c");
    let src = r#"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>

typedef void (*FixExtCb)(void *, int64_t, int, void *, double **, double **);
typedef struct {
    int mode; /* 0 = no probe file, 1 = missing header, 2 = valid header + truncated Variable[ line */
} MockProbeLmp;

int lammps_config_has_mpi_support(void) { return 0; }
int lammps_version(void *h) { (void)h; return 20260930; }
int lammps_has_error(void *h) { (void)h; return 0; }
int lammps_get_last_error_message(void *h, char *b, int n) { (void)h; if (n > 0) b[0] = '\0'; return 0; }
void *lammps_open_no_mpi(int argc, char **argv, void *comm) {
    (void)argc; (void)argv; (void)comm;
    return calloc(1, sizeof(MockProbeLmp));
}
void lammps_close(void *h) { free(h); }
const char *lammps_command(void *h, const char *cmd) {
    MockProbeLmp *m = (MockProbeLmp *)h;
    if (strcmp(cmd, "mode_malformed") == 0) {
        m->mode = 1;
    } else if (strcmp(cmd, "mode_truncated_var") == 0) {
        m->mode = 2;
    } else if (strncmp(cmd, "info variables out overwrite ", 29) == 0 && m->mode > 0) {
        const char *path = cmd + 29;
        FILE *fp = fopen(path, "w");
        if (fp) {
            if (m->mode == 1) {
                fprintf(fp, "unexpected output without section header\n");
            } else if (m->mode == 2) {
                fprintf(fp, "Variable information:\nVariable[  0]: \n");
            }
            fclose(fp);
        }
    }
    return NULL;
}
void lammps_commands_string(void *h, const char *s) { (void)h; (void)s; }
double lammps_get_thermo(void *h, const char *n) { (void)h; (void)n; return 0.0; }
void *lammps_extract_atom(void *h, const char *n) { (void)h; (void)n; return NULL; }
void lammps_set_fix_external_callback(void *h, const char *id, FixExtCb cb, void *p) {
    (void)h; (void)id; (void)cb; (void)p;
}
void lammps_fix_external_set_energy_global(void *h, const char *id, double e) {
    (void)h; (void)id; (void)e;
}
"#;
    fs::write(&c_path, src).unwrap();
    let flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new("cc")
        .args([flag, "-fPIC", "-O2", "-o"])
        .arg(&lib)
        .arg(&c_path)
        .status()
        .unwrap();
    assert!(status.success());

    let input_toml = root.join("input.toml");
    let loaded = LoadedLammps::resolve_and_open(&ResolveRequest {
        input_file: Some(&input_toml),
        input_library_path: Some(lib.to_str().unwrap()),
        external_config_file: None,
        user_config_file: None,
        cache_dir: None,
        platform: None,
        requested_mpi: RequestedMpiMode::Serial,
    })
    .unwrap();

    // Case 1: missing/unreadable probe file MUST taint and fail closed (never silently pass).
    let mut s_missing = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    let err_missing = s_missing.assert_no_live_variables().unwrap_err();
    let msg_missing = err_missing.to_string();
    assert!(
        msg_missing.contains("unable to read") && msg_missing.contains("fresh"),
        "expected fail-closed unreadable probe error, got: {msg_missing}"
    );
    assert!(s_missing.is_tainted());
    assert!(matches!(
        s_missing.command("run 0"),
        Err(LammpsError::SessionTainted { .. })
    ));

    // Case 2: malformed probe output lacking `Variable information:` header MUST taint and fail closed.
    let mut s_malformed = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    s_malformed.command("mode_malformed").unwrap();
    let clean_script = "units real\nfix ces_ext all external pf/callback 1 1\n";
    let err_malformed = s_malformed
        .reset_to_initial_state("ces_ext", clean_script)
        .unwrap_err();
    let msg_malformed = err_malformed.to_string();
    assert!(
        msg_malformed.contains("Variable information:") && msg_malformed.contains("fresh"),
        "expected fail-closed missing-header probe error, got: {msg_malformed}"
    );
    assert!(s_malformed.is_tainted());

    // Case 3: valid `Variable information:` header followed by a broken/truncated `Variable[` line
    // MUST NOT be treated as an empty variable table — must taint and refuse reuse fail-closed!
    let mut s_truncated = loaded
        .open_session(&["-log", "none", "-screen", "none"])
        .unwrap();
    s_truncated.command("mode_truncated_var").unwrap();
    let err_truncated = s_truncated
        .reset_to_initial_state("ces_ext", clean_script)
        .unwrap_err();
    let msg_truncated = err_truncated.to_string();
    assert!(
        msg_truncated.contains("Variable[") && msg_truncated.contains("fresh"),
        "expected fail-closed truncated Variable[ line error, got: {msg_truncated}"
    );
    assert!(s_truncated.is_tainted());

    let _ = fs::remove_dir_all(&root);
}
