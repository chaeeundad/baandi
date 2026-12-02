//! Thin runtime FFI adapter for the upstream LAMMPS C library API (`library.h`), opened via
//! `libloading` at run time (ADR 0068).
//!
//! The declarations below use the documented upstream C API: <https://docs.lammps.org/Library.html>.
//! Upstream LAMMPS is `GPL-2.0-only`; BAANDI does not link it at compile time or redistribute it.
//!
//! # Safety invariants
//! - Every loaded `libloading::Library` is intentionally leaked (`'static`) and cached by
//!   canonical path so resolved C function pointers remain valid for the process lifetime.
//! - Calls into `liblammps` are serialized by `CALL_LOCK` when opening/probing, and each
//!   [`LammpsSession`] exclusively owns its opaque `handle` and closes it in [`Drop`].
//! - External force callbacks (`fix external pf/callback`) only borrow stack-pinned callback state
//!   for the exact duration of `lammps_command("run ...")`, and clear the callback before returning.
#![allow(unsafe_code)]

use crate::{
    LammpsError, LammpsMpiMode, LoadedLammpsInfo, RequestedMpiMode,
    mpi::{MpiContext, MpiRuntime},
    resolve::ResolvedLibraryCandidate,
    script_audit::{parse_info_variables_output, validate_script_safe_for_clear_reuse},
};
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    fs,
    path::{Path, PathBuf},
    ptr,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

static INFO_PROBE_COUNTER: AtomicU64 = AtomicU64::new(0);

type Handle = *mut c_void;
type OpenNoMpi = unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_void) -> Handle;
type Close = unsafe extern "C" fn(Handle);
type Version = unsafe extern "C" fn(Handle) -> c_int;
type ConfigHasMpiSupport = unsafe extern "C" fn() -> c_int;
type Command = unsafe extern "C" fn(Handle, *const c_char) -> *const c_char;
type CommandsString = unsafe extern "C" fn(Handle, *const c_char);
type GetThermo = unsafe extern "C" fn(Handle, *const c_char) -> f64;
type ExtractAtom = unsafe extern "C" fn(Handle, *const c_char) -> *mut c_void;
type ExtractSetting = unsafe extern "C" fn(Handle, *const c_char) -> c_int;
type GetNatoms = unsafe extern "C" fn(Handle) -> f64;
type HasError = unsafe extern "C" fn(Handle) -> c_int;
type GetLastErrorMessage = unsafe extern "C" fn(Handle, *mut c_char, c_int) -> c_int;
type MpiLifecycleFn = unsafe extern "C" fn();

/// Standard LAMMPS `FixExternalFnPtr` (`bigint = int64_t`, `tagint = int32_t` or `int64_t`,
/// passed opaquely as `*mut c_void` and decoded only after querying `tagint` width).
type FixExternalFnPtr =
    unsafe extern "C" fn(*mut c_void, i64, c_int, *mut c_void, *mut *mut f64, *mut *mut f64);
type SetFixExternalCallback =
    unsafe extern "C" fn(Handle, *const c_char, Option<FixExternalFnPtr>, *mut c_void);
type FixExternalSetEnergyGlobal = unsafe extern "C" fn(Handle, *const c_char, f64);

pub(crate) struct RawApi {
    open_no_mpi: OpenNoMpi,
    close: Close,
    version: Version,
    config_has_mpi_support: ConfigHasMpiSupport,
    command: Command,
    commands_string: CommandsString,
    get_thermo: GetThermo,
    extract_atom: ExtractAtom,
    set_fix_external_callback: SetFixExternalCallback,
    fix_external_set_energy_global: FixExternalSetEnergyGlobal,
    extract_setting: Option<ExtractSetting>,
    get_natoms: Option<GetNatoms>,
    has_error: Option<HasError>,
    get_last_error_message: Option<GetLastErrorMessage>,
    mpi_finalize: Option<MpiLifecycleFn>,
    mpi_runtime: Option<&'static MpiRuntime>,
    mpi_runtime_err: Option<String>,
}

struct CachedLibrary {
    canonical_path: PathBuf,
    api: &'static RawApi,
    version_code: i32,
    mpi_mode: LammpsMpiMode,
}

static LIBRARIES: OnceLock<Mutex<Vec<CachedLibrary>>> = OnceLock::new();
static PROBE_LOCK: Mutex<()> = Mutex::new(());

fn load_required_symbol<T: Copy>(
    lib: &'static libloading::Library,
    name: &'static [u8],
    display_name: &str,
) -> Result<T, String> {
    // SAFETY: `T` matches the documented LAMMPS `library.h` signature for `name`, and `lib`
    // has `'static` lifetime (leaked on load) so the copied function pointer never dangles.
    unsafe {
        lib.get::<T>(name)
            .map(|s| *s)
            .map_err(|e| format!("incompatible library: missing symbol '{display_name}' ({e})"))
    }
}

fn load_optional_symbol<T: Copy>(
    lib: &'static libloading::Library,
    name: &'static [u8],
) -> Option<T> {
    // SAFETY: `T` matches the documented LAMMPS `library.h` signature for `name`, and `lib`
    // has `'static` lifetime.
    unsafe { lib.get::<T>(name).ok().map(|s| *s) }
}

/// Format LAMMPS integer version code `YYYYMMDD` as `"YYYY-MM-DD"`.
pub(crate) fn format_version_code(code: i32) -> String {
    if code >= 10_000_000 {
        let year = code / 10_000;
        let month = (code / 100) % 100;
        let day = code % 100;
        format!("{year:04}-{month:02}-{day:02}")
    } else {
        code.to_string()
    }
}

fn probe_version(api: &RawApi) -> Result<i32, String> {
    let _guard = PROBE_LOCK
        .lock()
        .map_err(|_| "LAMMPS probe lock poisoned".to_owned())?;
    let args = [
        CString::new("baandi").expect("static"),
        CString::new("-log").expect("static"),
        CString::new("none").expect("static"),
        CString::new("-screen").expect("static"),
        CString::new("none").expect("static"),
    ];
    let mut ptrs: Vec<*mut c_char> = args.iter().map(|s| s.as_ptr().cast_mut()).collect();
    // SAFETY: `ptrs` holds `ptrs.len()` valid NUL-terminated C strings for the duration of the
    // `lammps_open_no_mpi` call; third argument NULL selects default serial/no-MPI init.
    let handle =
        unsafe { (api.open_no_mpi)(ptrs.len() as c_int, ptrs.as_mut_ptr(), ptr::null_mut()) };
    if handle.is_null() {
        return Err("lammps_open_no_mpi returned NULL during compatibility probe".into());
    }
    // SAFETY: `handle` is non-null and was just returned by `lammps_open_no_mpi`.
    let version = unsafe { (api.version)(handle) };
    // SAFETY: `handle` is live and closed exactly once here.
    unsafe { (api.close)(handle) };
    if version <= 0 {
        return Err(format!(
            "lammps_version returned invalid version code {version}"
        ));
    }
    Ok(version)
}

fn validate_mpi_compatibility(
    candidate: &ResolvedLibraryCandidate,
    actual: LammpsMpiMode,
    requested: RequestedMpiMode,
) -> Result<(), LammpsError> {
    let mismatch = match requested {
        RequestedMpiMode::Auto => None,
        RequestedMpiMode::Serial if actual != LammpsMpiMode::Serial => Some(format!(
            "requested mpi_mode='serial', but loaded library reports mpi_mode='{actual}'"
        )),
        RequestedMpiMode::Mpi if actual != LammpsMpiMode::Mpi => Some(format!(
            "requested mpi_mode='mpi', but loaded library reports mpi_mode='{actual}' (built without MPI support)"
        )),
        _ => None,
    };
    if let Some(reason) = mismatch {
        return Err(LammpsError::Incompatible {
            source_desc: candidate.source.to_string(),
            path: candidate.path.clone(),
            reason,
        });
    }
    Ok(())
}

/// Open, symbol-validate, version-probe, and MPI-check a resolved `liblammps` candidate.
/// Never falls back to any other path on failure.
pub(crate) fn open_candidate(
    candidate: &ResolvedLibraryCandidate,
    requested_mpi: RequestedMpiMode,
) -> Result<(&'static RawApi, LoadedLammpsInfo), LammpsError> {
    if !candidate.path.exists() {
        return Err(LammpsError::LoadFailed {
            source_desc: candidate.source.to_string(),
            path: candidate.path.clone(),
            reason: "library file does not exist".into(),
        });
    }
    let canonical = fs::canonicalize(&candidate.path).unwrap_or_else(|_| candidate.path.clone());

    let registry = LIBRARIES.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = registry.lock().map_err(|_| LammpsError::LoadFailed {
        source_desc: candidate.source.to_string(),
        path: canonical.clone(),
        reason: "internal library registry lock poisoned".into(),
    })?;

    if let Some(entry) = guard.iter().find(|e| e.canonical_path == canonical) {
        validate_mpi_compatibility(candidate, entry.mpi_mode, requested_mpi)?;
        return Ok((
            entry.api,
            LoadedLammpsInfo {
                library_path: entry.canonical_path.clone(),
                library_source: candidate.source.clone(),
                version_code: entry.version_code,
                version: format_version_code(entry.version_code),
                mpi_mode: entry.mpi_mode,
            },
        ));
    }

    // SAFETY: `canonical` points to a user-configured or SHA-256-verified shared library;
    // loading runs the library's dynamic initializers. The handle is leaked so C++ runtime state
    // and function pointers remain live for the process lifetime.
    let lib =
        unsafe { libloading::Library::new(&canonical) }.map_err(|e| LammpsError::LoadFailed {
            source_desc: candidate.source.to_string(),
            path: canonical.clone(),
            reason: format!("dlopen failed: {e}"),
        })?;
    let lib: &'static libloading::Library = Box::leak(Box::new(lib));

    let resolve_all = || -> Result<RawApi, String> {
        Ok(RawApi {
            open_no_mpi: load_required_symbol(lib, b"lammps_open_no_mpi\0", "lammps_open_no_mpi")?,
            close: load_required_symbol(lib, b"lammps_close\0", "lammps_close")?,
            version: load_required_symbol(lib, b"lammps_version\0", "lammps_version")?,
            config_has_mpi_support: load_required_symbol(
                lib,
                b"lammps_config_has_mpi_support\0",
                "lammps_config_has_mpi_support",
            )?,
            command: load_required_symbol(lib, b"lammps_command\0", "lammps_command")?,
            commands_string: load_required_symbol(
                lib,
                b"lammps_commands_string\0",
                "lammps_commands_string",
            )?,
            get_thermo: load_required_symbol(lib, b"lammps_get_thermo\0", "lammps_get_thermo")?,
            extract_atom: load_required_symbol(
                lib,
                b"lammps_extract_atom\0",
                "lammps_extract_atom",
            )?,
            set_fix_external_callback: load_required_symbol(
                lib,
                b"lammps_set_fix_external_callback\0",
                "lammps_set_fix_external_callback",
            )?,
            fix_external_set_energy_global: load_required_symbol(
                lib,
                b"lammps_fix_external_set_energy_global\0",
                "lammps_fix_external_set_energy_global",
            )?,
            extract_setting: load_optional_symbol(lib, b"lammps_extract_setting\0"),
            get_natoms: load_optional_symbol(lib, b"lammps_get_natoms\0"),
            has_error: load_optional_symbol(lib, b"lammps_has_error\0"),
            get_last_error_message: load_optional_symbol(lib, b"lammps_get_last_error_message\0"),
            mpi_finalize: load_optional_symbol(lib, b"lammps_mpi_finalize\0"),
            mpi_runtime: None,
            mpi_runtime_err: None,
        })
    };

    let mut api = resolve_all().map_err(|reason| LammpsError::Incompatible {
        source_desc: candidate.source.to_string(),
        path: canonical.clone(),
        reason,
    })?;

    // SAFETY: `lammps_config_has_mpi_support` takes no arguments and returns 0 (serial/stubs)
    // or non-zero (real MPI).
    let has_mpi = unsafe { (api.config_has_mpi_support)() } != 0;
    let mpi_mode = if has_mpi {
        match MpiRuntime::from_library(lib) {
            Ok(rt) => api.mpi_runtime = Some(Box::leak(Box::new(rt))),
            Err(err) => api.mpi_runtime_err = Some(err),
        }
        LammpsMpiMode::Mpi
    } else {
        LammpsMpiMode::Serial
    };
    let api: &'static RawApi = Box::leak(Box::new(api));
    let version_code = probe_version(api).map_err(|reason| LammpsError::Incompatible {
        source_desc: candidate.source.to_string(),
        path: canonical.clone(),
        reason,
    })?;

    guard.push(CachedLibrary {
        canonical_path: canonical.clone(),
        api,
        version_code,
        mpi_mode,
    });

    validate_mpi_compatibility(candidate, mpi_mode, requested_mpi)?;
    Ok((
        api,
        LoadedLammpsInfo {
            library_path: canonical,
            library_source: candidate.source.clone(),
            version_code,
            version: format_version_code(version_code),
            mpi_mode,
        },
    ))
}

/// Snapshot passed to the pure-Rust external force & grid-accumulation callback at each MD step.
pub struct StepCallbackView<'a> {
    pub timestep: i64,
    pub ids: &'a [i64],
    pub positions: &'a [[f64; 3]],
    pub charges: &'a [f64],
    pub types: &'a [i32],
    pub forces_out: &'a mut [[f64; 3]],
    /// Non-`None` when LAMMPS passed invalid FFI callback inputs (`nlocal < 0`, NULL `x`/`fexternal`,
    /// or NULL row pointers). The callback is still invoked so multi-rank MPI callers can participate
    /// in collective error checks instead of deadlocking peer ranks.
    pub input_error: Option<&'a str>,
    /// Optional out-parameter allowing the callback to report a collective or domain error back to
    /// `LammpsSession`, ensuring all MPI ranks fail together when `run` returns.
    pub callback_error: &'a mut Option<String>,
}

/// Live LAMMPS instance backed by a runtime-loaded `liblammps` shared library.
///
/// # Failure Semantics
/// - External force callbacks are unregistered unconditionally via an RAII guard on return,
///   error, or unwind.
/// - Any LAMMPS runtime, script, callback, or probe error marks the session **tainted**; all
///   subsequent operations fail closed with [`LammpsError::SessionTainted`] until the session is
///   dropped (`lammps_close`).
pub struct LammpsSession {
    api: &'static RawApi,
    handle: Handle,
    info: LoadedLammpsInfo,
    tainted_reason: Option<String>,
    resets: usize,
}

impl LammpsSession {
    /// Open a fresh LAMMPS session with the given command-line arguments (excluding argv[0]).
    pub(crate) fn new(
        api: &'static RawApi,
        info: LoadedLammpsInfo,
        extra_args: &[&str],
    ) -> Result<Self, LammpsError> {
        let mut cargs = Vec::with_capacity(extra_args.len() + 1);
        cargs.push(CString::new("baandi").expect("static"));
        for a in extra_args {
            cargs.push(
                CString::new(*a)
                    .map_err(|_| LammpsError::Runtime(format!("LAMMPS arg contains NUL: {a}")))?,
            );
        }
        let mut ptrs: Vec<*mut c_char> = cargs.iter().map(|s| s.as_ptr().cast_mut()).collect();
        // SAFETY: `ptrs` holds `ptrs.len()` live NUL-terminated C strings for the call duration.
        let handle =
            unsafe { (api.open_no_mpi)(ptrs.len() as c_int, ptrs.as_mut_ptr(), ptr::null_mut()) };
        if handle.is_null() {
            return Err(LammpsError::Runtime(format!(
                "lammps_open_no_mpi returned NULL for '{}'",
                info.library_path.display()
            )));
        }
        Ok(Self {
            api,
            handle,
            info,
            tainted_reason: None,
            resets: 0,
        })
    }

    pub fn info(&self) -> &LoadedLammpsInfo {
        &self.info
    }

    /// Number of deterministic `clear` + script-replay resets performed on this session.
    pub fn reset_count(&self) -> usize {
        self.resets
    }

    /// Returns `true` if a prior LAMMPS error tainted this session (reuse is rejected fail-closed).
    pub fn is_tainted(&self) -> bool {
        self.tainted_reason.is_some()
    }

    fn ensure_healthy(&self) -> Result<(), LammpsError> {
        if let Some(reason) = &self.tainted_reason {
            return Err(LammpsError::SessionTainted {
                reason: reason.clone(),
            });
        }
        Ok(())
    }

    fn taint_on_err<T>(&mut self, res: Result<T, LammpsError>) -> Result<T, LammpsError> {
        if let Err(err) = &res
            && self.tainted_reason.is_none()
        {
            self.tainted_reason = Some(err.to_string());
        }
        res
    }

    fn check_last_error(&self, context: &str) -> Result<(), LammpsError> {
        if let Some(has_err) = self.api.has_error {
            // SAFETY: `self.handle` is live for the lifetime of `LammpsSession`.
            if unsafe { has_err(self.handle) } != 0 {
                let msg = if let Some(get_msg) = self.api.get_last_error_message {
                    let mut buf = vec![0_u8; 1024];
                    // SAFETY: `self.handle` is live and `buf` is writable for `buf.len()` bytes.
                    unsafe {
                        get_msg(
                            self.handle,
                            buf.as_mut_ptr().cast::<c_char>(),
                            buf.len() as c_int,
                        );
                    }
                    let cstr = CStr::from_bytes_until_nul(&buf).ok();
                    cstr.map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "unknown LAMMPS error".into())
                } else {
                    "LAMMPS reported an error".into()
                };
                return Err(LammpsError::Runtime(format!("{context}: {msg}")));
            }
        }
        Ok(())
    }

    /// Execute a single LAMMPS command line.
    pub fn command(&mut self, cmd: &str) -> Result<(), LammpsError> {
        self.ensure_healthy()?;
        let c = CString::new(cmd)
            .map_err(|_| LammpsError::Runtime("LAMMPS command contains NUL byte".into()))?;
        // SAFETY: `self.handle` is live and `c` is a valid NUL-terminated C string.
        unsafe {
            (self.api.command)(self.handle, c.as_ptr());
        }
        let res = self.check_last_error(cmd);
        self.taint_on_err(res)
    }

    /// Execute a multi-line LAMMPS script string.
    pub fn commands_string(&mut self, script: &str) -> Result<(), LammpsError> {
        self.ensure_healthy()?;
        let c = CString::new(script)
            .map_err(|_| LammpsError::Runtime("LAMMPS script contains NUL byte".into()))?;
        // SAFETY: `self.handle` is live and `c` is a valid NUL-terminated C string.
        unsafe {
            (self.api.commands_string)(self.handle, c.as_ptr());
        }
        let res = self.check_last_error("commands_string");
        self.taint_on_err(res)
    }

    /// Execute a LAMMPS input file on disk via `commands_string` after reading in Rust
    /// (ensuring clean UTF-8/I/O error reporting).
    pub fn run_input_file(&mut self, path: &Path) -> Result<(), LammpsError> {
        self.ensure_healthy()?;
        let text = fs::read_to_string(path).map_err(|e| {
            LammpsError::Runtime(format!(
                "cannot read LAMMPS input script '{}': {e}",
                path.display()
            ))
        })?;
        self.commands_string(&text)
    }

    /// Unregister any callback currently attached to `fix_id`.
    pub fn clear_external_callback(&mut self, fix_id: &str) -> Result<(), LammpsError> {
        self.ensure_healthy()?;
        let fix_id_c = CString::new(fix_id)
            .map_err(|_| LammpsError::Runtime("fix_id contains NUL byte".into()))?;
        // SAFETY: `self.handle` and `fix_id_c` are live; passing `None`/`NULL` clears the callback.
        unsafe {
            (self.api.set_fix_external_callback)(
                self.handle,
                fix_id_c.as_ptr(),
                None,
                ptr::null_mut(),
            );
        }
        let res = self.check_last_error("clear_external_callback");
        self.taint_on_err(res)
    }

    /// Runtime defense-in-depth audit for opt-in `session_mode = "reuse_reset"`: queries LAMMPS's
    /// live variable table via `info variables out overwrite <tmp>` and taints + fails closed if
    /// the audit probe cannot be read, lacks LAMMPS's `Variable information:` header, or reports
    /// **any** live script variable (catching even nested/indirect variable creation whose state
    /// would persist across LAMMPS `clear`).
    pub fn assert_no_live_variables(&mut self) -> Result<(), LammpsError> {
        self.ensure_healthy()?;
        let id = INFO_PROBE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let probe_path =
            std::env::temp_dir().join(format!("baandi-lmp-vars-{}-{id}.txt", std::process::id()));
        let _ = fs::remove_file(&probe_path);
        let cmd = format!("info variables out overwrite {}", probe_path.display());
        let cmd_res = self.command(&cmd);
        let read_res = fs::read_to_string(&probe_path);
        let _ = fs::remove_file(&probe_path);
        cmd_res?;

        let text = match read_res {
            Ok(t) => t,
            Err(e) => {
                let err = LammpsError::Runtime(format!(
                    "runtime variable audit failed: unable to read LAMMPS `info variables` probe \
                     output '{}' ({e}); refusing `session_mode = \"reuse_reset\"` \
                     (use default `session_mode = \"fresh\"`)",
                    probe_path.display()
                ));
                return self.taint_on_err(Err(err));
            }
        };

        let live_vars = match parse_info_variables_output(&text) {
            Ok(vars) => vars,
            Err(reason) => {
                let err = LammpsError::Runtime(format!(
                    "runtime variable audit failed: {reason}; refusing \
                     `session_mode = \"reuse_reset\"` (use default `session_mode = \"fresh\"`)"
                ));
                return self.taint_on_err(Err(err));
            }
        };
        if !live_vars.is_empty() {
            let err = LammpsError::Runtime(format!(
                "live LAMMPS session defines persistent variable(s) [{}] whose state is NOT \
                 reset by LAMMPS `clear`; refusing `session_mode = \"reuse_reset\"` \
                 (use default `session_mode = \"fresh\"`)",
                live_vars.join(", ")
            ));
            return self.taint_on_err(Err(err));
        }
        Ok(())
    }

    /// Deterministically reset this live LAMMPS session back to the exact initial state produced
    /// by `initial_script`, without mixing warm MD continuation into the reset path:
    /// 1. Run static lexical/nested-command audit (`validate_script_safe_for_clear_reuse`).
    /// 2. Audit live runtime variable table (`assert_no_live_variables`) before `clear`.
    /// 3. Unregister any external callback on `fix_id`, execute LAMMPS `clear`, and replay
    ///    `initial_script` via `commands_string`.
    /// 4. Re-audit live runtime variable table (`assert_no_live_variables`) after replay.
    ///
    /// Any error taints the session fail-closed so it cannot be reused further.
    pub fn reset_to_initial_state(
        &mut self,
        fix_id: &str,
        initial_script: &str,
    ) -> Result<(), LammpsError> {
        self.ensure_healthy()?;
        if let Err(err) = validate_script_safe_for_clear_reuse(initial_script) {
            return self.taint_on_err(Err(err));
        }
        self.assert_no_live_variables()?;
        let _ = self.clear_external_callback(fix_id);
        self.command("clear")?;
        self.commands_string(initial_script)?;
        self.assert_no_live_variables()?;
        self.resets += 1;
        Ok(())
    }

    /// Query a scalar thermo keyword (e.g. `"pe"`, `"etotal"`, `"temp"`).
    pub fn get_thermo(&self, keyword: &str) -> Result<f64, LammpsError> {
        self.ensure_healthy()?;
        let c = CString::new(keyword)
            .map_err(|_| LammpsError::Runtime("thermo keyword contains NUL".into()))?;
        // SAFETY: `self.handle` is live and `c` is a valid NUL-terminated C string.
        let val = unsafe { (self.api.get_thermo)(self.handle, c.as_ptr()) };
        self.check_last_error(keyword)?;
        if !val.is_finite() {
            return Err(LammpsError::Runtime(format!(
                "non-finite thermo value for '{keyword}': {val}"
            )));
        }
        Ok(val)
    }

    /// Query `lammps_extract_setting(handle, key)` if exported by the loaded library.
    pub fn extract_setting(&self, key: &str) -> Option<i32> {
        let f = self.api.extract_setting?;
        let c = CString::new(key).ok()?;
        // SAFETY: `self.handle` is live and `c` is a valid NUL-terminated C string.
        Some(unsafe { f(self.handle, c.as_ptr()) })
    }

    /// Query global atom count across all MPI ranks (`lammps_get_natoms`, falling back to thermo `atoms`).
    pub fn get_natoms(&self) -> Result<i64, LammpsError> {
        self.ensure_healthy()?;
        if let Some(f) = self.api.get_natoms {
            // SAFETY: `self.handle` is live.
            let val = unsafe { f(self.handle) };
            self.check_last_error("lammps_get_natoms")?;
            if !val.is_finite() || val < 0.0 {
                return Err(LammpsError::Runtime(format!(
                    "invalid lammps_get_natoms value: {val}"
                )));
            }
            return Ok(val.round() as i64);
        }
        let val = self.get_thermo("atoms")?;
        if val < 0.0 {
            return Err(LammpsError::Runtime(format!(
                "invalid thermo 'atoms' value: {val}"
            )));
        }
        Ok(val.round() as i64)
    }

    /// Register `fix external pf/callback` handler, execute `run <steps>`, and clear the callback.
    ///
    /// `callback` receives `(timestep, ids, positions, charges, types, forces_out)` in LAMMPS
    /// native units and returns the scalar external energy (in LAMMPS energy units) to report via
    /// `lammps_fix_external_set_energy_global`.
    pub fn run_with_external_callback<F>(
        &mut self,
        fix_id: &str,
        steps: u64,
        callback: F,
    ) -> Result<(), LammpsError>
    where
        F: FnMut(StepCallbackView<'_>) -> f64,
    {
        self.run_with_external_callback_options(fix_id, steps, true, true, callback)
    }

    /// Register `fix external pf/callback` handler, execute `run <steps> pre <pre> post <post>`,
    /// and clear the callback before returning.
    pub fn run_with_external_callback_options<F>(
        &mut self,
        fix_id: &str,
        steps: u64,
        pre: bool,
        post: bool,
        callback: F,
    ) -> Result<(), LammpsError>
    where
        F: FnMut(StepCallbackView<'_>) -> f64,
    {
        self.run_with_external_callback_window(fix_id, steps, None, pre, post, callback)
    }

    /// Register `fix external pf/callback` handler, execute
    /// `run <steps> [start <S> stop <E>] pre <pre> post <post>`, and clear the callback before
    /// returning.
    ///
    /// Passing a shared `start_stop = Some((prod_start, prod_end))` across consecutive sampling
    /// chunks preserves LAMMPS's ramp-fraction `(ntimestep - start) / (stop - start)` for ramped
    /// fixes (e.g., `fix nvt temp T0 T1`, `fix npt`, `fix deform`) so MD trajectories are
    /// bit-for-bit invariant to `sample_interval`.
    pub fn run_with_external_callback_window<F>(
        &mut self,
        fix_id: &str,
        steps: u64,
        start_stop: Option<(i64, i64)>,
        pre: bool,
        post: bool,
        mut callback: F,
    ) -> Result<(), LammpsError>
    where
        F: FnMut(StepCallbackView<'_>) -> f64,
    {
        struct TrampolineState<'a, F> {
            api: &'static RawApi,
            handle: Handle,
            fix_id_c: CString,
            tagint_bytes: i32,
            callback: &'a mut F,
            ids_buf: Vec<i64>,
            positions_buf: Vec<[f64; 3]>,
            forces_buf: Vec<[f64; 3]>,
            charges_buf: Vec<f64>,
            types_buf: Vec<i32>,
            error: Option<String>,
        }

        unsafe extern "C" fn trampoline<F>(
            ptr: *mut c_void,
            timestep: i64,
            nlocal: c_int,
            ids: *mut c_void,
            x: *mut *mut f64,
            fexternal: *mut *mut f64,
        ) where
            F: FnMut(StepCallbackView<'_>) -> f64,
        {
            if ptr.is_null() {
                return;
            }
            // SAFETY: `ptr` points to our stack-pinned `TrampolineState` alive for the entire
            // `lammps_command("run ...")` invocation on this thread.
            let state = unsafe { &mut *ptr.cast::<TrampolineState<'_, F>>() };

            // Validate ALL FFI callback inputs BEFORE invoking `state.callback`. If any pointer or
            // count is invalid, STILL invoke `state.callback` with `input_error = Some(...)` so
            // multi-rank MPI callers participate in collective error checks instead of deadlocking.
            let mut input_err: Option<String> = None;
            if nlocal < 0 {
                input_err = Some(format!("LAMMPS callback received negative nlocal={nlocal}"));
            } else if nlocal > 0 {
                let n = nlocal as usize;
                if x.is_null() || fexternal.is_null() {
                    input_err = Some("LAMMPS callback received NULL x or fexternal pointer".into());
                } else {
                    state.positions_buf.clear();
                    state.positions_buf.reserve(n);
                    for i in 0..n {
                        // SAFETY: LAMMPS guarantees `x` has `nlocal` row pointers.
                        let x_row = unsafe { *x.add(i) };
                        if x_row.is_null() {
                            input_err = Some(format!("LAMMPS callback received NULL x[{i}]"));
                            break;
                        }
                        // SAFETY: LAMMPS guarantees `fexternal` has `nlocal` row pointers.
                        let f_row = unsafe { *fexternal.add(i) };
                        if f_row.is_null() {
                            input_err =
                                Some(format!("LAMMPS callback received NULL fexternal[{i}]"));
                            break;
                        }
                        // SAFETY: `x_row` points to 3 contiguous `f64` coordinates.
                        let coords = unsafe { [*x_row, *x_row.add(1), *x_row.add(2)] };
                        state.positions_buf.push(coords);
                    }
                }
            }

            if let Some(err_msg) = input_err {
                if state.error.is_none() {
                    state.error = Some(err_msg.clone());
                }
                let mut cb_err: Option<String> = None;
                let _ = (state.callback)(StepCallbackView {
                    timestep,
                    ids: &[],
                    positions: &[],
                    charges: &[],
                    types: &[],
                    forces_out: &mut [],
                    input_error: Some(&err_msg),
                    callback_error: &mut cb_err,
                });
                if let Some(err) = cb_err
                    && state.error.is_none()
                {
                    state.error = Some(err);
                }
                // SAFETY: `handle` and `fix_id_c` are live for the duration of `run`.
                unsafe {
                    (state.api.fix_external_set_energy_global)(
                        state.handle,
                        state.fix_id_c.as_ptr(),
                        0.0,
                    );
                }
                return;
            }

            let n = nlocal as usize;
            if n == 0 {
                let mut cb_err: Option<String> = None;
                let energy = (state.callback)(StepCallbackView {
                    timestep,
                    ids: &[],
                    positions: &[],
                    charges: &[],
                    types: &[],
                    forces_out: &mut [],
                    input_error: None,
                    callback_error: &mut cb_err,
                });
                if let Some(err) = cb_err
                    && state.error.is_none()
                {
                    state.error = Some(err);
                }
                // SAFETY: `handle` and `fix_id_c` are live for the duration of `run`.
                unsafe {
                    (state.api.fix_external_set_energy_global)(
                        state.handle,
                        state.fix_id_c.as_ptr(),
                        energy,
                    );
                }
                return;
            }

            state.ids_buf.clear();
            state.ids_buf.reserve(n);
            if !ids.is_null() {
                if state.tagint_bytes == 8 {
                    // SAFETY: LAMMPS reported 8-byte `tagint` (`-DLAMMPS_BIGBIG`) and `ids` has `nlocal` elements.
                    let slice = unsafe { std::slice::from_raw_parts(ids.cast::<i64>(), n) };
                    state.ids_buf.extend_from_slice(slice);
                } else {
                    // SAFETY: Default LAMMPS `SMALLBIG` build uses 4-byte `tagint` (`int32_t`) of length `nlocal`.
                    let slice = unsafe { std::slice::from_raw_parts(ids.cast::<i32>(), n) };
                    state.ids_buf.extend(slice.iter().map(|&v| i64::from(v)));
                }
            } else {
                state.ids_buf.extend(1..=(n as i64));
            }

            // Extract local charges (`q`) and atom types (`type`) from the live LAMMPS instance.
            let q_name = c"q";
            let type_name = c"type";
            // SAFETY: `state.handle` is live; `lammps_extract_atom` returns NULL if the atom style
            // has no charges, or a `*const f64` array of length `nlocal`.
            let q_ptr =
                unsafe { (state.api.extract_atom)(state.handle, q_name.as_ptr()) }.cast::<f64>();
            // SAFETY: `state.handle` is live; `type` is a `*const c_int` array of length `nlocal`.
            let t_ptr = unsafe { (state.api.extract_atom)(state.handle, type_name.as_ptr()) }
                .cast::<c_int>();

            state.charges_buf.clear();
            state.charges_buf.resize(n, 0.0);
            if !q_ptr.is_null() {
                // SAFETY: `q_ptr` points to `nlocal` contiguous `f64` atomic charges.
                let slice = unsafe { std::slice::from_raw_parts(q_ptr, n) };
                state.charges_buf.copy_from_slice(slice);
            }

            state.types_buf.clear();
            state.types_buf.resize(n, 1);
            if !t_ptr.is_null() {
                // SAFETY: `t_ptr` points to `nlocal` contiguous `c_int` atom type IDs.
                let slice = unsafe { std::slice::from_raw_parts(t_ptr, n) };
                for (dst, &t) in state.types_buf.iter_mut().zip(slice.iter()) {
                    *dst = t;
                }
            }

            state.forces_buf.clear();
            state.forces_buf.resize(n, [0.0; 3]);

            let mut cb_err: Option<String> = None;
            let energy = (state.callback)(StepCallbackView {
                timestep,
                ids: &state.ids_buf,
                positions: &state.positions_buf,
                charges: &state.charges_buf,
                types: &state.types_buf,
                forces_out: &mut state.forces_buf,
                input_error: None,
                callback_error: &mut cb_err,
            });
            if let Some(err) = cb_err
                && state.error.is_none()
            {
                state.error = Some(err);
            }

            if state.error.is_none() {
                for (i, f) in state.forces_buf.iter().enumerate() {
                    // SAFETY: Every `fexternal[i]` row pointer was validated non-null above.
                    let row = unsafe { *fexternal.add(i) };
                    // SAFETY: `row` points to 3 writable `f64` force components.
                    unsafe {
                        *row = f[0];
                        *row.add(1) = f[1];
                        *row.add(2) = f[2];
                    }
                }
            }

            // SAFETY: `handle` and `fix_id_c` are live for the duration of `run`.
            unsafe {
                (state.api.fix_external_set_energy_global)(
                    state.handle,
                    state.fix_id_c.as_ptr(),
                    energy,
                );
            }
        }

        self.ensure_healthy()?;
        let fix_id_c = CString::new(fix_id)
            .map_err(|_| LammpsError::Runtime("fix_id contains NUL byte".into()))?;
        let tagint_bytes = self.extract_setting("tagint").unwrap_or(4);
        let mut state = TrampolineState {
            api: self.api,
            handle: self.handle,
            fix_id_c: fix_id_c.clone(),
            tagint_bytes,
            callback: &mut callback,
            ids_buf: Vec::new(),
            positions_buf: Vec::new(),
            forces_buf: Vec::new(),
            charges_buf: Vec::new(),
            types_buf: Vec::new(),
            error: None,
        };

        struct CallbackGuard<'a> {
            api: &'static RawApi,
            handle: Handle,
            fix_id_c: &'a CString,
        }
        impl Drop for CallbackGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: Always clear the callback before `state` drops off the stack,
                // including on early error returns or unwinds.
                unsafe {
                    (self.api.set_fix_external_callback)(
                        self.handle,
                        self.fix_id_c.as_ptr(),
                        None,
                        ptr::null_mut(),
                    );
                }
            }
        }

        // SAFETY: `self.handle` and `fix_id_c` are live; `state` stays pinned on this stack frame
        // until `_guard` drops and unregisters the callback below.
        unsafe {
            (self.api.set_fix_external_callback)(
                self.handle,
                fix_id_c.as_ptr(),
                Some(trampoline::<F>),
                (&mut state as *mut TrampolineState<'_, F>).cast::<c_void>(),
            );
        }
        let guard = CallbackGuard {
            api: self.api,
            handle: self.handle,
            fix_id_c: &fix_id_c,
        };
        let pre_str = if pre { "yes" } else { "no" };
        let post_str = if post { "yes" } else { "no" };
        let run_cmd = match start_stop {
            Some((start, stop)) => {
                format!("run {steps} start {start} stop {stop} pre {pre_str} post {post_str}")
            }
            None if pre && post => format!("run {steps}"),
            None => format!("run {steps} pre {pre_str} post {post_str}"),
        };
        let run_res = self.command(&run_cmd);
        drop(guard);
        run_res?;
        if let Some(err) = state.error {
            return self.taint_on_err(Err(LammpsError::Runtime(err)));
        }
        Ok(())
    }

    /// Verify at zero MD step advance (`run 0 pre yes post no`) that `lammps_get_thermo("pe")`
    /// includes the external energy reported via `lammps_fix_external_set_energy_global(fix_id, E)`.
    ///
    /// Rejects incompatible LAMMPS scripts (for example `fix_modify <fix_id> energy no` or missing
    /// `fix_modify <fix_id> energy yes`) before any double-counting-free PE subtraction occurs.
    pub fn verify_fix_external_energy_included<F>(
        &mut self,
        fix_id: &str,
        mut eval_callback: F,
    ) -> Result<(), LammpsError>
    where
        F: FnMut(StepCallbackView<'_>) -> f64,
    {
        self.ensure_healthy()?;
        const PROBE_DELTA: f64 = 100.0;
        // Pass 1: settle any initial setup constraints (e.g., SHAKE after minimize) at bias 0.
        self.run_with_external_callback_options(fix_id, 0, true, false, |view| {
            eval_callback(view)
        })?;
        // Pass 2: offset scalar external energy by +PROBE_DELTA with identical forces.
        self.run_with_external_callback_options(fix_id, 0, true, false, |view| {
            eval_callback(view) + PROBE_DELTA
        })?;
        // Defer checking `pe_hi` until after Pass 3 so a single-rank thermo error never causes
        // that rank to skip Pass 3 while peer MPI ranks enter LAMMPS `run 0`.
        let pe_hi_res = self.get_thermo("pe");
        // Pass 3: restore bias 0 and verify thermo `pe` tracks the exact external energy delta.
        self.run_with_external_callback_options(fix_id, 0, true, false, |view| {
            eval_callback(view)
        })?;
        let pe_hi = pe_hi_res?;
        let pe_lo = self.get_thermo("pe")?;
        let observed = pe_hi - pe_lo;
        if !observed.is_finite() || (observed - PROBE_DELTA).abs() > 1.0e-2 {
            let err = LammpsError::Runtime(format!(
                "LAMMPS fix '{fix_id}' energy is not tallied in thermo 'pe' \
                 (expected delta +{PROBE_DELTA:.1}, observed {observed:.6}); \
                 ensure your LAMMPS input script sets `fix_modify {fix_id} energy yes` \
                 and does not exclude fix energies from 'pe'"
            ));
            return self.taint_on_err(Err(err));
        }
        Ok(())
    }
}

impl Drop for LammpsSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `lammps_open_no_mpi` and is closed once here.
            unsafe {
                (self.api.close)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

pub(crate) fn mpi_context_for(
    api: &'static RawApi,
    mpi_mode: LammpsMpiMode,
) -> Result<MpiContext, LammpsError> {
    if mpi_mode == LammpsMpiMode::Serial {
        return Ok(MpiContext::serial());
    }
    if let Some(rt) = api.mpi_runtime {
        MpiContext::from_runtime(rt)
    } else {
        Err(LammpsError::Runtime(format!(
            "loaded MPI-enabled liblammps, but could not resolve MPI runtime symbols: {}",
            api.mpi_runtime_err
                .as_deref()
                .unwrap_or("unknown MPI symbol resolution error")
        )))
    }
}

/// Finalize MPI cleanly once at process exit if an MPI-enabled `liblammps` initialized MPI.
/// Must only be called right before process termination (after all `LammpsSession`s are dropped).
pub fn finalize_mpi_if_initialized() {
    if let Some(registry) = LIBRARIES.get()
        && let Ok(guard) = registry.lock()
    {
        for entry in guard.iter() {
            if entry.mpi_mode == LammpsMpiMode::Mpi
                && let Some(rt) = entry.api.mpi_runtime
                && rt.is_initialized()
                && !rt.is_finalized()
            {
                if let Some(lmp_fin) = entry.api.mpi_finalize {
                    // SAFETY: All sessions have been dropped; calling `lammps_mpi_finalize`
                    // once before process exit cleanly tears down MPI_COMM_WORLD.
                    unsafe { lmp_fin() };
                } else {
                    rt.finalize_if_needed();
                }
            }
        }
    }
}
