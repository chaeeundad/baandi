//! Runtime LAMMPS shared-library (`liblammps`) loader and 4-tier configuration path resolver
//! for BAANDI's independent Rust DFT-CES / DFT-CES2 driver (ADR 0068).
//!
//! # Key Guarantees
//! - **Four-tier precedence**: `[md.lammps].library_path` in the input file -> `--config <FILE>`
//!   -> `~/.baandi.conf` -> BAANDI managed cache.
//! - **Relative path semantics**: every relative `library_path` is resolved relative to the
//!   directory of the file that declared it.
//! - **No silent fallback**: if an explicitly configured library cannot be opened or fails
//!   symbol/MPI compatibility checks, loading aborts immediately with both the declaring config
//!   source and exact failure reason.
//! - **Execution/setup separation**: never downloads or compiles `liblammps` during calculation;
//!   guides the user to `baandi setup lammps` when unconfigured and uncached.
//! - **Provenance metadata**: returns [`LoadedLammpsInfo`] (canonical path, config source,
//!   LAMMPS version string/code, MPI mode) for recording in calculation outputs.

mod ffi;
pub mod mpi;
pub mod registry;
pub mod resolve;
mod script_audit;

pub use ffi::{LammpsSession, StepCallbackView, finalize_mpi_if_initialized};
pub use mpi::{MpiContext, detect_mpi_launcher_world_size};
pub use resolve::{LibrarySource, ResolveRequest, ResolvedLibraryCandidate, resolve_library_path};
pub use script_audit::validate_script_safe_for_clear_reuse;

use serde::{Deserialize, Serialize};
use std::{fmt, path::PathBuf};
use thiserror::Error;

/// Observed MPI build mode of a loaded `liblammps` shared library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LammpsMpiMode {
    Serial,
    Mpi,
}

impl fmt::Display for LammpsMpiMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serial => f.write_str("serial"),
            Self::Mpi => f.write_str("mpi"),
        }
    }
}

/// Requested MPI mode in `[md.lammps].mpi_mode`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestedMpiMode {
    #[default]
    Auto,
    Serial,
    Mpi,
}

impl fmt::Display for RequestedMpiMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Serial => f.write_str("serial"),
            Self::Mpi => f.write_str("mpi"),
        }
    }
}

/// LAMMPS unit system supported at the BAANDI ↔ LAMMPS callback boundary.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LammpsUnitSystem {
    /// `kcal/mol`, `Angstrom`, `e` (default of DFT-CES / DFT-CES2).
    #[default]
    Real,
    /// `eV`, `Angstrom`, `e`.
    Metal,
    /// `Hartree`, `Bohr`, `e` (1:1 with BAANDI internal units).
    Electron,
}

impl LammpsUnitSystem {
    /// `Bohr -> LAMMPS length unit` multiplier (`Angstrom` for `real`/`metal`, `Bohr` for `electron`).
    pub fn bohr_to_length(self) -> f64 {
        const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
        match self {
            Self::Real | Self::Metal => BOHR_TO_ANGSTROM,
            Self::Electron => 1.0,
        }
    }

    /// `Hartree -> LAMMPS energy unit` multiplier.
    pub fn hartree_to_energy(self) -> f64 {
        const HA_TO_KCAL_MOL: f64 = 627.509_474_063_1;
        const HA_TO_EV: f64 = 27.211_386_245_988;
        match self {
            Self::Real => HA_TO_KCAL_MOL,
            Self::Metal => HA_TO_EV,
            Self::Electron => 1.0,
        }
    }

    /// `Ha/Bohr -> LAMMPS force unit` multiplier (`(Ha->E) / (Bohr->L)`).
    pub fn hartree_per_bohr_to_force(self) -> f64 {
        self.hartree_to_energy() / self.bohr_to_length()
    }
}

/// Provenance and runtime identity of the actually loaded `liblammps` shared library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedLammpsInfo {
    pub library_path: PathBuf,
    pub library_source: LibrarySource,
    pub version_code: i32,
    pub version: String,
    pub mpi_mode: LammpsMpiMode,
}

/// Structured errors from LAMMPS path resolution, library loading, compatibility checks, or MD runs.
#[derive(Debug, Error)]
pub enum LammpsError {
    #[error("failed to read {source_label} ('{file}'): {reason}")]
    ConfigRead {
        source_label: String,
        file: PathBuf,
        reason: String,
    },
    #[error(
        "failed to load liblammps from {source_desc} (resolved path '{}'): {reason}. \
         BAANDI will not silently fall back to another library.",
        path.display()
    )]
    LoadFailed {
        source_desc: String,
        path: PathBuf,
        reason: String,
    },
    #[error(
        "incompatible liblammps from {source_desc} (resolved path '{}'): {reason}. \
         BAANDI will not silently fall back to another library.",
        path.display()
    )]
    Incompatible {
        source_desc: String,
        path: PathBuf,
        reason: String,
    },
    #[error(
        "no LAMMPS shared library configured or cached (checked [md.lammps].library_path, \
         --config, ~/.baandi.conf, and BAANDI managed cache '{}'). \
         Run `{setup_command}` to install a pinned, SHA-256-verified liblammps into the managed cache, \
         or specify `library_path` in [md.lammps], --config <file>, or ~/.baandi.conf. \
         (`baandi ces` never downloads or compiles libraries during calculation.)",
        cache_dir.display()
    )]
    NotConfigured {
        cache_dir: PathBuf,
        setup_command: String,
    },
    #[error("BAANDI managed LAMMPS cache error: {0}")]
    CacheCorrupt(String),
    #[error("LAMMPS pin registry error: {0}")]
    Registry(String),
    #[error("LAMMPS runtime error: {0}")]
    Runtime(String),
    #[error(
        "LAMMPS session is tainted after a prior error and cannot be reused (must be closed): {reason}"
    )]
    SessionTainted { reason: String },
}

/// Handle to a validated, loaded `liblammps` shared library ready to spawn [`LammpsSession`]s.
#[derive(Clone)]
pub struct LoadedLammps {
    api: &'static ffi::RawApi,
    info: LoadedLammpsInfo,
}

impl LoadedLammps {
    /// Resolve `library_path` using the 4-tier precedence contract, open the library,
    /// verify its `library.h` symbols, version, and MPI mode, and fail closed on any error.
    pub fn resolve_and_open(req: &ResolveRequest<'_>) -> Result<Self, LammpsError> {
        let candidate = resolve_library_path(req)?;
        Self::open_candidate(&candidate, req.requested_mpi)
    }

    /// Open and validate a previously resolved candidate without fallback.
    pub fn open_candidate(
        candidate: &ResolvedLibraryCandidate,
        requested_mpi: RequestedMpiMode,
    ) -> Result<Self, LammpsError> {
        let (api, info) = ffi::open_candidate(candidate, requested_mpi)?;
        Ok(Self { api, info })
    }

    /// Loaded library provenance (canonical path, config tier/file, LAMMPS version, MPI mode).
    pub fn info(&self) -> &LoadedLammpsInfo {
        &self.info
    }

    /// Spawn a live [`LammpsSession`] (caller passes LAMMPS CLI args such as `["-log", "none", "-screen", "none"]`).
    pub fn open_session(&self, extra_args: &[&str]) -> Result<LammpsSession, LammpsError> {
        LammpsSession::new(self.api, self.info.clone(), extra_args)
    }

    /// Return the MPI collective context for this loaded library (`size == 1` no-op for serial builds).
    pub fn mpi_context(&self) -> Result<MpiContext, LammpsError> {
        ffi::mpi_context_for(self.api, self.info.mpi_mode)
    }
}
