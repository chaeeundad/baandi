//! Four-tier `library_path` resolver for `liblammps` (ADR 0068).
//!
//! Strict precedence order:
//! 1. Input file `[md.lammps].library_path` (relative to input file's parent directory)
//! 2. `--config <FILE>` (`[md.lammps].library_path` or `[lammps].library_path`, relative to `<FILE>`'s parent directory)
//! 3. `~/.baandi.conf` (`[md.lammps].library_path` or `[lammps].library_path`, relative to `~`)
//! 4. BAANDI managed cache (`<cache_dir>/<pin_id>/lib/<liblammps>`, SHA-256 verified)
//!
//! Fail-closed rule: if tier 1, 2, or 3 declares `library_path`, lower tiers are NEVER consulted.

use crate::{
    LammpsError, RequestedMpiMode,
    registry::{
        default_cache_dir, default_user_config_path, find_verified_cached_library, host_platform,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    fmt, fs,
    path::{Path, PathBuf},
};

/// Exact provenance of the resolved `liblammps` path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tier", rename_all = "snake_case")]
pub enum LibrarySource {
    InputFile { file: PathBuf, raw_path: String },
    ExternalConfig { file: PathBuf, raw_path: String },
    UserConfig { file: PathBuf, raw_path: String },
    ManagedCache { cache_dir: PathBuf, pin_id: String },
}

impl fmt::Display for LibrarySource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputFile { file, raw_path } => write!(
                f,
                "input file [md.lammps].library_path in '{}' (declared as '{}')",
                file.display(),
                raw_path
            ),
            Self::ExternalConfig { file, raw_path } => write!(
                f,
                "--config file '{}' (declared as '{}')",
                file.display(),
                raw_path
            ),
            Self::UserConfig { file, raw_path } => write!(
                f,
                "user config '{}' (declared as '{}')",
                file.display(),
                raw_path
            ),
            Self::ManagedCache { cache_dir, pin_id } => write!(
                f,
                "BAANDI managed cache '{}/{}'",
                cache_dir.display(),
                pin_id
            ),
        }
    }
}

/// Candidate `liblammps` path selected by [`resolve_library_path`], before `dlopen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLibraryCandidate {
    pub path: PathBuf,
    pub source: LibrarySource,
}

/// Inputs to the 4-tier `library_path` resolver.
#[derive(Debug, Clone)]
pub struct ResolveRequest<'a> {
    pub input_file: Option<&'a Path>,
    pub input_library_path: Option<&'a str>,
    pub external_config_file: Option<&'a Path>,
    /// Override `~/.baandi.conf` path (uses `HOME/.baandi.conf` when `None`).
    pub user_config_file: Option<&'a Path>,
    /// Override BAANDI managed cache root (uses `default_cache_dir()` when `None`).
    pub cache_dir: Option<&'a Path>,
    /// Override platform tag for deterministic tests (uses `host_platform()` when `None`).
    pub platform: Option<&'a str>,
    pub requested_mpi: RequestedMpiMode,
}

#[derive(Debug, Default, Deserialize)]
struct ExternalConfFile {
    md: Option<MdTable>,
    lammps: Option<LammpsPathTable>,
}

#[derive(Debug, Default, Deserialize)]
struct MdTable {
    lammps: Option<LammpsPathTable>,
}

#[derive(Debug, Default, Deserialize)]
struct LammpsPathTable {
    library_path: Option<String>,
}

fn resolve_relative_to_declaring_file(declaring_file: &Path, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("library_path must be a non-empty path".into());
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Ok(p.to_path_buf());
    }
    let base = declaring_file
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    Ok(base.join(p))
}

fn read_library_path_from_toml(path: &Path, label: &str) -> Result<Option<String>, LammpsError> {
    let text = fs::read_to_string(path).map_err(|e| LammpsError::ConfigRead {
        source_label: label.to_owned(),
        file: path.to_path_buf(),
        reason: e.to_string(),
    })?;
    let parsed: ExternalConfFile = toml::from_str(&text).map_err(|e| LammpsError::ConfigRead {
        source_label: label.to_owned(),
        file: path.to_path_buf(),
        reason: format!("invalid TOML: {e}"),
    })?;
    let from_md = parsed
        .md
        .and_then(|m| m.lammps)
        .and_then(|l| l.library_path);
    let from_top = parsed.lammps.and_then(|l| l.library_path);
    match (from_md, from_top) {
        (Some(a), Some(b)) if a != b => Err(LammpsError::ConfigRead {
            source_label: label.to_owned(),
            file: path.to_path_buf(),
            reason: format!(
                "conflicting library_path values: [md.lammps].library_path='{a}' vs [lammps].library_path='{b}'"
            ),
        }),
        (Some(a), _) => Ok(Some(a)),
        (None, Some(b)) => Ok(Some(b)),
        (None, None) => Ok(None),
    }
}

/// Resolve `library_path` strictly following the 4-tier precedence contract.
pub fn resolve_library_path(
    req: &ResolveRequest<'_>,
) -> Result<ResolvedLibraryCandidate, LammpsError> {
    // Tier 1: Input file [md.lammps].library_path
    if let Some(raw) = req.input_library_path {
        let input_file = req.input_file.unwrap_or_else(|| Path::new("input.toml"));
        let resolved = resolve_relative_to_declaring_file(input_file, raw).map_err(|reason| {
            LammpsError::ConfigRead {
                source_label: "input file [md.lammps].library_path".into(),
                file: input_file.to_path_buf(),
                reason,
            }
        })?;
        return Ok(ResolvedLibraryCandidate {
            path: resolved,
            source: LibrarySource::InputFile {
                file: input_file.to_path_buf(),
                raw_path: raw.to_owned(),
            },
        });
    }

    // Tier 2: --config <FILE>
    if let Some(cfg_file) = req.external_config_file
        && let Some(raw) = read_library_path_from_toml(cfg_file, "--config")?
    {
        let resolved = resolve_relative_to_declaring_file(cfg_file, &raw).map_err(|reason| {
            LammpsError::ConfigRead {
                source_label: "--config".into(),
                file: cfg_file.to_path_buf(),
                reason,
            }
        })?;
        return Ok(ResolvedLibraryCandidate {
            path: resolved,
            source: LibrarySource::ExternalConfig {
                file: cfg_file.to_path_buf(),
                raw_path: raw,
            },
        });
    }

    // Tier 3: ~/.baandi.conf
    let default_user_cfg = default_user_config_path();
    let user_cfg_opt = req.user_config_file.or(default_user_cfg.as_deref());
    if let Some(user_cfg) = user_cfg_opt
        && user_cfg.exists()
        && let Some(raw) = read_library_path_from_toml(user_cfg, "~/.baandi.conf")?
    {
        let resolved = resolve_relative_to_declaring_file(user_cfg, &raw).map_err(|reason| {
            LammpsError::ConfigRead {
                source_label: "~/.baandi.conf".into(),
                file: user_cfg.to_path_buf(),
                reason,
            }
        })?;
        return Ok(ResolvedLibraryCandidate {
            path: resolved,
            source: LibrarySource::UserConfig {
                file: user_cfg.to_path_buf(),
                raw_path: raw,
            },
        });
    }

    // Tier 4: BAANDI managed cache
    let default_cache = default_cache_dir();
    let cache_dir_opt = req.cache_dir.or(default_cache.as_deref());
    let platform = req.platform.unwrap_or(host_platform());
    if let Some(cache_dir) = cache_dir_opt
        && let Some((pin_id, lib_path)) =
            find_verified_cached_library(cache_dir, platform, req.requested_mpi)?
    {
        return Ok(ResolvedLibraryCandidate {
            path: lib_path,
            source: LibrarySource::ManagedCache {
                cache_dir: cache_dir.to_path_buf(),
                pin_id,
            },
        });
    }

    let mode_flag = match req.requested_mpi {
        RequestedMpiMode::Mpi => " --mpi",
        RequestedMpiMode::Serial | RequestedMpiMode::Auto => "",
    };
    Err(LammpsError::NotConfigured {
        cache_dir: cache_dir_opt
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("~/.cache/baandi/lammps")),
        setup_command: format!("baandi setup lammps{mode_flag} --yes"),
    })
}
