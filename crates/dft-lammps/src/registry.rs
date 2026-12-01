//! Embedded pinned LAMMPS release registry (`registry/lammps.json`) and BAANDI managed cache
//! verification (ADR 0068).
//!
//! No network client is linked here; calculation paths (`baandi ces`) only inspect already-prepared
//! cache entries verified by SHA-256.

use crate::{LammpsError, LammpsMpiMode, RequestedMpiMode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const REGISTRY_JSON: &str = include_str!("../../../registry/lammps.json");

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LammpsLicenseNotice {
    pub spdx: String,
    pub summary: String,
    pub project_url: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LammpsPin {
    pub id: String,
    pub version: String,
    pub version_code: i32,
    pub platform: String,
    pub mpi_mode: LammpsMpiMode,
    pub filename: String,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub library_relpath: String,
    pub license: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LammpsRegistry {
    pub schema_version: u32,
    pub description: String,
    pub license_notice: LammpsLicenseNotice,
    pub pins: Vec<LammpsPin>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CacheManifest {
    pub schema_version: u32,
    pub id: String,
    pub version: String,
    pub version_code: i32,
    pub platform: String,
    pub mpi_mode: LammpsMpiMode,
    pub license: String,
    pub package_sha256: String,
    pub library_relpath: String,
    pub library_sha256: String,
}

/// Return the embedded pinned LAMMPS registry.
pub fn embedded_registry() -> Result<LammpsRegistry, LammpsError> {
    let reg: LammpsRegistry = serde_json::from_str(REGISTRY_JSON).map_err(|e| {
        LammpsError::Registry(format!("invalid embedded registry/lammps.json: {e}"))
    })?;
    if reg.schema_version != 1 {
        return Err(LammpsError::Registry(format!(
            "unsupported registry/lammps.json schema_version {}",
            reg.schema_version
        )));
    }
    Ok(reg)
}

/// Canonical conda-forge style platform tag for the current build target.
pub fn host_platform() -> &'static str {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "osx-arm64"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-64"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "osx-64"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "linux-aarch64"
    } else {
        "unsupported"
    }
}

/// Default BAANDI managed cache directory for LAMMPS (`<cache_root>/lammps`).
///
/// Order: `$XDG_CACHE_HOME/baandi/lammps` -> `$HOME/.cache/baandi/lammps`.
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("baandi").join("lammps"));
    }
    std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("baandi")
            .join("lammps")
    })
}

/// Default user-level BAANDI configuration path (`~/.baandi.conf`).
pub fn default_user_config_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".baandi.conf"))
}

/// Select the pinned release for `(platform, requested_mpi)`.
pub fn select_pin<'a>(
    registry: &'a LammpsRegistry,
    platform: &str,
    requested_mpi: RequestedMpiMode,
) -> Option<&'a LammpsPin> {
    let preferred_mode = match requested_mpi {
        RequestedMpiMode::Mpi => LammpsMpiMode::Mpi,
        RequestedMpiMode::Serial | RequestedMpiMode::Auto => LammpsMpiMode::Serial,
    };
    registry
        .pins
        .iter()
        .find(|p| p.platform == platform && p.mpi_mode == preferred_mode)
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String, LammpsError> {
    let mut file = fs::File::open(path).map_err(|e| {
        LammpsError::CacheCorrupt(format!(
            "cannot open '{}' for SHA-256 check: {e}",
            path.display()
        ))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            LammpsError::CacheCorrupt(format!("read error on '{}': {e}", path.display()))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Inspect `cache_dir` for a SHA-256-verified cached `liblammps` matching `platform` and
/// `requested_mpi`. Returns `Ok(None)` when the cache is empty (not installed), or `Err` if
/// an installed cache entry fails manifest/SHA-256 verification.
pub fn find_verified_cached_library(
    cache_dir: &Path,
    platform: &str,
    requested_mpi: RequestedMpiMode,
) -> Result<Option<(String, PathBuf)>, LammpsError> {
    let reg = embedded_registry()?;
    let candidates: Vec<&LammpsPin> = match requested_mpi {
        RequestedMpiMode::Serial => reg
            .pins
            .iter()
            .filter(|p| p.platform == platform && p.mpi_mode == LammpsMpiMode::Serial)
            .collect(),
        RequestedMpiMode::Mpi => reg
            .pins
            .iter()
            .filter(|p| p.platform == platform && p.mpi_mode == LammpsMpiMode::Mpi)
            .collect(),
        RequestedMpiMode::Auto => {
            let mut v: Vec<&LammpsPin> = reg
                .pins
                .iter()
                .filter(|p| p.platform == platform && p.mpi_mode == LammpsMpiMode::Serial)
                .collect();
            v.extend(
                reg.pins
                    .iter()
                    .filter(|p| p.platform == platform && p.mpi_mode == LammpsMpiMode::Mpi),
            );
            v
        }
    };

    for pin in candidates {
        let pin_dir = cache_dir.join(&pin.id);
        let manifest_path = pin_dir.join("manifest.json");
        if !manifest_path.is_file() {
            continue;
        }
        let raw = fs::read_to_string(&manifest_path).map_err(|e| {
            LammpsError::CacheCorrupt(format!(
                "failed to read cache manifest '{}': {e}",
                manifest_path.display()
            ))
        })?;
        let manifest: CacheManifest = serde_json::from_str(&raw).map_err(|e| {
            LammpsError::CacheCorrupt(format!(
                "malformed cache manifest '{}': {e}",
                manifest_path.display()
            ))
        })?;
        if manifest.id != pin.id || manifest.package_sha256 != pin.sha256 {
            return Err(LammpsError::CacheCorrupt(format!(
                "cache manifest '{}' pin/checksum mismatch (expected id={}, sha256={}); re-run `baandi setup lammps --force`",
                manifest_path.display(),
                pin.id,
                pin.sha256
            )));
        }
        let lib_path = pin_dir.join(&manifest.library_relpath);
        if !lib_path.exists() {
            return Err(LammpsError::CacheCorrupt(format!(
                "cache manifest '{}' exists but library '{}' is missing; re-run `baandi setup lammps --force`",
                manifest_path.display(),
                lib_path.display()
            )));
        }
        let actual_sha = sha256_file(&lib_path)?;
        if actual_sha != manifest.library_sha256 {
            return Err(LammpsError::CacheCorrupt(format!(
                "SHA-256 mismatch on cached library '{}': expected {}, got {}; re-run `baandi setup lammps --force`",
                lib_path.display(),
                manifest.library_sha256,
                actual_sha
            )));
        }
        return Ok(Some((pin.id.clone(), lib_path)));
    }
    Ok(None)
}
