//! Separate installation/verification command for pinned runtime libraries (`baandi setup lammps`,
//! ADR 0068).
//!
//! Strictly separated from calculation commands (`baandi ces` never downloads or compiles).

use clap::Subcommand;
use dft_lammps::{
    RequestedMpiMode,
    registry::{
        default_cache_dir, embedded_registry, find_verified_cached_library, host_platform,
        select_pin,
    },
};
use std::{
    path::{Path, PathBuf},
    process::Command as ProcessCommand,
};

#[derive(Subcommand)]
pub enum Command {
    /// Inspect, verify, or install a pinned, SHA-256-verified upstream `liblammps` shared library
    /// into the BAANDI managed cache (never invoked automatically during `baandi ces`).
    Lammps {
        /// Select the MPI-enabled pinned build instead of the default serial (`nompi`) build.
        #[arg(long, conflicts_with = "serial")]
        mpi: bool,
        /// Select the serial (`nompi`) pinned build (default).
        #[arg(long, conflicts_with = "mpi")]
        serial: bool,
        /// Override the BAANDI managed LAMMPS cache directory.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Only check whether the pinned library is present and matches its SHA-256 manifest.
        #[arg(long)]
        verify_only: bool,
        /// Refuse network access; only accept an already-cached verified package archive.
        #[arg(long)]
        offline: bool,
        /// Re-extract and rewrite the cache manifest even if already verified.
        #[arg(long)]
        force: bool,
        /// Explicit confirmation required before initiating any download.
        #[arg(long)]
        yes: bool,
    },
}

fn locate_fetch_script() -> Option<PathBuf> {
    let rel = Path::new("scripts/fetch_lammps.py");
    if rel.is_file() {
        return Some(rel.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let cand = ancestor.join("scripts/fetch_lammps.py");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn execute(command: &Command) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Command::Lammps {
            mpi,
            serial: _,
            cache_dir,
            verify_only,
            offline,
            force,
            yes,
        } => {
            let requested = if *mpi {
                RequestedMpiMode::Mpi
            } else {
                RequestedMpiMode::Serial
            };
            let reg = embedded_registry()?;
            let platform = host_platform();
            let pin = select_pin(&reg, platform, requested).ok_or_else(|| {
                format!(
                    "no pinned LAMMPS release in registry/lammps.json for platform='{platform}', mpi_mode='{requested}'"
                )
            })?;
            let cache_root = cache_dir
                .clone()
                .or_else(default_cache_dir)
                .ok_or("cannot determine BAANDI cache directory (set HOME or --cache-dir)")?;

            println!("Pinned LAMMPS release : {} ({})", pin.id, pin.version);
            println!(
                "Platform / MPI mode   : {} / {}",
                pin.platform, pin.mpi_mode
            );
            println!(
                "License               : {} — {}",
                reg.license_notice.spdx, reg.license_notice.summary
            );
            println!("Package URL           : {}", pin.url);
            println!("Package SHA-256       : {}", pin.sha256);
            println!("Managed cache dir     : {}", cache_root.display());

            if !*force
                && let Some((pin_id, lib_path)) =
                    find_verified_cached_library(&cache_root, platform, requested)?
            {
                println!("STATUS: VERIFIED ({pin_id}) -> {}", lib_path.display());
                return Ok(());
            }

            if *verify_only {
                return Err(format!(
                    "managed cache '{}' does not contain a verified '{}' library; run `baandi setup lammps{} --yes`",
                    cache_root.display(),
                    pin.id,
                    if *mpi { " --mpi" } else { "" }
                )
                .into());
            }

            if !*yes && !*offline {
                return Err(
                    "explicit `--yes` is required after reviewing the GPL-2.0-only notice and SHA-256 above \
                     (or pass `--offline` / `--verify-only`)"
                        .into(),
                );
            }

            let script = locate_fetch_script().ok_or_else(|| {
                format!(
                    "cannot locate `scripts/fetch_lammps.py` from current directory or executable ancestors; \
                     run `python3 -I scripts/fetch_lammps.py --mode {} --cache-dir {}` from the BAANDI repository root",
                    pin.mpi_mode,
                    cache_root.display()
                )
            })?;

            let mut cmd = ProcessCommand::new("python3");
            cmd.arg("-I")
                .arg(&script)
                .arg("--mode")
                .arg(pin.mpi_mode.to_string())
                .arg("--platform")
                .arg(platform)
                .arg("--cache-dir")
                .arg(&cache_root);
            if *offline {
                cmd.arg("--offline");
            }
            if *force {
                cmd.arg("--force");
            }
            let status = cmd.status()?;
            if !status.success() {
                return Err(format!(
                    "LAMMPS setup helper '{}' exited with status {status}",
                    script.display()
                )
                .into());
            }
            Ok(())
        }
    }
}
