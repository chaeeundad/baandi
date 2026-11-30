#!/usr/bin/env python3 -I
"""Prepare a self-contained, SHA-256-verified upstream LAMMPS shared library in the BAANDI managed cache.

ADR 0068: Execution (`baandi ces`) is strictly separated from installation (`baandi setup lammps`
or this script). Never downloads or compiles during a calculation.

Downloads the pinned official LAMMPS source tarball (`stable_30Sep2026_update1`), verifies its
exact SHA-256 and byte length against `registry/lammps.json` (matching LAMMPS's official
`SHA256SUMS`), and builds a minimal, self-contained `liblammps.{dylib,so}` with MOLECULE, KSPACE,
and RIGID packages enabled (zero conda/plumed/hdf5/netcdf transitive shared-library dependencies).

Upstream LAMMPS is GPL-2.0-only; binaries are installed into the user's local cache outside the
repository and never committed or redistributed by BAANDI.

Usage:
    python3 -I scripts/fetch_lammps.py [--mode serial|mpi] [--cache-dir DIR] [--verify-only] [--offline] [--force]
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "registry" / "lammps.json"
LAMMPS_PACKAGES = ("molecule", "kspace", "rigid")


def host_platform() -> str:
    sysname, machine = platform.system(), platform.machine()
    if sysname == "Darwin" and machine == "arm64":
        return "osx-arm64"
    if sysname == "Linux" and machine in ("x86_64", "AMD64"):
        return "linux-64"
    return f"{sysname.lower()}-{machine.lower()}"


def default_cache_dir() -> Path:
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "baandi" / "lammps"
    return Path.home() / ".cache" / "baandi" / "lammps"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pin(mode: str, plat: str) -> dict:
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    for pin in reg["pins"]:
        if pin["platform"] == plat and pin["mpi_mode"] == mode:
            return pin
    raise SystemExit(
        f"No pinned LAMMPS release in {REGISTRY_PATH} for platform={plat!r}, mpi_mode={mode!r}"
    )


def verify_existing(pin: dict, pin_dir: Path) -> bool:
    manifest_path = pin_dir / "manifest.json"
    lib_path = pin_dir / pin["library_relpath"]
    if not manifest_path.is_file() or not lib_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("id") != pin["id"] or manifest.get("package_sha256") != pin["sha256"]:
        return False
    expected_lib_sha = manifest.get("library_sha256")
    if not expected_lib_sha:
        return False
    return sha256_file(lib_path) == expected_lib_sha


def download_verified_tarball(pin: dict, pkg_cache: Path, offline: bool) -> Path:
    if pkg_cache.is_file():
        if pkg_cache.stat().st_size == pin["size_bytes"] and sha256_file(pkg_cache) == pin["sha256"]:
            print(f"Using verified cached archive: {pkg_cache}")
            return pkg_cache
        print(f"Cached archive {pkg_cache} checksum mismatch; re-fetching...", file=sys.stderr)
        pkg_cache.unlink()

    if offline:
        raise SystemExit(
            f"Offline mode: verified archive not found at {pkg_cache} (expected SHA-256 {pin['sha256']})"
        )

    url = pin["url"]
    if not url.startswith("https://"):
        raise SystemExit(f"Refusing non-HTTPS URL: {url}")

    pkg_cache.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pkg_cache.with_suffix(".part")
    print(f"Downloading {url} ({pin['size_bytes'] / (1024 * 1024):.1f} MiB) ...")
    req = urllib.request.Request(url, headers={"User-Agent": "baandi-setup-lammps"})
    h = hashlib.sha256()
    nbytes = 0
    with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as dst:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            dst.write(chunk)
            h.update(chunk)
            nbytes += len(chunk)
    got_sha = h.hexdigest()
    if got_sha != pin["sha256"] or nbytes != pin["size_bytes"]:
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(
            f"Checksum/size mismatch for {pin['filename']}: "
            f"expected sha256={pin['sha256']} size={pin['size_bytes']}, "
            f"got sha256={got_sha} size={nbytes}"
        )
    tmp_path.replace(pkg_cache)
    print(f"SHA-256 verified: {got_sha}")
    return pkg_cache


def build_shared_library(tarball: Path, pin: dict, pin_dir: Path, jobs: int) -> Path:
    make_bin = shutil.which("make")
    if not make_bin:
        raise SystemExit("`make` is required to build liblammps from the pinned source tarball.")

    is_macos = pin["platform"].startswith("osx-")
    is_mpi = pin["mpi_mode"] == "mpi"
    machine = "mpi" if is_mpi else "serial"
    if is_mpi:
        cxx = shutil.which("mpicxx")
        if not cxx:
            raise SystemExit("`mpicxx` is required for `--mode mpi`.")
    else:
        cxx = shutil.which("clang++") if is_macos else (shutil.which("g++") or shutil.which("clang++"))
        if not cxx:
            raise SystemExit("A C++11 compiler (`clang++` or `g++`) is required to build liblammps.")

    with tempfile.TemporaryDirectory(prefix="baandi-lammps-build-") as tmp_root:
        tmp_path = Path(tmp_root)
        print("Extracting LAMMPS src/ tree from verified archive...")
        src_dir = None
        with tarfile.open(tarball, "r:gz") as tf:
            members = []
            for m in tf.getmembers():
                parts = Path(m.name).parts
                if len(parts) >= 2 and parts[1] in ("src", "LICENSE"):
                    if ".." in parts or Path(m.name).is_absolute():
                        continue
                    members.append(m)
                    if src_dir is None and parts[1] == "src":
                        src_dir = tmp_path / parts[0] / "src"
            tf.extractall(tmp_path, members=members)

        if src_dir is None or not src_dir.is_dir():
            raise SystemExit("Extracted LAMMPS archive is missing `src/` directory.")

        # Enable core molecular/electrostatics/rigid packages needed by DFT-CES/DFT-CES2.
        for pkg in LAMMPS_PACKAGES:
            subprocess.run([make_bin, f"yes-{pkg}"], cwd=src_dir, check=True)

        # Build MPI stubs first for serial mode (with -fPIC so it links into shared lib cleanly).
        if not is_mpi:
            stubs_dir = src_dir / "STUBS"
            subprocess.run(
                [make_bin, "clean"], cwd=stubs_dir, check=False, stdout=subprocess.DEVNULL
            )
            subprocess.run(
                [make_bin, f"CC={cxx}", "CCFLAGS=-O2 -fPIC"],
                cwd=stubs_dir,
                check=True,
            )

        out_lib = pin_dir / pin["library_relpath"]
        out_lib.parent.mkdir(parents=True, exist_ok=True)

        make_cmd = [
            make_bin,
            f"-j{jobs}",
            machine,
            "mode=shared",
            f"CC={cxx}",
            f"LINK={cxx}",
            "CCFLAGS=-O2 -std=c++17 -fPIC -Wno-deprecated-declarations",
        ]
        if is_macos:
            make_cmd.extend([
                "SHLIBFLAGS=-dynamiclib -install_name @rpath/liblammps.dylib",
                "SHFLAGS=-fPIC",
                "LIB=",
                "LINKFLAGS=-O2",
            ])
        else:
            make_cmd.extend([
                "SHLIBFLAGS=-shared -Wl,-soname,liblammps.so",
                "SHFLAGS=-fPIC",
                "LIB=-lm -ldl",
                "LINKFLAGS=-O2",
            ])

        print(f"Building self-contained liblammps ({machine}, packages={list(LAMMPS_PACKAGES)}, -j{jobs})...")
        subprocess.run(make_cmd, cwd=src_dir, check=True)

        # LAMMPS writes `liblammps_<machine>.so` even on macOS when using Makefile.serial; locate it.
        built_candidates = [
            src_dir / f"liblammps_{machine}.dylib",
            src_dir / f"liblammps_{machine}.so",
            src_dir / "liblammps.dylib",
            src_dir / "liblammps.so",
        ]
        built = next((p for p in built_candidates if p.is_file() and not p.is_symlink()), None)
        if built is None:
            raise SystemExit(
                f"Build finished but no shared library found among {[str(p) for p in built_candidates]}"
            )
        shutil.copy2(built, out_lib)
        # Preserve upstream LICENSE notice alongside the installed shared library.
        lic_src = src_dir.parent / "LICENSE"
        if lic_src.is_file():
            shutil.copy2(lic_src, pin_dir / "LICENSE")
        return out_lib


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify a self-contained pinned liblammps in BAANDI managed cache."
    )
    parser.add_argument("--mode", choices=["serial", "mpi"], default="serial")
    parser.add_argument("--platform", default=host_platform())
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--jobs", type=int, default=max(1, min(os.cpu_count() or 4, 8)))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    pin = load_pin(args.mode, args.platform)
    pin_dir = args.cache_dir / pin["id"]
    lib_path = pin_dir / pin["library_relpath"]

    print(f"LAMMPS pin      : {pin['id']} (version {pin['version']}, mpi_mode={pin['mpi_mode']})")
    print(f"License         : {pin['license']} (separate user-installed library; not bundled in BAANDI)")
    print(f"Archive SHA-256 : {pin['sha256']}")
    print(f"Cache target    : {lib_path}")

    if not args.force and verify_existing(pin, pin_dir):
        print(f"VERIFIED: {lib_path}")
        return 0
    if args.verify_only:
        print(f"MISSING OR UNVERIFIED: {lib_path}", file=sys.stderr)
        return 1

    pkg_cache = args.cache_dir / "_packages" / pin["filename"]
    tarball = download_verified_tarball(pin, pkg_cache, args.offline)

    if pin_dir.exists():
        shutil.rmtree(pin_dir)
    pin_dir.mkdir(parents=True, exist_ok=True)

    built_lib = build_shared_library(tarball, pin, pin_dir, args.jobs)
    lib_sha = sha256_file(built_lib)
    manifest = {
        "schema_version": 1,
        "id": pin["id"],
        "version": pin["version"],
        "version_code": pin["version_code"],
        "platform": pin["platform"],
        "mpi_mode": pin["mpi_mode"],
        "license": pin["license"],
        "url": pin["url"],
        "package_sha256": pin["sha256"],
        "packages": list(LAMMPS_PACKAGES),
        "library_relpath": pin["library_relpath"],
        "library_sha256": lib_sha,
        "installed_at_unix_seconds": int(time.time()),
    }
    (pin_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"INSTALLED & VERIFIED: {built_lib} (library sha256={lib_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
