#!/usr/bin/env python3 -I
"""Prepare a pinned, SHA-256-verified upstream LAMMPS shared library in the BAANDI managed cache.

ADR 0068: Execution (`baandi ces`) is strictly separated from installation (`baandi setup lammps`
or this script). Never downloads or compiles during a calculation.

Upstream LAMMPS is GPL-2.0-only; binaries are installed into the user's local cache outside the
repository and never committed or redistributed by BAANDI.

Usage:
    python3 -I scripts/fetch_lammps.py [--mode serial|mpi] [--cache-dir DIR] [--verify-only] [--offline] [--force]
"""
import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "registry" / "lammps.json"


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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def extract_conda_lib(conda_bytes: bytes, pin_dir: Path) -> None:
    """Extract `lib/*` from a `.conda` archive (zip containing `pkg-*.tar.zst`)."""
    with zipfile.ZipFile(io.BytesIO(conda_bytes)) as zf:
        pkg_names = [n for n in zf.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst")]
        if not pkg_names:
            raise SystemExit("Unexpected .conda archive layout: missing pkg-*.tar.zst")
        zst_bytes = zf.read(pkg_names[0])

    # Use system `zstd` CLI (no non-stdlib Python dependency).
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise SystemExit(
            "System `zstd` utility is required to decompress .conda archives. "
            "Install `zstd` (e.g. `brew install zstd` or `apt install zstd`) and re-run."
        )
    proc = subprocess.run(
        [zstd_bin, "-d", "-c"],
        input=zst_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"zstd decompression failed: {proc.stderr.decode(errors='replace')}")

    lib_dir = pin_dir / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.name.startswith("lib/"):
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            target = pin_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(member.linkname)
            elif member.isfile():
                src = tf.extractfile(member)
                if src is not None:
                    with target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.chmod(target, member.mode & 0o777)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare pinned liblammps in BAANDI managed cache.")
    parser.add_argument("--mode", choices=["serial", "mpi"], default="serial")
    parser.add_argument("--platform", default=host_platform())
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    pin = load_pin(args.mode, args.platform)
    pin_dir = args.cache_dir / pin["id"]
    lib_path = pin_dir / pin["library_relpath"]

    print(f"LAMMPS pin      : {pin['id']} (version {pin['version']}, mpi_mode={pin['mpi_mode']})")
    print(f"License         : {pin['license']} (separate user-installed library; not bundled in BAANDI)")
    print(f"Package SHA-256 : {pin['sha256']}")
    print(f"Cache target    : {lib_path}")

    if not args.force and verify_existing(pin, pin_dir):
        print(f"VERIFIED: {lib_path}")
        return 0
    if args.verify_only:
        print(f"MISSING OR UNVERIFIED: {lib_path}", file=sys.stderr)
        return 1

    pkg_cache = args.cache_dir / "_packages" / pin["filename"]
    if pkg_cache.is_file() and sha256_file(pkg_cache) == pin["sha256"]:
        data = pkg_cache.read_bytes()
    elif args.offline:
        raise SystemExit(
            f"Offline mode: verified package not found at {pkg_cache} (expected SHA-256 {pin['sha256']})"
        )
    else:
        url = pin["url"]
        if not url.startswith("https://"):
            raise SystemExit(f"Refusing non-HTTPS URL: {url}")
        print(f"Downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "baandi-setup-lammps"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = resp.read()
        got_sha = sha256_bytes(data)
        if got_sha != pin["sha256"] or len(data) != pin["size_bytes"]:
            raise SystemExit(
                f"Checksum/size mismatch for {pin['filename']}: "
                f"expected sha256={pin['sha256']} size={pin['size_bytes']}, "
                f"got sha256={got_sha} size={len(data)}"
            )
        pkg_cache.parent.mkdir(parents=True, exist_ok=True)
        pkg_cache.write_bytes(data)

    if pin_dir.exists():
        shutil.rmtree(pin_dir)
    pin_dir.mkdir(parents=True, exist_ok=True)
    extract_conda_lib(data, pin_dir)
    if not lib_path.exists():
        raise SystemExit(f"Extraction succeeded but expected library was not found: {lib_path}")

    lib_sha = sha256_file(lib_path)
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
        "library_relpath": pin["library_relpath"],
        "library_sha256": lib_sha,
        "installed_at_unix_seconds": int(time.time()),
    }
    (pin_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"INSTALLED & VERIFIED: {lib_path} (library sha256={lib_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
