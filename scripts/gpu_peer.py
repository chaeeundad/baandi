#!/usr/bin/env python3
"""Independent CPU vs GPU differential verifier for BAANDI GPU P1 (Section 9).

Standard library only; always run with `python3 -I scripts/gpu_peer.py ...`.

Subcommands:
  compare           Compare a CPU peer run directory against a GPU peer run
                    directory, validating physical manifest identity,
                    convergence/verification certificates, energy/density/
                    eigenvalue parity, optional forces/stress parity, optional
                    strict CPU oracle control, and anti-fraud GPU provenance /
                    kernel counters.
  check-test-log    Verify a cargo test output log had nonzero executed tests
                    and zero failures (guards against zero-test / skipped runs).
  self-test         Run built-in unit self-tests proving every anti-fraud and
                    sabotage guard fails closed (including injected zero-counter
                    rejection for every required GPU counter).

Exit codes:
  0  PASS (all gates satisfied)
  1  Usage / I/O error
  2  Scientific / numerical parity or anti-fraud gate FAIL
  3  Inconsistent / corrupt / truncated / mismatched physical manifest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

# Mode presets matching BAANDI-GPU-DESIGN.md Section 9 & docs/roadmap/gpu.md.
MODE_PRESETS: dict[str, dict[str, float]] = {
    "strict": {
        "energy_tol_ha": 1e-10,
        "component_tol_ha": 1e-7,
        "eval_occ_tol_ha": 1e-8,
        "density_scaled_l2_tol": 1e-8,
        "electron_rel_tol": 1e-12,
        "force_tol_ha_bohr": 1e-7,
        "stress_tol_ha_bohr3": 1e-8,
    },
    "standard": {
        "energy_tol_ha": 5e-9,
        "component_tol_ha": 1e-6,
        "eval_occ_tol_ha": 1e-7,
        "density_scaled_l2_tol": 1e-8,
        "electron_rel_tol": 1e-12,
        "force_tol_ha_bohr": 1e-6,
        "stress_tol_ha_bohr3": 1e-7,
    },
    "internal": {
        "energy_tol_ha": 1e-12,
        "component_tol_ha": 1e-9,
        "eval_occ_tol_ha": 1e-10,
        "density_scaled_l2_tol": 1e-8,
        "electron_rel_tol": 1e-12,
        "force_tol_ha_bohr": 1e-8,
        "stress_tol_ha_bohr3": 1e-9,
    },
}

# Locked GPU provenance & counter schema (board #337 / #338).
REQUIRED_GPU_STRING_KEYS = (
    "requested_backend",
    "actual_backend",
    "device_name",
    "device_uuid",
    "driver_version",
    "toolkit_version",
    "kernel_manifest_sha256",
)
REQUIRED_GPU_POSITIVE_INT_KEYS = (
    "memory_budget_bytes",
    "peak_device_bytes",
    "h2d_bytes",
    "h2d_calls",
    "d2h_bytes",
    "d2h_calls",
    "fft_calls",
    "h_apply_calls",
    "gemm_calls",
    "density_calls",
    "pbe_spectral_calls",
    "primary_solves",
    "verification_solves",
    "tile_width",
)
REQUIRED_GPU_NONNEG_INT_KEYS = (
    "gpu_device",
    "redo_solves",
)
OPTIONAL_GPU_KEYS = (
    "kernel_launches",
    "gpu_elapsed_ms",
    "cold_init_ms",
    "plan_build_ms",
    "cpu_substeps",
    "kept_hx_hits",
    "kept_hx_invalidations",
)
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

ENERGY_TIGHT_TERMS = ("total", "band_form", "harris_foulkes")
ENERGY_EXACT_TERMS = ("ewald", "local_zero_mode")
ENERGY_COMPONENT_TERMS = (
    "band_sum",
    "double_counting",
    "hartree",
    "kinetic",
    "local",
    "nonlocal",
    "xc",
)


class FormatError(ValueError):
    """Raised on corrupt, truncated, or NaN-containing JSON/binary inputs."""


def _reject_json_constant(token: str) -> Any:
    raise FormatError(f"non-finite JSON constant rejected: {token!r}")


def load_json_strict(path: Path) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FormatError(f"cannot read {path}: {exc}") from exc
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise FormatError(f"invalid JSON in {path}: {exc}") from exc


def is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def require_finite(value: Any, label: str) -> float:
    if not is_finite_number(value):
        raise FormatError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def scan_nonfinite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}: non-finite float {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            bad.extend(scan_nonfinite(item, f"{path}[{idx}]"))
    return bad


def load_density_dir(run_dir: Path, label: str) -> tuple[dict[str, Any], tuple[float, ...]]:
    meta_path = run_dir / "density.json"
    bin_path = run_dir / "density.bin"
    if not meta_path.is_file():
        raise FormatError(f"{label}: missing density.json at {meta_path}")
    if not bin_path.is_file():
        raise FormatError(f"{label}: missing density.bin at {bin_path}")
    meta = load_json_strict(meta_path)
    if not isinstance(meta, dict):
        raise FormatError(f"{label}: density.json top level must be an object")
    if meta.get("dtype") != "f64":
        raise FormatError(f"{label}: density.json dtype must be 'f64', got {meta.get('dtype')!r}")
    if meta.get("endianness") != "little":
        raise FormatError(
            f"{label}: density.json endianness must be 'little', got {meta.get('endianness')!r}"
        )
    grid = meta.get("fft_grid")
    if (
        not isinstance(grid, list)
        or len(grid) != 3
        or not all(is_strict_int(n) and n > 0 for n in grid)
    ):
        raise FormatError(f"{label}: invalid density.json fft_grid {grid!r}")
    n_pts = grid[0] * grid[1] * grid[2]
    raw = bin_path.read_bytes()
    expected_bytes = n_pts * 8
    if len(raw) != expected_bytes:
        raise FormatError(
            f"{label}: density.bin byte length {len(raw)} != expected {expected_bytes} for grid {grid}"
        )
    actual_sha = hashlib.sha256(raw).hexdigest()
    recorded_sha = meta.get("sha256")
    if not isinstance(recorded_sha, str) or actual_sha.lower() != recorded_sha.lower():
        raise FormatError(
            f"{label}: density.bin sha256 {actual_sha} != density.json sha256 {recorded_sha!r}"
        )
    vals = struct.unpack(f"<{n_pts}d", raw)
    for idx, v in enumerate(vals):
        if not math.isfinite(v):
            raise FormatError(f"{label}: density.bin contains non-finite value at index {idx}: {v!r}")
    return meta, vals


def check_run_completion_and_certificate(
    doc: dict[str, Any],
    label: str,
    *,
    expect_sha: str | None = None,
    expect_commit: str | None = None,
    require_verified: bool = True,
    require_reference_driver: bool = True,
) -> tuple[list[str], list[str]]:
    """Return (inconsistent_errors, gate_failures)."""
    inconsistent: list[str] = []
    failures: list[str] = []

    if not isinstance(doc, dict):
        return [f"{label}: results.json top level is not an object"], []

    nonfinite = scan_nonfinite(doc, label)
    if nonfinite:
        failures.extend(nonfinite[:10])

    run = doc.get("run")
    if not isinstance(run, dict) or run.get("completed") is not True:
        inconsistent.append(f"{label}: truncated or incomplete run (run.completed != true)")
    else:
        recorded_sha = (run.get("binary") or {}).get("sha256")
        if expect_sha is not None:
            if not isinstance(recorded_sha, str) or recorded_sha.lower() != expect_sha.lower():
                inconsistent.append(
                    f"{label}: stale binary sha256 {recorded_sha!r} != expected {expect_sha!r}"
                )
        recorded_commit = run.get("source_commit") or (doc.get("tool") or {}).get("git_commit")
        if expect_commit is not None:
            if not isinstance(recorded_commit, str) or not (
                recorded_commit.lower().startswith(expect_commit.lower())
                or expect_commit.lower().startswith(recorded_commit.lower())
            ):
                inconsistent.append(
                    f"{label}: stale source commit {recorded_commit!r} != expected {expect_commit!r}"
                )

    conv = doc.get("convergence")
    if not isinstance(conv, dict) or conv.get("converged") is not True:
        failures.append(f"{label}: SCF did not converge (convergence.converged != true)")

    scf = doc.get("scf")
    if not isinstance(scf, dict):
        inconsistent.append(f"{label}: missing scf block")
    elif require_reference_driver:
        driver = scf.get("driver")
        if driver != "reference":
            inconsistent.append(
                f"{label}: expected scf.driver == 'reference' for P1 peer, got {driver!r}"
            )
        if doc.get("gamma_real_used") is not False:
            inconsistent.append(
                f"{label}: P1 complex peer requires gamma_real_used == false, got {doc.get('gamma_real_used')!r}"
            )

    if require_verified:
        if doc.get("verified") is not True:
            failures.append(f"{label}: result is not verified (verified != true)")
        ver = doc.get("verification")
        if not isinstance(ver, dict) or ver.get("passed") is not True:
            failures.append(f"{label}: verification block missing or verification.passed != true")
        else:
            attempts = ver.get("attempts")
            if not isinstance(attempts, list) or len(attempts) == 0:
                failures.append(f"{label}: verification.attempts is missing or empty")
            elif not isinstance(attempts[-1], dict) or attempts[-1].get("passed") is not True:
                failures.append(f"{label}: final verification attempt did not pass")

    return inconsistent, failures


def check_gpu_provenance_and_counters(
    cpu_doc: dict[str, Any], gpu_doc: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """Enforce Section 9 anti-fraud guards on GPU provenance and kernel counters."""
    failures: list[str] = []
    summary: dict[str, Any] = {}

    cpu_exec = cpu_doc.get("execution")
    if isinstance(cpu_exec, dict) and cpu_exec.get("gpu") is not None:
        failures.append("cpu peer unexpectedly contains execution.gpu provenance block")

    gpu_exec = gpu_doc.get("execution")
    if not isinstance(gpu_exec, dict):
        return ["gpu peer missing execution block"], summary

    gpu = gpu_exec.get("gpu")
    if not isinstance(gpu, dict):
        return ["gpu peer missing execution.gpu provenance/counter block (possible CPU fallback)"], summary

    # Cross-check reference_scf.gpu consistency if present.
    ref_scf = gpu_doc.get("reference_scf")
    if isinstance(ref_scf, dict) and "gpu" in ref_scf and ref_scf["gpu"] != gpu:
        failures.append("gpu peer reference_scf.gpu disagrees with execution.gpu")

    for key in REQUIRED_GPU_STRING_KEYS:
        val = gpu.get(key)
        if not isinstance(val, str) or not val.strip():
            failures.append(f"gpu provenance missing or empty string key: execution.gpu.{key}")

    if gpu.get("requested_backend") != "cuda":
        failures.append(
            f"gpu peer requested_backend must be 'cuda', got {gpu.get('requested_backend')!r}"
        )
    if gpu.get("actual_backend") != "cuda":
        failures.append(
            f"CPU fallback or invalid backend: execution.gpu.actual_backend is {gpu.get('actual_backend')!r}, expected 'cuda'"
        )
    ksha = gpu.get("kernel_manifest_sha256")
    if isinstance(ksha, str) and not HEX64_RE.match(ksha):
        failures.append(
            f"gpu provenance kernel_manifest_sha256 is not a 64-char hex digest: {ksha!r}"
        )

    for key in REQUIRED_GPU_POSITIVE_INT_KEYS:
        val = gpu.get(key)
        if not is_strict_int(val):
            failures.append(f"gpu counter missing or non-integer: execution.gpu.{key}={val!r}")
        elif val <= 0:
            failures.append(
                f"anti-fraud zero/non-positive GPU counter rejected: execution.gpu.{key}={val}"
            )

    for key in REQUIRED_GPU_NONNEG_INT_KEYS:
        val = gpu.get(key)
        if not is_strict_int(val):
            failures.append(f"gpu provenance missing or non-integer: execution.gpu.{key}={val!r}")
        elif val < 0:
            failures.append(f"gpu provenance negative integer rejected: execution.gpu.{key}={val}")

    budget = gpu.get("memory_budget_bytes")
    peak = gpu.get("peak_device_bytes")
    if is_strict_int(budget) and is_strict_int(peak) and budget > 0 and peak > budget:
        failures.append(
            f"gpu peak_device_bytes ({peak}) exceeded memory_budget_bytes ({budget})"
        )

    summary = {
        k: gpu.get(k)
        for k in (
            *REQUIRED_GPU_STRING_KEYS,
            *REQUIRED_GPU_NONNEG_INT_KEYS,
            *REQUIRED_GPU_POSITIVE_INT_KEYS,
            *OPTIONAL_GPU_KEYS,
        )
        if k in gpu
    }
    return failures, summary


def _nested_close(a: Any, b: Any, tol: float = 1e-13) -> bool:
    if is_finite_number(a) and is_finite_number(b):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_nested_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_nested_close(a[k], b[k], tol) for k in a)
    return a == b


def extract_kpoints(doc: dict[str, Any], label: str) -> list[dict[str, Any]]:
    kpts = doc.get("kpoints")
    if isinstance(kpts, dict) and isinstance(kpts.get("points"), list) and kpts["points"]:
        out = []
        for idx, pt in enumerate(kpts["points"]):
            evals = ((pt.get("eigenvalues") or {}).get("ha"))
            occs = pt.get("occupations")
            bacc = pt.get("band_accuracy")
            frac = pt.get("fractional")
            weight = pt.get("weight")
            if not isinstance(evals, list) or not isinstance(occs, list):
                raise FormatError(f"{label}: kpoints.points[{idx}] missing eigenvalues.ha or occupations")
            out.append(
                {
                    "fractional": frac,
                    "weight": require_finite(weight, f"{label}.kpoints[{idx}].weight"),
                    "eigenvalues_ha": [
                        require_finite(e, f"{label}.kpoints[{idx}].eval[{b}]")
                        for b, e in enumerate(evals)
                    ],
                    "occupations": [
                        require_finite(o, f"{label}.kpoints[{idx}].occ[{b}]")
                        for b, o in enumerate(occs)
                    ],
                    "band_accuracy": bacc if isinstance(bacc, list) else [],
                }
            )
        return out
    evals = (doc.get("eigenvalues") or {}).get("ha")
    occs = doc.get("occupations")
    bacc = doc.get("band_accuracy")
    if not isinstance(evals, list) or not isinstance(occs, list):
        raise FormatError(f"{label}: missing top-level eigenvalues.ha or occupations")
    return [
        {
            "fractional": [0.0, 0.0, 0.0],
            "weight": 1.0,
            "eigenvalues_ha": [
                require_finite(e, f"{label}.eval[{b}]") for b, e in enumerate(evals)
            ],
            "occupations": [
                require_finite(o, f"{label}.occ[{b}]") for b, o in enumerate(occs)
            ],
            "band_accuracy": bacc if isinstance(bacc, list) else [],
        }
    ]


def check_physical_manifest_identity(
    cpu_doc: dict[str, Any],
    gpu_doc: dict[str, Any],
    cpu_dmeta: dict[str, Any],
    gpu_dmeta: dict[str, Any],
    frozen_manifest: dict[str, Any] | None = None,
) -> list[str]:
    """Return list of physical manifest mismatches (all fatal, exit 3)."""
    mismatches: list[str] = []

    def eq(field: str, a: Any, b: Any, tol: float | None = None) -> None:
        ok = _nested_close(a, b, tol) if tol is not None else (a == b)
        if not ok:
            mismatches.append(f"physical manifest mismatch on {field}: cpu={a!r} vs gpu={b!r}")

    eq("xc", cpu_doc.get("xc"), gpu_doc.get("xc"))
    eq("bands", cpu_doc.get("bands"), gpu_doc.get("bands"))
    eq("basis.fft_grid", (cpu_doc.get("basis") or {}).get("fft_grid"), (gpu_doc.get("basis") or {}).get("fft_grid"))
    eq("basis.n_plane_waves", (cpu_doc.get("basis") or {}).get("n_plane_waves"), (gpu_doc.get("basis") or {}).get("n_plane_waves"))
    eq("basis.n_density_g", (cpu_doc.get("basis") or {}).get("n_density_g"), (gpu_doc.get("basis") or {}).get("n_density_g"))
    eq("cutoff.ecutwfc_ry", (cpu_doc.get("cutoff") or {}).get("ecutwfc_ry"), (gpu_doc.get("cutoff") or {}).get("ecutwfc_ry"), tol=1e-14)
    eq("cell.lattice_columns_bohr", (cpu_doc.get("cell") or {}).get("lattice_columns_bohr"), (gpu_doc.get("cell") or {}).get("lattice_columns_bohr"), tol=1e-13)
    eq("cell.volume_bohr3", (cpu_doc.get("cell") or {}).get("volume_bohr3"), (gpu_doc.get("cell") or {}).get("volume_bohr3"), tol=1e-12)
    eq("atoms", cpu_doc.get("atoms"), gpu_doc.get("atoms"), tol=1e-13)
    eq("symmetry", cpu_doc.get("symmetry"), gpu_doc.get("symmetry"))
    eq("spin", cpu_doc.get("spin"), gpu_doc.get("spin"))

    # Species / UPF SHA-256 identity (ignore local filesystem path differences if SHA matches).
    def norm_species(doc: dict[str, Any]) -> list[dict[str, Any]]:
        sp = doc.get("species")
        if not isinstance(sp, list) or not sp:
            return []
        return [
            {
                "name": s.get("name"),
                "sha256": (s.get("sha256") or "").lower(),
                "z_valence": s.get("z_valence"),
                "n_projectors": s.get("n_projectors"),
                "functional": s.get("functional"),
            }
            for s in sp
            if isinstance(s, dict)
        ]

    cpu_sp = norm_species(cpu_doc)
    gpu_sp = norm_species(gpu_doc)
    if not cpu_sp:
        mismatches.append("physical manifest missing species list on cpu peer")
    eq("species (name/sha256/z_valence/n_projectors/functional)", cpu_sp, gpu_sp, tol=1e-13)

    # SCF start / threshold / mixing / seed identity.
    cpu_scf = cpu_doc.get("scf") or {}
    gpu_scf = gpu_doc.get("scf") or {}
    for key in (
        "gamma_real",
        "seed",
        "start_density",
        "start_wavefunctions",
        "standard_threshold_ha",
        "mixing",
    ):
        eq(f"scf.{key}", cpu_scf.get(key), gpu_scf.get(key), tol=1e-14)

    # K-points and occupations identity.
    cpu_k = extract_kpoints(cpu_doc, "cpu")
    gpu_k = extract_kpoints(gpu_doc, "gpu")
    if len(cpu_k) != len(gpu_k):
        mismatches.append(f"physical manifest mismatch on kpoints.count: cpu={len(cpu_k)} vs gpu={len(gpu_k)}")
    else:
        for idx, (pk, qk) in enumerate(zip(cpu_k, gpu_k)):
            eq(f"kpoints[{idx}].fractional", pk["fractional"], qk["fractional"], tol=1e-13)
            eq(f"kpoints[{idx}].weight", pk["weight"], qk["weight"], tol=1e-13)
            eq(f"kpoints[{idx}].occupations", pk["occupations"], qk["occupations"], tol=1e-13)

    # Density metadata identity.
    eq("density.fft_grid", cpu_dmeta.get("fft_grid"), gpu_dmeta.get("fft_grid"))
    eq("density.volume_bohr3", cpu_dmeta.get("volume_bohr3"), gpu_dmeta.get("volume_bohr3"), tol=1e-12)
    eq(
        "density.expected_electrons",
        (cpu_dmeta.get("normalization") or {}).get("expected_electrons"),
        (gpu_dmeta.get("normalization") or {}).get("expected_electrons"),
        tol=1e-13,
    )
    if cpu_dmeta.get("fft_grid") != (cpu_doc.get("basis") or {}).get("fft_grid"):
        mismatches.append("cpu density.json fft_grid disagrees with results.json basis.fft_grid")

    # Optional frozen manifest cross-check.
    if frozen_manifest is not None:
        if "fft_grid" in frozen_manifest:
            eq("frozen_manifest.fft_grid", (cpu_doc.get("basis") or {}).get("fft_grid"), frozen_manifest["fft_grid"])
        if "n_plane_waves" in frozen_manifest:
            eq("frozen_manifest.n_plane_waves", (cpu_doc.get("basis") or {}).get("n_plane_waves"), frozen_manifest["n_plane_waves"])
        if "n_density_g" in frozen_manifest:
            eq("frozen_manifest.n_density_g", (cpu_doc.get("basis") or {}).get("n_density_g"), frozen_manifest["n_density_g"])
        if "bands" in frozen_manifest:
            eq("frozen_manifest.bands", cpu_doc.get("bands"), frozen_manifest["bands"])
        if "k_count" in frozen_manifest:
            eq("frozen_manifest.k_count", len(cpu_k), frozen_manifest["k_count"])
        if "species_sha256" in frozen_manifest:
            actual_shas = {s["name"]: s["sha256"] for s in cpu_sp}
            expected_shas = {k: v.lower() for k, v in frozen_manifest["species_sha256"].items()}
            eq("frozen_manifest.species_sha256", actual_shas, expected_shas)

    return mismatches


def degeneracy_clusters(evals: list[float], gap_ha: float = 1e-6) -> list[list[int]]:
    """Group sorted band indices into near-degenerate clusters (gap <= gap_ha)."""
    if not evals:
        return []
    clusters: list[list[int]] = [[0]]
    for idx in range(1, len(evals)):
        if abs(evals[idx] - evals[idx - 1]) <= gap_ha:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def compare_eigenvalues(
    cpu_k: list[dict[str, Any]],
    gpu_k: list[dict[str, Any]],
    eval_occ_tol_ha: float,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    max_occ_diff = 0.0
    max_occ_cluster_mean_diff = 0.0
    max_all_diff = 0.0
    max_gpu_occ_residual = 0.0
    max_cpu_occ_residual = 0.0
    per_k_report: list[dict[str, Any]] = []

    for k_idx, (pk, qk) in enumerate(zip(cpu_k, gpu_k)):
        ce = pk["eigenvalues_ha"]
        ge = qk["eigenvalues_ha"]
        occs = pk["occupations"]
        if len(ce) != len(ge):
            failures.append(f"k={k_idx}: eigenvalue band count mismatch cpu={len(ce)} gpu={len(ge)}")
            continue
        occ_indices = [i for i, o in enumerate(occs) if o > 0.0]
        all_diffs = [abs(a - b) for a, b in zip(ce, ge)]
        occ_diffs = [abs(ce[i] - ge[i]) for i in occ_indices]
        k_max_all = max(all_diffs, default=0.0)
        k_max_occ = max(occ_diffs, default=0.0)
        max_all_diff = max(max_all_diff, k_max_all)
        max_occ_diff = max(max_occ_diff, k_max_occ)

        # Degeneracy-aware occupied cluster check: compare sorted cluster values and means.
        occ_ce = [ce[i] for i in occ_indices]
        occ_ge = [ge[i] for i in occ_indices]
        clusters = degeneracy_clusters(occ_ce)
        cluster_reports = []
        k_cluster_mean_max = 0.0
        for cl in clusters:
            c_vals = sorted(occ_ce[i] for i in cl)
            g_vals = sorted(occ_ge[i] for i in cl)
            c_mean = math.fsum(c_vals) / len(c_vals)
            g_mean = math.fsum(g_vals) / len(g_vals)
            mean_diff = abs(c_mean - g_mean)
            max_member_diff = max(abs(a - b) for a, b in zip(c_vals, g_vals))
            k_cluster_mean_max = max(k_cluster_mean_max, mean_diff)
            cluster_reports.append(
                {
                    "bands": [occ_indices[i] for i in cl],
                    "multiplicity": len(cl),
                    "mean_diff_ha": mean_diff,
                    "max_sorted_diff_ha": max_member_diff,
                }
            )
        max_occ_cluster_mean_diff = max(max_occ_cluster_mean_diff, k_cluster_mean_max)

        # Residuals check for occupied bands.
        for side_label, bacc in (("cpu", pk["band_accuracy"]), ("gpu", qk["band_accuracy"])):
            for i in occ_indices:
                if i < len(bacc) and isinstance(bacc[i], dict):
                    if bacc[i].get("converged") is not True:
                        failures.append(
                            f"{side_label} k={k_idx} occupied band {i} not converged"
                        )
                    res = require_finite(
                        bacc[i].get("residual_ha"), f"{side_label}.k[{k_idx}].band[{i}].residual_ha"
                    )
                    if side_label == "cpu":
                        max_cpu_occ_residual = max(max_cpu_occ_residual, res)
                    else:
                        max_gpu_occ_residual = max(max_gpu_occ_residual, res)

        per_k_report.append(
            {
                "k_index": k_idx,
                "weight": pk["weight"],
                "occupied_bands": len(occ_indices),
                "max_occ_diff_ha": k_max_occ,
                "max_occ_cluster_mean_diff_ha": k_cluster_mean_max,
                "max_all_diff_ha": k_max_all,
                "occupied_clusters": cluster_reports,
            }
        )

    if max_occ_diff > eval_occ_tol_ha:
        failures.append(
            f"occupied eigenvalue max diff {max_occ_diff:.3e} Ha > tol {eval_occ_tol_ha:.3e} Ha"
        )

    report = {
        "units": "Ha",
        "max_occ_diff_ha": max_occ_diff,
        "max_occ_cluster_mean_diff_ha": max_occ_cluster_mean_diff,
        "max_all_diff_ha": max_all_diff,
        "occ_within_1e10_diagnostic": max_occ_diff <= 1e-10,
        "max_cpu_occ_residual_ha": max_cpu_occ_residual,
        "max_gpu_occ_residual_ha": max_gpu_occ_residual,
        "per_k": per_k_report,
    }
    return report, failures


def compare_energies(
    cpu_doc: dict[str, Any],
    gpu_doc: dict[str, Any],
    energy_tol_ha: float,
    component_tol_ha: float,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    cpu_e_tot = require_finite((cpu_doc.get("total_energy") or {}).get("ha"), "cpu.total_energy.ha")
    gpu_e_tot = require_finite((gpu_doc.get("total_energy") or {}).get("ha"), "gpu.total_energy.ha")
    total_diff = abs(gpu_e_tot - cpu_e_tot)
    if total_diff > energy_tol_ha:
        failures.append(
            f"total_energy.ha diff {total_diff:.3e} Ha > tol {energy_tol_ha:.3e} Ha"
        )

    cpu_terms = cpu_doc.get("energies")
    gpu_terms = gpu_doc.get("energies")
    if not isinstance(cpu_terms, dict) or not isinstance(gpu_terms, dict):
        failures.append("missing energies decomposition object on cpu or gpu peer")
        return {"total_energy_ha": {"cpu": cpu_e_tot, "gpu": gpu_e_tot, "abs_diff": total_diff}}, failures

    def term_ha(obj: dict[str, Any], key: str, label: str) -> float | None:
        val = obj.get(key)
        if val is None:
            return None
        if isinstance(val, dict) and "ha" in val:
            return require_finite(val["ha"], f"{label}.energies.{key}.ha")
        return require_finite(val, f"{label}.energies.{key}")

    term_report: dict[str, Any] = {}
    for key in (*ENERGY_TIGHT_TERMS, *ENERGY_EXACT_TERMS, *ENERGY_COMPONENT_TERMS):
        cv = term_ha(cpu_terms, key, "cpu")
        gv = term_ha(gpu_terms, key, "gpu")
        if (cv is None) != (gv is None):
            failures.append(f"energy term {key} presence mismatch: cpu={cv} gpu={gv}")
            continue
        if cv is None or gv is None:
            continue
        diff = abs(gv - cv)
        if key in ENERGY_EXACT_TERMS:
            tol = 1e-12
        elif key in ENERGY_TIGHT_TERMS:
            tol = max(energy_tol_ha, 1e-10)
        else:
            tol = component_tol_ha
        term_report[key] = {"cpu_ha": cv, "gpu_ha": gv, "abs_diff_ha": diff, "tol_ha": tol}
        if diff > tol:
            failures.append(f"energy term {key} diff {diff:.3e} Ha > tol {tol:.3e} Ha")

    # NLCC energy terms if present.
    cpu_nlcc = cpu_terms.get("nlcc")
    gpu_nlcc = gpu_terms.get("nlcc")
    nlcc_report: dict[str, Any] | None = None
    if (cpu_nlcc is None) != (gpu_nlcc is None):
        failures.append("NLCC presence mismatch between CPU and GPU energies.nlcc")
    elif isinstance(cpu_nlcc, dict) and isinstance(gpu_nlcc, dict):
        nlcc_report = {}
        for key, tol in (
            ("core_electrons", 1e-12),
            ("core_potential_integral_ha", component_tol_ha),
            ("valence_potential_integral_ha", component_tol_ha),
        ):
            cv = require_finite(cpu_nlcc.get(key), f"cpu.energies.nlcc.{key}")
            gv = require_finite(gpu_nlcc.get(key), f"gpu.energies.nlcc.{key}")
            diff = abs(gv - cv)
            nlcc_report[key] = {"cpu": cv, "gpu": gv, "abs_diff": diff, "tol": tol}
            if diff > tol:
                failures.append(f"NLCC {key} diff {diff:.3e} > tol {tol:.3e}")

    report = {
        "units": "Ha",
        "total_energy_ha": {
            "cpu": cpu_e_tot,
            "gpu": gpu_e_tot,
            "abs_diff": total_diff,
            "tol_ha": energy_tol_ha,
            "within_internal_1e12": total_diff <= 1e-12,
            "within_strict_1e10": total_diff <= 1e-10,
            "within_standard_5e9": total_diff <= 5e-9,
        },
        "terms": term_report,
        "nlcc": nlcc_report,
    }
    return report, failures


def compare_density(
    cpu_meta: dict[str, Any],
    cpu_vals: tuple[float, ...],
    gpu_meta: dict[str, Any],
    gpu_vals: tuple[float, ...],
    scaled_l2_tol: float,
    electron_rel_tol: float,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    n_pts = len(cpu_vals)
    if n_pts != len(gpu_vals) or n_pts == 0:
        return {}, [f"density array length mismatch or empty: cpu={n_pts} gpu={len(gpu_vals)}"]

    omega = require_finite(cpu_meta.get("volume_bohr3"), "cpu.density.volume_bohr3")
    if omega <= 0.0:
        return {}, [f"invalid non-positive cell volume {omega}"]
    expected_e = require_finite(
        (cpu_meta.get("normalization") or {}).get("expected_electrons"),
        "cpu.density.expected_electrons",
    )
    if expected_e <= 0.0:
        return {}, [f"invalid non-positive expected_electrons {expected_e}"]

    dvol = omega / n_pts
    cpu_int = dvol * math.fsum(cpu_vals)
    gpu_int = dvol * math.fsum(gpu_vals)
    cpu_e_rel = abs(cpu_int - expected_e) / expected_e
    gpu_e_rel = abs(gpu_int - expected_e) / expected_e
    peer_e_rel = abs(gpu_int - cpu_int) / expected_e

    if cpu_e_rel > electron_rel_tol:
        failures.append(f"cpu electron count rel err {cpu_e_rel:.3e} > tol {electron_rel_tol:.3e}")
    if gpu_e_rel > electron_rel_tol:
        failures.append(f"gpu electron count rel err {gpu_e_rel:.3e} > tol {electron_rel_tol:.3e}")
    if peer_e_rel > electron_rel_tol:
        failures.append(
            f"gpu vs cpu electron count rel diff {peer_e_rel:.3e} > tol {electron_rel_tol:.3e}"
        )

    sq_diff = math.fsum((a - b) ** 2 for a, b in zip(gpu_vals, cpu_vals))
    l2 = math.sqrt(dvol * sq_diff)
    scaled_l2 = math.sqrt(omega) * l2
    max_abs = max(abs(a - b) for a, b in zip(gpu_vals, cpu_vals))

    if scaled_l2 > scaled_l2_tol:
        failures.append(
            f"density sqrt(Omega)*L2 {scaled_l2:.3e} > tol {scaled_l2_tol:.3e}"
        )

    report = {
        "units_max_abs": "e/Bohr^3",
        "units_l2": "e/Bohr^(3/2)",
        "units_scaled_l2": "e (dimensionless repo sqrt(Omega)*L2 convention)",
        "grid": cpu_meta["fft_grid"],
        "n_points": n_pts,
        "volume_bohr3": omega,
        "expected_electrons": expected_e,
        "cpu_integral_electrons": cpu_int,
        "gpu_integral_electrons": gpu_int,
        "cpu_electron_rel_error": cpu_e_rel,
        "gpu_electron_rel_error": gpu_e_rel,
        "peer_electron_rel_diff": peer_e_rel,
        "l2": l2,
        "sqrt_omega_l2": scaled_l2,
        "scaled_l2_tol": scaled_l2_tol,
        "max_abs_e_per_bohr3": max_abs,
        "cpu_sha256": cpu_meta.get("sha256"),
        "gpu_sha256": gpu_meta.get("sha256"),
        "bitwise_identical": cpu_meta.get("sha256") == gpu_meta.get("sha256"),
    }
    return report, failures


def compare_history_and_verification(
    cpu_doc: dict[str, Any], gpu_doc: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    diagnostics: list[str] = []
    cpu_conv = cpu_doc.get("convergence") or {}
    gpu_conv = gpu_doc.get("convergence") or {}
    cpu_iters = cpu_conv.get("iterations")
    gpu_iters = gpu_conv.get("iterations")
    if cpu_iters != gpu_iters:
        diagnostics.append(
            f"SCF iteration count differs: cpu={cpu_iters} vs gpu={gpu_iters} (requires diagnosis per Section 9)"
        )

    cpu_ver = cpu_doc.get("verification") or {}
    gpu_ver = gpu_doc.get("verification") or {}
    cpu_att = cpu_ver.get("attempts") or []
    gpu_att = gpu_ver.get("attempts") or []
    cpu_last_ver = cpu_att[-1] if cpu_att else {}
    gpu_last_ver = gpu_att[-1] if gpu_att else {}

    def final_descf(doc: dict[str, Any]) -> float | None:
        rows = (doc.get("reference_scf") or {}).get("iterations")
        if isinstance(rows, list) and rows and isinstance(rows[-1], dict):
            val = rows[-1].get("descf_ha")
            if is_finite_number(val):
                return float(val)
        return None

    report = {
        "cpu_iterations": cpu_iters,
        "gpu_iterations": gpu_iters,
        "iterations_match": cpu_iters == gpu_iters,
        "cpu_final_density_residual": (cpu_conv.get("last_iteration") or {}).get("density_residual"),
        "gpu_final_density_residual": (gpu_conv.get("last_iteration") or {}).get("density_residual"),
        "cpu_final_descf_ha": final_descf(cpu_doc),
        "gpu_final_descf_ha": final_descf(gpu_doc),
        "cpu_verification_attempts": len(cpu_att),
        "gpu_verification_attempts": len(gpu_att),
        "cpu_verification_coulomb_error_ha": cpu_last_ver.get("coulomb_error_ha"),
        "gpu_verification_coulomb_error_ha": gpu_last_ver.get("coulomb_error_ha"),
        "cpu_work": cpu_doc.get("work"),
        "gpu_work": gpu_doc.get("work"),
        "diagnostics": diagnostics,
    }
    return report, diagnostics


def compare_forces(
    cpu_doc: dict[str, Any], gpu_doc: dict[str, Any], tol_ha_bohr: float
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    cf = (cpu_doc.get("forces") or {}).get("values")
    gf = (gpu_doc.get("forces") or {}).get("values")
    if not isinstance(cf, list) or not isinstance(gf, list) or len(cf) != len(gf) or not cf:
        return {}, ["forces missing or atom count mismatch when --compare-forces enabled"]
    max_diff = 0.0
    for a_idx, (ca, ga) in enumerate(zip(cf, gf)):
        if len(ca) != 3 or len(ga) != 3:
            failures.append(f"forces atom {a_idx} does not have 3 components")
            continue
        for c_idx in range(3):
            cv = require_finite(ca[c_idx], f"cpu.forces[{a_idx}][{c_idx}]")
            gv = require_finite(ga[c_idx], f"gpu.forces[{a_idx}][{c_idx}]")
            max_diff = max(max_diff, abs(gv - cv))
    if max_diff > tol_ha_bohr:
        failures.append(f"forces max component diff {max_diff:.3e} Ha/Bohr > tol {tol_ha_bohr:.3e}")
    return {
        "units": "Ha/Bohr",
        "atoms": len(cf),
        "max_component_diff_ha_bohr": max_diff,
        "tol_ha_bohr": tol_ha_bohr,
    }, failures


def compare_stress(
    cpu_doc: dict[str, Any], gpu_doc: dict[str, Any], tol_ha_bohr3: float
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    cs = (cpu_doc.get("stress") or {}).get("values")
    gs = (gpu_doc.get("stress") or {}).get("values")
    if not isinstance(cs, list) or not isinstance(gs, list) or len(cs) != 3 or len(gs) != 3:
        return {}, ["stress 3x3 tensor missing when --compare-stress enabled"]
    max_diff = 0.0
    for i in range(3):
        for j in range(3):
            cv = require_finite(cs[i][j], f"cpu.stress[{i}][{j}]")
            gv = require_finite(gs[i][j], f"gpu.stress[{i}][{j}]")
            max_diff = max(max_diff, abs(gv - cv))
    cp = require_finite((cpu_doc.get("stress") or {}).get("pressure_ha_bohr3"), "cpu.stress.pressure")
    gp = require_finite((gpu_doc.get("stress") or {}).get("pressure_ha_bohr3"), "gpu.stress.pressure")
    p_diff = abs(gp - cp)
    if max_diff > tol_ha_bohr3:
        failures.append(f"stress max component diff {max_diff:.3e} Ha/Bohr^3 > tol {tol_ha_bohr3:.3e}")
    return {
        "units": "Ha/Bohr^3",
        "max_component_diff_ha_bohr3": max_diff,
        "pressure_diff_ha_bohr3": p_diff,
        "tol_ha_bohr3": tol_ha_bohr3,
    }, failures


def check_cargo_test_log(text: str) -> tuple[bool, dict[str, Any], list[str]]:
    """Verify cargo test output ran at least one test and had zero failures."""
    pattern = re.compile(
        r"test result:\s+(ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
    )
    matches = pattern.findall(text)
    failures: list[str] = []
    if not matches:
        return False, {"suites": 0, "passed": 0, "failed": 0, "ignored": 0}, [
            "no 'test result:' summary line found in cargo test log"
        ]
    total_passed = sum(int(m[1]) for m in matches)
    total_failed = sum(int(m[2]) for m in matches)
    total_ignored = sum(int(m[3]) for m in matches)
    any_failed_status = any(m[0] != "ok" for m in matches)
    if total_failed > 0 or any_failed_status:
        failures.append(f"cargo test reported failures: failed={total_failed}")
    if total_passed == 0:
        failures.append(
            f"anti-fraud zero-test guard triggered: 0 tests executed/passed (ignored={total_ignored})"
        )
    summary = {
        "suites": len(matches),
        "passed": total_passed,
        "failed": total_failed,
        "ignored": total_ignored,
    }
    return len(failures) == 0, summary, failures


def compare_peers(
    cpu_dir: Path,
    gpu_dir: Path,
    *,
    mode: str = "strict",
    tolerances: dict[str, float] | None = None,
    oracle_dir: Path | None = None,
    frozen_manifest: dict[str, Any] | None = None,
    expect_cpu_sha: str | None = None,
    expect_gpu_sha: str | None = None,
    expect_commit: str | None = None,
    cpu_exit_code: int = 0,
    gpu_exit_code: int = 0,
    compare_forces_flag: bool = False,
    compare_stress_flag: bool = False,
    test_log_path: Path | None = None,
) -> dict[str, Any]:
    tols = dict(MODE_PRESETS[mode])
    if tolerances:
        tols.update(tolerances)

    inconsistent: list[str] = []
    failures: list[str] = []

    if cpu_exit_code != 0:
        failures.append(f"unchecked/nonzero CPU peer exit code: {cpu_exit_code}")
    if gpu_exit_code != 0:
        failures.append(f"unchecked/nonzero GPU peer exit code: {gpu_exit_code}")

    test_log_report: dict[str, Any] | None = None
    if test_log_path is not None:
        try:
            ok_log, test_log_report, log_fails = check_cargo_test_log(
                test_log_path.read_text(encoding="utf-8", errors="replace")
            )
            if not ok_log:
                failures.extend(log_fails)
        except OSError as exc:
            inconsistent.append(f"cannot read test log {test_log_path}: {exc}")

    cpu_results_path = cpu_dir / "results.json"
    gpu_results_path = gpu_dir / "results.json"
    cpu_doc = load_json_strict(cpu_results_path)
    gpu_doc = load_json_strict(gpu_results_path)
    cpu_dmeta, cpu_dvals = load_density_dir(cpu_dir, "cpu")
    gpu_dmeta, gpu_dvals = load_density_dir(gpu_dir, "gpu")

    c_inc, c_fail = check_run_completion_and_certificate(
        cpu_doc,
        "cpu",
        expect_sha=expect_cpu_sha,
        expect_commit=expect_commit,
    )
    g_inc, g_fail = check_run_completion_and_certificate(
        gpu_doc,
        "gpu",
        expect_sha=expect_gpu_sha,
        expect_commit=expect_commit,
    )
    inconsistent.extend(c_inc + g_inc)
    failures.extend(c_fail + g_fail)

    mismatches = check_physical_manifest_identity(
        cpu_doc, gpu_doc, cpu_dmeta, gpu_dmeta, frozen_manifest=frozen_manifest
    )
    inconsistent.extend(mismatches)

    gpu_prov_fails, gpu_prov_summary = check_gpu_provenance_and_counters(cpu_doc, gpu_doc)
    failures.extend(gpu_prov_fails)

    energy_report, energy_fails = compare_energies(
        cpu_doc, gpu_doc, tols["energy_tol_ha"], tols["component_tol_ha"]
    )
    failures.extend(energy_fails)

    density_report, density_fails = compare_density(
        cpu_dmeta,
        cpu_dvals,
        gpu_dmeta,
        gpu_dvals,
        tols["density_scaled_l2_tol"],
        tols["electron_rel_tol"],
    )
    failures.extend(density_fails)

    cpu_k = extract_kpoints(cpu_doc, "cpu")
    gpu_k = extract_kpoints(gpu_doc, "gpu")
    eval_report, eval_fails = compare_eigenvalues(cpu_k, gpu_k, tols["eval_occ_tol_ha"])
    failures.extend(eval_fails)

    hist_report, hist_diags = compare_history_and_verification(cpu_doc, gpu_doc)

    forces_report = None
    if compare_forces_flag:
        forces_report, f_fails = compare_forces(cpu_doc, gpu_doc, tols["force_tol_ha_bohr"])
        failures.extend(f_fails)

    stress_report = None
    if compare_stress_flag:
        stress_report, s_fails = compare_stress(cpu_doc, gpu_doc, tols["stress_tol_ha_bohr3"])
        failures.extend(s_fails)

    oracle_report = None
    if oracle_dir is not None:
        odoc = load_json_strict(oracle_dir / "results.json")
        o_inc, o_fail = check_run_completion_and_certificate(
            odoc,
            "strict_oracle",
            expect_sha=expect_cpu_sha,
            expect_commit=expect_commit,
            require_verified=False,
            require_reference_driver=False,
        )
        inconsistent.extend(o_inc)
        failures.extend(o_fail)
        if (odoc.get("scf") or {}).get("driver") != "strict_oracle":
            inconsistent.append(
                f"oracle_dir does not record scf.driver=='strict_oracle': {(odoc.get('scf') or {}).get('driver')!r}"
            )
        oe = require_finite((odoc.get("total_energy") or {}).get("ha"), "oracle.total_energy.ha")
        ce = energy_report["total_energy_ha"]["cpu"]
        ge = energy_report["total_energy_ha"]["gpu"]
        oracle_report = {
            "oracle_dir": str(oracle_dir),
            "oracle_driver": (odoc.get("scf") or {}).get("driver"),
            "oracle_total_energy_ha": oe,
            "cpu_vs_oracle_ha": abs(ce - oe),
            "gpu_vs_oracle_ha": abs(ge - oe),
        }

    exit_code = 3 if inconsistent else (2 if failures else 0)
    return {
        "schema_version": 1,
        "mode": mode,
        "passed": exit_code == 0,
        "exit_code": exit_code,
        "sources": {
            "cpu_dir": str(cpu_dir),
            "gpu_dir": str(gpu_dir),
            "cpu_binary_sha256": ((cpu_doc.get("run") or {}).get("binary") or {}).get("sha256"),
            "gpu_binary_sha256": ((gpu_doc.get("run") or {}).get("binary") or {}).get("sha256"),
            "cpu_source_commit": (cpu_doc.get("run") or {}).get("source_commit"),
            "gpu_source_commit": (gpu_doc.get("run") or {}).get("source_commit"),
        },
        "tolerances": tols,
        "gpu_provenance": gpu_prov_summary,
        "energy": energy_report,
        "density": density_report,
        "eigenvalues": eval_report,
        "history_and_verification": hist_report,
        "forces": forces_report,
        "stress": stress_report,
        "strict_oracle": oracle_report,
        "test_log": test_log_report,
        "inconsistent_errors": inconsistent,
        "failures": failures,
        "diagnostics": hist_diags,
    }


def render_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report["passed"] else "FAIL"
    e = report["energy"]["total_energy_ha"]
    d = report["density"]
    ev = report["eigenvalues"]
    g = report["gpu_provenance"]
    lines = [
        f"# BAANDI GPU P1 Peer Comparison — {verdict} (`{report['mode']}`)",
        "",
        "| Metric | Value | Limit | Units |",
        "| --- | ---: | ---: | --- |",
        f"| `|ΔE_total|` | {e['abs_diff']:.3e} | {e['tol_ha']:.3e} | Ha |",
        f"| `sqrt(Ω) * L2(Δρ)` | {d.get('sqrt_omega_l2', float('nan')):.3e} | {d.get('scaled_l2_tol', float('nan')):.3e} | e |",
        f"| `max |Δρ|` | {d.get('max_abs_e_per_bohr3', float('nan')):.3e} | diagnostic | e/Bohr³ |",
        f"| `rel |ΔN_e|` (GPU) | {d.get('gpu_electron_rel_error', float('nan')):.3e} | {report['tolerances']['electron_rel_tol']:.3e} | dimensionless |",
        f"| `max |Δε_occ|` | {ev['max_occ_diff_ha']:.3e} | {report['tolerances']['eval_occ_tol_ha']:.3e} | Ha |",
        f"| GPU `fft_calls` / `h_apply_calls` / `gemm_calls` | {g.get('fft_calls')} / {g.get('h_apply_calls')} / {g.get('gemm_calls')} | > 0 | calls |",
        f"| GPU `density_calls` / `pbe_spectral_calls` | {g.get('density_calls')} / {g.get('pbe_spectral_calls')} | > 0 | calls |",
        f"| GPU `primary_solves` / `redo_solves` / `verification_solves` | {g.get('primary_solves')} / {g.get('redo_solves')} / {g.get('verification_solves')} | >0 / >=0 / >0 | solves |",
        "",
    ]
    if report["inconsistent_errors"]:
        lines.append("## Inconsistent Manifest / Input Errors")
        lines.extend(f"- {msg}" for msg in report["inconsistent_errors"])
        lines.append("")
    if report["failures"]:
        lines.append("## Gate Failures")
        lines.extend(f"- {msg}" for msg in report["failures"])
        lines.append("")
    if report["diagnostics"]:
        lines.append("## Diagnostics")
        lines.extend(f"- {msg}" for msg in report["diagnostics"])
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in Anti-Fraud & Sabotage Self-Tests
# ---------------------------------------------------------------------------

def _make_synthetic_peer(
    target_dir: Path,
    *,
    is_gpu: bool,
    energy_offset: float = 0.0,
    density_offset: float = 0.0,
    eval_offset: float = 0.0,
    gpu_override: dict[str, Any] | None = None,
    doc_override: dict[str, Any] | None = None,
    with_derivatives: bool = False,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    grid = [4, 4, 4]
    n_pts = 64
    omega = 64.0
    # Uniform density = 8.0 / 64.0 = 0.125 e/Bohr^3 -> integral = 8.0 e.
    # Zero-mean perturbation keeps electron integral exact while changing L2.
    rho = [0.125 + (density_offset if i % 2 == 0 else -density_offset) for i in range(n_pts)]
    raw_bin = struct.pack(f"<{n_pts}d", *rho)
    (target_dir / "density.bin").write_bytes(raw_bin)
    d_sha = hashlib.sha256(raw_bin).hexdigest()
    d_meta = {
        "schema_version": 1,
        "dtype": "f64",
        "endianness": "little",
        "fft_grid": grid,
        "ordering": "C: (i*n2+j)*n3+k; k fastest",
        "units": "electrons per Bohr^3",
        "volume_bohr3": omega,
        "normalization": {
            "expected_electrons": 8.0,
            "integral_electrons": (omega / n_pts) * math.fsum(rho),
        },
        "sha256": d_sha,
    }
    (target_dir / "density.json").write_text(json.dumps(d_meta, indent=2), encoding="utf-8")

    gpu_block = {
        "requested_backend": "cuda",
        "actual_backend": "cuda",
        "device_name": "NVIDIA H200",
        "device_uuid": "GPU-00000000-0000-0000-0000-000000000000",
        "gpu_device": 0,
        "driver_version": "580.126.20",
        "toolkit_version": "13.0.88",
        "kernel_manifest_sha256": "a" * 64,
        "memory_budget_bytes": 1_000_000_000,
        "peak_device_bytes": 128_000_000,
        "h2d_bytes": 1_048_576,
        "h2d_calls": 12,
        "d2h_bytes": 524_288,
        "d2h_calls": 12,
        "fft_calls": 96,
        "h_apply_calls": 48,
        "gemm_calls": 64,
        "density_calls": 9,
        "pbe_spectral_calls": 9,
        "primary_solves": 8,
        "redo_solves": 0,
        "verification_solves": 1,
        "tile_width": 4,
    }
    if gpu_override:
        gpu_block.update(gpu_override)

    e_tot = -7.83568015120039 + energy_offset
    doc: dict[str, Any] = {
        "schema_version": 1,
        "xc": "pbe",
        "bands": 8,
        "gamma_real_used": False,
        "verified": True,
        "atoms": [
            {"species": "Si", "fractional": [0.0, 0.0, 0.0]},
            {"species": "Si", "fractional": [0.25, 0.25, 0.25]},
        ],
        "species": [
            {
                "name": "Si",
                "sha256": "39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282",
                "z_valence": 4.0,
                "n_projectors": 6,
                "functional": "PBE",
            }
        ],
        "cell": {
            "lattice_columns_bohr": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            "volume_bohr3": omega,
        },
        "cutoff": {"ecutwfc_ry": 40.0, "ecutwfc_ha": 20.0},
        "basis": {"fft_grid": grid, "n_plane_waves": 128, "n_density_g": 512},
        "scf": {
            "driver": "reference",
            "gamma_real": "off",
            "seed": 2026,
            "start_density": "atomic",
            "start_wavefunctions": "atomic",
            "standard_threshold_ha": 1e-10,
            "mixing": {"method": "broyden", "beta": 0.7, "history": 8},
        },
        "run": {
            "completed": True,
            "source_commit": "44e9f97717e54e0b7a0c99c6e4157e30cdfbf611",
            "binary": {"sha256": ("1" * 64) if not is_gpu else ("2" * 64)},
        },
        "execution": {
            "backend": {"linear_algebra": "pure", "mpi_feature": False, "ranks": 1, "threads": 1},
            **({"gpu": copy.deepcopy(gpu_block)} if is_gpu else {}),
        },
        "reference_scf": {
            "iterations": [{"iteration": 8, "descf_ha": -1.0e-13}],
            **({"gpu": copy.deepcopy(gpu_block)} if is_gpu else {}),
        },
        "convergence": {
            "converged": True,
            "iterations": 8,
            "last_iteration": {"density_residual": 1e-7},
        },
        "verification": {
            "passed": True,
            "attempts": [{"passed": True, "coulomb_error_ha": 1.3e-13, "h_columns": 32}],
        },
        "work": {"certificate_solves": 1, "davidson_steps": 40, "h_vectors": 160},
        "total_energy": {"ha": e_tot, "ry": 2.0 * e_tot},
        "energies": {
            "total": {"ha": e_tot},
            "band_form": {"ha": e_tot},
            "harris_foulkes": {"ha": e_tot},
            "ewald": {"ha": -8.399471866509632},
            "local_zero_mode": {"ha": 0.5534360874630857},
            "band_sum": {"ha": 1.232},
            "double_counting": {"ha": -1.723},
            "hartree": {"ha": 0.844},
            "kinetic": {"ha": 4.101},
            "local": {"ha": -2.156},
            "nonlocal": {"ha": 1.010},
            "xc": {"ha": -3.235},
            "nlcc": {
                "core_electrons": 1.4482828670400307,
                "core_potential_integral_ha": -0.7959373,
                "valence_potential_integral_ha": -3.4112537,
            },
        },
        "eigenvalues": {
            "ha": [
                -0.20 + eval_offset,
                0.24 + eval_offset,
                0.24 + 1e-13 + eval_offset,
                0.24 + 2e-13 + eval_offset,
                0.33,
                0.33,
                0.33,
                0.36,
            ]
        },
        "occupations": [2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        "band_accuracy": [
            {"buffer": i >= 4, "converged": True, "residual_ha": 1e-9} for i in range(8)
        ],
    }
    if with_derivatives:
        doc["forces"] = {
            "values": [[0.005, 0.0, 0.0], [-0.005, 0.0, 0.0]],
            "maximum_absolute_component": 0.005,
        }
        doc["stress"] = {
            "values": [[-3e-4, 0.0, 0.0], [0.0, -3e-4, 0.0], [0.0, 0.0, -3e-4]],
            "pressure_ha_bohr3": 3e-4,
        }
    if doc_override:
        doc.update(doc_override)
    (target_dir / "results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def run_self_tests() -> int:
    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if condition:
            passed += 1
        else:
            failed += 1
            print(f"SELF-TEST FAIL [{name}]: {detail}", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="gpu_peer_selftest_") as td:
        root = Path(td)
        cpu = root / "cpu"
        gpu = root / "gpu"
        _make_synthetic_peer(cpu, is_gpu=False, with_derivatives=True)
        _make_synthetic_peer(gpu, is_gpu=True, energy_offset=5e-13, density_offset=1e-12, eval_offset=1e-12, with_derivatives=True)

        # 1. Clean valid pair passes strict + forces + stress.
        rep = compare_peers(
            cpu, gpu, mode="strict", compare_forces_flag=True, compare_stress_flag=True
        )
        check("clean_pair_passes", rep["passed"] and rep["exit_code"] == 0, str(rep["failures"]))

        # 2. Injected zero-counter sabotage MUST FAIL for EVERY required positive GPU counter!
        for counter in REQUIRED_GPU_POSITIVE_INT_KEYS:
            bad_gpu = root / f"gpu_zero_{counter}"
            _make_synthetic_peer(bad_gpu, is_gpu=True, gpu_override={counter: 0})
            r = compare_peers(cpu, bad_gpu, mode="strict")
            check(
                f"reject_zero_{counter}",
                (not r["passed"]) and r["exit_code"] == 2 and any(counter in f for f in r["failures"]),
                f"expected failure mentioning {counter}, got {r['failures']}",
            )

        # 3. CPU fallback sabotage (actual_backend = "cpu") MUST FAIL.
        fb_gpu = root / "gpu_cpu_fallback"
        _make_synthetic_peer(fb_gpu, is_gpu=True, gpu_override={"actual_backend": "cpu"})
        r = compare_peers(cpu, fb_gpu, mode="strict")
        check("reject_cpu_fallback", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 4. Missing execution.gpu block MUST FAIL.
        nogpu = root / "gpu_missing_block"
        _make_synthetic_peer(nogpu, is_gpu=False)
        r = compare_peers(cpu, nogpu, mode="strict")
        check("reject_missing_gpu_block", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 5. Skipped verification certificate MUST FAIL.
        unver = root / "gpu_unverified"
        _make_synthetic_peer(unver, is_gpu=True, doc_override={"verified": False})
        r = compare_peers(cpu, unver, mode="strict")
        check("reject_unverified", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 6. NaN injection in results.json MUST FAIL.
        nan_gpu = root / "gpu_nan"
        _make_synthetic_peer(nan_gpu, is_gpu=True)
        txt = (nan_gpu / "results.json").read_text(encoding="utf-8")
        (nan_gpu / "results.json").write_text(txt.replace("-7.83568015120039", "NaN"), encoding="utf-8")
        try:
            compare_peers(cpu, nan_gpu, mode="strict")
            check("reject_nan_json", False, "did not raise FormatError on NaN JSON")
        except FormatError:
            check("reject_nan_json", True)

        # 7. Mismatched physical manifest (FFT grid / UPF SHA) MUST FAIL with exit 3.
        mm_gpu = root / "gpu_mismatch_upf"
        _make_synthetic_peer(
            mm_gpu,
            is_gpu=True,
            doc_override={
                "species": [
                    {
                        "name": "Si",
                        "sha256": "0" * 64,
                        "z_valence": 4.0,
                        "n_projectors": 6,
                        "functional": "PBE",
                    }
                ]
            },
        )
        r = compare_peers(cpu, mm_gpu, mode="strict")
        check(
            "reject_upf_sha_mismatch",
            not r["passed"] and r["exit_code"] == 3,
            f"exit={r['exit_code']} inc={r['inconsistent_errors']}",
        )

        # 8. Unchecked nonzero exit code MUST FAIL.
        r = compare_peers(cpu, gpu, mode="strict", gpu_exit_code=1)
        check("reject_nonzero_exit", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 9. Stale binary SHA MUST FAIL with exit 3.
        r = compare_peers(cpu, gpu, mode="strict", expect_gpu_sha="f" * 64)
        check("reject_stale_binary", not r["passed"] and r["exit_code"] == 3, str(r["inconsistent_errors"]))

        # 10. Zero-test cargo log MUST FAIL, nonzero passes.
        ok0, _, f0 = check_cargo_test_log("running 0 tests\ntest result: ok. 0 passed; 0 failed; 3 ignored; 0 measured;")
        check("reject_zero_test_log", (not ok0) and bool(f0), str(f0))
        ok1, s1, f1 = check_cargo_test_log("running 2 tests\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured;")
        check("accept_nonzero_test_log", ok1 and s1["passed"] == 2, str(f1))

        # 11. Energy divergence beyond 1e-10 Ha fails strict, passes standard (5e-9 Ha).
        ediv = root / "gpu_energy_div"
        _make_synthetic_peer(ediv, is_gpu=True, energy_offset=1e-9)
        r_strict = compare_peers(cpu, ediv, mode="strict")
        r_std = compare_peers(cpu, ediv, mode="standard")
        check("energy_div_fails_strict", not r_strict["passed"] and r_strict["exit_code"] == 2, str(r_strict["failures"]))
        check("energy_div_passes_standard", r_std["passed"] and r_std["exit_code"] == 0, str(r_std["failures"]))

        # 12. Density divergence beyond scaled L2 1e-8 MUST FAIL.
        ddiv = root / "gpu_density_div"
        _make_synthetic_peer(ddiv, is_gpu=True, density_offset=1e-8)
        r = compare_peers(cpu, ddiv, mode="strict")
        check("reject_density_div", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 13. Force perturbation fails when --compare-forces enabled.
        fdiv = root / "gpu_force_div"
        _make_synthetic_peer(
            fdiv,
            is_gpu=True,
            with_derivatives=True,
            doc_override={"forces": {"values": [[0.0051, 0.0, 0.0], [-0.0051, 0.0, 0.0]], "maximum_absolute_component": 0.0051}},
        )
        r = compare_peers(cpu, fdiv, mode="strict", compare_forces_flag=True)
        check("reject_force_div", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 14. Peak device memory exceeding budget MUST FAIL.
        oom_gpu = root / "gpu_over_budget"
        _make_synthetic_peer(
            oom_gpu,
            is_gpu=True,
            gpu_override={"memory_budget_bytes": 100, "peak_device_bytes": 200},
        )
        r = compare_peers(cpu, oom_gpu, mode="strict")
        check("reject_peak_over_budget", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 15. reference_scf.gpu disagreeing with execution.gpu MUST FAIL.
        split_gpu = root / "gpu_split_prov"
        _make_synthetic_peer(split_gpu, is_gpu=True)
        sdoc = json.loads((split_gpu / "results.json").read_text(encoding="utf-8"))
        sdoc["reference_scf"]["gpu"]["fft_calls"] = 1
        (split_gpu / "results.json").write_text(json.dumps(sdoc), encoding="utf-8")
        r = compare_peers(cpu, split_gpu, mode="strict")
        check("reject_split_gpu_prov", not r["passed"] and r["exit_code"] == 2, str(r["failures"]))

        # 16. Tampered density.bin (SHA mismatch) MUST FAIL with FormatError.
        tamp_gpu = root / "gpu_tampered_rho"
        _make_synthetic_peer(tamp_gpu, is_gpu=True)
        raw = bytearray((tamp_gpu / "density.bin").read_bytes())
        raw[0] ^= 0xFF
        (tamp_gpu / "density.bin").write_bytes(bytes(raw))
        try:
            compare_peers(cpu, tamp_gpu, mode="strict")
            check("reject_tampered_density_bin", False, "did not raise FormatError")
        except FormatError:
            check("reject_tampered_density_bin", True)

        # 17. NaN inside density.bin (even with updated SHA) MUST FAIL with FormatError.
        nan_rho = root / "gpu_nan_rho"
        _make_synthetic_peer(nan_rho, is_gpu=True)
        bad_vals = [float("nan")] + [0.125] * 63
        raw_nan = struct.pack("<64d", *bad_vals)
        (nan_rho / "density.bin").write_bytes(raw_nan)
        dm = json.loads((nan_rho / "density.json").read_text(encoding="utf-8"))
        dm["sha256"] = hashlib.sha256(raw_nan).hexdigest()
        (nan_rho / "density.json").write_text(json.dumps(dm), encoding="utf-8")
        try:
            compare_peers(cpu, nan_rho, mode="strict")
            check("reject_nan_density_bin", False, "did not raise FormatError")
        except FormatError:
            check("reject_nan_density_bin", True)

        # 18. gamma_real_used=true on P1 complex peer MUST FAIL with exit 3.
        gr_gpu = root / "gpu_gamma_real"
        _make_synthetic_peer(gr_gpu, is_gpu=True, doc_override={"gamma_real_used": True})
        r = compare_peers(cpu, gr_gpu, mode="strict")
        check("reject_gamma_real_true", not r["passed"] and r["exit_code"] == 3, str(r["inconsistent_errors"]))

        # 19. Frozen manifest fft_grid mismatch MUST FAIL with exit 3.
        r = compare_peers(cpu, gpu, mode="strict", frozen_manifest={"fft_grid": [30, 30, 30]})
        check("reject_manifest_grid_mismatch", not r["passed"] and r["exit_code"] == 3, str(r["inconsistent_errors"]))

        # 20. Strict oracle control: valid strict_oracle passes, wrong driver fails.
        ora = root / "oracle"
        _make_synthetic_peer(
            ora,
            is_gpu=False,
            doc_override={
                "scf": {
                    "driver": "strict_oracle",
                    "gamma_real": "off",
                    "seed": 2026,
                    "start_density": "atomic",
                    "start_wavefunctions": "atomic",
                },
                "verified": None,
            },
        )
        r = compare_peers(cpu, gpu, mode="strict", oracle_dir=ora)
        check("accept_valid_strict_oracle", r["passed"] and r["strict_oracle"] is not None, str(r["inconsistent_errors"] + r["failures"]))
        r_bad_ora = compare_peers(cpu, gpu, mode="strict", oracle_dir=cpu)
        check("reject_non_oracle_driver", not r_bad_ora["passed"] and r_bad_ora["exit_code"] == 3, str(r_bad_ora["inconsistent_errors"]))

    print(f"gpu_peer.py self-test: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BAANDI GPU P1 independent peer comparator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare CPU and GPU peer output directories")
    p_cmp.add_argument("--cpu-dir", required=True, type=Path)
    p_cmp.add_argument("--gpu-dir", required=True, type=Path)
    p_cmp.add_argument("--oracle-dir", type=Path, default=None)
    p_cmp.add_argument("--manifest", type=Path, default=None)
    p_cmp.add_argument("--mode", choices=tuple(MODE_PRESETS.keys()), default="strict")
    p_cmp.add_argument("--energy-tol-ha", type=float, default=None)
    p_cmp.add_argument("--expect-cpu-sha", type=str, default=None)
    p_cmp.add_argument("--expect-gpu-sha", type=str, default=None)
    p_cmp.add_argument("--expect-commit", type=str, default=None)
    p_cmp.add_argument("--cpu-exit-code", type=int, default=0)
    p_cmp.add_argument("--gpu-exit-code", type=int, default=0)
    p_cmp.add_argument("--compare-forces", action="store_true")
    p_cmp.add_argument("--compare-stress", action="store_true")
    p_cmp.add_argument("--check-test-log", type=Path, default=None)
    p_cmp.add_argument("--json-report", type=Path, default=None)
    p_cmp.add_argument("--markdown-report", type=Path, default=None)
    p_cmp.add_argument("--overwrite", action="store_true")

    p_log = sub.add_parser("check-test-log", help="Check cargo test output for nonzero executed tests")
    p_log.add_argument("log_file", type=Path)

    sub.add_parser("self-test", help="Run built-in anti-fraud and sabotage self-tests")

    args = parser.parse_args(argv)

    if args.cmd == "self-test":
        return run_self_tests()

    if args.cmd == "check-test-log":
        try:
            text = args.log_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"I/O error: {exc}", file=sys.stderr)
            return 1
        ok, summary, errs = check_cargo_test_log(text)
        print(json.dumps({"passed": ok, "summary": summary, "failures": errs}, indent=2))
        return 0 if ok else 2

    if args.cmd == "compare":
        try:
            frozen = load_json_strict(args.manifest) if args.manifest else None
            tols = {}
            if args.energy_tol_ha is not None:
                tols["energy_tol_ha"] = require_finite(args.energy_tol_ha, "--energy-tol-ha")
            report = compare_peers(
                args.cpu_dir,
                args.gpu_dir,
                mode=args.mode,
                tolerances=tols or None,
                oracle_dir=args.oracle_dir,
                frozen_manifest=frozen,
                expect_cpu_sha=args.expect_cpu_sha,
                expect_gpu_sha=args.expect_gpu_sha,
                expect_commit=args.expect_commit,
                cpu_exit_code=args.cpu_exit_code,
                gpu_exit_code=args.gpu_exit_code,
                compare_forces_flag=args.compare_forces,
                compare_stress_flag=args.compare_stress,
                test_log_path=args.check_test_log,
            )
            if args.json_report is not None:
                mode_str = "w" if args.overwrite else "x"
                with args.json_report.open(mode_str, encoding="utf-8") as fh:
                    fh.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if args.markdown_report is not None:
                mode_str = "w" if args.overwrite else "x"
                with args.markdown_report.open(mode_str, encoding="utf-8") as fh:
                    fh.write(render_markdown(report) + "\n")
            summary = {
                "passed": report["passed"],
                "exit_code": report["exit_code"],
                "mode": report["mode"],
                "total_energy_diff_ha": report["energy"]["total_energy_ha"]["abs_diff"],
                "density_sqrt_omega_l2": report["density"].get("sqrt_omega_l2"),
                "max_occ_eval_diff_ha": report["eigenvalues"]["max_occ_diff_ha"],
                "inconsistent_errors": report["inconsistent_errors"],
                "failures": report["failures"],
                "diagnostics": report["diagnostics"],
            }
            print(json.dumps(summary, indent=2, allow_nan=False))
            return int(report["exit_code"])
        except FormatError as exc:
            print(f"inconsistent/corrupt input: {exc}", file=sys.stderr)
            return 3
        except OSError as exc:
            print(f"I/O error: {exc}", file=sys.stderr)
            return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
