#!/usr/bin/env python3
"""
Deterministic three-way KKR / KKR-CPA DOS comparator (pure Python stdlib).

Enforces strict physical & provenance gates fail-closed:
  - Explicit comparison mode: `matched_h_fixed_zero` vs `independent_scf_own_ef`
    (fail closed if mixed or unrecognized).
  - Exact common energy overlap window on `E - E_F` (`independent_scf_own_ef`)
    or fixed absolute energy zero (`matched_h_fixed_zero`).
  - Strict Lorentzian broadening `eta_ha` match (default 0.005 Ha, tol 1e-9 Ha).
  - Strict prohibition of fitted or nonzero energy shifts (`energy_shift_ha == 0.0`).
  - Sampled-knot trapezoidal normalized L1 = trapz(|D_A - D_B|) / (0.5 * (trapz(|D_A|) + trapz(|D_B|))),
    plus sampled-knot trapezoidal L2, Linf, integrated state counts, and per-component DOS metrics
    evaluated pointwise at the union of sample knots (convention `sampled_knot_trapezoidal`).
    An explicit `compute_piecewise_linear_exact_metrics` helper (`exact_piecewise_linear`) is
    also provided separately for crossing-aware analytical piecewise-linear integration.
  - Separate semicore windows (e.g., `cr_3p`) explicitly decoupled from valence.
  - Fail-closed rejection of unconverged SCF, disabled `cpa_dual_start_check` on CPA
    alloys, non-finite values, empty/too-narrow overlap, or missing component curves.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "kkr_threeway_dos_comparison_v1"
INTEGRATION_CONVENTION_SAMPLED = "sampled_knot_trapezoidal"
INTEGRATION_CONVENTION_EXACT_PWL = "exact_piecewise_linear"
VALID_MODES = ("matched_h_fixed_zero", "independent_scf_own_ef")
DEFAULT_ETA_HA = 0.005
DEFAULT_ETA_TOL_HA = 1e-9
DEFAULT_MIN_OVERLAP_HA = 0.05
RY_TO_HA = 0.5
FORBIDDEN_SHIFT_KEYS = (
    "fit_energy_shift",
    "optimize_energy_shift",
    "align_peak_shift",
    "shift_ha",
    "delta_e_ha",
    "fitted_shift_ha",
)


class ComparatorError(Exception):
    """Fail-closed error carrying a machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_finite(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ComparatorError("NON_NUMERIC_VALUE", f"{label} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ComparatorError("NON_FINITE_VALUE", f"{label} is non-finite: {val!r}")
    return f


def _check_no_energy_shift(obj: Dict[str, Any], scope: str) -> None:
    if "energy_shift_ha" in obj:
        shift = _require_finite(obj["energy_shift_ha"], f"{scope}.energy_shift_ha")
        if shift != 0.0:
            raise ComparatorError(
                "NONZERO_ENERGY_SHIFT_FORBIDDEN",
                f"{scope}.energy_shift_ha={shift!r} != 0.0; fitted or manual energy shifts are forbidden",
            )
    for key in FORBIDDEN_SHIFT_KEYS:
        if key in obj:
            val = obj[key]
            if isinstance(val, bool):
                if val:
                    raise ComparatorError(
                        "ENERGY_SHIFT_FITTING_FORBIDDEN",
                        f"{scope}.{key}=True is forbidden; energy_shift_ha must remain exactly 0.0",
                    )
            else:
                fval = _require_finite(val, f"{scope}.{key}")
                if fval != 0.0:
                    raise ComparatorError(
                        "NONZERO_ENERGY_SHIFT_FORBIDDEN",
                        f"{scope}.{key}={fval!r} != 0.0 is forbidden",
                    )


def _validate_curve(energies: List[float], values: List[float], label: str) -> None:
    if len(energies) < 2 or len(energies) != len(values):
        raise ComparatorError(
            "INVALID_CURVE_LENGTH",
            f"{label} must have >= 2 matching (E, DOS) points, got {len(energies)} and {len(values)}",
        )
    for i, (e, d) in enumerate(zip(energies, values)):
        if not math.isfinite(e) or not math.isfinite(d):
            raise ComparatorError(
                "NON_FINITE_VALUE",
                f"{label}[{i}] has non-finite data: E={e!r}, DOS={d!r}",
            )
        if i > 0 and e <= energies[i - 1]:
            raise ComparatorError(
                "NON_MONOTONIC_ENERGY_GRID",
                f"{label} energy grid is not strictly increasing at index {i}: {energies[i - 1]} -> {e}",
            )


def _parse_header_kv(lines: Sequence[str]) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for raw in lines:
        s = raw.strip()
        if not s.startswith("#"):
            continue
        body = s[1:].strip()
        if "=" in body:
            k, v = body.split("=", 1)
            headers[k.strip().lower()] = v.strip()
    return headers


def _load_csv_dos(path: Path, fmt: str) -> Dict[str, Any]:
    """Load `baandi_csv` or `generic_dos_csv` (energies in Ha, DOS in states/Ha)."""
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    headers = _parse_header_kv(raw_lines)
    data_lines = [l for l in raw_lines if l.strip() and not l.lstrip().startswith("#")]
    if len(data_lines) < 3:
        raise ComparatorError("EMPTY_DOS_FILE", f"{path} has insufficient CSV rows")

    reader = csv.DictReader(data_lines)
    if reader.fieldnames is None:
        raise ComparatorError("MISSING_CSV_HEADER", f"{path} missing CSV column header")
    cols = [c.strip() for c in reader.fieldnames]
    if "energy_ha" not in cols or "total_dos_per_ha" not in cols:
        raise ComparatorError(
            "MISSING_REQUIRED_COLUMNS",
            f"{path} must contain 'energy_ha' and 'total_dos_per_ha', got {cols}",
        )

    # Detect per-component columns: dos_<Comp>_total_per_ha (BAANDI) or dos_<Comp>_per_ha (generic)
    comp_cols: Dict[str, str] = {}
    for c in cols:
        m_ba = re.fullmatch(r"dos_([A-Za-z][A-Za-z0-9]*)_total_per_ha", c)
        if m_ba:
            comp_cols[m_ba.group(1)] = c
            continue
        m_gen = re.fullmatch(r"dos_([A-Za-z][A-Za-z0-9]*)_per_ha", c)
        if m_gen and not re.fullmatch(r"l\d+", m_gen.group(1)):
            comp_cols[m_gen.group(1)] = c

    energies: List[float] = []
    total_dos: List[float] = []
    comp_dos: Dict[str, List[float]] = {k: [] for k in comp_cols}
    for row_idx, row in enumerate(reader):
        try:
            e = float(row["energy_ha"])
            t = float(row["total_dos_per_ha"])
        except (TypeError, ValueError) as exc:
            raise ComparatorError("MALFORMED_CSV_ROW", f"{path} row {row_idx}: {exc}") from exc
        energies.append(e)
        total_dos.append(t)
        for comp, colname in comp_cols.items():
            try:
                comp_dos[comp].append(float(row[colname]))
            except (TypeError, ValueError) as exc:
                raise ComparatorError(
                    "MALFORMED_CSV_ROW", f"{path} row {row_idx} col {colname}: {exc}"
                ) from exc

    header_ef = None
    for ef_key in ("source_e_fermi_ha", "e_fermi_ha"):
        if ef_key in headers:
            header_ef = _require_finite(float(headers[ef_key]), f"{path}#{ef_key}")
            break
    header_eta = None
    if "eta_ha" in headers:
        header_eta = _require_finite(float(headers["eta_ha"]), f"{path}#eta_ha")

    return {
        "energies_ha": energies,
        "total_dos_ha": total_dos,
        "components_dos_ha": comp_dos,
        "header_e_fermi_ha": header_ef,
        "header_eta_ha": header_eta,
        "format": fmt,
    }


def _load_must_single_file(path: Path) -> Tuple[List[float], List[float], float]:
    """Load one MuST DOS_* file (Ry -> Ha, states/Ry -> states/Ha)."""
    ef_ry: Optional[float] = None
    e_ha: List[float] = []
    dos_ha: List[float] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("Fermi energy"):
            ef_ry = float(s.split(":", 1)[1].strip().split()[0])
            continue
        parts = s.split()
        if len(parts) == 2:
            try:
                e_val = float(parts[0])
                d_val = float(parts[1])
            except ValueError:
                continue
            e_ha.append(e_val * RY_TO_HA)
            dos_ha.append(2.0 * d_val)
    if ef_ry is None or len(e_ha) < 2:
        raise ComparatorError("MALFORMED_MUST_DOS", f"Could not parse MuST DOS file {path}")
    return e_ha, dos_ha, ef_ry * RY_TO_HA


def _load_jukkr_complex_dos(
    path: Path,
    component_order: Optional[Sequence[str]] = None,
    concentrations: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Load JuKKR `complex.dos` (Ry -> Ha, nonmagnetic spin-summed states/Ha)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 10:
        raise ComparatorError("MALFORMED_JUKKR_DOS", f"Too few lines in {path}")
    try:
        n_atoms = int(lines[1].strip())
        n_e = int(lines[2].strip())
    except ValueError as exc:
        raise ComparatorError("MALFORMED_JUKKR_DOS", f"Invalid header in {path}: {exc}") from exc

    pair_re = re.compile(r"\(\s*([+-]?\d+\.\d+E[+-]\d+),\s*([+-]?\d+\.\d+E[+-]\d+)\)")
    blocks: List[Dict[str, Any]] = []
    cur_ef_ry: Optional[float] = None
    cur_e_ry: List[float] = []
    cur_im_e_ry: List[float] = []
    cur_dos_ry: List[float] = []

    for line in lines[4:]:
        if line.startswith("# I1"):
            if cur_e_ry:
                blocks.append(
                    {"ef_ry": cur_ef_ry, "e_ry": cur_e_ry, "im_e_ry": cur_im_e_ry, "dos_ry": cur_dos_ry}
                )
                cur_e_ry, cur_im_e_ry, cur_dos_ry = [], [], []
        elif "EFERMI" in line:
            m = re.search(r"EFERMI\s*:\s*([+-]?\d+\.\d+)", line)
            if m:
                cur_ef_ry = float(m.group(1))
        elif line.startswith("("):
            pairs = [(float(a), float(b)) for a, b in pair_re.findall(line)]
            if len(pairs) >= 6:
                cur_e_ry.append(pairs[0][0])
                cur_im_e_ry.append(pairs[0][1])
                cur_dos_ry.append(sum(p[1] for p in pairs[1:6]))
    if cur_e_ry:
        blocks.append(
            {"ef_ry": cur_ef_ry, "e_ry": cur_e_ry, "im_e_ry": cur_im_e_ry, "dos_ry": cur_dos_ry}
        )
    if len(blocks) != n_atoms or any(len(b["e_ry"]) != n_e for b in blocks):
        raise ComparatorError(
            "MALFORMED_JUKKR_DOS",
            f"{path}: expected {n_atoms} blocks of {n_e} energies, got {len(blocks)}",
        )

    energies_ha = [e * RY_TO_HA for e in blocks[0]["e_ry"]]
    header_eta_ha = blocks[0]["im_e_ry"][0] * RY_TO_HA
    header_ef_ha = blocks[0]["ef_ry"] * RY_TO_HA if blocks[0]["ef_ry"] is not None else None

    # JuKKR NSPIN=1 complex.dos writes spin-summed states/Ry -> *2.0 for states/Ha.
    per_atom_ha = [[2.0 * d for d in b["dos_ry"]] for b in blocks]
    comp_dos: Dict[str, List[float]] = {}
    if n_atoms == 1:
        total_ha = per_atom_ha[0]
        if component_order and len(component_order) == 1:
            comp_dos[component_order[0]] = per_atom_ha[0]
    else:
        if not component_order or not concentrations or len(component_order) != n_atoms or len(concentrations) != n_atoms:
            raise ComparatorError(
                "MISSING_COMPONENT_METADATA",
                f"{path} has {n_atoms} atoms and requires matching component_order and concentrations",
            )
        total_ha = [0.0] * n_e
        for label, conc, curve in zip(component_order, concentrations, per_atom_ha):
            comp_dos[label] = curve
            for i in range(n_e):
                total_ha[i] += conc * curve[i]

    return {
        "energies_ha": energies_ha,
        "total_dos_ha": total_ha,
        "components_dos_ha": comp_dos,
        "header_e_fermi_ha": header_ef_ha,
        "header_eta_ha": header_eta_ha,
        "format": "jukkr_complex_dos",
    }


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _load_dataset_entry(
    entry: Dict[str, Any],
    base_dir: Path,
    comparison_mode: str,
    target_eta_ha: float,
    eta_tol_ha: float,
    is_cpa_alloy: bool,
    required_components: Sequence[str],
) -> Dict[str, Any]:
    name = str(entry.get("name", "")).strip()
    if not name:
        raise ComparatorError("MISSING_DATASET_NAME", "Every dataset entry requires a non-empty 'name'")

    _check_no_energy_shift(entry, f"dataset[{name}]")

    if "mode" in entry and entry["mode"] != comparison_mode:
        raise ComparatorError(
            "MIXED_COMPARISON_MODE",
            f"dataset[{name}].mode={entry['mode']!r} conflicts with top-level comparison_mode={comparison_mode!r}",
        )

    # Strict convergence gate (fail closed)
    if comparison_mode == "independent_scf_own_ef":
        if entry.get("converged") is not True:
            raise ComparatorError(
                "UNCONVERGED_SCF",
                f"dataset[{name}] must have converged=true in independent_scf_own_ef mode, got {entry.get('converged')!r}",
            )
    elif "converged" in entry and entry["converged"] is not True:
        raise ComparatorError(
            "UNCONVERGED_STATE",
            f"dataset[{name}] reports converged={entry.get('converged')!r}",
        )

    # Strict CPA dual-start gate for CPA alloys (fail closed)
    if is_cpa_alloy:
        if entry.get("cpa_dual_start_check") is not True:
            raise ComparatorError(
                "CPA_DUAL_START_CHECK_REQUIRED",
                f"dataset[{name}] requires cpa_dual_start_check=true for CPA alloy comparison, got {entry.get('cpa_dual_start_check')!r}",
            )

    # Broadening eta check (config metadata)
    if "eta_ha" not in entry:
        raise ComparatorError("MISSING_ETA", f"dataset[{name}] must explicitly declare eta_ha")
    entry_eta = _require_finite(entry["eta_ha"], f"dataset[{name}].eta_ha")
    if entry_eta <= 0.0 or abs(entry_eta - target_eta_ha) > eta_tol_ha:
        raise ComparatorError(
            "ETA_MISMATCH",
            f"dataset[{name}].eta_ha={entry_eta:.12g} differs from target eta_ha={target_eta_ha:.12g} (tol={eta_tol_ha:.1e})",
        )

    fmt = str(entry.get("format", "generic_dos_csv")).strip()
    file_hashes: Dict[str, str] = {}

    if fmt in ("baandi_csv", "generic_dos_csv"):
        if "path" not in entry:
            raise ComparatorError("MISSING_PATH", f"dataset[{name}] missing 'path'")
        p = _resolve_path(str(entry["path"]), base_dir)
        if not p.is_file():
            raise ComparatorError("FILE_NOT_FOUND", f"dataset[{name}] file not found: {p}")
        file_hashes[p.name] = sha256_file(p)
        loaded = _load_csv_dos(p, fmt)
    elif fmt == "jukkr_complex_dos":
        if "path" not in entry:
            raise ComparatorError("MISSING_PATH", f"dataset[{name}] missing 'path'")
        p = _resolve_path(str(entry["path"]), base_dir)
        if not p.is_file():
            raise ComparatorError("FILE_NOT_FOUND", f"dataset[{name}] file not found: {p}")
        file_hashes[p.name] = sha256_file(p)
        loaded = _load_jukkr_complex_dos(
            p,
            component_order=entry.get("component_order"),
            concentrations=entry.get("concentrations"),
        )
    elif fmt == "must_dos_atom":
        if "paths_by_component" in entry:
            pbc = entry["paths_by_component"]
            concs = entry.get("concentrations")
            if not isinstance(pbc, dict) or not isinstance(concs, dict):
                raise ComparatorError(
                    "INVALID_MUST_ALLOY_SPEC",
                    f"dataset[{name}] with paths_by_component requires dict concentrations",
                )
            energies_ref: Optional[List[float]] = None
            ef_ref: Optional[float] = None
            comp_dos: Dict[str, List[float]] = {}
            total_ha: Optional[List[float]] = None
            for comp, raw_p in pbc.items():
                p = _resolve_path(str(raw_p), base_dir)
                if not p.is_file():
                    raise ComparatorError("FILE_NOT_FOUND", f"dataset[{name}] component {comp} missing: {p}")
                file_hashes[p.name] = sha256_file(p)
                e_ha, d_ha, ef_ha = _load_must_single_file(p)
                if energies_ref is None:
                    energies_ref = e_ha
                    ef_ref = ef_ha
                    total_ha = [0.0] * len(e_ha)
                else:
                    if len(e_ha) != len(energies_ref) or any(abs(a - b) > 1e-9 for a, b in zip(e_ha, energies_ref)):
                        raise ComparatorError("MUST_COMPONENT_GRID_MISMATCH", f"dataset[{name}] component {comp} energy grid differs")
                c_val = _require_finite(concs[comp], f"dataset[{name}].concentrations[{comp}]")
                comp_dos[comp] = d_ha
                for i in range(len(d_ha)):
                    total_ha[i] += c_val * d_ha[i]
            loaded = {
                "energies_ha": energies_ref,
                "total_dos_ha": total_ha,
                "components_dos_ha": comp_dos,
                "header_e_fermi_ha": ef_ref,
                "header_eta_ha": None,
                "format": fmt,
            }
        else:
            p = _resolve_path(str(entry["path"]), base_dir)
            if not p.is_file():
                raise ComparatorError("FILE_NOT_FOUND", f"dataset[{name}] file not found: {p}")
            file_hashes[p.name] = sha256_file(p)
            e_ha, d_ha, ef_ha = _load_must_single_file(p)
            loaded = {
                "energies_ha": e_ha,
                "total_dos_ha": d_ha,
                "components_dos_ha": {},
                "header_e_fermi_ha": ef_ha,
                "header_eta_ha": None,
                "format": fmt,
            }
    else:
        raise ComparatorError("UNSUPPORTED_FORMAT", f"dataset[{name}] unsupported format {fmt!r}")

    # Cross-check file header eta if present
    if loaded["header_eta_ha"] is not None:
        if abs(loaded["header_eta_ha"] - target_eta_ha) > eta_tol_ha:
            raise ComparatorError(
                "HEADER_ETA_MISMATCH",
                f"dataset[{name}] file header eta_ha={loaded['header_eta_ha']:.12g} differs from target {target_eta_ha:.12g} (tol={eta_tol_ha:.1e})",
            )

    # Energy axis alignment (strictly determined by comparison_mode; ZERO fitted shifts)
    energies_raw = loaded["energies_ha"]
    if comparison_mode == "independent_scf_own_ef":
        ef_ha = entry.get("e_fermi_ha", loaded["header_e_fermi_ha"])
        if ef_ha is None:
            raise ComparatorError(
                "MISSING_E_FERMI",
                f"dataset[{name}] requires e_fermi_ha in independent_scf_own_ef mode",
            )
        ef_ha = _require_finite(ef_ha, f"dataset[{name}].e_fermi_ha")
        energies_axis = [e - ef_ha for e in energies_raw]
    else:
        # matched_h_fixed_zero: fixed absolute energy zero (never subtract E_F!)
        ef_ha = _require_finite(entry["e_fermi_ha"], f"dataset[{name}].e_fermi_ha") if "e_fermi_ha" in entry else loaded["header_e_fermi_ha"]
        energies_axis = list(energies_raw)

    _validate_curve(energies_axis, loaded["total_dos_ha"], f"dataset[{name}].total")

    # Verify all required component curves exist and are finite
    comp_dos: Dict[str, List[float]] = loaded["components_dos_ha"]
    for comp in required_components:
        if comp not in comp_dos:
            raise ComparatorError(
                "MISSING_COMPONENT_CURVE",
                f"dataset[{name}] missing required component curve {comp!r} (available: {sorted(comp_dos.keys())})",
            )
        _validate_curve(energies_axis, comp_dos[comp], f"dataset[{name}].{comp}")

    return {
        "name": name,
        "format": fmt,
        "eta_ha": entry_eta,
        "e_fermi_ha": ef_ha,
        "energies_axis_ha": energies_axis,
        "total_dos_ha": loaded["total_dos_ha"],
        "components_dos_ha": comp_dos,
        "file_sha256": file_hashes,
    }


def _interp_linear(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


def _trapz(xs: Sequence[float], ys: Sequence[float]) -> float:
    acc = 0.0
    for i in range(len(xs) - 1):
        acc += 0.5 * (xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1])
    return acc


def _merged_breakpoints(e_a: Sequence[float], e_b: Sequence[float], lo: float, hi: float) -> List[float]:
    raw = [lo, hi]
    for e in e_a:
        if lo < e < hi:
            raw.append(e)
    for e in e_b:
        if lo < e < hi:
            raw.append(e)
    raw.sort()
    dedup: List[float] = [raw[0]]
    for x in raw[1:]:
        if x - dedup[-1] > 1e-13:
            dedup.append(x)
    if dedup[-1] < hi - 1e-13:
        dedup.append(hi)
    else:
        dedup[-1] = hi
    return dedup


def compute_curve_metrics(
    e_a: Sequence[float],
    d_a: Sequence[float],
    e_b: Sequence[float],
    d_b: Sequence[float],
    lo: float,
    hi: float,
) -> Dict[str, Any]:
    """Compute sampled-knot trapezoidal L1, L2, Linf, and integrated states on [lo, hi].

    Evaluates |D_A - D_B| and (D_A - D_B)^2 pointwise on the merged union of sample
    knots (without inserting interior crossing roots) and applies the trapezoidal rule,
    matching the historical sampled-knot quadrature convention (`sampled_knot_trapezoidal`).
    For analytical piecewise-linear integration across interior crossings, call
    `compute_piecewise_linear_exact_metrics` explicitly.
    """
    xs = _merged_breakpoints(e_a, e_b, lo, hi)
    if len(xs) < 2:
        raise ComparatorError("DEGENERATE_WINDOW", f"Window [{lo}, {hi}] has fewer than 2 grid points")
    fa = [_interp_linear(e_a, d_a, x) for x in xs]
    fb = [_interp_linear(e_b, d_b, x) for x in xs]

    diff_abs = [abs(a - b) for a, b in zip(fa, fb)]
    diff_sq = [(a - b) ** 2 for a, b in zip(fa, fb)]
    int_a = _trapz(xs, fa)
    int_b = _trapz(xs, fb)
    norm_a1 = _trapz(xs, [abs(a) for a in fa])
    norm_b1 = _trapz(xs, [abs(b) for b in fb])
    denom_l1 = 0.5 * (norm_a1 + norm_b1)
    if denom_l1 <= 0.0:
        raise ComparatorError("ZERO_DOS_NORM", f"Zero L1 normalization integral on [{lo}, {hi}]")
    l1_rel = _trapz(xs, diff_abs) / denom_l1

    norm_a2_sq = _trapz(xs, [a * a for a in fa])
    norm_b2_sq = _trapz(xs, [b * b for b in fb])
    denom_l2 = math.sqrt(0.5 * (norm_a2_sq + norm_b2_sq))
    l2_rel = math.sqrt(_trapz(xs, diff_sq)) / denom_l2 if denom_l2 > 0.0 else 0.0

    max_abs = max(diff_abs)
    ref_peak = max(max(abs(a) for a in fa), max(abs(b) for b in fb))
    linf_rel = max_abs / ref_peak if ref_peak > 0.0 else 0.0

    return {
        "integration_convention": INTEGRATION_CONVENTION_SAMPLED,
        "window_ha": [lo, hi],
        "n_grid_points": len(xs),
        "l1_rel": l1_rel,
        "l1_pct": 100.0 * l1_rel,
        "l2_rel": l2_rel,
        "l2_pct": 100.0 * l2_rel,
        "linf_rel": linf_rel,
        "linf_pct": 100.0 * linf_rel,
        "max_abs_diff_per_ha": max_abs,
        "integrated_states_a": int_a,
        "integrated_states_b": int_b,
        "integrated_states_diff": int_a - int_b,
    }


def _integrate_linear_abs_segment(dx: float, u0: float, u1: float) -> float:
    """Exact integral of |u(t)| for linear u(t) from u0 to u1 over length dx."""
    if u0 * u1 >= 0.0:
        return 0.5 * dx * (abs(u0) + abs(u1))
    # Interior zero crossing at fraction f = |u0| / (|u0| + |u1|)
    a0 = abs(u0)
    a1 = abs(u1)
    return 0.5 * dx * (a0 * a0 + a1 * a1) / (a0 + a1)


def _integrate_linear_sq_segment(dx: float, u0: float, u1: float) -> float:
    """Exact integral of u(t)^2 for linear u(t) from u0 to u1 over length dx."""
    return dx * (u0 * u0 + u0 * u1 + u1 * u1) / 3.0


def compute_piecewise_linear_exact_metrics(
    e_a: Sequence[float],
    d_a: Sequence[float],
    e_b: Sequence[float],
    d_b: Sequence[float],
    lo: float,
    hi: float,
) -> Dict[str, Any]:
    """Analytical piecewise-linear L1, L2, Linf, and integrated states on [lo, hi].

    Splits interior zero crossings of (D_A - D_B), D_A, and D_B analytically and
    integrates piecewise-linear |u(E)| and u(E)^2 exactly on each merged segment
    (`exact_piecewise_linear`). Kept separate from the default `sampled_knot_trapezoidal`
    estimator so historical sampled-knot estimates remain preserved verbatim.
    """
    xs = _merged_breakpoints(e_a, e_b, lo, hi)
    if len(xs) < 2:
        raise ComparatorError("DEGENERATE_WINDOW", f"Window [{lo}, {hi}] has fewer than 2 grid points")
    fa = [_interp_linear(e_a, d_a, x) for x in xs]
    fb = [_interp_linear(e_b, d_b, x) for x in xs]

    int_a = _trapz(xs, fa)
    int_b = _trapz(xs, fb)
    int_diff_abs = 0.0
    norm_a1 = 0.0
    norm_b1 = 0.0
    int_diff_sq = 0.0
    norm_a2_sq = 0.0
    norm_b2_sq = 0.0
    for i in range(len(xs) - 1):
        dx = xs[i + 1] - xs[i]
        a0, a1 = fa[i], fa[i + 1]
        b0, b1 = fb[i], fb[i + 1]
        int_diff_abs += _integrate_linear_abs_segment(dx, a0 - b0, a1 - b1)
        norm_a1 += _integrate_linear_abs_segment(dx, a0, a1)
        norm_b1 += _integrate_linear_abs_segment(dx, b0, b1)
        int_diff_sq += _integrate_linear_sq_segment(dx, a0 - b0, a1 - b1)
        norm_a2_sq += _integrate_linear_sq_segment(dx, a0, a1)
        norm_b2_sq += _integrate_linear_sq_segment(dx, b0, b1)

    denom_l1 = 0.5 * (norm_a1 + norm_b1)
    if denom_l1 <= 0.0:
        raise ComparatorError("ZERO_DOS_NORM", f"Zero L1 normalization integral on [{lo}, {hi}]")
    l1_rel = int_diff_abs / denom_l1

    denom_l2 = math.sqrt(0.5 * (norm_a2_sq + norm_b2_sq))
    l2_rel = math.sqrt(int_diff_sq) / denom_l2 if denom_l2 > 0.0 else 0.0

    # For piecewise-linear functions, |A(E) - B(E)| attains its maximum at a merged knot.
    diff_abs = [abs(a - b) for a, b in zip(fa, fb)]
    max_abs = max(diff_abs)
    ref_peak = max(max(abs(a) for a in fa), max(abs(b) for b in fb))
    linf_rel = max_abs / ref_peak if ref_peak > 0.0 else 0.0

    return {
        "integration_convention": INTEGRATION_CONVENTION_EXACT_PWL,
        "window_ha": [lo, hi],
        "n_grid_points": len(xs),
        "l1_rel": l1_rel,
        "l1_pct": 100.0 * l1_rel,
        "l2_rel": l2_rel,
        "l2_pct": 100.0 * l2_rel,
        "linf_rel": linf_rel,
        "linf_pct": 100.0 * linf_rel,
        "max_abs_diff_per_ha": max_abs,
        "integrated_states_a": int_a,
        "integrated_states_b": int_b,
        "integrated_states_diff": int_a - int_b,
    }


def _parse_window_bounds(raw: Any, name: str) -> Tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ComparatorError("INVALID_WINDOW_SPEC", f"Window {name!r} must be [lo_ha, hi_ha], got {raw!r}")
    lo = _require_finite(raw[0], f"{name}[0]")
    hi = _require_finite(raw[1], f"{name}[1]")
    if hi <= lo:
        raise ComparatorError("INVALID_WINDOW_SPEC", f"Window {name!r} has lo={lo} >= hi={hi}")
    return lo, hi


def _intersect_overlap(
    common_lo: float,
    common_hi: float,
    req_lo: float,
    req_hi: float,
    min_overlap_ha: float,
    label: str,
) -> Tuple[float, float]:
    lo = max(common_lo, req_lo)
    hi = min(common_hi, req_hi)
    if hi - lo < min_overlap_ha:
        raise ComparatorError(
            "INSUFFICIENT_OVERLAP",
            f"Window {label!r} effective overlap [{lo:.6f}, {hi:.6f}] Ha (width {hi - lo:.6f}) < min_overlap_ha={min_overlap_ha:.6f}",
        )
    return lo, hi


def run_comparison(config: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
    """Execute the validated three-way (or N-way) KKR DOS comparison fail-closed."""
    if not isinstance(config, dict):
        raise ComparatorError("INVALID_CONFIG", "Top-level config must be a JSON object")

    _check_no_energy_shift(config, "config")

    mode = config.get("comparison_mode")
    if mode not in VALID_MODES:
        raise ComparatorError(
            "INVALID_COMPARISON_MODE",
            f"comparison_mode must be one of {VALID_MODES}, got {mode!r}",
        )

    target_eta_ha = _require_finite(config.get("eta_ha", DEFAULT_ETA_HA), "config.eta_ha")
    if target_eta_ha <= 0.0:
        raise ComparatorError("INVALID_ETA", f"config.eta_ha must be > 0, got {target_eta_ha}")
    eta_tol_ha = _require_finite(config.get("eta_tol_ha", DEFAULT_ETA_TOL_HA), "config.eta_tol_ha")
    if eta_tol_ha < 0.0:
        raise ComparatorError("INVALID_ETA_TOL", f"config.eta_tol_ha must be >= 0, got {eta_tol_ha}")
    min_overlap_ha = _require_finite(config.get("min_overlap_ha", DEFAULT_MIN_OVERLAP_HA), "config.min_overlap_ha")
    if min_overlap_ha <= 0.0:
        raise ComparatorError("INVALID_MIN_OVERLAP", f"config.min_overlap_ha must be > 0, got {min_overlap_ha}")

    required_components = list(config.get("required_components", []))
    is_cpa_alloy = bool(config.get("is_cpa_alloy", len(required_components) >= 2))

    raw_datasets = config.get("datasets")
    if not isinstance(raw_datasets, list) or len(raw_datasets) < 2:
        raise ComparatorError("INSUFFICIENT_DATASETS", "config.datasets must contain at least 2 entries")

    datasets: List[Dict[str, Any]] = []
    seen_names = set()
    for entry in raw_datasets:
        if not isinstance(entry, dict):
            raise ComparatorError("INVALID_DATASET_ENTRY", "Each dataset entry must be a JSON object")
        ds = _load_dataset_entry(
            entry=entry,
            base_dir=base_dir,
            comparison_mode=mode,
            target_eta_ha=target_eta_ha,
            eta_tol_ha=eta_tol_ha,
            is_cpa_alloy=is_cpa_alloy,
            required_components=required_components,
        )
        if ds["name"] in seen_names:
            raise ComparatorError("DUPLICATE_DATASET_NAME", f"Duplicate dataset name {ds['name']!r}")
        seen_names.add(ds["name"])
        datasets.append(ds)

    common_lo = max(ds["energies_axis_ha"][0] for ds in datasets)
    common_hi = min(ds["energies_axis_ha"][-1] for ds in datasets)
    if common_hi - common_lo < min_overlap_ha:
        raise ComparatorError(
            "INSUFFICIENT_OVERLAP",
            f"Common energy overlap [{common_lo:.6f}, {common_hi:.6f}] Ha (width {common_hi - common_lo:.6f}) < min_overlap_ha={min_overlap_ha:.6f}",
        )

    # Determine primary valence window
    if "valence_window_ha" in config and config["valence_window_ha"] is not None:
        v_req_lo, v_req_hi = _parse_window_bounds(config["valence_window_ha"], "valence_window_ha")
        val_lo, val_hi = _intersect_overlap(common_lo, common_hi, v_req_lo, v_req_hi, min_overlap_ha, "valence")
    else:
        val_lo, val_hi = common_lo, common_hi

    # Separate semicore windows (explicitly decoupled from valence!)
    semicore_spec = config.get("semicore_windows_ha", {})
    if not isinstance(semicore_spec, dict):
        raise ComparatorError("INVALID_SEMICORE_SPEC", "semicore_windows_ha must be a JSON object")
    semicore_bounds: Dict[str, Tuple[float, float]] = {}
    for wname, wraw in semicore_spec.items():
        s_req_lo, s_req_hi = _parse_window_bounds(wraw, f"semicore_windows_ha.{wname}")
        s_lo, s_hi = _intersect_overlap(common_lo, common_hi, s_req_lo, s_req_hi, min_overlap_ha, f"semicore:{wname}")
        # Strict decoupling check: semicore window must not overlap valence window interior
        if min(s_hi, val_hi) - max(s_lo, val_lo) > 1e-12:
            raise ComparatorError(
                "SEMICORE_VALENCE_OVERLAP",
                f"Semicore window {wname!r} [{s_lo:.6f}, {s_hi:.6f}] overlaps valence window [{val_lo:.6f}, {val_hi:.6f}]; semicore must remain strictly decoupled",
            )
        semicore_bounds[wname] = (s_lo, s_hi)

    # Optional valence subwindows (e.g., d_band)
    sub_spec = config.get("subwindows_ha", {})
    if not isinstance(sub_spec, dict):
        raise ComparatorError("INVALID_SUBWINDOW_SPEC", "subwindows_ha must be a JSON object")
    sub_bounds: Dict[str, Tuple[float, float]] = {}
    for wname, wraw in sub_spec.items():
        sub_req_lo, sub_req_hi = _parse_window_bounds(wraw, f"subwindows_ha.{wname}")
        sub_bounds[wname] = _intersect_overlap(val_lo, val_hi, sub_req_lo, sub_req_hi, min_overlap_ha, f"subwindow:{wname}")

    def eval_all_pairs(lo: float, hi: float) -> Dict[str, Any]:
        pairs: Dict[str, Any] = {}
        for i in range(len(datasets)):
            for j in range(i + 1, len(datasets)):
                a, b = datasets[i], datasets[j]
                pkey = f"{a['name']}_vs_{b['name']}"
                entry_res: Dict[str, Any] = {
                    "total": compute_curve_metrics(
                        a["energies_axis_ha"], a["total_dos_ha"],
                        b["energies_axis_ha"], b["total_dos_ha"],
                        lo, hi,
                    )
                }
                if required_components:
                    entry_res["components"] = {}
                    for comp in required_components:
                        entry_res["components"][comp] = compute_curve_metrics(
                            a["energies_axis_ha"], a["components_dos_ha"][comp],
                            b["energies_axis_ha"], b["components_dos_ha"][comp],
                            lo, hi,
                        )
                pairs[pkey] = entry_res
        return pairs

    valence_result = {"window_ha": [val_lo, val_hi], "pairwise": eval_all_pairs(val_lo, val_hi)}
    semicore_results = {
        wname: {"window_ha": [s_lo, s_hi], "pairwise": eval_all_pairs(s_lo, s_hi)}
        for wname, (s_lo, s_hi) in semicore_bounds.items()
    }
    subwindow_results = {
        wname: {"window_ha": [s_lo, s_hi], "pairwise": eval_all_pairs(s_lo, s_hi)}
        for wname, (s_lo, s_hi) in sub_bounds.items()
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "system": config.get("system", "unspecified"),
        "comparison_mode": mode,
        "integration_convention": INTEGRATION_CONVENTION_SAMPLED,
        "integration_note": "Pointwise |D_A - D_B| and (D_A - D_B)^2 integrated with the trapezoidal rule over the union of sample knots (no interior crossing subdivision).",
        "energy_axis": "E - E_F (Ha)" if mode == "independent_scf_own_ef" else "E_abs (Ha, fixed energy zero)",
        "eta_ha": target_eta_ha,
        "eta_tol_ha": eta_tol_ha,
        "energy_shift_ha": 0.0,
        "fitted_energy_shift_forbidden": True,
        "is_cpa_alloy": is_cpa_alloy,
        "required_components": required_components,
        "common_overlap_ha": [common_lo, common_hi],
        "datasets": [
            {
                "name": ds["name"],
                "format": ds["format"],
                "eta_ha": ds["eta_ha"],
                "e_fermi_ha": ds["e_fermi_ha"],
                "n_points": len(ds["energies_axis_ha"]),
                "file_sha256": ds["file_sha256"],
            }
            for ds in datasets
        ],
        "valence": valence_result,
        "semicore_windows": semicore_results,
        "subwindows": subwindow_results,
    }


def render_markdown(result: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"# KKR / KKR-CPA Three-Way DOS Comparison — `{result['system']}`",
        "",
        f"- **Comparison mode**: `{result['comparison_mode']}` (`{result['energy_axis']}`)",
        f"- **Quadrature convention**: `{result['integration_convention']}` (pointwise sampled-knot trapezoidal estimate on the union of sample knots)",
        f"- **Broadening**: `eta = {result['eta_ha']:.6f} Ha` (tol `{result['eta_tol_ha']:.1e} Ha`), **energy shift**: `0.0 Ha` (fitted shifts forbidden)",
        f"- **Common overlap**: `[{result['common_overlap_ha'][0]:.6f}, {result['common_overlap_ha'][1]:.6f}] Ha`",
        "",
        "## Valence Window",
        "",
        f"Window: `[{result['valence']['window_ha'][0]:.6f}, {result['valence']['window_ha'][1]:.6f}] Ha`",
        "",
        "| Pair | Channel | `L1 (%)` | `L2 (%)` | `Linf (%)` | `N_A` | `N_B` | `ΔN` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pkey, pdata in result["valence"]["pairwise"].items():
        t = pdata["total"]
        lines.append(
            f"| `{pkey}` | `total` | `{t['l1_pct']:.4f}%` | `{t['l2_pct']:.4f}%` | `{t['linf_pct']:.4f}%` | "
            f"`{t['integrated_states_a']:.6f}` | `{t['integrated_states_b']:.6f}` | `{t['integrated_states_diff']:+.6f}` |"
        )
        for comp, cdata in pdata.get("components", {}).items():
            lines.append(
                f"| `{pkey}` | `{comp}` | `{cdata['l1_pct']:.4f}%` | `{cdata['l2_pct']:.4f}%` | `{cdata['linf_pct']:.4f}%` | "
                f"`{cdata['integrated_states_a']:.6f}` | `{cdata['integrated_states_b']:.6f}` | `{cdata['integrated_states_diff']:+.6f}` |"
            )
    if result["semicore_windows"]:
        lines.append("")
        lines.append("## Decoupled Semicore Windows")
        for wname, wdata in result["semicore_windows"].items():
            lines.append("")
            lines.append(f"### `{wname}` (`[{wdata['window_ha'][0]:.6f}, {wdata['window_ha'][1]:.6f}] Ha`)")
            lines.append("")
            lines.append("| Pair | Channel | `L1 (%)` | `L2 (%)` | `Linf (%)` | `N_A` | `N_B` |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for pkey, pdata in wdata["pairwise"].items():
                t = pdata["total"]
                lines.append(
                    f"| `{pkey}` | `total` | `{t['l1_pct']:.4f}%` | `{t['l2_pct']:.4f}%` | `{t['linf_pct']:.4f}%` | "
                    f"`{t['integrated_states_a']:.6f}` | `{t['integrated_states_b']:.6f}` |"
                )
                for comp, cdata in pdata.get("components", {}).items():
                    lines.append(
                        f"| `{pkey}` | `{comp}` | `{cdata['l1_pct']:.4f}%` | `{cdata['l2_pct']:.4f}%` | `{cdata['linf_pct']:.4f}%` | "
                        f"`{cdata['integrated_states_a']:.6f}` | `{cdata['integrated_states_b']:.6f}` |"
                    )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed three-way KKR/KKR-CPA DOS comparator (pure stdlib). "
            "Computes sampled-knot trapezoidal L1/L2 estimates (convention: sampled_knot_trapezoidal) "
            "pointwise over the union of sample knots with zero fitted energy shift."
        )
    )
    parser.add_argument("--config", required=True, help="Path to JSON comparison specification.")
    parser.add_argument("--out-json", default=None, help="Optional output path for structured JSON report.")
    parser.add_argument("--out-md", default=None, help="Optional output path for Markdown summary.")
    parser.add_argument(
        "--energy-shift-ha",
        type=float,
        default=0.0,
        help="Must remain 0.0; any nonzero value fails closed.",
    )
    parser.add_argument(
        "--fit-shift",
        action="store_true",
        help="Forbidden flag; supplying it fails closed.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.fit_shift:
            raise ComparatorError(
                "ENERGY_SHIFT_FITTING_FORBIDDEN",
                "--fit-shift is forbidden; energy_shift_ha must remain exactly 0.0",
            )
        if not math.isfinite(args.energy_shift_ha) or args.energy_shift_ha != 0.0:
            raise ComparatorError(
                "NONZERO_ENERGY_SHIFT_FORBIDDEN",
                f"--energy-shift-ha={args.energy_shift_ha!r} != 0.0 is forbidden",
            )
        cfg_path = Path(args.config).resolve()
        if not cfg_path.is_file():
            raise ComparatorError("CONFIG_NOT_FOUND", f"Config file not found: {cfg_path}")
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        result = run_comparison(config, cfg_path.parent)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(render_markdown(result), encoding="utf-8")
        if not args.out_json:
            print(json.dumps(result, indent=2))
        return 0
    except ComparatorError as err:
        payload = {"status": "error", "error_code": err.code, "message": err.message}
        print(json.dumps(payload, indent=2), file=sys.stderr)
        return 2
    except json.JSONDecodeError as err:
        payload = {"status": "error", "error_code": "INVALID_JSON", "message": str(err)}
        print(json.dumps(payload, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
