"""Track C multiscale embedding orchestrators: Subtractive QM/MLIP and DFT-CES(2).

Implements ADR 0064 and ADR 0017 with minimal dependencies:
- Works natively with NumPy when installed (returning ``numpy.ndarray`` values),
  and includes a pure-Python fallback so core geometry, cube I/O, subtractive
  projection, and DFT-CES fixed-point loops run even without NumPy.
- ASE is strictly optional: ``SubtractiveQMMM`` subclasses
  ``ase.calculators.calculator.Calculator`` when ASE is installed and always
  provides a standalone ``calculate_arrays(...)`` core.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import numpy as _np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised when numpy is absent
    _np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    from ase import Atoms as _AseAtoms
    from ase.calculators.calculator import (
        Calculator as _AseCalculator,
        PropertyNotImplementedError as _PropertyNotImplementedError,
        all_changes as _ase_all_changes,
    )

    HAS_ASE = True
except ImportError:  # pragma: no cover - exercised when ase is absent
    _AseAtoms = None  # type: ignore[assignment]
    _AseCalculator = object
    _PropertyNotImplementedError = NotImplementedError  # type: ignore[assignment]
    _ase_all_changes = ["positions", "numbers", "cell", "pbc", "initial_charges", "initial_magmoms"]
    HAS_ASE = False


__all__ = [
    "HAS_ASE",
    "HAS_NUMPY",
    "LinkAtom",
    "MmChargeSite",
    "SubtractiveResult",
    "SubtractiveQMMM",
    "CubeGrid",
    "CesQmOutput",
    "CesMdOutput",
    "CesIterationRecord",
    "CesConvergenceCertificate",
    "CesResult",
    "DftCesDriver",
    "BaandiCliCesQmRunner",
    "build_core_subsystem",
    "project_subtractive_forces",
    "read_cube_grid",
    "write_cube_grid",
]


# ---------------------------------------------------------------------------
# Internal numerical helpers (NumPy + pure-Python stdlib fallback)
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_vec3_rows(array: Any, *, name: str) -> List[List[float]]:
    if HAS_NUMPY and isinstance(array, _np.ndarray):
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(f"{name} must have shape (N, 3), got {array.shape}")
        rows = [[float(x) for x in row] for row in array.tolist()]
    else:
        rows = []
        for row in array:
            vals = [float(x) for x in row]
            if len(vals) != 3:
                raise ValueError(f"{name} rows must have length 3, got {len(vals)}")
            rows.append(vals)
    for row in rows:
        for val in row:
            if not math.isfinite(val):
                raise ValueError(f"{name} contains non-finite value {val!r}")
    return rows


def _to_cell_3x3(cell: Any, *, name: str = "cell") -> List[List[float]]:
    """Normalize a 3x3 row-vector lattice matrix or 3-length orthorhombic box."""
    if HAS_NUMPY and isinstance(cell, _np.ndarray):
        raw = cell.tolist()
    else:
        raw = list(cell)
    if len(raw) != 3:
        raise ValueError(f"{name} must have 3 lattice vectors, got length {len(raw)}")
    if not isinstance(raw[0], (list, tuple)) and not (HAS_NUMPY and isinstance(raw[0], _np.ndarray)):
        # Orthorhombic shorthand [Lx, Ly, Lz]
        diag = [float(x) for x in raw]
        rows = [
            [diag[0], 0.0, 0.0],
            [0.0, diag[1], 0.0],
            [0.0, 0.0, diag[2]],
        ]
    else:
        rows = []
        for row in raw:
            vals = [float(x) for x in row]
            if len(vals) != 3:
                raise ValueError(f"{name} must be 3x3, got row of length {len(vals)}")
            rows.append(vals)
    for row in rows:
        for val in row:
            if not math.isfinite(val):
                raise ValueError(f"{name} contains non-finite value {val!r}")
    return rows


def _normalize_pbc(pbc: Any) -> Tuple[bool, bool, bool]:
    if pbc is None:
        return (False, False, False)
    if isinstance(pbc, bool):
        return (pbc, pbc, pbc)
    if HAS_NUMPY and isinstance(pbc, _np.bool_):
        flag = bool(pbc)
        return (flag, flag, flag)
    items = [bool(x) for x in pbc]
    if len(items) != 3:
        raise ValueError(f"pbc must be a bool or length-3 sequence, got length {len(items)}")
    return (items[0], items[1], items[2])


def _det3(m: Sequence[Sequence[float]]) -> float:
    a, b, c = m[0], m[1], m[2]
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _inv3(m: Sequence[Sequence[float]]) -> List[List[float]]:
    det = _det3(m)
    if not math.isfinite(det) or abs(det) <= 1e-15:
        raise ValueError(f"singular 3x3 cell matrix (det={det!r})")
    inv_det = 1.0 / det
    a, b, c = m[0], m[1], m[2]
    return [
        [
            (b[1] * c[2] - b[2] * c[1]) * inv_det,
            (a[2] * c[1] - a[1] * c[2]) * inv_det,
            (a[1] * b[2] - a[2] * b[1]) * inv_det,
        ],
        [
            (b[2] * c[0] - b[0] * c[2]) * inv_det,
            (a[0] * c[2] - a[2] * c[0]) * inv_det,
            (a[2] * b[0] - a[0] * b[2]) * inv_det,
        ],
        [
            (b[0] * c[1] - b[1] * c[0]) * inv_det,
            (a[1] * c[0] - a[0] * c[1]) * inv_det,
            (a[0] * b[1] - a[1] * b[0]) * inv_det,
        ],
    ]


def _vec_mat3(v: Sequence[float], m: Sequence[Sequence[float]]) -> List[float]:
    """Row vector v @ 3x3 matrix m."""
    return [
        v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
        v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
        v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
    ]


def _as_2d_output(rows: List[List[float]]) -> Any:
    if HAS_NUMPY:
        return _np.asarray(rows, dtype=float)
    return [list(r) for r in rows]


def _as_3d_output(flat: Sequence[float], dims: Tuple[int, int, int]) -> Any:
    nx, ny, nz = dims
    if HAS_NUMPY:
        return _np.asarray(flat, dtype=float).reshape((nx, ny, nz))
    out: List[List[List[float]]] = []
    idx = 0
    for _ in range(nx):
        plane: List[List[float]] = []
        for _ in range(ny):
            row = [float(flat[idx + k]) for k in range(nz)]
            idx += nz
            plane.append(row)
        out.append(plane)
    return out


def _flatten_3d(grid: Any, *, name: str) -> Tuple[Tuple[int, int, int], List[float]]:
    if HAS_NUMPY and isinstance(grid, _np.ndarray):
        if grid.ndim != 3:
            raise ValueError(f"{name} must be a 3D grid, got ndim={grid.ndim}")
        dims = (int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2]))
        if min(dims) <= 0:
            raise ValueError(f"{name} dimensions must be positive, got {dims}")
        flat = [float(v) for v in grid.ravel(order="C").tolist()]
    else:
        planes = list(grid)
        nx = len(planes)
        if nx <= 0:
            raise ValueError(f"{name} dimensions must be positive")
        ny = len(planes[0])
        if ny <= 0:
            raise ValueError(f"{name} dimensions must be positive")
        nz = len(planes[0][0])
        if nz <= 0:
            raise ValueError(f"{name} dimensions must be positive")
        dims = (nx, ny, nz)
        flat = []
        for plane in planes:
            if len(plane) != ny:
                raise ValueError(f"{name} is ragged along axis 1")
            for row in plane:
                if len(row) != nz:
                    raise ValueError(f"{name} is ragged along axis 2")
                for v in row:
                    flat.append(float(v))
    for v in flat:
        if not math.isfinite(v):
            raise ValueError(f"{name} contains non-finite value {v!r}")
    return dims, flat


def _solve_linear_small(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Solve small dense linear system A x = b; returns None if singular."""
    n = len(b)
    if HAS_NUMPY:
        try:
            sol = _np.linalg.solve(_np.asarray(a, dtype=float), _np.asarray(b, dtype=float))
        except _np.linalg.LinAlgError:
            return None
        vals = [float(x) for x in sol.tolist()]
        if not all(math.isfinite(x) for x in vals):
            return None
        return vals
    # Gaussian elimination with partial pivoting (pure Python fallback).
    m = [list(row) + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(m[r][col]))
        pivot = m[pivot_row][col]
        if not math.isfinite(pivot) or abs(pivot) <= 1e-15:
            return None
        if pivot_row != col:
            m[col], m[pivot_row] = m[pivot_row], m[col]
        inv_p = 1.0 / m[col][col]
        for r in range(col + 1, n):
            factor = m[r][col] * inv_p
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        rhs = m[r][n]
        for c in range(r + 1, n):
            rhs -= m[r][c] * x[c]
        val = rhs / m[r][r]
        if not math.isfinite(val):
            return None
        x[r] = val
    return x


def _diff_metrics(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Return (max_abs, rms) between two flat vectors of equal length."""
    if len(a) != len(b):
        raise ValueError(f"grid length mismatch: {len(a)} vs {len(b)}")
    if not a:
        return (0.0, 0.0)
    max_abs = 0.0
    sq_sum = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
        sq_sum += d * d
    return (max_abs, math.sqrt(sq_sum / len(a)))


def _minimum_image_displacement(
    r_q: Sequence[float],
    r_m: Sequence[float],
    cell: Optional[List[List[float]]],
    cell_inv: Optional[List[List[float]]],
    pbc: Tuple[bool, bool, bool],
) -> List[float]:
    """Exact minimum-image displacement (R_M - R_Q) under open or triclinic PBC."""
    d = [r_m[0] - r_q[0], r_m[1] - r_q[1], r_m[2] - r_q[2]]
    if not any(pbc):
        return d
    assert cell is not None and cell_inv is not None
    df = _vec_mat3(d, cell_inv)
    base_shift = [
        math.floor(df[k] + 0.5) if pbc[k] else 0
        for k in range(3)
    ]
    # Search the 3x3x3 neighborhood around round(df) along periodic axes so
    # even strongly skew triclinic cells select the true shortest image.
    offsets = [(-1, 0, 1) if pbc[k] else (0,) for k in range(3)]
    best_vec = d
    best_norm2 = math.inf
    for o0 in offsets[0]:
        s0 = float(base_shift[0] + o0)
        for o1 in offsets[1]:
            s1 = float(base_shift[1] + o1)
            for o2 in offsets[2]:
                s2 = float(base_shift[2] + o2)
                shift_cart = _vec_mat3((s0, s1, s2), cell)
                cand = [
                    d[0] - shift_cart[0],
                    d[1] - shift_cart[1],
                    d[2] - shift_cart[2],
                ]
                norm2 = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2]
                if norm2 < best_norm2:
                    best_norm2 = norm2
                    best_vec = cand
    return best_vec


# ---------------------------------------------------------------------------
# Pillar 3: Subtractive QM/MLIP & Link-Atom Embedding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinkAtom:
    """Affine capping link atom placed along a severed QM-MM covalent bond.

    The link atom position is ``R_L = (1 - ratio) * R_Q + ratio * R_M_img``,
    where ``R_M_img`` is the minimum-image unwrapped MM host relative to ``R_Q``.
    """

    qm_index: int
    mm_index: int
    ratio: float = 0.723
    symbol: str = "H"

    def __post_init__(self) -> None:
        if not _is_int(self.qm_index) or self.qm_index < 0:
            raise ValueError(f"qm_index must be a non-negative int, got {self.qm_index!r}")
        if not _is_int(self.mm_index) or self.mm_index < 0:
            raise ValueError(f"mm_index must be a non-negative int, got {self.mm_index!r}")
        if self.qm_index == self.mm_index:
            raise ValueError(f"qm_index and mm_index must differ (both {self.qm_index})")
        if not isinstance(self.ratio, (int, float)) or isinstance(self.ratio, bool):
            raise ValueError(f"ratio must be a real number, got {self.ratio!r}")
        ratio_f = float(self.ratio)
        if not math.isfinite(ratio_f) or not (0.0 < ratio_f < 1.0):
            raise ValueError(f"ratio must satisfy 0.0 < ratio < 1.0, got {self.ratio!r}")
        object.__setattr__(self, "ratio", ratio_f)
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError(f"symbol must be a non-empty string, got {self.symbol!r}")


@dataclass(frozen=True)
class MmChargeSite:
    """External MM point/Gaussian charge site passed to electrostatic-embedding calculators."""

    index: int
    position: Tuple[float, float, float]
    charge: float
    sigma: float = 0.0


def _validate_partition(
    n_full: int,
    qm_indices: Sequence[int],
    link_atoms: Sequence[LinkAtom],
) -> Tuple[Tuple[int, ...], Tuple[LinkAtom, ...]]:
    qm_tuple = tuple(qm_indices)
    if not qm_tuple:
        raise ValueError("qm_indices must be non-empty")
    seen_qm: set[int] = set()
    for idx in qm_tuple:
        if not _is_int(idx) or not (0 <= idx < n_full):
            raise ValueError(f"qm index {idx!r} out of range for {n_full} atoms")
        if idx in seen_qm:
            raise ValueError(f"duplicate qm index {idx}")
        seen_qm.add(idx)

    link_tuple = tuple(link_atoms)
    seen_pairs: set[Tuple[int, int]] = set()
    for la in link_tuple:
        if not isinstance(la, LinkAtom):
            raise TypeError(f"link_atoms entries must be LinkAtom, got {type(la).__name__}")
        if la.qm_index not in seen_qm:
            raise ValueError(f"link atom qm_index={la.qm_index} is not in qm_indices")
        if not (0 <= la.mm_index < n_full):
            raise ValueError(f"link atom mm_index={la.mm_index} out of range for {n_full} atoms")
        if la.mm_index in seen_qm:
            raise ValueError(f"link atom mm_index={la.mm_index} must not be in qm_indices")
        pair = (la.qm_index, la.mm_index)
        if pair in seen_pairs:
            raise ValueError(f"duplicate link atom bond {pair}")
        seen_pairs.add(pair)
    return qm_tuple, link_tuple


def build_core_subsystem(
    positions: Any,
    symbols: Sequence[str],
    cell: Optional[Any],
    pbc: Any,
    qm_indices: Sequence[int],
    link_atoms: Sequence[LinkAtom] = (),
) -> Tuple[Any, List[str], Dict[int, int], Dict[int, LinkAtom]]:
    """Build capped QM core coordinates and index maps with PBC unwrapping.

    Parameters
    ----------
    positions:
        Full-system Cartesian coordinates of shape ``(N, 3)``.
    symbols:
        Full-system chemical symbols of length ``N``.
    cell:
        Optional ``(3, 3)`` row-vector lattice matrix (or ``[Lx, Ly, Lz]``).
        Required whenever any component of ``pbc`` is True.
    pbc:
        ``bool``, length-3 sequence of ``bool``, or ``None``.
    qm_indices:
        Ordered full-system indices of QM atoms.
    link_atoms:
        Sequence of :class:`LinkAtom` descriptors for severed QM-MM bonds.
        Shared frontier QM (or MM) atoms with multiple link bonds are supported.

    Returns
    -------
    core_positions:
        Array of shape ``(len(qm_indices) + len(link_atoms), 3)`` with QM atoms
        first (in ``qm_indices`` order) followed by link atoms (in ``link_atoms``
        order).
    core_symbols:
        List of chemical symbols for the capped core.
    qm_map:
        Mapping ``{full_qm_index: core_index}``.
    link_map:
        Mapping ``{core_link_index: LinkAtom}``.
    """
    pos_rows = _to_vec3_rows(positions, name="positions")
    sym_list = list(symbols)
    n_full = len(pos_rows)
    if len(sym_list) != n_full:
        raise ValueError(f"symbols length {len(sym_list)} != positions length {n_full}")
    qm_tuple, link_tuple = _validate_partition(n_full, qm_indices, link_atoms)
    pbc_flags = _normalize_pbc(pbc)

    cell_3x3: Optional[List[List[float]]] = None
    cell_inv: Optional[List[List[float]]] = None
    if any(pbc_flags):
        if cell is None:
            raise ValueError("cell is required when pbc is enabled")
        cell_3x3 = _to_cell_3x3(cell, name="cell")
        cell_inv = _inv3(cell_3x3)
    elif cell is not None:
        # Validate cell finiteness if supplied even under open BC.
        _to_cell_3x3(cell, name="cell")

    core_rows: List[List[float]] = []
    core_symbols: List[str] = []
    qm_map: Dict[int, int] = {}
    link_map: Dict[int, LinkAtom] = {}

    for core_idx, full_q in enumerate(qm_tuple):
        qm_map[full_q] = core_idx
        core_rows.append(list(pos_rows[full_q]))
        core_symbols.append(sym_list[full_q])

    n_qm = len(qm_tuple)
    for link_offset, la in enumerate(link_tuple):
        r_q = pos_rows[la.qm_index]
        r_m = pos_rows[la.mm_index]
        d_mic = _minimum_image_displacement(r_q, r_m, cell_3x3, cell_inv, pbc_flags)
        r_l = [
            r_q[0] + la.ratio * d_mic[0],
            r_q[1] + la.ratio * d_mic[1],
            r_q[2] + la.ratio * d_mic[2],
        ]
        core_rows.append(r_l)
        core_symbols.append(la.symbol)
        link_map[n_qm + link_offset] = la

    return _as_2d_output(core_rows), core_symbols, qm_map, link_map


def project_subtractive_forces(
    f_low_full: Any,
    f_high_core: Any,
    f_low_core: Any,
    qm_indices: Sequence[int],
    link_atoms: Sequence[LinkAtom] = (),
) -> Any:
    """Exact chain-rule force projection for subtractive QM/MLIP with link atoms.

    Computes:
    - ``F_I^tot = F_I^{low,full} + dF_I^{core} + sum_{l: Q_l = I} (1 - g_l) dF_{L_l}^{core}``
    - ``F_J^tot = F_J^{low,full} + sum_{l: M_l = J} g_l dF_{L_l}^{core}``
    where ``dF^{core} = F^{high,core} - F^{low,core}``.

    Shared frontier atoms participating in multiple link bonds accumulate all
    corresponding link-atom projections identically.
    """
    low_full = _to_vec3_rows(f_low_full, name="f_low_full")
    high_core = _to_vec3_rows(f_high_core, name="f_high_core")
    low_core = _to_vec3_rows(f_low_core, name="f_low_core")

    n_full = len(low_full)
    qm_tuple, link_tuple = _validate_partition(n_full, qm_indices, link_atoms)
    n_qm = len(qm_tuple)
    n_core = n_qm + len(link_tuple)

    if len(high_core) != n_core:
        raise ValueError(f"f_high_core has {len(high_core)} atoms, expected {n_core}")
    if len(low_core) != n_core:
        raise ValueError(f"f_low_core has {len(low_core)} atoms, expected {n_core}")

    f_tot = [list(row) for row in low_full]
    df_core = [
        [high_core[i][c] - low_core[i][c] for c in range(3)]
        for i in range(n_core)
    ]

    for core_idx, full_q in enumerate(qm_tuple):
        df = df_core[core_idx]
        f_tot[full_q][0] += df[0]
        f_tot[full_q][1] += df[1]
        f_tot[full_q][2] += df[2]

    for link_offset, la in enumerate(link_tuple):
        df_l = df_core[n_qm + link_offset]
        w_q = 1.0 - la.ratio
        w_m = la.ratio
        f_tot[la.qm_index][0] += w_q * df_l[0]
        f_tot[la.qm_index][1] += w_q * df_l[1]
        f_tot[la.qm_index][2] += w_q * df_l[2]
        f_tot[la.mm_index][0] += w_m * df_l[0]
        f_tot[la.mm_index][1] += w_m * df_l[1]
        f_tot[la.mm_index][2] += w_m * df_l[2]

    return _as_2d_output(f_tot)


@dataclass(frozen=True)
class SubtractiveResult:
    """Result of a subtractive QM/MLIP calculation."""

    energy: float
    forces: Optional[Any]
    decomposition: Dict[str, float]
    core_positions: Any
    core_symbols: List[str]
    qm_map: Dict[int, int]
    link_map: Dict[int, LinkAtom]


def _is_ase_calculator(calc: Any) -> bool:
    if HAS_ASE and isinstance(calc, _AseCalculator):
        return True
    return hasattr(calc, "get_potential_energy") and hasattr(calc, "calculate")


def _callable_accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _calc_supports_mm_charges(calc: Any) -> bool:
    if hasattr(calc, "supports_mm_charges"):
        return bool(calc.supports_mm_charges)
    if hasattr(calc, "set_mm_charges") and callable(calc.set_mm_charges):
        return True
    if hasattr(calc, "calculate_arrays") and _callable_accepts_kwarg(calc.calculate_arrays, "mm_charges"):
        return True
    if _is_ase_calculator(calc):
        if _callable_accepts_kwarg(calc.calculate, "mm_charges"):
            return True
        params = getattr(calc, "parameters", None)
        if isinstance(params, Mapping) and "mm_charges" in params:
            return True
        return False
    if callable(calc):
        return _callable_accepts_kwarg(calc, "mm_charges")
    return False


def _evaluate_backend(
    calc: Any,
    positions: Any,
    symbols: Sequence[str],
    cell: Optional[Any],
    pbc: Tuple[bool, bool, bool],
    need_forces: bool,
    mm_sites: Optional[List[MmChargeSite]] = None,
) -> Tuple[float, Optional[List[List[float]]], Optional[List[List[float]]]]:
    """Invoke either an ASE Calculator or a standalone array evaluator."""
    if _is_ase_calculator(calc):
        if not HAS_ASE:
            raise RuntimeError("ASE calculator provided but ase is not installed")
        atoms_kwargs: Dict[str, Any] = {
            "symbols": list(symbols),
            "positions": positions,
            "pbc": pbc,
        }
        if cell is not None:
            atoms_kwargs["cell"] = cell
        sub_atoms = _AseAtoms(**atoms_kwargs)
        props = ["energy", "forces"] if need_forces else ["energy"]

        if mm_sites is not None:
            if hasattr(calc, "set_mm_charges") and callable(calc.set_mm_charges):
                calc.set_mm_charges(mm_sites)
                try:
                    calc.calculate(sub_atoms, props, _ase_all_changes)
                finally:
                    calc.set_mm_charges(None)
            elif _callable_accepts_kwarg(calc.calculate, "mm_charges"):
                calc.calculate(sub_atoms, props, _ase_all_changes, mm_charges=mm_sites)
            elif isinstance(getattr(calc, "parameters", None), dict) and (
                "mm_charges" in calc.parameters or getattr(calc, "supports_mm_charges", False)
            ):
                had_key = "mm_charges" in calc.parameters
                prev_val = calc.parameters.get("mm_charges")
                calc.parameters["mm_charges"] = mm_sites
                try:
                    calc.calculate(sub_atoms, props, _ase_all_changes)
                finally:
                    if had_key:
                        calc.parameters["mm_charges"] = prev_val
                    else:
                        calc.parameters.pop("mm_charges", None)
            else:
                raise NotImplementedError(
                    f"calculator {type(calc).__name__} does not support mm_charges"
                )
        else:
            calc.calculate(sub_atoms, props, _ase_all_changes)

        energy = float(calc.results["energy"])
        forces = _to_vec3_rows(calc.results["forces"], name="forces") if need_forces else None
        mm_forces = None
        if mm_sites is not None and len(mm_sites) > 0 and need_forces:
            if "mm_forces" not in calc.results:
                raise RuntimeError(
                    f"calculator {type(calc).__name__} accepted mm_charges but did not populate results['mm_forces']"
                )
            mm_forces = _to_vec3_rows(calc.results["mm_forces"], name="mm_forces")
        return energy, forces, mm_forces

    # Standalone array backend: object with calculate_arrays(...) or direct callable.
    fn = calc.calculate_arrays if hasattr(calc, "calculate_arrays") else calc
    if not callable(fn):
        raise TypeError(f"unsupported calculator backend {type(calc).__name__}")

    kwargs: Dict[str, Any] = {}
    if _callable_accepts_kwarg(fn, "cell"):
        kwargs["cell"] = cell
    if _callable_accepts_kwarg(fn, "pbc"):
        kwargs["pbc"] = pbc
    if mm_sites is not None:
        if not _callable_accepts_kwarg(fn, "mm_charges"):
            raise NotImplementedError(
                f"calculator {type(calc).__name__} does not support mm_charges"
            )
        kwargs["mm_charges"] = mm_sites

    if kwargs:
        out = fn(positions, list(symbols), **kwargs)
    else:
        out = fn(positions, list(symbols), cell, pbc)

    if isinstance(out, Mapping):
        energy = float(out["energy"])
        forces = _to_vec3_rows(out["forces"], name="forces") if need_forces else None
        mm_forces = (
            _to_vec3_rows(out["mm_forces"], name="mm_forces")
            if (mm_sites is not None and need_forces and "mm_forces" in out)
            else None
        )
    elif isinstance(out, tuple) and len(out) == 3:
        energy = float(out[0])
        forces = _to_vec3_rows(out[1], name="forces") if need_forces else None
        mm_forces = _to_vec3_rows(out[2], name="mm_forces") if (mm_sites is not None and need_forces) else None
    elif isinstance(out, tuple) and len(out) == 2:
        energy = float(out[0])
        forces = _to_vec3_rows(out[1], name="forces") if need_forces else None
        mm_forces = None
    else:
        raise TypeError(
            "array calculator must return (energy, forces), (energy, forces, mm_forces), or a results dict"
        )

    if mm_sites is not None and need_forces and len(mm_sites) > 0 and mm_forces is None:
        raise RuntimeError(
            f"calculator {type(calc).__name__} accepted mm_charges but did not return mm_forces"
        )
    return energy, forces, mm_forces


class SubtractiveQMMM(_AseCalculator):
    """ONIOM-style subtractive QM/MLIP calculator with affine link atoms.

    Computes::

        E_tot = E_low(R_full) + E_high(R_core) - E_low(R_core)

    with exact PBC-aware affine link-atom projection and optional electrostatic
    embedding passthrough (subtracting ``low_calc`` MM forces whenever
    ``low_calc`` also accepts ``mm_charges`` so electrostatics are never
    double-counted).

    Subclasses ``ase.calculators.calculator.Calculator`` when ASE is installed.
    """

    implemented_properties = ["energy", "forces"]
    use_cache = False

    def __init__(
        self,
        high_calc: Any,
        low_calc: Any,
        qm_indices: Sequence[int],
        link_atoms: Sequence[LinkAtom] = (),
        *,
        mm_charges: Optional[Union[Mapping[int, float], Sequence[float]]] = None,
        mm_sigma: Optional[Union[float, Mapping[int, float], Sequence[float]]] = None,
        core_cell: Optional[Any] = None,
        core_pbc: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        if HAS_ASE:
            super().__init__(**kwargs)
        else:
            self.results: Dict[str, Any] = {}
            self.atoms: Any = None
            self.parameters: Dict[str, Any] = dict(kwargs)
        if not qm_indices:
            raise ValueError("qm_indices must be non-empty")
        qm_tuple = tuple(qm_indices)
        if len(set(qm_tuple)) != len(qm_tuple):
            raise ValueError("qm_indices must not contain duplicates")
        for idx in qm_tuple:
            if not _is_int(idx) or idx < 0:
                raise ValueError(f"qm_indices must contain non-negative ints, got {idx!r}")
        qm_set = set(qm_tuple)
        link_tuple = tuple(link_atoms)
        for la in link_tuple:
            if not isinstance(la, LinkAtom):
                raise TypeError(f"link_atoms entries must be LinkAtom, got {type(la).__name__}")
            if la.qm_index not in qm_set:
                raise ValueError(f"link atom qm_index={la.qm_index} is not in qm_indices")
            if la.mm_index in qm_set:
                raise ValueError(f"link atom mm_index={la.mm_index} must not be in qm_indices")

        self.high_calc = high_calc
        self.low_calc = low_calc
        self.qm_indices = qm_tuple
        self.link_atoms = link_tuple
        self.mm_charges = mm_charges
        self.mm_sigma = mm_sigma
        self.core_cell = core_cell
        self.core_pbc = core_pbc

    def _resolve_mm_sites(
        self,
        pos_rows: List[List[float]],
    ) -> Optional[List[MmChargeSite]]:
        if self.mm_charges is None:
            return None
        n_full = len(pos_rows)
        qm_set = set(self.qm_indices)
        mm_indices_all = [i for i in range(n_full) if i not in qm_set]

        if isinstance(self.mm_charges, Mapping):
            charge_pairs: List[Tuple[int, float]] = []
            for idx in sorted(self.mm_charges.keys()):
                if not _is_int(idx) or not (0 <= idx < n_full):
                    raise ValueError(f"mm_charges index {idx!r} out of range for {n_full} atoms")
                if idx in qm_set:
                    raise ValueError(f"mm_charges must not specify QM atom index {idx}")
                q = float(self.mm_charges[idx])
                if not math.isfinite(q):
                    raise ValueError(f"mm_charges[{idx}] is non-finite: {q!r}")
                charge_pairs.append((idx, q))
        else:
            seq = [float(x) for x in self.mm_charges]
            if not all(math.isfinite(x) for x in seq):
                raise ValueError("mm_charges contains non-finite values")
            if len(seq) == n_full:
                for q_idx in self.qm_indices:
                    if seq[q_idx] != 0.0:
                        raise ValueError(
                            f"mm_charges for QM atom {q_idx} must be 0.0, got {seq[q_idx]!r}"
                        )
                charge_pairs = [(i, seq[i]) for i in mm_indices_all]
            elif len(seq) == len(mm_indices_all):
                charge_pairs = list(zip(mm_indices_all, seq))
            else:
                raise ValueError(
                    f"mm_charges sequence length {len(seq)} must match full system ({n_full}) "
                    f"or MM atom count ({len(mm_indices_all)})"
                )

        # Resolve optional Gaussian smearing widths.
        sigmas: Dict[int, float] = {}
        if self.mm_sigma is None:
            pass
        elif isinstance(self.mm_sigma, (int, float)) and not isinstance(self.mm_sigma, bool):
            s_val = float(self.mm_sigma)
            if not math.isfinite(s_val) or s_val < 0.0:
                raise ValueError(f"mm_sigma must be finite and >= 0, got {s_val!r}")
            for idx, _ in charge_pairs:
                sigmas[idx] = s_val
        elif isinstance(self.mm_sigma, Mapping):
            for idx, _ in charge_pairs:
                s_val = float(self.mm_sigma.get(idx, 0.0))
                if not math.isfinite(s_val) or s_val < 0.0:
                    raise ValueError(f"mm_sigma[{idx}] must be finite and >= 0, got {s_val!r}")
                sigmas[idx] = s_val
        else:
            s_seq = [float(x) for x in self.mm_sigma]
            if len(s_seq) == n_full:
                for idx, _ in charge_pairs:
                    s_val = s_seq[idx]
                    if not math.isfinite(s_val) or s_val < 0.0:
                        raise ValueError(f"mm_sigma[{idx}] must be finite and >= 0, got {s_val!r}")
                    sigmas[idx] = s_val
            elif len(s_seq) == len(charge_pairs):
                for (idx, _), s_val in zip(charge_pairs, s_seq):
                    if not math.isfinite(s_val) or s_val < 0.0:
                        raise ValueError(f"mm_sigma[{idx}] must be finite and >= 0, got {s_val!r}")
                    sigmas[idx] = s_val
            else:
                raise ValueError(
                    f"mm_sigma length {len(s_seq)} does not match full system or active MM sites"
                )

        return [
            MmChargeSite(
                index=idx,
                position=(pos_rows[idx][0], pos_rows[idx][1], pos_rows[idx][2]),
                charge=q,
                sigma=sigmas.get(idx, 0.0),
            )
            for idx, q in charge_pairs
        ]

    def calculate_arrays(
        self,
        positions: Any,
        symbols: Sequence[str],
        *,
        cell: Optional[Any] = None,
        pbc: Any = False,
        properties: Sequence[str] = ("energy", "forces"),
    ) -> SubtractiveResult:
        """Standalone NumPy/Python evaluation core (works with or without ASE)."""
        self.results = {}
        for prop in properties:
            if prop not in self.implemented_properties:
                raise _PropertyNotImplementedError(
                    f"SubtractiveQMMM does not implement {prop!r}"
                )
        need_forces = "forces" in properties
        pos_rows = _to_vec3_rows(positions, name="positions")
        sym_list = list(symbols)
        pbc_flags = _normalize_pbc(pbc)
        full_cell = _to_cell_3x3(cell, name="cell") if cell is not None else None
        full_cell_out = _as_2d_output(full_cell) if full_cell is not None else None

        core_positions, core_symbols, qm_map, link_map = build_core_subsystem(
            positions,
            sym_list,
            cell=full_cell,
            pbc=pbc_flags,
            qm_indices=self.qm_indices,
            link_atoms=self.link_atoms,
        )

        core_cell = (
            _as_2d_output(_to_cell_3x3(self.core_cell, name="core_cell"))
            if self.core_cell is not None
            else full_cell_out
        )
        core_pbc = (
            _normalize_pbc(self.core_pbc) if self.core_pbc is not None else pbc_flags
        )

        mm_sites = self._resolve_mm_sites(pos_rows)
        if mm_sites is not None and not _calc_supports_mm_charges(self.high_calc):
            raise NotImplementedError(
                f"high_calc ({type(self.high_calc).__name__}) does not support electrostatic embedding mm_charges"
            )
        low_core_mm_sites = (
            mm_sites if (mm_sites is not None and _calc_supports_mm_charges(self.low_calc)) else None
        )

        e_low_full, f_low_full, _ = _evaluate_backend(
            self.low_calc,
            _as_2d_output(pos_rows),
            sym_list,
            full_cell_out,
            pbc_flags,
            need_forces,
            mm_sites=None,
        )
        e_high_core, f_high_core, mm_f_high = _evaluate_backend(
            self.high_calc,
            core_positions,
            core_symbols,
            core_cell,
            core_pbc,
            need_forces,
            mm_sites=mm_sites,
        )
        e_low_core, f_low_core, mm_f_low = _evaluate_backend(
            self.low_calc,
            core_positions,
            core_symbols,
            core_cell,
            core_pbc,
            need_forces,
            mm_sites=low_core_mm_sites,
        )

        e_total = e_low_full + e_high_core - e_low_core
        decomposition = {
            "e_low_full": float(e_low_full),
            "e_high_core": float(e_high_core),
            "e_low_core": float(e_low_core),
            "e_total": float(e_total),
        }

        forces_out: Optional[Any] = None
        if need_forces:
            assert f_low_full is not None and f_high_core is not None and f_low_core is not None
            f_proj = project_subtractive_forces(
                f_low_full,
                f_high_core,
                f_low_core,
                self.qm_indices,
                self.link_atoms,
            )
            f_rows = _to_vec3_rows(f_proj, name="projected_forces")
            if mm_sites is not None and mm_f_high is not None:
                if len(mm_f_high) != len(mm_sites):
                    raise ValueError(
                        f"high_calc mm_forces length {len(mm_f_high)} != mm_sites length {len(mm_sites)}"
                    )
                if mm_f_low is not None and len(mm_f_low) != len(mm_sites):
                    raise ValueError(
                        f"low_calc mm_forces length {len(mm_f_low)} != mm_sites length {len(mm_sites)}"
                    )
                for idx_site, site in enumerate(mm_sites):
                    fh = mm_f_high[idx_site]
                    fl = mm_f_low[idx_site] if mm_f_low is not None else (0.0, 0.0, 0.0)
                    f_rows[site.index][0] += fh[0] - fl[0]
                    f_rows[site.index][1] += fh[1] - fl[1]
                    f_rows[site.index][2] += fh[2] - fl[2]
            forces_out = _as_2d_output(f_rows)

        self.results = {
            "energy": float(e_total),
            "qmmm_decomposition": decomposition,
        }
        if need_forces:
            self.results["forces"] = forces_out

        return SubtractiveResult(
            energy=float(e_total),
            forces=forces_out,
            decomposition=decomposition,
            core_positions=core_positions,
            core_symbols=core_symbols,
            qm_map=qm_map,
            link_map=link_map,
        )

    def get_property(self, name: str, atoms: Any = None, allow_calculation: bool = True) -> Any:
        if name not in self.implemented_properties:
            raise _PropertyNotImplementedError(
                f"SubtractiveQMMM does not implement {name!r}"
            )
        self.results = {}
        if HAS_ASE:
            return super().get_property(name, atoms, allow_calculation)
        raise RuntimeError("get_property requires ASE; use calculate_arrays() without ASE")

    def calculate(
        self,
        atoms: Any = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = _ase_all_changes,
    ) -> None:
        if not HAS_ASE:
            raise RuntimeError("calculate() requires ASE; use calculate_arrays() without ASE")
        self.results = {}
        for prop in properties:
            if prop not in self.implemented_properties:
                raise _PropertyNotImplementedError(
                    f"SubtractiveQMMM does not implement {prop!r}"
                )
        super().calculate(atoms, list(properties), list(system_changes))
        assert self.atoms is not None
        pbc_flags = _normalize_pbc(self.atoms.pbc)
        cell_arr = self.atoms.cell.array
        has_cell = any(abs(float(x)) > 0.0 for row in cell_arr for x in row)
        cell_arg = cell_arr if (any(pbc_flags) or has_cell) else None
        self.calculate_arrays(
            self.atoms.get_positions(),
            self.atoms.get_chemical_symbols(),
            cell=cell_arg,
            pbc=pbc_flags,
            properties=tuple(properties),
        )


# ---------------------------------------------------------------------------
# Pillar 2: Gaussian .cube I/O (Bohr, z-fastest, 17 significant digits)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CubeGrid:
    """Validated scalar Gaussian ``.cube`` 3D grid in BAANDI's Bohr/z-fastest contract."""

    dims: Tuple[int, int, int]
    cell_bohr: Any
    voxels_bohr: Any
    origin_bohr: Tuple[float, float, float]
    atoms: Tuple[Dict[str, Any], ...]
    values: Any
    comments: Tuple[str, str]
    voxel_volume_bohr3: float
    integral: float


def _normalize_cube_atoms(atoms: Sequence[Any]) -> List[Tuple[int, float, Tuple[float, float, float]]]:
    normalized: List[Tuple[int, float, Tuple[float, float, float]]] = []
    for entry in atoms:
        if isinstance(entry, Mapping):
            z = int(entry["atomic_number"])
            q = float(entry.get("charge", entry.get("valence_charge", float(z))))
            pos_raw = entry["position_bohr"]
            pos = (float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2]))
        else:
            z = int(entry[0])
            q = float(entry[1])
            pos_raw = entry[2]
            pos = (float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2]))
        if not (1 <= z <= 118):
            raise ValueError(f"invalid atomic number {z}; expected 1..118")
        if not (math.isfinite(q) and all(math.isfinite(c) for c in pos)):
            raise ValueError(f"non-finite cube atom record: {(z, q, pos)!r}")
        normalized.append((z, q, pos))
    return normalized


def write_cube_grid(
    path: Union[str, Path],
    grid: Any,
    cell_bohr: Any,
    *,
    atoms: Sequence[Any] = (),
    origin_bohr: Sequence[float] = (0.0, 0.0, 0.0),
    label: str = "field",
    comments: Optional[Tuple[str, str]] = None,
) -> Path:
    """Write a scalar 3D grid in BAANDI's strict Gaussian ``.cube`` format.

    Contract:
    - Bohr coordinates, positive axis counts, scalar atomic units, z-fastest
      (C-order ``(nx, ny, nz)``), 17 significant decimal digits (``:.16e``).
    - ``cell_bohr`` rows are the three lattice vectors ``a_0, a_1, a_2`` in Bohr.
    """
    dims, flat = _flatten_3d(grid, name="grid")
    cell = _to_cell_3x3(cell_bohr, name="cell_bohr")
    vol = abs(_det3(cell))
    if not math.isfinite(vol) or vol <= 0.0:
        raise ValueError(f"degenerate cell_bohr (volume={vol!r})")
    origin = [float(x) for x in origin_bohr]
    if len(origin) != 3 or not all(math.isfinite(x) for x in origin):
        raise ValueError(f"origin_bohr must be 3 finite floats, got {origin_bohr!r}")
    norm_atoms = _normalize_cube_atoms(atoms)

    if comments is not None:
        if len(comments) != 2:
            raise ValueError("comments must be a 2-tuple of single-line strings")
        c1, c2 = str(comments[0]), str(comments[1])
    else:
        if "\n" in label or "\r" in label:
            raise ValueError("label must not contain newlines")
        c1 = f"rust-dft {label}"
        c2 = "Bohr coordinates; scalar atomic units; z fastest"
    if "\n" in c1 or "\r" in c1 or "\n" in c2 or "\r" in c2:
        raise ValueError("cube comment lines must not contain newlines")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{c1}\n{c2}\n")
        stream.write(
            f"{len(norm_atoms)} {origin[0]:.16e} {origin[1]:.16e} {origin[2]:.16e}\n"
        )
        for axis, n in enumerate(dims):
            vx = cell[axis][0] / n
            vy = cell[axis][1] / n
            vz = cell[axis][2] / n
            stream.write(f"{n} {vx:.16e} {vy:.16e} {vz:.16e}\n")
        for z, q, pos in norm_atoms:
            stream.write(
                f"{z} {q:.16e} {pos[0]:.16e} {pos[1]:.16e} {pos[2]:.16e}\n"
            )
        for i, val in enumerate(flat):
            stream.write(f" {val:.16e}")
            if (i + 1) % 6 == 0:
                stream.write("\n")
        if len(flat) % 6 != 0:
            stream.write("\n")
    return out_path


def read_cube_grid(
    path: Union[str, Path],
    *,
    expected_dims: Optional[Tuple[int, int, int]] = None,
    expected_cell_bohr: Optional[Any] = None,
    expected_origin_bohr: Optional[Sequence[float]] = None,
    cell_tol_bohr: float = 1e-10,
) -> CubeGrid:
    """Strictly read and validate a BAANDI scalar Bohr Gaussian ``.cube`` file.

    Rejects orbital cubes (negative atom counts), Angstrom axes (negative axis
    counts), non-finite values, degenerate voxels, sample-count mismatches, and
    any mismatch against ``expected_dims``, ``expected_cell_bohr`` (within
    ``cell_tol_bohr``), or ``expected_origin_bohr``.
    """
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as stream:
        line1 = stream.readline()
        line2 = stream.readline()
        if not line1 or not line2:
            raise ValueError("truncated cube header")
        comments = (line1.rstrip("\r\n"), line2.rstrip("\r\n"))

        def read_fields(expected_len: int, what: str) -> List[str]:
            raw_line = stream.readline()
            if not raw_line:
                raise ValueError(f"unexpected EOF reading {what}")
            fields = raw_line.split()
            if len(fields) != expected_len:
                raise ValueError(
                    f"expected {expected_len} fields for {what}, got {len(fields)}"
                )
            return fields

        raw_header = stream.readline()
        if not raw_header:
            raise ValueError("unexpected EOF reading atom count and origin")
        header = raw_header.split()
        if len(header) not in (4, 5):
            raise ValueError(
                f"expected 4 or 5 fields for atom count and origin, got {len(header)}"
            )
        if len(header) == 5 and int(header[4]) != 1:
            raise ValueError(
                f"only scalar cubes (nval=1) are supported, got nval={header[4]}"
            )
        natoms = int(header[0])
        if natoms < 0:
            raise ValueError("negative atom count (orbital cube) is unsupported")
        origin = (float(header[1]), float(header[2]), float(header[3]))
        if not all(math.isfinite(x) for x in origin):
            raise ValueError("non-finite origin in cube header")

        dims_list: List[int] = []
        voxels: List[List[float]] = []
        for axis in range(3):
            fields = read_fields(4, f"axis {axis} header")
            n = int(fields[0])
            if n <= 0:
                raise ValueError(
                    f"positive Bohr axis count required on axis {axis}, got {n}"
                )
            vec = [float(fields[1]), float(fields[2]), float(fields[3])]
            if not all(math.isfinite(x) for x in vec):
                raise ValueError(f"non-finite voxel vector on axis {axis}")
            dims_list.append(n)
            voxels.append(vec)
        dims = (dims_list[0], dims_list[1], dims_list[2])

        atoms_out: List[Dict[str, Any]] = []
        for idx in range(natoms):
            fields = read_fields(5, f"atom {idx}")
            z = int(fields[0])
            if not (1 <= z <= 118):
                raise ValueError(f"invalid atomic number {z} on atom {idx}")
            q = float(fields[1])
            pos = [float(fields[2]), float(fields[3]), float(fields[4])]
            if not math.isfinite(q) or not all(math.isfinite(x) for x in pos):
                raise ValueError(f"non-finite atom record on atom {idx}")
            atoms_out.append(
                {
                    "atomic_number": z,
                    "charge": q,
                    "position_bohr": pos,
                }
            )

        flat_values = [float(tok) for line in stream for tok in line.split()]

    expected_count = dims[0] * dims[1] * dims[2]
    if len(flat_values) != expected_count:
        raise ValueError(
            f"scalar sample count mismatch: got {len(flat_values)}, expected {expected_count}"
        )
    if not all(math.isfinite(v) for v in flat_values):
        raise ValueError("non-finite scalar sample in cube file")

    voxel_volume = abs(_det3(voxels))
    if not math.isfinite(voxel_volume) or voxel_volume <= 0.0:
        raise ValueError(f"degenerate or unrepresentable voxel volume {voxel_volume!r}")

    cell_bohr = [
        [voxels[axis][c] * dims[axis] for c in range(3)]
        for axis in range(3)
    ]

    if expected_dims is not None:
        exp_d = (int(expected_dims[0]), int(expected_dims[1]), int(expected_dims[2]))
        if dims != exp_d:
            raise ValueError(f"cube dims mismatch: got {dims}, expected {exp_d}")

    if expected_cell_bohr is not None:
        exp_cell = _to_cell_3x3(expected_cell_bohr, name="expected_cell_bohr")
        max_err = max(
            abs(cell_bohr[i][j] - exp_cell[i][j])
            for i in range(3)
            for j in range(3)
        )
        if max_err > cell_tol_bohr:
            raise ValueError(
                f"cube cell mismatch: max component diff {max_err:.3e} Bohr > tol {cell_tol_bohr:.3e} Bohr"
            )

    if expected_origin_bohr is not None:
        exp_orig = [float(x) for x in expected_origin_bohr]
        if len(exp_orig) != 3:
            raise ValueError("expected_origin_bohr must have length 3")
        orig_err = max(abs(origin[i] - exp_orig[i]) for i in range(3))
        if orig_err > cell_tol_bohr:
            raise ValueError(
                f"cube origin mismatch: max diff {orig_err:.3e} Bohr > tol {cell_tol_bohr:.3e} Bohr"
            )

    integral = math.fsum(flat_values) * voxel_volume
    if not math.isfinite(integral):
        raise ValueError("unrepresentable cube integral")

    return CubeGrid(
        dims=dims,
        cell_bohr=_as_2d_output(cell_bohr),
        voxels_bohr=_as_2d_output(voxels),
        origin_bohr=origin,
        atoms=tuple(atoms_out),
        values=_as_3d_output(flat_values, dims),
        comments=comments,
        voxel_volume_bohr3=voxel_volume,
        integral=integral,
    )


# ---------------------------------------------------------------------------
# Pillar 2: DFT-CES / DFT-CES2 Mean-Field QM <-> MD Driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CesQmOutput:
    """Output of one inner polarized QM evaluation for DFT-CES(2)."""

    e_qm_pol_ha: float
    e_el_mm_ha: float
    e_ion_mm_ha: float
    e_pauli_ha: float
    phi_qm: Any
    n_e: Any


@dataclass(frozen=True)
class CesMdOutput:
    """Output of one inner MD mean-field evaluation for DFT-CES(2)."""

    f_md_ha: float
    rho_mm: Any
    v_pauli: Optional[Any] = None


@dataclass(frozen=True)
class CesIterationRecord:
    """Audit record for a single outer QM <-> MD iteration."""

    iteration: int
    e_qm_pol_ha: float
    e_el_mm_ha: float
    e_ion_mm_ha: float
    e_pauli_ha: float
    e_dft_total_ha: float
    f_md_ha: float
    a_ces_ha: float
    delta_energy_ha: float
    delta_density: float
    delta_density_rms: float
    delta_phi: float
    delta_phi_rms: float
    delta_v_pauli: float


@dataclass(frozen=True)
class CesConvergenceCertificate:
    """ADR 0017 outer fixed-point convergence certificate (separate from inner SCF)."""

    converged: bool
    iterations: int
    tol_energy_ha: float
    tol_density: float
    tol_phi: float
    final_delta_energy_ha: float
    final_delta_density: float
    final_delta_phi: float
    final_delta_v_pauli: float


@dataclass(frozen=True)
class CesResult:
    """Final state, thermodynamics, history, and certificate of a DFT-CES run."""

    converged: bool
    a_ces_ha: float
    e_qm_pol_ha: float
    e_el_mm_ha: float
    e_ion_mm_ha: float
    e_pauli_ha: float
    f_md_ha: float
    rho_mm: Any
    v_pauli: Optional[Any]
    phi_qm: Any
    n_e: Any
    history: Tuple[CesIterationRecord, ...]
    certificate: CesConvergenceCertificate


def _unpack_qm_output(raw: Any) -> CesQmOutput:
    if isinstance(raw, CesQmOutput):
        out = raw
    elif isinstance(raw, tuple) and len(raw) == 6:
        out = CesQmOutput(
            e_qm_pol_ha=float(raw[0]),
            e_el_mm_ha=float(raw[1]),
            e_ion_mm_ha=float(raw[2]),
            e_pauli_ha=float(raw[3]),
            phi_qm=raw[4],
            n_e=raw[5],
        )
    else:
        raise TypeError(
            "qm_runner must return CesQmOutput or (e_qm_pol, e_el_mm, e_ion_mm, e_pauli, phi_qm, n_e)"
        )
    for name, val in (
        ("e_qm_pol_ha", out.e_qm_pol_ha),
        ("e_el_mm_ha", out.e_el_mm_ha),
        ("e_ion_mm_ha", out.e_ion_mm_ha),
        ("e_pauli_ha", out.e_pauli_ha),
    ):
        if not math.isfinite(val):
            raise ValueError(f"qm_runner returned non-finite {name}={val!r}")
    return out


def _unpack_md_output(raw: Any) -> CesMdOutput:
    if isinstance(raw, CesMdOutput):
        out = raw
    elif isinstance(raw, tuple) and len(raw) == 3:
        out = CesMdOutput(f_md_ha=float(raw[0]), rho_mm=raw[1], v_pauli=raw[2])
    else:
        raise TypeError(
            "md_runner must return CesMdOutput or (f_md, rho_mm_new, v_pauli_new)"
        )
    if not math.isfinite(out.f_md_ha):
        raise ValueError(f"md_runner returned non-finite f_md_ha={out.f_md_ha!r}")
    return out


class _OuterMixer:
    """Linear damping or Anderson/Pulay DIIS mixer for outer CES 3D fields."""

    def __init__(self, method: str, beta: float, history: int) -> None:
        self.method = method
        self.beta = beta
        self.history = history
        self._xs: List[List[float]] = []
        self._rs: List[List[float]] = []

    def reset(self) -> None:
        self._xs.clear()
        self._rs.clear()

    def mix(self, x_in: List[float], x_out: List[float]) -> List[float]:
        n = len(x_in)
        residual = [x_out[i] - x_in[i] for i in range(n)]
        if self.method == "linear" or self.history <= 1:
            return [x_in[i] + self.beta * residual[i] for i in range(n)]

        # If vector length changed (e.g. v_pauli turned on after iter 1), reset history.
        if self._xs and len(self._xs[0]) != n:
            self.reset()

        self._xs.append(list(x_in))
        self._rs.append(residual)
        if len(self._xs) > self.history:
            self._xs.pop(0)
            self._rs.pop(0)

        m = len(self._xs)
        if m == 1:
            return [x_in[i] + self.beta * residual[i] for i in range(n)]

        # Build Pulay DIIS / Anderson system:
        # [ B   -1 ] [ c ] = [  0 ]
        # [ -1   0 ] [ l ]   [ -1 ]
        dim = m + 1
        mat = [[0.0] * dim for _ in range(dim)]
        rhs = [0.0] * dim
        rhs[m] = -1.0
        diag_max = 0.0
        for i in range(m):
            ri = self._rs[i]
            for j in range(i, m):
                rj = self._rs[j]
                dot = math.fsum(ri[k] * rj[k] for k in range(n))
                mat[i][j] = dot
                mat[j][i] = dot
                if i == j and dot > diag_max:
                    diag_max = dot
            mat[i][m] = -1.0
            mat[m][i] = -1.0

        # Tiny Tikhonov regularization for numerical robustness near convergence.
        if diag_max > 0.0:
            reg = 1e-14 * diag_max
            for i in range(m):
                mat[i][i] += reg

        sol = _solve_linear_small(mat, rhs)
        if sol is None:
            return [x_in[i] + self.beta * residual[i] for i in range(n)]

        coeffs = sol[:m]
        x_next = [0.0] * n
        for idx in range(m):
            c = coeffs[idx]
            xi = self._xs[idx]
            ri = self._rs[idx]
            cb = c * self.beta
            for k in range(n):
                x_next[k] += c * xi[k] + cb * ri[k]
        return x_next


class DftCesDriver:
    """Mean-field QM <-> MD 3D grid coupling driver (ADR 0064 & ADR 0017).

    Couples a polarized QM solver ``qm_runner(rho_mm, v_pauli)`` with a classical
    MD free-energy / density solver ``md_runner(phi_qm, n_e)`` until outer
    self-consistency is achieved on energy, MM charge density, and QM
    electrostatic potential.

    Double-counting-free coupled free energy::

        A_CES = E_QM_pol + E_Pauli + F_MD

    where ``E_QM_pol = E_DFT_total - E_el_mm - E_ion_mm - E_Pauli`` excludes the
    QM-MM electrostatic interaction already contained in ``F_MD``.
    """

    def __init__(
        self,
        qm_runner: Callable[[Any, Optional[Any]], Any],
        md_runner: Callable[[Any, Any], Any],
        *,
        beta: float = 0.5,
        mixing: str = "linear",
        mixing_history: int = 6,
        max_outer_iterations: int = 50,
        tol_energy_ha: float = 1e-6,
        tol_density: float = 1e-6,
        tol_phi: float = 1e-6,
    ) -> None:
        if not callable(qm_runner):
            raise TypeError("qm_runner must be callable")
        if not callable(md_runner):
            raise TypeError("md_runner must be callable")
        if not math.isfinite(beta) or not (0.0 < beta <= 1.0):
            raise ValueError(f"beta must satisfy 0.0 < beta <= 1.0, got {beta!r}")
        method = mixing.lower()
        if method == "anderson":
            method = "diis"
        if method not in ("linear", "diis"):
            raise ValueError(f"mixing must be 'linear' or 'diis'/'anderson', got {mixing!r}")
        if not _is_int(mixing_history) or mixing_history < 1:
            raise ValueError(f"mixing_history must be >= 1, got {mixing_history!r}")
        if not _is_int(max_outer_iterations) or max_outer_iterations < 1:
            raise ValueError(f"max_outer_iterations must be >= 1, got {max_outer_iterations!r}")
        for name, tol in (
            ("tol_energy_ha", tol_energy_ha),
            ("tol_density", tol_density),
            ("tol_phi", tol_phi),
        ):
            if not math.isfinite(tol) or tol <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {tol!r}")

        self.qm_runner = qm_runner
        self.md_runner = md_runner
        self.beta = float(beta)
        self.mixing = method
        self.mixing_history = int(mixing_history)
        self.max_outer_iterations = int(max_outer_iterations)
        self.tol_energy_ha = float(tol_energy_ha)
        self.tol_density = float(tol_density)
        self.tol_phi = float(tol_phi)

    def run(
        self,
        initial_rho_mm: Any,
        initial_v_pauli: Optional[Any] = None,
    ) -> CesResult:
        """Execute the outer QM <-> MD fixed-point self-consistency loop."""
        dims, rho_flat = _flatten_3d(initial_rho_mm, name="initial_rho_mm")
        v_pauli_flat: Optional[List[float]] = None
        if initial_v_pauli is not None:
            vp_dims, v_pauli_flat = _flatten_3d(initial_v_pauli, name="initial_v_pauli")
            if vp_dims != dims:
                raise ValueError(
                    f"initial_v_pauli dims {vp_dims} != initial_rho_mm dims {dims}"
                )

        mixer = _OuterMixer(self.mixing, self.beta, self.mixing_history)
        history: List[CesIterationRecord] = []

        prev_a_ces: Optional[float] = None
        prev_phi_flat: Optional[List[float]] = None
        converged = False

        last_qm: Optional[CesQmOutput] = None
        last_md: Optional[CesMdOutput] = None
        last_a_ces = math.nan
        last_delta_e = math.inf
        last_delta_rho = math.inf
        last_delta_phi = math.inf
        last_delta_vp = 0.0

        for it in range(1, self.max_outer_iterations + 1):
            rho_grid = _as_3d_output(rho_flat, dims)
            v_pauli_grid = (
                _as_3d_output(v_pauli_flat, dims) if v_pauli_flat is not None else None
            )

            qm_out = _unpack_qm_output(self.qm_runner(rho_grid, v_pauli_grid))
            phi_dims, phi_flat = _flatten_3d(qm_out.phi_qm, name="phi_qm")
            ne_dims, ne_flat = _flatten_3d(qm_out.n_e, name="n_e")
            if phi_dims != dims:
                raise ValueError(f"phi_qm dims {phi_dims} != grid dims {dims}")
            if ne_dims != dims:
                raise ValueError(f"n_e dims {ne_dims} != grid dims {dims}")

            md_out = _unpack_md_output(
                self.md_runner(_as_3d_output(phi_flat, dims), _as_3d_output(ne_flat, dims))
            )
            rho_new_dims, rho_new_flat = _flatten_3d(md_out.rho_mm, name="rho_mm_new")
            if rho_new_dims != dims:
                raise ValueError(f"rho_mm_new dims {rho_new_dims} != grid dims {dims}")

            vp_new_flat: Optional[List[float]] = None
            if md_out.v_pauli is not None:
                vp_new_dims, vp_new_flat = _flatten_3d(md_out.v_pauli, name="v_pauli_new")
                if vp_new_dims != dims:
                    raise ValueError(
                        f"v_pauli_new dims {vp_new_dims} != grid dims {dims}"
                    )

            # Exact double-counting-free coupled free energy (ADR 0064).
            a_ces = qm_out.e_qm_pol_ha + qm_out.e_pauli_ha + md_out.f_md_ha
            e_dft_total = (
                qm_out.e_qm_pol_ha
                + qm_out.e_el_mm_ha
                + qm_out.e_ion_mm_ha
                + qm_out.e_pauli_ha
            )

            delta_rho_max, delta_rho_rms = _diff_metrics(rho_new_flat, rho_flat)
            if prev_a_ces is None or prev_phi_flat is None:
                delta_e = math.inf
                delta_phi_max = math.inf
                delta_phi_rms = math.inf
            else:
                delta_e = abs(a_ces - prev_a_ces)
                delta_phi_max, delta_phi_rms = _diff_metrics(phi_flat, prev_phi_flat)

            if vp_new_flat is not None:
                if v_pauli_flat is None:
                    delta_vp_max = max((abs(x) for x in vp_new_flat), default=0.0)
                else:
                    delta_vp_max, _ = _diff_metrics(vp_new_flat, v_pauli_flat)
            else:
                delta_vp_max = 0.0

            history.append(
                CesIterationRecord(
                    iteration=it,
                    e_qm_pol_ha=qm_out.e_qm_pol_ha,
                    e_el_mm_ha=qm_out.e_el_mm_ha,
                    e_ion_mm_ha=qm_out.e_ion_mm_ha,
                    e_pauli_ha=qm_out.e_pauli_ha,
                    e_dft_total_ha=e_dft_total,
                    f_md_ha=md_out.f_md_ha,
                    a_ces_ha=a_ces,
                    delta_energy_ha=delta_e,
                    delta_density=delta_rho_max,
                    delta_density_rms=delta_rho_rms,
                    delta_phi=delta_phi_max,
                    delta_phi_rms=delta_phi_rms,
                    delta_v_pauli=delta_vp_max,
                )
            )

            last_qm = qm_out
            last_md = md_out
            last_a_ces = a_ces
            last_delta_e = delta_e
            last_delta_rho = delta_rho_max
            last_delta_phi = delta_phi_max
            last_delta_vp = delta_vp_max

            # Require >= 2 outer iterations so delta_E and delta_phi are both
            # explicitly verified against the previous outer step.
            if (
                it >= 2
                and delta_e <= self.tol_energy_ha
                and delta_rho_max <= self.tol_density
                and delta_phi_max <= self.tol_phi
                and (vp_new_flat is None or delta_vp_max <= self.tol_phi)
            ):
                converged = True
                rho_flat = rho_new_flat
                v_pauli_flat = vp_new_flat
                break

            prev_a_ces = a_ces
            prev_phi_flat = phi_flat

            # Mix (rho_mm, optional v_pauli) jointly for the next outer iteration.
            if vp_new_flat is not None:
                vp_in = v_pauli_flat if v_pauli_flat is not None else [0.0] * len(rho_flat)
                mixed = mixer.mix(rho_flat + vp_in, rho_new_flat + vp_new_flat)
                split = len(rho_flat)
                rho_flat = mixed[:split]
                v_pauli_flat = mixed[split:]
            else:
                rho_flat = mixer.mix(rho_flat, rho_new_flat)
                v_pauli_flat = None

        assert last_qm is not None and last_md is not None
        cert = CesConvergenceCertificate(
            converged=converged,
            iterations=len(history),
            tol_energy_ha=self.tol_energy_ha,
            tol_density=self.tol_density,
            tol_phi=self.tol_phi,
            final_delta_energy_ha=last_delta_e,
            final_delta_density=last_delta_rho,
            final_delta_phi=last_delta_phi,
            final_delta_v_pauli=last_delta_vp,
        )
        _, phi_final_flat = _flatten_3d(last_qm.phi_qm, name="phi_qm")
        _, ne_final_flat = _flatten_3d(last_qm.n_e, name="n_e")
        return CesResult(
            converged=converged,
            a_ces_ha=last_a_ces,
            e_qm_pol_ha=last_qm.e_qm_pol_ha,
            e_el_mm_ha=last_qm.e_el_mm_ha,
            e_ion_mm_ha=last_qm.e_ion_mm_ha,
            e_pauli_ha=last_qm.e_pauli_ha,
            f_md_ha=last_md.f_md_ha,
            rho_mm=_as_3d_output(rho_flat, dims),
            v_pauli=_as_3d_output(v_pauli_flat, dims) if v_pauli_flat is not None else None,
            phi_qm=_as_3d_output(phi_final_flat, dims),
            n_e=_as_3d_output(ne_final_flat, dims),
            history=tuple(history),
            certificate=cert,
        )


class BaandiCliCesQmRunner:
    """DFT-CES QM callback wrapping ``baandi run`` via Gaussian ``.cube`` files.

    On each outer iteration:
    1. Writes ``rho_mm.cube`` (and optional ``v_pauli.cube``) in Bohr/z-fastest
       17-digit format.
    2. Emits an iteration ``input.toml`` with ``[embedding]`` and
       ``[output.volumetric]`` requesting ``density`` and
       ``electrostatic_potential`` in ``cube`` format.
    3. Invokes ``baandi run <input.toml> --output-dir <out_dir>``.
    4. Validates convergence and reads back ``electrostatic_potential.cube``,
       ``density.cube``, and ``results.json``.
    """

    def __init__(
        self,
        baandi_bin: Union[str, Path],
        base_toml: Union[str, Path],
        cell_bohr: Any,
        *,
        atoms: Sequence[Any] = (),
        work_dir: Optional[Union[str, Path]] = None,
        extra_args: Sequence[str] = (),
        timeout_s: Optional[float] = None,
        cell_tol_bohr: float = 1e-10,
    ) -> None:
        self.baandi_bin = str(baandi_bin)
        if isinstance(base_toml, Path):
            raw_toml = base_toml.read_text(encoding="utf-8")
            base_dir = base_toml.resolve().parent
            # Absolutize relative paths inside [pseudopotentials] so running
            # generated input.toml in a step/temp directory resolves UPFs cleanly.
            rewritten: List[str] = []
            in_pp = False
            for line in raw_toml.splitlines():
                stripped = line.strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    in_pp = stripped == "[pseudopotentials]"
                    rewritten.append(line)
                    continue
                if in_pp and "=" in line and not stripped.startswith("#"):
                    lhs, rhs = line.split("=", 1)
                    rhs_s = rhs.strip()
                    if (
                        len(rhs_s) >= 2
                        and rhs_s[0] == rhs_s[-1]
                        and rhs_s[0] in ('"', "'")
                    ):
                        p = Path(rhs_s[1:-1])
                        if not p.is_absolute():
                            abs_p = (base_dir / p).resolve()
                            rewritten.append(f"{lhs}= {json.dumps(str(abs_p))}")
                            continue
                rewritten.append(line)
            self.base_toml_text = "\n".join(rewritten)
        else:
            self.base_toml_text = str(base_toml)
        self.cell_bohr = _to_cell_3x3(cell_bohr, name="cell_bohr")
        self.atoms = list(atoms)
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self.extra_args = tuple(str(a) for a in extra_args)
        self.timeout_s = timeout_s
        self.cell_tol_bohr = float(cell_tol_bohr)
        self._step = 0

    def _build_iteration_toml(
        self,
        rho_cube: Path,
        v_pauli_cube: Optional[Path],
    ) -> str:
        base = self.base_toml_text.rstrip()
        if "[embedding]" in base:
            raise ValueError(
                "base_toml must not already contain an [embedding] table; "
                "BaandiCliCesQmRunner injects [embedding] per iteration"
            )
        parts = [base, "", "[embedding]"]
        parts.append(f"rho_mm_cube = {json.dumps(str(rho_cube.resolve()))}")
        if v_pauli_cube is not None:
            parts.append(f"v_pauli_cube = {json.dumps(str(v_pauli_cube.resolve()))}")
        if "[output.volumetric]" not in base:
            parts.extend(
                [
                    "",
                    "[output.volumetric]",
                    'quantities = ["density", "electrostatic_potential"]',
                    'formats = ["cube"]',
                ]
            )
        return "\n".join(parts) + "\n"

    def _run_in_dir(
        self,
        step_dir: Path,
        rho_mm: Any,
        v_pauli: Optional[Any],
    ) -> Tuple[float, float, float, float, Any, Any]:
        dims, _ = _flatten_3d(rho_mm, name="rho_mm")
        rho_cube = write_cube_grid(
            step_dir / "rho_mm.cube",
            rho_mm,
            self.cell_bohr,
            atoms=self.atoms,
            label="rho_mm",
        )
        vp_cube: Optional[Path] = None
        if v_pauli is not None:
            vp_cube = write_cube_grid(
                step_dir / "v_pauli.cube",
                v_pauli,
                self.cell_bohr,
                atoms=self.atoms,
                label="v_pauli",
            )

        input_toml = step_dir / "input.toml"
        input_toml.write_text(
            self._build_iteration_toml(rho_cube, vp_cube),
            encoding="utf-8",
        )
        out_dir = step_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self.baandi_bin,
            "run",
            str(input_toml),
            "--output-dir",
            str(out_dir),
            *self.extra_args,
        ]
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"baandi run failed (rc={completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )

        results_path = out_dir / "results.json"
        result = json.loads(results_path.read_text(encoding="utf-8"))
        conv = result.get("convergence", {})
        if isinstance(conv, Mapping) and conv.get("converged") is False:
            raise RuntimeError(
                f"BAANDI inner SCF did not converge in {out_dir}"
            )

        e_total = float(result["total_energy"]["ha"])
        emb = result.get("energies", {}).get("embedding")
        if not isinstance(emb, Mapping):
            raise RuntimeError(
                f"missing energies.embedding ledger in {results_path}"
            )
        e_el_mm = float(emb["el_mm_ha"])
        e_ion_mm = float(emb["ion_mm_ha"])
        e_pauli = float(emb.get("pauli_ha", 0.0))
        e_qm_pol = e_total - e_el_mm - e_ion_mm - e_pauli

        phi_grid = read_cube_grid(
            out_dir / "electrostatic_potential.cube",
            expected_dims=dims,
            expected_cell_bohr=self.cell_bohr,
            cell_tol_bohr=self.cell_tol_bohr,
        )
        ne_grid = read_cube_grid(
            out_dir / "density.cube",
            expected_dims=dims,
            expected_cell_bohr=self.cell_bohr,
            cell_tol_bohr=self.cell_tol_bohr,
        )
        return (e_qm_pol, e_el_mm, e_ion_mm, e_pauli, phi_grid.values, ne_grid.values)

    def __call__(
        self,
        rho_mm: Any,
        v_pauli: Optional[Any],
    ) -> Tuple[float, float, float, float, Any, Any]:
        self._step += 1
        if self.work_dir is not None:
            step_dir = self.work_dir / f"iter_{self._step:04d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            return self._run_in_dir(step_dir, rho_mm, v_pauli)
        with tempfile.TemporaryDirectory(prefix=f"baandi_ces_{self._step:04d}_") as tmp:
            return self._run_in_dir(Path(tmp), rho_mm, v_pauli)
