"""Optional ASE molecular-dynamics backend for BAANDI DFT-CES / DFT-CES2 (ADR 0064 & 0068).

This module is strictly optional: importing ``baandi`` does not require ASE, and existing
LAMMPS inputs/defaults for ``baandi ces`` are completely unchanged.

First supported force fields & scope
------------------------------------
- **Force fields**: Any periodic 3D ASE ``Calculator`` supplying classical MM energies (eV)
  and forces (eV/Angstrom), qualified first with:
  1. ``ase.calculators.lj.LennardJones`` (charged/polarizable Lennard-Jones fluid / solvent),
  2. ``ase.calculators.tip3p.TIP3P`` (rigid/flexible explicit water with per-atom partial charges).
- **Coupling modes**: ``"dft-ces"`` (electrostatic ``q * phi_QM``) and ``"dft-ces2"``
  (electrostatic + 2nd-order linear-response induction ``-0.5 * alpha * |E_QM|^2`` with
  ``P_eff = 0.5 * alpha * E_QM`` and Gaussian-blurred Pauli repulsion ``a * (G_sigma * n_QM)``).
- **Integrators**: ``VelocityVerlet`` (NVE) and ``Langevin`` (NVT, deterministic seeded RNG).
- **Execution scope**: Single-process serial ASE MD in periodic 3D cells (``pbc=(True,True,True)``).
  QM forces are applied dynamically inside ASE's ``Calculator.calculate()`` at **every** MD step
  (not passive post-hoc trajectory-to-grid conversion), and averaged MM grids + double-counting-free
  energy ledgers are returned through the exact same typed grid contract as Rust ``baandi ces``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms, units as ase_units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet

from .qmmm import CesMdOutput, CesResult, DftCesDriver

BOHR_TO_ANGSTROM = 0.529_177_210_903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211_386_245_988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
HA_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM
EV_PER_ANGSTROM_TO_HA_PER_BOHR = 1.0 / HA_PER_BOHR_TO_EV_PER_ANGSTROM

VALID_GRID_UNITS = frozenset({"Ha/e", "electrons/Bohr^3", "e/Bohr^3", "Ha"})


# ---------------------------------------------------------------------------
# Typed QM<->MM Grid Contract (matching Rust `dft_physics::ces::CesScalarGrid`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CesGridMetadata:
    """Explicit physical & geometric metadata for a 3D periodic scalar grid."""

    name: str
    unit: str
    cell_bohr: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
    origin_bohr: Tuple[float, float, float]
    dims: Tuple[int, int, int]
    axis_order: str = "C_z_fastest"

    @classmethod
    def for_cell(
        cls,
        name: str,
        unit: str,
        cell_bohr: np.ndarray,
        dims: Tuple[int, int, int],
        origin_bohr: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        axis_order: str = "C_z_fastest",
    ) -> "CesGridMetadata":
        arr = np.asarray(cell_bohr, dtype=np.float64)
        if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}: cell_bohr must be a finite (3, 3) array")
        rows = (
            (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
            (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
            (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
        )
        return cls(
            name=name,
            unit=unit,
            cell_bohr=rows,
            origin_bohr=(float(origin_bohr[0]), float(origin_bohr[1]), float(origin_bohr[2])),
            dims=(int(dims[0]), int(dims[1]), int(dims[2])),
            axis_order=axis_order,
        )


@dataclass(frozen=True)
class CesScalarGrid:
    """Typed 3D scalar grid exchanged across the QM<->MM boundary with fail-closed validation."""

    meta: CesGridMetadata
    values: np.ndarray  # shape (nx, ny, nz), C-contiguous z-fastest float64

    @classmethod
    def new_for_cell(
        cls,
        name: str,
        unit: str,
        cell_bohr: np.ndarray,
        dims: Tuple[int, int, int],
        values: np.ndarray,
        *,
        origin_bohr: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        axis_order: str = "C_z_fastest",
    ) -> "CesScalarGrid":
        meta = CesGridMetadata.for_cell(
            name=name,
            unit=unit,
            cell_bohr=cell_bohr,
            dims=dims,
            origin_bohr=origin_bohr,
            axis_order=axis_order,
        )
        arr = np.ascontiguousarray(values, dtype=np.float64)
        grid = cls(meta=meta, values=arr)
        grid.validate_against(unit, np.asarray(cell_bohr, dtype=np.float64), dims)
        return grid

    def validate_against(
        self,
        expected_unit: str,
        expected_cell_bohr: np.ndarray,
        expected_dims: Tuple[int, int, int],
        *,
        expected_origin_bohr: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        tol_bohr: float = 1e-10,
    ) -> None:
        """Fail closed on any unit, axis-order, origin, cell, shape, or finiteness mismatch."""
        if self.meta.unit not in VALID_GRID_UNITS or self.meta.unit != expected_unit:
            raise ValueError(
                f"grid '{self.meta.name}' unit mismatch: got '{self.meta.unit}', expected '{expected_unit}'"
            )
        if self.meta.axis_order != "C_z_fastest":
            raise ValueError(
                f"grid '{self.meta.name}' axis_order mismatch: got '{self.meta.axis_order}', expected 'C_z_fastest'"
            )
        if tuple(self.meta.dims) != tuple(expected_dims):
            raise ValueError(
                f"grid '{self.meta.name}' dims mismatch: got {self.meta.dims}, expected {expected_dims}"
            )
        if self.values.shape != tuple(expected_dims):
            raise ValueError(
                f"grid '{self.meta.name}' array shape {self.values.shape} != expected {expected_dims}"
            )
        origin_diff = max(
            abs(self.meta.origin_bohr[a] - expected_origin_bohr[a]) for a in range(3)
        )
        if origin_diff > tol_bohr:
            raise ValueError(
                f"grid '{self.meta.name}' origin mismatch (max diff {origin_diff:.3e} Bohr > {tol_bohr:.1e})"
            )
        cell_arr = np.asarray(self.meta.cell_bohr, dtype=np.float64)
        exp_cell = np.asarray(expected_cell_bohr, dtype=np.float64)
        cell_diff = float(np.max(np.abs(cell_arr - exp_cell)))
        if cell_diff > tol_bohr:
            raise ValueError(
                f"grid '{self.meta.name}' cell mismatch (max diff {cell_diff:.3e} Bohr > {tol_bohr:.1e})"
            )
        if not np.all(np.isfinite(self.values)):
            raise ValueError(f"grid '{self.meta.name}' contains non-finite values")


@dataclass(frozen=True)
class QmGridExchange:
    """QM -> MM typed 3D grid payload (`phi_qm`, `n_qm`)."""

    phi_qm: CesScalarGrid
    n_qm: CesScalarGrid

    def validate(self, cell_bohr: np.ndarray, dims: Tuple[int, int, int]) -> None:
        self.phi_qm.validate_against("Ha/e", cell_bohr, dims)
        self.n_qm.validate_against("electrons/Bohr^3", cell_bohr, dims)


@dataclass(frozen=True)
class MmGridExchange:
    """MM -> QM typed 3D grid payload (`rho_mm`, optional `v_pauli`)."""

    rho_mm: CesScalarGrid
    v_pauli: Optional[CesScalarGrid] = None

    def validate(self, cell_bohr: np.ndarray, dims: Tuple[int, int, int]) -> None:
        self.rho_mm.validate_against("e/Bohr^3", cell_bohr, dims)
        if self.v_pauli is not None:
            self.v_pauli.validate_against("Ha", cell_bohr, dims)


# ---------------------------------------------------------------------------
# DFT-CES2 Species Parameters & 3D Periodic Grid Operators (exact parity with Rust)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PauliSpeciesParams:
    """DFT-CES2 per-species Pauli repulsion and dipole polarizability (atomic units).

    Matches ``dft_physics::ces::PauliSpeciesParams``:
    ``sigma_b = ((2 / pi)^(1/2) * alpha_b / 3)^(1/3)`` (Bohr).
    """

    symbol: str
    repulsion_a_ha_bohr3: float
    polarizability_alpha_bohr3: float

    def pauli_radius_bohr(self) -> float:
        if self.polarizability_alpha_bohr3 <= 0.0:
            return 0.0
        return ((math.sqrt(2.0 / math.pi) * self.polarizability_alpha_bohr3) / 3.0) ** (1.0 / 3.0)


def _reciprocal_vectors(cell_bohr: np.ndarray, dims: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(Gx, Gy, Gz, G2)` on the rfftn grid for row-vector `cell_bohr`."""
    nx, ny, nz = dims
    recip_rows = 2.0 * math.pi * np.linalg.inv(cell_bohr).T  # rows = b1, b2, b3
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    kz = np.fft.rfftfreq(nz) * nz
    gx = (
        kx[:, None, None] * recip_rows[0, 0]
        + ky[None, :, None] * recip_rows[1, 0]
        + kz[None, None, :] * recip_rows[2, 0]
    )
    gy = (
        kx[:, None, None] * recip_rows[0, 1]
        + ky[None, :, None] * recip_rows[1, 1]
        + kz[None, None, :] * recip_rows[2, 1]
    )
    gz = (
        kx[:, None, None] * recip_rows[0, 2]
        + ky[None, :, None] * recip_rows[1, 2]
        + kz[None, None, :] * recip_rows[2, 2]
    )
    return gx, gy, gz, gx * gx + gy * gy + gz * gz


def gaussian_convolve_grid(
    grid: np.ndarray,
    cell_bohr: np.ndarray,
    sigma_bohr: float,
) -> np.ndarray:
    """Periodic 3D normalized Gaussian convolution ``G_sigma * grid`` via FFT."""
    if sigma_bohr <= 0.0:
        return np.array(grid, dtype=np.float64, copy=True)
    dims = (int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2]))
    _, _, _, g2 = _reciprocal_vectors(cell_bohr, dims)
    g_hat = np.fft.rfftn(grid)
    g_hat *= np.exp(-0.5 * (sigma_bohr * sigma_bohr) * g2)
    return np.fft.irfftn(g_hat, s=dims, axes=(0, 1, 2))


def compute_electric_field_and_sq_grids(
    phi_qm: np.ndarray,
    cell_bohr: np.ndarray,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Compute ``E_QM = -grad phi_QM`` and ``|E_QM|^2`` on the periodic 3D grid via FFT."""
    dims = (int(phi_qm.shape[0]), int(phi_qm.shape[1]), int(phi_qm.shape[2]))
    gx, gy, gz, _ = _reciprocal_vectors(cell_bohr, dims)
    phi_hat = np.fft.rfftn(phi_qm)
    ex = np.fft.irfftn(-1j * gx * phi_hat, s=dims, axes=(0, 1, 2))
    ey = np.fft.irfftn(-1j * gy * phi_hat, s=dims, axes=(0, 1, 2))
    ez = np.fft.irfftn(-1j * gz * phi_hat, s=dims, axes=(0, 1, 2))
    esq = ex * ex + ey * ey + ez * ez
    return (ex, ey, ez), esq


def bound_charge_from_polarization(
    pol: Tuple[np.ndarray, np.ndarray, np.ndarray],
    cell_bohr: np.ndarray,
) -> np.ndarray:
    """Compute induced bound charge density ``rho_bound = -div P`` via periodic FFT."""
    dims = (int(pol[0].shape[0]), int(pol[0].shape[1]), int(pol[0].shape[2]))
    gx, gy, gz, _ = _reciprocal_vectors(cell_bohr, dims)
    px_hat = np.fft.rfftn(pol[0])
    py_hat = np.fft.rfftn(pol[1])
    pz_hat = np.fft.rfftn(pol[2])
    div_hat = 1j * (gx * px_hat + gy * py_hat + gz * pz_hat)
    rho_bound = np.fft.irfftn(-div_hat, s=dims, axes=(0, 1, 2))
    rho_bound -= float(np.mean(rho_bound))
    return rho_bound


def sample_grid_trilinear_and_gradient(
    grid: np.ndarray,
    cell_bohr: np.ndarray,
    frac: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Periodic trilinear interpolation & exact Cartesian gradient (Bohr^-1) on `(nx, ny, nz)`."""
    nx, ny, nz = grid.shape
    sx = (float(frac[0]) % 1.0) * nx
    sy = (float(frac[1]) % 1.0) * ny
    sz = (float(frac[2]) % 1.0) * nz

    i0 = int(math.floor(sx)) % nx
    j0 = int(math.floor(sy)) % ny
    k0 = int(math.floor(sz)) % nz
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    k1 = (k0 + 1) % nz

    tx = sx - math.floor(sx)
    ty = sy - math.floor(sy)
    tz = sz - math.floor(sz)

    c000 = float(grid[i0, j0, k0])
    c001 = float(grid[i0, j0, k1])
    c010 = float(grid[i0, j1, k0])
    c011 = float(grid[i0, j1, k1])
    c100 = float(grid[i1, j0, k0])
    c101 = float(grid[i1, j0, k1])
    c110 = float(grid[i1, j1, k0])
    c111 = float(grid[i1, j1, k1])

    ox, oy, oz = 1.0 - tx, 1.0 - ty, 1.0 - tz
    val = (
        c000 * ox * oy * oz
        + c001 * ox * oy * tz
        + c010 * ox * ty * oz
        + c011 * ox * ty * tz
        + c100 * tx * oy * oz
        + c101 * tx * oy * tz
        + c110 * tx * ty * oz
        + c111 * tx * ty * tz
    )
    df_ds = np.array(
        [
            nx
            * (
                (c100 - c000) * oy * oz
                + (c101 - c001) * oy * tz
                + (c110 - c010) * ty * oz
                + (c111 - c011) * ty * tz
            ),
            ny
            * (
                (c010 - c000) * ox * oz
                + (c011 - c001) * ox * tz
                + (c110 - c100) * tx * oz
                + (c111 - c101) * tx * tz
            ),
            nz
            * (
                (c001 - c000) * ox * oy
                + (c011 - c010) * ox * ty
                + (c101 - c100) * tx * oy
                + (c111 - c110) * tx * ty
            ),
        ],
        dtype=np.float64,
    )
    # r = s @ cell_bohr  =>  df/ds = cell_bohr @ grad_r f  =>  grad_r f = inv(cell_bohr) @ df/ds
    grad_bohr = np.linalg.solve(cell_bohr, df_ds)
    return val, grad_bohr


def accumulate_cic_in_place(grid: np.ndarray, frac: np.ndarray, weight: float) -> None:
    """Periodic Cloud-In-Cell (trilinear adjoint) deposition onto `(nx, ny, nz)`."""
    nx, ny, nz = grid.shape
    sx = (float(frac[0]) % 1.0) * nx
    sy = (float(frac[1]) % 1.0) * ny
    sz = (float(frac[2]) % 1.0) * nz

    i0 = int(math.floor(sx)) % nx
    j0 = int(math.floor(sy)) % ny
    k0 = int(math.floor(sz)) % nz
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    k1 = (k0 + 1) % nz

    tx = sx - math.floor(sx)
    ty = sy - math.floor(sy)
    tz = sz - math.floor(sz)
    ox, oy, oz = 1.0 - tx, 1.0 - ty, 1.0 - tz

    grid[i0, j0, k0] += weight * ox * oy * oz
    grid[i0, j0, k1] += weight * ox * oy * tz
    grid[i0, j1, k0] += weight * ox * ty * oz
    grid[i0, j1, k1] += weight * ox * ty * tz
    grid[i1, j0, k0] += weight * tx * oy * oz
    grid[i1, j0, k1] += weight * tx * oy * tz
    grid[i1, j1, k0] += weight * tx * ty * oz
    grid[i1, j1, k1] += weight * tx * ty * tz


# ---------------------------------------------------------------------------
# ASE External Grid Calculator (QM forces applied DURING ASE MD!)
# ---------------------------------------------------------------------------


class CesExternalCalculator(Calculator):
    """ASE ``Calculator`` combining a classical MM calculator with BAANDI 3D QM grid forces.

    At every ASE MD step, evaluates ``E_total = E_MM_pure + E_grid`` and
    ``F_total = F_MM_pure + F_grid`` so the QM electrostatic, induction, and Pauli forces
    physically drive the classical ASE molecular-dynamics trajectory.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        mm_calculator: Calculator,
        qm_grids: QmGridExchange,
        charges: Sequence[float],
        *,
        mode: str = "dft-ces2",
        species_params: Optional[Mapping[str, PauliSpeciesParams]] = None,
        enable_induction: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        mode_norm = mode.lower()
        if mode_norm not in ("dft-ces", "dft-ces2"):
            raise ValueError(f"mode must be 'dft-ces' or 'dft-ces2', got {mode!r}")
        self.mm_calculator = mm_calculator
        self.qm_grids = qm_grids
        self.charges = np.asarray(charges, dtype=np.float64)
        self.mode = mode_norm
        self.species_params: Dict[str, PauliSpeciesParams] = dict(species_params or {})
        self.enable_induction = bool(enable_induction)

        self.cell_bohr = np.asarray(qm_grids.phi_qm.meta.cell_bohr, dtype=np.float64)
        self.dims = qm_grids.phi_qm.meta.dims
        qm_grids.validate(self.cell_bohr, self.dims)

        self._blurred_qm: Dict[str, Tuple[PauliSpeciesParams, np.ndarray]] = {}
        self._e_sq_grid: Optional[np.ndarray] = None
        if self.mode == "dft-ces2":
            for sym, params in self.species_params.items():
                sigma = params.pauli_radius_bohr()
                blurred = gaussian_convolve_grid(qm_grids.n_qm.values, self.cell_bohr, sigma)
                self._blurred_qm[sym] = (params, blurred)
            if self.enable_induction and self.species_params:
                _, self._e_sq_grid = compute_electric_field_and_sq_grids(
                    qm_grids.phi_qm.values, self.cell_bohr
                )

        # Diagnostics updated on every `calculate` call (exact double-counting-free accounting).
        self.last_e_mm_pure_ha: float = 0.0
        self.last_e_grid_ha: float = 0.0
        self.last_e_total_ha: float = 0.0
        self.last_f_grid_ha_bohr: Optional[np.ndarray] = None
        self.eval_count: int = 0

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None
        if not np.all(self.atoms.pbc):
            raise ValueError("CesExternalCalculator requires periodic 3D cell pbc=(True, True, True)")
        n_atoms = len(self.atoms)
        if len(self.charges) != n_atoms:
            raise ValueError(
                f"charges length ({len(self.charges)}) != number of MM atoms ({n_atoms})"
            )
        atoms_cell_bohr = np.asarray(self.atoms.cell.array, dtype=np.float64) * ANGSTROM_TO_BOHR
        if float(np.max(np.abs(atoms_cell_bohr - self.cell_bohr))) > 1e-8:
            raise ValueError(
                "ASE Atoms cell does not match QmGridExchange cell_bohr (fail-closed)"
            )

        # 1. Pure classical MM energy & forces from the wrapped ASE calculator.
        #    Operate on a shallow copy carrying the MM calculator to avoid recursive hooks.
        mm_atoms = self.atoms.copy()
        mm_atoms.calc = self.mm_calculator
        e_mm_pure_ev = float(mm_atoms.get_potential_energy())
        f_mm_pure_ev_ang = np.asarray(mm_atoms.get_forces(), dtype=np.float64)

        # 2. QM grid coupling energy & forces (electrostatic + optional DFT-CES2 induction/Pauli).
        scaled = np.asarray(self.atoms.get_scaled_positions(wrap=False), dtype=np.float64)
        symbols = self.atoms.get_chemical_symbols()
        phi_grid = self.qm_grids.phi_qm.values

        u_grid_ha = 0.0
        f_grid_ha_bohr = np.zeros((n_atoms, 3), dtype=np.float64)

        for i in range(n_atoms):
            frac = scaled[i]
            q = float(self.charges[i])
            sym = symbols[i]

            phi_val, grad_phi = sample_grid_trilinear_and_gradient(phi_grid, self.cell_bohr, frac)
            u_grid_ha += q * phi_val
            f_grid_ha_bohr[i] += -q * grad_phi

            if self.mode == "dft-ces2" and sym in self._blurred_qm:
                params, blurred_rho = self._blurred_qm[sym]
                if params.repulsion_a_ha_bohr3 > 0.0:
                    rho_hat, grad_rho_hat = sample_grid_trilinear_and_gradient(
                        blurred_rho, self.cell_bohr, frac
                    )
                    if rho_hat > 0.0:
                        u_grid_ha += params.repulsion_a_ha_bohr3 * rho_hat
                        f_grid_ha_bohr[i] += -params.repulsion_a_ha_bohr3 * grad_rho_hat
                if (
                    self.enable_induction
                    and params.polarizability_alpha_bohr3 > 0.0
                    and self._e_sq_grid is not None
                ):
                    esq_val, grad_esq = sample_grid_trilinear_and_gradient(
                        self._e_sq_grid, self.cell_bohr, frac
                    )
                    half_alpha = 0.5 * params.polarizability_alpha_bohr3
                    u_grid_ha += -half_alpha * esq_val
                    f_grid_ha_bohr[i] += half_alpha * grad_esq

        e_mm_pure_ha = e_mm_pure_ev * EV_TO_HARTREE
        e_total_ev = e_mm_pure_ev + u_grid_ha * HARTREE_TO_EV
        f_total_ev_ang = f_mm_pure_ev_ang + f_grid_ha_bohr * HA_PER_BOHR_TO_EV_PER_ANGSTROM

        self.last_e_mm_pure_ha = e_mm_pure_ha
        self.last_e_grid_ha = u_grid_ha
        self.last_e_total_ha = e_mm_pure_ha + u_grid_ha
        self.last_f_grid_ha_bohr = f_grid_ha_bohr
        self.eval_count += 1

        self.results = {
            "energy": e_total_ev,
            "forces": f_total_ev_ang,
        }


# ---------------------------------------------------------------------------
# ASE CES MD Runner & Energy Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AseCesMdDiagnostics:
    """Detailed diagnostics from one ASE MD sampling pass under QM grid forces."""

    force_field: str
    integrator: str
    samples_collected: int
    sampled_steps: Tuple[int, ...]
    e_mm_total_ha: float
    e_mm_grid_ha: float
    e_mm_pure_ha: float
    mm_grids: MmGridExchange
    first_sample_forces_ha_bohr: Optional[np.ndarray]
    last_sample_forces_ha_bohr: Optional[np.ndarray]


class AseCesMdRunner:
    """Optional ASE MD backend for ``DftCesDriver`` sharing BAANDI's 3D QM<->MM grid interface.

    On each outer CES iteration:
    1. Wraps the user's classical ASE ``Calculator`` inside :class:`CesExternalCalculator`
       so QM grid forces act on the MM atoms at every MD step.
    2. Runs genuine ASE MD (``VelocityVerlet`` or ``Langevin``) for ``equil_steps`` +
       ``average_steps``, sampling every ``sample_interval`` completed MD steps.
    3. Accumulates CIC permanent charge density, DFT-CES2 effective polarization bound charge
       (``rho_bound = -div(0.5 * alpha * E_QM)``), and species Pauli potential ``V_Pauli``.
    4. Returns ``CesMdOutput(f_md_ha=e_mm_total_ha, rho_mm=..., v_pauli=...)`` with exact
       double-counting-free energy accounting (``E_MM_pure = E_MM_total - E_MM_grid``).
    """

    def __init__(
        self,
        initial_atoms: Atoms,
        mm_calculator_factory: Callable[[], Calculator],
        charges: Sequence[float],
        dims: Tuple[int, int, int],
        *,
        mode: str = "dft-ces2",
        species_params: Optional[Mapping[str, PauliSpeciesParams]] = None,
        enable_induction: bool = True,
        charge_smearing_bohr: float = 0.5,
        integrator: str = "langevin",
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        friction_per_fs: float = 0.02,
        equil_steps: int = 10,
        average_steps: int = 20,
        sample_interval: int = 2,
        seed: int = 20261201,
    ) -> None:
        if not np.all(initial_atoms.pbc):
            raise ValueError("AseCesMdRunner requires periodic 3D atoms pbc=(True, True, True)")
        if average_steps < sample_interval or sample_interval < 1:
            raise ValueError("require average_steps >= sample_interval >= 1")
        if equil_steps < 0:
            raise ValueError("equil_steps must be >= 0")
        integ = integrator.lower()
        if integ not in ("langevin", "velocity_verlet"):
            raise ValueError(f"integrator must be 'langevin' or 'velocity_verlet', got {integrator!r}")
        mode_norm = mode.lower()
        if mode_norm not in ("dft-ces", "dft-ces2"):
            raise ValueError(f"mode must be 'dft-ces' or 'dft-ces2', got {mode!r}")

        self.initial_atoms = initial_atoms.copy()
        self.mm_calculator_factory = mm_calculator_factory
        self.charges = np.asarray(charges, dtype=np.float64)
        self.dims = (int(dims[0]), int(dims[1]), int(dims[2]))
        self.cell_bohr = np.asarray(initial_atoms.cell.array, dtype=np.float64) * ANGSTROM_TO_BOHR
        self.mode = mode_norm
        self.species_params: Dict[str, PauliSpeciesParams] = dict(species_params or {})
        self.enable_induction = bool(enable_induction)
        self.charge_smearing_bohr = float(charge_smearing_bohr)
        self.integrator = integ
        self.timestep_fs = float(timestep_fs)
        self.temperature_k = float(temperature_k)
        self.friction_per_fs = float(friction_per_fs)
        self.equil_steps = int(equil_steps)
        self.average_steps = int(average_steps)
        self.sample_interval = int(sample_interval)
        self.seed = int(seed)
        self.last_diagnostics: Optional[AseCesMdDiagnostics] = None
        self.history: List[AseCesMdDiagnostics] = []

    def run_pass(self, qm_grids: QmGridExchange) -> Tuple[CesMdOutput, AseCesMdDiagnostics]:
        """Run one complete ASE MD pass under validated ``QmGridExchange`` grids."""
        qm_grids.validate(self.cell_bohr, self.dims)

        atoms = self.initial_atoms.copy()
        mm_calc = self.mm_calculator_factory()
        force_field_name = type(mm_calc).__name__
        ext_calc = CesExternalCalculator(
            mm_calc,
            qm_grids,
            self.charges,
            mode=self.mode,
            species_params=self.species_params,
            enable_induction=self.enable_induction,
        )
        atoms.calc = ext_calc

        dt = self.timestep_fs * ase_units.fs
        if self.integrator == "velocity_verlet":
            dyn: Any = VelocityVerlet(atoms, timestep=dt)
        else:
            rng = np.random.default_rng(self.seed)
            dyn = Langevin(
                atoms,
                timestep=dt,
                temperature_K=self.temperature_k,
                friction=self.friction_per_fs / ase_units.fs,
                rng=rng,
            )

        nx, ny, nz = self.dims
        n_total = nx * ny * nz
        cell_vol_bohr3 = abs(float(np.linalg.det(self.cell_bohr)))
        inv_voxel = n_total / cell_vol_bohr3

        rho_perm = np.zeros(self.dims, dtype=np.float64)
        pol_x = np.zeros(self.dims, dtype=np.float64)
        pol_y = np.zeros(self.dims, dtype=np.float64)
        pol_z = np.zeros(self.dims, dtype=np.float64)
        species_grids: Dict[str, np.ndarray] = {
            sym: np.zeros(self.dims, dtype=np.float64) for sym in self.species_params
        }

        e_field_grids: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        if self.mode == "dft-ces2" and self.enable_induction and self.species_params:
            e_field_grids, _ = compute_electric_field_and_sq_grids(
                qm_grids.phi_qm.values, self.cell_bohr
            )

        # Phase 1: Equilibration under live QM forces (no grid accumulation).
        if self.equil_steps > 0:
            dyn.run(self.equil_steps)

        # Phase 2: Production MD sampling keyed strictly by completed ASE `dyn.nsteps` relative
        # to `prod_start_step` (matching Rust `ces.rs`'s timestep-keyed sampling contract).
        prod_start_step = int(dyn.nsteps)
        sampled_steps: List[int] = []
        last_sampled_step: Optional[int] = None
        sum_e_total_ha = 0.0
        sum_e_grid_ha = 0.0
        sum_e_pure_ha = 0.0
        first_forces: Optional[np.ndarray] = None
        last_forces: Optional[np.ndarray] = None
        symbols = atoms.get_chemical_symbols()

        def sample_observer() -> None:
            nonlocal last_sampled_step, sum_e_total_ha, sum_e_grid_ha, sum_e_pure_ha
            nonlocal first_forces, last_forces
            cur_step = int(dyn.nsteps)
            rel = cur_step - prod_start_step
            if rel <= 0 or (rel % self.sample_interval) != 0 or cur_step == last_sampled_step:
                return
            last_sampled_step = cur_step
            # Ensure energy & forces are evaluated at the exact sampled frame.
            _ = atoms.get_potential_energy()
            _ = atoms.get_forces()
            sampled_steps.append(cur_step)

            sum_e_total_ha += ext_calc.last_e_total_ha
            sum_e_grid_ha += ext_calc.last_e_grid_ha
            sum_e_pure_ha += ext_calc.last_e_mm_pure_ha
            if ext_calc.last_f_grid_ha_bohr is not None:
                f_copy = ext_calc.last_f_grid_ha_bohr.copy()
                if first_forces is None:
                    first_forces = f_copy
                last_forces = f_copy

            scaled = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=np.float64)
            for i in range(len(atoms)):
                frac = scaled[i]
                q = float(self.charges[i])
                if q != 0.0:
                    accumulate_cic_in_place(rho_perm, frac, q * inv_voxel)
                sym = symbols[i]
                if self.mode == "dft-ces2" and sym in self.species_params:
                    params = self.species_params[sym]
                    accumulate_cic_in_place(species_grids[sym], frac, inv_voxel)
                    if (
                        self.enable_induction
                        and params.polarizability_alpha_bohr3 > 0.0
                        and e_field_grids is not None
                    ):
                        half_alpha = 0.5 * params.polarizability_alpha_bohr3
                        ex_val, _ = sample_grid_trilinear_and_gradient(
                            e_field_grids[0], self.cell_bohr, frac
                        )
                        ey_val, _ = sample_grid_trilinear_and_gradient(
                            e_field_grids[1], self.cell_bohr, frac
                        )
                        ez_val, _ = sample_grid_trilinear_and_gradient(
                            e_field_grids[2], self.cell_bohr, frac
                        )
                        accumulate_cic_in_place(pol_x, frac, half_alpha * ex_val * inv_voxel)
                        accumulate_cic_in_place(pol_y, frac, half_alpha * ey_val * inv_voxel)
                        accumulate_cic_in_place(pol_z, frac, half_alpha * ez_val * inv_voxel)

        dyn.attach(sample_observer, interval=1)
        dyn.run(self.average_steps)
        # Ensure the final completed step is sampled if ASE did not fire post-step observer on it.
        sample_observer()

        n_samples = len(sampled_steps)
        if n_samples == 0:
            raise RuntimeError("ASE MD collected 0 samples")
        inv_samples = 1.0 / n_samples

        rho_mm = rho_perm * inv_samples
        v_pauli_arr: Optional[np.ndarray] = None
        if self.mode == "dft-ces2":
            if self.enable_induction and self.species_params:
                rho_bound = bound_charge_from_polarization(
                    (pol_x * inv_samples, pol_y * inv_samples, pol_z * inv_samples),
                    self.cell_bohr,
                )
                rho_mm = rho_mm + rho_bound
            if self.species_params:
                v_pauli_arr = np.zeros(self.dims, dtype=np.float64)
                for sym, params in self.species_params.items():
                    if params.repulsion_a_ha_bohr3 > 0.0:
                        avg_sp = species_grids[sym] * inv_samples
                        v_pauli_arr += params.repulsion_a_ha_bohr3 * gaussian_convolve_grid(
                            avg_sp, self.cell_bohr, params.pauli_radius_bohr()
                        )
                v_pauli_arr = np.maximum(v_pauli_arr, 0.0)

        if self.charge_smearing_bohr > 0.0:
            rho_mm = gaussian_convolve_grid(rho_mm, self.cell_bohr, self.charge_smearing_bohr)

        rho_grid = CesScalarGrid.new_for_cell("rho_mm", "e/Bohr^3", self.cell_bohr, self.dims, rho_mm)
        v_pauli_grid = (
            CesScalarGrid.new_for_cell("v_pauli", "Ha", self.cell_bohr, self.dims, v_pauli_arr)
            if v_pauli_arr is not None
            else None
        )
        mm_grids = MmGridExchange(rho_mm=rho_grid, v_pauli=v_pauli_grid)
        mm_grids.validate(self.cell_bohr, self.dims)

        e_mm_total_ha = sum_e_total_ha * inv_samples
        e_mm_grid_ha = sum_e_grid_ha * inv_samples
        e_mm_pure_ha = sum_e_pure_ha * inv_samples

        diag = AseCesMdDiagnostics(
            force_field=force_field_name,
            integrator=self.integrator,
            samples_collected=n_samples,
            sampled_steps=tuple(sampled_steps),
            e_mm_total_ha=e_mm_total_ha,
            e_mm_grid_ha=e_mm_grid_ha,
            e_mm_pure_ha=e_mm_pure_ha,
            mm_grids=mm_grids,
            first_sample_forces_ha_bohr=first_forces,
            last_sample_forces_ha_bohr=last_forces,
        )
        self.last_diagnostics = diag
        self.history.append(diag)

        md_out = CesMdOutput(
            f_md_ha=e_mm_total_ha,
            rho_mm=mm_grids.rho_mm.values,
            v_pauli=mm_grids.v_pauli.values if mm_grids.v_pauli is not None else None,
        )
        return md_out, diag

    def __call__(self, phi_qm: Any, n_e: Any) -> CesMdOutput:
        """``DftCesDriver`` callback signature ``md_runner(phi_qm, n_e) -> CesMdOutput``."""
        qm_grids = QmGridExchange(
            phi_qm=CesScalarGrid.new_for_cell(
                "phi_qm", "Ha/e", self.cell_bohr, self.dims, np.asarray(phi_qm, dtype=np.float64)
            ),
            n_qm=CesScalarGrid.new_for_cell(
                "n_qm",
                "electrons/Bohr^3",
                self.cell_bohr,
                self.dims,
                np.asarray(n_e, dtype=np.float64),
            ),
        )
        md_out, _ = self.run_pass(qm_grids)
        return md_out


def build_ces_energy_ledger(
    result: CesResult,
    md_diag: AseCesMdDiagnostics,
) -> Dict[str, float]:
    """Assemble BAANDI's double-counting-free DFT-CES energy ledger (Hartree).

    Matches ``dft_physics::ces::CesEnergyLedger``:
    - ``e_qm_embedded_ha = E_QM_pol + E_el_mm + E_ion_mm + E_pauli``
    - ``e_ces_qm_ha = E_el_mm + E_ion_mm + E_pauli``
    - ``e_qm_internal_ha = e_qm_embedded_ha - e_ces_qm_ha``
    - ``e_mm_pure_ha = e_mm_total_ha - e_mm_grid_ha``
    - ``e_ces_total_ha = e_qm_embedded_ha + e_mm_pure_ha`` (equivalently ``E_QM_int + E_MM_total``
      at exact QM-MM electrostatic self-consistency).
    """
    e_ces_qm = result.e_el_mm_ha + result.e_ion_mm_ha + result.e_pauli_ha
    e_qm_embedded = result.e_qm_pol_ha + e_ces_qm
    e_qm_internal = e_qm_embedded - e_ces_qm
    e_mm_pure = md_diag.e_mm_total_ha - md_diag.e_mm_grid_ha
    return {
        "e_qm_embedded_ha": e_qm_embedded,
        "e_ces_qm_ha": e_ces_qm,
        "e_qm_internal_ha": e_qm_internal,
        "e_mm_total_ha": md_diag.e_mm_total_ha,
        "e_mm_grid_ha": md_diag.e_mm_grid_ha,
        "e_mm_pure_ha": e_mm_pure,
        "e_ces_total_ha": e_qm_embedded + e_mm_pure,
    }


__all__ = [
    "CesGridMetadata",
    "CesScalarGrid",
    "QmGridExchange",
    "MmGridExchange",
    "PauliSpeciesParams",
    "CesExternalCalculator",
    "AseCesMdDiagnostics",
    "AseCesMdRunner",
    "build_ces_energy_ledger",
    "gaussian_convolve_grid",
    "compute_electric_field_and_sq_grids",
    "bound_charge_from_polarization",
    "sample_grid_trilinear_and_gradient",
    "accumulate_cic_in_place",
    "DftCesDriver",
]
