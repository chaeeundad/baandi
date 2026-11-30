"""Comprehensive unit tests for Track C Subtractive QM/MLIP & DFT-CES drivers.

Runs cleanly with either pytest or stdlib unittest, with or without NumPy/ASE.
ASE-specific integration tests skip cleanly when ASE is not installed.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

# Ensure `python/` is importable when running unittest directly from repo root.
PYTHON_ROOT = Path(__file__).resolve().parents[2]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import baandi
from baandi import (
    DftCesDriver,
    LinkAtom,
    SubtractiveQMMM,
    build_core_subsystem,
    project_subtractive_forces,
    read_cube_grid,
    write_cube_grid,
)
from baandi.qmmm import (
    HAS_ASE,
    HAS_NUMPY,
    BaandiCliCesQmRunner,
    CesMdOutput,
    CesQmOutput,
    MmChargeSite,
    _det3,
    _inv3,
    _minimum_image_displacement,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _vec_list(arr):
    if HAS_NUMPY and hasattr(arr, "tolist"):
        return arr.tolist()
    return [list(row) for row in arr]


def _max_abs_diff_2d(a, b) -> float:
    aa, bb = _vec_list(a), _vec_list(b)
    assert len(aa) == len(bb)
    return max(
        abs(aa[i][c] - bb[i][c])
        for i in range(len(aa))
        for c in range(3)
    )


def _norm3(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cross3(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


class AnalyticPairCalculator:
    """Smooth, translationally & rotationally invariant pair potential.

    Supports both open BC and general 3D triclinic PBC via minimum-image
    distances, and optionally softened Coulomb coupling to external MM sites.
    """

    def __init__(
        self,
        *,
        k_map,
        r0_map,
        alpha: float = 0.85,
        coulomb_q_map=None,
        coulomb_softening: float = 0.65,
        enable_mm_charges: bool = False,
    ) -> None:
        self.k_map = dict(k_map)
        self.r0_map = dict(r0_map)
        self.alpha = float(alpha)
        self.coulomb_q_map = dict(coulomb_q_map or {})
        self.coulomb_softening = float(coulomb_softening)
        self.supports_mm_charges = bool(enable_mm_charges)

    def _pair_params(self, s1: str, s2: str):
        key = tuple(sorted((s1, s2)))
        k = self.k_map.get(key, 1.2)
        r0 = self.r0_map.get(key, 1.35)
        return k, r0

    def _eval_impl(self, positions, symbols, cell=None, pbc=False, mm_charges=None):
        pos = _vec_list(positions)
        n = len(pos)
        if isinstance(pbc, bool):
            pbc_flags = (pbc, pbc, pbc)
        else:
            pbc_flags = tuple(bool(x) for x in pbc)
        cell_rows = _vec_list(cell) if cell is not None else None
        cell_inv = _inv3(cell_rows) if (any(pbc_flags) and cell_rows is not None) else None

        energy = 0.0
        forces = [[0.0, 0.0, 0.0] for _ in range(n)]

        # Smooth Morse-like + Gaussian-damped pair potential:
        # u(r) = k * (1 - exp(-alpha * (r - r0)))^2 + 0.15 * k * exp(-0.3 * r^2)
        for i in range(n):
            for j in range(i + 1, n):
                d = _minimum_image_displacement(pos[i], pos[j], cell_rows, cell_inv, pbc_flags)
                r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                r = math.sqrt(r2)
                k, r0 = self._pair_params(symbols[i], symbols[j])
                ex = math.exp(-self.alpha * (r - r0))
                one_minus = 1.0 - ex
                g = math.exp(-0.3 * r2)
                energy += k * one_minus * one_minus + 0.15 * k * g
                # du/dr
                du_dr = 2.0 * k * one_minus * (self.alpha * ex) - 0.09 * k * r * g
                # d = R_j - R_i => dE/dR_j = (du/dr) * (d / r), F_j = -dE/dR_j
                coeff = du_dr / r
                for c in range(3):
                    f_on_j = -coeff * d[c]
                    forces[j][c] += f_on_j
                    forces[i][c] -= f_on_j

        mm_forces = None
        if mm_charges is not None:
            if not self.supports_mm_charges:
                raise NotImplementedError("mm_charges disabled on this calculator")
            mm_forces = [[0.0, 0.0, 0.0] for _ in range(len(mm_charges))]
            s2 = self.coulomb_softening * self.coulomb_softening
            for a_idx, site in enumerate(mm_charges):
                r_m = site.position
                q_m = site.charge
                for i in range(n):
                    q_i = self.coulomb_q_map.get(symbols[i], 0.25)
                    d = _minimum_image_displacement(pos[i], r_m, cell_rows, cell_inv, pbc_flags)
                    r2_soft = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + s2
                    inv_r = 1.0 / math.sqrt(r2_soft)
                    inv_r3 = inv_r * inv_r * inv_r
                    energy += q_i * q_m * inv_r
                    # dE/dR_m = -q_i q_m * d / (r^2 + s^2)^(3/2) => F_m = +q_i q_m * d / r^3
                    pref = q_i * q_m * inv_r3
                    for c in range(3):
                        f_on_m = pref * d[c]
                        mm_forces[a_idx][c] += f_on_m
                        forces[i][c] -= f_on_m

        return energy, forces, mm_forces

    def calculate_arrays(self, positions, symbols, *, cell=None, pbc=False, mm_charges=None):
        e, f, mm_f = self._eval_impl(positions, symbols, cell=cell, pbc=pbc, mm_charges=mm_charges)
        if mm_charges is not None:
            return e, f, mm_f
        return e, f


class SubtractiveQMMMTests(unittest.TestCase):
    def _make_models(self, *, high_ee: bool = False, low_ee: bool = False):
        high = AnalyticPairCalculator(
            k_map={
                ("C", "C"): 2.4,
                ("C", "H"): 1.9,
                ("C", "O"): 3.1,
                ("H", "H"): 1.3,
                ("H", "O"): 2.2,
                ("O", "O"): 2.8,
            },
            r0_map={
                ("C", "C"): 1.48,
                ("C", "H"): 1.09,
                ("C", "O"): 1.24,
                ("H", "H"): 0.78,
                ("H", "O"): 0.97,
                ("O", "O"): 1.32,
            },
            alpha=0.92,
            coulomb_q_map={"C": 0.35, "O": -0.55, "H": 0.20},
            enable_mm_charges=high_ee,
        )
        low = AnalyticPairCalculator(
            k_map={
                ("C", "C"): 1.8,
                ("C", "H"): 1.4,
                ("C", "O"): 2.3,
                ("H", "H"): 0.9,
                ("H", "O"): 1.7,
                ("O", "O"): 2.1,
            },
            r0_map={
                ("C", "C"): 1.54,
                ("C", "H"): 1.12,
                ("C", "O"): 1.29,
                ("H", "H"): 0.85,
                ("H", "O"): 1.02,
                ("O", "O"): 1.40,
            },
            alpha=0.78,
            coulomb_q_map={"C": 0.28, "O": -0.42, "H": 0.14},
            enable_mm_charges=low_ee,
        )
        return high, low

    def _shared_frontier_geometry(self):
        # 6-atom cluster/chain where QM atom 1 is a SHARED FRONTIER ATOM
        # bonded to TWO distinct MM hosts (3 and 4), plus QM atom 0 bonded to MM 5!
        symbols = ["O", "C", "H", "C", "C", "H"]
        positions = [
            [0.20, 0.15, 0.10],  # 0: QM (O)
            [1.42, 0.35, 0.25],  # 1: QM shared frontier (C)
            [0.05, 1.08, -0.15], # 2: QM (H)
            [2.75, 0.95, 0.65],  # 3: MM linked to QM 1
            [1.95, -0.92, 0.88], # 4: MM linked to QM 1 (2nd link bond on QM 1!)
            [-0.95, -0.45, 0.72], # 5: MM linked to QM 0
        ]
        qm_indices = [0, 1, 2]
        link_atoms = [
            LinkAtom(qm_index=1, mm_index=3, ratio=0.723, symbol="H"),
            LinkAtom(qm_index=1, mm_index=4, ratio=0.680, symbol="H"),
            LinkAtom(qm_index=0, mm_index=5, ratio=0.750, symbol="H"),
        ]
        return positions, symbols, qm_indices, link_atoms

    def _fd_forces(self, calc: SubtractiveQMMM, positions, symbols, cell=None, pbc=False, h: float = 1e-4):
        n = len(positions)
        f_fd = [[0.0, 0.0, 0.0] for _ in range(n)]

        def eval_e(pos):
            return calc.calculate_arrays(
                pos, symbols, cell=cell, pbc=pbc, properties=("energy",)
            ).energy

        for i in range(n):
            for c in range(3):
                # 4th-order central finite difference: O(h^4) truncation error.
                p_m2 = [list(r) for r in positions]
                p_m1 = [list(r) for r in positions]
                p_p1 = [list(r) for r in positions]
                p_p2 = [list(r) for r in positions]
                p_m2[i][c] -= 2.0 * h
                p_m1[i][c] -= h
                p_p1[i][c] += h
                p_p2[i][c] += 2.0 * h
                d_e = (eval_e(p_m2) - 8.0 * eval_e(p_m1) + 8.0 * eval_e(p_p1) - eval_e(p_p2)) / (
                    12.0 * h
                )
                f_fd[i][c] = -d_e
        return f_fd

    def test_1_exact_fd_forces_open_bc_and_wrapped_triclinic_pbc(self):
        """Test 1: Exact FD forces (< 1e-9) with shared frontier atom under open BC & wrapped 3D PBC."""
        high, low = self._make_models()
        positions, symbols, qm_indices, link_atoms = self._shared_frontier_geometry()
        calc = SubtractiveQMMM(high, low, qm_indices, link_atoms)

        # (a) Open boundary conditions
        res_open = calc.calculate_arrays(positions, symbols, cell=None, pbc=False)
        fd_open = self._fd_forces(calc, positions, symbols, cell=None, pbc=False)
        err_open = _max_abs_diff_2d(res_open.forces, fd_open)
        self.assertLess(err_open, 1e-9, f"open BC FD max error {err_open:.3e}")

        # (b) Skew triclinic 3D PBC with wrapped MM bonds across multiple cell boundaries!
        cell = [
            [9.5, 0.4, 0.0],
            [0.8, 9.2, 0.3],
            [0.2, 0.5, 9.8],
        ]
        wrapped_positions = [list(r) for r in positions]
        # Shift MM atoms 3, 4, 5 by non-zero integer lattice vectors so every
        # link bond wraps across periodic boundaries!
        shifts = {3: (1, -1, 0), 4: (-1, 1, 1), 5: (0, 1, -1)}
        for idx, (s0, s1, s2) in shifts.items():
            for c in range(3):
                wrapped_positions[idx][c] += (
                    s0 * cell[0][c] + s1 * cell[1][c] + s2 * cell[2][c]
                )

        # Verify unwrapped link positions match open-BC link positions to machine precision!
        core_open, _, _, _ = build_core_subsystem(
            positions, symbols, cell=None, pbc=False, qm_indices=qm_indices, link_atoms=link_atoms
        )
        core_pbc, core_syms, qm_map, link_map = build_core_subsystem(
            wrapped_positions, symbols, cell=cell, pbc=True, qm_indices=qm_indices, link_atoms=link_atoms
        )
        self.assertLess(_max_abs_diff_2d(core_open, core_pbc), 1e-13)
        self.assertEqual(core_syms, ["O", "C", "H", "H", "H", "H"])
        self.assertEqual(qm_map, {0: 0, 1: 1, 2: 2})
        self.assertEqual(set(link_map.keys()), {3, 4, 5})

        res_pbc = calc.calculate_arrays(wrapped_positions, symbols, cell=cell, pbc=True)
        fd_pbc = self._fd_forces(calc, wrapped_positions, symbols, cell=cell, pbc=True)
        err_pbc = _max_abs_diff_2d(res_pbc.forces, fd_pbc)
        self.assertLess(err_pbc, 1e-9, f"wrapped 3D PBC FD max error {err_pbc:.3e}")

        # (c) Electrostatic embedding passthrough: both high & low support mm_charges (EE-ONIOM)
        high_ee, low_ee = self._make_models(high_ee=True, low_ee=True)
        mm_q = {3: 0.45, 4: -0.30, 5: -0.15}
        calc_ee_both = SubtractiveQMMM(high_ee, low_ee, qm_indices, link_atoms, mm_charges=mm_q)
        res_ee_both = calc_ee_both.calculate_arrays(positions, symbols, cell=None, pbc=False)
        fd_ee_both = self._fd_forces(calc_ee_both, positions, symbols, cell=None, pbc=False)
        self.assertLess(_max_abs_diff_2d(res_ee_both.forces, fd_ee_both), 1e-9)

        # (d) Electrostatic embedding passthrough: only high supports mm_charges (low neutral)
        high_ee2, low_mech = self._make_models(high_ee=True, low_ee=False)
        calc_ee_high = SubtractiveQMMM(high_ee2, low_mech, qm_indices, link_atoms, mm_charges=mm_q)
        res_ee_high = calc_ee_high.calculate_arrays(positions, symbols, cell=None, pbc=False)
        fd_ee_high = self._fd_forces(calc_ee_high, positions, symbols, cell=None, pbc=False)
        self.assertLess(_max_abs_diff_2d(res_ee_high.forces, fd_ee_high), 1e-9)

    def test_2_zero_mismatch_identity_and_full_qm_limit(self):
        """Test 2: high == low identity (< 1e-13) and full-QM limit (N_M = 0)."""
        high, low = self._make_models(high_ee=True, low_ee=True)
        positions, symbols, qm_indices, link_atoms = self._shared_frontier_geometry()

        # Zero-mismatch identity (mechanical): high == low
        calc_same = SubtractiveQMMM(low, low, qm_indices, link_atoms)
        res_same = calc_same.calculate_arrays(positions, symbols)
        e_low, f_low = low.calculate_arrays(positions, symbols)
        self.assertLess(abs(res_same.energy - e_low), 1e-13)
        self.assertLess(_max_abs_diff_2d(res_same.forces, f_low), 1e-13)
        decomp = calc_same.results["qmmm_decomposition"]
        self.assertAlmostEqual(decomp["e_high_core"], decomp["e_low_core"], places=14)
        self.assertAlmostEqual(decomp["e_total"], decomp["e_low_full"], places=14)

        # Zero-mismatch identity with electrostatic embedding (zero double counting!)
        calc_same_ee = SubtractiveQMMM(
            low, low, qm_indices, link_atoms, mm_charges={3: 0.5, 4: -0.3, 5: -0.2}
        )
        res_same_ee = calc_same_ee.calculate_arrays(positions, symbols)
        self.assertLess(abs(res_same_ee.energy - e_low), 1e-13)
        self.assertLess(_max_abs_diff_2d(res_same_ee.forces, f_low), 1e-13)

        # Full-QM limit (N_M = 0, no link atoms)
        all_qm = list(range(len(positions)))
        calc_full_qm = SubtractiveQMMM(high, low, all_qm, link_atoms=())
        res_full_qm = calc_full_qm.calculate_arrays(positions, symbols)
        e_high_full, f_high_full = high.calculate_arrays(positions, symbols)
        self.assertLess(abs(res_full_qm.energy - e_high_full), 1e-13)
        self.assertLess(_max_abs_diff_2d(res_full_qm.forces, f_high_full), 1e-13)

    def test_3_linear_and_angular_momentum_conservation(self):
        """Test 3: Exact linear momentum (< 1e-12) and 3D torque (< 1e-12) conservation."""
        high, low = self._make_models(high_ee=True, low_ee=True)
        positions, symbols, qm_indices, link_atoms = self._shared_frontier_geometry()

        for mm_q in (None, {3: 0.45, 4: -0.30, 5: -0.15}):
            calc = SubtractiveQMMM(high, low, qm_indices, link_atoms, mm_charges=mm_q)
            res = calc.calculate_arrays(positions, symbols, cell=None, pbc=False)
            forces = _vec_list(res.forces)

            # Linear momentum: ||sum_i F_i|| < 1e-12
            sum_f = [sum(f[c] for f in forces) for c in range(3)]
            self.assertLess(_norm3(sum_f), 1e-12, f"non-zero net force {sum_f}")

            # 3D angular momentum / torque: ||sum_i R_i x F_i|| < 1e-12
            net_torque = [0.0, 0.0, 0.0]
            for r, f in zip(positions, forces):
                t = _cross3(r, f)
                for c in range(3):
                    net_torque[c] += t[c]
            self.assertLess(_norm3(net_torque), 1e-12, f"non-zero net torque {net_torque}")

        # Also verify linear momentum conservation under wrapped 3D triclinic PBC.
        cell = [[9.5, 0.4, 0.0], [0.8, 9.2, 0.3], [0.2, 0.5, 9.8]]
        calc_pbc = SubtractiveQMMM(high, low, qm_indices, link_atoms)
        res_pbc = calc_pbc.calculate_arrays(positions, symbols, cell=cell, pbc=True)
        forces_pbc = _vec_list(res_pbc.forces)
        sum_f_pbc = [sum(f[c] for f in forces_pbc) for c in range(3)]
        self.assertLess(_norm3(sum_f_pbc), 1e-12)

    def test_validation_guards(self):
        """Fail-closed validation on invalid LinkAtom, partition, PBC, and mm_charges."""
        with self.assertRaises(ValueError):
            LinkAtom(0, 0, ratio=0.7)
        with self.assertRaises(ValueError):
            LinkAtom(0, 1, ratio=0.0)
        with self.assertRaises(ValueError):
            LinkAtom(0, 1, ratio=1.0)
        with self.assertRaises(ValueError):
            LinkAtom(0, 1, ratio=float("nan"))

        positions, symbols, qm_indices, link_atoms = self._shared_frontier_geometry()
        with self.assertRaises(ValueError):
            build_core_subsystem(positions, symbols, cell=None, pbc=True, qm_indices=qm_indices)
        with self.assertRaises(ValueError):
            build_core_subsystem(
                positions, symbols, cell=[[1, 0, 0], [2, 0, 0], [0, 0, 1]], pbc=True, qm_indices=qm_indices
            )

        high_no_ee, low = self._make_models(high_ee=False, low_ee=False)
        calc_bad = SubtractiveQMMM(high_no_ee, low, qm_indices, link_atoms, mm_charges={3: 0.5})
        with self.assertRaises(NotImplementedError):
            calc_bad.calculate_arrays(positions, symbols)

        high_ee, _ = self._make_models(high_ee=True, low_ee=False)
        calc_qm_charge = SubtractiveQMMM(high_ee, low, qm_indices, link_atoms, mm_charges={0: 0.5})
        with self.assertRaises(ValueError):
            calc_qm_charge.calculate_arrays(positions, symbols)


class CubeGridTests(unittest.TestCase):
    def test_4_cube_round_trip_skew_triclinic_and_mismatch_rejection(self):
        """Test 4: Skew triclinic .cube round-trip (< 1e-15) & strict validation."""
        dims = (4, 5, 6)
        cell_bohr = [
            [7.25, 0.35, -0.15],
            [0.62, 6.80, 0.44],
            [-0.21, 0.51, 8.10],
        ]
        atoms = [
            {"atomic_number": 8, "charge": 6.0, "position_bohr": [1.1, 2.2, 3.3]},
            {"atomic_number": 1, "charge": 1.0, "position_bohr": [2.4, 2.7, 3.8]},
        ]
        grid = [
            [
                [
                    math.sin(0.7 * i + 0.3 * j - 0.5 * k) * 1.234567890123456
                    + 0.01 * (i - 2 * j + 3 * k)
                    for k in range(dims[2])
                ]
                for j in range(dims[1])
            ]
            for i in range(dims[0])
        ]

        with tempfile.TemporaryDirectory() as tmp:
            cube_path = Path(tmp) / "skew_field.cube"
            write_cube_grid(cube_path, grid, cell_bohr, atoms=atoms, label="electrostatic_potential")

            parsed = read_cube_grid(
                cube_path,
                expected_dims=dims,
                expected_cell_bohr=cell_bohr,
                expected_origin_bohr=(0.0, 0.0, 0.0),
            )
            self.assertEqual(parsed.dims, dims)
            self.assertEqual(len(parsed.atoms), 2)

            vals = parsed.values.tolist() if HAS_NUMPY else parsed.values
            max_err = max(
                abs(vals[i][j][k] - grid[i][j][k])
                for i in range(dims[0])
                for j in range(dims[1])
                for k in range(dims[2])
            )
            self.assertLess(max_err, 1e-15, f"cube round-trip error {max_err:.3e}")

            expected_cell_vol = abs(_det3(cell_bohr))
            expected_voxel_vol = expected_cell_vol / (dims[0] * dims[1] * dims[2])
            self.assertAlmostEqual(parsed.voxel_volume_bohr3, expected_voxel_vol, places=13)

            # Cross-validate against repo's independent scripts/read_cube.py validator!
            validator_path = REPO_ROOT / "scripts" / "read_cube.py"
            if validator_path.exists():
                spec = importlib.util.spec_from_file_location("read_cube_validator", validator_path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                checked = mod.read_cube(cube_path)
                self.assertEqual(tuple(checked["dims"]), dims)
                self.assertAlmostEqual(checked["integral"], parsed.integral, places=13)

            # Reject mismatched dims
            with self.assertRaises(ValueError):
                read_cube_grid(cube_path, expected_dims=(4, 5, 7))

            # Reject mismatched cell (> 1e-10 Bohr)
            bad_cell = [list(r) for r in cell_bohr]
            bad_cell[1][2] += 1e-7
            with self.assertRaises(ValueError):
                read_cube_grid(cube_path, expected_cell_bohr=bad_cell, cell_tol_bohr=1e-10)

            # Reject mismatched origin
            with self.assertRaises(ValueError):
                read_cube_grid(cube_path, expected_origin_bohr=(1e-6, 0.0, 0.0))

            # Reject Angstrom (negative axis count) cube
            ang_path = Path(tmp) / "angstrom.cube"
            text = cube_path.read_text(encoding="utf-8").splitlines()
            parts = text[3].split()
            parts[0] = f"-{parts[0]}"
            text[3] = " ".join(parts)
            ang_path.write_text("\n".join(text) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cube_grid(ang_path)

            # Reject orbital (negative atom count) cube
            orb_path = Path(tmp) / "orbital.cube"
            text2 = cube_path.read_text(encoding="utf-8").splitlines()
            p2 = text2[2].split()
            p2[0] = "-2"
            text2[2] = " ".join(p2)
            orb_path.write_text("\n".join(text2) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cube_grid(orb_path)


class DftCesDriverTests(unittest.TestCase):
    def _build_coupled_dipole_model(self):
        """Self-consistent coupled dipole-polarizable 3D-grid QM <-> MD toy system.

        Exact fixed point:
            phi_mm(r)  = c_coul * rho_mm(r)
            phi_qm(r)  = phi_qm_0(r) + chi_qm * phi_mm(r)
            rho_mm*(r) = rho_mm_0(r) - alpha_md * phi_qm*(r)

        With exact double-counting-free free energy:
            E_QM_pol   = E_0 + 0.5 * alpha_qm * <phi_mm, phi_mm> * dV
            E_el_mm    = -0.6 * <rho_mm, phi_qm> * dV
            E_ion_mm   =  1.6 * <rho_mm, phi_qm> * dV   (so E_el_mm + E_ion_mm = <rho_mm, phi_qm> * dV)
            F_MD       = F_0 + <rho_mm_0, phi_qm> * dV - 0.5 * alpha_md * <phi_qm, phi_qm> * dV
            A_CES      = E_QM_pol + E_Pauli + F_MD
        """
        dims = (4, 4, 4)
        dv = 0.25
        c_coul = 1.4
        chi_qm = 0.22
        alpha_qm = 0.18
        alpha_md = 0.25
        e0 = -12.345
        f0 = -4.567

        # Zero-mean 3D periodic permanent fields
        def make_grid(fn):
            raw = [
                [[fn(i, j, k) for k in range(dims[2])] for j in range(dims[1])]
                for i in range(dims[0])
            ]
            mean = sum(v for p in raw for r in p for v in r) / (dims[0] * dims[1] * dims[2])
            return [[[v - mean for v in r] for r in p] for p in raw]

        phi_qm_0 = make_grid(
            lambda i, j, k: 0.4 * math.sin(2.0 * math.pi * i / dims[0])
            + 0.25 * math.cos(2.0 * math.pi * (j + k) / dims[1])
        )
        rho_mm_0 = make_grid(
            lambda i, j, k: 0.3 * math.cos(2.0 * math.pi * i / dims[0])
            - 0.2 * math.sin(2.0 * math.pi * k / dims[2])
        )

        # Analytic exact fixed point
        denom = 1.0 + alpha_md * c_coul * chi_qm
        phi_star = [
            [
                [
                    (phi_qm_0[i][j][k] + chi_qm * c_coul * rho_mm_0[i][j][k]) / denom
                    for k in range(dims[2])
                ]
                for j in range(dims[1])
            ]
            for i in range(dims[0])
        ]
        rho_star = [
            [
                [
                    (rho_mm_0[i][j][k] - alpha_md * phi_qm_0[i][j][k]) / denom
                    for k in range(dims[2])
                ]
                for j in range(dims[1])
            ]
            for i in range(dims[0])
        ]

        def dot3(a, b):
            aa = a.tolist() if HAS_NUMPY and hasattr(a, "tolist") else a
            bb = b.tolist() if HAS_NUMPY and hasattr(b, "tolist") else b
            return sum(
                aa[i][j][k] * bb[i][j][k]
                for i in range(dims[0])
                for j in range(dims[1])
                for k in range(dims[2])
            )

        phi_mm_star = [[[c_coul * v for v in r] for r in p] for p in rho_star]
        e_qm_pol_star = e0 + 0.5 * alpha_qm * dot3(phi_mm_star, phi_mm_star) * dv
        f_md_star = f0 + dot3(rho_mm_0, phi_star) * dv - 0.5 * alpha_md * dot3(phi_star, phi_star) * dv
        a_ces_star = e_qm_pol_star + f_md_star

        def qm_runner(rho_mm, v_pauli):
            rm = rho_mm.tolist() if HAS_NUMPY and hasattr(rho_mm, "tolist") else rho_mm
            vp = (
                (v_pauli.tolist() if HAS_NUMPY and hasattr(v_pauli, "tolist") else v_pauli)
                if v_pauli is not None
                else None
            )
            phi_mm = [[[c_coul * v for v in r] for r in p] for p in rm]
            phi_qm = [
                [
                    [phi_qm_0[i][j][k] + chi_qm * phi_mm[i][j][k] for k in range(dims[2])]
                    for j in range(dims[1])
                ]
                for i in range(dims[0])
            ]
            n_e = [
                [
                    [0.5 + 0.1 * phi_mm[i][j][k] for k in range(dims[2])]
                    for j in range(dims[1])
                ]
                for i in range(dims[0])
            ]
            e_qm_pol = e0 + 0.5 * alpha_qm * dot3(phi_mm, phi_mm) * dv
            e_couple = dot3(rm, phi_qm) * dv
            e_el_mm = -0.6 * e_couple
            e_ion_mm = 1.6 * e_couple
            e_pauli = dot3(n_e, vp) * dv if vp is not None else 0.0
            return (e_qm_pol, e_el_mm, e_ion_mm, e_pauli, phi_qm, n_e)

        def md_runner(phi_qm, n_e):
            pq = phi_qm.tolist() if HAS_NUMPY and hasattr(phi_qm, "tolist") else phi_qm
            rho_new = [
                [
                    [rho_mm_0[i][j][k] - alpha_md * pq[i][j][k] for k in range(dims[2])]
                    for j in range(dims[1])
                ]
                for i in range(dims[0])
            ]
            f_md = f0 + dot3(rho_mm_0, pq) * dv - 0.5 * alpha_md * dot3(pq, pq) * dv
            return (f_md, rho_new, None)

        return dims, qm_runner, md_runner, rho_star, phi_star, a_ces_star

    def test_5_dft_ces_convergence_free_energy_and_diis(self):
        """Test 5: DftCesDriver monotonic linear + DIIS convergence, exact A_CES, and certificate."""
        dims, qm_runner, md_runner, rho_star, phi_star, a_ces_star = self._build_coupled_dipole_model()
        zero_grid = [[[0.0 for _ in range(dims[2])] for _ in range(dims[1])] for _ in range(dims[0])]

        # (a) Linear damping: verify strictly monotonic residual decay & exact A_CES
        lin_driver = DftCesDriver(
            qm_runner,
            md_runner,
            beta=0.6,
            mixing="linear",
            max_outer_iterations=80,
            tol_energy_ha=1e-12,
            tol_density=1e-11,
            tol_phi=1e-11,
        )
        res_lin = lin_driver.run(zero_grid)
        self.assertTrue(res_lin.converged)
        self.assertTrue(res_lin.certificate.converged)
        self.assertGreaterEqual(res_lin.certificate.iterations, 2)
        self.assertLessEqual(res_lin.certificate.final_delta_energy_ha, 1e-12)
        self.assertLessEqual(res_lin.certificate.final_delta_density, 1e-11)
        self.assertLessEqual(res_lin.certificate.final_delta_phi, 1e-11)

        # Monotonic decay of outer density residual
        deltas = [rec.delta_density for rec in res_lin.history]
        for prev, curr in zip(deltas, deltas[1:]):
            self.assertLessEqual(curr, prev + 1e-15)

        # Exact double-counting-free coupled free energy A_CES = E_QM_pol + E_Pauli + F_MD
        self.assertAlmostEqual(res_lin.a_ces_ha, a_ces_star, places=11)
        self.assertAlmostEqual(
            res_lin.a_ces_ha,
            res_lin.e_qm_pol_ha + res_lin.e_pauli_ha + res_lin.f_md_ha,
            places=14,
        )
        # Verify E_DFT_total + F_MD differs by the double-counted electrostatic term!
        last_rec = res_lin.history[-1]
        self.assertGreater(abs(last_rec.e_el_mm_ha + last_rec.e_ion_mm_ha), 1e-3)
        self.assertAlmostEqual(
            (last_rec.e_dft_total_ha + last_rec.f_md_ha) - last_rec.a_ces_ha,
            last_rec.e_el_mm_ha + last_rec.e_ion_mm_ha,
            places=13,
        )

        # Verify converged fields match exact analytic fixed point
        rho_got = res_lin.rho_mm.tolist() if HAS_NUMPY else res_lin.rho_mm
        phi_got = res_lin.phi_qm.tolist() if HAS_NUMPY else res_lin.phi_qm
        max_rho_err = max(
            abs(rho_got[i][j][k] - rho_star[i][j][k])
            for i in range(dims[0])
            for j in range(dims[1])
            for k in range(dims[2])
        )
        max_phi_err = max(
            abs(phi_got[i][j][k] - phi_star[i][j][k])
            for i in range(dims[0])
            for j in range(dims[1])
            for k in range(dims[2])
        )
        self.assertLess(max_rho_err, 1e-10)
        self.assertLess(max_phi_err, 1e-10)

        # (b) Anderson / DIIS acceleration converges faster to the exact same fixed point!
        diis_driver = DftCesDriver(
            qm_runner,
            md_runner,
            beta=0.6,
            mixing="diis",
            mixing_history=5,
            max_outer_iterations=50,
            tol_energy_ha=1e-12,
            tol_density=1e-11,
            tol_phi=1e-11,
        )
        res_diis = diis_driver.run(zero_grid)
        self.assertTrue(res_diis.converged)
        self.assertLess(len(res_diis.history), len(res_lin.history))
        self.assertAlmostEqual(res_diis.a_ces_ha, a_ces_star, places=11)

        # (c) Unconverged outer loop produces explicit converged=False certificate
        short_driver = DftCesDriver(
            qm_runner, md_runner, beta=0.5, max_outer_iterations=1, tol_density=1e-12
        )
        res_short = short_driver.run(zero_grid)
        self.assertFalse(res_short.converged)
        self.assertFalse(res_short.certificate.converged)
        self.assertEqual(res_short.certificate.iterations, 1)

        # (d) DFT-CES2 with active V_Pauli field (using dataclass outputs)
        def qm_pauli(rho_mm, v_pauli):
            e_qp, e_el, e_ion, e_p, pq, ne = qm_runner(rho_mm, v_pauli)
            return CesQmOutput(e_qp, e_el, e_ion, e_p, pq, ne)

        def md_pauli(phi_qm, n_e):
            f_md, rho_new, _ = md_runner(phi_qm, n_e)
            ne_l = n_e.tolist() if HAS_NUMPY and hasattr(n_e, "tolist") else n_e
            vp_new = [[[0.05 * v for v in r] for r in p] for p in ne_l]
            return CesMdOutput(f_md, rho_new, vp_new)

        pauli_driver = DftCesDriver(
            qm_pauli,
            md_pauli,
            beta=0.6,
            mixing="diis",
            max_outer_iterations=40,
            tol_energy_ha=1e-11,
            tol_density=1e-10,
            tol_phi=1e-10,
        )
        res_pauli = pauli_driver.run(zero_grid, initial_v_pauli=zero_grid)
        self.assertTrue(res_pauli.converged)
        self.assertIsNotNone(res_pauli.v_pauli)
        self.assertGreater(abs(res_pauli.e_pauli_ha), 0.0)
        self.assertAlmostEqual(
            res_pauli.a_ces_ha,
            res_pauli.e_qm_pol_ha + res_pauli.e_pauli_ha + res_pauli.f_md_ha,
            places=14,
        )

    def test_5b_baandi_cli_ces_qm_runner_protocol(self):
        """Verify BaandiCliCesQmRunner TOML injection, cube I/O, and results.json parsing."""
        dims = (2, 2, 2)
        cell_bohr = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
        rho_in = [[[0.1 * (i + j + k) for k in range(2)] for j in range(2)] for i in range(2)]
        vp_in = [[[0.02 * (i + 1) for k in range(2)] for j in range(2)] for i in range(2)]

        # Create a small executable Python mock for `baandi run ... --output-dir ...`
        mock_script = f"""#!{sys.executable}
import json, sys
from pathlib import Path
sys.path.insert(0, {str(PYTHON_ROOT)!r})
from baandi.qmmm import read_cube_grid, write_cube_grid

assert sys.argv[1] == "run"
toml_path = Path(sys.argv[2])
out_dir = Path(sys.argv[4])
text = toml_path.read_text(encoding="utf-8")
assert "[embedding]" in text
assert "rho_mm_cube" in text
assert "v_pauli_cube" in text
assert "[output.volumetric]" in text

rho_line = [ln for ln in text.splitlines() if ln.startswith("rho_mm_cube")][0]
rho_cube_path = Path(json.loads(rho_line.split("=", 1)[1].strip()))
rho = read_cube_grid(rho_cube_path)

cell = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
phi_vals = [[[0.5 * (i - j + k) for k in range(2)] for j in range(2)] for i in range(2)]
ne_vals = [[[0.25 + 0.01 * (i + j + k) for k in range(2)] for j in range(2)] for i in range(2)]
write_cube_grid(out_dir / "electrostatic_potential.cube", phi_vals, cell, label="electrostatic_potential")
write_cube_grid(out_dir / "density.cube", ne_vals, cell, label="density")

result = {{
    "convergence": {{"converged": True}},
    "total_energy": {{"ha": -10.0}},
    "energies": {{
        "embedding": {{
            "el_mm_ha": -0.3,
            "ion_mm_ha": 0.45,
            "pauli_ha": 0.05,
            "total_ha": 0.20,
        }}
    }},
}}
(out_dir / "results.json").write_text(json.dumps(result), encoding="utf-8")
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_bin = tmp_path / "mock_baandi.py"
            mock_bin.write_text(mock_script, encoding="utf-8")
            mock_bin.chmod(0o755)

            base_toml = '[system]\nname = "ces-mock"\n'
            runner = BaandiCliCesQmRunner(
                baandi_bin=mock_bin,
                base_toml=base_toml,
                cell_bohr=cell_bohr,
                work_dir=tmp_path / "ces_work",
            )
            e_qm_pol, e_el_mm, e_ion_mm, e_pauli, phi_qm, n_e = runner(rho_in, vp_in)
            self.assertAlmostEqual(e_el_mm, -0.3, places=15)
            self.assertAlmostEqual(e_ion_mm, 0.45, places=15)
            self.assertAlmostEqual(e_pauli, 0.05, places=15)
            self.assertAlmostEqual(e_qm_pol, -10.0 - (-0.3 + 0.45 + 0.05), places=15)
            pq = phi_qm.tolist() if HAS_NUMPY else phi_qm
            ne = n_e.tolist() if HAS_NUMPY else n_e
            self.assertAlmostEqual(pq[1][0][1], 1.0, places=15)
            self.assertAlmostEqual(ne[1][1][1], 0.28, places=15)


@unittest.skipUnless(HAS_ASE, "ASE not installed")
class AseSubtractiveIntegrationTests(unittest.TestCase):
    def test_6_ase_subtractive_calculator_integration(self):
        """Test 6: Full ASE Atoms + Calculator integration for SubtractiveQMMM."""
        from ase import Atoms
        from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
        import numpy as np

        class AnalyticAseCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self, inner: AnalyticPairCalculator, **kwargs):
                super().__init__(**kwargs)
                self._inner = inner

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, list(properties), list(system_changes))
                pbc = tuple(bool(x) for x in self.atoms.pbc)
                cell = self.atoms.cell.array if any(pbc) else None
                e, f = self._inner.calculate_arrays(
                    self.atoms.get_positions(),
                    self.atoms.get_chemical_symbols(),
                    cell=cell,
                    pbc=pbc,
                )
                self.results = {"energy": e, "forces": np.asarray(f, dtype=float)}

        high_inner = AnalyticPairCalculator(
            k_map={("C", "H"): 2.0, ("C", "O"): 3.0}, r0_map={("C", "H"): 1.09, ("C", "O"): 1.24}
        )
        low_inner = AnalyticPairCalculator(
            k_map={("C", "H"): 1.4, ("C", "O"): 2.2}, r0_map={("C", "H"): 1.12, ("C", "O"): 1.29}
        )

        atoms = Atoms(
            symbols=["O", "C", "C", "C"],
            positions=[
                [0.0, 0.0, 0.0],
                [1.3, 0.1, 0.0],
                [2.6, 0.7, 0.2],
                [1.8, -1.1, 0.4],
            ],
            pbc=False,
        )
        link_atoms = [
            LinkAtom(1, 2, ratio=0.723, symbol="H"),
            LinkAtom(1, 3, ratio=0.680, symbol="H"),
        ]
        calc = SubtractiveQMMM(
            high_calc=AnalyticAseCalc(high_inner),
            low_calc=AnalyticAseCalc(low_inner),
            qm_indices=[0, 1],
            link_atoms=link_atoms,
        )
        atoms.calc = calc
        e_ase = atoms.get_potential_energy()
        f_ase = atoms.get_forces()

        # Matches standalone array core identically
        arr_calc = SubtractiveQMMM(high_inner, low_inner, [0, 1], link_atoms)
        res_arr = arr_calc.calculate_arrays(atoms.get_positions(), atoms.get_chemical_symbols())
        self.assertAlmostEqual(e_ase, res_arr.energy, places=13)
        np.testing.assert_allclose(f_ase, res_arr.forces, rtol=0.0, atol=1e-13)
        self.assertIn("qmmm_decomposition", calc.results)
        self.assertAlmostEqual(calc.results["qmmm_decomposition"]["e_total"], e_ase, places=14)

        with self.assertRaises(PropertyNotImplementedError):
            calc.get_property("stress", atoms)


class PackageExportsTests(unittest.TestCase):
    def test_top_level_exports(self):
        for name in (
            "LinkAtom",
            "SubtractiveQMMM",
            "DftCesDriver",
            "build_core_subsystem",
            "project_subtractive_forces",
            "read_cube_grid",
            "write_cube_grid",
        ):
            self.assertTrue(hasattr(baandi, name), f"baandi missing export {name}")
            self.assertIn(name, baandi.__all__)


if __name__ == "__main__":
    unittest.main()
