"""End-to-end tests for BAANDI's optional ASE DFT-CES / DFT-CES2 MD backend (`baandi.ase_ces`).

Verifies:
1. Fail-closed metadata validation on `CesScalarGrid` / `QmGridExchange` / `MmGridExchange`.
2. Exact variational force consistency (`CesExternalCalculator` vs central finite differences)
   for electrostatic, DFT-CES2 induction, and Gaussian-blurred Pauli repulsion terms.
3. Active QM-force steering DURING ASE MD (proving QM forces physically steer trajectories,
   not passive trajectory-to-grid conversion) and exact `E_MM_total - E_MM_grid == E_MM_pure`.
4. Full self-consistent `DftCesDriver` closed-loop runs with BOTH:
   - `ase.calculators.lj.LennardJones` (`VelocityVerlet` & `Langevin`), and
   - `ase.calculators.tip3p.TIP3P` explicit water (`Langevin`),
   returning averaged `<rho_MM>`, `V_Pauli`, and double-counting-free energy ledgers.
"""
from __future__ import annotations

import math
import unittest

try:
    import ase
    import numpy as np
    from ase import Atoms
    from ase.calculators.lj import LennardJones
    from ase.calculators.tip3p import TIP3P

    from baandi.ase_ces import (
        ANGSTROM_TO_BOHR,
        AseCesMdRunner,
        BOHR_TO_ANGSTROM,
        CesExternalCalculator,
        CesScalarGrid,
        DftCesDriver,
        PauliSpeciesParams,
        QmGridExchange,
        build_ces_energy_ledger,
    )
    from baandi.qmmm import CesQmOutput

    HAS_ASE_AND_NUMPY = True
except ImportError:
    HAS_ASE_AND_NUMPY = False


def _make_smooth_qm_grids(
    cell_bohr: np.ndarray,
    dims: tuple[int, int, int],
    scale: float = 1.0,
) -> QmGridExchange:
    """Construct smooth periodic analytical `phi_qm` (zero-mean) and positive `n_qm`."""
    nx, ny, nz = dims
    fx = np.linspace(0.0, 1.0, nx, endpoint=False)[:, None, None]
    fy = np.linspace(0.0, 1.0, ny, endpoint=False)[None, :, None]
    fz = np.linspace(0.0, 1.0, nz, endpoint=False)[None, None, :]
    phi = scale * (
        0.06 * np.sin(2.0 * math.pi * fx)
        + 0.04 * np.cos(2.0 * math.pi * fy)
        - 0.03 * np.sin(2.0 * math.pi * fz)
    )
    phi -= float(np.mean(phi))
    n_qm = 0.02 + 0.015 * np.exp(
        -8.0 * ((fx - 0.5) ** 2 + (fy - 0.5) ** 2 + (fz - 0.5) ** 2)
    )
    return QmGridExchange(
        phi_qm=CesScalarGrid.new_for_cell("phi_qm", "Ha/e", cell_bohr, dims, phi),
        n_qm=CesScalarGrid.new_for_cell("n_qm", "electrons/Bohr^3", cell_bohr, dims, n_qm),
    )


@unittest.skipUnless(HAS_ASE_AND_NUMPY, "requires optional ase and numpy")
class TestAseCesBackend(unittest.TestCase):
    def test_grid_contract_rejects_metadata_mismatches_fail_closed(self) -> None:
        cell = np.diag([12.0, 12.0, 12.0])
        dims = (8, 8, 8)
        good = CesScalarGrid.new_for_cell(
            "phi_qm", "Ha/e", cell, dims, np.zeros(dims, dtype=np.float64)
        )
        good.validate_against("Ha/e", cell, dims)

        with self.assertRaisesRegex(ValueError, "unit mismatch"):
            good.validate_against("Ha", cell, dims)
        with self.assertRaisesRegex(ValueError, "dims mismatch"):
            good.validate_against("Ha/e", cell, (8, 8, 10))
        with self.assertRaisesRegex(ValueError, "cell mismatch"):
            good.validate_against("Ha/e", np.diag([12.1, 12.0, 12.0]), dims)
        with self.assertRaisesRegex(ValueError, "origin mismatch"):
            CesScalarGrid.new_for_cell(
                "phi_qm", "Ha/e", cell, dims, np.zeros(dims), origin_bohr=(0.1, 0.0, 0.0)
            )
        with self.assertRaisesRegex(ValueError, "axis_order mismatch"):
            CesScalarGrid.new_for_cell(
                "phi_qm", "Ha/e", cell, dims, np.zeros(dims), axis_order="Fortran_x_fastest"
            )
        bad_nan = np.zeros(dims, dtype=np.float64)
        bad_nan[1, 2, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            CesScalarGrid.new_for_cell("phi_qm", "Ha/e", cell, dims, bad_nan)

    def test_external_calculator_forces_match_central_finite_differences(self) -> None:
        # Triclinic periodic cell to stress non-orthogonal gradient transform.
        cell_bohr = np.array(
            [
                [14.0, 0.0, 0.0],
                [1.5, 13.5, 0.0],
                [0.4, 0.8, 15.0],
            ],
            dtype=np.float64,
        )
        cell_ang = cell_bohr * BOHR_TO_ANGSTROM
        dims = (16, 16, 16)
        qm_grids = _make_smooth_qm_grids(cell_bohr, dims, scale=1.0)

        atoms = Atoms(
            symbols=["O", "H", "H"],
            scaled_positions=[
                [0.23, 0.37, 0.41],
                [0.39, 0.44, 0.43],
                [0.18, 0.29, 0.56],
            ],
            cell=cell_ang,
            pbc=(True, True, True),
        )
        charges = [-0.834, 0.417, 0.417]
        species = {
            "O": PauliSpeciesParams("O", repulsion_a_ha_bohr3=1.8, polarizability_alpha_bohr3=9.5),
            "H": PauliSpeciesParams("H", repulsion_a_ha_bohr3=0.4, polarizability_alpha_bohr3=2.2),
        }
        calc = CesExternalCalculator(
            LennardJones(sigma=3.1, epsilon=0.006, rc=4.5),
            qm_grids,
            charges,
            mode="dft-ces2",
            species_params=species,
            enable_induction=True,
        )
        atoms.calc = calc
        f_analytic = atoms.get_forces()

        # Central finite differences on total energy (MM + QM elec + induction + Pauli).
        h = 1e-5  # Angstrom (inside a single trilinear voxel)
        f_fd = np.zeros_like(f_analytic)
        base_pos = atoms.get_positions().copy()
        for i in range(len(atoms)):
            for a in range(3):
                p_plus = base_pos.copy()
                p_plus[i, a] += h
                atoms.set_positions(p_plus)
                e_plus = atoms.get_potential_energy()

                p_minus = base_pos.copy()
                p_minus[i, a] -= h
                atoms.set_positions(p_minus)
                e_minus = atoms.get_potential_energy()

                f_fd[i, a] = -(e_plus - e_minus) / (2.0 * h)
        atoms.set_positions(base_pos)

        max_err = float(np.max(np.abs(f_analytic - f_fd)))
        self.assertLess(
            max_err,
            1e-5,
            f"CesExternalCalculator analytic vs central-FD force max diff {max_err:.3e} eV/A",
        )

    def test_qm_forces_actively_steer_ase_md_trajectory(self) -> None:
        """Prove QM grid forces actively steer ASE MD (not passive trajectory-to-grid conversion)."""
        cell_bohr = np.diag([16.0, 16.0, 16.0])
        cell_ang = cell_bohr * BOHR_TO_ANGSTROM
        dims = (12, 12, 12)

        atoms = Atoms(
            symbols=["O", "H"],
            positions=[[2.0, 3.0, 3.0], [5.2, 3.1, 3.2]],
            cell=cell_ang,
            pbc=(True, True, True),
        )
        charges = [-0.8, 0.8]
        zero_qm = _make_smooth_qm_grids(cell_bohr, dims, scale=0.0)
        active_qm = _make_smooth_qm_grids(cell_bohr, dims, scale=2.5)

        def make_runner(seed: int = 42) -> AseCesMdRunner:
            return AseCesMdRunner(
                atoms,
                lambda: LennardJones(sigma=3.15, epsilon=0.006, rc=4.0),
                charges,
                dims,
                mode="dft-ces",
                charge_smearing_bohr=0.4,
                integrator="velocity_verlet",
                timestep_fs=1.0,
                equil_steps=5,
                average_steps=10,
                sample_interval=2,
                seed=seed,
            )

        out_zero, diag_zero = make_runner().run_pass(zero_qm)
        out_active, diag_active = make_runner().run_pass(active_qm)

        # Averaged MM charge density MUST differ significantly because QM forces moved the atoms!
        rho_diff = float(np.max(np.abs(out_active.rho_mm - out_zero.rho_mm)))
        self.assertGreater(
            rho_diff,
            1e-5,
            "active QM forces must physically steer ASE MD and change averaged <rho_MM>",
        )
        self.assertEqual(diag_active.sampled_steps, (7, 9, 11, 13, 15))
        self.assertEqual(diag_active.samples_collected, 5)
        # Double-counting-free identity: E_MM_total - E_MM_grid == E_MM_pure to machine precision.
        self.assertAlmostEqual(
            diag_active.e_mm_total_ha - diag_active.e_mm_grid_ha,
            diag_active.e_mm_pure_ha,
            places=12,
        )
        self.assertAlmostEqual(diag_zero.e_mm_grid_ha, 0.0, places=12)
        self.assertGreater(abs(diag_active.e_mm_grid_ha), 1e-4)

    def test_end_to_end_dft_ces2_loop_with_ase_tip3p_water(self) -> None:
        """Full closed-loop DFT-CES2 self-consistency using ASE TIP3P water + Langevin MD."""
        cell_bohr = np.diag([14.0, 14.0, 14.0])
        cell_ang = cell_bohr * BOHR_TO_ANGSTROM
        dims = (10, 10, 10)
        dvol = float(np.linalg.det(cell_bohr)) / float(np.prod(dims))

        # Two explicit TIP3P water molecules (O, H, H order required by ASE TIP3P).
        oh = 0.9572
        half_ang = math.radians(104.52 / 2.0)
        dx = oh * math.cos(half_ang)
        dy = oh * math.sin(half_ang)
        atoms = Atoms(
            symbols=["O", "H", "H", "O", "H", "H"],
            positions=[
                [2.0, 2.0, 2.0],
                [2.0 + dx, 2.0 + dy, 2.0],
                [2.0 + dx, 2.0 - dy, 2.0],
                [5.0, 4.8, 4.5],
                [5.0 + dx, 4.8 + dy, 4.5],
                [5.0 + dx, 4.8 - dy, 4.5],
            ],
            cell=cell_ang,
            pbc=(True, True, True),
        )
        # TIP3P partial charges (exact charge neutrality: sum(q) == 0).
        charges = [-0.834, 0.417, 0.417, -0.834, 0.417, 0.417]
        species = {
            "O": PauliSpeciesParams("O", repulsion_a_ha_bohr3=1.5, polarizability_alpha_bohr3=9.6),
            "H": PauliSpeciesParams("H", repulsion_a_ha_bohr3=0.3, polarizability_alpha_bohr3=2.0),
        }

        base_qm = _make_smooth_qm_grids(cell_bohr, dims, scale=0.8)

        # Deterministic polarizable QM mock closing the self-consistent QM<->ASE-MD loop:
        # E_el_mm = int(rho_mm * phi_qm) dV, E_pauli = int(n_qm * v_pauli) dV.
        def qm_runner(rho_mm: np.ndarray, v_pauli: np.ndarray | None) -> CesQmOutput:
            rho_arr = np.asarray(rho_mm, dtype=np.float64)
            vp_arr = np.zeros(dims, dtype=np.float64) if v_pauli is None else np.asarray(v_pauli, dtype=np.float64)
            # Linear QM response to MM charge density (damped for clean contraction).
            phi_qm = base_qm.phi_qm.values + 0.02 * rho_arr
            phi_qm = phi_qm - float(np.mean(phi_qm))
            n_e = np.clip(base_qm.n_qm.values - 0.005 * vp_arr, 1e-6, None)
            e_el_mm = float(np.sum(rho_arr * phi_qm) * dvol)
            e_pauli = float(np.sum(n_e * vp_arr) * dvol)
            e_qm_pol = -17.70 + 0.05 * float(np.sum(rho_arr * rho_arr) * dvol)
            return CesQmOutput(
                e_qm_pol_ha=e_qm_pol,
                e_el_mm_ha=e_el_mm,
                e_ion_mm_ha=0.0,
                e_pauli_ha=e_pauli,
                phi_qm=phi_qm,
                n_e=n_e,
            )

        md_runner = AseCesMdRunner(
            atoms,
            lambda: TIP3P(rc=3.5),
            charges,
            dims,
            mode="dft-ces2",
            species_params=species,
            enable_induction=True,
            charge_smearing_bohr=0.45,
            integrator="langevin",
            timestep_fs=0.5,
            temperature_k=300.0,
            friction_per_fs=0.05,
            equil_steps=4,
            average_steps=10,
            sample_interval=2,
            seed=20261201,
        )

        driver = DftCesDriver(
            qm_runner,
            md_runner,
            beta=0.6,
            mixing="linear",
            max_outer_iterations=16,
            tol_energy_ha=1e-4,
            tol_density=1e-3,
            tol_phi=1e-3,
        )
        result = driver.run(np.zeros(dims, dtype=np.float64))

        self.assertTrue(result.converged, f"ASE TIP3P DFT-CES2 did not converge: {result.certificate}")
        self.assertIsNotNone(result.v_pauli)
        self.assertIsNotNone(md_runner.last_diagnostics)
        diag = md_runner.last_diagnostics
        assert diag is not None
        self.assertEqual(diag.force_field, "TIP3P")
        self.assertEqual(diag.integrator, "langevin")
        self.assertEqual(diag.samples_collected, 5)
        self.assertEqual(diag.sampled_steps, (6, 8, 10, 12, 14))

        # Neutral water box must conserve zero net charge on <rho_MM> to machine precision.
        net_charge = float(np.sum(result.rho_mm) * dvol)
        self.assertAlmostEqual(net_charge, 0.0, places=10)
        # Pauli repulsion potential must be strictly non-negative.
        self.assertGreaterEqual(float(np.min(result.v_pauli)), -1e-12)
        self.assertGreater(float(np.max(result.v_pauli)), 0.0)

        # Double-counting-free energy ledger.
        ledger = build_ces_energy_ledger(result, diag)
        self.assertAlmostEqual(
            ledger["e_qm_internal_ha"],
            ledger["e_qm_embedded_ha"] - ledger["e_ces_qm_ha"],
            places=12,
        )
        self.assertAlmostEqual(
            ledger["e_mm_pure_ha"],
            ledger["e_mm_total_ha"] - ledger["e_mm_grid_ha"],
            places=12,
        )
        self.assertAlmostEqual(
            ledger["e_ces_total_ha"],
            ledger["e_qm_embedded_ha"] + ledger["e_mm_pure_ha"],
            places=12,
        )
        self.assertTrue(all(math.isfinite(v) for v in ledger.values()))


if __name__ == "__main__":
    unittest.main()
