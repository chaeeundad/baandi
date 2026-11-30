#!/usr/bin/env python3
"""DFT-CES(2) 3D-grid coupling and SubtractiveQMMM link-atom demonstration.

Run from the repository root after preparing `19-dft-ces-and-qmmlip`:
    PYTHONPATH=python python3 examples/19-dft-ces-and-qmmlip/run_ces_and_qmmlip.py \
        target/tmp/examples/19-dft-ces-and-qmmlip/input.toml \
        --baandi target/release/baandi \
        --work-dir results/19-dft-ces-driver
"""
import argparse
import math
from pathlib import Path

from baandi.qmmm import (
    BaandiCliCesQmRunner,
    LinkAtom,
    SubtractiveQMMM,
)


def make_demo_ces_grids(cell_bohr, dims=(72, 72, 72)):
    """Build a smooth charge-neutral MM water density and positive Pauli grid."""
    import numpy as np

    length = float(cell_bohr[0][0])
    nx = dims[0]
    grid_axis = np.arange(nx, dtype=float) * (length / nx)
    x, y, z = np.meshgrid(grid_axis, grid_axis, grid_axis, indexing="ij")

    def min_img_r2(cx, cy, cz):
        rx = ((x - cx + 0.5 * length) % length) - 0.5 * length
        ry = ((y - cy + 0.5 * length) % length) - 0.5 * length
        rz = ((z - cz + 0.5 * length) % length) - 0.5 * length
        return rx * rx + ry * ry + rz * rz

    sigma = 0.8
    norm = (2.0 * np.pi * sigma * sigma) ** (-1.5)
    rho_mm = (
        -0.834 * norm * np.exp(-0.5 * min_img_r2(9.0, 6.0, 6.0) / (sigma * sigma))
        + 0.417 * norm * np.exp(-0.5 * min_img_r2(9.9, 7.1, 6.0) / (sigma * sigma))
        + 0.417 * norm * np.exp(-0.5 * min_img_r2(9.9, 4.9, 6.0) / (sigma * sigma))
    )
    rho_mm -= float(np.mean(rho_mm))
    v_pauli = 0.15 * np.exp(-0.5 * min_img_r2(9.0, 6.0, 6.0) / (1.2 * 1.2))
    return rho_mm, v_pauli


class HarmonicPairBackend:
    """Minimal standalone callable backend illustrating the SubtractiveQMMM protocol."""

    def __init__(self, k: float):
        self.k = float(k)

    def __call__(self, positions, symbols, *, cell=None, pbc=False, mm_charges=None):
        p0, p1 = positions[0], positions[1]
        diff = [p1[c] - p0[c] for c in range(3)]
        e = 0.5 * self.k * sum(d * d for d in diff)
        f = [[self.k * d for d in diff], [-self.k * d for d in diff]]
        return {"energy": e, "forces": f}


def demo_subtractive_qmmlip():
    """Verify affine link-atom force projection and momentum conservation."""
    calc = SubtractiveQMMM(
        high_calc=HarmonicPairBackend(k=1.5),
        low_calc=HarmonicPairBackend(k=1.0),
        qm_indices=[0],
        link_atoms=[LinkAtom(qm_index=0, mm_index=1, ratio=0.723, symbol="H")],
    )
    pos = [[0.0, 0.0, 0.0], [1.54, 0.0, 0.0]]
    res = calc.calculate_arrays(pos, ["C", "C"])
    net = [sum(row[c] for row in res.forces) for c in range(3)]
    net_norm = math.sqrt(sum(v * v for v in net))
    print(f"[SubtractiveQMMM] E_total = {res.energy:.8f}, |sum F| = {net_norm:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Prepared 19-dft-ces-and-qmmlip input.toml")
    parser.add_argument("--baandi", type=Path, default=Path("target/release/baandi"))
    parser.add_argument("--work-dir", type=Path, default=Path("results/19-dft-ces-driver"))
    parser.add_argument("--demo-qmmlip-only", action="store_true", help="Run only the SubtractiveQMMM demo")
    args = parser.parse_args()

    demo_subtractive_qmmlip()
    if args.demo_qmmlip_only:
        return
    if args.input is None:
        parser.error("provide the prepared input.toml or pass --demo-qmmlip-only")

    import numpy as np

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cell = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]
    rho_mm, v_pauli = make_demo_ces_grids(cell)
    runner = BaandiCliCesQmRunner(
        baandi_bin=args.baandi,
        base_toml=args.input,
        cell_bohr=cell,
        work_dir=args.work_dir,
    )
    e_total, e_el_mm, e_ion_mm, e_pauli, phi_qm, _rho_qm = runner(rho_mm, v_pauli)
    print(
        f"[DFT-CES(2)] E_total = {e_total:.10f} Ha, "
        f"el_mm = {e_el_mm:.6f}, ion_mm = {e_ion_mm:.6f}, pauli = {e_pauli:.6f} Ha, "
        f"phi_QM mean = {float(np.mean(phi_qm)):.3e}"
    )


if __name__ == "__main__":
    main()
