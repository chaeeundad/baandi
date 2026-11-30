#!/usr/bin/env python3
"""Read the final SCF result from QE stdout; reject incomplete output."""
import re

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


def number(text):
    return float(text.replace("D", "E").replace("d", "e"))


def parse(text, natoms, require_derivatives=True):
    version = re.search(r"Program PWSCF\s+v\.([\w.]+)", text)
    if not version or version.group(1) != "7.6":
        raise ValueError("expected an explicit PWSCF v.7.6 header")
    if "JOB DONE." not in text or "convergence NOT achieved" in text:
        raise ValueError("incomplete or unconverged QE output")
    energies = re.findall(r"!\s+total energy\s*=\s*(" + NUMBER + r")\s+Ry", text)
    iterations = re.findall(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    pressures = re.findall(r"total\s+stress.*?P=\s*(" + NUMBER + ")", text)
    forces = re.findall(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*(" + NUMBER +
                        r")\s+(" + NUMBER + r")\s+(" + NUMBER + ")", text)
    if not energies or not iterations or (require_derivatives and (not pressures or len(forces) < natoms)):
        raise ValueError("missing converged energy, iterations, pressure or forces")
    forces = forces[-natoms:]
    if forces and [int(row[0]) for row in forces] != list(range(1, natoms + 1)):
        raise ValueError("force atom ordering/count mismatch")
    grids = re.findall(r"Dense\s+grid:.*?FFT dimensions:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", text)
    plane_waves = re.findall(r"\(\s*(\d+)\s+PWs\)", text)
    total_moments = re.findall(r"total magnetization\s*=\s*(" + NUMBER + ")", text)
    absolute_moments = re.findall(r"absolute magnetization\s*=\s*(" + NUMBER + ")", text)
    return {"qe_version": version.group(1), "converged": True,
            "energy_ry": number(energies[-1]), "pressure_kbar": number(pressures[-1]) if pressures else None,
            "forces_ry_bohr": [[number(x) for x in row[1:]] for row in forces] or None,
            "scf_iterations": int(iterations[-1]),
            "dense_fft_grid": list(map(int, grids[-1])) if grids else None,
            "plane_waves_per_k": list(map(int, plane_waves)) or None,
            "total_moment_mu_b": number(total_moments[-1]) if total_moments else None,
            "absolute_moment_mu_b": number(absolute_moments[-1]) if absolute_moments else None,
            "magnetic_branch_verified": False}
