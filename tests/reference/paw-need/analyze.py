#!/usr/bin/env python3
"""Fail-closed cutoff qualification and timing classification for C5 records."""
import math
import statistics
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "acwf"))
from acwf_common import fit_birch_murnaghan

RY_EV = 13.605693122994
BOHR_ANGSTROM = 0.529177210903


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def validate_sample(sample):
    if sample.get("exit_code") != 0 or sample.get("converged") is not True:
        raise ValueError("sample did not converge successfully")
    for key in ("energy_ry", "pressure_kbar"):
        if not finite(sample.get(key)):
            raise ValueError("missing/nonfinite " + key)
    force = sample.get("forces_ry_bohr")
    if not isinstance(force, list) or not force or any(
        not isinstance(row, list) or len(row) != 3 or not all(map(finite, row)) for row in force
    ):
        raise ValueError("missing/nonfinite force components")


def differences(sample, reference):
    """Within-family comparison of one identical geometry and electron state."""
    validate_sample(sample)
    validate_sample(reference)
    for key in ("case", "family", "geometry_sha256", "state", "natoms"):
        if key not in sample or sample[key] != reference.get(key):
            raise ValueError("comparison mismatch: " + key)
    n = sample["natoms"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("invalid atom count")
    if len(sample["forces_ry_bohr"]) != n or len(reference["forces_ry_bohr"]) != n:
        raise ValueError("force count differs from atom count")
    return {
        "energy_mev_atom": abs(sample["energy_ry"] - reference["energy_ry"]) * RY_EV * 1000 / n,
        "pressure_kbar": abs(sample["pressure_kbar"] - reference["pressure_kbar"]),
        "force_mev_angstrom": max(abs(x-y) for a, b in zip(
            sample["forces_ry_bohr"], reference["forces_ry_bohr"]
        ) for x, y in zip(a, b)) * RY_EV * 1000 / BOHR_ANGSTROM,
    }


def passes(sample, reference):
    delta = differences(sample, reference)
    return all(value <= 1.0 for value in delta.values())


def select_cutoff(points, reference, confirmation):
    """Each point is an equilibrium/displaced pair at one common cutoff.

    The last two cutoffs qualify the reference; neither can be selected as a
    converged production cutoff solely by comparing a reference with itself.
    """
    def cutoff(pair):
        a, b = pair["equilibrium"]["ecutwfc_ry"], pair["displaced"]["ecutwfc_ry"]
        if not finite(a) or a <= 0 or a != b:
            raise ValueError("invalid paired cutoff")
        return a

    def qualifies(sample, ref):
        # A recorded SCF failure is a failed point, not a malformed study.
        # Keep malformed successful records and comparison mismatches fatal.
        for row in (sample, ref):
            if row.get("converged") is False or (
                isinstance(row.get("exit_code"), int)
                and not isinstance(row["exit_code"], bool)
                and row["exit_code"] != 0
            ):
                return False
        return passes(sample, ref)

    if cutoff(confirmation) <= cutoff(reference):
        raise ValueError("confirmation cutoff must exceed reference")
    for geometry in ("equilibrium", "displaced"):
        if not qualifies(reference[geometry], confirmation[geometry]):
            return {"status": "reference_unconverged", "ecutwfc_ry": None}
    ordered = sorted(points, key=cutoff)
    cuts = [cutoff(point) for point in ordered]
    if not cuts or len(set(cuts)) != len(cuts) or max(cuts) >= cutoff(reference):
        raise ValueError("need unique candidate cutoffs below reference")
    eligible = []
    for point in ordered:
        eligible.append(all(qualifies(point[g], reference[g]) for g in ("equilibrium", "displaced")))
    for index, cut in enumerate(cuts):
        if all(eligible[index:]):
            return {"status": "qualified", "ecutwfc_ry": cut, "candidate_pass": eligible}
    return {"status": "cutoff_unconverged", "ecutwfc_ry": None, "candidate_pass": eligible}


def timing_median(samples, model):
    if len(samples) < 3:
        raise ValueError("at least three samples required")
    for sample in samples:
        if sample.get("model") != model or sample.get("exit_code") != 0 or sample.get("converged") is not True:
            raise ValueError("failed or mismatched timing sample")
        if sample.get("accuracy_qualified") is not True:
            raise ValueError("timing lacks independent accuracy qualification")
        if not finite(sample.get("wall_s")) or sample["wall_s"] <= 0:
            raise ValueError("invalid wall time")
    walls = [sample["wall_s"] for sample in samples]
    return {"median_s": statistics.median(walls), "min_s": min(walls),
            "max_s": max(walls), "samples": len(walls)}


def paw_bound(baandi_nc, qe_families):
    """Pre-registered predicate, only for already-qualified comparable medians."""
    if set(qe_families) != {"nc", "paw", "uspp"}:
        raise ValueError("all three families required for the complete flag")
    if not all(finite(t) and t > 0 for t in [baandi_nc, *qe_families.values()]):
        raise ValueError("invalid timing")
    return baandi_nc > 0.90 * min(qe_families.values()) and baandi_nc <= 0.90 * qe_families["nc"]


def eos_fit(samples):
    """Fit five qualified same-family, same-cutoff volume points."""
    if len(samples) != 5:
        raise ValueError("exactly five EOS points required")
    reference = samples[0]
    for sample in samples:
        validate_sample(sample)
        for key in ("case", "family", "state", "natoms", "ecutwfc_ry", "kgrid"):
            if key not in sample or sample[key] != reference.get(key):
                raise ValueError("EOS mismatch: " + key)
        if sample.get("cutoff_qualified") is not True or sample.get("displaced") is not False:
            raise ValueError("EOS requires qualified cutoff and equilibrium geometry")
        if not finite(sample.get("volume_angstrom3")) or sample["volume_angstrom3"] <= 0:
            raise ValueError("invalid EOS volume")
    volumes = [sample["volume_angstrom3"] for sample in samples]
    if len(set(volumes)) != 5:
        raise ValueError("duplicate EOS volumes")
    fit = fit_birch_murnaghan(volumes, [sample["energy_ry"] for sample in samples])
    if not fit["in_range"]:
        raise ValueError("EOS minimum outside sampled volume interval")
    return {**fit, "V0_unit": "angstrom^3/cell", "B0_unit": "Ry/angstrom^3",
            "B0_gpa": fit["B0"] * RY_EV * 160.2176634}


def eos_family_check(fits):
    if len(fits) < 2:
        raise ValueError("at least two families required")
    pairs = []
    names = sorted(fits)
    for i, first in enumerate(names):
        for second in names[i+1:]:
            a, b = fits[first]["V0"], fits[second]["V0"]
            if not finite(a) or not finite(b) or min(a, b) <= 0:
                raise ValueError("invalid equilibrium volume")
            # Symmetric pairwise relative difference; no privileged family.
            delta = abs(a-b) / ((a+b)/2)
            pairs.append({"families": [first, second], "relative_V0_difference": delta,
                          "within_one_percent": delta <= .01})
    return pairs
