#!/usr/bin/env python3
"""S4a MPI parity and NC bit identity from the H200 runs of run_par.sh.

usage: compare_par.py <runs-dir> <out.json>

NC cases (runs/<case>/{old,new}): the force block (values, every per-term
array, net force, maximum) and the total energy of the branch must equal the
base commit bit for bit, and the branch must not emit an augmentation term.
Augmented cases (runs/<case>/np{1,2,4}): max |F_P - F_1| / max |F_1| over the
total and every per-term array, gate 1e-12; the energy difference is reported.
"""
import json
import os
import sys

GATE = 1e-12


def load(d):
    with open(os.path.join(d, "out", "results.json")) as f:
        return json.load(f)


def arrays(r):
    f = r["forces"]
    out = {"total": f["values"], "net": [f["net_force"]]}
    out.update({f"per_term.{k}": v for k, v in f["per_term"].items()})
    return out


def main(runs, out):
    nc, par = [], []
    for case in sorted(os.listdir(runs)):
        d = os.path.join(runs, case)
        if os.path.isdir(os.path.join(d, "old")):
            a, b = load(os.path.join(d, "old")), load(os.path.join(d, "new"))
            fa, fb = arrays(a), arrays(b)
            same = fa == fb and a["forces"]["maximum_absolute_component"] == b["forces"]["maximum_absolute_component"]
            nc.append({"case": case, "forces_bit_identical": same,
                       "energy_bit_identical": a["energies"]["total"]["ha"] == b["energies"]["total"]["ha"],
                       "augmentation_absent": "augmentation" not in b["forces"]["per_term"],
                       "terms": sorted(fb), "max_abs_force": b["forces"]["maximum_absolute_component"]})
        elif os.path.isdir(os.path.join(d, "np1")):
            ref = load(os.path.join(d, "np1"))
            fr = arrays(ref)
            scale = ref["forces"]["maximum_absolute_component"]
            row = {"case": case, "max_abs_force": scale, "terms": sorted(fr), "ranks": {}}
            for p in (2, 4):
                r = load(os.path.join(d, f"np{p}"))
                fp = arrays(r)
                assert sorted(fp) == sorted(fr), (case, p)
                dev = max(abs(x - y) for k in fr for u, v in zip(fr[k], fp[k]) for x, y in zip(u, v))
                row["ranks"][str(p)] = {"max_abs_diff_ha_bohr": dev, "relative": dev / scale,
                                        "energy_diff_ha": r["energies"]["total"]["ha"] - ref["energies"]["total"]["ha"],
                                        "pass": dev / scale <= GATE}
            par.append(row)
    res = {"gate_relative": GATE, "nc_identity": nc, "mpi_parity": par,
           "all_pass": all(x["forces_bit_identical"] and x["energy_bit_identical"] and x["augmentation_absent"] for x in nc)
           and all(v["pass"] for x in par for v in x["ranks"].values())}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for x in nc:
        print("NC", x["case"], "forces identical", x["forces_bit_identical"], "energy identical",
              x["energy_bit_identical"], "no augmentation", x["augmentation_absent"])
    for x in par:
        for p, v in x["ranks"].items():
            print("MPI", x["case"], f"P={p}", f"rel {v['relative']:.2e}", f"dE {v['energy_diff_ha']:.2e}")
    print("all_pass", res["all_pass"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
