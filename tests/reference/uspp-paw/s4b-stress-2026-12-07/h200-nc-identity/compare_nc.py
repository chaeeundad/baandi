#!/usr/bin/env python3
"""S4b NC bit identity: every numerical block of results.json (energy,
forces, stress, relaxation frames) of the branch equals the base bit for bit.
usage: compare_nc.py <runs-dir> <out.json>"""
import json, os, sys

def blocks(r):
    out = {}
    if "energies" in r:
        out["energy"] = r["energies"]["total"]["ha"]
    f = r.get("forces") or {}
    for k in ("values", "net_force", "maximum_absolute_component"):
        if k in f:
            out[f"forces.{k}"] = f[k]
    for k, v in (f.get("per_term") or {}).items():
        out[f"forces.per_term.{k}"] = v
    s = r.get("stress") or {}
    for k in ("values", "symmetric", "antisymmetric", "pressure_ha_bohr3", "antisymmetric_norm_ha_bohr3"):
        if k in s:
            out[f"stress.{k}"] = s[k]
    for k, v in (s.get("per_term") or {}).items():
        out[f"stress.per_term.{k}"] = v
    for i, fr in enumerate((r.get("relaxation") or {}).get("frames") or []):
        for k in ("energy_ha", "forces_ha_bohr", "stress_ha_bohr3", "positions", "cell_columns_bohr"):
            if k in fr:
                out[f"frame{i}.{k}"] = fr[k]
    return out

def main(runs, outp):
    rows = []
    for c in sorted(os.listdir(runs)):
        a = json.load(open(os.path.join(runs, c, "old", "out", "results.json")))
        b = json.load(open(os.path.join(runs, c, "new", "out", "results.json")))
        ba, bb = blocks(a), blocks(b)
        diff = [k for k in sorted(set(ba) | set(bb)) if ba.get(k) != bb.get(k)]
        ec = [open(os.path.join(runs, c, arm, "exit_code")).read().strip() for arm in ("old", "new")]
        rows.append({"case": c, "blocks": len(ba), "differing": diff, "bit_identical": not diff,
                     "exit_codes": ec, "augmentation_absent": "stress.per_term.augmentation" not in bb and "forces.per_term.augmentation" not in bb})
        print(c, "blocks", len(ba), "identical", not diff, diff[:5], "exit", ec)
    res = {"cases": rows, "all_pass": all(r["bit_identical"] and r["augmentation_absent"] and r["exit_codes"][0] == r["exit_codes"][1] for r in rows)}
    json.dump(res, open(outp, "w"), indent=1)
    print("all_pass", res["all_pass"])

if __name__ == "__main__":
    main(*sys.argv[1:3])
