#!/usr/bin/env python3
"""Collect the S4a real-dataset finite-difference force gate.

usage: collect.py <plan.json> <runs-dir> <out-dir>

For each case of the plan the analytic force of the moved atom (results.json of
tag "base") is compared with the central difference of the variational energy:
F_fd = -(E(+h) - E(-h)) / 2h on x, y and z. The variational energy is the
total energy for fixed occupations and the Mermin free energy when the force
quantity is "F" (Fermi-Dirac occupations). The x component also has the 2h
difference and the Richardson value (4 F_h - F_2h) / 3; |F_h - F_2h| is an
estimate of the h^2 truncation of F_h. Writes summary.json and fd-table.md.
"""
import json
import os
import sys

GATE = 1e-4  # Ha/Bohr, real-dataset FD gate of ticket USPP-S4 (stage S4a)


def load(runs, case, tag):
    with open(os.path.join(runs, case, tag, "out", "results.json")) as f:
        return json.load(f)


def energy(r):
    th = r.get("thermodynamics") or {}
    if th.get("variational_quantity") == "free_energy":
        return th["free_energy_ha"], "free_energy"
    return r["energies"]["total"]["ha"], "total_energy"


def main(plan_path, runs, out):
    with open(plan_path) as f:
        plan = json.load(f)
    rows, missing = [], []
    for p in plan:
        case, a, h = p["case"], p["moved_atom"], p["step_bohr"]
        try:
            base = load(runs, case, "base")
            e = {t: energy(load(runs, case, t)) for t in
                 ["x+h", "x-h", "y+h", "y-h", "z+h", "z-h", "x+2h", "x-2h"]}
        except (OSError, KeyError, ValueError) as err:
            missing.append({"case": case, "reason": repr(err)})
            continue
        f = base["forces"]
        kinds = {k for _, k in e.values()} | {energy(base)[1]}
        assert len(kinds) == 1, (case, kinds)
        fa = f["values"][a]
        fd = [-(e[f"{c}+h"][0] - e[f"{c}-h"][0]) / (2 * h) for c in "xyz"]
        fd2x = -(e["x+2h"][0] - e["x-2h"][0]) / (4 * h)
        rich = (4 * fd[0] - fd2x) / 3
        diff = [fa[i] - fd[i] for i in range(3)]
        rows.append({
            "case": case, "system": p["system"], "class": p["cls"],
            "ecutwfc_ry": p["ecutwfc_ry"], "ecutrho_ry": p["ecutrho_ry"],
            "kgrid": p["kgrid"], "fermi_dirac": p["fermi_dirac"], "collinear": p["collinear"],
            "moved_atom": a, "step_bohr": h, "energy": kinds.pop(),
            "force_quantity": f["quantity"], "verification": f.get("verification"),
            "analytic": fa, "fd": fd, "analytic_minus_fd": diff,
            "max_abs_diff": max(abs(x) for x in diff),
            "fd_2h_x": fd2x, "richardson_x": rich, "analytic_minus_richardson_x": fa[0] - rich,
            "h2_truncation_estimate_x": abs(fd[0] - fd2x),
            "augmentation_moved_atom": (f["per_term"].get("augmentation") or [None] * (a + 1))[a],
            "net_force": f["net_force"],
            "max_abs_net": max(abs(x) for x in f["net_force"]),
            "max_abs_force": f["maximum_absolute_component"],
            "gate_ha_bohr": GATE,
            "pass": max(abs(x) for x in diff) <= GATE,
        })
    summary = {"gate_ha_bohr": GATE, "cases": rows, "missing": missing,
               "all_pass": bool(rows) and not missing and all(r["pass"] for r in rows)}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    lines = ["| case | ecutwfc/ecutrho (Ry) | energy | max abs(F - F_fd) | x: F - F_rich | h^2 est. | max abs(net) | max abs(F) | pass |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['ecutwfc_ry']}/{r['ecutrho_ry']} | {r['energy']} | {r['max_abs_diff']:.2e} | "
                     f"{r['analytic_minus_richardson_x']:.2e} | {r['h2_truncation_estimate_x']:.1e} | "
                     f"{r['max_abs_net']:.2e} | {r['max_abs_force']:.3e} | {'yes' if r['pass'] else 'NO'} |")
    for m in missing:
        lines.append(f"| {m['case']} | missing | | | | | | | NO |")
    with open(os.path.join(out, "fd-table.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("all_pass", summary["all_pass"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
