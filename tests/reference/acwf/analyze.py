#!/usr/bin/env python3
"""Fit the BAANDI EOS runs and compare them with the ACWF all-electron reference.

  python3 -I tests/reference/acwf/analyze.py --run RUN --reference-dir DATA/reference [--out RUN/analysis]

Reads RUN/inputs-manifest.json (make_inputs.py) and every
RUN/<set>/<System>/v<i>_s<scale>/out/{rc,results.json} (run_eos.sh). For each
system with all 7 converged points (5 or 6 with --allow-partial, flagged) it
fits the third-order Birch-Murnaghan EOS to the free energy F = E - TS per
cell (eV, Angstrom^3) and computes, against the WIEN2k/FLEUR average of the
paper (results-<set>-verification-PBE-v1-AE-average.json):

  epsilon (Eq. 5), nu (Eq. 7, weights 1, 1/20, 1/400, prefactor 100) and
  Delta (Eq. 3, meV/atom), integrated over [0.94, 1.06] x the central volume
  (the XSF cell volume; --range-center mean-v0 uses the mean of the two V0),

and the same metrics against every other ACWF-format result file found in the
reference directory (by default the published QE 7.0 run with the same
PseudoDojo 0.4 standard UPF set), plus that file against the AE reference.

Writes to --out:
  acwf-summary.json   every number, input hash and choice; aggregate counts per class
  acwf-metrics.csv    one row per system and comparison
  results-<set>-verification-PBE-v1-baandi.json   ACWF result layout (BM_fit_data,
                      eos_data, num_atoms_in_sim_cell), readable by the ACWF tools
  acwf-summary.svg    epsilon and nu per element and configuration (plain SVG)
"""
import argparse
import csv
import hashlib
import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acwf_common as ac  # noqa: E402

SCRIPT = "baandi-acwf-analyze-1"


def sha256_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def read_point(run, point):
    """Free energy (eV/cell) of one volume point, or (None, reason)."""
    out = run / pathlib.Path(point["input"]).parent / "out"
    rc_file = out / "rc"
    if not rc_file.is_file():
        return None, "not run"
    rc = rc_file.read_text().strip()
    res = out / "results.json"
    if rc != "0" or not res.is_file():
        return None, f"rc={rc}"
    data = json.loads(res.read_text())
    conv = data.get("convergence", {}).get("converged")
    if conv is False:
        return None, "not converged"
    thermo = data.get("thermodynamics") or {}
    f_ha = thermo.get("free_energy_ha")
    if f_ha is None:
        return None, "results.json has no thermodynamics.free_energy_ha"
    info = {"free_energy_ha": f_ha, "results_sha256": sha256_file(res)}
    rows = (data.get("structure") or {}).get("lattice_rows_bohr")
    if rows:
        v = ac.cell_volume(rows) * ac.BOHR_ANGSTROM ** 3
        info["volume_from_results_angstrom3"] = v
        info["volume_rel_diff"] = abs(v - point["volume_angstrom3"]) / point["volume_angstrom3"]
    for key in ("tool",):
        if key in data:
            info["tool"] = data[key]
    return info, None


def compare(fit_a, fit_b, vmin, vmax, natoms):
    eps = ac.epsilon_metric(fit_a, fit_b, vmin, vmax)
    nu = ac.nu_metric(fit_a, fit_b)
    delta = 1000.0 * ac.delta_metric(fit_a, fit_b, vmin, vmax, natoms)
    ce, cn = ac.classify(eps, nu)
    return {"epsilon": eps, "nu": nu, "delta_mev_per_atom": delta, "class_epsilon": ce, "class_nu": cn,
            "rel_dV0": (fit_a["V0"] - fit_b["V0"]) / fit_b["V0"],
            "rel_dB0": (fit_a["B0"] - fit_b["B0"]) / fit_b["B0"],
            "rel_dB1": (fit_a["B1"] - fit_b["B1"]) / fit_b["B1"]}


def load_reference_files(ref_dir):
    """{set: {'ae': (path, data), 'others': [(label, path, data)]}} from an ACWF code-data directory."""
    out = {}
    for set_name in ("unaries", "oxides"):
        entry = {"ae": None, "others": []}
        for p in sorted(ref_dir.glob(f"results-{set_name}-verification-PBE-v1-*.json")):
            label = p.stem[len(f"results-{set_name}-verification-PBE-v1-"):]
            if label == "baandi":
                continue
            data = json.loads(p.read_text())
            if label == "AE-average":
                entry["ae"] = (p, data)
            else:
                entry["others"].append((label, p, data))
        out[set_name] = entry
    return out


def aggregate(rows):
    if not rows:
        return {"count": 0}
    eps = [r["epsilon"] for r in rows]
    nu = [r["nu"] for r in rows]
    dl = [r["delta_mev_per_atom"] for r in rows]
    agg = {"count": len(rows),
           "epsilon": {"median": statistics.median(eps), "max": max(eps)},
           "nu": {"median": statistics.median(nu), "max": max(nu)},
           "delta_mev_per_atom": {"median": statistics.median(dl), "max": max(dl)},
           "classes_epsilon": {}, "classes_nu": {},
           "worst_nu": sorted(((r["system"], r["nu"]) for r in rows), key=lambda t: -t[1])[:5]}
    for r in rows:
        agg["classes_epsilon"][r["class_epsilon"]] = agg["classes_epsilon"].get(r["class_epsilon"], 0) + 1
        agg["classes_nu"][r["class_nu"]] = agg["classes_nu"].get(r["class_nu"], 0) + 1
    return agg


# ------------------------------------------------------------------ SVG
CLASS_FILL = {"excellent": "#84b9f3", "good": "#338ced", "intermediate": "#1b64be", "different": "#0e3d7e"}
CLASS_TEXT = {"excellent": "#1a1a1a", "good": "#ffffff", "intermediate": "#ffffff", "different": "#ffffff"}
NA_FILL = "#e8e8e8"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_summary(panels, title, subtitle):
    """panels: list of (heading, set_name, configs, elements, {(el, cfg): (value, class)})."""
    cell_w, cell_h, left, top_pad = 40, 22, 70, 18
    width = max(left + 20 + max(len(p[3]) for p in panels) * cell_w, 560)
    lines = subtitle if isinstance(subtitle, (list, tuple)) else [subtitle]
    parts, y = [], 44 + 14 * len(lines)
    for heading, _set, configs, elements, values in panels:
        parts.append(f'<text x="16" y="{y + 14}" font-size="14" font-weight="600" fill="#1a1a1a">{esc(heading)}</text>')
        y += 22
        for j, el in enumerate(elements):
            parts.append(f'<text x="{left + j * cell_w + cell_w / 2}" y="{y + 12}" font-size="11" text-anchor="middle" fill="#4a4a4a">{esc(el)}</text>')
        y += top_pad
        for i, cfg in enumerate(configs):
            yy = y + i * cell_h
            parts.append(f'<text x="{left - 6}" y="{yy + 15}" font-size="11" text-anchor="end" fill="#4a4a4a">{esc(cfg)}</text>')
            for j, el in enumerate(elements):
                x = left + j * cell_w
                val = values.get((el, cfg))
                if val is None:
                    parts.append(f'<rect x="{x + 1}" y="{yy + 1}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{NA_FILL}"><title>{esc(el)} {esc(cfg)}: not available</title></rect>')
                    continue
                v, cls = val
                parts.append(f'<rect x="{x + 1}" y="{yy + 1}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{CLASS_FILL[cls]}"><title>{esc(el)} {esc(cfg)}: {v:.3g} ({cls})</title></rect>')
                txt = f"{v:.2f}" if v < 10 else f"{v:.0f}"
                parts.append(f'<text x="{x + cell_w / 2}" y="{yy + 15}" font-size="10" text-anchor="middle" fill="{CLASS_TEXT[cls]}">{txt}</text>')
        y += len(configs) * cell_h + 18
    # legend
    lx = 16
    for cls in ("excellent", "good", "intermediate", "different"):
        parts.append(f'<rect x="{lx}" y="{y}" width="14" height="14" rx="3" fill="{CLASS_FILL[cls]}"/>')
        parts.append(f'<text x="{lx + 20}" y="{y + 11}" font-size="11" fill="#1a1a1a">{cls}</text>')
        lx += 110
    parts.append(f'<rect x="{lx}" y="{y}" width="14" height="14" rx="3" fill="{NA_FILL}"/>')
    parts.append(f'<text x="{lx + 20}" y="{y + 11}" font-size="11" fill="#1a1a1a">not run / no fit</text>')
    y += 22
    parts.append(f'<text x="16" y="{y + 10}" font-size="10" fill="#4a4a4a">classes (paper S7): epsilon &lt;= 0.06 / 0.20 / 1.0, nu &lt;= 0.10 / 0.33 / 1.65</text>')
    height = y + 24
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'font-family="Helvetica, Arial, sans-serif" role="img" aria-label="{esc(title)}">'
            f'<rect width="100%" height="100%" fill="#ffffff"/>'
            f'<text x="16" y="24" font-size="16" font-weight="700" fill="#1a1a1a">{esc(title)}</text>'
            + "".join(f'<text x="16" y="{42 + 14 * i}" font-size="11" fill="#4a4a4a">{esc(t)}</text>' for i, t in enumerate(lines)))
    return head + "".join(parts) + "</svg>\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--reference-dir", type=pathlib.Path, required=True,
                    help="directory with results-<set>-verification-PBE-v1-AE-average.json (fetch_data.py: DATA/reference)")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--allow-partial", action="store_true", help="fit systems with 5 or 6 of 7 points (flagged)")
    ap.add_argument("--range-center", choices=("central", "mean-v0"), default="central")
    ap.add_argument("--label", default="BAANDI")
    args = ap.parse_args(argv)
    out_dir = args.out or args.run / "analysis"
    manifest_path = args.run / "inputs-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    refs = load_reference_files(args.reference_dir)

    summary = {"schema": SCRIPT, "label": args.label,
               "inputs_manifest_sha256": sha256_file(manifest_path),
               "protocol": manifest["protocol"],
               "metric_definitions": {
                   "epsilon": "Bosoni et al. 2024 Eq. 5, integrals over [Vmin, Vmax], curves aligned at their minima",
                   "nu": "Eq. 7, 100 * sqrt(sum_Y (w_Y * (Y_a - Y_b) / ((Y_a + Y_b)/2))^2), w = 1, 1/20, 1/400",
                   "delta": "Eq. 3, meV/atom, curves aligned at their minima",
                   "range": f"[0.94, 1.06] x {'XSF central volume' if args.range_center == 'central' else 'mean of the two V0'}",
                   "fit": "third-order Birch-Murnaghan, least-squares cubic in V^(-2/3) on F = E - TS per cell"},
               "references": {}, "systems": [], "aggregate": {}, "binaries": []}
    for set_name, entry in refs.items():
        if entry["ae"]:
            summary["references"][f"{set_name}/AE-average"] = {"path": entry["ae"][0].name, "sha256": sha256_file(entry["ae"][0])}
        for label, p, _ in entry["others"]:
            summary["references"][f"{set_name}/{label}"] = {"path": p.name, "sha256": sha256_file(p)}

    csv_rows, acwf_out, binaries = [], {}, set()
    per_comparison = {}
    for sysent in manifest["systems"]:
        set_name, system = sysent["set"], sysent["system"]
        key, natoms = sysent["acwf_key"], sysent["natoms"]
        rec = {"set": set_name, "system": system, "acwf_key": key, "natoms": natoms,
               "ecutwfc_ry": sysent["ecutwfc_ry"], "kgrid": sysent["kgrid"],
               "central_volume_angstrom3": sysent["central_volume_angstrom3"], "points": [], "fit": None, "comparisons": {}}
        vols, ens = [], []
        for pt in sysent["points"]:
            info, why = read_point(args.run, pt)
            row = {"index": pt["index"], "scale": pt["scale"], "volume_angstrom3": pt["volume_angstrom3"]}
            if info is None:
                row["missing"] = why
            else:
                row.update(info)
                row["free_energy_ev"] = info["free_energy_ha"] * ac.HARTREE_EV
                vols.append(pt["volume_angstrom3"])
                ens.append(row["free_energy_ev"])
                tool = info.get("tool") or {}
                if tool:
                    binaries.add(f"{tool.get('version')} {tool.get('git_commit')}")
            rec["points"].append(row)
        need = 5 if args.allow_partial else 7
        if len(vols) >= need:
            try:
                fit = ac.fit_birch_murnaghan(vols, ens)
                fit["points_used"] = len(vols)
                fit["partial"] = len(vols) < 7
                rec["fit"] = fit
            except ValueError as exc:
                rec["fit_error"] = str(exc)
        else:
            rec["fit_error"] = f"{len(vols)} of 7 points available"
        set_out = acwf_out.setdefault(set_name, {"BM_fit_data": {}, "eos_data": {}, "num_atoms_in_sim_cell": {},
                                                 "script_version": SCRIPT, "set_name": f"{set_name}-verification-PBE-v1"})
        set_out["num_atoms_in_sim_cell"][key] = natoms
        set_out["eos_data"][key] = [[v, e] for v, e in zip(vols, ens)]
        if rec["fit"]:
            f = rec["fit"]
            set_out["BM_fit_data"][key] = {"E0": f["E0"], "min_volume": f["V0"], "bulk_modulus_ev_ang3": f["B0"],
                                           "bulk_deriv": f["B1"], "residuals": f["residuals"]}
            rec["fit"]["B0_GPa"] = f["B0"] * ac.EV_PER_A3_IN_GPA
        ref = refs.get(set_name, {})
        comparisons = []
        ae = ref.get("ae")
        others = ref.get("others", [])
        ae_fit = ac.acwf_fit_from_json(ae[1]["BM_fit_data"][key]) if ae and ae[1]["BM_fit_data"].get(key) else None
        if ae and ae[1].get("num_atoms_in_sim_cell", {}).get(key, natoms) != natoms:
            rec["warning"] = "atom count differs from the AE reference"
        if rec["fit"] and ae_fit:
            comparisons.append((f"{args.label} vs AE-average", rec["fit"], ae_fit))
        for label, _, data in others:
            o = data.get("BM_fit_data", {}).get(key)
            if not o:
                continue
            ofit = ac.acwf_fit_from_json(o)
            if rec["fit"]:
                comparisons.append((f"{args.label} vs {label}", rec["fit"], ofit))
            if ae_fit:
                comparisons.append((f"{label} vs AE-average", ofit, ae_fit))
        for name, fa, fb in comparisons:
            if args.range_center == "central":
                vmin, vmax = ac.integration_range(sysent["central_volume_angstrom3"])
            else:
                vmin, vmax = ac.integration_range(0.5 * (fa["V0"] + fb["V0"]))
            m = compare(fa, fb, vmin, vmax, natoms)
            rec["comparisons"][name] = m
            row = {"set": set_name, "system": system, "comparison": name, **m}
            per_comparison.setdefault(name, []).append(row)
            csv_rows.append({"set": set_name, "system": system, "comparison": name,
                             "V0_a": fa["V0"], "B0_a_GPa": fa["B0"] * ac.EV_PER_A3_IN_GPA, "B1_a": fa["B1"],
                             "V0_b": fb["V0"], "B0_b_GPa": fb["B0"] * ac.EV_PER_A3_IN_GPA, "B1_b": fb["B1"],
                             **{k: m[k] for k in ("epsilon", "nu", "delta_mev_per_atom", "class_epsilon", "class_nu")}})
        summary["systems"].append(rec)
    summary["aggregate"] = {name: aggregate(rows) for name, rows in sorted(per_comparison.items())}
    summary["binaries"] = sorted(binaries)
    summary["counts"] = {"systems": len(manifest["systems"]),
                         "fitted": sum(1 for s in summary["systems"] if s["fit"]),
                         "skipped_no_pseudo": len(manifest.get("skipped", []))}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "acwf-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (out_dir / "acwf-metrics.csv").open("w", newline="") as fh:
        fields = ["set", "system", "comparison", "V0_a", "B0_a_GPa", "B1_a", "V0_b", "B0_b_GPa", "B1_b",
                  "epsilon", "nu", "delta_mev_per_atom", "class_epsilon", "class_nu"]
        fh.write("# ACWF EOS comparison; V0 in Angstrom^3 per cell, B0 in GPa, delta in meV/atom; a = first named, b = second\n")
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)
    for set_name, data in acwf_out.items():
        (out_dir / f"results-{set_name}-verification-PBE-v1-baandi.json").write_text(json.dumps(data, indent=1) + "\n")
    # figure: ours against AE, epsilon and nu panels per set
    main_cmp = f"{args.label} vs AE-average"
    panels = []
    for set_name, configs in (("unaries", ac.UNARY_CONFIGURATIONS), ("oxides", ac.OXIDE_CONFIGURATIONS)):
        recs = [s for s in summary["systems"] if s["set"] == set_name]
        if not recs:
            continue
        elements = sorted({s["system"].split("-")[0] for s in recs}, key=lambda e: ac.Z_OF[e])
        cfgs = [c for c in configs if any(s["system"].split("-", 1)[1] == c for s in recs)]
        for metric, cls_key in (("epsilon", "class_epsilon"), ("nu", "class_nu")):
            vals = {}
            for s in recs:
                m = s["comparisons"].get(main_cmp)
                if m:
                    el, cfg = s["system"].split("-", 1)
                    vals[(el, cfg)] = (m[metric], m[cls_key])
            panels.append((f"{set_name}: {metric}", set_name, cfgs, elements, vals))
    if panels:
        sub = [f"{main_cmp} (WIEN2k/FLEUR average, Bosoni et al. 2024)",
               f"PBE, PseudoDojo nc-sr-04 standard, FD 0.0045 Ry; {summary['counts']['fitted']} of {summary['counts']['systems']} systems fitted"]
        (out_dir / "acwf-summary.svg").write_text(svg_summary(panels, "ACWF EOS verification", sub))
    for name, agg in summary["aggregate"].items():
        if agg["count"]:
            print(f"{name}: n={agg['count']} eps median {agg['epsilon']['median']:.3f} max {agg['epsilon']['max']:.3f}; "
                  f"nu median {agg['nu']['median']:.3f} max {agg['nu']['max']:.3f}; classes nu {agg['classes_nu']}")
    print(f"fitted {summary['counts']['fitted']} of {summary['counts']['systems']} systems; output in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
