"""Independent reader of the DFTU-1 outputs (format specification test).

Reads `hubbard_occupations.csv` with the csv module only (no BAANDI code),
rebuilds every occupation matrix and checks, against the documented format:
the header, Hermiticity of each block, the traces and site moments of
`results.json` (`hubbard.per_site[].trace`, `hubbard.site_moments_mu_b`),
and that the eigenvalue rows sum to the trace (1e-12).

Usage: python3 -I crates/dft-cli/tests/read_hubbard_outputs.py <output dir>
"""
import csv
import json
import pathlib
import sys

CAP = 1e-12


def main(out):
    out = pathlib.Path(out)
    lines = (out / "hubbard_occupations.csv").read_text().splitlines()
    if not lines[0].startswith("#"):
        raise SystemExit("missing comment line")
    rows = list(csv.DictReader(lines[1:]))
    expected = ["section", "atom", "species", "channel", "spin", "m", "m_prime", "re", "im"]
    if list(rows[0].keys()) != expected:
        raise SystemExit(f"header {list(rows[0].keys())}")
    blocks, eig = {}, {}
    for r in rows:
        key = (int(r["atom"]), r["spin"])
        if r["section"] == "matrix":
            blocks.setdefault(key, {})[(int(r["m"]), int(r["m_prime"]))] = complex(float(r["re"]), float(r["im"]))
        elif r["section"] == "eigenvalue":
            eig.setdefault(key, []).append(float(r["re"]))
        else:
            raise SystemExit(f"unknown section {r['section']}")
    results = json.loads((out / "results.json").read_text())
    state = results["hubbard"]
    worst = 0.0
    traces = {}
    for key, b in blocks.items():
        for (m, mp), z in b.items():
            worst = max(worst, abs(z - b[(mp, m)].conjugate()))
        tr = sum(z.real for (m, mp), z in b.items() if m == mp)
        traces[key] = tr
        worst = max(worst, abs(sum(eig[key]) - tr))
    for site in state["per_site"]:
        spin = site["spin"] if site["spin"] in ("up", "down") else "each"
        worst = max(worst, abs(traces[(site["atom"], spin)] - site["trace"]))
    atoms = sorted({a for a, _ in blocks})
    for atom, moment in zip(atoms, state["site_moments_mu_b"]):
        if (atom, "up") in traces:
            worst = max(worst, abs(traces[(atom, "up")] - traces[(atom, "down")] - moment))
    print(f"hubbard_occupations.csv: {len(blocks)} blocks, worst consistency deviation {worst:.3e}")
    if not worst <= CAP:
        raise SystemExit(f"FAIL: {worst:e} > {CAP:e}")


if __name__ == "__main__":
    main(sys.argv[1])
