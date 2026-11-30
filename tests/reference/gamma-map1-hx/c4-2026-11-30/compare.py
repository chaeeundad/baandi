#!/usr/bin/env python3
"""Compare completed C4 runs; exit 1 if the ticket's exact identity gate fails.

Usage: python3 compare.py target/c4-identity --output comparison.json
Each case has baseline/ and redo/ CLI output directories. Inputs and environment
are recorded in provenance.json; redo-only.patch defines the experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def bits(x):
    return struct.pack(">d", x).hex()


def record(folder):
    r = json.loads((folder / "results.json").read_text())
    ref = r.get("reference_scf", {})
    work = r.get("work", {})
    ordinary = work.get("h_vectors")
    verification = sum(
        a["h_columns"] for a in ref.get("verification", {}).get("attempts", [])
    ) if ref else None
    attempts = ref.get("verification", {}).get("attempts", [])
    first = ref.get("iterations", [{}])[0]
    return {
        "energy_ha": r["total_energy"]["ha"],
        "energy_bits": bits(r["total_energy"]["ha"]),
        "density_sha256": hashlib.sha256((folder / "density.bin").read_bytes()).hexdigest(),
        "scf_iterations": r["convergence"]["iterations"],
        "converged": r["convergence"]["converged"],
        "verified": r.get("verified"),
        "last_certificate_error_ha": attempts[-1]["coulomb_error_ha"] if attempts else None,
        "driver": r.get("scf", {}).get("driver"),
        "gamma_real_used": r.get("gamma_real_used"),
        "ordinary_h_columns": ordinary,
        "verification_h_columns": verification,
        "total_scf_h_columns": ordinary + verification if ordinary is not None else None,
        "first_map_h_columns": first.get("h_columns"),
        "first_map_call_h_columns": [c["h_columns"] for c in first.get("calls", [])],
        "first_iteration_redos": work.get("first_iteration_redos"),
        "davidson_steps": work.get("davidson_steps"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for case in ["si8", "si8-strict", "si32", "si64", "si8-complex"]:
        a = record(args.root / case / "baseline")
        b = record(args.root / case / "redo")
        equal = a["converged"] and b["converged"] and all(
            a[k] == b[k] for k in ["energy_bits", "density_sha256", "scf_iterations"]
        )
        da = (args.root / case / "baseline" / "density.bin").read_bytes()
        db = (args.root / case / "redo" / "density.bin").read_bytes()
        assert len(da) == len(db) and len(da) % 8 == 0
        # CLI density.bin is the documented raw little-endian f64 grid.
        density_delta = max(abs(x[0] - y[0]) for x, y in
                            zip(struct.iter_unpack("<d", da), struct.iter_unpack("<d", db)))
        rows.append({"case": case, "baseline": a, "redo": b,
                     "delta_energy_ha": b["energy_ha"] - a["energy_ha"],
                     "max_density_delta_electrons_per_bohr3": density_delta,
                     "exact_identity": equal})
        print(f"{case}: exact_identity={equal}, dE={b['energy_ha'] - a['energy_ha']:.17e} Ha, "
              f"SCF H columns={a['total_scf_h_columns']} -> {b['total_scf_h_columns']}")
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    return 0 if all(r["exact_identity"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
