"""Independent reader of the `baandi crpa` outputs (R4B-CRPA slice 1, ADR 0062).

Usage: python3 -I scripts/tests/test_crpa_outputs.py OUTPUT_DIR

Reads crpa.json, crpa_U.csv, crpa_V.csv, crpa_kanamori.csv and (grid mode)
crpa_U_iw.csv from their documented headers only (no BAANDI code) and checks:
- every (i, j, k, l) row is present once, R = 0 0 0 (slice 1);
- the eV columns equal the Ha columns times the CODATA 2018 Hartree energy;
- Kanamori U, U', J and the Hubbard averages UU, JJ, U_eff recomputed from the
  tensor CSV by the documented formulas equal crpa_kanamori.csv and the JSON
  summary (1e-12 relative);
- the w = 0 block of crpa_U_iw.csv equals crpa_U.csv;
- tensor Hermiticity U_ijkl = conj(U_jilk) and pair-swap U_ijkl = U_klij
  (1e-10 relative; the JSON records the engine's defects);
- V >= U on the Kanamori U and UU (static screening lowers the interaction).
Without an argument it runs the format self-test on a synthetic directory.
"""
import csv
import json
import pathlib
import sys
import tempfile
import unittest

HARTREE_EV = 27.211386245988  # CODATA 2018


def read_csv(path):
    lines = [l for l in path.read_text().splitlines() if not l.startswith("#")]
    return list(csv.DictReader(lines))


def tensor(path):
    rows = read_csv(path)
    out = {}
    for r in rows:
        key = tuple(int(r[c]) for c in ("i", "j", "k", "l"))
        if key in out:
            raise AssertionError(f"{path.name}: duplicate row {key}")
        if (r["R1"], r["R2"], r["R3"]) != ("0", "0", "0"):
            raise AssertionError(f"{path.name}: R != 0 in slice 1")
        re_ha, im_ha = float(r["re_ha"]), float(r["im_ha"])
        for ha, evv in ((re_ha, float(r["re_ev"])), (im_ha, float(r["im_ev"]))):
            if abs(ha * HARTREE_EV - evv) > 1e-12 * max(1.0, abs(evv)):
                raise AssertionError(f"{path.name}: eV column of {key}")
        out[key] = complex(re_ha, im_ha)
    n = round(len(out) ** 0.25)
    if n**4 != len(out):
        raise AssertionError(f"{path.name}: {len(out)} rows is not N^4")
    return n, out


def averages(n, t):
    u = sum(t[(i, i, i, i)].real for i in range(1, n + 1)) / n
    all_ = sum(t[(i, i, j, j)].real for i in range(1, n + 1) for j in range(1, n + 1))
    uu = all_ / (n * n)
    if n == 1:
        return {"U": u, "U_prime": None, "J": None, "UU": uu, "JJ": None, "U_eff": None}
    pairs = [(i, j) for i in range(1, n + 1) for j in range(1, n + 1) if i != j]
    up = sum(t[(i, i, j, j)].real for i, j in pairs) / len(pairs)
    jj = sum(t[(i, j, j, i)].real for i, j in pairs) / len(pairs)
    hj = uu - sum(t[(i, i, j, j)].real - t[(i, j, j, i)].real for i, j in pairs) / len(pairs)
    return {"U": u, "U_prime": up, "J": jj, "UU": uu, "JJ": hj, "U_eff": uu - hj}


def close(a, b, rel=1e-12):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def check_dir(out):
    out = pathlib.Path(out)
    record = json.loads((out / "crpa.json").read_text())
    assert record["kind"] == "baandi_crpa_r4b", record["kind"]
    assert record["units"]["energy"].startswith("Ha")
    n, u = tensor(out / "crpa_U.csv")
    nv, v = tensor(out / "crpa_V.csv")
    assert n == nv == record["summary"]["n_orb"]
    scale = max(abs(z) for z in v.values())
    for t in (u, v):
        for (i, j, k, l), z in t.items():
            assert abs(z - t[(j, i, l, k)].conjugate()) <= 1e-10 * scale, "Hermiticity"
            assert abs(z - t[(k, l, i, j)]) <= 1e-10 * scale, "pair swap"
    au, av = averages(n, u), averages(n, v)
    kan = read_csv(out / "crpa_kanamori.csv")
    by = {}
    for r in kan:
        by[(r["tensor"], r["frequency_index"])] = r
    names = {"U": "U_ha", "U_prime": "U_prime_ha", "J": "J_ha", "UU": "UU_ha", "JJ": "JJ_ha", "U_eff": "U_eff_ha"}
    json_names = {"U": "U_ha", "U_prime": "U_prime_ha", "J": "J_ha", "UU": "hubbard_UU_ha", "JJ": "hubbard_JJ_ha", "U_eff": "U_eff_ha"}
    for label, key, avg, js in (
        ("bare", "", av, record["summary"]["bare"]),
        ("screened", "0", au, record["summary"]["screened_static"]),
    ):
        row = by[(label, key)]
        for q, col in names.items():
            csv_value = float(row[col]) if row[col] else None
            assert close(avg[q], csv_value), (label, q, avg[q], csv_value)
            assert close(avg[q], js[json_names[q]]), (label, q, avg[q], js[json_names[q]])
            ev_col = col.replace("_ha", "_ev")
            if csv_value is not None:
                assert close(csv_value * HARTREE_EV, float(row[ev_col])), (label, ev_col)
    assert au["U"] <= av["U"] and au["UU"] <= av["UU"], "screening must lower U"
    iw = out / "crpa_U_iw.csv"
    if iw.exists():
        rows = read_csv(iw)
        freqs = sorted({int(r["frequency_index"]) for r in rows})
        assert freqs == list(range(len(record["summary"]["frequencies_ha"])))
        for r in rows:
            if r["frequency_index"] == "0":
                key = tuple(int(r[c]) for c in ("i", "j", "k", "l"))
                assert float(r["frequency_ha"]) == 0.0
                z = complex(float(r["re_ha"]), float(r["im_ha"]))
                assert z == u[key], ("w = 0 block", key)
    return n, au, av


class Format(unittest.TestCase):
    def test_synthetic_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            n = 2
            vals = {}
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    for k in range(1, n + 1):
                        for l in range(1, n + 1):
                            vals[(i, j, k, l)] = 0.0
            for i in range(1, n + 1):
                vals[(i, i, i, i)] = 0.5
                for j in range(1, n + 1):
                    if i != j:
                        vals[(i, i, j, j)] = 0.3
                        vals[(i, j, j, i)] = 0.05
                        vals[(i, j, i, j)] = 0.05

            def write(name, scale):
                lines = ["# synthetic", "i,j,k,l,R1,R2,R3,re_ha,im_ha,re_ev,im_ev"]
                for (i, j, k, l), x in sorted(vals.items()):
                    y = x * scale
                    lines.append(f"{i},{j},{k},{l},0,0,0,{y!r},0.0,{y * HARTREE_EV!r},0.0")
                (d / name).write_text("\n".join(lines) + "\n")

            write("crpa_U.csv", 0.5)
            write("crpa_V.csv", 1.0)
            t_u = {k: complex(v * 0.5) for k, v in vals.items()}
            t_v = {k: complex(v) for k, v in vals.items()}
            au, av = averages(n, t_u), averages(n, t_v)

            def js(a):
                return {"U_ha": a["U"], "U_prime_ha": a["U_prime"], "J_ha": a["J"], "hubbard_UU_ha": a["UU"], "hubbard_JJ_ha": a["JJ"], "U_eff_ha": a["U_eff"]}

            rec = {"kind": "baandi_crpa_r4b", "units": {"energy": "Ha"}, "summary": {"n_orb": n, "bare": js(av), "screened_static": js(au), "frequencies_ha": [0.0]}}
            (d / "crpa.json").write_text(json.dumps(rec))
            head = "tensor,frequency_index,frequency_ha,U_ha,U_prime_ha,J_ha,UU_ha,JJ_ha,U_eff_ha,U_ev,U_prime_ev,J_ev,UU_ev,JJ_ev,U_eff_ev"
            rows = []
            for label, key, freq, a in (("bare", "", "", av), ("screened", "0", "0.0", au)):
                vals_ = [a[q] for q in ("U", "U_prime", "J", "UU", "JJ", "U_eff")]
                rows.append(",".join([label, key, freq] + [repr(x) for x in vals_] + [repr(x * HARTREE_EV) for x in vals_]))
            (d / "crpa_kanamori.csv").write_text("# synthetic\n" + head + "\n" + "\n".join(rows) + "\n")
            check_dir(d)
            # A corrupted eV column is caught.
            text = (d / "crpa_U.csv").read_text().replace(",0.0,", ",0.0,", 1)
            lines = text.splitlines()
            parts = lines[2].split(",")
            parts[9] = repr(float(parts[9]) + 1e-6)
            lines[2] = ",".join(parts)
            (d / "crpa_U.csv").write_text("\n".join(lines) + "\n")
            with self.assertRaises(AssertionError):
                check_dir(d)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        n, au, av = check_dir(sys.argv[1])
        print(f"crpa outputs consistent: N_orb {n}, static U {au['U'] * HARTREE_EV:.6f} eV, bare U {av['U'] * HARTREE_EV:.6f} eV")
    else:
        unittest.main()
