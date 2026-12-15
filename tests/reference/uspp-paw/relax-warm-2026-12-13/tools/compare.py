"""USPP-RELAX-WARM evidence: compare relaxation records of two CLI runs.
identity: baseline vs patched default (every numeric bit of 'relaxation'
must match, wall-clock-free fields only). on/off: per-frame differences."""
import json, sys
def load(p): return json.load(open(p))
def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b: out.append(f"{path}.{k}: key only in one"); continue
            walk(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append(f"{path}: length {len(a)} vs {len(b)}"); return
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
mode, x, y = sys.argv[1], sys.argv[2], sys.argv[3]
ra, rb = load(x), load(y)
if mode == "identity":
    out = []
    walk(ra["relaxation"], rb["relaxation"], "relaxation", out)
    walk(ra.get("scf"), rb.get("scf"), "scf", out)
    print(f"IDENTITY {x.split('/')[-3]}: {'bit-identical relaxation+scf records' if not out else str(len(out)) + ' differences'}")
    for o in out[:20]: print("  ", o)
else:
    fa, fb = ra["relaxation"]["frames"], rb["relaxation"]["frames"]
    worst = 0.0
    for i, (a, b) in enumerate(zip(fa, fb)):
        de = abs(a["energy_ha"] - b["energy_ha"]); worst = max(worst, de)
        dx = max(abs(p - q) for p, q in zip(a["positions"], b["positions"]))
        print(f"ONOFF {x.split('/')[-3]} frame {i}: off {a['provenance']} SCF {a['scf_iterations']} | on {b['provenance']} SCF {b['scf_iterations']} fallback {b.get('start_fallback')} | |dE| {de:.2e} Ha max|dpos| {dx:.2e} Bohr")
    print(f"ONOFF {x.split('/')[-3]}: frames {len(fa)}/{len(fb)} status {ra['relaxation']['status']}/{rb['relaxation']['status']} worst |dE| {worst:.2e} Ha")
