#!/usr/bin/env python3
"""Compare beta_transform_dump outputs of two BAANDI builds on a set of UPF files.
usage: compare_dumps.py BIN_A BIN_B QLIST UPF [UPF ...]"""
import re, subprocess, sys, os
a, b, qs, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def run(binary, f):
    out = {}
    for line in subprocess.check_output([binary, f, qs]).decode().splitlines():
        m = re.search(r"beta (\d+) l (\d+) declared (\d+) support (\d+) q \[.*?\] transform (.*)", line)
        out[int(m.group(1))] = (int(m.group(3)), int(m.group(4)), [float(x) for x in m.group(5).split()])
    return out
print("| file | projectors | declared indices | support before -> after | projectors with support changed | max abs dbeta(q) | max rel dbeta(q) |")
print("|---|---|---|---|---|---|---|")
for f in files:
    x, y = run(a, f), run(b, f)
    changed = sum(1 for k in x if x[k][1] != y[k][1])
    dmax = max(abs(p - q) for k in x for p, q in zip(x[k][2], y[k][2]))
    rmax = max(abs(p - q) / max(abs(p), 1e-300) for k in x for p, q in zip(x[k][2], y[k][2]) if p != 0.0 or q != 0.0)
    decl = sorted({v[0] for v in x.values()})
    sb = sorted({v[1] for v in x.values()}); sa = sorted({v[1] for v in y.values()})
    print("| %s | %d | %s | %s -> %s | %d | %.3e | %.3e |" % (os.path.basename(f), len(x), decl, sb, sa, changed, dmax, rmax))
