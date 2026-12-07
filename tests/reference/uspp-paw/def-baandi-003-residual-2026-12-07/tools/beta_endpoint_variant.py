#!/usr/bin/env python3
"""DEF-BAANDI-003 diagnostic: copy a UPF v2 file, optionally set the
cutoff_radius_index of chosen PP_BETA.n to K, and zero their samples with
0-based mesh index in [lo, hi). Everything else unchanged.
usage: beta_endpoint_variant.py IN OUT --betas 1,2 [--index K] [--zero LO:HI]"""
import argparse, re
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--betas", required=True)
ap.add_argument("--index", type=int)
ap.add_argument("--zero")
a = ap.parse_args()
sel = {int(x) for x in a.betas.split(",")}
lo, hi = (int(x) for x in a.zero.split(":")) if a.zero else (0, 0)
t = open(a.src).read()
def fix(m):
    n, attrs, body = int(m.group(1)), m.group(2), m.group(3)
    if n not in sel:
        return m.group(0)
    if a.index is not None:
        attrs = re.sub(r'cutoff_radius_index="\s*\d+"', 'cutoff_radius_index="%d"' % a.index, attrs)
    v = body.split()
    v = [("0.000000000000000E+000" if lo <= i < hi else x) for i, x in enumerate(v)]
    return "<PP_BETA.%d%s>\n%s\n</PP_BETA.%d>" % (n, attrs, "\n".join(" ".join(v[i:i + 4]) for i in range(0, len(v), 4)), n)
t2, k = re.subn(r"<PP_BETA\.(\d+)([^>]*)>(.*?)</PP_BETA\.\1>", fix, t, flags=re.S)
open(a.dst, "w").write(t2)
print(k, "betas,", len(sel), "changed")
