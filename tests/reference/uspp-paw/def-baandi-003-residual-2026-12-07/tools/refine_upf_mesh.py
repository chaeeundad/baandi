#!/usr/bin/env python3
"""Refine the logarithmic radial mesh of a UPF v2 file by an integer factor,
keeping every radial function the same (interpolated, not regenerated).
r_i = exp(xmin + i dx) / zmesh; new dx = dx / m; every array of mesh length is
interpolated in x = ln r by 8-point Lagrange (exact at the old points; points
below/above the old range are not created). rab = r dx is recomputed exactly.
Mesh-index attributes (cutoff_radius_index, cutoff_r_index, size, mesh,
mesh_size) are mapped i -> m (i - 1) + 1.  usage: refine_upf_mesh.py IN OUT m"""
import math, re, sys
src, dst, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = open(src).read()
mm = re.search(r"<PP_MESH([^>]*)>", t)
attrs = mm.group(1)
g = lambda k: float(re.search(r'%s="\s*([^"]+)"' % k, attrs).group(1))
dx, xmin, zmesh, n = g("dx"), g("xmin"), g("zmesh"), int(g("mesh"))
rbody = re.search(r"<PP_R[^>]*>(.*?)</PP_R>", t, re.S).group(1)
r_old = [float(v) for v in rbody.split()]
assert len(r_old) == n
x_old = [math.log(r) for r in r_old]
# check log mesh
for i in (0, n // 2, n - 1):
    assert abs(math.exp(xmin + i * dx) / zmesh - r_old[i]) < 1e-9 * r_old[i], i
N = m * (n - 1) + 1
dxn = dx / m
x_new = [x_old[0] + j * dxn for j in range(N)]
r_new = [math.exp(x) for x in x_new]
K = 8
def interp(f):
    out = []
    for j in range(N):
        if j % m == 0:
            out.append(f[j // m]); continue
        i = j // m
        lo = max(0, min(n - K, i - K // 2 + 1))
        xs = x_old[lo:lo + K]; ys = f[lo:lo + K]; x = x_new[j]; s = 0.0
        for a in range(K):
            w = 1.0
            for b in range(K):
                if b != a: w *= (x - xs[b]) / (xs[a] - xs[b])
            s += w * ys[a]
        out.append(s)
    return out
def fmt(v):
    return "\n".join(" ".join("%.17e" % x for x in v[k:k + 4]) for k in range(0, len(v), 4))
count = 0
def repl(mo):
    global count
    tag, at, body, close = mo.group(1), mo.group(2), mo.group(3), mo.group(4)
    try:
        vals = [float(v.replace("D", "E").replace("d", "e")) for v in body.split()]
    except ValueError:
        return mo.group(0)
    if len(vals) != n:
        return mo.group(0)
    if tag == "PP_R":
        new = r_new
    elif tag == "PP_RAB":
        new = [r * dxn for r in r_new]
    else:
        new = interp(vals)
    at = re.sub(r'size="\s*%d"' % n, 'size="%d"' % N, at)
    count += 1
    return "<%s%s>\n%s\n</%s>" % (tag, at, fmt(new), close)
t2 = re.sub(r"<(PP_[A-Z0-9_.]+)([^>]*)>([^<]*)</(PP_[A-Z0-9_.]+)>", repl, t)
idx = lambda k: str(m * (k - 1) + 1)
t2 = re.sub(r'(cutoff_radius_index|cutoff_r_index|iraug)="\s*(\d+)"', lambda q: '%s="%s"' % (q.group(1), idx(int(q.group(2)))), t2)
t2 = re.sub(r'mesh_size="\s*%d"' % n, 'mesh_size="%d"' % N, t2)
t2 = t2.replace(mm.group(0), mm.group(0).replace('mesh="%d"' % n, 'mesh="%d"' % N).replace(re.search(r'dx="[^"]*"', attrs).group(0), 'dx="%.15e"' % dxn))
open(dst, "w").write(t2)
print("arrays refined", count, "mesh", n, "->", N)
