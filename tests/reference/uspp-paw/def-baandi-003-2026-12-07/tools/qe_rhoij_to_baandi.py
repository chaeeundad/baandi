#!/usr/bin/env python3
"""Convert a QE 7.6 save-directory paw.txt (nspin=1, one atom, projectors s,s,p,p,d,d)
to an 18x18 rho_ij text matrix in the oracle's (BAANDI) channel order.
QE layout (inferred from data, see ../s3-paw-2026-12-01/README.md): packed upper triangle,
projector by projector, QE m order l=1 (pz,px,py), l=2 (dz2,dxz,dyz,dx2-y2,dxy);
written off-diagonals are 2 rho_ij.
Oracle order: m=-l..l with m<0 ~ sin, m>0 ~ cos: l=1 (py,pz,px), l=2 (xy,yz,z2,xz,x2-y2).
Sign conventions of individual real harmonics are not mapped; at an Oh site the only
nonzero entries pair equal (l,m) on the two projectors of one l, so a per-m sign cancels.
usage: qe_rhoij_to_baandi.py paw.txt out.txt"""
import sys
v = [float(x.replace("D", "E")) for x in open(sys.argv[1]).read().split()]
ls = [0, 0, 1, 1, 2, 2]
qe_names = {0: ["s"], 1: ["pz", "px", "py"], 2: ["dz2", "dxz", "dyz", "dx2-y2", "dxy"]}
or_names = {0: ["s"], 1: ["py", "pz", "px"], 2: ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]}
qe = [(b, qe_names[l][m]) for b, l in enumerate(ls) for m in range(2 * l + 1)]
orc = [(b, or_names[l][m]) for b, l in enumerate(ls) for m in range(2 * l + 1)]
nh = len(qe); assert len(v) == nh * (nh + 1) // 2, len(v)
M = [[0.0] * nh for _ in range(nh)]; k = 0
for i in range(nh):
    for j in range(i, nh):
        M[i][j] = M[j][i] = v[k] if i == j else v[k] / 2.0; k += 1
idx = [qe.index(c) for c in orc]
off_l = max(abs(M[i][j]) for i in range(nh) for j in range(nh) if ls[qe[i][0]] != ls[qe[j][0]])
with open(sys.argv[2], "w") as f:
    for a in idx:
        f.write(" ".join("%.17e" % M[a][b] for b in idx) + "\n")
tr = sum(M[i][i] for i in range(nh))
print("channels", nh, "trace", tr, "max |cross-l entry|", off_l)
