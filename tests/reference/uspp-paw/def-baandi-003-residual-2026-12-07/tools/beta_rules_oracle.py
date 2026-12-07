#!/usr/bin/env python3
"""DEF-BAANDI-003 independent check of projector support rules (stdlib only).
For each PP_BETA.n of a UPF v2 file and each rule, the support length n_i and
beta_i(q) = 4 pi int_0^{r(n_i)} r u_i(r) j_l(q r) dr, u = r beta as stored, with
composite Simpson in the mesh index (rab weights) and a final 3/8 panel for an
even point count. Rules: per_projector (own cutoff_radius_index), common
(max index over the species' projectors; PAW: max with cutoff_r_index),
last_nonzero (max(own index, last nonzero sample)). For the first two, trailing
exact zeros beyond the own index are dropped as well (as BAANDI does).
usage: beta_rules_oracle.py UPF [q1,q2,...]"""
import math, re, sys
t = open(sys.argv[1]).read()
qs = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.0, 1.0, 3.0, 6.0, 10.0]
num = lambda s: [float(x.replace("D", "E")) for x in s.split()]
r = num(re.search(r"<PP_R\b[^>]*>(.*?)</PP_R>", t, re.S).group(1))
rab = num(re.search(r"<PP_RAB\b[^>]*>(.*?)</PP_RAB>", t, re.S).group(1))
aug = re.search(r'cutoff_r_index="\s*(\d+)"', t)
is_paw = re.search(r'is_paw="\s*(T|\.?true\.?)"', t, re.I) is not None
iraug = int(aug.group(1)) if (aug and is_paw) else 0
betas = []
for m in re.finditer(r"<PP_BETA\.(\d+)([^>]*)>(.*?)</PP_BETA\.\1>", t, re.S):
    l = int(re.search(r'angular_momentum="\s*(\d+)"', m.group(2)).group(1))
    k = int(re.search(r'cutoff_radius_index="\s*(\d+)"', m.group(2)).group(1))
    betas.append((int(m.group(1)), l, k, num(m.group(3))))
def jl(l, x):
    if x < 1e-3:
        # series: x^l/(2l+1)!! (1 - x^2/(2(2l+3)) + x^4/(8(2l+3)(2l+5)))
        df = 1.0
        for k in range(1, 2 * l + 2, 2): df *= k
        return x ** l / df * (1 - x * x / (2 * (2 * l + 3)) + x ** 4 / (8 * (2 * l + 3) * (2 * l + 5)))
    s, c = math.sin(x), math.cos(x)
    if l == 0: return s / x
    if l == 1: return s / x ** 2 - c / x
    if l == 2: return (3 / x ** 3 - 1 / x) * s - 3 * c / x ** 2
    if l == 3: return (15 / x ** 4 - 6 / x ** 2) * s - (15 / x ** 3 - 1 / x) * c
    raise ValueError(l)
def simpson(f):
    n = len(f)
    if n < 2: return 0.0
    if n == 2: return 0.5 * (f[0] + f[1])
    last = n - 4 if n % 2 == 0 else n - 1
    s = math.fsum((f[i] + 4 * f[i + 1] + f[i + 2]) / 3 for i in range(0, last, 2))
    if n % 2 == 0:
        s += 3 * (f[last] + 3 * f[last + 1] + 3 * f[last + 2] + f[last + 3]) / 8
    return s
def support(v, own, limit):
    kept = v[:limit]
    nz = max((i + 1 for i, x in enumerate(kept) if x != 0.0), default=0)
    return min(max(own, nz), len(kept))
common = max(b[2] for b in betas)
common = max(common, iraug)
rules = {"per_projector": lambda b: support(b[3], b[2], b[2] if not is_paw else max(b[2], iraug)),
         "common": lambda b: support(b[3], b[2], common),
         "last_nonzero": lambda b: max(b[2], max((i + 1 for i, x in enumerate(b[3]) if x != 0.0), default=0))}
print("paw", is_paw, "iraug", iraug, "common_endpoint", common, "q", qs)
for name, rule in rules.items():
    for b in betas:
        n = rule(b)
        vals = [4 * math.pi * simpson([r[i] * b[3][i] * jl(b[1], q * r[i]) * rab[i] for i in range(n)]) for q in qs]
        print("%-13s beta %d l %d declared %d support %d transform %s" % (name, b[0], b[1], b[2], n, " ".join("%.15e" % x for x in vals)))
