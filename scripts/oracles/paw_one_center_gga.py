#!/usr/bin/env python3
"""Independent PAW one-centre XC oracle (PBE and LDA-PW92, spin unpolarized).

Python standard library only; no BAANDI import. Published formulas:
- PW92 correlation: Perdew and Wang, PRB 45, 13244 (1992), Eq. 10, Table I.
- PBE: Perdew, Burke and Ernzerhof, PRL 77, 3865 (1996), Eqs. 3, 7, 8, 14.
- PAW one-centre densities: Bloechl, PRB 50, 17953 (1994).

Reads a UPF v2 PAW dataset (mesh, PP_FULL_WFC, PP_QIJL, PP_AE_NLCC, PP_NLCC)
and occupancy matrices rho_ij (BAANDI channel order: projector by projector,
m = -l..l; real harmonics with Y_l,m>0 ~ cos(m phi), m<0 ~ sin(|m| phi), no
Condon-Shortley sign, i.e. Y_1,-1 ~ +y, Y_1,0 ~ +z, Y_1,1 ~ +x), one 18 x 18
(or n x n) block per atom, whitespace text.

Densities on the radial mesh (first `--points` points) x a Gauss-Legendre x
uniform-phi product grid:
  n1(r,u)  = sum_LM n_LM(r) Y_LM(u) + n_c(r),   n_LM = sum_ij rho_ij G_ij^LM phi_i phi_j / r^2
  n~1(r,u) = sum_LM n~_LM(r) Y_LM(u) + n~_c(r), n~_LM adds G_ij^LM Q_ij^L / r^2
with Gaunt G_ij^LM = int Y_i Y_j Y_LM computed by the same product quadrature.
grad n = (dn/dr) u + (1/r) grad_Omega n; the radial derivative is a 6th-order
central difference in the uniform index coordinate (one-sided at the ends),
the tangential gradient is analytic (theta/phi derivatives of the harmonics).

Prints E_xc for AE and PS, the LDA part, the radial-gradient-only value, the
r < 0.2 Bohr part, for PBE with the PW92 A = 0.031091 and 0.0310907.
"""
import argparse
import math
import re
import sys

# ----------------------------------------------------------------- UPF reader


def _section(text, tag):
    m = re.search(r"<%s(\s[^>]*)?>(.*?)</%s>" % (re.escape(tag), re.escape(tag)), text, re.S)
    if not m:
        return None, None
    return m.group(1) or "", m.group(2)


def _numbers(body):
    return [float(x.replace("D", "E").replace("d", "e")) for x in body.split()]


def read_upf(path):
    text = open(path).read()
    _, r = _section(text, "PP_R")
    _, rab = _section(text, "PP_RAB")
    r, rab = _numbers(r), _numbers(rab)
    ls = []
    k = 1
    while True:
        attrs, body = _section(text, "PP_BETA.%d" % k)
        if body is None:
            break
        ls.append(int(re.search(r'angular_momentum="\s*(\d+)', attrs).group(1)))
        k += 1
    _, full = _section(text, "PP_FULL_WFC")
    ae = [_numbers(_section(full, "PP_AEWFC.%d" % (i + 1))[1]) for i in range(len(ls))]
    ps = [_numbers(_section(full, "PP_PSWFC.%d" % (i + 1))[1]) for i in range(len(ls))]
    q = {}
    for m in re.finditer(r"<PP_QIJL\.(\d+)\.(\d+)\.(\d+)[^>]*>(.*?)</PP_QIJL", text, re.S):
        q[(int(m.group(1)) - 1, int(m.group(2)) - 1, int(m.group(3)))] = _numbers(m.group(4))
    _, paw = _section(text, "PP_PAW")
    _, ae_core = _section(paw, "PP_AE_NLCC")
    _, ps_core = _section(text, "PP_NLCC")
    attrs, _ = _section(text, "PP_AUGMENTATION")
    iraug = int(re.search(r'cutoff_r_index="\s*(\d+)', attrs).group(1))
    return dict(r=r, rab=rab, l=ls, ae=ae, ps=ps, q=q, ae_core=_numbers(ae_core),
                ps_core=_numbers(ps_core) if ps_core else [0.0] * len(r), iraug=iraug)

# ------------------------------------------------------------ angular grid


def gauss_legendre(n):
    nodes = []
    for i in range(n):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        nodes.append((x, 2.0 / ((1 - x * x) * dp * dp)))
    return nodes


def assoc_legendre(lmax, x):
    """P_l^m(x) for 0 <= m <= l <= lmax WITHOUT the Condon-Shortley phase,
    and dP/dtheta (x = cos theta)."""
    s = math.sqrt(max(0.0, 1 - x * x))
    p = {}
    for m in range(lmax + 1):
        pmm = 1.0
        for k in range(1, m + 1):
            pmm *= (2 * k - 1) * s
        p[(m, m)] = pmm
        if m + 1 <= lmax:
            p[(m + 1, m)] = (2 * m + 1) * x * pmm
        for l in range(m + 2, lmax + 1):
            p[(l, m)] = ((2 * l - 1) * x * p[(l - 1, m)] - (l + m - 1) * p[(l - 2, m)]) / (l - m)
    dp = {}
    for (l, m), v in p.items():
        # (1 - x^2) dP/dx = (l + m) P_(l-1)^m - l x P_l^m ; dP/dtheta = -s dP/dx
        prev = p.get((l - 1, m), 0.0)
        dpdx = ((l + m) * prev - l * x * v) / (s * s)
        dp[(l, m)] = -s * dpdx
    return p, dp


def real_harmonics(lmax, x, phi):
    """Y_lm, dY/dtheta, (1/sin theta) dY/dphi for l <= lmax, m = -l..l."""
    p, dp = assoc_legendre(lmax, x)
    s = math.sqrt(1 - x * x)
    out = {}
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            a = abs(m)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - a) / math.factorial(l + a))
            if m == 0:
                trig, dtrig = 1.0, 0.0
            elif m > 0:
                trig, dtrig = math.sqrt(2) * math.cos(a * phi), -math.sqrt(2) * a * math.sin(a * phi)
            else:
                trig, dtrig = math.sqrt(2) * math.sin(a * phi), math.sqrt(2) * a * math.cos(a * phi)
            out[(l, m)] = (norm * p[(l, a)] * trig, norm * dp[(l, a)] * trig,
                           norm * p[(l, a)] * dtrig / s)
    return out

# ---------------------------------------------------------------- XC


def pw92(rs, A):
    a1, b1, b2, b3, b4 = 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
    q0 = -2 * A * (1 + a1 * rs)
    q1 = 2 * A * (b1 * math.sqrt(rs) + b2 * rs + b3 * rs ** 1.5 + b4 * rs * rs)
    return q0 * math.log(1 + 1 / q1)


def exc_density(n, sigma, A, gga):
    """n * eps_xc (Ha / Bohr^3), unpolarized."""
    if n <= 1e-10:
        return 0.0
    kf = (3 * math.pi ** 2 * n) ** (1 / 3)
    ex = -3 / (4 * math.pi) * kf  # per electron
    rs = (3 / (4 * math.pi * n)) ** (1 / 3)
    ec = pw92(rs, A)
    if not gga:
        return n * (ex + ec)
    kappa, mu = 0.804, 0.2195149727645171
    s2 = sigma / (2 * kf * n) ** 2
    fx = 1 + kappa - kappa / (1 + mu * s2 / kappa)
    beta = 0.06672455060314922
    gamma = (1 - math.log(2)) / math.pi ** 2
    ks = math.sqrt(4 * kf / math.pi)
    t2 = sigma / (2 * ks * n) ** 2
    aa = beta / gamma / (math.exp(-ec / gamma) - 1)
    at2 = aa * t2
    h = gamma * math.log(1 + beta / gamma * t2 * (1 + at2) / (1 + at2 + at2 * at2))
    return n * (ex * fx + ec + h)

# ------------------------------------------------------------- driver


def derivative(f, rab):
    """d f / d r with a 6th-order central difference in the index coordinate."""
    n = len(f)
    c = [-1 / 60, 3 / 20, -3 / 4, 0, 3 / 4, -3 / 20, 1 / 60]
    out = [0.0] * n
    for i in range(n):
        j0 = min(max(i - 3, 0), n - 7)
        # Lagrange derivative through 7 points j0..j0+6 at i (exact for degree 6).
        xs = list(range(j0, j0 + 7))
        d = 0.0
        for a in xs:
            w = 0.0
            for b in xs:
                if b == a:
                    continue
                term = 1.0 / (a - b)
                for c2 in xs:
                    if c2 not in (a, b):
                        term *= (i - c2) / (a - c2)
                w += term
            d += w * f[a]
        out[i] = d / rab[i]
    del c
    return out


def simpson_weights(n):
    w = [0.0] * n
    m = n if n % 2 == 1 else n - 1
    for i in range(m):
        w[i] = (1 if i in (0, m - 1) else (4 if i % 2 == 1 else 2)) / 3
    if m < n:  # trapezoid for a last odd panel
        w[n - 2] += 0.5
        w[n - 1] += 0.5
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upf")
    ap.add_argument("rho")
    ap.add_argument("--points", type=int, default=0, help="sphere points (default iraug)")
    ap.add_argument("--ntheta", type=int, default=16)
    ap.add_argument("--nphi", type=int, default=32)
    ap.add_argument("--rcusp", type=float, default=0.2)
    a = ap.parse_args()
    d = read_upf(a.upf)
    npt = a.points or d["iraug"]
    r, rab = d["r"][:npt], d["rab"][:npt]
    ls = d["l"]
    chans = [(b, l, m) for b, l in enumerate(ls) for m in range(-l, l + 1)]
    nb = len(chans)
    vals = _numbers(open(a.rho).read())
    natom = len(vals) // (nb * nb)
    rhos = [vals[k * nb * nb:(k + 1) * nb * nb] for k in range(natom)]
    lmax = 2 * max(ls)
    nodes = gauss_legendre(a.ntheta)
    grid = []
    for x, w in nodes:
        for k in range(a.nphi):
            phi = 2 * math.pi * k / a.nphi
            grid.append((x, phi, w * 2 * math.pi / a.nphi))
    harm = [real_harmonics(lmax, x, phi) for x, phi, _ in grid]
    lms = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    # Gaunt by quadrature.
    gaunt = {}
    for i, (_, li, mi) in enumerate(chans):
        for j, (_, lj, mj) in enumerate(chans):
            for (L, M) in lms:
                if L < abs(li - lj) or L > li + lj or (li + lj + L) % 2:
                    continue
                g = sum(w * h[(li, mi)][0] * h[(lj, mj)][0] * h[(L, M)][0]
                        for (_, _, w), h in zip(grid, harm))
                if abs(g) > 1e-13:
                    gaunt[(i, j, L, M)] = g
    sw = simpson_weights(npt)
    report = {}
    for kind in ("AE", "PS"):
        wf = d["ae"] if kind == "AE" else d["ps"]
        core = (d["ae_core"] if kind == "AE" else d["ps_core"])[:npt]
        dcore = derivative(core, rab)
        totals = {}
        for atom, rho in enumerate(rhos):
            comp = {lm: [0.0] * npt for lm in lms}
            for (i, j, L, M), g in gaunt.items():
                c = rho[i * nb + j] * g
                if c == 0.0:
                    continue
                a_, b_ = chans[i][0], chans[j][0]
                qv = None
                if kind == "PS":
                    qv = d["q"].get((min(a_, b_), max(a_, b_), L))
                for k in range(npt):
                    f = wf[a_][k] * wf[b_][k]
                    if qv is not None:
                        f += qv[k]
                    comp[(L, M)][k] += c * f / (r[k] * r[k])
            dcomp = {lm: derivative(v, rab) for lm, v in comp.items() if any(v)}
            live = list(dcomp)
            for k in range(npt):
                rr = r[k]
                wr = sw[k] * rab[k] * rr * rr
                for (x, phi, w), h in zip(grid, harm):
                    n = core[k]
                    dr = dcore[k]
                    gt = gp = 0.0
                    for lm in live:
                        y, yt, yp = h[lm]
                        c = comp[lm][k]
                        n += c * y
                        dr += dcomp[lm][k] * y
                        gt += c * yt
                        gp += c * yp
                    tang2 = (gt * gt + gp * gp) / (rr * rr)
                    for key, val in (
                        ("pbe_qe", exc_density(n, dr * dr + tang2, 0.031091, True)),
                        ("pbe_mod", exc_density(n, dr * dr + tang2, 0.0310907, True)),
                        ("pbe_radial_only", exc_density(n, dr * dr, 0.0310907, True)),
                        ("lda_pw92_mod", exc_density(n, 0.0, 0.0310907, False)),
                    ):
                        e = wr * w * val
                        totals[key] = totals.get(key, 0.0) + e
                        if rr < a.rcusp:
                            totals[key + "_cusp"] = totals.get(key + "_cusp", 0.0) + e
            print("atom %d %s done" % (atom + 1, kind), file=sys.stderr)
        report[kind] = totals
    print("oracle: points %d (r_end %.5f), angular %dx%d, atoms %d" % (npt, r[-1], a.ntheta, a.nphi, natom))
    for key in ("pbe_mod", "pbe_qe", "pbe_radial_only", "lda_pw92_mod"):
        ae, ps = report["AE"][key], report["PS"][key]
        cae, cps = report["AE"].get(key + "_cusp", 0.0), report["PS"].get(key + "_cusp", 0.0)
        print("%-16s AE %.10f PS %.10f Delta %.10f | r<%.2f: AE %.10f PS %.10f" % (key, ae, ps, ae - ps, a.rcusp, cae, cps))
    full, rad, lda = (report["AE"]["pbe_mod"] - report["PS"]["pbe_mod"],
                      report["AE"]["pbe_radial_only"] - report["PS"]["pbe_radial_only"],
                      report["AE"]["lda_pw92_mod"] - report["PS"]["lda_pw92_mod"])
    print("split of Delta xc (PBE, A=0.0310907): LDA %.10f + radial gradient %.10f + tangential gradient %.10f" % (lda, rad - lda, full - rad))


if __name__ == "__main__":
    main()
