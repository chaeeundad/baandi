#!/usr/bin/env python3
"""Independent PAW one-centre oracle (USPP-S3, design 11.3 item 1).

Standard library only; imports nothing from BAANDI. It evaluates, for an
analytic synthetic PAW dataset (defined below and mirrored by
`crates/dft-physics/tests/paw_one_center.rs`), the one-centre

    Delta E_H  = E_H[n1] - E_H[n~1]                 (valence, multipole form)
    Delta E_xc = E_xc[n1 + n_c] - E_xc[n~1 + n~_c]  (LDA: PZ81, PW92)

and their derivatives D_ij = d Delta E / d rho_ij (unpolarized and collinear
spin), from published formulas only:

- real spherical harmonics of docs/physics-conventions.md (Condon-Shortley
  P_l^m, extra (-1)^m in the real combination), its own Legendre recurrence;
- real Gaunt coefficients by its own Gauss-Legendre x trapezoid product rule;
- radial integrals by composite Gauss-Legendre panels in r on [0, R] using the
  ANALYTIC functions (no radial mesh is shared with the Rust code); the inner
  Poisson integral at each node is a Gauss-Legendre rule on the partial panel;
- the AE and PS XC densities are built point by point from the products
  Y_i(u) Y_j(u) (not from L-resolved components); only the compensation charge
  uses the Gaunt expansion, as its definition requires;
- Slater exchange, PZ81 correlation (Perdew & Zunger, PRB 23, 5048 (1981)),
  PW92 correlation (Perdew & Wang, PRB 45, 13244 (1992); the published
  parameters and f''(0) = 1.709921).
- D_ij is the continuum derivative int v(r) dn/drho_ij d^3r.

The angular XC rule is the published Gauss-Legendre (cos theta) x uniform phi
product with n_theta x n_phi points; the Rust comparison uses the same rule
(an angular rule cannot be exact for the non-polynomial XC integrand, so both
sides must use the same one; the Hartree term needs no angular rule).

Usage:
    python3 -I scripts/oracles/paw_one_center.py [--panels P] [--order Q]
        [--ntheta T] [--nphi F] [--format json|rust]
Prints the results (Hartree units).
"""
import argparse
import json
import math
import sys

R_SPHERE = 2.0
CHANNEL_L = [0, 0, 1, 2]
AE_ALPHA = [1.0, 0.6, 0.8, 0.7]
AE_C = [0.3, -0.5, 0.2, 0.1]
PS_P = [0.9, 0.5, 0.8, 0.6]
PS_S = [-0.1, 0.05, -0.08, 0.04]
PS_BETA = [1.2, 0.9, 1.1, 1.0]
Q_GAMMA = 2.0
AE_CORE = (8.0, 6.0)  # A exp(-k r^2), Bohr^-3
PS_CORE = (0.6, 1.0)


def q_amp(a, b, big_l):
    """Amplitude of Q_ab^L(r) = q r^(L+2) exp(-gamma r^2), a <= b."""
    return 0.05 * (1.0 + 0.3 * (a + b) - 0.2 * big_l) * (-1.0) ** (a + b)


def ae_wfc(a, r):
    l = CHANNEL_L[a]
    return r ** (l + 1) * (1.0 + AE_C[a] * r) * math.exp(-AE_ALPHA[a] * r * r)


def ps_wfc(a, r):
    l = CHANNEL_L[a]
    return r ** (l + 1) * (PS_P[a] + PS_S[a] * r * r) * math.exp(-PS_BETA[a] * r * r)


def q_func(a, b, big_l, r):
    a, b = min(a, b), max(a, b)
    return q_amp(a, b, big_l) * r ** (big_l + 2) * math.exp(-Q_GAMMA * r * r)


def core(which, r):
    amp, k = AE_CORE if which == "ae" else PS_CORE
    return amp * math.exp(-k * r * r)


def channels():
    out = []
    for a, l in enumerate(CHANNEL_L):
        for m in range(-l, l + 1):
            out.append((a, l, m))
    return out


def rho_matrix(spin):
    """Deterministic symmetric positive definite occupancy (mirrored in Rust).

    spin = 0: unpolarized total; 1: up; 2: down.
    """
    nb = len(channels())
    phase, diag, scale = [(0.0, 0.2, 0.3), (0.4, 0.15, 0.2), (1.1, 0.1, 0.15)][spin]
    b = [[math.sin(1.0 + phase + 0.7 * i + 1.3 * k) for k in range(nb)] for i in range(nb)]
    return [
        [
            (diag if i == j else 0.0) + scale * sum(b[i][k] * b[j][k] for k in range(nb)) / nb
            for j in range(nb)
        ]
        for i in range(nb)
    ]


# ---------------------------------------------------------------- quadrature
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
            if abs(dx) <= 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        nodes.append((x, 2.0 / ((1.0 - x * x) * dp * dp)))
    return nodes


def panel_rule(lo, hi, gl):
    half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
    return [(mid + half * x, half * w) for x, w in gl]


# ---------------------------------------------------------------- harmonics
def assoc_legendre(l, m, z):
    """P_l^m(z), m >= 0, with the Condon-Shortley phase."""
    s = math.sqrt(max(0.0, (1.0 - z) * (1.0 + z)))
    pmm = 1.0
    for k in range(1, m + 1):
        pmm *= -(2 * k - 1) * s
    if l == m:
        return pmm
    pm1 = (2 * m + 1) * z * pmm
    if l == m + 1:
        return pm1
    for ll in range(m + 2, l + 1):
        pmm, pm1 = pm1, ((2 * ll - 1) * z * pm1 - (ll + m - 1) * pmm) / (ll - m)
    return pm1


def real_ylm(l, m, u):
    z = max(-1.0, min(1.0, u[2]))
    phi = math.atan2(u[1], u[0])
    a = abs(m)
    norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - a) / math.factorial(l + a))
    p = assoc_legendre(l, a, z)
    if m == 0:
        return norm * p
    sign = -1.0 if a % 2 else 1.0
    trig = math.cos(a * phi) if m > 0 else math.sin(a * phi)
    return math.sqrt(2.0) * sign * norm * p * trig


def product_grid(n_theta, n_phi):
    pts = []
    for z, w in gauss_legendre(n_theta):
        s = math.sqrt((1.0 - z) * (1.0 + z))
        for k in range(n_phi):
            ph = 2.0 * math.pi * k / n_phi
            pts.append(((s * math.cos(ph), s * math.sin(ph), z), 0.5 * w / n_phi))
    return pts


def gaunt_table(lmax_proj, lmax):
    grid = product_grid(16, 32)
    lms = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    yv = [{lm: real_ylm(lm[0], lm[1], u) for lm in lms} for u, _ in grid]
    table = {}
    for l1 in range(lmax_proj + 1):
        for m1 in range(-l1, l1 + 1):
            for l2 in range(lmax_proj + 1):
                for m2 in range(-l2, l2 + 1):
                    for big_l in range(abs(l1 - l2), l1 + l2 + 1, 2):
                        for big_m in range(-big_l, big_l + 1):
                            s = sum(
                                4 * math.pi * w * y[(l1, m1)] * y[(l2, m2)] * y[(big_l, big_m)]
                                for (_, w), y in zip(grid, yv)
                            )
                            if abs(s) > 1e-14:
                                table[(l1, m1, l2, m2, big_l, big_m)] = s
    return table


# ---------------------------------------------------------------- XC
def slater_unpol(n):
    ex = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return ex, 4.0 * ex / 3.0


def pz81_unpol(n):
    """Slater + PZ81 (unpolarized): energy per particle and potential."""
    ex, vx = slater_unpol(n)
    rs = (3.0 / (4.0 * math.pi * n)) ** (1.0 / 3.0)
    if rs >= 1.0:
        g, b1, b2 = -0.1423, 1.0529, 0.3334
        den = 1.0 + b1 * math.sqrt(rs) + b2 * rs
        ec = g / den
        dec = -g * (b1 / (2.0 * math.sqrt(rs)) + b2) / den ** 2
    else:
        a, b, c, d = 0.0311, -0.048, 0.0020, -0.0116
        lr = math.log(rs)
        ec = a * lr + b + c * rs * lr + d * rs
        dec = a / rs + c * (lr + 1.0) + d
    return ex + ec, vx + ec - rs * dec / 3.0


PW92 = {  # A, alpha1, beta1..beta4 (Perdew & Wang 1992, Table I)
    "ec0": (0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294),
    "ec1": (0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517),
    "mac": (0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671),
}
FZ20 = 1.709921


def pw92_g(rs, key):
    a, a1, b1, b2, b3, b4 = PW92[key]
    sq = math.sqrt(rs)
    den = 2.0 * a * (b1 * sq + b2 * rs + b3 * rs * sq + b4 * rs * rs)
    dden = 2.0 * a * (0.5 * b1 / sq + b2 + 1.5 * b3 * sq + 2.0 * b4 * rs)
    lg = math.log1p(1.0 / den)
    g = -2.0 * a * (1.0 + a1 * rs) * lg
    dg = -2.0 * a * a1 * lg + 2.0 * a * (1.0 + a1 * rs) * dden / (den * (den + 1.0))
    return g, dg


def lda_pw(nu, nd):
    """Slater + PW92 for spin densities (nu, nd): e = n eps and (v_up, v_dn)."""
    n = nu + nd
    zeta = (nu - nd) / n
    cx = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0)
    # Exchange from the spin-scaling relation E_x[nu, nd] = (E_x[2nu] + E_x[2nd]) / 2.
    ex_e = 0.5 * (cx * (2 * nu) ** (4.0 / 3.0) + cx * (2 * nd) ** (4.0 / 3.0))
    vx_u = 4.0 / 3.0 * cx * (2 * nu) ** (1.0 / 3.0)
    vx_d = 4.0 / 3.0 * cx * (2 * nd) ** (1.0 / 3.0)
    rs = (3.0 / (4.0 * math.pi * n)) ** (1.0 / 3.0)
    g0, d0 = pw92_g(rs, "ec0")
    g1, d1 = pw92_g(rs, "ec1")
    g2, d2 = pw92_g(rs, "mac")
    fden = 2.0 ** (4.0 / 3.0) - 2.0
    fz = ((1 + zeta) ** (4.0 / 3.0) + (1 - zeta) ** (4.0 / 3.0) - 2.0) / fden
    dfz = 4.0 / 3.0 * ((1 + zeta) ** (1.0 / 3.0) - (1 - zeta) ** (1.0 / 3.0)) / fden
    z4 = zeta ** 4
    # g2 parametrizes -alpha_c.
    ec = g0 - g2 * fz * (1 - z4) / FZ20 + (g1 - g0) * fz * z4
    dec_rs = d0 - d2 * fz * (1 - z4) / FZ20 + (d1 - d0) * fz * z4
    dec_z = (
        -g2 / FZ20 * (dfz * (1 - z4) - 4 * zeta ** 3 * fz)
        + (g1 - g0) * (dfz * z4 + 4 * zeta ** 3 * fz)
    )
    base = ec - rs / 3.0 * dec_rs
    vc_u = base + dec_z * (1 - zeta)
    vc_d = base - dec_z * (1 + zeta)
    return ex_e + n * ec, vx_u + vc_u, vx_d + vc_d


THRESHOLD = 1e-10


def xc_point(functional, dens):
    """dens: [n] or [nu, nd]. Returns (energy per volume, [v_s])."""
    total = sum(dens)
    if total <= THRESHOLD:
        return 0.0, [0.0] * len(dens)
    if len(dens) == 1:
        if functional == "lda_pz":
            eps, v = pz81_unpol(total)
            return total * eps, [v]
        e, vu, _ = lda_pw(0.5 * total, 0.5 * total)
        return e, [vu]
    e, vu, vd = lda_pw(dens[0], dens[1])
    return e, [vu, vd]


# ---------------------------------------------------------------- one centre
class Oracle:
    def __init__(self, panels, order, n_theta, n_phi):
        gl = gauss_legendre(order)
        self.gl = gl
        self.edges = [R_SPHERE * k / panels for k in range(panels + 1)]
        self.nodes = []  # (r, w, panel)
        for p in range(panels):
            for r, w in panel_rule(self.edges[p], self.edges[p + 1], gl):
                self.nodes.append((r, w, p))
        self.chan = channels()
        self.nb = len(self.chan)
        lproj = max(CHANNEL_L)
        self.lmax = 2 * lproj
        self.gaunt = gaunt_table(lproj, self.lmax)
        self.angular = product_grid(n_theta, n_phi)

    # pair radial functions -------------------------------------------------
    def f_pair(self, kind, a, b, big_l, r):
        if kind == "ae":
            return ae_wfc(a, r) * ae_wfc(b, r) / (r * r)
        return (ps_wfc(a, r) * ps_wfc(b, r) + q_func(a, b, big_l, r)) / (r * r)

    def couplings(self):
        out = []
        for i, (a, la, ma) in enumerate(self.chan):
            for j, (b, lb, mb) in enumerate(self.chan):
                for big_l in range(abs(la - lb), la + lb + 1, 2):
                    for big_m in range(-big_l, big_l + 1):
                        g = self.gaunt.get((la, ma, lb, mb, big_l, big_m))
                        if g is not None:
                            out.append((i, j, a, b, big_l, big_m, g))
        return out

    def n_lm(self, kind, rho_total, cps, big_l, big_m, r):
        s = 0.0
        for i, j, a, b, ll, mm, g in cps:
            if ll == big_l and mm == big_m:
                s += rho_total[i][j] * g * self.f_pair(kind, a, b, ll, r)
        return s

    # Hartree ----------------------------------------------------------------
    def hartree(self, kind, rho_total, cps):
        """Energy and potential v_LM at the radial nodes for every (L, M)."""
        energy = 0.0
        potentials = {}
        for big_l in range(self.lmax + 1):
            for big_m in range(-big_l, big_l + 1):
                sub = [c for c in cps if c[4] == big_l and c[5] == big_m]
                if not sub:
                    continue
                fn = lambda r: self.n_lm(kind, rho_total, sub, big_l, big_m, r)
                nvals = [fn(r) for r, _, _ in self.nodes]
                # Full-panel integrals of t^(L+2) n and t^(1-L) n.
                full_in, full_out = [], []
                for p in range(len(self.edges) - 1):
                    rule = panel_rule(self.edges[p], self.edges[p + 1], self.gl)
                    full_in.append(sum(w * t ** (big_l + 2) * fn(t) for t, w in rule))
                    full_out.append(sum(w * t ** (1 - big_l) * fn(t) for t, w in rule))
                total_out = sum(full_out)
                pot = []
                for (r, _, p), nv in zip(self.nodes, nvals):
                    part = panel_rule(self.edges[p], r, self.gl)
                    a_in = sum(full_in[:p]) + sum(w * t ** (big_l + 2) * fn(t) for t, w in part)
                    a_out0 = sum(full_out[:p]) + sum(w * t ** (1 - big_l) * fn(t) for t, w in part)
                    b_out = total_out - a_out0
                    pot.append(
                        4 * math.pi / (2 * big_l + 1)
                        * (r ** (-big_l - 1) * a_in + r ** big_l * b_out)
                    )
                energy += 0.5 * sum(w * r * r * nv * v for (r, w, _), nv, v in zip(self.nodes, nvals, pot))
                potentials[(big_l, big_m)] = pot
        return energy, potentials

    def d_hartree(self, kind, potentials, cps):
        d = [[0.0] * self.nb for _ in range(self.nb)]
        for i, j, a, b, big_l, big_m, g in cps:
            pot = potentials.get((big_l, big_m))
            if pot is None:
                continue
            d[i][j] += g * sum(
                w * r * r * v * self.f_pair(kind, a, b, big_l, r)
                for (r, w, _), v in zip(self.nodes, pot)
            )
        return d

    # XC ----------------------------------------------------------------------
    def xc(self, kind, functional, rhos, cps):
        """Energy and D^s for one kind; densities built from Y_i Y_j products."""
        nspin = len(rhos)
        nb = self.nb
        lms = [(l, m) for l in range(self.lmax + 1) for m in range(-l, l + 1)]
        ang = []
        for u, w in self.angular:
            yi = [real_ylm(l, m, u) for (_, l, m) in self.chan]
            ylm = {lm: real_ylm(lm[0], lm[1], u) for lm in lms}
            ang.append((w, yi, ylm))
        # Compensation angular factors per (i, j): sum_LM G Q_abL(r)/r^2 Y_LM(u)
        # grouped as (i, j, a, b, L, G*Y_LM) at each angular point.
        comp = {}
        if kind == "ps":
            for i, j, a, b, big_l, big_m, g in cps:
                comp.setdefault((i, j), []).append((a, b, big_l, big_m, g))
        energy = 0.0
        d = [[[0.0] * nb for _ in range(nb)] for _ in range(nspin)]
        cfac = 1.0 / nspin
        for r, wr, _ in self.nodes:
            wrad = 4 * math.pi * wr * r * r
            if kind == "ae":
                fw = [ae_wfc(a, r) for (a, _, _) in self.chan]
            else:
                fw = [ps_wfc(a, r) for (a, _, _) in self.chan]
            nc = core(kind, r)
            qcache = {}
            for (i, j), lst in comp.items():
                qcache[(i, j)] = [(q_func(a, b, ll, r) / (r * r), (ll, mm), g) for a, b, ll, mm, g in lst]
            for w, yi, ylm in ang:
                # dn/drho_ij at this point
                basis = [[fw[i] * fw[j] / (r * r) * yi[i] * yi[j] for j in range(nb)] for i in range(nb)]
                if kind == "ps":
                    for (i, j), lst in qcache.items():
                        basis[i][j] += sum(qv * g * ylm[lm] for qv, lm, g in lst)
                dens = [
                    cfac * nc + sum(rho[i][j] * basis[i][j] for i in range(nb) for j in range(nb))
                    for rho in rhos
                ]
                e, v = xc_point(self.functional, dens)
                energy += wrad * w * e
                for s in range(nspin):
                    fac = wrad * w * v[s]
                    if fac != 0.0:
                        ds = d[s]
                        for i in range(nb):
                            bi = basis[i]
                            di = ds[i]
                            for j in range(nb):
                                di[j] += fac * bi[j]
        return energy, d

    def run(self, functional, rhos):
        self.functional = functional
        cps = self.couplings()
        nb = self.nb
        total = [[sum(rho[i][j] for rho in rhos) for j in range(nb)] for i in range(nb)]
        eh_ae, pot_ae = self.hartree("ae", total, cps)
        eh_ps, pot_ps = self.hartree("ps", total, cps)
        dh_ae = self.d_hartree("ae", pot_ae, cps)
        dh_ps = self.d_hartree("ps", pot_ps, cps)
        d_h = [[dh_ae[i][j] - dh_ps[i][j] for j in range(nb)] for i in range(nb)]
        ex_ae, dx_ae = self.xc("ae", functional, rhos, cps)
        ex_ps, dx_ps = self.xc("ps", functional, rhos, cps)
        d_xc = [
            [[dx_ae[s][i][j] - dx_ps[s][i][j] for j in range(nb)] for i in range(nb)]
            for s in range(len(rhos))
        ]
        return {
            "functional": functional,
            "nspin": len(rhos),
            "hartree_ae_ha": eh_ae,
            "hartree_ps_ha": eh_ps,
            "xc_ae_ha": ex_ae,
            "xc_ps_ha": ex_ps,
            "energy_hartree_ha": eh_ae - eh_ps,
            "energy_xc_ha": ex_ae - ex_ps,
            "total_ha": eh_ae - eh_ps + ex_ae - ex_ps,
            "d_hartree": [x for row in d_h for x in row],
            "d_xc_per_spin": [[x for row in m for x in row] for m in d_xc],
        }


CASES = [
    ("lda_pz_unpolarized", "lda_pz", [0]),
    ("lda_pw_unpolarized", "lda_pw", [0]),
    ("lda_pw_collinear", "lda_pw", [1, 2]),
]


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panels", type=int, default=16)
    ap.add_argument("--order", type=int, default=12)
    ap.add_argument("--ntheta", type=int, default=10)
    ap.add_argument("--nphi", type=int, default=20)
    ap.add_argument("--format", choices=["json", "rust"], default="json")
    ap.add_argument("--case", choices=[c[0] for c in CASES] + ["all"], default="all")
    args = ap.parse_args(argv)
    oracle = Oracle(args.panels, args.order, args.ntheta, args.nphi)
    results = {}
    for name, functional, spins in CASES:
        if args.case not in ("all", name):
            continue
        results[name] = oracle.run(functional, [rho_matrix(s) for s in spins])
    meta = {
        "oracle": "scripts/oracles/paw_one_center.py",
        "radial": f"{args.panels} Gauss-Legendre panels x {args.order} nodes on [0, {R_SPHERE}]",
        "angular": f"Gauss-Legendre {args.ntheta} x uniform phi {args.nphi}",
    }
    if args.format == "json":
        print(json.dumps({"meta": meta, "results": results}, indent=1))
        return 0
    print("// Generated by: python3 -I scripts/oracles/paw_one_center.py "
          f"--panels {args.panels} --order {args.order} --ntheta {args.ntheta} "
          f"--nphi {args.nphi} --format rust")
    print("#[rustfmt::skip]")
    print("mod oracle {")
    print("    pub struct Reference {")
    print("        pub hartree_ae: f64,")
    print("        pub hartree_ps: f64,")
    print("        pub xc_ae: f64,")
    print("        pub xc_ps: f64,")
    print("        pub d_hartree: &'static [f64],")
    print("        pub d_xc: &'static [&'static [f64]],")
    print("    }")
    for name, res in results.items():
        print(f"    pub const {name.upper()}: Reference = Reference {{")
        for key, field in (("hartree_ae_ha", "hartree_ae"), ("hartree_ps_ha", "hartree_ps"),
                           ("xc_ae_ha", "xc_ae"), ("xc_ps_ha", "xc_ps")):
            print(f"        {field}: {res[key]!r},")
        print(f"        d_hartree: &{fmt_list(res['d_hartree'])},")
        print("        d_xc: &[" + ", ".join("&" + fmt_list(m) for m in res["d_xc_per_spin"]) + "],")
        print("    };")
    print("}")
    return 0


def fmt_list(values):
    return "[" + ", ".join(repr(v) for v in values) + "]"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
