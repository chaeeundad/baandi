"""Independent oracle (R4C-ORACLE level 1 B): Coulomb tensor of a Gaussian-type
shell, plain Python only (no BAANDI code, no numpy/mpmath on the Mac).

Orbitals phi_m(r) = N r^l exp(-r^2 / (2 s^2)) Y_lm(r^), real harmonics, one
isolated atom (the infinite-mesh, infinite-cell limit of the periodic
tensor). Slater integrals F^k = int int R(r1)^2 R(r2)^2 r<^k / r>^(k+1)
r1^2 r2^2 dr1 dr2 by Gauss-Legendre quadrature (own nodes, nested on
[0, r1]); real Gaunt coefficients G(m1, m2, k q) = int Y_m1 Y_m2 Y_kq dOmega by
an own product rule (Gauss-Legendre in cos theta x uniform phi, exact for the
polynomial degree); U_{ij,kl} = sum_k 4 pi / (2k + 1) F^k sum_q
G(i, j, kq) G(k, l, kq) (pair/density ordering of ADR 0063). Hartree units.

Checks (scripts/tests/test_crpa_oracle_scripts.py): the s shell F0 equals the
closed form sqrt(2/pi) / s to 1e-12; Gaunt orthonormality; U_{ij,kl}
symmetries.

Usage: python3 -I scripts/oracles/gto_slater.py --l 2 --s 0.65   (JSON on stdout)
"""
import argparse
import json
import math


def gauss_legendre(n):
    """Nodes and weights on (-1, 1) by Newton iteration on P_n."""
    xs, ws = [0.0] * n, [0.0] * n
    for i in range((n + 1) // 2):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            if n == 1:
                p0, p1 = 1.0, x
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        xs[i], xs[n - 1 - i] = -x, x
        ws[i], ws[n - 1 - i] = w, w
    if n % 2 == 1:
        xs[n // 2] = 0.0
    return xs, ws


def radial(l, s):
    """R(r) = N r^l exp(-r^2/(2 s^2)), int R^2 r^2 dr = 1."""
    # int r^(2l+2) e^{-r^2/s^2} dr = Gamma(l + 3/2) s^(2l+3) / 2
    norm = math.sqrt(2.0 / (math.gamma(l + 1.5) * s ** (2 * l + 3)))
    return lambda r: norm * r**l * math.exp(-r * r / (2 * s * s))


def slater(l, s, kmax, n_outer=160, n_inner=80):
    """F^k for k = 0, 2, ..., kmax (Ha)."""
    R = radial(l, s)
    top = 14.0 * s
    xo, wo = gauss_legendre(n_outer)
    xi, wi = gauss_legendre(n_inner)
    out = {}
    for k in range(0, kmax + 1, 2):
        total = 0.0
        for x, w in zip(xo, wo):
            r1 = 0.5 * top * (x + 1.0)
            inner = 0.0
            for y, v in zip(xi, wi):
                r2 = 0.5 * r1 * (y + 1.0)
                inner += 0.5 * r1 * v * R(r2) ** 2 * r2 * r2 * r2**k
            total += 0.5 * top * w * R(r1) ** 2 * r1 * r1 * inner / r1 ** (k + 1)
        out[k] = 2.0 * total
    return out


def assoc_legendre(l, m, x):
    """P_l^m(x), m >= 0, with the Condon-Shortley phase."""
    p = 1.0
    for k in range(1, m + 1):
        p *= -(2 * k - 1) * math.sqrt((1 - x) * (1 + x))
    if l == m:
        return p
    prev, p = p, (2 * m + 1) * x * p
    for k in range(m + 2, l + 1):
        prev, p = p, ((2 * k - 1) * x * p - (k + m - 1) * prev) / (k - m)
    return p


def real_y(l, m, theta, phi):
    """Real orthonormal harmonics: m < 0 sine, m > 0 cosine (sign convention
    irrelevant for the invariants compared here)."""
    a = abs(m)
    norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - a) / math.factorial(l + a))
    p = assoc_legendre(l, a, math.cos(theta))
    if m == 0:
        return norm * p
    if m > 0:
        return math.sqrt(2) * norm * p * math.cos(a * phi)
    return math.sqrt(2) * norm * p * math.sin(a * phi)


def angular_rule(n_theta, n_phi):
    x, w = gauss_legendre(n_theta)
    pts = []
    for c, wc in zip(x, w):
        th = math.acos(c)
        for j in range(n_phi):
            ph = 2 * math.pi * (j + 0.5) / n_phi
            pts.append((th, ph, wc * 2 * math.pi / n_phi))
    return pts


def tensor(l, s):
    ms = list(range(-l, l + 1))
    f = slater(l, s, 2 * l)
    rule = angular_rule(2 * l + 4, 4 * l + 8)
    ys = {(ll, m): [real_y(ll, m, t, p) for (t, p, _) in rule] for ll in range(0, 2 * l + 1) for m in range(-ll, ll + 1)}
    wts = [w for (_, _, w) in rule]

    def gaunt(a, b, k, q):
        ya, yb, yk = ys[(l, a)], ys[(l, b)], ys[(k, q)]
        return sum(w * x * y * z for w, x, y, z in zip(wts, ya, yb, yk))

    g = {}
    for a in ms:
        for b in ms:
            for k in range(0, 2 * l + 1, 2):
                for q in range(-k, k + 1):
                    g[(a, b, k, q)] = gaunt(a, b, k, q)
    n = len(ms)
    u = [[[[0.0] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for i, a in enumerate(ms):
        for j, b in enumerate(ms):
            for kk, c in enumerate(ms):
                for ll, d in enumerate(ms):
                    tot = 0.0
                    for k in range(0, 2 * l + 1, 2):
                        tot += 4 * math.pi / (2 * k + 1) * f[k] * sum(g[(a, b, k, q)] * g[(c, d, k, q)] for q in range(-k, k + 1))
                    u[i][j][kk][ll] = tot
    return f, u, rule, ys


def kanamori(u):
    n = len(u)
    diag = [u[i][i][i][i] for i in range(n)]
    out = {"U_diagonal_sorted": sorted(diag), "U": sum(diag) / n}
    allsum = sum(u[i][i][j][j] for i in range(n) for j in range(n))
    out["UU"] = allsum / (n * n)
    if n > 1:
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        out["U_prime"] = sum(u[i][i][j][j] for i, j in pairs) / len(pairs)
        out["J"] = sum(u[i][j][j][i] for i, j in pairs) / len(pairs)
        out["JJ"] = out["UU"] - sum(u[i][i][j][j] - u[i][j][j][i] for i, j in pairs) / len(pairs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l", type=int, default=2)
    ap.add_argument("--s", type=float, default=0.65)
    a = ap.parse_args()
    f, u, _, _ = tensor(a.l, a.s)
    k = kanamori(u)
    print(json.dumps({"l": a.l, "s_bohr": a.s, "slater_ha": {str(x): v for x, v in f.items()}, "kanamori_ha": k, "units": "Ha"}))


if __name__ == "__main__":
    main()
