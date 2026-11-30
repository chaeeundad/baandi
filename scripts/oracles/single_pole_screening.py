"""Independent oracle (R4C-ORACLE level 1 E): screened on-site interaction of a
single-pole model, plain Python (no BAANDI code).

Model: simple cubic lattice (a, Bohr), one normalized s Gaussian per site
(width s) as the target function w, M(p) = exp(-p^2 s^2 / 4); the only
screening channel is one dispersionless transition s -> p_x on every site
(energy D = e_s - e_p < 0, Ha) with the pair density
rho(p) = -i (s / sqrt 2) p_x exp(-p^2 s^2 / 4) (s and p_x Gaussians of the
same width). Spin-unpolarized, N_k identical transitions:
chi0_GG'(q, 0) = (4 / (Omega D)) rho(q+G) conj(rho(q+G')).
On the plane-wave sphere |q+G|^2 / 2 <= ecut (q in the [-1/2, 1/2) wrap):
X = a xi xi^H, xi = v^1/2 rho, a = 4 / (Omega D), S = v^1/2 M,
V^q = S^H S, U^q = S^H (1 - X)^-1 S = V^q + a |xi^H S|^2 / (1 - a xi^H xi)
(Sherman-Morrison, closed form), and independently by a dense complex
Gauss-Jordan solve of (1 - X) y = S. Unnormalized sums (Ha Bohr^3).

Usage: python3 -I scripts/oracles/single_pole_screening.py --a 7 --s 0.7 --delta -0.6 --mesh 3 --q 1 0 2 --ecut 12
"""
import argparse
import cmath
import json
import math


def sphere(a, q, ecut):
    b = 2 * math.pi / a
    qc = [b * x for x in q]
    nmax = int(math.sqrt(2 * ecut) / b) + 2
    out = []
    for i in range(-nmax, nmax + 1):
        for j in range(-nmax, nmax + 1):
            for k in range(-nmax, nmax + 1):
                p = [qc[0] + b * i, qc[1] + b * j, qc[2] + b * k]
                if 0.5 * sum(x * x for x in p) <= ecut:
                    out.append(p)
    return out


def model(a, s, delta, q, ecut, dense):
    omega = a**3
    ps = sphere(a, q, ecut)
    pn = [math.sqrt(sum(x * x for x in p)) for p in ps]
    if min(pn) <= 0:
        raise ValueError("q + G = 0 in the sphere: use a finite q")
    sv = [math.sqrt(4 * math.pi) / x for x in pn]
    m = [math.exp(-x * x * s * s / 4) for x in pn]
    rho = [complex(0, -(s / math.sqrt(2)) * p[0] * math.exp(-x * x * s * s / 4)) for p, x in zip(ps, pn)]
    S = [v * mm for v, mm in zip(sv, m)]
    xi = [v * r for v, r in zip(sv, rho)]
    coef = 4 / (omega * delta)
    V = sum(abs(x) ** 2 for x in S)
    xs = sum(x.conjugate() * y for x, y in zip(xi, S))
    xx = sum(abs(x) ** 2 for x in xi)
    U = V + coef * abs(xs) ** 2 / (1 - coef * xx)
    out = {"V": V, "U": U, "n_g": len(ps), "a_xi_xi": coef * xx}
    if dense:
        n = len(ps)
        A = [[(1.0 if i == j else 0.0) - coef * xi[i] * xi[j].conjugate() for j in range(n)] + [complex(S[i])] for i in range(n)]
        for c in range(n):
            piv = max(range(c, n), key=lambda r: abs(A[r][c]))
            A[c], A[piv] = A[piv], A[c]
            d = A[c][c]
            A[c] = [x / d for x in A[c]]
            for r in range(n):
                if r != c and A[r][c] != 0:
                    f = A[r][c]
                    A[r] = [x - f * y for x, y in zip(A[r], A[c])]
        y = [A[i][n] for i in range(n)]
        out["U_dense"] = sum(complex(sv_) .conjugate() * yy for sv_, yy in zip(S, y)).real
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=7.0)
    ap.add_argument("--s", type=float, default=0.7)
    ap.add_argument("--delta", type=float, default=-0.6)
    ap.add_argument("--mesh", type=int, default=3)
    ap.add_argument("--q", type=int, nargs=3, default=[1, 0, 2])
    ap.add_argument("--ecut", type=float, default=12.0)
    ap.add_argument("--dense", action="store_true")
    a = ap.parse_args()
    q = []
    for x in a.q:
        f = (x % a.mesh) / a.mesh
        q.append(f - 1.0 if f >= 0.5 else f)
    res = model(a.a, a.s, a.delta, q, a.ecut, a.dense)
    res.update({"q_fractional": q, "units": "Ha Bohr^3 (unnormalized sum over G)"})
    print(json.dumps(res))


if __name__ == "__main__":
    main()
