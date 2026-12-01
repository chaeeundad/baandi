"""Independent oracle (USPP-S1, design 3 and 11.1 item 3): spherical Bessel
functions j_L (L <= 7), real spherical harmonics Y_LM (L <= 6) and
real-harmonic Gaunt coefficients (l1, l2 <= 3, L <= 6) in plain Python
(stdlib only, no BAANDI code).

Methods, deliberately different from the Rust implementation:
- j_L(x): the power series sum_k (-x^2/2)^k / (k! (2L+3)...(2L+2k+1)) times
  x^L/(2L+1)!!, summed in `decimal` with enough digits (precision grows with x)
  that cancellation is irrelevant; the Rust code uses a double series below
  x = L + 4 and upward recurrence above.
- Y_LM: the explicit solid-harmonic sum N_LM * S_M(x, y) * sum_k d_k z^(L-M-2k)
  r^(2k) / r^L in `decimal` (no angles, no Legendre recurrence); the Rust code
  uses atan2 + sin/cos and the associated-Legendre recurrence.
- Gaunt: complex Gaunt coefficients from Wigner 3j symbols (Racah formula in
  exact integers), transformed to BAANDI's real harmonics with the unitary
  matrix of the convention below; the Rust code uses a product quadrature.

BAANDI real-harmonic convention (docs/physics-conventions.md, ADR 0059):
Y_{l,m>0} = sqrt(2) (-1)^m Re Y_l^m, Y_{l,m<0} = sqrt(2) (-1)^|m| Im Y_l^|m|,
Y_{l,0} = Y_l^0, with the Condon-Shortley complex Y_l^m. Equivalently
Y_{l,m>0} = N sqrt(2) Re((x+iy)^m)/r^m d^m P_l(z/r), sine for m<0.

Usage: python3 -I scripts/oracles/check_bessel_gaunt.py [bessel|ylm|gaunt|all]
Output: one line per value, `bessel L x value`, `ylm l m dx dy dz value`,
`gaunt l1 m1 l2 m2 L M value`, floats in repr (round-trip) form.
"""
import decimal
import math
import sys
from decimal import Decimal as D
from fractions import Fraction

PI_DIGITS = ("3.14159265358979323846264338327950288419716939937510"
             "58209749445923078164062862089986280348253421170679")


def bessel_points():
    xs = [0.0, 1e-300, 1e-20, 1e-8, 1e-4, 1e-2, 0.1]
    xs += [0.05 * i for i in range(1, 401)]          # (0, 20]
    xs += [20.0 + 0.5 * i for i in range(1, 361)]    # (20, 200]
    for l in range(8):                                # around the Rust switch x = L + 4
        for d in (-1e-9, 0.0, 1e-9):
            xs.append(l + 4 + d)
    return sorted(set(xs))


def bessel(l, x):
    """j_l(x) by the power series in high-precision decimal arithmetic."""
    if x == 0.0:
        return 1.0 if l == 0 else 0.0
    xd = D(x)
    with decimal.localcontext() as ctx:
        ctx.prec = 40 + int(x / 2.302585 * 1.0) + 10
        x2 = -xd * xd / 2
        term = D(1)
        total = D(1)
        k = 0
        eps = D(10) ** (-(ctx.prec - 5))
        while True:
            k += 1
            term = term * x2 / (k * (2 * l + 2 * k + 1))
            total += term
            if k > 5 and abs(term) < eps * abs(total) and abs(term) < eps:
                break
        pre = xd ** l
        for j in range(1, 2 * l + 2, 2):
            pre /= j
        return float(pre * total)


def directions():
    out = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
           (-1.0, 0.0, 0.0), (0.3, -0.4, 0.5), (-2.5, 1.5, -0.25),
           # near-pole directions (sin(theta) = 1e-9, 1e-4, 1e-2)
           (1e-9, 0.0, 1.0), (0.0, -1e-4, -1.0), (0.007, 0.007071, 0.99995)]
    s = 0.123456789
    for _ in range(64):
        v = []
        for _ in range(3):
            s = (s * 3.987654321 + 0.271828) % 1.0
            v.append((s - 0.5) * 7.0)
        out.append(tuple(v))
    return out


def dpow(x, n):
    """x**n for integer n >= 0 with 0**0 = 1 (Decimal rejects 0**0)."""
    out = D(1)
    for _ in range(n):
        out *= x
    return out


def ylm(l, m, d):
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        pi = D(PI_DIGITS)
        x, y, z = (D(v) for v in d)
        r = (x * x + y * y + z * z).sqrt()
        a = abs(m)
        # (x + i y)^a, exactly in decimal.
        re, im = D(1), D(0)
        for _ in range(a):
            re, im = re * x - im * y, re * y + im * x
        s = D(1) if m == 0 else (re if m > 0 else im)
        poly = D(0)
        for k in range((l - a) // 2 + 1):
            p = l - 2 * k
            d_k = (D((-1) ** k) * math.comb(l, k) * math.comb(2 * l - 2 * k, l)
                   * math.factorial(p) / math.factorial(p - a) / D(2) ** l)
            poly += d_k * dpow(z, p - a) * dpow(r * r, k)
        norm = (D(2 * l + 1) / (4 * pi) * D(math.factorial(l - a)) / D(math.factorial(l + a))).sqrt()
        if m != 0:
            norm *= D(2).sqrt()
        return float(norm * s * poly / dpow(r, l))


def three_j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j by the Racah formula: (sign, Fraction square) exactly."""
    if m1 + m2 + m3 != 0 or j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    f = math.factorial
    tri = Fraction(f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1))
    pre = tri * f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    total = 0
    for t in range(0, j1 + j2 + j3 + 1):
        den = [t, j3 - j2 + t + m1, j3 - j1 + t - m2, j1 + j2 - j3 - t, j1 - t - m1, j2 - t + m2]
        if min(den) < 0:
            continue
        prod = 1
        for v in den:
            prod *= f(v)
        total += Fraction((-1) ** t, prod)
    if total == 0:
        return 0.0
    sign = (-1) ** (j1 - j2 - m3) * (1 if total > 0 else -1)
    value_sq = pre * total * total
    return sign * math.sqrt(float(value_sq))


def complex_gaunt(l1, m1, l2, m2, l3, m3):
    """int Y_l1^m1 Y_l2^m2 Y_l3^m3 dOmega (no conjugation, Condon-Shortley)."""
    a = three_j(l1, l2, l3, 0, 0, 0)
    if a == 0.0:
        return 0.0
    b = three_j(l1, l2, l3, m1, m2, m3)
    if b == 0.0:
        return 0.0
    return math.sqrt((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4 * math.pi)) * a * b


def u_row(m):
    """Real Y_{l,m} = sum_mu U[m, mu] Y_l^mu (complex, Condon-Shortley)."""
    a = abs(m)
    s2 = math.sqrt(0.5)
    if m == 0:
        return {0: 1.0 + 0j}
    if m > 0:
        return {a: (-1) ** a * s2 + 0j, -a: s2 + 0j}
    return {a: (-1) ** a * s2 / 1j, -a: -s2 / 1j}


def real_gaunt(l1, m1, l2, m2, l3, m3):
    total = 0j
    for mu1, c1 in u_row(m1).items():
        for mu2, c2 in u_row(m2).items():
            mu3 = -mu1 - mu2
            c3 = u_row(m3).get(mu3)
            if c3 is None:
                continue
            g = complex_gaunt(l1, mu1, l2, mu2, l3, mu3)
            if g != 0.0:
                total += c1 * c2 * c3 * g
    if abs(total.imag) > 1e-15:
        raise ValueError("real Gaunt coefficient has an imaginary part")
    return total.real


def emit_bessel(out):
    for l in range(8):
        for x in bessel_points():
            out.write(f"bessel {l} {x!r} {bessel(l, x)!r}\n")


def emit_ylm(out):
    for d in directions():
        for l in range(7):
            for m in range(-l, l + 1):
                out.write(f"ylm {l} {m} {d[0]!r} {d[1]!r} {d[2]!r} {ylm(l, m, d)!r}\n")


def emit_gaunt(out):
    for l1 in range(4):
        for m1 in range(-l1, l1 + 1):
            for l2 in range(4):
                for m2 in range(-l2, l2 + 1):
                    for l3 in range(7):
                        for m3 in range(-l3, l3 + 1):
                            out.write(f"gaunt {l1} {m1} {l2} {m2} {l3} {m3} {real_gaunt(l1, m1, l2, m2, l3, m3)!r}\n")


def main(argv):
    what = argv[1] if len(argv) > 1 else "all"
    out = sys.stdout
    if what in ("bessel", "all"):
        emit_bessel(out)
    if what in ("ylm", "all"):
        emit_ylm(out)
    if what in ("gaunt", "all"):
        emit_gaunt(out)
    if what not in ("bessel", "ylm", "gaunt", "all"):
        sys.stderr.write("usage: check_bessel_gaunt.py [bessel|ylm|gaunt|all]\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
