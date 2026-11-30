"""Shared helpers of the BAANDI ACWF EOS harness (standard library only).

Written from the published definitions of Bosoni et al., "How to verify the
precision of density-functional-theory implementations via reproducible and
universal workflows", Nat. Rev. Phys. 6, 45 (2024), arXiv:2305.17274
(Eqs. 1, 3-5, 7 and Box 3), and from the public XCrySDen XSF format
description. No code of the ACWF scripts, AiiDA or any DFT code is copied.

Units: volumes in Angstrom^3 per simulation cell, energies in eV per cell,
bulk modulus in eV/Angstrom^3 (the units of the ACWF result JSON files).
"""
import math

# CODATA 2018 (the constants dft-units uses); 1 eV = 1.602176634e-19 J exactly.
HARTREE_EV = 27.211386245988
BOHR_ANGSTROM = 0.529177210903
EV_PER_A3_IN_GPA = 160.2176634
RY_IN_HA = 0.5

# Protocol of the paper (Box 3 and Methods).
VOLUME_SCALES = tuple((94 + 2 * i) / 100 for i in range(7))  # 0.94 ... 1.06
KSPACING_INV_ANGSTROM = 0.06   # linear k spacing, reciprocal vectors include 2 pi
SMEARING_RY = 0.0045           # Fermi-Dirac width (paper: "0.0045 Ry (~61.2 meV)")
NU_WEIGHTS = {"V0": 1.0, "B0": 1.0 / 20.0, "B1": 1.0 / 400.0}
NU_PREFACTOR = 100.0
# Agreement classes (paper, Supplementary S7).
EPS_EXCELLENT, EPS_GOOD, EPS_DIFFERENT = 0.06, 0.20, 1.0
NU_EXCELLENT, NU_GOOD, NU_DIFFERENT = 0.10, 0.33, 1.65

SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()
Z_OF = {s: z for z, s in enumerate(SYMBOLS) if z > 0}

UNARY_CONFIGURATIONS = ("BCC", "Diamond", "FCC", "SC")
OXIDE_CONFIGURATIONS = ("X2O", "X2O3", "X2O5", "XO", "XO2", "XO3")


# ---------------------------------------------------------------- 3x3 algebra
def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def inv3(m):
    d = det3(m)
    if abs(d) < 1e-14:
        raise ValueError("singular 3x3 matrix")
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            a = [[m[r][s] for s in range(3) if s != j] for r in range(3) if r != i]
            c[i][j] = (-1) ** (i + j) * (a[0][0] * a[1][1] - a[0][1] * a[1][0])
    # inverse = adjugate / det = cofactor^T / det
    return [[c[j][i] / d for j in range(3)] for i in range(3)]


def cell_volume(rows):
    return abs(det3(rows))


def reciprocal_rows(rows):
    """Reciprocal vectors b_i (rows, with the 2 pi factor) of lattice rows a_i."""
    inv = inv3(rows)  # columns of inv(A_rows) are b_i / (2 pi)
    return [[2.0 * math.pi * inv[r][i] for r in range(3)] for i in range(3)]


def cartesian_to_fractional(rows, cart):
    # cart = f . rows  ->  f = cart . inv(rows)
    inv = inv3(rows)
    return [sum(cart[r] * inv[r][i] for r in range(3)) for i in range(3)]


# ------------------------------------------------------------------- XSF read
def parse_xsf(text):
    """Periodic structure of an XSF file: lattice rows and Cartesian sites (Angstrom).

    Reads PRIMVEC and PRIMCOORD (CRYSTAL keyword). Species may be atomic
    numbers or symbols; '#' starts a comment.
    """
    lines = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    if not lines or lines[0].upper() != "CRYSTAL":
        raise ValueError("XSF: expected a periodic CRYSTAL file")
    try:
        p = [l.upper() for l in lines].index("PRIMVEC")
        c = [l.upper() for l in lines].index("PRIMCOORD")
    except ValueError as exc:
        raise ValueError("XSF: PRIMVEC and PRIMCOORD are required") from exc
    rows = [[float(x) for x in lines[p + 1 + i].split()[:3]] for i in range(3)]
    count = int(lines[c + 1].split()[0])
    sites = []
    for i in range(count):
        parts = lines[c + 2 + i].split()
        label = parts[0]
        symbol = SYMBOLS[int(label)] if label.isdigit() else label.capitalize()
        if symbol not in Z_OF:
            raise ValueError(f"XSF: unknown species {label!r}")
        sites.append((symbol, [float(x) for x in parts[1:4]]))
    if cell_volume(rows) <= 0:
        raise ValueError("XSF: degenerate cell")
    return rows, sites


# ---------------------------------------------------------------- k mesh rule
def kmesh_for_spacing(rows, spacing=KSPACING_INV_ANGSTROM):
    """Smallest Gamma-including mesh with linear spacing <= `spacing` (1/Angstrom).

    n_i = max(1, ceil(|b_i| / spacing)) with b_i including 2 pi. The ratio is
    rounded to 5 decimals before the ceiling so that rounding noise in a lattice
    that sits exactly on a mesh boundary does not add a point (the convention of
    the AiiDA k-points-from-distance helper used by the protocol).
    """
    out = []
    for b in reciprocal_rows(rows):
        ratio = round(math.sqrt(sum(x * x for x in b)) / spacing, 5)
        out.append(max(1, int(math.ceil(ratio))))
    return out


# ------------------------------------------------------- Birch-Murnaghan EOS
def bm_energy(v, e0, v0, b0, b1):
    """Third-order Birch-Murnaghan E(V) (paper Eq. 1)."""
    eta = (v0 / v) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * ((eta - 1.0) ** 3 * b1 + (eta - 1.0) ** 2 * (6.0 - 4.0 * eta))


def _solve(a, y):
    """Gaussian elimination with partial pivoting."""
    n = len(y)
    m = [row[:] + [y[i]] for i, row in enumerate(a)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(m[r][k]))
        if abs(m[p][k]) < 1e-300:
            raise ValueError("singular normal equations")
        m[k], m[p] = m[p], m[k]
        for r in range(k + 1, n):
            f = m[r][k] / m[k][k]
            for s in range(k, n + 1):
                m[r][s] -= f * m[k][s]
    x = [0.0] * n
    for k in reversed(range(n)):
        x[k] = (m[k][n] - sum(m[k][s] * x[s] for s in range(k + 1, n))) / m[k][k]
    return x


def fit_birch_murnaghan(volumes, energies):
    """Non-iterative third-order BM fit.

    The BM form is exactly a cubic polynomial in x = V^(-2/3). A least-squares
    cubic in the scaled variable t = (x - x_m)/x_s is fitted; the minimum x0 is
    the root of dE/dx with positive curvature, and

      V0 = x0^(-3/2),  B0 = (4/9) V0^(-7/3) E''(x0),
      B1 = 4 + (2/3) x0 E'''(x0) / E''(x0),

    (derivatives with respect to x), which reproduces E0, V0, B0, B1 of exact
    BM data. Returns a dict with E0, V0, B0 (energy/volume units), B1,
    residuals (sum of squared residuals) and in_range (V0 inside the data
    range), or raises ValueError when the data have no minimum.
    """
    if len(volumes) != len(energies) or len(volumes) < 4:
        raise ValueError("BM fit needs at least 4 (V, E) points")
    xs_raw = [v ** (-2.0 / 3.0) for v in volumes]
    xm = sum(xs_raw) / len(xs_raw)
    xspan = max(abs(x - xm) for x in xs_raw) or 1.0
    ts = [(x - xm) / xspan for x in xs_raw]
    emean = sum(energies) / len(energies)
    ys = [e - emean for e in energies]
    ata = [[sum(t ** (i + j) for t in ts) for j in range(4)] for i in range(4)]
    aty = [sum(y * t ** i for t, y in zip(ts, ys)) for i in range(4)]
    p = _solve(ata, aty)  # E - emean = p0 + p1 t + p2 t^2 + p3 t^3
    residuals = sum((p[0] + p[1] * t + p[2] * t * t + p[3] * t ** 3 - y) ** 2 for t, y in zip(ts, ys))
    # roots of dE/dt = p1 + 2 p2 t + 3 p3 t^2 with d2E/dt2 = 2 p2 + 6 p3 t > 0
    roots = []
    scale = max(abs(p[1]), abs(p[2]), abs(p[3]), 1e-300)
    if abs(p[3]) <= 1e-14 * scale:
        if abs(p[2]) > 0:
            roots = [-p[1] / (2.0 * p[2])]
    else:
        disc = (2.0 * p[2]) ** 2 - 12.0 * p[3] * p[1]
        if disc >= 0:
            sq = math.sqrt(disc)
            # numerically stable quadratic roots
            q = -0.5 * (2.0 * p[2] + math.copysign(sq, p[2] if p[2] != 0 else 1.0))
            cand = []
            if q != 0:
                cand.append(q / (3.0 * p[3]))
                cand.append(p[1] / q)
            else:
                cand.append(0.0)
            roots = cand
    minima = [t for t in roots if 2.0 * p[2] + 6.0 * p[3] * t > 0]
    if not minima:
        raise ValueError("BM fit: no minimum (cubic in V^(-2/3) has no positive-curvature stationary point)")
    t0 = min(minima, key=abs)
    x0 = xm + xspan * t0
    if x0 <= 0:
        raise ValueError("BM fit: non-physical minimum x0 <= 0")
    e0 = emean + p[0] + p[1] * t0 + p[2] * t0 ** 2 + p[3] * t0 ** 3
    d2 = (2.0 * p[2] + 6.0 * p[3] * t0) / xspan ** 2   # d2E/dx2
    d3 = 6.0 * p[3] / xspan ** 3                         # d3E/dx3
    v0 = x0 ** (-1.5)
    b0 = 4.0 / 9.0 * v0 ** (-7.0 / 3.0) * d2
    b1 = 4.0 + 2.0 / 3.0 * x0 * d3 / d2
    return {"E0": e0, "V0": v0, "B0": b0, "B1": b1, "residuals": residuals,
            "in_range": min(volumes) <= v0 <= max(volumes)}


# ------------------------------------------------------------------- metrics
def _simpson(f, a, b, n=2000):
    if n % 2:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * f(a + i * h)
    return s * h / 3.0


def integration_range(central_volume):
    return 0.94 * central_volume, 1.06 * central_volume


def delta_metric(a, b, vmin, vmax, natoms=1):
    """Delta (paper Eq. 3) in the energy unit of the fits per atom.

    a, b: dicts with V0, B0, B1 (E0 ignored: curves are lined up at their minima).
    """
    def d2(v):
        return (bm_energy(v, 0.0, a["V0"], a["B0"], a["B1"]) - bm_energy(v, 0.0, b["V0"], b["B0"], b["B1"])) ** 2
    return math.sqrt(_simpson(d2, vmin, vmax) / (vmax - vmin)) / natoms


def epsilon_metric(a, b, vmin, vmax):
    """epsilon (paper Eqs. 4-5); dimensionless, independent of per-atom normalization."""
    width = vmax - vmin

    def ea(v):
        return bm_energy(v, 0.0, a["V0"], a["B0"], a["B1"])

    def eb(v):
        return bm_energy(v, 0.0, b["V0"], b["B0"], b["B1"])

    mean_a = _simpson(ea, vmin, vmax) / width
    mean_b = _simpson(eb, vmin, vmax) / width
    var_a = _simpson(lambda v: (ea(v) - mean_a) ** 2, vmin, vmax) / width
    var_b = _simpson(lambda v: (eb(v) - mean_b) ** 2, vmin, vmax) / width
    msd = _simpson(lambda v: (ea(v) - eb(v)) ** 2, vmin, vmax) / width
    return math.sqrt(msd / math.sqrt(var_a * var_b))


def nu_metric(a, b, weights=None, prefactor=NU_PREFACTOR):
    """nu (paper Eq. 7) with w_V0 = 1, w_B0 = 1/20, w_B1 = 1/400 and prefactor 100."""
    w = NU_WEIGHTS if weights is None else weights
    total = 0.0
    for key in ("V0", "B0", "B1"):
        rel = (a[key] - b[key]) / ((a[key] + b[key]) / 2.0)
        total += (w[key] * rel) ** 2
    return prefactor * math.sqrt(total)


def classify(eps, nu):
    """Agreement class per metric (paper S7): excellent / good / intermediate / different."""
    def one(x, exc, good, diff):
        if x is None or not math.isfinite(x):
            return "n/a"
        if x <= exc:
            return "excellent"
        if x <= good:
            return "good"
        if x <= diff:
            return "intermediate"
        return "different"
    return one(eps, EPS_EXCELLENT, EPS_GOOD, EPS_DIFFERENT), one(nu, NU_EXCELLENT, NU_GOOD, NU_DIFFERENT)


def acwf_fit_from_json(entry):
    """Map an ACWF BM_fit_data entry to the fit dict used here."""
    return {"E0": entry.get("E0", 0.0), "V0": entry["min_volume"],
            "B0": entry["bulk_modulus_ev_ang3"], "B1": entry["bulk_deriv"]}


def system_key(set_name, label):
    """ACWF JSON key of a system: unaries 'Si-X/Diamond', oxides 'Mg-XO'."""
    element, config = label.split("-", 1)
    return f"{element}-X/{config}" if set_name == "unaries" else f"{element}-{config}"
