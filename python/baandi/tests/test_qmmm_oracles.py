"""Independent oracles for Track C subtractive QM/MLIP link-atom embedding (ADR 0064).

Written from the mechanics, not from the implementation:

* The "high" (QM stand-in) and "low" (MLIP stand-in) potentials are toy analytic,
  many-body, rotation- and translation-invariant functions (Morse pairs, a three-body
  angular term, an EAM-like embedding term) with a smooth cosine cutoff. Their forces
  are computed by complex-step differentiation of the energy (exact to rounding), so they
  do not share any code or algebra with the projection under test.
* The combined calculator must then satisfy F = -dE/dR (central finite differences of its
  own energy), conserve total linear momentum, and its subtractive correction must carry
  zero net torque when the core is a cluster and the MM link partners are placed at the
  minimum-image (unwrapped) positions used to build the link atoms.

Pure standard library (no NumPy, no ASE). Run with
``python3 -I -m unittest discover -s python/baandi/tests -p 'test_qmmm_oracles.py'``.
"""
from __future__ import annotations

import cmath
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

PYTHON_ROOT = Path(__file__).resolve().parents[2]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from baandi.qmmm import (  # noqa: E402
    LinkAtom,
    SubtractiveQMMM,
    build_core_subsystem,
    read_cube_grid,
)

H_CS = 1e-30  # complex-step size
# Energy-only finite-difference sweeps switch the toy forces off (speed only).
_TOY_FORCES = [True]

CELL = [[10.2, 0.4, 0.0], [-0.7, 9.8, 0.3], [0.5, -0.6, 10.6]]  # rows = lattice vectors


# ---------------------------------------------------------------------------
# Toy analytic potentials (complex-safe)
# ---------------------------------------------------------------------------


def _inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]


def _pair_vectors(pos, cell, pbc, rc):
    """All (i, j, d_ij) with |d_ij| < rc, d_ij = r_j - r_i + L over images (complex-safe)."""
    n = len(pos)
    out = []
    periodic = cell is not None and any(pbc)
    if periodic:
        inv = _inv3(cell)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d0 = [pos[j][c] - pos[i][c] for c in range(3)]
            if periodic:
                fr = [sum(d0[c].real * inv[c][k] for c in range(3)) for k in range(3)]
                base = [round(fr[k]) if pbc[k] else 0 for k in range(3)]
                rng = [(-1, 0, 1) if pbc[k] else (0,) for k in range(3)]
                for o0 in rng[0]:
                    for o1 in rng[1]:
                        for o2 in rng[2]:
                            s = (base[0] + o0, base[1] + o1, base[2] + o2)
                            d = [d0[c] - sum(s[k] * cell[k][c] for k in range(3)) for c in range(3)]
                            r2 = sum((x.real) ** 2 for x in d)
                            if r2 < rc * rc:
                                out.append((i, j, d))
            else:
                r2 = sum((x.real) ** 2 for x in d0)
                if r2 < rc * rc:
                    out.append((i, j, d0))
    return out


def _fc(r, rc):
    return 0.5 * (1.0 + cmath.cos(math.pi * r / rc))


class ToyPotential:
    """E = sum_pairs Morse*fc + lam * sum_angles (cos - c0)^2 fc fc - emb * sum_i sqrt(rho_i)."""

    def __init__(self, morse, lam, c0, emb, rc=4.2):
        self.morse = morse  # {frozenset({a, b}) or (a, a): (D, alpha, r0)}
        self.lam = lam
        self.c0 = c0
        self.emb = emb
        self.rc = rc

    def _params(self, a, b):
        return self.morse[tuple(sorted((a, b)))]

    def energy(self, pos, symbols, cell, pbc):
        rc = self.rc
        pairs = _pair_vectors(pos, cell, pbc, rc)
        e = 0.0
        neigh = {}
        for i, j, d in pairs:
            r = cmath.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            dd, al, r0 = self._params(symbols[i], symbols[j])
            x = cmath.exp(-al * (r - r0))
            e += 0.5 * dd * (x * x - 2.0 * x) * _fc(r, rc)  # each pair seen twice
            neigh.setdefault(i, []).append((d, r))
        for i, lst in neigh.items():
            rho = 0.0
            for d, r in lst:
                rho += cmath.exp(-1.3 * r) * _fc(r, rc)
            e -= self.emb * cmath.sqrt(rho + 0.1)
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    (d1, r1), (d2, r2) = lst[a], lst[b]
                    cos = (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (r1 * r2)
                    e += self.lam * (cos - self.c0) ** 2 * _fc(r1, rc) * _fc(r2, rc)
        return e

    def __call__(self, positions, symbols, cell=None, pbc=(False, False, False)):
        pos = [[complex(float(x)) for x in row] for row in positions]
        cell_l = [[float(x) for x in row] for row in cell] if cell is not None else None
        pbc_t = tuple(bool(p) for p in (pbc if isinstance(pbc, (list, tuple)) else (pbc,) * 3))
        e0 = self.energy(pos, symbols, cell_l, pbc_t).real
        if not _TOY_FORCES[0]:
            return e0, [[0.0, 0.0, 0.0] for _ in pos]
        forces = []
        for i in range(len(pos)):
            row = []
            for c in range(3):
                pos[i][c] += 1j * H_CS
                row.append(-self.energy(pos, symbols, cell_l, pbc_t).imag / H_CS)
                pos[i][c] -= 1j * H_CS
            forces.append(row)
        return e0, forces


def _morse_table(scale):
    return {
        ("C", "C"): (0.30 * scale, 1.7, 2.9),
        ("C", "H"): (0.25 * scale, 1.9, 2.05),
        ("C", "O"): (0.35 * scale, 1.8, 2.6),
        ("H", "H"): (0.17 * scale, 1.9, 1.45),
        ("H", "O"): (0.20 * scale, 2.2, 1.85),
        ("O", "O"): (0.15 * scale, 1.6, 2.4),
    }


HIGH = ToyPotential(_morse_table(1.0), lam=0.04, c0=-0.33, emb=0.05)
LOW = ToyPotential(_morse_table(0.83), lam=0.025, c0=-0.25, emb=0.02)


# ---------------------------------------------------------------------------
# Random configurations under PBC
# ---------------------------------------------------------------------------


def _cart(frac):
    return [sum(frac[k] * CELL[k][c] for k in range(3)) for c in range(3)]


def _random_config(seed):
    rng = random.Random(seed)
    center = _cart([rng.uniform(0.2, 0.8) for _ in range(3)])
    syms_qm = ["C", "O", "C", "H"]
    qm = []
    # QM chain with ~2.6 Bohr spacing and random bends.
    p = list(center)
    for _ in syms_qm:
        qm.append(list(p))
        v = [rng.gauss(0.0, 1.0) for _ in range(3)]
        nv = math.sqrt(sum(x * x for x in v))
        p = [p[c] + 2.6 * v[c] / nv for c in range(3)]
    # MM hosts bonded to QM atoms 0, 2 and 1, plus spectators.
    mm, syms_mm = [], []
    for host in (0, 2, 1):
        v = [rng.gauss(0.0, 1.0) for _ in range(3)]
        nv = math.sqrt(sum(x * x for x in v))
        mm.append([qm[host][c] + 2.8 * v[c] / nv for c in range(3)])
        syms_mm.append("C")
    inv = _inv3(CELL)

    def min_image_dist(a, b):
        d = [b[c] - a[c] for c in range(3)]
        fr = [sum(d[c] * inv[c][k] for c in range(3)) for k in range(3)]
        fr = [x - round(x) for x in fr]
        best = math.inf
        for o in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]:
            v = _cart([fr[k] + o[k] for k in range(3)])
            best = min(best, math.sqrt(sum(x * x for x in v)))
        return best

    while len(mm) < 6:  # spectators at least 2 Bohr from every atom
        cand = _cart([rng.uniform(0.0, 1.0) for _ in range(3)])
        if all(min_image_dist(cand, r) > 2.0 for r in qm + mm):
            mm.append(cand)
            syms_mm.append(rng.choice(["O", "H", "C"]))
    positions = qm + mm
    symbols = syms_qm + syms_mm
    # Wrap every MM atom by a random lattice translation so link bonds cross boundaries.
    for idx in range(len(qm), len(positions)):
        s = [rng.choice((-1, 0, 1)) for _ in range(3)]
        shift = _cart(s)
        positions[idx] = [positions[idx][c] + shift[c] for c in range(3)]
    qm_indices = [0, 1, 2, 3]
    links = [
        LinkAtom(qm_index=0, mm_index=4, ratio=rng.uniform(0.6, 0.8)),
        LinkAtom(qm_index=2, mm_index=5, ratio=rng.uniform(0.6, 0.8)),
        LinkAtom(qm_index=1, mm_index=6, ratio=rng.uniform(0.6, 0.8)),
    ]
    return positions, symbols, qm_indices, links


def _rows(x):
    return [list(map(float, r)) for r in (x.tolist() if hasattr(x, "tolist") else x)]


def _fd_forces(calc, positions, symbols, cell, pbc, h=1e-4):
    _TOY_FORCES[0] = False
    try:
        return _fd_forces_inner(calc, positions, symbols, cell, pbc, h)
    finally:
        _TOY_FORCES[0] = True


def _fd_forces_inner(calc, positions, symbols, cell, pbc, h):
    out = []
    for i in range(len(positions)):
        row = []
        for c in range(3):
            def e_at(s):
                p = [list(r) for r in positions]
                p[i][c] += s
                return calc.calculate_arrays(p, symbols, cell=cell, pbc=pbc, properties=("energy",)).energy

            row.append(-(e_at(-2 * h) - 8 * e_at(-h) + 8 * e_at(h) - e_at(2 * h)) / (12 * h))
        out.append(row)
    return out


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


class SubtractiveLinkAtomOracles(unittest.TestCase):
    SEEDS = (11, 23, 37, 41, 59)

    def _check(self, positions, symbols, qm, links, cell, pbc, core_cell, core_pbc, label):
        calc = SubtractiveQMMM(HIGH, LOW, qm, links, core_cell=core_cell, core_pbc=core_pbc)
        res = calc.calculate_arrays(positions, symbols, cell=cell, pbc=pbc)
        forces = _rows(res.forces)
        fd = _fd_forces(calc, positions, symbols, cell, pbc)
        err = max(abs(forces[i][c] - fd[i][c]) for i in range(len(forces)) for c in range(3))
        fmax = max(abs(v) for row in forces for v in row)
        net = [sum(f[c] for f in forces) for c in range(3)]
        print(f"{label}: max|F - F_FD| = {err:.2e}, |sum F| = {math.sqrt(sum(x*x for x in net)):.2e}, max|F| = {fmax:.2e}")
        self.assertLess(err, 1e-9 * max(1.0, fmax), f"{label}: forces are not -dE/dR")
        self.assertLess(math.sqrt(sum(x * x for x in net)), 1e-12 * max(1.0, fmax), f"{label}: net force")
        return calc, res, forces

    def test_fd_and_momentum_under_pbc_with_cluster_core(self):
        for seed in self.SEEDS:
            positions, symbols, qm, links = _random_config(seed)
            calc, res, forces = self._check(
                positions, symbols, qm, links, CELL, True, None, (False, False, False), f"seed {seed} PBC/cluster-core"
            )
            # Subtractive correction alone: F - F_low(full). With a cluster core it is the
            # projection of a rotation-invariant energy; its torque must vanish when every
            # link partner sits at the unwrapped image used to build its link atom.
            _, f_low_full = LOW(positions, symbols, cell=CELL, pbc=(True, True, True))
            delta = [[forces[i][c] - f_low_full[i][c] for c in range(3)] for i in range(len(forces))]
            core, _, _, _ = build_core_subsystem(positions, symbols, CELL, True, qm, links)
            core = _rows(core)
            place = {q: positions[q] for q in qm}
            for k, la in enumerate(links):
                r_l = core[len(qm) + k]
                r_q = positions[la.qm_index]
                # Unwrapped partner: R_M = R_Q + (R_L - R_Q)/g.
                place[la.mm_index] = [r_q[c] + (r_l[c] - r_q[c]) / la.ratio for c in range(3)]
            for i in range(len(positions)):
                if i not in place:
                    self.assertLess(max(abs(x) for x in delta[i]), 1e-13, "spectator must not feel the correction")
            for origin in ([0.0, 0.0, 0.0], [3.1, -7.2, 5.5]):
                tau = [0.0, 0.0, 0.0]
                for i, r in place.items():
                    t = _cross([r[c] - origin[c] for c in range(3)], delta[i])
                    tau = [tau[c] + t[c] for c in range(3)]
                tnorm = math.sqrt(sum(x * x for x in tau))
                self.assertLess(tnorm, 1e-11, f"seed {seed}: torque of the correction {tau}")
            # The correction's torque with the WRAPPED partner positions is generally not
            # zero; this is why torque must be stated with unwrapped coordinates under PBC.

    def test_fd_and_momentum_under_pbc_with_periodic_core(self):
        for seed in self.SEEDS[:3]:
            positions, symbols, qm, links = _random_config(seed)
            self._check(positions, symbols, qm, links, CELL, True, None, None, f"seed {seed} PBC/periodic-core")

    def test_open_bc_full_momentum_rotation_and_translation(self):
        rng = random.Random(7)
        for seed in self.SEEDS[:3]:
            positions, symbols, qm, links = _random_config(seed)
            # Unwrap for open boundaries: put each MM host at its bonded image.
            core, _, _, _ = build_core_subsystem(positions, symbols, CELL, True, qm, links)
            core = _rows(core)
            pos = [list(r) for r in positions]
            for k, la in enumerate(links):
                r_q = pos[la.qm_index]
                pos[la.mm_index] = [r_q[c] + (core[len(qm) + k][c] - r_q[c]) / la.ratio for c in range(3)]
            calc, res, forces = self._check(pos, symbols, qm, links, None, False, None, None, f"seed {seed} open")
            tau = [0.0, 0.0, 0.0]
            for r, f in zip(pos, forces):
                t = _cross(r, f)
                tau = [tau[c] + t[c] for c in range(3)]
            self.assertLess(math.sqrt(sum(x * x for x in tau)), 1e-11, f"open BC torque {tau}")
            # Rigid rotation + translation: energy invariant, forces co-rotate.
            ax = [rng.gauss(0, 1) for _ in range(3)]
            na = math.sqrt(sum(x * x for x in ax))
            ax = [x / na for x in ax]
            th = rng.uniform(0.3, 2.5)
            cth, sth = math.cos(th), math.sin(th)

            def rot(v):
                kxv = _cross(ax, v)
                kdv = sum(ax[c] * v[c] for c in range(3))
                return [v[c] * cth + kxv[c] * sth + ax[c] * kdv * (1 - cth) for c in range(3)]

            t = [1.7, -0.4, 2.2]
            pos2 = [[x + t[c] for c, x in enumerate(rot(r))] for r in pos]
            res2 = calc.calculate_arrays(pos2, symbols, cell=None, pbc=False)
            self.assertLess(abs(res2.energy - res.energy), 1e-12)
            f2 = _rows(res2.forces)
            ferr = max(abs(f2[i][c] - rot(forces[i])[c]) for i in range(len(pos)) for c in range(3))
            self.assertLess(ferr, 1e-11)

    def test_pbc_translation_invariance(self):
        positions, symbols, qm, links = _random_config(5)
        calc = SubtractiveQMMM(HIGH, LOW, qm, links, core_pbc=(False, False, False))
        res = calc.calculate_arrays(positions, symbols, cell=CELL, pbc=True)
        t = [3.3, -12.1, 7.9]  # larger than the cell: atoms cross boundaries
        pos2 = [[r[c] + t[c] for c in range(3)] for r in positions]
        res2 = calc.calculate_arrays(pos2, symbols, cell=CELL, pbc=True)
        self.assertLess(abs(res2.energy - res.energy), 1e-12)
        f1, f2 = _rows(res.forces), _rows(res2.forces)
        self.assertLess(max(abs(f1[i][c] - f2[i][c]) for i in range(len(f1)) for c in range(3)), 1e-11)


# ---------------------------------------------------------------------------
# Cube reader against a hand-written Gaussian cube (Bohr, z fastest)
# ---------------------------------------------------------------------------


def _fortran_e(x):
    m, e = f"{x:.5E}".split("E")
    return f"{m}E{int(e):+03d}"


def _handwritten_cube(dims, rows):
    lines = [" hand-written oracle", " density"]
    lines.append(f"{2:5d}{0.0:12.6f}{0.0:12.6f}{0.0:12.6f}")
    for a in range(3):
        lines.append(f"{dims[a]:5d}" + "".join(f"{rows[a][c] / dims[a]:12.6f}" for c in range(3)))
    lines.append(f"{8:5d}{6.0:12.6f}{1.0:12.6f}{2.0:12.6f}{3.0:12.6f}")
    lines.append(f"{1:5d}{1.0:12.6f}{4.5:12.6f}{0.25:12.6f}{7.125:12.6f}")
    for i in range(dims[0]):
        for j in range(dims[1]):
            buf = []
            for k in range(dims[2]):
                buf.append(f"{_fortran_e(_val(i, j, k)):>13}")
                if len(buf) == 6:
                    lines.append("".join(buf))
                    buf = []
            if buf:
                lines.append("".join(buf))
    return "\n".join(lines) + "\n"


def _val(i, j, k):
    base = (100 * i + 10 * j + k) * 1e-3 + 1e-5
    return -base if (i + j + k) % 3 == 0 else base


class CubeReaderOracle(unittest.TestCase):
    # Discrepancy found by this oracle: at ae7519f1, read_cube_grid() calls `f.readline()`
    # (NameError: `f` is undefined; the open file is `stream`), so every read fails.
    # Remove the decorator once qmmm.py read_cube_grid uses `stream.readline()`.
    @unittest.expectedFailure
    def test_handwritten_gaussian_cube(self):
        dims = (3, 4, 8)
        rows = [[9.0, 0.0, 0.0], [1.5, 7.5, 0.0], [0.75, -0.5, 10.0]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oracle.cube"
            path.write_text(_handwritten_cube(dims, rows), encoding="utf-8")
            grid = read_cube_grid(path, expected_dims=dims, expected_cell_bohr=rows)
            self.assertEqual(tuple(grid.dims), dims)
            vals = grid.values.tolist() if hasattr(grid.values, "tolist") else grid.values
            err = max(abs(vals[i][j][k] - _val(i, j, k)) for i in range(3) for j in range(4) for k in range(8))
            self.assertLess(err, 1e-15)
            omega = abs(
                rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
                - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
                + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0])
            )
            self.assertAlmostEqual(grid.voxel_volume_bohr3, omega / 96.0, places=12)
            # Negative axis count = Angstrom in the Gaussian convention: must be rejected.
            text = _handwritten_cube(dims, rows).splitlines()
            text[3] = "   -3" + text[3][5:]
            path.write_text("\n".join(text) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cube_grid(path)


if __name__ == "__main__":
    unittest.main()
