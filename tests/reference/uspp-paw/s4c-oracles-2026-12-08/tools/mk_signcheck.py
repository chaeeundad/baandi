#!/usr/bin/env python3
"""USPP-S4c sign and unit check of the QE 7.6 force and stress output.

From inputs/uspp-si/ds/qe.in this writes inputs/signcheck/<tag>/qe.in:
  y+ / y-     atom 2 moved by +-H_POS bohr along Cartesian y;
  exy+ / exy- symmetric shear strain eps_xy = eps_yx = +-H_EPS on top of the ds cell;
  exx+ / exx- diagonal strain eps_xx = +-H_EPS.
Fractional positions are kept under strain. The dense and smooth FFT grids are
fixed to those QE printed for the ds geometry (argument 2 and 3, e.g. 45,45,45
30,30,30), so the energy differences see one grid. The central differences of
the QE total energy then give, in QE's own units and signs,
  -dE/dy                 to compare with QE's printed force on atom 2 (Ry/au), and
  -(1/Omega) dE/d(eps)   to compare with QE's printed stress (Ry/bohr^3),
with dE/dh = 2 Omega sigma_xy for the symmetric shear. This fixes the sign
convention of each printed quantity from QE's own energies.
"""
import os
import sys

H_POS = 0.005  # bohr
H_EPS = 5.0e-4


def main(inputs, dense, smooth):
    src = open(os.path.join(inputs, "uspp-si", "ds", "qe.in")).read().splitlines()
    i_cell = src.index("CELL_PARAMETERS bohr")
    lat = [[float(x) for x in src[i_cell + 1 + r].split()] for r in range(3)]
    i_pos = src.index("ATOMIC_POSITIONS crystal")
    pos = [src[i_pos + 1 + r].split() for r in range(2)]
    nr = [int(x) for x in dense.split(",")]
    nrs = [int(x) for x in smooth.split(",")]
    i_sys = src.index("&SYSTEM")

    def frac_of_cart(r):
        # solve r = sum_i f_i a_i (rows a_i) by Cramer's rule
        a = lat
        det = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
               + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
        out = []
        for i in range(3):
            m = [row[:] for row in a]
            m[i] = r[:]
            d = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                 + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
            out.append(d / det)
        return out

    def write(tag, new_lat, new_pos):
        lines = list(src)
        lines[i_sys + 1:i_sys + 1] = [f"  nr1 = {nr[0]}, nr2 = {nr[1]}, nr3 = {nr[2]}",
                                      f"  nr1s = {nrs[0]}, nr2s = {nrs[1]}, nr3s = {nrs[2]}"]
        off = 2
        for r in range(3):
            v = new_lat[r]
            lines[i_cell + off + 1 + r] = f"  {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}"
        for r in range(2):
            e, f = new_pos[r]
            lines[i_pos + off + 1 + r] = f"  {e} {f[0]:.15f} {f[1]:.15f} {f[2]:.15f}"
        d = os.path.join(inputs, "signcheck", tag)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "qe.in"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    fpos = [(p[0], [float(x) for x in p[1:4]]) for p in pos]
    cart2 = [sum(fpos[1][1][i] * lat[i][a] for i in range(3)) for a in range(3)]
    for sgn, tag in ((1, "y+"), (-1, "y-")):
        r = cart2[:]
        r[1] += sgn * H_POS
        write(tag, lat, [fpos[0], (fpos[1][0], frac_of_cart(r))])
    for comp, (a, b) in (("exy", (0, 1)), ("exx", (0, 0))):
        for sgn, s in ((1, "+"), (-1, "-")):
            e = [[0.0] * 3 for _ in range(3)]
            e[a][b] = sgn * H_EPS
            e[b][a] = sgn * H_EPS
            new = [[lat[i][x] + sum(e[x][y] * lat[i][y] for y in range(3)) for x in range(3)] for i in range(3)]
            write(comp + s, new, fpos)
    print("signcheck inputs written; H_POS", H_POS, "H_EPS", H_EPS)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
