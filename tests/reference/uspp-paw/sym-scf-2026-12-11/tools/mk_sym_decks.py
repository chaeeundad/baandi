#!/usr/bin/env python3
"""Spec section 10.4: matched QE 7.6 decks for the real-file USPP/PAW
crystal-symmetry oracle. PREPARED ONLY; launch needs owner approval (dev08).

For each case writes <out>/<case>/qe-sym.in (QE default symmetry) and
<out>/<case>/qe-nosym.in (nosym, noinv: full 2x2x2 mesh), identical
otherwise and identical to the BAANDI harness
`crates/dft-engine/tests/uspp_paw_symmetry_real.rs`:
- ideal (undisplaced) S4c structures, PBE from the files, unpolarized,
  fixed occupations, nbnd = nelec/2 + 4, unshifted MP 2x2x2;
- single grid: ecutrho = the S4c dense cutoff, ecutwfc = ecutrho / 4
  (BAANDI rejects the dual grid with symmetry);
- the dense FFT grid is the placeholders <NR1> <NR2> <NR3>, to be replaced
  by the grid the BAANDI symmetry run reports (`grid` in its JSON line), so
  both codes use the same grid; <PSEUDO_DIR> is the UPF directory.
Gates and information: BAANDI sym vs BAANDI full mesh is the gate
(|dE| <= 1e-10 Ha, in the harness). QE sym vs QE nosym is QE's own
consistency (information). BAANDI - QE is information (PBE PAW offset,
DEF-BAANDI-003). No UPF file is written or committed.
"""
import os
import sys

A = 1 / 0.529177210903  # Angstrom -> bohr (CODATA 2018)


def fcc(a):
    return [[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]]


def wz(a, c):
    return [[a, 0, 0], [-a / 2, a * 3 ** 0.5 / 2, 0], [0, 0, c]]


U = 0.377
GAN = [("Ga", [1 / 3, 2 / 3, 0.0]), ("Ga", [2 / 3, 1 / 3, 0.5]), ("N", [1 / 3, 2 / 3, U]), ("N", [2 / 3, 1 / 3, 0.5 + U])]
SI = [("Si", [0.0, 0.0, 0.0]), ("Si", [0.25, 0.25, 0.25])]
MGO = [("Mg", [0.0, 0.0, 0.0]), ("O", [0.5, 0.5, 0.5])]
FILES = {
    "uspp": {"Si": "si_pbe_v1.uspp.F.UPF", "Mg": "mg_pbe_v1.4.uspp.F.UPF", "O": "o_pbe_v1.2.uspp.F.UPF",
             "Ga": "ga_pbe_v1.4.uspp.F.UPF", "N": "n_pbe_v1.2.uspp.F.UPF"},
    "paw": {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF", "Mg": "Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF", "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF",
            "Ga": "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF"},
}
ZVAL = {"uspp": {"Si": 4, "Mg": 10, "O": 6, "Ga": 19, "N": 5}, "paw": {"Si": 4, "Mg": 10, "O": 6, "Ga": 13, "N": 5}}
MASS = {"Si": 28.0855, "Mg": 24.305, "O": 15.999, "Ga": 69.723, "N": 14.007}
# case: (class, lattice rows bohr, atoms, S4c dense cutoff Ry)
CASES = {
    "uspp-si": ("uspp", fcc(10.2612128567), SI, 320),
    "paw-si": ("paw", fcc(10.2612128567), SI, 360),
    "uspp-mgo": ("uspp", fcc(4.212 * A), MGO, 400),
    "paw-mgo": ("paw", fcc(4.212 * A), MGO, 600),
    "uspp-gan": ("uspp", wz(3.189 * A, 5.185 * A), GAN, 320),
    "paw-gan": ("paw", wz(3.189 * A, 5.185 * A), GAN, 400),
}


def deck(case, sym):
    cls, lat, pos, ecutrho = CASES[case]
    species = []
    for e, _ in pos:
        if e not in species:
            species.append(e)
    nelec = sum(ZVAL[cls][e] for e, _ in pos)
    lines = [
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{case}-{'sym' if sym else 'nosym'}'",
        "  outdir = './tmp_qe'", "  pseudo_dir = '<PSEUDO_DIR>'", "  verbosity = 'high'", "  disk_io = 'low'", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(pos)}", f"  ntyp = {len(species)}",
        f"  ecutwfc = {ecutrho / 4}", f"  ecutrho = {ecutrho}", f"  nbnd = {nelec // 2 + 4}",
        "  occupations = 'fixed'", "  <FFT_GRID_LINE>",
    ]
    if not sym:
        lines += ["  nosym = .true.", "  noinv = .true."]
    lines += ["/", "&ELECTRONS", "  conv_thr = 1.0d-12", "  electron_maxstep = 300", "  mixing_beta = 0.5", "/", "ATOMIC_SPECIES"]
    lines += [f"  {e} {MASS[e]} {FILES[cls][e]}" for e in species]
    lines += ["CELL_PARAMETERS bohr"] + [f"  {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}" for v in lat]
    lines += ["ATOMIC_POSITIONS crystal"] + [f"  {e} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}" for e, p in pos]
    lines += ["K_POINTS automatic", "  2 2 2 0 0 0", ""]
    return "\n".join(lines).replace("<FFT_GRID_LINE>", "nr1 = <NR1>, nr2 = <NR2>, nr3 = <NR3>")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: mk_sym_decks.py <out_dir>")
    out = sys.argv[1]
    for case in CASES:
        os.makedirs(os.path.join(out, case), exist_ok=True)
        for sym in (True, False):
            with open(os.path.join(out, case, "qe-sym.in" if sym else "qe-nosym.in"), "w") as f:
                f.write(deck(case, sym))
    print(f"wrote {2 * len(CASES)} decks under {out}")


if __name__ == "__main__":
    main()
