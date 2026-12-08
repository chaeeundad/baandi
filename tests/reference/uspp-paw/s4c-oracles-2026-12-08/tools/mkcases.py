#!/usr/bin/env python3
"""USPP-S4c oracle comparison: case generator (QE 7.6 and BAANDI inputs).

Writes, for every case and geometry, <out>/<case>/<geom>/qe.in and
<out>/<case>/<geom>/baandi.toml.in, plus <out>/plan.json.

Geometries (all with symmetry off, full k mesh on both sides):
  d   one atom displaced off its lattice site (the USPP-S4a FD geometries);
  ds  the same displaced atom AND the cell strained by the fixed symmetric
      strain ETA below (A' = (1 + ETA) A, fractional positions kept), so that
      every stress component is nonzero, shear included.

Placeholders (replaced by tools/run_case.sh on the machine that holds them):
  <PSEUDO_DIR>   directory of the UPF files (GBRV or PSlibrary, per case)
  <FFT_GRID>     dense FFT grid printed by the QE run of the same geometry
  <SMOOTH_GRID>  smooth FFT grid printed by the QE run of the same geometry
BAANDI therefore runs on exactly the FFT grids QE chose. No dataset file is
part of this record; the valence charges below are the z_valence of the files
whose sha256 is listed in upf.sha256 (checked against both codes' electron
counts in the summary).
"""
import json
import math
import os
import sys

A = 1 / 0.529177210903  # Angstrom -> bohr (CODATA 2018)
ETA = [[0.012, 0.004, -0.003], [0.004, -0.007, 0.005], [-0.003, 0.005, 0.009]]


def fcc(a):
    return [[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]]


def wz(a, c):
    return [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]]


asi = 10.2612128567
u = 0.377
a_fe = 2.83 * A
# name: lattice rows (bohr), [(species, fractional)], kgrid, metal, spin
SYSTEMS = {
    "si": (fcc(asi), [("Si", [0.0, 0.0, 0.0]), ("Si", [0.26, 0.245, 0.255])], [2, 2, 2], False, False),
    "mgo": (fcc(4.212 * A), [("Mg", [0.0, 0.0, 0.0]), ("O", [0.51, 0.495, 0.505])], [2, 2, 2], False, False),
    "gan": (
        wz(3.189 * A, 5.185 * A),
        [("Ga", [1 / 3, 2 / 3, 0.0]), ("Ga", [2 / 3, 1 / 3, 0.5]), ("N", [1 / 3 + 0.01, 2 / 3, u]), ("N", [2 / 3, 1 / 3, 0.5 + u])],
        [2, 2, 2],
        False,
        False,
    ),
    # bcc Fe in the conventional 2-atom cubic cell, second atom off centre, collinear spin
    "fe": ([[a_fe, 0, 0], [0, a_fe, 0], [0, 0, a_fe]], [("Fe", [0.0, 0.0, 0.0]), ("Fe", [0.51, 0.495, 0.505])], [3, 3, 3], True, True),
}
GBRV = {"Si": "si_pbe_v1.uspp.F.UPF", "Mg": "mg_pbe_v1.4.uspp.F.UPF", "O": "o_pbe_v1.2.uspp.F.UPF", "Ga": "ga_pbe_v1.4.uspp.F.UPF",
        "N": "n_pbe_v1.2.uspp.F.UPF", "Fe": "fe_pbe_v1.5.uspp.F.UPF"}
PSL = {e: f"{e}.pbe-{s}-kjpaw_psl.1.0.0.UPF" for e, s in [("Si", "n"), ("Mg", "spnl"), ("O", "n"), ("Fe", "spn"), ("Ga", "dn"), ("N", "n")]}
ZVAL = {"uspp": {"Si": 4, "Mg": 10, "O": 6, "Ga": 19, "N": 5, "Fe": 16},
        "paw": {"Si": 4, "Mg": 10, "O": 6, "Ga": 13, "N": 5, "Fe": 16}}
MASS = {"Si": 28.0855, "Mg": 24.305, "O": 15.999, "Ga": 69.723, "N": 14.007, "Fe": 55.845}
# (case, system, class, ecutwfc Ry, ecutrho factor): the USPP-S4a/S4b cutoffs
CASES = [
    ("uspp-si", "si", "uspp", 40, 8),
    ("uspp-mgo", "mgo", "uspp", 40, 10),
    ("uspp-gan", "gan", "uspp", 40, 8),
    ("uspp-fe", "fe", "uspp", 40, 8),
    ("paw-si", "si", "paw", 45, 8),
    ("paw-mgo", "mgo", "paw", 60, 10),
    ("paw-gan", "gan", "paw", 50, 8),
    ("paw-fe", "fe", "paw", 60, 8),
]
DEGAUSS_RY = 0.01  # Fermi-Dirac width: QE degauss 0.01 Ry = BAANDI smearing_ha 0.005
START_MAG = 0.4


def strained(lat):
    # a_i' = (1 + ETA) a_i for each lattice vector a_i (rows here)
    return [[lat[i][a] + sum(ETA[a][b] * lat[i][b] for b in range(3)) for a in range(3)] for i in range(3)]


def nbands(cls, pos, metal):
    ne = sum(ZVAL[cls][e] for e, _ in pos)
    return ne, (math.ceil(1.2 * ne / 2) + 4 if metal else ne // 2 + 4)


def species_order(pos):
    seen = []
    for e, _ in pos:
        if e not in seen:
            seen.append(e)
    return seen


def qe_input(case, cls, ew, rf, lat, pos, kg, metal, spin, nbnd):
    table = GBRV if cls == "uspp" else PSL
    sp = species_order(pos)
    lines = [
        "&CONTROL",
        "  calculation = 'scf'",
        f"  prefix = '{case}'",
        "  outdir = './tmp_qe'",
        "  pseudo_dir = '<PSEUDO_DIR>'",
        "  verbosity = 'high'",
        "  disk_io = 'low'",
        "  tprnfor = .true.",
        "  tstress = .true.",
        "/",
        "&SYSTEM",
        "  ibrav = 0",
        f"  nat = {len(pos)}",
        f"  ntyp = {len(sp)}",
        f"  ecutwfc = {ew}",
        f"  ecutrho = {ew * rf}",
        f"  nbnd = {nbnd}",
        "  nosym = .true.",
        "  noinv = .true.",
    ]
    if metal:
        lines += ["  occupations = 'smearing'", "  smearing = 'fd'", f"  degauss = {DEGAUSS_RY}"]
    else:
        lines += ["  occupations = 'fixed'"]
    if spin:
        lines += ["  nspin = 2"] + [f"  starting_magnetization({i + 1}) = {START_MAG}" for i in range(len(sp))]
    lines += ["/", "&ELECTRONS", "  conv_thr = 1.0d-12", "  electron_maxstep = 600"]
    if spin:
        lines += ["  mixing_beta = 0.3", "  mixing_mode = 'local-TF'", "  mixing_ndim = 12"]
    else:
        lines += ["  mixing_beta = 0.5"]
    lines += ["/", "ATOMIC_SPECIES"]
    lines += [f"  {e} {MASS[e]} {table[e]}" for e in sp]
    lines += ["CELL_PARAMETERS bohr"] + [f"  {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}" for v in lat]
    lines += ["ATOMIC_POSITIONS crystal"] + [f"  {e} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}" for e, p in pos]
    lines += ["K_POINTS automatic", f"  {kg[0]} {kg[1]} {kg[2]} 0 0 0", ""]
    return "\n".join(lines)


def baandi_input(case, cls, ew, rf, lat, pos, kg, metal, spin, nbnd):
    table = GBRV if cls == "uspp" else PSL
    sp = species_order(pos)
    lines = [
        f"# BAANDI input matched to qe.in of the same directory (USPP-S4c, tools/mkcases.py)",
        "[structure]",
        f'name = "{case}"',
        'lattice_unit = "bohr"',
        "lattice = [",
        *[f"  [{v[0]:.12f}, {v[1]:.12f}, {v[2]:.12f}]," for v in lat],
        "]",
        'coordinates = "fractional"',
        'atoms = """',
        *[f"{e} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}" for e, p in pos],
        '"""',
        "",
        "[pseudopotentials]",
        *[f'{e} = "<PSEUDO_DIR>/{table[e]}"' for e in sp],
        "",
        "[basis]",
        f"ecutwfc_ry = {ew:.4f}",
        f"ecutrho_ry = {ew * rf:.4f}",
        "fft_grid = <FFT_GRID>",
        "smooth_fft_grid = <SMOOTH_GRID>",
        f"kgrid = [{kg[0]}, {kg[1]}, {kg[2]}]",
        "kshift = [0.0, 0.0, 0.0]",
        "",
        "[occupations]",
    ]
    lines += ['mode = "fermi_dirac"', f"smearing_ha = {DEGAUSS_RY / 2}"] if metal else ['mode = "fixed"']
    lines += ["", "[xc]", 'functional = "pbe"', ""]
    if spin:
        lines += ["[spin]", 'mode = "collinear"', "[spin.starting_magnetization]", *[f"{e} = {START_MAG}" for e in sp], ""]
    lines += [
        "[symmetry]",
        'mode = "off"',
        "",
        "[scf]",
        f"nbands = {nbnd}",
        "max_iterations = 400",
        "standard_threshold_ha = 1.0e-11",
        'verify = "fixed_point"',
        "",
        "[output]",
        "forces = true",
        "stress = true",
        "",
    ]
    return "\n".join(lines)


def main(out):
    plan = []
    for case, sysname, cls, ew, rf in CASES:
        lat0, pos, kg, metal, spin = SYSTEMS[sysname]
        ne, nb = nbands(cls, pos, metal)
        for geom, lat in (("d", lat0), ("ds", strained(lat0))):
            d = os.path.join(out, case, geom)
            os.makedirs(d, exist_ok=True)
            args = (case, cls, ew, rf, lat, pos, kg, metal, spin, nb)
            with open(os.path.join(d, "qe.in"), "w") as f:
                f.write(qe_input(*args))
            with open(os.path.join(d, "baandi.toml.in"), "w") as f:
                f.write(baandi_input(*args))
            plan.append(dict(case=case, geom=geom, system=sysname, cls=cls, ecutwfc_ry=ew, ecutrho_ry=ew * rf, kgrid=kg,
                             fermi_dirac=metal, degauss_ry=DEGAUSS_RY if metal else None, collinear=spin,
                             starting_magnetization=START_MAG if spin else None, nelec=ne, nbnd=nb,
                             strain=ETA if geom == "ds" else None, lattice_rows_bohr=lat,
                             pseudos={e: (GBRV if cls == "uspp" else PSL)[e] for e in species_order(pos)}))
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    print(len(plan), "runs per code")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "inputs")
