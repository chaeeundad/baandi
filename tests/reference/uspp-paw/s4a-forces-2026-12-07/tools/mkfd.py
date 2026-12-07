#!/usr/bin/env python3
"""USPP-S4a real-dataset force finite-difference campaign: input generator.

Writes inputs/<case>/<tag>/input.toml for every case: the base geometry
(tag "base", forces requested) and the displaced geometries of one atom
along the Cartesian axes (tags "x+h", "x-h", ... at step H, and "x+2h",
"x-2h" along the first axis at step 2H for the discretization estimate).
Pseudopotential paths use the placeholders <PSEUDO_GBRV> and <PSEUDO_PSL>;
run_fd.sh substitutes them on the machine that holds the files. No dataset
file is part of this record.

Geometries (Bohr): every cell is displaced away from symmetric positions
so that the forces are nonzero; symmetry is off (full k mesh).
"""
import json, math, os, sys

A = 1 / 0.529177210903  # Angstrom -> bohr (CODATA 2018)
H = 0.01  # Bohr, central-difference step


def fcc(a):
    return [[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]]


def wz(a, c):
    return [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]]


asi = 10.2612128567
skew = [[0.0, 0.5 * asi, 0.5 * asi], [0.52 * asi, 0.03 * asi, 0.49 * asi], [0.47 * asi, 0.53 * asi, 0.04 * asi]]
u = 0.377
a_fe = 2.83 * A
a_cu = 3.61 * A
# name: lattice, [(species, fractional)], kgrid, metal, spin, moved atom index
SYSTEMS = {
    "si": (fcc(asi), [("Si", [0.0, 0.0, 0.0]), ("Si", [0.26, 0.245, 0.255])], [2, 2, 2], False, False, 1),
    "mgo": (fcc(4.212 * A), [("Mg", [0.0, 0.0, 0.0]), ("O", [0.51, 0.495, 0.505])], [2, 2, 2], False, False, 1),
    "gan": (
        wz(3.189 * A, 5.185 * A),
        [("Ga", [1 / 3, 2 / 3, 0.0]), ("Ga", [2 / 3, 1 / 3, 0.5]), ("N", [1 / 3 + 0.01, 2 / 3, u]), ("N", [2 / 3, 1 / 3, 0.5 + u])],
        [2, 2, 2],
        False,
        False,
        2,
    ),
    # bcc Fe in the conventional 2-atom cubic cell, second atom off centre
    "fe": ([[a_fe, 0, 0], [0, a_fe, 0], [0, 0, a_fe]], [("Fe", [0.0, 0.0, 0.0]), ("Fe", [0.51, 0.495, 0.505])], [3, 3, 3], True, True, 1),
    # fcc Cu as the 2-atom tetragonal cell (a/sqrt2, a/sqrt2, a), second atom off centre
    "cu": (
        [[a_cu / math.sqrt(2), 0, 0], [0, a_cu / math.sqrt(2), 0], [0, 0, a_cu]],
        [("Cu", [0.0, 0.0, 0.0]), ("Cu", [0.51, 0.495, 0.505])],
        [3, 3, 2],
        True,
        False,
        1,
    ),
    "si-skew": (skew, [("Si", [0.0, 0.0, 0.0]), ("Si", [0.25, 0.26, 0.24])], [2, 2, 2], False, False, 1),
}
GBRV = {"Si": "si_pbe_v1.uspp.F.UPF", "Mg": "mg_pbe_v1.4.uspp.F.UPF", "O": "o_pbe_v1.2.uspp.F.UPF", "Ga": "ga_pbe_v1.4.uspp.F.UPF",
        "N": "n_pbe_v1.2.uspp.F.UPF", "Cu": "cu_pbe_v1.2.uspp.F.UPF", "Fe": "fe_pbe_v1.5.uspp.F.UPF"}
PSL = {e: f"{e}.pbe-{s}-kjpaw_psl.1.0.0.UPF" for e, s in [("Si", "n"), ("Mg", "spnl"), ("O", "n"), ("Fe", "spn"), ("Cu", "spn"), ("Ga", "dn"), ("N", "n")]}
# (case, system, class, ecutwfc Ry, ecutrho factor)
CASES = [
    ("uspp-si", "si", "uspp", 40, 8),
    ("uspp-mgo", "mgo", "uspp", 40, 10),
    ("uspp-gan", "gan", "uspp", 40, 8),
    ("uspp-fe", "fe", "uspp", 40, 8),
    ("uspp-cu", "cu", "uspp", 40, 12),
    ("uspp-si-skew", "si-skew", "uspp", 40, 8),
    ("paw-si", "si", "paw", 45, 8),
    ("paw-mgo", "mgo", "paw", 60, 10),
    ("paw-gan", "gan", "paw", 50, 8),
    ("paw-fe", "fe", "paw", 60, 8),
    ("paw-cu", "cu", "paw", 50, 12),
    ("paw-si-skew", "si-skew", "paw", 45, 8),
]


def cart(lat, f):
    return [sum(f[i] * lat[i][a] for i in range(3)) for a in range(3)]


def frac(lat, r):
    # solve r = f^T lat (rows are lattice vectors)
    m = [[lat[i][a] for i in range(3)] for a in range(3)]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    inv = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            a = [[m[r][c] for c in range(3) if c != i] for r in range(3) if r != j]
            inv[i][j] = (-1) ** (i + j) * (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det
    return [sum(inv[i][a] * r[a] for a in range(3)) for i in range(3)]


def toml(case, sysname, cls, ew, rf, positions, forces):
    lat, _, kg, metal, spin, _ = SYSTEMS[sysname]
    table = GBRV if cls == "uspp" else PSL
    holder = "<PSEUDO_GBRV>" if cls == "uspp" else "<PSEUDO_PSL>"
    species = sorted({e for e, _ in positions})
    lines = [
        "[structure]",
        f'name = "{case}"',
        'lattice_unit = "bohr"',
        "lattice = [",
        *[f"  [{v[0]:.12f}, {v[1]:.12f}, {v[2]:.12f}]," for v in lat],
        "]",
        'coordinates = "fractional"',
        'atoms = """',
        *[f"{e} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}" for e, p in positions],
        '"""',
        "",
        "[pseudopotentials]",
        *[f'{e} = "{holder}/{table[e]}"' for e in species],
        "",
        "[basis]",
        f"ecutwfc_ry = {ew:.4f}",
        f"ecutrho_ry = {ew * rf:.4f}",
        f"kgrid = [{kg[0]}, {kg[1]}, {kg[2]}]",
        "kshift = [0.0, 0.0, 0.0]",
        "",
        "[occupations]",
    ]
    if metal:
        lines += ['mode = "fermi_dirac"', "smearing_ha = 0.005"]
    else:
        lines += ['mode = "fixed"']
    lines += ["", "[xc]", 'functional = "pbe"', ""]
    if spin:
        lines += ["[spin]", 'mode = "collinear"', "[spin.starting_magnetization]", *[f"{e} = 0.4" for e in species], ""]
    lines += [
        "[symmetry]",
        'mode = "off"',
        "",
        "[scf]",
        "max_iterations = 400",
        "standard_threshold_ha = 1.0e-11",
        'verify = "fixed_point"',
        "",
        "[output]",
        f"forces = {'true' if forces else 'false'}",
        "stress = false",
        "",
    ]
    return "\n".join(lines)


def main(out):
    plan = []
    for case, sysname, cls, ew, rf in CASES:
        lat, pos, kg, metal, spin, moved = SYSTEMS[sysname]
        tags = [("base", None, 0.0)]
        for axis, name in enumerate("xyz"):
            tags += [(f"{name}+h", axis, H), (f"{name}-h", axis, -H)]
        tags += [("x+2h", 0, 2 * H), ("x-2h", 0, -2 * H)]
        for tag, axis, step in tags:
            positions = [(e, list(p)) for e, p in pos]
            if axis is not None:
                r = cart(lat, positions[moved][1])
                r[axis] += step
                positions[moved] = (positions[moved][0], frac(lat, r))
            d = os.path.join(out, case, tag)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "input.toml"), "w") as f:
                f.write(toml(case, sysname, cls, ew, rf, positions, tag == "base"))
        plan.append(dict(case=case, system=sysname, cls=cls, ecutwfc_ry=ew, ecutrho_ry=ew * rf, kgrid=kg, fermi_dirac=metal,
                         collinear=spin, moved_atom=moved, step_bohr=H,
                         pseudos={e: (GBRV if cls == "uspp" else PSL)[e] for e in sorted({e for e, _ in pos})}))
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    print(len(plan), "cases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "inputs")
