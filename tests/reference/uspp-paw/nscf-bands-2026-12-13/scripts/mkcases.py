"""Write the BAANDI inputs of the USPP/PAW NSCF-bands comparison (one dir per case)."""
import os, sys
W = os.path.expanduser("~/baandi-validation/work/claude-main-nscf-b6df0274")
P = os.path.expanduser("~/baandi-validation/work/claude-main-realupf-bb294cf8/pseudo")
SI = (5.130606428350, [("Si", [0, 0, 0]), ("Si", [0.25, 0.25, 0.25])])
MGO = (3.979763218462, [("Mg", [0, 0, 0]), ("O", [0.5, 0.5, 0.5])])
CASES = {
    # name: (structure, {species: upf}, ecutwfc_ry, ecutrho_ry, nbands)
    "uspp-si-dual": (SI, {"Si": "si_pbe_v1.uspp.F.UPF"}, 30.0, 240.0, 8),
    "uspp-si-single": (SI, {"Si": "si_pbe_v1.uspp.F.UPF"}, 40.0, 160.0, 8),
    "paw-si-dual": (SI, {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"}, 40.0, 320.0, 8),
    "uspp-mgo-dual": (MGO, {"Mg": "mg_pbe_v1.4.uspp.F.UPF", "O": "o_pbe_v1.2.uspp.F.UPF"}, 40.0, 320.0, 12),
    "paw-mgo-dual": (MGO, {"Mg": "Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF", "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF"}, 50.0, 400.0, 12),
}
for name, ((h, atoms), pps, ecut, ecutrho, nb) in CASES.items():
    d = f"{W}/cases/{name}"
    os.makedirs(d, exist_ok=True)
    lat = f"[[0.0, {h}, {h}], [{h}, 0.0, {h}], [{h}, {h}, 0.0]]"
    at = "\n".join(f"{s}  {x[0]}  {x[1]}  {x[2]}" for s, x in atoms)
    pp = "\n".join(f'{s} = "{P}/{f}"' for s, f in pps.items())
    text = f'''# USPP-PAW-NSCF-BANDS comparison case {name} (real UPF, never committed)
[structure]
name = "{name}"
lattice_unit = "bohr"
lattice = {lat}
coordinates = "fractional"
atoms = """
{at}
"""

[pseudopotentials]
{pp}

[basis]
ecutwfc_ry = {ecut}
ecutrho_ry = {ecutrho}
kgrid = [2, 2, 2]
ktime_reversal = false

[xc]
functional = "pbe"

[symmetry]
mode = "off"

[scf]
nbands = {nb}
standard_threshold_ha = 1e-12
max_iterations = 300
threads = 4

[bands]
points = [{{label = "L", fractional = [0.5, 0.5, 0.5]}}, {{label = "Gamma", fractional = [0.0, 0.0, 0.0]}}, {{label = "X", fractional = [0.5, 0.0, 0.5]}}]
points_per_segment = 6
nbands = {nb}
eigen_tolerance_ha = 1e-8

[dos]
dos_kgrid = [4, 4, 4]
sigma_ev = 0.1
spacing_ev = 0.01
nbands = {nb}
eigen_tolerance_ha = 1e-8

[nscf]
bands = {nb}
band_solver = "davidson"
eigen_tolerance_ha = 1e-8
'''
    open(f"{d}/input.toml", "w").write(text)
    print(d)
