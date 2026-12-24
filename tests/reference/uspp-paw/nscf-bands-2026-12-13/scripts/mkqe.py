"""QE 7.6 decks (scf, bands, nscf) of a case: identical cell, cutoffs, dense/smooth FFT
grids, SCF mesh, band count; k lists taken from BAANDI's bands.json / dos.json."""
import json, os, re, sys
W = os.path.expanduser("~/baandi-validation/work/claude-main-nscf-b6df0274")
P = os.path.expanduser("~/baandi-validation/work/claude-main-realupf-bb294cf8/pseudo")
c = sys.argv[1]
d = f"{W}/cases/{c}"
toml = open(f"{d}/input.toml").read()
b = json.load(open(f"{d}/bands/bands.json"))
dos = json.load(open(f"{d}/dos/dos.json"))
a = b["augmented"]
dense, smooth = a["dense_fft_grid"], a["smooth_fft_grid"]
ecut = float(re.search(r"ecutwfc_ry = (\S+)", toml).group(1))
ecutrho = float(re.search(r"ecutrho_ry = (\S+)", toml).group(1))
nb = int(re.search(r"nbands = (\d+)", toml).group(1))
lat = b["lattice_columns_bohr"]  # columns are lattice vectors
species = re.findall(r'^(\w+) = "(.*?/([^/]+\.UPF))"', toml, re.M)
mass = {"Si": 28.0855, "Mg": 24.305, "O": 15.999}
atoms = re.search(r'atoms = """\n(.*?)"""', toml, re.S).group(1).strip().splitlines()
def deck(calc, kblock, nbnd, extra=""):
    cell = "\n".join("  " + " ".join(f"{lat[i][j]:.12f}" for i in range(3)) for j in range(3))
    return f"""&CONTROL
  calculation = '{calc}'
  prefix = '{c}'
  outdir = './tmp_qe'
  pseudo_dir = '{P}'
  verbosity = 'high'
  disk_io = 'low'
/
&SYSTEM
  ibrav = 0
  nat = {len(atoms)}
  ntyp = {len(species)}
  ecutwfc = {ecut}
  ecutrho = {ecutrho}
  nbnd = {nbnd}
  occupations = 'fixed'
  nr1 = {dense[0]}, nr2 = {dense[1]}, nr3 = {dense[2]}
  nr1s = {smooth[0]}, nr2s = {smooth[1]}, nr3s = {smooth[2]}
  nosym = .true.
  noinv = .true.
/
&ELECTRONS
  conv_thr = 1.0d-12
  electron_maxstep = 300
  mixing_beta = 0.5
{extra}/
ATOMIC_SPECIES
""" + "".join(f"  {s} {mass[s]} {f}\n" for s, _, f in species) + f"""CELL_PARAMETERS bohr
{cell}
ATOMIC_POSITIONS crystal
""" + "".join("  " + l.strip() + "\n" for l in atoms) + kblock
def klist(points):
    return f"K_POINTS crystal\n  {len(points)}\n" + "".join(
        f"  {p['fractional'][0]:.16f} {p['fractional'][1]:.16f} {p['fractional'][2]:.16f} {p['weight']:.16e}\n" for p in points)
os.makedirs(f"{d}/qe", exist_ok=True)
open(f"{d}/qe/scf.in", "w").write(deck("scf", "K_POINTS automatic\n  2 2 2 0 0 0\n", nb))
# nscf/bands: all bands to diago_thr; 4 extra bands so the compared ones are interior.
open(f"{d}/qe/bands.in", "w").write(deck("bands", klist(b["kpoints"]), nb + 4, "  diago_full_acc = .true.\n"))
# The first uspp-si-dual mesh run with Davidson aborted (MPI_ABORT 48 at k 2);
# the mesh uses CG (same converged eigenpairs, different iteration).
open(f"{d}/qe/nscf.in", "w").write(deck("nscf", klist(dos["kpoints"]), nb + 4, "  diago_full_acc = .true.\n  diagonalization = 'cg'\n"))
print("decks written", c, dense, smooth)
