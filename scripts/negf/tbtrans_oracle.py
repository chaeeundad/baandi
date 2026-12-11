#!/usr/bin/env python3
"""TBtrans oracle for dft-negf Phase 1 (issue #222). External environment only.

Takes the fixture blocks stored in tests/reference/negf/kwant_v1.json, writes
them as sisl Hamiltonians (device = one left-electrode cell + device + one
right-electrode cell; electrodes periodic along a1), runs TBtrans (SIESTA
suite, separately built, used only through inputs and outputs), and writes the
transmission on the same energy grids to tests/reference/negf/tbtrans_v1.json.
Energies: 1 fixture unit = 1 eV inside TBtrans. Run from the repository root:
    python scripts/negf/tbtrans_oracle.py ENV/bin/tbtrans > tests/reference/negf/tbtrans_v1.json
"""
import json, os, subprocess, sys, tempfile, platform
import numpy as np
import sisl

tbtrans = sys.argv[1]
ref = json.load(open("tests/reference/negf/kwant_v1.json"))

def m(v):
    return np.array(v["re"]) + 1j * np.array(v["im"])

def orb_atom(n, tag):
    return sisl.Atom(1, orbitals=[sisl.Orbital(1.0, tag=f"{tag}{i}") for i in range(n)])

def electrode(h00, h01, tag):
    n = h00.shape[0]
    g = sisl.Geometry([[0, 0, 0]], atoms=orb_atom(n, tag), lattice=sisl.Lattice([1.0, 10.0, 10.0], nsc=[3, 1, 1]))
    H = sisl.Hamiltonian(g)
    p = g.sc_index([1, 0, 0]) * g.no
    mi = g.sc_index([-1, 0, 0]) * g.no
    for i in range(n):
        for j in range(n):
            if h00[i, j] != 0: H[i, j] = h00[i, j].real
            if h01[i, j] != 0: H[i, p + j] = h01[i, j].real       # <n|H|n+1>
            if h01[j, i] != 0: H[i, mi + j] = h01[j, i].real       # <n|H|n-1> = h01^T (real)
    return H

def device(f):
    # Two left-electrode cells, the device, two right-electrode cells. TBtrans
    # downfolds the outermost cell of each side; the inner electrode cells stay
    # in the device region (physically the same infinite system, and TBtrans
    # needs at least two tri-diagonal parts).
    hd, lh, rh = m(f["device"]), m(f["left_h00"]), m(f["right_h00"])
    l01, r01 = m(f["left_h01"]), m(f["right_h01"])
    vld, vdr = m(f["v_ld"]), m(f["v_dr"])
    nl, nd, nr = lh.shape[0], hd.shape[0], rh.shape[0]
    sizes = [nl, nl, nd, nr, nr]
    off = np.cumsum([0] + sizes)
    atoms = [orb_atom(nl, "L"), orb_atom(nl, "L"), orb_atom(nd, "D"), orb_atom(nr, "R"), orb_atom(nr, "R")]
    g = sisl.Geometry([[i, 0, 0] for i in range(5)], atoms=atoms, lattice=sisl.Lattice([5.0, 10.0, 10.0], nsc=[1, 1, 1]))
    H = sisl.Hamiltonian(g)
    full = np.zeros((off[-1], off[-1]), dtype=complex)
    def put(a, b, blk):
        full[off[a]:off[a + 1], off[b]:off[b + 1]] = blk
        full[off[b]:off[b + 1], off[a]:off[a + 1]] = blk.conj().T
    for a, blk in enumerate([lh, lh, hd, rh, rh]):
        full[off[a]:off[a + 1], off[a]:off[a + 1]] = blk
    put(0, 1, l01); put(1, 2, vld); put(2, 3, vdr); put(3, 4, r01)
    assert np.abs(full.imag).max() == 0, "TSHS is real: only real fixtures are passed to TBtrans"
    for i in range(full.shape[0]):
        for j in range(full.shape[0]):
            if full[i, j] != 0: H[i, j] = full[i, j].real
    return H

out = dict(generator="scripts/negf/tbtrans_oracle.py", sisl_version=sisl.__version__, python=platform.python_version(),
           tbtrans=os.path.basename(tbtrans), conventions="docs/research/negf-phase1-design.md", fixtures=[])
import glob
meta = glob.glob(os.path.join(os.path.dirname(os.path.dirname(tbtrans)), "conda-meta", "siesta-*.json"))
out["siesta_package"] = json.load(open(meta[0]))["version"] + " (conda-forge " + json.load(open(meta[0]))["build"] + ")" if meta else "unknown"
def realify(f):
    g = dict(f)
    for k in ("device", "left_h00", "left_h01", "v_ld", "right_h00", "right_h01", "v_dr"):
        g[k] = {"re": f[k]["re"], "im": np.zeros_like(np.array(f[k]["re"])).tolist()}
    g["name"] = f["name"] + "_real"
    return g

out["note"] = ("TSHS files hold real matrices, so TBtrans is run on the real parts of the Kwant fixture blocks "
               "(fixture names end in _real); complex/Peierls conventions are covered by the Kwant oracle only. "
               "The Rust test rebuilds the same real blocks from kwant_v1.json.")
for fi, f in enumerate([realify(x) for x in ref["fixtures"]]):
    es = [p["energy"] for p in f["points"]]
    with tempfile.TemporaryDirectory() as d:
        electrode(m(f["left_h00"]), m(f["left_h01"]), "L").write(os.path.join(d, "elecL.TSHS"))
        electrode(m(f["right_h00"]), m(f["right_h01"]), "R").write(os.path.join(d, "elecR.TSHS"))
        device(f).write(os.path.join(d, "device.TSHS"))
        nl = m(f["left_h00"]).shape[0]
        fdf = f"""SystemLabel siesta
TBT.HS device.TSHS
TBT.Elecs.Eta 1.e-9 eV
TBT.Contours.Eta 0. eV
TBT.T.All true
%block TBT.Contours
  line
%endblock
%block TBT.Contour.line
  part line
   from {es[0]:.12f} eV to {es[-1]:.12f} eV
    points {len(es)}
     method mid-rule
%endblock
%block TBT.Elecs
  Left
  Right
%endblock
%block TBT.Elec.Left
  HS elecL.TSHS
  semi-inf-direction -a1
  electrode-position 1
%endblock
%block TBT.Elec.Right
  HS elecR.TSHS
  semi-inf-direction +a1
  electrode-position end -1
%endblock
"""
        open(os.path.join(d, "RUN.fdf"), "w").write(fdf)
        r = subprocess.run([tbtrans, "RUN.fdf"], cwd=d, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-3000:] + r.stderr[-2000:]); raise SystemExit(f"tbtrans failed on {f['name']}")
        tbt = sisl.get_sile(os.path.join(d, "siesta.TBT.nc"))
        E = np.array(tbt.E); T = np.array(tbt.transmission("Left", "Right")); Tr = np.array(tbt.transmission("Right", "Left"))
    pts = []
    for i, (e, t, tr) in enumerate(zip(E, T, Tr)):
        pts.append(dict(energy=float(e), transmission=float(t), transmission_reverse=float(tr),
                        holdout=bool(fi == 2 or i % 7 == 3)))
    out["fixtures"].append(dict(name=f["name"], kwant_fixture_index=fi, points=pts))
json.dump(out, sys.stdout, indent=1)
