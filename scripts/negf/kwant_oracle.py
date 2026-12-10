#!/usr/bin/env python3
"""Kwant oracle for dft-negf Phase 1 (issue #222). External environment only.

Builds the same blocks as the Rust fixtures in Kwant (separate lattice family
per block so arbitrary orbital counts are allowed), computes the scattering
matrix at real energies, and writes transmission, reflection and open-channel
counts to tests/reference/negf/kwant_v1.json. Conventions: design note
docs/research/negf-phase1-design.md. Run:
    python scripts/negf/kwant_oracle.py > tests/reference/negf/kwant_v1.json
"""
import json, sys, platform
import numpy as np
import kwant

def blocks_chain_impurity(t=1.0, u=2.0):
    h = lambda x: np.array([[x]], dtype=complex)
    return dict(name="impurity_chain", energy_unit="t",
                device=h(u), left_h00=h(0), left_h01=h(-t), v_ld=h(-t),
                right_h00=h(0), right_h01=h(-t), v_dr=h(-t))

def blocks_ladder(phase_l, phase_r, phase_d):
    # Two-leg ladder leads (2 orbitals per cell), different left and right leads,
    # complex Peierls hoppings; 2x3 device with complex couplings.
    def lead(t_leg, t_rung, eps, phase):
        h00 = np.array([[eps, -t_rung], [-t_rung, eps + 0.2]], dtype=complex)
        h01 = np.array([[-t_leg * np.exp(1j * phase), 0.15], [0.0, -0.8 * t_leg * np.exp(-1j * phase)]], dtype=complex)
        return h00, h01
    lh00, lh01 = lead(1.0, 0.6, 0.0, phase_l)
    rh00, rh01 = lead(0.9, 0.4, 0.1, phase_r)
    nd = 6  # sites (leg, column) -> index 2*col + leg
    rng = np.random.default_rng(222)
    hd = np.zeros((nd, nd), dtype=complex)
    for col in range(3):
        for leg in range(2):
            hd[2 * col + leg, 2 * col + leg] = rng.uniform(-0.5, 0.5)
        hd[2 * col, 2 * col + 1] = -0.5 * np.exp(1j * phase_d * (col + 1))
    for col in range(2):
        hd[2 * col, 2 * col + 2] = -1.0 * np.exp(1j * phase_d)
        hd[2 * col + 1, 2 * col + 3] = -0.9
    hd = np.triu(hd, 1); hd = hd + hd.conj().T + np.diag([rng.uniform(-0.5, 0.5) for _ in range(nd)])
    v_ld = np.zeros((2, nd), dtype=complex); v_ld[0, 0] = -0.9 * np.exp(0.3j); v_ld[1, 1] = -0.7; v_ld[0, 1] = 0.1j
    v_dr = np.zeros((nd, 2), dtype=complex); v_dr[4, 0] = -0.8; v_dr[5, 1] = -0.75 * np.exp(-0.2j)
    return dict(name=f"ladder_pl{phase_l:.2f}_pr{phase_r:.2f}_pd{phase_d:.2f}", energy_unit="t",
                device=hd, left_h00=lh00, left_h01=lh01, v_ld=v_ld, right_h00=rh00, right_h01=rh01, v_dr=v_dr)

def build(b):
    nl, nd, nr = b["left_h00"].shape[0], b["device"].shape[0], b["right_h00"].shape[0]
    latL = kwant.lattice.chain(norbs=nl, name="L"); latD = kwant.lattice.chain(norbs=nd, name="D"); latR = kwant.lattice.chain(norbs=nr, name="R")
    syst = kwant.Builder()
    syst[latD(0)] = b["device"]
    syst[latL(-1)] = b["left_h00"]
    syst[latR(1)] = b["right_h00"]
    # builder[(a, b)] is the block <a|H|b>
    syst[latL(-1), latD(0)] = b["v_ld"]
    syst[latD(0), latR(1)] = b["v_dr"]
    left = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    left[latL(0)] = b["left_h00"]
    left[latL(-1), latL(0)] = b["left_h01"]          # <n|H|n+1>, n+1 closer to the device
    right = kwant.Builder(kwant.TranslationalSymmetry((1,)))
    right[latR(0)] = b["right_h00"]
    right[latR(0), latR(1)] = b["right_h01"]         # <n|H|n+1>, n+1 farther from the device
    syst.attach_lead(left); syst.attach_lead(right)
    return syst.finalized()

def m2j(a):
    a = np.asarray(a, dtype=complex)
    return {"re": a.real.tolist(), "im": a.imag.tolist()}

def run(b, energies, holdout_fixture):
    fs = build(b)
    pts = []
    for i, e in enumerate(energies):
        sm = kwant.smatrix(fs, e)
        nprop = [sm.num_propagating(0), sm.num_propagating(1)]
        near = []
        edge = False
        for de in (-0.049, 0.049):
            try:
                s2 = kwant.smatrix(fs, e + de); near.append([s2.num_propagating(0), s2.num_propagating(1)])
            except ValueError:
                edge = True  # Kwant mode solver fails at a degenerate band edge: treat as edge
        edge = edge or any(n != nprop for n in near)
        pts.append(dict(energy=e, transmission=sm.transmission(1, 0), transmission_reverse=sm.transmission(0, 1),
                        reflection_left=sm.transmission(0, 0), open_left=nprop[0], open_right=nprop[1],
                        band_edge=edge, holdout=bool(holdout_fixture or i % 7 == 3)))
    return pts

fixtures = []
chain = blocks_chain_impurity()
fixtures.append((chain, list(np.round(np.linspace(-1.95, 1.95, 40), 12)), False))
ladder = blocks_ladder(0.37, -0.21, 0.55)
fixtures.append((ladder, list(np.round(np.linspace(-2.6, 2.8, 55), 12)), False))
ladder_h = blocks_ladder(1.13, 0.48, -0.9)   # holdout coupling set
fixtures.append((ladder_h, list(np.round(np.linspace(-2.6, 2.8, 55), 12)), True))
out = dict(generator="scripts/negf/kwant_oracle.py", kwant_version=kwant.__version__, numpy_version=np.__version__,
           python=platform.python_version(), conventions="docs/research/negf-phase1-design.md", fixtures=[])
for b, es, hold in fixtures:
    rec = {k: (m2j(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    rec["points"] = run(b, [float(e) for e in es], hold)
    out["fixtures"].append(rec)
json.dump(out, sys.stdout, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
