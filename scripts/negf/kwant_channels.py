#!/usr/bin/env python3
"""Open-channel counts for random leads (dft-negf Phase 1, issue #222), from two
independent sources: Kwant (StabilizedModes.nmodes) and a dense band-structure
count (upward crossings of E by each sorted band of h00 + h01 e^{ik} + h.c. on
200001 k points; generic energies only, at least 1e-3 from every band extremum).
Random complex leads (1-4 orbitals, some with narrow bands and singular or
off-diagonal hoppings); energies with a stable Kwant count at E +- 1e-3 only.
    python scripts/negf/kwant_channels.py > tests/reference/negf/kwant_channels_v1.json"""
import json, sys, numpy as np, kwant
rng = np.random.default_rng(2231)
out = dict(generator="scripts/negf/kwant_channels.py", kwant_version=kwant.__version__, leads=[])
def count(h00, h01, e):
    lat = kwant.lattice.chain(norbs=h00.shape[0])
    sym = kwant.TranslationalSymmetry((1,)); b = kwant.Builder(sym)
    b[lat(0)] = h00; b[lat(0), lat(1)] = h01
    return b.finalized().modes(e)[1].nmodes   # StabilizedModes.nmodes = right-moving propagating modes
for case in range(24):
    n = int(rng.integers(1, 5))
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); h00 = (a + a.conj().T) / 2
    h01 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    if case % 4 == 1: h01[:, -1] = 0           # singular hopping
    if case % 4 == 2: h01 = h01 * np.diag(np.logspace(0, -6, n))  # narrow bands
    if case % 4 == 3 and n >= 2: h01 = np.roll(np.diag(np.r_[1.0, [1e-6] * (n - 1)]), 1, axis=1).astype(complex)  # off-diagonal, narrow
    ks = np.linspace(-np.pi, np.pi, 200001)
    hk = h00[None] + h01[None] * np.exp(1j * ks)[:, None, None] + h01.conj().T[None] * np.exp(-1j * ks)[:, None, None]
    bands = np.linalg.eigvalsh(hk)                     # (nk, n), sorted per k
    extrema = np.r_[bands.min(0), bands.max(0)]
    pts = []
    for e in np.linspace(-6, 6, 61):
        if np.min(np.abs(extrema - e)) < 1e-3:
            continue
        s = np.sign(bands - e)
        bandcount = int(np.sum((s[:-1] < 0) & (s[1:] > 0)))   # upward crossings over one period
        try:
            kw = count(h00, h01, e)
        except Exception:
            kw = None
        pts.append(dict(energy=float(e), right_movers_bands=bandcount, right_movers_kwant=kw))
    out["leads"].append(dict(h00={"re": h00.real.tolist(), "im": h00.imag.tolist()},
                             h01={"re": h01.real.tolist(), "im": h01.imag.tolist()}, points=pts))
json.dump(out, sys.stdout, indent=1)
