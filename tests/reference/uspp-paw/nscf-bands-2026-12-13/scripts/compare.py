"""Compare BAANDI bands/DOS/NSCF outputs of a case with the QE 7.6 runs (compact JSON)."""
import json, math, os, re, sys
W = os.path.expanduser("~/baandi-validation/work/claude-main-nscf-b6df0274")
HA_EV = 2 * 13.605693122994  # QE's Ry->eV constant (CODATA 2018), both sides in eV
c = sys.argv[1]
d = f"{W}/cases/{c}"
def qe_bands(path):
    text = open(path).read()
    tail = text.split("End of band structure calculation")[-1] if "End of band structure calculation" in text else text.split("End of self-consistent calculation")[-1]
    blocks = re.split(r"\n\s+k =", tail)[1:]
    out = []
    for blk in blocks:
        body = blk.split("bands (ev):")[1]
        nums = []
        for line in body.strip().splitlines():
            if not line.strip():
                if nums: break
                continue
            if re.match(r"\s*(occupation|highest|the Fermi|Writing|!)", line): break
            nums += [float(x) for x in re.findall(r"-?\d+\.\d+", line)]
        out.append(nums)
    m = re.search(r"highest occupied, lowest unoccupied level \(ev\):\s+(\S+)\s+(\S+)", text)
    e = re.search(r"!\s+total energy\s+=\s+(\S+) Ry", text)
    return out, (float(m.group(1)), float(m.group(2))) if m else None, float(e.group(1)) / 2 if e else None
def qe_xml(path):
    """Full-precision eigenvalues (Hartree -> eV) of a QE data-file-schema.xml."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    out = []
    for ks in root.iter("ks_energies"):
        out.append([float(x) * HA_EV for x in ks.find("eigenvalues").text.split()])
    return out
def stats(b, q, nb, occ):
    ab = max(abs(x - y) for kb, kq in zip(b, q) for x, y in zip(kb[:nb], kq[:nb]))
    vb_b = max(k[occ - 1] for k in b); vb_q = max(k[occ - 1] for k in q)
    al = max(abs((x - vb_b) - (y - vb_q)) for kb, kq in zip(b, q) for x, y in zip(kb[:nb], kq[:nb]))
    cb_b = min(k[occ] for k in b); cb_q = min(k[occ] for k in q)
    return {"max_abs_diff_mev": 1e3 * ab, "max_vbm_aligned_diff_mev": 1e3 * al,
            "vbm_ev": [vb_b, vb_q], "cbm_ev": [cb_b, cb_q], "gap_ev": [cb_b - vb_b, cb_q - vb_q],
            "gap_diff_mev": 1e3 * ((cb_b - vb_b) - (cb_q - vb_q))}
def dos(eigs, weights, sigma, grid):
    out = []
    for e in grid:
        s = 0.
        for w, k in zip(weights, eigs):
            for x in k:
                s += 2 * w * math.exp(-(e - x) ** 2 / (2 * sigma ** 2)) / (sigma * math.sqrt(2 * math.pi))
        out.append(s)
    return out
def cdf(eigs, weights, sigma, e):
    return sum(2 * w * 0.5 * (1 + math.erf((e - x) / (sigma * math.sqrt(2)))) for w, k in zip(weights, eigs) for x in k)
res = {"case": c}
bj = json.load(open(f"{d}/bands/bands.json")); dj = json.load(open(f"{d}/dos/dos.json")); nj = json.load(open(f"{d}/nscf/nscf.json"))
nb = bj["nbands"]; occ = bj["vbm"] and None
occ = int(round(bj["electrons"])) // 2
res["electrons"] = bj["electrons"]; res["nbands_compared"] = nb; res["occupied"] = occ
res["baandi_checks"] = {k: {kk: v[kk] for kk in ["class", "dense_fft_grid", "smooth_fft_grid", "paw_rho_ij_frozen", "min_overlap_eigenvalue", "max_s_orthonormality_defect", "max_band_s_norm_defect", "electron_count", "insulator_augmentation_charge_e", "scf_augmentation_charge_e", "scf_eigenvalue_max_deviation_ha"]}
                        for k, v in [("bands", bj["augmented"]), ("dos", dj["augmented"]), ("nscf", nj["augmented"])]}
res["baandi_max_residual_ha"] = {"bands": max(max(k) for k in bj["band_data"]["residuals_ha"][0]),
                                 "dos": max(max(k) for k in dj["band_data"]["residuals_ha"][0]),
                                 "nscf": nj["max_residual_hartree"]}
res["baandi_scf_energy_ha"] = bj["scf_energy_hartree"]
qs, qs_edges, qs_e = qe_bands(f"{d}/qe/scf.out")
qs = qe_xml(f"{d}/qe/scf.xml")
res["qe_scf_energy_ha"] = qs_e
res["scf_energy_diff_ha"] = bj["scf_energy_hartree"] - qs_e if qs_e else None
# SCF mesh (nscf.json at the [basis] points) vs QE SCF eigenvalues (QE automatic 2x2x2 order = BAANDI kgrid order checked by k list)
nscf_ev = [[x * HA_EV for x in k] for k in nj["band_data"]["eigenvalues_ha"][0]]
def qe_crystal_k(path):
    text = next(t for t in open(path).read().split("cryst. coord.")[1:] if t.lstrip().startswith("k("))
    return [[float(x) for x in m] for m in re.findall(r"k\(\s*\d+\) = \(\s*(\S+)\s+(\S+)\s+(\S+)\), wk", text.split("Dense  grid")[0])]
qk = qe_crystal_k(f"{d}/qe/scf.out")
def same(a, b):
    return all(abs(((x - y + 0.5) % 1.0) - 0.5) < 1e-6 for x, y in zip(a, b))
order = [next((j for j, q in enumerate(qk) if same(p["fractional"], q)), None) for p in nj["kpoints"]]
res["scf_mesh_k_match"] = order
res["scf_mesh_nscf_vs_qe_scf"] = stats(nscf_ev, [qs[j] for j in order], nb, occ) if None not in order and len(qs) == len(qk) else "k match failed"
qb = qe_xml(f"{d}/qe/bands.xml")
bev = [[x * HA_EV for x in k] for k in bj["band_data"]["eigenvalues_ha"][0]]
res["band_path"] = {"k_points": len(bev), **stats(bev, qb, nb, occ)}
_, qn_edges, _ = qe_bands(f"{d}/qe/nscf.out")
qn = qe_xml(f"{d}/qe/nscf.xml")
dev = [[x * HA_EV for x in k] for k in dj["band_data"]["eigenvalues_ha"][0]]
w = [p["weight"] for p in dj["kpoints"]]
st = stats(dev, qn, nb, occ)
sigma = dj["gaussian"]["sigma_ev"]
lo = min(min(k[:nb]) for k in dev) - 8 * sigma; hi = max(max(k[:nb]) for k in dev) + 8 * sigma
grid = [lo + (hi - lo) * i / 400 for i in range(401)]
db = dos([k[:nb] for k in dev], w, sigma, grid); dq = dos([k[:nb] for k in qn], w, sigma, grid)
mid_b = 0.5 * (st["vbm_ev"][0] + st["cbm_ev"][0]); mid_q = 0.5 * (st["vbm_ev"][1] + st["cbm_ev"][1])
st.update({"k_points": len(dev), "sigma_ev": sigma, "dos_max_abs_diff_states_per_ev": max(abs(a - b) for a, b in zip(db, dq)),
           "dos_peak_states_per_ev": max(db),
           "integrated_dos_to_midgap": [cdf([k[:occ] for k in dev], w, sigma, mid_b) if False else cdf([k[:nb] for k in dev], w, sigma, mid_b),
                                        cdf([k[:nb] for k in qn], w, sigma, mid_q)],
           "qe_nscf_highest_lowest_ev": qn_edges,
           "fermi_reference": "insulator: VBM (highest occupied) and mid-gap; QE nscf prints highest occupied/lowest unoccupied"})
res["dos_mesh"] = st
res["qe_eigenvalue_source"] = "data-file-schema.xml (Hartree, full precision), converted with 2 * 13.605693122994 eV/Ha"
res["energy_reference"] = "absolute eigenvalues in eV, both codes' G=0 convention (V_loc alpha-Z term, V_H(G=0)=0); VBM-aligned column removes any constant offset"
json.dump(res, open(f"{d}/compare.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ["case", "scf_energy_diff_ha"]}), json.dumps(res["band_path"]), json.dumps({k: res["dos_mesh"][k] for k in ["max_abs_diff_mev", "max_vbm_aligned_diff_mev", "gap_diff_mev", "integrated_dos_to_midgap", "dos_max_abs_diff_states_per_ev"]}))
