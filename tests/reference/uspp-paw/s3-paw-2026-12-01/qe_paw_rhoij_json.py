# Convert the QE 7.6 paw-si-gamma save-directory file paw.txt (PAW rho_ij) to a path-free JSON record. usage: python3 -I becsum_json.py <paw.txt> <pw.out> <out.json>
import json, sys, hashlib, re
src, pwout, out = sys.argv[1:4]
raw = open(src).read(); v = [float(x) for x in raw.split()]
ls = [0, 0, 1, 1, 2, 2]; labels = ["3S", "3S", "3P", "3P", "3D", "3D"]
mnames = {0: ["s"], 1: ["pz", "px", "py"], 2: ["dz2", "dxz", "dyz", "dx2-y2", "dxy"]}
chan = [dict(index=len_i + 1, beta=b + 1, beta_label=labels[b], l=l, m=m + 1, m_name=mnames[l][m])
        for len_i, (b, l, m) in enumerate((b, l, m) for b, l in enumerate(ls) for m in range(2 * l + 1))]
nh = len(chan); npk = nh * (nh + 1) // 2; nat = 2; assert len(v) == nat * npk, len(v)
atoms = []
for a in range(nat):
    seg = v[a * npk:(a + 1) * npk]; M = [[0.0] * nh for _ in range(nh)]; k = 0
    for i in range(nh):
        for j in range(i, nh):
            M[i][j] = M[j][i] = seg[k] if i == j else seg[k] / 2.0; k += 1
    atoms.append(dict(atom=a + 1, species="Si", packed_as_written=seg, rho_ij=M))
txt = open(pwout, errors="replace").read()
rec = dict(schema="dev08-qe76-paw-rhoij-1", run="paw-si-gamma (same input as ../qe76-2026-12-01/inputs/paw-si-gamma.in; rerun 2026-12-01 with the output directory kept)",
           qe_version=re.search(r"Program PWSCF (v\.\S+)", txt).group(1),
           qe_total_energy_ry=float(re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+) Ry", txt, re.M)[-1]),
           source_file="<outdir>/paw-si-gamma.save/paw.txt", source_sha256=hashlib.sha256(raw.encode()).hexdigest(),
           upf="Si.pbe-n-kjpaw_psl.1.0.0.UPF", upf_sha256="8f630aadb55097e3b456a4a7c49b0aabafb5c4b8ef586ff15fe247f98361d39e", nspin=1,
           layout=("paw.txt holds nat blocks of nh(nh+1)/2 numbers (nh = 18 here); each block is the upper triangle i <= j, row by row, "
                   "in the channel order of 'channels' (projector by projector, m innermost). Inferred from the data, not from QE source."),
           m_order=("m follows the real-harmonic order documented for QE's projwfc.x (l=1: pz, px, py; l=2: dz2, dxz, dyz, dx2-y2, dxy). "
                    "Data check at the Td sites: the d diagonals with m = 1, 4 (E) are ~1e-12 and m = 2, 3, 5 (T2) are ~2.04."),
           off_diagonal=("packed off-diagonal entries are taken as 2 rho_ij (rho_ij in 'rho_ij' = written value / 2): with the written values the p-d entry "
                         "3.5202 is twice the Cauchy-Schwarz bound sqrt(rho_pp rho_dd) = 1.7601 of a positive semidefinite occupancy; halved it saturates the bound."),
           channels=chan, atoms=atoms)
json.dump(rec, open(out, "w"), indent=1)
print(out, nh, npk, rec["qe_total_energy_ry"])
