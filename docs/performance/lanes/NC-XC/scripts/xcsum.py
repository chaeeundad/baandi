# xcsum.py <runs dir> : per run: wall, maps, XC calls, sum tx/tc (max over ranks), share of wall,
# per-point times, decade bins (full mode), identity counts (full mode)
import json, os, re, sys, collections
root = sys.argv[1]
for tag in sorted(os.listdir(root)):
    td = os.path.join(root, tag)
    if not os.path.isdir(td): continue
    for case in sorted(os.listdir(td)):
        d = os.path.join(td, case)
        if not os.path.isdir(d): continue
        out = open(os.path.join(d, "stdout")).read()
        err = open(os.path.join(d, "stderr")).read()
        wall = None
        pj = os.path.join(d, "out", "progress.jsonl")
        if os.path.exists(pj):
            for l in open(pj):
                ev = json.loads(l)
                if ev.get("event") == "end": wall = ev["elapsed_s"]
        if wall is None:
            m = re.search(r"Total wall: ([0-9.]+) s", out); wall = float(m.group(1)) if m else None
        m = re.findall(r"total: (-?[0-9.]+) Ha", out) or re.findall(r" F=(\S+) Ha", out); e = m[-1] if m else None
        per = collections.defaultdict(lambda: [0, 0, 0, 0])
        for pid, site, np_, tx, tc in re.findall(r"^NCXC pid=(\d+) site=(\w+) np=(\d+) tx_ns=(\d+) tc_ns=(\d+)", err, re.M):
            p = per[pid]; p[0] += 1; p[1] += int(np_); p[2] += int(tx); p[3] += int(tc)
        if not per:
            print(tag, case, "wall", wall, "no probe"); continue
        calls = max(p[0] for p in per.values()); pts = sum(p[1] for p in per.values())
        tx = max(p[2] for p in per.values()) / 1e9; tc = max(p[3] for p in per.values()) / 1e9
        sx = sum(p[2] for p in per.values()) / 1e9; sc = sum(p[3] for p in per.values()) / 1e9
        share = (tx + tc) / wall * 100 if wall else float("nan")
        print(f"{tag} {case} ranks={len(per)} wall={wall} E={e} calls={calls} pts_total={pts} "
              f"maxrank tx={tx:.2f}s tc={tc:.2f}s share(x+c)={share:.1f}% share(c)={tc/wall*100:.1f}% "
              f"per-pt x={sx/pts*1e9:.0f}ns c={sc/pts*1e9:.0f}ns")
        bins = collections.defaultdict(lambda: [0, 0.0, 0.0]); zeros = 0; nb = 0
        for line in re.findall(r"^NCXCBIN .*$", err, re.M):
            nb += 1
            zeros += int(re.search(r"zeros=(\d+)", line).group(1))
            for dec, cnt, cu, cp in re.findall(r"\[1e(-?\d+):(\d+) cu=(\d+)ns cp=(\d+)ns\]", line):
                b = bins[int(dec)]; b[0] += int(cnt); b[1] += int(cnt) * int(cu); b[2] += int(cnt) * int(cp)
        if bins:
            tot = sum(b[0] for b in bins.values()) + zeros
            slow = sum(b[0] for k, b in bins.items() if b[1] / b[0] > 800)
            print(f"   bins (n decade: fraction, unpol ns/pt, pol ns/pt); zeros {zeros/tot*100:.1f}%; slow(>800ns) fraction {slow/tot*100:.1f}%")
            print("   " + " ".join(f"1e{k}:{b[0]/tot*100:.1f}%/{b[1]/b[0]:.0f}/{b[2]/b[0]:.0f}" for k, b in sorted(bins.items())))
        cmp_ = re.findall(r"^NCXCCMP .* f=(\w) np=(\d+) unpol_ns=(\d+) pol_ns=(\d+) diff_exc=(\d+) diff_vrho=(\d+) diff_vsigma=(\d+) maxrel_exc=(\S+)", err, re.M)
        if cmp_:
            for f in "CX":
                rows = [r for r in cmp_ if r[0] == f]
                n = sum(int(r[1]) for r in rows); tu = sum(int(r[2]) for r in rows); tp = sum(int(r[3]) for r in rows)
                de = sum(int(r[4]) for r in rows); dv = sum(int(r[5]) for r in rows); ds = sum(int(r[6]) for r in rows)
                mr = max(float(r[7]) for r in rows)
                print(f"   {f}: points {n} in {len(rows)} calls: unpol {tu/n:.0f} ns/pt, pol-equal {tp/n:.0f} ns/pt; differing bits exc {de} vrho {dv} vsigma {ds}; max rel exc {mr:.1e}")
