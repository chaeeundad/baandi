# absum.py <runs dir>: A/B table per case: wall per run, median [min-max], maps, energy bits, density sha
import hashlib, json, os, re, sys, statistics, collections
root = sys.argv[1]
rows = collections.defaultdict(list)
for tag in sorted(os.listdir(root)):
    m = re.match(r"ab-(\w+)-r(\d)", tag)
    if not m: continue
    arm, rep = m.groups()
    for case in sorted(os.listdir(os.path.join(root, tag))):
        d = os.path.join(root, tag, case)
        if not os.path.isdir(d): continue
        pj = os.path.join(d, "out", "progress.jsonl")
        if not os.path.exists(pj): rows[(case, arm)].append(None); continue
        wall = None; maps = 0
        for l in open(pj):
            ev = json.loads(l)
            if ev.get("event") == "end": wall = ev["elapsed_s"]
            if ev.get("event") == "scf_map": maps += 1
        out = open(os.path.join(d, "stdout")).read()
        e = (re.findall(r"total: (-?[0-9.]+) Ha", out) or re.findall(r" F=(\S+) Ha", out) or ["?"])[-1]
        sha = hashlib.sha256(open(os.path.join(d, "out", "density.bin"), "rb").read()).hexdigest()[:12]
        r = json.load(open(os.path.join(d, "out", "results.json")))
        hist = hashlib.sha256(json.dumps([r.get("eigenvalues"), r.get("energies"), r.get("bands")], sort_keys=True).encode()).hexdigest()[:10]
        rows[(case, arm)].append((wall, maps, e, sha, hist))
cases = sorted({c for c, _ in rows})
for c in cases:
    a = rows[(c, "direct")]; b = rows[(c, "polarized")]
    def med(x):
        w = [r[0] for r in x if r]; return statistics.median(w), min(w), max(w), len(w)
    ma, mb = med(a), med(b)
    ident = {(r[1], r[2], r[3], r[4]) for r in a + b if r}
    print(f"{c}: direct {ma[0]:.2f} [{ma[1]:.2f}-{ma[2]:.2f}] n={ma[3]}  polarized {mb[0]:.2f} [{mb[1]:.2f}-{mb[2]:.2f}] n={mb[3]}  ratio {mb[0]/ma[0]:.3f}  "
          f"identical(maps,E,density,history)={'yes' if len(ident)==1 else 'NO'} {sorted(ident)[0] if len(ident)==1 else sorted(ident)}")
