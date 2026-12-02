# summary2.py <runs dir> [tag-prefix]: per run: wall, tables, scf wall, maps, PAW stage sums, energy, density sha
import hashlib, json, os, re, sys
root = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else ""
for tag in sorted(os.listdir(root)):
    if not tag.startswith(pre): continue
    for case in sorted(os.listdir(os.path.join(root, tag))):
        d = os.path.join(root, tag, case)
        if not os.path.isdir(d): continue
        rp = os.path.join(d, "out", "results.json")
        if not os.path.exists(rp):
            print(tag, case, "NO RESULTS"); continue
        rtxt = open(rp).read(); txt = open(os.path.join(d, "stdout")).read()
        r = json.loads(rtxt)
        m = re.search(r"Total wall: ([0-9.]+) s", txt)
        wall = float(m.group(1)) if m else None
        m = re.search(r'uspp_augmentation_tables": ([0-9.]+)', rtxt); tables = float(m.group(1)) if m else None
        prog = [json.loads(l) for l in open(os.path.join(d, "out", "progress.jsonl"))]
        maps = sum(1 for e in prog if e.get("event") == "scf_map")
        ph = {e.get("phase"): e["elapsed_s"] for e in prog if e.get("event") == "phase"}
        end = [e["elapsed_s"] for e in prog if e.get("event") == "end"]
        scf = (ph.get("post-scf", 0) - ph.get("scf", 0)) if "scf" in ph else None
        if wall is None and end: wall = end[0]
        m = re.search(r"\n  fine         \| (.*)", txt)
        paw = m.group(1) if m else "-"
        def num(x): return re.findall(r"([a-z_]+) ([0-9.]+) \[([0-9.]+)\] ([0-9.]+) s, (\d+) \[(\d+)\] (\d+)", x)
        stages = {k: (float(mx), float(sm), int(c)) for k, mx, mn, sm, c, cmn, csum in num(paw)}
        e = r.get("energies", {}).get("total", {}).get("ha") if isinstance(r.get("energies"), dict) else None
        if e is None:
            m = re.findall(r"total: (-?[0-9.]+) Ha", txt); e = m[-1] if m else None
        ebits = (float(e).hex() if e is not None else "?")
        dens = os.path.join(d, "out", "density.bin")
        sha = hashlib.sha256(open(dens, "rb").read()).hexdigest()[:12] if os.path.exists(dens) else "-"
        blines = sorted(set(l for l in txt.splitlines() if re.match(r"\s*band \d+:", l)))
        if blines:
            bands = hashlib.sha256("\n".join(blines).encode()).hexdigest()[:12] + f"/{len(blines)}"
        else:
            bands = "bd" + hashlib.sha256(json.dumps(r.get("band_data"), sort_keys=True).encode()).hexdigest()[:10]
        conv = r.get("convergence", {}).get("converged") if isinstance(r.get("convergence"), dict) else None
        st = " ".join(f"{k}={v[0]:.2f}/{v[1]:.2f}s,{v[2]}" for k, v in stages.items())
        print(f"{tag} {case} wall={wall} tables={tables if tables is not None else 0} scf={scf and round(scf,2)} maps={maps} conv={conv} E={e} bits={ebits} dens={sha} eig={bands} | {st}")
