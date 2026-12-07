#!/usr/bin/env python3
"""Collect every DEF-BAANDI-003 run under runs/ into summary-runs.json and export
inputs with machine paths placeholdered. usage: collect.py RUNS_DIR EXPORT_DIR"""
import json, os, re, subprocess, sys, hashlib
runs, export = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
REPL = [("/scr/mino/rustdft/qe76-uspp-paw/pseudo-psl", "<PSEUDO_PSL>"),
        ("/scr/mino/rustdft/qe76-uspp-paw/pseudo-gbrv", "<PSEUDO_GBRV>"),
        ("/scr/mino/def003/pseudo-regen", "<PSEUDO_REGEN>")]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
out = {}
os.makedirs(os.path.join(export, "inputs"), exist_ok=True)
for d in sorted(os.listdir(runs)):
    p = os.path.join(runs, d)
    if not os.path.isdir(p) or not os.path.exists(os.path.join(p, "exit_code")):
        continue
    rec = json.loads(subprocess.check_output(["python3", "-I", os.path.join(here, "parse.py"), p]).decode())
    rec["exit_code"] = int(open(os.path.join(p, "exit_code")).read().strip() or -1)
    tl = os.path.join(p, "time.log")
    if os.path.exists(tl):
        t = open(tl).read()
        m = re.search(r'Command being timed: "(.*)"', t); rec["command"] = m.group(1) if m else None
        m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", t); rec["wall_clock"] = m.group(1) if m else None
    fn = "qe.in" if os.path.exists(os.path.join(p, "qe.in")) else "input.toml"
    txt = open(os.path.join(p, fn)).read()
    for a, b in REPL: txt = txt.replace(a, b)
    ext = ".in" if fn == "qe.in" else ".toml"
    open(os.path.join(export, "inputs", d + ext), "w").write(txt)
    rec["input_file"] = "inputs/" + d + ext
    rec["input_sha256_as_run"] = sha(os.path.join(p, fn))
    out[d] = rec
json.dump(out, open(os.path.join(export, "summary-runs.json"), "w"), indent=1, sort_keys=True)
print(len(out), "runs")
