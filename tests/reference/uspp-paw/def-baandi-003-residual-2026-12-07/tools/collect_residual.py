#!/usr/bin/env python3
"""Collect the named DEF-BAANDI-003 residual-chase runs into runs.json and export their
inputs with machine paths replaced by placeholders.
usage: collect_residual.py RUNS_DIR EXPORT_DIR RUN [RUN ...]"""
import hashlib, json, os, re, subprocess, sys
runs, export, names = sys.argv[1], sys.argv[2], sys.argv[3:]
here = os.path.dirname(os.path.abspath(__file__))
REPL = [("/scr/mino/rustdft/qe76-uspp-paw/pseudo-psl", "<PSEUDO_PSL>"),
        ("/scr/mino/rustdft/qe76-uspp-paw/pseudo-gbrv", "<PSEUDO_GBRV>"),
        ("/scr/mino/def003/pseudo-regen", "<PSEUDO_REGEN>"),
        ("/scr/mino/oracles/qe-7.6/bin/pw.x", "<QE_PW>"), ("/scr/mino/def003", "<SCR>"), ("/home/mino", "<DEV08_HOME>")]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def scrub(s):
    for a, b in REPL: s = s.replace(a, b)
    return s
out = {}
os.makedirs(os.path.join(export, "inputs"), exist_ok=True)
for d in names:
    p = os.path.join(runs, d)
    rec = json.loads(subprocess.check_output(["python3", "-I", os.path.join(here, "parse.py"), p]).decode())
    rec["exit_code"] = int(open(os.path.join(p, "exit_code")).read().strip() or -1)
    tl = os.path.join(p, "time.log")
    if os.path.exists(tl):
        m = re.search(r'Command being timed: "(.*)"', open(tl).read())
        rec["command"] = scrub(m.group(1)) if m else None
    fn = "qe.in" if os.path.exists(os.path.join(p, "qe.in")) else "input.toml"
    ext = ".in" if fn == "qe.in" else ".toml"
    open(os.path.join(export, "inputs", d + ext), "w").write(scrub(open(os.path.join(p, fn)).read()))
    rec["input_file"] = "inputs/" + d + ext
    rec["input_sha256_as_run"] = sha(os.path.join(p, fn))
    out[d] = json.loads(scrub(json.dumps(rec)))
json.dump(out, open(os.path.join(export, "runs.json"), "w"), indent=1, sort_keys=True)
print(len(out), "runs")
