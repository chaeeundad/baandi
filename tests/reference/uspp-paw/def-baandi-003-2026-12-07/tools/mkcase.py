#!/usr/bin/env python3
"""Make a QE or BAANDI input variant from a base input.
usage: mkcase.py {qe|baandi} BASE OUTDIR [--vscale s] [--ecutrho R] [--beta b]
       [--set KEY=VALUE ...]  (qe: namelist key lines appended/replaced; baandi: raw toml appended)
Lattice rows are scaled by s**(1/3) (volume scale s)."""
import argparse, os, re
p = argparse.ArgumentParser()
p.add_argument("code"); p.add_argument("base"); p.add_argument("outdir")
p.add_argument("--vscale", type=float, default=1.0)
p.add_argument("--ecutrho", type=float)
p.add_argument("--beta", type=float)
p.add_argument("--qe-set", action="append", default=[], help="NAMELIST:key=value")
p.add_argument("--toml-append", default="")
a = p.parse_args()
txt = open(a.base).read()
lin = a.vscale ** (1.0 / 3.0)
lines = txt.split("\n")
out = []
if a.code == "qe":
    in_cell = 0
    for ln in lines:
        if ln.strip().startswith("CELL_PARAMETERS"):
            in_cell = 3; out.append(ln); continue
        if in_cell:
            v = [float(x) * lin for x in ln.split()]
            out.append("  " + "  ".join("%.12f" % x for x in v)); in_cell -= 1; continue
        if a.ecutrho is not None and re.match(r"\s*ecutrho\s*=", ln):
            ln = "  ecutrho = %.4f," % a.ecutrho
        if a.beta is not None and re.match(r"\s*mixing_beta\s*=", ln):
            ln = "  mixing_beta = %s," % a.beta
        out.append(ln)
    txt = "\n".join(out)
    for s in a.qe_set:
        nl, kv = s.split(":", 1)
        key = kv.split("=")[0].strip()
        pat = re.compile(r"^\s*%s\s*=.*$" % re.escape(key), re.M)
        if pat.search(txt):
            txt = pat.sub("  %s," % kv, txt)
        else:
            txt = re.sub(r"(&%s\n)" % nl, r"\1  %s,\n" % kv, txt)
else:
    in_lat = False
    for ln in lines:
        if ln.startswith("lattice = ["):
            in_lat = True; out.append(ln); continue
        if in_lat:
            if ln.startswith("]"):
                in_lat = False; out.append(ln); continue
            v = [float(x) * lin for x in ln.strip().strip("[],").split(",")]
            out.append("  [" + ", ".join("%.12f" % x for x in v) + "],"); continue
        if a.ecutrho is not None and ln.startswith("ecutrho_ry"):
            ln = "ecutrho_ry = %.4f" % a.ecutrho
        out.append(ln)
    txt = "\n".join(out)
    if a.toml_append:
        txt = txt.rstrip("\n") + "\n\n" + a.toml_append.replace("\\n", "\n") + "\n"
os.makedirs(a.outdir, exist_ok=True)
fn = "qe.in" if a.code == "qe" else "input.toml"
open(os.path.join(a.outdir, fn), "w").write(txt)
print(os.path.join(a.outdir, fn))
