# stats.py < summary2 lines: group by (arm = tag without -rN, case): median/min/max of wall, scf, one-centre seconds; identity of E bits/dens/eig/maps
import re, sys, statistics as st
groups = {}
for line in sys.stdin:
    m = re.match(r"(\S+) (\S+) wall=(\S+) tables=(\S+) scf=(\S+) maps=(\d+) conv=(\S+) E=(\S+) bits=(\S+) dens=(\S+) eig=(\S+) \| (.*)", line.strip())
    if not m: continue
    tag, case, wall, tables, scf, maps, conv, e, bits, dens, eig, rest = m.groups()
    arm = re.sub(r"-r\d+", "", tag)
    st_ = dict((k, (float(a), float(b), int(c))) for k, a, b, c in re.findall(r"(\w+)=([0-9.]+)/([0-9.]+)s,(\d+)", rest))
    oc = st_.get("one_centre", (0, 0, 0)); oe = st_.get("one_centre_energy", (0, 0, 0))
    groups.setdefault((arm, case), []).append(dict(wall=float(wall), tables=float(tables), scf=float(scf), maps=int(maps), conv=conv,
        ident=(bits, dens, eig, maps, conv), ocmax=oc[0] + oe[0], ocsum=oc[1] + oe[1], ncalls=(oc[2], oe[2]), xc=st_.get("xc_call", (0, 0, 0))))
def fmt(v): return f"{st.median(v):.2f} [{min(v):.2f}-{max(v):.2f}]"
print("arm | case | n | wall median [min-max] | init(tables+curvature) | SCF phase | one-centre max-rank s | one-centre sum-ranks s | evaluations (full, energy) max-rank | maps | identity")
for (arm, case), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
    ids = {r["ident"] for r in rs}
    print(f"{arm} | {case} | {len(rs)} | {fmt([r['wall'] for r in rs])} | {fmt([r['tables'] for r in rs])} | {fmt([r['scf'] for r in rs])} | {fmt([r['ocmax'] for r in rs])} | {fmt([r['ocsum'] for r in rs])} | {rs[0]['ncalls']} | {rs[0]['maps']} | {'same in all runs' if len(ids)==1 else 'DIFFERS'} E={rs[0]['ident'][0]} dens={rs[0]['ident'][1]} eig={rs[0]['ident'][2]}")
