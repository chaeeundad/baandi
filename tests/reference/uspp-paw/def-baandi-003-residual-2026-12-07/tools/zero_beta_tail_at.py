"""DEF-BAANDI-003 diagnostic: copy a UPF v2 file and set every PP_BETA sample at
0-based mesh index >= N to zero (all other data unchanged).
usage: zero_beta_tail_at.py IN.UPF OUT.UPF N"""
import re,sys
t=open(sys.argv[1]).read()
def fix(m):
    attrs, body = m.group(2), m.group(3)
    ci=int(sys.argv[3])
    v=body.split()
    out=[x if i<ci else "0.000000000000000E+000" for i,x in enumerate(v)]
    return "<PP_BETA.%s%s>\n%s\n</PP_BETA.%s>"%(m.group(1),attrs,"\n".join(" ".join(out[i:i+4]) for i in range(0,len(out),4)),m.group(1))
t2,k=re.subn(r"<PP_BETA\.(\d+)([^>]*)>(.*?)</PP_BETA\.\1>",fix,t,flags=re.S)
open(sys.argv[2],"w").write(t2); print(k)
