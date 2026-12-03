from pathlib import Path
import json,re,sys
p=Path(sys.argv[1]); rows=[]
for name,n,reason in [(f"{kind}{n}",n,reason) for kind,reason in [('prep','preparation'),('publish','output publication'),('mismatch','differs between ranks')] for n in (2,4)]+[("no-bands",2,"explicit scf.nbands"),("forces",2,"requires fixed-geometry"),("nonconverged",2,"converge"),("policy",2,"CES configuration")]:
 code=int((p/f'{name}.exit').read_text()); log=(p/f'{name}.log').read_text()
 seen=[bool(re.search(r'\[1,'+str(r)+r'\]<stderr>:.*error:',log)) for r in range(n)]
 passed=code not in (0,124,137) and all(seen) and reason in log
 rows.append(dict(case=name,ranks=n,exit_code=code,all_ranks_reported=all(seen),expected_reason=reason,reason_seen=reason in log,pass_gate=passed))
print(json.dumps(rows,indent=2)); (p/'failures.json').write_text(json.dumps(rows,indent=2)+'\n')
sys.exit(0 if all(r['pass_gate'] for r in rows) else 5)
