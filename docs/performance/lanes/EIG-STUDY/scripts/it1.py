import json, sys
r = json.load(open(sys.argv[1])); occ = int(sys.argv[2])
its = (r.get('reference_scf') or {}).get('iterations') or [h['reference_scf'] for h in r['convergence']['history']]
tot=0; tiny_occ=0; tiny_emp=0; n_emp=0; allcols=0
for mi,h in enumerate(its):
    if mi == 0: 
        for c in h['calls']: allcols += c['h_columns']
        continue
    for c in h.get('calls') or []:
        allcols += c['h_columns']
        thr=c['ethr_ha']; row=c['ritz_changes_ha'][0]
        for i,x in enumerate(row):
            tot+=1
            if i < occ:
                tiny_occ += x < thr/10
            else:
                n_emp += 1; tiny_emp += x < max(5*thr,5e-6)/10
print(f"maps>=2 it1 corrections {tot}; occupied-band tiny(<thr/10) {tiny_occ}; empty-band (index>={occ}) corrections {n_emp}, tiny(<empty_thr/10) {tiny_emp}; skippable share of all H cols <= {(tiny_occ+tiny_emp)/allcols:.1%}")
