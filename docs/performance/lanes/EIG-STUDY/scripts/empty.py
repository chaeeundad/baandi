import json, sys
r = json.load(open(sys.argv[1])); occ = int(sys.argv[2])
its = (r.get('reference_scf') or {}).get('iterations') or [h['reference_scf'] for h in r['convergence']['history']]
tot_it=0; e_it=0; e_cols=0; tot_cols=0; first=0
for h in its:
    for c in h.get('calls') or []:
        if c.get('first_step_all_occupied'): first+=1; continue
        rc=c['ritz_changes_ha']; thr=c['ethr_ha']; ap=c['active_bands_per_iteration']
        tot_it+=len(ap); tot_cols+=sum(ap)
        # active set at iteration j (j>=1) = bands with change >= their threshold after iteration j-1
        for j in range(1,len(ap)):
            row=rc[j-1]
            act=[i for i,x in enumerate(row) if x >= (thr if i<occ else max(5*thr,5e-6))]
            if act and min(act) >= occ:
                e_it+=1; e_cols+=ap[j]
print(f"non-first calls: iterations {tot_it}, H cols {tot_cols}; iterations whose active set is ONLY empty bands: {e_it} ({e_it/tot_it:.1%}), their H cols {e_cols} ({e_cols/tot_cols:.1%}); skipped first-step calls {first}")
