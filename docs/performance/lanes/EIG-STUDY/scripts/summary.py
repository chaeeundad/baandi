import json, sys, collections
out = {}
cases = {'si8':16,'si64':128,'si128':256,'sik444':4,'gete':15,'au':10,'au4':38}
for c,occ in cases.items():
    r = json.load(open(f"{sys.argv[1]}/{c}/results/results.json"))
    rs_top = r.get('reference_scf') or {}
    its = rs_top.get('iterations') or [h['reference_scf'] for h in r['convergence']['history']]
    stage = collections.Counter(); hc=0; it1=0; calls=0; iters=0; tail=0; empty_only=0; n_solved=None; nk=set()
    per_map=[]
    for mi,h in enumerate(its):
        mh=0
        for cl in h.get('calls') or []:
            calls+=1; ap=cl['active_bands_per_iteration']; iters+=len(ap); tail+=max(0,len(ap)-2)
            n_solved = len(cl['ritz_changes_ha'][0]) if cl.get('ritz_changes_ha') else n_solved
            nk.add((cl.get('spin_index',0), cl.get('k_index',0)))
            mh+=cl['h_columns']
            if mi>0: it1+=ap[0]
            for k,v in ((cl.get('inner_clocks') or {}).get('stage_s') or {}).items(): stage[k]+=v
            thr=cl['ethr_ha']; rc=cl.get('ritz_changes_ha') or []
            if not cl.get('first_step_all_occupied'):
                for j in range(1,len(ap)):
                    act=[i for i,x in enumerate(rc[j-1]) if x >= (thr if i<occ else max(5*thr,5e-6))]
                    if act and min(act)>=occ: empty_only+=1
        per_map.append(dict(map=h.get('iteration'), ethr_ry=h.get('ethr_ry'), h_columns=mh))
        hc+=mh
    w = collections.Counter()
    for h in its:
        for k,v in (h.get('wall_s') or {}).items():
            if isinstance(v,(int,float)): w[k]+=v
    ver = r.get('verification') or {}
    t = r.get('timings') or {}
    E = (r.get('energies') or {}).get('total',{}).get('ha') if 'energies' in r and 'total' in r['energies'] else None
    out[c] = dict(maps=len(its), solve_calls=calls, davidson_iterations=iters, iterations_beyond_second=tail,
        empty_only_iterations=empty_only, solved_columns_per_call=n_solved, k_spin_points=len(nk),
        h_columns_ordinary=hc, map1_h_columns=per_map[0]['h_columns'], first_iteration_columns_maps_ge2=it1,
        verification_attempts=len(ver.get('attempts') or []), verification_s=ver.get('wall_s'),
        inner_stage_s_ordinary={k:round(v,4) for k,v in stage.items()}, map_wall_s={k:round(v,4) for k,v in w.items()},
        engine_total_s=t.get('engine_total_s'), engine_setup_s=t.get('engine_setup_s', t.get('setup_s')),
        energy_ha=E, per_map=per_map, kept_hx=rs_top.get('kept_hx'))
print(json.dumps(out, indent=1))
