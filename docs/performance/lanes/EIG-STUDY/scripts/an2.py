import json, sys, collections
r = json.load(open(sys.argv[1]))
rs_top = r.get('reference_scf') or {}
its = rs_top.get('iterations')
if not its:
    its = [h['reference_scf'] for h in r['convergence']['history']]
ds = ((r.get('convergence') or {}).get('work') or {}).get('davidson_stages') or (r.get('work') or {}).get('davidson_stages') or {}
print("bands", r.get('bands'), "maps", len(its))
tot = collections.Counter(); stage_tot = collections.Counter()
g = collections.Counter()
print("map ethr_ry calls dav_it hcols(sum) it1cols tailcols restarts maxorder solve_s map_s | it1 conv<thr conv<thr/10")
calls_all=[]
for h in its:
    calls = h.get('calls') or []
    w = h.get('wall_s') or {}
    dav = sum(c.get('davidson_iterations',0) for c in calls); hc = sum(c.get('h_columns',0) for c in calls)
    rst = sum(c.get('restarts',0) for c in calls)
    orders = [o for c in calls for o in (c.get('reduced_problem_orders') or [])]
    it1=0; it1c=0; it1t=0; tail=0; solvecols=0
    for c in calls:
        calls_all.append(c)
        thr = c.get('ethr_ha')
        ap = c.get('active_bands_per_iteration') or []
        solvecols += sum(ap)
        if ap: it1 += ap[0]
        tail += sum(ap[2:])
        g['iters'] += len(ap); g['iters_small'] += sum(1 for a in ap if a <= 4)
        g['iters_tail'] += max(0, len(ap)-2)
        rc = c.get('ritz_changes_ha') or []
        if rc:
            it1c += sum(1 for x in rc[0] if x < thr); it1t += sum(1 for x in rc[0] if x < thr/10)
        for k,v in ((c.get('inner_clocks') or {}).get('stage_s') or {}).items():
            stage_tot[k]+=v
        g['setup_cols'] += c.get('h_columns',0) - sum(ap)
    g['it1']+=it1; g['it1c']+=it1c; g['it1t']+=it1t; g['tail']+=tail; g['hc']+=hc; g['solvecols']+=solvecols
    for k,v in w.items():
        if isinstance(v,(int,float)): tot[k]+=v
    print(f"{h.get('iteration'):3} {h.get('ethr_ry',0):.2e} {len(calls):3d} {dav:4d} {hc:6d} {it1:6d} {tail:5d} {rst:3d} {max(orders) if orders else 0:4d} {w.get('solve',0):7.3f} {w.get('map',0):7.3f} | {it1} {it1c} {it1t}")
print("sum wall_s:", {k: round(v,3) for k,v in tot.items()})
print("inner stage sum (ordinary maps):", {k: round(v,3) for k,v in stage_tot.items()}, "total", round(sum(stage_tot.values()),3))
print("counts:", dict(g))
if ds:
    print("stage_s (all solves incl verification):", json.dumps({k: round(v,3) for k,v in (ds.get('stage_s') or {}).items()}))
    ah = (ds.get('apply_h') or {}).get('solves') or []
    agg = collections.Counter(); cols=0; ncall=0
    for s in ah:
        cols+=s.get('columns',0); ncall+=s.get('calls',0)
        for k,v in (s.get('stage_s') or {}).items(): agg[k]+=v
        f = s.get('fft') or {}
        for k in ('forward_s','inverse_s','potential_multiply_s'):
            agg['fft.'+k]+=f.get(k,0) or 0
    print("apply_h: calls", ncall, "columns", cols, {k: round(v,3) for k,v in agg.items()})
    wk = (ds.get('work') or {}).get('max') or {}
    for k,v in wk.items():
        if v.get('seconds',0) > 0.001:
            print(f"  {k:14s} {v['seconds']:8.3f}s calls {v['calls']:6d} gflop {v['gemm_flops']/1e9:8.2f} rate {v.get('nominal_gflop_s') or 0:6.1f}")
ver = r.get('verification') or {}
for a in ver.get('attempts') or []:
    print("verify attempt it", a.get('iteration'), "dav", a.get('davidson_iterations'), "hcols", a.get('h_columns'), "wall", round(a.get('wall_s',0) or 0,3), "passed", a.get('passed'))
print("timings:", json.dumps(r.get('timings'))[:800])
print("kept_hx:", rs_top.get('kept_hx'))
