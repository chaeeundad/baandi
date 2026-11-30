import json, sys
r = json.load(open(sys.argv[1])); rows = 2*r['basis']['n_plane_waves'] if 'basis' in r else None
n = r['bands']; nr = rows
its = [h['reference_scf'] for h in r['convergence']['history']]
seqs = [c['active_bands_per_iteration'] for h in its for c in h['calls']]
def model(cap_mult):
    cap = int(cap_mult*n); F = dict(border=0, restart=0, ret=0, corr=0, restarts=0, eig=0)
    for ap in seqs:
        m = n; contracted = False
        for j,u in enumerate(ap):
            if m + u > cap and m > n:
                F['restart'] += 2*2*nr*m*n; m = n; contracted = True; F['restarts']+=1
            if not contracted: F['corr'] += 2*2*nr*m*u
            contracted = False
            m += u
            F['border'] += 2*2*nr*m*u   # S and H borders (m) x u
            F['eig'] += m**3
            nxt = ap[j+1] if j+1 < len(ap) else 0
            if nxt and m + nxt > cap:
                F['restart'] += 2*2*nr*m*n; m = n; contracted = True; F['restarts']+=1
        F['ret'] += 2*2*nr*m*n
    return F
for cm in (2, 2.5, 3, 4):
    F = model(cm); tot = F['border']+F['restart']+F['ret']+F['corr']
    print(f"cap {cm}n: border {F['border']/1e9:7.1f} restart {F['restart']/1e9:7.1f} return {F['ret']/1e9:7.1f} corr {F['corr']/1e9:7.1f} GFLOP total {tot/1e9:7.1f}  restarts {F['restarts']}  sum m^3 {F['eig']/1e9:.2f}e9")
