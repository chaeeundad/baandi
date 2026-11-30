import json, sys
r = json.load(open(sys.argv[1]))
its = (r.get('reference_scf') or {}).get('iterations') or [h['reference_scf'] for h in r['convergence']['history']]
rows=[]
for h in its:
    for c in h.get('calls') or []:
        ic=(c.get('inner_clocks') or {})
        t=ic.get('total_s') or sum((ic.get('stage_s') or {}).values())
        ap=c['active_bands_per_iteration']
        st=ic.get('stage_s') or {}
        nonh = t - st.get('apply_h',0)
        rows.append((c['h_columns'], len(ap), c['restarts'], t, nonh, st.get('apply_h',0), ap))
# least squares t = a*h + b*it + c*restart (numpy-free 3x3 normal equations)
def lsq(X,y):
    n=len(X[0]); A=[[sum(x[i]*x[j] for x in X) for j in range(n)] for i in range(n)]; b=[sum(x[i]*yy for x,yy in zip(X,y)) for i in range(n)]
    # gaussian elimination
    M=[A[i]+[b[i]] for i in range(n)]
    for i in range(n):
        p=max(range(i,n),key=lambda k:abs(M[k][i])); M[i],M[p]=M[p],M[i]
        for k in range(n):
            if k!=i:
                f=M[k][i]/M[i][i]; M[k]=[a-f*bb for a,bb in zip(M[k],M[i])]
    return [M[i][n]/M[i][i] for i in range(n)]
X=[(h,it,rs) for h,it,rs,t,nonh,ah,ap in rows]
co=lsq(X,[t for *_,t,nonh,ah,ap in rows]); print("total: per H col %.2e s, per iteration %.2e s, per restart %.2e s"%tuple(co))
co2=lsq(X,[nonh for *_,t,nonh,ah,ap in rows]); print("non-H: per H col %.2e s, per iteration %.2e s, per restart %.2e s"%tuple(co2))
tail_it=sum(max(0,len(ap)-2) for *_,ap in rows); tail_cols=sum(sum(ap[2:]) for *_,ap in rows)
tot=sum(t for *_,t,nonh,ah,ap in rows)
print("calls",len(rows),"sum inner",round(tot,3),"tail iterations",tail_it,"tail cols",tail_cols,
      "est tail cost s", round(tail_it*co[1]+tail_cols*co[0],3), "share", round((tail_it*co[1]+tail_cols*co[0])/tot,3))
