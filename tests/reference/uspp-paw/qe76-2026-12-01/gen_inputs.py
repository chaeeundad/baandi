# Input generator for this record (dev08, 2026-12-01). Writes inputs/<name>.in.tmpl with OUTDIR/PSEUDODIR and NR* placeholders and plan.json;
# NR* are filled with the grids QE chose in a first pass (see README). The committed inputs/ already carry the final grids.
import math,json,os
A=1/0.529177210903  # Angstrom -> bohr (CODATA 2018)
def fcc(a): return [[0,a/2,a/2],[a/2,0,a/2],[a/2,a/2,0]]
def bcc(a): return [[-a/2,a/2,a/2],[a/2,-a/2,a/2],[a/2,a/2,-a/2]]
def wz(a,c): return [[a,0,0],[-a/2,a*math.sqrt(3)/2,0],[0,0,c]]
asi=10.2612128567
# Si(001) 1x1 slab: tetragonal in-plane a/sqrt2, 8 layers spaced a/4, ~ 8 layers of vacuum
nl=8; vac=8; slab_c=(nl+vac)*asi/4; slab_ab=asi/math.sqrt(2)
slab_pos=[]
for i in range(nl):
    x,y=[(0,0),(0.5,0),(0.5,0.5),(0,0.5)][i%4]
    slab_pos.append(("Si",[x,y,i*(asi/4)/slab_c]))
skew=[[0.0,0.5*asi,0.5*asi],[0.52*asi,0.03*asi,0.49*asi],[0.47*asi,0.53*asi,0.04*asi]]
u=0.377
S={ # name: (lattice, positions, kmesh, metal, nspin)
 "si":(fcc(asi),[("Si",[0,0,0]),("Si",[.25,.25,.25])],[4,4,4],False),
 "mgo":(fcc(4.212*A),[("Mg",[0,0,0]),("O",[.5,.5,.5])],[4,4,4],False),
 "gan":(wz(3.189*A,5.185*A),[("Ga",[1/3,2/3,0]),("Ga",[2/3,1/3,.5]),("N",[1/3,2/3,u]),("N",[2/3,1/3,.5+u])],[4,4,3],False),
 "al":(fcc(4.04*A),[("Al",[0,0,0])],[8,8,8],True),
 "cu":(fcc(3.61*A),[("Cu",[0,0,0])],[8,8,8],True),
 "si-skew":(skew,[("Si",[0,0,0]),("Si",[.25,.26,.24])],[3,3,3],False),
 "si-slab":([[slab_ab,0,0],[0,slab_ab,0],[0,0,slab_c]],slab_pos,[4,4,1],True),
 "fe":(bcc(2.83*A),[("Fe",[0,0,0])],[8,8,8],True),
 "ni":(fcc(3.52*A),[("Ni",[0,0,0])],[8,8,8],True),
}
G={"Si":"si_pbe_v1.uspp.F.UPF","Mg":"mg_pbe_v1.4.uspp.F.UPF","O":"o_pbe_v1.2.uspp.F.UPF","Ga":"ga_pbe_v1.4.uspp.F.UPF","N":"n_pbe_v1.2.uspp.F.UPF","Al":"al_pbe_v1.uspp.F.UPF","Cu":"cu_pbe_v1.2.uspp.F.UPF","Ni":"ni_pbe_v1.4.uspp.F.UPF"}
P={e:f"{e}.pbe-{s}-kjpaw_psl.1.0.0.UPF" for e,s in [("Si","n"),("Mg","spnl"),("O","n"),("Fe","spn"),("Ni","spn"),("Cu","spn"),("Ga","dn"),("N","n")]}
ZG={"Si":4,"Mg":10,"O":6,"Ga":19,"N":5,"Al":3,"Cu":19,"Ni":18}
ZP={"Si":4,"Mg":10,"O":6,"Fe":16,"Ni":18,"Cu":19,"Ga":13,"N":5}
# (tag, system, class, ecutwfc, rho factor)
runs=[(f"uspp-{s}",s,"uspp",40,8) for s in ["si","mgo","gan","al","cu","si-skew","si-slab"]]+[("uspp-si-4x","si","uspp",40,4),("uspp-ni","ni","uspp",40,8)]
runs+=[("paw-si","si","paw",45,8),("paw-mgo","mgo","paw",60,8),("paw-fe","fe","paw",75,8)]  # paw-ni (PSlibrary 1.0.0 Ni spn PAW) excluded 2026-12-01: no SCF convergence, see README
plan=[]
for tag,s,cl,ew,rf in runs:
    lat,pos,km,metal=S[s]; spin=s in("fe","ni")
    D=G if cl=="uspp" else P; Z=ZG if cl=="uspp" else ZP
    sp=sorted({e for e,_ in pos}); ne=sum(Z[e] for e,_ in pos)
    nb=ne//2+4 if not metal else math.ceil(1.2*ne/2)+4
    for kt,k in [("gamma",[1,1,1]),("k"+"".join(map(str,km)),km)]:
        name=f"{tag}-{kt}"
        sysl=[f"  ibrav = 0",f"  nat = {len(pos)}",f"  ntyp = {len(sp)}",f"  ecutwfc = {ew}",f"  ecutrho = {ew*rf}",f"  nbnd = {nb}",
              "  nosym = .true.","  noinv = .true.","  nr1 = NR1, nr2 = NR2, nr3 = NR3"]
        if rf>4: sysl.append("  nr1s = NR1S, nr2s = NR2S, nr3s = NR3S")
        if metal: sysl+= ["  occupations = 'smearing'","  smearing = 'fd'","  degauss = 0.01"]
        if spin: sysl+=["  nspin = 2"]+[f"  starting_magnetization({i+1}) = 0.4" for i in range(len(sp))]
        mixx = "  mixing_mode = 'local-TF'\n  mixing_ndim = 12\n" if spin else ""
        t=f"""&CONTROL
  calculation = 'scf'
  prefix = '{name}'
  outdir = 'OUTDIR'
  pseudo_dir = 'PSEUDODIR'
  verbosity = 'high'
  disk_io = 'low'
/
&SYSTEM
""" + "\n".join(sysl) + f"""
/
&ELECTRONS
  conv_thr = 1.0d-12
  electron_maxstep = {600 if spin else 300}
  mixing_beta = {0.3 if metal else 0.5}
{mixx}/
ATOMIC_SPECIES
""" + "".join(f"  {e} 1.0 {D[e]}\n" for e in sp) + "CELL_PARAMETERS bohr\n" + "".join("  "+" ".join(f"{x:.12f}" for x in v)+"\n" for v in lat) \
 + "ATOMIC_POSITIONS crystal\n" + "".join(f"  {e} "+" ".join(f"{x:.12f}" for x in p)+"\n" for e,p in pos) + f"K_POINTS automatic\n  {k[0]} {k[1]} {k[2]} 0 0 0\n"
        open(f"inputs/{name}.in.tmpl","w").write(t)
        plan.append(dict(name=name,cls=cl,system=s,ecutwfc_ry=ew,ecutrho_ry=ew*rf,kmesh=k,metal=metal,nspin=2 if spin else 1,nbnd=nb,nelec=ne,
                         pseudos={e:D[e] for e in sp},natoms=len(pos)))
json.dump(plan,open("plan.json","w"),indent=1)
print(len(plan),"runs")
