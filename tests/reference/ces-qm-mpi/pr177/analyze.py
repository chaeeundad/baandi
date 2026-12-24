"""Independent cube, LAMMPS dump and ledger reader for the fixed-frame fixture."""
from pathlib import Path
import json,math,itertools,sys,re
p=Path(sys.argv[1]);N=12;L=6.;alpha=1.693;conv=.529177210903/627.5094740631
load=lambda f:json.loads(f.read_text())
def cube(f):
 l=f.read_text().splitlines();n=abs(int(l[2].split()[0]));dims=[abs(int(x.split()[0])) for x in l[3:6]];assert dims==[N]*3
 vals=[float(x) for row in l[6+n:] for x in row.split()];assert len(vals)==N**3 and all(math.isfinite(v) for v in vals)
 return l[2:6+n],vals
idx=lambda a,b,c:((a%N)*N+b%N)*N+c%N
def efield(phi):
 out=[[],[],[]]
 for xyz in itertools.product(range(N),repeat=3):
  for k in range(3):
   a=list(xyz);b=list(xyz);a[k]+=1;b[k]-=1;out[k].append(-(phi[idx(*a)]-phi[idx(*b)])/(2*L/N))
 return out
def sample(field,frac):
 u=[(v%1)*N for v in frac];base=[math.floor(v) for v in u];t=[v-b for v,b in zip(u,base)]
 return math.fsum(field[idx(*(base[k]+bits[k] for k in range(3)))]*math.prod(t[k] if bits[k] else 1-t[k] for k in range(3)) for bits in itertools.product((0,1),repeat=3))
def dump(f):
 l=f.read_text().splitlines();i=0;frames=[]
 while i<len(l):
  assert l[i]=='ITEM: TIMESTEP';step=int(l[i+1]);assert l[i+2]=='ITEM: NUMBER OF ATOMS';n=int(l[i+3]);assert n==2
  assert l[i+8].startswith('ITEM: ATOMS id type xs ys zs fx fy fz');rows=[list(map(float,x.split())) for x in l[i+9:i+9+n]]
  if step==2:frames.append(sorted(rows,key=lambda x:x[0]))
  i+=9+n
 assert len(frames)==2,(f,len(frames));return frames
launches=load(p/'launches.json')
assert len(launches)==8 and len({x['hashes']['He.xml'] for x in launches})==1 and len({x['hashes']['solvent.in'] for x in launches})==1
cases={};identity=[]
for launch in launches:
 d=p/launch['case'];assert launch['exit_code']==0 and int((d/'run.exit').read_text())==0
 r=load(d/'out/results.json');assert len(r['history'])==2 and not r['converged'];frames=dump(d/'mm-forces.dump');fixed=None;inds=[]
 for it,h in enumerate(r['history']):
  q=load(d/f'out/iter_{it:02}/qm/results.json');assert q['bands']==5 and q['verified'] and (q.get('converged') or q.get('convergence',{}).get('converged'))
  assert h['qm_forces_ha_bohr'] is None
  for atom in frames[it]:
   pos=atom[2:5]
   if fixed is None:fixed={a[0]:a[2:5] for a in frames[it]}
   assert pos==fixed[atom[0]],'MM frame moved'
  head,phi=cube(d/f'out/iter_{it:02}/qm/electrostatic_potential.cube');hr,rho=cube(d/f'out/iter_{it:02}/mm/rho_mm.cube');assert head[1:4]==hr[1:4] and head[0].split()[1:4]==hr[0].split()[1:4]
  ef=efield(phi);u=-.5*alpha*sum(sum(sample(e,a[2:5])**2 for e in ef) for a in frames[it]);u_obs=h['e_mm_grid_ha'];assert abs(u-u_obs)<1e-13
  assert abs(h['e_mm_pure_ha'])<1e-13 and h['e_disp_qm_mm_ha']==0
  assert max(abs(v) for v in rho)>0 and abs(math.fsum(rho)*(L/N)**3)<1e-13
  mixed_ip=math.fsum(x*y for x,y in zip(phi,rho))*(L/N)**3
  beta=float(re.search(r'mixing_beta = ([0-9.]+)',(d/'input.toml').read_text())[1])
  current_rho=rho
  if it>0:
   _,previous=cube(d/f'out/iter_{it-1:02}/mm/rho_mm.cube')
   current_rho=[(v-(1-beta)*w)/beta for v,w in zip(rho,previous)]
  ip=math.fsum(x*y for x,y in zip(phi,current_rho))*(L/N)**3
  forces=[[v*conv for v in a[5:8]] for a in frames[it]]
  assert abs(max(math.sqrt(sum(v*v for v in f)) for f in forces)-h['mm_forces']['last_sample']['max_norm_ha_bohr'])<1e-13
  assert max(abs(sum(f[k] for f in forces)-h['mm_forces']['last_sample']['sum_ha_bohr'][k]) for k in range(3))<1e-13
  fd_errors=[]
  for atom,f in zip(frames[it],forces):
   for k in range(3):
    x=atom[2:5].copy();y=x.copy();x[k]+=1e-5/L;y[k]-=1e-5/L
    energy=lambda z:-.5*alpha*sum(sample(e,z)**2 for e in ef)
    fd=-(energy(x)-energy(y))/(2e-5);fd_errors.append(abs(fd-f[k]))
  assert max(fd_errors)<1e-9
  delta=ip-u_obs
  row=dict(case=launch['case'],sigma_bohr=launch['sigma_bohr'],iteration=it,mm_induction_energy_ha=u_obs,independent_induction_energy_ha=u,fixed_phi_inner_product_ha=ip,stored_mixed_grid_inner_product_ha=mixed_ip,current_density_source='direct at iter0; inverted recorded linear mixing at iter1',fixed_phi_minus_mm_induction_ha=delta,abs_fixed_phi_difference_ha=abs(delta),ces_qm_energy_ha=h['e_ces_qm_ha'],ces_qm_minus_current_mm_induction_ha=h['e_ces_qm_ha']-u_obs,mm_force_fd_error_max_ha_bohr=max(fd_errors),qm_force_max_difference_ha_bohr=None)
  if launch['sigma_bohr']==0:
   row.update(adjoint_gate_ha=1e-13,adjoint_pass=abs(delta)<1e-13);assert row['adjoint_pass']
  else:row.update(adjoint_gate_ha=None,adjoint_pass=None,note='One-sided smearing difference measured; exact-adjoint equality is not an acceptance gate here.')
  identity.append(row);inds.append(u_obs)
 cases[launch['case']]=dict(result=r,frames=frames,induction=inds)
parity=[]
for sigma in (0.0,0.4):
 for n in (2,4):
  an=f'sigma{sigma}-root-np{n}';bn=f'sigma{sigma}-collective-np{n}';a=cases[an];b=cases[bn]
  de=[]
  for x,y in [(a['result']['final_energies'],b['result']['final_energies'])]+list(zip(a['result']['history'],b['result']['history'])):
   for k in x:
    if k.startswith('e_'):assert math.isfinite(x[k]) and math.isfinite(y[k]);de.append(abs(x[k]-y[k]))
  force=max(abs(x-y)*conv for af,bf in zip(a['frames'],b['frames']) for aa,bb in zip(af,bf) for x,y in zip(aa[5:8],bb[5:8]))
  rho=[]
  for it in (0,1):
   h,x=cube(p/an/f'out/iter_{it:02}/mm/rho_mm.cube');j,y=cube(p/bn/f'out/iter_{it:02}/mm/rho_mm.cube');assert h==j;rho.append(max(abs(v-w) for v,w in zip(x,y)))
  r=dict(sigma_bohr=sigma,ranks=n,total_energy_ledger_max_abs_ha=max(de),induction_energy_max_abs_ha=max(abs(x-y) for x,y in zip(a['induction'],b['induction'])),mm_force_component_max_abs_ha_bohr=force,rho_mm_max_abs_e_bohr3=max(rho),qm_force_max_abs_ha_bohr=None,qm_force_status='unsupported by collective adapter; not a pass',rank_parity_gate=5e-9)
  r['supported_observables_pass']=max(max(de),force,max(rho))<5e-9;assert r['supported_observables_pass'];parity.append(r)
# Same initial fixed phi across sigma, distinct from comparing final self-consistent quantities.
frozen=[]
for mode in ('root','collective'):
 for n in (2,4):
  _,a=cube(p/f'sigma0.0-{mode}-np{n}/out/iter_00/qm/electrostatic_potential.cube');_,b=cube(p/f'sigma0.4-{mode}-np{n}/out/iter_00/qm/electrostatic_potential.cube');assert a==b;frozen.append(dict(mode=mode,ranks=n,initial_phi_sigma_difference=0.0))
neg=p/'collective-forces-unsupported';assert int((neg/'run.exit').read_text())==1
r=dict(parity=parity,fixed_phi_induction=identity,frozen_phi_checks=frozen,negative_qm_force_exit=1,scope='Synthetic pure induction, fixed MM frame, two unconverged outer CES iterations. QM force comparison unavailable; no full force qualification.',force_units='Ha/Bohr; dump kcal/mol/Angstrom converted by 0.529177210903/627.5094740631')
(p/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
