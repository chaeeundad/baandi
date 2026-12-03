#!/usr/bin/env python3
"""Author: Codex. Separate synthetic water fixtures, NEVER original issue A-D."""
import argparse,hashlib,json,pathlib
p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();r=pathlib.Path(a.root).resolve();(r/'inputs').mkdir(exist_ok=True)
for name,box,centers,bands in [('water1',[16.,16.,16.],[(8.,8.,8.)],6),('water10',[40.,24.,24.],[(x,y,12.) for x in [4.,12.,20.,28.,36.] for y in [8.,16.]],44)]:
 s=f'[system]\nname="142 separate synthetic {name}, NOT original A-D"\nlattice_unit="bohr"\nlattice_vectors=[[{box[0]},0,0],[0,{box[1]},0],[0,0,{box[2]}]]\n'
 for center in centers:
  for species,offset in [('O',(0.,0.,0.)),('H',(1.08,1.44,0.)),('H',(1.08,-1.44,0.))]:
   f=[(c+d)/b for c,d,b in zip(center,offset,box)];s+=f'\n[[system.atoms]]\nspecies="{species}"\nfractional={json.dumps(f)}\n'
 s+='\n[pseudopotentials]\n'+''.join(f'{e}="{r}/pseudo/{e}.upf"\n' for e in ['O','H'])
 s+=f'\n[basis]\necutwfc_ry=90\nkpoints=[[0,0,0]]\n[occupations]\nmode="fixed"\n[xc]\nfunctional="pbe"\n[symmetry]\nmode="off"\n[scf]\nnbands={bands}\nthreads=1\ngamma_real="on"\nstart_density="atomic"\nstart_wavefunctions="atomic"\nstandard_threshold_ha=5e-9\nverify="fixed_point"\n[output]\nforces=true\n'
 (r/'inputs'/f'{name}.toml').write_text(s)
manifest={'author':'Codex','baseline':'63d53caf08cd15f4631060bf2aa63994b20ca38d','scope':'Synthetic H2O coordinate motif from repository h2o-L16-80-0; water10 is a periodic water array, not an original organic molecule or a reproduction of A-D. No accuracy or memory result implied.','files':{}}
for p in list((r/'inputs').glob('*.toml'))+list((r/'pseudo').glob('*.upf')):manifest['files'][str(p.relative_to(r))]=hashlib.sha256(p.read_bytes()).hexdigest()
(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
