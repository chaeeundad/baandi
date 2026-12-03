#!/usr/bin/env python3
"""Author: Codex. Adapt paths only; QE nbnd=37 matches actual BAANDI band count."""
import pathlib,sys,json,hashlib
root=pathlib.Path(sys.argv[1]).resolve();src=pathlib.Path(sys.argv[2]);(root/'inputs').mkdir(exist_ok=True)
a=(src/'input.toml').read_text().replace('PSEUDO_DIR',str(root/'pseudo'));(root/'inputs/case-c.toml').write_text(a)
q=(src/'pw.in').read_text().replace('PSEUDO_DIR',str(root/'pseudo')).replace("outdir='./tmp'",f"outdir='{root}/results/case-c-qe-tmp'").replace("occupations='fixed', nosym=.true.","occupations='fixed', nosym=.true., nbnd=37")
(root/'inputs/case-c-qe.in').write_text(q)
m={'author':'Codex','source_gist':'https://gist.github.com/bhkim00bk-alchem/45ab7e7915c0c1e60b91ad599c904265','original_author':'Claude Code for bhkim00bk-alchem / ALCHEM Lab','adaptations':['Replace PSEUDO_DIR and QE outdir with task-local paths','QE nbnd=37 explicitly matches BAANDI actual 37 bands','Launch both with one rank and one thread; no structure, cutoff, XC or stopping-threshold change'],'files':{}}
expected={'C':'f828e50a154e3cad756d748c0b6d5320f920bbcd36d07f2cde696fd68f0fc188','H':'38add5ec2a81b907d7ae0891de1d8353c5d60f4b53b27ed854f05c2a955d7ddf','N':'287a8723d1e8959fdab0c143bb4673be4fa0f82dfc4bff6497417d2e1a6c6079','O':'2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11'}
for element,digest in expected.items():
 p=root/'pseudo'/f'{element}.upf';assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,element;m['files'][str(p.relative_to(root))]=digest
for p in (root/'inputs').glob('case-c*'):m['files'][str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
(root/'case-c-manifest.json').write_text(json.dumps(m,indent=2)+'\n');print('Case C inputs prepared; all four UPF hashes match the author.')
