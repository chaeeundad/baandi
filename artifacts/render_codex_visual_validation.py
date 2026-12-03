#!/usr/bin/env python3
"""Offline per-development visual aids. Author: Codex. Never invent gate data."""
import html
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/visual-validation';OUT.mkdir(exist_ok=True)
TEMPLATE=(ROOT/'artifacts/visual-validation-template.html').read_text()
records=json.loads((ROOT/'artifacts/tests.json').read_text())

def report(title,scope,limits,pr,metrics,**extra):
    return dict(schema='baandi-visual-validation-1',title=title,scope=scope,limits=limits,
        provenance={'author':'Codex (OpenAI Codex, implementer)','evidence':f'https://github.com/chaeeundad/baandi/pull/{pr}',
                    'template':'Main visual-validation-template.html; adapted from Gemini PR #96 review workflow; original template attribution retained'},
        metrics=[dict(name=n,error=e,tolerance=t,unit=u,evidence=f'https://github.com/chaeeundad/baandi/pull/{pr}') for n,e,t,u in metrics],**extra)

pages={}
d=report('C5 · Cutoff-tail qualification','Measurement harness and failed-SCF-tail behavior; interactive example below is SYNTHETIC.',
    'No NC/PAW/USPP performance result exists. The synthetic tail demonstration is not a material calculation. Ce is absent from specified NC/GBRV families.',79,[('Python harness tests including periodic-sphere checks',0,0,'failures')])
d['provenance']['test_command']='python3 -m unittest discover -s tests/reference/paw-need -p test_*.py';d['provenance']['tests_passed']=21
pages['C5-harness']=[d]
p=ROOT/'tests/reference/paw-need/dev08-2026-11-30/nio-afm-pilot'
spheres=json.loads((p/'sphere-integrals.json').read_text())
summary=json.loads((p/'diagnostic/baandi-summary.json').read_text())
d=report('C5 · NiO magnetic-state diagnostics','BAANDI fixed total M=0 vs QE free total M: DIFFERENT CONSTRAINTS. Not a matched benchmark.',
    'Original free-moment BAANDI run rejected before SCF. Fixed-M diagnostic and free-M QE both converge, but same-constraint qualification and bulk NiO remain blocked. Spheres use common periodic grid and R=1.5 Bohr; values are radius/grid dependent.',79,
    [('Fixed-M BAANDI run exit',0,0,'exit'),('Free-M QE nowf run exit',0,0,'exit'),('QE pp.x spin-density export exit',0,0,'exit')],
    atoms=[dict(label=f'Ni{i+1}',region='Ni',position=c) for i,c in enumerate(spheres['ni_centers_bohr'])])
d['metrics'].append(dict(name='Same-constraint AFM pair qualification',status='NOT RUN',unit=''))
d['provenance'].update(engine_sha='24dd1516625fcce645806577e2c36d2fd8e6a4eb',backend='dev08 MPI4, 1 thread/rank, physical cores 36-39',sphere_integrals=spheres)
# An index-space preview preserves the skew lattice metadata. Never relabel it Cartesian.
preview=ROOT/'artifacts/visual-validation-data/nio-fields.json'
if preview.exists():
    fields=json.loads(preview.read_text())
    pages['C5-NiO']=[]
    for name,field in fields.items():
        one=json.loads(json.dumps(d));one['title']+=' · '+name;one['field']=field;pages['C5-NiO'].append(one)
else: pages['C5-NiO']=[d]
for key,data in pages.items():
    (OUT/(key+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    text=TEMPLATE.replace('<title>BAANDI visual validation template</title>',f'<title>{html.escape(data[0]["title"])}</title>')
    text=text.replace('<header>','<header><p><a href="index.html">All Codex developments</a></p><p>Written by: codex (OpenAI Codex, implementer). Visual aid only; gate values come from recorded evidence.</p>')
    text=text.replace('<label>Open local report JSON','<label>Recorded case <select id="case"></select></label><label>Show gates <select id="filter"><option>All</option><option>PASS</option><option>FAIL</option><option>NOT RUN</option></select></label><br><label>Open local report JSON')
    text=text.replace('4 · Energy decomposition','4 · Recorded observables')
    text=text.replace('No results are bundled with this template.','See the adjacent JSON file for recorded results.')
    text=text.replace("const coordinate", "const coordinate")
    text=text.replace("note('sample',name[w]+", "note('sample',name[w]+")
    text=text.replace("note('fieldNote',String(f.name", "if(f.index_space)note('sample','Fractional-index plane '+name[w]+' = '+(slice*f.spacing[w]).toFixed(3)+'; skew lattice, not a Cartesian section. Profile at '+name[v]+' = '+(mid*f.spacing[v]).toFixed(3));\n note('fieldNote',String(f.name")
    payload=json.dumps(data,separators=(',',':')).replace('<','\\u003c')
    extra='''
const bundled=BUNDLED;
const caseSelect=by('case');bundled.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.title;caseSelect.append(o)});
const filterRows=()=>{const v=by('filter').value;for(const r of by('gates').rows)r.hidden=v!=='All'&&r.cells[3].textContent!==v;};
by('filter').addEventListener('change',filterRows);
caseSelect.addEventListener('change',()=>{render(validate(bundled[Number(caseSelect.value)]));filterRows();});
render(validate(bundled[0]));
'''.replace('BUNDLED',payload)
    if key=='C5-NiO':
        text=text.replace('<section class="panel"><h2>4', '<section class="panel"><h2>Common periodic Ni-sphere integration</h2><label>Radius (Bohr) <input id="radius" type="range" min="0" max="14" value="10"></label><pre id="moments"></pre><p class="warn">Fixed total M vs free total M. Diagnostic agreement is not matched-constraint qualification. Radius changes the local-moment definition, not the SCF calculation.</p></section><section class="panel"><h2>4')
        extra+='''
const sphereRows=bundled[0].provenance.sphere_integrals.spheres;
const showMoments=()=>{const r=sphereRows[Number(by('radius').value)];note('moments','R = '+r.radius_bohr+' Bohr\\nBAANDI fixed M: '+r.baandi_mu_b.map(x=>x.toFixed(6)).join(' / ')+' μB\\nQE free M: '+r.qe_mu_b.map(x=>x.toFixed(6)).join(' / ')+' μB\\nSamples per sphere: '+r.sample_counts.join(', '));};by('radius').addEventListener('input',showMoments);showMoments();
'''
    if key=='C5-harness':
        text=text.replace('<section class="panel"><h2>4','<section class="panel"><h2>Synthetic cutoff-tail demonstration</h2><label><input type="checkbox" id="low" checked>20 Ry fails</label><label><input type="checkbox" id="high">80 Ry fails</label><p>60 Ry passes in this synthetic example.</p><p id="tail"></p></section><section class="panel"><h2>4')
        extra+="const tail=()=>note('tail',by('high').checked?'No cutoff qualifies: failed 80 Ry invalidates the higher-cutoff tail for 60 Ry.':by('low').checked?'60 Ry qualifies in this synthetic example; failed 20 Ry does not invalidate higher successful points.':'20 Ry qualifies in this synthetic example; all tested points pass.');by('low').onchange=tail;by('high').onchange=tail;tail();\n"
    text=text.replace('</script></body>',extra+'</script></body>')
    (OUT/(key+'.html')).write_text(text)
print('Generated',len(pages),'C5 pages; shared index is maintained separately')
