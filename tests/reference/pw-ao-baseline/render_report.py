#!/usr/bin/env python3
"""Generate the offline S0 scope report from recorded logs. Author: Codex."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
EVIDENCE = BASE / 'dev08-b11a6793'

def build():
    phases = dict(line.split() for line in (EVIDENCE / 'results.tsv').read_text().splitlines())
    metrics = []
    counts = []
    for phase in ('physics', 'engine-cli'):
        log = (EVIDENCE / 'logs' / (phase + '.log')).read_text()
        results = re.findall(r'test result: ok\. (\d+) passed; (\d+) failed;', log)
        if not results:
            raise ValueError('Missing test results: ' + phase)
        counts.extend(int(p) for p, _ in results)
        metrics.append(dict(name=phase + ': test failures', unit='tests',
                            error=sum(int(f) for _, f in results), tolerance=0))
        metrics.append(dict(name=phase + ': process exit', unit='exit code',
                            error=abs(int(phases[phase])), tolerance=0))
    metrics.append(dict(name='Regression chain exit', unit='exit code',
                        error=abs(int((EVIDENCE / 'chain.exit').read_text())), tolerance=0))
    for feature in ('Equal-accuracy material timing', 'Fixed-sector spin',
                    'Free-total-moment PBE', 'PW+AO + Hubbard', 'Stress / variable cell'):
        metrics.append(dict(name=feature, unit='', status='NOT RUN'))
    hashes = {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(EVIDENCE.rglob('*')) if p.is_file()}
    report = dict(schema='baandi-visual-validation-1', title='PW+AO: baseline and extension readiness',
        scope=f'S0 regression evidence: {sum(counts)} tests passed on dev08. Original PW+AO implementation: Gemini, PR #60. S0 author: Codex.',
        limits='Regression counts are not accuracy errors or speed measurements. No new spin, Hubbard or stress support is enabled. Future stages remain open in #103. No material timing campaign has been run for S0.',
        provenance=dict(engine_sha=(EVIDENCE/'provenance.txt').read_text().splitlines()[0],
            author='Codex (OpenAI Codex, implementer/reviewer)', backend='dev08, cores 36-39; release tests; engine/CLI built with MPI/MKL features',
            commands={phase:(EVIDENCE/'logs'/ (phase+'.command')).read_text().strip() for phase in phases},
            passed_counts=counts, evidence_sha256=hashes), metrics=metrics)
    out = ROOT / 'artifacts/visual-validation'; out.mkdir(exist_ok=True)
    (out/'pw-ao-baseline.json').write_text(json.dumps(report,indent=2)+'\n')
    html=(ROOT/'artifacts/visual-validation-template.html').read_text()
    html=html.replace('No run data included.', 'Original template contained no run data; S0 data embedded by Codex.')
    html=html.replace('<title>BAANDI visual validation template</title>', '<title>PW+AO baseline verification</title>')
    html=html.replace('<noscript>JavaScript is required to load a local report. No results are bundled with this template.</noscript>', '<noscript>JavaScript is required. See pw-ao-baseline.json for the bundled evidence.</noscript>')
    controls='''<section class="panel"><h2>Review scope</h2><label>Show <select id="scopeFilter"><option value="all">All checks</option><option value="measured">Recorded regression checks</option><option value="pending">Future qualification</option></select></label><p><a href="../../docs/roadmap/pw-ao-completion.md">Staged completion plan</a> · <a href="../mixed-basis-verification-visualizer.html">Gemini: original field and force visualization</a> · <a href="../../tests/reference/pw-ao-baseline/README.md">Evidence contract and logs</a></p></section>'''
    html=html.replace('<section class="panel"><h2>1 ·',controls+'<section class="panel"><h2>1 ·',1)
    payload=json.dumps(report).replace('<','\\u003c')
    js='\n// S0 report integration: Author: Codex. Template attribution retained.\nconst baselineReport='+payload+';\nrender(validate(baselineReport));\nby("scopeFilter").addEventListener("change",()=>{const choice=by("scopeFilter").value; render(validate({...baselineReport,metrics:baselineReport.metrics.filter(m=>choice==="all"||(choice==="pending"?m.status==="NOT RUN":m.status!=="NOT RUN"))}));});\n'
    html=html.replace('</script></body></html>',js+'</script></body></html>')
    (out/'pw-ao-baseline.html').write_text(html)
    return report

if __name__ == '__main__':
    print(json.dumps({'passed_counts':build()['provenance']['passed_counts']}))
