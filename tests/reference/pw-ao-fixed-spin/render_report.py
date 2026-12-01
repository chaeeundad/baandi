#!/usr/bin/env python3
"""Rebuild the S1a offline implementation review. Author: Codex."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent


def build():
    metrics = []
    counts = {}
    for name, stem in [('Native channel unit tests', 'channel-unit'),
                       ('Mixed-basis SCF and force regressions', 'mixed-basis-release'),
                       ('Engine gate', 'check-engine'), ('Workspace gate', 'check-full')]:
        code = BASE / (stem + '.exit')
        log = BASE / (stem + '.log')
        if not code.exists():
            metrics.append(dict(name=name, status='NOT RUN', unit='exit code'))
            continue
        metrics.append(dict(name=name, error=abs(int(code.read_text())), tolerance=0, unit='exit code'))
        text = log.read_text()
        found = re.findall(r'(\d+) passed[;,] (\d+) failed[;,] (\d+) ignored', text)
        counts[name] = [list(map(int, row)) for row in found]
    metrics.append(dict(name='Collinear SCF activation and formal qualification', status='NOT RUN', unit=''))
    identity = json.loads((BASE/'source-provenance.json').read_text())
    sources = ['crates/dft-engine/src/mixed_basis.rs', 'crates/dft-engine/tests/mixed_basis_scf.rs']
    actual_hashes = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    if actual_hashes != identity['source_sha256']:
        raise ValueError('Source changed since the recorded checks; refresh evidence before publishing')
    report = dict(schema='baandi-visual-validation-1', title='PW+AO S1a: explicit orbital channels',
        scope='Implementation review: channel-safe native orbitals and scalar force guards. Author: Codex. Original PW+AO implementation: Gemini.',
        limits='Storage and dispatch validation only. No spin SCF feature is enabled. No new physical identity or Lean proof is claimed. Illustrations below show synthetic channel labels, not material densities or measured moments.',
        provenance=dict(author='Codex (OpenAI Codex, implementer/reviewer)',
            engine_sha=identity['base_commit'], source_worktree_dirty=identity['source_worktree_dirty'],
            source_identity='Recorded base commit plus source file hashes; see the containing commit for publication SHA.',
            source_sha256=actual_hashes,
            backend='Local Mac correctness checks; no performance comparison', test_counts=counts), metrics=metrics)
    dest=ROOT/'artifacts/visual-validation'; dest.mkdir(exist_ok=True)
    (dest/'pw-ao-fixed-spin.json').write_text(json.dumps(report,indent=2)+'\n')
    html=(ROOT/'artifacts/visual-validation-template.html').read_text()
    html=html.replace('<title>BAANDI visual validation template</title>', '<title>PW+AO S1a channel review</title>')
    panel='''<section class="panel"><h2>Channel contract explorer</h2><p>Synthetic examples of the tested storage/dispatch boundary. Selecting a case does not run DFT.</p><label>Delivered storage <select id="channelCase"><option value="scalar">Unpolarized: Total → k0, k1</option><option value="spin">Collinear: Up/Down → k0, k1</option><option value="shape">Collinear with mismatched channel dimensions</option><option value="k">Scalar with incorrect delivered k-point count</option></select></label><p id="channelVerdict"></p><p><a href="../../docs/roadmap/pw-ao-fixed-spin.md">Implementation contract and remaining S1 work</a> · <a href="../../tests/reference/pw-ao-fixed-spin/">Commands and evidence</a></p></section>'''
    html=html.replace('<section class="panel"><h2>1 ·',panel+'<section class="panel"><h2>1 ·',1)
    js='\n// Report integration: Author: Codex. Original template authorship retained.\nrender(validate('+json.dumps(report).replace('<','\\u003c')+'));\n'
    js+='''const cases={scalar:'Storage accepted. Scalar force consumer sees Total only; coefficients retain their bits.',spin:'Storage accepted with distinct Up/Down channels. Scalar force consumer rejects it explicitly. Spin SCF remains unsupported.',shape:'Constructor rejects mismatched k, band or retained-space dimensions before delivery.',k:'Scalar force consumer rejects a native k-point count that differs from the delivered electronic state.'};
function showChannel(){by('channelVerdict').textContent=cases[by('channelCase').value];}
by('channelCase').addEventListener('change',showChannel);showChannel();
by('structure').closest('.grid').style.display='none';
by('energy').closest('section').style.display='none';
'''
    html=html.replace('</script></body></html>',js+'</script></body></html>')
    html=html.replace('No run data included.', 'Original template had no run data; S1a report embedded by Codex.')
    html=html.replace('No results are bundled with this template.', 'See pw-ao-fixed-spin.json for bundled evidence.')
    (dest/'pw-ao-fixed-spin.html').write_text(html)


if __name__ == '__main__':
    build()
