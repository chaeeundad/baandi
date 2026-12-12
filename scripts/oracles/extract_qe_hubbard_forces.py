"""Read QE stdout, keeping TOTAL and EXPLICIT Hubbard forces distinct.

No QE implementation source used. Missing explicit output is None, never zero
and never inferred from U-on minus U-off total forces. Units are Ha/Bohr.
"""
import argparse
import json
import math
import re
from pathlib import Path

HEADER = re.compile(r'Forces acting on atoms \(cartesian axes, (Ry/(?:au|bohr))\):')
ROW = re.compile(r'^\s*atom\s+(\d+)\s+type\s+(\d+)\s+force\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s*$')
HUBBARD = re.compile(r'^\s*The Hubbard contrib\.\s+to forces\s*$')


def force_blocks(text):
    """Extract the last force section; no claim that its SCF converged."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if HEADER.search(line)]
    if not starts:
        raise ValueError('missing supported Ry/au or Ry/bohr total-force header')
    blocks = {'total': [], 'hubbard': None}
    active = 'total'
    seen_hubbard = False
    for line in lines[starts[-1]+1:]:
        if 'Total force =' in line or 'Computing stress' in line:
            break
        if HUBBARD.match(line):
            if seen_hubbard:
                raise ValueError('duplicate Hubbard block')
            seen_hubbard = True
            blocks['hubbard'] = []
            active = 'hubbard'
            continue
        if line.strip().startswith('The '):
            active = None  # Other terms must never leak into total/Hubbard.
            continue
        row = ROW.match(line)
        if row and active:
            values = [float(v.replace('D', 'E').replace('d', 'e')) * .5 for v in row.groups()[2:]]
            if not all(map(math.isfinite, values)):
                raise ValueError('nonfinite force')
            blocks[active].append({'atom': int(row[1]), 'type': int(row[2]), 'force_ha_bohr': values})
        elif active and 'force =' in line:
            raise ValueError('malformed force row')
    atoms = [r['atom'] for r in blocks['total']]
    if not atoms or atoms != list(range(1, len(atoms)+1)):
        raise ValueError('total atom rows must be complete and ordered')
    if seen_hubbard:
        identity = lambda rows: [(r['atom'], r['type']) for r in rows]
        if identity(blocks['hubbard']) != identity(blocks['total']):
            raise ValueError('Hubbard atom/type rows differ from total')
    return blocks


def completed_run(text):
    """Require a complete single SCF output, not a truncated/timed-out log."""
    versions = re.findall(r'Program PWSCF v\.([^\s]+)', text)
    if versions != ['7.6']:
        raise ValueError('require exactly one QE7.6 run')
    if 'Error in routine' in text or 'convergence NOT achieved' in text:
        raise ValueError('QE error/nonconvergence')
    if not re.search(r'convergence has been achieved', text) or 'JOB DONE.' not in text:
        raise ValueError('missing convergence or normal termination')
    blocks = force_blocks(text)
    counts = re.findall(r'number of atoms/cell\s*=\s*(\d+)', text)
    if not counts or len(blocks['total']) != int(counts[-1]):
        raise ValueError('force rows differ from declared atom count')
    if text.rfind('convergence has been achieved') > text.rfind('Forces acting on atoms') or text.rfind('JOB DONE.') < text.rfind('Forces acting on atoms'):
        raise ValueError('force block is not between convergence and termination')
    return {'qe_version': '7.6', 'units': 'Ha/Bohr', **blocks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    args = p.parse_args()
    print(json.dumps(completed_run(args.log.read_text()), indent=2))


if __name__ == '__main__':
    main()
