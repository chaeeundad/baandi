"""Independent process-boundary ZnO force oracle; no engine imports or warm starts.

External UPFs are hash-pinned. Every displaced total energy comes from a fresh
CLI process/output directory. This is fixed-geometry directional coverage,
not a material benchmark, cutoff study, or external-code comparison.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

from validate_force_schema import force_semantics

PINS = {
    "Zn.upf": "baaf5117e5ef03b8ab97977e1e9dee10f2e241c635f027f6bd12a2e41d2b2678",
    "O.upf": "2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--upfs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--center-only", action="store_true")
    parser.add_argument("--atom", type=int, choices=[0, 1], default=1)
    parser.add_argument("--active-only", action="store_true")
    args = parser.parse_args()
    binary, upfs, output = map(lambda p: Path(p).resolve(), (args.binary, args.upfs, args.output))
    output.mkdir(parents=True, exist_ok=False)
    for name, sha in PINS.items():
        assert hashlib.sha256((upfs / name).read_bytes()).hexdigest() == sha, name
    template = (Path(__file__).resolve().parents[3] /
                "tests/reference/hubbard/cli-force-checkpoint/zno.toml").read_text().replace(" = ", "=")
    report = {"binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "upf_sha256": PINS, "runs": [], "fd": [], "status": "running"}

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(kind, u, axis=None, dx=0., forces=False, threshold="1e-17"):
        index = len(report["runs"])
        case = output / f"{index:03d}-{kind}-u{u}-a{axis}-d{dx}"
        case.mkdir()
        text = template.replace('../pseudo/Zn.upf', str(upfs / 'Zn.upf')).replace('../pseudo/O.upf', str(upfs / 'O.upf'))
        text = text.replace('projector="atomic"', f'projector="{kind}"').replace('u_ha=0.15', f'u_ha={u}')
        text = text.replace('standard_threshold_ha=1e-17', f'standard_threshold_ha={threshold}')
        text = text.replace('forces=true', f'forces={str(forces).lower()}')
        # inverse of [[0,a,a],[a,0,a],[a,a,0]], a=4.3 Bohr.
        frac = [0., 0., 0.] if args.atom == 0 else [.27, .25, .25]
        if axis is not None:
            for j in range(3):
                frac[j] += (-1 if j == axis else 1) * dx / 8.6
        original = 'fractional=[0.0,0.0,0.0]' if args.atom == 0 else 'fractional=[0.27,0.25,0.25]'
        text = text.replace(original, 'fractional=' + json.dumps(frac))
        if u is None:
            text = text[:text.index('[hubbard]')] + text[text.index('[output]'):]
        (case / 'input.toml').write_text(text)
        argv = [str(binary), 'run', str(case / 'input.toml'), '--output-dir', str(case / 'out')]
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        env.pop('BAANDI_REFERENCE_STRICT', None)
        record = {"argv": argv, "projector": kind, "u_ha": u, "axis": axis,
                  "displacement_bohr": dx, "threshold_ha": threshold, "atom": args.atom}
        try:
            p = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            record.update(exit_code=124, failure="timeout")
            report['runs'].append(record)
            (case / 'run.log').write_bytes(exc.stdout or b'')
            save()
            raise
        (case / 'run.log').write_text(p.stdout)
        record['exit_code'] = p.returncode
        report['runs'].append(record)
        save()
        assert p.returncode == 0, (case, p.stdout[-3000:])
        r = json.loads((case / 'out/results.json').read_text())
        assert r['convergence']['converged'] and r['verified'], case
        assert 'SCF driver: {"driver":"reference"' in p.stdout, p.stdout[:500]
        e = r['energies']['total']['ha']
        record.update(energy_ha=e, verified=True)
        f = r.get('forces')
        if forces:
            force_semantics(f)
            assert f['verification'] == 'verified', f['verification']
            assert max(map(abs, f['net_force'])) < 1e-8, f['net_force']
            assert ('hubbard' in f['per_term']) == (u is not None and u != 0)
            record.update(forces=f['values'], net_force=f['net_force'], per_term=f['per_term'])
        save()
        print('CLI_SCF', index, kind, u, axis, dx, e, flush=True)
        return e, f

    try:
        off = None if args.active_only else run('atomic', None, forces=True)[1]
        for kind in ['atomic', 'ortho-atomic']:
            for u in ([.15] if args.active_only else [0., .15]):
                _, f = run(kind, u, forces=True)
                if u == 0.:
                    assert [struct.pack('d', x) for v in f['values'] for x in v] == [
                        struct.pack('d', x) for v in off['values'] for x in v]
                if args.center_only:
                    continue
                for axis in range(3):
                    errors = []
                    for h in [.01, .005]:
                        em = run(kind, u, axis, -h)[0]
                        ep = run(kind, u, axis, h)[0]
                        fd = -(ep - em) / (2 * h)
                        error = abs(fd - f['values'][args.atom][axis])
                        row = dict(projector=kind, u_ha=u, atom=args.atom, axis=axis, h_bohr=h,
                                   analytic=f['values'][args.atom][axis], fd=fd, error_ha_bohr=error)
                        report['fd'].append(row)
                        save()
                        print('CLI_FD', json.dumps(row), flush=True)
                        errors.append(error)
                    assert errors[-1] < 1e-4, errors
                    assert errors[-1] < .4 * errors[0] or max(errors) < 1e-6, errors
                _, tighter = run(kind, u, forces=True, threshold='1e-19')
                uncertainty = max(abs(a-b) for v, w in zip(f['values'], tighter['values']) for a,b in zip(v,w))
                assert uncertainty < 1e-4 / 3, uncertainty
                report.setdefault('uncertainties', []).append(dict(projector=kind, u_ha=u, max_force_change=uncertainty))
        report['status'] = 'passed'
    except Exception as exc:
        report.update(status='failed', failure=repr(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
