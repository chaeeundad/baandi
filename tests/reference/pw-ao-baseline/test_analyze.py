"""Synthetic evidence tests; none of these numbers are DFT measurements."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from analyze import analyze

class Qualification(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        c=dict(geometry_sha256='a'*64,upf_sha256={'X':'b'*64},xc='pbe',kpoints=[[0,0,0,1]],bands=8,occupations={'mode':'fixed'},spin='unpolarized',total_moment=None,symmetry='off',fft_grid=[8]*3,start={'density':'atomic','wavefunctions':'atomic'},verification='fixed_point')
        parallel=dict(model='mpi',ranks=4,threads=1,binding='36-39',host='dev08')
        self.doc=dict(schema='pw-ao-baseline-1',natoms=2,energy_quantity='total_energy_ha',gates={'energy_ha_per_atom':1e-3,'force_ha_per_bohr':1e-4},reference_qualified=True,reference_evidence='https://example.invalid/synthetic-test-only')
        for arm in ['reference','pw','mixed']:
            records=[]
            for i in range(1 if arm=='reference' else 3):
                inp=self.root/f'{arm}{i}.toml';inp.write_text('# SYNTHETIC fixture only\n')
                h=hashlib.sha256(inp.read_bytes()).hexdigest()
                result={'tool':{'git_commit':'c'*40},'input_sha256':h,'convergence':{'converged':True},'verified':True,'total_energy':{'ha':-2+(0 if arm=='reference' else 1e-4)},'forces':{'values':[[0,0,0],[0,0,0]],'units':'Ha/Bohr','frame':'cartesian_input_atom_order'}}
                if arm=='mixed':result['mixed_basis']={'schema':'mixed-basis-1'}
                path=self.root/f'{arm}{i}.json';path.write_text(json.dumps(result))
                records.append(dict(source_sha='c'*40,binary_sha256='d'*64,command=['baandi','run',inp.name],exit_code=0,includes_verification=True,wall_s=(10 if arm=='pw' else 8)+i,input={'path':inp.name,'sha256':h},result={'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}))
            self.doc[arm]={'conditions':copy.deepcopy(c),'parallel':copy.deepcopy(parallel),'basis':'pw+ao' if arm=='mixed' else 'pw','runs':records}
    def rewrite(self,record,fn):
        p=self.root/record['result']['path'];data=json.loads(p.read_text());fn(data);p.write_text(json.dumps(data));record['result']['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    def test_float_exit_is_not_an_integer_exit_code(self):
        self.doc["pw"]["runs"][0]["exit_code"] = 0.0
        with self.assertRaises(ValueError):
            analyze(self.doc, self.root)

    def test_fd_uses_free_energy_and_fixed_energy_fallback(self):
        for arm in self.doc.values():
            if isinstance(arm, dict) and 'runs' in arm:
                for record in arm['runs']:
                    self.rewrite(record, lambda d: d.update(energies={'total': d.pop('total_energy')}))
        self.assertEqual(analyze(self.doc, self.root)['status'], 'QUALIFIED_AGAINST_SUPPLIED_REFERENCE')
        self.doc['energy_quantity'] = 'free_energy_ha'
        for name in ('reference', 'pw', 'mixed'):
            self.doc[name]['conditions']['occupations'] = {'mode':'fermi_dirac', 'width_ha':0.01}
            for record in self.doc[name]['runs']:
                self.rewrite(record, lambda d: d.update(thermodynamics={'free_energy_ha':-2.0}))
        self.assertEqual(analyze(self.doc, self.root)['arms']['mixed']['energy_error_ha_per_atom'], 0)

    def test_qualified_ratio_uses_median(self):
        r=analyze(self.doc,self.root);self.assertEqual(r['mixed_over_pw_wall_ratio'],9/11)
    def test_accuracy_failure_has_no_ratio(self):
        self.rewrite(self.doc['mixed']['runs'][0],lambda d:d['total_energy'].update(ha=-1.))
        r=analyze(self.doc,self.root);self.assertEqual(r['status'],'UNQUALIFIED');self.assertIsNone(r['mixed_over_pw_wall_ratio'])
    def test_failed_or_unverified_result_rejects(self):
        for key,val in [('verified',False),('convergence',{'converged':False})]:
            with self.subTest(key=key):
                doc=copy.deepcopy(self.doc);rec=doc['mixed']['runs'][0]
                original=(self.root/rec['result']['path']).read_text()
                self.rewrite(rec,lambda d:d.update({key:val}))
                with self.assertRaises(ValueError):analyze(doc,self.root)
                (self.root/rec['result']['path']).write_text(original)
    def test_hash_mismatch_rejects(self):
        (self.root/self.doc['pw']['runs'][0]['input']['path']).write_text('changed')
        with self.assertRaises(ValueError):analyze(self.doc,self.root)
    def test_mismatched_physics_and_parallel_reject(self):
        for section,key,value in [('conditions','total_moment',0.),('conditions','fft_grid',[9]*3),('parallel','ranks',8),('parallel','model','threads')]:
            with self.subTest(key=key):
                doc=copy.deepcopy(self.doc);doc['mixed'][section][key]=value
                with self.assertRaises(ValueError):analyze(doc,self.root)
    def test_missing_force_and_nonfinite_reject(self):
        for mutate in [lambda d:d.pop('forces'),lambda d:d['forces']['values'][0].__setitem__(0,float('nan')),lambda d:d['forces'].update(units='eV/Angstrom')]:
            doc=copy.deepcopy(self.doc);rec=doc['mixed']['runs'][0];path=self.root/rec['result']['path'];original=path.read_text()
            self.rewrite(rec,mutate)
            with self.assertRaises(ValueError):analyze(doc,self.root)
            path.write_text(original)
    def test_insufficient_or_repeated_sample_reject(self):
        for samples in [self.doc['pw']['runs'][:2],[self.doc['pw']['runs'][0]]*3]:
            doc=copy.deepcopy(self.doc);doc['pw']['runs']=samples
            with self.assertRaises(ValueError):analyze(doc,self.root)
    def test_fd_internal_energy_is_not_free_energy(self):
        for arm in ['reference','pw','mixed']:self.doc[arm]['conditions']['occupations']={'mode':'fermi_dirac','width_ha':.01}
        with self.assertRaisesRegex(ValueError,'free energy'):analyze(self.doc,self.root)
    def test_reference_and_wall_provenance_required(self):
        for edit in [lambda d:d.update(reference_qualified=False),lambda d:d['mixed']['runs'][0].update(includes_verification=False),lambda d:d['mixed']['runs'][0].update(wall_s=0),lambda d:d['mixed']['runs'][0].update(exit_code=1),lambda d:d['mixed']['runs'][0].update(binary_sha256='e'*64)]:
            doc=copy.deepcopy(self.doc);edit(doc)
            with self.assertRaises(ValueError):analyze(doc,self.root)
    def test_basis_label_checked_against_result(self):
        self.rewrite(self.doc['mixed']['runs'][0],lambda d:d.pop('mixed_basis'))
        with self.assertRaisesRegex(ValueError,'basis'):analyze(self.doc,self.root)


class ReportChecks(unittest.TestCase):
    def test_report_tracks_raw_logs_and_pending_scope(self):
        from render_report import build
        report = build()
        self.assertEqual(sum(report['provenance']['passed_counts']), 17)
        self.assertEqual(len([m for m in report['metrics'] if m.get('status') == 'NOT RUN']), 5)
        self.assertTrue(all(m['error'] == 0 for m in report['metrics'] if 'error' in m))

    def test_cli_malformed_evidence_never_qualifies(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'bad.json'
            output = root / 'result.json'
            manifest.write_text('[]')
            run = subprocess.run([sys.executable, str(Path(__file__).with_name('analyze.py')), str(manifest), '--out', str(output)], capture_output=True)
            self.assertEqual(run.returncode, 1)
            result = json.loads(output.read_text())
            self.assertEqual(result['status'], 'INVALID_EVIDENCE')
            self.assertIsNone(result['mixed_over_pw_wall_ratio'])

if __name__ == "__main__":
    unittest.main()
