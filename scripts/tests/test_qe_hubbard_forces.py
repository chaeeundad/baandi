"""Synthetic parser controls only; not QE or physical validation results."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('qe_force_reader', ROOT/'scripts/oracles/extract_qe_hubbard_forces.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)

# Deliberately different total/Hubbard/other contributions to catch conflation.
SAMPLE = '''Program PWSCF v.7.6
number of atoms/cell = 2
convergence has been achieved
Forces acting on atoms (cartesian axes, Ry/au):
 atom 1 type 1 force = 0.2 -0.4 0.6
 atom 2 type 2 force = -0.2 0.4 -0.6
 The local contribution to forces
 atom 1 type 1 force = 8 9 10
 atom 2 type 2 force = -8 -9 -10
 The Hubbard contrib.    to forces
 atom 1 type 1 force = 1D-2 2D-2 3D-2
 atom 2 type 2 force = -1D-2 -2D-2 -3D-2
 The SCF correction term to forces
 atom 1 type 1 force = 7 8 9
 atom 2 type 2 force = -7 -8 -9
 Total force = 1.0
JOB DONE.
'''

class ForceReader(unittest.TestCase):
    def test_units_and_terms_remain_distinct(self):
        r = reader.completed_run(SAMPLE)
        self.assertEqual(r['total'][0]['force_ha_bohr'], [.1, -.2, .3])
        self.assertEqual(r['hubbard'][1]['force_ha_bohr'], [-.005, -.01, -.015])

    def test_missing_is_not_zero(self):
        s = SAMPLE[:SAMPLE.index(' The Hubbard')]+' Total force = 1\nJOB DONE.\n'
        self.assertIsNone(reader.completed_run(s)['hubbard'])

    def test_incomplete_or_wrong_identity_rejected(self):
        for s in [SAMPLE.replace(' atom 2 type 2 force = -1D-2 -2D-2 -3D-2\n', ''),
                  SAMPLE.replace('atom 2 type 2 force = -1D-2', 'atom 2 type 1 force = -1D-2'),
                  SAMPLE.replace('1D-2 2D-2 3D-2', 'NaN 2D-2 3D-2'),
                  SAMPLE.replace('1D-2 2D-2 3D-2', 'bad 2D-2 3D-2')]:
            with self.assertRaises(ValueError): reader.completed_run(s)

    def test_failed_unterminated_wrong_version_rejected(self):
        for s in [SAMPLE.replace('JOB DONE.', ''), SAMPLE+'Error in routine x',
                  SAMPLE.replace('7.6', '7.5'), SAMPLE.replace('atoms/cell = 2', 'atoms/cell = 3'), SAMPLE.replace('convergence has been achieved', 'convergence NOT achieved')]:
            with self.assertRaises(ValueError): reader.completed_run(s)

    def test_last_section_not_combined_with_previous(self):
        prefix = SAMPLE[SAMPLE.index('Forces acting'):SAMPLE.index('JOB DONE.')]
        r = reader.completed_run(SAMPLE.replace('Forces acting', prefix+'Forces acting', 1))
        self.assertEqual(len(r['total']), 2)

    def test_explicit_zero_is_preserved(self):
        s = SAMPLE.replace('1D-2 2D-2 3D-2', '0 0 0').replace('-1D-2 -2D-2 -3D-2', '0 0 0')
        self.assertEqual(reader.completed_run(s)['hubbard'][0]['force_ha_bohr'], [0., 0., 0.])

if __name__ == '__main__': unittest.main()
