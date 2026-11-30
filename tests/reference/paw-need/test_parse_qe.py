import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("paw_qe", Path(__file__).with_name("parse_qe.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

# Manufactured format fixture, not an external-code reference measurement.
TEXT = """Program PWSCF v.7.6 starts
 Dense  grid: 123 G-vectors FFT dimensions: ( 12, 14, 16)
 k = 0.0 0.0 0.0 ( 95 PWs)
 convergence has been achieved in 12 iterations
 ! total energy = -12.34567890 Ry
 atom 1 type 1 force = 1.0D-5 0.0 -2.0E-5
 atom 2 type 2 force = -1.0D-5 0.0 2.0E-5
 total stress (Ry/bohr**3) (kbar) P= 2.5
 JOB DONE.
"""


class ParseTests(unittest.TestCase):
    def test_manufactured_output(self):
        result = q.parse(TEXT, 2)
        self.assertEqual(result["energy_ry"], -12.3456789)
        self.assertEqual(result["forces_ry_bohr"][0], [1e-5, 0, -2e-5])
        self.assertEqual(result["dense_fft_grid"], [12, 14, 16])
        self.assertEqual(result["plane_waves_per_k"], [95])
        self.assertEqual(result["pressure_kbar"], 2.5)

    def test_rejects_missing_and_unconverged_results(self):
        for modified in (TEXT.replace("JOB DONE.", ""), TEXT + "convergence NOT achieved",
                         TEXT.replace("v.7.6", "v.7.0"), TEXT.replace("! total energy", "total energy"),
                         TEXT.replace("atom 2", "atom 3")):
            with self.assertRaises(ValueError):
                q.parse(modified, 2)

    def test_scf_only_output_is_not_a_force_reference(self):
        scf = "\n".join(line for line in TEXT.splitlines() if "force =" not in line and "total stress" not in line)
        with self.assertRaises(ValueError):
            q.parse(scf, 2)
        result = q.parse(scf, 2, require_derivatives=False)
        self.assertIsNone(result["forces_ry_bohr"])
        self.assertIsNone(result["pressure_kbar"])


if __name__ == "__main__":
    unittest.main()
