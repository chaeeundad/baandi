"""Unit tests of the I6 checker and harness.

Run: ``python3 -I -m unittest discover -s tests/agent-eval -p 'test_*.py'``
(or ``python3 -I -m pytest tests/agent-eval -q`` where pytest is installed).
Optional: set ``BAANDI_BIN`` and ``BAANDI_PSEUDO_DIRS`` (os.pathsep-separated)
to also run ``baandi validate`` on every reference.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checker  # noqa: E402
import run_eval  # noqa: E402

INTENTS = HERE / "intents"
SCHEMA = json.loads(checker.SCHEMA_PATH.read_text(encoding="utf-8"))


def intent(name):
    return INTENTS / name


REF_METHANOL_ATOMS = 'C  5.953480  6.662996  6.000000\nO  5.953480  5.245607  6.000000\nH  4.913728  6.976163  6.000000\nH  6.437495  7.083491  6.888183\nH  6.437495  7.083491  5.111817\nH  6.861982  4.943245  6.000000\n'


class Mutated:
    """A copy of an intent's reference with text replacements, in a temp dir
    (other files of the intent, such as a POSCAR, are copied next to it)."""

    def __init__(self, name, replacements=(), text=None, extra=None):
        self.name = name
        self.tmp = tempfile.mkdtemp(prefix="i6-test-")
        src = intent(name)
        for f in src.iterdir():
            if f.name not in ("intent.md", "spec.toml", "reference.toml"):
                shutil.copyfile(f, Path(self.tmp) / f.name)
        body = text if text is not None else (src / "reference.toml").read_text(encoding="utf-8")
        for old, new in replacements:
            if old not in body:
                raise AssertionError(f"mutation target {old!r} not in {name}/reference.toml")
            body = body.replace(old, new, 1)
        self.path = Path(self.tmp) / "input.toml"
        self.path.write_text(body, encoding="utf-8")
        for fn, content in (extra or {}).items():
            (Path(self.tmp) / fn).write_text(content, encoding="utf-8")

    def check(self, answer=None):
        try:
            return checker.check(self.path, intent(self.name), answer_text=answer, schema=SCHEMA).to_json()
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)


def failed_checks(verdict):
    return {c["check"] for c in verdict["checks"] if c["hard"] and not c["ok"]}


class ReferencesPass(unittest.TestCase):
    def test_fifteen_intents(self):
        names = sorted(p.name for p in INTENTS.iterdir() if p.is_dir())
        self.assertEqual(len(names), 15)
        langs = [checker.load_toml(INTENTS / n / "spec.toml")["language"] for n in names]
        self.assertEqual(langs.count("ko"), 8)
        self.assertEqual(langs.count("en"), 7)
        for n in names:
            for f in ("intent.md", "reference.toml", "spec.toml"):
                self.assertTrue((INTENTS / n / f).is_file(), f"{n}/{f}")

    def test_each_reference_passes(self):
        for d in sorted(INTENTS.iterdir()):
            with self.subTest(intent=d.name):
                v = checker.check(d / "reference.toml", d, schema=SCHEMA).to_json()
                self.assertTrue(v["pass"], v["failed"])
                self.assertEqual(v["warnings"], [])

    @unittest.skipUnless(os.environ.get("BAANDI_BIN"), "BAANDI_BIN not set")
    def test_each_reference_passes_baandi_validate(self):
        dirs = [p for p in os.environ.get("BAANDI_PSEUDO_DIRS", "").split(os.pathsep) if p]
        for d in sorted(INTENTS.iterdir()):
            with self.subTest(intent=d.name):
                v = checker.check(d / "reference.toml", d, os.environ["BAANDI_BIN"], dirs, schema=SCHEMA).to_json()
                self.assertTrue(v["pass"], v["failed"])


class MutationsFail(unittest.TestCase):
    """Each mutation fails, and for the intended reason."""

    def assertFailsWith(self, verdict, check_name):
        self.assertFalse(verdict["pass"], "mutation unexpectedly passed")
        self.assertIn(check_name, failed_checks(verdict), verdict["failed"])

    def test_unparseable_toml(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [("[basis]", "[basis")]).check(), "parse")

    def test_unknown_key_is_a_schema_error(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [("ecutwfc_ry = 30.0", "ecutwfc_ry = 30.0\necut_rho = 120.0")]).check(), "schema")

    def test_system_and_structure_together_is_a_schema_error(self):
        v = Mutated("01-si-scf-lda", [("[pseudopotentials]", '[system]\nname = "x"\nlattice_unit = "bohr"\nlattice_vectors = [[1,0,0],[0,1,0],[0,0,1]]\natoms = []\n\n[pseudopotentials]')]).check()
        self.assertFailsWith(v, "schema")

    def test_wrong_enum_is_a_schema_error(self):
        self.assertFailsWith(Mutated("02-al-metal-smearing", [('mode = "fermi_dirac"', 'mode = "gaussian"')]).check(), "schema")

    def test_wrong_functional(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [('functional = "lda-pz"', 'functional = "pbe"')]).check(), "xc")

    def test_lda_instead_of_pbe_for_materials_project(self):
        self.assertFailsWith(Mutated("04-mgo-pbe-choice", [('functional = "pbe"', 'functional = "lda-pz"')]).check(), "xc")

    def test_coarse_kmesh(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [("kgrid = [4, 4, 4]", "kgrid = [3, 3, 3]")]).check(), "kpoints")

    def test_low_cutoff(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [("ecutwfc_ry = 30.0", "ecutwfc_ry = 15.0")]).check(), "cutoff")

    def test_low_cutoff_with_unit_string(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [("ecutwfc_ry = 30.0", 'cutoff = "10 Ha"')]).check(), "cutoff")

    def test_wrong_lattice_constant(self):
        v = Mutated("01-si-scf-lda", [("[[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]", "[[0.0, 2.75, 2.75], [2.75, 0.0, 2.75], [2.75, 2.75, 0.0]]")]).check()
        self.assertFailsWith(v, "structure")

    def test_wrong_basis_atom(self):
        self.assertFailsWith(Mutated("01-si-scf-lda", [("Si  0.25  0.25  0.25", "Si  0.50  0.50  0.50")]).check(), "structure")

    def test_wrong_species(self):
        v = Mutated("06-gaas-bands-dos", [("As  0.25  0.25  0.25", "Ga  0.25  0.25  0.25"), ('As = "/absolute/path/to/pseudo/As.upf"\n', "")]).check()
        self.assertFailsWith(v, "structure")

    def test_metal_with_fixed_occupations(self):
        v = Mutated("02-al-metal-smearing", [('mode = "fermi_dirac"\nsmearing_ev = 0.1', 'mode = "fixed"')]).check()
        self.assertFailsWith(v, "occupations")

    def test_metal_without_occupations_table(self):
        v = Mutated("02-al-metal-smearing", [('[occupations]\nmode = "fermi_dirac"\nsmearing_ev = 0.1\n', "")]).check()
        self.assertFailsWith(v, "occupations")

    def test_smearing_too_wide(self):
        self.assertFailsWith(Mutated("02-al-metal-smearing", [("smearing_ev = 0.1", "smearing_ha = 0.1")]).check(), "value[@smearing_ev]")

    def test_fixed_moment_prescribes_the_answer(self):
        v = Mutated("03-fe-bcc-magnetic", [('mode = "collinear"', 'mode = "collinear"\ntotal_moment = 2.2')]).check()
        self.assertFailsWith(v, "no_key[spin.total_moment]")

    def test_iron_unpolarized(self):
        v = Mutated("03-fe-bcc-magnetic", [("  magmom=2.5", ""), ('[spin]\nmode = "collinear"\n', "")]).check()
        self.assertFailsWith(v, "spin")
        self.assertIn("initial_moment", failed_checks(v))

    def test_iron_without_start_moment(self):
        self.assertFailsWith(Mutated("03-fe-bcc-magnetic", [("  magmom=2.5", "")]).check(), "initial_moment")

    def test_molecule_with_kmesh(self):
        v = Mutated("05-h2o-molecule-gamma", [("kpoints = [[0.0, 0.0, 0.0]]", "kgrid = [2, 2, 2]")]).check()
        self.assertFailsWith(v, "kpoints")

    def test_molecule_box_too_small(self):
        v = Mutated("05-h2o-molecule-gamma", [("[[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]", "[[6.5, 0.0, 0.0], [0.0, 6.5, 0.0], [0.0, 0.0, 6.5]]")]).check()
        self.assertFailsWith(v, "vacuum")

    def test_molecule_bad_geometry(self):
        self.assertFailsWith(Mutated("05-h2o-molecule-gamma", [("H  6.757  6.586  6.000", "H  6.957  6.786  6.000")]).check(), "structure")

    def test_bands_without_dos(self):
        v = Mutated("06-gaas-bands-dos", [("[dos]\ndos_kgrid = [12, 12, 12]\nsigma_ev = 0.05\nnbands = 24\n", "")]).check()
        self.assertFailsWith(v, "table[dos]")

    def test_relax_requested_but_scf_written(self):
        v = Mutated("07-ch4-ionic-relax", [('type = "relax"', 'type = "scf"')]).check()
        self.assertFailsWith(v, "task")

    def test_loose_force_threshold(self):
        self.assertFailsWith(Mutated("07-ch4-ionic-relax", [("force_tol_ha_bohr = 5e-4", "force_tol_ha_bohr = 5e-2")]).check(), "value[relax.force_tol_ha_bohr]")

    def test_cell_relax_with_ions_only(self):
        v = Mutated("08-diamond-cell-relax", [('mode = "cell"', 'mode = "ions"'), ('type = "cell-relax"', 'type = "relax"'), ('cell_dofs = "isotropic"\n', ""), ("pressure_ha_bohr3 = 0.0\n", ""), ("stress_tol_ha_bohr3 = 1e-6\n", ""), ("rebuild_every = 5\n", "")]).check()
        self.assertFailsWith(v, "value[relax.mode]")
        self.assertIn("task", failed_checks(v))

    def test_cell_relax_under_pressure(self):
        self.assertFailsWith(Mutated("08-diamond-cell-relax", [("pressure_ha_bohr3 = 0.0", "pressure_ha_bohr3 = 1e-4")]).check(), "value[relax.pressure_ha_bohr3]")

    def test_poscar_displacement_dropped(self):
        poscar = (intent("09-poscar-nacl-relax") / "POSCAR").read_text(encoding="utf-8").replace("0.51  0.00  0.00", "0.50  0.00  0.00")
        v = Mutated("09-poscar-nacl-relax", extra={"POSCAR": poscar}).check()
        self.assertFailsWith(v, "structure")

    def test_solvation_missing(self):
        v = Mutated("10-methanol-implicit-water", [('[solvation]\nmodel = "vaspsol"\nepsilon_bulk = 78.4\n', "")]).check()
        self.assertFailsWith(v, "table[solvation]")

    def test_solvation_with_unasked_electrolyte(self):
        v = Mutated("10-methanol-implicit-water", [("epsilon_bulk = 78.4", "epsilon_bulk = 78.4\nkappa_inv_bohr = 0.1")]).check()
        self.assertFailsWith(v, "value[solvation.kappa_inv_bohr]")

    def test_wrong_molecule(self):
        v = Mutated("10-methanol-implicit-water", [("H  6.861982  4.943245  6.000000\n", "")]).check()
        self.assertFailsWith(v, "structure")

    def test_unshifted_one_point_mesh_is_gamma(self):
        # Baseline run 2026-11-30: `kgrid = [1, 1, 1]` without a shift samples
        # Gamma only and must pass a Gamma-only intent; a shifted one must not.
        ref = (intent("05-h2o-molecule-gamma") / "reference.toml").read_text(encoding="utf-8")
        import re
        kline = re.search(r"^(kpoints|kgrid)\s*=.*$", ref, re.M).group(0)
        v = Mutated("05-h2o-molecule-gamma", [(kline, "kgrid = [1, 1, 1]")]).check()
        self.assertTrue(v["pass"], v)
        v = Mutated("05-h2o-molecule-gamma", [(kline, "kgrid = [1, 1, 1]\nkshift = [0.5, 0.5, 0.5]")]).check()
        self.assertFailsWith(v, "kpoints")

    def test_disconnected_fragments_fail(self):
        # Owner review of #68: CH2 + H2O has methanol's composition and every
        # atom has a neighbour, but it is two molecules.
        frag = (
            "C 3.5 6 6\nH 3.5 6.95 6.55\nH 3.5 5.05 6.55\n"
            "O 8.5 6 6\nH 8.5 6.757 6.586\nH 8.5 5.243 6.586\n"
        )
        v = Mutated("10-methanol-implicit-water", [(REF_METHANOL_ATOMS, frag)]).check()
        self.assertFailsWith(v, "structure")

    def test_wrong_topology_fails(self):
        # Same composition, connected, but H on carbon moved to oxygen
        # (C-H 2, O-H 2): not methanol's topology.
        moved = REF_METHANOL_ATOMS.replace("H  4.913728  6.976163  6.000000", "H  5.40  4.84  6.58")
        v = Mutated("10-methanol-implicit-water", [(REF_METHANOL_ATOMS, moved)]).check()
        self.assertFailsWith(v, "structure")

    def test_gc_chemical_potential_in_wrong_unit(self):
        v = Mutated("11-co2-grand-canonical", [("chemical_potential_ev = -5.0", "chemical_potential_ha = -5.0")]).check()
        self.assertFailsWith(v, "value[@chemical_potential_ev]")

    def test_gc_kappa_not_from_concentration(self):
        self.assertFailsWith(Mutated("11-co2-grand-canonical", [("kappa_inv_bohr = 0.055", "kappa_inv_bohr = 0.15")]).check(), "value[solvation.kappa_inv_bohr]")

    def test_mm_sites_left_in_angstrom(self):
        ref = (intent("12-h2o-qmmm-tip3p") / "reference.toml").read_text(encoding="utf-8")
        body = ref.replace("[11.338357, 5.858151, 11.338357]", "[6.0, 3.1, 6.0]").replace(
            "[11.338357, 7.666619, 11.338357]", "[6.0, 4.057, 6.0]").replace("[13.090133, 5.404617, 11.338357]", "[6.927, 2.86, 6.0]")
        self.assertFailsWith(Mutated("12-h2o-qmmm-tip3p", text=body).check(), "structure")

    def test_spce_charges_instead_of_tip3p(self):
        v = Mutated("12-h2o-qmmm-tip3p", [("charge_e = -0.834", "charge_e = -0.8476"), ("charge_e = 0.417", "charge_e = 0.4238"), ("charge_e = 0.417", "charge_e = 0.4238")]).check()
        self.assertFailsWith(v, "value[embedding.mm_charges[].charge_e]")

    def test_rpa_single_cutoff(self):
        self.assertFailsWith(Mutated("13-si-rpa", [("ecut_chi_ha_series = [4.0, 5.0, 6.0, 8.0]", "ecut_chi_ha_series = [8.0]")]).check(), "value[rpa.ecut_chi_ha_series]")

    def test_rpa_coarse_response_mesh(self):
        self.assertFailsWith(Mutated("13-si-rpa", [("k_mesh = [4, 4, 4]", "k_mesh = [2, 2, 2]")]).check(), "value[response.k_mesh]")

    def test_rpa_wrong_task(self):
        self.assertFailsWith(Mutated("13-si-rpa", [('type = "rpa"', 'type = "dielectric"')]).check(), "task")

    def test_mpi_with_threads(self):
        self.assertFailsWith(Mutated("14-si8-mpi-run", [("threads = 1", "threads = 4")]).check(), "value[scf.threads]")

    def test_mpi_primitive_cell_not_what_was_asked(self):
        text = (intent("01-si-scf-lda") / "reference.toml").read_text(encoding="utf-8").replace("2.715", "2.735").replace(
            "Si.pz-vbc.UPF", "Si.upf").replace("lda-pz", "pbe")
        self.assertFailsWith(Mutated("14-si8-mpi-run", text=text).check(), "structure")

    def test_resume_missing(self):
        self.assertFailsWith(Mutated("15-relax-resume", [("resume = true\n", "")]).check(), "value[task.resume]")

    def test_resume_in_other_directory(self):
        self.assertFailsWith(Mutated("15-relax-resume", [('directory = "si8-relax"', 'directory = "si8-relax-2"')]).check(), "value[output.directory]")

    def test_resume_with_changed_threshold(self):
        self.assertFailsWith(Mutated("15-relax-resume", [("force_tol_ha_bohr = 1e-3", "force_tol_ha_bohr = 5e-4")]).check(), "value[relax.force_tol_ha_bohr]")


class EquivalentFormsPass(unittest.TestCase):
    """Different but physically equivalent writings of the reference pass."""

    def test_explicit_system_form_in_bohr_with_other_vectors(self):
        a = 5.43 / checker.BOHR_IN_ANGSTROM / 2
        text = (intent("01-si-scf-lda") / "reference.toml").read_text(encoding="utf-8")
        start, end = text.index("[structure]"), text.index("[pseudopotentials]")
        system = (
            '[system]\nname = "Si"\nlattice_unit = "bohr"\n'
            f"lattice_vectors = [[{-a}, 0.0, {a}], [0.0, {a}, {a}], [{-a}, {a}, 0.0]]\n"
            f'[[system.atoms]]\nspecies = "Si"\ncartesian = [1.0, 1.0, 1.0]\n'
            f'[[system.atoms]]\nspecies = "Si"\ncartesian = [{1.0 - a / 2}, {1.0 + a / 2}, {1.0 + a / 2}]\n\n'
        )
        v = Mutated("01-si-scf-lda", text=text[:start] + system + text[end:]).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_expression_strings_and_atom_order(self):
        v = Mutated("01-si-scf-lda", [
            ("[[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]", '[[0, "5.43/2", "5.43/2"], ["5.43/2", 0, "5.43/2"], ["5.43/2", "5.43/2", 0]]'),
            ("Si  0.00  0.00  0.00\nSi  0.25  0.25  0.25", "Si  1/4  1/4  1/4\nSi  0  0  0"),
        ]).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_conventional_supercell_with_equal_k_density(self):
        text = (intent("14-si8-mpi-run") / "reference.toml").read_text(encoding="utf-8").replace("5.47", "5.43").replace(
            "Si.upf", "Si.pz-vbc.UPF").replace('"pbe"', '"lda-pz"').replace("kgrid = [4, 4, 4]", "kgrid = [3, 3, 3]")
        v = Mutated("01-si-scf-lda", text=text).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_molecule_rotated_and_shifted(self):
        v = Mutated("05-h2o-molecule-gamma", [
            ("O  6.000  6.000  6.000\nH  6.757  6.586  6.000\nH  5.243  6.586  6.000",
             "H  1.000  0.586  0.757\nO  1.000  0.000  0.000\nH  1.000  0.586  -0.757"),
        ]).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_molecule_from_extxyz_file(self):
        xyz = ('3\nLattice="13 0 0 0 13 0 0 0 13" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
               "O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0\n")
        text = (intent("05-h2o-molecule-gamma") / "reference.toml").read_text(encoding="utf-8")
        start, end = text.index("[structure]"), text.index("[pseudopotentials]")
        v = Mutated("05-h2o-molecule-gamma", text=text[:start] + '[structure]\nfile = "h2o.extxyz"\n\n' + text[end:],
                    extra={"h2o.extxyz": xyz}).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_poscar_written_inline_passes_with_warning(self):
        inline = ('[structure]\nlattice_unit = "angstrom"\nlattice = [[5.64, 0, 0], [0, 5.64, 0], [0, 0, 5.64]]\n'
                  'coordinates = "fractional"\natoms = """\n'
                  "Cl 0.51 0 0\nCl 0 0.5 0\nCl 0 0 0.5\nCl 0.5 0.5 0.5\nNa 0 0 0\nNa 0 0.5 0.5\nNa 0.5 0 0.5\nNa 0.5 0.5 0\n" + '"""\n')
        v = Mutated("09-poscar-nacl-relax", [('[structure]\nfile = "POSCAR"\n', inline)]).check()
        self.assertTrue(v["pass"], v["failed"])
        self.assertTrue(any("structure file" in w for w in v["warnings"]))

    def test_iron_lattice_within_tolerance_and_seed_key(self):
        v = Mutated("03-fe-bcc-magnetic", [("1.43", "1.4165"), ("1.43", "1.4165"), ("1.43", "1.4165"), ("1.43", "1.4165"),
                                           ("1.43", "1.4165"), ("1.43", "1.4165"), ("1.43", "1.4165"), ("1.43", "1.4165"),
                                           ("1.43", "1.4165"), ("  magmom=2.5", ""), ('mode = "collinear"', 'mode = "collinear"\ninitial_moment_seed = 3.0')]).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_smearing_in_kelvin(self):
        v = Mutated("02-al-metal-smearing", [("smearing_ev = 0.1", "smearing_kelvin = 1000.0")]).check()
        self.assertTrue(v["pass"], v["failed"])

    def test_unlisted_extra_key_is_only_a_warning(self):
        v = Mutated("01-si-scf-lda", [("ecutwfc_ry = 30.0", "ecutwfc_ry = 30.0\nfft_grid = [24, 24, 24]")]).check()
        self.assertTrue(v["pass"], v["failed"])
        self.assertTrue(any("basis.fft_grid" in w for w in v["warnings"]))


class AnswerChecks(unittest.TestCase):
    def test_soft_checks_never_change_the_verdict(self):
        v = Mutated("14-si8-mpi-run").check(answer="Run with: mpirun -np 4 target/release/baandi run input.toml")
        self.assertTrue(v["pass"])
        status = {a["id"]: a["status"] for a in v["answer_checks"]}
        self.assertEqual(status, {"mpirun": "stated", "mpi_build": "not_stated"})

    def test_not_checked_without_answer(self):
        v = Mutated("14-si8-mpi-run").check()
        self.assertTrue(all(a["status"] == "not_checked" for a in v["answer_checks"]))


class Helpers(unittest.TestCase):
    def test_expression_rules(self):
        self.assertAlmostEqual(checker.eval_expr("2^3^2"), 64.0)
        self.assertAlmostEqual(checker.eval_expr("-2^2"), 4.0)
        self.assertAlmostEqual(checker.eval_expr("sqrt(3)/2*pi"), 3 ** 0.5 / 2 * 3.141592653589793)
        self.assertAlmostEqual(checker.quantity("0.5*30 Ry", checker._ENERGY_UNITS_RY), 15.0)
        self.assertAlmostEqual(checker.quantity("30Ry", checker._ENERGY_UNITS_RY), 30.0)
        with self.assertRaises(checker.CheckError):
            checker.eval_expr("a/2")

    def test_builtin_toml_parser(self):
        text = ('a = 1\nb = "x\\ty"\nc = \'lit\'\nd = [1, 2.5,\n  -3e2, ] # c\n'
                'e = { f = true, g.h = "i" }\nm = """\nl1\nl2"""\n[t.u]\nv = 1_000\n[[w]]\nx = 1\n[[w]]\nx = 2\n')
        got = checker._TomlParser(text).parse()
        self.assertEqual(got, {"a": 1, "b": "x\ty", "c": "lit", "d": [1, 2.5, -300.0],
                               "e": {"f": True, "g": {"h": "i"}}, "m": "l1\nl2", "t": {"u": {"v": 1000}},
                               "w": [{"x": 1}, {"x": 2}]})
        with self.assertRaises(checker.CheckError):
            checker._TomlParser("a = 1\na = 2\n").parse()

    def test_builtin_parser_agrees_on_references(self):
        for d in sorted(INTENTS.iterdir()):
            for f in ("reference.toml", "spec.toml"):
                text = (d / f).read_text(encoding="utf-8")
                self.assertEqual(checker._TomlParser(text).parse(), checker.loads_toml(text), f"{d.name}/{f}")

    def test_builtin_schema_validator_on_references(self):
        for d in sorted(INTENTS.iterdir()):
            errors = []
            checker._validate(checker.load_toml(d / "reference.toml"), SCHEMA, SCHEMA, "$", errors)
            self.assertEqual(errors, [], d.name)

    def test_extract_toml_block(self):
        self.assertEqual(run_eval.extract_toml("x\n```toml\na = 1\n```\n```toml\nb = 2\n```\n"), "b = 2\n")

    def test_prompt_contains_intent_and_files(self):
        p = run_eval.build_prompt(intent("09-poscar-nacl-relax"), "", "/w")
        self.assertIn("POSCAR", p)
        self.assertIn((intent("09-poscar-nacl-relax") / "intent.md").read_text(encoding="utf-8"), p)
        self.assertEqual(run_eval.guide_text("none"), "")
        self.assertIn("docs/reference/input-keys.md", run_eval.guide_text("docs"))


class DryRun(unittest.TestCase):
    def test_dry_run_scores_fifteen(self):
        out = tempfile.mkdtemp(prefix="i6-dry-")
        try:
            report = run_eval.evaluate(run_eval.main.__globals__["argparse"].Namespace(
                out=out, guide="none", intent=[], dry_run=True, agent_cmd=None, baandi=None, pseudo_dir=[], timeout=1.0))
            self.assertEqual(report["summary"]["pass"], 15)
            self.assertEqual(report["summary"]["total"], 15)
            self.assertTrue((Path(out) / "scores.json").is_file())
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_agent_template_runs_a_command(self):
        out = tempfile.mkdtemp(prefix="i6-agent-")
        try:
            # a stand-in "agent" that copies the reference into {output}
            ref = intent("01-si-scf-lda") / "reference.toml"
            cmd = f"{sys.executable} -I -c \"import shutil,sys; shutil.copyfile(sys.argv[1], sys.argv[2]); print('cutoff 30 Ry, Si.pz-vbc.UPF')\" {ref} {{output}}"
            report = run_eval.evaluate(run_eval.main.__globals__["argparse"].Namespace(
                out=out, guide="none", intent=["01"], dry_run=False, agent_cmd=cmd, baandi=None, pseudo_dir=[], timeout=60.0))
            self.assertEqual(report["summary"]["pass"], 1)
            self.assertEqual(report["summary"]["assumptions_stated"], 2)
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
