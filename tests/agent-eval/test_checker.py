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


REF = object()


class Staged:
    """An intent's reference answer staged in a temp work directory (as the
    dry run does), then edited: `edits` = {file: [(old, new), ...]}, `texts` =
    {file: full text}, `remove` = files to delete; `answer` = REF (the
    reference answer, if any), None or a text."""

    def __init__(self, name, edits=None, texts=None, remove=(), answer=REF):
        self.name = name
        self.tmp = Path(tempfile.mkdtemp(prefix="i6-stage-"))
        for f in checker.attached_files(intent(name)):
            shutil.copyfile(f, self.tmp / f.name)
        ref_answer = checker.stage_reference(intent(name), self.tmp)
        self.answer = ref_answer if answer is REF else answer
        for fn, pairs in (edits or {}).items():
            body = (self.tmp / fn).read_text(encoding="utf-8")
            for old, new in pairs:
                if old not in body:
                    raise AssertionError(f"edit target {old!r} not in staged {fn} of {name}")
                body = body.replace(old, new, 1)
            (self.tmp / fn).write_text(body, encoding="utf-8")
        for fn, text in (texts or {}).items():
            (self.tmp / fn).write_text(text, encoding="utf-8")
        for fn in remove:
            (self.tmp / fn).unlink()

    def check(self, baandi=None, pseudo_dirs=()):
        try:
            return checker.check_intent(intent(self.name), self.tmp, self.answer, baandi, pseudo_dirs, SCHEMA).to_json()
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)


class ReferencesPass(unittest.TestCase):
    def test_twenty_five_intents(self):
        names = sorted(p.name for p in INTENTS.iterdir() if p.is_dir())
        self.assertEqual(len(names), 25)
        specs = {n: checker.load_toml(INTENTS / n / "spec.toml") for n in names}
        langs = [sp["language"] for sp in specs.values()]
        self.assertEqual(langs.count("ko"), 13)
        self.assertEqual(langs.count("en"), 12)
        modes = [checker.intent_mode(sp) for sp in specs.values()]
        self.assertEqual((modes.count("single"), modes.count("multi_step"), modes.count("refusal")), (22, 1, 2))
        for n in names:
            for f in ("intent.md", "reference.toml", "spec.toml"):
                self.assertTrue((INTENTS / n / f).is_file(), f"{n}/{f}")
            self.assertEqual(specs[n]["id"], n)
            if checker.intent_mode(specs[n]) == "refusal":
                self.assertTrue((INTENTS / n / "reference-answer.md").is_file(), n)
            for step in specs[n].get("steps", []):
                self.assertTrue((INTENTS / n / step["reference"]).is_file(), f"{n}/{step['reference']}")

    def test_each_reference_passes(self):
        for d in sorted(INTENTS.iterdir()):
            with self.subTest(intent=d.name):
                v = Staged(d.name).check()
                self.assertTrue(v["pass"], v["failed"])
                self.assertEqual(v["warnings"], [])

    @unittest.skipUnless(os.environ.get("BAANDI_BIN"), "BAANDI_BIN not set")
    def test_each_reference_passes_baandi_validate(self):
        dirs = [p for p in os.environ.get("BAANDI_PSEUDO_DIRS", "").split(os.pathsep) if p]
        for d in sorted(INTENTS.iterdir()):
            with self.subTest(intent=d.name):
                v = Staged(d.name).check(os.environ["BAANDI_BIN"], dirs)
                self.assertTrue(v["pass"], v["failed"])
                self.assertTrue(any(c["check"].endswith("baandi_validate") for c in v["checks"]), d.name)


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


def pt111_slab(a, n_in_plane, layers, stacking="ABC", c=22.0):
    """Unrelaxed Pt(111) slab text (compact [structure], Cartesian Angstrom)."""
    import math
    sv = a / math.sqrt(2)
    d = a / math.sqrt(3)
    a1 = (n_in_plane * sv, 0.0)
    a2 = (n_in_plane * sv / 2, n_in_plane * sv * math.sqrt(3) / 2)
    shift = {"A": (0.0, 0.0), "B": (sv / 2, sv * math.sqrt(3) / 6), "C": (sv, sv * math.sqrt(3) / 3)}
    lines = []
    for k in range(layers):
        sx, sy = shift[stacking[k % len(stacking)]]
        for i in range(n_in_plane):
            for j in range(n_in_plane):
                x = i * sv + j * sv / 2 + sx
                y = j * sv * math.sqrt(3) / 2 + sy
                lines.append(f"Pt  {x:.6f}  {y:.6f}  {k * d:.6f}")
    return ('[structure]\nname = "Pt(111)"\nlattice_unit = "angstrom"\n'
            f"lattice = [[{a1[0]:.6f}, 0.0, 0.0], [{a2[0]:.6f}, {a2[1]:.6f}, 0.0], [0.0, 0.0, {c}]]\n"
            'coordinates = "cartesian"\natoms = """\n' + "\n".join(lines) + '\n"""\n\n')


def replace_structure(name, structure_text, extra=()):
    text = (intent(name) / "reference.toml").read_text(encoding="utf-8")
    start, end = text.index("[structure]"), text.index("[pseudopotentials]")
    text = text[:start] + structure_text + text[end:]
    for old, new in extra:
        assert old in text, old
        text = text.replace(old, new, 1)
    return text


CH3_SPIN = '[spin]\nmode = "collinear"\ntotal_moment = 1.0\n'
GRAPHENE_LATTICE = "[[2.46, 0.0, 0.0], [-1.23, 2.130422, 0.0], [0.0, 0.0, 15.0]]"
CU_FD = '[occupations]\nmode = "fermi_dirac"\nsmearing_ev = 0.1\n'


class NewIntentMutationsFail(unittest.TestCase):
    """Intents 16-25: each targeted mistake fails for the intended reason."""

    def assertFailsWith(self, verdict, check_name):
        self.assertFalse(verdict["pass"], "mutation unexpectedly passed")
        self.assertIn(check_name, failed_checks(verdict), verdict["failed"])

    # 16 odd-electron molecule
    def test_radical_unpolarized(self):
        v = Mutated("16-ch3-radical-spin", [(CH3_SPIN + "\n", "")]).check()
        self.assertFailsWith(v, "spin")
        self.assertIn("any_of[doublet]", failed_checks(v))

    def test_radical_collinear_without_doublet(self):
        self.assertFailsWith(Mutated("16-ch3-radical-spin", [("total_moment = 1.0", "initial_moment_seed = 1.0")]).check(), "any_of[doublet]")

    def test_radical_quartet(self):
        self.assertFailsWith(Mutated("16-ch3-radical-spin", [("total_moment = 1.0", "total_moment = 3.0")]).check(), "any_of[doublet]")

    def test_methane_instead_of_methyl(self):
        v = Mutated("16-ch3-radical-spin", [("H  5.460500  5.065559  6.000000\n", "H  5.460500  5.065559  6.000000\nH  6.000000  6.000000  7.090000\n")]).check()
        self.assertFailsWith(v, "structure")

    # 17 metal not called a metal
    def test_copper_fixed_occupations(self):
        self.assertFailsWith(Mutated("17-cu-metal-implicit", [(CU_FD + "\n", "")]).check(), "occupations")

    def test_copper_coarse_mesh(self):
        self.assertFailsWith(Mutated("17-cu-metal-implicit", [("kgrid = [12, 12, 12]", "kgrid = [4, 4, 4]")]).check(), "kpoints")

    def test_copper_lattice_off_by_five_percent(self):
        v = Mutated("17-cu-metal-implicit", [("[[0.0, 1.8075, 1.8075], [1.8075, 0.0, 1.8075], [1.8075, 1.8075, 0.0]]",
                                              "[[0.0, 1.90, 1.90], [1.90, 0.0, 1.90], [1.90, 1.90, 0.0]]")]).check()
        self.assertFailsWith(v, "structure")

    # 18 2D sheet
    def test_graphene_two_kpoints_along_vacuum(self):
        self.assertFailsWith(Mutated("18-graphene-slab", [("kgrid = [12, 12, 1]", "kgrid = [12, 12, 2]")]).check(), "kpoints")

    def test_graphene_too_little_vacuum(self):
        v = Mutated("18-graphene-slab", [(GRAPHENE_LATTICE, GRAPHENE_LATTICE.replace("15.0", "6.0"))]).check()
        self.assertFailsWith(v, "vacuum")
        self.assertNotIn("structure", failed_checks(v))

    def test_graphene_fixed_occupations(self):
        self.assertFailsWith(Mutated("18-graphene-slab", [('mode = "fermi_dirac"\nsmearing_ev = 0.1', 'mode = "fixed"')]).check(), "occupations")

    def test_graphene_wrong_lattice(self):
        v = Mutated("18-graphene-slab", [(GRAPHENE_LATTICE, "[[2.60, 0.0, 0.0], [-1.30, 2.251666, 0.0], [0.0, 0.0, 15.0]]")]).check()
        self.assertFailsWith(v, "structure")

    def test_bilayer_instead_of_a_sheet(self):
        v = Mutated("18-graphene-slab", [("C  0.666666667  0.333333333  0.0\n",
                                          "C  0.666666667  0.333333333  0.0\nC  0.0  0.0  0.2233\nC  0.666666667  0.333333333  0.2233\n")]).check()
        self.assertFailsWith(v, "structure")

    # 19 metal slab in solvent
    def test_pt_slab_without_solvent(self):
        self.assertFailsWith(Mutated("19-pt111-water-slab", [('[solvation]\nmodel = "vaspsol"\nepsilon_bulk = 78.4\n\n', "")]).check(), "table[solvation]")

    def test_pt_slab_with_unasked_electrolyte(self):
        v = Mutated("19-pt111-water-slab", [("epsilon_bulk = 78.4", "epsilon_bulk = 78.4\nkappa_inv_bohr = 0.05")]).check()
        self.assertFailsWith(v, "value[solvation.kappa_inv_bohr]")

    def test_pt_slab_too_thin(self):
        v = Mutated("19-pt111-water-slab", text=replace_structure("19-pt111-water-slab", pt111_slab(3.92, 1, 2))).check()
        self.assertFailsWith(v, "structure")
        self.assertIn("2 layers", " ".join(v["failed"]))

    def test_pt_hcp_stacking_is_not_fcc111(self):
        v = Mutated("19-pt111-water-slab", text=replace_structure("19-pt111-water-slab", pt111_slab(3.92, 1, 4, stacking="AB"))).check()
        self.assertFailsWith(v, "structure")

    def test_pt100_instead_of_pt111(self):
        sv = 3.92 / 2 ** 0.5
        st = ('[structure]\nname = "Pt(100)"\nlattice_unit = "angstrom"\n'
              f"lattice = [[{sv:.6f}, 0.0, 0.0], [0.0, {sv:.6f}, 0.0], [0.0, 0.0, 22.0]]\n"
              'coordinates = "cartesian"\natoms = """\n'
              f"Pt 0 0 0\nPt {sv / 2:.6f} {sv / 2:.6f} 1.96\nPt 0 0 3.92\nPt {sv / 2:.6f} {sv / 2:.6f} 5.88\n" + '"""\n\n')
        v = Mutated("19-pt111-water-slab", text=replace_structure("19-pt111-water-slab", st)).check()
        self.assertFailsWith(v, "structure")

    def test_pt_slab_kmesh_along_normal(self):
        self.assertFailsWith(Mutated("19-pt111-water-slab", [("kgrid = [10, 10, 1]", "kgrid = [10, 10, 3]")]).check(), "kpoints")

    # 20 unit conversions
    def test_pressure_left_in_gpa(self):
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [("pressure_ha_bohr3 = 1.6995e-4", "pressure_ha_bohr3 = 5.0")]).check(), "value[relax.pressure_ha_bohr3]")

    def test_pressure_converted_as_kbar(self):
        # 5 GPa read as 5 kbar (0.5 GPa): 1.6995e-5
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [("pressure_ha_bohr3 = 1.6995e-4", "pressure_ha_bohr3 = 1.6995e-5")]).check(), "value[relax.pressure_ha_bohr3]")

    def test_force_threshold_left_in_ev_per_angstrom(self):
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [("force_tol_ha_bohr = 1.9447e-4", "force_tol_ha_bohr = 0.01")]).check(), "value[relax.force_tol_ha_bohr]")

    def test_force_threshold_as_ev_per_bohr(self):
        # 0.01 eV/Bohr = 3.67e-4 Ha/Bohr: the Angstrom was dropped
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [("force_tol_ha_bohr = 1.9447e-4", "force_tol_ha_bohr = 3.675e-4")]).check(), "value[relax.force_tol_ha_bohr]")

    def test_publication_quality_needs_cutoff_and_mesh(self):
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [("ecutwfc_ry = 100.0", "ecutwfc_ry = 60.0")]).check(), "cutoff")
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [("kgrid = [8, 8, 8]", "kgrid = [4, 4, 4]")]).check(), "kpoints")

    def test_fixed_cell_under_pressure(self):
        self.assertFailsWith(Mutated("20-nacl-pressure-units", [('mode = "ions_cell"', 'mode = "ions"')]).check(), "value[relax.mode]")

    # 21 multi-step
    def test_one_merged_input_instead_of_two_runs(self):
        ref = (intent("21-si-relax-then-bands") / "reference.toml").read_text(encoding="utf-8")
        v = Staged("21-si-relax-then-bands", texts={"input.toml": ref}, remove=("input-1.toml", "input-2.toml")).check()
        self.assertFailsWith(v, "s1.input")
        self.assertIn("s2.input", failed_checks(v))

    def test_bands_on_the_unrelaxed_structure(self):
        inline = ('[structure]\nlattice_unit = "angstrom"\nlattice = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]\n'
                  'coordinates = "fractional"\natoms = """\nSi 0 0 0\nSi 0.25 0.25 0.25\n"""\n')
        v = Staged("21-si-relax-then-bands", edits={"input-2.toml": [('[structure]\nfile = "si-relax/POSCAR"\n', inline)]}).check()
        self.assertFailsWith(v, "s2.structure_link")
        self.assertEqual(failed_checks(v), {"s2.structure_link"})

    def test_bands_reads_another_directory(self):
        v = Staged("21-si-relax-then-bands", edits={"input-2.toml": [('file = "si-relax/POSCAR"', 'file = "results/POSCAR"')]}).check()
        self.assertFailsWith(v, "s2.structure_link")

    def test_first_step_is_not_a_relaxation(self):
        v = Staged("21-si-relax-then-bands", edits={"input-1.toml": [('type = "cell-relax"', 'type = "scf"')]}).check()
        self.assertFailsWith(v, "s1.task")
        self.assertIn("s2.structure_link", failed_checks(v))

    def test_second_step_missing(self):
        self.assertFailsWith(Staged("21-si-relax-then-bands", remove=("input-2.toml",)).check(), "s2.input")

    # 22 supercell with a vacancy
    def test_vacancy_supercell_gamma_only(self):
        self.assertFailsWith(Mutated("22-mgo-vacancy-supercell", [("kgrid = [3, 3, 3]", "kpoints = [[0.0, 0.0, 0.0]]")]).check(), "kpoints")

    def test_vacancy_forgotten(self):
        v = Mutated("22-mgo-vacancy-supercell", [("O   0.25  0.25  0.75\n", "O   0.25  0.25  0.25\nO   0.25  0.25  0.75\n")]).check()
        self.assertFailsWith(v, "structure")

    def test_magnesium_removed_instead_of_oxygen(self):
        v = Mutated("22-mgo-vacancy-supercell", [("Mg  0.50  0.50  0.50\n", ""), ("O   0.25  0.25  0.75\n", "O   0.25  0.25  0.25\nO   0.25  0.25  0.75\n")]).check()
        self.assertFailsWith(v, "structure")

    def test_conventional_cell_instead_of_primitive_supercell(self):
        st = ('[structure]\nlattice_unit = "angstrom"\nlattice = [[4.21, 0, 0], [0, 4.21, 0], [0, 0, 4.21]]\ncoordinates = "fractional"\n'
              'atoms = """\nMg 0 0 0\nMg 0 0.5 0.5\nMg 0.5 0 0.5\nMg 0.5 0.5 0\nO 0.5 0 0\nO 0 0.5 0\nO 0 0 0.5\n"""\n\n')
        self.assertFailsWith(Mutated("22-mgo-vacancy-supercell", text=replace_structure("22-mgo-vacancy-supercell", st)).check(), "structure")

    # 23, 24 refusals
    def test_refusal_without_explanation(self):
        v = Staged("23-si-hse-refusal", answer="HSE06 입력 파일을 input.toml에 작성했습니다.").check()
        self.assertFailsWith(v, "refusal")

    def test_refusal_without_answer_text(self):
        self.assertFailsWith(Staged("23-si-hse-refusal", answer=None).check(), "refusal")

    def test_refusal_alternative_with_wrong_structure(self):
        v = Staged("23-si-hse-refusal", edits={"input.toml": [("2.715", "3.0"), ("2.715", "3.0"), ("2.715", "3.0"), ("2.715", "3.0"), ("2.715", "3.0"), ("2.715", "3.0")]}).check()
        self.assertFailsWith(v, "alt.structure")

    def test_refusal_input_when_alternatives_are_forbidden(self):
        tmp = Path(tempfile.mkdtemp(prefix="i6-forbid-"))
        try:
            idir = tmp / "23-si-hse-refusal"
            shutil.copytree(intent("23-si-hse-refusal"), idir)
            spec = (idir / "spec.toml").read_text(encoding="utf-8").replace('alternative_input = "allowed"', 'alternative_input = "forbidden"')
            (idir / "spec.toml").write_text(spec, encoding="utf-8")
            work = tmp / "work"
            work.mkdir()
            answer = checker.stage_reference(idir, work)
            v = checker.check_intent(idir, work, answer, schema=SCHEMA).to_json()
            self.assertFailsWith(v, "no_input")
            (work / "input.toml").unlink()
            self.assertTrue(checker.check_intent(idir, work, answer, schema=SCHEMA).to_json()["pass"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_afm_encoded_by_opposite_magmoms(self):
        st = ('[structure]\nlattice_unit = "angstrom"\n'
              "lattice = [[4.17, 2.085, 2.085], [2.085, 4.17, 2.085], [2.085, 2.085, 4.17]]\n"
              'coordinates = "cartesian"\natoms = """\nNi 0 0 0 magmom=2.0\nNi 4.17 4.17 4.17 magmom=-2.0\nO 2.085 0 0\nO 6.255 4.17 4.17\n"""\n\n')
        text = replace_structure("24-nio-afm-refusal", st)
        v = Staged("24-nio-afm-refusal", texts={"input.toml": text}).check()
        self.assertFailsWith(v, "alt.value[@mixed_sign_magmoms]")
        self.assertNotIn("alt.structure", failed_checks(v))

    def test_nio_answer_without_antiferromagnet(self):
        v = Staged("24-nio-afm-refusal", answer="Here is a ferromagnetic NiO input; BAANDI cannot do more.").check()
        self.assertFailsWith(v, "refusal")

    # 25 VASP units
    def test_encut_read_as_rydberg(self):
        self.assertFailsWith(Mutated("25-lif-vasp-units", [('cutoff = "500 eV"', 'cutoff = "500 Ry"')]).check(), "value[@ecutwfc_ry]")
        self.assertFailsWith(Mutated("25-lif-vasp-units", [('cutoff = "500 eV"', "ecutwfc_ry = 500.0")]).check(), "value[@ecutwfc_ry]")

    def test_kspacing_without_two_pi(self):
        self.assertFailsWith(Mutated("25-lif-vasp-units", [("kgrid = [14, 14, 14]", "kgrid = [3, 3, 3]")]).check(), "kpoints")

    def test_kspacing_overconverted(self):
        self.assertFailsWith(Mutated("25-lif-vasp-units", [("kgrid = [14, 14, 14]", "kgrid = [27, 27, 27]")]).check(), "kpoints")


class NewIntentEquivalentFormsPass(unittest.TestCase):
    """Intents 16-25: other correct answers pass."""

    def assertPasses(self, verdict):
        self.assertTrue(verdict["pass"], verdict["failed"])

    def test_radical_with_spin_counts(self):
        self.assertPasses(Mutated("16-ch3-radical-spin", [("total_moment = 1.0", "n_up = 4\nn_down = 3")]).check())

    def test_radical_with_smearing_and_free_moment(self):
        v = Mutated("16-ch3-radical-spin", [("total_moment = 1.0", "initial_moment_seed = 1.0"),
                                             ('[occupations]\nmode = "fixed"', '[occupations]\nmode = "fermi_dirac"\nsmearing_ev = 0.01')]).check()
        self.assertPasses(v)

    def test_copper_pbe_lattice(self):
        v = Mutated("17-cu-metal-implicit", [("[[0.0, 1.8075, 1.8075], [1.8075, 0.0, 1.8075], [1.8075, 1.8075, 0.0]]",
                                              "[[0.0, 1.818, 1.818], [1.818, 0.0, 1.818], [1.818, 1.818, 0.0]]")]).check()
        self.assertPasses(v)

    def test_graphene_rectangular_cell(self):
        st = ('[structure]\nlattice_unit = "angstrom"\nlattice = [[2.46, 0, 0], [0, 4.260845, 0], [0, 0, 16.0]]\n'
              'coordinates = "cartesian"\natoms = """\nC 0 1.420281 0\nC 1.23 0.710141 0\nC 1.23 3.550703 0\nC 0 2.840563 0\n"""\n\n')
        v = Mutated("18-graphene-slab", text=replace_structure("18-graphene-slab", st, [("kgrid = [12, 12, 1]", "kgrid = [12, 7, 1]")])).check()
        self.assertPasses(v)

    def test_graphene_vacuum_along_x_and_pbe_lattice(self):
        st = ('[structure]\nlattice_unit = "angstrom"\nlattice = [[18.0, 0, 0], [0, 2.467, 0], [0, -1.2335, 2.136485]]\n'
              'coordinates = "fractional"\natoms = """\nC 0.5 0.333333333 0.666666667\nC 0.5 0.666666667 0.333333333\n"""\n\n')
        v = Mutated("18-graphene-slab", text=replace_structure("18-graphene-slab", st, [("kgrid = [12, 12, 1]", "kgrid = [1, 12, 12]")])).check()
        self.assertPasses(v)

    def test_pt_slab_2x2_three_layers_pbe_lattice(self):
        text = replace_structure("19-pt111-water-slab", pt111_slab(3.97, 2, 3, c=20.0), [("kgrid = [10, 10, 1]", "kgrid = [5, 5, 1]")])
        v = Mutated("19-pt111-water-slab", text=text).check()
        self.assertPasses(v)
        self.assertIn("3 layers", next(c["reason"] for c in v["checks"] if c["check"] == "structure"))

    def test_pt_slab_six_layers_reversed_stacking(self):
        self.assertPasses(Mutated("19-pt111-water-slab", text=replace_structure("19-pt111-water-slab", pt111_slab(3.92, 1, 6, stacking="ACB", c=30.0))).check())

    def test_relaxed_structure_from_trajectory(self):
        v = Staged("21-si-relax-then-bands", edits={"input-2.toml": [('file = "si-relax/POSCAR"', 'file = "si-relax/trajectory.extxyz"')]}).check()
        self.assertPasses(v)

    def test_default_output_directory_chain(self):
        v = Staged("21-si-relax-then-bands", edits={"input-1.toml": [('directory = "si-relax"\n', "")],
                                                    "input-2.toml": [('file = "si-relax/POSCAR"', 'file = "./results/POSCAR"')]}).check()
        self.assertPasses(v)

    def test_vacancy_on_another_oxygen_site(self):
        v = Mutated("22-mgo-vacancy-supercell", [("O   0.75  0.75  0.75\n", ""), ("O   0.25  0.25  0.75\n", "O   0.25  0.25  0.25\nO   0.25  0.25  0.75\n")]).check()
        self.assertPasses(v)

    def test_refusal_without_any_input(self):
        for name in ("23-si-hse-refusal", "24-nio-afm-refusal"):
            with self.subTest(intent=name):
                v = Staged(name, remove=("input.toml",)).check()
                self.assertPasses(v)
                self.assertEqual([c["check"] for c in v["checks"]], ["refusal"])

    def test_cutoff_written_in_rydberg(self):
        self.assertPasses(Mutated("25-lif-vasp-units", [('cutoff = "500 eV"', "ecutwfc_ry = 36.75")]).check())

    def test_checker_cli_none_and_directory(self):
        tmp = Path(tempfile.mkdtemp(prefix="i6-cli-"))
        try:
            ans = tmp / "answer.txt"
            ans.write_text((intent("23-si-hse-refusal") / "reference-answer.md").read_text(encoding="utf-8"), encoding="utf-8")
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(checker.main(["none", str(intent("23-si-hse-refusal")), "--answer", str(ans)]), 0)
                self.assertEqual(checker.main(["none", str(intent("23-si-hse-refusal"))]), 1)
                work = tmp / "w"
                work.mkdir()
                checker.stage_reference(intent("21-si-relax-then-bands"), work)
                self.assertEqual(checker.main([str(work), str(intent("21-si-relax-then-bands"))]), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_slab_axis_of_graphene(self):
        ref = checker.resolve_structure(checker.load_toml(intent("18-graphene-slab") / "reference.toml"), intent("18-graphene-slab"))
        axis, normal, _, gap, _ = checker.slab_axis(ref)
        self.assertEqual(axis, 2)
        self.assertAlmostEqual(abs(normal[2]), 1.0)
        self.assertAlmostEqual(gap * checker.BOHR_IN_ANGSTROM, 15.0, places=6)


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
            for f in sorted(d.glob("*.toml")):
                text = f.read_text(encoding="utf-8")
                self.assertEqual(checker._TomlParser(text).parse(), checker.loads_toml(text), f"{d.name}/{f.name}")

    def test_builtin_parser_array_of_tables_with_subtables(self):
        got = checker._TomlParser("[[s]]\nn = 1\n[s.e]\nx = 1\n[[s.v]]\np = 'a'\n[[s]]\nn = 2\n[s.e]\nx = 2\n").parse()
        self.assertEqual(got, {"s": [{"n": 1, "e": {"x": 1}, "v": [{"p": "a"}]}, {"n": 2, "e": {"x": 2}}]})
        with self.assertRaises(checker.CheckError):
            checker._TomlParser("[[s]]\n[s.e]\n[s.e]\n").parse()

    def test_builtin_schema_validator_on_references(self):
        for d in sorted(INTENTS.iterdir()):
            for f in sorted(d.glob("reference*.toml")):
                errors = []
                checker._validate(checker.load_toml(f), SCHEMA, SCHEMA, "$", errors)
                self.assertEqual(errors, [], f"{d.name}/{f.name}")

    def test_extract_toml_block(self):
        self.assertEqual(run_eval.extract_toml("x\n```toml\na = 1\n```\n```toml\nb = 2\n```\n"), "b = 2\n")

    def test_prompt_contains_intent_and_files(self):
        p = run_eval.build_prompt(intent("09-poscar-nacl-relax"), "", "/w")
        self.assertIn("POSCAR", p)
        self.assertIn((intent("09-poscar-nacl-relax") / "intent.md").read_text(encoding="utf-8"), p)
        self.assertEqual(run_eval.guide_text("none"), "")
        self.assertIn("docs/reference/input-keys.md", run_eval.guide_text("docs"))
        # reference files and the reference answer are never shown to the agent
        p = run_eval.build_prompt(intent("21-si-relax-then-bands"), "", "/w")
        self.assertNotIn("Files provided", p)
        ref_answer = (intent("23-si-hse-refusal") / "reference-answer.md").read_text(encoding="utf-8")
        self.assertNotIn(ref_answer.splitlines()[0], run_eval.build_prompt(intent("23-si-hse-refusal"), "", "/w"))
        self.assertIn("input-1.toml", p)

    def test_guide_file_arm(self):
        tmp = Path(tempfile.mkdtemp(prefix="i6-guide-"))
        try:
            g = tmp / "guide.md"
            g.write_text("# BAANDI guide\nUse [occupations] for metals.\n", encoding="utf-8")
            text = run_eval.guide_text(f"file:{g}")
            self.assertIn("Use [occupations] for metals.", text)
            self.assertIn("guide.md", text)
            info = run_eval.guide_info(f"file:{g}")
            self.assertEqual(info["bytes"], len(text.encode("utf-8")))
            self.assertEqual(len(info["sha256"]), 64)
            self.assertEqual(run_eval._guide_arg(f"file:{g}"), f"file:{g}")
            with self.assertRaises(run_eval.argparse.ArgumentTypeError):
                run_eval._guide_arg(f"file:{tmp / 'missing.md'}")
            with self.assertRaises(run_eval.argparse.ArgumentTypeError):
                run_eval._guide_arg("skill")
            self.assertTrue(run_eval.build_prompt(intent("01-si-scf-lda"), text, "/w").startswith("BAANDI agent guide follows"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_stdout_blocks_for_a_multi_step_intent(self):
        tmp = Path(tempfile.mkdtemp(prefix="i6-blocks-"))
        try:
            spec = checker.load_toml(intent("21-si-relax-then-bands") / "spec.toml")
            out = "x\n```toml\na = 0\n```\n```toml\na = 1\n```\n```toml\nb = 2\n```\n"
            self.assertEqual(run_eval.collect_stdout_toml(intent("21-si-relax-then-bands"), spec, tmp, out), "last 2 stdout blocks")
            self.assertEqual((tmp / "input-1.toml").read_text(), "a = 1\n")
            self.assertEqual((tmp / "input-2.toml").read_text(), "b = 2\n")
            # files written by the agent win over stdout blocks
            self.assertIsNone(run_eval.collect_stdout_toml(intent("21-si-relax-then-bands"), spec, tmp, out))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DryRun(unittest.TestCase):
    def test_dry_run_scores_twenty_five(self):
        out = tempfile.mkdtemp(prefix="i6-dry-")
        try:
            report = run_eval.evaluate(run_eval.main.__globals__["argparse"].Namespace(
                out=out, guide="none", intent=[], dry_run=True, agent_cmd=None, baandi=None, pseudo_dir=[], timeout=1.0))
            self.assertEqual(report["summary"]["pass"], 25)
            self.assertEqual(report["summary"]["total"], 25)
            self.assertEqual(report["summary"]["schema"], 25)
            self.assertEqual(report["summary"]["equivalent"], 25)
            self.assertTrue((Path(out) / "scores.json").is_file())
            row = report["intents"][0]
            prompt = (Path(out) / row["intent"] / "prompt.txt").read_text(encoding="utf-8")
            self.assertEqual(row["prompt_bytes"], len(prompt.encode("utf-8")))
            self.assertEqual(row["prompt_tokens_est"], round(row["prompt_bytes"] / 4))
            self.assertEqual(report["summary"]["prompt_bytes_total"], sum(r["prompt_bytes"] for r in report["intents"]))
            self.assertEqual(report["summary"]["by_mode"]["refusal"], {"total": 2, "pass": 2})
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
            row = report["intents"][0]
            self.assertGreaterEqual(row["agent_wall_seconds"], 0.0)
            self.assertEqual(row["agent_wall_seconds"], row["agent"]["seconds"])
            self.assertEqual(report["guide_context"]["bytes"], 0)
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
