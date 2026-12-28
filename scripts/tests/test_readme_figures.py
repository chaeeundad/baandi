import importlib.util, os, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load():
    spec = importlib.util.spec_from_file_location("mrf", os.path.join(ROOT, "scripts", "make_readme_figures.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class ReadmeEvidence(unittest.TestCase):
    def test_reference_evidence_changes_invalidate_generated_results(self):
        m = load()
        baseline = m.reference_runtime_results()
        original = m.load
        changes = [
            ("checkpoint/reference-v2-results.json", lambda d: d.update(status="CHANGED")),
            ("checkpoint/reference-v2-results.json", lambda d: d["memory_results"][0].update(identity=False)),
            ("checkpoint/reference-v2-results.json", lambda d: d["file_results"][0].update(identity=False)),
            ("checkpoint/reference-v2-results.json", lambda d: d["electronic_supplement"].update(cases_passed=123)),
            ("checkpoint/reference-v2-results.json", lambda d: d["cross_process"].update(explain_passed=True)),
            ("runtime/generated/reference-results.json", lambda d: d["observation_runs"][0].update(identity=False)),
            ("runtime/generated/reference-results.json", lambda d: d["benchmark_identity"]["cases"][0].update(energy_delta_ha=0.123)),
            ("runtime/generated/reference-results.json", lambda d: d["agent_endpoint"].update(status="CHANGED")),
        ]
        for relative, mutate in changes:
            def changed(path):
                data = original(path)
                if os.path.relpath(path, m.REF) == relative:
                    mutate(data)
                return data
            with self.subTest(source=relative), patch.object(m, "load", side_effect=changed):
                self.assertNotEqual(baseline, m.reference_runtime_results())

    def test_reference_evidence_retains_provenance_and_limits(self):
        import re
        m = load()
        text = "\n".join(m.reference_runtime_results())
        for phrase in ("**BLOCKED**", "32 / 32", "Two-map exhaustion only",
                       "no physical MPI run", "explain check passed: False",
                       "ResultExport container", "not normal result files",
                       "does not restore runtime audit state", "checkpoint after policy mutation",
                       "Warm v2 imports", "16 / 16", "counts include per-rank records",
                       "matching numerical rejections", "endpoint status: unavailable",
                       "Reference budget-extension recovery is unsupported", "not QE"):
            self.assertIn(phrase, text)
        for target in re.findall(r"\]\(([^)]+)\)", text):
            self.assertTrue(Path(ROOT, target.split("#")[0]).is_file(), target)

    def test_structural_evidence_changes_invalidate_generated_results(self):
        m = load()
        baseline = m.structural_results()
        original = m.load
        changes = [
            ("symmetry/evidence.json", lambda d: d["spin"].update(delta_energy_ha=0.123)),
            ("symmetry/mac-k444s.json", lambda d: [r.update(wall_s=123) for r in d["cases"]["crystal"]]),
            ("forces/manifest.json", lambda d: d["observations"].update(si_uncertainty_sum_ha_per_bohr=0.123)),
            ("forces/cost.json", lambda d: d[0]["forces"].update(elapsed_seconds=123)),
            ("relaxation/manifest.json", lambda d: d["ase_comparison"].update(energy_error_ha=0.123)),
            ("relaxation/mgo-curvature.json", lambda d: d["curvatures"][-1].update(directional_curvature_ha_bohr2=0.123)),
            ("stress/validation.json", lambda d: d["real_materials"]["Si-a10.6"].update(uncertainty_ha_bohr3=0.123)),
            ("stress/cost.json", lambda d: d["cases"]["si8"]["runs"][1]["stress"].update(elapsed_seconds=123)),
        ]
        for relative, mutate in changes:
            def changed(path):
                data = original(path)
                if os.path.relpath(path, m.REF) == relative:
                    mutate(data)
                return data
            with self.subTest(source=relative), patch.object(m, "load", side_effect=changed):
                self.assertNotEqual(baseline, m.structural_results())
        original_text = m.evidence_text
        for path, old, new in (
            ("tests/reference/stress/physics-terms.log", "2.3386910873168798e-8", "0.123"),
            ("tests/reference/relaxation/logs/cli-all.log", "0.2499999999839776", "0.123"),
        ):
            def changed_text(target):
                text = original_text(target)
                return text.replace(old, new) if target == path else text
            with self.subTest(source=path), patch.object(m, "evidence_text", side_effect=changed_text):
                self.assertNotEqual(baseline, m.structural_results())

    def test_structural_scope_and_sources(self):
        import re
        m = load()
        text = "\n".join(m.structural_results())
        for phrase in ("32 time-reversal representatives to 10", "inconclusive",
                       "These fixtures do not test active-U forces",
                       "CLI spin-polarized or finite-temperature relaxation is unsupported",
                       "not an error bound", "Second scalar energy reimplementation",
                       "byte-identical", "Cutoff convergence is not claimed",
                       "not full-tensor relaxation", "no comparison with experiment or other codes"):
            self.assertIn(phrase, text)
        self.assertNotIn("standard profile is unsupported", text)
        # Current support requires verification; the stored structural oracles
        # remain strict runs, not new measurements of the default path.
        for heading, support, evidence, scope in (
            ("Atomic forces", "forces also come from a standard state with a passed fixed-point verification",
             "tests/reference/forces/manifest.json", "docs/validation/forces.md"),
            ("Ionic relaxation", "default runs verify every step on the standard path",
             "tests/reference/relaxation/manifest.json", "docs/validation/relaxation.md"),
            ("Stress", "stress also comes from a standard state with a passed fixed-point verification",
             "tests/reference/stress/validation.json", "docs/validation/stress.md"),
        ):
            with self.subTest(operation=heading):
                section = next(s for s in text.split("### ") if s.startswith(heading))
                self.assertIn(support, section)
                self.assertIn("stored runs", section)
                self.assertIn("strict", section)
                self.assertIn("ADR 0043", section)
                self.assertIn("](" + evidence + ")", section)
                self.assertIn("](" + scope + ")", section)
        self.assertEqual(text.count("comparison with QE pending"), 5)
        for target in re.findall(r"\]\(([^)]+)\)", text):
            self.assertTrue(Path(ROOT, target).is_file(), target)
        self.assertEqual(len(m.stress_term_errors()), 7)

    def test_cell_evidence_changes_invalidate_generated_results(self):
        m = load()
        original = m.load
        baseline = m.cell_results()
        changes = [
            ("validation.json", lambda d: d['synthetic_scans'][0].update(relative_error=0.123)),
            ("validation.json", lambda d: d['tetragonal'].update(relative_difference=0.123)),
            ("validation.json", lambda d: d['combined_scf_directional_derivative'].update(relative_error=0.123)),
            ("validation.json", lambda d: d.update(restart="changed restart evidence")),
            ("real-followup/real-validation.json", lambda d: d['cases'][0].update(lattice_bohr=12.3)),
            ("real-followup/real-validation.json", lambda d: d['cases'][0]['rebuilt_final'].update(pressure_ha_bohr3=0.123)),
            ("real-followup/real-validation.json", lambda d: d['cutoff_comparisons'][0].update(higher_minus_lower_cutoff_bohr=0.123)),
            ("real-followup/real-validation.json", lambda d: d['start_comparisons'][0].update(expanded_minus_compressed_bohr=0.123)),
            ("rebuild-followup/validation.json", lambda d: d['cases'][0]['stages'][-1].update(lattice_bohr=12.3)),
            ("rebuild-followup/validation.json", lambda d: d['cases'][0]['stages'][-1].update(rebuilt_pressure_ha_bohr3=0.123)),
            ("rebuild-followup/validation.json", lambda d: d['comparisons'][0].update(final_difference_bohr=0.123)),
        ]
        for relative, mutate in changes:
            def changed(path):
                data = original(path)
                if os.path.relpath(path, m.REF) == "relaxation/cell/" + relative:
                    mutate(data)
                return data
            with self.subTest(source=relative), patch.object(m, "load", side_effect=changed):
                self.assertNotEqual(baseline, m.cell_results())

    def test_cell_values_and_protocol_limits_are_visible(self):
        m = load()
        text = "\n".join(m.cell_results())
        for phrase in ("9.24e-07", "1.46e-07", "5.85e-10", "parabola fit",
                       "not electronic exact continuation", "5.435e-05", "2.223e-06",
                       "1.541e-04", "1.307e-04", "1.257e-08", "2.919e-09",
                       "6.825e-08", "4.036e-08", "9.212e-11", "1e-07 Ha/Bohr^3",
                       "frozen-only MgO start comparisons failed", "different effective cutoffs"):
            self.assertIn(phrase, text)
        status = m.load(os.path.join(ROOT, "docs/feature-status.json"))['items']
        self.assertEqual(next(r['status'] for r in status if r['feature'] == 'Cell relaxation'), 'done')

    def test_merged_slices_keep_their_scope(self):
        rows = load().load(os.path.join(ROOT, "docs/feature-status.json"))['items']
        by_feature = {row['feature']: row for row in rows}
        for feature, limits in {
            'Fixed-cell NVE/NVT-CSVR BOMD and harmonic phonons': ('NC pure PW', 'single-rank DFPT', 'without NLCC', 'restart v3', '19-column CSV', 'v1/v2 require original executables'),
            'Orthonormal fixed-H NEGF workflow': ('baandi transport-gnr.toml', 'same-producer cache reuse without DFT', 'single-rank pure-Rust faer', 'library-only', 'not TOML options', 'no SOC, spin flip or full device DFT SCF'),
            '`baandi negf-bulk`': ('zero-bias', 'orthonormal', 'bulk transmission', 'negf-device', 'Fixed-H current'),
            '`baandi negf-poisson-3d-model`': ('Single-rank', 'Hartree tight-binding', 'orthonormal', 'Full device DFT is outside'),
            '`baandi kkr`': ('nonmagnetic', 'single-site CPA', 'Raw atomic starts can fail'),
            '`baandi transport`': ('n-type MgO', '300 K', 'Wannier subspace'),
            'USPP/PAW · Fixed-density bands, DOS and NSCF': ('insulators', 'unpolarized fixed occupations', 'Davidson', 'symmetry off', 'No band checkpoint'),
            'Shared TOML': ('Single-rank', 'fixed-occupation', 'bands and DOS'),
            'Dudarev DFT+U': ('SCF', 'serial NC pure PW with fixed occupations', 'atomic and ortho-atomic', 'No active-U relaxation, Pulay assessment, PW+AO or multi-rank derivatives'),
        }.items():
            with self.subTest(feature=feature):
                self.assertEqual(by_feature[feature]['status'], 'done')
                for limit in limits:
                    self.assertIn(limit, by_feature[feature]['note'])

    def test_new_evidence_changes_make_the_readme_stale(self):
        m = load()
        original_load = m.load
        baseline = "\n".join(m.extended_results())
        changes = [
            ("crates/dft-engine/tests/collinear-evidence.json",
             lambda d: d["matrix"][0].update(energy_difference_ha=0.123)),
            ("tests/reference/datasets/p13c-status.json",
             lambda d: d.update(gaussian_core_max_relative_error=0.123)),
            ("tests/reference/materials/results.json",
             lambda d: d["cases"][0].update(total_energy_ha=-123.0)),
            ("tests/reference/spectral/summary.json",
             lambda d: next(r for r in d if r["case"] == "si-20").update(occupied_max_error_ha=0.123)),
            ("tests/reference/perf/p17a/final-report.json",
             lambda d: next(r for r in d["rows"] if r["label"] == "strict").update(davidson_steps=123456)),
            ("tests/reference/occupations/summary.json",
             lambda d: d["synthetic"].update(free_energy_ha=-123.0)),
        ]
        for relative, mutate in changes:
            def changed_load(path):
                data = original_load(path)
                if os.path.relpath(path, ROOT) == relative:
                    mutate(data)
                return data
            with self.subTest(source=relative), patch.object(m, "load", side_effect=changed_load):
                self.assertNotEqual(baseline, "\n".join(m.extended_results()))

    def test_new_evidence_references_and_limits_are_visible(self):
        m = load()
        text = "\n".join(m.extended_results())
        for warning in ("comparison with QE pending for Si and MgO",
                        "Standard results are not certified", "relayed QE",
                        "not a universal completeness proof", "unqualified",
                        "finite-temperature checkpoint persistence is unavailable"):
            self.assertIn(warning, text)
        # Every generated evidence link must resolve, including the spin exception.
        import re
        for target in re.findall(r"\]\(([^)]+)\)", text):
            self.assertTrue(Path(ROOT, target).is_file(), target)
        rows = m.standard_rows()
        failed = [(a, b) for a, b in rows if b["status"] != "ok"]
        self.assertTrue(failed, "Do not hide the failed stress cases")
        for strict, standard in failed:
            row = next(line for line in text.splitlines() if line.startswith("| " + strict["case"] + " |"))
            self.assertIn("unavailable", row)
            self.assertNotIn("0.00e+00", row)

    def test_rpa_evidence_changes_invalidate_generated_results(self):
        m = load()
        baseline = m.rpa_results()
        fig = m.fig_rpa_q0()
        original = m.load
        changes = [
            (m.RPA_R1, lambda d: d["cases"]["lif-222"].update(max_aligned_ha=1.23e-4)),
            (m.RPA_R2_FULL, lambda d: d["yambo-aln-444"].update(max_rel=0.123)),
            (m.RPA_R2, lambda d: d["cases"]["lif-444"]["no_g0_vs_abinit"]["LF"].__setitem__(2, 0.123)),
            (m.RPA_R2, lambda d: d["cases"]["aln-444"]["full"]["LF_diag"].__setitem__(2, 1.23)),
            (m.RPA_R3, lambda d: d["cases"]["c2-444"]["per_cutoff"]["4.0"].update(finite_q_sum_diff_mev_per_atom=1.5)),
            (m.RPA_R3, lambda d: d["si2_dojo_mesh_6ha"]["rows"][-1].update(diff_times_Nq_ha=-0.123)),
            (m.RPA_R3, lambda d: d["baandi_only_rank_series"]["max_abs_dEc_vs_np1_ha"].update(np8=1.23e-8)),
        ]
        for relative, mutate in changes:
            def changed(path):
                data = original(path)
                if os.path.relpath(path, ROOT) == relative:
                    mutate(data)
                return data
            with self.subTest(source=relative), patch.object(m, "load", side_effect=changed):
                self.assertNotEqual(baseline, m.rpa_results())
        def changed_mesh(path):
            data = original(path)
            if os.path.relpath(path, ROOT) == m.RPA_R3:
                data["si2_dojo_mesh_6ha"]["rows"][0].update(diff_mev_per_atom=-50.0)
            return data
        with patch.object(m, "load", side_effect=changed_mesh):
            self.assertNotEqual(fig, m.fig_rpa_q0())

    def test_rpa_gates_conventions_and_sources(self):
        import re
        m = load()
        text = "\n".join(m.rpa_results())
        for phrase in ("Gate 2e-5 Ha", "Gate 0.5 % relative", "`no-g0-all` for Yambo", "`no-g0` for ABINIT",
                       "BAANDI keeps it", "R2-GAMMA-VEL", "q = 0 term is reported separately",
                       "within 1 meV/atom", "1/N_q", "not converged material values"):
            self.assertIn(phrase, text)
        self.assertNotIn("FAIL", text)
        rows = [l for l in text.splitlines() if l.startswith("| ") and l.endswith(" |") and not l.startswith("| Case")
                and not l.startswith("| q mesh")]
        self.assertEqual(len(rows), 5 + 5 + 12 + 3)
        for target in re.findall(r"\]\(([^)]+)\)", text):
            self.assertTrue(Path(ROOT, target).is_file(), target)

    def test_embedding_evidence_changes_invalidate_generated_results(self):
        import re
        m = load()
        baseline = m.embedding_results()
        fig = m.fig_embedding()
        original = m.load

        text = "\n".join(baseline)
        self.assertNotIn("| FAIL |", text)
        self.assertIn("ADR 0064", text)
        self.assertIn("No energy comparison against an external QM/MM or DFT-CES code", text)
        for target in re.findall(r"\]\(([^)]+)\)", text):
            self.assertTrue(Path(ROOT, target).is_file(), target)

        # Every over-threshold breach must flip its derived verdict to FAIL.
        breaches = [
            ("suite_a_delta_e", lambda d: d["suite_a_off_path"].update(delta_e_ha=1e-10)),
            ("suite_a_stray_keys", lambda d: d["suite_a_off_path"].update(stray_embedding_keys=True)),
            ("suite_b_ledger", lambda d: d["suite_b_electrostatic_qmmm"].update(e_embedding_total_ha=0.0)),
            ("suite_b_mpi", lambda d: d["suite_b_electrostatic_qmmm"].update(mpi_delta_e_ha=5e-11)),
            ("suite_b_fd", lambda d: d["suite_b_electrostatic_qmmm"].update(fd_qm_o_x_err_ha_per_bohr=5e-6)),
            ("suite_b_newton", lambda d: d["suite_b_electrostatic_qmmm"].update(newton3_net_force_ha_per_bohr=5e-4)),
            ("suite_c_pauli", lambda d: d["suite_c_dft_ces2"].update(e_pauli_ha=-1e-4)),
            ("suite_c_mpi", lambda d: d["suite_c_dft_ces2"].update(mpi_max_delta_phi_cube_ha_per_e=5e-10)),
            ("suite_c_fd", lambda d: d["suite_c_dft_ces2"].update(fd_qm_o_x_err_ha_per_bohr=5e-6)),
            ("suite_c_phi_mean", lambda d: d["suite_c_dft_ces2"].update(phi_qm_cube_abs_mean_ha_per_e=5e-11)),
            ("qmmlip_net_force", lambda d: d["automated_and_formal"].update(subtractive_qmmlip_net_force=1e-9)),
        ]
        for label, mutate in breaches:
            def breached(path):
                data = original(path)
                if os.path.relpath(path, ROOT) == m.EMBEDDING_REF:
                    mutate(data)
                return data

            with self.subTest(breach=label), patch.object(m, "load", side_effect=breached):
                rendered = "\n".join(m.embedding_results())
                self.assertIn("| FAIL |", rendered, f"over-limit {label} must render FAIL")

        def changed_fig(path):
            data = original(path)
            if os.path.relpath(path, ROOT) == m.EMBEDDING_REF:
                data["suite_b_electrostatic_qmmm"]["fd_qm_o_x_err_ha_per_bohr"] = 9.9e-7
            return data

        with patch.object(m, "load", side_effect=changed_fig):
            self.assertNotEqual(fig, m.fig_embedding())

    def test_all_kpoint_reference_runs_pass(self):
        runs = load().kpoint_data()
        self.assertTrue(all(k["ok"] for k in runs))


class ReadmeIsCurrent(unittest.TestCase):
    """The published snapshot must match the evidence on README PRs."""

    def test_readme_validation_block_matches_the_evidence(self):
        m = load()
        rows, kruns = m.cutoff_data(), m.kpoint_data()
        g = next(r for r in rows if r["ecut"] == 30.0)
        gamma = {"e": abs(g["ours"] - g["qe"]) / 2, "eig": g["eig"], "iters": g["iters"]}
        expected = m.block(rows, kruns, gamma, m.perf_data())
        text = Path(ROOT, "README.md").read_text()
        self.assertIn(m.BEGIN, text)
        got = text[text.index(m.BEGIN): text.index(m.END) + len(m.END)]
        self.assertEqual(got, expected, "README validation block is stale: run python3 -I scripts/make_readme_figures.py")

    def test_status_block_is_current(self):
        m = load()
        text = Path(ROOT, "README.md").read_text()
        got = text[text.index(m.STATUS_BEGIN): text.index(m.STATUS_END) + len(m.STATUS_END)]
        self.assertEqual(got, m.status_block(), "README status block is stale: run python3 -I scripts/make_readme_figures.py")

    def test_figures_match_the_evidence(self):
        m = load()
        rows, kruns = m.cutoff_data(), m.kpoint_data()
        g = next(r for r in rows if r["ecut"] == 30.0)
        gamma = {"e": abs(g["ours"] - g["qe"]) / 2, "eig": g["eig"], "iters": g["iters"]}
        for name, svg in (("cutoff-scan.svg", m.fig_cutoff(rows)), ("kpoint-comparison.svg", m.fig_kpoints(gamma, kruns)),
                          ("relaxation-forces.svg", m.fig_relaxation()), ("mpqe-wall-ratio.svg", m.fig_mpqe()),
                          ("rpa-q0-convergence.svg", m.fig_rpa_q0()),
                          ("qmmm-validation.svg", m.fig_embedding()),
                          ("performance.svg", m.fig_perf(m.perf_data())), ("thread-scaling.svg", m.fig_threads(m.threads_data()))):
            self.assertEqual(Path(ROOT, "docs", "img", name).read_text(), svg, name + " is stale")


if __name__ == "__main__":
    unittest.main()
