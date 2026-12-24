#!/usr/bin/env python3
"""Exercise routing on real miniature Git repositories."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("ci_scope", ROOT / "scripts/ci_regression_scope.py")
SCOPE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCOPE)

CLI = "enum Command {\n    /// Compute central finite-difference phonons.\n    Phonon {\n        input: PathBuf,\n    },\n}\n"


class RegressionScopeTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.repo = Path(work.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "CI test")
        self.write(SCOPE.CLI_MAIN, CLI)
        self.write("docs/agent-guide/README.md", "# Guide\n")
        self.write("rust-toolchain.toml", "pinned\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")

    def write(self, name, content):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], text=True).strip()

    def route(self):
        self.git("add", "-A")
        self.git("commit", "--allow-empty", "-qm", "PR head")
        head = self.git("rev-parse", "HEAD")
        merge = self.git("commit-tree", "HEAD^{tree}", "-p", self.base, "-p", head,
                         "-m", "synthetic PR merge")
        tier, qmmm, _ = SCOPE.classify(self.repo, self.base, head, merge)
        return tier, (qmmm or tier == "full")

    def test_guide_edit_and_removed_markdown(self):
        (self.repo / "docs/agent-guide/README.md").unlink()
        self.write("docs/agent-guide/new.md", "new\n")
        self.assertEqual(self.route(), ("docs", False))

    def test_exact_phonon_help_and_docs(self):
        self.write(SCOPE.CLI_MAIN, CLI.replace("central finite-difference phonons.",
                   "harmonic phonons ([phonon]): finite differences or opt-in DFPT."))
        self.write("llms.txt", "updated\n")
        self.assertEqual(self.route(), ("help", False))

    def test_other_source_edit_is_not_help_only(self):
        self.write(SCOPE.CLI_MAIN, CLI.replace("PathBuf", "String"))
        self.assertEqual(self.route(), ("affected", False))

    def test_help_plus_numerical_change(self):
        self.write(SCOPE.CLI_MAIN, CLI.replace("central finite-difference", "harmonic"))
        self.write("crates/dft-engine/src/lib.rs", "fn engine() {}\n")
        self.assertEqual(self.route(), ("full", True))

    def test_python_qmmm_gate(self):
        self.write("python/baandi/qmmm.py", "# adapter change\n")
        self.assertEqual(self.route(), ("affected", True))

    def test_py_binding_recompiles_and_runs_qmmm(self):
        self.write("crates/baandi-py/src/lib.rs", "fn binding() {}\n")
        self.assertEqual(self.route(), ("affected", True))

    def test_workflow_and_report_changes_hold_full_gate(self):
        self.write(".github/workflows/baandi-pr-checks.yml", "changed\n")
        self.write("docs/agent-guide/README.md", "updated\n")
        self.assertEqual(self.route(), ("full", True))

    def test_unrecognized_evidence_or_machine_schema_is_not_docs_only(self):
        self.write("docs/reference/input-schema.json", "{}\n")
        self.assertEqual(self.route(), ("full", True))

    def test_nonregular_markdown(self):
        (self.repo / "docs/agent-guide/README.md").unlink()
        (self.repo / "docs/agent-guide/README.md").symlink_to("../../rust-toolchain.toml")
        self.assertEqual(self.route(), ("full", True))

    def test_missing_or_mismatched_pr_identity(self):
        self.assertEqual(SCOPE.classify(self.repo, "", "", "HEAD")[0], "full")
        self.assertEqual(SCOPE.classify(self.repo, self.base, self.base, "HEAD")[0], "full")


if __name__ == "__main__":
    unittest.main()
