"""README translations stay full, structure-identical copies of README.md (AGENTS.md, "README languages")."""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("check_readme_translations",
                                              os.path.join(ROOT, "scripts", "check_readme_translations.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

EN = """# T

Text with 1.5e-3 Ha and [link](docs/a.md) and `code`.

```sh
run 1
```

<!-- status:begin -->
## Status
| a | b |
|---|---|
| x | 2 |
<!-- status:end -->
"""

TR = """# T-tr

Texto 1.5e-3 Ha [enlace](docs/a.md) `code`.

```sh
run 1
```

<!-- translated-status:begin -->
<a id="status"></a>
## Estado
> Copia traducida, 2026-11-30, base 138de0c4; [README.md](README.md) prevalece.
| a | b |
|---|---|
| x | 2 |
<!-- translated-status:end -->
<!-- translated-validation:begin -->
<!-- translated-validation:end -->
"""


class TranslationParity(unittest.TestCase):
    def test_repository_translations_match(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            en = f.read()
        for lang in m.LANGS:
            with self.subTest(lang=lang):
                with open(os.path.join(ROOT, f"README.{lang}.md"), encoding="utf-8") as f:
                    problems = m.compare(en, f.read())
                self.assertEqual(problems, [], f"README.{lang}.md out of parity with README.md: "
                                 "update the translation in the same change")

    def test_synthetic_match(self):
        self.assertEqual(m.compare(EN, TR), [])

    def test_detects_changed_number(self):
        self.assertTrue(any("numbers" in p for p in m.compare(EN, TR.replace("1.5e-3", "1.6e-3"))))

    def test_detects_changed_link_and_code(self):
        self.assertTrue(any("link targets" in p for p in m.compare(EN, TR.replace("docs/a.md", "docs/b.md"))))
        self.assertTrue(any("inline code" in p for p in m.compare(EN, TR.replace("`code`", "`kode`"))))
        self.assertTrue(any("code blocks" in p for p in m.compare(EN, TR.replace("run 1\n", "run 2\n"))))

    def test_detects_missing_row_and_heading(self):
        self.assertTrue(any("table rows" in p for p in m.compare(EN, TR.replace("| x | 2 |\n", ""))))
        self.assertTrue(any("headings" in p for p in m.compare(EN, TR.replace("## Estado\n", "Estado\n"))))

    def test_code_span_does_not_cross_fences(self):
        en = "a `x` b\n\n```\nnot `code\n```\n\nc `y`\n"
        self.assertEqual(m.profile(en)["inline code"], m.Counter({"`x`": 1, "`y`": 1}))

    def test_rejects_generator_markers(self):
        bad = TR.replace("<!-- translated-status:begin -->", "<!-- status:begin -->")
        self.assertTrue(any("generator marker" in p for p in m.compare(EN, bad)))


if __name__ == "__main__":
    unittest.main()
