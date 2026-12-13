# Pull-request regression scope

CI checks the GitHub merge candidate against the PR's recorded base and head.
If the parents cannot be verified, it uses the full gate. The required job name
and the independent Lean and roadmap checks are unchanged.

| Change | Gate |
|---|---|
| Only allowlisted text docs | Agent guide, README links/evidence/translation checks; no Rust numeric suite |
| Only the audited `phonon --help` description, with or without allowlisted docs | Above plus Rust formatting, compilation and actual CLI help execution |
| CLI, MCP, Python binding or recognized Python package source | Affected Rust crates and direct dependents where applicable; Python QM/MM regressions for Python package and binding changes |
| Numerical code, CI, toolchain, shared or unclassified input | Full workspace regressions, including Python QM/MM |

A manual workflow dispatch uses the full gate. Unknown paths, mode changes and
symlinks cannot enter a light tier. Help classification compares the complete
source before and after replacing the one approved help line. It does not
ignore general Rust comments, doctests, CLI flags or defaults.

An EC2 result is useful evidence, but does not replace a required GitHub
check yet. To deduplicate in the future, require a trusted CI-produced record
for the exact merge tree, toolchain, build features, test selection and
outcomes. A changed base or head invalidates that record. Do not accept PR
text, labels or hand-entered test counts as proof.
