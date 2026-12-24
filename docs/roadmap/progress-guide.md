# README roadmap progress

See the [current roadmap](README.md) for the scope and limitations of merged work.

The README chart counts milestones in the scoped roadmap. It is not a measure
of hours, scientific coverage, percent code complete, or release readiness. An
implemented and validated slice can be complete while other capabilities and
compositions remain blocked. Do not count aspirational work without a concrete
milestone. Add a record when an owner-approved plan adds scope.

- `done`: the named slice is delivered, has supporting evidence, and will be
  counted publicly only after the corresponding change lands on main.
- `active`: concrete implementation or qualification is underway with a
  linked PR, ticket or evidence. An open implementation PR is not a completed
  capability.
- `planned`: approved scope not yet delivered or separately qualified.
- `retired`: no longer in scope; excluded from the denominator without
  dropping its record. Regressions should move the record back to active or
  planned with evidence rather than creating a second ID.

Each file is one stable milestone. Repo-relative independence means two agents
can merge work for different milestones in any order. Two edits to the same
milestone are intentionally resolved like any other Git conflict on the latest
main, with neither separate copies nor a last-writer-wins aggregate.

Feature PRs update the scoped record and link the supporting evidence. Leave
the root README files and generated validation figures to the designated README
maintainer, who batches updates after merges in a separate PR. The chart is
still updated automatically from main; it does not wait for a README refresh.
See [README ownership and verification](../../AGENTS.md#readme-ownership-and-verification-user-rule-2026-12-01).

After updating the relevant record, verify locally:

```sh
python3 -I scripts/render_roadmap_progress.py --output /tmp/baandi-progress
python3 -I scripts/tests/test_roadmap_progress.py
python3 -I scripts/check_readme_translations.py
```

The readonly PR workflow checks the union in the GitHub test merge, rejects
duplicate or deleted records, and generates the preview. The publisher checks
out current main each time it runs. It publishes to `roadmap-progress`, never to main, without force-pushing.
The publisher starts from the current main tree and changes only the six chart
files and `ROADMAP-SNAPSHOT.md`; it never overwrites README.md. Do not open a
PR from the publication branch. `ROADMAP-SNAPSHOT.md` identifies the source main SHA. GitHub image caching can delay visual refresh;
the linked branch is authoritative for the latest published snapshot.
