TASK_ID: INTENT-I1 (input schema), branch `orch/intent-i1-schema`
STATUS: open 2026-11-30; implementer: Claude subagent of the main session.

GOAL:
A machine-readable, complete and always-current description of every BAANDI input
key, generated from the code, so that an LLM can write inputs without guessing
(plan: `docs/roadmap/intent-to-input-plan.md`, block I1).

OWNED_FILES:
- crates/dft-cli/src/config.rs (additive: derive/annotations, doc comments; no parse behaviour change)
- crates/dft-cli/src/schema.rs (new), crates/dft-cli/src/main.rs (subcommand wiring only)
- crates/dft-cli/tests/schema.rs (new), crates/dft-cli/tests/fixtures/schema/** (new)
- docs/reference/input-keys.md (generated), docs/reference/input-schema.json (generated)
- scripts/make_input_reference.py or a Rust generator (one, not both)
- Cargo.toml / crates/dft-cli/Cargo.toml and docs/dependencies.md only if a crate is added
- docs/cli.md (one short section pointing to the generated reference), docs/INDEX.md (one line)

READ_ONLY_CONTEXT: AGENTS.md, ownership.toml, crates/dft-cli/AGENTS.md, docs/cli.md,
docs/architecture/agent-preflight.md, examples/*.toml, docs/dependencies.md (library policy).

IMPLEMENTATION_STEPS:
1. Inventory how the input is parsed: the serde structs in config.rs (deny_unknown_fields),
   free-form tables (`performance`, `profile`, `provenance`: toml::Value maps), structure
   files, expression inputs, custom deserializers. List every accepted key path.
2. `baandi schema [--json] [--section NAME]`: JSON (draft 2020-12 JSON Schema plus a
   BAANDI extension object per key: unit, default (the effective value, including defaults
   applied after parsing), allowed values, mutually-exclusive and requires-with keys,
   one-line meaning, doc link). Prefer a maintained crate (schemars is already in
   Cargo.lock transitively; check license GPL-compatible, record in dependencies.md) over
   a hand-written walker; hand-write only what serde cannot express (units, defaults
   applied in code, cross-key rules). Units come from the key names and dft-units, never
   guessed: a key whose unit cannot be determined is listed in the report.
3. Generated docs: docs/reference/input-keys.md (grouped by table, task-oriented one-line
   meaning) and input-schema.json; a stale-check test like the README figures test.
4. Tests: (a) completeness: every key accepted by the parser is in the schema and every
   schema key is accepted (drive by parsing a generated maximal input per table, and by
   checking deny_unknown_fields rejects a key absent from the schema); (b) every
   examples/**/*.toml validates against the JSON Schema (use the `jsonschema` Python
   package if available, otherwise a Rust validator crate); (c) snapshot of the schema.
5. No behaviour change: existing tests and identity baselines unchanged.

TEST_COMMANDS: scripts/check.sh dft-cli; scripts/check.sh (full, report exit codes);
`baandi schema --json | python3 -I -m json.tool`.

ACCEPTANCE_CRITERIA:
- Completeness test passes; list of keys with unknown unit or default is empty or
  explicitly justified in the report.
- All examples validate against the schema.
- scripts/check.sh green; no numerical output changes.

NON_GOALS: protocols (I3), new findings (I4), MCP tools (I5), rewriting docs/cli.md.
GIT: commit on the branch, push, open a PR to main (owner merges), no Signed-off-by.
RETURN_FORMAT: docs/schemas/report.schema.json.
