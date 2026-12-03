# Intent to input: plan (owner direction, 2026-11-30)

Status: **plan, 2026-11-30**. Owner direction: BAANDI is written to be run by AI.
A person states only the intent in a prompt ("NiO antiferromagnetic DFT+U band gap",
"relax this POSCAR in water"); an LLM (Claude, Codex, Gemini or another) reads a
guide shipped with BAANDI, writes a correct input, checks it, runs it and reads the
result back. This page fixes what "correct" means, what we build, and how we
measure it. Implementation goes through the tickets named in section 4.

## 1. What exists (2026-11-30, main)

- Compact TOML input (`[system] atoms = [...]`, structure files POSCAR/extxyz),
  `baandi validate INPUT --json` (full preflight, typed findings with key path,
  evidence and fix hint, P8G/P11K), `baandi explain INPUT`, a pseudopotential
  registry (P9B), 19 worked examples under `examples/`.
- `baandi-mcp`: runtime control of a calculation (create, step, run, status,
  policy change with host approval). It does not help an agent write an input.
- `docs/cli.md`: 1868 lines, organised by ticket history (P7U, P13C, ...), not by
  task; good for maintainers, hard for an agent to search.
- No machine-readable list of all input keys, no accuracy protocols, no recipe
  catalogue, no measurement of how well an LLM writes inputs.

## 2. Definition of success

An intent is served correctly when the generated input, after `validate`, is
**physically equivalent** to an expert reference input for that intent:
same structure (up to symmetry-equivalent settings), same physics (XC, spin state
and ordering, U values, smearing class, solvent, constraints), numerical
parameters at or above the chosen protocol (cutoff, k spacing, thresholds), and
the run converges and answers the question asked. Missing information is either
taken from documented defaults or asked back; an agent never invents a value
that changes the physics (for example a U value or a magnetic order) without
saying so in its answer.

## 3. Building blocks

| ID | Block | Content | Test |
|---|---|---|---|
| I1 | Input schema | `baandi schema [--json]`: every key generated from the config structs: type, unit, default, allowed values, mutually exclusive keys, required-with, since-version, one-line meaning. `docs/reference/input-keys.md` generated from it. | every key the parser accepts appears in the schema and vice versa (round-trip test); schema snapshot test |
| I2 | Agent guide (skill) | `docs/agent-guide/` plus a portable skill file (`skills/baandi/SKILL.md`, usable by Claude Code; pointed to from `AGENTS.md`, `README.md` and an `llms.txt` for other agents): workflow intent -> classify system and task -> pick recipe -> structure -> protocol -> validate -> explain -> run -> read results; decision tables (insulator/metal, magnetism, surfaces and molecules, solvent, +U, response); recipe cards per task (minimal input, what each line means, common mistakes, how to read the result); what to ask the person when information is missing. Recipe inputs are real files under `examples/` checked by `validate` in CI. | every recipe input validates; links resolve; no key outside the schema |
| I3 | Protocols | `protocol = "fast" | "standard" | "precise"` resolving cutoff (from pseudopotential hints), k spacing, smearing and thresholds from the structure and the potentials; resolved values written to `explain --json` and `results.json`. Levels defined from published protocols (ACWF/SSSP/PseudoDojo hints), verified on the ACWF set, never tuned to one material. | resolved values reproduce the protocol definition; ACWF pilot error per level |
| I4 | Physics findings | `validate --json` findings for mistakes an agent makes: metal with fixed occupations, magnetic element without starting moment, odd electron count unpolarized, slab without vacuum or with an uncompensated dipole, k mesh too coarse for a metal, cutoff below the potential's hint, U on a species without the projector, mixed XC between potentials. Each: severity, key path, evidence, fix. | one fixture per finding; no finding on the clean recipe inputs |
| I5 | MCP input tools | read-only `get_schema`, `list_recipes`, `get_recipe`, `validate_input`, `explain_input` in `baandi-mcp` (no file writes, no runs) | MCP server tests |
| I6 | Evaluation | `tests/agent-eval/`: about 40 intents (Korean and English, every task class: SCF, relax, cell relax, bands/DOS, spin, +U, solvation, grand-canonical, QM/MM, RPA/cRPA, MPI), each with an expert reference input and an equivalence checker (section 2). An LLM gets only the guide and the intent; we score validate-pass, physical equivalence and, for a subset, a completed run. Run for Claude, Codex and Gemini; report the pass rate per class. | the checker itself is unit-tested; the score is recorded, not a CI gate |

## 4. Order and owners (proposal)

1. **I1 schema** and **I6 evaluation skeleton (15 intents)** first: without the schema
   the guide drifts, without the evaluation we cannot tell whether a guide change helps.
   Owner (2026-11-30): this session takes all blocks I1-I6 (Claude subagents in worktrees); Codex keeps its own queue. I1: ticket `tickets/INTENT-I1.md`.
2. **I2 guide and skill** written against the schema; baseline score with the current
   docs, then with the guide (main session, subagent).
3. **I4 findings** for the mistakes the evaluation actually shows (main session).
4. **I3 protocols** (main session, design note first; generality evidence from ACWF).
5. **I5 MCP tools** (small, after I1-I4).
6. Every new feature ticket (USPP/PAW, DFT+U, ...) from then on adds its keys to the
   schema, a recipe card and at least one evaluation intent: part of its definition of done.

## 5. Rules

- The guide never contradicts the schema; generated parts are regenerated and a stale
  check fails the tests (as for the README figures).
- Agent advice never changes a deterministic verdict; `validate` decides.
- No network calls from BAANDI; the guide is plain files in the repository.
- English for the guide (agent-facing); the evaluation includes Korean intents.
