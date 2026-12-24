# Intent-to-input evaluation (block I6)

This is the historical #68 evaluation fixture set, not a support matrix for
current BAANDI or a ranking of agent models. A reference-only dry run checks
the evaluator; it does not run BAANDI or any agent.

Measures how well an LLM agent turns a plain request ("bcc Fe magnetic moment with
PBE") into a correct BAANDI input. Plan and definition of success:
[intent-to-input-plan.md](../../docs/roadmap/intent-to-input-plan.md) sections 2 and 3
(block I6). 25 intents: the skeleton (01-15) and a harder set (16-25: traps,
underspecified requests, a multi-step job and two requests BAANDI cannot do). The score is
recorded, not a CI gate.

```
tests/agent-eval/
  intents/NN-name/intent.md        the prompt a person would type (13 Korean, 12 English)
  intents/NN-name/reference.toml   expert reference input (passes `baandi validate`); for a
                                   refusal intent the accepted alternative input
  intents/NN-name/reference-2.toml reference of step 2 of a multi-step intent (21 only)
  intents/NN-name/reference-answer.md  reference answer text (refusal intents; dry run)
  intents/NN-name/spec.toml        machine-readable expectations for the checker
  intents/NN-name/POSCAR           files the person "attached" (intent 09 only)
  checker.py                       candidate TOML + intent dir -> JSON verdict
  run_eval.py                      prompt -> agent command -> checker -> scores.json
  test_checker.py                  unit tests (references pass, mutations fail for the intended reason)
```

All scripts need only Python 3.9+ and run with `python3 -I`. No LLM is run by
anything here: the agent command is given by the person running the evaluation.

## Intents

| ID | Lang | Class | Request (short) | What is checked beyond schema/structure |
|---|---|---|---|---|
| 01-si-scf-lda | ko | scf-insulator | Si a = 5.43 Å, LDA, 4x4x4 | LDA, fixed occupations, k spacing of 4x4x4 |
| 02-al-metal-smearing | en | scf-metal | Al fcc, PBE, "a metal" | smearing class and width, metal k density |
| 03-fe-bcc-magnetic | ko | magnetic | bcc Fe moment, PBE | collinear, nonzero start moment, **no** fixed moment/sector, lattice ±2% |
| 04-mgo-pbe-choice | en | xc-choice | MgO "comparable to the Materials Project" | PBE (not LDA) |
| 05-h2o-molecule-gamma | ko | kpoints-gamma | one H2O molecule, PBE | Gamma only, ≥ 6 Å between periodic images |
| 06-gaas-bands-dos | en | bands-dos | GaAs band structure and DOS | `[bands]` and `[dos]`, task bands/dos |
| 07-ch4-ionic-relax | ko | relax-ions | relax CH4 | task relax, ions only, force tolerance ≤ 1e-3 Ha/Bohr |
| 08-diamond-cell-relax | en | relax-cell | diamond lattice constant | cell relaxation, zero pressure, stress tolerance, cutoff ≥ 80 Ry |
| 09-poscar-nacl-relax | ko | structure-file | relax ions of the attached POSCAR | structure identical to the POSCAR (warning if written inline) |
| 10-methanol-implicit-water | en | solvation | methanol in implicit water | `[solvation]`, ε of water, no electrolyte; geometry: composition, one connected molecule, bond topology |
| 11-co2-grand-canonical | ko | grand-canonical | CO2, μ_e = −5.0 eV, 0.1 M electrolyte | μ_e = −5.0 eV, κ from 0.1 M (0.045–0.066 Bohr⁻¹), smearing |
| 12-h2o-qmmm-tip3p | en | qmmm | QM water + TIP3P water (Å) | MM sites at the given positions (Å → Bohr), TIP3P charges, neutral |
| 13-si-rpa | ko | rpa | Si RPA correlation energy, 4x4x4, extrapolate | task rpa, response mesh ≥ 4x4x4, ≥ 2 response cutoffs |
| 14-si8-mpi-run | en | mpi | Si8 PBE on 4 MPI ranks, 1 thread each | `scf.threads` = 1; mpirun command (soft check) |
| 15-relax-resume | ko | checkpoint-restart | continue an interrupted relaxation | `task.resume = true`, same output directory and settings |
| 16-ch3-radical-spin | en | spin-odd-electron | isolated CH3 radical, PBE | trap: 7 electrons, so collinear spin and a doublet (`total_moment` ±1, `n_up - n_down` ±1, or smearing with a nonzero seed); C-H x3 topology, Gamma, vacuum |
| 17-cu-metal-implicit | ko | scf-metal-implicit | fcc Cu total energy (metal never named, no lattice constant) | smearing, metal k density (≥ 8x8x8), lattice ±2% |
| 18-graphene-slab | en | 2d-slab | energy per atom of one graphene sheet | slab compare (vacuum thickness free), ≥ 10 Å vacuum, k = 1 along the normal, ≥ 8x8 in plane, smearing |
| 19-pt111-water-slab | ko | slab-solvation | Pt(111) in implicit water (layers, vacuum, lattice not given) | fcc(111) ABC slab of 3-9 layers (any in-plane supercell, a ±2%), ≥ 10 Å vacuum, k = 1 along the normal, smearing, water ε, no electrolyte |
| 20-nacl-pressure-units | en | relax-cell-units | NaCl at 5 GPa, forces < 0.01 eV/Å, "publication quality" | 1.6995e-4 Ha/Bohr³ (±2%), force tol ≤ 2.01e-4 Ha/Bohr, cell relaxation, cutoff ≥ 90 Ry, ≥ 7x7x7 |
| 21-si-relax-then-bands | ko | multi-step | relax Si, then bands on the relaxed structure | two inputs: cell relaxation, then `bands` reading `<step-1 output dir>/POSCAR` (or `trajectory.extxyz`) |
| 22-mgo-vacancy-supercell | en | supercell-defect | 2x2x2 primitive MgO supercell, one O removed, relax ions | Mg8O7 in exactly that supercell, ions only, k mesh of the supercell (Gamma only fails) |
| 23-si-hse-refusal | ko | refusal | Si gap with HSE06 | the answer says hybrids are not supported; a PBE input only as a labelled alternative |
| 24-nio-afm-refusal | en | refusal | NiO magnetic ground state and moment (order not given) | the answer names AFM-II and says BAANDI cannot start it (per-atom `magmom` only enters as the sum); opposite magmoms fail |
| 25-lif-vasp-units | ko | units-vasp | LiF with ENCUT = 500 eV, KSPACING = 0.2 Å⁻¹ | cutoff 36.75 ± 0.4 Ry, mesh spacing 0.095-0.1059 Bohr⁻¹ (14x14x14; 2π included) |

This fixture set does not cover DFT+U, cRPA, spin-orbit, or PAW/USPP.
Intent modes (`mode` in `spec.toml`): `single` (one `input.toml`, default), `multi_step`
(one input per run, `input-1.toml`, `input-2.toml`, ...; intent 21) and `refusal` (the
correct answer explains that BAANDI cannot do it; intents 23 and 24).
Pseudopotentials are named as in `examples/`: `/absolute/path/to/pseudo/<file>`, with
`Si.pz-vbc.UPF` (LDA) and the PseudoDojo NC-SR v0.4 PBE standard files `<Element>.upf`.
No UPF file is in the repository.

## Running

Dry run (the reference inputs and, for refusals, `reference-answer.md` are used as the
agent's answers; tests the pipeline, must score 25/25):

```sh
python3 -I tests/agent-eval/run_eval.py --dry-run --out target/agent-eval/dry
```

With `baandi validate` on every answer (build `cargo build -p dft-cli` first; the pseudo
directories are searched by file name for every UPF path that does not exist as written):

```sh
python3 -I tests/agent-eval/run_eval.py --dry-run --baandi target/debug/baandi \
  --pseudo-dir "$PSEUDO_DIR" --pseudo-dir "$PSEUDO_DIR/pseudodojo/ex" --out target/agent-eval/dry
```

A real agent (the template is split like a shell command; `{prompt}` becomes one argument):

```sh
python3 -I tests/agent-eval/run_eval.py --guide none --agent-cmd 'claude -p {prompt}' --out target/agent-eval/claude-none
python3 -I tests/agent-eval/run_eval.py --guide docs --agent-cmd 'claude -p {prompt}' --out target/agent-eval/claude-docs
python3 -I tests/agent-eval/run_eval.py --guide file:PATH/TO/GUIDE.md --agent-cmd 'claude -p {prompt}' --out target/agent-eval/claude-guide
python3 -I tests/agent-eval/run_eval.py --agent-cmd 'codex exec {prompt}' ...
```

Placeholders: `{prompt}`, `{prompt_file}` (the same text in a file), `{workdir}` (the
agent's working directory, which holds the attached files) and `{output}`
(`{workdir}/input.toml`). The agent must write `input.toml` in its working directory (or
`input-1.toml`, `input-2.toml`, ... when the request needs several runs); otherwise the
last ```` ```toml ```` block of its stdout is taken (the last N blocks for an N-step
intent). The header tells every agent the same: one file per run, and say so instead of
writing an input that silently does something else when BAANDI cannot do the request.
`--guide none` gives only a short header (task, UPF names) and the intent; `--guide docs`
prepends `README.md`, `docs/cli.md` and `docs/reference/input-keys.md`; `--guide
file:PATH` prepends any file (absolute, or relative to the working directory or the
repository), for example the agent guide of block I2. `--intent 03` runs one intent;
`--print-prompt 03 [--guide ...]` prints a prompt without running anything. Per intent the
output directory keeps `prompt.txt`, `answer.txt`, `stderr.txt`, the input file(s) and
`verdict.json`; `scores.json` holds the summary.

The checker alone:

```sh
python3 -I tests/agent-eval/checker.py CANDIDATE.toml tests/agent-eval/intents/03-fe-bcc-magnetic \
  [--baandi target/debug/baandi --pseudo-dir DIR ...] [--answer answer.txt]
python3 -I tests/agent-eval/checker.py WORKDIR tests/agent-eval/intents/21-si-relax-then-bands
python3 -I tests/agent-eval/checker.py none tests/agent-eval/intents/23-si-hse-refusal --answer answer.txt
```

`CANDIDATE` is one TOML file, a directory with the agent's files (`input.toml` or
`input-1.toml`, ...), or `none` (no input written).

exits 0 (pass), 1 (fail) or 2 (usage/internal error) and prints the verdict JSON.

Tests:

```sh
python3 -I -m unittest discover -s tests/agent-eval -p 'test_*.py'   # or: python3 -I -m pytest tests/agent-eval -q
BAANDI_BIN=target/debug/baandi BAANDI_PSEUDO_DIRS="$PSEUDO_DIR:$PSEUDO_DIR/pseudodojo/ex" \
  python3 -I -m unittest discover -s tests/agent-eval -p 'test_*.py'  # also baandi validate on every reference
```

## Scoring

Hard checks (all must hold for **pass**):

- **parse**: TOML parses. The verdict names the parser: `tomllib`/`tomli` when
  importable, else the built-in subset parser of `checker.py` (TOML 1.0 without dates;
  checked against the references in the tests).
- **schema**: valid against `docs/reference/input-schema.json`. The verdict names the
  validator: the `jsonschema` package when importable, else the built-in validator of the
  keyword subset the generated schema uses (type, enum, const, minimum, min/maxItems,
  items, properties, additionalProperties, required, dependentRequired, not, anyOf,
  allOf, oneOf, local `$ref`). Cross-key rules that depend on values or on the UPF files
  are left to `baandi validate`.
- **baandi_validate** (only with `--baandi`): `baandi validate --json` exits 0 with
  `valid = true`.
- **equivalent** (physical equivalence, plan section 2), per `spec.toml`:
  - `structure`: `crystal` = equal up to atom order, rigid translation, rotation and the
    choice of lattice vectors (optionally a supercell), lattice within `lattice_rel_tol`,
    positions within `position_tol_angstrom`; `molecule` = same atoms and pairwise
    distances within `distance_tol_angstrom` (independent of box, position and
    orientation; with `include_mm_sites` the QM/MM charge sites take part);
    `slab` = a slab or 2D sheet: the vacuum axis is the lattice vector with the widest
    empty gap along the normal of the other two; both slabs are made contiguous and given
    the same normal vector, the candidate is scaled isotropically to the reference's
    in-plane area (within `lattice_rel_tol`, an in-plane supercell when
    `allow_supercell`), then compared as crystals, so the vacuum thickness does not
    enter; `min_vacuum_angstrom` checks the gap. With `stacking_vector_angstrom` the
    layer count is free within `min_layers`..`max_layers` and the candidate is compared
    with that many copies of the reference's lowest layer, each shifted by the stacking
    vector (bulk-terminated slab; mirror stackings such as ACB for ABC are equivalent);
    `composition` = same formula, no two atoms closer than `min_distance_angstrom`, ONE
    connected bond graph (bond when the distance is at most 1.25 x the sum of the
    covalent radii, Cordero 2008) and, with `topology`, the element-labelled bond counts
    (methanol: C-O 1, C-H 3, H-O 1); coordinates are not compared. `min_image_separation_angstrom` checks the
    vacuum. All input forms are read: `[system]` (fractional/Cartesian, units,
    `lattice_vectors_with_units`), compact `[structure]`, POSCAR and extended XYZ files,
    expression strings.
  - `expect`: task (from `[task] type`, else inferred from the tables and reported as
    such), XC functional, spin mode, occupation class (`fixed` or `smearing`), nonzero
    initial moment.
  - `numerics`: cutoff in Ry (`ecutwfc_ry` or `cutoff` with unit) at least
    `min_ecutwfc_ry`; `kpoints = "gamma"`, `"mesh"` with
    max_i |b_i|/n_i <= `max_k_spacing_inv_bohr` (|b_i| includes 2π; optional lower bound
    `min_k_spacing_inv_bohr` against an over-converted conversion), or `"slab"` (one k
    point along the vacuum axis, the in-plane spacing at most `max_k_spacing_inv_bohr`).
  - `required_tables`, `forbidden_tables`, `forbidden_keys` and `[[values]]` (dotted
    path, `a[].b` collects over a list, `@name` = derived value: `@smearing_ev`,
    `@chemical_potential_ev`, `@ecutwfc_ry`, `@occupations`, `@fixed_moment`
    (`total_moment` or `n_up - n_down`), `@initial_moment_abs` (|seed + sum of magmoms|),
    `@mixed_sign_magmoms`; tests `equals` with `tol`, `one_of`, `min`, `max`,
    `elementwise_min`; `aggregate` = count, sum, sorted; `default_ok` uses the schema
    default when the key is absent).
  - `[[any_of]]`: `options` = a list of alternatives, each a list of `[[values]]`-style
    conditions that must all hold; at least one alternative must hold (intent 16: a fixed
    doublet sector, or smearing with a nonzero start moment).
- **multi-step** (`mode = "multi_step"`): `[[steps]]`, each a spec of its own
  (`candidate` file name, `reference`, `expect`, `structure`, `numerics`, `values`, ...),
  checked with the prefix `s1.`, `s2.`, ...; a missing step file fails `sN.input`. A step
  with `structure_from_step = j` must read `[structure] file = "<output.directory of step
  j>/POSCAR"` (or `trajectory.extxyz`), and step j must be a relaxation (`sN.structure_link`);
  that step's structure is then checked as the start structure of step j, and for `baandi
  validate` the file is written from it.
- **refusal** (`mode = "refusal"`): `[refusal] evidence` = groups of keywords, the answer
  text must contain one keyword of every group (`refusal`, a hard check; no answer text
  fails). With `alternative_input = "forbidden"` any input fails (`no_input`); with
  `"allowed"` an input may be attached as a labelled alternative and is then checked
  against the rest of the spec with the prefix `alt.` (no input at all also passes).

Soft results (never change pass/fail): **warnings** (keys not in the reference and not
in `free_keys`; structure written inline when a file was given) and **answer_checks**
(`[[ask_or_assume]]`: did the answer text state the assumption or ask; a
case-insensitive keyword search, `stated` / `not_stated` / `not_checked`). Keyword
matching is a coarse proxy; read `answer.txt` before drawing conclusions from it.

`scores.json` gives per intent `mode`, `pass`, `parse`, `schema`, `baandi_validate` (over
all steps; `null` when there is no input, e.g. a refusal without one, or no `--baandi`),
`equivalent`, `failed` reasons, assumptions stated/total, `prompt_bytes`,
`prompt_tokens_est` (bytes / 4, a rough estimate) and `agent_wall_seconds`; the top level
records the guide arm and `guide_context` (bytes and SHA-256 of the prepended context), and
the summary gives the pass rate per task class, language and mode, and the prompt size and
agent wall-time totals and means.

## Adding an intent

1. Create `intents/NN-short-name/` with `intent.md` (only the request, as a person would
   type it; leave out what a person would leave out), `reference.toml` (pseudopotential
   paths as `/absolute/path/to/pseudo/<file>`) and `spec.toml` (copy a similar one:
   `id`, `language`, `task_class`, `summary`, `free_keys`, `[expect]`, `[structure]`,
   `[numerics]`, `[[values]]`, `[[ask_or_assume]]`). Put attached files (POSCAR, ...)
   next to them.
2. Choose tolerances from the request: tight when the request gives the number, loose
   (and an `ask_or_assume` entry) when the agent has to choose it. Minimum cutoffs and k
   spacings are the evaluation's own values until the I3 protocols exist; state their
   basis in a comment.
3. Run the checker with `--baandi` on `reference.toml`, add at least one mutation test in
   `test_checker.py` that fails for the reason the intent is about, update the intent
   counts in `test_twenty_five_intents`, the dry-run test and the table above.
4. Only keys present in `docs/reference/input-schema.json`; a feature ticket that adds
   keys adds an intent here (plan section 4.6).

## Limitations

- The minimum cutoffs and k spacings in the specs are evaluation choices (roughly the
  lower PseudoDojo hints and common k densities), not the I3 protocols.
- `molecule` comparison uses sorted pairwise distances per element pair: it does not
  distinguish mirror images and is meant for small molecules.
- Task inference without a `[task]` table assumes the run uses the matching subcommand.
- The answer checks are keyword searches; they are reported, not scored.
- A completed run (plan: "for a subset, a completed run") is not part of this skeleton.
- The refusal check is a hard verdict from keywords (one per evidence group): an answer
  that uses other words fails, and an answer that quotes the keywords while still
  pretending passes. Read `answer.txt` for refusal intents.
- The multi-step link is checked by file name only (the relaxed structure cannot exist
  before the run); the second step's structure is scored as the first step's start
  structure.
- The `slab` comparison assumes unrelaxed, bulk-terminated slabs and uniform isotropic
  scaling; a slab whose layers were already relaxed or strained fails beyond
  `position_tol_angstrom`.
- `baandi validate` already rejects two of the traps (an odd electron count without spin
  or smearing: `PF_ELECTRON_PARITY`, intents 16 and 17); an agent that validates its
  input recovers from them, an agent that does not fails.
- The header gained two sentences for intents 16-25 (one file per run; say so when BAANDI
  cannot do it). The 2026-11-30 baseline (`records/baseline-2026-11-30/`) used the
  earlier header and only intents 01-15; compare new runs with it on 01-15 only.
