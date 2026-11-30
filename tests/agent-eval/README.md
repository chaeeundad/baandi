# Intent-to-input evaluation (block I6)

Measures how well an LLM agent turns a plain request ("bcc Fe magnetic moment with
PBE") into a correct BAANDI input. Plan and definition of success:
[intent-to-input-plan.md](../../docs/roadmap/intent-to-input-plan.md) sections 2 and 3
(block I6). This is the skeleton with 15 intents; the score is recorded, not a CI gate.

```
tests/agent-eval/
  intents/NN-name/intent.md        the prompt a person would type (8 Korean, 7 English)
  intents/NN-name/reference.toml   expert reference input (passes `baandi validate`)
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

DFT+U, cRPA, spin-orbit and PAW/USPP intents are not included (not on this branch).
Pseudopotentials are named as in `examples/`: `/absolute/path/to/pseudo/<file>`, with
`Si.pz-vbc.UPF` (LDA) and the PseudoDojo NC-SR v0.4 PBE standard files `<Element>.upf`.
No UPF file is in the repository.

## Running

Dry run (the reference inputs are used as the agent's answers; tests the pipeline,
must score 15/15):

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
python3 -I tests/agent-eval/run_eval.py --agent-cmd 'codex exec {prompt}' ...
```

Placeholders: `{prompt}`, `{prompt_file}` (the same text in a file), `{workdir}` (the
agent's working directory, which holds the attached files) and `{output}`
(`{workdir}/input.toml`). The agent must write `input.toml` in its working directory;
otherwise the last ```` ```toml ```` block of its stdout is taken. `--guide none` gives
only a short header (task, UPF names) and the intent; `--guide docs` prepends
`README.md`, `docs/cli.md` and `docs/reference/input-keys.md`. `--intent 03` runs one
intent; `--print-prompt 03 [--guide docs]` prints a prompt without running anything.
Per intent the output directory keeps `prompt.txt`, `answer.txt`, `stderr.txt`,
`input.toml` and `verdict.json`; `scores.json` holds the summary.

The checker alone:

```sh
python3 -I tests/agent-eval/checker.py CANDIDATE.toml tests/agent-eval/intents/03-fe-bcc-magnetic \
  [--baandi target/debug/baandi --pseudo-dir DIR ...] [--answer answer.txt]
```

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
    `min_ecutwfc_ry`; `kpoints = "gamma"` or `"mesh"` with
    max_i |b_i|/n_i <= `max_k_spacing_inv_bohr` (|b_i| includes 2π).
  - `required_tables`, `forbidden_tables`, `forbidden_keys` and `[[values]]` (dotted
    path, `a[].b` collects over a list, `@name` = derived value such as `@smearing_ev` or
    `@chemical_potential_ev`; tests `equals` with `tol`, `one_of`, `min`, `max`,
    `elementwise_min`; `aggregate` = count, sum, sorted; `default_ok` uses the schema
    default when the key is absent).

Soft results (never change pass/fail): **warnings** (keys not in the reference and not
in `free_keys`; structure written inline when a file was given) and **answer_checks**
(`[[ask_or_assume]]`: did the answer text state the assumption or ask; a
case-insensitive keyword search, `stated` / `not_stated` / `not_checked`). Keyword
matching is a coarse proxy; read `answer.txt` before drawing conclusions from it.

`scores.json` gives per intent `pass`, `parse`, `schema`, `baandi_validate`,
`equivalent`, `failed` reasons and assumptions stated/total, and a summary with the pass
rate per task class and per language.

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
   count in `test_fifteen_intents` and the table above.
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
