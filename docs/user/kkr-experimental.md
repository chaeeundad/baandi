# Experimental Native KKR-ASA / Single-Site CPA (`baandi kkr`)

> **Status:** Experimental (Issue #221). Not part of BAANDI's validated release scope.
> Independent three-way cross-code validation results (pure fcc `Ag`, `Cu50Ni50`,
> `Ag50Pd50`, and `Ni90Cr10` against `JuKKR` and `MuST`), causal `ChargeCorr` A/B
> caveats, and `Ag50Pd50` seeded vs raw atomic-start fail-closed limits are documented in
> [docs/validation/kkr-cpa-threeway-report.md](../validation/kkr-cpa-threeway-report.md).
> CLI outputs remain explicitly tagged `verification_status = "experimental_unvalidated"`.

## CLI Usage

```bash
baandi kkr <INPUT.toml> [--output-dir <DIR>] [--validate-only]
```

- `<INPUT.toml>`: Versioned KKR input file (`schema_version = 1`). All relative file
  paths (`potential_csv`, `core_density_csv`, `[output].directory`) resolve relative
  to the directory containing `<INPUT.toml>`.
- `--output-dir <DIR>`: Overrides `[output].directory` (default: `results` next to
  `<INPUT.toml>`).
- `--validate-only`: Parses and strictly validates the TOML schema, unit conversions,
  lattice, k-mesh, potential CSVs, and (for SCF) core density CSVs and iteration-0
  state without running the solver or writing any output files.

### Transactional Output Contract

All numerical work, convergence checks, and SHA-256 digests complete in memory before
any output artifact is committed. Output files are staged to sibling temporary files,
flushed with `sync_all()`, and atomically renamed into `--output-dir` (with
`kkr_provenance.json` committed last).

If input validation fails, an unsupported mode/option is requested, or ANY energy or
CPA point fails to converge or produces non-finite values, `baandi kkr` exits nonzero
and writes **zero** success or partial artifacts.

## Versioned TOML Input Contract (`schema_version = 1`)

Every table uses strict `deny_unknown_fields`: unknown keys are rejected immediately.

### Fixed-Potential Pure-Metal ASA DOS Example

```toml
schema_version = 1
mode = "fixed_potential_dos"

[units]
length = "bohr"      # "bohr" | "angstrom"
energy = "hartree"   # "hartree" | "rydberg"

[lattice]
bravais = "fcc"      # "fcc" | "bcc" | "sc" (paired with `a`)
a = 7.6              # in [units].length
# Alternatively, omit `bravais`/`a` and supply 3 lattice vector rows:
# vectors = [[0.0, 3.8, 3.8], [3.8, 0.0, 3.8], [3.8, 3.8, 0.0]]

[kkr]
lmax = 2
v_mtz = 0.0          # interstitial muffin-tin zero in [units].energy (must match CSV header)
eta = 0.03           # retarded broadening Im(z) > 0 in [units].energy
spin = "nonmagnetic" # ONLY "nonmagnetic" is supported

[k_mesh]
grid = [4, 4, 4]
shift = [0.0, 0.0, 0.0] # optional; default [0, 0, 0]
symmetry = "fcc_oh"     # "off" (default) | "fcc_oh" (requires primitive fcc, n=n=n, unshifted)

[energy_grid]
e_min = 0.05         # relative to v_mtz, in [units].energy
e_max = 0.45         # relative to v_mtz, in [units].energy
n_points = 41
e_fermi = 0.25       # optional reference Fermi level relative to v_mtz

[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv" # Pathway A CSV format (CommonMuffinTinPotential::from_csv_str)

[output]
directory = "results" # optional; overridden by --output-dir
```

### Fixed-Potential Multi-Component Single-Site CPA Example

For non-relativistic ASA potentials, including CSVs converted from ASA data
by `kkr-import-must`, set `potential_shape = "asa"` in the existing `[kkr]`
table. This selects the sphere-integrated DOS used by the pure-metal path
and reports the DOS of each component and angular momentum channel.
Omitting the shape or setting `"muffin_tin"` retains the non-relativistic
Lloyd calculation. Scalar-relativistic CPA continues to use the ASA integral.

The shape selects a DOS convention independently of the k-point grid.
Choose it from the source calculation before running CPA. Both paths check
CPA residuals and apply their own causality checks by default. A failed
check stops the calculation without retrying another convention.
For a pure endpoint, provide just the occupied component at concentration 1.

When two or more `[[components]]` are listed (concentrations strictly positive and
summing to `1.0` within `1e-12`), an explicit `[cpa]` section with
`allow_experimental = true` is mandatory so an unvalidated alloy path is never
entered silently:

```toml
[[components]]
label = "A"
concentration = 0.6
potential_csv = "pot_a.csv"

[[components]]
label = "B"
concentration = 0.4
potential_csv = "pot_b.csv"

[cpa]
allow_experimental = true
max_iterations = 200
tolerance = 1e-10
mixing_alpha = 0.5
enforce_causality = true
```

### Experimental ASA SCF Section (`mode = "experimental_scf"`)

`[scf]` is **rejected** in `fixed_potential_dos` mode and **required** (with
`allow_experimental = true`) in `experimental_scf` mode. Each component must also
provide `atomic_number`, `core_electrons`, and `core_density_csv` (`r_bohr,n_core`
matching the potential radial mesh).

### Week-2 Explicit Opt-In Physics Knobs (Preserving Week-1 Defaults)

All Week-2 physical compatibility options are **strictly opt-in**: omitting them
reproduces the Week-1 baseline (`non_relativistic`, `lda_pz81`, `core_mode = "frozen"`,
`electrostatics.model = "none"`) bit-for-bit.

- In `[kkr]`:
  - `valence_relativity`: `"non_relativistic"` (default) | `"scalar_relativistic"`
    (`"fully_relativistic"` fails closed).
  - `speed_of_light_au`: optional `f64` (defaults to CODATA 2018 `137.035999084`
    when `"scalar_relativistic"`; rejected when `"non_relativistic"`).
  - `xc_functional`: `"lda_pz81"` (default) | `"lda_vwn5"` | `"lda_vwn_rpa"`.
    Ambiguous `"vwn"` / `"lda_vwn"` and unsupported `"pbe"` / `"lda_hl"` fail closed.
- In `[[components]]`:
  - `core_shells`: optional array of subshell labels (e.g. `["1s1/2", "2s1/2", "2p1/2", "2p3/2"]`),
    required for every component when `scf.core_mode` is `"non_relativistic_live"` or
    `"dirac_live"` (degeneracy sum must match `core_electrons`), and rejected when
    `core_mode = "frozen"`.
- In `[scf]`:
  - `core_mode`: `"frozen"` (default) | `"non_relativistic_live"` | `"dirac_live"`.
  - `core_speed_of_light_au`: optional `f64` (only valid with `core_mode = "dirac_live"`).
  - `[scf.electrostatics]` (`deny_unknown_fields`):
    - `model = "none"` (default; rejects `beta_scr` / `alpha_onsite`)
    - `model = "screened_impurity_asa"` (requires explicit `beta_scr`; never guessed!)
    - `model = "screened_impurity_with_onsite"` (requires explicit `beta_scr` and `alpha_onsite`)

Every completed run records `physics_execution_audit` in `kkr_provenance.json` (and
`kkr_scf_summary.json` for SCF) documenting the exact relativity mode, XC functional /
VWN variant, live core shells solved & eigenvalues, electrostatics model, Madelung
energy/shifts, and site-averaged ASA total-energy breakdown.

## Deck Preflight CLI (`baandi kkr-preflight`)

```bash
baandi kkr-preflight <DECK_DIR> \
  [--output <AUDIT.json>] \
  [--spin-policy reject_split|explicit_average|spin_up|spin_down] \
  [--resampling-policy reject_deficit|explicit_constant_extension] \
  [--vwn-variant vwn5|vwn_rpa]
```

Audits `i_new`, `position.dat`, and referenced stock `*_mt_v` files with fail-closed
defaults (`reject_split`, `reject_deficit`, no VWN guess) and exits code `2` whenever
any blocking compatibility gap remains. See
[kkr-week2-compatibility.md](kkr-week2-compatibility.md) for the full contract and
unresolved upstream parity assumptions.

```toml
mode = "experimental_scf"

[[components]]
label = "A"
concentration = 1.0
potential_csv = "pot_a.csv"
atomic_number = 13.0
core_electrons = 10.0
core_density_csv = "core_a.csv"

[scf]
allow_experimental = true
max_iterations = 50
energy_tol = 1e-6        # in [units].energy
charge_tol = 1e-6        # electrons
potential_rms_tol = 1e-6 # in [units].energy
cpa_tol = 1e-9           # per-contour-point CPA t/tau infinity-norm ceiling
contour_e_bot = -0.6     # lower contour anchor relative to v_mtz, in [units].energy
contour_points = 24      # Gauss-Legendre semicircle nodes (>= 4)
contour_min_imag = 0.01  # minimum Im(z) floor (> 0), in [units].energy
checkpoint_file = "kkr_checkpoint.json" # optional; relative to output_dir
resume = false           # requires checkpoint_file when true

[scf.mixing]
scheme = "anderson"      # "linear" ({ beta }) | "anderson" ({ beta, history })
beta = 0.2
history = 6
```

## Outputs and Provenance Tags

- **Fixed-potential pure-metal DOS** (`scope = "experimental_fixed_potential_pure_metal_dos"`):
  writes `kkr_dos.csv` (total + `l = 0..=lmax` ASA sphere DOS in `states / (Ha * cell)`
  and `states / (Ry * cell)`) and `kkr_provenance.json`.
- **Fixed-potential CPA DOS** (`scope = "experimental_fixed_potential_cpa_dos"`):
  writes `kkr_dos.csv` (stationary CPA Lloyd DOS, effective and component spectral
  weights, CPA iteration counts and residuals) and `kkr_provenance.json`.
- **Experimental SCF** (`scope = "experimental_asa_scf"`):
  wired natively into `baandi kkr` via `AsaKkrScfEvaluator`, writing
  `kkr_scf_summary.json`, optional transactional checkpoints (`kkr_checkpoint.json`),
  and `kkr_provenance.json`. Any nonconvergence, non-finite value, or dual-start
  CPA split (`dual_start_tol = 1e-6`, unmixed `cpa_res < 1e-8`) fails closed with a
  nonzero exit and writes zero success artifacts.

`kkr_provenance.json` records `schema_version`, `mode`, `scope`,
`verification_status`, `input_sha256`, `potential_sha256s`, `output_sha256s`,
explicit internal/input units (`bohr`, `hartree`), `v_mtz_ha`, `lmax`, `eta_ha`,
k-mesh metadata, and convergence/residual summaries.

## Explicitly Unsupported Combinations (Fail-Closed)

The following inputs are rejected with nonzero exit and zero output artifacts:

- Unknown TOML fields or `schema_version != 1`.
- Any magnetic or spin-orbit mode (`spin = "collinear"`, `"noncollinear"`, `"soc"`,
  or `soc = true`). Only `spin = "nonmagnetic"` is implemented.
- Full-potential KKR (`full_potential = true` or `potential_shape = "full_potential"`).
- `eta <= 0`, non-finite scalars, `lmax > 8`, or potential CSV `v_mtz_ha` differing
  from `[kkr].v_mtz` (no silent post-hoc energy-zero shift).
- Multi-component CPA without `[cpa].allow_experimental = true`, or `[cpa]` with a
  single component.
- `[scf]` inside `mode = "fixed_potential_dos"`, or `mode = "experimental_scf"`
  without `[scf].allow_experimental = true` or component core metadata.
- `k_mesh.symmetry = "fcc_oh"` on non-fcc lattices, non-uniform grids, or shifted meshes.
- Any CPA point hitting `max_iterations`, violating retarded causality, or producing
  non-finite matrices.

## Experimental SCF Architecture and Validation Roadmap

The native KKR-ASA SCF architecture separates pure physics, fail-closed control, and
CLI/persistence along frozen contracts (`crates/dft-physics/src/kkr/scf_contract.rs`):

1. **Complex Energy-Contour Valence Charge:** Semicircular upper-half-plane
   Gauss-Legendre contour from `contour_e_bot` to `E_F` with `Im(z) >= contour_min_imag`,
   evaluating radial `R_l^scatt(r; z)` and `H_l^scatt(r; z)` profiles per site/component
   (and solving single-site CPA at every contour node for multi-component runs).
2. **Core + Valence `E_F` Neutrality:** Explicit fixed radial core density `n_core(r)`
   plus contour-integrated valence density `n_val(r)`, solving for `E_F` to enforce
   `sum_alpha c_alpha (N_core,alpha + N_val,alpha(E_F)) = sum_alpha c_alpha Z_alpha`.
3. **Spherical Hartree + LDA-PZ Potential Update & Mixing:** Radial Poisson Hartree
   potential plus BAANDI's existing Slater+PZ81 LDA XC (`dft_physics::xc::lda_pz`),
   anchored to `v_mtz_ha`, mixed via `Linear` or `Anderson` history.
4. **Fail-Closed Control & Transactional Restart:** Every iteration audits finiteness,
   all convergence tolerances, and strict per-contour-point CPA caps/residuals before
   atomically committing a SHA-256-verified checkpoint (`temp + sync_all + rename`) so
   aborted runs resume cleanly from the last accepted state.
5. **Staged Validation Order:** Analytic Hartree/contour checks and synthetic
   pure-metal SCF convergence come first, followed by pure-metal SCF cross-validation
   before any binary alloy SCF validation is claimed.
