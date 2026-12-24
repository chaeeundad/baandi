# Experimental KKR Week-2 Compatibility & Clean-Room Input Adapter Contract

> **Scope:** Clean-room input adapter and fail-closed compatibility preflight for
> fixed-width Fortran ASCII stock muffin-tin potentials and KKR/KKR-CPA decks
> (`crates/dft-cli/src/kkr_deck_adapter.rs`, Issue #221 / Workstream W2-3).
> No unverified physics assumption or silent projection/extrapolation is permitted.

## 1. Stock ASCII Muffin-Tin Potential Parser (`parse_stock_mt_potential`)

Parses fixed-width Fortran ASCII `*_mt_v` files (`4E20.13` and `4D20.13`, including
glued consecutive negative numbers without separating whitespace) directly from raw
bytes and converts all energies explicitly from Rydberg to Hartree (`1 Ry = 0.5 Ha`)
at the I/O boundary:

- `r(j) = exp(x_start + j * h)` for `j = 0..jmt`, `h = (x_end - x_start) / (jmt - 1)`,
  `r_mt = exp(x_end)`.
- `r * V(r)` in `Ry * Bohr` (nuclear `-2Z` included) -> `r_times_v_ha` in `Ha * Bohr`
  (nuclear `-Z` included) and `V_total_ha(r) = r_times_v_ha(r) / r`.
- `v_mtz_ry`, `vdif_ry`, `E_F_ry`, and core-state eigenvalues converted to Hartree.
- Per-spin total (`rho1`) and core (`rho2`) `4 pi r^2 rho_s(r)` radial density blocks.

### Strict NUL-Byte Hygiene

Some historical Fortran ASCII stock files contain trailing `\x00` padding bytes in
the text label suffix of core-state descriptor lines (`n l kappa eig_ry <label>`).

- Trailing `\x00` bytes are allowed **exclusively** in the non-numeric label suffix
  after the 4 numeric core-state fields, and the exact stripped byte count is recorded
  in `sanitized_label_nul_bytes`.
- **Any** `\x00` byte anywhere in a header line, numeric potential/density line, or
  the numeric prefix of a core-state line **fails closed** with
  `DeckAdapterError::EmbeddedNulInNumericData { line }`.

## 2. Explicit Spin-Channel Projection Policy (`StockSpinProjectionPolicy`)

When a stock potential has `nspin = 2` and the target deck is nonmagnetic
(`Spin Index Param = 1`), BAANDI **never** silently averages `(V_up + V_dn) / 2`:

| Policy | Behavior | Default? |
|---|---|---|
| `RejectSplitChannels { split_tol_ha }` | Computes `max\|V_up - V_dn\|` and `max\|r*(V_up - V_dn)\|`. Passes iff `max\|V_up - V_dn\| <= split_tol_ha` (recording `zero_split = true`). Fails closed with `SplitSpinChannelRejected` otherwise. | **Yes** (`1e-12 Ha`) |
| `ExplicitUnpolarizedAverage` | Opt-in: `V = 0.5 * (V_up + V_dn)` and `rho_tot = rho_up + rho_dn`. Records exact split metrics and policy in `SpinProjectionAudit`. | No |
| `SelectSpinUp` / `SelectSpinDown` | Opt-in: selects channel 0 or 1 potential and doubles its spin density. Records exact split metrics and policy in `SpinProjectionAudit`. | No |

## 3. Explicit Radial Resampling & Extrapolation Policy (`RadialResamplingPolicy`)

Resampling from a stock radial grid (`jmt` points ending at `stock_r_max_bohr`) onto
a target ASA sphere grid (`target_ndivin` points ending at `target_r_ws_bohr`) obeys:

1. **Cusp-preserving high-order Lagrange interpolation:** Interpolates smooth `r * V(r)`
   (never singular `V(r)`) on `x = ln(r)` via centered local Lagrange stencils (up to
   8-point / 7th-order when `n >= 8`, falling back to 6-point / 4-point on tiny grids),
   preserving the nuclear `-Z/r` cusp and achieving `< 1e-12` accuracy on smooth
   screened Coulomb potentials resampled from 501 -> 1001 points.
2. **Fail-closed radius-deficit guard:**
   - `RejectRadiusDeficit { tol_bohr }` (**DEFAULT**, `1e-9 Bohr`): fails closed with
     `RadiusDeficitRejected { stock_r_max_bohr, target_r_ws_bohr, tol_bohr }`
     whenever `stock_r_max_bohr < target_r_ws_bohr - tol_bohr`.
   - `ExplicitConstantBoundaryExtension` (explicit opt-in only): holds
     `V_rel(r) = V_rel(r_max)` continuously beyond `stock_r_max_bohr` (zeroing core
     density tail) and records `extrapolation_applied = true`, `extended_points`, and
     `radius_deficit_bohr` in `RadialResamplingAudit`.

## 4. Deck Compatibility Preflight Contract (`parse_kkr_deck_preflight`)

`parse_kkr_deck_preflight(i_new, position.dat)` produces a machine-readable
`DeckCompatibilityPreflight` that cleanly separates **native BAANDI executability**
from **confirmed upstream cross-code parity equivalence** using three structured
gap categories (`CompatibilityGapCategory`):

| Category (`category`) | Meaning | Blocks `native_executable`? | Blocks `upstream_equivalence_confirmed` & `compatible`? | Representative `CompatibilityGapCode` values |
|---|---|---|---|---|
| `native_unsupported` | BAANDI cannot execute this physics natively | **Yes** | **Yes** | `fully_relativistic_valence_unsupported` (`Val. Rel = 2`), `unsupported_core_relativity` (`Core Rel >= 2`), `unsupported_potential_type` (`Potential Type = 3`), `unsupported_spin_mode` (`Spin Index >= 2`), `unsupported_xc_functional` (e.g., PBE/Barth-Hedin), `unsupported_scf_method` (`LSMS`/`SRO`), `external_emesh_file_unsupported`, `finite_temperature_contour_unsupported` (`T > 0 K`), `unsupported_k_mesh_scheme`, `unsupported_k_mesh_symmetry` |
| `policy_selection_required` | BAANDI has an explicit opt-in knob, but caller did not specify the required policy or variant | **Yes** | **Yes** | `vwn_variant_ambiguous` (`Exch-Corr. LDA Type = 1` without explicit VWN5/VWN-RPA), `stock_spin_channel_split` (`nspin = 2` split stock potential under `reject_split`), `stock_radius_deficit` (`r_max < R_WS` under `reject_deficit`) |
| `upstream_equivalence_unconfirmed` | BAANDI **can** execute this physics natively behind opt-in flags, while upstream cross-code convention equivalence remains unconfirmed and MUST still fail closed for parity claims | **No** | **Yes** | `scalar_relativistic_valence_upstream_unconfirmed` (`Val. Rel = 1`), `dirac_core_confinement_upstream_unconfirmed` (`Core Rel = 1`), `cpa_charge_correction_convention_unconfirmed` (`Include CPA/SRO Charge Correction = 1`), `special_k_mesh_shift_unspecified` (`Scheme = 0` without `Explicit K-mesh Shift`), `contour_quadrature_unconfirmed` (`T = 0 K` without `Explicit Contour Quadrature :: semicircle_gauss_legendre`), `broyden_mixing_upstream_unconfirmed` (Broyden / `eSwitch > 0`, whereas linear/Anderson damped mixing runs natively) |

### Top-Level Decision Fields

- `native_executable`: `true` iff `native_blocking_gaps` is empty (zero `native_unsupported` and zero unresolved `policy_selection_required` gaps).
- `upstream_equivalence_confirmed`: `true` iff `native_executable && upstream_equivalence_gaps.is_empty()` (zero gaps of any category).
- `compatible`: strictly `native_executable && upstream_equivalence_confirmed`. Preserves fail-closed behavior (`DeckAdapterError::UnsupportedDeck` and CLI exit code `2`) whenever ANY native, policy, or upstream-equivalence gap remains.
- `blocking_gaps`: all gaps (each carrying `category`, `code`, and `detail`).
- `native_blocking_gaps`: subset of `blocking_gaps` in `native_unsupported` or `policy_selection_required`.
- `upstream_equivalence_gaps`: subset of `blocking_gaps` in `upstream_equivalence_unconfirmed`.

Calling `preflight.require_supported()` fails closed with
`DeckAdapterError::UnsupportedDeck(blocking_gaps)` whenever ANY gap is present.

## 5. CLI Preflight Command (`baandi kkr-preflight`)

```bash
baandi kkr-preflight <DECK_DIR> \
  [--output <AUDIT.json>] \
  [--spin-policy reject_split|explicit_average|average|spin_up|spin_down] \
  [--resampling-policy reject_deficit|explicit_constant_extension|constant_boundary] \
  [--vwn-variant vwn5|vwn_rpa]
```

Emits a structured JSON audit containing `native_executable`,
`upstream_equivalence_confirmed`, `compatible`, `policies`, `energy_origin`,
`k_mesh`, `contour`, `relativity`, `xc`, `electrostatics`, `mixing`,
`spin_audits`, `radius_audits`, `blocking_gaps`, `native_blocking_gaps`, and
`upstream_equivalence_gaps`. Exits `0` only when `compatible == true` (both
`native_executable == true` and `upstream_equivalence_confirmed == true`), and
exits code `2` whenever `compatible == false` (including when
`native_executable == true` with remaining `upstream_equivalence_unconfirmed`
gaps).

## 6. Unresolved Upstream Parity Assumptions (Never Guessed Silently)

Before claiming quantitative parity against an external KKR-CPA deck (such as a
MuST/LSMS deck), all unresolved policy and upstream-convention assumptions below
MUST be explicitly confirmed from public documentation or explicit user input —
BAANDI fails closed rather than guessing:

| Assumption | Category | Fail-Closed Guard in BAANDI |
|---|---|---|
| `nspin = 2` ferromagnetic stock potential imported into a nonmagnetic (`Spin Index = 1`) deck | `policy_selection_required` | `StockSpinProjectionPolicy::RejectSplitChannels` (`--spin-policy reject_split`) rejects unless explicitly overridden (`explicit_average`/`average`, `spin_up`, `spin_down`) |
| Stock outer radius `r_max < R_WS` (e.g., elemental stock sphere smaller than alloy ASA sphere) | `policy_selection_required` | `RadialResamplingPolicy::RejectRadiusDeficit` (`--resampling-policy reject_deficit`) rejects unless explicitly overridden (`explicit_constant_extension`/`constant_boundary`) |
| `Exch-Corr. LDA Type = 1` (VWN5 vs VWN-RPA ambiguity) | `policy_selection_required` | `vwn_variant_ambiguous` / `[kkr].xc_functional = "vwn"` fails closed until `"lda_vwn5"` (`--vwn-variant vwn5`) or `"lda_vwn_rpa"` (`--vwn-variant vwn_rpa`) is declared |
| Scalar-relativistic valence (`Val. Electron Rel = 1`) radial/t-matrix conventions | `upstream_equivalence_unconfirmed` | Natively executable via `valence_relativity = "scalar_relativistic"`, flagged as `scalar_relativistic_valence_upstream_unconfirmed` until cross-code verified |
| Dirac core (`Core Electron Rel = 1`) finite-sphere confinement & semi-core boundary | `upstream_equivalence_unconfirmed` | Natively executable via `core_mode = "dirac_live"` + explicit `core_shells`, flagged as `dirac_core_confinement_upstream_unconfirmed` until cross-code verified |
| Screened impurity electrostatic screening constant `beta_scr` (`Include CPA/SRO Charge Correction = 1`) | `upstream_equivalence_unconfirmed` | Natively executable via `[scf.electrostatics]` with explicit `beta_scr` (zero default), flagged as `cpa_charge_correction_convention_unconfirmed` |
| Special k-mesh shift convention (`[0,0,0]` Gamma-centered vs `[0.5,0.5,0.5]` half-shifted) | `upstream_equivalence_unconfirmed` | `special_k_mesh_shift_unspecified` fails closed for parity unless `Explicit K-mesh Shift` is declared |
| Complex energy contour node quadrature rule (`T = 0 K` Gauss-Legendre semicircle vs alternative arc/mesh) | `upstream_equivalence_unconfirmed` | `contour_quadrature_unconfirmed` fails closed for parity unless `Explicit Contour Quadrature :: semicircle_gauss_legendre` is declared |
| Broyden mixing + CPA `eSwitch` schedule | `upstream_equivalence_unconfirmed` | `broyden_mixing_upstream_unconfirmed` (BAANDI executes natively with linear/Anderson damped mixing) |
