# ADR 0066: DFT+U (Dudarev) functional, projectors, SCF coupling and derivatives (MF10)

- Status: **Proposed** 2026-11-30 (task DFTU-DESIGN; no code yet). Accepted
  only after DFTU-1 level-1 gates, DFTU-2 derivative gates and the QE 7.6
  level-2 comparison (design section 11) pass, and after the owner's review.
- Scope: `dft_physics::hubbard` (new), `dft_engine::refscf::hubbard` (new) and
  the `k_map` / `electronic_map` integration, `EnergyAudit`, derivative ledger,
  `[hubbard]` and `[spin] starting_magnetization` in `dft-cli`, outputs.
- Relates to: design [`dftu-design.md`](../roadmap/dftu-design.md) (normative
  formulas and gates); scope decision U1 (`AGENTS.md`), MF10 of
  `master-plan-proposal.md`; `state-contracts.md` (HubbardModel /
  HubbardState proposal); ADR 0033 (derivative ledger, Hubbard row); ADRs
  0043/0044 (verification); ADR 0050 (TR reduction, spin swaps disabled);
  ADR 0059 (trial orbitals, R4A Loewdin); ADR 0063 (cRPA U); ADR 0017
  (writers in the CLI only); `rpa-crpa-plan.md` stage R6.

## Context

Scope decision U1 places DFT+U (MF10) after collinear spin, occupations and
symmetry, all of which exist in the reference drivers. Transition-metal oxides
(the first target materials) need it; cRPA (ADR 0063) already produces U and
J that need a consumer (R6). No Hubbard code exists; `[hubbard]` is rejected
by the input parser and records say `"hubbard":"none"`.

## Decision

1. **Functional.** Simplified rotationally invariant Dudarev form
   `E_U = sum_I (U_eff,I/2) sum_s Tr[n^{Is}(1 - n^{Is})]`,
   `U_eff = U - J`, with the fully localized limit double counting contained
   in the expression (no extra subtraction). Potential
   `V^{Is} = U_eff (1/2 I - n^{Is})` defined as `dE_U/dn^{Is}_{m'm}`.
   Liechtenstein form, inter-site V, noncollinear/SOC, USPP/PAW and
   linear-response U are out of slice 1 and reject.
2. **Projectors.** Atomic orbitals from UPF `PP_CHI` (`l <= 3`) built exactly
   as the ADR 0059 trial orbitals (same phase, `Omega^{-1/2}`, real
   harmonics, radial rule; no renormalization in the sphere). Two projector
   types: `ortho-atomic` (default; Loewdin orthonormalization of the **full
   AO set of all atoms** in the plane-wave space per k, `Phi~ = Phi O^{-1/2}`,
   reject when `lambda_min(O) <= 1e-10`) and `atomic` (raw AOs, eigenvalues
   outside [0, 1] reported, never clipped). The R4A band-window Loewdin
   functions are a different object (they agree only for a complete window);
   the plan's statement that they are the same is corrected.
3. **Occupation matrices.**
   `n^{Is}_{mm'} = sum_k w_k sum_n f_nks <phi_m|psi><psi|phi_m'>`, normalized
   k weights, `f in [0, 1]` per spin channel without capacity (unpolarized:
   `n^up = n^down = n/2`), explicit Hermitization, deterministic accumulation
   order (band, then global k order; ascending-rank tree sums), replicated
   small matrices. With symmetry: group average with real-harmonic rotation
   matrices `D^l(R_c)` over identity-spin operations and the atom
   permutation, then `Re` for TR reduction; pinned by the full-mesh gate.
4. **Operator.** A separate `HubbardOperator` (packed columns per k block,
   complex Hermitian coupling per site and spin, per-band and block paths, no
   allocation per orbital) added after the unchanged nonlocal operator. No
   operator, no mixer block and no extra arithmetic when `[hubbard]` is
   absent or every `U_eff = 0` (bit-identical runs). Projection and expansion
   go through a two-method interface with a metric `M` (`M = I` for plane
   waves) so Track A (PW+AO, `S != I`) can supply its own columns and `S`.
5. **SCF.** The map becomes `(rho_in, n_in) -> (rho_out, n_out)`; `n_out` is
   recomputed from the orbitals of every map. Default mixing is **joint**:
   the occupation-matrix parameters join the Broyden vector with metric
   weight `|U_eff|` (Ry; slice 1 rejects `U_eff < 0`, so the weight is never
   signed and sites cannot cancel), counted once across ranks. `lagged`
   (density-only mixing, `n_in = n_out` of the previous map) stays as an A/B
   switch. The stop rule reads the joint norm. Verification adds two separate
   checks, both reported with their utilization: (a) per site and spin,
   `||Delta n^{Is}||_F <= tau_n` (1e-5 strict class, 1e-4 standard; no
   averaging across sites or spins); (b) the aggregate Hubbard energy budget
   `sum_I sum_s mult (|U_eff,I|/2) ||Delta n^{Is}||_F^2 <= eps_class / 2`.
   Kept-HX reuse is disabled while a Hubbard operator is active. Starting
   matrices are isotropic from the UPF shell occupation and the species
   starting magnetization. Drivers in slice 1: the reference spin/Fermi-Dirac
   driver only (`electronic`, `electronic_map`: scalar FD, collinear fixed
   and FD); unpolarized insulators run as collinear with zero total moment.
   The fixed-occupation unpolarized k driver (`k_map`) and the real-Gamma
   driver reject Hubbard inputs with a named message; native support there is
   **deferred** to a later ticket (design 6.6).
6. **Energy accounting.** `E = E_KS + E_U[n_out]`, `F = E - TS`; band form
   subtracts `Re Tr[V(n_in) n_out]` once and adds `E_U[n_out]`;
   Harris-Foulkes uses `E_U[n_in] + Re Tr[V(n_in)(n_out - n_in)]`; their
   difference `R_U = -(U_eff/2)||n_out - n_in||_F^2` (exact) enters
   `functional_difference_bound`. `EnergyAudit.hubbard: Option<_>`.
7. **Derivatives.** Ledger entry `hubbard` with `force_available =
   stress_available = false` in slice 1 (requests reject). Slice 2 implements
   Hellmann-Feynman forces and stress for both projector types, including
   the Loewdin derivative term
   `W^H dX W = -[W^H dO W]_ab / (s_a s_b (s_a + s_b))`; if the ortho-atomic
   term fails its gate, only `atomic` derivatives are released and
   `ortho-atomic` requests keep rejecting. Never a partial force.
8. **Site-resolved starting magnetization** `[spin] starting_magnetization`
   per species label (new, general; absent = bit-identical to today), required
   to seed AFM states.
9. **Input and outputs.** `[hubbard]` with `form`, `projector`, `mixing`,
   `[[hubbard.site]]` (`species`, `shell` or `l`/`channel`, `u_ev`/`u_ha`/
   `u_source`, `j_ev`/`j_ha`), units converted at the CLI boundary;
   `results.json` model record (sites, U/J/U_eff in Ha and eV, AO set,
   projector fingerprint) and state (matrices, eigenvalues, eigenvectors,
   traces, site moments, `E_U`, defects, residual bound),
   `hubbard_occupations.csv` with an independent reader test.
10. **cRPA handoff.** `u_source` reads the static Hubbard averages of
    `crpa.json` (`U = UU`, `J = JJ`); fingerprint core fields (UPF SHA-256,
    species, atoms, l, channel, harmonic convention) must match, the
    `construction` field may differ only with
    `accept_construction_mismatch = true`, recorded.
11. **Formal items** H1-H6 (design section 10) in
    `formal/BaandiMath/BaandiMath/Hubbard.lean` with a theorem-to-Rust map,
    audited by `scripts/check_lean.sh`.
12. **Validation.** Pre-registered level-1 gates (U = 0 bit identity,
    independent matrix oracle, invariance, exact derivative, symmetry
    full-versus-reduced, dE/dU, determinism, term-isolated force and stress FD,
    MF13/MF14 caps) and level-2 QE 7.6 gates (NiO, MnO, FeO or CoO, ZnO,
    SrVO3; U-induced energy 1e-5 Ha, `E_U` 1e-5 Ha, occupation eigenvalues
    1e-4, moments 1e-3 mu_B, gap 0.01 eV, forces 1e-4 Ha/Bohr, stress
    1e-5 Ha/Bohr^3) under the identical conditions of design 11.3.

## Consequences

- New module, no new crate dependency (faer provides the Hermitian EVD);
  `ownership.toml` unchanged (dft-physics already depends on dft-upf).
- The derivative ledger now has a real "active but unavailable" term; force,
  stress and relaxation requests on Hubbard inputs reject until DFTU-2.
- NSCF/bands/DOS/subspace/response commands and checkpoint continuation reject
  Hubbard ground states until a later ticket (frozen-`V_U` NSCF, `n` in the
  checkpoint payload).
- `state-contracts.md` proposed rejecting nonorthogonal projectors; this ADR
  admits `atomic` as an explicitly named model with reported eigenvalue
  excursions, because it is the established plane-wave convention and the
  simplest derivative path. The owner admitted `atomic` projectors (decision 1 below).
- Kept-HX speedups do not apply to Hubbard runs in slice 1.

## Owner decisions (2026-11-30)

The three open questions were answered by the owner, all with the recommended
option:

1. `atomic` projectors are admitted alongside the default `ortho-atomic`
   (explicit model; occupation eigenvalues outside [0, 1] are reported, never
   clipped).
2. Default mixing is `joint` (occupation matrices in the Broyden vector);
   `lagged` stays as an A/B switch.
3. Site-resolved starting magnetization is part of DFTU-1.

## Owner review amendment (2026-11-30)

Negative `U_eff` is rejected in slice 1; the convergence metric weight and
all error estimates use `|U_eff,I|`, so sites cannot cancel; the
post-convergence verification separates a per-site occupation tolerance
(U-independent) from a total Hubbard energy error budget (half the accuracy
class). Details: design 5.1, 6.3, 6.4.

## Implementation amendment (DFTU-1, 2026-11-30)

Branch `orch/dftu-impl`. Implemented: `dft_physics::hubbard` (projectors,
occupations, energy, rotation/symmetrization, operator with the Track A
projector interface), `dft_engine::refscf::hubbard` (shared state, operator
wrapper, joint/lagged mixing, energy ledger, design 6.4 checks), the spin/FD
reference driver integration (`electronic`, `electronic_map`), site-resolved
starting magnetization (`refstart`, `electronic`), derivative ledger entry
(`forces::derivative_ledger_with_hubbard`), `[hubbard]` input and outputs
(`dft-cli::hubbard_out`). Evidence: `tests/reference/hubbard/README.md`.

The three open questions are implemented with the design's recommendations
as provisional answers, each switchable without rework: `ProjectorKind`
(both variants; removing `Atomic` touches the parser only), `HubbardMixing`
(default `Joint`; `Lagged` an A/B input value), `ScfOptions::starting_magnetization`
(a general option independent of `[hubbard]`). The owner review of
2026-11-30 (U_eff < 0 rejects, `|U_eff|` in every convergence quantity, the
separate per-site tolerance and energy budget) is implemented.

Not in this slice (rejected with a named message): the fixed-occupation
unpolarized k driver and the real-Gamma driver (unpolarized insulators run as
collinear with zero moment), k-point pools (Hubbard runs keep the
distributed layout), `u_source` cRPA import, structure-file `magmom`
mapping, checkpoints, runtime control, non-SCF commands, forces and stress.

### Opt-in delayed joint history

For collinear pure plane waves, `[hubbard]` accepts `mixing = "joint-delayed"`.
Use it to test sensitivity to early secants in competing SCF basins. It
does not select a ground state. The default remains `joint`. Inactive
Hubbard models (all effective U zero) bypass the delay entirely.

Write x = (rho, m, pack(n)), rho = up + down, m = up - down and F = y - x.
For smooth components the ordinary step is

    x' = x - sum_i gamma_i dx_i + beta S (F - sum_i gamma_i dF_i)

where differences are previous minus current and one Gram solve supplies
the coefficients for all blocks. Outside the smooth set x' = x + beta F.
Canonical transform fixes rho(0) = N / volume and, for fixed moment,
m(0) = M / volume. Thus F, dx and dF vanish there and the step preserves
both targets. Free m(0) retains unit screening. The replicated occupation
tail remains smooth with unit screening and its original metric contribution
on rank zero only. With empty history it takes the same linear step
n' = (1 - beta) n_in + beta n_out in packed coordinates. No occupations,
projectors, initial spin densities or convergence tolerances are changed.

Iteration 1 starts empty. Before mixing on SCF iterations 2 and 3, clear
the previous pair, difference buffers, history counters, Gram cache and
diagnostics in place. With no previous pair the solve is empty, so these
three updates use no secants. Update 3 saves x and F for use at 4.
This is equivalent to a fresh mixer with the same configuration because
the next insertion depends only on the saved pair and history count, and
the cached Gram entries are invalidated. Screening, metric, conditioning
policy and allocation survive. Extra eigenvalue solves and verification
maps do not advance this schedule. The SCF iteration budget and both
standard and strict acceptance tests stay unchanged.
