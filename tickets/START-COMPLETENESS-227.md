TASK_ID: START-COMPLETENESS-227

GOAL: Stop the cold k start from leaving out a whole symmetry component of a state, which lets the SCF converge without a (partly) occupied level (issue #227).
- The fix is a deterministic, answer-free completion of the start.
- It is a switch, default off, until the multi-system evidence below decides the default.

OWNED_FILES:
- crates/dft-engine/src/refstart.rs (k start only)
- crates/dft-numerics/src/switches.rs (two new switches)
- tickets/START-COMPLETENESS-227.md
- docs/design/start-completeness.md (new)
- crates/dft-engine/tests/paw_scf.rs (the diagnostic scan; its fixture helpers live there)

READ_ONLY_CONTEXT:
- issue #227
- docs/roadmap/uspp-paw-symmetry-spec.md sections 10.1, 10.6 and 10.7
- tests/reference/uspp-paw/sym-scf-2026-12-11/ec2-logs/seed-intervention-f785aa38.log

INPUT_CONTRACT:
- Mechanism (shown in spec 10.7). The start keeps the lowest `bands` Ritz vectors of the atomic (plus kinetic) span. When the kept block has exactly zero weight on one symmetry component, an exactly symmetric Hamiltonian keeps that weight at zero in every Davidson step. The state is then never found, and both the residual check and the coverage check pass.
- A column with weight 6.2e-4 on that component, built from the dropped Ritz vectors without using the answer, recovers the reference to 3e-13 Ha. An equally sized column with weight 1.3e-20 does not.

PHYSICS_CONVENTIONS: docs/physics-conventions.md (unchanged; no physics changes).

IMPLEMENTATION_STEPS:
1. Add a choice switch `REFSCF_START_RANDOM` (off|on, default off) and a number switch `REFSCF_START_RANDOM_AMPLITUDE` (default 0.05, valid range (0, 1]).
2. When the switch is on, after Rayleigh-Ritz and the truncation, the highest kept column of the complex k start gets a perturbation.
   - The perturbation is `amplitude * r`, where `r` has unit expected norm over the whole k basis.
   - Each entry of `r` is a pure function of (k point bits, global basis index, column index), through splitmix64.
   - The column is then re-orthonormalized against the others, so the rank is kept.
   - It applies only when the top band is empty in the lowest filling (bands - 1 hold all electrons), so the start density is unchanged.
   - When the start H X is kept, it is recomputed by one block application.
   (Design history and the reasons: docs/design/start-completeness.md.)
3. The Gamma real start (`start`) and supplied or seeded starts are unchanged in this ticket (follow-up after measurement).
4. Tests, all EC2 or H200 builds (no Mac cargo):
   - P4 USPP 12-band fixture, symmetry off: switch off reproduces the 5.09e-5 Ha miss; switch on reaches the 16-band reference within 1e-10 Ha.
   - A deterministic check: the same start from 1 and 2 ranks (or two pool layouts) gives the same columns to roundoff.

TEST_COMMANDS:
- scripts/check.sh dft-engine (on EC2)
- cargo test --release -p dft-engine --test start_completeness -- --include-ignored --nocapture

ACCEPTANCE_CRITERIA:
- Switch off: bit-identical to main on the existing suites.
- Switch on: the P4 miss is fixed (|dF| <= 1e-10 Ha against the 16-band reference). The fcc 10-band augmented finite-difference counterexample of spec 10.1 is fixed too, or the reason it is not is shown.
- Default decision, on the multi-system set (generality rule): cubic, skewed, elongated and slab cells; Gamma and k meshes; small and large band counts; NC, USPP and PAW; small and large gaps.
  - For each system, switch on and off reach the same energy within the standard class (5e-9 Ha), except where switch off is shown to miss a state.
  - Map counts are reported per system.
  - The amplitude is chosen by a measured scan (1e-3, 1e-2, 5e-2, 1e-1): the smallest value that fixes every known miss without raising the median map count beyond run-to-run noise.
  - The default flips to on only by a user decision on these numbers.

NON_GOALS:
- No change to the Davidson solver, to the coverage check, or to the Gamma real start.
- No per-representation analysis.
- No performance claims.

DEPENDENCIES: #226 merged (667bb358).

GIT: branch claude-main/start-completeness-227; Claude commits; the owner merges.

RETURN_FORMAT: docs/schemas/report.schema.json
