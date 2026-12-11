# dft-negf

**Purpose:** native two-terminal coherent transport (NEGF, Caroli transmission) for fixed tight-binding Hamiltonians with semi-infinite leads (issue #222, Phase 1). `greens` is physics-agnostic Green-function numerics intended for reuse (for example by KKR work, #221); `two_terminal` is the device solver.

**Invariants to preserve and test:** conventions and tolerances in ../../docs/research/negf-phase1-design.md (frozen); retarded sign (Gamma >= 0, Im Tr g <= 0); T = T_RL; 0 <= T <= open channels; every failed solve or non-converged decimation is a typed error, never a value; no runtime dependency on Kwant.

**Before editing:** read ../../AGENTS.md, ../../ownership.toml and the design note.
**Verify:** `scripts/check.sh dft-negf`; Kwant comparison: `scripts/negf/kwant_oracle.py` (external environment), then `cargo test -p dft-negf --test kwant_oracle`.
