Written by: claude-main

# USPP/PAW crystal-symmetry SCF: local synthetic evidence (2026-12-11)

Evidence for spec `docs/roadmap/uspp-paw-symmetry-spec.md` sections 9 and 10
(PR #226). Synthetic datasets only; no UPF file is part of this record.

- `h200-logs/runN.log`: raw output of the N-th bounded H200 launch (4 pinned
  cores 88-91, 12 min limit, shared admission lock, Rust 1.99.1 offline,
  debug build). The original failing 10-band gate (USPP 1.15e-2 Ha, PAW
  2.06e-2 Ha) is in `run1.log` to `run6.log`; the 10-band eigenvalue
  comparison is in `run11.log`.
- `isolation-run1-seeded-arm-ineffective.log`: first run of
  `ten_band_counterexample_isolation`. Its "seeded start" arm changed
  nothing, because this path does not read `free_electron_initial_guess`.
- `isolation-run2-kinetic-start.log`: the same test with the start varied
  through the dataset (atomic s,p orbitals against PP_PSWFC emptied).
- `tools/mk_sym_decks.py`, `decks/`: matched QE 7.6 decks for the real-file
  oracle (section 10.4). Prepared, not run.
