# AGENTS.md: dft-lammps

- Runtime `liblammps` shared-library adapter and 4-tier `library_path` configuration resolver (ADR 0068).
- `unsafe` is permitted ONLY inside `src/ffi.rs`, with every `unsafe` block documenting its preconditions (`undocumented_unsafe_blocks = "deny"`).
- Never link `liblammps` at compile time, never copy LAMMPS headers or source code, and never auto-download or auto-compile during `baandi ces`.
- Explicit `library_path` entries (`[md.lammps]`, `--config`, `~/.baandi.conf`) MUST fail closed with exact config source and failure reason — never silently falling through to a lower tier.
