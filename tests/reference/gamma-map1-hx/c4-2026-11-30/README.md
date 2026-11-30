# C4: rejected Gamma redo reuse experiment

This is an internal regression comparison, not a QE reference or a speed
acceptance result. Production Rust was restored after the exact-identity gate
failed. See `docs/performance/attempts-ledger.md`, C4-GAMMA-MAP1-HX.

- `provenance.json`: base commit, experimental patch and binary hashes, UPF
  hash, complete input texts with the PP path scrubbed, environment, commands
  and real CLI exit codes. No UPF file is included.
- `redo-only.patch`: the entire experimental code change, **not applied** to
  the committed source. It retains the coarse solve's Ritz products for the
  real Gamma map-1 redo. Atomic startup and complex Gamma are unchanged.
- `comparison.json`: energy bits, density SHA-256, iteration counts and H-column
  counts of both arms. Counts exclude startup and include verification where
  the reference driver exposes those counters.
- `compare.py`: an exact gate over completed outputs; exit 1 is the expected
  result of this rejected experiment, not a passing test.

To reproduce, build the base commit and the same commit with `redo-only.patch`
in separate checkouts, using `cargo build -p dft-cli --bin dft-cli --offline`.
The recorded builds use the dev profile. A release reproduction uses
`cargo build --release -p dft-cli --bin dft-cli --offline` on both arms and must
be recorded as a separate measurement.

For each case in `provenance.json`, write its `toml_pp_path_scrubbed` text to
`<root>/<case>/input.toml`, replacing `<pseudo>/Si.pz-vbc.UPF` with the path to
the UPF matching the recorded SHA-256. Set that case's recorded environment and
run each binary with:

```text
<baseline-or-redo-binary> run <root>/<case>/input.toml --output-dir <root>/<case>/<baseline-or-redo> --no-progress
```

Use fresh output directories. After all ten runs exit 0:

```text
python3 tests/reference/gamma-map1-hx/c4-2026-11-30/compare.py <root> --output <new-comparison.json>
```

The stored observation is `exit 1`: Si32 and Si64 fail energy/density bit
identity; all three controls pass. The original raw outputs remain under
`rust-dft-codex/target/c4-identity/`. A passing ordinary numerical test suite
does not turn this failed exact gate into acceptance evidence.
