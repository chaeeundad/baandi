# USPP/PAW forces and stress with crystal symmetry: EC2 evidence (2026-12-13)

Written by: claude-main (lane B). Spec: `docs/roadmap/uspp-paw-symmetry-spec.md`
section 11. Ticket: `tickets/USPP-PAW-SYM-DERIVS.md`.

## Provenance

- Host: EC2 validation box (`ec2-user`), cores 8-11 only (`taskset`), one
  process per core, `RAYON_NUM_THREADS=1`, `ulimit -v 16000000` per job.
- Source: `main` `b6df0274` plus the change of this commit, shipped as a git
  diff and applied with `git apply` in
  `~/baandi-validation/work/claude-main-symderiv-b6df0274/src`, then
  `cargo fmt --all`. Tree diff hashes are sha256 of `git diff b6df0274`
  after `git add -N .` (the committed tree is the last one):
  - `d70a2933…` (`d70a293350b6b8c19d5a10c121255aa794650d1a1855e6810d149d836e6447ed`):
    `out3` (fmt, full clippy, CLI end to end, MPI build and runs) and the
    regression suites in `out2/check.log`.
  - `5b4d2617…`: `out4`, `out5` (reporting of refused control SCFs added).
  - `a6029c56…`: `out6`, `out7` (`BAANDI_SYM_DERIV_MAX_ITER` override added).
  - `3d3dfe22…` (`3d3dfe221d343761dd09608c7e96de24b3d6c524cf09803b6cb98c89838554c9`):
    `out8`, the committed tree (fixture defaults C3 MgO 1e-20 Ry, at most
    1000 iterations); fmt and full clippy rerun here.
  Between these trees only `crates/dft-engine/tests/uspp_paw_symmetry_derivatives_real.rs`
  changed (reporting and harness defaults); engine and CLI sources are the
  same in all of them. `out2` used earlier harness versions (see its
  `provenance.txt`); its numbers are diagnostic only.
- Toolchain: Rust 1.99.1 (repo pin), release profile.
- Binaries (sha256): see `out4/provenance.txt`, `out3/provenance.txt`,
  `out3/mpi-a/` header in `logs/mpi-a.log`.
- Real UPF files (read-only, never committed), directory
  `~/baandi-validation/work/claude-main-realupf-bb294cf8/pseudo`, all `OK`
  against `upf-expected.sha256`:

| file | sha256 |
|---|---|
| si_pbe_v1.uspp.F.UPF | 2c4b1bce6f4e3fa41dd4381f20760fe142399a42784b697712339d0b6b31c316 |
| mg_pbe_v1.4.uspp.F.UPF | 84a2ce998da82ed0d4e82253bbad1ee281cae4c3001fceba688e54f450c096bf |
| o_pbe_v1.2.uspp.F.UPF | 0640f61fa934269f2500e1cb91f01e48c1d0c3c4ce924f62c2ab35567cfdea41 |
| Si.pbe-n-kjpaw_psl.1.0.0.UPF | 8f630aadb55097e3b456a4a7c49b0aabafb5c4b8ef586ff15fe247f98361d39e |
| Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF | c6420b82107b1fe96a798a0232093dacb0e0917dbb49bccbff5f845525b2810a |
| O.pbe-n-kjpaw_psl.1.0.0.UPF | 6d4f573d1f5d8fab1d334ed76fefbac21fdbb2c406af7f85ab8c6aab0e84ccc0 |

## Commands

Environment (every command): `RUSTUP_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR`
under the work dir, `CARGO_BUILD_JOBS=4`,
`BAANDI_SYM_REAL_UPF_DIR=<pseudo dir>`, `RAYON_NUM_THREADS=1`.

```text
cargo fmt --all -- --check
cargo clippy -q --release -p dft-engine -p dft-cli --all-targets -- -D warnings
cargo test --release -p dft-engine --test uspp_paw_derivatives --test uspp_paw_symmetry_real \
  --test paw_scf --test uspp_scf --test refscf_forces
cargo test --release -p dft-engine --lib -- forces stress uspp symmetry
cargo test --release -p dft-cli --test uspp_cli --test paw_cli --test uspp_paw_derivatives_cli \
  --test forces --test grid_symmetry
<uspp_paw_symmetry_real binary> --ignored --nocapture --test-threads=1   # both real-file tests
# engine gates (out4)
BAANDI_SYM_DERIV_CASES=uspp-si-distorted,paw-si-distorted,uspp-si-strained,paw-si-strained,uspp-mgo-distorted,paw-mgo-distorted \
  BAANDI_SYM_DERIV_OUT=out4/cases.jsonl <uspp_paw_symmetry_derivatives_real binary> \
  --ignored --nocapture --test-threads=1 symmetry_derivatives_match_full_mesh
BAANDI_SYM_DERIV_CASES=uspp-mgo-c3 BAANDI_SYM_DERIV_CONTROLS=1 ...   # likewise paw-mgo-c3
BAANDI_SYM_DERIV_KINDS=uspp,paw BAANDI_SYM_DERIV_FD_OUT=out4/fd.jsonl <same binary> \
  --ignored --nocapture --test-threads=1 symmetry_on_energy_finite_differences
# CLI end to end (out3)
BAANDI_SYM_CLI_KINDS=uspp,paw cargo test --release -p dft-cli --test uspp_paw_symmetry_cli_real -- \
  --ignored --nocapture --test-threads=1
# threshold scan (out2): BAANDI_SYM_DERIV_THRESHOLD_RY=1e-15|1e-17|1e-19, cases *-mgo-distorted
# MPI (out3/mpi-a): MPICC=/usr/lib64/openmpi/bin/mpicc cargo build --release -p dft-cli --features mpi
#   (CARGO_TARGET_DIR=target-mpi), then for np in 1 2 and BAANDI_REFSCF_K_POOLS in off on auto:
mpirun --bind-to none -np <np> -x RAYON_NUM_THREADS=1 -x BAANDI_REFSCF_K_POOLS=<p> dft-cli run input.toml
```

The exact scripts are in `scripts/` (`apply.sh` applies the diff and runs
`cargo fmt`); every output directory has `provenance.txt` (tree hash,
binary sha256, start time). `out/` holds the first run (`run1`), which
used a non-symmorphic Si fixture (aborted, see spec 11.4).

## Results

Gate numbers and tables: spec section 11.3 (taken from these files).

| what | where | outcome |
|---|---|---|
| engine gates, 6 cases | `out8/cases.jsonl` | all pass |
| USPP C3 MgO + controls | `out8/uspp-mgo-c3.jsonl` | pass; both controls detected (force 30.8x gate, stress refused) |
| PAW C3 MgO at 1e-20 Ry, 1000 it. | `out7/thr1e-20-it1000.jsonl` | pass (becsum 5.7e-11); run with env overrides equal to the committed defaults |
| PAW C3 controls (1e-13 Ry) | `out5/paw-mgo-c3-controls-thr1e-13.jsonl` | TransposeD 26.5x force gate; IdentityAtomMap SCF refused; production arm there misses becsum only (threshold) |
| distorted MgO after PR #257: failed 1e-19 receipt, paired A/B, committed 1e-20 on main `1c6120fc` + CI-equivalent full | `out9/README.md` | cause PR #257 (SCF stopping point); all gates pass at 1e-20, check.sh full rc 0 |
| becsum threshold scans | `out2/mgo-thr*.jsonl`, `out5/`, `out6/`, `out7/` | see spec 11.3 |
| FD of the symmetry-on energy | `out8/fd.jsonl` | force 9.1e-9 / 6.3e-9, stress 1.8e-10 (gates 1e-6, 1e-7) |
| CLI end to end | `out3/cli.log` | pass USPP and PAW |
| MPI parity | `out3/mpi-a/parity.jsonl`, inputs `out3/mpi-a/*/input.toml` | < 1e-12 relative; repeat run `logs/mpi.log` bit-identical |
| regression suites, fmt, clippy | `out2/check.log`, `out3/build.log`, `out8/build.log` | pass, rc 0 |

`out4/paw-mgo-c3.log` and `out3/paw-mgo-c3.log` record the PAW C3 full-mesh
arm not converging at 1e-19 Ry within 200 iterations (kept as evidence for
the iteration default).
