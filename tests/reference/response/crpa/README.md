# cRPA validation evidence (R4B-CRPA, R4C-ORACLE)

Conventions: ADR [0062](../../../../docs/decisions/0062-crpa-conventions.md);
design [`crpa-r4-design.md`](../../../../docs/roadmap/crpa-r4-design.md).

No external-code (RESPACK) number is stored here yet. A number enters this
directory as an oracle value only from a real run with command, code version,
input and UPF SHA-256 (R4C level 2, `dev08-<date>/summary.json`).

## Level 1 (internal and analytic oracles; Mac, 2026-11-29)

These are BAANDI-internal gates against closed forms and independent Python
scripts, not external reference evidence. Reproduce:

```sh
cargo test -p dft-response --test coulomb -- --nocapture
cargo test -p dft-response --test crpa -- --nocapture
cargo test -p dft-response --test crpa_oracles -- --nocapture
cargo test --release -p dft-response --test crpa_oracles -- --ignored --nocapture
cargo test -p dft-engine --test response_crpa -- --nocapture
cargo test -p dft-cli --test crpa_r4b -- --nocapture
python3 -I scripts/tests/test_crpa_oracle_scripts.py
```

A. Gaussian lattice, on-site bare V = sqrt(2/pi)/s (s = shortest lattice
vector / 12), error of the `madelung` head (meV):

| cell | 2^3 | 4^3 | 6^3 | 8^3 | 10^3 |
| --- | --- | --- | --- | --- | --- |
| cubic a = 6 Bohr | +24.74 | +3.09 | +0.92 | +0.39 | +0.20 |
| fcc (h = 4 Bohr) | +37.10 | +4.64 | +1.37 | +0.58 | +0.30 |
| skewed | +21.27 | +2.66 | +0.79 | +0.33 | +0.17 |

O(1/N_q) (8^3 -> 10^3 ratio 1.95 = (10/8)^3). The design's `mini-bz` head
gives -223, -281, -217 meV at 8^3 and -179, -225, -173 meV at 10^3
(N_q^(-1/3)); `sphere` -201, -274, -193 meV at 8^3 (ADR 0062 item 9).

B. Gaussian d shell (`r^2 exp(-r^2/(2 s^2)) Y_2m`, s = 0.6 Bohr, cubic a = 8
Bohr) against `scripts/oracles/gto_slater.py` (F0 0.8366, J and JJ exact to
1e-5 meV): max |difference| of U, U', J, UU, JJ = 35.1 (2^3), 10.4 (3^3),
4.39 (4^3), 1.30 (6^3), 0.55 (8^3, release gate 1 meV: pass, 471 s) meV.
J: 0.016 meV at 2^3.

E. Single-pole screened model vs `scripts/oracles/single_pole_screening.py`
(Sherman-Morrison and dense solve): U^q relative difference 1.7e-16 to
5.4e-16 at three q.

F. q-mesh WS cell: tetrahedral cubature vs direction form at 1600 x 3200
directions: 1.7e-7 (cubic), 1.1e-7 (fcc), 1.3e-9 (bcc), 3.1e-8
(hexagonal), 4.1e-9 (skewed); E = 1 and an anisotropic E.

D. Limits: U == V bit for bit without screening (finite q and q = 0);
empty target vs the eps~^-1 EVD path 1.3e-15; q = 0 macroscopic tensor vs
`dielectric::optical` 8.9e-16; weighted == band on an isolated target
1.5e-19 to 4.2e-20; Loewner margins >= -1e-17; occupation pairing 3.4e-14;
covariance 5.5e-16; np = 1 bit-identical, np = 2, 3 within 1e-12.

## Mac smoke (not evidence): Si sp3, 2 atoms, ecut 12 Ry, 3x3x3 mesh

`baandi crpa` with `[subspace] orbitals = ["sp3"], band_range = [1, 12],
bands = 24` and `[crpa] ecut_chi_ha = 3.0, frequencies = "grid"`: bare
UU 8.030 eV, screened static UU 3.791 eV (U 6.264, J 0.310 eV), Hermiticity
and pair-swap defects 7e-16, about 16 s on the Mac. A synthetic fixture for
the code path only (low cutoff, small mesh); not a converged Si value.

## Level 2 plan (dev08): SrVO3 t2g

See the R4B-CRPA report of 2026-11-29: BAANDI-only mesh series first
(4^3, 6^3; static and grid), then RESPACK chain W.
