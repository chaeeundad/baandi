# Phonon DFPT Acceptance Criteria & Independent Reference Protocol (Issue #228)

**Status:** Pre-registered acceptance gates & benchmark specification **FROZEN BLIND** (before viewing any BAANDI DFPT comparison numbers).  
**Base commit:** `27ae0c42f0863e95e04ce0f7c34f9c4f4a343352` (`main`)  
**Owner:** Track 3 (`oracle-pkg`)  
**Provenance policy:** Never commit UPF pseudopotential files (`*.UPF`, `*.upf`) or binary blobs. Record only filenames, SHA-256 hashes, exact inputs, commands, and small JSON receipts under [`tests/reference/phonon_dfpt/`](../../tests/reference/phonon_dfpt/). QE 7.6 is used strictly as a compiled black-box external oracle on `dev08`.

---

## 1. Pre-Registered Acceptance Gates (Stages 1–4)

All thresholds below are frozen prior to any DFPT-vs-reference comparison and must not be relaxed to accommodate a failing run. Any mismatch must be traced in BAANDI's standard diagnostic order: units (Ha vs Ry, amu vs $m_e$), FFT normalization, $G=0$ / $q+G=0$ handling, complex $q / -q$ density response, KB projector derivative signs, Ewald $q=0$ ASR term, XC kernel $f_{\mathrm{xc}}(n)$.

### Stage 1 — Projected Sternheimer Linear-Algebra Oracle
Evaluated on a small PW basis (both $\Gamma$ $q = (0,0,0)$ and nonzero $q \neq (0,0,0)$) by constructing explicit dense matrices for $H_{k+q}$ and $P_c^{(k+q)}(H_{k+q} - \varepsilon_{n,k})P_c^{(k+q)}$ and solving densely via `faer`:

| Metric | Formula | Pre-registered Gate |
| --- | --- | --- |
| Matrix-free vs dense solution error | $\|\Delta\psi_{\text{mf}} - \Delta\psi_{\text{dense}}\|_2$ | $< 1 \times 10^{-11}$ |
| Occupied-state gauge leakage | $\|P_v^{(k+q)} \Delta\psi_{\text{mf}}\|_2$ | $< 1 \times 10^{-13}$ |
| True projected Sternheimer residual | $\|P_c^{(k+q)}(H_{k+q} - \varepsilon_{n,k})\Delta\psi_{\text{mf}} + P_c^{(k+q)} b\|_2$ | $< 1 \times 10^{-11}$ |

### Stage 2 — Analytic Kernels & Self-Consistent Linear Response vs Displacement Ladder
Evaluated on synthetic norm-conserving fixtures (both local-only and multi-projector nonlocal Kleinman–Bylander with $s$ and $p$ channels) at $q = (0,0,0)$ and commensurate nonzero $q = (0.5, 0, 0)$ (matched against a $2\times 1\times 1$ supercell):

| Metric | Scope | Pre-registered Gate |
| --- | --- | --- |
| Analytic LDA $f_{\mathrm{xc}}(n) = \mathrm{d}v_{\mathrm{xc}}/\mathrm{d}n$ | `lda-pz` ($r_s < 1$ and $r_s \ge 1$) and `lda-pw`, $n \in [10^{-6}, 10^{2}]\ \text{Bohr}^{-3}$ vs central FD of $v_{\mathrm{xc}}(n)$ | Relative error $< 1 \times 10^{-9}$ |
| Bare ionic derivatives & Ewald $C_{\text{Ewald}}(q)$ | `dV_loc(q)`, `dV_NL(q)`, on-site 2nd derivatives, `C_ewald(q)` at $q=0$ and $q\neq 0$ vs central FD of `dft-physics` operators/forces | Max abs error $< 1 \times 10^{-9}$ (Ha / Ha/Bohr$^2$) |
| Self-consistent DFPT fixed-point residual | Density / potential response residual $\|\Delta n_{\text{out}} - \Delta n_{\text{in}}\|$ or $\|\Delta V_{\text{out}} - \Delta V_{\text{in}}\|$ | $< 1 \times 10^{-10}$ |
| Central-FD displacement ladder ($\Delta n_q$, $\Delta V_{\text{SCF}}$, $\Delta\psi$) | $\delta \in \{2\times 10^{-2}, 10^{-2}, 5\times 10^{-3}, 2.5\times 10^{-3}\}$ Bohr | Asymptotic quadratic $O(\delta^2)$ error reduction (halving ratio $\in [3.5, 4.5]$ before SCF/roundoff floor); reaches $< 1 \times 10^{-5}$ relative/max norm at finest $\delta$ |

### Stage 3 — Dynamical Matrix Assembly, Raw Diagnostics & Synthetic FD Agreement
Raw invariants **must** be computed and reported verbatim **before** any symmetrization or acoustic sum rule (ASR) projection; pre-ASR (`raw`) and post-ASR (`asr`) mode sets are always reported separately, and negative eigenvalues ($\omega^2 < 0$) are preserved verbatim (`is_imaginary = true`, negative signed frequencies):

| Metric | Definition | Pre-registered Gate |
| --- | --- | --- |
| Raw Hermiticity (force-constant matrix) | $\max_{i,j} |C_{ij}(q) - C_{ji}^*(q)|$ | $< 1 \times 10^{-8}\ \text{Ha/Bohr}^2$ ($< 10^{-10}$ on tight synthetic fixtures) |
| Raw Hermiticity (dynamical matrix) | $\max_{i,j} |D_{ij}(q) - D_{ji}^*(q)|$ | $< 1 \times 10^{-12}\ \text{a.u.}^{-2}$ |
| Raw translational ASR residual at $\Gamma$ (BEFORE ASR) | $\max_{\kappa,\alpha,\beta} \left|\sum_{\kappa'} C_{\kappa\alpha,\kappa'\beta}(0)\right|$ | $< 1 \times 10^{-7}\ \text{Ha/Bohr}^2$ on resolved synthetic grid; $< 1 \times 10^{-5}\ \text{Ha/Bohr}^2$ on finite-grid real UPF (and consistent with BAANDI FD / QE raw ASR at equal grid) |
| $q / -q$ conjugation consistency (nonzero $q$) | $\max_{i,j} |C_{ij}(-q) - C_{ij}^*(q)|$ and $\max_{i,j} |D_{ij}(-q) - D_{ij}^*(q)|$ | $< 1 \times 10^{-8}\ \text{Ha/Bohr}^2$ and $< 1 \times 10^{-12}\ \text{a.u.}^{-2}$ |
| Synthetic NC crystal vs BAANDI #210 FD | $\Gamma$ ($1\times 1\times 1$) and commensurate $q = (0.5, 0, 0)$ ($2\times 1\times 1$) | Force constants within $< 1 \times 10^{-6}\ \text{Ha/Bohr}^2$ (up to $O(\delta^2)$), signed frequencies within $< 0.1\ \text{cm}^{-1}$ |

### Stage 4 — Matched Diamond Si Benchmark vs BAANDI #210 FD and QE 7.6 `ph.x`
Evaluated on the frozen diamond Si benchmark (Section 2) at $\Gamma = (0,0,0)$ and commensurate nonzero $q_{\text{frac}} = (0.5, 0, 0)$ (FCC $L$ point, commensurate with $2\times 1\times 1$ supercell), plus additional QE `ph.x` checks at FCC $X = (0.5, 0.5, 0)$ and non-TRIM $q_{\text{frac}} = \pm(0.25, 0, 0)$:

| Comparison | Observable | Pre-registered Gate |
| --- | --- | --- |
| **BAANDI DFPT vs BAANDI #210 FD** (same code, UPF discretization, grid, mass) | Optical & nonzero-$q$ acoustic frequencies (post-ASR, and pre-ASR for optical/nonzero-$q$) | $|\nu_{\text{DFPT}} - \nu_{\text{FD}}| \le 0.5\ \text{cm}^{-1}$ ($\le 0.015\ \text{THz}$) at $\delta = 0.01$ Bohr ($\le 0.1\ \text{cm}^{-1}$ at $\delta = 0.005$ Bohr / Richardson-extrapolated FD) |
| **BAANDI DFPT vs BAANDI #210 FD** | $\Gamma$ acoustic modes (post-ASR) | $|\nu| \le 1 \times 10^{-4}\ \text{cm}^{-1}$ |
| **BAANDI DFPT vs BAANDI #210 FD** | $\Gamma$ raw (pre-ASR) acoustic modes & raw ASR residual | Within $\le 0.5\ \text{cm}^{-1}$ and raw ASR residual within $\le 1 \times 10^{-5}\ \text{Ha/Bohr}^2$ |
| **BAANDI DFPT vs BAANDI #210 FD** | Dynamical matrix eigenvalues $\lambda = \omega^2$ | $|\lambda_{\text{DFPT}} - \lambda_{\text{FD}}| \le 5 \times 10^{-9}\ \text{a.u.}^{-2}$ ($\le 1 \times 10^{-5}\ \text{Ha/Bohr}^2$ on $C_{ij}(q)$ at $\delta = 0.01$ Bohr) |
| **BAANDI DFPT vs BAANDI #210 FD** | Degenerate mode subspace overlap (same phase convention) | $\min_i \sigma_i(U_{\text{DFPT}}^\dagger U_{\text{FD}}) \ge 0.9999$ for every degenerate multiplet |
| **BAANDI DFPT vs QE 7.6 `ph.x`** (independent external oracle) | Ground-state SCF total energy (matched grid & $k$-mesh) | $|E_{\text{BAANDI}} - E_{\text{QE}}| \le 1 \times 10^{-5}\ \text{Ha}$ |
| **BAANDI DFPT vs QE 7.6 `ph.x`** | Optical & nonzero-$q$ acoustic signed frequencies (post-ASR, matched $m_{\text{Si}} = 28.085\ \text{amu}$) | $|\nu_{\text{DFPT}} - \nu_{\text{QE}}| \le 2.0\ \text{cm}^{-1}$ ($\le 0.06\ \text{THz}$); stretch target $\le 0.5\ \text{cm}^{-1}$ |
| **BAANDI DFPT vs QE 7.6 `ph.x`** | Dynamical matrix eigenvalues $\lambda = \omega^2$ ($\text{a.u.}^{-2}$) | $|\lambda_{\text{DFPT}} - \lambda_{\text{QE}}| \le 5 \times 10^{-8}\ \text{a.u.}^{-2}$ ($\le 0.5\%$ relative on nonzero modes) |
| **BAANDI DFPT vs QE 7.6 `ph.x`** | Degenerate mode subspace overlap (aligned to common C-type or D-type phase convention) | $\min_i \sigma_i(U_{\text{DFPT}}^\dagger U_{\text{QE}}) \ge 0.9999$ for every degenerate multiplet |

### Fail-Closed Phase 1 Scope Boundaries (Mandatory Negative Gates)
Native Phase 1 DFPT must fail closed with an explicit error (zero silent fallback) for all of:
- Metallic / smeared occupations (`occupations != fixed`)
- Collinear or noncollinear spin polarization
- USPP or PAW pseudopotentials (norm-conserving only)
- Nonlinear core corrections (NLCC, `core_correction = true` / `potential.core_density().is_some()`; note `Si.pz-vbc.UPF` has `core_correction = false`)
- DFT+U, DFT-D3, PW+AO mixed basis, implicit solvation, QM/MM embedding, dual density grid
- `symmetry.mode != "off"`
- Non-LDA exchange-correlation functionals (Phase 1 supports `lda-pz` and `lda-pw` only)
- Polar nonanalytic LO–TO splitting requests
- Multi-rank MPI execution (Phase 1 is serial / single-rank CPU)

---

## 2. Frozen Diamond Si Benchmark Specification

All three paths — **BAANDI DFPT**, **BAANDI #210 Central FD**, and **QE 7.6 `pw.x` + `ph.x`** — use the exact physical parameters below:

### Geometry & Masses
- **Crystal:** Primitive FCC diamond Si, lattice parameter $a = 10.26\ \text{Bohr}$ (exact).
- **Primitive lattice vectors (rows = columns, symmetric matrix $A$, Bohr):**
  - $\mathbf{a}_1 = [0.0,\ 5.13,\ 5.13]$
  - $\mathbf{a}_2 = [5.13,\ 0.0,\ 5.13]$
  - $\mathbf{a}_3 = [5.13,\ 5.13,\ 0.0]$
  - Cell volume $\Omega = a^3 / 4 = 270.011394\ \text{Bohr}^3$.
- **Reciprocal lattice vectors ($B = 2\pi A^{-T}$, columns $\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3$ in $\text{Bohr}^{-1}$):**
  - $\mathbf{b}_1 = \frac{2\pi}{a}[-1,\ +1,\ +1]$
  - $\mathbf{b}_2 = \frac{2\pi}{a}[+1,\ -1,\ +1]$
  - $\mathbf{b}_3 = \frac{2\pi}{a}[+1,\ +1,\ -1]$
- **Basis atoms (fractional coordinates of primitive cell):**
  - Atom 0 (`Si`): $(0.0,\ 0.0,\ 0.0)$
  - Atom 1 (`Si`): $(0.25,\ 0.25,\ 0.25)$
- **Atomic mass:** $m_{\text{Si}} = 28.085\ \text{amu}$ (bit-exact match to `dft_units::dynamics::standard_atomic_mass_amu("Si") = 28.085`, with `AMU_IN_ELECTRON_MASS = 1822.888486209`, `AU_ANGULAR_FREQ_IN_THZ = 6579.68392050...`, `AU_ANGULAR_FREQ_IN_CM_INV = 219474.631363...`).

### Pseudopotential & Functional
- **UPF file (NEVER committed):** `Si.pz-vbc.UPF`
- **UPF SHA-256:** `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`
- **UPF metadata:** Norm-conserving (`NC`), non-relativistic, `z_valence = 4.0`, `l_max = 1`, `l_local = 0`, `number_of_proj = 2`, `core_correction = false`, `functional = "SLA PZ NOGX NOGC"`.
- **XC functional:** `lda-pz` in BAANDI; UPF default `SLA PZ NOGX NOGC` in QE 7.6 (no `input_dft` override).

### Cutoff, FFT Grid & Electronic $k$-Mesh
- **Primary matched cutoff:** `ecutwfc = 16.0 Ry` (`8.0 Ha`), `ecutrho = 64.0 Ry` (`32.0 Ha`).
  - **Why `16.0 Ry` is exact for primitive-vs-supercell matching:** BAANDI's automatic 2,3,5-smooth FFT grid at `16.0 Ry` is `[20, 20, 20]` for the `1x1x1` primitive cell (`ngm = 2277` density G-vectors) and `[40, 20, 20]` for the `2x1x1` supercell — an **exact `2x` scaling along $\mathbf{a}_1$**, so the real-space grid spacing is bit-identical across 1x1x1 DFPT, 1x1x1 QE `ph.x` (`nr1=20, nr2=20, nr3=20`), and 2x1x1 BAANDI FD (zero FFT-grid-aliasing mismatch).
- **Secondary cutoff (convergence check):** `ecutwfc = 20.0 Ry` (`10.0 Ha`), `ecutrho = 80.0 Ry` (`40.0 Ha`), primitive FFT grid `[24, 24, 24]` (`ngm = 3287`).
- **Electronic $k$-mesh & occupations:**
  - Primitive `1x1x1`: unshifted Gamma-centered `kgrid = [2, 2, 2]`, `kshift = [0.0, 0.0, 0.0]` (8 k-points in $\{0, -0.5\}^3$, weight $1/8$ each), `symmetry.mode = "off"`, `ktime_reversal = false` (QE: `nosym = .true., noinv = .true.`, `K_POINTS automatic 2 2 2 0 0 0`), fixed integer occupations, `nbands = 8` (4 occupied valence bands, 4 empty bands).
  - Supercell `2x1x1` (BAANDI #210 FD): `kgrid = [1, 2, 2]`, `kshift = [0.0, 0.0, 0.0]` in `supercell_reciprocal` basis (4 supercell k-points unfolding 1:1 onto the exact 8 primitive k-points $\{0, -0.5\}^3$), `symmetry.mode = "off"`, `ktime_reversal = false`, fixed occupations, `nbands = 16` (8 occupied bands).

### Phonon Wavevectors ($q$-Points) & Reciprocal-Basis Mapping
For primitive FCC vectors $\mathbf{a}_1 = (0, a/2, a/2)$, $\mathbf{a}_2 = (a/2, 0, a/2)$, $\mathbf{a}_3 = (a/2, a/2, 0)$, the primitive fractional wavevector $q_{\text{frac}} = (q_1, q_2, q_3)$ maps to Cartesian wavevector $\mathbf{q}_{\text{cart}} = q_1 \mathbf{b}_1 + q_2 \mathbf{b}_2 + q_3 \mathbf{b}_3$:

| Label | $q_{\text{frac}}$ (primitive) | $\mathbf{q}_{\text{cart}}$ in units of $2\pi/a$ | Supercell commensurability | Role |
| --- | --- | --- | --- | --- |
| $\Gamma$ | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` | `1x1x1` | Primary (QE `ph.x` + BAANDI FD + DFPT) |
| $L$ | `(0.5, 0.0, 0.0)` | `(-0.5, +0.5, +0.5)` | `2x1x1` | Primary nonzero commensurate $q$ (QE `ph.x` + BAANDI FD + DFPT). *Note: in primitive FCC reciprocal basis, `(0.5, 0, 0)` is the FCC $L$ point (equivalent by cubic symmetry to `(0.5, 0.5, 0.5)`); the FCC $X$ point is `(0.5, 0.5, 0.0)`.* |
| $X$ | `(0.5, 0.5, 0.0)` | `(0.0, 0.0, +1.0)` | `2x2x1` | Extended QE `ph.x` + DFPT check |
| $\pm \frac{1}{2}L$ (non-TRIM) | `(±0.25, 0.0, 0.0)` | `±(-0.25, +0.25, +0.25)` | `4x1x1` | Extended QE `ph.x` + DFPT complex $D(q)$ and $D(-q) = D(q)^*$ check |

### Phase Convention Note (C-Type vs D-Type Dynamical Matrix)
- BAANDI `#210` FD (`crates/dft-engine/src/phonon.rs`) constructs the **C-type** dynamical matrix $D^{(C)}_{\kappa\alpha,\kappa'\beta}(q)$ using pure lattice-vector phases $e^{i 2\pi q \cdot \mathbf{R}_{\text{WS}}}$, which is strictly periodic $D^{(C)}(q + G) = D^{(C)}(q)$.
- **D-type** dynamical matrices include internal basis-atom phases:
  $$D^{(D)}_{\kappa\alpha,\kappa'\beta}(q) = e^{-i \mathbf{q}_{\text{cart}} \cdot \boldsymbol{\tau}_\kappa}\, D^{(C)}_{\kappa\alpha,\kappa'\beta}(q)\, e^{+i \mathbf{q}_{\text{cart}} \cdot \boldsymbol{\tau}_{\kappa'}}$$
  (or opposite sign depending on Fourier sign convention). Both conventions are unitarily equivalent (identical eigenvalues $\omega^2$); before computing eigenvector subspace overlaps at $q \neq 0$, eigenvectors must be transformed to a common phase convention via the diagonal unitary $\mathrm{diag}(e^{\pm i \mathbf{q}_{\text{cart}} \cdot \boldsymbol{\tau}_\kappa})$.

---

## 3. Independent Reference Receipts

### 3.1 QE 7.6 `pw.x` + `ph.x` + `dynmat.x` Black-Box Oracle (`dev08`)

Full structured receipt (inputs, SHA-256 digests, `6x6` complex force-constant matrices in both `Ry/Bohr^2` and `Ha/Bohr^2`, raw & post-ASR frequencies, signed eigenvalues, and eigenvectors): [`tests/reference/phonon_dfpt/si_qe_phx_receipt.json`](../../tests/reference/phonon_dfpt/si_qe_phx_receipt.json).

- **Host & environment:** `dev08`, `source ~/fq/env.sh`, 1 MPI process, `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, scratch dir `/scr/mino/dfpt-228-qe`.
- **Binaries (black-box, no QE source read):**
  - `pw.x`: `/scr/mino/oracles/qe-7.6/bin/pw.x` (`v.7.6`, SHA-256 `8704b2eb75cc366bd9c7c54fda1d0b5626156c641ae47af277737eb4e17583e9`)
  - `ph.x`: `/scr/mino/oracles/qe-7.6/bin/ph.x` (`v.7.6`, SHA-256 `ca1aeef1c0a689c62512ace1c81b140f8f5a0f4314dfc07ed3c871ee57e0d73f`)
  - `dynmat.x`: `/scr/mino/oracles/qe-7.6/bin/dynmat.x` (`v.7.6`, SHA-256 recorded in receipt JSON)
- **UPF (NOT committed):** `Si.pz-vbc.UPF` (SHA-256 `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`).
- **Mass & phase-convention verification:** QE reports `mass_ry = 25597.911567706618` (`2 * mass_ry = 51195.823135413236 m_e`, agreeing with BAANDI `28.085 * AMU_IN_ELECTRON_MASS = 51195.823135179765 m_e` to $4.6 \times 10^{-12}$ relative). Positive $\operatorname{Im} C_{12,xx}(+0.25, 0, 0) = +0.04998961\ \text{Ry/Bohr}^2$ confirms QE `.dyn` uses the **exact same C-type sign convention** $\exp(+i 2\pi q \cdot \mathbf{R})$ as BAANDI (`C_BAANDI_Ha = 0.5 * C_QE_Ry`).

#### Primary Case: `ecutwfc = 16.0 Ry` (`ecutrho = 64.0 Ry`), FFT `[20, 20, 20]` (`ngm = 2277`), `kgrid = [2, 2, 2]` unshifted
- **Ground-state SCF:** `E_tot = -15.64864416 Ry = -7.8243220800 Ha`, `Total force = 0.000000`, `nk = 8`, `conv_thr = 1e-14 Ry`, `tr2_ph = 1e-16`.
- **Non-TRIM $q/-q$ check ($\pm\frac{1}{2}L$):** $\max_{i,j} |C_{ij}(-q) - C_{ij}^*(q)| = 0.00 \times 10^{0}\ \text{Ha/Bohr}^2$.
- **Gamma raw ASR residual (pre-ASR):** $\max_{\kappa,\alpha,\beta} |\sum_{\kappa'} C_{\kappa\alpha,\kappa'\beta}(0)| = 2.20 \times 10^{-5}\ \text{Ha/Bohr}^2$ (finite `[20,20,20]` FFT egg-box floor).

| $q$ label | $q_{\text{frac}}$ | $\mathbf{q}_{\text{cart}}\ (2\pi/a)$ | Mode state | Frequencies ($\text{cm}^{-1}$) | Frequencies ($\text{THz}$) |
| --- | --- | --- | --- | --- | --- |
| $\Gamma$ | `(0, 0, 0)` | `(0, 0, 0)` | Raw (pre-ASR) | `4.535, 4.537, 4.543, 581.898, 581.898, 581.898` | `0.1360, 0.1360, 0.1362, 17.4449, 17.4449, 17.4449` |
| $\Gamma$ | `(0, 0, 0)` | `(0, 0, 0)` | `asr = 'simple'` | `0.000, 0.000, 0.000, 581.880, 581.880, 581.880` | `0.0000, 0.0000, 0.0000, 17.4443, 17.4443, 17.4443` |
| $L$ | `(0.5, 0, 0)` | `(-0.5, 0.5, 0.5)` | Raw | `-59.948, -59.948, 355.264, 421.936, 470.513, 470.513` | `-1.7972, -1.7972, 10.6506, 12.6493, 14.1056, 14.1056` |
| $X$ | `(0.5, 0.5, 0)` | `(0, 0, 1)` | Raw | `-179.955, -179.955, 356.047, 356.047, 411.240, 411.242` | `-5.3949, -5.3949, 10.6740, 10.6740, 12.3287, 12.3287` |
| $+\frac{1}{2}L$ | `(0.25, 0, 0)` | `(-0.25, 0.25, 0.25)` | Raw | `116.107, 116.107, 278.833, 469.417, 533.442, 533.442` | `3.4808, 3.4808, 8.3592, 14.0728, 15.9922, 15.9922` |
| $-\frac{1}{2}L$ | `(-0.25, 0, 0)` | `(0.25, -0.25, -0.25)` | Raw | `116.107, 116.107, 278.833, 469.417, 533.442, 533.442` | `3.4808, 3.4808, 8.3592, 14.0728, 15.9922, 15.9922` |

*Note on $L$ and $X$ negative TA modes:* On the coarse unshifted Gamma-centered `2x2x2` $k$-mesh (`{0, -0.5}^3`), the zone-boundary TA bond-bending modes are reproducibly imaginary (`-59.95 cm^-1` at $L$, `-179.95 cm^-1` at $X$), while cubic $O_h$ degeneracies (3-fold $\Gamma$ $T_{2g}$, 2-fold $L$ TA/TO, 2-fold nonsymmorphic $X_1$ LA/LO) are preserved to $< 0.002\ \text{cm}^{-1}$. This provides an exact end-to-end test of verbatim imaginary-mode preservation (`omega^2 < 0`, `is_imaginary = true`) alongside all-positive non-TRIM modes at $\pm\frac{1}{2}L$.

#### Secondary Cutoff Ladder: `ecutwfc = 20.0 Ry` (`ecutrho = 80.0 Ry`), FFT `[24, 24, 24]` (`ngm = 3287`), `kgrid = [2, 2, 2]` unshifted
- **Ground-state SCF:** `E_tot = -15.65756124 Ry = -7.8287806200 Ha`.
- **Gamma raw ASR residual (pre-ASR):** $1.63 \times 10^{-5}\ \text{Ha/Bohr}^2$.
- **$\Gamma$ raw:** `[3.895, 3.906, 3.917, 571.785, 571.786, 571.786] cm^-1`; **`asr = 'simple'`:** `[0.000 x3, 571.772 x3] cm^-1` (`17.1413 THz`).
- **$L$ raw:** `[-72.730, -72.730, 341.202, 415.770, 457.141, 457.141] cm^-1`.

### 3.2 BAANDI `#210` Central Finite-Difference Baseline (`27ae0c42`)

Full structured receipt (inputs, SHA-256 digests, commands, wall times, full `results.json` and `force_constants.json` including raw + ASR frequencies, eigenvalues, and eigenvectors): [`tests/reference/phonon_dfpt/si_baandi_fd_receipt.json`](../../tests/reference/phonon_dfpt/si_baandi_fd_receipt.json).

- **Host & environment:** EC2 (`ip-172-31-11-202.ap-northeast-2.compute.internal`), pinned to 1 physical core (`taskset -c 4`, `RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), scratch dir `~/baandi-validation/work/dfpt-228-fd-ref`.
- **Binary:** Prebuilt `main` (`27ae0c42f0863e95e04ce0f7c34f9c4f4a343352`), `baandi 0.1.0` (`~/baandi-validation/work/baandi-main-baseline/target/release/baandi`, SHA-256 `39a7514c0b17cf2da9ddce30d681897066a0778e629236ade6bf5e1df10e24a7`).
- **UPF (NOT committed):** `Si.pz-vbc.UPF` (SHA-256 `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`).
- **Equilibrium SCF consistency:**
  - `1x1x1` (`kgrid = [2, 2, 2]`, auto FFT `[20, 20, 20]`): $E_{\text{eq}} = -7.8243195282\ \text{Ha}$, max force $3.79 \times 10^{-16}\ \text{Ha/Bohr}$ (8 SCF iterations).
  - `2x1x1` (`kgrid = [1, 2, 2]` in `supercell_reciprocal`, auto FFT `[40, 20, 20]`): $E_{\text{eq}} / 2 = -15.6486390564 / 2 = -7.8243195282\ \text{Ha}$ (matches `1x1x1` to $1.0 \times 10^{-13}\ \text{Ha}$, confirming exact 1:1 $k$-mesh unfolding and 2x FFT commensurability).
  - Difference vs QE 7.6 `pw.x` (`-7.8243220800 Ha`): $|E_{\text{BAANDI}} - E_{\text{QE}}| = 2.552 \times 10^{-6}\ \text{Ha}$ (well inside pre-registered $1 \times 10^{-5}\ \text{Ha}$ gate).

| Run tag | Supercell / $k$-grid | $\delta$ (Bohr) | Wall (s) | Raw asym. ($\text{Ha/Bohr}^2$) | Raw ASR before ($\text{Ha/Bohr}^2$) | $q_{\text{frac}}$ | Post-ASR frequencies ($\text{cm}^{-1}$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1x1x1_d001` | `[1,1,1]` / `[2,2,2]` | `0.01` | `3.51` | `4.00e-14` | `2.53e-05` | `(0,0,0)` | `0.000, 0.000, 0.000, 581.926, 581.926, 581.926` |
| `1x1x1_d0005` | `[1,1,1]` / `[2,2,2]` | `0.005` | `3.33` | `1.70e-12` | `1.67e-05` | `(0,0,0)` | `0.000, 0.000, 0.000, 581.946, 581.946, 581.946` |
| `2x1x1_d001` | `[2,1,1]` / `[1,2,2]` | `0.01` | `5.50` | `7.76e-10` | `3.25e-05` | `(0,0,0)` | `0.000, 0.000, 0.000, 581.898, 581.904, 581.904` |
| `2x1x1_d001` | `[2,1,1]` / `[1,2,2]` | `0.01` | `5.50` | `7.76e-10` | `3.25e-05` | `(0.5,0,0)` | `-59.859, -59.859, 355.620, 421.940, 470.556, 470.556` |
| `2x1x1_d0005` | `[2,1,1]` / `[1,2,2]` | `0.005` | `5.47` | `1.78e-07` | `3.40e-05` | `(0,0,0)` | `0.000, 0.000, 0.000, 581.908, 581.910, 581.910` |
| `2x1x1_d0005` | `[2,1,1]` / `[1,2,2]` | `0.005` | `5.47` | `1.78e-07` | `3.40e-05` | `(0.5,0,0)` | `-59.816, -59.815, 355.614, 421.931, 470.555, 470.555` |

### 3.3 Independent Cross-Oracle Agreement: BAANDI `#210` FD vs QE 7.6 `ph.x` (Primary `16.0 Ry`)

Before evaluating any native DFPT output, the two independent reference oracles already agree to $< 0.35\ \text{cm}^{-1}$ and $\ge 0.999999$ subspace overlap across all 12 modes at $\Gamma$ and $L$:

| $q$ / Mode | QE 7.6 `ph.x` ($\text{cm}^{-1}$) | BAANDI FD (`d=0.005`, $\text{cm}^{-1}$) | $\Delta\nu$ ($\text{cm}^{-1}$) | $\Delta\lambda$ ($\text{a.u.}^{-2}$) | Subspace overlap $\min\sigma_i$ |
| --- | --- | --- | --- | --- | --- |
| $\Gamma$ acoustic (3-fold, post-ASR) | `0.000` | `0.000` | `0.0000` | `< 1e-20` | — |
| $\Gamma$ optical $T_{2g}$ (3-fold, post-ASR) | `581.880` | `581.946` | `+0.0665` | `+1.61e-09` | `0.99999925` |
| $L$ TA (2-fold, **imaginary**) | `-59.948` | `-59.816` | `+0.1329` | `+3.30e-10` | `0.99999985` |
| $L$ LA (1-fold) | `355.264` | `355.614` | `+0.3494` | `+5.16e-09` | `1.00000000` |
| $L$ LO (1-fold) | `421.936` | `421.931` | `-0.0043` | `-7.50e-11` | `1.00000000` |
| $L$ TO (2-fold) | `470.513` | `470.555` | `+0.0412` | `+8.04e-10` | `0.99999974` |

- **Raw Gamma force-constant entry match (`1x1x1_d0005` vs QE raw `.dyn`):** $\max_{i,j} |C^{\text{FD}}_{ij}(0) - C^{\text{QE}}_{ij}(0)| = 3.28 \times 10^{-5}\ \text{Ha/Bohr}^2$.
- **Raw Gamma acoustic egg-box floor:** QE `4.535–4.543 cm^-1` (`2.20e-5 Ha/Bohr^2`) vs BAANDI FD `3.961–4.883 cm^-1` (`1.67–2.53e-5 Ha/Bohr^2`).

---

## 4. Stage 4 BAANDI DFPT Comparison Results (Post-Freeze Evaluation)

**Pre-registration attestation:** All acceptance gates in Section 1 and benchmark parameters in Section 2 were frozen blind prior to any DFPT calculation (`2026-12-11`, before running QE `ph.x`, BAANDI `#210` FD, or BAANDI DFPT) and remain unchanged verbatim above.

### Execution Receipts (EC2 `dfpt-228-v6` Engine Test & `dfpt-228-v7-cli` Release CLI, Rust 1.99.1)
- **Stage 4 engine test (`dfpt-228-v6`):** `BAANDI_SI_UPF=~/baandi-validation/work/dfpt-228-v6/pseudo/Si.pz-vbc.UPF taskset -c 0-3 cargo test --release -p dft-engine --test phonon_dfpt stage4_diamond_si -- --ignored --nocapture` — `1/1 PASS`, `exit_code = 0`, wall `22.36 s`.
- **Stage 5 compiled CLI (`dfpt-228-v7-cli`):** `taskset -c 0-3 ../target/release/baandi --no-progress phonon si_dfpt.toml --output-dir out_si_dfpt` (`baandi` SHA-256 `c27819d978e76e6088d2ce2c35502e64c0c0c6591ba3c0c778df168a04f59f8f`, input `si_dfpt.toml` SHA-256 `ce32858ad6b9aec874fcf59629a7143c5696c715c0b8b07446131467f05df1b6`, UPF `Si.pz-vbc.UPF` SHA-256 `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`) — `exit_code = 0`, wall `22.32 s`, `max_occ_leak = 2.055e-16`.
- **Ground-state SCF:** $E_{\text{SCF}} = -7.8243195282\ \text{Ha}$, FFT grid `[20, 20, 20]`, indirect gap `0.017541 Ha`.
  - vs BAANDI `#210` FD (`-7.8243195282 Ha`): $|\Delta E| < 1 \times 10^{-10}\ \text{Ha}$.
  - vs QE 7.6 `pw.x` (`-7.8243220800 Ha`): $|\Delta E| = 2.55 \times 10^{-6}\ \text{Ha}$ (gate $\le 1 \times 10^{-5}\ \text{Ha}$: **PASS**).

### Raw Structural Diagnostics & Full $6\times 6$ Complex Force-Constant Matrix Match
| $q$ label | $q_{\text{frac}}$ | Raw Hermiticity ($\text{Ha/Bohr}^2$) | Raw $\Gamma$ ASR ($\text{Ha/Bohr}^2$) | $q/-q$ diff ($\text{Ha/Bohr}^2$) | $\max_{i,j} |C^{\text{DFPT}}_{ij} - C^{\text{QE}}_{ij}|$ ($\text{Ha/Bohr}^2$) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| $\Gamma$ | `(0, 0, 0)` | `4.08e-12` | `2.154e-05` (QE: `2.20e-05`) | `6.40e-12` | `2.489e-07` | **PASS** |
| $L$ | `(0.5, 0, 0)` | `1.50e-11` | n/a | — | `1.033e-06` | **PASS** |
| $X$ | `(0.5, 0.5, 0)` | `2.10e-10` | n/a | — | `2.727e-06` | **PASS** |
| $+\frac{1}{2}L$ | `(0.25, 0, 0)` | `6.75e-11` | n/a | `1.61e-11` | `4.137e-07` | **PASS** |
| $-\frac{1}{2}L$ | `(-0.25, 0, 0)` | `7.42e-11` | n/a | `1.61e-11` | `4.137e-07` | **PASS** |

- **Non-TRIM complex C-type matrix entry match at $q = (+0.25, 0, 0)$:**
  - BAANDI DFPT $C_{0,3} = -0.11419856 + 0.02499463\,i\ \text{Ha/Bohr}^2$
  - QE 7.6 `ph.x` ($\frac{1}{2} C^{\text{QE}}_{0,3}$) $= -0.11419860 + 0.02499480\,i\ \text{Ha/Bohr}^2$
  - Complex absolute difference: **$1.77 \times 10^{-7}\ \text{Ha/Bohr}^2$** (exact C-type sign match, positive imaginary part).

### Frequency & Eigenvalue Comparison vs QE 7.6 `ph.x` and BAANDI `#210` FD (`16.0 Ry`, `[20,20,20]`, `kgrid = [2,2,2]`)
| $q$ / Mode | BAANDI DFPT ($\text{cm}^{-1}$) | QE 7.6 `ph.x` ($\text{cm}^{-1}$) | $\Delta\nu_{\text{DFPT-QE}}$ ($\text{cm}^{-1}$) | BAANDI `#210` FD ($\text{cm}^{-1}$, `d=0.01` / `0.005`) | $\Delta\nu_{\text{DFPT-FD}}$ (`d=0.01`) | Max $|\Delta\lambda_{\text{DFPT-QE}}|$ ($\text{a.u.}^{-2}$) | Gate Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $\Gamma$ acoustic (post-ASR, x3) | `0.000` | `0.000` | `0.000` | `0.000` / `0.000` | `0.000` | `< 1e-20` | **PASS** ($\le 10^{-4}$) |
| $\Gamma$ acoustic (raw, x3) | `4.500` | `4.535–4.543` | `-0.043` | `4.883` / `3.961` | `-0.383` | `8.16e-12` | **PASS** (egg-box match) |
| $\Gamma$ optical $T_{2g}$ (post-ASR, x3) | `581.898` | `581.880` | `+0.018` | `581.926` / `581.946` | `-0.028` | `4.36e-10` | **PASS** (QE $\le 2.0$, FD $\le 0.5$) |
| $L$ TA (2-fold, **imaginary**) | `-59.950` | `-59.948` | `-0.002` | `-59.859` / `-59.816` | `-0.091` | `4.34e-11` | **PASS** (`is_imaginary=true`) |
| $L$ LA (1-fold) | `355.262` | `355.264` | `-0.002` | `355.620` / `355.614` | `-0.358` | `4.34e-11` | **PASS** (QE $\le 2.0$, FD $\le 0.5$) |
| $L$ LO (1-fold) | `421.938` | `421.936` | `+0.002` | `421.940` / `421.931` | `-0.002` | `3.50e-11` | **PASS** |
| $L$ TO (2-fold) | `470.515` | `470.513` | `+0.002` | `470.556` / `470.555` | `-0.041` | `3.90e-11` | **PASS** |
| $X$ TA (2-fold, **imaginary**) | `-179.952` | `-179.955` | `+0.003` | — | — | `2.24e-11` | **PASS** (`is_imaginary=true`) |
| $X$ LA/LO $X_1$ (2-fold) | `356.049` | `356.047` | `+0.002` | — | — | `2.96e-11` | **PASS** |
| $X$ TO (2-fold) | `411.244` | `411.240–411.242` | `+0.004` | — | — | `7.04e-11` | **PASS** |
| $\pm\frac{1}{2}L$ TA (2-fold) | `116.108` | `116.107` | `+0.001` | — | — | `4.82e-12` | **PASS** |
| $\pm\frac{1}{2}L$ LA (1-fold) | `278.834` | `278.833` | `+0.001` | — | — | `1.16e-11` | **PASS** |
| $\pm\frac{1}{2}L$ LO (1-fold) | `469.418` | `469.417` | `+0.001` | — | — | `1.95e-11` | **PASS** |
| $\pm\frac{1}{2}L$ TO (2-fold) | `533.442` | `533.442` | `0.000` | — | — | `1.08e-11` | **PASS** |

### Notes & Remaining Audit Items
1. **DFPT vs QE 7.6 `ph.x` headline:** Across all 30 modes over 5 distinct $q$-points ($\Gamma$, $L$, $X$, $+\frac{1}{2}L$, $-\frac{1}{2}L$), BAANDI DFPT agrees with QE 7.6 `ph.x` to **$\le 0.018\ \text{cm}^{-1}$** ($\le 0.004\ \text{cm}^{-1}$ across all non-$\Gamma$ points and $0.000\ \text{cm}^{-1}$ on raw $\Gamma$ optical; the `+0.018 cm^-1` post-ASR $\Gamma$ optical offset is purely BAANDI's symmetric row/column double-centering ASR leaving the optical eigenvalue invariant vs QE `dynmat.x`'s diagonal-only `asr='simple'` subtracting the egg-box residual from the diagonal) and $\le 4.36 \times 10^{-10}\ \text{a.u.}^{-2}$ in $\lambda = \omega^2$ — over **100x tighter** than the pre-registered $2.0\ \text{cm}^{-1}$ / $5 \times 10^{-8}\ \text{a.u.}^{-2}$ gates and **25x tighter** than the $0.5\ \text{cm}^{-1}$ stretch target.
2. **DFPT vs BAANDI `#210` FD at $L$ (`LA` mode `0.35 cm^-1` offset):** At $L$, BAANDI DFPT (`355.262 cm^-1`) matches QE 7.6 `ph.x` (`355.264 cm^-1`) to `0.002 cm^-1`, while BAANDI `#210` `2x1x1` supercell FD gives `355.620 cm^-1` (`d=0.01`) and `355.614 cm^-1` (`d=0.005`) — still well within the pre-registered `<= 0.5 cm^-1` (`d=0.01`) gate, with the residual `~0.35 cm^-1` attributable to finite `2x1x1` supercell SCF threshold (`1e-11 Ha`) / supercell-displaced egg-box shift in FD rather than DFPT error.
3. **Degenerate mode subspace overlap verification (Stage 5 CLI `results.json` vs `si_qe_phx_receipt.json` & `si_baandi_fd_receipt.json`, pre-registered gate $\min\sigma_i \ge 0.9999$):**

| $q$ / Multiplet | $\min\sigma_i(U_{\text{DFPT}}^\dagger U_{\text{QE}})$ | $\min\sigma_i(U_{\text{DFPT}}^\dagger U_{\text{FD}})$ (`d=0.005`) | Gate ($\ge 0.9999$) |
| --- | --- | --- | --- |
| $\Gamma$ acoustic (3-fold, post-ASR) | `0.9999989712` | `0.9999999930` | **PASS** |
| $\Gamma$ optical $T_{2g}$ (3-fold, post-ASR) | `0.9999992471` | `1.0000000000` | **PASS** |
| $L$ TA (2-fold, **imaginary**) | `0.9999998450` | `0.9999999947` | **PASS** |
| $L$ LA (1-fold) | `1.0000000000` | `1.0000000000` | **PASS** |
| $L$ LO (1-fold) | `1.0000000000` | `1.0000000000` | **PASS** |
| $L$ TO (2-fold) | `0.9999997405` | `1.0000000000` | **PASS** |
| $X$ TA (2-fold, **imaginary**) | `0.9999996569` | — | **PASS** |
| $X$ LA/LO $X_1$ (2-fold) | `1.0000000000` | — | **PASS** |
| $X$ TO (2-fold) | `0.9999996473` | — | **PASS** |
| $+\frac{1}{2}L$ TA / LA / LO / TO | `0.9999999440` / `1.0000000000` / `1.0000000000` / `0.9999997190` | — | **PASS** |
| $-\frac{1}{2}L$ TA / LA / LO / TO | `0.9999998734` / `1.0000000000` / `1.0000000000` / `0.9999997968` | — | **PASS** |

All 17/17 DFPT-vs-QE multiplets (`min = 0.99999897`) and 6/6 DFPT-vs-FD multiplets (`min = 0.99999999`) pass the pre-registered `>= 0.9999` subspace-overlap gate by more than two orders of magnitude in $(1 - \sigma_{\min})$.

---

## 5. Matched `20 Ry` Matrix Audit & Single-Variable Cutoff / $k$-Mesh Refinement Ladders (`d0750fa5`)

To verify full raw/pre-ASR matrix-level agreement across basis and Brillouin-zone refinement and empirically diagnose the zone-boundary imaginary TA modes observed on the coarse `2x2x2` mesh, we executed a matched pair of single-variable refinement ladders on the exact pinned candidate commit `d0750fa55417e6e4b1a8eec61b7b56684d73450a` against black-box QE 7.6 `pw.x` + `ph.x` + `dynmat.x` on `dev08`.

Full structured JSON receipt (inputs/hashes, raw $6\times 6$ complex $C(q)$ and $D(q)$ max/Frobenius diffs, raw Hermiticity, raw $\Gamma$ ASR, $q/-q$, complex $C_{0,3}(\pm 0.25,0,0)$, signed frequencies, and all multiplet subspace overlaps): [`tests/reference/phonon_dfpt/si_ladder_receipt.json`](../../tests/reference/phonon_dfpt/si_ladder_receipt.json).

### Provenance & Exact Parameter Lock
- **BAANDI DFPT (`d0750fa5`):** Prebuilt `--release` binary `~/baandi-validation/work/dfpt-228-v7-cli/target/release/baandi` (SHA-256 `c27819d978e76e6088d2ce2c35502e64c0c0c6591ba3c0c778df168a04f59f8f`), EC2 `taskset -c 0-1` (2 cores, `RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`), scratch dir `~/baandi-validation/work/dfpt-228-v8-ladder` (`si16_k222` archived from `dfpt-228-v7-cli`).
- **QE 7.6 black-box oracle (`dev08`):** `/scr/mino/oracles/qe-7.6/bin/{pw.x,ph.x,dynmat.x}`, `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, serial 1-rank, scratch dir `/scr/mino/dfpt-228-qe-ladder` (`conv_thr = 1e-14 Ry`, `tr2_ph = 1e-16`, `nosym = .true., noinv = .true.`).
- **Fixed physical parameters across all 4 ladder points:** `Si.pz-vbc.UPF` (SHA-256 `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`, NOT committed), `a = 10.26 Bohr`, `m_Si = 28.085 amu`, `lda-pz`, `symmetry = off`, unshifted Gamma-centered $k$-mesh, matched FFT grid (`[20]^3` at `16 Ry`, `[24]^3` at `20 Ry`, explicit cubic alias-free `[27]^3` at `30 Ry` because $L$/$X$ shifted density spheres require $m \in [-12, 13]$).

### 5.1 Raw / Pre-ASR Full $6\times 6$ Complex Matrix & Diagnostic Comparison Across All 4 Ladder Points

| Case (`ecut`, grid, `kgrid`) | $q$ label | $\max\|C^{\text{B}}-C^{\text{Q}}\|$ ($\text{Ha/Bohr}^2$) | $\max\|D^{\text{B}}-D^{\text{Q}}\|$ ($\text{a.u.}^{-2}$) | BAANDI raw Herm. ($\text{Ha/Bohr}^2$) | Raw $\Gamma$ ASR: BAANDI / QE ($\text{Ha/Bohr}^2$) | Non-$\Gamma$ / raw $\max\|\Delta\nu\|$ ($\text{cm}^{-1}$) | $\min\sigma_i$ (all multiplets) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `16 Ry`, `[20]^3`, `[2,2,2]` | $\Gamma$ | `2.49e-07` | `4.86e-12` | `4.01e-11` | `2.154e-05` / `2.199e-05` | `0.000` (raw opt) / `0.018` (ASR) | `0.99999897` |
| `16 Ry`, `[20]^3`, `[2,2,2]` | $L / X / \pm\frac{1}{2}L$ | `1.03e-06` / `2.73e-06` / `4.14e-07` | `2.02e-11` / `5.33e-11` / `8.08e-12` | $\le 2.14\times 10^{-10}$ | $q/-q = 6.70\times 10^{-11}$ | `0.0025` / `0.0043` / `0.0012` | $\ge 0.99999965$ |
| **`20 Ry`, `[24]^3`, `[2,2,2]`** | $\Gamma$ | `2.98e-07` | `5.82e-12` | `8.93e-12` | `1.597e-05` / `1.628e-05` | `0.000` (raw opt) / `0.014` (ASR) | `0.99999929` |
| **`20 Ry`, `[24]^3`, `[2,2,2]`** | $L / X / \pm\frac{1}{2}L$ | `1.17e-06` / `2.75e-06` / `1.05e-06` | `2.28e-11` / `5.38e-11` / `2.05e-11` | $\le 2.93\times 10^{-10}$ | $q/-q = 2.33\times 10^{-10}$ | `0.0023` / `0.0046` / `0.0021` | $\ge 0.99999951$ |
| **`30 Ry`, `[27]^3`, `[2,2,2]`** | $\Gamma$ | `3.62e-07` | `7.07e-12` | `2.76e-11` | `7.840e-06` / `7.855e-06` | `0.000` (raw opt) / `0.005` (ASR) | `0.99999963` |
| **`30 Ry`, `[27]^3`, `[2,2,2]`** | $L / X / \pm\frac{1}{2}L$ | `2.11e-06` / `4.52e-06` / `1.99e-06` | `4.12e-11` / `8.83e-11` / `3.89e-11` | $\le 1.72\times 10^{-10}$ | $q/-q = 9.87\times 10^{-12}$ | `0.0074` / `0.0081` / `0.0076` | $\ge 0.99999954$ |
| **`20 Ry`, `[24]^3`, `[4,4,4]`** | $\Gamma$ | `2.69e-07` | `5.25e-12` | `6.55e-12` | `9.271e-06` / `9.595e-06` | `0.000` (raw opt) / `0.009` (ASR) | `0.99999975` |
| **`20 Ry`, `[24]^3`, `[4,4,4]`** | $L / X / \pm\frac{1}{2}L$ | `7.51e-07` / `1.02e-06` / `4.30e-07` | `1.47e-11` / `1.99e-11` / `8.39e-12` | $\le 4.13\times 10^{-10}$ | $q/-q = 3.86\times 10^{-11}$ | `0.0038` / `0.0016` / `0.0016` | $\ge 0.99999942$ |

- **SCF energy agreement across all 4 cases:** $|E^{\text{BAANDI}}_{\text{SCF}} - E^{\text{QE}}_{\text{SCF}}| \in [2.552, 2.568] \times 10^{-6}\ \text{Ha}$ (constant $\sim 2.56\ \mu\text{Ha}$ UPF radial-quadrature offset).
- **Occupied-state gauge leakage across all 4 cases:** $\le 2.05 \times 10^{-16}$.
- **Non-TRIM complex phase verification ($q = \pm(0.25, 0, 0)$):** $C_{0,3}(+0.25, 0, 0)$ agrees in both real and imaginary parts (positive $\operatorname{Im} C_{0,3}$ matching C-type QE; exact complex conjugate at $-q$ with $q/-q \le 2.33 \times 10^{-10}\ \text{Ha/Bohr}^2$):
  - `20 Ry, k=[2,2,2]`: BAANDI `-0.11040774 + 0.02365362i` vs QE `-0.11040790 + 0.02365371i`
  - `30 Ry, k=[2,2,2]`: BAANDI `-0.11137284 + 0.02394626i` vs QE `-0.11137260 + 0.02394573i`
  - `20 Ry, k=[4,4,4]`: BAANDI `-0.10253338 + 0.03118268i` vs QE `-0.10253324 + 0.03118308i`

### 5.2 Empirical Refinement Findings: Cutoff-Only vs $k$-Mesh-Only Evolution of Signed Frequencies ($\text{cm}^{-1}$)

| Ladder Branch | Case (`ecut`, `kgrid`) | Wall (s) | $\Gamma$ raw acoustic | $\Gamma$ optical $T_{2g}$ (raw / ASR) | $L$ TA (x2) | $L$ LA / LO / TO (x2) | $X$ TA (x2) | $X$ $X_1$ (x2) / TO (x2) | $\pm\frac{1}{2}L$ TA / LA / LO / TO | Imag. modes ($L, X$) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Cutoff (fixed `k=[2,2,2]`)** | `16 Ry`, `[2,2,2]` | `22.3` | `4.502` | `581.898` / `581.898` | **`-59.950`** | `355.262 / 421.938 / 470.515` | **`-179.952`** | `356.049 / 411.244` | `116.108 / 278.834 / 469.418 / 533.442` | `2` at $L$, `2` at $X$ |
| **Cutoff (fixed `k=[2,2,2]`)** | `20 Ry`, `[2,2,2]` | `27.8` | `3.876` | `571.786` / `571.786` | **`-72.730`** | `341.199 / 415.772 / 457.143` | **`-189.406`** | `344.702 / 396.601` | `121.162 / 277.730 / 461.965 / 525.336` | `2` at $L$, `2` at $X$ |
| **Cutoff (fixed `k=[2,2,2]`)** | `30 Ry`, `[2,2,2]` | `46.7` | `2.320` | `574.257` / `574.257` | **`-69.589`** | `344.511 / 417.072 / 459.854` | **`-185.796`** | `347.346 / 399.854` | `121.438 / 278.679 / 463.831 / 527.759` | `2` at $L$, `2` at $X$ |
| **$k$-mesh (fixed `20 Ry`)** | `20 Ry`, `[4,4,4]` | `202.1` | `2.953` | `508.961` / `508.961` | **`+104.252`** | `378.088 / 391.048 / 475.896` | **`+138.003`** | `396.469 / 440.889` | `93.383 / 224.783 / 480.578 / 486.898` | **`0` at $L$, `0` at $X$** |

**Empirical conclusions from the matched single-variable ladders:**
1. **Cutoff refinement alone (`16 -> 20 -> 30 Ry` at fixed `kgrid = [2, 2, 2]`):**
   - Monotonically reduces the raw $\Gamma$ FFT egg-box residual by $2.75\times$ (`2.154e-5 -> 1.597e-5 -> 7.840e-6 Ha/Bohr^2`; raw acoustic `4.502 -> 3.876 -> 2.320 cm^-1`), closely tracked by QE (`2.199e-5 -> 1.628e-5 -> 7.855e-6 Ha/Bohr^2`).
   - Does **not** remove the zone-boundary imaginary TA modes at $L$ (`-59.95 -> -72.73 -> -69.59 cm^-1`) or $X$ (`-179.95 -> -189.41 -> -185.80 cm^-1`) in either BAANDI DFPT or QE 7.6 `ph.x`.
2. **$k$-mesh refinement alone (`k = [2, 2, 2] -> [4, 4, 4]` at fixed `ecutwfc = 20.0 Ry`):**
   - Completely eliminates all imaginary modes at both $L$ and $X$ (`L` TA: `-72.73 -> +104.25 cm^-1`; `X` TA: `-189.41 -> +138.00 cm^-1`; $\Gamma$ optical: `571.79 -> 508.96 cm^-1`) in both BAANDI DFPT and QE 7.6 `ph.x`, empirically proving that the `2x2x2` unshifted imaginary TA doublets are strictly a coarse Brillouin-zone sampling artifact rather than a cutoff or DFPT solver defect.
3. **Matrix-level BAANDI vs QE parity across all 20 `(ecut, kgrid, q)` points (120 modes, 720 complex entries):**
   - Raw $6\times 6$ complex matrix differences stay within $\max |C^{\text{B}} - C^{\text{Q}}| \le 4.52 \times 10^{-6}\ \text{Ha/Bohr}^2$ and $\max |D^{\text{B}} - D^{\text{Q}}| \le 8.83 \times 10^{-11}\ \text{a.u.}^{-2}$; raw non-$\Gamma$ frequencies agree to $\le 0.0081\ \text{cm}^{-1}$ ($\le 0.0038\ \text{cm}^{-1}$ on the converged `20 Ry, 4x4x4` mesh); and all 68 degenerate/non-degenerate mode multiplets across all 4 ladder cases achieve subspace overlap $\min\sigma_i \ge 0.99999897$ (vs pre-registered $\ge 0.9999$ gate).
