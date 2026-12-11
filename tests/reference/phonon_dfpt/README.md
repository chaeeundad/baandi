# Phonon DFPT Independent Reference Receipts (Issue #228)

This directory stores small, reproducible JSON reference receipts for Stage 4 validation of BAANDI's native phonon DFPT implementation (Issue #228). Acceptance criteria and benchmark parameters were pre-registered blind in [`docs/validation/phonon-dfpt-acceptance.md`](../../../docs/validation/phonon-dfpt-acceptance.md) prior to any DFPT comparison.

## Hard Provenance Rules

- **No UPF files or binary blobs** are ever stored here. Only the pseudopotential filename (`Si.pz-vbc.UPF`) and exact SHA-256 digest (`e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`) are recorded.
- **Independent black-box QE 7.6 oracle:** QE runs were executed remotely on `dev08` using compiled `/scr/mino/oracles/qe-7.6/bin/{pw.x,ph.x,dynmat.x}` binaries (SHA-256 hashes recorded inside `si_qe_phx_receipt.json`). No QE source code was read or copied.
- **Non-fixture attestation:** Every receipt explicitly carries `"is_format_fixture": false` and records exact input bytes/hashes, host, UTC timestamp, versions, and wall times.

## Files

| File | Description |
| --- | --- |
| [`si_qe_phx_receipt.json`](si_qe_phx_receipt.json) | Matched QE 7.6 `pw.x` + `ph.x` + `dynmat.x` black-box oracle for primitive FCC diamond Si (`a = 10.26 Bohr`, `m_Si = 28.085 amu`, `Si.pz-vbc.UPF`, LDA-PZ, `kgrid = [2,2,2]` unshifted, `nosym = .true., noinv = .true.`). Includes primary `16.0 Ry` (`[20,20,20]`) at $\Gamma$, $L = (0.5,0,0)$, $X = (0.5,0.5,0)$, and non-TRIM $\pm\frac{1}{2}L = (\pm 0.25,0,0)$, plus secondary `20.0 Ry` (`[24,24,24]`) at $\Gamma$ and $L$. |
| [`si_baandi_fd_receipt.json`](si_baandi_fd_receipt.json) | Matched BAANDI `#210` central finite-difference (`baandi phonon`, `main` `27ae0c42`, binary SHA-256 `39a7514c...`) reference on the exact same diamond Si input (`16.0 Ry`) at `1x1x1` ($\Gamma$, `delta = 0.01` and `0.005 Bohr`, `[20,20,20]` auto FFT grid) and `2x1x1` ($\Gamma$ + commensurate $L = (0.5,0,0)$, `delta = 0.01` and `0.005 Bohr`, `kgrid = [1,2,2]` in `supercell_reciprocal` basis, `[40,20,20]` auto FFT grid). Cross-oracle check vs QE 7.6 `ph.x`: $|\Delta E_{\text{SCF}}| = 2.55 \times 10^{-6}\ \text{Ha}$, max $|\Delta\nu| = 0.349\ \text{cm}^{-1}$ across all 12 modes at $\Gamma$ and $L$ (including imaginary TA `-59.82` vs `-59.95 cm^-1`), subspace overlaps $\ge 0.9999992$. |

## Dynamical Matrix Convention

Both QE 7.6 `ph.x` (`.dyn` file) and BAANDI (`crates/dft-engine/src/phonon.rs` and `docs/research/phonon-dfpt-spec.md`) use the **C-type** convention:
$$C_{\kappa\alpha,\kappa'\beta}(q) = \sum_{\mathbf{R}} \Phi_{(0,\kappa,\alpha),(\mathbf{R},\kappa',\beta)}\, e^{+i 2\pi q \cdot \mathbf{R}},$$
verified directly on non-TRIM $q_{\text{frac}} = (+0.25, 0, 0)$ where $\operatorname{Im} C_{12,xx}(+q) > 0$ and $C(-q) = C(q)^*$. Unit conversion between QE `.dyn` (`Ry/Bohr^2`) and BAANDI (`Ha/Bohr^2`) is exact: $C_{\text{Ha}} = \frac{1}{2} C_{\text{Ry}}$.
