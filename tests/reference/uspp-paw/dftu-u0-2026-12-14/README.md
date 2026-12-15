# USPP-PAW-DFTU stage U0: plain and generalized `PP_CHI` norms of real datasets (2026-12-14)

Written by: claude-main (Claude Code subagent). Ticket `tickets/USPP-PAW-DFTU.md`,
assessment `docs/roadmap/uspp-paw-dftu-assessment.md` section 2.6 and owner
question Q2. Read-only probe: the BAANDI UPF reader (`dft_upf::from_file_any_class`)
and `dft_physics::hubbard::augmented::generalized_radial_norm_squared`; no SCF,
no engine path, no guard changed. No UPF file is committed; only names and
SHA-256 are recorded here (`upf.sha256`), and the raw probe output is
`probe.tsv` (tab separated, one line per file and `PP_CHI` channel).

## Run

- Host: EC2 validation host (Linux 6.18, x86_64), pinned `taskset -c 40-47`.
- Toolchain: rustc 1.99.1 (58cf8f9c3 2026-10-13), cargo 1.99.1.
- Source: worktree `claude-main/uspp-paw-dftu-u0` on base `06d71b4e` plus the
  uncommitted U0/U1 physics files of this change (rsync of the worktree).
- Command (exit code 0):

```sh
BAANDI_DFTU_U0_UPF_DIR=~/baandi-validation/work/claude-main-dftu-upf/pseudo \
  cargo test --release -p dft-physics --test hubbard_augmented \
  u0_chi_norm_probe -- --ignored --nocapture
```

## Datasets

Downloaded 2026-12-14 on the EC2 host into
`~/baandi-validation/work/claude-main-dftu-upf/` (`download/` as fetched,
`pseudo/` read-only copies, `pseudo.sha256`, `download/download.sha256`).

- GBRV ultrasoft, PBE: `https://www.physics.rutgers.edu/gbrv/all_pbe_UPF_v1.5.tar.gz`
  (SHA-256 `4ebfeaa4c9d916c1ac2da6e89ec888fdffce096714f1956db01fea5ec9c9e4f0`,
  identical to the tarball of the earlier real-UPF runs), files
  `ni_pbe_v1.4`, `mn_pbe_v1.5`, `zn_pbe_v1`, `sr_pbe_v1`, `v_pbe_v1.4`,
  `o_pbe_v1.2` (`*.uspp.F.UPF`, UPF v1, Vanderbilt code 7.3.6).
- PSlibrary PAW from `https://pseudopotentials.quantum-espresso.org/upf_files/<name>`.
  Version 1.0.0 where the site has it (PBE: Ni `spn`, Zn `dnl`, Sr `spn`,
  V `spnl`, O `n`; LDA-PZ: Zn `dnl`). Not on the site in 1.0.0, so the
  listed older PSlibrary files were taken instead and are labelled by version:
  Mn PBE and PZ `spn` 0.3.1, Ni PZ `n` 0.1, O PZ `n` 0.1. The site has no
  LDA-PZ 1.0.0 file for Ni or O.

## Results

Per channel: `plain = int chi^2 dr`; `generalized = plain + sum_ij <chi|beta_i> q_ij <beta_j|chi>`
(same-`l` projectors, `q_ij = int Q_ij^0 dr` from the file's `Q(r)`, the
engine's `S` convention); `gen with PP_Q` is the same sum with the stored `PP_Q`
(diagnostic only, it separates the dataset's own normalization from the
monopole defect of its `Q(r)`). The 1e-6 column is the unchanged
`CHI_NORM_TOLERANCE`.

| File | SHA-256 (prefix) | Class | Ch | Label | l | plain | generalized | \|gen-1\| | gen with PP_Q | \|gen_PPQ-1\| | gen within 1e-6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mn.pbe-spn-kjpaw_psl.0.3.1.UPF | 138c054b28b6 | PAW | 0 | 3S | 0 | 0.8581145535 | 1.0000001220 | 1.220e-7 | 1.0000000806 | 8.065e-8 | yes |
| Mn.pbe-spn-kjpaw_psl.0.3.1.UPF | 138c054b28b6 | PAW | 1 | 4S | 0 | 1.2318611050 | 1.0000015657 | 1.566e-6 | 1.0000015477 | 1.548e-6 | no |
| Mn.pbe-spn-kjpaw_psl.0.3.1.UPF | 138c054b28b6 | PAW | 2 | 3P | 1 | 0.4076001167 | 1.0000122712 | 1.227e-5 | 1.0000121951 | 1.220e-5 | no |
| Mn.pbe-spn-kjpaw_psl.0.3.1.UPF | 138c054b28b6 | PAW | 3 | 3D | 2 | 0.6289884193 | 0.9999339093 | 6.609e-5 | 0.9999338282 | 6.617e-5 | no |
| Mn.pz-spn-kjpaw_psl.0.3.1.UPF | c30704343cac | PAW | 0 | 3S | 0 | 0.8615890984 | 1.0000001698 | 1.698e-7 | 1.0000001288 | 1.288e-7 | yes |
| Mn.pz-spn-kjpaw_psl.0.3.1.UPF | c30704343cac | PAW | 1 | 4S | 0 | 1.2355823465 | 1.0000014032 | 1.403e-6 | 1.0000013850 | 1.385e-6 | no |
| Mn.pz-spn-kjpaw_psl.0.3.1.UPF | c30704343cac | PAW | 2 | 3P | 1 | 0.4104335088 | 1.0000120618 | 1.206e-5 | 1.0000119863 | 1.199e-5 | no |
| Mn.pz-spn-kjpaw_psl.0.3.1.UPF | c30704343cac | PAW | 3 | 3D | 2 | 0.6285931466 | 0.9999345173 | 6.548e-5 | 0.9999344368 | 6.556e-5 | no |
| Ni.pbe-spn-kjpaw_psl.1.0.0.UPF | f06a3d4b3c29 | PAW | 0 | 3S | 0 | 1.2984892686 | 1.0000000650 | 6.504e-8 | 1.0000000427 | 4.265e-8 | yes |
| Ni.pbe-spn-kjpaw_psl.1.0.0.UPF | f06a3d4b3c29 | PAW | 1 | 4S | 0 | 1.0938988750 | 1.0000003953 | 3.953e-7 | 1.0000004079 | 4.079e-7 | yes |
| Ni.pbe-spn-kjpaw_psl.1.0.0.UPF | f06a3d4b3c29 | PAW | 2 | 3P | 1 | 0.8203577170 | 1.0000222905 | 2.229e-5 | 1.0000221914 | 2.219e-5 | no |
| Ni.pbe-spn-kjpaw_psl.1.0.0.UPF | f06a3d4b3c29 | PAW | 3 | 3D | 2 | 0.5878938728 | 1.0002350188 | 2.350e-4 | 1.0002349436 | 2.349e-4 | no |
| Ni.pz-n-kjpaw_psl.0.1.UPF | be714bce40f1 | PAW | 0 | 4S | 0 | 1.0868733199 | 1.0000274294 | 2.743e-5 | 1.0000274294 | 2.743e-5 | no |
| Ni.pz-n-kjpaw_psl.0.1.UPF | be714bce40f1 | PAW | 1 | 4P | 1 | 1.0061283937 | 0.9999998450 | 1.550e-7 | 0.9999998450 | 1.550e-7 | yes |
| Ni.pz-n-kjpaw_psl.0.1.UPF | be714bce40f1 | PAW | 2 | 3D | 2 | 0.3958207409 | 0.9999936814 | 6.319e-6 | 0.9999936814 | 6.319e-6 | no |
| O.pbe-n-kjpaw_psl.1.0.0.UPF | 6d4f573d1f5d | PAW | 0 | 2S | 0 | 1.1611820341 | 0.9999972688 | 2.731e-6 | 0.9999972790 | 2.721e-6 | no |
| O.pbe-n-kjpaw_psl.1.0.0.UPF | 6d4f573d1f5d | PAW | 1 | 2P | 1 | 0.8588659841 | 0.9999552832 | 4.472e-5 | 0.9999552832 | 4.472e-5 | no |
| O.pz-n-kjpaw_psl.0.1.UPF | b3a452f499a7 | PAW | 0 | 2S | 0 | 1.1545090159 | 0.9999990357 | 9.643e-7 | 0.9999990357 | 9.643e-7 | yes |
| O.pz-n-kjpaw_psl.0.1.UPF | b3a452f499a7 | PAW | 1 | 2P | 1 | 0.8555125839 | 0.9999940864 | 5.914e-6 | 0.9999940864 | 5.914e-6 | no |
| Sr.pbe-spn-kjpaw_psl.1.0.0.UPF | 4f88aae73996 | PAW | 0 | 4S | 0 | 1.4103011299 | 0.9999982253 | 1.775e-6 | 0.9999982253 | 1.775e-6 | no |
| Sr.pbe-spn-kjpaw_psl.1.0.0.UPF | 4f88aae73996 | PAW | 1 | 5S | 0 | 1.0336079758 | 1.0000003002 | 3.002e-7 | 1.0000003002 | 3.002e-7 | yes |
| Sr.pbe-spn-kjpaw_psl.1.0.0.UPF | 4f88aae73996 | PAW | 2 | 4P | 1 | 1.1312942579 | 0.9999973574 | 2.643e-6 | 0.9999973574 | 2.643e-6 | no |
| Sr.pbe-spn-kjpaw_psl.1.0.0.UPF | 4f88aae73996 | PAW | 3 | 5P | 1 | 1.0068924523 | 1.0000000514 | 5.139e-8 | 1.0000000514 | 5.139e-8 | yes |
| V.pbe-spnl-kjpaw_psl.1.0.0.UPF | 0a0b4f7104d7 | PAW | 0 | 3S | 0 | 1.3069860305 | 1.0000017586 | 1.759e-6 | 1.0000017586 | 1.759e-6 | no |
| V.pbe-spnl-kjpaw_psl.1.0.0.UPF | 0a0b4f7104d7 | PAW | 1 | 4S | 0 | 1.1274504979 | 0.9999991378 | 8.622e-7 | 0.9999991378 | 8.622e-7 | yes |
| V.pbe-spnl-kjpaw_psl.1.0.0.UPF | 0a0b4f7104d7 | PAW | 2 | 3P | 1 | 0.9597181233 | 1.0000615723 | 6.157e-5 | 1.0000615723 | 6.157e-5 | no |
| V.pbe-spnl-kjpaw_psl.1.0.0.UPF | 0a0b4f7104d7 | PAW | 3 | 3D | 2 | 0.7710522901 | 1.0002722711 | 2.723e-4 | 1.0002722256 | 2.722e-4 | no |
| Zn.pbe-dnl-kjpaw_psl.1.0.0.UPF | 10d08663f503 | PAW | 0 | 4S | 0 | 1.1375853791 | 1.0000172588 | 1.726e-5 | 1.0000172757 | 1.728e-5 | no |
| Zn.pbe-dnl-kjpaw_psl.1.0.0.UPF | 10d08663f503 | PAW | 1 | 4P | 1 | 1.0135803249 | 1.0000007767 | 7.767e-7 | 1.0000007803 | 7.803e-7 | yes |
| Zn.pbe-dnl-kjpaw_psl.1.0.0.UPF | 10d08663f503 | PAW | 2 | 3D | 2 | 0.3542398071 | 0.9999861815 | 1.382e-5 | 0.9999861086 | 1.389e-5 | no |
| Zn.pz-dnl-kjpaw_psl.1.0.0.UPF | 6ae912ce23df | PAW | 0 | 4S | 0 | 1.1435952153 | 1.0000170984 | 1.710e-5 | 1.0000171159 | 1.712e-5 | no |
| Zn.pz-dnl-kjpaw_psl.1.0.0.UPF | 6ae912ce23df | PAW | 1 | 4P | 1 | 1.0150551201 | 1.0000008184 | 8.184e-7 | 1.0000008224 | 8.224e-7 | yes |
| Zn.pz-dnl-kjpaw_psl.1.0.0.UPF | 6ae912ce23df | PAW | 2 | 3D | 2 | 0.3558762384 | 0.9999863703 | 1.363e-5 | 0.9999862976 | 1.370e-5 | no |
| mn_pbe_v1.5.uspp.F.UPF | c5b6117e22f5 | USPP | 0 | 3S | 0 | 1.1249157530 | 0.9999999444 | 5.563e-8 | 1.0000000000 | 6.379e-13 | yes |
| mn_pbe_v1.5.uspp.F.UPF | c5b6117e22f5 | USPP | 1 | 3P | 1 | 0.6390362892 | 0.9999999039 | 9.612e-8 | 1.0000000000 | 6.009e-13 | yes |
| mn_pbe_v1.5.uspp.F.UPF | c5b6117e22f5 | USPP | 2 | 4S | 0 | 1.0102391968 | 0.9999999943 | 5.679e-9 | 1.0000000000 | 1.770e-13 | yes |
| mn_pbe_v1.5.uspp.F.UPF | c5b6117e22f5 | USPP | 3 | 3D | 2 | 0.5355004615 | 0.9999999722 | 2.781e-8 | 1.0000000000 | 1.404e-12 | yes |
| mn_pbe_v1.5.uspp.F.UPF | c5b6117e22f5 | USPP | 4 | 4P | 1 | 0.9849783545 | 0.9999999944 | 5.592e-9 | 1.0000000000 | 2.502e-13 | yes |
| ni_pbe_v1.4.uspp.F.UPF | f76b86ce60cd | USPP | 0 | 3S | 0 | 0.8977679504 | 0.9999999478 | 5.218e-8 | 1.0000000000 | 7.561e-13 | yes |
| ni_pbe_v1.4.uspp.F.UPF | f76b86ce60cd | USPP | 1 | 3P | 1 | 0.4187097623 | 0.9999999154 | 8.457e-8 | 1.0000000000 | 1.603e-12 | yes |
| ni_pbe_v1.4.uspp.F.UPF | f76b86ce60cd | USPP | 2 | 3D | 2 | 0.4454227280 | 0.9999999326 | 6.741e-8 | 1.0000000000 | 1.002e-12 | yes |
| ni_pbe_v1.4.uspp.F.UPF | f76b86ce60cd | USPP | 3 | 4S | 0 | 0.9922818692 | 0.9999999987 | 1.344e-9 | 1.0000000000 | 1.945e-13 | yes |
| ni_pbe_v1.4.uspp.F.UPF | f76b86ce60cd | USPP | 4 | 4P | 1 | 0.9708786419 | 0.9999999955 | 4.508e-9 | 1.0000000000 | 9.992e-15 | yes |
| o_pbe_v1.2.uspp.F.UPF | 0640f61fa934 | USPP | 0 | 2S | 0 | 1.0978392060 | 0.9999999974 | 2.595e-9 | 1.0000000000 | 2.109e-13 | yes |
| o_pbe_v1.2.uspp.F.UPF | 0640f61fa934 | USPP | 1 | 2P | 1 | 0.8118597751 | 0.9999999881 | 1.188e-8 | 1.0000000000 | 5.830e-13 | yes |
| sr_pbe_v1.uspp.F.UPF | 292f7f1da5ca | USPP | 0 | 4S | 0 | 1.3235133832 | 0.9999999699 | 3.007e-8 | 1.0000000000 | 5.360e-13 | yes |
| sr_pbe_v1.uspp.F.UPF | 292f7f1da5ca | USPP | 1 | 4P | 1 | 1.0695406680 | 0.9999999863 | 1.369e-8 | 1.0000000000 | 1.908e-13 | yes |
| sr_pbe_v1.uspp.F.UPF | 292f7f1da5ca | USPP | 2 | 4D | 2 | 0.9958451715 | 0.9999999986 | 1.376e-9 | 1.0000000000 | 1.223e-13 | yes |
| sr_pbe_v1.uspp.F.UPF | 292f7f1da5ca | USPP | 3 | 5S | 0 | 1.0354955809 | 0.9999999975 | 2.483e-9 | 1.0000000000 | 1.222e-13 | yes |
| sr_pbe_v1.uspp.F.UPF | 292f7f1da5ca | USPP | 4 | 5P | 1 | 1.0037033394 | 0.9999999994 | 5.931e-10 | 1.0000000000 | 2.902e-13 | yes |
| v_pbe_v1.4.uspp.F.UPF | 4fc8afef98a9 | USPP | 0 | 3S | 0 | 1.2714999158 | 0.9999999675 | 3.253e-8 | 1.0000000000 | 1.146e-13 | yes |
| v_pbe_v1.4.uspp.F.UPF | 4fc8afef98a9 | USPP | 1 | 3P | 1 | 0.7258981281 | 0.9999999352 | 6.482e-8 | 1.0000000000 | 7.550e-15 | yes |
| v_pbe_v1.4.uspp.F.UPF | 4fc8afef98a9 | USPP | 2 | 4S | 0 | 1.0232163615 | 0.9999999997 | 2.698e-10 | 1.0000000000 | 1.721e-13 | yes |
| v_pbe_v1.4.uspp.F.UPF | 4fc8afef98a9 | USPP | 3 | 3D | 2 | 0.6616635837 | 0.9999999566 | 4.337e-8 | 1.0000000000 | 3.377e-13 | yes |
| zn_pbe_v1.uspp.F.UPF | 7710c7761590 | USPP | 0 | 3S | 0 | 0.7207912995 | 0.9999999966 | 3.360e-9 | 1.0000000000 | 4.937e-13 | yes |
| zn_pbe_v1.uspp.F.UPF | 7710c7761590 | USPP | 1 | 3P | 1 | 0.3448237777 | 0.9999999986 | 1.358e-9 | 1.0000000000 | 2.248e-12 | yes |
| zn_pbe_v1.uspp.F.UPF | 7710c7761590 | USPP | 2 | 3D | 2 | 0.3381325355 | 0.9999999988 | 1.204e-9 | 1.0000000000 | 2.165e-12 | yes |
| zn_pbe_v1.uspp.F.UPF | 7710c7761590 | USPP | 3 | 4S | 0 | 0.9863150940 | 0.9999999999 | 1.414e-10 | 1.0000000000 | 2.383e-13 | yes |
| zn_pbe_v1.uspp.F.UPF | 7710c7761590 | USPP | 4 | 4P | 1 | 0.9916448456 | 0.9999999999 | 1.226e-10 | 1.0000000000 | 2.915e-13 | yes |

## Findings

1. Plain norm (today's guard G-h): every one of the 59 augmented channels
   fails (`|plain - 1|` from 3.7e-3 to 0.66; 3d channels 0.23 to 0.66). The
   plain norm is not the normalization of any USPP or PAW `PP_CHI` probed.
2. GBRV ultrasoft (26 channels): the generalized norm with the stored `PP_Q`
   equals 1 within 2.3e-12 for every channel (the Vanderbilt generator's
   `<chi|S|chi> = 1`); with the engine's `q = int Q^0 dr` the largest
   deviation is 9.6e-8 (Mn 3P; the files' monopole defects are 1.6e-8 to
   1.5e-6). All GBRV channels pass the generalized check at 1e-6.
3. PSlibrary PAW (33 channels): the generalized norm is not 1 at the 1e-6
   level under either `q` (`PP_Q` and `int Q^0 dr` agree to 1e-7); largest
   deviations 2.7e-4 (V PBE 3D) and 2.3e-4 (Ni PBE 1.0.0 3D). Every PAW 3d
   channel fails 1e-6: Mn 6.6e-5 (PBE and PZ), Ni 2.3e-4 (PBE) and 6.3e-6
   (PZ 0.1), Zn 1.4e-5 (PBE and PZ), V 2.7e-4. Probable cause (not proved
   here): the PAW pseudo-orbital equals the all-electron orbital through
   `S` only to the completeness of the partial-wave set, so the generalized
   norm carries that defect.
4. 3d channel coverage: every Hubbard element probed (Ni, Mn, Zn, V) has a
   3d `PP_CHI` channel in every file. Sr has a 4D channel only in GBRV (none
   in PSlibrary `Sr.pbe-spn` 1.0.0); O has 2S and 2P in both families. No
   planned case (NiO, MnO, ZnO, SrVO3 with U on the metal 3d) is disqualified
   by a missing channel.

## Consequence for owner question Q2

The data decide Q2 for ultrasoft datasets: generalized radial norm with the
unchanged 1e-6 tolerance (GBRV passes everywhere, the plain norm fails
everywhere). For PAW the same rule rejects every PSlibrary 3d channel probed,
so PAW needs a separate owner decision before U1 engine work (options and a
recommendation are in the ticket). The physics function
`validate_hubbard_channel_with_metric` implements the 1e-6 generalized rule
and therefore rejects these PAW channels today (fail closed); nothing is
wired into the engine.
