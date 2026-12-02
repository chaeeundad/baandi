Author: Codex

STATUS #142: Original case C received from bhkim00bk-alchem (gist 45ab7e7915c0c1e60b91ad599c904265). Confirmed real Gamma, one BAANDI thread; the original QE run used four MPI ranks and is not a one-rank memory comparator.

The documented QE 7.6 binary is available on dev08, not in inspected H200 locations. Reserve dev08 cores 36–39, nice 10, at most 4 build jobs for an isolated main-63d53caf BAANDI build under /scr/mino/rustdft/codex-pw-rss142-63d53caf, then sequential one-rank/one-thread BAANDI/QE case C on CPU 36. Initial window 60 minutes; extend only with a status update. Use the existing offline toolchain/dependency cache; no installs or other jobs modified. H200 CPU 92 is finishing the bounded separate synthetic diagnostic; its figures will not be paired with dev08 QE.

Comparison: same original structure, 90/360 Ry, identical C/H/N/O UPF SHA-256 and 180x160x144 grid; explicit QE nbnd=37 to match BAANDI's actual 37 bands. Preserve original BAANDI stopping/verification and QE conv_thr=1e-10. Before/after optimization must retain exact BAANDI energy/force/density/residual outputs for an allocation-only change. Cross-code pilot acceptance: |delta E| <=2e-5 Ha total and max Cartesian |delta force| <=2e-5 Ha/Bohr; these are recorded comparison gates, not changes to convergence criteria. No cross-node ratio, no mixed-rank RSS ratio, no #141 edits.
