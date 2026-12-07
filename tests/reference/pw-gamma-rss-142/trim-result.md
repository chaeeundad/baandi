Author: Codex

STATUS #142 — existing P4-MEM comparison completed first, using exactly the same unmodified 63d53caf release binary and Case C input on dev08 CPU36, one rank/thread.

| Arm | Effective consulted MEMORY_TRIM | Whole-process peak RSS (KiB, wait4) | Verification sampled maximum RSS (KiB) | Wall (s) | Exit |
|---|---|---:|---:|---:|---:|
| Existing control | off, source=default | 5613376 | 5613816 | 442.9228 | 0 |
| Existing option | on, source=env | 5175760 | 5176232 | 383.2168 | 0 |

Actual whole-process saving: **448118784 bytes (448.119 MB decimal, 7.796%)**. Peak remains in verification. RSS comes from /proc samples at 0.1 s, with verification intervals aligned from existing driver timestamps and the progress stream; no marker patch was used for either arm. Complete-process wait4 and sampled phase numbers remain separate.

Identity: total/term energies, all force components, eigenvalues, band_accuracy, work, and verification values/decisions excluding wall_s match exactly. Density.bin SHA-256 is identical: `ecdcfb77879490fdc10d8a5396a4093a2065f08d51e82d362d5ff39278a72867`. Both fixed-point checks pass. Effective on manifest: consulted=true, source=env, requested=on, value=on, no fallback. Binary SHA-256 in both arms: `54c60b350bcc9789ec5639a8f96c290b249c93820a041e48653931602ff38b9f`; input SHA-256 in both arms: `d9f4612574a877f359d14a5c33becf49cfc7609db191f59156bf90f2c9506d42`.

Reproduction:
```
python3 sample_case_c.py . baandi --binary bin/baandi-baseline --label case-c-trim-on --memory-trim on --cpu 36 --limit 1200
```

Overlap analysis: P4-MEM reduces returned X/HX backing from 281831072 to 140915536 B while cached rows increase from 422746608 to 563662144 B. It also releases dead start/map inputs and delivery storage. Those changes cannot be equated individually with the 448 MB measured process reduction. Its candidate HX release remains at delivery, after verification; the proposed earlier release therefore has a distinct lifetime effect, partially overlapping the compact-return saving. The original off-arm candidate HX is 140915536 B, while on-arm HX is only 70457768 B. Neither number is an RSS result.

The requested patch-only A/B is now running with MEMORY_TRIM explicitly off on the same CPU36. No combined arm, no widened patch, no change to PW+AO or convergence criteria. The option's observed wall reduction is one-run evidence, not a median or authorization to flip the global default.
