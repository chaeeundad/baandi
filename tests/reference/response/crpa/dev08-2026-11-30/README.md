# dev08 2026-11-30: SrVO3 t2g, quick setting, RESPACK vs BAANDI (R4C level 2, Chain R)

This is a workflow check at the quick setting (60 Ry, 4x4x4, 60 bands), not a gate. `summary.json` holds the versions, SHA-256 values, commands and on-site numbers. The inputs are next to it. UPF files and binaries are not committed.

| eV | bare U | bare U' | bare J | static U | static U' | static J |
| --- | --- | --- | --- | --- | --- | --- |
| RESPACK 20240804 | 15.570 | 14.274 | 0.601 | 3.410 | 2.248 | 0.550 |
| RESPACK, Green_func_delt 0.01 eV | 15.570 | 14.274 | 0.601 | 3.410 | 2.247 | 0.550 |
| BAANDI 953c49f3, np 1 | 15.891 | 14.601 | 0.609 | 3.540 | 2.382 | 0.558 |

The total Wannier spread is 17.9217 bohr^2 in RESPACK and 17.9216 bohr^2 in BAANDI.

Convention differences that are not yet matched are listed in `summary.json` (`known_convention_differences`). Follow-up runs pending: BAANDI with `ecut_bare_ha = "same"` and with `scheme = "band"`.
