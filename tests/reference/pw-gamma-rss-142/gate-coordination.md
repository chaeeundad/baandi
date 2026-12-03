Author: Codex

STATUS #142: dev08 production Case C baseline completed (exit 0, 442.923 s, 5613376 KiB). QE singleton is now running sequentially on CPU36. Candidate build uses only CPU37–39, nice10, jobs3, in the #142 directory; baseline binary is preserved. The candidate removes one dead HX buffer before pure-PW Gamma verification; no numerical expression or #141 path change.

H200 original-case coarse diagnostic completed (exit 0, verification peak); one finer diagnostic is running on CPU92. Reserve CPU80–91, nice10, at most 12 build jobs / 4 test workers for the #142 candidate's crate/full acceptance gates, expected 15–25 minutes. All files remain under ~/test/baandi-142-63d53caf. Timed before/after measurements remain sequential on dev08 CPU36; no gate or build is assigned to that CPU. The initial dev08 60-minute reservation remains sufficient at this point.
