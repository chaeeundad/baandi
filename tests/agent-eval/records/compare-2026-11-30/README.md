# Comparison 2026-11-30 (25 intents; harness @ 472bcbcb; guide = PR #70 @ cec9441c bundled, 40 kB)

Scores (one sample per intent; codex-none was still running when recorded, 20 of 25):

| Arm | Claude | Codex |
|---|---|---|
| none (no docs) | 2/25 | 18/20 (INVALID: Codex's sandbox can read the local disk and likely found BAANDI docs/examples outside its workdir; rerun isolated) |
| guide (40 kB) | 23/25 (06 no input written; 25 ENCUT 500 eV ignored, 84 Ry instead of 36.75 Ry) | 24/25 (06 no input written) |
| docs (265 kB), intents 16-25 only | 9/10 (21 step 2 does not read the relaxed structure) | 8/10 (18 cutoff 60 Ry; 21 as Claude) |
| docs, intents 01-15 (baseline, older prompt header) | 15/15 | 14/15 |

Open items (Codex handoff C7): why 06 writes no input in both guide arms; the guide's cutoff
rule overrides a user-given cutoff (intent 25); multi-step structure link (21); isolate the
none arm; read answer.txt of the refusal intents 23/24 by hand.
