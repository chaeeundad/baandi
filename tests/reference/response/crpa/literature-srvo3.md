# Published cRPA values for SrVO3, t2g-only target (literature oracle)

Collected 2026-11-30 (main session subagent, arXiv full texts; journal references
and DOIs from the arXiv API). Sanity band for BAANDI's SrVO3 t2g cRPA (R4C),
alongside the RESPACK run on dev08. Units eV. U = on-site intra-orbital, U' =
on-site inter-orbital, J = Hund exchange (Kanamori averages over t2g), v/V =
bare. "Derived" = computed here, not printed. Values read from figures or not
verified against the published version are marked.

## Static (omega = 0) t2g-t2g cRPA

| # | Reference | Code / basis / XC | Target orbitals | a (A) | k (cRPA) | U | U' | J | bare (U / U' / J) | Where |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Aryasetiawan et al., PRB 74, 125106 (2006), doi:10.1103/PhysRevB.74.125106 | LMTO-ASA, LDA | 3d LMTO head (not Wannier) | ? | ? | 3.5 (read from figure) | - | - | - | p.8, Fig. 2 |
| 2 | Miyake & Aryasetiawan, PRB 77, 085122 (2008), doi:10.1103/PhysRevB.77.085122 | FP-LMTO, LDA | MLWF t2g | ? | 4x4x4 | 3.0 | - | 0.43 | - | Table II (its "U'=0.45" is the nearest-neighbour V, not inter-orbital); Table IV 2x2x2: 3.38 |
| 3 | Aryasetiawan, Miyake, Sakuma, Juelich Autumn School 2011 notes | FP-LMTO, MLWF | t2g | - | - | ~3.5 (figure) | - | - | - | Sec. 3.4 (t2g+p ~6.5, dp ~11) |
| 4 | Vaugier, Jiang, Biermann, PRB 86, 165105 (2012), doi:10.1103/PhysRevB.86.165105 | Wien2k FLAPW, LDA | projected local orbitals (Loewdin-type) | 3.842 | ? | 3.2 | U-2J (~2.3, derived) | 0.44 (Table III; text 0.46) | V 16.1, J 0.55 | Table III; full W 0.9 |
| 5 | Nomura et al., PRB 86, 085117 (2012), doi:10.1103/PhysRevB.86.085117 | (a) TAPP NC-TM PBE 49 Ry / (b) VASP PAW LDA | MLWF t2g | ? | 11^3 (TAPP) | 3.39 / 3.36 | 2.34 / 2.35 | 0.47 / 0.49 | 15.0/13.7/0.59 ; 16.0/14.8/0.55 | Table I (arXiv v1); k scatter 5^3..11^3: 3.27-3.50 |
| 6 | Hirayama, Miyake, Imada, PRB 87, 195144 (2013), doi:10.1103/PhysRevB.87.195144 | FP-LMTO mixed basis, LDA | MLWF t2g | 3.843 | 6x6x6 | 3.51 | 2.52 | 0.47 | 16.03/14.86/0.55 | Table IV |
| 7 | Amadon, Applencourt, Bruneval, PRB 89, 125110 (2014), doi:10.1103/PhysRevB.89.125110 | ABINIT PAW (XC ?) | projected local orbitals | ? | 6x6x6 | Udiag 3.4 | - | - | vdiag 16.1 | App. B, Table V |
| 8 | Tomczak et al., PRB 90, 165138 (2014), doi:10.1103/PhysRevB.90.165138 | MLWF, LDA | t2g | 3.844 | 8x8x8 | U(0) 3.5 | - | 0.6 | V 15 | p.10, Fig. 2 (attributes 3.5/0.6 to ref 2, which prints 3.0/0.43) |
| 9 | Tomczak et al., EPJ ST 226, 2565 (2017), doi:10.1140/epjst/e2017-70053-1 | VASP (XC ?) | MLWF t2g | - | 8x8x8 | 3.38 | 2.42 | 0.44 | 16.29/15.07/0.55 (omega->inf) | Sec. 3, Fig. 3 |
| 10 | Nakamura et al. (RESPACK), CPC 261, 107781 (2021), doi:10.1016/j.cpc.2020.107781 | xTAPP PW, NC-TM GGA, 100 Ry, eps-cut 10 Ry, 50 bands | MLWF t2g (window 6.5-9.7 eV, E_F 8.02) | 3.8425 | 8x8x8 | 3.50 | 2.38 | 0.53 | 15.22/13.93/0.60 | Tables 3-9 (k: 3.37 at 5^3, 3.49 at 12^3; eps-cut 40 Ry: 3.42/2.37/0.48; ONCV-QE 3.50, RRKJ-QE 3.19) |
| 11 | Backes, Jiang, Biermann, arXiv:2301.04908 (journal ref not verified) | Wien2k + FHI-gap, MLWF | t2g | - | 8x8x8 | U(0) 3.4 | - | - | - | Fig. 2 |
| 12 | LaBollita et al., PRB 113, 085125 (2026), doi:10.1103/71c6-sb7v | VASP PAW PBE, MLWF 500 eV | t2g | 3.86 | 7x7x7 | 3.32 | U-2J | 0.46 | - | Table II, App. B |

Not t2g-only cRPA (do not use as oracle): Ribic et al. PRB 90, 165105 (2014)
(screened values from Thomas-Fermi, bare d-only 16.30/15.14/0.55); Taranto et al.
PRB 88, 165119 (2013) (locally unscreened RPA, 3.44/2.49/0.46); Vaugier d-dp model
(Umm 4.0, Jm 0.60).

Derived Kanamori average (U + 2U')/3: RESPACK 2.75, Nomura TAPP 2.69, Nomura VASP
2.69, Tomczak 2017 2.74, Vaugier 2.61, Hirayama 2.85.

## Spread and use

- Static t2g U: 3.0 (coarse 4^3 FP-LMTO) to 3.5; modern MLWF PW/PAW 3.3-3.5. J 0.43-0.53, U' 2.3-2.5. Bare U 15.0-16.3 (depends on orbital localisation and pseudopotential r_loc).
- Effects of ~0.1 eV each: k mesh (non-monotonic +-0.1), polarisation cutoff (J 0.53 -> 0.48 from 10 to 40 Ry), pseudopotential type (RRKJ 0.3 eV lower U).
- Closest to BAANDI's NC-PBE plane-wave setup: RESPACK (ref 10) and Nomura TAPP (ref 5). Closest to a Loewdin projection: Vaugier (ref 4) and Amadon (ref 7).
- U(omega): flat below ~10 eV, plasmon ~15-16 eV; J(omega) 0.44 -> 0.55.
- This table is a sanity band (expect BAANDI t2g U within ~3.0-3.6 eV, J 0.4-0.6, bare 15-16.5 at converged settings), not a gate; the gate is the matched RESPACK run (tickets/R4C-ORACLE.md).

Not verified: a and k for refs 1, 2, 7; XC of refs 7, 9; RESPACK GGA flavour; journal version of ref 11; Nomura v1 vs published; figure-read values (refs 1, 3).
