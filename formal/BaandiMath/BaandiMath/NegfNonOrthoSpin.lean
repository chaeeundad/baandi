import Mathlib

/-!
# BAANDI Issue #222 (Stage 4A + 4B-1) — Formal Mathematical Verification of Non-Orthogonal Overlap NEGF & Collinear Spin-Resolved Transport / TMR

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 theoretical guarantees for
NEGF Stage 4A + 4B-1 (`docs/research/negf-phase4ab-design.md`,
`nonorthogonal_fixed_h_caroli_negf` and `collinear_spin_no_soc_no_spin_flip`), mapped
hypothesis-by-hypothesis to Rust in `docs/research/negf-phase4ab-formal-map.md`:

* **N1 (Non-Orthogonal Congruence, Löwdin Reduction & Generalized Ward Identity).**
  - For ANY invertible basis transformation `P` (`P * Pinv = 1`, `Pinv * P = 1`),
    congruence `M ↦ Pᴴ M P` commutes with the broadening operator `Γ = i(Σ - Σᴴ)`,
    transforms the generalized resolvent `(z S - H - Σ)⁻¹ ↦ Pinv G Pinvᴴ`, and
    leaves the generalized Caroli transmission `Tr[Γ_L G Γ_R Gᴴ]` **identically invariant**
    (including Löwdin orthogonalization `P = S⁻¹/²` reducing `S ↦ I`!).
  - Exact generalized Ward spectral identity at arbitrary `η ∈ ℝ`:
    `A = i(G - Gᴴ) = G (Γ_L + Γ_R + 2 η S_D) Gᴴ` (reducing at `η = 0` to `G (Γ_L + Γ_R) Gᴴ`).

* **N2 (1D Non-Orthogonal Bloch Overlap SPD & Dispersion Boundedness).**
  - Bloch overlap `S(k) = S00 + e^{ik} S01 + e^{-ik} S01ᴴ` is Hermitian whenever `S00` is Hermitian.
  - For a 1D non-orthogonal chain with `|s| < 1/2`, `1 + 2 s cos k ≥ 1 - 2 |s| > 0` for all `k ∈ ℝ`,
    hence `E(k) = (ε0 + 2 t cos k) / (1 + 2 s cos k)` is everywhere finite, bounded by
    `(|ε0| + 2 |t|) / (1 - 2 |s|)`, and solves the generalized Bloch eigenproblem identically.

* **N3 (Collinear Spin Additivity, Non-Magnetic Reduction, Polarization Bounds & TMR Identities).**
  - Exact additivity `I_tot = I_↑ + I_↓`, non-magnetic reduction `H_↑ = H_↓ → T_tot = 2 T_↑, P = 0`,
    exact polarization bound `|P| ≤ 1` for same-sign channels, half-metal limits `P = ±1`,
    bias-reversal parity (`I_tot(-V) = -I_tot(V)` and `P_I(-V) = P_I(V)`), power passivity,
    non-magnetic TMR vanishing, and exact Jullière identity
    `TMR_pess = TMR_opt / (2 + TMR_opt)` with `|TMR_pess| < 1` for positive `I_P, I_AP`.

All theorems are proved with zero `sorry`, zero `admit`, and zero custom `axiom`
declarations, audited with `scripts/check_lean.sh`.
-/

namespace BaandiMath.NegfNonOrthoSpin

open Matrix

/-! ## Section N1: Non-orthogonal congruence, Löwdin invariance & generalized Ward identity -/

section SectionN1

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Broadening / spectral operator `Op(M) = i (M - Mᴴ)`. -/
def broadeningOp (M : Matrix n n ℂ) : Matrix n n ℂ :=
  Complex.I • (M - Mᴴ)

/-- N1 (a): Congruence `M ↦ Pᴴ M P` commutes with the broadening operator `i(Σ - Σᴴ)`. -/
theorem congruence_broadening (P Sigma : Matrix n n ℂ) :
    broadeningOp (Pᴴ * Sigma * P) = Pᴴ * broadeningOp Sigma * P := by
  unfold broadeningOp
  have hH : (Pᴴ * Sigma * P)ᴴ = Pᴴ * Sigmaᴴ * P := by
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
      Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  rw [hH, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul]

/-- N1 (b): Congruence transforms the generalized inverse resolvent block linearly:
`Pᴴ (z S - H - Σ) P = z (Pᴴ S P) - Pᴴ H P - Pᴴ Σ P`. -/
theorem congruence_resolvent_eq (P S H Sigma : Matrix n n ℂ) (z : ℂ) :
    Pᴴ * (z • S - H - Sigma) * P =
      z • (Pᴴ * S * P) - Pᴴ * H * P - Pᴴ * Sigma * P := by
  rw [Matrix.mul_sub, Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_mul,
    Matrix.mul_smul, Matrix.smul_mul]

/-- N1 (c): **Exact Congruence Inverse Identity for Generalized Retarded Green Functions.**
If `K G = I = G K` and `P Pinv = I = Pinv P`, then `(Pᴴ K P)⁻¹ = Pinv G Pinvᴴ`. -/
theorem congruence_green_inv (P Pinv K G : Matrix n n ℂ)
    (hPR : P * Pinv = 1) (hPL : Pinv * P = 1)
    (hKR : K * G = 1) (hKL : G * K = 1) :
    let Ktilde := Pᴴ * K * P
    let Gtilde := Pinv * G * Pinvᴴ
    Ktilde * Gtilde = 1 ∧ Gtilde * Ktilde = 1 := by
  intro Ktilde Gtilde
  have hPH_R : Pinvᴴ * Pᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hPR, Matrix.conjTranspose_one]
  have hPH_L : Pᴴ * Pinvᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hPL, Matrix.conjTranspose_one]
  constructor
  · calc
      (Pᴴ * K * P) * (Pinv * G * Pinvᴴ)
        = Pᴴ * (K * ((P * Pinv) * G)) * Pinvᴴ := by simp only [Matrix.mul_assoc]
      _ = Pᴴ * (K * G) * Pinvᴴ := by rw [hPR, Matrix.one_mul]
      _ = Pᴴ * Pinvᴴ := by rw [hKR, Matrix.mul_one]
      _ = 1 := hPH_L
  · calc
      (Pinv * G * Pinvᴴ) * (Pᴴ * K * P)
        = Pinv * (G * ((Pinvᴴ * Pᴴ) * K)) * P := by simp only [Matrix.mul_assoc]
      _ = Pinv * (G * K) * P := by rw [hPH_R, Matrix.one_mul]
      _ = Pinv * P := by rw [hKL, Matrix.mul_one]
      _ = 1 := hPL

/-- N1 (d): **Exact Generalized Caroli Transmission Invariance Under Arbitrary Invertible Congruence.**
For ANY invertible basis transformation `P` (`P Pinv = 1 = Pinv P`), transforming
`Γ_X ↦ Pᴴ Γ_X P` and `G ↦ Pinv G Pinvᴴ` leaves `Tr[Γ_L G Γ_R Gᴴ]` identically unchanged. -/
theorem congruence_caroli_transmission_invariant
    (P Pinv GammaL GammaR G : Matrix n n ℂ)
    (hPR : P * Pinv = 1) (hPL : Pinv * P = 1) :
    let GammaL' := Pᴴ * GammaL * P
    let GammaR' := Pᴴ * GammaR * P
    let G' := Pinv * G * Pinvᴴ
    Matrix.trace (GammaL' * G' * GammaR' * G'ᴴ) =
      Matrix.trace (GammaL * G * GammaR * Gᴴ) := by
  intro GammaL' GammaR' G'
  have hPH_R : Pinvᴴ * Pᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hPR, Matrix.conjTranspose_one]
  have hG'adj : G'ᴴ = Pinv * Gᴴ * Pinvᴴ := by
    dsimp only [G']
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
      Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  have hprod :
      GammaL' * G' * GammaR' * G'ᴴ =
        (Pᴴ * (GammaL * G * GammaR * Gᴴ)) * Pinvᴴ := by
    dsimp only [GammaL', GammaR']
    rw [hG'adj]
    dsimp only [G']
    calc
      Pᴴ * GammaL * P * (Pinv * G * Pinvᴴ) * (Pᴴ * GammaR * P) * (Pinv * Gᴴ * Pinvᴴ)
        = Pᴴ * GammaL * ((P * Pinv) * G) * ((Pinvᴴ * Pᴴ) * GammaR) * ((P * Pinv) * Gᴴ) * Pinvᴴ := by
            simp only [Matrix.mul_assoc]
      _ = Pᴴ * GammaL * G * GammaR * Gᴴ * Pinvᴴ := by
            rw [hPR, hPH_R, Matrix.one_mul, Matrix.one_mul, Matrix.one_mul]
      _ = (Pᴴ * (GammaL * G * GammaR * Gᴴ)) * Pinvᴴ := by
            simp only [Matrix.mul_assoc]
  rw [hprod, Matrix.trace_mul_comm]
  have hcoll : Pinvᴴ * (Pᴴ * (GammaL * G * GammaR * Gᴴ)) = GammaL * G * GammaR * Gᴴ := by
    rw [← Matrix.mul_assoc, hPH_R, Matrix.one_mul]
  rw [hcoll]

/-- N1 (e): **Löwdin Orthogonalization Reduction (`Pᴴ S P = I`).**
When `P` satisfies `Pᴴ S P = I` (e.g. Löwdin `P = S⁻¹/²`), the non-orthogonal generalized
resolvent `(z S - H - Σ)⁻¹` maps exactly to the orthonormal resolvent
`(z I - Pᴴ H P - Pᴴ Σ P)⁻¹` with identical Caroli transmission. -/
theorem lowdin_orthonormal_reduction
    (P Pinv S H SigmaL SigmaR G : Matrix n n ℂ) (z : ℂ)
    (hPR : P * Pinv = 1) (hPL : Pinv * P = 1)
    (hLowdin : Pᴴ * S * P = 1)
    (hGR : (z • S - H - (SigmaL + SigmaR)) * G = 1)
    (hGL : G * (z • S - H - (SigmaL + SigmaR)) = 1) :
    let Htilde := Pᴴ * H * P
    let SigLtilde := Pᴴ * SigmaL * P
    let SigRtilde := Pᴴ * SigmaR * P
    let Gtilde := Pinv * G * Pinvᴴ
    (z • (1 : Matrix n n ℂ) - Htilde - (SigLtilde + SigRtilde)) * Gtilde = 1 ∧
    Gtilde * (z • (1 : Matrix n n ℂ) - Htilde - (SigLtilde + SigRtilde)) = 1 ∧
    Matrix.trace (broadeningOp SigLtilde * Gtilde * broadeningOp SigRtilde * Gtildeᴴ) =
      Matrix.trace (broadeningOp SigmaL * G * broadeningOp SigmaR * Gᴴ) := by
  intro Htilde SigLtilde SigRtilde Gtilde
  have hKeq :
      Pᴴ * (z • S - H - (SigmaL + SigmaR)) * P =
        z • (1 : Matrix n n ℂ) - Htilde - (SigLtilde + SigRtilde) := by
    rw [congruence_resolvent_eq, hLowdin]
    dsimp only [Htilde, SigLtilde, SigRtilde]
    rw [Matrix.mul_add, Matrix.add_mul]
  rcases congruence_green_inv P Pinv (z • S - H - (SigmaL + SigmaR)) G hPR hPL hGR hGL with
    ⟨h1, h2⟩
  rw [hKeq] at h1 h2
  refine ⟨h1, h2, ?_⟩
  dsimp only [SigLtilde, SigRtilde, Gtilde]
  rw [congruence_broadening, congruence_broadening]
  exact congruence_caroli_transmission_invariant P Pinv
    (broadeningOp SigmaL) (broadeningOp SigmaR) G hPR hPL

/-- N1 (f): **Exact Generalized Non-Orthogonal Ward Spectral Identity (at arbitrary `η ∈ ℝ`).**
For Hermitian `S_D` and `H_D`, `z = E + i η`, and `G` solving
`(z S_D - H_D - Σ_L - Σ_R) G = I = G (z S_D - H_D - Σ_L - Σ_R)`:
`A = i(G - Gᴴ) = G (Γ_L + Γ_R + 2 η S_D) Gᴴ` identically. -/
theorem nonortho_ward_spectral_identity
    (SD HD SigmaL SigmaR G : Matrix n n ℂ) (E eta : ℝ)
    (hSD : SDᴴ = SD) (hHD : HDᴴ = HD)
    (hGR : (((E : ℂ) + Complex.I * (eta : ℂ)) • SD - HD - (SigmaL + SigmaR)) * G = 1)
    (hGL : G * (((E : ℂ) + Complex.I * (eta : ℂ)) • SD - HD - (SigmaL + SigmaR)) = 1) :
    broadeningOp G =
      G * (broadeningOp SigmaL + broadeningOp SigmaR + ((2 * eta : ℝ) : ℂ) • SD) * Gᴴ := by
  set z : ℂ := (E : ℂ) + Complex.I * (eta : ℂ)
  set K : Matrix n n ℂ := z • SD - HD - (SigmaL + SigmaR)
  have hGK_adj : Kᴴ * Gᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hGL, Matrix.conjTranspose_one]
  have hz_diff : star z - z = -((2 : ℂ) * Complex.I * (eta : ℂ)) := by
    dsimp [z]
    simp [map_add, map_mul, Complex.conj_ofReal, Complex.conj_I]
    ring
  have hK_diff : Kᴴ - K =
      (-((2 : ℂ) * Complex.I * (eta : ℂ))) • SD +
      (SigmaL - SigmaLᴴ) + (SigmaR - SigmaRᴴ) := by
    dsimp [K]
    rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_sub, Matrix.conjTranspose_add,
      Matrix.conjTranspose_smul, hSD, hHD]
    have h1 :
        star z • SD - HD - (SigmaLᴴ + SigmaRᴴ) - (z • SD - HD - (SigmaL + SigmaR)) =
        (star z - z) • SD + (SigmaL - SigmaLᴴ) + (SigmaR - SigmaRᴴ) := by
      rw [sub_smul]; abel
    rw [h1, hz_diff]
  have h_id1 : G * (Kᴴ - K) * Gᴴ = G - Gᴴ := by
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc, hGK_adj, Matrix.mul_one,
      hGL, Matrix.one_mul]
  have h_mid : Complex.I • (Kᴴ - K) =
      broadeningOp SigmaL + broadeningOp SigmaR + ((2 * eta : ℝ) : ℂ) • SD := by
    rw [hK_diff, smul_add, smul_add, smul_smul]
    have hcoeff : Complex.I * (-((2 : ℂ) * Complex.I * (eta : ℂ))) = ((2 * eta : ℝ) : ℂ) := by
      push_cast
      calc
        Complex.I * -((2 : ℂ) * Complex.I * (eta : ℂ))
          = -(2 : ℂ) * (Complex.I * Complex.I) * (eta : ℂ) := by ring
        _ = -(2 : ℂ) * (-1 : ℂ) * (eta : ℂ) := by rw [Complex.I_mul_I]
        _ = (2 : ℂ) * (eta : ℂ) := by ring
    rw [hcoeff]
    unfold broadeningOp
    abel
  calc
    broadeningOp G = Complex.I • (G - Gᴴ) := rfl
    _ = Complex.I • (G * (Kᴴ - K) * Gᴴ) := by rw [h_id1]
    _ = G * (Complex.I • (Kᴴ - K)) * Gᴴ := by rw [Matrix.mul_smul, Matrix.smul_mul]
    _ = G * (broadeningOp SigmaL + broadeningOp SigmaR + ((2 * eta : ℝ) : ℂ) • SD) * Gᴴ := by
        rw [h_mid]

/-- N1 (g): Lossless generalized Ward spectral identity (`η = 0`):
`A = G (Γ_L + Γ_R) Gᴴ`. -/
theorem nonortho_ward_lossless
    (SD HD SigmaL SigmaR G : Matrix n n ℂ) (E : ℝ)
    (hSD : SDᴴ = SD) (hHD : HDᴴ = HD)
    (hGR : ((E : ℂ) • SD - HD - (SigmaL + SigmaR)) * G = 1)
    (hGL : G * ((E : ℂ) • SD - HD - (SigmaL + SigmaR)) = 1) :
    broadeningOp G = G * (broadeningOp SigmaL + broadeningOp SigmaR) * Gᴴ := by
  have h := nonortho_ward_spectral_identity SD HD SigmaL SigmaR G E 0 hSD hHD
    (by simpa using hGR) (by simpa using hGL)
  simpa using h

end SectionN1

/-! ## Section N2: 1D non-orthogonal Bloch overlap SPD & dispersion boundedness -/

section SectionN2

/-- 1D Bloch overlap matrix `S(k) = S00 + e^{ik} S01 + e^{-ik} S01ᴴ`. -/
noncomputable def blochOverlap1D {n : Type*} (S00 S01 : Matrix n n ℂ) (k : ℝ) : Matrix n n ℂ :=
  S00 + Complex.exp (Complex.I * (k : ℂ)) • S01 + Complex.exp (-(Complex.I * (k : ℂ))) • S01ᴴ

/-- N2 (a): The 1D Bloch overlap matrix `S(k)` is Hermitian whenever `S00` is Hermitian. -/
theorem blochOverlap1D_hermitian {n : Type*} (S00 S01 : Matrix n n ℂ) (k : ℝ)
    (hS00 : S00ᴴ = S00) :
    (blochOverlap1D S00 S01 k)ᴴ = blochOverlap1D S00 S01 k := by
  unfold blochOverlap1D
  rw [Matrix.conjTranspose_add, Matrix.conjTranspose_add, Matrix.conjTranspose_smul,
    Matrix.conjTranspose_smul, Matrix.conjTranspose_conjTranspose, hS00]
  have h1 : star (Complex.exp (Complex.I * (k : ℂ))) = Complex.exp (-(Complex.I * (k : ℂ))) := by
    rw [Complex.star_def, ← Complex.exp_conj]
    congr 1
    simp [map_mul, Complex.conj_I, Complex.conj_ofReal]
  have h2 : star (Complex.exp (-(Complex.I * (k : ℂ)))) = Complex.exp (Complex.I * (k : ℂ)) := by
    rw [Complex.star_def, ← Complex.exp_conj]
    congr 1
    simp [map_neg, map_mul, Complex.conj_I, Complex.conj_ofReal]
  rw [h1, h2]
  abel

/-- N2 (b): **Strict Positivity of the 1D Non-Orthogonal Bloch Overlap (`|s| < 1/2`).**
`1 - 2 |s| ≤ 1 + 2 s cos k` and `0 < 1 + 2 s cos k` for every `k ∈ ℝ`. -/
theorem nonortho1D_overlap_pos (s k : ℝ) (hs : |s| < 1 / 2) :
    1 - 2 * |s| ≤ 1 + 2 * s * Real.cos k ∧ 0 < 1 + 2 * s * Real.cos k := by
  have hcos : |s * Real.cos k| ≤ |s| := by
    rw [abs_mul]
    calc
      |s| * |Real.cos k| ≤ |s| * 1 :=
        mul_le_mul_of_nonneg_left (Real.abs_cos_le_one k) (abs_nonneg s)
      _ = |s| := mul_one _
  have hlo : -|s| ≤ s * Real.cos k := by
    linarith [neg_abs_le (s * Real.cos k)]
  constructor
  · linarith
  · linarith

/-- N2 (c): **Boundedness of the 1D Non-Orthogonal Band Dispersion (`|s| < 1/2`).**
`|(ε0 + 2 t cos k) / (1 + 2 s cos k)| ≤ (|ε0| + 2 |t|) / (1 - 2 |s|)` for all `k ∈ ℝ`. -/
theorem nonortho1D_dispersion_bounded (ε0 t s k : ℝ) (hs : |s| < 1 / 2) :
    |(ε0 + 2 * t * Real.cos k) / (1 + 2 * s * Real.cos k)| ≤
      (|ε0| + 2 * |t|) / (1 - 2 * |s|) := by
  rcases nonortho1D_overlap_pos s k hs with ⟨hden_ge, hden_pos⟩
  have hden_lo_pos : 0 < 1 - 2 * |s| := by linarith
  have hnum : |ε0 + 2 * t * Real.cos k| ≤ |ε0| + 2 * |t| := by
    have h1 : |ε0 + 2 * t * Real.cos k| ≤ |ε0| + |2 * t * Real.cos k| := abs_add_le _ _
    have h2 : |2 * t * Real.cos k| = 2 * |t| * |Real.cos k| := by
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have h3 : 2 * |t| * |Real.cos k| ≤ 2 * |t| := by
      calc
        2 * |t| * |Real.cos k| ≤ 2 * |t| * 1 :=
          mul_le_mul_of_nonneg_left (Real.abs_cos_le_one k) (by positivity)
        _ = 2 * |t| := mul_one _
    linarith
  rw [abs_div, abs_of_pos hden_pos]
  calc
    |ε0 + 2 * t * Real.cos k| / (1 + 2 * s * Real.cos k)
      ≤ (|ε0| + 2 * |t|) / (1 + 2 * s * Real.cos k) :=
        div_le_div_of_nonneg_right hnum (le_of_lt hden_pos)
    _ ≤ (|ε0| + 2 * |t|) / (1 - 2 * |s|) :=
        div_le_div_of_nonneg_left (by positivity) hden_lo_pos hden_ge

/-- N2 (d): Generalized 1D Bloch eigenvalue equivalence for `|s| < 1/2`. -/
theorem nonortho1D_generalized_eigen_iff (ε0 t s k E : ℝ) (hs : |s| < 1 / 2) :
    ε0 + 2 * t * Real.cos k = E * (1 + 2 * s * Real.cos k) ↔
      E = (ε0 + 2 * t * Real.cos k) / (1 + 2 * s * Real.cos k) := by
  have hne : 1 + 2 * s * Real.cos k ≠ 0 := ne_of_gt (nonortho1D_overlap_pos s k hs).2
  constructor
  · intro h
    rw [h, mul_div_cancel_right₀ E hne]
  · intro h
    rw [h, div_mul_cancel₀ _ hne]

end SectionN2

/-! ## Section N3: Collinear spin additivity, polarization bounds & TMR identities -/

section SectionN3

/-- Collinear spin total observable (`g_s = 1` per spin channel). -/
def spinTotal (up down : ℝ) : ℝ := up + down

/-- Collinear spin polarization `(up - down) / (up + down)`. -/
noncomputable def spinPolarization (up down : ℝ) : ℝ := (up - down) / (up + down)

/-- Optimistic (Jullière) tunnel magnetoresistance `(I_P - I_AP) / I_AP`. -/
noncomputable def tmrOptimistic (iP iAP : ℝ) : ℝ := (iP - iAP) / iAP

/-- Pessimistic tunnel magnetoresistance `(I_P - I_AP) / (I_P + I_AP)`. -/
noncomputable def tmrPessimistic (iP iAP : ℝ) : ℝ := (iP - iAP) / (iP + iAP)

/-- N3 (a): Non-magnetic reduction: identical spin channels reduce exactly to `g_s = 2`
with zero spin polarization. -/
theorem nonmagnetic_spin_reduction (x : ℝ) :
    spinTotal x x = 2 * x ∧ spinPolarization x x = 0 := by
  unfold spinTotal spinPolarization
  constructor
  · ring
  · simp

/-- N3 (b): Exact spin polarization bound `|P| ≤ 1` for non-negative channels (e.g. `T_↑, T_↓ ≥ 0`
or forward-bias currents `I_↑, I_↓ ≥ 0`). -/
theorem spinPolarization_abs_le_one_nonneg (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hne : a + b ≠ 0) :
    |spinPolarization a b| ≤ 1 := by
  unfold spinPolarization
  have hpos : 0 < a + b := lt_of_le_of_ne (add_nonneg ha hb) (Ne.symm hne)
  rw [abs_div, abs_of_pos hpos, div_le_one hpos, abs_le]
  constructor <;> linarith

/-- N3 (c): Exact spin polarization bound `|P| ≤ 1` for non-positive channels
(e.g. reverse-bias currents `I_↑, I_↓ ≤ 0` at equal temperature). -/
theorem spinPolarization_abs_le_one_nonpos (a b : ℝ) (ha : a ≤ 0) (hb : b ≤ 0)
    (hne : a + b ≠ 0) :
    |spinPolarization a b| ≤ 1 := by
  unfold spinPolarization
  have hneg : a + b < 0 := lt_of_le_of_ne (add_nonpos ha hb) hne
  have habs : |a + b| = -(a + b) := abs_of_neg hneg
  have hpos : 0 < -(a + b) := by linarith
  rw [abs_div, habs, div_le_one hpos, abs_le]
  constructor <;> linarith

/-- N3 (d): Exact half-metal limits: `P(a, 0) = +1` for `a ≠ 0`, `P(0, b) = -1` for `b ≠ 0`. -/
theorem spinPolarization_halfMetal (a b : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    spinPolarization a 0 = 1 ∧ spinPolarization 0 b = -1 := by
  unfold spinPolarization
  constructor
  · simp [div_self ha]
  · simp [neg_div, div_self hb]

/-- N3 (e): Exact bias-reversal parity of collinear spin observables:
when both channels are odd in `V`, `I_tot(-V) = -I_tot(V)` and `P_I(-V) = P_I(V)`. -/
theorem spin_bias_reversal_parity (a b : ℝ) :
    spinTotal (-a) (-b) = -spinTotal a b ∧
    spinPolarization (-a) (-b) = spinPolarization a b := by
  unfold spinTotal spinPolarization
  constructor
  · ring
  · have h1 : -a - -b = -(a - b) := by ring
    have h2 : -a + -b = -(a + b) := by ring
    rw [h1, h2, neg_div_neg_eq]

/-- N3 (f): Passivity / power dissipation non-negativity of collinear total current. -/
theorem spinTotal_power_nonneg (V iUp iDn : ℝ) (hUp : 0 ≤ V * iUp) (hDn : 0 ≤ V * iDn) :
    0 ≤ V * spinTotal iUp iDn := by
  unfold spinTotal
  rw [mul_add]
  exact add_nonneg hUp hDn

/-- N3 (g): Non-magnetic TMR vanishes identically when `I_P = I_AP`. -/
theorem tmr_nonmagnetic_zero (i : ℝ) :
    tmrOptimistic i i = 0 ∧ tmrPessimistic i i = 0 := by
  unfold tmrOptimistic tmrPessimistic
  simp

/-- N3 (h): **Exact Jullière Algebraic Identity** relating pessimistic and optimistic TMR:
`TMR_pess = TMR_opt / (2 + TMR_opt)` whenever `I_AP ≠ 0` and `I_P + I_AP ≠ 0`. -/
theorem tmr_pess_eq_opt_div (iP iAP : ℝ) (hAP : iAP ≠ 0) (hSum : iP + iAP ≠ 0) :
    tmrPessimistic iP iAP = tmrOptimistic iP iAP / (2 + tmrOptimistic iP iAP) := by
  unfold tmrPessimistic tmrOptimistic
  have hden : 2 + (iP - iAP) / iAP = (iP + iAP) / iAP := by
    field_simp [hAP]
    ring
  rw [hden, div_div_div_cancel_right₀ hAP]

/-- N3 (i): Positivity and strict boundedness `|TMR_pess| < 1` for positive `I_P, I_AP`. -/
theorem tmr_pos_and_bounded (iP iAP : ℝ) (hP : 0 < iP) (hAP : 0 < iAP) :
    |tmrPessimistic iP iAP| < 1 ∧
    (iAP < iP → 0 < tmrOptimistic iP iAP ∧ 0 < tmrPessimistic iP iAP) := by
  unfold tmrPessimistic tmrOptimistic
  have hsum : 0 < iP + iAP := add_pos hP hAP
  refine ⟨?_, ?_⟩
  · rw [abs_div, abs_of_pos hsum, div_lt_one hsum, abs_lt]
    constructor <;> linarith
  · intro hlt
    exact ⟨div_pos (by linarith) hAP, div_pos (by linarith) hsum⟩

end SectionN3

/-! ## Axiom Audits (`scripts/check_lean.sh`) -/

#print axioms congruence_broadening
#print axioms congruence_resolvent_eq
#print axioms congruence_green_inv
#print axioms congruence_caroli_transmission_invariant
#print axioms lowdin_orthonormal_reduction
#print axioms nonortho_ward_spectral_identity
#print axioms nonortho_ward_lossless
#print axioms blochOverlap1D_hermitian
#print axioms nonortho1D_overlap_pos
#print axioms nonortho1D_dispersion_bounded
#print axioms nonortho1D_generalized_eigen_iff
#print axioms nonmagnetic_spin_reduction
#print axioms spinPolarization_abs_le_one_nonneg
#print axioms spinPolarization_abs_le_one_nonpos
#print axioms spinPolarization_halfMetal
#print axioms spin_bias_reversal_parity
#print axioms spinTotal_power_nonneg
#print axioms tmr_nonmagnetic_zero
#print axioms tmr_pess_eq_opt_div
#print axioms tmr_pos_and_bounded

end BaandiMath.NegfNonOrthoSpin
