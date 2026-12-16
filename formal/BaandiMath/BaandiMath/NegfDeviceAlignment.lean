import Mathlib

/-!
# BAANDI Issue #222 (Phase 2b) — Formal Mathematical Verification of Separate-Supercell NEGF Alignment & Pristine Embedding

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 theoretical guarantees for
NEGF Phase 2b (`docs/research/negf-phase2b-design.md`, `docs/decisions/0072-negf-phase2-principal-layer-transport.md`),
mapped hypothesis-by-hypothesis to Rust in `docs/research/negf-phase2b-formal-map.md`:

* **A (Scalar shift spectral covariance & interlayer invariance).**
  For Hermitian `H` and real shift `ΔE`:
  - `H - ΔE I` is Hermitian, shifts every eigenpair `(λ, v) ↦ (λ - ΔE, v)` identically,
    preserves the retarded resolvent under simultaneous energy shift `z ↦ z - ΔE`, and
    leaves every off-diagonal / interlayer hopping block `H01` identically unchanged.

* **B (Exact Frobenius-optimal unique scalar energy alignment).**
  For any nonempty finite orbital space (`N = card n ≥ 1`) and any `H_dev, H_lead`:
  - The trace-averaged real scalar `ΔE* = (1/N) Re Tr(H_dev - H_lead)` satisfies the exact
    Pythagorean decomposition
    `‖H_dev - (H_lead + ΔE I)‖_F² = ‖H_dev - (H_lead + ΔE* I)‖_F² + N (ΔE - ΔE*)²`,
    hence is the **unique** global minimizer over `ΔE ∈ ℝ`, and recovers exact constant
    potential shifts `H_dev = H_lead + c I` with zero residual.
  - Across any normalized `k_perp` mesh (`w_q ≥ 0`, `∑ w_q = 1`), the weighted global scalar
    `ΔE_glob* = ∑_q w_q ΔE*(q)` uniquely minimizes the mesh-weighted squared Frobenius mismatch.

* **C (Unitary gauge covariance, Frobenius mismatch invariance & phase-twist sensitivity).**
  For any unitary `U` (`Uᴴ U = 1`, `U Uᴴ = 1`):
  - `Uᴴ (H - ΔE I) U = Uᴴ H U - ΔE I`, `Tr(Uᴴ M U) = Tr(M)`, `ΔE*` is strictly invariant,
    and both `H00` and `H01` Frobenius mismatch residuals are strictly invariant.
  - Conversely, a relative scalar phase twist `e^{iα}` applied to the outermost buffer layer
    leaves `H00` identically unchanged (`δ_00 = 0`), while perturbing `H01` by
    `|e^{-iα} - 1|² ‖H01‖_F² > 0` (proving formally why BOTH `H00` and `H01` must be audited).

* **D (Pristine block-tridiagonal embedding, Schur complement & Caroli invariance).**
  - From the retarded surface Dyson equation `(z I - H00 - Σ_L) g_L = I` with `Σ_L = H01ᴴ g_L H01`
    and `z = E + i η`: `g_Lᴴ (Γ_L + 2 η I) g_L = i (g_L - g_Lᴴ)`, giving the exact lossless
    (`η = 0`) identity `H01ᴴ g_Lᴴ Γ_L g_L H01 = Γ_L` (and explaining the exact `2 η`
    absorptive attenuation per layer at finite `η > 0`).
  - Explicit 2×2 block Schur-complement inverse proves that prepending a matched pristine
    principal layer leaves the reduced device Green function `G_rest` identically unchanged
    and preserves the lossless Caroli transmission `Tr[Γ_L G Γ_R Gᴴ]` identically (zero
    spurious interface reflection for any number of matched pristine buffer layers).

All theorems are proved with zero `sorry`, zero `admit`, and zero custom `axiom`
declarations, audited with `scripts/check_lean.sh`.
-/

namespace BaandiMath.NegfDeviceAlignment

open Matrix BigOperators

/-! ## Frobenius norm and trace primitives -/

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i,j} |A_{ij}|²`. -/
noncomputable def frobNormSq {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℂ) : ℝ :=
  ∑ i, ∑ j, Complex.normSq (A i j)

theorem frobNormSq_nonneg {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℂ) :
    0 ≤ frobNormSq A :=
  Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => Complex.normSq_nonneg _))

theorem frobNormSq_eq_re_trace {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℂ) :
    frobNormSq A = (Matrix.trace (Aᴴ * A)).re := by
  unfold frobNormSq Matrix.trace Matrix.diag
  rw [Complex.re_sum, Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Complex.re_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.ofReal_re]

theorem frobNormSq_eq_zero_iff {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℂ) :
    frobNormSq A = 0 ↔ A = 0 := by
  constructor
  · intro h
    unfold frobNormSq at h
    have hrow : ∀ i ∈ Finset.univ, (∑ j : n, Complex.normSq (A i j)) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
        Finset.sum_nonneg (fun j _ => Complex.normSq_nonneg _))).mp h
    ext i j
    have hij : Complex.normSq (A i j) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => Complex.normSq_nonneg _)).mp
        (hrow i (Finset.mem_univ i)) j (Finset.mem_univ j)
    exact Complex.normSq_eq_zero.mp hij
  · intro h
    subst h
    simp [frobNormSq]

theorem frobNormSq_smul {m n : Type*} [Fintype m] [Fintype n] (c : ℂ) (A : Matrix m n ℂ) :
    frobNormSq (c • A) = Complex.normSq c * frobNormSq A := by
  unfold frobNormSq
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  simp [Matrix.smul_apply, smul_eq_mul, map_mul]

/-! ## Section A: Scalar shift spectral covariance & interlayer invariance -/

section SectionA

variable {n α β : Type*} [Fintype n] [DecidableEq n]

/-- Uniform scalar energy shift `H - ΔE I`. -/
def scalarShift (H : Matrix n n ℂ) (dE : ℝ) : Matrix n n ℂ :=
  H - (dE : ℂ) • (1 : Matrix n n ℂ)

omit [Fintype n] in
/-- A1: A real scalar shift preserves Hermiticity. -/
theorem scalarShift_hermitian (H : Matrix n n ℂ) (dE : ℝ) (hH : Hᴴ = H) :
    (scalarShift H dE)ᴴ = scalarShift H dE := by
  unfold scalarShift
  rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_smul, Matrix.conjTranspose_one, hH,
    Complex.star_def, Complex.conj_ofReal]

/-- A2: Scalar shift covariance of eigenpairs:
`(H - ΔE I) v = (λ - ΔE) v ↔ H v = λ v`. -/
theorem scalarShift_eigenpair_iff (H : Matrix n n ℂ) (dE : ℝ) (lam : ℂ) (v : n → ℂ) :
    scalarShift H dE *ᵥ v = (lam - (dE : ℂ)) • v ↔ H *ᵥ v = lam • v := by
  unfold scalarShift
  rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, sub_smul]
  constructor
  · intro h
    have := congrArg (fun x => x + (dE : ℂ) • v) h
    simpa only [sub_add_cancel] using this
  · intro h
    rw [h]

omit [Fintype n] in
/-- A3: Retarded resolvent invariance under simultaneous shift `z ↦ z - ΔE`, `H ↦ H - ΔE I`. -/
theorem scalarShift_resolvent_eq (H : Matrix n n ℂ) (z : ℂ) (dE : ℝ) :
    (z - (dE : ℂ)) • (1 : Matrix n n ℂ) - scalarShift H dE = z • (1 : Matrix n n ℂ) - H := by
  unfold scalarShift
  rw [sub_smul]
  abel

/-- A4: Adding a uniform real scalar shift `ΔE I` to a block supercell Hamiltonian leaves
every off-diagonal interlayer block `H01` identically unchanged. -/
theorem block_scalarShift_leaves_offdiag_invariant [DecidableEq α] [DecidableEq β]
    (H00_A : Matrix α α ℂ) (H01 : Matrix α β ℂ) (H10 : Matrix β α ℂ) (H00_B : Matrix β β ℂ)
    (dE : ℝ) (a : α) (b : β) :
    (Matrix.fromBlocks H00_A H01 H10 H00_B + (dE : ℂ) • (1 : Matrix (α ⊕ β) (α ⊕ β) ℂ))
      (Sum.inl a) (Sum.inr b) = H01 a b := by
  simp [Matrix.fromBlocks_apply₁₂, Matrix.one_apply]

end SectionA

/-! ## Section B: Exact Frobenius-optimal unique scalar energy alignment -/

section SectionB

variable {n ι : Type*} [Fintype n] [DecidableEq n]

/-- Single real scalar alignment `ΔE* = (1 / N) Re Tr(H_dev - H_lead)`. -/
noncomputable def optimalScalarShift (H_dev H_lead : Matrix n n ℂ) : ℝ :=
  (Matrix.trace (H_dev - H_lead)).re / (Fintype.card n : ℝ)

private theorem normSq_sub_ofReal (w : ℂ) (δ : ℝ) :
    Complex.normSq (w - (δ : ℂ)) = Complex.normSq w - 2 * δ * w.re + δ ^ 2 := by
  simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.ofReal_re,
    Complex.ofReal_im, sub_zero]
  ring

/-- B1: **Exact Pythagorean Decomposition for Scalar Alignment.**
For any `H_dev, H_lead` on a nonempty orbital space (`N ≥ 1`) and any `ΔE ∈ ℝ`:
`‖H_dev - (H_lead + ΔE I)‖_F² = ‖H_dev - (H_lead + ΔE* I)‖_F² + N (ΔE - ΔE*)²`. -/
theorem frobNormSq_scalarShift_pythagorean [Nonempty n]
    (H_dev H_lead : Matrix n n ℂ) (dE : ℝ) :
    let dE_star := optimalScalarShift H_dev H_lead
    frobNormSq (H_dev - (H_lead + (dE : ℂ) • (1 : Matrix n n ℂ))) =
      frobNormSq (H_dev - (H_lead + (dE_star : ℂ) • (1 : Matrix n n ℂ))) +
      (Fintype.card n : ℝ) * (dE - dE_star) ^ 2 := by
  intro dE_star
  set R : Matrix n n ℂ := H_dev - (H_lead + (dE_star : ℂ) • (1 : Matrix n n ℂ))
  set δ : ℝ := dE - dE_star
  have hmat : H_dev - (H_lead + (dE : ℂ) • (1 : Matrix n n ℂ)) =
      R - (δ : ℂ) • (1 : Matrix n n ℂ) := by
    ext i j
    simp only [R, δ, Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
      Complex.ofReal_sub]
    ring
  rw [hmat]
  have hcard_ne : (Fintype.card n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt Fintype.card_pos)
  have htrR : ∑ i : n, (R i i).re = 0 := by
    have h1 : ∑ i : n, (R i i).re =
        (Matrix.trace (H_dev - H_lead)).re - (Fintype.card n : ℝ) * dE_star := by
      unfold Matrix.trace Matrix.diag
      rw [Complex.re_sum]
      have hcard : (Fintype.card n : ℝ) * dE_star = ∑ _i : n, dE_star := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [hcard, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      simp [R, Matrix.one_apply]
      ring
    rw [h1]
    dsimp [dE_star, optimalScalarShift]
    rw [mul_div_cancel₀ _ hcard_ne, sub_self]
  have hrow : ∀ i : n,
      (∑ j : n, Complex.normSq ((R - (δ : ℂ) • (1 : Matrix n n ℂ)) i j)) =
      (∑ j : n, Complex.normSq (R i j)) - 2 * δ * (R i i).re + δ ^ 2 := by
    intro i
    have hsplit : ∀ f : n → ℝ,
        (∑ j : n, f j) = f i + ∑ j ∈ Finset.univ.erase i, f j :=
      fun f => (Finset.add_sum_erase Finset.univ f (Finset.mem_univ i)).symm
    rw [hsplit (fun j => Complex.normSq ((R - (δ : ℂ) • (1 : Matrix n n ℂ)) i j)),
      hsplit (fun j => Complex.normSq (R i j))]
    have hoff : (∑ j ∈ Finset.univ.erase i,
        Complex.normSq ((R - (δ : ℂ) • (1 : Matrix n n ℂ)) i j)) =
        ∑ j ∈ Finset.univ.erase i, Complex.normSq (R i j) := by
      apply Finset.sum_congr rfl
      intro j hj
      have hne : i ≠ j := (Finset.mem_erase.mp hj).1.symm
      simp [Matrix.one_apply, hne]
    rw [hoff]
    have hdiag : (R - (δ : ℂ) • (1 : Matrix n n ℂ)) i i = R i i - (δ : ℂ) := by
      simp [Matrix.one_apply]
    rw [hdiag, normSq_sub_ofReal]
    ring
  unfold frobNormSq
  simp_rw [hrow, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, htrR,
    mul_zero, sub_zero, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- B2: `ΔE* = optimalScalarShift H_dev H_lead` is the **unique** global minimizer of
`‖H_dev - (H_lead + ΔE I)‖_F²` over all `ΔE ∈ ℝ`. -/
theorem optimalScalarShift_unique_minimizer [Nonempty n]
    (H_dev H_lead : Matrix n n ℂ) (dE : ℝ) :
    frobNormSq (H_dev - (H_lead + (optimalScalarShift H_dev H_lead : ℂ) • (1 : Matrix n n ℂ))) ≤
      frobNormSq (H_dev - (H_lead + (dE : ℂ) • (1 : Matrix n n ℂ))) ∧
    (frobNormSq (H_dev - (H_lead + (dE : ℂ) • (1 : Matrix n n ℂ))) =
        frobNormSq (H_dev - (H_lead + (optimalScalarShift H_dev H_lead : ℂ) • (1 : Matrix n n ℂ))) ↔
      dE = optimalScalarShift H_dev H_lead) := by
  have hpyth := frobNormSq_scalarShift_pythagorean H_dev H_lead dE
  dsimp only at hpyth
  have hcard_pos : (0 : ℝ) < (Fintype.card n : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  constructor
  · have hnonneg : 0 ≤ (Fintype.card n : ℝ) * (dE - optimalScalarShift H_dev H_lead) ^ 2 :=
      mul_nonneg (le_of_lt hcard_pos) (sq_nonneg _)
    linarith
  · constructor
    · intro heq
      have hzero : (Fintype.card n : ℝ) * (dE - optimalScalarShift H_dev H_lead) ^ 2 = 0 := by
        linarith
      have hsq : (dE - optimalScalarShift H_dev H_lead) ^ 2 = 0 :=
        (mul_eq_zero.mp hzero).resolve_left (ne_of_gt hcard_pos)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
    · intro heq
      rw [heq]

/-- B3: Exact recovery of a constant potential offset `H_dev = H_lead + c I`:
`optimalScalarShift` recovers `c` identically with zero Frobenius residual. -/
theorem optimalScalarShift_exact_recovery [Nonempty n]
    (H_lead : Matrix n n ℂ) (c : ℝ) :
    let H_dev := H_lead + (c : ℂ) • (1 : Matrix n n ℂ)
    optimalScalarShift H_dev H_lead = c ∧
    frobNormSq (H_dev - (H_lead + (optimalScalarShift H_dev H_lead : ℂ) • (1 : Matrix n n ℂ))) = 0 := by
  intro H_dev
  have hcard_ne : (Fintype.card n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt Fintype.card_pos)
  have hdiff : H_dev - H_lead = (c : ℂ) • (1 : Matrix n n ℂ) := by
    dsimp [H_dev]; abel
  have hopt : optimalScalarShift H_dev H_lead = c := by
    unfold optimalScalarShift
    rw [hdiff]
    unfold Matrix.trace Matrix.diag
    rw [Complex.re_sum]
    simp only [Matrix.smul_apply, Matrix.one_apply, ↓reduceIte, smul_eq_mul, mul_one,
      Complex.ofReal_re, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    exact mul_div_cancel_left₀ c hcard_ne
  refine ⟨hopt, ?_⟩
  rw [hopt]
  dsimp [H_dev]
  rw [sub_self]
  exact (frobNormSq_eq_zero_iff 0).mpr rfl

/-- B4: **Global `k_perp`-Mesh Pythagorean Optimality.**
Across any normalized transverse mesh (`∑_q w_q = 1`, `w_q ≥ 0`), the single global
`k_perp`-independent shift `ΔE_glob* = ∑_q w_q ΔE*(q)` uniquely minimizes the
`k_perp`-weighted squared Frobenius mismatch over all `ΔE ∈ ℝ`. -/
theorem kperp_weighted_optimalScalarShift_pythagorean [Fintype ι] [Nonempty n]
    (w : ι → ℝ) (H_dev H_lead : ι → Matrix n n ℂ)
    (hw_nonneg : ∀ q, 0 ≤ w q) (hw_sum : ∑ q, w q = 1) (dE : ℝ) :
    let dE_glob : ℝ := ∑ q, w q * optimalScalarShift (H_dev q) (H_lead q)
    (∑ q, w q * frobNormSq (H_dev q - (H_lead q + (dE : ℂ) • (1 : Matrix n n ℂ)))) =
      (∑ q, w q * frobNormSq (H_dev q - (H_lead q + (dE_glob : ℂ) • (1 : Matrix n n ℂ)))) +
      (Fintype.card n : ℝ) * (dE - dE_glob) ^ 2 := by
  intro dE_glob
  have h1 : ∀ x : ℝ,
      (∑ q, w q * frobNormSq (H_dev q - (H_lead q + (x : ℂ) • (1 : Matrix n n ℂ)))) =
      (∑ q, w q * frobNormSq (H_dev q - (H_lead q +
        (optimalScalarShift (H_dev q) (H_lead q) : ℂ) • (1 : Matrix n n ℂ)))) +
      (Fintype.card n : ℝ) * ∑ q, w q * (x - optimalScalarShift (H_dev q) (H_lead q)) ^ 2 := by
    intro x
    have hpt : ∀ q : ι,
        w q * frobNormSq (H_dev q - (H_lead q + (x : ℂ) • (1 : Matrix n n ℂ))) =
        w q * frobNormSq (H_dev q - (H_lead q +
          (optimalScalarShift (H_dev q) (H_lead q) : ℂ) • (1 : Matrix n n ℂ))) +
        (Fintype.card n : ℝ) * (w q * (x - optimalScalarShift (H_dev q) (H_lead q)) ^ 2) := by
      intro q
      have hp := frobNormSq_scalarShift_pythagorean (H_dev q) (H_lead q) x
      dsimp only at hp
      rw [hp]
      ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [h1 dE, h1 dE_glob]
  have hbias : ∀ x : ℝ,
      (∑ q, w q * (x - optimalScalarShift (H_dev q) (H_lead q)) ^ 2) =
      (∑ q, w q * (dE_glob - optimalScalarShift (H_dev q) (H_lead q)) ^ 2) + (x - dE_glob) ^ 2 := by
    intro x
    have hexp : ∀ q : ι,
        w q * (x - optimalScalarShift (H_dev q) (H_lead q)) ^ 2 =
        w q * (dE_glob - optimalScalarShift (H_dev q) (H_lead q)) ^ 2 +
        2 * (x - dE_glob) * (w q * dE_glob - w q * optimalScalarShift (H_dev q) (H_lead q)) +
        w q * (x - dE_glob) ^ 2 := by
      intro q; ring
    simp_rw [hexp]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib,
      ← Finset.sum_mul, ← Finset.sum_mul, hw_sum, one_mul, one_mul]
    have hzero : dE_glob - ∑ q, w q * optimalScalarShift (H_dev q) (H_lead q) = 0 := sub_self _
    rw [hzero, mul_zero, add_zero]
  have _ := hw_nonneg
  rw [hbias dE]
  ring

end SectionB

/-! ## Section C: Unitary gauge covariance, mismatch invariance & phase-twist sensitivity -/

section SectionC

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- C1: Unitary conjugation commutes with uniform scalar energy shifts:
`Uᴴ (H - ΔE I) U = Uᴴ H U - ΔE I`. -/
theorem unitary_conj_scalarShift (U H : Matrix n n ℂ) (dE : ℝ) (hU : Uᴴ * U = 1) :
    Uᴴ * scalarShift H dE * U = scalarShift (Uᴴ * H * U) dE := by
  unfold scalarShift
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hU]

/-- C2: Trace invariance under unitary similarity `Tr(Uᴴ M U) = Tr(M)`. -/
theorem unitary_conj_trace (U M : Matrix n n ℂ) (hU : U * Uᴴ = 1) :
    Matrix.trace (Uᴴ * M * U) = Matrix.trace M := by
  rw [Matrix.trace_mul_comm (Uᴴ * M) U, ← Matrix.mul_assoc, hU, Matrix.one_mul]

/-- C3: The Frobenius-optimal scalar alignment `ΔE*` is strictly invariant under common
unitary basis rotations `U` (`U Uᴴ = 1`). -/
theorem optimalScalarShift_unitary_invariant (U H_dev H_lead : Matrix n n ℂ)
    (hU : U * Uᴴ = 1) :
    optimalScalarShift (Uᴴ * H_dev * U) (Uᴴ * H_lead * U) = optimalScalarShift H_dev H_lead := by
  unfold optimalScalarShift
  have hsub : Uᴴ * H_dev * U - Uᴴ * H_lead * U = Uᴴ * (H_dev - H_lead) * U := by
    rw [Matrix.mul_sub, Matrix.sub_mul]
  rw [hsub, unitary_conj_trace U (H_dev - H_lead) hU]

/-- C4: Exact unitary invariance of the squared Frobenius norm `‖Uᴴ A U‖_F² = ‖A‖_F²`. -/
theorem frobNormSq_unitary_conj_invariant (U A : Matrix n n ℂ)
    (hU_left : Uᴴ * U = 1) (hU_right : U * Uᴴ = 1) :
    frobNormSq (Uᴴ * A * U) = frobNormSq A := by
  rw [frobNormSq_eq_re_trace, frobNormSq_eq_re_trace]
  have hprod : (Uᴴ * A * U)ᴴ * (Uᴴ * A * U) = Uᴴ * (Aᴴ * A) * U := by
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    calc
      Uᴴ * (Aᴴ * U) * (Uᴴ * A * U)
        = Uᴴ * Aᴴ * (U * Uᴴ) * A * U := by simp only [Matrix.mul_assoc]
      _ = Uᴴ * (Aᴴ * A) * U := by rw [hU_right, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  have _ := hU_left
  rw [hprod, unitary_conj_trace U (Aᴴ * A) hU_right]

/-- C5: **Unitary Gauge Invariance of BOTH `H00` and `H01` Interface Residuals.** -/
theorem interface_residuals_unitary_invariant (U H00_dev H00_lead H01_dev H01_lead : Matrix n n ℂ)
    (dE : ℝ) (hU_left : Uᴴ * U = 1) (hU_right : U * Uᴴ = 1) :
    frobNormSq (Uᴴ * H00_dev * U - (Uᴴ * H00_lead * U + (dE : ℂ) • (1 : Matrix n n ℂ))) =
      frobNormSq (H00_dev - (H00_lead + (dE : ℂ) • (1 : Matrix n n ℂ))) ∧
    frobNormSq (Uᴴ * H01_dev * U - Uᴴ * H01_lead * U) =
      frobNormSq (H01_dev - H01_lead) := by
  constructor
  · have h00 : Uᴴ * H00_dev * U - (Uᴴ * H00_lead * U + (dE : ℂ) • (1 : Matrix n n ℂ)) =
        Uᴴ * (H00_dev - (H00_lead + (dE : ℂ) • (1 : Matrix n n ℂ))) * U := by
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add, Matrix.add_mul,
        Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hU_left]
    rw [h00, frobNormSq_unitary_conj_invariant U _ hU_left hU_right]
  · have h01 : Uᴴ * H01_dev * U - Uᴴ * H01_lead * U = Uᴴ * (H01_dev - H01_lead) * U := by
      rw [Matrix.mul_sub, Matrix.sub_mul]
    rw [h01, frobNormSq_unitary_conj_invariant U _ hU_left hU_right]

/-- C6: **Why Checking `H00` Alone Is Insufficient (Relative Layer Phase-Twist Sensitivity).**
A relative phase `e^{iα} I` on the outermost buffer layer leaves `H00` identically unchanged
(`δ_00 = 0`), while perturbing `H01` by `|e^{-iα} - 1|² ‖H01‖_F²` (strictly positive whenever
`H01 ≠ 0` and `e^{-iα} ≠ 1`). -/
theorem relative_phase_twist_h00_blind_h01_detects (H00 H01 : Matrix n n ℂ) (α : ℝ) :
    let ph : ℂ := Complex.exp (Complex.I * (α : ℂ))
    let phConj : ℂ := Complex.exp (-Complex.I * (α : ℂ))
    (phConj • (1 : Matrix n n ℂ)) * H00 * (ph • (1 : Matrix n n ℂ)) = H00 ∧
    frobNormSq (phConj • H01 - H01) = Complex.normSq (phConj - 1) * frobNormSq H01 ∧
    (H01 ≠ 0 → phConj ≠ 1 → 0 < frobNormSq (phConj • H01 - H01)) := by
  intro ph phConj
  have hph_mul : phConj * ph = 1 := by
    dsimp [ph, phConj]
    rw [← Complex.exp_add]
    have h0 : -Complex.I * (α : ℂ) + Complex.I * (α : ℂ) = 0 := by ring
    rw [h0, Complex.exp_zero]
  have h00_eq : (phConj • (1 : Matrix n n ℂ)) * H00 * (ph • (1 : Matrix n n ℂ)) = H00 := by
    rw [Matrix.smul_mul, Matrix.one_mul, Matrix.mul_smul, Matrix.mul_one, smul_smul,
      mul_comm ph phConj, hph_mul, one_smul]
  have h01_eq : frobNormSq (phConj • H01 - H01) = Complex.normSq (phConj - 1) * frobNormSq H01 := by
    have hfac : phConj • H01 - H01 = (phConj - 1) • H01 := by rw [sub_smul, one_smul]
    rw [hfac, frobNormSq_smul]
  refine ⟨h00_eq, h01_eq, ?_⟩
  intro hH01 hne1
  rw [h01_eq]
  have h1 : 0 < Complex.normSq (phConj - 1) := Complex.normSq_pos.mpr (sub_ne_zero.mpr hne1)
  have h2 : 0 < frobNormSq H01 :=
    lt_of_le_of_ne (frobNormSq_nonneg H01) (Ne.symm (mt (frobNormSq_eq_zero_iff H01).mp hH01))
  exact mul_pos h1 h2

end SectionC

/-! ## Section D: Pristine block-tridiagonal embedding, Schur complement & Caroli invariance -/

section SectionD

variable {n m : Type*} [Fintype n] [Fintype m] [DecidableEq n] [DecidableEq m]

/-- Broadening operator `Γ = i (Σ - Σᴴ)`. -/
def broadeningOp (Sigma : Matrix n n ℂ) : Matrix n n ℂ :=
  Complex.I • (Sigma - Sigmaᴴ)

/-- D1: **Exact Surface-Dyson Broadening Identity (at arbitrary `η ∈ ℝ`).**
For Hermitian `H00`, `z = E + i η`, `Σ_L = H01ᴴ g_L H01`, `Γ_L = i (Σ_L - Σ_Lᴴ)`, and
retarded surface Green function solving `(z I - H00 - Σ_L) g_L = I = g_L (z I - H00 - Σ_L)`:
`g_Lᴴ (Γ_L + 2 η I) g_L = i (g_L - g_Lᴴ)` and
`H01ᴴ g_Lᴴ (Γ_L + 2 η I) g_L H01 = Γ_L`.
At `η = 0` (lossless limit), `H01ᴴ g_Lᴴ Γ_L g_L H01 = Γ_L` identically! -/
theorem surface_dyson_broadening_identity
    (H00 H01 gL : Matrix n n ℂ) (E eta : ℝ)
    (hH00 : H00ᴴ = H00)
    (hDysonR : (((E : ℂ) + Complex.I * (eta : ℂ)) • (1 : Matrix n n ℂ) -
        H00 - H01ᴴ * gL * H01) * gL = 1)
    (hDysonL : gL * (((E : ℂ) + Complex.I * (eta : ℂ)) • (1 : Matrix n n ℂ) -
        H00 - H01ᴴ * gL * H01) = 1) :
    let SigmaL := H01ᴴ * gL * H01
    let GammaL := broadeningOp SigmaL
    gLᴴ * (GammaL + ((2 * eta : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * gL = Complex.I • (gL - gLᴴ) ∧
    H01ᴴ * gLᴴ * (GammaL + ((2 * eta : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * gL * H01 = GammaL := by
  intro SigmaL GammaL
  set z : ℂ := (E : ℂ) + Complex.I * (eta : ℂ)
  set A : Matrix n n ℂ := z • (1 : Matrix n n ℂ) - H00 - SigmaL
  have hAG : A * gL = 1 := hDysonR
  have hGA : gL * A = 1 := hDysonL
  have hGA_adj : Aᴴ * gLᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hGA, Matrix.conjTranspose_one]
  have hAG_adj : gLᴴ * Aᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hAG, Matrix.conjTranspose_one]
  have hz_diff : star z - z = -((2 : ℂ) * Complex.I * (eta : ℂ)) := by
    dsimp [z]
    simp [map_add, map_mul, Complex.conj_ofReal, Complex.conj_I]
    ring
  have hA_diff : Aᴴ - A = (-((2 : ℂ) * Complex.I * (eta : ℂ))) • (1 : Matrix n n ℂ) + (SigmaL - SigmaLᴴ) := by
    dsimp [A]
    rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_sub, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_one, hH00]
    have h1 : star z • (1 : Matrix n n ℂ) - H00 - SigmaLᴴ - (z • (1 : Matrix n n ℂ) - H00 - SigmaL) =
        (star z - z) • (1 : Matrix n n ℂ) + (SigmaL - SigmaLᴴ) := by
      rw [sub_smul]; abel
    rw [h1, hz_diff]
  have h_id1 : gLᴴ * (Aᴴ - A) * gL = gL - gLᴴ := by
    rw [Matrix.mul_sub, Matrix.sub_mul, hAG_adj, Matrix.one_mul, Matrix.mul_assoc, hAG,
      Matrix.mul_one]
  have h_mid : Complex.I • (Aᴴ - A) = GammaL + ((2 * eta : ℝ) : ℂ) • (1 : Matrix n n ℂ) := by
    rw [hA_diff, smul_add, smul_smul]
    have hcoeff : Complex.I * (-((2 : ℂ) * Complex.I * (eta : ℂ))) = ((2 * eta : ℝ) : ℂ) := by
      push_cast
      calc
        Complex.I * -((2 : ℂ) * Complex.I * (eta : ℂ))
          = -(2 : ℂ) * (Complex.I * Complex.I) * (eta : ℂ) := by ring
        _ = -(2 : ℂ) * (-1 : ℂ) * (eta : ℂ) := by rw [Complex.I_mul_I]
        _ = (2 : ℂ) * (eta : ℂ) := by ring
    rw [hcoeff]
    dsimp [GammaL, broadeningOp]
    abel
  have hmain : gLᴴ * (GammaL + ((2 * eta : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * gL =
      Complex.I • (gL - gLᴴ) := by
    rw [← h_mid, Matrix.mul_smul, Matrix.smul_mul, h_id1]
  refine ⟨hmain, ?_⟩
  calc
    H01ᴴ * gLᴴ * (GammaL + ((2 * eta : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * gL * H01
      = H01ᴴ * (gLᴴ * (GammaL + ((2 * eta : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * gL) * H01 := by
          simp only [Matrix.mul_assoc]
    _ = H01ᴴ * (Complex.I • (gL - gLᴴ)) * H01 := by rw [hmain]
    _ = Complex.I • (H01ᴴ * gL * H01 - H01ᴴ * gLᴴ * H01) := by
          rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul]
    _ = GammaL := by
          dsimp [GammaL, broadeningOp, SigmaL]
          have hSigH : (H01ᴴ * gL * H01)ᴴ = H01ᴴ * gLᴴ * H01 := by
            rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
              Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
          rw [hSigH]

/-- D2: **Exact 2×2 Block Schur-Complement Inverse for Prepending a Matched Pristine Buffer Layer.**
Given `K = [[A_outer, -V], [-Vᴴ, K_rest]]` with `A_outer⁻¹ = gL` and reduced Schur complement
`(K_rest - Vᴴ gL V)⁻¹ = G_rest`, the full inverse `G_full` has `(rest, rest)` block `G_rest`
and `(outer, rest)` block `gL V G_rest` identically. -/
theorem block_schur_inverse_pristine_buffer
    (A_outer gL : Matrix n n ℂ) (V : Matrix n m ℂ) (K_rest G_rest : Matrix m m ℂ)
    (hAL : gL * A_outer = 1) (hAR : A_outer * gL = 1)
    (hSL : G_rest * (K_rest - Vᴴ * gL * V) = 1)
    (hSR : (K_rest - Vᴴ * gL * V) * G_rest = 1) :
    let K := Matrix.fromBlocks A_outer (-V) (-Vᴴ) K_rest
    let G_full := Matrix.fromBlocks (gL + gL * V * G_rest * Vᴴ * gL) (gL * V * G_rest)
      (G_rest * Vᴴ * gL) G_rest
    K * G_full = 1 ∧ G_full * K = 1 := by
  intro K G_full
  have h1_blocks : (1 : Matrix (n ⊕ m) (n ⊕ m) ℂ) = Matrix.fromBlocks 1 0 0 1 :=
    Matrix.fromBlocks_one.symm
  constructor
  · dsimp [K, G_full]
    rw [Matrix.fromBlocks_multiply, h1_blocks]
    congr 1
    · -- (1,1) block: A_outer * (gL + gL V G_rest Vᴴ gL) + (-V) * (G_rest Vᴴ gL) = 1
      calc
        A_outer * (gL + gL * V * G_rest * Vᴴ * gL) + -V * (G_rest * Vᴴ * gL)
          = A_outer * gL + (A_outer * gL) * V * G_rest * Vᴴ * gL - V * G_rest * Vᴴ * gL := by
              rw [Matrix.mul_add, Matrix.neg_mul]; simp only [Matrix.mul_assoc]; abel
        _ = 1 := by rw [hAR, Matrix.one_mul]; abel
    · -- (1,2) block: A_outer * (gL V G_rest) + (-V) * G_rest = 0
      calc
        A_outer * (gL * V * G_rest) + -V * G_rest
          = (A_outer * gL) * V * G_rest - V * G_rest := by
              rw [Matrix.neg_mul]; simp only [Matrix.mul_assoc]; abel
        _ = 0 := by rw [hAR, Matrix.one_mul, sub_self]
    · -- (2,1) block: (-Vᴴ) * (gL + gL V G_rest Vᴴ gL) + K_rest * (G_rest Vᴴ gL) = 0
      calc
        -Vᴴ * (gL + gL * V * G_rest * Vᴴ * gL) + K_rest * (G_rest * Vᴴ * gL)
          = -(Vᴴ * gL) + ((K_rest - Vᴴ * gL * V) * G_rest) * Vᴴ * gL := by
              rw [Matrix.neg_mul, Matrix.mul_add, neg_add, Matrix.sub_mul, Matrix.sub_mul,
                Matrix.sub_mul]
              simp only [Matrix.mul_assoc]
              abel
        _ = 0 := by rw [hSR, Matrix.one_mul, neg_add_cancel]
    · -- (2,2) block: (-Vᴴ) * (gL V G_rest) + K_rest * G_rest = 1
      calc
        -Vᴴ * (gL * V * G_rest) + K_rest * G_rest
          = (K_rest - Vᴴ * gL * V) * G_rest := by
              rw [Matrix.neg_mul, Matrix.sub_mul]; simp only [Matrix.mul_assoc]; abel
        _ = 1 := hSR
  · dsimp [K, G_full]
    rw [Matrix.fromBlocks_multiply, h1_blocks]
    congr 1
    · -- (1,1) block
      calc
        (gL + gL * V * G_rest * Vᴴ * gL) * A_outer + gL * V * G_rest * -Vᴴ
          = gL * A_outer + gL * V * G_rest * Vᴴ * (gL * A_outer) - gL * V * G_rest * Vᴴ := by
              rw [Matrix.add_mul, Matrix.mul_neg]; simp only [Matrix.mul_assoc]; abel
        _ = 1 := by rw [hAL, Matrix.mul_one]; abel
    · -- (1,2) block
      calc
        (gL + gL * V * G_rest * Vᴴ * gL) * -V + gL * V * G_rest * K_rest
          = -(gL * V) + gL * V * (G_rest * (K_rest - Vᴴ * gL * V)) := by
              simp only [Matrix.add_mul, Matrix.mul_neg, Matrix.mul_sub, Matrix.mul_assoc]
              abel
        _ = 0 := by rw [hSL, Matrix.mul_one, neg_add_cancel]
    · -- (2,1) block
      calc
        G_rest * Vᴴ * gL * A_outer + G_rest * -Vᴴ
          = G_rest * Vᴴ * (gL * A_outer) - G_rest * Vᴴ := by
              rw [Matrix.mul_neg]; simp only [Matrix.mul_assoc]; abel
        _ = 0 := by rw [hAL, Matrix.mul_one, sub_self]
    · -- (2,2) block
      calc
        G_rest * Vᴴ * gL * -V + G_rest * K_rest
          = G_rest * (K_rest - Vᴴ * gL * V) := by
              rw [Matrix.mul_neg, Matrix.mul_sub]; simp only [Matrix.mul_assoc]; abel
        _ = 1 := hSL

/-- D3: **Exact Pristine Buffer Caroli Transmission Invariance (Zero Spurious Reflection).**
In the lossless limit (`η = 0`, `z = E`), prepending a matched pristine principal layer
leaves the Caroli trace `Tr[Γ_L G Γ_R Gᴴ]` identically equal to the reduced system's
Caroli trace `Tr[Γ_{L,inner} G_rest Γ_R G_restᴴ]` with `Γ_{L,inner} = i (Vᴴ g_L V - (Vᴴ g_L V)ᴴ)`.
By induction, ANY matched `L`-PL pristine supercell has zero spurious interface reflection! -/
theorem pristine_buffer_caroli_transmission_invariant
    (H00 H01 gL : Matrix n n ℂ) (V : Matrix n m ℂ) (G_rest GammaR : Matrix m m ℂ) (E : ℝ)
    (hH00 : H00ᴴ = H00)
    (hDysonR : (((E : ℂ) + Complex.I * (0 : ℝ)) • (1 : Matrix n n ℂ) -
        H00 - H01ᴴ * gL * H01) * gL = 1)
    (hDysonL : gL * (((E : ℂ) + Complex.I * (0 : ℝ)) • (1 : Matrix n n ℂ) -
        H00 - H01ᴴ * gL * H01) = 1) :
    let GammaL := broadeningOp (H01ᴴ * gL * H01)
    let GammaL_inner := broadeningOp (Vᴴ * gL * V)
    let G_full := Matrix.fromBlocks (gL + gL * V * G_rest * Vᴴ * gL) (gL * V * G_rest)
      (G_rest * Vᴴ * gL) G_rest
    let GammaL_full : Matrix (n ⊕ m) (n ⊕ m) ℂ := Matrix.fromBlocks GammaL 0 0 0
    let GammaR_full : Matrix (n ⊕ m) (n ⊕ m) ℂ := Matrix.fromBlocks 0 0 0 GammaR
    Matrix.trace (GammaL_full * G_full * GammaR_full * G_fullᴴ) =
      Matrix.trace (GammaL_inner * G_rest * GammaR * G_restᴴ) := by
  intro GammaL GammaL_inner G_full GammaL_full GammaR_full
  have hbroad := (surface_dyson_broadening_identity H00 H01 gL E 0 hH00 hDysonR hDysonL).1
  simp only [mul_zero, Complex.ofReal_zero, zero_smul, add_zero] at hbroad
  have hGamma_prop : Vᴴ * gLᴴ * GammaL * gL * V = GammaL_inner := by
    calc
      Vᴴ * gLᴴ * GammaL * gL * V
        = Vᴴ * (gLᴴ * GammaL * gL) * V := by simp only [Matrix.mul_assoc]
      _ = Vᴴ * (Complex.I • (gL - gLᴴ)) * V := by rw [hbroad]
      _ = Complex.I • (Vᴴ * gL * V - Vᴴ * gLᴴ * V) := by
            rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul]
      _ = GammaL_inner := by
            dsimp [GammaL_inner, broadeningOp]
            have hVH : (Vᴴ * gL * V)ᴴ = Vᴴ * gLᴴ * V := by
              rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
                Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
            rw [hVH]
  have hprod : GammaL_full * G_full * GammaR_full * G_fullᴴ =
      Matrix.fromBlocks (GammaL * (gL * V * G_rest) * GammaR * (gL * V * G_rest)ᴴ)
        (GammaL * (gL * V * G_rest) * GammaR * G_restᴴ) 0 0 := by
    dsimp [GammaL_full, GammaR_full, G_full]
    rw [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply, Matrix.fromBlocks_multiply,
      Matrix.fromBlocks_multiply]
    simp only [Matrix.zero_mul, Matrix.mul_zero, add_zero, zero_add]
  have htr_blocks :
      Matrix.trace (Matrix.fromBlocks
        (GammaL * (gL * V * G_rest) * GammaR * (gL * V * G_rest)ᴴ)
        (GammaL * (gL * V * G_rest) * GammaR * G_restᴴ)
        (0 : Matrix m n ℂ) (0 : Matrix m m ℂ)) =
      Matrix.trace (GammaL * (gL * V * G_rest) * GammaR * (gL * V * G_rest)ᴴ) := by
    unfold Matrix.trace Matrix.diag
    rw [Fintype.sum_sum_type]
    simp [Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₂₂]
  rw [hprod, htr_blocks]
  -- Cycle `(gL * V * G_rest)ᴴ = G_restᴴ * Vᴴ * gLᴴ` to the front using `trace_mul_cycle`
  have hconj : (gL * V * G_rest)ᴴ = G_restᴴ * Vᴴ * gLᴴ := by
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [hconj]
  calc
    Matrix.trace (GammaL * (gL * V * G_rest) * GammaR * (G_restᴴ * Vᴴ * gLᴴ))
      = Matrix.trace ((GammaL * (gL * V * G_rest) * GammaR * G_restᴴ) * (Vᴴ * gLᴴ)) := by
          simp only [Matrix.mul_assoc]
    _ = Matrix.trace ((Vᴴ * gLᴴ) * (GammaL * (gL * V * G_rest) * GammaR * G_restᴴ)) := by
          rw [Matrix.trace_mul_comm]
    _ = Matrix.trace ((Vᴴ * gLᴴ * GammaL * gL * V) * G_rest * GammaR * G_restᴴ) := by
          simp only [Matrix.mul_assoc]
    _ = Matrix.trace (GammaL_inner * G_rest * GammaR * G_restᴴ) := by
          rw [hGamma_prop]

end SectionD

/-! ## Axiom Audits (`scripts/check_lean.sh`) -/

#print axioms frobNormSq_eq_re_trace
#print axioms frobNormSq_eq_zero_iff
#print axioms scalarShift_hermitian
#print axioms scalarShift_eigenpair_iff
#print axioms scalarShift_resolvent_eq
#print axioms block_scalarShift_leaves_offdiag_invariant
#print axioms frobNormSq_scalarShift_pythagorean
#print axioms optimalScalarShift_unique_minimizer
#print axioms optimalScalarShift_exact_recovery
#print axioms kperp_weighted_optimalScalarShift_pythagorean
#print axioms unitary_conj_scalarShift
#print axioms unitary_conj_trace
#print axioms optimalScalarShift_unitary_invariant
#print axioms frobNormSq_unitary_conj_invariant
#print axioms interface_residuals_unitary_invariant
#print axioms relative_phase_twist_h00_blind_h01_detects
#print axioms surface_dyson_broadening_identity
#print axioms block_schur_inverse_pristine_buffer
#print axioms pristine_buffer_caroli_transmission_invariant

end BaandiMath.NegfDeviceAlignment
