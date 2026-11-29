import Mathlib

/-!
# BAANDI R4B-CRPA — constraint weights and operator order (design section 8)

Level-1 statements behind the cRPA constraint and the Loewner-order gates of
`docs/roadmap/crpa-r4-design.md` (section 8 items 1-4), mapped to Rust in
`docs/research/crpa-formal-verification-map.md`:

1. Subspace weights `p_r = ∑_i |U r i|^2` are non-negative, sum to the number
   of orbitals for orthonormal columns, and the weighted constraint factor
   `1 - p_a p_b` lies in `[0, 1]` whenever the weights do.
2. Projector invariance: `p` depends on `U Uᴴ` only, hence is unchanged by
   `U ↦ U Q` with `Q Qᴴ = 1`.
3. Isolated manifold: with weights in `{0, 1}` the weighted factor equals the
   band-exclusion factor.
4. Operator order, scalar core and congruence: `x ≤ 0 ⇒ 1/(1-x) ≤ 1`,
   `x_f ≤ x_r ≤ 0 ⇒ 1/(1-x_f) ≤ 1/(1-x_r)` (the eigenvalue form of
   `(1 - X)^-1`: the more strongly screened full response gives the smaller
   interaction, `U_full ≤ U_r ≤ V`), and quadratic-form order is preserved by the congruence
   `Sᵀ (·) S` (the map `W ↦ M^H v^1/2 W v^1/2 M` of the tensor).

The row bound `p_r ≤ 1` is stated from the projector diagonal inequality
`p_r^2 ≤ p_r` (`P = U Uᴴ` Hermitian idempotent: `P_rr = ∑_s |P_rs|^2 ≥
P_rr^2`); the Rust handoff enforces it numerically (map, item 1).

Status: written 2026-11-29 on the Mac without a Lean toolchain; to be
built and audited with `scripts/check_lean.sh` on dev08 before any claim.
-/

namespace BaandiMath.Crpa

open Matrix BigOperators

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Subspace weight `p_r = ∑_i |U r i|^2` of band `r`. -/
noncomputable def weight (U : Matrix m n ℂ) (r : m) : ℝ :=
  ∑ i, Complex.normSq (U r i)

theorem weight_nonneg (U : Matrix m n ℂ) (r : m) : 0 ≤ weight U r :=
  Finset.sum_nonneg (fun i _ => Complex.normSq_nonneg _)

/-- Item 1 (sum rule): unit columns give `∑_r p_r = N_orb`. -/
theorem weight_sum (U : Matrix m n ℂ)
    (hcol : ∀ i, ∑ r, Complex.normSq (U r i) = 1) :
    ∑ r, weight U r = Fintype.card n := by
  unfold weight
  rw [Finset.sum_comm]
  simp [hcol]

/-- Item 1 (row bound, scalar core): `p^2 ≤ p` puts `p` in `[0, 1]`. -/
theorem unit_interval_of_sq_le {p : ℝ} (h : p ^ 2 ≤ p) : 0 ≤ p ∧ p ≤ 1 := by
  constructor
  · nlinarith [sq_nonneg p]
  · nlinarith [sq_nonneg (p - 1)]

/-- Item 1 (constraint factor): weights in `[0, 1]` give `1 - p_a p_b ∈ [0, 1]`. -/
theorem constraint_bounds {pa pb : ℝ} (ha0 : 0 ≤ pa) (ha1 : pa ≤ 1)
    (hb0 : 0 ≤ pb) (hb1 : pb ≤ 1) : 0 ≤ 1 - pa * pb ∧ 1 - pa * pb ≤ 1 := by
  constructor
  · nlinarith [mul_le_one₀ ha1 hb0 hb1]
  · nlinarith [mul_nonneg ha0 hb0]

/-- Item 2: the weight is the diagonal of the projector `U Uᴴ`. -/
theorem weight_eq_projector_diag (U : Matrix m n ℂ) (r : m) :
    (weight U r : ℂ) = (U * Uᴴ) r r := by
  simp only [weight, Matrix.mul_apply, Matrix.conjTranspose_apply, Complex.ofReal_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Complex.star_def, Complex.mul_conj]

/-- Item 2: `U ↦ U Q` with `Q Qᴴ = 1` leaves the projector unchanged. -/
theorem projector_invariant (U : Matrix m n ℂ) (Q : Matrix n n ℂ) (hQ : Q * Qᴴ = 1) :
    (U * Q) * (U * Q)ᴴ = U * Uᴴ := by
  rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Q, hQ, Matrix.one_mul]

/-- Item 2: hence the weights (and every constraint factor) are invariant. -/
theorem weight_invariant (U : Matrix m n ℂ) (Q : Matrix n n ℂ) (hQ : Q * Qᴴ = 1) (r : m) :
    weight (U * Q) r = weight U r := by
  have h := weight_eq_projector_diag (U * Q) r
  rw [projector_invariant U Q hQ, ← weight_eq_projector_diag U r] at h
  exact_mod_cast h

/-- Item 3: on an isolated manifold (weights 0 or 1) the weighted factor is
the band-exclusion factor. -/
theorem isolated_weighted_eq_band {pa pb : ℝ} (ha : pa = 0 ∨ pa = 1) (hb : pb = 0 ∨ pb = 1) :
    1 - pa * pb = if pa = 1 ∧ pb = 1 then 0 else 1 := by
  rcases ha with ha | ha <;> rcases hb with hb | hb <;> subst ha <;> subst hb <;> norm_num

/-- Item 4 (eigenvalue form): `x ≤ 0` gives `1 / (1 - x) ≤ 1` (screening
never exceeds the bare interaction). -/
theorem screened_le_bare {x : ℝ} (hx : x ≤ 0) : 1 / (1 - x) ≤ 1 := by
  rw [div_le_one (by linarith)]
  linarith

/-- Item 4 (eigenvalue form): more screening, smaller interaction. With
`x_f ≤ x_r ≤ 0` (`x_f`: eigenvalue of the full `X = v^1/2 chi0 v^1/2`, `x_r`:
of the constrained one, `chi0_full ≤ chi0_r ≤ 0`), the full screened value
`1/(1 - x_f)` is at most the constrained one `1/(1 - x_r)` (Rust order
`V ≥ U_r ≥ U_full`). Proof: `0 < 1 - x_r ≤ 1 - x_f` and `1/·` is antitone on
the positive reals (`one_div_le_one_div_of_le : 0 < a → a ≤ b → 1/b ≤ 1/a`
with `a = 1 - x_r`, `b = 1 - x_f`). The earlier statement had the conclusion
reversed (false: `x_f = -1`, `x_r = 0` gives `1 ≤ 1/2`). -/
theorem screening_antitone {xf xr : ℝ} (h1 : xf ≤ xr) (h2 : xr ≤ 0) :
    1 / (1 - xf) ≤ 1 / (1 - xr) :=
  one_div_le_one_div_of_le (show (0 : ℝ) < 1 - xr by linarith)
    (show 1 - xr ≤ 1 - xf by linarith)

/-- Item 4 (congruence): quadratic-form order is preserved by `Sᵀ (·) S`. -/
theorem congruence_le (A B : Matrix m m ℝ) (S : Matrix m n ℝ)
    (h : ∀ v : m → ℝ, v ⬝ᵥ (A *ᵥ v) ≤ v ⬝ᵥ (B *ᵥ v)) :
    ∀ w : n → ℝ, w ⬝ᵥ ((Sᵀ * A * S) *ᵥ w) ≤ w ⬝ᵥ ((Sᵀ * B * S) *ᵥ w) := by
  intro w
  have key : ∀ M : Matrix m m ℝ,
      w ⬝ᵥ ((Sᵀ * M * S) *ᵥ w) = (S *ᵥ w) ⬝ᵥ (M *ᵥ (S *ᵥ w)) := by
    intro M
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose]
  rw [key A, key B]
  exact h _

end BaandiMath.Crpa
