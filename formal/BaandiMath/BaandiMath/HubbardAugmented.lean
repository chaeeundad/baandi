import Mathlib
import BaandiMath.UsppPaw

/-!
# BAANDI S5-U1 — DFT+U projections with the ultrasoft/PAW overlap metric (Lean H7–H8)

Level-1 statements behind `docs/roadmap/uspp-paw-dftu-assessment.md` sections
2.1–2.3 and 2.7 (ticket USPP-PAW-DFTU), mapped to Rust in
`docs/research/hubbard-formal-verification-map.md` (section "S5-U1: H7–H8"):

* **H7 (generalized compression).** For a Hermitian positive semidefinite
  metric `S`, Hubbard columns with `Φᴴ S Φ = 1` (the S-metric Löwdin columns)
  and S-orthonormal bands `Ψᴴ S Ψ = 1` with occupations `0 ≤ f ≤ 1`, the
  occupation matrix `n = (S Φ)ᴴ Ψ diag(f) Ψᴴ (S Φ)` satisfies
  `0 ≤ Re⟨u, n u⟩ ≤ ‖u‖²` for every `u` (`occupation_bounds`), hence every
  eigenvalue of `n` lies in `[0, 1]` (`occupation_eigenvalue_bounds`). The
  proof is the Bessel inequality in the `S` inner product (`s_bessel`).
* **H8 (derivative of the S-weighted projection).** For
  `p(t) = Φ(t)ᴴ S(t) ψ(t)` the entrywise derivative is
  `Φ'ᴴ S ψ + Φᴴ S' ψ + Φᴴ S ψ'` (`hasDerivAt_sweighted_projection`); with the
  ultrasoft overlap `S(t) = 1 + B(t) q B(t)ᴴ` and frozen `q`,
  `S' = B' q Bᴴ + B q B'ᴴ` (`hasDerivAt_overlap`); for Hermitian `V` the
  band-weighted Hubbard energy `∑_b f_b ⟨p_b, V p_b⟩` has derivative
  `∑_b f_b 2 Re⟨p_b', V p_b⟩` (`hubbard_sweighted_derivative`, the H5 form with
  the S-weighted `dp`). The operator `V_U = (S Φ) V (S Φ)ᴴ` gives
  `⟨ψ, V_U ψ⟩ = ⟨p, V p⟩` (`hubbard_operator_form`), so `V_U` is a Hermitian
  part of `H` and the orbital term `ψ'` drops out of the total force through
  the generalized Hellmann–Feynman theorem L5
  (`BaandiMath.UsppPaw.generalized_hellmann_feynman`). With `q = 0` the
  projection is the norm-conserving `Φᴴ ψ` (`sweighted_projection_q_zero`).

Status: written 2026-12-14 (USPP-PAW-DFTU stage U0/U1, physics part). NOT YET
BUILT: no Lean toolchain was available to the author; to be verified with
`bash scripts/check_lean.sh` on dev08 (Lean v4.36.0, Mathlib v4.36.0), with
the real exit code recorded before any claim.
-/

namespace BaandiMath.HubbardAugmented

open Matrix BigOperators
open BaandiMath.UsppPaw (innerC normSqC innerC_self_re innerC_mulVec normSqC_pos
  hasDerivAt_innerC_form hasDerivAt_projector_operator)

variable {n m o w : Type*} [Fintype n] [Fintype m] [Fintype o] [Fintype w]

/-! ## Inner-product helpers -/

theorem innerC_mulVec_left (A : Matrix n m ℂ) (x : m → ℂ) (y : n → ℂ) :
    innerC (A *ᵥ x) y = innerC x (Aᴴ *ᵥ y) := by
  rw [innerC_mulVec Aᴴ x y, conjTranspose_conjTranspose]

theorem innerC_sub_left {α : Type*} [Fintype α] (u v x : α → ℂ) :
    innerC (u - v) x = innerC u x - innerC v x := by
  unfold innerC
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply, star_sub]
  ring

theorem innerC_sub_right {α : Type*} [Fintype α] (x u v : α → ℂ) :
    innerC x (u - v) = innerC x u - innerC x v := by
  unfold innerC
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply]
  ring

theorem innerC_smul_right {α : Type*} [Fintype α] (c : ℂ) (u v : α → ℂ) :
    innerC u (c • v) = c * innerC u v := by
  unfold innerC
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

theorem innerC_zero_right {α : Type*} [Fintype α] (u : α → ℂ) : innerC u 0 = 0 := by
  unfold innerC
  simp

theorem innerC_conj {α : Type*} [Fintype α] (u v : α → ℂ) :
    innerC v u = star (innerC u v) := by
  unfold innerC
  rw [star_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [star_mul, star_star, mul_comm]

/-- For Hermitian `A`: `⟨u, A v⟩ = conj ⟨v, A u⟩`. -/
theorem innerC_herm_swap (A : Matrix o o ℂ) (hA : Aᴴ = A) (u v : o → ℂ) :
    innerC u (A *ᵥ v) = star (innerC v (A *ᵥ u)) := by
  rw [innerC_mulVec, hA, innerC_conj]

/-- `Re⟨a, diag(f) a⟩ = ∑ f_j |a_j|²`. -/
theorem diag_form_re [DecidableEq w] (f : w → ℝ) (a : w → ℂ) :
    (innerC a (diagonal (fun j => (f j : ℂ)) *ᵥ a)).re = ∑ j, f j * Complex.normSq (a j) := by
  unfold innerC
  rw [Complex.re_sum]
  apply Finset.sum_congr rfl
  intro j _
  have hj : star (a j) * ((diagonal (fun j => (f j : ℂ)) *ᵥ a) j)
      = ((f j * Complex.normSq (a j) : ℝ) : ℂ) := by
    simp only [mulVec_diagonal]
    rw [Complex.star_def, Complex.ofReal_mul, ← Complex.mul_conj]
    ring
  rw [hj, Complex.ofReal_re]

/-! ## H7: generalized compression -/

/-- Bessel inequality in the `S` inner product: for Hermitian positive
semidefinite `S` and S-orthonormal columns `Ψᴴ S Ψ = 1`, the coefficients
`a = Ψᴴ S v` satisfy `‖a‖² ≤ Re⟨v, S v⟩`. -/
theorem s_bessel [DecidableEq w] (S : Matrix n n ℂ) (Ψ : Matrix n w ℂ) (hS : Sᴴ = S)
    (hpsd : ∀ v : n → ℂ, 0 ≤ (innerC v (S *ᵥ v)).re) (hΨ : Ψᴴ * S * Ψ = 1)
    (v : n → ℂ) (a : w → ℂ) (ha : Ψᴴ *ᵥ (S *ᵥ v) = a) :
    normSqC a ≤ (innerC v (S *ᵥ v)).re := by
  have h1 : innerC v (S *ᵥ (Ψ *ᵥ a)) = innerC a a := by
    rw [innerC_mulVec S v (Ψ *ᵥ a), hS, innerC_mulVec Ψ (S *ᵥ v) a, ha]
  have h2 : innerC (Ψ *ᵥ a) (S *ᵥ v) = innerC a a := by
    rw [innerC_mulVec_left Ψ a (S *ᵥ v), ha]
  have hΨvec : Ψᴴ *ᵥ (S *ᵥ (Ψ *ᵥ a)) = a := by
    calc Ψᴴ *ᵥ (S *ᵥ (Ψ *ᵥ a)) = (Ψᴴ * S * Ψ) *ᵥ a := by
          rw [← mulVec_mulVec, ← mulVec_mulVec]
      _ = a := by rw [hΨ, one_mulVec]
  have h3 : innerC (Ψ *ᵥ a) (S *ᵥ (Ψ *ᵥ a)) = innerC a a := by
    rw [innerC_mulVec_left Ψ a (S *ᵥ (Ψ *ᵥ a)), hΨvec]
  have hexp : innerC (v - Ψ *ᵥ a) (S *ᵥ (v - Ψ *ᵥ a)) = innerC v (S *ᵥ v) - innerC a a := by
    rw [mulVec_sub, innerC_sub_left, innerC_sub_right, innerC_sub_right, h1, h2, h3]
    ring
  have hnn := hpsd (v - Ψ *ᵥ a)
  rw [hexp, Complex.sub_re, innerC_self_re] at hnn
  linarith

omit [Fintype o] in
/-- The S-weighted occupation matrix `n = (S Φ)ᴴ Ψ diag(f) Ψᴴ (S Φ)`
(`p = Φᴴ S ψ = (S Φ)ᴴ ψ`, `n = ∑_b f_b p_b p_bᴴ`). -/
def occupation [DecidableEq w] (S : Matrix n n ℂ) (Φ : Matrix n o ℂ) (Ψ : Matrix n w ℂ)
    (f : w → ℝ) : Matrix o o ℂ :=
  (S * Φ)ᴴ * Ψ * diagonal (fun j => (f j : ℂ)) * Ψᴴ * (S * Φ)

theorem occupation_mulVec [DecidableEq w] (S : Matrix n n ℂ) (Φ : Matrix n o ℂ)
    (Ψ : Matrix n w ℂ) (f : w → ℝ) (u : o → ℂ) :
    occupation S Φ Ψ f *ᵥ u
      = (S * Φ)ᴴ *ᵥ (Ψ *ᵥ (diagonal (fun j => (f j : ℂ)) *ᵥ (Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))))) := by
  simp only [occupation, ← Matrix.mulVec_mulVec]

/-- `Re⟨u, n u⟩ = ∑_b f_b |(Ψᴴ S Φ u)_b|²`. -/
theorem occupation_form_re [DecidableEq w] (S : Matrix n n ℂ) (Φ : Matrix n o ℂ)
    (Ψ : Matrix n w ℂ) (f : w → ℝ) (u : o → ℂ) :
    (innerC u (occupation S Φ Ψ f *ᵥ u)).re
      = ∑ j, f j * Complex.normSq ((Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) j) := by
  rw [occupation_mulVec, innerC_mulVec, conjTranspose_conjTranspose, ← mulVec_mulVec,
    innerC_mulVec, diag_form_re f _]

/-- H7: with `Sᴴ = S ⪰ 0`, `Φᴴ S Φ = 1`, `Ψᴴ S Ψ = 1` and `0 ≤ f ≤ 1`,
`0 ≤ Re⟨u, n u⟩ ≤ ‖u‖²`. -/
theorem occupation_bounds [DecidableEq o] [DecidableEq w] (S : Matrix n n ℂ) (Φ : Matrix n o ℂ)
    (Ψ : Matrix n w ℂ) (f : w → ℝ) (hS : Sᴴ = S)
    (hpsd : ∀ v : n → ℂ, 0 ≤ (innerC v (S *ᵥ v)).re)
    (hΦ : Φᴴ * S * Φ = 1) (hΨ : Ψᴴ * S * Ψ = 1)
    (hf0 : ∀ j, 0 ≤ f j) (hf1 : ∀ j, f j ≤ 1) (u : o → ℂ) :
    0 ≤ (innerC u (occupation S Φ Ψ f *ᵥ u)).re ∧
      (innerC u (occupation S Φ Ψ f *ᵥ u)).re ≤ normSqC u := by
  rw [occupation_form_re]
  refine ⟨Finset.sum_nonneg (fun j _ => mul_nonneg (hf0 j) (Complex.normSq_nonneg _)), ?_⟩
  have hvec : Φᴴ *ᵥ (S *ᵥ (Φ *ᵥ u)) = u := by
    calc Φᴴ *ᵥ (S *ᵥ (Φ *ᵥ u)) = (Φᴴ * S * Φ) *ᵥ u := by
          rw [← mulVec_mulVec, ← mulVec_mulVec]
      _ = u := by rw [hΦ, one_mulVec]
  have hv : innerC (Φ *ᵥ u) (S *ᵥ (Φ *ᵥ u)) = innerC u u := by
    rw [innerC_mulVec_left Φ u (S *ᵥ (Φ *ᵥ u)), hvec]
  have hb := s_bessel S Ψ hS hpsd hΨ (Φ *ᵥ u) (Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) rfl
  rw [hv, innerC_self_re] at hb
  have hle : ∑ j, f j * Complex.normSq ((Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) j)
      ≤ ∑ j, Complex.normSq ((Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) j) :=
    Finset.sum_le_sum (fun j _ => mul_le_of_le_one_left (Complex.normSq_nonneg _) (hf1 j))
  calc ∑ j, f j * Complex.normSq ((Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) j)
      ≤ ∑ j, Complex.normSq ((Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) j) := hle
    _ = normSqC (Ψᴴ *ᵥ (S *ᵥ (Φ *ᵥ u))) := rfl
    _ ≤ normSqC u := hb

/-- H7, eigenvalue form: every eigenvalue of the S-weighted occupation matrix
lies in `[0, 1]`. -/
theorem occupation_eigenvalue_bounds [DecidableEq o] [DecidableEq w] (S : Matrix n n ℂ)
    (Φ : Matrix n o ℂ) (Ψ : Matrix n w ℂ) (f : w → ℝ) (hS : Sᴴ = S)
    (hpsd : ∀ v : n → ℂ, 0 ≤ (innerC v (S *ᵥ v)).re)
    (hΦ : Φᴴ * S * Φ = 1) (hΨ : Ψᴴ * S * Ψ = 1)
    (hf0 : ∀ j, 0 ≤ f j) (hf1 : ∀ j, f j ≤ 1)
    (x : o → ℂ) (hx : x ≠ 0) (lam : ℝ)
    (heig : occupation S Φ Ψ f *ᵥ x = (lam : ℂ) • x) : 0 ≤ lam ∧ lam ≤ 1 := by
  obtain ⟨h0, h1⟩ := occupation_bounds S Φ Ψ f hS hpsd hΦ hΨ hf0 hf1 x
  have hform : (innerC x (occupation S Φ Ψ f *ᵥ x)).re = lam * normSqC x := by
    rw [heig, innerC_smul_right, Complex.re_ofReal_mul, innerC_self_re]
  rw [hform] at h0 h1
  have hN := normSqC_pos hx
  constructor
  · nlinarith
  · nlinarith

/-! ## H8: derivative of the S-weighted projection -/

theorem hasDerivAt_star_complex {f : ℝ → ℂ} {f' : ℂ} {t₀ : ℝ} (hf : HasDerivAt f f' t₀) :
    HasDerivAt (fun t : ℝ => star (f t)) (star f') t₀ := by
  rw [hasDerivAt_iff_tendsto] at hf ⊢
  refine hf.congr fun t => ?_
  have h : star (f t) - star (f t₀) - (t - t₀) • star f' =
      star (f t - f t₀ - (t - t₀) • f') := by
    simp only [Complex.real_smul, star_sub, star_mul, Complex.star_def, Complex.conj_ofReal]
    ring
  rw [h, norm_star]

omit [Fintype o] in
/-- H8 (a): `d/dt (Φᴴ S ψ) = Φ'ᴴ S ψ + Φᴴ S' ψ + Φᴴ S ψ'` (entrywise). -/
theorem hasDerivAt_sweighted_projection (Φ : ℝ → Matrix n o ℂ) (Φ' : Matrix n o ℂ)
    (S : ℝ → Matrix n n ℂ) (S' : Matrix n n ℂ) (ψ : ℝ → n → ℂ) (ψ' : n → ℂ) (t₀ : ℝ)
    (hΦ : ∀ i a, HasDerivAt (fun t => Φ t i a) (Φ' i a) t₀)
    (hS : ∀ i j, HasDerivAt (fun t => S t i j) (S' i j) t₀)
    (hψ : ∀ i, HasDerivAt (fun t => ψ t i) (ψ' i) t₀) (a : o) :
    HasDerivAt (fun t => ((Φ t)ᴴ *ᵥ (S t *ᵥ ψ t)) a)
      ((Φ'ᴴ *ᵥ (S t₀ *ᵥ ψ t₀) + (Φ t₀)ᴴ *ᵥ (S' *ᵥ ψ t₀) + (Φ t₀)ᴴ *ᵥ (S t₀ *ᵥ ψ')) a) t₀ := by
  have hrow : ∀ i, HasDerivAt (fun t => (S t *ᵥ ψ t) i)
      ((S' *ᵥ ψ t₀) i + (S t₀ *ᵥ ψ') i) t₀ := by
    intro i
    have hterm : ∀ j ∈ (Finset.univ : Finset n),
        HasDerivAt (fun t => S t i j * ψ t j) (S' i j * ψ t₀ j + S t₀ i j * ψ' j) t₀ :=
      fun j _ => (hS i j).mul (hψ j)
    have hsum := HasDerivAt.fun_sum hterm
    have hderiv : (∑ j : n, (S' i j * ψ t₀ j + S t₀ i j * ψ' j)) =
        (S' *ᵥ ψ t₀) i + (S t₀ *ᵥ ψ') i := by
      rw [Finset.sum_add_distrib]
      rfl
    rw [← hderiv]
    exact hsum
  have hterm : ∀ i ∈ (Finset.univ : Finset n),
      HasDerivAt (fun t => star (Φ t i a) * (S t *ᵥ ψ t) i)
        (star (Φ' i a) * (S t₀ *ᵥ ψ t₀) i +
          star (Φ t₀ i a) * ((S' *ᵥ ψ t₀) i + (S t₀ *ᵥ ψ') i)) t₀ :=
    fun i _ => (hasDerivAt_star_complex (hΦ i a)).mul (hrow i)
  have htot := HasDerivAt.fun_sum hterm
  have hfun : (fun t => ((Φ t)ᴴ *ᵥ (S t *ᵥ ψ t)) a)
      = fun t => ∑ i ∈ (Finset.univ : Finset n), star (Φ t i a) * (S t *ᵥ ψ t) i := by
    funext t
    simp only [Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply]
  have hder : (Φ'ᴴ *ᵥ (S t₀ *ᵥ ψ t₀) + (Φ t₀)ᴴ *ᵥ (S' *ᵥ ψ t₀) + (Φ t₀)ᴴ *ᵥ (S t₀ *ᵥ ψ')) a
      = ∑ i ∈ (Finset.univ : Finset n), (star (Φ' i a) * (S t₀ *ᵥ ψ t₀) i +
          star (Φ t₀ i a) * ((S' *ᵥ ψ t₀) i + (S t₀ *ᵥ ψ') i)) := by
    simp only [Pi.add_apply, Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply, mul_add,
      Finset.sum_add_distrib, add_assoc]
  rw [hfun, hder]
  exact htot

omit [Fintype n] in
/-- H8 (b): the ultrasoft overlap `S(t) = 1 + B(t) q B(t)ᴴ` with frozen `q` has
`S' = B' q Bᴴ + B q B'ᴴ` (every augmented atom's projectors, also those of a
non-Hubbard neighbour). -/
theorem hasDerivAt_overlap [DecidableEq n] (B : ℝ → Matrix n m ℂ) (B' : Matrix n m ℂ)
    (q : Matrix m m ℂ) (t₀ : ℝ) (hB : ∀ i a, HasDerivAt (fun t => B t i a) (B' i a) t₀)
    (i j : n) :
    HasDerivAt (fun t => ((1 : Matrix n n ℂ) + B t * q * (B t)ᴴ) i j)
      ((B' * q * (B t₀)ᴴ + B t₀ * q * B'ᴴ) i j) t₀ := by
  have h := (hasDerivAt_const t₀ ((1 : Matrix n n ℂ) i j)).add
    (hasDerivAt_projector_operator B B' q t₀ hB i j)
  exact h.congr_deriv (zero_add _)

/-- H8 (c): for Hermitian `V`, `d/dt ⟨p, V p⟩ = 2 Re⟨p', V p⟩`. -/
theorem hasDerivAt_hubbard_form (p : ℝ → o → ℂ) (p' : o → ℂ) (V : Matrix o o ℂ)
    (hV : Vᴴ = V) (t₀ : ℝ) (hp : ∀ a, HasDerivAt (fun t => p t a) (p' a) t₀) :
    HasDerivAt (fun t => innerC (p t) (V *ᵥ p t))
      (((2 * (innerC p' (V *ᵥ p t₀)).re : ℝ) : ℂ)) t₀ := by
  have h := hasDerivAt_innerC_form (fun _ => V) 0 p p' t₀
    (fun i j => hasDerivAt_const t₀ (V i j)) hp
  beta_reduce at h
  refine h.congr_deriv ?_
  rw [zero_mulVec, innerC_zero_right, add_zero, innerC_herm_swap V hV (p t₀) p',
    Complex.star_def, Complex.add_conj]

/-- H8: band-weighted Hubbard energy with S-weighted projections
`p_b(t) = Φ(t)ᴴ S(t) ψ_b(t)`: derivative `∑_b f_b 2 Re⟨p_b', V p_b⟩` with
`p_b' = Φ'ᴴ S ψ_b + Φᴴ S' ψ_b + Φᴴ S ψ_b'`. At frozen orbitals (`ψ' = 0`) this
is the Rust kernel `forces::energy_derivative` contracted with
`dp = d(S Φ~)ᴴ ψ` from `augmented::projector_derivative_with_metric`. -/
theorem hubbard_sweighted_derivative (Φ : ℝ → Matrix n o ℂ) (Φ' : Matrix n o ℂ)
    (S : ℝ → Matrix n n ℂ) (S' : Matrix n n ℂ) (ψ : w → ℝ → n → ℂ) (ψ' : w → n → ℂ)
    (f : w → ℝ) (V : Matrix o o ℂ) (hV : Vᴴ = V) (t₀ : ℝ)
    (hΦ : ∀ i a, HasDerivAt (fun t => Φ t i a) (Φ' i a) t₀)
    (hS : ∀ i j, HasDerivAt (fun t => S t i j) (S' i j) t₀)
    (hψ : ∀ b i, HasDerivAt (fun t => ψ b t i) (ψ' b i) t₀) :
    HasDerivAt
      (fun t => ∑ b ∈ (Finset.univ : Finset w), (f b : ℂ) *
        innerC ((Φ t)ᴴ *ᵥ (S t *ᵥ ψ b t)) (V *ᵥ ((Φ t)ᴴ *ᵥ (S t *ᵥ ψ b t))))
      (∑ b ∈ (Finset.univ : Finset w), (f b : ℂ) *
        (((2 * (innerC (Φ'ᴴ *ᵥ (S t₀ *ᵥ ψ b t₀) + (Φ t₀)ᴴ *ᵥ (S' *ᵥ ψ b t₀)
            + (Φ t₀)ᴴ *ᵥ (S t₀ *ᵥ ψ' b))
          (V *ᵥ ((Φ t₀)ᴴ *ᵥ (S t₀ *ᵥ ψ b t₀)))).re : ℝ) : ℂ))) t₀ := by
  have hterm : ∀ b ∈ (Finset.univ : Finset w),
      HasDerivAt
        (fun t => (f b : ℂ) *
          innerC ((Φ t)ᴴ *ᵥ (S t *ᵥ ψ b t)) (V *ᵥ ((Φ t)ᴴ *ᵥ (S t *ᵥ ψ b t))))
        ((f b : ℂ) *
          (((2 * (innerC (Φ'ᴴ *ᵥ (S t₀ *ᵥ ψ b t₀) + (Φ t₀)ᴴ *ᵥ (S' *ᵥ ψ b t₀)
              + (Φ t₀)ᴴ *ᵥ (S t₀ *ᵥ ψ' b))
            (V *ᵥ ((Φ t₀)ᴴ *ᵥ (S t₀ *ᵥ ψ b t₀)))).re : ℝ) : ℂ))) t₀ := by
    intro b _
    exact (hasDerivAt_hubbard_form (fun t => (Φ t)ᴴ *ᵥ (S t *ᵥ ψ b t)) _ V hV t₀
      (hasDerivAt_sweighted_projection Φ Φ' S S' (ψ b) (ψ' b) t₀ hΦ hS (hψ b))).const_mul
      (f b : ℂ)
  exact HasDerivAt.fun_sum hterm

/-- H8 (d): `⟨ψ, (S Φ) V (S Φ)ᴴ ψ⟩ = ⟨p, V p⟩` with `p = Φᴴ S ψ` for Hermitian
`S`: the Hubbard operator of the generalized problem `H c = ε S c`. -/
theorem hubbard_operator_form (S : Matrix n n ℂ) (hS : Sᴴ = S) (Φ : Matrix n o ℂ)
    (V : Matrix o o ℂ) (ψ : n → ℂ) :
    innerC ψ ((S * Φ * V * (S * Φ)ᴴ) *ᵥ ψ)
      = innerC (Φᴴ *ᵥ (S *ᵥ ψ)) (V *ᵥ (Φᴴ *ᵥ (S *ᵥ ψ))) := by
  have h1 : (S * Φ)ᴴ *ᵥ ψ = Φᴴ *ᵥ (S *ᵥ ψ) := by
    rw [conjTranspose_mul, hS, ← mulVec_mulVec]
  rw [← mulVec_mulVec, ← mulVec_mulVec, innerC_mulVec (S * Φ) ψ, h1]

omit [Fintype o] in
/-- H8 (e): `q = 0` gives the norm-conserving projection `Φᴴ ψ`. -/
theorem sweighted_projection_q_zero [DecidableEq n] (B : Matrix n m ℂ) (Φ : Matrix n o ℂ)
    (ψ : n → ℂ) : Φᴴ *ᵥ (((1 : Matrix n n ℂ) + B * 0 * Bᴴ) *ᵥ ψ) = Φᴴ *ᵥ ψ := by
  rw [Matrix.mul_zero, Matrix.zero_mul, add_zero, one_mulVec]

#print axioms s_bessel
#print axioms occupation_form_re
#print axioms occupation_bounds
#print axioms occupation_eigenvalue_bounds
#print axioms hasDerivAt_sweighted_projection
#print axioms hasDerivAt_overlap
#print axioms hasDerivAt_hubbard_form
#print axioms hubbard_sweighted_derivative
#print axioms hubbard_operator_form
#print axioms sweighted_projection_q_zero

end BaandiMath.HubbardAugmented
