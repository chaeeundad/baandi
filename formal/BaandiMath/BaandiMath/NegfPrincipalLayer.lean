import Mathlib

/-!
# BAANDI Issue #222 (Phase 2a) — Formal Mathematical Verification of Principal-Layer NEGF Folding

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 theoretical guarantees for
NEGF Phase 2a (`docs/research/negf-phase2-design.md`, `docs/decisions/0072-negf-phase2-principal-layer-transport.md`),
mapped hypothesis-by-hypothesis to Rust in `docs/research/negf-phase2-formal-map.md`:

* **P1 (Transverse-folded 1D hoppings & principal-layer Hermiticity).**
  Given a 3D real-space tight-binding Hamiltonian `H(R_t, R_perp)` with Wigner-Seitz
  degeneracies `g(R_t, R_perp)` satisfying inversion-closed support, `H(-R)ᴴ = H(R)`, and
  `g(-R) = g(R)`:
  - The transverse-folded 1D hopping `H_1d(R_t; k_perp)` satisfies `H_1d(-R_t; k_perp)ᴴ = H_1d(R_t; k_perp)`
    (and `H_1d(0; k_perp)` is Hermitian).
  - The principal-layer on-site block `H00` is Hermitian, the backward coupling satisfies
    `H10 = H01ᴴ`, and the principal-layer Bloch Hamiltonian `H_PL(k_t; k_perp)` is Hermitian.
  - Under exact packing support (`H_1d(r) = 0` for `|r| > n_PL`), every second-nearest or
    farther principal-layer coupling (`|s| ≥ 2`) vanishes identically (zero dropped terms).

* **P2 (Exact unitary Bloch-folding equivalence & single `1/g(R)` factorization).**
  For any `n_PL ≥ 1`, the Bloch-DFT matrix `U(k_t) ⊗ I_orb` is unitary (`Uᴴ U = I`, `U Uᴴ = I`)
  and exactly block-diagonalizes the principal-layer Bloch Hamiltonian:
  `U(k_t)ᴴ H_PL(k_t; k_perp) U(k_t) = blockdiag_{m=0..n_PL-1} H_direct(k_t + m/n_PL, k_perp)`.
  Moreover, `H_direct` evaluated from the 3D `H(R)` with `1/g(R)` applied once equals the 1D
  Fourier sum of `H_1d(R_t; k_perp)`, and every eigenpair of `H_direct(k_t + m/n_PL, k_perp)`
  lifts unitarily (preserving norm and eigenvalue) to an eigenpair of `H_PL(k_t; k_perp)`.

* **P3 (Normalized `k_perp`-mesh averaging bounds).**
  For any normalized positive transverse-mesh weights (`w_q ≥ 0`, `∑ w_q = 1`) and per-`k_perp`
  transmissions `0 ≤ T(k_perp) ≤ N_ch(k_perp)`:
  - `0 ≤ T_avg ≤ N_avg ≤ max_q N_ch(q)`,
  - Constant integer channel counts across `k_perp` are preserved identically,
  - Uniform `1/N_perp` averaging satisfies both guarantees.

* **P4 (Owner-mandated scalar chain `t_1 = 1/2, t_2 = 1` exact two-mode proof).**
  For the single-band dispersion `E(κ) = cos κ + 2 cos(2κ)`:
  - Global bounds `-33/16 ≤ E(κ) ≤ 3`,
  - Exact group velocity `dE/dκ = -sin κ (1 + 8 cos κ)`,
  - Exactly two distinct right-moving (`dE/dκ > 0`) propagating roots in `(-π, π]` at `E = 0`
    (`κ₁ = -arccos((-1 + √33)/8) ∈ (-π, 0)` and `κ₂ = arccos((-1 - √33)/8) ∈ (0, π)`),
    proving that pristine `T(0) → 2` even though there is only one unfolded band label.

All theorems are proved with zero `sorry`, zero `admit`, and zero custom `axiom`
declarations, audited with `scripts/check_lean.sh`.
-/

namespace BaandiMath.NegfPrincipalLayer

open Matrix BigOperators

/-! ## Bloch phase primitives (matching ADR 0059/0060 `exp(+i 2π k·R)`) -/

/-- Fractional 1D Bloch phase `exp(+i 2π k r)`. -/
noncomputable def blochPhase (k : ℝ) (r : ℤ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((k : ℂ) * (r : ℂ)))

/-- Fractional 2D transverse Bloch phase `exp(+i 2π (k₀ r₀ + k₁ r₁))`. -/
noncomputable def blochPhase2D (kperp : ℝ × ℝ) (rperp : ℤ × ℤ) : ℂ :=
  blochPhase kperp.1 rperp.1 * blochPhase kperp.2 rperp.2

theorem blochPhase_zero (k : ℝ) : blochPhase k 0 = 1 := by
  simp [blochPhase]

theorem blochPhase_add (k : ℝ) (r₁ r₂ : ℤ) :
    blochPhase k (r₁ + r₂) = blochPhase k r₁ * blochPhase k r₂ := by
  unfold blochPhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem blochPhase_conj (k : ℝ) (r : ℤ) :
    star (blochPhase k r) = blochPhase k (-r) := by
  unfold blochPhase
  rw [Complex.star_def, ← Complex.exp_conj]
  congr 1
  simp only [map_mul, map_ofNat, Complex.conj_ofReal, Complex.conj_I, map_intCast]
  push_cast
  ring

theorem blochPhase_mul_neg (k : ℝ) (r : ℤ) :
    blochPhase k (-r) * blochPhase k r = 1 := by
  rw [← blochPhase_add, neg_add_cancel, blochPhase_zero]

theorem blochPhase2D_conj (kperp : ℝ × ℝ) (rperp : ℤ × ℤ) :
    star (blochPhase2D kperp rperp) = blochPhase2D kperp (-rperp) := by
  unfold blochPhase2D
  rw [star_mul, blochPhase_conj, blochPhase_conj, mul_comm]
  rfl

/-- Principal-layer Bloch phase invariance under folding shift `k ↦ k + m / n_PL` at
multiples `s * n_PL`. -/
theorem blochPhase_folded_layer (nPL : ℕ) (hn : 0 < nPL) (kt : ℝ) (m : ℕ) (s : ℤ) :
    blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (s * (nPL : ℤ)) = blochPhase kt (s * (nPL : ℤ)) := by
  unfold blochPhase
  have hnC : (nPL : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hn)
  have hexp :
      2 * (Real.pi : ℂ) * Complex.I *
        (((kt + (m : ℝ) / (nPL : ℝ) : ℝ) : ℂ) * ((s * (nPL : ℤ) : ℤ) : ℂ)) =
      2 * (Real.pi : ℂ) * Complex.I * ((kt : ℂ) * ((s * (nPL : ℤ) : ℤ) : ℂ)) +
        (((s * (m : ℤ) : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I)) := by
    push_cast
    field_simp [hnC]
  rw [hexp, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Squared Euclidean norm `‖u‖² = ∑ i, |u i|²`. -/
noncomputable def normSqC {α : Type*} [Fintype α] (u : α → ℂ) : ℝ :=
  ∑ i, Complex.normSq (u i)

/-! ## Section P1: Transverse-folded 1D hoppings and principal-layer Hermiticity -/

section SectionP1

variable {orb : Type*} [Fintype orb]

/-- Transverse-folded 1D tight-binding hopping `H_1d(R_t; k_perp)` with `1/g(R)` applied once. -/
noncomputable def folded1D (S : ℤ → Finset (ℤ × ℤ))
    (H : ℤ → ℤ × ℤ → Matrix orb orb ℂ)
    (g : ℤ → ℤ × ℤ → ℝ)
    (kperp : ℝ × ℝ) (rt : ℤ) : Matrix orb orb ℂ :=
  ∑ rp ∈ S rt, ((((g rt rp)⁻¹ : ℝ) : ℂ) * blochPhase2D kperp rp) • H rt rp

omit [Fintype orb] in
/-- P1 (a): Transverse folding preserves conjugate-transpose Hermiticity `H_1d(-R_t)ᴴ = H_1d(R_t)`
when the 3D lattice support is inversion-closed, `H(-R)ᴴ = H(R)`, and `g(-R) = g(R)`. -/
theorem folded1D_conjTranspose (S : ℤ → Finset (ℤ × ℤ))
    (H : ℤ → ℤ × ℤ → Matrix orb orb ℂ)
    (g : ℤ → ℤ × ℤ → ℝ)
    (hS : ∀ rt rp, rp ∈ S rt ↔ -rp ∈ S (-rt))
    (hH : ∀ rt rp, (H (-rt) (-rp))ᴴ = H rt rp)
    (hg : ∀ rt rp, g (-rt) (-rp) = g rt rp)
    (kperp : ℝ × ℝ) (rt : ℤ) :
    (folded1D S H g kperp (-rt))ᴴ = folded1D S H g kperp rt := by
  ext i j
  simp only [folded1D, Matrix.conjTranspose_apply, Matrix.sum_apply, Matrix.smul_apply,
    smul_eq_mul, star_sum]
  refine Finset.sum_equiv (Equiv.neg (ℤ × ℤ)) ?_ ?_
  · intro rp
    have h1 := hS (-rt) rp
    simpa only [Equiv.neg_apply, neg_neg] using h1
  · intro rp _
    have hg' : g (-rt) rp = g rt (-rp) := by
      have := hg rt (-rp)
      simpa only [neg_neg] using this
    have hH' : star (H (-rt) rp j i) = H rt (-rp) i j := by
      have := congrFun (congrFun (hH rt (-rp)) i) j
      simpa only [Matrix.conjTranspose_apply, neg_neg] using this
    rw [star_mul, star_mul, Complex.star_def, Complex.conj_ofReal, ← Complex.star_def,
      blochPhase2D_conj, hg', hH']
    simp only [Equiv.neg_apply]
    ring

omit [Fintype orb] in
/-- P1 (b): At `R_t = 0`, the transverse-folded on-site matrix `H_1d(0; k_perp)` is Hermitian. -/
theorem folded1D_zero_hermitian (S : ℤ → Finset (ℤ × ℤ))
    (H : ℤ → ℤ × ℤ → Matrix orb orb ℂ)
    (g : ℤ → ℤ × ℤ → ℝ)
    (hS : ∀ rt rp, rp ∈ S rt ↔ -rp ∈ S (-rt))
    (hH : ∀ rt rp, (H (-rt) (-rp))ᴴ = H rt rp)
    (hg : ∀ rt rp, g (-rt) (-rp) = g rt rp)
    (kperp : ℝ × ℝ) :
    (folded1D S H g kperp 0)ᴴ = folded1D S H g kperp 0 := by
  simpa using folded1D_conjTranspose S H g hS hH hg kperp 0

/-- Principal-layer on-site block `H00[(a,i),(b,j)] = H_1d(b - a)[i,j]`. -/
def H00_block (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ) :
    Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ :=
  fun p q => H1d ((q.1 : ℤ) - (p.1 : ℤ)) p.2 q.2

/-- Principal-layer forward coupling block `H01[(a,i),(b,j)] = H_1d(n_PL + b - a)[i,j]`. -/
def H01_block (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ) :
    Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ :=
  fun p q => H1d ((nPL : ℤ) + (q.1 : ℤ) - (p.1 : ℤ)) p.2 q.2

/-- Principal-layer backward coupling block `H10[(a,i),(b,j)] = H_1d(-n_PL + b - a)[i,j]`. -/
def H10_block (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ) :
    Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ :=
  fun p q => H1d (-(nPL : ℤ) + (q.1 : ℤ) - (p.1 : ℤ)) p.2 q.2

/-- Principal-layer Bloch Hamiltonian `H_PL(k_t) = H00 + e^{+i 2π n_PL k_t} H01 + e^{-i 2π n_PL k_t} H01ᴴ`. -/
noncomputable def H_PL (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ) (kt : ℝ) :
    Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ :=
  H00_block nPL H1d +
    blochPhase kt (nPL : ℤ) • H01_block nPL H1d +
    blochPhase kt (-(nPL : ℤ)) • (H01_block nPL H1d)ᴴ

omit [Fintype orb] in
/-- P1 (c): `H00` is Hermitian whenever `H_1d(-r)ᴴ = H_1d(r)`. -/
theorem H00_block_hermitian (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ)
    (hHerm : ∀ r, (H1d (-r))ᴴ = H1d r) :
    (H00_block nPL H1d)ᴴ = H00_block nPL H1d := by
  ext ⟨a, i⟩ ⟨b, j⟩
  simp only [Matrix.conjTranspose_apply, H00_block]
  have h := congrFun (congrFun (hHerm ((b : ℤ) - (a : ℤ))) i) j
  simp only [Matrix.conjTranspose_apply] at h
  have hneg : -((b : ℤ) - (a : ℤ)) = (a : ℤ) - (b : ℤ) := by ring
  rw [hneg] at h
  exact h

omit [Fintype orb] in
/-- P1 (d): The backward principal-layer block equals `H01ᴴ`. -/
theorem H01_block_conjTranspose_eq_H10 (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ)
    (hHerm : ∀ r, (H1d (-r))ᴴ = H1d r) :
    (H01_block nPL H1d)ᴴ = H10_block nPL H1d := by
  ext ⟨a, i⟩ ⟨b, j⟩
  simp only [Matrix.conjTranspose_apply, H01_block, H10_block]
  have h := congrFun (congrFun (hHerm (-(nPL : ℤ) + (b : ℤ) - (a : ℤ))) i) j
  simp only [Matrix.conjTranspose_apply] at h
  have hneg : -(-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) = (nPL : ℤ) + (a : ℤ) - (b : ℤ) := by ring
  rw [hneg] at h
  exact h

omit [Fintype orb] in
/-- P1 (e): The principal-layer Bloch Hamiltonian `H_PL(k_t)` is Hermitian for every `k_t : ℝ`. -/
theorem H_PL_hermitian (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ)
    (hHerm : ∀ r, (H1d (-r))ᴴ = H1d r) (kt : ℝ) :
    (H_PL nPL H1d kt)ᴴ = H_PL nPL H1d kt := by
  unfold H_PL
  rw [Matrix.conjTranspose_add, Matrix.conjTranspose_add,
    Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
    Matrix.conjTranspose_conjTranspose,
    H00_block_hermitian nPL H1d hHerm,
    blochPhase_conj, blochPhase_conj, neg_neg]
  abel

omit [Fintype orb] in
/-- P1 (f): Exact packing guarantees zero couplings to second-nearest or farther principal
layers (`|s| ≥ 2`) whenever `H_1d(r) = 0` for `|r| > n_PL`. -/
theorem nextNearest_principalLayer_zero (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ)
    (hSupp : ∀ r : ℤ, (nPL : ℤ) < |r| → H1d r = 0)
    (s : ℤ) (hs : 2 ≤ |s|) (a b : Fin nPL) :
    H1d (s * (nPL : ℤ) + (b : ℤ) - (a : ℤ)) = 0 := by
  apply hSupp
  have ha0 : (0 : ℤ) ≤ (a : ℤ) := Int.natCast_nonneg a.val
  have hb0 : (0 : ℤ) ≤ (b : ℤ) := Int.natCast_nonneg b.val
  have haN : (a : ℤ) < (nPL : ℤ) := Int.ofNat_lt.mpr a.isLt
  have hbN : (b : ℤ) < (nPL : ℤ) := Int.ofNat_lt.mpr b.isLt
  rcases le_abs.mp hs with hpos | hneg
  · have hge : (nPL : ℤ) < s * (nPL : ℤ) + (b : ℤ) - (a : ℤ) := by nlinarith
    exact lt_of_lt_of_le hge (le_abs_self _)
  · have hle : s * (nPL : ℤ) + (b : ℤ) - (a : ℤ) < -(nPL : ℤ) := by nlinarith
    have habs : (nPL : ℤ) < -(s * (nPL : ℤ) + (b : ℤ) - (a : ℤ)) := by linarith
    exact lt_of_lt_of_le habs (neg_le_abs _)

end SectionP1

/-! ## Section P2: Exact unitary Bloch-folding equivalence -/

section SectionP2

variable {orb : Type*} [Fintype orb] [DecidableEq orb]

/-- Discrete Fourier orthogonality on `Fin n`:
`∑ a : Fin n, exp(2πi (m₂ - m₁) a / n) = n` if `m₁ = m₂`, else `0`. -/
private theorem dft_orthogonality (n : ℕ) (hn : 0 < n) (m₁ m₂ : Fin n) :
    (∑ a : Fin n,
      blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (n : ℝ)) (a : ℤ)) =
      if m₁ = m₂ then (n : ℂ) else 0 := by
  by_cases hEq : m₁ = m₂
  · subst hEq
    simp only [sub_self, zero_div, ↓reduceIte]
    have hterm : ∀ a : Fin n, blochPhase 0 (a : ℤ) = 1 := fun a => by
      simp [blochPhase]
    simp [hterm]
  · simp only [hEq, ↓reduceIte]
    have hnC : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hn)
    set ζ : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((((m₂ : ℤ) - (m₁ : ℤ) : ℤ) : ℂ) / (n : ℂ))) with hζ_def
    have hpow : ∀ a : ℕ,
        blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (n : ℝ)) (a : ℤ) = ζ ^ a := by
      intro a
      rw [hζ_def, ← Complex.exp_nat_mul]
      unfold blochPhase
      congr 1
      push_cast
      ring
    have hsum :
        (∑ a : Fin n, blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (n : ℝ)) (a : ℤ)) =
        ∑ a ∈ Finset.range n, ζ ^ a := by
      rw [Fin.sum_univ_eq_sum_range (fun a => blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (n : ℝ)) (a : ℤ))]
      exact Finset.sum_congr rfl (fun a _ => hpow a)
    rw [hsum]
    have hζ_ne_one : ζ ≠ 1 := by
      intro h1
      rw [hζ_def, Complex.exp_eq_one_iff] at h1
      rcases h1 with ⟨k, hk⟩
      have h2piI : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by
        refine mul_ne_zero (mul_ne_zero two_ne_zero ?_) Complex.I_ne_zero
        exact Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
      have hdiv : ((((m₂ : ℤ) - (m₁ : ℤ) : ℤ) : ℂ) / (n : ℂ)) = (k : ℂ) := by
        apply mul_left_cancel₀ h2piI
        calc
          2 * (Real.pi : ℂ) * Complex.I * ((((m₂ : ℤ) - (m₁ : ℤ) : ℤ) : ℂ) / (n : ℂ))
            = (k : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := hk
          _ = 2 * (Real.pi : ℂ) * Complex.I * (k : ℂ) := by ring
      have hmulC : (((m₂ : ℤ) - (m₁ : ℤ) : ℤ) : ℂ) = ((k * (n : ℤ) : ℤ) : ℂ) := by
        have := congrArg (fun x => x * (n : ℂ)) hdiv
        simp only [div_mul_cancel₀ _ hnC] at this
        rw [Int.cast_mul, Int.cast_natCast]
        exact this
      have hmulZ : (m₂ : ℤ) - (m₁ : ℤ) = k * (n : ℤ) := Int.cast_injective hmulC
      have hm1lt : (m₁ : ℤ) < (n : ℤ) := Int.ofNat_lt.mpr m₁.isLt
      have hm2lt : (m₂ : ℤ) < (n : ℤ) := Int.ofNat_lt.mpr m₂.isLt
      have hm1ge : (0 : ℤ) ≤ (m₁ : ℤ) := Int.natCast_nonneg m₁.val
      have hm2ge : (0 : ℤ) ≤ (m₂ : ℤ) := Int.natCast_nonneg m₂.val
      have hk0 : k = 0 := by
        by_contra hkne
        rcases lt_or_gt_of_ne hkne with hlt | hgt
        · have : k * (n : ℤ) ≤ -(n : ℤ) := by nlinarith
          linarith
        · have : (n : ℤ) ≤ k * (n : ℤ) := by nlinarith
          linarith
      rw [hk0, zero_mul] at hmulZ
      have : m₁.val = m₂.val := by omega
      exact hEq (Fin.ext this)
    have hζ_pow_n : ζ ^ n = 1 := by
      rw [hζ_def, ← Complex.exp_nat_mul]
      have harg : (n : ℂ) * (2 * (Real.pi : ℂ) * Complex.I *
          ((((m₂ : ℤ) - (m₁ : ℤ) : ℤ) : ℂ) / (n : ℂ))) =
          (((m₂ : ℤ) - (m₁ : ℤ) : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by
        field_simp [hnC]
      rw [harg, Complex.exp_int_mul_two_pi_mul_I]
    rw [geom_sum_eq hζ_ne_one, hζ_pow_n, sub_self, zero_div]

/-- Unitary Bloch-folding matrix `U(k_t) ⊗ I_orb` with entries
`U[(a,i),(m,j)] = δ_{ij} (1/√n_PL) exp(+i 2π (k_t + m/n_PL) a)`. -/
noncomputable def foldUnitary (nPL : ℕ) (kt : ℝ) :
    Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ :=
  fun p q =>
    if p.2 = q.2 then
      (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) *
        blochPhase (kt + (q.1 : ℝ) / (nPL : ℝ)) (p.1 : ℤ)
    else 0

/-- P2 (a): `U(k_t)ᴴ U(k_t) = I`. -/
theorem foldUnitary_conjTranspose_mul_self (nPL : ℕ) (hn : 0 < nPL) (kt : ℝ) :
    (foldUnitary (orb := orb) nPL kt)ᴴ * foldUnitary (orb := orb) nPL kt = 1 := by
  have hnR : (0 : ℝ) < (nPL : ℝ) := Nat.cast_pos.mpr hn
  have hsqrt_sq : (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) * (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) =
      ((nPL : ℂ))⁻¹ := by
    rw [← Complex.ofReal_mul, ← mul_inv, Real.mul_self_sqrt (le_of_lt hnR), Complex.ofReal_inv,
      Complex.ofReal_natCast]
  ext ⟨m₁, i⟩ ⟨m₂, j⟩
  rw [Matrix.mul_apply, Matrix.one_apply]
  rw [Fintype.sum_prod_type]
  by_cases hij : i = j
  · subst hij
    have hinner : ∀ a : Fin nPL,
        (∑ k : orb, (foldUnitary (orb := orb) nPL kt)ᴴ (m₁, i) (a, k) *
          foldUnitary (orb := orb) nPL kt (a, k) (m₂, i)) =
        ((nPL : ℂ))⁻¹ * blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (nPL : ℝ)) (a : ℤ) := by
      intro a
      rw [Finset.sum_eq_single i]
      · simp only [Matrix.conjTranspose_apply, foldUnitary, ↓reduceIte, star_mul,
          Complex.star_def, Complex.conj_ofReal]
        rw [← Complex.star_def, blochPhase_conj]
        have hph : blochPhase (kt + (m₁ : ℝ) / (nPL : ℝ)) (-(a : ℤ)) *
            blochPhase (kt + (m₂ : ℝ) / (nPL : ℝ)) (a : ℤ) =
            blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (nPL : ℝ)) (a : ℤ) := by
          unfold blochPhase
          rw [← Complex.exp_add]
          congr 1
          push_cast
          ring
        calc
          blochPhase (kt + (m₁ : ℝ) / (nPL : ℝ)) (-(a : ℤ)) *
              (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) *
              ((((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) *
                blochPhase (kt + (m₂ : ℝ) / (nPL : ℝ)) (a : ℤ))
            = ((((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) * (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ)) *
              (blochPhase (kt + (m₁ : ℝ) / (nPL : ℝ)) (-(a : ℤ)) *
                blochPhase (kt + (m₂ : ℝ) / (nPL : ℝ)) (a : ℤ)) := by ring
          _ = ((nPL : ℂ))⁻¹ * blochPhase (((m₂ : ℝ) - (m₁ : ℝ)) / (nPL : ℝ)) (a : ℤ) := by
              rw [hsqrt_sq, hph]
      · intro k _ hki
        simp [Matrix.conjTranspose_apply, foldUnitary, hki]
      · intro hi
        exact absurd (Finset.mem_univ i) hi
    simp_rw [hinner, ← Finset.mul_sum, dft_orthogonality nPL hn m₁ m₂]
    by_cases hm : m₁ = m₂
    · subst hm
      have hnC : (nPL : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hn)
      simp [hnC]
    · simp [hm]
  · have hzero : ∀ a : Fin nPL,
        (∑ k : orb, (foldUnitary (orb := orb) nPL kt)ᴴ (m₁, i) (a, k) *
          foldUnitary (orb := orb) nPL kt (a, k) (m₂, j)) = 0 := by
      intro a
      apply Finset.sum_eq_zero
      intro k _
      by_cases hki : k = i
      · subst hki
        simp [Matrix.conjTranspose_apply, foldUnitary, hij]
      · simp [Matrix.conjTranspose_apply, foldUnitary, hki]
    simp_rw [hzero]
    simp [hij]

/-- P2 (b): `U(k_t) U(k_t)ᴴ = I` (full two-sided unitarity on the finite principal-layer space). -/
theorem foldUnitary_mul_conjTranspose_self (nPL : ℕ) (hn : 0 < nPL) (kt : ℝ) :
    foldUnitary (orb := orb) nPL kt * (foldUnitary (orb := orb) nPL kt)ᴴ = 1 := by
  have hnR : (0 : ℝ) < (nPL : ℝ) := Nat.cast_pos.mpr hn
  have hsqrt_sq : (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) * (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) =
      ((nPL : ℂ))⁻¹ := by
    rw [← Complex.ofReal_mul, ← mul_inv, Real.mul_self_sqrt (le_of_lt hnR), Complex.ofReal_inv,
      Complex.ofReal_natCast]
  ext ⟨a₁, i⟩ ⟨a₂, j⟩
  rw [Matrix.mul_apply, Matrix.one_apply, Fintype.sum_prod_type]
  by_cases hij : i = j
  · subst hij
    have hinner : ∀ m : Fin nPL,
        (∑ k : orb, foldUnitary (orb := orb) nPL kt (a₁, i) (m, k) *
          (foldUnitary (orb := orb) nPL kt)ᴴ (m, k) (a₂, i)) =
        (((nPL : ℂ))⁻¹ * blochPhase kt ((a₁ : ℤ) - (a₂ : ℤ))) *
          blochPhase (((a₁ : ℝ) - (a₂ : ℝ)) / (nPL : ℝ)) (m : ℤ) := by
      intro m
      rw [Finset.sum_eq_single i]
      · simp only [Matrix.conjTranspose_apply, foldUnitary, ↓reduceIte, star_mul,
          Complex.star_def, Complex.conj_ofReal]
        rw [← Complex.star_def, blochPhase_conj]
        have hph : blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (a₁ : ℤ) *
            blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (-(a₂ : ℤ)) =
            blochPhase kt ((a₁ : ℤ) - (a₂ : ℤ)) *
              blochPhase (((a₁ : ℝ) - (a₂ : ℝ)) / (nPL : ℝ)) (m : ℤ) := by
          unfold blochPhase
          rw [← Complex.exp_add, ← Complex.exp_add]
          congr 1
          push_cast
          ring
        calc
          (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) *
              blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (a₁ : ℤ) *
              (blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (-(a₂ : ℤ)) *
                (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ))
            = ((((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ) * (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ)) *
              (blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (a₁ : ℤ) *
                blochPhase (kt + (m : ℝ) / (nPL : ℝ)) (-(a₂ : ℤ))) := by ring
          _ = (((nPL : ℂ))⁻¹ * blochPhase kt ((a₁ : ℤ) - (a₂ : ℤ))) *
                blochPhase (((a₁ : ℝ) - (a₂ : ℝ)) / (nPL : ℝ)) (m : ℤ) := by
              rw [hsqrt_sq, hph, mul_assoc]
      · intro k _ hki
        simp [Matrix.conjTranspose_apply, foldUnitary, Ne.symm hki]
      · intro hi
        exact absurd (Finset.mem_univ i) hi
    simp_rw [hinner, ← Finset.mul_sum, dft_orthogonality nPL hn a₂ a₁]
    by_cases ha : a₁ = a₂
    · subst ha
      have hnC : (nPL : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hn)
      simp [blochPhase_zero, hnC]
    · have ha' : a₂ ≠ a₁ := Ne.symm ha
      simp [ha, ha']
  · have hzero : ∀ m : Fin nPL,
        (∑ k : orb, foldUnitary (orb := orb) nPL kt (a₁, i) (m, k) *
          (foldUnitary (orb := orb) nPL kt)ᴴ (m, k) (a₂, j)) = 0 := by
      intro m
      apply Finset.sum_eq_zero
      intro k _
      by_cases hki : i = k
      · subst hki
        simp [Matrix.conjTranspose_apply, foldUnitary, Ne.symm hij]
      · simp [Matrix.conjTranspose_apply, foldUnitary, hki]
    simp_rw [hzero]
    simp [hij]

/-- Direct 1D Fourier evaluation of `H_1d` over `[-n_PL, n_PL]`:
`H_direct_1D(k) = ∑_{r=-n_PL}^{n_PL} exp(+i 2π k r) H_1d(r)`. -/
noncomputable def H_direct_1D (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ) (k : ℝ) :
    Matrix orb orb ℂ :=
  ∑ r ∈ Finset.Icc (-(nPL : ℤ)) (nPL : ℤ), blochPhase k r • H1d r

/-- Direct 3D Fourier evaluation of `H(R)` over `R_t ∈ [-n_PL, n_PL]` and `R_perp ∈ S(R_t)`
with `1/g(R)` applied once. -/
noncomputable def H_direct_3D (nPL : ℕ) (S : ℤ → Finset (ℤ × ℤ))
    (H : ℤ → ℤ × ℤ → Matrix orb orb ℂ)
    (g : ℤ → ℤ × ℤ → ℝ)
    (kt : ℝ) (kperp : ℝ × ℝ) : Matrix orb orb ℂ :=
  ∑ rt ∈ Finset.Icc (-(nPL : ℤ)) (nPL : ℤ),
    ∑ rp ∈ S rt,
      ((((g rt rp)⁻¹ : ℝ) : ℂ) * (blochPhase kt rt * blochPhase2D kperp rp)) • H rt rp

omit [Fintype orb] [DecidableEq orb] in
/-- P2 (c): Direct 3D Fourier evaluation with `1/g(R)` applied once equals the 1D Fourier sum
of the transverse-folded hopping `folded1D` (confirming single application of `1/g(R)`). -/
theorem H_direct_3D_eq_H_direct_1D (nPL : ℕ) (S : ℤ → Finset (ℤ × ℤ))
    (H : ℤ → ℤ × ℤ → Matrix orb orb ℂ)
    (g : ℤ → ℤ × ℤ → ℝ)
    (kt : ℝ) (kperp : ℝ × ℝ) :
    H_direct_3D nPL S H g kt kperp = H_direct_1D nPL (folded1D S H g kperp) kt := by
  unfold H_direct_3D H_direct_1D folded1D
  apply Finset.sum_congr rfl
  intro rt _
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro rp _
  rw [smul_smul]
  congr 1
  ring

/-- Block-diagonal folded Hamiltonian with diagonal blocks `H_direct_1D(k_t + m/n_PL)`. -/
noncomputable def H_folded_blockDiag (nPL : ℕ) (H1d : ℤ → Matrix orb orb ℂ) (kt : ℝ) :
    Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ :=
  fun p q =>
    if p.1 = q.1 then
      H_direct_1D nPL H1d (kt + (p.1 : ℝ) / (nPL : ℝ)) p.2 q.2
    else 0

/-- Helper: reindexing a sum over `Fin n` by an integer shift `c` gives `Finset.Icc c (c + n - 1)`. -/
private theorem sum_fin_shift_Icc (n : ℕ) (c : ℤ) (f : ℤ → ℂ) :
    (∑ b : Fin n, f (c + (b : ℤ))) = ∑ r ∈ Finset.Icc c (c + (n : ℤ) - 1), f r := by
  refine Finset.sum_bij (fun (b : Fin n) _ => c + (b : ℤ)) ?_ ?_ ?_ ?_
  · intro b _
    rw [Finset.mem_Icc]
    have hb0 : (0 : ℤ) ≤ (b : ℤ) := Int.natCast_nonneg b.val
    have hbN : (b : ℤ) < (n : ℤ) := Int.ofNat_lt.mpr b.isLt
    omega
  · intro b₁ _ b₂ _ h
    have : (b₁ : ℤ) = (b₂ : ℤ) := by omega
    exact Fin.ext (Nat.cast_injective this)
  · intro r hr
    rw [Finset.mem_Icc] at hr
    refine ⟨⟨(r - c).toNat, ?_⟩, Finset.mem_univ _, ?_⟩
    · omega
    · simp only [Int.toNat_of_nonneg (by omega : 0 ≤ r - c)]
      ring
  · intro _ _
    rfl

/-- Helper: splitting `Icc lo hi` at an interior cut `mid` with `lo - 1 ≤ mid ≤ hi`. -/
private theorem sum_Icc_union_consecutive {lo mid hi : ℤ}
    (h1 : lo ≤ mid + 1) (h2 : mid ≤ hi) (f : ℤ → ℂ) :
    (∑ r ∈ Finset.Icc lo mid, f r) + (∑ r ∈ Finset.Icc (mid + 1) hi, f r) =
      ∑ r ∈ Finset.Icc lo hi, f r := by
  have hdisj : Disjoint (Finset.Icc lo mid) (Finset.Icc (mid + 1) hi) := by
    rw [Finset.disjoint_left]
    intro r hr1 hr2
    rw [Finset.mem_Icc] at hr1 hr2
    omega
  rw [← Finset.sum_union hdisj]
  congr 1
  ext r
  simp only [Finset.mem_union, Finset.mem_Icc]
  omega

/-- Key intertwining identity `H_PL(k_t) * U(k_t) = U(k_t) * blockdiag H_direct_1D(k_t + m/n_PL)`. -/
theorem H_PL_mul_foldUnitary (nPL : ℕ) (hn : 0 < nPL)
    (H1d : ℤ → Matrix orb orb ℂ)
    (hHerm : ∀ r, (H1d (-r))ᴴ = H1d r)
    (hSupp : ∀ r : ℤ, (nPL : ℤ) < |r| → H1d r = 0)
    (kt : ℝ) :
    H_PL nPL H1d kt * foldUnitary (orb := orb) nPL kt =
      foldUnitary (orb := orb) nPL kt * H_folded_blockDiag nPL H1d kt := by
  have hH10 := H01_block_conjTranspose_eq_H10 nPL H1d hHerm
  ext ⟨a, i⟩ ⟨m, j⟩
  rw [Matrix.mul_apply, Matrix.mul_apply, Fintype.sum_prod_type, Fintype.sum_prod_type]
  set km : ℝ := kt + (m : ℝ) / (nPL : ℝ)
  set c_norm : ℂ := (((Real.sqrt (nPL : ℝ))⁻¹ : ℝ) : ℂ)
  -- Simplify RHS: only `b = a` and `k = i` contribute to `foldUnitary (a, i) (b, k) * H_folded_blockDiag (b, k) (m, j)`
  have hRHS :
      (∑ b : Fin nPL, ∑ k : orb,
        foldUnitary (orb := orb) nPL kt (a, i) (b, k) *
          H_folded_blockDiag nPL H1d kt (b, k) (m, j)) =
      c_norm * blochPhase km (a : ℤ) * H_direct_1D nPL H1d km i j := by
    rw [Finset.sum_eq_single m]
    · rw [Finset.sum_eq_single i]
      · simp [foldUnitary, H_folded_blockDiag, c_norm, km]
      · intro k _ hki
        simp [foldUnitary, Ne.symm hki]
      · intro hi
        exact absurd (Finset.mem_univ i) hi
    · intro b _ hbm
      apply Finset.sum_eq_zero
      intro k _
      simp [H_folded_blockDiag, hbm]
    · intro hm
      exact absurd (Finset.mem_univ m) hm
  rw [hRHS]
  -- Simplify LHS: in `foldUnitary (b, k) (m, j)`, only `k = j` survives
  have hLHS_k : ∀ b : Fin nPL,
      (∑ k : orb, H_PL nPL H1d kt (a, i) (b, k) *
        foldUnitary (orb := orb) nPL kt (b, k) (m, j)) =
      c_norm * blochPhase km (a : ℤ) * (
        blochPhase km ((b : ℤ) - (a : ℤ)) * H1d ((b : ℤ) - (a : ℤ)) i j +
        blochPhase km ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) * H1d ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j +
        blochPhase km (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) * H1d (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j) := by
    intro b
    rw [Finset.sum_eq_single j]
    · simp only [H_PL, hH10, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
        H00_block, H01_block, H10_block, foldUnitary, ↓reduceIte]
      have hp0 : blochPhase km (b : ℤ) =
          blochPhase km (a : ℤ) * blochPhase km ((b : ℤ) - (a : ℤ)) := by
        rw [← blochPhase_add]
        congr 1; ring
      have hp1 : blochPhase kt (nPL : ℤ) * blochPhase km (b : ℤ) =
          blochPhase km (a : ℤ) * blochPhase km ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) := by
        have hfold := blochPhase_folded_layer nPL hn kt m 1
        simp only [one_mul] at hfold
        rw [← hfold, ← blochPhase_add, ← blochPhase_add]
        congr 1; ring
      have hpm1 : blochPhase kt (-(nPL : ℤ)) * blochPhase km (b : ℤ) =
          blochPhase km (a : ℤ) * blochPhase km (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) := by
        have hfold := blochPhase_folded_layer nPL hn kt m (-1)
        simp only [neg_mul, one_mul] at hfold
        rw [← hfold, ← blochPhase_add, ← blochPhase_add]
        congr 1; ring
      calc
        (H1d ((b : ℤ) - (a : ℤ)) i j +
            blochPhase kt (nPL : ℤ) * H1d ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j +
            blochPhase kt (-(nPL : ℤ)) * H1d (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j) *
            (c_norm * blochPhase km (b : ℤ))
          = c_norm * (
              blochPhase km (b : ℤ) * H1d ((b : ℤ) - (a : ℤ)) i j +
              (blochPhase kt (nPL : ℤ) * blochPhase km (b : ℤ)) *
                H1d ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j +
              (blochPhase kt (-(nPL : ℤ)) * blochPhase km (b : ℤ)) *
                H1d (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j) := by ring
        _ = c_norm * blochPhase km (a : ℤ) * (
              blochPhase km ((b : ℤ) - (a : ℤ)) * H1d ((b : ℤ) - (a : ℤ)) i j +
              blochPhase km ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) *
                H1d ((nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j +
              blochPhase km (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) *
                H1d (-(nPL : ℤ) + (b : ℤ) - (a : ℤ)) i j) := by
            rw [hp1, hpm1, hp0]; ring
    · intro k _ hkj
      simp [foldUnitary, hkj]
    · intro hj
      exact absurd (Finset.mem_univ j) hj
  simp_rw [hLHS_k, ← Finset.mul_sum]
  congr 1
  -- Merge the three Fin nPL sums into one contiguous interval `Icc (-nPL - a) (2*nPL - 1 - a)`
  set f : ℤ → ℂ := fun r => blochPhase km r * H1d r i j
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hs0 : (∑ b : Fin nPL, f ((b : ℤ) - (a : ℤ))) =
      ∑ r ∈ Finset.Icc (-(a : ℤ)) (-(a : ℤ) + (nPL : ℤ) - 1), f r := by
    have heq : ∀ b : Fin nPL, (b : ℤ) - (a : ℤ) = -(a : ℤ) + (b : ℤ) := fun _ => by ring
    simp_rw [heq]
    exact sum_fin_shift_Icc nPL (-(a : ℤ)) f
  have hs1 : (∑ b : Fin nPL, f ((nPL : ℤ) + (b : ℤ) - (a : ℤ))) =
      ∑ r ∈ Finset.Icc ((nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r := by
    have heq : ∀ b : Fin nPL, (nPL : ℤ) + (b : ℤ) - (a : ℤ) = ((nPL : ℤ) - (a : ℤ)) + (b : ℤ) :=
      fun _ => by ring
    simp_rw [heq]
    exact sum_fin_shift_Icc nPL ((nPL : ℤ) - (a : ℤ)) f
  have hsm1 : (∑ b : Fin nPL, f (-(nPL : ℤ) + (b : ℤ) - (a : ℤ))) =
      ∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) (-(nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r := by
    have heq : ∀ b : Fin nPL, -(nPL : ℤ) + (b : ℤ) - (a : ℤ) = (-(nPL : ℤ) - (a : ℤ)) + (b : ℤ) :=
      fun _ => by ring
    simp_rw [heq]
    exact sum_fin_shift_Icc nPL (-(nPL : ℤ) - (a : ℤ)) f
  change (∑ b : Fin nPL, f ((b : ℤ) - (a : ℤ))) +
      (∑ b : Fin nPL, f ((nPL : ℤ) + (b : ℤ) - (a : ℤ))) +
      (∑ b : Fin nPL, f (-(nPL : ℤ) + (b : ℤ) - (a : ℤ))) =
    H_direct_1D nPL H1d km i j
  rw [hs0, hs1, hsm1]
  have ha0 : (0 : ℤ) ≤ (a : ℤ) := Int.natCast_nonneg a.val
  have haN : (a : ℤ) < (nPL : ℤ) := Int.ofNat_lt.mpr a.isLt
  have hmerge1 :
      (∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) (-(nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r) +
      (∑ r ∈ Finset.Icc (-(a : ℤ)) (-(a : ℤ) + (nPL : ℤ) - 1), f r) =
      ∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) (-(a : ℤ) + (nPL : ℤ) - 1), f r := by
    have hmid : -(nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1 + 1 = -(a : ℤ) := by ring
    simpa [hmid] using
      sum_Icc_union_consecutive
        (lo := -(nPL : ℤ) - (a : ℤ))
        (mid := -(nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1)
        (hi := -(a : ℤ) + (nPL : ℤ) - 1)
        (by omega) (by omega) f
  have hmerge2 :
      (∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) (-(a : ℤ) + (nPL : ℤ) - 1), f r) +
      (∑ r ∈ Finset.Icc ((nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r) =
      ∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r := by
    have hmid : -(a : ℤ) + (nPL : ℤ) - 1 + 1 = (nPL : ℤ) - (a : ℤ) := by ring
    simpa [hmid] using
      sum_Icc_union_consecutive
        (lo := -(nPL : ℤ) - (a : ℤ))
        (mid := -(a : ℤ) + (nPL : ℤ) - 1)
        (hi := (nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1)
        (by omega) (by omega) f
  have hrearr :
      (∑ r ∈ Finset.Icc (-(a : ℤ)) (-(a : ℤ) + (nPL : ℤ) - 1), f r) +
      (∑ r ∈ Finset.Icc ((nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r) +
      (∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) (-(nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r) =
      ∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r := by
    rw [← hmerge2, ← hmerge1]
    ring
  rw [hrearr]
  -- Drop all `r` outside `[-nPL, nPL]` where `H1d r = 0`
  have hsub : Finset.Icc (-(nPL : ℤ)) (nPL : ℤ) ⊆
      Finset.Icc (-(nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1) := by
    intro r hr
    rw [Finset.mem_Icc] at hr ⊢
    omega
  have hdrop :
      (∑ r ∈ Finset.Icc (-(nPL : ℤ) - (a : ℤ)) ((nPL : ℤ) - (a : ℤ) + (nPL : ℤ) - 1), f r) =
      ∑ r ∈ Finset.Icc (-(nPL : ℤ)) (nPL : ℤ), f r := by
    symm
    apply Finset.sum_subset hsub
    intro r _ hrnot
    rw [Finset.mem_Icc] at hrnot
    have hgt : (nPL : ℤ) < |r| := by
      rcases lt_or_ge r (-(nPL : ℤ)) with hlt | hge
      · have : (nPL : ℤ) < -r := by omega
        exact lt_of_lt_of_le this (neg_le_abs r)
      · have : (nPL : ℤ) < r := by omega
        exact lt_of_lt_of_le this (le_abs_self r)
    simp [f, hSupp r hgt]
  rw [hdrop]
  unfold H_direct_1D
  simp [Matrix.sum_apply, f]

/-- P2 (d): **Exact Unitary Bloch-Folding Equivalence.**
Under Hermiticity and exact principal-layer support (`|r| > n_PL → H_1d(r) = 0`),
`U(k_t)ᴴ H_PL(k_t) U(k_t) = blockdiag_{m=0..n_PL-1} H_direct_1D(k_t + m/n_PL)`. -/
theorem principalLayer_unitary_bloch_folding_equivalence (nPL : ℕ) (hn : 0 < nPL)
    (H1d : ℤ → Matrix orb orb ℂ)
    (hHerm : ∀ r, (H1d (-r))ᴴ = H1d r)
    (hSupp : ∀ r : ℤ, (nPL : ℤ) < |r| → H1d r = 0)
    (kt : ℝ) :
    (foldUnitary (orb := orb) nPL kt)ᴴ * H_PL nPL H1d kt * foldUnitary (orb := orb) nPL kt =
      H_folded_blockDiag nPL H1d kt := by
  calc
    (foldUnitary (orb := orb) nPL kt)ᴴ * H_PL nPL H1d kt * foldUnitary (orb := orb) nPL kt
      = (foldUnitary (orb := orb) nPL kt)ᴴ *
          (H_PL nPL H1d kt * foldUnitary (orb := orb) nPL kt) := by rw [Matrix.mul_assoc]
    _ = (foldUnitary (orb := orb) nPL kt)ᴴ *
          (foldUnitary (orb := orb) nPL kt * H_folded_blockDiag nPL H1d kt) := by
            rw [H_PL_mul_foldUnitary nPL hn H1d hHerm hSupp kt]
    _ = ((foldUnitary (orb := orb) nPL kt)ᴴ * foldUnitary (orb := orb) nPL kt) *
          H_folded_blockDiag nPL H1d kt := by rw [← Matrix.mul_assoc]
    _ = H_folded_blockDiag nPL H1d kt := by
            rw [foldUnitary_conjTranspose_mul_self nPL hn kt, Matrix.one_mul]

/-- Embed an orbital vector `v : orb → ℂ` into folded branch `m : Fin nPL`. -/
def embedBranch (nPL : ℕ) (m : Fin nPL) (v : orb → ℂ) : Fin nPL × orb → ℂ :=
  fun p => if p.1 = m then v p.2 else 0

/-- P2 (e): Exact eigenpair lifting from unfolded `H_direct_1D(k_t + m/n_PL)` to `H_PL(k_t)`:
every eigenpair `(λ, v)` lifts via `w = U(k_t) (embedBranch m v)` to an exact eigenpair
`(λ, w)` of `H_PL(k_t)` with identical Euclidean norm `‖w‖² = ‖v‖²`. -/
theorem principalLayer_eigenpair_of_unfolded (nPL : ℕ) (hn : 0 < nPL)
    (H1d : ℤ → Matrix orb orb ℂ)
    (hHerm : ∀ r, (H1d (-r))ᴴ = H1d r)
    (hSupp : ∀ r : ℤ, (nPL : ℤ) < |r| → H1d r = 0)
    (kt : ℝ) (m : Fin nPL) (v : orb → ℂ) (lam : ℂ)
    (heig : H_direct_1D nPL H1d (kt + (m : ℝ) / (nPL : ℝ)) *ᵥ v = lam • v) :
    let w := foldUnitary (orb := orb) nPL kt *ᵥ embedBranch nPL m v
    H_PL nPL H1d kt *ᵥ w = lam • w ∧ normSqC w = normSqC v := by
  intro w
  have hblock : H_folded_blockDiag nPL H1d kt *ᵥ embedBranch nPL m v =
      lam • embedBranch nPL m v := by
    ext ⟨m', i⟩
    simp only [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Pi.smul_apply, smul_eq_mul,
      embedBranch, H_folded_blockDiag]
    by_cases hEq : m' = m
    · subst hEq
      rw [Finset.sum_eq_single m']
      · simp only [↓reduceIte]
        have hi := congrFun heig i
        simpa [Matrix.mulVec, dotProduct] using hi
      · intro k _ hkm
        simp [hkm]
      · intro hm
        exact absurd (Finset.mem_univ m') hm
    · simp only [hEq, ↓reduceIte, mul_zero]
      apply Finset.sum_eq_zero
      intro k _
      apply Finset.sum_eq_zero
      intro j _
      by_cases hkm : k = m
      · subst hkm
        simp [hEq]
      · simp [hkm]
  constructor
  · dsimp [w]
    rw [Matrix.mulVec_mulVec, H_PL_mul_foldUnitary nPL hn H1d hHerm hSupp kt,
      ← Matrix.mulVec_mulVec, hblock, Matrix.mulVec_smul]
  · -- Norm preservation from unitarity `Uᴴ U = I`
    have hinner :
        (∑ p : Fin nPL × orb, star (w p) * w p) =
        ∑ p : Fin nPL × orb, star (embedBranch nPL m v p) * embedBranch nPL m v p := by
      have h1 : ∀ (U : Matrix (Fin nPL × orb) (Fin nPL × orb) ℂ) (x : Fin nPL × orb → ℂ),
          Uᴴ * U = 1 →
          (∑ p, star ((U *ᵥ x) p) * (U *ᵥ x) p) = ∑ p, star (x p) * x p := by
        intro U x hU
        have hadj : ∀ (u v : Fin nPL × orb → ℂ),
            (∑ p, star (u p) * (U *ᵥ v) p) = ∑ q, star ((Uᴴ *ᵥ u) q) * v q := by
          intro u v
          simp only [Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply,
            Finset.mul_sum, Finset.sum_mul, star_sum, star_mul, star_star]
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intro q _
          apply Finset.sum_congr rfl
          intro p _
          ring
        calc
          ∑ p, star ((U *ᵥ x) p) * (U *ᵥ x) p
            = ∑ q, star ((Uᴴ *ᵥ (U *ᵥ x)) q) * x q := hadj (U *ᵥ x) x
          _ = ∑ q, star (((Uᴴ * U) *ᵥ x) q) * x q := by simp_rw [Matrix.mulVec_mulVec]
          _ = ∑ q, star (x q) * x q := by rw [hU, Matrix.one_mulVec]
      exact h1 (foldUnitary (orb := orb) nPL kt) (embedBranch nPL m v)
        (foldUnitary_conjTranspose_mul_self nPL hn kt)
    have hre := congrArg Complex.re hinner
    have hnorm_eq : ∀ (x : Fin nPL × orb → ℂ),
        (∑ p : Fin nPL × orb, star (x p) * x p).re = normSqC x := by
      intro x
      unfold normSqC
      rw [Complex.re_sum]
      apply Finset.sum_congr rfl
      intro p _
      rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.ofReal_re]
    rw [hnorm_eq w, hnorm_eq (embedBranch nPL m v)] at hre
    rw [hre]
    unfold normSqC
    rw [Fintype.sum_prod_type, Finset.sum_eq_single m]
    · simp [embedBranch]
    · intro k _ hkm
      simp [embedBranch, hkm]
    · intro hm
      exact absurd (Finset.mem_univ m) hm

end SectionP2

/-! ## Section P3: Normalized `k_perp`-mesh averaging bounds -/

section SectionP3

variable {ι : Type*} [Fintype ι]

/-- Weighted `k_perp`-mesh average `∑ q, w q * f q`. -/
def kperpAvg (w f : ι → ℝ) : ℝ :=
  ∑ q, w q * f q

/-- P3 (a): Normalized non-negative weights preserve `0 ≤ T_avg ≤ N_avg`. -/
theorem kperp_avg_transmission_bounds (w T : ι → ℝ) (N : ι → ℕ)
    (hw_nonneg : ∀ q, 0 ≤ w q)
    (hT_nonneg : ∀ q, 0 ≤ T q)
    (hT_le : ∀ q, T q ≤ (N q : ℝ)) :
    0 ≤ kperpAvg w T ∧ kperpAvg w T ≤ kperpAvg w (fun q => (N q : ℝ)) := by
  unfold kperpAvg
  constructor
  · exact Finset.sum_nonneg (fun q _ => mul_nonneg (hw_nonneg q) (hT_nonneg q))
  · exact Finset.sum_le_sum (fun q _ => mul_le_mul_of_nonneg_left (hT_le q) (hw_nonneg q))

/-- P3 (b): `k_perp`-averaged transmission is bounded above by the maximum channel count
across the mesh: `0 ≤ T_avg ≤ N_max`. -/
theorem kperp_avg_transmission_le_max_channels (w T : ι → ℝ) (N : ι → ℕ) (N_max : ℕ)
    (hw_nonneg : ∀ q, 0 ≤ w q)
    (hw_sum : ∑ q, w q = 1)
    (hT_nonneg : ∀ q, 0 ≤ T q)
    (hT_le : ∀ q, T q ≤ (N q : ℝ))
    (hN_max : ∀ q, N q ≤ N_max) :
    0 ≤ kperpAvg w T ∧ kperpAvg w T ≤ (N_max : ℝ) := by
  have hb := kperp_avg_transmission_bounds w T N hw_nonneg hT_nonneg hT_le
  refine ⟨hb.1, le_trans hb.2 ?_⟩
  unfold kperpAvg
  calc
    ∑ q, w q * (N q : ℝ)
      ≤ ∑ q, w q * (N_max : ℝ) :=
        Finset.sum_le_sum (fun q _ =>
          mul_le_mul_of_nonneg_left (Nat.cast_le.mpr (hN_max q)) (hw_nonneg q))
    _ = (∑ q, w q) * (N_max : ℝ) := by rw [Finset.sum_mul]
    _ = (N_max : ℝ) := by rw [hw_sum, one_mul]

/-- P3 (c): Constant integer channel count across `k_perp` is preserved identically by
normalized `k_perp`-mesh averaging. -/
theorem kperp_avg_preserves_constant_channels (w T : ι → ℝ) (c : ℕ)
    (hw_sum : ∑ q, w q = 1)
    (hconst : ∀ q, T q = (c : ℝ)) :
    kperpAvg w T = (c : ℝ) := by
  unfold kperpAvg
  simp_rw [hconst]
  rw [← Finset.sum_mul, hw_sum, one_mul]

/-- P3 (d): Uniform `1/N_perp` averaging over any nonempty transverse mesh satisfies both
the `[0, max_k N_ch(k)]` bound and exact constant preservation. -/
theorem kperp_uniform_avg_bounds_and_constant [Nonempty ι] (T : ι → ℝ) (N : ι → ℕ)
    (hT_nonneg : ∀ q, 0 ≤ T q)
    (hT_le : ∀ q, T q ≤ (N q : ℝ)) :
    let w : ι → ℝ := fun _ => ((Fintype.card ι : ℝ))⁻¹
    let N_max : ℕ := Finset.univ.sup N
    (0 ≤ kperpAvg w T ∧ kperpAvg w T ≤ (N_max : ℝ)) ∧
    (∀ c : ℕ, (∀ q, T q = (c : ℝ)) → kperpAvg w T = (c : ℝ)) := by
  intro w N_max
  have hcard_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hw_nonneg : ∀ q : ι, 0 ≤ w q := fun _ => inv_nonneg.mpr (le_of_lt hcard_pos)
  have hw_sum : ∑ q : ι, w q = 1 := by
    dsimp only [w]
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ (ne_of_gt hcard_pos)]
  have hN_max : ∀ q : ι, N q ≤ N_max := fun q => Finset.le_sup (Finset.mem_univ q)
  exact ⟨kperp_avg_transmission_le_max_channels w T N N_max hw_nonneg hw_sum hT_nonneg hT_le hN_max,
    fun c hc => kperp_avg_preserves_constant_channels w T c hw_sum hc⟩

end SectionP3

/-! ## Section P4: Owner-mandated scalar chain (`t_1 = 1/2, t_2 = 1`) exact two-mode proof -/

section SectionP4

/-- Unfolded single-band dispersion `E(κ) = cos κ + 2 cos(2κ)` for the owner-mandated scalar chain
(`onsite = 0, t_1 = 1/2, t_2 = 1`). -/
noncomputable def scalarChainDispersion (κ : ℝ) : ℝ :=
  Real.cos κ + 2 * Real.cos (2 * κ)

/-- P4 (a): Polynomial identity in `cos κ`: `E(κ) = 4 cos²κ + cos κ - 2`. -/
theorem scalarChainDispersion_eq_poly (κ : ℝ) :
    scalarChainDispersion κ = 4 * (Real.cos κ) ^ 2 + Real.cos κ - 2 := by
  unfold scalarChainDispersion
  rw [Real.cos_two_mul]
  ring

/-- P4 (b): Exact global energy bounds `-33/16 ≤ E(κ) ≤ 3`. -/
theorem scalarChainDispersion_bounds (κ : ℝ) :
    -(33 / 16 : ℝ) ≤ scalarChainDispersion κ ∧ scalarChainDispersion κ ≤ 3 := by
  rw [scalarChainDispersion_eq_poly]
  have hc1 : -1 ≤ Real.cos κ := Real.neg_one_le_cos κ
  have hc2 : Real.cos κ ≤ 1 := Real.cos_le_one κ
  constructor
  · have hsq : 0 ≤ (2 * Real.cos κ + 1 / 4) ^ 2 := sq_nonneg _
    linarith
  · nlinarith

/-- P4 (c): Exact group velocity `dE/dκ = -sin κ (1 + 8 cos κ)`. -/
theorem scalarChainDispersion_hasDerivAt (κ : ℝ) :
    HasDerivAt scalarChainDispersion (-Real.sin κ * (1 + 8 * Real.cos κ)) κ := by
  unfold scalarChainDispersion
  have h1 : HasDerivAt Real.cos (-Real.sin κ) κ := Real.hasDerivAt_cos κ
  have h2a : HasDerivAt (fun x : ℝ => 2 * x) 2 κ := by
    simpa using (hasDerivAt_id κ).const_mul (2 : ℝ)
  have h2b : HasDerivAt (fun x : ℝ => Real.cos (2 * x)) (-Real.sin (2 * κ) * 2) κ :=
    (Real.hasDerivAt_cos (2 * κ)).comp κ h2a
  have h2 : HasDerivAt (fun x : ℝ => 2 * Real.cos (2 * x)) (2 * (-Real.sin (2 * κ) * 2)) κ :=
    h2b.const_mul 2
  have hsum := h1.add h2
  convert hsum using 1
  rw [Real.sin_two_mul]
  ring

/-- P4 (d): At `E = 0`, the single unfolded band `E(κ) = cos κ + 2 cos(2κ)` has TWO distinct
right-moving (`dE/dκ > 0`) propagating roots in `(-π, π]`:
`κ₁ = -arccos((-1 + √33)/8) ∈ (-π, 0)` and `κ₂ = arccos((-1 - √33)/8) ∈ (0, π)`. -/
theorem scalarChain_two_right_moving_roots_at_zero :
    let c₁ : ℝ := (-1 + Real.sqrt 33) / 8
    let c₂ : ℝ := (-1 - Real.sqrt 33) / 8
    let κ₁ : ℝ := -Real.arccos c₁
    let κ₂ : ℝ := Real.arccos c₂
    κ₁ ∈ Set.Ioo (-Real.pi) 0 ∧
    κ₂ ∈ Set.Ioo 0 Real.pi ∧
    κ₁ ≠ κ₂ ∧
    scalarChainDispersion κ₁ = 0 ∧
    scalarChainDispersion κ₂ = 0 ∧
    0 < -Real.sin κ₁ * (1 + 8 * Real.cos κ₁) ∧
    0 < -Real.sin κ₂ * (1 + 8 * Real.cos κ₂) := by
  intro c₁ c₂ κ₁ κ₂
  have hsq33 : (Real.sqrt 33) ^ 2 = 33 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 33)
  have hsqrt_gt5 : 5 < Real.sqrt 33 := by
    have : Real.sqrt 25 < Real.sqrt 33 := Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    have h25 : Real.sqrt 25 = 5 := by
      rw [show (25 : ℝ) = 5 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    linarith
  have hsqrt_lt6 : Real.sqrt 33 < 6 := by
    have : Real.sqrt 33 < Real.sqrt 36 := Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    have h36 : Real.sqrt 36 = 6 := by
      rw [show (36 : ℝ) = 6 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    linarith
  have hc1_lo : -1 < c₁ := by dsimp [c₁]; linarith
  have hc1_hi : c₁ < 1 := by dsimp [c₁]; linarith
  have hc2_lo : -1 < c₂ := by dsimp [c₂]; linarith
  have hc2_hi : c₂ < 1 := by dsimp [c₂]; linarith
  have hcos1 : Real.cos κ₁ = c₁ := by
    dsimp [κ₁]
    rw [Real.cos_neg, Real.cos_arccos (le_of_lt hc1_lo) (le_of_lt hc1_hi)]
  have hcos2 : Real.cos κ₂ = c₂ := by
    dsimp [κ₂]
    exact Real.cos_arccos (le_of_lt hc2_lo) (le_of_lt hc2_hi)
  have harccos1_pos : 0 < Real.arccos c₁ :=
    Real.arccos_pos.mpr hc1_hi
  have harccos1_lt_pi : Real.arccos c₁ < Real.pi :=
    Real.arccos_lt_pi.mpr hc1_lo
  have harccos2_pos : 0 < Real.arccos c₂ :=
    Real.arccos_pos.mpr hc2_hi
  have harccos2_lt_pi : Real.arccos c₂ < Real.pi :=
    Real.arccos_lt_pi.mpr hc2_lo
  have hsin_arccos1_pos : 0 < Real.sin (Real.arccos c₁) :=
    Real.sin_pos_of_pos_of_lt_pi harccos1_pos harccos1_lt_pi
  have hsin_arccos2_pos : 0 < Real.sin (Real.arccos c₂) :=
    Real.sin_pos_of_pos_of_lt_pi harccos2_pos harccos2_lt_pi
  refine ⟨⟨by linarith, by linarith⟩, ⟨harccos2_pos, harccos2_lt_pi⟩, by linarith, ?_, ?_, ?_, ?_⟩
  · rw [scalarChainDispersion_eq_poly, hcos1]
    dsimp [c₁]
    nlinarith [hsq33]
  · rw [scalarChainDispersion_eq_poly, hcos2]
    dsimp [c₂]
    nlinarith [hsq33]
  · rw [hcos1]
    have hsin1 : Real.sin κ₁ = -Real.sin (Real.arccos c₁) := by
      dsimp [κ₁]; exact Real.sin_neg _
    rw [hsin1]
    have hfac : 1 + 8 * c₁ = Real.sqrt 33 := by dsimp [c₁]; ring
    rw [hfac]
    have : - -Real.sin (Real.arccos c₁) * Real.sqrt 33 =
        Real.sin (Real.arccos c₁) * Real.sqrt 33 := by ring
    rw [this]
    exact mul_pos hsin_arccos1_pos (by linarith)
  · rw [hcos2]
    have hfac : 1 + 8 * c₂ = -Real.sqrt 33 := by dsimp [c₂]; ring
    rw [hfac]
    have : -Real.sin (Real.arccos c₂) * -Real.sqrt 33 =
        Real.sin (Real.arccos c₂) * Real.sqrt 33 := by ring
    rw [this]
    exact mul_pos hsin_arccos2_pos (by linarith)

end SectionP4

/-! ## Axiom Audits (`scripts/check_lean.sh`) -/

#print axioms folded1D_conjTranspose
#print axioms folded1D_zero_hermitian
#print axioms H00_block_hermitian
#print axioms H01_block_conjTranspose_eq_H10
#print axioms H_PL_hermitian
#print axioms nextNearest_principalLayer_zero
#print axioms foldUnitary_conjTranspose_mul_self
#print axioms foldUnitary_mul_conjTranspose_self
#print axioms H_direct_3D_eq_H_direct_1D
#print axioms principalLayer_unitary_bloch_folding_equivalence
#print axioms principalLayer_eigenpair_of_unfolded
#print axioms kperp_avg_transmission_bounds
#print axioms kperp_avg_transmission_le_max_channels
#print axioms kperp_avg_preserves_constant_channels
#print axioms kperp_uniform_avg_bounds_and_constant
#print axioms scalarChainDispersion_eq_poly
#print axioms scalarChainDispersion_bounds
#print axioms scalarChainDispersion_hasDerivAt
#print axioms scalarChain_two_right_moving_roots_at_zero

end BaandiMath.NegfPrincipalLayer
