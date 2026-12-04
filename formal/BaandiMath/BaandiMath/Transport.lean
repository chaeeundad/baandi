import BaandiMath.GrandCanonical

/-!
# BAANDI Transport T1 (CRTA Linearized Boltzmann Transport) — Formal Mathematical Verification

Machine-checked Lean 4 + Mathlib proofs of the exact algebraic and operator-order
properties of the CRTA linearized Boltzmann transport moments and tensors under
explicitly stated hypotheses (ADR 0071, `crates/dft-response/src/transport.rs`):

1. **Overflow-safe Fermi–Dirac derivative kernel (`minusDfDe`)**:
   - Exact equivalence between the `exp(-|x|)` branch-free formula
     `t / (kT * (1 + t)^2)` (`crates/dft-response/src/transport.rs:minus_df_de_au`)
     and `(1 / kT) * f * (1 - f)` (`BaandiMath.GrandCanonical.fdFrac`),
   - Strict positivity `minusDfDe kT de > 0` for all `kT > 0` and `de ∈ ℝ`.
2. **Transport moment symmetry**:
   - `L_m(a, b) = L_m(b, a)` for every moment order `m : ℕ` (`moment_symm`).
3. **Positive semidefiniteness of `L_0` and all even moments `L_{2k}`**:
   - Exact quadratic-form identity (`moment_bilinear`, `moment_quad_form`),
   - Positive semidefiniteness `uᵀ L_{2k} u ≥ 0` (`moment_even_psd`) and
     `uᵀ L_0 u ≥ 0` (`moment_zero_psd`) under `Ω > 0`, `w_i ≥ 0`, `therm_i ≥ 0`,
   - Non-negativity of electrical conductivity `σ / τ = e² L_0 ⪰ 0` (`sigma_over_tau_psd`),
   - Exact nullspace characterization (`moment_zero_quad_eq_zero_iff`): under
     strictly positive weights and thermal factors, `uᵀ L_0 u = 0` iff `u ⟂ v_i`
     for every state `i`.
4. **Open-circuit linear system `L_0 X = L_1` and Schur complement `K = L_2 - L_1 X`**:
   - Symmetry `K(a, b) = K(b, a)` directly from `L_0 X = L_1` without forming
     `L_0⁻¹` (`schur_complement_symm`),
   - Exact quadratic-form factorization (`schur_complement_quad_form`):
     `uᵀ (L_2 - L_1 X) u = (2 / Ω) ∑_i w_i therm_i (δ_i (u · v_i) - (X u) · v_i)²`,
   - Positive semidefiniteness `uᵀ (L_2 - L_1 X) u ≥ 0` (`schur_complement_psd`),
     certifying the Second Law of Thermodynamics `κ_e / τ ⪰ 0` directly from the
     linear-system formulation `L_0 X = L_1`.

## Verification Boundary (Lean vs. Rust)
These Lean proofs verify exact real-number (`ℝ`) algebraic identities under the
explicit hypotheses above (`Ω > 0`, `kT > 0`, `w_i ≥ 0`, exact `L_0 X = L_1`).
They do **not** validate floating-point (`f64`) rounding, DFT Hamiltonian
construction, k-mesh convergence, or material results, which are validated
independently by Rust tests (`dft-response/tests/transport.rs`,
`dft-engine/tests/transport.rs`, `dft-cli/tests/transport_t1.rs`) and bulk Na
/ BoltzTraP2 comparisons (`docs/validation/transport-t1-crta.md`).

All theorems are proved with zero `sorry` and zero custom `axiom` declarations.
-/

namespace BaandiMath.Transport

open BaandiMath.GrandCanonical

/-!
## Section 1: Overflow-Safe Fermi–Dirac Derivative Kernel
-/

/-- Overflow-safe Fermi–Dirac derivative `-∂f/∂ε = t / (kT * (1 + t)^2)`
with `t = exp(-|de / kT|)`, matching `dft_response::transport::minus_df_de_au`. -/
noncomputable def minusDfDe (kT de : ℝ) : ℝ :=
  let t := Real.exp (-|de / kT|)
  t / (kT * (1 + t) ^ 2)

/-- Strict positivity of `-∂f/∂ε` for every positive temperature `kT > 0`. -/
theorem minusDfDe_pos {kT de : ℝ} (hkT : 0 < kT) : 0 < minusDfDe kT de := by
  unfold minusDfDe
  dsimp only
  have ht : 0 < Real.exp (-|de / kT|) := Real.exp_pos _
  positivity

/-- Exact equivalence between BAANDI's overflow-safe `minus_df_de_au` and the
standard logistic derivative `(1 / kT) * f * (1 - f)`. -/
theorem minusDfDe_eq_logistic {kT de : ℝ} (hkT : 0 < kT) :
    minusDfDe kT de = (1 / kT) * fdFrac (de / kT) * (1 - fdFrac (de / kT)) := by
  unfold minusDfDe fdFrac
  dsimp only
  have ht : 0 < Real.exp (-|de / kT|) := Real.exp_pos _
  have hden : 1 + Real.exp (-|de / kT|) ≠ 0 := ne_of_gt (by linarith)
  have hkT_ne : kT ≠ 0 := ne_of_gt hkT
  split_ifs
  · field_simp [hden, hkT_ne]
  · field_simp [hden, hkT_ne]
    ring

/-!
## Section 2: Transport Moment Symmetry and Bilinear Form
-/

/-- Non-magnetic CRTA transport moment tensor of order `m`:
`L_m(a, b) = (2 / Ω) ∑_i w_i * therm_i * δ_i^m * v_{i,a} * v_{i,b}`. -/
noncomputable def moment {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (m : ℕ) (a b : Fin d) : ℝ :=
  (2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ m * (v i a * v i b)

/-- Every transport moment tensor `L_m` is symmetric (`L_m^T = L_m`). -/
theorem moment_symm {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (m : ℕ) (a b : Fin d) :
    moment omega w v delta therm m a b = moment omega w v delta therm m b a := by
  unfold moment
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring

private lemma outer_bilinear {d : ℕ} (u y v : Fin d → ℝ) :
    ∑ a : Fin d, ∑ b : Fin d, u a * (v a * v b) * y b =
      (∑ a : Fin d, u a * v a) * (∑ b : Fin d, y b * v b) := by
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro a _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  ring

/-- Exact bilinear form of the `m`-th transport moment `uᵀ L_m y`. -/
theorem moment_bilinear {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (m : ℕ) (u y : Fin d → ℝ) :
    ∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm m a b * y b =
      (2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ m *
        ((∑ a : Fin d, u a * v i a) * (∑ b : Fin d, y b * v i b)) := by
  have hterm : ∀ a b : Fin d,
      u a * moment omega w v delta therm m a b * y b =
        ∑ i : ι, (2 / omega) * (w i * therm i * (delta i) ^ m * (u a * (v i a * v i b) * y b)) := by
    intro a b
    unfold moment
    have hmul :
        u a * ((2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ m * (v i a * v i b)) * y b =
          (u a * y b * (2 / omega)) * ∑ i : ι, w i * therm i * (delta i) ^ m * (v i a * v i b) := by
      ring
    rw [hmul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  calc
    ∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm m a b * y b
      = ∑ a : Fin d, ∑ b : Fin d, ∑ i : ι,
          (2 / omega) * (w i * therm i * (delta i) ^ m * (u a * (v i a * v i b) * y b)) := by
          apply Finset.sum_congr rfl; intro a _
          apply Finset.sum_congr rfl; intro b _
          exact hterm a b
    _ = ∑ a : Fin d, ∑ i : ι, ∑ b : Fin d,
          (2 / omega) * (w i * therm i * (delta i) ^ m * (u a * (v i a * v i b) * y b)) := by
          apply Finset.sum_congr rfl; intro a _
          exact Finset.sum_comm
    _ = ∑ i : ι, ∑ a : Fin d, ∑ b : Fin d,
          (2 / omega) * (w i * therm i * (delta i) ^ m * (u a * (v i a * v i b) * y b)) := by
          exact Finset.sum_comm
    _ = ∑ i : ι, ((2 / omega) * (w i * therm i * (delta i) ^ m)) *
          ∑ a : Fin d, ∑ b : Fin d, u a * (v i a * v i b) * y b := by
          apply Finset.sum_congr rfl; intro i _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro a _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro b _
          ring
    _ = (2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ m *
          ((∑ a : Fin d, u a * v i a) * (∑ b : Fin d, y b * v i b)) := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro i _
          rw [outer_bilinear]
          ring

/-- Exact quadratic form `uᵀ L_m u`. -/
theorem moment_quad_form {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (m : ℕ) (u : Fin d → ℝ) :
    ∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm m a b * u b =
      (2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ m * (∑ a : Fin d, u a * v i a) ^ 2 := by
  rw [moment_bilinear]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring

/-!
## Section 3: Positive Semidefiniteness and Nullspace of `L_0`
-/

/-- Every even transport moment `L_{2k}` (including `L_0` and `L_2`) is positive
semidefinite under positive volume `Ω > 0` and non-negative weights/thermal factors. -/
theorem moment_even_psd {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (k : ℕ) (u : Fin d → ℝ)
    (hOmega : 0 < omega) (hw : ∀ i, 0 ≤ w i) (htherm : ∀ i, 0 ≤ therm i) :
    0 ≤ ∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm (2 * k) a b * u b := by
  rw [moment_quad_form]
  apply mul_nonneg (by positivity)
  apply Finset.sum_nonneg
  intro i _
  have hpow : 0 ≤ (delta i) ^ (2 * k) := by
    rw [mul_comm, pow_mul]
    exact pow_nonneg (sq_nonneg (delta i)) k
  exact mul_nonneg (mul_nonneg (mul_nonneg (hw i) (htherm i)) hpow) (sq_nonneg _)

/-- `L_0` is positive semidefinite under `Ω > 0`, `w_i ≥ 0`, and `(-∂f/∂ε)_i ≥ 0`. -/
theorem moment_zero_psd {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (u : Fin d → ℝ)
    (hOmega : 0 < omega) (hw : ∀ i, 0 ≤ w i) (htherm : ∀ i, 0 ≤ therm i) :
    0 ≤ ∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 0 a b * u b := by
  simpa using moment_even_psd omega w v delta therm 0 u hOmega hw htherm

/-- `σ / τ = e² L_0` is positive semidefinite. -/
theorem sigma_over_tau_psd {ι : Type*} [Fintype ι] {d : ℕ}
    (e_charge omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (u : Fin d → ℝ)
    (hOmega : 0 < omega) (hw : ∀ i, 0 ≤ w i) (htherm : ∀ i, 0 ≤ therm i) :
    0 ≤ e_charge ^ 2 *
      ∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 0 a b * u b :=
  mul_nonneg (sq_nonneg e_charge) (moment_zero_psd omega w v delta therm u hOmega hw htherm)

/-- Exact nullspace characterization of `L_0`: when every state has strictly
positive weight and thermal factor, `uᵀ L_0 u = 0` iff `u` is orthogonal to
every band velocity `v_i`. -/
theorem moment_zero_quad_eq_zero_iff {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (u : Fin d → ℝ)
    (hOmega : 0 < omega) (hw : ∀ i, 0 < w i) (htherm : ∀ i, 0 < therm i) :
    (∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 0 a b * u b = 0) ↔
      ∀ i : ι, ∑ a : Fin d, u a * v i a = 0 := by
  rw [moment_quad_form]
  have hpref : (2 / omega) ≠ 0 := ne_of_gt (by positivity)
  rw [mul_eq_zero]
  simp only [hpref, false_or]
  have hnonneg : ∀ i ∈ (Finset.univ : Finset ι),
      0 ≤ w i * therm i * (delta i) ^ 0 * (∑ a : Fin d, u a * v i a) ^ 2 := by
    intro i _
    have hwi : 0 ≤ w i := le_of_lt (hw i)
    have hti : 0 ≤ therm i := le_of_lt (htherm i)
    simp only [pow_zero, mul_one]
    exact mul_nonneg (mul_nonneg hwi hti) (sq_nonneg _)
  rw [Finset.sum_eq_zero_iff_of_nonneg hnonneg]
  constructor
  · intro h i
    have hi := h i (Finset.mem_univ i)
    simp only [pow_zero, mul_one] at hi
    have hpos : w i * therm i ≠ 0 := ne_of_gt (mul_pos (hw i) (htherm i))
    rcases mul_eq_zero.mp hi with hc | hsq
    · exact absurd hc hpos
    · exact sq_eq_zero_iff.mp hsq
  · intro h i _
    simp [h i]

/-!
## Section 4: Schur Complement `K = L_2 - L_1 X` from `L_0 X = L_1`
-/

/-- Schur complement `K = L_2 - L_1 X` corresponding to `T * κ_e / τ`. -/
noncomputable def schurComplement {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (X : Fin d → Fin d → ℝ) (a b : Fin d) : ℝ :=
  moment omega w v delta therm 2 a b -
    ∑ c : Fin d, moment omega w v delta therm 1 a c * X c b

/-- Whenever `L_0 X = L_1`, the Schur complement `K = L_2 - L_1 X` is symmetric
without forming `L_0⁻¹` explicitly. -/
theorem schur_complement_symm {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (X : Fin d → Fin d → ℝ)
    (hsol : ∀ i j : Fin d,
      ∑ k : Fin d, moment omega w v delta therm 0 i k * X k j =
        moment omega w v delta therm 1 i j)
    (a b : Fin d) :
    schurComplement omega w v delta therm X a b =
      schurComplement omega w v delta therm X b a := by
  unfold schurComplement
  have hL2 : moment omega w v delta therm 2 a b = moment omega w v delta therm 2 b a :=
    moment_symm omega w v delta therm 2 a b
  have hprod :
      ∑ c : Fin d, moment omega w v delta therm 1 a c * X c b =
        ∑ c : Fin d, moment omega w v delta therm 1 b c * X c a := by
    calc
      ∑ c : Fin d, moment omega w v delta therm 1 a c * X c b
        = ∑ c : Fin d, (∑ k : Fin d, moment omega w v delta therm 0 c k * X k a) * X c b := by
            apply Finset.sum_congr rfl; intro c _
            rw [moment_symm omega w v delta therm 1 a c, ← hsol c a]
      _ = ∑ c : Fin d, ∑ k : Fin d, moment omega w v delta therm 0 c k * X k a * X c b := by
            apply Finset.sum_congr rfl; intro c _
            rw [Finset.sum_mul]
      _ = ∑ k : Fin d, ∑ c : Fin d, moment omega w v delta therm 0 k c * X c b * X k a := by
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro k _
            apply Finset.sum_congr rfl; intro c _
            rw [moment_symm omega w v delta therm 0 c k]
            ring
      _ = ∑ k : Fin d, (∑ c : Fin d, moment omega w v delta therm 0 k c * X c b) * X k a := by
            apply Finset.sum_congr rfl; intro k _
            rw [Finset.sum_mul]
      _ = ∑ k : Fin d, moment omega w v delta therm 1 b k * X k a := by
            apply Finset.sum_congr rfl; intro k _
            rw [hsol k b, moment_symm omega w v delta therm 1 k b]
  rw [hL2, hprod]

/-- Exact quadratic-form factorization of `T * κ_e / τ = L_2 - L_1 X` directly
from `L_0 X = L_1`: `uᵀ K u = (2 / Ω) ∑_i w_i therm_i (δ_i (u · v_i) - (X u) · v_i)²`. -/
theorem schur_complement_quad_form {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (X : Fin d → Fin d → ℝ)
    (hsol : ∀ i j : Fin d,
      ∑ k : Fin d, moment omega w v delta therm 0 i k * X k j =
        moment omega w v delta therm 1 i j)
    (u : Fin d → ℝ) :
    ∑ a : Fin d, ∑ b : Fin d, u a * schurComplement omega w v delta therm X a b * u b =
      (2 / omega) * ∑ i : ι, w i * therm i *
        (delta i * (∑ a : Fin d, u a * v i a) -
          ∑ k : Fin d, (∑ b : Fin d, X k b * u b) * v i k) ^ 2 := by
  let y : Fin d → ℝ := fun k => ∑ b : Fin d, X k b * u b
  have hA :
      ∑ a : Fin d, ∑ b : Fin d,
        u a * (∑ k : Fin d, moment omega w v delta therm 1 a k * X k b) * u b =
      ∑ a : Fin d, ∑ k : Fin d, u a * moment omega w v delta therm 1 a k * y k := by
    apply Finset.sum_congr rfl; intro a _
    calc
      ∑ b : Fin d, u a * (∑ k : Fin d, moment omega w v delta therm 1 a k * X k b) * u b
        = ∑ b : Fin d, ∑ k : Fin d, u a * moment omega w v delta therm 1 a k * (X k b * u b) := by
            apply Finset.sum_congr rfl; intro b _
            have hmul :
                u a * (∑ k : Fin d, moment omega w v delta therm 1 a k * X k b) * u b =
                  (u a * u b) * ∑ k : Fin d, moment omega w v delta therm 1 a k * X k b := by
              ring
            rw [hmul, Finset.mul_sum]
            apply Finset.sum_congr rfl; intro k _
            ring
      _ = ∑ k : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 1 a k * (X k b * u b) := by
            exact Finset.sum_comm
      _ = ∑ k : Fin d, u a * moment omega w v delta therm 1 a k * y k := by
            apply Finset.sum_congr rfl; intro k _
            dsimp only [y]
            rw [← Finset.mul_sum]
  have hB :
      ∑ k : Fin d, ∑ m : Fin d, y k * moment omega w v delta therm 0 k m * y m =
        ∑ a : Fin d, ∑ k : Fin d, u a * moment omega w v delta therm 1 a k * y k := by
    calc
      ∑ k : Fin d, ∑ m : Fin d, y k * moment omega w v delta therm 0 k m * y m
        = ∑ k : Fin d, ∑ m : Fin d, ∑ b : Fin d,
            y k * (moment omega w v delta therm 0 k m * X m b) * u b := by
            apply Finset.sum_congr rfl; intro k _
            apply Finset.sum_congr rfl; intro m _
            dsimp only [y]
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl; intro b _
            ring
      _ = ∑ k : Fin d, ∑ b : Fin d, ∑ m : Fin d,
            y k * (moment omega w v delta therm 0 k m * X m b) * u b := by
            apply Finset.sum_congr rfl; intro k _
            exact Finset.sum_comm
      _ = ∑ k : Fin d, ∑ b : Fin d, y k * moment omega w v delta therm 1 k b * u b := by
            apply Finset.sum_congr rfl; intro k _
            apply Finset.sum_congr rfl; intro b _
            have hpull :
                ∑ m : Fin d, y k * (moment omega w v delta therm 0 k m * X m b) * u b =
                  (y k * u b) * ∑ m : Fin d, moment omega w v delta therm 0 k m * X m b := by
              rw [Finset.mul_sum]
              apply Finset.sum_congr rfl; intro m _
              ring
            rw [hpull, hsol k b]
            ring
      _ = ∑ b : Fin d, ∑ k : Fin d, u b * moment omega w v delta therm 1 b k * y k := by
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro b _
            apply Finset.sum_congr rfl; intro k _
            rw [moment_symm omega w v delta therm 1 k b]
            ring
  have hLHS :
      ∑ a : Fin d, ∑ b : Fin d, u a * schurComplement omega w v delta therm X a b * u b =
        (∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 2 a b * u b) -
          (∑ a : Fin d, ∑ k : Fin d, u a * moment omega w v delta therm 1 a k * y k) := by
    rw [← hA]
    unfold schurComplement
    calc
      ∑ a : Fin d, ∑ b : Fin d,
          u a * (moment omega w v delta therm 2 a b -
            ∑ k : Fin d, moment omega w v delta therm 1 a k * X k b) * u b
        = ∑ a : Fin d, ∑ b : Fin d,
            (u a * moment omega w v delta therm 2 a b * u b -
              u a * (∑ k : Fin d, moment omega w v delta therm 1 a k * X k b) * u b) := by
            apply Finset.sum_congr rfl; intro a _
            apply Finset.sum_congr rfl; intro b _
            ring
      _ = (∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 2 a b * u b) -
            (∑ a : Fin d, ∑ b : Fin d,
              u a * (∑ k : Fin d, moment omega w v delta therm 1 a k * X k b) * u b) := by
            simp only [Finset.sum_sub_distrib]
  have hRHS :
      (2 / omega) * ∑ i : ι, w i * therm i *
        (delta i * (∑ a : Fin d, u a * v i a) - ∑ k : Fin d, y k * v i k) ^ 2 =
      (∑ a : Fin d, ∑ b : Fin d, u a * moment omega w v delta therm 2 a b * u b) -
        2 * (∑ a : Fin d, ∑ k : Fin d, u a * moment omega w v delta therm 1 a k * y k) +
        (∑ k : Fin d, ∑ m : Fin d, y k * moment omega w v delta therm 0 k m * y m) := by
    rw [moment_bilinear omega w v delta therm 2 u u,
        moment_bilinear omega w v delta therm 1 u y,
        moment_bilinear omega w v delta therm 0 y y]
    have hcomb :
        (2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ 2 *
          ((∑ a : Fin d, u a * v i a) * (∑ b : Fin d, u b * v i b)) -
        2 * ((2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ 1 *
          ((∑ a : Fin d, u a * v i a) * (∑ b : Fin d, y b * v i b))) +
        (2 / omega) * ∑ i : ι, w i * therm i * (delta i) ^ 0 *
          ((∑ a : Fin d, y a * v i a) * (∑ b : Fin d, y b * v i b)) =
        (2 / omega) * (
          (∑ i : ι, w i * therm i * (delta i) ^ 2 *
            ((∑ a : Fin d, u a * v i a) * (∑ b : Fin d, u b * v i b))) -
          (∑ i : ι, 2 * (w i * therm i * (delta i) ^ 1 *
            ((∑ a : Fin d, u a * v i a) * (∑ b : Fin d, y b * v i b)))) +
          (∑ i : ι, w i * therm i * (delta i) ^ 0 *
            ((∑ a : Fin d, y a * v i a) * (∑ b : Fin d, y b * v i b)))) := by
      rw [← Finset.mul_sum]
      ring
    rw [hcomb, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    congr 1
    apply Finset.sum_congr rfl; intro i _
    ring
  rw [hLHS, hRHS, hB]
  ring

/-- Second Law of Thermodynamics for CRTA electronic thermal conductivity:
`T * κ_e / τ = L_2 - L_1 X` is positive semidefinite whenever `L_0 X = L_1`,
`Ω > 0`, `w_i ≥ 0`, and `(-∂f/∂ε)_i ≥ 0`. -/
theorem schur_complement_psd {ι : Type*} [Fintype ι] {d : ℕ}
    (omega : ℝ) (w : ι → ℝ) (v : ι → Fin d → ℝ) (delta : ι → ℝ)
    (therm : ι → ℝ) (X : Fin d → Fin d → ℝ)
    (hOmega : 0 < omega) (hw : ∀ i, 0 ≤ w i) (htherm : ∀ i, 0 ≤ therm i)
    (hsol : ∀ i j : Fin d,
      ∑ k : Fin d, moment omega w v delta therm 0 i k * X k j =
        moment omega w v delta therm 1 i j)
    (u : Fin d → ℝ) :
    0 ≤ ∑ a : Fin d, ∑ b : Fin d, u a * schurComplement omega w v delta therm X a b * u b := by
  rw [schur_complement_quad_form omega w v delta therm X hsol u]
  apply mul_nonneg (by positivity)
  apply Finset.sum_nonneg
  intro i _
  exact mul_nonneg (mul_nonneg (hw i) (htherm i)) (sq_nonneg _)

#print axioms minusDfDe_pos
#print axioms minusDfDe_eq_logistic
#print axioms moment_symm
#print axioms moment_bilinear
#print axioms moment_quad_form
#print axioms moment_even_psd
#print axioms moment_zero_psd
#print axioms sigma_over_tau_psd
#print axioms moment_zero_quad_eq_zero_iff
#print axioms schur_complement_symm
#print axioms schur_complement_quad_form
#print axioms schur_complement_psd

end BaandiMath.Transport
