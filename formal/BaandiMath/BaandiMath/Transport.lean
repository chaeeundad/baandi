import BaandiMath.GrandCanonical

/-!
# BAANDI Transport T1 (CRTA Linearized Boltzmann Transport) — Formal Mathematical Verification

Machine-checked Lean 4 + Mathlib proofs of the exact algebraic and operator-order
properties of the CRTA linearized Boltzmann transport moments and tensors under
explicitly stated hypotheses (ADR 0073, `crates/dft-response/src/transport.rs`):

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
5. **Deferred Item B Entry Gate 1 — Basis-invariant degenerate subspace velocity trace**:
   - Hermiticity preservation and exact unitary invariance
     `Tr((Uᴴ V_α U)(Uᴴ V_β U)) = Tr(V_α V_β)` for all unitary `U` (`Uᴴ U = I`),
   - Hermitian reality (`Im Tr(V_α V_β) = 0`), symmetry (`W_{αβ} = W_{βα}`),
     Frobenius-norm-squared identity `uᵀ W u = Tr((∑_α u_α V_α)²) = ∑_{i,j} |(u·V)_{ij}|² ≥ 0`,
     diagonal reduction `W_{αβ} = ∑_m v_{m,α} v_{m,β}`,
   - Unitary invariance, even-moment PSD, and Second Law Schur-complement PSD for
     degenerate-subspace Onsager moments (`subspaceMoment_*`, `subspaceSchurComplement_psd`).
6. **Continuous Bernstein interval certification soundness (`d54bded8` & `f6284d92`)**:
   - 1D cubic Bernstein partition of unity (`∑_{k=0}^3 B_{3,k}(t) = 1`),
     non-negativity on `[0, 1]`, 1D & 3D convex-hull range enclosure,
   - Exact Hermite-to-Bernstein basis identity `[f0, f0 + d0/3, f1 - d1/3, f1]`,
   - Exact de Casteljau midpoint subdivision reproduction on `[0, 1/2]` and `[1/2, 1]`
     and recursive subdivision enclosure soundness.

## Verification Boundary (Lean vs. Rust)
These Lean proofs verify exact real-number (`ℝ`) and complex-matrix (`ℂ`) algebraic
identities under the explicit hypotheses above (`Ω > 0`, `kT > 0`, `w_i ≥ 0`, exact
`L_0 X = L_1`, exact `V_αᴴ = V_α`, exact `Uᴴ U = I`).
They do **not** validate floating-point (`f64`) rounding, DFT Hamiltonian
construction, k-mesh convergence, or material results, which are validated
independently by Rust tests (`dft-response/tests/transport.rs`,
`dft-response/tests/transport_t2_subspace.rs`, `dft-engine/tests/transport.rs`,
`dft-cli/tests/transport_t1.rs`) and bulk Na / MgO comparisons
(`docs/validation/transport-t1-crta.md`, `docs/research/transport-t1-formal-map.md`).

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
    ring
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
    exact sq_nonneg (delta i ^ k)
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

section SubspaceVelocityTrace

open Matrix BigOperators

/-!
## Section 5: Deferred Item B Entry Gate 1 — Basis-Invariant Degenerate Subspace Velocity Trace

Formalizes the unitary-invariant Hermitian subspace velocity trace tensor
`W_{αβ} = Re Tr(V_α V_β)` (`dft_response::transport::subspace_velocity_trace_tensor`)
and proves exact unitary invariance, Hermitian reality and symmetry, diagonal reduction
to single-band outer-product sums, positive semidefiniteness of `W` and even subspace
Onsager moments, and the Second Law (`κ_e / τ ⪰ 0`) for degenerate manifolds.
-/

/-- Unitary congruence transformation `V ↦ Uᴴ V U` of a `d × d` subspace velocity matrix. -/
def rotateSubspace {m : Type*} [Fintype m] (U V : Matrix m m ℂ) : Matrix m m ℂ :=
  Uᴴ * V * U

/-- Unitary congruence preserves Hermiticity (`Vᴴ = V → (Uᴴ V U)ᴴ = Uᴴ V U`). -/
theorem rotateSubspace_isHermitian {m : Type*} [Fintype m]
    (U V : Matrix m m ℂ) (hV : Vᴴ = V) :
    (rotateSubspace U V)ᴴ = rotateSubspace U V := by
  unfold rotateSubspace
  rw [conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose, hV, Matrix.mul_assoc]

/-- For a finite square complex matrix `U`, left-unitarity `Uᴴ U = 1` implies
right-unitarity `U Uᴴ = 1`. -/
theorem unitary_mul_conjTranspose_of_conjTranspose_mul {m : Type*} [Fintype m] [DecidableEq m]
    (U : Matrix m m ℂ) (hU : Uᴴ * U = 1) : U * Uᴴ = 1 := by
  have hdet : IsUnit U.det := isUnit_iff_ne_zero.mpr (by
    intro h0
    have h1 : (Uᴴ * U).det = 1 := by rw [hU, Matrix.det_one]
    rw [Matrix.det_mul, h0, mul_zero] at h1
    exact zero_ne_one h1)
  have hinv : Uᴴ = U⁻¹ := by
    calc
      Uᴴ = Uᴴ * 1 := (Matrix.mul_one Uᴴ).symm
      _ = Uᴴ * (U * U⁻¹) := by rw [Matrix.mul_nonsing_inv U hdet]
      _ = (Uᴴ * U) * U⁻¹ := (Matrix.mul_assoc Uᴴ U U⁻¹).symm
      _ = 1 * U⁻¹ := by rw [hU]
      _ = U⁻¹ := Matrix.one_mul U⁻¹
  rw [hinv, Matrix.mul_nonsing_inv U hdet]

/-- Exact unitary invariance of the subspace velocity trace product:
`Tr((Uᴴ V_α U)(Uᴴ V_β U)) = Tr(V_α V_β)` for every unitary `U` (`Uᴴ U = 1`). -/
theorem trace_unitary_mul_invariant {m : Type*} [Fintype m] [DecidableEq m]
    (U V_a V_b : Matrix m m ℂ) (hU : Uᴴ * U = 1) :
    Matrix.trace (rotateSubspace U V_a * rotateSubspace U V_b) =
      Matrix.trace (V_a * V_b) := by
  have hU_right : U * Uᴴ = 1 := unitary_mul_conjTranspose_of_conjTranspose_mul U hU
  unfold rotateSubspace
  have hprod : (Uᴴ * V_a * U) * (Uᴴ * V_b * U) = Uᴴ * (V_a * V_b) * U := by
    calc
      (Uᴴ * V_a * U) * (Uᴴ * V_b * U)
        = Uᴴ * V_a * (U * Uᴴ) * V_b * U := by simp only [Matrix.mul_assoc]
      _ = Uᴴ * V_a * 1 * V_b * U := by rw [hU_right]
      _ = Uᴴ * (V_a * V_b) * U := by simp only [Matrix.mul_one, Matrix.mul_assoc]
  rw [hprod, Matrix.trace_mul_comm (Uᴴ * (V_a * V_b)) U, ← Matrix.mul_assoc, hU_right,
    Matrix.one_mul]

/-- For Hermitian matrices `A, B`, `Tr(A B)` has zero imaginary part. -/
theorem trace_hermitian_mul_im_zero {m : Type*} [Fintype m]
    (A B : Matrix m m ℂ) (hA : Aᴴ = A) (hB : Bᴴ = B) :
    (Matrix.trace (A * B)).im = 0 := by
  have hstar : star (Matrix.trace (A * B)) = Matrix.trace (A * B) := by
    calc
      star (Matrix.trace (A * B))
        = Matrix.trace (A * B)ᴴ := by rw [← Matrix.trace_conjTranspose]
      _ = Matrix.trace (Bᴴ * Aᴴ) := by rw [conjTranspose_mul]
      _ = Matrix.trace (B * A) := by rw [hA, hB]
      _ = Matrix.trace (A * B) := Matrix.trace_mul_comm B A
  have him : (star (Matrix.trace (A * B))).im = (Matrix.trace (A * B)).im :=
    congrArg Complex.im hstar
  simp only [Complex.star_def, Complex.conj_im] at him
  linarith

/-- For Hermitian matrices `A, B`, `Tr(A B)` equals its real part embedded in `ℂ`. -/
theorem trace_hermitian_mul_eq_ofReal {m : Type*} [Fintype m]
    (A B : Matrix m m ℂ) (hA : Aᴴ = A) (hB : Bᴴ = B) :
    Matrix.trace (A * B) = ((Matrix.trace (A * B)).re : ℂ) := by
  apply Complex.ext
  · simp
  · simp [trace_hermitian_mul_im_zero A B hA hB]

/-- For any Hermitian matrix `H` (`Hᴴ = H`), `Tr(H²)` equals the squared Frobenius norm
`∑ i j, |H_{ij}|²` embedded in `ℂ`. -/
theorem trace_hermitian_sq_eq_frobNormSq {m : Type*} [Fintype m]
    (H : Matrix m m ℂ) (hH : Hᴴ = H) :
    Matrix.trace (H * H) = ((∑ i : m, ∑ j : m, Complex.normSq (H i j) : ℝ) : ℂ) := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Complex.ofReal_sum]
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  have hij : H j i = star (H i j) := by
    have h := congrFun (congrFun hH j) i
    simpa [Matrix.conjTranspose_apply] using h.symm
  rw [hij, Complex.star_def, Complex.mul_conj]

/-- Basis-invariant degenerate-subspace velocity trace tensor
`W_{αβ} = Re Tr(V_α V_β)`. Matches `dft_response::transport::subspace_velocity_trace_tensor`. -/
def subspaceVelocityTrace {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (a b : Fin dim) : ℝ :=
  (Matrix.trace (V a * V b)).re

/-- Exact unitary invariance of `W_{αβ}` under `V_α ↦ Uᴴ V_α U` (`Uᴴ U = I`). -/
theorem subspaceVelocityTrace_unitary_invariant {m : Type*} [Fintype m] [DecidableEq m] {dim : ℕ}
    (U : Matrix m m ℂ) (V : Fin dim → Matrix m m ℂ) (hU : Uᴴ * U = 1) (a b : Fin dim) :
    subspaceVelocityTrace (fun c => rotateSubspace U (V c)) a b =
      subspaceVelocityTrace V a b := by
  unfold subspaceVelocityTrace
  rw [trace_unitary_mul_invariant U (V a) (V b) hU]

/-- Symmetry `W_{αβ} = W_{βα}` of the subspace velocity trace tensor. -/
theorem subspaceVelocityTrace_symm {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (a b : Fin dim) :
    subspaceVelocityTrace V a b = subspaceVelocityTrace V b a := by
  unfold subspaceVelocityTrace
  rw [Matrix.trace_mul_comm]

/-- Real linear combination `∑_α u_α V_α` of subspace velocity matrices. -/
def subspaceVelocityLinComb {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (u : Fin dim → ℝ) : Matrix m m ℂ :=
  ∑ a : Fin dim, (u a : ℂ) • V a

/-- Any real linear combination of Hermitian velocity matrices is Hermitian. -/
theorem subspaceVelocityLinComb_isHermitian {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (hV : ∀ a, (V a)ᴴ = V a) (u : Fin dim → ℝ) :
    (subspaceVelocityLinComb V u)ᴴ = subspaceVelocityLinComb V u := by
  unfold subspaceVelocityLinComb
  rw [Matrix.conjTranspose_sum]
  apply Finset.sum_congr rfl; intro a _
  rw [conjTranspose_smul, hV a, Complex.star_def, Complex.conj_ofReal]

/-- Exact bilinear-form identity `uᵀ W w = Re Tr((∑_α u_α V_α)(∑_β w_β V_β))`. -/
theorem subspaceVelocityTrace_bilinear {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (u w : Fin dim → ℝ) :
    ∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceVelocityTrace V a b * w b =
      (Matrix.trace (subspaceVelocityLinComb V u * subspaceVelocityLinComb V w)).re := by
  unfold subspaceVelocityLinComb subspaceVelocityTrace
  rw [Finset.sum_mul]
  simp only [Finset.mul_sum, Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_sum,
    Matrix.trace_smul, smul_eq_mul, Complex.re_sum, Complex.re_ofReal_mul]
  apply Finset.sum_congr rfl; intro a _
  apply Finset.sum_congr rfl; intro b _
  ring

/-- Exact quadratic-form identity `uᵀ W u = Re Tr((∑_α u_α V_α)²)`. -/
theorem subspaceVelocityTrace_quad_form {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (u : Fin dim → ℝ) :
    ∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceVelocityTrace V a b * u b =
      (Matrix.trace (subspaceVelocityLinComb V u * subspaceVelocityLinComb V u)).re :=
  subspaceVelocityTrace_bilinear V u u

/-- For Hermitian velocity matrices, `uᵀ W u` equals the squared Frobenius norm
`∑_{i,j} |(∑_α u_α V_α)_{ij}|²`. -/
theorem subspaceVelocityTrace_quad_form_eq_frobNormSq {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (hV : ∀ a, (V a)ᴴ = V a) (u : Fin dim → ℝ) :
    ∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceVelocityTrace V a b * u b =
      ∑ i : m, ∑ j : m, Complex.normSq (subspaceVelocityLinComb V u i j) := by
  rw [subspaceVelocityTrace_quad_form]
  rw [trace_hermitian_sq_eq_frobNormSq _ (subspaceVelocityLinComb_isHermitian V hV u)]
  exact Complex.ofReal_re _

/-- Positive semidefiniteness `uᵀ W u ≥ 0` for all Hermitian velocity matrices `V_α`
and all real vectors `u ∈ ℝ^dim` (including `dim = 3`). -/
theorem subspaceVelocityTrace_psd {m : Type*} [Fintype m] {dim : ℕ}
    (V : Fin dim → Matrix m m ℂ) (hV : ∀ a, (V a)ᴴ = V a) (u : Fin dim → ℝ) :
    0 ≤ ∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceVelocityTrace V a b * u b := by
  rw [subspaceVelocityTrace_quad_form_eq_frobNormSq V hV u]
  exact Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => Complex.normSq_nonneg _))

/-- Diagonal reduction: when `V_α = diag(v_{·,α})` with real diagonal velocities,
`W_{αβ} = ∑_m v_{m,α} v_{m,β}` reproduces the single-band outer-product sum identically. -/
theorem subspaceVelocityTrace_diagonal {m : Type*} [Fintype m] [DecidableEq m] {dim : ℕ}
    (v : m → Fin dim → ℝ) (a b : Fin dim) :
    subspaceVelocityTrace (fun c => Matrix.diagonal (fun i => (v i c : ℂ))) a b =
      ∑ i : m, v i a * v i b := by
  unfold subspaceVelocityTrace
  rw [Matrix.diagonal_mul_diagonal, Matrix.trace_diagonal, Complex.re_sum]
  apply Finset.sum_congr rfl; intro i _
  rw [← Complex.ofReal_mul, Complex.ofReal_re]

/-- Degenerate-subspace CRTA transport moment tensor of order `k`:
`L_k(a, b) = (2 / Ω) ∑_c w_c * therm_c * δ_c^k * W_c(a, b)`. -/
noncomputable def subspaceMoment {ι m : Type*} [Fintype ι] [Fintype m] {dim : ℕ}
    (omega : ℝ) (w : ι → ℝ) (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ)
    (therm : ι → ℝ) (k : ℕ) (a b : Fin dim) : ℝ :=
  (2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ k * subspaceVelocityTrace (V c) a b

/-- Every subspace transport moment `L_k` is invariant under independent per-cluster
unitary rotations `V_{c,α} ↦ U_cᴴ V_{c,α} U_c`. -/
theorem subspaceMoment_unitary_invariant {ι m : Type*} [Fintype ι] [Fintype m] [DecidableEq m]
    {dim : ℕ} (omega : ℝ) (w : ι → ℝ) (U : ι → Matrix m m ℂ)
    (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ) (therm : ι → ℝ)
    (hU : ∀ c, (U c)ᴴ * U c = 1) (k : ℕ) (a b : Fin dim) :
    subspaceMoment omega w (fun c d => rotateSubspace (U c) (V c d)) delta therm k a b =
      subspaceMoment omega w V delta therm k a b := by
  unfold subspaceMoment
  congr 1
  apply Finset.sum_congr rfl; intro c _
  rw [subspaceVelocityTrace_unitary_invariant (U c) (V c) (hU c) a b]

/-- Subspace transport moments `L_k` are symmetric for all `k`. -/
theorem subspaceMoment_symm {ι m : Type*} [Fintype ι] [Fintype m] {dim : ℕ}
    (omega : ℝ) (w : ι → ℝ) (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ)
    (therm : ι → ℝ) (k : ℕ) (a b : Fin dim) :
    subspaceMoment omega w V delta therm k a b =
      subspaceMoment omega w V delta therm k b a := by
  unfold subspaceMoment
  congr 1
  apply Finset.sum_congr rfl; intro c _
  rw [subspaceVelocityTrace_symm]

/-- Bilinear-form expansion of subspace moments `uᵀ L_k y`. -/
theorem subspaceMoment_bilinear {ι m : Type*} [Fintype ι] [Fintype m] {dim : ℕ}
    (omega : ℝ) (w : ι → ℝ) (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ)
    (therm : ι → ℝ) (k : ℕ) (u y : Fin dim → ℝ) :
    ∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceMoment omega w V delta therm k a b * y b =
      (2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ k *
        (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) y)).re := by
  unfold subspaceMoment
  have h1 :
      ∑ a : Fin dim, ∑ b : Fin dim,
          u a * ((2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ k *
            subspaceVelocityTrace (V c) a b) * y b =
        ∑ a : Fin dim, ∑ b : Fin dim, ∑ c : ι,
          (2 / omega) * (w c * therm c * (delta c) ^ k *
            (u a * subspaceVelocityTrace (V c) a b * y b)) := by
    apply Finset.sum_congr rfl; intro a _
    apply Finset.sum_congr rfl; intro b _
    have hmul :
        u a * ((2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ k *
          subspaceVelocityTrace (V c) a b) * y b =
        (u a * (2 / omega) * y b) *
          ∑ c : ι, w c * therm c * (delta c) ^ k * subspaceVelocityTrace (V c) a b := by
      ring
    rw [hmul, Finset.mul_sum]
    apply Finset.sum_congr rfl; intro c _
    ring
  have h2 :
      ∑ a : Fin dim, ∑ b : Fin dim, ∑ c : ι,
          (2 / omega) * (w c * therm c * (delta c) ^ k *
            (u a * subspaceVelocityTrace (V c) a b * y b)) =
        ∑ c : ι, ∑ a : Fin dim, ∑ b : Fin dim,
          (2 / omega) * (w c * therm c * (delta c) ^ k *
            (u a * subspaceVelocityTrace (V c) a b * y b)) := by
    calc
      ∑ a : Fin dim, ∑ b : Fin dim, ∑ c : ι,
          (2 / omega) * (w c * therm c * (delta c) ^ k *
            (u a * subspaceVelocityTrace (V c) a b * y b))
        = ∑ a : Fin dim, ∑ c : ι, ∑ b : Fin dim,
            (2 / omega) * (w c * therm c * (delta c) ^ k *
              (u a * subspaceVelocityTrace (V c) a b * y b)) := by
          apply Finset.sum_congr rfl; intro a _
          exact Finset.sum_comm
      _ = ∑ c : ι, ∑ a : Fin dim, ∑ b : Fin dim,
            (2 / omega) * (w c * therm c * (delta c) ^ k *
              (u a * subspaceVelocityTrace (V c) a b * y b)) := Finset.sum_comm
  rw [h1, h2, Finset.mul_sum]
  apply Finset.sum_congr rfl; intro c _
  rw [← subspaceVelocityTrace_bilinear (V c) u y, ← mul_assoc, Finset.mul_sum]
  apply Finset.sum_congr rfl; intro a _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl; intro b _
  ring

/-- Even subspace transport moments `L_{2k}` (including `L_0` and `L_2`) are positive
semidefinite whenever `Ω > 0`, `w_c ≥ 0`, `therm_c ≥ 0`, and every `V_{c,α}` is Hermitian. -/
theorem subspaceMoment_even_psd {ι m : Type*} [Fintype ι] [Fintype m] {dim : ℕ}
    (omega : ℝ) (w : ι → ℝ) (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ)
    (therm : ι → ℝ) (k : ℕ)
    (hOmega : 0 < omega) (hw : ∀ c, 0 ≤ w c) (htherm : ∀ c, 0 ≤ therm c)
    (hV : ∀ c a, (V c a)ᴴ = V c a) (u : Fin dim → ℝ) :
    0 ≤ ∑ a : Fin dim, ∑ b : Fin dim,
      u a * subspaceMoment omega w V delta therm (2 * k) a b * u b := by
  rw [subspaceMoment_bilinear]
  apply mul_nonneg (by positivity)
  apply Finset.sum_nonneg; intro c _
  have hpow : 0 ≤ (delta c) ^ (2 * k) := by
    rw [pow_mul]
    exact pow_nonneg (sq_nonneg _) k
  have htr : 0 ≤ (Matrix.trace
      (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) u)).re := by
    rw [← subspaceVelocityTrace_quad_form]
    exact subspaceVelocityTrace_psd (V c) (hV c) u
  exact mul_nonneg (mul_nonneg (mul_nonneg (hw c) (htherm c)) hpow) htr

/-- Subspace Schur complement `K = L_2 - L_1 X` for degenerate manifolds. -/
noncomputable def subspaceSchurComplement {ι m : Type*} [Fintype ι] [Fintype m] {dim : ℕ}
    (omega : ℝ) (w : ι → ℝ) (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ)
    (therm : ι → ℝ) (X : Fin dim → Fin dim → ℝ) (a b : Fin dim) : ℝ :=
  subspaceMoment omega w V delta therm 2 a b -
    ∑ k : Fin dim, subspaceMoment omega w V delta therm 1 a k * X k b

/-- Second Law of Thermodynamics for degenerate-subspace CRTA electronic thermal
conductivity: `uᵀ (L_2 - L_1 X) u ≥ 0` whenever `L_0 X = L_1`, `Ω > 0`, `w_c ≥ 0`,
`therm_c ≥ 0`, and every `V_{c,α}` is Hermitian. -/
theorem subspaceSchurComplement_psd {ι m : Type*} [Fintype ι] [Fintype m] {dim : ℕ}
    (omega : ℝ) (w : ι → ℝ) (V : ι → Fin dim → Matrix m m ℂ) (delta : ι → ℝ)
    (therm : ι → ℝ) (X : Fin dim → Fin dim → ℝ)
    (hOmega : 0 < omega) (hw : ∀ c, 0 ≤ w c) (htherm : ∀ c, 0 ≤ therm c)
    (hV : ∀ c a, (V c a)ᴴ = V c a)
    (hsol : ∀ i j : Fin dim,
      ∑ k : Fin dim, subspaceMoment omega w V delta therm 0 i k * X k j =
        subspaceMoment omega w V delta therm 1 i j)
    (u : Fin dim → ℝ) :
    0 ≤ ∑ a : Fin dim, ∑ b : Fin dim,
      u a * subspaceSchurComplement omega w V delta therm X a b * u b := by
  let y : Fin dim → ℝ := fun k => ∑ b : Fin dim, X k b * u b
  have hA :
      ∑ a : Fin dim, ∑ b : Fin dim,
        u a * (∑ k : Fin dim, subspaceMoment omega w V delta therm 1 a k * X k b) * u b =
      ∑ a : Fin dim, ∑ k : Fin dim,
        u a * subspaceMoment omega w V delta therm 1 a k * y k := by
    apply Finset.sum_congr rfl; intro a _
    calc
      ∑ b : Fin dim,
          u a * (∑ k : Fin dim, subspaceMoment omega w V delta therm 1 a k * X k b) * u b
        = ∑ b : Fin dim, ∑ k : Fin dim,
            u a * subspaceMoment omega w V delta therm 1 a k * (X k b * u b) := by
          apply Finset.sum_congr rfl; intro b _
          rw [Finset.mul_sum, Finset.sum_mul]
          apply Finset.sum_congr rfl; intro k _
          ring
      _ = ∑ k : Fin dim, ∑ b : Fin dim,
            u a * subspaceMoment omega w V delta therm 1 a k * (X k b * u b) := Finset.sum_comm
      _ = ∑ k : Fin dim, u a * subspaceMoment omega w V delta therm 1 a k * y k := by
          apply Finset.sum_congr rfl; intro k _
          rw [← Finset.mul_sum]
  have hB :
      ∑ k : Fin dim, ∑ j : Fin dim,
        y k * subspaceMoment omega w V delta therm 0 k j * y j =
      ∑ a : Fin dim, ∑ k : Fin dim,
        u a * subspaceMoment omega w V delta therm 1 a k * y k := by
    calc
      ∑ k : Fin dim, ∑ j : Fin dim,
          y k * subspaceMoment omega w V delta therm 0 k j * y j
        = ∑ k : Fin dim, ∑ j : Fin dim, ∑ b : Fin dim,
            y k * (subspaceMoment omega w V delta therm 0 k j * X j b) * u b := by
          apply Finset.sum_congr rfl; intro k _
          apply Finset.sum_congr rfl; intro j _
          dsimp only [y]
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro b _
          ring
      _ = ∑ k : Fin dim, ∑ b : Fin dim,
            y k * subspaceMoment omega w V delta therm 1 k b * u b := by
          apply Finset.sum_congr rfl; intro k _
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro b _
          have hpull :
              ∑ j : Fin dim, y k * (subspaceMoment omega w V delta therm 0 k j * X j b) * u b =
                (y k * u b) * ∑ j : Fin dim, subspaceMoment omega w V delta therm 0 k j * X j b := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl; intro j _
            ring
          rw [hpull, hsol k b]
          ring
      _ = ∑ b : Fin dim, ∑ k : Fin dim,
            u b * subspaceMoment omega w V delta therm 1 b k * y k := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro b _
          apply Finset.sum_congr rfl; intro k _
          rw [subspaceMoment_symm omega w V delta therm 1 k b]
          ring
  have hLHS :
      ∑ a : Fin dim, ∑ b : Fin dim,
        u a * subspaceSchurComplement omega w V delta therm X a b * u b =
      (∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceMoment omega w V delta therm 2 a b * u b) -
        (∑ a : Fin dim, ∑ k : Fin dim, u a * subspaceMoment omega w V delta therm 1 a k * y k) := by
    rw [← hA]
    unfold subspaceSchurComplement
    calc
      ∑ a : Fin dim, ∑ b : Fin dim,
          u a * (subspaceMoment omega w V delta therm 2 a b -
            ∑ k : Fin dim, subspaceMoment omega w V delta therm 1 a k * X k b) * u b
        = ∑ a : Fin dim, ∑ b : Fin dim,
            (u a * subspaceMoment omega w V delta therm 2 a b * u b -
              u a * (∑ k : Fin dim, subspaceMoment omega w V delta therm 1 a k * X k b) * u b) := by
          apply Finset.sum_congr rfl; intro a _
          apply Finset.sum_congr rfl; intro b _
          ring
      _ = (∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceMoment omega w V delta therm 2 a b * u b) -
            (∑ a : Fin dim, ∑ b : Fin dim,
              u a * (∑ k : Fin dim, subspaceMoment omega w V delta therm 1 a k * X k b) * u b) := by
          simp only [Finset.sum_sub_distrib]
  have hquad :
      ∑ a : Fin dim, ∑ b : Fin dim,
        u a * subspaceSchurComplement omega w V delta therm X a b * u b =
      (2 / omega) * ∑ c : ι, w c * therm c *
        (Matrix.trace
          (((delta c : ℂ) • subspaceVelocityLinComb (V c) u - subspaceVelocityLinComb (V c) y) *
           ((delta c : ℂ) • subspaceVelocityLinComb (V c) u - subspaceVelocityLinComb (V c) y))).re := by
    have hsplit :
        (∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceMoment omega w V delta therm 2 a b * u b) -
          (∑ a : Fin dim, ∑ k : Fin dim, u a * subspaceMoment omega w V delta therm 1 a k * y k) =
        (∑ a : Fin dim, ∑ b : Fin dim, u a * subspaceMoment omega w V delta therm 2 a b * u b) -
          2 * (∑ a : Fin dim, ∑ k : Fin dim, u a * subspaceMoment omega w V delta therm 1 a k * y k) +
          (∑ k : Fin dim, ∑ j : Fin dim, y k * subspaceMoment omega w V delta therm 0 k j * y j) := by
      rw [hB]; ring
    rw [hLHS, hsplit,
        subspaceMoment_bilinear omega w V delta therm 2 u u,
        subspaceMoment_bilinear omega w V delta therm 1 u y,
        subspaceMoment_bilinear omega w V delta therm 0 y y]
    have hcomb :
        (2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ 2 *
          (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) u)).re -
        2 * ((2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ 1 *
          (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) y)).re) +
        (2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ 0 *
          (Matrix.trace (subspaceVelocityLinComb (V c) y * subspaceVelocityLinComb (V c) y)).re =
        (2 / omega) * ∑ c : ι, w c * therm c *
          ((delta c) ^ 2 * (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) u)).re -
            2 * delta c * (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) y)).re +
            (Matrix.trace (subspaceVelocityLinComb (V c) y * subspaceVelocityLinComb (V c) y)).re) := by
      have h2 :
          2 * ((2 / omega) * ∑ c : ι, w c * therm c * (delta c) ^ 1 *
            (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) y)).re) =
          (2 / omega) * ∑ c : ι, 2 * (w c * therm c * (delta c) ^ 1 *
            (Matrix.trace (subspaceVelocityLinComb (V c) u * subspaceVelocityLinComb (V c) y)).re) := by
        rw [← Finset.mul_sum]; ring
      rw [h2, ← mul_sub, ← mul_add, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      congr 1
      apply Finset.sum_congr rfl; intro c _
      ring
    rw [hcomb]
    congr 1
    apply Finset.sum_congr rfl; intro c _
    congr 1
    set A := subspaceVelocityLinComb (V c) u
    set B := subspaceVelocityLinComb (V c) y
    have hexp :
        ((delta c : ℂ) • A - B) * ((delta c : ℂ) • A - B) =
          ((delta c : ℂ) * (delta c : ℂ)) • (A * A) - (delta c : ℂ) • (A * B) -
            (delta c : ℂ) • (B * A) + B * B := by
      simp only [sub_mul, mul_sub, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
      abel
    rw [hexp, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_sub,
        Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_smul,
        smul_eq_mul, smul_eq_mul, smul_eq_mul,
        Matrix.trace_mul_comm B A, ← Complex.ofReal_mul]
    simp only [Complex.add_re, Complex.sub_re, Complex.re_ofReal_mul]
    ring
  rw [hquad]
  apply mul_nonneg (by positivity)
  apply Finset.sum_nonneg; intro c _
  have hRc :
      (((delta c : ℂ) • subspaceVelocityLinComb (V c) u - subspaceVelocityLinComb (V c) y))ᴴ =
      (delta c : ℂ) • subspaceVelocityLinComb (V c) u - subspaceVelocityLinComb (V c) y := by
    rw [conjTranspose_sub, conjTranspose_smul,
        subspaceVelocityLinComb_isHermitian (V c) (hV c) u,
        subspaceVelocityLinComb_isHermitian (V c) (hV c) y,
        Complex.star_def, Complex.conj_ofReal]
  have htr :
      0 ≤ (Matrix.trace
        (((delta c : ℂ) • subspaceVelocityLinComb (V c) u - subspaceVelocityLinComb (V c) y) *
         ((delta c : ℂ) • subspaceVelocityLinComb (V c) u - subspaceVelocityLinComb (V c) y))).re := by
    rw [trace_hermitian_sq_eq_frobNormSq _ hRc, Complex.ofReal_re]
    exact Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => Complex.normSq_nonneg _))
  exact mul_nonneg (mul_nonneg (hw c) (htherm c)) htr

end SubspaceVelocityTrace

/-!
## Section 6: Bernstein Interval Certification Soundness (`d54bded8` & `f6284d92`)

Formalizes the exact algebraic and enclosure soundness of BAANDI's continuous
cubic Bernstein certification (`hermite_basis`, `hermite_to_bernstein_1d`,
`bernstein_min_max_abs`, `de_casteljau_mid_1d` in `crates/dft-response/src/transport.rs`):
1. 1D cubic Bernstein partition of unity, non-negativity on `[0, 1]`, and convex-hull
   enclosure (`min_k b_k ≤ ∑_k b_k B_{3,k}(t) ≤ max_k b_k`), plus 3D tensor-product
   convex-hull enclosure on `[0, 1]^3`.
2. Exact Hermite-to-Bernstein basis conversion identity `[f0, f0 + d0/3, f1 - d1/3, f1]`.
3. Exact de Casteljau midpoint subdivision reproduction on `[0, 1/2]` and `[1/2, 1]`
   and recursive subdivision enclosure soundness.
-/

/-- 1D cubic Bernstein basis polynomials `B_{3,k}(t)` on `[0, 1]`. -/
def bernstein3Basis : Fin 4 → ℝ → ℝ
  | ⟨0, _⟩, t => (1 - t) ^ 3
  | ⟨1, _⟩, t => 3 * t * (1 - t) ^ 2
  | ⟨2, _⟩, t => 3 * t ^ 2 * (1 - t)
  | ⟨3, _⟩, t => t ^ 3

/-- Evaluation of a 1D cubic Bernstein polynomial with control points `b : Fin 4 → ℝ`. -/
def bernstein3Eval (b : Fin 4 → ℝ) (t : ℝ) : ℝ :=
  ∑ k : Fin 4, b k * bernstein3Basis k t

/-- Exact partition of unity: `∑_{k=0}^3 B_{3,k}(t) = 1` for all `t : ℝ`. -/
theorem bernstein3Basis_sum_eq_one (t : ℝ) :
    ∑ k : Fin 4, bernstein3Basis k t = 1 := by
  simp only [Fin.sum_univ_four, bernstein3Basis]
  ring

/-- Non-negativity of every cubic Bernstein basis polynomial on `[0, 1]`. -/
theorem bernstein3Basis_nonneg (k : Fin 4) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    0 ≤ bernstein3Basis k t := by
  have h1 : 0 ≤ 1 - t := by linarith
  fin_cases k <;> dsimp [bernstein3Basis] <;> positivity

/-- General convex-hull enclosure for 1D cubic Bernstein polynomials on `[0, 1]`:
if `lo ≤ b k ≤ hi` for all `k : Fin 4`, then `lo ≤ ∑_k b_k B_{3,k}(t) ≤ hi`. -/
theorem bernstein3Eval_mem_bounds (b : Fin 4 → ℝ) {lo hi t : ℝ}
    (hlo : ∀ k : Fin 4, lo ≤ b k) (hhi : ∀ k : Fin 4, b k ≤ hi)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    lo ≤ bernstein3Eval b t ∧ bernstein3Eval b t ≤ hi := by
  unfold bernstein3Eval
  constructor
  · calc
      lo = lo * 1 := by ring
      _ = lo * ∑ k : Fin 4, bernstein3Basis k t := by rw [bernstein3Basis_sum_eq_one]
      _ = ∑ k : Fin 4, lo * bernstein3Basis k t := by rw [Finset.mul_sum]
      _ ≤ ∑ k : Fin 4, b k * bernstein3Basis k t := by
        apply Finset.sum_le_sum; intro k _
        exact mul_le_mul_of_nonneg_right (hlo k) (bernstein3Basis_nonneg k ht0 ht1)
  · calc
      ∑ k : Fin 4, b k * bernstein3Basis k t
        ≤ ∑ k : Fin 4, hi * bernstein3Basis k t := by
        apply Finset.sum_le_sum; intro k _
        exact mul_le_mul_of_nonneg_right (hhi k) (bernstein3Basis_nonneg k ht0 ht1)
      _ = hi * ∑ k : Fin 4, bernstein3Basis k t := by rw [Finset.mul_sum]
      _ = hi * 1 := by rw [bernstein3Basis_sum_eq_one]
      _ = hi := by ring

/-- Minimum of four 1D cubic Bernstein control points. -/
def bernstein3Min (b : Fin 4 → ℝ) : ℝ :=
  min (min (b 0) (b 1)) (min (b 2) (b 3))

/-- Maximum of four 1D cubic Bernstein control points. -/
def bernstein3Max (b : Fin 4 → ℝ) : ℝ :=
  max (max (b 0) (b 1)) (max (b 2) (b 3))

/-- Explicit min/max convex-hull enclosure `min_k b_k ≤ ∑_k b_k B_{3,k}(t) ≤ max_k b_k`
for all `t ∈ [0, 1]`. -/
theorem bernstein3Eval_mem_convex_hull (b : Fin 4 → ℝ) {t : ℝ}
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    bernstein3Min b ≤ bernstein3Eval b t ∧ bernstein3Eval b t ≤ bernstein3Max b := by
  apply bernstein3Eval_mem_bounds b _ _ ht0 ht1
  · intro k
    fin_cases k <;> simp [bernstein3Min]
  · intro k
    fin_cases k <;> simp [bernstein3Max]

/-- 3D tensor-product cubic Bernstein polynomial evaluation matching `Bernstein3`
in `crates/dft-response/src/transport.rs`. -/
def bernstein3DEval (B : Fin 4 → Fin 4 → Fin 4 → ℝ) (tx ty tz : ℝ) : ℝ :=
  ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
    B i j k * (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz)

/-- 3D tensor-product cubic Bernstein convex-hull enclosure on `[0, 1]^3`:
if `lo ≤ B_{ijk} ≤ hi` for all `i, j, k`, then `lo ≤ B(tx, ty, tz) ≤ hi` on `[0, 1]^3`. -/
theorem bernstein3DEval_mem_bounds (B : Fin 4 → Fin 4 → Fin 4 → ℝ)
    {lo hi tx ty tz : ℝ}
    (hlo : ∀ i j k : Fin 4, lo ≤ B i j k)
    (hhi : ∀ i j k : Fin 4, B i j k ≤ hi)
    (htx0 : 0 ≤ tx) (htx1 : tx ≤ 1)
    (hty0 : 0 ≤ ty) (hty1 : ty ≤ 1)
    (htz0 : 0 ≤ tz) (htz1 : tz ≤ 1) :
    lo ≤ bernstein3DEval B tx ty tz ∧ bernstein3DEval B tx ty tz ≤ hi := by
  have hsum1 :
      ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
        (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz) = 1 := by
    calc
      ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
          (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz)
        = ∑ i : Fin 4, ∑ j : Fin 4,
            (bernstein3Basis i tx * bernstein3Basis j ty) * ∑ k : Fin 4, bernstein3Basis k tz := by
          apply Finset.sum_congr rfl; intro i _
          apply Finset.sum_congr rfl; intro j _
          rw [Finset.mul_sum]
      _ = ∑ i : Fin 4, ∑ j : Fin 4, bernstein3Basis i tx * bernstein3Basis j ty := by
          simp only [bernstein3Basis_sum_eq_one, mul_one]
      _ = ∑ i : Fin 4, bernstein3Basis i tx * ∑ j : Fin 4, bernstein3Basis j ty := by
          apply Finset.sum_congr rfl; intro i _
          rw [Finset.mul_sum]
      _ = 1 := by
          simp only [bernstein3Basis_sum_eq_one, mul_one]
  have hw_nonneg : ∀ i j k : Fin 4,
      0 ≤ bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz := by
    intro i j k
    exact mul_nonneg
      (mul_nonneg (bernstein3Basis_nonneg i htx0 htx1) (bernstein3Basis_nonneg j hty0 hty1))
      (bernstein3Basis_nonneg k htz0 htz1)
  unfold bernstein3DEval
  constructor
  · calc
      lo = lo * 1 := by ring
      _ = lo * ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
            (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz) := by
          rw [hsum1]
      _ = ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
            lo * (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz) := by
          simp only [Finset.mul_sum]
      _ ≤ ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
            B i j k * (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz) := by
          apply Finset.sum_le_sum; intro i _
          apply Finset.sum_le_sum; intro j _
          apply Finset.sum_le_sum; intro k _
          exact mul_le_mul_of_nonneg_right (hlo i j k) (hw_nonneg i j k)
  · calc
      ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
          B i j k * (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz)
        ≤ ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
            hi * (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz) := by
          apply Finset.sum_le_sum; intro i _
          apply Finset.sum_le_sum; intro j _
          apply Finset.sum_le_sum; intro k _
          exact mul_le_mul_of_nonneg_right (hhi i j k) (hw_nonneg i j k)
      _ = hi * ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4,
            (bernstein3Basis i tx * bernstein3Basis j ty * bernstein3Basis k tz) := by
          simp only [Finset.mul_sum]
      _ = hi * 1 := by rw [hsum1]
      _ = hi := by ring

/-- Standard 1D cubic Hermite polynomial on `[0, 1]`:
`h00(t) f0 + h10(t) d0 + h01(t) f1 + h11(t) d1`, matching `hermite_basis`
in `crates/dft-response/src/transport.rs`. -/
def hermiteEval1D (f0 f1 d0 d1 t : ℝ) : ℝ :=
  (2 * t ^ 3 - 3 * t ^ 2 + 1) * f0 +
    (t ^ 3 - 2 * t ^ 2 + t) * d0 +
    (-2 * t ^ 3 + 3 * t ^ 2) * f1 +
    (t ^ 3 - t ^ 2) * d1

/-- Hermite-to-Bernstein control-net conversion `[f0, f0 + d0/3, f1 - d1/3, f1]`,
matching `hermite_to_bernstein_1d` in `crates/dft-response/src/transport.rs`. -/
noncomputable def hermiteToBernstein1D (f0 f1 d0 d1 : ℝ) : Fin 4 → ℝ
  | ⟨0, _⟩ => f0
  | ⟨1, _⟩ => f0 + d0 / 3
  | ⟨2, _⟩ => f1 - d1 / 3
  | ⟨3, _⟩ => f1

/-- Exact Hermite-to-Bernstein basis identity: for all `f0, f1, d0, d1, t : ℝ`,
evaluating the converted cubic Bernstein control net `[f0, f0 + d0/3, f1 - d1/3, f1]`
reproduces the standard cubic Hermite polynomial identically. -/
theorem hermiteToBernstein1D_eval_eq (f0 f1 d0 d1 t : ℝ) :
    bernstein3Eval (hermiteToBernstein1D f0 f1 d0 d1) t = hermiteEval1D f0 f1 d0 d1 t := by
  unfold bernstein3Eval hermiteEval1D
  simp only [Fin.sum_univ_four, hermiteToBernstein1D, bernstein3Basis]
  ring

/-- Left half control net produced by de Casteljau midpoint subdivision
(`de_casteljau_mid_1d` in `crates/dft-response/src/transport.rs`). -/
noncomputable def deCasteljauMidLeft (p : Fin 4 → ℝ) : Fin 4 → ℝ :=
  let m01 := (1 / 2 : ℝ) * p 0 + (1 / 2 : ℝ) * p 1
  let m12 := (1 / 2 : ℝ) * p 1 + (1 / 2 : ℝ) * p 2
  let m23 := (1 / 2 : ℝ) * p 2 + (1 / 2 : ℝ) * p 3
  let m012 := (1 / 2 : ℝ) * m01 + (1 / 2 : ℝ) * m12
  let m123 := (1 / 2 : ℝ) * m12 + (1 / 2 : ℝ) * m23
  let mid := (1 / 2 : ℝ) * m012 + (1 / 2 : ℝ) * m123
  fun k => match k with
    | ⟨0, _⟩ => p 0
    | ⟨1, _⟩ => m01
    | ⟨2, _⟩ => m012
    | ⟨3, _⟩ => mid

/-- Right half control net produced by de Casteljau midpoint subdivision
(`de_casteljau_mid_1d` in `crates/dft-response/src/transport.rs`). -/
noncomputable def deCasteljauMidRight (p : Fin 4 → ℝ) : Fin 4 → ℝ :=
  let m01 := (1 / 2 : ℝ) * p 0 + (1 / 2 : ℝ) * p 1
  let m12 := (1 / 2 : ℝ) * p 1 + (1 / 2 : ℝ) * p 2
  let m23 := (1 / 2 : ℝ) * p 2 + (1 / 2 : ℝ) * p 3
  let m012 := (1 / 2 : ℝ) * m01 + (1 / 2 : ℝ) * m12
  let m123 := (1 / 2 : ℝ) * m12 + (1 / 2 : ℝ) * m23
  let mid := (1 / 2 : ℝ) * m012 + (1 / 2 : ℝ) * m123
  fun k => match k with
    | ⟨0, _⟩ => mid
    | ⟨1, _⟩ => m123
    | ⟨2, _⟩ => m23
    | ⟨3, _⟩ => p 3

/-- Exact de Casteljau left midpoint subdivision identity:
evaluating the left control net at `t` reproduces the original polynomial at `t / 2`. -/
theorem deCasteljauMidLeft_eval_eq (p : Fin 4 → ℝ) (t : ℝ) :
    bernstein3Eval (deCasteljauMidLeft p) t = bernstein3Eval p (t / 2) := by
  unfold bernstein3Eval deCasteljauMidLeft
  simp only [Fin.sum_univ_four, bernstein3Basis]
  ring

/-- Exact de Casteljau right midpoint subdivision identity:
evaluating the right control net at `t` reproduces the original polynomial at `(1 + t) / 2`. -/
theorem deCasteljauMidRight_eval_eq (p : Fin 4 → ℝ) (t : ℝ) :
    bernstein3Eval (deCasteljauMidRight p) t = bernstein3Eval p ((1 + t) / 2) := by
  unfold bernstein3Eval deCasteljauMidRight
  simp only [Fin.sum_univ_four, bernstein3Basis]
  ring

/-- Soundness of de Casteljau midpoint subdivision for continuous range certification:
if both midpoint-subdivided control nets lie in `[lo, hi]`, then the original cubic
Bernstein polynomial lies in `[lo, hi]` on the entire interval `[0, 1]`. -/
theorem deCasteljauMid_enclosure_sound (p : Fin 4 → ℝ) {lo hi u : ℝ}
    (hL_lo : ∀ k : Fin 4, lo ≤ deCasteljauMidLeft p k)
    (hL_hi : ∀ k : Fin 4, deCasteljauMidLeft p k ≤ hi)
    (hR_lo : ∀ k : Fin 4, lo ≤ deCasteljauMidRight p k)
    (hR_hi : ∀ k : Fin 4, deCasteljauMidRight p k ≤ hi)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    lo ≤ bernstein3Eval p u ∧ bernstein3Eval p u ≤ hi := by
  by_cases hhalf : u ≤ 1 / 2
  · have ht0 : 0 ≤ 2 * u := by linarith
    have ht1 : 2 * u ≤ 1 := by linarith
    have hEq : bernstein3Eval (deCasteljauMidLeft p) (2 * u) = bernstein3Eval p u := by
      rw [deCasteljauMidLeft_eval_eq]
      congr 1
      ring
    rw [← hEq]
    exact bernstein3Eval_mem_bounds (deCasteljauMidLeft p) hL_lo hL_hi ht0 ht1
  · have ht0 : 0 ≤ 2 * u - 1 := by linarith
    have ht1 : 2 * u - 1 ≤ 1 := by linarith
    have hEq : bernstein3Eval (deCasteljauMidRight p) (2 * u - 1) = bernstein3Eval p u := by
      rw [deCasteljauMidRight_eval_eq]
      congr 1
      ring
    rw [← hEq]
    exact bernstein3Eval_mem_bounds (deCasteljauMidRight p) hR_lo hR_hi ht0 ht1

#print axioms rotateSubspace_isHermitian
#print axioms unitary_mul_conjTranspose_of_conjTranspose_mul
#print axioms trace_unitary_mul_invariant
#print axioms trace_hermitian_mul_im_zero
#print axioms trace_hermitian_mul_eq_ofReal
#print axioms trace_hermitian_sq_eq_frobNormSq
#print axioms subspaceVelocityTrace_unitary_invariant
#print axioms subspaceVelocityTrace_symm
#print axioms subspaceVelocityLinComb_isHermitian
#print axioms subspaceVelocityTrace_bilinear
#print axioms subspaceVelocityTrace_quad_form
#print axioms subspaceVelocityTrace_quad_form_eq_frobNormSq
#print axioms subspaceVelocityTrace_psd
#print axioms subspaceVelocityTrace_diagonal
#print axioms subspaceMoment_unitary_invariant
#print axioms subspaceMoment_symm
#print axioms subspaceMoment_bilinear
#print axioms subspaceMoment_even_psd
#print axioms subspaceSchurComplement_psd
#print axioms bernstein3Basis_sum_eq_one
#print axioms bernstein3Basis_nonneg
#print axioms bernstein3Eval_mem_bounds
#print axioms bernstein3Eval_mem_convex_hull
#print axioms bernstein3DEval_mem_bounds
#print axioms hermiteToBernstein1D_eval_eq
#print axioms deCasteljauMidLeft_eval_eq
#print axioms deCasteljauMidRight_eval_eq
#print axioms deCasteljauMid_enclosure_sound

end BaandiMath.Transport
