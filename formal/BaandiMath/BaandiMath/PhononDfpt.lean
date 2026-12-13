import Mathlib

/-!
# BAANDI Issue #228 — Formal Mathematical Verification of Native Phonon DFPT (Level 1)

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 theoretical guarantees
for norm-conserving plane-wave Density Functional Perturbation Theory (DFPT) in
`docs/research/phonon-dfpt-spec.md` and `docs/decisions/0071-phonon-dfpt-linear-response.md`,
mapped hypothesis-by-hypothesis to Rust in `docs/research/phonon-dfpt-formal-map.md`:

* **D1 (Occupied-state gauge orthogonality & projection idempotence).**
  For orthonormal occupied Bloch states `U : Matrix n occ ℂ` (`Uᴴ * U = 1`),
  `P_v = U Uᴴ` and `P_c = 1 - P_v` are Hermitian idempotents with `P_v P_c = P_c P_v = 0`,
  invariant under occupied-subspace unitary rotations `U ↦ U Q` (`Q Qᴴ = 1`),
  satisfying the exact parallel-transport gauge equivalence
  `P_c x = x ↔ P_v x = 0 ↔ Uᴴ x = 0` and the Pythagorean norm decomposition
  `‖x‖² = ‖P_v x‖² + ‖P_c x‖²`.

* **D2 (Projected and shifted Sternheimer operators: self-adjointness, coercivity,
  whole-space SPD, and automatic gauge preservation).**
  For Hermitian `H` with occupied invariant subspace `Range(P_v)` (proven directly
  from occupied eigenstates `H U = U diag(ε_occ)` with `E_min ≤ ε_occ ≤ E_v`) and
  conduction spectrum `≥ E_c` (`Δ = E_c - E_v > 0`):
  - The projected Sternheimer operator `P_c (H - ε I) P_c` is Hermitian, strictly
    positive definite and `Δ`-coercive on `Range(P_c)` for `ε ≤ E_v`, with unique
    solution in `Range(P_c)`.
  - The shifted operator `A = H + α P_v - ε I` is Hermitian, coincides identically
    with `P_c (H - ε I) P_c` on `Range(P_c)`, splits block-diagonally across
    `Range(P_c) ⊕ Range(P_v)`, is strictly positive definite on the entire space
    whenever `α > E_v - E_min` (and `Δ`-coercive on the entire space whenever
    `α ≥ E_c - E_min`), and any solution of `A x = -P_c rhs` automatically satisfies
    exact parallel-transport gauge `P_v x = 0` and solves the projected Sternheimer
    equation.

* **D3 (Variational stationarity — Wigner's 2n+1 Hylleraas functional).**
  For Hermitian `A`, the second-order Hylleraas quadratic functional
  `J(x) = Re⟨x, A x⟩ + 2 Re⟨x, b⟩` satisfies the exact perturbation identity
  `J(x) - J(x*) = Re⟨x - x*, A (x - x*)⟩` at `A x* = -b`, attains its unique global
  minimum at `x*` when `A` is SPD, evaluates on-shell to `Re⟨x*, b⟩ = -Re⟨x*, A x*⟩`,
  and exhibits strictly quadratic `O(‖x - x*‖²)` energy error bounds.

* **D4 (Dynamical matrix Hermiticity, `q / -q` conjugation invariance, and ASR
  translational zero modes).**
  - Every Hermitian dynamical matrix `D(q)` has real quadratic forms and real
    eigenvalues (`ω² ∈ ℝ`).
  - When `D(-q) = conj(D(q))`, `D(q)` and `D(-q)` have identical quadratic forms
    under `v ↦ conj(v)`, identical real eigenvalues, and matching orthonormal
    eigenbases (`V ↦ conj(V)`), establishing identical real phonon spectra with
    multiplicities.
  - Whenever a `3N × 3N` force-constant matrix `C` satisfies the acoustic sum rule
    `∑_{κ'} C_{(κ,α),(κ',β)} = 0`, every uniform rigid translation `u_{(κ,α)} = c_α`
    lies in `ker(C)`, the mass-weighted dynamical matrix `D(0)` is Hermitian (when
    `C` is Hermitian), and the three pairwise-orthogonal mass-weighted rigid
    translations `e_{(κ,α)} = √(M_κ) c_α` span a 3-dimensional zero eigenspace
    in `ker(D(0))`.

All theorems are proved with zero `sorry`, zero `admit`, and zero custom `axiom`
declarations, audited with `scripts/check_lean.sh`.
-/

namespace BaandiMath.PhononDfpt

open Matrix BigOperators

variable {n occ atom : Type*} [Fintype n] [Fintype occ] [Fintype atom]

/-! ## Inner product and Hermitian form primitives -/

/-- Physics inner product `⟨u, v⟩ = ∑ i, conj(u i) * v i` (conjugate-linear in the first
argument, linear in the second). -/
def innerC {α : Type*} [Fintype α] (u v : α → ℂ) : ℂ :=
  ∑ i, star (u i) * v i

/-- Squared Euclidean norm `‖u‖² = ∑ i, |u i|² = Re⟨u, u⟩`. -/
noncomputable def normSqC {α : Type*} [Fintype α] (u : α → ℂ) : ℝ :=
  ∑ i, Complex.normSq (u i)

private theorem innerC_self_eq_ofReal {α : Type*} [Fintype α] (u : α → ℂ) :
    innerC u u = (normSqC u : ℂ) := by
  unfold innerC normSqC
  rw [Complex.ofReal_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Complex.star_def, mul_comm, Complex.mul_conj]

private theorem innerC_self_re {α : Type*} [Fintype α] (u : α → ℂ) :
    (innerC u u).re = normSqC u := by
  rw [innerC_self_eq_ofReal, Complex.ofReal_re]

private theorem normSqC_nonneg {α : Type*} [Fintype α] (u : α → ℂ) : 0 ≤ normSqC u :=
  Finset.sum_nonneg (fun _ _ => Complex.normSq_nonneg _)

private theorem normSqC_pos {α : Type*} [Fintype α] {u : α → ℂ} (h : u ≠ 0) :
    0 < normSqC u := by
  rcases Function.ne_iff.mp h with ⟨i, hi⟩
  have hpos : 0 < Complex.normSq (u i) := Complex.normSq_pos.mpr hi
  exact lt_of_lt_of_le hpos
    (Finset.single_le_sum (fun j _ => Complex.normSq_nonneg (u j)) (Finset.mem_univ i))

private theorem innerC_add_right {α : Type*} [Fintype α] (u v w : α → ℂ) :
    innerC u (v + w) = innerC u v + innerC u w := by
  unfold innerC
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply]
  ring

private theorem innerC_add_left {α : Type*} [Fintype α] (u v w : α → ℂ) :
    innerC (u + v) w = innerC u w + innerC v w := by
  unfold innerC
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply, star_add]
  ring

private theorem innerC_sub_right {α : Type*} [Fintype α] (u v w : α → ℂ) :
    innerC u (v - w) = innerC u v - innerC u w := by
  unfold innerC
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply]
  ring

private theorem innerC_sub_left {α : Type*} [Fintype α] (u v w : α → ℂ) :
    innerC (u - v) w = innerC u w - innerC v w := by
  unfold innerC
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply, star_sub]
  ring

private theorem innerC_zero_right {α : Type*} [Fintype α] (u : α → ℂ) :
    innerC u 0 = 0 := by
  simp [innerC]

private theorem innerC_zero_left {α : Type*} [Fintype α] (v : α → ℂ) :
    innerC 0 v = 0 := by
  simp [innerC]

private theorem innerC_smul_right {α : Type*} [Fintype α] (a : ℂ) (u v : α → ℂ) :
    innerC u (a • v) = a * innerC u v := by
  unfold innerC
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

private theorem innerC_conj {α : Type*} [Fintype α] (u v : α → ℂ) :
    innerC v u = star (innerC u v) := by
  unfold innerC
  rw [star_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [star_mul, star_star, mul_comm]

private theorem innerC_mulVec {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℂ) (u : α → ℂ) (v : β → ℂ) :
    innerC u (A *ᵥ v) = innerC (Aᴴ *ᵥ u) v := by
  unfold innerC
  simp only [mulVec, dotProduct, conjTranspose_apply, Finset.mul_sum, Finset.sum_mul,
    star_sum, star_mul, star_star]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  ring

private theorem innerC_herm_swap (A : Matrix n n ℂ) (hA : Aᴴ = A) (u v : n → ℂ) :
    innerC u (A *ᵥ v) = star (innerC v (A *ᵥ u)) := by
  rw [innerC_mulVec, hA, innerC_conj]

private theorem real_smul_one_mulVec [DecidableEq n] (c : ℝ) (v : n → ℂ) :
    ((c : ℂ) • (1 : Matrix n n ℂ)) *ᵥ v = (c : ℂ) • v := by
  rw [Matrix.smul_mulVec, Matrix.one_mulVec]

/-! ## Section D1: Occupied-state gauge orthogonality & projection idempotence -/

/-- Occupied-subspace orthogonal projector `P_v = U Uᴴ`. -/
def occProjector (U : Matrix n occ ℂ) : Matrix n n ℂ :=
  U * Uᴴ

/-- Conduction-subspace orthogonal projector `P_c = I - U Uᴴ`. -/
def condProjector [DecidableEq n] (U : Matrix n occ ℂ) : Matrix n n ℂ :=
  1 - occProjector U

omit [Fintype n] in
/-- D1 (a): `P_v` is Hermitian (`P_vᴴ = P_v`). -/
theorem occProjector_hermitian (U : Matrix n occ ℂ) :
    (occProjector U)ᴴ = occProjector U := by
  unfold occProjector
  rw [conjTranspose_mul, conjTranspose_conjTranspose]

/-- D1 (b): For orthonormal occupied orbitals `Uᴴ U = I`, `P_v` is idempotent (`P_v² = P_v`). -/
theorem occProjector_idempotent [DecidableEq occ] (U : Matrix n occ ℂ)
    (hU : Uᴴ * U = 1) :
    occProjector U * occProjector U = occProjector U := by
  unfold occProjector
  calc
    (U * Uᴴ) * (U * Uᴴ) = U * (Uᴴ * U) * Uᴴ := by simp only [Matrix.mul_assoc]
    _ = U * (1 : Matrix occ occ ℂ) * Uᴴ := by rw [hU]
    _ = U * Uᴴ := by rw [Matrix.mul_one]

omit [Fintype n] in
/-- D1 (c): `P_c = I - P_v` is Hermitian (`P_cᴴ = P_c`). -/
theorem condProjector_hermitian [DecidableEq n] (U : Matrix n occ ℂ) :
    (condProjector U)ᴴ = condProjector U := by
  unfold condProjector
  rw [conjTranspose_sub, conjTranspose_one, occProjector_hermitian]

/-- D1 (d): For orthonormal occupied orbitals `Uᴴ U = I`, `P_c` is idempotent (`P_c² = P_c`). -/
theorem condProjector_idempotent [DecidableEq n] [DecidableEq occ] (U : Matrix n occ ℂ)
    (hU : Uᴴ * U = 1) :
    condProjector U * condProjector U = condProjector U := by
  unfold condProjector
  rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
    Matrix.mul_one, occProjector_idempotent U hU]
  abel

/-- D1 (e): Mutual orthogonality `P_v P_c = 0`. -/
theorem occProjector_mul_condProjector [DecidableEq n] [DecidableEq occ] (U : Matrix n occ ℂ)
    (hU : Uᴴ * U = 1) :
    occProjector U * condProjector U = 0 := by
  unfold condProjector
  rw [Matrix.mul_sub, Matrix.mul_one, occProjector_idempotent U hU, sub_self]

/-- D1 (f): Mutual orthogonality `P_c P_v = 0`. -/
theorem condProjector_mul_occProjector [DecidableEq n] [DecidableEq occ] (U : Matrix n occ ℂ)
    (hU : Uᴴ * U = 1) :
    condProjector U * occProjector U = 0 := by
  unfold condProjector
  rw [Matrix.sub_mul, Matrix.one_mul, occProjector_idempotent U hU, sub_self]

omit [Fintype n] in
/-- D1 (g): Occupied-subspace unitary gauge invariance. Rotating occupied orbitals
`U ↦ U Q` with `Q Qᴴ = I` leaves both `P_v` and `P_c` identically unchanged. -/
theorem projectors_unitary_gauge_invariant [DecidableEq n] [DecidableEq occ]
    (U : Matrix n occ ℂ) (Q : Matrix occ occ ℂ) (hQ : Q * Qᴴ = 1) :
    occProjector (U * Q) = occProjector U ∧ condProjector (U * Q) = condProjector U := by
  have hPv : occProjector (U * Q) = occProjector U := by
    unfold occProjector
    rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Q, hQ, Matrix.one_mul]
  exact ⟨hPv, by unfold condProjector; rw [hPv]⟩

/-- D1 (h): Parallel-transport gauge equivalence. For orthonormal occupied states `U`
(`Uᴴ U = I`), a response vector `x` lies in `Range(P_c)` (`P_c x = x`) iff `P_v x = 0`,
iff it is orthogonal to every occupied band (`Uᴴ x = 0`, i.e., `⟨ψ_m | δψ⟩ = 0`). -/
theorem parallel_transport_gauge_iff [DecidableEq n] [DecidableEq occ]
    (U : Matrix n occ ℂ) (hU : Uᴴ * U = 1) (x : n → ℂ) :
    (condProjector U *ᵥ x = x ↔ occProjector U *ᵥ x = 0) ∧
    (occProjector U *ᵥ x = 0 ↔ Uᴴ *ᵥ x = 0) := by
  constructor
  · unfold condProjector
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    constructor
    · intro h
      have hsub : x - occProjector U *ᵥ x - x = 0 := by rw [h, sub_self]
      have hneg : -(occProjector U *ᵥ x) = 0 := by
        simpa [sub_eq_add_neg, add_assoc, add_comm, add_left_comm] using hsub
      exact neg_eq_zero.mp hneg
    · intro h
      rw [h, sub_zero]
  · constructor
    · intro h
      have h1 : Uᴴ *ᵥ (occProjector U *ᵥ x) = 0 := by rw [h, mulVec_zero]
      unfold occProjector at h1
      rw [mulVec_mulVec, ← Matrix.mul_assoc, hU, Matrix.one_mul] at h1
      exact h1
    · intro h
      unfold occProjector
      rw [← mulVec_mulVec, h, mulVec_zero]

/-- D1 (i): Any projected vector `P_c y` satisfies exact parallel-transport gauge
`P_v (P_c y) = 0` and `Uᴴ (P_c y) = 0`. -/
theorem condProjector_range_parallel_transport [DecidableEq n] [DecidableEq occ]
    (U : Matrix n occ ℂ) (hU : Uᴴ * U = 1) (y : n → ℂ) :
    occProjector U *ᵥ (condProjector U *ᵥ y) = 0 ∧
    Uᴴ *ᵥ (condProjector U *ᵥ y) = 0 := by
  have hPv : occProjector U *ᵥ (condProjector U *ᵥ y) = 0 := by
    rw [mulVec_mulVec, occProjector_mul_condProjector U hU, zero_mulVec]
  exact ⟨hPv, ((parallel_transport_gauge_iff U hU (condProjector U *ᵥ y)).2).mp hPv⟩

/-- D1 (j): Pythagorean norm decomposition across orthogonal complements `P_v` and
`P_c = 1 - P_v` for any Hermitian idempotent `P_v`. -/
theorem projector_pythagorean [DecidableEq n] (Pv : Matrix n n ℂ)
    (hPvH : Pvᴴ = Pv) (hPvId : Pv * Pv = Pv) (x : n → ℂ) :
    normSqC x = normSqC (Pv *ᵥ x) + normSqC ((1 - Pv) *ᵥ x) := by
  set Pc : Matrix n n ℂ := 1 - Pv
  have hPcH : Pcᴴ = Pc := by
    dsimp [Pc]
    rw [conjTranspose_sub, conjTranspose_one, hPvH]
  have hPvPc : Pv * Pc = 0 := by
    dsimp [Pc]
    rw [Matrix.mul_sub, Matrix.mul_one, hPvId, sub_self]
  have hPcPv : Pc * Pv = 0 := by
    dsimp [Pc]
    rw [Matrix.sub_mul, Matrix.one_mul, hPvId, sub_self]
  have hx : x = Pv *ᵥ x + Pc *ᵥ x := by
    dsimp [Pc]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    abel
  have horth1 : innerC (Pv *ᵥ x) (Pc *ᵥ x) = 0 := by
    rw [← hPvH, ← innerC_mulVec, mulVec_mulVec, hPvPc, zero_mulVec, innerC_zero_right]
  have horth2 : innerC (Pc *ᵥ x) (Pv *ᵥ x) = 0 := by
    rw [← hPcH, ← innerC_mulVec, mulVec_mulVec, hPcPv, zero_mulVec, innerC_zero_right]
  have hinner : innerC x x = innerC (Pv *ᵥ x) (Pv *ᵥ x) + innerC (Pc *ᵥ x) (Pc *ᵥ x) := by
    conv_lhs => rw [hx]
    rw [innerC_add_left, innerC_add_right, innerC_add_right, horth1, horth2]
    ring
  have hre := congrArg Complex.re hinner
  rw [Complex.add_re, innerC_self_re, innerC_self_re, innerC_self_re] at hre
  exact hre

/-! ## Section D2: Projected & shifted Sternheimer operators (SPD, coercivity, gauge) -/

/-- Projected Sternheimer operator `P_c (H - ε I) P_c`. -/
def sternheimerProj [DecidableEq n] (H Pc : Matrix n n ℂ) (ε : ℝ) : Matrix n n ℂ :=
  Pc * (H - (ε : ℂ) • (1 : Matrix n n ℂ)) * Pc

/-- Whole-space shifted Sternheimer operator `H + α P_v - ε I`. -/
def sternheimerShifted [DecidableEq n] (H Pv : Matrix n n ℂ) (α ε : ℝ) : Matrix n n ℂ :=
  H + (α : ℂ) • Pv - (ε : ℂ) • (1 : Matrix n n ℂ)

/-- D2 (a): Occupied eigenstates `H U = U diag(ε_occ)` of a Hermitian Hamiltonian `H`
with `Uᴴ U = I` yield an occupied projector `P_v = U Uᴴ` that commutes with `H` and
satisfies exact spectral bounds `[E_min, E_v]` on `Range(P_v)`. -/
theorem occProjector_comm_and_spectrum_of_eigenstates [DecidableEq occ]
    (H : Matrix n n ℂ) (U : Matrix n occ ℂ) (ε_occ : occ → ℝ) (E_min E_v : ℝ)
    (hH : Hᴴ = H)
    (heig : H * U = U * Matrix.diagonal (fun m => (ε_occ m : ℂ)))
    (hmin : ∀ m, E_min ≤ ε_occ m) (hmax : ∀ m, ε_occ m ≤ E_v) :
    H * occProjector U = occProjector U * H ∧
    (∀ y : n → ℂ, occProjector U *ᵥ y = y →
      E_min * normSqC y ≤ (innerC y (H *ᵥ y)).re ∧
      (innerC y (H *ᵥ y)).re ≤ E_v * normSqC y) := by
  let D : Matrix occ occ ℂ := Matrix.diagonal (fun m => (ε_occ m : ℂ))
  have hDH : Dᴴ = D := by
    ext i j
    by_cases hij : i = j
    · subst hij
      simp [D]
    · simp [D, hij, Ne.symm hij]
  have hcomm : H * occProjector U = occProjector U * H := by
    unfold occProjector
    have hUH : Uᴴ * H = D * Uᴴ := by
      calc
        Uᴴ * H = (H * U)ᴴ := by rw [conjTranspose_mul, hH]
        _ = (U * D)ᴴ := by rw [heig]
        _ = D * Uᴴ := by rw [conjTranspose_mul, hDH]
    calc
      H * (U * Uᴴ) = (H * U) * Uᴴ := by rw [Matrix.mul_assoc]
      _ = (U * D) * Uᴴ := by rw [heig]
      _ = U * (D * Uᴴ) := by rw [Matrix.mul_assoc]
      _ = U * (Uᴴ * H) := by rw [hUH]
      _ = (U * Uᴴ) * H := by rw [Matrix.mul_assoc]
  refine ⟨hcomm, ?_⟩
  intro y hy
  set c : occ → ℂ := Uᴴ *ᵥ y
  have hyU : U *ᵥ c = y := by
    dsimp [c]
    rw [mulVec_mulVec]
    exact hy
  have hnorm : normSqC y = normSqC c := by
    have h1 : innerC y y = innerC c c := by
      calc
        innerC y y = innerC y (U *ᵥ c) := by rw [hyU]
        _ = innerC (Uᴴ *ᵥ y) c := innerC_mulVec U y c
        _ = innerC c c := rfl
    have hre := congrArg Complex.re h1
    rw [innerC_self_re, innerC_self_re] at hre
    exact hre
  have hquad : (innerC y (H *ᵥ y)).re = ∑ m : occ, ε_occ m * Complex.normSq (c m) := by
    have hform : innerC y (H *ᵥ y) = innerC c (D *ᵥ c) := by
      calc
        innerC y (H *ᵥ y) = innerC y (H *ᵥ (U *ᵥ c)) := by rw [hyU]
        _ = innerC y ((H * U) *ᵥ c) := by rw [mulVec_mulVec]
        _ = innerC y ((U * D) *ᵥ c) := by rw [heig]
        _ = innerC y (U *ᵥ (D *ᵥ c)) := by rw [← mulVec_mulVec]
        _ = innerC c (D *ᵥ c) := innerC_mulVec U y (D *ᵥ c)
    rw [hform]
    unfold innerC
    rw [Complex.re_sum]
    apply Finset.sum_congr rfl
    intro m _
    rw [Matrix.mulVec_diagonal]
    have hterm : star (c m) * ((ε_occ m : ℂ) * c m) = ((ε_occ m * Complex.normSq (c m) : ℝ) : ℂ) := by
      rw [Complex.star_def]
      calc
        starRingEnd ℂ (c m) * ((ε_occ m : ℂ) * c m)
          = (ε_occ m : ℂ) * (c m * starRingEnd ℂ (c m)) := by ring
        _ = (ε_occ m : ℂ) * (Complex.normSq (c m) : ℂ) := by rw [Complex.mul_conj]
        _ = ((ε_occ m * Complex.normSq (c m) : ℝ) : ℂ) := by push_cast; rfl
    rw [hterm, Complex.ofReal_re]
  rw [hquad, hnorm]
  unfold normSqC
  rw [Finset.mul_sum, Finset.mul_sum]
  constructor
  · apply Finset.sum_le_sum
    intro m _
    exact mul_le_mul_of_nonneg_right (hmin m) (Complex.normSq_nonneg (c m))
  · apply Finset.sum_le_sum
    intro m _
    exact mul_le_mul_of_nonneg_right (hmax m) (Complex.normSq_nonneg (c m))

/-- D2 (b): The projected Sternheimer operator `P_c (H - ε I) P_c` is self-adjoint. -/
theorem sternheimerProj_hermitian [DecidableEq n] (H Pc : Matrix n n ℂ) (ε : ℝ)
    (hH : Hᴴ = H) (hPc : Pcᴴ = Pc) :
    (sternheimerProj H Pc ε)ᴴ = sternheimerProj H Pc ε := by
  unfold sternheimerProj
  have hmid : (H - (ε : ℂ) • (1 : Matrix n n ℂ))ᴴ = H - (ε : ℂ) • (1 : Matrix n n ℂ) := by
    rw [conjTranspose_sub, conjTranspose_smul, conjTranspose_one, hH,
      Complex.star_def, Complex.conj_ofReal]
  rw [conjTranspose_mul, conjTranspose_mul, hPc, hmid, Matrix.mul_assoc]

/-- D2 (c): Coercivity of the projected Sternheimer operator on `Range(P_c)`.
If `H` has conduction lower bound `E_c` on `Range(P_c)` and `ε ≤ E_v`, then for every
`x ∈ Range(P_c)`, `Re⟨x, P_c (H - ε I) P_c x⟩ ≥ (E_c - E_v) ‖x‖²`. -/
theorem sternheimerProj_coercive_on_range [DecidableEq n] (H Pc : Matrix n n ℂ)
    (E_c E_v ε : ℝ)
    (hPcH : Pcᴴ = Pc)
    (hcond : ∀ y : n → ℂ, Pc *ᵥ y = y → E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hε : ε ≤ E_v)
    (x : n → ℂ) (hx : Pc *ᵥ x = x) :
    (E_c - E_v) * normSqC x ≤ (innerC x (sternheimerProj H Pc ε *ᵥ x)).re := by
  have hform : innerC x (sternheimerProj H Pc ε *ᵥ x) =
      innerC x (H *ᵥ x) - (ε : ℂ) * innerC x x := by
    unfold sternheimerProj
    rw [← mulVec_mulVec, ← mulVec_mulVec, innerC_mulVec, hPcH, hx,
      Matrix.sub_mulVec, real_smul_one_mulVec, innerC_sub_right, innerC_smul_right]
  rw [hform, Complex.sub_re, Complex.re_ofReal_mul, innerC_self_re]
  have hc := hcond x hx
  have hn := normSqC_nonneg x
  nlinarith

/-- D2 (d): Strict positive definiteness of the projected Sternheimer operator on `Range(P_c)`
for insulators with positive gap `Δ = E_c - E_v > 0` and occupied eigenvalue `ε ≤ E_v`. -/
theorem sternheimerProj_spd_on_range [DecidableEq n] (H Pc : Matrix n n ℂ)
    (E_c E_v ε : ℝ)
    (hPcH : Pcᴴ = Pc)
    (hcond : ∀ y : n → ℂ, Pc *ᵥ y = y → E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hgap : 0 < E_c - E_v) (hε : ε ≤ E_v)
    (x : n → ℂ) (hx : Pc *ᵥ x = x) (hne : x ≠ 0) :
    0 < (innerC x (sternheimerProj H Pc ε *ᵥ x)).re := by
  have hcoerc := sternheimerProj_coercive_on_range H Pc E_c E_v ε hPcH hcond hε x hx
  have hpos : 0 < (E_c - E_v) * normSqC x := mul_pos hgap (normSqC_pos hne)
  linarith

/-- D2 (e): Uniqueness of the projected Sternheimer solution in `Range(P_c)`. -/
theorem sternheimerProj_unique_solution_on_range [DecidableEq n] (H Pc : Matrix n n ℂ)
    (E_c E_v ε : ℝ)
    (hPcH : Pcᴴ = Pc)
    (hcond : ∀ y : n → ℂ, Pc *ᵥ y = y → E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hgap : 0 < E_c - E_v) (hε : ε ≤ E_v)
    (x₁ x₂ b : n → ℂ)
    (hx₁ : Pc *ᵥ x₁ = x₁) (hx₂ : Pc *ᵥ x₂ = x₂)
    (hs₁ : sternheimerProj H Pc ε *ᵥ x₁ = b)
    (hs₂ : sternheimerProj H Pc ε *ᵥ x₂ = b) :
    x₁ = x₂ := by
  by_contra hne
  have hdiff_ne : x₁ - x₂ ≠ 0 := sub_ne_zero.mpr hne
  have hdiff_range : Pc *ᵥ (x₁ - x₂) = x₁ - x₂ := by
    rw [Matrix.mulVec_sub, hx₁, hx₂]
  have hdiff_zero : sternheimerProj H Pc ε *ᵥ (x₁ - x₂) = 0 := by
    rw [Matrix.mulVec_sub, hs₁, hs₂, sub_self]
  have hpos := sternheimerProj_spd_on_range H Pc E_c E_v ε hPcH hcond hgap hε
    (x₁ - x₂) hdiff_range hdiff_ne
  rw [hdiff_zero, innerC_zero_right, Complex.zero_re] at hpos
  exact lt_irrefl 0 hpos

omit [Fintype n] in
/-- D2 (f): The shifted Sternheimer operator `H + α P_v - ε I` is self-adjoint. -/
theorem sternheimerShifted_hermitian [DecidableEq n] (H Pv : Matrix n n ℂ) (α ε : ℝ)
    (hH : Hᴴ = H) (hPv : Pvᴴ = Pv) :
    (sternheimerShifted H Pv α ε)ᴴ = sternheimerShifted H Pv α ε := by
  unfold sternheimerShifted
  rw [conjTranspose_sub, conjTranspose_add, conjTranspose_smul, conjTranspose_smul,
    conjTranspose_one, hH, hPv, Complex.star_def, Complex.conj_ofReal, Complex.conj_ofReal]

/-- D2 (g): Exact coincidence of the shifted operator `H + α P_v - ε I` with the projected
Sternheimer operator `P_c (H - ε I) P_c` on `Range(P_c)` whenever `H` commutes with `P_v`. -/
theorem sternheimerShifted_eq_proj_on_range [DecidableEq n] (H Pv : Matrix n n ℂ) (α ε : ℝ)
    (hPvId : Pv * Pv = Pv) (hcomm : H * Pv = Pv * H) :
    let Pc := (1 : Matrix n n ℂ) - Pv
    sternheimerShifted H Pv α ε * Pc = sternheimerProj H Pc ε ∧
    (∀ x : n → ℂ, Pc *ᵥ x = x →
      sternheimerShifted H Pv α ε *ᵥ x = sternheimerProj H Pc ε *ᵥ x) := by
  intro Pc
  have hPvPc : Pv * Pc = 0 := by
    dsimp [Pc]
    rw [Matrix.mul_sub, Matrix.mul_one, hPvId, sub_self]
  have hPcId : Pc * Pc = Pc := by
    dsimp [Pc]
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
      Matrix.mul_one, hPvId]
    abel
  have hcomm_Pc : H * Pc = Pc * H := by
    dsimp [Pc]
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, hcomm]
  have hmat : sternheimerShifted H Pv α ε * Pc = sternheimerProj H Pc ε := by
    unfold sternheimerShifted sternheimerProj
    calc
      (H + (α : ℂ) • Pv - (ε : ℂ) • (1 : Matrix n n ℂ)) * Pc
        = H * Pc + (α : ℂ) • (Pv * Pc) - (ε : ℂ) • ((1 : Matrix n n ℂ) * Pc) := by
            rw [Matrix.sub_mul, Matrix.add_mul, Matrix.smul_mul, Matrix.smul_mul]
      _ = H * Pc - (ε : ℂ) • Pc := by rw [hPvPc, smul_zero, add_zero, Matrix.one_mul]
      _ = Pc * H * Pc - (ε : ℂ) • (Pc * Pc) := by
            rw [hPcId, ← hcomm_Pc, Matrix.mul_assoc, hPcId]
      _ = Pc * (H - (ε : ℂ) • (1 : Matrix n n ℂ)) * Pc := by
            symm
            rw [Matrix.mul_sub Pc H, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
              Matrix.mul_one]
  refine ⟨hmat, ?_⟩
  intro x hx
  calc
    sternheimerShifted H Pv α ε *ᵥ x
      = sternheimerShifted H Pv α ε *ᵥ (Pc *ᵥ x) := by rw [hx]
    _ = (sternheimerShifted H Pv α ε * Pc) *ᵥ x := by rw [mulVec_mulVec]
    _ = sternheimerProj H Pc ε *ᵥ x := by rw [hmat]

/-- D2 (h): Exact block-diagonal quadratic form decomposition of `H + α P_v - ε I` across
`Range(P_c) ⊕ Range(P_v)` (cross terms vanish identically). -/
theorem sternheimerShifted_quad_split [DecidableEq n] (H Pv : Matrix n n ℂ) (α ε : ℝ)
    (hPvH : Pvᴴ = Pv) (hPvId : Pv * Pv = Pv) (hcomm : H * Pv = Pv * H) (x : n → ℂ) :
    let Pc := (1 : Matrix n n ℂ) - Pv
    innerC x (sternheimerShifted H Pv α ε *ᵥ x) =
      innerC (Pc *ᵥ x) ((H - (ε : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pc *ᵥ x)) +
      innerC (Pv *ᵥ x) ((H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pv *ᵥ x)) := by
  intro Pc
  have hPcH : Pcᴴ = Pc := by
    dsimp [Pc]
    rw [conjTranspose_sub, conjTranspose_one, hPvH]
  have hPvPc : Pv * Pc = 0 := by
    dsimp [Pc]
    rw [Matrix.mul_sub, Matrix.mul_one, hPvId, sub_self]
  have hPcPv : Pc * Pv = 0 := by
    dsimp [Pc]
    rw [Matrix.sub_mul, Matrix.one_mul, hPvId, sub_self]
  have hcomm_Pc : H * Pc = Pc * H := by
    dsimp [Pc]
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, hcomm]
  have hx : x = Pc *ᵥ x + Pv *ᵥ x := by
    dsimp [Pc]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    abel
  -- Action on Range(Pc)
  have hAPc : sternheimerShifted H Pv α ε *ᵥ (Pc *ᵥ x) =
      (H - (ε : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pc *ᵥ x) := by
    have h0 : Pv *ᵥ (Pc *ᵥ x) = 0 := by rw [mulVec_mulVec, hPvPc, zero_mulVec]
    unfold sternheimerShifted
    rw [Matrix.sub_mulVec (H + (α : ℂ) • Pv), Matrix.add_mulVec, Matrix.smul_mulVec, h0,
      smul_zero, add_zero, ← Matrix.sub_mulVec]
  -- Action on Range(Pv)
  have hAPv : sternheimerShifted H Pv α ε *ᵥ (Pv *ᵥ x) =
      (H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pv *ᵥ x) := by
    have h1 : Pv *ᵥ (Pv *ᵥ x) = Pv *ᵥ x := by rw [mulVec_mulVec, hPvId]
    unfold sternheimerShifted
    rw [Matrix.sub_mulVec (H + (α : ℂ) • Pv), Matrix.add_mulVec, Matrix.smul_mulVec, h1,
      real_smul_one_mulVec, Matrix.add_mulVec, real_smul_one_mulVec]
    ext i
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Complex.ofReal_sub]
    ring
  -- Vanishing cross terms: Pv * (H - ε I) * Pc = 0 and Pc * (H + (α - ε) I) * Pv = 0
  have hcross1 : innerC (Pv *ᵥ x) ((H - (ε : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pc *ᵥ x)) = 0 := by
    rw [← hPvH, ← innerC_mulVec, mulVec_mulVec, mulVec_mulVec]
    have hzero : Pv * (H - (ε : ℂ) • (1 : Matrix n n ℂ)) * Pc = 0 := by
      calc
        Pv * (H - (ε : ℂ) • (1 : Matrix n n ℂ)) * Pc
          = (Pv * H - (ε : ℂ) • Pv) * Pc := by
              rw [Matrix.mul_sub Pv H, Matrix.mul_smul, Matrix.mul_one]
        _ = (H * Pv) * Pc - (ε : ℂ) • (Pv * Pc) := by
              rw [← hcomm, Matrix.sub_mul, Matrix.smul_mul]
        _ = H * (Pv * Pc) - (ε : ℂ) • (Pv * Pc) := by rw [Matrix.mul_assoc]
        _ = 0 := by rw [hPvPc, Matrix.mul_zero, smul_zero, sub_self]
    rw [hzero, zero_mulVec, innerC_zero_right]
  have hcross2 : innerC (Pc *ᵥ x) ((H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pv *ᵥ x)) = 0 := by
    rw [← hPcH, ← innerC_mulVec, mulVec_mulVec, mulVec_mulVec]
    have hzero : Pc * (H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * Pv = 0 := by
      calc
        Pc * (H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) * Pv
          = (Pc * H + ((α - ε : ℝ) : ℂ) • Pc) * Pv := by
              rw [Matrix.mul_add Pc H, Matrix.mul_smul, Matrix.mul_one]
        _ = (H * Pc) * Pv + ((α - ε : ℝ) : ℂ) • (Pc * Pv) := by
              rw [← hcomm_Pc, Matrix.add_mul, Matrix.smul_mul]
        _ = H * (Pc * Pv) + ((α - ε : ℝ) : ℂ) • (Pc * Pv) := by rw [Matrix.mul_assoc]
        _ = 0 := by rw [hPcPv, Matrix.mul_zero, smul_zero, add_zero]
    rw [hzero, zero_mulVec, innerC_zero_right]
  conv_lhs => rw [hx]
  rw [Matrix.mulVec_add, hAPc, hAPv, innerC_add_left, innerC_add_right, innerC_add_right,
    hcross1, hcross2]
  ring

/-- D2 (i): Whole-space coercivity of the shifted Sternheimer operator `H + α P_v - ε I`.
With conduction lower bound `E_c` on `Range(P_c)`, occupied lower bound `E_min` on
`Range(P_v)`, and `ε ≤ E_v`, for EVERY vector `x` in the full plane-wave space:
`min (E_c - E_v) (E_min + α - E_v) * ‖x‖² ≤ Re⟨x, (H + α P_v - ε I) x⟩`. -/
theorem sternheimerShifted_coercive [DecidableEq n] (H Pv : Matrix n n ℂ)
    (E_min E_v E_c α ε : ℝ)
    (hPvH : Pvᴴ = Pv) (hPvId : Pv * Pv = Pv) (hcomm : H * Pv = Pv * H)
    (hcond : ∀ y : n → ℂ, ((1 : Matrix n n ℂ) - Pv) *ᵥ y = y →
      E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hocc : ∀ y : n → ℂ, Pv *ᵥ y = y →
      E_min * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hε : ε ≤ E_v)
    (x : n → ℂ) :
    min (E_c - E_v) (E_min + α - E_v) * normSqC x ≤
      (innerC x (sternheimerShifted H Pv α ε *ᵥ x)).re := by
  set Pc : Matrix n n ℂ := 1 - Pv
  have hPcId : Pc * Pc = Pc := by
    dsimp [Pc]
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
      Matrix.mul_one, hPvId]
    abel
  have hsplit := sternheimerShifted_quad_split H Pv α ε hPvH hPvId hcomm x
  dsimp only at hsplit
  rw [hsplit, Complex.add_re]
  -- Conduction block lower bound
  have hPc_in : Pc *ᵥ (Pc *ᵥ x) = Pc *ᵥ x := by rw [mulVec_mulVec, hPcId]
  have hre_c : (innerC (Pc *ᵥ x) ((H - (ε : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pc *ᵥ x))).re =
      (innerC (Pc *ᵥ x) (H *ᵥ (Pc *ᵥ x))).re - ε * normSqC (Pc *ᵥ x) := by
    have hsub : (H - (ε : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pc *ᵥ x) =
        H *ᵥ (Pc *ᵥ x) - (ε : ℂ) • (Pc *ᵥ x) := by
      rw [Matrix.sub_mulVec, real_smul_one_mulVec]
    rw [hsub, innerC_sub_right, innerC_smul_right,
      Complex.sub_re, Complex.re_ofReal_mul, innerC_self_re]
  have hlb_c : (E_c - E_v) * normSqC (Pc *ᵥ x) ≤
      (innerC (Pc *ᵥ x) ((H - (ε : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pc *ᵥ x))).re := by
    rw [hre_c]
    have hc := hcond (Pc *ᵥ x) hPc_in
    have hn := normSqC_nonneg (Pc *ᵥ x)
    nlinarith
  -- Occupied block lower bound
  have hPv_in : Pv *ᵥ (Pv *ᵥ x) = Pv *ᵥ x := by rw [mulVec_mulVec, hPvId]
  have hre_v : (innerC (Pv *ᵥ x) ((H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pv *ᵥ x))).re =
      (innerC (Pv *ᵥ x) (H *ᵥ (Pv *ᵥ x))).re + (α - ε) * normSqC (Pv *ᵥ x) := by
    rw [Matrix.add_mulVec, real_smul_one_mulVec, innerC_add_right, innerC_smul_right,
      Complex.add_re, Complex.re_ofReal_mul, innerC_self_re]
  have hlb_v : (E_min + α - E_v) * normSqC (Pv *ᵥ x) ≤
      (innerC (Pv *ᵥ x) ((H + ((α - ε : ℝ) : ℂ) • (1 : Matrix n n ℂ)) *ᵥ (Pv *ᵥ x))).re := by
    rw [hre_v]
    have hv := hocc (Pv *ᵥ x) hPv_in
    have hn := normSqC_nonneg (Pv *ᵥ x)
    nlinarith
  have hpyth := projector_pythagorean Pv hPvH hPvId x
  set μ : ℝ := min (E_c - E_v) (E_min + α - E_v)
  have hμ1 : μ ≤ E_c - E_v := min_le_left _ _
  have hμ2 : μ ≤ E_min + α - E_v := min_le_right _ _
  have h1 : μ * normSqC (Pc *ᵥ x) ≤ (E_c - E_v) * normSqC (Pc *ᵥ x) :=
    mul_le_mul_of_nonneg_right hμ1 (normSqC_nonneg _)
  have h2 : μ * normSqC (Pv *ᵥ x) ≤ (E_min + α - E_v) * normSqC (Pv *ᵥ x) :=
    mul_le_mul_of_nonneg_right hμ2 (normSqC_nonneg _)
  rw [hpyth]
  linarith

/-- D2 (j): Gap-optimal coercivity of `H + α P_v - ε I`. When `α ≥ E_c - E_min`, the
whole-space lower bound matches the conduction gap `Δ = E_c - E_v` identically. -/
theorem sternheimerShifted_coercive_gap [DecidableEq n] (H Pv : Matrix n n ℂ)
    (E_min E_v E_c α ε : ℝ)
    (hPvH : Pvᴴ = Pv) (hPvId : Pv * Pv = Pv) (hcomm : H * Pv = Pv * H)
    (hcond : ∀ y : n → ℂ, ((1 : Matrix n n ℂ) - Pv) *ᵥ y = y →
      E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hocc : ∀ y : n → ℂ, Pv *ᵥ y = y →
      E_min * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hα : E_c - E_min ≤ α) (hε : ε ≤ E_v)
    (x : n → ℂ) :
    (E_c - E_v) * normSqC x ≤ (innerC x (sternheimerShifted H Pv α ε *ᵥ x)).re := by
  have hcoerc := sternheimerShifted_coercive H Pv E_min E_v E_c α ε
    hPvH hPvId hcomm hcond hocc hε x
  have hmin : min (E_c - E_v) (E_min + α - E_v) = E_c - E_v :=
    min_eq_left (by linarith)
  rw [hmin] at hcoerc
  exact hcoerc

/-- D2 (k): Strict positive definiteness of `H + α P_v - ε I` on the ENTIRE space
whenever `0 < E_c - E_v`, `α > E_v - E_min`, and `ε ≤ E_v`. -/
theorem sternheimerShifted_spd [DecidableEq n] (H Pv : Matrix n n ℂ)
    (E_min E_v E_c α ε : ℝ)
    (hPvH : Pvᴴ = Pv) (hPvId : Pv * Pv = Pv) (hcomm : H * Pv = Pv * H)
    (hcond : ∀ y : n → ℂ, ((1 : Matrix n n ℂ) - Pv) *ᵥ y = y →
      E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hocc : ∀ y : n → ℂ, Pv *ᵥ y = y →
      E_min * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hgap : 0 < E_c - E_v) (hα : E_v - E_min < α) (hε : ε ≤ E_v)
    (x : n → ℂ) (hne : x ≠ 0) :
    0 < (innerC x (sternheimerShifted H Pv α ε *ᵥ x)).re := by
  have hcoerc := sternheimerShifted_coercive H Pv E_min E_v E_c α ε
    hPvH hPvId hcomm hcond hocc hε x
  have hμpos : 0 < min (E_c - E_v) (E_min + α - E_v) :=
    lt_min hgap (by linarith)
  have hpos : 0 < min (E_c - E_v) (E_min + α - E_v) * normSqC x :=
    mul_pos hμpos (normSqC_pos hne)
  linarith

/-- D2 (l): Automatic parallel-transport gauge & equivalence of the shifted linear system.
Any solution `x` of the whole-space shifted Sternheimer equation
`(H + α P_v - ε I) x = -P_c rhs` automatically satisfies exact occupied-state gauge
`P_v x = 0` (`P_c x = x`) and solves the projected Sternheimer equation
`P_c (H - ε I) P_c x = -P_c rhs`. -/
theorem sternheimerShifted_solution_gauge_and_equivalence [DecidableEq n] (H Pv : Matrix n n ℂ)
    (E_min E_v E_c α ε : ℝ)
    (hPvH : Pvᴴ = Pv) (hPvId : Pv * Pv = Pv) (hcomm : H * Pv = Pv * H)
    (hcond : ∀ y : n → ℂ, ((1 : Matrix n n ℂ) - Pv) *ᵥ y = y →
      E_c * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hocc : ∀ y : n → ℂ, Pv *ᵥ y = y →
      E_min * normSqC y ≤ (innerC y (H *ᵥ y)).re)
    (hgap : 0 < E_c - E_v) (hα : E_v - E_min < α) (hε : ε ≤ E_v)
    (x rhs : n → ℂ)
    (hsol : sternheimerShifted H Pv α ε *ᵥ x = -(((1 : Matrix n n ℂ) - Pv) *ᵥ rhs)) :
    Pv *ᵥ x = 0 ∧
    ((1 : Matrix n n ℂ) - Pv) *ᵥ x = x ∧
    sternheimerProj H ((1 : Matrix n n ℂ) - Pv) ε *ᵥ x = -(((1 : Matrix n n ℂ) - Pv) *ᵥ rhs) := by
  set Pc : Matrix n n ℂ := 1 - Pv
  have hPvPc : Pv * Pc = 0 := by
    dsimp [Pc]
    rw [Matrix.mul_sub, Matrix.mul_one, hPvId, sub_self]
  have hcommA : Pv * sternheimerShifted H Pv α ε = sternheimerShifted H Pv α ε * Pv := by
    unfold sternheimerShifted
    rw [Matrix.mul_sub, Matrix.mul_add, Matrix.sub_mul, Matrix.add_mul,
      Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, Matrix.one_mul, hcomm]
  have hAPvx : sternheimerShifted H Pv α ε *ᵥ (Pv *ᵥ x) = 0 := by
    calc
      sternheimerShifted H Pv α ε *ᵥ (Pv *ᵥ x)
        = (sternheimerShifted H Pv α ε * Pv) *ᵥ x := by rw [mulVec_mulVec]
      _ = (Pv * sternheimerShifted H Pv α ε) *ᵥ x := by rw [← hcommA]
      _ = Pv *ᵥ (sternheimerShifted H Pv α ε *ᵥ x) := by rw [← mulVec_mulVec]
      _ = Pv *ᵥ (-(Pc *ᵥ rhs)) := by rw [hsol]
      _ = -(Pv *ᵥ (Pc *ᵥ rhs)) := by rw [Matrix.mulVec_neg]
      _ = -((Pv * Pc) *ᵥ rhs) := by rw [mulVec_mulVec]
      _ = 0 := by rw [hPvPc, zero_mulVec, neg_zero]
  have hPvx : Pv *ᵥ x = 0 := by
    by_contra hne
    have hpos := sternheimerShifted_spd H Pv E_min E_v E_c α ε
      hPvH hPvId hcomm hcond hocc hgap hα hε (Pv *ᵥ x) hne
    rw [hAPvx, innerC_zero_right, Complex.zero_re] at hpos
    exact lt_irrefl 0 hpos
  have hPcx : Pc *ᵥ x = x := by
    dsimp [Pc]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, hPvx, sub_zero]
  have heq := (sternheimerShifted_eq_proj_on_range H Pv α ε hPvId hcomm).2 x hPcx
  refine ⟨hPvx, hPcx, ?_⟩
  rw [← heq, hsol]

/-! ## Section D3: Variational stationarity (Wigner 2n+1 Hylleraas functional) -/

/-- Second-order DFPT Hylleraas quadratic functional
`J(x) = Re⟨x, A x⟩ + 2 Re⟨x, b⟩`. -/
def hylleraasFunctional (A : Matrix n n ℂ) (b x : n → ℂ) : ℝ :=
  (innerC x (A *ᵥ x)).re + 2 * (innerC x b).re

/-- D3 (a): Exact second-order perturbation identity around the Sternheimer solution
`A x* = -b` for Hermitian `A`: the first-order variation vanishes identically and
`J(x) - J(x*) = Re⟨x - x*, A (x - x*)⟩`. -/
theorem hylleraasFunctional_diff_exact (A : Matrix n n ℂ) (hA : Aᴴ = A)
    (b x_star x : n → ℂ) (hsol : A *ᵥ x_star = -b) :
    hylleraasFunctional A b x - hylleraasFunctional A b x_star =
      (innerC (x - x_star) (A *ᵥ (x - x_star))).re := by
  set δ : n → ℂ := x - x_star
  have hx : x = x_star + δ := by
    dsimp [δ]
    abel
  have hcross : (innerC x_star (A *ᵥ δ)).re = (innerC δ (A *ᵥ x_star)).re := by
    rw [innerC_herm_swap A hA x_star δ, Complex.star_def, Complex.conj_re]
  have hlin : (innerC δ (A *ᵥ x_star)).re + (innerC δ b).re = 0 := by
    rw [hsol]
    have hneg : innerC δ (-b) = -innerC δ b := by
      have : -b = (-1 : ℂ) • b := by ext i; simp
      rw [this, innerC_smul_right]
      ring
    rw [hneg, Complex.neg_re]
    ring
  unfold hylleraasFunctional
  conv_lhs => rw [hx]
  rw [Matrix.mulVec_add, innerC_add_left, innerC_add_right, innerC_add_right,
    innerC_add_left, Complex.add_re, Complex.add_re, Complex.add_re, Complex.add_re, hcross]
  linarith

/-- D3 (b): On-shell variational value at `A x* = -b`:
`J(x*) = Re⟨x*, b⟩ = -Re⟨x*, A x*⟩`. -/
theorem hylleraasFunctional_on_shell (A : Matrix n n ℂ) (b x_star : n → ℂ)
    (hsol : A *ᵥ x_star = -b) :
    hylleraasFunctional A b x_star = (innerC x_star b).re ∧
    hylleraasFunctional A b x_star = -(innerC x_star (A *ᵥ x_star)).re := by
  have hneg : innerC x_star (-b) = -innerC x_star b := by
    have : -b = (-1 : ℂ) • b := by ext i; simp
    rw [this, innerC_smul_right]
    ring
  unfold hylleraasFunctional
  rw [hsol, hneg, Complex.neg_re]
  constructor <;> ring

/-- D3 (c): Unique global minimality of the Hylleraas functional for Hermitian SPD `A`. -/
theorem hylleraasFunctional_unique_global_min (A : Matrix n n ℂ) (hA : Aᴴ = A)
    (hSPD : ∀ v : n → ℂ, v ≠ 0 → 0 < (innerC v (A *ᵥ v)).re)
    (b x_star : n → ℂ) (hsol : A *ᵥ x_star = -b) :
    (∀ x : n → ℂ, hylleraasFunctional A b x_star ≤ hylleraasFunctional A b x) ∧
    (∀ x : n → ℂ, x ≠ x_star → hylleraasFunctional A b x_star < hylleraasFunctional A b x) := by
  have hstrict : ∀ x : n → ℂ, x ≠ x_star →
      hylleraasFunctional A b x_star < hylleraasFunctional A b x := by
    intro x hne
    have hdiff := hylleraasFunctional_diff_exact A hA b x_star x hsol
    have hpos := hSPD (x - x_star) (sub_ne_zero.mpr hne)
    linarith
  refine ⟨?_, hstrict⟩
  intro x
  by_cases h : x = x_star
  · rw [h]
  · exact le_of_lt (hstrict x h)

/-- D3 (d): Quadratic `2n+1` error scaling bounds. If `c ‖v‖² ≤ Re⟨v, A v⟩ ≤ M ‖v‖²`,
then the variational second-order energy error `J(x) - J(x*)` is trapped between
`c ‖x - x*‖²` and `M ‖x - x*‖²` (strictly second-order in the orbital response error). -/
theorem hylleraasFunctional_quadratic_error_bounds (A : Matrix n n ℂ) (hA : Aᴴ = A)
    (c M : ℝ)
    (hlb : ∀ v : n → ℂ, c * normSqC v ≤ (innerC v (A *ᵥ v)).re)
    (hub : ∀ v : n → ℂ, (innerC v (A *ᵥ v)).re ≤ M * normSqC v)
    (b x_star x : n → ℂ) (hsol : A *ᵥ x_star = -b) :
    c * normSqC (x - x_star) ≤ hylleraasFunctional A b x - hylleraasFunctional A b x_star ∧
    hylleraasFunctional A b x - hylleraasFunctional A b x_star ≤ M * normSqC (x - x_star) := by
  rw [hylleraasFunctional_diff_exact A hA b x_star x hsol]
  exact ⟨hlb (x - x_star), hub (x - x_star)⟩

/-! ## Section D4: Dynamical matrix Hermiticity, `q / -q` invariance, and ASR zero modes -/

/-- Entrywise complex conjugation of a matrix (`D(-q) = conj(D(q))`). -/
def conjMatrix {α β : Type*} (D : Matrix α β ℂ) : Matrix α β ℂ :=
  D.map star

/-- Entrywise complex conjugation of a vector (`v ↦ conj(v)`). -/
def conjVec {α : Type*} (v : α → ℂ) : α → ℂ :=
  fun i => star (v i)

/-- D4 (a): Every Hermitian matrix `D` has purely real quadratic forms
(`Im⟨v, D v⟩ = 0`). -/
theorem hermitian_quad_im_zero (D : Matrix n n ℂ) (hD : Dᴴ = D) (v : n → ℂ) :
    (innerC v (D *ᵥ v)).im = 0 := by
  have h := innerC_herm_swap D hD v v
  have him := congrArg Complex.im h
  rw [Complex.star_def, Complex.conj_im] at him
  linarith

/-- D4 (b): Every eigenvalue `μ` of a Hermitian dynamical matrix `D` is purely real
(`μ.im = 0`, hence `μ = (μ.re : ℂ)`). -/
theorem hermitian_eigenvalue_real (D : Matrix n n ℂ) (hD : Dᴴ = D)
    (v : n → ℂ) (hv : v ≠ 0) (μ : ℂ) (heig : D *ᵥ v = μ • v) :
    μ.im = 0 ∧ μ = (μ.re : ℂ) := by
  have him0 := hermitian_quad_im_zero D hD v
  rw [heig, innerC_smul_right, innerC_self_eq_ofReal, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im, mul_zero, zero_add] at him0
  have hnorm_ne : normSqC v ≠ 0 := ne_of_gt (normSqC_pos hv)
  have hμim : μ.im = 0 := (mul_eq_zero.mp him0).resolve_right hnorm_ne
  exact ⟨hμim, Complex.ext rfl (by simp [hμim])⟩

omit [Fintype n] in
/-- D4 (c): Entrywise conjugation preserves Hermiticity: if `D(q)` is Hermitian,
then `D(-q) = conj(D(q))` is Hermitian. -/
theorem conjMatrix_hermitian (D : Matrix n n ℂ) (hD : Dᴴ = D) :
    (conjMatrix D)ᴴ = conjMatrix D := by
  ext i j
  have hij := congrFun (congrFun hD i) j
  simp only [conjMatrix, conjTranspose_apply, Matrix.map_apply, star_star] at hij ⊢
  have hstar := congrArg star hij
  simpa using hstar

private theorem conjMatrix_mulVec (D : Matrix n n ℂ) (v : n → ℂ) :
    conjMatrix D *ᵥ conjVec v = conjVec (D *ᵥ v) := by
  ext i
  simp only [conjMatrix, conjVec, mulVec, dotProduct, Matrix.map_apply, star_sum, star_mul]
  apply Finset.sum_congr rfl
  intro j _
  ring

private theorem innerC_conjVec {α : Type*} [Fintype α] (u v : α → ℂ) :
    innerC (conjVec u) (conjVec v) = star (innerC u v) := by
  unfold innerC conjVec
  rw [star_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [star_mul, star_star, mul_comm]

/-- D4 (d): Quadratic form and norm invariance under `q ↦ -q` (`D(-q) = conj(D(q))`)
for Hermitian `D(q)`: `⟨conj v, D(-q) conj v⟩ = ⟨v, D(q) v⟩` and `‖conj v‖² = ‖v‖²`. -/
theorem q_minus_q_quad_form_eq (D_q D_mq : Matrix n n ℂ)
    (hD : D_qᴴ = D_q) (hconj : D_mq = conjMatrix D_q) (v : n → ℂ) :
    innerC (conjVec v) (D_mq *ᵥ conjVec v) = innerC v (D_q *ᵥ v) ∧
    normSqC (conjVec v) = normSqC v := by
  subst hconj
  constructor
  · rw [conjMatrix_mulVec, innerC_conjVec]
    have him := hermitian_quad_im_zero D_q hD v
    apply Complex.ext
    · rw [Complex.star_def, Complex.conj_re]
    · rw [Complex.star_def, Complex.conj_im, him, neg_zero]
  · unfold normSqC conjVec
    apply Finset.sum_congr rfl
    intro i _
    rw [Complex.star_def, Complex.normSq_conj]

/-- D4 (e): Eigenpair bijection under `D(-q) = conj(D(q))` for real eigenvalues `ω² ∈ ℝ`. -/
theorem q_minus_q_eigenpair_iff (D_q D_mq : Matrix n n ℂ)
    (hconj : D_mq = conjMatrix D_q) (ω2 : ℝ) (v : n → ℂ) :
    D_q *ᵥ v = (ω2 : ℂ) • v ↔ D_mq *ᵥ conjVec v = (ω2 : ℂ) • conjVec v := by
  subst hconj
  rw [conjMatrix_mulVec]
  have hsmul : conjVec ((ω2 : ℂ) • v) = (ω2 : ℂ) • conjVec v := by
    ext i
    simp [conjVec, Complex.conj_ofReal]
  constructor
  · intro h
    rw [h, hsmul]
  · intro h
    ext i
    have hi := congrFun h i
    simp only [conjVec, Pi.smul_apply, smul_eq_mul] at hi
    have hstar := congrArg star hi
    simpa [star_mul, Complex.conj_ofReal, mul_comm] using hstar

/-- D4 (f): Identical real spectrum of `D(q)` and `D(-q) = conj(D(q))` (both eigenvalue set
and full orthonormal eigenbasis with multiplicities). -/
theorem q_minus_q_same_real_spectrum [DecidableEq n] (D_q D_mq : Matrix n n ℂ)
    (hD : D_qᴴ = D_q) (hconj : D_mq = conjMatrix D_q) :
    (∀ μ : ℂ, (∃ v : n → ℂ, v ≠ 0 ∧ D_q *ᵥ v = μ • v) ↔
              (∃ w : n → ℂ, w ≠ 0 ∧ D_mq *ᵥ w = μ • w)) ∧
    (∀ (V : Matrix n n ℂ) (ω2 : n → ℝ),
      Vᴴ * V = 1 →
      D_q * V = V * Matrix.diagonal (fun i => (ω2 i : ℂ)) →
      (conjMatrix V)ᴴ * conjMatrix V = 1 ∧
      D_mq * conjMatrix V = conjMatrix V * Matrix.diagonal (fun i => (ω2 i : ℂ))) := by
  have hDmq : D_mqᴴ = D_mq := by
    rw [hconj]
    exact conjMatrix_hermitian D_q hD
  have hconj_ne : ∀ v : n → ℂ, v ≠ 0 → conjVec v ≠ 0 := by
    intro v hv h0
    apply hv
    ext i
    have hi := congrFun h0 i
    simpa [conjVec] using congrArg star hi
  constructor
  · intro μ
    constructor
    · rintro ⟨v, hv, heig⟩
      rcases hermitian_eigenvalue_real D_q hD v hv μ heig with ⟨_, hμreal⟩
      rw [hμreal] at heig ⊢
      exact ⟨conjVec v, hconj_ne v hv, (q_minus_q_eigenpair_iff D_q D_mq hconj μ.re v).mp heig⟩
    · rintro ⟨w, hw, heig⟩
      rcases hermitian_eigenvalue_real D_mq hDmq w hw μ heig with ⟨_, hμreal⟩
      rw [hμreal] at heig ⊢
      have hback : D_q = conjMatrix D_mq := by
        rw [hconj]
        ext i j
        simp [conjMatrix]
      exact ⟨conjVec w, hconj_ne w hw, (q_minus_q_eigenpair_iff D_mq D_q hback μ.re w).mp heig⟩
  · intro V ω2 hV hdiag
    subst hconj
    constructor
    · ext i j
      have hij := congrFun (congrFun hV i) j
      have hstar := congrArg star hij
      simp only [Matrix.mul_apply, conjMatrix, conjTranspose_apply, Matrix.map_apply,
        Matrix.one_apply, star_sum, star_mul, star_star] at hstar ⊢
      have hlhs : ∑ k : n, V k i * star (V k j) = ∑ k : n, star (V k j) * V k i := by
        apply Finset.sum_congr rfl
        intro k _
        ring
      rw [hlhs]
      simpa [apply_ite star] using hstar
    · ext i j
      have hij := congrFun (congrFun hdiag i) j
      have hstar := congrArg star hij
      simp only [Matrix.mul_apply, conjMatrix, Matrix.map_apply, Matrix.diagonal_apply,
        star_sum, star_mul] at hstar ⊢
      have hlhs : ∑ k : n, star (D_q i k) * star (V k j) =
          ∑ k : n, star (V k j) * star (D_q i k) := by
        apply Finset.sum_congr rfl
        intro k _
        ring
      have hrhs : ∑ k : n, star (if k = j then (ω2 k : ℂ) else 0) * star (V i k) =
          ∑ k : n, star (V i k) * if k = j then (ω2 k : ℂ) else 0 := by
        apply Finset.sum_congr rfl
        intro k _
        by_cases hk : k = j
        · simp [hk, mul_comm]
        · simp [hk]
      rw [hlhs, hstar, hrhs]

/-- Uniform rigid translation vector `u_{(κ,α)} = c_α` for Cartesian displacement `c : Fin 3 → ℂ`. -/
def rigidTranslation (c : Fin 3 → ℂ) : atom × Fin 3 → ℂ :=
  fun p => c p.2

/-- Mass-weighted dynamical matrix `D_{(κ,α),(κ',β)} = C_{(κ,α),(κ',β)} / √(M_κ M_{κ'})`. -/
noncomputable def dynMatOfForceConstants
    (C : Matrix (atom × Fin 3) (atom × Fin 3) ℂ) (M : atom → ℝ) :
    Matrix (atom × Fin 3) (atom × Fin 3) ℂ :=
  fun p q => C p q / ((Real.sqrt (M p.1) * Real.sqrt (M q.1) : ℝ) : ℂ)

/-- Mass-weighted uniform rigid translation mode `e_{(κ,α)} = √(M_κ) c_α`. -/
noncomputable def massWeightedTranslation (M : atom → ℝ) (c : Fin 3 → ℂ) :
    atom × Fin 3 → ℂ :=
  fun p => (Real.sqrt (M p.1) : ℂ) * c p.2

/-- D4 (g): Force-constant acoustic sum rule (`∑_{κ'} C_{(κ,α),(κ',β)} = 0`) implies
every uniform rigid translation `u_{(κ,α)} = c_α` lies in `ker(C)`. -/
theorem forceConstants_asr_rigid_translation_ker
    (C : Matrix (atom × Fin 3) (atom × Fin 3) ℂ)
    (hasr : ∀ (κ : atom) (α β : Fin 3), ∑ κ' : atom, C (κ, α) (κ', β) = 0)
    (c : Fin 3 → ℂ) :
    C *ᵥ rigidTranslation c = 0 := by
  ext ⟨κ, α⟩
  simp only [mulVec, dotProduct, rigidTranslation, Pi.zero_apply]
  rw [Fintype.sum_prod_type_right]
  have hinner : ∀ β : Fin 3, (∑ κ' : atom, C (κ, α) (κ', β) * c β) = 0 := by
    intro β
    rw [← Finset.sum_mul, hasr κ α β, zero_mul]
  simp [hinner]

omit [Fintype atom] in
/-- D4 (h): Mass-weighting preserves Hermiticity: if `C` is Hermitian, then
`D_{(κ,α),(κ',β)} = C_{(κ,α),(κ',β)} / √(M_κ M_{κ'})` is Hermitian. -/
theorem dynMatOfForceConstants_hermitian
    (C : Matrix (atom × Fin 3) (atom × Fin 3) ℂ) (M : atom → ℝ)
    (hC : Cᴴ = C) :
    (dynMatOfForceConstants C M)ᴴ = dynMatOfForceConstants C M := by
  ext p q
  have hpq := congrFun (congrFun hC p) q
  simp only [dynMatOfForceConstants, conjTranspose_apply, star_div₀] at hpq ⊢
  rw [hpq, Complex.star_def, Complex.conj_ofReal, mul_comm (Real.sqrt (M q.1))]

/-- D4 (i): Acoustic sum rule implies the mass-weighted uniform rigid translations
`√(M_κ) c_α` lie in `ker(D(0))` for all positive atomic masses `M_κ > 0`. -/
theorem dynMat_asr_translational_zero_modes
    (C : Matrix (atom × Fin 3) (atom × Fin 3) ℂ) (M : atom → ℝ)
    (hM : ∀ κ : atom, 0 < M κ)
    (hasr : ∀ (κ : atom) (α β : Fin 3), ∑ κ' : atom, C (κ, α) (κ', β) = 0)
    (c : Fin 3 → ℂ) :
    dynMatOfForceConstants C M *ᵥ massWeightedTranslation M c = 0 := by
  ext ⟨κ, α⟩
  simp only [mulVec, dotProduct, dynMatOfForceConstants, massWeightedTranslation, Pi.zero_apply]
  rw [Fintype.sum_prod_type_right]
  apply Finset.sum_eq_zero
  intro β _
  have hterm : ∀ κ' : atom,
      C (κ, α) (κ', β) / ((Real.sqrt (M κ) * Real.sqrt (M κ') : ℝ) : ℂ) *
        ((Real.sqrt (M κ') : ℂ) * c β) =
      C (κ, α) (κ', β) * (c β / (Real.sqrt (M κ) : ℂ)) := by
    intro κ'
    have hsq' : (Real.sqrt (M κ') : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.mpr (hM κ')))
    push_cast
    field_simp [hsq']
  have hsum : (∑ κ' : atom,
      C (κ, α) (κ', β) / ((Real.sqrt (M κ) * Real.sqrt (M κ') : ℝ) : ℂ) *
        ((Real.sqrt (M κ') : ℂ) * c β)) =
      ∑ κ' : atom, C (κ, α) (κ', β) * (c β / (Real.sqrt (M κ) : ℂ)) := by
    apply Finset.sum_congr rfl
    intro κ' _
    exact hterm κ'
  rw [hsum, ← Finset.sum_mul, hasr κ α β, zero_mul]

/-- D4 (j): The three Cartesian mass-weighted rigid translation modes are pairwise
orthogonal with squared norm equal to total cell mass `∑_κ M_κ`, and `c ↦ √(M_κ) c_α`
is injective whenever the cell has at least one atom (`Nonempty atom`, `M_κ > 0`),
guaranteeing a 3-dimensional acoustic zero-mode subspace at `q = 0`. -/
theorem massWeightedTranslation_orthogonal_basis (M : atom → ℝ)
    (hM : ∀ κ : atom, 0 < M κ) :
    (∀ a b : Fin 3,
      innerC (massWeightedTranslation M (Pi.single a (1 : ℂ)))
             (massWeightedTranslation M (Pi.single b (1 : ℂ))) =
        if a = b then ((∑ κ : atom, M κ : ℝ) : ℂ) else 0) ∧
    (Nonempty atom → Function.Injective (massWeightedTranslation M)) := by
  constructor
  · intro a b
    unfold innerC massWeightedTranslation
    rw [Fintype.sum_prod_type_right]
    by_cases hab : a = b
    · subst hab
      simp only [↓reduceIte]
      rw [Finset.sum_eq_single a]
      · rw [Complex.ofReal_sum]
        apply Finset.sum_congr rfl
        intro κ _
        simp only [Pi.single_eq_same, mul_one, Complex.star_def, Complex.conj_ofReal]
        rw [← Complex.ofReal_mul, Real.mul_self_sqrt (le_of_lt (hM κ))]
      · intro β _ hβ
        apply Finset.sum_eq_zero
        intro κ _
        simp [Pi.single_eq_of_ne hβ]
      · intro ha
        exact absurd (Finset.mem_univ a) ha
    · simp only [hab, ↓reduceIte]
      apply Finset.sum_eq_zero
      intro β _
      apply Finset.sum_eq_zero
      intro κ _
      by_cases hβa : β = a
      · subst hβa
        simp [Pi.single_eq_of_ne hab]
      · simp [Pi.single_eq_of_ne hβa]
  · intro ⟨κ₀⟩ c₁ c₂ heq
    ext α
    have hval := congrFun heq (κ₀, α)
    simp only [massWeightedTranslation] at hval
    have hsq : (Real.sqrt (M κ₀) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.mpr (hM κ₀)))
    exact mul_left_cancel₀ hsq hval

/-! ## Axiom audit -/

#print axioms occProjector_hermitian
#print axioms occProjector_idempotent
#print axioms condProjector_hermitian
#print axioms condProjector_idempotent
#print axioms occProjector_mul_condProjector
#print axioms condProjector_mul_occProjector
#print axioms projectors_unitary_gauge_invariant
#print axioms parallel_transport_gauge_iff
#print axioms condProjector_range_parallel_transport
#print axioms projector_pythagorean
#print axioms occProjector_comm_and_spectrum_of_eigenstates
#print axioms sternheimerProj_hermitian
#print axioms sternheimerProj_coercive_on_range
#print axioms sternheimerProj_spd_on_range
#print axioms sternheimerProj_unique_solution_on_range
#print axioms sternheimerShifted_hermitian
#print axioms sternheimerShifted_eq_proj_on_range
#print axioms sternheimerShifted_quad_split
#print axioms sternheimerShifted_coercive
#print axioms sternheimerShifted_coercive_gap
#print axioms sternheimerShifted_spd
#print axioms sternheimerShifted_solution_gauge_and_equivalence
#print axioms hylleraasFunctional_diff_exact
#print axioms hylleraasFunctional_on_shell
#print axioms hylleraasFunctional_unique_global_min
#print axioms hylleraasFunctional_quadratic_error_bounds
#print axioms hermitian_quad_im_zero
#print axioms hermitian_eigenvalue_real
#print axioms conjMatrix_hermitian
#print axioms q_minus_q_quad_form_eq
#print axioms q_minus_q_eigenpair_iff
#print axioms q_minus_q_same_real_spectrum
#print axioms forceConstants_asr_rigid_translation_ker
#print axioms dynMatOfForceConstants_hermitian
#print axioms dynMat_asr_translational_zero_modes
#print axioms massWeightedTranslation_orthogonal_basis

end BaandiMath.PhononDfpt
