import Mathlib

/-!
# BAANDI Track A (Joint Variational PW + AO Mixed-Basis Solver, ADR 0065) — Formal Verification

Machine-checked Lean 4 + Mathlib proofs of the 16 Level-1 mathematical, variational,
orthonormalization, Pulay force, Daleckii–Krein, Gamma-ORC, and translational-invariance
guarantees in `docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md` and
`docs/research/extensible-dft/pw-ao-mixed-basis-theory-and-architecture.md`:

1. **Complement Projector & Block-Diagonal Raw Overlap**:
   - `complement_projector_idempotent_and_orthogonal`: $P_{\mathrm{PW}}^2 = P_{\mathrm{PW}}$,
     $(I - P_{\mathrm{PW}})^2 = I - P_{\mathrm{PW}}$, $P_{\mathrm{PW}}(I - P_{\mathrm{PW}}) = 0$,
     Hermitian, and $I - P_{\mathrm{PW}} = \iota_{\mathrm{comp}}\iota_{\mathrm{comp}}^\dagger$.
   - `mixed_span_orthogonal_decomposition`: $B^\dagger B = \operatorname{blkdiag}(I, \tilde{S})$,
     zero PW–AO cross-overlap, and exact additive quadratic-form decoupling.
2. **Gram Matrix, Canonical Orthonormalization & Mixed-Basis Embedding**:
   - `gram_hermitian_posSemidef`: $\tilde{S} = \tilde{\Phi}^\dagger \tilde{\Phi}$ is Hermitian PSD
     and $\langle x, \tilde{S} x\rangle = 0 \iff \tilde{\Phi} x = 0$.
   - `canonical_orthonormalization_isometry`: $\chi = \tilde{\Phi} V_+ \Lambda_+^{-1/2} W$
     satisfies $\chi^\dagger \chi = I$ for any unitary kinetic-canonical gauge rotation $W$.
   - `mixed_embedding_isometry_and_hermiticity`: $Q^\dagger Q = I$, exact norm conservation
     $\|Qu\|^2 = \|u\|^2$, and $H_{\mathrm{mixed}}^\dagger = H_{\mathrm{mixed}}$.
   - `orthonormal_vs_raw_generalized_eigenproblem_equiv`: full-rank equivalence
     $H_{\mathrm{mixed}} u = \varepsilon u \iff H_{\mathrm{raw}} c_{\mathrm{raw}} = \varepsilon S_{\mathrm{raw}} c_{\mathrm{raw}}$.
3. **Variational Nesting & Asymptotic Limits**:
   - `rayleigh_quotient_nested_monotonicity`:
     $\inf_{\mathcal{H}_{\mathrm{aug}}} R \le \inf_{\mathcal{V}_{\mathrm{mixed}}} R \le \inf_{\mathcal{H}_{\mathrm{PW}}} R$.
   - `band_sum_variational_monotonicity`: nested infimum bound $E_{\mathrm{aug}}^* \le E_{\mathrm{mixed}}^* \le E_{\mathrm{PW}}^*$
     on any functional (frozen-$H$ band sum or full SCF Kohn–Sham functional) over orthonormal $N_b$-frames.
   - `ao_enrichment_monotonicity`:
     $\mathcal{V}_1 \subseteq \mathcal{V}_2 \subseteq \mathcal{H}_{\mathrm{aug}} \implies E_{\mathrm{aug}}^* \le E_2^* \le E_1^* \le E_{\mathrm{PW}}^*$.
   - `zero_ao_exact_reduction`: $N_{\mathrm{AO}} = 0$ reduces identically to pure-PW Hamiltonian,
     energy, and zero Pulay force.
   - `complete_complement_exact_aug_limit`: unitary $Q$ ($\chi \chi^\dagger = I$) yields zero
     augmentation residual $r = (H_{\mathrm{aug}} - \varepsilon I)\psi = 0$, exact augmentation
     energy, and zero Pulay force.
4. **Exact Hellmann–Feynman + Pulay Forces, Daleckii–Krein, Gamma ORC & Newton's 3rd Law**:
   - `generalized_hf_pulay_hasDerivAt`: `HasDerivAt` proof of
     $\frac{d\varepsilon}{d\lambda} = \langle c, H_{\mathrm{raw}}' c\rangle - \varepsilon \langle c, S_{\mathrm{raw}}' c\rangle$
     and exact Pulay residual decomposition $\langle \psi, H_{\mathrm{aug}}' \psi\rangle + 2\operatorname{Re}\langle B' c, r\rangle$.
   - `full_rank_pulay_orth_derivative_cancellation`: when $X$ is invertible and $Q^\dagger r = 0$,
     $\langle \iota_{\mathrm{comp}}(\tilde{\Phi} X') d, r\rangle = 0$ identically (zero $\partial\tilde{S}^{-1/2}$ term).
   - `truncated_pulay_daleckii_krein_correction`: exact Kato / Daleckii–Krein off-diagonal identity
     $(\lambda_a - \lambda_b)(v_b^\dagger v_a') = v_b^\dagger \tilde{S}' v_a$ and nullspace vanishing corollary.
   - `gamma_orc_pulay_exact_equivalence`: exact algebraic equivalence between the full-shell
     complex Pulay sum and the half-shell real Gamma ORC Pulay formula.
   - `mixed_basis_translational_invariance_and_newton_third_law`: rigid translation unitary
     invariance ($H_{\mathrm{mixed}}(\mathbf{R}+\mathbf{a}) = W H_{\mathrm{mixed}}(\mathbf{R}) W^\dagger$,
     Gram invariance) and exact Newton's 3rd law $\sum_I (F_I^{\mathrm{HF}} + F_I^{\mathrm{Pulay}}) = 0$.
   - `volume_scaling_pulay_stress_cancellation`: under frozen-Miller strain
     $\partial\tilde{\Phi}/\partial\varepsilon_{\alpha\beta} = -\frac{1}{2}\delta_{\alpha\beta}\tilde{\Phi}
     - \operatorname{diag}(q_\alpha) D^\beta$, the uniform $-\frac{1}{2}\delta_{\alpha\beta}\tilde{\Phi}$
     volume-prefactor derivative cancels identically in both the raw Pulay stress
     ($\chi^\dagger r = 0$) and the Daleckii–Krein off-diagonal Gram derivative ($v_a \perp v_b$).

All theorems are proved with zero `sorry` and zero custom `axiom` declarations.
-/

namespace BaandiMath.MixedBasis

open Matrix

/-!
## Shared Finite-Dimensional Sesquilinear, Block-Matrix & Calculus Primitives
-/

/-- Physics-convention complex inner product `⟨u, v⟩ = ∑ i, star (u i) * v i`
(conjugate-linear in the first slot, linear in the second). -/
def cInner {α : Type*} [Fintype α] (u v : α → ℂ) : ℂ :=
  ∑ i, star (u i) * v i

private theorem complex_sum_im {α : Type*} (s : Finset α) (f : α → ℂ) :
    (∑ i ∈ s, f i).im = ∑ i ∈ s, (f i).im := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih => simp [Finset.sum_insert ha, ih]

private theorem cInner_zero_left {α : Type*} [Fintype α] (v : α → ℂ) :
    cInner (0 : α → ℂ) v = 0 := by
  unfold cInner
  simp

private theorem cInner_zero_right {α : Type*} [Fintype α] (u : α → ℂ) :
    cInner u (0 : α → ℂ) = 0 := by
  unfold cInner
  simp

private theorem cInner_add_left {α : Type*} [Fintype α] (u₁ u₂ v : α → ℂ) :
    cInner (u₁ + u₂) v = cInner u₁ v + cInner u₂ v := by
  unfold cInner
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply, star_add]
  ring

private theorem cInner_add_right {α : Type*} [Fintype α] (u v₁ v₂ : α → ℂ) :
    cInner u (v₁ + v₂) = cInner u v₁ + cInner u v₂ := by
  unfold cInner
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply]
  ring

private theorem cInner_sub_left {α : Type*} [Fintype α] (u₁ u₂ v : α → ℂ) :
    cInner (u₁ - u₂) v = cInner u₁ v - cInner u₂ v := by
  unfold cInner
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply, star_sub]
  ring

private theorem cInner_sub_right {α : Type*} [Fintype α] (u v₁ v₂ : α → ℂ) :
    cInner u (v₁ - v₂) = cInner u v₁ - cInner u v₂ := by
  unfold cInner
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply]
  ring

private theorem cInner_smul_left {α : Type*} [Fintype α] (a : ℂ) (u v : α → ℂ) :
    cInner (a • u) v = star a * cInner u v := by
  unfold cInner
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul, star_mul]
  ring

private theorem cInner_smul_right {α : Type*} [Fintype α] (a : ℂ) (u v : α → ℂ) :
    cInner u (a • v) = a * cInner u v := by
  unfold cInner
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

private theorem cInner_conj_symm {α : Type*} [Fintype α] (u v : α → ℂ) :
    star (cInner u v) = cInner v u := by
  unfold cInner
  rw [star_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [star_mul, star_star]

private theorem cInner_add_swap {α : Type*} [Fintype α] (u v : α → ℂ) :
    cInner u v + cInner v u = ((2 * (cInner u v).re : ℝ) : ℂ) := by
  rw [← cInner_conj_symm u v]
  apply Complex.ext
  · simp
    ring
  · simp

private theorem cInner_self_eq_ofReal_sum_normSq {α : Type*} [Fintype α] (u : α → ℂ) :
    cInner u u = ((∑ i, Complex.normSq (u i) : ℝ) : ℂ) := by
  unfold cInner
  rw [Complex.ofReal_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_comm, Complex.star_def, Complex.mul_conj]

private theorem cInner_self_re {α : Type*} [Fintype α] (u : α → ℂ) :
    (cInner u u).re = ∑ i, Complex.normSq (u i) := by
  rw [cInner_self_eq_ofReal_sum_normSq, Complex.ofReal_re]

private theorem cInner_self_im {α : Type*} [Fintype α] (u : α → ℂ) :
    (cInner u u).im = 0 := by
  rw [cInner_self_eq_ofReal_sum_normSq, Complex.ofReal_im]

private theorem cInner_self_re_nonneg {α : Type*} [Fintype α] (u : α → ℂ) :
    0 ≤ (cInner u u).re := by
  rw [cInner_self_re]
  exact Finset.sum_nonneg (fun i _ => Complex.normSq_nonneg (u i))

private theorem cInner_self_re_eq_zero_iff {α : Type*} [Fintype α] (u : α → ℂ) :
    (cInner u u).re = 0 ↔ u = 0 := by
  rw [cInner_self_re]
  constructor
  · intro h
    funext i
    have h0 : Complex.normSq (u i) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => Complex.normSq_nonneg (u j))).mp h
        i (Finset.mem_univ i)
    exact Complex.normSq_eq_zero.mp h0
  · intro h
    subst h
    simp

private theorem cInner_self_eq_zero_iff {α : Type*} [Fintype α] (u : α → ℂ) :
    cInner u u = 0 ↔ u = 0 := by
  constructor
  · intro h
    apply (cInner_self_re_eq_zero_iff u).mp
    rw [h]
    simp
  · intro h
    subst h
    exact cInner_zero_left 0

private theorem cInner_mulVec_right {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℂ) (u : α → ℂ) (v : β → ℂ) :
    cInner u (A *ᵥ v) = cInner (Aᴴ *ᵥ u) v := by
  unfold cInner
  simp only [Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply, star_sum, star_mul,
    star_star, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  ring

private theorem cInner_mulVec_left {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℂ) (u : β → ℂ) (v : α → ℂ) :
    cInner (A *ᵥ u) v = cInner u (Aᴴ *ᵥ v) := by
  rw [cInner_mulVec_right, Matrix.conjTranspose_conjTranspose]

private theorem cInner_sum_elim {α β : Type*} [Fintype α] [Fintype β]
    (u₁ u₂ : α → ℂ) (v₁ v₂ : β → ℂ) :
    cInner (Sum.elim u₁ v₁) (Sum.elim u₂ v₂) = cInner u₁ u₂ + cInner v₁ v₂ := by
  unfold cInner
  rw [Fintype.sum_sum_type]
  simp

private theorem sum_elim_eta {α β γ : Type*} (u : α ⊕ β → γ) :
    Sum.elim (fun i => u (Sum.inl i)) (fun j => u (Sum.inr j)) = u := by
  funext x
  rcases x with i | j <;> rfl

/-- Inclusion `ι_PW : ℂ^{N_PW} → ℂ^{N_PW ⊕ N_comp}` embedding primary plane waves into
the augmented sphere `G_aug = G_PW ⊔ G_comp`. -/
def iotaPW (n_pw n_comp : ℕ) : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw) ℂ :=
  Matrix.of fun i j =>
    match i with
    | Sum.inl i_pw => if i_pw = j then 1 else 0
    | Sum.inr _ => 0

/-- Inclusion `ι_comp : ℂ^{N_comp} → ℂ^{N_PW ⊕ N_comp}` embedding the high-G complement shell
into the augmented sphere `G_aug = G_PW ⊔ G_comp`. -/
def iotaComp (n_pw n_comp : ℕ) : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_comp) ℂ :=
  Matrix.of fun i j =>
    match i with
    | Sum.inl _ => 0
    | Sum.inr i_c => if i_c = j then 1 else 0

/-- Orthogonal projector `P_PW = ι_PW ι_PWᴴ` onto the primary plane-wave subspace `H_PW`. -/
def projPW (n_pw n_comp : ℕ) :
    Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ :=
  iotaPW n_pw n_comp * (iotaPW n_pw n_comp)ᴴ

/-- Orthogonal complement projector `P_comp = I - P_PW` onto the high-G shell `G_comp`. -/
def projComp (n_pw n_comp : ℕ) :
    Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ :=
  1 - projPW n_pw n_comp

/-- Block mixed-basis embedding matrix `[ι_PW, ι_comp * chi] = blkdiag(I_{N_PW}, chi)`
mapping `ℂ^{N_PW} ⊕ ℂ^{N_AO}` into `ℂ^{N_PW} ⊕ ℂ^{N_comp}`. -/
def mixedEmbed {n_pw n_comp n_ao : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_ao) ℂ) :
    Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_ao) ℂ :=
  Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 chi

private theorem fromBlocks_diag_mul {α β γ δ ε ζ : Type*}
    [Fintype β] [Fintype ε]
    (A₁ : Matrix α β ℂ) (B₁ : Matrix δ ε ℂ)
    (A₂ : Matrix β γ ℂ) (B₂ : Matrix ε ζ ℂ) :
    Matrix.fromBlocks A₁ 0 0 B₁ * Matrix.fromBlocks A₂ 0 0 B₂ =
      Matrix.fromBlocks (A₁ * A₂) 0 0 (B₁ * B₂) := by
  ext i j
  rcases i with i | i <;> rcases j with j | j <;>
    simp [Matrix.mul_apply, Fintype.sum_sum_type]

private theorem fromBlocks_diag_conjTranspose {α β γ δ : Type*}
    (A : Matrix α β ℂ) (B : Matrix γ δ ℂ) :
    (Matrix.fromBlocks A 0 0 B)ᴴ = Matrix.fromBlocks Aᴴ 0 0 Bᴴ := by
  ext i j
  rcases i with i | i <;> rcases j with j | j <;>
    simp [Matrix.conjTranspose_apply]

private theorem fromBlocks_one_one {α β : Type*} [DecidableEq α] [DecidableEq β] :
    Matrix.fromBlocks (1 : Matrix α α ℂ) 0 0 (1 : Matrix β β ℂ) = 1 := by
  ext i j
  rcases i with i | i <;> rcases j with j | j <;>
    simp [Matrix.one_apply]

private theorem diag_conjTranspose {α : Type*} [DecidableEq α] (d : α → ℂ) :
    (Matrix.diagonal d)ᴴ = Matrix.diagonal (fun i => star (d i)) := by
  ext i j
  by_cases h : i = j
  · subst h
    simp [Matrix.conjTranspose_apply]
  · simp [Matrix.conjTranspose_apply, h, Ne.symm h]

private theorem diag_mul_diag {α : Type*} [Fintype α] [DecidableEq α] (d₁ d₂ : α → ℂ) :
    Matrix.diagonal d₁ * Matrix.diagonal d₂ = Matrix.diagonal (fun i => d₁ i * d₂ i) := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.diagonal_apply]
  rw [Finset.sum_eq_single i]
  · by_cases h : i = j
    · subst h
      simp
    · simp [h]
  · intro k _ hki
    simp [Ne.symm hki]
  · intro hi
    exact absurd (Finset.mem_univ i) hi

private theorem diag_one {α : Type*} [DecidableEq α] :
    Matrix.diagonal (fun _ : α => (1 : ℂ)) = 1 := by
  ext i j
  simp [Matrix.diagonal_apply, Matrix.one_apply]

private theorem iotaPW_mulVec {n_pw n_comp : ℕ} (u : Fin n_pw → ℂ) :
    iotaPW n_pw n_comp *ᵥ u = Sum.elim u 0 := by
  ext i
  rcases i with i | i
  · simp only [iotaPW, Matrix.mulVec, dotProduct, Matrix.of_apply, Sum.elim_inl]
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hji
      simp [Ne.symm hji]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  · simp [iotaPW, Matrix.mulVec, dotProduct]

private theorem iotaComp_mulVec {n_pw n_comp : ℕ} (v : Fin n_comp → ℂ) :
    iotaComp n_pw n_comp *ᵥ v = Sum.elim (0 : Fin n_pw → ℂ) v := by
  ext i
  rcases i with i | i
  · simp [iotaComp, Matrix.mulVec, dotProduct]
  · simp only [iotaComp, Matrix.mulVec, dotProduct, Matrix.of_apply, Sum.elim_inr]
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hji
      simp [Ne.symm hji]
    · intro hi
      exact absurd (Finset.mem_univ i) hi

private theorem iotaComp_conjTranspose_mulVec {n_pw n_comp : ℕ}
    (v : Fin n_pw ⊕ Fin n_comp → ℂ) :
    (iotaComp n_pw n_comp)ᴴ *ᵥ v = fun g => v (Sum.inr g) := by
  ext g
  simp only [iotaComp, Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply,
    Matrix.of_apply, Fintype.sum_sum_type, star_zero, zero_mul, Finset.sum_const_zero, zero_add]
  rw [Finset.sum_eq_single g]
  · simp
  · intro k _ hkg
    simp [hkg]
  · intro hg
    exact absurd (Finset.mem_univ g) hg

private theorem mixedEmbed_mulVec_sum_elim {n_pw n_comp n_ao : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (u_pw : Fin n_pw → ℂ) (u_ao : Fin n_ao → ℂ) :
    mixedEmbed chi *ᵥ Sum.elim u_pw u_ao = Sum.elim u_pw (chi *ᵥ u_ao) := by
  ext i
  rcases i with i | i
  · simp only [mixedEmbed, Matrix.mulVec, dotProduct, Fintype.sum_sum_type,
      Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₁₂, Matrix.zero_apply,
      Sum.elim_inl, Sum.elim_inr, zero_mul, Finset.sum_const_zero, add_zero, Matrix.one_apply]
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hji
      simp [Ne.symm hji]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  · simp [mixedEmbed, Matrix.mulVec, dotProduct, Fintype.sum_sum_type]

private theorem sInf_image_mono {α : Type*} {f : α → ℝ} {S₁ S₂ : Set α}
    (hsub : S₁ ⊆ S₂) (hne : S₁.Nonempty) (hbdd : BddBelow (f '' S₂)) :
    sInf (f '' S₂) ≤ sInf (f '' S₁) := by
  apply le_csInf (hne.image f)
  rintro _ ⟨x, hx, rfl⟩
  exact csInf_le hbdd ⟨x, hsub hx, rfl⟩

private theorem hasDerivAt_star_complex {f : ℝ → ℂ} {f' : ℂ} {t₀ : ℝ}
    (hf : HasDerivAt f f' t₀) :
    HasDerivAt (fun t : ℝ => star (f t)) (star f') t₀ := by
  rw [hasDerivAt_iff_tendsto] at hf ⊢
  refine hf.congr fun t => ?_
  have h : star (f t) - star (f t₀) - (t - t₀) • star f' =
      star (f t - f t₀ - (t - t₀) • f') := by
    simp only [Complex.real_smul, star_sub, star_mul, Complex.star_def, Complex.conj_ofReal]
    ring
  rw [h, norm_star]

private theorem hasDerivAt_ofReal_comp {f : ℝ → ℝ} {f' t₀ : ℝ}
    (hf : HasDerivAt f f' t₀) :
    HasDerivAt (fun t : ℝ => (f t : ℂ)) (f' : ℂ) t₀ := by
  rw [hasDerivAt_iff_tendsto] at hf ⊢
  refine hf.congr fun t => ?_
  have h : ((f t : ℂ) - (f t₀ : ℂ) - (t - t₀) • (f' : ℂ)) =
      ((f t - f t₀ - (t - t₀) * f' : ℝ) : ℂ) := by
    simp only [Complex.real_smul]
    push_cast
    ring
  rw [h]
  simp only [Complex.norm_real, Real.norm_eq_abs, smul_eq_mul]

private theorem hasDerivAt_cInner_matVec {m : ℕ}
    {A : ℝ → Matrix (Fin m) (Fin m) ℂ} {A' : Matrix (Fin m) (Fin m) ℂ}
    {c : ℝ → Fin m → ℂ} {c' : Fin m → ℂ} {t₀ : ℝ}
    (hA : ∀ i j, HasDerivAt (fun t => A t i j) (A' i j) t₀)
    (hc : ∀ i, HasDerivAt (fun t => c t i) (c' i) t₀) :
    HasDerivAt (fun t => cInner (c t) (A t *ᵥ c t))
      (cInner c' (A t₀ *ᵥ c t₀) + cInner (c t₀) (A' *ᵥ c t₀) + cInner (c t₀) (A t₀ *ᵥ c')) t₀ := by
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin m)),
      HasDerivAt (fun t => star (c t i) * (A t *ᵥ c t) i)
        (star (c' i) * (A t₀ *ᵥ c t₀) i +
          star (c t₀ i) * ((A' *ᵥ c t₀) i + (A t₀ *ᵥ c') i)) t₀ := by
    intro i _
    have hrow_term : ∀ j ∈ (Finset.univ : Finset (Fin m)),
        HasDerivAt (fun t => A t i j * c t j) (A' i j * c t₀ j + A t₀ i j * c' j) t₀ := by
      intro j _
      exact (hA i j).mul (hc j)
    have hrow : HasDerivAt (fun t => (A t *ᵥ c t) i)
        ((A' *ᵥ c t₀) i + (A t₀ *ᵥ c') i) t₀ := by
      have hsum := HasDerivAt.fun_sum hrow_term
      have hderiv :
          (∑ j : Fin m, (A' i j * c t₀ j + A t₀ i j * c' j)) =
            (A' *ᵥ c t₀) i + (A t₀ *ᵥ c') i := by
        rw [Finset.sum_add_distrib]
        rfl
      rw [← hderiv]
      exact hsum
    exact (hasDerivAt_star_complex (hc i)).mul hrow
  have htot := HasDerivAt.fun_sum hterm
  have hderiv :
      (∑ i : Fin m,
        (star (c' i) * (A t₀ *ᵥ c t₀) i +
          star (c t₀ i) * ((A' *ᵥ c t₀) i + (A t₀ *ᵥ c') i))) =
      cInner c' (A t₀ *ᵥ c t₀) + cInner (c t₀) (A' *ᵥ c t₀) + cInner (c t₀) (A t₀ *ᵥ c') := by
    unfold cInner
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [← hderiv]
  exact htot

/-- Full-rank Pulay force on atom `I` in Cartesian direction `α` (single k-point, single band):
`+2 * Im(∑ μ ∈ I, star (d_raw μ) * ∑ G ∈ G_comp, (k + G)_α * star (Phi_tilde G μ) * r G)`. -/
def pulayForceSingle {n_comp n_ao n_atoms : ℕ}
    (atomOf : Fin n_ao → Fin n_atoms) (I : Fin n_atoms)
    (kG : Fin n_comp → ℝ)
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (d_raw : Fin n_ao → ℂ)
    (r : Fin n_comp → ℂ) : ℝ :=
  2 * (∑ μ : Fin n_ao,
    if atomOf μ = I then
      star (d_raw μ) * ∑ g : Fin n_comp, (kG g : ℂ) * star (Phi_tilde g μ) * r g
    else 0).im

/-!
## Section 1: Complement Projector & Block-Diagonal Raw Overlap
-/

/-- **Theorem 1 (Complement Projector Idempotence, Orthogonality & Hermiticity)**:
On the partitioned augmented sphere `G_aug = G_PW ⊔ G_comp`, the PW projector
`P_PW = ι_PW ι_PWᴴ` and its complement `P_comp = I - P_PW` satisfy:
1. `ι_PWᴴ ι_PW = I`, `ι_compᴴ ι_comp = I`, `ι_PWᴴ ι_comp = 0`,
2. `P_PW² = P_PW` and `(I - P_PW)² = I - P_PW`,
3. `P_PW (I - P_PW) = 0` and `(I - P_PW) P_PW = 0`,
4. `P_PWᴴ = P_PW` and `(I - P_PW)ᴴ = I - P_PW`,
5. `I - P_PW = ι_comp ι_compᴴ`. -/
theorem complement_projector_idempotent_and_orthogonal (n_pw n_comp : ℕ) :
    let P := projPW n_pw n_comp
    let Pc := projComp n_pw n_comp
    (iotaPW n_pw n_comp)ᴴ * iotaPW n_pw n_comp = 1 ∧
    (iotaComp n_pw n_comp)ᴴ * iotaComp n_pw n_comp = 1 ∧
    (iotaPW n_pw n_comp)ᴴ * iotaComp n_pw n_comp = 0 ∧
    P * P = P ∧
    Pc * Pc = Pc ∧
    P * Pc = 0 ∧
    Pc * P = 0 ∧
    Pᴴ = P ∧
    Pcᴴ = Pc ∧
    Pc = iotaComp n_pw n_comp * (iotaComp n_pw n_comp)ᴴ := by
  dsimp only
  have hPW_iso : (iotaPW n_pw n_comp)ᴴ * iotaPW n_pw n_comp = 1 := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Fintype.sum_sum_type,
      iotaPW, Matrix.of_apply, Matrix.one_apply, star_zero, zero_mul,
      Finset.sum_const_zero, add_zero]
    rw [Finset.sum_eq_single i]
    · simp
    · intro k _ hki
      simp [hki]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  have hComp_iso : (iotaComp n_pw n_comp)ᴴ * iotaComp n_pw n_comp = 1 := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Fintype.sum_sum_type,
      iotaComp, Matrix.of_apply, Matrix.one_apply, star_zero, zero_mul,
      Finset.sum_const_zero, zero_add]
    rw [Finset.sum_eq_single i]
    · simp
    · intro k _ hki
      simp [hki]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  have hCross : (iotaPW n_pw n_comp)ᴴ * iotaComp n_pw n_comp = 0 := by
    ext i j
    simp [Matrix.mul_apply, Matrix.conjTranspose_apply, Fintype.sum_sum_type,
      iotaPW, iotaComp]
  have hP_idem : projPW n_pw n_comp * projPW n_pw n_comp = projPW n_pw n_comp := by
    unfold projPW
    calc
      iotaPW n_pw n_comp * (iotaPW n_pw n_comp)ᴴ * (iotaPW n_pw n_comp * (iotaPW n_pw n_comp)ᴴ)
        = iotaPW n_pw n_comp * ((iotaPW n_pw n_comp)ᴴ * iotaPW n_pw n_comp) *
            (iotaPW n_pw n_comp)ᴴ := by simp only [Matrix.mul_assoc]
      _ = iotaPW n_pw n_comp * (iotaPW n_pw n_comp)ᴴ := by rw [hPW_iso, Matrix.mul_one]
  have hP_herm : (projPW n_pw n_comp)ᴴ = projPW n_pw n_comp := by
    unfold projPW
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  have hP_Pc : projPW n_pw n_comp * projComp n_pw n_comp = 0 := by
    unfold projComp
    rw [Matrix.mul_sub, Matrix.mul_one, hP_idem, sub_self]
  have hPc_P : projComp n_pw n_comp * projPW n_pw n_comp = 0 := by
    unfold projComp
    rw [Matrix.sub_mul, Matrix.one_mul, hP_idem, sub_self]
  have hPc_idem : projComp n_pw n_comp * projComp n_pw n_comp = projComp n_pw n_comp := by
    unfold projComp
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_one, hP_idem, sub_self, sub_zero]
  have hPc_herm : (projComp n_pw n_comp)ᴴ = projComp n_pw n_comp := by
    unfold projComp
    rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_one, hP_herm]
  have hPc_eq : projComp n_pw n_comp = iotaComp n_pw n_comp * (iotaComp n_pw n_comp)ᴴ := by
    ext i j
    rcases i with i | i <;> rcases j with j | j
    · simp only [projComp, projPW, Matrix.sub_apply, Matrix.one_apply, Matrix.mul_apply,
        Matrix.conjTranspose_apply, iotaPW, iotaComp, Matrix.of_apply]
      rw [Finset.sum_eq_single i]
      · by_cases hij : i = j
        · subst hij
          simp
        · simp [hij, Ne.symm hij]
      · intro k _ hki
        simp [Ne.symm hki]
      · intro hi
        exact absurd (Finset.mem_univ i) hi
    · simp [projComp, projPW, Matrix.sub_apply, Matrix.mul_apply,
        Matrix.conjTranspose_apply, iotaPW, iotaComp]
    · simp [projComp, projPW, Matrix.sub_apply, Matrix.mul_apply,
        Matrix.conjTranspose_apply, iotaPW, iotaComp]
    · simp only [projComp, projPW, Matrix.sub_apply, Matrix.one_apply, Matrix.mul_apply,
        Matrix.conjTranspose_apply, iotaPW, iotaComp, Matrix.of_apply, zero_mul,
        Finset.sum_const_zero, sub_zero]
      rw [Finset.sum_eq_single i]
      · by_cases hij : i = j
        · subst hij
          simp
        · simp [hij, Ne.symm hij]
      · intro k _ hki
        simp [Ne.symm hki]
      · intro hi
        exact absurd (Finset.mem_univ i) hi
  exact ⟨hPW_iso, hComp_iso, hCross, hP_idem, hPc_idem, hP_Pc, hPc_P, hP_herm, hPc_herm, hPc_eq⟩

/-- **Theorem 2 (Block-Diagonal Raw Overlap & Orthogonal PW–AO Decomposition)**:
For any PW-orthogonalized complement block `Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ`,
letting `B = [ι_PW, ι_comp Phi_tilde]` and `S_tilde = Phi_tildeᴴ Phi_tilde`:
1. `Bᴴ B = blkdiag(I_{N_PW}, S_tilde)` (exact zero PW–AO cross-overlap),
2. Any augmented AO matrix `Phi` projected by `P_comp = I - P_PW` has strictly zero overlap
   with `ι_PW` and factors through `ι_comp`,
3. The raw norm quadratic form decouples additively:
   `⟨B [u_PW; u_AO], B [u_PW; u_AO]⟩ = ⟨u_PW, u_PW⟩ + ⟨u_AO, S_tilde u_AO⟩`. -/
theorem mixed_span_orthogonal_decomposition {n_pw n_comp n_ao : ℕ}
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (Phi : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_ao) ℂ) :
    let B := mixedEmbed (n_pw := n_pw) Phi_tilde
    let S_tilde := Phi_tildeᴴ * Phi_tilde
    Bᴴ * B = Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 S_tilde ∧
    (iotaPW n_pw n_comp)ᴴ * (projComp n_pw n_comp * Phi) = 0 ∧
    projComp n_pw n_comp * Phi = iotaComp n_pw n_comp * ((iotaComp n_pw n_comp)ᴴ * Phi) ∧
    (∀ (u_pw : Fin n_pw → ℂ) (u_ao : Fin n_ao → ℂ),
      cInner (B *ᵥ Sum.elim u_pw u_ao) (B *ᵥ Sum.elim u_pw u_ao) =
        cInner u_pw u_pw + cInner u_ao (S_tilde *ᵥ u_ao)) := by
  dsimp only
  have hproj := complement_projector_idempotent_and_orthogonal n_pw n_comp
  have hB : (mixedEmbed (n_pw := n_pw) Phi_tilde)ᴴ * mixedEmbed (n_pw := n_pw) Phi_tilde =
      Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 (Phi_tildeᴴ * Phi_tilde) := by
    unfold mixedEmbed
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      Matrix.one_mul]
  have hzero : (iotaPW n_pw n_comp)ᴴ * (projComp n_pw n_comp * Phi) = 0 := by
    rw [hproj.2.2.2.2.2.2.2.2.2]
    calc
      (iotaPW n_pw n_comp)ᴴ * (iotaComp n_pw n_comp * (iotaComp n_pw n_comp)ᴴ * Phi)
        = ((iotaPW n_pw n_comp)ᴴ * iotaComp n_pw n_comp) * ((iotaComp n_pw n_comp)ᴴ * Phi) := by
            simp only [Matrix.mul_assoc]
      _ = 0 := by rw [hproj.2.2.1, Matrix.zero_mul]
  have hfac : projComp n_pw n_comp * Phi =
      iotaComp n_pw n_comp * ((iotaComp n_pw n_comp)ᴴ * Phi) := by
    rw [hproj.2.2.2.2.2.2.2.2.2, Matrix.mul_assoc]
  refine ⟨hB, hzero, hfac, ?_⟩
  intro u_pw u_ao
  rw [mixedEmbed_mulVec_sum_elim, cInner_sum_elim, cInner_mulVec_left, Matrix.mulVec_mulVec]

/-!
## Section 2: Gram Matrix, Canonical Orthonormalization & Mixed-Basis Embedding
-/

/-- **Theorem 3 (Gram Matrix Hermiticity, Positive Semidefiniteness & Exact Kernel)**:
For `S_tilde = Phi_tildeᴴ Phi_tilde`:
1. `S_tildeᴴ = S_tilde` (Hermitian),
2. `⟨x, S_tilde x⟩ = ⟨Phi_tilde x, Phi_tilde x⟩` for all `x`,
3. `Im ⟨x, S_tilde x⟩ = 0` and `0 ≤ Re ⟨x, S_tilde x⟩` (positive semidefinite),
4. `⟨x, S_tilde x⟩ = 0 ↔ Phi_tilde x = 0` and `Re ⟨x, S_tilde x⟩ = 0 ↔ Phi_tilde x = 0`. -/
theorem gram_hermitian_posSemidef {n_comp n_ao : ℕ}
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ) :
    let S_tilde := Phi_tildeᴴ * Phi_tilde
    S_tildeᴴ = S_tilde ∧
    (∀ x : Fin n_ao → ℂ,
      cInner x (S_tilde *ᵥ x) = cInner (Phi_tilde *ᵥ x) (Phi_tilde *ᵥ x)) ∧
    (∀ x : Fin n_ao → ℂ,
      (cInner x (S_tilde *ᵥ x)).im = 0 ∧ 0 ≤ (cInner x (S_tilde *ᵥ x)).re) ∧
    (∀ x : Fin n_ao → ℂ, cInner x (S_tilde *ᵥ x) = 0 ↔ Phi_tilde *ᵥ x = 0) ∧
    (∀ x : Fin n_ao → ℂ, (cInner x (S_tilde *ᵥ x)).re = 0 ↔ Phi_tilde *ᵥ x = 0) := by
  dsimp only
  have hherm : (Phi_tildeᴴ * Phi_tilde)ᴴ = Phi_tildeᴴ * Phi_tilde := by
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  have hquad : ∀ x : Fin n_ao → ℂ,
      cInner x ((Phi_tildeᴴ * Phi_tilde) *ᵥ x) = cInner (Phi_tilde *ᵥ x) (Phi_tilde *ᵥ x) := by
    intro x
    rw [← Matrix.mulVec_mulVec, ← cInner_mulVec_left]
  refine ⟨hherm, hquad, ?_, ?_, ?_⟩
  · intro x
    rw [hquad x]
    exact ⟨cInner_self_im _, cInner_self_re_nonneg _⟩
  · intro x
    rw [hquad x]
    exact cInner_self_eq_zero_iff _
  · intro x
    rw [hquad x]
    exact cInner_self_re_eq_zero_iff _

/-- **Theorem 4 (Canonical Orthonormalization & Kinetic-Canonical Gauge Isometry)**:
Given kept orthonormal eigenvectors `V_plus` of `S_tilde = Phi_tildeᴴ Phi_tilde` with
strictly positive eigenvalues `lam a > 0` (`S_tilde V_plus = V_plus diag(lam)`) and any
unitary kinetic-canonical rotation `W` (`Wᴴ W = I`), setting
`X_can = V_plus diag(lam^{-1/2})`, `X = X_can W`, and `chi = Phi_tilde X` yields:
1. `X_canᴴ S_tilde X_can = I`,
2. `Xᴴ S_tilde X = I`,
3. `chiᴴ chi = I` (exact isometry, preserving all inner products and norms). -/
theorem canonical_orthonormalization_isometry {n_comp n_ao n_eff : ℕ}
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (V_plus : Matrix (Fin n_ao) (Fin n_eff) ℂ)
    (lam : Fin n_eff → ℝ)
    (W : Matrix (Fin n_eff) (Fin n_eff) ℂ)
    (h_lam_pos : ∀ a, 0 < lam a)
    (h_V_iso : V_plusᴴ * V_plus = 1)
    (h_eig : (Phi_tildeᴴ * Phi_tilde) * V_plus = V_plus * Matrix.diagonal (fun a => (lam a : ℂ)))
    (hW : Wᴴ * W = 1) :
    let S_tilde := Phi_tildeᴴ * Phi_tilde
    let invSqrtDiag : Matrix (Fin n_eff) (Fin n_eff) ℂ :=
      Matrix.diagonal (fun a => (((Real.sqrt (lam a))⁻¹ : ℝ) : ℂ))
    let X_can := V_plus * invSqrtDiag
    let X := X_can * W
    let chi := Phi_tilde * X
    X_canᴴ * S_tilde * X_can = 1 ∧
    Xᴴ * S_tilde * X = 1 ∧
    chiᴴ * chi = 1 ∧
    (∀ d₁ d₂ : Fin n_eff → ℂ, cInner (chi *ᵥ d₁) (chi *ᵥ d₂) = cInner d₁ d₂) := by
  dsimp only
  set S_tilde := Phi_tildeᴴ * Phi_tilde
  set invSqrtDiag : Matrix (Fin n_eff) (Fin n_eff) ℂ :=
    Matrix.diagonal (fun a => (((Real.sqrt (lam a))⁻¹ : ℝ) : ℂ))
  have hD_herm : invSqrtDiagᴴ = invSqrtDiag := by
    dsimp only [invSqrtDiag]
    rw [diag_conjTranspose]
    ext i j
    by_cases h : i = j
    · subst h
      simp
    · simp [h]
  have hD_cancel :
      invSqrtDiag * Matrix.diagonal (fun a => (lam a : ℂ)) * invSqrtDiag = 1 := by
    change Matrix.diagonal _ * Matrix.diagonal _ * Matrix.diagonal _ = 1
    rw [diag_mul_diag, diag_mul_diag, ← diag_one]
    congr 1
    funext a
    have hpos : 0 < lam a := h_lam_pos a
    have hsq : Real.sqrt (lam a) * Real.sqrt (lam a) = lam a :=
      Real.mul_self_sqrt (le_of_lt hpos)
    have hne : Real.sqrt (lam a) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpos)
    have hreal : (Real.sqrt (lam a))⁻¹ * lam a * (Real.sqrt (lam a))⁻¹ = 1 := by
      calc
        (Real.sqrt (lam a))⁻¹ * lam a * (Real.sqrt (lam a))⁻¹
          = (Real.sqrt (lam a))⁻¹ * (Real.sqrt (lam a) * Real.sqrt (lam a)) *
              (Real.sqrt (lam a))⁻¹ := by rw [hsq]
        _ = 1 := by field_simp [hne]
    rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, hreal, Complex.ofReal_one]
  have hXcan : (V_plus * invSqrtDiag)ᴴ * S_tilde * (V_plus * invSqrtDiag) = 1 := by
    calc
      (V_plus * invSqrtDiag)ᴴ * S_tilde * (V_plus * invSqrtDiag)
        = invSqrtDiagᴴ * V_plusᴴ * (S_tilde * V_plus) * invSqrtDiag := by
            rw [Matrix.conjTranspose_mul]
            simp only [Matrix.mul_assoc]
      _ = invSqrtDiag * V_plusᴴ * (V_plus * Matrix.diagonal (fun a => (lam a : ℂ))) *
            invSqrtDiag := by rw [hD_herm, h_eig]
      _ = invSqrtDiag * (V_plusᴴ * V_plus) * Matrix.diagonal (fun a => (lam a : ℂ)) *
            invSqrtDiag := by simp only [Matrix.mul_assoc]
      _ = invSqrtDiag * 1 * Matrix.diagonal (fun a => (lam a : ℂ)) * invSqrtDiag := by
            rw [h_V_iso]
      _ = invSqrtDiag * Matrix.diagonal (fun a => (lam a : ℂ)) * invSqrtDiag := by
            rw [Matrix.mul_one]
      _ = 1 := hD_cancel
  have hX : (V_plus * invSqrtDiag * W)ᴴ * S_tilde * (V_plus * invSqrtDiag * W) = 1 := by
    calc
      (V_plus * invSqrtDiag * W)ᴴ * S_tilde * (V_plus * invSqrtDiag * W)
        = Wᴴ * ((V_plus * invSqrtDiag)ᴴ * S_tilde * (V_plus * invSqrtDiag)) * W := by
            rw [Matrix.conjTranspose_mul]
            simp only [Matrix.mul_assoc]
      _ = Wᴴ * 1 * W := by rw [hXcan]
      _ = Wᴴ * W := by rw [Matrix.mul_one]
      _ = 1 := hW
  have hchi : (Phi_tilde * (V_plus * invSqrtDiag * W))ᴴ *
      (Phi_tilde * (V_plus * invSqrtDiag * W)) = 1 := by
    calc
      (Phi_tilde * (V_plus * invSqrtDiag * W))ᴴ * (Phi_tilde * (V_plus * invSqrtDiag * W))
        = (V_plus * invSqrtDiag * W)ᴴ * S_tilde * (V_plus * invSqrtDiag * W) := by
            dsimp only [S_tilde]
            rw [Matrix.conjTranspose_mul]
            simp only [Matrix.mul_assoc]
      _ = 1 := hX
  refine ⟨hXcan, hX, hchi, ?_⟩
  intro d₁ d₂
  rw [cInner_mulVec_left, Matrix.mulVec_mulVec, hchi, Matrix.one_mulVec]

/-- **Theorem 5 (Mixed-Basis Embedding Isometry, Exact Norm Conservation & Hermiticity)**:
Whenever `chiᴴ chi = I`, the mixed-basis embedding `Q = [ι_PW, ι_comp chi]` and projected
Hamiltonian `H_mixed = Qᴴ H_aug Q` (for Hermitian `H_augᴴ = H_aug`) satisfy:
1. `Qᴴ Q = I` (condition number `κ₂(S_mixed) = 1`),
2. `⟨Q u, Q v⟩ = ⟨u, v⟩` and `‖Q u‖² = ‖u‖²` identically,
3. `H_mixedᴴ = H_mixed` (exact Hermiticity),
4. `⟨u, H_mixed u⟩ = ⟨Q u, H_aug (Q u)⟩` (exact Rayleigh numerator congruence). -/
theorem mixed_embedding_isometry_and_hermiticity {n_pw n_comp n_eff : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ)
    (H_aug : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (h_chi : chiᴴ * chi = 1)
    (hH : H_augᴴ = H_aug) :
    let Q := mixedEmbed (n_pw := n_pw) chi
    let H_mixed := Qᴴ * H_aug * Q
    Qᴴ * Q = 1 ∧
    (∀ u v : Fin n_pw ⊕ Fin n_eff → ℂ, cInner (Q *ᵥ u) (Q *ᵥ v) = cInner u v) ∧
    (∀ u : Fin n_pw ⊕ Fin n_eff → ℂ, (cInner (Q *ᵥ u) (Q *ᵥ u)).re = (cInner u u).re) ∧
    H_mixedᴴ = H_mixed ∧
    (∀ u : Fin n_pw ⊕ Fin n_eff → ℂ,
      cInner u (H_mixed *ᵥ u) = cInner (Q *ᵥ u) (H_aug *ᵥ (Q *ᵥ u))) := by
  dsimp only
  set Q := mixedEmbed (n_pw := n_pw) chi
  have hQ_iso : Qᴴ * Q = 1 := by
    change (mixedEmbed (n_pw := n_pw) chi)ᴴ * mixedEmbed (n_pw := n_pw) chi = 1
    unfold mixedEmbed
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      Matrix.one_mul, h_chi, fromBlocks_one_one]
  have hinner : ∀ u v : Fin n_pw ⊕ Fin n_eff → ℂ, cInner (Q *ᵥ u) (Q *ᵥ v) = cInner u v := by
    intro u v
    rw [cInner_mulVec_left, Matrix.mulVec_mulVec, hQ_iso, Matrix.one_mulVec]
  have hH_mixed : (Qᴴ * H_aug * Q)ᴴ = Qᴴ * H_aug * Q := by
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      hH, Matrix.mul_assoc]
  refine ⟨hQ_iso, hinner, fun u => by rw [hinner u u], hH_mixed, ?_⟩
  intro u
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← cInner_mulVec_left]

/-- **Theorem 6 (Full-Rank Orthonormal vs. Raw Generalized Eigenproblem Equivalence)**:
When `X` is an invertible orthonormalizing transform (`X_inv X = I`, `X X_inv = I`,
`Xᴴ (Phi_tildeᴴ Phi_tilde) X = I`), letting `T = blkdiag(I, X)`, `B = [ι_PW, ι_comp Phi_tilde]`,
`Q = [ι_PW, ι_comp (Phi_tilde X)]`, `S_raw = Bᴴ B`, `H_raw = Bᴴ H_aug B`, and
`H_mixed = Qᴴ H_aug Q`:
1. `Q = B T`, `Tᴴ S_raw T = I`, and `H_mixed = Tᴴ H_raw T`,
2. For every `ε` and `u` with `c_raw = T u`:
   `H_mixed u = ε • u ↔ H_raw c_raw = ε • (S_raw c_raw)`,
3. Exact norm equivalence `⟨u, u⟩ = ⟨c_raw, S_raw c_raw⟩` and wavefunction identity `Q u = B c_raw`. -/
theorem orthonormal_vs_raw_generalized_eigenproblem_equiv {n_pw n_comp n_ao : ℕ}
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (H_aug : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (X X_inv : Matrix (Fin n_ao) (Fin n_ao) ℂ)
    (hX_left : X_inv * X = 1)
    (hX_right : X * X_inv = 1)
    (hX_orth : Xᴴ * (Phi_tildeᴴ * Phi_tilde) * X = 1) :
    let B := mixedEmbed (n_pw := n_pw) Phi_tilde
    let T := Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 X
    let T_inv := Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 X_inv
    let Q := mixedEmbed (n_pw := n_pw) (Phi_tilde * X)
    let S_raw := Bᴴ * B
    let H_raw := Bᴴ * H_aug * B
    let H_mixed := Qᴴ * H_aug * Q
    Q = B * T ∧
    T_inv * T = 1 ∧
    Tᴴ * S_raw * T = 1 ∧
    H_mixed = Tᴴ * H_raw * T ∧
    (∀ (ε : ℂ) (u : Fin n_pw ⊕ Fin n_ao → ℂ),
      H_mixed *ᵥ u = ε • u ↔ H_raw *ᵥ (T *ᵥ u) = ε • (S_raw *ᵥ (T *ᵥ u))) ∧
    (∀ u : Fin n_pw ⊕ Fin n_ao → ℂ,
      cInner u u = cInner (T *ᵥ u) (S_raw *ᵥ (T *ᵥ u)) ∧ Q *ᵥ u = B *ᵥ (T *ᵥ u)) := by
  dsimp only
  set B := mixedEmbed (n_pw := n_pw) Phi_tilde
  set T := Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 X
  set T_inv := Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 X_inv
  set Q := mixedEmbed (n_pw := n_pw) (Phi_tilde * X)
  set S_raw := Bᴴ * B
  set H_raw := Bᴴ * H_aug * B
  set H_mixed := Qᴴ * H_aug * Q
  have hQ_BT : Q = B * T := by
    change mixedEmbed (n_pw := n_pw) (Phi_tilde * X) =
      mixedEmbed (n_pw := n_pw) Phi_tilde * Matrix.fromBlocks 1 0 0 X
    unfold mixedEmbed
    rw [fromBlocks_diag_mul, Matrix.one_mul]
  have hT_left : T_inv * T = 1 := by
    change Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 X_inv *
        Matrix.fromBlocks 1 0 0 X = 1
    rw [fromBlocks_diag_mul, Matrix.one_mul, hX_left, fromBlocks_one_one]
  have hT_right : T * T_inv = 1 := by
    change Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 X *
        Matrix.fromBlocks 1 0 0 X_inv = 1
    rw [fromBlocks_diag_mul, Matrix.one_mul, hX_right, fromBlocks_one_one]
  have hT_adj_left : T_invᴴ * Tᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hT_right, Matrix.conjTranspose_one]
  have hTS : Tᴴ * S_raw * T = 1 := by
    have hchi_iso : (Phi_tilde * X)ᴴ * (Phi_tilde * X) = 1 := by
      rw [Matrix.conjTranspose_mul]
      simpa only [Matrix.mul_assoc] using hX_orth
    calc
      Tᴴ * (Bᴴ * B) * T
        = (B * T)ᴴ * (B * T) := by
            rw [Matrix.conjTranspose_mul]
            simp only [Matrix.mul_assoc]
      _ = Qᴴ * Q := by rw [← hQ_BT]
      _ = 1 := by
            change (mixedEmbed (n_pw := n_pw) (Phi_tilde * X))ᴴ *
              mixedEmbed (n_pw := n_pw) (Phi_tilde * X) = 1
            unfold mixedEmbed
            rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
              Matrix.one_mul, hchi_iso, fromBlocks_one_one]
  have hH_rel : H_mixed = Tᴴ * H_raw * T := by
    calc
      H_mixed = (B * T)ᴴ * H_aug * (B * T) := by rw [← hQ_BT]
      _ = Tᴴ * (Bᴴ * H_aug * B) * T := by
            rw [Matrix.conjTranspose_mul]
            simp only [Matrix.mul_assoc]
  refine ⟨hQ_BT, hT_left, hTS, hH_rel, ?_, ?_⟩
  · intro ε u
    constructor
    · intro h
      have h1 : Tᴴ *ᵥ (H_raw *ᵥ (T *ᵥ u)) = Tᴴ *ᵥ (ε • (S_raw *ᵥ (T *ᵥ u))) := by
        calc
          Tᴴ *ᵥ (H_raw *ᵥ (T *ᵥ u))
            = (Tᴴ * H_raw * T) *ᵥ u := by simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = H_mixed *ᵥ u := by rw [← hH_rel]
          _ = ε • u := h
          _ = ε • ((Tᴴ * S_raw * T) *ᵥ u) := by rw [hTS, Matrix.one_mulVec]
          _ = ε • (Tᴴ *ᵥ (S_raw *ᵥ (T *ᵥ u))) := by
                simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = Tᴴ *ᵥ (ε • (S_raw *ᵥ (T *ᵥ u))) := by rw [Matrix.mulVec_smul]
      calc
        H_raw *ᵥ (T *ᵥ u)
          = (T_invᴴ * Tᴴ) *ᵥ (H_raw *ᵥ (T *ᵥ u)) := by rw [hT_adj_left, Matrix.one_mulVec]
        _ = T_invᴴ *ᵥ (Tᴴ *ᵥ (H_raw *ᵥ (T *ᵥ u))) := by rw [← Matrix.mulVec_mulVec]
        _ = T_invᴴ *ᵥ (Tᴴ *ᵥ (ε • (S_raw *ᵥ (T *ᵥ u)))) := by rw [h1]
        _ = (T_invᴴ * Tᴴ) *ᵥ (ε • (S_raw *ᵥ (T *ᵥ u))) := by rw [Matrix.mulVec_mulVec]
        _ = ε • (S_raw *ᵥ (T *ᵥ u)) := by rw [hT_adj_left, Matrix.one_mulVec]
    · intro h
      calc
        H_mixed *ᵥ u
          = (Tᴴ * H_raw * T) *ᵥ u := by rw [hH_rel]
        _ = Tᴴ *ᵥ (H_raw *ᵥ (T *ᵥ u)) := by simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = Tᴴ *ᵥ (ε • (S_raw *ᵥ (T *ᵥ u))) := by rw [h]
        _ = ε • (Tᴴ *ᵥ (S_raw *ᵥ (T *ᵥ u))) := by rw [Matrix.mulVec_smul]
        _ = ε • ((Tᴴ * S_raw * T) *ᵥ u) := by simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = ε • u := by rw [hTS, Matrix.one_mulVec]
  · intro u
    constructor
    · rw [cInner_mulVec_left, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, hTS, Matrix.one_mulVec]
    · rw [hQ_BT, Matrix.mulVec_mulVec]

/-!
## Section 3: Variational Nesting & Asymptotic Limits
-/

/-- Real Rayleigh quotient `R(ψ) = Re ⟨ψ, H ψ⟩ / Re ⟨ψ, ψ⟩`. -/
noncomputable def rayleighQuotient {α : Type*} [Fintype α]
    (H : Matrix α α ℂ) (ψ : α → ℂ) : ℝ :=
  (cInner ψ (H *ᵥ ψ)).re / (cInner ψ ψ).re

/-- Unit sphere in the primary plane-wave subspace `H_PW ⊆ H_aug`. -/
def unitSpherePW (n_pw n_comp : ℕ) : Set (Fin n_pw ⊕ Fin n_comp → ℂ) :=
  {ψ | (∃ u : Fin n_pw → ℂ, ψ = iotaPW n_pw n_comp *ᵥ u) ∧ (cInner ψ ψ).re = 1}

/-- Unit sphere in the mixed-basis subspace `V_mixed(chi) ⊆ H_aug`. -/
def unitSphereMixed {n_pw n_comp n_eff : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ) : Set (Fin n_pw ⊕ Fin n_comp → ℂ) :=
  {ψ | (∃ u : Fin n_pw ⊕ Fin n_eff → ℂ, ψ = mixedEmbed chi *ᵥ u) ∧ (cInner ψ ψ).re = 1}

/-- Unit sphere in the full augmentation space `H_aug`. -/
def unitSphereAug (n_pw n_comp : ℕ) : Set (Fin n_pw ⊕ Fin n_comp → ℂ) :=
  {ψ | (cInner ψ ψ).re = 1}

/-- Orthonormal `n_b`-frame predicate (Stiefel manifold `⟨ψ_a, ψ_b⟩ = δ_{ab}`). -/
def isOrthonormalFrame {α : Type*} [Fintype α] {n_b : ℕ} (Ψ : Fin n_b → α → ℂ) : Prop :=
  ∀ a b : Fin n_b, cInner (Ψ a) (Ψ b) = if a = b then 1 else 0

/-- Set of orthonormal `n_b`-frames in the full augmentation space `H_aug`. -/
def frameSetAug (n_pw n_comp n_b : ℕ) : Set (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) :=
  {Ψ | isOrthonormalFrame Ψ}

/-- Set of orthonormal `n_b`-frames in the mixed-basis subspace `V_mixed(chi)`. -/
def frameSetMixed {n_pw n_comp n_eff : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ) (n_b : ℕ) :
    Set (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) :=
  {Ψ | isOrthonormalFrame Ψ ∧ ∀ a, ∃ u : Fin n_pw ⊕ Fin n_eff → ℂ, Ψ a = mixedEmbed chi *ᵥ u}

/-- Set of orthonormal `n_b`-frames in the primary plane-wave subspace `H_PW`. -/
def frameSetPW (n_pw n_comp n_b : ℕ) : Set (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) :=
  {Ψ | isOrthonormalFrame Ψ ∧ ∀ a, ∃ u : Fin n_pw → ℂ, Ψ a = iotaPW n_pw n_comp *ᵥ u}

private theorem frameSetPW_nonempty {n_pw n_comp n_b : ℕ} (hnb : n_b ≤ n_pw) :
    (frameSetPW n_pw n_comp n_b).Nonempty := by
  let e : Fin n_b → Fin n_pw → ℂ :=
    fun a i => if i.val = a.val then 1 else 0
  let Ψ₀ : Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ :=
    fun a => iotaPW n_pw n_comp *ᵥ e a
  refine ⟨Ψ₀, ?_, fun a => ⟨e a, rfl⟩⟩
  intro a b
  show cInner (iotaPW n_pw n_comp *ᵥ e a) (iotaPW n_pw n_comp *ᵥ e b) = if a = b then 1 else 0
  rw [iotaPW_mulVec, iotaPW_mulVec, cInner_sum_elim, cInner_zero_left, add_zero]
  unfold cInner
  let ia : Fin n_pw := ⟨a.val, Nat.lt_of_lt_of_le a.isLt hnb⟩
  rw [Finset.sum_eq_single ia]
  · simp only [e, ia]
    by_cases hab : a = b
    · subst hab
      simp
    · have hval : a.val ≠ b.val := fun h => hab (Fin.ext h)
      simp [hab, hval]
  · intro i _ hia
    have hval : i.val ≠ a.val := fun h => hia (Fin.ext h)
    simp [e, hval]
  · intro hmem
    exact absurd (Finset.mem_univ ia) hmem

private theorem frameSetPW_subset_mixed {n_pw n_comp n_eff n_b : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ) :
    frameSetPW n_pw n_comp n_b ⊆ frameSetMixed chi n_b := by
  rintro Ψ ⟨horth, hpw⟩
  refine ⟨horth, fun a => ?_⟩
  rcases hpw a with ⟨u, hu⟩
  refine ⟨Sum.elim u 0, ?_⟩
  rw [hu, iotaPW_mulVec, mixedEmbed_mulVec_sum_elim, Matrix.mulVec_zero]

private theorem frameSetMixed_subset_aug {n_pw n_comp n_eff n_b : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ) :
    frameSetMixed chi n_b ⊆ frameSetAug n_pw n_comp n_b :=
  fun _ h => h.1

/-- **Theorem 7 (Rayleigh Quotient Nested Subspace Monotonicity)**:
Whenever `0 < n_pw`, the unit spheres satisfy `S_PW ⊆ S_mixed(chi) ⊆ S_aug`, and for any
augmentation Hamiltonian `H_aug` whose Rayleigh quotient is bounded below on `S_aug`:
`inf_{H_aug} R ≤ inf_{V_mixed} R ≤ inf_{H_PW} R`. -/
theorem rayleigh_quotient_nested_monotonicity {n_pw n_comp n_eff : ℕ}
    (hn_pw : 0 < n_pw)
    (H_aug : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ)
    (hbdd : BddBelow (rayleighQuotient H_aug '' unitSphereAug n_pw n_comp)) :
    unitSpherePW n_pw n_comp ⊆ unitSphereMixed chi ∧
    unitSphereMixed chi ⊆ unitSphereAug n_pw n_comp ∧
    sInf (rayleighQuotient H_aug '' unitSphereAug n_pw n_comp) ≤
      sInf (rayleighQuotient H_aug '' unitSphereMixed chi) ∧
    sInf (rayleighQuotient H_aug '' unitSphereMixed chi) ≤
      sInf (rayleighQuotient H_aug '' unitSpherePW n_pw n_comp) := by
  have hsub1 : unitSpherePW n_pw n_comp ⊆ unitSphereMixed chi := by
    rintro ψ ⟨⟨u, hu⟩, hnorm⟩
    refine ⟨⟨Sum.elim u 0, ?_⟩, hnorm⟩
    rw [hu, iotaPW_mulVec, mixedEmbed_mulVec_sum_elim, Matrix.mulVec_zero]
  have hsub2 : unitSphereMixed chi ⊆ unitSphereAug n_pw n_comp :=
    fun _ h => h.2
  have hne_pw : (unitSpherePW n_pw n_comp).Nonempty := by
    let e₀ : Fin n_pw → ℂ := fun i => if i = ⟨0, hn_pw⟩ then 1 else 0
    refine ⟨iotaPW n_pw n_comp *ᵥ e₀, ⟨e₀, rfl⟩, ?_⟩
    rw [iotaPW_mulVec, cInner_sum_elim, cInner_zero_left, add_zero, cInner_self_re]
    rw [Finset.sum_eq_single (⟨0, hn_pw⟩ : Fin n_pw)]
    · simp [e₀]
    · intro i _ hi
      simp [e₀, hi]
    · intro hmem
      exact absurd (Finset.mem_univ _) hmem
  have hne_mixed : (unitSphereMixed chi).Nonempty := hne_pw.mono hsub1
  have hbdd_mixed : BddBelow (rayleighQuotient H_aug '' unitSphereMixed chi) :=
    hbdd.mono (Set.image_mono hsub2)
  exact ⟨hsub1, hsub2,
    sInf_image_mono hsub2 hne_mixed hbdd,
    sInf_image_mono hsub1 hne_pw hbdd_mixed⟩

/-- **Theorem 8 (Band-Sum & Kohn–Sham Frame Variational Monotonicity)**:
For any `n_b ≤ n_pw` and ANY real-valued energy functional `E` on orthonormal `n_b`-frames
(covering both the frozen-Hamiltonian occupied band sum `∑_a f_a Re ⟨ψ_a, H_aug ψ_a⟩`
and the self-consistent Kohn–Sham energy functional on the common augmentation density grid),
bounded below on `frameSetAug`:
`E_aug* ≤ E_mixed* ≤ E_PW*`. -/
theorem band_sum_variational_monotonicity {n_pw n_comp n_eff n_b : ℕ}
    (hnb : n_b ≤ n_pw)
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ)
    (E : (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) → ℝ)
    (hbdd : BddBelow (E '' frameSetAug n_pw n_comp n_b)) :
    frameSetPW n_pw n_comp n_b ⊆ frameSetMixed chi n_b ∧
    frameSetMixed chi n_b ⊆ frameSetAug n_pw n_comp n_b ∧
    sInf (E '' frameSetAug n_pw n_comp n_b) ≤ sInf (E '' frameSetMixed chi n_b) ∧
    sInf (E '' frameSetMixed chi n_b) ≤ sInf (E '' frameSetPW n_pw n_comp n_b) := by
  have hsub1 := frameSetPW_subset_mixed (n_b := n_b) (n_pw := n_pw) chi
  have hsub2 := frameSetMixed_subset_aug (n_b := n_b) (n_pw := n_pw) chi
  have hne_pw := frameSetPW_nonempty (n_comp := n_comp) hnb
  have hne_mixed := hne_pw.mono hsub1
  have hbdd_mixed := hbdd.mono (Set.image_mono hsub2)
  exact ⟨hsub1, hsub2,
    sInf_image_mono hsub2 hne_mixed hbdd,
    sInf_image_mono hsub1 hne_pw hbdd_mixed⟩

/-- **Theorem 9 (AO Enrichment Variational Monotonicity)**:
Whenever a larger AO complement basis `chi₂` spans `chi₁` (`chi₁ = chi₂ * M`, e.g.,
enriching `pswfc` to `pswfc_radial_deriv` or adding polarization shells), the orthonormal
frame sets nest strictly as `F_PW ⊆ F_mixed(chi₁) ⊆ F_mixed(chi₂) ⊆ F_aug`, guaranteeing:
`E_aug* ≤ E_2* ≤ E_1* ≤ E_PW*`. -/
theorem ao_enrichment_monotonicity {n_pw n_comp n_ao1 n_ao2 n_b : ℕ}
    (hnb : n_b ≤ n_pw)
    (chi₁ : Matrix (Fin n_comp) (Fin n_ao1) ℂ)
    (chi₂ : Matrix (Fin n_comp) (Fin n_ao2) ℂ)
    (M : Matrix (Fin n_ao2) (Fin n_ao1) ℂ)
    (h_span : chi₁ = chi₂ * M)
    (E : (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) → ℝ)
    (hbdd : BddBelow (E '' frameSetAug n_pw n_comp n_b)) :
    frameSetPW n_pw n_comp n_b ⊆ frameSetMixed (n_pw := n_pw) chi₁ n_b ∧
    frameSetMixed (n_pw := n_pw) chi₁ n_b ⊆ frameSetMixed (n_pw := n_pw) chi₂ n_b ∧
    frameSetMixed (n_pw := n_pw) chi₂ n_b ⊆ frameSetAug n_pw n_comp n_b ∧
    sInf (E '' frameSetAug n_pw n_comp n_b) ≤ sInf (E '' frameSetMixed chi₂ n_b) ∧
    sInf (E '' frameSetMixed chi₂ n_b) ≤ sInf (E '' frameSetMixed chi₁ n_b) ∧
    sInf (E '' frameSetMixed chi₁ n_b) ≤ sInf (E '' frameSetPW n_pw n_comp n_b) := by
  have hsub_pw1 := frameSetPW_subset_mixed (n_b := n_b) (n_pw := n_pw) chi₁
  have hsub_12 : frameSetMixed (n_pw := n_pw) chi₁ n_b ⊆ frameSetMixed chi₂ n_b := by
    rintro Ψ ⟨horth, h1⟩
    refine ⟨horth, fun a => ?_⟩
    rcases h1 a with ⟨u, hu⟩
    let u_pw : Fin n_pw → ℂ := fun i => u (Sum.inl i)
    let u_ao : Fin n_ao1 → ℂ := fun j => u (Sum.inr j)
    refine ⟨Sum.elim u_pw (M *ᵥ u_ao), ?_⟩
    rw [hu, ← sum_elim_eta u, mixedEmbed_mulVec_sum_elim, mixedEmbed_mulVec_sum_elim,
      h_span, Matrix.mulVec_mulVec]
  have hsub_2aug := frameSetMixed_subset_aug (n_b := n_b) (n_pw := n_pw) chi₂
  have hne_pw := frameSetPW_nonempty (n_comp := n_comp) hnb
  have hne_1 := hne_pw.mono hsub_pw1
  have hne_2 := hne_1.mono hsub_12
  have hbdd_2 := hbdd.mono (Set.image_mono hsub_2aug)
  have hbdd_1 := hbdd_2.mono (Set.image_mono hsub_12)
  exact ⟨hsub_pw1, hsub_12, hsub_2aug,
    sInf_image_mono hsub_2aug hne_2 hbdd,
    sInf_image_mono hsub_12 hne_1 hbdd_2,
    sInf_image_mono hsub_pw1 hne_pw hbdd_1⟩

/-- **Theorem 10 (Exact Zero-AO Reduction to Pure PW)**:
When `n_ao = 0`:
1. `Qᴴ Q = I`,
2. The mixed-basis Hamiltonian equals the pure-PW Hamiltonian identically:
   `H_mixed (inl i) (inl j) = H_pw i j` and `⟨u, H_mixed u⟩ = ⟨u_PW, H_pw u_PW⟩`,
3. `frameSetMixed chi n_b = frameSetPW n_pw n_comp n_b`, so `E_mixed* = E_PW*` identically,
4. The Pulay force vanishes identically for every atom. -/
theorem zero_ao_exact_reduction {n_pw n_comp n_b n_atoms : ℕ}
    (chi : Matrix (Fin n_comp) (Fin 0) ℂ)
    (H_aug : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (E : (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) → ℝ)
    (atomOf : Fin 0 → Fin n_atoms) (I : Fin n_atoms)
    (kG : Fin n_comp → ℝ)
    (Phi_tilde : Matrix (Fin n_comp) (Fin 0) ℂ)
    (d_raw : Fin 0 → ℂ) (r : Fin n_comp → ℂ) :
    let Q := mixedEmbed (n_pw := n_pw) chi
    let H_mixed := Qᴴ * H_aug * Q
    let H_pw := (iotaPW n_pw n_comp)ᴴ * H_aug * iotaPW n_pw n_comp
    Qᴴ * Q = 1 ∧
    (∀ i j : Fin n_pw, H_mixed (Sum.inl i) (Sum.inl j) = H_pw i j) ∧
    (∀ u : Fin n_pw ⊕ Fin 0 → ℂ,
      Q *ᵥ u = iotaPW n_pw n_comp *ᵥ (fun i => u (Sum.inl i)) ∧
      cInner u (H_mixed *ᵥ u) =
        cInner (fun i => u (Sum.inl i)) (H_pw *ᵥ (fun i => u (Sum.inl i)))) ∧
    frameSetMixed (n_pw := n_pw) chi n_b = frameSetPW n_pw n_comp n_b ∧
    sInf (E '' frameSetMixed (n_pw := n_pw) chi n_b) =
      sInf (E '' frameSetPW n_pw n_comp n_b) ∧
    pulayForceSingle atomOf I kG Phi_tilde d_raw r = 0 := by
  dsimp only
  have hchi0 : chiᴴ * chi = 1 := by
    ext i _
    exact Fin.elim0 i
  have hQ_iso : (mixedEmbed (n_pw := n_pw) chi)ᴴ * mixedEmbed (n_pw := n_pw) chi = 1 := by
    unfold mixedEmbed
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      Matrix.one_mul, hchi0, fromBlocks_one_one]
  have hQ_act : ∀ u : Fin n_pw ⊕ Fin 0 → ℂ,
      mixedEmbed (n_pw := n_pw) chi *ᵥ u =
        iotaPW n_pw n_comp *ᵥ (fun i => u (Sum.inl i)) := by
    intro u
    have hu0 : (fun j : Fin 0 => u (Sum.inr j)) = 0 := by
      funext j
      exact Fin.elim0 j
    calc
      mixedEmbed (n_pw := n_pw) chi *ᵥ u
        = mixedEmbed (n_pw := n_pw) chi *ᵥ Sum.elim (fun i => u (Sum.inl i)) 0 := by
            rw [← hu0, sum_elim_eta]
      _ = Sum.elim (fun i => u (Sum.inl i)) (chi *ᵥ 0) := mixedEmbed_mulVec_sum_elim _ _ _
      _ = Sum.elim (fun i => u (Sum.inl i)) 0 := by rw [Matrix.mulVec_zero]
      _ = iotaPW n_pw n_comp *ᵥ (fun i => u (Sum.inl i)) := (iotaPW_mulVec _).symm
  have hH_entry : ∀ i j : Fin n_pw,
      ((mixedEmbed (n_pw := n_pw) chi)ᴴ * H_aug * mixedEmbed (n_pw := n_pw) chi)
          (Sum.inl i) (Sum.inl j) =
        ((iotaPW n_pw n_comp)ᴴ * H_aug * iotaPW n_pw n_comp) i j := by
    intro i j
    simp [Matrix.mul_apply, Matrix.conjTranspose_apply, Fintype.sum_sum_type,
      mixedEmbed, iotaPW, Matrix.one_apply]
  have hH_quad : ∀ u : Fin n_pw ⊕ Fin 0 → ℂ,
      cInner u (((mixedEmbed (n_pw := n_pw) chi)ᴴ * H_aug * mixedEmbed (n_pw := n_pw) chi) *ᵥ u) =
        cInner (fun i => u (Sum.inl i))
          (((iotaPW n_pw n_comp)ᴴ * H_aug * iotaPW n_pw n_comp) *ᵥ (fun i => u (Sum.inl i))) := by
    intro u
    calc
      cInner u (((mixedEmbed (n_pw := n_pw) chi)ᴴ * H_aug * mixedEmbed (n_pw := n_pw) chi) *ᵥ u)
        = cInner (mixedEmbed (n_pw := n_pw) chi *ᵥ u)
            (H_aug *ᵥ (mixedEmbed (n_pw := n_pw) chi *ᵥ u)) := by
              rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← cInner_mulVec_left]
      _ = cInner (iotaPW n_pw n_comp *ᵥ (fun i => u (Sum.inl i)))
            (H_aug *ᵥ (iotaPW n_pw n_comp *ᵥ (fun i => u (Sum.inl i)))) := by rw [hQ_act u]
      _ = cInner (fun i => u (Sum.inl i))
            (((iotaPW n_pw n_comp)ᴴ * H_aug * iotaPW n_pw n_comp) *ᵥ (fun i => u (Sum.inl i))) := by
              rw [cInner_mulVec_left, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
  have hframes : frameSetMixed (n_pw := n_pw) chi n_b = frameSetPW n_pw n_comp n_b := by
    apply Set.Subset.antisymm
    · rintro Ψ ⟨horth, hm⟩
      refine ⟨horth, fun a => ?_⟩
      rcases hm a with ⟨u, hu⟩
      exact ⟨fun i => u (Sum.inl i), by rw [hu, hQ_act u]⟩
    · exact frameSetPW_subset_mixed chi
  have hpulay : pulayForceSingle atomOf I kG Phi_tilde d_raw r = 0 := by
    unfold pulayForceSingle
    simp
  exact ⟨hQ_iso, hH_entry, fun u => ⟨hQ_act u, hH_quad u⟩, hframes, by rw [hframes], hpulay⟩

/-- **Theorem 11 (Complete-Complement Exact Augmentation Limit)**:
When `chi` spans the full complement shell (`chiᴴ chi = I` and `chi chiᴴ = I`),
the mixed-basis embedding `Q = [ι_PW, ι_comp chi]` is unitary (`Qᴴ Q = I`, `Q Qᴴ = I`),
and therefore:
1. Every mixed-basis eigenpair `H_mixed u = ε • u` yields an exact augmentation eigenpair
   with identically zero residual `r = (H_aug - ε I)(Q u) = 0`,
2. `frameSetMixed chi n_b = frameSetAug n_pw n_comp n_b`, so `E_mixed* = E_aug*` identically,
3. The Pulay force vanishes identically on every atom. -/
theorem complete_complement_exact_aug_limit {n_pw n_comp n_eff n_b n_ao n_atoms : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ)
    (H_aug : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (E : (Fin n_b → Fin n_pw ⊕ Fin n_comp → ℂ) → ℝ)
    (h_iso : chiᴴ * chi = 1)
    (h_comp : chi * chiᴴ = 1) :
    let Q := mixedEmbed (n_pw := n_pw) chi
    let H_mixed := Qᴴ * H_aug * Q
    Qᴴ * Q = 1 ∧
    Q * Qᴴ = 1 ∧
    (∀ (ε : ℂ) (u : Fin n_pw ⊕ Fin n_eff → ℂ),
      H_mixed *ᵥ u = ε • u →
      let ψ := Q *ᵥ u
      let r := H_aug *ᵥ ψ - ε • ψ
      r = 0 ∧
      ∀ (atomOf : Fin n_ao → Fin n_atoms) (I : Fin n_atoms)
        (kG : Fin n_comp → ℝ) (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
        (d_raw : Fin n_ao → ℂ),
        pulayForceSingle atomOf I kG Phi_tilde d_raw (fun g => r (Sum.inr g)) = 0) ∧
    frameSetMixed (n_pw := n_pw) chi n_b = frameSetAug n_pw n_comp n_b ∧
    sInf (E '' frameSetMixed (n_pw := n_pw) chi n_b) =
      sInf (E '' frameSetAug n_pw n_comp n_b) := by
  dsimp only
  set Q := mixedEmbed (n_pw := n_pw) chi
  have hQ_left : Qᴴ * Q = 1 := by
    change (mixedEmbed (n_pw := n_pw) chi)ᴴ * mixedEmbed (n_pw := n_pw) chi = 1
    unfold mixedEmbed
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      Matrix.one_mul, h_iso, fromBlocks_one_one]
  have hQ_right : Q * Qᴴ = 1 := by
    change mixedEmbed (n_pw := n_pw) chi * (mixedEmbed (n_pw := n_pw) chi)ᴴ = 1
    unfold mixedEmbed
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      Matrix.one_mul, h_comp, fromBlocks_one_one]
  have hres : ∀ (ε : ℂ) (u : Fin n_pw ⊕ Fin n_eff → ℂ),
      (Qᴴ * H_aug * Q) *ᵥ u = ε • u →
      let ψ := Q *ᵥ u
      let r := H_aug *ᵥ ψ - ε • ψ
      r = 0 ∧
      ∀ (atomOf : Fin n_ao → Fin n_atoms) (I : Fin n_atoms)
        (kG : Fin n_comp → ℝ) (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
        (d_raw : Fin n_ao → ℂ),
        pulayForceSingle atomOf I kG Phi_tilde d_raw (fun g => r (Sum.inr g)) = 0 := by
    intro ε u heig
    dsimp only
    have hr0 : H_aug *ᵥ (Q *ᵥ u) - ε • (Q *ᵥ u) = 0 := by
      have hHψ : H_aug *ᵥ (Q *ᵥ u) = ε • (Q *ᵥ u) := by
        calc
          H_aug *ᵥ (Q *ᵥ u)
            = (Q * Qᴴ) *ᵥ (H_aug *ᵥ (Q *ᵥ u)) := by rw [hQ_right, Matrix.one_mulVec]
          _ = Q *ᵥ ((Qᴴ * H_aug * Q) *ᵥ u) := by
                simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = Q *ᵥ (ε • u) := by rw [heig]
          _ = ε • (Q *ᵥ u) := by rw [Matrix.mulVec_smul]
      rw [hHψ, sub_self]
    refine ⟨hr0, ?_⟩
    intro atomOf I kG Phi_tilde d_raw
    unfold pulayForceSingle
    have hsum :
        (∑ μ : Fin n_ao,
          if atomOf μ = I then
            star (d_raw μ) *
              ∑ g : Fin n_comp,
                (kG g : ℂ) * star (Phi_tilde g μ) * (H_aug *ᵥ (Q *ᵥ u) - ε • (Q *ᵥ u)) (Sum.inr g)
          else (0 : ℂ)) = 0 := by
      rw [hr0]
      simp
    rw [hsum]
    simp
  have hframes : frameSetMixed (n_pw := n_pw) chi n_b = frameSetAug n_pw n_comp n_b := by
    apply Set.Subset.antisymm
    · exact frameSetMixed_subset_aug chi
    · intro Ψ horth
      refine ⟨horth, fun a => ?_⟩
      refine ⟨Qᴴ *ᵥ Ψ a, ?_⟩
      rw [Matrix.mulVec_mulVec, hQ_right, Matrix.one_mulVec]
  exact ⟨hQ_left, hQ_right, hres, hframes, by rw [hframes]⟩

/-!
## Section 4: Generalized Hellmann–Feynman, Pulay Forces, Daleckii–Krein & Symmetry
-/

/-- **Theorem 12 (Generalized Hellmann–Feynman Theorem & Exact Pulay Residual Decomposition)**:
Along any smooth (`HasDerivAt`) generalized eigenbranch `H(λ) c(λ) = ε(λ) S(λ) c(λ)` with
`⟨c(λ), S(λ) c(λ)⟩ = 1` and Hermitian `H(λ₀)`, `S(λ₀)`:
1. **Generalized Hellmann–Feynman derivative**:
   `dε/dλ = ⟨c, H' c⟩ - ε ⟨c, S' c⟩`, certified directly via `HasDerivAt`,
2. **Exact Pulay residual decomposition**: when `H' = B'ᴴ H_aug B + Bᴴ H_aug' B + Bᴴ H_aug B'`
   and `S' = B'ᴴ B + Bᴴ B'` for Hermitian `H_aug`, letting `ψ = B c`, `r = H_aug ψ - ε ψ`,
   and `δψ_B = B' c`:
   `dε/dλ = ⟨ψ, H_aug' ψ⟩ + 2 Re ⟨δψ_B, r⟩`. -/
theorem generalized_hf_pulay_hasDerivAt {m n_aug : ℕ}
    (H : ℝ → Matrix (Fin m) (Fin m) ℂ) (H' : Matrix (Fin m) (Fin m) ℂ)
    (S : ℝ → Matrix (Fin m) (Fin m) ℂ) (S' : Matrix (Fin m) (Fin m) ℂ)
    (c : ℝ → Fin m → ℂ) (c' : Fin m → ℂ)
    (ε : ℝ → ℝ) (ε' t₀ : ℝ)
    (hH_deriv : ∀ i j, HasDerivAt (fun t => H t i j) (H' i j) t₀)
    (hS_deriv : ∀ i j, HasDerivAt (fun t => S t i j) (S' i j) t₀)
    (hc_deriv : ∀ i, HasDerivAt (fun t => c t i) (c' i) t₀)
    (hε_deriv : HasDerivAt ε ε' t₀)
    (hH_herm : (H t₀)ᴴ = H t₀)
    (hS_herm : (S t₀)ᴴ = S t₀)
    (h_eig : ∀ t, H t *ᵥ c t = (ε t : ℂ) • (S t *ᵥ c t))
    (h_norm : ∀ t, cInner (c t) (S t *ᵥ c t) = 1)
    (B B' : Matrix (Fin n_aug) (Fin m) ℂ)
    (H_aug H_aug' : Matrix (Fin n_aug) (Fin n_aug) ℂ)
    (hH_aug_herm : H_augᴴ = H_aug)
    (hH'_decomp : H' = B'ᴴ * H_aug * B + Bᴴ * H_aug' * B + Bᴴ * H_aug * B')
    (hS'_decomp : S' = B'ᴴ * B + Bᴴ * B') :
    let ψ := B *ᵥ c t₀
    let r := H_aug *ᵥ ψ - (ε t₀ : ℂ) • ψ
    let dψ_B := B' *ᵥ c t₀
    (ε' : ℂ) = cInner (c t₀) (H' *ᵥ c t₀) - (ε t₀ : ℂ) * cInner (c t₀) (S' *ᵥ c t₀) ∧
    HasDerivAt (fun t => (ε t : ℂ))
      (cInner (c t₀) (H' *ᵥ c t₀) - (ε t₀ : ℂ) * cInner (c t₀) (S' *ᵥ c t₀)) t₀ ∧
    (ε' : ℂ) = cInner ψ (H_aug' *ᵥ ψ) + ((2 * (cInner dψ_B r).re : ℝ) : ℂ) := by
  dsimp only
  have hdS_raw := hasDerivAt_cInner_matVec hS_deriv hc_deriv
  have hS_const : (fun t => cInner (c t) (S t *ᵥ c t)) = fun _ => (1 : ℂ) := by
    funext t
    exact h_norm t
  rw [hS_const] at hdS_raw
  have hS_zero :
      cInner c' (S t₀ *ᵥ c t₀) + cInner (c t₀) (S' *ᵥ c t₀) + cInner (c t₀) (S t₀ *ᵥ c') = 0 :=
    hdS_raw.unique (hasDerivAt_const t₀ (1 : ℂ))
  have hdH_raw := hasDerivAt_cInner_matVec hH_deriv hc_deriv
  have hH_eq_eps : (fun t => cInner (c t) (H t *ᵥ c t)) = fun t => (ε t : ℂ) := by
    funext t
    rw [h_eig t, cInner_smul_right, h_norm t, mul_one]
  rw [hH_eq_eps] at hdH_raw
  have hε_eq :
      (ε' : ℂ) =
        cInner c' (H t₀ *ᵥ c t₀) + cInner (c t₀) (H' *ᵥ c t₀) + cInner (c t₀) (H t₀ *ᵥ c') :=
    (hasDerivAt_ofReal_comp hε_deriv).unique hdH_raw
  have hc'_H : cInner c' (H t₀ *ᵥ c t₀) = (ε t₀ : ℂ) * cInner c' (S t₀ *ᵥ c t₀) := by
    rw [h_eig t₀, cInner_smul_right]
  have hH_c' : cInner (c t₀) (H t₀ *ᵥ c') = (ε t₀ : ℂ) * cInner (c t₀) (S t₀ *ᵥ c') := by
    calc
      cInner (c t₀) (H t₀ *ᵥ c')
        = cInner ((H t₀)ᴴ *ᵥ c t₀) c' := cInner_mulVec_right (H t₀) (c t₀) c'
      _ = cInner (H t₀ *ᵥ c t₀) c' := by rw [hH_herm]
      _ = cInner ((ε t₀ : ℂ) • (S t₀ *ᵥ c t₀)) c' := by rw [h_eig t₀]
      _ = star (ε t₀ : ℂ) * cInner (S t₀ *ᵥ c t₀) c' := cInner_smul_left _ _ _
      _ = (ε t₀ : ℂ) * cInner ((S t₀)ᴴ *ᵥ c t₀) c' := by
            rw [Complex.star_def, Complex.conj_ofReal, hS_herm]
      _ = (ε t₀ : ℂ) * cInner (c t₀) (S t₀ *ᵥ c') := by
            rw [← cInner_mulVec_right]
  have h_hf :
      (ε' : ℂ) = cInner (c t₀) (H' *ᵥ c t₀) - (ε t₀ : ℂ) * cInner (c t₀) (S' *ᵥ c t₀) := by
    have hsum_cancel :
        cInner c' (S t₀ *ᵥ c t₀) + cInner (c t₀) (S t₀ *ᵥ c') = -cInner (c t₀) (S' *ᵥ c t₀) := by
      linear_combination hS_zero
    calc
      (ε' : ℂ)
        = (ε t₀ : ℂ) * (cInner c' (S t₀ *ᵥ c t₀) + cInner (c t₀) (S t₀ *ᵥ c')) +
            cInner (c t₀) (H' *ᵥ c t₀) := by
              rw [hε_eq, hc'_H, hH_c']
              ring
      _ = (ε t₀ : ℂ) * (-cInner (c t₀) (S' *ᵥ c t₀)) + cInner (c t₀) (H' *ᵥ c t₀) := by
            rw [hsum_cancel]
      _ = cInner (c t₀) (H' *ᵥ c t₀) - (ε t₀ : ℂ) * cInner (c t₀) (S' *ᵥ c t₀) := by ring
  have h_hd : HasDerivAt (fun t => (ε t : ℂ))
      (cInner (c t₀) (H' *ᵥ c t₀) - (ε t₀ : ℂ) * cInner (c t₀) (S' *ᵥ c t₀)) t₀ := by
    rw [← h_hf]
    exact hasDerivAt_ofReal_comp hε_deriv
  set ψ := B *ᵥ c t₀
  set r := H_aug *ᵥ ψ - (ε t₀ : ℂ) • ψ
  set dψ_B := B' *ᵥ c t₀
  have hH'_eval :
      cInner (c t₀) (H' *ᵥ c t₀) =
        cInner dψ_B (H_aug *ᵥ ψ) + cInner ψ (H_aug' *ᵥ ψ) + cInner (H_aug *ᵥ ψ) dψ_B := by
    rw [hH'_decomp, Matrix.add_mulVec, Matrix.add_mulVec, cInner_add_right, cInner_add_right]
    have ht1 : cInner (c t₀) ((B'ᴴ * H_aug * B) *ᵥ c t₀) = cInner dψ_B (H_aug *ᵥ ψ) := by
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, cInner_mulVec_right,
        Matrix.conjTranspose_conjTranspose]
    have ht2 : cInner (c t₀) ((Bᴴ * H_aug' * B) *ᵥ c t₀) = cInner ψ (H_aug' *ᵥ ψ) := by
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, cInner_mulVec_right,
        Matrix.conjTranspose_conjTranspose]
    have ht3 : cInner (c t₀) ((Bᴴ * H_aug * B') *ᵥ c t₀) = cInner (H_aug *ᵥ ψ) dψ_B := by
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, cInner_mulVec_right,
        Matrix.conjTranspose_conjTranspose, cInner_mulVec_right, hH_aug_herm]
    rw [ht1, ht2, ht3]
  have hS'_eval :
      cInner (c t₀) (S' *ᵥ c t₀) = cInner dψ_B ψ + cInner ψ dψ_B := by
    rw [hS'_decomp, Matrix.add_mulVec, cInner_add_right]
    have hs1 : cInner (c t₀) ((B'ᴴ * B) *ᵥ c t₀) = cInner dψ_B ψ := by
      rw [← Matrix.mulVec_mulVec, cInner_mulVec_right, Matrix.conjTranspose_conjTranspose]
    have hs2 : cInner (c t₀) ((Bᴴ * B') *ᵥ c t₀) = cInner ψ dψ_B := by
      rw [← Matrix.mulVec_mulVec, cInner_mulVec_right, Matrix.conjTranspose_conjTranspose]
    rw [hs1, hs2]
  have hr_pair :
      cInner dψ_B r + cInner r dψ_B =
        (cInner dψ_B (H_aug *ᵥ ψ) - (ε t₀ : ℂ) * cInner dψ_B ψ) +
        (cInner (H_aug *ᵥ ψ) dψ_B - (ε t₀ : ℂ) * cInner ψ dψ_B) := by
    have h1 : cInner dψ_B r = cInner dψ_B (H_aug *ᵥ ψ) - (ε t₀ : ℂ) * cInner dψ_B ψ := by
      change cInner dψ_B (H_aug *ᵥ ψ - (ε t₀ : ℂ) • ψ) = _
      rw [cInner_sub_right, cInner_smul_right]
    have h2 : cInner r dψ_B = cInner (H_aug *ᵥ ψ) dψ_B - (ε t₀ : ℂ) * cInner ψ dψ_B := by
      change cInner (H_aug *ᵥ ψ - (ε t₀ : ℂ) • ψ) dψ_B = _
      rw [cInner_sub_left, cInner_smul_left, Complex.star_def, Complex.conj_ofReal]
    rw [h1, h2]
  have h_pulay :
      (ε' : ℂ) = cInner ψ (H_aug' *ᵥ ψ) + ((2 * (cInner dψ_B r).re : ℝ) : ℂ) := by
    rw [← cInner_add_swap dψ_B r, hr_pair, h_hf, hH'_eval, hS'_eval]
    ring
  exact ⟨h_hf, h_hd, h_pulay⟩

/-- **Theorem 13 (Full-Rank Pulay Orthonormalization-Derivative Cancellation)**:
When `X` is invertible (`X X_inv = I`) and the augmentation residual `r` satisfies the
Galerkin orthogonality condition `Qᴴ r = 0` (`Q = [ι_PW, ι_comp (Phi_tilde X)]`):
1. `chiᴴ r_comp = 0` and `Phi_tildeᴴ r_comp = 0`,
2. For EVERY derivative matrix `X'` (e.g., `∂(S_tilde^{-1/2} W_χ)`) and vector `d`:
   `⟨ι_comp (Phi_tilde X') d, r⟩ = 0`,
3. Hence the full complement Pulay term reduces identically to raw orbital derivatives on
   `d_raw = X d`: `⟨ι_comp ((Phi_tilde' X + Phi_tilde X') d), r⟩ = ⟨ι_comp (Phi_tilde' (X d)), r⟩`. -/
theorem full_rank_pulay_orth_derivative_cancellation {n_pw n_comp n_ao : ℕ}
    (Phi_tilde Phi_tilde' : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (X X_inv X' : Matrix (Fin n_ao) (Fin n_ao) ℂ)
    (r : Fin n_pw ⊕ Fin n_comp → ℂ)
    (hX_right : X * X_inv = 1)
    (h_galerkin : (mixedEmbed (n_pw := n_pw) (Phi_tilde * X))ᴴ *ᵥ r = 0) :
    let r_comp : Fin n_comp → ℂ := fun g => r (Sum.inr g)
    (Phi_tilde * X)ᴴ *ᵥ r_comp = 0 ∧
    Phi_tildeᴴ *ᵥ r_comp = 0 ∧
    (∀ d : Fin n_ao → ℂ,
      cInner (iotaComp n_pw n_comp *ᵥ ((Phi_tilde * X') *ᵥ d)) r = 0) ∧
    (∀ d : Fin n_ao → ℂ,
      cInner (iotaComp n_pw n_comp *ᵥ ((Phi_tilde' * X + Phi_tilde * X') *ᵥ d)) r =
        cInner (iotaComp n_pw n_comp *ᵥ (Phi_tilde' *ᵥ (X *ᵥ d))) r) := by
  dsimp only
  set r_comp : Fin n_comp → ℂ := fun g => r (Sum.inr g)
  have hchi_r : (Phi_tilde * X)ᴴ *ᵥ r_comp = 0 := by
    ext a
    have ha := congr_fun h_galerkin (Sum.inr a)
    simpa only [mixedEmbed, Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply,
      Fintype.sum_sum_type, Matrix.fromBlocks_apply₁₂, Matrix.fromBlocks_apply₂₂,
      Matrix.zero_apply, star_zero, zero_mul, Finset.sum_const_zero, zero_add,
      Pi.zero_apply] using ha
  have hX_adj_left : X_invᴴ * Xᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, hX_right, Matrix.conjTranspose_one]
  have hPhi_r : Phi_tildeᴴ *ᵥ r_comp = 0 := by
    have h1 : Xᴴ *ᵥ (Phi_tildeᴴ *ᵥ r_comp) = 0 := by
      rw [Matrix.mulVec_mulVec, ← Matrix.conjTranspose_mul]
      exact hchi_r
    calc
      Phi_tildeᴴ *ᵥ r_comp
        = (X_invᴴ * Xᴴ) *ᵥ (Phi_tildeᴴ *ᵥ r_comp) := by rw [hX_adj_left, Matrix.one_mulVec]
      _ = X_invᴴ *ᵥ (Xᴴ *ᵥ (Phi_tildeᴴ *ᵥ r_comp)) := by rw [← Matrix.mulVec_mulVec]
      _ = X_invᴴ *ᵥ 0 := by rw [h1]
      _ = 0 := by rw [Matrix.mulVec_zero]
  have hcancel : ∀ d : Fin n_ao → ℂ,
      cInner (iotaComp n_pw n_comp *ᵥ ((Phi_tilde * X') *ᵥ d)) r = 0 := by
    intro d
    calc
      cInner (iotaComp n_pw n_comp *ᵥ ((Phi_tilde * X') *ᵥ d)) r
        = cInner ((Phi_tilde * X') *ᵥ d) ((iotaComp n_pw n_comp)ᴴ *ᵥ r) :=
            cInner_mulVec_left (iotaComp n_pw n_comp) _ r
      _ = cInner (Phi_tilde *ᵥ (X' *ᵥ d)) r_comp := by
            rw [iotaComp_conjTranspose_mulVec, Matrix.mulVec_mulVec]
      _ = cInner (X' *ᵥ d) (Phi_tildeᴴ *ᵥ r_comp) :=
            cInner_mulVec_left Phi_tilde _ r_comp
      _ = cInner (X' *ᵥ d) 0 := by rw [hPhi_r]
      _ = 0 := cInner_zero_right _
  refine ⟨hchi_r, hPhi_r, hcancel, ?_⟩
  intro d
  rw [Matrix.add_mulVec, Matrix.mulVec_add, cInner_add_left, hcancel d, add_zero,
    ← Matrix.mulVec_mulVec]

/-- **Theorem 14 (Truncated-Basis Kato / Daleckii–Krein Identity & Nullspace Vanishing)**:
Along a smooth (`HasDerivAt`) eigenbranch `S(λ) v_a(λ) = λ_a(λ) v_a(λ)` of Hermitian `S(λ₀)`,
for any orthogonal eigenvector `v_b` (`S(λ₀) v_b = λ_b v_b`, `⟨v_b, v_a(λ₀)⟩ = 0`):
1. **Exact Kato / Daleckii–Krein off-diagonal identity**:
   `(λ_a - λ_b) ⟨v_b, v_a'⟩ = ⟨v_b, S' v_a⟩`,
2. **Explicit divided-difference form** when `λ_a ≠ λ_b`:
   `⟨v_b, v_a'⟩ = ⟨v_b, S' v_a⟩ / (λ_a - λ_b)`,
3. **Nullspace vanishing corollary**: if `S(λ₀) = Phi_tildeᴴ Phi_tilde` and `λ_b = 0`,
   then `Phi_tilde v_b = 0` and `⟨Phi_tilde v_b, r⟩ = 0` for every residual `r`, certifying
   that exact null modes contribute identically zero to `ΔF^{Pulay,trunc}`. -/
theorem truncated_pulay_daleckii_krein_correction {m n_comp : ℕ}
    (S : ℝ → Matrix (Fin m) (Fin m) ℂ) (S' : Matrix (Fin m) (Fin m) ℂ)
    (v_a : ℝ → Fin m → ℂ) (v_a' v_b : Fin m → ℂ)
    (lam_a : ℝ → ℝ) (lam_a' lam_b t₀ : ℝ)
    (hS_deriv : ∀ i j, HasDerivAt (fun t => S t i j) (S' i j) t₀)
    (hva_deriv : ∀ i, HasDerivAt (fun t => v_a t i) (v_a' i) t₀)
    (hlam_deriv : HasDerivAt lam_a lam_a' t₀)
    (hS_herm : (S t₀)ᴴ = S t₀)
    (h_eig_a : ∀ t, S t *ᵥ v_a t = (lam_a t : ℂ) • v_a t)
    (h_eig_b : S t₀ *ᵥ v_b = (lam_b : ℂ) • v_b)
    (h_orth : cInner v_b (v_a t₀) = 0) :
    ((lam_a t₀ - lam_b : ℝ) : ℂ) * cInner v_b v_a' = cInner v_b (S' *ᵥ v_a t₀) ∧
    (lam_a t₀ ≠ lam_b →
      cInner v_b v_a' = cInner v_b (S' *ᵥ v_a t₀) / ((lam_a t₀ - lam_b : ℝ) : ℂ)) ∧
    (∀ (Phi_tilde : Matrix (Fin n_comp) (Fin m) ℂ) (r : Fin n_comp → ℂ),
      S t₀ = Phi_tildeᴴ * Phi_tilde → lam_b = 0 →
      Phi_tilde *ᵥ v_b = 0 ∧ cInner (Phi_tilde *ᵥ v_b) r = 0) := by
  have hd_lhs :
      HasDerivAt (fun t => cInner v_b (S t *ᵥ v_a t))
        (cInner v_b (S' *ᵥ v_a t₀) + cInner v_b (S t₀ *ᵥ v_a')) t₀ := by
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin m)),
        HasDerivAt (fun t => star (v_b i) * (S t *ᵥ v_a t) i)
          (star (v_b i) * ((S' *ᵥ v_a t₀) i + (S t₀ *ᵥ v_a') i)) t₀ := by
      intro i _
      have hrow_term : ∀ j ∈ (Finset.univ : Finset (Fin m)),
          HasDerivAt (fun t => S t i j * v_a t j)
            (S' i j * v_a t₀ j + S t₀ i j * v_a' j) t₀ := by
        intro j _
        exact (hS_deriv i j).mul (hva_deriv j)
      have hrow : HasDerivAt (fun t => (S t *ᵥ v_a t) i)
          ((S' *ᵥ v_a t₀) i + (S t₀ *ᵥ v_a') i) t₀ := by
        have hsum := HasDerivAt.fun_sum hrow_term
        have hderiv :
            (∑ j : Fin m, (S' i j * v_a t₀ j + S t₀ i j * v_a' j)) =
              (S' *ᵥ v_a t₀) i + (S t₀ *ᵥ v_a') i := by
          rw [Finset.sum_add_distrib]
          rfl
        rw [← hderiv]
        exact hsum
      exact hrow.const_mul (star (v_b i))
    have htot := HasDerivAt.fun_sum hterm
    have hderiv :
        (∑ i : Fin m, star (v_b i) * ((S' *ᵥ v_a t₀) i + (S t₀ *ᵥ v_a') i)) =
          cInner v_b (S' *ᵥ v_a t₀) + cInner v_b (S t₀ *ᵥ v_a') := by
      unfold cInner
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [← hderiv]
    exact htot
  have hd_inner : HasDerivAt (fun t => cInner v_b (v_a t)) (cInner v_b v_a') t₀ := by
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin m)),
        HasDerivAt (fun t => star (v_b i) * v_a t i) (star (v_b i) * v_a' i) t₀ := by
      intro i _
      exact (hva_deriv i).const_mul (star (v_b i))
    exact HasDerivAt.fun_sum hterm
  have hd_rhs :
      HasDerivAt (fun t => (lam_a t : ℂ) * cInner v_b (v_a t))
        ((lam_a' : ℂ) * cInner v_b (v_a t₀) + (lam_a t₀ : ℂ) * cInner v_b v_a') t₀ :=
    (hasDerivAt_ofReal_comp hlam_deriv).mul hd_inner
  have hfun_eq :
      (fun t => cInner v_b (S t *ᵥ v_a t)) = fun t => (lam_a t : ℂ) * cInner v_b (v_a t) := by
    funext t
    rw [h_eig_a t, cInner_smul_right]
  rw [hfun_eq] at hd_lhs
  have hderiv_eq :
      (lam_a' : ℂ) * cInner v_b (v_a t₀) + (lam_a t₀ : ℂ) * cInner v_b v_a' =
        cInner v_b (S' *ᵥ v_a t₀) + cInner v_b (S t₀ *ᵥ v_a') :=
    hd_rhs.unique hd_lhs
  have hSb : cInner v_b (S t₀ *ᵥ v_a') = (lam_b : ℂ) * cInner v_b v_a' := by
    calc
      cInner v_b (S t₀ *ᵥ v_a')
        = cInner ((S t₀)ᴴ *ᵥ v_b) v_a' := cInner_mulVec_right (S t₀) v_b v_a'
      _ = cInner (S t₀ *ᵥ v_b) v_a' := by rw [hS_herm]
      _ = cInner ((lam_b : ℂ) • v_b) v_a' := by rw [h_eig_b]
      _ = star (lam_b : ℂ) * cInner v_b v_a' := cInner_smul_left _ _ _
      _ = (lam_b : ℂ) * cInner v_b v_a' := by rw [Complex.star_def, Complex.conj_ofReal]
  have hdk : ((lam_a t₀ - lam_b : ℝ) : ℂ) * cInner v_b v_a' = cInner v_b (S' *ᵥ v_a t₀) := by
    rw [h_orth, mul_zero, zero_add, hSb] at hderiv_eq
    rw [Complex.ofReal_sub]
    linear_combination hderiv_eq
  refine ⟨hdk, ?_, ?_⟩
  · intro hne
    have hne_c : ((lam_a t₀ - lam_b : ℝ) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (sub_ne_zero.mpr hne)
    rw [← hdk, mul_div_cancel_left₀ _ hne_c]
  · intro Phi_tilde r hgram hlam0
    have hquad0 : cInner v_b ((Phi_tildeᴴ * Phi_tilde) *ᵥ v_b) = 0 := by
      rw [← hgram, h_eig_b, hlam0, Complex.ofReal_zero, zero_smul, cInner_zero_right]
    have hnull : Phi_tilde *ᵥ v_b = 0 :=
      ((gram_hermitian_posSemidef Phi_tilde).2.2.2.1 v_b).mp hquad0
    exact ⟨hnull, by rw [hnull, cInner_zero_left]⟩

private theorem ofReal_conj_mul_im (d : ℝ) (z : ℂ) :
    (star (d : ℂ) * z).im = d * z.im := by
  simp

private theorem gamma_pair_im (g : ℝ) (φ r : ℂ) :
    ((g : ℂ) * star φ * r).im + (((-g : ℝ) : ℂ) * star (star φ) * star r).im =
      2 * (g * (star φ * r).im) := by
  simp only [Complex.star_def, Complex.ofReal_neg, Complex.mul_im, Complex.mul_re,
    Complex.ofReal_re, Complex.ofReal_im, Complex.conj_re, Complex.conj_im,
    Complex.neg_re, Complex.neg_im]
  ring

private theorem orc_sqrt2_im (φ r : ℂ) :
    (Real.sqrt 2 * φ.re) * (Real.sqrt 2 * r.im) -
      (Real.sqrt 2 * φ.im) * (Real.sqrt 2 * r.re) =
      2 * (star φ * r).im := by
  have hsq2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  simp only [Complex.star_def, Complex.mul_im, Complex.conj_re, Complex.conj_im]
  have h :
      Real.sqrt 2 * φ.re * (Real.sqrt 2 * r.im) -
        Real.sqrt 2 * φ.im * (Real.sqrt 2 * r.re) =
      (Real.sqrt 2 * Real.sqrt 2) * (φ.re * r.im + -φ.im * r.re) := by ring
  rw [h, hsq2]

/-- **Theorem 15 (Gamma-Point ORC Half-Shell Pulay Exact Equivalence)**:
At the `Γ`-point (`k = 0`), under time-reversal conjugate symmetry
`Phi_tilde(-G) = star (Phi_tilde(G))`, `r(-G) = star (r(G))`, and real Gamma AO coefficients
`d_raw μ = (d_real μ : ℂ)`, the full-shell complex Pulay force equals identically:
1. The half-shell `4 * Im` formula `4 * ∑_{μ ∈ I} d_real μ * ∑_p G_p * Im(Phi_pos^* r_pos)`,
2. The normalized `√2` Gamma-ORC real formula
   `2 * ∑_{μ ∈ I} d_real μ * ∑_p G_p * (phi_c * r_s - phi_s * r_c)`,
3. Any `G = 0` mode contributes identically zero. -/
theorem gamma_orc_pulay_exact_equivalence {n_pos n_ao n_atoms : ℕ}
    (atomOf : Fin n_ao → Fin n_atoms) (I : Fin n_atoms)
    (g_pos : Fin n_pos → ℝ)
    (phi_pos : Matrix (Fin n_pos) (Fin n_ao) ℂ)
    (r_pos : Fin n_pos → ℂ)
    (d_real : Fin n_ao → ℝ) :
    let g_full : Fin n_pos ⊕ Fin n_pos → ℝ := Sum.elim g_pos (fun p => -g_pos p)
    let phi_full : Matrix (Fin n_pos ⊕ Fin n_pos) (Fin n_ao) ℂ :=
      Matrix.of fun k μ =>
        match k with
        | Sum.inl p => phi_pos p μ
        | Sum.inr p => star (phi_pos p μ)
    let r_full : Fin n_pos ⊕ Fin n_pos → ℂ := Sum.elim r_pos (fun p => star (r_pos p))
    let d_full : Fin n_ao → ℂ := fun μ => (d_real μ : ℂ)
    let phi_c : Fin n_pos → Fin n_ao → ℝ := fun p μ => Real.sqrt 2 * (phi_pos p μ).re
    let phi_s : Fin n_pos → Fin n_ao → ℝ := fun p μ => Real.sqrt 2 * (phi_pos p μ).im
    let r_c : Fin n_pos → ℝ := fun p => Real.sqrt 2 * (r_pos p).re
    let r_s : Fin n_pos → ℝ := fun p => Real.sqrt 2 * (r_pos p).im
    2 * (∑ μ : Fin n_ao,
      if atomOf μ = I then
        star (d_full μ) *
          ∑ k : Fin n_pos ⊕ Fin n_pos, (g_full k : ℂ) * star (phi_full k μ) * r_full k
      else 0).im =
      4 * ∑ μ : Fin n_ao,
        (if atomOf μ = I then
          d_real μ * ∑ p : Fin n_pos, g_pos p * (star (phi_pos p μ) * r_pos p).im
        else (0 : ℝ)) ∧
    4 * ∑ μ : Fin n_ao,
        (if atomOf μ = I then
          d_real μ * ∑ p : Fin n_pos, g_pos p * (star (phi_pos p μ) * r_pos p).im
        else (0 : ℝ)) =
      2 * ∑ μ : Fin n_ao,
        (if atomOf μ = I then
          d_real μ * ∑ p : Fin n_pos, g_pos p * (phi_c p μ * r_s p - phi_s p μ * r_c p)
        else (0 : ℝ)) ∧
    (∀ (phi0 r0 : ℂ), ((0 : ℝ) : ℂ) * star phi0 * r0 = 0) := by
  dsimp only
  have h1 :
      2 * (∑ μ : Fin n_ao,
        if atomOf μ = I then
          star (d_real μ : ℂ) *
            ∑ k : Fin n_pos ⊕ Fin n_pos,
              ((Sum.elim g_pos (fun p => -g_pos p) k : ℝ) : ℂ) *
                star ((Matrix.of fun k μ =>
                  match k with
                  | Sum.inl p => phi_pos p μ
                  | Sum.inr p => star (phi_pos p μ)) k μ) *
                Sum.elim r_pos (fun p => star (r_pos p)) k
        else (0 : ℂ)).im =
      4 * ∑ μ : Fin n_ao,
        (if atomOf μ = I then
          d_real μ * ∑ p : Fin n_pos, g_pos p * (star (phi_pos p μ) * r_pos p).im
        else (0 : ℝ)) := by
    rw [complex_sum_im, Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro μ _
    by_cases hμ : atomOf μ = I
    · simp only [hμ, ite_true]
      rw [ofReal_conj_mul_im, Fintype.sum_sum_type]
      simp only [Sum.elim_inl, Sum.elim_inr, Matrix.of_apply]
      rw [Complex.add_im, complex_sum_im, complex_sum_im, ← Finset.sum_add_distrib]
      have hpair :
          (∑ p : Fin n_pos,
            (((g_pos p : ℂ) * star (phi_pos p μ) * r_pos p).im +
              (((-g_pos p : ℝ) : ℂ) * star (star (phi_pos p μ)) * star (r_pos p)).im)) =
          2 * ∑ p : Fin n_pos, g_pos p * (star (phi_pos p μ) * r_pos p).im := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro p _
        exact gamma_pair_im (g_pos p) (phi_pos p μ) (r_pos p)
      rw [hpair]
      ring
    · simp [hμ]
  have h2 :
      4 * ∑ μ : Fin n_ao,
          (if atomOf μ = I then
            d_real μ * ∑ p : Fin n_pos, g_pos p * (star (phi_pos p μ) * r_pos p).im
          else (0 : ℝ)) =
        2 * ∑ μ : Fin n_ao,
          (if atomOf μ = I then
            d_real μ *
              ∑ p : Fin n_pos,
                g_pos p *
                  (Real.sqrt 2 * (phi_pos p μ).re * (Real.sqrt 2 * (r_pos p).im) -
                    Real.sqrt 2 * (phi_pos p μ).im * (Real.sqrt 2 * (r_pos p).re))
          else (0 : ℝ)) := by
    rw [Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro μ _
    by_cases hμ : atomOf μ = I
    · simp only [hμ, ite_true]
      have hinner :
          (∑ p : Fin n_pos,
            g_pos p *
              (Real.sqrt 2 * (phi_pos p μ).re * (Real.sqrt 2 * (r_pos p).im) -
                Real.sqrt 2 * (phi_pos p μ).im * (Real.sqrt 2 * (r_pos p).re))) =
          2 * ∑ p : Fin n_pos, g_pos p * (star (phi_pos p μ) * r_pos p).im := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro p _
        rw [orc_sqrt2_im (phi_pos p μ) (r_pos p)]
        ring
      rw [hinner]
      ring
    · simp [hμ]
  exact ⟨h1, h2, fun phi0 r0 => by simp⟩

/-- Unit-modulus translation phase factor `e^{-i θ} = cos θ - i sin θ`. -/
noncomputable def phaseFactor (θ : ℝ) : ℂ :=
  ⟨Real.cos θ, -Real.sin θ⟩

private theorem phaseFactor_conj_mul (θ : ℝ) :
    star (phaseFactor θ) * phaseFactor θ = 1 := by
  apply Complex.ext
  · simp only [phaseFactor, Complex.star_def, Complex.mul_re, Complex.conj_re,
      Complex.conj_im, Complex.one_re]
    have h := Real.cos_sq_add_sin_sq θ
    nlinarith
  · simp [phaseFactor]
    ring

private theorem phaseFactor_mul_conj (θ : ℝ) :
    phaseFactor θ * star (phaseFactor θ) = 1 := by
  rw [mul_comm]
  exact phaseFactor_conj_mul θ

/-- **Theorem 16 (Rigid Translation Unitary Invariance & Exact Newton's Third Law)**:
Under any rigid shift `R_I ↦ R_I + a`, reciprocal-space phases `U_pw = diag(e^{-i(k+G)·a})`,
`U_comp = diag(e^{-i(k+G)·a})`, `U_aug = blkdiag(U_pw, U_comp)` act unitarily:
1. `U_pw`, `U_comp`, `U_aug`, and `W = blkdiag(U_pw, I)` are all unitary,
2. **Exact Gram invariance**: `(U_comp Phi_tilde)ᴴ (U_comp Phi_tilde) = Phi_tildeᴴ Phi_tilde`,
3. **Exact Hamiltonian unitary equivalence**: for `chi_shift = U_comp chi` and
   `H_aug_shift = U_aug H_aug U_augᴴ`, `Q_shift = U_aug Q Wᴴ` and
   `H_mixed_shift = W H_mixed Wᴴ`, preserving every eigenvalue and Rayleigh expectation value,
4. **Exact Newton's third law**: for any translationally invariant total energy `E` whose
   uniform-shift derivative equals `-∑_I (F_HF I + F_Pulay I)`,
   `∑ I, (F_HF I + F_Pulay I) = 0`,
5. **Exact microscopic Pulay atom-sum collapse** across all atoms `I : Fin n_atoms`. -/
theorem mixed_basis_translational_invariance_and_newton_third_law
    {n_pw n_comp n_ao n_eff n_atoms : ℕ}
    (theta_pw : Fin n_pw → ℝ)
    (theta_comp : Fin n_comp → ℝ)
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ)
    (H_aug : Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (E : (Fin n_atoms → ℝ) → ℝ)
    (R F_HF F_Pulay : Fin n_atoms → ℝ)
    (h_trans_inv : ∀ t : ℝ, E (fun I => R I + t) = E R)
    (h_force_deriv :
      HasDerivAt (fun t : ℝ => E (fun I => R I + t))
        (-(∑ I : Fin n_atoms, (F_HF I + F_Pulay I))) 0)
    (atomOf : Fin n_ao → Fin n_atoms)
    (kG : Fin n_comp → ℝ)
    (d_raw : Fin n_ao → ℂ) (r : Fin n_comp → ℂ) :
    let U_pw : Matrix (Fin n_pw) (Fin n_pw) ℂ :=
      Matrix.diagonal (fun g => phaseFactor (theta_pw g))
    let U_comp : Matrix (Fin n_comp) (Fin n_comp) ℂ :=
      Matrix.diagonal (fun g => phaseFactor (theta_comp g))
    let U_aug := Matrix.fromBlocks U_pw 0 0 U_comp
    let W := Matrix.fromBlocks U_pw 0 0 (1 : Matrix (Fin n_eff) (Fin n_eff) ℂ)
    let Q := mixedEmbed (n_pw := n_pw) chi
    let Q_shift := mixedEmbed (n_pw := n_pw) (U_comp * chi)
    let H_mixed := Qᴴ * H_aug * Q
    let H_mixed_shift := Q_shiftᴴ * (U_aug * H_aug * U_augᴴ) * Q_shift
    U_augᴴ * U_aug = 1 ∧
    Wᴴ * W = 1 ∧
    (U_comp * Phi_tilde)ᴴ * (U_comp * Phi_tilde) = Phi_tildeᴴ * Phi_tilde ∧
    Q_shift = U_aug * Q * Wᴴ ∧
    H_mixed_shift = W * H_mixed * Wᴴ ∧
    (∀ (u : Fin n_pw ⊕ Fin n_eff → ℂ) (ε : ℂ),
      cInner (W *ᵥ u) (H_mixed_shift *ᵥ (W *ᵥ u)) = cInner u (H_mixed *ᵥ u) ∧
      (H_mixed *ᵥ u = ε • u ↔ H_mixed_shift *ᵥ (W *ᵥ u) = ε • (W *ᵥ u))) ∧
    (∑ I : Fin n_atoms, (F_HF I + F_Pulay I)) = 0 ∧
    (∑ I : Fin n_atoms, pulayForceSingle atomOf I kG Phi_tilde d_raw r) =
      2 * (∑ μ : Fin n_ao,
        star (d_raw μ) * ∑ g : Fin n_comp, (kG g : ℂ) * star (Phi_tilde g μ) * r g).im := by
  dsimp only
  set U_pw : Matrix (Fin n_pw) (Fin n_pw) ℂ :=
    Matrix.diagonal (fun g => phaseFactor (theta_pw g))
  set U_comp : Matrix (Fin n_comp) (Fin n_comp) ℂ :=
    Matrix.diagonal (fun g => phaseFactor (theta_comp g))
  set U_aug := Matrix.fromBlocks U_pw 0 0 U_comp
  set W := Matrix.fromBlocks U_pw 0 0 (1 : Matrix (Fin n_eff) (Fin n_eff) ℂ)
  set Q := mixedEmbed (n_pw := n_pw) chi
  set Q_shift := mixedEmbed (n_pw := n_pw) (U_comp * chi)
  set H_mixed := Qᴴ * H_aug * Q
  set H_mixed_shift := Q_shiftᴴ * (U_aug * H_aug * U_augᴴ) * Q_shift
  have hUpw_l : U_pwᴴ * U_pw = 1 := by
    change (Matrix.diagonal _)ᴴ * Matrix.diagonal _ = 1
    rw [diag_conjTranspose, diag_mul_diag, ← diag_one]
    congr 1
    funext g
    exact phaseFactor_conj_mul (theta_pw g)
  have hUpw_r : U_pw * U_pwᴴ = 1 := by
    change Matrix.diagonal _ * (Matrix.diagonal _)ᴴ = 1
    rw [diag_conjTranspose, diag_mul_diag, ← diag_one]
    congr 1
    funext g
    exact phaseFactor_mul_conj (theta_pw g)
  have hUcomp_l : U_compᴴ * U_comp = 1 := by
    change (Matrix.diagonal _)ᴴ * Matrix.diagonal _ = 1
    rw [diag_conjTranspose, diag_mul_diag, ← diag_one]
    congr 1
    funext g
    exact phaseFactor_conj_mul (theta_comp g)
  have hUaug_l : U_augᴴ * U_aug = 1 := by
    change (Matrix.fromBlocks U_pw 0 0 U_comp)ᴴ * Matrix.fromBlocks U_pw 0 0 U_comp = 1
    rw [fromBlocks_diag_conjTranspose, fromBlocks_diag_mul, hUpw_l, hUcomp_l, fromBlocks_one_one]
  have hW_l : Wᴴ * W = 1 := by
    change (Matrix.fromBlocks U_pw 0 0 (1 : Matrix (Fin n_eff) (Fin n_eff) ℂ))ᴴ *
        Matrix.fromBlocks U_pw 0 0 1 = 1
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      hUpw_l, Matrix.one_mul, fromBlocks_one_one]
  have hGram : (U_comp * Phi_tilde)ᴴ * (U_comp * Phi_tilde) = Phi_tildeᴴ * Phi_tilde := by
    calc
      (U_comp * Phi_tilde)ᴴ * (U_comp * Phi_tilde)
        = Phi_tildeᴴ * (U_compᴴ * U_comp) * Phi_tilde := by
            rw [Matrix.conjTranspose_mul]
            simp only [Matrix.mul_assoc]
      _ = Phi_tildeᴴ * Phi_tilde := by rw [hUcomp_l, Matrix.mul_one]
  have hQ_cov : Q_shift = U_aug * Q * Wᴴ := by
    change Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 (U_comp * chi) =
      Matrix.fromBlocks U_pw 0 0 U_comp *
        Matrix.fromBlocks (1 : Matrix (Fin n_pw) (Fin n_pw) ℂ) 0 0 chi *
        (Matrix.fromBlocks U_pw 0 0 (1 : Matrix (Fin n_eff) (Fin n_eff) ℂ))ᴴ
    rw [fromBlocks_diag_conjTranspose, Matrix.conjTranspose_one, fromBlocks_diag_mul,
      fromBlocks_diag_mul]
    simp only [Matrix.mul_one, hUpw_r]
  have hH_eq : H_mixed_shift = W * H_mixed * Wᴴ := by
    calc
      H_mixed_shift
        = (U_aug * Q * Wᴴ)ᴴ * (U_aug * H_aug * U_augᴴ) * (U_aug * Q * Wᴴ) := by
            rw [← hQ_cov]
      _ = W * Qᴴ * (U_augᴴ * U_aug) * H_aug * (U_augᴴ * U_aug) * Q * Wᴴ := by
            rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
              Matrix.conjTranspose_conjTranspose]
            simp only [Matrix.mul_assoc]
      _ = W * (Qᴴ * H_aug * Q) * Wᴴ := by
            rw [hUaug_l]
            simp only [Matrix.mul_one, Matrix.one_mul, Matrix.mul_assoc]
  have hspec : ∀ (u : Fin n_pw ⊕ Fin n_eff → ℂ) (ε : ℂ),
      cInner (W *ᵥ u) (H_mixed_shift *ᵥ (W *ᵥ u)) = cInner u (H_mixed *ᵥ u) ∧
      (H_mixed *ᵥ u = ε • u ↔ H_mixed_shift *ᵥ (W *ᵥ u) = ε • (W *ᵥ u)) := by
    intro u ε
    have hact : H_mixed_shift *ᵥ (W *ᵥ u) = W *ᵥ (H_mixed *ᵥ u) := by
      calc
        H_mixed_shift *ᵥ (W *ᵥ u)
          = (W * H_mixed * Wᴴ) *ᵥ (W *ᵥ u) := by rw [hH_eq]
        _ = W *ᵥ (H_mixed *ᵥ ((Wᴴ * W) *ᵥ u)) := by
              simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = W *ᵥ (H_mixed *ᵥ u) := by rw [hW_l, Matrix.one_mulVec]
    constructor
    · rw [hact, cInner_mulVec_left, Matrix.mulVec_mulVec, hW_l, Matrix.one_mulVec]
    · constructor
      · intro h
        rw [hact, h, Matrix.mulVec_smul]
      · intro h
        rw [hact] at h
        calc
          H_mixed *ᵥ u
            = (Wᴴ * W) *ᵥ (H_mixed *ᵥ u) := by rw [hW_l, Matrix.one_mulVec]
          _ = Wᴴ *ᵥ (W *ᵥ (H_mixed *ᵥ u)) := by rw [← Matrix.mulVec_mulVec]
          _ = Wᴴ *ᵥ (ε • (W *ᵥ u)) := by rw [h]
          _ = ε • ((Wᴴ * W) *ᵥ u) := by rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec]
          _ = ε • u := by rw [hW_l, Matrix.one_mulVec]
  have hnewton : (∑ I : Fin n_atoms, (F_HF I + F_Pulay I)) = 0 := by
    have hconst : (fun t : ℝ => E (fun I => R I + t)) = fun _ => E R := by
      funext t
      exact h_trans_inv t
    rw [hconst] at h_force_deriv
    have h0 : -(∑ I : Fin n_atoms, (F_HF I + F_Pulay I)) = 0 :=
      h_force_deriv.unique (hasDerivAt_const 0 (E R))
    linarith
  have hpulay_sum :
      (∑ I : Fin n_atoms, pulayForceSingle atomOf I kG Phi_tilde d_raw r) =
        2 * (∑ μ : Fin n_ao,
          star (d_raw μ) * ∑ g : Fin n_comp, (kG g : ℂ) * star (Phi_tilde g μ) * r g).im := by
    unfold pulayForceSingle
    rw [← Finset.mul_sum]
    congr 1
    rw [← complex_sum_im]
    congr 1
    calc
      (∑ I : Fin n_atoms, ∑ μ : Fin n_ao,
          if atomOf μ = I then
            star (d_raw μ) * ∑ g : Fin n_comp, (kG g : ℂ) * star (Phi_tilde g μ) * r g
          else (0 : ℂ))
        = ∑ μ : Fin n_ao, ∑ I : Fin n_atoms,
            if atomOf μ = I then
              star (d_raw μ) * ∑ g : Fin n_comp, (kG g : ℂ) * star (Phi_tilde g μ) * r g
            else (0 : ℂ) := Finset.sum_comm
      _ = ∑ μ : Fin n_ao,
            star (d_raw μ) * ∑ g : Fin n_comp, (kG g : ℂ) * star (Phi_tilde g μ) * r g := by
            apply Finset.sum_congr rfl
            intro μ _
            rw [Finset.sum_eq_single (atomOf μ)]
            · simp
            · intro I _ hI
              simp [Ne.symm hI]
            · intro hmem
              exact absurd (Finset.mem_univ (atomOf μ)) hmem
  exact ⟨hUaug_l, hW_l, hGram, hQ_cov, hH_eq, hspec, hnewton, hpulay_sum⟩

private theorem smul_mulVec_eq {α β : Type*} [Fintype β]
    (c : ℂ) (M : Matrix α β ℂ) (v : β → ℂ) :
    (c • M) *ᵥ v = c • (M *ᵥ v) := by
  funext i
  simp only [Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  change (c * M i j) * v j = c * (M i j * v j)
  ring

/-- Uniform volume-prefactor derivative cancellation in frozen-Miller Pulay stress (S5):
under strain `A(ε) = (I + ε) A`, the raw AO complement derivative splits as
`∂Φ̃/∂ε_{αβ} = (-1/2 δ_{αβ}) Φ̃ - diag(q_α) D^β`. For any uniform scalar factor `c : ℂ`:
1. In the raw Pulay inner product, if `χ = Φ̃ X` satisfies the Ritz residual orthogonality
   `χᴴ r = 0`, then `⟨(c • Φ̃)(X d), r⟩ = 0`.
2. In the Daleckii–Krein truncation correction, for any orthogonal Gram eigenvectors
   `v_a, v_b` (`⟨v_a, v_b⟩ = 0`) with `S v_b = λ_b v_b`, the uniform Gram scaling
   `((c + star c) • S)` has zero off-diagonal matrix element `⟨v_a, ((c + star c) • S) v_b⟩ = 0`. -/
theorem volume_scaling_pulay_stress_cancellation
    {n_comp n_ao n_eff : ℕ}
    (Phi_tilde : Matrix (Fin n_comp) (Fin n_ao) ℂ)
    (X : Matrix (Fin n_ao) (Fin n_eff) ℂ)
    (d : Fin n_eff → ℂ)
    (r : Fin n_comp → ℂ)
    (c : ℂ)
    (h_res : (Phi_tilde * X)ᴴ *ᵥ r = 0)
    (v_a v_b : Fin n_ao → ℂ)
    (lam_b : ℂ)
    (h_eig_b : (Phi_tildeᴴ * Phi_tilde) *ᵥ v_b = lam_b • v_b)
    (h_orth : cInner v_a v_b = 0) :
    cInner ((c • Phi_tilde) *ᵥ (X *ᵥ d)) r = 0 ∧
    cInner v_a (((c + star c) • (Phi_tildeᴴ * Phi_tilde)) *ᵥ v_b) = 0 := by
  constructor
  · rw [smul_mulVec_eq, cInner_smul_left, Matrix.mulVec_mulVec, cInner_mulVec_left,
      h_res, cInner_zero_right, mul_zero]
  · rw [smul_mulVec_eq, h_eig_b, cInner_smul_right, cInner_smul_right, h_orth,
      mul_zero, mul_zero]

/-!
## Proof Axiom Cleanliness Audit
-/

#print axioms complement_projector_idempotent_and_orthogonal
#print axioms mixed_span_orthogonal_decomposition
#print axioms gram_hermitian_posSemidef
#print axioms canonical_orthonormalization_isometry
#print axioms mixed_embedding_isometry_and_hermiticity
#print axioms orthonormal_vs_raw_generalized_eigenproblem_equiv
#print axioms rayleigh_quotient_nested_monotonicity
#print axioms band_sum_variational_monotonicity
#print axioms ao_enrichment_monotonicity
#print axioms zero_ao_exact_reduction
#print axioms complete_complement_exact_aug_limit
#print axioms generalized_hf_pulay_hasDerivAt
#print axioms full_rank_pulay_orth_derivative_cancellation
#print axioms truncated_pulay_daleckii_krein_correction
#print axioms gamma_orc_pulay_exact_equivalence
#print axioms mixed_basis_translational_invariance_and_newton_third_law
#print axioms volume_scaling_pulay_stress_cancellation

end BaandiMath.MixedBasis
