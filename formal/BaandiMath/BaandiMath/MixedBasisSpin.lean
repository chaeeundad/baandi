import BaandiMath.MixedBasis

/-!
PW+AO fixed-spin qualification (ported from PR #122, originally authored by Codex;
adapted to current `main` by gemini-ux).

Mathematical assumptions and Rust correspondence:
- **Assumptions**: Exact real (`ℝ`) and complex (`ℂ`) arithmetic; finite-dimensional
  complement basis `chi : Matrix (Fin n_comp) (Fin n_eff) ℂ` satisfying exact column
  orthonormality `chiᴴ * chi = 1`; exact self-adjoint channel Hamiltonians `(H s)ᴴ = H s`
  for `s : Fin 2`; strictly positive volume element `dv > 0` on a finite uniform grid
  `Fin n`.
- **Rust correspondence**:
  - `MixedBasis.mixedEmbed chi` corresponds to `MixedBasisSpace` (`[I_PW, 0; 0, chi]`)
    shared across both spin channels in `crates/dft-engine/src/mixed_basis/spin.rs`.
  - `channelResidualSquared dv up down` corresponds to the squared channel density
    residual in `mixed_basis::spin::channel_residual`.
  - `cancelling_errors_remain_visible` is the exact algebraic counterpart to the
    adversarial Rust test `channel_certificate_detects_cancelling_spin_errors`.
- **Out of scope of Lean (verified numerically in Rust)**: IEEE-754 floating-point
  rounding, FFT aliasing/normalization, Davidson/dense eigensolver convergence,
  SCF Pulay mixing stability, MPI reductions, and real-material accuracy.
-/
namespace BaandiMath.MixedBasisSpin
open Matrix

/-- A common retained spatial embedding preserves each channel norm and
    produces a self-adjoint projected Hamiltonian in each channel. -/
theorem shared_embedding_channel_contract {n_pw n_comp n_eff : ℕ}
    (chi : Matrix (Fin n_comp) (Fin n_eff) ℂ)
    (H : Fin 2 → Matrix (Fin n_pw ⊕ Fin n_comp) (Fin n_pw ⊕ Fin n_comp) ℂ)
    (hchi : chiᴴ * chi = 1) (hH : ∀ s, (H s)ᴴ = H s) :
    let Q := MixedBasis.mixedEmbed (n_pw := n_pw) chi
    ∀ s, (Qᴴ * H s * Q)ᴴ = Qᴴ * H s * Q ∧
      ∀ u : Fin n_pw ⊕ Fin n_eff → ℂ,
        (MixedBasis.cInner (Q *ᵥ u) (Q *ᵥ u)).re = (MixedBasis.cInner u u).re := by
  dsimp only
  intro s
  have h := MixedBasis.mixed_embedding_isometry_and_hermiticity chi (H s) hchi (hH s)
  exact ⟨h.2.2.2.1, h.2.2.1⟩

def channelResidualSquared {n : ℕ} (dv : ℝ) (up down : Fin n → ℝ) : ℝ :=
  dv * ((∑ i, (up i)^2) + ∑ i, (down i)^2)

/-- The channel certificate vanishes exactly when both channel errors vanish;
    total-density cancellation cannot satisfy this certificate. -/
theorem channel_residual_zero_iff {n : ℕ} (dv : ℝ) (hdv : 0 < dv)
    (up down : Fin n → ℝ) :
    channelResidualSquared dv up down = 0 ↔ ∀ i, up i = 0 ∧ down i = 0 := by
  constructor
  · intro hz i
    have hu : 0 ≤ ∑ j, (up j)^2 := Finset.sum_nonneg (fun j _ => sq_nonneg (up j))
    have hd : 0 ≤ ∑ j, (down j)^2 := Finset.sum_nonneg (fun j _ => sq_nonneg (down j))
    have hs : (∑ j, (up j)^2) + ∑ j, (down j)^2 = 0 :=
      (mul_eq_zero.mp hz).resolve_left (ne_of_gt hdv)
    have hui : (up i)^2 ≤ ∑ j, (up j)^2 :=
      Finset.single_le_sum (fun j _ => sq_nonneg (up j)) (Finset.mem_univ i)
    have hdi : (down i)^2 ≤ ∑ j, (down j)^2 :=
      Finset.single_le_sum (fun j _ => sq_nonneg (down j)) (Finset.mem_univ i)
    constructor <;> nlinarith [sq_nonneg (up i), sq_nonneg (down i)]
  · intro h
    have hu : up = 0 := funext (fun i => (h i).1)
    have hd : down = 0 := funext (fun i => (h i).2)
    simp [channelResidualSquared, hu, hd]

/-- Equal-and-opposite errors cancel in total density but retain their full
    channel error. This is the adversarial certificate fixture in Rust. -/
theorem cancelling_errors_remain_visible {n : ℕ} (dv : ℝ) (error : Fin n → ℝ) :
    (∀ i, error i + (-error i) = 0) ∧
    channelResidualSquared dv error (-error) = 2 * dv * ∑ i, (error i)^2 := by
  constructor
  · intro i; ring
  · simp only [channelResidualSquared, Pi.neg_apply, neg_sq]
    ring

#print axioms shared_embedding_channel_contract
#print axioms channel_residual_zero_iff
#print axioms cancelling_errors_remain_visible
end BaandiMath.MixedBasisSpin
