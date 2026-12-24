import Mathlib

/-!
# BAANDI USPP-S2/S3/S4 — overlap, generalized Rayleigh–Ritz, augmentation, the PAW one-centre ledger and the generalized Hellmann–Feynman force kernel (Lean L1–L5)

Level-1 statements behind ADR 0067 decisions 5–7 and
`docs/roadmap/uspp-paw-design.md` sections 5.2, 6.2 and 7.2, mapped to Rust in
`docs/research/extensible-dft/formal-verification-map.md` (rows L1–L5):

* **L1 (overlap).** `S = 1 + P Q Pᴴ` is Hermitian for Hermitian `Q`; its
  quadratic form is `⟨v, S v⟩ = ⟨v, v⟩ + ⟨Pᴴ v, Q Pᴴ v⟩`; vectors in
  `ker Pᴴ` are fixed (`S v = v`, the eigenvalue `1` of the certificate
  `λmin(S) = min(1, λmin(M))`); and the norm bound
  `Re⟨w, Q w⟩ ≥ -c‖w‖²`, `‖Pᴴ v‖² ≤ g‖v‖²`, `c g < 1` gives
  `Re⟨v, S v⟩ ≥ (1 - c g)‖v‖² > 0` (positive definiteness).
* **L2 (generalized Rayleigh–Ritz).** With `S_r = L Lᴴ`, `T L = 1 = L T`,
  `A = T H_r Tᴴ` and `c = Tᴴ y`: `cᴴ S_r c = yᴴ y` and `A y = θ y` implies
  `H_r c = θ S_r c`; the repair coordinates of `X = Q C + E` with
  `Qᴴ (S Q) = 1` and `(S Q)ᴴ E = 0` are `(S Q)ᴴ X = C` (not `Qᴴ X`).
* **L3 (augmentation).** (a) The augmentation density is linear in the
  occupancies, so `∑_G conj V(G) n_aug(G) = ∑_ab ρ_ab ∑_G conj V(G) Q_ab(G)`:
  `D^eff - D^0` is exactly the derivative of `∫ V n_aug` with respect to `ρ`;
  the nonlocal energy `∑_ab D_ab Re(conj b_a b_b)` of projections `b = Pᴴ x`
  has the exact expansion along `x + h e` whose linear term is
  `2 Re⟨Pᴴ e, D Pᴴ x⟩` (the orbital gradient `P D Pᴴ x`); (b) band-form double
  counting cancels identically at `n_out = n_in`; (c) the Harris–Foulkes
  difference is the Bregman remainder of the Hartree and XC terms; (d) `Q = 0`
  gives `n_aug = 0` and `D^eff = D^0` (the norm-conserving map).

The floating-point, FFT and solver-tolerance bridges are the Rust tests
listed in the map (`dft-physics/tests/uspp.rs`, `dft-engine/tests/uspp_scf.rs`).

* **L4 (PAW one-centre ledger, USPP-S3).** (a) band form: the
  `⟨D^PAW(ρ_in), ρ_out⟩` inside the band sum is removed exactly once and
  `ΔE(ρ_out)` added; (b) Harris–Foulkes: direct minus HF PAW part is the
  Bregman remainder `ΔE(ρ_out) - ΔE(ρ_in) - ⟨D, ρ_out - ρ_in⟩`; (c) it
  vanishes at `ρ_out = ρ_in`; (d) for the quadratic one-centre Hartree part
  the remainder is exactly `½⟨Δ, K Δ⟩`; (e) `E₁ = Ẽ₁` gives `ΔE ≡ 0` and the
  USPP map; (f) the ledger depends on the output occupancy only through
  `ΔE(ρ_out)` (with `ΔE(ρ_in)` and `D(ρ_in)`), so an energy-only evaluation at
  `ρ_out` gives the same ledger (PAW-SPEED 2, 2026-12-02).

* **L5 (generalized Hellmann–Feynman, USPP-S4).** (a) For `H(t₀) ψ = ε S(t₀) ψ`
  with Hermitian `H(t₀)`, `S(t₀)` and `⟨ψ(t), S(t) ψ(t)⟩ = 1` for all `t`,
  `d/dt ⟨ψ, H ψ⟩ = ⟨ψ, H' ψ⟩ - ε ⟨ψ, S' ψ⟩` at `t₀` (no orbital derivative);
  (b) with `H = H₀ + P D Pᴴ`, `S = 1 + P q Pᴴ`, moving projectors and frozen
  Hermitian `D`, `q`, the derivative is `⟨ψ, H₀' ψ⟩ + 2 Re⟨P'ᴴ ψ, (D - ε q) Pᴴ ψ⟩`:
  the exact `(D^eff - ε q)` kernel of the USPP/PAW force and stress.

Status: L1–L3 written 2026-12-01 (USPP-S2c), L4 2026-12-01 (USPP-S3), L5 2026-12-08 (USPP-S4c); built and audited with
`scripts/check_lean.sh` (Lean v4.36.0, Mathlib v4.36.0).
-/

namespace BaandiMath.UsppPaw

open Matrix BigOperators

variable {n m k : Type*} [Fintype n] [Fintype m] [Fintype k]

/-- Physics inner product `⟨u, v⟩ = ∑ conj(u i) v i`. -/
def innerC {α : Type*} [Fintype α] (u v : α → ℂ) : ℂ :=
  ∑ i, star (u i) * v i

/-- `‖u‖² = Re⟨u, u⟩`. -/
noncomputable def normSqC {α : Type*} [Fintype α] (u : α → ℂ) : ℝ :=
  ∑ i, Complex.normSq (u i)

theorem innerC_self_re {α : Type*} [Fintype α] (u : α → ℂ) :
    (innerC u u).re = normSqC u := by
  unfold innerC normSqC
  rw [Complex.re_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.ofReal_re]

theorem normSqC_nonneg {α : Type*} [Fintype α] (u : α → ℂ) : 0 ≤ normSqC u :=
  Finset.sum_nonneg (fun _ _ => Complex.normSq_nonneg _)

theorem normSqC_pos {α : Type*} [Fintype α] {u : α → ℂ} (h : u ≠ 0) : 0 < normSqC u := by
  rcases Function.ne_iff.mp h with ⟨i, hi⟩
  have hpos : 0 < Complex.normSq (u i) := Complex.normSq_pos.mpr hi
  exact lt_of_lt_of_le hpos
    (Finset.single_le_sum (fun j _ => Complex.normSq_nonneg (u j)) (Finset.mem_univ i))

/-- Adjoint identity `⟨u, A v⟩ = ⟨Aᴴ u, v⟩`. -/
theorem innerC_mulVec (A : Matrix n m ℂ) (u : n → ℂ) (v : m → ℂ) :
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

/-! ## L1: the overlap operator -/

/-- `S = 1 + P Q Pᴴ`. -/
def overlap [DecidableEq n] (P : Matrix n m ℂ) (Q : Matrix m m ℂ) : Matrix n n ℂ :=
  1 + P * Q * Pᴴ

omit [Fintype n] in
/-- L1 (a): `S` is Hermitian for Hermitian `Q`. -/
theorem overlap_hermitian [DecidableEq n] (P : Matrix n m ℂ) (Q : Matrix m m ℂ) (hQ : Qᴴ = Q) :
    (overlap P Q)ᴴ = overlap P Q := by
  unfold overlap
  rw [conjTranspose_add, conjTranspose_one, conjTranspose_mul, conjTranspose_mul,
    conjTranspose_conjTranspose, hQ, Matrix.mul_assoc]

/-- L1 (b): quadratic form `⟨v, S v⟩ = ⟨v, v⟩ + ⟨Pᴴ v, Q Pᴴ v⟩`. -/
theorem overlap_form [DecidableEq n] (P : Matrix n m ℂ) (Q : Matrix m m ℂ) (v : n → ℂ) :
    innerC v (overlap P Q *ᵥ v) = innerC v v + innerC (Pᴴ *ᵥ v) (Q *ᵥ (Pᴴ *ᵥ v)) := by
  have hsplit : overlap P Q *ᵥ v = v + P *ᵥ (Q *ᵥ (Pᴴ *ᵥ v)) := by
    unfold overlap
    rw [add_mulVec, one_mulVec, Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec]
  have hadd : innerC v (v + P *ᵥ (Q *ᵥ (Pᴴ *ᵥ v)))
      = innerC v v + innerC v (P *ᵥ (Q *ᵥ (Pᴴ *ᵥ v))) := by
    unfold innerC
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [Pi.add_apply]
    ring
  rw [hsplit, hadd, innerC_mulVec]

/-- L1 (c): `ker Pᴴ` is fixed by `S` (the unit eigenvalue of the certificate). -/
theorem overlap_fixes_kernel [DecidableEq n] (P : Matrix n m ℂ) (Q : Matrix m m ℂ) (v : n → ℂ)
    (hv : Pᴴ *ᵥ v = 0) : overlap P Q *ᵥ v = v := by
  unfold overlap
  rw [add_mulVec, one_mulVec, Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, hv,
    mulVec_zero, mulVec_zero, add_zero]

/-- L1 (d): norm-bound positivity. If `Re⟨w, Q w⟩ ≥ -c ‖w‖²` for every `w`,
`‖Pᴴ v‖² ≤ g ‖v‖²`, `0 ≤ c` and `c g < 1`, then
`Re⟨v, S v⟩ ≥ (1 - c g) ‖v‖²`, hence `> 0` for `v ≠ 0`. -/
theorem overlap_lower_bound [DecidableEq n] (P : Matrix n m ℂ) (Q : Matrix m m ℂ) {c g : ℝ}
    (hc : 0 ≤ c) (hQ : ∀ w : m → ℂ, -c * normSqC w ≤ (innerC w (Q *ᵥ w)).re)
    (v : n → ℂ) (hP : normSqC (Pᴴ *ᵥ v) ≤ g * normSqC v) :
    (1 - c * g) * normSqC v ≤ (innerC v (overlap P Q *ᵥ v)).re := by
  rw [overlap_form, Complex.add_re, innerC_self_re]
  have h1 := hQ (Pᴴ *ᵥ v)
  have h2 : -c * (g * normSqC v) ≤ -c * normSqC (Pᴴ *ᵥ v) := by
    have := mul_le_mul_of_nonneg_left hP hc
    linarith
  nlinarith

theorem overlap_pos_def [DecidableEq n] (P : Matrix n m ℂ) (Q : Matrix m m ℂ) {c g : ℝ}
    (hc : 0 ≤ c) (hcg : c * g < 1)
    (hQ : ∀ w : m → ℂ, -c * normSqC w ≤ (innerC w (Q *ᵥ w)).re)
    (hP : ∀ v : n → ℂ, normSqC (Pᴴ *ᵥ v) ≤ g * normSqC v)
    (v : n → ℂ) (hv : v ≠ 0) : 0 < (innerC v (overlap P Q *ᵥ v)).re := by
  have hb := overlap_lower_bound P Q hc hQ v (hP v)
  have hn := normSqC_pos hv
  have : 0 < (1 - c * g) * normSqC v := mul_pos (by linarith) hn
  linarith

/-! ## L2: generalized Rayleigh–Ritz and repair -/

omit [Fintype m] in
/-- L2 (a): with `S_r = L Lᴴ` and `T L = 1`, the Ritz coordinates
`C = Tᴴ Y` satisfy `Cᴴ S_r C = Yᴴ Y` (S-orthonormal Ritz vectors). -/
theorem ritz_s_orthonormal [DecidableEq k] (L T : Matrix k k ℂ) (hTL : T * L = 1) (Y : Matrix k m ℂ) :
    (Tᴴ * Y)ᴴ * (L * Lᴴ) * (Tᴴ * Y) = Yᴴ * Y := by
  have hLT : Lᴴ * Tᴴ = 1 := by
    rw [← conjTranspose_mul, hTL, conjTranspose_one]
  calc (Tᴴ * Y)ᴴ * (L * Lᴴ) * (Tᴴ * Y)
      = Yᴴ * (T * L) * (Lᴴ * Tᴴ) * Y := by
        rw [conjTranspose_mul, conjTranspose_conjTranspose]
        simp only [Matrix.mul_assoc]
    _ = Yᴴ * Y := by rw [hTL, hLT, Matrix.mul_one, Matrix.mul_one]

/-- L2 (b): an eigenpair `A y = θ y` of `A = T H_r Tᴴ` (with `L T = 1`) gives
`H_r c = θ S_r c` for `c = Tᴴ y`, `S_r = L Lᴴ`, `T L = 1`. -/
theorem ritz_generalized_eigen [DecidableEq k] (L T H : Matrix k k ℂ) (hLT : L * T = 1) (hTL : T * L = 1)
    (y : k → ℂ) (θ : ℂ) (hy : (T * H * Tᴴ) *ᵥ y = θ • y) :
    H *ᵥ (Tᴴ *ᵥ y) = θ • ((L * Lᴴ) *ᵥ (Tᴴ *ᵥ y)) := by
  have hLT' : Lᴴ * Tᴴ = 1 := by
    rw [← conjTranspose_mul, hTL, conjTranspose_one]
  -- S_r c = L Lᴴ Tᴴ y = L y.
  have hS : (L * Lᴴ) *ᵥ (Tᴴ *ᵥ y) = L *ᵥ y := by
    rw [mulVec_mulVec, Matrix.mul_assoc, hLT', Matrix.mul_one]
  -- H c = L (T H Tᴴ) y because L T = 1.
  have hH : H *ᵥ (Tᴴ *ᵥ y) = L *ᵥ ((T * H * Tᴴ) *ᵥ y) := by
    rw [mulVec_mulVec, mulVec_mulVec]
    congr 1
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hLT, Matrix.one_mul]
  rw [hH, hy, hS, mulVec_smul]

omit [Fintype m] in
/-- L2 (c): repair coordinates. With `Qᴴ (S Q) = 1` (S-orthonormal basis) and
`(S Q)ᴴ E = 0` (E S-orthogonal to it), `(S Q)ᴴ (Q C + E) = C`. -/
theorem repair_coordinates [DecidableEq k] (S : Matrix n n ℂ) (Qb : Matrix n k ℂ) (C : Matrix k m ℂ)
    (E : Matrix n m ℂ) (hS : Sᴴ = S) (hQ : Qbᴴ * (S * Qb) = 1) (hE : (S * Qb)ᴴ * E = 0) :
    (S * Qb)ᴴ * (Qb * C + E) = C := by
  have hSQ : (S * Qb)ᴴ * Qb = 1 := by
    rw [conjTranspose_mul, hS, Matrix.mul_assoc]
    exact hQ
  rw [Matrix.mul_add, ← Matrix.mul_assoc, hSQ, Matrix.one_mul, hE, add_zero]

/-! ## L3: augmentation, D^eff and double counting -/

/-- `n_aug(G) = ∑_ab ρ_ab Q_ab(G)`. -/
def augDensity {G pair : Type*} [Fintype pair] (ρ : pair → ℝ) (Q : pair → G → ℂ) : G → ℂ :=
  fun g => ∑ p, (ρ p : ℂ) * Q p g

/-- L3 (a): `∫ V n_aug = ∑_ab ρ_ab ∫ V Q_ab` (exact linearity in `ρ`), so
`D^eff_ab - D^0_ab = ∫ V Q_ab` is the exact partial derivative. -/
theorem aug_potential_integral {G pair : Type*} [Fintype G] [Fintype pair]
    (ρ : pair → ℝ) (Q : pair → G → ℂ) (V : G → ℂ) :
    ∑ g, star (V g) * augDensity ρ Q g = ∑ p, (ρ p : ℂ) * ∑ g, star (V g) * Q p g := by
  unfold augDensity
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro p _
  apply Finset.sum_congr rfl
  intro g _
  ring

/-- Nonlocal energy of projections `b`: `∑_ab D_ab Re(conj b_a b_b)`. -/
noncomputable def nlEnergy (D : Matrix m m ℝ) (b : m → ℂ) : ℝ :=
  ∑ a, ∑ c, D a c * (star (b a) * b c).re

/-- L3 (a), orbital gradient: for real symmetric `D` the nonlocal energy has
the exact expansion `E(b + h d) = E(b) + h · 2 Re⟨d, D b⟩ + h² E(d)`; its
linear term is the gradient `2 Re⟨e, P D Pᴴ x⟩` for `b = Pᴴ x`, `d = Pᴴ e`. -/
theorem nlEnergy_expansion (D : Matrix m m ℝ) (hD : Dᵀ = D) (b d : m → ℂ) (h : ℝ) :
    nlEnergy D (b + (h : ℂ) • d)
      = nlEnergy D b + h * (2 * (innerC d ((D.map (fun x : ℝ => (x : ℂ))) *ᵥ b)).re)
        + h ^ 2 * nlEnergy D d := by
  have hsym : ∀ a c, D c a = D a c := fun a c => by
    have := congrFun (congrFun hD a) c
    simpa [transpose_apply] using this
  -- Linear term: ∑_ac D_ac Re(conj d_a b_c + conj b_a d_c) = 2 ∑_ac D_ac Re(conj d_a b_c).
  have hlin : ∑ a, ∑ c, D a c * (star (b a) * d c).re
      = ∑ a, ∑ c, D a c * (star (d a) * b c).re := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro a _
    apply Finset.sum_congr rfl
    intro c _
    rw [hsym a c]
    congr 1
    simp only [Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
    ring
  have hinner : (innerC d ((D.map (fun x : ℝ => (x : ℂ))) *ᵥ b)).re
      = ∑ a, ∑ c, D a c * (star (d a) * b c).re := by
    unfold innerC
    rw [Complex.re_sum]
    apply Finset.sum_congr rfl
    intro a _
    simp only [mulVec, dotProduct, map_apply, Finset.mul_sum]
    rw [Complex.re_sum]
    apply Finset.sum_congr rfl
    intro c _
    simp only [Complex.mul_re, Complex.mul_im, Complex.star_def, Complex.conj_re,
      Complex.conj_im, Complex.ofReal_re, Complex.ofReal_im]
    ring
  rw [hinner]
  unfold nlEnergy
  have hexp : ∀ a c, D a c * (star ((b + (h : ℂ) • d) a) * (b + (h : ℂ) • d) c).re
      = D a c * (star (b a) * b c).re
        + h * (D a c * (star (d a) * b c).re + D a c * (star (b a) * d c).re)
        + h ^ 2 * (D a c * (star (d a) * d c).re) := by
    intro a c
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Complex.mul_re, Complex.add_re,
      Complex.add_im, Complex.star_def, Complex.conj_re, Complex.conj_im, Complex.mul_im,
      Complex.ofReal_re, Complex.ofReal_im, map_add, map_mul, Complex.conj_ofReal]
    ring
  simp only [hexp, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hlin]
  ring

/-- L3 (b): band-form double counting. With the band sum
`E_band = T + E_nl0 + ∫V_loc n_out + ∫V_Hxc[n_in] n_out` (every augmented
eigenvalue contains `∫ V_eff n_aug` once through `D^eff`), the band form
`E_band - ∫V_Hxc[n_in] n_out + E_H[n_out] + E_xc[n_out] + E_ion` equals the
direct functional `T + E_nl0 + ∫V_loc n_out + E_H + E_xc + E_ion` exactly. -/
theorem band_form_double_counting (kin enl0 eloc vhxcIn eH eXC eIon eBand : ℝ)
    (hband : eBand = kin + enl0 + eloc + vhxcIn) :
    eBand - vhxcIn + eH + eXC + eIon = kin + enl0 + eloc + eH + eXC + eIon := by
  rw [hband]
  ring

/-- L3 (c): Harris–Foulkes. With `E_HF = E_band - E_H[n_in] + E_xc[n_in] -
∫V_xc[n_in] n_in + E_ion` and `∫V_Hxc[n_in] n_out = ∫V_H[n_in] n_out + ∫V_xc[n_in] n_out`,
`E - E_HF` is the Hartree plus XC Bregman remainder
`(E_H[n_out] - E_H[n_in] - ∫V_H[n_in](n_out - n_in)) + (E_xc[...] same)`,
when `E_H[n_in] = ½ ∫V_H[n_in] n_in` (quadratic Hartree). -/
theorem harris_foulkes_bregman
    (kin enl0 eloc eIon eHout eHin eXCout eXCin vHinOut vHinIn vXCinOut vXCinIn : ℝ)
    (hH : eHin = vHinIn / 2) :
    let eBand := kin + enl0 + eloc + (vHinOut + vXCinOut)
    let eDirect := kin + enl0 + eloc + eHout + eXCout + eIon
    let eHF := eBand - eHin + eXCin - vXCinIn + eIon
    eDirect - eHF
      = (eHout - eHin - (vHinOut - vHinIn)) + (eXCout - eXCin - (vXCinOut - vXCinIn)) := by
  intro eBand eDirect eHF
  simp only [eBand, eDirect, eHF]
  rw [hH]
  ring

/-- L3 (d): `Q = 0` gives `n_aug = 0` and `D^eff = D^0` (the NC map). -/
theorem zero_augmentation {G pair : Type*} [Fintype G] [Fintype pair] (ρ : pair → ℝ)
    (V : G → ℂ) (D0 : pair → ℂ) :
    augDensity ρ (fun (_ : pair) (_ : G) => (0 : ℂ)) = 0
      ∧ (fun p => D0 p + ∑ g, star (V g) * (0 : ℂ)) = D0 := by
  constructor
  · funext g
    simp [augDensity]
  · funext p
    simp

#print axioms innerC_self_re
#print axioms normSqC_nonneg
#print axioms normSqC_pos
#print axioms innerC_mulVec
#print axioms overlap_hermitian
#print axioms overlap_form
#print axioms overlap_fixes_kernel
#print axioms overlap_lower_bound
#print axioms overlap_pos_def
#print axioms ritz_s_orthonormal
#print axioms ritz_generalized_eigen
#print axioms repair_coordinates
#print axioms aug_potential_integral
#print axioms nlEnergy_expansion
#print axioms band_form_double_counting
#print axioms harris_foulkes_bregman
#print axioms zero_augmentation

/-! ## L4: PAW one-centre ledger (USPP-S3)

`ΔE(ρ) = Σ_I (E₁ᴵ - Ẽ₁ᴵ)` is a function of the (finite) occupancy vector
`ρ = (ρ_ij^{I,s})`; `D = ∂ΔE/∂ρ` is installed in `D^eff`, so the band sum holds
`⟨D(ρ_in), ρ_out⟩` once. The statements below are about an arbitrary function
`E : (p → ℝ) → ℝ` with a supplied gradient value `D`; the differentiability of
the real one-centre functional and the identity `D = ∇ΔE` (exact derivative of
the discrete radial × Lebedev energy) are the Rust gates
`paw_onecentre_derivative_fd_*` and
`paw_one_center_derivative_at_the_converged_occupancy`. -/

/-- Euclidean pairing of occupancy vectors. -/
def pair {p : Type*} [Fintype p] (a b : p → ℝ) : ℝ := ∑ i, a i * b i

theorem pair_sub {p : Type*} [Fintype p] (a b c : p → ℝ) :
    pair a (b - c) = pair a b - pair a c := by
  unfold pair
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp [mul_sub]

/-- L4 (a): PAW band-form double counting. If the band sum is the USPP band
sum plus `⟨D(ρ_in), ρ_out⟩`, then subtracting that term and adding `ΔE(ρ_out)`
gives the USPP band form plus `ΔE(ρ_out)`: the one-centre derivative is counted
exactly once (zero double counting). -/
theorem paw_band_form {p : Type*} [Fintype p] (E : (p → ℝ) → ℝ) (D ρin ρout : p → ℝ)
    (bandUspp formUspp dcUspp : ℝ) (hform : formUspp = bandUspp - dcUspp) :
    let band := bandUspp + pair D ρout
    (band - dcUspp - pair D ρout + E ρout) = formUspp + E ρout := by
  intro band
  simp only [band]
  rw [hform]
  ring

/-- L4 (b): Harris–Foulkes PAW part. `E_HF = E_HF,USPP + ΔE(ρ_in) - ⟨D, ρ_in⟩`
combined with the `⟨D, ρ_out⟩` inside the band sum is the first-order expansion
of `ΔE` at `ρ_in`; the direct minus Harris–Foulkes PAW part is the Bregman
remainder `ΔE(ρ_out) - ΔE(ρ_in) - ⟨D(ρ_in), ρ_out - ρ_in⟩`. -/
theorem paw_harris_foulkes {p : Type*} [Fintype p] (E : (p → ℝ) → ℝ) (D ρin ρout : p → ℝ) :
    (E ρout) - (E ρin - pair D ρin + pair D ρout)
      = E ρout - E ρin - pair D (ρout - ρin) := by
  rw [pair_sub]
  ring

/-- L4 (c): at self-consistency (`ρ_out = ρ_in`) the Bregman remainder
vanishes and the band form, Harris–Foulkes and direct PAW parts coincide. -/
theorem paw_fixed_point {p : Type*} [Fintype p] (E : (p → ℝ) → ℝ) (D ρ : p → ℝ) :
    E ρ - E ρ - pair D (ρ - ρ) = 0 := by
  unfold pair
  simp

/-- L4 (d): quadratic Hartree part. For a symmetric bilinear one-centre
Hartree energy `E_H(ρ) = ½⟨ρ, K ρ⟩` with gradient `K ρ`, the Bregman
remainder is exactly `½⟨Δ, K Δ⟩` with `Δ = ρ_out - ρ_in` (second order; for a
positive semidefinite `K` it is nonnegative). -/
theorem paw_hartree_remainder {p : Type*} [Fintype p]
    (K : Matrix p p ℝ) (hK : Kᵀ = K) (ρin ρout : p → ℝ) :
    let EH := fun ρ : p → ℝ => (1 / 2 : ℝ) * pair ρ (K.mulVec ρ)
    EH ρout - EH ρin - pair (K.mulVec ρin) (ρout - ρin)
      = (1 / 2 : ℝ) * pair (ρout - ρin) (K.mulVec (ρout - ρin)) := by
  intro EH
  simp only [EH]
  have hsym : pair ρin (K.mulVec ρout) = pair ρout (K.mulVec ρin) := by
    unfold pair
    simp only [Matrix.mulVec, dotProduct]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    have : K j i = K i j := by
      have := congrArg (fun M => M i j) hK
      simpa [Matrix.transpose_apply] using this
    rw [this]
    ring
  have hmv : K.mulVec (ρout - ρin) = K.mulVec ρout - K.mulVec ρin := Matrix.mulVec_sub K ρout ρin
  rw [hmv]
  unfold pair at *
  simp only [Pi.sub_apply]
  have e1 : ∑ i, (ρout i - ρin i) * ((K.mulVec ρout) i - (K.mulVec ρin) i)
      = ∑ i, ρout i * (K.mulVec ρout) i - ∑ i, ρout i * (K.mulVec ρin) i
        - ∑ i, ρin i * (K.mulVec ρout) i + ∑ i, ρin i * (K.mulVec ρin) i := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have e2 : ∑ i, (K.mulVec ρin) i * (ρout i - ρin i)
      = ∑ i, ρout i * (K.mulVec ρin) i - ∑ i, ρin i * (K.mulVec ρin) i := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [e1, e2, hsym]
  ring

/-- L4 (e): USPP limit. If the one-centre AE and PS densities coincide for
every occupancy (`E₁ = Ẽ₁` as functions), then `ΔE ≡ 0`, its gradient is
zero and the PAW map is the USPP map (`D^eff` unchanged). -/
theorem paw_uspp_limit {p : Type*} [Fintype p] (E1 E1t : (p → ℝ) → ℝ) (h : E1 = E1t)
    (D0 : p → ℝ) :
    (fun ρ => E1 ρ - E1t ρ) = (fun _ => (0 : ℝ)) ∧ (fun i => D0 i + (0 : ℝ)) = D0 := by
  subst h
  constructor
  · funext ρ
    simp
  · funext i
    simp

/-- The PAW ledger of one map, in the order the engine forms it
(`refscf::paw::PawState::output`): `ΔE(ρ_out)`, the band-sum double counting
`⟨D(ρ_in), ρ_out⟩`, `ΔE(ρ_in)`, the input double counting `⟨D(ρ_in), ρ_in⟩`
and the Bregman remainder `ΔE(ρ_out) - ΔE(ρ_in) - (⟨D, ρ_out⟩ - ⟨D, ρ_in⟩)`.
`Dof` is the derivative field of the one-centre evaluator (its value at any
occupancy). -/
def pawLedger {p : Type*} [Fintype p] (E : (p → ℝ) → ℝ) (Dof : (p → ℝ) → p → ℝ)
    (ρin ρout : p → ℝ) : ℝ × ℝ × ℝ × ℝ × ℝ :=
  (E ρout, pair (Dof ρin) ρout, E ρin, pair (Dof ρin) ρin,
    E ρout - E ρin - (pair (Dof ρin) ρout - pair (Dof ρin) ρin))

/-- L4 (f): the ledger at `ρ_out` needs only the output ENERGY. Two evaluators
that agree on the energies at `ρ_in` and `ρ_out` and on the derivative at
`ρ_in` give the same ledger, whatever their derivative at `ρ_out` (PAW-SPEED 2:
the energy-only evaluation at `ρ_out`, whose energy bits equal the full
evaluation's, is a Rust gate). -/
theorem paw_ledger_output_energy_only {p : Type*} [Fintype p]
    (E E' : (p → ℝ) → ℝ) (Dof Dof' : (p → ℝ) → p → ℝ) (ρin ρout : p → ℝ)
    (hout : E ρout = E' ρout) (hin : E ρin = E' ρin) (hD : Dof ρin = Dof' ρin) :
    pawLedger E Dof ρin ρout = pawLedger E' Dof' ρin ρout := by
  simp only [pawLedger, hout, hin, hD]

#print axioms pair_sub
#print axioms paw_band_form
#print axioms paw_harris_foulkes
#print axioms paw_fixed_point
#print axioms paw_hartree_remainder
#print axioms paw_uspp_limit
#print axioms paw_ledger_output_energy_only

/-! ## L5: generalized Hellmann–Feynman and the `(D^eff - ε q)` force kernel (USPP-S4)

Along a parameter `t` (an atomic coordinate or a strain component) the
generalized eigenpair `H(t) ψ = ε S(t) ψ`, `⟨ψ, S ψ⟩ = 1`, has
`d/dt ⟨ψ, H ψ⟩ = ⟨ψ, H' ψ⟩ - ε ⟨ψ, S' ψ⟩` at `t₀`: the orbital response
`ψ'` drops out because the normalization constraint is differentiated
(`L5 a`, `generalized_hellmann_feynman`; only the eigen equation at `t₀` is
used, no smooth eigenvalue branch). With the USPP/PAW operators
`H = H₀ + P D Pᴴ`, `S = 1 + P q Pᴴ`, moving projectors `P(t)` and frozen
Hermitian `D` (the `D^eff` of the converged map) and `q`, the nonlocal plus
overlap part of the derivative is exactly `2 Re⟨P'ᴴ ψ, (D - ε q) Pᴴ ψ⟩`
(`L5 b`, `uspp_force_kernel`): the sign of the `ε q` term is minus, and `ψ'`
does not appear. The `t`-dependence of `D^eff` through `V_eff` is the
augmentation term `∫ V_eff ∂Q` handled by L3 (a). -/

private theorem innerC_add_right {α : Type*} [Fintype α] (u v w : α → ℂ) :
    innerC u (v + w) = innerC u v + innerC u w := by
  unfold innerC
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply]
  ring

private theorem innerC_sub_right {α : Type*} [Fintype α] (u v w : α → ℂ) :
    innerC u (v - w) = innerC u v - innerC u w := by
  unfold innerC
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply]
  ring

private theorem innerC_smul_right {α : Type*} [Fintype α] (a : ℂ) (u v : α → ℂ) :
    innerC u (a • v) = a * innerC u v := by
  unfold innerC
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

private theorem innerC_smul_left {α : Type*} [Fintype α] (a : ℂ) (u v : α → ℂ) :
    innerC (a • u) v = star a * innerC u v := by
  unfold innerC
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul, star_mul]
  ring

private theorem innerC_conj {α : Type*} [Fintype α] (u v : α → ℂ) :
    innerC v u = star (innerC u v) := by
  unfold innerC
  rw [star_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [star_mul, star_star, mul_comm]

/-- For Hermitian `A`: `⟨u, A v⟩ = conj ⟨v, A u⟩`. -/
private theorem innerC_herm_swap (A : Matrix m m ℂ) (hA : Aᴴ = A) (u v : m → ℂ) :
    innerC u (A *ᵥ v) = star (innerC v (A *ᵥ u)) := by
  rw [innerC_mulVec, hA, innerC_conj]

private theorem hasDerivAt_star_complex' {f : ℝ → ℂ} {f' : ℂ} {t₀ : ℝ}
    (hf : HasDerivAt f f' t₀) :
    HasDerivAt (fun t : ℝ => star (f t)) (star f') t₀ := by
  rw [hasDerivAt_iff_tendsto] at hf ⊢
  refine hf.congr fun t => ?_
  have h : star (f t) - star (f t₀) - (t - t₀) • star f' =
      star (f t - f t₀ - (t - t₀) • f') := by
    simp only [Complex.real_smul, star_sub, star_mul, Complex.star_def, Complex.conj_ofReal]
    ring
  rw [h, norm_star]

/-- Product rule for the sesquilinear form `t ↦ ⟨ψ(t), A(t) ψ(t)⟩`. -/
theorem hasDerivAt_innerC_form (A : ℝ → Matrix n n ℂ) (A' : Matrix n n ℂ)
    (ψ : ℝ → n → ℂ) (ψ' : n → ℂ) (t₀ : ℝ)
    (hA : ∀ i j, HasDerivAt (fun t => A t i j) (A' i j) t₀)
    (hψ : ∀ i, HasDerivAt (fun t => ψ t i) (ψ' i) t₀) :
    HasDerivAt (fun t => innerC (ψ t) (A t *ᵥ ψ t))
      (innerC ψ' (A t₀ *ᵥ ψ t₀) + innerC (ψ t₀) (A' *ᵥ ψ t₀)
        + innerC (ψ t₀) (A t₀ *ᵥ ψ')) t₀ := by
  have hterm : ∀ i ∈ (Finset.univ : Finset n),
      HasDerivAt (fun t => star (ψ t i) * (A t *ᵥ ψ t) i)
        (star (ψ' i) * (A t₀ *ᵥ ψ t₀) i +
          star (ψ t₀ i) * ((A' *ᵥ ψ t₀) i + (A t₀ *ᵥ ψ') i)) t₀ := by
    intro i _
    have hrow_term : ∀ j ∈ (Finset.univ : Finset n),
        HasDerivAt (fun t => A t i j * ψ t j) (A' i j * ψ t₀ j + A t₀ i j * ψ' j) t₀ := by
      intro j _
      exact (hA i j).mul (hψ j)
    have hrow : HasDerivAt (fun t => (A t *ᵥ ψ t) i)
        ((A' *ᵥ ψ t₀) i + (A t₀ *ᵥ ψ') i) t₀ := by
      have hsum := HasDerivAt.fun_sum hrow_term
      have hderiv :
          (∑ j : n, (A' i j * ψ t₀ j + A t₀ i j * ψ' j)) =
            (A' *ᵥ ψ t₀) i + (A t₀ *ᵥ ψ') i := by
        rw [Finset.sum_add_distrib]
        rfl
      rw [← hderiv]
      exact hsum
    exact (hasDerivAt_star_complex' (hψ i)).mul hrow
  have htot := HasDerivAt.fun_sum hterm
  have hderiv :
      (∑ i : n,
        (star (ψ' i) * (A t₀ *ᵥ ψ t₀) i +
          star (ψ t₀ i) * ((A' *ᵥ ψ t₀) i + (A t₀ *ᵥ ψ') i))) =
      innerC ψ' (A t₀ *ᵥ ψ t₀) + innerC (ψ t₀) (A' *ᵥ ψ t₀)
        + innerC (ψ t₀) (A t₀ *ᵥ ψ') := by
    unfold innerC
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [← hderiv]
  exact htot

/-- L5 (a): generalized Hellmann–Feynman. If `H(t)`, `S(t)` and `ψ(t)` are
differentiable at `t₀` (entrywise), `H(t₀)` and `S(t₀)` are Hermitian,
`H(t₀) ψ = ε S(t₀) ψ` with real `ε`, and `⟨ψ(t), S(t) ψ(t)⟩ = 1` for every
`t`, then `t ↦ ⟨ψ, H ψ⟩` has derivative `⟨ψ, H' ψ⟩ - ε ⟨ψ, S' ψ⟩` at `t₀`:
`ψ'` does not enter. -/
theorem generalized_hellmann_feynman (H S : ℝ → Matrix n n ℂ) (H' S' : Matrix n n ℂ)
    (ψ : ℝ → n → ℂ) (ψ' : n → ℂ) (t₀ ε : ℝ)
    (hHd : ∀ i j, HasDerivAt (fun t => H t i j) (H' i j) t₀)
    (hSd : ∀ i j, HasDerivAt (fun t => S t i j) (S' i j) t₀)
    (hψd : ∀ i, HasDerivAt (fun t => ψ t i) (ψ' i) t₀)
    (hH : (H t₀)ᴴ = H t₀) (hS : (S t₀)ᴴ = S t₀)
    (heig : H t₀ *ᵥ ψ t₀ = (ε : ℂ) • (S t₀ *ᵥ ψ t₀))
    (hnorm : ∀ t, innerC (ψ t) (S t *ᵥ ψ t) = 1) :
    HasDerivAt (fun t => innerC (ψ t) (H t *ᵥ ψ t))
      (innerC (ψ t₀) (H' *ᵥ ψ t₀) - (ε : ℂ) * innerC (ψ t₀) (S' *ᵥ ψ t₀)) t₀ := by
  have hdS := hasDerivAt_innerC_form S S' ψ ψ' t₀ hSd hψd
  have hconst : (fun t => innerC (ψ t) (S t *ᵥ ψ t)) = fun _ => (1 : ℂ) := funext hnorm
  rw [hconst] at hdS
  have hS0 :
      innerC ψ' (S t₀ *ᵥ ψ t₀) + innerC (ψ t₀) (S' *ᵥ ψ t₀) + innerC (ψ t₀) (S t₀ *ᵥ ψ') = 0 :=
    hdS.unique (hasDerivAt_const t₀ (1 : ℂ))
  have hdH := hasDerivAt_innerC_form H H' ψ ψ' t₀ hHd hψd
  have h1 : innerC ψ' (H t₀ *ᵥ ψ t₀) = (ε : ℂ) * innerC ψ' (S t₀ *ᵥ ψ t₀) := by
    rw [heig, innerC_smul_right]
  have h2 : innerC (ψ t₀) (H t₀ *ᵥ ψ') = (ε : ℂ) * innerC (ψ t₀) (S t₀ *ᵥ ψ') := by
    calc
      innerC (ψ t₀) (H t₀ *ᵥ ψ')
        = innerC ((H t₀)ᴴ *ᵥ ψ t₀) ψ' := innerC_mulVec (H t₀) (ψ t₀) ψ'
      _ = innerC ((ε : ℂ) • (S t₀ *ᵥ ψ t₀)) ψ' := by rw [hH, heig]
      _ = star (ε : ℂ) * innerC (S t₀ *ᵥ ψ t₀) ψ' := innerC_smul_left _ _ _
      _ = (ε : ℂ) * innerC ((S t₀)ᴴ *ᵥ ψ t₀) ψ' := by
            rw [Complex.star_def, Complex.conj_ofReal, hS]
      _ = (ε : ℂ) * innerC (ψ t₀) (S t₀ *ᵥ ψ') := by rw [← innerC_mulVec]
  have hval :
      innerC ψ' (H t₀ *ᵥ ψ t₀) + innerC (ψ t₀) (H' *ᵥ ψ t₀) + innerC (ψ t₀) (H t₀ *ᵥ ψ')
        = innerC (ψ t₀) (H' *ᵥ ψ t₀) - (ε : ℂ) * innerC (ψ t₀) (S' *ᵥ ψ t₀) := by
    rw [h1, h2]
    linear_combination (ε : ℂ) * hS0
  rw [← hval]
  exact hdH

omit [Fintype n] in
/-- Entrywise product rule for the moving-projector operator `P(t) M P(t)ᴴ`. -/
theorem hasDerivAt_projector_operator (P : ℝ → Matrix n m ℂ) (P' : Matrix n m ℂ)
    (M : Matrix m m ℂ) (t₀ : ℝ) (hP : ∀ i a, HasDerivAt (fun t => P t i a) (P' i a) t₀)
    (i j : n) :
    HasDerivAt (fun t => (P t * M * (P t)ᴴ) i j)
      ((P' * M * (P t₀)ᴴ + P t₀ * M * P'ᴴ) i j) t₀ := by
  have hrow : ∀ b ∈ (Finset.univ : Finset m),
      HasDerivAt (fun t => (P t * M) i b) ((P' * M) i b) t₀ := by
    intro b _
    have hs : ∀ a ∈ (Finset.univ : Finset m),
        HasDerivAt (fun t => P t i a * M a b) (P' i a * M a b) t₀ :=
      fun a _ => (hP i a).mul_const (M a b)
    have := HasDerivAt.fun_sum hs
    simpa [Matrix.mul_apply] using this
  have hent : ∀ b ∈ (Finset.univ : Finset m),
      HasDerivAt (fun t => (P t * M) i b * star (P t j b))
        ((P' * M) i b * star (P t₀ j b) + (P t₀ * M) i b * star (P' j b)) t₀ :=
    fun b hb => (hrow b hb).mul (hasDerivAt_star_complex' (hP j b))
  have htot := HasDerivAt.fun_sum hent
  have hfun : (fun t => (P t * M * (P t)ᴴ) i j)
      = fun t => ∑ b : m, (P t * M) i b * star (P t j b) := by
    funext t
    simp [Matrix.mul_apply, Matrix.conjTranspose_apply]
  have hder : ((P' * M * (P t₀)ᴴ + P t₀ * M * P'ᴴ) i j)
      = ∑ b : m, ((P' * M) i b * star (P t₀ j b) + (P t₀ * M) i b * star (P' j b)) := by
    rw [Finset.sum_add_distrib]
    simp [Matrix.add_apply, Matrix.mul_apply, Matrix.conjTranspose_apply]
  rw [hfun, hder]
  exact htot

/-- For Hermitian `M`: `⟨ψ, (P' M Pᴴ + P M P'ᴴ) ψ⟩ = 2 Re⟨P'ᴴ ψ, M Pᴴ ψ⟩`. -/
theorem projector_derivative_form (P P' : Matrix n m ℂ) (M : Matrix m m ℂ) (hM : Mᴴ = M)
    (ψ : n → ℂ) :
    innerC ψ ((P' * M * Pᴴ + P * M * P'ᴴ) *ᵥ ψ)
      = ((2 * (innerC (P'ᴴ *ᵥ ψ) (M *ᵥ (Pᴴ *ᵥ ψ))).re : ℝ) : ℂ) := by
  rw [Matrix.add_mulVec, innerC_add_right]
  have ha : innerC ψ ((P' * M * Pᴴ) *ᵥ ψ) = innerC (P'ᴴ *ᵥ ψ) (M *ᵥ (Pᴴ *ᵥ ψ)) := by
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, innerC_mulVec]
  have hb : innerC ψ ((P * M * P'ᴴ) *ᵥ ψ) = star (innerC (P'ᴴ *ᵥ ψ) (M *ᵥ (Pᴴ *ᵥ ψ))) := by
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, innerC_mulVec,
      innerC_herm_swap M hM]
  rw [ha, hb, Complex.star_def, Complex.add_conj]

/-- L5 (b): the USPP/PAW force kernel. With `H(t) = H₀(t) + P(t) D P(t)ᴴ`,
`S(t) = 1 + P(t) q P(t)ᴴ`, Hermitian `H₀(t₀)`, frozen Hermitian `D` and `q`,
the eigen equation at `t₀` and `⟨ψ, S ψ⟩ = 1` for every `t`, the derivative of
`⟨ψ, H ψ⟩` at `t₀` is `⟨ψ, H₀' ψ⟩ + 2 Re⟨P'ᴴ ψ, (D - ε q) Pᴴ ψ⟩`: the
overlap enters with the exact sign `-ε q`, and no orbital derivative appears. -/
theorem uspp_force_kernel [DecidableEq n] (H₀ : ℝ → Matrix n n ℂ) (H₀' : Matrix n n ℂ)
    (P : ℝ → Matrix n m ℂ) (P' : Matrix n m ℂ) (D q : Matrix m m ℂ)
    (ψ : ℝ → n → ℂ) (ψ' : n → ℂ) (t₀ ε : ℝ)
    (hH₀d : ∀ i j, HasDerivAt (fun t => H₀ t i j) (H₀' i j) t₀)
    (hPd : ∀ i a, HasDerivAt (fun t => P t i a) (P' i a) t₀)
    (hψd : ∀ i, HasDerivAt (fun t => ψ t i) (ψ' i) t₀)
    (hH₀ : (H₀ t₀)ᴴ = H₀ t₀) (hD : Dᴴ = D) (hq : qᴴ = q)
    (heig : (H₀ t₀ + P t₀ * D * (P t₀)ᴴ) *ᵥ ψ t₀
      = (ε : ℂ) • ((1 + P t₀ * q * (P t₀)ᴴ) *ᵥ ψ t₀))
    (hnorm : ∀ t, innerC (ψ t) ((1 + P t * q * (P t)ᴴ) *ᵥ ψ t) = 1) :
    HasDerivAt (fun t => innerC (ψ t) ((H₀ t + P t * D * (P t)ᴴ) *ᵥ ψ t))
      (innerC (ψ t₀) (H₀' *ᵥ ψ t₀)
        + ((2 * (innerC (P'ᴴ *ᵥ ψ t₀) ((D - (ε : ℂ) • q) *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀))).re : ℝ) : ℂ))
      t₀ := by
  have hHd : ∀ i j, HasDerivAt (fun t => (H₀ t + P t * D * (P t)ᴴ) i j)
      ((H₀' + (P' * D * (P t₀)ᴴ + P t₀ * D * P'ᴴ)) i j) t₀ := by
    intro i j
    exact (hH₀d i j).add (hasDerivAt_projector_operator P P' D t₀ hPd i j)
  have hSd : ∀ i j, HasDerivAt (fun t => ((1 : Matrix n n ℂ) + P t * q * (P t)ᴴ) i j)
      ((P' * q * (P t₀)ᴴ + P t₀ * q * P'ᴴ) i j) t₀ := by
    intro i j
    have h := (hasDerivAt_const t₀ ((1 : Matrix n n ℂ) i j)).add
      (hasDerivAt_projector_operator P P' q t₀ hPd i j)
    exact h.congr_deriv (zero_add _)
  have hherm : ∀ (M : Matrix m m ℂ), Mᴴ = M → (P t₀ * M * (P t₀)ᴴ)ᴴ = P t₀ * M * (P t₀)ᴴ := by
    intro M hM
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      hM, Matrix.mul_assoc]
  have hH : (H₀ t₀ + P t₀ * D * (P t₀)ᴴ)ᴴ = H₀ t₀ + P t₀ * D * (P t₀)ᴴ := by
    rw [Matrix.conjTranspose_add, hH₀, hherm D hD]
  have hS : ((1 : Matrix n n ℂ) + P t₀ * q * (P t₀)ᴴ)ᴴ = 1 + P t₀ * q * (P t₀)ᴴ := by
    rw [Matrix.conjTranspose_add, Matrix.conjTranspose_one, hherm q hq]
  have hgen := generalized_hellmann_feynman (fun t => H₀ t + P t * D * (P t)ᴴ)
    (fun t => 1 + P t * q * (P t)ᴴ) _ _ ψ ψ' t₀ ε hHd hSd hψd hH hS heig hnorm
  refine hgen.congr_deriv ?_
  have hDform := projector_derivative_form (P t₀) P' D hD (ψ t₀)
  have hqform := projector_derivative_form (P t₀) P' q hq (ψ t₀)
  have hsmul : ((ε : ℂ) • q) *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀) = (ε : ℂ) • (q *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀)) := by
    ext i
    simp only [Matrix.mulVec, dotProduct, Matrix.smul_apply, Pi.smul_apply, smul_eq_mul,
      Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring_nf
  rw [Matrix.add_mulVec, innerC_add_right, hDform, hqform, Matrix.sub_mulVec,
    hsmul, innerC_sub_right, innerC_smul_right]
  have hre : ((innerC (P'ᴴ *ᵥ ψ t₀) (D *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀))
      - (ε : ℂ) * innerC (P'ᴴ *ᵥ ψ t₀) (q *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀))).re)
      = (innerC (P'ᴴ *ᵥ ψ t₀) (D *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀))).re
        - ε * (innerC (P'ᴴ *ᵥ ψ t₀) (q *ᵥ ((P t₀)ᴴ *ᵥ ψ t₀))).re := by
    rw [Complex.sub_re, Complex.re_ofReal_mul]
  rw [hre]
  push_cast
  ring

#print axioms generalized_hellmann_feynman
#print axioms hasDerivAt_innerC_form
#print axioms hasDerivAt_projector_operator
#print axioms projector_derivative_form
#print axioms uspp_force_kernel

end BaandiMath.UsppPaw
