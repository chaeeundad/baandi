import Mathlib

/-!
# BAANDI USPP-S2 — overlap, generalized Rayleigh–Ritz and augmentation (Lean L1–L3)

Level-1 statements behind ADR 0067 decisions 5–7 and
`docs/roadmap/uspp-paw-design.md` sections 5.2, 6.2 and 7.2, mapped to Rust in
`docs/research/extensible-dft/formal-verification-map.md` (rows L1–L3):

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

Status: written 2026-12-01 (USPP-S2c); built and audited with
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

end BaandiMath.UsppPaw
