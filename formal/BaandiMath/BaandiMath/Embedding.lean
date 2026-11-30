import BaandiMath.Solvation

/-!
# BAANDI Track C (Electrostatic QM/MM, DFT-CES(2) & Subtractive QM/MLIP) — Formal Verification

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 physical, algebraic, and
variational guarantees in `docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md`
and `docs/research/extensible-dft/qmmm-dft-ces-theory-and-architecture.md` (mapped
hypothesis-by-hypothesis to Rust/Python in
`docs/research/extensible-dft/formal-verification-map.md`, Section 1.8):

1. **Pillar 1 — Pairwise Newton's Third Law & Reciprocal Force Sign**
   (`qmmm_pairwise_newton_third_law`, `qmmm_reciprocal_force_signs`):
   - Exact term-by-term and global force cancellation `∑ I, F_QM I + ∑ a, F_MM a = 0` for
     any antisymmetric 3D pairwise kernel `f (-u) = -f u`, plus MM–MM exclusion invariance
     of `F_QM` and vanishing net internal MM–MM force.
   - Exact `HasDerivAt` opposite reciprocal force signs on `cos (g * (r_I - r_a))`.
2. **Pillar 1 — Zero-Embedding Reduction & `G = 0` Gaussian Smearing Invariance**
   (`qmmm_zero_embedding_reduction`, `qmmm_smearing_g0_invariance`):
   - Exact vanishing of `alphaMM`, potentials, energies, and forces when `∀ a, q a = 0`.
   - Exact `sigma`-invariance of `V_MM = -phi_tilde + alpha_MM` outside MM cores and exact
     total embedding energy invariance for BOTH neutral (`N_e = Q_ion`) and charged
     (`N_e ≠ Q_ion`) QM subsystems, plus the exact unreconciled charged-cell discrepancy.
3. **Pillars 1 & 2 — Linear Embedding Variational Derivative, Zero Bregman Remainder &
   Band-Form Identity** (`embedding_linear_bregman_zero`, `embedding_band_form_identity`):
   - Exact `HasDerivAt` Gateaux derivative `⟨dn, V_ext⟩`, exact zero Bregman remainder,
     and ADR 0017 electrostatic sign involution `⟨-n, phi_MM⟩ = ⟨n, -phi_MM⟩` for static
     `V_ext = -phi_MM + V_Pauli`.
   - Exact `E_direct = E_band_form` and zero embedding Bregman remainder in Harris–Foulkes
     when `V_ext` enters `H_KS` outside `V_Hxc` double counting.
4. **Pillar 2 — DFT-CES Neutral Zero-Mode Invariance & Spectral Force Identity**
   (`dft_ces_neutral_zero_mode_invariance`, `dft_ces_spectral_force_hasDerivAt`):
   - Exact invariance of `E_el_MM + E_ion_MM` under `phi_MM ↦ phi_MM + c` whenever QM is
     neutral (`⟨n_e, 1⟩ = ∑ I, Z I`), preserving `V_Pauli(G = 0)`.
   - Exact `HasDerivAt` proof that `-d/dr (Z * phi(r))` for a finite Fourier sum
     `phi(r) = ∑ k, (pr k * cos (g k * r) - pi k * sin (g k * r))` equals the discrete
     spectral force `-Z * ∑ k, g k * Im(conj(phi_k) * exp(-i g_k r))`.
5. **Pillar 3 — Subtractive ONIOM Exact Identities** (`subtractive_zero_mismatch_identity`,
   `subtractive_full_qm_limit`, `subtractive_link_atom_chain_rule`):
   - Exact zero-mismatch reduction (`E_high = E_low ⇒ E_tot = E_low_full`, `F_tot = F_low_full`),
     exact full-QM limit (`n_M = 0, n_L = 0 ⇒ E_tot = E_high_full`, `F_tot = F_high_full`),
     and exact `HasDerivAt` directional-derivative chain rule supporting multi-bond shared
     frontier atoms (`qHost`, `mHost` non-injective).
6. **Pillar 3 — Link-Atom Linear Momentum & 3D Torque Conservation**
   (`link_atom_momentum_conservation`, `link_atom_torque_conservation`):
   - For arbitrary `g : Fin n_L → ℝ` and `R_L l = (1 - g l) • R_Q (qHost l) + g l • R_M (mHost l)`,
     exact total linear momentum conservation `∑ A, F_total A = 0` AND exact 3D cross-product
     angular momentum / torque conservation `∑ A, cross3 (R A) (F_total A) = 0`.

All theorems are proved with zero `sorry` and zero custom `axiom` declarations.
-/

namespace BaandiMath.Embedding

open BaandiMath.Solvation

/-!
## Shared 3D Vector, Cross-Product & Indicator-Sum Primitives
-/

/-- 3D Cartesian vector represented as `Fin 3 → ℝ`. -/
abbrev Vec3 := Fin 3 → ℝ

/-- Exact 3D Euclidean cross product `a × b` on `Vec3 = Fin 3 → ℝ`. -/
def cross3 (a b : Vec3) (c : Fin 3) : ℝ :=
  match c.val with
  | 0 => a 1 * b 2 - a 2 * b 1
  | 1 => a 2 * b 0 - a 0 * b 2
  | _ => a 0 * b 1 - a 1 * b 0

theorem cross3_zero_right (a : Vec3) (c : Fin 3) :
    cross3 a (fun _ => 0) c = 0 := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change a 1 * 0 - a 2 * 0 = 0
    ring
  · change a 2 * 0 - a 0 * 0 = 0
    ring
  · change a 0 * 0 - a 1 * 0 = 0
    ring
  · omega

theorem cross3_add_left (a1 a2 b : Vec3) (c : Fin 3) :
    cross3 (fun k => a1 k + a2 k) b c = cross3 a1 b c + cross3 a2 b c := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change (a1 1 + a2 1) * b 2 - (a1 2 + a2 2) * b 1 =
      (a1 1 * b 2 - a1 2 * b 1) + (a2 1 * b 2 - a2 2 * b 1)
    ring
  · change (a1 2 + a2 2) * b 0 - (a1 0 + a2 0) * b 2 =
      (a1 2 * b 0 - a1 0 * b 2) + (a2 2 * b 0 - a2 0 * b 2)
    ring
  · change (a1 0 + a2 0) * b 1 - (a1 1 + a2 1) * b 0 =
      (a1 0 * b 1 - a1 1 * b 0) + (a2 0 * b 1 - a2 1 * b 0)
    ring
  · omega

theorem cross3_add_right (a b1 b2 : Vec3) (c : Fin 3) :
    cross3 a (fun k => b1 k + b2 k) c = cross3 a b1 c + cross3 a b2 c := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change a 1 * (b1 2 + b2 2) - a 2 * (b1 1 + b2 1) =
      (a 1 * b1 2 - a 2 * b1 1) + (a 1 * b2 2 - a 2 * b2 1)
    ring
  · change a 2 * (b1 0 + b2 0) - a 0 * (b1 2 + b2 2) =
      (a 2 * b1 0 - a 0 * b1 2) + (a 2 * b2 0 - a 0 * b2 2)
    ring
  · change a 0 * (b1 1 + b2 1) - a 1 * (b1 0 + b2 0) =
      (a 0 * b1 1 - a 1 * b1 0) + (a 0 * b2 1 - a 1 * b2 0)
    ring
  · omega

theorem cross3_sub_right (a b1 b2 : Vec3) (c : Fin 3) :
    cross3 a (fun k => b1 k - b2 k) c = cross3 a b1 c - cross3 a b2 c := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change a 1 * (b1 2 - b2 2) - a 2 * (b1 1 - b2 1) =
      (a 1 * b1 2 - a 2 * b1 1) - (a 1 * b2 2 - a 2 * b2 1)
    ring
  · change a 2 * (b1 0 - b2 0) - a 0 * (b1 2 - b2 2) =
      (a 2 * b1 0 - a 0 * b1 2) - (a 2 * b2 0 - a 0 * b2 2)
    ring
  · change a 0 * (b1 1 - b2 1) - a 1 * (b1 0 - b2 0) =
      (a 0 * b1 1 - a 1 * b1 0) - (a 0 * b2 1 - a 1 * b2 0)
    ring
  · omega

theorem cross3_smul_left (s : ℝ) (a b : Vec3) (c : Fin 3) :
    cross3 (fun k => s * a k) b c = s * cross3 a b c := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change (s * a 1) * b 2 - (s * a 2) * b 1 = s * (a 1 * b 2 - a 2 * b 1)
    ring
  · change (s * a 2) * b 0 - (s * a 0) * b 2 = s * (a 2 * b 0 - a 0 * b 2)
    ring
  · change (s * a 0) * b 1 - (s * a 1) * b 0 = s * (a 0 * b 1 - a 1 * b 0)
    ring
  · omega

theorem cross3_smul_right (s : ℝ) (a b : Vec3) (c : Fin 3) :
    cross3 a (fun k => s * b k) c = s * cross3 a b c := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change a 1 * (s * b 2) - a 2 * (s * b 1) = s * (a 1 * b 2 - a 2 * b 1)
    ring
  · change a 2 * (s * b 0) - a 0 * (s * b 2) = s * (a 2 * b 0 - a 0 * b 2)
    ring
  · change a 0 * (s * b 1) - a 1 * (s * b 0) = s * (a 0 * b 1 - a 1 * b 0)
    ring
  · omega

theorem cross3_sum_right {m : ℕ} (a : Vec3) (F : Fin m → Vec3) (c : Fin 3) :
    cross3 a (fun k => ∑ l : Fin m, F l k) c = ∑ l : Fin m, cross3 a (F l) c := by
  rcases c with ⟨c_val, hc⟩
  rcases c_val with _ | _ | _ | n
  · change a 1 * (∑ l : Fin m, F l 2) - a 2 * (∑ l : Fin m, F l 1) =
      ∑ l : Fin m, (a 1 * F l 2 - a 2 * F l 1)
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  · change a 2 * (∑ l : Fin m, F l 0) - a 0 * (∑ l : Fin m, F l 2) =
      ∑ l : Fin m, (a 2 * F l 0 - a 0 * F l 2)
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  · change a 0 * (∑ l : Fin m, F l 1) - a 1 * (∑ l : Fin m, F l 0) =
      ∑ l : Fin m, (a 0 * F l 1 - a 1 * F l 0)
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  · omega

theorem cross3_ite_right (a b : Vec3) (p : Prop) [Decidable p] (c : Fin 3) :
    cross3 a (fun k => if p then b k else 0) c = if p then cross3 a b c else 0 := by
  by_cases hp : p
  · rw [if_pos hp]
    have hfun : (fun k => if p then b k else (0 : ℝ)) = b := by
      funext k
      exact if_pos hp
    rw [hfun]
  · rw [if_neg hp]
    have hfun : (fun k => if p then b k else (0 : ℝ)) = fun _ => 0 := by
      funext k
      exact if_neg hp
    rw [hfun]
    exact cross3_zero_right a c

private theorem sum_ite_host_single {n_host : ℕ} (a : Fin n_host) (f : Fin n_host → ℝ) :
    (∑ h : Fin n_host, if a = h then f h else 0) = f a := by
  calc
    (∑ h : Fin n_host, if a = h then f h else 0)
      = if a = a then f a else 0 := by
          apply Finset.sum_eq_single a
          · intro h _ hne
            exact if_neg (Ne.symm hne)
          · intro habs
            exact absurd (Finset.mem_univ a) habs
    _ = f a := if_pos rfl

private theorem sum_indicator_mul {n_host n_link : ℕ}
    (host : Fin n_link → Fin n_host) (w : Fin n_link → ℝ) (v : Fin n_host → ℝ) :
    (∑ h : Fin n_host, (∑ l : Fin n_link, if host l = h then w l else 0) * v h) =
      ∑ l : Fin n_link, w l * v (host l) := by
  calc
    ∑ h : Fin n_host, (∑ l : Fin n_link, if host l = h then w l else 0) * v h
      = ∑ h : Fin n_host, ∑ l : Fin n_link,
          if host l = h then w l * v h else 0 := by
          apply Finset.sum_congr rfl
          intro h _
          rw [mul_comm, Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro l _
          split_ifs <;> ring
    _ = ∑ l : Fin n_link, ∑ h : Fin n_host,
          if host l = h then w l * v h else 0 := Finset.sum_comm
    _ = ∑ l : Fin n_link, w l * v (host l) := by
          apply Finset.sum_congr rfl
          intro l _
          exact sum_ite_host_single (host l) (fun h => w l * v h)

private theorem sum_indicator_plain {n_host n_link : ℕ}
    (host : Fin n_link → Fin n_host) (w : Fin n_link → ℝ) :
    (∑ h : Fin n_host, ∑ l : Fin n_link, if host l = h then w l else 0) =
      ∑ l : Fin n_link, w l := by
  calc
    (∑ h : Fin n_host, ∑ l : Fin n_link, if host l = h then w l else (0 : ℝ))
      = ∑ l : Fin n_link, ∑ h : Fin n_host, if host l = h then w l else (0 : ℝ) := Finset.sum_comm
    _ = ∑ l : Fin n_link, w l := by
          apply Finset.sum_congr rfl
          intro l _
          exact sum_ite_host_single (host l) (fun _ => w l)

/-!
## Section 1: Pillar 1 — Pairwise Newton's Third Law & Reciprocal Force Sign
-/

/-- Exact pairwise Newton's third law and MM–MM exclusion invariance for periodic QM/MM:
for finite QM sites `Fin n_qm`, MM sites `Fin n_mm`, and any antisymmetric 3D pairwise
kernel `f (-u) = -f u`:
1. Each QM–MM pair `(I, a)` exerts exact equal-and-opposite forces,
2. Total QM + MM force vanishes identically in every Cartesian direction:
   `∑ I, F_QM I + ∑ a, F_MM a = 0`,
3. Adding or excluding any QM-independent MM–MM energy `E_mm_mm` leaves the QM
   directional derivative (hence `F_QM`) identically invariant,
4. Any antisymmetric internal MM–MM pairwise force sums to zero over `Fin n_mm`. -/
theorem qmmm_pairwise_newton_third_law {n_qm n_mm : ℕ}
    (R_QM : Fin n_qm → Vec3) (R_MM : Fin n_mm → Vec3)
    (Z : Fin n_qm → ℝ) (q : Fin n_mm → ℝ)
    (f : Vec3 → Vec3)
    (hf_anti : ∀ u c, f (fun k => -u k) c = -f u c) :
    let F_QM : Fin n_qm → Vec3 := fun I c =>
      ∑ a : Fin n_mm, Z I * q a * f (fun k => R_QM I k - R_MM a k) c
    let F_MM : Fin n_mm → Vec3 := fun a c =>
      ∑ I : Fin n_qm, q a * Z I * f (fun k => R_MM a k - R_QM I k) c
    (∀ I a c,
      Z I * q a * f (fun k => R_QM I k - R_MM a k) c +
        q a * Z I * f (fun k => R_MM a k - R_QM I k) c = 0) ∧
    (∀ c, (∑ I : Fin n_qm, F_QM I c) + (∑ a : Fin n_mm, F_MM a c) = 0) ∧
    (∀ (E_qmmm : ℝ → ℝ) (d E_mm_mm : ℝ),
      HasDerivAt E_qmmm d 0 →
      HasDerivAt (fun t => E_qmmm t + E_mm_mm) d 0) ∧
    (∀ (f_mm : Vec3 → Vec3), (∀ u c, f_mm (fun k => -u k) c = -f_mm u c) →
      ∀ c, (∑ a : Fin n_mm, ∑ b : Fin n_mm,
        q a * q b * f_mm (fun k => R_MM a k - R_MM b k) c) = 0) := by
  dsimp only
  have hpair : ∀ I a c,
      Z I * q a * f (fun k => R_QM I k - R_MM a k) c +
        q a * Z I * f (fun k => R_MM a k - R_QM I k) c = 0 := by
    intro I a c
    have hneg : (fun k => R_MM a k - R_QM I k) = fun k => -(R_QM I k - R_MM a k) := by
      funext k
      ring
    rw [hneg, hf_anti]
    ring
  refine ⟨hpair, ?_, ?_, ?_⟩
  · intro c
    have hswap :
        (∑ a : Fin n_mm, ∑ I : Fin n_qm,
          q a * Z I * f (fun k => R_MM a k - R_QM I k) c) =
        ∑ I : Fin n_qm, ∑ a : Fin n_mm,
          q a * Z I * f (fun k => R_MM a k - R_QM I k) c :=
      Finset.sum_comm
    rw [hswap, ← Finset.sum_add_distrib]
    calc
      ∑ I : Fin n_qm,
          ((∑ a : Fin n_mm, Z I * q a * f (fun k => R_QM I k - R_MM a k) c) +
            ∑ a : Fin n_mm, q a * Z I * f (fun k => R_MM a k - R_QM I k) c)
        = ∑ _I : Fin n_qm, (0 : ℝ) := by
            apply Finset.sum_congr rfl
            intro I _
            rw [← Finset.sum_add_distrib]
            calc
              ∑ a : Fin n_mm,
                  (Z I * q a * f (fun k => R_QM I k - R_MM a k) c +
                    q a * Z I * f (fun k => R_MM a k - R_QM I k) c)
                = ∑ _a : Fin n_mm, (0 : ℝ) := by
                    apply Finset.sum_congr rfl
                    intro a _
                    exact hpair I a c
              _ = 0 := Finset.sum_const_zero
      _ = 0 := Finset.sum_const_zero
  · intro E_qmmm d E_mm_mm hE
    have hfun : (fun t : ℝ => E_qmmm t + E_mm_mm) = fun t : ℝ => E_mm_mm + E_qmmm t := by
      funext t
      ring
    rw [hfun]
    simpa using hE.const_add E_mm_mm
  · intro f_mm hf_mm c
    set S : ℝ :=
      ∑ a : Fin n_mm, ∑ b : Fin n_mm, q a * q b * f_mm (fun k => R_MM a k - R_MM b k) c
    have hS : S = -S := by
      calc
        S = ∑ b : Fin n_mm, ∑ a : Fin n_mm,
              q a * q b * f_mm (fun k => R_MM a k - R_MM b k) c := Finset.sum_comm
        _ = ∑ a : Fin n_mm, ∑ b : Fin n_mm,
              -(q a * q b * f_mm (fun k => R_MM a k - R_MM b k) c) := by
              apply Finset.sum_congr rfl
              intro a _
              apply Finset.sum_congr rfl
              intro b _
              have hneg : (fun k => R_MM b k - R_MM a k) =
                  fun k => -(R_MM a k - R_MM b k) := by
                funext k
                ring
              rw [hneg, hf_mm]
              ring
        _ = ∑ a : Fin n_mm, -(∑ b : Fin n_mm,
              q a * q b * f_mm (fun k => R_MM a k - R_MM b k) c) := by
              apply Finset.sum_congr rfl
              intro a _
              rw [Finset.sum_neg_distrib]
        _ = -S := by rw [Finset.sum_neg_distrib]
    linarith

/-- Analytic `HasDerivAt` reciprocal-space Ewald cross-term force signs on
`cos (g * (r_I - r_a))`: differentiating `-cos(g * (r_I - r_a))` with respect to `r_I`
yields `+g * sin(g * (r_I - r_a))` while differentiating with respect to `r_a` yields
`-g * sin(g * (r_I - r_a))`, cancelling identically for every Fourier weight `w`. -/
theorem qmmm_reciprocal_force_signs (w g r_I r_a : ℝ) :
    HasDerivAt (fun x => -Real.cos (g * (x - r_a)))
      (g * Real.sin (g * (r_I - r_a))) r_I ∧
    HasDerivAt (fun y => -Real.cos (g * (r_I - y)))
      (-(g * Real.sin (g * (r_I - r_a)))) r_a ∧
    HasDerivAt (fun x => -(w * Real.cos (g * (x - r_a))))
      (w * g * Real.sin (g * (r_I - r_a))) r_I ∧
    HasDerivAt (fun y => -(w * Real.cos (g * (r_I - y))))
      (-(w * g * Real.sin (g * (r_I - r_a)))) r_a ∧
    (w * g * Real.sin (g * (r_I - r_a)) + (-(w * g * Real.sin (g * (r_I - r_a)))) = 0) := by
  have hsubI : HasDerivAt (fun x => x - r_a) 1 r_I :=
    (hasDerivAt_id r_I).sub_const r_a
  have hmulI : HasDerivAt (fun x => g * (x - r_a)) (g * 1) r_I :=
    hsubI.const_mul g
  have hcosI :
      HasDerivAt (fun x => Real.cos (g * (x - r_a)))
        (-Real.sin (g * (r_I - r_a)) * (g * 1)) r_I := by
    simpa [Function.comp_def] using (Real.hasDerivAt_cos (g * (r_I - r_a))).comp r_I hmulI
  have hsubA : HasDerivAt (fun y => r_I - y) (-1) r_a := by
    simpa using (hasDerivAt_id r_a).const_sub r_I
  have hmulA : HasDerivAt (fun y => g * (r_I - y)) (g * (-1)) r_a :=
    hsubA.const_mul g
  have hcosA :
      HasDerivAt (fun y => Real.cos (g * (r_I - y)))
        (-Real.sin (g * (r_I - r_a)) * (g * (-1))) r_a := by
    simpa [Function.comp_def] using (Real.hasDerivAt_cos (g * (r_I - r_a))).comp r_a hmulA
  refine ⟨?_, ?_, ?_, ?_, by ring⟩
  · have hfun : (fun x => -Real.cos (g * (x - r_a))) =
        fun x => (-1 : ℝ) * Real.cos (g * (x - r_a)) := by
      funext x
      ring
    rw [hfun]
    convert hcosI.const_mul (-1 : ℝ) using 1
    ring
  · have hfun : (fun y => -Real.cos (g * (r_I - y))) =
        fun y => (-1 : ℝ) * Real.cos (g * (r_I - y)) := by
      funext y
      ring
    rw [hfun]
    convert hcosA.const_mul (-1 : ℝ) using 1
    ring
  · have hfun : (fun x => -(w * Real.cos (g * (x - r_a)))) =
        fun x => (-w) * Real.cos (g * (x - r_a)) := by
      funext x
      ring
    rw [hfun]
    convert hcosI.const_mul (-w) using 1
    ring
  · have hfun : (fun y => -(w * Real.cos (g * (r_I - y)))) =
        fun y => (-w) * Real.cos (g * (r_I - y)) := by
      funext y
      ring
    rw [hfun]
    convert hcosA.const_mul (-w) using 1
    ring

/-!
## Section 2: Pillar 1 — Zero-Embedding Reduction & `G = 0` Gaussian Smearing Invariance
-/

/-- Exact `G = 0` Gaussian smearing reconciliation offset for MM sites:
`α_MM = (2 * π / Ω) * ∑ a, q_a * σ_a^2`. -/
noncomputable def alphaMM {n_mm : ℕ} (vol : ℝ) (q sigma : Fin n_mm → ℝ) : ℝ :=
  (2 * Real.pi / vol) * ∑ a : Fin n_mm, q a * (sigma a) ^ 2

/-- Exact zero-embedding reduction: when all MM charges vanish (`∀ a, q a = 0`),
`alphaMM = 0`, the total MM charge vanishes, the grid potential `V_MM` vanishes
pointwise, and all MM energies (`E_el_MM`, `E_ion_MM`, `E_el_MM + E_ion_MM`) and
pairwise forces (`F_QM`, `F_MM`) vanish identically. -/
theorem qmmm_zero_embedding_reduction {n n_qm n_mm : ℕ}
    (dv vol : ℝ)
    (q sigma : Fin n_mm → ℝ)
    (n_e : Fin n → ℝ) (Z : Fin n_qm → ℝ)
    (phi_kernel : Fin n_mm → Fin n → ℝ)
    (ewald_kernel : Fin n_qm → Fin n_mm → ℝ)
    (f_qm : Fin n_qm → Fin n_mm → Vec3)
    (f_mm : Fin n_mm → Fin n_qm → Vec3)
    (hq : ∀ a, q a = 0) :
    let alpha := alphaMM vol q sigma
    let phi_tilde : Fin n → ℝ := fun i => ∑ a : Fin n_mm, q a * phi_kernel a i
    let V_MM : Fin n → ℝ := fun i => -phi_tilde i + alpha
    let E_el_MM : ℝ := wdot dv n_e V_MM
    let E_ion_MM : ℝ := ∑ I : Fin n_qm, ∑ a : Fin n_mm, Z I * q a * ewald_kernel I a
    alpha = 0 ∧
    (∑ a : Fin n_mm, q a) = 0 ∧
    (∀ i, V_MM i = 0) ∧
    E_el_MM = 0 ∧
    E_ion_MM = 0 ∧
    E_el_MM + E_ion_MM = 0 ∧
    (∀ I c, (∑ a : Fin n_mm, Z I * q a * f_qm I a c) = 0) ∧
    (∀ a c, (∑ I : Fin n_qm, q a * Z I * f_mm a I c) = 0) := by
  dsimp only
  have halpha : alphaMM vol q sigma = 0 := by
    unfold alphaMM
    have hsum : ∑ a : Fin n_mm, q a * (sigma a) ^ 2 = 0 := by
      calc
        ∑ a : Fin n_mm, q a * (sigma a) ^ 2
          = ∑ _a : Fin n_mm, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro a _
              rw [hq a]
              ring
        _ = 0 := Finset.sum_const_zero
    rw [hsum, mul_zero]
  have hQmm : (∑ a : Fin n_mm, q a) = 0 := by
    calc
      ∑ a : Fin n_mm, q a
        = ∑ _a : Fin n_mm, (0 : ℝ) := by
            apply Finset.sum_congr rfl
            intro a _
            exact hq a
      _ = 0 := Finset.sum_const_zero
  have hV : ∀ i : Fin n, -(∑ a : Fin n_mm, q a * phi_kernel a i) + alphaMM vol q sigma = 0 := by
    intro i
    have hphi : ∑ a : Fin n_mm, q a * phi_kernel a i = 0 := by
      calc
        ∑ a : Fin n_mm, q a * phi_kernel a i
          = ∑ _a : Fin n_mm, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro a _
              rw [hq a]
              ring
        _ = 0 := Finset.sum_const_zero
    rw [hphi, halpha]
    ring
  have hE_el :
      wdot dv n_e (fun i => -(∑ a : Fin n_mm, q a * phi_kernel a i) + alphaMM vol q sigma) = 0 := by
    unfold wdot
    have hsum :
        ∑ i : Fin n,
          n_e i * (-(∑ a : Fin n_mm, q a * phi_kernel a i) + alphaMM vol q sigma) = 0 := by
      calc
        ∑ i : Fin n,
            n_e i * (-(∑ a : Fin n_mm, q a * phi_kernel a i) + alphaMM vol q sigma)
          = ∑ _i : Fin n, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro i _
              rw [hV i, mul_zero]
        _ = 0 := Finset.sum_const_zero
    rw [hsum, mul_zero]
  have hE_ion :
      (∑ I : Fin n_qm, ∑ a : Fin n_mm, Z I * q a * ewald_kernel I a) = 0 := by
    calc
      ∑ I : Fin n_qm, ∑ a : Fin n_mm, Z I * q a * ewald_kernel I a
        = ∑ _I : Fin n_qm, (0 : ℝ) := by
            apply Finset.sum_congr rfl
            intro I _
            calc
              ∑ a : Fin n_mm, Z I * q a * ewald_kernel I a
                = ∑ _a : Fin n_mm, (0 : ℝ) := by
                    apply Finset.sum_congr rfl
                    intro a _
                    rw [hq a]
                    ring
              _ = 0 := Finset.sum_const_zero
      _ = 0 := Finset.sum_const_zero
  refine ⟨halpha, hQmm, hV, hE_el, hE_ion, by rw [hE_el, hE_ion, add_zero], ?_, ?_⟩
  · intro I c
    calc
      ∑ a : Fin n_mm, Z I * q a * f_qm I a c
        = ∑ _a : Fin n_mm, (0 : ℝ) := by
            apply Finset.sum_congr rfl
            intro a _
            rw [hq a]
            ring
      _ = 0 := Finset.sum_const_zero
  · intro a c
    calc
      ∑ I : Fin n_qm, q a * Z I * f_mm a I c
        = ∑ _I : Fin n_qm, (0 : ℝ) := by
            apply Finset.sum_congr rfl
            intro I _
            rw [hq a]
            ring
      _ = 0 := Finset.sum_const_zero

/-- Exact `G = 0` Gaussian smearing-width invariance for BOTH neutral (`N_e = Q_ion`) and
charged (`N_e ≠ Q_ion`) QM subsystems:

Outside the MM Gaussian cores (Newton shell theorem), the zero-mean periodic MM potentials
`phi_tilde1`, `phi_tilde2` for two smearing widths `sigma1`, `sigma2` differ by the exact
constant `alphaMM vol q sigma2 - alphaMM vol q sigma1`. Consequently, with the reconciled
potentials `V_MM = -phi_tilde + alphaMM` (electrons) and `phi_ion_rec = phi_ion - alphaMM`
(QM ions):
1. `V_MM` is pointwise `sigma`-invariant everywhere outside MM cores,
2. Electron–MM energy `E_el_MM = ⟨n_e, V_MM⟩` is strictly `sigma`-invariant (arbitrary `N_e`),
3. QM-ion–MM energy `E_ion_MM = ∑ I, Z I * (phi_ion I - alphaMM)` is strictly `sigma`-invariant,
4. Total embedding energy `E_el_MM + E_ion_MM` is strictly `sigma`-invariant for BOTH
   neutral and charged QM subsystems,
5. Without `alphaMM`, the unreconciled energy shifts by `(Q_ion - N_e) * (alpha2 - alpha1)`,
   confirming why `alphaMM` is strictly required for charged QM cells. -/
theorem qmmm_smearing_g0_invariance {n n_qm n_mm : ℕ}
    (dv vol : ℝ)
    (q sigma1 sigma2 : Fin n_mm → ℝ)
    (phi_tilde1 phi_tilde2 n_e : Fin n → ℝ)
    (phi_ion1 phi_ion2 Z : Fin n_qm → ℝ)
    (h_shell_grid : ∀ i, n_e i ≠ 0 →
      phi_tilde2 i - phi_tilde1 i = alphaMM vol q sigma2 - alphaMM vol q sigma1)
    (h_shell_ions : ∀ I,
      phi_ion2 I - phi_ion1 I = alphaMM vol q sigma2 - alphaMM vol q sigma1) :
    let alpha1 := alphaMM vol q sigma1
    let alpha2 := alphaMM vol q sigma2
    let V_MM1 : Fin n → ℝ := fun i => -phi_tilde1 i + alpha1
    let V_MM2 : Fin n → ℝ := fun i => -phi_tilde2 i + alpha2
    (∀ i, phi_tilde2 i - phi_tilde1 i = alpha2 - alpha1 → V_MM2 i = V_MM1 i) ∧
    (wdot dv n_e V_MM2 = wdot dv n_e V_MM1) ∧
    ((∑ I : Fin n_qm, Z I * (phi_ion2 I - alpha2)) =
      ∑ I : Fin n_qm, Z I * (phi_ion1 I - alpha1)) ∧
    (wdot dv n_e V_MM2 + (∑ I : Fin n_qm, Z I * (phi_ion2 I - alpha2)) =
      wdot dv n_e V_MM1 + (∑ I : Fin n_qm, Z I * (phi_ion1 I - alpha1))) ∧
    ((wdot dv n_e (fun i => -phi_tilde2 i) + ∑ I : Fin n_qm, Z I * phi_ion2 I) -
      (wdot dv n_e (fun i => -phi_tilde1 i) + ∑ I : Fin n_qm, Z I * phi_ion1 I) =
      ((∑ I : Fin n_qm, Z I) - wdot dv n_e (fun _ => 1)) * (alpha2 - alpha1)) := by
  dsimp only
  set alpha1 : ℝ := alphaMM vol q sigma1
  set alpha2 : ℝ := alphaMM vol q sigma2
  have hpt : ∀ i, phi_tilde2 i - phi_tilde1 i = alpha2 - alpha1 →
      -phi_tilde2 i + alpha2 = -phi_tilde1 i + alpha1 := by
    intro i hs
    linarith
  have h_el :
      wdot dv n_e (fun i => -phi_tilde2 i + alpha2) =
        wdot dv n_e (fun i => -phi_tilde1 i + alpha1) := by
    unfold wdot
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    by_cases hni : n_e i = 0
    · rw [hni]
      ring
    · dsimp only
      rw [hpt i (h_shell_grid i hni)]
  have h_ion :
      (∑ I : Fin n_qm, Z I * (phi_ion2 I - alpha2)) =
        ∑ I : Fin n_qm, Z I * (phi_ion1 I - alpha1) := by
    apply Finset.sum_congr rfl
    intro I _
    have hs : phi_ion2 I - alpha2 = phi_ion1 I - alpha1 := by
      linarith [h_shell_ions I]
    rw [hs]
  have h_tot :
      wdot dv n_e (fun i => -phi_tilde2 i + alpha2) +
          (∑ I : Fin n_qm, Z I * (phi_ion2 I - alpha2)) =
        wdot dv n_e (fun i => -phi_tilde1 i + alpha1) +
          (∑ I : Fin n_qm, Z I * (phi_ion1 I - alpha1)) := by
    rw [h_el, h_ion]
  have h_unrec_el :
      wdot dv n_e (fun i => -phi_tilde2 i) - wdot dv n_e (fun i => -phi_tilde1 i) =
        -(wdot dv n_e (fun _ => 1) * (alpha2 - alpha1)) := by
    rw [← wdot_sub_right]
    have hfun :
        wdot dv n_e (fun i => -phi_tilde2 i - -phi_tilde1 i) =
          wdot dv n_e (fun _ => -(alpha2 - alpha1) * (1 : ℝ)) := by
      unfold wdot
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      by_cases hni : n_e i = 0
      · rw [hni]
        ring
      · have hs : -phi_tilde2 i - -phi_tilde1 i = -(alpha2 - alpha1) * 1 := by
          linarith [h_shell_grid i hni]
        dsimp only
        rw [hs]
    rw [hfun, wdot_smul_right]
    ring
  have h_unrec_ion :
      (∑ I : Fin n_qm, Z I * phi_ion2 I) - (∑ I : Fin n_qm, Z I * phi_ion1 I) =
        (∑ I : Fin n_qm, Z I) * (alpha2 - alpha1) := by
    rw [← Finset.sum_sub_distrib, mul_comm (∑ I : Fin n_qm, Z I) (alpha2 - alpha1), Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro I _
    have h1 : Z I * phi_ion2 I - Z I * phi_ion1 I = Z I * (phi_ion2 I - phi_ion1 I) := by ring
    rw [h1, h_shell_ions I]
    ring
  refine ⟨hpt, h_el, h_ion, h_tot, ?_⟩
  calc
    (wdot dv n_e (fun i => -phi_tilde2 i) + ∑ I : Fin n_qm, Z I * phi_ion2 I) -
        (wdot dv n_e (fun i => -phi_tilde1 i) + ∑ I : Fin n_qm, Z I * phi_ion1 I)
      = (wdot dv n_e (fun i => -phi_tilde2 i) - wdot dv n_e (fun i => -phi_tilde1 i)) +
          ((∑ I : Fin n_qm, Z I * phi_ion2 I) - ∑ I : Fin n_qm, Z I * phi_ion1 I) := by ring
    _ = -(wdot dv n_e (fun _ => 1) * (alpha2 - alpha1)) +
          (∑ I : Fin n_qm, Z I) * (alpha2 - alpha1) := by rw [h_unrec_el, h_unrec_ion]
    _ = ((∑ I : Fin n_qm, Z I) - wdot dv n_e (fun _ => 1)) * (alpha2 - alpha1) := by ring

/-!
## Section 3: Pillars 1 & 2 — Linear Embedding Variational Derivative, Zero Bregman & Band-Form
-/

/-- Static linear external embedding potential entering `H_KS`:
`V_ext(r) = -phi_MM(r) + V_Pauli(r)` (electron potential energy in Ha). -/
def vExtGrid {n : ℕ} (phi_mm v_pauli : Fin n → ℝ) (i : Fin n) : ℝ :=
  -phi_mm i + v_pauli i

/-- Linear external embedding electron energy functional `E_ext[n] = ⟨n, V_ext⟩`. -/
def eExtGrid {n : ℕ} (dv : ℝ) (phi_mm v_pauli n_e : Fin n → ℝ) : ℝ :=
  wdot dv n_e (vExtGrid phi_mm v_pauli)

/-- Linear embedding variational derivative, exact zero Bregman remainder, and ADR 0017
electrostatic sign involution for static `V_ext = -phi_MM + V_Pauli` and
`E_ext[n] = wdot dv n V_ext`:
1. Exact `HasDerivAt` Gateaux derivative `d/dt E_ext[n_in + t dn]|_{t=0} = ⟨dn, V_ext⟩`,
2. Exact zero Bregman remainder `E_ext[n_out] - E_ext[n_in] - ⟨n_out - n_in, V_ext⟩ = 0`,
3. Electrostatic sign involution `⟨-n, phi_MM⟩ = ⟨n, -phi_MM⟩`,
4. Exact additive decomposition `E_ext[n] = ⟨-n, phi_MM⟩ + ⟨n, V_Pauli⟩`. -/
theorem embedding_linear_bregman_zero {n : ℕ} (dv : ℝ)
    (phi_mm v_pauli n_in n_out dn : Fin n → ℝ) :
    let V_ext := vExtGrid phi_mm v_pauli
    HasDerivAt (fun t : ℝ => eExtGrid dv phi_mm v_pauli (fun i => n_in i + t * dn i))
      (wdot dv dn V_ext) 0 ∧
    (eExtGrid dv phi_mm v_pauli n_out - eExtGrid dv phi_mm v_pauli n_in -
      wdot dv (fun i => n_out i - n_in i) V_ext = 0) ∧
    (wdot dv (fun i => -n_in i) phi_mm = wdot dv n_in (fun i => -phi_mm i)) ∧
    (eExtGrid dv phi_mm v_pauli n_in =
      wdot dv (fun i => -n_in i) phi_mm + wdot dv n_in v_pauli) := by
  dsimp only
  set V_ext : Fin n → ℝ := vExtGrid phi_mm v_pauli
  have hderiv :
      HasDerivAt (fun t : ℝ => eExtGrid dv phi_mm v_pauli (fun i => n_in i + t * dn i))
        (wdot dv dn V_ext) 0 := by
    have hfun :
        (fun t : ℝ => eExtGrid dv phi_mm v_pauli (fun i => n_in i + t * dn i)) =
        (fun t : ℝ => wdot dv n_in V_ext + wdot dv dn V_ext * t) := by
      funext t
      unfold eExtGrid
      rw [wdot_add_left, wdot_smul_left]
      ring
    rw [hfun]
    have hlin :
        HasDerivAt (fun t : ℝ => wdot dv n_in V_ext + wdot dv dn V_ext * t)
          (wdot dv dn V_ext * 1) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (wdot dv dn V_ext)).const_add
        (wdot dv n_in V_ext)
    convert hlin using 1
    ring
  have hbreg :
      eExtGrid dv phi_mm v_pauli n_out - eExtGrid dv phi_mm v_pauli n_in -
        wdot dv (fun i => n_out i - n_in i) V_ext = 0 := by
    unfold eExtGrid
    rw [wdot_sub_left]
    ring
  have hsign : wdot dv (fun i => -n_in i) phi_mm = wdot dv n_in (fun i => -phi_mm i) :=
    (electrostatic_sign_involution dv n_in phi_mm).2.2
  have hdecomp :
      eExtGrid dv phi_mm v_pauli n_in =
        wdot dv (fun i => -n_in i) phi_mm + wdot dv n_in v_pauli := by
    unfold eExtGrid vExtGrid
    rw [wdot_add_right, hsign]
  exact ⟨hderiv, hbreg, hsign, hdecomp⟩

/-- Exact band-form and Harris–Foulkes identity when static `V_ext` enters `H_KS`
outside `V_Hxc` double counting:
1. `E_direct = E_band_form` identically (with `E_el_ext_out` already accounted for inside
   band energy `B`, and static `E_ion_ext` added alongside `E_ewald`),
2. `E_direct - E_HF = Q_H + Q_xc + delta_eig` (strictly zero embedding Bregman remainder),
3. Equivalence with explicitly subtracting and re-adding `ip_out_Vext = E_el_ext_out`. -/
theorem embedding_band_form_identity
    (B E_kin E_loc E_nl E_ewald E_ion_ext delta_eig : ℝ)
    (E_H_in E_H_out E_xc_in E_xc_out E_el_ext_in E_el_ext_out : ℝ)
    (ip_in_VH ip_out_VH ip_in_Vxc ip_out_Vxc ip_in_Vext ip_out_Vext : ℝ)
    (h_band : B = E_kin + E_loc + E_nl + ip_out_VH + ip_out_Vxc + E_el_ext_out - delta_eig)
    (h_hartree_homog : ip_in_VH = 2 * E_H_in)
    (h_ext_in : E_el_ext_in = ip_in_Vext)
    (h_ext_out : E_el_ext_out = ip_out_Vext) :
    let E_direct :=
      E_kin + E_loc + E_nl + E_H_out + E_xc_out + E_ewald + E_el_ext_out + E_ion_ext
    let E_band_form :=
      B - (ip_out_VH + ip_out_Vxc) + E_H_out + E_xc_out + E_ewald + E_ion_ext + delta_eig
    let E_band_form_explicit_dc :=
      B - (ip_out_VH + ip_out_Vxc + ip_out_Vext) +
        E_H_out + E_xc_out + E_el_ext_out + E_ewald + E_ion_ext + delta_eig
    let E_HF :=
      B - E_H_in + (E_xc_in - ip_in_Vxc) + E_ewald + E_ion_ext
    let Q_H := E_H_out - E_H_in - (ip_out_VH - ip_in_VH)
    let Q_xc := E_xc_out - E_xc_in - (ip_out_Vxc - ip_in_Vxc)
    let Q_ext := E_el_ext_out - E_el_ext_in - (ip_out_Vext - ip_in_Vext)
    E_direct = E_band_form ∧
    E_band_form = E_band_form_explicit_dc ∧
    Q_ext = 0 ∧
    E_direct - E_HF = Q_H + Q_xc + delta_eig := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h_band]
    ring
  · rw [h_ext_out]
    ring
  · rw [h_ext_in, h_ext_out]
    ring
  · rw [h_band, h_hartree_homog]
    ring

/-!
## Section 4: Pillar 2 — DFT-CES Neutral Zero-Mode Invariance & Spectral Force Identity
-/

/-- DFT-CES neutral zero-mode invariance: under any uniform shift `phi_MM ↦ phi_MM + c`
(holding `V_Pauli` fixed so `V_Pauli(G = 0)` is preserved), the total electrostatic
embedding energy `E_el_MM + E_ion_MM` shifts by `c * (Q_ion - N_e)` and is therefore
strictly invariant whenever the QM subsystem is electrically neutral
(`wdot dv n_e (fun _ => 1) = ∑ I, Z I`). -/
theorem dft_ces_neutral_zero_mode_invariance {n n_qm : ℕ}
    (dv c : ℝ)
    (n_e phi_mm v_pauli : Fin n → ℝ)
    (Z phi_ions : Fin n_qm → ℝ) :
    ((wdot dv n_e (fun i => -(phi_mm i + c)) + ∑ I : Fin n_qm, Z I * (phi_ions I + c)) -
      (wdot dv n_e (fun i => -phi_mm i) + ∑ I : Fin n_qm, Z I * phi_ions I) =
      c * ((∑ I : Fin n_qm, Z I) - wdot dv n_e (fun _ => 1))) ∧
    (wdot dv n_e (fun _ => 1) = (∑ I : Fin n_qm, Z I) →
      wdot dv n_e (fun i => -(phi_mm i + c)) + ∑ I : Fin n_qm, Z I * (phi_ions I + c) =
        wdot dv n_e (fun i => -phi_mm i) + ∑ I : Fin n_qm, Z I * phi_ions I) ∧
    (wdot dv n_e (fun _ => 1) = (∑ I : Fin n_qm, Z I) →
      wdot dv n_e (fun i => -(phi_mm i + c) + v_pauli i) +
          ∑ I : Fin n_qm, Z I * (phi_ions I + c) =
        wdot dv n_e (fun i => -phi_mm i + v_pauli i) +
          ∑ I : Fin n_qm, Z I * phi_ions I) := by
  have h_el_shift :
      wdot dv n_e (fun i => -(phi_mm i + c)) =
        wdot dv n_e (fun i => -phi_mm i) - c * wdot dv n_e (fun _ => 1) := by
    have hfun : (fun i : Fin n => -(phi_mm i + c)) =
        fun i => -phi_mm i - c * (1 : ℝ) := by
      funext i
      ring
    rw [hfun, wdot_sub_right, wdot_smul_right]
  have h_ion_shift :
      (∑ I : Fin n_qm, Z I * (phi_ions I + c)) =
        (∑ I : Fin n_qm, Z I * phi_ions I) + c * (∑ I : Fin n_qm, Z I) := by
    calc
      ∑ I : Fin n_qm, Z I * (phi_ions I + c)
        = ∑ I : Fin n_qm, (Z I * phi_ions I + c * Z I) := by
            apply Finset.sum_congr rfl
            intro I _
            ring
      _ = (∑ I : Fin n_qm, Z I * phi_ions I) + ∑ I : Fin n_qm, c * Z I :=
            Finset.sum_add_distrib
      _ = (∑ I : Fin n_qm, Z I * phi_ions I) + c * (∑ I : Fin n_qm, Z I) := by
            rw [← Finset.mul_sum]
  have hdiff :
      (wdot dv n_e (fun i => -(phi_mm i + c)) + ∑ I : Fin n_qm, Z I * (phi_ions I + c)) -
        (wdot dv n_e (fun i => -phi_mm i) + ∑ I : Fin n_qm, Z I * phi_ions I) =
        c * ((∑ I : Fin n_qm, Z I) - wdot dv n_e (fun _ => 1)) := by
    rw [h_el_shift, h_ion_shift]
    ring
  refine ⟨hdiff, ?_, ?_⟩
  · intro hneut
    rw [h_el_shift, h_ion_shift, hneut]
    ring
  · intro hneut
    have h1 :
        wdot dv n_e (fun i => -(phi_mm i + c) + v_pauli i) =
          wdot dv n_e (fun i => -(phi_mm i + c)) + wdot dv n_e v_pauli :=
      wdot_add_right dv n_e (fun i => -(phi_mm i + c)) v_pauli
    have h2 :
        wdot dv n_e (fun i => -phi_mm i + v_pauli i) =
          wdot dv n_e (fun i => -phi_mm i) + wdot dv n_e v_pauli :=
      wdot_add_right dv n_e (fun i => -phi_mm i) v_pauli
    rw [h1, h2, h_el_shift, h_ion_shift, hneut]
    ring

/-- Finite Fourier synthesis of the real-valued DFT-CES electrostatic potential along a
Cartesian coordinate `r`:
`phi(r) = ∑ k, Re(conj(phi_k) * exp(-i g_k r)) = ∑ k, (pr k * cos (g k * r) - pi k * sin (g k * r))`. -/
noncomputable def spectralPhi {m : ℕ} (g pr pi : Fin m → ℝ) (r : ℝ) : ℝ :=
  ∑ k : Fin m, (pr k * Real.cos (g k * r) - pi k * Real.sin (g k * r))

/-- Imaginary part `Im(conj(phi_k) * exp(-i g_k r)) = -(pr k * sin (g k * r) + pi k * cos (g k * r))`. -/
noncomputable def spectralImConjExp (g pr pi r : ℝ) : ℝ :=
  -(pr * Real.sin (g * r) + pi * Real.cos (g * r))

/-- Exact `HasDerivAt` spectral force identity for DFT-CES QM-ion coupling:
for `phi(r) = ∑ k, (pr k * cos (g k * r) - pi k * sin (g k * r))` and ionic charge `Z`:
1. `d/dr (Z * phi(r)) = Z * ∑ k, g k * (-(pr k * sin (g k * r) + pi k * cos (g k * r)))`,
2. `-d/dr (Z * phi(r)) = -Z * ∑ k, g k * (-(pr k * sin (g k * r) + pi k * cos (g k * r)))`,
   i.e., exact equality with `-Z * ∑ k, g k * Im(conj(phi_k) * exp(-i g_k r))`. -/
theorem dft_ces_spectral_force_hasDerivAt {m : ℕ}
    (Z r : ℝ) (g pr pi : Fin m → ℝ) :
    HasDerivAt (fun x => Z * spectralPhi g pr pi x)
      (Z * ∑ k : Fin m, g k * spectralImConjExp (g k) (pr k) (pi k) r) r ∧
    HasDerivAt (fun x => -(Z * spectralPhi g pr pi x))
      (-Z * ∑ k : Fin m, g k * (-(pr k * Real.sin (g k * r) + pi k * Real.cos (g k * r)))) r := by
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin m)),
      HasDerivAt (fun x => pr k * Real.cos (g k * x) - pi k * Real.sin (g k * x))
        (g k * spectralImConjExp (g k) (pr k) (pi k) r) r := by
    intro k _
    have hgr : HasDerivAt (fun x => g k * x) (g k * 1) r :=
      (hasDerivAt_id r).const_mul (g k)
    have hcos :
        HasDerivAt (fun x => Real.cos (g k * x)) (-Real.sin (g k * r) * (g k * 1)) r :=
      (Real.hasDerivAt_cos (g k * r)).comp r hgr
    have hsin :
        HasDerivAt (fun x => Real.sin (g k * x)) (Real.cos (g k * r) * (g k * 1)) r :=
      (Real.hasDerivAt_sin (g k * r)).comp r hgr
    have hcomb := (hcos.const_mul (pr k)).sub (hsin.const_mul (pi k))
    convert hcomb using 1
    unfold spectralImConjExp
    ring
  have hphi :
      HasDerivAt (spectralPhi g pr pi)
        (∑ k : Fin m, g k * spectralImConjExp (g k) (pr k) (pi k) r) r := by
    unfold spectralPhi
    exact HasDerivAt.fun_sum hterm
  refine ⟨hphi.const_mul Z, ?_⟩
  have hfun : (fun x => -(Z * spectralPhi g pr pi x)) =
      fun x => (-Z) * spectralPhi g pr pi x := by
    funext x
    ring
  rw [hfun]
  exact hphi.const_mul (-Z)

/-!
## Section 5: Pillar 3 — Subtractive ONIOM Exact Identities & Link-Atom Chain Rule
-/

/-- Affine link-atom coordinate mapping `R_L l = (1 - g l) • R_Q (qHost l) + g l • R_M (mHost l)`.
Note: `qHost` and `mHost` are unrestricted (allowing multi-bond shared frontier atoms). -/
def linkPos {n_Q n_M n_L : ℕ} (qHost : Fin n_L → Fin n_Q) (mHost : Fin n_L → Fin n_M)
    (g : Fin n_L → ℝ) (R_Q : Fin n_Q → Vec3) (R_M : Fin n_M → Vec3) (l : Fin n_L) : Vec3 :=
  fun c => (1 - g l) * R_Q (qHost l) c + g l * R_M (mHost l) c

/-- Subtractive ONIOM / QM-MLIP total energy `E_tot = E_low_full + E_high_core - E_low_core`. -/
def subtractiveEnergy (E_low_full E_high_core E_low_core : ℝ) : ℝ :=
  E_low_full + E_high_core - E_low_core

/-- Projected subtractive total force on core QM atom `I` (supporting multiple link bonds
sharing the same QM frontier host atom `I`). -/
def subtractiveForceQ {n_Q n_L : ℕ} (qHost : Fin n_L → Fin n_Q) (g : Fin n_L → ℝ)
    (F_low_full_Q F_high_core_Q F_low_core_Q : Fin n_Q → Vec3)
    (F_high_core_L F_low_core_L : Fin n_L → Vec3) (I : Fin n_Q) : Vec3 :=
  fun c =>
    F_low_full_Q I c + (F_high_core_Q I c - F_low_core_Q I c) +
      ∑ l : Fin n_L, if qHost l = I then (1 - g l) * (F_high_core_L l c - F_low_core_L l c) else 0

/-- Projected subtractive total force on classical MM/MLIP atom `J` (supporting multiple
link bonds sharing the same MM frontier host atom `J`). -/
def subtractiveForceM {n_M n_L : ℕ} (mHost : Fin n_L → Fin n_M) (g : Fin n_L → ℝ)
    (F_low_full_M : Fin n_M → Vec3)
    (F_high_core_L F_low_core_L : Fin n_L → Vec3) (J : Fin n_M) : Vec3 :=
  fun c =>
    F_low_full_M J c +
      ∑ l : Fin n_L, if mHost l = J then g l * (F_high_core_L l c - F_low_core_L l c) else 0

/-- Subtractive ONIOM zero-mismatch identity: when the high-level and low-level models
coincide on the core (`E_high_core = E_low_core`, `F_high_core = F_low_core`), the
subtractive total energy and forces reduce identically to `E_low_full` and `F_low_full`. -/
theorem subtractive_zero_mismatch_identity {n_Q n_M n_L : ℕ}
    (qHost : Fin n_L → Fin n_Q) (mHost : Fin n_L → Fin n_M) (g : Fin n_L → ℝ)
    (E_low_full E_high_core E_low_core : ℝ)
    (F_low_full_Q F_high_core_Q F_low_core_Q : Fin n_Q → Vec3)
    (F_low_full_M : Fin n_M → Vec3)
    (F_high_core_L F_low_core_L : Fin n_L → Vec3)
    (hE : E_high_core = E_low_core)
    (hFQ : ∀ I c, F_high_core_Q I c = F_low_core_Q I c)
    (hFL : ∀ l c, F_high_core_L l c = F_low_core_L l c) :
    subtractiveEnergy E_low_full E_high_core E_low_core = E_low_full ∧
    (∀ I c, subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
      F_high_core_L F_low_core_L I c = F_low_full_Q I c) ∧
    (∀ J c, subtractiveForceM mHost g F_low_full_M
      F_high_core_L F_low_core_L J c = F_low_full_M J c) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold subtractiveEnergy
    rw [hE]
    ring
  · intro I c
    unfold subtractiveForceQ
    have hsum :
        (∑ l : Fin n_L,
          if qHost l = I then (1 - g l) * (F_high_core_L l c - F_low_core_L l c) else 0) = 0 := by
      calc
        (∑ l : Fin n_L,
            if qHost l = I then (1 - g l) * (F_high_core_L l c - F_low_core_L l c) else (0 : ℝ))
          = ∑ _l : Fin n_L, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro l _
              rw [hFL l c]
              split_ifs <;> ring
        _ = 0 := Finset.sum_const_zero
    rw [hFQ I c, hsum]
    ring
  · intro J c
    unfold subtractiveForceM
    have hsum :
        (∑ l : Fin n_L,
          if mHost l = J then g l * (F_high_core_L l c - F_low_core_L l c) else 0) = 0 := by
      calc
        (∑ l : Fin n_L,
            if mHost l = J then g l * (F_high_core_L l c - F_low_core_L l c) else (0 : ℝ))
          = ∑ _l : Fin n_L, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro l _
              rw [hFL l c]
              split_ifs <;> ring
        _ = 0 := Finset.sum_const_zero
    rw [hsum]
    ring

/-- Subtractive ONIOM full-QM limit: when `n_M = 0` and `n_L = 0` (so the core equals the
full system: `E_low_core = E_low_full` and `F_low_core_Q = F_low_full_Q`), the subtractive
total energy and forces reduce identically to `E_high_full` and `F_high_full`. -/
theorem subtractive_full_qm_limit {n_Q : ℕ}
    (qHost : Fin 0 → Fin n_Q) (g : Fin 0 → ℝ)
    (E_low_full E_high_full : ℝ)
    (F_low_full_Q F_high_full_Q : Fin n_Q → Vec3)
    (F_high_core_L F_low_core_L : Fin 0 → Vec3) :
    subtractiveEnergy E_low_full E_high_full E_low_full = E_high_full ∧
    (∀ I c, subtractiveForceQ qHost g F_low_full_Q F_high_full_Q F_low_full_Q
      F_high_core_L F_low_core_L I c = F_high_full_Q I c) := by
  refine ⟨?_, ?_⟩
  · unfold subtractiveEnergy
    ring
  · intro I c
    unfold subtractiveForceQ
    have hsum :
        (∑ l : Fin 0,
          if qHost l = I then (1 - g l) * (F_high_core_L l c - F_low_core_L l c) else 0) = 0 := by
      calc
        (∑ l : Fin 0,
            if qHost l = I then (1 - g l) * (F_high_core_L l c - F_low_core_L l c) else (0 : ℝ))
          = ∑ _l : Fin 0, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro l _
              exact Fin.elim0 l
        _ = 0 := Finset.sum_const_zero
    rw [hsum]
    ring

/-- Exact `HasDerivAt` directional-derivative chain rule for subtractive ONIOM with
arbitrary link-atom ratios `g : Fin n_L → ℝ` and multi-bond shared frontier atoms
(`qHost`, `mHost` unrestricted). -/
theorem subtractive_link_atom_chain_rule {n_Q n_M n_L : ℕ}
    (qHost : Fin n_L → Fin n_Q) (mHost : Fin n_L → Fin n_M) (g : Fin n_L → ℝ)
    (R_Q dR_Q : Fin n_Q → Vec3) (R_M dR_M : Fin n_M → Vec3)
    (E_low_full : (Fin n_Q → Vec3) → (Fin n_M → Vec3) → ℝ)
    (E_high_core E_low_core : (Fin n_Q → Vec3) → (Fin n_L → Vec3) → ℝ)
    (F_low_full_Q F_high_core_Q F_low_core_Q : Fin n_Q → Vec3)
    (F_low_full_M : Fin n_M → Vec3)
    (F_high_core_L F_low_core_L : Fin n_L → Vec3)
    (h_low_full :
      HasDerivAt
        (fun t : ℝ =>
          E_low_full (fun I c => R_Q I c + t * dR_Q I c) (fun J c => R_M J c + t * dR_M J c))
        (-(∑ I : Fin n_Q, ∑ c : Fin 3, F_low_full_Q I c * dR_Q I c) -
          (∑ J : Fin n_M, ∑ c : Fin 3, F_low_full_M J c * dR_M J c)) 0)
    (h_high_core :
      HasDerivAt
        (fun t : ℝ =>
          E_high_core (fun I c => R_Q I c + t * dR_Q I c)
            (fun l c =>
              linkPos qHost mHost g R_Q R_M l c +
                t * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c)))
        (-(∑ I : Fin n_Q, ∑ c : Fin 3, F_high_core_Q I c * dR_Q I c) -
          (∑ l : Fin n_L, ∑ c : Fin 3,
            F_high_core_L l c * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c))) 0)
    (h_low_core :
      HasDerivAt
        (fun t : ℝ =>
          E_low_core (fun I c => R_Q I c + t * dR_Q I c)
            (fun l c =>
              linkPos qHost mHost g R_Q R_M l c +
                t * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c)))
        (-(∑ I : Fin n_Q, ∑ c : Fin 3, F_low_core_Q I c * dR_Q I c) -
          (∑ l : Fin n_L, ∑ c : Fin 3,
            F_low_core_L l c * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c))) 0) :
    HasDerivAt
      (fun t : ℝ =>
        subtractiveEnergy
          (E_low_full (fun I c => R_Q I c + t * dR_Q I c) (fun J c => R_M J c + t * dR_M J c))
          (E_high_core (fun I c => R_Q I c + t * dR_Q I c)
            (linkPos qHost mHost g (fun I c => R_Q I c + t * dR_Q I c)
              (fun J c => R_M J c + t * dR_M J c)))
          (E_low_core (fun I c => R_Q I c + t * dR_Q I c)
            (linkPos qHost mHost g (fun I c => R_Q I c + t * dR_Q I c)
              (fun J c => R_M J c + t * dR_M J c))))
      (-(∑ I : Fin n_Q, ∑ c : Fin 3,
          subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
            F_high_core_L F_low_core_L I c * dR_Q I c) -
        (∑ J : Fin n_M, ∑ c : Fin 3,
          subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J c * dR_M J c))
      0 := by
  have hlink_aff : ∀ t : ℝ,
      linkPos qHost mHost g (fun I c => R_Q I c + t * dR_Q I c)
        (fun J c => R_M J c + t * dR_M J c) =
      fun l c =>
        linkPos qHost mHost g R_Q R_M l c +
          t * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c) := by
    intro t
    funext l c
    unfold linkPos
    ring
  have hfun :
      (fun t : ℝ =>
        subtractiveEnergy
          (E_low_full (fun I c => R_Q I c + t * dR_Q I c) (fun J c => R_M J c + t * dR_M J c))
          (E_high_core (fun I c => R_Q I c + t * dR_Q I c)
            (linkPos qHost mHost g (fun I c => R_Q I c + t * dR_Q I c)
              (fun J c => R_M J c + t * dR_M J c)))
          (E_low_core (fun I c => R_Q I c + t * dR_Q I c)
            (linkPos qHost mHost g (fun I c => R_Q I c + t * dR_Q I c)
              (fun J c => R_M J c + t * dR_M J c)))) =
      (fun t : ℝ =>
        E_low_full (fun I c => R_Q I c + t * dR_Q I c) (fun J c => R_M J c + t * dR_M J c) +
          E_high_core (fun I c => R_Q I c + t * dR_Q I c)
            (fun l c =>
              linkPos qHost mHost g R_Q R_M l c +
                t * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c)) -
          E_low_core (fun I c => R_Q I c + t * dR_Q I c)
            (fun l c =>
              linkPos qHost mHost g R_Q R_M l c +
                t * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c))) := by
    funext t
    unfold subtractiveEnergy
    rw [hlink_aff t]
  rw [hfun]
  convert (h_low_full.add h_high_core).sub h_low_core using 1
  set dF_L : Fin n_L → Vec3 := fun l c => F_high_core_L l c - F_low_core_L l c
  have hQ_link :
      (∑ I : Fin n_Q, ∑ c : Fin 3,
        (∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l c else 0) * dR_Q I c) =
      ∑ l : Fin n_L, ∑ c : Fin 3, (1 - g l) * dF_L l c * dR_Q (qHost l) c := by
    calc
      ∑ I : Fin n_Q, ∑ c : Fin 3,
          (∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l c else 0) * dR_Q I c
        = ∑ c : Fin 3, ∑ I : Fin n_Q,
            (∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l c else 0) * dR_Q I c :=
          Finset.sum_comm
      _ = ∑ c : Fin 3, ∑ l : Fin n_L, (1 - g l) * dF_L l c * dR_Q (qHost l) c := by
            apply Finset.sum_congr rfl
            intro c _
            exact sum_indicator_mul qHost (fun l => (1 - g l) * dF_L l c) (fun I => dR_Q I c)
      _ = ∑ l : Fin n_L, ∑ c : Fin 3, (1 - g l) * dF_L l c * dR_Q (qHost l) c :=
          Finset.sum_comm
  have hM_link :
      (∑ J : Fin n_M, ∑ c : Fin 3,
        (∑ l : Fin n_L, if mHost l = J then g l * dF_L l c else 0) * dR_M J c) =
      ∑ l : Fin n_L, ∑ c : Fin 3, g l * dF_L l c * dR_M (mHost l) c := by
    calc
      ∑ J : Fin n_M, ∑ c : Fin 3,
          (∑ l : Fin n_L, if mHost l = J then g l * dF_L l c else 0) * dR_M J c
        = ∑ c : Fin 3, ∑ J : Fin n_M,
            (∑ l : Fin n_L, if mHost l = J then g l * dF_L l c else 0) * dR_M J c :=
          Finset.sum_comm
      _ = ∑ c : Fin 3, ∑ l : Fin n_L, g l * dF_L l c * dR_M (mHost l) c := by
            apply Finset.sum_congr rfl
            intro c _
            exact sum_indicator_mul mHost (fun l => g l * dF_L l c) (fun J => dR_M J c)
      _ = ∑ l : Fin n_L, ∑ c : Fin 3, g l * dF_L l c * dR_M (mHost l) c :=
          Finset.sum_comm
  have hQ_tot :
      (∑ I : Fin n_Q, ∑ c : Fin 3,
        subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
          F_high_core_L F_low_core_L I c * dR_Q I c) =
      (∑ I : Fin n_Q, ∑ c : Fin 3, F_low_full_Q I c * dR_Q I c) +
      (∑ I : Fin n_Q, ∑ c : Fin 3, F_high_core_Q I c * dR_Q I c) -
      (∑ I : Fin n_Q, ∑ c : Fin 3, F_low_core_Q I c * dR_Q I c) +
      (∑ l : Fin n_L, ∑ c : Fin 3, (1 - g l) * dF_L l c * dR_Q (qHost l) c) := by
    calc
      ∑ I : Fin n_Q, ∑ c : Fin 3,
          subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
            F_high_core_L F_low_core_L I c * dR_Q I c
        = ∑ I : Fin n_Q, ∑ c : Fin 3,
            ((F_low_full_Q I c * dR_Q I c + F_high_core_Q I c * dR_Q I c -
              F_low_core_Q I c * dR_Q I c) +
              (∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l c else 0) * dR_Q I c) := by
            apply Finset.sum_congr rfl
            intro I _
            apply Finset.sum_congr rfl
            intro c _
            unfold subtractiveForceQ
            dsimp only [dF_L]
            ring
      _ = (∑ I : Fin n_Q, ∑ c : Fin 3,
            (F_low_full_Q I c * dR_Q I c + F_high_core_Q I c * dR_Q I c -
              F_low_core_Q I c * dR_Q I c)) +
          (∑ I : Fin n_Q, ∑ c : Fin 3,
            (∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l c else 0) * dR_Q I c) := by
            rw [← Finset.sum_add_distrib]
            apply Finset.sum_congr rfl
            intro I _
            rw [Finset.sum_add_distrib]
      _ = (∑ I : Fin n_Q, ∑ c : Fin 3, F_low_full_Q I c * dR_Q I c) +
          (∑ I : Fin n_Q, ∑ c : Fin 3, F_high_core_Q I c * dR_Q I c) -
          (∑ I : Fin n_Q, ∑ c : Fin 3, F_low_core_Q I c * dR_Q I c) +
          (∑ l : Fin n_L, ∑ c : Fin 3, (1 - g l) * dF_L l c * dR_Q (qHost l) c) := by
            rw [hQ_link]
            congr 1
            rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
            apply Finset.sum_congr rfl
            intro I _
            rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  have hM_tot :
      (∑ J : Fin n_M, ∑ c : Fin 3,
        subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J c * dR_M J c) =
      (∑ J : Fin n_M, ∑ c : Fin 3, F_low_full_M J c * dR_M J c) +
      (∑ l : Fin n_L, ∑ c : Fin 3, g l * dF_L l c * dR_M (mHost l) c) := by
    calc
      ∑ J : Fin n_M, ∑ c : Fin 3,
          subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J c * dR_M J c
        = ∑ J : Fin n_M, ∑ c : Fin 3,
            (F_low_full_M J c * dR_M J c +
              (∑ l : Fin n_L, if mHost l = J then g l * dF_L l c else 0) * dR_M J c) := by
            apply Finset.sum_congr rfl
            intro J _
            apply Finset.sum_congr rfl
            intro c _
            unfold subtractiveForceM
            dsimp only [dF_L]
            ring
      _ = (∑ J : Fin n_M, ∑ c : Fin 3, F_low_full_M J c * dR_M J c) +
          (∑ J : Fin n_M, ∑ c : Fin 3,
            (∑ l : Fin n_L, if mHost l = J then g l * dF_L l c else 0) * dR_M J c) := by
            rw [← Finset.sum_add_distrib]
            apply Finset.sum_congr rfl
            intro J _
            rw [Finset.sum_add_distrib]
      _ = (∑ J : Fin n_M, ∑ c : Fin 3, F_low_full_M J c * dR_M J c) +
          (∑ l : Fin n_L, ∑ c : Fin 3, g l * dF_L l c * dR_M (mHost l) c) := by
            rw [hM_link]
  have hL_diff :
      (∑ l : Fin n_L, ∑ c : Fin 3,
        F_high_core_L l c * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c)) -
      (∑ l : Fin n_L, ∑ c : Fin 3,
        F_low_core_L l c * ((1 - g l) * dR_Q (qHost l) c + g l * dR_M (mHost l) c)) =
      (∑ l : Fin n_L, ∑ c : Fin 3, (1 - g l) * dF_L l c * dR_Q (qHost l) c) +
      (∑ l : Fin n_L, ∑ c : Fin 3, g l * dF_L l c * dR_M (mHost l) c) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro l _
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro c _
    dsimp only [dF_L]
    ring
  rw [hQ_tot, hM_tot]
  linarith [hL_diff]

/-!
## Section 6: Pillar 3 — Link-Atom Linear Momentum & 3D Torque Conservation
-/

/-- Exact linear momentum conservation for subtractive ONIOM with arbitrary link-atom
scale factors `g : Fin n_L → ℝ` and multi-bond shared frontier atoms:
whenever the low-level full system and both high/low core calculations conserve total
force individually, the projected total force satisfies `∑ I, F_tot_Q I + ∑ J, F_tot_M J = 0`
in every Cartesian direction `c : Fin 3`. -/
theorem link_atom_momentum_conservation {n_Q n_M n_L : ℕ}
    (qHost : Fin n_L → Fin n_Q) (mHost : Fin n_L → Fin n_M) (g : Fin n_L → ℝ)
    (F_low_full_Q F_high_core_Q F_low_core_Q : Fin n_Q → Vec3)
    (F_low_full_M : Fin n_M → Vec3)
    (F_high_core_L F_low_core_L : Fin n_L → Vec3)
    (h_low_full : ∀ c,
      (∑ I : Fin n_Q, F_low_full_Q I c) + (∑ J : Fin n_M, F_low_full_M J c) = 0)
    (h_high_core : ∀ c,
      (∑ I : Fin n_Q, F_high_core_Q I c) + (∑ l : Fin n_L, F_high_core_L l c) = 0)
    (h_low_core : ∀ c,
      (∑ I : Fin n_Q, F_low_core_Q I c) + (∑ l : Fin n_L, F_low_core_L l c) = 0) :
    ∀ c : Fin 3,
      (∑ I : Fin n_Q,
        subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
          F_high_core_L F_low_core_L I c) +
      (∑ J : Fin n_M,
        subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J c) = 0 := by
  intro c
  set dF_L : Fin n_L → ℝ := fun l => F_high_core_L l c - F_low_core_L l c
  have hQ_sum :
      (∑ I : Fin n_Q,
        subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
          F_high_core_L F_low_core_L I c) =
      (∑ I : Fin n_Q, F_low_full_Q I c) +
      (∑ I : Fin n_Q, F_high_core_Q I c) -
      (∑ I : Fin n_Q, F_low_core_Q I c) +
      (∑ l : Fin n_L, (1 - g l) * dF_L l) := by
    unfold subtractiveForceQ
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have hlink := sum_indicator_plain qHost (fun l => (1 - g l) * dF_L l)
    dsimp only [dF_L] at hlink ⊢
    linarith [hlink]
  have hM_sum :
      (∑ J : Fin n_M,
        subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J c) =
      (∑ J : Fin n_M, F_low_full_M J c) + (∑ l : Fin n_L, g l * dF_L l) := by
    unfold subtractiveForceM
    rw [Finset.sum_add_distrib]
    congr 1
    exact sum_indicator_plain mHost (fun l => g l * dF_L l)
  have hlink_sum :
      (∑ l : Fin n_L, (1 - g l) * dF_L l) + (∑ l : Fin n_L, g l * dF_L l) =
        (∑ l : Fin n_L, F_high_core_L l c) - (∑ l : Fin n_L, F_low_core_L l c) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro l _
    dsimp only [dF_L]
    ring
  rw [hQ_sum, hM_sum]
  linarith [h_low_full c, h_high_core c, h_low_core c, hlink_sum]

/-- Exact 3D angular momentum / torque conservation for subtractive ONIOM with arbitrary
link-atom scale factors `g : Fin n_L → ℝ` and `R_L l = (1 - g l) • R_Q (qHost l) + g l • R_M (mHost l)`:
whenever the low-level full system and both high/low core calculations conserve total 3D
torque individually, the projected total forces satisfy
`∑ I, cross3 (R_Q I) (F_tot_Q I) + ∑ J, cross3 (R_M J) (F_tot_M J) = 0`
in every Cartesian component `c : Fin 3`. -/
theorem link_atom_torque_conservation {n_Q n_M n_L : ℕ}
    (qHost : Fin n_L → Fin n_Q) (mHost : Fin n_L → Fin n_M) (g : Fin n_L → ℝ)
    (R_Q : Fin n_Q → Vec3) (R_M : Fin n_M → Vec3)
    (F_low_full_Q F_high_core_Q F_low_core_Q : Fin n_Q → Vec3)
    (F_low_full_M : Fin n_M → Vec3)
    (F_high_core_L F_low_core_L : Fin n_L → Vec3)
    (h_low_full : ∀ c,
      (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_full_Q I) c) +
      (∑ J : Fin n_M, cross3 (R_M J) (F_low_full_M J) c) = 0)
    (h_high_core : ∀ c,
      (∑ I : Fin n_Q, cross3 (R_Q I) (F_high_core_Q I) c) +
      (∑ l : Fin n_L, cross3 (linkPos qHost mHost g R_Q R_M l) (F_high_core_L l) c) = 0)
    (h_low_core : ∀ c,
      (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_core_Q I) c) +
      (∑ l : Fin n_L, cross3 (linkPos qHost mHost g R_Q R_M l) (F_low_core_L l) c) = 0) :
    ∀ c : Fin 3,
      (∑ I : Fin n_Q,
        cross3 (R_Q I)
          (subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
            F_high_core_L F_low_core_L I) c) +
      (∑ J : Fin n_M,
        cross3 (R_M J)
          (subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J) c) = 0 := by
  intro c
  set dF_L : Fin n_L → Vec3 := fun l k => F_high_core_L l k - F_low_core_L l k
  have hQ_link :
      (∑ I : Fin n_Q,
        cross3 (R_Q I)
          (fun k => ∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l k else 0) c) =
      ∑ l : Fin n_L, (1 - g l) * cross3 (R_Q (qHost l)) (dF_L l) c := by
    calc
      ∑ I : Fin n_Q,
          cross3 (R_Q I)
            (fun k => ∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l k else 0) c
        = ∑ I : Fin n_Q, ∑ l : Fin n_L,
            if qHost l = I then (1 - g l) * cross3 (R_Q I) (dF_L l) c else 0 := by
            apply Finset.sum_congr rfl
            intro I _
            rw [cross3_sum_right]
            apply Finset.sum_congr rfl
            intro l _
            rw [cross3_ite_right, cross3_smul_right]
      _ = ∑ l : Fin n_L, ∑ I : Fin n_Q,
            if qHost l = I then (1 - g l) * cross3 (R_Q I) (dF_L l) c else 0 := Finset.sum_comm
      _ = ∑ l : Fin n_L, (1 - g l) * cross3 (R_Q (qHost l)) (dF_L l) c := by
            apply Finset.sum_congr rfl
            intro l _
            exact sum_ite_host_single (qHost l)
              (fun I => (1 - g l) * cross3 (R_Q I) (dF_L l) c)
  have hM_link :
      (∑ J : Fin n_M,
        cross3 (R_M J)
          (fun k => ∑ l : Fin n_L, if mHost l = J then g l * dF_L l k else 0) c) =
      ∑ l : Fin n_L, g l * cross3 (R_M (mHost l)) (dF_L l) c := by
    calc
      ∑ J : Fin n_M,
          cross3 (R_M J)
            (fun k => ∑ l : Fin n_L, if mHost l = J then g l * dF_L l k else 0) c
        = ∑ J : Fin n_M, ∑ l : Fin n_L,
            if mHost l = J then g l * cross3 (R_M J) (dF_L l) c else 0 := by
            apply Finset.sum_congr rfl
            intro J _
            rw [cross3_sum_right]
            apply Finset.sum_congr rfl
            intro l _
            rw [cross3_ite_right, cross3_smul_right]
      _ = ∑ l : Fin n_L, ∑ J : Fin n_M,
            if mHost l = J then g l * cross3 (R_M J) (dF_L l) c else 0 := Finset.sum_comm
      _ = ∑ l : Fin n_L, g l * cross3 (R_M (mHost l)) (dF_L l) c := by
            apply Finset.sum_congr rfl
            intro l _
            exact sum_ite_host_single (mHost l)
              (fun J => g l * cross3 (R_M J) (dF_L l) c)
  have hQ_torque :
      (∑ I : Fin n_Q,
        cross3 (R_Q I)
          (subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
            F_high_core_L F_low_core_L I) c) =
      (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_full_Q I) c) +
      (∑ I : Fin n_Q, cross3 (R_Q I) (F_high_core_Q I) c) -
      (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_core_Q I) c) +
      (∑ l : Fin n_L, (1 - g l) * cross3 (R_Q (qHost l)) (dF_L l) c) := by
    calc
      ∑ I : Fin n_Q,
          cross3 (R_Q I)
            (subtractiveForceQ qHost g F_low_full_Q F_high_core_Q F_low_core_Q
              F_high_core_L F_low_core_L I) c
        = ∑ I : Fin n_Q,
            (cross3 (R_Q I) (F_low_full_Q I) c +
              (cross3 (R_Q I) (F_high_core_Q I) c - cross3 (R_Q I) (F_low_core_Q I) c) +
              cross3 (R_Q I)
                (fun k => ∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l k else 0) c) := by
            apply Finset.sum_congr rfl
            intro I _
            unfold subtractiveForceQ
            rw [cross3_add_right, cross3_add_right, cross3_sub_right]
      _ = (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_full_Q I) c) +
          (∑ I : Fin n_Q, cross3 (R_Q I) (F_high_core_Q I) c) -
          (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_core_Q I) c) +
          (∑ I : Fin n_Q,
            cross3 (R_Q I)
              (fun k => ∑ l : Fin n_L, if qHost l = I then (1 - g l) * dF_L l k else 0) c) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib]
            ring
      _ = (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_full_Q I) c) +
          (∑ I : Fin n_Q, cross3 (R_Q I) (F_high_core_Q I) c) -
          (∑ I : Fin n_Q, cross3 (R_Q I) (F_low_core_Q I) c) +
          (∑ l : Fin n_L, (1 - g l) * cross3 (R_Q (qHost l)) (dF_L l) c) := by
            rw [hQ_link]
  have hM_torque :
      (∑ J : Fin n_M,
        cross3 (R_M J)
          (subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J) c) =
      (∑ J : Fin n_M, cross3 (R_M J) (F_low_full_M J) c) +
      (∑ l : Fin n_L, g l * cross3 (R_M (mHost l)) (dF_L l) c) := by
    calc
      ∑ J : Fin n_M,
          cross3 (R_M J)
            (subtractiveForceM mHost g F_low_full_M F_high_core_L F_low_core_L J) c
        = ∑ J : Fin n_M,
            (cross3 (R_M J) (F_low_full_M J) c +
              cross3 (R_M J)
                (fun k => ∑ l : Fin n_L, if mHost l = J then g l * dF_L l k else 0) c) := by
            apply Finset.sum_congr rfl
            intro J _
            unfold subtractiveForceM
            rw [cross3_add_right]
      _ = (∑ J : Fin n_M, cross3 (R_M J) (F_low_full_M J) c) +
          (∑ J : Fin n_M,
            cross3 (R_M J)
              (fun k => ∑ l : Fin n_L, if mHost l = J then g l * dF_L l k else 0) c) :=
            Finset.sum_add_distrib
      _ = (∑ J : Fin n_M, cross3 (R_M J) (F_low_full_M J) c) +
          (∑ l : Fin n_L, g l * cross3 (R_M (mHost l)) (dF_L l) c) := by
            rw [hM_link]
  have hlink_torque :
      (∑ l : Fin n_L, (1 - g l) * cross3 (R_Q (qHost l)) (dF_L l) c) +
      (∑ l : Fin n_L, g l * cross3 (R_M (mHost l)) (dF_L l) c) =
      (∑ l : Fin n_L, cross3 (linkPos qHost mHost g R_Q R_M l) (F_high_core_L l) c) -
      (∑ l : Fin n_L, cross3 (linkPos qHost mHost g R_Q R_M l) (F_low_core_L l) c) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro l _
    have h1 := (cross3_smul_left (1 - g l) (R_Q (qHost l)) (dF_L l) c).symm
    have h2 := (cross3_smul_left (g l) (R_M (mHost l)) (dF_L l) c).symm
    rw [h1, h2, ← cross3_add_left]
    exact cross3_sub_right (linkPos qHost mHost g R_Q R_M l) (F_high_core_L l) (F_low_core_L l) c
  rw [hQ_torque, hM_torque]
  linarith [h_low_full c, h_high_core c, h_low_core c, hlink_torque]

/-!
## Proof Axiom Cleanliness Audit
-/

#print axioms cross3_zero_right
#print axioms cross3_add_left
#print axioms cross3_add_right
#print axioms cross3_sub_right
#print axioms cross3_smul_left
#print axioms cross3_smul_right
#print axioms cross3_sum_right
#print axioms cross3_ite_right
#print axioms qmmm_pairwise_newton_third_law
#print axioms qmmm_reciprocal_force_signs
#print axioms qmmm_zero_embedding_reduction
#print axioms qmmm_smearing_g0_invariance
#print axioms embedding_linear_bregman_zero
#print axioms embedding_band_form_identity
#print axioms dft_ces_neutral_zero_mode_invariance
#print axioms dft_ces_spectral_force_hasDerivAt
#print axioms subtractive_zero_mismatch_identity
#print axioms subtractive_full_qm_limit
#print axioms subtractive_link_atom_chain_rule
#print axioms link_atom_momentum_conservation
#print axioms link_atom_torque_conservation

end BaandiMath.Embedding
