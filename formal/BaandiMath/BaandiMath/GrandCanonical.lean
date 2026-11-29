import BaandiMath.Solvation

/-!
# BAANDI Track B Phase B2 (Grand Canonical DFT) — Formal Mathematical Verification

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 physical and algorithmic
guarantees in `docs/research/extensible-dft/gc-dft-theory-and-architecture.md`
(mapped hypothesis-by-hypothesis to Rust in
`docs/research/extensible-dft/formal-verification-map.md`, Section 1.7):

1. **LPB Electrolyte Neutrality & `κ = 0` Obstruction**:
   - Exact counterion charge neutralization `∫ ρ_mob = -Q_net` for every LPB solution
     `A φ = 4π ρ`,
   - Non-existence of any periodic solution when `κ = 0` and `Q_net ≠ 0`,
   - Constant-potential gauge ambiguity `A (φ + c) = A φ` when `κ = 0` (complementing
     `Solvation.gpOp_spd_const_mode_lpb` which pins `φ_bulk = 0` at `κ > 0`).
2. **Exact Overflow-Safe `occupations.rs` Branch Formula (`fraction_entropy`)**:
   - Exact equivalence of BAANDI's `exp(-|x|)` branch evaluation (`fdFrac`, `fdEnt`) with
     the analytic Fermi–Dirac logistic `(1 + exp x)⁻¹` and binary Shannon entropy
     `-(p log p + (1 - p) log (1 - p))`, plus strict bounds `0 < p < 1` and `0 < s(x)`.
3. **Single-State Fermi–Dirac Grand-Potential Stationarity & Global Optimality**:
   - Analytic `HasDerivAt` derivative of `singleOmega`,
   - Exact stationarity equivalence `∂ω/∂p = 0 ↔ p = (1 + exp((ε - μ)/T))⁻¹`,
   - Exact binary KL-divergence excess `ω(p) - ω(p_FD) = w T D_KL(p ‖ p_FD) ≥ 0` with
     strict positivity for `p ≠ p_FD` (Gibbs inequality),
   - Exact on-shell value `ω(p_FD) = -w T log(1 + exp(-(ε - μ)/T))`.
4. **Grand-Potential Maxwell Relations, Capacitance & Global Concavity**:
   - Non-interacting KS spectrum over a finite `Finset`: `∂Ω_KS/∂μ = -N_KS(μ)` and
     `∂N_KS/∂μ = ∑ w_a p_a (1 - p_a) / T > 0`,
   - Full interacting Legendre minimizers `(F, N)`: subgradient inequality
     `Ω(μ₂) ≤ Ω(μ₁) - N(x₁) (μ₂ - μ₁)`, capacitance monotonicity
     `0 ≤ (μ₂ - μ₁) (N(x₂) - N(x₁))`, and global concavity of `Ω(μ)`.
5. **Charged-Cell Potential Bulk Alignment**:
   - Exact cancellation of the Gaussian `G = 0` offset `α_sm` in `V_eff` for arbitrary
     `N_e ≠ Q_ion`, yielding `V_eff = -φ_solv + ΔV_short + V_xc + V_diel + V_scr + V_cav`
     and vanishing at bulk electrolyte points (`φ_solv = 0`).
6. **Capacitance-Limited `G = 0` Sloshing Stability Criterion**:
   - Exact contraction interval `|1 - β₀ (1 + D/C)| < 1 ↔ 0 < β₀ < 2 / (1 + D/C)`,
     exact deadbeat damping at `β₀ = C / (C + D)`, and frozen-charge stalling (`g₀ = 1`)
     at `β₀ = 0`.

All theorems are proved with zero `sorry` and zero custom `axiom` declarations.
-/

namespace BaandiMath.GrandCanonical

open BaandiMath.Solvation

/-!
## Section 1: LPB Electrolyte Neutrality & `κ = 0` Obstruction
-/

/-- Exact LPB counterion charge neutralization: for any solution of
`gpOp D eps k2 phi = 4 * pi * rho` under skew-adjoint discrete gradients `D`
annihilating the constant mode (`D_a 1 = 0`), the mobile counterion charge
`ρ_mob(r) = -(k2(r) / (4 * pi)) * φ(r)` integrates exactly to `-Q_net = -⟨1, ρ⟩`. -/
theorem lpb_counterion_neutrality {n : ℕ} (dv pi_val : ℝ)
    (D : Fin 3 → (Fin n → ℝ) → (Fin n → ℝ))
    (hskew : ∀ a u v, wdot dv u (D a v) = -wdot dv (D a u) v)
    (hD_one : ∀ a i, D a (fun _ => (1 : ℝ)) i = 0)
    (eps k2 rho phi : Fin n → ℝ)
    (hpi : pi_val ≠ 0)
    (hsol : gpOp D eps k2 phi = fun i => 4 * pi_val * rho i) :
    wdot dv (fun _ => 1) (fun i => -(k2 i / (4 * pi_val)) * phi i) =
      -wdot dv (fun _ => 1) rho := by
  have h4pi : 4 * pi_val ≠ 0 := mul_ne_zero (by norm_num) hpi
  have hquad : wdot dv (fun _ => 1) (gpOp D eps k2 phi) = wdot dv k2 phi := by
    rw [gpOp_quad_form dv D hskew eps k2 (fun _ => 1) phi]
    have hgrad_zero :
        ∑ a : Fin 3, wdot dv (fun i => eps i * D a (fun _ => 1) i) (D a phi) = 0 := by
      calc
        ∑ a : Fin 3, wdot dv (fun i => eps i * D a (fun _ => 1) i) (D a phi)
          = ∑ _a : Fin 3, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro a _
              unfold wdot
              have hsum0 : ∑ i : Fin n, eps i * D a (fun _ => 1) i * D a phi i = 0 := by
                calc
                  ∑ i : Fin n, eps i * D a (fun _ => 1) i * D a phi i
                    = ∑ _i : Fin n, (0 : ℝ) := by
                        apply Finset.sum_congr rfl
                        intro i _
                        rw [hD_one a i]
                        ring
                  _ = 0 := Finset.sum_const_zero
              rw [hsum0, mul_zero]
        _ = 0 := Finset.sum_const_zero
    have hk2_one : (fun i => k2 i * (1 : ℝ)) = k2 := by
      funext i
      exact mul_one (k2 i)
    rw [hgrad_zero, zero_add, hk2_one]
  have hrhs : wdot dv k2 phi = (4 * pi_val) * wdot dv (fun _ => 1) rho := by
    rw [← hquad, hsol, wdot_smul_right]
  have hmob :
      wdot dv (fun _ => 1) (fun i => -(k2 i / (4 * pi_val)) * phi i) =
        (-(1 / (4 * pi_val))) * wdot dv k2 phi := by
    have hfun :
        (fun i => -(k2 i / (4 * pi_val)) * phi i) =
          fun i => (-(1 / (4 * pi_val))) * (k2 i * phi i) := by
      funext i
      ring
    rw [hfun, wdot_smul_right]
    congr 1
    unfold wdot
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hmob, hrhs]
  field_simp [h4pi]

/-- Exact `κ = 0` obstruction for charged periodic cells: when `k2 ≡ 0` everywhere,
no periodic potential `φ` can satisfy `gpOp D eps k2 φ = 4 * pi * ρ` whenever the
net solute charge `Q_net = ⟨1, ρ⟩` is nonzero. -/
theorem kappa_zero_charged_no_solution {n : ℕ} (dv pi_val : ℝ)
    (D : Fin 3 → (Fin n → ℝ) → (Fin n → ℝ))
    (hskew : ∀ a u v, wdot dv u (D a v) = -wdot dv (D a u) v)
    (hD_one : ∀ a i, D a (fun _ => (1 : ℝ)) i = 0)
    (eps k2 rho : Fin n → ℝ)
    (hk2 : ∀ i, k2 i = 0)
    (hQ : wdot dv (fun _ => 1) rho ≠ 0)
    (hpi : pi_val ≠ 0) :
    ¬ ∃ phi, gpOp D eps k2 phi = fun i => 4 * pi_val * rho i := by
  rintro ⟨phi, hsol⟩
  have hneut := lpb_counterion_neutrality dv pi_val D hskew hD_one eps k2 rho phi hpi hsol
  have hzero : wdot dv (fun _ => 1) (fun i => -(k2 i / (4 * pi_val)) * phi i) = 0 := by
    unfold wdot
    have hsum : ∑ i : Fin n, (1 : ℝ) * (-(k2 i / (4 * pi_val)) * phi i) = 0 := by
      calc
        ∑ i : Fin n, (1 : ℝ) * (-(k2 i / (4 * pi_val)) * phi i)
          = ∑ _i : Fin n, (0 : ℝ) := by
              apply Finset.sum_congr rfl
              intro i _
              rw [hk2 i]
              ring
        _ = 0 := Finset.sum_const_zero
    rw [hsum, mul_zero]
  rw [hzero] at hneut
  exact hQ (by linarith)

/-- Exact `κ = 0` constant-potential gauge ambiguity: when `k2 ≡ 0` everywhere,
shifting `φ ↦ φ + c` leaves `gpOp D eps k2 φ` identically invariant, so `φ_bulk`
cannot be uniquely pinned without `κ > 0`. -/
theorem kappa_zero_const_shift_invariant {n : ℕ}
    (D : Fin 3 → (Fin n → ℝ) → (Fin n → ℝ))
    (hD_add : ∀ a u v i, D a (fun j => u j + v j) i = D a u i + D a v i)
    (hD_const : ∀ a c i, D a (fun _ => c) i = 0)
    (eps k2 phi : Fin n → ℝ) (c : ℝ)
    (hk2 : ∀ i, k2 i = 0) :
    gpOp D eps k2 (fun i => phi i + c) = gpOp D eps k2 phi := by
  funext i
  unfold gpOp
  rw [hk2 i, zero_mul, zero_mul, add_zero, add_zero]
  apply Finset.sum_congr rfl
  intro a _
  have hD_shift : D a (fun j => phi j + c) = D a phi := by
    funext j
    rw [hD_add a phi (fun _ => c) j, hD_const a c j, add_zero]
  rw [hD_shift]

/-- Combined LPB neutrality and `κ = 0` obstruction theorem justifying BAANDI's
fail-closed requirement `kappa_inv_bohr > 0.0` for Grand Canonical DFT. -/
theorem lpb_electrolyte_neutrality_and_kappa_zero_obstruction {n : ℕ} (dv pi_val : ℝ)
    (D : Fin 3 → (Fin n → ℝ) → (Fin n → ℝ))
    (hD_add : ∀ a u v i, D a (fun j => u j + v j) i = D a u i + D a v i)
    (hD_const : ∀ a c i, D a (fun _ => c) i = 0)
    (hskew : ∀ a u v, wdot dv u (D a v) = -wdot dv (D a u) v)
    (eps k2 rho : Fin n → ℝ)
    (hpi : pi_val ≠ 0) :
    (∀ phi, gpOp D eps k2 phi = (fun i => 4 * pi_val * rho i) →
      wdot dv (fun _ => 1) (fun i => -(k2 i / (4 * pi_val)) * phi i) =
        -wdot dv (fun _ => 1) rho) ∧
    ((∀ i, k2 i = 0) → wdot dv (fun _ => 1) rho ≠ 0 →
      ¬ ∃ phi, gpOp D eps k2 phi = fun i => 4 * pi_val * rho i) ∧
    ((∀ i, k2 i = 0) → ∀ phi c,
      gpOp D eps k2 (fun i => phi i + c) = gpOp D eps k2 phi) := by
  have hD_one : ∀ a i, D a (fun _ => (1 : ℝ)) i = 0 := fun a i => hD_const a 1 i
  refine ⟨?_, ?_, ?_⟩
  · intro phi hsol
    exact lpb_counterion_neutrality dv pi_val D hskew hD_one eps k2 rho phi hpi hsol
  · intro hk2 hQ
    exact kappa_zero_charged_no_solution dv pi_val D hskew hD_one eps k2 rho hk2 hQ hpi
  · intro hk2 phi c
    exact kappa_zero_const_shift_invariant D hD_add hD_const eps k2 phi c hk2

/-!
## Section 2: Exact Overflow-Safe `occupations.rs` Branch Formula
-/

/-- BAANDI's overflow-safe Fermi–Dirac occupation fraction (`occupations.rs:59-66`),
evaluating both tails via `t = exp(-|x|)`: `if x ≥ 0 then t/(1+t) else 1 - t/(1+t)`. -/
noncomputable def fdFrac (x : ℝ) : ℝ :=
  let a := |x|
  let t := Real.exp (-a)
  let q := t / (1 + t)
  if 0 ≤ x then q else 1 - q

/-- BAANDI's overflow-safe single-state Fermi–Dirac entropy (`occupations.rs:64`):
`log(1 + exp(-|x|)) + |x| * exp(-|x|) / (1 + exp(-|x|))`. -/
noncomputable def fdEnt (x : ℝ) : ℝ :=
  let a := |x|
  let t := Real.exp (-a)
  Real.log (1 + t) + a * t / (1 + t)

/-- Exact equivalence between `1 - q` and `1 / (1 + t)` as written in `occupations.rs:63`. -/
theorem fdFrac_eq_rust_branch (x : ℝ) :
    fdFrac x =
      let a := |x|
      let t := Real.exp (-a)
      if 0 ≤ x then t / (1 + t) else 1 / (1 + t) := by
  unfold fdFrac
  dsimp only
  have hden : 1 + Real.exp (-|x|) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-|x|)])
  split_ifs
  · rfl
  · field_simp [hden]
    ring

/-- Exact analytic identity, strict bounds, and Shannon entropy equivalence for
BAANDI's `occupations.rs:59-66` branch formula `fraction_entropy(x)`. -/
theorem fraction_entropy_exact_and_bounds (x : ℝ) :
    0 < fdFrac x ∧
    fdFrac x < 1 ∧
    fdFrac x = (1 + Real.exp x)⁻¹ ∧
    fdEnt x = -(fdFrac x * Real.log (fdFrac x) + (1 - fdFrac x) * Real.log (1 - fdFrac x)) ∧
    0 < fdEnt x := by
  set a : ℝ := |x|
  set t : ℝ := Real.exp (-a)
  set q : ℝ := t / (1 + t)
  have ht_pos : 0 < t := Real.exp_pos (-a)
  have h1t_pos : 0 < 1 + t := by linarith
  have h1t_ne : 1 + t ≠ 0 := ne_of_gt h1t_pos
  have hq_pos : 0 < q := div_pos ht_pos h1t_pos
  have hq_lt1 : q < 1 := (div_lt_one h1t_pos).mpr (by linarith)
  have h1mq : 1 - q = 1 / (1 + t) := by
    dsimp only [q]
    field_simp [h1t_ne]
    ring
  have hfrac_pos : 0 < fdFrac x := by
    unfold fdFrac
    dsimp only
    split_ifs
    · exact hq_pos
    · linarith
  have hfrac_lt1 : fdFrac x < 1 := by
    unfold fdFrac
    dsimp only
    split_ifs
    · exact hq_lt1
    · linarith
  have hfrac_eq : fdFrac x = (1 + Real.exp x)⁻¹ := by
    unfold fdFrac
    dsimp only
    split_ifs with hx
    · have ha : a = x := abs_of_nonneg hx
      have ht_eq : t = (Real.exp x)⁻¹ := by
        dsimp only [t]
        rw [ha, Real.exp_neg]
      have hexp_ne : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
      have hden_ne : 1 + Real.exp x ≠ 0 := ne_of_gt (by linarith [Real.exp_pos x])
      change t / (1 + t) = (1 + Real.exp x)⁻¹
      rw [ht_eq]
      field_simp [hexp_ne, hden_ne]
      ring
    · have hx_lt : x < 0 := lt_of_not_ge hx
      have ha : a = -x := abs_of_neg hx_lt
      have ht_eq : t = Real.exp x := by
        dsimp only [t]
        rw [ha, neg_neg]
      change 1 - q = (1 + Real.exp x)⁻¹
      rw [h1mq, ht_eq, one_div]
  have hent_q :
      fdEnt x = -(q * Real.log q + (1 - q) * Real.log (1 - q)) := by
    have hlog_q : Real.log q = -a - Real.log (1 + t) := by
      dsimp only [q]
      rw [Real.log_div (ne_of_gt ht_pos) h1t_ne]
      dsimp only [t]
      rw [Real.log_exp]
    have hlog_1mq : Real.log (1 - q) = -Real.log (1 + t) := by
      rw [h1mq, one_div, Real.log_inv]
    rw [hlog_q, hlog_1mq]
    unfold fdEnt
    dsimp only [q]
    have hmul : a * (t / (1 + t)) = a * t / (1 + t) := by ring
    calc
      Real.log (1 + t) + a * t / (1 + t)
        = Real.log (1 + t) + a * (t / (1 + t)) := by rw [hmul]
      _ = -((t / (1 + t)) * (-a - Real.log (1 + t)) +
            (1 - t / (1 + t)) * (-Real.log (1 + t))) := by ring
  have hent_eq :
      fdEnt x = -(fdFrac x * Real.log (fdFrac x) + (1 - fdFrac x) * Real.log (1 - fdFrac x)) := by
    rw [hent_q]
    unfold fdFrac
    dsimp only
    split_ifs
    · rfl
    · have hsub : 1 - (1 - q) = q := by ring
      rw [hsub]
      ring
  have hent_pos : 0 < fdEnt x := by
    unfold fdEnt
    dsimp only
    have hlog_pos : 0 < Real.log (1 + t) := Real.log_pos (by linarith)
    have hterm_nonneg : 0 ≤ a * t / (1 + t) :=
      div_nonneg (mul_nonneg (abs_nonneg x) (le_of_lt ht_pos)) (le_of_lt h1t_pos)
    linarith
  exact ⟨hfrac_pos, hfrac_lt1, hfrac_eq, hent_eq, hent_pos⟩

/-!
## Section 3: Fermi–Dirac Grand-Potential Stationarity & Global KL Optimality
-/

/-- Single-state grand potential `ω(p) = w * ((ε - μ) p + T (p log p + (1 - p) log(1 - p)))`. -/
noncomputable def singleOmega (w eps mu T p : ℝ) : ℝ :=
  w * ((eps - mu) * p + T * (p * Real.log p + (1 - p) * Real.log (1 - p)))

/-- Binary Kullback–Leibler divergence `D_KL(p ‖ q) = p log(p/q) + (1 - p) log((1-p)/(1-q))`. -/
noncomputable def binaryKL (p q : ℝ) : ℝ :=
  p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q))

/-- Gibbs' inequality for binary KL divergence on `(0, 1)`: `D_KL(p ‖ q) ≥ 0`, with
strict positivity whenever `p ≠ q`. -/
theorem binaryKL_nonneg_and_strict {p q : ℝ}
    (hp0 : 0 < p) (hp1 : p < 1) (hq0 : 0 < q) (hq1 : q < 1) :
    0 ≤ binaryKL p q ∧ (p ≠ q → 0 < binaryKL p q) := by
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  have h1q : 0 < 1 - q := sub_pos.mpr hq1
  have hu1_pos : 0 < q / p := div_pos hq0 hp0
  have hu2_pos : 0 < (1 - q) / (1 - p) := div_pos h1q h1p
  have hneg_kl :
      -binaryKL p q = p * Real.log (q / p) + (1 - p) * Real.log ((1 - q) / (1 - p)) := by
    unfold binaryKL
    have hinv1 : Real.log (q / p) = -Real.log (p / q) := by
      rw [← Real.log_inv, inv_div]
    have hinv2 : Real.log ((1 - q) / (1 - p)) = -Real.log ((1 - p) / (1 - q)) := by
      rw [← Real.log_inv, inv_div]
    rw [hinv1, hinv2]
    ring
  have hlog_le : ∀ u : ℝ, 0 < u → Real.log u ≤ u - 1 := fun u hu => by
    have h := Real.add_one_le_exp (Real.log u)
    rw [Real.exp_log hu] at h
    linarith
  have hlog_lt : ∀ u : ℝ, 0 < u → u ≠ 1 → Real.log u < u - 1 := fun u hu hne => by
    have hlog_ne : Real.log u ≠ 0 := by
      intro h0
      have hexp : Real.exp (Real.log u) = Real.exp 0 := congrArg Real.exp h0
      rw [Real.exp_log hu, Real.exp_zero] at hexp
      exact hne hexp
    have h := Real.add_one_lt_exp hlog_ne
    rw [Real.exp_log hu] at h
    linarith
  have hsum_eq : p * (q / p - 1) + (1 - p) * ((1 - q) / (1 - p) - 1) = 0 := by
    have hp_ne : p ≠ 0 := ne_of_gt hp0
    have h1p_ne : 1 - p ≠ 0 := ne_of_gt h1p
    field_simp [hp_ne, h1p_ne]
    ring
  refine ⟨?_, ?_⟩
  · have h1 : p * Real.log (q / p) ≤ p * (q / p - 1) :=
      mul_le_mul_of_nonneg_left (hlog_le _ hu1_pos) (le_of_lt hp0)
    have h2 : (1 - p) * Real.log ((1 - q) / (1 - p)) ≤ (1 - p) * ((1 - q) / (1 - p) - 1) :=
      mul_le_mul_of_nonneg_left (hlog_le _ hu2_pos) (le_of_lt h1p)
    linarith
  · intro hpq
    have hu1_ne : q / p ≠ 1 := by
      intro h1
      have hqp : q = p := (div_eq_one_iff_eq (ne_of_gt hp0)).mp h1
      exact hpq hqp.symm
    have h1 : p * Real.log (q / p) < p * (q / p - 1) :=
      mul_lt_mul_of_pos_left (hlog_lt _ hu1_pos hu1_ne) hp0
    have h2 : (1 - p) * Real.log ((1 - q) / (1 - p)) ≤ (1 - p) * ((1 - q) / (1 - p) - 1) :=
      mul_le_mul_of_nonneg_left (hlog_le _ hu2_pos) (le_of_lt h1p)
    linarith

/-- Single-state Fermi–Dirac grand potential: exact `HasDerivAt` derivative, stationarity
equivalence, exact KL-divergence excess (global minimum with strict uniqueness), and
exact on-shell value `-w * T * log(1 + exp(-(ε - μ)/T))`. -/
theorem fermi_dirac_grand_potential_stationarity_and_global_min
    (w eps mu T p : ℝ)
    (hw : 0 < w) (hT : 0 < T) (hp0 : 0 < p) (hp1 : p < 1) :
    let p_fd := (1 + Real.exp ((eps - mu) / T))⁻¹
    HasDerivAt (singleOmega w eps mu T)
      (w * (eps - mu - T * Real.log ((1 - p) / p))) p ∧
    (w * (eps - mu - T * Real.log ((1 - p) / p)) = 0 ↔ p = p_fd) ∧
    (singleOmega w eps mu T p - singleOmega w eps mu T p_fd =
      w * T * binaryKL p p_fd) ∧
    (0 ≤ singleOmega w eps mu T p - singleOmega w eps mu T p_fd) ∧
    (p ≠ p_fd → 0 < singleOmega w eps mu T p - singleOmega w eps mu T p_fd) ∧
    (singleOmega w eps mu T p_fd = -w * T * Real.log (1 + Real.exp (-(eps - mu) / T))) := by
  dsimp only
  set x : ℝ := (eps - mu) / T
  set E : ℝ := Real.exp x
  set p_fd : ℝ := (1 + E)⁻¹
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  have hE_pos : 0 < E := Real.exp_pos x
  have h1E_pos : 0 < 1 + E := by linarith
  have h1E_ne : 1 + E ≠ 0 := ne_of_gt h1E_pos
  have hp_fd0 : 0 < p_fd := inv_pos.mpr h1E_pos
  have hp_fd1 : p_fd < 1 := inv_lt_one_of_one_lt₀ (by linarith)
  have h1mp_fd : 1 - p_fd = E / (1 + E) := by
    dsimp only [p_fd]
    field_simp [h1E_ne]
    ring
  have h1mp_fd_pos : 0 < 1 - p_fd := sub_pos.mpr hp_fd1
  have hratio_fd : (1 - p_fd) / p_fd = E := by
    rw [h1mp_fd]
    dsimp only [p_fd]
    field_simp [h1E_ne]
  have hderiv :
      HasDerivAt (singleOmega w eps mu T)
        (w * (eps - mu - T * Real.log ((1 - p) / p))) p := by
    have h1 : HasDerivAt (fun t => t * Real.log t) (1 * Real.log p + p * p⁻¹) p :=
      (hasDerivAt_id p).mul (Real.hasDerivAt_log (ne_of_gt hp0))
    have hsub : HasDerivAt (fun t => 1 - t) (-1) p := by
      simpa using (hasDerivAt_id p).const_sub (1 : ℝ)
    have hlog1m : HasDerivAt (fun t => Real.log (1 - t)) ((-1) / (1 - p)) p :=
      hsub.log (ne_of_gt h1p)
    have h2 :
        HasDerivAt (fun t => (1 - t) * Real.log (1 - t))
          ((-1) * Real.log (1 - p) + (1 - p) * ((-1) / (1 - p))) p :=
      hsub.mul hlog1m
    have hent : HasDerivAt (fun t => t * Real.log t + (1 - t) * Real.log (1 - t))
        ((1 * Real.log p + p * p⁻¹) +
          ((-1) * Real.log (1 - p) + (1 - p) * ((-1) / (1 - p)))) p :=
      h1.add h2
    have hlin : HasDerivAt (fun t => (eps - mu) * t) ((eps - mu) * 1) p :=
      (hasDerivAt_id p).const_mul (eps - mu)
    have hinner :
        HasDerivAt
          (fun y => (eps - mu) * y + T * (y * Real.log y + (1 - y) * Real.log (1 - y)))
          ((eps - mu) * 1 +
            T * ((1 * Real.log p + p * p⁻¹) +
              ((-1) * Real.log (1 - p) + (1 - p) * ((-1) / (1 - p))))) p :=
      hlin.add (hent.const_mul T)
    have hfull :
        HasDerivAt (singleOmega w eps mu T)
          (w * ((eps - mu) * 1 +
            T * ((1 * Real.log p + p * p⁻¹) +
              ((-1) * Real.log (1 - p) + (1 - p) * ((-1) / (1 - p)))))) p :=
      hinner.const_mul w
    convert hfull using 1
    have hlog_div : Real.log ((1 - p) / p) = Real.log (1 - p) - Real.log p :=
      Real.log_div (ne_of_gt h1p) (ne_of_gt hp0)
    rw [hlog_div]
    have hp_ne : p ≠ 0 := ne_of_gt hp0
    have h1p_ne : 1 - p ≠ 0 := ne_of_gt h1p
    field_simp [hp_ne, h1p_ne]
    ring
  have hstat : w * (eps - mu - T * Real.log ((1 - p) / p)) = 0 ↔ p = p_fd := by
    have hw_ne : w ≠ 0 := ne_of_gt hw
    have hT_ne : T ≠ 0 := ne_of_gt hT
    have hratio_pos : 0 < (1 - p) / p := div_pos h1p hp0
    constructor
    · intro h0
      have hinner : eps - mu - T * Real.log ((1 - p) / p) = 0 :=
        (mul_eq_zero.mp h0).resolve_left hw_ne
      have hlog : Real.log ((1 - p) / p) = x := by
        dsimp only [x]
        field_simp [hT_ne]
        linarith
      have hexp : (1 - p) / p = E := by
        calc
          (1 - p) / p = Real.exp (Real.log ((1 - p) / p)) := (Real.exp_log hratio_pos).symm
          _ = E := by rw [hlog]
      have hp_ne : p ≠ 0 := ne_of_gt hp0
      have hmul : 1 - p = p * E := by
        have h : ((1 - p) / p) * p = E * p := congrArg (fun z => z * p) hexp
        rw [div_mul_cancel₀ _ hp_ne] at h
        linarith
      dsimp only [p_fd]
      field_simp [h1E_ne]
      linarith
    · intro hp_eq
      rw [hp_eq, hratio_fd]
      dsimp only [E]
      rw [Real.log_exp]
      dsimp only [x]
      field_simp [hT_ne]
      ring
  have heps_mu : eps - mu = T * (Real.log (1 - p_fd) - Real.log p_fd) := by
    have hlogE : Real.log ((1 - p_fd) / p_fd) = x := by
      rw [hratio_fd]
      dsimp only [E]
      exact Real.log_exp x
    rw [Real.log_div (ne_of_gt h1mp_fd_pos) (ne_of_gt hp_fd0)] at hlogE
    rw [hlogE]
    dsimp only [x]
    field_simp [ne_of_gt hT]
  have hkl_eq :
      singleOmega w eps mu T p - singleOmega w eps mu T p_fd = w * T * binaryKL p p_fd := by
    unfold singleOmega binaryKL
    rw [heps_mu]
    rw [Real.log_div (ne_of_gt hp0) (ne_of_gt hp_fd0)]
    rw [Real.log_div (ne_of_gt h1p) (ne_of_gt h1mp_fd_pos)]
    ring
  have hkl_props := binaryKL_nonneg_and_strict hp0 hp1 hp_fd0 hp_fd1
  have hnonneg : 0 ≤ singleOmega w eps mu T p - singleOmega w eps mu T p_fd := by
    rw [hkl_eq]
    exact mul_nonneg (mul_nonneg (le_of_lt hw) (le_of_lt hT)) hkl_props.1
  have hstrict : p ≠ p_fd → 0 < singleOmega w eps mu T p - singleOmega w eps mu T p_fd := by
    intro hne
    rw [hkl_eq]
    exact mul_pos (mul_pos hw hT) (hkl_props.2 hne)
  have honshell :
      singleOmega w eps mu T p_fd = -w * T * Real.log (1 + Real.exp (-(eps - mu) / T)) := by
    unfold singleOmega
    have hlog_pfd : Real.log p_fd = -Real.log (1 + E) := by
      dsimp only [p_fd]
      exact Real.log_inv (1 + E)
    have hlog_1mpfd : Real.log (1 - p_fd) = x - Real.log (1 + E) := by
      rw [h1mp_fd, Real.log_div (ne_of_gt hE_pos) h1E_ne]
      dsimp only [E]
      rw [Real.log_exp]
    have hlog_shift :
        x - Real.log (1 + E) = -Real.log (1 + Real.exp (-(eps - mu) / T)) := by
      have hneg_x : -(eps - mu) / T = -x := by
        dsimp only [x]
        ring
      rw [hneg_x]
      have hexp_neg_pos : 0 < Real.exp (-x) := Real.exp_pos (-x)
      have hprod : (1 + E) * Real.exp (-x) = 1 + Real.exp (-x) := by
        dsimp only [E]
        rw [add_mul, one_mul, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
        ring
      have hlog_prod :
          Real.log (1 + Real.exp (-x)) = Real.log (1 + E) + (-x) := by
        rw [← hprod, Real.log_mul h1E_ne (ne_of_gt hexp_neg_pos), Real.log_exp]
      linarith
    have heps_T : eps - mu = T * x := by
      dsimp only [x]
      field_simp [ne_of_gt hT]
    calc
      w * ((eps - mu) * p_fd + T * (p_fd * Real.log p_fd + (1 - p_fd) * Real.log (1 - p_fd)))
        = w * (T * x * p_fd + T * (p_fd * -Real.log (1 + E) + (1 - p_fd) * (x - Real.log (1 + E)))) := by
            rw [heps_T, hlog_pfd, hlog_1mpfd]
      _ = w * (T * (x - Real.log (1 + E))) := by ring
      _ = w * (T * (-Real.log (1 + Real.exp (-(eps - mu) / T)))) := by rw [hlog_shift]
      _ = -w * T * Real.log (1 + Real.exp (-(eps - mu) / T)) := by ring
  exact ⟨hderiv, hstat, hkl_eq, hnonneg, hstrict, honshell⟩

/-!
## Section 4: Grand-Potential Maxwell Relations, Capacitance & Global Concavity
-/

/-- Non-interacting Kohn–Sham grand potential over a finite spin/k/band index set `s`:
`Ω_KS(μ) = ∑_{a ∈ s} (-w_a * T * log(1 + exp(-(ε_a - μ)/T)))`. -/
noncomputable def ksGrandPotential {ι : Type*} (s : Finset ι)
    (w eps : ι → ℝ) (T mu : ℝ) : ℝ :=
  ∑ a ∈ s, (-w a * T * Real.log (1 + Real.exp (-(eps a - mu) / T)))

/-- Non-interacting Kohn–Sham electron number over a finite spin/k/band index set `s`:
`N_KS(μ) = ∑_{a ∈ s} w_a * (1 + exp((ε_a - μ)/T))⁻¹`. -/
noncomputable def ksElectronCount {ι : Type*} (s : Finset ι)
    (w eps : ι → ℝ) (T mu : ℝ) : ℝ :=
  ∑ a ∈ s, w a * (1 + Real.exp ((eps a - mu) / T))⁻¹

/-- Finite-spectrum Maxwell relation and strictly positive Fermi–Dirac number slope
(concavity of `Ω_KS(μ)`):
1. `HasDerivAt (ksGrandPotential s w eps T) (-ksElectronCount s w eps T mu) mu`,
2. `HasDerivAt (ksElectronCount s w eps T) (∑ a ∈ s, w a * p_a * (1 - p_a) / T) mu`,
3. `0 < ∑ a ∈ s, w a * p_a * (1 - p_a) / T` whenever `s` is nonempty and `w_a > 0`. -/
theorem grand_potential_maxwell_and_concavity {ι : Type*} (s : Finset ι)
    (w eps : ι → ℝ) (T mu : ℝ)
    (hT : 0 < T) (hs : s.Nonempty) (hw : ∀ a ∈ s, 0 < w a) :
    HasDerivAt (ksGrandPotential s w eps T) (-ksElectronCount s w eps T mu) mu ∧
    HasDerivAt (ksElectronCount s w eps T)
      (∑ a ∈ s,
        let p := (1 + Real.exp ((eps a - mu) / T))⁻¹
        w a * p * (1 - p) / T) mu ∧
    0 < ∑ a ∈ s,
      let p := (1 + Real.exp ((eps a - mu) / T))⁻¹
      w a * p * (1 - p) / T := by
  have hT_ne : T ≠ 0 := ne_of_gt hT
  have hterm_omega : ∀ a ∈ s,
      HasDerivAt (fun m => -w a * T * Real.log (1 + Real.exp (-(eps a - m) / T)))
        (-(w a * (1 + Real.exp ((eps a - mu) / T))⁻¹)) mu := by
    intro a _
    have hlin : HasDerivAt (fun m => -(eps a - m) / T) (1 / T) mu := by
      have h1 : HasDerivAt (fun m => -(eps a - m)) 1 mu := by
        have heq : (fun m => -(eps a - m)) = (fun m => m - eps a) := by
          funext m
          ring
        rw [heq]
        exact (hasDerivAt_id mu).sub_const (eps a)
      exact h1.div_const T
    have hexp :
        HasDerivAt (fun m => Real.exp (-(eps a - m) / T))
          (Real.exp (-(eps a - mu) / T) * (1 / T)) mu :=
      hlin.exp
    have hadd :
        HasDerivAt (fun m => 1 + Real.exp (-(eps a - m) / T))
          (Real.exp (-(eps a - mu) / T) * (1 / T)) mu := by
      simpa using hexp.const_add (1 : ℝ)
    have hden_pos : 0 < 1 + Real.exp (-(eps a - mu) / T) := by
      linarith [Real.exp_pos (-(eps a - mu) / T)]
    have hlog :
        HasDerivAt (fun m => Real.log (1 + Real.exp (-(eps a - m) / T)))
          ((Real.exp (-(eps a - mu) / T) * (1 / T)) /
            (1 + Real.exp (-(eps a - mu) / T))) mu :=
      hadd.log (ne_of_gt hden_pos)
    have hfull := hlog.const_mul (-w a * T)
    convert hfull using 1
    set x : ℝ := (eps a - mu) / T
    have hneg_eq : -(eps a - mu) / T = -x := by
      dsimp only [x]
      ring
    rw [hneg_eq, Real.exp_neg]
    have hEx_ne : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
    have h1Ex_ne : 1 + Real.exp x ≠ 0 := ne_of_gt (by linarith [Real.exp_pos x])
    have h1Emx_ne : 1 + (Real.exp x)⁻¹ ≠ 0 :=
      ne_of_gt (by linarith [inv_pos.mpr (Real.exp_pos x)])
    field_simp [hT_ne, hEx_ne, h1Ex_ne, h1Emx_ne]
    ring
  have hterm_num : ∀ a ∈ s,
      HasDerivAt (fun m => w a * (1 + Real.exp ((eps a - m) / T))⁻¹)
        (let p := (1 + Real.exp ((eps a - mu) / T))⁻¹
         w a * p * (1 - p) / T) mu := by
    intro a _
    have hlin : HasDerivAt (fun m => (eps a - m) / T) ((-1) / T) mu := by
      have hsub : HasDerivAt (fun m => eps a - m) (-1) mu := by
        simpa using (hasDerivAt_id mu).const_sub (eps a)
      exact hsub.div_const T
    have hexp :
        HasDerivAt (fun m => Real.exp ((eps a - m) / T))
          (Real.exp ((eps a - mu) / T) * ((-1) / T)) mu :=
      hlin.exp
    have hadd :
        HasDerivAt (fun m => 1 + Real.exp ((eps a - m) / T))
          (Real.exp ((eps a - mu) / T) * ((-1) / T)) mu := by
      simpa using hexp.const_add (1 : ℝ)
    have h1E_ne : 1 + Real.exp ((eps a - mu) / T) ≠ 0 :=
      ne_of_gt (by linarith [Real.exp_pos ((eps a - mu) / T)])
    have hinv :
        HasDerivAt (fun m => (1 + Real.exp ((eps a - m) / T))⁻¹)
          (-(Real.exp ((eps a - mu) / T) * ((-1) / T)) /
            (1 + Real.exp ((eps a - mu) / T)) ^ 2) mu :=
      hadd.inv h1E_ne
    have hfull := hinv.const_mul (w a)
    convert hfull using 1
    dsimp only
    field_simp [hT_ne, h1E_ne]
    ring
  have hsum_omega :
      HasDerivAt (ksGrandPotential s w eps T) (-ksElectronCount s w eps T mu) mu := by
    have h := HasDerivAt.fun_sum hterm_omega
    unfold ksGrandPotential ksElectronCount
    rw [← Finset.sum_neg_distrib]
    exact h
  have hsum_num :
      HasDerivAt (ksElectronCount s w eps T)
        (∑ a ∈ s,
          let p := (1 + Real.exp ((eps a - mu) / T))⁻¹
          w a * p * (1 - p) / T) mu := by
    unfold ksElectronCount
    exact HasDerivAt.fun_sum hterm_num
  have hslope_pos :
      0 < ∑ a ∈ s,
        let p := (1 + Real.exp ((eps a - mu) / T))⁻¹
        w a * p * (1 - p) / T := by
    apply Finset.sum_pos
    intro a ha
    dsimp only
    have hE_pos : 0 < Real.exp ((eps a - mu) / T) := Real.exp_pos _
    have h1E_pos : 0 < 1 + Real.exp ((eps a - mu) / T) := by linarith
    have hp0 : 0 < (1 + Real.exp ((eps a - mu) / T))⁻¹ := inv_pos.mpr h1E_pos
    have hp1 : (1 + Real.exp ((eps a - mu) / T))⁻¹ < 1 :=
      inv_lt_one_of_one_lt₀ (by linarith)
    exact div_pos (mul_pos (mul_pos (hw a ha) hp0) (sub_pos.mpr hp1)) hT
    exact hs
  exact ⟨hsum_omega, hsum_num, hslope_pos⟩

/-- Variational minimizer predicate for the full interacting Legendre transform
`Ω(μ) = inf_x (F(x) - μ N(x))`. -/
def isGrandMinimizer {α : Type*} (F N : α → ℝ) (mu : ℝ) (x_star : α) : Prop :=
  ∀ x : α, F x_star - mu * N x_star ≤ F x - mu * N x

/-- Full interacting Grand Canonical Legendre-transform guarantees (holding for
arbitrary interacting DFT functionals `F` and electron-count maps `N`):
1. **Subgradient / Maxwell upper bound**: `Ω(μ₂) ≤ Ω(μ₁) - N(x₁) * (μ₂ - μ₁)`,
2. **Differential capacitance monotonicity**: `0 ≤ (μ₂ - μ₁) * (N(x₂) - N(x₁))`,
3. **Global concavity**: for every `θ ∈ [0, 1]` and every state `x_θ` (in particular
   a minimizer at `μ_θ = (1 - θ) μ₁ + θ μ₂`),
   `F(x_θ) - μ_θ N(x_θ) ≥ (1 - θ) Ω(μ₁) + θ Ω(μ₂)`. -/
theorem legendre_grand_potential_concave_and_maxwell {α : Type*}
    (F N : α → ℝ) (mu1 mu2 : ℝ) (x1 x2 : α)
    (hx1 : isGrandMinimizer F N mu1 x1)
    (hx2 : isGrandMinimizer F N mu2 x2) :
    let Omega1 := F x1 - mu1 * N x1
    let Omega2 := F x2 - mu2 * N x2
    (Omega2 ≤ Omega1 - N x1 * (mu2 - mu1)) ∧
    (0 ≤ (mu2 - mu1) * (N x2 - N x1)) ∧
    (∀ (θ : ℝ) (xθ : α), 0 ≤ θ → θ ≤ 1 →
      (1 - θ) * Omega1 + θ * Omega2 ≤
        F xθ - ((1 - θ) * mu1 + θ * mu2) * N xθ) := by
  dsimp only
  have hsub1 : F x2 - mu2 * N x2 ≤ (F x1 - mu1 * N x1) - N x1 * (mu2 - mu1) := by
    have h := hx2 x1
    linarith
  have hsub2 : F x1 - mu1 * N x1 ≤ (F x2 - mu2 * N x2) - N x2 * (mu1 - mu2) := by
    have h := hx1 x2
    linarith
  have hmono : 0 ≤ (mu2 - mu1) * (N x2 - N x1) := by
    nlinarith
  refine ⟨hsub1, hmono, ?_⟩
  intro θ xθ hθ0 hθ1
  have h1 : (1 - θ) * (F x1 - mu1 * N x1) ≤ (1 - θ) * (F xθ - mu1 * N xθ) :=
    mul_le_mul_of_nonneg_left (hx1 xθ) (by linarith)
  have h2 : θ * (F x2 - mu2 * N x2) ≤ θ * (F xθ - mu2 * N xθ) :=
    mul_le_mul_of_nonneg_left (hx2 xθ) hθ0
  have hsum :
      (1 - θ) * (F xθ - mu1 * N xθ) + θ * (F xθ - mu2 * N xθ) =
        F xθ - ((1 - θ) * mu1 + θ * mu2) * N xθ := by
    ring
  linarith

/-!
## Section 5: Charged-Cell Potential Bulk Alignment
-/

/-- Exact charged-cell Kohn–Sham potential bulk alignment:
for arbitrary net charge (`N_e` and `Q_ion` unconstrained), the Gaussian ionic `G = 0`
offset `α_sm` cancels identically between the bare ionic local potential
`V_ion = V_ion_sm + α_sm + ΔV_short` and the solvation electrostatic electron potential
`v_es = -φ_pol - α_sm`. Together with `V_ion_sm + V_H = -φ_vac` and `φ_solv = φ_vac + φ_pol`,
the total electrostatic + short-range potential equals `-φ_solv + ΔV_short`, and the full
effective KS potential vanishes identically at bulk electrolyte points where
`ΔV_short = V_xc = V_diel = V_scr = V_cav = 0` and `φ_solv = 0`. -/
theorem charged_cell_potential_bulk_alignment
    (V_ion_sm alpha_sm dV_short V_H phi_vac phi_pol phi_solv
      V_xc V_diel V_scr V_cav : ℝ)
    (h_vac : V_ion_sm + V_H = -phi_vac)
    (h_solv : phi_solv = phi_vac + phi_pol) :
    ((V_ion_sm + alpha_sm + dV_short) + V_H + (-phi_pol - alpha_sm) =
      -phi_solv + dV_short) ∧
    ((V_ion_sm + alpha_sm + dV_short) + V_H + V_xc + (-phi_pol - alpha_sm) +
        V_diel + V_scr + V_cav =
      -phi_solv + dV_short + V_xc + V_diel + V_scr + V_cav) ∧
    (dV_short = 0 → V_xc = 0 → V_diel = 0 → V_scr = 0 → V_cav = 0 →
      (V_ion_sm + alpha_sm + dV_short) + V_H + V_xc + (-phi_pol - alpha_sm) +
        V_diel + V_scr + V_cav = -phi_solv) ∧
    (dV_short = 0 → V_xc = 0 → V_diel = 0 → V_scr = 0 → V_cav = 0 → phi_solv = 0 →
      (V_ion_sm + alpha_sm + dV_short) + V_H + V_xc + (-phi_pol - alpha_sm) +
        V_diel + V_scr + V_cav = 0) := by
  have hcore :
      (V_ion_sm + alpha_sm + dV_short) + V_H + (-phi_pol - alpha_sm) =
        -phi_solv + dV_short := by
    rw [h_solv]
    linarith
  have hfull :
      (V_ion_sm + alpha_sm + dV_short) + V_H + V_xc + (-phi_pol - alpha_sm) +
          V_diel + V_scr + V_cav =
        -phi_solv + dV_short + V_xc + V_diel + V_scr + V_cav := by
    linarith
  refine ⟨hcore, hfull, ?_, ?_⟩
  · intro h1 h2 h3 h4 h5
    rw [hfull, h1, h2, h3, h4, h5]
    ring
  · intro h1 h2 h3 h4 h5 h6
    rw [hfull, h1, h2, h3, h4, h5, h6]
    ring

/-!
## Section 6: Capacitance-Limited `G = 0` Sloshing Stability Criterion
-/

/-- Linearized `G = 0` fixed-`μ` charge-mixing amplification factor
`g₀(β₀, D, C) = 1 - β₀ (1 + D / C)`. -/
noncomputable def g0Factor (beta0 D C : ℝ) : ℝ :=
  1 - beta0 * (1 + D / C)

/-- Exact stability criterion for fixed-`μ` `G = 0` charge mixing:
with non-negative Fermi-level density of states `D ≥ 0` and positive interfacial
capacitance `C > 0`:
1. Strict contraction `|g₀| < 1` holds iff `0 < β₀ < 2 / (1 + D / C)`,
2. Exact deadbeat damping `g₀ = 0` occurs at `β₀ = C / (C + D)` (strictly inside the
   stability interval),
3. Zero `G = 0` mixing (`β₀ = 0`, as in bare Thomas–Fermi `screening[G=0] = 0`) yields
   `g₀ = 1` (frozen charge error). -/
theorem capacitance_sloshing_stability_criterion (D C : ℝ)
    (hD : 0 ≤ D) (hC : 0 < C) :
    (∀ beta0 : ℝ, |g0Factor beta0 D C| < 1 ↔ 0 < beta0 ∧ beta0 < 2 / (1 + D / C)) ∧
    (g0Factor (C / (C + D)) D C = 0) ∧
    (0 < C / (C + D) ∧ C / (C + D) < 2 / (1 + D / C)) ∧
    (g0Factor 0 D C = 1) := by
  have hDC_nonneg : 0 ≤ D / C := div_nonneg hD (le_of_lt hC)
  have hfac_pos : 0 < 1 + D / C := by linarith
  have hCD_pos : 0 < C + D := by linarith
  have hC_ne : C ≠ 0 := ne_of_gt hC
  have hCD_ne : C + D ≠ 0 := ne_of_gt hCD_pos
  have hfac_ne : 1 + D / C ≠ 0 := ne_of_gt hfac_pos
  have hcrit :
      ∀ beta0 : ℝ, |g0Factor beta0 D C| < 1 ↔ 0 < beta0 ∧ beta0 < 2 / (1 + D / C) := by
    intro beta0
    unfold g0Factor
    rw [abs_lt]
    constructor
    · rintro ⟨hlo, hhi⟩
      have hprod_pos : 0 < beta0 * (1 + D / C) := by linarith
      have hprod_lt2 : beta0 * (1 + D / C) < 2 := by linarith
      exact ⟨(mul_pos_iff_of_pos_right hfac_pos).mp hprod_pos,
        (lt_div_iff₀ hfac_pos).mpr hprod_lt2⟩
    · rintro ⟨hb0, hb_hi⟩
      have hprod_pos : 0 < beta0 * (1 + D / C) := mul_pos hb0 hfac_pos
      have hprod_lt2 : beta0 * (1 + D / C) < 2 := (lt_div_iff₀ hfac_pos).mp hb_hi
      exact ⟨by linarith, by linarith⟩
  have hdeadbeat : g0Factor (C / (C + D)) D C = 0 := by
    unfold g0Factor
    field_simp [hC_ne, hCD_ne]
    ring
  have hdeadbeat_in : 0 < C / (C + D) ∧ C / (C + D) < 2 / (1 + D / C) := by
    refine ⟨div_pos hC hCD_pos, ?_⟩
    rw [lt_div_iff₀ hfac_pos]
    have heq : C / (C + D) * (1 + D / C) = 1 := by
      field_simp [hC_ne, hCD_ne]
    linarith
  have hfrozen : g0Factor 0 D C = 1 := by
    unfold g0Factor
    ring
  exact ⟨hcrit, hdeadbeat, hdeadbeat_in, hfrozen⟩

/-!
## Proof Axiom Cleanliness Audit
-/

#print axioms lpb_counterion_neutrality
#print axioms kappa_zero_charged_no_solution
#print axioms kappa_zero_const_shift_invariant
#print axioms lpb_electrolyte_neutrality_and_kappa_zero_obstruction
#print axioms fdFrac_eq_rust_branch
#print axioms fraction_entropy_exact_and_bounds
#print axioms binaryKL_nonneg_and_strict
#print axioms fermi_dirac_grand_potential_stationarity_and_global_min
#print axioms grand_potential_maxwell_and_concavity
#print axioms legendre_grand_potential_concave_and_maxwell
#print axioms charged_cell_potential_bulk_alignment
#print axioms capacitance_sloshing_stability_criterion

end BaandiMath.GrandCanonical
