import Mathlib

/-!
# BAANDI Issue #222 (Phase 3) — Formal Mathematical Verification of Fixed-H Finite-Bias Landauer–Büttiker I–V

Machine-checked Lean 4 + Mathlib proofs of the core Level-1 theoretical guarantees for
NEGF Phase 3 (`docs/research/negf-phase3-design.md`, fixed-Hamiltonian non-self-consistent
Landauer–Büttiker current and differential conductance), mapped hypothesis-by-hypothesis
to Rust in `docs/research/negf-phase3-formal-map.md`:

* **L1 (Fermi–Dirac kernels, overflow-safe `expm1` identities, monotonicity & antisymmetry).**
  - Exact algebraic equivalence of all three overflow-safe, cancellation-free branches of
    `fermiDiff(x_L, x_R) = f(x_L) - f(x_R)` (every exponential argument `≤ 0`), plus the
    exact hyperbolic identity `sinh((x_R - x_L)/2) / (2 cosh(x_L/2) cosh(x_R/2))`.
  - Strict monotonicity (`μ_L > μ_R → f_L(E) > f_R(E)` at `kT > 0`), zero-bias vanishing,
    pointwise power-dissipation non-negativity `(μ_L - μ_R) (f_L(E) - f_R(E)) ≥ 0`, and
    exact bias-reversal antisymmetry for symmetric split `α = 1/2` and `T_L = T_R`.

* **L2 (Exact antiderivative, boxcar oracle & constant-transmission Landauer identity).**
  - Exact derivative `d/dE [-kT log(1 + exp(-(E - μ)/kT))] = f((E - μ)/kT)` and overflow-safe
    negative-argument branch `(E - μ) - kT log(1 + exp((E - μ)/kT))`.
  - Exact boxcar integral `∫_a^b [f_L(E) - f_R(E)] dE = [F_L(b) - F_L(a)] - [F_R(b) - F_R(a)]`
    for arbitrary `kT_L, kT_R > 0` (including pure thermoelectric `V = 0, T_L ≠ T_R`).
  - Exact full-line constant-transmission Landauer identity:
    `lim_{R → ∞} ∫_{-R}^R T_0 [f_L(E) - f_R(E)] dE = T_0 (μ_L - μ_R)` (even when `T_L ≠ T_R`),
    plus the exact `T = 0` Ohmic step limit `∫_{μ_R}^{μ_L} T_0 dE = T_0 (μ_L - μ_R)`.

* **L3 (Exact conductance kernel & `α_V`-independence at zero bias).**
  - Exact equivalence of the overflow-safe kernel `exp(-|x|) / (kT (1 + exp(-|x|))²)` to
    `-∂_E f((E - μ)/kT)` for all `x ∈ ℝ`, and non-negativity.
  - Exact bias derivative `∂/∂V [f_L - f_R] = α (-∂_E f_L) + (1 - α) (-∂_E f_R)`, reducing
    at `V = 0, T_L = T_R` to `-∂_E f(E - E_F)` strictly independent of `α ∈ ℝ`.

* **L4 (Quadrature-level current, conductance & power dissipation guarantees).**
  - For any finite positive-weight quadrature rule on fixed `T(E) ≥ 0`: zero-bias vanishing,
    exact bias-reversal antisymmetry `I(-V) = -I(V)` at `α = 1/2, T_L = T_R`, non-negative
    electrical power dissipation `V · I(V) ≥ 0` for all `α ∈ ℝ`, and exact analytic derivative
    `dI/dV = quadConductance` matching finite-difference verification.

All theorems are proved with zero `sorry`, zero `admit`, and zero custom `axiom`
declarations, audited with `scripts/check_lean.sh`.
-/

namespace BaandiMath.NegfLandauerIV

open BigOperators Filter Topology

/-! ## Section L1: Fermi–Dirac kernels, overflow-safe `expm1` identities & monotonicity -/

/-- Dimensionless Fermi–Dirac occupation `f(x) = (1 + exp x)⁻¹`. -/
noncomputable def fermiDirac (x : ℝ) : ℝ :=
  (1 + Real.exp x)⁻¹

/-- Fermi–Dirac occupation difference `f((E - μ_L)/kT_L) - f((E - μ_R)/kT_R)`. -/
noncomputable def fermiDiff (E muL kTL muR kTR : ℝ) : ℝ :=
  fermiDirac ((E - muL) / kTL) - fermiDirac ((E - muR) / kTR)

theorem one_add_exp_pos (x : ℝ) : 0 < 1 + Real.exp x := by
  linarith [Real.exp_pos x]

theorem fermiDirac_pos (x : ℝ) : 0 < fermiDirac x :=
  inv_pos.mpr (one_add_exp_pos x)

theorem fermiDirac_lt_one (x : ℝ) : fermiDirac x < 1 := by
  unfold fermiDirac
  rw [inv_lt_one_iff₀]
  right
  linarith [Real.exp_pos x]

/-- L1 (a): Overflow-safe `x ≥ 0` branch of `fermiDirac`:
`f(x) = exp(-x) / (1 + exp(-x))`. -/
theorem fermiDirac_neg_exp_form (x : ℝ) :
    fermiDirac x = Real.exp (-x) / (1 + Real.exp (-x)) := by
  unfold fermiDirac
  have h1 : 1 + Real.exp x ≠ 0 := ne_of_gt (one_add_exp_pos x)
  have h2 : 1 + Real.exp (-x) ≠ 0 := ne_of_gt (one_add_exp_pos (-x))
  rw [inv_eq_one_div, div_eq_div_iff h1 h2, Real.exp_neg]
  have hexp : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
  field_simp [hexp]
  ring

/-- L1 (b): `fermiDirac` is strictly decreasing on `ℝ`. -/
theorem fermiDirac_strictAnti : StrictAnti fermiDirac := by
  intro a b hab
  unfold fermiDirac
  exact inv_strictAnti₀ (one_add_exp_pos a) (by linarith [Real.exp_lt_exp.mpr hab])

/-- L1 (c): **Exact Equivalence of All Three Overflow-Safe, Cancellation-Free Branches**
of `f(a) - f(b)` (corresponding to `a ≤ b ≤ 0`, `0 ≤ a ≤ b`, and `a < 0 < b` in Rust
`fermi_diff`, where every exponential argument is `≤ 0` and `1 - exp(-(b-a)) = -expm1(-(b-a))`). -/
theorem fermiDiff_expm1_branches (a b : ℝ) :
    (fermiDirac a - fermiDirac b =
      Real.exp b * (1 - Real.exp (-(b - a))) / ((1 + Real.exp a) * (1 + Real.exp b))) ∧
    (fermiDirac a - fermiDirac b =
      Real.exp (-a) * (1 - Real.exp (-(b - a))) / ((1 + Real.exp (-a)) * (1 + Real.exp (-b)))) ∧
    (fermiDirac a - fermiDirac b =
      (1 - Real.exp (-(b - a))) / ((1 + Real.exp a) * (1 + Real.exp (-b)))) := by
  have ha : 1 + Real.exp a ≠ 0 := ne_of_gt (one_add_exp_pos a)
  have hb : 1 + Real.exp b ≠ 0 := ne_of_gt (one_add_exp_pos b)
  have hna : 1 + Real.exp (-a) ≠ 0 := ne_of_gt (one_add_exp_pos (-a))
  have hnb : 1 + Real.exp (-b) ≠ 0 := ne_of_gt (one_add_exp_pos (-b))
  have hea : Real.exp a ≠ 0 := ne_of_gt (Real.exp_pos a)
  have heb : Real.exp b ≠ 0 := ne_of_gt (Real.exp_pos b)
  refine ⟨?_, ?_, ?_⟩
  · unfold fermiDirac
    have hmul : Real.exp b * Real.exp (-(b - a)) = Real.exp a := by
      rw [← Real.exp_add]; congr 1; ring
    field_simp [ha, hb]
    linarith [hmul]
  · rw [fermiDirac_neg_exp_form a, fermiDirac_neg_exp_form b]
    have hmul : Real.exp (-a) * Real.exp (-(b - a)) = Real.exp (-b) := by
      rw [← Real.exp_add]; congr 1; ring
    field_simp [hna, hnb]
    linarith [hmul]
  · rw [fermiDirac_neg_exp_form b]
    unfold fermiDirac
    have hmul : Real.exp a * Real.exp (-b) = Real.exp (-(b - a)) := by
      rw [← Real.exp_add]; congr 1; ring
    field_simp [ha, hnb]
    linarith [hmul]

/-- L1 (d): Exact hyperbolic identity
`f(x_L) - f(x_R) = sinh((x_R - x_L)/2) / (2 cosh(x_L/2) cosh(x_R/2))`. -/
theorem fermiDiff_eq_sinh_div_cosh (xL xR : ℝ) :
    fermiDirac xL - fermiDirac xR =
      Real.sinh ((xR - xL) / 2) / (2 * Real.cosh (xL / 2) * Real.cosh (xR / 2)) := by
  have h1L : 1 + Real.exp xL ≠ 0 := ne_of_gt (one_add_exp_pos xL)
  have h1R : 1 + Real.exp xR ≠ 0 := ne_of_gt (one_add_exp_pos xR)
  have hcL : 0 < Real.cosh (xL / 2) := Real.cosh_pos _
  have hcR : 0 < Real.cosh (xR / 2) := Real.cosh_pos _
  have hden : 2 * Real.cosh (xL / 2) * Real.cosh (xR / 2) ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero (ne_of_gt hcL)) (ne_of_gt hcR)
  unfold fermiDirac
  rw [Real.sinh_eq, Real.cosh_eq, Real.cosh_eq]
  set a : ℝ := Real.exp (xL / 2)
  set b : ℝ := Real.exp (xR / 2)
  have ha_pos : 0 < a := Real.exp_pos _
  have hb_pos : 0 < b := Real.exp_pos _
  have ha : a ≠ 0 := ne_of_gt ha_pos
  have hb : b ≠ 0 := ne_of_gt hb_pos
  have heL : Real.exp xL = a * a := by
    dsimp [a]; rw [← Real.exp_add]; congr 1; ring
  have heR : Real.exp xR = b * b := by
    dsimp [b]; rw [← Real.exp_add]; congr 1; ring
  have hna : Real.exp (-(xL / 2)) = a⁻¹ := Real.exp_neg _
  have hnb : Real.exp (-(xR / 2)) = b⁻¹ := Real.exp_neg _
  have hsub1 : Real.exp ((xR - xL) / 2) = b * a⁻¹ := by
    rw [← hna]; dsimp [b]; rw [← Real.exp_add]; congr 1; ring
  have hsub2 : Real.exp (-((xR - xL) / 2)) = a * b⁻¹ := by
    rw [← hnb]; dsimp [a]; rw [← Real.exp_add]; congr 1; ring
  rw [heL, heR, hna, hnb, hsub1, hsub2]
  have h1a : 1 + a * a ≠ 0 := by nlinarith
  have h1b : 1 + b * b ≠ 0 := by nlinarith
  have hca : a + a⁻¹ ≠ 0 := ne_of_gt (add_pos ha_pos (inv_pos.mpr ha_pos))
  have hcb : b + b⁻¹ ≠ 0 := ne_of_gt (add_pos hb_pos (inv_pos.mpr hb_pos))
  field_simp [ha, hb, h1a, h1b, hca, hcb]
  ring

/-- L1 (e): Strict monotonicity at equal positive temperature: `μ_R < μ_L → 0 < f_L(E) - f_R(E)`. -/
theorem fermiDiff_pos_of_lt (E muL muR kT : ℝ) (hkT : 0 < kT) (hmu : muR < muL) :
    0 < fermiDiff E muL kT muR kT := by
  unfold fermiDiff
  have hlt : (E - muL) / kT < (E - muR) / kT :=
    div_lt_div_of_pos_right (by linarith) hkT
  linarith [fermiDirac_strictAnti hlt]

/-- L1 (f): Pointwise non-negativity of electrical power integrand at equal temperature `kT > 0`:
`0 ≤ (μ_L - μ_R) * (f_L(E) - f_R(E))` for all `E, μ_L, μ_R ∈ ℝ`. -/
theorem fermiDiff_power_pointwise_nonneg (E muL muR kT : ℝ) (hkT : 0 < kT) :
    0 ≤ (muL - muR) * fermiDiff E muL kT muR kT := by
  rcases lt_trichotomy muR muL with hlt | heq | hgt
  · exact mul_nonneg (by linarith) (le_of_lt (fermiDiff_pos_of_lt E muL muR kT hkT hlt))
  · subst heq
    simp [fermiDiff]
  · have hpos := fermiDiff_pos_of_lt E muR muL kT hkT hgt
    have hneg : fermiDiff E muL kT muR kT < 0 := by
      unfold fermiDiff at hpos ⊢; linarith
    exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (le_of_lt hneg)

/-- L1 (g): Exact bias-reversal antisymmetry of `fermiDiff` at symmetric split `α = 1/2`
and equal temperature `T_L = T_R = kT`. -/
theorem fermiDiff_bias_antisymm (E EF V kT : ℝ) :
    fermiDiff E (EF + (-V) / 2) kT (EF - (-V) / 2) kT =
      -fermiDiff E (EF + V / 2) kT (EF - V / 2) kT := by
  unfold fermiDiff
  have h1 : EF + (-V) / 2 = EF - V / 2 := by ring
  have h2 : EF - (-V) / 2 = EF + V / 2 := by ring
  rw [h1, h2]
  ring

/-! ## Section L2: Exact antiderivative, boxcar oracle & constant-transmission Landauer identity -/

/-- Exact antiderivative `F(E; μ, kT) = -kT log(1 + exp(-(E - μ)/kT))` of `f((E - μ)/kT)`. -/
noncomputable def fermiPrimitive (E mu kT : ℝ) : ℝ :=
  -kT * Real.log (1 + Real.exp (-(E - mu) / kT))

/-- L2 (a): Overflow-safe `E < μ` branch of `fermiPrimitive`:
`F(E; μ, kT) = (E - μ) - kT log(1 + exp((E - μ)/kT))`. -/
theorem fermiPrimitive_neg_branch (E mu kT : ℝ) (hkT : 0 < kT) :
    fermiPrimitive E mu kT = (E - mu) - kT * Real.log (1 + Real.exp ((E - mu) / kT)) := by
  unfold fermiPrimitive
  set x : ℝ := (E - mu) / kT
  have hneg : -(E - mu) / kT = -x := by dsimp [x]; ring
  rw [hneg]
  have hfac : 1 + Real.exp (-x) = Real.exp (-x) * (1 + Real.exp x) := by
    rw [mul_add, mul_one, ← Real.exp_add, neg_add_cancel, Real.exp_zero, add_comm]
  rw [hfac, Real.log_mul (ne_of_gt (Real.exp_pos (-x))) (ne_of_gt (one_add_exp_pos x)),
    Real.log_exp]
  have hkx : kT * x = E - mu := by
    dsimp [x]
    exact mul_div_cancel₀ (E - mu) (ne_of_gt hkT)
  linarith

/-- L2 (b): `d/dE F(E; μ, kT) = f((E - μ)/kT)` for all `E ∈ ℝ` and `kT > 0`. -/
theorem fermiPrimitive_hasDerivAt (E mu kT : ℝ) (hkT : 0 < kT) :
    HasDerivAt (fun t => fermiPrimitive t mu kT) (fermiDirac ((E - mu) / kT)) E := by
  unfold fermiPrimitive
  have hlin : HasDerivAt (fun t : ℝ => -(t - mu) / kT) (-1 / kT) E := by
    have h1 : HasDerivAt (fun t : ℝ => mu - t) (-1) E := by
      simpa using (hasDerivAt_id E).const_sub mu
    have h1' : (fun t : ℝ => -(t - mu)) = (fun t : ℝ => mu - t) := by
      funext t; ring
    have h2 : HasDerivAt (fun t : ℝ => -(t - mu)) (-1) E := by
      rw [h1']; exact h1
    simpa using h2.div_const kT
  have hexp : HasDerivAt (fun t : ℝ => 1 + Real.exp (-(t - mu) / kT))
      (Real.exp (-(E - mu) / kT) * (-1 / kT)) E := by
    have h := (Real.hasDerivAt_exp (-(E - mu) / kT)).comp E hlin
    simpa using h.const_add (1 : ℝ)
  have hpos : 1 + Real.exp (-(E - mu) / kT) ≠ 0 := ne_of_gt (one_add_exp_pos _)
  have hlog : HasDerivAt (fun t : ℝ => Real.log (1 + Real.exp (-(t - mu) / kT)))
      ((Real.exp (-(E - mu) / kT) * (-1 / kT)) / (1 + Real.exp (-(E - mu) / kT))) E :=
    hexp.log hpos
  have hmul := hlog.const_mul (-kT)
  convert hmul using 1
  have hneg : -(E - mu) / kT = -((E - mu) / kT) := by ring
  rw [fermiDirac_neg_exp_form, ← hneg]
  have hkTne : kT ≠ 0 := ne_of_gt hkT
  field_simp [hkTne, hpos]

/-- L2 (c): **Exact Closed-Form Boxcar Integral** for a single Fermi function at `kT > 0`. -/
theorem fermi_interval_integral_exact (a b mu kT : ℝ) (hkT : 0 < kT) :
    (∫ E in a..b, fermiDirac ((E - mu) / kT)) =
      fermiPrimitive b mu kT - fermiPrimitive a mu kT := by
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt
  · intro E _
    exact fermiPrimitive_hasDerivAt E mu kT hkT
  · have hcont : Continuous (fun E : ℝ => fermiDirac ((E - mu) / kT)) := by
      unfold fermiDirac
      exact Continuous.inv₀ (continuous_const.add (Real.continuous_exp.comp
        ((continuous_id.sub continuous_const).div_const kT)))
        (fun E => ne_of_gt (one_add_exp_pos _))
    exact hcont.intervalIntegrable a b

/-- L2 (d): **Exact Closed-Form Boxcar Landauer Oracle** (for arbitrary `kT_L, kT_R > 0`,
including pure thermoelectric `V = 0, T_L ≠ T_R`). -/
theorem fermiDiff_boxcar_integral_exact (a b muL kTL muR kTR : ℝ)
    (hkTL : 0 < kTL) (hkTR : 0 < kTR) :
    (∫ E in a..b, fermiDiff E muL kTL muR kTR) =
      (fermiPrimitive b muL kTL - fermiPrimitive a muL kTL) -
      (fermiPrimitive b muR kTR - fermiPrimitive a muR kTR) := by
  have hcontL : Continuous (fun E : ℝ => fermiDirac ((E - muL) / kTL)) := by
    unfold fermiDirac
    exact Continuous.inv₀ (continuous_const.add (Real.continuous_exp.comp
      ((continuous_id.sub continuous_const).div_const kTL)))
      (fun E => ne_of_gt (one_add_exp_pos _))
  have hcontR : Continuous (fun E : ℝ => fermiDirac ((E - muR) / kTR)) := by
    unfold fermiDirac
    exact Continuous.inv₀ (continuous_const.add (Real.continuous_exp.comp
      ((continuous_id.sub continuous_const).div_const kTR)))
      (fun E => ne_of_gt (one_add_exp_pos _))
  unfold fermiDiff
  rw [intervalIntegral.integral_sub (hcontL.intervalIntegrable a b) (hcontR.intervalIntegrable a b),
    fermi_interval_integral_exact a b muL kTL hkTL,
    fermi_interval_integral_exact a b muR kTR hkTR]

/-- Helper: `log(1 + exp(-(R - μ)/kT)) → 0` as `R → +∞` for `kT > 0`. -/
private theorem tendsto_log_one_add_exp_pos_tail (mu kT : ℝ) (hkT : 0 < kT) :
    Tendsto (fun R : ℝ => Real.log (1 + Real.exp (-(R - mu) / kT))) atTop (nhds 0) := by
  have harg : Tendsto (fun R : ℝ => -(R - mu) / kT) atTop atBot := by
    have h1 : Tendsto (fun R : ℝ => R - mu) atTop atTop :=
      tendsto_atTop_add_const_right atTop (-mu) tendsto_id
    have h2 : Tendsto (fun R : ℝ => -(R - mu)) atTop atBot :=
      tendsto_neg_atTop_atBot.comp h1
    exact h2.atBot_div_const hkT
  have hexp : Tendsto (fun R : ℝ => Real.exp (-(R - mu) / kT)) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp harg
  have hadd : Tendsto (fun R : ℝ => 1 + Real.exp (-(R - mu) / kT)) atTop (nhds (1 + 0)) :=
    tendsto_const_nhds.add hexp
  have hlog := (Real.continuousAt_log (by norm_num : (1 + 0 : ℝ) ≠ 0)).tendsto.comp hadd
  simpa [Function.comp_def] using hlog

/-- Helper: `log(1 + exp((-R - μ)/kT)) → 0` as `R → +∞` for `kT > 0`. -/
private theorem tendsto_log_one_add_exp_neg_tail (mu kT : ℝ) (hkT : 0 < kT) :
    Tendsto (fun R : ℝ => Real.log (1 + Real.exp ((-R - mu) / kT))) atTop (nhds 0) := by
  have harg : Tendsto (fun R : ℝ => (-R - mu) / kT) atTop atBot := by
    have h1 : Tendsto (fun R : ℝ => -R) atTop atBot := tendsto_neg_atTop_atBot
    have h2 : Tendsto (fun R : ℝ => -R + (-mu)) atTop atBot :=
      tendsto_atBot_add_const_right atTop (-mu) h1
    have h2' : (fun R : ℝ => (-R - mu) / kT) = (fun R : ℝ => (-R + (-mu)) / kT) := by
      funext R; ring
    rw [h2']
    exact h2.atBot_div_const hkT
  have hexp : Tendsto (fun R : ℝ => Real.exp ((-R - mu) / kT)) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp harg
  have hadd : Tendsto (fun R : ℝ => 1 + Real.exp ((-R - mu) / kT)) atTop (nhds (1 + 0)) :=
    tendsto_const_nhds.add hexp
  have hlog := (Real.continuousAt_log (by norm_num : (1 + 0 : ℝ) ≠ 0)).tendsto.comp hadd
  simpa [Function.comp_def] using hlog

/-- L2 (e): **Exact Full-Line Constant-Transmission Landauer Identity.**
For constant `T_0` and ANY positive temperatures `kT_L, kT_R > 0` (even `kT_L ≠ kT_R`):
`lim_{R → ∞} ∫_{-R}^R T_0 [f_L(E) - f_R(E)] dE = T_0 (μ_L - μ_R)`. -/
theorem constant_transmission_landauer_limit (T0 muL kTL muR kTR : ℝ)
    (hkTL : 0 < kTL) (hkTR : 0 < kTR) :
    Tendsto (fun R : ℝ => ∫ E in (-R)..R, T0 * fermiDiff E muL kTL muR kTR)
      atTop (nhds (T0 * (muL - muR))) := by
  have heq : ∀ R : ℝ,
      (∫ E in (-R)..R, T0 * fermiDiff E muL kTL muR kTR) =
      T0 * (
        (-kTL * Real.log (1 + Real.exp (-(R - muL) / kTL))) +
        (kTR * Real.log (1 + Real.exp (-(R - muR) / kTR))) +
        (kTL * Real.log (1 + Real.exp ((-R - muL) / kTL))) -
        (kTR * Real.log (1 + Real.exp ((-R - muR) / kTR))) +
        (muL - muR)) := by
    intro R
    rw [intervalIntegral.integral_const_mul,
      fermiDiff_boxcar_integral_exact (-R) R muL kTL muR kTR hkTL hkTR,
      fermiPrimitive_neg_branch (-R) muL kTL hkTL,
      fermiPrimitive_neg_branch (-R) muR kTR hkTR]
    unfold fermiPrimitive
    ring
  simp_rw [heq]
  have ht1 : Tendsto (fun R : ℝ => -kTL * Real.log (1 + Real.exp (-(R - muL) / kTL)))
      atTop (nhds (-kTL * 0)) :=
    tendsto_const_nhds.mul (tendsto_log_one_add_exp_pos_tail muL kTL hkTL)
  have ht2 : Tendsto (fun R : ℝ => kTR * Real.log (1 + Real.exp (-(R - muR) / kTR)))
      atTop (nhds (kTR * 0)) :=
    tendsto_const_nhds.mul (tendsto_log_one_add_exp_pos_tail muR kTR hkTR)
  have ht3 : Tendsto (fun R : ℝ => kTL * Real.log (1 + Real.exp ((-R - muL) / kTL)))
      atTop (nhds (kTL * 0)) :=
    tendsto_const_nhds.mul (tendsto_log_one_add_exp_neg_tail muL kTL hkTL)
  have ht4 : Tendsto (fun R : ℝ => kTR * Real.log (1 + Real.exp ((-R - muR) / kTR)))
      atTop (nhds (kTR * 0)) :=
    tendsto_const_nhds.mul (tendsto_log_one_add_exp_neg_tail muR kTR hkTR)
  have hsum := (((ht1.add ht2).add ht3).sub ht4).add (tendsto_const_nhds (x := muL - muR))
  have hmul := tendsto_const_nhds.mul hsum (a := T0)
  simpa using hmul

/-- L2 (f): Exact `T = 0` Ohmic step-limit integral `∫_{μ_R}^{μ_L} T_0 dE = T_0 (μ_L - μ_R)`. -/
theorem zero_temp_constant_transmission_exact (T0 muL muR : ℝ) :
    (∫ _E in muR..muL, T0) = T0 * (muL - muR) := by
  rw [intervalIntegral.integral_const, smul_eq_mul, mul_comm]

/-! ## Section L3: Exact conductance kernel & `α_V`-independence at zero bias -/

/-- Overflow-safe conductance broadening kernel `-∂_E f = exp(-|x|) / (kT (1 + exp(-|x|))²)`. -/
noncomputable def negFermiDeriv (E mu kT : ℝ) : ℝ :=
  Real.exp (-|(E - mu) / kT|) / (kT * (1 + Real.exp (-|(E - mu) / kT|)) ^ 2)

theorem negFermiDeriv_nonneg (E mu kT : ℝ) (hkT : 0 < kT) :
    0 ≤ negFermiDeriv E mu kT := by
  unfold negFermiDeriv
  exact div_nonneg (le_of_lt (Real.exp_pos _))
    (mul_nonneg (le_of_lt hkT) (sq_nonneg _))

/-- Equivalence of `exp(-|x|) / (1 + exp(-|x|))²` with `exp(x) / (1 + exp(x))²` for all `x ∈ ℝ`. -/
private theorem exp_neg_abs_div_sq (x : ℝ) :
    Real.exp (-|x|) / (1 + Real.exp (-|x|)) ^ 2 = Real.exp x / (1 + Real.exp x) ^ 2 := by
  rcases le_or_gt 0 x with hge | hlt
  · rw [abs_of_nonneg hge]
    have h1 : 1 + Real.exp (-x) ≠ 0 := ne_of_gt (one_add_exp_pos (-x))
    have h2 : 1 + Real.exp x ≠ 0 := ne_of_gt (one_add_exp_pos x)
    have hexp : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
    rw [Real.exp_neg]
    field_simp [h1, h2, hexp]
    ring
  · rw [abs_of_neg hlt, neg_neg]

/-- L3 (a): Exact energy derivative `∂_E f((E - μ)/kT) = -negFermiDeriv E mu kT`. -/
theorem fermiDirac_hasDerivAt_energy (E mu kT : ℝ) (hkT : 0 < kT) :
    HasDerivAt (fun t => fermiDirac ((t - mu) / kT)) (-negFermiDeriv E mu kT) E := by
  unfold fermiDirac
  have hlin : HasDerivAt (fun t : ℝ => (t - mu) / kT) (1 / kT) E := by
    simpa using ((hasDerivAt_id E).sub_const mu).div_const kT
  have hden : HasDerivAt (fun t : ℝ => 1 + Real.exp ((t - mu) / kT))
      (Real.exp ((E - mu) / kT) * (1 / kT)) E := by
    have h := (Real.hasDerivAt_exp ((E - mu) / kT)).comp E hlin
    simpa using h.const_add (1 : ℝ)
  have hne : 1 + Real.exp ((E - mu) / kT) ≠ 0 := ne_of_gt (one_add_exp_pos _)
  have hinv := hden.inv hne
  convert hinv using 1
  unfold negFermiDeriv
  have hsym := exp_neg_abs_div_sq ((E - mu) / kT)
  have hkTne : kT ≠ 0 := ne_of_gt hkT
  have hne2 : (1 + Real.exp ((E - mu) / kT)) ^ 2 ≠ 0 := pow_ne_zero 2 hne
  have hstep : Real.exp (-|(E - mu) / kT|) / (kT * (1 + Real.exp (-|(E - mu) / kT|)) ^ 2) =
      Real.exp ((E - mu) / kT) / (kT * (1 + Real.exp ((E - mu) / kT)) ^ 2) := by
    rw [div_mul_eq_div_div_swap, hsym, ← div_mul_eq_div_div_swap]
  rw [hstep]
  field_simp [hkTne, hne2]

private lemma fermiDirac_comp_hasDerivAt {g : ℝ → ℝ} {g' x : ℝ} (hg : HasDerivAt g g' x) :
    HasDerivAt (fun v => fermiDirac (g v))
      (-(Real.exp (g x) / (1 + Real.exp (g x)) ^ 2) * g') x := by
  have h1 : HasDerivAt (fun v => 1 + Real.exp (g v)) (Real.exp (g x) * g') x :=
    (hg.exp).const_add (1 : ℝ)
  have h2 : HasDerivAt (fun v => fermiDirac (g v))
      (-(Real.exp (g x) * g') / (1 + Real.exp (g x)) ^ 2) x :=
    h1.inv (ne_of_gt (one_add_exp_pos (g x)))
  exact h2.congr_deriv (by ring)

/-- L3 (b): Exact bias derivative of `fermiDiff` for ANY split `α ∈ ℝ` and `kT_L, kT_R > 0`:
`∂/∂V [f_L(E) - f_R(E)] = α (-∂_E f_L) + (1 - α) (-∂_E f_R)`. -/
theorem fermiDiff_hasDerivAt_bias (E EF V α kTL kTR : ℝ)
    (hkTL : 0 < kTL) (hkTR : 0 < kTR) :
    HasDerivAt
      (fun v => fermiDiff E (EF + α * v) kTL (EF - (1 - α) * v) kTR)
      (α * negFermiDeriv E (EF + α * V) kTL + (1 - α) * negFermiDeriv E (EF - (1 - α) * V) kTR)
      V := by
  have hL_inner : HasDerivAt (fun v : ℝ => E - (EF + α * v)) (-α) V := by
    have h1 : HasDerivAt (fun v : ℝ => α * v) α V := by
      simpa using (hasDerivAt_id V).const_mul α
    have h2 : HasDerivAt (fun v : ℝ => EF + α * v) α V := h1.const_add EF
    simpa using h2.const_sub E
  have hR_inner : HasDerivAt (fun v : ℝ => E - (EF - (1 - α) * v)) (1 - α) V := by
    have h1 : HasDerivAt (fun v : ℝ => (1 - α) * v) (1 - α) V := by
      simpa using (hasDerivAt_id V).const_mul (1 - α)
    have h2 : HasDerivAt (fun v : ℝ => EF - (1 - α) * v) (-(1 - α)) V := by
      simpa using h1.const_sub EF
    simpa using h2.const_sub E
  have hL_arg : HasDerivAt (fun v : ℝ => (E - (EF + α * v)) / kTL) (-α / kTL) V :=
    hL_inner.div_const kTL
  have hR_arg : HasDerivAt (fun v : ℝ => (E - (EF - (1 - α) * v)) / kTR) ((1 - α) / kTR) V :=
    hR_inner.div_const kTR
  have hL : HasDerivAt (fun v => fermiDirac ((E - (EF + α * v)) / kTL))
      (α * negFermiDeriv E (EF + α * V) kTL) V := by
    refine (fermiDirac_comp_hasDerivAt hL_arg).congr_deriv ?_
    unfold negFermiDeriv
    rw [div_mul_eq_div_div_swap, exp_neg_abs_div_sq, ← div_mul_eq_div_div_swap]
    have hkTLne : kTL ≠ 0 := ne_of_gt hkTL
    have hneL : (1 + Real.exp ((E - (EF + α * V)) / kTL)) ^ 2 ≠ 0 :=
      pow_ne_zero 2 (ne_of_gt (one_add_exp_pos _))
    field_simp [hkTLne, hneL]
  have hR : HasDerivAt (fun v => fermiDirac ((E - (EF - (1 - α) * v)) / kTR))
      (-((1 - α) * negFermiDeriv E (EF - (1 - α) * V) kTR)) V := by
    refine (fermiDirac_comp_hasDerivAt hR_arg).congr_deriv ?_
    unfold negFermiDeriv
    rw [div_mul_eq_div_div_swap, exp_neg_abs_div_sq, ← div_mul_eq_div_div_swap]
    have hkTRne : kTR ≠ 0 := ne_of_gt hkTR
    have hneR : (1 + Real.exp ((E - (EF - (1 - α) * V)) / kTR)) ^ 2 ≠ 0 :=
      pow_ne_zero 2 (ne_of_gt (one_add_exp_pos _))
    field_simp [hkTRne, hneR]
  change HasDerivAt
    (fun v => fermiDirac ((E - (EF + α * v)) / kTL) - fermiDirac ((E - (EF - (1 - α) * v)) / kTR))
    (α * negFermiDeriv E (EF + α * V) kTL + (1 - α) * negFermiDeriv E (EF - (1 - α) * V) kTR) V
  exact (hL.fun_sub hR).congr_deriv (by ring)

/-- L3 (c): **Exact Zero-Bias Conductance `α_V`-Independence.**
At `V = 0` and equal temperature `kT_L = kT_R = kT > 0`, the bias derivative equals
`-∂_E f(E - E_F)` strictly independent of the voltage-split parameter `α ∈ ℝ`! -/
theorem zeroBias_conductance_kernel_indep_alpha (E EF α kT : ℝ) (hkT : 0 < kT) :
    HasDerivAt
      (fun v => fermiDiff E (EF + α * v) kT (EF - (1 - α) * v) kT)
      (negFermiDeriv E EF kT) 0 := by
  have h := fermiDiff_hasDerivAt_bias E EF 0 α kT kT hkT hkT
  convert h using 1
  simp only [mul_zero, add_zero, sub_zero]
  ring

/-! ## Section L4: Quadrature-level current, conductance & power dissipation guarantees -/

section SectionL4

variable {ι : Type*} [Fintype ι]

/-- Finite quadrature Landauer current integral `∑_q w_q T(E_q) [f_L(E_q) - f_R(E_q)]`. -/
noncomputable def quadCurrent (w Evals : ι → ℝ) (T : ℝ → ℝ) (EF V α kTL kTR : ℝ) : ℝ :=
  ∑ q, w q * T (Evals q) * fermiDiff (Evals q) (EF + α * V) kTL (EF - (1 - α) * V) kTR

/-- Finite quadrature fixed-H analytic differential conductance `dI/dV`. -/
noncomputable def quadConductance (w Evals : ι → ℝ) (T : ℝ → ℝ) (EF V α kTL kTR : ℝ) : ℝ :=
  ∑ q, w q * T (Evals q) *
    (α * negFermiDeriv (Evals q) (EF + α * V) kTL +
      (1 - α) * negFermiDeriv (Evals q) (EF - (1 - α) * V) kTR)

/-- L4 (a): Zero-bias vanishing at equal temperature (`V = 0, T_L = T_R → I = 0`). -/
theorem quadCurrent_zero_bias (w Evals : ι → ℝ) (T : ℝ → ℝ) (EF α kT : ℝ) :
    quadCurrent w Evals T EF 0 α kT kT = 0 := by
  unfold quadCurrent fermiDiff
  simp

/-- L4 (b): Exact bias-reversal antisymmetry `I(-V) = -I(V)` for fixed `T(E)`,
symmetric split `α = 1/2`, and equal lead temperatures `T_L = T_R`. -/
theorem quadCurrent_bias_antisymm (w Evals : ι → ℝ) (T : ℝ → ℝ) (EF V kT : ℝ) :
    quadCurrent w Evals T EF (-V) (1 / 2) kT kT =
      -quadCurrent w Evals T EF V (1 / 2) kT kT := by
  unfold quadCurrent
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro q _
  have h1 : (1 / 2 : ℝ) * (-V) = (-V) / 2 := by ring
  have h2 : (1 - (1 / 2 : ℝ)) * (-V) = (-V) / 2 := by ring
  have h3 : (1 / 2 : ℝ) * V = V / 2 := by ring
  have h4 : (1 - (1 / 2 : ℝ)) * V = V / 2 := by ring
  rw [h1, h2, h3, h4, fermiDiff_bias_antisymm]
  ring

/-- L4 (c): **Non-Negativity of Electrical Power Dissipation (`V · I(V) ≥ 0`)**
for ANY bias split `α ∈ ℝ`, positive quadrature weights `w_q ≥ 0`, non-negative
transmission `T(E_q) ≥ 0`, and equal positive lead temperatures `T_L = T_R = kT > 0`. -/
theorem quadCurrent_power_nonneg (w Evals : ι → ℝ) (T : ℝ → ℝ) (EF V α kT : ℝ)
    (hw : ∀ q, 0 ≤ w q) (hT : ∀ q, 0 ≤ T (Evals q)) (hkT : 0 < kT) :
    0 ≤ V * quadCurrent w Evals T EF V α kT kT := by
  unfold quadCurrent
  rw [Finset.mul_sum]
  apply Finset.sum_nonneg
  intro q _
  have hmu : (EF + α * V) - (EF - (1 - α) * V) = V := by ring
  have hp := fermiDiff_power_pointwise_nonneg (Evals q) (EF + α * V) (EF - (1 - α) * V) kT hkT
  rw [hmu] at hp
  have hwt : 0 ≤ w q * T (Evals q) := mul_nonneg (hw q) (hT q)
  have hrearr : V * (w q * T (Evals q) *
      fermiDiff (Evals q) (EF + α * V) kT (EF - (1 - α) * V) kT) =
      (w q * T (Evals q)) *
      (V * fermiDiff (Evals q) (EF + α * V) kT (EF - (1 - α) * V) kT) := by ring
  rw [hrearr]
  exact mul_nonneg hwt hp

/-- L4 (d): **Exact Fixed-H Differential Conductance Derivative Identity.**
For any finite quadrature mesh, `d/dV (quadCurrent) = quadConductance` identically for
every `V, α ∈ ℝ` and `kT_L, kT_R > 0`. -/
theorem quadCurrent_hasDerivAt_conductance (w Evals : ι → ℝ) (T : ℝ → ℝ)
    (EF V α kTL kTR : ℝ) (hkTL : 0 < kTL) (hkTR : 0 < kTR) :
    HasDerivAt (fun v => quadCurrent w Evals T EF v α kTL kTR)
      (quadConductance w Evals T EF V α kTL kTR) V := by
  unfold quadCurrent quadConductance
  have hterm : ∀ q ∈ Finset.univ,
      HasDerivAt
        (fun v => w q * T (Evals q) *
          fermiDiff (Evals q) (EF + α * v) kTL (EF - (1 - α) * v) kTR)
        (w q * T (Evals q) *
          (α * negFermiDeriv (Evals q) (EF + α * V) kTL +
            (1 - α) * negFermiDeriv (Evals q) (EF - (1 - α) * V) kTR))
        V := by
    intro q _
    exact (fermiDiff_hasDerivAt_bias (Evals q) EF V α kTL kTR hkTL hkTR).const_mul
      (w q * T (Evals q))
  exact HasDerivAt.fun_sum hterm

end SectionL4

/-! ## Axiom Audits (`scripts/check_lean.sh`) -/

#print axioms fermiDirac_pos
#print axioms fermiDirac_lt_one
#print axioms fermiDirac_neg_exp_form
#print axioms fermiDirac_strictAnti
#print axioms fermiDiff_expm1_branches
#print axioms fermiDiff_eq_sinh_div_cosh
#print axioms fermiDiff_pos_of_lt
#print axioms fermiDiff_power_pointwise_nonneg
#print axioms fermiDiff_bias_antisymm
#print axioms fermiPrimitive_neg_branch
#print axioms fermiPrimitive_hasDerivAt
#print axioms fermi_interval_integral_exact
#print axioms fermiDiff_boxcar_integral_exact
#print axioms constant_transmission_landauer_limit
#print axioms zero_temp_constant_transmission_exact
#print axioms negFermiDeriv_nonneg
#print axioms fermiDirac_hasDerivAt_energy
#print axioms fermiDiff_hasDerivAt_bias
#print axioms zeroBias_conductance_kernel_indep_alpha
#print axioms quadCurrent_zero_bias
#print axioms quadCurrent_bias_antisymm
#print axioms quadCurrent_power_nonneg
#print axioms quadCurrent_hasDerivAt_conductance

end BaandiMath.NegfLandauerIV

