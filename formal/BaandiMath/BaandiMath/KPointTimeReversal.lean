import Lean

/-!
# Exact time reversal of a uniform reciprocal mesh

On axis `i`, label `m` denotes the fractional position `(m + b/2)/n`
modulo integers, with `b = 0` or `1`. Time reversal has label
`(-m - b) mod n`. This module models the discrete labels, not the
production coordinate tolerance or floating-point weight additions.
-/

namespace BaandiMath.KPointTimeReversal

/-- The canonical label for the negative of a mesh point on one axis. -/
def axisPartner {n : Nat} (shifted : Bool) (m : Fin n) : Fin n :=
  if shifted then
    ⟨n - 1 - m.val, by have := m.isLt; omega⟩
  else if h : m.val = 0 then
    ⟨0, by have := m.isLt; omega⟩
  else
    ⟨n - m.val, by have := m.isLt; omega⟩

/-- In doubled grid units the two positions sum to 0 or one full period.
This connects the piecewise label algorithm to reciprocal-space negation. -/
theorem axisPartner_negates {n : Nat} (shifted : Bool) (m : Fin n) :
    m.val + (axisPartner shifted m).val + (if shifted then 1 else 0) = 0 ∨
    m.val + (axisPartner shifted m).val + (if shifted then 1 else 0) = n := by
  have hm := m.isLt
  cases shifted with
  | false => simp [axisPartner]; split <;> simp_all <;> omega
  | true => simp [axisPartner]; omega

theorem axisPartner_involution {n : Nat} (shifted : Bool) (m : Fin n) :
    axisPartner shifted (axisPartner shifted m) = m := by
  apply Fin.ext
  have hm := m.isLt
  cases shifted with
  | false =>
    by_cases h0 : m.val = 0
    · simp [axisPartner, h0]
    · have hcomp : n - m.val ≠ 0 := by omega
      simp [axisPartner, h0, hcomp]
      omega
  | true => simp [axisPartner]; omega

/-- Three axes, including anisotropic meshes and independently shifted axes. -/
def partner {n : Fin 3 → Nat} (shifted : Fin 3 → Bool)
    (m : (i : Fin 3) → Fin (n i)) : (i : Fin 3) → Fin (n i) :=
  fun i => axisPartner (shifted i) (m i)

theorem partner_involution {n : Fin 3 → Nat} (shifted : Fin 3 → Bool)
    (m : (i : Fin 3) → Fin (n i)) :
    partner shifted (partner shifted m) = m := by
  funext i
  exact axisPartner_involution (shifted i) (m i)

section Representatives

variable {α : Type} (p : α → α) (key : α → Nat)

/-- Use an injective row-major key when comparing production enumeration order. -/
def representative (x : α) : α :=
  if key x ≤ key (p x) then x else p x

theorem representative_mem (x : α) :
    representative p key x = x ∨ representative p key x = p x := by
  unfold representative
  split <;> simp

theorem representative_partner
    (hp : ∀ x, p (p x) = x)
    (hkey : ∀ {x y}, key x = key y → x = y) (x : α) :
    representative p key (p x) = representative p key x := by
  unfold representative
  rw [hp x]
  split <;> split <;> try rfl
  · exact hkey (by omega)
  · omega

/-- The representative partitions the mesh into exactly the fixed points
and pairs of the involution; it never merges distinct orbits. -/
theorem representative_eq_iff
    (hp : ∀ x, p (p x) = x)
    (hkey : ∀ {x y}, key x = key y → x = y) (x y : α) :
    representative p key x = representative p key y ↔ x = y ∨ x = p y := by
  constructor
  · intro he
    rcases representative_mem p key x with hx | hx <;>
      rcases representative_mem p key y with hy | hy <;> rw [hx, hy] at he
    · exact Or.inl he
    · exact Or.inr he
    · exact Or.inr (by simpa [hp x] using congrArg p he)
    · exact Or.inl (by simpa [hp x, hp y] using congrArg p he)
  · intro h
    rcases h with h | h
    · rw [h]
    · rw [h, representative_partner p key hp hkey]

/-- Occupancy count per orbit; normalized weights are this count divided by
the number of labels in the mesh. No rounding claim is made here. -/
def multiplicity [DecidableEq α] (x : α) : Nat := if p x = x then 1 else 2

theorem multiplicity_fixed_iff [DecidableEq α] (x : α) :
    multiplicity p x = 1 ↔ p x = x := by
  simp [multiplicity]

theorem multiplicity_pair_iff [DecidableEq α] (x : α) :
    multiplicity p x = 2 ↔ p x ≠ x := by
  simp [multiplicity]

end Representatives

#print axioms axisPartner_negates
#print axioms axisPartner_involution
#print axioms partner_involution
#print axioms representative_eq_iff
#print axioms multiplicity_fixed_iff
#print axioms multiplicity_pair_iff

end BaandiMath.KPointTimeReversal
