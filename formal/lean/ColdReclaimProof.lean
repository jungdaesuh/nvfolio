/-!
# Machine-Checked Lean 4 Proof of `cold_reclaim.py` Backoff & Cap Invariants

Proves core arithmetic and monotonicity bounds for `cold_reclaim.py` without `sorry`
or external dependencies (standard Lean 4 core only):
  1. `refault_max_bounds` — `max dRefault dZswpin` avoids double-counting overlapping
     zswap refaults (`≤ dRefault + dZswpin`) while upper-bounding each counter.
  2. `clampedBackoff_in_bounds` — exponential backoff clamped to `[base, maxB]`
     (for `base ≤ maxB`, enforced by CR-2) stays strictly within `[base, maxB]`
     for every strike count `k`.
  3. `ntpClamp_in_bounds` — backward wall-clock (NTP) clamping `min until (now + maxB)`
     (enforced by CR-3) guarantees remaining cooldown never exceeds `maxB`.
  4. `scopeCap_le_anon` — per-scope reclaim cap `(anon * pct) / 100 ≤ anon` for `pct ≤ 100`.
-/

namespace ColdReclaimFormal

/-- `max dRefault dZswpin` never double-counts overlapping zswap refaults (`≤ dRefault + dZswpin`)
    and still upper-bounds each individual signal. -/
theorem refault_max_bounds (dRefault dZswpin : Nat) :
    dRefault ≤ max dRefault dZswpin ∧
    dZswpin ≤ max dRefault dZswpin ∧
    max dRefault dZswpin ≤ dRefault + dZswpin := by
  refine ⟨Nat.le_max_left _ _, Nat.le_max_right _ _, ?_⟩
  omega

/-- Exponential backoff clamped to `[base, maxB]` (when `base ≤ maxB`) stays strictly in bounds
    for EVERY strike count `k : Nat`. -/
def clampedBackoff (base maxB k : Nat) : Nat :=
  min maxB (base * (2 ^ k))

theorem clampedBackoff_in_bounds (base maxB k : Nat) (hbm : base ≤ maxB) :
    base ≤ clampedBackoff base maxB k ∧ clampedBackoff base maxB k ≤ maxB := by
  unfold clampedBackoff
  have hpow : 1 ≤ 2 ^ k := Nat.one_le_pow k 2 (by decide)
  have hmul : base ≤ base * (2 ^ k) := by
    calc base = base * 1 := (Nat.mul_one base).symm
    _ ≤ base * (2 ^ k) := Nat.mul_le_mul_left base hpow
  constructor
  · exact Nat.le_min.mpr ⟨hbm, hmul⟩
  · exact Nat.min_le_left _ _

/-- Backward wall-clock (NTP) clamp bounds every persisted `backoff_until_ts` to `now + maxB`. -/
def ntpClamp (untilTs now maxB : Nat) : Nat :=
  min untilTs (now + maxB)

theorem ntpClamp_in_bounds (untilTs now maxB : Nat) :
    ntpClamp untilTs now maxB ≤ now + maxB ∧ ntpClamp untilTs now maxB ≤ untilTs := by
  unfold ntpClamp
  exact ⟨Nat.min_le_right _ _, Nat.min_le_left _ _⟩

/-- Per-scope reclaim cap `(anon * pct) / 100` never exceeds `anon` for any `pct ≤ 100`. -/
theorem scopeCap_le_anon (anon pct : Nat) (hpct : pct ≤ 100) :
    (anon * pct) / 100 ≤ anon := by
  have h : anon * pct ≤ anon * 100 := Nat.mul_le_mul_left anon hpct
  exact Nat.div_le_of_le_mul (by omega)

end ColdReclaimFormal

#print axioms ColdReclaimFormal.refault_max_bounds
#print axioms ColdReclaimFormal.clampedBackoff_in_bounds
#print axioms ColdReclaimFormal.ntpClamp_in_bounds
#print axioms ColdReclaimFormal.scopeCap_le_anon
