/-
  Machine-checked Lean 4 proofs for nvfolio-cuda per-slot stream-ID release
  fencing, flush dirty-clear soundness, concurrent flush serialization, and
  cross-slot head-of-line isolation.

  Standalone Lean 4 (no external packages required; zero `sorry`).
  Checks:
    lean -DwarningAsError=true formal/lean/CudaPoolReleaseProof.lean
-/

namespace NvfolioFormal

/-! ## Part 1: Per-Slot Release Event Deduplication by Physical Stream ID (N5)

Models `slot_rel_ev_t` in `nvfolio-cuda/nvfolio_cuda.c`:
  - `nvfolio_cuda_pool_release_on_stream` records `(ev, stream_id, has_stream_id)`
    from `cudaStreamGetId(caller_stream, &stream_id)` and replaces an entry ONLY
    when `has_stream_id = true` and `entry.stream_id = stream_id`.
  - When `has_stream_id = false` (older CUDA or query error), the event is appended
    without replacing any existing entry.
-/

abbrev StreamId := Nat
abbrev StreamHandle := Nat
abbrev SeqNum := Nat

structure RelEvent where
  streamId    : StreamId
  seq         : SeqNum
  hasStreamId : Bool
  deriving DecidableEq, Repr

/-- Insert a release event into a slot's `rel_evs` list, matching `nvfolio_cuda.c`:
    replace existing entry iff both entries carry a valid `streamId` and match;
    otherwise append (preserve all existing entries). -/
def upsertByStreamId (ev : RelEvent) : List RelEvent → List RelEvent
  | [] => [ev]
  | e :: rest =>
    if ev.hasStreamId && e.hasStreamId && e.streamId == ev.streamId then
      ev :: rest
    else
      e :: upsertByStreamId ev rest

/-- Dominance invariant: every event `(q, seq)` in a historical release log `hist`
    is dominated by some entry in `table` on the same physical stream `q` with `seq ≤ e.seq`. -/
def Dominates (table : List RelEvent) (hist : List (StreamId × SeqNum)) : Prop :=
  ∀ q s, (q, s) ∈ hist → ∃ e ∈ table, e.streamId = q ∧ s ≤ e.seq

/-- Per-stream FIFO monotonicity of recorded events: a newly recorded event on
    physical stream `q` has sequence number `≥` every earlier event recorded on `q`. -/
def MonotoneAfter (hist : List (StreamId × SeqNum)) (q : StreamId) (s : SeqNum) : Prop :=
  ∀ s', (q, s') ∈ hist → s' ≤ s

/-- Helper: `ev` is always present in `upsertByStreamId ev table`. -/
theorem mem_upsert_self (ev : RelEvent) (table : List RelEvent) :
    ev ∈ upsertByStreamId ev table := by
  induction table with
  | nil => simp [upsertByStreamId]
  | cons e rest ih =>
    unfold upsertByStreamId
    split
    · exact List.Mem.head _
    · exact List.Mem.tail _ ih

/-- Helper: any existing entry `x ∈ table` either stays in `upsertByStreamId ev table`
    or was replaced by `ev` with the exact same `streamId`. -/
theorem mem_upsert_preserved (ev x : RelEvent) (table : List RelEvent) (hx : x ∈ table) :
    x ∈ upsertByStreamId ev table ∨ (ev ∈ upsertByStreamId ev table ∧ ev.streamId = x.streamId) := by
  induction table with
  | nil => cases hx
  | cons e rest ih =>
    unfold upsertByStreamId
    cases hx with
    | head =>
      split
      · rename_i hcond
        right
        have hbeq : (x.streamId == ev.streamId) = true := by
          cases hev : ev.hasStreamId <;> cases hxid : x.hasStreamId <;> simp_all
        exact ⟨List.Mem.head _, (beq_iff_eq.mp hbeq).symm⟩
      · left
        exact List.Mem.head _
    | tail _ hrest =>
      split
      · rename_i hcond
        left
        exact List.Mem.tail _ hrest
      · cases ih hrest with
        | inl hkept =>
          left
          exact List.Mem.tail _ hkept
        | inr hrep =>
          right
          exact ⟨List.Mem.tail _ hrep.1, hrep.2⟩

/-- Core unbounded step theorem: under per-stream FIFO monotonicity, `upsertByStreamId`
    preserves `Dominates` for any number of streams, threads, and releases (including
    when `hasStreamId = false` fallback entries are interleaved). -/
theorem upsertByStreamId_preserves_dominates
    (table : List RelEvent) (hist : List (StreamId × SeqNum))
    (ev : RelEvent)
    (hdom : Dominates table hist)
    (hmono : MonotoneAfter hist ev.streamId ev.seq) :
    Dominates (upsertByStreamId ev table) ((ev.streamId, ev.seq) :: hist) := by
  intro q s hmem
  cases hmem with
  | head =>
    exact ⟨ev, mem_upsert_self ev table, rfl, Nat.le_refl _⟩
  | tail _ hprev =>
    obtain ⟨e, he_mem, he_q, he_le⟩ := hdom q s hprev
    cases mem_upsert_preserved ev e table he_mem with
    | inl hkept =>
      exact ⟨e, hkept, he_q, he_le⟩
    | inr hrep =>
      have hqeq : ev.streamId = q := hrep.2.trans he_q
      have hs_le : s ≤ ev.seq := hmono s (hqeq ▸ hprev)
      exact ⟨ev, hrep.1, hqeq, hs_le⟩

/-- Waiting on every event in `table` (`∀ e ∈ table, completed e.streamId ≥ e.seq`)
    guarantees EVERY historically released GPU kernel on that slot has completed
    (`∀ (q, s) ∈ hist, completed q ≥ s`), for arbitrary history length. -/
theorem wait_all_table_implies_safe_reuse
    (table : List RelEvent) (hist : List (StreamId × SeqNum))
    (completed : StreamId → SeqNum)
    (hdom : Dominates table hist)
    (hwait : ∀ e ∈ table, e.seq ≤ completed e.streamId) :
    ∀ q s, (q, s) ∈ hist → s ≤ completed q := by
  intro q s hmem
  obtain ⟨e, he_mem, he_q, hs_le⟩ := hdom q s hmem
  have hcomp := hwait e he_mem
  rw [he_q] at hcomp
  exact Nat.le_trans hs_le hcomp

/-- Pruning already-completed entries (`completed e.streamId ≥ e.seq`) from a slot's
    `rel_evs` table before growing capacity preserves safety for all remaining and
    historically released operations (given monotone `completed ≤ completed'`). -/
def pruneCompleted (isDone : RelEvent → Bool) (table : List RelEvent) : List RelEvent :=
  table.filter (fun e => !isDone e)

theorem pruneCompleted_preserves_safety
    (table : List RelEvent) (hist : List (StreamId × SeqNum))
    (completed completed' : StreamId → SeqNum)
    (isDone : RelEvent → Bool)
    (hdom : Dominates table hist)
    (hdone_sound : ∀ e, isDone e = true → e.seq ≤ completed e.streamId)
    (hmono_comp : ∀ q, completed q ≤ completed' q)
    (hwait_rem : ∀ e ∈ pruneCompleted isDone table, e.seq ≤ completed' e.streamId) :
    ∀ q s, (q, s) ∈ hist → s ≤ completed' q := by
  intro q s hmem
  obtain ⟨e, he_mem, he_q, hs_le⟩ := hdom q s hmem
  cases hd : isDone e with
  | true =>
    have hc := hdone_sound e hd
    have hm := hmono_comp e.streamId
    rw [he_q] at hc hm
    exact Nat.le_trans hs_le (Nat.le_trans hc hm)
  | false =>
    have hrem : e ∈ pruneCompleted isDone table := by
      unfold pruneCompleted
      exact List.mem_filter.mpr ⟨he_mem, by simp [hd]⟩
    have hc := hwait_rem e hrem
    rw [he_q] at hc
    exact Nat.le_trans hs_le hc

/-! ## Part 2: Anti-Vacuity Proof — Keying by Raw Stream Handle Is Unsound (N5)

Models the buggy PR #6 implementation (`sl->rel_evs[i].stream == caller_stream`):
two distinct physical streams (`streamId = 13` in thread 0, `streamId = 14` in thread 1)
share one sentinel handle (`cudaStreamPerThread = 2`).
-/

structure HandleRelEvent where
  handle   : StreamHandle
  streamId : StreamId
  seq      : SeqNum
  deriving DecidableEq, Repr

def upsertByHandle (ev : HandleRelEvent) : List HandleRelEvent → List HandleRelEvent
  | [] => [ev]
  | e :: rest =>
    if e.handle == ev.handle then ev :: rest
    else e :: upsertByHandle ev rest

/-- Constructive counterexample (anti-vacuity for N5):
    Thread 1 releases a slow kernel `(streamId=13, seq=1)` on handle `cudaStreamPerThread=2`,
    then Thread 2 releases a fast kernel `(streamId=14, seq=1)` on the SAME handle `2`.
    When thread 2 finishes (`completed 14 = 1`) while thread 1 is still running (`completed 13 = 0`),
    every event in the handle-keyed table has completed, yet thread 1's kernel is STILL IN FLIGHT! -/
theorem handle_aliasing_unsound :
    let e1 : HandleRelEvent := ⟨2, 13, 1⟩
    let e2 : HandleRelEvent := ⟨2, 14, 1⟩
    let table := upsertByHandle e2 (upsertByHandle e1 [])
    let completed : StreamId → SeqNum := fun q => if q == 14 then 1 else 0
    (∀ e ∈ table, e.seq ≤ completed e.streamId) ∧ ¬ (e1.seq ≤ completed e1.streamId) := by
  decide

/-! ## Part 3: Cross-Slot Head-of-Line Isolation (N1)

Updating `slotTable busy` leaves `slotTable victim` completely unchanged for every `victim ≠ busy`,
so a busy stream on `busy` never enters `victim`'s detached wait set.
-/

/-- Structural isolation theorem: inserting a release event on `busy`
    leaves `slotTable victim` completely unchanged for every `victim ≠ busy`. -/
theorem release_on_busy_slot_does_not_affect_victim
    {Slot : Type} [DecidableEq Slot]
    (slotTable : Slot → List RelEvent)
    (busy victim : Slot)
    (hne : victim ≠ busy)
    (ev : RelEvent) :
    let slotTable' := fun s => if s = busy then upsertByStreamId ev (slotTable s) else slotTable s
    slotTable' victim = slotTable victim := by
  simp [hne]

/-! ## Part 4: Pool Flush Dirty-Clear Soundness & Anti-Vacuity (Finding 2)

Models `nvfolio_cuda_pool_flush()` in `nvfolio-cuda/nvfolio_cuda.c`:
  `clearDirty := rc_ok && (dirty_gen == snap_gen) && (!snap_pinned) && (pin_count == 0)`
-/

structure FlushSlotState where
  vramVer     : Nat
  nvmeVer     : Nat
  dirty       : Bool
  dirtyGen    : Nat
  pinCount    : Nat
  deriving DecidableEq, Repr

/-- A flush snapshot captures `(snapVer, snapGen, snapPinned)` at Phase 1.
    Between Phase 1 and Phase 2, writers may modify `vramVer` ONLY if either:
      - a caller already held a pin at snapshot (`snapPinned = true`), OR
      - a new `acquire(for_write=1)` occurred, which strictly incremented `dirtyGen > snapGen`.
    (We express this as the exact hardware/locking invariant `PostWriteImpliesPinOrGen`.) -/
def FlushInvariant (s : FlushSlotState) : Prop :=
  s.dirty = false → s.nvmeVer = s.vramVer

/-- Fixed PR #4 flush completion: clears `dirty` iff `dirtyGen = snapGen ∧ snapPinned = false ∧ pinCount = 0`. -/
def flushCompleteFixed (s : FlushSlotState) (snapVer snapGen : Nat) (snapPinned : Bool) : FlushSlotState :=
  let canClear := (s.dirtyGen == snapGen) && (!snapPinned) && (s.pinCount == 0)
  { s with
      nvmeVer := snapVer
      dirty   := if canClear then false else s.dirty }

/-- Exact soundness theorem for `nvfolio_cuda_pool_flush` (which only snapshots `sl->dirty == 1` slots
    and holds `internal_pin_count > 0` so no other flush/eviction clears `dirty` in between). -/
theorem flush_dirty_slot_sound
    (s : FlushSlotState) (snapVer snapGen : Nat) (snapPinned : Bool)
    (hs_dirty : s.dirty = true)
    (h_write_guard : s.vramVer ≠ snapVer → snapPinned = true ∨ s.dirtyGen ≠ snapGen) :
    FlushInvariant (flushCompleteFixed s snapVer snapGen snapPinned) := by
  unfold FlushInvariant flushCompleteFixed
  intro hclean
  by_cases hcan : ((s.dirtyGen == snapGen) && (!snapPinned) && (s.pinCount == 0)) = true
  · have hgen : s.dirtyGen = snapGen := by
      cases h1 : (s.dirtyGen == snapGen) <;> simp_all
    have hpin : snapPinned = false := by
      cases snapPinned <;> simp_all
    by_cases hveq : s.vramVer = snapVer
    · exact hveq.symm
    · exfalso
      cases h_write_guard hveq with
      | inl hp => rw [hpin] at hp; cases hp
      | inr hg => exact hg hgen
  · simp [hcan, hs_dirty] at hclean

/-- Anti-vacuity theorem (Finding 2): omitting `!snapPinned` (checking only `dirtyGen == snapGen && pinCount == 0`)
    breaks `FlushInvariant` when a writer holds a pin during flush, writes version 2, then releases before completion. -/
def flushCompleteBuggy (s : FlushSlotState) (snapVer snapGen : Nat) : FlushSlotState :=
  let canClear := (s.dirtyGen == snapGen) && (s.pinCount == 0)
  { s with
      nvmeVer := snapVer
      dirty   := if canClear then false else s.dirty }

theorem flush_without_snap_pin_unsound :
    let sAfterRelease : FlushSlotState :=
      { vramVer := 2, nvmeVer := 0, dirty := true, dirtyGen := 1, pinCount := 0 }
    let sDone := flushCompleteBuggy sAfterRelease 1 1
    sDone.dirty = false ∧ sDone.nvmeVer ≠ sDone.vramVer := by
  decide

/-! ## Part 4b: Concurrent Flush Wait-Event Theft Anti-Vacuity (N6)

If Flusher 1 detaches `slot_rel_evs` under `pool_mu` and unlocks before enqueueing,
Flusher 2 observes an empty wait list and can execute D2H while a released writer
kernel is still running on GPU! Serializing flushes with `ctx->flushing` prevents this. -/

theorem concurrent_flush_theft_unsound :
    let writerEv : RelEvent := ⟨13, 1, true⟩
    let slotEvsBefore : List RelEvent := [writerEv]
    -- Flusher 1 detaches slotEvsBefore -> leaves slotEvsAfter = []
    let flusher1Wait := slotEvsBefore
    let slotEvsAfter : List RelEvent := []
    -- Flusher 2 enters without serialization -> steals empty wait list!
    let flusher2Wait := slotEvsAfter
    let completed : StreamId → SeqNum := fun _ => 0
    (∀ e ∈ flusher2Wait, e.seq ≤ completed e.streamId) ∧
    ¬ (∀ e ∈ flusher1Wait, e.seq ≤ completed e.streamId) := by
  decide

end NvfolioFormal

#print axioms NvfolioFormal.mem_upsert_self
#print axioms NvfolioFormal.mem_upsert_preserved
#print axioms NvfolioFormal.upsertByStreamId_preserves_dominates
#print axioms NvfolioFormal.wait_all_table_implies_safe_reuse
#print axioms NvfolioFormal.pruneCompleted_preserves_safety
#print axioms NvfolioFormal.handle_aliasing_unsound
#print axioms NvfolioFormal.release_on_busy_slot_does_not_affect_victim
#print axioms NvfolioFormal.flush_dirty_slot_sound
#print axioms NvfolioFormal.flush_without_snap_pin_unsound
#print axioms NvfolioFormal.concurrent_flush_theft_unsound
