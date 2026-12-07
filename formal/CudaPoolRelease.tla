--------------------------- MODULE CudaPoolRelease ---------------------------
(*
 * True-to-code TLA+ formal model of nvfolio-cuda's VRAM pool release-event
 * fencing, per-slot stream-ID deduplication, concurrent flush serialization,
 * dirty flush pin-snapshot guard, cross-slot head-of-line isolation, and
 * error-path wait-event drainage.
 *
 * Maps directly to nvfolio-cuda/nvfolio_cuda.c:
 *   - nvfolio_cuda_pool_acquire()          (pool miss/hit/evict)
 *   - nvfolio_cuda_pool_release_on_stream()(per-slot stream-ID event table)
 *   - nvfolio_cuda_pool_flush()            (dirty snapshot, wait detach, completion)
 *   - ev_list_detach_slot_locked()         (event ownership transfer)
 *   - process_load_batch_uring() / process_store_batch_uring() / process_batch_cufile()
 *
 * Configuration switches enable 5 anti-vacuity regressions:
 *   KEY_MODE = "stream_id"       -> fixed PR #8 (cudaStreamGetId per physical stream)
 *   KEY_MODE = "handle"          -> buggy PR #6 (cudaStreamPerThread sentinel alias, N5)
 *   KEY_MODE = "shared_fence"    -> buggy PR #4 (shared release_fence_stream HOL stall, N1)
 *   FLUSH_CHECK_PIN = TRUE/FALSE -> guards Finding 2 (post-flush write loss while pinned)
 *   SYNC_WAIT_ON_ERR = TRUE/FALSE-> guards partial wait_events error-path wait drop (C1/C2)
 *   SERIALIZE_FLUSH = TRUE/FALSE -> guards concurrent pool_flush wait-event theft race (N6)
 *
 * Scope note: dirty eviction Stream-0 head-of-line isolation (N7, use_src_stream=0) is
 * verified directly on GPU by Test 18-C in nvfolio-cuda/test_nvfolio_cuda.cu.
 *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    SLOTS,             \* e.g. {1} or {1, 2}
    PAGES,             \* e.g. {1, 2} or {1, 2, 3}
    THREADS,           \* symmetric caller threads, e.g. {1, 2}
    FLUSHERS,          \* symmetric flush callers, e.g. {1} or {1, 2}
    MAX_SEQ,           \* bound on per-thread GPU stream ops
    MAX_VER,           \* bound on page write versions
    KEY_MODE,          \* "stream_id" | "handle" | "shared_fence"
    FLUSH_CHECK_PIN,   \* BOOLEAN
    SYNC_WAIT_ON_ERR,  \* BOOLEAN
    SERIALIZE_FLUSH    \* BOOLEAN

VARIABLES
    slot_state,        \* [SLOTS -> {"FREE", "RESIDENT"}]
    slot_page,         \* [SLOTS -> PAGES \cup {0}]
    slot_ver,          \* [SLOTS -> 0..MAX_VER]
    slot_dirty,        \* [SLOTS -> BOOLEAN]
    slot_dirty_gen,    \* [SLOTS -> 0..MAX_VER]
    slot_pin,          \* [SLOTS -> 0..2]
    slot_int_pin,      \* [SLOTS -> 0..2]
    slot_rel_evs,      \* [SLOTS -> SUBSET [key: 0..2, thr: THREADS, seq: 1..MAX_SEQ]]
    slot_touched_by,   \* [SLOTS -> SUBSET THREADS]: streams that explicitly released slot s since last load
    shared_fence_evs,  \* SUBSET [thr: THREADS, seq: 1..MAX_SEQ]
    flushing_flag,     \* BOOLEAN: ctx->flushing serialization flag under pool_mu

    nvme_ver,          \* [PAGES -> 0..MAX_VER]
    latest_ver,        \* [PAGES -> 0..MAX_VER]

    thr_mode,          \* [THREADS -> {"IDLE", "READ_PIN", "WRITE_PIN"}]
    thr_slot,          \* [THREADS -> SLOTS \cup {0}]
    thr_issued,        \* [THREADS -> 0..MAX_SEQ]
    thr_completed,     \* [THREADS -> 0..MAX_SEQ]

    active_reads,      \* SUBSET [thr: THREADS, seq: 1..MAX_SEQ, slot: SLOTS, page: PAGES]
    active_writes,     \* SUBSET [thr: THREADS, seq: 1..MAX_SEQ, slot: SLOTS, page: PAGES, ver: 1..MAX_VER]

    fl_state,          \* [FLUSHERS -> {"IDLE", "DETACHED"}]
    fl_slot,           \* [FLUSHERS -> SLOTS \cup {0}]
    fl_snap_gen,       \* [FLUSHERS -> 0..MAX_VER]
    fl_snap_pinned,    \* [FLUSHERS -> BOOLEAN]
    fl_snap_ver,       \* [FLUSHERS -> 0..MAX_VER]
    fl_wait_evs,       \* [FLUSHERS -> SUBSET [thr: THREADS, seq: 1..MAX_SEQ]]

    reader_clobbered,
    stale_writeback,
    hol_stall_seen

vars == <<
    slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen,
    slot_pin, slot_int_pin, slot_rel_evs, slot_touched_by, shared_fence_evs, flushing_flag,
    nvme_ver, latest_ver,
    thr_mode, thr_slot, thr_issued, thr_completed,
    active_reads, active_writes,
    fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
    reader_clobbered, stale_writeback, hol_stall_seen
>>

Init ==
    /\ slot_state        = [s \in SLOTS |-> "FREE"]
    /\ slot_page         = [s \in SLOTS |-> 0]
    /\ slot_ver          = [s \in SLOTS |-> 0]
    /\ slot_dirty        = [s \in SLOTS |-> FALSE]
    /\ slot_dirty_gen    = [s \in SLOTS |-> 0]
    /\ slot_pin          = [s \in SLOTS |-> 0]
    /\ slot_int_pin      = [s \in SLOTS |-> 0]
    /\ slot_rel_evs      = [s \in SLOTS |-> {}]
    /\ slot_touched_by   = [s \in SLOTS |-> {}]
    /\ shared_fence_evs  = {}
    /\ flushing_flag     = FALSE
    /\ nvme_ver          = [p \in PAGES |-> 0]
    /\ latest_ver        = [p \in PAGES |-> 0]
    /\ thr_mode          = [t \in THREADS |-> "IDLE"]
    /\ thr_slot          = [t \in THREADS |-> 0]
    /\ thr_issued        = [t \in THREADS |-> 0]
    /\ thr_completed     = [t \in THREADS |-> 0]
    /\ active_reads      = {}
    /\ active_writes     = {}
    /\ fl_state          = [f \in FLUSHERS |-> "IDLE"]
    /\ fl_slot           = [f \in FLUSHERS |-> 0]
    /\ fl_snap_gen       = [f \in FLUSHERS |-> 0]
    /\ fl_snap_pinned    = [f \in FLUSHERS |-> FALSE]
    /\ fl_snap_ver       = [f \in FLUSHERS |-> 0]
    /\ fl_wait_evs       = [f \in FLUSHERS |-> {}]
    /\ reader_clobbered  = FALSE
    /\ stale_writeback   = FALSE
    /\ hol_stall_seen    = FALSE

KeyForThread(t) ==
    IF KEY_MODE = "stream_id" THEN t ELSE 0

WaitEvsForSlot(s) ==
    IF KEY_MODE = "shared_fence"
    THEN shared_fence_evs
    ELSE {[thr |-> e.thr, seq |-> e.seq] : e \in slot_rel_evs[s]}

AllEventsDone(evs) ==
    \A e \in evs : thr_completed[e.thr] >= e.seq

PageResident(p) ==
    \E s \in SLOTS : slot_state[s] = "RESIDENT" /\ slot_page[s] = p

\* True cross-slot head-of-line stall (N1): reusing slot s must wait on an uncompleted
\* stream e.thr that NEVER released slot s since s was loaded, yet is active on s2 /= s.
CausesCrossSlotHolStall(s, evs) ==
    \E e \in evs :
        /\ thr_completed[e.thr] < e.seq
        /\ ~(e.thr \in slot_touched_by[s])
        /\ (\E s2 \in SLOTS : s2 /= s /\
             (\E op \in active_reads : op.slot = s2 /\ op.thr = e.thr))

AcquireHitRead(t, s) ==
    /\ thr_mode[t] = "IDLE"
    /\ slot_state[s] = "RESIDENT"
    /\ slot_pin[s] < 2
    /\ thr_mode' = [thr_mode EXCEPT ![t] = "READ_PIN"]
    /\ thr_slot' = [thr_slot EXCEPT ![t] = s]
    /\ slot_pin' = [slot_pin EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<
        slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen,
        slot_int_pin, slot_rel_evs, slot_touched_by, shared_fence_evs, flushing_flag,
        nvme_ver, latest_ver, thr_issued, thr_completed, active_reads, active_writes,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

AcquireHitWrite(t, s) ==
    /\ thr_mode[t] = "IDLE"
    /\ slot_state[s] = "RESIDENT"
    /\ slot_pin[s] = 0
    /\ slot_dirty_gen[s] < MAX_VER
    /\ thr_mode' = [thr_mode EXCEPT ![t] = "WRITE_PIN"]
    /\ thr_slot' = [thr_slot EXCEPT ![t] = s]
    /\ slot_pin' = [slot_pin EXCEPT ![s] = @ + 1]
    /\ slot_dirty' = [slot_dirty EXCEPT ![s] = TRUE]
    /\ slot_dirty_gen' = [slot_dirty_gen EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<
        slot_state, slot_page, slot_ver, slot_int_pin, slot_rel_evs, slot_touched_by,
        shared_fence_evs, flushing_flag, nvme_ver, latest_ver, thr_issued, thr_completed,
        active_reads, active_writes,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

LaunchReadKernel(t) ==
    /\ thr_mode[t] = "READ_PIN"
    /\ thr_issued[t] < MAX_SEQ
    /\ LET s == thr_slot[t]
           seq == thr_issued[t] + 1
       IN
        /\ thr_issued' = [thr_issued EXCEPT ![t] = seq]
        /\ active_reads' = active_reads \cup {[thr |-> t, seq |-> seq, slot |-> s, page |-> slot_page[s]]}
    /\ UNCHANGED <<
        slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen,
        slot_pin, slot_int_pin, slot_rel_evs, slot_touched_by, shared_fence_evs, flushing_flag,
        nvme_ver, latest_ver, thr_mode, thr_slot, thr_completed, active_writes,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

LaunchWriteKernel(t) ==
    /\ thr_mode[t] = "WRITE_PIN"
    /\ thr_issued[t] < MAX_SEQ
    /\ LET s == thr_slot[t]
           p == slot_page[s]
           seq == thr_issued[t] + 1
       IN
        /\ latest_ver[p] < MAX_VER
        /\ LET v == latest_ver[p] + 1
           IN
            /\ thr_issued' = [thr_issued EXCEPT ![t] = seq]
            /\ latest_ver' = [latest_ver EXCEPT ![p] = v]
            /\ slot_ver'   = [slot_ver EXCEPT ![s] = v]
            /\ active_writes' = active_writes \cup {[thr |-> t, seq |-> seq, slot |-> s, page |-> p, ver |-> v]}
    /\ UNCHANGED <<
        slot_state, slot_page, slot_dirty, slot_dirty_gen,
        slot_pin, slot_int_pin, slot_rel_evs, slot_touched_by, shared_fence_evs, flushing_flag,
        nvme_ver, thr_mode, thr_slot, thr_completed, active_reads,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

ReleaseOnStream(t) ==
    /\ thr_mode[t] \in {"READ_PIN", "WRITE_PIN"}
    /\ LET s == thr_slot[t]
           k == KeyForThread(t)
           seq == thr_issued[t]
       IN
        /\ slot_pin[s] > 0
        /\ slot_pin' = [slot_pin EXCEPT ![s] = @ - 1]
        /\ thr_mode' = [thr_mode EXCEPT ![t] = "IDLE"]
        /\ thr_slot' = [thr_slot EXCEPT ![t] = 0]
        /\ slot_touched_by' = [slot_touched_by EXCEPT ![s] = @ \cup {t}]
        /\ IF seq > 0 THEN
             IF KEY_MODE = "shared_fence" THEN
               /\ shared_fence_evs' = {e \in shared_fence_evs : e.thr /= t} \cup {[thr |-> t, seq |-> seq]}
               /\ UNCHANGED slot_rel_evs
             ELSE
               /\ slot_rel_evs' = [slot_rel_evs EXCEPT ![s] =
                     {e \in @ : e.key /= k} \cup {[key |-> k, thr |-> t, seq |-> seq]}]
               /\ UNCHANGED shared_fence_evs
           ELSE
             UNCHANGED <<slot_rel_evs, shared_fence_evs>>
    /\ UNCHANGED <<
        slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen,
        slot_int_pin, flushing_flag, nvme_ver, latest_ver, thr_issued, thr_completed,
        active_reads, active_writes,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

GpuCompleteStep(t) ==
    /\ thr_completed[t] < thr_issued[t]
    /\ LET next_c == thr_completed[t] + 1
       IN
        /\ thr_completed' = [thr_completed EXCEPT ![t] = next_c]
        /\ active_reads'  = {op \in active_reads  : ~(op.thr = t /\ op.seq <= next_c)}
        /\ active_writes' = {op \in active_writes : ~(op.thr = t /\ op.seq <= next_c)}
    /\ UNCHANGED <<
        slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen,
        slot_pin, slot_int_pin, slot_rel_evs, slot_touched_by, shared_fence_evs, flushing_flag,
        nvme_ver, latest_ver, thr_mode, thr_slot, thr_issued,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

CheckHolAndLoadClean(s, p_new) ==
    /\ ~PageResident(p_new)
    /\ (slot_state[s] = "FREE" \/ (slot_state[s] = "RESIDENT" /\ ~slot_dirty[s] /\ slot_pin[s] = 0 /\ slot_int_pin[s] = 0))
    /\ LET wevs == WaitEvsForSlot(s)
       IN
        IF CausesCrossSlotHolStall(s, wevs) THEN
          /\ hol_stall_seen' = TRUE
          /\ UNCHANGED <<
                slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen,
                slot_pin, slot_int_pin, slot_rel_evs, slot_touched_by, shared_fence_evs, flushing_flag,
                nvme_ver, latest_ver, thr_mode, thr_slot, thr_issued, thr_completed,
                active_reads, active_writes,
                fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
                reader_clobbered, stale_writeback
             >>
        ELSE
          /\ AllEventsDone(wevs)
          /\ reader_clobbered' = (reader_clobbered \/ (\E op \in active_reads : op.slot = s))
          /\ slot_state'       = [slot_state EXCEPT ![s] = "RESIDENT"]
          /\ slot_page'        = [slot_page EXCEPT ![s] = p_new]
          /\ slot_ver'         = [slot_ver EXCEPT ![s] = nvme_ver[p_new]]
          /\ slot_dirty'       = [slot_dirty EXCEPT ![s] = FALSE]
          /\ slot_dirty_gen'   = [slot_dirty_gen EXCEPT ![s] = 0]
          /\ slot_rel_evs'     = [slot_rel_evs EXCEPT ![s] = {}]
          /\ slot_touched_by'  = [slot_touched_by EXCEPT ![s] = {}]
          /\ shared_fence_evs' = IF KEY_MODE = "shared_fence" THEN {} ELSE shared_fence_evs
          /\ UNCHANGED <<
                slot_pin, slot_int_pin, flushing_flag, nvme_ver, latest_ver,
                thr_mode, thr_slot, thr_issued, thr_completed, active_reads, active_writes,
                fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
                stale_writeback, hol_stall_seen
             >>

EvictLoadErrorMidWait(s) ==
    /\ slot_state[s] = "RESIDENT"
    /\ ~slot_dirty[s]
    /\ slot_pin[s] = 0
    /\ slot_int_pin[s] = 0
    /\ slot_rel_evs[s] /= {}
    /\ LET wevs == WaitEvsForSlot(s)
       IN
        /\ (SYNC_WAIT_ON_ERR => AllEventsDone(wevs))
        /\ slot_state'      = [slot_state EXCEPT ![s] = "FREE"]
        /\ slot_page'       = [slot_page EXCEPT ![s] = 0]
        /\ slot_rel_evs'    = [slot_rel_evs EXCEPT ![s] = {}]
        /\ slot_touched_by' = [slot_touched_by EXCEPT ![s] = {}]
        /\ UNCHANGED <<
            slot_ver, slot_dirty, slot_dirty_gen, slot_pin, slot_int_pin, shared_fence_evs, flushing_flag,
            nvme_ver, latest_ver, thr_mode, thr_slot, thr_issued, thr_completed,
            active_reads, active_writes,
            fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
            reader_clobbered, stale_writeback, hol_stall_seen
           >>

EvictDirtySlot(s) ==
    /\ slot_state[s] = "RESIDENT"
    /\ slot_dirty[s]
    /\ slot_pin[s] = 0
    /\ slot_int_pin[s] = 0
    /\ LET wevs == WaitEvsForSlot(s)
           p == slot_page[s]
       IN
        /\ AllEventsDone(wevs)
        /\ stale_writeback' = (stale_writeback \/ (\E op \in active_writes : op.slot = s))
        /\ nvme_ver'        = [nvme_ver EXCEPT ![p] = slot_ver[s]]
        /\ slot_state'      = [slot_state EXCEPT ![s] = "FREE"]
        /\ slot_page'       = [slot_page EXCEPT ![s] = 0]
        /\ slot_dirty'      = [slot_dirty EXCEPT ![s] = FALSE]
        /\ slot_dirty_gen'  = [slot_dirty_gen EXCEPT ![s] = 0]
        /\ slot_rel_evs'    = [slot_rel_evs EXCEPT ![s] = {}]
        /\ slot_touched_by' = [slot_touched_by EXCEPT ![s] = {}]
        /\ shared_fence_evs' = IF KEY_MODE = "shared_fence" THEN {} ELSE shared_fence_evs
    /\ UNCHANGED <<
        slot_ver, slot_pin, slot_int_pin, flushing_flag, latest_ver,
        thr_mode, thr_slot, thr_issued, thr_completed, active_reads, active_writes,
        fl_state, fl_slot, fl_snap_gen, fl_snap_pinned, fl_snap_ver, fl_wait_evs,
        reader_clobbered, hol_stall_seen
       >>

FlushStart(f, s) ==
    /\ fl_state[f] = "IDLE"
    /\ (SERIALIZE_FLUSH => ~flushing_flag)
    /\ slot_state[s] = "RESIDENT"
    /\ slot_dirty[s]
    /\ slot_int_pin[s] < 2
    /\ fl_state'       = [fl_state EXCEPT ![f] = "DETACHED"]
    /\ fl_slot'        = [fl_slot EXCEPT ![f] = s]
    /\ fl_snap_gen'    = [fl_snap_gen EXCEPT ![f] = slot_dirty_gen[s]]
    /\ fl_snap_pinned' = [fl_snap_pinned EXCEPT ![f] = (slot_pin[s] > 0)]
    /\ fl_snap_ver'    = [fl_snap_ver EXCEPT ![f] = slot_ver[s]]
    /\ fl_wait_evs'    = [fl_wait_evs EXCEPT ![f] = WaitEvsForSlot(s)]
    /\ slot_int_pin'   = [slot_int_pin EXCEPT ![s] = @ + 1]
    /\ slot_rel_evs'   = [slot_rel_evs EXCEPT ![s] = {}]
    /\ flushing_flag'  = IF SERIALIZE_FLUSH THEN TRUE ELSE flushing_flag
    /\ UNCHANGED <<
        slot_state, slot_page, slot_ver, slot_dirty, slot_dirty_gen, slot_pin,
        slot_touched_by, shared_fence_evs, nvme_ver, latest_ver, thr_mode, thr_slot,
        thr_issued, thr_completed, active_reads, active_writes,
        reader_clobbered, stale_writeback, hol_stall_seen
       >>

FlushFinish(f) ==
    /\ fl_state[f] = "DETACHED"
    /\ AllEventsDone(fl_wait_evs[f])
    /\ LET s == fl_slot[f]
           p == slot_page[s]
           can_clear ==
               /\ slot_dirty_gen[s] = fl_snap_gen[f]
               /\ (FLUSH_CHECK_PIN => (~fl_snap_pinned[f] /\ slot_pin[s] = 0))
           torn_d2h == (~fl_snap_pinned[f] /\ (\E op \in active_writes : op.slot = s /\ op.ver <= fl_snap_ver[f]))
       IN
        /\ stale_writeback' = (stale_writeback \/ torn_d2h)
        /\ nvme_ver'        = [nvme_ver EXCEPT ![p] = fl_snap_ver[f]]
        /\ slot_dirty'      = [slot_dirty EXCEPT ![s] = IF can_clear THEN FALSE ELSE @]
        /\ slot_int_pin'    = [slot_int_pin EXCEPT ![s] = @ - 1]
        /\ fl_state'        = [fl_state EXCEPT ![f] = "IDLE"]
        /\ fl_slot'         = [fl_slot EXCEPT ![f] = 0]
        /\ fl_wait_evs'     = [fl_wait_evs EXCEPT ![f] = {}]
        /\ flushing_flag'   = IF SERIALIZE_FLUSH THEN FALSE ELSE flushing_flag
        /\ UNCHANGED <<
            slot_state, slot_page, slot_ver, slot_dirty_gen, slot_pin, slot_rel_evs,
            slot_touched_by, shared_fence_evs, latest_ver, thr_mode, thr_slot,
            thr_issued, thr_completed, active_reads, active_writes,
            fl_snap_gen, fl_snap_pinned, fl_snap_ver,
            reader_clobbered, hol_stall_seen
           >>

Next ==
    \/ \E t \in THREADS, s \in SLOTS : AcquireHitRead(t, s)
    \/ \E t \in THREADS, s \in SLOTS : AcquireHitWrite(t, s)
    \/ \E t \in THREADS : LaunchReadKernel(t)
    \/ \E t \in THREADS : LaunchWriteKernel(t)
    \/ \E t \in THREADS : ReleaseOnStream(t)
    \/ \E t \in THREADS : GpuCompleteStep(t)
    \/ \E s \in SLOTS, p \in PAGES : CheckHolAndLoadClean(s, p)
    \/ \E s \in SLOTS : EvictLoadErrorMidWait(s)
    \/ \E s \in SLOTS : EvictDirtySlot(s)
    \/ \E f \in FLUSHERS, s \in SLOTS : FlushStart(f, s)
    \/ \E f \in FLUSHERS : FlushFinish(f)

Spec == Init /\ [][Next]_vars

NoInFlightReaderClobbered == ~reader_clobbered
NoStaleWriteback == ~stale_writeback
NoCrossSlotHolStall == ~hol_stall_seen

NoLostDirtyWrite ==
    \A p \in PAGES :
        IF PageResident(p) THEN
          \A s \in SLOTS : (slot_state[s] = "RESIDENT" /\ slot_page[s] = p) => (slot_ver[s] = latest_ver[p])
        ELSE
          nvme_ver[p] = latest_ver[p]

PinBoundsHeld ==
    \A s \in SLOTS :
        /\ slot_pin[s] \in 0..2
        /\ slot_int_pin[s] \in 0..2
        /\ (slot_state[s] = "FREE" => (slot_pin[s] = 0 /\ slot_int_pin[s] = 0))

=============================================================================
