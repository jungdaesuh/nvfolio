---- MODULE MemTierWave2_Recovery ----
EXTENDS Naturals, FiniteSets

\* Wave 2 Non-Atomic Recovery, Re-Entrancy, Hole-Punch, Ghost-Budget & Heap-Rescue Spec
\* for /data/code/infra/memtier. Complements MemTierWave2_BidirMove.tla by modeling seven
\* adversarial cross-harness failure modes and their exact fixes:
\*   1. M1  — Non-atomic demand fault + L1.5 spill re-entrancy (`handle_missing_move()` re-checks
\*            `pageState[p]` after `move_alloc_full_guaranteed()` so nested `l15_spill_cb(p)`
\*            never has `FL_WB_IN_FLIGHT` wiped or raced by a stale SSD read).
\*   2. B2  — Double-fault `rb_failed` on reverse UFFDIO_MOVE eviction (stitch + unmap both sides +
\*            detach L1 + persist/retain dirty bytes).
\*   3. B3  — Double-fault `rb_failed` on forward UFFDIO_MOVE install of `FL_RESCUE_SLOT` dirty
\*            page (stitch BEFORE MADV_DONTNEED + persist/retain).
\*   4. M6  — `persist_rescued_dirty` failure (retain in `Q_RESCUE`, never silently drop to on_ssd).
\*   5. F1  — Hole-punched resident eviction (`-ENOENT` on whole-folio or partial-4K MADV_DONTNEED):
\*            whole-hole detaches cleanly to `on_ssd`; partial-hole moves with ALLOW_SRC_HOLES and
\*            preserves non-punched dirty sibling data (zero eviction livelock!).
\*   6. F5  — Ghost-mapped non-resident accounting (`FL_GHOST_MAPPED`): failed arena unmap counts
\*            against L1 DRAM budget (`L1Count + GhostNonResCount <= MaxL1Frames`), is never
\*            orphaned in `on_ssd`, and is cleared before wake/install.
\*   7. Maj1— Heap rescue retention (`FL_RESCUE_HEAP`): when iobuf slots are exhausted during dirty
\*            retention, out-of-band heap retains the sole dirty copy with 0 iobuf slots held;
\*            unrecoverable OOM sets `stickyLoss = TRUE` so clean flush can NEVER be claimed.
\*
\* Anti-vacuity design:
\*   CONSTANT BugMode \in {"none", "m1_reentrancy", "b2_evict_rb_livelock",
\*                         "b3_rescue_rb_drop", "m6_persist_drop",
\*                         "f1_hole_evict_livelock", "f5_ghost_untracked",
\*                         "major1_heap_oom_silent", "adv4_sticky_loss_clean_exit"}
\*   All 8 negative configs run this EXACT same spec with one fix disabled, proving both
\*   reachability of every recovery path in the positive model and exact invariant/liveness catch!

CONSTANTS
    Pages,        \* e.g. {1, 2}
    Apps,         \* e.g. {"a1"} or {"a1", "a2"}
    TotalDramCap, \* e.g. 3 (L1Cost=2, L15Cost=1 -> 1 L1 + 1 L1.5 coexist!)
    L1Cost,       \* e.g. 2
    L15Cost,      \* e.g. 1
    L15Cap,       \* e.g. 1 (forces genuine L1.5 spills -> M1 reachable!)
    IoPoolSize,   \* e.g. 4
    WbReserve,    \* e.g. 1
    MaxVer,       \* e.g. 1
    MaxErrors,    \* e.g. 2 (allows compound double-faults, holes, ghosts, heap OOM!)
    BugMode

ReadSlotCap == IoPoolSize - WbReserve
MaxL1Frames == TotalDramCap \div L1Cost

VARIABLES
    pageState,    \* [Pages -> {"on_ssd","fetching","ready_install","l1_res","l15_comp",
                  \*            "evicting_wb","retained_dirty","retained_heap"}]
    mapped,       \* [Pages -> {"none","full","partial","hole_whole","hole_partial","ghost"}]
    ghostMapped,  \* [Pages -> BOOLEAN] (FL_GHOST_MAPPED: un-unmapped arena PTEs counted in L1 budget!)
    dirtyVsSsd,   \* [Pages -> BOOLEAN]
    rescueSlot,   \* [Pages -> BOOLEAN] (TRUE when ioBufVal[p] is sole dirty copy in ready_install/retained_*)
    baseDigest,   \* [Pages -> 0..MaxVer]
    truth,        \* [Pages -> 0..MaxVer]
    ramVal,       \* [Pages -> 0..MaxVer]
    l15Val,       \* [Pages -> 0..MaxVer]
    ssdVal,       \* [Pages -> 0..MaxVer]
    ioBufVal,     \* [Pages -> 0..MaxVer] (also models out-of-band heap bytes when pageState="retained_heap")
    rdInFlight,   \* [Pages -> BOOLEAN]
    wbInFlight,   \* [Pages -> BOOLEAN]
    freeIoFrames, \* 0..IoPoolSize
    freeL1Frames, \* 0..MaxL1Frames (accounts for BOTH l1_res AND non-resident FL_GHOST_MAPPED!)
    stickyLoss,   \* BOOLEAN (TRUE iff unrecoverable heap OOM occurred -> clean flush forbidden!)
    mgrPhase,     \* "idle" | "missing_alloc" | "missing_got_slot" | "evict_rb_fail" | "install_rb_fail" | "destroyed_ok"
    mgrPage,      \* Pages
    mgrHeldSlot,  \* BOOLEAN (slot held transiently by in-progress manager op)
    appState,     \* [Apps -> {"running","wait_missing"}]
    appPage,      \* [Apps -> Pages]
    missingEvt,   \* SUBSET (Apps \X Pages)
    errsLeft,     \* 0..MaxErrors
    lastReadOk    \* BOOLEAN

vars == <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
          truth, ramVal, l15Val, ssdVal, ioBufVal,
          rdInFlight, wbInFlight, freeIoFrames, freeL1Frames, stickyLoss,
          mgrPhase, mgrPage, mgrHeldSlot,
          appState, appPage, missingEvt, errsLeft, lastReadOk>>

CountWhere(P(_)) == Cardinality({p \in Pages : P(p)})

L1Count          == CountWhere(LAMBDA p : pageState[p] = "l1_res")
GhostNonResCount == CountWhere(LAMBDA p : ghostMapped[p] /\ pageState[p] # "l1_res")
L15Count         == CountWhere(LAMBDA p : pageState[p] = "l15_comp")
FetchingCount    == CountWhere(LAMBDA p : pageState[p] = "fetching")
ReadyCount       == CountWhere(LAMBDA p : pageState[p] = "ready_install")
WbCount          == CountWhere(LAMBDA p : pageState[p] = "evicting_wb")
RetainedSlotCnt  == CountWhere(LAMBDA p : pageState[p] = "retained_dirty")
RetainedHeapCnt  == CountWhere(LAMBDA p : pageState[p] = "retained_heap")
ReadSlotsUsed    == FetchingCount + ReadyCount
\* retained_heap holds an out-of-band posix_memalign buffer (0 iobuf slots!).
ActiveIoSlots    == FetchingCount + ReadyCount + WbCount + RetainedSlotCnt + (IF mgrHeldSlot THEN 1 ELSE 0)

DramUnitsUsed    == (L1Count + GhostNonResCount) * L1Cost + L15Count * L15Cost

EnforcingBudget ==
    /\ DramUnitsUsed + L1Cost > TotalDramCap
    /\ \E p \in Pages : pageState[p] = "ready_install"

WakeMissing(p) ==
    [a \in Apps |-> IF appState[a] = "wait_missing" /\ appPage[a] = p THEN "running" ELSE appState[a]]

Init ==
    /\ pageState = [p \in Pages |-> "on_ssd"]
    /\ mapped = [p \in Pages |-> "none"]
    /\ ghostMapped = [p \in Pages |-> FALSE]
    /\ dirtyVsSsd = [p \in Pages |-> FALSE]
    /\ rescueSlot = [p \in Pages |-> FALSE]
    /\ baseDigest = [p \in Pages |-> 0]
    /\ truth = [p \in Pages |-> 0]
    /\ ramVal = [p \in Pages |-> 0]
    /\ l15Val = [p \in Pages |-> 0]
    /\ ssdVal = [p \in Pages |-> 0]
    /\ ioBufVal = [p \in Pages |-> 0]
    /\ rdInFlight = [p \in Pages |-> FALSE]
    /\ wbInFlight = [p \in Pages |-> FALSE]
    /\ freeIoFrames = IoPoolSize
    /\ freeL1Frames = MaxL1Frames
    /\ stickyLoss = FALSE
    /\ mgrPhase = "idle"
    /\ mgrPage = CHOOSE p \in Pages : TRUE
    /\ mgrHeldSlot = FALSE
    /\ appState = [a \in Apps |-> "running"]
    /\ appPage = [a \in Apps |-> CHOOSE p \in Pages : TRUE]
    /\ missingEvt = {}
    /\ errsLeft = MaxErrors
    /\ lastReadOk = TRUE

\* ================= APPLICATION ACTIONS (incl. F1 MADV_DONTNEED hole punching) =================

AppReadHit(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = "full"
    /\ lastReadOk' = (lastReadOk /\ (ramVal[p] = truth[p]))
    /\ UNCHANGED <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   truth, ramVal, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft>>

AppWriteHit(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = "full"
    /\ truth[p] < MaxVer
    /\ truth' = [truth EXCEPT ![p] = truth[p] + 1]
    /\ ramVal' = [ramVal EXCEPT ![p] = truth[p] + 1]
    /\ UNCHANGED <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* F1: App punches a WHOLE-folio hole via madvise(MADV_DONTNEED) on a resident page:
\* discards RAM contents (truth reverts to backing ssdVal) while meta[] still says l1_res!
AppPunchWholeHole(a, p) ==
    /\ appState[a] = "running"
    /\ pageState[p] = "l1_res"
    /\ mapped[p] = "full"
    /\ ~ghostMapped[p]
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ mapped' = [mapped EXCEPT ![p] = "hole_whole"]
    /\ truth' = [truth EXCEPT ![p] = ssdVal[p]]
    /\ ramVal' = [ramVal EXCEPT ![p] = 0]
    /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
    /\ baseDigest' = [baseDigest EXCEPT ![p] = ssdVal[p]]
    /\ UNCHANGED <<pageState, ghostMapped, rescueSlot, l15Val, ssdVal, ioBufVal,
                   rdInFlight, wbInFlight, freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, lastReadOk>>

\* F1: App punches a PARTIAL 4 KiB hole inside a resident 64 KiB folio via madvise(MADV_DONTNEED):
\* non-punched dirty sibling 4K subpages (modeled by truth[p]/ramVal[p]) MUST be preserved!
AppPunchPartialHole(a, p) ==
    /\ appState[a] = "running"
    /\ pageState[p] = "l1_res"
    /\ mapped[p] = "full"
    /\ ~ghostMapped[p]
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ mapped' = [mapped EXCEPT ![p] = "hole_partial"]
    /\ UNCHANGED <<pageState, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   truth, ramVal, l15Val, ssdVal, ioBufVal,
                   rdInFlight, wbInFlight, freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, lastReadOk>>

AppMiss(a, p) ==
    /\ mgrPhase # "destroyed_ok"
    /\ appState[a] = "running"
    /\ mapped[p] # "full"
    /\ appState' = [appState EXCEPT ![a] = "wait_missing"]
    /\ appPage' = [appPage EXCEPT ![a] = p]
    /\ missingEvt' = missingEvt \cup {<<a, p>>}
    /\ UNCHANGED <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   truth, ramVal, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, errsLeft, lastReadOk>>

\* ================= MANAGER: NON-ATOMIC DEMAND FAULT (M1 + F1 hole-miss) =================

ManagerBeginMissing(a, p) ==
    /\ mgrPhase = "idle"
    /\ ~EnforcingBudget
    /\ <<a, p>> \in missingEvt
    /\ missingEvt' = missingEvt \ {<<a, p>>}
    /\ \/ /\ pageState[p] \in {"on_ssd", "l15_comp"}
          /\ mgrPhase' = "missing_alloc"
          /\ mgrPage' = p
          /\ UNCHANGED <<pageState, mapped, freeL1Frames, appState>>
       \/ /\ pageState[p] \in {"fetching", "ready_install", "evicting_wb", "retained_dirty", "retained_heap"}
          /\ UNCHANGED <<pageState, mapped, freeL1Frames, mgrPhase, mgrPage, appState>>
       \/ /\ pageState[p] = "l1_res"
          /\ mapped[p] = "full"
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<pageState, mapped, freeL1Frames, mgrPhase, mgrPage>>
       \/ \* F1: Missing fault on a hole-punched resident folio!
          /\ pageState[p] = "l1_res"
          /\ mapped[p] = "hole_whole"
          /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
          /\ mapped' = [mapped EXCEPT ![p] = "none"]
          /\ freeL1Frames' = freeL1Frames + 1
          /\ mgrPhase' = "missing_alloc"
          /\ mgrPage' = p
          /\ UNCHANGED <<appState>>
       \/ \* F1: Missing fault on partial 4K hole -> zero-fill unmapped subpages in place, preserve sibling!
          /\ pageState[p] = "l1_res"
          /\ mapped[p] = "hole_partial"
          /\ mapped' = [mapped EXCEPT ![p] = "full"]
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<pageState, freeL1Frames, mgrPhase, mgrPage>>
       \/ \* F5: Missing/WP fault on ghost-mapped resident folio -> ManagerClearGhost handles unmap
          /\ pageState[p] = "l1_res"
          /\ mapped[p] = "ghost"
          /\ UNCHANGED <<pageState, mapped, freeL1Frames, mgrPhase, mgrPage, appState>>
    /\ UNCHANGED <<ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, truth, ramVal, l15Val,
                   ssdVal, ioBufVal, rdInFlight, wbInFlight, freeIoFrames, stickyLoss,
                   mgrHeldSlot, appPage, errsLeft, lastReadOk>>

ManagerAllocSlotDirect ==
    /\ mgrPhase = "missing_alloc"
    /\ mgrHeldSlot = FALSE
    /\ freeIoFrames > 0
    /\ (pageState[mgrPage] = "on_ssd" => ReadSlotsUsed < ReadSlotCap)
    /\ freeIoFrames' = freeIoFrames - 1
    /\ mgrHeldSlot' = TRUE
    /\ mgrPhase' = "missing_got_slot"
    /\ UNCHANGED <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   truth, ramVal, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeL1Frames, stickyLoss, mgrPage, appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* M1 RE-ENTRANCY TRIGGER: move_alloc_full_guaranteed evicts L1 victim `v` into full L1.5,
\* spilling `spill_p` (which MAY BE `mgrPage`!) into `evicting_wb` mid-demand-fault!
ManagerAllocSlotSpillL15(v, spill_p) ==
    /\ mgrPhase = "missing_alloc"
    /\ mgrHeldSlot = FALSE
    /\ L15Count = L15Cap
    /\ pageState[v] = "l1_res"
    /\ mapped[v] = "full"
    /\ ~ghostMapped[v]
    /\ pageState[spill_p] = "l15_comp"
    /\ wbInFlight[v] = FALSE
    /\ wbInFlight[spill_p] = FALSE
    /\ LET vDirty == dirtyVsSsd[v] \/ (ramVal[v] # baseDigest[v])
           spDirty == dirtyVsSsd[spill_p]
       IN /\ IF spDirty THEN freeIoFrames >= 2 ELSE freeIoFrames >= 1
          /\ pageState' = [pageState EXCEPT
                             ![spill_p] = IF spDirty THEN "evicting_wb" ELSE "on_ssd",
                             ![v]       = "l15_comp"]
          /\ mapped' = [mapped EXCEPT ![v] = "none"]
          /\ l15Val' = [l15Val EXCEPT ![spill_p] = 0, ![v] = ramVal[v]]
          /\ ramVal' = [ramVal EXCEPT ![v] = 0]
          /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![v] = vDirty]
          /\ ioBufVal' = IF spDirty THEN [ioBufVal EXCEPT ![spill_p] = l15Val[spill_p]] ELSE ioBufVal
          /\ wbInFlight' = IF spDirty THEN [wbInFlight EXCEPT ![spill_p] = TRUE] ELSE wbInFlight
          /\ freeIoFrames' = IF spDirty THEN freeIoFrames - 2 ELSE freeIoFrames - 1
          /\ freeL1Frames' = freeL1Frames + 1
          /\ mgrHeldSlot' = TRUE
          /\ mgrPhase' = "missing_got_slot"
    /\ UNCHANGED <<ghostMapped, rescueSlot, baseDigest, truth, ssdVal, rdInFlight, stickyLoss,
                   mgrPage, appState, appPage, missingEvt, errsLeft, lastReadOk>>

ManagerAllocSlotBusyAbort ==
    /\ mgrPhase = "missing_alloc"
    /\ mgrHeldSlot = FALSE
    /\ (freeIoFrames = 0 \/ (pageState[mgrPage] = "on_ssd" /\ ReadSlotsUsed >= ReadSlotCap))
    /\ mgrPhase' = "idle"
    /\ appState' = WakeMissing(mgrPage)
    /\ UNCHANGED <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   truth, ramVal, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, freeL1Frames, stickyLoss, mgrPage, mgrHeldSlot,
                   appPage, missingEvt, errsLeft, lastReadOk>>

ManagerFinishMissing ==
    /\ mgrPhase = "missing_got_slot"
    /\ mgrHeldSlot = TRUE
    /\ LET p == mgrPage IN
       \/ /\ pageState[p] = "l15_comp"
          /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
          /\ ioBufVal' = [ioBufVal EXCEPT ![p] = l15Val[p]]
          /\ l15Val' = [l15Val EXCEPT ![p] = 0]
          /\ rescueSlot' = [rescueSlot EXCEPT ![p] = dirtyVsSsd[p]]
          /\ mgrHeldSlot' = FALSE
          /\ mgrPhase' = "idle"
          /\ UNCHANGED <<rdInFlight, wbInFlight, freeIoFrames, appState>>
       \/ /\ pageState[p] = "on_ssd"
          /\ IF ReadSlotsUsed < ReadSlotCap
             THEN /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
                  /\ rdInFlight' = [rdInFlight EXCEPT ![p] = TRUE]
                  /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ssdVal[p]]
                  /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
                  /\ mgrHeldSlot' = FALSE
                  /\ mgrPhase' = "idle"
                  /\ UNCHANGED <<l15Val, wbInFlight, freeIoFrames, appState>>
             ELSE /\ freeIoFrames' = freeIoFrames + 1
                  /\ mgrHeldSlot' = FALSE
                  /\ mgrPhase' = "idle"
                  /\ appState' = WakeMissing(p)
                  /\ UNCHANGED <<pageState, l15Val, ioBufVal, rescueSlot, rdInFlight, wbInFlight>>
       \/ \* M1 RE-ENTRANCY! Nested l15_spill_cb moved `p` out of on_ssd/l15_comp!
          /\ pageState[p] \notin {"on_ssd", "l15_comp"}
          /\ IF BugMode = "m1_reentrancy" /\ pageState[p] = "evicting_wb"
             THEN /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
                  /\ rdInFlight' = [rdInFlight EXCEPT ![p] = TRUE]
                  /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
                  /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ssdVal[p]]
                  /\ mgrHeldSlot' = FALSE
                  /\ mgrPhase' = "idle"
                  /\ UNCHANGED <<l15Val, rescueSlot, freeIoFrames, appState>>
             ELSE /\ freeIoFrames' = freeIoFrames + 1
                  /\ mgrHeldSlot' = FALSE
                  /\ mgrPhase' = "idle"
                  /\ appState' = IF pageState[p] = "l1_res" /\ mapped[p] = "full"
                                 THEN WakeMissing(p) ELSE appState
                  /\ UNCHANGED <<pageState, l15Val, ioBufVal, rescueSlot, rdInFlight, wbInFlight>>
    /\ UNCHANGED <<mapped, ghostMapped, dirtyVsSsd, baseDigest, truth, ramVal, ssdVal,
                   freeL1Frames, stickyLoss, mgrPage, appPage, missingEvt, errsLeft, lastReadOk>>

\* ================= I/O COMPLETIONS & RESCUE =================

IoReadCompleteOk(p) ==
    /\ rdInFlight[p] = TRUE
    /\ pageState[p] = "fetching"
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = FALSE]
    /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
    /\ UNCHANGED <<mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, truth, ramVal, l15Val,
                   ssdVal, ioBufVal, wbInFlight, freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft, lastReadOk>>

IoReadCompleteErr(p) ==
    /\ rdInFlight[p] = TRUE
    /\ pageState[p] = "fetching"
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = FALSE]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ freeIoFrames' = freeIoFrames + 1
    /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, truth, ramVal, l15Val,
                   ssdVal, ioBufVal, wbInFlight, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appPage, missingEvt, lastReadOk>>

IoWriteCompleteOk(p) ==
    /\ wbInFlight[p] = TRUE
    /\ pageState[p] = "evicting_wb"
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ ssdVal' = [ssdVal EXCEPT ![p] = ioBufVal[p]]
    /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
    /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ freeIoFrames' = freeIoFrames + 1
    /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<mapped, ghostMapped, rescueSlot, truth, ramVal, l15Val, ioBufVal, rdInFlight,
                   freeL1Frames, stickyLoss, mgrPhase, mgrPage, mgrHeldSlot, appPage, missingEvt, errsLeft, lastReadOk>>

IoWriteRescueToReady(p) ==
    /\ mgrPhase = "idle"
    /\ wbInFlight[p] = TRUE
    /\ pageState[p] = "evicting_wb"
    /\ \/ \E a \in Apps : appState[a] = "wait_missing" /\ appPage[a] = p
       \/ errsLeft > 0
    /\ errsLeft' = IF (\E a \in Apps : appState[a] = "wait_missing" /\ appPage[a] = p)
                   THEN errsLeft ELSE errsLeft - 1
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
    /\ rescueSlot' = [rescueSlot EXCEPT ![p] = TRUE]
    /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
    /\ UNCHANGED <<mapped, ghostMapped, baseDigest, truth, ramVal, l15Val, ssdVal, ioBufVal,
                   rdInFlight, freeIoFrames, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, lastReadOk>>

\* ================= FORWARD INSTALL + B3 + F5 (FL_GHOST_MAPPED) + M6 + Maj1 (FL_RESCUE_HEAP) =================

ManagerForwardMoveInstall(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "ready_install"
    /\ ~ghostMapped[p]
    /\ freeL1Frames > 0
    /\ DramUnitsUsed + L1Cost <= TotalDramCap
    /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
    /\ mapped' = [mapped EXCEPT ![p] = "full"]
    /\ ramVal' = [ramVal EXCEPT ![p] = ioBufVal[p]]
    /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = rescueSlot[p]]
    /\ baseDigest' = IF rescueSlot[p] THEN baseDigest ELSE [baseDigest EXCEPT ![p] = ioBufVal[p]]
    /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
    /\ freeIoFrames' = freeIoFrames + 1
    /\ freeL1Frames' = freeL1Frames - 1
    /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<ghostMapped, truth, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   stickyLoss, mgrPhase, mgrPage, mgrHeldSlot, appPage, missingEvt, errsLeft, lastReadOk>>

\* B3 Trigger: budget check passed (freeL1Frames > 0), then forward UFFDIO_MOVE fails mid-way
\* AND rollback ALSO fails (rb_failed = 1)!
ManagerForwardInstallRbFail(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "ready_install"
    /\ ~ghostMapped[p]
    /\ freeL1Frames > 0
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ mapped' = [mapped EXCEPT ![p] = "partial"]
    /\ mgrPhase' = "install_rb_fail"
    /\ mgrPage' = p
    /\ UNCHANGED <<pageState, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, truth, ramVal, l15Val,
                   ssdVal, ioBufVal, rdInFlight, wbInFlight, freeIoFrames, freeL1Frames, stickyLoss,
                   mgrHeldSlot, appState, appPage, missingEvt, lastReadOk>>

\* B3 + F5 + M6 + Maj1 Recovery after forward install rb_failed:
ManagerRecoverInstallRbFail ==
    /\ mgrPhase = "install_rb_fail"
    /\ LET p == mgrPage IN
       /\ mgrPhase' = "idle"
       /\ IF ~rescueSlot[p]
          THEN \* Clean SSD read: unmap both sides; if arena unmap fails -> F5 ghost accounting!
               \/ \* Arena unmap succeeds
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                  /\ freeIoFrames' = freeIoFrames + 1
                  /\ appState' = WakeMissing(p)
                  /\ UNCHANGED <<ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, ramVal, l15Val,
                                 ssdVal, freeL1Frames, stickyLoss, errsLeft>>
               \/ \* F5: Arena unmap fails (FL_GHOST_MAPPED)
                  /\ errsLeft > 0
                  /\ errsLeft' = errsLeft - 1
                  /\ IF BugMode = "f5_ghost_untracked"
                     THEN \* BUG (F5): leaves ghost untracked & orphaned in on_ssd!
                          /\ ghostMapped' = [ghostMapped EXCEPT ![p] = TRUE]
                          /\ mapped' = [mapped EXCEPT ![p] = "none"]
                          /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                          /\ freeIoFrames' = freeIoFrames + 1
                          /\ appState' = WakeMissing(p)
                          /\ UNCHANGED <<dirtyVsSsd, rescueSlot, baseDigest, ramVal, l15Val,
                                         ssdVal, freeL1Frames, stickyLoss>>
                     ELSE \* FIX (F5): mark FL_GHOST_MAPPED & account against L1 budget!
                          /\ freeL1Frames > 0
                          /\ ghostMapped' = [ghostMapped EXCEPT ![p] = TRUE]
                          /\ mapped' = [mapped EXCEPT ![p] = "ghost"]
                          /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
                          /\ ramVal' = [ramVal EXCEPT ![p] = ssdVal[p]]
                          /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
                          /\ baseDigest' = [baseDigest EXCEPT ![p] = ssdVal[p]]
                          /\ freeIoFrames' = freeIoFrames + 1
                          /\ freeL1Frames' = freeL1Frames - 1
                          /\ appState' = WakeMissing(p)
                          /\ UNCHANGED <<rescueSlot, l15Val, ssdVal, stickyLoss>>
          ELSE IF BugMode = "b3_rescue_rb_drop"
          THEN \* BUG (B3): discards sole dirty copy in rescueSlot!
               /\ mapped' = [mapped EXCEPT ![p] = "none"]
               /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
               /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
               /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
               /\ freeIoFrames' = freeIoFrames + 1
               /\ appState' = WakeMissing(p)
               /\ UNCHANGED <<ghostMapped, baseDigest, ramVal, l15Val, ssdVal, freeL1Frames, stickyLoss, errsLeft>>
          ELSE \* FIX (B3): stitched bytes preserved -> persist_dirty_buf / Q_RESCUE (slot or FL_RESCUE_HEAP!)
               \/ \* Subcase 1: synchronous SSD pwrite succeeds & unmap succeeds
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ ssdVal' = [ssdVal EXCEPT ![p] = ioBufVal[p]]
                  /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
                  /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
                  /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
                  /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                  /\ freeIoFrames' = freeIoFrames + 1
                  /\ appState' = WakeMissing(p)
                  /\ UNCHANGED <<ghostMapped, ramVal, l15Val, freeL1Frames, stickyLoss, errsLeft>>
               \/ \* Subcase 2: fallback to L1.5 succeeds & unmap succeeds
                  /\ L15Count < L15Cap
                  /\ DramUnitsUsed + L15Cost <= TotalDramCap
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ l15Val' = [l15Val EXCEPT ![p] = ioBufVal[p]]
                  /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
                  /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
                  /\ pageState' = [pageState EXCEPT ![p] = "l15_comp"]
                  /\ freeIoFrames' = freeIoFrames + 1
                  /\ appState' = WakeMissing(p)
                  /\ UNCHANGED <<ghostMapped, baseDigest, ramVal, ssdVal, freeL1Frames, stickyLoss, errsLeft>>
               \/ \* Subcase 3 (M6): persist fails -> retain dirty copy in Q_RESCUE (slot)!
                  /\ errsLeft > 0
                  /\ errsLeft' = errsLeft - 1
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ pageState' = [pageState EXCEPT ![p] = "retained_dirty"]
                  /\ UNCHANGED <<ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, ramVal, l15Val,
                                 ssdVal, freeIoFrames, freeL1Frames, stickyLoss, appState>>
               \/ \* Subcase 4 (Maj1): persist fails + iobuf slot exhausted/quarantined -> FL_RESCUE_HEAP!
                  /\ errsLeft > 0
                  /\ errsLeft' = errsLeft - 1
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ pageState' = [pageState EXCEPT ![p] = "retained_heap"]
                  /\ freeIoFrames' = freeIoFrames + 1
                  /\ UNCHANGED <<ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, ramVal, l15Val,
                                 ssdVal, freeL1Frames, stickyLoss, appState>>
               \/ \* Subcase 5 (F5 + M6): persist fails AND arena unmap ALSO fails -> retained_dirty + ghost!
                  /\ errsLeft > 0
                  /\ freeL1Frames > 0
                  /\ errsLeft' = errsLeft - 1
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ ghostMapped' = [ghostMapped EXCEPT ![p] = TRUE]
                  /\ freeL1Frames' = freeL1Frames - 1
                  /\ pageState' = [pageState EXCEPT ![p] = "retained_dirty"]
                  /\ UNCHANGED <<dirtyVsSsd, rescueSlot, baseDigest, ramVal, l15Val, ssdVal,
                                 freeIoFrames, stickyLoss, appState>>
               \/ \* Subcase 6 (Maj1 OOM): both persist AND heap posix_memalign fail (true process OOM)!
                  /\ errsLeft > 0
                  /\ errsLeft' = errsLeft - 1
                  /\ mapped' = [mapped EXCEPT ![p] = "none"]
                  /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                  /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
                  /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
                  /\ freeIoFrames' = freeIoFrames + 1
                  /\ appState' = WakeMissing(p)
                  \* FIX sets stickyLoss'=TRUE (clean flush forbidden!); BUG omits stickyLoss!
                  /\ stickyLoss' = IF BugMode = "major1_heap_oom_silent" THEN stickyLoss ELSE TRUE
                  /\ UNCHANGED <<ghostMapped, baseDigest, ramVal, l15Val, ssdVal, freeL1Frames>>
    /\ UNCHANGED <<truth, ioBufVal, rdInFlight, wbInFlight, mgrPage, mgrHeldSlot, appPage, missingEvt, lastReadOk>>

\* M6 Trigger (non-rb_failed rescue install failure + persist_rescued_dirty failure):
ManagerForwardInstallPersistFail(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "ready_install"
    /\ rescueSlot[p] = TRUE
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ IF BugMode = "m6_persist_drop"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
            /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
            /\ freeIoFrames' = freeIoFrames + 1
            /\ appState' = WakeMissing(p)
       ELSE /\ pageState' = [pageState EXCEPT ![p] = "retained_dirty"]
            /\ UNCHANGED <<rescueSlot, dirtyVsSsd, freeIoFrames, appState>>
    /\ UNCHANGED <<mapped, ghostMapped, baseDigest, truth, ramVal, l15Val, ssdVal, ioBufVal,
                   rdInFlight, wbInFlight, freeL1Frames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appPage, missingEvt, lastReadOk>>

\* Retry durable persistence of Q_RESCUE entry (either iobuf slot `retained_dirty` OR `retained_heap`!).
\* If `ghostMapped[p]` is still set, transfers cleanly to ghost `l1_res` (never orphans on_ssd!).
ManagerRetryRetainedDirty(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] \in {"retained_dirty", "retained_heap"}
    /\ LET wasSlot == (pageState[p] = "retained_dirty") IN
       /\ ssdVal' = [ssdVal EXCEPT ![p] = ioBufVal[p]]
       /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
       /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
       /\ rescueSlot' = [rescueSlot EXCEPT ![p] = FALSE]
       /\ freeIoFrames' = IF wasSlot THEN freeIoFrames + 1 ELSE freeIoFrames
       /\ IF ~ghostMapped[p]
          THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
               /\ UNCHANGED <<mapped, ramVal>>
          ELSE \* Transfer non-resident ghost -> resident ghost (keeps L1Count+GhostNonResCount constant!)
               /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
               /\ mapped' = [mapped EXCEPT ![p] = "ghost"]
               /\ ramVal' = [ramVal EXCEPT ![p] = ioBufVal[p]]
       /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<ghostMapped, truth, l15Val, ioBufVal, rdInFlight, wbInFlight,
                   freeL1Frames, stickyLoss, mgrPhase, mgrPage, mgrHeldSlot, appPage, missingEvt, errsLeft, lastReadOk>>

\* F5: Verified unmap clears FL_GHOST_MAPPED (on WP fault, eviction, or pre-install), returning L1 frame!
ManagerClearGhost(p) ==
    /\ mgrPhase = "idle"
    /\ ghostMapped[p] = TRUE
    /\ ghostMapped' = [ghostMapped EXCEPT ![p] = FALSE]
    /\ freeL1Frames' = freeL1Frames + 1
    /\ appState' = WakeMissing(p)
    /\ IF pageState[p] = "l1_res"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ mapped' = [mapped EXCEPT ![p] = "none"]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
       ELSE UNCHANGED <<pageState, mapped, ramVal>>
    /\ UNCHANGED <<dirtyVsSsd, rescueSlot, baseDigest, truth, l15Val, ssdVal, ioBufVal,
                   rdInFlight, wbInFlight, freeIoFrames, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appPage, missingEvt, errsLeft, lastReadOk>>

\* ================= REVERSE EVICTION + F1 (Hole-Punch) + B2 (rb_failed) + L1.5 =================

ManagerReverseMoveEvictToSsdOrWb(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "l1_res"
    /\ mapped[p] = "full"
    /\ ~ghostMapped[p]
    /\ wbInFlight[p] = FALSE
    /\ LET isDirty == dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p]) IN
       IF ~isDirty
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ mapped' = [mapped EXCEPT ![p] = "none"]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
            /\ freeL1Frames' = freeL1Frames + 1
            /\ UNCHANGED <<dirtyVsSsd, ioBufVal, wbInFlight, freeIoFrames>>
       ELSE /\ freeIoFrames > 0
            /\ pageState' = [pageState EXCEPT ![p] = "evicting_wb"]
            /\ mapped' = [mapped EXCEPT ![p] = "none"]
            /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ramVal[p]]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
            /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
            /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
            /\ freeIoFrames' = freeIoFrames - 1
            /\ freeL1Frames' = freeL1Frames + 1
    /\ UNCHANGED <<ghostMapped, rescueSlot, baseDigest, truth, l15Val, ssdVal, rdInFlight, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* F1: Evict a hole-punched resident folio (reverse UFFDIO_MOVE returned -ENOENT)!
\*   - Whole hole: detach cleanly to on_ssd (0 NVMe writes, free L1 frame).
\*   - Partial 4K hole: retry with UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES + zero-fill holes ->
\*     preserve non-punched dirty sibling data (NoLostWrites)!
\*   - BUG ("f1_hole_evict_livelock"): disabled -> hole-punched resident folio can NEVER be evicted!
ManagerEvictHolePunched(p) ==
    /\ BugMode # "f1_hole_evict_livelock"
    /\ mgrPhase = "idle"
    /\ pageState[p] = "l1_res"
    /\ mapped[p] \in {"hole_whole", "hole_partial"}
    /\ wbInFlight[p] = FALSE
    /\ IF mapped[p] = "hole_whole"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ mapped' = [mapped EXCEPT ![p] = "none"]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
            /\ freeL1Frames' = freeL1Frames + 1
            /\ UNCHANGED <<dirtyVsSsd, ioBufVal, wbInFlight, freeIoFrames>>
       ELSE LET isDirty == dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p]) IN
            IF ~isDirty
            THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                 /\ mapped' = [mapped EXCEPT ![p] = "none"]
                 /\ ramVal' = [ramVal EXCEPT ![p] = 0]
                 /\ freeL1Frames' = freeL1Frames + 1
                 /\ UNCHANGED <<dirtyVsSsd, ioBufVal, wbInFlight, freeIoFrames>>
            ELSE /\ freeIoFrames > 0
                 /\ pageState' = [pageState EXCEPT ![p] = "evicting_wb"]
                 /\ mapped' = [mapped EXCEPT ![p] = "none"]
                 /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ramVal[p]]
                 /\ ramVal' = [ramVal EXCEPT ![p] = 0]
                 /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
                 /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
                 /\ freeIoFrames' = freeIoFrames - 1
                 /\ freeL1Frames' = freeL1Frames + 1
    /\ UNCHANGED <<ghostMapped, rescueSlot, baseDigest, truth, l15Val, ssdVal, rdInFlight, stickyLoss,
                   mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* B2 Trigger: reverse UFFDIO_MOVE fails mid-way AND rollback also fails (rb_failed = 1)!
ManagerReverseMoveRbFail(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "l1_res"
    /\ mapped[p] = "full"
    /\ ~ghostMapped[p]
    /\ wbInFlight[p] = FALSE
    /\ freeIoFrames > 0
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ freeIoFrames' = freeIoFrames - 1
    /\ mgrHeldSlot' = TRUE
    /\ mapped' = [mapped EXCEPT ![p] = "partial"]
    /\ mgrPhase' = "evict_rb_fail"
    /\ mgrPage' = p
    /\ UNCHANGED <<pageState, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, truth, ramVal, l15Val,
                   ssdVal, ioBufVal, rdInFlight, wbInFlight, freeL1Frames, stickyLoss,
                   appState, appPage, missingEvt, lastReadOk>>

ManagerRecoverEvictRbFail ==
    /\ mgrPhase = "evict_rb_fail"
    /\ mgrHeldSlot = TRUE
    /\ LET p == mgrPage
           isDirty == dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p])
       IN
       IF BugMode = "b2_evict_rb_livelock"
       THEN /\ freeIoFrames' = freeIoFrames + 1
            /\ mgrHeldSlot' = FALSE
            /\ mgrPhase' = "idle"
            /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, rescueSlot, baseDigest, ramVal, ssdVal, ioBufVal,
                           freeL1Frames, errsLeft>>
       ELSE /\ mapped' = [mapped EXCEPT ![p] = "none"]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
            /\ freeL1Frames' = freeL1Frames + 1
            /\ mgrHeldSlot' = FALSE
            /\ mgrPhase' = "idle"
            /\ IF ~isDirty
               THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                    /\ freeIoFrames' = freeIoFrames + 1
                    /\ UNCHANGED <<dirtyVsSsd, rescueSlot, baseDigest, ssdVal, ioBufVal, errsLeft>>
               ELSE \/ /\ ssdVal' = [ssdVal EXCEPT ![p] = ramVal[p]]
                       /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
                       /\ baseDigest' = [baseDigest EXCEPT ![p] = ramVal[p]]
                       /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
                       /\ freeIoFrames' = freeIoFrames + 1
                       /\ UNCHANGED <<rescueSlot, ioBufVal, errsLeft>>
                    \/ \* M6: persist fails -> retain in Q_RESCUE (iobuf slot)
                       /\ errsLeft > 0
                       /\ errsLeft' = errsLeft - 1
                       /\ pageState' = [pageState EXCEPT ![p] = "retained_dirty"]
                       /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ramVal[p]]
                       /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
                       /\ rescueSlot' = [rescueSlot EXCEPT ![p] = TRUE]
                       /\ UNCHANGED <<baseDigest, ssdVal, freeIoFrames>>
                    \/ \* Maj1: persist fails + slot quarantined -> FL_RESCUE_HEAP (frees iobuf slot!)
                       /\ errsLeft > 0
                       /\ errsLeft' = errsLeft - 1
                       /\ pageState' = [pageState EXCEPT ![p] = "retained_heap"]
                       /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ramVal[p]]
                       /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
                       /\ rescueSlot' = [rescueSlot EXCEPT ![p] = TRUE]
                       /\ freeIoFrames' = freeIoFrames + 1
                       /\ UNCHANGED <<baseDigest, ssdVal>>
    /\ UNCHANGED <<ghostMapped, truth, l15Val, rdInFlight, wbInFlight, stickyLoss,
                   mgrPage, appState, appPage, missingEvt, lastReadOk>>

ManagerReverseMoveToL15(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "l1_res"
    /\ mapped[p] = "full"
    /\ ~ghostMapped[p]
    /\ wbInFlight[p] = FALSE
    /\ L15Count < L15Cap
    /\ DramUnitsUsed - L1Cost + L15Cost <= TotalDramCap
    /\ LET isDirty == dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p]) IN
       /\ pageState' = [pageState EXCEPT ![p] = "l15_comp"]
       /\ mapped' = [mapped EXCEPT ![p] = "none"]
       /\ l15Val' = [l15Val EXCEPT ![p] = ramVal[p]]
       /\ ramVal' = [ramVal EXCEPT ![p] = 0]
       /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = isDirty]
       /\ freeL1Frames' = freeL1Frames + 1
    /\ UNCHANGED <<ghostMapped, rescueSlot, baseDigest, truth, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, stickyLoss, mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft, lastReadOk>>

ManagerEvictL15(p) ==
    /\ mgrPhase = "idle"
    /\ pageState[p] = "l15_comp"
    /\ wbInFlight[p] = FALSE
    /\ IF ~dirtyVsSsd[p]
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ l15Val' = [l15Val EXCEPT ![p] = 0]
            /\ UNCHANGED <<ioBufVal, wbInFlight, freeIoFrames>>
       ELSE /\ freeIoFrames > 0
            /\ pageState' = [pageState EXCEPT ![p] = "evicting_wb"]
            /\ ioBufVal' = [ioBufVal EXCEPT ![p] = l15Val[p]]
            /\ l15Val' = [l15Val EXCEPT ![p] = 0]
            /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
            /\ freeIoFrames' = freeIoFrames - 1
    /\ UNCHANGED <<mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest, truth, ramVal, ssdVal, rdInFlight,
                   freeL1Frames, stickyLoss, mgrPhase, mgrPage, mgrHeldSlot, appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* Fable Advisory #4: evict_all() / tier_arena_destroy_checked() claiming clean exit (rc == 0).
\* FIX refuses clean OK whenever stickyLoss = TRUE, RetainedHeapCnt > 0, or GhostNonResCount > 0!
\* BUG ("adv4_sticky_loss_clean_exit") omits ~stickyLoss guard -> violates CleanFlushSafe!
ManagerDestroyCleanOk ==
    /\ mgrPhase = "idle"
    /\ \A a \in Apps : appState[a] = "running"
    /\ missingEvt = {}
    /\ L1Count = 0 /\ L15Count = 0 /\ FetchingCount = 0 /\ ReadyCount = 0
    /\ WbCount = 0 /\ RetainedSlotCnt = 0
    /\ RetainedHeapCnt = 0
    /\ GhostNonResCount = 0
    /\ (BugMode # "adv4_sticky_loss_clean_exit" => ~stickyLoss)
    /\ mgrPhase' = "destroyed_ok"
    /\ UNCHANGED <<pageState, mapped, ghostMapped, dirtyVsSsd, rescueSlot, baseDigest,
                   truth, ramVal, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, freeL1Frames, stickyLoss, mgrPage, mgrHeldSlot,
                   appState, appPage, missingEvt, errsLeft, lastReadOk>>

DestroyedStutter ==
    /\ mgrPhase = "destroyed_ok"
    /\ UNCHANGED vars

Next ==
    \/ \E a \in Apps, p \in Pages : AppReadHit(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteHit(a, p)
    \/ \E a \in Apps, p \in Pages : AppPunchWholeHole(a, p)
    \/ \E a \in Apps, p \in Pages : AppPunchPartialHole(a, p)
    \/ \E a \in Apps, p \in Pages : AppMiss(a, p)
    \/ \E a \in Apps, p \in Pages : ManagerBeginMissing(a, p)
    \/ ManagerAllocSlotDirect
    \/ \E v \in Pages, sp \in Pages : ManagerAllocSlotSpillL15(v, sp)
    \/ ManagerAllocSlotBusyAbort
    \/ ManagerFinishMissing
    \/ \E p \in Pages : IoReadCompleteOk(p)
    \/ \E p \in Pages : IoReadCompleteErr(p)
    \/ \E p \in Pages : IoWriteCompleteOk(p)
    \/ \E p \in Pages : IoWriteRescueToReady(p)
    \/ \E p \in Pages : ManagerForwardMoveInstall(p)
    \/ \E p \in Pages : ManagerForwardInstallRbFail(p)
    \/ ManagerRecoverInstallRbFail
    \/ \E p \in Pages : ManagerForwardInstallPersistFail(p)
    \/ \E p \in Pages : ManagerRetryRetainedDirty(p)
    \/ \E p \in Pages : ManagerClearGhost(p)
    \/ \E p \in Pages : ManagerReverseMoveEvictToSsdOrWb(p)
    \/ \E p \in Pages : ManagerEvictHolePunched(p)
    \/ \E p \in Pages : ManagerReverseMoveRbFail(p)
    \/ ManagerRecoverEvictRbFail
    \/ \E p \in Pages : ManagerReverseMoveToL15(p)
    \/ \E p \in Pages : ManagerEvictL15(p)
    \/ ManagerDestroyCleanOk
    \/ DestroyedStutter

Fairness ==
    /\ \A a \in Apps, p \in Pages : SF_vars(ManagerBeginMissing(a, p))
    /\ WF_vars(ManagerAllocSlotDirect)
    /\ WF_vars(ManagerAllocSlotBusyAbort)
    /\ WF_vars(ManagerFinishMissing)
    /\ WF_vars(ManagerRecoverInstallRbFail)
    /\ WF_vars(ManagerRecoverEvictRbFail)
    /\ \A p \in Pages : WF_vars(IoReadCompleteOk(p))
    /\ \A p \in Pages : WF_vars(IoWriteCompleteOk(p))
    /\ \A p \in Pages : WF_vars(ManagerRetryRetainedDirty(p))
    /\ \A p \in Pages : WF_vars(ManagerClearGhost(p))
    /\ \A p \in Pages : SF_vars(ManagerForwardMoveInstall(p))
    /\ \A p \in Pages : WF_vars(ManagerReverseMoveEvictToSsdOrWb(p))
    /\ \A p \in Pages : WF_vars(ManagerEvictHolePunched(p))
    /\ \A p \in Pages : WF_vars(ManagerEvictL15(p))

Spec == Init /\ [][Next]_vars /\ Fairness

\* ================= WAVE 2 RECOVERY, HOLE-PUNCH, GHOST & HEAP-RESCUE INVARIANTS =================

NoLostWritesCore ==
    \A p \in Pages :
        /\ (pageState[p] = "on_ssd"         => (ssdVal[p] = truth[p] /\ mapped[p] = "none" /\ ~dirtyVsSsd[p] /\ ~rescueSlot[p]))
        /\ (pageState[p] = "fetching"       => (ioBufVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ mapped[p] = "none" /\ rdInFlight[p]))
        /\ (pageState[p] = "ready_install"  => (ioBufVal[p] = truth[p] /\ (~rescueSlot[p] => ssdVal[p] = truth[p]) /\ ((mgrPhase # "install_rb_fail" \/ mgrPage # p) => mapped[p] = "none")))
        /\ (pageState[p] = "l1_res"         => ((mapped[p] # "hole_whole" => ramVal[p] = truth[p]) /\ ((mgrPhase # "evict_rb_fail" \/ mgrPage # p) => mapped[p] \in {"full", "hole_whole", "hole_partial", "ghost"}) /\ (~dirtyVsSsd[p] => baseDigest[p] = ssdVal[p])))
        /\ (pageState[p] = "l15_comp"       => (l15Val[p] = truth[p] /\ mapped[p] = "none" /\ (~dirtyVsSsd[p] => ssdVal[p] = truth[p])))
        /\ (pageState[p] = "evicting_wb"    => (ioBufVal[p] = truth[p] /\ mapped[p] = "none" /\ wbInFlight[p]))
        /\ (pageState[p] = "retained_dirty" => (ioBufVal[p] = truth[p] /\ mapped[p] = "none" /\ dirtyVsSsd[p] /\ rescueSlot[p]))
        /\ (pageState[p] = "retained_heap"  => (ioBufVal[p] = truth[p] /\ mapped[p] = "none" /\ dirtyVsSsd[p] /\ rescueSlot[p]))

\* Maj1: Unless unrecoverable heap OOM tripped stickyLoss (which permanently blocks clean flush!),
\* NO write is EVER silently lost!
NoLostWrites == (~stickyLoss) => NoLostWritesCore

NoReadWriteRace ==
    \A p \in Pages :
        /\ ~(rdInFlight[p] /\ wbInFlight[p])
        /\ (wbInFlight[p] <=> pageState[p] = "evicting_wb")
        /\ (rdInFlight[p] <=> pageState[p] = "fetching")

NoResidentGhostLivelock ==
    (mgrPhase = "idle") =>
        \A p \in Pages :
            /\ mapped[p] # "partial"
            /\ (mapped[p] \in {"full", "hole_whole", "hole_partial", "ghost"} <=> pageState[p] = "l1_res")
            /\ (mapped[p] = "ghost" <=> (pageState[p] = "l1_res" /\ ghostMapped[p]))

\* F5: A ghost-mapped page is NEVER orphaned in on_ssd / fetching / ready_install / l15 / evicting_wb!
NoOrphanedGhost ==
    \A p \in Pages :
        ghostMapped[p] => pageState[p] \in {"l1_res", "retained_dirty", "retained_heap"}

ReadSeesLatest == (~stickyLoss) => (lastReadOk = TRUE)

CombinedDramBudgetHeld ==
    /\ DramUnitsUsed <= TotalDramCap
    /\ L15Count <= L15Cap

PhysicalFrameConservation ==
    /\ L1Count + GhostNonResCount + freeL1Frames = MaxL1Frames
    /\ freeIoFrames + ActiveIoSlots = IoPoolSize

ReadCapHeld == ReadSlotsUsed <= ReadSlotCap

\* Fable Advisory #4: Clean evict_all / destroy_checked exit (rc == 0) is FORBIDDEN if
\* stickyLoss is set, any FL_RESCUE_HEAP/FL_GHOST_MAPPED entry remains, or any write was lost!
CleanFlushSafe ==
    (mgrPhase = "destroyed_ok") =>
        /\ ~stickyLoss
        /\ RetainedHeapCnt = 0
        /\ GhostNonResCount = 0
        /\ \A p \in Pages :
               pageState[p] = "on_ssd" /\ ~dirtyVsSsd[p] /\ ~ghostMapped[p] /\ ssdVal[p] = truth[p]

NoStarvation == \A a \in Apps : (appState[a] # "running") ~> (appState[a] = "running")
====
