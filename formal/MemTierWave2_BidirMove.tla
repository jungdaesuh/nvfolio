---- MODULE MemTierWave2_BidirMove ----
EXTENDS Naturals, FiniteSets

\* Wave 2 Formal Protocol Specification for /data/code/infra/memtier:
\* Models ONE disjoint single-threaded shard (preserving Invariant I-17 across K=4 shards)
\* with:
\*  1. Bidirectional UFFDIO_MOVE Physical-Frame Recycling (exact frame conservation:
\*     |L1 resident| + |freeFrames| + |inFlightIoFrames| == TotalFrames; 0 page allocs!)
\*  2. Race-Free Post-Reverse-UFFDIO_MOVE vaes_diff Dirty Tracking:
\*     atomic reverse UFFDIO_MOVE detaches PTE (mapped' = FALSE) BEFORE computing vaes_diff
\*     against SSD-synced baseDigest (eliminating WP_ASYNC TOCTOU!)
\*  3. L1.5 Compressed DRAM Tier (l15_zpool) with:
\*     - Strict combined byte/slot budget: ResidentCount * L1Cost + L15Count * L15Cost <= TotalDramCap
\*     - L15DirtyCarryover invariant: promoting a dirty L1.5 page to L1 preserves dirtyVsSsd=TRUE
\*       (NEVER lets vaes_diff == 0 silently drop a dirty-promoted page!)
\*     - No silent drop on L1.5 eviction: dirty L1.5 entries MUST flush to NVMe before drop!
\*  4. Single-shard I/O error recovery (read CQE error -> on_ssd; write CQE retry on detached iobuf).
\*
\* Explicit scope boundaries (what is modeled elsewhere, NOT in this module):
\*  - Non-atomic demand-fault L1.5 spill re-entrancy (M1), double-fault rb_failed recovery on
\*    reverse eviction (B2) & forward rescue install (B3), and persist_rescued_dirty failure (M6)
\*    are modeled in formal/MemTierWave2_Recovery.tla.
\*  - Dual-NVMe 128 KiB file striping and persistent destroy reopen are verified by C FI/unit gates
\*    (test_memtier_fi.c FI-13/FI-14 and test_wave2_arena.c), not modeled here.

CONSTANTS
    Pages,        \* e.g. {1, 2}
    Apps,         \* e.g. {"a1", "a2"}
    TotalDramCap, \* e.g. 2 (in half-page units: L1 page costs 2, L1.5 compressed page costs 1!)
    L1Cost,       \* e.g. 2 (full 64 KiB uncompressed frame)
    L15Cost,      \* e.g. 1 (compressed ~2x-3x frame in l15_zpool)
    IoPoolSize,   \* e.g. 3 (fixed pre-populated iobuf frames for UFFDIO_MOVE)
    WbReserve,    \* e.g. 1
    MaxVer,       \* e.g. 1
    MaxErrors     \* e.g. 1

ReadSlotCap == IoPoolSize - WbReserve

VARIABLES
    pageState,    \* [Pages -> {"on_ssd","fetching","ready_install","l1_res","l15_comp","evicting_wb"}]
    mapped,       \* [Pages -> BOOLEAN]
    dirtyVsSsd,   \* [Pages -> BOOLEAN] (TRUE if L1 or L1.5 bytes may differ from ssdVal!)
    baseDigest,   \* [Pages -> 0..MaxVer] (digest of SSD bytes at install time; valid iff ~dirtyVsSsd)
    truth,        \* [Pages -> 0..MaxVer]
    ramVal,       \* [Pages -> 0..MaxVer]
    l15Val,       \* [Pages -> 0..MaxVer]
    ssdVal,       \* [Pages -> 0..MaxVer]
    ioBufVal,     \* [Pages -> 0..MaxVer]
    rdInFlight,   \* [Pages -> BOOLEAN]
    wbInFlight,   \* [Pages -> BOOLEAN]
    freeIoFrames, \* 0..IoPoolSize (pre-populated unmapped frames in iobuf pool)
    freeL1Frames, \* 0..(TotalDramCap \div L1Cost) (exact physical L1 frame conservation!)
    appState,     \* [Apps -> {"running", "wait_missing"}]
    appPage,      \* [Apps -> Pages]
    missingEvt,   \* SUBSET (Apps \X Pages)
    errsLeft,     \* 0..MaxErrors
    lastReadOk    \* BOOLEAN

vars == <<pageState, mapped, dirtyVsSsd, baseDigest, truth, ramVal, l15Val, ssdVal,
          ioBufVal, rdInFlight, wbInFlight, freeIoFrames, freeL1Frames,
          appState, appPage, missingEvt, errsLeft, lastReadOk>>

CountWhere(P(_)) == Cardinality({p \in Pages : P(p)})

L1Count       == CountWhere(LAMBDA p : pageState[p] = "l1_res")
L15Count      == CountWhere(LAMBDA p : pageState[p] = "l15_comp")
FetchingCount == CountWhere(LAMBDA p : pageState[p] = "fetching")
ReadyCount    == CountWhere(LAMBDA p : pageState[p] = "ready_install")
WbCount       == CountWhere(LAMBDA p : wbInFlight[p])
ReadSlotsUsed == FetchingCount + ReadyCount

DramUnitsUsed == L1Count * L1Cost + L15Count * L15Cost
MaxL1Frames   == TotalDramCap \div L1Cost

EnforcingBudget ==
    /\ DramUnitsUsed + L1Cost > TotalDramCap
    /\ \E p \in Pages : pageState[p] = "ready_install"

WakeMissing(p) ==
    [a \in Apps |-> IF appState[a] = "wait_missing" /\ appPage[a] = p THEN "running" ELSE appState[a]]

Init ==
    /\ pageState = [p \in Pages |-> "on_ssd"]
    /\ mapped = [p \in Pages |-> FALSE]
    /\ dirtyVsSsd = [p \in Pages |-> FALSE]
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
    /\ appState = [a \in Apps |-> "running"]
    /\ appPage = [a \in Apps |-> CHOOSE p \in Pages : TRUE]
    /\ missingEvt = {}
    /\ errsLeft = MaxErrors
    /\ lastReadOk = TRUE

\* --- Application actions (no WP traps under Mode 1/2 bidirectional UFFDIO_MOVE!) ---

AppReadHit(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = TRUE
    /\ lastReadOk' = (lastReadOk /\ (ramVal[p] = truth[p]))
    /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, baseDigest, truth, ramVal, l15Val, ssdVal,
                   ioBufVal, rdInFlight, wbInFlight, freeIoFrames, freeL1Frames,
                   appState, appPage, missingEvt, errsLeft>>

AppWriteHit(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = TRUE
    /\ truth[p] < MaxVer
    /\ truth' = [truth EXCEPT ![p] = truth[p] + 1]
    /\ ramVal' = [ramVal EXCEPT ![p] = truth[p] + 1]
    /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, baseDigest, l15Val, ssdVal,
                   ioBufVal, rdInFlight, wbInFlight, freeIoFrames, freeL1Frames,
                   appState, appPage, missingEvt, errsLeft, lastReadOk>>

AppMiss(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = FALSE
    /\ appState' = [appState EXCEPT ![a] = "wait_missing"]
    /\ appPage' = [appPage EXCEPT ![a] = p]
    /\ missingEvt' = missingEvt \cup {<<a, p>>}
    /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, baseDigest, truth, ramVal, l15Val, ssdVal,
                   ioBufVal, rdInFlight, wbInFlight, freeIoFrames, freeL1Frames,
                   errsLeft, lastReadOk>>

\* --- Manager actions ---

\* Handle MISSING fault:
\*  - If on_ssd: submit NVMe read into an iobuf frame
\*  - If l15_comp: decompress from L1.5 into L1 frame (STRICTLY preserving dirtyVsSsd & baseDigest!)
\*  - If l1_res: already mapped -> UFFDIO_WAKE
ManagerHandleMissing(a, p) ==
    /\ ~EnforcingBudget
    /\ <<a, p>> \in missingEvt
    /\ \/ /\ pageState[p] = "on_ssd"
          /\ ReadSlotsUsed < ReadSlotCap
          /\ freeIoFrames > 0
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
          /\ rdInFlight' = [rdInFlight EXCEPT ![p] = TRUE]
          /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ssdVal[p]]
          /\ freeIoFrames' = freeIoFrames - 1
          /\ UNCHANGED <<mapped, dirtyVsSsd, baseDigest, ramVal, l15Val, freeL1Frames, appState>>
       \/ /\ pageState[p] = "fetching"
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, baseDigest, ramVal, l15Val, ioBufVal,
                         rdInFlight, freeIoFrames, freeL1Frames, appState>>
       \/ \* Promote from L1.5 zpool -> L1 (decompress into freed L1 frame; costs L1Cost - L15Cost net!)
          /\ pageState[p] = "l15_comp"
          /\ freeL1Frames > 0
          /\ DramUnitsUsed - L15Cost + L1Cost <= TotalDramCap
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
          /\ mapped' = [mapped EXCEPT ![p] = TRUE]
          /\ ramVal' = [ramVal EXCEPT ![p] = l15Val[p]]
          /\ l15Val' = [l15Val EXCEPT ![p] = 0]
          /\ freeL1Frames' = freeL1Frames - 1
          /\ appState' = WakeMissing(p)
          \* CRITICAL: dirtyVsSsd[p] and baseDigest[p] are UNCHANGED (preserves L15DirtyCarryover!)
          /\ UNCHANGED <<dirtyVsSsd, baseDigest, ioBufVal, rdInFlight, freeIoFrames>>
       \/ /\ pageState[p] = "ready_install"
          /\ freeL1Frames > 0
          /\ DramUnitsUsed + L1Cost <= TotalDramCap
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
          /\ mapped' = [mapped EXCEPT ![p] = TRUE]
          /\ ramVal' = [ramVal EXCEPT ![p] = ioBufVal[p]]
          /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
          /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
          /\ freeIoFrames' = freeIoFrames + 1
          /\ freeL1Frames' = freeL1Frames - 1
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<l15Val, ioBufVal, rdInFlight>>
       \/ /\ pageState[p] = "l1_res"
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, baseDigest, ramVal, l15Val, ioBufVal,
                         rdInFlight, freeIoFrames, freeL1Frames>>
    /\ UNCHANGED <<truth, ssdVal, wbInFlight, appPage, errsLeft, lastReadOk>>

IoReadCompleteOk(p) ==
    /\ rdInFlight[p] = TRUE
    /\ pageState[p] = "fetching"
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = FALSE]
    /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
    /\ UNCHANGED <<mapped, dirtyVsSsd, baseDigest, truth, ramVal, l15Val, ssdVal, ioBufVal,
                   wbInFlight, freeIoFrames, freeL1Frames, appState, appPage, missingEvt,
                   errsLeft, lastReadOk>>

IoReadCompleteErr(p) ==
    /\ rdInFlight[p] = TRUE
    /\ pageState[p] = "fetching"
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = FALSE]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ freeIoFrames' = freeIoFrames + 1
    /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<mapped, dirtyVsSsd, baseDigest, truth, ramVal, l15Val, ssdVal, ioBufVal,
                   wbInFlight, freeL1Frames, appPage, missingEvt, lastReadOk>>

\* Forward UFFDIO_MOVE: moves physical frame from iobuf[slot] -> arena[p] (net: freeIoFrames+1, freeL1Frames-1)
\* Computes vaes_diff baseline digest on install (since page came freshly from SSD, dirtyVsSsd=FALSE).
ManagerForwardMoveInstall(p) ==
    /\ pageState[p] = "ready_install"
    /\ freeL1Frames > 0
    /\ DramUnitsUsed + L1Cost <= TotalDramCap
    /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
    /\ mapped' = [mapped EXCEPT ![p] = TRUE]
    /\ ramVal' = [ramVal EXCEPT ![p] = ioBufVal[p]]
    /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
    /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
    /\ freeIoFrames' = freeIoFrames + 1
    /\ freeL1Frames' = freeL1Frames - 1
    /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<truth, l15Val, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   appPage, missingEvt, errsLeft, lastReadOk>>

\* Reverse UFFDIO_MOVE + post-detach vaes_diff eviction from L1:
\* Step 1 (atomic kernel ptep_clear_flush): detaches PTE & moves frame into iobuf (no concurrent stores possible!).
\* Step 2 (post-detach vaes_diff): page is dirty iff dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p]).
\*   - If clean: either compress into L1.5 (if budget permits) or drop straight to on_ssd (0 NVMe writes!).
\*   - If dirty: either compress into L1.5 with dirtyVsSsd'=TRUE (if budget permits) or submit NVMe writeback!
ManagerReverseMoveEvictToSsdOrWb(p) ==
    /\ pageState[p] = "l1_res"
    /\ wbInFlight[p] = FALSE
    /\ LET isDirty == dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p]) IN
       IF ~isDirty
       THEN \* Clean skip: 0 NVMe writes, frame recycled back to freeL1Frames!
            /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ mapped' = [mapped EXCEPT ![p] = FALSE]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
            /\ freeL1Frames' = freeL1Frames + 1
            /\ UNCHANGED <<dirtyVsSsd, ioBufVal, wbInFlight, freeIoFrames>>
       ELSE \* Dirty: needs 1 iobuf frame to flush to NVMe; L1 frame recycled!
            /\ freeIoFrames > 0
            /\ pageState' = [pageState EXCEPT ![p] = "evicting_wb"]
            /\ mapped' = [mapped EXCEPT ![p] = FALSE]
            /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ramVal[p]]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
            /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = TRUE]
            /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
            /\ freeIoFrames' = freeIoFrames - 1
            /\ freeL1Frames' = freeL1Frames + 1
    /\ UNCHANGED <<baseDigest, truth, l15Val, ssdVal, rdInFlight,
                   appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* Reverse UFFDIO_MOVE from L1 -> L1.5 compressed zpool (frees L1Cost - L15Cost DRAM units!)
ManagerReverseMoveToL15(p) ==
    /\ pageState[p] = "l1_res"
    /\ wbInFlight[p] = FALSE
    /\ DramUnitsUsed - L1Cost + L15Cost <= TotalDramCap
    /\ LET isDirty == dirtyVsSsd[p] \/ (ramVal[p] # baseDigest[p]) IN
       /\ pageState' = [pageState EXCEPT ![p] = "l15_comp"]
       /\ mapped' = [mapped EXCEPT ![p] = FALSE]
       /\ l15Val' = [l15Val EXCEPT ![p] = ramVal[p]]
       /\ ramVal' = [ramVal EXCEPT ![p] = 0]
       /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = isDirty]
       /\ freeL1Frames' = freeL1Frames + 1
    /\ UNCHANGED <<baseDigest, truth, ssdVal, ioBufVal, rdInFlight, wbInFlight,
                   freeIoFrames, appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* Evict from L1.5 zpool -> SSD (NEVER silently drops dirty L1.5 entries!)
ManagerEvictL15(p) ==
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
    /\ UNCHANGED <<mapped, dirtyVsSsd, baseDigest, truth, ramVal, ssdVal, rdInFlight,
                   freeL1Frames, appState, appPage, missingEvt, errsLeft, lastReadOk>>

IoWriteCompleteOk(p) ==
    /\ wbInFlight[p] = TRUE
    /\ pageState[p] = "evicting_wb"
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ ssdVal' = [ssdVal EXCEPT ![p] = ioBufVal[p]]
    /\ dirtyVsSsd' = [dirtyVsSsd EXCEPT ![p] = FALSE]
    /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ freeIoFrames' = freeIoFrames + 1
    /\ UNCHANGED <<mapped, truth, ramVal, l15Val, ioBufVal, rdInFlight, freeL1Frames,
                   appState, appPage, missingEvt, errsLeft, lastReadOk>>

\* Writeback I/O error: data is STILL safely inside ioBufVal[p] (already detached from PTE)!
\* Retry writeback (or re-compress into L1.5) — NEVER drop ioBufVal[p] while dirty!
IoWriteRetryOnErr(p) ==
    /\ wbInFlight[p] = TRUE
    /\ pageState[p] = "evicting_wb"
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ UNCHANGED <<pageState, mapped, dirtyVsSsd, baseDigest, truth, ramVal, l15Val, ssdVal,
                   ioBufVal, rdInFlight, wbInFlight, freeIoFrames, freeL1Frames,
                   appState, appPage, missingEvt, lastReadOk>>

Next ==
    \/ \E a \in Apps, p \in Pages : AppReadHit(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteHit(a, p)
    \/ \E a \in Apps, p \in Pages : AppMiss(a, p)
    \/ \E a \in Apps, p \in Pages : ManagerHandleMissing(a, p)
    \/ \E p \in Pages : IoReadCompleteOk(p)
    \/ \E p \in Pages : IoReadCompleteErr(p)
    \/ \E p \in Pages : ManagerForwardMoveInstall(p)
    \/ \E p \in Pages : ManagerReverseMoveEvictToSsdOrWb(p)
    \/ \E p \in Pages : ManagerReverseMoveToL15(p)
    \/ \E p \in Pages : ManagerEvictL15(p)
    \/ \E p \in Pages : IoWriteCompleteOk(p)
    \/ \E p \in Pages : IoWriteRetryOnErr(p)

Fairness ==
    /\ \A a \in Apps, p \in Pages : SF_vars(ManagerHandleMissing(a, p))
    /\ \A p \in Pages : WF_vars(IoReadCompleteOk(p))
    /\ \A p \in Pages : WF_vars(IoWriteCompleteOk(p))
    /\ \A p \in Pages : SF_vars(ManagerForwardMoveInstall(p))
    /\ \A p \in Pages : WF_vars(ManagerReverseMoveEvictToSsdOrWb(p))
    /\ \A p \in Pages : WF_vars(ManagerEvictL15(p))

Spec == Init /\ [][Next]_vars /\ Fairness

\* ================= WAVE 2 INVARIANTS =================

NoLostWrites ==
    \A p \in Pages :
        /\ (pageState[p] = "on_ssd"        => (ssdVal[p] = truth[p] /\ ~mapped[p] /\ ~dirtyVsSsd[p]))
        /\ (pageState[p] = "fetching"      => (ioBufVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ ~mapped[p]))
        /\ (pageState[p] = "ready_install" => (ioBufVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ ~mapped[p]))
        /\ (pageState[p] = "l1_res"        => (ramVal[p] = truth[p] /\ mapped[p] /\ (~dirtyVsSsd[p] => baseDigest[p] = ssdVal[p])))
        /\ (pageState[p] = "l15_comp"      => (l15Val[p] = truth[p] /\ ~mapped[p] /\ (~dirtyVsSsd[p] => ssdVal[p] = truth[p])))
        /\ (pageState[p] = "evicting_wb"   => (ioBufVal[p] = truth[p] /\ ~mapped[p] /\ wbInFlight[p]))

ReadSeesLatest == lastReadOk = TRUE

CombinedDramBudgetHeld == DramUnitsUsed <= TotalDramCap

PhysicalFrameConservation ==
    /\ L1Count + freeL1Frames = MaxL1Frames
    /\ freeIoFrames + FetchingCount + ReadyCount + WbCount = IoPoolSize

ReadCapHeld == ReadSlotsUsed <= ReadSlotCap

NoStarvation == \A a \in Apps : (appState[a] # "running") ~> (appState[a] = "running")
====
