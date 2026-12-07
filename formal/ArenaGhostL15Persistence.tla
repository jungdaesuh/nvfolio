---- MODULE ArenaGhostL15Persistence ----
EXTENDS Naturals, FiniteSets

\* Faithful Round-6 Adversarial TLA+ Model of nvfolio Wave-2 Arena (tier_arena.c):
\*   - 2 symmetric app threads (Apps = {"a1", "a2"}) doing concurrent reads & writes
\*   - Hostile kernel environment: partial_unmap (madvise ENOMEM after unmapping sp0),
\*     move_ebusy (pinned PTEs), pwrite_eio (NVMe sync/async write failure),
\*     swap_pageout (MADV_PAGEOUT bit 62=1), and uffd_wp_enomem (UFFDIO_WRITEPROTECT failure)
\*   - Independent L1.5 zpool dictionary (l15Present/l15Dirty/l15Val CAN coexist with
\*     PG_RESIDENT_CLEAN | FL_GHOST_MAPPED | FL_KNOWN_DIRTY, matching real C memory!)
\*   - Subpage-accurate PTE states ("none", "full_rw", "full_wp", "swapped_rw", "ghost_wp", "ghost_rw")
\*   - evict_victim_wp_copy_fallback (copy-slot & no-slot), evict_move_batch double-fault
\*     (recover_reverse_move_rb_failed), install_single_move / install_rescue_heap_move
\*     rb_failed, evict_all, and tier_arena_destroy_checked(unlink_on_close=0).
\*
\* CodeMode:
\*   "current" — exact 9967bdd tier_arena.c transitions (exposes BUG-arena-1 & BUG-arena-2!)
\*   "fixed"   — root-cause fixes applied (all invariants & NoDeadlock PASS!)
\*   "mutated" — anti-vacuity mutation gate: drops FL_KNOWN_DIRTY on L1.5 dirty promote (MUST FAIL!)

CONSTANTS
    Pages,        \* {1, 2}
    Apps,         \* {"a1", "a2"}
    L1Budget,     \* 1
    L15Cap,       \* 1
    MaxVer,       \* 2
    MaxFaults,    \* 2
    CodeMode      \* "current" | "fixed" | "mutated"

VARIABLES
    metaState,    \* [Pages -> {"on_ssd", "staged_ready", "res_clean", "rescue"}]
    pteState,     \* [Pages -> {"none", "full_rw", "full_wp", "swapped_rw", "ghost_wp", "ghost_rw"}]
    ghostFlag,    \* [Pages -> BOOLEAN] (FL_GHOST_MAPPED)
    knownDirty,   \* [Pages -> BOOLEAN] (FL_KNOWN_DIRTY)
    rescueFlag,   \* [Pages -> BOOLEAN] (FL_RESCUE_SLOT / FL_RESCUE_HEAP)
    baseDigest,   \* [Pages -> 0..MaxVer]
    truth,        \* [Pages -> 0..MaxVer]
    ramVal,       \* [Pages -> 0..MaxVer]
    ioBufVal,     \* [Pages -> 0..MaxVer]
    ssdVal,       \* [Pages -> 0..MaxVer]
    l15Present,   \* [Pages -> BOOLEAN]
    l15Dirty,     \* [Pages -> BOOLEAN]
    l15Val,       \* [Pages -> 0..MaxVer]
    appState,     \* [Apps -> {"running", "wait_missing", "wait_wp"}]
    appPage,      \* [Apps -> Pages]
    missingQ,     \* SUBSET (Apps \X Pages)
    wpQ,          \* SUBSET (Apps \X Pages)
    faultsLeft,   \* 0..MaxFaults
    readOk,       \* BOOLEAN
    phase         \* "open" | "closed"

vars == <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
          truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
          appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

CountP(P(_)) == Cardinality({p \in Pages : P(p)})

ResCount         == CountP(LAMBDA p : metaState[p] = "res_clean")
GhostNonResCount == CountP(LAMBDA p : ghostFlag[p] /\ metaState[p] # "res_clean")
L15Count         == CountP(LAMBDA p : l15Present[p])

WakeMissing(p) ==
    [a \in Apps |-> IF appState[a] = "wait_missing" /\ appPage[a] = p THEN "running" ELSE appState[a]]

ResetPageOnWake(newAppState) ==
    [a \in Apps |-> IF newAppState[a] = "running" THEN (CHOOSE q \in Pages : TRUE) ELSE appPage[a]]

WakeWP(p) ==
    [a \in Apps |-> IF appState[a] = "wait_wp" /\ appPage[a] = p THEN "running" ELSE appState[a]]

WakeAll(p) ==
    [a \in Apps |-> IF appState[a] # "running" /\ appPage[a] = p THEN "running" ELSE appState[a]]

Init ==
    /\ metaState  = [p \in Pages |-> "on_ssd"]
    /\ pteState   = [p \in Pages |-> "none"]
    /\ ghostFlag  = [p \in Pages |-> FALSE]
    /\ knownDirty = [p \in Pages |-> FALSE]
    /\ rescueFlag = [p \in Pages |-> FALSE]
    /\ baseDigest = [p \in Pages |-> 0]
    /\ truth      = [p \in Pages |-> 0]
    /\ ramVal     = [p \in Pages |-> 0]
    /\ ioBufVal   = [p \in Pages |-> 0]
    /\ ssdVal     = [p \in Pages |-> 0]
    /\ l15Present = [p \in Pages |-> FALSE]
    /\ l15Dirty   = [p \in Pages |-> FALSE]
    /\ l15Val     = [p \in Pages |-> 0]
    /\ appState   = [a \in Apps |-> "running"]
    /\ appPage    = [a \in Apps |-> CHOOSE p \in Pages : TRUE]
    /\ missingQ   = {}
    /\ wpQ        = {}
    /\ faultsLeft = MaxFaults
    /\ readOk     = TRUE
    /\ phase      = "open"

\* ---------------- APP THREAD ACTIONS ----------------

AppReadMapped(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"full_rw", "full_wp", "swapped_rw"}
    /\ readOk' = (readOk /\ (ramVal[p] = truth[p]))
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, missingQ, wpQ, faultsLeft, phase>>

\* Hardware write hit on ANY writable mapped subpage (including "ghost_rw" sp0 when WP was omitted!)
AppWriteMappedRW(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"full_rw", "swapped_rw", "ghost_rw"}
    /\ truth[p] < MaxVer
    /\ truth'  = [truth  EXCEPT ![p] = truth[p] + 1]
    /\ ramVal' = [ramVal EXCEPT ![p] = truth[p] + 1]
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

AppFaultMissing(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"none", "ghost_wp", "ghost_rw"}
    /\ appState' = [appState EXCEPT ![a] = "wait_missing"]
    /\ appPage'  = [appPage  EXCEPT ![a] = p]
    /\ missingQ' = missingQ \cup {<<a, p>>}
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   wpQ, faultsLeft, readOk, phase>>

AppFaultWP(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"full_wp", "ghost_wp"}
    /\ appState' = [appState EXCEPT ![a] = "wait_wp"]
    /\ appPage'  = [appPage  EXCEPT ![a] = p]
    /\ wpQ'      = wpQ \cup {<<a, p>>}
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   missingQ, faultsLeft, readOk, phase>>

\* ---------------- HOSTILE KERNEL ENVIRONMENT ----------------

KernelSwapPageout(p) ==
    /\ phase = "open"
    /\ metaState[p] = "res_clean"
    /\ pteState[p] = "full_rw"
    /\ faultsLeft > 0
    /\ faultsLeft' = faultsLeft - 1
    /\ pteState' = [pteState EXCEPT ![p] = "swapped_rw"]
    /\ UNCHANGED <<metaState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, missingQ, wpQ, readOk, phase>>

\* ---------------- MANAGER: DEMAND MISSING & WP HANDLERS ----------------

MgrHandleMissingOnSsd(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in missingQ
    /\ metaState[p] = "on_ssd"
    /\ missingQ' = missingQ \ {<<a, p>>}
    /\ metaState' = [metaState EXCEPT ![p] = "staged_ready"]
    /\ rescueFlag' = [rescueFlag EXCEPT ![p] = FALSE]
    /\ IF l15Present[p]
       THEN \* try_load_from_l15(..., remove_on_hit=0): keeps entry in L1.5 until install!
            /\ ioBufVal' = [ioBufVal EXCEPT ![p] = l15Val[p]]
            /\ IF l15Dirty[p] /\ CodeMode # "mutated"
               THEN /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
                    /\ UNCHANGED baseDigest
               ELSE /\ knownDirty' = [knownDirty EXCEPT ![p] = FALSE]
                    /\ baseDigest' = [baseDigest EXCEPT ![p] = l15Val[p]]
       ELSE /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ssdVal[p]]
            /\ knownDirty' = [knownDirty EXCEPT ![p] = FALSE]
            /\ baseDigest' = [baseDigest EXCEPT ![p] = ssdVal[p]]
    /\ UNCHANGED <<pteState, ghostFlag, truth, ramVal, ssdVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, wpQ, faultsLeft, readOk, phase>>

MgrHandleMissingCoalesce(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in missingQ
    /\ metaState[p] = "staged_ready"
    /\ missingQ' = missingQ \ {<<a, p>>}
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, wpQ, faultsLeft, readOk, phase>>

\* handle_missing_move on resident FL_GHOST_MAPPED folio (tier_arena.c:2740-2750)
MgrHandleMissingResGhost(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in missingQ
    /\ metaState[p] = "res_clean"
    /\ ghostFlag[p] = TRUE
    /\ \/ \* unmap_range_verified succeeds -> detaches to PG_ON_SSD without writeback!
          /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
          /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
          /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
          /\ ramVal'    = [ramVal    EXCEPT ![p] = 0]
          /\ UNCHANGED <<missingQ, appState, appPage, faultsLeft>>
       \/ \* unmap_range_verified fails -> wakes waiter
          /\ faultsLeft > 0
          /\ faultsLeft' = faultsLeft - 1
          /\ missingQ'   = missingQ \ {<<a, p>>}
          /\ appState'   = WakeMissing(p)
          /\ appPage'    = ResetPageOnWake(WakeMissing(p))
          /\ UNCHANGED <<metaState, pteState, ghostFlag, ramVal>>
    /\ UNCHANGED <<knownDirty, rescueFlag, baseDigest, truth, ioBufVal, ssdVal,
                   l15Present, l15Dirty, l15Val, wpQ, readOk, phase>>

MgrHandleMissingAlreadyMapped(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in missingQ
    /\ metaState[p] = "res_clean"
    /\ ghostFlag[p] = FALSE
    /\ pteState[p] \in {"full_rw", "full_wp", "swapped_rw"}
    /\ missingQ' = missingQ \ {<<a, p>>}
    /\ appState' = WakeMissing(p)
    /\ appPage'  = ResetPageOnWake(WakeMissing(p))
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   wpQ, faultsLeft, readOk, phase>>

\* handle_wp_move (tier_arena.c:3107-3133)
MgrHandleWPMove(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in wpQ
    /\ wpQ' = wpQ \ {<<a, p>>}
    /\ IF ghostFlag[p]
       THEN \/ /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
               /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
               /\ metaState' = IF metaState[p] = "res_clean"
                               THEN [metaState EXCEPT ![p] = "on_ssd"] ELSE metaState
               /\ ramVal'    = IF metaState[p] = "res_clean"
                               THEN [ramVal EXCEPT ![p] = 0] ELSE ramVal
               /\ appState'  = WakeWP(p)
               /\ appPage'   = ResetPageOnWake(WakeWP(p))
               /\ UNCHANGED faultsLeft
            \/ /\ faultsLeft > 0
               /\ faultsLeft' = faultsLeft - 1
               /\ appState'   = WakeWP(p)
               /\ appPage'    = ResetPageOnWake(WakeWP(p))
               /\ UNCHANGED <<metaState, pteState, ghostFlag, ramVal>>
       ELSE IF metaState[p] = "res_clean"
            THEN \/ \* uffd_wp_page(0) succeeds: kernel wakes WP waiter!
                    /\ pteState' = [pteState EXCEPT ![p] = "full_rw"]
                    /\ appState' = WakeWP(p)
                    /\ appPage'  = ResetPageOnWake(WakeWP(p))
                    /\ UNCHANGED <<metaState, ghostFlag, ramVal, faultsLeft>>
                 \/ \* Hostile uffd_wp_page(0) -ENOMEM (tier_arena.c:3127):
                    \* BUG-arena-2: "current" ignores rc and returns WITHOUT uffd_wake_page!
                    /\ faultsLeft > 0
                    /\ faultsLeft' = faultsLeft - 1
                    /\ LET nxtA == IF CodeMode = "current" THEN appState ELSE WakeWP(p) IN
                       /\ appState' = nxtA
                       /\ appPage'  = ResetPageOnWake(nxtA)
                    /\ UNCHANGED <<metaState, pteState, ghostFlag, ramVal>>
            ELSE /\ pteState' = [pteState EXCEPT ![p] = "none"]
                 /\ appState' = WakeWP(p)
                 /\ appPage'  = ResetPageOnWake(WakeWP(p))
                 /\ UNCHANGED <<metaState, ghostFlag, ramVal, faultsLeft>>
    /\ UNCHANGED <<knownDirty, rescueFlag, baseDigest, truth, ioBufVal, ssdVal,
                   l15Present, l15Dirty, l15Val, missingQ, readOk, phase>>

\* ---------------- MANAGER: FORWARD INSTALL & ROLLBACK FAILURE ----------------

MgrInstallOk(p) ==
    /\ phase = "open"
    /\ \/ metaState[p] = "staged_ready"
       \/ (metaState[p] = "rescue" /\ (\E a \in Apps : <<a, p>> \in missingQ))
    /\ LET selfG  == IF ghostFlag[p] /\ metaState[p] # "res_clean" THEN 1 ELSE 0
           otherG == GhostNonResCount - selfG
       IN ResCount + otherG < L1Budget
    /\ missingQ'   = {e \in missingQ : e[2] # p}
    /\ metaState'  = [metaState  EXCEPT ![p] = "res_clean"]
    /\ pteState'   = [pteState   EXCEPT ![p] = "full_rw"]
    /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = FALSE]
    /\ rescueFlag' = [rescueFlag EXCEPT ![p] = FALSE]
    /\ ramVal'     = [ramVal     EXCEPT ![p] = ioBufVal[p]]
    \* Drop L1.5 copy ONLY after L1 install succeeds (tier_arena.c:2179)
    /\ l15Present' = [l15Present EXCEPT ![p] = FALSE]
    /\ l15Dirty'   = [l15Dirty   EXCEPT ![p] = FALSE]
    /\ l15Val'     = [l15Val     EXCEPT ![p] = 0]
    /\ appState'   = WakeMissing(p)
    /\ appPage'    = ResetPageOnWake(WakeMissing(p))
    /\ UNCHANGED <<knownDirty, baseDigest, truth, ioBufVal, ssdVal, wpQ, faultsLeft, readOk, phase>>

\* Capacity refusal when L1 + other_ghost >= L1Budget (tier_arena.c:2143-2162)
MgrInstallCapacityRefusal(p) ==
    /\ phase = "open"
    /\ metaState[p] = "staged_ready"
    /\ ~ghostFlag[p]
    /\ ResCount + GhostNonResCount >= L1Budget
    /\ missingQ'   = {e \in missingQ : e[2] # p}
    /\ metaState'  = [metaState  EXCEPT ![p] = "on_ssd"]
    /\ rescueFlag' = [rescueFlag EXCEPT ![p] = FALSE]
    /\ appState'   = WakeMissing(p)
    /\ appPage'    = ResetPageOnWake(WakeMissing(p))
    /\ UNCHANGED <<pteState, ghostFlag, knownDirty, baseDigest, truth, ramVal, ioBufVal, ssdVal,
                   l15Present, l15Dirty, l15Val, wpQ, faultsLeft, readOk, phase>>

\* Forward install partial move/copy + rb_failed + partial_unmap (tier_arena.c:2275-2306, 2082-2120)
MgrInstallPartialGhostFail(p) ==
    /\ phase = "open"
    /\ faultsLeft > 0
    /\ metaState[p] = "staged_ready"
    /\ ~ghostFlag[p]
    /\ ResCount + GhostNonResCount < L1Budget
    /\ LET needSave == (rescueFlag[p] \/ knownDirty[p]) /\ ~l15Present[p] IN
       /\ ~needSave \* Clean SSD read OR dirty L1.5 promotion where l15Present[p]=TRUE!
       /\ faultsLeft' = faultsLeft - 1
       /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = TRUE]
       /\ rescueFlag' = [rescueFlag EXCEPT ![p] = FALSE]
       /\ metaState'  = [metaState  EXCEPT ![p] = "res_clean"]
       /\ ramVal'     = [ramVal     EXCEPT ![p] = ioBufVal[p]]
       \* BUG-arena-1: "current" skips uffd_wp_page(1) when ~needSave, leaving sp0 WRITABLE ("ghost_rw")!
       \* "fixed" arms uffd_wp_page(1) before exposing any ghost-mapped resident folio!
       /\ pteState'   = [pteState   EXCEPT ![p] =
                            IF CodeMode = "current" THEN "ghost_rw" ELSE "ghost_wp"]
       /\ missingQ'   = {e \in missingQ : e[2] # p}
       /\ appState'   = WakeMissing(p)
       /\ appPage'    = ResetPageOnWake(WakeMissing(p))
    /\ UNCHANGED <<knownDirty, baseDigest, truth, ioBufVal, ssdVal,
                   l15Present, l15Dirty, l15Val, wpQ, readOk, phase>>

\* Demand fault on Q_RESCUE entry whose FL_GHOST_MAPPED unmap fails (tier_arena.c:2082-2120 / 2197-2261)
MgrRescueInstallGhostUnmapFail(a, p) ==
    /\ phase = "open"
    /\ faultsLeft > 0
    /\ <<a, p>> \in missingQ
    /\ metaState[p] = "rescue"
    /\ ghostFlag[p] = TRUE
    /\ LET otherG == GhostNonResCount - 1 IN ResCount + otherG < L1Budget
    /\ faultsLeft' = faultsLeft - 1
    /\ missingQ'   = missingQ \ {<<a, p>>}
    \* BUG-arena-1 (Q_RESCUE variant): "current" falls through failed unmap into UFFDIO_COPY(arm_wp=0),
    \* installing writable sp0 ("ghost_rw") while leaving metaState="rescue" and waking the writer!
    \* "fixed" aborts install immediately when FL_GHOST_MAPPED unmap fails, keeping "ghost_wp"!
    /\ pteState'   = [pteState EXCEPT ![p] =
                         IF CodeMode = "current" THEN "ghost_rw" ELSE pteState[p]]
    /\ ramVal'     = [ramVal   EXCEPT ![p] =
                         IF CodeMode = "current" THEN ioBufVal[p] ELSE ramVal[p]]
    /\ appState'   = WakeMissing(p)
    /\ appPage'    = ResetPageOnWake(WakeMissing(p))
    /\ UNCHANGED <<metaState, ghostFlag, knownDirty, rescueFlag, baseDigest, truth,
                   ioBufVal, ssdVal, l15Present, l15Dirty, l15Val, wpQ, readOk, phase>>

\* ---------------- MANAGER: L1 EVICTION, WP+COPY FALLBACK, L1.5 SPILL & RESCUE ----------------

\* Normal reverse UFFDIO_MOVE eviction (tier_arena.c:1838-1850; handles full_rw, full_wp, swapped_rw)
MgrEvictReverseMove(p) ==
    /\ phase = "open"
    /\ metaState[p] = "res_clean"
    /\ ~ghostFlag[p]
    /\ pteState[p] \in {"full_rw", "full_wp", "swapped_rw"}
    /\ LET isDirty == knownDirty[p] \/ (ramVal[p] # baseDigest[p]) IN
       /\ pteState' = [pteState EXCEPT ![p] = "none"]
       /\ ramVal'   = [ramVal   EXCEPT ![p] = 0]
       /\ IF ~isDirty
          THEN /\ metaState'  = [metaState  EXCEPT ![p] = "on_ssd"]
               /\ knownDirty' = [knownDirty EXCEPT ![p] = FALSE]
               /\ UNCHANGED <<rescueFlag, baseDigest, ioBufVal, ssdVal,
                              l15Present, l15Dirty, l15Val, faultsLeft>>
          ELSE \/ \* Absorb dirty into L1.5 (if room)
                  /\ L15Count < L15Cap \/ l15Present[p]
                  /\ metaState'  = [metaState  EXCEPT ![p] = "on_ssd"]
                  /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
                  /\ l15Present' = [l15Present EXCEPT ![p] = TRUE]
                  /\ l15Dirty'   = [l15Dirty   EXCEPT ![p] = TRUE]
                  /\ l15Val'     = [l15Val     EXCEPT ![p] = ramVal[p]]
                  /\ UNCHANGED <<rescueFlag, baseDigest, ioBufVal, ssdVal, faultsLeft>>
               \/ \* Write dirty directly to NVMe SSD
                  /\ metaState'  = [metaState  EXCEPT ![p] = "on_ssd"]
                  /\ knownDirty' = [knownDirty EXCEPT ![p] = FALSE]
                  /\ ssdVal'     = [ssdVal     EXCEPT ![p] = ramVal[p]]
                  /\ baseDigest' = [baseDigest EXCEPT ![p] = ramVal[p]]
                  /\ UNCHANGED <<rescueFlag, ioBufVal, l15Present, l15Dirty, l15Val, faultsLeft>>
               \/ \* Hostile pwrite_eio -> retain in Q_RESCUE
                  /\ faultsLeft > 0
                  /\ faultsLeft' = faultsLeft - 1
                  /\ metaState'  = [metaState  EXCEPT ![p] = "rescue"]
                  /\ rescueFlag' = [rescueFlag EXCEPT ![p] = TRUE]
                  /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
                  /\ ioBufVal'   = [ioBufVal   EXCEPT ![p] = ramVal[p]]
                  /\ UNCHANGED <<baseDigest, ssdVal, l15Present, l15Dirty, l15Val>>
    /\ UNCHANGED <<ghostFlag, truth, appState, appPage, missingQ, wpQ, readOk, phase>>

\* Reverse UFFDIO_MOVE mid-batch + rollback double-fault (recover_reverse_move_rb_failed, tier_arena.c:1533-1609)
MgrEvictDoubleFaultStitch(p) ==
    /\ phase = "open"
    /\ faultsLeft > 0
    /\ metaState[p] = "res_clean"
    /\ ~ghostFlag[p]
    /\ pteState[p] \in {"full_rw", "full_wp", "swapped_rw"}
    /\ LET isDirty == knownDirty[p] \/ (ramVal[p] # baseDigest[p]) IN
       /\ isDirty
       /\ \/ \* Stitch + NVMe/L1.5 persist ok + partial_unmap fails -> ghost_wp + L1.5!
             /\ L15Count < L15Cap \/ l15Present[p]
             /\ faultsLeft' = faultsLeft - 1
             /\ pteState'   = [pteState   EXCEPT ![p] = "ghost_wp"]
             /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = TRUE]
             /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
             /\ l15Present' = [l15Present EXCEPT ![p] = TRUE]
             /\ l15Dirty'   = [l15Dirty   EXCEPT ![p] = TRUE]
             /\ l15Val'     = [l15Val     EXCEPT ![p] = ramVal[p]]
             /\ appState'   = WakeAll(p)
             /\ appPage'    = ResetPageOnWake(WakeAll(p))
             /\ UNCHANGED <<metaState, rescueFlag, baseDigest, ramVal, ioBufVal, ssdVal>>
          \/ \* Stitch + persist fails (pwrite_eio) + partial_unmap fails -> Q_RESCUE + ghost_nonres!
             /\ faultsLeft' = faultsLeft - 1
             /\ metaState'  = [metaState  EXCEPT ![p] = "rescue"]
             /\ pteState'   = [pteState   EXCEPT ![p] = "ghost_wp"]
             /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = TRUE]
             /\ rescueFlag' = [rescueFlag EXCEPT ![p] = TRUE]
             /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
             /\ ioBufVal'   = [ioBufVal   EXCEPT ![p] = ramVal[p]]
             /\ ramVal'     = [ramVal     EXCEPT ![p] = 0]
             /\ appState'   = WakeAll(p)
             /\ appPage'    = ResetPageOnWake(WakeAll(p))
             /\ UNCHANGED <<baseDigest, ssdVal, l15Present, l15Dirty, l15Val>>
    /\ UNCHANGED <<truth, missingQ, wpQ, readOk, phase>>

\* evict_victim_wp_copy_fallback on move_ebusy (tier_arena.c:1617-1743):
\* Covers (a) L1.5-only persist + partial_unmap -> PG_RESIDENT_CLEAN | FL_GHOST_MAPPED | FL_KNOWN_DIRTY,
\*        (b) persist fail + partial_unmap -> Q_RESCUE + FL_GHOST_MAPPED,
\*        (c) no-slot persist fail + uffd_wp_page(0) leaving full_wp on res_clean!
MgrEvictWpCopyFallback(p) ==
    /\ phase = "open"
    /\ faultsLeft > 0
    /\ metaState[p] = "res_clean"
    /\ ~ghostFlag[p]
    /\ pteState[p] \in {"full_rw", "full_wp", "swapped_rw"}
    /\ LET isDirty == knownDirty[p] \/ (ramVal[p] # baseDigest[p]) IN
       \/ \* (a) Dirty persisted ONLY to L1.5 (pwrite_eio) + partial_unmap fails!
          /\ isDirty
          /\ (L15Count < L15Cap \/ l15Present[p])
          /\ faultsLeft' = faultsLeft - 1
          /\ metaState'  = [metaState  EXCEPT ![p] = "res_clean"]
          /\ pteState'   = [pteState   EXCEPT ![p] = "ghost_wp"]
          /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = TRUE]
          /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
          /\ l15Present' = [l15Present EXCEPT ![p] = TRUE]
          /\ l15Dirty'   = [l15Dirty   EXCEPT ![p] = TRUE]
          /\ l15Val'     = [l15Val     EXCEPT ![p] = ramVal[p]]
          /\ appState'   = WakeAll(p)
          /\ appPage'    = ResetPageOnWake(WakeAll(p))
          /\ UNCHANGED <<rescueFlag, baseDigest, ramVal, ioBufVal, ssdVal>>
       \/ \* (b) Dirty persist fails (pwrite_eio, L1.5 full) + partial_unmap fails -> Q_RESCUE + ghost!
          /\ isDirty
          /\ faultsLeft' = faultsLeft - 1
          /\ metaState'  = [metaState  EXCEPT ![p] = "rescue"]
          /\ pteState'   = [pteState   EXCEPT ![p] = "ghost_wp"]
          /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = TRUE]
          /\ rescueFlag' = [rescueFlag EXCEPT ![p] = TRUE]
          /\ knownDirty' = [knownDirty EXCEPT ![p] = TRUE]
          /\ ioBufVal'   = [ioBufVal   EXCEPT ![p] = ramVal[p]]
          /\ ramVal'     = [ramVal     EXCEPT ![p] = 0]
          /\ appState'   = WakeAll(p)
          /\ appPage'    = ResetPageOnWake(WakeAll(p))
          /\ UNCHANGED <<baseDigest, ssdVal, l15Present, l15Dirty, l15Val>>
       \/ \* (c) No-slot persist fails + uffd_wp_page(0) fails -> stays res_clean with full_wp!
          /\ isDirty
          /\ faultsLeft' = faultsLeft - 1
          /\ pteState'   = [pteState   EXCEPT ![p] = "full_wp"]
          /\ appState'   = WakeAll(p)
          /\ appPage'    = ResetPageOnWake(WakeAll(p))
          /\ UNCHANGED <<metaState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                         ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val>>
    /\ UNCHANGED <<truth, missingQ, wpQ, readOk, phase>>

\* Evict ghost resident folio once unmap_range_verified succeeds (tier_arena.c:1813-1820)
MgrEvictClearResGhost(p) ==
    /\ phase = "open"
    /\ metaState[p] = "res_clean"
    /\ ghostFlag[p] = TRUE
    /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
    /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
    /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
    /\ ramVal'    = [ramVal    EXCEPT ![p] = 0]
    /\ UNCHANGED <<knownDirty, rescueFlag, baseDigest, truth, ioBufVal, ssdVal,
                   l15Present, l15Dirty, l15Val, appState, appPage, missingQ, wpQ,
                   faultsLeft, readOk, phase>>

\* L1.5 capacity spill / sync drain to NVMe (l15_spill_cb, tier_arena.c:1225-1270)
MgrSpillL15ToSsd(p) ==
    /\ phase = "open"
    /\ l15Present[p] = TRUE
    /\ IF l15Dirty[p]
       THEN /\ ssdVal'     = [ssdVal     EXCEPT ![p] = l15Val[p]]
            /\ baseDigest' = [baseDigest EXCEPT ![p] = l15Val[p]]
            /\ knownDirty' = [knownDirty EXCEPT ![p] = FALSE]
       ELSE UNCHANGED <<ssdVal, baseDigest, knownDirty>>
    /\ l15Present' = [l15Present EXCEPT ![p] = FALSE]
    /\ l15Dirty'   = [l15Dirty   EXCEPT ![p] = FALSE]
    /\ l15Val'     = [l15Val     EXCEPT ![p] = 0]
    /\ UNCHANGED <<metaState, pteState, ghostFlag, rescueFlag, truth, ramVal, ioBufVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

\* Drain Q_RESCUE entry to NVMe (drain_rescue_queue_move, tier_arena.c:1380-1425)
MgrDrainRescueToSsd(p) ==
    /\ phase = "open"
    /\ metaState[p] = "rescue"
    /\ ssdVal'     = [ssdVal     EXCEPT ![p] = ioBufVal[p]]
    /\ baseDigest' = [baseDigest EXCEPT ![p] = ioBufVal[p]]
    /\ knownDirty' = [knownDirty EXCEPT ![p] = FALSE]
    /\ rescueFlag' = [rescueFlag EXCEPT ![p] = FALSE]
    \* ghost_transition_nonres_to_res_or_clear: unmaps arena (wiping any un-WP'd ghost_rw writes!)
    /\ pteState'   = [pteState   EXCEPT ![p] = "none"]
    /\ ghostFlag'  = [ghostFlag  EXCEPT ![p] = FALSE]
    /\ metaState'  = [metaState  EXCEPT ![p] = "on_ssd"]
    /\ ramVal'     = [ramVal     EXCEPT ![p] = 0]
    /\ UNCHANGED <<truth, ioBufVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

\* Clean persistent shutdown: tier_arena_evict_all() + tier_arena_destroy_checked(unlink_on_close=0) == 0
MgrDestroyCheckedClean ==
    /\ phase = "open"
    /\ \A a \in Apps : appState[a] = "running"
    /\ missingQ = {} /\ wpQ = {}
    /\ ResCount = 0 /\ GhostNonResCount = 0 /\ L15Count = 0
    /\ \A p \in Pages : metaState[p] = "on_ssd"
    /\ phase' = "closed"
    /\ UNCHANGED <<metaState, pteState, ghostFlag, knownDirty, rescueFlag, baseDigest,
                   truth, ramVal, ioBufVal, ssdVal, l15Present, l15Dirty, l15Val,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk>>

ClosedDone ==
    /\ phase = "closed"
    /\ UNCHANGED vars

Next ==
    \/ \E a \in Apps, p \in Pages : AppReadMapped(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteMappedRW(a, p)
    \/ \E a \in Apps, p \in Pages : AppFaultMissing(a, p)
    \/ \E a \in Apps, p \in Pages : AppFaultWP(a, p)
    \/ \E p \in Pages : KernelSwapPageout(p)
    \/ \E a \in Apps, p \in Pages : MgrHandleMissingOnSsd(a, p)
    \/ \E a \in Apps, p \in Pages : MgrHandleMissingCoalesce(a, p)
    \/ \E a \in Apps, p \in Pages : MgrHandleMissingResGhost(a, p)
    \/ \E a \in Apps, p \in Pages : MgrHandleMissingAlreadyMapped(a, p)
    \/ \E a \in Apps, p \in Pages : MgrHandleWPMove(a, p)
    \/ \E p \in Pages : MgrInstallOk(p)
    \/ \E p \in Pages : MgrInstallCapacityRefusal(p)
    \/ \E p \in Pages : MgrInstallPartialGhostFail(p)
    \/ \E a \in Apps, p \in Pages : MgrRescueInstallGhostUnmapFail(a, p)
    \/ \E p \in Pages : MgrEvictReverseMove(p)
    \/ \E p \in Pages : MgrEvictDoubleFaultStitch(p)
    \/ \E p \in Pages : MgrEvictWpCopyFallback(p)
    \/ \E p \in Pages : MgrEvictClearResGhost(p)
    \/ \E p \in Pages : MgrSpillL15ToSsd(p)
    \/ \E p \in Pages : MgrDrainRescueToSsd(p)
    \/ MgrDestroyCheckedClean
    \/ ClosedDone

\* ---------------- SAFETY & LIVENESS INVARIANTS ----------------

\* Every reader observes exact latest committed truth, and every page's authoritative tier holds truth[p].
NoSilentDataCorruption ==
    /\ readOk = TRUE
    /\ \A p \in Pages :
        /\ (metaState[p] = "on_ssd" =>
               IF l15Present[p] THEN l15Val[p] = truth[p] ELSE ssdVal[p] = truth[p])
        /\ (metaState[p] = "rescue" => ioBufVal[p] = truth[p])
        /\ (metaState[p] = "res_clean" /\ ~ghostFlag[p] => ramVal[p] = truth[p])
        /\ (metaState[p] = "res_clean" /\ ghostFlag[p] =>
               IF l15Present[p] THEN l15Val[p] = truth[p] ELSE ssdVal[p] = truth[p])

\* Whenever tier_arena_destroy_checked(unlink_on_close=0) returns 0, NVMe SSD holds 100% of writes.
NoLostDirtyOnClose ==
    (phase = "closed") =>
        \A p \in Pages :
            /\ ssdVal[p] = truth[p]
            /\ ~knownDirty[p]
            /\ ~ghostFlag[p]
            /\ ~l15Present[p]

\* Strict L1 + non-resident ghost cap AND L1.5 capacity cap.
BudgetRespected ==
    /\ ResCount + GhostNonResCount <= L1Budget
    /\ L15Count <= L15Cap

\* No thread is ever orphaned in kernel handle_userfault() with its UFFD event already consumed
\* and no in-progress stage/rescue waiting to wake it (catches BUG-arena-2 CE-5 sibling hang!).
NoStrandedWaiter ==
    \A a \in Apps :
        /\ (appState[a] = "wait_wp" => <<a, appPage[a]>> \in wpQ)
        /\ (appState[a] = "wait_missing" =>
               (<<a, appPage[a]>> \in missingQ \/ metaState[appPage[a]] = "staged_ready"))
====
