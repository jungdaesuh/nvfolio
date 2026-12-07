---- MODULE ArenaCopyAsyncWB ----
EXTENDS Naturals, FiniteSets

\* Faithful Round-6 Adversarial TLA+ Model of nvfolio Wave-1A COPY Engine (tier_arena.c:3318-3981):
\*   - 2 symmetric app threads (Apps = {"a1", "a2"})
\*   - Async io_uring read & writeback CQEs (PG_CLEANING, PG_EVICTING_DIRTY, FL_WB_IN_FLIGHT)
\*   - Concurrent WP writeback cancellation (PG_CLEANING / PG_EVICTING_DIRTY -> PG_RESIDENT_DIRTY
\*     while FL_WB_IN_FLIGHT stays TRUE!)
\*   - Hostile kernel: partial_unmap (madvise ENOMEM leaving ghost subpages), partial UFFDIO_COPY
\*     failure on write-intent install (want_dirty=1 -> arm_wp=0), cqe_eio, MADV_PAGEOUT swap-out,
\*     and quiescent whole-folio MADV_DONTNEED hole-punch
\*   - tier_arena_evict_all() & tier_arena_destroy_checked(unlink_on_close=0).
\*
\* CodeMode:
\*   "current" — exact 9967bdd COPY transitions (exposes BUG-arena-1 COPY ghost_rw & BUG-arena-5!)
\*   "fixed"   — root-cause fixes applied (all 5 invariants + NoDeadlock PASS!)
\*   "mutated" — anti-vacuity mutation gate: drops FL_GHOST_MAPPED on partial unmap in drain_cqes_copy!

CONSTANTS
    Pages,        \* {1, 2}
    Apps,         \* {"a1", "a2"}
    DramBudget,   \* 1
    MaxVer,       \* 1
    MaxFaults,    \* 2
    CodeMode      \* "current" | "fixed" | "mutated"

VARIABLES
    metaState,    \* [Pages -> {"on_ssd","fetching","ready_install","res_clean","res_dirty","cleaning","evicting_dirty"}]
    pteState,     \* [Pages -> {"none","full_wp","full_rw","swapped_rw","hole_whole","ghost_wp","ghost_rw"}]
    ghostFlag,    \* [Pages -> BOOLEAN]
    wbInFlight,   \* [Pages -> BOOLEAN]
    wantDirty,    \* [Pages -> BOOLEAN] (FL_DEMAND_WRITE)
    truth,        \* [Pages -> 0..MaxVer]
    ramVal,       \* [Pages -> 0..MaxVer]
    wbBufVal,     \* [Pages -> 0..MaxVer]
    ssdVal,       \* [Pages -> 0..MaxVer]
    appState,     \* [Apps -> {"running", "wait_missing", "wait_wp"}]
    appPage,      \* [Apps -> Pages]
    missingQ,     \* SUBSET (Apps \X Pages)
    wpQ,          \* SUBSET (Apps \X Pages)
    faultsLeft,   \* 0..MaxFaults
    readOk,       \* BOOLEAN
    phase         \* "open" | "closed"

vars == <<metaState, pteState, ghostFlag, wbInFlight, wantDirty,
          truth, ramVal, wbBufVal, ssdVal,
          appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

ResStates == {"res_clean", "res_dirty", "cleaning", "evicting_dirty"}
ResCount  == Cardinality({p \in Pages : metaState[p] \in ResStates})

WakeMissing(p) ==
    [a \in Apps |-> IF appState[a] = "wait_missing" /\ appPage[a] = p THEN "running" ELSE appState[a]]

WakeWP(p) ==
    [a \in Apps |-> IF appState[a] = "wait_wp" /\ appPage[a] = p THEN "running" ELSE appState[a]]

ResetPage(nxtA) ==
    [a \in Apps |-> IF nxtA[a] = "running" THEN (CHOOSE q \in Pages : TRUE) ELSE appPage[a]]

Init ==
    /\ metaState  = [p \in Pages |-> "on_ssd"]
    /\ pteState   = [p \in Pages |-> "none"]
    /\ ghostFlag  = [p \in Pages |-> FALSE]
    /\ wbInFlight = [p \in Pages |-> FALSE]
    /\ wantDirty  = [p \in Pages |-> FALSE]
    /\ truth      = [p \in Pages |-> 0]
    /\ ramVal     = [p \in Pages |-> 0]
    /\ wbBufVal   = [p \in Pages |-> 0]
    /\ ssdVal     = [p \in Pages |-> 0]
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
    /\ pteState[p] \in {"full_wp", "full_rw", "swapped_rw"}
    /\ readOk' = (readOk /\ (ramVal[p] = truth[p]))
    /\ UNCHANGED <<metaState, pteState, ghostFlag, wbInFlight, wantDirty,
                   truth, ramVal, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, phase>>

AppWriteMappedRW(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"full_rw", "swapped_rw", "ghost_rw"}
    /\ truth[p] < MaxVer
    /\ truth'  = [truth  EXCEPT ![p] = truth[p] + 1]
    /\ ramVal' = [ramVal EXCEPT ![p] = truth[p] + 1]
    /\ UNCHANGED <<metaState, pteState, ghostFlag, wbInFlight, wantDirty,
                   wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

AppFaultMissing(a, p, isWrite) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"none", "hole_whole", "ghost_wp", "ghost_rw"}
    /\ appState'  = [appState  EXCEPT ![a] = "wait_missing"]
    /\ appPage'   = [appPage   EXCEPT ![a] = p]
    /\ missingQ'  = missingQ \cup {<<a, p>>}
    /\ wantDirty' = IF isWrite THEN [wantDirty EXCEPT ![p] = TRUE] ELSE wantDirty
    /\ UNCHANGED <<metaState, pteState, ghostFlag, wbInFlight,
                   truth, ramVal, wbBufVal, ssdVal,
                   wpQ, faultsLeft, readOk, phase>>

AppFaultWP(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ pteState[p] \in {"full_wp", "ghost_wp"}
    /\ appState' = [appState EXCEPT ![a] = "wait_wp"]
    /\ appPage'  = [appPage  EXCEPT ![a] = p]
    /\ wpQ'      = wpQ \cup {<<a, p>>}
    /\ UNCHANGED <<metaState, pteState, ghostFlag, wbInFlight, wantDirty,
                   truth, ramVal, wbBufVal, ssdVal,
                   missingQ, faultsLeft, readOk, phase>>

\* Quiescent whole-folio MADV_DONTNEED (tier_arena.h:97-108): no app thread mid-fault on p,
\* and in COPY mode re-faulted before eviction (or on res_clean).
AppPunchWholeHole(a, p) ==
    /\ phase = "open"
    /\ appState[a] = "running"
    /\ \A b \in Apps : (appState[b] = "running" \/ appPage[b] # p)
    /\ metaState[p] \in {"res_clean", "res_dirty"}
    /\ pteState[p] \in {"full_wp", "full_rw"}
    /\ ~ghostFlag[p]
    /\ faultsLeft > 0
    /\ faultsLeft' = faultsLeft - 1
    /\ pteState'   = [pteState EXCEPT ![p] = "hole_whole"]
    /\ ramVal'     = [ramVal   EXCEPT ![p] = 0]
    /\ truth'      = [truth    EXCEPT ![p] = IF wbInFlight[p] THEN wbBufVal[p] ELSE ssdVal[p]]
    /\ UNCHANGED <<metaState, ghostFlag, wbInFlight, wantDirty, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, readOk, phase>>

KernelSwapPageout(p) ==
    /\ phase = "open"
    /\ metaState[p] = "res_dirty"
    /\ pteState[p] = "full_rw"
    /\ faultsLeft > 0
    /\ faultsLeft' = faultsLeft - 1
    /\ pteState'   = [pteState EXCEPT ![p] = "swapped_rw"]
    /\ UNCHANGED <<metaState, ghostFlag, wbInFlight, wantDirty,
                   truth, ramVal, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, readOk, phase>>

\* ---------------- MANAGER: MISSING & WP FAULT HANDLERS ----------------

MgrHandleMissingCopy(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in missingQ
    /\ \/ \* PG_ON_SSD (only when ~wbInFlight, tier_arena.c:3708!)
          /\ metaState[p] = "on_ssd"
          /\ ~wbInFlight[p]
          /\ missingQ'  = missingQ \ {<<a, p>>}
          /\ metaState' = [metaState EXCEPT ![p] = "fetching"]
          /\ UNCHANGED <<pteState, ghostFlag, wantDirty, ramVal, appState, appPage, faultsLeft>>
       \/ \* Coalesce onto in-flight fetch / ready_install
          /\ metaState[p] \in {"fetching", "ready_install"}
          /\ missingQ' = missingQ \ {<<a, p>>}
          /\ UNCHANGED <<metaState, pteState, ghostFlag, wantDirty, ramVal, appState, appPage, faultsLeft>>
       \/ \* Resident FL_GHOST_MAPPED (tier_arena.c:3630-3641)
          /\ metaState[p] \in ResStates
          /\ ghostFlag[p] = TRUE
          /\ \/ /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
                /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
                /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
                /\ ramVal'    = [ramVal    EXCEPT ![p] = 0]
                /\ UNCHANGED <<missingQ, wantDirty, appState, appPage, faultsLeft>>
             \/ /\ faultsLeft > 0
                /\ faultsLeft' = faultsLeft - 1
                /\ missingQ'   = missingQ \ {<<a, p>>}
                /\ appState'   = WakeMissing(p)
                /\ appPage'    = ResetPage(WakeMissing(p))
                /\ UNCHANGED <<metaState, pteState, ghostFlag, wantDirty, ramVal>>
       \/ \* Whole-folio hole on PG_RESIDENT_CLEAN / PG_RESIDENT_DIRTY (tier_arena.c:3648-3654)
          /\ metaState[p] \in {"res_clean", "res_dirty"}
          /\ ~ghostFlag[p]
          /\ pteState[p] = "hole_whole"
          \* BUG-arena-5: "current" (and "mutated" only tests R4; keep mutated clean here so R4 is isolated!)
          /\ (CodeMode # "current" => ~wbInFlight[p])
          /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
          /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
          /\ UNCHANGED <<missingQ, ghostFlag, wantDirty, ramVal, appState, appPage, faultsLeft>>
       \/ \* Already fully mapped (tier_arena.c:3642-3646)
          /\ metaState[p] \in ResStates
          /\ ~ghostFlag[p]
          /\ pteState[p] \in {"full_wp", "full_rw", "swapped_rw"}
          /\ missingQ' = missingQ \ {<<a, p>>}
          /\ appState' = WakeMissing(p)
          /\ appPage'  = ResetPage(WakeMissing(p))
          /\ UNCHANGED <<metaState, pteState, ghostFlag, wantDirty, ramVal, faultsLeft>>
    /\ UNCHANGED <<wbInFlight, truth, wbBufVal, ssdVal, wpQ, readOk, phase>>

\* handle_wp_copy (tier_arena.c:3739-3776)
MgrHandleWPCopy(a, p) ==
    /\ phase = "open"
    /\ <<a, p>> \in wpQ
    /\ wpQ' = wpQ \ {<<a, p>>}
    /\ IF ghostFlag[p]
       THEN \/ /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
               /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
               /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
               /\ ramVal'    = [ramVal    EXCEPT ![p] = 0]
               /\ appState'  = WakeWP(p)
               /\ appPage'   = ResetPage(WakeWP(p))
               /\ UNCHANGED faultsLeft
            \/ /\ faultsLeft > 0
               /\ faultsLeft' = faultsLeft - 1
               /\ appState'   = WakeWP(p)
               /\ appPage'    = ResetPage(WakeWP(p))
               /\ UNCHANGED <<metaState, pteState, ghostFlag, ramVal>>
       ELSE IF metaState[p] \in ResStates
            THEN IF pteState[p] = "hole_whole" /\ CodeMode # "current"
                 THEN \* FIX: Linux 7.0 UFFDIO_WRITEPROTECT(mode=0) returns 0 on pte_none hole!
                      \* Never promote a whole-folio hole to PG_RESIDENT_DIRTY!
                      /\ appState' = WakeWP(p)
                      /\ appPage'  = ResetPage(WakeWP(p))
                      /\ UNCHANGED <<metaState, pteState, ghostFlag, ramVal, faultsLeft>>
                 ELSE \* Cancels cleaning / evicting_dirty -> res_dirty while wbInFlight stays TRUE!
                      /\ metaState' = [metaState EXCEPT ![p] = "res_dirty"]
                      /\ pteState'  = [pteState  EXCEPT ![p] =
                                           IF pteState[p] = "hole_whole" THEN "hole_whole" ELSE "full_rw"]
                      /\ appState'  = WakeWP(p)
                      /\ appPage'   = ResetPage(WakeWP(p))
                      /\ UNCHANGED <<ghostFlag, ramVal, faultsLeft>>
            ELSE /\ pteState' = [pteState EXCEPT ![p] = "none"]
                 /\ appState' = WakeWP(p)
                 /\ appPage'  = ResetPage(WakeWP(p))
                 /\ UNCHANGED <<metaState, ghostFlag, ramVal, faultsLeft>>
    /\ UNCHANGED <<wbInFlight, wantDirty, truth, wbBufVal, ssdVal, missingQ, readOk, phase>>

\* ---------------- ASYNC IO_URING CQEs & INSTALL / EVICTION ----------------

IoReadCqeOk(p) ==
    /\ phase = "open"
    /\ metaState[p] = "fetching"
    /\ metaState' = [metaState EXCEPT ![p] = "ready_install"]
    /\ UNCHANGED <<pteState, ghostFlag, wbInFlight, wantDirty,
                   truth, ramVal, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

IoReadCqeErr(p) ==
    /\ phase = "open"
    /\ metaState[p] = "fetching"
    /\ faultsLeft > 0
    /\ faultsLeft' = faultsLeft - 1
    /\ metaState'  = [metaState EXCEPT ![p] = "on_ssd"]
    /\ wantDirty'  = [wantDirty EXCEPT ![p] = FALSE]
    /\ missingQ'   = {e \in missingQ : e[2] # p}
    /\ appState'   = WakeMissing(p)
    /\ appPage'    = ResetPage(WakeMissing(p))
    /\ UNCHANGED <<pteState, ghostFlag, wbInFlight, truth, ramVal, wbBufVal, ssdVal,
                   wpQ, readOk, phase>>

\* install_page_copy (tier_arena.c:3483-3551)
MgrInstallCopyOk(p) ==
    /\ phase = "open"
    /\ metaState[p] = "ready_install"
    /\ ResCount < DramBudget
    /\ missingQ'  = {e \in missingQ : e[2] # p}
    /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
    /\ ramVal'    = [ramVal    EXCEPT ![p] = ssdVal[p]]
    /\ IF wantDirty[p]
       THEN /\ metaState' = [metaState EXCEPT ![p] = "res_dirty"]
            /\ pteState'  = [pteState  EXCEPT ![p] = "full_rw"]
       ELSE /\ metaState' = [metaState EXCEPT ![p] = "res_clean"]
            /\ pteState'  = [pteState  EXCEPT ![p] = "full_wp"]
    /\ wantDirty' = [wantDirty EXCEPT ![p] = FALSE]
    /\ appState'  = WakeMissing(p)
    /\ appPage'   = ResetPage(WakeMissing(p))
    /\ UNCHANGED <<wbInFlight, truth, wbBufVal, ssdVal, wpQ, faultsLeft, readOk, phase>>

MgrInstallCopyCapRefusal(p) ==
    /\ phase = "open"
    /\ metaState[p] = "ready_install"
    /\ ResCount >= DramBudget
    /\ missingQ'  = {e \in missingQ : e[2] # p}
    /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
    /\ wantDirty' = [wantDirty EXCEPT ![p] = FALSE]
    /\ appState'  = WakeMissing(p)
    /\ appPage'   = ResetPage(WakeMissing(p))
    /\ UNCHANGED <<pteState, ghostFlag, wbInFlight, truth, ramVal, wbBufVal, ssdVal,
                   wpQ, faultsLeft, readOk, phase>>

\* Partial UFFDIO_COPY failure + unmap_failed=1 in install_page_copy (tier_arena.c:3509-3550)!
MgrInstallCopyPartialGhostFail(p) ==
    /\ phase = "open"
    /\ faultsLeft > 0
    /\ metaState[p] = "ready_install"
    /\ ResCount < DramBudget
    /\ faultsLeft' = faultsLeft - 1
    /\ missingQ'   = {e \in missingQ : e[2] # p}
    /\ metaState'  = [metaState EXCEPT ![p] = "res_clean"]
    /\ ghostFlag'  = [ghostFlag EXCEPT ![p] = TRUE]
    /\ ramVal'     = [ramVal    EXCEPT ![p] = ssdVal[p]]
    \* BUG-arena-1 (COPY): when wantDirty[p]=TRUE, uffd_copy_range ran with arm_wp=0, so sp0 stays
    \* WRITABLE ("ghost_rw") when unmap_range_verified fails, and uffd_wp_page(1) is never called!
    /\ pteState'   = [pteState  EXCEPT ![p] =
                         IF CodeMode = "current" /\ wantDirty[p] THEN "ghost_rw" ELSE "ghost_wp"]
    /\ wantDirty'  = [wantDirty EXCEPT ![p] = FALSE]
    /\ appState'   = WakeMissing(p)
    /\ appPage'    = ResetPage(WakeMissing(p))
    /\ UNCHANGED <<wbInFlight, truth, wbBufVal, ssdVal, wpQ, readOk, phase>>

\* evict_clean_one_copy (tier_arena.c:3395-3417)
MgrEvictCleanCopy(p) ==
    /\ phase = "open"
    /\ metaState[p] = "res_clean"
    /\ ~wbInFlight[p]
    /\ \/ \* unmap_range_verified succeeds
          /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
          /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
          /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
          /\ ramVal'    = [ramVal    EXCEPT ![p] = 0]
          /\ UNCHANGED faultsLeft
       \/ \* partial_unmap fails -> marks FL_GHOST_MAPPED!
          /\ ~ghostFlag[p]
          /\ faultsLeft > 0
          /\ faultsLeft' = faultsLeft - 1
          /\ ghostFlag'  = [ghostFlag EXCEPT ![p] = TRUE]
          /\ pteState'   = [pteState  EXCEPT ![p] = "ghost_wp"]
          /\ UNCHANGED <<metaState, ramVal>>
    /\ UNCHANGED <<wbInFlight, wantDirty, truth, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, readOk, phase>>

\* start_writeback_copy (tier_arena.c:3363-3393): for_evict=0 -> PG_CLEANING; for_evict=1 -> PG_EVICTING_DIRTY
MgrStartWritebackCopy(p, forEvict) ==
    /\ phase = "open"
    /\ metaState[p] = "res_dirty"
    /\ ~wbInFlight[p]
    /\ pteState[p] \in {"full_rw", "swapped_rw"} \* snapshot_arena_folio_safe preserves swapped_rw!
    /\ metaState'  = [metaState  EXCEPT ![p] = IF forEvict THEN "evicting_dirty" ELSE "cleaning"]
    /\ pteState'   = [pteState   EXCEPT ![p] = "full_wp"]
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
    /\ wbBufVal'   = [wbBufVal   EXCEPT ![p] = ramVal[p]]
    /\ UNCHANGED <<ghostFlag, wantDirty, truth, ramVal, ssdVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

\* Promote PG_CLEANING -> PG_EVICTING_DIRTY under budget pressure (tier_arena.c:3451-3455)
MgrPromoteCleaningToEvict(p) ==
    /\ phase = "open"
    /\ metaState[p] = "cleaning"
    /\ metaState' = [metaState EXCEPT ![p] = "evicting_dirty"]
    /\ UNCHANGED <<pteState, ghostFlag, wbInFlight, wantDirty,
                   truth, ramVal, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk, phase>>

\* drain_cqes_copy write completion (tier_arena.c:3806-3831)
IoWriteCqeComplete(p) ==
    /\ phase = "open"
    /\ wbInFlight[p] = TRUE
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ \/ \* Write CQE OK + full unmap on evicting_dirty (or cleaning -> res_clean, or cancelled)
          /\ ssdVal' = [ssdVal EXCEPT ![p] = wbBufVal[p]]
          /\ IF metaState[p] = "cleaning"
             THEN /\ metaState' = [metaState EXCEPT ![p] = "res_clean"]
                  /\ UNCHANGED <<pteState, ghostFlag, ramVal>>
             ELSE IF metaState[p] = "evicting_dirty"
             THEN /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
                  /\ pteState'  = [pteState  EXCEPT ![p] = "none"]
                  /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
                  /\ ramVal'    = [ramVal    EXCEPT ![p] = 0]
             ELSE UNCHANGED <<metaState, pteState, ghostFlag, ramVal>>
          /\ UNCHANGED <<appState, appPage, wpQ, faultsLeft>>
       \/ \* Write CQE OK + partial_unmap on PG_EVICTING_DIRTY (tier_arena.c:3825-3829)!
          /\ metaState[p] = "evicting_dirty"
          /\ faultsLeft > 0
          /\ faultsLeft' = faultsLeft - 1
          /\ ssdVal'     = [ssdVal EXCEPT ![p] = wbBufVal[p]]
          /\ IF CodeMode = "mutated"
             THEN \* MUTATION (CE-1 / R4): sets PG_ON_SSD while ghost subpages stay mapped!
                  /\ metaState' = [metaState EXCEPT ![p] = "on_ssd"]
                  /\ pteState'  = [pteState  EXCEPT ![p] = "ghost_wp"]
                  /\ UNCHANGED <<ghostFlag, ramVal>>
             ELSE /\ metaState' = [metaState EXCEPT ![p] = "res_clean"]
                  /\ ghostFlag' = [ghostFlag EXCEPT ![p] = TRUE]
                  /\ pteState'  = [pteState  EXCEPT ![p] = "ghost_wp"]
                  /\ UNCHANGED ramVal
          /\ UNCHANGED <<appState, appPage, wpQ>>
       \/ \* Write CQE -EIO (tier_arena.c:3811-3816): rollback cleaning/evicting_dirty -> res_dirty
          /\ faultsLeft > 0
          /\ faultsLeft' = faultsLeft - 1
          /\ IF metaState[p] \in {"cleaning", "evicting_dirty"}
             THEN /\ metaState' = [metaState EXCEPT ![p] = "res_dirty"]
                  /\ pteState'  = [pteState  EXCEPT ![p] = "full_rw"]
                  /\ wpQ'       = {e \in wpQ : e[2] # p}
                  /\ appState'  = WakeWP(p)
                  /\ appPage'   = ResetPage(WakeWP(p))
             ELSE UNCHANGED <<metaState, pteState, wpQ, appState, appPage>>
          /\ UNCHANGED <<ghostFlag, ramVal, ssdVal>>
    /\ UNCHANGED <<wantDirty, truth, wbBufVal, missingQ, readOk, phase>>

MgrDestroyCheckedClean ==
    /\ phase = "open"
    /\ \A a \in Apps : appState[a] = "running"
    /\ missingQ = {} /\ wpQ = {}
    /\ ResCount = 0
    /\ \A p \in Pages : metaState[p] = "on_ssd" /\ ~wbInFlight[p]
    /\ phase' = "closed"
    /\ UNCHANGED <<metaState, pteState, ghostFlag, wbInFlight, wantDirty,
                   truth, ramVal, wbBufVal, ssdVal,
                   appState, appPage, missingQ, wpQ, faultsLeft, readOk>>

ClosedDone ==
    /\ phase = "closed"
    /\ UNCHANGED vars

Next ==
    \/ \E a \in Apps, p \in Pages : AppReadMapped(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteMappedRW(a, p)
    \/ \E a \in Apps, p \in Pages, w \in {TRUE, FALSE} : AppFaultMissing(a, p, w)
    \/ \E a \in Apps, p \in Pages : AppFaultWP(a, p)
    \/ \E a \in Apps, p \in Pages : AppPunchWholeHole(a, p)
    \/ \E p \in Pages : KernelSwapPageout(p)
    \/ \E a \in Apps, p \in Pages : MgrHandleMissingCopy(a, p)
    \/ \E a \in Apps, p \in Pages : MgrHandleWPCopy(a, p)
    \/ \E p \in Pages : IoReadCqeOk(p)
    \/ \E p \in Pages : IoReadCqeErr(p)
    \/ \E p \in Pages : MgrInstallCopyOk(p)
    \/ \E p \in Pages : MgrInstallCopyCapRefusal(p)
    \/ \E p \in Pages : MgrInstallCopyPartialGhostFail(p)
    \/ \E p \in Pages : MgrEvictCleanCopy(p)
    \/ \E p \in Pages, ev \in {TRUE, FALSE} : MgrStartWritebackCopy(p, ev)
    \/ \E p \in Pages : MgrPromoteCleaningToEvict(p)
    \/ \E p \in Pages : IoWriteCqeComplete(p)
    \/ MgrDestroyCheckedClean
    \/ ClosedDone

\* ---------------- INVARIANTS ----------------

NoSilentDataCorruption ==
    /\ readOk = TRUE
    /\ \A p \in Pages :
        /\ (metaState[p] = "on_ssd" /\ ~wbInFlight[p] => (ssdVal[p] = truth[p] /\ pteState[p] = "none"))
        /\ (metaState[p] = "res_clean" /\ ~ghostFlag[p] /\ pteState[p] # "hole_whole" =>
               (ramVal[p] = truth[p] /\ ssdVal[p] = truth[p]))
        /\ (metaState[p] = "res_clean" /\ ghostFlag[p] => ssdVal[p] = truth[p])
        /\ (metaState[p] = "res_dirty" /\ pteState[p] # "hole_whole" => ramVal[p] = truth[p])
        /\ (metaState[p] \in {"cleaning", "evicting_dirty"} =>
               (ramVal[p] = truth[p] /\ wbBufVal[p] = truth[p]))

NoLostDirtyOnClose ==
    (phase = "closed") =>
        \A p \in Pages :
            /\ ssdVal[p] = truth[p]
            /\ ~ghostFlag[p]
            /\ ~wbInFlight[p]
            /\ pteState[p] = "none"

BudgetRespected == ResCount <= DramBudget

\* Canonical Wave-1A invariant (MemTierNextGen_EnforceAtomic.tla:461):
\* FL_WB_IN_FLIGHT may ONLY be set in PG_CLEANING, PG_EVICTING_DIRTY, or cancelled PG_RESIDENT_DIRTY!
WbStateCoherence ==
    \A p \in Pages :
        /\ (metaState[p] \in {"cleaning", "evicting_dirty"} => wbInFlight[p] = TRUE)
        /\ (wbInFlight[p] = TRUE => metaState[p] \in {"cleaning", "evicting_dirty", "res_dirty"})
====
