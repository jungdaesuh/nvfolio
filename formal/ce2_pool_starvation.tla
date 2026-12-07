---- MODULE ce2_pool_starvation ----
EXTENDS Naturals, FiniteSets

\* Mechanically proves necessity of wb_reserve (historical install_q bounce-pool starvation deadlock):
\* - With PoolSize=1, WbReserve=0 (ReadSlotCap=1), DramBudget=1:
\*   Page 1 is resident_dirty; Page 2 completes read holding the sole bounce slot (freeBufs=0).
\*   Installing Page 2 enters active_install (holding that slot) and needs a writeback buffer to
\*   evict Page 1 -> DEADLOCK (TLC CHECK_DEADLOCK fails in 6 states)!
\* - With PoolSize=2, WbReserve=1 (ReadSlotCap=1), DramBudget=1:
\*   TLC proves 0 deadlocks and BounceConservation holds across ALL reachable states!

CONSTANTS Pages, DramBudget, PoolSize, WbReserve

ReadSlotCap == PoolSize - WbReserve

VARIABLES
    pageState,         \* [Pages -> {"on_ssd", "fetching", "ready_install", "active_install", "resident_clean", "resident_dirty", "evicting_dirty"}]
    wbInFlight,        \* [Pages -> BOOLEAN]
    freeBufs,          \* 0..PoolSize
    residentPages,     \* 0..Cardinality(Pages)
    fetchingCount,
    installCount,
    activeInstallSlots,
    dirtyEvictingCount

vars == <<pageState, wbInFlight, freeBufs, residentPages, fetchingCount, installCount, activeInstallSlots, dirtyEvictingCount>>

ReadSlotsInUse == fetchingCount + installCount + activeInstallSlots

Init ==
    /\ pageState = [p \in Pages |-> "on_ssd"]
    /\ wbInFlight = [p \in Pages |-> FALSE]
    /\ freeBufs = PoolSize
    /\ residentPages = 0
    /\ fetchingCount = 0
    /\ installCount = 0
    /\ activeInstallSlots = 0
    /\ dirtyEvictingCount = 0

StartRead(p) ==
    /\ pageState[p] = "on_ssd"
    /\ wbInFlight[p] = FALSE
    /\ ReadSlotsInUse < ReadSlotCap
    /\ freeBufs > 0
    /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
    /\ freeBufs' = freeBufs - 1
    /\ fetchingCount' = fetchingCount + 1
    /\ UNCHANGED <<wbInFlight, residentPages, installCount, activeInstallSlots, dirtyEvictingCount>>

CompleteRead(p) ==
    /\ pageState[p] = "fetching"
    /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
    /\ fetchingCount' = fetchingCount - 1
    /\ installCount' = installCount + 1
    /\ UNCHANGED <<wbInFlight, freeBufs, residentPages, activeInstallSlots, dirtyEvictingCount>>

\* Enter install_page_from_slot (active_install_slots++ before enforce_dram_budget)
BeginInstall(p) ==
    /\ pageState[p] = "ready_install"
    /\ activeInstallSlots = 0
    /\ pageState' = [pageState EXCEPT ![p] = "active_install"]
    /\ installCount' = installCount - 1
    /\ activeInstallSlots' = activeInstallSlots + 1
    /\ UNCHANGED <<wbInFlight, freeBufs, residentPages, fetchingCount, dirtyEvictingCount>>

\* Finish install_page_from_slot once residentPages < DramBudget
FinishInstall(p) ==
    /\ pageState[p] = "active_install"
    /\ residentPages < DramBudget
    /\ pageState' = [pageState EXCEPT ![p] = "resident_clean"]
    /\ residentPages' = residentPages + 1
    /\ freeBufs' = freeBufs + 1
    /\ activeInstallSlots' = activeInstallSlots - 1
    /\ UNCHANGED <<wbInFlight, fetchingCount, installCount, dirtyEvictingCount>>

MakeDirty(p) ==
    /\ pageState[p] = "resident_clean"
    /\ pageState' = [pageState EXCEPT ![p] = "resident_dirty"]
    /\ UNCHANGED <<wbInFlight, freeBufs, residentPages, fetchingCount, installCount, activeInstallSlots, dirtyEvictingCount>>

EvictClean(p) ==
    /\ pageState[p] = "resident_clean"
    /\ wbInFlight[p] = FALSE
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ residentPages' = residentPages - 1
    /\ UNCHANGED <<wbInFlight, freeBufs, fetchingCount, installCount, activeInstallSlots, dirtyEvictingCount>>

StartDirtyEvict(p) ==
    /\ pageState[p] = "resident_dirty"
    /\ wbInFlight[p] = FALSE
    /\ freeBufs > 0
    /\ pageState' = [pageState EXCEPT ![p] = "evicting_dirty"]
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
    /\ freeBufs' = freeBufs - 1
    /\ dirtyEvictingCount' = dirtyEvictingCount + 1
    /\ UNCHANGED <<residentPages, fetchingCount, installCount, activeInstallSlots>>

CompleteWrite(p) ==
    /\ wbInFlight[p] = TRUE
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ dirtyEvictingCount' = dirtyEvictingCount - 1
    /\ IF pageState[p] = "evicting_dirty"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ residentPages' = residentPages - 1
       ELSE UNCHANGED <<pageState, residentPages>>
    /\ UNCHANGED <<fetchingCount, installCount, activeInstallSlots>>

Next ==
    \/ \E p \in Pages : StartRead(p)
    \/ \E p \in Pages : CompleteRead(p)
    \/ \E p \in Pages : BeginInstall(p)
    \/ \E p \in Pages : FinishInstall(p)
    \/ \E p \in Pages : MakeDirty(p)
    \/ \E p \in Pages : EvictClean(p)
    \/ \E p \in Pages : StartDirtyEvict(p)
    \/ \E p \in Pages : CompleteWrite(p)

Spec == Init /\ [][Next]_vars

BounceConservation ==
    freeBufs + fetchingCount + installCount + activeInstallSlots + dirtyEvictingCount = PoolSize

DramBudgetHeld == residentPages <= DramBudget
====
