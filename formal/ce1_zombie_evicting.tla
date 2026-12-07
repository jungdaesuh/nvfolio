---- MODULE ce1_zombie_evicting ----
EXTENDS Naturals, FiniteSets

\* Mechanically verifies Live Bug #1 (tier_arena.c:707-713) & Live Bug #4 (tier_arena.c:446-461):
\* When madvise(MADV_DONTNEED) fails after a dirty NVMe writeback succeeds, drain_cqes()
\* decrements dirty_evicting_count and clears wb_in_flight=0, but leaves m->state == PG_EVICTING_DIRTY!
\* This creates a permanent zombie page that CLOCK/enforce_dram_budget skips, causing the next
\* install_page_from_slot() to silently breach dram_budget_pages (resident_pages = 2 > 1)!

CONSTANTS Pages, DramBudget

VARIABLES
    pageState,          \* [Pages -> {"on_ssd", "fetching", "ready_install", "resident_clean", "resident_dirty", "evicting_dirty"}]
    wbInFlight,         \* [Pages -> BOOLEAN]
    residentPages,      \* 0..Cardinality(Pages)
    dirtyEvictingCount, \* 0..Cardinality(Pages)
    madviseFaultsLeft,  \* 0..1 (inject at most 1 transient madvise failure)
    evictAllFailed      \* BOOLEAN

vars == <<pageState, wbInFlight, residentPages, dirtyEvictingCount, madviseFaultsLeft, evictAllFailed>>

Init ==
    /\ pageState = [p \in Pages |-> "on_ssd"]
    /\ wbInFlight = [p \in Pages |-> FALSE]
    /\ residentPages = 0
    /\ dirtyEvictingCount = 0
    /\ madviseFaultsLeft = 1
    /\ evictAllFailed = FALSE

\* Step 1: Demand read starts on an on_ssd page
StartRead(p) ==
    /\ pageState[p] = "on_ssd"
    /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
    /\ UNCHANGED <<wbInFlight, residentPages, dirtyEvictingCount, madviseFaultsLeft, evictAllFailed>>

\* Step 2: Read CQE arrives -> PG_READY_INSTALL (tier_arena.c:740)
CompleteRead(p) ==
    /\ pageState[p] = "fetching"
    /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
    /\ UNCHANGED <<wbInFlight, residentPages, dirtyEvictingCount, madviseFaultsLeft, evictAllFailed>>

\* Step 3: install_page_from_slot (tier_arena.c:443-461):
\* Calls enforce_dram_budget(a, DramBudget, p). If residentPages >= DramBudget, CLOCK can ONLY
\* evict pages in {"resident_clean", "resident_dirty"} with wbInFlight=FALSE (lines 357, 402-419).
\* If dirtyEvictingCount == 0 and no such evictable page exists, enforce_dram_budget breaks out
\* at line 433, and install_page_from_slot STILL installs p and increments residentPages++!
InstallReady(p) ==
    /\ pageState[p] = "ready_install"
    /\ \/ residentPages < DramBudget
       \/ /\ dirtyEvictingCount = 0
          /\ ~\E q \in Pages : q # p /\ wbInFlight[q] = FALSE /\ pageState[q] \in {"resident_clean", "resident_dirty"}
    /\ pageState' = [pageState EXCEPT ![p] = "resident_clean"]
    /\ residentPages' = residentPages + 1
    /\ UNCHANGED <<wbInFlight, dirtyEvictingCount, madviseFaultsLeft, evictAllFailed>>

\* App writes to clean resident page -> WP fault -> resident_dirty
AppWriteMakeDirty(p) ==
    /\ pageState[p] = "resident_clean"
    /\ pageState' = [pageState EXCEPT ![p] = "resident_dirty"]
    /\ UNCHANGED <<wbInFlight, residentPages, dirtyEvictingCount, madviseFaultsLeft, evictAllFailed>>

\* Clean eviction (enforce_dram_budget:365-370)
EvictClean(p) ==
    /\ pageState[p] = "resident_clean"
    /\ wbInFlight[p] = FALSE
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ residentPages' = residentPages - 1
    /\ UNCHANGED <<wbInFlight, dirtyEvictingCount, madviseFaultsLeft, evictAllFailed>>

\* Start dirty writeback (start_dirty_eviction:303-334)
StartDirtyEvict(p) ==
    /\ pageState[p] = "resident_dirty"
    /\ wbInFlight[p] = FALSE
    /\ pageState' = [pageState EXCEPT ![p] = "evicting_dirty"]
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
    /\ dirtyEvictingCount' = dirtyEvictingCount + 1
    /\ UNCHANGED <<residentPages, madviseFaultsLeft, evictAllFailed>>

\* Write CQE succeeds AND madvise succeeds (drain_cqes:706-710)
WriteCompleteMadviseOk(p) ==
    /\ wbInFlight[p] = TRUE
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ dirtyEvictingCount' = dirtyEvictingCount - 1
    /\ IF pageState[p] = "evicting_dirty"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ residentPages' = residentPages - 1
       ELSE UNCHANGED <<pageState, residentPages>>
    /\ UNCHANGED <<madviseFaultsLeft, evictAllFailed>>

\* LIVE BUG #1 (tier_arena.c:707-713): Write CQE succeeds, madvise(MADV_DONTNEED) fails!
\* Code does ONLY `a->stats.io_errors++` and leaves m->state == PG_EVICTING_DIRTY with wb_in_flight == 0!
WriteCompleteMadviseFail_BUG(p) ==
    /\ wbInFlight[p] = TRUE
    /\ pageState[p] = "evicting_dirty"
    /\ madviseFaultsLeft > 0
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ dirtyEvictingCount' = dirtyEvictingCount - 1
    /\ madviseFaultsLeft' = madviseFaultsLeft - 1
    /\ UNCHANGED <<pageState, residentPages, evictAllFailed>>

\* evict_everything (tier_arena.c:792-850): when no reads/writes in flight and no clean/dirty pages
\* remain, if residentPages > 0 (due to zombie PG_EVICTING_DIRTY), evict_all returns -EIO!
EvictAllCheck ==
    /\ dirtyEvictingCount = 0
    /\ ~\E p \in Pages : pageState[p] \in {"fetching", "ready_install", "resident_clean", "resident_dirty"}
    /\ residentPages > 0
    /\ evictAllFailed' = TRUE
    /\ UNCHANGED <<pageState, wbInFlight, residentPages, dirtyEvictingCount, madviseFaultsLeft>>

Next ==
    \/ \E p \in Pages : StartRead(p)
    \/ \E p \in Pages : CompleteRead(p)
    \/ \E p \in Pages : InstallReady(p)
    \/ \E p \in Pages : AppWriteMakeDirty(p)
    \/ \E p \in Pages : EvictClean(p)
    \/ \E p \in Pages : StartDirtyEvict(p)
    \/ \E p \in Pages : WriteCompleteMadviseOk(p)
    \/ \E p \in Pages : WriteCompleteMadviseFail_BUG(p)
    \/ EvictAllCheck

Spec == Init /\ [][Next]_vars

\* Invariants that MUST hold in a sound memory tierer:
EvictingImpliesWbInFlight == \A p \in Pages : pageState[p] = "evicting_dirty" => wbInFlight[p] = TRUE
DramBudgetHeld == residentPages <= DramBudget
EvictAllNeverStuck == evictAllFailed = FALSE
====
