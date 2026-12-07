---- MODULE ce3_wp_rollback_and_destroy ----
EXTENDS Naturals, FiniteSets

\* Mechanically verifies:
\*  - Live Bug #2 (tier_arena.c:324 & 701): ignoring return value of uffd_wp_page(a, pg, 0)
\*    leaves m->state == PG_RESIDENT_DIRTY while hardware wpArmed == TRUE!
\*  - Live Bug #5A (tier_arena.c:1113 & 912-923): tier_arena_destroy() sends do_stop=1, do_evict=0,
\*    draining only dirty_evicting_count and NEVER flushing PG_RESIDENT_DIRTY even when unlink_on_close=0!

CONSTANTS MaxVer

VARIABLES
    pageState,      \* "on_ssd" | "resident_clean" | "resident_dirty" | "evicting_dirty"
    wpArmed,        \* BOOLEAN
    truth,          \* 0..MaxVer
    ramVal,         \* 0..MaxVer
    ssdVal,         \* 0..MaxVer
    wbBufVal,       \* 0..MaxVer
    wbInFlight,     \* BOOLEAN
    destroyed,      \* BOOLEAN
    faultsLeft      \* 0..1

vars == <<pageState, wpArmed, truth, ramVal, ssdVal, wbBufVal, wbInFlight, destroyed, faultsLeft>>

Init ==
    /\ pageState = "resident_clean"
    /\ wpArmed = TRUE
    /\ truth = 0
    /\ ramVal = 0
    /\ ssdVal = 0
    /\ wbBufVal = 0
    /\ wbInFlight = FALSE
    /\ destroyed = FALSE
    /\ faultsLeft = 1

AppWriteWp ==
    /\ ~destroyed
    /\ pageState = "resident_clean"
    /\ truth < MaxVer
    /\ pageState' = "resident_dirty"
    /\ wpArmed' = FALSE
    /\ truth' = truth + 1
    /\ ramVal' = truth + 1
    /\ UNCHANGED <<ssdVal, wbBufVal, wbInFlight, destroyed, faultsLeft>>

StartDirtyEvict ==
    /\ ~destroyed
    /\ pageState = "resident_dirty"
    /\ wbInFlight = FALSE
    /\ pageState' = "evicting_dirty"
    /\ wpArmed' = TRUE
    /\ wbInFlight' = TRUE
    /\ wbBufVal' = ramVal
    /\ UNCHANGED <<truth, ramVal, ssdVal, destroyed, faultsLeft>>

\* LIVE BUG #2 (tier_arena.c:697-703): write fails, (void)uffd_wp_page(a, pg, 0) ALSO fails ->
\* pageState becomes "resident_dirty" while wpArmed stays TRUE!
WriteErrWpRollbackFail_BUG ==
    /\ ~destroyed
    /\ wbInFlight = TRUE
    /\ pageState = "evicting_dirty"
    /\ faultsLeft > 0
    /\ faultsLeft' = faultsLeft - 1
    /\ wbInFlight' = FALSE
    /\ pageState' = "resident_dirty"
    /\ UNCHANGED <<wpArmed, truth, ramVal, ssdVal, wbBufVal, destroyed>>

\* LIVE BUG #5A (tier_arena.c:1113 + 912-923): do_stop drains wbInFlight == FALSE only,
\* then exits & munmaps without flushing PG_RESIDENT_DIRTY (even with unlink_on_close == 0)!
DestroyWithoutFlush_BUG ==
    /\ ~destroyed
    /\ wbInFlight = FALSE
    /\ destroyed' = TRUE
    /\ UNCHANGED <<pageState, wpArmed, truth, ramVal, ssdVal, wbBufVal, wbInFlight, faultsLeft>>

Done == destroyed /\ UNCHANGED vars

Next ==
    \/ AppWriteWp
    \/ StartDirtyEvict
    \/ WriteErrWpRollbackFail_BUG
    \/ DestroyWithoutFlush_BUG
    \/ Done

Spec == Init /\ [][Next]_vars

DirtyImpliesNotWp == pageState = "resident_dirty" => wpArmed = FALSE
PersistOnDestroy  == destroyed => (ssdVal = truth)
====
