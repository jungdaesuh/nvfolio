---- MODULE GhostWritableLoss ----
EXTENDS Naturals, FiniteSets

\* Formal TLA+ statechart model of tier_arena.c install/ghost write-protection invariant.
\* Exposes the model-to-reality gap in formal/MemTierWave2_Recovery.tla:
\*   MemTierWave2_Recovery.tla guarded AppWriteHit with `mapped[p] = "full"`, implicitly
\*   assuming every `FL_GHOST_MAPPED` ("ghost") page is write-protected in the kernel PTEs.
\*   In real tier_arena.c, five install recovery paths (install_page_copy want_dirty=1,
\*   install_single_move rb_failed with need_save=0, process_ready_installs_move rb_failed,
\*   install_single_move -EBUSY copy fallback, and install_rescue_heap_move) map subpages
\*   WRITABLE (wpArmed=FALSE), fail mid-folio, fail unmap_range_verified, set FL_GHOST_MAPPED,
\*   and wake the waiting writer WITHOUT arming UFFDIO_WRITEPROTECT!

CONSTANTS
    Pages,
    Apps,
    MaxVer,
    MaxErrors,
    EnforceGhostWP

VARIABLES
    pageState,   \* [Pages -> {"on_ssd", "ready_install", "l1_res"}]
    mapped,      \* [Pages -> {"none", "full", "ghost"}]
    wpArmed,     \* [Pages -> BOOLEAN] -- real kernel PTE write-protection on mapped subpages!
    ghostFlag,   \* [Pages -> BOOLEAN] -- FL_GHOST_MAPPED in page_meta_t
    truth,       \* [Pages -> 0..MaxVer] -- latest app-committed value on subpage 0
    ramVal,      \* [Pages -> 0..MaxVer] -- bytes in mapped subpage 0
    ssdVal,      \* [Pages -> 0..MaxVer] -- durable backing-file bytes
    ioBufVal,    \* [Pages -> 0..MaxVer] -- staged install buffer bytes
    stickyLoss,  \* BOOLEAN -- sh->sticky_data_loss
    destroyedOk, \* BOOLEAN -- tier_arena_destroy_checked() returned 0
    appState,    \* [Apps -> {"running", "wait_write_miss"}]
    appPage,     \* [Apps -> Pages]
    errsLeft     \* 0..MaxErrors

vars == <<pageState, mapped, wpArmed, ghostFlag, truth, ramVal, ssdVal, ioBufVal,
          stickyLoss, destroyedOk, appState, appPage, errsLeft>>

WakeApp(p) ==
    [a \in Apps |-> IF appState[a] = "wait_write_miss" /\ appPage[a] = p
                    THEN "running" ELSE appState[a]]

Init ==
    /\ pageState = [p \in Pages |-> "on_ssd"]
    /\ mapped = [p \in Pages |-> "none"]
    /\ wpArmed = [p \in Pages |-> FALSE]
    /\ ghostFlag = [p \in Pages |-> FALSE]
    /\ truth = [p \in Pages |-> 0]
    /\ ramVal = [p \in Pages |-> 0]
    /\ ssdVal = [p \in Pages |-> 0]
    /\ ioBufVal = [p \in Pages |-> 0]
    /\ stickyLoss = FALSE
    /\ destroyedOk = FALSE
    /\ appState = [a \in Apps |-> "running"]
    /\ appPage = [a \in Apps |-> CHOOSE p \in Pages : TRUE]
    /\ errsLeft = MaxErrors

\* App thread faults on unmapped subpage 0 intending to write.
AppWriteMissSubpage0(a, p) ==
    /\ ~destroyedOk
    /\ appState[a] = "running"
    /\ mapped[p] = "none"
    /\ appState' = [appState EXCEPT ![a] = "wait_write_miss"]
    /\ appPage' = [appPage EXCEPT ![a] = p]
    /\ UNCHANGED <<pageState, mapped, wpArmed, ghostFlag, truth, ramVal, ssdVal, ioBufVal,
                   stickyLoss, destroyedOk, errsLeft>>

\* Manager stages SSD bytes into iobuf for install.
ManagerFetchComplete(p) ==
    /\ ~destroyedOk
    /\ pageState[p] = "on_ssd"
    /\ \E a \in Apps : appState[a] = "wait_write_miss" /\ appPage[a] = p
    /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
    /\ ioBufVal' = [ioBufVal EXCEPT ![p] = ssdVal[p]]
    /\ UNCHANGED <<mapped, wpArmed, ghostFlag, truth, ramVal, ssdVal,
                   stickyLoss, destroyedOk, appState, appPage, errsLeft>>

\* Normal clean install (succeeds cleanly, mapped writable).
ManagerInstallOk(p) ==
    /\ ~destroyedOk
    /\ pageState[p] = "ready_install"
    /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
    /\ mapped' = [mapped EXCEPT ![p] = "full"]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
    /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
    /\ ramVal' = [ramVal EXCEPT ![p] = ioBufVal[p]]
    /\ appState' = WakeApp(p)
    /\ UNCHANGED <<truth, ssdVal, ioBufVal, stickyLoss, destroyedOk, appPage, errsLeft>>

\* Partial install failure (forward UFFDIO_MOVE + rb_failed with need_save=0, OR
\* uffd_copy_range with arm_wp=0 on write miss) + unmap_range_verified failure!
\* Subpage 0 is already installed WRITABLE in user VMA; subpages 1..15 are pte_none.
ManagerInstallPartialUnmapFail(p) ==
    /\ ~destroyedOk
    /\ pageState[p] = "ready_install"
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ pageState' = [pageState EXCEPT ![p] = "l1_res"]
    /\ mapped' = [mapped EXCEPT ![p] = "ghost"]
    /\ ghostFlag' = [ghostFlag EXCEPT ![p] = TRUE]
    /\ ramVal' = [ramVal EXCEPT ![p] = ioBufVal[p]]
    \* Current tier_arena.c (EnforceGhostWP = FALSE) leaves wpArmed[p] = FALSE!
    \* Fix (EnforceGhostWP = TRUE) arms UFFDIO_WRITEPROTECT before waking any thread!
    /\ wpArmed' = [wpArmed EXCEPT ![p] = IF EnforceGhostWP THEN TRUE ELSE FALSE]
    /\ appState' = WakeApp(p)
    /\ UNCHANGED <<truth, ssdVal, ioBufVal, stickyLoss, destroyedOk, appPage>>

\* Hardware MMU rule: ANY running app thread writing to subpage 0 succeeds WITHOUT
\* a UFFD trap whenever subpage 0 is mapped ("full" OR "ghost") AND ~wpArmed[p]!
AppWriteMappedSubpage0(a, p) ==
    /\ ~destroyedOk
    /\ appState[a] = "running"
    /\ mapped[p] \in {"full", "ghost"}
    /\ ~wpArmed[p]
    /\ truth[p] < MaxVer
    /\ truth' = [truth EXCEPT ![p] = truth[p] + 1]
    /\ ramVal' = [ramVal EXCEPT ![p] = truth[p] + 1]
    /\ UNCHANGED <<pageState, mapped, wpArmed, ghostFlag, ssdVal, ioBufVal,
                   stickyLoss, destroyedOk, appState, appPage, errsLeft>>

\* App write to a WP-armed ghost triggers handle_wp_move / handle_wp_copy:
\* unmaps ghost cleanly back to on_ssd so app retries via clean missing fault (zero loss!).
AppWriteTrapsOnWpGhost(a, p) ==
    /\ ~destroyedOk
    /\ appState[a] = "running"
    /\ mapped[p] = "ghost"
    /\ wpArmed[p]
    /\ ghostFlag[p]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ mapped' = [mapped EXCEPT ![p] = "none"]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
    /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
    /\ ramVal' = [ramVal EXCEPT ![p] = 0]
    /\ UNCHANGED <<truth, ssdVal, ioBufVal, stickyLoss, destroyedOk, appState, appPage, errsLeft>>

\* Normal eviction of full resident page diffs/flushes dirty ramVal to SSD.
ManagerEvictFullPage(p) ==
    /\ ~destroyedOk
    /\ pageState[p] = "l1_res"
    /\ mapped[p] = "full"
    /\ ~ghostFlag[p]
    /\ ssdVal' = [ssdVal EXCEPT ![p] = ramVal[p]]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ mapped' = [mapped EXCEPT ![p] = "none"]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
    /\ ramVal' = [ramVal EXCEPT ![p] = 0]
    /\ UNCHANGED <<ghostFlag, truth, ioBufVal, stickyLoss, destroyedOk, appState, appPage, errsLeft>>

\* tier_arena.c:1813 / 2740 / 3400: Evicting or demand-clearing a FL_GHOST_MAPPED page
\* calls unmap_range_verified() and transitions straight to PG_ON_SSD (evictions_clean++)
\* WITHOUT diffing or writing ramVal[p] to SSD!
ManagerEvictOrClearGhost(p) ==
    /\ ~destroyedOk
    /\ pageState[p] = "l1_res"
    /\ ghostFlag[p]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ mapped' = [mapped EXCEPT ![p] = "none"]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
    /\ ghostFlag' = [ghostFlag EXCEPT ![p] = FALSE]
    /\ ramVal' = [ramVal EXCEPT ![p] = 0]
    /\ UNCHANGED <<truth, ssdVal, ioBufVal, stickyLoss, destroyedOk, appState, appPage, errsLeft>>

\* Quiesced tier_arena_destroy_checked(unlink_on_close=0) returns 0 once all pages are PG_ON_SSD.
ManagerDestroyCheckedOk ==
    /\ ~destroyedOk
    /\ \A a \in Apps : appState[a] = "running"
    /\ \A p \in Pages : pageState[p] = "on_ssd" /\ ~ghostFlag[p]
    /\ ~stickyLoss
    /\ destroyedOk' = TRUE
    /\ UNCHANGED <<pageState, mapped, wpArmed, ghostFlag, truth, ramVal, ssdVal, ioBufVal,
                   stickyLoss, appState, appPage, errsLeft>>

Done ==
    /\ destroyedOk
    /\ UNCHANGED vars

Next ==
    \/ \E a \in Apps, p \in Pages : AppWriteMissSubpage0(a, p)
    \/ \E p \in Pages : ManagerFetchComplete(p)
    \/ \E p \in Pages : ManagerInstallOk(p)
    \/ \E p \in Pages : ManagerInstallPartialUnmapFail(p)
    \/ \E a \in Apps, p \in Pages : AppWriteMappedSubpage0(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteTrapsOnWpGhost(a, p)
    \/ \E p \in Pages : ManagerEvictFullPage(p)
    \/ \E p \in Pages : ManagerEvictOrClearGhost(p)
    \/ ManagerDestroyCheckedOk
    \/ Done

\* Invariants
GhostMustBeWriteProtected ==
    \A p \in Pages : (mapped[p] = "ghost") => wpArmed[p]

NoSilentDataCorruption ==
    (~stickyLoss) => (\A p \in Pages : pageState[p] = "on_ssd" => ssdVal[p] = truth[p])

CleanDestroyNeverLosesWrites ==
    destroyedOk => (\A p \in Pages : ssdVal[p] = truth[p])
====
