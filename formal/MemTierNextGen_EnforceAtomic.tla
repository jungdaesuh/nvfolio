---- MODULE MemTierNextGen_EnforceAtomic ----
EXTENDS Naturals, FiniteSets

\* Canonical Next-Generation Formal Protocol Specification for /data/code/infra/memtier (v2)
\* Supersedes the 1-page, 0-error v1 MemTierProtocol.tla (1,067 states).
\*
\* Models and verifies ALL Wave 1A protocol mechanisms & fixed counterexamples:
\*  1. Multi-page (Pages = {1, 2}) with hard DramBudget enforcement (CE-3)
\*  2. Bounded bounce-buffer pool (PoolSize, WbReserve, ReadSlotCap) + exact conservation (I-8, I-9)
\*  3. Full real C state space: on_ssd, fetching, staged_ready, ready_install,
\*     resident_clean, resident_dirty, cleaning (proactive PG_CLEANING), evicting_dirty
\*  4. Write-intent direct-dirty install (UFFD_PAGEFAULT_FLAG_WRITE -> PG_RESIDENT_DIRTY, wpArmed=FALSE)
\*  5. Manager-local flags ONLY (demandWaiter, isSentinel, inStagedList, inInstallList;
\*     NO cheating global kernel waitqueue oracle inside IoReadComplete / DropStaged!)
\*  6. Realistic I/O read errors, I/O write errors, and madvise(MADV_DONTNEED) failures
\*     with FIXED recovery (PG_EVICTING_DIRTY -> PG_RESIDENT_CLEAN on madvise fail, CE-1!)
\*  7. Single-threaded UFFD-atomicity of enforce_dram_budget() (~EnforcingBudget, I-17 / CE-13)

CONSTANTS
    Pages,       \* e.g. {1, 2}
    Apps,        \* e.g. {"a1"} (liveness) or {"a1", "a2"} (2-app symmetric safety)
    DramBudget,  \* e.g. 1
    PoolSize,    \* e.g. 3
    WbReserve,   \* e.g. 1
    MaxVer,      \* e.g. 1
    MaxErrors    \* e.g. 1 (bounded transient I/O + madvise error budget)

ReadSlotCap == PoolSize - WbReserve

VARIABLES
    pageState,      \* [Pages -> {"on_ssd","fetching","staged_ready","ready_install","resident_clean","resident_dirty","cleaning","evicting_dirty"}]
    mapped,         \* [Pages -> BOOLEAN]
    wpArmed,        \* [Pages -> BOOLEAN]
    truth,          \* [Pages -> 0..MaxVer]
    ramVal,         \* [Pages -> 0..MaxVer]
    ssdVal,         \* [Pages -> 0..MaxVer]
    rdBufVal,       \* [Pages -> 0..MaxVer]
    wbBufVal,       \* [Pages -> 0..MaxVer]
    rdInFlight,     \* [Pages -> BOOLEAN]
    wbInFlight,     \* [Pages -> BOOLEAN]
    rdSlotHeld,     \* [Pages -> BOOLEAN]
    wbSlotHeld,     \* [Pages -> BOOLEAN]
    demandWaiter,   \* [Pages -> BOOLEAN]
    isSentinel,     \* [Pages -> BOOLEAN]
    inStagedList,   \* [Pages -> BOOLEAN]
    inInstallList,  \* [Pages -> BOOLEAN]
    freeBufs,       \* 0..PoolSize
    appState,       \* [Apps -> {"running", "wait_missing", "wait_wp"}]
    appPage,        \* [Apps -> Pages]
    missingEvt,     \* SUBSET (Apps \X Pages)
    wpEvt,          \* SUBSET (Apps \X Pages)
    errsLeft,       \* 0..MaxErrors
    lastReadOk      \* BOOLEAN

vars == <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
          rdInFlight, wbInFlight, rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel,
          inStagedList, inInstallList, freeBufs, appState, appPage, missingEvt,
          wpEvt, errsLeft, lastReadOk>>

CountWhere(P(_)) == Cardinality({p \in Pages : P(p)})

ResidentStates == {"resident_clean", "resident_dirty", "cleaning", "evicting_dirty"}
ResidentCount == CountWhere(LAMBDA p : pageState[p] \in ResidentStates)
FetchingCount == CountWhere(LAMBDA p : pageState[p] = "fetching")
StagedCount   == CountWhere(LAMBDA p : inStagedList[p])
InstallCount  == CountWhere(LAMBDA p : inInstallList[p])
DirtyEvCount  == CountWhere(LAMBDA p : wbInFlight[p])
ReadSlotsUsed == FetchingCount + StagedCount + InstallCount

\* Single-threaded manager_loop runs enforce_dram_budget() without polling uffd whenever
\* a ready_install page needs a DRAM frame (Invariant I-17; prevents CE-13 starvation).
EnforcingBudget ==
    /\ ResidentCount >= DramBudget
    /\ \E p \in Pages : pageState[p] = "ready_install"

WakeMissing(p) ==
    [a \in Apps |-> IF appState[a] = "wait_missing" /\ appPage[a] = p THEN "running" ELSE appState[a]]

WakeWp(p) ==
    [a \in Apps |-> IF appState[a] = "wait_wp" /\ appPage[a] = p THEN "running" ELSE appState[a]]

WakeAll(p) ==
    [a \in Apps |-> IF appState[a] # "running" /\ appPage[a] = p THEN "running" ELSE appState[a]]

Init ==
    /\ pageState = [p \in Pages |-> "on_ssd"]
    /\ mapped = [p \in Pages |-> FALSE]
    /\ wpArmed = [p \in Pages |-> FALSE]
    /\ truth = [p \in Pages |-> 0]
    /\ ramVal = [p \in Pages |-> 0]
    /\ ssdVal = [p \in Pages |-> 0]
    /\ rdBufVal = [p \in Pages |-> 0]
    /\ wbBufVal = [p \in Pages |-> 0]
    /\ rdInFlight = [p \in Pages |-> FALSE]
    /\ wbInFlight = [p \in Pages |-> FALSE]
    /\ rdSlotHeld = [p \in Pages |-> FALSE]
    /\ wbSlotHeld = [p \in Pages |-> FALSE]
    /\ demandWaiter = [p \in Pages |-> FALSE]
    /\ isSentinel = [p \in Pages |-> FALSE]
    /\ inStagedList = [p \in Pages |-> FALSE]
    /\ inInstallList = [p \in Pages |-> FALSE]
    /\ freeBufs = PoolSize
    /\ appState = [a \in Apps |-> "running"]
    /\ appPage = [a \in Apps |-> CHOOSE p \in Pages : TRUE]
    /\ missingEvt = {}
    /\ wpEvt = {}
    /\ errsLeft = MaxErrors
    /\ lastReadOk = TRUE

\* --- Application actions ---

AppReadHit(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = TRUE
    /\ lastReadOk' = (lastReadOk /\ (ramVal[p] = truth[p]))
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   rdInFlight, wbInFlight, rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel,
                   inStagedList, inInstallList, freeBufs, appState, appPage, missingEvt,
                   wpEvt, errsLeft>>

AppReadOrWriteMiss(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = FALSE
    /\ appState' = [appState EXCEPT ![a] = "wait_missing"]
    /\ appPage' = [appPage EXCEPT ![a] = p]
    /\ missingEvt' = missingEvt \cup {<<a, p>>}
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   rdInFlight, wbInFlight, rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel,
                   inStagedList, inInstallList, freeBufs, wpEvt, errsLeft, lastReadOk>>

AppWriteHit(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = TRUE
    /\ wpArmed[p] = FALSE
    /\ truth[p] < MaxVer
    /\ truth' = [truth EXCEPT ![p] = truth[p] + 1]
    /\ ramVal' = [ramVal EXCEPT ![p] = truth[p] + 1]
    /\ UNCHANGED <<pageState, mapped, wpArmed, ssdVal, rdBufVal, wbBufVal,
                   rdInFlight, wbInFlight, rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel,
                   inStagedList, inInstallList, freeBufs, appState, appPage, missingEvt,
                   wpEvt, errsLeft, lastReadOk>>

AppWriteWpFault(a, p) ==
    /\ appState[a] = "running"
    /\ mapped[p] = TRUE
    /\ wpArmed[p] = TRUE
    /\ truth[p] < MaxVer
    /\ appState' = [appState EXCEPT ![a] = "wait_wp"]
    /\ appPage' = [appPage EXCEPT ![a] = p]
    /\ wpEvt' = wpEvt \cup {<<a, p>>}
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   rdInFlight, wbInFlight, rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel,
                   inStagedList, inInstallList, freeBufs, missingEvt, errsLeft, lastReadOk>>

\* --- Manager actions ---

ManagerStartPrefetch(p, sentinel) ==
    /\ ~EnforcingBudget
    /\ pageState[p] = "on_ssd"
    /\ wbInFlight[p] = FALSE
    /\ ReadSlotsUsed < ReadSlotCap
    /\ freeBufs > 0
    /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = TRUE]
    /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = TRUE]
    /\ rdBufVal' = [rdBufVal EXCEPT ![p] = ssdVal[p]]
    /\ demandWaiter' = [demandWaiter EXCEPT ![p] = FALSE]
    /\ isSentinel' = [isSentinel EXCEPT ![p] = sentinel]
    /\ freeBufs' = freeBufs - 1
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, ssdVal, wbBufVal, wbInFlight, wbSlotHeld,
                   inStagedList, inInstallList, appState, appPage, missingEvt, wpEvt,
                   errsLeft, lastReadOk>>

\* handle_missing_fault: supports both clean-WP install and direct-dirty write-intent install!
ManagerHandleMissing(a, p, directDirty) ==
    /\ ~EnforcingBudget
    /\ <<a, p>> \in missingEvt
    /\ \/ /\ pageState[p] = "on_ssd"
          /\ ReadSlotsUsed < ReadSlotCap
          /\ freeBufs > 0
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ pageState' = [pageState EXCEPT ![p] = "fetching"]
          /\ rdInFlight' = [rdInFlight EXCEPT ![p] = TRUE]
          /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = TRUE]
          /\ rdBufVal' = [rdBufVal EXCEPT ![p] = ssdVal[p]]
          /\ demandWaiter' = [demandWaiter EXCEPT ![p] = TRUE]
          /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
          /\ freeBufs' = freeBufs - 1
          /\ UNCHANGED <<mapped, wpArmed, ramVal, inStagedList, inInstallList, appState>>
       \/ /\ pageState[p] = "fetching"
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ demandWaiter' = [demandWaiter EXCEPT ![p] = TRUE]
          /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
          /\ UNCHANGED <<pageState, mapped, wpArmed, ramVal, rdInFlight, rdSlotHeld, rdBufVal,
                         inStagedList, inInstallList, freeBufs, appState>>
       \/ /\ pageState[p] = "staged_ready"
          /\ ResidentCount < DramBudget
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ pageState' = [pageState EXCEPT ![p] = IF directDirty THEN "resident_dirty" ELSE "resident_clean"]
          /\ mapped' = [mapped EXCEPT ![p] = TRUE]
          /\ wpArmed' = [wpArmed EXCEPT ![p] = ~directDirty]
          /\ ramVal' = [ramVal EXCEPT ![p] = rdBufVal[p]]
          /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = FALSE]
          /\ inStagedList' = [inStagedList EXCEPT ![p] = FALSE]
          /\ demandWaiter' = [demandWaiter EXCEPT ![p] = FALSE]
          /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
          /\ freeBufs' = freeBufs + 1
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<rdInFlight, rdBufVal, inInstallList>>
       \/ /\ pageState[p] = "ready_install"
          /\ ResidentCount < DramBudget
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ pageState' = [pageState EXCEPT ![p] = IF directDirty THEN "resident_dirty" ELSE "resident_clean"]
          /\ mapped' = [mapped EXCEPT ![p] = TRUE]
          /\ wpArmed' = [wpArmed EXCEPT ![p] = ~directDirty]
          /\ ramVal' = [ramVal EXCEPT ![p] = rdBufVal[p]]
          /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = FALSE]
          /\ inInstallList' = [inInstallList EXCEPT ![p] = FALSE]
          /\ demandWaiter' = [demandWaiter EXCEPT ![p] = FALSE]
          /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
          /\ freeBufs' = freeBufs + 1
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<rdInFlight, rdBufVal, inStagedList>>
       \/ /\ pageState[p] \in ResidentStates
          /\ missingEvt' = missingEvt \ {<<a, p>>}
          /\ appState' = WakeMissing(p)
          /\ UNCHANGED <<pageState, mapped, wpArmed, ramVal, rdInFlight, rdSlotHeld, rdBufVal,
                         demandWaiter, isSentinel, inStagedList, inInstallList, freeBufs>>
    /\ UNCHANGED <<truth, ssdVal, wbBufVal, wbInFlight, wbSlotHeld, appPage, wpEvt, errsLeft, lastReadOk>>

IoReadCompleteOk(p) ==
    /\ rdInFlight[p] = TRUE
    /\ pageState[p] = "fetching"
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = FALSE]
    /\ IF demandWaiter[p] \/ ~isSentinel[p]
       THEN /\ pageState' = [pageState EXCEPT ![p] = "ready_install"]
            /\ inInstallList' = [inInstallList EXCEPT ![p] = TRUE]
            /\ UNCHANGED inStagedList
       ELSE /\ pageState' = [pageState EXCEPT ![p] = "staged_ready"]
            /\ inStagedList' = [inStagedList EXCEPT ![p] = TRUE]
            /\ UNCHANGED inInstallList
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal, wbInFlight,
                   rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel, freeBufs, appState,
                   appPage, missingEvt, wpEvt, errsLeft, lastReadOk>>

IoReadCompleteErr(p) ==
    /\ rdInFlight[p] = TRUE
    /\ pageState[p] = "fetching"
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ rdInFlight' = [rdInFlight EXCEPT ![p] = FALSE]
    /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = FALSE]
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ demandWaiter' = [demandWaiter EXCEPT ![p] = FALSE]
    /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ appState' = WakeAll(p)
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal, wbInFlight,
                   wbSlotHeld, inStagedList, inInstallList, appPage, missingEvt, wpEvt, lastReadOk>>

\* process_ready_installs: supports clean-WP or direct-dirty install, strictly gated by ResidentCount < DramBudget
ManagerProcessReadyInstall(p, directDirty) ==
    /\ pageState[p] = "ready_install"
    /\ inInstallList[p] = TRUE
    /\ ResidentCount < DramBudget
    /\ pageState' = [pageState EXCEPT ![p] = IF directDirty THEN "resident_dirty" ELSE "resident_clean"]
    /\ mapped' = [mapped EXCEPT ![p] = TRUE]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = ~directDirty]
    /\ ramVal' = [ramVal EXCEPT ![p] = rdBufVal[p]]
    /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = FALSE]
    /\ inInstallList' = [inInstallList EXCEPT ![p] = FALSE]
    /\ demandWaiter' = [demandWaiter EXCEPT ![p] = FALSE]
    /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ appState' = WakeMissing(p)
    /\ UNCHANGED <<truth, ssdVal, rdBufVal, wbBufVal, rdInFlight, wbInFlight, wbSlotHeld,
                   inStagedList, appPage, missingEvt, wpEvt, errsLeft, lastReadOk>>

ManagerDropStaged(p) ==
    /\ pageState[p] = "staged_ready"
    /\ inStagedList[p] = TRUE
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ rdSlotHeld' = [rdSlotHeld EXCEPT ![p] = FALSE]
    /\ inStagedList' = [inStagedList EXCEPT ![p] = FALSE]
    /\ isSentinel' = [isSentinel EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal, rdInFlight,
                   wbInFlight, wbSlotHeld, demandWaiter, inInstallList, appState, appPage,
                   missingEvt, wpEvt, errsLeft, lastReadOk>>

\* handle_wp_fault: cancels cleaning or evicting_dirty back to resident_dirty (keeping wbInFlight=TRUE!)
ManagerHandleWp(a, p) ==
    /\ ~EnforcingBudget
    /\ <<a, p>> \in wpEvt
    /\ wpEvt' = wpEvt \ {<<a, p>>}
    /\ \/ /\ pageState[p] \in ResidentStates
          /\ pageState' = [pageState EXCEPT ![p] = "resident_dirty"]
          /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
          /\ appState' = WakeWp(p)
       \/ /\ pageState[p] \in {"on_ssd", "fetching", "staged_ready", "ready_install"}
          /\ appState' = WakeAll(p)
          /\ UNCHANGED <<pageState, wpArmed>>
    /\ UNCHANGED <<mapped, truth, ramVal, ssdVal, rdBufVal, wbBufVal, rdInFlight, wbInFlight,
                   rdSlotHeld, wbSlotHeld, demandWaiter, isSentinel, inStagedList, inInstallList,
                   freeBufs, appPage, missingEvt, errsLeft, lastReadOk>>

ManagerEvictClean(p) ==
    /\ pageState[p] = "resident_clean"
    /\ wbInFlight[p] = FALSE
    /\ mapped[p] = TRUE
    /\ wpArmed[p] = TRUE
    /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
    /\ mapped' = [mapped EXCEPT ![p] = FALSE]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
    /\ ramVal' = [ramVal EXCEPT ![p] = 0]
    /\ UNCHANGED <<truth, ssdVal, rdBufVal, wbBufVal, rdInFlight, wbInFlight, rdSlotHeld,
                   wbSlotHeld, demandWaiter, isSentinel, inStagedList, inInstallList,
                   freeBufs, appState, appPage, missingEvt, wpEvt, errsLeft, lastReadOk>>

\* Proactive PG_CLEANING (Nomad-style clean-shadow writeback: keeps page mapped on completion!)
ManagerStartClean(p) ==
    /\ ~EnforcingBudget
    /\ pageState[p] = "resident_dirty"
    /\ wbInFlight[p] = FALSE
    /\ freeBufs > 0
    /\ pageState' = [pageState EXCEPT ![p] = "cleaning"]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = TRUE]
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
    /\ wbSlotHeld' = [wbSlotHeld EXCEPT ![p] = TRUE]
    /\ wbBufVal' = [wbBufVal EXCEPT ![p] = ramVal[p]]
    /\ freeBufs' = freeBufs - 1
    /\ UNCHANGED <<mapped, truth, ramVal, ssdVal, rdBufVal, rdInFlight, rdSlotHeld,
                   demandWaiter, isSentinel, inStagedList, inInstallList, appState, appPage,
                   missingEvt, wpEvt, errsLeft, lastReadOk>>

ManagerStartEvictDirty(p) ==
    /\ pageState[p] = "resident_dirty"
    /\ wbInFlight[p] = FALSE
    /\ freeBufs > 0
    /\ pageState' = [pageState EXCEPT ![p] = "evicting_dirty"]
    /\ wpArmed' = [wpArmed EXCEPT ![p] = TRUE]
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = TRUE]
    /\ wbSlotHeld' = [wbSlotHeld EXCEPT ![p] = TRUE]
    /\ wbBufVal' = [wbBufVal EXCEPT ![p] = ramVal[p]]
    /\ freeBufs' = freeBufs - 1
    /\ UNCHANGED <<mapped, truth, ramVal, ssdVal, rdBufVal, rdInFlight, rdSlotHeld,
                   demandWaiter, isSentinel, inStagedList, inInstallList, appState, appPage,
                   missingEvt, wpEvt, errsLeft, lastReadOk>>

\* drain_cqes write completion: handles evicting_dirty -> on_ssd, cleaning -> resident_clean, and cancelled -> unchanged!
IoWriteCompleteOk(p) ==
    /\ wbInFlight[p] = TRUE
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ wbSlotHeld' = [wbSlotHeld EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ ssdVal' = [ssdVal EXCEPT ![p] = wbBufVal[p]]
    /\ IF pageState[p] = "evicting_dirty"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "on_ssd"]
            /\ mapped' = [mapped EXCEPT ![p] = FALSE]
            /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
            /\ ramVal' = [ramVal EXCEPT ![p] = 0]
       ELSE IF pageState[p] = "cleaning"
       THEN /\ pageState' = [pageState EXCEPT ![p] = "resident_clean"]
            /\ UNCHANGED <<mapped, wpArmed, ramVal>>
       ELSE UNCHANGED <<pageState, mapped, wpArmed, ramVal>>
    /\ UNCHANGED <<truth, rdBufVal, wbBufVal, rdInFlight, rdSlotHeld, demandWaiter, isSentinel,
                   inStagedList, inInstallList, appState, appPage, missingEvt, wpEvt,
                   errsLeft, lastReadOk>>

\* FIXED CE-1: write succeeds, madvise fails -> MUST transition evicting_dirty -> resident_clean!
IoWriteCompleteMadviseFail_FIXED(p) ==
    /\ wbInFlight[p] = TRUE
    /\ pageState[p] = "evicting_dirty"
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ wbSlotHeld' = [wbSlotHeld EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ ssdVal' = [ssdVal EXCEPT ![p] = wbBufVal[p]]
    /\ pageState' = [pageState EXCEPT ![p] = "resident_clean"]
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, rdBufVal, wbBufVal, rdInFlight, rdSlotHeld,
                   demandWaiter, isSentinel, inStagedList, inInstallList, appState, appPage,
                   missingEvt, wpEvt, lastReadOk>>

\* drain_cqes write error: rollback evicting_dirty or cleaning -> resident_dirty + disarm WP + wake WP waiters
IoWriteCompleteErr(p) ==
    /\ wbInFlight[p] = TRUE
    /\ errsLeft > 0
    /\ errsLeft' = errsLeft - 1
    /\ wbInFlight' = [wbInFlight EXCEPT ![p] = FALSE]
    /\ wbSlotHeld' = [wbSlotHeld EXCEPT ![p] = FALSE]
    /\ freeBufs' = freeBufs + 1
    /\ IF pageState[p] \in {"evicting_dirty", "cleaning"}
       THEN /\ pageState' = [pageState EXCEPT ![p] = "resident_dirty"]
            /\ wpArmed' = [wpArmed EXCEPT ![p] = FALSE]
            /\ appState' = WakeWp(p)
       ELSE UNCHANGED <<pageState, wpArmed, appState>>
    /\ UNCHANGED <<mapped, truth, ramVal, ssdVal, rdBufVal, wbBufVal, rdInFlight, rdSlotHeld,
                   demandWaiter, isSentinel, inStagedList, inInstallList, appPage,
                   missingEvt, wpEvt, lastReadOk>>

Next ==
    \/ \E a \in Apps, p \in Pages : AppReadHit(a, p)
    \/ \E a \in Apps, p \in Pages : AppReadOrWriteMiss(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteHit(a, p)
    \/ \E a \in Apps, p \in Pages : AppWriteWpFault(a, p)
    \/ \E p \in Pages, s \in {TRUE, FALSE} : ManagerStartPrefetch(p, s)
    \/ \E a \in Apps, p \in Pages, d \in {TRUE, FALSE} : ManagerHandleMissing(a, p, d)
    \/ \E p \in Pages : IoReadCompleteOk(p)
    \/ \E p \in Pages : IoReadCompleteErr(p)
    \/ \E p \in Pages, d \in {TRUE, FALSE} : ManagerProcessReadyInstall(p, d)
    \/ \E p \in Pages : ManagerDropStaged(p)
    \/ \E a \in Apps, p \in Pages : ManagerHandleWp(a, p)
    \/ \E p \in Pages : ManagerEvictClean(p)
    \/ \E p \in Pages : ManagerStartClean(p)
    \/ \E p \in Pages : ManagerStartEvictDirty(p)
    \/ \E p \in Pages : IoWriteCompleteOk(p)
    \/ \E p \in Pages : IoWriteCompleteMadviseFail_FIXED(p)
    \/ \E p \in Pages : IoWriteCompleteErr(p)

Fairness ==
    /\ \A a \in Apps, p \in Pages : SF_vars(\E d \in {TRUE, FALSE} : ManagerHandleMissing(a, p, d))
    /\ \A a \in Apps, p \in Pages : SF_vars(ManagerHandleWp(a, p))
    /\ \A p \in Pages : WF_vars(IoReadCompleteOk(p))
    /\ \A p \in Pages : WF_vars(IoWriteCompleteOk(p))
    /\ \A p \in Pages : SF_vars(\E d \in {TRUE, FALSE} : ManagerProcessReadyInstall(p, d))
    /\ \A p \in Pages : WF_vars(ManagerEvictClean(p))
    /\ \A p \in Pages : WF_vars(ManagerStartEvictDirty(p))
    /\ \A p \in Pages : WF_vars(ManagerDropStaged(p))

Spec == Init /\ [][Next]_vars /\ Fairness

NoLostWrites ==
    \A p \in Pages :
        /\ (pageState[p] = "on_ssd"         => (ssdVal[p] = truth[p] /\ mapped[p] = FALSE /\ wpArmed[p] = FALSE))
        /\ (pageState[p] = "fetching"       => (rdBufVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ mapped[p] = FALSE))
        /\ (pageState[p] = "staged_ready"   => (rdBufVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ mapped[p] = FALSE))
        /\ (pageState[p] = "ready_install"  => (rdBufVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ mapped[p] = FALSE))
        /\ (pageState[p] = "resident_clean" => (ramVal[p] = truth[p] /\ ssdVal[p] = truth[p] /\ mapped[p] = TRUE /\ wpArmed[p] = TRUE))
        /\ (pageState[p] = "resident_dirty" => (ramVal[p] = truth[p] /\ mapped[p] = TRUE /\ wpArmed[p] = FALSE))
        /\ (pageState[p] = "cleaning"       => (ramVal[p] = truth[p] /\ wbBufVal[p] = truth[p] /\ mapped[p] = TRUE /\ wpArmed[p] = TRUE))
        /\ (pageState[p] = "evicting_dirty" => (ramVal[p] = truth[p] /\ wbBufVal[p] = truth[p] /\ mapped[p] = TRUE /\ wpArmed[p] = TRUE))

ReadSeesLatest == lastReadOk = TRUE
DramBudgetHeld == ResidentCount <= DramBudget
BounceConservation == freeBufs + FetchingCount + StagedCount + InstallCount + DirtyEvCount = PoolSize
ReadCapHeld == ReadSlotsUsed <= ReadSlotCap
ListBijections ==
    \A p \in Pages :
        /\ (inStagedList[p]  <=> pageState[p] = "staged_ready")
        /\ (inInstallList[p] <=> pageState[p] = "ready_install")
        /\ ~(inStagedList[p] /\ inInstallList[p])
SlotBijections ==
    \A p \in Pages :
        /\ (rdSlotHeld[p] <=> pageState[p] \in {"fetching", "staged_ready", "ready_install"})
        /\ (wbSlotHeld[p] <=> wbInFlight[p])
        /\ (rdInFlight[p] <=> pageState[p] = "fetching")
WbStateCoherence ==
    \A p \in Pages :
        /\ (pageState[p] \in {"evicting_dirty", "cleaning"} => wbInFlight[p] = TRUE)
        /\ (wbInFlight[p] = TRUE => pageState[p] \in {"evicting_dirty", "cleaning", "resident_dirty"})
SentinelCoherence ==
    \A p \in Pages :
        /\ (pageState[p] = "staged_ready" => (isSentinel[p] = TRUE /\ demandWaiter[p] = FALSE))
        /\ (pageState[p] = "ready_install" => isSentinel[p] = FALSE)
NoStarvation == \A a \in Apps : (appState[a] # "running") ~> (appState[a] = "running")
====
