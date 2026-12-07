---- MODULE MemTierProtocol ----
\* [SUPERSEDED — v1 LEGACY BASELINE (1 page, 6 states, infinite pool, 0 errors, 1,067 states)]
\* Superseded by MemTierNextGen_EnforceAtomic.tla (v2 multi-page, bounded bounce pool,
\* PG_CLEANING + direct-dirty install + error recovery + anti-vacuity regressions).
\* Retained for backwards reference; run ./verify_formal.sh for the canonical TLC gate.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Apps,       \* Symmetric application threads, e.g. {"a1", "a2"}
    MaxVer      \* Small bound on write versions to keep state space finite

\* Realistic Linux userfaultfd semantics modeled explicitly:
\* - MADV_DONTNEED unmaps the PTE but does NOT wake threads sleeping in handle_userfault!
\* - Only UFFDIO_COPY (wakes MISSING waiters), UFFDIO_WRITEPROTECT(mode=0) (wakes WP waiters),
\*   and explicit UFFDIO_WAKE (wakes ALL waiters on that range) wake blocked threads!
\* - Because a thread can fault into UFFD right before MADV_DONTNEED runs, ManagerEvictClean
\*   and IoWriteComplete MUST either wake waiters via UFFDIO_WAKE or ManagerHandleWp must
\*   call UFFDIO_WAKE when receiving a WP event for an already-evicted page.

VARIABLES
    pageState,      \* "on_ssd" | "fetching" | "staged_ready" | "resident_clean" | "resident_dirty" | "evicting_dirty"
    mapped,         \* BOOLEAN: hardware PTE present in DRAM
    wpArmed,        \* BOOLEAN: hardware UFFD WP bit armed on PTE
    truth,          \* ground-truth logical version (0..MaxVer)
    ramVal,         \* bytes in DRAM (meaningful when mapped)
    ssdVal,         \* bytes persisted on NVMe SSD
    rdBufVal,       \* bytes in io_uring read staging buffer
    wbBufVal,       \* bytes in io_uring writeback buffer
    wbInFlight,     \* BOOLEAN: async NVMe writeback I/O still running
    rdInFlight,     \* BOOLEAN: async NVMe read I/O still running
    appState,       \* [Apps -> {"running", "wait_missing", "wait_wp"}]
    missingEvt,     \* SUBSET Apps: queued UFFD MISSING events not yet popped by manager
    wpEvt,          \* SUBSET Apps: queued UFFD WP events not yet popped by manager
    lastReadOk      \* BOOLEAN: every completed read saw exact truth

vars == <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
          wbInFlight, rdInFlight, appState, missingEvt, wpEvt, lastReadOk>>

Init ==
    /\ pageState = "on_ssd"
    /\ mapped = FALSE
    /\ wpArmed = FALSE
    /\ truth = 0
    /\ ramVal = 0
    /\ ssdVal = 0
    /\ rdBufVal = 0
    /\ wbBufVal = 0
    /\ wbInFlight = FALSE
    /\ rdInFlight = FALSE
    /\ appState = [a \in Apps |-> "running"]
    /\ missingEvt = {}
    /\ wpEvt = {}
    /\ lastReadOk = TRUE

\* --- Application actions (two symmetric threads) ---

AppReadHit(a) ==
    /\ appState[a] = "running"
    /\ mapped = TRUE
    /\ lastReadOk' = (lastReadOk /\ (ramVal = truth))
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   wbInFlight, rdInFlight, appState, missingEvt, wpEvt>>

AppReadMiss(a) ==
    /\ appState[a] = "running"
    /\ mapped = FALSE
    /\ appState' = [appState EXCEPT ![a] = "wait_missing"]
    /\ missingEvt' = missingEvt \cup {a}
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   wbInFlight, rdInFlight, wpEvt, lastReadOk>>

AppWriteHit(a) ==
    /\ appState[a] = "running"
    /\ mapped = TRUE
    /\ wpArmed = FALSE
    /\ truth < MaxVer
    /\ truth' = truth + 1
    /\ ramVal' = truth + 1
    /\ UNCHANGED <<pageState, mapped, wpArmed, ssdVal, rdBufVal, wbBufVal,
                   wbInFlight, rdInFlight, appState, missingEvt, wpEvt, lastReadOk>>

AppWriteMiss(a) ==
    /\ appState[a] = "running"
    /\ mapped = FALSE
    /\ truth < MaxVer
    /\ appState' = [appState EXCEPT ![a] = "wait_missing"]
    /\ missingEvt' = missingEvt \cup {a}
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   wbInFlight, rdInFlight, wpEvt, lastReadOk>>

AppWriteWpFault(a) ==
    /\ appState[a] = "running"
    /\ mapped = TRUE
    /\ wpArmed = TRUE
    /\ truth < MaxVer
    /\ appState' = [appState EXCEPT ![a] = "wait_wp"]
    /\ wpEvt' = wpEvt \cup {a}
    /\ UNCHANGED <<pageState, mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   wbInFlight, rdInFlight, missingEvt, lastReadOk>>

\* --- Manager event-loop & async io_uring actions ---

ManagerStartPrefetch ==
    /\ pageState = "on_ssd"
    /\ rdInFlight = FALSE
    /\ wbInFlight = FALSE
    /\ pageState' = "fetching"
    /\ rdInFlight' = TRUE
    /\ rdBufVal' = ssdVal
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, ssdVal, wbBufVal,
                   wbInFlight, appState, missingEvt, wpEvt, lastReadOk>>

ManagerHandleMissing(a) ==
    /\ a \in missingEvt
    /\ missingEvt' = missingEvt \ {a}
    /\ \/ /\ pageState = "on_ssd"
          /\ rdInFlight = FALSE
          /\ pageState' = "fetching"
          /\ rdInFlight' = TRUE
          /\ rdBufVal' = ssdVal
          /\ UNCHANGED <<mapped, wpArmed, ramVal, appState>>
       \/ /\ pageState = "fetching"
          /\ UNCHANGED <<pageState, mapped, wpArmed, ramVal, rdInFlight, rdBufVal, appState>>
       \/ /\ pageState = "staged_ready"
          /\ pageState' = "resident_clean"
          /\ mapped' = TRUE
          /\ wpArmed' = TRUE
          /\ ramVal' = rdBufVal
          /\ appState' = [x \in Apps |-> IF appState[x] = "wait_missing" THEN "running" ELSE appState[x]]
          /\ UNCHANGED <<rdInFlight, rdBufVal>>
       \/ \* Already mapped -> explicit UFFDIO_WAKE for stale duplicate MISSING fault
          /\ pageState \in {"resident_clean", "resident_dirty", "evicting_dirty"}
          /\ appState' = [x \in Apps |-> IF appState[x] = "wait_missing" THEN "running" ELSE appState[x]]
          /\ UNCHANGED <<pageState, mapped, wpArmed, ramVal, rdInFlight, rdBufVal>>
    /\ UNCHANGED <<truth, ssdVal, wbBufVal, wbInFlight, wpEvt, lastReadOk>>

IoReadComplete ==
    /\ rdInFlight = TRUE
    /\ pageState = "fetching"
    /\ rdInFlight' = FALSE
    /\ IF \E x \in Apps : appState[x] = "wait_missing"
       THEN /\ pageState' = "resident_clean"
            /\ mapped' = TRUE
            /\ wpArmed' = TRUE
            /\ ramVal' = rdBufVal
            /\ appState' = [x \in Apps |-> IF appState[x] = "wait_missing" THEN "running" ELSE appState[x]]
       ELSE /\ pageState' = "staged_ready"
            /\ UNCHANGED <<mapped, wpArmed, ramVal, appState>>
    /\ UNCHANGED <<truth, ssdVal, rdBufVal, wbBufVal, wbInFlight, missingEvt, wpEvt, lastReadOk>>

ManagerInstallStaged ==
    /\ pageState = "staged_ready"
    /\ pageState' = "resident_clean"
    /\ mapped' = TRUE
    /\ wpArmed' = TRUE
    /\ ramVal' = rdBufVal
    /\ appState' = [x \in Apps |-> IF appState[x] = "wait_missing" THEN "running" ELSE appState[x]]
    /\ UNCHANGED <<truth, ssdVal, rdBufVal, wbBufVal, wbInFlight, rdInFlight, missingEvt, wpEvt, lastReadOk>>

ManagerHandleWp(a) ==
    /\ a \in wpEvt
    /\ wpEvt' = wpEvt \ {a}
    /\ \/ /\ pageState \in {"resident_clean", "evicting_dirty"}
          /\ pageState' = "resident_dirty"
          /\ wpArmed' = FALSE
          /\ appState' = [x \in Apps |-> IF appState[x] = "wait_wp" THEN "running" ELSE appState[x]]
       \/ /\ pageState = "resident_dirty"
          /\ wpArmed' = FALSE
          /\ appState' = [x \in Apps |-> IF appState[x] = "wait_wp" THEN "running" ELSE appState[x]]
          /\ UNCHANGED pageState
       \/ \* Evicted before WP event popped -> explicit UFFDIO_WAKE! Waiter wakes and retries as MISSING
          /\ pageState \in {"on_ssd", "fetching", "staged_ready"}
          /\ appState' = [x \in Apps |-> IF appState[x] = "wait_wp" THEN "running" ELSE appState[x]]
          /\ UNCHANGED <<pageState, wpArmed>>
    /\ UNCHANGED <<mapped, truth, ramVal, ssdVal, rdBufVal, wbBufVal, wbInFlight, rdInFlight, missingEvt, lastReadOk>>

\* Realistic Linux MADV_DONTNEED: unmaps PTE, does NOT wake wait_wp threads!
\* Any wait_wp thread MUST be woken when ManagerHandleWp calls UFFDIO_WAKE (or explicit wake).
ManagerEvictClean ==
    /\ pageState = "resident_clean"
    /\ wbInFlight = FALSE
    /\ mapped = TRUE
    /\ wpArmed = TRUE
    /\ pageState' = "on_ssd"
    /\ mapped' = FALSE
    /\ wpArmed' = FALSE
    /\ ramVal' = 0
    /\ UNCHANGED <<truth, ssdVal, rdBufVal, wbBufVal, wbInFlight, rdInFlight, appState, missingEvt, wpEvt, lastReadOk>>

ManagerStartEvictDirty ==
    /\ pageState = "resident_dirty"
    /\ wbInFlight = FALSE
    /\ mapped = TRUE
    /\ pageState' = "evicting_dirty"
    /\ wpArmed' = TRUE
    /\ wbInFlight' = TRUE
    /\ wbBufVal' = ramVal
    /\ UNCHANGED <<mapped, truth, ramVal, ssdVal, rdBufVal, rdInFlight, appState, missingEvt, wpEvt, lastReadOk>>

\* Realistic Linux MADV_DONTNEED after writeback: does NOT wake wait_wp threads by itself!
IoWriteComplete ==
    /\ wbInFlight = TRUE
    /\ wbInFlight' = FALSE
    /\ ssdVal' = wbBufVal
    /\ IF pageState = "evicting_dirty"
       THEN /\ pageState' = "on_ssd"
            /\ mapped' = FALSE
            /\ wpArmed' = FALSE
            /\ ramVal' = 0
       ELSE UNCHANGED <<pageState, mapped, wpArmed, ramVal>>
    /\ UNCHANGED <<truth, rdBufVal, wbBufVal, rdInFlight, appState, missingEvt, wpEvt, lastReadOk>>

ManagerDropStaged ==
    /\ pageState = "staged_ready"
    /\ ~\E x \in Apps : appState[x] = "wait_missing"
    /\ pageState' = "on_ssd"
    /\ UNCHANGED <<mapped, wpArmed, truth, ramVal, ssdVal, rdBufVal, wbBufVal,
                   wbInFlight, rdInFlight, appState, missingEvt, wpEvt, lastReadOk>>

Next ==
    \/ \E a \in Apps : AppReadHit(a)
    \/ \E a \in Apps : AppReadMiss(a)
    \/ \E a \in Apps : AppWriteHit(a)
    \/ \E a \in Apps : AppWriteMiss(a)
    \/ \E a \in Apps : AppWriteWpFault(a)
    \/ ManagerStartPrefetch
    \/ \E a \in Apps : ManagerHandleMissing(a)
    \/ IoReadComplete
    \/ ManagerInstallStaged
    \/ \E a \in Apps : ManagerHandleWp(a)
    \/ ManagerEvictClean
    \/ ManagerStartEvictDirty
    \/ IoWriteComplete
    \/ ManagerDropStaged

Fairness ==
    /\ \A a \in Apps : WF_vars(ManagerHandleMissing(a))
    /\ \A a \in Apps : WF_vars(ManagerHandleWp(a))
    /\ WF_vars(IoReadComplete)
    /\ WF_vars(IoWriteComplete)

Spec == Init /\ [][Next]_vars /\ Fairness

NoLostWrites ==
    /\ (pageState = "on_ssd" => (ssdVal = truth /\ mapped = FALSE))
    /\ (pageState = "fetching" => (rdBufVal = truth /\ ssdVal = truth /\ mapped = FALSE))
    /\ (pageState = "staged_ready" => (rdBufVal = truth /\ ssdVal = truth /\ mapped = FALSE))
    /\ (pageState = "resident_clean" => (ramVal = truth /\ ssdVal = truth /\ mapped = TRUE /\ wpArmed = TRUE))
    /\ (pageState = "resident_dirty" => (ramVal = truth /\ mapped = TRUE /\ wpArmed = FALSE))
    /\ (pageState = "evicting_dirty" => (ramVal = truth /\ wbBufVal = truth /\ mapped = TRUE /\ wpArmed = TRUE))

ReadSeesLatest == lastReadOk = TRUE

NoStarvation == \A a \in Apps : (appState[a] # "running") ~> (appState[a] = "running")

====
