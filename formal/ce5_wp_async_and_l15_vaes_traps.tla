---- MODULE ce5_wp_async_and_l15_vaes_traps ----
EXTENDS Naturals, FiniteSets

\* Mechanically proves TWO subtle Wave 2 NoLostWrites traps:
\*  Trap A (WP_ASYNC + reverse UFFDIO_MOVE TOCTOU):
\*    Checking dirty status (PAGEMAP_SCAN) BEFORE reverse UFFDIO_MOVE lets a concurrent
\*    app store happen between PAGEMAP_SCAN and reverse UFFDIO_MOVE; because reverse MOVE
\*    wipes WP metadata, dropping the page as "clean" silently loses the write!
\*  Trap B (L1.5 Dirty Promotion + vaes_diff Baseline Overwrite):
\*    If a dirty page is evicted to L1.5 (ssdVal=0, l15Val=1, l15Dirty=TRUE), then promoted
\*    back to L1 and its vaes_diff baseline digest is recomputed from the promoted L1.5 bytes
\*    (baseDigest := 1) without preserving dirty-vs-SSD status, a subsequent read-only eviction
\*    sees ramVal == baseDigest (diff==0), skips NVMe writeback, and permanently loses write 1!

CONSTANTS Mode \* "wp_async_toctou" or "l15_vaes_bug"

VARIABLES
    loc,        \* "on_ssd" | "l1" | "l1_scanned_clean" | "l15"
    truth,      \* 0..1
    ramVal,     \* 0..1
    l15Val,     \* 0..1
    l15Dirty,   \* BOOLEAN
    ssdVal,     \* 0..1
    baseDigest  \* 0..1 (vaes_diff baseline digest recorded on L1 install)

vars == <<loc, truth, ramVal, l15Val, l15Dirty, ssdVal, baseDigest>>

Init ==
    /\ loc = "l1"
    /\ truth = 0
    /\ ramVal = 0
    /\ l15Val = 0
    /\ l15Dirty = FALSE
    /\ ssdVal = 0
    /\ baseDigest = 0

\* App writes in L1 (concurrent with manager)
AppWrite ==
    /\ loc \in {"l1", "l1_scanned_clean"}
    /\ truth = 0
    /\ truth' = 1
    /\ ramVal' = 1
    /\ UNCHANGED <<loc, l15Val, l15Dirty, ssdVal, baseDigest>>

\* --- Trap A: WP_ASYNC PAGEMAP_SCAN -> concurrent AppWrite -> reverse UFFDIO_MOVE drops as clean ---
ScanCleanPreMove ==
    /\ Mode = "wp_async_toctou"
    /\ loc = "l1"
    /\ ramVal = ssdVal
    /\ loc' = "l1_scanned_clean"
    /\ UNCHANGED <<truth, ramVal, l15Val, l15Dirty, ssdVal, baseDigest>>

ReverseMoveDropAsClean_BUG ==
    /\ Mode = "wp_async_toctou"
    /\ loc = "l1_scanned_clean"
    /\ loc' = "on_ssd"
    /\ ramVal' = 0
    /\ UNCHANGED <<truth, l15Val, l15Dirty, ssdVal, baseDigest>>

EvictDirtyToSsd ==
    /\ Mode = "wp_async_toctou"
    /\ loc = "l1"
    /\ ramVal # ssdVal
    /\ loc' = "on_ssd"
    /\ ssdVal' = ramVal
    /\ ramVal' = 0
    /\ UNCHANGED <<truth, l15Val, l15Dirty, baseDigest>>

\* --- Trap B: Evict dirty to L1.5 -> promote to L1 recomputing baseDigest := l15Val -> vaes_diff==0 drops! ---
EvictDirtyToL15 ==
    /\ Mode = "l15_vaes_bug"
    /\ loc = "l1"
    /\ ramVal # baseDigest
    /\ loc' = "l15"
    /\ l15Val' = ramVal
    /\ l15Dirty' = TRUE
    /\ ramVal' = 0
    /\ UNCHANGED <<truth, ssdVal, baseDigest>>

PromoteL15OverwriteDigest_BUG ==
    /\ Mode = "l15_vaes_bug"
    /\ loc = "l15"
    /\ loc' = "l1"
    /\ ramVal' = l15Val
    /\ baseDigest' = l15Val   \* BUG: overwrites SSD-synced baseline with dirty L1.5 bytes!
    /\ l15Dirty' = FALSE
    /\ UNCHANGED <<truth, l15Val, ssdVal>>

EvictViaVaesDiffClean ==
    /\ Mode = "l15_vaes_bug"
    /\ loc = "l1"
    /\ ramVal = baseDigest    \* vaes_diff sees 0 changed subpages -> skips NVMe write!
    /\ loc' = "on_ssd"
    /\ ramVal' = 0
    /\ UNCHANGED <<truth, l15Val, l15Dirty, ssdVal, baseDigest>>

Done == loc = "on_ssd" /\ UNCHANGED vars

Next ==
    \/ AppWrite
    \/ ScanCleanPreMove
    \/ ReverseMoveDropAsClean_BUG
    \/ EvictDirtyToSsd
    \/ EvictDirtyToL15
    \/ PromoteL15OverwriteDigest_BUG
    \/ EvictViaVaesDiffClean
    \/ Done

Spec == Init /\ [][Next]_vars

NoLostWrites ==
    /\ (loc = "on_ssd" => ssdVal = truth)
    /\ (loc \in {"l1", "l1_scanned_clean"} => ramVal = truth)
    /\ (loc = "l15" => l15Val = truth)
====
