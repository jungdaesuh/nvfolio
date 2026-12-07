---- MODULE ArenaBatchPrefetch ----
EXTENDS Naturals, FiniteSets

\* Formal TLA+ model of nvfolio Phase 4:
\*   1) 2-phase credit-based dynamic multi-shard DRAM budget lending (P4.2b)
\*      across 2 symmetric shards (S1, S2), proving strict global DRAM budget
\*      conservation at every instant (no transient overshoot!) and catching direct
\*      1-phase budget transfer bugs when BuggyDirectTransfer = TRUE.
\*   2) Split submit/finish explicit batch-prefetch lifecycle (P4.1) across
\*      2 symmetric app threads (A1, A2) racing with concurrent eviction and
\*      tier_arena_destroy() shutdown, proving exact refcount safety and
\*      BatchAlwaysTerminates liveness, and catching missing destroy wakes when
\*      BuggyMissDestroyWake = TRUE.

CONSTANTS
    Shards,               \* {"S1", "S2"}
    Apps,                 \* {"A1", "A2"}
    TotalBudget,          \* 4 (initially 2 per shard)
    MinBudget,            \* 1 (floor per shard)
    MaxRebalances,        \* 2 (bounds target-shift churn for fast TLC liveness)
    BuggyDirectTransfer,  \* TRUE -> 1-phase transfer without donor evict (violates GlobalDramBudgetHeld)
    BuggyMissDestroyWake  \* TRUE -> destroy skips waking pending batches (violates BatchAlwaysTerminates)

VARIABLES
    budget_cur,           \* [Shards -> 0..TotalBudget] active L1 budget usable by each shard
    budget_target,        \* [Shards -> MinBudget..TotalBudget] target set by rebalancer
    shared_credits,       \* 0..TotalBudget credits deposited by donor and unclaimed by borrower
    resident,             \* [Shards -> 0..TotalBudget] live resident pages on each shard
    rebal_left,           \* 0..MaxRebalances remaining rebalance operations
    destroyed,            \* BOOLEAN -- tier_arena_destroy() initiated
    shard_stopped,        \* [Shards -> BOOLEAN] -- shard manager handled CMD_STOP
    app_state,            \* [Apps -> {"idle", "waiting", "done_ok", "done_canceled"}]
    app_used,             \* [Apps -> BOOLEAN] -- bounds each app to one batch lifecycle
    caller_ref,           \* [Apps -> BOOLEAN] -- caller still holds batch handle ref
    shard_pending,        \* [Shards -> [Apps -> BOOLEAN]] -- shard owns unfinished sub-batch for app
    batch_rem,            \* [Apps -> 0..2] -- remaining unfinished shard sub-batches
    batch_ref,            \* [Apps -> 0..3] -- refcount (caller_ref + pending shard refs)
    batch_canceled        \* [Apps -> BOOLEAN] -- sticky -ECANCELED status from any stopped shard

vars == <<budget_cur, budget_target, shared_credits, resident, rebal_left,
          destroyed, shard_stopped, app_state, app_used, caller_ref,
          shard_pending, batch_rem, batch_ref, batch_canceled>>

RECURSIVE SumOver(_, _)
SumOver(S, f) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN f[x] + SumOver(S \ {x}, f)

PendingShards(a) == {s \in Shards : shard_pending[s][a]}

Init ==
    /\ budget_cur = [s \in Shards |-> TotalBudget \div Cardinality(Shards)]
    /\ budget_target = [s \in Shards |-> TotalBudget \div Cardinality(Shards)]
    /\ shared_credits = 0
    /\ resident = [s \in Shards |-> 0]
    /\ rebal_left = MaxRebalances
    /\ destroyed = FALSE
    /\ shard_stopped = [s \in Shards |-> FALSE]
    /\ app_state = [a \in Apps |-> "idle"]
    /\ app_used = [a \in Apps |-> FALSE]
    /\ caller_ref = [a \in Apps |-> FALSE]
    /\ shard_pending = [s \in Shards |-> [a \in Apps |-> FALSE]]
    /\ batch_rem = [a \in Apps |-> 0]
    /\ batch_ref = [a \in Apps |-> 0]
    /\ batch_canceled = [a \in Apps |-> FALSE]

\* Normal foreground demand fault installing 1 page on shard s (bounded by budget_cur[s]).
ShardDemandInstall(s) ==
    /\ ~shard_stopped[s]
    /\ resident[s] < budget_cur[s]
    /\ resident' = [resident EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, rebal_left,
                   destroyed, shard_stopped, app_state, app_used, caller_ref,
                   shard_pending, batch_rem, batch_ref, batch_canceled>>

\* Concurrent eviction on shard s (also used by donor to shed pages down to budget_target[s]).
ShardEvict(s) ==
    /\ ~shard_stopped[s]
    /\ resident[s] > 0
    /\ resident' = [resident EXCEPT ![s] = @ - 1]
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, rebal_left,
                   destroyed, shard_stopped, app_state, app_used, caller_ref,
                   shard_pending, batch_rem, batch_ref, batch_canceled>>

\* Rebalancer shifts 1 page of target budget from donor c to hot borrower h.
\* Fixed: updates only budget_target (2-phase credit handoff).
\* BuggyDirectTransfer: mutates budget_cur directly without waiting for donor c to evict!
RebalanceTargets(c, h) ==
    /\ ~destroyed
    /\ rebal_left > 0
    /\ c # h
    /\ budget_target[c] > MinBudget
    /\ budget_target[h] < TotalBudget
    /\ rebal_left' = rebal_left - 1
    /\ budget_target' = [budget_target EXCEPT ![c] = @ - 1, ![h] = @ + 1]
    /\ IF BuggyDirectTransfer
       THEN /\ budget_cur[c] > 0
            /\ budget_cur' = [budget_cur EXCEPT ![c] = @ - 1, ![h] = @ + 1]
       ELSE UNCHANGED budget_cur
    /\ UNCHANGED <<shared_credits, resident, destroyed, shard_stopped,
                   app_state, app_used, caller_ref, shard_pending, batch_rem, batch_ref, batch_canceled>>

\* Phase 1 (Donor): shard s releases 1 unit of budget ONLY when resident[s] <= budget_cur[s] - 1.
ShardDonateCredit(s) ==
    /\ ~shard_stopped[s]
    /\ budget_cur[s] > budget_target[s]
    /\ resident[s] < budget_cur[s]
    /\ budget_cur' = [budget_cur EXCEPT ![s] = @ - 1]
    /\ shared_credits' = shared_credits + 1
    /\ UNCHANGED <<budget_target, resident, rebal_left, destroyed, shard_stopped,
                   app_state, app_used, caller_ref, shard_pending, batch_rem, batch_ref, batch_canceled>>

\* Phase 2 (Borrower): shard s atomically claims 1 credit from shared_credits up to budget_target[s].
ShardClaimCredit(s) ==
    /\ ~shard_stopped[s]
    /\ budget_cur[s] < budget_target[s]
    /\ shared_credits > 0
    /\ shared_credits' = shared_credits - 1
    /\ budget_cur' = [budget_cur EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<budget_target, resident, rebal_left, destroyed, shard_stopped,
                   app_state, app_used, caller_ref, shard_pending, batch_rem, batch_ref, batch_canceled>>

\* App thread submits a multi-shard prefetch batch (may race with destroy or stopped shards).
\* Open shards enqueue pending sub-batches; already-stopped shards immediately account -ECANCELED.
AppSubmitBatch(a) ==
    /\ ~app_used[a]
    /\ app_state[a] = "idle"
    /\ LET open == {s \in Shards : ~shard_stopped[s]}
           n_open == Cardinality(open)
           any_stopped == open # Shards
       IN /\ app_used' = [app_used EXCEPT ![a] = TRUE]
          /\ caller_ref' = [caller_ref EXCEPT ![a] = TRUE]
          /\ batch_canceled' = [batch_canceled EXCEPT ![a] = any_stopped]
          /\ IF n_open = 0
             THEN /\ app_state' = [app_state EXCEPT ![a] = "done_canceled"]
                  /\ shard_pending' = shard_pending
                  /\ batch_rem' = [batch_rem EXCEPT ![a] = 0]
                  /\ batch_ref' = [batch_ref EXCEPT ![a] = 1]
             ELSE /\ app_state' = [app_state EXCEPT ![a] = "waiting"]
                  /\ shard_pending' = [s \in Shards |->
                                          [shard_pending[s] EXCEPT ![a] = (s \in open)]]
                  /\ batch_rem' = [batch_rem EXCEPT ![a] = n_open]
                  /\ batch_ref' = [batch_ref EXCEPT ![a] = 1 + n_open]
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, resident, rebal_left,
                   destroyed, shard_stopped>>

\* Shard s completes app a's sub-batch item (either installing a cold page or hitting resident).
ShardCompleteBatchItem(s, a) ==
    /\ ~shard_stopped[s]
    /\ shard_pending[s][a]
    /\ (resident[s] < budget_cur[s] \/ resident[s] > 0)
    /\ resident' = [resident EXCEPT ![s] = IF resident[s] < budget_cur[s] THEN @ + 1 ELSE @]
    /\ shard_pending' = [shard_pending EXCEPT ![s][a] = FALSE]
    /\ batch_rem' = [batch_rem EXCEPT ![a] = @ - 1]
    /\ batch_ref' = [batch_ref EXCEPT ![a] = @ - 1]
    /\ app_state' = [app_state EXCEPT ![a] =
                        IF batch_rem[a] = 1 /\ @ = "waiting"
                        THEN (IF batch_canceled[a] THEN "done_canceled" ELSE "done_ok")
                        ELSE @]
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, rebal_left,
                   destroyed, shard_stopped, app_used, caller_ref, batch_canceled>>

\* App releases batch handle once done OR early while still running (refcnt stays > 0 until shards finish!).
AppReleaseBatch(a) ==
    /\ caller_ref[a]
    /\ app_state[a] \in {"waiting", "done_ok", "done_canceled"}
    /\ caller_ref' = [caller_ref EXCEPT ![a] = FALSE]
    /\ batch_ref' = [batch_ref EXCEPT ![a] = @ - 1]
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, resident, rebal_left,
                   destroyed, shard_stopped, app_state, app_used, shard_pending, batch_rem, batch_canceled>>

\* Concurrent tier_arena_destroy() initiates shutdown at any time (even with pending batches!).
InitiateDestroy ==
    /\ ~destroyed
    /\ destroyed' = TRUE
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, resident, rebal_left,
                   shard_stopped, app_state, app_used, caller_ref,
                   shard_pending, batch_rem, batch_ref, batch_canceled>>

\* Shard s processes CMD_STOP: drains pending batches with -ECANCELED and wakes waiting apps.
\* BuggyMissDestroyWake: stops shard without draining/waking waiting apps!
ShardStop(s) ==
    /\ destroyed
    /\ ~shard_stopped[s]
    /\ shard_stopped' = [shard_stopped EXCEPT ![s] = TRUE]
    /\ IF BuggyMissDestroyWake
       THEN UNCHANGED <<app_state, shard_pending, batch_rem, batch_ref, batch_canceled>>
       ELSE /\ shard_pending' = [shard_pending EXCEPT ![s] = [a \in Apps |-> FALSE]]
            /\ batch_rem' = [a \in Apps |-> IF shard_pending[s][a] THEN batch_rem[a] - 1 ELSE batch_rem[a]]
            /\ batch_ref' = [a \in Apps |-> IF shard_pending[s][a] THEN batch_ref[a] - 1 ELSE batch_ref[a]]
            /\ batch_canceled' = [a \in Apps |-> batch_canceled[a] \/ shard_pending[s][a]]
            /\ app_state' = [a \in Apps |->
                                IF shard_pending[s][a] /\ batch_rem[a] = 1 /\ app_state[a] = "waiting"
                                THEN "done_canceled" ELSE app_state[a]]
    /\ UNCHANGED <<budget_cur, budget_target, shared_credits, resident, rebal_left,
                   destroyed, app_used, caller_ref>>

\* Clean terminal stuttering state (enabled only once every waiter finished & refs dropped).
Done ==
    /\ destroyed
    /\ \A s \in Shards : shard_stopped[s]
    /\ \A a \in Apps : app_state[a] # "waiting" /\ ~caller_ref[a]
    /\ UNCHANGED vars

Next ==
    \/ \E s \in Shards : ShardDemandInstall(s)
    \/ \E s \in Shards : ShardEvict(s)
    \/ \E c \in Shards, h \in Shards : RebalanceTargets(c, h)
    \/ \E s \in Shards : ShardDonateCredit(s)
    \/ \E s \in Shards : ShardClaimCredit(s)
    \/ \E a \in Apps : AppSubmitBatch(a)
    \/ \E s \in Shards, a \in Apps : ShardCompleteBatchItem(s, a)
    \/ \E a \in Apps : AppReleaseBatch(a)
    \/ InitiateDestroy
    \/ \E s \in Shards : ShardStop(s)
    \/ Done

\* Weak fairness on shard batch service, eviction (needed when budget_cur=0 or full),
\* credit handoff, and shard stop once destroy is initiated.
Fairness ==
    /\ \A s \in Shards, a \in Apps : WF_vars(ShardCompleteBatchItem(s, a))
    /\ \A s \in Shards : WF_vars(ShardDonateCredit(s))
    /\ \A s \in Shards : WF_vars(ShardClaimCredit(s))
    /\ \A s \in Shards : WF_vars(ShardStop(s))

Spec == Init /\ [][Next]_vars /\ Fairness

\* ================= Safety Invariants & Liveness Properties =================

GlobalDramBudgetHeld ==
    SumOver(Shards, resident) <= TotalBudget

CreditConservation ==
    SumOver(Shards, budget_cur) + shared_credits = TotalBudget

TargetConservation ==
    SumOver(Shards, budget_target) = TotalBudget

RefcountExact ==
    \A a \in Apps :
        /\ batch_rem[a] = Cardinality(PendingShards(a))
        /\ batch_ref[a] = (IF caller_ref[a] THEN 1 ELSE 0) + Cardinality(PendingShards(a))

BatchNoHangAfterStop ==
    (\A s \in Shards : shard_stopped[s]) => (\A a \in Apps : app_state[a] # "waiting")

BatchAlwaysTerminates ==
    \A a \in Apps : (app_state[a] = "waiting") ~> (app_state[a] \in {"done_ok", "done_canceled"})
====
