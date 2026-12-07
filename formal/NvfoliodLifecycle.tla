---- MODULE NvfoliodLifecycle ----
EXTENDS Naturals, FiniteSets

\* Faithful TLA+ lifecycle model of current nvfoliod (nvfoliod_bpf.c + nvfoliod.c):
\* - 2 symmetric watched processes ("W1", "W2") + 1 unrelated process ("U1") reusing a recycled numeric PID
\* - Dynamic VMA remap: "anon_ok" -> "uffd_mlock" (invisible in /proc/<pid>/maps!) or "map_shared"
\* - Kernel BPF target_pids map keyed ONLY by bare numeric PID (nvfoliod_bpf.c:34-39)
\* - Userspace pidfd (pinned to task instance), cached VMA allowlist, 5ms miss backoff BEFORE identity check (nvfoliod.c:849-858),
\*   prefetch MADV_WILLNEED (1s cached VMA TTL), and demote MADV_PAGEOUT (refresh_vmas + TOCTOU window).

Watched == {"W1", "W2"}
AllProcs == {"W1", "W2", "U1"}
NumPids == {10, 20}

VARIABLES
    proc_state,      \* [AllProcs -> {"unborn", "alive", "dead"}]
    proc_pid,        \* [AllProcs -> {0, 10, 20}] (0 when unborn/reaped)
    proc_vma,        \* [AllProcs -> {"none", "anon_ok", "uffd_mlock", "map_shared"}]
    bpf_target_pids, \* SUBSET NumPids (bare numeric PIDs in BPF hash map)
    daemon_alive,    \* [Watched -> BOOLEAN] (tp->alive in userspace)
    pidfd_target,    \* [Watched -> Watched \cup {"closed"}] (kernel struct pid pinned by tp->pidfd)
    cached_vma_ok,   \* [Watched -> BOOLEAN] (whether tp->vmas currently allows the address)
    miss_backoff,    \* [Watched -> BOOLEAN] (within 5ms NVFOLIOD_VMA_MISS_MIN_NS window)
    demote_planned,  \* [Watched -> BOOLEAN] (refresh_vmas passed; iovecs staged before sys_process_madvise)
    ringbuf_evt,     \* {"empty"} \cup (NumPids \X AllProcs) -- queued swap-fault (evt->pid, actual faulting task)
    last_advised_proc, \* "none" \cup AllProcs
    last_demoted_vma,  \* "none" \cup {"anon_ok", "uffd_mlock", "map_shared"}
    ingested_unrelated \* BOOLEAN: did nvfoliod ingest/process a fault emitted by unrelated U1?

vars == <<proc_state, proc_pid, proc_vma, bpf_target_pids, daemon_alive,
          pidfd_target, cached_vma_ok, miss_backoff, demote_planned,
          ringbuf_evt, last_advised_proc, last_demoted_vma, ingested_unrelated>>

PidOfWatched(w) == IF w = "W1" THEN 10 ELSE 20

Init ==
    /\ proc_state = [p \in AllProcs |-> IF p \in Watched THEN "alive" ELSE "unborn"]
    /\ proc_pid = [p \in AllProcs |-> IF p = "W1" THEN 10 ELSE IF p = "W2" THEN 20 ELSE 0]
    /\ proc_vma = [p \in AllProcs |-> IF p \in Watched THEN "anon_ok" ELSE "none"]
    /\ bpf_target_pids = {10, 20}
    /\ daemon_alive = [w \in Watched |-> TRUE]
    /\ pidfd_target = [w \in Watched |-> w]
    /\ cached_vma_ok = [w \in Watched |-> TRUE]
    /\ miss_backoff = [w \in Watched |-> FALSE]
    /\ demote_planned = [w \in Watched |-> FALSE]
    /\ ringbuf_evt = "empty"
    /\ last_advised_proc = "none"
    /\ last_demoted_vma = "none"
    /\ ingested_unrelated = FALSE

\* Watched process exits and is reaped by its parent, freeing its numeric PID for kernel reuse.
WatchedExitsAndReaps(w) ==
    /\ proc_state[w] = "alive"
    /\ proc_state' = [proc_state EXCEPT ![w] = "dead"]
    /\ proc_pid' = [proc_pid EXCEPT ![w] = 0]
    /\ proc_vma' = [proc_vma EXCEPT ![w] = "none"]
    /\ UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target, cached_vma_ok,
                   miss_backoff, demote_planned, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Unrelated process U1 spawns and Linux recycles a freed numeric PID (10 or 20).
UnrelatedReusesPid(pid) ==
    /\ proc_state["U1"] = "unborn"
    /\ \A w \in Watched : proc_pid[w] # pid
    /\ proc_state' = [proc_state EXCEPT !["U1"] = "alive"]
    /\ proc_pid' = [proc_pid EXCEPT !["U1"] = pid]
    /\ proc_vma' = [proc_vma EXCEPT !["U1"] = "anon_ok"]
    /\ UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target, cached_vma_ok,
                   miss_backoff, demote_planned, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Watched process remaps VMA to userfaultfd/mlock (still rw-p 00:00 0 in /proc/<pid>/maps!)
WatchedRemapsUffdOrMlock(w) ==
    /\ proc_state[w] = "alive"
    /\ proc_vma[w] # "uffd_mlock"
    /\ proc_vma' = [proc_vma EXCEPT ![w] = "uffd_mlock"]
    /\ UNCHANGED <<proc_state, proc_pid, bpf_target_pids, daemon_alive,
                   pidfd_target, cached_vma_ok, miss_backoff, demote_planned,
                   ringbuf_evt, last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Watched process munmaps anon range and mmaps MAP_SHARED file/device at the SAME address.
WatchedRemapsSharedFile(w) ==
    /\ proc_state[w] = "alive"
    /\ proc_vma[w] # "map_shared"
    /\ proc_vma' = [proc_vma EXCEPT ![w] = "map_shared"]
    /\ UNCHANGED <<proc_state, proc_pid, bpf_target_pids, daemon_alive,
                   pidfd_target, cached_vma_ok, miss_backoff, demote_planned,
                   ringbuf_evt, last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* fentry/do_swap_page (nvfoliod_bpf.c:79-130): checks ONLY bare numeric PID in bpf_target_pids!
BpfSwapFault(p) ==
    /\ ringbuf_evt = "empty"
    /\ proc_state[p] = "alive"
    /\ proc_pid[p] \in bpf_target_pids
    /\ ringbuf_evt' = <<proc_pid[p], p>>
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, bpf_target_pids, daemon_alive,
                   pidfd_target, cached_vma_ok, miss_backoff, demote_planned,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Helper: /proc/<pid>/maps parser (nvfoliod_parse_maps_fp) accepts BOTH "anon_ok" AND "uffd_mlock"!
MapsParserAllows(vma_kind) == vma_kind \in {"anon_ok", "uffd_mlock"}

\* Userspace on_ringbuf_sample() (nvfoliod.c:929-1058) when cached_vma_ok[w] is TRUE (within 1s TTL):
\* Does NOT call target_identity_valid(tp) before predictor/stats; calls process_madvise(tp->pidfd, WILLNEED).
DaemonConsumeEventCachedHit(w) ==
    /\ ringbuf_evt # "empty"
    /\ ringbuf_evt[1] = PidOfWatched(w)
    /\ daemon_alive[w]
    /\ cached_vma_ok[w]
    /\ LET sender == ringbuf_evt[2]
           pfd_proc == pidfd_target[w]
       IN
       /\ ingested_unrelated' = (ingested_unrelated \/ (sender = "U1"))
       /\ ringbuf_evt' = "empty"
       /\ IF pfd_proc # "closed" /\ proc_state[pfd_proc] = "alive"
          THEN /\ last_advised_proc' = pfd_proc
               /\ UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target, cached_vma_ok, demote_planned>>
          ELSE \* sys_process_madvise(tp->pidfd, ...) returns -ESRCH on dead pidfd -> retire_target!
               /\ last_advised_proc' = last_advised_proc
               /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
               /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
               /\ bpf_target_pids' = bpf_target_pids \ {PidOfWatched(w)}
               /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = FALSE]
               /\ demote_planned' = [demote_planned EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, miss_backoff, last_demoted_vma>>

\* Userspace on_ringbuf_sample() when cached_vma_ok[w] is FALSE: calls refresh_vmas(force=0).
\* BUG in nvfoliod.c:849-858: if miss_backoff[w] is TRUE (<5ms), returns -EAGAIN BEFORE target_identity_valid!
DaemonConsumeEventMissRefresh(w) ==
    /\ ringbuf_evt # "empty"
    /\ ringbuf_evt[1] = PidOfWatched(w)
    /\ daemon_alive[w]
    /\ ~cached_vma_ok[w]
    /\ LET sender == ringbuf_evt[2] IN
       /\ ingested_unrelated' = (ingested_unrelated \/ (sender = "U1"))
       /\ ringbuf_evt' = "empty"
       /\ IF miss_backoff[w]
          THEN \* Returns -EAGAIN without retiring dead target!
               UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target, cached_vma_ok, miss_backoff,
                           demote_planned, last_advised_proc>>
          ELSE IF proc_state[w] # "alive"
               THEN \* target_identity_valid sees dead pidfd -> returns -ESRCH -> retire_target!
                    /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
                    /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
                    /\ bpf_target_pids' = bpf_target_pids \ {PidOfWatched(w)}
                    /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = FALSE]
                    /\ miss_backoff' = [miss_backoff EXCEPT ![w] = TRUE]
                    /\ demote_planned' = [demote_planned EXCEPT ![w] = FALSE]
                    /\ UNCHANGED last_advised_proc
               ELSE /\ miss_backoff' = [miss_backoff EXCEPT ![w] = TRUE]
                    /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = MapsParserAllows(proc_vma[w])]
                    /\ last_advised_proc' = IF MapsParserAllows(proc_vma[w]) THEN w ELSE last_advised_proc
                    /\ UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target, demote_planned>>
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, last_demoted_vma>>

\* Drop ringbuf event if target already retired in userspace.
DaemonDropRetiredEvent(w) ==
    /\ ringbuf_evt # "empty"
    /\ ringbuf_evt[1] = PidOfWatched(w)
    /\ ~daemon_alive[w]
    /\ ringbuf_evt' = "empty"
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, bpf_target_pids, daemon_alive,
                   pidfd_target, cached_vma_ok, miss_backoff, demote_planned,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Step 1 of maybe_demote_cold (nvfoliod.c:1146): forced refresh_vmas(force=1) stages demote iovecs.
DaemonDemotePlan(w) ==
    /\ daemon_alive[w]
    /\ ~demote_planned[w]
    /\ IF proc_state[w] # "alive"
       THEN /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
            /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
            /\ bpf_target_pids' = bpf_target_pids \ {PidOfWatched(w)}
            /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = FALSE]
            /\ UNCHANGED demote_planned
       ELSE /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = MapsParserAllows(proc_vma[w])]
            /\ demote_planned' = [demote_planned EXCEPT ![w] = MapsParserAllows(proc_vma[w])]
            /\ UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target>>
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, miss_backoff, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Step 2 of maybe_demote_cold (nvfoliod.c:1172): sys_process_madvise(tp->pidfd, MADV_PAGEOUT).
\* Executes after the userland TOCTOU window following refresh_vmas!
DaemonDemoteExecute(w) ==
    /\ daemon_alive[w]
    /\ demote_planned[w]
    /\ demote_planned' = [demote_planned EXCEPT ![w] = FALSE]
    /\ IF pidfd_target[w] # "closed" /\ proc_state[pidfd_target[w]] = "alive"
       THEN /\ last_advised_proc' = pidfd_target[w]
            /\ last_demoted_vma' = proc_vma[pidfd_target[w]]
            /\ UNCHANGED <<bpf_target_pids, daemon_alive, pidfd_target, cached_vma_ok>>
       ELSE /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
            /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
            /\ bpf_target_pids' = bpf_target_pids \ {PidOfWatched(w)}
            /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = FALSE]
            /\ UNCHANGED <<last_advised_proc, last_demoted_vma>>
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, miss_backoff, ringbuf_evt, ingested_unrelated>>

\* Periodic housekeeping tick (nvfoliod.c:1469-1484): polls pidfd and retires dead targets.
DaemonHousekeep(w) ==
    /\ daemon_alive[w]
    /\ proc_state[w] = "dead"
    /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
    /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
    /\ bpf_target_pids' = bpf_target_pids \ {PidOfWatched(w)}
    /\ cached_vma_ok' = [cached_vma_ok EXCEPT ![w] = FALSE]
    /\ demote_planned' = [demote_planned EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, miss_backoff, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* Clean daemon termination once all watched targets are retired and ringbuf is drained.
DaemonIdleWhenAllRetired ==
    /\ \A w \in Watched : ~daemon_alive[w]
    /\ ringbuf_evt = "empty"
    /\ UNCHANGED vars

Next ==
    \/ WatchedExitsAndReaps("W1")
    \/ WatchedExitsAndReaps("W2")
    \/ UnrelatedReusesPid(10)
    \/ UnrelatedReusesPid(20)
    \/ WatchedRemapsUffdOrMlock("W1")
    \/ WatchedRemapsUffdOrMlock("W2")
    \/ WatchedRemapsSharedFile("W1")
    \/ WatchedRemapsSharedFile("W2")
    \/ BpfSwapFault("W1")
    \/ BpfSwapFault("W2")
    \/ BpfSwapFault("U1")
    \/ DaemonConsumeEventCachedHit("W1")
    \/ DaemonConsumeEventCachedHit("W2")
    \/ DaemonConsumeEventMissRefresh("W1")
    \/ DaemonConsumeEventMissRefresh("W2")
    \/ DaemonDropRetiredEvent("W1")
    \/ DaemonDropRetiredEvent("W2")
    \/ DaemonDemotePlan("W1")
    \/ DaemonDemotePlan("W2")
    \/ DaemonDemoteExecute("W1")
    \/ DaemonDemoteExecute("W2")
    \/ DaemonHousekeep("W1")
    \/ DaemonHousekeep("W2")
    \/ DaemonIdleWhenAllRetired

Spec == Init /\ [][Next]_vars

\* --- Contract Invariants ---

\* 1. process_madvise NEVER advises an unrelated recycled-PID process (holds in single PID-ns due to pidfd!).
NeverAdviseUnrelatedProcess ==
    last_advised_proc # "U1"

\* 2. process_madvise(MADV_PAGEOUT) NEVER demotes a disallowed VMA (MAP_SHARED file or userfaultfd/mlock).
NeverDemoteDisallowedVMA ==
    last_demoted_vma \in {"none", "anon_ok"}

\* 3. Retired targets NEVER remain in BPF target_pids allowlist.
StalePidCleanedUp ==
    \A w \in Watched : (~daemon_alive[w]) => (PidOfWatched(w) \notin bpf_target_pids)

\* 4. Unrelated process U1's page faults are NEVER captured by BPF & ingested into nvfoliod telemetry/predictor.
NeverIngestUnrelatedFaults ==
    ~ingested_unrelated

====
