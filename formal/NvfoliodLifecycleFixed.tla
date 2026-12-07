---- MODULE NvfoliodLifecycleFixed ----
EXTENDS Naturals, FiniteSets

\* Repaired TLA+ lifecycle model of nvfoliod:
\* - BPF uses task-identity storage (BPF_MAP_TYPE_TASK_STORAGE on group_leader via pidfd, or (root_tgid, start_boottime)),
\*   never bare numeric PID -> immune to PID reuse AND PID-namespace mismatch!
\* - VMA eligibility checks smaps VmFlags / vmf->vma->vm_flags (rejecting userfaultfd "uffd_mlock" and "map_shared"),
\*   and demotion uses safe non-destructive MADV_COLD / atomic VMA guard so MAP_SHARED files are never paged out.

Watched == {"W1", "W2"}
AllProcs == {"W1", "W2", "U1"}
NumPids == {10, 20}

VARIABLES
    proc_state,
    proc_pid,
    proc_vma,
    bpf_task_set,      \* SUBSET Watched (kernel struct task_struct identity via BPF_MAP_TYPE_TASK_STORAGE)
    daemon_alive,
    pidfd_target,
    ringbuf_evt,       \* {"empty"} \cup Watched
    last_advised_proc,
    last_demoted_vma,
    ingested_unrelated

vars == <<proc_state, proc_pid, proc_vma, bpf_task_set, daemon_alive,
          pidfd_target, ringbuf_evt, last_advised_proc, last_demoted_vma, ingested_unrelated>>

Init ==
    /\ proc_state = [p \in AllProcs |-> IF p \in Watched THEN "alive" ELSE "unborn"]
    /\ proc_pid = [p \in AllProcs |-> IF p = "W1" THEN 10 ELSE IF p = "W2" THEN 20 ELSE 0]
    /\ proc_vma = [p \in AllProcs |-> IF p \in Watched THEN "anon_ok" ELSE "none"]
    /\ bpf_task_set = Watched
    /\ daemon_alive = [w \in Watched |-> TRUE]
    /\ pidfd_target = [w \in Watched |-> w]
    /\ ringbuf_evt = "empty"
    /\ last_advised_proc = "none"
    /\ last_demoted_vma = "none"
    /\ ingested_unrelated = FALSE

\* Kernel automatically detaches BPF_MAP_TYPE_TASK_STORAGE when task_struct exits/frees!
WatchedExitsAndReaps(w) ==
    /\ proc_state[w] = "alive"
    /\ proc_state' = [proc_state EXCEPT ![w] = "dead"]
    /\ proc_pid' = [proc_pid EXCEPT ![w] = 0]
    /\ proc_vma' = [proc_vma EXCEPT ![w] = "none"]
    /\ bpf_task_set' = bpf_task_set \ {w}
    /\ UNCHANGED <<daemon_alive, pidfd_target, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

UnrelatedReusesPid(pid) ==
    /\ proc_state["U1"] = "unborn"
    /\ \A w \in Watched : proc_pid[w] # pid
    /\ proc_state' = [proc_state EXCEPT !["U1"] = "alive"]
    /\ proc_pid' = [proc_pid EXCEPT !["U1"] = pid]
    /\ proc_vma' = [proc_vma EXCEPT !["U1"] = "anon_ok"]
    /\ UNCHANGED <<bpf_task_set, daemon_alive, pidfd_target, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

WatchedRemapsUffdOrMlock(w) ==
    /\ proc_state[w] = "alive"
    /\ proc_vma[w] # "uffd_mlock"
    /\ proc_vma' = [proc_vma EXCEPT ![w] = "uffd_mlock"]
    /\ UNCHANGED <<proc_state, proc_pid, bpf_task_set, daemon_alive,
                   pidfd_target, ringbuf_evt, last_advised_proc, last_demoted_vma, ingested_unrelated>>

WatchedRemapsSharedFile(w) ==
    /\ proc_state[w] = "alive"
    /\ proc_vma[w] # "map_shared"
    /\ proc_vma' = [proc_vma EXCEPT ![w] = "map_shared"]
    /\ UNCHANGED <<proc_state, proc_pid, bpf_task_set, daemon_alive,
                   pidfd_target, ringbuf_evt, last_advised_proc, last_demoted_vma, ingested_unrelated>>

\* BPF fentry/do_swap_page checks task_storage AND vmf->vma->vm_flags == pure private non-UFFD/non-mlock anon!
BpfSwapFault(p) ==
    /\ ringbuf_evt = "empty"
    /\ proc_state[p] = "alive"
    /\ p \in bpf_task_set
    /\ proc_vma[p] = "anon_ok"
    /\ ringbuf_evt' = p
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, bpf_task_set, daemon_alive,
                   pidfd_target, last_advised_proc, last_demoted_vma, ingested_unrelated>>

DaemonConsumeEvent(w) ==
    /\ ringbuf_evt = w
    /\ ringbuf_evt' = "empty"
    /\ ingested_unrelated' = (ingested_unrelated \/ (w = "U1"))
    /\ IF daemon_alive[w] /\ pidfd_target[w] = w /\ proc_state[w] = "alive"
       THEN /\ last_advised_proc' = w
            /\ UNCHANGED <<bpf_task_set, daemon_alive, pidfd_target>>
       ELSE /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
            /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
            /\ bpf_task_set' = bpf_task_set \ {w}
            /\ UNCHANGED last_advised_proc
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, last_demoted_vma>>

\* Safe demotion verifies VmFlags ("anon_ok" only, rejecting "uffd_mlock" & "map_shared") at execution.
DaemonSafeDemote(w) ==
    /\ daemon_alive[w]
    /\ IF proc_state[w] # "alive"
       THEN /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
            /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
            /\ bpf_task_set' = bpf_task_set \ {w}
            /\ UNCHANGED <<last_advised_proc, last_demoted_vma>>
       ELSE IF proc_vma[w] = "anon_ok"
            THEN /\ last_advised_proc' = w
                 /\ last_demoted_vma' = proc_vma[w]
                 /\ UNCHANGED <<bpf_task_set, daemon_alive, pidfd_target>>
            ELSE UNCHANGED <<bpf_task_set, daemon_alive, pidfd_target, last_advised_proc, last_demoted_vma>>
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, ringbuf_evt, ingested_unrelated>>

DaemonHousekeep(w) ==
    /\ daemon_alive[w]
    /\ proc_state[w] = "dead"
    /\ daemon_alive' = [daemon_alive EXCEPT ![w] = FALSE]
    /\ pidfd_target' = [pidfd_target EXCEPT ![w] = "closed"]
    /\ bpf_task_set' = bpf_task_set \ {w}
    /\ UNCHANGED <<proc_state, proc_pid, proc_vma, ringbuf_evt,
                   last_advised_proc, last_demoted_vma, ingested_unrelated>>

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
    \/ DaemonConsumeEvent("W1")
    \/ DaemonConsumeEvent("W2")
    \/ DaemonSafeDemote("W1")
    \/ DaemonSafeDemote("W2")
    \/ DaemonHousekeep("W1")
    \/ DaemonHousekeep("W2")
    \/ DaemonIdleWhenAllRetired

Spec == Init /\ [][Next]_vars

NeverAdviseUnrelatedProcess == last_advised_proc # "U1"
NeverDemoteDisallowedVMA == last_demoted_vma \in {"none", "anon_ok"}
StalePidCleanedUp == \A w \in Watched : (~daemon_alive[w]) => (w \notin bpf_task_set)
NeverIngestUnrelatedFaults == ~ingested_unrelated

====
