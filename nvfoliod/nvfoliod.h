#ifndef NVFOLIO_NVFOLIOD_H
#define NVFOLIO_NVFOLIOD_H

/*
 * Zero-UFFD transparent predictive swap daemon (Zero-UFFD Predictive Swap Daemon).
 * Observes fentry/do_swap_page via CO-RE eBPF ringbuf for explicitly authorized
 * target tasks (BPF_MAP_TYPE_TASK_STORAGE on thread-group leader), feeds per-TID
 * HYBRID-H4 prediction, and issues VMA-clamped batched process_madvise(MADV_WILLNEED)
 * prefetching (+ optional PSI-gated demotion).
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>
#include <sys/uio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVFOLIOD_MAX_VMAS            4096u
#define NVFOLIOD_PF_SETS             512u
#define NVFOLIOD_PF_WAYS             4u
#define NVFOLIOD_PF_TID_SETS         128u
#define NVFOLIOD_PF_TID_WAYS         4u
#define NVFOLIOD_PF_TTL_SEQS         128u
#define NVFOLIOD_PF_TTL_NS           5000000000ULL  /* 5 s monotonic idle TTL */
#define NVFOLIOD_VMA_REFRESH_TTL_NS   1000000000ULL  /* 1 s periodic active-prefetch refresh */
#define NVFOLIOD_VMA_MISS_MIN_NS      5000000ULL     /* 5 ms min backoff on miss/error refresh */
#define NVFOLIOD_PSI_PATH_REFRESH_NS  5000000000ULL  /* 5 s periodic cgroup PSI path re-resolve */
#define NVFOLIOD_DEMOTE_CHUNK_BYTES   (64ULL * 1024ULL * 1024ULL)
#define NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS 4096u        /* Max folios inspected per demote planning call */

struct predictor;

typedef struct {
    uint64_t start;
    uint64_t end;
} nvfoliod_vma_t;

typedef struct {
    nvfoliod_vma_t *vmas;
    size_t count;
    size_t cap;
    uint64_t fingerprint; /* Deterministic 64-bit digest over (count, vmas[0..count-1]) */
    uint8_t truncated;    /* 1 iff > NVFOLIOD_MAX_VMAS eligible VMAs existed during parse */
} nvfoliod_vma_table_t;

typedef struct {
    uint64_t vaddr;
    uint64_t issued_ns;
    uint32_t tid;
    uint32_t seq;         /* Per-TID issuance sequence number (from tids table) */
    uint8_t  valid;
    uint8_t  hit;
    uint8_t  is_intra;    /* 1 = demand-miss intra-folio completion (not speculative prefetch) */
} nvfoliod_pf_slot_t;

typedef struct {
    uint64_t last_seen_ns;
    uint32_t tid;
    uint32_t seq;
    uint8_t  valid;
} nvfoliod_pf_tid_slot_t;

typedef struct {
    nvfoliod_pf_slot_t tab[NVFOLIOD_PF_SETS][NVFOLIOD_PF_WAYS];
    nvfoliod_pf_tid_slot_t tids[NVFOLIOD_PF_TID_SETS][NVFOLIOD_PF_TID_WAYS];
    uint32_t seq;         /* Monotonic global event counter (diagnostics) */
    uint32_t sweep_cursor;
    uint32_t live_count;  /* Exact count of valid slots in tab[][] for O(1) idle early-out */
} nvfoliod_pf_tracker_t;

typedef struct {
    pid_t pids[64];
    size_t num_pids;
    const char *bpf_obj_path;
    uint32_t folio_shift;          /* [12, 21], default 16 (64 KiB) */
    uint32_t max_prefetch_depth;   /* [1, 64], default 32 */
    uint32_t table_bits;           /* [10, 20], default 16 */
    int dedup_enable;              /* 1 = in-kernel per-TID folio dedup */
    int intra_folio_complete;      /* 1 = also WILLNEED remainder of faulting folio */
    int demote_cold_mb;            /* Global MiB/sec cold-demotion cap across ALL targets (0 = off) */
    int demote_use_pageout;        /* 0 = MADV_COLD, 1 = MADV_PAGEOUT */
    uint32_t demote_interval_ms;   /* Housekeeping/demotion cadence in ms [10, 5000] (default 100) */
    double psi_cap_avg10;          /* Dual (host + cgroup) TMO PSI some avg10 cap (default 1.0%) */
    double min_swap_free_gib;      /* SwapFree floor for MADV_PAGEOUT (default 3.0 GiB) */
    int emit_json;
    int emit_ready_line;           /* Emit READY\n on stderr when emit_json!=0, else stdout */
    int verbose;
} nvfoliod_config_t;

typedef struct {
    uint64_t events_received;
    uint64_t events_ignored_vma;
    uint64_t prefetch_hits;           /* Genuine speculative prefetch hits (excludes intra-folio) */
    uint64_t prefetch_wasted;         /* Speculative prefetches expired/evicted unhit */
    uint64_t prefetch_folios_issued;  /* Speculative prefetch folios advised */
    uint64_t intra_folio_completions; /* Demand-miss intra-folio completion folios advised */
    uint64_t prefetch_syscalls;
    uint64_t prefetch_syscall_errors;
    uint64_t demote_advised_bytes;    /* Advisory bytes accepted by process_madvise(COLD/PAGEOUT) */
    uint64_t demote_skipped_psi;
    uint64_t demote_skipped_swap;
    uint64_t vma_truncations;         /* Refreshes where > NVFOLIOD_MAX_VMAS eligible VMAs truncated */
    uint64_t bpf_emitted;
    uint64_t bpf_dropped;
    uint64_t bpf_deduped;
    uint64_t bpf_filtered;
} nvfoliod_stats_t;

/* Compute deterministic 64-bit digest over a sorted VMA table (0 iff empty). */
uint64_t nvfoliod_vma_table_fingerprint(const nvfoliod_vma_table_t *tbl);

/* Parse /proc/<pid>/maps (or /proc/<pid>/smaps) format from fp, retaining ONLY private
 * rw-p anonymous VMAs (dev 00:00, inode 0, empty/[heap]/[anon:*] path; rejects GPU/device/
 * file/stack, and when VmFlags:/Locked: lines are present rejects uffd/mlock/io/pfn/shared/
 * hugetlb/mixedmap/stack/exec VMAs). Stages into a temporary table and checks ferror(fp):
 * on I/O or OOM failure returns < 0 without mutating *out. */
int nvfoliod_parse_maps_fp(FILE *fp, nvfoliod_vma_table_t *out);

/* Fail-closed /proc/<pid>/smaps parser: identical eligibility checks to nvfoliod_parse_maps_fp,
 * plus REQUIRES a non-truncated VmFlags: line for every admitted VMA so uffd/mlock/device
 * mappings can never slip through when VmFlags metadata is missing. */
int nvfoliod_parse_smaps_fp(FILE *fp, nvfoliod_vma_table_t *out);

/* Atomically refresh *tbl from fp. On error returns < 0 leaving *tbl intact.
 * Sets *out_changed = 1 (when non-NULL) iff the eligible VMA set changed. */
int nvfoliod_vma_refresh_from_fp(FILE *fp,
                              nvfoliod_vma_table_t *tbl,
                              int *out_changed);

void nvfoliod_vma_table_free(nvfoliod_vma_table_t *tbl);

/* Return 1 iff [addr, addr + len) lies strictly inside a single eligible VMA. */
int nvfoliod_vma_allows_range(const nvfoliod_vma_table_t *tbl, uint64_t addr, size_t len);

/* Runtime-probe whether the running kernel supports PROCMAP_QUERY on an open
 * /proc/<pid>/maps FD. Returns 1 if supported, 0 if unsupported, or -errno (e.g. -ESRCH). */
int nvfoliod_procmap_query_probe(int maps_fd);

/* Query /proc/<pid>/maps via Linux 6.11+ PROCMAP_QUERY for the VMA covering [addr, addr + len).
 * Validates private rw-p anonymous base-page VMA (not exec, not shared, dev 0:0, inode 0,
 * eligible anon name). Returns 1 (+ *out_vma) if eligible, 0 if unmapped/ineligible,
 * -ESRCH if target exited, or -ENOTTY/-EINVAL/-EOPNOTSUPP/-ENOSYS if unsupported.
 * Strictly for prefetch hot path after BPF vm_flags filtering; NEVER use for cold demotion. */
int nvfoliod_procmap_query_vma(int maps_fd,
                               uint64_t addr,
                               size_t len,
                               nvfoliod_vma_t *out_vma);

/* Sort, filter against eligible VMAs, and coalesce folio addresses into <= max_iovs
 * contiguous extents (capped at max_iov_bytes each). Returns iovec count written. */
size_t nvfoliod_build_clamped_iovs(const nvfoliod_vma_table_t *tbl,
                                const uint64_t *addrs,
                                size_t n_addrs,
                                size_t folio_size,
                                size_t max_iov_bytes,
                                struct iovec *out_iovs,
                                size_t max_iovs);

/* Parse Linux PSI file text ("some avg10=...") into *out_avg10. Returns 0 on success,
 * -EINVAL on missing, non-finite, or negative value. */
int nvfoliod_parse_psi_some_avg10(const char *text, double *out_avg10);

/* Evaluate dual PSI gate (host + optional cgroup). Returns 1 iff demotion is allowed,
 * 0 if halted/fail-closed (invalid cap, parse failure, or either avg10 >= psi_cap_avg10).
 * Sets *out_reason (when non-NULL) to a static diagnostic token. */
int nvfoliod_psi_gate_allows(const char *host_psi_text,
                          const char *cgroup_psi_text,
                          double psi_cap_avg10,
                          const char **out_reason);

/* Compute global per-tick demotion budget in bytes from global MiB/sec cap and interval_ms,
 * clamped to NVFOLIOD_DEMOTE_CHUNK_BYTES. */
uint64_t nvfoliod_compute_demote_tick_bytes(int demote_cold_mb_per_sec, uint32_t interval_ms);

/* Cap a demotion tick budget against available swap headroom above min_swap_free_bytes
 * so a single MADV_PAGEOUT tick can never overshoot the swap floor. Returns a multiple
 * of folio_size <= tick_budget (0 when swap_free_bytes <= min_swap_free_bytes or
 * headroom < folio_size). */
uint64_t nvfoliod_cap_demote_budget_swap(uint64_t tick_budget,
                                      uint64_t swap_free_bytes,
                                      uint64_t min_swap_free_bytes,
                                      size_t folio_size);

/* Compute folio-aligned fair share for one round-robin target step without exceeding
 * remaining_budget. */
uint64_t nvfoliod_demote_target_share(uint64_t remaining_budget,
                                   size_t folio_size,
                                   size_t remaining_targets);

typedef int (*nvfoliod_addr_skip_fn)(uint64_t folio_vaddr, void *ctx);

/* Plan coalesced single-VMA folio-aligned demote iovs across tbl starting at monotonic
 * virtual-address cursor *next_vaddr_cursor (wrapping to 0 only after scanning past the
 * highest VMA end, surviving VMA churn without starvation). Never exceeds budget_bytes
 * and never coalesces across distinct VMA boundaries. */
size_t nvfoliod_plan_demote_iovs(const nvfoliod_vma_table_t *tbl,
                              size_t folio_size,
                              uint64_t budget_bytes,
                              uint64_t *next_vaddr_cursor,
                              nvfoliod_addr_skip_fn should_skip,
                              void *skip_ctx,
                              struct iovec *out_iovs,
                              size_t max_iovs,
                              uint64_t *out_queued_bytes);

/* Advance thread tid's per-TID prefetch sequence counter (preventing N active threads
 * from expiring each other's prefetches) and return the updated per-TID sequence number. */
uint32_t nvfoliod_pf_tid_advance(nvfoliod_pf_tracker_t *tr,
                              uint32_t tid,
                              uint64_t cur_ns);

/* Recent-prefetch tracker with per-TID sequence + monotonic timestamp TTL and strict
 * separation between speculative prefetches and demand-miss intra-folio completions. */
int nvfoliod_pf_lookup_hit(nvfoliod_pf_tracker_t *tr,
                        uint32_t folio_shift,
                        uint64_t vaddr,
                        uint64_t cur_ns,
                        uint64_t ttl_ns,
                        nvfoliod_stats_t *stats,
                        struct predictor *pred);

int nvfoliod_pf_is_recent(const nvfoliod_pf_tracker_t *tr,
                       uint32_t folio_shift,
                       uint64_t vaddr,
                       uint64_t cur_ns,
                       uint64_t ttl_ns);

void nvfoliod_pf_record_issued(nvfoliod_pf_tracker_t *tr,
                            uint32_t folio_shift,
                            uint64_t vaddr,
                            uint32_t tid,
                            uint64_t cur_ns,
                            uint64_t ttl_ns,
                            uint8_t is_intra,
                            nvfoliod_stats_t *stats,
                            struct predictor *pred);

void nvfoliod_pf_expire_step(nvfoliod_pf_tracker_t *tr,
                          uint64_t cur_ns,
                          uint64_t ttl_ns,
                          nvfoliod_stats_t *stats,
                          struct predictor *pred);

void nvfoliod_pf_expire_idle(nvfoliod_pf_tracker_t *tr,
                          uint64_t cur_ns,
                          uint64_t ttl_ns,
                          nvfoliod_stats_t *stats,
                          struct predictor *pred);

/* Convert finite non-negative GiB to bytes with UB-free saturation at UINT64_MAX. */
uint64_t nvfoliod_gib_to_bytes_saturated(double gib);

/* Parse SwapFree (in bytes) from /proc/meminfo text. Returns 0 on success, -EINVAL on error. */
int nvfoliod_parse_swap_free_bytes(const char *text, uint64_t *out_bytes);

/* Read process start_ticks (field 22 of /proc/<pid>/stat) for (pid, start_ticks) binding. */
int nvfoliod_read_proc_start_ticks(pid_t pid, uint64_t *out_ticks);

/* Resolve unified cgroup v2 memory.pressure path from /proc/<pid>/cgroup text. */
int nvfoliod_resolve_cgroup_psi_path(const char *cgroup_text, char *out_path, size_t out_cap);

/* Run daemon loop until SIGINT/SIGTERM or all target PIDs exit. Returns 0 on clean exit. */
int nvfoliod_run(const nvfoliod_config_t *cfg, nvfoliod_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* NVFOLIO_NVFOLIOD_H */
