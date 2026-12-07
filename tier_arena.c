#define _GNU_SOURCE
#include "tier_arena.h"
#include "io_engine.h"
#include "l15_zpool.h"
#include "vaes_diff.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/fs.h>
#include <linux/io_uring.h>
#include <linux/userfaultfd.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Unified page state machine shared by Wave 2A MOVE and legacy Wave 1A COPY engines. */
typedef enum {
    PG_ON_SSD = 0, PG_FETCHING = 1, PG_STAGED_READY = 2,
    PG_RESIDENT_CLEAN = 3, PG_RESIDENT_DIRTY = 4, PG_EVICTING_DIRTY = 5, PG_CLEANING = 6,
} page_state_t;

typedef enum {
    Q_NONE = 0, Q_STAGED = 1, Q_INSTALL = 2, Q_CLEAN_OLD = 3,
    Q_CLEAN_GUARD = 4, Q_DIRTY = 5, Q_CLEANING = 6, Q_RESCUE = 7, Q_NUM = 8,
} queue_id_t;

typedef enum {
    CMD_NONE = 0, CMD_STOP, CMD_EVICT_ALL, CMD_RESET_STATS, CMD_GET_STATS, CMD_SNAPSHOT_HOTSET,
    CMD_SYNC_BUDGET,
} mgr_cmd_t;

#define TAG_WRITE_BIT    (1ULL << 63)
#define TAG_CTRL_BIT     (1ULL << 62)
#define TAG_COALESCE_BIT (1ULL << 61)
#define TAG_LP_MASK      ((1ULL << 60) - 1ULL)
#define TAG_POLL_UFFD    (TAG_CTRL_BIT | 1ULL)
#define TAG_POLL_CMD     (TAG_CTRL_BIT | 2ULL)
#define TAG_TIMEOUT      (TAG_CTRL_BIT | 3ULL)

/* /proc/self/pagemap entry bits (Linux ABI): distinguish mapped (present OR swapped) vs pte_none. */
#define PM_ENTRY_PRESENT (1ULL << 63)
#define PM_ENTRY_SWAPPED (1ULL << 62)
#define PM_ENTRY_UFFD_WP (1ULL << 57)
#define PM_ENTRY_MAPPED  (PM_ENTRY_PRESENT | PM_ENTRY_SWAPPED)

#define FL_DEMAND_WAITER (1u << 0)
#define FL_IS_SENTINEL   (1u << 1)
#define FL_WB_IN_FLIGHT  (1u << 2)
#define FL_DEMAND_WRITE  (1u << 3)
#define FL_WP_STUCK      (1u << 4)
#define FL_WP_PROBE      (1u << 5)
#define FL_KNOWN_DIRTY   (1u << 6) /* Dirty vs SSD across L1<->L1.5 promotions (#50 invariant!) */
#define FL_RESCUE_SLOT   (1u << 7) /* wb_slot rescued into Q_INSTALL/Q_RESCUE without read_slot_cap */
#define FL_GHOST_MAPPED  (1u << 8) /* Ghost subpages stayed mapped after failed rollback madvise (M3) */
#define FL_RESCUE_HEAP   (1u << 9) /* Dirty folio retained in out-of-band aligned rescue_heap_head */
#define FL_EBUSY_SEEN    (1u << 10)/* Transient -EBUSY seen once; next -EBUSY uses WP+copy fallback */
#define FL_BATCH_WAITER  (1u << 11)/* Active explicit prefetch batch watcher(s) waiting on this page */

#define TIER_HOTSET_MAGIC     0x4E5646484F543031ULL /* "NVFHOT01" */
#define TIER_HOTSET_VERSION   1u
#define TIER_HOTSET_HDR_BYTES 40u
#define REBAL_INTERVAL_NS     2000000ULL /* 2 ms throttle between dynamic budget rebalances */
#define REBAL_FAULT_STRIDE    64u        /* Demand-miss cadence per shard before rebalance check */

#define MAX_PREFETCH_CAP 128u
#define MOVE_BATCH_MAX   16u       /* Up to 1 MiB contiguous UFFDIO_MOVE batch at 64 KiB */
#define POOL_BM_WORDS    16u       /* Up to 1024 iobuf slots per shard */
#define POOL_BM_MAX      (POOL_BM_WORDS * 64u)
#define UFFD_MAX_RETRIES 256

typedef struct { int32_t head, tail; uint64_t count; } pg_queue_t;

typedef struct {
    uint64_t pred_prev; /* Global page index of predicted predecessor */
    int32_t q_prev, q_next, rd_slot, wb_slot;
    uint32_t last_tid, wb_len;
    uint8_t state, q_id;
    uint16_t flags;
    uint32_t warm_pin;  /* Active warm-batch protection refcount (manager thread only) */
} page_meta_t; /* 40 bytes exact */
_Static_assert(sizeof(page_meta_t) == 40, "page_meta_t layout changed");

/* O(1) contiguous slot allocator bitmap (preserves 128 KiB & 1 MiB coalescing under OOO CQEs). */
typedef struct {
    uint64_t words[POOL_BM_WORDS];
    uint32_t count;
} slot_bm_t;

typedef struct rescue_heap_node {
    uint64_t lp;
    uint8_t *buf;
    struct rescue_heap_node *next;
} rescue_heap_node_t;

typedef enum { BATCH_ITEM_PENDING = 0, BATCH_ITEM_INFLIGHT = 1, BATCH_ITEM_DONE = 2 } batch_item_st_t;

struct tier_prefetch_batch {
    struct tier_arena *owner; /* Non-owning validation tag; never dereferenced in poll/wait/release */
    pthread_mutex_t mu;
    pthread_cond_t cv;        /* Initialized with CLOCK_MONOTONIC */
    uint64_t remaining;
    int status;
    uint32_t refcnt;
};

typedef struct shard_batch_job {
    tier_prefetch_batch_t *batch;
    uint64_t *lps;        /* Sorted unique local page indices for O(log N) lookup & read coalescing */
    uint64_t *warm_order; /* Caller hot-to-cold order for warm jobs (NULL for regular prefetch batches) */
    uint8_t *item_state;
    uint16_t *item_retries;
    uint64_t *item_retry_ns;
    size_t count;
    size_t cursor;
    size_t pending_cnt;
    size_t inflight_cnt;
    uint8_t is_warm;
    uint8_t warm_pinned;
    struct shard_batch_job *next;
} shard_batch_job_t;

#define BATCH_MAX_ITEM_RETRIES 64u

typedef struct tier_shard {
    struct tier_arena *parent;
    uint32_t shard_id, num_shards;
    uint64_t pg_start, global_num_pages, num_pages; /* Contiguous range [pg_start, pg_start + num_pages) */
    uint64_t shard_budget_pages, l1_budget_pages, l1_budget_base, l1_budget_min;
    uint64_t resident_pages, fetching_count, wb_in_flight_count, read_slots_used, rescue_slots_used;
    uint64_t poisoned_slots_count, ghost_nonres_pages, rescue_heap_count;
    uint64_t last_demand_lp, rebal_fault_ticks;
    _Atomic uint64_t l1_budget_target, l1_budget_cur_pub, rebal_misses, rebal_resident;
    size_t page_size, total_bytes, n_subpages;
    void *arena_base;
    pred_policy_t policy;
    tier_engine_mode_t engine;
    uint32_t max_prefetch_depth, pool_size, wb_reserve, read_slot_cap;
    uint32_t max_staged_limit, proactive_wb_cap, wp_probe_ctr, uffd_user_mode_only;
    uint16_t tid_probe_ewma[64];
    int unlink_on_close, persist_on_stop, l15_sync_drain, sticky_data_loss;
    int uffd_a, uffd_e, cmd_efd, pagemap_fd, pagemap_scan_ok, mgr_started, cmd_done, cmd_rc, mgr_dead;
    int pending_uffd, pending_cmd, pending_timeout, last_op_was_batch, capacity_pressure_seen;
    int uffd_poll_armed, cmd_poll_armed, timeout_armed;

    /* P4.1 async explicit batch-prefetch inbox (batch_mu) & manager-owned active list */
    pthread_mutex_t batch_mu;
    shard_batch_job_t *batch_inbox_head, *batch_inbox_tail;
    int batch_closed;
    int batch_retry_pending;
    shard_batch_job_t *batch_active_head, *batch_active_tail;
    size_t batch_inflight_total;
    size_t warm_jobs_active;

    io_engine_t *io;
    predictor_t *pred;
    l15_zpool_t *l15;
    uint64_t l15_dram_bytes;
    page_meta_t *meta;
    pg_queue_t queues[Q_NUM];
    rescue_heap_node_t *rescue_heap_head;

    /* Wave 2A Bidirectional UFFDIO_MOVE frame-recycling & VAES-128 diff state */
    uint8_t *iobuf, *l15_drain_buf, *stitch_buf;
#if defined(__SANITIZE_THREAD__)
    uint8_t *tsan_tmp;
#endif
    uint8_t *slot_in_use, *slot_has_frame, *slot_poisoned;
    slot_bm_t full_bm, empty_bm;
    vaes_digest128_t *digests; /* num_pages * n_subpages last-SSD-synced 128-bit digests */

    pthread_t mgr_thread;
    pthread_mutex_t ctrl_mu;
    pthread_cond_t ctrl_cv;
    mgr_cmd_t cmd_op;
    tier_arena_stats_t *cmd_stats_out;
    uint64_t *cmd_hot_out;
    size_t cmd_hot_cap;
    size_t cmd_hot_cnt;
    uint64_t cmd_budget_out;
    tier_arena_stats_t stats;
} tier_shard_t;

struct tier_arena {
    void *base;
    uint8_t *zero_buf; /* Shared read-only zero_buf_pages * page_size zero buffer for batch refill */
    uint32_t zero_buf_pages;
    uint64_t num_pages, dram_budget_pages, total_l1_budget_pages, total_l15_dram_bytes;
    size_t page_size, total_bytes;
    uint32_t num_shards;
    tier_engine_mode_t active_engine;
    vaes_digest128_t vaes_key; /* Per-arena CSPRNG key for keyed VAES-128 dirty detection */
    _Atomic uint64_t shared_l1_credits;
    _Atomic uint64_t global_resident_pages;
    _Atomic uint64_t global_peak_resident_pages;
    _Atomic uint64_t rebalance_transfers;
    _Atomic int shutting_down;
    int dynamic_lending_enabled;
    pthread_mutex_t rebal_mu;
    uint64_t rebal_last_ns;
    tier_shard_t *shards[TIER_ARENA_MAX_SHARDS];
};

/* ============================================================================
 * Contiguous-Range Geometry, Slot Bitmap & Queue Primitives
 * ============================================================================ */

static inline uint64_t shard_pg_start(uint64_t total_pages, uint32_t K, uint32_t sid) {
    uint64_t base = total_pages / K, rem = total_pages % K;
    return (uint64_t)sid * base + ((uint64_t)sid < rem ? (uint64_t)sid : rem);
}
static inline uint64_t shard_pg_count(uint64_t total_pages, uint32_t K, uint32_t sid) {
    return (total_pages / K) + ((uint64_t)sid < (total_pages % K) ? 1u : 0u);
}
static inline uint64_t local_to_global(const tier_shard_t *sh, uint64_t lp) {
    return sh->pg_start + lp;
}
static inline int global_to_local(const tier_shard_t *sh, uint64_t g_pg, uint64_t *out_lp) {
    if (g_pg < sh->pg_start || g_pg >= sh->pg_start + sh->num_pages) return 0;
    *out_lp = g_pg - sh->pg_start;
    return 1;
}
static inline void *page_addr_g(const tier_shard_t *sh, uint64_t g_pg) {
    return (uint8_t *)sh->arena_base + g_pg * sh->page_size;
}
static inline void *page_addr_l(const tier_shard_t *sh, uint64_t lp) {
    return page_addr_g(sh, sh->pg_start + lp);
}
static inline uint8_t *iobuf_ptr(const tier_shard_t *sh, int slot) {
    return sh->iobuf + (size_t)slot * sh->page_size;
}
static inline vaes_digest128_t *page_digest_ptr(tier_shard_t *sh, uint64_t lp) {
    return sh->digests + lp * sh->n_subpages;
}
static inline int is_pred_policy(pred_policy_t p) {
    return p == PRED_POLICY_PREDICTIVE || p == PRED_POLICY_HYBRID_H4;
}
static inline int is_resident_state(const tier_shard_t *sh, uint8_t st) {
    return (sh->engine == TIER_ENGINE_COPY)
               ? (st >= PG_RESIDENT_CLEAN)
               : (st == PG_RESIDENT_CLEAN || st == PG_RESIDENT_DIRTY);
}
static inline void wp_probe_update(tier_shard_t *sh, uint32_t tid, int was_dirty) {
    uint32_t idx = (tid * 2654435761u) >> 26;
    sh->tid_probe_ewma[idx] = (uint16_t)((sh->tid_probe_ewma[idx] * 3u + (was_dirty ? 1024u : 0u)) >> 2);
}
static inline uint16_t wp_probe_score(const tier_shard_t *sh, uint32_t tid) {
    return sh->tid_probe_ewma[(tid * 2654435761u) >> 26];
}

static inline void bm_set(slot_bm_t *bm, uint32_t s) {
    uint64_t bit = 1ULL << (s & 63u);
    if (!(bm->words[s >> 6] & bit)) { bm->words[s >> 6] |= bit; bm->count++; }
}

static inline int32_t bm_pop_one(slot_bm_t *bm, uint32_t pool_size) {
    if (bm->count == 0) return -1;
    uint32_t nw = (pool_size + 63u) >> 6;
    for (uint32_t w = 0; w < nw; w++) {
        if (bm->words[w]) {
            uint32_t b = (uint32_t)__builtin_ctzll(bm->words[w]);
            uint32_t s = (w << 6) + b;
            if (s < pool_size) { bm->words[w] &= ~(1ULL << b); bm->count--; return (int32_t)s; }
        }
    }
    return -1;
}

/* Find and pop the lowest contiguous run of `want` (2..16) set bits in O(nw) (~8 ns). */
static int32_t bm_pop_run(slot_bm_t *bm, uint32_t pool_size, uint32_t want) {
    if (want == 0 || want > MOVE_BATCH_MAX || bm->count < want) return -1;
    if (want == 1u) return bm_pop_one(bm, pool_size);
    uint64_t mask = (1ULL << want) - 1ULL;
    uint32_t nw = (pool_size + 63u) >> 6;
    for (uint32_t w = 0; w < nw; w++) {
        uint64_t cur = bm->words[w];
        if (!cur) continue;
        for (uint32_t b = 0; b + want <= 64u; b++) {
            uint32_t s = (w << 6) + b;
            if (s + want > pool_size) return -1;
            if (((cur >> b) & mask) == mask) {
                bm->words[w] &= ~(mask << b);
                bm->count -= want;
                return (int32_t)s;
            }
        }
        if (w + 1u < nw && bm->words[w + 1u]) {
            uint64_t nxt = bm->words[w + 1u];
            for (uint32_t b = 64u - want + 1u; b < 64u; b++) {
                uint32_t s = (w << 6) + b;
                if (s + want > pool_size) return -1;
                uint32_t lo_bits = 64u - b, hi_bits = want - lo_bits;
                uint64_t lo_mask = (1ULL << lo_bits) - 1ULL, hi_mask = (1ULL << hi_bits) - 1ULL;
                if (((cur >> b) & lo_mask) == lo_mask && (nxt & hi_mask) == hi_mask) {
                    bm->words[w] &= ~(lo_mask << b);
                    bm->words[w + 1u] &= ~hi_mask;
                    bm->count -= want;
                    return (int32_t)s;
                }
            }
        }
    }
    return -1;
}

static void q_push(tier_shard_t *sh, queue_id_t qid, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (m->q_id == (uint8_t)qid) return;
    pg_queue_t *q = &sh->queues[qid];
    m->q_prev = q->tail;
    m->q_next = -1;
    if (q->tail >= 0) sh->meta[q->tail].q_next = (int32_t)lp;
    else q->head = (int32_t)lp;
    q->tail = (int32_t)lp;
    m->q_id = (uint8_t)qid;
    q->count++;
}

static void q_remove(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (m->q_id == Q_NONE) return;
    pg_queue_t *q = &sh->queues[m->q_id];
    if (m->q_prev >= 0) sh->meta[m->q_prev].q_next = m->q_next;
    else q->head = m->q_next;
    if (m->q_next >= 0) sh->meta[m->q_next].q_prev = m->q_prev;
    else q->tail = m->q_prev;
    m->q_prev = m->q_next = -1;
    m->q_id = Q_NONE;
    if (q->count > 0) q->count--;
}

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void shard_signal_cmd_efd(const tier_shard_t *sh) {
    if (!sh || sh->cmd_efd < 0) return;
    uint64_t one = 1;
    for (int t = 0; t < 8; t++) {
        ssize_t w = write(sh->cmd_efd, &one, sizeof(one));
        if (w == (ssize_t)sizeof(one) || (w < 0 && errno != EINTR)) break;
    }
}

static inline void shard_inc_resident(tier_shard_t *sh) {
    sh->resident_pages++;
    if (sh->resident_pages > sh->stats.peak_resident_pages)
        sh->stats.peak_resident_pages = sh->resident_pages;
    uint64_t g = atomic_fetch_add_explicit(&sh->parent->global_resident_pages, 1u, memory_order_acq_rel) + 1u;
    uint64_t pk = atomic_load_explicit(&sh->parent->global_peak_resident_pages, memory_order_relaxed);
    while (g > pk &&
           !atomic_compare_exchange_weak_explicit(&sh->parent->global_peak_resident_pages, &pk, g,
                                                  memory_order_relaxed, memory_order_relaxed)) {}
    atomic_store_explicit(&sh->rebal_resident, sh->resident_pages, memory_order_relaxed);
}

static inline void shard_dec_resident(tier_shard_t *sh) {
    sh->resident_pages--;
    atomic_fetch_sub_explicit(&sh->parent->global_resident_pages, 1u, memory_order_release);
    atomic_store_explicit(&sh->rebal_resident, sh->resident_pages, memory_order_relaxed);
}

static inline void demote_clean_guard(tier_shard_t *sh) {
    uint64_t gcap = sh->l1_budget_pages / 2u;
    while (sh->queues[Q_CLEAN_GUARD].count > gcap && sh->queues[Q_CLEAN_GUARD].head >= 0) {
        uint64_t glp = (uint64_t)sh->queues[Q_CLEAN_GUARD].head;
        q_remove(sh, glp);
        q_push(sh, Q_CLEAN_OLD, glp);
    }
}

/* Kernel PTE detach / WP TLB shootdown is a happens-before barrier TSan cannot see. */
#if defined(__SANITIZE_THREAD__)
__attribute__((no_sanitize("thread")))
static void snapshot_detached_page(void *dst, const void *src, size_t len) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    for (size_t i = 0; i < len / sizeof(uint64_t); i++) d[i] = s[i];
}
#else
static inline void snapshot_detached_page(void *dst, const void *src, size_t len) {
    memcpy(dst, src, len);
}
#endif

static void block_async_signals(void) {
    sigset_t ss;
    sigfillset(&ss);
    sigdelset(&ss, SIGSEGV); sigdelset(&ss, SIGBUS); sigdelset(&ss, SIGFPE);
    sigdelset(&ss, SIGILL);  sigdelset(&ss, SIGABRT); sigdelset(&ss, SIGTRAP); sigdelset(&ss, SIGSYS);
    (void)pthread_sigmask(SIG_BLOCK, &ss, NULL);
}

/* ============================================================================
 * Pagemap Classification, Verified Unmap & Split-Folio Stitching
 * ============================================================================ */

/* Read raw /proc/self/pagemap entries for [addr, addr+len) (4 KiB-aligned).
 * Fails closed (-EIO) on invalid fd, alignment/overflow, short EOF, or syscall error. */
static int pagemap_read_range(int pm_fd, const void *addr, size_t len, uint64_t *entries, size_t n4k) {
    if (pm_fd < 0 || !addr || !entries || len == 0 || (len % 4096u) != 0) return -EIO;
    uintptr_t va = (uintptr_t)addr;
    if ((va & 4095u) != 0) return -EIO;
    size_t expect = len / 4096u;
    if (n4k < expect) return -EIO;
    uint64_t vpn = (uint64_t)(va >> 12);
    if (vpn > (uint64_t)INT64_MAX / sizeof(uint64_t)) return -EIO;
    off_t base_off = (off_t)(vpn * sizeof(uint64_t));
    size_t total = expect * sizeof(uint64_t);
    if (total > (size_t)((uint64_t)INT64_MAX - (uint64_t)base_off)) return -EIO;

    uint8_t *dst = (uint8_t *)entries;
    size_t done = 0;
    int eagain_tries = 0;
    while (done < total) {
        ssize_t r = pread(pm_fd, dst + done, total - done, base_off + (off_t)done);
        if (r > 0) { done += (size_t)r; eagain_tries = 0; continue; }
        if (r == 0) return -EIO;
        int e = errno;
        if (e == EINTR) continue;
        if (e == EAGAIN && ++eagain_tries < 8) { sched_yield(); continue; }
        return -EIO;
    }
    return 0;
}

#ifdef PAGEMAP_SCAN
/* Run PAGEMAP_SCAN ioctl with EINTR/EAGAIN retries; returns >=0 region count,
 * -EOPNOTSUPP (disabling pagemap_scan_ok) on ENOTTY/EINVAL/EOPNOTSUPP, or -EIO on error. */
static int pagemap_scan_ioctl(tier_shard_t *sh, struct pm_scan_arg *sa) {
    int eagain_tries = 0;
    for (;;) {
        int rc = ioctl(sh->pagemap_fd, PAGEMAP_SCAN, sa);
        if (rc >= 0) return rc;
        int e = errno;
        if (e == EINTR) continue;
        if (e == EAGAIN && ++eagain_tries < 8) { sched_yield(); continue; }
        if (e == ENOTTY || e == EINVAL || e == EOPNOTSUPP) {
            sh->pagemap_scan_ok = 0;
            return -EOPNOTSUPP;
        }
        return -EIO;
    }
}
#endif

static int probe_pagemap_scan_support(int pm_fd, const void *probe_addr) {
#ifdef PAGEMAP_SCAN
    if (pm_fd < 0 || !probe_addr || (((uintptr_t)probe_addr) & 4095u) != 0) return 0;
    struct page_region reg;
    for (int tries = 0; tries < 4; tries++) {
        struct pm_scan_arg sa = {
            .size = sizeof(sa), .start = (uint64_t)(uintptr_t)probe_addr,
            .end = (uint64_t)(uintptr_t)probe_addr + 4096u, .vec = (uint64_t)(uintptr_t)&reg,
            .vec_len = 1u, .max_pages = 1u,
            .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
            .return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
        };
        int rc = ioctl(pm_fd, PAGEMAP_SCAN, &sa);
        if (rc >= 0) return 1;
        if (errno == EINTR) continue;
        return 0;
    }
#else
    (void)pm_fd; (void)probe_addr;
#endif
    return 0;
}

static int pagemap_read_mapped_range(tier_shard_t *sh, const void *addr, size_t len,
                                     uint64_t *entries, size_t n4k) {
    if (!sh || sh->pagemap_fd < 0 || !addr || !entries || len == 0 || (len % 4096u) != 0)
        return -EIO;
    uintptr_t va = (uintptr_t)addr;
    if ((va & 4095u) != 0 || len > UINTPTR_MAX - va) return -EIO;
    size_t expect = len / 4096u;
    if (n4k < expect) return -EIO;
#ifdef PAGEMAP_SCAN
    if (sh->pagemap_scan_ok) {
        memset(entries, 0, expect * sizeof(uint64_t));
        uint64_t base = (uint64_t)va, cur = base, end = base + (uint64_t)len;
        struct page_region regs[64];
        while (cur < end) {
            struct pm_scan_arg sa = {
                .size = sizeof(sa), .start = cur, .end = end,
                .vec = (uint64_t)(uintptr_t)regs, .vec_len = 64u,
                .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
                .return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
            };
            int rc = pagemap_scan_ioctl(sh, &sa);
            if (rc == -EOPNOTSUPP) return pagemap_read_range(sh->pagemap_fd, addr, len, entries, n4k);
            if (rc < 0) return -EIO;
            for (int k = 0; k < rc; k++) {
                if (regs[k].start < base || regs[k].end > end || regs[k].start >= regs[k].end)
                    return -EIO;
                uint64_t bits = 0;
                if (regs[k].categories & PAGE_IS_PRESENT) bits |= PM_ENTRY_PRESENT;
                if (regs[k].categories & PAGE_IS_SWAPPED) bits |= PM_ENTRY_SWAPPED;
                size_t i0 = (size_t)((regs[k].start - base) >> 12);
                size_t i1 = (size_t)((regs[k].end - base) >> 12);
                for (size_t i = i0; i < i1; i++) entries[i] = bits;
            }
            if (sa.walk_end >= end) break;
            if (sa.walk_end <= cur) return -EIO;
            cur = sa.walk_end;
        }
        return 0;
    }
#endif
    return pagemap_read_range(sh->pagemap_fd, addr, len, entries, n4k);
}

static int range_mapped_pread(int pm_fd, const void *addr, size_t len, int want_all) {
    uint64_t pm[256];
    const uint8_t *p = (const uint8_t *)addr;
    for (size_t off = 0; off < len; ) {
        size_t chunk = len - off;
        if (chunk > 256u * 4096u) chunk = 256u * 4096u;
        size_t n4k = chunk / 4096u;
        if (pagemap_read_range(pm_fd, p + off, chunk, pm, n4k) != 0) return -1;
        for (size_t i = 0; i < n4k; i++) {
            int mapped = (pm[i] & PM_ENTRY_MAPPED) != 0;
            if (want_all && !mapped) return 0;
            if (!want_all && mapped) return 1;
        }
        off += chunk;
    }
    return want_all ? 1 : 0;
}

/* Returns 1 if EVERY 4 KiB page in [addr, addr+len) is mapped (present OR swapped), 0 if any pte_none, -1 err. */
static int range_all_mapped(tier_shard_t *sh, const void *addr, size_t len) {
    if (!sh || sh->pagemap_fd < 0 || !addr || len == 0 || (len % 4096u) != 0) return -1;
    uintptr_t va = (uintptr_t)addr;
    if ((va & 4095u) != 0 || len > UINTPTR_MAX - va) return -1;
#ifdef PAGEMAP_SCAN
    if (sh->pagemap_scan_ok) {
        uint64_t cur = (uint64_t)va, end = cur + (uint64_t)len;
        struct page_region regs[16];
        while (cur < end) {
            struct pm_scan_arg sa = {
                .size = sizeof(sa), .start = cur, .end = end,
                .vec = (uint64_t)(uintptr_t)regs, .vec_len = 16u,
                .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
                .return_mask = 0u, /* Coalesce PRESENT+SWAPPED; break on pte_none or VMA gap. */
            };
            int rc = pagemap_scan_ioctl(sh, &sa);
            if (rc == -EOPNOTSUPP) return range_mapped_pread(sh->pagemap_fd, addr, len, 1);
            if (rc < 0) return -1;
            if (rc == 0) return 0;
            for (int k = 0; k < rc; k++) {
                if (regs[k].start != cur) return 0;
                if (regs[k].end <= cur || regs[k].end > end) return -1;
                cur = regs[k].end;
            }
            if (cur < end && sa.walk_end >= end) return 0;
            if (sa.walk_end < cur) return -1;
        }
        return 1;
    }
#endif
    return range_mapped_pread(sh->pagemap_fd, addr, len, 1);
}

/* Returns 1 if ANY 4 KiB page in [addr, addr+len) is mapped (present OR swapped), 0 if all pte_none, -1 err. */
static int range_any_mapped(tier_shard_t *sh, const void *addr, size_t len) {
    if (!sh || sh->pagemap_fd < 0 || !addr || len == 0 || (len % 4096u) != 0) return -1;
    uintptr_t va = (uintptr_t)addr;
    if ((va & 4095u) != 0 || len > UINTPTR_MAX - va) return -1;
#ifdef PAGEMAP_SCAN
    if (sh->pagemap_scan_ok) {
        uint64_t cur = (uint64_t)va, end = cur + (uint64_t)len;
        struct page_region reg;
        while (cur < end) {
            struct pm_scan_arg sa = {
                .size = sizeof(sa), .start = cur, .end = end,
                .vec = (uint64_t)(uintptr_t)&reg, .vec_len = 1u, .max_pages = 1u,
                .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
                .return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
            };
            int rc = pagemap_scan_ioctl(sh, &sa);
            if (rc == -EOPNOTSUPP) return range_mapped_pread(sh->pagemap_fd, addr, len, 0);
            if (rc < 0) return -1;
            if (rc > 0) return 1;
            if (sa.walk_end >= end) return 0;
            if (sa.walk_end <= cur) return -1;
            cur = sa.walk_end;
        }
        return 0;
    }
#endif
    return range_mapped_pread(sh->pagemap_fd, addr, len, 0);
}

/* M3 / M8 / M-1: Retry MADV_DONTNEED (whole-range then per-4K) and verify zero pages mapped via pagemap. */
static int unmap_range_verified(void *addr, size_t len, tier_shard_t *sh) {
    if (!addr || len == 0) return 0;
    uint64_t err_cnt = 0;
    for (int attempt = 0; attempt < 4; attempt++) {
        if (madvise(addr, len, MADV_DONTNEED) == 0) {
            if (range_any_mapped(sh, addr, len) == 0) {
                if (err_cnt && sh) sh->stats.io_errors += err_cnt;
                return 0;
            }
        } else {
            err_cnt++;
            int e = errno;
            if (e != EAGAIN && e != EINTR && e != ENOMEM) break;
        }
        if (attempt >= 1) sched_yield();
    }
    uint8_t *p = (uint8_t *)addr;
    uint64_t pm[256];
    for (size_t off = 0; off < len; ) {
        size_t chunk = len - off;
        if (chunk > 256u * 4096u) chunk = 256u * 4096u;
        size_t n4k = chunk / 4096u;
        int pm_ok = (sh && sh->pagemap_fd >= 0 &&
                     pagemap_read_mapped_range(sh, p + off, chunk, pm, n4k) == 0);
        for (size_t i = 0; i < n4k; i++) {
            if (pm_ok && (pm[i] & PM_ENTRY_MAPPED) == 0) continue;
            for (int t = 0; t < 4; t++) {
                if (madvise(p + off + i * 4096u, 4096u, MADV_DONTNEED) == 0) break;
                err_cnt++;
                int e = errno;
                if (e != EAGAIN && e != EINTR && e != ENOMEM) break;
                sched_yield();
            }
        }
        off += chunk;
    }
    if (range_any_mapped(sh, addr, len) == 0) {
        if (err_cnt && sh) sh->stats.io_errors += err_cnt;
        return 0;
    }
    if (sh) sh->stats.io_errors += (err_cnt ? err_cnt : 1u);
    return -EIO;
}

/* F2 / M-1: Snapshot a uffd-registered folio via pagemap (copies present & swapped, zeroes pte_none holes). */
static int snapshot_arena_folio_safe(tier_shard_t *sh, uint8_t *dst, const uint8_t *src, size_t page_size) {
    if (!sh || sh->pagemap_fd < 0 || !dst || !src || page_size == 0 || (page_size % 4096u) != 0)
        return -EIO;
    size_t n4k = page_size / 4096u;
    uint64_t stack_pm[512], *pm = stack_pm;
    if (n4k > 512u && !(pm = malloc(n4k * sizeof(uint64_t)))) return -EIO;
    if (pagemap_read_mapped_range(sh, src, page_size, pm, n4k) != 0) {
        if (pm != stack_pm) free(pm);
        return -EIO;
    }
    for (size_t i = 0; i < n4k; ) {
        int mapped = (pm[i] & PM_ENTRY_MAPPED) != 0;
        size_t j = i + 1u;
        while (j < n4k && (((pm[j] & PM_ENTRY_MAPPED) != 0) == mapped)) j++;
        size_t off = i * 4096u, run_bytes = (j - i) * 4096u;
        if (mapped) snapshot_detached_page(dst + off, src + off, run_bytes);
        else memset(dst + off, 0, run_bytes);
        i = j;
    }
    if (pm != stack_pm) free(pm);
    return 0;
}

/* B2 / B3 / F7 / M-1: Stitch a split folio whose [rb_local, fwd_local) lives in dst_folio and
 * complement in src_folio via pagemap classification. Returns 0 all mapped, 1 hole zeroed, -EFAULT err. */
static int stitch_split_folio(tier_shard_t *sh, uint8_t *out_buf, const uint8_t *src_folio,
                              const uint8_t *dst_folio, size_t page_size,
                              size_t rb_local, size_t fwd_local) {
    if (!sh || sh->pagemap_fd < 0 || !out_buf || !src_folio || !dst_folio ||
        page_size == 0 || (page_size % 4096u) != 0)
        return -EFAULT;
    size_t n4k = page_size / 4096u;
    uint64_t stack_src[256], stack_dst[256], *pm_src = stack_src, *pm_dst = stack_dst;
    if (n4k > 256u) {
        pm_src = malloc(n4k * sizeof(uint64_t));
        pm_dst = malloc(n4k * sizeof(uint64_t));
        if (!pm_src || !pm_dst) { free(pm_src); free(pm_dst); return -EFAULT; }
    }
    int ok = (pagemap_read_mapped_range(sh, src_folio, page_size, pm_src, n4k) == 0 &&
              pagemap_read_mapped_range(sh, dst_folio, page_size, pm_dst, n4k) == 0);
    if (!ok) {
        if (pm_src != stack_src) free(pm_src);
        if (pm_dst != stack_dst) free(pm_dst);
        return -EFAULT;
    }
    int saw_hole = 0;
    for (size_t i = 0; i < n4k; i++) {
        size_t off = i * 4096u;
        int expect_dst = (off >= rb_local && off < fwd_local);
        uint64_t e1 = expect_dst ? pm_dst[i] : pm_src[i];
        uint64_t e2 = expect_dst ? pm_src[i] : pm_dst[i];
        const uint8_t *primary = (expect_dst ? dst_folio : src_folio) + off;
        const uint8_t *alt = (expect_dst ? src_folio : dst_folio) + off;
        if (e1 & PM_ENTRY_MAPPED) snapshot_detached_page(out_buf + off, primary, 4096u);
        else if (e2 & PM_ENTRY_MAPPED) snapshot_detached_page(out_buf + off, alt, 4096u);
        else { memset(out_buf + off, 0, 4096u); saw_hole = 1; }
    }
    if (pm_src != stack_src) free(pm_src);
    if (pm_dst != stack_dst) free(pm_dst);
    return saw_hole ? 1 : 0;
}

/* ============================================================================
 * UFFD Primitives, C1 Ghost-WP Gateway & Aligned Heap Rescue List
 * ============================================================================ */

static int uffd_ioctl_retry(int uffd, unsigned long req, void *arg) {
    for (int tries = 0; tries < UFFD_MAX_RETRIES; tries++) {
        if (ioctl(uffd, req, arg) == 0) return 0;
        int err = errno;
        if (err == EINTR || err == EAGAIN) { if (tries >= 8) sched_yield(); continue; }
        return -err;
    }
    return -EAGAIN;
}

static int uffd_wake_page(tier_shard_t *sh, uint64_t lp) {
    struct uffdio_range r = {.start = (uint64_t)(uintptr_t)page_addr_l(sh, lp), .len = sh->page_size};
    return uffd_ioctl_retry(sh->uffd_a, UFFDIO_WAKE, &r);
}

static int uffd_wp_page(tier_shard_t *sh, uint64_t lp, int enable_wp) {
    struct uffdio_writeprotect wp = {
        .range = {.start = (uint64_t)(uintptr_t)page_addr_l(sh, lp), .len = sh->page_size},
        .mode = enable_wp ? UFFDIO_WRITEPROTECT_MODE_WP : 0,
    };
    return uffd_ioctl_retry(sh->uffd_a, UFFDIO_WRITEPROTECT, &wp);
}

static int uffd_copy_range(int uffd, uint64_t dst_b, uint64_t src_b, size_t len, int arm_wp,
                           tier_shard_t *err_sh, int *out_unmap_failed) {
    if (out_unmap_failed) *out_unmap_failed = 0;
    size_t done = 0;
    int tries = 0;
    while (done < len) {
        struct uffdio_copy cp = {
            .dst = dst_b + done, .src = src_b + done, .len = len - done,
            .mode = (arm_wp ? UFFDIO_COPY_MODE_WP : 0) | UFFDIO_COPY_MODE_DONTWAKE,
        };
        if (ioctl(uffd, UFFDIO_COPY, &cp) == 0) {
            done += (cp.copy > 0 && (size_t)cp.copy <= len - done) ? (size_t)cp.copy : (len - done);
            tries = 0;
            continue;
        }
        int err = errno;
        if (cp.copy > 0 && (size_t)cp.copy <= len - done) { done += (size_t)cp.copy; tries = 0; }
        if ((err == EAGAIN || err == EINTR) && ++tries < UFFD_MAX_RETRIES) {
            if (tries >= 8) sched_yield();
            continue;
        }
        if (err == EEXIST && done == 0) return 1;
        if (done > 0 && unmap_range_verified((void *)(uintptr_t)dst_b, len, err_sh) != 0 && out_unmap_failed)
            *out_unmap_failed = 1;
        return -err;
    }
    return 0;
}

static int uffd_move_once(int uffd, uint64_t dst_b, uint64_t src_b, size_t len,
                          uint64_t extra_mode, size_t *out_done) {
    size_t done = 0;
    int tries = 0;
    while (done < len) {
        struct uffdio_move mv = {
            .dst = dst_b + done, .src = src_b + done, .len = len - done,
            .mode = UFFDIO_MOVE_MODE_DONTWAKE | extra_mode,
        };
        if (ioctl(uffd, UFFDIO_MOVE, &mv) == 0) {
            done += (mv.move > 0 && (size_t)mv.move <= len - done) ? (size_t)mv.move : (len - done);
            tries = 0;
            continue;
        }
        int err = errno;
        if (mv.move > 0 && (size_t)mv.move <= len - done) { done += (size_t)mv.move; tries = 0; }
        if ((err == EAGAIN || err == EINTR) && ++tries < UFFD_MAX_RETRIES) {
            if (tries >= 8) sched_yield();
            continue;
        }
        if (out_done) *out_done = done;
        return (err == EEXIST && done == 0) ? 1 : -err;
    }
    if (out_done) *out_done = len;
    return 0;
}

static int uffd_move_range(int uffd_dst, int uffd_src, uint64_t dst_b, uint64_t src_b,
                           size_t len, int wake_src_on_rb, uint64_t extra_mode,
                           int *out_rb_failed, size_t *out_fwd_bytes, size_t *out_rb_bytes) {
    if (out_rb_failed) *out_rb_failed = 0;
    if (out_fwd_bytes) *out_fwd_bytes = 0;
    if (out_rb_bytes) *out_rb_bytes = 0;
    size_t done = 0;
    int rc = uffd_move_once(uffd_dst, dst_b, src_b, len, extra_mode, &done);
    if (out_fwd_bytes) *out_fwd_bytes = done;
    if (rc == 0 || rc == 1 || done == 0) return rc;

    /* Partial UFFDIO_MOVE failure: atomically reverse-move [0, done) back from dst_b to src_b! */
    size_t rb_done = 0;
    int rb_rc = uffd_move_once(uffd_src, src_b, dst_b, done, extra_mode, &rb_done);
    if (out_rb_bytes) *out_rb_bytes = rb_done;
    if (wake_src_on_rb && rb_done > 0) {
        struct uffdio_range wr = {.start = src_b, .len = rb_done};
        (void)uffd_ioctl_retry(uffd_src, UFFDIO_WAKE, &wr);
    }
    if ((rb_rc != 0 || rb_done < done) && out_rb_failed) *out_rb_failed = 1;
    return rc;
}

/* Zero-fill ONLY genuine pte_none 4 KiB holes in [base_ptr, base_ptr+len) via uffd. */
static int zero_fill_holes_4k(tier_shard_t *sh, int uffd, uint8_t *base_ptr, size_t len,
                              int arm_wp, int record_cap_err, int *out_filled) {
    if (out_filled) *out_filled = 0;
    uint64_t pm[256];
    for (size_t off = 0; off < len; ) {
        size_t chunk = len - off;
        if (chunk > 256u * 4096u) chunk = 256u * 4096u;
        size_t n4k = chunk / 4096u;
        if (pagemap_read_mapped_range(sh, base_ptr + off, chunk, pm, n4k) != 0) {
            if (record_cap_err) { sh->stats.io_errors++; sh->stats.capacity_refusals++; }
            return -1;
        }
        for (size_t i = 0; i < n4k; i++) {
            if ((pm[i] & PM_ENTRY_MAPPED) == 0) {
                int uf = 0;
                int crc = uffd_copy_range(uffd, (uint64_t)(uintptr_t)(base_ptr + off + i * 4096u),
                                          (uint64_t)(uintptr_t)sh->parent->zero_buf,
                                          4096u, arm_wp, sh, &uf);
                if (crc < 0 || (crc != 0 && uffd == sh->uffd_e)) {
                    if (record_cap_err) { sh->stats.io_errors++; sh->stats.capacity_refusals++; }
                    return -1;
                }
                if (crc == 0 && out_filled) *out_filled = 1;
            }
        }
        off += chunk;
    }
    return 0;
}

static inline void ghost_mark_nonres(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (!(m->flags & FL_GHOST_MAPPED)) { m->flags |= FL_GHOST_MAPPED; sh->ghost_nonres_pages++; }
}

static inline void ghost_clear_nonres(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (m->flags & FL_GHOST_MAPPED) {
        m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        if (sh->ghost_nonres_pages > 0) sh->ghost_nonres_pages--;
    }
}

/* C1: Single gateway for EVERY FL_GHOST_MAPPED transition (eviction AND all install paths).
 * Requires UFFDIO_WRITEPROTECT(mode=WP) == 0 BEFORE marking FL_GHOST_MAPPED so no woken
 * writer can ever mutate a ghost subpage without trapping on WP.
 * Returns: 0 if fully unmapped (pte_none), 1 if WP-verified FL_GHOST_MAPPED armed, -EIO if both failed. */
static int enter_ghost_wp_verified(tier_shard_t *sh, uint64_t lp, int as_nonres) {
    page_meta_t *m = &sh->meta[lp];
    if (uffd_wp_page(sh, lp, 1) == 0) {
        if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
            if (as_nonres) ghost_clear_nonres(sh, lp); else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
            return 0;
        }
        if (as_nonres) ghost_mark_nonres(sh, lp); else m->flags |= FL_GHOST_MAPPED;
        return 1;
    }
    if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
        if (as_nonres) ghost_clear_nonres(sh, lp); else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        return 0;
    }
    sh->stats.io_errors++;
    sh->sticky_data_loss = 1;
    if (as_nonres) ghost_clear_nonres(sh, lp); else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
    return -EIO;
}

static void ghost_transition_nonres_to_res_or_clear(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (!(m->flags & FL_GHOST_MAPPED)) { m->state = PG_ON_SSD; return; }
    if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
        ghost_clear_nonres(sh, lp);
        m->state = PG_ON_SSD;
        return;
    }
    if (sh->ghost_nonres_pages > 0) sh->ghost_nonres_pages--;
    if (uffd_wp_page(sh, lp, 1) != 0) {
        sh->stats.io_errors++;
        sh->sticky_data_loss = 1;
        m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        m->flags |= FL_KNOWN_DIRTY;
    }
    m->state = PG_RESIDENT_CLEAN;
    q_push(sh, Q_CLEAN_OLD, lp);
    shard_inc_resident(sh);
}

static void ghost_finish_move_install_fail(tier_shard_t *sh, uint64_t lp, int mapped_unprotected) {
    page_meta_t *m = &sh->meta[lp];
    if (m->flags & FL_GHOST_MAPPED) { ghost_transition_nonres_to_res_or_clear(sh, lp); return; }
    if (mapped_unprotected) {
        sh->sticky_data_loss = 1;
        m->flags |= FL_KNOWN_DIRTY;
        m->state = PG_RESIDENT_CLEAN;
        q_push(sh, Q_CLEAN_OLD, lp);
        shard_inc_resident(sh);
        return;
    }
    m->state = PG_ON_SSD;
}

/* C1/M3: Park a COPY folio after enter_ghost_wp_verified(); add_res=1 when transitioning from non-resident. */
static void copy_park_after_unmap_fail(tier_shard_t *sh, uint64_t lp, int grc, int add_res, int count_dirty_ev) {
    page_meta_t *m = &sh->meta[lp];
    if (grc == 0) {
        m->state = PG_ON_SSD;
        m->flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_WP_STUCK | FL_WP_PROBE);
        if (!add_res) shard_dec_resident(sh);
        if (count_dirty_ev) sh->stats.evictions_dirty++;
    } else {
        m->state = (grc > 0) ? PG_RESIDENT_CLEAN : PG_RESIDENT_DIRTY;
        q_push(sh, (grc > 0) ? Q_CLEAN_OLD : Q_DIRTY, lp);
        if (add_res) shard_inc_resident(sh);
    }
}

static rescue_heap_node_t *rescue_heap_find(tier_shard_t *sh, uint64_t lp) {
    for (rescue_heap_node_t *cur = sh->rescue_heap_head; cur; cur = cur->next)
        if (cur->lp == lp) return cur;
    return NULL;
}

static int rescue_heap_put(tier_shard_t *sh, uint64_t lp, const uint8_t *buf) {
    rescue_heap_node_t *ex = rescue_heap_find(sh, lp);
    if (ex) { memcpy(ex->buf, buf, sh->page_size); return 0; }
    rescue_heap_node_t *nd = malloc(sizeof(*nd));
    if (!nd) return -ENOMEM;
    uint8_t *hbuf = NULL;
    if (posix_memalign((void **)&hbuf, 4096, sh->page_size) != 0 || !hbuf) { free(nd); return -ENOMEM; }
    memcpy(hbuf, buf, sh->page_size);
    nd->lp = lp; nd->buf = hbuf; nd->next = sh->rescue_heap_head;
    sh->rescue_heap_head = nd;
    sh->rescue_heap_count++;
    return 0;
}

static void rescue_heap_remove(tier_shard_t *sh, uint64_t lp) {
    for (rescue_heap_node_t **pp = &sh->rescue_heap_head; *pp; pp = &(*pp)->next) {
        if ((*pp)->lp == lp) {
            rescue_heap_node_t *del = *pp;
            *pp = del->next;
            free(del->buf); free(del);
            if (sh->rescue_heap_count > 0) sh->rescue_heap_count--;
            return;
        }
    }
}

static void rescue_heap_destroy_all(tier_shard_t *sh) {
    for (rescue_heap_node_t *cur = sh->rescue_heap_head; cur; ) {
        rescue_heap_node_t *nxt = cur->next;
        free(cur->buf); free(cur);
        cur = nxt;
    }
    sh->rescue_heap_head = NULL;
    sh->rescue_heap_count = 0;
}

/* ============================================================================
 * Runtime Every-Step Invariant Checker (#ifdef MEMTIER_DEBUG_INVARIANTS)
 * ============================================================================ */
#ifdef MEMTIER_DEBUG_INVARIANTS
#define INV_CHECK(c, fmt, ...) do { if (!(c)) { \
    fprintf(stderr, "INVARIANT FAIL [shard=%u %s:%d]: " fmt "\n", sh->shard_id, __FILE__, __LINE__, ##__VA_ARGS__); abort(); \
} } while (0)

static void shard_check_invariants(const tier_shard_t *sh) {
    uint64_t c_res = 0, c_fetch = 0, c_wb = 0, c_rd = 0, c_resc = 0;
    uint64_t c_resc_heap = 0, c_ghost_nonres = 0, c_batch_w = 0, c_warm_pin = 0, q_exp[Q_NUM] = {0};
    uint8_t seen[4096];
    int chk_s = (sh->pool_size <= sizeof(seen));
    if (chk_s) memset(seen, 0, sh->pool_size);

    for (uint64_t p = 0; p < sh->num_pages; p++) {
        const page_meta_t *m = &sh->meta[p];
        INV_CHECK(m->state <= PG_CLEANING && m->q_id < Q_NUM, "I-1/13 lp=%llu", (unsigned long long)p);
        q_exp[m->q_id]++;
        int wb = (m->flags & FL_WB_IN_FLIGHT) != 0;
        if (m->state == PG_EVICTING_DIRTY || m->state == PG_CLEANING) INV_CHECK(wb, "I-2");
        if (wb) {
            INV_CHECK(m->wb_slot >= 0 && (uint32_t)m->wb_slot < sh->pool_size, "I-3/4");
            c_wb++;
            if (chk_s) { INV_CHECK(!seen[m->wb_slot], "I-10 wb dup"); seen[m->wb_slot] = 1; }
        } else INV_CHECK(m->wb_slot == -1, "I-4 stray wb");

        if (m->state == PG_STAGED_READY && (m->flags & FL_RESCUE_HEAP)) {
            INV_CHECK(m->rd_slot == -1 && m->q_id == Q_RESCUE && !(m->flags & FL_RESCUE_SLOT), "I-5 rescue_heap");
            c_resc_heap++;
        } else if (m->state == PG_FETCHING || m->state == PG_STAGED_READY) {
            INV_CHECK(!(m->flags & FL_RESCUE_HEAP), "I-5 stray heap flag");
            INV_CHECK(m->rd_slot >= 0 && (uint32_t)m->rd_slot < sh->pool_size, "I-5 rd_slot");
            if (m->flags & FL_RESCUE_SLOT) c_resc++; else c_rd++;
            if (chk_s) { INV_CHECK(!seen[m->rd_slot], "I-10 rd dup"); seen[m->rd_slot] = 1; }
        } else {
            INV_CHECK(m->rd_slot == -1 && !(m->flags & FL_RESCUE_HEAP), "I-5 stray rd/heap");
        }

        if (m->state == PG_FETCHING) c_fetch++;
        if (m->flags & FL_BATCH_WAITER) c_batch_w++;
        c_warm_pin += (uint64_t)m->warm_pin;
        int is_res = is_resident_state(sh, m->state);
        if (is_res) c_res++;
        if (m->flags & FL_GHOST_MAPPED) {
            if (!is_res) {
                INV_CHECK(m->state == PG_STAGED_READY && m->q_id == Q_RESCUE, "I-ghost nonres state");
                c_ghost_nonres++;
            }
            /* C1 invariant: every present 4 KiB subpage of a FL_GHOST_MAPPED folio MUST be WP-armed! */
            if (sh->pagemap_fd >= 0) {
                uint64_t pm[256];
                const uint8_t *base_p = (const uint8_t *)page_addr_l(sh, p);
                for (size_t off = 0; off < sh->page_size; ) {
                    size_t chunk = sh->page_size - off;
                    if (chunk > 256u * 4096u) chunk = 256u * 4096u;
                    size_t n4k = chunk / 4096u;
                    if (pagemap_read_range(sh->pagemap_fd, base_p + off, chunk, pm, n4k) != 0) break;
                    for (size_t i = 0; i < n4k; i++) {
                        if (pm[i] & PM_ENTRY_PRESENT) {
                            INV_CHECK((pm[i] & PM_ENTRY_UFFD_WP) != 0,
                                      "I-ghost writable subpage lp=%llu off=%zu pm=0x%llx",
                                      (unsigned long long)p, off + i * 4096u, (unsigned long long)pm[i]);
                        }
                    }
                    off += chunk;
                }
            }
        }
    }
    INV_CHECK(c_wb == sh->wb_in_flight_count && c_fetch == sh->fetching_count, "I-4/6");
    INV_CHECK(c_rd == sh->read_slots_used && c_resc == sh->rescue_slots_used, "I-8 rd/resc");
    INV_CHECK(c_resc_heap == sh->rescue_heap_count, "I-8 resc_heap");
    uint64_t list_heap = 0;
    for (const rescue_heap_node_t *cur = sh->rescue_heap_head; cur; cur = cur->next) {
        INV_CHECK(cur->lp < sh->num_pages && cur->buf != NULL &&
                  (sh->meta[cur->lp].flags & FL_RESCUE_HEAP) != 0, "I-8 heap node");
        list_heap++;
    }
    INV_CHECK(list_heap == sh->rescue_heap_count, "I-8 heap list len");
    INV_CHECK(c_ghost_nonres == sh->ghost_nonres_pages, "I-ghost cnt");
    INV_CHECK(sh->read_slots_used <= sh->read_slot_cap && c_res == sh->resident_pages &&
              c_res + c_ghost_nonres <= sh->l1_budget_pages,
              "I-9/11/12 res=%llu ghost=%llu l1=%llu",
              (unsigned long long)c_res, (unsigned long long)c_ghost_nonres,
              (unsigned long long)sh->l1_budget_pages);
    INV_CHECK(sh->l1_budget_pages >= sh->l1_budget_min &&
              sh->l1_budget_pages <= sh->parent->total_l1_budget_pages,
              "l1_budget bounds cur=%llu min=%llu tot=%llu",
              (unsigned long long)sh->l1_budget_pages,
              (unsigned long long)sh->l1_budget_min,
              (unsigned long long)sh->parent->total_l1_budget_pages);
    if (!sh->parent->dynamic_lending_enabled) {
        INV_CHECK(sh->l1_budget_pages * sh->page_size + sh->l15_dram_bytes <=
                  sh->shard_budget_pages * sh->page_size, "L1+L1.5 budget cap");
    } else {
        uint64_t g_res = atomic_load_explicit(&sh->parent->global_resident_pages, memory_order_acquire);
        uint64_t g_pk = atomic_load_explicit(&sh->parent->global_peak_resident_pages, memory_order_acquire);
        INV_CHECK(g_res <= sh->parent->total_l1_budget_pages,
                  "global_res=%llu > total_l1=%llu",
                  (unsigned long long)g_res, (unsigned long long)sh->parent->total_l1_budget_pages);
        INV_CHECK(g_pk * sh->page_size + sh->parent->total_l15_dram_bytes <=
                  sh->parent->dram_budget_pages * sh->page_size,
                  "global_peak*ps+l15 > dram_budget");
    }
    {
        size_t tot_binf = 0, c_warm_jobs = 0;
        uint64_t exp_warm_pin = 0;
        for (const shard_batch_job_t *j = sh->batch_active_head; j; j = j->next) {
            size_t cp = 0, ci = 0;
            if (j->is_warm) {
                INV_CHECK(j->warm_pinned == 1u && j->warm_order != NULL, "active warm job missing pin/order");
                c_warm_jobs++;
                exp_warm_pin += (uint64_t)j->count;
            } else {
                INV_CHECK(j->warm_pinned == 0u, "non-warm job has warm_pinned");
            }
            for (size_t idx = 0; idx < j->count; idx++) {
                INV_CHECK(j->lps[idx] < sh->num_pages, "batch lp oob");
                if (j->is_warm) {
                    INV_CHECK(j->warm_order[idx] < sh->num_pages, "warm_order lp oob");
                    INV_CHECK(sh->meta[j->lps[idx]].warm_pin > 0u,
                              "warm job page missing warm_pin lp=%llu",
                              (unsigned long long)j->lps[idx]);
                }
                if (j->item_state[idx] == BATCH_ITEM_PENDING) cp++;
                else if (j->item_state[idx] == BATCH_ITEM_INFLIGHT) {
                    ci++;
                    INV_CHECK((sh->meta[j->lps[idx]].flags & FL_BATCH_WAITER) != 0,
                              "batch inflight missing FL_BATCH_WAITER lp=%llu",
                              (unsigned long long)j->lps[idx]);
                }
            }
            INV_CHECK(cp == j->pending_cnt && ci == j->inflight_cnt, "batch job counts");
            tot_binf += ci;
        }
        INV_CHECK(tot_binf == sh->batch_inflight_total, "batch_inflight_total");
        INV_CHECK(c_warm_jobs == sh->warm_jobs_active, "warm_jobs_active mismatch");
        INV_CHECK(c_warm_pin == exp_warm_pin, "warm_pin sum=%llu != exp=%llu",
                  (unsigned long long)c_warm_pin, (unsigned long long)exp_warm_pin);
        if (tot_binf == 0) INV_CHECK(c_batch_w == 0, "stray FL_BATCH_WAITER cnt=%llu", (unsigned long long)c_batch_w);
    }
    if (sh->engine == TIER_ENGINE_COPY) {
        INV_CHECK(io_engine_free_count(sh->io) + sh->read_slots_used + sh->wb_in_flight_count == sh->pool_size, "I-8 copy");
    } else {
        uint32_t fb_pop = 0, eb_pop = 0;
        uint64_t c_pois = 0;
        for (uint32_t w = 0; w < POOL_BM_WORDS; w++) {
            fb_pop += (uint32_t)__builtin_popcountll(sh->full_bm.words[w]);
            eb_pop += (uint32_t)__builtin_popcountll(sh->empty_bm.words[w]);
            INV_CHECK((sh->full_bm.words[w] & sh->empty_bm.words[w]) == 0, "I-8 bm overlap");
        }
        for (uint32_t s = 0; s < sh->pool_size; s++) {
            if (sh->slot_poisoned && sh->slot_poisoned[s]) {
                uint64_t bit = 1ULL << (s & 63u);
                INV_CHECK(!sh->slot_in_use[s] && !(sh->full_bm.words[s >> 6] & bit) &&
                          !(sh->empty_bm.words[s >> 6] & bit), "I-8 poisoned overlap");
                if (chk_s) INV_CHECK(!seen[s], "I-8 poisoned seen");
                c_pois++;
            }
        }
        INV_CHECK(c_pois == sh->poisoned_slots_count, "I-8 poisoned cnt");
        INV_CHECK(fb_pop == sh->full_bm.count && eb_pop == sh->empty_bm.count, "I-8 bm count");
        uint64_t tot = (uint64_t)sh->full_bm.count + (uint64_t)sh->empty_bm.count +
                       sh->read_slots_used + sh->wb_in_flight_count + sh->rescue_slots_used +
                       sh->poisoned_slots_count;
        INV_CHECK(tot == sh->pool_size, "I-8 move tot=%llu pool=%u", (unsigned long long)tot, sh->pool_size);
    }
    for (int qid = 1; qid < Q_NUM; qid++) {
        const pg_queue_t *q = &sh->queues[qid];
        INV_CHECK(q->count == q_exp[qid], "I-13 cnt q=%d", qid);
        uint64_t n = 0; int32_t prev = -1, cur = q->head;
        while (cur >= 0) {
            INV_CHECK(n < sh->num_pages && sh->meta[cur].q_id == qid && sh->meta[cur].q_prev == prev, "I-13 link");
            prev = cur; cur = sh->meta[cur].q_next; n++;
        }
        INV_CHECK(n == q->count && prev == q->tail, "I-13 tail q=%d", qid);
    }
}
#else
static inline void shard_check_invariants(const tier_shard_t *sh) { (void)sh; }
#endif

/* ============================================================================
 * Shared I/O Seam, Backoff, Victim Selection & Unified Slot Allocator
 * ============================================================================ */

static void drain_cqes(tier_shard_t *sh);
static void process_ready_installs(tier_shard_t *sh);
static void enforce_budget(tier_shard_t *sh, uint64_t target_max, uint64_t prot, int for_evict_all);
static void batch_notify_page(tier_shard_t *sh, uint64_t lp, int outcome);
static void shard_apply_budget_handoff(tier_shard_t *sh);

static int flush_io_shard(tier_shard_t *sh) {
    for (int t = 0; t < 8; t++) {
        int rc = io_engine_flush(sh->io);
        if (rc == 0) return 0;
        if (rc == -EAGAIN || rc == -EBUSY) { drain_cqes(sh); continue; }
        sh->stats.io_errors++;
        return rc;
    }
    return -EAGAIN;
}

/* Bounded background writeback concurrency: halve proactive writebacks while demand
 * reads or ready installs are active so dirty flushes never stall foreground page-ins. */
static inline uint32_t active_bg_wb_cap(const tier_shard_t *sh) {
    uint32_t base_cap = sh->proactive_wb_cap;
    if (sh->fetching_count > 0 || sh->queues[Q_INSTALL].count > 0) {
        uint32_t half_res = (sh->wb_reserve / 2u > 1u) ? (sh->wb_reserve / 2u) : 1u;
        uint32_t half_pro = (base_cap / 2u > 1u) ? (base_cap / 2u) : 1u;
        return (half_res < half_pro) ? half_res : half_pro;
    }
    return base_cap;
}

/* Event-driven backoff for transient stalls: wakes immediately on CQE, control cmd, or peer fault. */
static void shard_backoff_wait_us(tier_shard_t *sh, uint32_t timeout_us) {
    if (!sh || timeout_us == 0u) return;
    if (sh->engine == TIER_ENGINE_MOVE && sh->uffd_poll_armed && sh->cmd_poll_armed) {
        int rc = io_engine_wait_cqes_timeout(sh->io, 1u, timeout_us);
        if (rc >= 0 || rc == -ETIME || rc == -EINTR) return;
    }
    struct pollfd pfds[3];
    nfds_t nf = 0;
    int io_fd = io_engine_fd(sh->io);
    if (io_fd >= 0) pfds[nf++] = (struct pollfd){.fd = io_fd, .events = POLLIN};
    if (sh->cmd_efd >= 0) pfds[nf++] = (struct pollfd){.fd = sh->cmd_efd, .events = POLLIN};
    if (sh->uffd_a >= 0) pfds[nf++] = (struct pollfd){.fd = sh->uffd_a, .events = POLLIN};
    if (nf == 0) { sched_yield(); return; }
    int ms = (int)((timeout_us + 999u) / 1000u);
    if (ms < 1) ms = 1;
    if (poll(pfds, nf, ms) < 0 && errno != EINTR) sched_yield();
}

static int wait_and_drain_io(tier_shard_t *sh, int wait_ms) {
    int rc = flush_io_shard(sh);
    drain_cqes(sh);
    if (wait_ms > 0) {
        if (sh->engine == TIER_ENGINE_COPY) {
            struct pollfd pfd = {.fd = io_engine_fd(sh->io), .events = POLLIN};
            while (poll(&pfd, 1, wait_ms) < 0 && errno == EINTR) {}
            drain_cqes(sh);
        } else if (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) {
            (void)io_engine_wait_cqes_timeout(sh->io, 1u, (uint32_t)wait_ms * 1000u);
            drain_cqes(sh);
        }
    }
    return rc;
}

static int64_t pick_victim(const tier_shard_t *sh, queue_id_t qid, uint64_t prot, int skip_wb, int skip_warm) {
    int32_t cur = sh->queues[qid].head;
    int64_t best = -1;
    int32_t best_p = INT32_MIN;
    for (int k = 0; cur >= 0 && k < 4; ) {
        uint64_t lp = (uint64_t)cur;
        cur = sh->meta[lp].q_next;
        if (lp == prot || (skip_wb && (sh->meta[lp].flags & FL_WB_IN_FLIGHT)) ||
            (skip_warm && sh->meta[lp].warm_pin > 0u)) continue;
        int32_t pr = predictor_evict_priority(sh->pred, local_to_global(sh, lp));
        if (best < 0 || pr > best_p) { best_p = pr; best = (int64_t)lp; }
        k++;
    }
    return best;
}

/* Return 1 if at least one non-prot, non-warm-pinned eviction candidate exists in resident queues. */
static int shard_has_unpinned_evictable(const tier_shard_t *sh, uint64_t prot) {
    if (pick_victim(sh, Q_CLEAN_OLD, prot, 1, 1) >= 0) return 1;
    if (pick_victim(sh, Q_CLEAN_GUARD, prot, 1, 1) >= 0) return 1;
    if (sh->engine == TIER_ENGINE_COPY) {
        if (pick_victim(sh, Q_DIRTY, prot, 1, 1) >= 0) return 1;
        for (int32_t c = sh->queues[Q_CLEANING].head; c >= 0; c = sh->meta[c].q_next) {
            if ((uint64_t)c != prot && sh->meta[c].warm_pin == 0u) return 1;
        }
    }
    return 0;
}

/* Reconcile a MOVE iobuf slot after a failed batch UFFDIO_COPY or MADV_DONTNEED. */
static void move_reconcile_failed_slot(tier_shard_t *sh, int sl, int allow_full, int trust_unmapped) {
    void *ptr = iobuf_ptr(sh, sl);
    if (allow_full && range_all_mapped(sh, ptr, sh->page_size) == 1) {
        sh->slot_has_frame[sl] = 1;
        bm_set(&sh->full_bm, (uint32_t)sl);
    } else if ((trust_unmapped && range_any_mapped(sh, ptr, sh->page_size) == 0) ||
               unmap_range_verified(ptr, sh->page_size, sh) == 0) {
        sh->slot_has_frame[sl] = 0;
        bm_set(&sh->empty_bm, (uint32_t)sl);
    } else {
        sh->slot_has_frame[sl] = 0;
        sh->slot_poisoned[sl] = 1;
        sh->poisoned_slots_count++;
    }
}

/* Refill up to zero_buf_pages (<= MOVE_BATCH_MAX) contiguous empty slots in ONE UFFDIO_COPY. */
static uint32_t move_refill_full_batch(tier_shard_t *sh) {
    if (sh->empty_bm.count == 0) return 0;
    uint32_t max_refill = sh->parent->zero_buf_pages;
    if (max_refill == 0u || max_refill > MOVE_BATCH_MAX) max_refill = MOVE_BATCH_MAX;
    uint32_t want = sh->empty_bm.count > max_refill ? max_refill : sh->empty_bm.count;
    int32_t s0 = -1;
    while (want >= 1u) {
        if ((s0 = bm_pop_run(&sh->empty_bm, sh->pool_size, want)) >= 0) break;
        want = (want > 2u) ? (want / 2u) : (want - 1u);
    }
    if (s0 < 0) return 0;
    int unmap_failed = 0;
    int rc = uffd_copy_range(sh->uffd_e, (uint64_t)(uintptr_t)iobuf_ptr(sh, s0),
                             (uint64_t)(uintptr_t)sh->parent->zero_buf,
                             (size_t)want * sh->page_size, 0, sh, &unmap_failed);
    if (rc != 0) {
        for (uint32_t i = 0; i < want; i++)
            move_reconcile_failed_slot(sh, s0 + (int)i, 0, rc != 1 && !unmap_failed);
        sh->stats.io_errors++;
        return 0;
    }
    for (uint32_t i = 0; i < want; i++) {
        sh->slot_has_frame[s0 + (int32_t)i] = 1;
        bm_set(&sh->full_bm, (uint32_t)s0 + i);
    }
    return want;
}

static int32_t move_alloc_full_run(tier_shard_t *sh, uint32_t want) {
    if (want == 0 || want > MOVE_BATCH_MAX || sh->read_slots_used + want > sh->read_slot_cap) return -1;
    int32_t s0 = bm_pop_run(&sh->full_bm, sh->pool_size, want);
    if (s0 < 0 && sh->empty_bm.count >= want) {
        (void)move_refill_full_batch(sh);
        s0 = bm_pop_run(&sh->full_bm, sh->pool_size, want);
    }
    if (s0 < 0) return -1;
    for (uint32_t i = 0; i < want; i++) sh->slot_in_use[s0 + (int32_t)i] = 1;
    sh->read_slots_used += want;
    return s0;
}

static int32_t move_alloc_empty_run(tier_shard_t *sh, uint32_t want, int allow_convert) {
    if (want == 0 || want > MOVE_BATCH_MAX) return -1;
    int32_t s0 = bm_pop_run(&sh->empty_bm, sh->pool_size, want);
    if (s0 < 0 && allow_convert && sh->full_bm.count >= want) {
        if ((s0 = bm_pop_run(&sh->full_bm, sh->pool_size, want)) >= 0) {
            if (madvise(iobuf_ptr(sh, s0), (size_t)want * sh->page_size, MADV_DONTNEED) != 0) {
                /* DS1 A1: Verify per-slot residency so unmapped/partial slots never enter full_bm! */
                for (uint32_t i = 0; i < want; i++)
                    move_reconcile_failed_slot(sh, s0 + (int)i, 1, 1);
                sh->stats.io_errors++;
                return -1;
            }
            for (uint32_t i = 0; i < want; i++) sh->slot_has_frame[s0 + (int32_t)i] = 0;
        }
    }
    if (s0 < 0) return -1;
    for (uint32_t i = 0; i < want; i++) sh->slot_in_use[s0 + (int32_t)i] = 1;
    return s0;
}

static int shard_alloc_read_slot(tier_shard_t *sh) {
    if (sh->read_slots_used >= sh->read_slot_cap) return -1;
    if (sh->engine == TIER_ENGINE_COPY) {
        int s = io_engine_alloc_buf(sh->io);
        if (s >= 0) sh->read_slots_used++;
        return s;
    }
    if (sh->full_bm.count == 0) (void)move_refill_full_batch(sh);
    int32_t s = bm_pop_one(&sh->full_bm, sh->pool_size);
    if (s < 0) return -1;
    sh->slot_in_use[s] = 1;
    sh->read_slots_used++;
    return s;
}

static void shard_release_slot(tier_shard_t *sh, int slot, int has_frame, int was_read_slot, int was_rescue) {
    if (slot < 0 || (uint32_t)slot >= sh->pool_size) return;
    if (sh->engine == TIER_ENGINE_COPY) {
        io_engine_free_buf(sh->io, slot);
        if (was_read_slot && sh->read_slots_used > 0) sh->read_slots_used--;
        return;
    }
    if (!sh->slot_in_use[slot]) {
#ifdef MEMTIER_DEBUG_INVARIANTS
        fprintf(stderr, "INVARIANT FAIL: double-free move slot %d\n", slot);
        abort();
#endif
        return;
    }
    sh->slot_in_use[slot] = 0;
    sh->slot_has_frame[slot] = has_frame ? 1u : 0u;
    bm_set(has_frame ? &sh->full_bm : &sh->empty_bm, (uint32_t)slot);
    if (was_rescue) { if (sh->rescue_slots_used > 0) sh->rescue_slots_used--; }
    else if (was_read_slot) { if (sh->read_slots_used > 0) sh->read_slots_used--; }
}

/* M8: Quarantine a MOVE slot whose iobuf unmap failed so it never poisons empty_bm. */
static void move_quarantine_slot(tier_shard_t *sh, int slot, int was_read_slot, int was_rescue) {
    if (slot < 0 || (uint32_t)slot >= sh->pool_size) return;
    if (!sh->slot_in_use[slot]) {
#ifdef MEMTIER_DEBUG_INVARIANTS
        fprintf(stderr, "INVARIANT FAIL: double-quarantine move slot %d\n", slot);
        abort();
#endif
        return;
    }
    sh->slot_in_use[slot] = 0;
    sh->slot_has_frame[slot] = 0;
    sh->slot_poisoned[slot] = 1;
    sh->poisoned_slots_count++;
    if (was_rescue) { if (sh->rescue_slots_used > 0) sh->rescue_slots_used--; }
    else if (was_read_slot) { if (sh->read_slots_used > 0) sh->read_slots_used--; }
}

static void move_release_empty_verified(tier_shard_t *sh, int slot, int was_read_slot, int was_rescue) {
    if (slot < 0 || (uint32_t)slot >= sh->pool_size) return;
    if (unmap_range_verified(iobuf_ptr(sh, slot), sh->page_size, sh) == 0)
        shard_release_slot(sh, slot, 0, was_read_slot, was_rescue);
    else
        move_quarantine_slot(sh, slot, was_read_slot, was_rescue);
}

static void shard_drop_oldest_staged(tier_shard_t *sh) {
    if (sh->queues[Q_STAGED].head < 0) return;
    uint64_t lp = (uint64_t)sh->queues[Q_STAGED].head;
    page_meta_t *m = &sh->meta[lp];
    q_remove(sh, lp);
    if (m->state == PG_STAGED_READY) {
        int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
        shard_release_slot(sh, m->rd_slot, 1, !was_resc, was_resc);
        m->rd_slot = -1;
        m->state = PG_ON_SSD;
        /* Preserve FL_KNOWN_DIRTY: authoritative dirty copy stays in L1.5 (remove_on_hit=0)! */
        m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_DEMAND_WAITER | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        sh->stats.prefetches_dropped++;
        predictor_feedback_tid(sh->pred, m->last_tid, 0);
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, 1);
    }
}

static int shard_alloc_read_guaranteed(tier_shard_t *sh) {
    int errs = 0;
    for (;;) {
        int s = shard_alloc_read_slot(sh);
        if (s >= 0) return s;
        if (sh->queues[Q_STAGED].count > 0) { shard_drop_oldest_staged(sh); continue; }
        if (sh->queues[Q_INSTALL].count > 0) { process_ready_installs(sh); continue; }
        int rc = flush_io_shard(sh);
        drain_cqes(sh);
        if (sh->queues[Q_STAGED].count > 0 || sh->queues[Q_INSTALL].count > 0) continue;
        if ((s = shard_alloc_read_slot(sh)) >= 0) return s;
        if ((rc < 0 && rc != -EAGAIN && rc != -EBUSY) ||
            (sh->fetching_count == 0 && sh->wb_in_flight_count == 0)) {
            if (++errs >= 4) return -1;
        }
        (void)wait_and_drain_io(sh, 5);
    }
}

static inline int shard_submit_read(tier_shard_t *sh, uint64_t g_pg, int slot, uint64_t tag) {
    if (sh->engine == TIER_ENGINE_COPY) return io_engine_submit_read(sh->io, g_pg, slot, tag);
    return io_engine_submit_read_ext(sh->io, g_pg, iobuf_ptr(sh, slot), 0u, (uint32_t)sh->page_size, tag);
}

/* ============================================================================
 * VAES-128 Dirty Diff, L1.5 Compressed Tier & Rescue Persistence (MOVE)
 * ============================================================================ */

static void compute_digest_safe(tier_shard_t *sh, const void *buf, uint64_t lp) {
    const void *src = buf;
#if defined(__SANITIZE_THREAD__)
    snapshot_detached_page(sh->tsan_tmp, buf, sh->page_size);
    src = sh->tsan_tmp;
#endif
    if (vaes_digest_folio_keyed(src, sh->n_subpages, &sh->parent->vaes_key, page_digest_ptr(sh, lp)) != 0) {
        sh->stats.io_errors++;
        sh->meta[lp].flags |= FL_KNOWN_DIRTY;
    }
}

static uint64_t diff_digest_safe(tier_shard_t *sh, const void *buf, uint64_t lp) {
    uint64_t mask = UINT64_MAX;
    const void *src = buf;
#if defined(__SANITIZE_THREAD__)
    snapshot_detached_page(sh->tsan_tmp, buf, sh->page_size);
    src = sh->tsan_tmp;
#endif
    if (vaes_diff_folio_checked(src, sh->n_subpages, page_digest_ptr(sh, lp), NULL,
                                &sh->parent->vaes_key, &mask) != 0) {
        sh->stats.io_errors++;
        return (sh->n_subpages >= 64u) ? UINT64_MAX : ((1ULL << sh->n_subpages) - 1ULL);
    }
    return mask;
}

static int l15_spill_cb(uint64_t lp, int is_dirty, const void *raw_page, void *ctx) {
    tier_shard_t *sh = (tier_shard_t *)ctx;
    if (!is_dirty) return 0;
    uint64_t g_pg = local_to_global(sh, lp);

    /* Fast path: async io_uring write via a recycled full_bm slot (skipped during M5 sync drain). */
    if (!sh->l15_sync_drain && lp < sh->num_pages && sh->meta[lp].state == PG_ON_SSD &&
        !(sh->meta[lp].flags & FL_WB_IN_FLIGHT) && sh->meta[lp].wb_slot < 0 &&
        sh->full_bm.count > 0 && sh->wb_in_flight_count < sh->pool_size / 2u) {
        int32_t ws = bm_pop_one(&sh->full_bm, sh->pool_size);
        if (ws >= 0) {
            sh->slot_in_use[ws] = 1;
            memcpy(iobuf_ptr(sh, ws), raw_page, sh->page_size);
            io_engine_set_next_prio(sh->io, IO_PRIO_WRITEBACK);
            if (io_engine_submit_write_ext(sh->io, g_pg, iobuf_ptr(sh, ws), 0u,
                                           (uint32_t)sh->page_size, TAG_WRITE_BIT | lp) == 0) {
                page_meta_t *m = &sh->meta[lp];
                m->state = PG_EVICTING_DIRTY;
                m->wb_slot = ws; m->wb_len = (uint32_t)sh->page_size;
                m->flags |= FL_WB_IN_FLIGHT;
                sh->wb_in_flight_count++;
                return 0;
            }
            shard_release_slot(sh, ws, 1, 0, 0);
        }
    }

    const void *wbuf = raw_page;
    if (((uintptr_t)raw_page & 4095u) != 0) {
        memcpy(sh->l15_drain_buf, raw_page, sh->page_size);
        wbuf = sh->l15_drain_buf;
    }
    int rc = io_engine_pwrite_sync(sh->io, g_pg, wbuf, 0u, (uint32_t)sh->page_size);
    if (rc != 0) { sh->stats.io_errors++; return rc; }
    sh->stats.ssd_writes++;
    if (lp < sh->num_pages) {
        sh->meta[lp].flags &= (uint16_t)~FL_KNOWN_DIRTY;
        compute_digest_safe(sh, wbuf, lp);
    }
    return 0;
}

static int l15_put_safe(tier_shard_t *sh, uint64_t lp, const void *buf, int is_dirty) {
    const void *src = buf;
#if defined(__SANITIZE_THREAD__)
    snapshot_detached_page(sh->tsan_tmp, buf, sh->page_size);
    src = sh->tsan_tmp;
#endif
    return l15_zpool_put(sh->l15, lp, src, is_dirty, l15_spill_cb, sh);
}

/* Try serving a page from L1.5 compressed DRAM without deleting until L1 install succeeds. */
static int try_load_from_l15(tier_shard_t *sh, uint64_t lp, int slot) {
    if (!sh->l15 || !l15_zpool_contains(sh->l15, lp)) return 0;
    int was_dirty = 0;
    int rc = l15_zpool_get(sh->l15, lp, iobuf_ptr(sh, slot), &was_dirty, /*remove_on_hit=*/0);
    if (rc == L15_NOT_FOUND) return 0;
    if (rc != L15_OK) { sh->stats.io_errors++; return (rc < 0) ? rc : -EIO; }
    sh->stats.l15_hits++;
    if (was_dirty) {
        sh->meta[lp].flags |= FL_KNOWN_DIRTY; /* #50 TLC invariant: preserve SSD baseline digest! */
    } else if (!(sh->meta[lp].flags & FL_KNOWN_DIRTY)) {
#ifdef MEMTIER_DEBUG_INVARIANTS
        uint64_t verify_mask = diff_digest_safe(sh, iobuf_ptr(sh, slot), lp);
        INV_CHECK(verify_mask == 0, "clean L1.5 digest drift lp=%llu mask=0x%llx",
                  (unsigned long long)lp, (unsigned long long)verify_mask);
#endif
    } else {
        sh->meta[lp].flags &= (uint16_t)~FL_KNOWN_DIRTY;
        compute_digest_safe(sh, iobuf_ptr(sh, slot), lp);
    }
    return 1;
}

/* M6: Persist a 4096-aligned dirty folio buffer to NVMe (or L1.5 if allow_l15 != 0). */
static int persist_dirty_buf(tier_shard_t *sh, uint64_t lp, const uint8_t *buf, int allow_l15) {
    page_meta_t *m = &sh->meta[lp];
    if (io_engine_pwrite_sync(sh->io, local_to_global(sh, lp), buf, 0u, (uint32_t)sh->page_size) == 0) {
        sh->stats.ssd_writes++;
        m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
        compute_digest_safe(sh, buf, lp);
        return 0;
    }
    if (allow_l15 && sh->l15 && l15_put_safe(sh, lp, buf, 1) == L15_OK) {
        sh->stats.l15_puts++;
        m->flags |= FL_KNOWN_DIRTY;
        return 0;
    }
    sh->stats.io_errors++;
    m->flags |= FL_KNOWN_DIRTY;
    return -EIO;
}

static int persist_rescued_dirty(tier_shard_t *sh, uint64_t lp, int slot, int allow_l15) {
    if (!(sh->meta[lp].flags & FL_KNOWN_DIRTY)) return 0;
    if (slot < 0) return -EINVAL;
    return persist_dirty_buf(sh, lp, iobuf_ptr(sh, slot), allow_l15);
}

static inline void detach_resident_to_ssd(tier_shard_t *sh, uint64_t lp,
                                          int clear_known_dirty, int count_clean_ev) {
    page_meta_t *m = &sh->meta[lp];
    q_remove(sh, lp);
    shard_dec_resident(sh);
    uint16_t clr = (uint16_t)(FL_EBUSY_SEEN | FL_WP_STUCK | FL_WP_PROBE | FL_GHOST_MAPPED |
                              (clear_known_dirty ? FL_KNOWN_DIRTY : 0u));
    m->flags &= (uint16_t)~clr;
    m->state = PG_ON_SSD;
    if (count_clean_ev) sh->stats.evictions_clean++;
}

static inline void l15_try_put_clean(tier_shard_t *sh, uint64_t lp, const void *buf, int for_evict_all) {
    if (!sh->l15 || for_evict_all) return;
    int lrc = l15_put_safe(sh, lp, buf, 0);
    if (lrc == L15_OK) sh->stats.l15_puts++;
    else if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
}

static inline void park_slot_in_rescue(tier_shard_t *sh, uint64_t lp, int slot, int inc_rescue) {
    page_meta_t *m = &sh->meta[lp];
    if (inc_rescue) sh->rescue_slots_used++;
    m->state = PG_STAGED_READY;
    m->rd_slot = slot;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_HEAP);
    m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
    q_push(sh, Q_RESCUE, lp);
}

/* B2 / B3 / M6 / DS-Arena Major 1: Retain a dirty folio in Q_RESCUE (iobuf slot or FL_RESCUE_HEAP). */
static int retain_dirty_buf_in_rescue(tier_shard_t *sh, uint64_t lp, const uint8_t *buf,
                                      int prefer_slot, int ue_ok, int was_read, int was_resc) {
    page_meta_t *m = &sh->meta[lp];
    if (prefer_slot >= 0 && ue_ok) {
        int uf = 0;
        if (uffd_copy_range(sh->uffd_e, (uint64_t)(uintptr_t)iobuf_ptr(sh, prefer_slot),
                            (uint64_t)(uintptr_t)buf, sh->page_size, 0, sh, &uf) == 0) {
            sh->slot_has_frame[prefer_slot] = 1;
            if (!was_resc && was_read && sh->read_slots_used > 0) sh->read_slots_used--;
            park_slot_in_rescue(sh, lp, prefer_slot, !was_resc);
            return 0;
        }
        move_release_empty_verified(sh, prefer_slot, was_read, was_resc);
    } else if (prefer_slot >= 0) {
        move_quarantine_slot(sh, prefer_slot, was_read, was_resc);
    }

    int32_t ns = bm_pop_one(&sh->full_bm, sh->pool_size);
    if (ns < 0 && sh->queues[Q_STAGED].count > 0) {
        shard_drop_oldest_staged(sh);
        ns = bm_pop_one(&sh->full_bm, sh->pool_size);
    }
    if (ns < 0) { (void)move_refill_full_batch(sh); ns = bm_pop_one(&sh->full_bm, sh->pool_size); }
    if (ns >= 0) {
        sh->slot_in_use[ns] = 1; sh->slot_has_frame[ns] = 1;
        memcpy(iobuf_ptr(sh, ns), buf, sh->page_size);
        park_slot_in_rescue(sh, lp, ns, 1);
        return 0;
    }

    if (rescue_heap_put(sh, lp, buf) == 0) {
        sh->stats.rescue_heap_spills++;
        m->state = PG_STAGED_READY; m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        m->flags |= (uint16_t)(FL_RESCUE_HEAP | FL_KNOWN_DIRTY);
        q_push(sh, Q_RESCUE, lp);
        return 0;
    }

    sh->sticky_data_loss = 1;
    sh->stats.io_errors++;
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT | FL_RESCUE_HEAP);
    m->flags |= FL_KNOWN_DIRTY;
    ghost_transition_nonres_to_res_or_clear(sh, lp);
    return -ENOMEM;
}

static void drain_rescue_queue_move(tier_shard_t *sh, int allow_l15, uint32_t max_items) {
    uint64_t n = sh->queues[Q_RESCUE].count;
    if (n > (uint64_t)max_items) n = (uint64_t)max_items;
    for (uint64_t i = 0; i < n && sh->queues[Q_RESCUE].head >= 0; i++) {
        uint64_t lp = (uint64_t)sh->queues[Q_RESCUE].head;
        page_meta_t *m = &sh->meta[lp];
        q_remove(sh, lp);
        if (m->state != PG_STAGED_READY) continue;
        int is_heap = (m->flags & FL_RESCUE_HEAP) != 0;
        rescue_heap_node_t *nd = is_heap ? rescue_heap_find(sh, lp) : NULL;
        int slot = m->rd_slot;
        if ((is_heap && !nd) || (!is_heap && slot < 0)) {
            sh->sticky_data_loss = 1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT | FL_RESCUE_HEAP);
            ghost_transition_nonres_to_res_or_clear(sh, lp);
            continue;
        }
        int prc = is_heap ? persist_dirty_buf(sh, lp, nd->buf, allow_l15)
                          : persist_rescued_dirty(sh, lp, slot, allow_l15);
        if (prc == 0) {
            if (is_heap) rescue_heap_remove(sh, lp);
            else {
                int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
                shard_release_slot(sh, slot, 1, !was_resc, was_resc);
            }
            m->rd_slot = -1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT | FL_RESCUE_HEAP);
            ghost_transition_nonres_to_res_or_clear(sh, lp);
            sh->stats.evictions_dirty++;
        } else {
            q_push(sh, Q_RESCUE, lp);
        }
    }
}

/* ============================================================================
 * Eviction & Unified Budget Enforcement (MOVE + COPY Seams)
 * ============================================================================ */

static void finalize_detached_victim(tier_shard_t *sh, uint64_t lp, int wb_slot, int for_evict_all) {
    page_meta_t *m = &sh->meta[lp];
    uint8_t *buf = iobuf_ptr(sh, wb_slot);
    uint64_t dmask = diff_digest_safe(sh, buf, lp);
    int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);

    if (!is_dirty) {
        sh->stats.vaes_clean_skips++;
        sh->stats.evictions_clean++;
        m->state = PG_ON_SSD;
        l15_try_put_clean(sh, lp, buf, for_evict_all);
        shard_release_slot(sh, wb_slot, 1, 0, 0);
        return;
    }

    if (sh->l15 && !for_evict_all) {
        int lrc = l15_put_safe(sh, lp, buf, 1);
        if (lrc == L15_OK) {
            sh->stats.l15_puts++;
            sh->stats.evictions_dirty++;
            m->state = PG_ON_SSD;
            m->flags |= FL_KNOWN_DIRTY; /* Preserves dirty-vs-SSD across L1.5 promotions (#50)! */
            shard_release_slot(sh, wb_slot, 1, 0, 0);
            return;
        }
        if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
    }

    uint32_t byte_off = 0u, wr_len = (uint32_t)sh->page_size;
    if (dmask != 0 && !(m->flags & FL_KNOWN_DIRTY)) {
        uint32_t first_sub = (uint32_t)__builtin_ctzll(dmask);
        uint32_t last_sub = 63u - (uint32_t)__builtin_clzll(dmask);
        byte_off = first_sub * 4096u;
        wr_len = (last_sub - first_sub + 1u) * 4096u;
        if (wr_len < sh->page_size) sh->stats.sparse_subpage_writes++;
    }

    uint64_t g_pg = local_to_global(sh, lp);
    io_engine_set_next_prio(sh->io, IO_PRIO_WRITEBACK);
    if (io_engine_submit_write_ext(sh->io, g_pg, buf + byte_off, byte_off, wr_len, TAG_WRITE_BIT | lp) != 0) {
        if (io_engine_pwrite_sync(sh->io, g_pg, buf + byte_off, byte_off, wr_len) == 0) {
            sh->stats.ssd_writes++;
            m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
            compute_digest_safe(sh, buf, lp);
            m->state = PG_ON_SSD;
            sh->stats.evictions_dirty++;
            shard_release_slot(sh, wb_slot, 1, 0, 0);
        } else {
            sh->stats.io_errors++;
            park_slot_in_rescue(sh, lp, wb_slot, 1);
        }
        return;
    }

    m->state = PG_EVICTING_DIRTY;
    m->wb_slot = wb_slot; m->wb_len = wr_len;
    m->flags |= FL_WB_IN_FLIGHT;
    sh->wb_in_flight_count++;
}

static inline void commit_detached_move_victim(tier_shard_t *sh, uint64_t lp, int slot, int for_evict_all) {
    q_remove(sh, lp);
    shard_dec_resident(sh);
    sh->meta[lp].flags &= (uint16_t)~FL_EBUSY_SEEN;
    sh->stats.frames_recycled++;
    sh->slot_has_frame[slot] = 1;
    finalize_detached_victim(sh, lp, slot, for_evict_all);
}

/* Settle a stitched/snapshotted MOVE eviction folio in sh->stitch_buf; returns 1 if detached, 0 if ghost. */
static uint32_t settle_stitched_evict_folio(tier_shard_t *sh, uint64_t lp, int slot,
                                            int ua, int ue, int stitch_ok, int for_evict_all) {
    page_meta_t *m = &sh->meta[lp];
    if (!stitch_ok) {
        sh->stats.io_errors++;
        sh->sticky_data_loss = 1;
        m->flags |= FL_KNOWN_DIRTY;
        if (ue == 0) shard_release_slot(sh, slot, 0, 0, 0);
        else move_quarantine_slot(sh, slot, 0, 0);
        if (((ua == 0) ? 0 : enter_ghost_wp_verified(sh, lp, 0)) == 0) {
            detach_resident_to_ssd(sh, lp, 0, 0);
            return 1u;
        }
        return 0u;
    }

    uint64_t dmask = diff_digest_safe(sh, sh->stitch_buf, lp);
    int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);
    if (!is_dirty) {
        sh->stats.vaes_clean_skips++;
        l15_try_put_clean(sh, lp, sh->stitch_buf, for_evict_all);
    } else if (persist_dirty_buf(sh, lp, sh->stitch_buf, !for_evict_all) != 0) {
        q_remove(sh, lp);
        shard_dec_resident(sh);
        m->flags &= (uint16_t)~FL_EBUSY_SEEN;
        if (ua != 0) (void)enter_ghost_wp_verified(sh, lp, 1);
        (void)retain_dirty_buf_in_rescue(sh, lp, sh->stitch_buf, slot, ue == 0, 0, 0);
        return 1u;
    }

    if (ue == 0) shard_release_slot(sh, slot, 0, 0, 0);
    else move_quarantine_slot(sh, slot, 0, 0);
    int grc = (ua == 0) ? 0 : enter_ghost_wp_verified(sh, lp, 0);
    if (grc == 0) {
        detach_resident_to_ssd(sh, lp, 0, !is_dirty);
        if (is_dirty) sh->stats.evictions_dirty++;
        return 1u;
    }
    if (grc < 0) m->flags |= FL_KNOWN_DIRTY;
    return 0u;
}

/* B2: Exact byte-progress recovery when reverse eviction UFFDIO_MOVE rollback fails. */
static uint32_t recover_reverse_move_rb_failed(tier_shard_t *sh, uint64_t base_lp, int s0,
                                               uint32_t run, size_t fwd_bytes, size_t rb_bytes,
                                               int for_evict_all) {
    size_t ps = sh->page_size;
    uint32_t evicted = 0;
    sh->stats.io_errors++;

    for (uint32_t k = 0; k < run; k++) {
        uint64_t lp = base_lp + k;
        int slot = s0 + (int)k;
        size_t f_lo = (size_t)k * ps, f_hi = f_lo + ps;

        if (f_hi <= rb_bytes || f_lo >= fwd_bytes) {
            move_release_empty_verified(sh, slot, 0, 0);
        } else if (f_lo >= rb_bytes && f_hi <= fwd_bytes) {
            commit_detached_move_victim(sh, lp, slot, for_evict_all);
            evicted++;
        } else {
            size_t rb_loc = (rb_bytes > f_lo) ? (rb_bytes - f_lo) : 0u;
            size_t fwd_loc = (fwd_bytes < f_hi) ? (fwd_bytes - f_lo) : ps;
            int wp_ok = (uffd_wp_page(sh, lp, 1) == 0) || (range_any_mapped(sh, page_addr_l(sh, lp), ps) == 0);
            int s_rc = wp_ok ? stitch_split_folio(sh, sh->stitch_buf, (const uint8_t *)page_addr_l(sh, lp),
                                                  iobuf_ptr(sh, slot), ps, rb_loc, fwd_loc)
                             : -EIO;
            int ua = unmap_range_verified(page_addr_l(sh, lp), ps, sh);
            int ue = unmap_range_verified(iobuf_ptr(sh, slot), ps, sh);
            evicted += settle_stitched_evict_folio(sh, lp, slot, ua, ue, s_rc >= 0, for_evict_all);
        }
        (void)uffd_wake_page(sh, lp);
    }
    return evicted;
}

static int park_move_ghost_resident(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    m->flags &= (uint16_t)~FL_EBUSY_SEEN;
    int grc = enter_ghost_wp_verified(sh, lp, 0);
    if (grc == 0) return 0;
    if (grc < 0) m->flags |= FL_KNOWN_DIRTY;
    m->state = PG_RESIDENT_CLEAN;
    q_remove(sh, lp); q_push(sh, Q_CLEAN_OLD, lp);
    (void)uffd_wake_page(sh, lp);
    return 1;
}

static uint32_t abort_wp_copy_fallback(tier_shard_t *sh, uint64_t lp, queue_id_t qid, int copy_slot, int count_err) {
    if (count_err) sh->stats.io_errors++;
    (void)uffd_wp_page(sh, lp, 0);
    if (copy_slot >= 0) shard_release_slot(sh, copy_slot, 1, 0, 0);
    (void)uffd_wake_page(sh, lp);
    q_remove(sh, lp); q_push(sh, qid, lp);
    return 0;
}

/* M2 / F2 / F6 / M-1: WP+copy fallback when reverse UFFDIO_MOVE returns -EBUSY or ALLOW_SRC_HOLES fails.
 * Preserves exact persist-before-unmap order in the no-slot path (FI-20b). */
static uint32_t evict_victim_wp_copy_fallback(tier_shard_t *sh, uint64_t lp, queue_id_t qid,
                                              int empty_slot, int for_evict_all) {
    page_meta_t *m = &sh->meta[lp];
    move_release_empty_verified(sh, empty_slot, 0, 0);

    int wprc = uffd_wp_page(sh, lp, 1);
    if ((wprc == 0 || wprc == -ENOENT) && range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
        detach_resident_to_ssd(sh, lp, 1, 1);
        return 1u;
    }
    if (wprc != 0) { sh->stats.io_errors++; q_remove(sh, lp); q_push(sh, qid, lp); return 0; }

    int32_t copy_slot = bm_pop_one(&sh->full_bm, sh->pool_size);
    if (copy_slot < 0) {
        (void)move_refill_full_batch(sh);
        copy_slot = bm_pop_one(&sh->full_bm, sh->pool_size);
    }
    if (copy_slot >= 0) {
        sh->slot_in_use[copy_slot] = 1;
        if (snapshot_arena_folio_safe(sh, iobuf_ptr(sh, copy_slot),
                                      (const uint8_t *)page_addr_l(sh, lp), sh->page_size) != 0)
            return abort_wp_copy_fallback(sh, lp, qid, copy_slot, 1);
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) != 0) {
            uint64_t dmask = diff_digest_safe(sh, iobuf_ptr(sh, copy_slot), lp);
            int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);
            if (is_dirty && persist_dirty_buf(sh, lp, iobuf_ptr(sh, copy_slot), !for_evict_all) != 0) {
                q_remove(sh, lp); shard_dec_resident(sh);
                m->flags &= (uint16_t)~FL_EBUSY_SEEN;
                (void)enter_ghost_wp_verified(sh, lp, 1);
                park_slot_in_rescue(sh, lp, copy_slot, 1);
                (void)uffd_wake_page(sh, lp);
                return 1u;
            }
            shard_release_slot(sh, copy_slot, 1, 0, 0);
            if (park_move_ghost_resident(sh, lp)) return 0;
            detach_resident_to_ssd(sh, lp, 0, !is_dirty);
            if (is_dirty) sh->stats.evictions_dirty++;
            (void)uffd_wake_page(sh, lp);
            return 1u;
        }
        q_remove(sh, lp); shard_dec_resident(sh);
        m->flags &= (uint16_t)~FL_EBUSY_SEEN;
        finalize_detached_victim(sh, lp, copy_slot, for_evict_all);
        (void)uffd_wake_page(sh, lp);
        return 1u;
    }

    /* F6: No full_bm slots available — snapshot & persist BEFORE unmapping while WP protects lp! */
    if (snapshot_arena_folio_safe(sh, sh->stitch_buf, (const uint8_t *)page_addr_l(sh, lp), sh->page_size) != 0)
        return abort_wp_copy_fallback(sh, lp, qid, -1, 1);
    uint64_t dmask = diff_digest_safe(sh, sh->stitch_buf, lp);
    int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);
    if (is_dirty && persist_dirty_buf(sh, lp, sh->stitch_buf, !for_evict_all) != 0)
        return abort_wp_copy_fallback(sh, lp, qid, -1, 0);
    if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) != 0 &&
        park_move_ghost_resident(sh, lp))
        return 0;
    detach_resident_to_ssd(sh, lp, 0, !is_dirty);
    if (!is_dirty) {
        sh->stats.vaes_clean_skips++;
        l15_try_put_clean(sh, lp, sh->stitch_buf, for_evict_all);
    } else {
        sh->stats.evictions_dirty++;
    }
    (void)uffd_wake_page(sh, lp);
    return 1u;
}

/* Evict up to max_batch victims via Bidirectional reverse UFFDIO_MOVE (O(1) contiguous batching). */
static uint32_t evict_move_batch(tier_shard_t *sh, queue_id_t qid, uint64_t prot,
                                 uint32_t max_batch, int for_evict_all, int skip_warm) {
    if (sh->queues[qid].count == 0 || max_batch == 0) return 0;

    uint64_t batch_enoent_lp = UINT64_MAX;
    uint32_t limit = max_batch > MOVE_BATCH_MAX ? MOVE_BATCH_MAX : max_batch;
    int32_t head_lp = sh->queues[qid].head;
    if (skip_warm) {
        while (head_lp >= 0 && sh->meta[head_lp].warm_pin > 0u)
            head_lp = sh->meta[head_lp].q_next;
    }
    if (head_lp >= 0 && (uint64_t)head_lp != prot && limit >= 2u) {
        uint64_t base_lp = (uint64_t)head_lp;
        uint32_t run = 0;
        while (run < limit && base_lp + run < sh->num_pages) {
            uint64_t lp = base_lp + run;
            if (lp == prot || sh->meta[lp].q_id != (uint8_t)qid ||
                (skip_warm && sh->meta[lp].warm_pin > 0u) ||
                (sh->meta[lp].flags & (FL_WB_IN_FLIGHT | FL_GHOST_MAPPED))) break;
            run++;
        }
        if (run >= 2u) {
            int32_t s0 = -1;
            uint32_t try_r = run;
            while (try_r >= 2u) {
                if ((s0 = move_alloc_empty_run(sh, try_r, for_evict_all || (sh->empty_bm.count < 2u))) >= 0) break;
                try_r = (try_r > 4u) ? (try_r / 2u) : (try_r - 1u);
            }
            if (s0 >= 0) {
                int rb_failed = 0;
                size_t fwd_bytes = 0, rb_bytes = 0;
                int mrc = uffd_move_range(sh->uffd_e, sh->uffd_a,
                                          (uint64_t)(uintptr_t)iobuf_ptr(sh, s0),
                                          (uint64_t)(uintptr_t)page_addr_l(sh, base_lp),
                                          (size_t)try_r * sh->page_size, 1, 0u,
                                          &rb_failed, &fwd_bytes, &rb_bytes);
                if (mrc == 0) {
                    sh->stats.coalesced_moves++;
                    for (uint32_t i = 0; i < try_r; i++)
                        commit_detached_move_victim(sh, base_lp + i, s0 + (int)i, for_evict_all);
                    return try_r;
                }
                if (rb_failed)
                    return recover_reverse_move_rb_failed(sh, base_lp, s0, try_r, fwd_bytes, rb_bytes, for_evict_all);
                if (mrc == -ENOENT && fwd_bytes < sh->page_size) batch_enoent_lp = base_lp;
                if (mrc != -EBUSY && mrc != -ENOENT) sh->stats.io_errors++;
                for (uint32_t i = 0; i < try_r; i++) move_release_empty_verified(sh, s0 + (int)i, 0, 0);
            }
        }
    }

    for (int skip_try = 0; skip_try < 4; skip_try++) {
        int64_t v = pick_victim(sh, qid, prot, 1, skip_warm);
        if (v < 0) return 0;
        uint64_t lp = (uint64_t)v;
        if (sh->meta[lp].flags & FL_GHOST_MAPPED) {
            if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                detach_resident_to_ssd(sh, lp, 0, 1);
                return 1u;
            }
            q_remove(sh, lp); q_push(sh, qid, lp);
            return 0;
        }

        int wb_slot = move_alloc_empty_run(sh, 1u, 1);
        if (wb_slot < 0 && sh->queues[Q_STAGED].count > 0) {
            shard_drop_oldest_staged(sh);
            wb_slot = move_alloc_empty_run(sh, 1u, 1);
        }
        if (wb_slot < 0) return 0;

        int rb_failed = 0;
        size_t fwd_bytes = 0, rb_bytes = 0;
        int mrc = -ENOENT;
        if (lp == batch_enoent_lp) {
            batch_enoent_lp = UINT64_MAX;
        } else {
            mrc = uffd_move_range(sh->uffd_e, sh->uffd_a,
                                  (uint64_t)(uintptr_t)iobuf_ptr(sh, wb_slot),
                                  (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                  sh->page_size, 1, 0u, &rb_failed, &fwd_bytes, &rb_bytes);
        }
        if (mrc == 0) { commit_detached_move_victim(sh, lp, wb_slot, for_evict_all); return 1u; }
        if (rb_failed)
            return recover_reverse_move_rb_failed(sh, lp, wb_slot, 1u, fwd_bytes, rb_bytes, for_evict_all);

        if (mrc == -ENOENT) {
            if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
                move_release_empty_verified(sh, wb_slot, 0, 0);
                detach_resident_to_ssd(sh, lp, 1, 1);
                return 1u;
            }
            int rb_failed2 = 0;
            size_t fwd2 = 0, rb2 = 0;
            int mrc2 = uffd_move_range(sh->uffd_e, sh->uffd_a,
                                       (uint64_t)(uintptr_t)iobuf_ptr(sh, wb_slot),
                                       (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                       sh->page_size, 1, UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES,
                                       &rb_failed2, &fwd2, &rb2);
            if (mrc2 == 0) {
                uint8_t *ib = iobuf_ptr(sh, wb_slot);
                if (zero_fill_holes_4k(sh, sh->uffd_e, ib, sh->page_size, 0, 0, NULL) == 0 &&
                    range_all_mapped(sh, ib, sh->page_size) == 1) {
                    commit_detached_move_victim(sh, lp, wb_slot, for_evict_all);
                    return 1u;
                }
                int snap_rc = snapshot_arena_folio_safe(sh, sh->stitch_buf, ib, sh->page_size);
                int ue = unmap_range_verified(ib, sh->page_size, sh);
                (void)settle_stitched_evict_folio(sh, lp, wb_slot, 0, ue, snap_rc == 0, for_evict_all);
                if (snap_rc != 0) (void)uffd_wake_page(sh, lp);
                return 1u;
            }
            if (rb_failed2)
                return recover_reverse_move_rb_failed(sh, lp, wb_slot, 1u, fwd2, rb2, for_evict_all);
            return evict_victim_wp_copy_fallback(sh, lp, qid, wb_slot, for_evict_all);
        }
        if (mrc == -EBUSY) {
            if (!for_evict_all && sh->queues[qid].count > 1 && !(sh->meta[lp].flags & FL_EBUSY_SEEN)) {
                move_release_empty_verified(sh, wb_slot, 0, 0);
                sh->meta[lp].flags |= FL_EBUSY_SEEN;
                q_remove(sh, lp); q_push(sh, qid, lp);
                continue;
            }
            return evict_victim_wp_copy_fallback(sh, lp, qid, wb_slot, for_evict_all);
        }
        sh->stats.io_errors++;
        move_release_empty_verified(sh, wb_slot, 0, 0);
        q_remove(sh, lp); q_push(sh, qid, lp);
        return 0;
    }
    return 0;
}

static void proactive_evict_move(tier_shard_t *sh) {
    if (sh->queues[Q_RESCUE].count > 0) drain_rescue_queue_move(sh, 1, 4u);
    if (sh->batch_active_head != NULL || sh->last_op_was_batch || !sh->capacity_pressure_seen) return;
    if (sh->l1_budget_pages >= sh->num_pages) return; /* 100% DRAM shard: never proactively evict! */
    demote_clean_guard(sh);
    uint64_t headroom = sh->l1_budget_pages / 8u;
    if (headroom < 4u) headroom = 4u;
    if (headroom > MOVE_BATCH_MAX) headroom = MOVE_BATCH_MAX;
    if (sh->l1_budget_pages <= headroom) return;
    uint64_t target = sh->l1_budget_pages - headroom;
    if (sh->resident_pages <= target) return;
    if ((sh->empty_bm.count < 4u && sh->resident_pages < sh->l1_budget_pages) || sh->empty_bm.count == 0)
        return;

    uint32_t wb_cap = active_bg_wb_cap(sh);
    if (sh->resident_pages < sh->l1_budget_pages && sh->wb_in_flight_count >= wb_cap) return;

    uint32_t want = (uint32_t)(sh->resident_pages - target);
    if (want > sh->empty_bm.count) want = sh->empty_bm.count;
    if ((sh->fetching_count > 0 || sh->queues[Q_INSTALL].count > 0) && sh->wb_in_flight_count < wb_cap) {
        uint32_t wb_room = wb_cap - (uint32_t)sh->wb_in_flight_count;
        if (want > wb_room) want = wb_room;
    }
    if (evict_move_batch(sh, Q_CLEAN_OLD, sh->last_demand_lp, want, 0, 1) > 0) (void)flush_io_shard(sh);
}

static int start_writeback_copy(tier_shard_t *sh, uint64_t lp, int for_evict) {
    page_meta_t *m = &sh->meta[lp];
    if (m->state != PG_RESIDENT_DIRTY || (m->flags & FL_WB_IN_FLIGHT)) return 0;
    int wb_slot = io_engine_alloc_buf(sh->io);
    if (wb_slot < 0 && sh->queues[Q_STAGED].count > 0) {
        shard_drop_oldest_staged(sh);
        wb_slot = io_engine_alloc_buf(sh->io);
    }
    if (wb_slot < 0) return -EAGAIN;
    int rc = uffd_wp_page(sh, lp, 1);
    if ((rc == 0 || rc == -ENOENT) && range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
        io_engine_free_buf(sh->io, wb_slot);
        detach_resident_to_ssd(sh, lp, 1, 1);
        return 0;
    }
    if (rc != 0) { io_engine_free_buf(sh->io, wb_slot); return rc; }
    if (snapshot_arena_folio_safe(sh, io_engine_buf_ptr(sh->io, wb_slot),
                                  (const uint8_t *)page_addr_l(sh, lp), sh->page_size) != 0) {
        sh->stats.io_errors++;
        if (uffd_wp_page(sh, lp, 0) != 0) { sh->stats.io_errors++; m->flags |= FL_WP_STUCK; }
        io_engine_free_buf(sh->io, wb_slot);
        return -EIO;
    }
    io_engine_set_next_prio(sh->io, IO_PRIO_WRITEBACK);
    if ((rc = io_engine_submit_write(sh->io, local_to_global(sh, lp), wb_slot, TAG_WRITE_BIT | lp)) != 0) {
        if (uffd_wp_page(sh, lp, 0) != 0) { sh->stats.io_errors++; m->flags |= FL_WP_STUCK; }
        io_engine_free_buf(sh->io, wb_slot);
        return rc;
    }
    q_remove(sh, lp);
    m->state = for_evict ? PG_EVICTING_DIRTY : PG_CLEANING;
    if (!for_evict) q_push(sh, Q_CLEANING, lp);
    m->flags |= FL_WB_IN_FLIGHT;
    m->wb_slot = wb_slot;
    sh->wb_in_flight_count++;
    return 1;
}

static int evict_clean_one_copy(tier_shard_t *sh, queue_id_t qid, uint64_t prot, int skip_warm) {
    for (uint64_t t = sh->queues[qid].count; t > 0 && sh->queues[qid].count > 0; t--) {
        int64_t v = pick_victim(sh, qid, prot, 0, skip_warm);
        if (v < 0) return 0;
        uint64_t lp = (uint64_t)v;
        int grc = (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0)
                      ? 0 : enter_ghost_wp_verified(sh, lp, 0);
        if (grc == 0) {
            if (sh->meta[lp].flags & FL_WP_PROBE) {
                wp_probe_update(sh, sh->meta[lp].last_tid, 0);
                predictor_note_hit(sh->pred, sh->meta[lp].last_tid, local_to_global(sh, lp), 0);
            }
            detach_resident_to_ssd(sh, lp, 0, 1);
            return 1;
        }
        q_remove(sh, lp);
        if (grc < 0) { sh->meta[lp].state = PG_RESIDENT_DIRTY; q_push(sh, Q_DIRTY, lp); }
        else q_push(sh, qid, lp);
    }
    return 0;
}

static void proactive_clean_copy(tier_shard_t *sh) {
    demote_clean_guard(sh);
    if (sh->warm_jobs_active > 0) return;
    uint64_t warm_wm = (sh->l1_budget_pages * 75u) / 100u;
    uint64_t c_floor = (sh->l1_budget_pages * 12u) / 100u;
    if (c_floor < 4u) c_floor = 4u;
    uint64_t pf_guard = (uint64_t)sh->max_prefetch_depth * 2u;
    if (sh->resident_pages < warm_wm || sh->queues[Q_CLEAN_OLD].count >= c_floor) return;
    if ((sh->fetching_count > 0 || sh->queues[Q_INSTALL].count > 0) && sh->queues[Q_CLEAN_OLD].count > 0)
        return;
    uint32_t wb_cap = active_bg_wb_cap(sh);
    int kicked = 0;
    while (kicked < 4 && sh->queues[Q_DIRTY].count > pf_guard && sh->wb_in_flight_count < wb_cap &&
           (sh->queues[Q_CLEAN_OLD].count + sh->queues[Q_CLEANING].count) < c_floor) {
        int64_t v = pick_victim(sh, Q_DIRTY, UINT64_MAX, 1, 1);
        if (v < 0 || start_writeback_copy(sh, (uint64_t)v, 0) != 1) break;
        kicked++;
    }
    if (kicked > 0) (void)flush_io_shard(sh);
}

static void enforce_budget(tier_shard_t *sh, uint64_t target_max, uint64_t prot, int for_evict_all) {
    uint64_t errs_before = sh->stats.io_errors;
    uint32_t err_retries = 0;
    uint64_t goal = target_max;
    int skip_warm = (!for_evict_all && sh->warm_jobs_active > 0) ? 1 : 0;
    if (sh->engine == TIER_ENGINE_MOVE && !for_evict_all && !sh->batch_active_head && target_max > 0 &&
        sh->l1_budget_pages >= 32u && sh->resident_pages > target_max) {
        uint64_t hyst = sh->l1_budget_pages / 16u;
        if (hyst < 4u) hyst = 4u;
        if (hyst > MOVE_BATCH_MAX) hyst = MOVE_BATCH_MAX;
        goal = (target_max > hyst) ? (target_max - hyst) : 0u;
    }

    while (sh->resident_pages > goal) {
        if (sh->engine == TIER_ENGINE_MOVE) {
            uint64_t need = sh->resident_pages - goal;
            uint32_t batch = (need > MOVE_BATCH_MAX) ? MOVE_BATCH_MAX : (uint32_t)need;
            demote_clean_guard(sh);
            uint32_t evicted = 0;
            if (sh->queues[Q_CLEAN_OLD].count > 0)
                evicted = evict_move_batch(sh, Q_CLEAN_OLD, prot, batch, for_evict_all, skip_warm);
            if (evicted == 0 && sh->queues[Q_CLEAN_GUARD].count > 0)
                evicted = evict_move_batch(sh, Q_CLEAN_GUARD, prot, batch, for_evict_all, skip_warm);
            if (evicted > 0) {
                (void)flush_io_shard(sh);
                if (!for_evict_all && sh->resident_pages <= target_max) break;
                continue;
            }
            if (sh->resident_pages <= target_max) break;
            if (skip_warm && !shard_has_unpinned_evictable(sh, prot)) {
                /* All resident victims are warm-pinned (e.g. overlapping warm batches > budget): relax to avoid deadlock. */
                skip_warm = 0;
                continue;
            }
            if (sh->wb_in_flight_count > 0 || sh->fetching_count > 0) {
                (void)wait_and_drain_io(sh, 5);
                if (sh->stats.io_errors > errs_before && ++err_retries >= 4u) break;
                continue;
            }
            break;
        }

        uint64_t res_before = sh->resident_pages, wb_before = sh->wb_in_flight_count;
        if (sh->queues[Q_CLEAN_OLD].count > 0 && evict_clean_one_copy(sh, Q_CLEAN_OLD, prot, skip_warm)) continue;
        if (target_max == 0 && sh->queues[Q_CLEAN_GUARD].count > 0 &&
            evict_clean_one_copy(sh, Q_CLEAN_GUARD, prot, skip_warm)) continue;

        int promoted = 0, kicked = 0, saw_busy = 0;
        for (int32_t c = sh->queues[Q_CLEANING].head; c >= 0; ) {
            uint64_t lp = (uint64_t)c; c = sh->meta[lp].q_next;
            if (lp == prot || (skip_warm && sh->meta[lp].warm_pin > 0u)) continue;
            q_remove(sh, lp); sh->meta[lp].state = PG_EVICTING_DIRTY; promoted++;
        }
        for (uint64_t ds = sh->queues[Q_DIRTY].count; ds > 0 && sh->queues[Q_DIRTY].count > 0; ds--) {
            int64_t v = pick_victim(sh, Q_DIRTY, prot, 1, skip_warm);
            if (v < 0) break;
            int rc = start_writeback_copy(sh, (uint64_t)v, 1);
            if (rc == 1) {
                kicked++;
                uint32_t wb_lim = (sh->fetching_count > 0)
                                      ? ((sh->wb_reserve / 2u > 1u) ? (sh->wb_reserve / 2u) : 1u)
                                      : sh->wb_reserve;
                if (target_max > 0 && sh->wb_in_flight_count >= wb_lim) break;
            } else if (rc == -EAGAIN || rc == -EBUSY) { saw_busy = 1; break; }
            else if (rc < 0) { sh->stats.io_errors++; q_remove(sh, (uint64_t)v); q_push(sh, Q_DIRTY, (uint64_t)v); }
        }
        if (promoted == 0 && kicked == 0 && !saw_busy && sh->wb_in_flight_count == 0 &&
            sh->queues[Q_CLEAN_GUARD].count > 0 &&
            evict_clean_one_copy(sh, Q_CLEAN_GUARD, prot, skip_warm)) continue;

        int fl_rc = flush_io_shard(sh);
        drain_cqes(sh);
        if (sh->resident_pages <= target_max) break;
        if (sh->resident_pages < res_before || sh->wb_in_flight_count < wb_before) continue;
        if ((sh->stats.io_errors > errs_before || (fl_rc < 0 && fl_rc != -EAGAIN && fl_rc != -EBUSY)) &&
            ++err_retries >= 4u) break;
        if (sh->wb_in_flight_count > 0 || promoted > 0 || kicked > 0) (void)wait_and_drain_io(sh, 5);
        else if (saw_busy && sh->queues[Q_STAGED].count > 0) shard_drop_oldest_staged(sh);
        else if (saw_busy && sh->fetching_count > 0) (void)wait_and_drain_io(sh, 5);
        else if (skip_warm && !shard_has_unpinned_evictable(sh, prot)) { skip_warm = 0; continue; }
        else break;
    }
}

/* ============================================================================
 * Unified Page Installs (MOVE Single/Batch/Heap-Rescue + COPY)
 * ============================================================================ */

static int ensure_install_budget(tier_shard_t *sh, uint64_t lp, uint64_t prot) {
    uint64_t self_ghost = (sh->engine == TIER_ENGINE_MOVE && (sh->meta[lp].flags & FL_GHOST_MAPPED)) ? 1u : 0u;
    uint64_t other_ghost = sh->ghost_nonres_pages - self_ghost;
    if (sh->resident_pages + other_ghost >= sh->l1_budget_pages)
        shard_apply_budget_handoff(sh);
    for (int ev_try = 0; ev_try < 4 && sh->resident_pages + other_ghost >= sh->l1_budget_pages; ev_try++) {
        if (!sh->batch_active_head) sh->capacity_pressure_seen = 1;
        uint64_t target_res = (sh->l1_budget_pages > 1u + other_ghost)
                                  ? (sh->l1_budget_pages - 1u - other_ghost) : 0u;
        uint64_t prev_res = sh->resident_pages;
        enforce_budget(sh, target_res, prot, 0);
        other_ghost = sh->ghost_nonres_pages - self_ghost;
        if (sh->resident_pages == prev_res) break;
    }
    return (sh->resident_pages + other_ghost < sh->l1_budget_pages);
}

static void finish_install_ok(tier_shard_t *sh, uint64_t lp, int slot, int slot_has_frame,
                              int was_resc, int from_prefetch, int want_dirty, int is_probe, int had_w) {
    page_meta_t *m = &sh->meta[lp];
    int had_batch = (m->flags & FL_BATCH_WAITER) != 0;
    if (sh->l15) (void)l15_zpool_remove(sh->l15, lp); /* Only drop L1.5 copy AFTER L1 install! */
    if (m->flags & FL_GHOST_MAPPED) {
        if (sh->engine == TIER_ENGINE_MOVE) ghost_clear_nonres(sh, lp);
        else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
    }
    if (m->flags & FL_RESCUE_HEAP) {
        rescue_heap_remove(sh, lp);
        sh->stats.rescue_heap_installs++;
    } else if (slot >= 0) {
        shard_release_slot(sh, slot, slot_has_frame, !was_resc, was_resc);
    }
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE |
                            FL_RESCUE_SLOT | FL_RESCUE_HEAP | FL_EBUSY_SEEN | FL_WP_PROBE);
    if (sh->engine == TIER_ENGINE_COPY && want_dirty) {
        m->state = PG_RESIDENT_DIRTY;
        q_push(sh, Q_DIRTY, lp);
    } else {
        m->state = PG_RESIDENT_CLEAN;
        if (is_probe) m->flags |= FL_WP_PROBE;
        /* COPY speculative prefetches enter Q_CLEAN_OLD (BUG-arena-7b); demand, batch & MOVE enter Q_CLEAN_GUARD. */
        q_push(sh, (sh->engine == TIER_ENGINE_COPY && from_prefetch && !had_batch) ? Q_CLEAN_OLD : Q_CLEAN_GUARD, lp);
    }
    shard_inc_resident(sh);
    if (had_w) (void)uffd_wake_page(sh, lp);
    if (had_batch) {
        sh->last_op_was_batch = 1;
        batch_notify_page(sh, lp, 0);
    }
}

static int try_park_rescued_slot(tier_shard_t *sh, uint64_t lp, int slot, int had_w, int always_wake) {
    if (persist_rescued_dirty(sh, lp, slot, 1) == 0) return 0;
    park_slot_in_rescue(sh, lp, slot, 0);
    if (had_w || always_wake) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
    return 1;
}

static void abort_staged_slot(tier_shard_t *sh, uint64_t lp, int slot, int was_resc,
                              int unprot, int keep_state) {
    page_meta_t *m = &sh->meta[lp];
    shard_release_slot(sh, slot, 1, !was_resc, was_resc);
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
    if (!keep_state) {
        if (sh->engine == TIER_ENGINE_MOVE) ghost_finish_move_install_fail(sh, lp, unprot);
        else m->state = PG_ON_SSD;
    }
}

/* B3 / F7 / C1: Recover a single folio after forward UFFDIO_MOVE rollback failed. */
static void recover_fwd_move_rb_failed_folio(tier_shard_t *sh, uint64_t lp, int slot,
                                             int was_resc, int had_w,
                                             size_t rb_loc, size_t fwd_loc, int backoff_on_rescue) {
    page_meta_t *m = &sh->meta[lp];
    size_t ps = sh->page_size;
    int wp_rc = uffd_wp_page(sh, lp, 1);
    int need_save = (was_resc || (m->flags & FL_KNOWN_DIRTY)) &&
                    (!sh->l15 || !l15_zpool_contains(sh->l15, lp));
    int stitch_err = 0;
    if (need_save) {
        int wp_ok = (wp_rc == 0) || (range_any_mapped(sh, page_addr_l(sh, lp), ps) == 0);
        if (!wp_ok || stitch_split_folio(sh, sh->stitch_buf, iobuf_ptr(sh, slot),
                                         (const uint8_t *)page_addr_l(sh, lp), ps, rb_loc, fwd_loc) < 0) {
            sh->stats.io_errors++;
            sh->sticky_data_loss = 1;
            m->flags |= FL_KNOWN_DIRTY;
            stitch_err = 1;
        }
    }
    int ua = unmap_range_verified(page_addr_l(sh, lp), ps, sh);
    int ue = unmap_range_verified(iobuf_ptr(sh, slot), ps, sh);
    int unprot = 0;
    if (ua == 0) ghost_clear_nonres(sh, lp);
    else if (enter_ghost_wp_verified(sh, lp, 1) < 0) unprot = 1;

    if (need_save && !stitch_err && persist_dirty_buf(sh, lp, sh->stitch_buf, 1) != 0) {
        (void)retain_dirty_buf_in_rescue(sh, lp, sh->stitch_buf, slot, ue == 0, !was_resc, was_resc);
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
        if (had_w) { if (backoff_on_rescue) shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
        return;
    }
    if (ue == 0) shard_release_slot(sh, slot, 0, !was_resc, was_resc);
    else move_quarantine_slot(sh, slot, !was_resc, was_resc);
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
    ghost_finish_move_install_fail(sh, lp, unprot);
    if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
    if (had_w) (void)uffd_wake_page(sh, lp);
}

static void install_rescue_heap_move(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    int had_w = (m->flags & FL_DEMAND_WAITER) != 0;
    rescue_heap_node_t *nd = rescue_heap_find(sh, lp);
    if (!nd) {
        sh->sticky_data_loss = 1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_HEAP);
        ghost_transition_nonres_to_res_or_clear(sh, lp);
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }
    if (!ensure_install_budget(sh, lp, lp)) {
        sh->stats.capacity_refusals++;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
        q_push(sh, Q_RESCUE, lp);
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, sh->sticky_data_loss ? -EIO : -EAGAIN);
        if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
        return;
    }
    if ((m->flags & FL_GHOST_MAPPED) && unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0)
        ghost_clear_nonres(sh, lp);

    int uf = 0;
    int crc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                              (uint64_t)(uintptr_t)nd->buf, sh->page_size, 0, sh, &uf);
    if (crc == 0) {
        finish_install_ok(sh, lp, -1, 0, 0, 0, 0, 0, had_w);
        return;
    }
    if (crc == 1) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) != 0)
            (void)enter_ghost_wp_verified(sh, lp, 1);
        else ghost_clear_nonres(sh, lp);
    } else {
        sh->stats.io_errors++;
        if (uf != 0) (void)enter_ghost_wp_verified(sh, lp, 1);
    }
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
    q_push(sh, Q_RESCUE, lp);
    if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, (crc == 1) ? -EAGAIN : -EIO);
    if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
}

static void install_single(tier_shard_t *sh, uint64_t lp, int from_prefetch) {
    page_meta_t *m = &sh->meta[lp];
    if (m->flags & FL_RESCUE_HEAP) { install_rescue_heap_move(sh, lp); return; }
    int slot = m->rd_slot;
    int had_w = (m->flags & FL_DEMAND_WAITER) != 0;
    int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
    uint64_t prot = (sh->engine == TIER_ENGINE_MOVE && from_prefetch &&
                     !(m->flags & FL_BATCH_WAITER) && sh->warm_jobs_active == 0)
                        ? sh->last_demand_lp : lp;

    if (!ensure_install_budget(sh, lp, prot)) {
        sh->stats.capacity_refusals++;
        if (sh->engine == TIER_ENGINE_MOVE && was_resc && (m->flags & FL_KNOWN_DIRTY) &&
            try_park_rescued_slot(sh, lp, slot, had_w, 0)) {
            if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, sh->sticky_data_loss ? -EIO : -EAGAIN);
            return;
        }
        abort_staged_slot(sh, lp, slot, was_resc, 0, 0);
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, sh->sticky_data_loss ? -EIO : -EAGAIN);
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }

    if ((m->flags & FL_GHOST_MAPPED) && unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
        if (sh->engine == TIER_ENGINE_MOVE) ghost_clear_nonres(sh, lp);
        else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
    }

    if (sh->engine == TIER_ENGINE_COPY) {
        int want_dirty = (m->flags & FL_DEMAND_WRITE) != 0, is_probe = 0;
        uint32_t tid = m->last_tid;
        if (want_dirty) wp_probe_update(sh, tid, 1);
        else if (is_pred_policy(sh->policy)) {
            int hot_dirty = (predictor_stream_dirty_ratio(sh->pred, tid) > 0.75f || wp_probe_score(sh, tid) > 768u);
            if (hot_dirty && ((++sh->wp_probe_ctr & 63u) != 0)) want_dirty = 1;
            else is_probe = 1;
        }
        int unmap_failed = 0;
        int rc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                 (uint64_t)(uintptr_t)io_engine_buf_ptr(sh->io, slot),
                                 sh->page_size, !want_dirty, sh, &unmap_failed);
        if (rc == 0) {
            finish_install_ok(sh, lp, slot, 1, 0, from_prefetch, want_dirty, is_probe, had_w);
            return;
        }
        shard_release_slot(sh, slot, 1, 1, 0);
        m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_WP_PROBE);
        if (rc == 1) {
            if (m->state < PG_RESIDENT_CLEAN) {
                int grc = (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0)
                              ? 0 : enter_ghost_wp_verified(sh, lp, 0);
                copy_park_after_unmap_fail(sh, lp, grc, 1, 0);
            }
            if (m->flags & FL_BATCH_WAITER) {
                int ok_res = (m->state >= PG_RESIDENT_CLEAN && !(m->flags & FL_GHOST_MAPPED));
                batch_notify_page(sh, lp, ok_res ? 0 : -EAGAIN);
            }
            (void)uffd_wake_page(sh, lp);
        } else {
            sh->stats.io_errors++;
            if (unmap_failed) copy_park_after_unmap_fail(sh, lp, enter_ghost_wp_verified(sh, lp, 0), 1, 0);
            else m->state = PG_ON_SSD;
            if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
            if (had_w) (void)uffd_wake_page(sh, lp);
        }
        return;
    }

    int rb_failed = 0;
    size_t fwd_bytes = 0, rb_bytes = 0;
    int mrc = uffd_move_range(sh->uffd_a, sh->uffd_e,
                              (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                              (uint64_t)(uintptr_t)iobuf_ptr(sh, slot),
                              sh->page_size, 0, 0u, &rb_failed, &fwd_bytes, &rb_bytes);
    if (mrc == 0) {
        finish_install_ok(sh, lp, slot, 0, was_resc, from_prefetch, 0, 0, had_w);
        return;
    }

    int copy_unmap_failed = 0;
    if (mrc == -EBUSY && !rb_failed) {
        int crc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                  (uint64_t)(uintptr_t)iobuf_ptr(sh, slot),
                                  sh->page_size, 0, sh, &copy_unmap_failed);
        if (crc == 0) {
            finish_install_ok(sh, lp, slot, 1, was_resc, from_prefetch, 0, 0, had_w);
            return;
        }
        if (crc == 1) mrc = 1;
    }

    if (mrc == 1) {
        if (!is_resident_state(sh, m->state)) {
            int unprot = 0;
            if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) ghost_clear_nonres(sh, lp);
            else if (enter_ghost_wp_verified(sh, lp, 1) < 0) unprot = 1;
            if (was_resc && (m->flags & FL_KNOWN_DIRTY) && try_park_rescued_slot(sh, lp, slot, had_w, 1)) {
                if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EAGAIN);
                return;
            }
            abort_staged_slot(sh, lp, slot, was_resc, unprot, 0);
        } else {
            abort_staged_slot(sh, lp, slot, was_resc, 0, 1);
        }
        if (m->flags & FL_BATCH_WAITER) {
            int ok_res = (is_resident_state(sh, m->state) && !(m->flags & FL_GHOST_MAPPED));
            batch_notify_page(sh, lp, ok_res ? 0 : -EAGAIN);
        }
        (void)uffd_wake_page(sh, lp);
        return;
    }

    sh->stats.io_errors++;
    if (!rb_failed) {
        int unprot = (copy_unmap_failed && enter_ghost_wp_verified(sh, lp, 1) < 0);
        if (was_resc && (m->flags & FL_KNOWN_DIRTY) && try_park_rescued_slot(sh, lp, slot, had_w, 0)) {
            if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
            return;
        }
        abort_staged_slot(sh, lp, slot, was_resc, unprot, 0);
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }
    recover_fwd_move_rb_failed_folio(sh, lp, slot, was_resc, had_w, rb_bytes, fwd_bytes, 1);
}

static void process_ready_installs(tier_shard_t *sh) {
    while (sh->queues[Q_INSTALL].head >= 0) {
        uint64_t base_lp = (uint64_t)sh->queues[Q_INSTALL].head;
        page_meta_t *m0 = &sh->meta[base_lp];
        if (m0->state != PG_STAGED_READY || (m0->rd_slot < 0 && !(m0->flags & FL_RESCUE_HEAP))) {
            q_remove(sh, base_lp);
            continue;
        }

        if (sh->engine == TIER_ENGINE_MOVE && m0->rd_slot >= 0) {
            int s0 = m0->rd_slot;
            int waiters[MOVE_BATCH_MAX];
            uint32_t run = 0;
            while (run < MOVE_BATCH_MAX && base_lp + run < sh->num_pages) {
                page_meta_t *mc = &sh->meta[base_lp + run];
                if (mc->q_id != Q_INSTALL || mc->state != PG_STAGED_READY || mc->rd_slot != s0 + (int)run) break;
                if (mc->flags & (FL_RESCUE_SLOT | FL_RESCUE_HEAP | FL_GHOST_MAPPED)) break;
                waiters[run] = (mc->flags & FL_DEMAND_WAITER) != 0;
                run++;
            }
            if (run >= 2u && sh->l1_budget_pages >= run + sh->ghost_nonres_pages) {
                if (sh->resident_pages + sh->ghost_nonres_pages + run > sh->l1_budget_pages)
                    shard_apply_budget_handoff(sh);
                if (sh->resident_pages + sh->ghost_nonres_pages + run > sh->l1_budget_pages) {
                    if (!sh->batch_active_head) sh->capacity_pressure_seen = 1;
                    uint64_t prot = (waiters[0] || (m0->flags & FL_BATCH_WAITER) || sh->warm_jobs_active > 0)
                                        ? base_lp : sh->last_demand_lp;
                    enforce_budget(sh, sh->l1_budget_pages - sh->ghost_nonres_pages - run, prot, 0);
                }
                if (sh->resident_pages + sh->ghost_nonres_pages + run <= sh->l1_budget_pages) {
                    for (uint32_t i = 0; i < run; i++) q_remove(sh, base_lp + i);
                    int rb_failed = 0;
                    size_t fwd_bytes = 0, rb_bytes = 0;
                    int mrc = uffd_move_range(sh->uffd_a, sh->uffd_e,
                                              (uint64_t)(uintptr_t)page_addr_l(sh, base_lp),
                                              (uint64_t)(uintptr_t)iobuf_ptr(sh, s0),
                                              (size_t)run * sh->page_size, 0, 0u,
                                              &rb_failed, &fwd_bytes, &rb_bytes);
                    if (mrc == 0) {
                        sh->stats.coalesced_moves++;
                        for (uint32_t i = 0; i < run; i++)
                            finish_install_ok(sh, base_lp + i, s0 + (int)i, 0, 0, !waiters[i], 0, 0, 0);
                        for (uint32_t i = 0; i < run; i++)
                            if (waiters[i]) (void)uffd_wake_page(sh, base_lp + i);
                        continue;
                    }
                    if (!rb_failed) {
                        for (uint32_t i = 0; i < run; i++) install_single(sh, base_lp + i, !waiters[i]);
                    } else {
                        size_t ps = sh->page_size;
                        sh->stats.io_errors++;
                        for (uint32_t i = 0; i < run; i++) {
                            size_t f_lo = (size_t)i * ps, f_hi = f_lo + ps;
                            size_t rb_loc = (rb_bytes > f_lo) ? ((rb_bytes < f_hi) ? (rb_bytes - f_lo) : ps) : 0u;
                            size_t fwd_loc = (fwd_bytes > f_lo) ? ((fwd_bytes < f_hi) ? (fwd_bytes - f_lo) : ps) : 0u;
                            recover_fwd_move_rb_failed_folio(sh, base_lp + i, s0 + (int)i, 0, waiters[i],
                                                             rb_loc, fwd_loc, 0);
                        }
                    }
                    continue;
                }
            }
        }

        q_remove(sh, base_lp);
        install_single(sh, base_lp, !(m0->flags & FL_DEMAND_WAITER));
    }
}

/* ============================================================================
 * Unified Prefetch Wave, Fault Handlers & UFFD Reader
 * ============================================================================ */

static void launch_prefetch_wave(tier_shard_t *sh, uint32_t tid, uint64_t trig_gp,
                                 const uint64_t *cands_g, size_t n_cands) {
    if (n_cands == 0) return;
    if (n_cands > MAX_PREFETCH_CAP) n_cands = MAX_PREFETCH_CAP;

    uint64_t loc_lps[MAX_PREFETCH_CAP], loc_prev[MAX_PREFETCH_CAP], prev_g = trig_gp;
    size_t loc_cnt = 0;
    for (size_t i = 0; i < n_cands; i++) {
        uint64_t g = cands_g[i], lp = 0;
        if (global_to_local(sh, g, &lp) &&
            sh->meta[lp].state == PG_ON_SSD && !(sh->meta[lp].flags & FL_WB_IN_FLIGHT)) {
            loc_lps[loc_cnt] = lp;
            loc_prev[loc_cnt++] = prev_g;
        }
        prev_g = g;
    }
    if (loc_cnt == 0) return;

    ssize_t sent = is_pred_policy(sh->policy)
                       ? (loc_cnt >= 3u ? (ssize_t)((loc_cnt * 2u) / 3u) : (loc_cnt >= 2u ? 1 : 0)) : -1;
    uint32_t eff_staged = sh->max_staged_limit;
    if (sh->engine == TIER_ENGINE_MOVE && sh->l1_budget_pages < 64u) {
        uint32_t l1_cap = (sh->l1_budget_pages >= 4u) ? (uint32_t)(sh->l1_budget_pages / 2u) : 1u;
        if (eff_staged > l1_cap) eff_staged = l1_cap;
    }

    int sub = 0;
    for (size_t i = 0; i < loc_cnt; i++) {
        uint64_t lp = loc_lps[i];
        page_meta_t *pm = &sh->meta[lp];
        int is_s = ((ssize_t)i == sent);
        if (pm->state != PG_ON_SSD || (pm->flags & FL_WB_IN_FLIGHT)) continue;
        if (sh->read_slots_used >= eff_staged) {
            if (sh->queues[Q_STAGED].count > 0) shard_drop_oldest_staged(sh);
            else break;
        }

        if (sh->l15 && l15_zpool_contains(sh->l15, lp)) {
            int slot = shard_alloc_read_slot(sh);
            if (slot < 0) break;
            int lrc = try_load_from_l15(sh, lp, slot);
            if (lrc == 1) {
                pm->state = PG_STAGED_READY; pm->rd_slot = slot;
                pm->last_tid = tid; pm->pred_prev = loc_prev[i];
                pm->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                if (is_s) pm->flags |= FL_IS_SENTINEL;
                sh->stats.prefetches_issued++;
                q_push(sh, is_s ? Q_STAGED : Q_INSTALL, lp);
                continue;
            }
            shard_release_slot(sh, slot, 1, 1, 0);
            if (lrc < 0) continue;
        }

        /* MOVE contiguous run coalescing: 128 KiB reads + up to 1 MiB batched UFFDIO_MOVE! */
        if (sh->engine == TIER_ENGINE_MOVE && !is_s) {
            uint64_t g0 = local_to_global(sh, lp);
            uint32_t avail_cap = (sh->read_slot_cap > sh->read_slots_used)
                                     ? (uint32_t)(sh->read_slot_cap - sh->read_slots_used) : 0u;
            uint32_t avail_stg = (eff_staged > sh->read_slots_used)
                                     ? (uint32_t)(eff_staged - sh->read_slots_used) : 0u;
            uint32_t max_k = avail_cap < avail_stg ? avail_cap : avail_stg;
            if (max_k > MOVE_BATCH_MAX) max_k = MOVE_BATCH_MAX;

            uint32_t k = 1u;
            while (k < max_k && i + k < loc_cnt && (ssize_t)(i + k) != sent) {
                uint64_t lpk = loc_lps[i + k];
                page_meta_t *pmk = &sh->meta[lpk];
                if (lpk != lp + k || pmk->state != PG_ON_SSD || (pmk->flags & FL_WB_IN_FLIGHT)) break;
                if (sh->l15 && l15_zpool_contains(sh->l15, lpk)) break;
                k++;
            }
            if (k >= 2u) {
                int32_t s0 = -1;
                uint32_t try_k = k;
                while (try_k >= 2u) {
                    if ((s0 = move_alloc_full_run(sh, try_k)) >= 0) break;
                    try_k = (try_k > 4u) ? (try_k / 2u) : (try_k - 1u);
                }
                if (s0 >= 0) {
                    uint32_t j = 0;
                    int hit_err = 0;
                    while (j < try_k) {
                        uint64_t lpj = lp + j, gj = g0 + j;
                        int sj = s0 + (int)j;
                        int coal = (j + 1u < try_k && io_engine_can_coalesce(sh->io, gj, gj + 1u));
                        uint32_t step = coal ? 2u : 1u;
                        io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
                        if (io_engine_submit_read_ext(sh->io, gj, iobuf_ptr(sh, sj), 0u,
                                                      (uint32_t)(sh->page_size * step),
                                                      (coal ? TAG_COALESCE_BIT : 0ULL) | lpj) != 0) {
                            hit_err = 1;
                            break;
                        }
                        for (uint32_t c = 0; c < step; c++) {
                            page_meta_t *pc = &sh->meta[lpj + c];
                            pc->state = PG_FETCHING; pc->rd_slot = sj + (int)c;
                            pc->last_tid = tid; pc->pred_prev = loc_prev[i + j + c];
                            pc->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                        }
                        sh->fetching_count += step;
                        sh->stats.prefetches_issued += step;
                        sub++;
                        j += step;
                    }
                    while (j < try_k) { shard_release_slot(sh, s0 + (int)j, 1, 1, 0); j++; }
                    if (hit_err) break;
                    i += (size_t)(try_k - 1u);
                    continue;
                }
            }
        }

        int slot = shard_alloc_read_slot(sh);
        if (slot < 0) break;
        io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
        if (shard_submit_read(sh, local_to_global(sh, lp), slot, lp) != 0) {
            shard_release_slot(sh, slot, 1, 1, 0);
            break;
        }
        pm->state = PG_FETCHING; pm->rd_slot = slot;
        pm->last_tid = tid; pm->pred_prev = loc_prev[i];
        pm->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        if (is_s) pm->flags |= FL_IS_SENTINEL;
        sh->fetching_count++;
        sh->stats.prefetches_issued++;
        sub++;
    }
    if (sub > 0) (void)flush_io_shard(sh);
}

static void advance_sentinel(tier_shard_t *sh, uint32_t tid, uint64_t lp, uint64_t prev_gp, int is_w) {
    uint64_t g_pg = local_to_global(sh, lp), preds[MAX_PREFETCH_CAP];
    predictor_feedback_tid(sh->pred, tid, 1);
    size_t n = predictor_advance_sentinel_tid(sh->pred, tid, g_pg, prev_gp, is_w, preds, sh->max_prefetch_depth);
    launch_prefetch_wave(sh, tid, g_pg, preds, n);
}

static void observe_and_prefetch(tier_shard_t *sh, uint32_t tid, uint64_t g_pg, int is_w) {
    uint64_t preds[MAX_PREFETCH_CAP];
    size_t n = predictor_observe_tid(sh->pred, tid, g_pg, is_w, preds, sh->max_prefetch_depth);
    launch_prefetch_wave(sh, tid, g_pg, preds, n);
}

/* M1 / M5: Handle a whole-folio MADV_DONTNEED hole on a resident folio.
 * Returns 1 if cleanly detached to PG_ON_SSD, 0 if parked on in-flight WB (caller must return). */
static int handle_whole_hole_resident(tier_shard_t *sh, uint64_t lp, uint32_t tid, int is_w) {
    page_meta_t *m = &sh->meta[lp];
    if (!(m->flags & FL_WB_IN_FLIGHT)) {
        detach_resident_to_ssd(sh, lp, 1, 0);
        return 1;
    }
    q_remove(sh, lp);
    m->state = PG_EVICTING_DIRTY;
    m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
    m->last_tid = tid;
    return 0;
}

/* ============================================================================
 * Phase 4.2b: 2-Phase Credit-Based Dynamic Multi-Shard DRAM Budget Lending
 * ============================================================================ */

static int maybe_rebalance_budgets(tier_shard_t *sh) {
    tier_arena_t *a = sh->parent;
    if (!a->dynamic_lending_enabled || atomic_load_explicit(&a->shutting_down, memory_order_acquire))
        return 0;
    if (pthread_mutex_trylock(&a->rebal_mu) != 0) return 0;

    uint64_t now = monotonic_ns();
    if (a->rebal_last_ns != 0 && now >= a->rebal_last_ns && (now - a->rebal_last_ns) < REBAL_INTERVAL_NS) {
        pthread_mutex_unlock(&a->rebal_mu);
        return 0;
    }
    a->rebal_last_ns = now;

    uint32_t K = a->num_shards;
    uint64_t misses[TIER_ARENA_MAX_SHARDS], res[TIER_ARENA_MAX_SHARDS], tgt[TIER_ARENA_MAX_SHARDS];
    for (uint32_t s = 0; s < K; s++) {
        misses[s] = atomic_load_explicit(&a->shards[s]->rebal_misses, memory_order_relaxed);
        res[s] = atomic_load_explicit(&a->shards[s]->rebal_resident, memory_order_relaxed);
        tgt[s] = atomic_load_explicit(&a->shards[s]->l1_budget_target, memory_order_relaxed);
    }

    /* Pick hottest shard h experiencing genuine miss pressure and capacity fullness. */
    int hot = -1;
    for (uint32_t s = 0; s < K; s++) {
        if (misses[s] < 8u || tgt[s] >= a->shards[s]->num_pages) continue;
        uint64_t hr = tgt[s] / 8u;
        if (hr < 4u) hr = 4u;
        if (hr > MOVE_BATCH_MAX) hr = MOVE_BATCH_MAX;
        uint64_t high_wm = (tgt[s] * 3u) / 4u;
        if (tgt[s] > hr && (tgt[s] - hr) < high_wm) high_wm = tgt[s] - hr;
        if (high_wm < 1u) high_wm = 1u;
        if (res[s] < high_wm) continue;
        if (hot < 0 || misses[s] > misses[hot]) hot = (int)s;
    }

    uint64_t total_xfer = 0;
    uint32_t wake_mask = 0;
    if (hot >= 0) {
        uint32_t h = (uint32_t)hot;
        uint64_t room_h = a->shards[h]->num_pages - tgt[h];
        for (uint32_t c = 0; c < K && room_h > 0; c++) {
            if (c == h) continue;
            uint64_t min_c = a->shards[c]->l1_budget_min;
            if (tgt[c] <= min_c) continue;
            if (misses[c] * 4u > misses[h]) continue;
            uint64_t slack = tgt[c] - min_c;
            uint64_t xfer = slack / 2u;
            if (xfer < 2u) xfer = 2u;
            if (xfer > slack) xfer = slack;
            if (xfer > room_h) xfer = room_h;
            if (xfer == 0) continue;
            tgt[c] -= xfer;
            tgt[h] += xfer;
            room_h -= xfer;
            total_xfer += xfer;
            wake_mask |= (1u << c);
        }
        if (total_xfer > 0) {
            /* Publish decreased donor targets before increased borrower target (sum <= total always). */
            for (uint32_t s = 0; s < K; s++)
                if (s != h) atomic_store_explicit(&a->shards[s]->l1_budget_target, tgt[s], memory_order_release);
            atomic_store_explicit(&a->shards[h]->l1_budget_target, tgt[h], memory_order_release);
            atomic_fetch_add_explicit(&a->rebalance_transfers, total_xfer, memory_order_relaxed);
            wake_mask |= (1u << h);
        }
    }

    /* Reset window miss counters on every evaluation so load shifts react immediately. */
    for (uint32_t s = 0; s < K; s++)
        atomic_store_explicit(&a->shards[s]->rebal_misses, 0u, memory_order_relaxed);

#ifdef MEMTIER_DEBUG_INVARIANTS
    {
        uint64_t sum_tgt = 0;
        for (uint32_t s = 0; s < K; s++) sum_tgt += tgt[s];
        if (sum_tgt != a->total_l1_budget_pages) {
            fprintf(stderr, "INVARIANT FAIL: target sum=%llu != total=%llu\n",
                    (unsigned long long)sum_tgt, (unsigned long long)a->total_l1_budget_pages);
            abort();
        }
    }
#endif
    pthread_mutex_unlock(&a->rebal_mu);

    for (uint32_t s = 0; s < K; s++) {
        if ((wake_mask & (1u << s)) && s != sh->shard_id)
            shard_signal_cmd_efd(a->shards[s]);
    }
    return 1;
}

static void shard_apply_budget_handoff(tier_shard_t *sh) {
    tier_arena_t *a = sh->parent;
    if (!a->dynamic_lending_enabled || atomic_load_explicit(&a->shutting_down, memory_order_acquire))
        return;

    uint64_t tgt = atomic_load_explicit(&sh->l1_budget_target, memory_order_acquire);

    /* Phase 1 (Donor): evict down to target first, then release free credits with release barrier. */
    if (sh->l1_budget_pages > tgt) {
        uint64_t used = sh->resident_pages + sh->ghost_nonres_pages;
        if (used > tgt) {
            uint64_t target_res = (tgt > sh->ghost_nonres_pages) ? (tgt - sh->ghost_nonres_pages) : 0u;
            enforce_budget(sh, target_res, UINT64_MAX, 0);
            used = sh->resident_pages + sh->ghost_nonres_pages;
        }
        uint64_t floor_now = (used > tgt) ? used : tgt;
        if (floor_now < sh->l1_budget_pages) {
            uint64_t give = sh->l1_budget_pages - floor_now;
            sh->l1_budget_pages -= give;
            atomic_store_explicit(&sh->l1_budget_cur_pub, sh->l1_budget_pages, memory_order_release);
            atomic_fetch_add_explicit(&a->shared_l1_credits, give, memory_order_release);
            demote_clean_guard(sh);
            for (uint32_t j = 0; j < a->num_shards; j++) {
                tier_shard_t *peer = a->shards[j];
                if (peer && peer != sh) {
                    uint64_t pt = atomic_load_explicit(&peer->l1_budget_target, memory_order_acquire);
                    uint64_t pc = atomic_load_explicit(&peer->l1_budget_cur_pub, memory_order_acquire);
                    if (pt > pc) shard_signal_cmd_efd(peer);
                }
            }
        }
        return;
    }

    /* Phase 2 (Borrower): atomically claim up to (tgt - cur) from shared_l1_credits. */
    if (sh->l1_budget_pages < tgt) {
        uint64_t want = tgt - sh->l1_budget_pages;
        uint64_t avail = atomic_load_explicit(&a->shared_l1_credits, memory_order_acquire);
        while (avail > 0) {
            uint64_t take = (want < avail) ? want : avail;
            if (atomic_compare_exchange_weak_explicit(&a->shared_l1_credits, &avail, avail - take,
                                                      memory_order_acq_rel, memory_order_acquire)) {
                sh->l1_budget_pages += take;
                atomic_store_explicit(&sh->l1_budget_cur_pub, sh->l1_budget_pages, memory_order_release);
                break;
            }
        }
    }
}

/* ============================================================================
 * Phase 4.1: Per-Shard Split Submit/Finish Explicit Batch-Prefetch Engine
 * ============================================================================ */

static void batch_account_done(tier_prefetch_batch_t *b, uint64_t n_done, int err, int drop_ref) {
    int do_free = 0;
    pthread_mutex_lock(&b->mu);
    if (err != 0 && b->status == 0) b->status = err;
    if (n_done >= b->remaining) b->remaining = 0;
    else b->remaining -= n_done;
    if (b->remaining == 0) pthread_cond_broadcast(&b->cv);
    if (drop_ref && --b->refcnt == 0) do_free = 1;
    pthread_mutex_unlock(&b->mu);
    if (do_free) {
        pthread_cond_destroy(&b->cv);
        pthread_mutex_destroy(&b->mu);
        free(b);
    }
}

static void batch_job_free(shard_batch_job_t *job) {
    if (!job) return;
    free(job->lps);
    free(job->warm_order);
    free(job->item_state);
    free(job->item_retries);
    free(job->item_retry_ns);
    free(job);
}

static inline uint64_t batch_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t batch_retry_backoff_ns(uint32_t retries) {
    uint32_t shift = (retries > 0u) ? (retries - 1u) : 0u;
    if (shift > 4u) shift = 4u;
    return 100000ULL << shift; /* 100 us .. 1.6 ms */
}

/* Increment/decrement per-page warm_pin for an active warm job (manager thread only).
 * Idempotent via job->warm_pinned so cancel/error paths can never double-unpin. */
static void batch_job_warm_pin(tier_shard_t *sh, shard_batch_job_t *job) {
    if (!job || !job->is_warm || job->warm_pinned || !sh->meta) return;
    for (size_t i = 0; i < job->count; i++) {
        if (job->lps[i] < sh->num_pages) sh->meta[job->lps[i]].warm_pin++;
    }
    job->warm_pinned = 1u;
    sh->warm_jobs_active++;
    sh->last_demand_lp = UINT64_MAX;
}

static void batch_job_warm_unpin(tier_shard_t *sh, shard_batch_job_t *job) {
    if (!job || !job->warm_pinned || !sh->meta) return;
    for (size_t i = 0; i < job->count; i++) {
        uint64_t lp = job->lps[i];
        if (lp < sh->num_pages && sh->meta[lp].warm_pin > 0u) sh->meta[lp].warm_pin--;
    }
    job->warm_pinned = 0u;
    if (sh->warm_jobs_active > 0u) sh->warm_jobs_active--;
}

/* Reorder resident non-ghost pages in job->warm_order[0..count-1] so index 0 sits at the MRU tail
 * and index count-1 sits at the LRU head (followed by demote_clean_guard). */
static void batch_job_warm_apply_order(tier_shard_t *sh, const shard_batch_job_t *job) {
    if (!job || !job->is_warm || !job->warm_order || !sh->meta) return;
    int touched_clean = 0;
    for (size_t i = job->count; i > 0; i--) {
        uint64_t lp = job->warm_order[i - 1u];
        if (lp >= sh->num_pages) continue;
        page_meta_t *m = &sh->meta[lp];
        if (!is_resident_state(sh, m->state) || (m->flags & FL_GHOST_MAPPED)) continue;
        if (m->q_id == Q_CLEAN_OLD || m->q_id == Q_CLEAN_GUARD) {
            q_remove(sh, lp);
            q_push(sh, Q_CLEAN_GUARD, lp);
            touched_clean = 1;
        } else if (m->q_id == Q_DIRTY) {
            q_remove(sh, lp);
            q_push(sh, Q_DIRTY, lp);
        }
    }
    if (touched_clean) demote_clean_guard(sh);
}

/* Finalize a completed shard batch job: unpin warm pages, apply hot-to-cold order, notify, free. */
static void batch_job_finish(tier_shard_t *sh, shard_batch_job_t *job, uint64_t done_now, int err_now) {
    batch_job_warm_unpin(sh, job);
    if (job->is_warm) batch_job_warm_apply_order(sh, job);
    batch_account_done(job->batch, done_now, err_now, 1);
    batch_job_free(job);
}

/* Binary search for local page index lp inside sorted unique job->lps[0..count-1]. */
static ssize_t batch_job_find_lp(const shard_batch_job_t *job, uint64_t lp) {
    size_t lo = 0, hi = job->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        uint64_t v = job->lps[mid];
        if (v == lp) return (ssize_t)mid;
        if (v < lp) lo = mid + 1u;
        else hi = mid;
    }
    return -1;
}

static void batch_drain_inbox(tier_shard_t *sh) {
    pthread_mutex_lock(&sh->batch_mu);
    shard_batch_job_t *in_h = sh->batch_inbox_head;
    shard_batch_job_t *in_t = sh->batch_inbox_tail;
    sh->batch_inbox_head = sh->batch_inbox_tail = NULL;
    pthread_mutex_unlock(&sh->batch_mu);
    if (!in_h) return;
    for (shard_batch_job_t *j = in_h; j; j = j->next) {
        if (j->is_warm) batch_job_warm_pin(sh, j);
    }
    if (sh->batch_active_tail) sh->batch_active_tail->next = in_h;
    else sh->batch_active_head = in_h;
    sh->batch_active_tail = in_t;
}

static void batch_notify_page(tier_shard_t *sh, uint64_t lp, int outcome) {
    shard_batch_job_t *prev = NULL, *cur = sh->batch_active_head;
    while (cur) {
        shard_batch_job_t *nxt = cur->next;
        uint64_t done_now = 0;
        int err_now = 0;
        ssize_t idx = batch_job_find_lp(cur, lp);
        if (idx >= 0 && cur->item_state[idx] == BATCH_ITEM_INFLIGHT) {
            cur->inflight_cnt--;
            if (sh->batch_inflight_total > 0) sh->batch_inflight_total--;
            int eff_out = outcome;
            if (eff_out == -EAGAIN) {
                if (sh->sticky_data_loss) {
                    eff_out = -EIO;
                } else if (++cur->item_retries[idx] > BATCH_MAX_ITEM_RETRIES) {
                    eff_out = -EBUSY;
                } else {
                    cur->item_retry_ns[idx] = batch_mono_ns() + batch_retry_backoff_ns(cur->item_retries[idx]);
                    sh->batch_retry_pending = 1;
                }
            }
            if (eff_out == 0 || (eff_out < 0 && eff_out != -EAGAIN)) {
                cur->item_state[idx] = BATCH_ITEM_DONE;
                done_now = 1u;
                err_now = eff_out;
            } else {
                if (eff_out != -EAGAIN) cur->item_retry_ns[idx] = 0u;
                cur->item_state[idx] = BATCH_ITEM_PENDING;
                cur->pending_cnt++;
                if ((size_t)idx < cur->cursor) cur->cursor = (size_t)idx;
            }
        }
        if (cur->pending_cnt == 0 && cur->inflight_cnt == 0) {
            if (prev) prev->next = nxt;
            else sh->batch_active_head = nxt;
            if (sh->batch_active_tail == cur) sh->batch_active_tail = prev;
            batch_job_finish(sh, cur, done_now, err_now);
        } else {
            if (done_now > 0) batch_account_done(cur->batch, done_now, err_now, 0);
            prev = cur;
        }
        cur = nxt;
    }
    sh->meta[lp].flags &= (uint16_t)~FL_BATCH_WAITER;
}

static void batch_cancel_all(tier_shard_t *sh, int err) {
    pthread_mutex_lock(&sh->batch_mu);
    sh->batch_closed = 1;
    shard_batch_job_t *in_h = sh->batch_inbox_head;
    shard_batch_job_t *in_t = sh->batch_inbox_tail;
    sh->batch_inbox_head = sh->batch_inbox_tail = NULL;
    pthread_mutex_unlock(&sh->batch_mu);

    if (in_h) {
        if (sh->batch_active_tail) sh->batch_active_tail->next = in_h;
        else sh->batch_active_head = in_h;
        sh->batch_active_tail = in_t;
    }
    shard_batch_job_t *cur = sh->batch_active_head;
    sh->batch_active_head = sh->batch_active_tail = NULL;
    sh->batch_inflight_total = 0;
    while (cur) {
        shard_batch_job_t *nxt = cur->next;
        batch_job_warm_unpin(sh, cur);
        for (size_t i = 0; i < cur->count; i++) {
            if (sh->meta && cur->lps[i] < sh->num_pages)
                sh->meta[cur->lps[i]].flags &= (uint16_t)~FL_BATCH_WAITER;
        }
        uint64_t left = (uint64_t)(cur->pending_cnt + cur->inflight_cnt);
        batch_account_done(cur->batch, left, (left > 0) ? err : 0, 1);
        batch_job_free(cur);
        cur = nxt;
    }
}

static int process_batch_prefetch(tier_shard_t *sh) {
    batch_drain_inbox(sh);
    sh->batch_retry_pending = 0;
    if (!sh->batch_active_head) return 0;

    uint32_t slot_lim = (sh->read_slot_cap >= 8u) ? (sh->read_slot_cap - 2u) : sh->read_slot_cap;
    if (slot_lim < 1u) slot_lim = 1u;
    size_t win_lim = (size_t)slot_lim;
    if (sh->l1_budget_pages > 0 && (size_t)sh->l1_budget_pages < win_lim)
        win_lim = (size_t)sh->l1_budget_pages;
    if (win_lim < 1u) win_lim = 1u;

    uint64_t now_t = 0u;
    int made_progress = 0, sub = 0, any_backed_off = 0;
    shard_batch_job_t *prev = NULL, *cur = sh->batch_active_head;
    while (cur) {
        shard_batch_job_t *nxt = cur->next;
        uint64_t done_now = 0;
        int err_now = 0;
        size_t first_pending = cur->count;

        for (size_t idx = cur->cursor; idx < cur->count; idx++) {
            if (cur->item_state[idx] != BATCH_ITEM_PENDING) continue;
            if (cur->item_retry_ns[idx] != 0u) {
                if (now_t == 0u) now_t = batch_mono_ns();
                if (now_t < cur->item_retry_ns[idx]) {
                    any_backed_off = 1;
                    if (first_pending == cur->count) first_pending = idx;
                    continue;
                }
                cur->item_retry_ns[idx] = 0u;
            }
            uint64_t lp = cur->lps[idx];
            page_meta_t *m = &sh->meta[lp];

            /* Already resident & usable (clean/dirty/COPY-cleaning, non-ghost): refresh recency & complete. */
            int usable_res = ((m->state == PG_RESIDENT_CLEAN || m->state == PG_RESIDENT_DIRTY) ||
                              (sh->engine == TIER_ENGINE_COPY && m->state == PG_CLEANING)) &&
                             !(m->flags & FL_GHOST_MAPPED);
            if (usable_res) {
                if (m->q_id == Q_CLEAN_OLD || m->q_id == Q_CLEAN_GUARD) {
                    q_remove(sh, lp);
                    q_push(sh, Q_CLEAN_GUARD, lp);
                } else if (m->q_id == Q_DIRTY) {
                    q_remove(sh, lp);
                    q_push(sh, Q_DIRTY, lp);
                }
                cur->item_state[idx] = BATCH_ITEM_DONE;
                cur->pending_cnt--;
                done_now++;
                sh->last_op_was_batch = 1;
                made_progress = 1;
                continue;
            }

            /* Resident ghost folio: try clearing to PG_ON_SSD before refetching cleanly. */
            if (is_resident_state(sh, m->state) && (m->flags & FL_GHOST_MAPPED)) {
                if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                    detach_resident_to_ssd(sh, lp, 0, 0);
                } else if (sh->sticky_data_loss || ++cur->item_retries[idx] > BATCH_MAX_ITEM_RETRIES) {
                    cur->item_state[idx] = BATCH_ITEM_DONE;
                    cur->pending_cnt--;
                    done_now++;
                    if (err_now == 0) err_now = sh->sticky_data_loss ? -EIO : -EBUSY;
                    made_progress = 1;
                    continue;
                } else {
                    if (now_t == 0u) now_t = batch_mono_ns();
                    cur->item_retry_ns[idx] = now_t + batch_retry_backoff_ns(cur->item_retries[idx]);
                    any_backed_off = 1;
                    if (first_pending == cur->count) first_pending = idx;
                    continue;
                }
            }

            /* Already staged in RAM: promote into Q_INSTALL and attach watcher (no extra read slot). */
            if (m->state == PG_STAGED_READY) {
                if (m->q_id == Q_STAGED || m->q_id == Q_RESCUE) {
                    q_remove(sh, lp);
                    m->flags &= (uint16_t)~FL_IS_SENTINEL;
                    q_push(sh, Q_INSTALL, lp);
                }
                m->flags |= FL_BATCH_WAITER;
                cur->item_state[idx] = BATCH_ITEM_INFLIGHT;
                cur->pending_cnt--;
                cur->inflight_cnt++;
                sh->batch_inflight_total++;
                made_progress = 1;
                continue;
            }

            /* Already in-flight (fetch or dirty writeback): attach watcher without duplicate NVMe I/O! */
            if (m->state == PG_FETCHING || m->state == PG_EVICTING_DIRTY || (m->flags & FL_WB_IN_FLIGHT)) {
                if (m->state == PG_FETCHING) m->flags &= (uint16_t)~FL_IS_SENTINEL;
                m->flags |= FL_BATCH_WAITER;
                cur->item_state[idx] = BATCH_ITEM_INFLIGHT;
                cur->pending_cnt--;
                cur->inflight_cnt++;
                sh->batch_inflight_total++;
                made_progress = 1;
                continue;
            }

            /* PG_ON_SSD: respect sliding-window budget & read-slot cap. */
            if (sh->batch_inflight_total >= win_lim) {
                if (first_pending == cur->count) first_pending = idx;
                break;
            }
            if (sh->read_slots_used >= slot_lim) {
                if (sh->queues[Q_STAGED].count > 0) shard_drop_oldest_staged(sh);
                if (sh->read_slots_used >= slot_lim) {
                    if (first_pending == cur->count) first_pending = idx;
                    break;
                }
            }

            /* L1.5 compressed DRAM promotion fast path. */
            if (sh->l15 && l15_zpool_contains(sh->l15, lp)) {
                int slot = shard_alloc_read_slot(sh);
                if (slot < 0) { if (first_pending == cur->count) first_pending = idx; break; }
                int lrc = try_load_from_l15(sh, lp, slot);
                if (lrc == 1) {
                    m->state = PG_STAGED_READY; m->rd_slot = slot;
                    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                    m->flags |= FL_BATCH_WAITER;
                    q_push(sh, Q_INSTALL, lp);
                    cur->item_state[idx] = BATCH_ITEM_INFLIGHT;
                    cur->pending_cnt--; cur->inflight_cnt++; sh->batch_inflight_total++;
                    sh->stats.prefetches_issued++;
                    made_progress = 1;
                    continue;
                }
                shard_release_slot(sh, slot, 1, 1, 0);
                if (lrc < 0) {
                    cur->item_state[idx] = BATCH_ITEM_DONE;
                    cur->pending_cnt--; done_now++;
                    if (err_now == 0) err_now = lrc;
                    made_progress = 1;
                    continue;
                }
            }

            /* MOVE 128 KiB coalesced read when next pending item is lp + 1 on same stripe. */
            if (sh->engine == TIER_ENGINE_MOVE && idx + 1u < cur->count &&
                cur->item_state[idx + 1u] == BATCH_ITEM_PENDING && cur->lps[idx + 1u] == lp + 1u &&
                sh->batch_inflight_total + 2u <= win_lim && sh->read_slots_used + 2u <= slot_lim &&
                sh->meta[lp + 1u].state == PG_ON_SSD && !(sh->meta[lp + 1u].flags & FL_WB_IN_FLIGHT) &&
                !(sh->l15 && l15_zpool_contains(sh->l15, lp + 1u)) &&
                io_engine_can_coalesce(sh->io, local_to_global(sh, lp), local_to_global(sh, lp + 1u))) {
                int32_t s0 = move_alloc_full_run(sh, 2u);
                if (s0 >= 0) {
                    io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
                    int crc = io_engine_submit_read_ext(sh->io, local_to_global(sh, lp), iobuf_ptr(sh, s0),
                                                        0u, (uint32_t)(sh->page_size * 2u),
                                                        TAG_COALESCE_BIT | lp);
                    if (crc == 0) {
                        for (uint32_t c = 0; c < 2u; c++) {
                            page_meta_t *pc = &sh->meta[lp + c];
                            pc->state = PG_FETCHING; pc->rd_slot = s0 + (int)c;
                            pc->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                            pc->flags |= FL_BATCH_WAITER;
                            cur->item_state[idx + c] = BATCH_ITEM_INFLIGHT;
                        }
                        sh->fetching_count += 2u;
                        sh->stats.prefetches_issued += 2u;
                        cur->pending_cnt -= 2u; cur->inflight_cnt += 2u; sh->batch_inflight_total += 2u;
                        sub++; made_progress = 1;
                        idx++;
                        continue;
                    }
                    shard_release_slot(sh, s0, 1, 1, 0);
                    shard_release_slot(sh, s0 + 1, 1, 1, 0);
                    if (crc == -EAGAIN || crc == -EBUSY) {
                        if (first_pending == cur->count) first_pending = idx;
                        break;
                    }
                }
            }

            /* Single-page IO_PRIO_PREFETCH read (both MOVE and COPY engines). */
            int slot = shard_alloc_read_slot(sh);
            if (slot < 0) { if (first_pending == cur->count) first_pending = idx; break; }
            io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
            int rc = shard_submit_read(sh, local_to_global(sh, lp), slot, lp);
            if (rc != 0) {
                shard_release_slot(sh, slot, 1, 1, 0);
                if (rc == -EAGAIN || rc == -EBUSY) {
                    if (first_pending == cur->count) first_pending = idx;
                    break;
                }
                sh->stats.io_errors++;
                cur->item_state[idx] = BATCH_ITEM_DONE;
                cur->pending_cnt--; done_now++;
                if (err_now == 0) err_now = rc;
                made_progress = 1;
                continue;
            }
            m->state = PG_FETCHING; m->rd_slot = slot;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
            m->flags |= FL_BATCH_WAITER;
            sh->fetching_count++;
            sh->stats.prefetches_issued++;
            cur->item_state[idx] = BATCH_ITEM_INFLIGHT;
            cur->pending_cnt--; cur->inflight_cnt++; sh->batch_inflight_total++;
            sub++; made_progress = 1;
        }
        cur->cursor = first_pending;

        if (cur->pending_cnt == 0 && cur->inflight_cnt == 0) {
            if (prev) prev->next = nxt;
            else sh->batch_active_head = nxt;
            if (sh->batch_active_tail == cur) sh->batch_active_tail = prev;
            batch_job_finish(sh, cur, done_now, err_now);
        } else {
            if (done_now > 0) batch_account_done(cur->batch, done_now, err_now, 0);
            prev = cur;
        }
        cur = nxt;
    }
    if (sub > 0) (void)flush_io_shard(sh);
    sh->batch_retry_pending = any_backed_off;
    return made_progress;
}

static size_t shard_collect_hotset(const tier_shard_t *sh, uint64_t *out, size_t cap) {
    static const queue_id_t order[4] = {Q_CLEAN_GUARD, Q_DIRTY, Q_CLEAN_OLD, Q_CLEANING};
    size_t n = 0;
    for (int qi = 0; qi < 4 && n < cap; qi++) {
        for (int32_t cur = sh->queues[order[qi]].tail; cur >= 0 && n < cap; cur = sh->meta[cur].q_prev) {
            uint64_t lp = (uint64_t)cur;
            const page_meta_t *m = &sh->meta[lp];
            if (!is_resident_state(sh, m->state) || (m->flags & FL_GHOST_MAPPED)) continue;
            out[n++] = local_to_global(sh, lp);
        }
    }
    return n;
}

static void handle_missing(tier_shard_t *sh, uint64_t lp, uint32_t tid, int is_w) {
    page_meta_t *m = &sh->meta[lp];
    uint64_t g_pg = local_to_global(sh, lp);
    sh->last_demand_lp = lp;
    sh->last_op_was_batch = 0;

    for (int redispatch = 0; redispatch < 4; redispatch++) {
        if (m->state == PG_STAGED_READY) {
            int was_s = (m->q_id == Q_STAGED);
            uint64_t prev = m->pred_prev;
            q_remove(sh, lp);
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            m->last_tid = tid;
            if (was_s) sh->stats.sentinel_hits++; else sh->stats.prefetch_coalesced_hits++;
            install_single(sh, lp, 0);
            if (was_s) advance_sentinel(sh, tid, lp, prev, is_w);
            return;
        }
        if (m->state == PG_FETCHING) {
            int first = !(m->flags & FL_DEMAND_WAITER);
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            m->last_tid = tid;
            sh->stats.prefetch_coalesced_hits++;
            if (first && (m->flags & FL_IS_SENTINEL)) {
                m->flags &= (uint16_t)~FL_IS_SENTINEL;
                advance_sentinel(sh, tid, lp, m->pred_prev, is_w);
            }
            return;
        }
        if (sh->engine == TIER_ENGINE_MOVE && m->state == PG_EVICTING_DIRTY) {
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            m->last_tid = tid;
            sh->stats.evictions_cancelled++;
            return;
        }
        if (is_resident_state(sh, m->state)) {
            if (m->flags & FL_GHOST_MAPPED) {
                if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                    detach_resident_to_ssd(sh, lp, 0, 0);
                    continue;
                }
                shard_backoff_wait_us(sh, 1000u);
                (void)uffd_wake_page(sh, lp);
                return;
            }
            if (range_all_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 1) {
                predictor_note_hit(sh->pred, tid, g_pg, is_w);
                if (m->q_id == Q_CLEAN_GUARD) { q_remove(sh, lp); q_push(sh, Q_CLEAN_OLD, lp); }
                (void)uffd_wake_page(sh, lp);
                return;
            }
            if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
                if (handle_whole_hole_resident(sh, lp, tid, is_w)) continue;
                return;
            }
            int promote_dirty = (sh->engine == TIER_ENGINE_COPY) &&
                                (m->state == PG_RESIDENT_CLEAN || m->state == PG_CLEANING || m->state == PG_EVICTING_DIRTY);
            int arm_wp = (sh->engine == TIER_ENGINE_COPY) && !promote_dirty && m->state != PG_RESIDENT_DIRTY;
            int filled_any = 0;
            int zrc = zero_fill_holes_4k(sh, sh->uffd_a, (uint8_t *)page_addr_l(sh, lp),
                                         sh->page_size, arm_wp, 1, &filled_any);
            if (promote_dirty && filled_any) {
                if (m->state == PG_CLEANING || m->state == PG_EVICTING_DIRTY) sh->stats.evictions_cancelled++;
                q_remove(sh, lp);
                m->state = PG_RESIDENT_DIRTY;
                m->flags &= (uint16_t)~FL_WP_PROBE;
                q_push(sh, Q_DIRTY, lp);
                if (uffd_wp_page(sh, lp, 0) != 0) { sh->stats.io_errors++; m->flags |= FL_WP_STUCK; }
            }
            if (zrc != 0) sched_yield();
            (void)uffd_wake_page(sh, lp);
            return;
        }

        /* PG_ON_SSD: allocate read slot first, then re-check state for M1 L1.5 spill re-entrancy! */
        int slot = shard_alloc_read_guaranteed(sh);
        if (slot < 0) { sh->stats.capacity_refusals++; (void)uffd_wake_page(sh, lp); return; }
        if (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT)) {
            shard_release_slot(sh, slot, 1, 1, 0);
            continue;
        }
        sh->stats.demand_missing_faults++;
        sh->rebal_fault_ticks++;
        atomic_fetch_add_explicit(&sh->rebal_misses, 1u, memory_order_relaxed);
        if (sh->parent->dynamic_lending_enabled && sh->rebal_fault_ticks >= REBAL_FAULT_STRIDE) {
            if (maybe_rebalance_budgets(sh)) sh->rebal_fault_ticks = 0;
        }

        if (sh->l15) {
            int lrc = try_load_from_l15(sh, lp, slot);
            if (lrc == 1) {
                m->state = PG_STAGED_READY; m->rd_slot = slot; m->last_tid = tid;
                m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_RESCUE_SLOT);
                m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
                install_single(sh, lp, 0);
                observe_and_prefetch(sh, tid, g_pg, is_w);
                return;
            }
            if (lrc < 0) { shard_release_slot(sh, slot, 1, 1, 0); (void)uffd_wake_page(sh, lp); return; }
        }

        io_engine_set_next_prio(sh->io, IO_PRIO_DEMAND);
        int rc = shard_submit_read(sh, g_pg, slot, lp);
        for (int r = 0; (rc == -EAGAIN || rc == -EBUSY) &&
                        (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) && r < 8; r++) {
            (void)wait_and_drain_io(sh, 5);
            if (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT)) {
                shard_release_slot(sh, slot, 1, 1, 0);
                rc = -EINTR;
                break;
            }
            io_engine_set_next_prio(sh->io, IO_PRIO_DEMAND);
            rc = shard_submit_read(sh, g_pg, slot, lp);
        }
        if (rc == -EINTR && (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT))) continue;
        if (rc != 0) {
            shard_release_slot(sh, slot, 1, 1, 0);
            sh->stats.io_errors++;
            (void)uffd_wake_page(sh, lp);
            return;
        }
        m->state = PG_FETCHING; m->rd_slot = slot; m->last_tid = tid;
        m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_RESCUE_SLOT);
        m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
        sh->fetching_count++;
        (void)flush_io_shard(sh);
        observe_and_prefetch(sh, tid, g_pg, is_w);
        return;
    }
    (void)uffd_wake_page(sh, lp);
}

static void handle_wp(tier_shard_t *sh, uint64_t lp, uint32_t tid) {
    page_meta_t *m = &sh->meta[lp];
    if (sh->engine == TIER_ENGINE_COPY) {
        sh->stats.wp_faults++;
        predictor_note_hit(sh->pred, tid, local_to_global(sh, lp), 1);
    }
    /* F5 / M3: Always check FL_GHOST_MAPPED first regardless of m->state. */
    if (m->flags & FL_GHOST_MAPPED) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            if (is_resident_state(sh, m->state)) detach_resident_to_ssd(sh, lp, 0, 0);
            else ghost_clear_nonres(sh, lp);
        } else {
            shard_backoff_wait_us(sh, 1000u);
        }
        (void)uffd_wake_page(sh, lp);
        return;
    }
    if (is_resident_state(sh, m->state)) {
        if (sh->engine == TIER_ENGINE_MOVE) {
            /* M2: Never strand writer on transient UFFDIO_WRITEPROTECT(0) failure! */
            if (uffd_wp_page(sh, lp, 0) != 0) {
                sh->stats.io_errors++;
                sched_yield();
                (void)uffd_wake_page(sh, lp);
            }
            return;
        }
        if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
            if (handle_whole_hole_resident(sh, lp, tid, 1)) (void)uffd_wake_page(sh, lp);
            return;
        }
        int was_ev = (m->state == PG_EVICTING_DIRTY || m->state == PG_CLEANING);
        int rc = uffd_wp_page(sh, lp, 0);
        for (int t = 0; rc != 0 && rc != -ENOENT && t < 3; t++) {
            sh->stats.io_errors++; shard_backoff_wait_us(sh, 100u); rc = uffd_wp_page(sh, lp, 0);
        }
        if (rc == 0) {
            if (m->flags & FL_WP_PROBE) wp_probe_update(sh, tid, 1);
            m->flags &= (uint16_t)~(FL_WP_STUCK | FL_WP_PROBE); m->last_tid = tid;
            if (m->state != PG_RESIDENT_DIRTY) { q_remove(sh, lp); m->state = PG_RESIDENT_DIRTY; q_push(sh, Q_DIRTY, lp); }
            if (was_ev) sh->stats.evictions_cancelled++;
        } else if (rc == -ENOENT) {
            (void)uffd_wake_page(sh, lp);
        } else {
            sh->stats.io_errors++; m->flags |= FL_WP_STUCK;
            shard_backoff_wait_us(sh, 1000u);
            (void)uffd_wake_page(sh, lp);
        }
        return;
    }
    (void)unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh);
    (void)uffd_wake_page(sh, lp);
}

/* Drain up to 4 batches (128 faults, CE-8). Returns 1 if cap hit (more faults may remain), 0 when drained. */
static int handle_uffd_events(tier_shard_t *sh) {
    struct uffd_msg msgs[32];
    uint64_t base_addr = (uint64_t)(uintptr_t)sh->arena_base;
    int eintr_tries = 0;
    for (int batch = 0; batch < 4; batch++) {
        ssize_t n = read(sh->uffd_a, msgs, sizeof(msgs));
        if (n <= 0) {
            if (n < 0 && errno == EINTR && ++eintr_tries < 16) { batch--; continue; }
            return 0;
        }
        eintr_tries = 0;
        size_t cnt = (size_t)n / sizeof(struct uffd_msg);
        for (size_t i = 0; i < cnt; i++) {
            if (msgs[i].event != UFFD_EVENT_PAGEFAULT) continue;
            uint64_t addr = msgs[i].arg.pagefault.address;
            if (addr < base_addr || addr >= base_addr + sh->total_bytes) continue;
            uint64_t lp = 0;
            if (!global_to_local(sh, (addr - base_addr) / sh->page_size, &lp)) continue;
            uint32_t tid = msgs[i].arg.pagefault.feat.ptid;
            if (msgs[i].arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WP) handle_wp(sh, lp, tid);
            else handle_missing(sh, lp, tid, (msgs[i].arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WRITE) != 0);
        }
        if (cnt < 32u) return 0;
    }
    return 1;
}

/* ============================================================================
 * Unified CQE Drain, Inflight Drain, Evict-All & Manager Event Loop
 * ============================================================================ */

static inline int shard_poll_cqe(tier_shard_t *sh, uint64_t *tag, int32_t *res, uint32_t *flags) {
    if (sh->engine == TIER_ENGINE_COPY) {
        *flags = 0;
        return io_engine_poll_cqe(sh->io, tag, res);
    }
    return io_engine_poll_cqe_ex(sh->io, tag, res, flags);
}

static void complete_single_read(tier_shard_t *sh, uint64_t lp, int ok) {
    page_meta_t *m = &sh->meta[lp];
    sh->stats.ssd_reads++;
    if (sh->fetching_count > 0) sh->fetching_count--;
    if (!ok || m->state != PG_FETCHING) {
        if (!ok) sh->stats.io_errors++;
        if (m->rd_slot >= 0) { shard_release_slot(sh, m->rd_slot, 1, 1, 0); m->rd_slot = -1; }
        if (m->state == PG_FETCHING) {
            m->state = PG_ON_SSD;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
            (void)uffd_wake_page(sh, lp);
        }
        if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, -EIO);
        return;
    }
    if (sh->engine == TIER_ENGINE_MOVE) {
        m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
        compute_digest_safe(sh, iobuf_ptr(sh, m->rd_slot), lp);
    }
    m->state = PG_STAGED_READY;
    if ((m->flags & (FL_DEMAND_WAITER | FL_BATCH_WAITER)) || !(m->flags & FL_IS_SENTINEL)) {
        q_push(sh, Q_INSTALL, lp);
    } else {
        q_push(sh, Q_STAGED, lp);
        if (sh->queues[Q_STAGED].count > sh->max_staged_limit) shard_drop_oldest_staged(sh);
    }
}

static int ensure_ctrl_polls_armed(tier_shard_t *sh) {
    int sub = 0;
    if (!sh->uffd_poll_armed && io_engine_arm_poll_multi(sh->io, sh->uffd_a, TAG_POLL_UFFD) == 0) {
        sh->uffd_poll_armed = 1; sub++;
    }
    if (!sh->cmd_poll_armed && io_engine_arm_poll_multi(sh->io, sh->cmd_efd, TAG_POLL_CMD) == 0) {
        sh->cmd_poll_armed = 1; sub++;
    }
    if (!sh->timeout_armed && io_engine_arm_timeout_ms(sh->io, 50u, TAG_TIMEOUT) == 0) {
        sh->timeout_armed = 1; sub++;
    }
    if (sub > 0) (void)flush_io_shard(sh);
    return sh->uffd_poll_armed && sh->cmd_poll_armed && sh->timeout_armed;
}

static void drain_cqes(tier_shard_t *sh) {
    uint64_t tag = 0; int32_t res = 0; uint32_t flags = 0;
    while (shard_poll_cqe(sh, &tag, &res, &flags)) {
        if (tag & TAG_CTRL_BIT) {
            if (tag == TAG_POLL_UFFD) {
                sh->pending_uffd = 1;
                if (!(flags & IORING_CQE_F_MORE)) sh->uffd_poll_armed = 0;
            } else if (tag == TAG_POLL_CMD) {
                sh->pending_cmd = 1;
                if (!(flags & IORING_CQE_F_MORE)) sh->cmd_poll_armed = 0;
            } else if (tag == TAG_TIMEOUT) {
                sh->pending_timeout = 1;
                sh->timeout_armed = 0;
            }
            continue;
        }

        uint64_t lp = tag & TAG_LP_MASK;
        if (lp >= sh->num_pages) continue;
        page_meta_t *m = &sh->meta[lp];

        if (tag & TAG_WRITE_BIT) {
            sh->stats.ssd_writes++;
            int wb_slot = m->wb_slot;
            uint32_t exp_len = (sh->engine == TIER_ENGINE_MOVE) ? m->wb_len : (uint32_t)sh->page_size;
            m->wb_slot = -1; m->wb_len = 0;
            m->flags &= (uint16_t)~FL_WB_IN_FLIGHT;
            if (sh->wb_in_flight_count > 0) sh->wb_in_flight_count--;
            int ok = (res >= 0 && (uint32_t)res == exp_len);

            if (sh->engine == TIER_ENGINE_MOVE) {
                if (ok && wb_slot >= 0) {
                    m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
                    compute_digest_safe(sh, iobuf_ptr(sh, wb_slot), lp);
                } else {
                    sh->stats.io_errors++;
                    m->flags |= FL_KNOWN_DIRTY;
                }
                if (wb_slot >= 0 && ((m->flags & FL_DEMAND_WAITER) || !ok)) {
                    m->state = PG_STAGED_READY; m->rd_slot = wb_slot;
                    m->flags |= FL_RESCUE_SLOT;
                    sh->rescue_slots_used++;
                    q_push(sh, Q_INSTALL, lp);
                } else {
                    if (wb_slot >= 0) shard_release_slot(sh, wb_slot, 1, 0, 0);
                    m->state = PG_ON_SSD;
                    sh->stats.evictions_dirty++;
                    if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, 1);
                }
            } else {
                if (wb_slot >= 0) io_engine_free_buf(sh->io, wb_slot);
                int had_w = (m->flags & FL_DEMAND_WAITER) != 0;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_DEMAND_WRITE);
                if (!ok) {
                    sh->stats.io_errors++;
                    if (m->state == PG_EVICTING_DIRTY || m->state == PG_CLEANING) {
                        if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
                            detach_resident_to_ssd(sh, lp, 0, 0);
                        } else {
                            q_remove(sh, lp); m->state = PG_RESIDENT_DIRTY; q_push(sh, Q_DIRTY, lp);
                            if (uffd_wp_page(sh, lp, 0) != 0) { sh->stats.io_errors++; m->flags |= FL_WP_STUCK; }
                        }
                    }
                } else if (m->state == PG_CLEANING) {
                    q_remove(sh, lp); m->state = PG_RESIDENT_CLEAN; q_push(sh, Q_CLEAN_OLD, lp);
                } else if (m->state == PG_EVICTING_DIRTY) {
                    int grc = (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0)
                                  ? 0 : enter_ghost_wp_verified(sh, lp, 0);
                    copy_park_after_unmap_fail(sh, lp, grc, 0, 1);
                }
                if (m->flags & FL_BATCH_WAITER) {
                    int usable = ((m->state == PG_RESIDENT_CLEAN || m->state == PG_RESIDENT_DIRTY) &&
                                  !(m->flags & FL_GHOST_MAPPED));
                    batch_notify_page(sh, lp, usable ? 0 : 1);
                }
                if (had_w) (void)uffd_wake_page(sh, lp);
            }
        } else if (tag & TAG_COALESCE_BIT) {
            int ok = (res >= 0 && (size_t)res == sh->page_size * 2u);
            if (ok) sh->stats.coalesced_reads++;
            complete_single_read(sh, lp, ok);
            if (lp + 1u < sh->num_pages) complete_single_read(sh, lp + 1u, ok);
        } else {
            complete_single_read(sh, lp, res >= 0 && (size_t)res == sh->page_size);
        }
    }
}

static int drain_all_inflight(tier_shard_t *sh, int install_waiters) {
    int errs = 0;
    while (sh->fetching_count > 0 || sh->wb_in_flight_count > 0 || sh->queues[Q_INSTALL].count > 0) {
        int rc = flush_io_shard(sh);
        drain_cqes(sh);
        while (sh->queues[Q_INSTALL].head >= 0) {
            uint64_t lp = (uint64_t)sh->queues[Q_INSTALL].head;
            page_meta_t *m = &sh->meta[lp];
            q_remove(sh, lp);
            if (m->state != PG_STAGED_READY) continue;
            int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
            if ((install_waiters && (m->flags & FL_DEMAND_WAITER)) || (was_resc && (m->flags & FL_KNOWN_DIRTY))) {
                install_single(sh, lp, 0);
            } else {
                int w = (m->flags & FL_DEMAND_WAITER) != 0;
                abort_staged_slot(sh, lp, m->rd_slot, was_resc, 0, 0);
                if (m->flags & FL_BATCH_WAITER) batch_notify_page(sh, lp, 1);
                if (w) (void)uffd_wake_page(sh, lp);
            }
        }
        if (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) {
            if (rc < 0 && rc != -EAGAIN && rc != -EBUSY && ++errs >= 4) return rc;
            (void)wait_and_drain_io(sh, 5);
        }
    }
    while (sh->queues[Q_STAGED].count > 0) shard_drop_oldest_staged(sh);
    return 0;
}

static int evict_everything(tier_shard_t *sh) {
    int rc = 0;
    /* M4: Bounded convergence passes so transient writeback failures converge cleanly. */
    for (int pass = 0; pass < 16; pass++) {
        int drc = drain_all_inflight(sh, 1);
        if (drc != 0 && rc == 0) rc = drc;
        if (sh->queues[Q_RESCUE].count > 0) drain_rescue_queue_move(sh, 0, UINT32_MAX);
        if (sh->resident_pages > 0) enforce_budget(sh, 0, UINT64_MAX, 1);

        uint32_t wait_stalls = 0;
        while (sh->wb_in_flight_count > 0 || sh->fetching_count > 0 || sh->queues[Q_INSTALL].count > 0) {
            uint64_t errs_prev = sh->stats.io_errors;
            int wrc = wait_and_drain_io(sh, 5);
            if (sh->queues[Q_INSTALL].count > 0) (void)drain_all_inflight(sh, 0);
            if (((wrc < 0 && wrc != -EAGAIN && wrc != -EBUSY) || sh->stats.io_errors > errs_prev) &&
                ++wait_stalls >= 4u) break;
        }
        if (sh->queues[Q_RESCUE].count > 0) drain_rescue_queue_move(sh, 0, UINT32_MAX);
        if (sh->resident_pages == 0 && sh->ghost_nonres_pages == 0 &&
            sh->wb_in_flight_count == 0 && sh->fetching_count == 0 &&
            sh->queues[Q_INSTALL].count == 0 && sh->queues[Q_RESCUE].count == 0 &&
            sh->rescue_heap_count == 0)
            break;
    }

    int l15_err = 0;
    if (sh->l15) {
        sh->l15_sync_drain = 1;
        int prc;
        while ((prc = l15_zpool_drain_oldest(sh->l15, l15_spill_cb, sh)) == 1) {}
        sh->l15_sync_drain = 0;
        if (prc < 0) l15_err = prc;
    }
    sh->last_demand_lp = UINT64_MAX;
    sh->capacity_pressure_seen = 0;

    uint64_t l15_left = 0;
    if (sh->l15) {
        l15_zpool_stats_t lst;
        l15_zpool_get_stats(sh->l15, &lst);
        l15_left = lst.live_entries;
    }
    if (l15_err != 0) return l15_err;
    if (sh->sticky_data_loss != 0 || sh->rescue_heap_count > 0 ||
        sh->ghost_nonres_pages > 0 || sh->resident_pages > 0 ||
        sh->wb_in_flight_count > 0 || sh->fetching_count > 0 ||
        sh->queues[Q_INSTALL].count > 0 || sh->queues[Q_RESCUE].count > 0 || l15_left > 0)
        return (rc != 0) ? rc : -EIO;
    return rc;
}

/* Wait for next event batch on either COPY (poll) or MOVE (DEFER_TASKRUN io_uring + multishot poll).
 * Returns 0 when work is ready, 1 to retry loop, or <0 on fatal wait error. */
static int shard_wait_events(tier_shard_t *sh, int *hot_prev, int batch_ready,
                             int *do_uffd, int *do_cmd, int *do_timeout) {
    *do_uffd = *do_cmd = *do_timeout = 0;

    if (sh->engine == TIER_ENGINE_COPY) {
        struct pollfd pfds[3] = {
            {.fd = sh->uffd_a, .events = POLLIN},
            {.fd = io_engine_fd(sh->io), .events = POLLIN},
            {.fd = sh->cmd_efd, .events = POLLIN},
        };
        int poll_ms = batch_ready ? 0 : (sh->batch_retry_pending ? 1 : 50);
        int rc = poll(pfds, 3, poll_ms);
        if (rc < 0) {
            if (errno == EINTR) return 1;
            if (errno == ENOMEM || errno == EAGAIN) {
                int wrc = io_engine_wait_cqes_timeout(sh->io, 1u, 1000u);
                if (wrc < 0 && wrc != -ETIME && wrc != -EINTR) sched_yield();
                return 1;
            }
            return -errno;
        }
        if (pfds[1].revents & POLLIN) { drain_cqes(sh); process_ready_installs(sh); }
        *do_uffd = (pfds[0].revents & POLLIN) != 0;
        *do_cmd = (pfds[2].revents & POLLIN) != 0;
        *do_timeout = (rc == 0 && !batch_ready);
        return 0;
    }

    drain_cqes(sh);
    int has_work = (batch_ready || sh->pending_uffd || sh->pending_cmd ||
                    sh->pending_timeout || sh->queues[Q_INSTALL].count > 0);
    /* Brief zero-syscall userspace poll only while I/O or a fault burst is active (ZERO read(uffd) spins). */
    if (!has_work && (*hot_prev || sh->fetching_count > 0 || sh->wb_in_flight_count > 0)) {
        int max_spin = (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) ? 128 : 32;
        for (int spin = 0; spin < max_spin; spin++) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            drain_cqes(sh);
            if (sh->pending_uffd || sh->pending_cmd || sh->pending_timeout || sh->queues[Q_INSTALL].count > 0) {
                has_work = 1;
                break;
            }
        }
    }
    *hot_prev = 0;

    if (!has_work) {
        int all_armed = ensure_ctrl_polls_armed(sh);
        if (!all_armed && (sh->fetching_count > 0 || sh->wb_in_flight_count > 0)) {
            (void)flush_io_shard(sh);
            drain_cqes(sh);
            all_armed = ensure_ctrl_polls_armed(sh);
        }
        if (!(sh->pending_uffd || sh->pending_cmd || sh->pending_timeout || sh->queues[Q_INSTALL].count > 0)) {
            if (!all_armed || sh->batch_retry_pending) {
                (void)io_engine_wait_cqes_timeout(sh->io, 1u, all_armed ? 500u : 100u);
                drain_cqes(sh);
                if (!sh->uffd_poll_armed) sh->pending_uffd = 1;
            } else {
                int wrc = io_engine_wait_cqes(sh->io, 1);
                if (wrc < 0) {
                    if (wrc == -EINTR) return 1;
                    if (wrc == -ENOMEM || wrc == -EAGAIN) {
                        struct pollfd pfds[3] = {
                            {.fd = io_engine_fd(sh->io), .events = POLLIN},
                            {.fd = sh->cmd_efd, .events = POLLIN},
                            {.fd = sh->uffd_a, .events = POLLIN},
                        };
                        int prc = poll(pfds, 3, 1);
                        if (prc > 0) {
                            if (pfds[1].revents & POLLIN) sh->pending_cmd = 1;
                            if (pfds[2].revents & POLLIN) sh->pending_uffd = 1;
                        } else if (prc < 0 && errno != EINTR) {
                            sched_yield();
                        }
                        return 1;
                    }
                    return wrc;
                }
                drain_cqes(sh);
            }
        }
    }

    *do_timeout = sh->pending_timeout;
    *do_uffd = sh->pending_uffd;
    *do_cmd = sh->pending_cmd;
    sh->pending_timeout = sh->pending_uffd = sh->pending_cmd = 0;
    return 0;
}

/* Process one pending control RPC (cmd_efd already drained by manager_loop); returns 1 on CMD_STOP. */
static int handle_ctrl_cmd(tier_shard_t *sh) {
    pthread_mutex_lock(&sh->ctrl_mu);
    mgr_cmd_t op = (!sh->cmd_done) ? sh->cmd_op : CMD_NONE;
    tier_arena_stats_t *out = sh->cmd_stats_out;
    uint64_t *hot_out = sh->cmd_hot_out;
    size_t hot_cap = sh->cmd_hot_cap;
    pthread_mutex_unlock(&sh->ctrl_mu);
    if (op == CMD_NONE) return 0;

    int cmd_res = 0;
    size_t hot_cnt = 0;
    uint64_t budget_out = 0;
    if (op == CMD_EVICT_ALL) {
        cmd_res = evict_everything(sh);
        if (sh->persist_on_stop) {
            int s_rc = io_engine_sync(sh->io);
            if (cmd_res == 0) cmd_res = s_rc;
        }
    } else if (op == CMD_RESET_STATS) {
        memset(&sh->stats, 0, sizeof(sh->stats));
        sh->stats.peak_resident_pages = sh->resident_pages;
        predictor_reset_stats(sh->pred);
    } else if (op == CMD_GET_STATS && out) {
        *out = sh->stats;
        out->current_resident_pages = sh->resident_pages;
        out->l15_dram_bytes = sh->l15_dram_bytes;
        out->uffd_user_mode_only = sh->uffd_user_mode_only;
        predictor_get_stats(sh->pred, &out->pred_stats);
    } else if (op == CMD_SNAPSHOT_HOTSET && hot_out) {
        hot_cnt = shard_collect_hotset(sh, hot_out, hot_cap);
    } else if (op == CMD_SYNC_BUDGET) {
        shard_apply_budget_handoff(sh);
        budget_out = (sh->l1_budget_pages > sh->ghost_nonres_pages)
                         ? (sh->l1_budget_pages - sh->ghost_nonres_pages) : 0u;
    } else if (op == CMD_STOP) {
        batch_cancel_all(sh, -ECANCELED);
        if (sh->persist_on_stop) {
            cmd_res = evict_everything(sh);
            int s_rc = io_engine_sync(sh->io);
            if (cmd_res == 0) cmd_res = s_rc;
        } else {
            cmd_res = drain_all_inflight(sh, 0);
            if (sh->queues[Q_RESCUE].count > 0) drain_rescue_queue_move(sh, 0, UINT32_MAX);
            if ((sh->queues[Q_RESCUE].count > 0 || sh->rescue_heap_count > 0 ||
                 sh->sticky_data_loss != 0) && cmd_res == 0)
                cmd_res = -EIO;
        }
    }
    shard_check_invariants(sh);

    pthread_mutex_lock(&sh->ctrl_mu);
    sh->cmd_rc = cmd_res; sh->cmd_done = 1; sh->cmd_hot_cnt = hot_cnt; sh->cmd_budget_out = budget_out;
    if (op == CMD_STOP) sh->mgr_dead = 1;
    pthread_cond_broadcast(&sh->ctrl_cv);
    pthread_mutex_unlock(&sh->ctrl_mu);
    return op == CMD_STOP;
}

static void *manager_loop(void *arg) {
    tier_shard_t *sh = (tier_shard_t *)arg;
    block_async_signals();
    if (sh->engine == TIER_ENGINE_MOVE) (void)ensure_ctrl_polls_armed(sh);
    int hot_prev = 0, batch_ready = 0;

    for (;;) {
        int do_uffd = 0, do_cmd = 0, do_timeout = 0;
        int wrc = shard_wait_events(sh, &hot_prev, batch_ready, &do_uffd, &do_cmd, &do_timeout);
        batch_ready = 0;
        if (wrc > 0) continue;
        if (wrc < 0) {
            batch_cancel_all(sh, -ECANCELED);
            pthread_mutex_lock(&sh->ctrl_mu);
            sh->mgr_dead = 1; sh->cmd_rc = wrc; sh->cmd_done = 1;
            pthread_cond_broadcast(&sh->ctrl_cv);
            pthread_mutex_unlock(&sh->ctrl_mu);
            break;
        }

        if (do_cmd) {
            uint64_t v = 0;
            ssize_t ig = read(sh->cmd_efd, &v, sizeof(v));
            (void)ig;
        }
        if (sh->engine == TIER_ENGINE_MOVE && do_timeout) (void)ensure_ctrl_polls_armed(sh);
        if (do_cmd || do_timeout) shard_apply_budget_handoff(sh);
        process_ready_installs(sh);
        if (do_uffd) {
            hot_prev = 1;
            sh->last_op_was_batch = 0;
            if (handle_uffd_events(sh) && sh->engine == TIER_ENGINE_MOVE) sh->pending_uffd = 1;
            process_ready_installs(sh);
        }
        drain_cqes(sh);
        process_ready_installs(sh);
        for (int bp = 0; bp < 8; bp++) {
            int prog = process_batch_prefetch(sh);
            if (sh->queues[Q_INSTALL].count > 0) process_ready_installs(sh);
            if (!prog || !sh->batch_active_head || sh->batch_inflight_total > 0) break;
            if (bp == 7) batch_ready = 1;
        }
        shard_apply_budget_handoff(sh);
        if (sh->engine == TIER_ENGINE_MOVE) proactive_evict_move(sh);
        else proactive_clean_copy(sh);
        shard_check_invariants(sh);

        if ((do_cmd || do_timeout) && handle_ctrl_cmd(sh)) break;
    }
    return NULL;
}

/* ============================================================================
 * Per-Shard Control RPC, Lifecycle & Public Arena API
 * ============================================================================ */

static int send_shard_cmd(tier_shard_t *sh, mgr_cmd_t op, tier_arena_stats_t *out) {
    pthread_mutex_lock(&sh->ctrl_mu);
    while (sh->cmd_op != CMD_NONE && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    if (!sh->mgr_started || sh->mgr_dead) { pthread_mutex_unlock(&sh->ctrl_mu); return -ESHUTDOWN; }
    sh->cmd_op = op; sh->cmd_done = 0; sh->cmd_stats_out = out;
    sh->cmd_hot_out = NULL; sh->cmd_hot_cap = 0; sh->cmd_hot_cnt = 0;
    shard_signal_cmd_efd(sh);
    while (!sh->cmd_done && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    int rc = (!sh->cmd_done && sh->mgr_dead) ? -EIO : sh->cmd_rc;
    sh->cmd_op = CMD_NONE; sh->cmd_stats_out = NULL;
    pthread_cond_broadcast(&sh->ctrl_cv);
    pthread_mutex_unlock(&sh->ctrl_mu);
    return rc;
}

static int send_shard_snapshot_hotset(tier_shard_t *sh, uint64_t *out, size_t cap, size_t *out_cnt) {
    pthread_mutex_lock(&sh->ctrl_mu);
    while (sh->cmd_op != CMD_NONE && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    if (!sh->mgr_started || sh->mgr_dead) { pthread_mutex_unlock(&sh->ctrl_mu); return -ESHUTDOWN; }
    sh->cmd_op = CMD_SNAPSHOT_HOTSET; sh->cmd_done = 0; sh->cmd_stats_out = NULL;
    sh->cmd_hot_out = out; sh->cmd_hot_cap = cap; sh->cmd_hot_cnt = 0;
    shard_signal_cmd_efd(sh);
    while (!sh->cmd_done && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    int rc = (!sh->cmd_done && sh->mgr_dead) ? -EIO : sh->cmd_rc;
    if (out_cnt) *out_cnt = (rc == 0) ? sh->cmd_hot_cnt : 0;
    sh->cmd_op = CMD_NONE; sh->cmd_hot_out = NULL; sh->cmd_hot_cap = 0; sh->cmd_hot_cnt = 0;
    pthread_cond_broadcast(&sh->ctrl_cv);
    pthread_mutex_unlock(&sh->ctrl_mu);
    return rc;
}

static int send_shard_sync_budget(tier_shard_t *sh, uint64_t *out_usable) {
    pthread_mutex_lock(&sh->ctrl_mu);
    while (sh->cmd_op != CMD_NONE && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    if (!sh->mgr_started || sh->mgr_dead) { pthread_mutex_unlock(&sh->ctrl_mu); return -ESHUTDOWN; }
    sh->cmd_op = CMD_SYNC_BUDGET; sh->cmd_done = 0; sh->cmd_stats_out = NULL;
    sh->cmd_hot_out = NULL; sh->cmd_hot_cap = 0; sh->cmd_hot_cnt = 0; sh->cmd_budget_out = 0;
    shard_signal_cmd_efd(sh);
    while (!sh->cmd_done && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    int rc = (!sh->cmd_done && sh->mgr_dead) ? -EIO : sh->cmd_rc;
    if (out_usable) *out_usable = (rc == 0) ? sh->cmd_budget_out : 0u;
    sh->cmd_op = CMD_NONE; sh->cmd_budget_out = 0;
    pthread_cond_broadcast(&sh->ctrl_cv);
    pthread_mutex_unlock(&sh->ctrl_mu);
    return rc;
}

static int open_uffd(int *out_user_only) {
    if (out_user_only) *out_user_only = 0;
    int fd = (int)syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK);
    if (fd < 0 && errno == EPERM) {
        fd = (int)syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
        if (fd >= 0 && out_user_only) *out_user_only = 1;
    }
    return fd;
}

static int probe_uffd_move_support(void) {
    int fd = open_uffd(NULL);
    if (fd < 0) return 0;
    struct uffdio_api api = {.api = UFFD_API, .features = 0};
    int ok = (ioctl(fd, UFFDIO_API, &api) == 0 && (api.features & UFFD_FEATURE_MOVE) != 0);
    close(fd);
    return ok;
}

static int fill_random_bytes(void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = getrandom(p + done, len - done, 0);
        if (n < 0) { if (errno == EINTR) continue; return -errno; }
        if (n == 0) return -EIO;
        done += (size_t)n;
    }
    return 0;
}

static int shard_stop_thread(tier_shard_t *sh) {
    if (!sh || !sh->mgr_started) return 0;
    int rc = send_shard_cmd(sh, CMD_STOP, NULL);
    pthread_join(sh->mgr_thread, NULL);
    sh->mgr_started = 0;
    return rc;
}

static void shard_destroy(tier_shard_t *sh) {
    if (!sh) return;
    (void)shard_stop_thread(sh);
    batch_cancel_all(sh, -ECANCELED);
    if (sh->uffd_a >= 0 && sh->arena_base && sh->num_pages > 0) {
        struct uffdio_range r = {
            .start = (uint64_t)(uintptr_t)page_addr_g(sh, sh->pg_start),
            .len = sh->num_pages * sh->page_size,
        };
        ioctl(sh->uffd_a, UFFDIO_UNREGISTER, &r);
    }
    if (sh->uffd_e >= 0 && sh->iobuf) {
        struct uffdio_range r = {.start = (uint64_t)(uintptr_t)sh->iobuf, .len = (size_t)sh->pool_size * sh->page_size};
        ioctl(sh->uffd_e, UFFDIO_UNREGISTER, &r);
    }
    if (sh->uffd_a >= 0) close(sh->uffd_a);
    if (sh->uffd_e >= 0) close(sh->uffd_e);
    if (sh->cmd_efd >= 0) close(sh->cmd_efd);
    if (sh->pagemap_fd >= 0) close(sh->pagemap_fd);
    if (sh->iobuf) munmap(sh->iobuf, (size_t)sh->pool_size * sh->page_size);
    rescue_heap_destroy_all(sh);
    free(sh->l15_drain_buf);
    free(sh->stitch_buf);
#if defined(__SANITIZE_THREAD__)
    free(sh->tsan_tmp);
#endif
    free(sh->slot_in_use);
    free(sh->slot_has_frame);
    free(sh->slot_poisoned);
    free(sh->digests);
    l15_zpool_destroy(sh->l15);
    io_engine_close(sh->io);
    predictor_destroy(sh->pred);
    free(sh->meta);
    pthread_cond_destroy(&sh->ctrl_cv);
    pthread_mutex_destroy(&sh->ctrl_mu);
    pthread_mutex_destroy(&sh->batch_mu);
    free(sh);
}

static int open_and_register_uffd(tier_shard_t *sh, uint64_t features, const void *start,
                                  size_t len, uint64_t mode, int *out_fd) {
    int uo = 0, fd = open_uffd(&uo);
    if (fd < 0) return -errno;
    sh->uffd_user_mode_only |= (uint32_t)uo;
    *out_fd = fd;
    struct uffdio_api api = {.api = UFFD_API, .features = features};
    if (ioctl(fd, UFFDIO_API, &api) != 0) return -errno;
    struct uffdio_register reg = {
        .range = {.start = (uint64_t)(uintptr_t)start, .len = len},
        .mode = mode,
    };
    if (ioctl(fd, UFFDIO_REGISTER, &reg) != 0) return -errno;
    return 0;
}

static int shard_create(const tier_arena_config_t *cfg, tier_arena_t *parent, uint32_t sid,
                        const char *const *paths, int num_files, uint64_t pg_start,
                        uint64_t sh_pages, uint64_t sh_budget, tier_shard_t **out_sh) {
    if (sh_pages == 0) return -EINVAL;
    tier_shard_t *sh = calloc(1, sizeof(*sh));
    if (!sh) return -ENOMEM;

    sh->parent = parent;
    sh->uffd_a = sh->uffd_e = sh->cmd_efd = sh->pagemap_fd = -1;
    sh->shard_id = sid; sh->num_shards = parent->num_shards;
    sh->pg_start = pg_start; sh->global_num_pages = parent->num_pages; sh->num_pages = sh_pages;
    sh->shard_budget_pages = sh_budget; sh->l1_budget_pages = sh_budget;
    sh->last_demand_lp = UINT64_MAX;
    sh->capacity_pressure_seen = 0;
    sh->page_size = parent->page_size; sh->total_bytes = parent->total_bytes;
    sh->n_subpages = parent->page_size / VAES_SUBPAGE_BYTES;
    sh->arena_base = parent->base;
    sh->policy = cfg->policy; sh->engine = parent->active_engine;
    sh->max_prefetch_depth = cfg->max_prefetch_depth > MAX_PREFETCH_CAP ? MAX_PREFETCH_CAP : cfg->max_prefetch_depth;
    sh->unlink_on_close = (sid == 0) ? cfg->unlink_on_close : 0;
    sh->persist_on_stop = !cfg->unlink_on_close;
    pthread_mutex_init(&sh->ctrl_mu, NULL);
    pthread_cond_init(&sh->ctrl_cv, NULL);
    pthread_mutex_init(&sh->batch_mu, NULL);
    for (int i = 0; i < Q_NUM; i++) sh->queues[i].head = sh->queues[i].tail = -1;

    int err = -ENOMEM, rc = 0;
    if ((sh->pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC)) < 0) { err = -errno; goto fail; }
    sh->pagemap_scan_ok = probe_pagemap_scan_support(sh->pagemap_fd, sh->arena_base);

    uint32_t qd = cfg->io_queue_depth;
    if (qd == 0u) qd = (sh_budget < 32u) ? 16u : 64u;
    else if (qd < 16u) qd = 16u;
    if (parent->num_shards > 1u && qd > 64u) qd = qd / 2u < 64u ? 64u : qd / 2u;
    if (qd > POOL_BM_MAX / 2u) qd = POOL_BM_MAX / 2u;
    int use_move = (sh->engine == TIER_ENGINE_MOVE);

    if ((rc = io_engine_open_striped_deferred(paths, num_files, parent->num_pages, parent->page_size,
                                              qd, use_move, !use_move, &sh->io)) != 0) {
        err = rc; goto fail;
    }

    uint32_t pred_bits = 16u;
    if (sh_budget <= 16u || sh_pages <= 64u) pred_bits = 6u;
    else if (sh_budget < 64u || parent->num_pages < 256u) pred_bits = 8u;
    else if (sh_budget < 256u && parent->num_pages < 1024u) pred_bits = 12u;

    err = -ENOMEM;
    if (!(sh->pred = predictor_create(cfg->policy, parent->num_pages, sh->max_prefetch_depth, pred_bits))) goto fail;
    if (!(sh->meta = calloc(sh_pages, sizeof(page_meta_t)))) goto fail;
    for (uint64_t i = 0; i < sh_pages; i++) {
        sh->meta[i].q_prev = sh->meta[i].q_next = sh->meta[i].rd_slot = sh->meta[i].wb_slot = -1;
        sh->meta[i].pred_prev = UINT64_MAX;
    }

    uint32_t pool = io_engine_pool_size(sh->io);
    if (use_move && pool > POOL_BM_MAX) { err = -EINVAL; goto fail; }
    sh->pool_size = pool;
    sh->wb_reserve = pool / 4u < 4u ? 4u : pool / 4u;
    if (sh->wb_reserve >= pool) sh->wb_reserve = pool / 2u;
    sh->read_slot_cap = pool - sh->wb_reserve;
    sh->max_staged_limit = pool / 3u < 8u ? 8u : pool / 3u;
    if (sh->max_staged_limit > sh->read_slot_cap) sh->max_staged_limit = sh->read_slot_cap;
    sh->proactive_wb_cap = pool / 8u < sh->wb_reserve ? pool / 8u : sh->wb_reserve;
    if (sh->proactive_wb_cap < 4u) sh->proactive_wb_cap = sh->wb_reserve;

    if (use_move) {
        if (!(sh->digests = calloc(sh_pages * sh->n_subpages, sizeof(vaes_digest128_t)))) goto fail;
        if (posix_memalign((void **)&sh->stitch_buf, 4096, sh->page_size) != 0) goto fail;
#if defined(__SANITIZE_THREAD__)
        if (posix_memalign((void **)&sh->tsan_tmp, 4096, sh->page_size) != 0) goto fail;
#endif
        if (!(sh->slot_in_use = calloc(pool, 1)) || !(sh->slot_has_frame = calloc(pool, 1)) ||
            !(sh->slot_poisoned = calloc(pool, 1))) goto fail;

        if (cfg->l15_budget_pct > 0 && sh_budget > 4u) {
            uint64_t l15_pages = (sh_budget * (uint64_t)cfg->l15_budget_pct) / 100u;
            if (l15_pages > sh_budget - 4u) l15_pages = sh_budget - 4u;
            if (l15_pages > 0 && l15_zpool_create(sh->page_size, (size_t)l15_pages * sh->page_size, &sh->l15) == 0) {
                if (posix_memalign((void **)&sh->l15_drain_buf, 4096, sh->page_size) != 0) goto fail;
                l15_zpool_stats_t lst;
                l15_zpool_get_stats(sh->l15, &lst);
                sh->l15_dram_bytes = lst.total_dram_bytes;
                sh->l1_budget_pages = sh_budget - l15_pages;
            }
        }

        size_t iobuf_bytes = (size_t)pool * sh->page_size;
        sh->iobuf = mmap(NULL, iobuf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sh->iobuf == MAP_FAILED) { sh->iobuf = NULL; err = -errno; goto fail; }
        if (madvise(sh->iobuf, iobuf_bytes, MADV_DONTFORK) != 0) { err = -errno; goto fail; }
        (void)madvise(sh->iobuf, iobuf_bytes, MADV_NOHUGEPAGE);

        uint32_t init_full = sh->read_slot_cap;
        if (qd <= 16u && sh_budget < 32u) {
            uint32_t tiny_full = (sh_budget < 4u) ? (uint32_t)sh_budget : 4u;
            if (tiny_full < 2u) tiny_full = 2u;
            if (tiny_full < init_full) init_full = tiny_full;
        }
        memset(sh->iobuf, 0, (size_t)init_full * sh->page_size);
        for (uint32_t i = 0; i < init_full; i++) { sh->slot_has_frame[i] = 1; bm_set(&sh->full_bm, i); }
        for (uint32_t i = init_full; i < pool; i++) { sh->slot_has_frame[i] = 0; bm_set(&sh->empty_bm, i); }

        if ((rc = open_and_register_uffd(sh, UFFD_FEATURE_MOVE, sh->iobuf, iobuf_bytes,
                                         UFFDIO_REGISTER_MODE_MISSING, &sh->uffd_e)) != 0) {
            err = rc; goto fail;
        }
    }

    /* Register ONE contiguous VMA range [pg_start, pg_start + num_pages) per shard (<= 8 VMAs even at 512 GiB!). */
    uint64_t a_feat = UFFD_FEATURE_PAGEFAULT_FLAG_WP | UFFD_FEATURE_THREAD_ID |
                      UFFD_FEATURE_EXACT_ADDRESS | (use_move ? UFFD_FEATURE_MOVE : 0);
    if ((rc = open_and_register_uffd(sh, a_feat, page_addr_g(sh, sh->pg_start),
                                     sh->num_pages * sh->page_size,
                                     UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP,
                                     &sh->uffd_a)) != 0) {
        err = rc; goto fail;
    }

    if ((sh->cmd_efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) < 0) { err = -errno; goto fail; }
    sh->l1_budget_base = sh->l1_budget_pages;
    {
        uint64_t qtr = sh->l1_budget_base / 4u;
        sh->l1_budget_min = (qtr >= 4u) ? qtr : 4u;
        if (sh->l1_budget_min > sh->l1_budget_base) sh->l1_budget_min = sh->l1_budget_base;
    }
    atomic_init(&sh->l1_budget_target, sh->l1_budget_pages);
    atomic_init(&sh->l1_budget_cur_pub, sh->l1_budget_pages);
    atomic_init(&sh->rebal_misses, 0u);
    atomic_init(&sh->rebal_resident, 0u);
    *out_sh = sh;
    return 0;
fail:
    shard_destroy(sh);
    return err;
}

static int shard_start_thread(tier_shard_t *sh) {
    int prc = pthread_create(&sh->mgr_thread, NULL, manager_loop, sh);
    if (prc != 0) return -prc;
    sh->mgr_started = 1;
    return 0;
}

int tier_arena_create(const tier_arena_config_t *cfg, tier_arena_t **out_arena) {
    if (out_arena) *out_arena = NULL;
    if (!cfg || !out_arena || !cfg->backing_path || cfg->num_pages == 0 ||
        cfg->page_size < 4096 || (cfg->page_size % 4096) != 0 || cfg->page_size > 0x7ffff000u ||
        cfg->dram_budget_pages == 0 || cfg->dram_budget_pages > cfg->num_pages ||
        cfg->num_shards > TIER_ARENA_MAX_SHARDS || cfg->l15_budget_pct > 75u ||
        (int)cfg->engine_mode < (int)TIER_ENGINE_AUTO ||
        (int)cfg->engine_mode > (int)TIER_ENGINE_MOVE || cfg->stripe_files > 2u)
        return -EINVAL;
    if (cfg->policy != PRED_POLICY_NONE && cfg->policy != PRED_POLICY_READAHEAD && !is_pred_policy(cfg->policy))
        return -EINVAL;

    size_t total_bytes = 0, meta_bytes = 0;
    if (cfg->num_pages >= (uint64_t)INT32_MAX ||
        cfg->num_pages > (uint64_t)INT64_MAX / (uint64_t)cfg->page_size ||
        __builtin_mul_overflow((size_t)cfg->num_pages, cfg->page_size, &total_bytes) ||
        __builtin_mul_overflow((size_t)cfg->num_pages, sizeof(page_meta_t), &meta_bytes))
        return -EOVERFLOW;

    tier_engine_mode_t eng = TIER_ENGINE_COPY;
    if (cfg->engine_mode == TIER_ENGINE_MOVE) {
        if (cfg->page_size > VAES_MAX_SUBPAGES * VAES_SUBPAGE_BYTES || !probe_uffd_move_support())
            return -EOPNOTSUPP;
        eng = TIER_ENGINE_MOVE;
    } else if (cfg->engine_mode == TIER_ENGINE_AUTO) {
        if (cfg->page_size <= VAES_MAX_SUBPAGES * VAES_SUBPAGE_BYTES && probe_uffd_move_support())
            eng = TIER_ENGINE_MOVE;
    }

    /* AUTO (0) -> K=1 (1 VMA, unified dynamic DRAM budget, single predictor); explicit K in 1..8. */
    uint32_t K = (cfg->num_shards == 0u) ? 1u : cfg->num_shards;
    if (K > cfg->dram_budget_pages) return -EINVAL;

    char auto_path2[PATH_MAX];
    const char *paths[2] = {cfg->backing_path, NULL};
    int num_files = 1;
    if (cfg->backing_path2 && cfg->backing_path2[0] != '\0') {
        paths[1] = cfg->backing_path2;
        num_files = 2;
    } else if (cfg->stripe_files == 2u) {
        int pn = snprintf(auto_path2, sizeof(auto_path2), "%s.s1", cfg->backing_path);
        if (pn < 0 || (size_t)pn >= sizeof(auto_path2)) return -ENAMETOOLONG;
        paths[1] = auto_path2;
        num_files = 2;
    }

    tier_arena_t *a = calloc(1, sizeof(*a));
    if (!a) return -ENOMEM;
    pthread_mutex_init(&a->rebal_mu, NULL);
    atomic_init(&a->shared_l1_credits, 0u);
    atomic_init(&a->global_resident_pages, 0u);
    atomic_init(&a->global_peak_resident_pages, 0u);
    atomic_init(&a->rebalance_transfers, 0u);
    atomic_init(&a->shutting_down, 0);
    a->num_pages = cfg->num_pages; a->page_size = cfg->page_size;
    a->total_bytes = total_bytes; a->dram_budget_pages = cfg->dram_budget_pages;
    a->num_shards = K; a->active_engine = eng;

    int krc = fill_random_bytes(&a->vaes_key, sizeof(a->vaes_key));
    if (krc != 0) { tier_arena_destroy(a); return krc; }

    uint32_t zpages = 0u;
    if (eng == TIER_ENGINE_MOVE) {
        if (cfg->dram_budget_pages < 32u && (cfg->io_queue_depth == 0u || cfg->io_queue_depth <= 16u)) {
            zpages = (uint32_t)((cfg->dram_budget_pages + 1u) / 2u);
            if (zpages < 1u) zpages = 1u;
            if (zpages > MOVE_BATCH_MAX) zpages = MOVE_BATCH_MAX;
        } else {
            zpages = MOVE_BATCH_MAX;
        }
    }
    a->zero_buf_pages = zpages;
    size_t zbytes = (eng == TIER_ENGINE_MOVE) ? ((size_t)zpages * cfg->page_size) : 4096u;
    if (posix_memalign((void **)&a->zero_buf, 4096, zbytes) != 0 || !a->zero_buf) {
        tier_arena_destroy(a); return -ENOMEM;
    }
    memset(a->zero_buf, 0, zbytes);

    a->base = mmap(NULL, a->total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a->base == MAP_FAILED) { a->base = NULL; int e = -errno; tier_arena_destroy(a); return e; }
    if (madvise(a->base, a->total_bytes, MADV_DONTFORK) != 0) {
        int e = -errno; tier_arena_destroy(a); return e;
    }
    (void)madvise(a->base, a->total_bytes, MADV_NOHUGEPAGE);

    /* Allocate shard budgets proportionally to contiguous shard page counts: 1 <= sb[s] <= sh_pages[s], sum == budget. */
    uint64_t sh_start[TIER_ARENA_MAX_SHARDS], sh_pages[TIER_ARENA_MAX_SHARDS], sb[TIER_ARENA_MAX_SHARDS];
    uint64_t allocated = 0;
    for (uint32_t s = 0; s < K; s++) {
        sh_start[s] = shard_pg_start(cfg->num_pages, K, s);
        sh_pages[s] = shard_pg_count(cfg->num_pages, K, s);
        uint64_t share = (uint64_t)(((__uint128_t)cfg->dram_budget_pages * sh_pages[s]) / cfg->num_pages);
        if (share < 1u) share = 1u;
        if (share > sh_pages[s]) share = sh_pages[s];
        sb[s] = share;
        allocated += share;
    }
    while (allocated > cfg->dram_budget_pages) {
        int trimmed = 0;
        for (uint32_t s = 0; s < K && allocated > cfg->dram_budget_pages; s++)
            if (sb[s] > 1u) { sb[s]--; allocated--; trimmed = 1; }
        if (!trimmed) break;
    }
    while (allocated < cfg->dram_budget_pages) {
        int gave = 0;
        for (uint32_t s = 0; s < K && allocated < cfg->dram_budget_pages; s++)
            if (sb[s] < sh_pages[s]) { sb[s]++; allocated++; gave = 1; }
        if (!gave) break;
    }

    /* Transactional two-phase init across all K shards (M3): create all shards before touching files or spawning threads. */
    int any_lendable = 0;
    for (uint32_t s = 0; s < K; s++) {
        int rc = shard_create(cfg, a, s, paths, num_files, sh_start[s], sh_pages[s], sb[s], &a->shards[s]);
        if (rc != 0 || !a->shards[s]) { tier_arena_destroy(a); return (rc != 0) ? rc : -EIO; }
        a->total_l1_budget_pages += a->shards[s]->l1_budget_base;
        a->total_l15_dram_bytes += a->shards[s]->l15_dram_bytes;
        if (a->shards[s]->l1_budget_base > a->shards[s]->l1_budget_min) any_lendable = 1;
    }
    a->dynamic_lending_enabled = (K > 1u && any_lendable && a->total_l1_budget_pages < a->num_pages);
    int crc = io_engine_commit_backing(a->shards[0]->io, cfg->unlink_on_close);
    if (crc == 0 && cfg->materialize_pattern)
        crc = io_engine_materialize_pattern(a->shards[0]->io, cfg->init_pattern_seed);
    if (crc != 0) { tier_arena_destroy(a); return crc; }
    for (uint32_t s = 0; s < K; s++) {
        if ((crc = shard_start_thread(a->shards[s])) != 0) { tier_arena_destroy(a); return crc; }
    }
    io_engine_set_unlink_on_close(a->shards[0]->io, cfg->unlink_on_close);

    *out_arena = a;
    return 0;
}

int tier_arena_destroy_checked(tier_arena_t *a) {
    if (!a) return 0;
    atomic_store_explicit(&a->shutting_down, 1, memory_order_release);
    int first_err = 0;
    for (uint32_t s = 0; s < a->num_shards; s++) {
        if (a->shards[s]) {
            int rc = shard_stop_thread(a->shards[s]);
            if (rc != 0 && first_err == 0) first_err = rc;
        }
    }
    for (int s = (int)a->num_shards - 1; s >= 0; s--) {
        if (a->shards[s]) { shard_destroy(a->shards[s]); a->shards[s] = NULL; }
    }
    pthread_mutex_destroy(&a->rebal_mu);
    free(a->zero_buf);
    if (a->base) munmap(a->base, a->total_bytes);
    free(a);
    return first_err;
}

void tier_arena_destroy(tier_arena_t *a) { (void)tier_arena_destroy_checked(a); }
void *tier_arena_base(const tier_arena_t *a) { return a ? a->base : NULL; }
size_t tier_arena_total_bytes(const tier_arena_t *a) { return a ? a->total_bytes : 0; }

void tier_arena_reset_stats(tier_arena_t *a) {
    if (!a) return;
    for (uint32_t s = 0; s < a->num_shards; s++)
        if (a->shards[s]) (void)send_shard_cmd(a->shards[s], CMD_RESET_STATS, NULL);
    uint64_t cur_res = atomic_load_explicit(&a->global_resident_pages, memory_order_acquire);
    atomic_store_explicit(&a->global_peak_resident_pages, cur_res, memory_order_release);
    atomic_store_explicit(&a->rebalance_transfers, 0u, memory_order_release);
}

int tier_arena_evict_all(tier_arena_t *a) {
    if (!a) return -EINVAL;
    int first_err = 0;
    for (uint32_t s = 0; s < a->num_shards; s++) {
        if (a->shards[s]) {
            int rc = send_shard_cmd(a->shards[s], CMD_EVICT_ALL, NULL);
            if (rc != 0 && first_err == 0) first_err = rc;
        }
    }
    return first_err;
}

void tier_arena_get_stats(tier_arena_t *a, tier_arena_stats_t *out) {
    if (!a || !out) return;
    memset(out, 0, sizeof(*out));
    for (uint32_t s = 0; s < a->num_shards; s++) {
        if (!a->shards[s]) continue;
        tier_arena_stats_t sh_st;
        memset(&sh_st, 0, sizeof(sh_st));
        (void)send_shard_cmd(a->shards[s], CMD_GET_STATS, &sh_st);
        out->demand_missing_faults   += sh_st.demand_missing_faults;
        out->sentinel_hits           += sh_st.sentinel_hits;
        out->prefetch_coalesced_hits += sh_st.prefetch_coalesced_hits;
        out->wp_faults               += sh_st.wp_faults;
        out->evictions_clean         += sh_st.evictions_clean;
        out->evictions_dirty         += sh_st.evictions_dirty;
        out->evictions_cancelled     += sh_st.evictions_cancelled;
        out->prefetches_issued       += sh_st.prefetches_issued;
        out->prefetches_dropped      += sh_st.prefetches_dropped;
        out->ssd_reads               += sh_st.ssd_reads;
        out->ssd_writes              += sh_st.ssd_writes;
        out->peak_resident_pages     += sh_st.peak_resident_pages;
        out->current_resident_pages  += sh_st.current_resident_pages;
        out->io_errors               += sh_st.io_errors;
        out->capacity_refusals       += sh_st.capacity_refusals;
        out->uffd_user_mode_only     |= sh_st.uffd_user_mode_only;
        out->rescue_heap_spills      += sh_st.rescue_heap_spills;
        out->rescue_heap_installs    += sh_st.rescue_heap_installs;
        out->l15_hits                += sh_st.l15_hits;
        out->l15_puts                += sh_st.l15_puts;
        out->l15_bypasses            += sh_st.l15_bypasses;
        out->vaes_clean_skips        += sh_st.vaes_clean_skips;
        out->sparse_subpage_writes   += sh_st.sparse_subpage_writes;
        out->coalesced_reads         += sh_st.coalesced_reads;
        out->coalesced_moves         += sh_st.coalesced_moves;
        out->frames_recycled         += sh_st.frames_recycled;
        out->l15_dram_bytes          += sh_st.l15_dram_bytes;
        out->pred_stats.observations        += sh_st.pred_stats.observations;
        out->pred_stats.predictions_emitted += sh_st.pred_stats.predictions_emitted;
        out->pred_stats.feedback_useful     += sh_st.pred_stats.feedback_useful;
        out->pred_stats.feedback_wasted     += sh_st.pred_stats.feedback_wasted;
        out->pred_stats.stride_predictions  += sh_st.pred_stats.stride_predictions;
        out->pred_stats.markov2_predictions += sh_st.pred_stats.markov2_predictions;
        out->pred_stats.markov1_predictions += sh_st.pred_stats.markov1_predictions;
        out->pred_stats.dcpt_predictions    += sh_st.pred_stats.dcpt_predictions;
        out->pred_stats.bingo_predictions   += sh_st.pred_stats.bingo_predictions;
        out->pred_stats.shadow_probes       += sh_st.pred_stats.shadow_probes;
        out->pred_stats.shadow_hits         += sh_st.pred_stats.shadow_hits;
        out->pred_stats.wave_bloom_misses   += sh_st.pred_stats.wave_bloom_misses;
        out->pred_stats.evict_hits_noted    += sh_st.pred_stats.evict_hits_noted;
        out->pred_stats.memory_bytes        += sh_st.pred_stats.memory_bytes;
        if (sh_st.pred_stats.current_depth > out->pred_stats.current_depth)
            out->pred_stats.current_depth = sh_st.pred_stats.current_depth;
    }
    if (a->num_shards > 1u)
        out->peak_resident_pages = atomic_load_explicit(&a->global_peak_resident_pages, memory_order_acquire);
    out->rebalance_transfers = atomic_load_explicit(&a->rebalance_transfers, memory_order_acquire);
    out->active_shards = a->num_shards;
    out->active_engine = (uint32_t)a->active_engine;
}

/* ============================================================================
 * Phase 4.1 & 4.2a Public APIs: Split Batch-Prefetch & Atomic Hot-Set Warm-Up
 * ============================================================================ */

static int cmp_u64(const void *pa, const void *pb) {
    uint64_t a = *(const uint64_t *)pa, b = *(const uint64_t *)pb;
    return (a < b) ? -1 : (a > b ? 1 : 0);
}

typedef struct { uint64_t pg; size_t pos; } idx_pos_t;

static int cmp_idx_pos_by_pg(const void *pa, const void *pb) {
    const idx_pos_t *a = (const idx_pos_t *)pa, *b = (const idx_pos_t *)pb;
    if (a->pg != b->pg) return (a->pg < b->pg) ? -1 : 1;
    return (a->pos < b->pos) ? -1 : (a->pos > b->pos ? 1 : 0);
}

static int cmp_idx_pos_by_pos(const void *pa, const void *pb) {
    const idx_pos_t *a = (const idx_pos_t *)pa, *b = (const idx_pos_t *)pb;
    return (a->pos < b->pos) ? -1 : (a->pos > b->pos ? 1 : 0);
}

static int alloc_prefetch_batch(tier_arena_t *owner, uint64_t rem, uint32_t refs,
                                tier_prefetch_batch_t **out) {
    tier_prefetch_batch_t *b = calloc(1, sizeof(*b));
    if (!b) return -ENOMEM;
    if (pthread_mutex_init(&b->mu, NULL) != 0) { free(b); return -ENOMEM; }
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) {
        pthread_mutex_destroy(&b->mu); free(b); return -ENOMEM;
    }
    int rc = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    if (rc == 0) rc = pthread_cond_init(&b->cv, &attr);
    pthread_condattr_destroy(&attr);
    if (rc != 0) { pthread_mutex_destroy(&b->mu); free(b); return -rc; }
    b->owner = owner;
    b->remaining = rem;
    b->status = 0;
    b->refcnt = refs;
    *out = b;
    return 0;
}

static inline uint32_t arena_page_shard(const tier_arena_t *a, uint64_t g_pg) {
    for (uint32_t s = 0; s < a->num_shards; s++) {
        const tier_shard_t *sh = a->shards[s];
        if (g_pg >= sh->pg_start && g_pg < sh->pg_start + sh->num_pages) return s;
    }
    return 0;
}

/* Shared submission path for async prefetch (is_warm=0) and hot-to-cold warm-up (is_warm=1).
 * When is_warm!=0, page_indices must already be unique in hot-to-cold order: each shard job
 * keeps warm_order for post-warm LRU placement while sorting lps for O(log N) lookup & coalescing. */
static int prefetch_batch_internal(tier_arena_t *a,
                                   const uint64_t *page_indices,
                                   size_t count,
                                   int is_warm,
                                   tier_prefetch_batch_t **out_batch) {
    if (out_batch) *out_batch = NULL;
    if (!a || (count > 0 && !page_indices)) return -EINVAL;
    for (size_t i = 0; i < count; i++) {
        if (page_indices[i] >= a->num_pages) return -EINVAL;
    }
    if (atomic_load_explicit(&a->shutting_down, memory_order_acquire)) return -ECANCELED;
    if (count == 0) {
        if (!out_batch) return 0;
        return alloc_prefetch_batch(a, 0u, 1u, out_batch);
    }
    if (count > SIZE_MAX / sizeof(uint64_t)) return -ENOMEM;

    uint32_t K = a->num_shards;
    uint64_t *sorted = NULL;
    size_t sh_lo[TIER_ARENA_MAX_SHARDS] = {0}, sh_n[TIER_ARENA_MAX_SHARDS] = {0};
    uint32_t involved = 0;
    size_t u_cnt = count;

    if (!is_warm) {
        sorted = malloc(count * sizeof(uint64_t));
        if (!sorted) return -ENOMEM;
        memcpy(sorted, page_indices, count * sizeof(uint64_t));
        qsort(sorted, count, sizeof(uint64_t), cmp_u64);

        u_cnt = 0;
        for (size_t i = 0; i < count; i++) {
            if (u_cnt == 0 || sorted[i] != sorted[u_cnt - 1u]) sorted[u_cnt++] = sorted[i];
        }
        size_t pos = 0;
        for (uint32_t s = 0; s < K; s++) {
            uint64_t end_g = a->shards[s]->pg_start + a->shards[s]->num_pages;
            sh_lo[s] = pos;
            while (pos < u_cnt && sorted[pos] < end_g) pos++;
            sh_n[s] = pos - sh_lo[s];
            if (sh_n[s] > 0) involved++;
        }
    } else {
        for (size_t i = 0; i < count; i++) {
            sh_n[arena_page_shard(a, page_indices[i])]++;
        }
        for (uint32_t s = 0; s < K; s++) {
            if (sh_n[s] > 0) involved++;
        }
    }

    tier_prefetch_batch_t *b = NULL;
    int brc = alloc_prefetch_batch(a, (uint64_t)u_cnt, (out_batch ? 1u : 0u) + involved, &b);
    if (brc != 0) { free(sorted); return brc; }

    shard_batch_job_t *jobs[TIER_ARENA_MAX_SHARDS] = {0};
    for (uint32_t s = 0; s < K; s++) {
        if (sh_n[s] == 0) continue;
        shard_batch_job_t *j = calloc(1, sizeof(*j));
        uint64_t *lps = j ? malloc(sh_n[s] * sizeof(uint64_t)) : NULL;
        uint64_t *worder = (lps && is_warm) ? malloc(sh_n[s] * sizeof(uint64_t)) : NULL;
        uint8_t *sts = (lps && (!is_warm || worder)) ? calloc(sh_n[s], 1u) : NULL;
        uint16_t *irets = sts ? calloc(sh_n[s], sizeof(uint16_t)) : NULL;
        uint64_t *irns = irets ? calloc(sh_n[s], sizeof(uint64_t)) : NULL;
        if (!j || !lps || (is_warm && !worder) || !sts || !irets || !irns) {
            free(irns); free(irets); free(sts); free(worder); free(lps); free(j);
            for (uint32_t p = 0; p < s; p++) batch_job_free(jobs[p]);
            pthread_cond_destroy(&b->cv);
            pthread_mutex_destroy(&b->mu);
            free(b);
            free(sorted);
            return -ENOMEM;
        }
        if (!is_warm) {
            uint64_t base_g = a->shards[s]->pg_start;
            for (size_t i = 0; i < sh_n[s]; i++) lps[i] = sorted[sh_lo[s] + i] - base_g;
        }
        j->batch = b;
        j->lps = lps;
        j->warm_order = worder;
        j->item_state = sts;
        j->item_retries = irets;
        j->item_retry_ns = irns;
        j->count = sh_n[s];
        j->pending_cnt = sh_n[s];
        j->is_warm = is_warm ? 1u : 0u;
        jobs[s] = j;
    }
    free(sorted);

    if (is_warm) {
        size_t fill[TIER_ARENA_MAX_SHARDS] = {0};
        for (size_t i = 0; i < count; i++) {
            uint64_t pg = page_indices[i];
            uint32_t s = arena_page_shard(a, pg);
            jobs[s]->warm_order[fill[s]++] = pg - a->shards[s]->pg_start;
        }
        for (uint32_t s = 0; s < K; s++) {
            if (!jobs[s]) continue;
            memcpy(jobs[s]->lps, jobs[s]->warm_order, jobs[s]->count * sizeof(uint64_t));
            qsort(jobs[s]->lps, jobs[s]->count, sizeof(uint64_t), cmp_u64);
        }
    }

    int any_closed = 0;
    for (uint32_t s = 0; s < K; s++) {
        if (!jobs[s]) continue;
        tier_shard_t *sh = a->shards[s];
        pthread_mutex_lock(&sh->batch_mu);
        int closed = sh->batch_closed;
        if (!closed) {
            if (sh->batch_inbox_tail) sh->batch_inbox_tail->next = jobs[s];
            else sh->batch_inbox_head = jobs[s];
            sh->batch_inbox_tail = jobs[s];
        }
        pthread_mutex_unlock(&sh->batch_mu);
        if (closed) {
            any_closed = 1;
            batch_account_done(b, (uint64_t)jobs[s]->count, -ECANCELED, 1);
            batch_job_free(jobs[s]);
        } else {
            shard_signal_cmd_efd(sh);
        }
    }
    if (out_batch) {
        *out_batch = b;
        return 0;
    }
    return any_closed ? -ECANCELED : 0;
}

int tier_arena_prefetch_batch(tier_arena_t *a,
                              const uint64_t *page_indices,
                              size_t count,
                              tier_prefetch_batch_t **out_batch) {
    return prefetch_batch_internal(a, page_indices, count, 0, out_batch);
}

int tier_arena_poll_batch(tier_arena_t *a, tier_prefetch_batch_t *batch) {
    if (!a || !batch || batch->owner != a) return -EINVAL;
    pthread_mutex_lock(&batch->mu);
    int rc = (batch->remaining > 0) ? 0 : ((batch->status < 0) ? batch->status : 1);
    pthread_mutex_unlock(&batch->mu);
    return rc;
}

int tier_arena_wait_batch(tier_arena_t *a, tier_prefetch_batch_t *batch, uint64_t timeout_ns) {
    if (!a || !batch || batch->owner != a) return -EINVAL;
    pthread_mutex_lock(&batch->mu);
    if (batch->remaining == 0) {
        int rc = batch->status;
        pthread_mutex_unlock(&batch->mu);
        return rc;
    }
    if (timeout_ns == 0) {
        pthread_mutex_unlock(&batch->mu);
        return -ETIMEDOUT;
    }
    if (timeout_ns == UINT64_MAX) {
        while (batch->remaining > 0) pthread_cond_wait(&batch->cv, &batch->mu);
        int rc = batch->status;
        pthread_mutex_unlock(&batch->mu);
        return rc;
    }
    struct timespec dl;
    if (clock_gettime(CLOCK_MONOTONIC, &dl) != 0) {
        int e = -errno;
        pthread_mutex_unlock(&batch->mu);
        return e;
    }
    uint64_t add_sec = timeout_ns / 1000000000ULL;
    uint64_t add_nsec = timeout_ns % 1000000000ULL;
    uint64_t nsec = (uint64_t)dl.tv_nsec + add_nsec;
    if (nsec >= 1000000000ULL) { nsec -= 1000000000ULL; add_sec++; }
    if (add_sec > (uint64_t)INT64_MAX - (uint64_t)dl.tv_sec) {
        while (batch->remaining > 0) pthread_cond_wait(&batch->cv, &batch->mu);
        int rc = batch->status;
        pthread_mutex_unlock(&batch->mu);
        return rc;
    }
    dl.tv_sec += (time_t)add_sec;
    dl.tv_nsec = (long)nsec;
    while (batch->remaining > 0) {
        int w = pthread_cond_timedwait(&batch->cv, &batch->mu, &dl);
        if (w == EINTR) continue;
        if (w == ETIMEDOUT) {
            int rc = (batch->remaining == 0) ? batch->status : -ETIMEDOUT;
            pthread_mutex_unlock(&batch->mu);
            return rc;
        }
        if (w != 0) {
            pthread_mutex_unlock(&batch->mu);
            return -w;
        }
    }
    int rc = batch->status;
    pthread_mutex_unlock(&batch->mu);
    return rc;
}

void tier_arena_release_batch(tier_arena_t *a, tier_prefetch_batch_t *batch) {
    (void)a;
    if (!batch) return;
    int do_free = 0;
    pthread_mutex_lock(&batch->mu);
    if (--batch->refcnt == 0) do_free = 1;
    pthread_mutex_unlock(&batch->mu);
    if (do_free) {
        pthread_cond_destroy(&batch->cv);
        pthread_mutex_destroy(&batch->mu);
        free(batch);
    }
}

/* Distribute *rem_pool fairly across shards up to caps[s] in O(K^2) time. */
static void waterfill_budget(uint64_t *tgt, const uint64_t *caps, uint32_t K, uint64_t *rem_pool) {
    while (*rem_pool > 0) {
        uint32_t active = 0;
        uint64_t min_gap = UINT64_MAX;
        for (uint32_t s = 0; s < K; s++) {
            if (tgt[s] < caps[s]) {
                uint64_t gap = caps[s] - tgt[s];
                if (gap < min_gap) min_gap = gap;
                active++;
            }
        }
        if (active == 0) break;
        uint64_t step = *rem_pool / (uint64_t)active;
        if (step == 0) {
            for (uint32_t s = 0; s < K && *rem_pool > 0; s++) {
                if (tgt[s] < caps[s]) { tgt[s]++; (*rem_pool)--; }
            }
            break;
        }
        if (step > min_gap) step = min_gap;
        for (uint32_t s = 0; s < K; s++) {
            if (tgt[s] < caps[s]) { tgt[s] += step; *rem_pool -= step; }
        }
    }
}

/* Pre-rebalance dynamic multi-shard L1 budgets toward hot-to-cold demand and synchronously
 * query each shard's usable L1 budget (after donor->borrower 2-phase credit handoff). */
static int warm_pre_rebalance_and_sync(tier_arena_t *a, const idx_pos_t *pairs, size_t u_cnt,
                                       uint64_t usable[TIER_ARENA_MAX_SHARDS]) {
    uint32_t K = a->num_shards;
    for (uint32_t s = 0; s < TIER_ARENA_MAX_SHARDS; s++) usable[s] = 0;

    if (K > 1u && a->dynamic_lending_enabled) {
        pthread_mutex_lock(&a->rebal_mu);
        if (atomic_load_explicit(&a->shutting_down, memory_order_acquire)) {
            pthread_mutex_unlock(&a->rebal_mu);
            return -ECANCELED;
        }
        uint64_t cur_tgt[TIER_ARENA_MAX_SHARDS] = {0};
        uint64_t res_cap[TIER_ARENA_MAX_SHARDS] = {0};
        uint64_t tgt_cap[TIER_ARENA_MAX_SHARDS] = {0};
        uint64_t max_cap[TIER_ARENA_MAX_SHARDS] = {0};
        uint64_t new_tgt[TIER_ARENA_MAX_SHARDS] = {0};
        uint64_t seen[TIER_ARENA_MAX_SHARDS] = {0};
        uint64_t sum_min = 0;
        for (uint32_t s = 0; s < K; s++) {
            cur_tgt[s] = atomic_load_explicit(&a->shards[s]->l1_budget_target, memory_order_relaxed);
            uint64_t cur_res = atomic_load_explicit(&a->shards[s]->rebal_resident, memory_order_relaxed);
            uint64_t np_s = a->shards[s]->num_pages;
            max_cap[s] = np_s;
            tgt_cap[s] = (cur_tgt[s] < np_s) ? cur_tgt[s] : np_s;
            res_cap[s] = (cur_res < tgt_cap[s]) ? cur_res : tgt_cap[s];
            new_tgt[s] = a->shards[s]->l1_budget_min;
            sum_min += new_tgt[s];
        }
        uint64_t rem_pool = (a->total_l1_budget_pages > sum_min)
                                ? (a->total_l1_budget_pages - sum_min) : 0u;

        /* 1. Allocate spare credits strictly in hot-to-cold order across all shards. */
        for (size_t i = 0; i < u_cnt && rem_pool > 0; i++) {
            uint32_t s = arena_page_shard(a, pairs[i].pg);
            seen[s]++;
            if (seen[s] > new_tgt[s] && new_tgt[s] < max_cap[s]) {
                new_tgt[s]++;
                rem_pool--;
            }
        }
        /* 2. Preserve already-resident pages, then restore prior targets, then shard capacity. */
        waterfill_budget(new_tgt, res_cap, K, &rem_pool);
        waterfill_budget(new_tgt, tgt_cap, K, &rem_pool);
        waterfill_budget(new_tgt, max_cap, K, &rem_pool);

        uint64_t total_xfer = 0;
        for (uint32_t s = 0; s < K; s++) {
            if (new_tgt[s] > cur_tgt[s]) total_xfer += (new_tgt[s] - cur_tgt[s]);
        }
        if (total_xfer > 0) {
            /* Publish decreased donor targets before increased borrower targets (sum <= total always). */
            for (uint32_t s = 0; s < K; s++)
                if (new_tgt[s] <= cur_tgt[s])
                    atomic_store_explicit(&a->shards[s]->l1_budget_target, new_tgt[s], memory_order_release);
            for (uint32_t s = 0; s < K; s++)
                if (new_tgt[s] > cur_tgt[s])
                    atomic_store_explicit(&a->shards[s]->l1_budget_target, new_tgt[s], memory_order_release);
            atomic_fetch_add_explicit(&a->rebalance_transfers, total_xfer, memory_order_relaxed);
            a->rebal_last_ns = monotonic_ns();
            for (uint32_t s = 0; s < K; s++)
                atomic_store_explicit(&a->shards[s]->rebal_misses, 0u, memory_order_relaxed);
        }
#ifdef MEMTIER_DEBUG_INVARIANTS
        {
            uint64_t sum_tgt = 0;
            for (uint32_t s = 0; s < K; s++) {
                if (new_tgt[s] < a->shards[s]->l1_budget_min || new_tgt[s] > a->shards[s]->num_pages) {
                    fprintf(stderr, "INVARIANT FAIL: warm target s=%u tgt=%llu bounds=[%llu,%llu]\n",
                            s, (unsigned long long)new_tgt[s],
                            (unsigned long long)a->shards[s]->l1_budget_min,
                            (unsigned long long)a->shards[s]->num_pages);
                    abort();
                }
                sum_tgt += new_tgt[s];
            }
            if (sum_tgt != a->total_l1_budget_pages) {
                fprintf(stderr, "INVARIANT FAIL: warm target sum=%llu != total=%llu\n",
                        (unsigned long long)sum_tgt, (unsigned long long)a->total_l1_budget_pages);
                abort();
            }
        }
#endif
        pthread_mutex_unlock(&a->rebal_mu);

        /* Pass 1: sync all shards so every donor evicts excess pages and deposits credits. */
        for (uint32_t s = 0; s < K; s++) {
            int src = send_shard_sync_budget(a->shards[s], &usable[s]);
            if (src != 0) return (src == -ESHUTDOWN) ? -ECANCELED : src;
        }
        /* Pass 2: sync borrowers whose Pass-1 usable budget was below target so they claim credits. */
        for (uint32_t s = 0; s < K; s++) {
            uint64_t tgt_s = atomic_load_explicit(&a->shards[s]->l1_budget_target, memory_order_acquire);
            if (usable[s] < tgt_s) {
                int src = send_shard_sync_budget(a->shards[s], &usable[s]);
                if (src != 0) return (src == -ESHUTDOWN) ? -ECANCELED : src;
            }
        }
        return 0;
    }

    for (uint32_t s = 0; s < K; s++) {
        int src = send_shard_sync_budget(a->shards[s], &usable[s]);
        if (src != 0) return (src == -ESHUTDOWN) ? -ECANCELED : src;
    }
    return 0;
}

static int warm_pages_internal(tier_arena_t *a, const uint64_t *page_indices, size_t count, size_t *out_warmed) {
    if (out_warmed) *out_warmed = 0;
    if (!a || (count > 0 && !page_indices)) return -EINVAL;
    for (size_t i = 0; i < count; i++) {
        if (page_indices[i] >= a->num_pages) return -EINVAL;
    }
    if (atomic_load_explicit(&a->shutting_down, memory_order_acquire)) return -ECANCELED;
    if (count == 0) return 0;
    if (count > SIZE_MAX / sizeof(idx_pos_t)) return -ENOMEM;

    idx_pos_t *pairs = malloc(count * sizeof(idx_pos_t));
    if (!pairs) return -ENOMEM;
    for (size_t i = 0; i < count; i++) { pairs[i].pg = page_indices[i]; pairs[i].pos = i; }
    qsort(pairs, count, sizeof(idx_pos_t), cmp_idx_pos_by_pg);

    size_t u_cnt = 0;
    for (size_t i = 0; i < count; i++) {
        if (u_cnt == 0 || pairs[i].pg != pairs[u_cnt - 1u].pg) pairs[u_cnt++] = pairs[i];
    }
    qsort(pairs, u_cnt, sizeof(idx_pos_t), cmp_idx_pos_by_pos);

    uint64_t usable[TIER_ARENA_MAX_SHARDS];
    int rc = warm_pre_rebalance_and_sync(a, pairs, u_cnt, usable);
    if (rc != 0) { free(pairs); return rc; }

    size_t max_cap = (size_t)a->total_l1_budget_pages;
    if (u_cnt < max_cap) max_cap = u_cnt;
    uint64_t *warm_list = (max_cap > 0) ? malloc(max_cap * sizeof(uint64_t)) : NULL;
    if (max_cap > 0 && !warm_list) { free(pairs); return -ENOMEM; }

    /* Select hottest pages per shard strictly bounded by each shard's post-sync usable L1 budget. */
    uint64_t picked[TIER_ARENA_MAX_SHARDS] = {0};
    size_t warm_cnt = 0;
    for (size_t i = 0; i < u_cnt && warm_cnt < max_cap; i++) {
        uint64_t pg = pairs[i].pg;
        uint32_t s = arena_page_shard(a, pg);
        if (picked[s] < usable[s]) {
            warm_list[warm_cnt++] = pg;
            picked[s]++;
        }
    }
    free(pairs);
    if (warm_cnt == 0) { free(warm_list); return 0; }

    tier_prefetch_batch_t *b = NULL;
    rc = prefetch_batch_internal(a, warm_list, warm_cnt, 1, &b);
    free(warm_list);
    if (rc != 0) return rc;
    rc = tier_arena_wait_batch(a, b, UINT64_MAX);
    tier_arena_release_batch(a, b);
    if (rc == 0 && out_warmed) *out_warmed = warm_cnt;
    return rc;
}

int tier_arena_warm_pages(tier_arena_t *a, const uint64_t *page_indices, size_t count) {
    return warm_pages_internal(a, page_indices, count, NULL);
}

static inline void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static inline void put_le64(uint8_t *p, uint64_t v) {
    put_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_le32(p + 4, (uint32_t)(v >> 32));
}
static inline uint32_t get_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t get_le64(const uint8_t *p) {
    return (uint64_t)get_le32(p) | ((uint64_t)get_le32(p + 4) << 32);
}

static uint32_t crc32_ieee_update(uint32_t crc, const uint8_t *buf, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

/* Split path into an opened parent directory fd and validated basename (rejecting trailing '/', '.', '..'). */
static int split_parent_and_base(const char *path, int *out_dir_fd, const char **out_base) {
    *out_dir_fd = -1;
    *out_base = NULL;
    if (!path || path[0] == '\0') return -EINVAL;
    size_t plen = strlen(path);
    if (path[plen - 1u] == '/') return -EINVAL;

    const char *slash = strrchr(path, '/');
    const char *base = slash ? (slash + 1) : path;
    if (base[0] == '\0' || strcmp(base, ".") == 0 || strcmp(base, "..") == 0) return -EINVAL;
    if (strlen(base) + 40u > (size_t)NAME_MAX) return -ENAMETOOLONG;

    int dir_fd = -1;
    if (!slash) {
        dir_fd = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    } else if (slash == path) {
        dir_fd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    } else {
        size_t dlen = (size_t)(slash - path);
        if (dlen >= PATH_MAX) return -ENAMETOOLONG;
        char dir[PATH_MAX];
        memcpy(dir, path, dlen);
        dir[dlen] = '\0';
        dir_fd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }
    if (dir_fd < 0) return -errno;
    *out_dir_fd = dir_fd;
    *out_base = base;
    return 0;
}

static int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w > 0) { off += (size_t)w; continue; }
        if (w == 0) return -EIO;
        if (errno == EINTR) continue;
        return -errno;
    }
    return 0;
}

static int read_all_exact_fd(int fd, uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t r = read(fd, buf + off, len - off);
        if (r > 0) { off += (size_t)r; continue; }
        if (r == 0) return -EBADMSG;
        if (errno == EINTR) continue;
        return -errno;
    }
    return 0;
}

static int fsync_retry(int fd) {
    while (fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return -errno;
    }
    return 0;
}

int tier_arena_save_hotset(tier_arena_t *a, const char *path) {
    static _Atomic uint64_t tmp_seq = 0;
    if (!a) return -EINVAL;
    int dir_fd = -1;
    const char *base = NULL;
    int sp_rc = split_parent_and_base(path, &dir_fd, &base);
    if (sp_rc != 0) return sp_rc;

    struct stat st;
    if (fstatat(dir_fd, base, &st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (S_ISLNK(st.st_mode)) { close(dir_fd); return -ELOOP; }
        if (S_ISDIR(st.st_mode)) { close(dir_fd); return -EISDIR; }
        if (!S_ISREG(st.st_mode)) { close(dir_fd); return -EINVAL; }
    } else if (errno != ENOENT) {
        int e = -errno;
        close(dir_fd);
        return e;
    }

    uint32_t K = a->num_shards;
    size_t cap = (size_t)a->total_l1_budget_pages;
    if (cap == 0) cap = 1u;
    uint64_t *sh_bufs[TIER_ARENA_MAX_SHARDS] = {0};
    size_t sh_cnts[TIER_ARENA_MAX_SHARDS] = {0};
    int rc = 0;
    for (uint32_t s = 0; s < K; s++) {
        sh_bufs[s] = malloc(cap * sizeof(uint64_t));
        if (!sh_bufs[s]) { rc = -ENOMEM; break; }
        rc = send_shard_snapshot_hotset(a->shards[s], sh_bufs[s], cap, &sh_cnts[s]);
        if (rc != 0) break;
    }

    uint64_t *merged = NULL;
    size_t m_cnt = 0;
    if (rc == 0) {
        merged = malloc(cap * sizeof(uint64_t));
        if (!merged) rc = -ENOMEM;
        else {
            size_t max_len = 0;
            for (uint32_t s = 0; s < K; s++) if (sh_cnts[s] > max_len) max_len = sh_cnts[s];
            for (size_t i = 0; i < max_len && m_cnt < cap; i++) {
                for (uint32_t s = 0; s < K && m_cnt < cap; s++) {
                    if (i < sh_cnts[s]) merged[m_cnt++] = sh_bufs[s][i];
                }
            }
        }
    }
    for (uint32_t s = 0; s < K; s++) free(sh_bufs[s]);
    if (rc != 0) { free(merged); close(dir_fd); return rc; }

    size_t payload_bytes = 0;
    if (__builtin_mul_overflow(m_cnt, sizeof(uint64_t), &payload_bytes) ||
        payload_bytes > SIZE_MAX - TIER_HOTSET_HDR_BYTES) {
        free(merged); close(dir_fd); return -EOVERFLOW;
    }
    size_t total_sz = TIER_HOTSET_HDR_BYTES + payload_bytes;
    uint8_t *wire = malloc(total_sz);
    if (!wire) { free(merged); close(dir_fd); return -ENOMEM; }

    put_le64(wire + 0, TIER_HOTSET_MAGIC);
    put_le32(wire + 8, TIER_HOTSET_VERSION);
    put_le32(wire + 12, 0u);
    put_le64(wire + 16, a->num_pages);
    put_le64(wire + 24, (uint64_t)a->page_size);
    put_le64(wire + 32, (uint64_t)m_cnt);
    for (size_t i = 0; i < m_cnt; i++) put_le64(wire + TIER_HOTSET_HDR_BYTES + i * 8u, merged[i]);
    uint32_t crc = crc32_ieee_update(0u, wire + 16, total_sz - 16u);
    put_le32(wire + 12, crc);
    free(merged);

    char tmp_base[NAME_MAX + 1];
    int fd = -1;
    for (int tries = 0; tries < 16; tries++) {
        uint64_t seq = atomic_fetch_add_explicit(&tmp_seq, 1u, memory_order_relaxed);
        int pn = snprintf(tmp_base, sizeof(tmp_base), "%s.tmp.%ld.%llu",
                          base, (long)getpid(), (unsigned long long)seq);
        if (pn < 0 || (size_t)pn >= sizeof(tmp_base)) { rc = -ENAMETOOLONG; break; }
        fd = openat(dir_fd, tmp_base, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) { rc = -errno; break; }
    }
    if (fd < 0 && rc == 0) rc = -EEXIST;

    if (rc == 0) {
        rc = write_all_fd(fd, wire, total_sz);
        if (rc == 0) rc = fsync_retry(fd);
        int cl_rc = close(fd);
        if (rc == 0 && cl_rc != 0) rc = -errno;
        if (rc == 0) {
            if (fstatat(dir_fd, base, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                if (S_ISLNK(st.st_mode)) rc = -ELOOP;
                else if (S_ISDIR(st.st_mode)) rc = -EISDIR;
                else if (!S_ISREG(st.st_mode)) rc = -EINVAL;
            } else if (errno != ENOENT) {
                rc = -errno;
            }
            if (rc == 0 && renameat(dir_fd, tmp_base, dir_fd, base) != 0) rc = -errno;
        }
        if (rc != 0) (void)unlinkat(dir_fd, tmp_base, 0);
        else {
            int d_rc = fsync_retry(dir_fd);
            if (d_rc != 0 && d_rc != -EINVAL) rc = d_rc;
        }
    }
    free(wire);
    close(dir_fd);
    return rc;
}

int tier_arena_warm_from_hotset(tier_arena_t *a, const char *path, size_t *out_warmed) {
    if (out_warmed) *out_warmed = 0;
    if (!a || !path || path[0] == '\0') return -EINVAL;

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return -errno;

    struct stat st;
    if (fstat(fd, &st) != 0) { int e = -errno; close(fd); return e; }
    if (S_ISDIR(st.st_mode)) { close(fd); return -EISDIR; }
    if (!S_ISREG(st.st_mode)) { close(fd); return -EINVAL; }
    if (st.st_size < (off_t)TIER_HOTSET_HDR_BYTES) { close(fd); return -EBADMSG; }

    uint8_t hdr[TIER_HOTSET_HDR_BYTES];
    int rc = read_all_exact_fd(fd, hdr, sizeof(hdr));
    if (rc != 0) { close(fd); return rc; }

    uint64_t magic = get_le64(hdr + 0);
    uint32_t ver = get_le32(hdr + 8);
    uint32_t expected_crc = get_le32(hdr + 12);
    uint64_t total_pages = get_le64(hdr + 16);
    uint64_t page_size = get_le64(hdr + 24);
    uint64_t count = get_le64(hdr + 32);

    size_t payload_bytes = 0;
    if (magic != TIER_HOTSET_MAGIC || ver != TIER_HOTSET_VERSION ||
        total_pages != a->num_pages || page_size != (uint64_t)a->page_size ||
        count > a->num_pages || count > (uint64_t)(SIZE_MAX / sizeof(uint64_t)) ||
        __builtin_mul_overflow((size_t)count, sizeof(uint64_t), &payload_bytes) ||
        (uint64_t)st.st_size != (uint64_t)TIER_HOTSET_HDR_BYTES + (uint64_t)payload_bytes) {
        close(fd);
        return -EBADMSG;
    }

    uint8_t *raw = NULL;
    if (payload_bytes > 0) {
        raw = malloc(payload_bytes);
        if (!raw) { close(fd); return -ENOMEM; }
        rc = read_all_exact_fd(fd, raw, payload_bytes);
        if (rc != 0) { free(raw); close(fd); return rc; }
    }
    uint8_t extra = 0;
    ssize_t tr;
    do { tr = read(fd, &extra, 1u); } while (tr < 0 && errno == EINTR);
    close(fd);
    if (tr != 0) { free(raw); return (tr < 0) ? -errno : -EBADMSG; }

    uint32_t crc = crc32_ieee_update(0u, hdr + 16, TIER_HOTSET_HDR_BYTES - 16u);
    if (payload_bytes > 0) crc = crc32_ieee_update(crc, raw, payload_bytes);
    if (crc != expected_crc) { free(raw); return -EBADMSG; }

    uint64_t *pages = NULL;
    if (count > 0) {
        pages = malloc((size_t)count * sizeof(uint64_t));
        if (!pages) { free(raw); return -ENOMEM; }
        for (size_t i = 0; i < (size_t)count; i++) {
            pages[i] = get_le64(raw + i * 8u);
            if (pages[i] >= a->num_pages) { free(pages); free(raw); return -EBADMSG; }
        }
    }
    free(raw);

    size_t warmed = 0;
    rc = warm_pages_internal(a, pages, (size_t)count, &warmed);
    free(pages);
    if (rc == 0 && out_warmed) *out_warmed = warmed;
    return rc;
}

#ifdef MEMTIER_DEBUG_INVARIANTS
void tier_arena_debug_close_shard_batches(tier_arena_t *a, uint32_t shard_id) {
    if (!a || shard_id >= a->num_shards || !a->shards[shard_id]) return;
    pthread_mutex_lock(&a->shards[shard_id]->batch_mu);
    a->shards[shard_id]->batch_closed = 1;
    pthread_mutex_unlock(&a->shards[shard_id]->batch_mu);
}

void tier_arena_debug_set_shutting_down(tier_arena_t *a, int v) {
    if (!a) return;
    atomic_store_explicit(&a->shutting_down, v, memory_order_release);
}
#endif
