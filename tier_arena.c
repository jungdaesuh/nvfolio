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
#include <sys/syscall.h>
#include <unistd.h>

/* 1-to-1 state enum across both Wave 1A COPY and Wave 2A MOVE engines. */
typedef enum {
    PG_ON_SSD = 0, PG_FETCHING = 1, PG_STAGED_READY = 2,
    PG_RESIDENT_CLEAN = 3, PG_RESIDENT_DIRTY = 4, PG_EVICTING_DIRTY = 5, PG_CLEANING = 6,
} page_state_t;

typedef enum {
    Q_NONE = 0, Q_STAGED = 1, Q_INSTALL = 2, Q_CLEAN_OLD = 3,
    Q_CLEAN_GUARD = 4, Q_DIRTY = 5, Q_CLEANING = 6, Q_RESCUE = 7, Q_NUM = 8,
} queue_id_t;

typedef enum { CMD_NONE = 0, CMD_STOP, CMD_EVICT_ALL, CMD_RESET_STATS, CMD_GET_STATS } mgr_cmd_t;

#define TAG_WRITE_BIT    (1ULL << 63)
#define TAG_CTRL_BIT     (1ULL << 62)
#define TAG_COALESCE_BIT (1ULL << 61)
#define TAG_LP_MASK      ((1ULL << 60) - 1ULL)
#define TAG_POLL_UFFD    (TAG_CTRL_BIT | 1ULL)

/* /proc/self/pagemap entry bits (Linux ABI): distinguish mapped (present OR swapped) vs pte_none. */
#define PM_ENTRY_PRESENT (1ULL << 63)
#define PM_ENTRY_SWAPPED (1ULL << 62)
#define PM_ENTRY_UFFD_WP (1ULL << 57)
#define PM_ENTRY_MAPPED  (PM_ENTRY_PRESENT | PM_ENTRY_SWAPPED)
#define TAG_POLL_CMD     (TAG_CTRL_BIT | 2ULL)
#define TAG_TIMEOUT      (TAG_CTRL_BIT | 3ULL)
#define TAG_POLL_HINT    (TAG_CTRL_BIT | 4ULL)

#define FL_DEMAND_WAITER (1u << 0)
#define FL_IS_SENTINEL   (1u << 1)
#define FL_WB_IN_FLIGHT  (1u << 2)
#define FL_DEMAND_WRITE  (1u << 3)
#define FL_WP_STUCK      (1u << 4)
#define FL_WP_PROBE      (1u << 5)
#define FL_KNOWN_DIRTY   (1u << 6) /* Dirty vs SSD across L1<->L1.5 promotions (#50 invariant!) */
#define FL_RESCUE_SLOT   (1u << 7) /* wb_slot rescued into Q_INSTALL/Q_RESCUE without read_slot_cap */
#define FL_GHOST_MAPPED  (1u << 8)  /* Ghost subpages stayed mapped after failed rollback madvise (M3) */
#define FL_RESCUE_HEAP   (1u << 9)  /* Dirty folio retained in out-of-band aligned rescue_heap_head */
#define FL_EBUSY_SEEN    (1u << 10) /* Transient -EBUSY seen once; next -EBUSY uses WP+copy fallback */

#define MAX_PREFETCH_CAP 128u
#define MOVE_BATCH_MAX   16u       /* Up to 1 MiB contiguous UFFDIO_MOVE batch at 64 KiB */
#define POOL_BM_WORDS    16u       /* Up to 1024 iobuf slots per shard */
#define POOL_BM_MAX      (POOL_BM_WORDS * 64u)
#define SHARD_HINT_CAP   256u      /* Power-of-2 lock-free per-source SPSC hint ring */
#define SHARD_HINT_MASK  (SHARD_HINT_CAP - 1u)
#define UFFD_MAX_RETRIES 256

typedef struct { int32_t head, tail; uint64_t count; } pg_queue_t;

typedef struct {
    uint64_t pred_prev; /* Global page index of predicted predecessor */
    int32_t q_prev, q_next, rd_slot, wb_slot;
    uint32_t last_tid, wb_len;
    uint8_t state, q_id;
    uint16_t flags;
} page_meta_t; /* 40 bytes (36B payload + 4B tail alignment padding) */
_Static_assert(sizeof(page_meta_t) == 40, "page_meta_t layout changed");

/* O(1) contiguous slot allocator bitmap (preserves 128 KiB & 1 MiB coalescing under OOO CQEs). */
typedef struct {
    uint64_t words[POOL_BM_WORDS];
    uint32_t count;
} slot_bm_t;

/* Immutable cross-shard prefetch hint (zero shared page metadata -> preserves Invariant I-17!). */
typedef struct {
    uint64_t g_pg;
    uint64_t prev_gp;
    uint32_t tid;
    uint8_t is_w;
    uint8_t is_sentinel;
} shard_hint_t;

typedef struct {
    _Atomic uint32_t tail;
    uint8_t pad0[60];
    _Atomic uint32_t head;
    uint8_t pad1[60];
    shard_hint_t slots[SHARD_HINT_CAP];
} spsc_hint_ring_t;

typedef struct rescue_heap_node {
    uint64_t lp;
    uint8_t *buf;
    struct rescue_heap_node *next;
} rescue_heap_node_t;

typedef struct tier_shard {
    struct tier_arena *parent;
    uint32_t shard_id, num_shards;
    uint64_t stripe_pages, global_num_pages, num_pages;
    uint64_t shard_budget_pages, l1_budget_pages;
    uint64_t resident_pages, fetching_count, wb_in_flight_count, read_slots_used, rescue_slots_used;
    uint64_t poisoned_slots_count, ghost_nonres_pages, rescue_heap_count;
    uint64_t last_demand_lp;
    size_t page_size, total_bytes, n_subpages;
    void *arena_base;
    pred_policy_t policy;
    tier_engine_mode_t engine;
    uint32_t max_prefetch_depth, pool_size, wb_reserve, read_slot_cap;
    uint32_t max_staged_limit, proactive_wb_cap, wp_probe_ctr, uffd_user_mode_only;
    uint16_t tid_probe_ewma[64];
    int unlink_on_close, persist_on_stop, l15_sync_drain, sticky_data_loss;
    int uffd_a, uffd_e, cmd_efd, hint_efd, pagemap_fd, pagemap_scan_ok, mgr_started, cmd_done, cmd_rc, mgr_dead;
    int pending_uffd, pending_cmd, pending_hint, pending_timeout;
    int uffd_poll_armed, cmd_poll_armed, hint_poll_armed, timeout_armed;
    _Atomic int sleeping;

    io_engine_t *io;
    predictor_t *pred;
    l15_zpool_t *l15;
    uint64_t l15_dram_bytes;
    page_meta_t *meta;
    pg_queue_t queues[Q_NUM];
    rescue_heap_node_t *rescue_heap_head;

    /* Wave 2A Bidirectional UFFDIO_MOVE frame-recycling & VAES-128 diff state */
    uint8_t *iobuf;
    uint8_t *l15_drain_buf;
    uint8_t *stitch_buf;
#if defined(__SANITIZE_THREAD__)
    uint8_t *tsan_tmp;
#endif
    uint8_t *slot_in_use;
    uint8_t *slot_has_frame;
    uint8_t *slot_poisoned;
    slot_bm_t full_bm;
    slot_bm_t empty_bm;
    vaes_digest128_t *digests; /* num_pages * n_subpages last-SSD-synced 128-bit digests */

    /* Lock-free per-source-shard SPSC prefetch hint rings (consumer = this shard only). */
    spsc_hint_ring_t in_hints[TIER_ARENA_MAX_SHARDS];

    pthread_t mgr_thread;
    pthread_mutex_t ctrl_mu;
    pthread_cond_t ctrl_cv;
    mgr_cmd_t cmd_op;
    tier_arena_stats_t *cmd_stats_out;
    tier_arena_stats_t stats;
} tier_shard_t;

struct tier_arena {
    void *base;
    uint8_t *zero_buf; /* Shared read-only MOVE_BATCH_MAX * page_size zero buffer for batch refill */
    uint64_t num_pages, dram_budget_pages, stripe_pages;
    size_t page_size, total_bytes;
    uint32_t num_shards;
    tier_engine_mode_t active_engine;
    vaes_digest128_t vaes_key; /* Per-arena CSPRNG key for keyed VAES-128 dirty detection */
    _Atomic int shards_ready;
    tier_shard_t *shards[TIER_ARENA_MAX_SHARDS];
};

/* ============================================================================
 * Geometry, Contiguous Slot Bitmap & SPSC Hint Ring Primitives
 * ============================================================================ */

static inline uint32_t global_to_shard(const tier_shard_t *sh, uint64_t g_pg) {
    if (sh->num_shards <= 1u) return 0u;
    return (uint32_t)((g_pg / sh->stripe_pages) % (uint64_t)sh->num_shards);
}

static inline uint64_t local_to_global(const tier_shard_t *sh, uint64_t lp) {
    if (sh->num_shards <= 1u) return lp;
    uint64_t sp = sh->stripe_pages;
    uint64_t l_stripe = lp / sp;
    uint64_t in_s = lp % sp;
    uint64_t g_stripe = l_stripe * (uint64_t)sh->num_shards + (uint64_t)sh->shard_id;
    return g_stripe * sp + in_s;
}

static inline int global_to_local(const tier_shard_t *sh, uint64_t g_pg, uint64_t *out_lp) {
    if (g_pg >= sh->global_num_pages) return 0;
    if (sh->num_shards <= 1u) { *out_lp = g_pg; return 1; }
    uint64_t sp = sh->stripe_pages;
    uint64_t g_stripe = g_pg / sp;
    if ((uint32_t)(g_stripe % (uint64_t)sh->num_shards) != sh->shard_id) return 0;
    uint64_t lp = (g_stripe / (uint64_t)sh->num_shards) * sp + (g_pg % sp);
    if (lp >= sh->num_pages) return 0;
    *out_lp = lp;
    return 1;
}

static inline void *page_addr_g(const tier_shard_t *sh, uint64_t g_pg) {
    return (uint8_t *)sh->arena_base + g_pg * sh->page_size;
}
static inline void *page_addr_l(const tier_shard_t *sh, uint64_t lp) {
    return page_addr_g(sh, local_to_global(sh, lp));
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
static inline void wp_probe_update(tier_shard_t *sh, uint32_t tid, int was_dirty) {
    uint32_t idx = (tid * 2654435761u) >> 26;
    sh->tid_probe_ewma[idx] = (uint16_t)((sh->tid_probe_ewma[idx] * 3u + (was_dirty ? 1024u : 0u)) >> 2);
}
static inline uint16_t wp_probe_score(const tier_shard_t *sh, uint32_t tid) {
    return sh->tid_probe_ewma[(tid * 2654435761u) >> 26];
}

static inline void bm_set(slot_bm_t *bm, uint32_t s) {
    uint64_t bit = 1ULL << (s & 63u);
    if (!(bm->words[s >> 6] & bit)) {
        bm->words[s >> 6] |= bit;
        bm->count++;
    }
}

static inline void bm_clear(slot_bm_t *bm, uint32_t s) {
    uint64_t bit = 1ULL << (s & 63u);
    if (bm->words[s >> 6] & bit) {
        bm->words[s >> 6] &= ~bit;
        bm->count--;
    }
}

static inline int32_t bm_pop_one(slot_bm_t *bm, uint32_t pool_size) {
    if (bm->count == 0) return -1;
    uint32_t nw = (pool_size + 63u) >> 6;
    for (uint32_t w = 0; w < nw; w++) {
        if (bm->words[w]) {
            uint32_t b = (uint32_t)__builtin_ctzll(bm->words[w]);
            uint32_t s = (w << 6) + b;
            if (s < pool_size) {
                bm->words[w] &= ~(1ULL << b);
                bm->count--;
                return (int32_t)s;
            }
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
        /* Intra-word scan */
        for (uint32_t b = 0; b + want <= 64u; b++) {
            uint32_t s = (w << 6) + b;
            if (s + want > pool_size) return -1;
            if (((cur >> b) & mask) == mask) {
                bm->words[w] &= ~(mask << b);
                bm->count -= want;
                return (int32_t)s;
            }
        }
        /* Cross-word boundary scan between word w and word w+1 */
        if (w + 1u < nw && bm->words[w + 1u]) {
            uint64_t nxt = bm->words[w + 1u];
            for (uint32_t b = 64u - want + 1u; b < 64u; b++) {
                uint32_t s = (w << 6) + b;
                if (s + want > pool_size) return -1;
                uint32_t lo_bits = 64u - b;
                uint32_t hi_bits = want - lo_bits;
                uint64_t lo_mask = (1ULL << lo_bits) - 1ULL;
                uint64_t hi_mask = (1ULL << hi_bits) - 1ULL;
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

static inline int hint_push(spsc_hint_ring_t *r, const shard_hint_t *h) {
    uint32_t t = atomic_load_explicit(&r->tail, memory_order_relaxed);
    uint32_t hd = atomic_load_explicit(&r->head, memory_order_acquire);
    if ((uint32_t)(t - hd) >= SHARD_HINT_CAP) return 0;
    r->slots[t & SHARD_HINT_MASK] = *h;
    atomic_store_explicit(&r->tail, t + 1u, memory_order_seq_cst);
    return 1;
}

static inline int hint_pop(spsc_hint_ring_t *r, shard_hint_t *out) {
    uint32_t hd = atomic_load_explicit(&r->head, memory_order_relaxed);
    uint32_t t = atomic_load_explicit(&r->tail, memory_order_acquire);
    if (hd == t) return 0;
    *out = r->slots[hd & SHARD_HINT_MASK];
    atomic_store_explicit(&r->head, hd + 1u, memory_order_release);
    return 1;
}

static inline int shard_has_hints(const tier_shard_t *sh) {
    if (sh->num_shards <= 1u) return 0;
    for (uint32_t s = 0; s < sh->num_shards; s++) {
        if (s == sh->shard_id) continue;
        uint32_t hd = atomic_load_explicit(&sh->in_hints[s].head, memory_order_relaxed);
        uint32_t t = atomic_load_explicit(&sh->in_hints[s].tail, memory_order_seq_cst);
        if (hd != t) return 1;
    }
    return 0;
}

static inline void shard_nudge_hint(tier_shard_t *dst) {
    if (atomic_load_explicit(&dst->sleeping, memory_order_seq_cst) && dst->hint_efd >= 0) {
        uint64_t one = 1;
        ssize_t ig = write(dst->hint_efd, &one, sizeof(one));
        (void)ig;
    }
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
    sigdelset(&ss, SIGSEGV);
    sigdelset(&ss, SIGBUS);
    sigdelset(&ss, SIGFPE);
    sigdelset(&ss, SIGILL);
    sigdelset(&ss, SIGABRT);
    sigdelset(&ss, SIGTRAP);
    sigdelset(&ss, SIGSYS);
    (void)pthread_sigmask(SIG_BLOCK, &ss, NULL);
}

/* Fable M-1: Read raw /proc/self/pagemap entries for [addr, addr+len) (4 KiB-aligned).
 * Distinguishes present (bit 63), swapped-out (bit 62), and uffd-wp (bit 57) PTEs from
 * genuine pte_none holes (0). Fails closed (-EIO) on invalid fd, alignment/overflow,
 * short EOF, or syscall error. Kept as raw pread() for bit-57 verification and fallback. */
static int pagemap_read_range(int pm_fd, const void *addr, size_t len,
                              uint64_t *entries, size_t n4k) {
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
        if (r > 0) {
            done += (size_t)r;
            eagain_tries = 0;
            continue;
        }
        if (r == 0) return -EIO;
        int e = errno;
        if (e == EINTR) continue;
        if (e == EAGAIN && ++eagain_tries < 8) { sched_yield(); continue; }
        return -EIO;
    }
    return 0;
}

/* Probe once per shard whether Linux 6.7+ PAGEMAP_SCAN ioctl is supported on pm_fd. */
static int probe_pagemap_scan_support(int pm_fd, const void *probe_addr) {
#ifdef PAGEMAP_SCAN
    if (pm_fd < 0 || !probe_addr || (((uintptr_t)probe_addr) & 4095u) != 0) return 0;
    struct page_region reg;
    for (int tries = 0; tries < 4; tries++) {
        struct pm_scan_arg sa;
        memset(&sa, 0, sizeof(sa));
        sa.size = sizeof(sa);
        sa.start = (uint64_t)(uintptr_t)probe_addr;
        sa.end = sa.start + 4096u;
        sa.vec = (uint64_t)(uintptr_t)&reg;
        sa.vec_len = 1u;
        sa.max_pages = 1u;
        sa.category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
        sa.return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
        int rc = ioctl(pm_fd, PAGEMAP_SCAN, &sa);
        if (rc >= 0) return 1;
        if (errno == EINTR) continue;
        return 0;
    }
    return 0;
#else
    (void)pm_fd; (void)probe_addr;
    return 0;
#endif
}

/* Populate entries[0..len/4096-1] with PM_ENTRY_PRESENT | PM_ENTRY_SWAPPED bits using
 * Linux 6.7+ PAGEMAP_SCAN ioctl when available (auto-fallback to pread on ENOTTY/EINVAL/EOPNOTSUPP).
 * Fails closed (-EIO) on any I/O error without silently bypassing to pread. */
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
        uint64_t base = (uint64_t)va;
        uint64_t cur = base;
        uint64_t end = base + (uint64_t)len;
        struct page_region regs[64];
        int eagain_tries = 0;
        while (cur < end) {
            struct pm_scan_arg sa;
            memset(&sa, 0, sizeof(sa));
            sa.size = sizeof(sa);
            sa.start = cur;
            sa.end = end;
            sa.vec = (uint64_t)(uintptr_t)regs;
            sa.vec_len = 64u;
            sa.category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
            sa.return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
            int rc = ioctl(sh->pagemap_fd, PAGEMAP_SCAN, &sa);
            if (rc < 0) {
                int e = errno;
                if (e == EINTR) continue;
                if (e == EAGAIN && ++eagain_tries < 8) { sched_yield(); continue; }
                if (e == ENOTTY || e == EINVAL || e == EOPNOTSUPP) {
                    sh->pagemap_scan_ok = 0;
                    return pagemap_read_range(sh->pagemap_fd, addr, len, entries, n4k);
                }
                return -EIO;
            }
            eagain_tries = 0;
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

/* Returns 1 if EVERY 4 KiB page in [addr, addr+len) is mapped (present OR swapped),
 * 0 if any is pte_none or unmapped VMA gap, -1 on pagemap error. */
static int range_all_mapped(tier_shard_t *sh, const void *addr, size_t len) {
    if (!sh || sh->pagemap_fd < 0 || !addr || len == 0 || (len % 4096u) != 0) return -1;
    uintptr_t va = (uintptr_t)addr;
    if ((va & 4095u) != 0 || len > UINTPTR_MAX - va) return -1;
#ifdef PAGEMAP_SCAN
    if (sh->pagemap_scan_ok) {
        uint64_t cur = (uint64_t)va;
        uint64_t end = cur + (uint64_t)len;
        struct page_region regs[16];
        int eagain_tries = 0;
        while (cur < end) {
            struct pm_scan_arg sa;
            memset(&sa, 0, sizeof(sa));
            sa.size = sizeof(sa);
            sa.start = cur;
            sa.end = end;
            sa.vec = (uint64_t)(uintptr_t)regs;
            sa.vec_len = 16u;
            sa.category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
            /* return_mask=0 coalesces contiguous PRESENT+SWAPPED into one region while
             * breaking on any pte_none hole or unmapped VMA gap. */
            sa.return_mask = 0u;
            int rc = ioctl(sh->pagemap_fd, PAGEMAP_SCAN, &sa);
            if (rc < 0) {
                int e = errno;
                if (e == EINTR) continue;
                if (e == EAGAIN && ++eagain_tries < 8) { sched_yield(); continue; }
                if (e == ENOTTY || e == EINVAL || e == EOPNOTSUPP) {
                    sh->pagemap_scan_ok = 0;
                    goto fallback_pread;
                }
                return -1;
            }
            eagain_tries = 0;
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
fallback_pread:
#endif
    {
        uint64_t pm[256];
        const uint8_t *p = (const uint8_t *)addr;
        size_t off = 0;
        while (off < len) {
            size_t chunk = len - off;
            if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
            size_t n4k = chunk / 4096u;
            if (pagemap_read_range(sh->pagemap_fd, p + off, chunk, pm, n4k) != 0) return -1;
            for (size_t i = 0; i < n4k; i++) {
                if ((pm[i] & PM_ENTRY_MAPPED) == 0) return 0;
            }
            off += chunk;
        }
        return 1;
    }
}

/* Returns 1 if ANY 4 KiB page in [addr, addr+len) is mapped (present OR swapped),
 * 0 if ALL are pte_none, -1 on pagemap error. */
static int range_any_mapped(tier_shard_t *sh, const void *addr, size_t len) {
    if (!sh || sh->pagemap_fd < 0 || !addr || len == 0 || (len % 4096u) != 0) return -1;
    uintptr_t va = (uintptr_t)addr;
    if ((va & 4095u) != 0 || len > UINTPTR_MAX - va) return -1;
#ifdef PAGEMAP_SCAN
    if (sh->pagemap_scan_ok) {
        uint64_t cur = (uint64_t)va;
        uint64_t end = cur + (uint64_t)len;
        struct page_region reg;
        int eagain_tries = 0;
        while (cur < end) {
            struct pm_scan_arg sa;
            memset(&sa, 0, sizeof(sa));
            sa.size = sizeof(sa);
            sa.start = cur;
            sa.end = end;
            sa.vec = (uint64_t)(uintptr_t)&reg;
            sa.vec_len = 1u;
            sa.max_pages = 1u;
            sa.category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
            sa.return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED;
            int rc = ioctl(sh->pagemap_fd, PAGEMAP_SCAN, &sa);
            if (rc > 0) return 1;
            if (rc == 0) {
                if (sa.walk_end >= end) return 0;
                if (sa.walk_end <= cur) return -1;
                cur = sa.walk_end;
                eagain_tries = 0;
                continue;
            }
            int e = errno;
            if (e == EINTR) continue;
            if (e == EAGAIN && ++eagain_tries < 8) { sched_yield(); continue; }
            if (e == ENOTTY || e == EINVAL || e == EOPNOTSUPP) {
                sh->pagemap_scan_ok = 0;
                goto fallback_pread;
            }
            return -1;
        }
        return 0;
    }
fallback_pread:
#endif
    {
        uint64_t pm[256];
        const uint8_t *p = (const uint8_t *)addr;
        size_t off = 0;
        while (off < len) {
            size_t chunk = len - off;
            if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
            size_t n4k = chunk / 4096u;
            if (pagemap_read_range(sh->pagemap_fd, p + off, chunk, pm, n4k) != 0) return -1;
            for (size_t i = 0; i < n4k; i++) {
                if ((pm[i] & PM_ENTRY_MAPPED) != 0) return 1;
            }
            off += chunk;
        }
        return 0;
    }
}

/* M3 / M8 / M-1: Retry MADV_DONTNEED (whole-range then per-4K) and verify via /proc/self/pagemap
 * that zero pages remain mapped (neither present nor swapped). Records io_errors on failure. */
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
        if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
        size_t n4k = chunk / 4096u;
        int pm_ok = (sh && sh->pagemap_fd >= 0 &&
                     pagemap_read_mapped_range(sh, p + off, chunk, pm, n4k) == 0);
        for (size_t i = 0; i < n4k; i++) {
            if (pm_ok && (pm[i] & PM_ENTRY_MAPPED) == 0) continue;
            size_t sub_off = off + i * 4096u;
            for (int t = 0; t < 4; t++) {
                if (madvise(p + sub_off, 4096u, MADV_DONTNEED) == 0) break;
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

/* F2 / M-1: Copy a page_size folio from a uffd-registered VMA using /proc/self/pagemap
 * classification so present AND swapped-out subpages are copied (swapping in transparently
 * without triggering uffd MISSING faults) while genuine quiescent pte_none holes are zeroed.
 * Note: eliminates deterministic self-faults on quiescent pre-existing holes; concurrent
 * unquiesced app MADV_DONTNEED racing with eviction is outside the cooperating contract.
 * Returns 0 on success, -EIO without modifying dst if pagemap fails. */
static int snapshot_arena_folio_safe(tier_shard_t *sh, uint8_t *dst, const uint8_t *src, size_t page_size) {
    if (!sh || sh->pagemap_fd < 0 || !dst || !src || page_size == 0 || (page_size % 4096u) != 0)
        return -EIO;
    size_t n4k = page_size / 4096u;
    uint64_t stack_pm[512];
    uint64_t *pm = stack_pm;
    if (n4k > 512u) {
        pm = malloc(n4k * sizeof(uint64_t));
        if (!pm) return -EIO;
    }
    int rc = pagemap_read_mapped_range(sh, src, page_size, pm, n4k);
    if (rc != 0) {
        if (pm != stack_pm) free(pm);
        return -EIO;
    }
    for (size_t i = 0; i < n4k; ) {
        int mapped = (pm[i] & PM_ENTRY_MAPPED) != 0;
        size_t j = i + 1u;
        while (j < n4k && (((pm[j] & PM_ENTRY_MAPPED) != 0) == mapped)) j++;
        size_t off = i * 4096u;
        size_t run_bytes = (j - i) * 4096u;
        if (mapped) {
            snapshot_detached_page(dst + off, src + off, run_bytes);
        } else {
            memset(dst + off, 0, run_bytes);
        }
        i = j;
    }
    if (pm != stack_pm) free(pm);
    return 0;
}

/* B2 / B3 / F7 / M-1: Stitch a split folio whose 4 KiB subpages in [rb_local, fwd_local) live in
 * dst_folio and whose complement lives in src_folio. Classifies every 4 KiB subpage via
 * /proc/self/pagemap (present OR swapped) before reading, avoiding deterministic manager
 * self-faults on quiescent pre-existing holes while preserving swapped-out subpages (concurrent
 * unquiesced app MADV_DONTNEED during recovery is outside the cooperating contract).
 * Returns 0 if all subpages found mapped, 1 if genuine pte_none hole(s) zero-filled,
 * or -EFAULT without modifying out_buf if any pagemap read failed. */
static int stitch_split_folio(tier_shard_t *sh,
                              uint8_t *out_buf,
                              const uint8_t *src_folio,
                              const uint8_t *dst_folio,
                              size_t page_size,
                              size_t rb_local,
                              size_t fwd_local) {
    if (!sh || sh->pagemap_fd < 0 || !out_buf || !src_folio || !dst_folio ||
        page_size == 0 || (page_size % 4096u) != 0)
        return -EFAULT;
    size_t n4k = page_size / 4096u;
    uint64_t stack_src[256], stack_dst[256];
    uint64_t *pm_src = stack_src, *pm_dst = stack_dst;
    if (n4k > 256u) {
        pm_src = malloc(n4k * sizeof(uint64_t));
        pm_dst = malloc(n4k * sizeof(uint64_t));
        if (!pm_src || !pm_dst) {
            free(pm_src);
            free(pm_dst);
            return -EFAULT;
        }
    }
    int r_src = pagemap_read_mapped_range(sh, src_folio, page_size, pm_src, n4k);
    int r_dst = (r_src == 0) ? pagemap_read_mapped_range(sh, dst_folio, page_size, pm_dst, n4k) : -EIO;
    if (r_src != 0 || r_dst != 0) {
        if (pm_src != stack_src) free(pm_src);
        if (pm_dst != stack_dst) free(pm_dst);
        return -EFAULT;
    }
    int saw_hole = 0;
    for (size_t i = 0; i < n4k; i++) {
        size_t off = i * 4096u;
        int expect_dst = (off >= rb_local && off < fwd_local);
        uint64_t e1 = expect_dst ? pm_dst[i] : pm_src[i];
        const uint8_t *primary = expect_dst ? (dst_folio + off) : (src_folio + off);
        uint64_t e2 = expect_dst ? pm_src[i] : pm_dst[i];
        const uint8_t *alt = expect_dst ? (src_folio + off) : (dst_folio + off);
        if (e1 & PM_ENTRY_MAPPED) {
            snapshot_detached_page(out_buf + off, primary, 4096u);
        } else if (e2 & PM_ENTRY_MAPPED) {
            snapshot_detached_page(out_buf + off, alt, 4096u);
        } else {
            memset(out_buf + off, 0, 4096u);
            saw_hole = 1;
        }
    }
    if (pm_src != stack_src) free(pm_src);
    if (pm_dst != stack_dst) free(pm_dst);
    return saw_hole ? 1 : 0;
}

static int uffd_wp_page(tier_shard_t *sh, uint64_t lp, int enable_wp);

/* F5 / DS-Arena Minor 1: Budget-tracked ghost helpers for non-resident states (Q_RESCUE). */
static inline void ghost_mark_nonres(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (!(m->flags & FL_GHOST_MAPPED)) {
        m->flags |= FL_GHOST_MAPPED;
        sh->ghost_nonres_pages++;
    }
}

static inline void ghost_clear_nonres(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (m->flags & FL_GHOST_MAPPED) {
        m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        if (sh->ghost_nonres_pages > 0) sh->ghost_nonres_pages--;
    }
}

/* C1: Single gateway for EVERY FL_GHOST_MAPPED transition (eviction AND all 6 install paths).
 * Requires UFFDIO_WRITEPROTECT(mode=WP) == 0 BEFORE marking FL_GHOST_MAPPED so no woken
 * writer can ever mutate a ghost subpage without trapping on WP.
 * Returns: 0 if folio is actually fully unmapped (pte_none), 1 if WP-verified FL_GHOST_MAPPED
 * was armed, or -EIO (sticky_data_loss=1, FL_GHOST_MAPPED NOT set) if both unmap & WP failed. */
static int enter_ghost_wp_verified(tier_shard_t *sh, uint64_t lp, int as_nonres) {
    page_meta_t *m = &sh->meta[lp];
    if (uffd_wp_page(sh, lp, 1) == 0) {
        if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
            if (as_nonres) ghost_clear_nonres(sh, lp);
            else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
            return 0;
        }
        if (as_nonres) ghost_mark_nonres(sh, lp);
        else m->flags |= FL_GHOST_MAPPED;
        return 1;
    }
    if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
        if (as_nonres) ghost_clear_nonres(sh, lp);
        else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        return 0;
    }
    sh->stats.io_errors++;
    sh->sticky_data_loss = 1;
    if (as_nonres) ghost_clear_nonres(sh, lp);
    else m->flags &= (uint16_t)~FL_GHOST_MAPPED;
    return -EIO;
}

static void ghost_transition_nonres_to_res_or_clear(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    if (!(m->flags & FL_GHOST_MAPPED)) {
        m->state = PG_ON_SSD;
        return;
    }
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
    if (++sh->resident_pages > sh->stats.peak_resident_pages)
        sh->stats.peak_resident_pages = sh->resident_pages;
}

/* Complete MOVE install-failure teardown: preserves resident tracking even when both unmap
 * and UFFDIO_WRITEPROTECT failed (grc < 0) so mapped writable subpages are never orphaned. */
static void ghost_finish_move_install_fail(tier_shard_t *sh, uint64_t lp, int mapped_unprotected) {
    page_meta_t *m = &sh->meta[lp];
    if (m->flags & FL_GHOST_MAPPED) {
        ghost_transition_nonres_to_res_or_clear(sh, lp);
        return;
    }
    if (mapped_unprotected) {
        sh->sticky_data_loss = 1;
        m->flags |= FL_KNOWN_DIRTY;
        m->state = PG_RESIDENT_CLEAN;
        q_push(sh, Q_CLEAN_OLD, lp);
        if (++sh->resident_pages > sh->stats.peak_resident_pages)
            sh->stats.peak_resident_pages = sh->resident_pages;
        return;
    }
    m->state = PG_ON_SSD;
}

/* DS-Arena Major 1: Out-of-band aligned heap rescue list for slot-exhaustion dirty retention. */
static rescue_heap_node_t *rescue_heap_find(tier_shard_t *sh, uint64_t lp) {
    for (rescue_heap_node_t *cur = sh->rescue_heap_head; cur; cur = cur->next) {
        if (cur->lp == lp) return cur;
    }
    return NULL;
}

static int rescue_heap_put(tier_shard_t *sh, uint64_t lp, const uint8_t *buf) {
    rescue_heap_node_t *ex = rescue_heap_find(sh, lp);
    if (ex) {
        memcpy(ex->buf, buf, sh->page_size);
        return 0;
    }
    rescue_heap_node_t *nd = malloc(sizeof(*nd));
    if (!nd) return -ENOMEM;
    uint8_t *hbuf = NULL;
    if (posix_memalign((void **)&hbuf, 4096, sh->page_size) != 0 || !hbuf) {
        free(nd);
        return -ENOMEM;
    }
    memcpy(hbuf, buf, sh->page_size);
    nd->lp = lp;
    nd->buf = hbuf;
    nd->next = sh->rescue_heap_head;
    sh->rescue_heap_head = nd;
    sh->rescue_heap_count++;
    return 0;
}

static void rescue_heap_remove(tier_shard_t *sh, uint64_t lp) {
    rescue_heap_node_t **pp = &sh->rescue_heap_head;
    while (*pp) {
        if ((*pp)->lp == lp) {
            rescue_heap_node_t *del = *pp;
            *pp = del->next;
            free(del->buf);
            free(del);
            if (sh->rescue_heap_count > 0) sh->rescue_heap_count--;
            return;
        }
        pp = &(*pp)->next;
    }
}

static void rescue_heap_destroy_all(tier_shard_t *sh) {
    rescue_heap_node_t *cur = sh->rescue_heap_head;
    while (cur) {
        rescue_heap_node_t *nxt = cur->next;
        free(cur->buf);
        free(cur);
        cur = nxt;
    }
    sh->rescue_heap_head = NULL;
    sh->rescue_heap_count = 0;
}

static int uffd_ioctl_retry(int uffd, unsigned long req, void *arg) {
    for (int tries = 0; tries < UFFD_MAX_RETRIES; tries++) {
        if (ioctl(uffd, req, arg) == 0) return 0;
        int err = errno;
        if (err == EINTR || err == EAGAIN) {
            if (tries >= 8) sched_yield();
            continue;
        }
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
            if (cp.copy > 0 && (size_t)cp.copy <= len - done) done += (size_t)cp.copy;
            else done = len;
            tries = 0;
            continue;
        }
        int err = errno;
        if (cp.copy > 0 && (size_t)cp.copy <= len - done) {
            done += (size_t)cp.copy;
            tries = 0;
        }
        if ((err == EAGAIN || err == EINTR) && ++tries < UFFD_MAX_RETRIES) {
            if (tries >= 8) sched_yield();
            continue;
        }
        if (err == EEXIST && done == 0) return 1;
        if (done > 0) {
            if (unmap_range_verified((void *)(uintptr_t)dst_b, len, err_sh) != 0 && out_unmap_failed)
                *out_unmap_failed = 1;
        }
        return -err;
    }
    return 0;
}

static int uffd_move_range(int uffd_dst, int uffd_src, uint64_t dst_b, uint64_t src_b,
                           size_t len, int wake_src_on_rb, uint64_t extra_mode,
                           int *out_rb_failed, size_t *out_fwd_bytes, size_t *out_rb_bytes) {
    if (out_rb_failed) *out_rb_failed = 0;
    if (out_fwd_bytes) *out_fwd_bytes = 0;
    if (out_rb_bytes) *out_rb_bytes = 0;
    size_t done = 0;
    int tries = 0;
    while (done < len) {
        struct uffdio_move mv = {
            .dst = dst_b + done, .src = src_b + done, .len = len - done,
            .mode = UFFDIO_MOVE_MODE_DONTWAKE | extra_mode,
        };
        if (ioctl(uffd_dst, UFFDIO_MOVE, &mv) == 0) {
            if (mv.move > 0 && (size_t)mv.move <= len - done) done += (size_t)mv.move;
            else done = len;
            tries = 0;
            continue;
        }
        int err = errno;
        if (mv.move > 0 && (size_t)mv.move <= len - done) {
            done += (size_t)mv.move;
            tries = 0;
        }
        if ((err == EAGAIN || err == EINTR) && ++tries < UFFD_MAX_RETRIES) {
            if (tries >= 8) sched_yield();
            continue;
        }
        if (err == EEXIST && done == 0) return 1;

        if (out_fwd_bytes) *out_fwd_bytes = done;
        /* Partial UFFDIO_MOVE failure: atomically move [0, done) back from dst_b to src_b! */
        if (done > 0) {
            size_t rb_done = 0;
            int rb_retries = 0;
            int rb_ok = 1;
            while (rb_done < done) {
                struct uffdio_move rb = {
                    .dst = src_b + rb_done, .src = dst_b + rb_done, .len = done - rb_done,
                    .mode = UFFDIO_MOVE_MODE_DONTWAKE | extra_mode,
                };
                if (ioctl(uffd_src, UFFDIO_MOVE, &rb) == 0) {
                    if (rb.move > 0 && (size_t)rb.move <= done - rb_done) rb_done += (size_t)rb.move;
                    else rb_done = done;
                    rb_retries = 0;
                    continue;
                }
                int rerr = errno;
                if (rb.move > 0 && (size_t)rb.move <= done - rb_done) {
                    rb_done += (size_t)rb.move;
                    rb_retries = 0;
                }
                if ((rerr == EAGAIN || rerr == EINTR) && ++rb_retries < UFFD_MAX_RETRIES) {
                    if (rb_retries >= 8) sched_yield();
                    continue;
                }
                rb_ok = 0;
                break;
            }
            if (out_rb_bytes) *out_rb_bytes = rb_done;
            /* Reverse-move rollback restored arena PTEs; wake any thread that faulted during unmap! */
            if (wake_src_on_rb && rb_done > 0) {
                struct uffdio_range wr = {.start = src_b, .len = rb_done};
                (void)uffd_ioctl_retry(uffd_src, UFFDIO_WAKE, &wr);
            }
            if ((!rb_ok || rb_done < done) && out_rb_failed) *out_rb_failed = 1;
        }
        return -err;
    }
    if (out_fwd_bytes) *out_fwd_bytes = len;
    return 0;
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
    uint64_t c_resc_heap = 0, c_ghost_nonres = 0, q_exp[Q_NUM] = {0};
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
        int is_res = (sh->engine == TIER_ENGINE_COPY)
                         ? (m->state >= PG_RESIDENT_CLEAN)
                         : (m->state == PG_RESIDENT_CLEAN || m->state == PG_RESIDENT_DIRTY);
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
                    if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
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
    INV_CHECK(sh->l1_budget_pages * sh->page_size + sh->l15_dram_bytes <=
              sh->shard_budget_pages * sh->page_size, "L1+L1.5 budget cap");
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
 * Shared I/O Flush & Victim Selection
 * ============================================================================ */

static void drain_cqes_copy(tier_shard_t *sh);
static void drain_cqes_move(tier_shard_t *sh);
static void process_ready_installs_copy(tier_shard_t *sh);
static void process_ready_installs_move(tier_shard_t *sh);

static int flush_io_shard(tier_shard_t *sh) {
    for (int t = 0; t < 8; t++) {
        int rc = io_engine_flush(sh->io);
        if (rc == 0) return 0;
        if (rc == -EAGAIN || rc == -EBUSY) {
            if (sh->engine == TIER_ENGINE_COPY) drain_cqes_copy(sh);
            else drain_cqes_move(sh);
            continue;
        }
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

/* Event-driven backoff for transient fault/capacity stalls: wakes immediately (~0.5 us)
 * on any incoming CQE, control command, cross-shard hint, or peer fault instead of
 * stalling blindly in usleep(). */
static void shard_backoff_wait_us(tier_shard_t *sh, uint32_t timeout_us) {
    if (!sh || timeout_us == 0u) return;
    if (sh->engine == TIER_ENGINE_MOVE && sh->uffd_poll_armed && sh->cmd_poll_armed &&
        (sh->hint_efd < 0 || sh->hint_poll_armed)) {
        int rc = io_engine_wait_cqes_timeout(sh->io, 1u, timeout_us);
        if (rc >= 0 || rc == -ETIME || rc == -EINTR) return;
    }
    struct pollfd pfds[4];
    nfds_t nf = 0;
    int io_fd = io_engine_fd(sh->io);
    if (io_fd >= 0) pfds[nf++] = (struct pollfd){.fd = io_fd, .events = POLLIN};
    if (sh->cmd_efd >= 0) pfds[nf++] = (struct pollfd){.fd = sh->cmd_efd, .events = POLLIN};
    if (sh->uffd_a >= 0) pfds[nf++] = (struct pollfd){.fd = sh->uffd_a, .events = POLLIN};
    if (sh->hint_efd >= 0) pfds[nf++] = (struct pollfd){.fd = sh->hint_efd, .events = POLLIN};
    if (nf == 0) { sched_yield(); return; }
    int ms = (int)((timeout_us + 999u) / 1000u);
    if (ms < 1) ms = 1;
    int prc = poll(pfds, nf, ms);
    if (prc < 0 && errno != EINTR) sched_yield();
}

static int wait_and_drain_io(tier_shard_t *sh, int wait_ms) {
    int rc = flush_io_shard(sh);
    if (sh->engine == TIER_ENGINE_COPY) {
        drain_cqes_copy(sh);
        if (wait_ms > 0) {
            struct pollfd pfd = {.fd = io_engine_fd(sh->io), .events = POLLIN};
            while (poll(&pfd, 1, wait_ms) < 0 && errno == EINTR) {}
            drain_cqes_copy(sh);
        }
    } else {
        drain_cqes_move(sh);
        if (wait_ms > 0 && (sh->fetching_count > 0 || sh->wb_in_flight_count > 0)) {
            int wrc = io_engine_wait_cqes_timeout(sh->io, 1u, (uint32_t)wait_ms * 1000u);
            (void)wrc;
            drain_cqes_move(sh);
        }
    }
    return rc;
}

static int64_t pick_victim(const tier_shard_t *sh, queue_id_t qid, uint64_t prot, int skip_wb) {
    int32_t cur = sh->queues[qid].head;
    int64_t best = -1;
    int32_t best_p = INT32_MIN;
    for (int k = 0; cur >= 0 && k < 4; ) {
        uint64_t lp = (uint64_t)cur;
        cur = sh->meta[lp].q_next;
        const page_meta_t *m = &sh->meta[lp];
        if (lp == prot || (skip_wb && (m->flags & FL_WB_IN_FLIGHT))) continue;
        int32_t pr = predictor_evict_priority(sh->pred, local_to_global(sh, lp));
        if (best < 0 || pr > best_p) { best_p = pr; best = (int64_t)lp; }
        k++;
    }
    return best;
}

/* ============================================================================
 * WAVE 2A/2B/2D ENGINE: Bidirectional UFFDIO_MOVE Frame Recycling + VAES + L1.5
 * ============================================================================ */

/* Refill up to MOVE_BATCH_MAX contiguous empty slots in ONE UFFDIO_COPY (cold warm-up only). */
static uint32_t move_refill_full_batch(tier_shard_t *sh) {
    if (sh->empty_bm.count == 0) return 0;
    uint32_t want = sh->empty_bm.count > MOVE_BATCH_MAX ? MOVE_BATCH_MAX : sh->empty_bm.count;
    int32_t s0 = -1;
    while (want >= 1u) {
        s0 = bm_pop_run(&sh->empty_bm, sh->pool_size, want);
        if (s0 >= 0) break;
        want = (want > 2u) ? (want / 2u) : (want - 1u);
    }
    if (s0 < 0) return 0;
    int unmap_failed = 0;
    int rc = uffd_copy_range(sh->uffd_e, (uint64_t)(uintptr_t)iobuf_ptr(sh, s0),
                             (uint64_t)(uintptr_t)sh->parent->zero_buf,
                             (size_t)want * sh->page_size, 0, sh, &unmap_failed);
    if (rc != 0) {
        for (uint32_t i = 0; i < want; i++) {
            int sl = s0 + (int)i;
            void *ptr = iobuf_ptr(sh, sl);
            if ((rc != 1 && !unmap_failed && range_any_mapped(sh, ptr, sh->page_size) == 0) ||
                unmap_range_verified(ptr, sh->page_size, sh) == 0) {
                sh->slot_has_frame[sl] = 0;
                bm_set(&sh->empty_bm, (uint32_t)sl);
            } else {
                sh->slot_has_frame[sl] = 0;
                sh->slot_poisoned[sl] = 1;
                sh->poisoned_slots_count++;
            }
        }
        sh->stats.io_errors++;
        return 0;
    }
    for (uint32_t i = 0; i < want; i++) {
        sh->slot_has_frame[s0 + (int32_t)i] = 1;
        bm_set(&sh->full_bm, (uint32_t)s0 + i);
    }
    return want;
}

static int move_alloc_full_slot(tier_shard_t *sh) {
    if (sh->read_slots_used >= sh->read_slot_cap) return -1;
    if (sh->full_bm.count == 0) (void)move_refill_full_batch(sh);
    int32_t s = bm_pop_one(&sh->full_bm, sh->pool_size);
    if (s < 0) return -1;
    sh->slot_in_use[s] = 1;
    sh->read_slots_used++;
    return s;
}

static int32_t move_alloc_full_run(tier_shard_t *sh, uint32_t want) {
    if (want == 0 || want > MOVE_BATCH_MAX) return -1;
    if (sh->read_slots_used + want > sh->read_slot_cap) return -1;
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
        s0 = bm_pop_run(&sh->full_bm, sh->pool_size, want);
        if (s0 >= 0) {
            if (madvise(iobuf_ptr(sh, s0), (size_t)want * sh->page_size, MADV_DONTNEED) != 0) {
                /* DS1 A1: Verify per-slot residency so unmapped/partial slots never enter full_bm! */
                for (uint32_t i = 0; i < want; i++) {
                    int sl = s0 + (int)i;
                    void *ptr = iobuf_ptr(sh, sl);
                    if (range_all_mapped(sh, ptr, sh->page_size) == 1) {
                        sh->slot_has_frame[sl] = 1;
                        bm_set(&sh->full_bm, (uint32_t)sl);
                    } else if (range_any_mapped(sh, ptr, sh->page_size) == 0 ||
                               unmap_range_verified(ptr, sh->page_size, sh) == 0) {
                        sh->slot_has_frame[sl] = 0;
                        bm_set(&sh->empty_bm, (uint32_t)sl);
                    } else {
                        sh->slot_has_frame[sl] = 0;
                        sh->slot_poisoned[sl] = 1;
                        sh->poisoned_slots_count++;
                    }
                }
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

static int move_alloc_empty_slot(tier_shard_t *sh) {
    return move_alloc_empty_run(sh, 1u, 1);
}

static void move_release_slot(tier_shard_t *sh, int slot, int has_frame, int was_read_slot, int was_rescue) {
    if (slot < 0 || (uint32_t)slot >= sh->pool_size) return;
    if (!sh->slot_in_use[slot]) {
#ifdef MEMTIER_DEBUG_INVARIANTS
        fprintf(stderr, "INVARIANT FAIL: double-free move slot %d\n", slot);
        abort();
#endif
        return;
    }
    sh->slot_in_use[slot] = 0;
    sh->slot_has_frame[slot] = has_frame ? 1u : 0u;
    if (has_frame) bm_set(&sh->full_bm, (uint32_t)slot);
    else bm_set(&sh->empty_bm, (uint32_t)slot);
    if (was_rescue) { if (sh->rescue_slots_used > 0) sh->rescue_slots_used--; }
    else if (was_read_slot) { if (sh->read_slots_used > 0) sh->read_slots_used--; }
}

/* M8: Quarantine a slot whose iobuf unmap failed so it never poisons empty_bm. */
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
    if (unmap_range_verified(iobuf_ptr(sh, slot), sh->page_size, sh) == 0) {
        move_release_slot(sh, slot, 0, was_read_slot, was_rescue);
    } else {
        move_quarantine_slot(sh, slot, was_read_slot, was_rescue);
    }
}

static void move_drop_oldest_staged(tier_shard_t *sh) {
    if (sh->queues[Q_STAGED].head < 0) return;
    uint64_t lp = (uint64_t)sh->queues[Q_STAGED].head;
    page_meta_t *m = &sh->meta[lp];
    q_remove(sh, lp);
    if (m->state == PG_STAGED_READY) {
        int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
        move_release_slot(sh, m->rd_slot, 1, !was_resc, was_resc);
        m->rd_slot = -1;
        m->state = PG_ON_SSD;
        /* Preserve FL_KNOWN_DIRTY: authoritative dirty copy stays in L1.5 (remove_on_hit=0)! */
        m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_DEMAND_WAITER | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        sh->stats.prefetches_dropped++;
        predictor_feedback_tid(sh->pred, m->last_tid, 0);
    }
}

static int move_alloc_full_guaranteed(tier_shard_t *sh) {
    int errs = 0;
    for (;;) {
        int s = move_alloc_full_slot(sh);
        if (s >= 0) return s;
        if (sh->queues[Q_STAGED].count > 0) { move_drop_oldest_staged(sh); continue; }
        if (sh->queues[Q_INSTALL].count > 0) { process_ready_installs_move(sh); continue; }
        int rc = flush_io_shard(sh);
        drain_cqes_move(sh);
        if (sh->queues[Q_STAGED].count > 0 || sh->queues[Q_INSTALL].count > 0) continue;
        if ((s = move_alloc_full_slot(sh)) >= 0) return s;
        if ((rc < 0 && rc != -EAGAIN && rc != -EBUSY) ||
            (sh->fetching_count == 0 && sh->wb_in_flight_count == 0)) {
            if (++errs >= 4) return -1;
        }
        (void)wait_and_drain_io(sh, 5);
    }
}

static void compute_digest_safe(tier_shard_t *sh, const void *buf, uint64_t lp) {
    int rc;
#if defined(__SANITIZE_THREAD__)
    snapshot_detached_page(sh->tsan_tmp, buf, sh->page_size);
    rc = vaes_digest_folio_keyed(sh->tsan_tmp, sh->n_subpages, &sh->parent->vaes_key, page_digest_ptr(sh, lp));
#else
    rc = vaes_digest_folio_keyed(buf, sh->n_subpages, &sh->parent->vaes_key, page_digest_ptr(sh, lp));
#endif
    if (rc != 0) {
        sh->stats.io_errors++;
        sh->meta[lp].flags |= FL_KNOWN_DIRTY;
    }
}

static uint64_t diff_digest_safe(tier_shard_t *sh, const void *buf, uint64_t lp) {
    uint64_t mask = UINT64_MAX;
    int rc;
#if defined(__SANITIZE_THREAD__)
    snapshot_detached_page(sh->tsan_tmp, buf, sh->page_size);
    rc = vaes_diff_folio_checked(sh->tsan_tmp, sh->n_subpages, page_digest_ptr(sh, lp), NULL,
                                 &sh->parent->vaes_key, &mask);
#else
    rc = vaes_diff_folio_checked(buf, sh->n_subpages, page_digest_ptr(sh, lp), NULL,
                                 &sh->parent->vaes_key, &mask);
#endif
    if (rc != 0) {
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
                m->wb_slot = ws;
                m->wb_len = (uint32_t)sh->page_size;
                m->flags |= FL_WB_IN_FLIGHT;
                sh->wb_in_flight_count++;
                return 0;
            }
            move_release_slot(sh, ws, 1, 0, 0);
        }
    }

    /* Fallback / M5 sync drain: 4096B-aligned synchronous O_DIRECT pwrite (never loses a dirty L1.5 page!). */
    const void *wbuf = raw_page;
    if (((uintptr_t)raw_page & 4095u) != 0) {
        memcpy(sh->l15_drain_buf, raw_page, sh->page_size);
        wbuf = sh->l15_drain_buf;
    }
    int rc = io_engine_pwrite_sync(sh->io, g_pg, wbuf, 0u, (uint32_t)sh->page_size);
    if (rc != 0) {
        sh->stats.io_errors++;
        return rc;
    }
    sh->stats.ssd_writes++;
    if (lp < sh->num_pages) {
        /* DS-Arena Adv 2: clear FL_KNOWN_DIRTY BEFORE digest so digest error keeps it dirty! */
        sh->meta[lp].flags &= (uint16_t)~FL_KNOWN_DIRTY;
        compute_digest_safe(sh, wbuf, lp);
    }
    return 0;
}

static int l15_put_safe(tier_shard_t *sh, uint64_t lp, const void *buf, int is_dirty) {
#if defined(__SANITIZE_THREAD__)
    snapshot_detached_page(sh->tsan_tmp, buf, sh->page_size);
    return l15_zpool_put(sh->l15, lp, sh->tsan_tmp, is_dirty, l15_spill_cb, sh);
#else
    return l15_zpool_put(sh->l15, lp, buf, is_dirty, l15_spill_cb, sh);
#endif
}

/* M6: Persist a 4096-aligned dirty folio buffer to NVMe (or L1.5 if allow_l15 != 0).
 * Returns 0 on durable NVMe or L1.5 persistence, <0 on failure (never drops dirty silently!). */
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
        m->flags |= FL_KNOWN_DIRTY; /* SSD still lacks the write. */
        return 0;
    }
    sh->stats.io_errors++;
    m->flags |= FL_KNOWN_DIRTY;
    return -EIO;
}

/* M6: Persist a rescued dirty iobuf slot before releasing it. Returns 0 on success, <0 on failure. */
static int persist_rescued_dirty(tier_shard_t *sh, uint64_t lp, int slot, int allow_l15) {
    page_meta_t *m = &sh->meta[lp];
    if (!(m->flags & FL_KNOWN_DIRTY)) return 0;
    if (slot < 0) return -EINVAL;
    return persist_dirty_buf(sh, lp, iobuf_ptr(sh, slot), allow_l15);
}

/* B2 / B3 / M6 / DS-Arena Major 1: Retain a stitched dirty folio in Q_RESCUE when both
 * pwrite and L1.5 failed. Falls back to out-of-band aligned heap rescue (FL_RESCUE_HEAP)
 * if all iobuf slots are exhausted; sets sticky_data_loss only on true process OOM! */
static int retain_dirty_buf_in_rescue(tier_shard_t *sh, uint64_t lp, const uint8_t *buf,
                                      int prefer_slot, int ue_ok, int was_read, int was_resc) {
    page_meta_t *m = &sh->meta[lp];
    if (prefer_slot >= 0 && ue_ok) {
        int uf = 0;
        if (uffd_copy_range(sh->uffd_e, (uint64_t)(uintptr_t)iobuf_ptr(sh, prefer_slot),
                            (uint64_t)(uintptr_t)buf, sh->page_size, 0, sh, &uf) == 0) {
            sh->slot_has_frame[prefer_slot] = 1;
            if (!was_resc) {
                if (was_read && sh->read_slots_used > 0) sh->read_slots_used--;
                sh->rescue_slots_used++;
            }
            m->state = PG_STAGED_READY;
            m->rd_slot = prefer_slot;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_HEAP);
            m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
            q_push(sh, Q_RESCUE, lp);
            return 0;
        }
        move_release_empty_verified(sh, prefer_slot, was_read, was_resc);
    } else if (prefer_slot >= 0) {
        move_quarantine_slot(sh, prefer_slot, was_read, was_resc);
    }

    int32_t ns = bm_pop_one(&sh->full_bm, sh->pool_size);
    if (ns < 0 && sh->queues[Q_STAGED].count > 0) {
        move_drop_oldest_staged(sh);
        ns = bm_pop_one(&sh->full_bm, sh->pool_size);
    }
    if (ns < 0) {
        (void)move_refill_full_batch(sh);
        ns = bm_pop_one(&sh->full_bm, sh->pool_size);
    }
    if (ns >= 0) {
        sh->slot_in_use[ns] = 1;
        sh->slot_has_frame[ns] = 1;
        memcpy(iobuf_ptr(sh, ns), buf, sh->page_size);
        sh->rescue_slots_used++;
        m->state = PG_STAGED_READY;
        m->rd_slot = ns;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_HEAP);
        m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
        q_push(sh, Q_RESCUE, lp);
        return 0;
    }

    /* All iobuf slots exhausted: retain in out-of-band aligned heap node (FL_RESCUE_HEAP)! */
    if (rescue_heap_put(sh, lp, buf) == 0) {
        sh->stats.rescue_heap_spills++;
        m->state = PG_STAGED_READY;
        m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        m->flags |= (uint16_t)(FL_RESCUE_HEAP | FL_KNOWN_DIRTY);
        q_push(sh, Q_RESCUE, lp);
        return 0;
    }

    /* True process OOM: mark sticky_data_loss so evict_all / destroy_checked NEVER report 0! */
    sh->sticky_data_loss = 1;
    sh->stats.io_errors++;
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT | FL_RESCUE_HEAP);
    m->flags |= FL_KNOWN_DIRTY;
    ghost_transition_nonres_to_res_or_clear(sh, lp);
    return -ENOMEM;
}

/* Retry persistence on retained dirty pages in Q_RESCUE (both FL_RESCUE_SLOT & FL_RESCUE_HEAP). */
static void drain_rescue_queue_move(tier_shard_t *sh, int allow_l15, uint32_t max_items) {
    uint64_t n = sh->queues[Q_RESCUE].count;
    if (n > (uint64_t)max_items) n = (uint64_t)max_items;
    for (uint64_t i = 0; i < n && sh->queues[Q_RESCUE].head >= 0; i++) {
        uint64_t lp = (uint64_t)sh->queues[Q_RESCUE].head;
        page_meta_t *m = &sh->meta[lp];
        q_remove(sh, lp);
        if (m->state != PG_STAGED_READY) continue;
        if (m->flags & FL_RESCUE_HEAP) {
            rescue_heap_node_t *nd = rescue_heap_find(sh, lp);
            if (!nd) {
                sh->sticky_data_loss = 1;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_HEAP);
                ghost_transition_nonres_to_res_or_clear(sh, lp);
                continue;
            }
            if (persist_dirty_buf(sh, lp, nd->buf, allow_l15) == 0) {
                rescue_heap_remove(sh, lp);
                m->rd_slot = -1;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT | FL_RESCUE_HEAP);
                ghost_transition_nonres_to_res_or_clear(sh, lp);
                sh->stats.evictions_dirty++;
            } else {
                q_push(sh, Q_RESCUE, lp);
            }
            continue;
        }
        if (m->rd_slot < 0) {
            sh->sticky_data_loss = 1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
            ghost_transition_nonres_to_res_or_clear(sh, lp);
            continue;
        }
        int slot = m->rd_slot;
        int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
        if (persist_rescued_dirty(sh, lp, slot, allow_l15) == 0) {
            move_release_slot(sh, slot, 1, !was_resc, was_resc);
            m->rd_slot = -1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
            ghost_transition_nonres_to_res_or_clear(sh, lp);
            sh->stats.evictions_dirty++;
        } else {
            q_push(sh, Q_RESCUE, lp);
        }
    }
}

/* Finish one detached victim sitting in iobuf[wb_slot]: VAES diff -> clean/L1.5/sparse-NVMe write. */
static void finalize_detached_victim(tier_shard_t *sh, uint64_t lp, int wb_slot, int for_evict_all) {
    page_meta_t *m = &sh->meta[lp];
    uint8_t *buf = iobuf_ptr(sh, wb_slot);
    uint64_t dmask = diff_digest_safe(sh, buf, lp);
    int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);

    if (!is_dirty) {
        sh->stats.vaes_clean_skips++;
        sh->stats.evictions_clean++;
        m->state = PG_ON_SSD;
        if (sh->l15 && !for_evict_all) {
            int lrc = l15_put_safe(sh, lp, buf, 0);
            if (lrc == L15_OK) sh->stats.l15_puts++;
            else if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
        }
        move_release_slot(sh, wb_slot, 1, 0, 0);
        return;
    }

    /* Dirty victim: try L1.5 absorption first (unless evict_all requires cold SSD flush). */
    if (sh->l15 && !for_evict_all) {
        int lrc = l15_put_safe(sh, lp, buf, 1);
        if (lrc == L15_OK) {
            sh->stats.l15_puts++;
            sh->stats.evictions_dirty++;
            m->state = PG_ON_SSD;
            m->flags |= FL_KNOWN_DIRTY; /* Preserves dirty-vs-SSD across L1.5 promotions (#50)! */
            move_release_slot(sh, wb_slot, 1, 0, 0);
            return;
        }
        if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
    }

    /* Compute bounding contiguous dirty 4 KiB extent (16x write cut on sparse writes!). */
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
    int wrc = io_engine_submit_write_ext(sh->io, g_pg, buf + byte_off, byte_off, wr_len,
                                         TAG_WRITE_BIT | lp);
    if (wrc != 0) {
        /* Fallback: synchronous pwrite; on double failure retain wb_slot in Q_RESCUE (never drop dirty!). */
        int prc = io_engine_pwrite_sync(sh->io, g_pg, buf + byte_off, byte_off, wr_len);
        if (prc == 0) {
            sh->stats.ssd_writes++;
            m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
            compute_digest_safe(sh, buf, lp);
            m->state = PG_ON_SSD;
            sh->stats.evictions_dirty++;
            move_release_slot(sh, wb_slot, 1, 0, 0);
        } else {
            sh->stats.io_errors++;
            m->flags |= (uint16_t)(FL_KNOWN_DIRTY | FL_RESCUE_SLOT);
            m->state = PG_STAGED_READY;
            m->rd_slot = wb_slot;
            sh->rescue_slots_used++;
            q_push(sh, Q_RESCUE, lp);
        }
        return;
    }

    m->state = PG_EVICTING_DIRTY;
    m->wb_slot = wb_slot;
    m->wb_len = wr_len;
    m->flags |= FL_WB_IN_FLIGHT;
    sh->wb_in_flight_count++;
}

/* B2: Exact byte-progress recovery when reverse eviction UFFDIO_MOVE rollback fails!
 * [0, rb_bytes) U [fwd_bytes, run*ps) live in arena; [rb_bytes, fwd_bytes) live in iobuf. */
static uint32_t recover_reverse_move_rb_failed(tier_shard_t *sh, uint64_t base_lp, int s0,
                                               uint32_t run, size_t fwd_bytes, size_t rb_bytes,
                                               int for_evict_all) {
    size_t ps = sh->page_size;
    uint32_t evicted = 0;
    sh->stats.io_errors++;

    for (uint32_t k = 0; k < run; k++) {
        uint64_t lp = base_lp + k;
        int slot = s0 + (int)k;
        page_meta_t *m = &sh->meta[lp];
        size_t f_lo = (size_t)k * ps;
        size_t f_hi = f_lo + ps;

        if (f_hi <= rb_bytes || f_lo >= fwd_bytes) {
            /* Wholly in arena: remains resident; verify & release empty iobuf slot. */
            move_release_empty_verified(sh, slot, 0, 0);
            (void)uffd_wake_page(sh, lp);
        } else if (f_lo >= rb_bytes && f_hi <= fwd_bytes) {
            /* Wholly in iobuf: cleanly detached! Finalize victim normally. */
            q_remove(sh, lp);
            sh->resident_pages--;
            m->flags &= (uint16_t)~FL_EBUSY_SEEN;
            sh->stats.frames_recycled++;
            sh->slot_has_frame[slot] = 1;
            finalize_detached_victim(sh, lp, slot, for_evict_all);
            (void)uffd_wake_page(sh, lp);
            evicted++;
        } else {
            /* Boundary folio straddling rb_bytes or fwd_bytes: WP arena half BEFORE stitching,
             * stitch into sh->stitch_buf via pagemap, unmap both halves, VAES diff & persist! */
            size_t rb_loc = (rb_bytes > f_lo) ? (rb_bytes - f_lo) : 0u;
            size_t fwd_loc = (fwd_bytes < f_hi) ? (fwd_bytes - f_lo) : ps;
            int wp_rc = uffd_wp_page(sh, lp, 1);
            int wp_ok = (wp_rc == 0) || (range_any_mapped(sh, page_addr_l(sh, lp), ps) == 0);
            int s_rc = wp_ok ? stitch_split_folio(sh, sh->stitch_buf, (const uint8_t *)page_addr_l(sh, lp),
                                                  iobuf_ptr(sh, slot), ps, rb_loc, fwd_loc)
                             : -EIO;
            int ua = unmap_range_verified(page_addr_l(sh, lp), ps, sh);
            int ue = unmap_range_verified(iobuf_ptr(sh, slot), ps, sh);

            if (s_rc < 0) {
                /* Fable Minor 2 / DS-Arena A1 / C1: Never persist or clean-skip corrupt stitch_buf! */
                sh->stats.io_errors++;
                sh->sticky_data_loss = 1;
                m->flags |= FL_KNOWN_DIRTY;
                if (ue == 0) move_release_slot(sh, slot, 0, 0, 0);
                else move_quarantine_slot(sh, slot, 0, 0);
                int grc = (ua == 0) ? 0 : enter_ghost_wp_verified(sh, lp, 0);
                if (grc == 0) {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    m->flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_GHOST_MAPPED);
                    m->state = PG_ON_SSD;
                    evicted++;
                }
                (void)uffd_wake_page(sh, lp);
                continue;
            }

            uint64_t dmask = diff_digest_safe(sh, sh->stitch_buf, lp);
            int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);
            if (!is_dirty) {
                sh->stats.vaes_clean_skips++;
                if (sh->l15 && !for_evict_all) {
                    int lrc = l15_put_safe(sh, lp, sh->stitch_buf, 0);
                    if (lrc == L15_OK) sh->stats.l15_puts++;
                    else if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
                }
                if (ue == 0) move_release_slot(sh, slot, 0, 0, 0);
                else move_quarantine_slot(sh, slot, 0, 0);
                int grc = (ua == 0) ? 0 : enter_ghost_wp_verified(sh, lp, 0);
                if (grc == 0) {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    m->flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_GHOST_MAPPED);
                    m->state = PG_ON_SSD;
                    sh->stats.evictions_clean++;
                    evicted++;
                } else if (grc < 0) {
                    m->flags |= FL_KNOWN_DIRTY;
                }
            } else {
                int prc = persist_dirty_buf(sh, lp, sh->stitch_buf, !for_evict_all);
                if (prc == 0) {
                    if (ue == 0) move_release_slot(sh, slot, 0, 0, 0);
                    else move_quarantine_slot(sh, slot, 0, 0);
                    int grc = (ua == 0) ? 0 : enter_ghost_wp_verified(sh, lp, 0);
                    if (grc == 0) {
                        q_remove(sh, lp);
                        sh->resident_pages--;
                        m->flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_GHOST_MAPPED);
                        m->state = PG_ON_SSD;
                        sh->stats.evictions_dirty++;
                        evicted++;
                    } else if (grc < 0) {
                        m->flags |= FL_KNOWN_DIRTY;
                    }
                } else {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    m->flags &= (uint16_t)~FL_EBUSY_SEEN;
                    if (ua != 0) (void)enter_ghost_wp_verified(sh, lp, 1);
                    (void)retain_dirty_buf_in_rescue(sh, lp, sh->stitch_buf, slot, ue == 0, 0, 0);
                    evicted++;
                }
            }
            (void)uffd_wake_page(sh, lp);
        }
    }
    return evicted;
}

/* M2 / F2 / F6 / M-1: WP+copy fallback when reverse UFFDIO_MOVE returns -EBUSY (or ALLOW_SRC_HOLES fails).
 * Uses pagemap-safe snapshot_arena_folio_safe() to preserve present & swapped subpages while zeroing
 * quiescent holes, and in the no-slot path persists BEFORE unmapping so dirty data is never lost! */
static uint32_t evict_victim_wp_copy_fallback(tier_shard_t *sh, uint64_t lp, queue_id_t qid,
                                              int empty_slot, int for_evict_all) {
    page_meta_t *m = &sh->meta[lp];
    move_release_empty_verified(sh, empty_slot, 0, 0);

    int wprc = uffd_wp_page(sh, lp, 1);
    /* F1/F2/M-1: Linux 7.0 returns 0 on whole-hole UFFDIO_WRITEPROTECT; verify via pagemap (present|swapped)! */
    if ((wprc == 0 || wprc == -ENOENT) && range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
        q_remove(sh, lp);
        sh->resident_pages--;
        m->flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_KNOWN_DIRTY);
        m->state = PG_ON_SSD;
        sh->stats.evictions_clean++;
        return 1u;
    }
    if (wprc != 0) {
        sh->stats.io_errors++;
        q_remove(sh, lp);
        q_push(sh, qid, lp);
        return 0;
    }

    int32_t copy_slot = bm_pop_one(&sh->full_bm, sh->pool_size);
    if (copy_slot < 0) {
        (void)move_refill_full_batch(sh);
        copy_slot = bm_pop_one(&sh->full_bm, sh->pool_size);
    }
    if (copy_slot >= 0) {
        sh->slot_in_use[copy_slot] = 1;
        if (snapshot_arena_folio_safe(sh, iobuf_ptr(sh, copy_slot),
                                      (const uint8_t *)page_addr_l(sh, lp), sh->page_size) != 0) {
            sh->stats.io_errors++;
            (void)uffd_wp_page(sh, lp, 0);
            move_release_slot(sh, copy_slot, 1, 0, 0);
            (void)uffd_wake_page(sh, lp);
            q_remove(sh, lp);
            q_push(sh, qid, lp);
            return 0;
        }
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) != 0) {
            /* DS-Arena R4 Major: unmap may have partially unmapped arena subpages or failed
             * pagemap verification. Never discard copy_slot or un-WP a ghost folio: persist or
             * retain the complete snapshot in Q_RESCUE while marking FL_GHOST_MAPPED so no
             * demand fault can zero-fill dropped holes. */
            uint64_t dmask = diff_digest_safe(sh, iobuf_ptr(sh, copy_slot), lp);
            int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);
            if (is_dirty && persist_dirty_buf(sh, lp, iobuf_ptr(sh, copy_slot), !for_evict_all) != 0) {
                q_remove(sh, lp);
                sh->resident_pages--;
                m->flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_DEMAND_WAITER | FL_IS_SENTINEL |
                                        FL_DEMAND_WRITE | FL_RESCUE_HEAP);
                (void)enter_ghost_wp_verified(sh, lp, 1);
                sh->rescue_slots_used++;
                m->state = PG_STAGED_READY;
                m->rd_slot = copy_slot;
                m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
                q_push(sh, Q_RESCUE, lp);
                (void)uffd_wake_page(sh, lp);
                return 1u;
            }
            move_release_slot(sh, copy_slot, 1, 0, 0);
            m->flags &= (uint16_t)~FL_EBUSY_SEEN;
            int grc = enter_ghost_wp_verified(sh, lp, 0);
            if (grc == 0) {
                q_remove(sh, lp);
                sh->resident_pages--;
                m->state = PG_ON_SSD;
                if (is_dirty) sh->stats.evictions_dirty++;
                else sh->stats.evictions_clean++;
                (void)uffd_wake_page(sh, lp);
                return 1u;
            }
            if (grc < 0) m->flags |= FL_KNOWN_DIRTY;
            m->state = PG_RESIDENT_CLEAN;
            q_remove(sh, lp);
            q_push(sh, Q_CLEAN_OLD, lp);
            (void)uffd_wake_page(sh, lp);
            return 0;
        }
        q_remove(sh, lp);
        sh->resident_pages--;
        m->flags &= (uint16_t)~FL_EBUSY_SEEN;
        finalize_detached_victim(sh, lp, copy_slot, for_evict_all);
        (void)uffd_wake_page(sh, lp);
        return 1u;
    }

    /* F6: No full_bm slots available — snapshot & persist BEFORE unmapping while WP protects lp! */
    if (snapshot_arena_folio_safe(sh, sh->stitch_buf, (const uint8_t *)page_addr_l(sh, lp), sh->page_size) != 0) {
        sh->stats.io_errors++;
        (void)uffd_wp_page(sh, lp, 0);
        (void)uffd_wake_page(sh, lp);
        q_remove(sh, lp);
        q_push(sh, qid, lp);
        return 0;
    }
    uint64_t dmask = diff_digest_safe(sh, sh->stitch_buf, lp);
    int is_dirty = (dmask != 0) || ((m->flags & FL_KNOWN_DIRTY) != 0);
    if (is_dirty && persist_dirty_buf(sh, lp, sh->stitch_buf, !for_evict_all) != 0) {
        /* Persist failed: do NOT unmap — keep dirty page live in arena and un-WP! */
        (void)uffd_wp_page(sh, lp, 0);
        (void)uffd_wake_page(sh, lp);
        q_remove(sh, lp);
        q_push(sh, qid, lp);
        return 0;
    }
    if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) != 0) {
        /* DS-Arena R4 Major / C1: persist_dirty_buf() already stored the authoritative snapshot on
         * NVMe or in L1.5 (if is_dirty), and unmap may have partially unmapped arena subpages.
         * Keep WP armed via enter_ghost_wp_verified() and preserve any L1.5 durable copy. */
        m->flags &= (uint16_t)~FL_EBUSY_SEEN;
        int grc = enter_ghost_wp_verified(sh, lp, 0);
        if (grc != 0) {
            if (grc < 0) m->flags |= FL_KNOWN_DIRTY;
            m->state = PG_RESIDENT_CLEAN;
            q_remove(sh, lp);
            q_push(sh, Q_CLEAN_OLD, lp);
            (void)uffd_wake_page(sh, lp);
            return 0;
        }
    }
    q_remove(sh, lp);
    sh->resident_pages--;
    m->flags &= (uint16_t)~FL_EBUSY_SEEN;
    m->state = PG_ON_SSD;
    if (!is_dirty) {
        sh->stats.vaes_clean_skips++;
        sh->stats.evictions_clean++;
        if (sh->l15 && !for_evict_all) {
            int lrc = l15_put_safe(sh, lp, sh->stitch_buf, 0);
            if (lrc == L15_OK) sh->stats.l15_puts++;
            else if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
        }
    } else {
        sh->stats.evictions_dirty++;
    }
    (void)uffd_wake_page(sh, lp);
    return 1u;
}

/* Evict up to max_batch victims via Bidirectional reverse UFFDIO_MOVE (O(1) contiguous batching!). */
static uint32_t evict_move_batch(tier_shard_t *sh, queue_id_t qid, uint64_t prot,
                                 uint32_t max_batch, int for_evict_all) {
    if (sh->queues[qid].count == 0 || max_batch == 0) return 0;

    uint32_t limit = max_batch > MOVE_BATCH_MAX ? MOVE_BATCH_MAX : max_batch;
    int32_t head_lp = sh->queues[qid].head;
    if (head_lp >= 0 && (uint64_t)head_lp != prot && limit >= 2u) {
        /* O(1) direct meta[] neighbor scan coalesces up to 16 pages (1 MiB) even under OOO CQEs! */
        uint64_t base_lp = (uint64_t)head_lp;
        uint64_t g0 = local_to_global(sh, base_lp);
        uint32_t run = 0;
        while (run < limit && base_lp + run < sh->num_pages) {
            uint64_t lp = base_lp + run;
            if (lp == prot || sh->meta[lp].q_id != (uint8_t)qid ||
                (sh->meta[lp].flags & (FL_WB_IN_FLIGHT | FL_GHOST_MAPPED))) break;
            if (local_to_global(sh, lp) != g0 + run) break;
            run++;
        }
        if (run >= 2u) {
            int32_t s0 = -1;
            uint32_t try_r = run;
            while (try_r >= 2u) {
                s0 = move_alloc_empty_run(sh, try_r, for_evict_all || (sh->empty_bm.count < 2u));
                if (s0 >= 0) break;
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
                    sh->stats.frames_recycled += try_r;
                    for (uint32_t i = 0; i < try_r; i++) {
                        uint64_t lp = base_lp + i;
                        int sl = s0 + (int)i;
                        q_remove(sh, lp);
                        sh->resident_pages--;
                        sh->meta[lp].flags &= (uint16_t)~FL_EBUSY_SEEN;
                        sh->slot_has_frame[sl] = 1;
                        finalize_detached_victim(sh, lp, sl, for_evict_all);
                    }
                    return try_r;
                }
                if (rb_failed) {
                    return recover_reverse_move_rb_failed(sh, base_lp, s0, try_r,
                                                          fwd_bytes, rb_bytes, for_evict_all);
                }
                /* F1/M8: On -EBUSY or -ENOENT (hole-punched folio in batch), do NOT count io_errors;
                 * release empty slots cleanly and fall through to single-victim isolation! */
                if (mrc != -EBUSY && mrc != -ENOENT) sh->stats.io_errors++;
                for (uint32_t i = 0; i < try_r; i++) {
                    move_release_empty_verified(sh, s0 + (int)i, 0, 0);
                }
            }
        }
    }

    /* Single-victim path (Mockingjay priority-picked among oldest 4; up to 4 F3 transient -EBUSY skips). */
    for (int skip_try = 0; skip_try < 4; skip_try++) {
        int64_t v = pick_victim(sh, qid, prot, 1);
        if (v < 0) return 0;
        uint64_t lp = (uint64_t)v;
        if (sh->meta[lp].flags & FL_GHOST_MAPPED) {
            if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                q_remove(sh, lp);
                sh->resident_pages--;
                sh->meta[lp].flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_EBUSY_SEEN);
                sh->meta[lp].state = PG_ON_SSD;
                sh->stats.evictions_clean++;
                return 1u;
            }
            q_remove(sh, lp);
            q_push(sh, qid, lp);
            return 0;
        }

        int wb_slot = move_alloc_empty_slot(sh);
        if (wb_slot < 0) {
            if (sh->queues[Q_STAGED].count > 0) {
                move_drop_oldest_staged(sh);
                wb_slot = move_alloc_empty_slot(sh);
            }
            if (wb_slot < 0) return 0;
        }

        int rb_failed = 0;
        size_t fwd_bytes = 0, rb_bytes = 0;
        int mrc = uffd_move_range(sh->uffd_e, sh->uffd_a,
                                  (uint64_t)(uintptr_t)iobuf_ptr(sh, wb_slot),
                                  (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                  sh->page_size, 1, 0u, &rb_failed, &fwd_bytes, &rb_bytes);
        if (mrc == 0) {
            q_remove(sh, lp);
            sh->resident_pages--;
            sh->meta[lp].flags &= (uint16_t)~FL_EBUSY_SEEN;
            sh->stats.frames_recycled++;
            sh->slot_has_frame[wb_slot] = 1;
            finalize_detached_victim(sh, lp, wb_slot, for_evict_all);
            return 1u;
        }
        if (rb_failed) {
            return recover_reverse_move_rb_failed(sh, lp, wb_slot, 1u, fwd_bytes, rb_bytes, for_evict_all);
        }
        if (mrc == -ENOENT) {
            /* Fable F1 / M-1: Whole-folio or partial-4K MADV_DONTNEED hole-punched resident folio!
             * Uses /proc/self/pagemap so swapped-out subpages (bit 62) are preserved, never zeroed! */
            if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
                move_release_empty_verified(sh, wb_slot, 0, 0);
                q_remove(sh, lp);
                sh->resident_pages--;
                sh->meta[lp].flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_KNOWN_DIRTY);
                sh->meta[lp].state = PG_ON_SSD;
                sh->stats.evictions_clean++;
                return 1u;
            }
            /* Partial 4 KiB hole: atomically move present & swapped 4K subpages via ALLOW_SRC_HOLES! */
            int rb_failed2 = 0;
            size_t fwd2 = 0, rb2 = 0;
            int mrc2 = uffd_move_range(sh->uffd_e, sh->uffd_a,
                                       (uint64_t)(uintptr_t)iobuf_ptr(sh, wb_slot),
                                       (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                       sh->page_size, 1, UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES,
                                       &rb_failed2, &fwd2, &rb2);
            if (mrc2 == 0) {
                uint8_t *ib = iobuf_ptr(sh, wb_slot);
                int zfail = 0;
                uint64_t pm[256];
                for (size_t off = 0; off < sh->page_size && !zfail; ) {
                    size_t chunk = sh->page_size - off;
                    if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
                    size_t n4k = chunk / 4096u;
                    if (pagemap_read_mapped_range(sh, ib + off, chunk, pm, n4k) != 0) {
                        zfail = 1;
                        break;
                    }
                    for (size_t i = 0; i < n4k; i++) {
                        /* Only zero-fill true pte_none holes; swapped siblings (bit 62) stay intact! */
                        if ((pm[i] & PM_ENTRY_MAPPED) == 0) {
                            int uf = 0;
                            size_t sub_off = off + i * 4096u;
                            if (uffd_copy_range(sh->uffd_e, (uint64_t)(uintptr_t)(ib + sub_off),
                                                (uint64_t)(uintptr_t)sh->parent->zero_buf,
                                                4096u, 0, sh, &uf) != 0) {
                                zfail = 1;
                                break;
                            }
                        }
                    }
                    off += chunk;
                }
                if (!zfail && range_all_mapped(sh, ib, sh->page_size) == 1) {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    sh->meta[lp].flags &= (uint16_t)~FL_EBUSY_SEEN;
                    sh->stats.frames_recycled++;
                    sh->slot_has_frame[wb_slot] = 1;
                    finalize_detached_victim(sh, lp, wb_slot, for_evict_all);
                    return 1u;
                }
                /* Zero-fill of iobuf failed: safely snapshot mapped 4K subpages via pagemap.
                 * Fable Minor 2 / DS-Arena A1: If snapshot itself fails, NEVER write/clean-skip
                 * corrupt stitch_buf; fail closed with sticky_data_loss = 1! */
                int snap_rc = snapshot_arena_folio_safe(sh, sh->stitch_buf, ib, sh->page_size);
                int ue = unmap_range_verified(ib, sh->page_size, sh);
                q_remove(sh, lp);
                sh->resident_pages--;
                sh->meta[lp].flags &= (uint16_t)~FL_EBUSY_SEEN;
                if (snap_rc != 0) {
                    sh->stats.io_errors++;
                    sh->sticky_data_loss = 1;
                    sh->meta[lp].flags |= FL_KNOWN_DIRTY;
                    if (ue == 0) move_release_slot(sh, wb_slot, 0, 0, 0);
                    else move_quarantine_slot(sh, wb_slot, 0, 0);
                    sh->meta[lp].state = PG_ON_SSD;
                    (void)uffd_wake_page(sh, lp);
                    return 1u;
                }
                uint64_t dmask = diff_digest_safe(sh, sh->stitch_buf, lp);
                int is_dirty = (dmask != 0) || ((sh->meta[lp].flags & FL_KNOWN_DIRTY) != 0);
                if (!is_dirty) {
                    sh->stats.vaes_clean_skips++;
                    sh->stats.evictions_clean++;
                    if (sh->l15 && !for_evict_all) {
                        int lrc = l15_put_safe(sh, lp, sh->stitch_buf, 0);
                        if (lrc == L15_OK) sh->stats.l15_puts++;
                        else if (lrc == L15_BYPASS_INCOMPRESSIBLE) sh->stats.l15_bypasses++;
                    }
                    if (ue == 0) move_release_slot(sh, wb_slot, 0, 0, 0);
                    else move_quarantine_slot(sh, wb_slot, 0, 0);
                    sh->meta[lp].state = PG_ON_SSD;
                } else if (persist_dirty_buf(sh, lp, sh->stitch_buf, !for_evict_all) == 0) {
                    if (ue == 0) move_release_slot(sh, wb_slot, 0, 0, 0);
                    else move_quarantine_slot(sh, wb_slot, 0, 0);
                    sh->meta[lp].state = PG_ON_SSD;
                    sh->stats.evictions_dirty++;
                } else {
                    (void)retain_dirty_buf_in_rescue(sh, lp, sh->stitch_buf, wb_slot, ue == 0, 0, 0);
                }
                return 1u;
            }
            if (rb_failed2) {
                return recover_reverse_move_rb_failed(sh, lp, wb_slot, 1u, fwd2, rb2, for_evict_all);
            }
            /* Fable Adv #3: Route ANY ALLOW_SRC_HOLES failure (-EBUSY, -EINVAL, -EOPNOTSUPP)
             * directly to WP-copy safe-snapshot fallback instead of requeuing forever! */
            return evict_victim_wp_copy_fallback(sh, lp, qid, wb_slot, for_evict_all);
        }
        if (mrc == -EBUSY) {
            /* Fable F3: Skip transiently pinned page once if another LRU victim exists! */
            if (!for_evict_all && sh->queues[qid].count > 1 && !(sh->meta[lp].flags & FL_EBUSY_SEEN)) {
                move_release_empty_verified(sh, wb_slot, 0, 0);
                sh->meta[lp].flags |= FL_EBUSY_SEEN;
                q_remove(sh, lp);
                q_push(sh, qid, lp);
                continue;
            }
            return evict_victim_wp_copy_fallback(sh, lp, qid, wb_slot, for_evict_all);
        }
        /* M8: Verify unmap before releasing slot on EEXIST or other error. */
        sh->stats.io_errors++;
        move_release_empty_verified(sh, wb_slot, 0, 0);
        q_remove(sh, lp);
        q_push(sh, qid, lp);
        return 0;
    }
    return 0;
}

static void enforce_budget_move(tier_shard_t *sh, uint64_t target_max, uint64_t prot, int for_evict_all) {
    uint64_t errs_before = sh->stats.io_errors;
    uint32_t err_retries = 0;
    /* Hysteresis batching: evict 8..16 contiguous pages in ONE UFFDIO_MOVE instead of 1-by-1! */
    uint64_t goal = target_max;
    if (!for_evict_all && target_max > 0 && sh->l1_budget_pages >= 32u && sh->resident_pages > target_max) {
        uint64_t hyst = sh->l1_budget_pages / 16u;
        if (hyst < 4u) hyst = 4u;
        if (hyst > MOVE_BATCH_MAX) hyst = MOVE_BATCH_MAX;
        goal = (target_max > hyst) ? (target_max - hyst) : 0u;
    }

    while (sh->resident_pages > goal) {
        uint64_t need = sh->resident_pages - goal;
        uint32_t batch = (need > MOVE_BATCH_MAX) ? MOVE_BATCH_MAX : (uint32_t)need;
        uint32_t evicted = 0;

        uint64_t gcap = sh->l1_budget_pages / 2u;
        while (sh->queues[Q_CLEAN_GUARD].count > gcap && sh->queues[Q_CLEAN_GUARD].head >= 0) {
            uint64_t glp = (uint64_t)sh->queues[Q_CLEAN_GUARD].head;
            q_remove(sh, glp);
            q_push(sh, Q_CLEAN_OLD, glp);
        }

        if (sh->queues[Q_CLEAN_OLD].count > 0) {
            evicted = evict_move_batch(sh, Q_CLEAN_OLD, prot, batch, for_evict_all);
        }
        if (evicted == 0 && sh->queues[Q_CLEAN_GUARD].count > 0) {
            evicted = evict_move_batch(sh, Q_CLEAN_GUARD, prot, batch, for_evict_all);
        }
        if (evicted > 0) {
            (void)flush_io_shard(sh);
            if (!for_evict_all && sh->resident_pages <= target_max) break;
            continue;
        }
        if (sh->resident_pages <= target_max) break;
        if (sh->wb_in_flight_count > 0 || sh->fetching_count > 0) {
            (void)wait_and_drain_io(sh, 5);
            if (sh->stats.io_errors > errs_before && ++err_retries >= 4u) break;
            continue;
        }
        break;
    }
}

/* Background proactive batch eviction keeps recycled frames hot in full_bm without install stalls. */
static void proactive_evict_move(tier_shard_t *sh) {
    if (sh->queues[Q_RESCUE].count > 0) {
        drain_rescue_queue_move(sh, /*allow_l15=*/1, 4u);
    }
    if (sh->l1_budget_pages >= sh->num_pages) return; /* 100% DRAM shard: never proactively evict! */
    uint64_t gcap = sh->l1_budget_pages / 2u;
    while (sh->queues[Q_CLEAN_GUARD].count > gcap && sh->queues[Q_CLEAN_GUARD].head >= 0) {
        uint64_t glp = (uint64_t)sh->queues[Q_CLEAN_GUARD].head;
        q_remove(sh, glp);
        q_push(sh, Q_CLEAN_OLD, glp);
    }
    uint64_t headroom = sh->l1_budget_pages / 8u;
    if (headroom < 4u) headroom = 4u;
    if (headroom > MOVE_BATCH_MAX) headroom = MOVE_BATCH_MAX;
    if (sh->l1_budget_pages <= headroom) return;
    uint64_t target = sh->l1_budget_pages - headroom;
    if (sh->resident_pages <= target) return;
    if (sh->empty_bm.count < 4u && sh->resident_pages < sh->l1_budget_pages) return;
    if (sh->empty_bm.count == 0) return;

    uint32_t wb_cap = active_bg_wb_cap(sh);
    if (sh->resident_pages < sh->l1_budget_pages && sh->wb_in_flight_count >= wb_cap) return;

    uint32_t want = (uint32_t)(sh->resident_pages - target);
    if (want > sh->empty_bm.count) want = sh->empty_bm.count;
    if ((sh->fetching_count > 0 || sh->queues[Q_INSTALL].count > 0) &&
        sh->wb_in_flight_count < wb_cap) {
        uint32_t wb_room = wb_cap - (uint32_t)sh->wb_in_flight_count;
        if (want > wb_room) want = wb_room;
    }
    uint32_t ev = evict_move_batch(sh, Q_CLEAN_OLD, sh->last_demand_lp, want, 0);
    if (ev > 0) (void)flush_io_shard(sh);
}

/* DS-Arena Major 1: Install a dirty page retained in out-of-band aligned heap rescue (FL_RESCUE_HEAP). */
static void install_rescue_heap_move(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    int had_w = (m->flags & FL_DEMAND_WAITER) != 0;
    rescue_heap_node_t *nd = rescue_heap_find(sh, lp);
    if (!nd) {
        sh->sticky_data_loss = 1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_HEAP);
        ghost_transition_nonres_to_res_or_clear(sh, lp);
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }

    uint64_t self_ghost = (m->flags & FL_GHOST_MAPPED) ? 1u : 0u;
    uint64_t other_ghost = sh->ghost_nonres_pages - self_ghost;
    for (int ev_try = 0; ev_try < 4 && sh->resident_pages + other_ghost >= sh->l1_budget_pages; ev_try++) {
        uint64_t target_res = (sh->l1_budget_pages > 1u + other_ghost)
                                  ? (sh->l1_budget_pages - 1u - other_ghost) : 0u;
        uint64_t prev_res = sh->resident_pages;
        enforce_budget_move(sh, target_res, lp, 0);
        other_ghost = sh->ghost_nonres_pages - self_ghost;
        if (sh->resident_pages == prev_res) break;
    }
    if (sh->resident_pages + other_ghost >= sh->l1_budget_pages) {
        sh->stats.capacity_refusals++;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
        q_push(sh, Q_RESCUE, lp);
        if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
        return;
    }

    if (m->flags & FL_GHOST_MAPPED) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            ghost_clear_nonres(sh, lp);
        }
    }

    int uf = 0;
    int crc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                              (uint64_t)(uintptr_t)nd->buf, sh->page_size, 0, sh, &uf);
    if (crc == 0) {
        if (sh->l15) (void)l15_zpool_remove(sh->l15, lp);
        if (m->flags & FL_GHOST_MAPPED) ghost_clear_nonres(sh, lp);
        rescue_heap_remove(sh, lp);
        sh->stats.rescue_heap_installs++;
        m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE |
                                FL_RESCUE_SLOT | FL_RESCUE_HEAP | FL_EBUSY_SEEN);
        m->state = PG_RESIDENT_CLEAN;
        q_push(sh, Q_CLEAN_GUARD, lp);
        if (++sh->resident_pages > sh->stats.peak_resident_pages)
            sh->stats.peak_resident_pages = sh->resident_pages;
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }

    if (crc == 1) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) != 0) {
            (void)enter_ghost_wp_verified(sh, lp, 1);
        } else {
            ghost_clear_nonres(sh, lp);
        }
    } else {
        sh->stats.io_errors++;
        if (uf != 0) (void)enter_ghost_wp_verified(sh, lp, 1);
    }
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
    q_push(sh, Q_RESCUE, lp);
    if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
}

static void install_single_move(tier_shard_t *sh, uint64_t lp, int from_prefetch) {
    page_meta_t *m = &sh->meta[lp];
    if (m->flags & FL_RESCUE_HEAP) {
        install_rescue_heap_move(sh, lp);
        return;
    }
    int slot = m->rd_slot;
    int had_w = (m->flags & FL_DEMAND_WAITER) != 0;
    int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
    uint64_t prot = from_prefetch ? sh->last_demand_lp : lp;

    uint64_t self_ghost = (m->flags & FL_GHOST_MAPPED) ? 1u : 0u;
    uint64_t other_ghost = sh->ghost_nonres_pages - self_ghost;
    for (int ev_try = 0; ev_try < 4 && sh->resident_pages + other_ghost >= sh->l1_budget_pages; ev_try++) {
        uint64_t target_res = (sh->l1_budget_pages > 1u + other_ghost)
                                  ? (sh->l1_budget_pages - 1u - other_ghost) : 0u;
        uint64_t prev_res = sh->resident_pages;
        enforce_budget_move(sh, target_res, prot, 0);
        other_ghost = sh->ghost_nonres_pages - self_ghost;
        if (sh->resident_pages == prev_res) break;
    }
    if (sh->resident_pages + other_ghost >= sh->l1_budget_pages) { /* CE-3 / F5: hard budget cap incl. ghosts */
        sh->stats.capacity_refusals++;
        if (was_resc && (m->flags & FL_KNOWN_DIRTY)) {
            if (persist_rescued_dirty(sh, lp, slot, 1) != 0) {
                /* M6: Never drop the only dirty copy — retain in Q_RESCUE! */
                m->state = PG_STAGED_READY;
                m->rd_slot = slot;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
                m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
                q_push(sh, Q_RESCUE, lp);
                if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
                return;
            }
        }
        move_release_slot(sh, slot, 1, !was_resc, was_resc);
        m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        ghost_transition_nonres_to_res_or_clear(sh, lp);
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }

    if (m->flags & FL_GHOST_MAPPED) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            ghost_clear_nonres(sh, lp);
        }
    }

    int rb_failed = 0;
    size_t fwd_bytes = 0, rb_bytes = 0;
    int mrc = uffd_move_range(sh->uffd_a, sh->uffd_e,
                              (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                              (uint64_t)(uintptr_t)iobuf_ptr(sh, slot),
                              sh->page_size, 0, 0u, &rb_failed, &fwd_bytes, &rb_bytes);

    if (mrc == 0) {
        if (sh->l15) (void)l15_zpool_remove(sh->l15, lp); /* Only drop L1.5 copy AFTER L1 install! */
        if (m->flags & FL_GHOST_MAPPED) ghost_clear_nonres(sh, lp);
        m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE |
                                FL_RESCUE_SLOT | FL_EBUSY_SEEN);
        move_release_slot(sh, slot, 0, !was_resc, was_resc);
        m->state = PG_RESIDENT_CLEAN;
        /* Push newly installed pages to Q_CLEAN_GUARD (MRU-protected) so active demand pages
         * are NEVER immediately evicted mid-loop by arriving prefetches! */
        q_push(sh, Q_CLEAN_GUARD, lp);
        if (++sh->resident_pages > sh->stats.peak_resident_pages)
            sh->stats.peak_resident_pages = sh->resident_pages;
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }

    int copy_unmap_failed = 0;
    if (mrc == -EBUSY && !rb_failed) {
        int crc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)page_addr_l(sh, lp),
                                  (uint64_t)(uintptr_t)iobuf_ptr(sh, slot),
                                  sh->page_size, 0, sh, &copy_unmap_failed);
        if (crc == 0) {
            if (sh->l15) (void)l15_zpool_remove(sh->l15, lp);
            if (m->flags & FL_GHOST_MAPPED) ghost_clear_nonres(sh, lp);
            m->rd_slot = -1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE |
                                    FL_RESCUE_SLOT | FL_EBUSY_SEEN);
            move_release_slot(sh, slot, 1, !was_resc, was_resc);
            m->state = PG_RESIDENT_CLEAN;
            q_push(sh, Q_CLEAN_GUARD, lp);
            if (++sh->resident_pages > sh->stats.peak_resident_pages)
                sh->stats.peak_resident_pages = sh->resident_pages;
            if (had_w) (void)uffd_wake_page(sh, lp);
            return;
        }
        if (crc == 1) {
            mrc = 1; /* DS-Arena Minor 2: route EEXIST into EEXIST handler below! */
        }
    }

    if (mrc == 1) { /* EEXIST: already mapped */
        if (m->state != PG_RESIDENT_CLEAN && m->state != PG_RESIDENT_DIRTY) {
            int ua = unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh);
            int unprot = 0;
            if (ua == 0) ghost_clear_nonres(sh, lp);
            else if (enter_ghost_wp_verified(sh, lp, 1) < 0) unprot = 1;
            if (was_resc && (m->flags & FL_KNOWN_DIRTY)) {
                if (persist_rescued_dirty(sh, lp, slot, 1) != 0) {
                    m->state = PG_STAGED_READY;
                    m->rd_slot = slot;
                    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
                    m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
                    q_push(sh, Q_RESCUE, lp);
                    shard_backoff_wait_us(sh, 1000u);
                    (void)uffd_wake_page(sh, lp);
                    return;
                }
            }
            move_release_slot(sh, slot, 1, !was_resc, was_resc);
            m->rd_slot = -1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
            ghost_finish_move_install_fail(sh, lp, unprot);
        } else {
            move_release_slot(sh, slot, 1, !was_resc, was_resc);
            m->rd_slot = -1;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        }
        (void)uffd_wake_page(sh, lp);
        return;
    }

    sh->stats.io_errors++;
    if (!rb_failed) {
        int unprot = 0;
        if (copy_unmap_failed && enter_ghost_wp_verified(sh, lp, 1) < 0) unprot = 1;
        if (was_resc && (m->flags & FL_KNOWN_DIRTY)) {
            if (persist_rescued_dirty(sh, lp, slot, 1) != 0) {
                /* M6: Retain dirty copy in Q_RESCUE! */
                m->state = PG_STAGED_READY;
                m->rd_slot = slot;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
                m->flags |= (uint16_t)(FL_RESCUE_SLOT | FL_KNOWN_DIRTY);
                q_push(sh, Q_RESCUE, lp);
                if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
                return;
            }
        }
        move_release_slot(sh, slot, 1, !was_resc, was_resc);
        m->rd_slot = -1;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        ghost_finish_move_install_fail(sh, lp, unprot);
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }

    /* B3 / F7 / Fable Minor 2 / C1: Rollback failed on forward install! Unconditionally arm WP
     * BEFORE stitching or unmapping (even when need_save == 0, e.g. dirty L1.5 promotions),
     * then stitch if needed and gate FL_GHOST_MAPPED through enter_ghost_wp_verified()! */
    int wp_rc = uffd_wp_page(sh, lp, 1);
    int need_save = (was_resc || (m->flags & FL_KNOWN_DIRTY)) &&
                    (!sh->l15 || !l15_zpool_contains(sh->l15, lp));
    int stitch_err = 0;
    if (need_save) {
        int wp_ok = (wp_rc == 0) || (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0);
        if (!wp_ok || stitch_split_folio(sh, sh->stitch_buf, iobuf_ptr(sh, slot),
                                         (const uint8_t *)page_addr_l(sh, lp),
                                         sh->page_size, rb_bytes, fwd_bytes) < 0) {
            sh->stats.io_errors++;
            sh->sticky_data_loss = 1;
            m->flags |= FL_KNOWN_DIRTY;
            stitch_err = 1;
        }
    }
    int ua = unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh);
    int ue = unmap_range_verified(iobuf_ptr(sh, slot), sh->page_size, sh);
    int unprot = 0;
    if (ua == 0) ghost_clear_nonres(sh, lp);
    else if (enter_ghost_wp_verified(sh, lp, 1) < 0) unprot = 1;

    if (need_save && !stitch_err) {
        if (persist_dirty_buf(sh, lp, sh->stitch_buf, 1) != 0) {
            (void)retain_dirty_buf_in_rescue(sh, lp, sh->stitch_buf, slot, ue == 0, !was_resc, was_resc);
            if (had_w) { shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
            return;
        }
    }
    if (ue == 0) move_release_slot(sh, slot, 0, !was_resc, was_resc);
    else move_quarantine_slot(sh, slot, !was_resc, was_resc);
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
    ghost_finish_move_install_fail(sh, lp, unprot);
    if (had_w) (void)uffd_wake_page(sh, lp);
}

static void process_ready_installs_move(tier_shard_t *sh) {
    while (sh->queues[Q_INSTALL].head >= 0) {
        int32_t head_lp = sh->queues[Q_INSTALL].head;
        page_meta_t *m0 = &sh->meta[head_lp];
        if (m0->state != PG_STAGED_READY || (m0->rd_slot < 0 && !(m0->flags & FL_RESCUE_HEAP))) {
            q_remove(sh, (uint64_t)head_lp);
            continue;
        }

        /* O(1) direct meta[] neighbor scan coalesces up to 16 contiguous installs (1 MiB) in ONE UFFDIO_MOVE! */
        uint64_t base_lp = (uint64_t)head_lp;
        uint64_t g0 = local_to_global(sh, base_lp);
        int s0 = m0->rd_slot;
        int waiters[MOVE_BATCH_MAX];
        int resc_flags[MOVE_BATCH_MAX];
        int pref_flags[MOVE_BATCH_MAX];
        uint32_t run = 0;

        while (s0 >= 0 && run < MOVE_BATCH_MAX && base_lp + run < sh->num_pages) {
            page_meta_t *mc = &sh->meta[base_lp + run];
            if (mc->q_id != Q_INSTALL || mc->state != PG_STAGED_READY || mc->rd_slot != s0 + (int)run) break;
            if (mc->flags & (FL_RESCUE_SLOT | FL_RESCUE_HEAP | FL_GHOST_MAPPED)) break;
            if (local_to_global(sh, base_lp + run) != g0 + run) break;
            waiters[run] = (mc->flags & FL_DEMAND_WAITER) != 0;
            resc_flags[run] = 0;
            pref_flags[run] = !waiters[run];
            run++;
        }

        if (run >= 2u && sh->l1_budget_pages >= run + sh->ghost_nonres_pages) {
            if (sh->resident_pages + sh->ghost_nonres_pages + run > sh->l1_budget_pages) {
                uint64_t prot = waiters[0] ? base_lp : sh->last_demand_lp;
                enforce_budget_move(sh, sh->l1_budget_pages - sh->ghost_nonres_pages - run, prot, 0);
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
                    for (uint32_t i = 0; i < run; i++) {
                        uint64_t lp = base_lp + i;
                        page_meta_t *mi = &sh->meta[lp];
                        if (sh->l15) (void)l15_zpool_remove(sh->l15, lp);
                        mi->rd_slot = -1;
                        mi->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE |
                                                 FL_RESCUE_SLOT | FL_GHOST_MAPPED | FL_EBUSY_SEEN);
                        move_release_slot(sh, s0 + (int)i, 0, !resc_flags[i], resc_flags[i]);
                        mi->state = PG_RESIDENT_CLEAN;
                        q_push(sh, Q_CLEAN_GUARD, lp);
                        sh->resident_pages++;
                    }
                    if (sh->resident_pages > sh->stats.peak_resident_pages)
                        sh->stats.peak_resident_pages = sh->resident_pages;
                    for (uint32_t i = 0; i < run; i++) {
                        if (waiters[i]) (void)uffd_wake_page(sh, base_lp + i);
                    }
                    continue;
                }
                if (!rb_failed) {
                    for (uint32_t i = 0; i < run; i++) {
                        install_single_move(sh, base_lp + i, pref_flags[i]);
                    }
                } else {
                    /* B3 / M3 / M8 / F7: Batch forward rollback failed — WP & stitch any unbacked dirty folio
                     * BEFORE unmapping, verify unmaps per folio, track ghosts, quarantine poisoned iobuf slots. */
                    size_t ps = sh->page_size;
                    sh->stats.io_errors++;
                    for (uint32_t i = 0; i < run; i++) {
                        uint64_t lp = base_lp + i;
                        int sl = s0 + (int)i;
                        page_meta_t *mi = &sh->meta[lp];
                        size_t f_lo = (size_t)i * ps, f_hi = f_lo + ps;
                        int wp_rc = uffd_wp_page(sh, lp, 1);
                        int need_save = ((mi->flags & FL_KNOWN_DIRTY) != 0) &&
                                        (!sh->l15 || !l15_zpool_contains(sh->l15, lp));
                        int stitch_err = 0;
                        if (need_save) {
                            size_t rb_loc = (rb_bytes > f_lo) ? ((rb_bytes < f_hi) ? (rb_bytes - f_lo) : ps) : 0u;
                            size_t fwd_loc = (fwd_bytes > f_lo) ? ((fwd_bytes < f_hi) ? (fwd_bytes - f_lo) : ps) : 0u;
                            int wp_ok = (wp_rc == 0) || (range_any_mapped(sh, page_addr_l(sh, lp), ps) == 0);
                            if (!wp_ok || stitch_split_folio(sh, sh->stitch_buf, iobuf_ptr(sh, sl),
                                                             (const uint8_t *)page_addr_l(sh, lp),
                                                             ps, rb_loc, fwd_loc) < 0) {
                                sh->stats.io_errors++;
                                sh->sticky_data_loss = 1;
                                mi->flags |= FL_KNOWN_DIRTY;
                                stitch_err = 1;
                            }
                        }
                        int ua = unmap_range_verified(page_addr_l(sh, lp), ps, sh);
                        int ue = unmap_range_verified(iobuf_ptr(sh, sl), ps, sh);
                        int unprot = 0;
                        if (ua == 0) ghost_clear_nonres(sh, lp);
                        else if (enter_ghost_wp_verified(sh, lp, 1) < 0) unprot = 1;
                        if (need_save && !stitch_err && persist_dirty_buf(sh, lp, sh->stitch_buf, 1) != 0) {
                            (void)retain_dirty_buf_in_rescue(sh, lp, sh->stitch_buf, sl, ue == 0,
                                                             !resc_flags[i], resc_flags[i]);
                            if (waiters[i]) (void)uffd_wake_page(sh, lp);
                            continue;
                        }
                        if (ue == 0) move_release_slot(sh, sl, 0, !resc_flags[i], resc_flags[i]);
                        else move_quarantine_slot(sh, sl, !resc_flags[i], resc_flags[i]);
                        mi->rd_slot = -1;
                        mi->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                        ghost_finish_move_install_fail(sh, lp, unprot);
                        if (waiters[i]) (void)uffd_wake_page(sh, lp);
                    }
                }
                continue;
            }
        }

        q_remove(sh, base_lp);
        install_single_move(sh, base_lp, !(m0->flags & FL_DEMAND_WAITER));
    }
}

/* Try serving a page from L1.5 compressed DRAM without deleting until L1 UFFDIO_MOVE succeeds!
 * DS1 Minor 5: returns 1 on hit, 0 on L15_NOT_FOUND miss, <0 on corruption/error (records io_errors). */
static int try_load_from_l15(tier_shard_t *sh, uint64_t lp, int slot) {
    if (!sh->l15 || !l15_zpool_contains(sh->l15, lp)) return 0;
    int was_dirty = 0;
    int rc = l15_zpool_get(sh->l15, lp, iobuf_ptr(sh, slot), &was_dirty, /*remove_on_hit=*/0);
    if (rc == L15_NOT_FOUND) return 0;
    if (rc != L15_OK) {
        sh->stats.io_errors++;
        return (rc < 0) ? rc : -EIO;
    }
    sh->stats.l15_hits++;
    if (was_dirty) {
        /* #50 TLC invariant: keep original SSD baseline digest + FL_KNOWN_DIRTY! */
        sh->meta[lp].flags |= FL_KNOWN_DIRTY;
    } else if (!(sh->meta[lp].flags & FL_KNOWN_DIRTY)) {
        /* Clean L1.5 promotion: sh->digests[lp] already matches both L1.5 and NVMe. */
#ifdef MEMTIER_DEBUG_INVARIANTS
        uint64_t verify_mask = diff_digest_safe(sh, iobuf_ptr(sh, slot), lp);
        INV_CHECK(verify_mask == 0,
                  "clean L1.5 digest drift lp=%llu mask=0x%llx",
                  (unsigned long long)lp, (unsigned long long)verify_mask);
#endif
    } else {
        sh->meta[lp].flags &= (uint16_t)~FL_KNOWN_DIRTY;
        compute_digest_safe(sh, iobuf_ptr(sh, slot), lp);
    }
    return 1;
}

/* Issue local prefetch candidates using contiguous slot runs + 128 KiB coalesced NVMe reads. */
static void fetch_local_candidates_move(tier_shard_t *sh,
                                        const uint64_t *lps,
                                        const uint64_t *prev_gps,
                                        const uint32_t *tids,
                                        const uint8_t *is_sents,
                                        size_t count) {
    if (count == 0) return;
    /* Cap in-flight prefetch concurrency to <= l1_budget_pages / 2 on small-L1 shards (prevents L1 self-thrash!). */
    uint32_t eff_staged = sh->max_staged_limit;
    if (sh->l1_budget_pages < 64u) {
        uint32_t l1_cap = (sh->l1_budget_pages >= 4u) ? (uint32_t)(sh->l1_budget_pages / 2u) : 1u;
        if (eff_staged > l1_cap) eff_staged = l1_cap;
    }
    int sub = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t lp = lps[i];
        page_meta_t *pm = &sh->meta[lp];
        if (pm->state != PG_ON_SSD || (pm->flags & FL_WB_IN_FLIGHT)) continue; /* CE-12 */
        if (sh->read_slots_used >= eff_staged) {
            if (sh->queues[Q_STAGED].count > 0) move_drop_oldest_staged(sh);
            else break;
        }

        /* Fast path: L1.5 RAM hit (remove_on_hit=0 -> safe even if sentinel dropped!). */
        if (sh->l15 && l15_zpool_contains(sh->l15, lp)) {
            int slot = move_alloc_full_slot(sh);
            if (slot < 0) break;
            int lrc = try_load_from_l15(sh, lp, slot);
            if (lrc == 1) {
                pm->state = PG_STAGED_READY;
                pm->rd_slot = slot;
                pm->last_tid = tids[i];
                pm->pred_prev = prev_gps[i];
                pm->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                if (is_sents[i]) pm->flags |= FL_IS_SENTINEL;
                sh->stats.prefetches_issued++;
                if (is_sents[i]) q_push(sh, Q_STAGED, lp);
                else q_push(sh, Q_INSTALL, lp);
                continue;
            }
            move_release_slot(sh, slot, 1, 1, 0);
            if (lrc < 0) continue; /* DS1 Minor 5: never silently read stale SSD over corrupt L1.5! */
        }

        /* Contiguous run detection: allocate contiguous iobuf slots for 128K reads + 1M UFFDIO_MOVE! */
        if (!is_sents[i]) {
            uint64_t g0 = local_to_global(sh, lp);
            uint32_t avail_cap = (sh->read_slot_cap > sh->read_slots_used)
                                     ? (uint32_t)(sh->read_slot_cap - sh->read_slots_used) : 0u;
            uint32_t avail_stg = (eff_staged > sh->read_slots_used)
                                     ? (uint32_t)(eff_staged - sh->read_slots_used) : 0u;
            uint32_t max_k = avail_cap < avail_stg ? avail_cap : avail_stg;
            if (max_k > MOVE_BATCH_MAX) max_k = MOVE_BATCH_MAX;

            uint32_t k = 1u;
            while (k < max_k && i + k < count) {
                if (is_sents[i + k]) break;
                uint64_t lpk = lps[i + k];
                page_meta_t *pmk = &sh->meta[lpk];
                if (lpk != lp + k || pmk->state != PG_ON_SSD || (pmk->flags & FL_WB_IN_FLIGHT)) break;
                if (local_to_global(sh, lpk) != g0 + k) break;
                if (sh->l15 && l15_zpool_contains(sh->l15, lpk)) break;
                k++;
            }

            if (k >= 2u) {
                int32_t s0 = -1;
                uint32_t try_k = k;
                while (try_k >= 2u) {
                    s0 = move_alloc_full_run(sh, try_k);
                    if (s0 >= 0) break;
                    try_k = (try_k > 4u) ? (try_k / 2u) : (try_k - 1u);
                }
                if (s0 >= 0) {
                    uint32_t j = 0;
                    int hit_err = 0;
                    while (j < try_k) {
                        uint64_t lpj = lp + j;
                        uint64_t gj = g0 + j;
                        int sj = s0 + (int)j;
                        if (j + 1u < try_k && io_engine_can_coalesce(sh->io, gj, gj + 1u)) {
                            io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
                            if (io_engine_submit_read_ext(sh->io, gj, iobuf_ptr(sh, sj), 0u,
                                                          (uint32_t)(sh->page_size * 2u),
                                                          TAG_COALESCE_BIT | lpj) == 0) {
                                page_meta_t *p0 = &sh->meta[lpj];
                                page_meta_t *p1 = &sh->meta[lpj + 1u];
                                p0->state = PG_FETCHING; p0->rd_slot = sj;
                                p0->last_tid = tids[i + j]; p0->pred_prev = prev_gps[i + j];
                                p0->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                                p1->state = PG_FETCHING; p1->rd_slot = sj + 1;
                                p1->last_tid = tids[i + j + 1u]; p1->pred_prev = prev_gps[i + j + 1u];
                                p1->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                                sh->fetching_count += 2u;
                                sh->stats.prefetches_issued += 2u;
                                sub++;
                                j += 2u;
                                continue;
                            }
                            hit_err = 1;
                            break;
                        }
                        io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
                        if (io_engine_submit_read_ext(sh->io, gj, iobuf_ptr(sh, sj), 0u,
                                                      (uint32_t)sh->page_size, lpj) == 0) {
                            page_meta_t *p0 = &sh->meta[lpj];
                            p0->state = PG_FETCHING; p0->rd_slot = sj;
                            p0->last_tid = tids[i + j]; p0->pred_prev = prev_gps[i + j];
                            p0->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                            sh->fetching_count++;
                            sh->stats.prefetches_issued++;
                            sub++;
                            j++;
                            continue;
                        }
                        hit_err = 1;
                        break;
                    }
                    while (j < try_k) {
                        move_release_slot(sh, s0 + (int)j, 1, 1, 0);
                        j++;
                    }
                    if (hit_err) break;
                    i += (size_t)(try_k - 1u);
                    continue;
                }
            }
        }

        int slot = move_alloc_full_slot(sh);
        if (slot < 0) break;
        io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
        if (io_engine_submit_read_ext(sh->io, local_to_global(sh, lp), iobuf_ptr(sh, slot),
                                      0u, (uint32_t)sh->page_size, lp) != 0) {
            move_release_slot(sh, slot, 1, 1, 0);
            break;
        }
        pm->state = PG_FETCHING; pm->rd_slot = slot;
        pm->last_tid = tids[i]; pm->pred_prev = prev_gps[i];
        pm->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
        if (is_sents[i]) pm->flags |= FL_IS_SENTINEL;
        sh->fetching_count++;
        sh->stats.prefetches_issued++;
        sub++;
    }
    if (sub > 0) (void)flush_io_shard(sh);
}

/* Route global predictions across local fetch + lock-free SPSC hints to remote shards (I-17 intact!). */
static void launch_prefetch_wave_move(tier_shard_t *sh, uint32_t tid, uint64_t trig_gp,
                                      int is_w, const uint64_t *cands_g, size_t n_cands) {
    if (n_cands == 0) return;
    if (n_cands > MAX_PREFETCH_CAP) n_cands = MAX_PREFETCH_CAP;

    ssize_t sent = is_pred_policy(sh->policy)
                       ? (n_cands >= 3u ? (ssize_t)((n_cands * 2u) / 3u)
                                        : (n_cands >= 2u ? 1 : 0))
                       : -1;
    int can_hint = (sh->num_shards > 1u &&
                    atomic_load_explicit(&sh->parent->shards_ready, memory_order_acquire) != 0);

    uint64_t loc_lps[MAX_PREFETCH_CAP], loc_prev[MAX_PREFETCH_CAP];
    uint32_t loc_tids[MAX_PREFETCH_CAP];
    uint8_t loc_sents[MAX_PREFETCH_CAP];
    size_t loc_cnt = 0;
    uint32_t touched_remote = 0;
    uint64_t prev_g = trig_gp;

    for (size_t i = 0; i < n_cands; i++) {
        uint64_t g = cands_g[i];
        uint8_t is_s = ((ssize_t)i == sent) ? 1u : 0u;
        if (g < sh->global_num_pages) {
            uint64_t lp = 0;
            if (global_to_local(sh, g, &lp)) {
                if (sh->meta[lp].state == PG_ON_SSD && !(sh->meta[lp].flags & FL_WB_IN_FLIGHT)) {
                    loc_lps[loc_cnt] = lp;
                    loc_prev[loc_cnt] = prev_g;
                    loc_tids[loc_cnt] = tid;
                    loc_sents[loc_cnt] = is_s;
                    loc_cnt++;
                }
            } else if (can_hint) {
                uint32_t dst_id = global_to_shard(sh, g);
                if (dst_id < sh->num_shards && dst_id != sh->shard_id) {
                    tier_shard_t *dst = sh->parent->shards[dst_id];
                    shard_hint_t h = {
                        .g_pg = g, .prev_gp = prev_g, .tid = tid,
                        .is_w = (uint8_t)(is_w ? 1 : 0), .is_sentinel = is_s,
                    };
                    if (hint_push(&dst->in_hints[sh->shard_id], &h)) {
                        touched_remote |= (1u << dst_id);
                    }
                }
            }
        }
        prev_g = g;
    }

    if (touched_remote) {
        for (uint32_t d = 0; d < sh->num_shards; d++) {
            if (touched_remote & (1u << d)) shard_nudge_hint(sh->parent->shards[d]);
        }
    }
    if (loc_cnt > 0) {
        fetch_local_candidates_move(sh, loc_lps, loc_prev, loc_tids, loc_sents, loc_cnt);
    }
}

static void drain_hints_move(tier_shard_t *sh) {
    if (sh->num_shards <= 1u) return;
    uint64_t lps[MAX_PREFETCH_CAP], prevs[MAX_PREFETCH_CAP];
    uint32_t tids[MAX_PREFETCH_CAP];
    uint8_t sents[MAX_PREFETCH_CAP];
    size_t cnt = 0;
    uint64_t last_primed_g = UINT64_MAX;
    uint32_t last_primed_tid = UINT32_MAX;

    for (uint32_t s = 0; s < sh->num_shards; s++) {
        if (s == sh->shard_id) continue;
        shard_hint_t h;
        int lim = 64;
        while (lim-- > 0 && cnt < MAX_PREFETCH_CAP && hint_pop(&sh->in_hints[s], &h)) {
            uint64_t lp = 0;
            if (!global_to_local(sh, h.g_pg, &lp)) continue;
            if (sh->meta[lp].state != PG_ON_SSD || (sh->meta[lp].flags & FL_WB_IN_FLIGHT)) continue;

            /* Prime local stride/DCPT state on cross-shard wave entry so remote sentinel continues cleanly! */
            if (is_pred_policy(sh->policy)) {
                if (h.prev_gp < sh->global_num_pages &&
                    (h.tid != last_primed_tid || h.prev_gp != last_primed_g)) {
                    (void)predictor_observe_tid(sh->pred, h.tid, h.prev_gp, h.is_w, NULL, 0);
                }
                (void)predictor_observe_tid(sh->pred, h.tid, h.g_pg, h.is_w, NULL, 0);
                last_primed_g = h.g_pg;
                last_primed_tid = h.tid;
            }

            lps[cnt] = lp;
            prevs[cnt] = h.prev_gp;
            tids[cnt] = h.tid;
            sents[cnt] = h.is_sentinel;
            cnt++;
        }
    }
    if (cnt > 0) fetch_local_candidates_move(sh, lps, prevs, tids, sents, cnt);
}

static void advance_sentinel_move(tier_shard_t *sh, uint32_t tid, uint64_t lp, uint64_t prev_gp, int is_w) {
    uint64_t g_pg = local_to_global(sh, lp);
    uint64_t preds[MAX_PREFETCH_CAP];
    predictor_feedback_tid(sh->pred, tid, 1);
    size_t n = predictor_advance_sentinel_tid(sh->pred, tid, g_pg, prev_gp, is_w, preds, sh->max_prefetch_depth);
    launch_prefetch_wave_move(sh, tid, g_pg, is_w, preds, n);
}

static void handle_missing_move(tier_shard_t *sh, uint64_t lp, uint32_t tid, int is_w) {
    page_meta_t *m = &sh->meta[lp];
    uint64_t g_pg = local_to_global(sh, lp);
    sh->last_demand_lp = lp;

    for (int redispatch = 0; redispatch < 4; redispatch++) {
        if (m->state == PG_STAGED_READY) {
            int was_s = (m->q_id == Q_STAGED);
            uint64_t prev = m->pred_prev;
            q_remove(sh, lp);
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            m->last_tid = tid;
            if (was_s) sh->stats.sentinel_hits++; else sh->stats.prefetch_coalesced_hits++;
            install_single_move(sh, lp, 0);
            if (was_s) advance_sentinel_move(sh, tid, lp, prev, is_w);
            return;
        }
        if (m->state == PG_FETCHING) {
            int first = !(m->flags & FL_DEMAND_WAITER);
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            m->last_tid = tid;
            sh->stats.prefetch_coalesced_hits++;
            if (first && (m->flags & FL_IS_SENTINEL)) {
                m->flags &= (uint16_t)~FL_IS_SENTINEL;
                advance_sentinel_move(sh, tid, lp, m->pred_prev, is_w);
            }
            return;
        }
        if (m->state == PG_EVICTING_DIRTY) {
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            m->last_tid = tid;
            sh->stats.evictions_cancelled++;
            return;
        }
        if (m->state == PG_RESIDENT_CLEAN || m->state == PG_RESIDENT_DIRTY) {
            if (m->flags & FL_GHOST_MAPPED) {
                if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    m->flags &= (uint16_t)~FL_GHOST_MAPPED;
                    m->state = PG_ON_SSD;
                    continue;
                }
                shard_backoff_wait_us(sh, 1000u);
                (void)uffd_wake_page(sh, lp);
                return;
            }
            int all_map = range_all_mapped(sh, page_addr_l(sh, lp), sh->page_size);
            if (all_map == 1) {
                predictor_note_hit(sh->pred, tid, g_pg, is_w);
                if (m->q_id == Q_CLEAN_GUARD) { q_remove(sh, lp); q_push(sh, Q_CLEAN_OLD, lp); }
                (void)uffd_wake_page(sh, lp);
                return;
            }
            if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
                /* Fable m1 / M-1: Whole folio was hole-punched (MADV_DONTNEED; neither present nor swapped). */
                q_remove(sh, lp);
                sh->resident_pages--;
                m->flags &= (uint16_t)~(FL_EBUSY_SEEN | FL_KNOWN_DIRTY);
                m->state = PG_ON_SSD;
                continue;
            }
            /* Partial sub-folio 4 KiB hole: zero-fill ONLY pte_none subpages, preserving present & swapped siblings. */
            uint8_t *pg_ptr = (uint8_t *)page_addr_l(sh, lp);
            uint64_t pm[256];
            int copy_err = 0;
            for (size_t off = 0; off < sh->page_size && !copy_err; ) {
                size_t chunk = sh->page_size - off;
                if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
                size_t n4k = chunk / 4096u;
                if (pagemap_read_mapped_range(sh, pg_ptr + off, chunk, pm, n4k) != 0) {
                    sh->stats.io_errors++;
                    sh->stats.capacity_refusals++;
                    copy_err = 1;
                    break;
                }
                for (size_t i = 0; i < n4k; i++) {
                    if ((pm[i] & PM_ENTRY_MAPPED) == 0) {
                        int uf = 0;
                        size_t sub_off = off + i * 4096u;
                        int crc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)(pg_ptr + sub_off),
                                                  (uint64_t)(uintptr_t)sh->parent->zero_buf,
                                                  4096u, 0, sh, &uf);
                        if (crc < 0) {
                            /* DS-Arena A2: Record telemetry & yield on OOM/error instead of silent spin. */
                            sh->stats.io_errors++;
                            sh->stats.capacity_refusals++;
                            copy_err = 1;
                            break;
                        }
                    }
                }
                off += chunk;
            }
            if (copy_err) sched_yield();
            (void)uffd_wake_page(sh, lp);
            return;
        }

        /* PG_ON_SSD: allocate frame slot first, then M1 re-check state in case nested L1.5 spill
         * transitioned lp to PG_EVICTING_DIRTY during move_alloc_full_guaranteed()! */
        int slot = move_alloc_full_guaranteed(sh);
        if (slot < 0) {
            sh->stats.capacity_refusals++;
            (void)uffd_wake_page(sh, lp);
            return;
        }
        if (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT)) {
            move_release_slot(sh, slot, 1, 1, 0);
            continue;
        }
        sh->stats.demand_missing_faults++;

        int lrc = try_load_from_l15(sh, lp, slot);
        if (lrc == 1) {
            m->state = PG_STAGED_READY;
            m->rd_slot = slot;
            m->last_tid = tid;
            m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_RESCUE_SLOT);
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
            install_single_move(sh, lp, 0);

            uint64_t preds[MAX_PREFETCH_CAP];
            size_t n = predictor_observe_tid(sh->pred, tid, g_pg, is_w, preds, sh->max_prefetch_depth);
            launch_prefetch_wave_move(sh, tid, g_pg, is_w, preds, n);
            return;
        }
        if (lrc < 0) {
            /* DS1 Minor 5: L1.5 corruption/error; never silently read stale SSD over corrupt dirty entry. */
            move_release_slot(sh, slot, 1, 1, 0);
            (void)uffd_wake_page(sh, lp);
            return;
        }

        io_engine_set_next_prio(sh->io, IO_PRIO_DEMAND);
        int rc = io_engine_submit_read_ext(sh->io, g_pg, iobuf_ptr(sh, slot),
                                           0u, (uint32_t)sh->page_size, lp);
        for (int r = 0; (rc == -EAGAIN || rc == -EBUSY) &&
                        (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) && r < 8; r++) {
            (void)wait_and_drain_io(sh, 5);
            if (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT)) {
                move_release_slot(sh, slot, 1, 1, 0);
                rc = -EINTR;
                break;
            }
            io_engine_set_next_prio(sh->io, IO_PRIO_DEMAND);
            rc = io_engine_submit_read_ext(sh->io, g_pg, iobuf_ptr(sh, slot),
                                           0u, (uint32_t)sh->page_size, lp);
        }
        if (rc == -EINTR && (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT))) {
            continue;
        }
        if (rc != 0) {
            move_release_slot(sh, slot, 1, 1, 0);
            sh->stats.io_errors++;
            (void)uffd_wake_page(sh, lp);
            return;
        }
        m->state = PG_FETCHING; m->rd_slot = slot; m->last_tid = tid;
        m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_RESCUE_SLOT);
        m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
        sh->fetching_count++;
        (void)flush_io_shard(sh);

        uint64_t preds[MAX_PREFETCH_CAP];
        size_t n = predictor_observe_tid(sh->pred, tid, g_pg, is_w, preds, sh->max_prefetch_depth);
        launch_prefetch_wave_move(sh, tid, g_pg, is_w, preds, n);
        return;
    }
    (void)uffd_wake_page(sh, lp);
}

static void complete_single_read_move(tier_shard_t *sh, uint64_t lp, int ok) {
    page_meta_t *m = &sh->meta[lp];
    sh->stats.ssd_reads++;
    if (sh->fetching_count > 0) sh->fetching_count--;
    if (!ok || m->state != PG_FETCHING) {
        if (!ok) sh->stats.io_errors++;
        if (m->rd_slot >= 0) { move_release_slot(sh, m->rd_slot, 1, 1, 0); m->rd_slot = -1; }
        if (m->state == PG_FETCHING) {
            m->state = PG_ON_SSD;
            m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
            (void)uffd_wake_page(sh, lp);
        }
        return;
    }
    m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
    compute_digest_safe(sh, iobuf_ptr(sh, m->rd_slot), lp);
    m->state = PG_STAGED_READY;
    if ((m->flags & FL_DEMAND_WAITER) || !(m->flags & FL_IS_SENTINEL)) {
        q_push(sh, Q_INSTALL, lp);
    } else {
        q_push(sh, Q_STAGED, lp);
        if (sh->queues[Q_STAGED].count > sh->max_staged_limit) move_drop_oldest_staged(sh);
    }
}

static int ensure_ctrl_polls_armed(tier_shard_t *sh) {
    int sub = 0;
    if (!sh->uffd_poll_armed) {
        if (io_engine_arm_poll_multi(sh->io, sh->uffd_a, TAG_POLL_UFFD) == 0) {
            sh->uffd_poll_armed = 1;
            sub++;
        }
    }
    if (!sh->cmd_poll_armed) {
        if (io_engine_arm_poll_multi(sh->io, sh->cmd_efd, TAG_POLL_CMD) == 0) {
            sh->cmd_poll_armed = 1;
            sub++;
        }
    }
    if (sh->hint_efd >= 0 && !sh->hint_poll_armed) {
        if (io_engine_arm_poll_multi(sh->io, sh->hint_efd, TAG_POLL_HINT) == 0) {
            sh->hint_poll_armed = 1;
            sub++;
        }
    }
    if (!sh->timeout_armed) {
        if (io_engine_arm_timeout_ms(sh->io, 50u, TAG_TIMEOUT) == 0) {
            sh->timeout_armed = 1;
            sub++;
        }
    }
    if (sub > 0) (void)flush_io_shard(sh);
    return sh->uffd_poll_armed && sh->cmd_poll_armed &&
           (sh->hint_efd < 0 || sh->hint_poll_armed) && sh->timeout_armed;
}

static void drain_cqes_move(tier_shard_t *sh) {
    uint64_t tag = 0; int32_t res = 0; uint32_t flags = 0;
    while (io_engine_poll_cqe_ex(sh->io, &tag, &res, &flags)) {
        if (tag & TAG_CTRL_BIT) {
            if (tag == TAG_POLL_UFFD) {
                sh->pending_uffd = 1;
                if (!(flags & IORING_CQE_F_MORE)) sh->uffd_poll_armed = 0;
            } else if (tag == TAG_POLL_CMD) {
                sh->pending_cmd = 1;
                if (!(flags & IORING_CQE_F_MORE)) sh->cmd_poll_armed = 0;
            } else if (tag == TAG_POLL_HINT) {
                sh->pending_hint = 1;
                if (!(flags & IORING_CQE_F_MORE)) sh->hint_poll_armed = 0;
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
            uint32_t exp_len = m->wb_len;
            m->wb_slot = -1; m->wb_len = 0;
            m->flags &= (uint16_t)~FL_WB_IN_FLIGHT;
            if (sh->wb_in_flight_count > 0) sh->wb_in_flight_count--;
            int ok = (res >= 0 && (uint32_t)res == exp_len);

            if (ok && wb_slot >= 0) {
                m->flags &= (uint16_t)~FL_KNOWN_DIRTY;
                compute_digest_safe(sh, iobuf_ptr(sh, wb_slot), lp);
            } else {
                sh->stats.io_errors++;
                m->flags |= FL_KNOWN_DIRTY;
            }

            if (wb_slot >= 0 && ((m->flags & FL_DEMAND_WAITER) || !ok)) {
                m->state = PG_STAGED_READY;
                m->rd_slot = wb_slot;
                m->flags |= FL_RESCUE_SLOT;
                sh->rescue_slots_used++;
                q_push(sh, Q_INSTALL, lp);
            } else {
                if (wb_slot >= 0) move_release_slot(sh, wb_slot, 1, 0, 0);
                m->state = PG_ON_SSD;
                sh->stats.evictions_dirty++;
            }
        } else if (tag & TAG_COALESCE_BIT) {
            int ok = (res >= 0 && (size_t)res == sh->page_size * 2u);
            if (ok) sh->stats.coalesced_reads++;
            complete_single_read_move(sh, lp, ok);
            if (lp + 1u < sh->num_pages) complete_single_read_move(sh, lp + 1u, ok);
        } else {
            int ok = (res >= 0 && (size_t)res == sh->page_size);
            complete_single_read_move(sh, lp, ok);
        }
    }
}

static int drain_all_inflight_move(tier_shard_t *sh, int install_waiters) {
    int errs = 0;
    while (sh->fetching_count > 0 || sh->wb_in_flight_count > 0 || sh->queues[Q_INSTALL].count > 0) {
        int rc = flush_io_shard(sh);
        drain_cqes_move(sh);
        while (sh->queues[Q_INSTALL].head >= 0) {
            uint64_t lp = (uint64_t)sh->queues[Q_INSTALL].head;
            page_meta_t *m = &sh->meta[lp];
            q_remove(sh, lp);
            if (m->state != PG_STAGED_READY) continue;
            int was_resc = (m->flags & FL_RESCUE_SLOT) != 0;
            if ((install_waiters && (m->flags & FL_DEMAND_WAITER)) || (was_resc && (m->flags & FL_KNOWN_DIRTY))) {
                install_single_move(sh, lp, 0);
            } else {
                int w = (m->flags & FL_DEMAND_WAITER) != 0;
                move_release_slot(sh, m->rd_slot, 1, !was_resc, was_resc);
                m->rd_slot = -1;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_RESCUE_SLOT);
                ghost_transition_nonres_to_res_or_clear(sh, lp);
                if (w) (void)uffd_wake_page(sh, lp);
            }
        }
        if (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) {
            if (rc < 0 && rc != -EAGAIN && rc != -EBUSY && ++errs >= 4) return rc;
            (void)wait_and_drain_io(sh, 5);
        }
    }
    while (sh->queues[Q_STAGED].count > 0) move_drop_oldest_staged(sh);
    return 0;
}

static void discard_pending_hints(tier_shard_t *sh) {
    if (sh->num_shards <= 1u) return;
    shard_hint_t ign;
    for (uint32_t s = 0; s < sh->num_shards; s++) {
        if (s == sh->shard_id) continue;
        while (hint_pop(&sh->in_hints[s], &ign)) {}
    }
    if (sh->hint_efd >= 0) {
        uint64_t v = 0; ssize_t r = read(sh->hint_efd, &v, sizeof(v)); (void)r;
    }
    sh->pending_hint = 0;
}

static int evict_everything_move(tier_shard_t *sh) {
    int rc = 0;
    discard_pending_hints(sh);

    /* M4: Bounded convergence passes so transient writeback failures rescued into
     * Q_INSTALL / Q_RESCUE or reinstalled in L1 are re-evicted until converged. */
    for (int pass = 0; pass < 16; pass++) {
        int drc = drain_all_inflight_move(sh, 1);
        if (drc != 0 && rc == 0) rc = drc;
        if (sh->queues[Q_RESCUE].count > 0) {
            drain_rescue_queue_move(sh, /*allow_l15=*/0, UINT32_MAX);
        }
        if (sh->resident_pages > 0) {
            enforce_budget_move(sh, 0, UINT64_MAX, 1);
        }
        uint32_t wait_stalls = 0;
        while (sh->wb_in_flight_count > 0 || sh->fetching_count > 0 ||
               sh->queues[Q_INSTALL].count > 0) {
            uint64_t errs_prev = sh->stats.io_errors;
            (void)wait_and_drain_io(sh, 5);
            if (sh->queues[Q_INSTALL].count > 0) {
                (void)drain_all_inflight_move(sh, 0);
            }
            if (sh->stats.io_errors > errs_prev && ++wait_stalls >= 4u) break;
        }
        if (sh->queues[Q_RESCUE].count > 0) {
            drain_rescue_queue_move(sh, /*allow_l15=*/0, UINT32_MAX);
        }
        if (sh->resident_pages == 0 && sh->ghost_nonres_pages == 0 &&
            sh->wb_in_flight_count == 0 && sh->fetching_count == 0 &&
            sh->queues[Q_INSTALL].count == 0 && sh->queues[Q_RESCUE].count == 0 &&
            sh->rescue_heap_count == 0) {
            break;
        }
    }

    /* M5: Non-destructive L1.5 drain via l15_zpool_drain_oldest (failed pwrite leaves
     * dirty entry intact in L1.5 and stops immediately with error!). */
    int l15_err = 0;
    if (sh->l15) {
        sh->l15_sync_drain = 1;
        int prc;
        while ((prc = l15_zpool_drain_oldest(sh->l15, l15_spill_cb, sh)) == 1) {
            /* Entry cleanly drained (clean dropped or dirty persisted via pwrite). */
        }
        sh->l15_sync_drain = 0;
        if (prc < 0) l15_err = prc;
    }

    sh->last_demand_lp = UINT64_MAX;
    discard_pending_hints(sh);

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
        sh->queues[Q_INSTALL].count > 0 || sh->queues[Q_RESCUE].count > 0 || l15_left > 0) {
        return (rc != 0) ? rc : -EIO;
    }
    return rc;
}

static void handle_wp_move(tier_shard_t *sh, uint64_t lp) {
    page_meta_t *m = &sh->meta[lp];
    /* F5 / DS-Arena Minor 1: Check FL_GHOST_MAPPED first regardless of m->state! */
    if (m->flags & FL_GHOST_MAPPED) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            if (m->state == PG_RESIDENT_CLEAN || m->state == PG_RESIDENT_DIRTY) {
                q_remove(sh, lp);
                sh->resident_pages--;
                m->flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_EBUSY_SEEN);
                m->state = PG_ON_SSD;
            } else {
                ghost_clear_nonres(sh, lp);
            }
        } else {
            shard_backoff_wait_us(sh, 1000u);
        }
        (void)uffd_wake_page(sh, lp);
        return;
    }
    if (m->state == PG_RESIDENT_CLEAN || m->state == PG_RESIDENT_DIRTY) {
        /* M2 (CE-5 MOVE sibling): never strand writer on transient UFFDIO_WRITEPROTECT(0) failure! */
        if (uffd_wp_page(sh, lp, 0) != 0) {
            sh->stats.io_errors++;
            sched_yield();
            (void)uffd_wake_page(sh, lp);
        }
        return;
    }
    /* Non-resident WP fault (mirror handle_wp_copy): unmap any stale mapping before waking! */
    (void)unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh);
    (void)uffd_wake_page(sh, lp);
}

/* Drain up to 4 batches (128 faults, CE-8) stopping on the first -EAGAIN or short read.
 * Returns 1 if the 4-batch cap was hit (more faults may remain queued), 0 when drained. */
static int handle_uffd_events_move(tier_shard_t *sh) {
    struct uffd_msg msgs[32];
    uint64_t base_addr = (uint64_t)(uintptr_t)sh->arena_base;
    int eintr_tries = 0;
    for (int batch = 0; batch < 4; batch++) { /* CE-8: bounded batch <= 128/tick */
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
            uint64_t g_pg = (addr - base_addr) / sh->page_size;
            uint64_t lp = 0;
            if (!global_to_local(sh, g_pg, &lp)) continue;
            uint32_t tid = msgs[i].arg.pagefault.feat.ptid;
            if (msgs[i].arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WP) {
                handle_wp_move(sh, lp);
            } else {
                handle_missing_move(sh, lp, tid, (msgs[i].arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WRITE) != 0);
            }
        }
        if (cnt < 32u) return 0;
    }
    return 1;
}

static void *manager_loop_move(void *arg) {
    tier_shard_t *sh = (tier_shard_t *)arg;
    block_async_signals();
    (void)ensure_ctrl_polls_armed(sh);
    int hot_prev = 0;

    for (;;) {
        drain_cqes_move(sh);
        int has_work = (sh->pending_uffd || sh->pending_cmd || sh->pending_hint ||
                        sh->pending_timeout || sh->queues[Q_INSTALL].count > 0 ||
                        shard_has_hints(sh));

        /* Brief zero-syscall userspace poll on CQ/TASKRUN/hints only while I/O or a fault
         * burst is active — avoids 6-10 us scheduler sleep/wake IPIs with ZERO read(uffd) spins. */
        if (!has_work && (hot_prev || sh->fetching_count > 0 || sh->wb_in_flight_count > 0)) {
            int max_spin = (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) ? 128 : 32;
            for (int spin = 0; spin < max_spin; spin++) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                drain_cqes_move(sh);
                if (sh->pending_uffd || sh->pending_cmd || sh->pending_hint ||
                    sh->pending_timeout || sh->queues[Q_INSTALL].count > 0 ||
                    shard_has_hints(sh)) {
                    has_work = 1;
                    break;
                }
            }
        }
        hot_prev = 0;

        if (!has_work) {
            /* Guarantee all multishot polls & timeout are armed before blocking in io_uring_enter! */
            int all_armed = ensure_ctrl_polls_armed(sh);
            if (!all_armed && (sh->fetching_count > 0 || sh->wb_in_flight_count > 0)) {
                (void)flush_io_shard(sh);
                drain_cqes_move(sh);
                all_armed = ensure_ctrl_polls_armed(sh);
            }
            if (sh->pending_uffd || sh->pending_cmd || sh->pending_hint || sh->pending_timeout ||
                sh->queues[Q_INSTALL].count > 0 || shard_has_hints(sh)) {
                /* Work arrived while arming polls; skip sleep! */
            } else if (!all_armed) {
                /* SQ still transiently full; wait on ring CQEs up to 100 us instead of blind sleep! */
                (void)io_engine_wait_cqes_timeout(sh->io, 1u, 100u);
                drain_cqes_move(sh);
                if (!sh->uffd_poll_armed) sh->pending_uffd = 1;
            } else {
                atomic_store_explicit(&sh->sleeping, 1, memory_order_seq_cst);
                if (shard_has_hints(sh)) {
                    atomic_store_explicit(&sh->sleeping, 0, memory_order_relaxed);
                    sh->pending_hint = 1;
                } else {
                    int wrc = io_engine_wait_cqes(sh->io, 1);
                    atomic_store_explicit(&sh->sleeping, 0, memory_order_relaxed);
                    if (wrc < 0) {
                        if (wrc == -EINTR) continue;
                        if (wrc == -ENOMEM || wrc == -EAGAIN) {
                            struct pollfd pfds[4];
                            nfds_t nf = 0;
                            pfds[nf++] = (struct pollfd){.fd = io_engine_fd(sh->io), .events = POLLIN};
                            pfds[nf++] = (struct pollfd){.fd = sh->cmd_efd, .events = POLLIN};
                            pfds[nf++] = (struct pollfd){.fd = sh->uffd_a, .events = POLLIN};
                            if (sh->hint_efd >= 0) pfds[nf++] = (struct pollfd){.fd = sh->hint_efd, .events = POLLIN};
                            int prc = poll(pfds, nf, 1);
                            if (prc > 0) {
                                if (pfds[1].revents & POLLIN) sh->pending_cmd = 1;
                                if (pfds[2].revents & POLLIN) sh->pending_uffd = 1;
                                if (nf == 4 && (pfds[3].revents & POLLIN)) sh->pending_hint = 1;
                            } else if (prc < 0 && errno != EINTR) {
                                sched_yield();
                            }
                            continue;
                        }
                        pthread_mutex_lock(&sh->ctrl_mu);
                        sh->mgr_dead = 1; sh->cmd_rc = wrc; sh->cmd_done = 1;
                        pthread_cond_broadcast(&sh->ctrl_cv);
                        pthread_mutex_unlock(&sh->ctrl_mu);
                        break;
                    }
                    drain_cqes_move(sh);
                }
            }
        }

        int do_timeout = sh->pending_timeout;
        int do_uffd = sh->pending_uffd;
        int do_hint = sh->pending_hint;
        int do_cmd = sh->pending_cmd;
        sh->pending_timeout = sh->pending_uffd = sh->pending_hint = sh->pending_cmd = 0;

        if (do_timeout) {
            (void)ensure_ctrl_polls_armed(sh);
        }

        process_ready_installs_move(sh);
        if (do_uffd) {
            hot_prev = 1;
            if (handle_uffd_events_move(sh)) sh->pending_uffd = 1;
            process_ready_installs_move(sh);
        }
        if (do_hint || shard_has_hints(sh)) {
            hot_prev = 1;
            if (do_hint && sh->hint_efd >= 0) {
                uint64_t v = 0; ssize_t ig = read(sh->hint_efd, &v, sizeof(v)); (void)ig;
            }
            drain_hints_move(sh);
        }
        drain_cqes_move(sh);
        process_ready_installs_move(sh);
        proactive_evict_move(sh);
        shard_check_invariants(sh);

        if (do_cmd || do_timeout) {
            if (do_cmd) {
                uint64_t v = 0; ssize_t ig = read(sh->cmd_efd, &v, sizeof(v)); (void)ig;
            }
            pthread_mutex_lock(&sh->ctrl_mu);
            mgr_cmd_t op = (!sh->cmd_done) ? sh->cmd_op : CMD_NONE;
            tier_arena_stats_t *out = sh->cmd_stats_out;
            pthread_mutex_unlock(&sh->ctrl_mu);
            if (op == CMD_NONE) continue;

            int cmd_res = 0;
            if (op == CMD_EVICT_ALL) {
                cmd_res = evict_everything_move(sh);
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
            } else if (op == CMD_STOP) {
                if (sh->persist_on_stop) {
                    cmd_res = evict_everything_move(sh);
                    int s_rc = io_engine_sync(sh->io);
                    if (cmd_res == 0) cmd_res = s_rc;
                } else {
                    cmd_res = drain_all_inflight_move(sh, 0);
                    if (sh->queues[Q_RESCUE].count > 0) {
                        drain_rescue_queue_move(sh, /*allow_l15=*/0, UINT32_MAX);
                    }
                    if ((sh->queues[Q_RESCUE].count > 0 || sh->rescue_heap_count > 0 ||
                         sh->sticky_data_loss != 0) && cmd_res == 0) {
                        cmd_res = -EIO;
                    }
                }
            }
            shard_check_invariants(sh);

            pthread_mutex_lock(&sh->ctrl_mu);
            sh->cmd_rc = cmd_res; sh->cmd_done = 1;
            if (op == CMD_STOP) sh->mgr_dead = 1;
            pthread_cond_broadcast(&sh->ctrl_cv);
            pthread_mutex_unlock(&sh->ctrl_mu);
            if (op == CMD_STOP) break;
        }
    }
    return NULL;
}

/* ============================================================================
 * WAVE 1A LEGACY ENGINE: UFFDIO_COPY + WP + PG_CLEANING (selectable fallback)
 * ============================================================================ */

static inline int copy_read_buf_alloc(tier_shard_t *sh) {
    if (sh->read_slots_used >= sh->read_slot_cap) return -1;
    int s = io_engine_alloc_buf(sh->io);
    if (s >= 0) sh->read_slots_used++;
    return s;
}
static inline void copy_read_buf_free(tier_shard_t *sh, int s) {
    if (s < 0) return;
    io_engine_free_buf(sh->io, s);
    if (sh->read_slots_used > 0) sh->read_slots_used--;
}

static void drop_oldest_staged_copy(tier_shard_t *sh) {
    if (sh->queues[Q_STAGED].head < 0) return;
    uint64_t lp = (uint64_t)sh->queues[Q_STAGED].head;
    page_meta_t *m = &sh->meta[lp];
    q_remove(sh, lp);
    if (m->state == PG_STAGED_READY) {
        copy_read_buf_free(sh, m->rd_slot);
        m->rd_slot = -1; m->state = PG_ON_SSD;
        m->flags &= (uint16_t)~(FL_IS_SENTINEL | FL_DEMAND_WAITER | FL_DEMAND_WRITE);
        sh->stats.prefetches_dropped++;
        predictor_feedback_tid(sh->pred, m->last_tid, 0);
    }
}

static int copy_alloc_buf_guaranteed(tier_shard_t *sh) {
    int errs = 0;
    for (;;) {
        int s = copy_read_buf_alloc(sh);
        if (s >= 0) return s;
        if (sh->queues[Q_STAGED].count > 0) { drop_oldest_staged_copy(sh); continue; }
        if (sh->queues[Q_INSTALL].count > 0) { process_ready_installs_copy(sh); continue; }
        int rc = flush_io_shard(sh);
        drain_cqes_copy(sh);
        if (sh->queues[Q_STAGED].count > 0 || sh->queues[Q_INSTALL].count > 0) continue;
        if ((s = copy_read_buf_alloc(sh)) >= 0) return s;
        if ((rc < 0 && rc != -EAGAIN && rc != -EBUSY) ||
            (sh->fetching_count == 0 && sh->wb_in_flight_count == 0)) {
            if (++errs >= 4) return -1;
        }
        (void)wait_and_drain_io(sh, 5);
    }
}

static int start_writeback_copy(tier_shard_t *sh, uint64_t lp, int for_evict) {
    page_meta_t *m = &sh->meta[lp];
    if (m->state != PG_RESIDENT_DIRTY || (m->flags & FL_WB_IN_FLIGHT)) return 0;
    int wb_slot = io_engine_alloc_buf(sh->io);
    if (wb_slot < 0 && sh->queues[Q_STAGED].count > 0) {
        drop_oldest_staged_copy(sh);
        wb_slot = io_engine_alloc_buf(sh->io);
    }
    if (wb_slot < 0) return -EAGAIN;
    int rc = uffd_wp_page(sh, lp, 1);
    /* M1 (Linux 7.0 UFFDIO_WRITEPROTECT returns 0 on pte_none holes): detach whole-folio hole
     * cleanly back to PG_ON_SSD instead of snapshotting 64 KiB of zeros over committed SSD data! */
    if ((rc == 0 || rc == -ENOENT) && range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
        io_engine_free_buf(sh->io, wb_slot);
        q_remove(sh, lp);
        sh->resident_pages--;
        m->flags &= (uint16_t)~(FL_WP_STUCK | FL_WP_PROBE | FL_GHOST_MAPPED | FL_KNOWN_DIRTY);
        m->state = PG_ON_SSD;
        sh->stats.evictions_clean++;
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

static int evict_clean_one_copy(tier_shard_t *sh, queue_id_t qid, uint64_t prot) {
    for (uint64_t t = sh->queues[qid].count; t > 0 && sh->queues[qid].count > 0; t--) {
        int64_t v = pick_victim(sh, qid, prot, 0);
        if (v < 0) return 0;
        uint64_t lp = (uint64_t)v;
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            q_remove(sh, lp);
            if (sh->meta[lp].flags & FL_WP_PROBE) {
                wp_probe_update(sh, sh->meta[lp].last_tid, 0);
                predictor_note_hit(sh->pred, sh->meta[lp].last_tid, local_to_global(sh, lp), 0);
            }
            sh->meta[lp].state = PG_ON_SSD;
            sh->meta[lp].flags &= (uint16_t)~(FL_WP_PROBE | FL_GHOST_MAPPED);
            sh->resident_pages--;
            sh->stats.evictions_clean++;
            return 1;
        }
        /* DS-Arena R4 / C1: partial/unverified unmap -> verify WP before FL_GHOST_MAPPED! */
        int grc = enter_ghost_wp_verified(sh, lp, 0);
        if (grc == 0) {
            q_remove(sh, lp);
            if (sh->meta[lp].flags & FL_WP_PROBE) {
                wp_probe_update(sh, sh->meta[lp].last_tid, 0);
                predictor_note_hit(sh->pred, sh->meta[lp].last_tid, local_to_global(sh, lp), 0);
            }
            sh->meta[lp].state = PG_ON_SSD;
            sh->meta[lp].flags &= (uint16_t)~(FL_WP_PROBE | FL_GHOST_MAPPED);
            sh->resident_pages--;
            sh->stats.evictions_clean++;
            return 1;
        }
        q_remove(sh, lp);
        if (grc < 0) {
            sh->meta[lp].state = PG_RESIDENT_DIRTY;
            q_push(sh, Q_DIRTY, lp);
        } else {
            q_push(sh, qid, lp);
        }
    }
    return 0;
}

static void proactive_clean_copy(tier_shard_t *sh) {
    uint64_t gcap = sh->l1_budget_pages / 2u;
    while (sh->queues[Q_CLEAN_GUARD].count > gcap && sh->queues[Q_CLEAN_GUARD].head >= 0) {
        uint64_t lp = (uint64_t)sh->queues[Q_CLEAN_GUARD].head;
        q_remove(sh, lp); q_push(sh, Q_CLEAN_OLD, lp);
    }
    uint64_t warm_wm = (sh->l1_budget_pages * 75u) / 100u;
    uint64_t c_floor = (sh->l1_budget_pages * 12u) / 100u;
    if (c_floor < 4u) c_floor = 4u;
    uint64_t pf_guard = (uint64_t)sh->max_prefetch_depth * 2u;
    if (sh->resident_pages < warm_wm || sh->queues[Q_CLEAN_OLD].count >= c_floor) return;
    if ((sh->fetching_count > 0 || sh->queues[Q_INSTALL].count > 0) &&
        sh->queues[Q_CLEAN_OLD].count > 0) {
        return;
    }
    uint32_t wb_cap = active_bg_wb_cap(sh);
    int kicked = 0;
    while (kicked < 4 && sh->queues[Q_DIRTY].count > pf_guard &&
           sh->wb_in_flight_count < wb_cap &&
           (sh->queues[Q_CLEAN_OLD].count + sh->queues[Q_CLEANING].count) < c_floor) {
        int64_t v = pick_victim(sh, Q_DIRTY, UINT64_MAX, 1);
        if (v < 0 || start_writeback_copy(sh, (uint64_t)v, 0) != 1) break;
        kicked++;
    }
    if (kicked > 0) (void)flush_io_shard(sh);
}

static void enforce_budget_copy(tier_shard_t *sh, uint64_t target_max, uint64_t prot) {
    uint64_t errs_before = sh->stats.io_errors;
    uint32_t err_retries = 0;
    while (sh->resident_pages > target_max) {
        uint64_t res_before = sh->resident_pages, wb_before = sh->wb_in_flight_count;
        if (sh->queues[Q_CLEAN_OLD].count > 0 && evict_clean_one_copy(sh, Q_CLEAN_OLD, prot)) continue;
        if (target_max == 0 && sh->queues[Q_CLEAN_GUARD].count > 0 &&
            evict_clean_one_copy(sh, Q_CLEAN_GUARD, prot)) continue;

        int promoted = 0, kicked = 0, saw_busy = 0;
        for (int32_t c = sh->queues[Q_CLEANING].head; c >= 0; ) {
            uint64_t lp = (uint64_t)c; c = sh->meta[lp].q_next;
            if (lp == prot) continue;
            q_remove(sh, lp); sh->meta[lp].state = PG_EVICTING_DIRTY; promoted++;
        }
        for (uint64_t ds = sh->queues[Q_DIRTY].count; ds > 0 && sh->queues[Q_DIRTY].count > 0; ds--) {
            int64_t v = pick_victim(sh, Q_DIRTY, prot, 1);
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
        if (sh->queues[Q_CLEAN_OLD].count == 0 && sh->queues[Q_DIRTY].count == 0 &&
            sh->wb_in_flight_count == 0 && sh->queues[Q_CLEAN_GUARD].count > 0 &&
            evict_clean_one_copy(sh, Q_CLEAN_GUARD, prot)) continue;

        int fl_rc = flush_io_shard(sh);
        drain_cqes_copy(sh);
        if (sh->resident_pages <= target_max) break;
        if (sh->resident_pages < res_before || sh->wb_in_flight_count < wb_before) continue;
        if ((sh->stats.io_errors > errs_before || (fl_rc < 0 && fl_rc != -EAGAIN && fl_rc != -EBUSY)) &&
            ++err_retries >= 4u) break;
        if (sh->wb_in_flight_count > 0 || promoted > 0 || kicked > 0) (void)wait_and_drain_io(sh, 5);
        else if (saw_busy && sh->queues[Q_STAGED].count > 0) drop_oldest_staged_copy(sh);
        else if (saw_busy && sh->fetching_count > 0) (void)wait_and_drain_io(sh, 5);
        else break;
    }
}

static void install_page_copy(tier_shard_t *sh, uint64_t lp, int from_prefetch) {
    page_meta_t *m = &sh->meta[lp];
    int slot = m->rd_slot, had_w = (m->flags & FL_DEMAND_WAITER) != 0;
    int want_dirty = (m->flags & FL_DEMAND_WRITE) != 0;
    uint32_t tid = m->last_tid;

    enforce_budget_copy(sh, sh->l1_budget_pages - 1u, lp);
    if (sh->resident_pages >= sh->l1_budget_pages) {
        copy_read_buf_free(sh, slot); m->rd_slot = -1; m->state = PG_ON_SSD;
        m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
        sh->stats.capacity_refusals++;
        if (had_w) (void)uffd_wake_page(sh, lp);
        return;
    }
    if (m->flags & FL_GHOST_MAPPED) {
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        }
    }
    int is_probe = 0;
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
    copy_read_buf_free(sh, slot);
    m->rd_slot = -1;
    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE | FL_WP_PROBE);
    if (rc == 0) {
        m->flags &= (uint16_t)~FL_GHOST_MAPPED;
        if (want_dirty) { m->state = PG_RESIDENT_DIRTY; q_push(sh, Q_DIRTY, lp); }
        else { m->state = PG_RESIDENT_CLEAN; if (is_probe) m->flags |= FL_WP_PROBE; q_push(sh, from_prefetch ? Q_CLEAN_OLD : Q_CLEAN_GUARD, lp); }
        if (++sh->resident_pages > sh->stats.peak_resident_pages) sh->stats.peak_resident_pages = sh->resident_pages;
        if (had_w) (void)uffd_wake_page(sh, lp);
    } else if (rc == 1) {
        if (m->state < PG_RESIDENT_CLEAN) {
            int ua = unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh);
            int grc = (ua == 0) ? 0 : enter_ghost_wp_verified(sh, lp, 0);
            if (grc == 0) {
                m->state = PG_ON_SSD;
            } else if (grc > 0) {
                /* M3 / C1: WP-verified ghost page tracked under budget! */
                m->state = PG_RESIDENT_CLEAN;
                q_push(sh, Q_CLEAN_OLD, lp);
                if (++sh->resident_pages > sh->stats.peak_resident_pages)
                    sh->stats.peak_resident_pages = sh->resident_pages;
            } else {
                /* C1 fail-closed: both unmap and WP failed; keep resident dirty + sticky_data_loss. */
                m->state = PG_RESIDENT_DIRTY;
                q_push(sh, Q_DIRTY, lp);
                if (++sh->resident_pages > sh->stats.peak_resident_pages)
                    sh->stats.peak_resident_pages = sh->resident_pages;
            }
        }
        (void)uffd_wake_page(sh, lp);
    } else {
        sh->stats.io_errors++;
        if (unmap_failed) {
            /* M3 / C1: Partial copy rollback madvise failed; arm WP before FL_GHOST_MAPPED! */
            int grc = enter_ghost_wp_verified(sh, lp, 0);
            if (grc == 0) {
                m->state = PG_ON_SSD;
            } else if (grc > 0) {
                m->state = PG_RESIDENT_CLEAN;
                q_push(sh, Q_CLEAN_OLD, lp);
                if (++sh->resident_pages > sh->stats.peak_resident_pages)
                    sh->stats.peak_resident_pages = sh->resident_pages;
            } else {
                m->state = PG_RESIDENT_DIRTY;
                q_push(sh, Q_DIRTY, lp);
                if (++sh->resident_pages > sh->stats.peak_resident_pages)
                    sh->stats.peak_resident_pages = sh->resident_pages;
            }
        } else {
            m->state = PG_ON_SSD;
        }
        if (had_w) (void)uffd_wake_page(sh, lp);
    }
}

static void process_ready_installs_copy(tier_shard_t *sh) {
    while (sh->queues[Q_INSTALL].head >= 0) {
        uint64_t lp = (uint64_t)sh->queues[Q_INSTALL].head;
        page_meta_t *m = &sh->meta[lp];
        q_remove(sh, lp);
        if (m->state == PG_STAGED_READY && m->rd_slot >= 0)
            install_page_copy(sh, lp, !(m->flags & FL_DEMAND_WAITER));
    }
}

static void launch_prefetch_wave_copy(tier_shard_t *sh, uint32_t tid, uint64_t trig_gp,
                                      const uint64_t *cands_g, size_t n_cands) {
    uint64_t to_fetch[MAX_PREFETCH_CAP], prev_for[MAX_PREFETCH_CAP], prev_g = trig_gp;
    size_t m_cnt = 0;
    for (size_t i = 0; i < n_cands && m_cnt < MAX_PREFETCH_CAP; i++) {
        uint64_t g = cands_g[i];
        uint64_t lp = 0;
        if (global_to_local(sh, g, &lp) &&
            sh->meta[lp].state == PG_ON_SSD && !(sh->meta[lp].flags & FL_WB_IN_FLIGHT)) {
            to_fetch[m_cnt] = lp; prev_for[m_cnt++] = prev_g;
        }
        prev_g = g;
    }
    if (m_cnt == 0) return;
    ssize_t sent = is_pred_policy(sh->policy)
                       ? (m_cnt >= 3u ? (ssize_t)((m_cnt * 2u) / 3u) : (m_cnt >= 2u ? 1 : 0)) : -1;
    int sub = 0;
    for (size_t i = 0; i < m_cnt; i++) {
        uint64_t lp = to_fetch[i];
        page_meta_t *pm = &sh->meta[lp];
        if (pm->state != PG_ON_SSD || (pm->flags & FL_WB_IN_FLIGHT)) continue;
        if (sh->read_slots_used >= sh->max_staged_limit) {
            if (sh->queues[Q_STAGED].count > 0) drop_oldest_staged_copy(sh);
            else break;
        }
        int slot = copy_read_buf_alloc(sh);
        if (slot < 0) break;
        io_engine_set_next_prio(sh->io, IO_PRIO_PREFETCH);
        if (io_engine_submit_read(sh->io, local_to_global(sh, lp), slot, lp) != 0) { copy_read_buf_free(sh, slot); break; }
        pm->state = PG_FETCHING; pm->rd_slot = slot; pm->last_tid = tid; pm->pred_prev = prev_for[i];
        pm->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
        if ((ssize_t)i == sent) pm->flags |= FL_IS_SENTINEL;
        sh->fetching_count++; sh->stats.prefetches_issued++; sub++;
    }
    if (sub > 0) (void)flush_io_shard(sh);
}

static void advance_sentinel_copy(tier_shard_t *sh, uint32_t tid, uint64_t lp, uint64_t prev_gp, int is_w) {
    uint64_t g_pg = local_to_global(sh, lp);
    uint64_t preds[MAX_PREFETCH_CAP];
    predictor_feedback_tid(sh->pred, tid, 1);
    size_t n = predictor_advance_sentinel_tid(sh->pred, tid, g_pg, prev_gp, is_w, preds, sh->max_prefetch_depth);
    launch_prefetch_wave_copy(sh, tid, g_pg, preds, n);
}

static void handle_missing_copy(tier_shard_t *sh, uint64_t lp, uint32_t tid, int is_w) {
    page_meta_t *m = &sh->meta[lp];
    uint64_t g_pg = local_to_global(sh, lp);
    for (int redispatch = 0; redispatch < 4; redispatch++) {
        if (m->state == PG_STAGED_READY) {
            int was_s = (m->q_id == Q_STAGED); uint64_t prev = m->pred_prev;
            q_remove(sh, lp); m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0)); m->last_tid = tid;
            if (was_s) sh->stats.sentinel_hits++; else sh->stats.prefetch_coalesced_hits++;
            install_page_copy(sh, lp, 0);
            if (was_s) advance_sentinel_copy(sh, tid, lp, prev, is_w);
            return;
        }
        if (m->state == PG_FETCHING) {
            int first = !(m->flags & FL_DEMAND_WAITER);
            m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0)); m->last_tid = tid;
            sh->stats.prefetch_coalesced_hits++;
            if (first && (m->flags & FL_IS_SENTINEL)) {
                m->flags &= (uint16_t)~FL_IS_SENTINEL;
                advance_sentinel_copy(sh, tid, lp, m->pred_prev, is_w);
            }
            return;
        }
        if (m->state >= PG_RESIDENT_CLEAN) {
            if (m->flags & FL_GHOST_MAPPED) {
                if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    m->flags &= (uint16_t)~FL_GHOST_MAPPED;
                    m->state = PG_ON_SSD;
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
                /* M1 (2A) & M5: Whole-folio hole across ANY resident state. Only detach immediately
                 * when no writeback CQE is in flight; otherwise convert to PG_EVICTING_DIRTY and
                 * let drain_cqes_copy() detach cleanly and wake this waiter when the CQE completes! */
                if (!(m->flags & FL_WB_IN_FLIGHT)) {
                    q_remove(sh, lp);
                    sh->resident_pages--;
                    m->flags &= (uint16_t)~(FL_WP_STUCK | FL_WP_PROBE | FL_GHOST_MAPPED | FL_KNOWN_DIRTY);
                    m->state = PG_ON_SSD;
                    continue;
                }
                q_remove(sh, lp);
                m->state = PG_EVICTING_DIRTY;
                m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
                m->last_tid = tid;
                return;
            }
            /* DS-Arena Major 2 / M-1 / A2 / BUG-arch-2: Partial 4 KiB hole in resident COPY folio ->
             * zero-fill ONLY pte_none subpages (preserving present & swapped siblings). Promote
             * PG_RESIDENT_CLEAN, PG_CLEANING, and PG_EVICTING_DIRTY to PG_RESIDENT_DIRTY so
             * observed zeros persist across subsequent eviction and aren't resurrected by an
             * in-flight proactive writeback. */
            uint8_t *pg_ptr = (uint8_t *)page_addr_l(sh, lp);
            int promote_dirty = (m->state == PG_RESIDENT_CLEAN ||
                                 m->state == PG_CLEANING ||
                                 m->state == PG_EVICTING_DIRTY);
            int arm_wp = (!promote_dirty && m->state != PG_RESIDENT_DIRTY);
            uint64_t pm[256];
            int copy_err = 0, filled_any = 0;
            for (size_t off = 0; off < sh->page_size && !copy_err; ) {
                size_t chunk = sh->page_size - off;
                if (chunk > sizeof(pm) / sizeof(pm[0]) * 4096u) chunk = sizeof(pm) / sizeof(pm[0]) * 4096u;
                size_t n4k = chunk / 4096u;
                if (pagemap_read_mapped_range(sh, pg_ptr + off, chunk, pm, n4k) != 0) {
                    sh->stats.io_errors++;
                    sh->stats.capacity_refusals++;
                    copy_err = 1;
                    break;
                }
                for (size_t i = 0; i < n4k; i++) {
                    if ((pm[i] & PM_ENTRY_MAPPED) == 0) {
                        int uf = 0;
                        size_t sub_off = off + i * 4096u;
                        int crc = uffd_copy_range(sh->uffd_a, (uint64_t)(uintptr_t)(pg_ptr + sub_off),
                                                  (uint64_t)(uintptr_t)sh->parent->zero_buf,
                                                  4096u, arm_wp, sh, &uf);
                        if (crc < 0) {
                            sh->stats.io_errors++;
                            sh->stats.capacity_refusals++;
                            copy_err = 1;
                            break;
                        }
                        if (crc == 0) filled_any = 1;
                    }
                }
                off += chunk;
            }
            if (promote_dirty && filled_any) {
                if (m->state == PG_CLEANING || m->state == PG_EVICTING_DIRTY)
                    sh->stats.evictions_cancelled++;
                q_remove(sh, lp);
                m->state = PG_RESIDENT_DIRTY;
                m->flags &= (uint16_t)~FL_WP_PROBE;
                q_push(sh, Q_DIRTY, lp);
                if (uffd_wp_page(sh, lp, 0) != 0) {
                    sh->stats.io_errors++;
                    m->flags |= FL_WP_STUCK;
                }
            }
            if (copy_err) sched_yield();
            (void)uffd_wake_page(sh, lp);
            return;
        }
        int slot = copy_alloc_buf_guaranteed(sh);
        if (slot < 0) { sh->stats.capacity_refusals++; (void)uffd_wake_page(sh, lp); return; }
        if (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT)) {
            copy_read_buf_free(sh, slot);
            continue;
        }
        sh->stats.demand_missing_faults++;
        io_engine_set_next_prio(sh->io, IO_PRIO_DEMAND);
        int rc = io_engine_submit_read(sh->io, g_pg, slot, lp);
        for (int r = 0; (rc == -EAGAIN || rc == -EBUSY) &&
                        (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) && r < 8; r++) {
            (void)wait_and_drain_io(sh, 5);
            if (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT)) {
                copy_read_buf_free(sh, slot);
                rc = -EINTR;
                break;
            }
            io_engine_set_next_prio(sh->io, IO_PRIO_DEMAND);
            rc = io_engine_submit_read(sh->io, g_pg, slot, lp);
        }
        if (rc == -EINTR && (m->state != PG_ON_SSD || (m->flags & FL_WB_IN_FLIGHT))) continue;
        if (rc != 0) { copy_read_buf_free(sh, slot); sh->stats.io_errors++; (void)uffd_wake_page(sh, lp); return; }
        m->state = PG_FETCHING; m->rd_slot = slot; m->last_tid = tid;
        m->flags &= (uint16_t)~FL_IS_SENTINEL;
        m->flags |= (uint16_t)(FL_DEMAND_WAITER | (is_w ? FL_DEMAND_WRITE : 0));
        sh->fetching_count++; (void)flush_io_shard(sh);

        uint64_t preds[MAX_PREFETCH_CAP];
        size_t n = predictor_observe_tid(sh->pred, tid, g_pg, is_w, preds, sh->max_prefetch_depth);
        launch_prefetch_wave_copy(sh, tid, g_pg, preds, n);
        return;
    }
    (void)uffd_wake_page(sh, lp);
}

static void handle_wp_copy(tier_shard_t *sh, uint64_t lp, uint32_t tid) {
    page_meta_t *m = &sh->meta[lp];
    sh->stats.wp_faults++;
    predictor_note_hit(sh->pred, tid, local_to_global(sh, lp), 1);
    if (m->flags & FL_GHOST_MAPPED) {
        /* M3: Unmap partial ghost page so writer takes a clean missing fault instead of WP livelock! */
        if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
            if (m->state >= PG_RESIDENT_CLEAN) {
                q_remove(sh, lp);
                sh->resident_pages--;
            }
            m->flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_WP_STUCK | FL_WP_PROBE);
            m->state = PG_ON_SSD;
        } else {
            shard_backoff_wait_us(sh, 1000u);
        }
        (void)uffd_wake_page(sh, lp);
        return;
    }
    if (m->state >= PG_RESIDENT_CLEAN) {
        /* M1: On Linux 7.0 UFFDIO_WRITEPROTECT(0) returns 0 on pte_none holes -> check pagemap! */
        if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
            if (!(m->flags & FL_WB_IN_FLIGHT)) {
                q_remove(sh, lp);
                sh->resident_pages--;
                m->flags &= (uint16_t)~(FL_WP_STUCK | FL_WP_PROBE | FL_GHOST_MAPPED | FL_KNOWN_DIRTY);
                m->state = PG_ON_SSD;
                (void)uffd_wake_page(sh, lp);
            } else {
                q_remove(sh, lp);
                m->state = PG_EVICTING_DIRTY;
                m->flags |= (uint16_t)(FL_DEMAND_WAITER | FL_DEMAND_WRITE);
                m->last_tid = tid;
            }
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
        } else if (rc == -ENOENT) { (void)uffd_wake_page(sh, lp); }
        else { sh->stats.io_errors++; m->flags |= FL_WP_STUCK; shard_backoff_wait_us(sh, 1000u); (void)uffd_wake_page(sh, lp); }
        return;
    }
    /* M3: Non-resident state received WP fault (ghost page) -> unmap before waking writer! */
    (void)unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh);
    (void)uffd_wake_page(sh, lp);
}

static void handle_uffd_events_copy(tier_shard_t *sh) {
    struct uffd_msg msgs[32];
    uint64_t base_addr = (uint64_t)(uintptr_t)sh->arena_base;
    for (int batch = 0; batch < 4; batch++) {
        ssize_t n = read(sh->uffd_a, msgs, sizeof(msgs));
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
        size_t cnt = (size_t)n / sizeof(struct uffd_msg);
        for (size_t i = 0; i < cnt; i++) {
            if (msgs[i].event != UFFD_EVENT_PAGEFAULT) continue;
            uint64_t addr = msgs[i].arg.pagefault.address;
            if (addr < base_addr || addr >= base_addr + sh->total_bytes) continue;
            uint64_t lp = 0;
            if (!global_to_local(sh, (addr - base_addr) / sh->page_size, &lp)) continue;
            uint32_t tid = msgs[i].arg.pagefault.feat.ptid;
            if (msgs[i].arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WP) handle_wp_copy(sh, lp, tid);
            else handle_missing_copy(sh, lp, tid, (msgs[i].arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WRITE) != 0);
        }
        if (cnt < 32u) break;
    }
}

static void drain_cqes_copy(tier_shard_t *sh) {
    uint64_t tag = 0; int32_t res = 0;
    while (io_engine_poll_cqe(sh->io, &tag, &res)) {
        uint64_t lp = tag & TAG_LP_MASK;
        if (lp >= sh->num_pages) continue;
        page_meta_t *m = &sh->meta[lp];
        int ok = (res >= 0 && (size_t)res == sh->page_size);
        if (tag & TAG_WRITE_BIT) {
            sh->stats.ssd_writes++;
            if (m->wb_slot >= 0) { io_engine_free_buf(sh->io, m->wb_slot); m->wb_slot = -1; }
            int had_w = (m->flags & FL_DEMAND_WAITER) != 0;
            m->flags &= (uint16_t)~(FL_WB_IN_FLIGHT | FL_DEMAND_WAITER | FL_DEMAND_WRITE);
            if (sh->wb_in_flight_count > 0) sh->wb_in_flight_count--;
            if (!ok) {
                sh->stats.io_errors++;
                if (m->state == PG_EVICTING_DIRTY || m->state == PG_CLEANING) {
                    if (range_any_mapped(sh, page_addr_l(sh, lp), sh->page_size) == 0) {
                        q_remove(sh, lp);
                        sh->resident_pages--;
                        m->flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_WP_STUCK | FL_WP_PROBE);
                        m->state = PG_ON_SSD;
                    } else {
                        q_remove(sh, lp); m->state = PG_RESIDENT_DIRTY; q_push(sh, Q_DIRTY, lp);
                        if (uffd_wp_page(sh, lp, 0) != 0) { sh->stats.io_errors++; m->flags |= FL_WP_STUCK; }
                    }
                }
            } else if (m->state == PG_CLEANING) {
                q_remove(sh, lp); m->state = PG_RESIDENT_CLEAN; q_push(sh, Q_CLEAN_OLD, lp);
            } else if (m->state == PG_EVICTING_DIRTY) {
                if (unmap_range_verified(page_addr_l(sh, lp), sh->page_size, sh) == 0) {
                    m->state = PG_ON_SSD;
                    m->flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_WP_STUCK | FL_WP_PROBE);
                    sh->resident_pages--;
                    sh->stats.evictions_dirty++;
                } else {
                    int grc = enter_ghost_wp_verified(sh, lp, 0);
                    if (grc == 0) {
                        m->state = PG_ON_SSD;
                        m->flags &= (uint16_t)~(FL_GHOST_MAPPED | FL_WP_STUCK | FL_WP_PROBE);
                        sh->resident_pages--;
                        sh->stats.evictions_dirty++;
                    } else if (grc > 0) {
                        m->state = PG_RESIDENT_CLEAN;
                        q_push(sh, Q_CLEAN_OLD, lp);
                    } else {
                        m->state = PG_RESIDENT_DIRTY;
                        q_push(sh, Q_DIRTY, lp);
                    }
                }
            }
            if (had_w) (void)uffd_wake_page(sh, lp);
        } else {
            sh->stats.ssd_reads++;
            if (sh->fetching_count > 0) sh->fetching_count--;
            if (!ok || m->state != PG_FETCHING) {
                if (!ok) sh->stats.io_errors++;
                copy_read_buf_free(sh, m->rd_slot); m->rd_slot = -1;
                if (m->state == PG_FETCHING) {
                    m->state = PG_ON_SSD;
                    m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
                    (void)uffd_wake_page(sh, lp);
                }
                continue;
            }
            m->state = PG_STAGED_READY;
            if ((m->flags & FL_DEMAND_WAITER) || !(m->flags & FL_IS_SENTINEL)) q_push(sh, Q_INSTALL, lp);
            else {
                q_push(sh, Q_STAGED, lp);
                if (sh->queues[Q_STAGED].count > sh->max_staged_limit) drop_oldest_staged_copy(sh);
            }
        }
    }
}

static int drain_all_inflight_copy(tier_shard_t *sh, int install_waiters) {
    int errs = 0;
    while (sh->fetching_count > 0 || sh->wb_in_flight_count > 0 || sh->queues[Q_INSTALL].count > 0) {
        int rc = flush_io_shard(sh);
        drain_cqes_copy(sh);
        while (sh->queues[Q_INSTALL].head >= 0) {
            uint64_t lp = (uint64_t)sh->queues[Q_INSTALL].head;
            page_meta_t *m = &sh->meta[lp];
            q_remove(sh, lp);
            if (m->state != PG_STAGED_READY) continue;
            if (install_waiters && (m->flags & FL_DEMAND_WAITER)) install_page_copy(sh, lp, 0);
            else {
                int w = (m->flags & FL_DEMAND_WAITER) != 0;
                copy_read_buf_free(sh, m->rd_slot); m->rd_slot = -1; m->state = PG_ON_SSD;
                m->flags &= (uint16_t)~(FL_DEMAND_WAITER | FL_IS_SENTINEL | FL_DEMAND_WRITE);
                if (w) (void)uffd_wake_page(sh, lp);
            }
        }
        if (sh->fetching_count > 0 || sh->wb_in_flight_count > 0) {
            if (rc < 0 && rc != -EAGAIN && rc != -EBUSY && ++errs >= 4) return rc;
            (void)wait_and_drain_io(sh, 5);
        }
    }
    while (sh->queues[Q_STAGED].count > 0) drop_oldest_staged_copy(sh);
    return 0;
}

static int evict_everything_copy(tier_shard_t *sh) {
    int rc = 0;
    /* M4: Bounded convergence passes so transient writeback failures re-queued to Q_DIRTY converge cleanly. */
    for (int pass = 0; pass < 16; pass++) {
        int drc = drain_all_inflight_copy(sh, 1);
        if (drc != 0 && rc == 0) rc = drc;
        if (sh->resident_pages > 0) {
            enforce_budget_copy(sh, 0, UINT64_MAX);
        }
        uint32_t wait_stalls = 0;
        while (sh->wb_in_flight_count > 0 || sh->fetching_count > 0 ||
               sh->queues[Q_INSTALL].count > 0) {
            uint64_t errs_prev = sh->stats.io_errors;
            int wrc = wait_and_drain_io(sh, 5);
            if (sh->queues[Q_INSTALL].count > 0) (void)drain_all_inflight_copy(sh, 0);
            if ((wrc < 0 || sh->stats.io_errors > errs_prev) && ++wait_stalls >= 4u) break;
        }
        if (sh->resident_pages == 0 && sh->wb_in_flight_count == 0 &&
            sh->fetching_count == 0 && sh->queues[Q_INSTALL].count == 0) {
            break;
        }
    }
    if (sh->sticky_data_loss != 0 || sh->resident_pages > 0 ||
        sh->wb_in_flight_count > 0 || sh->fetching_count > 0 ||
        sh->queues[Q_INSTALL].count > 0) {
        return (rc != 0) ? rc : -EIO;
    }
    return rc;
}

static void *manager_loop_copy(void *arg) {
    tier_shard_t *sh = (tier_shard_t *)arg;
    block_async_signals();
    struct pollfd pfds[3] = {
        {.fd = sh->uffd_a, .events = POLLIN},
        {.fd = io_engine_fd(sh->io), .events = POLLIN},
        {.fd = sh->cmd_efd, .events = POLLIN},
    };
    for (;;) {
        int rc = poll(pfds, 3, 50);
        if (rc < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOMEM || errno == EAGAIN) {
                int wrc = io_engine_wait_cqes_timeout(sh->io, 1u, 1000u);
                if (wrc < 0 && wrc != -ETIME && wrc != -EINTR) sched_yield();
                continue;
            }
            pthread_mutex_lock(&sh->ctrl_mu);
            sh->mgr_dead = 1; sh->cmd_rc = -errno; sh->cmd_done = 1;
            pthread_cond_broadcast(&sh->ctrl_cv);
            pthread_mutex_unlock(&sh->ctrl_mu);
            break;
        }
        if (pfds[1].revents & POLLIN) { drain_cqes_copy(sh); process_ready_installs_copy(sh); }
        if (pfds[0].revents & POLLIN) { handle_uffd_events_copy(sh); process_ready_installs_copy(sh); }
        drain_cqes_copy(sh);
        process_ready_installs_copy(sh);
        proactive_clean_copy(sh);
        shard_check_invariants(sh);

        if ((pfds[2].revents & POLLIN) || rc == 0) {
            if (pfds[2].revents & POLLIN) {
                uint64_t v = 0; ssize_t ig = read(sh->cmd_efd, &v, sizeof(v)); (void)ig;
            }
            pthread_mutex_lock(&sh->ctrl_mu);
            mgr_cmd_t op = (!sh->cmd_done) ? sh->cmd_op : CMD_NONE;
            tier_arena_stats_t *out = sh->cmd_stats_out;
            pthread_mutex_unlock(&sh->ctrl_mu);
            if (op == CMD_NONE) continue;

            int cmd_res = 0;
            if (op == CMD_EVICT_ALL) {
                cmd_res = evict_everything_copy(sh);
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
                out->uffd_user_mode_only = sh->uffd_user_mode_only;
                predictor_get_stats(sh->pred, &out->pred_stats);
            } else if (op == CMD_STOP) {
                if (sh->persist_on_stop) {
                    cmd_res = evict_everything_copy(sh);
                    int s_rc = io_engine_sync(sh->io);
                    if (cmd_res == 0) cmd_res = s_rc;
                } else cmd_res = drain_all_inflight_copy(sh, 0);
            }
            shard_check_invariants(sh);

            pthread_mutex_lock(&sh->ctrl_mu);
            sh->cmd_rc = cmd_res; sh->cmd_done = 1;
            if (op == CMD_STOP) sh->mgr_dead = 1;
            pthread_cond_broadcast(&sh->ctrl_cv);
            pthread_mutex_unlock(&sh->ctrl_mu);
            if (op == CMD_STOP) break;
        }
    }
    return NULL;
}

/* ============================================================================
 * Per-Shard Control RPC & Lifecycle
 * ============================================================================ */

static int send_shard_cmd(tier_shard_t *sh, mgr_cmd_t op, tier_arena_stats_t *out) {
    pthread_mutex_lock(&sh->ctrl_mu);
    while (sh->cmd_op != CMD_NONE && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    if (!sh->mgr_started || sh->mgr_dead) { pthread_mutex_unlock(&sh->ctrl_mu); return -ESHUTDOWN; }
    sh->cmd_op = op; sh->cmd_done = 0; sh->cmd_stats_out = out;
    uint64_t one = 1;
    for (int t = 0; t < 8; t++) {
        ssize_t w = write(sh->cmd_efd, &one, sizeof(one));
        if (w == (ssize_t)sizeof(one) || (w < 0 && errno != EINTR)) break;
    }
    while (!sh->cmd_done && !sh->mgr_dead) pthread_cond_wait(&sh->ctrl_cv, &sh->ctrl_mu);
    int rc = (!sh->cmd_done && sh->mgr_dead) ? -EIO : sh->cmd_rc;
    sh->cmd_op = CMD_NONE; sh->cmd_stats_out = NULL;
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
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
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
    if (sh->uffd_a >= 0 && sh->arena_base) {
        if (sh->num_shards <= 1u) {
            struct uffdio_range r = {.start = (uint64_t)(uintptr_t)sh->arena_base, .len = sh->total_bytes};
            ioctl(sh->uffd_a, UFFDIO_UNREGISTER, &r);
        } else {
            uint64_t sp = sh->stripe_pages;
            uint64_t total_st = (sh->global_num_pages + sp - 1u) / sp;
            for (uint64_t st = sh->shard_id; st < total_st; st += sh->num_shards) {
                uint64_t pg0 = st * sp;
                uint64_t cnt = (sh->global_num_pages - pg0 < sp) ? (sh->global_num_pages - pg0) : sp;
                struct uffdio_range r = {.start = (uint64_t)(uintptr_t)page_addr_g(sh, pg0), .len = cnt * sh->page_size};
                ioctl(sh->uffd_a, UFFDIO_UNREGISTER, &r);
            }
        }
    }
    if (sh->uffd_e >= 0 && sh->iobuf) {
        struct uffdio_range r = {.start = (uint64_t)(uintptr_t)sh->iobuf, .len = (size_t)sh->pool_size * sh->page_size};
        ioctl(sh->uffd_e, UFFDIO_UNREGISTER, &r);
    }
    if (sh->uffd_a >= 0) close(sh->uffd_a);
    if (sh->uffd_e >= 0) close(sh->uffd_e);
    if (sh->cmd_efd >= 0) close(sh->cmd_efd);
    if (sh->hint_efd >= 0) close(sh->hint_efd);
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
    free(sh);
}

static uint64_t count_shard_pages(uint64_t global_num_pages, uint64_t sp, uint32_t K, uint32_t sid) {
    if (K <= 1u) return global_num_pages;
    uint64_t total_st = (global_num_pages + sp - 1u) / sp;
    uint64_t cnt = 0;
    for (uint64_t st = sid; st < total_st; st += K) {
        uint64_t pg0 = st * sp;
        cnt += (global_num_pages - pg0 < sp) ? (global_num_pages - pg0) : sp;
    }
    return cnt;
}

static int shard_create(const tier_arena_config_t *cfg,
                        tier_arena_t *parent,
                        uint32_t sid,
                        const char *const *paths,
                        int num_files,
                        uint64_t sh_budget,
                        tier_shard_t **out_sh) {
    uint64_t sh_pages = count_shard_pages(parent->num_pages, parent->stripe_pages, parent->num_shards, sid);
    if (sh_pages == 0) return -EINVAL;

    tier_shard_t *sh = calloc(1, sizeof(*sh));
    if (!sh) return -ENOMEM;
    sh->parent = parent;
    sh->uffd_a = sh->uffd_e = sh->cmd_efd = sh->hint_efd = sh->pagemap_fd = -1;
    sh->shard_id = sid;
    sh->num_shards = parent->num_shards;
    sh->stripe_pages = parent->stripe_pages;
    sh->global_num_pages = parent->num_pages;
    sh->num_pages = sh_pages;
    sh->shard_budget_pages = sh_budget;
    sh->l1_budget_pages = sh_budget;
    sh->last_demand_lp = UINT64_MAX;
    sh->page_size = parent->page_size;
    sh->total_bytes = parent->total_bytes;
    sh->n_subpages = parent->page_size / VAES_SUBPAGE_BYTES;
    sh->arena_base = parent->base;
    sh->policy = cfg->policy;
    sh->engine = parent->active_engine;
    sh->max_prefetch_depth = cfg->max_prefetch_depth > MAX_PREFETCH_CAP ? MAX_PREFETCH_CAP : cfg->max_prefetch_depth;
    sh->unlink_on_close = (sid == 0) ? cfg->unlink_on_close : 0;
    sh->persist_on_stop = !cfg->unlink_on_close;
    atomic_init(&sh->sleeping, 0);
    for (uint32_t s = 0; s < TIER_ARENA_MAX_SHARDS; s++) {
        atomic_init(&sh->in_hints[s].head, 0);
        atomic_init(&sh->in_hints[s].tail, 0);
    }
    pthread_mutex_init(&sh->ctrl_mu, NULL);
    pthread_cond_init(&sh->ctrl_cv, NULL);
    for (int i = 0; i < Q_NUM; i++) sh->queues[i].head = sh->queues[i].tail = -1;

    int err = -ENOMEM;
    int rc = 0;
    sh->pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (sh->pagemap_fd < 0) {
        err = -errno;
        goto fail;
    }
    sh->pagemap_scan_ok = probe_pagemap_scan_support(sh->pagemap_fd, sh->arena_base);
    uint32_t qd = cfg->io_queue_depth < 64u ? 64u : cfg->io_queue_depth;
    if (parent->num_shards > 1u && qd > 64u) qd = qd / 2u < 64u ? 64u : qd / 2u;
    if (qd > POOL_BM_MAX / 2u) qd = POOL_BM_MAX / 2u;
    int use_move = (sh->engine == TIER_ENGINE_MOVE);

    if ((rc = io_engine_open_striped_deferred(paths, num_files, parent->num_pages, parent->page_size,
                                              qd,
                                              /*enable_defer_taskrun=*/use_move,
                                              /*alloc_internal_pool=*/!use_move, &sh->io)) != 0) {
        err = rc;
        goto fail;
    }

    /* B1: Never let a previous rc==0 clobber err on allocation failures! */
    err = -ENOMEM;
    /* Predictor operates in GLOBAL page space so cross-shard strides & IGM1 sizing stay exact! */
    if (!(sh->pred = predictor_create(cfg->policy, parent->num_pages, sh->max_prefetch_depth, 16))) {
        err = -ENOMEM;
        goto fail;
    }
    if (!(sh->meta = calloc(sh_pages, sizeof(page_meta_t)))) {
        err = -ENOMEM;
        goto fail;
    }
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
        if (!(sh->digests = calloc(sh_pages * sh->n_subpages, sizeof(vaes_digest128_t)))) { err = -ENOMEM; goto fail; }
        if (posix_memalign((void **)&sh->l15_drain_buf, 4096, sh->page_size) != 0) { err = -ENOMEM; goto fail; }
        if (posix_memalign((void **)&sh->stitch_buf, 4096, sh->page_size) != 0) { err = -ENOMEM; goto fail; }
#if defined(__SANITIZE_THREAD__)
        if (posix_memalign((void **)&sh->tsan_tmp, 4096, sh->page_size) != 0) { err = -ENOMEM; goto fail; }
#endif
        if (!(sh->slot_in_use = calloc(pool, 1)) || !(sh->slot_has_frame = calloc(pool, 1)) ||
            !(sh->slot_poisoned = calloc(pool, 1))) {
            err = -ENOMEM;
            goto fail;
        }

        /* Optional L1.5 Compressed DRAM Tier strictly within shard_budget_pages * page_size! */
        if (cfg->l15_budget_pct > 0 && sh_budget > 4u) {
            uint64_t l15_pages = (sh_budget * (uint64_t)cfg->l15_budget_pct) / 100u;
            if (l15_pages > sh_budget - 4u) l15_pages = sh_budget - 4u;
            if (l15_pages > 0) {
                size_t l15_cap = (size_t)l15_pages * sh->page_size;
                if (l15_zpool_create(sh->page_size, l15_cap, &sh->l15) == 0) {
                    l15_zpool_stats_t lst;
                    l15_zpool_get_stats(sh->l15, &lst);
                    sh->l15_dram_bytes = lst.total_dram_bytes;
                    sh->l1_budget_pages = sh_budget - l15_pages;
                }
            }
        }

        size_t iobuf_bytes = (size_t)pool * sh->page_size;
        sh->iobuf = mmap(NULL, iobuf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sh->iobuf == MAP_FAILED) { sh->iobuf = NULL; err = -errno; goto fail; }
        /* M2: Prevent fork() COW sharing of MOVE iobuf frames! */
        if (madvise(sh->iobuf, iobuf_bytes, MADV_DONTFORK) != 0) { err = -errno; goto fail; }
        (void)madvise(sh->iobuf, iobuf_bytes, MADV_NOHUGEPAGE);

        /* Pre-populate full slots BEFORE registering uffd_e; leave wb_reserve empty for reverse MOVE! */
        uint32_t init_full = sh->read_slot_cap;
        memset(sh->iobuf, 0, (size_t)init_full * sh->page_size);
        for (uint32_t i = 0; i < init_full; i++) {
            sh->slot_has_frame[i] = 1;
            bm_set(&sh->full_bm, i);
        }
        for (uint32_t i = init_full; i < pool; i++) {
            sh->slot_has_frame[i] = 0;
            bm_set(&sh->empty_bm, i);
        }

        int uo_e = 0;
        if ((sh->uffd_e = open_uffd(&uo_e)) < 0) { err = -errno; goto fail; }
        sh->uffd_user_mode_only |= (uint32_t)uo_e;
        struct uffdio_api ae = {.api = UFFD_API, .features = UFFD_FEATURE_MOVE};
        if (ioctl(sh->uffd_e, UFFDIO_API, &ae) != 0) { err = -errno; goto fail; }
        struct uffdio_register re = {
            .range = {.start = (uint64_t)(uintptr_t)sh->iobuf, .len = iobuf_bytes},
            .mode = UFFDIO_REGISTER_MODE_MISSING,
        };
        if (ioctl(sh->uffd_e, UFFDIO_REGISTER, &re) != 0) { err = -errno; goto fail; }
        if (sh->num_shards > 1u) {
            if ((sh->hint_efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) < 0) { err = -errno; goto fail; }
        }
    }

    int uo_a = 0;
    if ((sh->uffd_a = open_uffd(&uo_a)) < 0) { err = -errno; goto fail; }
    sh->uffd_user_mode_only |= (uint32_t)uo_a;
    struct uffdio_api aa = {
        .api = UFFD_API,
        .features = UFFD_FEATURE_PAGEFAULT_FLAG_WP | UFFD_FEATURE_THREAD_ID |
                    UFFD_FEATURE_EXACT_ADDRESS | (use_move ? UFFD_FEATURE_MOVE : 0),
    };
    if (ioctl(sh->uffd_a, UFFDIO_API, &aa) != 0) { err = -errno; goto fail; }

    /* Register this shard's disjoint 2 MiB-aligned VMA stripe(s) on parent->base! */
    if (sh->num_shards <= 1u) {
        struct uffdio_register ra = {
            .range = {.start = (uint64_t)(uintptr_t)sh->arena_base, .len = sh->total_bytes},
            .mode = UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP,
        };
        if (ioctl(sh->uffd_a, UFFDIO_REGISTER, &ra) != 0) { err = -errno; goto fail; }
    } else {
        uint64_t sp = sh->stripe_pages;
        uint64_t total_st = (sh->global_num_pages + sp - 1u) / sp;
        for (uint64_t st = sid; st < total_st; st += sh->num_shards) {
            uint64_t pg0 = st * sp;
            uint64_t cnt = (sh->global_num_pages - pg0 < sp) ? (sh->global_num_pages - pg0) : sp;
            struct uffdio_register ra = {
                .range = {.start = (uint64_t)(uintptr_t)page_addr_g(sh, pg0), .len = cnt * sh->page_size},
                .mode = UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP,
            };
            if (ioctl(sh->uffd_a, UFFDIO_REGISTER, &ra) != 0) { err = -errno; goto fail; }
        }
    }

    if ((sh->cmd_efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) < 0) { err = -errno; goto fail; }
    *out_sh = sh;
    return 0;
fail:
    shard_destroy(sh);
    return err;
}

static int shard_start_thread(tier_shard_t *sh) {
    int use_move = (sh->engine == TIER_ENGINE_MOVE);
    int prc = pthread_create(&sh->mgr_thread, NULL, use_move ? manager_loop_move : manager_loop_copy, sh);
    if (prc != 0) return -prc;
    sh->mgr_started = 1;
    return 0;
}

/* ============================================================================
 * Public Arena API
 * ============================================================================ */

int tier_arena_create(const tier_arena_config_t *cfg, tier_arena_t **out_arena) {
    if (out_arena) *out_arena = NULL;
    if (!cfg || !out_arena || !cfg->backing_path || cfg->num_pages == 0 ||
        cfg->page_size < 4096 || (cfg->page_size % 4096) != 0 || cfg->page_size > 0x7ffff000u ||
        cfg->dram_budget_pages == 0 || cfg->dram_budget_pages > cfg->num_pages ||
        cfg->num_shards > TIER_ARENA_MAX_SHARDS || cfg->l15_budget_pct > 75u ||
        (int)cfg->engine_mode < (int)TIER_ENGINE_AUTO ||
        (int)cfg->engine_mode > (int)TIER_ENGINE_MOVE || cfg->stripe_files > 2u)
        return -EINVAL;
    if (cfg->policy != PRED_POLICY_NONE && cfg->policy != PRED_POLICY_READAHEAD &&
        !is_pred_policy(cfg->policy)) return -EINVAL;

    size_t total_bytes = 0, meta_bytes = 0;
    if (cfg->num_pages >= (uint64_t)INT32_MAX ||
        cfg->num_pages > (uint64_t)INT64_MAX / (uint64_t)cfg->page_size ||
        __builtin_mul_overflow((size_t)cfg->num_pages, cfg->page_size, &total_bytes) ||
        __builtin_mul_overflow((size_t)cfg->num_pages, sizeof(page_meta_t), &meta_bytes))
        return -EOVERFLOW;

    /* Select engine mode: AUTO uses Wave 2 Bidirectional UFFDIO_MOVE if kernel supports it
     * and page_size <= 256 KiB (vaes_diff 64-subpage cap); else falls back cleanly to COPY. */
    tier_engine_mode_t eng = TIER_ENGINE_COPY;
    if (cfg->engine_mode == TIER_ENGINE_MOVE) {
        if (cfg->page_size > VAES_MAX_SUBPAGES * VAES_SUBPAGE_BYTES || !probe_uffd_move_support())
            return -EOPNOTSUPP;
        eng = TIER_ENGINE_MOVE;
    } else if (cfg->engine_mode == TIER_ENGINE_AUTO) {
        if (cfg->page_size <= VAES_MAX_SUBPAGES * VAES_SUBPAGE_BYTES && probe_uffd_move_support())
            eng = TIER_ENGINE_MOVE;
    }

    /* Select 2 MiB (or 8 MiB for >2 GiB arenas) stripe geometry & shard count K. */
    uint64_t stripe_bytes = (total_bytes > (2ULL << 30)) ? (8ULL << 20) : (2ULL << 20);
    uint64_t stripe_pages = stripe_bytes / cfg->page_size;
    if (stripe_pages == 0) stripe_pages = 1u;

    uint32_t K = cfg->num_shards;
    if (K == 0) {
        if (eng == TIER_ENGINE_MOVE && cfg->page_size == 65536u &&
            cfg->num_pages >= stripe_pages * 8u && cfg->dram_budget_pages >= 64u) {
            K = 4u;
        } else {
            K = 1u;
        }
    }
    if (K > cfg->dram_budget_pages) return -EINVAL;
    uint64_t total_stripes = (cfg->num_pages + stripe_pages - 1u) / stripe_pages;
    if ((uint64_t)K > total_stripes) K = (uint32_t)total_stripes;
    if (K == 0) K = 1u;

    /* Prepare 1 or 2 backing file paths (strictly inside backing_path's directory if auto-striped). */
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
    a->num_pages = cfg->num_pages;
    a->page_size = cfg->page_size;
    a->total_bytes = total_bytes;
    a->dram_budget_pages = cfg->dram_budget_pages;
    a->stripe_pages = stripe_pages;
    a->num_shards = K;
    a->active_engine = eng;
    atomic_init(&a->shards_ready, 0);

    int krc = fill_random_bytes(&a->vaes_key, sizeof(a->vaes_key));
    if (krc != 0) {
        tier_arena_destroy(a);
        return krc;
    }

    {
        size_t zbytes = (eng == TIER_ENGINE_MOVE) ? ((size_t)MOVE_BATCH_MAX * cfg->page_size) : 4096u;
        if (posix_memalign((void **)&a->zero_buf, 4096, zbytes) != 0 || !a->zero_buf) {
            tier_arena_destroy(a);
            return -ENOMEM;
        }
        memset(a->zero_buf, 0, zbytes);
    }

    a->base = mmap(NULL, a->total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a->base == MAP_FAILED) { a->base = NULL; int e = -errno; tier_arena_destroy(a); return e; }
    /* M2: Prevent fork() from inheriting COW-shared arena mappings (causes MOVE -EBUSY). */
    if (madvise(a->base, a->total_bytes, MADV_DONTFORK) != 0) {
        int e = -errno;
        tier_arena_destroy(a);
        return e;
    }
    (void)madvise(a->base, a->total_bytes, MADV_NOHUGEPAGE);

    /* Allocate shard budgets proportionally to shard page counts: 1 <= sb[s] <= sh_pages[s], sum == budget! */
    uint64_t sh_pages[TIER_ARENA_MAX_SHARDS];
    uint64_t sb[TIER_ARENA_MAX_SHARDS];
    uint64_t allocated = 0;
    for (uint32_t s = 0; s < K; s++) {
        sh_pages[s] = count_shard_pages(cfg->num_pages, stripe_pages, K, s);
        uint64_t share = (uint64_t)(((__uint128_t)cfg->dram_budget_pages * sh_pages[s]) / cfg->num_pages);
        if (share < 1u) share = 1u;
        if (share > sh_pages[s]) share = sh_pages[s];
        sb[s] = share;
        allocated += share;
    }
    while (allocated > cfg->dram_budget_pages) {
        int trimmed = 0;
        for (uint32_t s = 0; s < K && allocated > cfg->dram_budget_pages; s++) {
            if (sb[s] > 1u) { sb[s]--; allocated--; trimmed = 1; }
        }
        if (!trimmed) break;
    }
    while (allocated < cfg->dram_budget_pages) {
        int gave = 0;
        for (uint32_t s = 0; s < K && allocated < cfg->dram_budget_pages; s++) {
            if (sb[s] < sh_pages[s]) { sb[s]++; allocated++; gave = 1; }
        }
        if (!gave) break;
    }
    /* M3: Transactional two-phase initialization across all K shards:
     * 1) Open/allocate all shard engines, predictors, metadata, and UFFD descriptors first
     *    (leaving pre-existing files untouched and newly created files marked for cleanup).
     * 2) Size/materialize backing files and start manager threads ONLY after all K shards pass.
     * 3) Commit final close-time unlink policy last, so failed init never deletes pre-existing
     *    user files AND never leaks newly created multi-GiB files! */
    for (uint32_t s = 0; s < K; s++) {
        int rc = shard_create(cfg, a, s, paths, num_files, sb[s], &a->shards[s]);
        if (rc != 0 || a->shards[s] == NULL) {
            int fail_rc = (rc != 0) ? rc : -EIO;
            tier_arena_destroy(a);
            return fail_rc;
        }
    }
    {
        int crc = io_engine_commit_backing(a->shards[0]->io, cfg->unlink_on_close);
        if (crc == 0 && cfg->materialize_pattern) {
            crc = io_engine_materialize_pattern(a->shards[0]->io, cfg->init_pattern_seed);
        }
        if (crc != 0) {
            tier_arena_destroy(a);
            return crc;
        }
    }
    for (uint32_t s = 0; s < K; s++) {
        int crc = shard_start_thread(a->shards[s]);
        if (crc != 0) {
            tier_arena_destroy(a);
            return crc;
        }
    }
    io_engine_set_unlink_on_close(a->shards[0]->io, cfg->unlink_on_close);
    atomic_store_explicit(&a->shards_ready, 1, memory_order_release);

    *out_arena = a;
    return 0;
}

int tier_arena_destroy_checked(tier_arena_t *a) {
    if (!a) return 0;
    int first_err = 0;
    atomic_store_explicit(&a->shards_ready, 0, memory_order_release);
    /* Stop & flush ALL shard threads first while backing files remain open on Shard 0! */
    for (uint32_t s = 0; s < a->num_shards; s++) {
        if (a->shards[s]) {
            int rc = shard_stop_thread(a->shards[s]);
            if (rc != 0 && first_err == 0) first_err = rc;
        }
    }
    /* Close Shards K-1..1 first, then Shard 0 last (Shard 0 owns unlink_on_close!). */
    for (int s = (int)a->num_shards - 1; s >= 0; s--) {
        if (a->shards[s]) { shard_destroy(a->shards[s]); a->shards[s] = NULL; }
    }
    free(a->zero_buf);
    if (a->base) munmap(a->base, a->total_bytes);
    free(a);
    return first_err;
}

void tier_arena_destroy(tier_arena_t *a) {
    (void)tier_arena_destroy_checked(a);
}

void *tier_arena_base(const tier_arena_t *a) { return a ? a->base : NULL; }
size_t tier_arena_total_bytes(const tier_arena_t *a) { return a ? a->total_bytes : 0; }

void tier_arena_reset_stats(tier_arena_t *a) {
    if (!a) return;
    for (uint32_t s = 0; s < a->num_shards; s++) {
        if (a->shards[s]) (void)send_shard_cmd(a->shards[s], CMD_RESET_STATS, NULL);
    }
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
        out->pred_stats.observations         += sh_st.pred_stats.observations;
        out->pred_stats.predictions_emitted  += sh_st.pred_stats.predictions_emitted;
        out->pred_stats.feedback_useful      += sh_st.pred_stats.feedback_useful;
        out->pred_stats.feedback_wasted      += sh_st.pred_stats.feedback_wasted;
        out->pred_stats.stride_predictions   += sh_st.pred_stats.stride_predictions;
        out->pred_stats.markov2_predictions  += sh_st.pred_stats.markov2_predictions;
        out->pred_stats.markov1_predictions  += sh_st.pred_stats.markov1_predictions;
        out->pred_stats.dcpt_predictions     += sh_st.pred_stats.dcpt_predictions;
        out->pred_stats.bingo_predictions    += sh_st.pred_stats.bingo_predictions;
        out->pred_stats.shadow_probes        += sh_st.pred_stats.shadow_probes;
        out->pred_stats.shadow_hits          += sh_st.pred_stats.shadow_hits;
        out->pred_stats.wave_bloom_misses    += sh_st.pred_stats.wave_bloom_misses;
        out->pred_stats.evict_hits_noted     += sh_st.pred_stats.evict_hits_noted;
        out->pred_stats.memory_bytes         += sh_st.pred_stats.memory_bytes;
        if (sh_st.pred_stats.current_depth > out->pred_stats.current_depth)
            out->pred_stats.current_depth = sh_st.pred_stats.current_depth;
    }
    out->active_shards = a->num_shards;
    out->active_engine = (uint32_t)a->active_engine;
}
