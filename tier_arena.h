#ifndef MEMTIER_TIER_ARENA_H
#define MEMTIER_TIER_ARENA_H

#include "predictor.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Predictive NVMe-backed memory arena (Wave 1A + Wave 2A/2B/2D):
 *   - Wave 2A: Bidirectional UFFDIO_MOVE physical-frame recycling (zero steady-state
 *     page alloc/zeroing, zero memcpy, zero MADV_DONTNEED) + race-free AVX-512 VAES-128
 *     4 KiB sub-folio dirty diff (zero WP traps, up to 16x sparse-write reduction) +
 *     128 KiB coalesced NVMe reads & up to 1 MiB batched UFFDIO_MOVE + unified
 *     DEFER_TASKRUN io_uring event loop.
 *   - Wave 2B: Up to TIER_ARENA_MAX_SHARDS (8; AUTO default 1) strictly
 *     single-threaded disjoint contiguous-range shards (preserving Invariant I-17) +
 *     optional 128 KiB dual-file striping.
 *   - Wave 2D: Optional strict-budget L1.5 LZ4 compressed DRAM tier (L1+L1.5 <= budget).
 *   - Legacy Wave 1A UFFDIO_COPY + WP + PG_CLEANING mode retained as selectable fallback.
 */

#define TIER_ARENA_MAX_SHARDS 8u

typedef struct tier_arena tier_arena_t;
typedef struct tier_prefetch_batch tier_prefetch_batch_t;

typedef enum {
    TIER_ENGINE_AUTO = 0, /* Wave 2 Bidirectional UFFDIO_MOVE (auto-fallback to COPY) */
    TIER_ENGINE_COPY = 1, /* Wave 1A UFFDIO_COPY + MADV_DONTNEED + sync WP */
    TIER_ENGINE_MOVE = 2, /* Require Wave 2 Bidirectional UFFDIO_MOVE frame recycling */
} tier_engine_mode_t;

typedef struct {
    const char *backing_path;
    uint64_t num_pages;
    size_t page_size;           /* Multiple of 4096, e.g. 65536 (64 KiB folio) */
    uint64_t dram_budget_pages; /* Hard cap on resident DRAM folios (<= num_pages) */
    pred_policy_t policy;
    uint32_t max_prefetch_depth;
    uint32_t io_queue_depth;
    uint64_t init_pattern_seed; /* If materialize_pattern != 0, writes this pattern to NVMe */
    int materialize_pattern;
    int unlink_on_close;

    /* Wave 2 optional extensions (source-compatible when zero-initialized;
     * appended fields require recompilation with this header) */
    tier_engine_mode_t engine_mode;
    uint32_t num_shards;        /* 0=AUTO (1 shard: 1 VMA, unified dynamic DRAM budget), or explicit 1..8 contiguous-range shards */
    uint32_t l15_budget_pct;    /* 0=all-L1, or 1..75 (% of DRAM budget carved out for L1.5 LZ4) */
    const char *backing_path2;  /* Optional 2nd backing file for 128 KiB dual-file striping */
    uint32_t stripe_files;      /* 0/1=single file; 2=auto-stripe <backing_path>.s1 if path2 NULL */
} tier_arena_config_t;

typedef struct {
    uint64_t demand_missing_faults;   /* Faults that waited on NVMe/L1.5 load */
    uint64_t sentinel_hits;           /* Zero-NVMe-wait hits on staged sentinel pages */
    uint64_t prefetch_coalesced_hits; /* Demand faults that hit an in-flight/ready prefetch */
    uint64_t wp_faults;               /* Clean->Dirty write-protect traps (0 in MOVE mode) */
    uint64_t evictions_clean;         /* Dropped without SSD write */
    uint64_t evictions_dirty;         /* Flushed to SSD (or absorbed into L1.5) */
    uint64_t evictions_cancelled;     /* Dirty writeback cancelled/rescued due to concurrent access */
    uint64_t prefetches_issued;
    uint64_t prefetches_dropped;      /* Staged sentinel expired/reclaimed unused */
    uint64_t ssd_reads;
    uint64_t ssd_writes;
    uint64_t peak_resident_pages;     /* Simultaneous peak resident pages across all active shards */
    uint64_t current_resident_pages;
    uint64_t io_errors;
    predictor_stats_t pred_stats;

    /* Wave 2 telemetry (appended; preserves all v1 field offsets) */
    uint64_t l15_hits;
    uint64_t l15_puts;
    uint64_t l15_bypasses;
    uint64_t vaes_clean_skips;
    uint64_t sparse_subpage_writes;
    uint64_t coalesced_reads;
    uint64_t coalesced_moves;
    uint64_t frames_recycled;
    uint64_t l15_dram_bytes;
    uint32_t active_shards;
    uint32_t active_engine;           /* 1=COPY, 2=MOVE */
    uint64_t capacity_refusals;       /* Transient budget/slot capacity refusals (distinct from io_errors) */
    uint32_t uffd_user_mode_only;     /* 1 if userfaultfd fell back to UFFD_USER_MODE_ONLY */
    uint64_t rescue_heap_spills;      /* Dirty folios spilled to out-of-band aligned heap rescue */
    uint64_t rescue_heap_installs;    /* Demand installs satisfied directly from FL_RESCUE_HEAP */
    uint64_t rebalance_transfers;     /* Multi-shard dynamic L1 page-budget credits transferred */
} tier_arena_stats_t; /* Appended fields preserve v1 offsets; out-of-tree callers must recompile against this header. */

/* Runtime dependencies & Fork / MADV_DONTNEED contracts (M2 / F1 / M-1 / R4):
 *   - Requires readable /proc/self/pagemap (CONFIG_PROC_PAGE_MONITOR) for both
 *     COPY and MOVE engines so kernel-swapped subpages are distinguished from
 *     genuine pte_none holes; tier_arena_create() fails closed with -errno if
 *     /proc/self/pagemap cannot be opened.
 *   - Arena mappings (and MOVE shard iobufs) are marked MADV_DONTFORK so fork()
 *     does not COW-share physical frames; child processes do not inherit arena
 *     pages and must not access tier_arena_base().
 *   - Quiescent whole-folio MADV_DONTNEED detaches a resident folio cleanly back
 *     to its last persisted SSD state in MOVE (and in COPY once re-faulted); an
 *     unfaulted dirty COPY folio evicted directly via writeback snapshots any
 *     punched pte_none 4 KiB holes as zeros to SSD (preserving mapped bytes).
 *     Quiescent partial 4 KiB MADV_DONTNEED zeroes only the punched 4 KiB
 *     subpage(s) while preserving non-punched siblings (including dirty and
 *     kernel-swapped subpages); in COPY, faulting a clean partial hole (when not
 *     already under proactive writeback) marks the folio dirty so zeros persist
 *     across subsequent eviction, whereas an unfaulted clean COPY folio evicted
 *     directly reloads SSD bytes. Concurrent unquiesced app MADV_DONTNEED racing
 *     with active eviction or proactive writeback is outside the cooperating
 *     contract. */
int tier_arena_create(const tier_arena_config_t *cfg, tier_arena_t **out_arena);

/* Quiesce contract (CE-14): callers MUST join/quiesce all worker threads touching
 * tier_arena_base() and finish all concurrent tier_arena_* API calls BEFORE calling
 * tier_arena_destroy() / tier_arena_destroy_checked(). When unlink_on_close == 0,
 * all dirty L1 & L1.5 pages are flushed and fdatasync()'d to backing file(s) before
 * unmapping (CE-2). tier_arena_destroy_checked() returns 0 on clean shutdown/persist
 * or the first negative -errno on flush, eviction, or sync error (always freeing and
 * unmapping the arena). */
int tier_arena_destroy_checked(tier_arena_t *arena);
void tier_arena_destroy(tier_arena_t *arena);

void *tier_arena_base(const tier_arena_t *arena);
size_t tier_arena_total_bytes(const tier_arena_t *arena);

/* Reset statistical counters (without clearing learned predictor state or DRAM). */
void tier_arena_reset_stats(tier_arena_t *arena);

/* Flush all dirty L1 & L1.5 pages to NVMe (and fdatasync when unlink_on_close == 0)
 * and evict every page back to SSD. */
int tier_arena_evict_all(tier_arena_t *arena);

void tier_arena_get_stats(tier_arena_t *arena, tier_arena_stats_t *out_stats);

/* Submit an async explicit prefetch batch for page_indices[0..count-1] without blocking on I/O.
 * Validates all indices (< num_pages) upfront, deduplicates repeats, and works in MOVE & COPY.
 * If out_batch != NULL, returns 0 with a handle (wait/poll reports -ECANCELED if any shard closed
 * mid-submit) or -ECANCELED (*out_batch = NULL) if shutting down; if NULL (fire-and-forget), returns
 * -ECANCELED if shutting down or any target shard is closed. Returns 0 or -errno (-EINVAL/-ENOMEM/-ECANCELED). */
int tier_arena_prefetch_batch(tier_arena_t *a,
                              const uint64_t *page_indices,
                              size_t count,
                              tier_prefetch_batch_t **out_batch);

/* Non-blocking batch completion query: returns 1 if done with status 0, 0 if still running,
 * or negative -errno (batch error status such as -EBUSY on per-page capacity retry exhaustion,
 * -EIO on backing/sticky data-loss error, -ECANCELED on destroy, or -EINVAL on invalid args). */
int tier_arena_poll_batch(tier_arena_t *a, tier_prefetch_batch_t *batch);

/* Wait for batch completion up to timeout_ns (CLOCK_MONOTONIC; 0=poll, UINT64_MAX=infinite).
 * Safe against concurrent tier_arena_destroy() (wakes with -ECANCELED instead of hanging).
 * Returns 0 on success, -ETIMEDOUT on timeout, -EBUSY if per-page transient capacity retries
 * were exhausted, or another negative -errno on backing/fatal failure. */
int tier_arena_wait_batch(tier_arena_t *a,
                          tier_prefetch_batch_t *batch,
                          uint64_t timeout_ns);

/* Drop caller's reference to batch (no-op on NULL). Safe while running or after arena destroy. */
void tier_arena_release_batch(tier_arena_t *a, tier_prefetch_batch_t *batch);

/* Synchronously warm up to min(unique_count, L1 DRAM budget) pages preserving hot-to-cold order.
 * Validates all page_indices (< num_pages) upfront; returns 0 or negative -errno. */
int tier_arena_warm_pages(tier_arena_t *a, const uint64_t *page_indices, size_t count);

/* Atomically persist currently resident page indices (hot-to-cold, CRC32-protected) to path.
 * Rejects symlinks (-ELOOP) and writes via sibling temp + fsync + rename + dir fsync. */
int tier_arena_save_hotset(tier_arena_t *a, const char *path);

/* Validate (no symlink, exact size, magic/version/geometry, CRC32, bounds) and warm from path.
 * Leaves arena untouched on any error (-ENOENT, -ELOOP, -EBADMSG, -EINVAL); sets *out_warmed. */
int tier_arena_warm_from_hotset(tier_arena_t *a, const char *path, size_t *out_warmed);

#ifdef __cplusplus
}
#endif

#endif /* MEMTIER_TIER_ARENA_H */
