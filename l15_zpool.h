#ifndef MEMTIER_L15_ZPOOL_H
#define MEMTIER_L15_ZPOOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Fixed-budget L1.5 LZ4 compressed DRAM pool (Wave 2D).
 * Allocates all metadata, scratch, and log-structured ring storage upfront so
 * total DRAM footprint never exceeds max_bytes. Uses a runtime-dispatched SIMD
 * all-zero fast path (csz == 0, zero payload bytes), a 2 KiB strided entropy
 * pre-filter to bypass incompressible pages (<1.25x), and paced incremental
 * tail-segment eviction while never dropping dirty pages.
 */

typedef struct l15_zpool l15_zpool_t;

typedef enum {
    L15_OK = 0,
    L15_BYPASS_INCOMPRESSIBLE = 1, /* Page ratio < 1.25x; any prior entry was invalidated */
    L15_NOT_FOUND = 2,
} l15_status_t;

/* Invoked before evicting a live dirty page from L1.5 (and clean pages if desired).
 * Return 0 on success; non-zero aborts eviction without losing the entry.
 * Re-entrancy contract: mutating l15_zpool_* calls from inside on_evict fail with
 * -EBUSY (and l15_zpool_destroy is a no-op); read-only queries remain allowed. */
typedef int (*l15_evict_cb_t)(uint64_t page_idx,
                              int is_dirty,
                              const void *raw_page,
                              void *ctx);

typedef struct {
    uint64_t puts_admitted;
    uint64_t puts_bypassed_prefilter;
    uint64_t puts_bypassed_ratio;
    uint64_t gets_hit;
    uint64_t gets_miss;
    uint64_t evictions_clean;
    uint64_t evictions_dirty;
    uint64_t live_entries;
    uint64_t live_compressed_bytes;
    uint64_t live_logical_bytes;
    uint64_t total_dram_bytes;   /* Exact upfront allocation <= max_bytes */
    uint64_t data_capacity_bytes;
} l15_zpool_stats_t;

/* Create an L1.5 pool whose total allocated RAM is strictly <= max_bytes.
 * Returns 0 on success or -errno (-EINVAL, -ENOMEM). */
int l15_zpool_create(size_t page_size, size_t max_bytes, l15_zpool_t **out_pool);
void l15_zpool_destroy(l15_zpool_t *pool);

/* Compress and store raw_page under page_idx. Always invalidates any prior
 * copy first (including on bypass or error, so caller retains ownership of
 * raw_page on any non-zero return). Returns L15_OK (0), L15_BYPASS_INCOMPRESSIBLE
 * (1), or -errno (-ENOSPC if dirty victim needs eviction and on_evict is NULL). */
int l15_zpool_put(l15_zpool_t *pool,
                  uint64_t page_idx,
                  const void *raw_page,
                  int is_dirty,
                  l15_evict_cb_t on_evict,
                  void *cb_ctx);

/* Lookup and decompress page_idx into out_raw_page (size == page_size).
 * If remove_on_hit != 0, removes the entry from L1.5 on hit.
 * Returns L15_OK (0), L15_NOT_FOUND (2), or -errno on corruption/invalid args. */
int l15_zpool_get(l15_zpool_t *pool,
                  uint64_t page_idx,
                  void *out_raw_page,
                  int *out_is_dirty,
                  int remove_on_hit);

/* O(1) presence query (no decompression). Returns 1 if present, 0 otherwise. */
int l15_zpool_contains(const l15_zpool_t *pool, uint64_t page_idx);

/* O(1) remove page_idx if present. Returns 1 if removed, 0 if absent, or -EBUSY
 * if called re-entrantly from inside an on_evict callback. */
int l15_zpool_remove(l15_zpool_t *pool, uint64_t page_idx);

/* Pop the oldest live entry (FIFO) for proactive writeback/draining.
 * If the oldest live entry is dirty, BOTH out_page_idx and out_raw_page MUST be
 * non-NULL; otherwise returns -EINVAL without modifying pool state.
 * Returns 1 if popped, 0 if empty, <0 on error. */
int l15_zpool_pop_oldest(l15_zpool_t *pool,
                         uint64_t *out_page_idx,
                         int *out_is_dirty,
                         void *out_raw_page);

/* Non-destructively drain the oldest live entry (FIFO) through on_evict.
 * Dirty entries require on_evict != NULL (else -EINVAL, state untouched) and are
 * decompressed into internal scratch; if on_evict returns non-zero, returns that
 * error without advancing evict_cursor or unlinking so retry is lossless.
 * Returns 1 if drained, 0 if empty, <0 on error. */
int l15_zpool_drain_oldest(l15_zpool_t *pool,
                           l15_evict_cb_t on_evict,
                           void *cb_ctx);

void l15_zpool_get_stats(const l15_zpool_t *pool, l15_zpool_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* MEMTIER_L15_ZPOOL_H */
