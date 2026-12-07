#ifndef MEMTIER_PREDICTOR_H
#define MEMTIER_PREDICTOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Bounded-memory (<= 12.5 MiB), sub-microsecond online page-access predictor
 * and Belady-mimicking eviction priority engine (pure computation, zero OS I/O).
 * Combines 2-level per-TID + spatial sub-stream isolation, 4-tier HYBRID-H4
 * prediction (Modular Multi-Stride, shift-invariant DCPT, Bingo 4 MiB spatial
 * read/dirty footprints, 4-way 2-branch IGM-4), Wave-Bloom + Zero-I/O Shadow
 * Probing, a Pythia-style SARSA depth bandit, and MOCKINGJAY-NVMe eviction.
 *
 * Threading / ownership contract:
 *   Every predictor_t instance is strictly SINGLE-THREAD OWNED and contains no
 *   internal locks. All calls on a given predictor_t* (including read-only
 *   queries such as predictor_evict_priority, predictor_stream_dirty_ratio,
 *   and predictor_get_stats) MUST be serialized by a single owning thread
 *   (e.g., one predictor_t per shard manager thread). The `tid` parameter on
 *   *_tid() APIs identifies distinct observed application threads multiplexed
 *   through that single owning manager thread, NOT concurrent callers.
 */

typedef enum {
    PRED_POLICY_NONE = 0,       /* Reactive demand paging only (0 prefetches) */
    PRED_POLICY_READAHEAD = 1,  /* Fixed linear +1..+W readahead */
    PRED_POLICY_PREDICTIVE = 2, /* Per-TID HYBRID-H4 + Wave-Bloom + Mockingjay */
    PRED_POLICY_HYBRID_H4 = 3,  /* Explicit alias for full HYBRID-H4 engine */
} pred_policy_t;

typedef struct predictor predictor_t;

typedef struct {
    /* Legacy v1 fields (exact layout preserved for ABI/caller compatibility) */
    uint64_t observations;
    uint64_t predictions_emitted;
    uint64_t feedback_useful;
    uint64_t feedback_wasted;
    uint32_t current_depth;
    uint64_t stride_predictions;
    uint64_t markov2_predictions;
    uint64_t markov1_predictions;
    /* Wave 1A + 2C appended telemetry fields */
    uint64_t dcpt_predictions;
    uint64_t bingo_predictions;
    uint64_t shadow_probes;
    uint64_t shadow_hits;
    uint64_t wave_bloom_misses;
    uint64_t evict_hits_noted;
    size_t   memory_bytes;
} predictor_stats_t;

/* Create a predictor for [0, num_pages). Returns NULL on invalid policy,
 * num_pages == 0 || num_pages > INT64_MAX, or allocation failure. */
predictor_t *predictor_create(pred_policy_t policy,
                              uint64_t num_pages,
                              uint32_t max_depth,
                              uint32_t table_bits);

void predictor_destroy(predictor_t *pred);

/* Legacy single-stream API (delegates to tid=0, is_write=0). */
size_t predictor_observe_and_predict(predictor_t *pred,
                                     uint64_t page_idx,
                                     uint64_t *out_pages,
                                     size_t max_out);

size_t predictor_advance_sentinel(predictor_t *pred,
                                  uint64_t sentinel_page,
                                  uint64_t predicted_prev,
                                  uint64_t *out_pages,
                                  size_t max_out);

void predictor_feedback(predictor_t *pred, int was_useful);

/* Wave 1A + 2C locked per-TID, write-intent, and Belady-eviction API. */

/* Observe a demand miss for thread tid at page_idx (is_write != 0 on store),
 * returning up to max_out unique predicted upcoming page indices in priority order. */
size_t predictor_observe_tid(predictor_t *pred,
                             uint32_t tid,
                             uint64_t page_idx,
                             int is_write,
                             uint64_t *out_pages,
                             size_t max_out);

/* Advance thread tid on a staged/coalesced sentinel hit without injecting
 * bogus shortcut edges into Markov/DCPT tables. */
size_t predictor_advance_sentinel_tid(predictor_t *pred,
                                      uint32_t tid,
                                      uint64_t sentinel_page,
                                      uint64_t predicted_prev,
                                      int is_write,
                                      uint64_t *out_pages,
                                      size_t max_out);

/* Attribute prefetch feedback (was_useful != 0) strictly to thread tid. */
void predictor_feedback_tid(predictor_t *pred, uint32_t tid, int was_useful);

/* Record an in-DRAM hit (WP fault, IBS sample, or probe hit) to update
 * Mockingjay reuse distance, hotness, and per-stream dirty EWMA without prefetching. */
void predictor_note_hit(predictor_t *pred, uint32_t tid, uint64_t page_idx, int is_write);

/* Return per-TID EWMA write probability in [0.0f, 1.0f] for direct-dirty install. */
float predictor_stream_dirty_ratio(const predictor_t *pred, uint32_t tid);

/* Return Belady/Mockingjay eviction priority for page_idx (higher = evict sooner). */
int32_t predictor_evict_priority(const predictor_t *pred, uint64_t page_idx);

void predictor_reset_stats(predictor_t *pred);
void predictor_get_stats(const predictor_t *pred, predictor_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* MEMTIER_PREDICTOR_H */
