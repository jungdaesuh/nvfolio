#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "predictor.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/*
 * HYBRID-H4 + MOCKINGJAY-NVMe Online Predictor & Eviction Priority Engine
 *
 * Strictly bounded O(1) memory (<= 12.5 MiB regardless of arena size up to 64 PiB)
 * and sub-microsecond critical-path compute (< 200 ns/fault on Zen 5):
 *   - Level 1+2 Isolation : 64x4 set-associative TID table x K=4 spatial sub-streams
 *   - Tier 0 (Stride/Wrap): Constant + periodic k-stride (k=2..4) + modular wrap
 *   - Tier 1 (DCPT)       : 16384x2-way shift-invariant 3/2-delta correlation + timeliness
 *   - Tier 2 (Bingo)      : 256-entry AGT + 8192x4-way PHT (4 MiB read+dirty bitmaps)
 *   - Tier 3 (IGM-4)      : Cache-line-aligned 4-way 2-branch Order-1 + Order-2 graph
 *   - Tier 4 (Bandit)     : 4-tiling x 1024-tile x 8-arm fixed-point SARSA depth control
 *   - Immediate Feedback  : Per-stream 64-bit Wave-Bloom + Zero-I/O Shadow Probing
 *   - Eviction (Belady)   : MOCKINGJAY-NVMe 2-way recency/reuse + RDP + OPTgen
 */

#define TID_SETS            64u
#define TID_WAYS            4u
#define SUBSTREAMS_PER_TID  4u
#define SPATIAL_CAP_RADIUS  256ULL /* 16 MiB at 64 KiB folios */

#define DCPT_SETS           8192u
#define DCPT_WAYS           2u

#define BINGO_AGT_SIZE      256u
#define BINGO_PHT_SETS      4096u
#define BINGO_PHT_WAYS      4u

#define IGM2_MAX_SETS       8192u

#define BANDIT_TILINGS      4u
#define BANDIT_TILES        1024u
#define BANDIT_ARMS         8u

#define EVICT_SETS          8192u
#define EVICT_WAYS          2u
#define RDP_SIZE            32768u
#define OPTGEN_SIZE         4096u

#define EVICT_FLAG_LRU          1u
#define EVICT_FLAG_PREFETCHABLE 2u
#define EVICT_FLAG_DIRTY        4u
#define EVICT_FLAG_VALID        8u

#define MAX_OUT_INTERNAL    64u

/* --- On-the-wire compact table entries --- */

typedef struct {
    uint32_t tag;
    int32_t  d1;
    int32_t  d2;
    int32_t  d3;
    uint8_t  conf1;
    uint8_t  conf2;
    uint8_t  timely1;
    uint8_t  timely2;
    uint32_t last_used;
} dcpt_entry_t; /* 24 bytes */

_Static_assert(sizeof(dcpt_entry_t) == 24, "dcpt_entry_t must be 24 bytes");

typedef struct {
    uint64_t region_id;
    uint64_t footprint_mask;
    uint64_t dirty_mask;
    uint32_t last_used;
    int16_t  trigger_rdelta;
    uint8_t  trigger_off;
    uint8_t  touches;
} bingo_agt_t; /* 32 bytes */

_Static_assert(sizeof(bingo_agt_t) == 32, "bingo_agt_t must be 32 bytes");

typedef struct {
    uint64_t tag_meta;   /* [63:16] 48-bit tag | [15:8] conf | [7:0] lru */
    uint64_t mask_cur;   /* Latest 64-folio read footprint */
    uint64_t mask_prev;  /* Prior generation footprint (noise filter) */
    uint64_t dirty_mask; /* 64-folio write footprint */
} bingo_pht_entry_t; /* 32 bytes */

_Static_assert(sizeof(bingo_pht_entry_t) == 32, "bingo_pht_entry_t must be 32 bytes");

/* 4-way 2-branch IGM-4 split into hot primary (48B/set: tag_meta + full 64-bit next_a)
 * and cold secondary (32B/set: full 64-bit next_b, untouched when cb == 0).
 * 48 % 64 == 48 and sizeof(tag_meta) == 16, so 64B-aligned tables guarantee tag_meta[4]
 * never crosses a 64B cache line while keeping the hot L3 working set at 6 MiB! */
typedef struct {
    uint32_t tag_meta[4]; /* [31:8] 24-bit tag | [7:5] ca (0=empty) | [4:2] cb | [1:0] lru */
    uint64_t next_a[4];   /* Full 64-bit primary successor ([0, INT64_MAX)) */
} igm4_pri_set_t; /* 48 bytes exact */

_Static_assert(sizeof(igm4_pri_set_t) == 48, "igm4_pri_set_t must be 48 bytes");

typedef struct {
    uint64_t next_b[4];   /* Full 64-bit secondary branch successor (cold; only accessed when cb > 0) */
} igm4_sec_set_t; /* 32 bytes exact */

_Static_assert(sizeof(igm4_sec_set_t) == 32, "igm4_sec_set_t must be 32 bytes");

typedef struct {
    uint64_t page_idx;      /* Exact untruncated page index in [0, INT64_MAX) */
    uint32_t last_quantum;  /* Logical quantum of last touch */
    uint16_t est_reuse_q;   /* EWMA reuse distance in quanta (0..65535) */
    uint8_t  hit_count;     /* Saturating access count (aged on global epoch) */
    uint8_t  flags;         /* [3] valid | [2] dirty | [1] prefetchable | [0] lru */
} evict_entry_t; /* 16 bytes */

_Static_assert(sizeof(evict_entry_t) == 16, "evict_entry_t must be 16 bytes");

typedef struct {
    uint16_t est_reuse_q;   /* Region EWMA reuse distance in quanta */
    uint8_t  friendly_cnt;  /* OPTgen cache-friendly saturating counter (0..15) */
    uint8_t  samples;       /* Observation count */
} rdp_entry_t; /* 4 bytes */

_Static_assert(sizeof(rdp_entry_t) == 4, "rdp_entry_t must be 4 bytes");

/* --- Per-TID and per-substream state --- */

typedef struct {
    uint64_t last_pg;
    uint64_t wrap_period;
    int64_t  deltas[8];
    uint64_t wave_bloom[2]; /* 128-bit 3-hash Bloom (<3% FP at 16 pages) */
    uint64_t shadow_preds[4];
    uint32_t current_depth;
    uint64_t last_tick;
    uint64_t last_region;
    int32_t  last_rdelta;
    uint16_t win_useful;
    uint16_t win_wasted;
    uint16_t acc_ewma;       /* [0..1024] */
    uint16_t last_tiles[BANDIT_TILINGS];
    uint8_t  valid;
    uint8_t  d_head;
    uint8_t  d_cnt;
    uint8_t  stride_conf;    /* 0..8 */
    uint8_t  period_k;       /* 2..4 when periodic stride locked */
    uint8_t  period_conf;    /* 0..8 */
    uint8_t  consec_miss;
    uint8_t  has_active_wave;
    uint8_t  wave_hit_seen;
    uint8_t  shadow_cnt;
    uint8_t  shadow_hits;
    uint8_t  shadow_trials;
    uint8_t  last_arm;
    uint8_t  has_last_arm;
    uint8_t  last_tier;
    uint8_t  tier_acc[4];    /* [0..255] per-tier accuracy EWMA */
} substream_t;

typedef struct {
    uint32_t ptid;
    uint64_t lru_stamp;
    uint64_t global_prev1;
    uint64_t global_prev2;
    int64_t  g_deltas[8];
    uint16_t dirty_ewma;     /* [0..1024] for predictor_stream_dirty_ratio */
    uint8_t  valid;
    uint8_t  active_sub;
    uint8_t  has_global_prev1;
    uint8_t  has_global_prev2;
    uint8_t  g_d_head;
    uint8_t  g_d_cnt;
    uint8_t  ever_emitted;
    uint8_t  consec_unpred;
    substream_t subs[SUBSTREAMS_PER_TID];
} tid_ctx_t;

struct predictor {
    pred_policy_t policy;
    uint64_t num_pages;
    uint32_t max_depth;
    uint32_t default_depth;

    uint64_t tick;
    uint64_t access_ticks;
    uint32_t rng_state;

    /* 2-Level Stream Isolation */
    tid_ctx_t *tid_table; /* TID_SETS * TID_WAYS */

    /* Tier 1: Shift-invariant DCPT */
    dcpt_entry_t *dcpt_table; /* DCPT_SETS * DCPT_WAYS */

    /* Tier 2: Bingo 4 MiB Spatial Footprint */
    bingo_agt_t *bingo_agt;       /* BINGO_AGT_SIZE */
    bingo_pht_entry_t *bingo_pht; /* BINGO_PHT_SETS * BINGO_PHT_WAYS */

    /* Tier 3: Split hot/cold full 64-bit 4-way 2-branch Irregular Graph */
    uint32_t igm1_mask;
    uint32_t igm2_mask;
    igm4_pri_set_t *igm1_table;
    igm4_sec_set_t *igm1_sec;
    igm4_pri_set_t *igm2_table;
    igm4_sec_set_t *igm2_sec;

    /* Tier 4: Pythia-inspired 4-tiling SARSA Bandit Q-table */
    int16_t *bandit_q; /* BANDIT_TILINGS * BANDIT_TILES * BANDIT_ARMS */

    /* MOCKINGJAY-NVMe Eviction Engine */
    evict_entry_t *evict_tab; /* EVICT_SETS * EVICT_WAYS */
    rdp_entry_t   *rdp_table; /* RDP_SIZE */
    uint32_t      *optgen_occ;/* OPTGEN_SIZE */
    uint32_t       dram_est_quanta;

    size_t memory_bytes;
    predictor_stats_t stats;
};

/* --- Pure hash, overflow-free math, and bit-packing helpers --- */

static inline int is_valid_policy(pred_policy_t policy) {
    return policy == PRED_POLICY_NONE ||
           policy == PRED_POLICY_READAHEAD ||
           policy == PRED_POLICY_PREDICTIVE ||
           policy == PRED_POLICY_HYBRID_H4;
}

static inline int is_hybrid_policy(pred_policy_t policy) {
    return policy == PRED_POLICY_PREDICTIVE || policy == PRED_POLICY_HYBRID_H4;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t hash_pair(uint64_t a, uint64_t b) {
    return mix64(a ^ mix64(b + 0x517cc1b727220a95ULL));
}

static inline uint32_t saturating_add_u32(uint32_t val, uint32_t step, uint32_t cap) {
    if (val >= cap) return cap;
    return (cap - val <= step) ? cap : (val + step);
}

/* Overflow-free step: computes cur + delta within [0, num_pages). */
static inline int safe_step_page(uint64_t cur, int64_t delta, uint64_t num_pages, uint64_t *out_next) {
    if (delta >= 0) {
        uint64_t ud = (uint64_t)delta;
        if (ud >= num_pages || cur >= num_pages - ud) return 0;
        *out_next = cur + ud;
        return 1;
    } else {
        uint64_t mag = (uint64_t)(-(delta + 1)) + 1ULL;
        if (mag > cur) return 0;
        *out_next = cur - mag;
        return (*out_next < num_pages);
    }
}

/* Overflow-free modular wrap step for positive stride within [0, wrap_period). */
static inline int safe_step_wrap(uint64_t cur,
                                 int64_t delta,
                                 uint64_t wrap_period,
                                 uint64_t num_pages,
                                 uint64_t *out_next) {
    if (wrap_period > 0 && wrap_period <= num_pages && delta > 0) {
        uint64_t ud = (uint64_t)delta;
        if (ud < wrap_period && cur < wrap_period) {
            uint64_t next = cur + ud; /* Both < num_pages <= INT64_MAX -> no u64 wrap */
            if (next >= wrap_period) next -= wrap_period;
            if (next < num_pages) {
                *out_next = next;
                return 1;
            }
        }
    }
    return safe_step_page(cur, delta, num_pages, out_next);
}

/* Overflow-free signed difference (a - b) when representable in int64_t. */
static inline int safe_diff_i64(uint64_t a, uint64_t b, int64_t *out_delta) {
    if (a >= b) {
        uint64_t diff = a - b;
        if (diff > (uint64_t)INT64_MAX) return 0;
        *out_delta = (int64_t)diff;
        return 1;
    } else {
        uint64_t diff = b - a;
        if (diff > (uint64_t)INT64_MAX) return 0;
        *out_delta = -(int64_t)diff;
        return 1;
    }
}

static inline uint64_t abs_diff_u64(uint64_t a, uint64_t b) {
    return a >= b ? (a - b) : (b - a);
}

static void *alloc_aligned64_zero(size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) return NULL;
    memset(ptr, 0, bytes);
    return ptr;
}

static inline void bloom_add(uint64_t bloom[2], uint64_t pg) {
    uint64_t h = mix64(pg + 0x9e3779b97f4a7c15ULL);
    bloom[0] |= (1ULL << (h & 63u)) | (1ULL << ((h >> 6) & 63u));
    bloom[1] |= (1ULL << ((h >> 12) & 63u)) | (1ULL << ((h >> 18) & 63u));
}

static inline int bloom_test(const uint64_t bloom[2], uint64_t pg) {
    uint64_t h = mix64(pg + 0x9e3779b97f4a7c15ULL);
    uint64_t b0 = (1ULL << (h & 63u)) | (1ULL << ((h >> 6) & 63u));
    uint64_t b1 = (1ULL << ((h >> 12) & 63u)) | (1ULL << ((h >> 18) & 63u));
    return ((bloom[0] & b0) == b0) && ((bloom[1] & b1) == b1);
}

static int already_emitted(const uint64_t *arr, size_t n, uint64_t v) {
    for (size_t i = 0; i < n; i++) {
        if (arr[i] == v) return 1;
    }
    return 0;
}

static inline int64_t ring_get_delta(const int64_t deltas[8], uint8_t head, uint8_t ago) {
    return deltas[(uint8_t)(head - 1u - ago) & 7u];
}

static inline void ring_push_delta(int64_t deltas[8], uint8_t *head, uint8_t *cnt, int64_t d) {
    deltas[*head & 7u] = d;
    *head = (uint8_t)((*head + 1u) & 7u);
    if (*cnt < 8u) (*cnt)++;
}

/* --- Tier 1: Shift-invariant DCPT --- */

static void dcpt_update_key(predictor_t *pred, uint64_t key_hash, int64_t next_d) {
    if (!pred->dcpt_table) return;
    if (next_d == 0 || next_d > INT32_MAX || next_d < INT32_MIN) return;
    int32_t nd = (int32_t)next_d;
    uint32_t set = (uint32_t)(key_hash & (DCPT_SETS - 1u));
    uint32_t tag = (uint32_t)(key_hash >> 32);
    if (tag == 0) tag = 1u;

    dcpt_entry_t *base = &pred->dcpt_table[set * DCPT_WAYS];
    uint32_t now32 = (uint32_t)pred->tick;
    int lru_way = 0;
    uint32_t max_age = 0;
    int have_occupied = 0;
    for (uint32_t w = 0; w < DCPT_WAYS; w++) {
        dcpt_entry_t *e = &base[w];
        if (e->tag == tag) {
            e->last_used = now32;
            if (e->d1 == nd) {
                if (e->conf1 < 15u) e->conf1++;
                if (e->timely1 < 15u) e->timely1++;
            } else if (e->d2 == nd) {
                if (e->conf2 < 15u) e->conf2++;
                /* Sustained secondary hits erode a saturated primary (prevents conf1==15 lock-in). */
                if (e->conf2 >= 8u && e->conf1 > 1u) e->conf1--;
                if (e->timely2 < 15u) e->timely2++;
                if (e->conf2 > e->conf1) {
                    int32_t td = e->d1; e->d1 = e->d2; e->d2 = td;
                    uint8_t tc = e->conf1; e->conf1 = e->conf2; e->conf2 = tc;
                    uint8_t tt = e->timely1; e->timely1 = e->timely2; e->timely2 = tt;
                }
            } else {
                if (e->conf1 <= 1u) {
                    e->d3 = e->d2;
                    e->d2 = e->d1;
                    e->conf2 = e->conf1;
                    e->timely2 = e->timely1;
                    e->d1 = nd;
                    e->conf1 = 1u;
                    e->timely1 = 8u;
                } else if (e->conf2 <= 1u) {
                    e->d3 = e->d2;
                    e->d2 = nd;
                    e->conf2 = 1u;
                    e->timely2 = 8u;
                } else {
                    e->d3 = nd;
                    e->conf2--;
                }
            }
            return;
        }
        if (e->tag == 0) {
            lru_way = (int)w;
            break;
        }
        uint32_t age = now32 - e->last_used;
        if (!have_occupied || age > max_age) {
            max_age = age;
            lru_way = (int)w;
            have_occupied = 1;
        }
    }

    dcpt_entry_t *v = &base[lru_way];
    v->tag = tag;
    v->d1 = nd;
    v->d2 = 0;
    v->d3 = 0;
    v->conf1 = 1u;
    v->conf2 = 0;
    v->timely1 = 8u;
    v->timely2 = 0;
    v->last_used = now32;
}

static int dcpt_lookup_key(const predictor_t *pred,
                           uint64_t key_hash,
                           uint8_t min_conf,
                           int32_t *out_d1,
                           int32_t *out_d2,
                           uint8_t *out_conf1,
                           uint8_t *out_conf2) {
    if (!pred->dcpt_table) return 0;
    uint32_t set = (uint32_t)(key_hash & (DCPT_SETS - 1u));
    uint32_t tag = (uint32_t)(key_hash >> 32);
    if (tag == 0) tag = 1u;

    const dcpt_entry_t *base = &pred->dcpt_table[set * DCPT_WAYS];
    for (uint32_t w = 0; w < DCPT_WAYS; w++) {
        const dcpt_entry_t *e = &base[w];
        if (e->tag == tag && e->conf1 >= min_conf && e->d1 != 0) {
            *out_d1 = e->d1;
            *out_d2 = (e->conf2 >= 2u && e->d2 != 0) ? e->d2 : 0;
            *out_conf1 = e->conf1;
            *out_conf2 = e->conf2;
            return 1;
        }
    }
    return 0;
}

static inline uint64_t dcpt_key3(int64_t d3, int64_t d2, int64_t d1) {
    return hash_pair(hash_pair((uint64_t)d3, (uint64_t)d2), (uint64_t)d1 ^ 0x3333aaaa5555ccccULL);
}

static inline uint64_t dcpt_key2(int64_t d2, int64_t d1) {
    return hash_pair((uint64_t)d2, (uint64_t)d1 ^ 0x2222bbbb6666ddddULL);
}

static void dcpt_train_ring(predictor_t *pred, const int64_t deltas[8], uint8_t head, uint8_t cnt, int64_t new_d) {
    if (cnt >= 3u) {
        dcpt_update_key(pred,
                        dcpt_key3(ring_get_delta(deltas, head, 2),
                                  ring_get_delta(deltas, head, 1),
                                  ring_get_delta(deltas, head, 0)),
                        new_d);
    }
    if (cnt >= 2u) {
        dcpt_update_key(pred,
                        dcpt_key2(ring_get_delta(deltas, head, 1),
                                  ring_get_delta(deltas, head, 0)),
                        new_d);
    }
}

/* --- Tier 2: Bingo 4 MiB Spatial Footprint --- */

static void bingo_pht_commit(predictor_t *pred, uint64_t event_hash, uint64_t fmask, uint64_t dmask) {
    if (!pred->bingo_pht || fmask == 0) return;
    uint32_t set = (uint32_t)(event_hash & (BINGO_PHT_SETS - 1u));
    uint64_t tag48 = (event_hash >> 16) & 0xffffffffffffULL;
    if (tag48 == 0) tag48 = 1ULL;

    bingo_pht_entry_t *base = &pred->bingo_pht[set * BINGO_PHT_WAYS];
    uint8_t now8 = (uint8_t)(pred->tick & 0xffu);
    int victim = 0;
    uint8_t max_age = 0;
    int have_occupied = 0;

    for (uint32_t w = 0; w < BINGO_PHT_WAYS; w++) {
        bingo_pht_entry_t *e = &base[w];
        uint64_t etag = e->tag_meta >> 16;
        if (etag == tag48) {
            uint8_t conf = (uint8_t)((e->tag_meta >> 8) & 0xffu);
            if (conf < 15u) conf++;
            e->mask_prev = e->mask_cur;
            e->mask_cur = fmask;
            e->dirty_mask = dmask & fmask;
            e->tag_meta = (tag48 << 16) | ((uint64_t)conf << 8) | (uint64_t)now8;
            return;
        }
        if (etag == 0) {
            victim = (int)w;
            break;
        }
        uint8_t age = (uint8_t)(now8 - (uint8_t)(e->tag_meta & 0xffu));
        if (!have_occupied || age > max_age) {
            max_age = age;
            victim = (int)w;
            have_occupied = 1;
        }
    }

    bingo_pht_entry_t *v = &base[victim];
    v->tag_meta = (tag48 << 16) | (1ULL << 8) | (uint64_t)now8;
    v->mask_cur = fmask;
    v->mask_prev = fmask;
    v->dirty_mask = dmask & fmask;
}

static inline uint64_t bingo_long_key(uint64_t region_id, uint8_t off, int32_t rdelta) {
    return hash_pair((region_id >> 4) ^ 0xa5a55a5aULL,
                     ((uint64_t)(uint32_t)rdelta << 8) | (uint64_t)off);
}

static inline uint64_t bingo_short_key(uint8_t off, int32_t rdelta) {
    return mix64((((uint64_t)(uint32_t)rdelta << 8) | (uint64_t)off) ^ 0x7171c3c39999ULL);
}

static void bingo_record_access(predictor_t *pred,
                                uint64_t page_idx,
                                int is_write,
                                int32_t rdelta) {
    if (!pred->bingo_agt) return;
    uint64_t rid = page_idx >> 6;
    uint8_t off = (uint8_t)(page_idx & 63u);
    uint64_t bit = 1ULL << off;
    uint32_t idx = (uint32_t)(mix64(rid) & (BINGO_AGT_SIZE - 1u));
    bingo_agt_t *a = &pred->bingo_agt[idx];

    if (a->touches > 0 && a->region_id == rid) {
        a->footprint_mask |= bit;
        if (is_write) a->dirty_mask |= bit;
        a->last_used = (uint32_t)pred->tick;
        if (a->touches < 255u) a->touches++;
        /* Periodically commit active footprints so long-lived regions train PHT promptly. */
        if ((a->touches & 7u) == 0) {
            bingo_pht_commit(pred, bingo_long_key(a->region_id, a->trigger_off, a->trigger_rdelta),
                             a->footprint_mask, a->dirty_mask);
            bingo_pht_commit(pred, bingo_short_key(a->trigger_off, a->trigger_rdelta),
                             a->footprint_mask, a->dirty_mask);
        }
        return;
    }

    if (a->touches >= 2u) {
        bingo_pht_commit(pred, bingo_long_key(a->region_id, a->trigger_off, a->trigger_rdelta),
                         a->footprint_mask, a->dirty_mask);
        bingo_pht_commit(pred, bingo_short_key(a->trigger_off, a->trigger_rdelta),
                         a->footprint_mask, a->dirty_mask);
    }

    a->region_id = rid;
    a->footprint_mask = bit;
    a->dirty_mask = is_write ? bit : 0ULL;
    a->last_used = (uint32_t)pred->tick;
    int32_t clamped_rd = rdelta;
    if (clamped_rd > 32767) clamped_rd = 32767;
    if (clamped_rd < -32768) clamped_rd = -32768;
    a->trigger_rdelta = (int16_t)clamped_rd;
    a->trigger_off = off;
    a->touches = 1u;
}

static int bingo_pht_lookup(const predictor_t *pred, uint64_t event_hash, uint64_t *out_mask, uint8_t *out_conf) {
    if (!pred->bingo_pht) return 0;
    uint32_t set = (uint32_t)(event_hash & (BINGO_PHT_SETS - 1u));
    uint64_t tag48 = (event_hash >> 16) & 0xffffffffffffULL;
    if (tag48 == 0) tag48 = 1ULL;

    const bingo_pht_entry_t *base = &pred->bingo_pht[set * BINGO_PHT_WAYS];
    for (uint32_t w = 0; w < BINGO_PHT_WAYS; w++) {
        const bingo_pht_entry_t *e = &base[w];
        if ((e->tag_meta >> 16) == tag48) {
            uint8_t conf = (uint8_t)((e->tag_meta >> 8) & 0xffu);
            uint64_t m = (conf >= 2u) ? (e->mask_cur & e->mask_prev) : e->mask_cur;
            if (m == 0) m = e->mask_cur;
            *out_mask = m;
            *out_conf = conf;
            return (m != 0);
        }
    }
    return 0;
}

/* --- Tier 3: Full 64-bit 4-way 2-branch IGM-4 --- */

static inline uint32_t igm4_tag24(uint64_t h) {
    uint32_t t = (uint32_t)((h >> 24) & 0xffffffu);
    return t == 0 ? 1u : t;
}

static inline uint32_t igm4_get_tag(uint32_t m) { return m >> 8; }
static inline uint8_t  igm4_get_ca(uint32_t m)  { return (uint8_t)((m >> 5) & 7u); }
static inline uint8_t  igm4_get_cb(uint32_t m)  { return (uint8_t)((m >> 2) & 7u); }
static inline uint8_t  igm4_get_lru(uint32_t m) { return (uint8_t)(m & 3u); }

static inline uint32_t igm4_pack_meta(uint32_t tag, uint8_t ca, uint8_t cb, uint8_t lru) {
    return (tag << 8) | ((uint32_t)(ca & 7u) << 5) |
           ((uint32_t)(cb & 7u) << 2) | (uint32_t)(lru & 3u);
}

static void igm4_update(igm4_pri_set_t *pri_table,
                        igm4_sec_set_t *sec_table,
                        uint32_t mask,
                        uint64_t key_hash,
                        uint64_t next) {
    if (!pri_table || !sec_table) return;
    uint32_t set_idx = (uint32_t)(key_hash & mask);
    uint32_t tag = igm4_tag24(key_hash);
    igm4_pri_set_t *s = &pri_table[set_idx];

    int victim = 0;
    uint8_t min_score = 255u;

    for (int w = 0; w < 4; w++) {
        uint32_t m = s->tag_meta[w];
        uint8_t ca = igm4_get_ca(m);
        if (ca != 0u && igm4_get_tag(m) == tag) {
            uint8_t cb = igm4_get_cb(m);
            uint64_t na = s->next_a[w];

            if (na == next) {
                if (ca < 7u) ca++;
                else if (cb > 0u) cb--;
            } else if (cb > 0u && sec_table[set_idx].next_b[w] == next) {
                uint64_t nb = sec_table[set_idx].next_b[w];
                if (cb < 7u) cb++;
                else if (ca > 1u) ca--; /* Saturated secondary erodes stale primary (prevents ca==cb==7 lock-in) */
                if (cb > ca) {
                    s->next_a[w] = nb;
                    sec_table[set_idx].next_b[w] = na;
                    uint8_t tc = ca; ca = cb; cb = tc;
                }
            } else if (cb == 0u) {
                sec_table[set_idx].next_b[w] = next;
                cb = 1u;
            } else if (cb <= 1u) {
                sec_table[set_idx].next_b[w] = next;
                cb = 1u;
                if (ca > 1u) ca--;
            } else {
                cb--;
                if (ca > 1u) ca--;
            }
            s->tag_meta[w] = igm4_pack_meta(tag, ca, cb, 3u);
            for (int ow = 0; ow < 4; ow++) {
                if (ow != w) {
                    uint32_t om = s->tag_meta[ow];
                    if (igm4_get_ca(om) != 0u && (om & 3u) > 0u) {
                        s->tag_meta[ow] = om - 1u;
                    }
                }
            }
            return;
        }
        if (ca == 0u) {
            victim = w;
            break;
        }
        uint8_t score = (uint8_t)((ca << 2) + igm4_get_lru(m));
        if (score < min_score) {
            min_score = score;
            victim = w;
        }
    }

    /* cb == 0 means sec_table[set_idx].next_b[victim] is inactive; skip cold array write! */
    s->tag_meta[victim] = igm4_pack_meta(tag, 1u, 0u, 3u);
    s->next_a[victim] = next;
}

static int igm4_lookup(const igm4_pri_set_t *pri_table,
                       const igm4_sec_set_t *sec_table,
                       uint32_t mask,
                       uint64_t key_hash,
                       uint8_t min_conf,
                       uint64_t *out_a,
                       uint64_t *out_b,
                       uint8_t *out_ca,
                       uint8_t *out_cb) {
    if (!pri_table || !sec_table) return 0;
    uint32_t set_idx = (uint32_t)(key_hash & mask);
    uint32_t tag = igm4_tag24(key_hash);
    const igm4_pri_set_t *s = &pri_table[set_idx];

    for (int w = 0; w < 4; w++) {
        uint32_t m = s->tag_meta[w];
        uint8_t ca = igm4_get_ca(m);
        if (ca != 0u && ca >= min_conf && igm4_get_tag(m) == tag) {
            *out_a = s->next_a[w];
            *out_ca = ca;
            uint8_t cb = igm4_get_cb(m);
            *out_cb = cb;
            *out_b = (cb >= 1u) ? sec_table[set_idx].next_b[w] : UINT64_MAX;
            return 1;
        }
    }
    return 0;
}

/* --- Tier 4: Pythia-inspired 4-tiling SARSA Bandit --- */

static const uint32_t k_arm_depths[BANDIT_ARMS] = {0u, 2u, 4u, 8u, 16u, 16u, 32u, 16u};

static void bandit_compute_tiles(const substream_t *s, uint32_t max_depth, uint16_t out_tiles[BANDIT_TILINGS]) {
    uint32_t acc_bin = (s->acc_ewma < 307u) ? 0u : (s->acc_ewma < 614u) ? 1u : (s->acc_ewma < 870u) ? 2u : 3u;
    uint32_t tier_bin = s->last_tier & 3u;
    uint32_t depth_bin = (s->current_depth == 0u) ? 0u : (s->current_depth <= 4u) ? 1u : (s->current_depth <= 12u) ? 2u : 3u;
    uint32_t stride_bin = (s->stride_conf >= 3u || s->period_conf >= 3u) ? 1u : 0u;
    uint32_t cap_bin = (max_depth <= 4u) ? 0u : (max_depth <= 16u) ? 1u : 2u;

    uint32_t f0 = (acc_bin << 4) | (tier_bin << 2) | depth_bin;
    uint32_t f1 = (acc_bin << 3) | (stride_bin << 2) | cap_bin;
    uint32_t f2 = (tier_bin << 4) | (depth_bin << 2) | (s->consec_miss & 3u);
    uint32_t f3 = (acc_bin << 5) | (tier_bin << 3) | (stride_bin << 2) | (cap_bin & 3u);

    out_tiles[0] = (uint16_t)((mix64(f0 + 0x1111ULL)) & (BANDIT_TILES - 1u));
    out_tiles[1] = (uint16_t)((mix64(f1 + 0x2222ULL)) & (BANDIT_TILES - 1u));
    out_tiles[2] = (uint16_t)((mix64(f2 + 0x3333ULL)) & (BANDIT_TILES - 1u));
    out_tiles[3] = (uint16_t)((mix64(f3 + 0x4444ULL)) & (BANDIT_TILES - 1u));
}

static int32_t bandit_eval_q(const predictor_t *pred, const uint16_t tiles[BANDIT_TILINGS], uint8_t arm) {
    if (!pred->bandit_q) return 0;
    int32_t sum = 0;
    for (uint32_t t = 0; t < BANDIT_TILINGS; t++) {
        size_t idx = ((size_t)t * BANDIT_TILES + tiles[t]) * BANDIT_ARMS + arm;
        sum += pred->bandit_q[idx];
    }
    return sum;
}

static void bandit_sarsa_update(predictor_t *pred, substream_t *s, int16_t reward) {
    if (!pred->bandit_q || !s->has_last_arm) return;
    uint16_t next_tiles[BANDIT_TILINGS];
    bandit_compute_tiles(s, pred->max_depth, next_tiles);

    int32_t best_next_q = bandit_eval_q(pred, next_tiles, 0u);
    for (uint8_t a = 1u; a < BANDIT_ARMS; a++) {
        int32_t q = bandit_eval_q(pred, next_tiles, a);
        if (q > best_next_q) best_next_q = q;
    }

    int32_t cur_q = bandit_eval_q(pred, s->last_tiles, s->last_arm);
    int32_t td_err = ((int32_t)reward * 16) + (best_next_q / 2) - cur_q;
    int32_t delta = td_err / 64; /* alpha = 1/16 distributed across 4 tilings */
    if (delta == 0 && td_err != 0) delta = (td_err > 0) ? 1 : -1;

    for (uint32_t t = 0; t < BANDIT_TILINGS; t++) {
        size_t idx = ((size_t)t * BANDIT_TILES + s->last_tiles[t]) * BANDIT_ARMS + s->last_arm;
        int32_t nv = (int32_t)pred->bandit_q[idx] + delta;
        if (nv > 16000) nv = 16000;
        if (nv < -16000) nv = -16000;
        pred->bandit_q[idx] = (int16_t)nv;
    }
}

static uint8_t bandit_choose_arm(predictor_t *pred, substream_t *s) {
    if (!pred->bandit_q) return 2u;
    uint16_t tiles[BANDIT_TILINGS];
    bandit_compute_tiles(s, pred->max_depth, tiles);

    /* Explore with epsilon = 1/64 across non-zero arms when unthrottled. */
    pred->rng_state = pred->rng_state * 1664525u + 1013904223u;
    uint8_t best_arm = 2u;
    if ((pred->rng_state & 63u) == 0u) {
        best_arm = (uint8_t)(1u + ((pred->rng_state >> 8) % (BANDIT_ARMS - 1u)));
    } else {
        int32_t best_q = INT32_MIN;
        for (uint8_t a = 1u; a < BANDIT_ARMS; a++) {
            if (k_arm_depths[a] > pred->max_depth && a != 1u) continue;
            int32_t q = bandit_eval_q(pred, tiles, a);
            if (q > best_q) {
                best_q = q;
                best_arm = a;
            }
        }
    }

    for (uint32_t t = 0; t < BANDIT_TILINGS; t++) s->last_tiles[t] = tiles[t];
    s->last_arm = best_arm;
    s->has_last_arm = 1u;
    return best_arm;
}

/* --- MOCKINGJAY-NVMe Eviction & Belady Reuse-Distance Tracker --- */

static void mockingjay_record_access(predictor_t *pred,
                                     uint64_t page_idx,
                                     int is_write,
                                     int is_prefetchable) {
    if (!pred->evict_tab || !pred->rdp_table || !pred->optgen_occ) return;
    pred->access_ticks++;
    uint32_t q_now = (uint32_t)(pred->access_ticks >> 4);
    uint64_t h = mix64(page_idx + 0x7f4a7c159e3779b9ULL);
    uint32_t set = (uint32_t)(h & (EVICT_SETS - 1u));
    evict_entry_t *base = &pred->evict_tab[set * EVICT_WAYS];

    /* Periodic global hit-count aging to prevent stale hotness lock-in. */
    if ((pred->access_ticks & 16383ULL) == 0ULL) {
        uint32_t age_set = (uint32_t)((pred->access_ticks >> 14) & (EVICT_SETS - 1u));
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t idx = ((age_set + s) & (EVICT_SETS - 1u)) * EVICT_WAYS;
            pred->evict_tab[idx].hit_count >>= 1;
            pred->evict_tab[idx + 1u].hit_count >>= 1;
        }
    }

    int slot = -1;
    for (int w = 0; w < (int)EVICT_WAYS; w++) {
        if ((base[w].flags & EVICT_FLAG_VALID) && base[w].page_idx == page_idx) {
            slot = w;
            break;
        }
    }

    if (slot >= 0) {
        evict_entry_t *e = &base[slot];
        uint32_t dq = q_now - e->last_quantum;
        uint16_t r_obs = (dq > 65535u) ? 65535u : (uint16_t)dq;
        e->est_reuse_q = (uint16_t)(((uint32_t)e->est_reuse_q * 3u + r_obs) >> 2);
        e->last_quantum = q_now;
        if (e->hit_count < 255u) e->hit_count++;
        if (is_write) e->flags |= EVICT_FLAG_DIRTY;
        if (is_prefetchable) e->flags |= EVICT_FLAG_PREFETCHABLE;
        else e->flags &= (uint8_t)~EVICT_FLAG_PREFETCHABLE;
        e->flags |= EVICT_FLAG_LRU;
        base[slot ^ 1].flags &= (uint8_t)~EVICT_FLAG_LRU;

        /* Update Mockingjay RDP + OPTgen occupancy vector (only on re-access hits!). */
        uint32_t rdp_idx = (uint32_t)(mix64(page_idx >> 6) & (RDP_SIZE - 1u));
        rdp_entry_t *rdp = &pred->rdp_table[rdp_idx];
        rdp->est_reuse_q = (rdp->samples == 0) ? r_obs :
                           (uint16_t)(((uint32_t)rdp->est_reuse_q * 7u + r_obs) >> 3);
        if (rdp->samples < 255u) rdp->samples++;

        uint32_t cap_q = pred->dram_est_quanta;
        if (dq <= cap_q) {
            uint32_t span = dq < 32u ? dq : 32u;
            int fits = 1;
            for (uint32_t step = 0; step < span; step++) {
                uint32_t oi = (q_now - step) & (OPTGEN_SIZE - 1u);
                if (pred->optgen_occ[oi] >= cap_q) {
                    fits = 0;
                    break;
                }
            }
            if (fits) {
                for (uint32_t step = 0; step < span; step++) {
                    uint32_t oi = (q_now - step) & (OPTGEN_SIZE - 1u);
                    pred->optgen_occ[oi]++;
                }
                if (rdp->friendly_cnt < 15u) rdp->friendly_cnt++;
            } else if (rdp->friendly_cnt > 0) {
                rdp->friendly_cnt--;
            }
        } else if (rdp->friendly_cnt > 0) {
            rdp->friendly_cnt--;
        }
        return;
    }

    /* Fast miss path: only touch rdp_table on sampled misses or evictions (keeps cold miss ~1 L2 line). */
    int v = (base[0].flags & EVICT_FLAG_VALID) == 0 ? 0 :
            (base[1].flags & EVICT_FLAG_VALID) == 0 ? 1 :
            (base[0].hit_count < base[1].hit_count) ? 0 :
            (base[1].hit_count < base[0].hit_count) ? 1 :
            ((base[0].flags & EVICT_FLAG_LRU) == 0 ? 0 : 1);

    uint16_t seed_reuse = 1024u;
    if ((pred->access_ticks & 7ULL) == 0ULL) {
        if ((base[v].flags & EVICT_FLAG_VALID) && base[v].hit_count <= 1u) {
            uint64_t old_pg = base[v].page_idx;
            uint32_t old_rdp_idx = (uint32_t)(mix64(old_pg >> 6) & (RDP_SIZE - 1u));
            rdp_entry_t *old_rdp = &pred->rdp_table[old_rdp_idx];
            old_rdp->est_reuse_q = (uint16_t)(((uint32_t)old_rdp->est_reuse_q * 7u + 4096u) >> 3);
            if (old_rdp->friendly_cnt > 0) old_rdp->friendly_cnt--;
        }
        uint32_t rdp_idx = (uint32_t)(mix64(page_idx >> 6) & (RDP_SIZE - 1u));
        const rdp_entry_t *rdp = &pred->rdp_table[rdp_idx];
        if (rdp->samples >= 2u) seed_reuse = rdp->est_reuse_q;
        pred->optgen_occ[q_now & (OPTGEN_SIZE - 1u)] = 0u;
    }

    evict_entry_t *ne = &base[v];
    ne->page_idx = page_idx;
    ne->last_quantum = q_now;
    ne->est_reuse_q = seed_reuse;
    ne->hit_count = 1u;
    ne->flags = (uint8_t)(EVICT_FLAG_VALID | EVICT_FLAG_LRU |
                          (is_write ? EVICT_FLAG_DIRTY : 0u) |
                          (is_prefetchable ? EVICT_FLAG_PREFETCHABLE : 0u));
    base[v ^ 1].flags &= (uint8_t)~EVICT_FLAG_LRU;
}

/* --- 2-Level TID + Spatial Sub-stream Management --- */

static void init_substream(substream_t *s, uint32_t init_depth) {
    memset(s, 0, sizeof(*s));
    s->current_depth = init_depth;
    s->acc_ewma = 768u; /* 75% neutral warm prior */
    s->tier_acc[0] = 210u;
    s->tier_acc[1] = 185u;
    s->tier_acc[2] = 175u;
    s->tier_acc[3] = 195u;
}

static tid_ctx_t *get_or_alloc_tid(predictor_t *pred, uint32_t tid) {
    uint32_t set = (uint32_t)(mix64(tid) & (TID_SETS - 1u));
    tid_ctx_t *base = &pred->tid_table[set * TID_WAYS];
    int lru = 0;

    for (uint32_t w = 0; w < TID_WAYS; w++) {
        if (base[w].valid && base[w].ptid == tid) {
            base[w].lru_stamp = pred->tick;
            return &base[w];
        }
        if (!base[w].valid) {
            lru = (int)w;
            break;
        }
        if (base[w].lru_stamp < base[lru].lru_stamp) {
            lru = (int)w;
        }
    }

    tid_ctx_t *ctx = &base[lru];
    memset(ctx, 0, sizeof(*ctx));
    ctx->ptid = tid;
    ctx->valid = 1u;
    ctx->lru_stamp = pred->tick;
    for (uint32_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        init_substream(&ctx->subs[k], pred->default_depth);
    }
    return ctx;
}

static const tid_ctx_t *find_tid_const(const predictor_t *pred, uint32_t tid) {
    if (!pred || !pred->tid_table) return NULL;
    uint32_t set = (uint32_t)(mix64(tid) & (TID_SETS - 1u));
    const tid_ctx_t *base = &pred->tid_table[set * TID_WAYS];
    for (uint32_t w = 0; w < TID_WAYS; w++) {
        if (base[w].valid && base[w].ptid == tid) return &base[w];
    }
    return NULL;
}

static int shadow_check(const substream_t *s, uint64_t pg) {
    for (uint8_t i = 0; i < s->shadow_cnt; i++) {
        if (s->shadow_preds[i] == pg) return 1;
    }
    return 0;
}

static uint8_t select_substream(predictor_t *pred,
                                tid_ctx_t *ctx,
                                uint64_t page_idx,
                                int *out_wave_hit,
                                int *out_shadow_hit,
                                int *out_matched_existing) {
    *out_wave_hit = 0;
    *out_shadow_hit = 0;
    *out_matched_existing = 0;

    /* Fast-path: check active_sub first for exact stride/wrap hit (1 branch for single-stream TIDs!). */
    uint8_t act = ctx->active_sub;
    const substream_t *as = &ctx->subs[act];
    if (as->valid && as->current_depth > 0u && as->d_cnt > 0) {
        int64_t d_last = ring_get_delta(as->deltas, as->d_head, 0);
        uint64_t cand = 0;
        if (d_last != 0 && safe_step_wrap(as->last_pg, d_last,
                                          as->wrap_period ? as->wrap_period : pred->num_pages,
                                          pred->num_pages, &cand) &&
            cand == page_idx) {
            *out_matched_existing = 1;
            if (as->has_active_wave && bloom_test(as->wave_bloom, page_idx)) *out_wave_hit = 1;
            return act;
        }
    }

    /* Priority 1: Shadow-probe hit on a throttled sub-stream (exact match). */
    for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        const substream_t *s = &ctx->subs[k];
        if (s->valid && s->current_depth == 0u && s->shadow_cnt > 0 && shadow_check(s, page_idx)) {
            *out_shadow_hit = 1;
            *out_matched_existing = 1;
            return k;
        }
    }

    /* Priority 2: Exact stride or modular-wrap continuation (runs BEFORE probabilistic Bloom!). */
    for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        const substream_t *s = &ctx->subs[k];
        if (s->valid && s->d_cnt > 0) {
            int64_t d_last = ring_get_delta(s->deltas, s->d_head, 0);
            uint64_t cand = 0;
            if (d_last != 0 && safe_step_wrap(s->last_pg, d_last,
                                              s->wrap_period ? s->wrap_period : pred->num_pages,
                                              pred->num_pages, &cand) &&
                cand == page_idx) {
                *out_matched_existing = 1;
                if (s->has_active_wave && bloom_test(s->wave_bloom, page_idx)) *out_wave_hit = 1;
                return k;
            }
        }
    }

    /* Priority 3: Active 128-bit 4-hash Wave-Bloom hit (after exact stride, before spatial proxy!). */
    for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        const substream_t *s = &ctx->subs[k];
        if (s->valid && s->has_active_wave && bloom_test(s->wave_bloom, page_idx)) {
            *out_wave_hit = 1;
            *out_matched_existing = 1;
            return k;
        }
    }

    /* Priority 4: Closest spatial sub-stream within SPATIAL_CAP_RADIUS (16 MiB). */
    int best_k = -1;
    uint64_t best_dist = SPATIAL_CAP_RADIUS + 1ULL;
    for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        const substream_t *s = &ctx->subs[k];
        if (!s->valid) continue;
        uint64_t dist = abs_diff_u64(page_idx, s->last_pg);
        if (dist <= SPATIAL_CAP_RADIUS && dist < best_dist) {
            best_dist = dist;
            best_k = (int)k;
        }
    }
    if (best_k >= 0) {
        *out_matched_existing = 1;
        return (uint8_t)best_k;
    }

    /* Priority 5: First free sub-stream slot, else LRU sub-stream. */
    uint8_t lru_k = 0;
    for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        if (!ctx->subs[k].valid) return k;
        if (ctx->subs[k].last_tick < ctx->subs[lru_k].last_tick) {
            lru_k = k;
        }
    }
    return lru_k;
}

static void record_wave_outcome(predictor_t *pred, substream_t *s, int hit) {
    if (hit) {
        s->consec_miss = 0;
        s->acc_ewma = (uint16_t)(((uint32_t)s->acc_ewma * 7u + 1024u) >> 3);
        uint8_t t = s->last_tier & 3u;
        s->tier_acc[t] = (uint8_t)(((uint32_t)s->tier_acc[t] * 7u + 255u) >> 3);
        if (s->acc_ewma >= 820u && s->current_depth > 0u && s->current_depth < pred->max_depth) {
            uint32_t step = (s->current_depth < 4u) ? 2u : 4u;
            s->current_depth = saturating_add_u32(s->current_depth, step, pred->max_depth);
        }
        bandit_sarsa_update(pred, s, 20);
    } else {
        pred->stats.wave_bloom_misses++;
        if (s->consec_miss < 255u) s->consec_miss++;
        s->acc_ewma = (uint16_t)(((uint32_t)s->acc_ewma * 3u) >> 2);
        uint8_t t = s->last_tier & 3u;
        s->tier_acc[t] = (uint8_t)(((uint32_t)s->tier_acc[t] * 3u) >> 2);
        bandit_sarsa_update(pred, s, -16);
        if (s->consec_miss >= 4u) {
            s->current_depth = 0u;
            s->has_active_wave = 0u;
        } else if (s->consec_miss >= 2u && s->current_depth > 1u) {
            s->current_depth >>= 1;
        }
    }
}

/* --- 4-Tier HYBRID-H4 Candidate Generation --- */

static size_t bingo_emit_mask(predictor_t *pred,
                              uint64_t rid,
                              uint8_t off,
                              uint64_t page_idx,
                              uint64_t fmask,
                              size_t want,
                              uint64_t *out_pages) {
    size_t emitted = 0;
    uint64_t rbase = rid << 6;
    for (uint32_t pass = 0; pass < 2u && emitted < want; pass++) {
        uint64_t sub = (pass == 0) ? (fmask & (~0ULL << (off < 63u ? off + 1u : 63u)))
                                   : (fmask & ((1ULL << off) - 1ULL));
        if (pass == 0 && off == 63u) sub = 0;
        while (sub && emitted < want) {
            uint32_t bit_pos = (uint32_t)__builtin_ctzll(sub);
            sub &= sub - 1ULL;
            uint64_t cand = rbase + bit_pos;
            if (cand >= pred->num_pages || cand == page_idx ||
                already_emitted(out_pages, emitted, cand)) {
                continue;
            }
            out_pages[emitted++] = cand;
            pred->stats.bingo_predictions++;
        }
    }
    return emitted;
}

static size_t generate_candidates(predictor_t *pred,
                                  tid_ctx_t *ctx,
                                  substream_t *s,
                                  uint64_t page_idx,
                                  uint64_t prev_for_chain,
                                  int had_prev_for_chain,
                                  int entered_new_region,
                                  size_t want,
                                  int dual_branch,
                                  uint64_t *out_pages,
                                  uint8_t *out_tier) {
    size_t emitted = 0;
    *out_tier = 0;

    if (!out_pages || want == 0) return 0;
    if (want > MAX_OUT_INTERNAL) want = MAX_OUT_INTERNAL;

    /* Fast-path Tier 0 (pure L1d, 0 L3 accesses!): locked constant or periodic stride
     * beats low-confidence Markov (CE-11c) and avoids L3 probes on strided streams. */
    if (s->d_cnt >= 1u && s->stride_conf >= 3u) {
        int64_t d = ring_get_delta(s->deltas, s->d_head, 0);
        if (d != 0) {
            uint64_t cur = page_idx;
            for (size_t step = 0; step < want && emitted < want; step++) {
                uint64_t cand = 0;
                if (!safe_step_wrap(cur, d, s->wrap_period, pred->num_pages, &cand)) break;
                if (cand == page_idx) break;
                out_pages[emitted++] = cand;
                pred->stats.stride_predictions++;
                cur = cand;
            }
            if (emitted > 0) {
                *out_tier = 0u;
                return emitted;
            }
        }
    }

    if (s->period_conf >= 3u && s->period_k >= 2u && s->period_k <= 4u && s->d_cnt >= s->period_k) {
        uint8_t k = s->period_k;
        int64_t pat[4];
        for (uint8_t j = 0; j < k; j++) {
            pat[j] = ring_get_delta(s->deltas, s->d_head, (uint8_t)(k - 1u - j));
        }
        uint64_t cur = page_idx;
        for (size_t step = 0; step < want && emitted < want; step++) {
            uint64_t cand = 0;
            if (!safe_step_page(cur, pat[step % k], pred->num_pages, &cand)) break;
            if (cand == page_idx || already_emitted(out_pages, emitted, cand)) break;
            out_pages[emitted++] = cand;
            pred->stats.stride_predictions++;
            cur = cand;
        }
        if (emitted > 0) {
            *out_tier = 0u;
            return emitted;
        }
    }

    /* Probe Tier 3 (IGM-4) once cleanly (no discarded double-lookup!). */
    uint64_t igm_a = 0, igm_b = UINT64_MAX;
    uint8_t igm_ca = 0, igm_cb = 0;
    int igm_ord = 0;
    if (had_prev_for_chain &&
        igm4_lookup(pred->igm2_table, pred->igm2_sec, pred->igm2_mask,
                    hash_pair(prev_for_chain, page_idx), 1u,
                    &igm_a, &igm_b, &igm_ca, &igm_cb)) {
        igm_ord = 2;
    } else if (igm4_lookup(pred->igm1_table, pred->igm1_sec, pred->igm1_mask,
                           mix64(page_idx + 0x9e3779b97f4a7c15ULL), 1u,
                           &igm_a, &igm_b, &igm_ca, &igm_cb)) {
        igm_ord = 1;
    }

    /* Probe Tier 1 (3-delta DCPT) only when IGM-4 is not strongly locked Order-2,
     * so a weak Order-1 edge never overrides a locked 3D-stencil DCPT pattern. */
    int32_t probe_d1 = 0, probe_d2 = 0;
    uint8_t dcpt_c1 = 0, dcpt_c2 = 0;
    int dcpt_use_global = 0;
    int dcpt_have_probe = 0;
    if (!(igm_ord == 2 && igm_ca >= 3u)) {
        if (ctx->g_d_cnt >= 3u &&
            dcpt_lookup_key(pred,
                            dcpt_key3(ring_get_delta(ctx->g_deltas, ctx->g_d_head, 2),
                                      ring_get_delta(ctx->g_deltas, ctx->g_d_head, 1),
                                      ring_get_delta(ctx->g_deltas, ctx->g_d_head, 0)),
                            2u, &probe_d1, &probe_d2, &dcpt_c1, &dcpt_c2)) {
            dcpt_use_global = 1;
            dcpt_have_probe = 1;
        } else if (s->d_cnt >= 3u &&
                   dcpt_lookup_key(pred,
                                   dcpt_key3(ring_get_delta(s->deltas, s->d_head, 2),
                                             ring_get_delta(s->deltas, s->d_head, 1),
                                             ring_get_delta(s->deltas, s->d_head, 0)),
                                   2u, &probe_d1, &probe_d2, &dcpt_c1, &dcpt_c2)) {
            dcpt_use_global = 0;
            dcpt_have_probe = 1;
        }
    }

    int dcpt_locked = (dcpt_c1 >= 3u);
    int prefer_igm = (igm_ord > 0 && !dcpt_locked &&
                      (igm_ord == 2 || (s->stride_conf < 2u && s->period_conf < 2u)));

    /* Tier 3: IGM-4 Irregular Graph (Order-2 with Order-1 fallback + optional 2nd branch). */
    if (prefer_igm) {
        uint64_t p_prev = prev_for_chain;
        uint64_t p_curr = page_idx;
        int has_pp = had_prev_for_chain;
        size_t primary_budget = (dual_branch && igm_cb >= 2u && igm_b < pred->num_pages && want >= 4u)
                                    ? (want - want / 3u)
                                    : want;

        for (size_t step = 0; step < primary_budget && emitted < want; step++) {
            uint64_t na = 0, nb = UINT64_MAX;
            uint8_t ca = 0, cb = 0;
            int src = 0;
            if (step == 0) {
                na = igm_a;
                nb = igm_b;
                ca = igm_ca;
                cb = igm_cb;
                src = igm_ord;
            } else if (has_pp &&
                       igm4_lookup(pred->igm2_table, pred->igm2_sec, pred->igm2_mask,
                                   hash_pair(p_prev, p_curr), 1u, &na, &nb, &ca, &cb)) {
                src = 2;
            } else if (igm4_lookup(pred->igm1_table, pred->igm1_sec, pred->igm1_mask,
                                   mix64(p_curr + 0x9e3779b97f4a7c15ULL), 1u, &na, &nb, &ca, &cb)) {
                src = 1;
            }
            if (src == 0 || na >= pred->num_pages || na == page_idx ||
                already_emitted(out_pages, emitted, na)) {
                break;
            }
            out_pages[emitted++] = na;
            if (src == 2) pred->stats.markov2_predictions++;
            else pred->stats.markov1_predictions++;
            p_prev = p_curr;
            p_curr = na;
            has_pp = 1;
        }

        if (emitted < want && igm_cb >= 2u && igm_b < pred->num_pages &&
            igm_b != page_idx && !already_emitted(out_pages, emitted, igm_b)) {
            uint64_t b_prev = page_idx;
            uint64_t b_curr = igm_b;
            out_pages[emitted++] = igm_b;
            if (igm_ord == 2) pred->stats.markov2_predictions++;
            else pred->stats.markov1_predictions++;
            while (emitted < want) {
                uint64_t na = 0, nb = UINT64_MAX;
                uint8_t ca = 0, cb = 0;
                int src = 0;
                if (igm4_lookup(pred->igm2_table, pred->igm2_sec, pred->igm2_mask,
                                hash_pair(b_prev, b_curr), 1u, &na, &nb, &ca, &cb)) {
                    src = 2;
                } else if (igm4_lookup(pred->igm1_table, pred->igm1_sec, pred->igm1_mask,
                                       mix64(b_curr + 0x9e3779b97f4a7c15ULL), 1u, &na, &nb, &ca, &cb)) {
                    src = 1;
                }
                if (src == 0 || na >= pred->num_pages || na == page_idx ||
                    already_emitted(out_pages, emitted, na)) {
                    break;
                }
                out_pages[emitted++] = na;
                if (src == 2) pred->stats.markov2_predictions++;
                else pred->stats.markov1_predictions++;
                b_prev = b_curr;
                b_curr = na;
            }
        }
        if (emitted > 0) {
            *out_tier = 3u;
            return emitted;
        }
    }

    /* Tier 2 (Bingo) on fresh 4 MiB region entry: high-confidence spatial footprint (bconf >= 3)
     * beats tentative warm-up stride (conf 1..2) when Tier 0/1/3 are not locked! */
    uint64_t rid = page_idx >> 6;
    uint8_t off = (uint8_t)(page_idx & 63u);
    uint64_t fmask = 0;
    uint8_t bconf = 0;
    int bhit = 0;
    if (entered_new_region) {
        bhit = bingo_pht_lookup(pred, bingo_long_key(rid, off, s->last_rdelta), &fmask, &bconf);
        if (!bhit || bconf < 2u) {
            uint64_t smask = 0;
            uint8_t sconf = 0;
            if (bingo_pht_lookup(pred, bingo_short_key(off, s->last_rdelta), &smask, &sconf) &&
                sconf > bconf) {
                bhit = 1;
                fmask = smask;
                bconf = sconf;
            }
        }
        if (bhit && bconf >= 3u && !dcpt_locked) {
            emitted = bingo_emit_mask(pred, rid, off, page_idx, fmask, want, out_pages);
            if (emitted > 0) {
                *out_tier = 2u;
                return emitted;
            }
        }
    }

    /* Tier 0 warm-up: early stride (conf 1..2) or periodic stride (conf 2). */
    if (s->d_cnt >= 1u && s->stride_conf >= 1u) {
        int64_t d = ring_get_delta(s->deltas, s->d_head, 0);
        if (d != 0) {
            uint64_t cur = page_idx;
            for (size_t step = 0; step < want && emitted < want; step++) {
                uint64_t cand = 0;
                if (!safe_step_wrap(cur, d, s->wrap_period, pred->num_pages, &cand)) break;
                if (cand == page_idx) break;
                out_pages[emitted++] = cand;
                pred->stats.stride_predictions++;
                cur = cand;
            }
            if (emitted > 0) {
                *out_tier = 0u;
                return emitted;
            }
        }
    }

    if (s->period_conf >= 2u && s->period_k >= 2u && s->period_k <= 4u && s->d_cnt >= s->period_k) {
        uint8_t k = s->period_k;
        int64_t pat[4];
        for (uint8_t j = 0; j < k; j++) {
            pat[j] = ring_get_delta(s->deltas, s->d_head, (uint8_t)(k - 1u - j));
        }
        uint64_t cur = page_idx;
        for (size_t step = 0; step < want && emitted < want; step++) {
            uint64_t cand = 0;
            if (!safe_step_page(cur, pat[step % k], pred->num_pages, &cand)) break;
            if (cand == page_idx || already_emitted(out_pages, emitted, cand)) break;
            out_pages[emitted++] = cand;
            pred->stats.stride_predictions++;
            cur = cand;
        }
        if (emitted > 0) {
            *out_tier = 0u;
            return emitted;
        }
    }

    /* Tier 1: Shift-invariant DCPT (reuses step-0 probe without duplicate lookup!). */
    const int64_t *dring = (dcpt_use_global || s->d_cnt < 2u) ? ctx->g_deltas : s->deltas;
    uint8_t dhead = (dcpt_use_global || s->d_cnt < 2u) ? ctx->g_d_head : s->d_head;
    uint8_t dcnt = (dcpt_use_global || s->d_cnt < 2u) ? ctx->g_d_cnt : s->d_cnt;

    if (dcnt >= 2u) {
        int64_t hist[3] = {
            dcnt >= 3u ? ring_get_delta(dring, dhead, 2) : 0,
            ring_get_delta(dring, dhead, 1),
            ring_get_delta(dring, dhead, 0)
        };
        int have3 = (dcnt >= 3u);
        uint64_t cur = page_idx;

        for (size_t step = 0; step < want && emitted < want; step++) {
            int32_t d1 = 0, d2 = 0;
            uint8_t c1 = 0, c2 = 0;
            int found = 0;
            if (step == 0 && dcpt_have_probe) {
                d1 = probe_d1; d2 = probe_d2; c1 = dcpt_c1; c2 = dcpt_c2;
                found = 1;
            } else {
                if (have3) {
                    found = dcpt_lookup_key(pred, dcpt_key3(hist[0], hist[1], hist[2]), 2u, &d1, &d2, &c1, &c2);
                }
                if (!found) {
                    found = dcpt_lookup_key(pred, dcpt_key2(hist[1], hist[2]), 2u, &d1, &d2, &c1, &c2);
                }
            }
            if (!found || d1 == 0) break;

            uint64_t cand = 0;
            if (!safe_step_page(cur, (int64_t)d1, pred->num_pages, &cand)) break;
            if (cand == page_idx || already_emitted(out_pages, emitted, cand)) break;
            out_pages[emitted++] = cand;
            pred->stats.dcpt_predictions++;

            if (dual_branch && step == 0 && d2 != 0 && c2 >= 2u && emitted < want) {
                uint64_t alt = 0;
                if (safe_step_page(cur, (int64_t)d2, pred->num_pages, &alt) &&
                    alt != page_idx && !already_emitted(out_pages, emitted, alt)) {
                    out_pages[emitted++] = alt;
                    pred->stats.dcpt_predictions++;
                }
            }

            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = (int64_t)d1;
            have3 = 1;
            cur = cand;
        }
    }
    if (emitted > 0) {
        *out_tier = 1u;
        return emitted;
    }

    /* Tier 2 fallback: lower-confidence Bingo (bconf >= 2) on region entry. */
    if (bhit && bconf >= 2u) {
        emitted = bingo_emit_mask(pred, rid, off, page_idx, fmask, want, out_pages);
        if (emitted > 0) {
            *out_tier = 2u;
            return emitted;
        }
    }

    return 0;
}

static size_t emit_for_stream(predictor_t *pred,
                              tid_ctx_t *ctx,
                              substream_t *s,
                              uint64_t page_idx,
                              uint64_t prev_for_chain,
                              int had_prev_for_chain,
                              int entered_new_region,
                              uint64_t *out_pages,
                              size_t max_out) {
    if (!out_pages || max_out == 0 || pred->policy == PRED_POLICY_NONE || pred->max_depth == 0) {
        return 0;
    }

    if (pred->policy == PRED_POLICY_READAHEAD) {
        size_t want = pred->max_depth < max_out ? pred->max_depth : max_out;
        size_t emitted = 0;
        for (size_t k = 1; k <= want && emitted < max_out; k++) {
            uint64_t cand = 0;
            if (!safe_step_page(page_idx, (int64_t)k, pred->num_pages, &cand)) break;
            out_pages[emitted++] = cand;
        }
        pred->stats.predictions_emitted += emitted;
        pred->stats.current_depth = pred->max_depth;
        return emitted;
    }

    /* Zero-I/O Shadow Probing when throttled (current_depth == 0): emit 0 real reads!
     * Ultra-lightweight: check L1d stride first, else single 1-line IGM-1 probe (no 10-miss scan!). */
    if (s->current_depth == 0u) {
        size_t sc = 0;
        if (s->d_cnt >= 1u && s->stride_conf >= 1u) {
            int64_t d = ring_get_delta(s->deltas, s->d_head, 0);
            if (d != 0) {
                uint64_t cur = page_idx;
                for (size_t step = 0; step < 4u && sc < 4u; step++) {
                    uint64_t cand = 0;
                    if (!safe_step_wrap(cur, d, s->wrap_period, pred->num_pages, &cand)) break;
                    if (cand == page_idx) break;
                    s->shadow_preds[sc++] = cand;
                    cur = cand;
                }
            }
        }
        if (sc == 0) {
            uint64_t p_cur = page_idx;
            for (size_t step = 0; step < 4u && sc < 4u; step++) {
                uint64_t na = 0, nb = UINT64_MAX;
                uint8_t ca = 0, cb = 0;
                if (!igm4_lookup(pred->igm1_table, pred->igm1_sec, pred->igm1_mask,
                                 mix64(p_cur + 0x9e3779b97f4a7c15ULL), 1u, &na, &nb, &ca, &cb) ||
                    na >= pred->num_pages || na == page_idx) {
                    break;
                }
                s->shadow_preds[sc++] = na;
                p_cur = na;
            }
        }
        s->shadow_cnt = (uint8_t)sc;
        if (sc > 0) pred->stats.shadow_probes++;
        s->has_active_wave = 0u;
        pred->stats.current_depth = 0u;
        return 0;
    }

    /* Re-evaluate Bandit arm every 16 faults (or on first wave) to keep hot path <100 ns! */
    uint8_t arm = s->has_last_arm ? s->last_arm : 2u;
    if (!s->has_last_arm || ((pred->tick & 15u) == 0u)) {
        arm = bandit_choose_arm(pred, s);
    }
    uint32_t arm_depth = k_arm_depths[arm];
    int dual_branch = (arm == 7u);

    uint32_t want_u32 = s->current_depth;
    if (s->acc_ewma >= 768u && arm_depth > want_u32) {
        want_u32 = arm_depth;
    }
    if (want_u32 > pred->max_depth) want_u32 = pred->max_depth;
    size_t want = want_u32;
    if (want > max_out) want = max_out;
    if (want > MAX_OUT_INTERNAL) want = MAX_OUT_INTERNAL;

    uint8_t tier = 0;
    size_t emitted = generate_candidates(pred, ctx, s, page_idx, prev_for_chain, had_prev_for_chain,
                                         entered_new_region, want, dual_branch, out_pages, &tier);
    if (emitted > 0) {
        s->wave_bloom[0] = 0ULL;
        s->wave_bloom[1] = 0ULL;
        for (size_t i = 0; i < emitted; i++) bloom_add(s->wave_bloom, out_pages[i]);
        s->has_active_wave = 1u;
        s->wave_hit_seen = 0u;
        s->last_tier = tier;
        ctx->ever_emitted = 1u;
        pred->stats.predictions_emitted += emitted;
    } else if (s->last_tier != 2u) {
        s->has_active_wave = 0u;
    }
    pred->stats.current_depth = s->current_depth;
    return emitted;
}

/* --- Public API --- */

predictor_t *predictor_create(pred_policy_t policy,
                              uint64_t num_pages,
                              uint32_t max_depth,
                              uint32_t table_bits) {
    if (!is_valid_policy(policy)) return NULL;
    if (num_pages == 0 || num_pages > (uint64_t)INT64_MAX) return NULL;
    if (table_bits < 10u) table_bits = 10u;
    if (table_bits > 16u) table_bits = 16u; /* Hard cap: <= 12.5 MiB total RAM */

    predictor_t *pred = calloc(1, sizeof(*pred));
    if (!pred) return NULL;
    size_t mem = sizeof(*pred);

    pred->policy = policy;
    pred->num_pages = num_pages;
    pred->max_depth = max_depth;
    pred->rng_state = 0x9e3779b9u;
    if (policy == PRED_POLICY_NONE) {
        pred->default_depth = 0u;
    } else if (policy == PRED_POLICY_READAHEAD) {
        pred->default_depth = max_depth;
    } else {
        pred->default_depth = max_depth >= 4u ? 4u : max_depth;
    }

    uint64_t est_q = (num_pages / 4ULL) >> 4;
    if (est_q < 16ULL) est_q = 16ULL;
    if (est_q > OPTGEN_SIZE - 1u) est_q = OPTGEN_SIZE - 1u;
    pred->dram_est_quanta = (uint32_t)est_q;

    pred->tid_table = calloc(TID_SETS * TID_WAYS, sizeof(tid_ctx_t));
    if (!pred->tid_table) {
        predictor_destroy(pred);
        return NULL;
    }
    mem += (size_t)(TID_SETS * TID_WAYS) * sizeof(tid_ctx_t);

    if (is_hybrid_policy(policy)) {
        /* Order-1 gets 2x sets (up to 131,072 sets = 10 MiB @ 80B/set); Order-2 capped at 8,192 sets (0.625 MiB). */
        uint32_t igm1_sets = 1u << (table_bits + 1u);
        uint32_t igm2_sets = 1u << (table_bits - 1u);
        if (igm2_sets > IGM2_MAX_SETS) igm2_sets = IGM2_MAX_SETS;
        pred->igm1_mask = igm1_sets - 1u;
        pred->igm2_mask = igm2_sets - 1u;

        pred->dcpt_table = calloc(DCPT_SETS * DCPT_WAYS, sizeof(dcpt_entry_t));
        pred->bingo_agt = calloc(BINGO_AGT_SIZE, sizeof(bingo_agt_t));
        pred->bingo_pht = calloc(BINGO_PHT_SETS * BINGO_PHT_WAYS, sizeof(bingo_pht_entry_t));
        pred->igm1_table = alloc_aligned64_zero((size_t)igm1_sets * sizeof(igm4_pri_set_t));
        pred->igm1_sec = alloc_aligned64_zero((size_t)igm1_sets * sizeof(igm4_sec_set_t));
        pred->igm2_table = alloc_aligned64_zero((size_t)igm2_sets * sizeof(igm4_pri_set_t));
        pred->igm2_sec = alloc_aligned64_zero((size_t)igm2_sets * sizeof(igm4_sec_set_t));
        pred->bandit_q = calloc(BANDIT_TILINGS * BANDIT_TILES * BANDIT_ARMS, sizeof(int16_t));
        pred->evict_tab = calloc(EVICT_SETS * EVICT_WAYS, sizeof(evict_entry_t));
        pred->rdp_table = calloc(RDP_SIZE, sizeof(rdp_entry_t));
        pred->optgen_occ = calloc(OPTGEN_SIZE, sizeof(uint32_t));

        if (!pred->dcpt_table || !pred->bingo_agt || !pred->bingo_pht ||
            !pred->igm1_table || !pred->igm1_sec || !pred->igm2_table || !pred->igm2_sec ||
            !pred->bandit_q || !pred->evict_tab || !pred->rdp_table || !pred->optgen_occ) {
            predictor_destroy(pred);
            return NULL;
        }

        mem += (size_t)(DCPT_SETS * DCPT_WAYS) * sizeof(dcpt_entry_t);
        mem += (size_t)BINGO_AGT_SIZE * sizeof(bingo_agt_t);
        mem += (size_t)(BINGO_PHT_SETS * BINGO_PHT_WAYS) * sizeof(bingo_pht_entry_t);
        mem += (size_t)igm1_sets * (sizeof(igm4_pri_set_t) + sizeof(igm4_sec_set_t));
        mem += (size_t)igm2_sets * (sizeof(igm4_pri_set_t) + sizeof(igm4_sec_set_t));
        mem += (size_t)(BANDIT_TILINGS * BANDIT_TILES * BANDIT_ARMS) * sizeof(int16_t);
        mem += (size_t)(EVICT_SETS * EVICT_WAYS) * sizeof(evict_entry_t);
        mem += (size_t)RDP_SIZE * sizeof(rdp_entry_t);
        mem += (size_t)OPTGEN_SIZE * sizeof(uint32_t);
    }

    pred->memory_bytes = mem;
    pred->stats.current_depth = pred->default_depth;
    pred->stats.memory_bytes = mem;
    return pred;
}

void predictor_destroy(predictor_t *pred) {
    if (!pred) return;
    free(pred->tid_table);
    free(pred->dcpt_table);
    free(pred->bingo_agt);
    free(pred->bingo_pht);
    free(pred->igm1_table);
    free(pred->igm1_sec);
    free(pred->igm2_table);
    free(pred->igm2_sec);
    free(pred->bandit_q);
    free(pred->evict_tab);
    free(pred->rdp_table);
    free(pred->optgen_occ);
    free(pred);
}

size_t predictor_observe_tid(predictor_t *pred,
                             uint32_t tid,
                             uint64_t page_idx,
                             int is_write,
                             uint64_t *out_pages,
                             size_t max_out) {
    if (!pred || page_idx >= pred->num_pages) return 0;
    pred->tick++;
    pred->stats.observations++;

    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    ctx->dirty_ewma = (uint16_t)(((uint32_t)ctx->dirty_ewma * 15u + (is_write ? 1024u : 0u)) >> 4);

    if (!is_hybrid_policy(pred->policy)) {
        return emit_for_stream(pred, ctx, &ctx->subs[0], page_idx, 0, 0, 0, out_pages, max_out);
    }

    int wave_hit = 0, shadow_hit = 0, matched_existing = 0;
    uint8_t sk = select_substream(pred, ctx, page_idx, &wave_hit, &shadow_hit, &matched_existing);
    substream_t *s = &ctx->subs[sk];

    /* Handle Zero-I/O Shadow Probing outcome on throttled stream. */
    if (s->valid && s->current_depth == 0u) {
        if (s->shadow_cnt > 0) {
            s->shadow_trials++;
            if (shadow_hit) {
                s->shadow_hits++;
                pred->stats.shadow_hits++;
            }
            if (s->shadow_hits >= 3u) {
                /* Proven predictable at zero NVMe cost -> un-throttle immediately! */
                s->current_depth = pred->default_depth > 0u ? pred->default_depth : 1u;
                if (s->current_depth > pred->max_depth) s->current_depth = pred->max_depth;
                s->consec_miss = 0u;
                s->shadow_hits = 0u;
                s->shadow_trials = 0u;
                s->shadow_cnt = 0u;
                s->acc_ewma = 768u;
                ctx->consec_unpred = 0u;
            } else if (s->shadow_trials >= 8u) {
                s->shadow_hits >>= 1;
                s->shadow_trials >>= 1;
            }
        }
    } else {
        /* Immediate Wave-Bloom feedback attribution (eliminates 85-wave blind spot). */
        if (wave_hit) {
            s->wave_hit_seen = 1u;
            record_wave_outcome(pred, s, 1);
            ctx->consec_unpred = 0u;
        } else if (s->valid && s->has_active_wave && page_idx != s->last_pg) {
            if (s->last_tier == 2u && (page_idx >> 6) == s->last_region) {
                /* Still inside the same 4 MiB Bingo region: wait until region exit to judge wave! */
            } else if (s->wave_hit_seen) {
                /* Previous wave already succeeded; cleanly retire it without a false penalty. */
                s->has_active_wave = 0u;
            } else {
                record_wave_outcome(pred, s, 0);
                s->has_active_wave = 0u;
            }
        } else if (!matched_existing && ctx->ever_emitted) {
            substream_t *prev_s = &ctx->subs[ctx->active_sub];
            if (prev_s->valid && prev_s->has_active_wave) {
                if (prev_s->wave_hit_seen) {
                    prev_s->has_active_wave = 0u;
                } else {
                    record_wave_outcome(pred, prev_s, 0);
                    prev_s->has_active_wave = 0u;
                }
            }
            if (ctx->consec_unpred < 255u) ctx->consec_unpred++;
            if (ctx->consec_unpred >= 4u) {
                for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
                    ctx->subs[k].current_depth = 0u;
                    ctx->subs[k].has_active_wave = 0u;
                }
            }
        }
    }

    int is_duplicate = (ctx->has_global_prev1 && page_idx == ctx->global_prev1);
    int entered_new_region = 0;
    int throttled_rand = (s->valid && s->current_depth == 0u && s->stride_conf == 0u);

    /* Update sub-stream Tier 0 (stride/periodic/wrap) + Tier 1 (DCPT) + Tier 2 (Bingo). */
    if (s->valid && page_idx != s->last_pg) {
        int64_t delta = 0;
        if (safe_diff_i64(page_idx, s->last_pg, &delta)) {
            int wrapped = 0;
            if (s->d_cnt >= 1u && s->stride_conf >= 2u) {
                int64_t d_last = ring_get_delta(s->deltas, s->d_head, 0);
                if (d_last > 0 && delta != d_last) {
                    uint64_t ud = (uint64_t)d_last;
                    uint64_t per = s->wrap_period ? s->wrap_period : pred->num_pages;
                    if (s->last_pg + ud >= per && (s->last_pg + ud) % per == page_idx) {
                        s->wrap_period = per;
                        if (s->stride_conf < 8u) s->stride_conf++;
                        wrapped = 1;
                    }
                }
            }

            if (!wrapped) {
                if (s->d_cnt >= 1u) {
                    int64_t prev_d = ring_get_delta(s->deltas, s->d_head, 0);
                    /* Check if delta continues an active periodic k-stride (e.g. 2D tile +1,+1,+62)
                     * before letting adjacent equal steps (+1,+1) erase period_conf! */
                    int continues_period = (s->period_k >= 2u && s->period_k <= 4u &&
                                            s->period_conf >= 1u && s->d_cnt >= s->period_k &&
                                            delta == ring_get_delta(s->deltas, s->d_head, (uint8_t)(s->period_k - 1u)));
                    if (continues_period) {
                        if (s->period_conf < 8u) s->period_conf++;
                        if (delta != prev_d) {
                            s->stride_conf = (s->stride_conf > 1u) ? (uint8_t)(s->stride_conf - 2u) : 0u;
                        }
                        ctx->consec_unpred = 0u;
                    } else if (delta == prev_d && delta != 0) {
                        if (s->stride_conf < 8u) s->stride_conf++;
                        if (s->stride_conf >= 3u) {
                            s->period_conf = 0u;
                            s->period_k = 0u;
                        }
                        ctx->consec_unpred = 0u;
                    } else {
                        s->stride_conf = (s->stride_conf > 1u) ? (uint8_t)(s->stride_conf - 2u) : 0u;
                        int matched_k = 0;
                        for (uint8_t k = 2u; k <= 4u; k++) {
                            if (s->d_cnt >= k &&
                                delta == ring_get_delta(s->deltas, s->d_head, (uint8_t)(k - 1u)) &&
                                delta != prev_d) {
                                s->period_k = k;
                                s->period_conf = 1u;
                                matched_k = 1;
                                ctx->consec_unpred = 0u;
                                break;
                            }
                        }
                        if (!matched_k && s->period_conf > 0u) {
                            s->period_conf--;
                        }
                    }
                }
                /* Only train DCPT when stream is not already a trivial locked constant stride or throttled noise. */
                if (s->stride_conf < 3u && !throttled_rand) {
                    dcpt_train_ring(pred, s->deltas, s->d_head, s->d_cnt, delta);
                }
                ring_push_delta(s->deltas, &s->d_head, &s->d_cnt, delta);
            }
        }

        uint64_t new_rid = page_idx >> 6;
        if (new_rid != s->last_region) {
            entered_new_region = 1;
            int64_t rdiff = 0;
            if (safe_diff_i64(new_rid, s->last_region, &rdiff)) {
                if (rdiff > 32767) rdiff = 32767;
                if (rdiff < -32768) rdiff = -32768;
                s->last_rdelta = (int32_t)rdiff;
            }
            s->last_region = new_rid;
        }
    } else if (!s->valid) {
        s->valid = 1u;
        s->last_region = page_idx >> 6;
        s->last_rdelta = 0;
        entered_new_region = 1;
    }
    s->last_pg = page_idx;
    s->last_tick = pred->tick;
    ctx->active_sub = sk;

    int locked_t0 = (s->stride_conf >= 3u || s->period_conf >= 3u);
    if (!locked_t0 && !throttled_rand) {
        bingo_record_access(pred, page_idx, is_write, s->last_rdelta);
    }

    /* Update TID-level global delta ring (large-plane 3D stencils) and IGM-4 graph. */
    uint64_t prev_for_chain = 0;
    int had_prev_for_chain = 0;
    if (is_duplicate) {
        /* CE-11 fix: duplicate page_idx == prev1 preserves (prev2, prev1) context! */
        prev_for_chain = ctx->global_prev2;
        had_prev_for_chain = ctx->has_global_prev2;
    } else {
        if (ctx->has_global_prev1 && !locked_t0) {
            if (!throttled_rand) {
                int64_t gd = 0;
                if (safe_diff_i64(page_idx, ctx->global_prev1, &gd)) {
                    if (!matched_existing || s->d_cnt < 2u || gd != ring_get_delta(s->deltas, s->d_head, 0)) {
                        dcpt_train_ring(pred, ctx->g_deltas, ctx->g_d_head, ctx->g_d_cnt, gd);
                    }
                    ring_push_delta(ctx->g_deltas, &ctx->g_d_head, &ctx->g_d_cnt, gd);
                }
                igm4_update(pred->igm1_table, pred->igm1_sec, pred->igm1_mask,
                            mix64(ctx->global_prev1 + 0x9e3779b97f4a7c15ULL),
                            page_idx);
                if (ctx->has_global_prev2) {
                    igm4_update(pred->igm2_table, pred->igm2_sec, pred->igm2_mask,
                                hash_pair(ctx->global_prev2, ctx->global_prev1),
                                page_idx);
                }
            } else {
                /* Always keep updating igm1_table while throttled_rand (0 I/O emitted!) so
                 * Pass-1 learning on clustered/multi-phase graphs is never halted mid-pass. */
                igm4_update(pred->igm1_table, pred->igm1_sec, pred->igm1_mask,
                            mix64(ctx->global_prev1 + 0x9e3779b97f4a7c15ULL),
                            page_idx);
            }
        }
        prev_for_chain = ctx->global_prev1;
        had_prev_for_chain = ctx->has_global_prev1;
        ctx->global_prev2 = ctx->global_prev1;
        ctx->has_global_prev2 = ctx->has_global_prev1;
        ctx->global_prev1 = page_idx;
        ctx->has_global_prev1 = 1u;
    }

    if (!locked_t0 && pred->igm1_table) {
        __builtin_prefetch(&pred->igm1_table[mix64(page_idx + 0x9e3779b97f4a7c15ULL) & pred->igm1_mask], 0, 1);
    }

    int is_prefetchable = (s->current_depth > 0u && s->acc_ewma >= 614u);
    mockingjay_record_access(pred, page_idx, is_write, is_prefetchable);

    return emit_for_stream(pred, ctx, s, page_idx, prev_for_chain, had_prev_for_chain,
                           entered_new_region, out_pages, max_out);
}

/* Replay learned DCPT delta transitions from start_pg to sentinel_page without mutating
 * DCPT confidence counters, so period-5+ stencils stay strictly in phase across sentinel waves. */
static size_t dcpt_replay_to_sentinel(const predictor_t *pred,
                                      const int64_t deltas[8],
                                      uint8_t head,
                                      uint8_t cnt,
                                      uint64_t start_pg,
                                      uint64_t sentinel_page,
                                      uint64_t predicted_prev,
                                      int64_t step_delta,
                                      int have_step_delta,
                                      int64_t out_replay[MAX_OUT_INTERNAL]) {
    if (!pred->dcpt_table || cnt < 2u || start_pg == sentinel_page) return 0;

    int64_t hist[3] = {
        cnt >= 3u ? ring_get_delta(deltas, head, 2) : 0,
        ring_get_delta(deltas, head, 1),
        ring_get_delta(deltas, head, 0)
    };
    int have3 = (cnt >= 3u);
    uint64_t cur = start_pg;
    size_t n = 0;

    for (size_t step = 0; step < MAX_OUT_INTERNAL; step++) {
        int32_t d1 = 0, d2 = 0;
        uint8_t c1 = 0, c2 = 0;
        int found = 0;
        if (have3) {
            found = dcpt_lookup_key(pred, dcpt_key3(hist[0], hist[1], hist[2]), 2u, &d1, &d2, &c1, &c2);
        }
        if (!found) {
            found = dcpt_lookup_key(pred, dcpt_key2(hist[1], hist[2]), 2u, &d1, &d2, &c1, &c2);
        }
        if (!found || d1 == 0) break;

        if (step == 0 && d2 != 0 && c2 >= 2u) {
            uint64_t alt = 0;
            if (safe_step_page(cur, (int64_t)d2, pred->num_pages, &alt) && alt == sentinel_page) {
                out_replay[0] = (int64_t)d2;
                return 1u;
            }
        }

        uint64_t cand = 0;
        if (!safe_step_page(cur, (int64_t)d1, pred->num_pages, &cand)) break;
        out_replay[n++] = (int64_t)d1;

        if (cand == sentinel_page) {
            return n;
        }
        if (cand == predicted_prev && n < MAX_OUT_INTERNAL && have_step_delta && step_delta != 0) {
            int64_t nh0 = hist[1], nh1 = hist[2], nh2 = (int64_t)d1;
            int32_t nd1 = 0, nd2 = 0;
            uint8_t nc1 = 0, nc2 = 0;
            int nf = dcpt_lookup_key(pred, dcpt_key3(nh0, nh1, nh2), 2u, &nd1, &nd2, &nc1, &nc2);
            if (!nf) nf = dcpt_lookup_key(pred, dcpt_key2(nh1, nh2), 2u, &nd1, &nd2, &nc1, &nc2);
            if (!nf || (int64_t)nd1 != step_delta) {
                out_replay[n++] = step_delta;
                return n;
            }
        }

        hist[0] = hist[1];
        hist[1] = hist[2];
        hist[2] = (int64_t)d1;
        have3 = 1;
        cur = cand;
    }
    return 0;
}

size_t predictor_advance_sentinel_tid(predictor_t *pred,
                                      uint32_t tid,
                                      uint64_t sentinel_page,
                                      uint64_t predicted_prev,
                                      int is_write,
                                      uint64_t *out_pages,
                                      size_t max_out) {
    if (!pred || sentinel_page >= pred->num_pages) return 0;
    pred->tick++;
    pred->stats.observations++;

    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    ctx->dirty_ewma = (uint16_t)(((uint32_t)ctx->dirty_ewma * 15u + (is_write ? 1024u : 0u)) >> 4);

    if (!is_hybrid_policy(pred->policy)) {
        return emit_for_stream(pred, ctx, &ctx->subs[0], sentinel_page, 0, 0, 0, out_pages, max_out);
    }

    int wave_hit = 0, shadow_hit = 0, matched_existing = 0;
    uint8_t sk = select_substream(pred, ctx, sentinel_page, &wave_hit, &shadow_hit, &matched_existing);
    if (!matched_existing) sk = ctx->active_sub;
    substream_t *s = &ctx->subs[sk];

    uint64_t prev_s_pg = s->last_pg;
    int prev_s_valid = (int)s->valid;
    uint64_t prev_g_pg = ctx->global_prev1;
    int prev_g_valid = (int)ctx->has_global_prev1;

    int had_prev = (predicted_prev < pred->num_pages && predicted_prev != sentinel_page);
    if (had_prev) {
        ctx->global_prev2 = predicted_prev;
        ctx->has_global_prev2 = 1u;
        int64_t step_delta = 0;
        int have_step_delta = safe_diff_i64(sentinel_page, predicted_prev, &step_delta);

        if (s->period_conf >= 2u && s->period_k >= 2u && s->period_k <= 4u &&
            s->d_cnt >= s->period_k && have_step_delta) {
            /* Keep periodic k-stride (k=2..4) in exact phase across sentinel jumps. */
            uint8_t k = s->period_k;
            int64_t pat[4];
            for (uint8_t j = 0; j < k; j++) {
                pat[j] = ring_get_delta(s->deltas, s->d_head, (uint8_t)(k - 1u - j));
            }
            int match_idx = -1;
            for (uint8_t j = 0; j < k; j++) {
                if (pat[j] == step_delta) {
                    match_idx = (int)j;
                    break;
                }
            }
            if (match_idx >= 0) {
                /* Rotate so pat[match_idx] sits at ring_get_delta(..., 0) (most recent). */
                for (uint8_t j = 0; j < k; j++) {
                    int64_t val = pat[(match_idx + 1u + j) % k];
                    ring_push_delta(s->deltas, &s->d_head, &s->d_cnt, val);
                }
            }
        } else if (s->stride_conf < 3u) {
            /* Advance DCPT delta rings (period 5+ stencils) along the replayed DCPT chain. */
            int64_t replay[MAX_OUT_INTERNAL];
            size_t n_rep = 0;
            if (prev_g_valid && ctx->g_d_cnt >= 2u) {
                n_rep = dcpt_replay_to_sentinel(pred, ctx->g_deltas, ctx->g_d_head, ctx->g_d_cnt,
                                                prev_g_pg, sentinel_page, predicted_prev,
                                                step_delta, have_step_delta, replay);
            }
            if (n_rep == 0 && prev_s_valid && s->d_cnt >= 2u) {
                n_rep = dcpt_replay_to_sentinel(pred, s->deltas, s->d_head, s->d_cnt,
                                                prev_s_pg, sentinel_page, predicted_prev,
                                                step_delta, have_step_delta, replay);
            }
            if (n_rep > 0) {
                for (size_t i = 0; i < n_rep; i++) {
                    ring_push_delta(s->deltas, &s->d_head, &s->d_cnt, replay[i]);
                    ring_push_delta(ctx->g_deltas, &ctx->g_d_head, &ctx->g_d_cnt, replay[i]);
                }
            } else if (s->stride_conf == 0u && s->period_conf == 0u && have_step_delta && step_delta != 0) {
                ring_push_delta(s->deltas, &s->d_head, &s->d_cnt, step_delta);
                ring_push_delta(ctx->g_deltas, &ctx->g_d_head, &ctx->g_d_cnt, step_delta);
            }
        }
    } else {
        ctx->has_global_prev2 = 0u;
    }

    ctx->global_prev1 = sentinel_page;
    ctx->has_global_prev1 = 1u;
    ctx->active_sub = sk;
    ctx->consec_unpred = 0u;

    uint64_t new_rid = sentinel_page >> 6;
    int entered_new_region = 0;
    if (!prev_s_valid) {
        s->valid = 1u;
        s->last_rdelta = 0;
        entered_new_region = 1;
    } else if (new_rid != s->last_region) {
        entered_new_region = 1;
        uint64_t prev_rid = (had_prev && (predicted_prev >> 6) != new_rid)
                                ? (predicted_prev >> 6)
                                : s->last_region;
        int64_t rdiff = 0;
        if (safe_diff_i64(new_rid, prev_rid, &rdiff)) {
            if (rdiff > 32767) rdiff = 32767;
            if (rdiff < -32768) rdiff = -32768;
            s->last_rdelta = (int32_t)rdiff;
        }
    }
    s->last_region = new_rid;
    s->last_pg = sentinel_page;
    s->last_tick = pred->tick;
    if (had_prev && s->has_active_wave) {
        record_wave_outcome(pred, s, 1);
    }

    mockingjay_record_access(pred, sentinel_page, is_write, 1);
    return emit_for_stream(pred, ctx, s, sentinel_page, predicted_prev, had_prev,
                           entered_new_region, out_pages, max_out);
}

void predictor_feedback_tid(predictor_t *pred, uint32_t tid, int was_useful) {
    if (!pred) return;
    if (was_useful) {
        pred->stats.feedback_useful++;
    } else {
        pred->stats.feedback_wasted++;
    }
    if (!is_hybrid_policy(pred->policy)) return;

    pred->tick++;
    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    substream_t *s = &ctx->subs[ctx->active_sub];

    if (was_useful) {
        s->win_useful++;
        s->consec_miss = 0u;
        ctx->consec_unpred = 0u;
        s->acc_ewma = (uint16_t)(((uint32_t)s->acc_ewma * 7u + 1024u) >> 3);
        bandit_sarsa_update(pred, s, 20);
    } else {
        s->win_wasted++;
        s->acc_ewma = (uint16_t)(((uint32_t)s->acc_ewma * 7u) >> 3);
        bandit_sarsa_update(pred, s, -14);
    }

    uint32_t total = (uint32_t)s->win_useful + (uint32_t)s->win_wasted;
    if (total >= 16u) {
        uint32_t pct = ((uint32_t)s->win_useful * 100u) / total;
        if (pct >= 65u) {
            uint32_t step = (s->current_depth < 4u) ? 2u : 4u;
            s->current_depth = saturating_add_u32(s->current_depth, step, pred->max_depth);
        } else if (pct < 20u) {
            s->current_depth = 0u;
            s->has_active_wave = 0u;
        } else if (pct < 40u) {
            s->current_depth >>= 1;
        }
        if (total >= 64u) {
            s->win_useful >>= 1;
            s->win_wasted >>= 1;
        }
    }
    pred->stats.current_depth = s->current_depth;
}

void predictor_note_hit(predictor_t *pred, uint32_t tid, uint64_t page_idx, int is_write) {
    if (!pred || page_idx >= pred->num_pages) return;
    pred->tick++;
    pred->stats.evict_hits_noted++;

    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    ctx->dirty_ewma = (uint16_t)(((uint32_t)ctx->dirty_ewma * 15u + (is_write ? 1024u : 0u)) >> 4);

    if (!is_hybrid_policy(pred->policy)) return;

    substream_t *s = &ctx->subs[ctx->active_sub];
    int is_prefetchable = (s->valid && s->current_depth > 0u && s->acc_ewma >= 700u &&
                           (s->stride_conf >= 3u || s->period_conf >= 3u));
    mockingjay_record_access(pred, page_idx, is_write, is_prefetchable);
    bingo_record_access(pred, page_idx, is_write, s->last_rdelta);
}

float predictor_stream_dirty_ratio(const predictor_t *pred, uint32_t tid) {
    const tid_ctx_t *ctx = find_tid_const(pred, tid);
    if (!ctx) return 0.0f;
    float r = (float)ctx->dirty_ewma / 1024.0f;
    if (r < 0.0f) return 0.0f;
    if (r > 1.0f) return 1.0f;
    return r;
}

int32_t predictor_evict_priority(const predictor_t *pred, uint64_t page_idx) {
    if (!pred || page_idx >= pred->num_pages || !pred->evict_tab || !pred->rdp_table) {
        return 0;
    }

    uint32_t q_now = (uint32_t)(pred->access_ticks >> 4);
    uint64_t h = mix64(page_idx + 0x7f4a7c159e3779b9ULL);
    uint32_t set = (uint32_t)(h & (EVICT_SETS - 1u));
    const evict_entry_t *base = &pred->evict_tab[set * EVICT_WAYS];

    uint32_t rdp_idx = (uint32_t)(mix64(page_idx >> 6) & (RDP_SIZE - 1u));
    const rdp_entry_t *rdp = &pred->rdp_table[rdp_idx];

    for (int w = 0; w < (int)EVICT_WAYS; w++) {
        const evict_entry_t *e = &base[w];
        if ((e->flags & EVICT_FLAG_VALID) && e->page_idx == page_idx) {
            int is_prefetchable = (e->flags & EVICT_FLAG_PREFETCHABLE) != 0;
            uint32_t age_q = q_now - e->last_quantum;
            if (age_q > 4096u) age_q = 4096u;
            int32_t reuse_q = (int32_t)e->est_reuse_q;
            if (reuse_q > 4096) reuse_q = 4096;

            /*
             * Prefetch-Aware Asymmetric Belady score (higher = evict sooner):
             *  - Hot unpredictable pages (high hit_count, low reuse_q, !prefetchable)
             *    score strongly negative (pinned in DRAM).
             *  - Streaming / scan pages (hit_count <= 1, high reuse_q, prefetchable)
             *    score strongly positive (evicted first -> scan resistance!).
             */
            int32_t hit_bonus = (int32_t)e->hit_count * 256;
            if (hit_bonus > 12000) hit_bonus = 12000;
            int32_t score = reuse_q * 2 + (int32_t)age_q - hit_bonus;
            if (is_prefetchable) {
                score += 2048; /* Easily refetched on reload -> cheaper to evict */
            }
            if (rdp->samples >= 2u) {
                if (rdp->friendly_cnt >= 8u) score -= 1024;
                else if (rdp->friendly_cnt <= 2u && e->hit_count <= 1u) score += 2048;
            }
            return score;
        }
    }

    /* Not in hot evict_tab: fall back to region Mockingjay RDP (higher reuse = evict sooner). */
    if (rdp->samples >= 2u) {
        int32_t r = (int32_t)(rdp->est_reuse_q > 4096u ? 4096u : rdp->est_reuse_q);
        return r + (rdp->friendly_cnt >= 8u ? -512 : 1536);
    }
    return 1024; /* Unknown cold page -> prefer evicting over tracked hot pages */
}

/* Legacy single-stream wrappers (tid = 0, is_write = 0). */

size_t predictor_observe_and_predict(predictor_t *pred,
                                     uint64_t page_idx,
                                     uint64_t *out_pages,
                                     size_t max_out) {
    return predictor_observe_tid(pred, 0u, page_idx, 0, out_pages, max_out);
}

size_t predictor_advance_sentinel(predictor_t *pred,
                                  uint64_t sentinel_page,
                                  uint64_t predicted_prev,
                                  uint64_t *out_pages,
                                  size_t max_out) {
    return predictor_advance_sentinel_tid(pred, 0u, sentinel_page, predicted_prev, 0, out_pages, max_out);
}

void predictor_feedback(predictor_t *pred, int was_useful) {
    predictor_feedback_tid(pred, 0u, was_useful);
}

void predictor_reset_stats(predictor_t *pred) {
    if (!pred) return;
    uint32_t cur_d = pred->stats.current_depth;
    size_t mem = pred->memory_bytes;
    memset(&pred->stats, 0, sizeof(pred->stats));
    pred->stats.current_depth = cur_d;
    pred->stats.memory_bytes = mem;
}

void predictor_get_stats(const predictor_t *pred, predictor_stats_t *out_stats) {
    if (!pred || !out_stats) return;
    *out_stats = pred->stats;
}
