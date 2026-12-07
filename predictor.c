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
 *   - Tier 1 (DCPT)       : 8192x2-way shift-invariant 3/2-delta correlation
 *   - Tier 2 (Bingo)      : 256-entry AGT + 4096x4-way PHT (4 MiB spatial footprints)
 *   - Tier 3 (IGM-4)      : Split hot/cold 64-bit 4-way 2-branch Order-1 + Order-2 graph
 *   - Tier 4 (Bandit)     : 4-tiling x 128-tile x 6-arm L1d-resident SARSA depth control
 *   - Immediate Feedback  : Per-stream 128-bit Wave-Bloom + Zero-I/O Shadow Probing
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
#define BANDIT_TILES        128u   /* Max direct-indexed feature value is 126 < 128 */
#define BANDIT_ARMS         6u
#define BANDIT_ARM_DEFAULT  1u     /* depth=4 */
#define BANDIT_ARM_DUAL     5u     /* depth=16 + dual-branch */
#define EVICT_SETS          8192u
#define EVICT_WAYS          2u
#define RDP_SIZE            32768u
#define OPTGEN_SIZE         4096u
#define EVICT_FLAG_LRU          1u
#define EVICT_FLAG_PREFETCHABLE 2u
#define EVICT_FLAG_VALID        8u
#define MAX_OUT_INTERNAL    64u

/* --- Compact table entries & internal query types --- */

typedef struct { int64_t v[8]; uint8_t head, cnt; } delta_ring_t;
typedef struct { int32_t d1, d2; uint8_t c1, c2; } dcpt_hit_t;
typedef struct { uint64_t a, b; uint8_t ca, cb; } igm4_hit_t;

typedef struct {
    uint32_t tag;
    int32_t  d1, d2;
    uint8_t  conf1, conf2, lru;
} dcpt_entry_t; /* 16B; 2 ways = 32B */
_Static_assert(sizeof(dcpt_entry_t) == 16, "dcpt_entry_t must be 16 bytes");

typedef struct {
    uint64_t region_id, footprint_mask;
    int16_t  trigger_rdelta;
    uint8_t  trigger_off, touches;
} bingo_agt_t; /* 24B */
_Static_assert(sizeof(bingo_agt_t) == 24, "bingo_agt_t must be 24 bytes");

typedef struct {
    uint64_t tag_meta;  /* [63:16] 48-bit tag | [15:8] conf | [7:0] lru */
    uint64_t mask_cur;  /* Latest 64-folio spatial footprint */
    uint64_t mask_prev; /* Prior generation footprint (noise filter) */
} bingo_pht_entry_t; /* 24B */
_Static_assert(sizeof(bingo_pht_entry_t) == 24, "bingo_pht_entry_t must be 24 bytes");

/* Split hot primary (48B/set) + cold secondary (32B/set, untouched when cb == 0)
 * preserving full 64-bit LA57 successors ([0, INT64_MAX)) with 64B alignment. */
typedef struct {
    uint32_t tag_meta[4]; /* [31:8] 24-bit tag | [7:5] ca (0=empty) | [4:2] cb | [1:0] lru */
    uint64_t next_a[4];
} igm4_pri_set_t;
_Static_assert(sizeof(igm4_pri_set_t) == 48, "igm4_pri_set_t must be 48 bytes");

typedef struct { uint64_t next_b[4]; } igm4_sec_set_t;
_Static_assert(sizeof(igm4_sec_set_t) == 32, "igm4_sec_set_t must be 32 bytes");

typedef struct { igm4_pri_set_t *pri; igm4_sec_set_t *sec; uint32_t mask; } igm4_table_t;

typedef struct {
    uint64_t page_idx;      /* Untruncated page index in [0, INT64_MAX) */
    uint32_t last_quantum;
    uint16_t est_reuse_q;   /* EWMA reuse distance in quanta */
    uint8_t  hit_count;     /* Saturating access count (aged on global epoch) */
    uint8_t  flags;         /* [3] valid | [1] prefetchable | [0] lru */
} evict_entry_t;
_Static_assert(sizeof(evict_entry_t) == 16, "evict_entry_t must be 16 bytes");

typedef struct {
    uint16_t est_reuse_q;
    uint8_t  friendly_cnt;  /* OPTgen cache-friendly counter (0..15) */
    uint8_t  samples;
} rdp_entry_t;
_Static_assert(sizeof(rdp_entry_t) == 4, "rdp_entry_t must be 4 bytes");

typedef struct {
    uint64_t     last_pg, wrap_period, last_tick, last_region;
    uint64_t     wave_bloom[2], shadow_preds[4];
    delta_ring_t ring;
    uint32_t     current_depth;
    int32_t      last_rdelta;
    uint16_t     win_useful, win_wasted, acc_ewma;
    uint8_t      last_tiles[BANDIT_TILINGS];
    uint8_t      valid, stride_conf, period_k, period_conf;
    uint8_t      consec_miss, has_active_wave, wave_hit_seen;
    uint8_t      shadow_cnt, shadow_hits, shadow_trials;
    uint8_t      last_arm, has_last_arm, last_tier;
} substream_t;

typedef struct {
    uint64_t     lru_stamp, global_prev1, global_prev2;
    delta_ring_t g_ring;
    uint32_t     ptid;
    uint16_t     dirty_ewma;
    uint8_t      valid, active_sub, has_global_prev1, has_global_prev2, ever_emitted, consec_unpred;
    substream_t  subs[SUBSTREAMS_PER_TID];
} tid_ctx_t;

struct predictor {
    pred_policy_t      policy;
    uint64_t           num_pages, tick, access_ticks;
    uint32_t           max_depth, default_depth, rng_state, dram_est_quanta;
    uint32_t           tid_mask, dcpt_mask, bingo_agt_mask, bingo_pht_mask;
    uint32_t           evict_mask, rdp_mask, optgen_mask;
    tid_ctx_t         *tid_table;
    dcpt_entry_t      *dcpt_table;
    bingo_agt_t       *bingo_agt;
    bingo_pht_entry_t *bingo_pht;
    igm4_table_t       igm1, igm2;
    int16_t           *bandit_q;
    evict_entry_t     *evict_tab;
    rdp_entry_t       *rdp_table;
    uint32_t          *optgen_occ;
    predictor_stats_t  stats;
};

/* --- Pure hash, overflow-free math, allocation, and ring helpers --- */

static inline int is_valid_policy(pred_policy_t p) {
    return p == PRED_POLICY_NONE || p == PRED_POLICY_READAHEAD ||
           p == PRED_POLICY_PREDICTIVE || p == PRED_POLICY_HYBRID_H4;
}
static inline int is_hybrid_policy(pred_policy_t p) { return p == PRED_POLICY_PREDICTIVE || p == PRED_POLICY_HYBRID_H4; }
static inline uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline uint64_t hash_pair(uint64_t a, uint64_t b) { return mix64(a ^ mix64(b + 0x517cc1b727220a95ULL)); }
static inline uint64_t igm1_key(uint64_t pg)             { return mix64(pg + 0x9e3779b97f4a7c15ULL); }
static inline uint64_t abs_diff_u64(uint64_t a, uint64_t b) { return a >= b ? (a - b) : (b - a); }
static inline uint32_t min_u32(uint32_t a, uint32_t b)   { return a < b ? a : b; }
static inline int16_t  clamp_i16(int64_t v)              { return v > 32767 ? 32767 : (v < -32768 ? -32768 : (int16_t)v); }
static inline uint16_t ewma_u16(uint16_t cur, uint32_t sample, uint32_t shift) {
    return (uint16_t)((((uint32_t)cur << shift) - cur + sample) >> shift);
}
static inline uint32_t saturating_add_u32(uint32_t v, uint32_t step, uint32_t cap) {
    return (v >= cap || cap - v <= step) ? cap : (v + step);
}

/* Overflow-free step: computes cur + delta within [0, num_pages). */
static inline int safe_step_page(uint64_t cur, int64_t delta, uint64_t num_pages, uint64_t *out) {
    if (delta >= 0) {
        uint64_t ud = (uint64_t)delta;
        if (ud >= num_pages || cur >= num_pages - ud) return 0;
        *out = cur + ud;
        return 1;
    }
    uint64_t mag = (uint64_t)(-(delta + 1)) + 1ULL;
    if (mag > cur) return 0;
    *out = cur - mag;
    return (*out < num_pages);
}

/* Overflow-free modular wrap step for positive stride within [0, wrap_period). */
static inline int safe_step_wrap(uint64_t cur, int64_t delta, uint64_t wrap_period,
                                 uint64_t num_pages, uint64_t *out) {
    if (wrap_period > 0 && wrap_period <= num_pages && delta > 0) {
        uint64_t ud = (uint64_t)delta;
        if (ud < wrap_period && cur < wrap_period) {
            uint64_t next = cur + ud;
            if (next >= wrap_period) next -= wrap_period;
            if (next < num_pages) { *out = next; return 1; }
        }
    }
    return safe_step_page(cur, delta, num_pages, out);
}

static inline int safe_diff_i64(uint64_t a, uint64_t b, int64_t *out) {
    uint64_t diff = abs_diff_u64(a, b);
    if (diff > (uint64_t)INT64_MAX) return 0;
    *out = (a >= b) ? (int64_t)diff : -(int64_t)diff;
    return 1;
}

static void *alloc_aligned64_acct(size_t n, size_t sz, size_t *mem) {
    void *ptr = NULL;
    size_t bytes = n * sz;
    if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) return NULL;
    memset(ptr, 0, bytes);
    *mem += bytes;
    return ptr;
}

static inline void bloom_add(uint64_t bloom[2], uint64_t pg) {
    uint64_t h = igm1_key(pg);
    bloom[0] |= (1ULL << (h & 63u)) | (1ULL << ((h >> 6) & 63u));
    bloom[1] |= (1ULL << ((h >> 12) & 63u)) | (1ULL << ((h >> 18) & 63u));
}

static inline int bloom_test(const uint64_t bloom[2], uint64_t pg) {
    uint64_t h = igm1_key(pg);
    uint64_t b0 = (1ULL << (h & 63u)) | (1ULL << ((h >> 6) & 63u));
    uint64_t b1 = (1ULL << ((h >> 12) & 63u)) | (1ULL << ((h >> 18) & 63u));
    return ((bloom[0] & b0) == b0) && ((bloom[1] & b1) == b1);
}

static inline int already_emitted(const uint64_t *arr, size_t n, uint64_t v) {
    for (size_t i = 0; i < n; i++) if (arr[i] == v) return 1;
    return 0;
}

static inline int64_t ring_get(const delta_ring_t *r, uint8_t ago) { return r->v[(uint8_t)(r->head - 1u - ago) & 7u]; }
static inline void ring_push(delta_ring_t *r, int64_t d) {
    r->v[r->head & 7u] = d;
    r->head = (uint8_t)((r->head + 1u) & 7u);
    if (r->cnt < 8u) r->cnt++;
}

/* --- Tier 1: Shift-invariant DCPT --- */

static inline uint64_t dcpt_key3(int64_t d3, int64_t d2, int64_t d1) {
    return hash_pair(hash_pair((uint64_t)d3, (uint64_t)d2), (uint64_t)d1 ^ 0x3333aaaa5555ccccULL);
}
static inline uint64_t dcpt_key2(int64_t d2, int64_t d1) { return hash_pair((uint64_t)d2, (uint64_t)d1 ^ 0x2222bbbb6666ddddULL); }
static inline uint32_t dcpt_tag32(uint64_t h) { uint32_t t = (uint32_t)(h >> 32); return t ? t : 1u; }

static void dcpt_update_key(predictor_t *pred, uint64_t key_hash, int64_t next_d) {
    if (!pred->dcpt_table || next_d == 0 || next_d > INT32_MAX || next_d < INT32_MIN) return;
    int32_t nd = (int32_t)next_d;
    uint32_t tag = dcpt_tag32(key_hash);
    dcpt_entry_t *base = &pred->dcpt_table[(key_hash & pred->dcpt_mask) * DCPT_WAYS];

    for (uint32_t w = 0; w < DCPT_WAYS; w++) {
        dcpt_entry_t *e = &base[w];
        if (e->tag != tag) continue;
        e->lru = 1u;
        base[w ^ 1u].lru = 0u;
        if (e->d1 == nd) {
            if (e->conf1 < 15u) e->conf1++;
        } else if (e->d2 == nd) {
            if (e->conf2 < 15u) e->conf2++;
            /* M11: sustained secondary hits erode saturated primary (prevents conf1==15 lock-in). */
            if (e->conf2 >= 8u && e->conf1 > 1u) e->conf1--;
            if (e->conf2 > e->conf1) {
                int32_t td = e->d1; e->d1 = e->d2; e->d2 = td;
                uint8_t tc = e->conf1; e->conf1 = e->conf2; e->conf2 = tc;
            }
        } else if (e->conf1 <= 1u) {
            e->d2 = e->d1; e->conf2 = e->conf1; e->d1 = nd; e->conf1 = 1u;
        } else if (e->conf2 <= 1u) {
            e->d2 = nd; e->conf2 = 1u;
        } else {
            e->conf2--;
        }
        return;
    }
    uint32_t v = (base[0].tag == 0) ? 0u : (base[1].tag == 0) ? 1u : (base[0].lru == 0u ? 0u : 1u);
    base[v] = (dcpt_entry_t){ .tag = tag, .d1 = nd, .conf1 = 1u, .lru = 1u };
    base[v ^ 1u].lru = 0u;
}

static int dcpt_lookup_key(const predictor_t *pred, uint64_t key_hash, dcpt_hit_t *out) {
    if (!pred->dcpt_table) return 0;
    uint32_t tag = dcpt_tag32(key_hash);
    const dcpt_entry_t *base = &pred->dcpt_table[(key_hash & pred->dcpt_mask) * DCPT_WAYS];
    for (uint32_t w = 0; w < DCPT_WAYS; w++) {
        const dcpt_entry_t *e = &base[w];
        if (e->tag == tag && e->conf1 >= 2u && e->d1 != 0) {
            *out = (dcpt_hit_t){ e->d1, (e->conf2 >= 2u && e->d2 != 0) ? e->d2 : 0, e->conf1, e->conf2 };
            return 1;
        }
    }
    return 0;
}

static inline void dcpt_hist_init(const delta_ring_t *r, int64_t hist[3], int *have3) {
    *have3 = (r->cnt >= 3u);
    hist[0] = *have3 ? ring_get(r, 2) : 0; hist[1] = ring_get(r, 1); hist[2] = ring_get(r, 0);
}
static inline void dcpt_hist_push(int64_t hist[3], int *have3, int64_t d) {
    hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = d; *have3 = 1;
}
static inline int dcpt_lookup_hist(const predictor_t *pred, const int64_t hist[3], int have3, dcpt_hit_t *out) {
    return (have3 && dcpt_lookup_key(pred, dcpt_key3(hist[0], hist[1], hist[2]), out)) ||
           dcpt_lookup_key(pred, dcpt_key2(hist[1], hist[2]), out);
}
static inline int dcpt_probe3(const predictor_t *pred, const delta_ring_t *r, dcpt_hit_t *out) {
    return r->cnt >= 3u && dcpt_lookup_key(pred, dcpt_key3(ring_get(r, 2), ring_get(r, 1), ring_get(r, 0)), out);
}
static void dcpt_train_ring(predictor_t *pred, const delta_ring_t *r, int64_t new_d) {
    if (r->cnt >= 3u) dcpt_update_key(pred, dcpt_key3(ring_get(r, 2), ring_get(r, 1), ring_get(r, 0)), new_d);
    if (r->cnt >= 2u) dcpt_update_key(pred, dcpt_key2(ring_get(r, 1), ring_get(r, 0)), new_d);
}

/* Replay learned DCPT transitions from start_pg to sentinel_page without mutating
 * confidence counters, keeping period-5+ stencils strictly in phase across waves. */
static size_t dcpt_replay_to_sentinel(const predictor_t *pred, const delta_ring_t *r,
                                      uint64_t start_pg, uint64_t sentinel_page,
                                      uint64_t predicted_prev, int64_t step_delta,
                                      int have_step_delta, int64_t out_replay[MAX_OUT_INTERNAL]) {
    if (!pred->dcpt_table || r->cnt < 2u || start_pg == sentinel_page) return 0;
    int64_t hist[3];
    int have3 = 0;
    dcpt_hist_init(r, hist, &have3);
    uint64_t cur = start_pg;
    size_t n = 0;

    for (size_t step = 0; step < MAX_OUT_INTERNAL; step++) {
        dcpt_hit_t h;
        if (!dcpt_lookup_hist(pred, hist, have3, &h) || h.d1 == 0) break;
        if (step == 0 && h.d2 != 0 && h.c2 >= 2u) {
            uint64_t alt = 0;
            if (safe_step_page(cur, (int64_t)h.d2, pred->num_pages, &alt) && alt == sentinel_page) {
                out_replay[0] = (int64_t)h.d2;
                return 1u;
            }
        }
        uint64_t cand = 0;
        if (!safe_step_page(cur, (int64_t)h.d1, pred->num_pages, &cand)) break;
        out_replay[n++] = (int64_t)h.d1;
        if (cand == sentinel_page) return n;

        dcpt_hist_push(hist, &have3, (int64_t)h.d1);
        if (cand == predicted_prev && n < MAX_OUT_INTERNAL && have_step_delta && step_delta != 0) {
            dcpt_hit_t nh;
            if (!dcpt_lookup_hist(pred, hist, 1, &nh) || (int64_t)nh.d1 != step_delta) {
                out_replay[n++] = step_delta;
                return n;
            }
        }
        cur = cand;
    }
    return 0;
}

/* --- Tier 2: Bingo 4 MiB Spatial Footprint --- */

static inline uint64_t bingo_long_key(uint64_t rid, uint8_t off, int32_t rdelta) {
    return hash_pair((rid >> 4) ^ 0xa5a55a5aULL, ((uint64_t)(uint32_t)rdelta << 8) | (uint64_t)off);
}
static inline uint64_t bingo_short_key(uint8_t off, int32_t rdelta) {
    return mix64((((uint64_t)(uint32_t)rdelta << 8) | (uint64_t)off) ^ 0x7171c3c39999ULL);
}
static inline uint64_t bingo_tag48(uint64_t h) { uint64_t t = h >> 16; return t ? t : 1ULL; }

static void bingo_pht_commit(predictor_t *pred, uint64_t event_hash, uint64_t fmask) {
    if (!pred->bingo_pht || fmask == 0) return;
    uint64_t tag48 = bingo_tag48(event_hash);
    bingo_pht_entry_t *base = &pred->bingo_pht[(event_hash & pred->bingo_pht_mask) * BINGO_PHT_WAYS];
    uint8_t now8 = (uint8_t)(pred->tick & 0xffu), max_age = 0;
    int victim = 0, have_occ = 0;

    for (uint32_t w = 0; w < BINGO_PHT_WAYS; w++) {
        bingo_pht_entry_t *e = &base[w];
        uint64_t etag = e->tag_meta >> 16;
        if (etag == tag48) {
            uint8_t conf = (uint8_t)((e->tag_meta >> 8) & 0xffu);
            if (conf < 15u) conf++;
            e->mask_prev = e->mask_cur; e->mask_cur = fmask;
            e->tag_meta = (tag48 << 16) | ((uint64_t)conf << 8) | (uint64_t)now8;
            return;
        }
        if (etag == 0) { victim = (int)w; break; }
        uint8_t age = (uint8_t)(now8 - (uint8_t)(e->tag_meta & 0xffu));
        if (!have_occ || age > max_age) { max_age = age; victim = (int)w; have_occ = 1; }
    }
    base[victim] = (bingo_pht_entry_t){ (tag48 << 16) | (1ULL << 8) | (uint64_t)now8, fmask, fmask };
}

static inline void bingo_commit_agt(predictor_t *pred, const bingo_agt_t *a) {
    bingo_pht_commit(pred, bingo_long_key(a->region_id, a->trigger_off, a->trigger_rdelta), a->footprint_mask);
    bingo_pht_commit(pred, bingo_short_key(a->trigger_off, a->trigger_rdelta), a->footprint_mask);
}

static void bingo_record_access(predictor_t *pred, uint64_t page_idx, int32_t rdelta) {
    if (!pred->bingo_agt) return;
    uint64_t rid = page_idx >> 6, bit = 1ULL << (page_idx & 63u);
    bingo_agt_t *a = &pred->bingo_agt[mix64(rid) & pred->bingo_agt_mask];

    if (a->touches > 0 && a->region_id == rid) {
        a->footprint_mask |= bit;
        if (a->touches < 255u) a->touches++;
        if ((a->touches & 7u) == 0) bingo_commit_agt(pred, a);
        return;
    }
    if (a->touches >= 2u) bingo_commit_agt(pred, a);
    *a = (bingo_agt_t){ rid, bit, clamp_i16(rdelta), (uint8_t)(page_idx & 63u), 1u };
}

static int bingo_pht_lookup(const predictor_t *pred, uint64_t event_hash, uint64_t *out_mask, uint8_t *out_conf) {
    if (!pred->bingo_pht) return 0;
    uint64_t tag48 = bingo_tag48(event_hash);
    const bingo_pht_entry_t *base = &pred->bingo_pht[(event_hash & pred->bingo_pht_mask) * BINGO_PHT_WAYS];
    for (uint32_t w = 0; w < BINGO_PHT_WAYS; w++) {
        const bingo_pht_entry_t *e = &base[w];
        if ((e->tag_meta >> 16) != tag48) continue;
        uint8_t conf = (uint8_t)((e->tag_meta >> 8) & 0xffu);
        uint64_t m = (conf >= 2u) ? (e->mask_cur & e->mask_prev) : e->mask_cur;
        *out_mask = m ? m : e->mask_cur;
        *out_conf = conf;
        return (*out_mask != 0);
    }
    return 0;
}

static int bingo_pht_probe(const predictor_t *pred, uint64_t rid, uint8_t off, int32_t rdelta,
                           uint64_t *out_mask, uint8_t *out_conf) {
    uint64_t fmask = 0, smask = 0;
    uint8_t bconf = 0, sconf = 0;
    int hit = bingo_pht_lookup(pred, bingo_long_key(rid, off, rdelta), &fmask, &bconf);
    if ((!hit || bconf < 2u) &&
        bingo_pht_lookup(pred, bingo_short_key(off, rdelta), &smask, &sconf) && sconf > bconf) {
        hit = 1; fmask = smask; bconf = sconf;
    }
    *out_mask = fmask; *out_conf = bconf;
    return hit;
}

static size_t bingo_emit_mask(predictor_t *pred, uint64_t rid, uint8_t off, uint64_t page_idx,
                              uint64_t fmask, size_t want, uint64_t *out_pages) {
    size_t emitted = 0;
    uint64_t rbase = rid << 6;
    for (uint32_t pass = 0; pass < 2u && emitted < want; pass++) {
        uint64_t sub = (pass == 0) ? (off < 63u ? (fmask & (~0ULL << (off + 1u))) : 0ULL)
                                   : (fmask & ((1ULL << off) - 1ULL));
        while (sub && emitted < want) {
            uint64_t cand = rbase + (uint32_t)__builtin_ctzll(sub);
            sub &= sub - 1ULL;
            if (cand >= pred->num_pages || cand == page_idx || already_emitted(out_pages, emitted, cand)) continue;
            out_pages[emitted++] = cand;
        }
    }
    pred->stats.bingo_predictions += emitted;
    return emitted;
}

/* --- Tier 3: Full 64-bit 4-way 2-branch IGM-4 --- */

static inline uint32_t igm4_tag24(uint64_t h)  { uint32_t t = (uint32_t)((h >> 24) & 0xffffffu); return t ? t : 1u; }
static inline uint32_t igm4_get_tag(uint32_t m){ return m >> 8; }
static inline uint8_t  igm4_get_ca(uint32_t m) { return (uint8_t)((m >> 5) & 7u); }
static inline uint8_t  igm4_get_cb(uint32_t m) { return (uint8_t)((m >> 2) & 7u); }
static inline uint8_t  igm4_get_lru(uint32_t m){ return (uint8_t)(m & 3u); }
static inline uint32_t igm4_pack_meta(uint32_t tag, uint8_t ca, uint8_t cb, uint8_t lru) {
    return (tag << 8) | ((uint32_t)(ca & 7u) << 5) | ((uint32_t)(cb & 7u) << 2) | (uint32_t)(lru & 3u);
}

static int igm4_init(igm4_table_t *t, uint32_t sets, size_t *mem) {
    t->mask = sets - 1u;
    t->pri = alloc_aligned64_acct(sets, sizeof(igm4_pri_set_t), mem);
    t->sec = alloc_aligned64_acct(sets, sizeof(igm4_sec_set_t), mem);
    return t->pri != NULL && t->sec != NULL;
}

static void igm4_update(igm4_table_t *t, uint64_t key_hash, uint64_t next) {
    if (!t->pri || !t->sec) return;
    uint32_t set_idx = (uint32_t)(key_hash & t->mask), tag = igm4_tag24(key_hash);
    igm4_pri_set_t *s = &t->pri[set_idx];
    int victim = 0;
    uint8_t min_score = 255u;

    for (int w = 0; w < 4; w++) {
        uint32_t m = s->tag_meta[w];
        uint8_t ca = igm4_get_ca(m);
        if (ca != 0u && igm4_get_tag(m) == tag) {
            uint8_t cb = igm4_get_cb(m);
            uint64_t na = s->next_a[w];
            if (na == next) {
                if (ca < 7u) ca++; else if (cb > 0u) cb--;
            } else if (cb > 0u && t->sec[set_idx].next_b[w] == next) {
                uint64_t nb = t->sec[set_idx].next_b[w];
                if (cb < 7u) cb++;
                else if (ca > 1u) ca--; /* M11: saturated secondary erodes stale primary */
                if (cb > ca) {
                    s->next_a[w] = nb; t->sec[set_idx].next_b[w] = na;
                    uint8_t tc = ca; ca = cb; cb = tc;
                }
            } else if (cb <= 1u) {
                if (cb == 1u && ca > 1u) ca--;
                t->sec[set_idx].next_b[w] = next; cb = 1u;
            } else {
                cb--; if (ca > 1u) ca--;
            }
            s->tag_meta[w] = igm4_pack_meta(tag, ca, cb, 3u);
            for (int ow = 0; ow < 4; ow++) {
                if (ow != w && igm4_get_ca(s->tag_meta[ow]) != 0u && (s->tag_meta[ow] & 3u) > 0u) {
                    s->tag_meta[ow]--;
                }
            }
            return;
        }
        if (ca == 0u) { victim = w; break; }
        uint8_t score = (uint8_t)((ca << 2) + igm4_get_lru(m));
        if (score < min_score) { min_score = score; victim = w; }
    }
    /* cb == 0 leaves t->sec[set_idx].next_b[victim] inactive; skip cold array write. */
    s->tag_meta[victim] = igm4_pack_meta(tag, 1u, 0u, 3u);
    s->next_a[victim] = next;
}

static int igm4_lookup(const igm4_table_t *t, uint64_t key_hash, int want_sec, igm4_hit_t *out) {
    if (!t->pri || !t->sec) return 0;
    uint32_t set_idx = (uint32_t)(key_hash & t->mask), tag = igm4_tag24(key_hash);
    const igm4_pri_set_t *s = &t->pri[set_idx];
    for (int w = 0; w < 4; w++) {
        uint32_t m = s->tag_meta[w];
        uint8_t ca = igm4_get_ca(m);
        if (ca != 0u && igm4_get_tag(m) == tag) {
            uint8_t cb = igm4_get_cb(m);
            *out = (igm4_hit_t){
                s->next_a[w],
                (want_sec && cb >= 2u) ? t->sec[set_idx].next_b[w] : UINT64_MAX,
                ca, cb,
            };
            return 1;
        }
    }
    return 0;
}

static inline int igm4_lookup_best(const predictor_t *pred, uint64_t prev, int has_prev,
                                   uint64_t cur, int want_sec, igm4_hit_t *out) {
    if (has_prev && igm4_lookup(&pred->igm2, hash_pair(prev, cur), want_sec, out)) return 2;
    return igm4_lookup(&pred->igm1, igm1_key(cur), want_sec, out) ? 1 : 0;
}

static size_t igm4_walk_chain(predictor_t *pred, uint64_t root_page,
                              uint64_t p_prev, uint64_t p_curr, int has_pp,
                              uint64_t first_next, int first_ord, size_t limit,
                              uint64_t *out, size_t emitted) {
    for (size_t step = 0; emitted < limit; step++) {
        igm4_hit_t h = { .a = first_next };
        int src = (step == 0 && first_ord > 0) ? first_ord
                                               : igm4_lookup_best(pred, p_prev, has_pp, p_curr, 0, &h);
        if (src == 0 || h.a >= pred->num_pages || h.a == root_page ||
            already_emitted(out, emitted, h.a)) break;
        out[emitted++] = h.a;
        if (src == 2) pred->stats.markov2_predictions++; else pred->stats.markov1_predictions++;
        p_prev = p_curr; p_curr = h.a; has_pp = 1;
    }
    return emitted;
}

/* --- Tier 4: Pythia-inspired 4-tiling L1d-resident SARSA Bandit --- */

static const uint32_t k_arm_depths[BANDIT_ARMS] = {2u, 4u, 8u, 16u, 32u, 16u};

static inline void bandit_eval_all(const predictor_t *pred, const substream_t *s,
                                   uint8_t tiles[BANDIT_TILINGS], int32_t q_arms[BANDIT_ARMS]) {
    uint32_t acc   = (s->acc_ewma < 307u) ? 0u : (s->acc_ewma < 614u) ? 1u : (s->acc_ewma < 870u) ? 2u : 3u;
    uint32_t tier  = s->last_tier & 3u;
    uint32_t depth = (s->current_depth == 0u) ? 0u : (s->current_depth <= 4u) ? 1u : (s->current_depth <= 12u) ? 2u : 3u;
    uint32_t str   = (s->stride_conf >= 3u || s->period_conf >= 3u) ? 1u : 0u;
    uint32_t cap   = (pred->max_depth <= 4u) ? 0u : (pred->max_depth <= 16u) ? 1u : 2u;

    tiles[0] = (uint8_t)((acc << 4) | (tier << 2) | depth);
    tiles[1] = (uint8_t)((acc << 3) | (str << 2) | cap);
    tiles[2] = (uint8_t)((tier << 4) | (depth << 2) | (s->consec_miss & 3u));
    tiles[3] = (uint8_t)((acc << 5) | (tier << 3) | (str << 2) | cap);

    memset(q_arms, 0, BANDIT_ARMS * sizeof(int32_t));
    for (uint32_t t = 0; t < BANDIT_TILINGS; t++) {
        const int16_t *row = &pred->bandit_q[((size_t)t * BANDIT_TILES + tiles[t]) * BANDIT_ARMS];
        for (uint32_t a = 0; a < BANDIT_ARMS; a++) q_arms[a] += row[a];
    }
}

static void bandit_sarsa_update(predictor_t *pred, substream_t *s, int16_t reward) {
    if (!pred->bandit_q || !s->has_last_arm) return;
    uint8_t next_tiles[BANDIT_TILINGS];
    int32_t q_next[BANDIT_ARMS];
    bandit_eval_all(pred, s, next_tiles, q_next);

    int32_t best_next_q = q_next[0], cur_q = 0;
    for (uint32_t a = 1u; a < BANDIT_ARMS; a++) if (q_next[a] > best_next_q) best_next_q = q_next[a];
    for (uint32_t t = 0; t < BANDIT_TILINGS; t++) {
        cur_q += pred->bandit_q[((size_t)t * BANDIT_TILES + s->last_tiles[t]) * BANDIT_ARMS + s->last_arm];
    }
    int32_t td_err = ((int32_t)reward * 16) + (best_next_q / 2) - cur_q;
    int32_t delta = td_err / 64; /* alpha = 1/16 distributed across 4 tilings */
    if (delta == 0 && td_err != 0) delta = (td_err > 0) ? 1 : -1;

    for (uint32_t t = 0; t < BANDIT_TILINGS; t++) {
        size_t idx = ((size_t)t * BANDIT_TILES + s->last_tiles[t]) * BANDIT_ARMS + s->last_arm;
        int32_t nv = (int32_t)pred->bandit_q[idx] + delta;
        pred->bandit_q[idx] = (int16_t)(nv > 16000 ? 16000 : (nv < -16000 ? -16000 : nv));
    }
}

static uint8_t bandit_choose_arm(predictor_t *pred, substream_t *s) {
    if (!pred->bandit_q) return BANDIT_ARM_DEFAULT;
    uint8_t tiles[BANDIT_TILINGS];
    int32_t q_arms[BANDIT_ARMS];
    bandit_eval_all(pred, s, tiles, q_arms);

    pred->rng_state = pred->rng_state * 1664525u + 1013904223u;
    uint8_t best_arm = BANDIT_ARM_DEFAULT;
    if ((pred->rng_state & 63u) == 0u) {
        best_arm = (uint8_t)((pred->rng_state >> 8) % BANDIT_ARMS);
    } else {
        int32_t best_q = INT32_MIN;
        for (uint8_t a = 0; a < BANDIT_ARMS; a++) {
            if (k_arm_depths[a] > pred->max_depth && a != 0u) continue;
            if (q_arms[a] > best_q) { best_q = q_arms[a]; best_arm = a; }
        }
    }
    memcpy(s->last_tiles, tiles, sizeof(tiles));
    s->last_arm = best_arm; s->has_last_arm = 1u;
    return best_arm;
}

/* --- MOCKINGJAY-NVMe Eviction & Belady Reuse-Distance Tracker --- */

static inline uint32_t evict_set_for(const predictor_t *pred, uint64_t pg) {
    return (uint32_t)(mix64(pg + 0x7f4a7c159e3779b9ULL) & pred->evict_mask);
}
static inline uint32_t rdp_idx_for(const predictor_t *pred, uint64_t pg) {
    return (uint32_t)(mix64(pg >> 6) & pred->rdp_mask);
}
static inline int evict_find_slot(const evict_entry_t *base, uint64_t pg) {
    return ((base[0].flags & EVICT_FLAG_VALID) && base[0].page_idx == pg) ? 0 :
           ((base[1].flags & EVICT_FLAG_VALID) && base[1].page_idx == pg) ? 1 : -1;
}

static void mockingjay_record_access(predictor_t *pred, uint64_t page_idx, int is_prefetchable) {
    if (!pred->evict_tab || !pred->rdp_table || !pred->optgen_occ) return;
    pred->access_ticks++;
    uint32_t q_now = (uint32_t)(pred->access_ticks >> 4);
    evict_entry_t *base = &pred->evict_tab[evict_set_for(pred, page_idx) * EVICT_WAYS];

    if ((pred->access_ticks & 16383ULL) == 0ULL) {
        uint32_t age_set = (uint32_t)((pred->access_ticks >> 14) & pred->evict_mask);
        uint32_t age_n = min_u32(64u, pred->evict_mask + 1u);
        for (uint32_t s = 0; s < age_n; s++) {
            uint32_t idx = ((age_set + s) & pred->evict_mask) * EVICT_WAYS;
            pred->evict_tab[idx].hit_count >>= 1;
            pred->evict_tab[idx + 1u].hit_count >>= 1;
        }
    }

    int slot = evict_find_slot(base, page_idx);
    if (slot >= 0) {
        evict_entry_t *e = &base[slot];
        uint32_t dq = q_now - e->last_quantum;
        uint16_t r_obs = (uint16_t)min_u32(dq, 65535u);
        e->est_reuse_q = ewma_u16(e->est_reuse_q, r_obs, 2u);
        e->last_quantum = q_now;
        if (e->hit_count < 255u) e->hit_count++;
        e->flags = (uint8_t)((e->flags & ~EVICT_FLAG_PREFETCHABLE) |
                             EVICT_FLAG_LRU | (is_prefetchable ? EVICT_FLAG_PREFETCHABLE : 0u));
        base[slot ^ 1].flags &= (uint8_t)~EVICT_FLAG_LRU;

        rdp_entry_t *rdp = &pred->rdp_table[rdp_idx_for(pred, page_idx)];
        rdp->est_reuse_q = rdp->samples ? ewma_u16(rdp->est_reuse_q, r_obs, 3u) : r_obs;
        if (rdp->samples < 255u) rdp->samples++;

        uint32_t cap_q = pred->dram_est_quanta;
        int friendly = 0;
        if (dq <= cap_q) {
            uint32_t span = min_u32(dq, 32u);
            friendly = 1;
            for (uint32_t step = 0; step < span; step++) {
                if (pred->optgen_occ[(q_now - step) & pred->optgen_mask] >= cap_q) { friendly = 0; break; }
            }
            if (friendly) {
                for (uint32_t step = 0; step < span; step++) pred->optgen_occ[(q_now - step) & pred->optgen_mask]++;
            }
        }
        if (friendly) { if (rdp->friendly_cnt < 15u) rdp->friendly_cnt++; }
        else if (rdp->friendly_cnt > 0) rdp->friendly_cnt--;
        return;
    }

    int v = (base[0].flags & EVICT_FLAG_VALID) == 0 ? 0 :
            (base[1].flags & EVICT_FLAG_VALID) == 0 ? 1 :
            (base[0].hit_count < base[1].hit_count) ? 0 :
            (base[1].hit_count < base[0].hit_count) ? 1 :
            ((base[0].flags & EVICT_FLAG_LRU) == 0 ? 0 : 1);

    uint16_t seed_reuse = 1024u;
    if ((pred->access_ticks & 7ULL) == 0ULL) {
        if ((base[v].flags & EVICT_FLAG_VALID) && base[v].hit_count <= 1u) {
            rdp_entry_t *old_rdp = &pred->rdp_table[rdp_idx_for(pred, base[v].page_idx)];
            old_rdp->est_reuse_q = ewma_u16(old_rdp->est_reuse_q, 4096u, 3u);
            if (old_rdp->friendly_cnt > 0) old_rdp->friendly_cnt--;
        }
        const rdp_entry_t *rdp = &pred->rdp_table[rdp_idx_for(pred, page_idx)];
        if (rdp->samples >= 2u) seed_reuse = rdp->est_reuse_q;
        pred->optgen_occ[q_now & pred->optgen_mask] = 0u;
    }
    base[v] = (evict_entry_t){
        page_idx, q_now, seed_reuse, 1u,
        (uint8_t)(EVICT_FLAG_VALID | EVICT_FLAG_LRU | (is_prefetchable ? EVICT_FLAG_PREFETCHABLE : 0u)),
    };
    base[v ^ 1].flags &= (uint8_t)~EVICT_FLAG_LRU;
}

/* --- 2-Level TID + Spatial Sub-stream Management --- */

static tid_ctx_t *get_or_alloc_tid(predictor_t *pred, uint32_t tid) {
    tid_ctx_t *base = &pred->tid_table[(mix64(tid) & pred->tid_mask) * TID_WAYS];
    int lru = 0;
    for (uint32_t w = 0; w < TID_WAYS; w++) {
        if (base[w].valid && base[w].ptid == tid) { base[w].lru_stamp = pred->tick; return &base[w]; }
        if (!base[w].valid) { lru = (int)w; break; }
        if (base[w].lru_stamp < base[lru].lru_stamp) lru = (int)w;
    }
    tid_ctx_t *ctx = &base[lru];
    memset(ctx, 0, sizeof(*ctx));
    ctx->ptid = tid; ctx->valid = 1u; ctx->lru_stamp = pred->tick;
    for (uint32_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        ctx->subs[k].current_depth = pred->default_depth;
        ctx->subs[k].acc_ewma = 768u;
    }
    return ctx;
}

static inline int shadow_check(const substream_t *s, uint64_t pg) {
    for (uint8_t i = 0; i < s->shadow_cnt; i++) if (s->shadow_preds[i] == pg) return 1;
    return 0;
}

static inline int sub_matches_stride(const substream_t *s, uint64_t num_pages, uint64_t pg) {
    if (!s->valid || s->ring.cnt == 0) return 0;
    int64_t d_last = ring_get(&s->ring, 0);
    uint64_t cand = 0;
    return d_last != 0 &&
           safe_step_wrap(s->last_pg, d_last, s->wrap_period ? s->wrap_period : num_pages, num_pages, &cand) &&
           cand == pg;
}

static uint8_t select_substream(predictor_t *pred, tid_ctx_t *ctx, uint64_t page_idx,
                                int *out_wave_hit, int *out_shadow_hit, int *out_matched) {
    *out_wave_hit = *out_shadow_hit = *out_matched = 0;
    uint8_t act = ctx->active_sub;
    const substream_t *as = &ctx->subs[act];
    if (as->current_depth > 0u && sub_matches_stride(as, pred->num_pages, page_idx)) {
        *out_matched = 1;
        *out_wave_hit = (as->has_active_wave && bloom_test(as->wave_bloom, page_idx));
        return act;
    }

    int stride_k = -1, bloom_k = -1, spat_k = -1, free_k = -1;
    uint8_t lru_k = 0;
    uint64_t best_dist = SPATIAL_CAP_RADIUS + 1ULL;

    for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
        const substream_t *s = &ctx->subs[k];
        if (!s->valid) { if (free_k < 0) free_k = k; continue; }
        if (s->current_depth == 0u && s->shadow_cnt > 0 && shadow_check(s, page_idx)) {
            *out_shadow_hit = *out_matched = 1; return k;
        }
        if (stride_k < 0 && sub_matches_stride(s, pred->num_pages, page_idx)) stride_k = k;
        if (bloom_k < 0 && s->has_active_wave && bloom_test(s->wave_bloom, page_idx)) bloom_k = k;
        uint64_t dist = abs_diff_u64(page_idx, s->last_pg);
        if (dist < best_dist) { best_dist = dist; spat_k = k; }
        if (s->last_tick < ctx->subs[lru_k].last_tick) lru_k = k;
    }
    if (stride_k >= 0) {
        const substream_t *s = &ctx->subs[stride_k];
        *out_matched = 1;
        *out_wave_hit = (s->has_active_wave && bloom_test(s->wave_bloom, page_idx));
        return (uint8_t)stride_k;
    }
    if (bloom_k >= 0) { *out_wave_hit = *out_matched = 1; return (uint8_t)bloom_k; }
    if (spat_k >= 0)  { *out_matched = 1; return (uint8_t)spat_k; }
    return (free_k >= 0) ? (uint8_t)free_k : lru_k;
}

static void record_wave_outcome(predictor_t *pred, substream_t *s, int hit) {
    if (hit) {
        s->consec_miss = 0;
        s->acc_ewma = ewma_u16(s->acc_ewma, 1024u, 3u);
        if (s->acc_ewma >= 820u && s->current_depth > 0u && s->current_depth < pred->max_depth) {
            s->current_depth = saturating_add_u32(s->current_depth, s->current_depth < 4u ? 2u : 4u, pred->max_depth);
        }
        bandit_sarsa_update(pred, s, 20);
    } else {
        pred->stats.wave_bloom_misses++;
        if (s->consec_miss < 255u) s->consec_miss++;
        s->acc_ewma = ewma_u16(s->acc_ewma, 0u, 2u);
        bandit_sarsa_update(pred, s, -16);
        if (s->consec_miss >= 4u) { s->current_depth = 0u; s->has_active_wave = 0u; }
        else if (s->consec_miss >= 2u && s->current_depth > 1u) s->current_depth >>= 1;
    }
}

static inline void retire_active_wave(predictor_t *pred, substream_t *s) {
    if (!s->wave_hit_seen) record_wave_outcome(pred, s, 0);
    s->has_active_wave = 0u;
}

static inline int update_stream_region(substream_t *s, uint64_t page_idx, uint64_t prev_rid, int was_valid) {
    uint64_t new_rid = page_idx >> 6;
    if (!was_valid) { s->valid = 1u; s->last_region = new_rid; s->last_rdelta = 0; return 1; }
    if (new_rid != s->last_region) {
        int64_t rdiff = 0;
        if (safe_diff_i64(new_rid, prev_rid, &rdiff)) s->last_rdelta = clamp_i16(rdiff);
        s->last_region = new_rid;
        return 1;
    }
    return 0;
}

/* --- Shared Tier 0 Stride Helpers & 4-Tier HYBRID-H4 Candidate Generation --- */

static inline int has_periodic_stride(const substream_t *s, uint8_t min_conf) {
    return s->period_conf >= min_conf && s->period_k >= 2u && s->period_k <= 4u && s->ring.cnt >= s->period_k;
}
static inline void extract_periodic_pat(const substream_t *s, int64_t pat[4]) {
    for (uint8_t j = 0; j < s->period_k; j++) pat[j] = ring_get(&s->ring, (uint8_t)(s->period_k - 1u - j));
}

static inline size_t emit_const_stride(const substream_t *s, uint64_t page_idx,
                                       uint64_t num_pages, size_t want, uint64_t *out) {
    int64_t d = ring_get(&s->ring, 0);
    if (d == 0) return 0;
    size_t emitted = 0;
    uint64_t cur = page_idx;
    for (size_t step = 0; step < want && emitted < want; step++) {
        uint64_t cand = 0;
        if (!safe_step_wrap(cur, d, s->wrap_period, num_pages, &cand) || cand == page_idx) break;
        out[emitted++] = cur = cand;
    }
    return emitted;
}

static inline size_t emit_periodic_stride(const substream_t *s, uint64_t page_idx,
                                          uint64_t num_pages, size_t want, uint64_t *out) {
    int64_t pat[4];
    extract_periodic_pat(s, pat);
    size_t emitted = 0;
    uint64_t cur = page_idx;
    for (size_t step = 0; step < want && emitted < want; step++) {
        uint64_t cand = 0;
        if (!safe_step_page(cur, pat[step % s->period_k], num_pages, &cand) ||
            cand == page_idx || already_emitted(out, emitted, cand)) break;
        out[emitted++] = cur = cand;
    }
    return emitted;
}

static inline size_t try_emit_tier0(predictor_t *pred, const substream_t *s, uint64_t page_idx,
                                    size_t want, uint8_t min_sc, uint8_t min_pc,
                                    uint64_t *out_pages, uint8_t *out_tier) {
    size_t emitted = (s->ring.cnt >= 1u && s->stride_conf >= min_sc)
                         ? emit_const_stride(s, page_idx, pred->num_pages, want, out_pages) : 0;
    if (emitted == 0 && has_periodic_stride(s, min_pc)) {
        emitted = emit_periodic_stride(s, page_idx, pred->num_pages, want, out_pages);
    }
    if (emitted > 0) { pred->stats.stride_predictions += emitted; *out_tier = 0u; }
    return emitted;
}

static void update_substream_stride(predictor_t *pred, tid_ctx_t *ctx, substream_t *s,
                                    uint64_t page_idx, int throttled_rand) {
    int64_t delta = 0;
    if (!safe_diff_i64(page_idx, s->last_pg, &delta)) return;

    if (s->ring.cnt >= 1u && s->stride_conf >= 2u) {
        int64_t d_last = ring_get(&s->ring, 0);
        if (d_last > 0 && delta != d_last) {
            uint64_t ud = (uint64_t)d_last, per = s->wrap_period ? s->wrap_period : pred->num_pages;
            if (s->last_pg + ud >= per && (s->last_pg + ud) % per == page_idx) {
                s->wrap_period = per;
                if (s->stride_conf < 8u) s->stride_conf++;
                return;
            }
        }
    }
    if (s->ring.cnt >= 1u) {
        int64_t prev_d = ring_get(&s->ring, 0);
        if (has_periodic_stride(s, 1u) && delta == ring_get(&s->ring, (uint8_t)(s->period_k - 1u))) {
            if (s->period_conf < 8u) s->period_conf++;
            if (delta != prev_d) s->stride_conf = (s->stride_conf > 1u) ? (uint8_t)(s->stride_conf - 2u) : 0u;
            ctx->consec_unpred = 0u;
        } else if (delta == prev_d && delta != 0) {
            if (s->stride_conf < 8u) s->stride_conf++;
            if (s->stride_conf >= 3u) { s->period_conf = s->period_k = 0u; }
            ctx->consec_unpred = 0u;
        } else {
            s->stride_conf = (s->stride_conf > 1u) ? (uint8_t)(s->stride_conf - 2u) : 0u;
            int matched_k = 0;
            for (uint8_t k = 2u; k <= 4u; k++) {
                if (s->ring.cnt >= k && delta == ring_get(&s->ring, (uint8_t)(k - 1u)) && delta != prev_d) {
                    s->period_k = k; s->period_conf = 1u; matched_k = 1; ctx->consec_unpred = 0u;
                    break;
                }
            }
            if (!matched_k && s->period_conf > 0u) s->period_conf--;
        }
    }
    if (s->stride_conf < 3u && !throttled_rand) dcpt_train_ring(pred, &s->ring, delta);
    ring_push(&s->ring, delta);
}

static size_t generate_candidates(predictor_t *pred, tid_ctx_t *ctx, substream_t *s,
                                  uint64_t page_idx, uint64_t prev_for_chain,
                                  int had_prev_for_chain, int entered_new_region,
                                  size_t want, int dual_branch,
                                  uint64_t *out_pages, uint8_t *out_tier) {
    size_t emitted = 0;
    *out_tier = 0;
    if (!out_pages || want == 0) return 0;
    if (want > MAX_OUT_INTERNAL) want = MAX_OUT_INTERNAL;

    /* Fast-path Tier 0 (pure L1d): locked stride beats weak Markov (CE-11c). */
    if ((emitted = try_emit_tier0(pred, s, page_idx, want, 3u, 3u, out_pages, out_tier)) > 0) return emitted;

    /* Probe Tier 3 (IGM-4) once, then Tier 1 (3-delta DCPT) unless Order-2 IGM-4 is locked. */
    igm4_hit_t igm = {0};
    int igm_ord = igm4_lookup_best(pred, prev_for_chain, had_prev_for_chain, page_idx, 1, &igm);

    dcpt_hit_t probe = {0};
    int dcpt_use_global = 0, dcpt_have_probe = 0;
    if (!(igm_ord == 2 && igm.ca >= 3u)) {
        if (dcpt_probe3(pred, &ctx->g_ring, &probe))  { dcpt_use_global = dcpt_have_probe = 1; }
        else if (dcpt_probe3(pred, &s->ring, &probe)) { dcpt_have_probe = 1; }
    }

    int dcpt_locked = (probe.c1 >= 3u);
    if (igm_ord > 0 && !dcpt_locked &&
        (igm_ord == 2 || (s->stride_conf < 2u && s->period_conf < 2u))) {
        size_t pri_budget = (dual_branch && igm.cb >= 2u && igm.b < pred->num_pages && want >= 4u)
                                ? (want - want / 3u) : want;
        emitted = igm4_walk_chain(pred, page_idx, prev_for_chain, page_idx, had_prev_for_chain,
                                  igm.a, igm_ord, pri_budget, out_pages, 0);
        if (emitted < want && igm.cb >= 2u && igm.b < pred->num_pages) {
            emitted = igm4_walk_chain(pred, page_idx, page_idx, page_idx, 1,
                                      igm.b, igm_ord, want, out_pages, emitted);
        }
        if (emitted > 0) { *out_tier = 3u; return emitted; }
    }

    /* Tier 2 (Bingo) high-confidence spatial footprint (bconf >= 3) on region entry. */
    uint64_t rid = page_idx >> 6, fmask = 0;
    uint8_t off = (uint8_t)(page_idx & 63u), bconf = 0;
    int bhit = entered_new_region ? bingo_pht_probe(pred, rid, off, s->last_rdelta, &fmask, &bconf) : 0;
    if (bhit && bconf >= 3u && !dcpt_locked &&
        (emitted = bingo_emit_mask(pred, rid, off, page_idx, fmask, want, out_pages)) > 0) {
        *out_tier = 2u; return emitted;
    }

    /* Tier 0 warm-up: early stride (conf 1..2) or periodic stride (conf 2). */
    if ((emitted = try_emit_tier0(pred, s, page_idx, want, 1u, 2u, out_pages, out_tier)) > 0) return emitted;

    /* Tier 1: Shift-invariant DCPT (M9 guard: step < want && emitted < want). */
    const delta_ring_t *dring = (dcpt_use_global || s->ring.cnt < 2u) ? &ctx->g_ring : &s->ring;
    if (dring->cnt >= 2u) {
        int64_t hist[3];
        int have3 = 0;
        dcpt_hist_init(dring, hist, &have3);
        uint64_t cur = page_idx;
        for (size_t step = 0; step < want && emitted < want; step++) {
            dcpt_hit_t h;
            int found = (step == 0 && dcpt_have_probe) ? (h = probe, 1)
                                                       : dcpt_lookup_hist(pred, hist, have3, &h);
            uint64_t cand = 0;
            if (!found || h.d1 == 0 || !safe_step_page(cur, (int64_t)h.d1, pred->num_pages, &cand) ||
                cand == page_idx || already_emitted(out_pages, emitted, cand)) break;
            out_pages[emitted++] = cand;
            pred->stats.dcpt_predictions++;
            if (dual_branch && step == 0 && h.d2 != 0 && h.c2 >= 2u && emitted < want) {
                uint64_t alt = 0;
                if (safe_step_page(cur, (int64_t)h.d2, pred->num_pages, &alt) &&
                    alt != page_idx && !already_emitted(out_pages, emitted, alt)) {
                    out_pages[emitted++] = alt;
                    pred->stats.dcpt_predictions++;
                }
            }
            dcpt_hist_push(hist, &have3, (int64_t)h.d1);
            cur = cand;
        }
    }
    if (emitted > 0) { *out_tier = 1u; return emitted; }

    /* Tier 2 fallback: lower-confidence Bingo (bconf >= 2) on region entry. */
    if (bhit && bconf >= 2u &&
        (emitted = bingo_emit_mask(pred, rid, off, page_idx, fmask, want, out_pages)) > 0) {
        *out_tier = 2u; return emitted;
    }
    return 0;
}

static size_t emit_for_stream(predictor_t *pred, tid_ctx_t *ctx, substream_t *s,
                              uint64_t page_idx, uint64_t prev_for_chain,
                              int had_prev_for_chain, int entered_new_region,
                              uint64_t *out_pages, size_t max_out) {
    if (!out_pages || max_out == 0 || pred->policy == PRED_POLICY_NONE || pred->max_depth == 0) return 0;

    if (pred->policy == PRED_POLICY_READAHEAD) {
        size_t want = pred->max_depth < max_out ? pred->max_depth : max_out, emitted = 0;
        for (size_t k = 1; k <= want && emitted < max_out; k++) {
            uint64_t cand = 0;
            if (!safe_step_page(page_idx, (int64_t)k, pred->num_pages, &cand)) break;
            out_pages[emitted++] = cand;
        }
        pred->stats.predictions_emitted += emitted;
        pred->stats.current_depth = pred->max_depth;
        return emitted;
    }

    /* Zero-I/O Shadow Probing when throttled (current_depth == 0): emit 0 real reads. */
    if (s->current_depth == 0u) {
        size_t sc = (s->ring.cnt >= 1u && s->stride_conf >= 1u)
                        ? emit_const_stride(s, page_idx, pred->num_pages, 4u, s->shadow_preds) : 0;
        if (sc == 0) {
            uint64_t p_cur = page_idx;
            for (size_t step = 0; step < 4u && sc < 4u; step++) {
                igm4_hit_t h;
                if (!igm4_lookup(&pred->igm1, igm1_key(p_cur), 0, &h) ||
                    h.a >= pred->num_pages || h.a == page_idx) break;
                s->shadow_preds[sc++] = p_cur = h.a;
            }
        }
        s->shadow_cnt = (uint8_t)sc;
        if (sc > 0) pred->stats.shadow_probes++;
        s->has_active_wave = 0u;
        pred->stats.current_depth = 0u;
        return 0;
    }

    uint8_t arm = s->has_last_arm ? s->last_arm : BANDIT_ARM_DEFAULT;
    if (!s->has_last_arm || ((pred->tick & 15u) == 0u)) arm = bandit_choose_arm(pred, s);
    uint32_t want_u32 = s->current_depth;
    if (s->acc_ewma >= 768u && k_arm_depths[arm] > want_u32) want_u32 = k_arm_depths[arm];
    want_u32 = min_u32(want_u32, pred->max_depth);
    size_t want = want_u32 < max_out ? want_u32 : max_out;
    if (want > MAX_OUT_INTERNAL) want = MAX_OUT_INTERNAL;

    uint8_t tier = 0;
    size_t emitted = generate_candidates(pred, ctx, s, page_idx, prev_for_chain, had_prev_for_chain,
                                         entered_new_region, want, (arm == BANDIT_ARM_DUAL),
                                         out_pages, &tier);
    if (emitted > 0) {
        s->wave_bloom[0] = s->wave_bloom[1] = 0ULL;
        for (size_t i = 0; i < emitted; i++) bloom_add(s->wave_bloom, out_pages[i]);
        s->has_active_wave = 1u; s->wave_hit_seen = 0u; s->last_tier = tier;
        ctx->ever_emitted = 1u;
        pred->stats.predictions_emitted += emitted;
    } else if (s->last_tier != 2u) {
        s->has_active_wave = 0u;
    }
    pred->stats.current_depth = s->current_depth;
    return emitted;
}

static inline tid_ctx_t *begin_tid_event(predictor_t *pred, uint32_t tid, int is_write) {
    pred->tick++;
    pred->stats.observations++;
    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    ctx->dirty_ewma = ewma_u16(ctx->dirty_ewma, is_write ? 1024u : 0u, 4u);
    return ctx;
}

/* --- Public API --- */

predictor_t *predictor_create(pred_policy_t policy, uint64_t num_pages,
                              uint32_t max_depth, uint32_t table_bits) {
    if (!is_valid_policy(policy) || num_pages == 0 || num_pages > (uint64_t)INT64_MAX) return NULL;
    if (table_bits < 6u) table_bits = 6u;
    if (table_bits > 16u) table_bits = 16u; /* Hard cap: <= 12.5 MiB total RAM */

    /* Keep table dimensions identical for table_bits >= 10; scale down compactly for 6..9 (tiny budgets). */
    uint32_t shrink = (table_bits < 10u) ? (10u - table_bits) : 0u;
    uint32_t tid_sets = TID_SETS >> shrink;
    uint32_t dcpt_sets = (shrink > 0u) ? (DCPT_SETS >> (shrink + 1u)) : DCPT_SETS;
    uint32_t bingo_agt_sz = BINGO_AGT_SIZE >> (shrink < 3u ? shrink : 3u);
    uint32_t bingo_pht_sets = (shrink > 0u) ? (BINGO_PHT_SETS >> (shrink + 1u)) : BINGO_PHT_SETS;
    uint32_t evict_sets = (shrink > 0u) ? (EVICT_SETS >> (shrink + 1u)) : EVICT_SETS;
    uint32_t rdp_sz = (shrink > 0u) ? (RDP_SIZE >> (shrink + 2u)) : RDP_SIZE;
    uint32_t optgen_sz = OPTGEN_SIZE >> shrink;

    size_t mem = 0;
    predictor_t *pred = alloc_aligned64_acct(1u, sizeof(*pred), &mem);
    if (!pred) return NULL;

    pred->policy = policy; pred->num_pages = num_pages; pred->max_depth = max_depth; pred->rng_state = 0x9e3779b9u;
    pred->default_depth = (policy == PRED_POLICY_NONE) ? 0u :
                          (policy == PRED_POLICY_READAHEAD) ? max_depth : min_u32(max_depth, 4u);
    pred->tid_mask = tid_sets - 1u;
    pred->dcpt_mask = dcpt_sets - 1u;
    pred->bingo_agt_mask = bingo_agt_sz - 1u;
    pred->bingo_pht_mask = bingo_pht_sets - 1u;
    pred->evict_mask = evict_sets - 1u;
    pred->rdp_mask = rdp_sz - 1u;
    pred->optgen_mask = optgen_sz - 1u;
    uint64_t est_q = (num_pages / 4ULL) >> 4;
    pred->dram_est_quanta = (uint32_t)(est_q < 16ULL ? 16ULL : (est_q >= optgen_sz ? optgen_sz - 1u : est_q));

    pred->tid_table = alloc_aligned64_acct((size_t)tid_sets * TID_WAYS, sizeof(tid_ctx_t), &mem);
    if (!pred->tid_table) { predictor_destroy(pred); return NULL; }

    if (is_hybrid_policy(policy)) {
        uint32_t igm1_sets = 1u << (table_bits + 1u);
        uint32_t igm2_sets = min_u32(1u << (table_bits - 1u), IGM2_MAX_SETS);
        pred->dcpt_table = alloc_aligned64_acct((size_t)dcpt_sets * DCPT_WAYS, sizeof(dcpt_entry_t), &mem);
        pred->bingo_agt  = alloc_aligned64_acct(bingo_agt_sz, sizeof(bingo_agt_t), &mem);
        pred->bingo_pht  = alloc_aligned64_acct((size_t)bingo_pht_sets * BINGO_PHT_WAYS, sizeof(bingo_pht_entry_t), &mem);
        pred->bandit_q   = alloc_aligned64_acct(BANDIT_TILINGS * BANDIT_TILES * BANDIT_ARMS, sizeof(int16_t), &mem);
        pred->evict_tab  = alloc_aligned64_acct((size_t)evict_sets * EVICT_WAYS, sizeof(evict_entry_t), &mem);
        pred->rdp_table  = alloc_aligned64_acct(rdp_sz, sizeof(rdp_entry_t), &mem);
        pred->optgen_occ = alloc_aligned64_acct(optgen_sz, sizeof(uint32_t), &mem);
        if (!pred->dcpt_table || !pred->bingo_agt || !pred->bingo_pht ||
            !igm4_init(&pred->igm1, igm1_sets, &mem) || !igm4_init(&pred->igm2, igm2_sets, &mem) ||
            !pred->bandit_q || !pred->evict_tab || !pred->rdp_table || !pred->optgen_occ) {
            predictor_destroy(pred);
            return NULL;
        }
    }
    pred->stats.current_depth = pred->default_depth;
    pred->stats.memory_bytes = mem;
    return pred;
}

void predictor_destroy(predictor_t *pred) {
    if (!pred) return;
    free(pred->tid_table); free(pred->dcpt_table); free(pred->bingo_agt); free(pred->bingo_pht);
    free(pred->igm1.pri);  free(pred->igm1.sec);   free(pred->igm2.pri);  free(pred->igm2.sec);
    free(pred->bandit_q);  free(pred->evict_tab);  free(pred->rdp_table); free(pred->optgen_occ);
    free(pred);
}

size_t predictor_observe_tid(predictor_t *pred, uint32_t tid, uint64_t page_idx,
                             int is_write, uint64_t *out_pages, size_t max_out) {
    if (!pred || page_idx >= pred->num_pages) return 0;
    tid_ctx_t *ctx = begin_tid_event(pred, tid, is_write);
    if (!is_hybrid_policy(pred->policy)) {
        return emit_for_stream(pred, ctx, &ctx->subs[0], page_idx, 0, 0, 0, out_pages, max_out);
    }

    int wave_hit = 0, shadow_hit = 0, matched_existing = 0;
    uint8_t sk = select_substream(pred, ctx, page_idx, &wave_hit, &shadow_hit, &matched_existing);
    substream_t *s = &ctx->subs[sk];

    if (s->valid && s->current_depth == 0u) {
        if (s->shadow_cnt > 0) {
            s->shadow_trials++;
            if (shadow_hit) { s->shadow_hits++; pred->stats.shadow_hits++; }
            if (s->shadow_hits >= 3u) {
                s->current_depth = min_u32(pred->default_depth ? pred->default_depth : 1u, pred->max_depth);
                s->consec_miss = s->shadow_hits = s->shadow_trials = s->shadow_cnt = ctx->consec_unpred = 0u;
                s->acc_ewma = 768u;
            } else if (s->shadow_trials >= 8u) {
                s->shadow_hits >>= 1; s->shadow_trials >>= 1;
            }
        }
    } else if (wave_hit) {
        s->wave_hit_seen = 1u;
        record_wave_outcome(pred, s, 1);
        ctx->consec_unpred = 0u;
    } else if (s->valid && s->has_active_wave && page_idx != s->last_pg) {
        if (!(s->last_tier == 2u && (page_idx >> 6) == s->last_region)) retire_active_wave(pred, s);
    } else if (!matched_existing && ctx->ever_emitted) {
        substream_t *prev_s = &ctx->subs[ctx->active_sub];
        if (prev_s->valid && prev_s->has_active_wave) retire_active_wave(pred, prev_s);
        if (ctx->consec_unpred < 255u) ctx->consec_unpred++;
        if (ctx->consec_unpred >= 4u) {
            for (uint8_t k = 0; k < SUBSTREAMS_PER_TID; k++) {
                ctx->subs[k].current_depth = ctx->subs[k].has_active_wave = 0u;
            }
        }
    }

    int is_duplicate = (ctx->has_global_prev1 && page_idx == ctx->global_prev1);
    int throttled_rand = (s->valid && s->current_depth == 0u && s->stride_conf == 0u);
    if (s->valid && page_idx != s->last_pg) update_substream_stride(pred, ctx, s, page_idx, throttled_rand);
    int entered_new_region = update_stream_region(s, page_idx, s->last_region, s->valid);
    s->last_pg = page_idx; s->last_tick = pred->tick; ctx->active_sub = sk;

    int locked_t0 = (s->stride_conf >= 3u || s->period_conf >= 3u);
    if (!locked_t0 && !throttled_rand) bingo_record_access(pred, page_idx, s->last_rdelta);

    uint64_t prev_for_chain = 0;
    int had_prev_for_chain = 0;
    if (is_duplicate) {
        /* CE-11a: duplicate page_idx == prev1 preserves (prev2, prev1) context. */
        prev_for_chain = ctx->global_prev2; had_prev_for_chain = ctx->has_global_prev2;
    } else {
        if (ctx->has_global_prev1 && !locked_t0) {
            /* Always keep igm1 Pass-1 learning active (even when throttled_rand; 0 I/O emitted). */
            igm4_update(&pred->igm1, igm1_key(ctx->global_prev1), page_idx);
            if (!throttled_rand) {
                int64_t gd = 0;
                if (safe_diff_i64(page_idx, ctx->global_prev1, &gd)) {
                    if (!matched_existing || s->ring.cnt < 2u || gd != ring_get(&s->ring, 0)) {
                        dcpt_train_ring(pred, &ctx->g_ring, gd);
                    }
                    ring_push(&ctx->g_ring, gd);
                }
                if (ctx->has_global_prev2) {
                    igm4_update(&pred->igm2, hash_pair(ctx->global_prev2, ctx->global_prev1), page_idx);
                }
            }
        }
        prev_for_chain = ctx->global_prev1; had_prev_for_chain = ctx->has_global_prev1;
        ctx->global_prev2 = ctx->global_prev1; ctx->has_global_prev2 = ctx->has_global_prev1;
        ctx->global_prev1 = page_idx; ctx->has_global_prev1 = 1u;
    }

    if (!locked_t0 && pred->igm1.pri) {
        __builtin_prefetch(&pred->igm1.pri[igm1_key(page_idx) & pred->igm1.mask], 0, 1);
    }
    mockingjay_record_access(pred, page_idx, (s->current_depth > 0u && s->acc_ewma >= 614u));
    return emit_for_stream(pred, ctx, s, page_idx, prev_for_chain, had_prev_for_chain,
                           entered_new_region, out_pages, max_out);
}

size_t predictor_advance_sentinel_tid(predictor_t *pred, uint32_t tid, uint64_t sentinel_page,
                                      uint64_t predicted_prev, int is_write,
                                      uint64_t *out_pages, size_t max_out) {
    if (!pred || sentinel_page >= pred->num_pages) return 0;
    tid_ctx_t *ctx = begin_tid_event(pred, tid, is_write);
    if (!is_hybrid_policy(pred->policy)) {
        return emit_for_stream(pred, ctx, &ctx->subs[0], sentinel_page, 0, 0, 0, out_pages, max_out);
    }

    int wave_hit = 0, shadow_hit = 0, matched_existing = 0;
    uint8_t sk = select_substream(pred, ctx, sentinel_page, &wave_hit, &shadow_hit, &matched_existing);
    if (!matched_existing) sk = ctx->active_sub;
    substream_t *s = &ctx->subs[sk];

    uint64_t prev_s_pg = s->last_pg, prev_g_pg = ctx->global_prev1;
    int prev_s_valid = (int)s->valid, prev_g_valid = (int)ctx->has_global_prev1;
    int had_prev = (predicted_prev < pred->num_pages && predicted_prev != sentinel_page);

    if (had_prev) {
        ctx->global_prev2 = predicted_prev; ctx->has_global_prev2 = 1u;
        int64_t step_delta = 0;
        int have_step_delta = safe_diff_i64(sentinel_page, predicted_prev, &step_delta);

        if (has_periodic_stride(s, 2u) && have_step_delta) {
            int64_t pat[4];
            extract_periodic_pat(s, pat);
            for (uint8_t m = 0; m < s->period_k; m++) {
                if (pat[m] == step_delta) {
                    for (uint8_t j = 0; j < s->period_k; j++) ring_push(&s->ring, pat[(m + 1u + j) % s->period_k]);
                    break;
                }
            }
        } else if (s->stride_conf < 3u) {
            /* M12: Advance DCPT delta rings (period 5+ stencils) along replayed DCPT chain. */
            int64_t replay[MAX_OUT_INTERNAL];
            size_t n_rep = (prev_g_valid && ctx->g_ring.cnt >= 2u)
                               ? dcpt_replay_to_sentinel(pred, &ctx->g_ring, prev_g_pg, sentinel_page,
                                                         predicted_prev, step_delta, have_step_delta, replay) : 0;
            if (n_rep == 0 && prev_s_valid && s->ring.cnt >= 2u) {
                n_rep = dcpt_replay_to_sentinel(pred, &s->ring, prev_s_pg, sentinel_page,
                                                predicted_prev, step_delta, have_step_delta, replay);
            }
            if (n_rep > 0) {
                for (size_t i = 0; i < n_rep; i++) { ring_push(&s->ring, replay[i]); ring_push(&ctx->g_ring, replay[i]); }
            } else if (s->stride_conf == 0u && s->period_conf == 0u && have_step_delta && step_delta != 0) {
                ring_push(&s->ring, step_delta); ring_push(&ctx->g_ring, step_delta);
            }
        }
    } else {
        ctx->has_global_prev2 = 0u;
    }

    ctx->global_prev1 = sentinel_page; ctx->has_global_prev1 = 1u;
    ctx->active_sub = sk; ctx->consec_unpred = 0u;

    uint64_t new_rid = sentinel_page >> 6;
    uint64_t prev_rid = (had_prev && (predicted_prev >> 6) != new_rid) ? (predicted_prev >> 6) : s->last_region;
    int entered_new_region = update_stream_region(s, sentinel_page, prev_rid, prev_s_valid);
    s->last_pg = sentinel_page; s->last_tick = pred->tick;
    if (had_prev && s->has_active_wave) record_wave_outcome(pred, s, 1);

    mockingjay_record_access(pred, sentinel_page, 1);
    return emit_for_stream(pred, ctx, s, sentinel_page, predicted_prev, had_prev,
                           entered_new_region, out_pages, max_out);
}

void predictor_feedback_tid(predictor_t *pred, uint32_t tid, int was_useful) {
    if (!pred) return;
    if (was_useful) pred->stats.feedback_useful++; else pred->stats.feedback_wasted++;
    if (!is_hybrid_policy(pred->policy)) return;

    pred->tick++;
    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    substream_t *s = &ctx->subs[ctx->active_sub];
    if (was_useful) {
        s->win_useful++; s->consec_miss = ctx->consec_unpred = 0u;
        s->acc_ewma = ewma_u16(s->acc_ewma, 1024u, 3u);
        bandit_sarsa_update(pred, s, 20);
    } else {
        s->win_wasted++;
        s->acc_ewma = ewma_u16(s->acc_ewma, 0u, 3u);
        bandit_sarsa_update(pred, s, -14);
    }
    uint32_t total = (uint32_t)s->win_useful + (uint32_t)s->win_wasted;
    if (total >= 16u) {
        uint32_t pct = ((uint32_t)s->win_useful * 100u) / total;
        if (pct >= 65u)     s->current_depth = saturating_add_u32(s->current_depth, s->current_depth < 4u ? 2u : 4u, pred->max_depth);
        else if (pct < 20u) { s->current_depth = s->has_active_wave = 0u; }
        else if (pct < 40u) s->current_depth >>= 1;
        if (total >= 64u)   { s->win_useful >>= 1; s->win_wasted >>= 1; }
    }
    pred->stats.current_depth = s->current_depth;
}

void predictor_note_hit(predictor_t *pred, uint32_t tid, uint64_t page_idx, int is_write) {
    if (!pred || page_idx >= pred->num_pages) return;
    pred->tick++;
    pred->stats.evict_hits_noted++;
    tid_ctx_t *ctx = get_or_alloc_tid(pred, tid);
    ctx->dirty_ewma = ewma_u16(ctx->dirty_ewma, is_write ? 1024u : 0u, 4u);
    if (!is_hybrid_policy(pred->policy)) return;

    substream_t *s = &ctx->subs[ctx->active_sub];
    int is_prefetchable = (s->valid && s->current_depth > 0u && s->acc_ewma >= 700u &&
                           (s->stride_conf >= 3u || s->period_conf >= 3u));
    mockingjay_record_access(pred, page_idx, is_prefetchable);
    bingo_record_access(pred, page_idx, s->last_rdelta);
}

float predictor_stream_dirty_ratio(const predictor_t *pred, uint32_t tid) {
    if (!pred || !pred->tid_table) return 0.0f;
    const tid_ctx_t *base = &pred->tid_table[(mix64(tid) & pred->tid_mask) * TID_WAYS];
    for (uint32_t w = 0; w < TID_WAYS; w++) {
        if (base[w].valid && base[w].ptid == tid) {
            float r = (float)base[w].dirty_ewma / 1024.0f;
            return r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
        }
    }
    return 0.0f;
}

int32_t predictor_evict_priority(const predictor_t *pred, uint64_t page_idx) {
    if (!pred || page_idx >= pred->num_pages || !pred->evict_tab || !pred->rdp_table) return 0;
    uint32_t q_now = (uint32_t)(pred->access_ticks >> 4);
    const evict_entry_t *base = &pred->evict_tab[evict_set_for(pred, page_idx) * EVICT_WAYS];
    const rdp_entry_t *rdp = &pred->rdp_table[rdp_idx_for(pred, page_idx)];

    int slot = evict_find_slot(base, page_idx);
    if (slot >= 0) {
        const evict_entry_t *e = &base[slot];
        int32_t score = (int32_t)(min_u32(e->est_reuse_q, 4096u) * 2u + min_u32(q_now - e->last_quantum, 4096u))
                        - (int32_t)min_u32((uint32_t)e->hit_count * 256u, 12000u);
        if (e->flags & EVICT_FLAG_PREFETCHABLE) score += 2048;
        if (rdp->samples >= 2u) {
            if (rdp->friendly_cnt >= 8u) score -= 1024;
            else if (rdp->friendly_cnt <= 2u && e->hit_count <= 1u) score += 2048;
        }
        return score;
    }
    if (rdp->samples >= 2u) return (int32_t)min_u32(rdp->est_reuse_q, 4096u) + (rdp->friendly_cnt >= 8u ? -512 : 1536);
    return 1024;
}

/* Legacy single-stream wrappers (tid = 0, is_write = 0) and stats helpers. */

size_t predictor_observe_and_predict(predictor_t *pred, uint64_t page_idx, uint64_t *out_pages, size_t max_out) {
    return predictor_observe_tid(pred, 0u, page_idx, 0, out_pages, max_out);
}
size_t predictor_advance_sentinel(predictor_t *pred, uint64_t sentinel_page, uint64_t predicted_prev,
                                  uint64_t *out_pages, size_t max_out) {
    return predictor_advance_sentinel_tid(pred, 0u, sentinel_page, predicted_prev, 0, out_pages, max_out);
}
void predictor_feedback(predictor_t *pred, int was_useful) { predictor_feedback_tid(pred, 0u, was_useful); }

void predictor_reset_stats(predictor_t *pred) {
    if (!pred) return;
    uint32_t cur_d = pred->stats.current_depth;
    size_t mem = pred->stats.memory_bytes;
    memset(&pred->stats, 0, sizeof(pred->stats));
    pred->stats.current_depth = cur_d;
    pred->stats.memory_bytes = mem;
}

void predictor_get_stats(const predictor_t *pred, predictor_stats_t *out_stats) {
    if (!pred || !out_stats) return;
    *out_stats = pred->stats;
}
