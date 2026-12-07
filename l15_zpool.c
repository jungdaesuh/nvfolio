#define _GNU_SOURCE
#include "l15_zpool.h"

#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define L15_HAVE_X86_SIMD 1
#else
#define L15_HAVE_X86_SIMD 0
#endif

/* Direct link-time symbols from /usr/lib/x86_64-linux-gnu/liblz4.so.1 (no dlopen). */
extern int LZ4_compressBound(int inputSize);
extern int LZ4_compress_default(const char *src, char *dst, int srcSize, int dstCapacity);
extern int LZ4_compress_fast(const char *src, char *dst, int srcSize, int dstCapacity, int acceleration);
extern int LZ4_decompress_safe(const char *src, char *dst, int compressedSize, int dstCapacity);

#define L15_MAX_PAGE_SIZE      (16u * 1024u * 1024u)
#define L15_PREFILTER_BYTES    2048u
#define L15_PREFILTER_MAX_OUT  1843u /* 90% of 2048 -> ~1.11x pre-filter gate */
#define L15_HARD_MIN_SEGS      2u
#define L15_PREF_MIN_SEGS      4u
#define L15_MAX_SEGS           65536u
#define L15_TARGET_SEG_MIN     (256u * 1024u)

typedef struct {
    uint64_t page_idx;
    uint32_t seg_id;
    uint32_t seg_off;
    uint32_t csz;
    uint32_t gen;
    uint8_t occupied;
    uint8_t is_dirty;
    uint16_t pad;
} l15_slot_t;

typedef struct {
    uint32_t write_pos;
    uint32_t evict_cursor;
    uint32_t live_count;
} l15_seg_t;

typedef struct {
    uint64_t page_idx;
    uint32_t csz;
    uint32_t gen;
} l15_rec_hdr_t;

struct l15_zpool {
    size_t page_size;
    size_t max_bytes;
    size_t total_dram_bytes;
    size_t max_admit_bytes; /* 80% of page_size => R >= 1.25x */

    void *backing_arena; /* Single upfront allocation holding all sub-regions */

    l15_slot_t *table;
    uint32_t table_cap;
    uint32_t table_mask;
    uint32_t max_entries;

    l15_seg_t *segs;
    uint32_t num_segs;
    size_t seg_bytes;
    uint32_t head_seg;
    uint32_t tail_seg;
    uint32_t next_gen;

    uint8_t *data_base;
    uint8_t *comp_scratch;
    size_t comp_scratch_len;
    uint8_t *evict_scratch;
    uint8_t in_evict_cb;

    l15_zpool_stats_t stats;
};

static inline size_t align8(size_t n) {
    return (n + 7u) & ~(size_t)7u;
}

static inline size_t align64(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static inline uint32_t hash_page(uint64_t pg, uint32_t mask) {
    uint64_t x = pg + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x & mask;
}

static inline size_t rec_total_bytes(uint32_t csz) {
    return align8(sizeof(l15_rec_hdr_t) + (size_t)csz);
}

static l15_slot_t *ht_find(const l15_zpool_t *p, uint64_t page_idx) {
    uint32_t idx = hash_page(page_idx, p->table_mask);
    for (uint32_t probe = 0; probe < p->table_cap; probe++) {
        l15_slot_t *s = &p->table[idx];
        if (!s->occupied) return NULL;
        if (s->page_idx == page_idx) return s;
        idx = (idx + 1u) & p->table_mask;
    }
    return NULL;
}

static int ht_insert(l15_zpool_t *p, const l15_slot_t *entry) {
    if (p->stats.live_entries >= p->max_entries) return -ENOSPC;
    uint32_t idx = hash_page(entry->page_idx, p->table_mask);
    for (uint32_t probe = 0; probe < p->table_cap; probe++) {
        l15_slot_t *s = &p->table[idx];
        if (!s->occupied || s->page_idx == entry->page_idx) {
            *s = *entry;
            s->occupied = 1;
            return 0;
        }
        idx = (idx + 1u) & p->table_mask;
    }
    return -ENOSPC;
}

/* Backward-shift deletion keeps probe chains dense with zero tombstones. */
static void ht_delete_slot(l15_zpool_t *p, uint32_t del_idx) {
    uint32_t hole = del_idx;
    uint32_t cur = (hole + 1u) & p->table_mask;
    while (p->table[cur].occupied) {
        uint32_t home = hash_page(p->table[cur].page_idx, p->table_mask);
        uint32_t dist_cur = (cur - home) & p->table_mask;
        uint32_t dist_hole = (cur - hole) & p->table_mask;
        if (dist_cur >= dist_hole) {
            p->table[hole] = p->table[cur];
            hole = cur;
        }
        cur = (cur + 1u) & p->table_mask;
    }
    memset(&p->table[hole], 0, sizeof(p->table[hole]));
}

static void unlink_live_slot(l15_zpool_t *p, l15_slot_t *s) {
    uint32_t seg_id = s->seg_id;
    uint32_t csz = s->csz;
    uint32_t slot_idx = (uint32_t)(s - p->table);
    ht_delete_slot(p, slot_idx);

    if (p->stats.live_entries > 0) p->stats.live_entries--;
    if (p->stats.live_compressed_bytes >= csz) p->stats.live_compressed_bytes -= csz;
    if (p->stats.live_logical_bytes >= p->page_size) p->stats.live_logical_bytes -= p->page_size;

    l15_seg_t *seg = &p->segs[seg_id];
    if (seg->live_count > 0) seg->live_count--;
    if (seg->live_count == 0 && seg_id != p->head_seg) {
        seg->write_pos = 0;
        seg->evict_cursor = 0;
    }
}

static void advance_empty_tails(l15_zpool_t *p) {
    while (p->tail_seg != p->head_seg) {
        l15_seg_t *t = &p->segs[p->tail_seg];
        if (t->live_count > 0) break;
        t->write_pos = 0;
        t->evict_cursor = 0;
        p->tail_seg = (p->tail_seg + 1u) % p->num_segs;
    }
}

static inline uint32_t count_free_segs(const l15_zpool_t *p) {
    uint32_t used = ((p->head_seg + p->num_segs - p->tail_seg) % p->num_segs) + 1u;
    return p->num_segs - used;
}

/* Portable uint64_t OR-reduction all-zero detector (also handles non-SIMD tails). */
static int is_all_zero_scalar(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    for (; off + 32u <= len; off += 32u) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, p + off, 8u);
        memcpy(&w1, p + off + 8u, 8u);
        memcpy(&w2, p + off + 16u, 8u);
        memcpy(&w3, p + off + 24u, 8u);
        if ((w0 | w1 | w2 | w3) != 0ULL) return 0;
    }
    for (; off < len; off++) {
        if (p[off] != 0u) return 0;
    }
    return 1;
}

#if L15_HAVE_X86_SIMD
__attribute__((target("sse2")))
static int is_all_zero_sse2(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const __m128i zero = _mm_setzero_si128();
    size_t off = 0;
    for (; off + 64u <= len; off += 64u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(p + off));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(p + off + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i *)(p + off + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i *)(p + off + 48u));
        __m128i acc = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) != 0xFFFF) return 0;
    }
    return is_all_zero_scalar(p + off, len - off);
}

__attribute__((target("avx2")))
static int is_all_zero_avx2(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    for (; off + 128u <= len; off += 128u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(p + off));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(p + off + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(p + off + 64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(p + off + 96u));
        __m256i acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if (!_mm256_testz_si256(acc, acc)) return 0;
    }
    return is_all_zero_scalar(p + off, len - off);
}

__attribute__((target("avx512f")))
static int is_all_zero_avx512(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    for (; off + 256u <= len; off += 256u) {
        __m512i v0 = _mm512_loadu_si512((const void *)(p + off));
        __m512i v1 = _mm512_loadu_si512((const void *)(p + off + 64u));
        __m512i v2 = _mm512_loadu_si512((const void *)(p + off + 128u));
        __m512i v3 = _mm512_loadu_si512((const void *)(p + off + 192u));
        __m512i acc = _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3));
        if (_mm512_test_epi64_mask(acc, acc) != 0) return 0;
    }
    return is_all_zero_scalar(p + off, len - off);
}
#endif /* L15_HAVE_X86_SIMD */

typedef int (*l15_zero_fn)(const void *buf, size_t len);
static _Atomic int g_zero_init_state = 0; /* 0 = uninit, 1 = initializing, 2 = ready */
static l15_zero_fn g_zero_fn = is_all_zero_scalar;

static void l15_zero_init_slow(void) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_zero_init_state, &expected, 1,
            memory_order_acq_rel, memory_order_acquire)) {
#if L15_HAVE_X86_SIMD
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) {
            g_zero_fn = is_all_zero_avx512;
        } else if (__builtin_cpu_supports("avx2")) {
            g_zero_fn = is_all_zero_avx2;
        } else {
            g_zero_fn = is_all_zero_sse2;
        }
#else
        g_zero_fn = is_all_zero_scalar;
#endif
        atomic_store_explicit(&g_zero_init_state, 2, memory_order_release);
        return;
    }
    while (atomic_load_explicit(&g_zero_init_state, memory_order_acquire) != 2) {
        /* Wait for winning initializer thread. */
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
static void l15_zero_ctor_init(void) {
    if (atomic_load_explicit(&g_zero_init_state, memory_order_acquire) != 2) {
        l15_zero_init_slow();
    }
}
#endif

static inline int is_all_zero(const void *buf, size_t len) {
    /* 1-cycle reject for typical non-zero pages before touching more cache lines. */
    if (len >= 8u) {
        uint64_t head;
        memcpy(&head, buf, sizeof(head));
        if (head != 0ULL) return 0;
    }
    if (__builtin_expect(
            atomic_load_explicit(&g_zero_init_state, memory_order_acquire) != 2, 0)) {
        l15_zero_init_slow();
    }
    return g_zero_fn(buf, len);
}

/* Decode one stored record into dst (size == page_size), using memset for zero folios (csz == 0). */
static int decode_record(const l15_zpool_t *p,
                         uint32_t seg_id,
                         uint32_t off,
                         uint32_t csz,
                         void *dst) {
    if (csz == 0u) {
        memset(dst, 0, p->page_size);
        return 0;
    }
    const uint8_t *src = p->data_base + (size_t)seg_id * p->seg_bytes + off + sizeof(l15_rec_hdr_t);
    int dec = LZ4_decompress_safe((const char *)src, (char *)dst, (int)csz, (int)p->page_size);
    return (dec == (int)p->page_size) ? 0 : -EIO;
}

/* Advance seg->evict_cursor past dead/stale records in seg_id until finding the next live record.
 * Returns 1 if found (populating out_*), or 0 if seg_id has no remaining live records. */
static int find_next_live_in_seg(l15_zpool_t *p,
                                 uint32_t seg_id,
                                 uint32_t *out_off,
                                 size_t *out_rlen,
                                 l15_rec_hdr_t *out_hdr,
                                 l15_slot_t **out_slot) {
    l15_seg_t *seg = &p->segs[seg_id];
    if (seg->live_count == 0) {
        if (seg_id != p->head_seg) {
            seg->write_pos = 0;
            seg->evict_cursor = 0;
        }
        return 0;
    }
    const uint8_t *seg_base = p->data_base + (size_t)seg_id * p->seg_bytes;

    while (seg->evict_cursor < seg->write_pos) {
        uint32_t off = seg->evict_cursor;
        if ((size_t)off + sizeof(l15_rec_hdr_t) > seg->write_pos) break;

        l15_rec_hdr_t hdr;
        memcpy(&hdr, seg_base + off, sizeof(hdr));
        size_t rlen = rec_total_bytes(hdr.csz);
        if ((size_t)off + rlen > seg->write_pos) break;

        l15_slot_t *s = ht_find(p, hdr.page_idx);
        if (s != NULL && s->seg_id == seg_id && s->seg_off == off && s->gen == hdr.gen) {
            *out_off = off;
            *out_rlen = rlen;
            *out_hdr = hdr;
            *out_slot = s;
            return 1;
        }
        seg->evict_cursor = off + (uint32_t)rlen;
    }

    if (seg->live_count == 0 && seg_id != p->head_seg) {
        seg->write_pos = 0;
        seg->evict_cursor = 0;
    }
    return 0;
}

/* Unified single-entry eviction helper used by incremental pacing, reclaim_segment,
 * hash-table pressure eviction, and l15_zpool_drain_oldest.
 * Returns 1 if one live entry was evicted, 0 if seg_id has no live entries, or <0 on error
 * (leaving entry and evict_cursor untouched on failure so retry is lossless). */
static int drain_next_in_seg(l15_zpool_t *p,
                             uint32_t seg_id,
                             l15_evict_cb_t on_evict,
                             void *cb_ctx,
                             int missing_cb_err) {
    uint32_t off = 0;
    size_t rlen = 0;
    l15_rec_hdr_t hdr;
    l15_slot_t *s = NULL;
    if (!find_next_live_in_seg(p, seg_id, &off, &rlen, &hdr, &s)) {
        return 0;
    }

    int is_dirty = (int)s->is_dirty;
    if (is_dirty) {
        if (!on_evict) {
            /* Integrity rule: never silently drop a dirty page! */
            return missing_cb_err;
        }
        int drc = decode_record(p, seg_id, off, hdr.csz, p->evict_scratch);
        if (drc != 0) {
            return drc;
        }
        p->in_evict_cb = 1u;
        int cb_rc = on_evict(hdr.page_idx, 1, p->evict_scratch, cb_ctx);
        p->in_evict_cb = 0u;
        if (cb_rc != 0) {
            return cb_rc < 0 ? cb_rc : -EIO;
        }
        p->stats.evictions_dirty++;
    } else {
        if (on_evict) {
            p->in_evict_cb = 1u;
            int cb_rc = on_evict(hdr.page_idx, 0, NULL, cb_ctx);
            p->in_evict_cb = 0u;
            if (cb_rc != 0) {
                return cb_rc < 0 ? cb_rc : -EIO;
            }
        }
        p->stats.evictions_clean++;
    }

    p->segs[seg_id].evict_cursor = off + (uint32_t)rlen;
    /* Always re-lookup after user callback; never dereference pre-callback slot pointer. */
    l15_slot_t *cur = ht_find(p, hdr.page_idx);
    if (cur != NULL && cur->seg_id == seg_id && cur->seg_off == off && cur->gen == hdr.gen) {
        unlink_live_slot(p, cur);
    }
    return 1;
}

/* Evict at most one oldest live entry across the ring in FIFO segment order. */
static int drain_oldest_one(l15_zpool_t *p,
                            l15_evict_cb_t on_evict,
                            void *cb_ctx,
                            int missing_cb_err) {
    if (p->stats.live_entries == 0) return 0;

    for (uint32_t scanned = 0; scanned < p->num_segs; scanned++) {
        advance_empty_tails(p);
        uint32_t seg_id = p->tail_seg;
        int rc = drain_next_in_seg(p, seg_id, on_evict, cb_ctx, missing_cb_err);
        if (rc != 0) {
            if (rc == 1) advance_empty_tails(p);
            return rc;
        }
        if (seg_id == p->head_seg) break;
        p->segs[seg_id].write_pos = 0;
        p->segs[seg_id].evict_cursor = 0;
        p->tail_seg = (seg_id + 1u) % p->num_segs;
    }
    return 0;
}

/* Reclaim any remaining live entries in seg_id, invoking on_evict for dirty entries (and clean if cb set).
 * Returns 0 once seg_id is completely empty, or -errno if a dirty entry cannot be flushed. */
static int reclaim_segment(l15_zpool_t *p, uint32_t seg_id, l15_evict_cb_t on_evict, void *cb_ctx) {
    l15_seg_t *seg = &p->segs[seg_id];
    if (seg->live_count == 0) {
        seg->write_pos = 0;
        seg->evict_cursor = 0;
        return 0;
    }

    int rc;
    while ((rc = drain_next_in_seg(p, seg_id, on_evict, cb_ctx, -ENOSPC)) == 1) {
    }
    if (rc < 0) return rc;

    seg->write_pos = 0;
    seg->evict_cursor = 0;
    seg->live_count = 0;
    return 0;
}

/* Fast 2 KiB strided (4x512B across all 4 quarters) entropy pre-filter (~0.25 us on Zen 5). */
static int prefilter_compressible(const uint8_t *raw, size_t page_size) {
    if (page_size < 16384u) return 1;
    uint8_t sample[L15_PREFILTER_BYTES];
    char out[2304]; /* >= LZ4_compressBound(2048) == 2072 */
    const size_t q = page_size / 4u;
    memcpy(sample + 0u, raw + 0u, 512u);
    memcpy(sample + 512u, raw + q, 512u);
    memcpy(sample + 1024u, raw + 2u * q, 512u);
    memcpy(sample + 1536u, raw + 3u * q, 512u);

    int csz = LZ4_compress_fast((const char *)sample, out, (int)L15_PREFILTER_BYTES, (int)sizeof(out), 8);
    return (csz > 0 && (uint32_t)csz <= L15_PREFILTER_MAX_OUT);
}

int l15_zpool_create(size_t page_size, size_t max_bytes, l15_zpool_t **out_pool) {
    if (out_pool) *out_pool = NULL;
    if (!out_pool || page_size < 4096u || (page_size % 4096u) != 0 || page_size > L15_MAX_PAGE_SIZE) {
        return -EINVAL;
    }
    int cbound = LZ4_compressBound((int)page_size);
    if (cbound <= 0) return -EINVAL;

    size_t comp_scratch_len = align64((size_t)cbound);
    size_t evict_scratch_len = align64(page_size);
    size_t struct_len = align64(sizeof(l15_zpool_t));

    /* Size hash table to <= max_bytes / 12 (power of 2, minimum 256 slots). */
    size_t ht_budget = max_bytes / 12u;
    uint32_t table_cap = 256u;
    while ((size_t)(table_cap * 2u) * sizeof(l15_slot_t) <= ht_budget && table_cap < (1u << 22)) {
        table_cap <<= 1;
    }
    size_t ht_bytes = align64((size_t)table_cap * sizeof(l15_slot_t));

    size_t fixed_min = struct_len + comp_scratch_len + evict_scratch_len + ht_bytes;
    if (max_bytes <= fixed_min) return -EINVAL;
    size_t avail = max_bytes - fixed_min;

    size_t max_admit_bytes = (page_size * 4u) / 5u; /* Require R >= 1.25x */
    /* Tight segment floor: l15_zpool_put rejects csz > max_admit_bytes, so every
     * admitted record has rec_total_bytes(csz) <= min_seg. */
    size_t min_seg = align64(sizeof(l15_rec_hdr_t) + max_admit_bytes);

    /* Choose segment geometry: keep segments compact (~256 KiB for 64 KiB folios) up
     * to L15_MAX_SEGS so large multi-GiB pools retain small reclamation granularity,
     * while scaling down to 2 segments for small pools (e.g., FI-20a 256 KiB / 64 KiB). */
    size_t target_seg = page_size * 4u;
    if (target_seg < L15_TARGET_SEG_MIN) target_seg = L15_TARGET_SEG_MIN;
    size_t max_fit = avail / (min_seg + sizeof(l15_seg_t));
    if (max_fit < L15_HARD_MIN_SEGS) return -EINVAL;

    size_t raw_segs = avail / target_seg;
    if (raw_segs > max_fit) raw_segs = max_fit;
    uint32_t num_segs = (raw_segs > L15_MAX_SEGS) ? L15_MAX_SEGS
                       : (raw_segs < L15_PREF_MIN_SEGS ? L15_PREF_MIN_SEGS : (uint32_t)raw_segs);
    if ((size_t)num_segs > max_fit) num_segs = (uint32_t)max_fit;

    size_t seg_meta_bytes = 0;
    size_t seg_bytes = 0;
    for (;;) {
        seg_meta_bytes = align64((size_t)num_segs * sizeof(l15_seg_t));
        if (avail > seg_meta_bytes) {
            size_t data_avail = avail - seg_meta_bytes;
            seg_bytes = (data_avail / num_segs) & ~(size_t)63u;
            if (seg_bytes > (1ULL << 30)) seg_bytes = (1ULL << 30);
            if (seg_bytes >= min_seg) break;
        }
        if (num_segs <= L15_HARD_MIN_SEGS) return -EINVAL;
        num_segs--;
    }

    size_t data_cap = seg_bytes * (size_t)num_segs;
    size_t total_dram = struct_len + comp_scratch_len + evict_scratch_len + ht_bytes + seg_meta_bytes + data_cap;
    if (total_dram > max_bytes) return -EINVAL;

    uint8_t *arena = NULL;
    if (posix_memalign((void **)&arena, 64, total_dram) != 0 || !arena) {
        return -ENOMEM;
    }
    memset(arena, 0, total_dram);

    size_t off = 0;
    l15_zpool_t *p = (l15_zpool_t *)(arena + off);
    off += struct_len;
    p->comp_scratch = arena + off;
    off += comp_scratch_len;
    p->evict_scratch = arena + off;
    off += evict_scratch_len;
    p->table = (l15_slot_t *)(arena + off);
    off += ht_bytes;
    p->segs = (l15_seg_t *)(arena + off);
    off += seg_meta_bytes;
    p->data_base = arena + off;

    p->backing_arena = arena;
    p->page_size = page_size;
    p->max_bytes = max_bytes;
    p->total_dram_bytes = total_dram;
    p->max_admit_bytes = max_admit_bytes;
    p->table_cap = table_cap;
    p->table_mask = table_cap - 1u;
    p->max_entries = (table_cap * 7u) / 10u;
    p->num_segs = num_segs;
    p->seg_bytes = seg_bytes;
    p->comp_scratch_len = (size_t)cbound;
    p->head_seg = 0;
    p->tail_seg = 0;
    p->next_gen = 1;

    p->stats.total_dram_bytes = total_dram;
    p->stats.data_capacity_bytes = data_cap;

    *out_pool = p;
    return 0;
}

void l15_zpool_destroy(l15_zpool_t *pool) {
    if (!pool || pool->in_evict_cb) return;
    free(pool->backing_arena);
}

int l15_zpool_put(l15_zpool_t *pool,
                  uint64_t page_idx,
                  const void *raw_page,
                  int is_dirty,
                  l15_evict_cb_t on_evict,
                  void *cb_ctx) {
    if (!pool || !raw_page) return -EINVAL;
    if (pool->in_evict_cb) return -EBUSY;

    /* Always invalidate any stale prior copy before admitting OR bypassing (prevents P308 stale reads). */
    l15_slot_t *existing = ht_find(pool, page_idx);
    if (existing) {
        unlink_live_slot(pool, existing);
        advance_empty_tails(pool);
    }

    int csz = 0;
    if (!is_all_zero(raw_page, pool->page_size)) {
        if (!prefilter_compressible((const uint8_t *)raw_page, pool->page_size)) {
            pool->stats.puts_bypassed_prefilter++;
            return L15_BYPASS_INCOMPRESSIBLE;
        }

        csz = LZ4_compress_default((const char *)raw_page,
                                   (char *)pool->comp_scratch,
                                   (int)pool->page_size,
                                   (int)pool->comp_scratch_len);
        if (csz <= 0 || (size_t)csz > pool->max_admit_bytes) {
            pool->stats.puts_bypassed_ratio++;
            return L15_BYPASS_INCOMPRESSIBLE;
        }
    }

    size_t need = rec_total_bytes((uint32_t)csz);
    if (need > pool->seg_bytes) {
        pool->stats.puts_bypassed_ratio++;
        return L15_BYPASS_INCOMPRESSIBLE;
    }

    /* Ensure hash table has room by draining one oldest entry per excess slot. */
    while (pool->stats.live_entries >= pool->max_entries) {
        int rc = drain_oldest_one(pool, on_evict, cb_ctx, -ENOSPC);
        if (rc < 0) return rc;
        if (rc == 0) return -ENOSPC;
    }

    /* Advance head segment if current segment cannot fit this record. */
    l15_seg_t *hseg = &pool->segs[pool->head_seg];
    if ((size_t)hseg->write_pos + need > pool->seg_bytes) {
        advance_empty_tails(pool);
        uint32_t next_head = (pool->head_seg + 1u) % pool->num_segs;
        if (next_head == pool->tail_seg) {
            int rc = reclaim_segment(pool, pool->tail_seg, on_evict, cb_ctx);
            if (rc != 0) return rc;
            pool->tail_seg = (pool->tail_seg + 1u) % pool->num_segs;
        }
        if (pool->segs[next_head].live_count > 0) {
            int rc = reclaim_segment(pool, next_head, on_evict, cb_ctx);
            if (rc != 0) return rc;
        }
        pool->head_seg = next_head;
        hseg = &pool->segs[pool->head_seg];
        hseg->write_pos = 0;
        hseg->evict_cursor = 0;
    }

    /* Incremental eviction pacing: on pools with >= 8 segments, when free segments
     * reach 1, smoothly drain tail_seg across the puts filling head_seg (typically
     * 1-2 entries per put) so segment wrap does not trigger a full-segment stall.
     * Small pools (< 8 segments) fill head_seg completely to preserve capacity. */
    advance_empty_tails(pool);
    uint32_t free_segs = count_free_segs(pool);
    if (pool->num_segs >= 8u && pool->tail_seg != pool->head_seg && free_segs <= 1u) {
        l15_seg_t *tseg = &pool->segs[pool->tail_seg];
        if (tseg->live_count > 0) {
            size_t rem_head = pool->seg_bytes - ((size_t)hseg->write_pos + need);
            size_t rem_free = (size_t)free_segs * pool->seg_bytes;
            size_t est_rec = need >= 64u ? need : 64u;
            size_t puts_left = (rem_head + rem_free) / est_rec + 1u;
            uint32_t quota = (uint32_t)(((size_t)tseg->live_count + puts_left - 1u) / puts_left);
            if (quota < 1u) quota = 1u;

            for (uint32_t drained = 0; drained < quota; drained++) {
                int rc = drain_next_in_seg(pool, pool->tail_seg, on_evict, cb_ctx, -ENOSPC);
                if (rc == 0) {
                    advance_empty_tails(pool);
                    break;
                }
                if (rc == -ENOSPC && !on_evict) {
                    /* hseg still has space for this record; defer -ENOSPC until truly full. */
                    break;
                }
                if (rc < 0) return rc;
            }
            advance_empty_tails(pool);
        }
    }

    uint32_t off = hseg->write_pos;
    uint32_t gen = pool->next_gen++;
    if (gen == 0) gen = pool->next_gen++;

    l15_rec_hdr_t hdr = {.page_idx = page_idx, .csz = (uint32_t)csz, .gen = gen};
    uint8_t *dst = pool->data_base + (size_t)pool->head_seg * pool->seg_bytes + off;
    memcpy(dst, &hdr, sizeof(hdr));
    if (csz > 0) {
        memcpy(dst + sizeof(hdr), pool->comp_scratch, (size_t)csz);
    }

    l15_slot_t slot = {
        .page_idx = page_idx,
        .seg_id = pool->head_seg,
        .seg_off = off,
        .csz = (uint32_t)csz,
        .gen = gen,
        .occupied = 1,
        .is_dirty = is_dirty ? 1u : 0u,
        .pad = 0,
    };
    int irc = ht_insert(pool, &slot);
    if (irc != 0) return irc;

    hseg->write_pos += (uint32_t)need;
    hseg->live_count++;
    pool->stats.puts_admitted++;
    pool->stats.live_entries++;
    pool->stats.live_compressed_bytes += (uint64_t)csz;
    pool->stats.live_logical_bytes += (uint64_t)pool->page_size;
    return L15_OK;
}

int l15_zpool_get(l15_zpool_t *pool,
                  uint64_t page_idx,
                  void *out_raw_page,
                  int *out_is_dirty,
                  int remove_on_hit) {
    if (!pool || !out_raw_page) return -EINVAL;
    if (remove_on_hit && pool->in_evict_cb) return -EBUSY;
    l15_slot_t *s = ht_find(pool, page_idx);
    if (!s) {
        pool->stats.gets_miss++;
        return L15_NOT_FOUND;
    }

    int drc = decode_record(pool, s->seg_id, s->seg_off, s->csz, out_raw_page);
    if (drc != 0) {
        return drc;
    }

    if (out_is_dirty) *out_is_dirty = (int)s->is_dirty;
    pool->stats.gets_hit++;
    if (remove_on_hit) {
        unlink_live_slot(pool, s);
        advance_empty_tails(pool);
    }
    return L15_OK;
}

int l15_zpool_contains(const l15_zpool_t *pool, uint64_t page_idx) {
    if (!pool) return 0;
    return ht_find(pool, page_idx) != NULL ? 1 : 0;
}

int l15_zpool_remove(l15_zpool_t *pool, uint64_t page_idx) {
    if (!pool) return 0;
    if (pool->in_evict_cb) return -EBUSY;
    l15_slot_t *s = ht_find(pool, page_idx);
    if (!s) return 0;
    unlink_live_slot(pool, s);
    advance_empty_tails(pool);
    return 1;
}

/* Locate the oldest live record in FIFO segment order without removing it.
 * Skips dead/stale log records and empty tail segments. Returns 1 if found, 0 if empty. */
static int find_oldest_live(l15_zpool_t *pool,
                            uint32_t *out_seg_id,
                            uint32_t *out_off,
                            size_t *out_rlen,
                            l15_rec_hdr_t *out_hdr,
                            l15_slot_t **out_slot) {
    if (pool->stats.live_entries == 0) return 0;

    for (uint32_t scanned = 0; scanned < pool->num_segs; scanned++) {
        advance_empty_tails(pool);
        uint32_t seg_id = pool->tail_seg;
        if (find_next_live_in_seg(pool, seg_id, out_off, out_rlen, out_hdr, out_slot)) {
            *out_seg_id = seg_id;
            return 1;
        }
        if (seg_id == pool->head_seg) break;
        pool->segs[seg_id].write_pos = 0;
        pool->segs[seg_id].evict_cursor = 0;
        pool->tail_seg = (seg_id + 1u) % pool->num_segs;
    }
    return 0;
}

int l15_zpool_pop_oldest(l15_zpool_t *pool,
                         uint64_t *out_page_idx,
                         int *out_is_dirty,
                         void *out_raw_page) {
    if (!pool) return -EINVAL;
    if (pool->in_evict_cb) return -EBUSY;

    uint32_t seg_id = 0, off = 0;
    size_t rlen = 0;
    l15_rec_hdr_t hdr;
    l15_slot_t *s = NULL;
    if (!find_oldest_live(pool, &seg_id, &off, &rlen, &hdr, &s)) {
        return 0;
    }

    /* M10: Never drop a dirty entry when caller cannot receive its identity and bytes. */
    if (s->is_dirty && (!out_raw_page || !out_page_idx)) {
        return -EINVAL;
    }

    if (out_raw_page) {
        int drc = decode_record(pool, seg_id, off, hdr.csz, out_raw_page);
        if (drc != 0) return drc;
    }

    int is_dirty = (int)s->is_dirty;
    if (out_page_idx) *out_page_idx = hdr.page_idx;
    if (out_is_dirty) *out_is_dirty = is_dirty;

    if (is_dirty) pool->stats.evictions_dirty++;
    else pool->stats.evictions_clean++;

    pool->segs[seg_id].evict_cursor = off + (uint32_t)rlen;
    unlink_live_slot(pool, s);
    advance_empty_tails(pool);
    return 1;
}

int l15_zpool_drain_oldest(l15_zpool_t *pool,
                           l15_evict_cb_t on_evict,
                           void *cb_ctx) {
    if (!pool) return -EINVAL;
    if (pool->in_evict_cb) return -EBUSY;
    return drain_oldest_one(pool, on_evict, cb_ctx, -EINVAL);
}

void l15_zpool_get_stats(const l15_zpool_t *pool, l15_zpool_stats_t *out_stats) {
    if (!pool || !out_stats) return;
    *out_stats = pool->stats;
}
