#define _GNU_SOURCE
#include "l15_zpool.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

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
#define L15_MAX_SEGS           256u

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

/* Reclaim all live entries in seg_id, invoking on_evict for dirty entries (and clean if cb set).
 * Returns 0 once seg_id is completely empty, or -errno if a dirty entry cannot be flushed. */
static int reclaim_segment(l15_zpool_t *p, uint32_t seg_id, l15_evict_cb_t on_evict, void *cb_ctx) {
    l15_seg_t *seg = &p->segs[seg_id];
    if (seg->live_count == 0) {
        seg->write_pos = 0;
        seg->evict_cursor = 0;
        return 0;
    }

    uint8_t *seg_base = p->data_base + (size_t)seg_id * p->seg_bytes;
    while (seg->evict_cursor < seg->write_pos) {
        uint32_t off = seg->evict_cursor;
        if ((size_t)off + sizeof(l15_rec_hdr_t) > seg->write_pos) break;

        l15_rec_hdr_t hdr;
        memcpy(&hdr, seg_base + off, sizeof(hdr));
        size_t rlen = rec_total_bytes(hdr.csz);
        if ((size_t)off + rlen > seg->write_pos) break;

        l15_slot_t *s = ht_find(p, hdr.page_idx);
        int is_live = (s != NULL && s->seg_id == seg_id && s->seg_off == off && s->gen == hdr.gen);
        if (!is_live) {
            seg->evict_cursor += (uint32_t)rlen;
            continue;
        }

        int is_dirty = (int)s->is_dirty;
        if (is_dirty) {
            if (!on_evict) {
                /* Integrity rule: never silently drop a dirty page! */
                return -ENOSPC;
            }
            int dec = LZ4_decompress_safe((const char *)(seg_base + off + sizeof(l15_rec_hdr_t)),
                                          (char *)p->evict_scratch,
                                          (int)hdr.csz,
                                          (int)p->page_size);
            if (dec != (int)p->page_size) {
                return -EIO;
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

        seg->evict_cursor = off + (uint32_t)rlen;
        /* Always re-lookup after user callback; never dereference pre-callback slot pointer. */
        l15_slot_t *cur = ht_find(p, hdr.page_idx);
        if (cur != NULL && cur->seg_id == seg_id && cur->seg_off == off && cur->gen == hdr.gen) {
            unlink_live_slot(p, cur);
        }
    }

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

    /* Choose segment geometry (prefer 4..256 segments, scaling down to 2 for small pools
     * such as 256 KiB / 64 KiB folios so each segment still holds any admitted record). */
    size_t target_seg = page_size * 4u;
    if (target_seg < 256u * 1024u) target_seg = 256u * 1024u;
    size_t raw_segs = avail / target_seg;
    uint32_t num_segs = (raw_segs > L15_MAX_SEGS) ? L15_MAX_SEGS
                       : (raw_segs < L15_PREF_MIN_SEGS ? L15_PREF_MIN_SEGS : (uint32_t)raw_segs);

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

    if (!prefilter_compressible((const uint8_t *)raw_page, pool->page_size)) {
        pool->stats.puts_bypassed_prefilter++;
        return L15_BYPASS_INCOMPRESSIBLE;
    }

    int csz = LZ4_compress_default((const char *)raw_page,
                                   (char *)pool->comp_scratch,
                                   (int)pool->page_size,
                                   (int)pool->comp_scratch_len);
    if (csz <= 0 || (size_t)csz > pool->max_admit_bytes) {
        pool->stats.puts_bypassed_ratio++;
        return L15_BYPASS_INCOMPRESSIBLE;
    }

    size_t need = rec_total_bytes((uint32_t)csz);
    if (need > pool->seg_bytes) {
        pool->stats.puts_bypassed_ratio++;
        return L15_BYPASS_INCOMPRESSIBLE;
    }

    /* Ensure hash table has room by reclaiming oldest segment(s) if full. */
    while (pool->stats.live_entries >= pool->max_entries) {
        advance_empty_tails(pool);
        uint32_t victim_seg = pool->tail_seg;
        int rc = reclaim_segment(pool, victim_seg, on_evict, cb_ctx);
        if (rc != 0) return rc;
        if (victim_seg != pool->head_seg) {
            pool->tail_seg = (victim_seg + 1u) % pool->num_segs;
        }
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
        pool->head_seg = next_head;
        hseg = &pool->segs[pool->head_seg];
        if (hseg->live_count > 0) {
            int rc = reclaim_segment(pool, pool->head_seg, on_evict, cb_ctx);
            if (rc != 0) return rc;
        }
        hseg->write_pos = 0;
        hseg->evict_cursor = 0;
    }

    uint32_t off = hseg->write_pos;
    uint32_t gen = pool->next_gen++;
    if (gen == 0) gen = pool->next_gen++;

    l15_rec_hdr_t hdr = {.page_idx = page_idx, .csz = (uint32_t)csz, .gen = gen};
    uint8_t *dst = pool->data_base + (size_t)pool->head_seg * pool->seg_bytes + off;
    memcpy(dst, &hdr, sizeof(hdr));
    memcpy(dst + sizeof(hdr), pool->comp_scratch, (size_t)csz);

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

    const uint8_t *src = pool->data_base + (size_t)s->seg_id * pool->seg_bytes + s->seg_off + sizeof(l15_rec_hdr_t);
    int dec = LZ4_decompress_safe((const char *)src,
                                  (char *)out_raw_page,
                                  (int)s->csz,
                                  (int)pool->page_size);
    if (dec != (int)pool->page_size) {
        return -EIO;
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
        l15_seg_t *seg = &pool->segs[seg_id];
        const uint8_t *seg_base = pool->data_base + (size_t)seg_id * pool->seg_bytes;
        while (seg->evict_cursor < seg->write_pos) {
            uint32_t off = seg->evict_cursor;
            if ((size_t)off + sizeof(l15_rec_hdr_t) > seg->write_pos) break;
            l15_rec_hdr_t hdr;
            memcpy(&hdr, seg_base + off, sizeof(hdr));
            size_t rlen = rec_total_bytes(hdr.csz);
            if ((size_t)off + rlen > seg->write_pos) break;

            l15_slot_t *s = ht_find(pool, hdr.page_idx);
            int is_live = (s != NULL && s->seg_id == seg_id && s->seg_off == off && s->gen == hdr.gen);
            if (!is_live) {
                seg->evict_cursor = off + (uint32_t)rlen;
                continue;
            }

            *out_seg_id = seg_id;
            *out_off = off;
            *out_rlen = rlen;
            *out_hdr = hdr;
            *out_slot = s;
            return 1;
        }
        if (seg_id == pool->head_seg) break;
        seg->write_pos = 0;
        seg->evict_cursor = 0;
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
        const uint8_t *csrc = pool->data_base + (size_t)seg_id * pool->seg_bytes + off + sizeof(l15_rec_hdr_t);
        int dec = LZ4_decompress_safe((const char *)csrc,
                                      (char *)out_raw_page,
                                      (int)hdr.csz,
                                      (int)pool->page_size);
        if (dec != (int)pool->page_size) return -EIO;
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

    uint32_t seg_id = 0, off = 0;
    size_t rlen = 0;
    l15_rec_hdr_t hdr;
    l15_slot_t *s = NULL;
    if (!find_oldest_live(pool, &seg_id, &off, &rlen, &hdr, &s)) {
        return 0;
    }

    int is_dirty = (int)s->is_dirty;
    if (is_dirty) {
        if (!on_evict) {
            return -EINVAL;
        }
        const uint8_t *csrc = pool->data_base + (size_t)seg_id * pool->seg_bytes + off + sizeof(l15_rec_hdr_t);
        int dec = LZ4_decompress_safe((const char *)csrc,
                                      (char *)pool->evict_scratch,
                                      (int)hdr.csz,
                                      (int)pool->page_size);
        if (dec != (int)pool->page_size) {
            return -EIO;
        }
        pool->in_evict_cb = 1u;
        int cb_rc = on_evict(hdr.page_idx, 1, pool->evict_scratch, cb_ctx);
        pool->in_evict_cb = 0u;
        if (cb_rc != 0) {
            return cb_rc < 0 ? cb_rc : -EIO;
        }
        pool->stats.evictions_dirty++;
    } else {
        if (on_evict) {
            pool->in_evict_cb = 1u;
            int cb_rc = on_evict(hdr.page_idx, 0, NULL, cb_ctx);
            pool->in_evict_cb = 0u;
            if (cb_rc != 0) {
                return cb_rc < 0 ? cb_rc : -EIO;
            }
        }
        pool->stats.evictions_clean++;
    }

    pool->segs[seg_id].evict_cursor = off + (uint32_t)rlen;
    /* Always re-lookup after user callback; never dereference pre-callback slot pointer. */
    l15_slot_t *cur = ht_find(pool, hdr.page_idx);
    if (cur != NULL && cur->seg_id == seg_id && cur->seg_off == off && cur->gen == hdr.gen) {
        unlink_live_slot(pool, cur);
    }
    advance_empty_tails(pool);
    return 1;
}

void l15_zpool_get_stats(const l15_zpool_t *pool, l15_zpool_stats_t *out_stats) {
    if (!pool || !out_stats) return;
    *out_stats = pool->stats;
}
