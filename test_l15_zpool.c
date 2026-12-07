#define _GNU_SOURCE
#include "l15_zpool.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                             \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                 \
        }                                                                                 \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void gen_incompressible_page(uint8_t *dst, size_t len, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < len; i += 8) {
        uint64_t v = splitmix64(&s);
        memcpy(dst + i, &v, 8);
    }
}

/* Realistic ~3.1x compressible structured heap + smooth FP64 PDE page (unique per page_idx/gen). */
static void gen_realistic_3x_page(uint8_t *dst, size_t len, uint64_t page_idx, uint64_t gen) {
    uint64_t rng = (page_idx + 1ULL) * 0x9e3779b97f4a7c15ULL ^ (gen * 0xbf58476d1ce4e5b9ULL);
    size_t n_rec = len / 64u;
    for (size_t i = 0; i < n_rec; i++) {
        uint64_t *r = (uint64_t *)(dst + i * 64u);
        r[0] = 0x00007f8a10000000ULL + ((page_idx & 0xffULL) << 16) + i * 64ULL;
        r[1] = r[0] + 64ULL;
        r[2] = (page_idx << 12) | i;
        r[3] = splitmix64(&rng) & 0xffffULL;
        r[4] = 0;
        r[5] = gen;
        r[6] = (i % 7u == 0) ? splitmix64(&rng) : 0ULL;
        r[7] = 0x0000000100000004ULL;
    }
}

/* Smooth scientific FP64 PDE grid (~3.0x LZ4). */
static void gen_pde_page(uint8_t *dst, size_t len, uint64_t page_idx) {
    double *d = (double *)dst;
    size_t n = len / sizeof(double);
    double phase = (double)(page_idx & 63u) * 0.13;
    for (size_t i = 0; i < n; i++) {
        d[i] = (i % 16u < 4u) ? 0.0 : round(1000.0 * sin((double)i * 0.01 + phase)) * 0.001;
    }
}

static void test_validation_and_budget_cap(void) {
    /* DS2 A5: failed create MUST set *out_pool = NULL even when pre-initialized to garbage. */
    l15_zpool_t *p = (l15_zpool_t *)(uintptr_t)0xdeadbeefULL;
    CHECK(l15_zpool_create(0, 4 * 1024 * 1024, &p) == -EINVAL && p == NULL,
          "page_size=0 must fail and zero *out_pool");
    p = (l15_zpool_t *)(uintptr_t)0xdeadbeefULL;
    CHECK(l15_zpool_create(4095, 4 * 1024 * 1024, &p) == -EINVAL && p == NULL,
          "unaligned page_size must fail and zero *out_pool");
    p = (l15_zpool_t *)(uintptr_t)0xdeadbeefULL;
    CHECK(l15_zpool_create(65536, 128 * 1024, &p) == -EINVAL && p == NULL,
          "tiny max_bytes must fail and zero *out_pool");
    CHECK(l15_zpool_create(65536, 4 * 1024 * 1024, NULL) == -EINVAL, "NULL out must fail");

    const size_t caps[] = {1024 * 1024, 4 * 1024 * 1024, 48 * 1024 * 1024};
    for (size_t ci = 0; ci < 3; ci++) {
        int rc = l15_zpool_create(65536, caps[ci], &p);
        CHECK(rc == 0 && p != NULL, "create cap=%zu failed rc=%d", caps[ci], rc);
        if (rc == 0) {
            l15_zpool_stats_t st;
            l15_zpool_get_stats(p, &st);
            CHECK(st.total_dram_bytes <= caps[ci],
                  "total_dram_bytes %" PRIu64 " exceeded cap %zu", st.total_dram_bytes, caps[ci]);
            CHECK(st.data_capacity_bytes < st.total_dram_bytes, "data_cap sanity");
            l15_zpool_destroy(p);
        }
    }
}

static void test_bypass_and_stale_invalidation(void) {
    l15_zpool_t *p = NULL;
    CHECK(l15_zpool_create(65536, 2 * 1024 * 1024, &p) == 0, "create failed");
    uint8_t *buf_c = aligned_alloc(4096, 65536);
    uint8_t *buf_r = aligned_alloc(4096, 65536);
    uint8_t *buf_out = aligned_alloc(4096, 65536);

    gen_realistic_3x_page(buf_c, 65536, 7, 1);
    gen_incompressible_page(buf_r, 65536, 0xdeadbeefULL);

    /* Admit compressible page 7. */
    CHECK(l15_zpool_put(p, 7, buf_c, 0, NULL, NULL) == L15_OK, "put compressible failed");
    CHECK(l15_zpool_contains(p, 7) == 1, "contains(7) must be 1");
    int dirty = -1;
    CHECK(l15_zpool_get(p, 7, buf_out, &dirty, 0) == L15_OK, "get(7) failed");
    CHECK(dirty == 0 && memcmp(buf_c, buf_out, 65536) == 0, "round-trip mismatch on page 7");

    /* Overwrite page 7 with incompressible data -> MUST bypass AND invalidate stale copy! */
    int rc = l15_zpool_put(p, 7, buf_r, 1, NULL, NULL);
    CHECK(rc == L15_BYPASS_INCOMPRESSIBLE, "incompressible must bypass, got %d", rc);
    CHECK(l15_zpool_contains(p, 7) == 0, "stale page 7 MUST be invalidated after bypass!");
    CHECK(l15_zpool_get(p, 7, buf_out, NULL, 0) == L15_NOT_FOUND, "stale page 7 resurrected!");

    /* Construct borderline page that passes 4K prefilter (~20% zero) but fails full 1.25x ratio (>80% random). */
    gen_incompressible_page(buf_r, 65536, 0x11223344ULL);
    /* Make the 4 sampled 1K windows 50% zero so prefilter passes, while rest of page is random (~87% size). */
    for (size_t q = 0; q < 4; q++) {
        memset(buf_r + q * 16384u, 0, 512u);
    }
    rc = l15_zpool_put(p, 8, buf_r, 0, NULL, NULL);
    CHECK(rc == L15_BYPASS_INCOMPRESSIBLE, "borderline <1.25x page must bypass, got %d", rc);

    l15_zpool_stats_t st;
    l15_zpool_get_stats(p, &st);
    CHECK(st.puts_bypassed_prefilter >= 1, "expected prefilter bypass >= 1");
    CHECK(st.puts_bypassed_ratio >= 1, "expected ratio bypass >= 1");
    CHECK(st.live_entries == 0 && st.live_compressed_bytes == 0, "pool should be empty");

    free(buf_c);
    free(buf_r);
    free(buf_out);
    l15_zpool_destroy(p);
}

typedef struct {
    uint8_t *disk;       /* Shadow disk oracle: num_pages * 65536 */
    uint64_t num_pages;
    int fail_after;      /* If >= 0, fail dirty callback once dirty_flushes == fail_after */
    int dirty_flushes;
    int clean_evicts;
} oracle_ctx_t;

static int oracle_evict_cb(uint64_t page_idx, int is_dirty, const void *raw_page, void *ctx) {
    oracle_ctx_t *o = (oracle_ctx_t *)ctx;
    if (is_dirty) {
        if (o->fail_after >= 0 && o->dirty_flushes == o->fail_after) {
            return -EIO;
        }
        if (page_idx >= o->num_pages || !raw_page) return -EINVAL;
        memcpy(o->disk + page_idx * 65536u, raw_page, 65536u);
        o->dirty_flushes++;
    } else {
        o->clean_evicts++;
    }
    return 0;
}

static void test_dirty_safety_and_stateful_oracle(void) {
    const uint64_t N = 256;
    const size_t cap = 2 * 1024 * 1024; /* 2 MiB -> holds ~75–85 compressed 3x pages -> wraps ~3x! */
    l15_zpool_t *p = NULL;
    CHECK(l15_zpool_create(65536, cap, &p) == 0, "create 2M failed");

    uint8_t *truth = calloc(N, 65536);
    uint8_t *disk = calloc(N, 65536);
    uint8_t *tmp = aligned_alloc(4096, 65536);
    CHECK(truth && disk && tmp, "alloc oracle buffers failed");

    /* 1. Verify dirty pages are NEVER silently dropped when on_evict == NULL. */
    int saw_enospc = 0;
    uint64_t admitted = 0;
    for (uint64_t pg = 0; pg < N; pg++) {
        gen_realistic_3x_page(tmp, 65536, pg, 1);
        memcpy(truth + pg * 65536u, tmp, 65536u);
        int rc = l15_zpool_put(p, pg, tmp, 1, NULL, NULL);
        if (rc == -ENOSPC) {
            saw_enospc = 1;
            break;
        }
        CHECK(rc == L15_OK, "unexpected put rc=%d at pg=%" PRIu64, rc, pg);
        admitted++;
    }
    CHECK(saw_enospc == 1 && admitted > 32, "expected -ENOSPC on full dirty pool (admitted=%" PRIu64 ")", admitted);
    for (uint64_t pg = 0; pg < admitted; pg++) {
        int dirty = 0;
        int grc = l15_zpool_get(p, pg, tmp, &dirty, 0);
        CHECK(grc == L15_OK && dirty == 1 && memcmp(tmp, truth + pg * 65536u, 65536) == 0,
              "dirty page %" PRIu64 " lost/corrupted after -ENOSPC!", pg);
    }

    /* 2. Verify mid-segment callback error leaves the failed dirty page intact! */
    oracle_ctx_t oct = {.disk = disk, .num_pages = N, .fail_after = 2, .dirty_flushes = 0, .clean_evicts = 0};
    gen_realistic_3x_page(tmp, 65536, admitted, 1);
    int err_rc = l15_zpool_put(p, admitted, tmp, 1, oracle_evict_cb, &oct);
    CHECK(err_rc == -EIO, "expected -EIO from failing callback, got %d", err_rc);
    /* Every previously admitted page MUST exist EITHER in pool OR in disk with exact bytes! */
    for (uint64_t pg = 0; pg < admitted; pg++) {
        if (l15_zpool_get(p, pg, tmp, NULL, 0) == L15_OK) {
            CHECK(memcmp(tmp, truth + pg * 65536u, 65536) == 0, "pool mismatch after cb error pg=%" PRIu64, pg);
        } else {
            CHECK(memcmp(disk + pg * 65536u, truth + pg * 65536u, 65536) == 0,
                  "dirty page %" PRIu64 " LOST across pool+disk after cb error!", pg);
        }
    }

    /* 3. Heavy wrap-around stateful fuzz (600 ops: mixed clean/dirty puts, ABA overwrites, removes, pop_oldest). */
    l15_zpool_destroy(p);
    CHECK(l15_zpool_create(65536, cap, &p) == 0, "recreate 2M failed");
    memset(disk, 0, N * 65536u);
    memset(truth, 0, N * 65536u);
    oct = (oracle_ctx_t){.disk = disk, .num_pages = N, .fail_after = -1, .dirty_flushes = 0, .clean_evicts = 0};

    /* Seed disk & truth identically for all N pages. */
    for (uint64_t pg = 0; pg < N; pg++) {
        gen_realistic_3x_page(tmp, 65536, pg, 0);
        memcpy(disk + pg * 65536u, tmp, 65536u);
        memcpy(truth + pg * 65536u, tmp, 65536u);
    }

    uint64_t rng = 0x55aa12349876ULL;
    for (uint64_t step = 1; step <= 600; step++) {
        uint64_t op = splitmix64(&rng) % 10u;
        uint64_t pg = splitmix64(&rng) % N;
        if (op < 6u) {
            int dirty = (splitmix64(&rng) & 1u) != 0;
            if (dirty) {
                gen_realistic_3x_page(tmp, 65536, pg, step);
                memcpy(truth + pg * 65536u, tmp, 65536u);
            } else {
                /* Clean put must match current disk copy (modeling clean eviction from L1). */
                memcpy(tmp, disk + pg * 65536u, 65536u);
                memcpy(truth + pg * 65536u, tmp, 65536u);
            }
            int rc = l15_zpool_put(p, pg, tmp, dirty, oracle_evict_cb, &oct);
            CHECK(rc == L15_OK, "fuzz step %" PRIu64 " put rc=%d", step, rc);
        } else if (op < 8u) {
            int dirty = 0;
            int rc = l15_zpool_get(p, pg, tmp, &dirty, 1);
            if (rc == L15_OK) {
                CHECK(memcmp(tmp, truth + pg * 65536u, 65536) == 0, "fuzz get mismatch pg=%" PRIu64, pg);
                if (dirty) {
                    /* Simulates L1 taking ownership and later writing back to disk. */
                    memcpy(disk + pg * 65536u, tmp, 65536u);
                }
            } else {
                CHECK(rc == L15_NOT_FOUND, "fuzz get unexpected rc=%d", rc);
                CHECK(memcmp(disk + pg * 65536u, truth + pg * 65536u, 65536) == 0,
                      "fuzz miss disk!=truth pg=%" PRIu64, pg);
            }
        } else {
            uint64_t popped_pg = 0;
            int popped_dirty = 0;
            int prc = l15_zpool_pop_oldest(p, &popped_pg, &popped_dirty, tmp);
            CHECK(prc >= 0, "pop_oldest failed rc=%d", prc);
            if (prc == 1 && popped_dirty) {
                memcpy(disk + popped_pg * 65536u, tmp, 65536u);
            }
        }
        l15_zpool_stats_t st;
        l15_zpool_get_stats(p, &st);
        CHECK(st.total_dram_bytes <= cap, "budget breach!");
        CHECK(st.live_compressed_bytes <= st.data_capacity_bytes, "compressed bytes > data_cap!");
    }

    /* Final drain via pop_oldest + full parity check against truth! */
    uint64_t popped_pg = 0;
    int popped_dirty = 0;
    while (l15_zpool_pop_oldest(p, &popped_pg, &popped_dirty, tmp) == 1) {
        if (popped_dirty) {
            memcpy(disk + popped_pg * 65536u, tmp, 65536u);
        }
    }
    for (uint64_t pg = 0; pg < N; pg++) {
        CHECK(memcmp(disk + pg * 65536u, truth + pg * 65536u, 65536) == 0,
              "final oracle mismatch pg=%" PRIu64, pg);
    }

    l15_zpool_stats_t st;
    l15_zpool_get_stats(p, &st);
    CHECK(st.live_entries == 0 && st.live_compressed_bytes == 0, "post-drain not empty");

    free(truth);
    free(disk);
    free(tmp);
    l15_zpool_destroy(p);
}

typedef struct {
    int should_fail;
    int calls;
    uint64_t last_pg;
    int last_dirty;
    uint8_t captured[65536];
} drain_cb_ctx_t;

static int test_drain_cb(uint64_t page_idx, int is_dirty, const void *raw_page, void *ctx) {
    drain_cb_ctx_t *c = (drain_cb_ctx_t *)ctx;
    c->calls++;
    c->last_pg = page_idx;
    c->last_dirty = is_dirty;
    if (c->should_fail) return -EIO;
    if (is_dirty && raw_page) {
        memcpy(c->captured, raw_page, 65536u);
    }
    return 0;
}

static void test_m10_m5_drain_and_counters(void) {
    l15_zpool_t *p = NULL;
    CHECK(l15_zpool_create(65536, 2 * 1024 * 1024, &p) == 0 && p != NULL, "create failed");
    uint8_t *dirty_src = aligned_alloc(4096, 65536);
    uint8_t *clean_src = aligned_alloc(4096, 65536);
    uint8_t *out_buf = aligned_alloc(4096, 65536);
    CHECK(dirty_src && clean_src && out_buf, "alloc failed");

    gen_realistic_3x_page(dirty_src, 65536, 42, 7);
    gen_realistic_3x_page(clean_src, 65536, 55, 3);

    /* Empty & NULL drain_oldest edge cases. */
    CHECK(l15_zpool_drain_oldest(NULL, NULL, NULL) == -EINVAL, "NULL pool drain must return -EINVAL");
    CHECK(l15_zpool_drain_oldest(p, NULL, NULL) == 0, "empty pool drain must return 0");

    /* Insert dirty page 42 (oldest) and clean page 55. */
    CHECK(l15_zpool_put(p, 42, dirty_src, 1, NULL, NULL) == L15_OK, "put dirty 42 failed");
    CHECK(l15_zpool_put(p, 55, clean_src, 0, NULL, NULL) == L15_OK, "put clean 55 failed");

    /* M10: pop_oldest with NULL out_raw_page or NULL out_page_idx on dirty entry MUST fail with -EINVAL
     * and leave pool completely untouched! */
    uint64_t pg = 999;
    int is_d = -1;
    CHECK(l15_zpool_pop_oldest(p, &pg, &is_d, NULL) == -EINVAL,
          "M10: pop_oldest(..., NULL raw) on dirty MUST return -EINVAL");
    CHECK(l15_zpool_pop_oldest(p, NULL, &is_d, out_buf) == -EINVAL,
          "M10: pop_oldest(NULL pg, ...) on dirty MUST return -EINVAL");
    CHECK(l15_zpool_contains(p, 42) == 1, "M10: dirty entry 42 was lost after -EINVAL!");
    CHECK(l15_zpool_get(p, 42, out_buf, &is_d, 0) == L15_OK && is_d == 1 &&
          memcmp(out_buf, dirty_src, 65536) == 0,
          "M10: dirty entry 42 bytes corrupted after -EINVAL!");

    l15_zpool_stats_t st;
    l15_zpool_get_stats(p, &st);
    CHECK(st.evictions_dirty == 0 && st.evictions_clean == 0 && st.live_entries == 2,
          "M10: counters/live_entries altered on failed pop");

    /* M5: drain_oldest with NULL cb on dirty entry -> -EINVAL, untouched. */
    CHECK(l15_zpool_drain_oldest(p, NULL, NULL) == -EINVAL,
          "M5: drain_oldest(NULL cb) on dirty MUST return -EINVAL");
    CHECK(l15_zpool_contains(p, 42) == 1, "M5: dirty entry 42 lost on NULL cb");

    /* M5: drain_oldest with failing callback (-EIO) -> returns -EIO, entry & cursor untouched! */
    drain_cb_ctx_t dctx;
    memset(&dctx, 0, sizeof(dctx));
    dctx.should_fail = 1;
    CHECK(l15_zpool_drain_oldest(p, test_drain_cb, &dctx) == -EIO,
          "M5: failing cb must propagate -EIO");
    CHECK(dctx.calls == 1 && dctx.last_pg == 42 && dctx.last_dirty == 1,
          "M5: failing cb saw wrong args");
    CHECK(l15_zpool_contains(p, 42) == 1, "M5: dirty entry 42 lost after failing cb!");
    l15_zpool_get_stats(p, &st);
    CHECK(st.evictions_dirty == 0 && st.live_entries == 2,
          "M5: evictions_dirty incremented on failed drain!");

    /* M5: retry drain_oldest with succeeding callback -> returns 1, exact bytes flushed, counter++! */
    dctx.should_fail = 0;
    CHECK(l15_zpool_drain_oldest(p, test_drain_cb, &dctx) == 1,
          "M5: retry drain_oldest must return 1");
    CHECK(dctx.last_pg == 42 && dctx.last_dirty == 1 &&
          memcmp(dctx.captured, dirty_src, 65536) == 0,
          "M5: drained dirty bytes mismatch!");
    CHECK(l15_zpool_contains(p, 42) == 0, "M5: drained dirty entry 42 still present");
    l15_zpool_get_stats(p, &st);
    CHECK(st.evictions_dirty == 1 && st.evictions_clean == 0 && st.live_entries == 1,
          "M5: evictions_dirty expected 1, got %" PRIu64, st.evictions_dirty);

    /* M5: clean entry with failing callback -> preserved untouched; then NULL cb -> drained cleanly! */
    dctx.should_fail = 1;
    CHECK(l15_zpool_drain_oldest(p, test_drain_cb, &dctx) == -EIO,
          "M5: failing cb on clean entry must return -EIO");
    CHECK(l15_zpool_contains(p, 55) == 1, "M5: clean entry 55 lost on failing cb");
    CHECK(l15_zpool_drain_oldest(p, NULL, NULL) == 1,
          "M5: drain_oldest(NULL cb) on clean entry must return 1");
    CHECK(l15_zpool_contains(p, 55) == 0, "M5: clean entry 55 still present after drain");
    CHECK(l15_zpool_drain_oldest(p, NULL, NULL) == 0, "pool should now be empty");
    l15_zpool_get_stats(p, &st);
    CHECK(st.evictions_clean == 1 && st.evictions_dirty == 1 && st.live_entries == 0,
          "M5: unexpected post-drain counters clean=%" PRIu64 " dirty=%" PRIu64,
          st.evictions_clean, st.evictions_dirty);

    /* DS2 Minor 3: pop_oldest increments evictions_clean and evictions_dirty properly. */
    CHECK(l15_zpool_put(p, 77, clean_src, 0, NULL, NULL) == L15_OK, "put clean 77 failed");
    CHECK(l15_zpool_put(p, 78, dirty_src, 1, NULL, NULL) == L15_OK, "put dirty 78 failed");
    CHECK(l15_zpool_pop_oldest(p, &pg, &is_d, NULL) == 1 && pg == 77 && is_d == 0,
          "pop_oldest clean 77 with NULL raw must succeed");
    CHECK(l15_zpool_pop_oldest(p, &pg, &is_d, out_buf) == 1 && pg == 78 && is_d == 1 &&
          memcmp(out_buf, dirty_src, 65536) == 0,
          "pop_oldest dirty 78 must succeed with exact bytes");
    l15_zpool_get_stats(p, &st);
    CHECK(st.evictions_clean == 2 && st.evictions_dirty == 2 && st.live_entries == 0,
          "DS2 Minor 3: expected clean=2 dirty=2, got clean=%" PRIu64 " dirty=%" PRIu64,
          st.evictions_clean, st.evictions_dirty);

    free(dirty_src);
    free(clean_src);
    free(out_buf);
    l15_zpool_destroy(p);
}

static uint32_t test_hash_page_mirror(uint64_t pg, uint32_t mask) {
    uint64_t x = pg + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x & mask;
}

static void test_small_256k_pool(void) {
    /* M4: 256 KiB pool for 64 KiB folios (matches FI-20a: 4 x 64 KiB) MUST succeed,
     * respect strict budget <= 256 KiB, and store/evict dirty folios cleanly with 2 segments. */
    const size_t cap = 256 * 1024;
    l15_zpool_t *p = NULL;
    int rc = l15_zpool_create(65536, cap, &p);
    CHECK(rc == 0 && p != NULL, "M4: 256 KiB / 64 KiB create failed rc=%d", rc);
    if (rc != 0 || !p) return;

    l15_zpool_stats_t st;
    l15_zpool_get_stats(p, &st);
    CHECK(st.total_dram_bytes <= cap, "M4: total_dram %" PRIu64 " > %zu", st.total_dram_bytes, cap);
    CHECK(st.data_capacity_bytes >= 2u * 52480u,
          "M4: data_capacity_bytes %" PRIu64 " too small for 2 minimal segments", st.data_capacity_bytes);

    const uint64_t N = 24;
    uint8_t *truth = calloc(N, 65536);
    uint8_t *disk = calloc(N, 65536);
    uint8_t *tmp = aligned_alloc(4096, 65536);
    CHECK(truth && disk && tmp, "alloc failed");

    oracle_ctx_t oct = {.disk = disk, .num_pages = N, .fail_after = -1, .dirty_flushes = 0, .clean_evicts = 0};
    for (uint64_t pg = 0; pg < N; pg++) {
        gen_realistic_3x_page(tmp, 65536, pg, 1);
        memcpy(truth + pg * 65536u, tmp, 65536u);
        int prc = l15_zpool_put(p, pg, tmp, 1, oracle_evict_cb, &oct);
        CHECK(prc == L15_OK, "M4: 256 KiB pool put pg=%" PRIu64 " failed rc=%d", pg, prc);
    }

    l15_zpool_get_stats(p, &st);
    CHECK(st.puts_admitted == N, "M4: expected %" PRIu64 " puts_admitted, got %" PRIu64, N, st.puts_admitted);
    CHECK(st.evictions_dirty > 0 && st.live_entries > 0,
          "M4: expected 2-seg wrap eviction (evicts=%" PRIu64 ", live=%" PRIu64 ")",
          st.evictions_dirty, st.live_entries);

    while (l15_zpool_drain_oldest(p, oracle_evict_cb, &oct) == 1) {
    }
    for (uint64_t pg = 0; pg < N; pg++) {
        CHECK(memcmp(disk + pg * 65536u, truth + pg * 65536u, 65536) == 0,
              "M4: 256 KiB pool lost/corrupted dirty pg=%" PRIu64, pg);
    }
    l15_zpool_destroy(p);

    /* Budgets too small to hold 2 minimal segments MUST still fail cleanly with -EINVAL & NULL. */
    p = (l15_zpool_t *)(uintptr_t)0xdeadbeefULL;
    CHECK(l15_zpool_create(65536, 192 * 1024, &p) == -EINVAL && p == NULL,
          "M4: 192 KiB / 64 KiB should fail with -EINVAL");
    p = (l15_zpool_t *)(uintptr_t)0xdeadbeefULL;
    CHECK(l15_zpool_create(4096, 16 * 1024, &p) == -EINVAL && p == NULL,
          "M4: 16 KiB / 4 KiB should fail with -EINVAL");

    free(truth);
    free(disk);
    free(tmp);
}

typedef struct {
    l15_zpool_t *pool;
    uint64_t target_pg;
    uint64_t sibling_pg;
    uint8_t dummy_page[4096];
    uint8_t read_buf[4096];
    int saw_cb;
    int rc_remove;
    int rc_get_rem;
    int rc_put;
    int rc_pop;
    int rc_drain;
    int rc_get_ro;
    int contains_sib;
    int fail_cb;
} reent_ctx_t;

static int reentrant_test_cb(uint64_t page_idx, int is_dirty, const void *raw_page, void *ctx) {
    reent_ctx_t *r = (reent_ctx_t *)ctx;
    (void)is_dirty;
    (void)raw_page;
    if (r->fail_cb) return -EIO;
    if (page_idx == r->target_pg && !r->saw_cb) {
        r->saw_cb = 1;
        r->rc_remove = l15_zpool_remove(r->pool, r->target_pg);
        r->rc_get_rem = l15_zpool_get(r->pool, r->target_pg, r->read_buf, NULL, 1);
        r->rc_put = l15_zpool_put(r->pool, 999999ULL, r->dummy_page, 0, NULL, NULL);
        uint64_t popped = 0;
        r->rc_pop = l15_zpool_pop_oldest(r->pool, &popped, NULL, r->read_buf);
        r->rc_drain = l15_zpool_drain_oldest(r->pool, reentrant_test_cb, r);
        /* Re-entrant destroy must be a safe no-op (zero UAF). */
        l15_zpool_destroy(r->pool);
        /* Read-only queries remain allowed inside callback. */
        r->contains_sib = l15_zpool_contains(r->pool, r->sibling_pg);
        r->rc_get_ro = l15_zpool_get(r->pool, r->sibling_pg, r->read_buf, NULL, 0);
    }
    return 0;
}

static void test_reentrant_evict_cb_safety(void) {
    /* M10 / BUG-subsys-1: Re-entrant mutation inside on_evict MUST return -EBUSY and NEVER
     * drop colliding dirty siblings (both in drain_oldest AND in put -> reclaim_segment). */
    l15_zpool_t *p = NULL;
    CHECK(l15_zpool_create(4096, 65536, &p) == 0 && p != NULL, "reent create failed");

    uint64_t k[4] = {0};
    int found = 0;
    for (uint64_t cand = 1; cand < 1000000 && found < 4; cand++) {
        if (test_hash_page_mirror(cand, 255u) == 10u) k[found++] = cand;
    }
    CHECK(found == 4, "failed to find 4 colliding keys");

    uint8_t p1[4096], p2[4096], out[4096];
    memset(p1, 0xBB, sizeof(p1));
    memset(p2, 0xCC, sizeof(p2));

    /* Case 1: drain_oldest re-entrancy with hash-colliding dirty sibling k[2]. */
    CHECK(l15_zpool_put(p, k[1], p1, 1, NULL, NULL) == L15_OK, "put k[1] failed");
    CHECK(l15_zpool_put(p, k[2], p2, 1, NULL, NULL) == L15_OK, "put k[2] failed");

    reent_ctx_t rctx;
    memset(&rctx, 0, sizeof(rctx));
    rctx.pool = p;
    rctx.target_pg = k[1];
    rctx.sibling_pg = k[2];
    memset(rctx.dummy_page, 0x55, sizeof(rctx.dummy_page));

    /* First verify failing callback clears in_evict_cb cleanly! */
    rctx.fail_cb = 1;
    CHECK(l15_zpool_drain_oldest(p, reentrant_test_cb, &rctx) == -EIO, "failing cb expected -EIO");
    CHECK(l15_zpool_contains(p, k[1]) == 1 && l15_zpool_contains(p, k[2]) == 1,
          "entries lost after failing cb");

    /* Now run re-entrancy probe during drain_oldest! */
    rctx.fail_cb = 0;
    CHECK(l15_zpool_drain_oldest(p, reentrant_test_cb, &rctx) == 1, "drain_oldest failed");
    CHECK(rctx.saw_cb == 1, "reentrant_test_cb never saw target_pg");
    CHECK(rctx.rc_remove == -EBUSY, "re-entrant remove expected -EBUSY, got %d", rctx.rc_remove);
    CHECK(rctx.rc_get_rem == -EBUSY, "re-entrant get(remove=1) expected -EBUSY, got %d", rctx.rc_get_rem);
    CHECK(rctx.rc_put == -EBUSY, "re-entrant put expected -EBUSY, got %d", rctx.rc_put);
    CHECK(rctx.rc_pop == -EBUSY, "re-entrant pop_oldest expected -EBUSY, got %d", rctx.rc_pop);
    CHECK(rctx.rc_drain == -EBUSY, "re-entrant drain_oldest expected -EBUSY, got %d", rctx.rc_drain);
    CHECK(rctx.contains_sib == 1 && rctx.rc_get_ro == L15_OK && memcmp(rctx.read_buf, p2, 4096) == 0,
          "read-only queries inside callback failed");

    int sib_dirty = -1;
    CHECK(l15_zpool_contains(p, k[1]) == 0, "evicted k[1] still present");
    CHECK(l15_zpool_contains(p, k[2]) == 1, "BUG-subsys-1: innocent dirty sibling k[2] dropped!");
    CHECK(l15_zpool_get(p, k[2], out, &sib_dirty, 0) == L15_OK && sib_dirty == 1 &&
          memcmp(out, p2, 4096) == 0,
          "innocent dirty sibling k[2] corrupted!");
    l15_zpool_destroy(p);

    /* Case 2: reclaim_segment (via l15_zpool_put pressure) re-entrancy guard. */
    CHECK(l15_zpool_create(4096, 65536, &p) == 0 && p != NULL, "reent case2 create failed");
    CHECK(l15_zpool_put(p, k[0], p1, 1, NULL, NULL) == L15_OK, "put k[0] failed");
    /* Put k[3] later into a later segment after filling segment 0 so k[3] is NOT in victim seg 0! */
    uint8_t fill[4096];
    memset(&rctx, 0, sizeof(rctx));
    rctx.pool = p;
    rctx.target_pg = k[0];
    rctx.sibling_pg = k[3];
    memset(rctx.dummy_page, 0x55, sizeof(rctx.dummy_page));

    /* Fill past segment 0 (~12 KiB) using ~2.5 KiB compressed pages so head_seg advances to seg 1
     * BEFORE inserting k[3], guaranteeing k[3] is NOT in victim segment 0! */
    uint64_t rng = 0x123456789ULL;
    for (uint64_t i = 1; i <= 8; i++) {
        for (size_t off = 0; off < 4096; off += 64) {
            uint64_t v0 = splitmix64(&rng);
            uint64_t v1 = splitmix64(&rng);
            uint64_t v2 = splitmix64(&rng);
            uint64_t v3 = splitmix64(&rng);
            memcpy(fill + off + 0, &v0, 8);
            memcpy(fill + off + 8, &v1, 8);
            memcpy(fill + off + 16, &v2, 8);
            memcpy(fill + off + 24, &v3, 8);
            memset(fill + off + 32, 0, 32);
        }
        CHECK(l15_zpool_put(p, 10000ULL + i, fill, 1, reentrant_test_cb, &rctx) == L15_OK,
              "case2 fill put %" PRIu64 " failed", i);
    }
    CHECK(l15_zpool_put(p, k[3], p2, 1, reentrant_test_cb, &rctx) == L15_OK, "put k[3] failed");
    for (uint64_t i = 9; i <= 40 && !rctx.saw_cb; i++) {
        for (size_t off = 0; off < 4096; off += 64) {
            uint64_t v0 = splitmix64(&rng);
            uint64_t v1 = splitmix64(&rng);
            uint64_t v2 = splitmix64(&rng);
            uint64_t v3 = splitmix64(&rng);
            memcpy(fill + off + 0, &v0, 8);
            memcpy(fill + off + 8, &v1, 8);
            memcpy(fill + off + 16, &v2, 8);
            memcpy(fill + off + 24, &v3, 8);
            memset(fill + off + 32, 0, 32);
        }
        CHECK(l15_zpool_put(p, 10000ULL + i, fill, 1, reentrant_test_cb, &rctx) == L15_OK,
              "case2 wrap put %" PRIu64 " failed", i);
    }
    CHECK(rctx.saw_cb == 1, "reclaim_segment never triggered reentrant_test_cb on k[0]");
    CHECK(rctx.rc_remove == -EBUSY && rctx.rc_get_rem == -EBUSY &&
          rctx.rc_put == -EBUSY && rctx.rc_pop == -EBUSY && rctx.rc_drain == -EBUSY,
          "reclaim_segment re-entrant guards failed: rem=%d get=%d put=%d pop=%d drain=%d",
          rctx.rc_remove, rctx.rc_get_rem, rctx.rc_put, rctx.rc_pop, rctx.rc_drain);
    CHECK(l15_zpool_contains(p, k[3]) == 1 &&
          l15_zpool_get(p, k[3], out, &sib_dirty, 0) == L15_OK &&
          sib_dirty == 1 && memcmp(out, p2, 4096) == 0,
          "reclaim_segment dropped/corrupted dirty sibling k[3]!");
    l15_zpool_destroy(p);
}

static int buf_is_all_zero_ref(const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (buf[i] != 0u) return 0;
    }
    return 1;
}

typedef struct {
    uint64_t dirty_calls;
    uint64_t clean_calls;
    uint64_t cur_put_calls;
    uint64_t max_put_calls;
    int saw_non_zero_dirty;
    int saw_bad_clean_ptr;
    uint64_t last_pg;
} zero_evict_ctx_t;

static int zero_evict_verify_cb(uint64_t page_idx, int is_dirty, const void *raw_page, void *ctx) {
    zero_evict_ctx_t *z = (zero_evict_ctx_t *)ctx;
    z->cur_put_calls++;
    z->last_pg = page_idx;
    if (is_dirty) {
        z->dirty_calls++;
        if (!raw_page || !buf_is_all_zero_ref((const uint8_t *)raw_page, 65536u)) {
            z->saw_non_zero_dirty = 1;
        }
    } else {
        z->clean_calls++;
        if (raw_page != NULL) z->saw_bad_clean_ptr = 1;
    }
    return 0;
}

static void test_zero_folio_fastpath(void) {
    l15_zpool_t *p = NULL;
    CHECK(l15_zpool_create(65536, 2 * 1024 * 1024, &p) == 0 && p != NULL, "zero create failed");
    uint8_t *zero_buf = aligned_alloc(4096, 65536);
    uint8_t *nz_buf = aligned_alloc(4096, 65536);
    uint8_t *out_buf = aligned_alloc(4096, 65536);
    CHECK(zero_buf && nz_buf && out_buf, "alloc failed");
    memset(zero_buf, 0, 65536);
    gen_realistic_3x_page(nz_buf, 65536, 99, 1);

    /* 1. Clean & dirty zero folios must admit with csz == 0 (0 compressed payload bytes). */
    CHECK(l15_zpool_put(p, 10, zero_buf, 0, NULL, NULL) == L15_OK, "put clean zero failed");
    CHECK(l15_zpool_put(p, 11, zero_buf, 1, NULL, NULL) == L15_OK, "put dirty zero failed");

    l15_zpool_stats_t st;
    l15_zpool_get_stats(p, &st);
    CHECK(st.live_entries == 2 && st.live_compressed_bytes == 0 &&
          st.live_logical_bytes == 2u * 65536u,
          "zero fast path did not store csz==0 (entries=%" PRIu64 " comp=%" PRIu64 ")",
          st.live_entries, st.live_compressed_bytes);

    /* 2. l15_zpool_get must overwrite caller's dirty out_buf with 65536 zeroes. */
    int dirty = -1;
    memset(out_buf, 0xA5, 65536);
    CHECK(l15_zpool_get(p, 10, out_buf, &dirty, 0) == L15_OK && dirty == 0 &&
          buf_is_all_zero_ref(out_buf, 65536),
          "get clean zero folio failed or left non-zero bytes");
    memset(out_buf, 0x5A, 65536);
    CHECK(l15_zpool_get(p, 11, out_buf, &dirty, 0) == L15_OK && dirty == 1 &&
          buf_is_all_zero_ref(out_buf, 65536),
          "get dirty zero folio failed or left non-zero bytes");

    /* 3. Dirty zero-folio eviction MUST deliver a full 65536-byte zeroed buffer even after
     * internal evict_scratch was polluted by a prior non-zero dirty eviction! */
    CHECK(l15_zpool_put(p, 12, nz_buf, 1, NULL, NULL) == L15_OK, "put dirty nz 12 failed");
    CHECK(l15_zpool_put(p, 13, zero_buf, 1, NULL, NULL) == L15_OK, "put dirty zero 13 failed");
    CHECK(l15_zpool_put(p, 14, zero_buf, 0, NULL, NULL) == L15_OK, "put clean zero 14 failed");

    /* Pop 10 (clean zero) and 11 (dirty zero) via pop_oldest, checking garbage-filled out_buf. */
    uint64_t popped_pg = 0;
    memset(out_buf, 0xCC, 65536);
    CHECK(l15_zpool_pop_oldest(p, &popped_pg, &dirty, out_buf) == 1 &&
          popped_pg == 10 && dirty == 0 && buf_is_all_zero_ref(out_buf, 65536),
          "pop_oldest clean zero 10 mismatch");
    memset(out_buf, 0xDD, 65536);
    CHECK(l15_zpool_pop_oldest(p, &popped_pg, &dirty, out_buf) == 1 &&
          popped_pg == 11 && dirty == 1 && buf_is_all_zero_ref(out_buf, 65536),
          "pop_oldest dirty zero 11 mismatch");

    /* Drain 12 (dirty non-zero -> pollutes evict_scratch!), then drain 13 (dirty zero) and 14 (clean zero). */
    drain_cb_ctx_t dctx;
    memset(&dctx, 0, sizeof(dctx));
    CHECK(l15_zpool_drain_oldest(p, test_drain_cb, &dctx) == 1 &&
          dctx.last_pg == 12 && dctx.last_dirty == 1 &&
          memcmp(dctx.captured, nz_buf, 65536) == 0,
          "drain dirty non-zero 12 failed");

    zero_evict_ctx_t zctx;
    memset(&zctx, 0, sizeof(zctx));
    CHECK(l15_zpool_drain_oldest(p, zero_evict_verify_cb, &zctx) == 1 &&
          zctx.last_pg == 13 && zctx.dirty_calls == 1 && zctx.saw_non_zero_dirty == 0,
          "dirty zero eviction callback did not receive clean 65536B zero buffer!");
    CHECK(l15_zpool_drain_oldest(p, zero_evict_verify_cb, &zctx) == 1 &&
          zctx.last_pg == 14 && zctx.clean_calls == 1 && zctx.saw_bad_clean_ptr == 0,
          "clean zero eviction callback failed");

    /* 4. Single non-zero byte at SIMD/word/page boundaries MUST NOT trigger zero fast path. */
    static const size_t probe_offs[] = {
        0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 4095, 4096, 32768, 65534, 65535
    };
    for (size_t i = 0; i < sizeof(probe_offs) / sizeof(probe_offs[0]); i++) {
        size_t off = probe_offs[i];
        memset(nz_buf, 0, 65536);
        nz_buf[off] = (uint8_t)((i & 1u) ? 0x80u : 0x01u);
        CHECK(l15_zpool_put(p, 1000u + i, nz_buf, 0, NULL, NULL) == L15_OK,
              "near-zero put failed at off=%zu", off);
        l15_zpool_get_stats(p, &st);
        CHECK(st.live_compressed_bytes > 0,
              "near-zero page at off=%zu was misclassified as all-zero!", off);
        memset(out_buf, 0xEE, 65536);
        CHECK(l15_zpool_get(p, 1000u + i, out_buf, NULL, 1) == L15_OK &&
              memcmp(out_buf, nz_buf, 65536) == 0,
              "near-zero round-trip corrupted at off=%zu", off);
    }

    /* 5. Overwrite transitions: non-zero -> zero -> incompressible (stale invalidation). */
    gen_realistic_3x_page(nz_buf, 65536, 200, 1);
    CHECK(l15_zpool_put(p, 200, nz_buf, 1, NULL, NULL) == L15_OK, "put nz 200 failed");
    CHECK(l15_zpool_put(p, 200, zero_buf, 0, NULL, NULL) == L15_OK, "overwrite with zero 200 failed");
    l15_zpool_get_stats(p, &st);
    CHECK(st.live_entries == 1 && st.live_compressed_bytes == 0, "overwrite to zero stats wrong");
    memset(out_buf, 0xFF, 65536);
    CHECK(l15_zpool_get(p, 200, out_buf, &dirty, 0) == L15_OK && dirty == 0 &&
          buf_is_all_zero_ref(out_buf, 65536),
          "overwritten zero 200 mismatch");
    gen_incompressible_page(nz_buf, 65536, 0x12345ULL);
    CHECK(l15_zpool_put(p, 200, nz_buf, 1, NULL, NULL) == L15_BYPASS_INCOMPRESSIBLE,
          "overwrite zero with incompressible must bypass");
    CHECK(l15_zpool_contains(p, 200) == 0, "stale zero 200 not invalidated after bypass");
    l15_zpool_destroy(p);

    /* 6. Hash-table saturation with dirty zero folios on 256 KiB pool (table_cap=512,
     * max_entries=358): must evict 1-by-1, never burst-evict a whole segment, and always
     * pass a full zeroed buffer to on_evict. */
    CHECK(l15_zpool_create(65536, 256 * 1024, &p) == 0 && p != NULL, "256K zero pool failed");
    memset(&zctx, 0, sizeof(zctx));
    for (uint64_t pg = 0; pg < 600; pg++) {
        zctx.cur_put_calls = 0;
        CHECK(l15_zpool_put(p, pg, zero_buf, 1, zero_evict_verify_cb, &zctx) == L15_OK,
              "256K dirty zero put %" PRIu64 " failed", pg);
        if (zctx.cur_put_calls > zctx.max_put_calls) zctx.max_put_calls = zctx.cur_put_calls;
    }
    CHECK(zctx.dirty_calls > 100 && zctx.saw_non_zero_dirty == 0,
          "hash-table zero eviction failed (calls=%" PRIu64 " bad=%d)",
          zctx.dirty_calls, zctx.saw_non_zero_dirty);
    CHECK(zctx.max_put_calls <= 2,
          "hash-table zero eviction burst too large: max_put_calls=%" PRIu64, zctx.max_put_calls);

    l15_zpool_destroy(p);
    free(zero_buf);
    free(nz_buf);
    free(out_buf);
}

typedef struct {
    uint64_t cur_evicts;
    uint64_t max_evicts;
    uint64_t total_evicts;
} pace_cb_ctx_t;

static int pace_evict_cb(uint64_t page_idx, int is_dirty, const void *raw_page, void *ctx) {
    (void)page_idx;
    (void)raw_page;
    pace_cb_ctx_t *c = (pace_cb_ctx_t *)ctx;
    if (is_dirty) {
        c->cur_evicts++;
        c->total_evicts++;
    }
    return 0;
}

static void test_incremental_eviction_pacing(void) {
    /* Verify that steady-state full-pool dirty puts on 48 MiB pool drain incrementally
     * (<= 2 evictions per put instead of a 12-to-750-entry whole-segment spill burst). */
    const size_t cap = 48u * 1024u * 1024u;
    l15_zpool_t *p = NULL;
    CHECK(l15_zpool_create(65536, cap, &p) == 0 && p != NULL, "48M create failed");
    uint8_t *raw = aligned_alloc(4096, 65536);
    CHECK(raw != NULL, "alloc raw failed");

    pace_cb_ctx_t pc = {0, 0, 0};
    for (uint64_t pg = 0; pg < 3200; pg++) {
        gen_realistic_3x_page(raw, 65536, pg, 1);
        pc.cur_evicts = 0;
        CHECK(l15_zpool_put(p, pg, raw, 1, pace_evict_cb, &pc) == L15_OK,
              "48M pacing put %" PRIu64 " failed", pg);
        if (pc.cur_evicts > pc.max_evicts) pc.max_evicts = pc.cur_evicts;
    }
    l15_zpool_stats_t st;
    l15_zpool_get_stats(p, &st);
    CHECK(st.total_dram_bytes <= cap, "48M budget exceeded");
    CHECK(pc.total_evicts >= 1000, "expected >=1000 steady-state evictions, got %" PRIu64, pc.total_evicts);
    CHECK(pc.max_evicts <= 2, "incremental eviction burst exceeded bound: max_evicts=%" PRIu64, pc.max_evicts);
    l15_zpool_destroy(p);

    /* Mixed clean/dirty/zero/3x stateful shadow-disk oracle across segment wraps (4 MiB pool). */
    const uint64_t N = 160;
    const size_t mix_cap = 4u * 1024u * 1024u;
    CHECK(l15_zpool_create(65536, mix_cap, &p) == 0 && p != NULL, "4M mix create failed");
    uint8_t *truth = calloc(N, 65536);
    uint8_t *disk = calloc(N, 65536);
    CHECK(truth && disk, "alloc mix oracle failed");
    oracle_ctx_t oct = {.disk = disk, .num_pages = N, .fail_after = -1, .dirty_flushes = 0, .clean_evicts = 0};

    uint64_t rng = 0x9988776655443322ULL;
    for (uint64_t step = 1; step <= 800; step++) {
        uint64_t pg = splitmix64(&rng) % N;
        uint64_t kind = splitmix64(&rng) % 5u;
        int dirty = (splitmix64(&rng) & 1u) != 0;
        if (kind == 0) {
            memset(raw, 0, 65536);
            if (!dirty) memcpy(disk + pg * 65536u, raw, 65536u);
            memcpy(truth + pg * 65536u, raw, 65536u);
        } else if (kind < 4u) {
            if (dirty) {
                gen_realistic_3x_page(raw, 65536, pg, step);
                memcpy(truth + pg * 65536u, raw, 65536u);
            } else {
                memcpy(raw, disk + pg * 65536u, 65536u);
                memcpy(truth + pg * 65536u, raw, 65536u);
            }
        } else {
            int got_d = 0;
            int grc = l15_zpool_get(p, pg, raw, &got_d, 1);
            if (grc == L15_OK) {
                CHECK(memcmp(raw, truth + pg * 65536u, 65536) == 0, "mix get mismatch pg=%" PRIu64, pg);
                if (got_d) memcpy(disk + pg * 65536u, raw, 65536u);
            } else {
                CHECK(grc == L15_NOT_FOUND, "mix get err=%d", grc);
                CHECK(memcmp(disk + pg * 65536u, truth + pg * 65536u, 65536) == 0,
                      "mix miss mismatch pg=%" PRIu64, pg);
            }
            continue;
        }
        int prc = l15_zpool_put(p, pg, raw, dirty, oracle_evict_cb, &oct);
        CHECK(prc == L15_OK, "mix put step=%" PRIu64 " rc=%d", step, prc);
    }
    while (l15_zpool_drain_oldest(p, oracle_evict_cb, &oct) == 1) {
    }
    for (uint64_t pg = 0; pg < N; pg++) {
        CHECK(memcmp(disk + pg * 65536u, truth + pg * 65536u, 65536) == 0,
              "mix final oracle mismatch pg=%" PRIu64, pg);
    }
    l15_zpool_destroy(p);
    free(truth);
    free(disk);
    free(raw);
}

static void *mt_zero_dispatch_worker(void *arg) {
    int *errs = (int *)arg;
    l15_zpool_t *p = NULL;
    if (l15_zpool_create(65536, 1024 * 1024, &p) != 0 || !p) {
        *errs = 1;
        return NULL;
    }
    uint8_t *zbuf = aligned_alloc(4096, 65536);
    uint8_t *out = aligned_alloc(4096, 65536);
    memset(zbuf, 0, 65536);
    for (uint64_t i = 0; i < 64; i++) {
        if (l15_zpool_put(p, i, zbuf, (int)(i & 1u), NULL, NULL) != L15_OK) (*errs)++;
        memset(out, 0x77, 65536);
        int d = -1;
        if (l15_zpool_get(p, i, out, &d, 1) != L15_OK || d != (int)(i & 1u) ||
            !buf_is_all_zero_ref(out, 65536)) {
            (*errs)++;
        }
    }
    free(zbuf);
    free(out);
    l15_zpool_destroy(p);
    return NULL;
}

static void test_concurrent_zero_dispatch(void) {
    pthread_t th[4];
    int errs[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, mt_zero_dispatch_worker, &errs[i]) == 0,
              "pthread_create %d failed", i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(errs[i] == 0, "mt zero dispatch worker %d had %d errs", i, errs[i]);
    }
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void bench_profiles(void) {
    printf("Throughput & capacity benchmarks (48 MiB strict L1.5 cap, 64 KiB folios):\n");
    const size_t cap = 48 * 1024 * 1024;
    const uint64_t n_pages = 2048; /* 128 MiB logical */
    uint8_t *raw = aligned_alloc(4096, 65536);
    uint8_t *out = aligned_alloc(4096, 65536);

    /* 1. R=1.0x incompressible pre-filter bypass */
    {
        l15_zpool_t *p = NULL;
        CHECK(l15_zpool_create(65536, cap, &p) == 0, "bench create failed");
        gen_incompressible_page(raw, 65536, 0x9999ULL);
        double t0 = now_sec();
        for (uint64_t i = 0; i < n_pages; i++) {
            int rc = l15_zpool_put(p, i, raw, 0, NULL, NULL);
            if (rc != L15_BYPASS_INCOMPRESSIBLE) g_failures++;
        }
        double dt = now_sec() - t0;
        double gib = ((double)n_pages * 65536.0) / (1024.0 * 1024.0 * 1024.0);
        printf("  R=1.0x incompressible : bypass=%6.2f GiB/s (%5.2f us/folio, 0 bytes admitted)\n",
               gib / dt, (dt * 1e6) / n_pages);
        l15_zpool_destroy(p);
    }

    /* 2. R~3.1x realistic heap & smooth PDE */
    for (int kind = 0; kind < 2; kind++) {
        l15_zpool_t *p = NULL;
        CHECK(l15_zpool_create(65536, cap, &p) == 0, "bench create failed");
        double t_put = 0, t_get = 0;
        for (uint64_t i = 0; i < n_pages; i++) {
            if (kind == 0) gen_realistic_3x_page(raw, 65536, i, 1);
            else gen_pde_page(raw, 65536, i);
            double t0 = now_sec();
            int rc = l15_zpool_put(p, i, raw, 0, NULL, NULL);
            t_put += now_sec() - t0;
            if (rc != L15_OK) g_failures++;
        }
        l15_zpool_stats_t st;
        l15_zpool_get_stats(p, &st);
        uint64_t hits = 0;
        double t0 = now_sec();
        for (uint64_t i = 0; i < n_pages; i++) {
            if (l15_zpool_get(p, i, out, NULL, 0) == L15_OK) hits++;
        }
        t_get = now_sec() - t0;

        double gib = ((double)n_pages * 65536.0) / (1024.0 * 1024.0 * 1024.0);
        double hit_gib = ((double)hits * 65536.0) / (1024.0 * 1024.0 * 1024.0);
        double ratio = st.live_compressed_bytes ? ((double)st.live_logical_bytes / (double)st.live_compressed_bytes) : 0.0;
        double eff_mult = (double)st.live_logical_bytes / (double)st.total_dram_bytes;
        printf("  %-22s: ratio=%4.2fx | put=%5.2f GiB/s (%4.1f us) | get=%5.2f GiB/s (%4.1f us) | live=%.1f MiB in %.1f MiB (%.2fx cap, hits=%" PRIu64 "/%" PRIu64 ")\n",
               kind == 0 ? "R~3.1x realistic_heap" : "R~3.0x fp64_pde_grid",
               ratio, gib / t_put, (t_put * 1e6) / n_pages,
               hit_gib / t_get, (t_get * 1e6) / (hits ? hits : 1),
               (double)st.live_logical_bytes / (1024.0 * 1024.0),
               (double)st.total_dram_bytes / (1024.0 * 1024.0),
               eff_mult, hits, n_pages);
        l15_zpool_destroy(p);
    }

    /* 3. All-zero folio fast path (csz == 0, 0 payload bytes) */
    {
        l15_zpool_t *p = NULL;
        CHECK(l15_zpool_create(65536, cap, &p) == 0, "zero bench create failed");
        memset(raw, 0, 65536);
        double t0 = now_sec();
        for (uint64_t i = 0; i < n_pages; i++) {
            if (l15_zpool_put(p, i, raw, 0, NULL, NULL) != L15_OK) g_failures++;
        }
        double t_put = now_sec() - t0;
        t0 = now_sec();
        for (uint64_t i = 0; i < n_pages; i++) {
            if (l15_zpool_get(p, i, out, NULL, 0) != L15_OK) g_failures++;
        }
        double t_get = now_sec() - t0;
        l15_zpool_stats_t st;
        l15_zpool_get_stats(p, &st);
        double gib = ((double)n_pages * 65536.0) / (1024.0 * 1024.0 * 1024.0);
        printf("  All-zero fast path    : csz=0 | put=%6.2f GiB/s (%4.2f us) | get=%6.2f GiB/s (%4.2f us) | comp=%" PRIu64 " B\n",
               gib / t_put, (t_put * 1e6) / n_pages,
               gib / t_get, (t_get * 1e6) / n_pages,
               st.live_compressed_bytes);
        l15_zpool_destroy(p);
    }

    /* 4. Full-pool single-put tail latency (48 MiB & 256 MiB dirty wrap-around) */
    const size_t tail_caps_mib[2] = {48u, 256u};
    const uint64_t tail_puts[2] = {3500u, 14000u};
    for (int ti = 0; ti < 2; ti++) {
        l15_zpool_t *p = NULL;
        CHECK(l15_zpool_create(65536, tail_caps_mib[ti] * 1024u * 1024u, &p) == 0, "tail create failed");
        double *lats = malloc(tail_puts[ti] * sizeof(double));
        pace_cb_ctx_t pc = {0, 0, 0};
        for (uint64_t i = 0; i < tail_puts[ti]; i++) {
            gen_realistic_3x_page(raw, 65536, i, 1);
            pc.cur_evicts = 0;
            double t0 = now_sec();
            if (l15_zpool_put(p, i, raw, 1, pace_evict_cb, &pc) != L15_OK) g_failures++;
            lats[i] = (now_sec() - t0) * 1e6;
            if (pc.cur_evicts > pc.max_evicts) pc.max_evicts = pc.cur_evicts;
        }
        qsort(lats, tail_puts[ti], sizeof(double), cmp_double_asc);
        printf("  Full %3zu MiB dirty put: p50=%5.1f us | p99=%5.1f us | p99.9=%5.1f us | max=%6.1f us | max_ev/put=%" PRIu64 " (ev=%" PRIu64 ")\n",
               tail_caps_mib[ti], lats[tail_puts[ti] / 2],
               lats[(tail_puts[ti] * 99u) / 100u], lats[(tail_puts[ti] * 999u) / 1000u],
               lats[tail_puts[ti] - 1u], pc.max_evicts, pc.total_evicts);
        free(lats);
        l15_zpool_destroy(p);
    }

    free(raw);
    free(out);
}

int main(void) {
    printf("=== test_l15_zpool ===\n");
    test_validation_and_budget_cap();
    test_bypass_and_stale_invalidation();
    test_dirty_safety_and_stateful_oracle();
    test_m10_m5_drain_and_counters();
    test_small_256k_pool();
    test_reentrant_evict_cb_safety();
    test_zero_folio_fastpath();
    test_incremental_eviction_pacing();
    test_concurrent_zero_dispatch();
    if (g_failures == 0) {
        printf("Functional & stateful oracle tests: PASS (0 failures)\n");
        bench_profiles();
    } else {
        printf("Functional tests: FAIL (%d failures)\n", g_failures);
    }
    return g_failures ? 1 : 0;
}
