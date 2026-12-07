#define _GNU_SOURCE
#include "io_engine.h"
#include "tier_arena.h"
#include "test_util.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_compressible_page(uint64_t *pg, size_t wpp, uint64_t p, uint64_t ver) {
    uint64_t tag = ((p ^ 0x55aaff11ULL) + ver * 0x10001ULL) * 0x9e3779b97f4a7c15ULL;
    uint64_t dict[4] = {
        tag ^ 0x1111111111111111ULL,
        tag ^ 0x2222222222222222ULL,
        0x0000000000000000ULL,
        0x3ff0000000000000ULL,
    };
    pg[0] = tag;
    pg[1] = p;
    pg[2] = ver;
    for (size_t i = 3; i + 1 < wpp; i++) {
        pg[i] = dict[(i >> 3) & 3u];
    }
    pg[wpp - 1] = ~tag;
}

static int verify_compressible_page(const uint64_t *pg, size_t wpp, uint64_t p, uint64_t ver) {
    uint64_t tag = ((p ^ 0x55aaff11ULL) + ver * 0x10001ULL) * 0x9e3779b97f4a7c15ULL;
    return pg[0] == tag && pg[1] == p && pg[2] == ver && pg[wpp - 1] == ~tag;
}

static void fill_incomp_page(uint64_t *pg, size_t wpp, uint64_t p, uint64_t ver) {
    uint64_t rng = (p + 1ULL) * 0xd1b54a32d192ed03ULL ^ (ver * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < wpp; i++) pg[i] = splitmix64(&rng);
}

static int verify_incomp_page(const uint64_t *pg, size_t wpp, uint64_t p, uint64_t ver) {
    uint64_t rng = (p + 1ULL) * 0xd1b54a32d192ed03ULL ^ (ver * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < wpp; i++) {
        if (pg[i] != splitmix64(&rng)) return 0;
    }
    return 1;
}

static void test_w2_move_k4_coalescing_and_vaes(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_move_k4.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 512; /* 32 MiB */
    const uint64_t bud = 128; /* 25% = 8 MiB */

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 32,
        .io_queue_depth = 128,
        .init_pattern_seed = 0x4242ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create move k4 failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);

    /* Pass 1: clean sequential sweep (exercises 128K coalesced reads, batched MOVE, VAES clean skips) */
    uint64_t acc = 0;
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp = (p ^ cfg.init_pattern_seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp && base[p * wpp + wpp - 1] == ~exp, "init verify fail p=%" PRIu64, p);
        acc ^= base[p * wpp];
    }
    CHECK(tier_arena_evict_all(a) == 0, "evict_all 1 failed");

    /* Pass 2: sparse 1-word write on every page -> exercises VAES sparse 4 KiB writeback! */
    for (uint64_t p = 0; p < np; p++) {
        base[p * wpp] = 0xfeed000000000000ULL ^ p;
    }
    CHECK(tier_arena_evict_all(a) == 0, "evict_all 2 failed");

    /* Pass 3: verify all sparse writes survived cold SSD roundtrip (and tail word intact!) */
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp_tail = ~((p ^ cfg.init_pattern_seed) * 0x9e3779b97f4a7c15ULL);
        CHECK(base[p * wpp] == (0xfeed000000000000ULL ^ p), "sparse write lost p=%" PRIu64, p);
        CHECK(base[p * wpp + wpp - 1] == exp_tail, "tail corrupted p=%" PRIu64, p);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0, "io_errors=%" PRIu64, st.io_errors);
    CHECK(st.active_shards == 4, "active_shards=%u", st.active_shards);
    CHECK(st.active_engine == TIER_ENGINE_MOVE, "active_engine=%u", st.active_engine);
    CHECK(st.wp_faults == 0, "wp_faults=%" PRIu64, st.wp_faults);
    CHECK(st.peak_resident_pages <= bud, "peak=%" PRIu64 " > bud=%" PRIu64, st.peak_resident_pages, bud);
    CHECK(st.frames_recycled > 0, "frames_recycled=0");
    CHECK(st.vaes_clean_skips > 0, "vaes_clean_skips=0");
    CHECK(st.sparse_subpage_writes > 0, "sparse_subpage_writes=0");
    CHECK(st.coalesced_reads > 0, "coalesced_reads=0");
    CHECK(st.coalesced_moves > 0, "coalesced_moves=0");
    (void)acc;
    printf("  [PASS] test_w2_move_k4_coalescing_and_vaes: recycled=%" PRIu64 " vskip=%" PRIu64
           " spw=%" PRIu64 " crd=%" PRIu64 " cmv=%" PRIu64 "\n",
           st.frames_recycled, st.vaes_clean_skips, st.sparse_subpage_writes,
           st.coalesced_reads, st.coalesced_moves);
    tier_arena_destroy(a);
}

static void test_w2_l15_budget_and_dirty_promote_invariant_50(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_l15_inv50.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 512; /* 32 MiB */
    const uint64_t bud = 128; /* 8 MiB total DRAM cap (L1 + L1.5 <= 8 MiB!) */

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 32,
        .io_queue_depth = 128,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
        .l15_budget_pct = 60,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create l15 failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);

    /* Phase 1: write compressible ver=1 to ALL 512 pages, then evict cold to SSD. */
    for (uint64_t p = 0; p < np; p++) fill_compressible_page(base + p * wpp, wpp, p, 1);
    CHECK(tier_arena_evict_all(a) == 0, "evict_all init failed");
    tier_arena_reset_stats(a);

    /* Phase 2 (#50 TLC invariant): write ver=2 to pages 0..191 -> evict dirty into L1.5 by touching 192..383! */
    for (uint64_t p = 0; p < 192; p++) fill_compressible_page(base + p * wpp, wpp, p, 2);
    for (uint64_t p = 192; p < 384; p++) CHECK(verify_compressible_page(base + p * wpp, wpp, p, 1), "p192..383 fail");

    /* Phase 3: READ-ONLY promote pages 0..191 from L1.5 back into L1 (DO NOT modify them in L1!). */
    for (uint64_t p = 0; p < 192; p++) {
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 2), "L1.5 dirty promote mismatch p=%" PRIu64, p);
    }

    /* Phase 4: force L1 eviction of pages 0..191 by reading 256..511 (if FL_KNOWN_DIRTY was lost,
     * VAES diff would see 0 change and DROP ver=2, reverting to SSD ver=1!). */
    for (uint64_t p = 256; p < np; p++) {
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 1), "sweep 256..511 fail p=%" PRIu64, p);
    }
    CHECK(tier_arena_evict_all(a) == 0, "evict_all post-inv50 failed");

    /* Phase 5: cold read from SSD must STILL see ver=2 on 0..191 and ver=1 on 192..511! */
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp_ver = (p < 192) ? 2 : 1;
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, exp_ver),
              "#50 INVARIANT VIOLATION: p=%" PRIu64 " expected ver=%" PRIu64, p, exp_ver);
    }

    /* Phase 6: Clean L1.5 promotion cycle (verifies skip-redigest invariant under MEMTIER_DEBUG_INVARIANTS
     * and proves subsequent modification after clean promotion still writes dirty delta to SSD!). */
    tier_arena_stats_t st_pre_clean;
    tier_arena_get_stats(a, &st_pre_clean);
    for (uint64_t p = 0; p < 192; p++) {
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 2), "clean L1.5 promote p=%" PRIu64, p);
    }
    /* Modify page 0 AFTER clean L1.5 promotion -> VAES diff against preserved base digest must detect dirty! */
    fill_compressible_page(base, wpp, 0, 3);
    CHECK(tier_arena_evict_all(a) == 0, "post-clean-L1.5 evict_all failed");
    CHECK(verify_compressible_page(base, wpp, 0, 3), "clean L1.5 promoted page write lost after evict!");
    CHECK(verify_compressible_page(base + wpp, wpp, 1, 2), "clean L1.5 sibling corrupted!");

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    uint64_t used_bytes = st.peak_resident_pages * ps + st.l15_dram_bytes;
    CHECK(st.io_errors == 0, "l15 io_errors=%" PRIu64, st.io_errors);
    CHECK(used_bytes <= bud * ps, "DRAM budget exceeded: used=%" PRIu64 " > cap=%" PRIu64, used_bytes, bud * ps);
    CHECK(st.l15_puts > 0 && st.l15_hits > st_pre_clean.l15_hits,
          "l15 unused: puts=%" PRIu64 " hits=%" PRIu64 " pre_clean=%" PRIu64,
          st.l15_puts, st.l15_hits, st_pre_clean.l15_hits);
    printf("  [PASS] test_w2_l15_budget_and_dirty_promote_invariant_50: puts=%" PRIu64 " hits=%" PRIu64
           " total_dram=%.2f/%.2f MiB\n",
           st.l15_puts, st.l15_hits, (double)used_bytes / (1024.0 * 1024.0),
           (double)(bud * ps) / (1024.0 * 1024.0));
    tier_arena_destroy(a);
}

static void test_w2_l15_incompressible_bypass(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_l15_incomp.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 256;
    const uint64_t bud = 64;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
        .l15_budget_pct = 50,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create l15 incomp failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);

    for (uint64_t p = 0; p < np; p++) fill_incomp_page(base + p * wpp, wpp, p, 7);
    CHECK(tier_arena_evict_all(a) == 0, "incomp init evict failed");
    tier_arena_reset_stats(a);

    /* Sweep all 256 materialized incompressible pages (read + verify + rewrite ver=8 + verify). */
    for (uint64_t p = 0; p < np; p++) CHECK(verify_incomp_page(base + p * wpp, wpp, p, 7), "incomp mismatch7 p=%" PRIu64, p);
    for (uint64_t p = 0; p < np; p++) fill_incomp_page(base + p * wpp, wpp, p, 8);
    for (uint64_t p = 0; p < np; p++) CHECK(verify_incomp_page(base + p * wpp, wpp, p, 8), "incomp mismatch8 p=%" PRIu64, p);

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.l15_bypasses > 0 && st.l15_puts == 0 && st.l15_hits == 0,
          "incomp bypass failed: err=%" PRIu64 " byp=%" PRIu64 " puts=%" PRIu64 " hits=%" PRIu64,
          st.io_errors, st.l15_bypasses, st.l15_puts, st.l15_hits);
    printf("  [PASS] test_w2_l15_incompressible_bypass: bypasses=%" PRIu64 " puts=0 hits=0\n", st.l15_bypasses);
    tier_arena_destroy(a);
}

static void test_w2_l15_ce2_persistence_reopen(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_l15_ce2.bin", dir);
    unlink(path);
    const size_t ps = 65536;
    const uint64_t np = 256;
    const uint64_t bud = 64;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .unlink_on_close = 0, /* Persistent! */
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
        .l15_budget_pct = 60,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create ce2 l15 failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);
    for (uint64_t p = 0; p < np; p++) fill_compressible_page(base + p * wpp, wpp, p, 99);
    /* Destroy WITHOUT evict_all: CMD_STOP must drain BOTH L1 and L1.5 dirty entries to NVMe! */
    tier_arena_destroy(a);

    /* Reopen persistent file (unlink_on_close=0 so open() does NOT O_TRUNC!) via COPY K=1, L1.5=0! */
    cfg.engine_mode = TIER_ENGINE_COPY;
    cfg.num_shards = 1;
    cfg.l15_budget_pct = 0;
    cfg.unlink_on_close = 0;
    CHECK(tier_arena_create(&cfg, &a) == 0, "reopen ce2 copy failed");
    base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < np; p++) {
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 99), "CE-2 L1.5 persist lost p=%" PRIu64, p);
    }
    tier_arena_destroy(a);
    CHECK(unlink(path) == 0, "cleanup ce2 file");
    printf("  [PASS] test_w2_l15_ce2_persistence_reopen (dirty L1.5 flushed on destroy + verified via COPY)\n");
}

static void test_w2_dual_file_128k_striping_and_persist(const char *dir) {
    char path[512], path2[528];
    snprintf(path, sizeof(path), "%s/test_w2_stripe2.bin", dir);
    snprintf(path2, sizeof(path2), "%s.s1", path);
    unlink(path);
    unlink(path2);
    const size_t ps = 65536;
    const uint64_t np = 256;
    const uint64_t bud = 64;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 32,
        .io_queue_depth = 64,
        .init_pattern_seed = 0x777ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
        .stripe_files = 2,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create stripe2 failed");
    struct stat sb1, sb2;
    CHECK(stat(path, &sb1) == 0 && stat(path2, &sb2) == 0, "both stripe files must exist");

    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp = (p ^ cfg.init_pattern_seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "stripe2 init verify fail p=%" PRIu64, p);
        fill_compressible_page(base + p * wpp, wpp, p, 321);
    }
    tier_arena_destroy(a);

    /* Reopen persistent striped arena (unlink_on_close=0) and verify all striped data survived! */
    cfg.materialize_pattern = 0;
    cfg.unlink_on_close = 0;
    CHECK(tier_arena_create(&cfg, &a) == 0, "reopen stripe2 failed");
    base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < np; p++) {
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 321), "stripe2 persist lost p=%" PRIu64, p);
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.coalesced_reads > 0, "stripe2 err=%" PRIu64 " crd=%" PRIu64,
          st.io_errors, st.coalesced_reads);
    tier_arena_destroy(a);

    /* Now verify ephemeral unlink_on_close=1 cleanly unlinks BOTH .bin and .bin.s1! */
    cfg.unlink_on_close = 1;
    CHECK(tier_arena_create(&cfg, &a) == 0, "ephemeral stripe2 failed");
    tier_arena_destroy(a);
    CHECK(stat(path, &sb1) != 0 && errno == ENOENT, "stripe file 0 leaked");
    CHECK(stat(path2, &sb2) != 0 && errno == ENOENT, "stripe file 1 leaked");
    printf("  [PASS] test_w2_dual_file_128k_striping_and_persist: crd=%" PRIu64 " (both .bin + .bin.s1 unlinked)\n",
           st.coalesced_reads);
}

typedef struct {
    tier_arena_t *arena;
    uint64_t *base;
    size_t wpp;
    uint64_t num_pages;
    uint32_t tid;
    pthread_mutex_t *page_locks;
    uint64_t *expected_ver;
    _Atomic uint64_t *errors;
} mt_w2_ctx_t;

static void *mt_w2_worker(void *arg) {
    mt_w2_ctx_t *c = (mt_w2_ctx_t *)arg;
    uint64_t rng = 0xabcdef0123456789ULL ^ ((uint64_t)c->tid * 0x9e3779b97f4a7c15ULL);
    for (int op = 0; op < 1000; op++) {
        uint64_t p = splitmix64(&rng) % c->num_pages;
        pthread_mutex_lock(&c->page_locks[p]);
        uint64_t *pg = c->base + p * c->wpp;
        uint64_t cur = c->expected_ver[p];
        if (!verify_compressible_page(pg, c->wpp, p, cur)) {
            atomic_fetch_add(c->errors, 1);
        }
        if ((op & 1) == 0) {
            uint64_t nxt = cur + 1;
            fill_compressible_page(pg, c->wpp, p, nxt);
            c->expected_ver[p] = nxt;
        }
        pthread_mutex_unlock(&c->page_locks[p]);
    }
    return NULL;
}

static void test_w2_mt_k4_l15_race_oracle(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_mt_k4_l15.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 256;
    const uint64_t bud = 64;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
        .l15_budget_pct = 50,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create mt k4 l15 failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);

    pthread_mutex_t *locks = calloc(np, sizeof(pthread_mutex_t));
    uint64_t *vers = calloc(np, sizeof(uint64_t));
    CHECK(locks && vers, "alloc oracle");
    for (uint64_t p = 0; p < np; p++) {
        pthread_mutex_init(&locks[p], NULL);
        vers[p] = 1;
        fill_compressible_page(base + p * wpp, wpp, p, 1);
    }
    CHECK(tier_arena_evict_all(a) == 0, "mt init evict failed");

    _Atomic uint64_t errors = 0;
    const int nthr = 8;
    pthread_t th[8];
    mt_w2_ctx_t ctx[8];
    for (int i = 0; i < nthr; i++) {
        ctx[i] = (mt_w2_ctx_t){a, base, wpp, np, (uint32_t)(i + 1), locks, vers, &errors};
        CHECK(pthread_create(&th[i], NULL, mt_w2_worker, &ctx[i]) == 0, "pthread_create");
    }
    for (int e = 0; e < 6; e++) {
        usleep(4000);
        CHECK(tier_arena_evict_all(a) == 0, "live evict_all %d failed", e);
    }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);

    CHECK(atomic_load(&errors) == 0, "MT race oracle detected %" PRIu64 " corruptions!", atomic_load(&errors));
    CHECK(tier_arena_evict_all(a) == 0, "final evict_all failed");
    for (uint64_t p = 0; p < np; p++) {
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, vers[p]), "post-MT verify fail p=%" PRIu64, p);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    uint64_t used_bytes = st.peak_resident_pages * ps + st.l15_dram_bytes;
    CHECK(st.io_errors == 0 && used_bytes <= bud * ps, "MT stats fail: err=%" PRIu64 " used=%" PRIu64,
          st.io_errors, used_bytes);
    printf("  [PASS] test_w2_mt_k4_l15_race_oracle (8T x 1000 ops + 6 live evict_all, K=4 + L1.5=50%%): ZERO lost writes, l15_hits=%" PRIu64 "\n",
           st.l15_hits);

    for (uint64_t p = 0; p < np; p++) pthread_mutex_destroy(&locks[p]);
    free(locks);
    free(vers);
    tier_arena_destroy(a);
}

static void test_w2_legacy_copy_mode_and_guards(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_legacy_copy.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 256;
    const uint64_t bud = 64;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .init_pattern_seed = 0x999ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create copy failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp = (p ^ cfg.init_pattern_seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "copy init fail");
    }
    for (uint64_t p = 0; p < np; p++) base[p * wpp] ^= 0x12345678ULL;
    CHECK(tier_arena_evict_all(a) == 0, "copy evict_all fail");
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp = ((p ^ cfg.init_pattern_seed) * 0x9e3779b97f4a7c15ULL) ^ 0x12345678ULL;
        CHECK(base[p * wpp] == exp, "copy verify fail p=%" PRIu64, p);
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.active_engine == TIER_ENGINE_COPY && st.wp_faults > 0,
          "copy stats fail: err=%" PRIu64 " eng=%u wp=%" PRIu64, st.io_errors, st.active_engine, st.wp_faults);
    tier_arena_destroy(a);

    /* Config validation guards */
    tier_arena_config_t bad = cfg;
    bad.num_shards = TIER_ARENA_MAX_SHARDS + 1;
    CHECK(tier_arena_create(&bad, &a) == -EINVAL, "bad shards accepted");
    bad = cfg; bad.l15_budget_pct = 76;
    CHECK(tier_arena_create(&bad, &a) == -EINVAL, "bad l15 pct accepted");
    bad = cfg; bad.stripe_files = 3;
    CHECK(tier_arena_create(&bad, &a) == -EINVAL, "bad stripe_files accepted");
    bad = cfg; bad.engine_mode = (tier_engine_mode_t)99;
    CHECK(tier_arena_create(&bad, &a) == -EINVAL, "bad engine_mode accepted");
    bad = cfg; bad.engine_mode = (tier_engine_mode_t)-1;
    CHECK(tier_arena_create(&bad, &a) == -EINVAL && a == NULL, "negative engine_mode accepted");
    printf("  [PASS] test_w2_legacy_copy_mode_and_guards: wp_faults=%" PRIu64 " + 5/5 -EINVAL guards\n",
           st.wp_faults);
}

static void test_w2_unbalanced_100pct_dram_and_pred_stats(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_unbal100.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 100; /* 32 + 32 + 32 + 4 across K=4 shards (unbalanced tail shard!) */

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = np, /* 100% DRAM! */
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .init_pattern_seed = 0xabcULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0, "create unbal 100pct failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp = (p ^ cfg.init_pattern_seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "unbal verify p=%" PRIu64, p);
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.evictions_clean == 0 && st.evictions_dirty == 0 &&
          st.peak_resident_pages == np && st.pred_stats.memory_bytes > 0,
          "unbal100 fail: err=%" PRIu64 " clean_ev=%" PRIu64 " dirty_ev=%" PRIu64
          " peak=%" PRIu64 " pred_mem=%zu",
          st.io_errors, st.evictions_clean, st.evictions_dirty,
          st.peak_resident_pages, st.pred_stats.memory_bytes);
    printf("  [PASS] test_w2_unbalanced_100pct_dram_and_pred_stats: peak=%" PRIu64 "/%" PRIu64
           " evictions=0 pred_mem=%zu B\n",
           st.peak_resident_pages, np, st.pred_stats.memory_bytes);
    tier_arena_destroy(a);
}

static void test_w2_io_engine_stripe_safety_and_etime(const char *dir) {
    char p0[512], p1[512], p1_hl[512], sym[512], missing[512];
    snprintf(p0, sizeof(p0), "%s/test_io_s0.bin", dir);
    snprintf(p1, sizeof(p1), "%s/test_io_s1.bin", dir);
    snprintf(p1_hl, sizeof(p1_hl), "%s/test_io_s0_hl.bin", dir);
    snprintf(sym, sizeof(sym), "%s/test_io_sym.bin", dir);
    snprintf(missing, sizeof(missing), "%s/no_such_subdir_xyz/s1.bin", dir);
    unlink(p0); unlink(p1); unlink(p1_hl); unlink(sym);

    /* 1. Exact duplicate path must return -EINVAL without creating files. */
    io_engine_t *eng = NULL;
    const char *dup_paths[2] = {p0, p0};
    CHECK(io_engine_open_striped(dup_paths, 2, 16, 65536, 16, 1, 0, 1, &eng) == -EINVAL, "dup paths accepted");
    struct stat sb;
    CHECK(stat(p0, &sb) != 0 && errno == ENOENT, "dup path leaked p0");

    /* 2. M7: Hardlink/same-inode alias on a NON-EMPTY file must return -EINVAL without
     * truncating or unlinking the pre-existing file (both unlink_on_close=0 and =1)! */
    const char *magic = "MEMTIER_M7_HARDLINK_PRESERVE_BYTES_1234567890";
    size_t magic_len = strlen(magic);
    FILE *fp = fopen(p0, "wb");
    CHECK(fp != NULL, "create p0 for hardlink test");
    CHECK(fwrite(magic, 1, magic_len, fp) == magic_len, "write magic to p0");
    fclose(fp);
    CHECK(link(p0, p1_hl) == 0, "hardlink failed");
    const char *hl_paths[2] = {p0, p1_hl};
    CHECK(io_engine_open_striped(hl_paths, 2, 16, 65536, 16, 0, 0, 1, &eng) == -EINVAL && eng == NULL,
          "hardlink alias (unlink=0) accepted");
    CHECK(io_engine_open_striped(hl_paths, 2, 16, 65536, 16, 1, 0, 1, &eng) == -EINVAL && eng == NULL,
          "hardlink alias (unlink=1) accepted");
    CHECK(stat(p0, &sb) == 0 && (size_t)sb.st_size == magic_len,
          "M7 REGRESSION: hardlink rejection truncated/unlinked p0 (size=%lld)", (long long)sb.st_size);
    char check_buf[128] = {0};
    fp = fopen(p0, "rb");
    CHECK(fp != NULL && fread(check_buf, 1, magic_len, fp) == magic_len &&
          memcmp(check_buf, magic, magic_len) == 0,
          "M7 REGRESSION: hardlink rejection corrupted p0 contents");
    fclose(fp);

    /* 2b. DS1 Minor 2 + M7: queue_depth > 16384 rejected with -EINVAL without modifying p0! */
    const char *single_p0[1] = {p0};
    CHECK(io_engine_open_striped(single_p0, 1, 16, 65536, 16385u, 1, 0, 1, &eng) == -EINVAL && eng == NULL,
          "queue_depth=16385 accepted");
    CHECK(io_engine_open_striped(single_p0, 1, 16, 65536, 32768u, 1, 0, 1, &eng) == -EINVAL && eng == NULL,
          "queue_depth=32768 accepted");
    CHECK(stat(p0, &sb) == 0 && (size_t)sb.st_size == magic_len,
          "M7 REGRESSION: bad queue_depth touched p0");
    unlink(p0);
    unlink(p1_hl);

    /* 3. paths[1] failure (ENOENT & ELOOP symlink) cleans up opened p0 and preserves symlink! */
    const char *miss_paths[2] = {p0, missing};
    CHECK(io_engine_open_striped(miss_paths, 2, 16, 65536, 16, 1, 0, 1, &eng) == -ENOENT, "missing p1 rc");
    CHECK(stat(p0, &sb) != 0 && errno == ENOENT, "p0 leaked after missing p1");

    CHECK(symlink(p1, sym) == 0, "symlink failed");
    const char *sym_paths[2] = {p0, sym};
    CHECK(io_engine_open_striped(sym_paths, 2, 16, 65536, 16, 1, 0, 1, &eng) == -ELOOP, "symlink p1 rc");
    CHECK(stat(p0, &sb) != 0 && errno == ENOENT, "p0 leaked after ELOOP p1");
    CHECK(lstat(sym, &sb) == 0 && S_ISLNK(sb.st_mode), "CE-14: symlink was unlinked!");
    unlink(sym);

    /* 4. Normal IORING_OP_TIMEOUT (-ETIME) must NOT increment io_engine_get_stats().io_errors! */
    const char *ok_paths[1] = {p0};
    CHECK(io_engine_open_striped(ok_paths, 1, 16, 65536, 16, 1, 1, 0, &eng) == 0, "open timeout test");
    CHECK(io_engine_arm_timeout_ms(eng, 5u, 0x1234ULL) == 0, "arm timeout");
    CHECK(io_engine_wait_cqes(eng, 1) >= 0, "wait timeout");
    uint64_t tag = 0; int32_t res = 0; uint32_t fl = 0;
    CHECK(io_engine_poll_cqe_ex(eng, &tag, &res, &fl) == 1 && tag == 0x1234ULL && res == -ETIME,
          "timeout cqe mismatch tag=%" PRIx64 " res=%d", tag, res);
    io_engine_stats_t ist;
    io_engine_get_stats(eng, &ist);
    CHECK(ist.io_errors == 0, "ETIME polluted io_errors=%" PRIu64, ist.io_errors);
    io_engine_close(eng);
    printf("  [PASS] test_w2_io_engine_stripe_safety_and_etime (M7 non-empty hardlink preserved, qd>16384 -EINVAL, CE-14, -ETIME io_errors=0)\n");
}

static void test_w2_dontfork_destroy_checked_and_hole_punch(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_dontfork_hole.bin", dir);
    unlink(path);
    const size_t ps = 65536;
    const uint64_t np = 128;
    const uint64_t bud = 32;
    const uint64_t seed = 0xD047F04CULL;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 0, /* Persistent to verify tier_arena_destroy_checked() */
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 2,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "create dontfork arena failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);

    /* Fault & dirty the first 32 pages before fork()! */
    for (uint64_t p = 0; p < 32; p++) {
        uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "pre-fork read mismatch p=%" PRIu64, p);
        base[p * wpp] = exp ^ 0xA5A50000ULL;
    }

    /* M2: fork() must NOT share arena or iobuf PTEs via COW (MADV_DONTFORK)! */
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork failed");
    if (pid == 0) {
        _exit(0);
    }
    int ws = 0;
    CHECK(waitpid(pid, &ws, 0) == pid && WIFEXITED(ws) && WEXITSTATUS(ws) == 0, "child exit failed");

    /* Parent continues faulting + reverse-moving all 128 pages cleanly without -EBUSY stalls! */
    for (uint64_t p = 32; p < np; p++) {
        uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "post-fork read mismatch p=%" PRIu64, p);
        base[p * wpp] = exp ^ 0xA5A50000ULL;
    }
    CHECK(tier_arena_evict_all(a) == 0, "post-fork evict_all failed");

    /* Fable m1: Whole-folio MADV_DONTNEED hole-punch on a resident page must reload cleanly (no livelock!). */
    uint64_t exp0 = ((0ULL ^ seed) * 0x9e3779b97f4a7c15ULL) ^ 0xA5A50000ULL;
    CHECK(base[0] == exp0, "pre-hole read p=0 mismatch");
    CHECK(madvise(base, ps, MADV_DONTNEED) == 0, "whole-folio MADV_DONTNEED failed");
    CHECK(base[0] == exp0, "Fable m1 REGRESSION: whole-folio hole punch did not reload exact data!");

    /* Fable m1 partial: 4 KiB sub-folio hole punch preserves dirty sibling subpages (no livelock!). */
    uint64_t *pg1 = base + wpp;
    uint64_t orig1 = pg1[0];
    pg1[0] = orig1 ^ 0x7777ULL;
    CHECK(madvise((uint8_t *)pg1 + 4096u, 4096u, MADV_DONTNEED) == 0, "4K hole MADV_DONTNEED failed");
    CHECK(pg1[4096u / sizeof(uint64_t)] == 0ULL, "4K punched hole expected zero");
    CHECK(pg1[0] == (orig1 ^ 0x7777ULL), "4K sibling subpage lost after partial hole punch!");
    pg1[0] = orig1; /* Restore for reopen check */
    pg1[4096u / sizeof(uint64_t)] = ((1ULL ^ seed) * 0x9e3779b97f4a7c15ULL) ^ (4096u / sizeof(uint64_t));

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.frames_recycled > 0 && st.uffd_user_mode_only <= 1u,
          "dontfork stats fail: err=%" PRIu64 " rec=%" PRIu64 " uo=%u",
          st.io_errors, st.frames_recycled, st.uffd_user_mode_only);

    /* M4: tier_arena_destroy_checked() flushes persistent dirty state and returns 0! */
    CHECK(tier_arena_destroy_checked(a) == 0, "tier_arena_destroy_checked failed");

    /* Reopen and confirm all 128 pages survived persistent checked destroy. */
    cfg.materialize_pattern = 0;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "reopen after destroy_checked failed");
    base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < np; p++) {
        uint64_t exp = ((p ^ seed) * 0x9e3779b97f4a7c15ULL) ^ 0xA5A50000ULL;
        CHECK(base[p * wpp] == exp, "reopen persist mismatch p=%" PRIu64, p);
    }
    CHECK(tier_arena_destroy_checked(a) == 0, "reopen destroy_checked failed");
    CHECK(unlink(path) == 0, "cleanup dontfork file");
    printf("  [PASS] test_w2_dontfork_destroy_checked_and_hole_punch (M2 fork+DONTFORK, M4 destroy_checked=0, Fable m1 hole-punch, uffd_uo=%u)\n",
           st.uffd_user_mode_only);
}

/* Fable F1: Whole-folio and partial-4K MADV_DONTNEED hole-punched dirty resident folios
 * MUST evict cleanly in MOVE mode (0 livelock, 0 io_errors) preserving all non-punched siblings! */
static void test_w2_move_hole_punch_eviction_f1(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_f1_hole_evict.bin", dir);
    unlink(path);
    const size_t ps = 65536;
    const uint64_t np = 128; /* Contiguous shards: Shard 0=[0..63], Shard 1=[64..127] */
    const uint64_t bud = 32; /* Symmetric 16 pages/shard -> proactive target=12/shard (24 resident before punch!) */
    const uint64_t seed = 0xF100CAFEULL;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 2,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "F1 create failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);
    size_t wp4k = 4096u / sizeof(uint64_t);

    /* Fill BOTH shards' L1 budgets (Shard 0: 0..11, Shard 1: 64..75) with distinct per-4K dirty patterns. */
    for (uint64_t s = 0; s < 2; s++) {
        uint64_t base_p = s * 64u;
        for (uint64_t p = base_p; p < base_p + 12u; p++) {
            uint64_t *pg = base + p * wpp;
            for (size_t sp = 0; sp < 16; sp++) {
                uint64_t v = ((p + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sp * 0x10001ULL) ^ 0xF1F1ULL;
                pg[sp * wp4k] = v;
                pg[sp * wp4k + wp4k - 1] = ~v;
            }
        }
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.peak_resident_pages == 24u && st.evictions_clean == 0 && st.evictions_dirty == 0,
          "F1 setup must keep all 24 pages resident before punch (peak=%" PRIu64 " ec=%" PRIu64 " ed=%" PRIu64 ")",
          st.peak_resident_pages, st.evictions_clean, st.evictions_dirty);

    /* Punch WHOLE folios on 0..3 & 64..67, and TWO partial 4K holes (sp=2, sp=12) on 4..7 & 68..71! */
    for (uint64_t s = 0; s < 2; s++) {
        uint64_t base_p = s * 64u;
        for (uint64_t p = base_p; p < base_p + 4u; p++) {
            CHECK(madvise((uint8_t *)base + p * ps, ps, MADV_DONTNEED) == 0, "whole hole p=%" PRIu64, p);
        }
        for (uint64_t p = base_p + 4u; p < base_p + 8u; p++) {
            uint8_t *pg = (uint8_t *)base + p * ps;
            CHECK(madvise(pg + 2u * 4096u, 4096u, MADV_DONTNEED) == 0, "partial hole sp2 p=%" PRIu64, p);
            CHECK(madvise(pg + 12u * 4096u, 4096u, MADV_DONTNEED) == 0, "partial hole sp12 p=%" PRIu64, p);
        }
    }
    /* Fault & dirty all remaining pages in BOTH shards to force batch+single eviction of all punched folios! */
    for (uint64_t p = 0; p < np; p++) {
        if (p < 12u || (p >= 64u && p < 76u)) continue;
        uint64_t *pg = base + p * wpp;
        for (size_t sp = 0; sp < 16; sp++) {
            uint64_t v = ((p + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sp * 0x10001ULL) ^ 0xF1F1ULL;
            pg[sp * wp4k] = v;
            pg[sp * wp4k + wp4k - 1] = ~v;
        }
    }
    CHECK(tier_arena_evict_all(a) == 0, "F1 evict_all failed");
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.active_engine == TIER_ENGINE_MOVE,
          "F1 bad stats: io_errors=%" PRIu64 " eng=%u", st.io_errors, st.active_engine);
    CHECK(tier_arena_destroy_checked(a) == 0, "F1 destroy_checked failed");

    /* Reopen in COPY mode and verify whole-hole clean-detach + partial-hole zeroing & dirty sibling survival! */
    cfg.engine_mode = TIER_ENGINE_COPY;
    cfg.num_shards = 1;
    cfg.materialize_pattern = 0;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "F1 reopen COPY failed");
    base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < np; p++) {
        uint64_t *pg = base + p * wpp;
        int is_whole = (p < 4u) || (p >= 64u && p < 68u);
        int is_partial = (p >= 4u && p < 8u) || (p >= 68u && p < 72u);
        if (is_whole) {
            uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(pg[0] == tag && pg[wpp - 1] == ~tag,
                  "F1 whole-hole page p=%" PRIu64 " expected clean SSD init pattern", p);
            continue;
        }
        for (size_t sp = 0; sp < 16; sp++) {
            if (is_partial && (sp == 2 || sp == 12)) {
                CHECK(pg[sp * wp4k] == 0ULL && pg[sp * wp4k + wp4k - 1] == 0ULL,
                      "F1 punched 4K subpage non-zero p=%" PRIu64 " sp=%zu", p, sp);
            } else {
                uint64_t v = ((p + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sp * 0x10001ULL) ^ 0xF1F1ULL;
                CHECK(pg[sp * wp4k] == v && pg[sp * wp4k + wp4k - 1] == ~v,
                      "F1 REGRESSION: dirty sibling lost p=%" PRIu64 " sp=%zu", p, sp);
            }
        }
    }
    CHECK(tier_arena_destroy_checked(a) == 0, "F1 reopen destroy failed");
    CHECK(unlink(path) == 0, "F1 unlink cleanup failed");
    printf("  [PASS] test_w2_move_hole_punch_eviction_f1 (8 whole + 8x2 partial 4K holes evicted in MOVE, 0 io_errors, 100%% siblings intact)\n");
}

/* DS-Arena Major 2: COPY engine partial 4 KiB hole fault + read/write + writeback safety. */
static void test_w2_copy_partial_hole_punch(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_copy_hole.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 32;
    const uint64_t bud = 16;
    const uint64_t seed = 0xC0910042ULL;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = np,
        .page_size = ps,
        .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "COPY hole create failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t);
    size_t wp4k = 4096u / sizeof(uint64_t);

    /* Case 1: Clean resident folio (page 0), punch 4K sp=2 -> read 0 -> write -> survive evict_all! */
    uint64_t tag0 = (0ULL ^ seed) * 0x9e3779b97f4a7c15ULL;
    CHECK(base[0] == tag0 && base[wpp - 1] == ~tag0, "copy hole p0 init fail");
    CHECK(madvise((uint8_t *)base + 2u * 4096u, 4096u, MADV_DONTNEED) == 0, "copy punch p0 sp2");
    CHECK(base[2u * wp4k] == 0ULL, "COPY partial hole read expected 0");
    CHECK(base[0] == tag0 && base[wpp - 1] == ~tag0, "COPY clean sibling lost");
    base[2u * wp4k] = 0xCAFEBABEC0FFEE01ULL;

    /* Case 2: Dirty resident folio (page 1), punch 4K sp=3 -> evict_all directly (tests safe snapshot)! */
    uint64_t *pg1 = base + wpp;
    for (size_t sp = 0; sp < 16; sp++) pg1[sp * wp4k] = 0x11110000ULL + sp;
    CHECK(madvise((uint8_t *)pg1 + 3u * 4096u, 4096u, MADV_DONTNEED) == 0, "copy punch p1 sp3");

    /* Case 3: Dirty resident folio (page 2), punch 4K sp=5 -> read 0 -> write -> verify sibling! */
    uint64_t *pg2 = base + 2u * wpp;
    for (size_t sp = 0; sp < 16; sp++) pg2[sp * wp4k] = 0x22220000ULL + sp;
    CHECK(madvise((uint8_t *)pg2 + 5u * 4096u, 4096u, MADV_DONTNEED) == 0, "copy punch p2 sp5");
    CHECK(pg2[5u * wp4k] == 0ULL && pg2[4u * wp4k] == 0x22220004ULL && pg2[6u * wp4k] == 0x22220006ULL,
          "COPY dirty partial hole read mismatch");
    pg2[5u * wp4k] = 0x22229999ULL;

    /* Case 4 (Fable R4 Minor 1): Clean resident folio (page 3), punch 4K sp=1 -> READ ONLY (no write!) ->
     * evict_all -> reload MUST still read 0 in sp=1 (never resurrect pre-punch SSD bytes)! */
    uint64_t *pg3 = base + 3u * wpp;
    uint64_t tag3 = (3ULL ^ seed) * 0x9e3779b97f4a7c15ULL;
    CHECK(pg3[0] == tag3 && pg3[wpp - 1] == ~tag3, "copy hole p3 init fail");
    CHECK(madvise((uint8_t *)pg3 + 1u * 4096u, 4096u, MADV_DONTNEED) == 0, "copy punch p3 sp1");
    CHECK(pg3[1u * wp4k] == 0ULL && pg3[0] == tag3 && pg3[wpp - 1] == ~tag3,
          "COPY clean read-only partial hole mismatch before evict");

    CHECK(tier_arena_evict_all(a) == 0, "COPY hole evict_all failed");
    CHECK(base[2u * wp4k] == 0xCAFEBABEC0FFEE01ULL && base[0] == tag0 && base[wpp - 1] == ~tag0,
          "COPY p0 post-evict mismatch");
    CHECK(pg3[1u * wp4k] == 0ULL && pg3[0] == tag3 && pg3[wpp - 1] == ~tag3,
          "Fable R4 Minor 1 REGRESSION: clean COPY read-only partial hole resurrected old SSD bytes after evict!");
    for (size_t sp = 0; sp < 16; sp++) {
        uint64_t exp1 = (sp == 3) ? 0ULL : (0x11110000ULL + sp);
        uint64_t exp2 = (sp == 5) ? 0x22229999ULL : (0x22220000ULL + sp);
        CHECK(pg1[sp * wp4k] == exp1, "COPY p1 post-evict mismatch sp=%zu", sp);
        CHECK(pg2[sp * wp4k] == exp2, "COPY p2 post-evict mismatch sp=%zu", sp);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.active_engine == TIER_ENGINE_COPY, "COPY hole stats err");
    CHECK(tier_arena_destroy_checked(a) == 0, "COPY hole destroy_checked failed");
    printf("  [PASS] test_w2_copy_partial_hole_punch (clean+dirty 4K holes read/write/evict in COPY, 0 livelock, 0 io_errors)\n");
}

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

static uint64_t test_read_pagemap_u64(int pm_fd, const void *addr) {
    uint64_t entry = 0;
    off_t off = (off_t)(((uintptr_t)addr >> 12) * sizeof(uint64_t));
    ssize_t r = pread(pm_fd, &entry, sizeof(entry), off);
    CHECK(r == (ssize_t)sizeof(entry), "pagemap pread failed (r=%zd errno=%d)", r, errno);
    return entry;
}

static int try_swap_subpage(int pm_fd, void *addr, int *out_mc0) {
    for (int t = 0; t < 4; t++) {
        CHECK(madvise(addr, 4096u, MADV_PAGEOUT) == 0, "MADV_PAGEOUT failed (errno=%d)", errno);
        uint64_t pm = test_read_pagemap_u64(pm_fd, addr);
        unsigned char mc = 0xff;
        CHECK(mincore(addr, 4096u, &mc) == 0, "mincore failed (errno=%d)", errno);
        /* Require genuine swapped PTE (present=0, swapped=1). Note: mincore() is 0 on zram/reclaimed
         * swap and 1 while a /swapfile async bio remains in swap cache; track mc==0 separately. */
        if (((pm >> 63) & 1ULL) == 0ULL && ((pm >> 62) & 1ULL) == 1ULL) {
            if ((mc & 1u) == 0u && out_mc0) (*out_mc0)++;
            return 1;
        }
        usleep(1000);
    }
    return 0;
}

static void check_subpage_hole(int pm_fd, const void *addr, const char *ctx, uint64_t p, size_t sp) {
    uint64_t pm = test_read_pagemap_u64(pm_fd, addr);
    unsigned char mc = 0xff;
    CHECK(mincore((void *)addr, 4096u, &mc) == 0, "%s mincore failed p=%" PRIu64 " sp=%zu", ctx, p, sp);
    CHECK(((pm >> 63) & 1ULL) == 0ULL && ((pm >> 62) & 1ULL) == 0ULL && (mc & 1u) == 0u,
          "%s expected pte_none hole (bit63=0,bit62=0,mc=0) p=%" PRIu64 " sp=%zu got pm=0x%" PRIx64 " mc=%u",
          ctx, p, sp, pm, (unsigned)mc);
}

/* Fable M-1a: COPY engine dirty folio with swapped-out 4K subpages (MADV_PAGEOUT -> pagemap bit 62=1,
 * mincore=0) MUST preserve 100% exact non-zero dirty bytes across evict_all + destroy_checked + reopen! */
static void test_w2_copy_madv_pageout_swap_eviction(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_m1_copy_swap.bin", dir);
    unlink(path);
    const size_t ps = 65536;
    const uint64_t np = 32, bud = 16, seed = 0x5A90C091ULL;
    int pm_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    CHECK(pm_fd >= 0, "M-1a open /proc/self/pagemap failed (errno=%d)", errno);

    tier_arena_config_t cfg = {
        .backing_path = path, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .init_pattern_seed = seed, .materialize_pattern = 1,
        .unlink_on_close = 0, .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "M-1a create failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t), wp4k = 4096u / sizeof(uint64_t);

    /* Dirty pages 0..7 with distinct non-zero per-4K patterns. */
    for (uint64_t p = 0; p < 8; p++) {
        uint64_t *pg = base + p * wpp;
        for (size_t sp = 0; sp < 16; sp++) {
            uint64_t v = ((p + 1ULL) * 0x517cc1b727220a95ULL) ^ ((uint64_t)sp * 0x10007ULL) ^ 0xA1A1ULL;
            pg[sp * wp4k] = v;
            pg[sp * wp4k + wp4k - 1] = ~v;
        }
    }
    /* Swap out partial 4K subpages on p=0..3, whole folios on p=4..5,
     * and mixed swapped + punched hole (sp=5) on p=6! Verify non-vacuous bit62=1 & mc=0 counts. */
    int partial_swapped = 0, whole_swapped = 0, p6_swapped = 0, mc0 = 0;
    const size_t sw_sps[4] = {2u, 6u, 10u, 12u};
    for (uint64_t p = 0; p < 4; p++) {
        uint8_t *pg = (uint8_t *)base + p * ps;
        for (size_t k = 0; k < 4; k++) {
            partial_swapped += try_swap_subpage(pm_fd, pg + sw_sps[k] * 4096u, &mc0);
        }
    }
    for (uint64_t p = 4; p < 6; p++) {
        uint8_t *pg = (uint8_t *)base + p * ps;
        CHECK(madvise(pg, ps, MADV_PAGEOUT) == 0, "M-1a whole pageout p=%" PRIu64, p);
        for (size_t sp = 0; sp < 16; sp++) {
            whole_swapped += try_swap_subpage(pm_fd, pg + sp * 4096u, &mc0);
        }
    }
    CHECK(partial_swapped >= 8 && whole_swapped >= 16,
          "M-1a non-vacuity check failed: partial_swapped=%d whole_swapped=%d",
          partial_swapped, whole_swapped);
    {
        uint8_t *pg6 = (uint8_t *)base + 6u * ps;
        for (size_t k = 0; k < 4; k++) p6_swapped += try_swap_subpage(pm_fd, pg6 + sw_sps[k] * 4096u, &mc0);
        CHECK(p6_swapped >= 1, "M-1a p6 expected >=1 swapped sibling (got %d)", p6_swapped);
        CHECK(madvise(pg6 + 5u * 4096u, 4096u, MADV_DONTNEED) == 0, "M-1a p6 hole sp5");
        check_subpage_hole(pm_fd, pg6 + 5u * 4096u, "M-1a-p6", 6, 5);
        /* Fault the hole on p6 (must NOT disturb swapped siblings!) then write sp=5. */
        uint64_t *pg6_u = base + 6u * wpp;
        CHECK(pg6_u[5u * wp4k] == 0ULL, "M-1a p6 hole sp5 expected 0");
        pg6_u[5u * wp4k] = 0x5A905A9000000005ULL;
        pg6_u[5u * wp4k + wp4k - 1] = ~0x5A905A9000000005ULL;
    }

    CHECK(tier_arena_evict_all(a) == 0, "M-1a evict_all failed");
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.active_engine == TIER_ENGINE_COPY,
          "M-1a bad stats: io_errors=%" PRIu64 " eng=%u", st.io_errors, st.active_engine);
    CHECK(tier_arena_destroy_checked(a) == 0, "M-1a destroy_checked failed");

    /* Reopen and verify EVERY 4K subpage on p=0..7 preserved 100%! */
    cfg.materialize_pattern = 0;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "M-1a reopen failed");
    base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < 8; p++) {
        uint64_t *pg = base + p * wpp;
        for (size_t sp = 0; sp < 16; sp++) {
            uint64_t exp = (p == 6 && sp == 5)
                               ? 0x5A905A9000000005ULL
                               : (((p + 1ULL) * 0x517cc1b727220a95ULL) ^ ((uint64_t)sp * 0x10007ULL) ^ 0xA1A1ULL);
            CHECK(pg[sp * wp4k] == exp && pg[sp * wp4k + wp4k - 1] == ~exp,
                  "M-1a COPY swapped subpage corrupted p=%" PRIu64 " sp=%zu got=0x%" PRIx64 " exp=0x%" PRIx64,
                  p, sp, pg[sp * wp4k], exp);
        }
    }
    CHECK(tier_arena_destroy_checked(a) == 0, "M-1a reopen destroy failed");
    CHECK(unlink(path) == 0, "M-1a unlink failed");
    close(pm_fd);
    printf("  [PASS] test_w2_copy_madv_pageout_swap_eviction (M-1 COPY partial=%d/16 whole=%d/32 p6=%d/4 bit62=1 mc0=%d -> 100%% preserved)\n",
           partial_swapped, whole_swapped, p6_swapped, mc0);
}

/* Fable M-1b: MOVE engine dirty folio with swapped-out 4K subpage(s) + punched hole (sp=3) AND
 * whole-folio swapped (p=4..5) MUST preserve exact swapped bytes and zero ONLY true pte_none holes! */
static void test_w2_move_madv_pageout_and_hole_eviction(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_w2_m1_move_swap_hole.bin", dir);
    unlink(path);
    const size_t ps = 65536;
    const uint64_t np = 64, bud = 16, seed = 0x5A9000E2ULL;
    int pm_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    CHECK(pm_fd >= 0, "M-1b open /proc/self/pagemap failed (errno=%d)", errno);

    tier_arena_config_t cfg = {
        .backing_path = path, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .init_pattern_seed = seed, .materialize_pattern = 1,
        .unlink_on_close = 0, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 1,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "M-1b create failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    size_t wpp = ps / sizeof(uint64_t), wp4k = 4096u / sizeof(uint64_t);

    /* Fill 12 pages (<= proactive target 12) so ALL 12 stay resident before MADV_PAGEOUT/DONTNEED! */
    for (uint64_t p = 0; p < 12; p++) {
        uint64_t *pg = base + p * wpp;
        for (size_t sp = 0; sp < 16; sp++) {
            uint64_t v = ((p + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sp * 0x1000BULL) ^ 0xB2B2ULL;
            pg[sp * wp4k] = v;
            pg[sp * wp4k + wp4k - 1] = ~v;
        }
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.peak_resident_pages == 12u && st.evictions_clean == 0 && st.evictions_dirty == 0,
          "M-1b setup must keep all 12 pages resident (peak=%" PRIu64 " ec=%" PRIu64 " ed=%" PRIu64 ")",
          st.peak_resident_pages, st.evictions_clean, st.evictions_dirty);

    /* p=0..3: swapped sp=2,6,10 + punched hole sp=3; p=4..5: whole-folio swapped; p=6: live hole fault w/ swapped sibling! */
    int partial_swapped = 0, mixed_folios = 0, whole_swapped = 0, p6_swapped = 0, mc0 = 0;
    const size_t sw_sps[3] = {2u, 6u, 10u};
    for (uint64_t p = 0; p < 4; p++) {
        uint8_t *pg = (uint8_t *)base + p * ps;
        int f_sw = 0;
        for (size_t k = 0; k < 3; k++) f_sw += try_swap_subpage(pm_fd, pg + sw_sps[k] * 4096u, &mc0);
        partial_swapped += f_sw;
        CHECK(madvise(pg + 3u * 4096u, 4096u, MADV_DONTNEED) == 0, "M-1b hole p=%" PRIu64 " sp3", p);
        check_subpage_hole(pm_fd, pg + 3u * 4096u, "M-1b", p, 3);
        if (f_sw > 0) mixed_folios++;
    }
    for (uint64_t p = 4; p < 6; p++) {
        uint8_t *pg = (uint8_t *)base + p * ps;
        CHECK(madvise(pg, ps, MADV_PAGEOUT) == 0, "M-1b whole pageout p=%" PRIu64, p);
        for (size_t sp = 0; sp < 16; sp++) {
            whole_swapped += try_swap_subpage(pm_fd, pg + sp * 4096u, &mc0);
        }
    }
    CHECK(mixed_folios >= 2 && partial_swapped >= 4 && whole_swapped >= 16,
          "M-1b non-vacuity check failed: mixed=%d partial=%d whole=%d",
          mixed_folios, partial_swapped, whole_swapped);
    {
        uint8_t *pg6 = (uint8_t *)base + 6u * ps;
        for (size_t k = 0; k < 3; k++) p6_swapped += try_swap_subpage(pm_fd, pg6 + sw_sps[k] * 4096u, &mc0);
        CHECK(p6_swapped >= 1, "M-1b p6 expected >=1 swapped sibling (got %d)", p6_swapped);
        CHECK(madvise(pg6 + 3u * 4096u, 4096u, MADV_DONTNEED) == 0, "M-1b p6 hole sp3");
        check_subpage_hole(pm_fd, pg6 + 3u * 4096u, "M-1b-p6", 6, 3);
        uint64_t *pg6_u = base + 6u * wpp;
        CHECK(pg6_u[3u * wp4k] == 0ULL && pg6_u[3u * wp4k + wp4k - 1] == 0ULL,
              "M-1b p6 hole read expected 0");
    }

    /* Fault & dirty pages 12..63 to force eviction of p=0..11 under pressure, then evict_all + destroy! */
    for (uint64_t p = 12; p < np; p++) {
        uint64_t *pg = base + p * wpp;
        for (size_t sp = 0; sp < 16; sp++) {
            uint64_t v = ((p + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sp * 0x1000BULL) ^ 0xB2B2ULL;
            pg[sp * wp4k] = v;
            pg[sp * wp4k + wp4k - 1] = ~v;
        }
    }
    CHECK(tier_arena_evict_all(a) == 0, "M-1b evict_all failed");
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0 && st.active_engine == TIER_ENGINE_MOVE,
          "M-1b bad stats: io_errors=%" PRIu64 " eng=%u", st.io_errors, st.active_engine);
    CHECK(tier_arena_destroy_checked(a) == 0, "M-1b destroy_checked failed");

    /* Reopen in COPY mode and verify swapped siblings survived 100%, sp=3 hole is 0, whole-swapped p=4..5 survived 100%! */
    cfg.engine_mode = TIER_ENGINE_COPY;
    cfg.materialize_pattern = 0;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "M-1b reopen COPY failed");
    base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < np; p++) {
        uint64_t *pg = base + p * wpp;
        int has_hole_sp3 = (p < 4u) || (p == 6u);
        for (size_t sp = 0; sp < 16; sp++) {
            if (has_hole_sp3 && sp == 3u) {
                CHECK(pg[sp * wp4k] == 0ULL && pg[sp * wp4k + wp4k - 1] == 0ULL,
                      "M-1b punched hole sp3 non-zero p=%" PRIu64, p);
            } else {
                uint64_t v = ((p + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sp * 0x1000BULL) ^ 0xB2B2ULL;
                CHECK(pg[sp * wp4k] == v && pg[sp * wp4k + wp4k - 1] == ~v,
                      "M-1b REGRESSION: swapped/sibling corrupted p=%" PRIu64 " sp=%zu got=0x%" PRIx64 " exp=0x%" PRIx64,
                      p, sp, pg[sp * wp4k], v);
            }
        }
    }
    CHECK(tier_arena_destroy_checked(a) == 0, "M-1b reopen destroy failed");
    CHECK(unlink(path) == 0, "M-1b unlink failed");
    close(pm_fd);
    printf("  [PASS] test_w2_move_madv_pageout_and_hole_eviction (M-1 MOVE mixed=%d/4 partial=%d/12 whole=%d/32 p6=%d/3 bit62=1 mc0=%d -> 100%% preserved)\n",
           mixed_folios, partial_swapped, whole_swapped, p6_swapped, mc0);
}

static int count_overlapping_vmas(const void *base, size_t total_bytes) {
    FILE *fp = fopen("/proc/self/maps", "r");
    CHECK(fp != NULL, "fopen(/proc/self/maps) failed (errno=%d)", errno);
    uint64_t target_lo = (uint64_t)(uintptr_t)base;
    uint64_t target_hi = target_lo + (uint64_t)total_bytes;
    char line[512];
    int count = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        uint64_t lo = 0, hi = 0;
        if (sscanf(line, "%" SCNx64 "-%" SCNx64, &lo, &hi) == 2) {
            if (lo < target_hi && hi > target_lo) count++;
        }
    }
    fclose(fp);
    return count;
}

static double elapsed_ms(const struct timespec *t0, const struct timespec *t1) {
    return ((double)(t1->tv_sec - t0->tv_sec) * 1e3) + ((double)(t1->tv_nsec - t0->tv_nsec) * 1e-6);
}

/* Phase 3 Slice 1: Verify AUTO -> K=1 registers 1 VMA with unified dynamic DRAM budget,
 * and explicit K=4 on 64 MiB registers <= 4 contiguous VMAs (NOT 32+ interleaved stripes!). */
static void test_w2_contiguous_vma_setup_and_auto_k1(const char *dir) {
    char path1[512], path4[512], pathu[512];
    snprintf(path1, sizeof(path1), "%s/test_w2_vma_auto_k1.bin", dir);
    snprintf(path4, sizeof(path4), "%s/test_w2_vma_k4_64m.bin", dir);
    snprintf(pathu, sizeof(pathu), "%s/test_w2_vma_k4_103.bin", dir);
    const size_t ps = 65536;
    const uint64_t np64m = 1024; /* 64 MiB (would have been 32 interleaved 2 MiB stripes!) */
    const uint64_t bud = 128;
    size_t wpp = ps / sizeof(uint64_t);

    /* 1. AUTO (num_shards == 0) -> K=1, 1 VMA, unified dynamic DRAM budget. */
    tier_arena_config_t cfg1 = {
        .backing_path = path1, .num_pages = np64m, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .unlink_on_close = 1, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 0,
    };
    struct timespec t0, t1;
    tier_arena_t *a1 = NULL;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    CHECK(tier_arena_create(&cfg1, &a1) == 0 && a1 != NULL, "VMA AUTO K=1 create failed");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms_k1 = elapsed_ms(&t0, &t1);
    int vmas_k1 = count_overlapping_vmas(tier_arena_base(a1), tier_arena_total_bytes(a1));
    tier_arena_stats_t st1;
    tier_arena_get_stats(a1, &st1);
    CHECK(st1.active_shards == 1u, "AUTO num_shards==0 expected active_shards=1, got %u", st1.active_shards);
    CHECK(vmas_k1 == 1, "AUTO K=1 expected exactly 1 VMA, got %d", vmas_k1);

    /* Touch 112 contiguous pages at the start (proves full unified dynamic DRAM budget, not 1/4 slice!). */
    uint64_t *b1 = (uint64_t *)tier_arena_base(a1);
    for (uint64_t p = 0; p < 112; p++) b1[p * wpp] = 0xAA000000ULL ^ p;
    tier_arena_get_stats(a1, &st1);
    CHECK(st1.evictions_clean == 0 && st1.evictions_dirty == 0 && st1.peak_resident_pages == 112u,
          "AUTO K=1 unified DRAM budget failed: peak=%" PRIu64 " ec=%" PRIu64 " ed=%" PRIu64,
          st1.peak_resident_pages, st1.evictions_clean, st1.evictions_dirty);
    CHECK(tier_arena_destroy_checked(a1) == 0, "VMA AUTO K=1 destroy failed");

    /* 2. Explicit K=4 on 64 MiB -> <= 4 contiguous VMAs (NOT 32 interleaved stripes!). */
    tier_arena_config_t cfg4 = cfg1;
    cfg4.backing_path = path4;
    cfg4.num_shards = 4;
    tier_arena_t *a4 = NULL;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    CHECK(tier_arena_create(&cfg4, &a4) == 0 && a4 != NULL, "VMA K=4 64MiB create failed");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms_k4 = elapsed_ms(&t0, &t1);
    int vmas_k4 = count_overlapping_vmas(tier_arena_base(a4), tier_arena_total_bytes(a4));
    tier_arena_stats_t st4;
    tier_arena_get_stats(a4, &st4);
    CHECK(st4.active_shards == 4u, "explicit K=4 expected active_shards=4, got %u", st4.active_shards);
    CHECK(vmas_k4 >= 1 && vmas_k4 <= 4,
          "K=4 64 MiB expected <= 4 contiguous VMAs (not 32+ stripes!), got %d", vmas_k4);

    /* Verify reads & writes across all 4 contiguous shard boundaries [0..255],[256..511],[512..767],[768..1023]. */
    uint64_t *b4 = (uint64_t *)tier_arena_base(a4);
    const uint64_t bndry[8] = {0, 255, 256, 511, 512, 767, 768, 1023};
    for (int i = 0; i < 8; i++) b4[bndry[i] * wpp] = 0xBB000000ULL ^ bndry[i];
    CHECK(tier_arena_evict_all(a4) == 0, "VMA K=4 evict_all failed");
    for (int i = 0; i < 8; i++) {
        CHECK(b4[bndry[i] * wpp] == (0xBB000000ULL ^ bndry[i]),
              "VMA K=4 boundary verify failed p=%" PRIu64, bndry[i]);
    }
    tier_arena_get_stats(a4, &st4);
    CHECK(st4.io_errors == 0, "VMA K=4 io_errors=%" PRIu64, st4.io_errors);
    CHECK(tier_arena_destroy_checked(a4) == 0, "VMA K=4 destroy failed");

    /* 3. Uneven remainder partition (103 pages / K=4 -> 26+26+26+25) at 100% DRAM. */
    tier_arena_config_t cfgu = cfg4;
    cfgu.backing_path = pathu;
    cfgu.num_pages = 103;
    cfgu.dram_budget_pages = 103;
    tier_arena_t *au = NULL;
    CHECK(tier_arena_create(&cfgu, &au) == 0 && au != NULL, "VMA K=4 uneven 103 create failed");
    int vmas_u = count_overlapping_vmas(tier_arena_base(au), tier_arena_total_bytes(au));
    uint64_t *bu = (uint64_t *)tier_arena_base(au);
    for (uint64_t p = 0; p < 103; p++) bu[p * wpp] = 0xCC000000ULL ^ p;
    tier_arena_stats_t stu;
    tier_arena_get_stats(au, &stu);
    CHECK(stu.active_shards == 4u && vmas_u >= 1 && vmas_u <= 4 &&
          stu.peak_resident_pages == 103u && stu.evictions_clean == 0 && stu.evictions_dirty == 0 &&
          stu.io_errors == 0,
          "uneven 103/K=4 failed: sh=%u vmas=%d peak=%" PRIu64 " ec=%" PRIu64 " ed=%" PRIu64,
          stu.active_shards, vmas_u, stu.peak_resident_pages, stu.evictions_clean, stu.evictions_dirty);
    CHECK(tier_arena_destroy_checked(au) == 0, "VMA K=4 uneven destroy failed");

    printf("  [PASS] test_w2_contiguous_vma_setup_and_auto_k1: AUTO->K=1 (vmas=%d, %.2f ms), K=4/64MiB (vmas=%d<=4, %.2f ms), uneven103/K=4 (vmas=%d<=4)\n",
           vmas_k1, ms_k1, vmas_k4, ms_k4, vmas_u);
}

int main(int argc, char **argv) {
    char default_dir[384];
    const char *dir = (argc > 1) ? argv[1] : nvfolio_default_cache_dir(default_dir, sizeof(default_dir));
    mkdir(dir, 0755);
    printf("Running Wave 2 Phase B arena verification suite (dir: %s)...\n", dir);
    test_w2_contiguous_vma_setup_and_auto_k1(dir);
    test_w2_move_k4_coalescing_and_vaes(dir);
    test_w2_l15_budget_and_dirty_promote_invariant_50(dir);
    test_w2_l15_incompressible_bypass(dir);
    test_w2_l15_ce2_persistence_reopen(dir);
    test_w2_dual_file_128k_striping_and_persist(dir);
    test_w2_mt_k4_l15_race_oracle(dir);
    test_w2_legacy_copy_mode_and_guards(dir);
    test_w2_unbalanced_100pct_dram_and_pred_stats(dir);
    test_w2_io_engine_stripe_safety_and_etime(dir);
    test_w2_dontfork_destroy_checked_and_hole_punch(dir);
    test_w2_move_hole_punch_eviction_f1(dir);
    test_w2_copy_partial_hole_punch(dir);
    test_w2_copy_madv_pageout_swap_eviction(dir);
    test_w2_move_madv_pageout_and_hole_eviction(dir);
    printf("ALL WAVE 2 PHASE B ARENA TESTS PASSED.\n");
    return 0;
}
