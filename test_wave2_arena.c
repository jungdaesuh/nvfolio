#define _GNU_SOURCE
#include "io_engine.h"
#include "tier_arena.h"
#include "test_util.h"

#include <dirent.h>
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

/* ============================================================================
 * Phase 4 Verification Tests (P4.1 Split Batch, P4.2a Hotset, P4.2b Lending)
 * ============================================================================ */

typedef struct {
    tier_arena_t *arena;
    tier_prefetch_batch_t *batch;
    int rc;
} p4_destroy_waiter_t;

static void *p4_destroy_waiter_fn(void *arg) {
    p4_destroy_waiter_t *w = (p4_destroy_waiter_t *)arg;
    w->rc = tier_arena_wait_batch(w->arena, w->batch, 10000000000ULL);
    tier_arena_release_batch(w->arena, w->batch);
    return NULL;
}

static void test_p4_batch_prefetch_submit_finish_move_and_copy(const char *dir) {
    const size_t ps = 65536;
    const size_t wpp = ps / sizeof(uint64_t);
    const tier_engine_mode_t modes[2] = {TIER_ENGINE_MOVE, TIER_ENGINE_COPY};
    const char *mnames[2] = {"MOVE", "COPY"};

    for (int mi = 0; mi < 2; mi++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/test_p4_batch_%s.bin", dir, mnames[mi]);
        const uint64_t np = 128;
        const uint64_t bud = 64;
        const uint64_t seed = 0x4100BEEFULL + (uint64_t)mi;

        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
            .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
            .init_pattern_seed = seed, .materialize_pattern = 1, .unlink_on_close = 1,
            .engine_mode = modes[mi], .num_shards = (mi == 0) ? 2u : 1u,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "P4.1 create %s failed", mnames[mi]);
        uint64_t *base = (uint64_t *)tier_arena_base(a);

        /* 1. Validation & edge guards (must reject before issuing any I/O). */
        tier_prefetch_batch_t *b = (tier_prefetch_batch_t *)(uintptr_t)0xdeadbeefULL;
        uint64_t bad_oob[3] = {1, 5, np};
        CHECK(tier_arena_prefetch_batch(NULL, bad_oob, 1, &b) == -EINVAL && b == NULL, "NULL arena accepted");
        CHECK(tier_arena_prefetch_batch(a, NULL, 1, &b) == -EINVAL && b == NULL, "NULL indices accepted");
        CHECK(tier_arena_prefetch_batch(a, bad_oob, 3, &b) == -EINVAL && b == NULL, "OOB page accepted");
        CHECK(tier_arena_poll_batch(NULL, b) == -EINVAL, "poll NULL arena");
        CHECK(tier_arena_poll_batch(a, NULL) == -EINVAL, "poll NULL batch");
        CHECK(tier_arena_wait_batch(NULL, b, 0) == -EINVAL, "wait NULL arena");
        CHECK(tier_arena_wait_batch(a, NULL, 0) == -EINVAL, "wait NULL batch");
        tier_arena_release_batch(a, NULL);
        tier_arena_release_batch(NULL, NULL);

        tier_arena_stats_t st;
        tier_arena_get_stats(a, &st);
        CHECK(st.prefetches_issued == 0 && st.ssd_reads == 0,
              "P4.1 %s: rejected batch mutated I/O state (pf=%" PRIu64 " rd=%" PRIu64 ")",
              mnames[mi], st.prefetches_issued, st.ssd_reads);

        /* 2. count == 0 (both out_batch == NULL and out_batch != NULL). */
        CHECK(tier_arena_prefetch_batch(a, NULL, 0, NULL) == 0, "count=0 NULL out_batch failed");
        CHECK(tier_arena_prefetch_batch(a, NULL, 0, &b) == 0 && b != NULL, "count=0 handle failed");
        CHECK(tier_arena_poll_batch(a, b) == 1, "count=0 poll != 1");
        CHECK(tier_arena_wait_batch(a, b, 0) == 0, "count=0 wait(0) != 0");
        CHECK(tier_arena_wait_batch(a, b, UINT64_MAX) == 0, "count=0 wait(inf) != 0");
        tier_arena_release_batch(a, b);

        /* 3. Non-contiguous 32-page batch with duplicates -> wait -> 0 demand faults & bit-exact! */
        uint64_t cold32[32], with_dups[48];
        for (size_t i = 0; i < 32; i++) cold32[i] = (uint64_t)(i * 3u + 1u); /* spans 1..94 */
        for (size_t i = 0; i < 32; i++) with_dups[i] = cold32[31u - i];      /* reversed order */
        for (size_t i = 0; i < 16; i++) with_dups[32u + i] = cold32[i * 2u]; /* 16 duplicates */

        tier_arena_reset_stats(a);
        tier_arena_get_stats(a, &st);
        uint64_t dem_before = st.demand_missing_faults;

        b = NULL;
        CHECK(tier_arena_prefetch_batch(a, with_dups, 48, &b) == 0 && b != NULL,
              "P4.1 %s submit 32+dups failed", mnames[mi]);
        /* Exercise non-blocking poll(timeout=0) while running or done. */
        int w0 = tier_arena_wait_batch(a, b, 0);
        CHECK(w0 == 0 || w0 == -ETIMEDOUT, "P4.1 %s unexpected wait(0) rc=%d", mnames[mi], w0);
        CHECK(tier_arena_wait_batch(a, b, 5000000000ULL) == 0, "P4.1 %s wait 32 failed", mnames[mi]);
        CHECK(tier_arena_poll_batch(a, b) == 1, "P4.1 %s poll after wait != 1", mnames[mi]);
        tier_arena_release_batch(a, b);

        tier_arena_get_stats(a, &st);
        CHECK(st.prefetches_issued >= 32u && st.io_errors == 0,
              "P4.1 %s prefetches not active: pf=%" PRIu64 " err=%" PRIu64,
              mnames[mi], st.prefetches_issued, st.io_errors);
        for (size_t i = 0; i < 32; i++) {
            uint64_t p = cold32[i];
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp && base[p * wpp + wpp - 1] == ~exp,
                  "P4.1 %s data mismatch p=%" PRIu64, mnames[mi], p);
        }
        tier_arena_get_stats(a, &st);
        CHECK(st.demand_missing_faults == dem_before && st.io_errors == 0,
              "P4.1 %s expected 0 new demand faults after batch wait (before=%" PRIu64 " after=%" PRIu64 ")",
              mnames[mi], dem_before, st.demand_missing_faults);

        /* Re-prefetching already-resident pages completes cleanly with 0 new SSD reads. */
        uint64_t rd_before = st.ssd_reads;
        CHECK(tier_arena_prefetch_batch(a, cold32, 32, &b) == 0 && b != NULL, "P4.1 resident batch fail");
        CHECK(tier_arena_wait_batch(a, b, 5000000000ULL) == 0, "P4.1 resident wait fail");
        tier_arena_release_batch(a, b);
        tier_arena_get_stats(a, &st);
        CHECK(st.ssd_reads == rd_before, "P4.1 %s resident re-prefetch did extra SSD reads", mnames[mi]);

        /* 4. Fire-and-forget (out_batch == NULL) + early release while running (zero UAF/leak). */
        uint64_t ff[16], early[16];
        for (size_t i = 0; i < 16; i++) { ff[i] = (uint64_t)(i * 3u + 2u); early[i] = (uint64_t)(i * 3u); }
        CHECK(tier_arena_prefetch_batch(a, ff, 16, NULL) == 0, "P4.1 fire-and-forget failed");
        b = NULL;
        CHECK(tier_arena_prefetch_batch(a, early, 16, &b) == 0 && b != NULL, "P4.1 early-rel submit failed");
        tier_arena_release_batch(a, b); /* Release immediately while shard worker still owns ref! */
        CHECK(tier_arena_evict_all(a) == 0, "P4.1 post-ff evict_all failed");
        CHECK(tier_arena_destroy_checked(a) == 0, "P4.1 %s destroy failed", mnames[mi]);

        /* 5. Large batch > l1_budget (48 unique cold pages with budget=24) terminates cleanly. */
        tier_arena_config_t cfg_sm = cfg;
        snprintf(path, sizeof(path), "%s/test_p4_batch_big_%s.bin", dir, mnames[mi]);
        cfg_sm.backing_path = path;
        cfg_sm.dram_budget_pages = 24;
        cfg_sm.num_shards = 1;
        CHECK(tier_arena_create(&cfg_sm, &a) == 0 && a != NULL, "P4.1 big-batch create %s failed", mnames[mi]);
        uint64_t big48[48];
        for (size_t i = 0; i < 48; i++) big48[i] = (uint64_t)(i * 2u + 1u);
        b = NULL;
        CHECK(tier_arena_prefetch_batch(a, big48, 48, &b) == 0 && b != NULL, "P4.1 big48 submit failed");
        CHECK(tier_arena_wait_batch(a, b, 10000000000ULL) == 0, "P4.1 %s big48 (>budget) failed", mnames[mi]);
        tier_arena_release_batch(a, b);
        tier_arena_get_stats(a, &st);
        CHECK(st.io_errors == 0 && st.peak_resident_pages <= 24u,
              "P4.1 %s big48 bad stats err=%" PRIu64 " peak=%" PRIu64, mnames[mi], st.io_errors, st.peak_resident_pages);
        CHECK(tier_arena_destroy_checked(a) == 0, "P4.1 big48 destroy failed");

        /* 6. Concurrent tier_arena_destroy() while batch is pending -> wakes cleanly (-ECANCELED or 0), zero UAF! */
        tier_arena_config_t cfg_d = cfg;
        snprintf(path, sizeof(path), "%s/test_p4_batch_destroy_%s.bin", dir, mnames[mi]);
        cfg_d.backing_path = path;
        cfg_d.num_pages = 256;
        cfg_d.dram_budget_pages = 64;
        cfg_d.num_shards = (mi == 0) ? 2u : 1u;
        CHECK(tier_arena_create(&cfg_d, &a) == 0 && a != NULL, "P4.1 destroy-race create %s failed", mnames[mi]);
        uint64_t pend[128];
        for (size_t i = 0; i < 128; i++) pend[i] = (uint64_t)(i * 2u);
        b = NULL;
        CHECK(tier_arena_prefetch_batch(a, pend, 128, &b) == 0 && b != NULL, "P4.1 destroy-race submit failed");
        p4_destroy_waiter_t wctx = {.arena = a, .batch = b, .rc = -999};
        pthread_t wth;
        CHECK(pthread_create(&wth, NULL, p4_destroy_waiter_fn, &wctx) == 0, "P4.1 waiter pthread_create");
        tier_arena_destroy(a);
        pthread_join(wth, NULL);
        CHECK(wctx.rc == -ECANCELED || wctx.rc == 0,
              "P4.1 %s destroy-race unexpected waiter rc=%d (expected -ECANCELED or 0)", mnames[mi], wctx.rc);
    }
    printf("  [PASS] test_p4_batch_prefetch_submit_finish_move_and_copy (MOVE & COPY: 32 cold->0 demand faults, >budget 48/24, ff/early-rel, concurrent destroy)\n");
}

static int dir_has_tmp_file(const char *dir, const char *prefix) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    size_t plen = strlen(prefix);
    int found = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, prefix, plen) == 0 && strstr(ent->d_name, ".tmp.") != NULL) {
            found = 1;
            break;
        }
    }
    closedir(d);
    return found;
}

static void test_p4_hotset_save_warm_and_corruption_guards(const char *dir) {
    char bin_path[512], hot_path[512], bad_path[512], sym_path[512], miss_path[512];
    snprintf(bin_path, sizeof(bin_path), "%s/test_p4_hotset.bin", dir);
    snprintf(hot_path, sizeof(hot_path), "%s/test_p4_hotset.hot", dir);
    snprintf(bad_path, sizeof(bad_path), "%s/test_p4_hotset_bad.hot", dir);
    snprintf(sym_path, sizeof(sym_path), "%s/test_p4_hotset_sym.hot", dir);
    snprintf(miss_path, sizeof(miss_path), "%s/test_p4_hotset_missing.hot", dir);
    unlink(bin_path); unlink(hot_path); unlink(bad_path); unlink(sym_path); unlink(miss_path);

    const size_t ps = 65536;
    const uint64_t np = 128;
    const uint64_t bud = 32;
    const size_t wpp = ps / sizeof(uint64_t);

    /* Known 24-page skewed hot set (non-contiguous across arena). */
    uint64_t hot24[24];
    for (size_t i = 0; i < 24; i++) hot24[i] = (uint64_t)((i * 5u + 3u) % np);

    tier_arena_config_t cfg = {
        .backing_path = bin_path, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .unlink_on_close = 0, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 1,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "P4.2a create failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);
    for (uint64_t p = 0; p < np; p++) fill_compressible_page(base + p * wpp, wpp, p, 42 + p);
    CHECK(tier_arena_evict_all(a) == 0, "P4.2a init evict_all failed");

    /* Touch ONLY the 24 hot pages so exactly those 24 are resident. */
    for (size_t i = 0; i < 24; i++) {
        uint64_t p = hot24[i];
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 42 + p), "P4.2a hot read fail p=%" PRIu64, p);
    }
    CHECK(tier_arena_save_hotset(a, hot_path) == 0, "P4.2a save_hotset failed");
    CHECK(!dir_has_tmp_file(dir, "test_p4_hotset.hot"), "P4.2a temp file left after save_hotset!");
    CHECK(tier_arena_destroy_checked(a) == 0, "P4.2a first destroy failed");

    /* Reopen persistent arena cold, warm from hotset, and assert 0 demand faults & bit-exact data! */
    tier_arena_t *a2 = NULL;
    CHECK(tier_arena_create(&cfg, &a2) == 0 && a2 != NULL, "P4.2a reopen failed");
    tier_arena_reset_stats(a2);
    size_t warmed = 0;
    CHECK(tier_arena_warm_from_hotset(a2, hot_path, &warmed) == 0 && warmed == 24u,
          "P4.2a warm_from_hotset failed: warmed=%zu (expected 24)", warmed);

    tier_arena_stats_t st_pre, st_post;
    tier_arena_get_stats(a2, &st_pre);
    CHECK(st_pre.demand_missing_faults == 0 && st_pre.current_resident_pages == 24u && st_pre.io_errors == 0,
          "P4.2a pre-touch stats bad: dem=%" PRIu64 " res=%" PRIu64 " err=%" PRIu64,
          st_pre.demand_missing_faults, st_pre.current_resident_pages, st_pre.io_errors);

    base = (uint64_t *)tier_arena_base(a2);
    for (size_t i = 0; i < 24; i++) {
        uint64_t p = hot24[i];
        CHECK(verify_compressible_page(base + p * wpp, wpp, p, 42 + p),
              "P4.2a warmed page mismatch p=%" PRIu64, p);
    }
    tier_arena_get_stats(a2, &st_post);
    CHECK(st_post.demand_missing_faults == 0 && st_post.io_errors == 0,
          "P4.2a REGRESSION: expected 0 demand faults after warm_from_hotset, got %" PRIu64,
          st_post.demand_missing_faults);

    /* Validate warm_pages guards & clamping (> dram_budget). */
    uint64_t oob = np;
    CHECK(tier_arena_warm_pages(NULL, hot24, 1) == -EINVAL, "warm_pages NULL arena");
    CHECK(tier_arena_warm_pages(a2, NULL, 1) == -EINVAL, "warm_pages NULL indices");
    CHECK(tier_arena_warm_pages(a2, &oob, 1) == -EINVAL, "warm_pages OOB page");
    CHECK(tier_arena_warm_pages(a2, NULL, 0) == 0, "warm_pages count=0");
    uint64_t many48[48];
    for (size_t i = 0; i < 48; i++) many48[i] = (uint64_t)i;
    CHECK(tier_arena_warm_pages(a2, many48, 48) == 0, "warm_pages >budget clamp failed");
    CHECK(tier_arena_evict_all(a2) == 0, "P4.2a pre-corrupt evict_all failed");

    /* Hostile corruption, geometry mismatch & symlink security tests (must NOT mutate arena!). */
    FILE *fp = fopen(hot_path, "rb");
    CHECK(fp != NULL, "read hot_path");
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    CHECK(fsz == (long)(40 + 24 * 8), "unexpected hotset size %ld", fsz);
    uint8_t *raw = malloc((size_t)fsz);
    CHECK(raw && fread(raw, 1, (size_t)fsz, fp) == (size_t)fsz, "fread hot_path");
    fclose(fp);

    /* 1. Missing file -> -ENOENT */
    warmed = 999;
    CHECK(tier_arena_warm_from_hotset(a2, miss_path, &warmed) == -ENOENT && warmed == 0, "missing file");

    /* 2. Truncated header (20 bytes) & truncated payload (fsz - 4) -> -EBADMSG */
    fp = fopen(bad_path, "wb"); CHECK(fp && fwrite(raw, 1, 20, fp) == 20, "write trunc hdr"); fclose(fp);
    CHECK(tier_arena_warm_from_hotset(a2, bad_path, &warmed) == -EBADMSG && warmed == 0, "trunc hdr accepted");
    fp = fopen(bad_path, "wb"); CHECK(fp && fwrite(raw, 1, (size_t)fsz - 4, fp) == (size_t)fsz - 4, "write trunc pay"); fclose(fp);
    CHECK(tier_arena_warm_from_hotset(a2, bad_path, &warmed) == -EBADMSG && warmed == 0, "trunc pay accepted");

    /* 3. Flipped payload byte (CRC32 failure) -> -EBADMSG */
    raw[fsz - 1] ^= 0x80u;
    fp = fopen(bad_path, "wb"); CHECK(fp && fwrite(raw, 1, (size_t)fsz, fp) == (size_t)fsz, "write flip"); fclose(fp);
    CHECK(tier_arena_warm_from_hotset(a2, bad_path, &warmed) == -EBADMSG && warmed == 0, "CRC flip accepted");
    raw[fsz - 1] ^= 0x80u;

    /* 4. Extra trailing byte -> -EBADMSG */
    fp = fopen(bad_path, "wb");
    CHECK(fp && fwrite(raw, 1, (size_t)fsz, fp) == (size_t)fsz && fputc(0, fp) != EOF, "write trailing");
    fclose(fp);
    CHECK(tier_arena_warm_from_hotset(a2, bad_path, &warmed) == -EBADMSG && warmed == 0, "trailing byte accepted");

    /* 5. Symlink target -> -ELOOP for BOTH warm_from_hotset and save_hotset (symlink preserved)! */
    CHECK(symlink(hot_path, sym_path) == 0, "create hotset symlink");
    CHECK(tier_arena_warm_from_hotset(a2, sym_path, &warmed) == -ELOOP && warmed == 0, "warm symlink accepted");
    CHECK(tier_arena_save_hotset(a2, sym_path) == -ELOOP, "save symlink accepted");
    struct stat lsb;
    CHECK(lstat(sym_path, &lsb) == 0 && S_ISLNK(lsb.st_mode), "save_hotset clobbered symlink!");

    /* Confirm arena stayed completely unmutated across all hostile probes. */
    tier_arena_get_stats(a2, &st_post);
    CHECK(st_post.current_resident_pages == 0 && st_post.io_errors == 0,
          "hostile hotset probes mutated arena: res=%" PRIu64 " err=%" PRIu64,
          st_post.current_resident_pages, st_post.io_errors);
    CHECK(tier_arena_destroy_checked(a2) == 0, "P4.2a a2 destroy failed");

    /* 6. Mismatched total_pages AND mismatched page_size -> -EBADMSG! */
    char bin_m1[512], bin_m2[512];
    snprintf(bin_m1, sizeof(bin_m1), "%s/test_p4_hot_mis_np.bin", dir);
    snprintf(bin_m2, sizeof(bin_m2), "%s/test_p4_hot_mis_ps.bin", dir);
    tier_arena_config_t cfg_m = cfg;
    cfg_m.backing_path = bin_m1; cfg_m.num_pages = 64; cfg_m.dram_budget_pages = 32; cfg_m.unlink_on_close = 1;
    tier_arena_t *am = NULL;
    CHECK(tier_arena_create(&cfg_m, &am) == 0 && am != NULL, "mis_np create");
    CHECK(tier_arena_warm_from_hotset(am, hot_path, &warmed) == -EBADMSG && warmed == 0, "mismatched total_pages accepted");
    CHECK(tier_arena_destroy_checked(am) == 0, "mis_np destroy");

    cfg_m.backing_path = bin_m2; cfg_m.num_pages = np; cfg_m.page_size = 32768; cfg_m.dram_budget_pages = 32;
    CHECK(tier_arena_create(&cfg_m, &am) == 0 && am != NULL, "mis_ps create");
    CHECK(tier_arena_warm_from_hotset(am, hot_path, &warmed) == -EBADMSG && warmed == 0, "mismatched page_size accepted");
    CHECK(tier_arena_destroy_checked(am) == 0, "mis_ps destroy");

    free(raw);
    CHECK(!dir_has_tmp_file(dir, "test_p4_hotset"), "P4.2a leftover temp files!");
    CHECK(unlink(bin_path) == 0 && unlink(hot_path) == 0 && unlink(bad_path) == 0 && unlink(sym_path) == 0,
          "P4.2a cleanup failed");
    printf("  [PASS] test_p4_hotset_save_warm_and_corruption_guards (24/24 warmed -> 0 demand faults; trunc/CRC/geom/symlink/missing all rejected cleanly)\n");
}

static void test_p4_multishard_dynamic_budget_lending(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_p4_lending_k4.bin", dir);
    const size_t ps = 65536;
    const uint64_t np = 256;  /* 16 MiB across K=4 -> 64 pages/shard ([0..63],[64..127],[128..191],[192..255]) */
    const uint64_t bud = 64;  /* 25% DRAM = 64 pages total (16/shard base, floor 4/shard) */
    const size_t wpp = ps / sizeof(uint64_t);
    const uint64_t seed = 0x42B0C0DEULL;

    tier_arena_config_t cfg = {
        .backing_path = path, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .init_pattern_seed = seed, .materialize_pattern = 1, .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE, .num_shards = 4,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "P4.2b create K=4 failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);

    /* Phase A: 32 hot pages concentrated in Shard 0 [0..31]; Shards 1..3 completely idle.
     * Static partition (16/shard) suffers 100% miss rate = 32 misses/pass = 128 misses over 4 passes. */
    for (int pass = 0; pass < 10; pass++) {
        for (uint64_t p = 0; p < 32; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp && base[p * wpp + wpp - 1] == ~exp, "P4.2b S0 warm verify p=%" PRIu64, p);
        }
        usleep(3000); /* Allow >= 2 ms rebalance window to trigger */
    }
    tier_arena_stats_t st_warm0;
    tier_arena_get_stats(a, &st_warm0);
    CHECK(st_warm0.peak_resident_pages <= bud && st_warm0.rebalance_transfers > 0 && st_warm0.io_errors == 0,
          "P4.2b S0 warm bad stats: peak=%" PRIu64 "/%" PRIu64 " xfer=%" PRIu64 " err=%" PRIu64,
          st_warm0.peak_resident_pages, bud, st_warm0.rebalance_transfers, st_warm0.io_errors);

    tier_arena_reset_stats(a);
    const uint64_t static_4pass_misses = 4u * 32u; /* 128 misses under static 16-page partition */
    for (int pass = 0; pass < 4; pass++) {
        for (uint64_t p = 0; p < 32; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp, "P4.2b S0 steady verify p=%" PRIu64, p);
        }
    }
    tier_arena_stats_t st_s0;
    tier_arena_get_stats(a, &st_s0);
    CHECK(st_s0.peak_resident_pages <= bud && st_s0.io_errors == 0,
          "P4.2b S0 steady breach: peak=%" PRIu64 "/%" PRIu64 " err=%" PRIu64,
          st_s0.peak_resident_pages, bud, st_s0.io_errors);
    CHECK(st_s0.demand_missing_faults < static_4pass_misses / 4u,
          "P4.2b S0 miss reduction insufficient: got %" PRIu64 " misses vs static %" PRIu64 " (need <25%%)",
          st_s0.demand_missing_faults, static_4pass_misses);

    /* Phase B: Shift 32-page hot set completely to Shard 2 [128..159] (Shard 0 now idle!). */
    for (int pass = 0; pass < 10; pass++) {
        for (uint64_t p = 128; p < 160; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp && base[p * wpp + wpp - 1] == ~exp, "P4.2b S2 warm verify p=%" PRIu64, p);
        }
        usleep(3000);
    }
    tier_arena_stats_t st_warm2;
    tier_arena_get_stats(a, &st_warm2);
    CHECK(st_warm2.peak_resident_pages <= bud && st_warm2.rebalance_transfers > 0 && st_warm2.io_errors == 0,
          "P4.2b S2 shift bad stats: peak=%" PRIu64 "/%" PRIu64 " xfer=%" PRIu64 " err=%" PRIu64,
          st_warm2.peak_resident_pages, bud, st_warm2.rebalance_transfers, st_warm2.io_errors);

    tier_arena_reset_stats(a);
    for (int pass = 0; pass < 4; pass++) {
        for (uint64_t p = 128; p < 160; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp, "P4.2b S2 steady verify p=%" PRIu64, p);
        }
    }
    tier_arena_stats_t st_s2;
    tier_arena_get_stats(a, &st_s2);
    CHECK(st_s2.peak_resident_pages <= bud && st_s2.io_errors == 0,
          "P4.2b S2 steady breach: peak=%" PRIu64 "/%" PRIu64 " err=%" PRIu64,
          st_s2.peak_resident_pages, bud, st_s2.io_errors);
    CHECK(st_s2.demand_missing_faults < static_4pass_misses / 4u,
          "P4.2b S2 shift miss reduction insufficient: got %" PRIu64 " misses vs static %" PRIu64 " (need <25%%)",
          st_s2.demand_missing_faults, static_4pass_misses);

    /* Confirm Shard 0 still serves >= floor (4 pages) cleanly without starvation. */
    for (uint64_t p = 0; p < 4; p++) {
        uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "P4.2b S0 floor check p=%" PRIu64, p);
    }
    tier_arena_stats_t st_end;
    tier_arena_get_stats(a, &st_end);
    CHECK(st_end.peak_resident_pages <= bud && st_end.io_errors == 0,
          "P4.2b final stats breach: peak=%" PRIu64 "/%" PRIu64 " err=%" PRIu64,
          st_end.peak_resident_pages, bud, st_end.io_errors);

    CHECK(tier_arena_destroy_checked(a) == 0, "P4.2b destroy failed");
    printf("  [PASS] test_p4_multishard_dynamic_budget_lending (K=4 bud=64: S0 steady misses=%" PRIu64
           "/%" PRIu64 ", S2 shifted misses=%" PRIu64 "/%" PRIu64 ", xfer_s0=%" PRIu64
           ", xfer_s2=%" PRIu64 ", peak<=%" PRIu64 ")\n",
           st_s0.demand_missing_faults, static_4pass_misses,
           st_s2.demand_missing_faults, static_4pass_misses,
           st_warm0.rebalance_transfers, st_warm2.rebalance_transfers, bud);
}

#ifdef MEMTIER_DEBUG_INVARIANTS
extern void tier_arena_debug_close_shard_batches(tier_arena_t *a, uint32_t shard_id);
extern void tier_arena_debug_set_shutting_down(tier_arena_t *a, int v);
#endif

static uint64_t read_le64_buf(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i] << (i * 8));
    return v;
}

static void test_p4_k4_skewed_warm_and_hotset_roundtrip(const char *dir) {
    char bin_a[512], bin_b[512], hot_b[512];
    snprintf(bin_a, sizeof(bin_a), "%s/test_p4_f2a_skew.bin", dir);
    snprintf(bin_b, sizeof(bin_b), "%s/test_p4_f2b_lending.bin", dir);
    snprintf(hot_b, sizeof(hot_b), "%s/test_p4_f2b_lending.hot", dir);
    unlink(bin_a); unlink(bin_b); unlink(hot_b);

    const size_t ps = 65536;
    const uint64_t np = 256; /* K=4 -> 64 pages/shard: [0..63], [64..127], [128..191], [192..255] */
    const uint64_t bud = 64; /* 16/shard base, 4/shard floor -> shard 0 max borrowable = 52 */
    const size_t wpp = ps / sizeof(uint64_t);
    const uint64_t seed = 0xF2A42B01ULL;

    /* F-2a: K=4 skewed warm_pages (32 pages in shard 0, then 60 pages descending > 52 max borrowable). */
    tier_arena_config_t cfg_a = {
        .backing_path = bin_a, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .init_pattern_seed = seed, .materialize_pattern = 1, .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE, .num_shards = 4,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg_a, &a) == 0 && a != NULL, "F-2a create K=4 failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);

    uint64_t s0_32[32];
    for (size_t i = 0; i < 32; i++) s0_32[i] = (uint64_t)i;
    tier_arena_reset_stats(a);
    CHECK(tier_arena_warm_pages(a, s0_32, 32) == 0, "F-2a warm_pages(0..31) failed");

    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.evictions_clean == 0 && st.current_resident_pages == 32u &&
          st.peak_resident_pages <= bud && st.rebalance_transfers > 0 && st.io_errors == 0,
          "F-2a 32-page skewed warm failed: ec=%" PRIu64 " res=%" PRIu64 " pk=%" PRIu64
          " xfer=%" PRIu64 " err=%" PRIu64,
          st.evictions_clean, st.current_resident_pages, st.peak_resident_pages,
          st.rebalance_transfers, st.io_errors);
    for (uint64_t p = 0; p < 32; p++) {
        uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp && base[p * wpp + wpp - 1] == ~exp, "F-2a data mismatch p=%" PRIu64, p);
    }
    tier_arena_get_stats(a, &st);
    CHECK(st.demand_missing_faults == 0 && st.evictions_clean == 0 && st.io_errors == 0,
          "F-2a 32-page touch suffered demand faults: dem=%" PRIu64 " ec=%" PRIu64,
          st.demand_missing_faults, st.evictions_clean);

    /* Now warm 60 pages in DESCENDING hot-to-cold order ({59..0}) exceeding shard 0 max borrowable (52).
     * Hottest 52 pages ({59..8}) MUST stay resident with 0 evictions and 0 demand faults! */
    CHECK(tier_arena_evict_all(a) == 0, "F-2a evict_all failed");
    tier_arena_reset_stats(a);
    uint64_t desc60[60];
    for (size_t i = 0; i < 60; i++) desc60[i] = (uint64_t)(59u - i);
    CHECK(tier_arena_warm_pages(a, desc60, 60) == 0, "F-2a warm_pages(desc60) failed");

    tier_arena_get_stats(a, &st);
    CHECK(st.evictions_clean == 0 && st.current_resident_pages == 52u &&
          st.peak_resident_pages <= bud && st.io_errors == 0,
          "F-2a 60->52 cap failed: ec=%" PRIu64 " res=%" PRIu64 " pk=%" PRIu64 " err=%" PRIu64,
          st.evictions_clean, st.current_resident_pages, st.peak_resident_pages, st.io_errors);
    for (size_t i = 0; i < 52; i++) {
        uint64_t p = desc60[i]; /* 59 down to 8 */
        uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp && base[p * wpp + wpp - 1] == ~exp, "F-2a desc52 data p=%" PRIu64, p);
    }
    tier_arena_get_stats(a, &st);
    CHECK(st.demand_missing_faults == 0 && st.evictions_clean == 0 && st.io_errors == 0,
          "F-2a desc52 touch suffered faults: dem=%" PRIu64 " ec=%" PRIu64,
          st.demand_missing_faults, st.evictions_clean);

    /* Re-warming desc60 while top 52 are ALREADY resident must NOT let cold tail {7..0} evict {59..8}! */
    CHECK(tier_arena_warm_pages(a, desc60, 60) == 0, "F-2a re-warm desc60 failed");
    tier_arena_get_stats(a, &st);
    CHECK(st.evictions_clean == 0 && st.current_resident_pages == 52u && st.io_errors == 0,
          "F-2a re-warm evicted resident hot pages: ec=%" PRIu64 " res=%" PRIu64,
          st.evictions_clean, st.current_resident_pages);
    for (size_t i = 0; i < 52; i++) {
        uint64_t p = desc60[i];
        uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(base[p * wpp] == exp, "F-2a re-warm verify p=%" PRIu64, p);
    }
    tier_arena_get_stats(a, &st);
    CHECK(st.demand_missing_faults == 0 && st.io_errors == 0,
          "F-2a re-warm touch suffered faults: dem=%" PRIu64, st.demand_missing_faults);
    CHECK(tier_arena_destroy_checked(a) == 0, "F-2a destroy failed");

    /* F-2b: Real P4.2b dynamic lending (>32 pages in shard 0) -> save_hotset -> reopen -> warm_from_hotset! */
    tier_arena_config_t cfg_b = {
        .backing_path = bin_b, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .unlink_on_close = 0, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 4,
    };
    tier_arena_t *a1 = NULL;
    CHECK(tier_arena_create(&cfg_b, &a1) == 0 && a1 != NULL, "F-2b create a1 failed");
    uint64_t *b1 = (uint64_t *)tier_arena_base(a1);
    for (uint64_t p = 0; p < np; p++) fill_compressible_page(b1 + p * wpp, wpp, p, 99 + p);
    CHECK(tier_arena_evict_all(a1) == 0, "F-2b init evict_all failed");

    /* Drive real dynamic lending so shard 0 holds > 32 resident pages (exceeds 2x base 16!). */
    tier_arena_stats_t st1;
    for (int pass = 0; pass < 16; pass++) {
        for (uint64_t p = 0; p < 44; p++) {
            CHECK(verify_compressible_page(b1 + p * wpp, wpp, p, 99 + p), "F-2b a1 read p=%" PRIu64, p);
        }
        usleep(3000);
        tier_arena_get_stats(a1, &st1);
        if (st1.current_resident_pages >= 40u && st1.rebalance_transfers > 0) break;
    }
    tier_arena_get_stats(a1, &st1);
    CHECK(st1.current_resident_pages > 32u && st1.rebalance_transfers > 0 &&
          st1.peak_resident_pages <= bud && st1.io_errors == 0,
          "F-2b dynamic lending did not exceed 32 pages: res=%" PRIu64 " xfer=%" PRIu64 " pk=%" PRIu64,
          st1.current_resident_pages, st1.rebalance_transfers, st1.peak_resident_pages);
    size_t saved_cnt = (size_t)st1.current_resident_pages;
    CHECK(tier_arena_save_hotset(a1, hot_b) == 0, "F-2b save_hotset failed");

    /* Read saved hotset pages directly from the persisted file to verify exact order & count. */
    FILE *fp = fopen(hot_b, "rb");
    CHECK(fp != NULL, "F-2b open hot_b failed");
    uint8_t hdr[40];
    CHECK(fread(hdr, 1, sizeof(hdr), fp) == sizeof(hdr), "F-2b read hdr");
    uint64_t file_cnt = read_le64_buf(hdr + 32);
    CHECK(file_cnt == (uint64_t)saved_cnt && file_cnt > 32u,
          "F-2b saved count mismatch: file=%" PRIu64 " live=%zu", file_cnt, saved_cnt);
    uint64_t *saved_pages = malloc((size_t)file_cnt * sizeof(uint64_t));
    CHECK(saved_pages != NULL, "F-2b malloc saved_pages");
    for (size_t i = 0; i < (size_t)file_cnt; i++) {
        uint8_t buf8[8];
        CHECK(fread(buf8, 1, 8, fp) == 8, "F-2b read page %zu", i);
        saved_pages[i] = read_le64_buf(buf8);
    }
    fclose(fp);
    CHECK(tier_arena_destroy_checked(a1) == 0, "F-2b destroy a1 failed");

    /* Reopen fresh K=4 arena (16/shard base initially), warm from hotset -> 0 evictions, 0 demand faults! */
    tier_arena_t *a2 = NULL;
    CHECK(tier_arena_create(&cfg_b, &a2) == 0 && a2 != NULL, "F-2b reopen a2 failed");
    tier_arena_reset_stats(a2);
    size_t warmed = 0;
    CHECK(tier_arena_warm_from_hotset(a2, hot_b, &warmed) == 0 && warmed == saved_cnt,
          "F-2b warm_from_hotset mismatch: warmed=%zu expected=%zu", warmed, saved_cnt);

    tier_arena_stats_t st2;
    tier_arena_get_stats(a2, &st2);
    CHECK(st2.evictions_clean == 0 && st2.current_resident_pages >= warmed &&
          st2.peak_resident_pages <= bud && st2.demand_missing_faults == 0 && st2.io_errors == 0,
          "F-2b post-warm stats bad: ec=%" PRIu64 " res=%" PRIu64 " warmed=%zu pk=%" PRIu64 " dem=%" PRIu64,
          st2.evictions_clean, st2.current_resident_pages, warmed, st2.peak_resident_pages, st2.demand_missing_faults);

    uint64_t *b2 = (uint64_t *)tier_arena_base(a2);
    for (size_t i = 0; i < (size_t)file_cnt; i++) {
        uint64_t p = saved_pages[i];
        CHECK(verify_compressible_page(b2 + p * wpp, wpp, p, 99 + p), "F-2b a2 data mismatch p=%" PRIu64, p);
    }
    tier_arena_get_stats(a2, &st2);
    CHECK(st2.demand_missing_faults == 0 && st2.evictions_clean == 0 && st2.io_errors == 0,
          "F-2b REGRESSION: reading %zu warmed pages suffered %" PRIu64 " demand faults (ec=%" PRIu64 ")",
          saved_cnt, st2.demand_missing_faults, st2.evictions_clean);

    free(saved_pages);
    CHECK(tier_arena_destroy_checked(a2) == 0, "F-2b destroy a2 failed");
    CHECK(unlink(bin_b) == 0 && unlink(hot_b) == 0, "F-2b cleanup failed");
    printf("  [PASS] test_p4_k4_skewed_warm_and_hotset_roundtrip (F-2a: 32/32 & 52/60 desc -> 0 evict/0 faults; F-2b: P4.2b %zu/%zu round-trip -> 0 evict/0 faults)\n",
           saved_cnt, saved_cnt);
}

static void test_p4_hotset_fifo_at_guards_and_cancel(const char *dir) {
    char bin_path[512], fifo_path[512], sub_abs[512];
    snprintf(bin_path, sizeof(bin_path), "%s/test_p4_guards.bin", dir);
    snprintf(fifo_path, sizeof(fifo_path), "%s/test_p4_f6.fifo", dir);
    snprintf(sub_abs, sizeof(sub_abs), "%s/p4_f7_sub", dir);
    unlink(bin_path); unlink(fifo_path);

    const size_t ps = 65536;
    const uint64_t np = 128;
    const uint64_t bud = 32;
    const uint64_t seed = 0xF6F7F901ULL;

    tier_arena_config_t cfg = {
        .backing_path = bin_path, .num_pages = np, .page_size = ps, .dram_budget_pages = bud,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
        .init_pattern_seed = seed, .materialize_pattern = 1, .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE, .num_shards = 2,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "F-6/7/9 create failed");

    /* Warm a few pages so saved hotset is non-empty. */
    uint64_t init4[4] = {0, 1, 64, 65};
    CHECK(tier_arena_warm_pages(a, init4, 4) == 0, "F-6/7/9 init warm failed");

    /* F-6: FIFO with no writer MUST NOT block and MUST return -EINVAL immediately! */
    CHECK(mkfifo(fifo_path, 0600) == 0, "F-6 mkfifo failed");
    size_t warmed = 777;
    CHECK(tier_arena_warm_from_hotset(a, fifo_path, &warmed) == -EINVAL && warmed == 0,
          "F-6 FIFO warm_from_hotset expected -EINVAL, warmed=%zu", warmed);
    CHECK(unlink(fifo_path) == 0, "F-6 unlink fifo failed");

    /* F-7: *at()-anchored relative save, '.', '..', trailing-slash rejection (-EINVAL), and symlink (-ELOOP). */
    CHECK(tier_arena_save_hotset(a, "") == -EINVAL, "F-7 empty path accepted");
    CHECK(tier_arena_save_hotset(a, ".") == -EINVAL, "F-7 '.' accepted");
    CHECK(tier_arena_save_hotset(a, "..") == -EINVAL, "F-7 '..' accepted");
    CHECK(tier_arena_save_hotset(a, "/") == -EINVAL, "F-7 '/' accepted");

    char bad_trail[600], bad_dot[600], bad_dotdot[600];
    snprintf(bad_trail, sizeof(bad_trail), "%s/", dir);
    snprintf(bad_dot, sizeof(bad_dot), "%s/.", dir);
    snprintf(bad_dotdot, sizeof(bad_dotdot), "%s/..", dir);
    CHECK(tier_arena_save_hotset(a, bad_trail) == -EINVAL, "F-7 trailing slash accepted");
    CHECK(tier_arena_save_hotset(a, bad_dot) == -EINVAL, "F-7 '/.' accepted");
    CHECK(tier_arena_save_hotset(a, bad_dotdot) == -EINVAL, "F-7 '/..' accepted");
    CHECK(tier_arena_save_hotset(a, dir) == -EISDIR, "F-7 existing dir did not return -EISDIR");

    CHECK(mkdir(sub_abs, 0755) == 0 || errno == EEXIST, "F-7 mkdir subdir failed");
    int orig_cwd_fd = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    CHECK(orig_cwd_fd >= 0, "F-7 open orig cwd failed");
    CHECK(chdir(dir) == 0, "F-7 chdir(dir) failed");

    CHECK(tier_arena_save_hotset(a, "p4_f7_sub/") == -EINVAL, "F-7 rel trailing slash accepted");
    CHECK(tier_arena_save_hotset(a, "p4_f7_sub/.") == -EINVAL, "F-7 rel '/.' accepted");
    CHECK(tier_arena_save_hotset(a, "p4_f7_sub/..") == -EINVAL, "F-7 rel '/..' accepted");
    CHECK(tier_arena_save_hotset(a, "p4_f7_sub/hot.nvf") == 0, "F-7 relative save_hotset failed");
    CHECK(!dir_has_tmp_file("p4_f7_sub", "hot.nvf"), "F-7 leftover temp file in relative subdir");

    CHECK(symlink("hot.nvf", "p4_f7_sub/sym.nvf") == 0, "F-7 create rel symlink failed");
    CHECK(tier_arena_save_hotset(a, "p4_f7_sub/sym.nvf") == -ELOOP, "F-7 rel symlink accepted");
    struct stat lsb;
    CHECK(lstat("p4_f7_sub/sym.nvf", &lsb) == 0 && S_ISLNK(lsb.st_mode), "F-7 rel symlink clobbered");

    CHECK(tier_arena_evict_all(a) == 0, "F-7 evict_all failed");
    warmed = 0;
    CHECK(tier_arena_warm_from_hotset(a, "p4_f7_sub/hot.nvf", &warmed) == 0 && warmed == 4u,
          "F-7 rel warm_from_hotset failed: warmed=%zu", warmed);

    CHECK(unlink("p4_f7_sub/sym.nvf") == 0 && unlink("p4_f7_sub/hot.nvf") == 0 && rmdir("p4_f7_sub") == 0,
          "F-7 relative cleanup failed");
    CHECK(fchdir(orig_cwd_fd) == 0, "F-7 restore cwd failed");
    close(orig_cwd_fd);

    /* F-9: Fire-and-forget & handle -ECANCELED propagation on closed shard(s) and shutting_down arena. */
#ifdef MEMTIER_DEBUG_INVARIANTS
    uint64_t cross4[4] = {2, 3, 66, 67};
    tier_prefetch_batch_t *b = NULL;

    /* Partial shard close (shard 1 closed, shard 0 open). */
    tier_arena_debug_close_shard_batches(a, 1u);
    CHECK(tier_arena_prefetch_batch(a, cross4, 4, NULL) == -ECANCELED,
          "F-9 fire-and-forget on partial closed shard did not return -ECANCELED");
    CHECK(tier_arena_prefetch_batch(a, cross4, 4, &b) == 0 && b != NULL,
          "F-9 handle submit on partial closed shard failed");
    CHECK(tier_arena_wait_batch(a, b, 5000000000ULL) == -ECANCELED,
          "F-9 handle wait on partial closed shard expected -ECANCELED");
    tier_arena_release_batch(a, b);

    /* All shards closed. */
    tier_arena_debug_close_shard_batches(a, 0u);
    CHECK(tier_arena_prefetch_batch(a, cross4, 4, NULL) == -ECANCELED,
          "F-9 fire-and-forget on all-closed shards expected -ECANCELED");
    b = NULL;
    CHECK(tier_arena_prefetch_batch(a, cross4, 4, &b) == 0 && b != NULL,
          "F-9 handle submit on all-closed shards failed");
    CHECK(tier_arena_poll_batch(a, b) == -ECANCELED && tier_arena_wait_batch(a, b, 0) == -ECANCELED,
          "F-9 all-closed poll/wait expected -ECANCELED");
    tier_arena_release_batch(a, b);

    /* Upfront shutting_down flag. */
    tier_arena_debug_set_shutting_down(a, 1);
    CHECK(tier_arena_prefetch_batch(a, cross4, 4, NULL) == -ECANCELED,
          "F-9 fire-and-forget on shutting_down expected -ECANCELED");
    CHECK(tier_arena_prefetch_batch(a, NULL, 0, NULL) == -ECANCELED,
          "F-9 count=0 on shutting_down expected -ECANCELED");
    b = (tier_prefetch_batch_t *)(uintptr_t)0xdeadbeefULL;
    CHECK(tier_arena_prefetch_batch(a, cross4, 4, &b) == -ECANCELED && b == NULL,
          "F-9 handle on shutting_down expected -ECANCELED + NULL");
    CHECK(tier_arena_warm_pages(a, cross4, 4) == -ECANCELED,
          "F-9 warm_pages on shutting_down expected -ECANCELED");
#endif

    CHECK(tier_arena_destroy_checked(a) == 0, "F-6/7/9 destroy failed");
    printf("  [PASS] test_p4_hotset_fifo_at_guards_and_cancel (F-6 FIFO -EINVAL, F-7 *at rel/dot/slash/symlink, F-9 -ECANCELED)\n");
}

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
static size_t read_self_rss_kib(void) {
    FILE *fp = fopen("/proc/self/statm", "r");
    if (!fp) return 0;
    unsigned long sz = 0, rss = 0;
    int n = fscanf(fp, "%lu %lu", &sz, &rss);
    fclose(fp);
    if (n != 2) return 0;
    long pgsz = sysconf(_SC_PAGESIZE);
    return (size_t)rss * (size_t)(pgsz > 0 ? pgsz : 4096) / 1024u;
}
#endif

typedef struct {
    tier_arena_t *a;
    uint64_t pages[16];
    int rc;
} overlap_warm_arg_t;

static void *overlap_warm_worker(void *varg) {
    overlap_warm_arg_t *arg = (overlap_warm_arg_t *)varg;
    arg->rc = 0;
    for (int it = 0; it < 4; it++) {
        int rc = tier_arena_warm_pages(arg->a, arg->pages, 16);
        if (rc != 0) { arg->rc = rc; break; }
    }
    return NULL;
}

static void test_p4_warm_order_protection_and_tiny_rss(const char *dir) {
    const size_t ps = 65536;
    const size_t wpp = ps / sizeof(uint64_t);

    /* 1A (MOVE & COPY): warm_pages preserves hot-to-cold order in LRU queues and save_hotset,
     * keeping hottest pages protected on next eviction and top-K warm into a smaller budget. */
    const tier_engine_mode_t modes[2] = {TIER_ENGINE_MOVE, TIER_ENGINE_COPY};
    const char *mnames[2] = {"move", "copy"};
    for (int mi = 0; mi < 2; mi++) {
        char bin_p[512], hot_p[512], bin_sm[512];
        snprintf(bin_p, sizeof(bin_p), "%s/test_1a_%s.bin", dir, mnames[mi]);
        snprintf(hot_p, sizeof(hot_p), "%s/test_1a_%s.hot", dir, mnames[mi]);
        snprintf(bin_sm, sizeof(bin_sm), "%s/test_1a_%s_sm.bin", dir, mnames[mi]);
        unlink(bin_p); unlink(hot_p); unlink(bin_sm);

        const uint64_t seed = 0x1A550000ULL + (uint64_t)mi;
        tier_arena_config_t cfg = {
            .backing_path = bin_p, .num_pages = 64, .page_size = ps, .dram_budget_pages = 16,
            .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 64,
            .init_pattern_seed = seed, .materialize_pattern = 1, .unlink_on_close = 1,
            .engine_mode = modes[mi], .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "1A(%s) create failed", mnames[mi]);

        uint64_t hot16[16];
        for (size_t i = 0; i < 16; i++) hot16[i] = (uint64_t)i;
        CHECK(tier_arena_warm_pages(a, hot16, 16) == 0, "1A(%s) warm_pages failed", mnames[mi]);
        CHECK(tier_arena_save_hotset(a, hot_p) == 0, "1A(%s) save_hotset failed", mnames[mi]);

        FILE *fp = fopen(hot_p, "rb");
        CHECK(fp != NULL, "1A(%s) open hotset failed", mnames[mi]);
        uint8_t hdr[40];
        CHECK(fread(hdr, 1, sizeof(hdr), fp) == sizeof(hdr), "1A(%s) read hdr", mnames[mi]);
        CHECK(read_le64_buf(hdr + 32) == 16u, "1A(%s) saved count != 16", mnames[mi]);
        for (size_t i = 0; i < 16; i++) {
            uint8_t b8[8];
            CHECK(fread(b8, 1, 8, fp) == 8, "1A(%s) read idx %zu", mnames[mi], i);
            uint64_t got = read_le64_buf(b8);
            CHECK(got == (uint64_t)i, "1A(%s) hot-to-cold inverted at [%zu]: got=%" PRIu64 " exp=%zu",
                  mnames[mi], i, got, i);
        }
        fclose(fp);

        /* Fault 1 cold page (32) -> coldest page 15 must be evicted, hottest 0..7 must stay hit! */
        uint64_t *base = (uint64_t *)tier_arena_base(a);
        volatile uint64_t sink = base[32u * wpp];
        tier_arena_stats_t s0, s1, s2;
        tier_arena_get_stats(a, &s0);
        for (uint64_t p = 0; p < 8; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp, "1A(%s) hot page %" PRIu64 " mismatch", mnames[mi], p);
        }
        tier_arena_get_stats(a, &s1);
        CHECK(s1.demand_missing_faults == s0.demand_missing_faults,
              "1A(%s) hottest pages [0..7] evicted on 1 miss: faults=%" PRIu64,
              mnames[mi], s1.demand_missing_faults - s0.demand_missing_faults);
        sink ^= base[15u * wpp];
        (void)sink;
        tier_arena_get_stats(a, &s2);
        CHECK(s2.demand_missing_faults == s1.demand_missing_faults + 1u,
              "vacuous 1A(%s): coldest page 15 was not evicted first", mnames[mi]);

        /* Non-monotonic permutation warm in MOVE verifies exact arbitrary hot-to-cold order. */
        if (modes[mi] == TIER_ENGINE_MOVE) {
            const uint64_t perm[16] = {10, 3, 14, 1, 7, 15, 0, 12, 5, 9, 2, 13, 6, 11, 4, 8};
            CHECK(tier_arena_warm_pages(a, perm, 16) == 0, "1A(move) perm warm failed");
            char hot_perm[512];
            snprintf(hot_perm, sizeof(hot_perm), "%s/test_1a_perm.hot", dir);
            unlink(hot_perm);
            CHECK(tier_arena_save_hotset(a, hot_perm) == 0, "1A(move) perm save_hotset failed");
            FILE *fpp = fopen(hot_perm, "rb");
            CHECK(fpp != NULL && fread(hdr, 1, sizeof(hdr), fpp) == sizeof(hdr) &&
                  read_le64_buf(hdr + 32) == 16u, "1A(move) perm read hdr");
            for (size_t i = 0; i < 16; i++) {
                uint8_t b8[8];
                CHECK(fread(b8, 1, 8, fpp) == 8 && read_le64_buf(b8) == perm[i],
                      "1A(move) perm order mismatch at %zu", i);
            }
            fclose(fpp);
            CHECK(unlink(hot_perm) == 0, "1A(move) perm unlink failed");
        }

        /* Reopen 8-page budget arena and warm from hot_p -> top-8 hottest [0..7] suffer 0 misses! */
        tier_arena_config_t cfg_sm = cfg;
        cfg_sm.backing_path = bin_sm;
        cfg_sm.dram_budget_pages = 8;
        tier_arena_t *asmall = NULL;
        CHECK(tier_arena_create(&cfg_sm, &asmall) == 0 && asmall != NULL, "1A(%s) sm create failed", mnames[mi]);
        size_t sm_warmed = 0;
        CHECK(tier_arena_warm_from_hotset(asmall, hot_p, &sm_warmed) == 0 && sm_warmed == 8u,
              "1A(%s) sm warm_from_hotset failed: warmed=%zu", mnames[mi], sm_warmed);
        tier_arena_get_stats(asmall, &s0);
        uint64_t *bs = (uint64_t *)tier_arena_base(asmall);
        for (uint64_t p = 0; p < 8; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(bs[p * wpp] == exp, "1A(%s) sm data mismatch p=%" PRIu64, mnames[mi], p);
        }
        tier_arena_get_stats(asmall, &s1);
        CHECK(s1.demand_missing_faults == s0.demand_missing_faults && s1.io_errors == 0,
              "1A(%s) sm top-8 hottest missed: faults=%" PRIu64,
              mnames[mi], s1.demand_missing_faults - s0.demand_missing_faults);

        CHECK(tier_arena_destroy_checked(asmall) == 0, "1A(%s) sm destroy failed", mnames[mi]);
        CHECK(tier_arena_destroy_checked(a) == 0, "1A(%s) destroy failed", mnames[mi]);
        CHECK(unlink(hot_p) == 0, "1A(%s) unlink hot failed", mnames[mi]);
    }

    /* 1B (COPY): multi-window warm (120 pages > read_slot_cap - 2 = 94) into a 120-page budget
     * filled with stale dirty pages [130..249] -> 0 self-evictions and 0 demand misses after warm. */
    {
        char bin_p[512], aux_p[512], hot_p[512];
        snprintf(bin_p, sizeof(bin_p), "%s/test_1b_copy.bin", dir);
        snprintf(aux_p, sizeof(aux_p), "%s/test_1b_aux.bin", dir);
        snprintf(hot_p, sizeof(hot_p), "%s/test_1b_120.hot", dir);
        unlink(bin_p); unlink(aux_p); unlink(hot_p);

        const uint64_t seed = 0x1B55AAULL;
        tier_arena_config_t cfg_aux = {
            .backing_path = aux_p, .num_pages = 256, .page_size = ps, .dram_budget_pages = 120,
            .policy = PRED_POLICY_NONE, .io_queue_depth = 64, .materialize_pattern = 1,
            .init_pattern_seed = seed, .unlink_on_close = 1, .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
        };
        tier_arena_t *aux = NULL;
        CHECK(tier_arena_create(&cfg_aux, &aux) == 0 && aux != NULL, "1B aux create failed");
        uint64_t *baux = (uint64_t *)tier_arena_base(aux);
        volatile uint64_t sink = 0;
        for (int p = 119; p >= 0; p--) sink ^= baux[(size_t)p * wpp];
        CHECK(tier_arena_save_hotset(aux, hot_p) == 0, "1B aux save_hotset failed");
        CHECK(tier_arena_destroy_checked(aux) == 0, "1B aux destroy failed");

        tier_arena_config_t cfg = cfg_aux;
        cfg.backing_path = bin_p;
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "1B create failed");
        uint64_t *base = (uint64_t *)tier_arena_base(a);
        for (uint64_t p = 130; p < 250; p++) base[p * wpp] = 0xDEAD0000ULL + p;

        size_t warmed = 0;
        CHECK(tier_arena_warm_from_hotset(a, hot_p, &warmed) == 0 && warmed == 120u,
              "1B warm_from_hotset failed: warmed=%zu", warmed);
        tier_arena_stats_t s0, s1;
        tier_arena_get_stats(a, &s0);
        for (uint64_t p = 0; p < 120; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp, "1B warmed page %" PRIu64 " mismatch", p);
        }
        (void)sink;
        tier_arena_get_stats(a, &s1);
        CHECK(s1.demand_missing_faults == s0.demand_missing_faults &&
              s1.peak_resident_pages <= 120u && s1.io_errors == 0,
              "1B COPY self-evicted warmed pages: misses=%" PRIu64 " peak=%" PRIu64 " err=%" PRIu64,
              s1.demand_missing_faults - s0.demand_missing_faults, s1.peak_resident_pages, s1.io_errors);
        CHECK(tier_arena_destroy_checked(a) == 0, "1B destroy failed");
        CHECK(unlink(hot_p) == 0, "1B unlink hot failed");
    }

    /* 1C (MOVE & COPY): warming 26 already-resident dirty hot pages [200..225] + 94 cold pages [0..93]
     * into a 120-page budget holding [200..225] + [100..193] must evict ONLY [100..193] (0 dirty evicts,
     * 0 SSD writes, exact 94 SSD reads, 0 post-warm demand misses). */
    for (int mi = 0; mi < 2; mi++) {
        char bin_p[512], hot_p[512];
        snprintf(bin_p, sizeof(bin_p), "%s/test_1c_%s.bin", dir, mnames[mi]);
        snprintf(hot_p, sizeof(hot_p), "%s/test_1c_%s.hot", dir, mnames[mi]);
        unlink(bin_p); unlink(hot_p);

        const uint64_t seed = 0x1C7788ULL + (uint64_t)mi;
        tier_arena_config_t cfg = {
            .backing_path = bin_p, .num_pages = 256, .page_size = ps, .dram_budget_pages = 120,
            .policy = PRED_POLICY_NONE, .io_queue_depth = 64, .materialize_pattern = 1,
            .init_pattern_seed = seed, .unlink_on_close = 1, .engine_mode = modes[mi],
            .num_shards = 1, .l15_budget_pct = 0,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "1C(%s) create failed", mnames[mi]);
        uint64_t *base = (uint64_t *)tier_arena_base(a);
        volatile uint64_t sink = 0;
        for (uint64_t p = 200; p < 226; p++) base[p * wpp] = 0xCAFE0000ULL + p;
        for (uint64_t p = 100; p < 194; p++) sink ^= base[p * wpp];
        (void)sink;

        tier_arena_reset_stats(a);
        tier_arena_stats_t sb, sa, sc;
        tier_arena_get_stats(a, &sb);

        uint64_t target120[120];
        size_t k = 0;
        for (uint64_t p = 200; p < 226; p++) target120[k++] = p;
        for (uint64_t p = 0; p < 94; p++) target120[k++] = p;
        CHECK(tier_arena_warm_pages(a, target120, 120) == 0, "1C(%s) warm_pages failed", mnames[mi]);
        tier_arena_get_stats(a, &sa);

        uint64_t ssd_reads = sa.ssd_reads - sb.ssd_reads;
        uint64_t ssd_writes = sa.ssd_writes - sb.ssd_writes;
        uint64_t dirty_evicts = sa.evictions_dirty - sb.evictions_dirty;
        CHECK(ssd_reads == 94u && dirty_evicts == 0u && ssd_writes == 0u && sa.io_errors == 0u,
              "1C(%s) REGRESSION: reads=%" PRIu64 " (exp 94) dirty_ev=%" PRIu64 " wr=%" PRIu64 " err=%" PRIu64,
              mnames[mi], ssd_reads, dirty_evicts, ssd_writes, sa.io_errors);

        for (uint64_t p = 200; p < 226; p++) {
            CHECK(base[p * wpp] == 0xCAFE0000ULL + p, "1C(%s) dirty hot page %" PRIu64 " lost", mnames[mi], p);
        }
        for (uint64_t p = 0; p < 94; p++) {
            uint64_t exp = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
            CHECK(base[p * wpp] == exp, "1C(%s) cold page %" PRIu64 " mismatch", mnames[mi], p);
        }
        tier_arena_get_stats(a, &sc);
        CHECK(sc.demand_missing_faults == sa.demand_missing_faults && sc.peak_resident_pages <= 120u,
              "1C(%s) post-warm verify faulted: misses=%" PRIu64,
              mnames[mi], sc.demand_missing_faults - sa.demand_missing_faults);

        if (modes[mi] == TIER_ENGINE_MOVE) {
            CHECK(tier_arena_save_hotset(a, hot_p) == 0, "1C(move) save_hotset failed");
            FILE *fp = fopen(hot_p, "rb");
            uint8_t hdr[40];
            CHECK(fp != NULL && fread(hdr, 1, sizeof(hdr), fp) == sizeof(hdr) &&
                  read_le64_buf(hdr + 32) == 120u, "1C(move) hotset hdr");
            for (size_t i = 0; i < 26; i++) {
                uint8_t b8[8];
                CHECK(fread(b8, 1, 8, fp) == 8 && read_le64_buf(b8) == 200u + (uint64_t)i,
                      "1C(move) hotset top-26 mismatch at %zu", i);
            }
            fclose(fp);
            CHECK(unlink(hot_p) == 0, "1C(move) unlink hot failed");
        }
        CHECK(tier_arena_destroy_checked(a) == 0, "1C(%s) destroy failed", mnames[mi]);
    }

    /* 1C-overlap (MOVE & COPY): overlapping concurrent warm_pages whose union exceeds dram_budget
     * must never deadlock or leak warm_pin (verified by shard_check_invariants on destroy). */
    for (int mi = 0; mi < 2; mi++) {
        char bin_p[512];
        snprintf(bin_p, sizeof(bin_p), "%s/test_1c_overlap_%s.bin", dir, mnames[mi]);
        unlink(bin_p);
        tier_arena_config_t cfg = {
            .backing_path = bin_p, .num_pages = 64, .page_size = ps, .dram_budget_pages = 16,
            .policy = PRED_POLICY_NONE, .io_queue_depth = 64, .materialize_pattern = 1,
            .init_pattern_seed = 0x5511ULL, .unlink_on_close = 1, .engine_mode = modes[mi], .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "1C-ov(%s) create failed", mnames[mi]);
        overlap_warm_arg_t wa = {.a = a}, wb = {.a = a};
        for (size_t i = 0; i < 16; i++) { wa.pages[i] = i; wb.pages[i] = 16u + i; }
        pthread_t ta, tb;
        CHECK(pthread_create(&ta, NULL, overlap_warm_worker, &wa) == 0 &&
              pthread_create(&tb, NULL, overlap_warm_worker, &wb) == 0, "1C-ov pthread_create");
        CHECK(pthread_join(ta, NULL) == 0 && pthread_join(tb, NULL) == 0, "1C-ov pthread_join");
        CHECK(wa.rc == 0 && wb.rc == 0, "1C-ov(%s) warm error wa=%d wb=%d", mnames[mi], wa.rc, wb.rc);
        tier_arena_stats_t st;
        tier_arena_get_stats(a, &st);
        CHECK(st.io_errors == 0 && st.peak_resident_pages <= 16u,
              "1C-ov(%s) stats bad: err=%" PRIu64 " peak=%" PRIu64, mnames[mi], st.io_errors, st.peak_resident_pages);
        CHECK(tier_arena_destroy_checked(a) == 0, "1C-ov(%s) destroy failed", mnames[mi]);
    }

    /* 1D (M4 tiny-budget metadata RAM scaling): 512 KiB budget with PRED_POLICY_PREDICTIVE
     * keeps predictor metadata compact (<= 128 KiB/shard) and RSS bounded for both K=1 and K=4,
     * while preserving full predictive eviction/dirty integrity and large-arena table sizing. */
    size_t k1_pred_kib = 0, k4_pred_kib = 0;
    for (uint32_t K = 1; K <= 4; K += 3) {
        char bin_p[512];
        snprintf(bin_p, sizeof(bin_p), "%s/test_1d_k%u.bin", dir, K);
        unlink(bin_p);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
        size_t rss0 = read_self_rss_kib();
#endif
        tier_arena_config_t cfg = {
            .backing_path = bin_p, .num_pages = 64, .page_size = ps, .dram_budget_pages = 8,
            .policy = PRED_POLICY_PREDICTIVE, .max_prefetch_depth = 8, .io_queue_depth = 8,
            .init_pattern_seed = 0x1D00ULL + K, .materialize_pattern = 1, .unlink_on_close = 1,
            .engine_mode = TIER_ENGINE_MOVE, .num_shards = (K == 1u) ? 0u : K,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "1D(K=%u) create failed", K);
        tier_arena_stats_t st;
        tier_arena_get_stats(a, &st);
        CHECK(st.active_shards == K && st.pred_stats.memory_bytes > 0 &&
              st.pred_stats.memory_bytes <= (size_t)K * 128u * 1024u,
              "1D(K=%u) predictor metadata bloated: %zu B (expected <= %zu B)",
              K, st.pred_stats.memory_bytes, (size_t)K * 128u * 1024u);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
        size_t rss1 = read_self_rss_kib();
        size_t rss_delta = (rss1 > rss0) ? (rss1 - rss0) : 0u;
        CHECK(rss_delta < 4096u, "1D(K=%u) tiny-budget RSS delta bloated: %zu KiB", K, rss_delta);
#endif
        if (K == 1u) k1_pred_kib = st.pred_stats.memory_bytes / 1024u;
        else k4_pred_kib = st.pred_stats.memory_bytes / 1024u;

        /* Exercise compact predictor + small iobuf/zero_buf under live dirty eviction & reload. */
        uint64_t *base = (uint64_t *)tier_arena_base(a);
        for (uint64_t p = 0; p < 24; p++) base[p * wpp] = 0x1D000000ULL + p;
        for (uint64_t p = 0; p < 24; p++) {
            CHECK(base[p * wpp] == 0x1D000000ULL + p, "1D(K=%u) data mismatch p=%" PRIu64, K, p);
        }
        tier_arena_get_stats(a, &st);
        CHECK(st.io_errors == 0 && st.peak_resident_pages <= 8u && st.pred_stats.observations > 0,
              "1D(K=%u) runtime stats bad: err=%" PRIu64 " peak=%" PRIu64 " obs=%" PRIu64,
              K, st.io_errors, st.peak_resident_pages, st.pred_stats.observations);
        CHECK(tier_arena_destroy_checked(a) == 0, "1D(K=%u) destroy failed", K);
    }

    printf("  [PASS] test_p4_warm_order_protection_and_tiny_rss (1A MOVE+COPY+perm order, 1B COPY 120>94 0-miss, 1C MOVE+COPY 94-rd/0-dirty-ev + overlap, 1D pred K1=%zuKiB K4=%zuKiB)\n",
           k1_pred_kib, k4_pred_kib);
}

/* Finding 4: large prefetch batch under tight budget + concurrent demand-fault pressure
 * uses per-page retry limits with backoff and never reports false -EIO on transient -EAGAIN. */
typedef struct {
    uint64_t *base;
    size_t wpp;
    uint64_t num_pages;
    volatile int stop;
    uint64_t acc;
} f4_demand_arg_t;

static void *f4_demand_worker(void *p) {
    f4_demand_arg_t *a = (f4_demand_arg_t *)p;
    uint64_t acc = 0, idx = 0;
    while (!__atomic_load_n(&a->stop, __ATOMIC_ACQUIRE)) {
        uint64_t pg = (idx * 37u) % a->num_pages;
        acc ^= a->base[pg * a->wpp];
        idx++;
    }
    a->acc = acc;
    return NULL;
}

static void test_p4_batch_per_page_retries_and_no_false_eio(const char *dir) {
    const size_t ps = 65536u, wpp = ps / sizeof(uint64_t);
    const uint64_t N = 256u;
    uint64_t batch_pages[256];
    for (uint64_t i = 0; i < N; i++) batch_pages[i] = i;

    for (int em = 0; em < 2; em++) {
        tier_engine_mode_t mode = (em == 0) ? TIER_ENGINE_MOVE : TIER_ENGINE_COPY;
        char path[512];
        snprintf(path, sizeof(path), "%s/w2_f4_batch_retry_%d.bin", dir, em);
        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = N, .page_size = ps, .dram_budget_pages = 16u,
            .policy = PRED_POLICY_HYBRID_H4, .max_prefetch_depth = 8, .io_queue_depth = 32,
            .init_pattern_seed = 0xF4B000ULL + (uint64_t)em, .materialize_pattern = 1,
            .unlink_on_close = 1, .engine_mode = mode, .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "F4(em=%d) create failed", em);

        f4_demand_arg_t darg = {
            .base = (uint64_t *)tier_arena_base(a), .wpp = wpp, .num_pages = N, .stop = 0, .acc = 0,
        };
        pthread_t thr;
        CHECK(pthread_create(&thr, NULL, f4_demand_worker, &darg) == 0, "F4 pthread_create failed");

        for (int round = 0; round < 3; round++) {
            tier_prefetch_batch_t *b = NULL;
            CHECK(tier_arena_prefetch_batch(a, batch_pages, N, &b) == 0 && b != NULL,
                  "F4(em=%d) submit failed", em);
            int wrc = tier_arena_wait_batch(a, b, 30ULL * 1000000000ULL);
            tier_arena_release_batch(a, b);
            CHECK(wrc != -EIO, "F4(em=%d,r=%d) reported false -EIO under capacity pressure!", em, round);
            CHECK(wrc == 0 || wrc == -EBUSY, "F4(em=%d,r=%d) unexpected rc=%d", em, round, wrc);
        }

        __atomic_store_n(&darg.stop, 1, __ATOMIC_RELEASE);
        CHECK(pthread_join(thr, NULL) == 0, "F4 pthread_join failed");

        tier_arena_stats_t st;
        tier_arena_get_stats(a, &st);
        CHECK(st.io_errors == 0 && st.peak_resident_pages <= 16u,
              "F4(em=%d) bad stats: io_err=%" PRIu64 " peak=%" PRIu64, em, st.io_errors, st.peak_resident_pages);
        CHECK(tier_arena_destroy_checked(a) == 0, "F4(em=%d) destroy failed", em);
    }
    printf("  [PASS] test_p4_batch_per_page_retries_and_no_false_eio (256-page MOVE+COPY batches under 16-page pressure, 0 false -EIO)\n");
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
    test_p4_batch_prefetch_submit_finish_move_and_copy(dir);
    test_p4_hotset_save_warm_and_corruption_guards(dir);
    test_p4_multishard_dynamic_budget_lending(dir);
    test_p4_k4_skewed_warm_and_hotset_roundtrip(dir);
    test_p4_hotset_fifo_at_guards_and_cancel(dir);
    test_p4_warm_order_protection_and_tiny_rss(dir);
    test_p4_batch_per_page_retries_and_no_false_eio(dir);
    printf("ALL WAVE 2 PHASE B ARENA TESTS PASSED.\n");
    return 0;
}
