#define _GNU_SOURCE
#include "io_engine.h"
#include "predictor.h"
#include "tier_arena.h"
#include "test_util.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void test_predictor_stride_and_sentinel(void) {
    predictor_t *p = predictor_create(PRED_POLICY_PREDICTIVE, 1000, 8, 12);
    CHECK(p != NULL, "predictor_create failed");
    uint64_t out[16];

    (void)predictor_observe_and_predict(p, 10, out, 8);
    (void)predictor_observe_and_predict(p, 13, out, 8);
    size_t n = predictor_observe_and_predict(p, 16, out, 8);
    CHECK(n >= 4, "expected >=4 stride predictions, got %zu", n);
    CHECK(out[0] == 19 && out[1] == 22 && out[2] == 25 && out[3] == 28,
          "bad stride preds: %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64,
          out[0], out[1], out[2], out[3]);

    predictor_feedback(p, 1);
    size_t n2 = predictor_advance_sentinel(p, 22, 19, out, 8);
    CHECK(n2 >= 4, "sentinel advance emitted too few: %zu", n2);
    CHECK(out[0] == 25 && out[1] == 28 && out[2] == 31,
          "sentinel corrupted stride: %" PRIu64 " %" PRIu64 " %" PRIu64,
          out[0], out[1], out[2]);

    /* Regression test (Finding 11): alternating 2-step stride stays in phase across sentinel */
    predictor_t *alt = predictor_create(PRED_POLICY_PREDICTIVE, 1000, 4, 12);
    CHECK(alt != NULL, "alt predictor_create failed");
    /* Pattern: +2, +5, +2, +5: 10 -> 12 -> 17 -> 19 -> 24 -> 26 */
    (void)predictor_observe_and_predict(alt, 10, out, 4);
    (void)predictor_observe_and_predict(alt, 12, out, 4);
    (void)predictor_observe_and_predict(alt, 17, out, 4);
    (void)predictor_observe_and_predict(alt, 19, out, 4);
    size_t na = predictor_observe_and_predict(alt, 24, out, 4);
    CHECK(na == 4 && out[0] == 26 && out[1] == 31 && out[2] == 33 && out[3] == 38,
          "alt stride failed: na=%zu [%llu %llu %llu %llu]", na,
          (unsigned long long)out[0], (unsigned long long)out[1],
          (unsigned long long)out[2], (unsigned long long)out[3]);
    /* Sentinel lands at out[2]=33 (pred_prev=31, step=+2=d2); next MUST be 33+5=38, 40! */
    size_t na2 = predictor_advance_sentinel(alt, 33, 31, out, 4);
    CHECK(na2 >= 2 && out[0] == 38 && out[1] == 40,
          "alt sentinel inverted phase: na2=%zu [%llu %llu]", na2,
          (unsigned long long)out[0], (unsigned long long)out[1]);
    predictor_destroy(alt);

    /* Regression test (Findings 10 & 11): overflow safety & max_depth=1 clamp on throttled probe */
    CHECK(predictor_create(PRED_POLICY_PREDICTIVE, (uint64_t)INT64_MAX + 1ULL, 4, 10) == NULL,
          "should reject num_pages > INT64_MAX");
    predictor_t *big = predictor_create(PRED_POLICY_PREDICTIVE, (uint64_t)INT64_MAX, 4, 10);
    CHECK(big != NULL, "big predictor_create failed");
    (void)predictor_observe_and_predict(big, 0, out, 4);
    (void)predictor_observe_and_predict(big, 4000000000000000000ULL, out, 4);
    size_t nbig = predictor_observe_and_predict(big, 8000000000000000000ULL, out, 4);
    CHECK(nbig == 0, "expected 0 predictions past INT64_MAX without overflow, got %zu", nbig);
    predictor_destroy(big);

    predictor_t *d1 = predictor_create(PRED_POLICY_PREDICTIVE, 100, 1, 10);
    for (int i = 0; i < 32; i++) predictor_feedback(d1, 0);
    for (int i = 0; i < 64; i++) {
        size_t nd = predictor_observe_and_predict(d1, (uint64_t)(i % 50), out, 8);
        CHECK(nd <= 1, "throttled probe exceeded max_depth=1: got %zu", nd);
    }
    predictor_destroy(d1);

    predictor_destroy(p);
    printf("  [PASS] test_predictor_stride_and_sentinel (+ overflow & alt-stride regressions)\n");
}

static void test_predictor_markov_graph_and_random_throttle(void) {
    const uint64_t N = 512;
    predictor_t *p = predictor_create(PRED_POLICY_PREDICTIVE, N, 8, 14);
    CHECK(p != NULL, "predictor_create failed");

    uint64_t perm[512];
    for (uint64_t i = 0; i < N; i++) perm[i] = i;
    uint64_t rng = 0x123456789abcdef0ULL;
    for (uint64_t i = N - 1; i > 0; i--) {
        uint64_t j = splitmix64(&rng) % (i + 1);
        uint64_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }

    uint64_t out[16];
    for (uint64_t i = 0; i < N; i++) {
        (void)predictor_observe_and_predict(p, perm[i], out, 8);
    }

    size_t exact_hits = 0;
    for (uint64_t i = 0; i + 4 < N; i += 4) {
        size_t n = predictor_observe_and_predict(p, perm[i], out, 8);
        if (n >= 4 && out[0] == perm[i + 1] && out[1] == perm[i + 2] &&
            out[2] == perm[i + 3] && out[3] == perm[i + 4]) {
            exact_hits++;
        }
    }
    CHECK(exact_hits > (N / 4) * 90 / 100,
          "Markov accuracy too low: %zu / %" PRIu64, exact_hits, N / 4);

    for (int i = 0; i < 32; i++) predictor_feedback(p, 0);
    predictor_stats_t st;
    predictor_get_stats(p, &st);
    CHECK(st.current_depth == 0, "expected adaptive depth=0 after misses, got %u", st.current_depth);

    for (int i = 0; i < 48; i++) predictor_feedback(p, 1);
    predictor_get_stats(p, &st);
    CHECK(st.current_depth >= 4, "expected depth recovery >=4, got %u", st.current_depth);

    predictor_reset_stats(p);
    predictor_get_stats(p, &st);
    CHECK(st.observations == 0 && st.predictions_emitted == 0, "predictor_reset_stats failed");

    predictor_destroy(p);
    printf("  [PASS] test_predictor_markov_graph_and_random_throttle\n");
}

static void test_io_engine_roundtrip_and_safety(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_io.bin", dir);

    /* Regression tests (Findings 8 & 9): overflow bounds & don't unlink pre-existing file on open error */
    io_engine_t *bad = NULL;
    CHECK(io_engine_open(path, (1ULL << 50), 65536, 32, 1, &bad) == -EOVERFLOW,
          "must reject num_pages*page_size overflow");
    CHECK(io_engine_open(path, 16, 65536, 0x80000001u, 1, &bad) == -EINVAL,
          "must reject oversized queue_depth");

    /* Create a pre-existing file on /tmp (tmpfs rejects O_DIRECT with EINVAL) and verify open failure preserves it! */
    const char *tmp_guard = "/tmp/memtier_no_unlink_guard.bin";
    int gfd = open(tmp_guard, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (gfd >= 0) {
        ssize_t w = write(gfd, "keep", 4);
        (void)w;
        close(gfd);
        int orc = io_engine_open(tmp_guard, 4, 4096, 16, 1, &bad);
        if (orc != 0) {
            struct stat st;
            CHECK(stat(tmp_guard, &st) == 0, "io_engine_open unlinked pre-existing file after open() failed!");
        } else {
            io_engine_close(bad);
        }
        unlink(tmp_guard);
    }

    io_engine_t *eng = NULL;
    int rc = io_engine_open(path, 32, 65536, 32, 1, &eng);
    CHECK(rc == 0 && eng != NULL, "io_engine_open failed: %d", rc);
    CHECK(io_engine_materialize_pattern(eng, 0xCAFEBABEULL) == 0, "materialize failed");

    int s_rd = io_engine_alloc_buf(eng);
    CHECK(s_rd >= 0, "alloc_buf failed");
    CHECK(io_engine_submit_read(eng, 17, s_rd, 17) == 0, "submit_read failed");
    CHECK(io_engine_flush(eng) == 0, "flush failed");

    uint64_t tag = 0;
    int32_t res = 0;
    while (!io_engine_poll_cqe(eng, &tag, &res)) {
        usleep(50);
    }
    CHECK(tag == 17 && res == 65536, "bad CQE: tag=%" PRIu64 " res=%d", tag, res);
    uint64_t *w = (uint64_t *)io_engine_buf_ptr(eng, s_rd);
    uint64_t expected_tag = (17ULL ^ 0xCAFEBABEULL) * 0x9e3779b97f4a7c15ULL;
    size_t wpp = 65536 / sizeof(uint64_t);
    /* Regression test (Finding 7): EVERY single word on page 17 is deterministically initialized! */
    CHECK(w[0] == expected_tag && w[1] == 17ULL && w[wpp - 1] == ~expected_tag, "header/tail mismatch");
    for (size_t idx = 2; idx + 1 < wpp; idx++) {
        CHECK(w[idx] == (expected_tag ^ (uint64_t)idx), "uninitialized/mismatched word at idx=%zu", idx);
    }
    io_engine_stats_t est;
    io_engine_get_stats(eng, &est);
    CHECK(est.reads_submitted == 1 && est.ops_completed == 1 && est.io_errors == 0,
          "bad io_engine stats");

    /* Verify unprivileged sqe->ioprio QoS split (DEMAND/PREFETCH/WRITEBACK) + one-shot reset
     * + io_engine_wait_cqes_timeout() idle expiration (-ETIME) and immediate completion wake. */
    io_engine_set_next_prio(eng, IO_PRIO_DEMAND);
    CHECK(io_engine_submit_read(eng, 1, s_rd, 101) == 0, "submit_read DEMAND failed");
    CHECK(io_engine_wait_cqes_timeout(eng, 1u, 500000u) >= 0, "wait_cqes_timeout DEMAND failed");
    CHECK(io_engine_poll_cqe(eng, &tag, &res) == 1 && tag == 101 && res == 65536,
          "DEMAND CQE mismatch tag=%" PRIu64 " res=%d", tag, res);

    io_engine_set_next_prio(eng, IO_PRIO_PREFETCH);
    CHECK(io_engine_submit_read(eng, 2, s_rd, 102) == 0, "submit_read PREFETCH failed");
    CHECK(io_engine_wait_cqes_timeout(eng, 1u, 500000u) >= 0, "wait_cqes_timeout PREFETCH failed");
    CHECK(io_engine_poll_cqe(eng, &tag, &res) == 1 && tag == 102 && res == 65536,
          "PREFETCH CQE mismatch tag=%" PRIu64 " res=%d", tag, res);

    io_engine_set_next_prio(eng, IO_PRIO_WRITEBACK);
    CHECK(io_engine_submit_write(eng, 2, s_rd, 103) == 0, "submit_write WRITEBACK failed");
    CHECK(io_engine_wait_cqes_timeout(eng, 1u, 500000u) >= 0, "wait_cqes_timeout WRITEBACK failed");
    CHECK(io_engine_poll_cqe(eng, &tag, &res) == 1 && tag == 103 && res == 65536,
          "WRITEBACK CQE mismatch tag=%" PRIu64 " res=%d", tag, res);

    /* Next submit without set_next_prio must reset to IO_PRIO_DEFAULT (and invalid prio clamps). */
    io_engine_set_next_prio(eng, (io_prio_t)99);
    CHECK(io_engine_submit_read(eng, 3, s_rd, 104) == 0, "submit_read DEFAULT failed");
    CHECK(io_engine_wait_cqes_timeout(eng, 1u, 500000u) >= 0, "wait_cqes_timeout DEFAULT failed");
    CHECK(io_engine_poll_cqe(eng, &tag, &res) == 1 && tag == 104 && res == 65536,
          "DEFAULT CQE mismatch tag=%" PRIu64 " res=%d", tag, res);

    /* Idle timed wait must expire with -ETIME without incrementing io_errors. */
    CHECK(io_engine_wait_cqes_timeout(eng, 1u, 1000u) == -ETIME,
          "expected -ETIME on idle wait_cqes_timeout");
    io_engine_get_stats(eng, &est);
    CHECK(est.io_errors == 0 && est.prio_demand_ops == 1 && est.prio_prefetch_ops == 1 &&
          est.prio_writeback_ops == 1,
          "bad prio stats: err=%" PRIu64 " dem=%" PRIu64 " pref=%" PRIu64 " wb=%" PRIu64,
          est.io_errors, est.prio_demand_ops, est.prio_prefetch_ops, est.prio_writeback_ops);

    io_engine_free_buf(eng, s_rd);
    io_engine_close(eng);
    printf("  [PASS] test_io_engine_roundtrip_and_safety (+ full-page init, ioprio QoS, wait_cqes_timeout & overflow regressions)\n");
}

static void test_arena_single_thread_integrity(const char *dir, pred_policy_t policy, const char *label) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_arena_%s.bin", dir, label);

    const uint64_t num_pages = 256;
    const size_t page_size = 65536;
    const uint64_t budget = 64;
    const uint64_t seed = 0x55AA1234ULL;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = policy,
        .max_prefetch_depth = 8,
        .io_queue_depth = 64,
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
    };
    tier_arena_t *arena = NULL;
    int rc = tier_arena_create(&cfg, &arena);
    CHECK(rc == 0 && arena != NULL, "tier_arena_create(%s) failed: %d", label, rc);

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t expected_tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(pg[0] == expected_tag && pg[1] == p && pg[wpp - 1] == ~expected_tag,
              "[%s] read-only mismatch on page %" PRIu64, label, p);
    }
    tier_arena_stats_t st_ro;
    tier_arena_get_stats(arena, &st_ro);
    CHECK(st_ro.ssd_writes == 0, "[%s] clean read-only sweep caused %" PRIu64 " SSD writes!", label, st_ro.ssd_writes);
    CHECK(st_ro.peak_resident_pages <= budget, "[%s] exceeded DRAM budget: %" PRIu64 " > %" PRIu64,
          label, st_ro.peak_resident_pages, budget);

    for (uint64_t gen = 1; gen <= 2; gen++) {
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t val = (p * 1315423911ULL) ^ (gen * 0x100000001b3ULL);
            pg[0] = val;
            pg[wpp / 2] = val ^ 0xdeadbeefULL;
            pg[wpp - 1] = ~val;
        }
        CHECK(tier_arena_evict_all(arena) == 0, "evict_all failed");
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t val = (p * 1315423911ULL) ^ (gen * 0x100000001b3ULL);
            CHECK(pg[0] == val && pg[wpp / 2] == (val ^ 0xdeadbeefULL) && pg[wpp - 1] == ~val,
                  "[%s] dirty round-trip lost write on gen=%" PRIu64 " page=%" PRIu64, label, gen, p);
        }
    }

    tier_arena_stats_t st_final;
    tier_arena_get_stats(arena, &st_final);
    CHECK(st_final.io_errors == 0, "[%s] io_errors=%" PRIu64, label, st_final.io_errors);
    CHECK(st_final.evictions_dirty > 0, "[%s] expected dirty evictions", label);
    CHECK(st_final.peak_resident_pages <= budget, "[%s] peak %" PRIu64 " > budget %" PRIu64,
          label, st_final.peak_resident_pages, budget);

    printf("  [PASS] test_arena_single_thread_integrity(%s): demand=%" PRIu64
           " sentinel=%" PRIu64 " wp=%" PRIu64 " clean_evict=%" PRIu64 " dirty_evict=%" PRIu64 "\n",
           label, st_final.demand_missing_faults, st_final.sentinel_hits, st_final.wp_faults,
           st_final.evictions_clean, st_final.evictions_dirty);
    tier_arena_destroy(arena);
}

typedef struct {
    tier_arena_t *arena;
    uint64_t *base;
    uint64_t num_pages;
    size_t wpp;
    int tid;
    int iters;
} race_worker_arg_t;

static void *race_worker(void *varg) {
    race_worker_arg_t *arg = (race_worker_arg_t *)varg;
    uint64_t rng = 0xfeedface0000ULL + (uint64_t)arg->tid * 9973ULL;

    for (int it = 0; it < arg->iters; it++) {
        uint64_t pg_idx = (it & 1) ? (splitmix64(&rng) % 16) : (splitmix64(&rng) % arg->num_pages);
        uint64_t *pg = arg->base + pg_idx * arg->wpp;
        size_t slot = (size_t)arg->tid * 16;
        uint64_t cur = __atomic_load_n(&pg[slot], __ATOMIC_RELAXED);
        uint64_t next = cur + 1;
        __atomic_store_n(&pg[slot], next, __ATOMIC_RELAXED);
        size_t tail_slot = arg->wpp - 1 - (size_t)arg->tid;
        __atomic_store_n(&pg[tail_slot], next, __ATOMIC_RELAXED);

        /* Exercise concurrent control RPC serialization (Finding 4 regression!) */
        if ((it % 500) == 250) {
            tier_arena_stats_t snap;
            tier_arena_get_stats(arg->arena, &snap);
            CHECK(snap.io_errors == 0, "concurrent stats saw io_errors");
        }
    }
    return NULL;
}

static void test_arena_multithread_race_oracle(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_race.bin", dir);

    const uint64_t num_pages = 128;
    const size_t page_size = 65536;
    const uint64_t budget = 24;
    const int n_threads = 4;
    const int iters = 3000;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 6,
        .io_queue_depth = 64,
        .init_pattern_seed = 0,
        .materialize_pattern = 0,
        .unlink_on_close = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0, "race arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    pthread_t th[4];
    race_worker_arg_t args[4];
    for (int t = 0; t < n_threads; t++) {
        args[t] = (race_worker_arg_t){
            .arena = arena, .base = base, .num_pages = num_pages,
            .wpp = wpp, .tid = t, .iters = iters,
        };
        CHECK(pthread_create(&th[t], NULL, race_worker, &args[t]) == 0, "pthread_create failed");
    }
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    CHECK(tier_arena_evict_all(arena) == 0, "race evict_all failed");

    for (int t = 0; t < n_threads; t++) {
        uint64_t sum_head = 0;
        uint64_t sum_tail = 0;
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t vh = pg[(size_t)t * 16];
            uint64_t vt = pg[wpp - 1 - (size_t)t];
            CHECK(vh == vt, "torn page detected for tid=%d page=%" PRIu64 ": head=%" PRIu64 " tail=%" PRIu64,
                  t, p, vh, vt);
            sum_head += vh;
            sum_tail += vt;
        }
        CHECK(sum_head == (uint64_t)iters && sum_tail == (uint64_t)iters,
              "LOST WRITE detected for tid=%d: expected=%d got=%" PRIu64, t, iters, sum_head);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.io_errors == 0, "race io_errors=%" PRIu64, st.io_errors);
    CHECK(st.peak_resident_pages <= budget, "race breached DRAM budget: %" PRIu64 " > %" PRIu64,
          st.peak_resident_pages, budget);
    printf("  [PASS] test_arena_multithread_race_oracle (4 threads x %d ops, 18.75%% DRAM): "
           "ZERO lost writes, ZERO torn pages, peak=%" PRIu64 "/%" PRIu64 ", cancelled=%" PRIu64 " dirty_evicts=%" PRIu64 "\n",
           iters, st.peak_resident_pages, budget, st.evictions_cancelled, st.evictions_dirty);
    tier_arena_destroy(arena);
}

/* Regression test (Round 2 Findings 1 & 2):
 * 1) High-concurrency fault + prefetch burst stressing install_list, alloc_buf_guaranteed,
 *    and wb_reserve under tight DRAM budget (zero deadlock, zero budget breach).
 * 2) Repeated tier_arena_evict_all() while writers are actively cancelling dirty evictions
 *    (zero spurious -EIO, zero lost writes, zero torn pages). */
static void test_arena_concurrent_evict_and_pool_stress(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_pool_evict_stress.bin", dir);

    const uint64_t num_pages = 256;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
    const int n_threads = 16;
    const int iters = 600;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .init_pattern_seed = 0,
        .materialize_pattern = 0,
        .unlink_on_close = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0, "stress arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    pthread_t th[16];
    race_worker_arg_t args[16];
    for (int t = 0; t < n_threads; t++) {
        args[t] = (race_worker_arg_t){
            .arena = arena, .base = base, .num_pages = num_pages,
            .wpp = wpp, .tid = t, .iters = iters,
        };
        CHECK(pthread_create(&th[t], NULL, race_worker, &args[t]) == 0, "pthread_create failed");
    }

    /* Call evict_all repeatedly while all 16 threads hammer dirty pages & cancel writebacks. */
    for (int k = 0; k < 12; k++) {
        usleep(4000);
        int ev_rc = tier_arena_evict_all(arena);
        CHECK(ev_rc == 0, "concurrent tier_arena_evict_all(%d) failed: %d", k, ev_rc);
    }

    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    CHECK(tier_arena_evict_all(arena) == 0, "final stress evict_all failed");

    for (int t = 0; t < n_threads; t++) {
        uint64_t sum_head = 0;
        uint64_t sum_tail = 0;
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t vh = pg[(size_t)t * 16];
            uint64_t vt = pg[wpp - 1 - (size_t)t];
            CHECK(vh == vt, "stress torn page tid=%d page=%" PRIu64 ": head=%" PRIu64 " tail=%" PRIu64,
                  t, p, vh, vt);
            sum_head += vh;
            sum_tail += vt;
        }
        CHECK(sum_head == (uint64_t)iters && sum_tail == (uint64_t)iters,
              "stress LOST WRITE tid=%d: expected=%d got=%" PRIu64, t, iters, sum_head);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.io_errors == 0, "stress io_errors=%" PRIu64, st.io_errors);
    CHECK(st.peak_resident_pages <= budget, "stress breached DRAM budget: %" PRIu64 " > %" PRIu64,
          st.peak_resident_pages, budget);
    printf("  [PASS] test_arena_concurrent_evict_and_pool_stress (16 threads x %d ops + 12 live evict_all, 6.25%% DRAM): "
           "ZERO lost writes, ZERO deadlocks, peak=%" PRIu64 "/%" PRIu64 ", cancelled=%" PRIu64 "\n",
           iters, st.peak_resident_pages, budget, st.evictions_cancelled);
    tier_arena_destroy(arena);
}

/* Regression test: evict_all when resident dirty pages (192) exceed bounce pool (128),
 * forcing start_dirty_eviction() -> -EAGAIN -> drain_cqes() batch completion -> retry. */
static void test_arena_evict_all_over_pool_capacity(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/test_evict_over_pool.bin", dir);

    const uint64_t num_pages = 256;
    const size_t page_size = 65536;
    const uint64_t budget = 192; /* > pool_size (128 for io_queue_depth=64) */

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = 0,
        .materialize_pattern = 0,
        .unlink_on_close = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0, "over-pool arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);
    for (uint64_t p = 0; p < budget; p++) {
        uint64_t *pg = base + p * wpp;
        pg[0] = p * 7919ULL + 17ULL;
        pg[wpp - 1] = ~(p * 7919ULL + 17ULL);
    }

    int rc = tier_arena_evict_all(arena);
    CHECK(rc == 0, "evict_all over pool capacity failed: %d", rc);

    for (uint64_t p = 0; p < budget; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t expected = p * 7919ULL + 17ULL;
        CHECK(pg[0] == expected && pg[wpp - 1] == ~expected,
              "over-pool evict_all lost write on page %" PRIu64, p);
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.io_errors == 0 && st.peak_resident_pages <= budget,
          "over-pool bad stats: io_errors=%" PRIu64 " peak=%" PRIu64,
          st.io_errors, st.peak_resident_pages);
    printf("  [PASS] test_arena_evict_all_over_pool_capacity (192 dirty pages > 128 bounce slots): "
           "ZERO errors, dirty_evicts=%" PRIu64 "\n", st.evictions_dirty);
    tier_arena_destroy(arena);
}

/* Regression tests for Wave 1A CEs:
 * - CE-2: persistent arena (unlink_on_close=0) flushes & fdatasyncs all dirty pages on destroy
 * - CE-6: invalid pred_policy_t rejected cleanly with -EINVAL / NULL (no SIGSEGV)
 * - CE-14: O_NOFOLLOW rejects symlink backing paths without truncating symlink targets */
static void test_arena_persistence_and_wave1a_guards(const char *dir) {
    char path[512], target[512], linkpath[512];
    snprintf(path, sizeof(path), "%s/test_persist.bin", dir);
    snprintf(target, sizeof(target), "%s/test_sym_target.bin", dir);
    snprintf(linkpath, sizeof(linkpath), "%s/test_sym_link.bin", dir);
    unlink(path);
    unlink(linkpath);
    unlink(target);

    /* CE-6: invalid policy rejected cleanly in both predictor_create and tier_arena_create */
    CHECK(predictor_create((pred_policy_t)99, 128, 8, 12) == NULL, "predictor_create accepted invalid policy=99");
    tier_arena_config_t bad_cfg = {
        .backing_path = path, .num_pages = 32, .page_size = 65536,
        .dram_budget_pages = 16, .policy = (pred_policy_t)99,
        .max_prefetch_depth = 4, .io_queue_depth = 64, .unlink_on_close = 1,
    };
    tier_arena_t *bad_a = NULL;
    CHECK(tier_arena_create(&bad_cfg, &bad_a) == -EINVAL && bad_a == NULL,
          "tier_arena_create accepted invalid policy=99");

    /* CE-14: symlink backing path rejected with -ELOOP without touching target bytes */
    int tfd = open(target, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    CHECK(tfd >= 0, "create symlink target failed");
    CHECK(write(tfd, "KEEPDATA", 8) == 8, "write symlink target failed");
    close(tfd);
    CHECK(symlink(target, linkpath) == 0, "symlink failed");
    io_engine_t *sym_eng = NULL;
    CHECK(io_engine_open(linkpath, 4, 4096, 16, 1, &sym_eng) == -ELOOP && sym_eng == NULL,
          "io_engine_open followed symlink!");
    char verify_buf[16] = {0};
    tfd = open(target, O_RDONLY);
    CHECK(tfd >= 0 && read(tfd, verify_buf, 8) == 8 && memcmp(verify_buf, "KEEPDATA", 8) == 0,
          "symlink target was modified!");
    close(tfd);
    unlink(linkpath);
    unlink(target);

    /* CE-2: write dirty data to persistent arena (unlink_on_close=0), destroy WITHOUT evict_all,
     * reopen from disk and verify every single dirty page survived intact! */
    const uint64_t num_pages = 64;
    const size_t page_size = 65536;
    const uint64_t budget = 48;
    const size_t wpp = page_size / sizeof(uint64_t);

    tier_arena_config_t cfg = {
        .backing_path = path, .num_pages = num_pages, .page_size = page_size,
        .dram_budget_pages = budget, .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 8, .io_queue_depth = 64,
        .init_pattern_seed = 0, .materialize_pattern = 0, .unlink_on_close = 0,
    };
    tier_arena_t *a1 = NULL;
    CHECK(tier_arena_create(&cfg, &a1) == 0, "persist create 1 failed");
    uint64_t *b1 = (uint64_t *)tier_arena_base(a1);
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t v = (p + 1ULL) * 0x100000001b3ULL ^ 0xCAFE12345678ULL;
        b1[p * wpp] = v;
        b1[p * wpp + wpp / 2] = v ^ 0x55aa55aaULL;
        b1[p * wpp + wpp - 1] = ~v;
    }
    /* Deliberately call destroy WITHOUT tier_arena_evict_all() — must flush dirty pages! */
    tier_arena_destroy(a1);

    tier_arena_t *a2 = NULL;
    CHECK(tier_arena_create(&cfg, &a2) == 0, "persist reopen failed");
    uint64_t *b2 = (uint64_t *)tier_arena_base(a2);
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t v = (p + 1ULL) * 0x100000001b3ULL ^ 0xCAFE12345678ULL;
        CHECK(b2[p * wpp] == v && b2[p * wpp + wpp / 2] == (v ^ 0x55aa55aaULL) &&
              b2[p * wpp + wpp - 1] == ~v,
              "CE-2 LOST DIRTY WRITE on persistent reopen page %" PRIu64, p);
    }
    tier_arena_destroy(a2);
    unlink(path);
    printf("  [PASS] test_arena_persistence_and_wave1a_guards (CE-2 persist reopen, CE-6 invalid policy, CE-14 O_NOFOLLOW)\n");
}

int main(int argc, char **argv) {
    char default_dir[384];
    const char *dir = (argc > 1) ? argv[1] : nvfolio_default_cache_dir(default_dir, sizeof(default_dir));
    mkdir(dir, 0755);

    printf("Running memtier verification suite (backing dir: %s)...\n", dir);
    test_predictor_stride_and_sentinel();
    test_predictor_markov_graph_and_random_throttle();
    test_io_engine_roundtrip_and_safety(dir);
    test_arena_single_thread_integrity(dir, PRED_POLICY_NONE, "none");
    test_arena_single_thread_integrity(dir, PRED_POLICY_READAHEAD, "readahead");
    test_arena_single_thread_integrity(dir, PRED_POLICY_PREDICTIVE, "predictive");
    test_arena_multithread_race_oracle(dir);
    test_arena_concurrent_evict_and_pool_stress(dir);
    test_arena_evict_all_over_pool_capacity(dir);
    test_arena_persistence_and_wave1a_guards(dir);
    printf("ALL TESTS PASSED.\n");
    return 0;
}
