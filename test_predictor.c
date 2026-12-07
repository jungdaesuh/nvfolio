#define _GNU_SOURCE
#include "predictor.h"

#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static double now_cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int contains_u64(const uint64_t *arr, size_t n, uint64_t val) {
    for (size_t i = 0; i < n; i++) {
        if (arr[i] == val) return 1;
    }
    return 0;
}

/* 1. CE-6 & CE-11 & API boundary guards */
static void test_ce6_ce11_and_boundaries(void) {
    /* CE-6: invalid policy enums MUST return NULL (zero SIGSEGV). */
    CHECK(predictor_create((pred_policy_t)-1, 1024, 8, 12) == NULL, "CE-6: -1 policy accepted");
    CHECK(predictor_create((pred_policy_t)4, 1024, 8, 12) == NULL, "CE-6: policy=4 accepted");
    CHECK(predictor_create((pred_policy_t)99, 1024, 8, 12) == NULL, "CE-6: policy=99 accepted");
    CHECK(predictor_create((pred_policy_t)INT_MAX, 1024, 8, 12) == NULL, "CE-6: INT_MAX accepted");
    CHECK(predictor_create((pred_policy_t)INT_MIN, 1024, 8, 12) == NULL, "CE-6: INT_MIN accepted");

    /* Degenerate num_pages bounds */
    CHECK(predictor_create(PRED_POLICY_PREDICTIVE, 0, 8, 12) == NULL, "num_pages=0 accepted");
    CHECK(predictor_create(PRED_POLICY_PREDICTIVE, (uint64_t)INT64_MAX + 1ULL, 8, 12) == NULL,
          "num_pages > INT64_MAX accepted");

    /* NULL safety across all APIs */
    uint64_t out[16];
    CHECK(predictor_observe_and_predict(NULL, 0, out, 8) == 0, "NULL observe");
    CHECK(predictor_observe_tid(NULL, 1, 0, 0, out, 8) == 0, "NULL observe_tid");
    CHECK(predictor_advance_sentinel(NULL, 0, 1, out, 8) == 0, "NULL sentinel");
    CHECK(predictor_advance_sentinel_tid(NULL, 1, 0, 1, 0, out, 8) == 0, "NULL sentinel_tid");
    CHECK(predictor_stream_dirty_ratio(NULL, 1) == 0.0f, "NULL dirty ratio");
    CHECK(predictor_evict_priority(NULL, 0) == 0, "NULL evict prio");
    predictor_feedback(NULL, 1);
    predictor_feedback_tid(NULL, 1, 0);
    predictor_note_hit(NULL, 1, 0, 1);
    predictor_reset_stats(NULL);
    predictor_destroy(NULL);

    /* CE-11a: duplicate observation page_idx == prev1 MUST preserve (prev2, prev1), NOT query (pg, pg).
     * Use >300-page jumps so neither Tier 0 nor DCPT applies, isolating pure Order-2 IGM-4:
     * (1500, 420) -> 1977 trained 6x so igm1(420)->next_a == 1977, while igm2(10, 420) -> 942! */
    predictor_t *p = predictor_create(PRED_POLICY_PREDICTIVE, 4000, 8, 12);
    CHECK(p != NULL, "create failed");
    for (int r = 0; r < 6; r++) {
        (void)predictor_observe_tid(p, 8, 2200 + (uint64_t)r * 37ULL, 0, out, 8);
        (void)predictor_observe_tid(p, 8, 1500, 0, out, 8);
        (void)predictor_observe_tid(p, 8, 420, 0, out, 8);
        (void)predictor_observe_tid(p, 8, 1977, 0, out, 8);
    }
    for (int r = 0; r < 3; r++) {
        (void)predictor_observe_tid(p, 7, 2600 + (uint64_t)r * 53ULL, 0, out, 8);
        (void)predictor_observe_tid(p, 7, 10, 0, out, 8);
        (void)predictor_observe_tid(p, 7, 420, 0, out, 8);
        (void)predictor_observe_tid(p, 7, 942, 0, out, 8);
    }
    /* Now on tid 7: observe barrier -> 10 -> 420, then DUPLICATE 420 -> MUST predict 942, NOT 1977! */
    (void)predictor_observe_tid(p, 7, 3111, 0, out, 8);
    (void)predictor_observe_tid(p, 7, 10, 0, out, 8);
    size_t n_fresh = predictor_observe_tid(p, 7, 420, 0, out, 8);
    CHECK(n_fresh >= 1 && out[0] == 942, "CE-11a fresh failed: n=%zu out[0]=%" PRIu64, n_fresh, n_fresh ? out[0] : 0);
    size_t n_dup = predictor_observe_tid(p, 7, 420, 0, out, 8);
    CHECK(n_dup >= 1 && out[0] == 942, "CE-11a dup corrupted M2 context: n=%zu out[0]=%" PRIu64, n_dup, n_dup ? out[0] : 0);
    predictor_destroy(p);

    /* CE-11b: saturating u32 add when max_depth == UINT32_MAX (no u32 wraparound). */
    predictor_t *psat = predictor_create(PRED_POLICY_PREDICTIVE, 1024, UINT32_MAX, 10);
    CHECK(psat != NULL, "UINT32_MAX create failed");
    uint32_t prev_d = 0;
    for (int i = 0; i < 64; i++) {
        predictor_feedback_tid(psat, 1, 1);
        predictor_stats_t st;
        predictor_get_stats(psat, &st);
        CHECK(st.current_depth >= prev_d, "CE-11b depth wrapped: %u < %u", st.current_depth, prev_d);
        prev_d = st.current_depth;
    }
    predictor_destroy(psat);

    /* CE-11c: locked stride (conf >= 3) MUST beat a single conf==1 stale Markov edge! */
    predictor_t *pprio = predictor_create(PRED_POLICY_PREDICTIVE, 4096, 8, 12);
    CHECK(pprio != NULL, "prio create failed");
    /* Inject single conf==1 Markov edge (100, 101) -> 3000 via another tid */
    (void)predictor_observe_tid(pprio, 99, 100, 0, out, 8);
    (void)predictor_observe_tid(pprio, 99, 101, 0, out, 8);
    (void)predictor_observe_tid(pprio, 99, 3000, 0, out, 8);
    /* Lock +1 stride on tid 1: 95..101 */
    size_t nprio = 0;
    for (uint64_t pg = 95; pg <= 101; pg++) {
        nprio = predictor_observe_tid(pprio, 1, pg, 0, out, 8);
    }
    CHECK(nprio >= 4 && out[0] == 102 && out[1] == 103 && out[2] == 104,
          "CE-11c priority inversion: conf=1 Markov overrode stride! out[0]=%" PRIu64,
          nprio ? out[0] : 0);
    predictor_destroy(pprio);

    /* Large INT64_MAX overflow safety */
    predictor_t *big = predictor_create(PRED_POLICY_HYBRID_H4, (uint64_t)INT64_MAX, 4, 10);
    CHECK(big != NULL, "INT64_MAX create failed");
    (void)predictor_observe_and_predict(big, 0, out, 4);
    (void)predictor_observe_and_predict(big, 4000000000000000000ULL, out, 4);
    size_t nbig = predictor_observe_and_predict(big, 8000000000000000000ULL, out, 4);
    CHECK(nbig == 0, "overflowed past INT64_MAX: n=%zu", nbig);
    predictor_destroy(big);

    printf("  [PASS] test_ce6_ce11_and_boundaries (CE-6, CE-11a/b/c, INT64_MAX, NULL)\n");
}

/* 2. Legacy v1 API compatibility (exact parity with test_memtier.c expectations + modular wrap) */
static void test_v1_compat_and_modular_wrap(void) {
    uint64_t out[16];

    /* Constant stride + sentinel */
    predictor_t *p = predictor_create(PRED_POLICY_PREDICTIVE, 1000, 8, 12);
    CHECK(p != NULL, "create failed");
    (void)predictor_observe_and_predict(p, 10, out, 8);
    (void)predictor_observe_and_predict(p, 13, out, 8);
    size_t n = predictor_observe_and_predict(p, 16, out, 8);
    CHECK(n >= 4 && out[0] == 19 && out[1] == 22 && out[2] == 25 && out[3] == 28,
          "stride +3 failed: n=%zu [%llu %llu %llu %llu]", n,
          (unsigned long long)out[0], (unsigned long long)out[1],
          (unsigned long long)out[2], (unsigned long long)out[3]);
    predictor_feedback(p, 1);
    size_t n2 = predictor_advance_sentinel(p, 22, 19, out, 8);
    CHECK(n2 >= 4 && out[0] == 25 && out[1] == 28 && out[2] == 31, "sentinel stride failed");
    predictor_destroy(p);

    /* Alternating 2-step stride + sentinel phase alignment */
    predictor_t *alt = predictor_create(PRED_POLICY_PREDICTIVE, 1000, 4, 12);
    (void)predictor_observe_and_predict(alt, 10, out, 4);
    (void)predictor_observe_and_predict(alt, 12, out, 4);
    (void)predictor_observe_and_predict(alt, 17, out, 4);
    (void)predictor_observe_and_predict(alt, 19, out, 4);
    size_t na = predictor_observe_and_predict(alt, 24, out, 4);
    CHECK(na == 4 && out[0] == 26 && out[1] == 31 && out[2] == 33 && out[3] == 38,
          "alt stride failed: na=%zu [%llu %llu %llu %llu]", na,
          (unsigned long long)out[0], (unsigned long long)out[1],
          (unsigned long long)out[2], (unsigned long long)out[3]);
    size_t na2 = predictor_advance_sentinel(alt, 33, 31, out, 4);
    CHECK(na2 >= 2 && out[0] == 38 && out[1] == 40,
          "alt sentinel phase failed: na2=%zu [%llu %llu]", na2,
          (unsigned long long)out[0], (unsigned long long)out[1]);
    predictor_destroy(alt);

    /* Modular wrap stride (+7 mod 4096) — zero pipeline bubble across wrap boundary! */
    const uint64_t WN = 4096;
    predictor_t *wrap = predictor_create(PRED_POLICY_PREDICTIVE, WN, 8, 12);
    size_t wrap_hits = 0, wrap_checks = 0;
    uint64_t last_out[16];
    size_t last_n = 0;
    for (uint64_t i = 0; i < WN; i++) {
        uint64_t pg = (i * 7ULL) % WN;
        if (i >= 600) {
            wrap_checks++;
            if (contains_u64(last_out, last_n, pg)) wrap_hits++;
        }
        last_n = predictor_observe_tid(wrap, 1, pg, 1, last_out, 8);
    }
    double wrap_acc = 100.0 * (double)wrap_hits / (double)wrap_checks;
    CHECK(wrap_acc >= 99.0, "modular wrap accuracy too low: %.2f%%", wrap_acc);
    CHECK(predictor_stream_dirty_ratio(wrap, 1) > 0.90f, "dirty ratio should be >0.90");
    predictor_destroy(wrap);

    /* 512-node Markov graph + feedback throttle/recovery */
    const uint64_t N = 512;
    predictor_t *m = predictor_create(PRED_POLICY_PREDICTIVE, N, 8, 14);
    uint64_t perm[512];
    for (uint64_t i = 0; i < N; i++) perm[i] = i;
    uint64_t rng = 0x123456789abcdef0ULL;
    for (uint64_t i = N - 1; i > 0; i--) {
        uint64_t j = splitmix64(&rng) % (i + 1);
        uint64_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    for (uint64_t i = 0; i < N; i++) (void)predictor_observe_and_predict(m, perm[i], out, 8);
    size_t exact = 0;
    for (uint64_t i = 0; i + 4 < N; i += 4) {
        size_t nm = predictor_observe_and_predict(m, perm[i], out, 8);
        if (nm >= 4 && out[0] == perm[i + 1] && out[1] == perm[i + 2] &&
            out[2] == perm[i + 3] && out[3] == perm[i + 4]) {
            exact++;
        }
    }
    CHECK(exact > (N / 4) * 90 / 100, "v1 Markov exact hits too low: %zu / %" PRIu64, exact, N / 4);

    for (int i = 0; i < 32; i++) predictor_feedback(m, 0);
    predictor_stats_t st;
    predictor_get_stats(m, &st);
    CHECK(st.current_depth == 0, "expected depth=0 after 32 misses, got %u", st.current_depth);
    for (int i = 0; i < 48; i++) predictor_feedback(m, 1);
    predictor_get_stats(m, &st);
    CHECK(st.current_depth >= 4, "expected depth>=4 after 48 hits, got %u", st.current_depth);
    predictor_destroy(m);

    printf("  [PASS] test_v1_compat_and_modular_wrap (wrap=%.2f%%, v1_markov=%zu/%" PRIu64 ")\n",
           wrap_acc, exact, N / 4);
}

/* 3. Multi-thread T=8 mixed (4 strided R/W + 2 Markov RO + 2 uniform-random RO): ZERO depth poisoning! */
static void test_mt8_mixed_no_poisoning(void) {
    const uint64_t N = 65536;
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 16, 16);
    CHECK(p != NULL, "create failed");

    /* Build two disjoint 1024-node Markov graphs for TIDs 5 and 6 */
    uint64_t g5[1024], g6[1024];
    uint64_t rng = 0xfeedface12345678ULL;
    for (uint64_t i = 0; i < 1024; i++) {
        g5[i] = 40000 + i;
        g6[i] = 44000 + i;
    }
    for (uint64_t i = 1023; i > 0; i--) {
        uint64_t j1 = splitmix64(&rng) % (i + 1);
        uint64_t t1 = g5[i]; g5[i] = g5[j1]; g5[j1] = t1;
        uint64_t j2 = splitmix64(&rng) % (i + 1);
        uint64_t t2 = g6[i]; g6[i] = g6[j2]; g6[j2] = t2;
    }

    uint64_t out[16];
    /* Warm-up Markov graphs on TID 5 and TID 6 */
    for (uint64_t i = 0; i < 1024; i++) {
        (void)predictor_observe_tid(p, 105, g5[i], 0, out, 16);
        (void)predictor_observe_tid(p, 106, g6[i], 0, out, 16);
    }

    /* Interleave all 8 threads! TIDs 101..104: strided R/W; 105..106: Markov RO; 107..108: uniform random RO */
    const int64_t strides[4] = {1, 7, -3, 13};
    uint64_t cursors[4] = {1000, 10000, 25000, 30000};
    uint64_t last_wave[8][16];
    size_t last_n[8] = {0};
    size_t hits[8] = {0}, total[8] = {0}, emitted_rand = 0;

    for (uint64_t step = 0; step < 1000; step++) {
        for (int t = 0; t < 8; t++) {
            uint32_t tid = 101u + (uint32_t)t;
            uint64_t pg = 0;
            int is_wr = 0;
            if (t < 4) {
                pg = (uint64_t)((int64_t)cursors[t] + (int64_t)step * strides[t]);
                is_wr = 1;
            } else if (t == 4) {
                pg = g5[step % 1024];
            } else if (t == 5) {
                pg = g6[step % 1024];
            } else {
                pg = splitmix64(&rng) % N;
            }

            if (step >= 32) {
                total[t]++;
                int h = contains_u64(last_wave[t], last_n[t], pg);
                if (h) hits[t]++;
                if (t >= 6 && last_n[t] > 0) {
                    emitted_rand += last_n[t];
                    predictor_feedback_tid(p, tid, h);
                } else if (t < 6 && last_n[t] > 0) {
                    predictor_feedback_tid(p, tid, h);
                }
            }
            last_n[t] = predictor_observe_tid(p, tid, pg, is_wr, last_wave[t], 16);
        }
    }

    for (int t = 0; t < 4; t++) {
        double acc = 100.0 * (double)hits[t] / (double)total[t];
        float dr = predictor_stream_dirty_ratio(p, 101u + (uint32_t)t);
        CHECK(acc >= 98.0, "MT8 strided tid=%u poisoned! acc=%.2f%%", 101u + (uint32_t)t, acc);
        CHECK(dr >= 0.90f, "MT8 strided tid=%u dirty_ratio=%.3f < 0.90", 101u + (uint32_t)t, dr);
    }
    for (int t = 4; t < 6; t++) {
        double acc = 100.0 * (double)hits[t] / (double)total[t];
        float dr = predictor_stream_dirty_ratio(p, 101u + (uint32_t)t);
        CHECK(acc >= 92.0, "MT8 Markov tid=%u poisoned! acc=%.2f%%", 101u + (uint32_t)t, acc);
        CHECK(dr == 0.0f, "MT8 RO Markov tid=%u had dirty_ratio=%.3f", 101u + (uint32_t)t, dr);
    }
    CHECK(emitted_rand <= 32, "MT8 random threads emitted too many wasted preds: %zu", emitted_rand);

    predictor_destroy(p);
    printf("  [PASS] test_mt8_mixed_no_poisoning (4xStride>=98%%, 2xMarkov>=92%%, 2xRand wasted=%zu)\n",
           emitted_rand);
}

/* 4. Single-thread 4-stream DAXPY demultiplexer (4 disjoint arrays 1 GiB = 16384 folios apart) */
static void test_st_4stream_daxpy(void) {
    const uint64_t N = 100000;
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 8, 14);
    CHECK(p != NULL, "create failed");

    const uint64_t bases[4] = {0, 16384, 32768, 49152};
    uint64_t waves[4][8];
    size_t wlen[4] = {0};
    size_t hits = 0, checks = 0;

    for (uint64_t i = 0; i < 1000; i++) {
        for (int s = 0; s < 4; s++) {
            uint64_t pg = bases[s] + i;
            if (i >= 5) {
                checks++;
                if (contains_u64(waves[s], wlen[s], pg)) hits++;
            }
            wlen[s] = predictor_observe_tid(p, 42, pg, (s == 3), waves[s], 8);
        }
    }
    double acc = 100.0 * (double)hits / (double)checks;
    CHECK(acc >= 99.0, "1T 4-stream DAXPY failed: acc=%.2f%%", acc);
    predictor_destroy(p);
    printf("  [PASS] test_st_4stream_daxpy (single TID, 4 streams 1 GiB apart: %.2f%%)\n", acc);
}

/* 5. Shift-invariant 3D stencil (DCPT) + Relocated sparse cluster (Bingo) */
static void test_relocated_3d_stencil_and_bingo(void) {
    const uint64_t N = 131072; /* 8 GiB */
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 8, 14);
    CHECK(p != NULL, "create failed");

    /* Part A: 7-point 3D stencil (deltas: +1, -2, +17, -32, +272, -512, +257) — period 7 (> Tier 0!) */
    const int64_t stencil_deltas[7] = {1, -2, 17, -32, 272, -512, 257};
    uint64_t out[16];
    uint64_t cur = 1000;
    for (int cell = 0; cell < 400; cell++) {
        for (int k = 0; k < 7; k++) {
            (void)predictor_observe_tid(p, 10, cur, 0, out, 8);
            cur = (uint64_t)((int64_t)cur + stencil_deltas[k]);
        }
    }

    /* Shift entire grid by +32768 folios (+2 GiB) -> 100% unseen pages (IGM-4 cannot hit!) */
    uint64_t cur2 = 33768;
    uint64_t prev_out[16];
    size_t prev_n = 0;
    size_t dcpt_hits = 0, dcpt_checks = 0;
    for (int cell = 0; cell < 200; cell++) {
        for (int k = 0; k < 7; k++) {
            if (cell >= 2) {
                dcpt_checks++;
                if (contains_u64(prev_out, prev_n, cur2)) dcpt_hits++;
            }
            prev_n = predictor_observe_tid(p, 11, cur2, 0, prev_out, 8);
            cur2 = (uint64_t)((int64_t)cur2 + stencil_deltas[k]);
        }
    }
    double dcpt_acc = 100.0 * (double)dcpt_hits / (double)dcpt_checks;
    CHECK(dcpt_acc >= 95.0, "Relocated 3D stencil DCPT failed: %.2f%%", dcpt_acc);

    /* Part B: Bingo sparse spatial cluster relocated across 4 MiB regions (64-folio regions).
     * Shuffle the 7 non-trigger offsets differently in every region so DCPT/Stride CANNOT
     * match deltas — isolating Tier 2 Bingo's order-independent 64-bit spatial footprint! */
    const uint8_t sparse_offs[8] = {0, 3, 7, 11, 22, 31, 45, 58};
    uint64_t brng = 0x4242424299999999ULL;
    for (uint64_t reg = 10; reg < 26; reg++) {
        uint64_t rbase = reg << 6;
        uint8_t shuf[7] = {3, 7, 11, 22, 31, 45, 58};
        for (int i = 6; i > 0; i--) {
            int j = (int)(splitmix64(&brng) % (uint64_t)(i + 1));
            uint8_t tmp = shuf[i]; shuf[i] = shuf[j]; shuf[j] = tmp;
        }
        (void)predictor_observe_tid(p, 20, rbase + sparse_offs[0], 0, out, 16);
        for (int j = 0; j < 7; j++) {
            (void)predictor_observe_tid(p, 20, rbase + shuf[j], (j & 1), out, 16);
        }
    }
    /* Jump to brand-new relocated regions 1000..1015 (100% unseen pages, shuffled order!) */
    size_t bingo_hits = 0, bingo_total = 0;
    for (uint64_t reg = 1000; reg < 1016; reg++) {
        uint64_t rbase = reg << 6;
        uint8_t shuf[7] = {3, 7, 11, 22, 31, 45, 58};
        for (int i = 6; i > 0; i--) {
            int j = (int)(splitmix64(&brng) % (uint64_t)(i + 1));
            uint8_t tmp = shuf[i]; shuf[i] = shuf[j]; shuf[j] = tmp;
        }
        size_t nb = predictor_observe_tid(p, 21, rbase + sparse_offs[0], 0, out, 16);
        if (reg >= 1002) {
            for (int j = 0; j < 7; j++) {
                bingo_total++;
                if (contains_u64(out, nb, rbase + sparse_offs[j + 1])) bingo_hits++;
            }
        }
        for (int j = 0; j < 7; j++) {
            (void)predictor_observe_tid(p, 21, rbase + shuf[j], (j & 1), out, 16);
        }
    }
    double bingo_acc = 100.0 * (double)bingo_hits / (double)bingo_total;
    CHECK(bingo_acc >= 85.0, "Relocated Bingo sparse footprint failed: %.2f%%", bingo_acc);

    predictor_stats_t st;
    predictor_get_stats(p, &st);
    CHECK(st.dcpt_predictions > 0 && st.bingo_predictions > 0,
          "expected both DCPT (%" PRIu64 ") and Bingo (%" PRIu64 ") active",
          st.dcpt_predictions, st.bingo_predictions);
    predictor_destroy(p);
    printf("  [PASS] test_relocated_3d_stencil_and_bingo (DCPT shifted=+2GiB: %.2f%%, Bingo relocated: %.2f%%)\n",
           dcpt_acc, bingo_acc);
}

/* 6. 16 GiB (262,144-folio) large repeating graph (>90% accuracy!) + 2-branch graph fan-out */
static void test_16gib_large_graph_and_dual_branch(void) {
    const uint64_t N = 262144; /* 262,144 x 64 KiB = 16 GiB */
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 8, 16);
    CHECK(p != NULL, "16 GiB predictor create failed");

    predictor_stats_t st;
    predictor_get_stats(p, &st);
    CHECK(st.memory_bytes <= (size_t)(12.5 * 1024 * 1024),
          "RAM cap exceeded: %zu B (%.2f MiB) > 12.5 MiB",
          st.memory_bytes, (double)st.memory_bytes / (1024.0 * 1024.0));

    /* Also verify clamping when caller asks for oversized table_bits=24 */
    predictor_t *pclamp = predictor_create(PRED_POLICY_HYBRID_H4, N, 8, 24);
    CHECK(pclamp != NULL, "clamped create failed");
    predictor_stats_t stc;
    predictor_get_stats(pclamp, &stc);
    CHECK(stc.memory_bytes <= (size_t)(12.5 * 1024 * 1024),
          "table_bits=24 breached RAM cap: %zu B", stc.memory_bytes);
    predictor_destroy(pclamp);

    uint64_t *perm = malloc(N * sizeof(uint64_t));
    CHECK(perm != NULL, "malloc perm failed");
    for (uint64_t i = 0; i < N; i++) perm[i] = i;
    uint64_t rng = 0xabcdef9876543210ULL;
    for (uint64_t i = N - 1; i > 0; i--) {
        uint64_t j = splitmix64(&rng) % (i + 1);
        uint64_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    uint64_t out[16];
    /* Pass 1: train full 262,144-node graph */
    for (uint64_t i = 0; i < N; i++) {
        (void)predictor_observe_tid(p, 1, perm[i], 0, out, 8);
    }
    /* Pass 2: measure next-page hit rate */
    size_t hits = 0, checks = 0;
    for (uint64_t i = 0; i + 1 < N; i++) {
        size_t n = predictor_observe_tid(p, 1, perm[i], 0, out, 8);
        checks++;
        if (contains_u64(out, n, perm[i + 1])) hits++;
    }
    double acc = 100.0 * (double)hits / (double)checks;
    CHECK(acc >= 92.0, "16 GiB 262K-node graph accuracy too low: %.2f%% (need >=92%%)", acc);
    free(perm);
    predictor_destroy(p);

    /* 2-branch B-tree / graph fan-out test (node 100 alternates -> 5000 and -> 9000) */
    predictor_t *pb = predictor_create(PRED_POLICY_HYBRID_H4, 16384, 8, 12);
    for (int r = 0; r < 6; r++) {
        (void)predictor_observe_tid(pb, 1, 10, 0, out, 8);
        (void)predictor_observe_tid(pb, 1, 100, 0, out, 8);
        (void)predictor_observe_tid(pb, 1, (r & 1) ? 9000 : 5000, 0, out, 8);
        (void)predictor_observe_tid(pb, 1, 15000, 0, out, 8);
    }
    (void)predictor_observe_tid(pb, 1, 10, 0, out, 8);
    size_t nb = predictor_observe_tid(pb, 1, 100, 0, out, 8);
    CHECK(contains_u64(out, nb, 5000) && contains_u64(out, nb, 9000),
          "IGM-4 failed 2-branch prediction (nb=%zu)", nb);
    predictor_destroy(pb);

    /* Agentic 4-phase clustered-graph Pass-1 learning regression (matches bench_memtier WL_PHASE_SWITCH:
     * 4 disjoint 1,024-folio shuffled quarters = 4,096 pages). Proves throttled_rand NEVER halts
     * Pass-1 igm1_table learning mid-pass after 4 shadow trials! */
    const uint64_t AN = 4096;
    const uint64_t Q = AN / 4;
    uint64_t *aorder = malloc(AN * sizeof(uint64_t));
    CHECK(aorder != NULL, "malloc aorder failed");
    uint64_t arng = 0x7777111122223333ULL;
    for (uint64_t ph = 0; ph < 4; ph++) {
        uint64_t base = ph * Q;
        for (uint64_t i = 0; i < Q; i++) aorder[base + i] = base + i;
        for (uint64_t i = Q - 1; i > 0; i--) {
            uint64_t j = splitmix64(&arng) % (i + 1);
            uint64_t tmp = aorder[base + i];
            aorder[base + i] = aorder[base + j];
            aorder[base + j] = tmp;
        }
    }
    predictor_t *pag = predictor_create(PRED_POLICY_PREDICTIVE, AN, 16, 16);
    CHECK(pag != NULL, "agentic create failed");
    /* Pass 1: cold training (with writes, matching bench_memtier agentic_phases_rw) */
    for (uint64_t i = 0; i < AN; i++) {
        (void)predictor_observe_tid(pag, 1, aorder[i], 1, out, 16);
    }
    /* Pass 2: verify >=97% next-page hit rate across ALL 4 phases (0 Pass-1 training drop-off!) */
    size_t ag_hits = 0, ag_checks = 0;
    for (uint64_t i = 0; i + 1 < AN; i++) {
        size_t nag = predictor_observe_tid(pag, 1, aorder[i], 1, out, 16);
        if (i >= 8) {
            ag_checks++;
            if (contains_u64(out, nag, aorder[i + 1])) ag_hits++;
        }
    }
    double ag_acc = 100.0 * (double)ag_hits / (double)ag_checks;
    CHECK(ag_acc >= 97.0, "Agentic 4-phase clustered graph Pass-1 learning regressed: %.2f%% (<97%%)", ag_acc);
    free(aorder);
    predictor_destroy(pag);

    printf("  [PASS] test_16gib_large_graph_and_dual_branch (262,144-node graph=%.2f%%, agentic_4phase=%.2f%%, RAM=%.2f MiB, 2-branch=OK)\n",
           acc, ag_acc, (double)st.memory_bytes / (1024.0 * 1024.0));
}

/* 7. Regime flip: <=4-fault random throttle, 0 wasted steady random preds, <=8-fault zero-I/O recovery */
static void test_adversarial_regime_flip(void) {
    const uint64_t N = 65536;
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 16, 14);
    CHECK(p != NULL, "create failed");
    uint64_t out[16];
    uint64_t rng = 0x55aa33cc77119922ULL;

    /* Pre-train a 256-node Markov graph in [50000, 50256) */
    uint64_t mgraph[256];
    for (uint64_t i = 0; i < 256; i++) mgraph[i] = 50000 + i;
    for (uint64_t i = 255; i > 0; i--) {
        uint64_t j = splitmix64(&rng) % (i + 1);
        uint64_t t = mgraph[i]; mgraph[i] = mgraph[j]; mgraph[j] = t;
    }
    for (uint64_t i = 0; i < 256; i++) (void)predictor_observe_tid(p, 5, mgraph[i], 0, out, 16);

    /* Phase 1: Sequential (tid=1) locks at full depth */
    for (uint64_t i = 0; i < 200; i++) {
        (void)predictor_observe_tid(p, 1, 1000 + i, 0, out, 16);
    }
    predictor_stats_t st;
    predictor_get_stats(p, &st);
    CHECK(st.current_depth >= 4, "expected active depth before flip, got %u", st.current_depth);

    /* Phase 2: Abrupt flip to uniform random -> MUST throttle to depth=0 within <=4 faults! */
    int faults_to_throttle = -1;
    for (int f = 1; f <= 10; f++) {
        uint64_t rpg = splitmix64(&rng) % 40000;
        (void)predictor_observe_tid(p, 1, rpg, 0, out, 16);
        predictor_get_stats(p, &st);
        if (st.current_depth == 0) {
            faults_to_throttle = f;
            break;
        }
    }
    CHECK(faults_to_throttle > 0 && faults_to_throttle <= 4,
          "regime-flip throttle too slow: %d faults (limit <=4)", faults_to_throttle);

    /* Phase 2b: 500 more uniform-random faults -> MUST emit strictly 0 wasted reads (Zero-I/O Shadow)! */
    size_t wasted_during_random = 0;
    for (int f = 0; f < 500; f++) {
        uint64_t rpg = splitmix64(&rng) % 40000;
        wasted_during_random += predictor_observe_tid(p, 1, rpg, 0, out, 16);
    }
    CHECK(wasted_during_random == 0,
          "Zero-I/O shadow probing leaked %zu wasted predictions during random!", wasted_during_random);

    /* Phase 3: Flip back to sequential -> MUST recover via Zero-I/O Shadow within <=8 faults! */
    int faults_to_recover_seq = -1;
    for (int f = 1; f <= 16; f++) {
        size_t n = predictor_observe_tid(p, 1, 20000 + (uint64_t)f, 0, out, 16);
        if (n >= 4) {
            faults_to_recover_seq = f;
            break;
        }
    }
    CHECK(faults_to_recover_seq > 0 && faults_to_recover_seq <= 8,
          "random->seq recovery too slow: %d faults (limit <=8)", faults_to_recover_seq);

    /* Phase 4: Flip to random again, throttle, then flip to learned Markov -> recover in <=8 faults! */
    for (int f = 0; f < 10; f++) {
        (void)predictor_observe_tid(p, 1, splitmix64(&rng) % 40000, 0, out, 16);
    }
    predictor_get_stats(p, &st);
    CHECK(st.current_depth == 0, "second throttle failed: depth=%u", st.current_depth);

    int faults_to_recover_mkv = -1;
    for (int f = 1; f <= 16; f++) {
        size_t n = predictor_observe_tid(p, 1, mgraph[f], 0, out, 16);
        if (n >= 4) {
            faults_to_recover_mkv = f;
            break;
        }
    }
    CHECK(faults_to_recover_mkv > 0 && faults_to_recover_mkv <= 8,
          "random->Markov recovery too slow: %d faults (limit <=8)", faults_to_recover_mkv);

    predictor_get_stats(p, &st);
    CHECK(st.shadow_probes > 0 && st.shadow_hits >= 6,
          "shadow probe telemetry missing: probes=%" PRIu64 " hits=%" PRIu64,
          st.shadow_probes, st.shadow_hits);

    predictor_destroy(p);
    printf("  [PASS] test_adversarial_regime_flip (throttle=%d faults, random_wasted=0, seq_rec=%d, mkv_rec=%d)\n",
           faults_to_throttle, faults_to_recover_seq, faults_to_recover_mkv);
}

/* 8. MOCKINGJAY-NVMe Scan-Resistant Eviction Ordering (Zipf hot roots vs streaming scan + aging) */
static void test_mockingjay_zipf_vs_scan_eviction(void) {
    const uint64_t N = 16384;
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 8, 12);
    CHECK(p != NULL, "create failed");
    uint64_t out[8];

    /* Train 64 hot unpredictable Zipf roots [0..63] via note_hit while tid=2 streams [4096..8191] */
    uint64_t rng = 0x1122334455667788ULL;
    for (uint64_t step = 0; step < 4096; step++) {
        /* Hot root hits (unpredictable, high frequency) */
        uint64_t root = splitmix64(&rng) % 64;
        predictor_note_hit(p, 1, root, 0);
        uint64_t root2 = splitmix64(&rng) % 64;
        predictor_note_hit(p, 1, root2, 0);
        /* Concurrent streaming scan (single-touch, prefetchable) */
        (void)predictor_observe_tid(p, 2, 4096 + step, 0, out, 8);
    }

    int32_t max_hot_prio = INT32_MIN;
    int64_t sum_hot = 0;
    for (uint64_t pg = 0; pg < 64; pg++) {
        int32_t pr = predictor_evict_priority(p, pg);
        if (pr > max_hot_prio) max_hot_prio = pr;
        sum_hot += pr;
    }

    int32_t min_scan_prio = INT32_MAX;
    int64_t sum_scan = 0;
    for (uint64_t pg = 7936; pg < 8192; pg++) {
        int32_t pr = predictor_evict_priority(p, pg);
        if (pr < min_scan_prio) min_scan_prio = pr;
        sum_scan += pr;
    }

    double avg_hot = (double)sum_hot / 64.0;
    double avg_scan = (double)sum_scan / 256.0;
    CHECK(max_hot_prio < min_scan_prio,
          "Mockingjay failed strict scan separation: max_hot=%d >= min_scan=%d (avg_hot=%.1f, avg_scan=%.1f)",
          max_hot_prio, min_scan_prio, avg_hot, avg_scan);
    CHECK(avg_scan - avg_hot > 3000.0,
          "Mockingjay margin too narrow: avg_scan=%.1f - avg_hot=%.1f", avg_scan, avg_hot);

    predictor_destroy(p);
    printf("  [PASS] test_mockingjay_zipf_vs_scan_eviction (max_hot=%d < min_scan=%d, avg_hot=%.0f vs avg_scan=%.0f)\n",
           max_hot_prio, min_scan_prio, avg_hot, avg_scan);
}

/* 8b. Policy variants (NONE/READAHEAD), periodic 3/4-stride, dirty-ratio decay, 512-TID LRU churn, Mockingjay ABA aging */
static void test_policies_dirty_decay_512tid_and_aba_aging(void) {
    uint64_t out[16];

    /* PRED_POLICY_NONE: always 0 predictions, minimal memory */
    predictor_t *pnone = predictor_create(PRED_POLICY_NONE, 1024, 16, 16);
    CHECK(pnone != NULL, "NONE create failed");
    predictor_stats_t stn;
    predictor_get_stats(pnone, &stn);
    CHECK(stn.current_depth == 0 && stn.memory_bytes < 512 * 1024, "NONE bloated: %zu B", stn.memory_bytes);
    for (uint64_t i = 0; i < 64; i++) {
        CHECK(predictor_observe_tid(pnone, 1, i, 0, out, 16) == 0, "NONE emitted predictions!");
    }
    predictor_destroy(pnone);

    /* PRED_POLICY_READAHEAD: exact +1..+W with clean boundary clamp at num_pages - 1 */
    predictor_t *pra = predictor_create(PRED_POLICY_READAHEAD, 100, 8, 12);
    CHECK(pra != NULL, "READAHEAD create failed");
    size_t nra = predictor_observe_tid(pra, 1, 97, 0, out, 8);
    CHECK(nra == 2 && out[0] == 98 && out[1] == 99, "READAHEAD clamp failed: n=%zu", nra);
    CHECK(predictor_observe_tid(pra, 1, 99, 0, out, 8) == 0, "READAHEAD past end");
    predictor_destroy(pra);

    /* Periodic 3-step stride (+1, +1, +62) + dirty EWMA rise & decay (no stuck-dirty!) */
    predictor_t *p3 = predictor_create(PRED_POLICY_HYBRID_H4, 16384, 8, 12);
    uint64_t cur = 100;
    const int64_t pat3[3] = {1, 1, 62};
    size_t p3_hits = 0, p3_checks = 0;
    uint64_t prev_out[8];
    size_t prev_n = 0;
    for (int i = 0; i < 120; i++) {
        if (i >= 10) {
            p3_checks++;
            if (contains_u64(prev_out, prev_n, cur)) p3_hits++;
        }
        /* First 60 steps writes, next 60 steps read-only */
        prev_n = predictor_observe_tid(p3, 33, cur, (i < 60), prev_out, 8);
        if (i == 59) {
            float dr_hot = predictor_stream_dirty_ratio(p3, 33);
            CHECK(dr_hot > 0.90f, "dirty EWMA did not rise: %.3f", dr_hot);
        }
        cur = (uint64_t)((int64_t)cur + pat3[i % 3]);
    }
    float dr_cool = predictor_stream_dirty_ratio(p3, 33);
    CHECK(dr_cool < 0.05f, "dirty EWMA stuck high after RO switch: %.3f", dr_cool);
    double p3_acc = 100.0 * (double)p3_hits / (double)p3_checks;
    CHECK(p3_acc >= 98.0, "periodic 3-stride failed: %.2f%%", p3_acc);

    /* 512-TID churn exceeding 256-slot TID table (tests set-associative LRU eviction cleanly) */
    for (uint32_t t = 1; t <= 512; t++) {
        for (uint64_t step = 0; step < 6; step++) {
            (void)predictor_observe_tid(p3, t, (uint64_t)t * 16ULL + step, (int)(t & 1u), out, 8);
        }
    }
    predictor_destroy(p3);

    /* Mockingjay ABA phase-shift aging: old hot [0..31] goes cold, new hot [200..231] overtakes! */
    predictor_t *pa = predictor_create(PRED_POLICY_HYBRID_H4, 16384, 8, 12);
    uint64_t rng = 0x9999888877776666ULL;
    /* Phase A: hammer [0..31] */
    for (int i = 0; i < 4000; i++) {
        predictor_note_hit(pa, 1, splitmix64(&rng) % 32, 0);
    }
    /* Phase B: stop touching [0..31], hammer [200..231] + advance ticks across aging epochs */
    for (int i = 0; i < 40000; i++) {
        predictor_note_hit(pa, 1, 200 + (splitmix64(&rng) % 32), 0);
        if ((i & 3) == 0) {
            (void)predictor_observe_tid(pa, 2, 4000 + (uint64_t)(i % 8000), 0, out, 8);
        }
    }
    int64_t sum_old = 0, sum_new = 0;
    for (uint64_t i = 0; i < 32; i++) {
        sum_old += predictor_evict_priority(pa, i);
        sum_new += predictor_evict_priority(pa, 200 + i);
    }
    CHECK(sum_new < sum_old,
          "Mockingjay ABA aging failed: new_hot avg=%.1f >= stale_old avg=%.1f",
          (double)sum_new / 32.0, (double)sum_old / 32.0);
    predictor_destroy(pa);

    printf("  [PASS] test_policies_dirty_decay_512tid_and_aba_aging (p3=%.1f%%, dr_cool=%.3f, 512-TID=OK, ABA new=%.0f < old=%.0f)\n",
           p3_acc, dr_cool, (double)sum_new / 32.0, (double)sum_old / 32.0);
}

/* 8c. M9 regression: max_depth=64, max_out=64, DCPT dual-branch arm 7 must NEVER overflow out_pages[64]!
 * Also verifies DS2 A2: advance_sentinel_tid without predicted_prev / active wave never inflates depth. */
static void test_m9_dcpt_depth64_and_sentinel_guard(void) {
    const uint64_t N = 262144;
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 64, 16);
    CHECK(p != NULL, "M9 predictor create failed");

    /* Train a 7-delta strictly-advancing stencil (period 7 > Tier 0 max period 4 -> pure Tier 1 DCPT,
     * all positive distinct deltas so a 64-step chain visits 64 unique pages without hitting already_emitted!).
     * Also inject a secondary branch (d2 = +29, conf2 >= 2) from the (+19, +7, +13) context
     * so when arm 7 (dual_branch=1) triggers at want==64, step==0 emits 2 candidates! */
    const int64_t stencil[7] = {3, 5, 11, 2, 19, 7, 13};
    uint64_t tmp_out[64];
    uint64_t cur = 2000;
    for (int cell = 0; cell < 40; cell++) {
        for (int k = 0; k < 7; k++) {
            (void)predictor_observe_tid(p, 10, cur, 0, tmp_out, 64);
            cur = (uint64_t)((int64_t)cur + stencil[k]);
        }
    }
    /* Train secondary branch d2 = +29 after context (+19, +7, +13) four times on separate TID. */
    for (int r = 0; r < 4; r++) {
        uint64_t base = 40000 + (uint64_t)r * 2000ULL;
        (void)predictor_observe_tid(p, 12, base, 0, tmp_out, 64);
        (void)predictor_observe_tid(p, 12, base + 19ULL, 0, tmp_out, 64);
        (void)predictor_observe_tid(p, 12, base + 19ULL + 7ULL, 0, tmp_out, 64);
        (void)predictor_observe_tid(p, 12, base + 19ULL + 7ULL + 13ULL, 0, tmp_out, 64);
        (void)predictor_observe_tid(p, 12, base + 19ULL + 7ULL + 13ULL + 29ULL, 0, tmp_out, 64);
    }

    /* Guarded output buffer with canary sentinels immediately before & after out[64]. */
    struct {
        uint64_t lo[8];
        uint64_t out[64];
        uint64_t hi[8];
    } guarded;
    const uint64_t CANARY = 0xa5a55a5adeadbeefULL;
    for (int i = 0; i < 8; i++) {
        guarded.lo[i] = CANARY ^ (uint64_t)i;
        guarded.hi[i] = CANARY ^ (uint64_t)(i + 16);
    }

    /* Run shifted region (+100000 folios, 100% unseen by IGM-4 -> forces Tier 1 DCPT) for 16,000 steps.
     * Give positive feedback every 3rd step so current_depth ramps to 64 and (tick & 15) == 0
     * repeatedly exercises bandit_choose_arm() including arm 7 (dual_branch=1)! */
    uint64_t cur2 = 100000;
    size_t max_emitted = 0;
    size_t dual_branch_at_64 = 0;
    for (int step = 0; step < 16000; step++) {
        int k = step % 7;
        size_t n = predictor_observe_tid(p, 11, cur2, 0, guarded.out, 64);
        CHECK(n <= 64, "M9 overflow: emitted %zu > max_out 64 at step %d!", n, step);
        for (int i = 0; i < 8; i++) {
            CHECK(guarded.lo[i] == (CANARY ^ (uint64_t)i),
                  "M9 underflow corrupted guard.lo[%d] at step %d!", i, step);
            CHECK(guarded.hi[i] == (CANARY ^ (uint64_t)(i + 16)),
                  "M9 stack overflow corrupted guard.hi[%d] at step %d!", i, step);
        }
        if (n > max_emitted) max_emitted = n;
        if (k == 0 && n == 64 && guarded.out[0] == cur2 + 3ULL && guarded.out[1] == cur2 + 29ULL) {
            dual_branch_at_64++;
        }
        if ((step % 3) == 0) {
            predictor_feedback_tid(p, 11, 1);
        }
        cur2 = (uint64_t)((int64_t)cur2 + stencil[k]);
    }
    CHECK(max_emitted == 64, "M9 test did not reach depth 64 (max_emitted=%zu)", max_emitted);
    CHECK(dual_branch_at_64 > 0,
          "M9 test vacuous: dual-branch arm 7 never fired at depth 64!");
    predictor_destroy(p);

    /* DS2 A2: advance_sentinel_tid with invalid predicted_prev (UINT64_MAX) or no active wave
     * must NOT falsely credit a wave hit or revive a throttled stream. */
    predictor_t *ps = predictor_create(PRED_POLICY_HYBRID_H4, 4096, 16, 12);
    CHECK(ps != NULL, "DS2 A2 create failed");
    uint64_t out[16];
    for (int i = 0; i < 32; i++) {
        predictor_feedback_tid(ps, 77, 0);
    }
    predictor_stats_t st;
    predictor_get_stats(ps, &st);
    CHECK(st.current_depth == 0, "expected throttled depth=0, got %u", st.current_depth);
    size_t ns = predictor_advance_sentinel_tid(ps, 77, 100, UINT64_MAX, 0, out, 16);
    CHECK(ns == 0, "throttled sentinel with no prev should emit 0, got %zu", ns);
    predictor_get_stats(ps, &st);
    CHECK(st.current_depth == 0, "DS2 A2: sentinel without prev/wave inflated depth to %u", st.current_depth);
    predictor_destroy(ps);

    printf("  [PASS] test_m9_dcpt_depth64_and_sentinel_guard (max_emit=%zu, dual_branch@64=%zu, canaries=OK, A2=OK)\n",
           max_emitted, dual_branch_at_64);
}

/* 8d. M11/M12/M13 & BUG-subsys-2/3/4 regressions:
 *  - IGM-4 & DCPT saturation lock-in recovery on 2-phase and 3-phase shifts
 *  - Period-7 DCPT sentinel waves & Bingo region-delta sync across sentinel jumps
 *  - LA57 45-bit & 62-bit IGM-4 transitions (no 40-bit blackout)
 *  - Mockingjay 60-bit non-aliasing + feedback_tid no phantom last_pg=0 valid */
static uint64_t test_mix64_mirror(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void test_m11_m12_m13_subsys_regressions(void) {
    uint64_t out[16];

    /* 1. M11a (BUG-subsys-2a): IGM-4 ca==7 saturation lock-in recovery (2-phase & 3-phase shift) */
    {
        predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, 65536, 8, 14);
        CHECK(p != NULL, "M11a create failed");
        const uint64_t cyc1[8] = {1000, 4100, 9200, 15300, 22400, 31500, 42600, 55700};
        const uint64_t cyc2[8] = {1000, 4100, 9200, 15300, 61000, 31500, 42600, 55700};
        const uint64_t cyc3[8] = {1000, 4100, 9200, 15300, 49000, 31500, 42600, 55700};

        for (int pass = 0; pass < 12; pass++) {
            for (int i = 0; i < 8; i++) (void)predictor_observe_tid(p, 1, cyc1[i], 0, out, 8);
        }
        size_t hits2 = 0, checks2 = 0;
        for (int pass = 0; pass < 60; pass++) {
            for (int i = 0; i < 8; i++) {
                size_t n = predictor_observe_tid(p, 1, cyc2[i], 0, out, 8);
                if (pass >= 15 && i == 3) {
                    checks2++;
                    if (n > 0 && out[0] == 61000) hits2++;
                }
            }
        }
        CHECK(hits2 == checks2, "M11a IGM-4 2-phase shift locked in: %zu/%zu", hits2, checks2);

        size_t hits3 = 0, checks3 = 0;
        for (int pass = 0; pass < 60; pass++) {
            for (int i = 0; i < 8; i++) {
                size_t n = predictor_observe_tid(p, 1, cyc3[i], 0, out, 8);
                if (pass >= 15 && i == 3) {
                    checks3++;
                    if (n > 0 && out[0] == 49000) hits3++;
                }
            }
        }
        CHECK(hits3 == checks3, "M11a IGM-4 3-phase shift locked in: %zu/%zu", hits3, checks3);
        predictor_destroy(p);
    }

    /* 2. M11b (BUG-subsys-2b): DCPT conf1==15 saturation lock-in recovery */
    {
        predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, 524288, 8, 14);
        CHECK(p != NULL, "M11b create failed");
        const int64_t s1[7] = {3, 5, 11, 2, 19, 7, 13};
        const int64_t s2[7] = {3, 5, 11, 23, 31, 41, 53};
        uint64_t cur = 1000;
        for (int cell = 0; cell < 20; cell++) {
            for (int k = 0; k < 7; k++) {
                (void)predictor_observe_tid(p, 1, cur, 0, out, 8);
                cur += (uint64_t)s1[k];
            }
        }
        cur = 50000;
        for (int cell = 0; cell < 40; cell++) {
            for (int k = 0; k < 7; k++) {
                (void)predictor_observe_tid(p, 2, cur, 0, out, 8);
                cur += (uint64_t)s2[k];
            }
        }
        cur = 250000;
        size_t k3_hits = 0, k3_checks = 0;
        for (int cell = 0; cell < 30; cell++) {
            for (int k = 0; k < 7; k++) {
                size_t n = predictor_observe_tid(p, 3, cur, 0, out, 8);
                uint64_t next_pg = cur + (uint64_t)s2[k];
                if (cell >= 3 && k == 3) {
                    k3_checks++;
                    if (n > 0 && out[0] == next_pg) k3_hits++;
                }
                cur = next_pg;
            }
        }
        CHECK(k3_hits == k3_checks, "M11b DCPT phase shift locked in: %zu/%zu", k3_hits, k3_checks);
        predictor_destroy(p);
    }

    /* 3. M12 (BUG-subsys-3): Period-7 DCPT stencil across 10 consecutive sentinel waves */
    {
        predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, 262144, 8, 14);
        CHECK(p != NULL, "M12 create failed");
        const int64_t st7[7] = {3, 5, 11, 2, 19, 7, 13};
        uint64_t cur = 1000;
        for (int cell = 0; cell < 40; cell++) {
            for (int k = 0; k < 7; k++) {
                (void)predictor_observe_tid(p, 1, cur, 0, out, 8);
                cur += (uint64_t)st7[k];
            }
        }
        uint64_t seq[64];
        seq[0] = 100000;
        for (int i = 0; i < 63; i++) seq[i + 1] = seq[i] + (uint64_t)st7[i % 7];

        (void)predictor_observe_tid(p, 2, seq[0], 0, out, 4);
        (void)predictor_observe_tid(p, 2, seq[1], 0, out, 4);
        (void)predictor_observe_tid(p, 2, seq[2], 0, out, 4);
        size_t n = predictor_observe_tid(p, 2, seq[3], 0, out, 4);
        CHECK(n == 4 && out[0] == seq[4] && out[1] == seq[5] && out[2] == seq[6] && out[3] == seq[7],
              "M12 Wave 1 mismatch");

        int idx = 7;
        for (int wave = 2; wave <= 11; wave++) {
            uint64_t wout[8] = {0};
            size_t wn = predictor_advance_sentinel_tid(p, 2, seq[idx], seq[idx - 1], 0, wout, 4);
            CHECK(wn == 4 &&
                  wout[0] == seq[idx + 1] && wout[1] == seq[idx + 2] &&
                  wout[2] == seq[idx + 3] && wout[3] == seq[idx + 4],
                  "M12 Wave %d sentinel desync at idx=%d: got [%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "] "
                  "expected [%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
                  wave, idx, wout[0], wout[1], wout[2], wout[3],
                  seq[idx + 1], seq[idx + 2], seq[idx + 3], seq[idx + 4]);
            idx += 4;
        }
        predictor_destroy(p);
    }

    /* 4. M13 (BUG-arch-6a): LA57 45-bit & 62-bit IGM-4 transitions (zero 40-bit blackout!) */
    {
        /* LA57 4 KiB folio space: num_pages = 2^45, graph above 2^44 */
        const uint64_t LA57_NP = (1ULL << 45);
        predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, LA57_NP, 8, 14);
        CHECK(p != NULL, "M13 LA57 create failed");
        const size_t G = 512;
        uint64_t g[512];
        uint64_t rng = 0x4545454512345678ULL;
        uint64_t base_hi = (1ULL << 44) + 0x12345600ULL;
        for (size_t i = 0; i < G; i++) g[i] = base_hi + (uint64_t)i * 509ULL;
        for (size_t i = G - 1; i > 0; i--) {
            size_t j = (size_t)(splitmix64(&rng) % (i + 1));
            uint64_t t = g[i]; g[i] = g[j]; g[j] = t;
        }
        for (size_t i = 0; i < G; i++) (void)predictor_observe_tid(p, 1, g[i], 0, out, 8);
        size_t hits = 0, checks = 0;
        for (size_t i = 0; i + 1 < G; i++) {
            size_t n = predictor_observe_tid(p, 1, g[i], 0, out, 8);
            if (i >= 8) {
                checks++;
                if (contains_u64(out, n, g[i + 1])) hits++;
            }
        }
        double acc45 = 100.0 * (double)hits / (double)checks;
        CHECK(acc45 >= 95.0, "M13 LA57 45-bit IGM-4 blackout: acc=%.2f%%", acc45);
        predictor_destroy(p);

        /* Full 62-bit INT64_MAX folio space: graph above 2^60 */
        predictor_t *p62 = predictor_create(PRED_POLICY_HYBRID_H4, (uint64_t)INT64_MAX, 8, 14);
        CHECK(p62 != NULL, "M13 62-bit create failed");
        uint64_t g62[128];
        uint64_t base62 = (1ULL << 60) + 0x98765400ULL;
        for (size_t i = 0; i < 128; i++) g62[i] = base62 + (uint64_t)i * 773ULL;
        for (size_t i = 127; i > 0; i--) {
            size_t j = (size_t)(splitmix64(&rng) % (i + 1));
            uint64_t t = g62[i]; g62[i] = g62[j]; g62[j] = t;
        }
        for (size_t i = 0; i < 128; i++) (void)predictor_observe_tid(p62, 1, g62[i], 0, out, 8);
        size_t h62 = 0, c62 = 0;
        for (size_t i = 0; i + 1 < 128; i++) {
            size_t n = predictor_observe_tid(p62, 1, g62[i], 0, out, 8);
            if (i >= 8) {
                c62++;
                if (contains_u64(out, n, g62[i + 1])) h62++;
            }
        }
        double acc62 = 100.0 * (double)h62 / (double)c62;
        CHECK(acc62 >= 95.0, "M13 62-bit IGM-4 failed: acc=%.2f%%", acc62);
        predictor_destroy(p62);
    }

    /* 5. BUG-subsys-4: Mockingjay 60-bit non-aliasing + feedback_tid does not fake last_pg=0 */
    {
        predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, (uint64_t)INT64_MAX, 8, 10);
        CHECK(p != NULL, "BUG-subsys-4 create failed");
        uint64_t p_hot = 0, p_cold = 0;
        for (uint64_t base = 1; base < 200000; base++) {
            uint32_t s_hot = (uint32_t)(test_mix64_mirror(base + 0x7f4a7c159e3779b9ULL) & 8191ULL);
            uint64_t cand = base | (3ULL << 60);
            uint32_t s_cold = (uint32_t)(test_mix64_mirror(cand + 0x7f4a7c159e3779b9ULL) & 8191ULL);
            if (s_hot == s_cold) {
                p_hot = base;
                p_cold = cand;
                break;
            }
        }
        CHECK(p_hot != 0 && p_cold != 0, "failed to find colliding 60-bit pair");
        for (int i = 0; i < 60; i++) predictor_note_hit(p, 1, p_hot, 0);
        int32_t prio_hot = predictor_evict_priority(p, p_hot);
        int32_t prio_cold = predictor_evict_priority(p, p_cold);
        CHECK(prio_hot < -10000, "p_hot not hot: %d", prio_hot);
        CHECK(prio_cold >= 0, "BUG-subsys-4: never-touched 60-bit p_cold aliased to p_hot (prio=%d)!", prio_cold);

        /* feedback_tid on uninitialized TID must NOT mark substream valid with phantom last_pg==0! */
        predictor_feedback_tid(p, 555, 1);
        (void)predictor_observe_tid(p, 555, 500, 0, out, 8);
        (void)predictor_observe_tid(p, 555, 505, 0, out, 8);
        size_t nf = predictor_observe_tid(p, 555, 510, 0, out, 8);
        CHECK(nf >= 2 && out[0] == 515 && out[1] == 520,
              "feedback_tid phantom last_pg=0 broke fresh stride: nf=%zu out[0]=%" PRIu64,
              nf, nf ? out[0] : 0);
        predictor_destroy(p);
    }

    printf("  [PASS] test_m11_m12_m13_subsys_regressions (IGM4/DCPT phase-shift, period-7 sentinel, LA57/62b, 60b-MJ)\n");
}

/* 8e. Phase 3 Slice 2 regressions: pruned RAM budget, 6-arm bandit max_depth=1 boundary,
 * sentinel Bingo region-delta transition, and stats reset preserving memory_bytes. */
static void test_p3s2_pruned_ram_bandit_and_sentinel_bingo(void) {
    uint64_t out[16];

    /* 1. Pruned RAM footprint strictly below pre-prune 12.18 MiB + stats reset preservation. */
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, 262144, 16, 16);
    CHECK(p != NULL, "P3S2 create failed");
    predictor_stats_t st0, st1;
    predictor_get_stats(p, &st0);
    CHECK(st0.memory_bytes > 0 && st0.memory_bytes <= 12500000u,
          "P3S2 pruned RAM regressed: %zu B (> 12.5 MB / 11.92 MiB)", st0.memory_bytes);
    (void)predictor_observe_tid(p, 1, 10, 0, out, 16);
    predictor_reset_stats(p);
    predictor_get_stats(p, &st1);
    CHECK(st1.observations == 0 && st1.memory_bytes == st0.memory_bytes &&
          st1.current_depth == st0.current_depth,
          "P3S2 reset_stats lost memory_bytes (%zu vs %zu) or depth (%u vs %u)",
          st1.memory_bytes, st0.memory_bytes, st1.current_depth, st0.current_depth);
    predictor_destroy(p);

    /* 2. Bandit 6-arm max_depth=1 boundary (arm 0 fallback must stay bounded to 1). */
    predictor_t *p1 = predictor_create(PRED_POLICY_HYBRID_H4, 4096, 1, 12);
    CHECK(p1 != NULL, "P3S2 max_depth=1 create failed");
    size_t hits_d1 = 0;
    for (uint64_t i = 0; i < 128; i++) {
        size_t n = predictor_observe_tid(p1, 5, 100 + i, 0, out, 16);
        CHECK(n <= 1, "P3S2 max_depth=1 emitted %zu > 1 at step %" PRIu64, n, i);
        if (i >= 4 && n == 1 && out[0] == 100 + i + 1) hits_d1++;
        if ((i & 3u) == 0) predictor_feedback_tid(p1, 5, 1);
    }
    CHECK(hits_d1 >= 120, "P3S2 max_depth=1 stride accuracy too low: %zu/124", hits_d1);
    predictor_destroy(p1);

    /* 3. Sentinel Bingo region-delta sync across fresh 4 MiB region entry. */
    predictor_t *pb = predictor_create(PRED_POLICY_HYBRID_H4, 131072, 8, 14);
    CHECK(pb != NULL, "P3S2 sentinel Bingo create failed");
    const uint8_t offs[6] = {0, 5, 13, 29, 41, 55};
    uint64_t rng = 0x3141592653589793ULL;
    for (uint64_t reg = 30; reg < 46; reg++) {
        uint64_t rbase = reg << 6;
        uint8_t shuf[5] = {5, 13, 29, 41, 55};
        for (int i = 4; i > 0; i--) {
            int j = (int)(splitmix64(&rng) % (uint64_t)(i + 1));
            uint8_t t = shuf[i]; shuf[i] = shuf[j]; shuf[j] = t;
        }
        (void)predictor_observe_tid(pb, 9, rbase + offs[0], 0, out, 8);
        for (int j = 0; j < 5; j++) (void)predictor_observe_tid(pb, 9, rbase + shuf[j], 0, out, 8);
    }
    /* Enter unseen region 900 via sentinel with predicted_prev in region 899 (rdelta = +1). */
    (void)predictor_observe_tid(pb, 10, (899ULL << 6) + 0ULL, 0, out, 8);
    size_t nsb = predictor_advance_sentinel_tid(pb, 10, (900ULL << 6) + 0ULL,
                                                (899ULL << 6) + 55ULL, 0, out, 8);
    size_t sb_hits = 0;
    for (int j = 1; j < 6; j++) {
        if (contains_u64(out, nsb, (900ULL << 6) + offs[j])) sb_hits++;
    }
    CHECK(sb_hits >= 4, "P3S2 sentinel Bingo region-delta sync failed: %zu/5 hits (nsb=%zu)", sb_hits, nsb);
    predictor_destroy(pb);

    printf("  [PASS] test_p3s2_pruned_ram_bandit_and_sentinel_bingo (RAM=%zu B, d1=%zu/124, sent_bingo=%zu/5)\n",
           st0.memory_bytes, hits_d1, sb_hits);
}

/* 9. Latency & Bounded Memory Benchmark (< 200 ns/fault on Zen 5, <= 12.5 MiB) */
static void test_latency_and_memory_envelope(void) {
    const uint64_t N = 262144;
    predictor_t *p = predictor_create(PRED_POLICY_HYBRID_H4, N, 16, 16);
    CHECK(p != NULL, "create failed");

    predictor_stats_t st;
    predictor_get_stats(p, &st);
    double mib = (double)st.memory_bytes / (1024.0 * 1024.0);
    CHECK(st.memory_bytes <= (size_t)(12.5 * 1024 * 1024),
          "Memory cap violated: %.3f MiB > 12.5 MiB", mib);

    const size_t ITERS = 200000;
    uint64_t out[16];
    volatile uint64_t sink = 0;
    uint64_t rng = 0xdeadbeefcafebabeULL;

    /* Warm up 10,000 ops */
    for (size_t i = 0; i < 10000; i++) {
        uint32_t tid = 1u + (uint32_t)(i & 7u);
        uint64_t pg = (tid <= 4u) ? ((i * 7ULL) % N) : (splitmix64(&rng) % N);
        sink += predictor_observe_tid(p, tid, pg, (tid & 1u), out, 16);
    }

    double t0 = now_ns();
    double c0 = now_cpu_ns();
    for (size_t i = 0; i < ITERS; i++) {
        uint32_t tid = 1u + (uint32_t)(i & 7u);
        uint64_t pg = (tid <= 4u) ? ((i * 7ULL) % N) : (splitmix64(&rng) % N);
        size_t n = predictor_observe_tid(p, tid, pg, (tid & 1u), out, 16);
        sink += n ? out[0] : 0;
    }
    double dt_ns = now_ns() - t0;
    double cpu_dt_ns = now_cpu_ns() - c0;
    double ns_per_op = dt_ns / (double)ITERS;
    double cpu_ns_per_op = cpu_dt_ns / (double)ITERS;
    (void)sink;

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    CHECK(ns_per_op < 200.0, "Critical-path latency too slow: wall=%.1f ns/fault cpu=%.1f ns/fault (limit <200 ns)",
          ns_per_op, cpu_ns_per_op);
#endif

    predictor_destroy(p);
    printf("  [PASS] test_latency_and_memory_envelope (RAM=%zu B (%.2f MiB) <= 13107200 B, wall=%.1f ns/fault, cpu=%.1f ns/fault)\n",
           st.memory_bytes, mib, ns_per_op, cpu_ns_per_op);
}

int main(void) {
    printf("Running Wave 1A+2C HYBRID-H4 + MOCKINGJAY-NVMe Predictor Suite...\n");
    test_ce6_ce11_and_boundaries();
    test_v1_compat_and_modular_wrap();
    test_mt8_mixed_no_poisoning();
    test_st_4stream_daxpy();
    test_relocated_3d_stencil_and_bingo();
    test_16gib_large_graph_and_dual_branch();
    test_adversarial_regime_flip();
    test_mockingjay_zipf_vs_scan_eviction();
    test_policies_dirty_decay_512tid_and_aba_aging();
    test_m9_dcpt_depth64_and_sentinel_guard();
    test_m11_m12_m13_subsys_regressions();
    test_p3s2_pruned_ram_bandit_and_sentinel_bingo();
    test_latency_and_memory_envelope();
    printf("ALL PREDICTOR TESTS PASSED.\n");
    return 0;
}
