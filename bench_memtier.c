#define _GNU_SOURCE
#include "tier_arena.h"
#include "test_util.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Real PCIe 5.0 NVMe O_DIRECT benchmark comparing:
 *   1. all_dram   : 100% physical RAM upper bound
 *   2. reactive   : PRED_POLICY_NONE (classic demand swap, 0 prefetch)
 *   3. readahead  : PRED_POLICY_READAHEAD (classic OS fixed linear +16 readahead)
 *   4. predictive : PRED_POLICY_PREDICTIVE (first-principles Stride+Markov+Sentinel+Adaptive)
 *
 * All backing files are materialized with non-zero bytes + fdatasync before timing
 * so ext4 unwritten-extent zeroing cannot bypass real NVMe reads.
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Realistic per-folio compute kernel: read/accumulate across the 64 KiB folio
 * (~2-5 us per folio in DRAM, simulating analytics / physics stencil / agent context scan). */
static uint64_t touch_folio(uint64_t *pg, size_t wpp, int do_write, uint64_t pass_tag, uint32_t compute_iters) {
    uint64_t acc = 0;
    for (size_t i = 0; i < wpp; i += 8) {
        acc += pg[i] * 3ULL + 1ULL;
    }
    if (compute_iters > 0) {
        uint64_t x = acc ^ pass_tag;
        for (uint32_t c = 0; c < compute_iters; c++) {
            x = (x * 6364136223846793005ULL + 1442695040888963407ULL) ^ (x >> 17);
        }
        acc += x;
    }
    if (do_write) {
        pg[0] = acc ^ pass_tag;
    }
    return acc;
}

typedef enum {
    WL_SEQ_SWEEP = 0,     /* Sequential / strided scientific array sweep */
    WL_STRIDE_2D = 1,     /* Non-unit strided sweep (+7 mod N): breaks linear +1 readahead */
    WL_MARKOV_GRAPH = 2,  /* Repeating irregular pointer-chasing graph: Markov shines! */
    WL_PHASE_SWITCH = 3,  /* Multi-phase agentic working-set switch (cold -> hot -> cold) */
    WL_UNIFORM_RAND = 4,  /* Adversarial uniform random: tests adaptive throttling honesty */
} workload_t;

static const char *workload_name(workload_t w) {
    switch (w) {
    case WL_SEQ_SWEEP: return "seq_sweep_ro";
    case WL_STRIDE_2D: return "stride7_rw";
    case WL_MARKOV_GRAPH: return "markov_graph_ro";
    case WL_PHASE_SWITCH: return "agentic_phases_rw";
    case WL_UNIFORM_RAND: return "uniform_random_ro";
    }
    return "?";
}

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t *build_order(workload_t wl, uint64_t num_pages, uint64_t *out_len) {
    uint64_t len = num_pages;
    uint64_t *order = malloc(len * sizeof(uint64_t));
    if (!order) abort();

    if (wl == WL_SEQ_SWEEP) {
        for (uint64_t i = 0; i < len; i++) order[i] = i;
    } else if (wl == WL_STRIDE_2D) {
        /* Pick smallest stride >= 7 coprime to num_pages so 100% of arena is visited. */
        uint64_t stride = 7;
        while (gcd_u64(stride, num_pages) != 1) stride += 2;
        for (uint64_t i = 0; i < len; i++) order[i] = (i * stride) % num_pages;
    } else if (wl == WL_MARKOV_GRAPH) {
        for (uint64_t i = 0; i < len; i++) order[i] = i;
        uint64_t rng = 0xabcdef1234567890ULL;
        for (uint64_t i = len - 1; i > 0; i--) {
            uint64_t j = splitmix64(&rng) % (i + 1);
            uint64_t tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
    } else if (wl == WL_PHASE_SWITCH) {
        /* 4 phases of disjoint quarter-arena clusters with non-linear internal order */
        uint64_t q = num_pages / 4;
        uint64_t idx = 0;
        uint64_t rng = 0x7777111122223333ULL;
        for (uint64_t ph = 0; ph < 4; ph++) {
            uint64_t base = ph * q;
            for (uint64_t i = 0; i < q; i++) order[idx + i] = base + i;
            for (uint64_t i = q - 1; i > 0; i--) {
                uint64_t j = splitmix64(&rng) % (i + 1);
                uint64_t tmp = order[idx + i];
                order[idx + i] = order[idx + j];
                order[idx + j] = tmp;
            }
            idx += q;
        }
    } else {
        /* Fresh unpredictable random sequence (not repeating across passes) */
        uint64_t rng = 0x9988776655443322ULL;
        for (uint64_t i = 0; i < len; i++) order[i] = splitmix64(&rng) % num_pages;
    }
    *out_len = len;
    return order;
}

static double run_all_dram_baseline(workload_t wl, uint64_t num_pages, size_t page_size, int do_write, uint32_t compute_iters) {
    size_t total_bytes = (size_t)num_pages * page_size;
    size_t wpp = page_size / sizeof(uint64_t);
    uint64_t *mem = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (mem == MAP_FAILED) abort();
    for (uint64_t p = 0; p < num_pages; p++) {
        mem[p * wpp] = (p ^ 0x123456ULL) * 0x9e3779b97f4a7c15ULL;
    }

    uint64_t len = 0;
    uint64_t *order = build_order(wl, num_pages, &len);
    uint64_t rng_rand = 0xfeedbeef1234ULL;

    volatile uint64_t sink = 0;
    /* Warm pass */
    for (uint64_t i = 0; i < len; i++) {
        uint64_t pg = (wl == WL_UNIFORM_RAND) ? (splitmix64(&rng_rand) % num_pages) : order[i];
        sink ^= touch_folio(mem + pg * wpp, wpp, do_write, 1, compute_iters);
    }

    double t0 = now_sec();
    for (uint64_t i = 0; i < len; i++) {
        uint64_t pg = (wl == WL_UNIFORM_RAND) ? (splitmix64(&rng_rand) % num_pages) : order[i];
        sink ^= touch_folio(mem + pg * wpp, wpp, do_write, 2, compute_iters);
    }
    double dt = now_sec() - t0;
    (void)sink;

    free(order);
    munmap(mem, total_bytes);
    return dt;
}

static void run_tiered_case(const char *dir,
                            workload_t wl,
                            pred_policy_t policy,
                            const char *pol_name,
                            uint64_t num_pages,
                            size_t page_size,
                            uint64_t dram_budget_pages,
                            int do_write,
                            uint32_t compute_iters,
                            double dram_sec) {
    char path[512];
    snprintf(path, sizeof(path), "%s/bench_%s_%s.bin", dir, workload_name(wl), pol_name);

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = dram_budget_pages,
        .policy = policy,
        .max_prefetch_depth = 16,
        .io_queue_depth = 128,
        .init_pattern_seed = 0x123456ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
    };
    tier_arena_t *arena = NULL;
    int rc = tier_arena_create(&cfg, &arena);
    if (rc != 0) {
        fprintf(stderr, "tier_arena_create failed: %d (need sudo/CAP_SYS_PTRACE)\n", rc);
        exit(1);
    }

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);
    uint64_t len = 0;
    uint64_t *order = build_order(wl, num_pages, &len);
    uint64_t rng_rand = 0xfeedbeef1234ULL;
    volatile uint64_t sink = 0;

    /* Pass 1: warm-up / online learning pass (no extra compute needed to train) */
    for (uint64_t i = 0; i < len; i++) {
        uint64_t pg = (wl == WL_UNIFORM_RAND) ? (splitmix64(&rng_rand) % num_pages) : order[i];
        sink ^= touch_folio(base + pg * wpp, wpp, do_write, 1, 0);
    }

    /* Evict everything so Pass 2 starts cold from real NVMe SSD (no warm-cache bias!) */
    if (tier_arena_evict_all(arena) != 0) {
        fprintf(stderr, "evict_all failed\n");
        exit(1);
    }
    tier_arena_reset_stats(arena);

    /* Pass 2: timed steady-state pass (25% or 50% DRAM budget, cold NVMe start!) */
    double t0 = now_sec();
    for (uint64_t i = 0; i < len; i++) {
        uint64_t pg = (wl == WL_UNIFORM_RAND) ? (splitmix64(&rng_rand) % num_pages) : order[i];
        sink ^= touch_folio(base + pg * wpp, wpp, do_write, 2, compute_iters);
    }
    double dt = now_sec() - t0;
    (void)sink;

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    if (st.io_errors != 0 || st.peak_resident_pages > dram_budget_pages) {
        fprintf(stderr, "BENCH INVARIANT FAILED (%s/%s): io_errors=%" PRIu64 " peak=%" PRIu64 " > budget=%" PRIu64 "\n",
                workload_name(wl), pol_name, st.io_errors, st.peak_resident_pages, dram_budget_pages);
        exit(1);
    }
    double total_gib = (double)(num_pages * page_size) / (1024.0 * 1024.0 * 1024.0);
    double bw_gbs = total_gib / dt;
    double pct_dram = (dram_sec / dt) * 100.0;

    printf("%-18s | %-10s | %6.1f ms | %5.2f GiB/s | %5.1f%% DRAM | dem=%5" PRIu64
           " sent=%4" PRIu64 " coal=%4" PRIu64 " rd=%5" PRIu64 " wr=%4" PRIu64 " depth=%2u\n",
           workload_name(wl), pol_name, dt * 1000.0, bw_gbs, pct_dram,
           st.demand_missing_faults, st.sentinel_hits, st.prefetch_coalesced_hits,
           st.ssd_reads, st.ssd_writes, st.pred_stats.current_depth);
    fflush(stdout);

    free(order);
    tier_arena_destroy(arena);
}

int main(int argc, char **argv) {
    char default_dir[384];
    const char *dir = (argc > 1) ? argv[1] : nvfolio_default_cache_dir(default_dir, sizeof(default_dir));
    uint64_t arena_mib = (argc > 2) ? (uint64_t)strtoull(argv[2], NULL, 10) : 1024;
    uint64_t dram_pct = (argc > 3) ? (uint64_t)strtoull(argv[3], NULL, 10) : 25;
    uint32_t compute_iters = (argc > 4) ? (uint32_t)strtoul(argv[4], NULL, 10) : 0;
    mkdir(dir, 0755);

    const size_t page_size = 65536;
    const uint64_t num_pages = (arena_mib * 1024ULL * 1024ULL) / page_size;
    const uint64_t budget_pages = (num_pages * dram_pct) / 100ULL;

    printf("=== First-Principles NVMe Predictive Memory Tierer Benchmark ===\n");
    printf("Arena: %" PRIu64 " MiB (%" PRIu64 " x %zu KiB folios) | DRAM Budget: %" PRIu64 "%% (%" PRIu64 " MiB) | compute_iters=%u | O_DIRECT NVMe\n\n",
           arena_mib, num_pages, page_size / 1024, dram_pct, (budget_pages * page_size) / (1024 * 1024), compute_iters);

    workload_t wls[] = {
        WL_SEQ_SWEEP,
        WL_STRIDE_2D,
        WL_MARKOV_GRAPH,
        WL_PHASE_SWITCH,
        WL_UNIFORM_RAND,
    };
    int writes[] = {0, 1, 0, 1, 0};

    for (size_t i = 0; i < sizeof(wls) / sizeof(wls[0]); i++) {
        double dram_sec = run_all_dram_baseline(wls[i], num_pages, page_size, writes[i], compute_iters);
        double total_gib = (double)(num_pages * page_size) / (1024.0 * 1024.0 * 1024.0);
        printf("%-18s | %-10s | %6.1f ms | %5.2f GiB/s | 100.0%% DRAM (baseline)\n",
               workload_name(wls[i]), "all_dram", dram_sec * 1000.0, total_gib / dram_sec);
        run_tiered_case(dir, wls[i], PRED_POLICY_NONE, "reactive", num_pages, page_size, budget_pages, writes[i], compute_iters, dram_sec);
        run_tiered_case(dir, wls[i], PRED_POLICY_READAHEAD, "readahead", num_pages, page_size, budget_pages, writes[i], compute_iters, dram_sec);
        run_tiered_case(dir, wls[i], PRED_POLICY_PREDICTIVE, "predictive", num_pages, page_size, budget_pages, writes[i], compute_iters, dram_sec);
        printf("----------------------------------------------------------------------------------------------------------------\n");
    }
    return 0;
}
